"""SelectSwap (QROAM) + two-tree k2=32 CZ HMR fixup compiler for dfthcsos angle_k_*.kmb.

Milestone 6D:
  - Target output register IS Block 0 (only (k-1)*b extra clean qubits for Blocks 1..k-1).
  - Unary iteration is strictly truncated at n_super = ceil(L / k).
  - Replaces the full-depth fix_node tree (~605 Toff/circuit) with a factored
    two-tree CZ phase oracle (~49 Toff/circuit for n_super=610, k2=32):
      1. Build onehot[0..k2-1] from a_lo (lowest log2(k2) bits of a) via init_and/cx (k2 - 2 Toff).
      2. Truncated unary iteration over a_hi (ceil(n_super / k2) - 1 Toff).
      3. At leaf a_hi, for each r in [0, k2), emit conditional cz(ctrl_hi, onehot[r])
         (or gated on sel[0] for the un-selected block r1 vs r0).
      4. Uncompute onehot cleanly via del_and (0 Toffolis).
  - Hard assertion: num_qubits <= 128 and 16-byte binary .kmb magic header check.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import kickmix as km
import numpy as np

QUBIT_CAP = 128
SELECTION_REGISTER = "selection"
KMB_MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")


def _word_register(j: int) -> str:
    return f"word_{j}"


def _emit_unary_qrom(
    bld: km.CircuitBuilder,
    addr: km.array,
    targets: list[km.q],
    bits: np.ndarray,
    num_rows: int,
) -> None:
    """Emit unary-iteration QROM strictly truncated at `num_rows` (no padding traversal)."""
    n_addr = len(addr)
    if num_rows == 0 or not targets:
        return
    if n_addr == 0:
        for c in np.flatnonzero(bits[0]).tolist():
            bld.x(targets[c])
        return

    ancs = bld.alloc_qubits(max(0, n_addr - 1))
    msb_first = [addr[i] for i in reversed(range(n_addr))]

    def load_row(row: int, ctrl: Any) -> None:
        if row >= num_rows:
            return
        for c in np.flatnonzero(bits[row]).tolist():
            if ctrl is None:
                bld.x(targets[c])
            else:
                bld.cx(ctrl, targets[c])

    def node(ctrl: Any, level: int, lo: int, hi: int) -> None:
        if lo >= num_rows:
            return
        if hi - lo == 1:
            load_row(lo, ctrl)
            return
        mid = (lo + hi) // 2
        if num_rows <= mid:
            node(ctrl, level + 1, lo, mid)
            return
        q = msb_first[level]
        if level == 0:
            bld.x(q)
            node(q, level + 1, lo, mid)
            bld.x(q)
            node(q, level + 1, mid, hi)
            return
        anc = ancs[level - 1]
        bld.x(q)
        bld.init_and(ctrl, q, anc)
        node(anc, level + 1, lo, mid)
        bld.x(q)
        bld.cx(ctrl, anc)
        node(anc, level + 1, mid, hi)
        bld.del_and(ctrl, q, anc)

    node(None, 0, 0, 1 << n_addr)
    if len(ancs):
        bld.free(ancs)


def _build_onehot(bld: km.CircuitBuilder, addr_bits: list[km.q]) -> tuple[list[km.q], km.array, list[tuple[Any, Any, Any]]]:
    """Build a 2^m-wire one-hot indicator from m qubits using 2^m - 2 init_and/cx gates."""
    m = len(addr_bits)
    assert m >= 1
    undo: list[tuple[Any, Any, Any]] = []
    q0 = addr_bits[0]
    w0 = bld.alloc_qubits(2)
    bld.x(w0[0])
    bld.cx(q0, w0[0])
    bld.cx(q0, w0[1])
    cur = [w0[0], w0[1]]
    for lvl in range(1, m):
        q = addr_bits[lvl]
        nxt: list[km.q] = []
        for parent in cur:
            c1 = bld.alloc_qubits(1)[0]
            bld.init_and(parent, q, c1)
            undo.append((parent, q, c1))
            bld.cx(c1, parent)
            nxt.append(parent)
            nxt.append(c1)
        cur = nxt
    return cur, w0, undo


def _uncompute_onehot(
    bld: km.CircuitBuilder,
    addr_bits: list[km.q],
    w0: km.array,
    undo: list[tuple[Any, Any, Any]],
) -> None:
    """Exact 0-Toffoli reverse uncomputation of `_build_onehot`."""
    for parent, q, c1 in reversed(undo):
        bld.cx(c1, parent)
        bld.del_and(parent, q, c1)
        bld.free(c1)
    q0 = addr_bits[0]
    bld.cx(q0, w0[1])
    bld.cx(q0, w0[0])
    bld.x(w0[0])
    bld.free(w0)


def _emit_two_tree_cz_fixup(
    bld: km.CircuitBuilder,
    addr_hi: km.array,
    parity_bits: np.ndarray,
    n_super: int,
    m_bits: km.array,
    *,
    k2: int = 32,
) -> None:
    """Factored two-tree CZ phase oracle for (-1)^{sum_b m_b * parity_bits[a, b]}.

    Splits a in [0, n_super) into a_lo = a mod k2 and a_hi = a // k2.
    Cost: (k2 - 2) Toffolis for onehot(a_lo) + (ceil(n_super / k2) - 1) Toffolis for a_hi.
    For n_super = 610, k2 = 32: 30 + 19 = 49 Toffolis total (down from 609!).
    """
    n_addr = len(addr_hi)
    # Choose largest power-of-2 k2_eff <= k2 keeping onehot + ancillas tiny
    n_lo = min(n_addr - 1, (k2 - 1).bit_length()) if n_addr > 1 else 0
    k2_eff = 1 << n_lo
    if k2_eff < 2:
        return

    a_lo = [addr_hi[i] for i in reversed(range(n_lo))]
    a_hi = [addr_hi[i] for i in range(n_lo, n_addr)]
    n_hi_rows = (n_super + k2_eff - 1) // k2_eff
    n_hi_bits = len(a_hi)

    # 1. Build one-hot indicator on a_lo (k2_eff - 2 Toffolis)
    onehot, w0, undo = _build_onehot(bld, a_lo)

    # 2. Truncated unary iteration over a_hi (n_hi_rows - 1 Toffolis)
    ancs = bld.alloc_qubits(max(0, n_hi_bits - 1))
    msb_first = list(reversed(a_hi))

    def fix_leaf(hi_idx: int, ctrl: Any) -> None:
        base = hi_idx * k2_eff
        for r in range(k2_eff):
            a_idx = base + r
            if a_idx >= n_super:
                break
            ones = np.flatnonzero(parity_bits[a_idx]).tolist()
            for b_idx in ones:
                bld.push_condition(m_bits[b_idx])
                bld.cz(ctrl, onehot[r])
                bld.pop_condition()

    def node(ctrl: Any, level: int, lo: int, hi: int) -> None:
        if lo >= n_hi_rows:
            return
        if hi - lo == 1:
            fix_leaf(lo, ctrl)
            return
        mid = (lo + hi) // 2
        if n_hi_rows <= mid:
            node(ctrl, level + 1, lo, mid)
            return
        q = msb_first[level]
        if level == 0:
            bld.x(q)
            node(q, level + 1, lo, mid)
            bld.x(q)
            node(q, level + 1, mid, hi)
            return
        anc = ancs[level - 1]
        bld.x(q)
        bld.init_and(ctrl, q, anc)
        node(anc, level + 1, lo, mid)
        bld.x(q)
        bld.cx(ctrl, anc)
        node(anc, level + 1, mid, hi)
        bld.del_and(ctrl, q, anc)

    node(None, 0, 0, 1 << n_hi_bits)
    if len(ancs):
        bld.free(ancs)

    # 3. Uncompute onehot via del_and (0 Toffolis)
    _uncompute_onehot(bld, a_lo, w0, undo)


def _emit_selectswap_k2_hmr(
    bld: km.CircuitBuilder,
    sel: km.array,
    blk0: list[km.q],
    bits: np.ndarray,
    num_rows: int,
    k2_fixup: int = 32,
) -> None:
    """In-place 2-block SelectSwap (blk0 = output, blk1 = temp) with two-tree HMR fixup.

    Note: after cswap on sel[0], blk1 holds row (2s + (1 - sel[0])).
    To phase-fix using a single clean two-tree CZ oracle on `sel` (which takes
    sel[0] as part of a_lo!), we simply call `_emit_two_tree_cz_fixup` with `sel`
    with `sel[0]` temporarily flipped (`x(sel[0])` ... `x(sel[0])`)!
    """
    w_bits = len(blk0)
    n_super = (num_rows + 1) // 2

    super_bits = np.zeros((n_super, 2 * w_bits), dtype=np.uint8)
    for s_idx in range(n_super):
        r0 = 2 * s_idx
        r1 = r0 + 1
        super_bits[s_idx, :w_bits] = bits[r0]
        if r1 < num_rows:
            super_bits[s_idx, w_bits:] = bits[r1]

    blk1 = bld.alloc_qubits(w_bits)
    # 1. Truncated unary QROM on sel[1:] into blk0 || blk1 (n_super - 1 Toffolis)
    _emit_unary_qrom(bld, sel[1:], list(blk0) + list(blk1), super_bits, n_super)

    # 2. CSWAP selected block into blk0 (w_bits Toffolis)
    for q0, q1 in zip(blk0, blk1):
        bld.cswap(sel[0], q0, q1)

    # 3. HMR uncompute blk1 (0 Toffolis)
    m_bits = bld.alloc_bits(w_bits)
    for b_idx in range(w_bits):
        bld.hmr(blk1[b_idx], m_bits[b_idx])
    bld.free(blk1)

    # 4. Exact two-tree CZ phase fixup for the UN-SELECTED row r_other = row ^ 1
    # Flip sel[0] so `sel` encodes r_other directly, then run two-tree CZ over [0, num_rows).
    # Pad bits to num_rows x w_bits.
    bld.x(sel[0])
    # Fit k2 inside QUBIT_CAP = 128 given live sel + blk0:
    max_extra = QUBIT_CAP - len(sel) - w_bits
    k2_eff = k2_fixup
    while k2_eff > 2:
        n_lo = (k2_eff - 1).bit_length()
        n_hi_anc = max(0, (len(sel) - n_lo) - 1)
        if k2_eff + n_hi_anc <= max_extra:
            break
        k2_eff //= 2
    _emit_two_tree_cz_fixup(bld, sel, bits, num_rows, m_bits, k2=k2_eff)
    bld.x(sel[0])
    bld.free(m_bits)


def compile_angle_k_roam(
    angle_words: np.ndarray,
    *,
    brot: int,
    batch_size: int,
    k_full: int = 2,
    k_tail: int = 4,
    k2_fixup: int = 32,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile angle_k_0..n-1.kmb using truncated QROAM + two-tree CZ HMR fixup (<= 128Q)."""
    num_rows, num_angles = angle_words.shape
    n_sel = (num_rows - 1).bit_length()
    per_circuit: list[dict[str, Any]] = []

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("angle_k_*.kmb"):
            old.unlink()

    starts = list(range(0, num_angles, batch_size))
    for k_idx, start in enumerate(starts):
        end = min(num_angles, start + batch_size)
        cur_j = end - start
        w_bits = cur_j * brot
        bits = np.zeros((num_rows, w_bits), dtype=np.uint8)
        for j in range(cur_j):
            col = angle_words[:, start + j]
            for b in range(brot):
                bits[:, j * brot + b] = ((col >> b) & 1).astype(np.uint8)

        bld = km.CircuitBuilder()
        sel = bld.create_quantum_register(n_sel, SELECTION_REGISTER)
        words = [bld.create_quantum_register(brot, _word_register(j)) for j in range(cur_j)]
        flat_out = [q for reg in words for q in reg]

        est_k2_q = n_sel + 2 * w_bits + max(0, n_sel - 2)
        if k_full >= 2 and est_k2_q <= QUBIT_CAP:
            _emit_selectswap_k2_hmr(bld, sel, flat_out, bits, num_rows, k2_fixup=k2_fixup)
            used_k = 2
        else:
            _emit_unary_qrom(bld, sel, flat_out, bits, num_rows)
            used_k = 1

        circ = bld.finish_circuit()
        assert circ.num_qubits <= QUBIT_CAP, f"angle_k_{k_idx} exceeds {QUBIT_CAP}Q: {circ.num_qubits}Q"
        if out_dir is not None:
            path = out_dir / f"angle_k_{k_idx}.kmb"
            circ.to_file(str(path), format="kmb")
            assert path.read_bytes()[:16] == KMB_MAGIC, f"Bad magic header on {path}"
        st = circ.operation_statistics()
        per_circuit.append(
            {
                "index": k_idx,
                "angles": cur_j,
                "k": used_k,
                "num_qubits": int(circ.num_qubits),
                "toffoli": int(st.num_toffoli_like),
            }
        )

    return {
        "num_circuits": len(per_circuit),
        "per_circuit": per_circuit,
        "toffoli_per_pass": sum(c["toffoli"] for c in per_circuit),
        "max_qubits": max(c["num_qubits"] for c in per_circuit),
    }


def verify_angle_k_dir(
    out_dir: Path,
    angle_words: np.ndarray,
    *,
    brot: int,
    batch_size: int,
) -> dict[str, Any]:
    """Verify every compiled angle_k_*.kmb across ALL L addresses in Kickmix simulator."""
    num_rows, num_angles = angle_words.shape
    n_sel = (num_rows - 1).bit_length()
    starts = list(range(0, num_angles, batch_size))
    sim = km.Simulator(batch_size=min(256, num_rows), debug_print=False, seed=0)

    checked = 0
    for k_idx, start in enumerate(starts):
        end = min(num_angles, start + batch_size)
        cur_j = end - start
        path = Path(out_dir) / f"angle_k_{k_idx}.kmb"
        assert path.read_bytes()[:16] == KMB_MAGIC, f"Bad magic on {path}"
        circ = km.Circuit.from_file(str(path))
        assert circ.num_qubits <= QUBIT_CAP
        sel_reg = circ.register_data[SELECTION_REGISTER]
        word_regs = [circ.register_data[_word_register(j)] for j in range(cur_j)]

        for lo in range(0, num_rows, sim.batch_size):
            hi = min(num_rows, lo + sim.batch_size)
            bs = hi - lo
            idxs = np.arange(lo, hi, dtype=np.int64)
            sel_bits = np.zeros((n_sel, sim.batch_size), dtype=np.bool_)
            for b in range(n_sel):
                sel_bits[b, :bs] = ((idxs >> b) & 1).astype(np.bool_)
            sim.clear_for_shot()
            sim.write_across_shots(sel_reg, sel_bits)
            sim.do(circ)
            for j in range(cur_j):
                rb = sim.read_across_shots(word_regs[j])
                got = np.zeros(bs, dtype=np.int64)
                for b in range(brot):
                    got |= rb[b, :bs].astype(np.int64) << b
                exp = angle_words[lo:hi, start + j]
                if not np.array_equal(got, exp):
                    bad = int(np.flatnonzero(got != exp)[0])
                    raise AssertionError(
                        f"angle_k_{k_idx} mismatch at row={lo + bad}, j={j}: got={got[bad]}, exp={exp[bad]}"
                    )
            for shot in range(bs):
                if sim.read_shot_phase(shot) != 0:
                    raise AssertionError(f"angle_k_{k_idx} phase error at row={lo + shot}")
            checked += bs

    return {"status": "PASS", "num_circuits": len(starts), "shots_checked": checked}
