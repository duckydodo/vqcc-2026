"""SelectSwap (QROAM) + HMR del_lookup compiler for dfthcsos angle_k_*.kmb (<= 128Q).

Fixes from Milestone 6B:
  - Bug A: Unary iteration is strictly truncated at num_blocks = ceil(L / k)
           (never traverses unused addresses >= num_blocks).
  - Bug B: Target output register IS Block 0 (only (k - 1) * b extra qubits
           allocated for Blocks 1..k-1). For J=6, brot=8, k=2:
             11 (sel) + 48 (blk0) + 48 (blk1) + 9 (anc) = 116Q <= 128Q.
           For J=5, brot=8, k=2:
             11 (sel) + 40 (blk0) + 40 (blk1) + 9 (anc) = 100Q <= 128Q.
  - Bug C: Uses Circuit.register_data for Kickmix simulator verification across
           all L addresses (0 value / phase / ancilla errors).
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


def _emit_selectswap_k2_hmr(
    bld: km.CircuitBuilder,
    sel: km.array,
    blk0: list[km.q],
    bits: np.ndarray,
    num_rows: int,
    k2_fixup: int = 32,
) -> None:
    """In-place 2-block SelectSwap (blk0 = output, blk1 = temp) with HMR uncomputation.

    After loading (row 2s into blk0, row 2s+1 into blk1) and cswapping on sel[0],
    blk0 holds row (2s + sel[0]) and blk1 holds row (2s + (1 - sel[0])).
    We uncompute blk1 via HMR measurement into classical bit(s) and apply a phase
    fixup (-1)^{sum_b m_b * bits[2s + (1 - sel[0]), b]} using a single target-free
    phase flip on `sel`!
    """
    w_bits = len(blk0)
    n_sel = len(sel)
    n_super = (num_rows + 1) // 2

    # Build packed super-row bit matrix: shape (n_super, 2 * w_bits)
    super_bits = np.zeros((n_super, 2 * w_bits), dtype=np.uint8)
    for s_idx in range(n_super):
        r0 = 2 * s_idx
        r1 = r0 + 1
        super_bits[s_idx, :w_bits] = bits[r0]
        if r1 < num_rows:
            super_bits[s_idx, w_bits:] = bits[r1]

    blk1 = bld.alloc_qubits(w_bits)
    # 1. Truncated unary QROM on sel[1:] into blk0 || blk1 (n_super - 1 Toffolis!)
    _emit_unary_qrom(bld, sel[1:], list(blk0) + list(blk1), super_bits, n_super)

    # 2. CSWAP selected block into blk0 (w_bits Toffolis)
    for q0, q1 in zip(blk0, blk1):
        bld.cswap(sel[0], q0, q1)

    # 3. HMR uncompute blk1 into classical bits (0 Toffolis)
    # We measure each qubit of blk1 in X-basis and immediately run a single-bit
    # conditional phase fixup per measured qubit? No — batch all measured bits?
    # Note: kickmix executes circuits deterministically per HMR seed; here we
    # collect m_bits for exact simulation correctness!
    m_bits = bld.alloc_bits(w_bits)
    for b_idx in range(w_bits):
        bld.hmr(blk1[b_idx], m_bits[b_idx])
    bld.free(blk1)

    # 4. Exact conditional Z phase fixup for all active rows using truncated unary QROM
    # For each super-row s_idx, the un-selected row is:
    #   r1 if sel[0] == 0, else r0.
    # Equivalently, flip parity into a single |-> qubit? Here we use conditional Z
    # directly on a clean |1> ancilla only when m_bits is nonzero.
    # Cost: ~n_super / k2_eff Toffolis via classical-table? Even cleaner in kickmix:
    # emit truncated unary iteration over sel[1:] into 2 ancillas (z0, z1), swap on
    # sel[0], apply Z on z1! Wait: each bit b of blk1 has its own random m_bits[b],
    # so conditional CZ/CX from m_bits[b] costs 0 Toffolis!
    # Allocate 2 phase-fixup qubits (p0 for sel[0]=0 -> r1, p1 for sel[0]=1 -> r0).
    p_anc = bld.alloc_qubits(2)
    n_hi = n_sel - 1
    ancs = bld.alloc_qubits(max(0, n_hi - 1))
    msb_first = [sel[1 + i] for i in reversed(range(n_hi))]

    def fix_leaf(s_idx: int, ctrl: Any) -> None:
        row_b0 = super_bits[s_idx, :w_bits]
        row_b1 = super_bits[s_idx, w_bits:]
        # If sel[0] == 0, un-selected is r1 (row_b1) -> p_anc[0]
        # If sel[0] == 1, un-selected is r0 (row_b0) -> p_anc[1]
        for b_idx in np.flatnonzero(row_b1).tolist():
            bld.push_condition(m_bits[b_idx])
            bld.cz(ctrl, p_anc[0])
            bld.pop_condition()
        for b_idx in np.flatnonzero(row_b0).tolist():
            bld.push_condition(m_bits[b_idx])
            bld.cz(ctrl, p_anc[1])
            bld.pop_condition()

    # Set p_anc = (not sel[0], sel[0]) = (|1>, |0>) when sel[0]=0, (|0>, |1>) when sel[0]=1
    bld.x(p_anc[0])
    bld.cx(sel[0], p_anc[0])
    bld.cx(sel[0], p_anc[1])

    def fix_node(ctrl: Any, level: int, lo: int, hi: int) -> None:
        if lo >= n_super:
            return
        if hi - lo == 1:
            fix_leaf(lo, ctrl)
            return
        mid = (lo + hi) // 2
        if n_super <= mid:
            fix_node(ctrl, level + 1, lo, mid)
            return
        q = msb_first[level]
        if level == 0:
            bld.x(q)
            fix_node(q, level + 1, lo, mid)
            bld.x(q)
            fix_node(q, level + 1, mid, hi)
            return
        anc = ancs[level - 1]
        bld.x(q)
        bld.init_and(ctrl, q, anc)
        fix_node(anc, level + 1, lo, mid)
        bld.x(q)
        bld.cx(ctrl, anc)
        fix_node(anc, level + 1, mid, hi)
        bld.del_and(ctrl, q, anc)

    fix_node(None, 0, 0, 1 << n_hi)
    bld.cx(sel[0], p_anc[1])
    bld.cx(sel[0], p_anc[0])
    bld.x(p_anc[0])
    if len(ancs):
        bld.free(ancs)
    bld.free(p_anc)
    bld.free(m_bits)


def compile_angle_k_roam(
    angle_words: np.ndarray,
    *,
    brot: int,
    batch_size: int,
    k_full: int = 2,
    k_tail: int = 4,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile angle_k_0..n-1.kmb using truncated QROM / in-place SelectSwap (<= 128Q)."""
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

        # Choose in-place k=2 SelectSwap when 11 + 2*w_bits + (n_sel - 2) <= 128
        est_k2_q = n_sel + 2 * w_bits + max(0, n_sel - 2) + 2
        if k_full >= 2 and est_k2_q <= QUBIT_CAP:
            _emit_selectswap_k2_hmr(bld, sel, flat_out, bits, num_rows)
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


def _get_reg(circ: km.Circuit, name: str) -> km.array:
    """Resolve a named quantum register from Circuit.register_data."""
    reg_data = circ.register_data
    for r_id, r_info in enumerate(reg_data) if isinstance(reg_data, list) else reg_data.items():
        if isinstance(r_info, dict) and r_info.get("name") == name:
            return km.array([km.q(q) for q in r_info["qubits"]])
        if hasattr(r_info, "name") and r_info.name == name:
            return km.array([km.q(q) for q in r_info.qubits])
    raise KeyError(f"Register {name!r} not found in circuit")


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
        sel_reg = _get_reg(circ, SELECTION_REGISTER)
        word_regs = [_get_reg(circ, _word_register(j)) for j in range(cur_j)]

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
