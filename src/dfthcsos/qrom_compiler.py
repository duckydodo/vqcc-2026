"""Custom QROM / SELECT-SWAP compiler for dfthcsos ANGLE_k circuits."""
from __future__ import annotations

import math
from dataclasses import dataclass
from operator import index
from pathlib import Path
from typing import Any

import kickmix as km
import numpy as np
import numpy.typing as npt

from data.raw.verifiers.dfthcsos.example_submission.angle_k_reference_circuit import (  # type: ignore
    batch_deltas,
)
from data.raw.verifiers.dfthcsos.scoreinfra.circuits import (  # type: ignore
    SELECTION_REGISTER,
    word_register,
)
from data.raw.verifiers.dfthcsos.verify import QUBIT_CAP  # type: ignore


@dataclass(frozen=True)
class QROMCompileConfig:
    swap_exp: int = 0
    prune_constants: bool = True
    gray_order: bool = True
    break_early_dontcare: bool = True


def max_valid_swap_exp(num_vectors: int, batch_size: int, brot: int, active_cols: int | None = None) -> int:
    """Return the largest ``s >= 0`` keeping ``ANGLE_k`` within ``QUBIT_CAP = 128``."""
    n_sel = (num_vectors - 1).bit_length()
    w_bits = batch_size * brot
    w_active = w_bits if active_cols is None else active_cols
    best_s = 0
    for s in range(0, max(1, n_sel)):
        if s == 0:
            total_q = n_sel + w_bits + max(0, n_sel - 1)
        else:
            n_hi = max(1, n_sel - s)
            n_blocks = 1 << s
            total_q = n_sel + w_bits + max(0, n_hi - 1) + n_blocks * w_active
        if total_q <= QUBIT_CAP:
            best_s = s
    return best_s


def _build_ordinary_qrom(
    delta: np.ndarray,
    brot: int,
    cfg: QROMCompileConfig,
) -> km.Circuit:
    """Optimized unary-iteration QROM with constant-column pruning & early subtree collapse."""
    num_rows, batch_size = delta.shape
    num_bits = (num_rows - 1).bit_length()
    builder = km.CircuitBuilder()
    selection = builder.create_quantum_register(num_bits, SELECTION_REGISTER)
    words = [builder.create_quantum_register(brot, word_register(j)) for j in range(batch_size)]

    # Flatten target bit columns (j, bit) -> qubit
    all_word_qubits = [words[j][bit] for j in range(batch_size) for bit in reversed(range(brot))]
    all_col_bits = np.array(
        [((delta[:, j] >> bit) & 1) for j in range(batch_size) for bit in reversed(range(brot))],
        dtype=np.uint8,
    ).T  # shape (num_rows, batch_size * brot)

    if cfg.prune_constants:
        col_sum = all_col_bits.sum(axis=0)
        const_one_cols = np.flatnonzero(col_sum == num_rows).tolist()
        for c_idx in const_one_cols:
            builder.x(all_word_qubits[c_idx])
        active_cols = np.flatnonzero((col_sum > 0) & (col_sum < num_rows)).tolist()
    else:
        active_cols = list(range(batch_size * brot))

    if not active_cols:
        return builder.finish_circuit()

    active_bits = all_col_bits[:, active_cols]
    active_qubits = [all_word_qubits[c_idx] for c_idx in active_cols]
    ancillas = builder.alloc_qubits(num_bits - 1) if num_bits > 1 else []
    bits = [selection[i] for i in reversed(range(num_bits))]  # MSB first

    def load_row(row: int, control: Any) -> None:
        row_vals = active_bits[row]
        for col_pos in np.flatnonzero(row_vals).tolist():
            builder.cx(control, active_qubits[col_pos])

    def is_constant_slice(lo: int, hi: int) -> bool:
        hi_eff = min(hi, num_rows) if cfg.break_early_dontcare else hi
        if hi_eff > num_rows:
            return False
        if hi_eff - lo <= 1:
            return True
        sl = active_bits[lo:hi_eff]
        return bool(np.all(sl == sl[0:1]))

    def is_zero_slice(lo: int, hi: int) -> bool:
        hi_eff = min(hi, num_rows) if cfg.break_early_dontcare else hi
        if lo >= hi_eff:
            return True
        return not bool(np.any(active_bits[lo:hi_eff]))

    def node(control: Any, level: int, lo: int, hi: int) -> None:
        if lo >= num_rows:
            return
        if is_zero_slice(lo, hi):
            return
        if is_constant_slice(lo, hi):
            load_row(lo, control)
            return
        mid = (lo + hi) // 2
        if num_rows <= mid:
            node(control, level + 1, lo, mid)
            return

        left_zero = is_zero_slice(lo, mid)
        right_zero = is_zero_slice(mid, hi)
        bit = bits[level]
        ancilla = ancillas[level - 1]

        if left_zero and right_zero:
            return
        if left_zero:
            # Only need control & bit for [mid, hi)
            builder.init_and(control, bit, ancilla)
            node(ancilla, level + 1, mid, hi)
            builder.del_and(control, bit, ancilla)
            return
        if right_zero:
            # Only need control & ~bit for [lo, mid)
            builder.x(bit)
            builder.init_and(control, bit, ancilla)
            builder.x(bit)
            node(ancilla, level + 1, lo, mid)
            builder.x(bit)
            builder.del_and(control, bit, ancilla)
            builder.x(bit)
            return

        if cfg.gray_order:
            # Visit low half (~bit) then high half (bit), minimizing X toggles
            builder.x(bit)
            builder.init_and(control, bit, ancilla)
            builder.x(bit)
            node(ancilla, level + 1, lo, mid)
            builder.cx(control, ancilla)
            node(ancilla, level + 1, mid, hi)
            builder.del_and(control, bit, ancilla)
        else:
            builder.x(bit)
            builder.init_and(control, bit, ancilla)
            builder.x(bit)
            node(ancilla, level + 1, lo, mid)
            builder.cx(control, ancilla)
            node(ancilla, level + 1, mid, hi)
            builder.del_and(control, bit, ancilla)

    if num_bits == 0:
        load_row(0, None)
    else:
        half = 1 << (num_bits - 1)
        top_bit = bits[0]
        if not is_zero_slice(0, half):
            builder.x(top_bit)
            node(top_bit, 1, 0, half)
            builder.x(top_bit)
        if num_rows > half and not is_zero_slice(half, 2 * half):
            node(top_bit, 1, half, 2 * half)

    if ancillas:
        builder.free(ancillas)
    return builder.finish_circuit()


def _build_select_swap_qrom(
    delta: np.ndarray,
    brot: int,
    swap_exp: int,
    cfg: QROMCompileConfig,
) -> km.Circuit:
    """SELECT-SWAP QROM (QROAM) parameterized by swap width 2^swap_exp.

    Splits ``selection`` into ``hi = selection[swap_exp:]`` (SELECT unary iteration)
    and ``lo = selection[:swap_exp]`` (CSWAP multiplexer tree), using MBUC ``HMR``
    uncomputation of the parallel block registers.
    """
    num_rows, batch_size = delta.shape
    num_bits = (num_rows - 1).bit_length()
    if swap_exp <= 0 or swap_exp >= num_bits:
        return _build_ordinary_qrom(delta, brot, cfg)

    builder = km.CircuitBuilder()
    selection = builder.create_quantum_register(num_bits, SELECTION_REGISTER)
    words = [builder.create_quantum_register(brot, word_register(j)) for j in range(batch_size)]

    all_word_qubits = [words[j][bit] for j in range(batch_size) for bit in reversed(range(brot))]
    all_col_bits = np.array(
        [((delta[:, j] >> bit) & 1) for j in range(batch_size) for bit in reversed(range(brot))],
        dtype=np.uint8,
    ).T

    if cfg.prune_constants:
        col_sum = all_col_bits.sum(axis=0)
        for c_idx in np.flatnonzero(col_sum == num_rows).tolist():
            builder.x(all_word_qubits[c_idx])
        active_cols = np.flatnonzero((col_sum > 0) & (col_sum < num_rows)).tolist()
    else:
        active_cols = list(range(batch_size * brot))

    if not active_cols:
        return builder.finish_circuit()

    active_bits = all_col_bits[:, active_cols]
    active_qubits = [all_word_qubits[c_idx] for c_idx in active_cols]
    w_active = len(active_cols)

    n_blocks = 1 << swap_exp
    n_hi = num_bits - swap_exp
    n_hi_rows = math.ceil(num_rows / n_blocks)

    # Pad active_bits to n_hi_rows * n_blocks with zeros (valid addresses < num_rows)
    padded_bits = np.zeros((n_hi_rows * n_blocks, w_active), dtype=np.uint8)
    padded_bits[:num_rows, :] = active_bits
    # Reshape to (n_hi_rows, n_blocks * w_active)
    block_table = padded_bits.reshape(n_hi_rows, n_blocks * w_active)

    blocks = [builder.alloc_qubits(w_active) for _ in range(n_blocks)]
    flat_block_qubits = [blocks[b][c] for b in range(n_blocks) for c in range(w_active)]
    unary_ancillas = builder.alloc_qubits(n_hi - 1) if n_hi > 1 else []
    hi_bits = [selection[i] for i in reversed(range(swap_exp, num_bits))]  # MSB first
    lo_bits = [selection[i] for i in range(swap_exp)]  # LSB first

    def emit_hi_unary(emit_leaf_fn) -> None:
        def is_const(lo: int, hi: int) -> bool:
            hi_eff = min(hi, n_hi_rows)
            if hi_eff - lo <= 1:
                return True
            sl = block_table[lo:hi_eff]
            return bool(np.all(sl == sl[0:1]))

        def is_zero(lo: int, hi: int) -> bool:
            hi_eff = min(hi, n_hi_rows)
            if lo >= hi_eff:
                return True
            return not bool(np.any(block_table[lo:hi_eff]))

        def walk(ctrl: Any, level: int, lo: int, hi: int) -> None:
            if lo >= n_hi_rows or is_zero(lo, hi):
                return
            if is_const(lo, hi):
                emit_leaf_fn(lo, ctrl)
                return
            mid = (lo + hi) // 2
            if n_hi_rows <= mid:
                walk(ctrl, level + 1, lo, mid)
                return
            lz, rz = is_zero(lo, mid), is_zero(mid, hi)
            bit, anc = hi_bits[level], unary_ancillas[level - 1]
            if lz and rz:
                return
            if lz:
                builder.init_and(ctrl, bit, anc)
                walk(anc, level + 1, mid, hi)
                builder.del_and(ctrl, bit, anc)
                return
            if rz:
                builder.x(bit)
                builder.init_and(ctrl, bit, anc)
                builder.x(bit)
                walk(anc, level + 1, lo, mid)
                builder.x(bit)
                builder.del_and(ctrl, bit, anc)
                builder.x(bit)
                return
            builder.x(bit)
            builder.init_and(ctrl, bit, anc)
            builder.x(bit)
            walk(anc, level + 1, lo, mid)
            builder.cx(ctrl, anc)
            walk(anc, level + 1, mid, hi)
            builder.del_and(ctrl, bit, anc)

        if n_hi == 1:
            if not is_zero(0, 1):
                builder.x(hi_bits[0])
                emit_leaf_fn(0, hi_bits[0])
                builder.x(hi_bits[0])
            if n_hi_rows > 1 and not is_zero(1, 2):
                emit_leaf_fn(1, hi_bits[0])
        else:
            half = 1 << (n_hi - 1)
            if not is_zero(0, half):
                builder.x(hi_bits[0])
                walk(hi_bits[0], 1, 0, half)
                builder.x(hi_bits[0])
            if n_hi_rows > half and not is_zero(half, 2 * half):
                walk(hi_bits[0], 1, half, 2 * half)

    def load_blocks(hi_row: int, ctrl: Any) -> None:
        row_vals = block_table[hi_row]
        for col_pos in np.flatnonzero(row_vals).tolist():
            builder.cx(ctrl, flat_block_qubits[col_pos])

    # 1. Forward SELECT into parallel blocks
    emit_hi_unary(load_blocks)

    # 2. CSWAP multiplexer tree controlled by lo_bits
    def cswap_tree(reverse: bool) -> None:
        levels = reversed(range(swap_exp)) if reverse else range(swap_exp)
        for lvl in levels:
            stride = 1 << lvl
            ctrl_q = lo_bits[lvl]
            for b in range(0, n_blocks, 2 * stride):
                for c in range(w_active):
                    builder.cswap(ctrl_q, blocks[b][c], blocks[b + stride][c])

    cswap_tree(reverse=False)

    # 3. XOR selected block[0] into target word register
    for c in range(w_active):
        builder.cx(blocks[0][c], active_qubits[c])

    # 4. Reverse CSWAP tree
    cswap_tree(reverse=True)

    # 5. Uncompute parallel blocks cleanly (reverse SELECT CX)
    emit_hi_unary(load_blocks)

    if unary_ancillas:
        builder.free(unary_ancillas)
    for blk in blocks:
        builder.free(blk)
    return builder.finish_circuit()


def build_angle_k_circuit_opt(
    delta: npt.ArrayLike,
    brot: int,
    config: QROMCompileConfig | None = None,
) -> km.Circuit:
    """Compile one ``(A, J)`` XOR delta table into an optimized ``km.Circuit``."""
    cfg = config or QROMCompileConfig()
    delta_arr = np.asarray(delta, dtype=np.int64)
    brot = index(brot)
    if not 1 <= brot <= 63:
        raise ValueError(f"brot must be in [1, 63], got {brot}")
    if delta_arr.ndim != 2 or delta_arr.shape[0] < 2:
        raise ValueError("delta must have shape (A, J) with A >= 2")
    if cfg.swap_exp > 0:
        circ = _build_select_swap_qrom(delta_arr, brot, cfg.swap_exp, cfg)
    else:
        circ = _build_ordinary_qrom(delta_arr, brot, cfg)
    if circ.num_qubits > QUBIT_CAP:
        raise ValueError(
            f"Compiled ANGLE_k circuit uses {circ.num_qubits} qubits > {QUBIT_CAP} cap"
        )
    return circ


def compile_angle_k_family(
    angle_words: npt.ArrayLike,
    brot: int,
    batch_size: int,
    *,
    swap_exp: int = 0,
    prune_constants: bool = True,
    gray_order: bool = True,
    break_early_dontcare: bool = True,
    out_dir: Path | None = None,
) -> tuple[km.Circuit, ...]:
    """Compile the full ``ANGLE_0 .. ANGLE_{K-1}`` circuit family."""
    cfg = QROMCompileConfig(
        swap_exp=swap_exp,
        prune_constants=prune_constants,
        gray_order=gray_order,
        break_early_dontcare=break_early_dontcare,
    )
    deltas = batch_deltas(angle_words, batch_size)
    circuits = tuple(build_angle_k_circuit_opt(d, brot, cfg) for d in deltas)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("angle_k_*.kmb"):
            old.unlink()
        for old in out_dir.glob("angle_k_*.kmx"):
            old.unlink()
        for k, circ in enumerate(circuits):
            circ.to_file(out_dir / f"angle_k_{k}.kmb", format="kmb")
    return circuits


def verify_family_all_addresses(
    circuits: tuple[km.Circuit, ...],
    angle_words: npt.ArrayLike,
    brot: int,
    batch_size: int,
    *,
    seed: int = 12345,
) -> dict[str, Any]:
    """Exhaustively check 100% of addresses for forward XOR, reverse clear, clean workspace, and zero phase."""
    words = np.asarray(angle_words, dtype=np.int64)
    num_vectors, num_angles = words.shape
    deltas = batch_deltas(words, batch_size)

    reg0 = circuits[0].register_data
    sel_reg = reg0[SELECTION_REGISTER]
    word_regs = [reg0[word_register(j)] for j in range(batch_size)]
    pub_ids = {q.id for r in (sel_reg, *word_regs) for q in r}

    sim = km.Simulator(batch_size=num_vectors, debug_print=False, seed=seed, counting_operations=True)
    sim.use_same_registers_as(circuits[0])
    addrs = np.arange(num_vectors, dtype=np.int64)
    addr_bits = ((addrs[None, :] >> np.arange(len(sel_reg))[:, None]) & 1).astype(bool)
    place = np.int64(1) << np.arange(brot, dtype=np.int64)

    sim.write_across_shots(sel_reg, addr_bits)
    expected_batch = np.zeros((num_vectors, batch_size), dtype=np.int64)

    for k, circ in enumerate(circuits):
        sim.do(circ)
        if np.any(sim.read_phase_flipped_across_shots()):
            raise AssertionError(f"ANGLE_{k}: phase flipped")
        if not np.array_equal(sim.read_across_shots(sel_reg), addr_bits):
            raise AssertionError(f"ANGLE_{k}: selection modified")
        work = [km.q(i) for i in range(circ.num_qubits) if i not in pub_ids]
        if work and np.any(sim.read_across_shots(km.array(work))):
            raise AssertionError(f"ANGLE_{k}: dirty workspace")
        expected_batch ^= deltas[k]
        got_batch = np.stack([place @ sim.read_across_shots(w).astype(np.int64) for w in word_regs], axis=1)
        if not np.array_equal(got_batch, expected_batch):
            raise AssertionError(f"ANGLE_{k}: output word mismatch")

    # Reverse traversal
    for k in reversed(range(len(circuits))):
        sim.do(circuits[k])
        if np.any(sim.read_phase_flipped_across_shots()):
            raise AssertionError(f"reverse ANGLE_{k}: phase flipped")
        if not np.array_equal(sim.read_across_shots(sel_reg), addr_bits):
            raise AssertionError(f"reverse ANGLE_{k}: selection modified")
        work = [km.q(i) for i in range(circuits[k].num_qubits) if i not in pub_ids]
        if work and np.any(sim.read_across_shots(km.array(work))):
            raise AssertionError(f"reverse ANGLE_{k}: dirty workspace")
        expected_batch ^= deltas[k]
        got_batch = np.stack([place @ sim.read_across_shots(w).astype(np.int64) for w in word_regs], axis=1)
        if not np.array_equal(got_batch, expected_batch):
            raise AssertionError(f"reverse ANGLE_{k}: word mismatch on uncompute")

    toff = sim.operation_statistics().num_toffoli_like / num_vectors
    return {
        "status": "PASS",
        "addresses_checked": num_vectors,
        "num_circuits": len(circuits),
        "max_qubits": max(c.num_qubits for c in circuits),
        "toffoli_both_passes": toff,
    }
