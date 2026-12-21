"""Verified semantics-preserving compiler passes for kickmix IR (src/compiler/passes.py)."""
from __future__ import annotations

import heapq
from fractions import Fraction
from typing import Any

import kickmix as km
import numpy as np

from src.compiler.ir import (
    COND_FLAG,
    OP_BIT_INVERT,
    OP_BIT_STORE0,
    OP_BIT_STORE1,
    OP_CCX,
    OP_CCZ,
    OP_CSWAP,
    OP_CX,
    OP_CZ,
    OP_HMR,
    OP_INFO_TAG,
    OP_NEG,
    OP_POP_COND,
    OP_R,
    OP_SWAP,
    OP_X,
    OP_Z,
    OP_Z_POW,
    Q1_BASES,
    Q2_BASES,
    Q3_BASES,
    KickmixIR,
)

# 128-bit phase constants in units of 2^-127 half-turns (mod 2 half-turns = 2^128)
MOD_HALF_TURNS = 1 << 128
HALF_TURN_ONE = 1 << 127  # Z gate = 1.0 half-turn


def compact_qubits(ir: KickmixIR) -> KickmixIR:
    """Exact interval-graph coloring over qubit lifetimes (splitting at clean resets).

    Public register qubits remain pinned at their declared IDs so register
    schemas stay valid; non-public ancilla segments are packed into the minimum
    number of physical qubits via optimal left-edge coloring.
    """
    if ir.num_ops == 0 or ir.num_qubits == 0:
        return ir

    seg_q, seg_s, seg_e, seg_pub, _ = ir.compute_liveness_arrays()
    public_qs = ir.public_qubit_ids()

    anc_mask = ~seg_pub
    anc_q = seg_q[anc_mask].tolist()
    anc_s = seg_s[anc_mask].tolist()
    anc_e = seg_e[anc_mask].tolist()

    if not anc_q:
        new_nq = (max(public_qs) + 1) if public_qs else 0
        if new_nq == ir.num_qubits:
            return ir
        return KickmixIR(
            num_qubits=new_nq,
            num_bits=ir.num_bits,
            registers=list(ir.registers),
            opcodes=ir.opcodes.copy(),
            q3_0=ir.q3_0.copy(),
            q3_1=ir.q3_1.copy(),
            q3_2=ir.q3_2.copy(),
            q2_0=ir.q2_0.copy(),
            q2_1=ir.q2_1.copy(),
            q1_0=ir.q1_0.copy(),
            b_target=ir.b_target.copy(),
            b_cond=ir.b_cond.copy(),
            zpow_angles=ir.zpow_angles.copy(),
            info_tags=list(ir.info_tags),
        )

    # Sort ancilla intervals by (start, end, orig_idx) for exact left-edge coloring
    order = sorted(range(len(anc_q)), key=lambda i: (anc_s[i], anc_e[i], i))

    # Available colors: non-public integers 0, 1, 2, ...
    active_heap: list[tuple[int, int]] = []  # (end, color)
    free_colors: list[int] = []
    next_candidate = 0

    def alloc_color() -> int:
        nonlocal next_candidate
        if free_colors:
            return heapq.heappop(free_colors)
        while next_candidate in public_qs:
            next_candidate += 1
        c = next_candidate
        next_candidate += 1
        return c

    seg_color = [0] * len(anc_q)
    max_color = max(public_qs) if public_qs else -1
    for idx in order:
        s = anc_s[idx]
        e = anc_e[idx]
        while active_heap and active_heap[0][0] < s:
            _, freed = heapq.heappop(active_heap)
            heapq.heappush(free_colors, freed)
        color = alloc_color()
        seg_color[idx] = color
        if color > max_color:
            max_color = color
        heapq.heappush(active_heap, (e, color))

    new_num_qubits = max_color + 1

    # Build per-qubit segment lookup: since anc_q segments come sorted by (q, start)
    # from compute_liveness_arrays(), group endpoints & colors per original qubit.
    per_q_ends: dict[int, list[int]] = {}
    per_q_cols: dict[int, list[int]] = {}
    for q, e, c in zip(anc_q, anc_e, seg_color):
        per_q_ends.setdefault(q, []).append(e)
        per_q_cols.setdefault(q, []).append(c)

    # Check if every qubit is already trivially identity-mapped
    identity_ok = new_num_qubits == ir.num_qubits and all(
        all(c == q for c in cols) for q, cols in per_q_cols.items()
    )
    if identity_ok:
        return ir

    # Vectorized remapping: separate single-segment (constant map) vs multi-segment ancillas
    const_map = np.arange(ir.num_qubits, dtype=np.uint32)
    multi_qs: set[int] = set()
    for q, cols in per_q_cols.items():
        if len(cols) == 1 or len(set(cols)) == 1:
            const_map[q] = np.uint32(cols[0])
        else:
            multi_qs.add(q)

    base = ir.opcodes & np.uint8(0x7F)

    def remap_array(q_arr: np.ndarray, op_idx_arr: np.ndarray) -> np.ndarray:
        out = const_map[q_arr]
        if not multi_qs:
            return out
        # Only inspect positions touching multi-segment qubits
        q_list = q_arr.tolist()
        op_list = op_idx_arr.tolist()
        for pos, (q, op_i) in enumerate(zip(q_list, op_list)):
            if q in multi_qs:
                ends = per_q_ends[q]
                # Find first segment with op_i <= end
                # (binary search using bisect_left)
                lo, hi = 0, len(ends) - 1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if op_i <= ends[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                out[pos] = np.uint32(per_q_cols[q][lo])
        return out

    idx3 = np.flatnonzero(np.isin(base, Q3_BASES))
    idx2 = np.flatnonzero(np.isin(base, Q2_BASES))
    idx1 = np.flatnonzero(np.isin(base, Q1_BASES))

    return KickmixIR(
        num_qubits=new_num_qubits,
        num_bits=ir.num_bits,
        registers=list(ir.registers),
        opcodes=ir.opcodes.copy(),
        q3_0=remap_array(ir.q3_0, idx3),
        q3_1=remap_array(ir.q3_1, idx3),
        q3_2=remap_array(ir.q3_2, idx3),
        q2_0=remap_array(ir.q2_0, idx2),
        q2_1=remap_array(ir.q2_1, idx2),
        q1_0=remap_array(ir.q1_0, idx1),
        b_target=ir.b_target.copy(),
        b_cond=ir.b_cond.copy(),
        zpow_angles=ir.zpow_angles.copy(),
        info_tags=list(ir.info_tags),
    )


def _canonical_key(base: int, qubits: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    """Canonical operand tuple respecting gate symmetry for self-inverse matching."""
    if base in (OP_CZ, OP_SWAP):
        return (base, (min(qubits), max(qubits)))
    if base == OP_CCZ:
        return (base, tuple(sorted(qubits)))
    if base == OP_CCX:
        c0, c1, t = qubits
        return (base, (min(c0, c1), max(c0, c1), t))
    if base == OP_CSWAP:
        c, a, b = qubits
        return (base, (c, min(a, b), max(a, b)))
    return (base, qubits)


def _diagonal_commuting_qubits(base: int, qubits: tuple[int, ...]) -> tuple[int, ...]:
    """Return subset of `qubits` on which `base` commutes with diagonal Z/Z_POW gates."""
    if base in (OP_Z, OP_Z_POW, OP_CZ, OP_CCZ):
        return qubits
    if base == OP_CX:
        return (qubits[0],)  # control commutes with Z
    if base == OP_CCX:
        return (qubits[0], qubits[1])  # controls commute with Z
    if base == OP_CSWAP:
        return (qubits[0],)  # control commutes with Z
    return ()


def peephole_cancel(ir: KickmixIR, *, max_passes: int = 3) -> KickmixIR:
    """Cancel adjacent self-inverse gates and fuse/simplify commuting diagonal Z/Z_POW gates.

    Preserves condition contexts, ``HMR``/``R`` boundaries, and ``INFO_TAG`` markers.
    """
    if ir.num_ops == 0:
        return ir
    if ir.num_ops > 2_000_000:
        # Large-circuit guard: skip full Python expansion on 86M-op circuits
        return ir

    # Decode to flat instruction list: (opcode, args_tuple, b_target, b_cond, zpow_u128, tag_idx)
    op_list = ir.opcodes.tolist()
    q3_0, q3_1, q3_2 = ir.q3_0.tolist(), ir.q3_1.tolist(), ir.q3_2.tolist()
    q2_0, q2_1 = ir.q2_0.tolist(), ir.q2_1.tolist()
    q1_0 = ir.q1_0.tolist()
    bt_l, bc_l = ir.b_target.tolist(), ir.b_cond.tolist()
    zp_lo = ir.zpow_angles[:, 0].tolist() if len(ir.zpow_angles) else []
    zp_hi = ir.zpow_angles[:, 1].tolist() if len(ir.zpow_angles) else []

    insts: list[tuple[int, tuple[int, ...], int, int, int, int]] = []
    i3 = i2 = i1 = ibt = ibc = izp = itag = 0
    for op in op_list:
        bc = -1
        if op & COND_FLAG:
            bc = bc_l[ibc]
            ibc += 1
        base = op & 0x7F
        bt = -1
        zp = 0
        ti = -1
        qs: tuple[int, ...] = ()
        if op == 0x81 or base == OP_POP_COND or base == OP_NEG:
            pass
        elif base == OP_INFO_TAG:
            ti = itag
            itag += 1
        elif base in Q3_BASES:
            qs = (q3_0[i3], q3_1[i3], q3_2[i3])
            i3 += 1
        elif base in Q2_BASES:
            qs = (q2_0[i2], q2_1[i2])
            i2 += 1
        elif base == OP_HMR:
            qs = (q1_0[i1],)
            i1 += 1
            bt = bt_l[ibt]
            ibt += 1
        elif base == OP_Z_POW:
            qs = (q1_0[i1],)
            i1 += 1
            zp = zp_lo[izp] | (zp_hi[izp] << 64)
            izp += 1
        elif base in Q1_BASES:
            qs = (q1_0[i1],)
            i1 += 1
        elif base in (OP_BIT_STORE0, OP_BIT_STORE1, OP_BIT_INVERT):
            bt = bt_l[ibt]
            ibt += 1
        insts.append((op, qs, bt, bc, zp, ti))

    self_inverse_bases = {OP_X, OP_Z, OP_CX, OP_CZ, OP_SWAP, OP_CCX, OP_CCZ, OP_CSWAP}

    for _ in range(max_passes):
        changed = False
        # Pass 1: Fuse commuting Z / Z_POW per (qubit, cond_sig)
        # cond_sig is (tuple(cond_stack), bc)
        cond_stack: list[int] = []
        # pending_phase[q] = (cond_sig, phase_u128, emit_template_op_flag)
        pending: dict[int, tuple[tuple[tuple[int, ...], int], int]] = {}
        fused_insts: list[tuple[int, tuple[int, ...], int, int, int, int]] = []

        def flush_qubit(q: int) -> None:
            item = pending.pop(q, None)
            if item is None:
                return
            (_, bc_saved), phase = item
            phase %= MOD_HALF_TURNS
            if phase == 0:
                return
            if phase == HALF_TURN_ONE:
                op_out = OP_Z | (COND_FLAG if bc_saved >= 0 else 0)
                fused_insts.append((op_out, (q,), -1, bc_saved, 0, -1))
            else:
                op_out = OP_Z_POW | (COND_FLAG if bc_saved >= 0 else 0)
                fused_insts.append((op_out, (q,), -1, bc_saved, phase, -1))

        def flush_all() -> None:
            for q in sorted(list(pending.keys())):
                flush_qubit(q)

        def flush_cond_bit(bit_idx: int) -> None:
            if bit_idx < 0:
                return
            for q in list(pending.keys()):
                (c_tup, bc_saved), _ = pending[q]
                if bc_saved == bit_idx or bit_idx in c_tup:
                    flush_qubit(q)

        for inst in insts:
            op, qs, bt, bc, zp, ti = inst
            base = op & 0x7F
            sig = (tuple(cond_stack), bc)
            if op == 0x81:
                flush_all()
                cond_stack.append(bc)
                fused_insts.append(inst)
                continue
            if base == OP_POP_COND:
                flush_all()
                if cond_stack:
                    cond_stack.pop()
                fused_insts.append(inst)
                continue
            if base in (OP_BIT_STORE0, OP_BIT_STORE1, OP_BIT_INVERT):
                flush_cond_bit(bt)
                fused_insts.append(inst)
                continue
            if base in (OP_Z, OP_Z_POW):
                q = qs[0]
                add_phase = HALF_TURN_ONE if base == OP_Z else zp
                if q in pending:
                    prev_sig, prev_phase = pending[q]
                    if prev_sig == sig:
                        pending[q] = (sig, (prev_phase + add_phase) % MOD_HALF_TURNS)
                        changed = True
                        continue
                    flush_qubit(q)
                pending[q] = (sig, add_phase % MOD_HALF_TURNS)
                if base == OP_Z_POW and (add_phase % MOD_HALF_TURNS) in (0, HALF_TURN_ONE):
                    changed = True
                continue

            if base == OP_HMR:
                flush_cond_bit(bt)
            if qs:
                comm_qs = set(_diagonal_commuting_qubits(base, qs))
                for q in qs:
                    if q in pending:
                        prev_sig, _ = pending[q]
                        if q in comm_qs and prev_sig == sig:
                            continue
                        flush_qubit(q)
            fused_insts.append(inst)
        flush_all()

        # Pass 2: Cancel adjacent identical self-inverse gates on shared qubits + empty PUSH/POP
        alive = [True] * len(fused_insts)
        last_on_q: dict[int, list[int]] = {}
        c_stack: list[int] = []
        sig_at: list[tuple[tuple[int, ...], int]] = []
        push_stack: list[int] = []

        def clear_cond_bit(bit_idx: int) -> None:
            if bit_idx < 0:
                return
            for q in list(last_on_q.keys()):
                lst = last_on_q[q]
                if lst:
                    c_tup, bc_saved = sig_at[lst[-1]]
                    if bc_saved == bit_idx or bit_idx in c_tup:
                        last_on_q[q] = []

        for idx, inst in enumerate(fused_insts):
            op, qs, bt, bc, zp, ti = inst
            base = op & 0x7F
            sig = (tuple(c_stack), bc)
            sig_at.append(sig)
            if op == 0x81:
                c_stack.append(bc)
                push_stack.append(idx)
                continue
            if base == OP_POP_COND:
                if c_stack:
                    c_stack.pop()
                if push_stack:
                    p_idx = push_stack.pop()
                    # Check if no alive instructions exist between p_idx and idx
                    if all(not alive[k] for k in range(p_idx + 1, idx)):
                        alive[p_idx] = False
                        alive[idx] = False
                        changed = True
                continue
            if base == OP_NEG or base == OP_INFO_TAG:
                continue
            if base in (OP_BIT_STORE0, OP_BIT_STORE1, OP_BIT_INVERT):
                clear_cond_bit(bt)
                continue

            if base == OP_HMR:
                clear_cond_bit(bt)

            # Check if every qubit in qs sees the exact same last alive op
            if base in self_inverse_bases and qs:
                cand_lists = [last_on_q.get(q) for q in qs]
                if all(lst for lst in cand_lists):
                    prev_idx = cand_lists[0][-1]
                    if all(lst[-1] == prev_idx for lst in cand_lists[1:]):
                        p_op, p_qs, _, _, _, _ = fused_insts[prev_idx]
                        p_base = p_op & 0x7F
                        if (
                            (op & COND_FLAG) == (p_op & COND_FLAG)
                            and sig == sig_at[prev_idx]
                            and _canonical_key(base, qs) == _canonical_key(p_base, p_qs)
                        ):
                            alive[prev_idx] = False
                            alive[idx] = False
                            for q in qs:
                                last_on_q[q].pop()
                            changed = True
                            continue

            for q in qs:
                last_on_q.setdefault(q, []).append(idx)

        insts = [inst for ok, inst in zip(alive, fused_insts) if ok]
        if not changed:
            break

    # Re-encode flat insts back into SoA KickmixIR
    out_ops: list[int] = []
    oq3_0: list[int] = []
    oq3_1: list[int] = []
    oq3_2: list[int] = []
    oq2_0: list[int] = []
    oq2_1: list[int] = []
    oq1_0: list[int] = []
    obt: list[int] = []
    obc: list[int] = []
    ozp: list[tuple[int, int]] = []
    otags: list[str] = []

    for op, qs, bt, bc, zp, ti in insts:
        out_ops.append(op)
        if op & COND_FLAG:
            obc.append(bc)
        base = op & 0x7F
        if op == 0x81 or base == OP_POP_COND or base == OP_NEG:
            pass
        elif base == OP_INFO_TAG:
            otags.append(ir.info_tags[ti])
        elif base in Q3_BASES:
            oq3_0.append(qs[0])
            oq3_1.append(qs[1])
            oq3_2.append(qs[2])
        elif base in Q2_BASES:
            oq2_0.append(qs[0])
            oq2_1.append(qs[1])
        elif base == OP_HMR:
            oq1_0.append(qs[0])
            obt.append(bt)
        elif base == OP_Z_POW:
            oq1_0.append(qs[0])
            ozp.append((zp & 0xFFFFFFFFFFFFFFFF, (zp >> 64) & 0xFFFFFFFFFFFFFFFF))
        elif base in Q1_BASES:
            oq1_0.append(qs[0])
        elif base in (OP_BIT_STORE0, OP_BIT_STORE1, OP_BIT_INVERT):
            obt.append(bt)

    return KickmixIR(
        num_qubits=ir.num_qubits,
        num_bits=ir.num_bits,
        registers=list(ir.registers),
        opcodes=np.array(out_ops, dtype=np.uint8),
        q3_0=np.array(oq3_0, dtype="<u4"),
        q3_1=np.array(oq3_1, dtype="<u4"),
        q3_2=np.array(oq3_2, dtype="<u4"),
        q2_0=np.array(oq2_0, dtype="<u4"),
        q2_1=np.array(oq2_1, dtype="<u4"),
        q1_0=np.array(oq1_0, dtype="<u4"),
        b_target=np.array(obt, dtype="<u4"),
        b_cond=np.array(obc, dtype="<u4"),
        zpow_angles=np.array(ozp, dtype="<u8").reshape(-1, 2) if ozp else np.zeros((0, 2), dtype="<u8"),
        info_tags=otags,
    )


def differential_fuzz_check(
    orig_ir: KickmixIR,
    opt_ir: KickmixIR,
    *,
    num_inputs: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Mandatory gatekeeper: simulate original vs compiled circuits on edge-case + random inputs.

    Verifies exact agreement on:
    1. All public quantum output registers.
    2. Clean |0> state of all non-public workspace/ancilla qubits.
    3. Exact shot phase (both phase-flip flag and full fractional turn).
    Raises AssertionError on any mismatch.
    """
    orig_circ = orig_ir.to_kickmix_circuit()
    opt_circ = opt_ir.to_kickmix_circuit()

    orig_regs = orig_circ.register_data
    opt_regs = opt_circ.register_data
    if set(orig_regs) != set(opt_regs):
        raise AssertionError(f"Register set mismatch: {set(orig_regs)} vs {set(opt_regs)}")

    rng = np.random.default_rng(seed)

    # Identify public quantum and classical registers
    q_regs: list[tuple[str, Any, Any]] = []
    b_regs: list[tuple[str, Any, Any]] = []
    for name in sorted(orig_regs):
        r1 = list(orig_regs[name])
        r2 = list(opt_regs[name])
        if len(r1) != len(r2):
            raise AssertionError(f"Register {name!r} width mismatch: {len(r1)} vs {len(r2)}")
        if r1 and isinstance(r1[0], km.q):
            q_regs.append((name, orig_regs[name], opt_regs[name]))
        elif r1 and isinstance(r1[0], km.b):
            b_regs.append((name, orig_regs[name], opt_regs[name]))

    # Generate edge-case + random inputs for each register
    # First 4 shots: all-0, all-1, LSB=1, alternating 0101...
    def gen_bits(width: int) -> np.ndarray:
        arr = rng.integers(0, 2, size=(width, num_inputs), dtype=bool)
        if num_inputs >= 1:
            arr[:, 0] = False
        if num_inputs >= 2:
            arr[:, 1] = True
        if num_inputs >= 3 and width > 0:
            arr[:, 2] = False
            arr[0, 2] = True
        if num_inputs >= 4:
            arr[:, 3] = (np.arange(width) % 2) == 1
        return arr

    q_inputs = {name: gen_bits(len(r1)) for name, r1, _ in q_regs}
    b_inputs = {name: gen_bits(len(r1)) for name, r1, _ in b_regs}

    def run_sim(circ: km.Circuit, reg_q_map: dict[str, Any], reg_b_map: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray, list[Fraction]]:
        sim = km.Simulator(batch_size=num_inputs, debug_print=False, seed=seed, counting_operations=False)
        sim.use_same_registers_as(circ)
        for name, reg in reg_q_map.items():
            sim.write_across_shots(reg, q_inputs[name])
        for name, reg in reg_b_map.items():
            sim.write_across_shots(reg, b_inputs[name])
        sim.do(circ)
        outputs = {name: sim.read_across_shots(reg) for name, reg in reg_q_map.items()}
        pub_ids = {q.id for reg in reg_q_map.values() for q in reg}
        anc = [km.q(i) for i in range(circ.num_qubits) if i not in pub_ids]
        anc_vals = sim.read_across_shots(km.array(anc)) if anc else np.zeros((0, num_inputs), dtype=bool)
        phases = [Fraction(sim.read_shot_phase(i)) % 2 for i in range(num_inputs)]
        return outputs, anc_vals, phases

    out1, anc1, ph1 = run_sim(orig_circ, {n: r1 for n, r1, _ in q_regs}, {n: r1 for n, r1, _ in b_regs})
    out2, anc2, ph2 = run_sim(opt_circ, {n: r2 for n, _, r2 in q_regs}, {n: r2 for n, _, r2 in b_regs})

    for name in out1:
        if not np.array_equal(out1[name], out2[name]):
            raise AssertionError(f"Output register {name!r} mismatch between original and compiled circuits")
    if np.any(anc1):
        raise AssertionError("Original circuit left non-zero ancilla qubits")
    if np.any(anc2):
        raise AssertionError("Compiled circuit left non-zero ancilla qubits")
    for i, (p1, p2) in enumerate(zip(ph1, ph2)):
        if p1 != p2:
            raise AssertionError(f"Shot {i} phase mismatch: original={p1} vs compiled={p2}")

    return {
        "status": "PASS",
        "shots_checked": num_inputs,
        "orig_qubits": orig_circ.num_qubits,
        "opt_qubits": opt_circ.num_qubits,
        "orig_ops": len(orig_circ),
        "opt_ops": len(opt_circ),
    }


def compile_ir(ir: KickmixIR, *, fuzz_shots: int = 64) -> tuple[KickmixIR, dict[str, Any]]:
    """Run peephole_cancel + compact_qubits and verify via differential_fuzz_check."""
    step1 = peephole_cancel(ir)
    step2 = compact_qubits(step1)
    fuzz = differential_fuzz_check(ir, step2, num_inputs=fuzz_shots)
    return step2, fuzz
