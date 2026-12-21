"""Compact 1,798-qubit, <900k-Toffoli reversible Ping-Pong EEA + Split-Tower Forney DQI circuit builder.

Architecture:
- Tower basis GF(2^12) = GF(((2^2)^3)^2) from src/dqi/gf2_12.py applied once at entry/exit
  on S0..S69 (0 Toffolis) so all internal EEA arithmetic uses 45-CCX gf_mul_xor and 66-CCX
  gf_inv_with_hmr natively.
- 35-round classical-schedule Ping-Pong EEA in packed 72+72-word registers (reg_a, reg_b):
  - 4-bit halt_r (rounds 20..34) + 7-bit event slot (1-bit q1z/srcz + 6-bit round index)
  - Zero-history quotient uncomputation from reversed Bezout polynomial W stored at top of reg
  - Winner extraction + 6-bit barrel-shift alignment to fixed-position (omega[0..34], sigma[0..35])
- 4,095-position Chien search + 24-ancilla gated Forney phase kickback:
  - Evaluates sigma_odd^{-1} gated by is_sigma_zero via HMR-uncomputed d3_reg and 6-bit split
    tower output (lo then hi) with direct bilinear CZ phase application (~85.5 Toffolis/pos).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
KICKMIX_ROOT = REPO_ROOT / "data" / "raw" / "kickmix"
VERIFIER_ROOT = REPO_ROOT / "data" / "raw" / "verifiers" / "dqi"
for p in (str(REPO_ROOT), str(KICKMIX_ROOT), str(VERIFIER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kickmix as km
from src.dqi import gf2_12 as g

GF12 = km.GF2Field(12)
ALPHA = GF12.primitive_element  # 2


def _inv_gf2_elem(a: int) -> int:
    if a == 0:
        return 0
    return GF12.pow(a, 4094)


def _build_phase_tensors() -> tuple[np.ndarray, np.ndarray]:
    """Precompute Q_PHASE_LO (12, 12, 6) and Q_PHASE_HI (12, 12, 6) in {0, 1}.

    Maps (omega_std, sp_tower_half) -> standard GF(2^12) product bits for CZ phase.
    """
    std_m = np.zeros((12, 12, 12), dtype=np.uint8)
    for u in range(12):
        for v in range(12):
            prod = GF12.mul(1 << u, 1 << v)
            for k in range(12):
                std_m[k, u, v] = (prod >> k) & 1
    q_tower = np.einsum("kuv,vw->kuw", std_m, g.TO_KM_MATRIX) & 1
    return q_tower[:, :, :6].copy(), q_tower[:, :, 6:].copy()


def _build_gf6_mul_matrices() -> np.ndarray:
    """Return M6[j, u, v] in {0, 1} for _gf6_mul_xor in gf2_12 tower basis."""
    b = km.CircuitBuilder()
    qa = b.create_quantum_register(6, "qa")
    qb = b.create_quantum_register(6, "qb")
    qt = b.create_quantum_register(6, "qt")
    g._gf6_mul_xor(b, qa, qb, qt)
    c = b.finish_circuit()
    m6 = np.zeros((6, 6, 6), dtype=np.uint8)
    sim = km.Simulator(batch_size=36, debug_print=False)
    sim.use_same_registers_as(c)
    us = np.array([1 << (uv // 6) for uv in range(36)], dtype=np.uint64)
    vs = np.array([1 << (uv % 6) for uv in range(36)], dtype=np.uint64)
    a_bits = np.array([[(int(x) >> k) & 1 for x in us] for k in range(6)], dtype=bool)
    b_bits = np.array([[(int(x) >> k) & 1 for x in vs] for k in range(6)], dtype=bool)
    sim.write_across_shots(qa, a_bits)
    sim.write_across_shots(qb, b_bits)
    sim.do(c)
    out = sim.read_across_shots(qt)
    for uv in range(36):
        u, v = uv // 6, uv % 6
        for j in range(6):
            m6[j, u, v] = int(out[j, uv])
    return m6


Q_PHASE_LO, Q_PHASE_HI = _build_phase_tensors()
M6_TOWER = _build_gf6_mul_matrices()


# Precompute nonzero (u, v) index lists for fast circuit generation across 4,095 Forney steps
_Q_LO_PAIRS = [[list(zip(*np.nonzero(Q_PHASE_LO[k]))) for k in range(12)]]
_Q_LO_PAIRS = [(k, [(int(u), int(v)) for u, v in zip(*np.nonzero(Q_PHASE_LO[k]))]) for k in range(12)]
_Q_HI_PAIRS = [(k, [(int(u), int(v)) for u, v in zip(*np.nonzero(Q_PHASE_HI[k]))]) for k in range(12)]
_M6_PAIRS = [[(int(u), int(v)) for u, v in zip(*np.nonzero(M6_TOWER[j]))] for j in range(6)]


def _cswap_word(builder: km.CircuitBuilder, ctrl, a: Sequence, b: Sequence) -> None:
    for i in range(12):
        builder.cswap(ctrl, a[i], b[i])


def _swap_word(builder: km.CircuitBuilder, a: Sequence, b: Sequence) -> None:
    for i in range(12):
        builder.swap(a[i], b[i])


def _cx_word(builder: km.CircuitBuilder, src: Sequence, dst: Sequence) -> None:
    for i in range(12):
        builder.cx(src[i], dst[i])


def _mask_word(builder: km.CircuitBuilder, ctrl, src: Sequence, dst: Sequence) -> None:
    """XOR (ctrl & src) into dst (12 CCX)."""
    for i in range(12):
        builder.ccx(ctrl, src[i], dst[i])


def _is_equal_const(builder: km.CircuitBuilder, wires: Sequence, val: int, target) -> None:
    """XOR (wires == val) into target using HMR uncomputation (w-1 CCX for w >= 3)."""
    w = len(wires)
    for i in range(w):
        if ((val >> i) & 1) == 0:
            builder.x(wires[i])
    if w == 1:
        builder.cx(wires[0], target)
    elif w == 2:
        builder.ccx(wires[0], wires[1], target)
    else:
        scr = builder.alloc_qubits(w - 2)
        hmr_bit = builder.alloc_bits(1)[0]
        builder.ccx(wires[0], wires[1], scr[0])
        for i in range(2, w - 1):
            builder.ccx(scr[i - 2], wires[i], scr[i - 1])
        builder.ccx(scr[w - 3], wires[w - 1], target)
        for i in range(w - 2, 1, -1):
            builder.hmr(scr[i - 1], hmr_bit)
            builder.push_condition(hmr_bit)
            builder.cz(scr[i - 2], wires[i])
            builder.pop_condition()
        builder.hmr(scr[0], hmr_bit)
        builder.push_condition(hmr_bit)
        builder.cz(wires[0], wires[1])
        builder.pop_condition()
        builder.bit_store(hmr_bit, False)
        builder.free(hmr_bit)
        builder.free(scr)
    for i in range(w):
        if ((val >> i) & 1) == 0:
            builder.x(wires[i])


def _is_all_zero_12(builder: km.CircuitBuilder, w12: Sequence, target) -> None:
    """XOR (w12 == 0) into target using 10 tree scratch qubits and HMR uncomputation (11 CCX)."""
    for i in range(12):
        builder.x(w12[i])
    t = builder.alloc_qubits(10)
    hmr_bit = builder.alloc_bits(1)[0]
    for i in range(6):
        builder.ccx(w12[2 * i], w12[2 * i + 1], t[i])
    builder.ccx(t[0], t[1], t[6])
    builder.ccx(t[2], t[3], t[7])
    builder.ccx(t[4], t[5], t[8])
    builder.ccx(t[6], t[7], t[9])
    builder.ccx(t[8], t[9], target)
    builder.hmr(t[9], hmr_bit)
    builder.push_condition(hmr_bit)
    builder.cz(t[6], t[7])
    builder.pop_condition()
    builder.hmr(t[8], hmr_bit)
    builder.push_condition(hmr_bit)
    builder.cz(t[4], t[5])
    builder.pop_condition()
    builder.hmr(t[7], hmr_bit)
    builder.push_condition(hmr_bit)
    builder.cz(t[2], t[3])
    builder.pop_condition()
    builder.hmr(t[6], hmr_bit)
    builder.push_condition(hmr_bit)
    builder.cz(t[0], t[1])
    builder.pop_condition()
    for i in range(5, -1, -1):
        builder.hmr(t[i], hmr_bit)
        builder.push_condition(hmr_bit)
        builder.cz(w12[2 * i], w12[2 * i + 1])
        builder.pop_condition()
    builder.bit_store(hmr_bit, False)
    builder.free(hmr_bit)
    builder.free(t)
    for i in range(12):
        builder.x(w12[i])


def _is_all_zero_words(builder: km.CircuitBuilder, words: Sequence[Sequence], target) -> None:
    """XOR (all words == 0) into target. Uses 1+len+len-2+10 <= 38 scratch qubits."""
    m = len(words)
    if m == 1:
        _is_all_zero_12(builder, words[0], target)
        return
    wz = builder.alloc_qubits(m)
    for k in range(m):
        _is_all_zero_12(builder, words[k], wz[k])
    _is_equal_const(builder, wz, (1 << m) - 1, target)
    for k in range(m - 1, -1, -1):
        _is_all_zero_12(builder, words[k], wz[k])
    builder.free(wz)


def _hmr_uncompute_gf6_mul(builder: km.CircuitBuilder, x_a: Sequence, d_reg: Sequence, sp_half: Sequence, hmr_bit, xor_x1: Sequence | None = None) -> None:
    for j in range(6):
        builder.hmr(sp_half[j], hmr_bit)
        builder.push_condition(hmr_bit)
        for u, v in _M6_PAIRS[j]:
            builder.cz(x_a[u], d_reg[v])
            if xor_x1 is not None:
                builder.cz(xor_x1[u], d_reg[v])
        builder.pop_condition()


def _forney_phase_core(builder: km.CircuitBuilder, sigma_odd_tower: Sequence, omega_eval_std: Sequence, is_sigma_zero, mask_bits) -> None:
    """27-ancilla gated Forney inverse + split bilinear CZ phase (69 static Toffolis)."""
    n_reg = builder.alloc_qubits(6)
    n3_reg = builder.alloc_qubits(3)
    d3_reg = builder.alloc_qubits(3)
    mz = builder.alloc_qubits(3)
    hmr_bit = builder.alloc_bits(1)[0]

    x0, x1 = sigma_odd_tower[:6], sigma_odd_tower[6:]

    g._gf6_mul_xor(builder, x0, x1, n_reg)
    builder.cx(x0[0], n_reg[0]); builder.cx(x0[1], n_reg[0]); builder.cx(x0[1], n_reg[1])
    builder.cx(x0[2], n_reg[4]); builder.cx(x0[3], n_reg[4]); builder.cx(x0[3], n_reg[5])
    builder.cx(x0[4], n_reg[2]); builder.cx(x0[5], n_reg[2]); builder.cx(x0[5], n_reg[3])
    builder.cx(x0[4], n_reg[4]); builder.cx(x0[5], n_reg[4]); builder.cx(x0[5], n_reg[5])
    builder.cx(x1[1], n_reg[0]); builder.cx(x1[0], n_reg[1])
    builder.cx(x1[3], n_reg[4]); builder.cx(x1[2], n_reg[5])
    builder.cx(x1[5], n_reg[2]); builder.cx(x1[4], n_reg[3])
    builder.cx(x1[5], n_reg[4]); builder.cx(x1[4], n_reg[5])

    y0 = [n_reg[0], n_reg[2], n_reg[4]]
    y1 = [n_reg[1], n_reg[3], n_reg[5]]
    g._gf3_mul_xor(builder, y0, y1, n3_reg)
    for src in (y0, y1):
        builder.cx(src[0], n3_reg[0])
        builder.cx(src[2], n3_reg[1])
        builder.cx(src[1], n3_reg[2])
        builder.cx(src[2], n3_reg[2])

    for i in range(3):
        builder.ccx(is_sigma_zero, n3_reg[i], mz[i])

    builder.ccx(mz[1], mz[2], d3_reg[0])
    builder.ccx(mz[0], mz[1], d3_reg[1])
    builder.ccx(mz[0], mz[2], d3_reg[2])
    builder.cx(mz[0], d3_reg[0]); builder.cx(mz[1], d3_reg[0]); builder.cx(mz[2], d3_reg[0])
    builder.cx(mz[2], d3_reg[1])
    builder.cx(mz[1], d3_reg[2]); builder.cx(mz[2], d3_reg[2])

    d_reg = builder.alloc_qubits(6)
    d_y0 = [d_reg[0], d_reg[2], d_reg[4]]
    d_y1 = [d_reg[1], d_reg[3], d_reg[5]]
    for i in range(3):
        builder.cx(y1[i], y0[i])
    g._gf3_mul_xor(builder, y0, d3_reg, d_y0)
    for i in range(3):
        builder.cx(y1[i], y0[i])
    g._gf3_mul_xor(builder, y1, d3_reg, d_y1)

    sp_half = builder.alloc_qubits(6)
    for i in range(6):
        builder.cx(x1[i], x0[i])
    g._gf6_mul_xor(builder, x0, d_reg, sp_half)
    for i in range(6):
        builder.cx(x1[i], x0[i])
    for k, pairs in _Q_LO_PAIRS:
        if pairs:
            builder.push_condition(mask_bits[k])
            for u, v in pairs:
                builder.cz(omega_eval_std[u], sp_half[v])
            builder.pop_condition()
    _hmr_uncompute_gf6_mul(builder, x0, d_reg, sp_half, hmr_bit, xor_x1=x1)

    g._gf6_mul_xor(builder, x1, d_reg, sp_half)
    for k, pairs in _Q_HI_PAIRS:
        if pairs:
            builder.push_condition(mask_bits[k])
            for u, v in pairs:
                builder.cz(omega_eval_std[u], sp_half[v])
            builder.pop_condition()
    _hmr_uncompute_gf6_mul(builder, x1, d_reg, sp_half, hmr_bit, xor_x1=None)
    builder.free(sp_half)

    nd3_wires = list(n_reg) + list(d3_reg)
    for j in range(6):
        g._emit_hmr_phase_fix(builder, d_reg[j], nd3_wires, g._QPOLYS_D[j], hmr_bit)
    builder.free(d_reg)

    builder.hmr(d3_reg[0], hmr_bit)
    builder.push_condition(hmr_bit)
    builder.z(mz[0]); builder.z(mz[1]); builder.z(mz[2])
    builder.cz(mz[1], mz[2])
    builder.pop_condition()
    builder.hmr(d3_reg[1], hmr_bit)
    builder.push_condition(hmr_bit)
    builder.z(mz[2])
    builder.cz(mz[0], mz[1])
    builder.pop_condition()
    builder.hmr(d3_reg[2], hmr_bit)
    builder.push_condition(hmr_bit)
    builder.z(mz[1]); builder.z(mz[2])
    builder.cz(mz[0], mz[2])
    builder.pop_condition()
    builder.free(d3_reg)

    for i in range(3):
        builder.hmr(mz[i], hmr_bit)
        builder.push_condition(hmr_bit)
        builder.cz(is_sigma_zero, n3_reg[i])
        builder.pop_condition()
    builder.free(mz)

    for j in range(3):
        g._emit_hmr_phase_fix(builder, n3_reg[j], n_reg, g._QPOLYS_N3[j], hmr_bit)
    builder.free(n3_reg)
    for j in range(6):
        g._emit_hmr_phase_fix(builder, n_reg[j], sigma_odd_tower, g._QPOLYS_N[j], hmr_bit)
    builder.free(n_reg)

    builder.bit_store(hmr_bit, False)
    builder.free(hmr_bit)


def _eea_forward(
    builder: km.CircuitBuilder,
    reg_a: list[Sequence],
    reg_b: list[Sequence],
    halt_r: Sequence,
    ev_type,
    ev_r: Sequence,
) -> None:
    """Run 35-round Ping-Pong EEA in GF(8)^4 tower basis on packed 72-word registers."""
    halt_start = 18

    for r in range(35):
        tgt = reg_a if (r % 2 == 0) else reg_b
        src = reg_b if (r % 2 == 0) else reg_a
        top_t = 70 - r
        top_s = 69 - r

        # Halt trigger & active_r for r >= halt_start (18)
        if r == halt_start:
            is_lt35 = builder.alloc_qubits(1)[0]
            wz = builder.alloc_qubits(top_s + 1 - 35)
            for idx_w, w_reg in enumerate(src[35 : top_s + 1]):
                _is_all_zero_12(builder, w_reg, wz[idx_w])
            _is_equal_const(builder, wz, (1 << len(wz)) - 1, is_lt35)
            builder.cx(is_lt35, halt_r[0])  # r - 17 == 1
            builder.cx(halt_r[0], is_lt35)
            for idx_w in range(len(wz) - 1, -1, -1):
                _is_all_zero_12(builder, src[35 + idx_w], wz[idx_w])
            builder.free(wz)
            builder.free(is_lt35)
            active_r = builder.alloc_qubits(1)[0]
            builder.x(active_r)
            builder.cx(halt_r[0], active_r)
        elif r > halt_start:
            active_r = builder.alloc_qubits(1)[0]
            _is_equal_const(builder, halt_r, 0, active_r)  # active_r == is_nh before update
            is_lt35 = builder.alloc_qubits(1)[0]
            trig = builder.alloc_qubits(1)[0]
            m_w = top_s + 1 - 35
            if m_w == 1:
                _is_all_zero_12(builder, src[35], is_lt35)
                builder.ccx(active_r, is_lt35, trig)
                _is_all_zero_12(builder, src[35], is_lt35)
            else:
                wz = builder.alloc_qubits(m_w)
                for idx_w, w_reg in enumerate(src[35 : top_s + 1]):
                    _is_all_zero_12(builder, w_reg, wz[idx_w])
                _is_equal_const(builder, wz, (1 << m_w) - 1, is_lt35)
                builder.ccx(active_r, is_lt35, trig)
                _is_equal_const(builder, wz, (1 << m_w) - 1, is_lt35)
                for idx_w in range(m_w - 1, -1, -1):
                    _is_all_zero_12(builder, src[35 + idx_w], wz[idx_w])
                builder.free(wz)
            builder.free(is_lt35)
            val_h = r - 17
            for b_idx in range(5):
                if (val_h >> b_idx) & 1:
                    builder.cx(trig, halt_r[b_idx])
            builder.cx(trig, active_r)  # active_r now equals (new halt_r == 0)
            _is_equal_const(builder, halt_r, val_h, trig)
            builder.free(trig)
        else:
            active_r = None

        # 1. srcz check & shift (r < 34)
        if r < 34:
            if active_r is not None:
                src_z_raw = builder.alloc_qubits(1)[0]
                is_srcz = builder.alloc_qubits(1)[0]
                _is_all_zero_12(builder, src[top_s], src_z_raw)
                builder.ccx(active_r, src_z_raw, is_srcz)
                _is_all_zero_12(builder, src[top_s], src_z_raw)
                builder.free(src_z_raw)
            else:
                is_srcz = builder.alloc_qubits(1)[0]
                _is_all_zero_12(builder, src[top_s], is_srcz)

            for i in range(top_s - 1, -1, -1):
                _cswap_word(builder, is_srcz, src[i], src[i + 1])

            builder.cx(is_srcz, ev_type)
            for b_idx in range(6):
                if ((r + 1) >> b_idx) & 1:
                    builder.cx(is_srcz, ev_r[b_idx])
            ev_eq = builder.alloc_qubits(1)[0]
            _is_equal_const(builder, ev_r, r + 1, ev_eq)
            builder.ccx(ev_eq, ev_type, is_srcz)
            _is_equal_const(builder, ev_r, r + 1, ev_eq)
            builder.free(ev_eq)
            builder.free(is_srcz)

        # 2. inv_s, q_1, q_0, R_tgt update
        inv_s = builder.alloc_qubits(12)
        g.gf_inv_with_hmr(builder, src[top_s], inv_s, in_gf8_basis=True)

        q1 = builder.alloc_qubits(12)
        if r == 0:
            _cx_word(builder, inv_s, q1)
            for i in range(top_s):
                g.gf_mul_xor_42(builder, q1, src[i], tgt[i + 1], in_gf8_basis=True)
        else:
            if active_r is not None:
                tgt_m = builder.alloc_qubits(12)
                _mask_word(builder, active_r, tgt[top_t], tgt_m)
                g.gf_mul_xor_42(builder, tgt_m, inv_s, q1, in_gf8_basis=True)
                _mask_word(builder, active_r, tgt[top_t], tgt_m)
                builder.free(tgt_m)
            else:
                g.gf_mul_xor_42(builder, tgt[top_t], inv_s, q1, in_gf8_basis=True)
            for i in range(top_s + 1):
                g.gf_mul_xor_42(builder, q1, src[i], tgt[i + 1], in_gf8_basis=True)

        q0 = builder.alloc_qubits(12)
        if active_r is not None:
            tgt_m = builder.alloc_qubits(12)
            _mask_word(builder, active_r, tgt[top_t - 1], tgt_m)
            g.gf_mul_xor_42(builder, tgt_m, inv_s, q0, in_gf8_basis=True)
            _mask_word(builder, active_r, tgt[top_t - 1], tgt_m)
            builder.free(tgt_m)
        else:
            g.gf_mul_xor_42(builder, tgt[top_t - 1], inv_s, q0, in_gf8_basis=True)

        g.gf_inv_with_hmr(builder, src[top_s], inv_s, in_gf8_basis=True)
        builder.free(inv_s)

        for i in range(top_s + 1):
            g.gf_mul_xor_42(builder, q0, src[i], tgt[i], in_gf8_basis=True)

        # 3. W_tgt update & q_1, q_0 uncomputation
        if r == 0:
            _cx_word(builder, q1, tgt[71])
            _cx_word(builder, q0, tgt[70])
            _cx_word(builder, tgt[71], q1)
            _cx_word(builder, tgt[70], q0)
            builder.free(q0)
            builder.free(q1)
        else:
            is_q1z = builder.alloc_qubits(1)[0]
            if active_r is not None:
                q1z_raw = builder.alloc_qubits(1)[0]
                _is_all_zero_12(builder, q1, q1z_raw)
                builder.ccx(active_r, q1z_raw, is_q1z)
                _is_all_zero_12(builder, q1, q1z_raw)
                builder.free(q1z_raw)
            else:
                _is_all_zero_12(builder, q1, is_q1z)
            for b_idx in range(6):
                if ((r + 1) >> b_idx) & 1:
                    builder.cx(is_q1z, ev_r[b_idx])

            was_srcz = builder.alloc_qubits(1)[0]
            if r < 34:
                ev_eq = builder.alloc_qubits(1)[0]
                _is_equal_const(builder, ev_r, r + 1, ev_eq)
                builder.ccx(ev_eq, ev_type, was_srcz)
                _is_equal_const(builder, ev_r, r + 1, ev_eq)
                builder.free(ev_eq)

            if r >= 2:
                shift2 = builder.alloc_qubits(1)[0]
                shift1 = builder.alloc_qubits(1)[0]
                if active_r is not None:
                    builder.x(is_q1z)
                    builder.ccx(active_r, is_q1z, shift2)
                    builder.x(is_q1z)
                else:
                    builder.x(shift2)
                    builder.cx(is_q1z, shift2)
                builder.cx(is_q1z, shift1)
                builder.cx(was_srcz, shift1)

                w_cap = min(r, 35)
                for k in range(w_cap, -1, -1):
                    if 71 - (k + 1) >= 0:
                        _cswap_word(builder, shift1, tgt[71 - k], tgt[71 - (k + 1)])
                for k in range(w_cap, -1, -1):
                    if 71 - (k + 2) >= 0:
                        _cswap_word(builder, shift2, tgt[71 - k], tgt[71 - (k + 2)])

                builder.cx(was_srcz, shift1)
                builder.cx(is_q1z, shift1)
                if active_r is not None:
                    builder.x(is_q1z)
                    builder.ccx(active_r, is_q1z, shift2)
                    builder.x(is_q1z)
                else:
                    builder.x(shift2)
                    builder.cx(is_q1z, shift2)
                builder.free(shift1)
                builder.free(shift2)

            if r == 1:
                r0_srcz = builder.alloc_qubits(1)[0]
                _ev1 = builder.alloc_qubits(1)[0]
                _is_equal_const(builder, ev_r, 1, _ev1)
                builder.ccx(_ev1, ev_type, r0_srcz)
                _is_equal_const(builder, ev_r, 1, _ev1)
                builder.free(_ev1)
                d1 = builder.alloc_qubits(1)[0]
                d3 = builder.alloc_qubits(1)[0]
                d2 = builder.alloc_qubits(1)[0]
                builder.cx(is_q1z, d1)
                builder.cx(r0_srcz, d3)
                builder.cx(was_srcz, d3)
                builder.x(d2); builder.cx(d1, d2); builder.cx(d3, d2)
                builder.cx(d1, tgt[71 - 1][0])
                builder.cx(d2, tgt[71 - 2][0])
                builder.cx(d3, tgt[71 - 3][0])
                builder.x(d2); builder.cx(d1, d2); builder.cx(d3, d2)
                builder.cx(was_srcz, d3); builder.cx(r0_srcz, d3); builder.cx(is_q1z, d1)
                builder.free(d2); builder.free(d3); builder.free(d1)
                _ev1 = builder.alloc_qubits(1)[0]
                _is_equal_const(builder, ev_r, 1, _ev1)
                builder.ccx(_ev1, ev_type, r0_srcz)
                _is_equal_const(builder, ev_r, 1, _ev1)
                builder.free(_ev1); builder.free(r0_srcz)

            if r < 34:
                ev_eq = builder.alloc_qubits(1)[0]
                _is_equal_const(builder, ev_r, r + 1, ev_eq)
                builder.ccx(ev_eq, ev_type, was_srcz)
                _is_equal_const(builder, ev_r, r + 1, ev_eq)
                builder.free(ev_eq)
            builder.free(was_srcz)

            _cswap_word(builder, is_q1z, q1, q0)

            w_len_src = 2 if r == 1 else min(r + 2, 36)
            for k in range(w_len_src):
                if 71 - (k + 1) >= 0:
                    g.gf_mul_xor_42(builder, q0, src[71 - k], tgt[71 - (k + 1)], in_gf8_basis=True)
            for k in range(w_len_src):
                if k != 1:
                    g.gf_mul_xor_42(builder, q1, src[71 - k], tgt[71 - k], in_gf8_basis=True)

            inv_w = builder.alloc_qubits(12)
            g.gf_inv_with_hmr(builder, src[71], inv_w, in_gf8_basis=True)

            cond_q0 = builder.alloc_qubits(1)[0]
            if active_r is not None:
                builder.x(is_q1z)
                builder.ccx(active_r, is_q1z, cond_q0)
                builder.x(is_q1z)
            else:
                builder.x(cond_q0); builder.cx(is_q1z, cond_q0)

            t_m = builder.alloc_qubits(12)
            _mask_word(builder, cond_q0, tgt[70], t_m)
            g.gf_mul_xor_42(builder, t_m, inv_w, q0, in_gf8_basis=True)
            _mask_word(builder, cond_q0, tgt[70], t_m)

            if active_r is not None:
                builder.x(is_q1z)
                builder.ccx(active_r, is_q1z, cond_q0)
                builder.x(is_q1z)
            else:
                builder.cx(is_q1z, cond_q0); builder.x(cond_q0)
            builder.free(cond_q0)
            builder.free(q0)

            # Now apply k=1 (q1 * src[70] -> tgt[70]) AFTER q0 is freed!
            g.gf_mul_xor_42(builder, q1, src[70], tgt[70], in_gf8_basis=True)

            if active_r is not None:
                _mask_word(builder, active_r, tgt[71], t_m)
                g.gf_mul_xor_42(builder, t_m, inv_w, q1, in_gf8_basis=True)
                _mask_word(builder, active_r, tgt[71], t_m)
            else:
                g.gf_mul_xor_42(builder, tgt[71], inv_w, q1, in_gf8_basis=True)
            builder.free(t_m)
            builder.free(q1)

            g.gf_inv_with_hmr(builder, src[71], inv_w, in_gf8_basis=True)
            builder.free(inv_w)

            ev_eq = builder.alloc_qubits(1)[0]
            _is_equal_const(builder, ev_r, r + 1, ev_eq)
            builder.x(ev_type)
            builder.ccx(ev_eq, ev_type, is_q1z)
            builder.x(ev_type)
            _is_equal_const(builder, ev_r, r + 1, ev_eq)
            builder.free(ev_eq)
            builder.free(is_q1z)

        if active_r is not None:
            if r == halt_start:
                builder.cx(halt_r[0], active_r)
                builder.x(active_r)
            else:
                _is_equal_const(builder, halt_r, 0, active_r)
            builder.free(active_r)


def _eea_reverse(
    builder: km.CircuitBuilder,
    reg_a: list[Sequence],
    reg_b: list[Sequence],
    halt_r: Sequence,
    ev_type,
    ev_r: Sequence,
) -> None:
    """Exact reverse of 35-round Ping-Pong EEA in GF(8)^4 tower basis."""
    halt_start = 18

    for r in range(34, -1, -1):
        tgt = reg_a if (r % 2 == 0) else reg_b
        src = reg_b if (r % 2 == 0) else reg_a
        top_t = 70 - r
        top_s = 69 - r

        if r == halt_start:
            active_r = builder.alloc_qubits(1)[0]
            builder.x(active_r)
            builder.cx(halt_r[0], active_r)
        elif r > halt_start:
            active_r = builder.alloc_qubits(1)[0]
            _is_equal_const(builder, halt_r, 0, active_r)
        else:
            active_r = None

        q1 = builder.alloc_qubits(12)
        q0 = builder.alloc_qubits(12)

        # Reverse Step 3: recompute q1, q0 from W_tgt & W_src and undo W_tgt
        if r == 0:
            _cx_word(builder, tgt[71], q1)
            _cx_word(builder, tgt[70], q0)
            _cx_word(builder, q1, tgt[71])
            _cx_word(builder, q0, tgt[70])
        else:
            is_q1z = builder.alloc_qubits(1)[0]
            ev_eq = builder.alloc_qubits(1)[0]
            _is_equal_const(builder, ev_r, r + 1, ev_eq)
            builder.x(ev_type)
            builder.ccx(ev_eq, ev_type, is_q1z)
            builder.x(ev_type)
            _is_equal_const(builder, ev_r, r + 1, ev_eq)
            builder.free(ev_eq)

            inv_w = builder.alloc_qubits(12)
            g.gf_inv_with_hmr(builder, src[71], inv_w, in_gf8_basis=True)

            t_m = builder.alloc_qubits(12)
            if active_r is not None:
                _mask_word(builder, active_r, tgt[71], t_m)
                g.gf_mul_xor_42(builder, t_m, inv_w, q1, in_gf8_basis=True)
                _mask_word(builder, active_r, tgt[71], t_m)
            else:
                g.gf_mul_xor_42(builder, tgt[71], inv_w, q1, in_gf8_basis=True)

            # Undo k=1 (q1 * src[70] -> tgt[70]) FIRST so tgt[70] only holds q0 * src[71]!
            g.gf_mul_xor_42(builder, q1, src[70], tgt[70], in_gf8_basis=True)

            cond_q0 = builder.alloc_qubits(1)[0]
            if active_r is not None:
                builder.x(is_q1z)
                builder.ccx(active_r, is_q1z, cond_q0)
                builder.x(is_q1z)
            else:
                builder.x(cond_q0); builder.cx(is_q1z, cond_q0)

            _mask_word(builder, cond_q0, tgt[70], t_m)
            g.gf_mul_xor_42(builder, t_m, inv_w, q0, in_gf8_basis=True)
            _mask_word(builder, cond_q0, tgt[70], t_m)

            if active_r is not None:
                builder.x(is_q1z)
                builder.ccx(active_r, is_q1z, cond_q0)
                builder.x(is_q1z)
            else:
                builder.cx(is_q1z, cond_q0); builder.x(cond_q0)
            builder.free(cond_q0)
            builder.free(t_m)

            g.gf_inv_with_hmr(builder, src[71], inv_w, in_gf8_basis=True)
            builder.free(inv_w)

            w_len_src = 2 if r == 1 else min(r + 2, 36)
            for k in range(w_len_src - 1, -1, -1):
                if k != 1:
                    g.gf_mul_xor_42(builder, q1, src[71 - k], tgt[71 - k], in_gf8_basis=True)
            for k in range(w_len_src - 1, -1, -1):
                if 71 - (k + 1) >= 0:
                    g.gf_mul_xor_42(builder, q0, src[71 - k], tgt[71 - (k + 1)], in_gf8_basis=True)

            _cswap_word(builder, is_q1z, q1, q0)

            was_srcz = builder.alloc_qubits(1)[0]
            if r < 34:
                ev_eq = builder.alloc_qubits(1)[0]
                _is_equal_const(builder, ev_r, r + 1, ev_eq)
                builder.ccx(ev_eq, ev_type, was_srcz)
                _is_equal_const(builder, ev_r, r + 1, ev_eq)
                builder.free(ev_eq)

            if r == 1:
                r0_srcz = builder.alloc_qubits(1)[0]
                _ev1 = builder.alloc_qubits(1)[0]
                _is_equal_const(builder, ev_r, 1, _ev1)
                builder.ccx(_ev1, ev_type, r0_srcz)
                _is_equal_const(builder, ev_r, 1, _ev1)
                builder.free(_ev1)
                d1 = builder.alloc_qubits(1)[0]
                d3 = builder.alloc_qubits(1)[0]
                d2 = builder.alloc_qubits(1)[0]
                builder.cx(is_q1z, d1)
                builder.cx(r0_srcz, d3)
                builder.cx(was_srcz, d3)
                builder.x(d2); builder.cx(d1, d2); builder.cx(d3, d2)
                builder.cx(d1, tgt[71 - 1][0])
                builder.cx(d2, tgt[71 - 2][0])
                builder.cx(d3, tgt[71 - 3][0])
                builder.x(d2); builder.cx(d1, d2); builder.cx(d3, d2)
                builder.cx(was_srcz, d3); builder.cx(r0_srcz, d3); builder.cx(is_q1z, d1)
                builder.free(d2); builder.free(d3); builder.free(d1)
                _ev1 = builder.alloc_qubits(1)[0]
                _is_equal_const(builder, ev_r, 1, _ev1)
                builder.ccx(_ev1, ev_type, r0_srcz)
                _is_equal_const(builder, ev_r, 1, _ev1)
                builder.free(_ev1); builder.free(r0_srcz)

            if r >= 2:
                shift2 = builder.alloc_qubits(1)[0]
                shift1 = builder.alloc_qubits(1)[0]
                if active_r is not None:
                    builder.x(is_q1z)
                    builder.ccx(active_r, is_q1z, shift2)
                    builder.x(is_q1z)
                else:
                    builder.x(shift2)
                    builder.cx(is_q1z, shift2)
                builder.cx(is_q1z, shift1)
                builder.cx(was_srcz, shift1)

                w_cap = min(r, 35)
                for k in range(0, w_cap + 1):
                    if 71 - (k + 2) >= 0:
                        _cswap_word(builder, shift2, tgt[71 - k], tgt[71 - (k + 2)])
                for k in range(0, w_cap + 1):
                    if 71 - (k + 1) >= 0:
                        _cswap_word(builder, shift1, tgt[71 - k], tgt[71 - (k + 1)])

                builder.cx(was_srcz, shift1)
                builder.cx(is_q1z, shift1)
                if active_r is not None:
                    builder.x(is_q1z)
                    builder.ccx(active_r, is_q1z, shift2)
                    builder.x(is_q1z)
                else:
                    builder.x(shift2)
                    builder.cx(is_q1z, shift2)
                builder.free(shift1)
                builder.free(shift2)

            if r < 34:
                ev_eq = builder.alloc_qubits(1)[0]
                _is_equal_const(builder, ev_r, r + 1, ev_eq)
                builder.ccx(ev_eq, ev_type, was_srcz)
                _is_equal_const(builder, ev_r, r + 1, ev_eq)
                builder.free(ev_eq)
            builder.free(was_srcz)

            for b_idx in range(6):
                if ((r + 1) >> b_idx) & 1:
                    builder.cx(is_q1z, ev_r[b_idx])
            if active_r is not None:
                q1z_raw = builder.alloc_qubits(1)[0]
                _is_all_zero_12(builder, q1, q1z_raw)
                builder.ccx(active_r, q1z_raw, is_q1z)
                _is_all_zero_12(builder, q1, q1z_raw)
                builder.free(q1z_raw)
            else:
                _is_all_zero_12(builder, q1, is_q1z)
            builder.free(is_q1z)

        # Reverse Step 2: R_tgt, q0, q1, inv_s
        for i in range(top_s, -1, -1):
            g.gf_mul_xor_42(builder, q0, src[i], tgt[i], in_gf8_basis=True)

        inv_s = builder.alloc_qubits(12)
        g.gf_inv_with_hmr(builder, src[top_s], inv_s, in_gf8_basis=True)

        if active_r is not None:
            tgt_m = builder.alloc_qubits(12)
            _mask_word(builder, active_r, tgt[top_t - 1], tgt_m)
            g.gf_mul_xor_42(builder, tgt_m, inv_s, q0, in_gf8_basis=True)
            _mask_word(builder, active_r, tgt[top_t - 1], tgt_m)
            builder.free(tgt_m)
        else:
            g.gf_mul_xor_42(builder, tgt[top_t - 1], inv_s, q0, in_gf8_basis=True)
        builder.free(q0)

        if r == 0:
            for i in range(top_s - 1, -1, -1):
                g.gf_mul_xor_42(builder, q1, src[i], tgt[i + 1], in_gf8_basis=True)
            _cx_word(builder, inv_s, q1)
        else:
            for i in range(top_s, -1, -1):
                g.gf_mul_xor_42(builder, q1, src[i], tgt[i + 1], in_gf8_basis=True)
            if active_r is not None:
                tgt_m = builder.alloc_qubits(12)
                _mask_word(builder, active_r, tgt[top_t], tgt_m)
                g.gf_mul_xor_42(builder, tgt_m, inv_s, q1, in_gf8_basis=True)
                _mask_word(builder, active_r, tgt[top_t], tgt_m)
                builder.free(tgt_m)
            else:
                g.gf_mul_xor_42(builder, tgt[top_t], inv_s, q1, in_gf8_basis=True)
        builder.free(q1)

        g.gf_inv_with_hmr(builder, src[top_s], inv_s, in_gf8_basis=True)
        builder.free(inv_s)

        # Reverse Step 1: srcz unshift & clear ev
        if r < 34:
            is_srcz = builder.alloc_qubits(1)[0]
            ev_eq = builder.alloc_qubits(1)[0]
            _is_equal_const(builder, ev_r, r + 1, ev_eq)
            builder.ccx(ev_eq, ev_type, is_srcz)
            _is_equal_const(builder, ev_r, r + 1, ev_eq)
            builder.free(ev_eq)

            for b_idx in range(6):
                if ((r + 1) >> b_idx) & 1:
                    builder.cx(is_srcz, ev_r[b_idx])
            builder.cx(is_srcz, ev_type)

            for i in range(0, top_s):
                _cswap_word(builder, is_srcz, src[i], src[i + 1])

            if active_r is not None:
                src_z_raw = builder.alloc_qubits(1)[0]
                _is_all_zero_12(builder, src[top_s], src_z_raw)
                builder.ccx(active_r, src_z_raw, is_srcz)
                _is_all_zero_12(builder, src[top_s], src_z_raw)
                builder.free(src_z_raw)
            else:
                _is_all_zero_12(builder, src[top_s], is_srcz)
            builder.free(is_srcz)

        # Reverse halt trigger & active_r cleanup for r >= halt_start
        if r == halt_start:
            builder.cx(halt_r[0], active_r)
            builder.x(active_r)
            builder.free(active_r)
            is_lt35 = builder.alloc_qubits(1)[0]
            wz = builder.alloc_qubits(top_s + 1 - 35)
            for idx_w, w_reg in enumerate(src[35 : top_s + 1]):
                _is_all_zero_12(builder, w_reg, wz[idx_w])
            _is_equal_const(builder, wz, (1 << len(wz)) - 1, is_lt35)
            builder.cx(is_lt35, halt_r[0])
            _is_equal_const(builder, wz, (1 << len(wz)) - 1, is_lt35)
            for idx_w in range(len(wz) - 1, -1, -1):
                _is_all_zero_12(builder, src[35 + idx_w], wz[idx_w])
            builder.free(wz)
            builder.free(is_lt35)
        elif r > halt_start:
            val_h = r - 17
            trig = builder.alloc_qubits(1)[0]
            _is_equal_const(builder, halt_r, val_h, trig)
            for b_idx in range(5):
                if (val_h >> b_idx) & 1:
                    builder.cx(trig, halt_r[b_idx])
            builder.cx(trig, active_r)  # active_r is now (pre-round halt_r == 0) == is_nh!
            is_lt35 = builder.alloc_qubits(1)[0]
            m_w = top_s + 1 - 35
            if m_w == 1:
                _is_all_zero_12(builder, src[35], is_lt35)
                builder.ccx(active_r, is_lt35, trig)
                _is_all_zero_12(builder, src[35], is_lt35)
            else:
                wz = builder.alloc_qubits(m_w)
                for idx_w, w_reg in enumerate(src[35 : top_s + 1]):
                    _is_all_zero_12(builder, w_reg, wz[idx_w])
                _is_equal_const(builder, wz, (1 << m_w) - 1, is_lt35)
                builder.ccx(active_r, is_lt35, trig)
                _is_equal_const(builder, wz, (1 << m_w) - 1, is_lt35)
                for idx_w in range(m_w - 1, -1, -1):
                    _is_all_zero_12(builder, src[35 + idx_w], wz[idx_w])
                builder.free(wz)
            _is_equal_const(builder, halt_r, 0, active_r)
            builder.free(is_lt35)
            builder.free(active_r)
            builder.free(trig)


def _add_bit5(builder: km.CircuitBuilder, bit, reg5: Sequence) -> None:
    """In-place 5-bit increment reg5 += bit (reversible)."""
    ci = builder.alloc_qubits(4)
    builder.ccx(bit, reg5[0], ci[0])
    builder.ccx(ci[0], reg5[1], ci[1])
    builder.ccx(ci[1], reg5[2], ci[2])
    builder.ccx(ci[2], reg5[3], ci[3])
    builder.cx(ci[3], reg5[4])
    builder.cx(ci[2], reg5[3])
    builder.cx(ci[1], reg5[2])
    builder.cx(ci[0], reg5[1])
    builder.cx(bit, reg5[0])
    for i in range(4):
        builder.x(reg5[i])
    builder.ccx(ci[2], reg5[3], ci[3])
    builder.ccx(ci[1], reg5[2], ci[2])
    builder.ccx(ci[0], reg5[1], ci[1])
    builder.ccx(bit, reg5[0], ci[0])
    for i in range(4):
        builder.x(reg5[i])
    builder.free(ci)


def _sub_bit5(builder: km.CircuitBuilder, bit, reg5: Sequence) -> None:
    """Exact inverse of _add_bit5: reg5 -= bit."""
    cb = builder.alloc_qubits(4)
    for i in range(4):
        builder.x(reg5[i])
    builder.ccx(bit, reg5[0], cb[0])
    builder.ccx(cb[0], reg5[1], cb[1])
    builder.ccx(cb[1], reg5[2], cb[2])
    builder.ccx(cb[2], reg5[3], cb[3])
    for i in range(4):
        builder.x(reg5[i])
    builder.cx(bit, reg5[0])
    builder.cx(cb[0], reg5[1])
    builder.cx(cb[1], reg5[2])
    builder.cx(cb[2], reg5[3])
    builder.cx(cb[3], reg5[4])
    builder.ccx(cb[2], reg5[3], cb[3])
    builder.ccx(cb[1], reg5[2], cb[2])
    builder.ccx(cb[0], reg5[1], cb[1])
    builder.ccx(bit, reg5[0], cb[0])
    builder.free(cb)


def _add_bit_n(builder: km.CircuitBuilder, bit, reg: Sequence) -> None:
    """In-place n-bit increment reg += bit (reversible)."""
    w = len(reg)
    if w == 1:
        builder.cx(bit, reg[0])
        return
    if w == 2:
        builder.ccx(bit, reg[0], reg[1])
        builder.cx(bit, reg[0])
        return
    ci = builder.alloc_qubits(w - 1)
    builder.ccx(bit, reg[0], ci[0])
    for i in range(1, w - 1):
        builder.ccx(ci[i - 1], reg[i], ci[i])
    builder.cx(ci[w - 2], reg[w - 1])
    for i in range(w - 2, 0, -1):
        builder.cx(ci[i - 1], reg[i])
    builder.cx(bit, reg[0])
    for i in range(w - 1):
        builder.x(reg[i])
    for i in range(w - 2, 0, -1):
        builder.ccx(ci[i - 1], reg[i], ci[i])
    builder.ccx(bit, reg[0], ci[0])
    for i in range(w - 1):
        builder.x(reg[i])
    builder.free(ci)


def _sub_bit_n(builder: km.CircuitBuilder, bit, reg: Sequence) -> None:
    """Exact inverse of _add_bit_n: reg -= bit."""
    w = len(reg)
    if w == 1:
        builder.cx(bit, reg[0])
        return
    if w == 2:
        builder.cx(bit, reg[0])
        builder.ccx(bit, reg[0], reg[1])
        return
    cb = builder.alloc_qubits(w - 1)
    for i in range(w - 1):
        builder.x(reg[i])
    builder.ccx(bit, reg[0], cb[0])
    for i in range(1, w - 1):
        builder.ccx(cb[i - 1], reg[i], cb[i])
    for i in range(w - 1):
        builder.x(reg[i])
    builder.cx(bit, reg[0])
    for i in range(1, w - 1):
        builder.cx(cb[i - 1], reg[i])
    builder.cx(cb[w - 2], reg[w - 1])
    for i in range(w - 2, 0, -1):
        builder.ccx(cb[i - 1], reg[i], cb[i])
    builder.ccx(bit, reg[0], cb[0])
    builder.free(cb)


def _compute_shift_d(
    builder: km.CircuitBuilder,
    halt_r: Sequence,
    ev_type,
    ev_r: Sequence,
    shift_d: Sequence,
    *,
    uncompute: bool = False,
) -> None:
    """Compute (or uncompute) shift_d = 36 - d_tot into 5-bit register shift_d[0..4] (0..19)."""
    is_h0 = builder.alloc_qubits(1)[0]
    _is_equal_const(builder, halt_r, 0, is_h0)
    nh = builder.alloc_qubits(1)[0]
    builder.x(nh); builder.cx(is_h0, nh)

    has_ev = builder.alloc_qubits(1)[0]
    ev_z = builder.alloc_qubits(1)[0]
    _is_equal_const(builder, ev_r, 0, ev_z)
    builder.x(has_ev); builder.cx(ev_z, has_ev)
    _is_equal_const(builder, ev_r, 0, ev_z)
    builder.free(ev_z)

    inc = builder.alloc_qubits(1)[0]
    builder.x(ev_type)
    builder.ccx(has_ev, ev_type, inc)
    builder.x(ev_type)

    dec = builder.alloc_qubits(1)[0]
    builder.ccx(has_ev, ev_type, dec)

    if not uncompute:
        # Base value: 1 if nh == 0 (d_tot nom = 35 -> 36-35 = 1), or (19 - halt_r) if nh == 1 (31 - halt_r - 12).
        builder.cx(is_h0, shift_d[0])
        for i in range(5):
            builder.cx(nh, shift_d[i])
            builder.ccx(nh, halt_r[i], shift_d[i])
        _sub_bit_n(builder, nh, shift_d[2:5])
        _sub_bit_n(builder, nh, shift_d[3:5])
        _add_bit5(builder, inc, shift_d)
        _sub_bit5(builder, dec, shift_d)
    else:
        _add_bit5(builder, dec, shift_d)
        _sub_bit5(builder, inc, shift_d)
        _add_bit_n(builder, nh, shift_d[3:5])
        _add_bit_n(builder, nh, shift_d[2:5])
        for i in range(5):
            builder.ccx(nh, halt_r[i], shift_d[i])
            builder.cx(nh, shift_d[i])
        builder.cx(is_h0, shift_d[0])

    builder.ccx(has_ev, ev_type, dec)
    builder.free(dec)

    builder.x(ev_type); builder.ccx(has_ev, ev_type, inc); builder.x(ev_type)
    builder.free(inc)

    ev_z = builder.alloc_qubits(1)[0]
    _is_equal_const(builder, ev_r, 0, ev_z)
    builder.cx(ev_z, has_ev); builder.x(has_ev)
    _is_equal_const(builder, ev_r, 0, ev_z)
    builder.free(ev_z); builder.free(has_ev)

    builder.cx(is_h0, nh); builder.x(nh)
    _is_equal_const(builder, halt_r, 0, is_h0)
    builder.free(nh); builder.free(is_h0)


def _extract_winner_and_align(
    builder: km.CircuitBuilder,
    reg_a: list[Sequence],
    reg_b: list[Sequence],
    halt_r: Sequence,
    ev_type,
    ev_r: Sequence,
    *,
    reverse: bool = False,
) -> None:
    """Swap winner into reg_a (controlled on halt_r[0]) and barrel-shift reg_a[35..71] down by 36 - d_tot."""
    if not reverse:
        for k in range(72):
            _cswap_word(builder, halt_r[0], reg_a[k], reg_b[k])
        shift_d = builder.alloc_qubits(5)
        _compute_shift_d(builder, halt_r, ev_type, ev_r, shift_d, uncompute=False)
        for b_idx in range(5):
            step = 1 << b_idx
            for idx in range(35, 72 - step):
                _cswap_word(builder, shift_d[b_idx], reg_a[idx], reg_a[idx + step])
        _compute_shift_d(builder, halt_r, ev_type, ev_r, shift_d, uncompute=True)
        builder.free(shift_d)
    else:
        shift_d = builder.alloc_qubits(5)
        _compute_shift_d(builder, halt_r, ev_type, ev_r, shift_d, uncompute=False)
        for b_idx in range(4, -1, -1):
            step = 1 << b_idx
            for idx in range(71 - step, 34, -1):
                _cswap_word(builder, shift_d[b_idx], reg_a[idx], reg_a[idx + step])
        _compute_shift_d(builder, halt_r, ev_type, ev_r, shift_d, uncompute=True)
        builder.free(shift_d)
        for k in range(71, -1, -1):
            _cswap_word(builder, halt_r[0], reg_a[k], reg_b[k])


def _run_chien_and_forney(
    builder: km.CircuitBuilder,
    omega_wires: list[Sequence],  # len 35, std basis
    sigma_wires: list[Sequence],  # len 36, std basis (sigma[0] at sigma_wires[35], wait! CHECK INDEXING!)
    e_bits: list[Sequence],       # len 4095, classical 12b
) -> None:
    """Evaluate 4,095 positions of Chien search + 27-ancilla Forney phase kickback.

    sigma_wires = reg_a[35..71] (37 words, supporting d_tot up to 36 on t=35 + srcz).
    After shifting reg_a[35..71] down by (36 - d_tot), W_out[d_tot] (= sigma[0]) sits
    at reg_a[35] and W_out[0] (= sigma[d_tot]) sits at reg_a[35 + d_tot].
    Thus sigma[m] is at sigma_wires[m] = reg_a[35 + m] for m = 0..36.
    """
    m_len = len(e_bits)  # 4095
    alpha_inv_pows = [GF12.pow(_inv_gf2_elem(ALPHA), k) for k in range(38)]

    for j in range(m_len):
        # Step 1: sigma_val = sum_{m=0..36} sigma_wires[m] in-place in sigma_wires[0]
        sigma_val = sigma_wires[0]
        tree10 = builder.alloc_qubits(10)
        is_sigma_zero = builder.alloc_qubits(1)[0]

        for m in range(1, 37):
            _cx_word(builder, sigma_wires[m], sigma_val)
        for i in range(12):
            builder.x(sigma_val[i])
        for i in range(6):
            builder.ccx(sigma_val[2 * i], sigma_val[2 * i + 1], tree10[i])
        builder.ccx(tree10[0], tree10[1], tree10[6])
        builder.ccx(tree10[2], tree10[3], tree10[7])
        builder.ccx(tree10[4], tree10[5], tree10[8])
        builder.ccx(tree10[6], tree10[7], tree10[9])
        builder.ccx(tree10[8], tree10[9], is_sigma_zero)
        for i in range(12):
            builder.x(sigma_val[i])
        for m in range(36, 0, -1):
            _cx_word(builder, sigma_wires[m], sigma_val)

        # Step 2: in-place sigma_odd (in sigma_wires[1]), omega_eval (in omega_wires[0]) -> _forney_phase_core
        sigma_odd = sigma_wires[1]
        omega_eval = omega_wires[0]
        for m in range(3, 36, 2):
            _cx_word(builder, sigma_wires[m], sigma_odd)
        for m in range(1, 35):
            _cx_word(builder, omega_wires[m], omega_eval)

        g.std_to_tower(builder, sigma_odd)
        _forney_phase_core(builder, sigma_odd, omega_eval, is_sigma_zero, e_bits[j])
        g.tower_to_std(builder, sigma_odd)

        for m in range(34, 0, -1):
            _cx_word(builder, omega_wires[m], omega_eval)
        for m in range(35, 2, -2):
            _cx_word(builder, sigma_wires[m], sigma_odd)

        # Step 3: HMR-uncompute is_sigma_zero + tree10 (0 Toffolis!)
        hmr_bit = builder.alloc_bits(1)[0]
        for m in range(1, 37):
            _cx_word(builder, sigma_wires[m], sigma_val)
        for i in range(12):
            builder.x(sigma_val[i])

        builder.hmr(is_sigma_zero, hmr_bit)
        builder.push_condition(hmr_bit)
        builder.cz(tree10[8], tree10[9])
        builder.pop_condition()
        builder.hmr(tree10[9], hmr_bit)
        builder.push_condition(hmr_bit)
        builder.cz(tree10[6], tree10[7])
        builder.pop_condition()
        builder.hmr(tree10[8], hmr_bit)
        builder.push_condition(hmr_bit)
        builder.cz(tree10[4], tree10[5])
        builder.pop_condition()
        builder.hmr(tree10[7], hmr_bit)
        builder.push_condition(hmr_bit)
        builder.cz(tree10[2], tree10[3])
        builder.pop_condition()
        builder.hmr(tree10[6], hmr_bit)
        builder.push_condition(hmr_bit)
        builder.cz(tree10[0], tree10[1])
        builder.pop_condition()
        for i in range(5, -1, -1):
            builder.hmr(tree10[i], hmr_bit)
            builder.push_condition(hmr_bit)
            builder.cz(sigma_val[2 * i], sigma_val[2 * i + 1])
            builder.pop_condition()

        builder.bit_store(hmr_bit, False)
        builder.free(hmr_bit)
        for i in range(12):
            builder.x(sigma_val[i])
        for m in range(36, 0, -1):
            _cx_word(builder, sigma_wires[m], sigma_val)
        builder.free(tree10)
        builder.free(is_sigma_zero)

        # Step 4: Chien advance j -> j + 1 (0 Toffolis; wraps around after 4,095 steps!)
        for m in range(1, 37):
            builder.gf2_imul(alpha_inv_pows[m], target=sigma_wires[m], field=GF12)
        for m in range(35):
            builder.gf2_imul(alpha_inv_pows[m + 1], target=omega_wires[m], field=GF12)


def build_dqi_circuit(*, include_forney: bool = True) -> km.Circuit:
    """Build full compact EEA + Split-Tower Forney DQI circuit."""
    builder = km.CircuitBuilder()
    s_regs = [builder.create_quantum_register(12, f"S{k}") for k in range(70)]
    e_bits = [builder.create_classical_register(12, f"E{j}") for j in range(4095)]

    reg_b = list(s_regs) + [builder.alloc_qubits(12), builder.alloc_qubits(12)]
    reg_a = [builder.alloc_qubits(12) for _ in range(72)]
    halt_r = builder.alloc_qubits(5)
    ev_type = builder.alloc_qubits(1)[0]
    ev_r = builder.alloc_qubits(6)

    # Entry basis transform S0..S69 -> GF(8)^4 tower
    for k in range(70):
        g.std_to_gf8_tower(builder, reg_b[k])

    _eea_forward(builder, reg_a, reg_b, halt_r, ev_type, ev_r)
    _extract_winner_and_align(builder, reg_a, reg_b, halt_r, ev_type, ev_r, reverse=False)

    if include_forney:
        for k in range(72):
            g.gf8_tower_to_std(builder, reg_a[k])

        _run_chien_and_forney(builder, reg_a[:35], reg_a[35:72], e_bits)

        for k in range(72):
            g.std_to_gf8_tower(builder, reg_a[k])

    _extract_winner_and_align(builder, reg_a, reg_b, halt_r, ev_type, ev_r, reverse=True)
    _eea_reverse(builder, reg_a, reg_b, halt_r, ev_type, ev_r)

    # Exit basis transform S0..S69 -> std
    for k in range(70):
        g.gf8_tower_to_std(builder, reg_b[k])

    builder.free(ev_r)
    builder.free(ev_type)
    builder.free(halt_r)
    for w in reg_a:
        builder.free(w)
    builder.free(reg_b[70])
    builder.free(reg_b[71])

    return builder.finish_circuit()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "dqi_eea.kmb")
    parser.add_argument("--eea-only-test", action="store_true", help="Test EEA fwd+extract+unextract+rev only (16 shots)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.eea_only_test:
        print("Building EEA-only test circuit...")
        circuit = build_dqi_circuit(include_forney=False)
        dt = time.perf_counter() - t0
        stats = circuit.operation_statistics()
        print(f"Built in {dt:.2f}s: Q={circuit.num_qubits}, stats={stats}")
        import verify_submission_dqi as vsd
        spec = vsd.ProblemSpecDQI.benchmark_instance(num_shots=16)
        tables = vsd.FieldTables(GF12)
        wp = vsd.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
        rng = np.random.default_rng(123)
        syn, mbuc, _ = vsd.sample_shots(spec, tables, rng, 16, wp)
        sim = km.Simulator(batch_size=16, debug_print=False, counting_operations=True, seed=1)
        sim.use_same_registers_as(circuit)
        s_qubits, _, anc = vsd.validate_registers(circuit, spec)
        s_regs = km.array(s_qubits)
        in_bits = vsd.to_bits(syn, 12)
        sim.write_across_shots(s_regs, in_bits)
        sim.do(circuit)
        diff = sim.read_across_shots(s_regs) ^ in_bits
        junk = sim.read_across_shots(anc)
        val_err = int(np.sum(diff.any(axis=0) | junk.any(axis=0)))
        s_stats = sim.operation_statistics()
        print(f"16-shot EEA-only test: val_err={val_err}, mean_toffoli={s_stats.num_toffoli_like/16:.2f}")
        return 0 if val_err == 0 else 1

    print("Building full DQI EEA + Forney circuit...")
    circuit = build_dqi_circuit(include_forney=True)
    dt = time.perf_counter() - t0
    stats = circuit.operation_statistics()
    print(f"Built in {dt:.2f}s: Q={circuit.num_qubits}, stats={stats}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    circuit.to_file(str(args.out))
    print(f"Saved {args.out} ({os.path.getsize(args.out) / (1024**2):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
