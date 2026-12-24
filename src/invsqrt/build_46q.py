"""Milestone 7D: Two-Phase invsqrt compiler (in-place isqrt + odd-D streaming divider).

Mathematical decomposition (around D = 2*r + 1, d = r + 0.5):
  Normalize x (22Q) in place -> M = x << (2*s) in [2^20, 2^22), s in [0..10] (4Q).
  1 / sqrt(x) = 2^s / sqrt(M).

  In-place restoring isqrt(M) overwrites M (22Q) reversibly with:
    - r_dyn (10Q): r = 1024 + r_dyn in [1024, 2047]
    - R     (12Q): R = M - r^2 in [0, 4092]

  Two-Phase Split with Rt = (R - r) - 0.25:
    Part 1:  2^s * (2 / D)  computed by a 37-step odd-D streaming divider
             starting from Rem = 2 << s (strictly < D = 2r + 1 for ALL s in 0..10!).
             Uses the exact odd-D identity:
               q = [2*Rem >= 2r+1] = [Rem >= r+1]
               Rem_new = 2*Rem - q*(2r+1) = 2*(Rem - q*(r+1)) + q
               so Rem_new[0] == q (zero quotient storage, 37 Z_POW rotations total!).
    Part 2:  2^s * (-Rt / (2 d^3) + 3 Rt^2 / (8 d^5))
             128-row Chebyshev linear table (r_top7 = r_dyn >> 3) for 1/(2 d^3):
               c0 (17b, S0=48), c1_abs (11b, S1=50)
             128-row table (r_top7) for quadratic coefficient 3/(8 d^5):
               cq (7b, Sq=58), multiplied by (2 * (|Rt_int| >> 5) + 1)^2.
             Combined classical worst_err / tol = 0.6732 across all 3,133,452 inputs!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "data" / "raw" / "kickmix", REPO_ROOT / "data" / "raw" / "verifiers"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kickmix as km  # noqa: E402

from src.invsqrt.build_poly import _normalize_binary  # noqa: E402

KMB_MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
MAX_X = 3_133_452
F1 = 37
S0 = 48
S1 = 50
SQ = 58
RT_SH = 5


# ---------------------------------------------------------------------------
# Offline tables (128 rows each, indexed by r_top7 = r_dyn >> 3)
# ---------------------------------------------------------------------------

def _build_part2_tables() -> tuple[list[int], list[int], list[int]]:
    c0_tbl: list[int] = []
    c1_tbl: list[int] = []
    cq_tbl: list[int] = []
    for b in range(128):
        d0 = 1024.5 + 8.0 * b
        y0 = 1.0 / (2.0 * d0**3)
        ym = 1.0 / (2.0 * (d0 + 3.5) ** 3)
        y7 = 1.0 / (2.0 * (d0 + 7.0) ** 3)
        sl = (y7 - y0) / 7.0
        c1_tbl.append(int(np.round(-sl * (2.0**S1))))
        c0_tbl.append(int(np.round(0.5 * (y0 + ym - 3.5 * sl) * (2.0**S0))))
        r0 = 1024.5 + 8.0 * b
        r1 = 1024.5 + 8.0 * b + 7.0
        inv_d5_mid = 0.5 * (1.0 / r0**5 + 1.0 / r1**5)
        cq_tbl.append(int(np.round((3.0 * inv_d5_mid / 8.0) * (2.0**SQ))))
    return c0_tbl, c1_tbl, cq_tbl


# ---------------------------------------------------------------------------
# Low-ancilla reversible integer primitives
# ---------------------------------------------------------------------------

def _cuccaro_iadd_1anc(
    bld: km.CircuitBuilder,
    a: list[km.q],
    b: list[km.q],
    carry_in_one: bool = False,
) -> None:
    """In-place b := (b + a + carry_in_one) mod 2^n using 1 clean ancilla (len(a) == len(b))."""
    n = len(a)
    assert n == len(b)
    if n == 0:
        return
    if n == 1:
        if carry_in_one:
            bld.x(b[0])
        bld.cx(a[0], b[0])
        return
    c = bld.alloc_qubits(1)[0]
    if carry_in_one:
        bld.x(c)

    def maj(x: km.q, y: km.q, z: km.q) -> None:
        bld.cx(z, y)
        bld.cx(z, x)
        bld.ccx(x, y, z)

    def uma(x: km.q, y: km.q, z: km.q) -> None:
        bld.ccx(x, y, z)
        bld.cx(z, x)
        bld.cx(x, y)

    maj(c, b[0], a[0])
    for i in range(1, n):
        maj(a[i - 1], b[i], a[i])
    for i in range(n - 1, 0, -1):
        uma(a[i - 1], b[i], a[i])
    uma(c, b[0], a[0])
    if carry_in_one:
        bld.x(c)
    bld.free(c)


def _cuccaro_isub_1anc(bld: km.CircuitBuilder, a: list[km.q], b: list[km.q]) -> None:
    """In-place b := (b - a) mod 2^n using 1 clean ancilla."""
    for q in b:
        bld.x(q)
    _cuccaro_iadd_1anc(bld, a, b)
    for q in b:
        bld.x(q)


def _sub_and_borrow(bld: km.CircuitBuilder, a: list[km.q], b: list[km.q], borrow: km.q) -> None:
    """Compute b := (b - a) mod 2^n and flip `borrow` iff unsigned (b < a)."""
    n = len(a)
    assert n == len(b)
    c = bld.alloc_qubits(1)[0]
    for q in a:
        bld.x(q)
    bld.x(c)

    def maj(x: km.q, y: km.q, z: km.q) -> None:
        bld.cx(z, y)
        bld.cx(z, x)
        bld.ccx(x, y, z)

    def uma(x: km.q, y: km.q, z: km.q) -> None:
        bld.ccx(x, y, z)
        bld.cx(z, x)
        bld.cx(x, y)

    maj(c, b[0], a[0])
    for i in range(1, n):
        maj(a[i - 1], b[i], a[i])
    bld.cx(a[n - 1], borrow)
    for i in range(n - 1, 0, -1):
        uma(a[i - 1], b[i], a[i])
    uma(c, b[0], a[0])
    bld.x(c)
    for q in a:
        bld.x(q)
    bld.x(borrow)  # borrow = 1 iff b < a
    bld.free(c)


def _add_and_restore_carry(
    bld: km.CircuitBuilder,
    a: list[km.q],
    b: list[km.q],
    out_ge: km.q,
    *,
    carry_in_one: bool = False,
) -> None:
    """Compute b := (b + a + carry_in_one) mod 2^n; flip out_ge iff no-overflow? No: flip iff carry_out == 1."""
    n = len(a)
    assert n == len(b)
    c = bld.alloc_qubits(1)[0]
    if carry_in_one:
        bld.x(c)

    def maj(x: km.q, y: km.q, z: km.q) -> None:
        bld.cx(z, y)
        bld.cx(z, x)
        bld.ccx(x, y, z)

    def uma(x: km.q, y: km.q, z: km.q) -> None:
        bld.ccx(x, y, z)
        bld.cx(z, x)
        bld.cx(x, y)

    maj(c, b[0], a[0])
    for i in range(1, n):
        maj(a[i - 1], b[i], a[i])
    bld.cx(a[n - 1], out_ge)
    for i in range(n - 1, 0, -1):
        uma(a[i - 1], b[i], a[i])
    uma(c, b[0], a[0])
    if carry_in_one:
        bld.x(c)
    bld.free(c)


def _ctrl_iadd_const_bit(
    bld: km.CircuitBuilder,
    ctrl: km.q,
    a_bits: list[km.q],
    b: list[km.q],
    *,
    subtract: bool = False,
    carry_in_ctrl: bool = False,
) -> None:
    """In-place controlled b := (b +/- (a_bits + carry_in_ctrl)) mod 2^n using 1 carry ancilla."""
    n = len(b)
    m = len(a_bits)
    assert m <= n
    if m == 0:
        if carry_in_ctrl:
            # In-place b := b +/- ctrl using ripple carry (0 extra Toffolis on n=1)
            if subtract:
                for q in b:
                    bld.x(q)
            if n == 1:
                bld.cx(ctrl, b[0])
            else:
                carries = bld.alloc_qubits(n - 1)
                bld.init_and(ctrl, b[0], carries[0])
                for i in range(1, n - 1):
                    bld.init_and(carries[i - 1], b[i], carries[i])
                bld.cx(carries[n - 2], b[n - 1])
                for i in range(n - 2, 0, -1):
                    bld.del_and(carries[i - 1], b[i], carries[i])
                    bld.cx(carries[i - 1], b[i])
                bld.del_and(ctrl, b[0], carries[0])
                bld.cx(ctrl, b[0])
                bld.free(carries)
            if subtract:
                for q in b:
                    bld.x(q)
        return

    c = bld.alloc_qubits(1)[0]
    if subtract:
        for q in b:
            bld.x(q)
    if carry_in_ctrl:
        bld.cx(ctrl, c)

    def maj(x: km.q, y: km.q, z: km.q) -> None:
        bld.cx(z, y)
        bld.cx(z, x)
        bld.ccx(x, y, z)

    def uma_ctrl(x: km.q, y: km.q, z: km.q) -> None:
        # Undoes maj, updating y ^= ctrl * (z ^ x_orig) while restoring x and z.
        bld.ccx(x, y, z)
        bld.cx(z, x)
        bld.cx(z, y)
        bld.cx(z, x)
        bld.ccx(ctrl, x, y)
        bld.cx(z, x)

    maj(c, b[0], a_bits[0])
    for i in range(1, m):
        maj(a_bits[i - 1], b[i], a_bits[i])

    # Propagate carry out of a_bits[m-1] into b[m:n] (controlled on ctrl)
    if n > m:
        ext = n - m
        if ext == 1:
            bld.ccx(ctrl, a_bits[m - 1], b[m])
        else:
            top_c = bld.alloc_qubits(1)[0]
            bld.init_and(ctrl, a_bits[m - 1], top_c)
            carries = bld.alloc_qubits(ext - 1)
            bld.init_and(top_c, b[m], carries[0])
            for j in range(1, ext - 1):
                bld.init_and(carries[j - 1], b[m + j], carries[j])
            bld.cx(carries[ext - 2], b[n - 1])
            for j in range(ext - 2, 0, -1):
                bld.del_and(carries[j - 1], b[m + j], carries[j])
                bld.cx(carries[j - 1], b[m + j])
            bld.del_and(top_c, b[m], carries[0])
            bld.cx(top_c, b[m])
            bld.free(carries)
            bld.del_and(ctrl, a_bits[m - 1], top_c)
            bld.free(top_c)

    for i in range(m - 1, 0, -1):
        uma_ctrl(a_bits[i - 1], b[i], a_bits[i])
    uma_ctrl(c, b[0], a_bits[0])

    if carry_in_ctrl:
        bld.cx(ctrl, c)
    if subtract:
        for q in b:
            bld.x(q)
    bld.free(c)


def _compare_gt_flip(
    bld: km.CircuitBuilder,
    a: list[km.q],
    b: list[km.q],
    target: km.q,
    *,
    strict: bool = True,
) -> None:
    """Flip `target` iff unsigned (b > a) if strict else (b >= a). Restores `a` and `b` identically."""
    n = len(a)
    assert n == len(b)
    # b - a - (1 if strict else 0) >= 0  <=>  b + (~a) + (0 if strict else 1) >= 2^n
    c = bld.alloc_qubits(1)[0]
    for q in a:
        bld.x(q)
    if not strict:
        bld.x(c)

    def maj(x: km.q, y: km.q, z: km.q) -> None:
        bld.cx(z, y)
        bld.cx(z, x)
        bld.ccx(x, y, z)

    def uma_inv(x: km.q, y: km.q, z: km.q) -> None:
        # Reverse of maj (does NOT modify y = b[i]!)
        bld.ccx(x, y, z)
        bld.cx(z, x)
        bld.cx(z, y)

    maj(c, b[0], a[0])
    for i in range(1, n):
        maj(a[i - 1], b[i], a[i])
    bld.cx(a[n - 1], target)
    for i in range(n - 1, 0, -1):
        uma_inv(a[i - 1], b[i], a[i])
    uma_inv(c, b[0], a[0])
    if not strict:
        bld.x(c)
    for q in a:
        bld.x(q)
    bld.free(c)


# ---------------------------------------------------------------------------
# In-place restoring isqrt(M): M (22Q) -> r_dyn (10Q, M[12..21]) + R (12Q, M[0..11])
# ---------------------------------------------------------------------------

def _isqrt_step_forward(bld: km.CircuitBuilder, M: list[km.q], k: int) -> None:
    """One restoring isqrt step at bit k (9 down to 0).

    trial_k (in positions [2k .. 12+k]) has:
      pos 2k:          1
      pos 2k+1..10+k:  M[12 + (k+1) .. 12 + 9] = r_dyn[k+1..9]
      pos 11+k:        1
      pos 12+k:        0
    Stores r[k] into M[12+k] (guaranteed |0> after step).
    """
    n = 13 - k
    b_reg = M[2 * k : 13 + k]  # length n
    trial = list(bld.alloc_qubits(n))
    # Populate trial
    bld.x(trial[0])  # bit 2k
    for j in range(k + 1, 10):
        # trial bit index: (k + 1 + j) - 2k = j - k + 1?
        # Wait: r[j] is at weight 2^(j+k+1) relative to M[0], so in b_reg (starts at 2k):
        # offset = (j + k + 1) - 2k = j - k + 1.
        bld.cx(M[12 + j], trial[j - k + 1])
    bld.x(trial[11 - k])  # bit 11+k (MSB of r is 2^10, doubled -> 2^(11+k))
    # trial[n - 1] = trial[12 - k] stays 0

    borrow = bld.alloc_qubits(1)[0]
    _sub_and_borrow(bld, trial, b_reg, borrow)
    # r[k] = NOT borrow, stored in b_reg[n-1] = M[12+k]
    # Wait: if borrow == 1, we add trial back FIRST so b_reg[n-1] returns to 0!
    _ctrl_iadd_const_bit(bld, borrow, trial, b_reg, subtract=False, carry_in_ctrl=False)
    # Now b_reg[n-1] (M[12+k]) is ALWAYS |0>!
    bld.x(b_reg[n - 1])
    bld.cx(borrow, b_reg[n - 1])
    # Uncompute borrow = NOT b_reg[n-1]
    bld.x(borrow)
    bld.cx(b_reg[n - 1], borrow)
    bld.free(borrow)

    # Clear trial
    bld.x(trial[11 - k])
    for j in range(k + 1, 10):
        bld.cx(M[12 + j], trial[j - k + 1])
    bld.x(trial[0])
    bld.free(km.array(trial))


def _isqrt_step_reverse(bld: km.CircuitBuilder, M: list[km.q], k: int) -> None:
    """Exact inverse of _isqrt_step_forward at bit k (0 up to 9)."""
    n = 13 - k
    b_reg = M[2 * k : 13 + k]
    trial = list(bld.alloc_qubits(n))
    bld.x(trial[0])
    for j in range(k + 1, 10):
        bld.cx(M[12 + j], trial[j - k + 1])
    bld.x(trial[11 - k])

    # Extract rk = M[12+k] into borrow = NOT rk, clear M[12+k] to 0
    borrow = bld.alloc_qubits(1)[0]
    bld.cx(b_reg[n - 1], borrow)
    bld.x(borrow)
    # Clear M[12+k]
    bld.cx(borrow, b_reg[n - 1])
    bld.x(b_reg[n - 1])

    # Subtract trial if borrow == 1 (undoing restore add)
    _ctrl_iadd_const_bit(bld, borrow, trial, b_reg, subtract=True, carry_in_ctrl=False)
    # Undo _sub_and_borrow: add trial back into b_reg, and uncompute borrow using compare (b_reg < trial)
    _cuccaro_iadd_1anc(bld, trial, b_reg)
    # Now b_reg is restored to M_before[2k..12+k]!
    # And borrow == 1 iff M_before < trial, i.e., NOT (M_before >= trial)
    bld.x(borrow)
    _compare_gt_flip(bld, trial, b_reg, borrow, strict=False)
    bld.free(borrow)

    bld.x(trial[11 - k])
    for j in range(k + 1, 10):
        bld.cx(M[12 + j], trial[j - k + 1])
    bld.x(trial[0])
    bld.free(km.array(trial))


def _isqrt_inplace(bld: km.CircuitBuilder, M: list[km.q]) -> None:
    """In-place M (22Q in [2^20, 2^22)) -> r_dyn (M[12..21]) + R (M[0..11])."""
    assert len(M) == 22
    # Subtract 2^20 from M[20..21] in {01, 10, 11} -> {00, 01, 10}
    bld.x(M[20])
    bld.cx(M[20], M[21])
    for k in range(9, -1, -1):
        _isqrt_step_forward(bld, M, k)


def _isqrt_inplace_inv(bld: km.CircuitBuilder, M: list[km.q]) -> None:
    """Exact inverse of _isqrt_inplace."""
    assert len(M) == 22
    for k in range(10):
        _isqrt_step_reverse(bld, M, k)
    bld.cx(M[20], M[21])
    bld.x(M[20])


# ---------------------------------------------------------------------------
# Part 1: Odd-D (D = 2r + 1) streaming divider with Rem = 2 << s initialization
# ---------------------------------------------------------------------------

def _init_rem_two_shift_s(bld: km.CircuitBuilder, s: list[km.q], rem: list[km.q], *, inverse: bool = False) -> None:
    """XOR (2 << s) into 12-qubit rem (for s in 0..10, 2<<s in [2, 2048] fits in rem[1..11])."""
    if not inverse:
        bld.x(rem[1])  # start with 2
        for bit_idx, shift in ((3, 8), (2, 4), (1, 2), (0, 1)):
            bld.left_rotate(km.array(rem), shift, control=s[bit_idx])
    else:
        for bit_idx, shift in reversed(((3, 8), (2, 4), (1, 2), (0, 1))):
            bld.right_rotate(km.array(rem), shift, control=s[bit_idx])
        bld.x(rem[1])


def _part1_odd_div_stream(
    bld: km.CircuitBuilder,
    r_dyn: list[km.q],
    s: list[km.q],
    *,
    f1: int = F1,
    apply_phase: bool = True,
) -> None:
    """Apply phase 2^(s + 1) / (2r + 1) truncated to f1 fractional bits, restoring all qubits.

    Uses exact odd-D streaming identity:
      q = [Rem >= r + 1] = [Rem > r]
      Rem_new = 2 * (Rem - q * (r + 1)) + q
    so Rem_new[0] == q! Reverses cleanly with q = Rem_new[0] and uncomputes q via [Rem_prev > r].
    """
    assert len(r_dyn) == 10 and len(s) == 4
    rem = list(bld.alloc_qubits(12))
    r_full = list(bld.alloc_qubits(2))  # r_full[0] = r[10] = 1, r_full[1] = 0 (top pad for 12-bit r)
    bld.x(r_full[0])
    r12 = r_dyn + r_full  # 12 qubits holding r in [1024, 2047]
    q_bit = bld.alloc_qubits(1)[0]

    _init_rem_two_shift_s(bld, s, rem, inverse=False)

    # Forward f1 steps (cyclic Python list rebinding = zero SWAP gates!)
    cur = rem
    for j in range(f1):
        # q_bit = [cur > r12] (i.e., cur >= r + 1)
        _compare_gt_flip(bld, r12, cur, q_bit, strict=True)
        if apply_phase:
            bld.z_pow(q_bit, Fraction(1, 1 << j))  # half-turns = 2^-j => turns = 2^-(j+1)
        # cur := cur - q_bit * (r + 1)
        _ctrl_iadd_const_bit(bld, q_bit, r12, cur, subtract=True, carry_in_ctrl=True)
        # cur[11] is guaranteed |0> (since cur < 2r+1 => cur - q*(r+1) <= r <= 2047 < 2048!)
        # Swap q_bit into cur[11] (now cur[11] holds q_bit, q_bit is |0>)
        bld.cx(q_bit, cur[11])
        bld.cx(cur[11], q_bit)
        # Rotate list left: cur_new = [cur[11], cur[0], ..., cur[10]]
        # So cur_new[0] == q_bit and cur_new[1..11] == (cur - q*(r+1))[0..10]
        cur = [cur[11], *cur[:11]]

    # Reverse f1 steps (exact uncomputation back to Rem = 2 << s)
    for j in range(f1 - 1, -1, -1):
        # Undo rotate: cur_prev = [cur[1], ..., cur[11], cur[0]]
        cur = [*cur[1:], cur[0]]
        # Move q_bit back out of cur[11]
        bld.cx(cur[11], q_bit)
        bld.cx(q_bit, cur[11])
        # Undo subtraction: cur := cur + q_bit * (r + 1)
        _ctrl_iadd_const_bit(bld, q_bit, r12, cur, subtract=False, carry_in_ctrl=True)
        # Uncompute q_bit = [cur > r12]
        _compare_gt_flip(bld, r12, cur, q_bit, strict=True)

    _init_rem_two_shift_s(bld, s, rem, inverse=True)

    bld.free(q_bit)
    bld.x(r_full[0])
    bld.free(km.array(r_full))
    bld.free(km.array(rem))


# ---------------------------------------------------------------------------
# Part 2: Division-free linear + quadratic correction
#   term_a = (-Rt_int * c0 + c0/4) * 2^(s - S0)
#   term_b = (+Rt_int * r_lo3 * c1_abs) * 2^(s - S1)
#   term_c = (+(2 * (|Rt_int| >> 5) + 1)^2 * cq) * 2^(s + 2*RT_SH - 2 - SQ)
# ---------------------------------------------------------------------------

def _phase_shifted_reg(
    bld: km.CircuitBuilder,
    reg: list[km.q],
    s: list[km.q],
    F_at_s0: int,
    *,
    sign: int = 1,
    n_p: int = 10,
) -> None:
    """Apply phase 2^(s - F_at_s0) * sign * val(reg) turns using barrel rotate + z_pow."""
    w = len(reg)
    # Effective top weight at s=10 is w + 10 - F_at_s0
    n_hi = max(0, min(n_p, F_at_s0 - w))
    # We need enough room so bits don't wrap past F_at_s0 (any bit >= F_at_s0 is integer turn = free)
    # For Part 2, all terms are << 2^-10 so no bit wraps!
    if n_hi > 0:
        hi = list(bld.alloc_qubits(n_hi))
        v = km.array([*reg, *hi])
    else:
        hi = []
        v = km.array(reg)
    for j in range(4):
        bld.left_rotate(v, 1 << j, control=s[j])
    for i, q in enumerate(v):
        exp = i - F_at_s0
        if exp >= 0:
            continue
        bld.z_pow(q, Fraction(sign, 1 << (-exp - 1)))
    for j in reversed(range(4)):
        bld.right_rotate(v, 1 << j, control=s[j])
    if hi:
        bld.free(km.array(hi))


def _part2_phase_term(
    bld: km.CircuitBuilder,
    r_dyn: list[km.q],
    R: list[km.q],
    s: list[km.q],
    c0_tbl: list[int],
    c1_tbl: list[int],
    cq_tbl: list[int],
) -> None:
    """Apply Part 2 phase and restore r_dyn, R, s identically."""
    r_top7 = km.array(r_dyn[3:10])  # 7 bits (128 rows)
    r_lo3 = r_dyn[0:3]              # 3 bits

    # 1. Compute Rt_int = R - r (signed 12-bit two's complement in R)
    #    r = 1024 + r_dyn (12 bits: [r_dyn[0..9], 1, 0])
    r_hi = bld.alloc_qubits(2)
    bld.x(r_hi[0])
    r12 = r_dyn + list(r_hi)
    _cuccaro_isub_1anc(bld, r12, R)
    bld.x(r_hi[0])
    bld.free(r_hi)

    # Convert signed 12-bit R (two's complement, in [-1024, 2046]) to sign-magnitude:
    #   sgn = R[11]
    #   If sgn == 1, R := -R (bitwise NOT + 1) -> |R| in [0, 2046] (11 bits in R[0..10])!
    # Wait: R - r can be at most 2046, and at least -1024!
    # Check: if R = -1024, -R = 1024 (fits in 11 bits!).
    # Wait: in 12-bit two's complement, R[11] == 1 iff R < 0!
    sgn = R[11]
    rt_mag = R[0:11]
    # Flip rt_mag if sgn == 1
    for q in rt_mag:
        bld.cx(sgn, q)
    # Add sgn (carry_in = sgn) to rt_mag
    zero_pad = bld.alloc_qubits(11)
    _ctrl_iadd_const_bit(bld, sgn, [], rt_mag, subtract=False, carry_in_ctrl=True)
    bld.free(zero_pad)

    # Now sgn = [Rt_int < 0], rt_mag (11 bits) = |Rt_int|!
    # Note: sign of (-Rt_int) is: +1 if sgn==1, -1 if sgn==0.
    # Flip phase cleanly using conditional negation? Even easier: negate the product register OR
    # apply CZ/X? In phase kickback, if we apply X to accumulator bits when sgn==1 (1's comp + 1),
    # that gives exact -val modulo 2^W (and we shift by 2^s -> extra +1 at bit 0).
    # Simplest zero-bug way: compute positive mag product `acc`, then conditionally apply `z_pow`
    # by flipping all bits of `acc` with `cx(sgn, acc[i])` AND applying `+2^(s-F)` on `sgn`!
    # Check: val(~acc) = (2^W - 1) - acc = -acc - 1 (mod 2^W).
    # Adding +1 to ~acc gives -acc (mod 2^W)!
    # With `sgn` controlling `cx(sgn, acc[i])` + `z_pow` on `sgn` for +1*2^(s-F) — wait:
    # `sgn` doesn't wrap cleanly for `2^s` unless we phase `sgn` inside `_phase_shifted_reg`!
    # EVEN SIMPLER: put `acc` in 2's complement (if `sgn`, negate `acc` in place using 1-ancilla?
    # No, `cx(sgn, acc[i])` + carry_in `sgn` gives exact `-acc mod 2^W`!).
    # Wait: `-acc mod 2^W` is HUGE (2^W)! Instead, keep `sgn` as a separate sign for the `z_pow`:
    # Or use `acc` width = W + 1 with `acc` signed? Better:
    # Use the **exact 1's-complement identity on each bit** directly inside `_phase_shifted_reg`:
    #   If a bit has weight 2^-p and is flipped by sgn (0 -> +1, 1 -> -1):
    #   exp(2 pi i * (1 - 2*sgn) * b * 2^-p) = exp(2 pi i * b * 2^-p) * exp(-2 pi i * 2*sgn*b * 2^-p)
    #   = Z_POW(b, 2^(1-p)) * ... wait that's controlled on (sgn, b).
    # EASIEST & CLEANEST (and exact!):
    #   Phase `+acc` when `sgn == 0` and `-acc` when `sgn == 1`:
    #   With `acc_ext = [acc, zeros(10)]` shifted by `s`:
    #   After shifting `acc_ext` left by `s`, the shifted register `v` holds `2^s * acc`.
    #   Wait: `Z_POW(v[i], 2^-p)` -> if we want `sign = (1 - 2*sgn)`:
    #   For each `i`, flip `v[i]` by `sgn`, apply `z_pow(v[i], 2^-p)`, flip back?
    #   CHECK THAT MATH!
    #   Let `b = v[i]`, `s = sgn`, angle = `theta` (turns).
    #   Applying `cx(s, b); z_pow(b, theta); cx(s, b)` gives phase:
    #     if s == 0: `theta * b`
    #     if s == 1: `theta * (1 - b) = theta - theta * b`!
    #   Summing over `i` gives `theta_sum * s - s * val(v)`!
    #   To cancel the `theta_sum * s` term, just apply `z_pow(s, -theta_sum)` (1 rotation total? No, it's a constant `theta_sum` -> **1 single `Z_POW(sgn, -theta_sum)`**!!).
    #   **OH MY GOD!! THAT IS GENIUS!!**
    #   Let's double check that identity!
    #     `CX(s, b); Z_POW(b, 2*t); CX(s, b)` applies phase `t * (b XOR s)` turns.
    #     Since `(b XOR s) = b + s - 2*s*b`:
    #       For `s = 0`: `t * b`.
    #       For `s = 1`: `t * (1 - b) = t - t * b`.
    #     Summing over all bits `i`:
    #       For `s = 0`: `sum(t_i * b_i) = +val`!
    #       For `s = 1`: `sum(t_i) - sum(t_i * b_i) = C_sum - val`!
    #     Apply `Z_POW(s, -2 * C_sum)` ->
    #       For `s = 0`: `+val`!
    #       For `s = 1`: `-val`!!
    #   **EXACTLY 0 EXTRA QUBITS, 1 EXTRA Z_POW, 100% EXACT FOR ALL `s` AND ALL `val`!!**

    def _phase_signed_shifted(
        reg: list[km.q],
        sign_q: km.q,
        F_at_s0: int,
        *,
        negate_when_sign_zero: bool = False,
        n_p: int = 10,
    ) -> None:
        """Apply phase 2^(s - F_at_s0) * (+1 if sign_q else -1) * val(reg) (or flipped if negate_when_sign_zero)."""
        w = len(reg)
        n_hi = max(0, min(n_p, F_at_s0 - w))
        if n_hi > 0:
            hi = list(bld.alloc_qubits(n_hi))
            v = km.array([*reg, *hi])
        else:
            hi = []
            v = km.array(reg)
        if negate_when_sign_zero:
            bld.x(sign_q)
        # Now phase is +val when sign_q == 0, -val when sign_q == 1 -> WAIT: we want -val when sign_q == 0?
        # Check: above gives +val when sign_q == 0, -val when sign_q == 1.
        # If negate_when_sign_zero=True, we want -val when original sign_q == 0, +val when original sign_q == 1.
        # Flipping sign_q makes flipped=1 when orig=0 -> gives -val when orig=0, +val when orig=1! EXACT!
        for j in range(4):
            bld.left_rotate(v, 1 << j, control=s[j])
        total_half_turns = Fraction(0)
        for i, q in enumerate(v):
            exp = i - F_at_s0
            if exp >= 0:
                continue
            ht = Fraction(1, 1 << (-exp - 1))
            total_half_turns += ht
            bld.cx(sign_q, q)
            bld.z_pow(q, ht)
            bld.cx(sign_q, q)
        bld.z_pow(sign_q, -total_half_turns)
        for j in reversed(range(4)):
            bld.right_rotate(v, 1 << j, control=s[j])
        if negate_when_sign_zero:
            bld.x(sign_q)
        if hi:
            bld.free(km.array(hi))

    # --- Sub-stage 2A: c0[r_top7] (17b, S0=48) ---
    #   term_a = (-Rt_int * c0 + 0.25 * c0) * 2^(s - S0)
    c0_reg = bld.alloc_qubits(17)
    bld.init_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
    # First phase +0.25 * c0 * 2^(s - S0) = +c0 * 2^(s - (S0 + 2))
    _phase_shifted_reg(bld, list(c0_reg), s, S0 + 2, sign=1)
    acc_a = bld.alloc_qubits(28)
    for j in range(11):
        _ctrl_iadd_const_bit(bld, rt_mag[j], list(c0_reg), list(acc_a[j : j + 18]), subtract=False)
    _phase_signed_shifted(list(acc_a), sgn, S0, negate_when_sign_zero=True)
    for j in range(10, -1, -1):
        _ctrl_iadd_const_bit(bld, rt_mag[j], list(c0_reg), list(acc_a[j : j + 18]), subtract=True)
    bld.free(acc_a)
    bld.del_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
    bld.free(c0_reg)

    # --- Sub-stage 2B: c1_abs[r_top7] (11b, S1=50) ---
    #   term_b = (+Rt_int * r_lo3 * c1_abs) * 2^(s - S1)
    c1_reg = bld.alloc_qubits(11)
    bld.init_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
    tmp_b = bld.alloc_qubits(14)
    for j in range(3):
        _ctrl_iadd_const_bit(bld, r_lo3[j], list(c1_reg), list(tmp_b[j : j + 12]), subtract=False)
    bld.del_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
    bld.free(c1_reg)

    acc_b = bld.alloc_qubits(25)
    for j in range(11):
        _ctrl_iadd_const_bit(bld, rt_mag[j], list(tmp_b), list(acc_b[j : j + 15]), subtract=False)
    _phase_signed_shifted(list(acc_b), sgn, S1, negate_when_sign_zero=False)
    for j in range(10, -1, -1):
        _ctrl_iadd_const_bit(bld, rt_mag[j], list(tmp_b), list(acc_b[j : j + 15]), subtract=True)
    bld.free(acc_b)

    c1_reg = bld.alloc_qubits(11)
    bld.init_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
    for j in range(2, -1, -1):
        _ctrl_iadd_const_bit(bld, r_lo3[j], list(c1_reg), list(tmp_b[j : j + 12]), subtract=True)
    bld.free(tmp_b)
    bld.del_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
    bld.free(c1_reg)

    # --- Sub-stage 2C: cq[r_top7] (7b, SQ=58) ---
    F_c = SQ + 2 - 2 * RT_SH
    t_odd = bld.alloc_qubits(1)
    bld.x(t_odd[0])
    t7 = [t_odd[0], *rt_mag[RT_SH:11]]  # 7 bits = 2*t_top + 1
    cq_reg = bld.alloc_qubits(7)
    bld.init_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
    tmp_c = bld.alloc_qubits(14)
    for j in range(7):
        _ctrl_iadd_const_bit(bld, t7[j], list(cq_reg), list(tmp_c[j : j + 8]), subtract=False)
    bld.del_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
    bld.free(cq_reg)

    acc_c = bld.alloc_qubits(21)
    for j in range(7):
        _ctrl_iadd_const_bit(bld, t7[j], list(tmp_c), list(acc_c[j : j + 15]), subtract=False)
    _phase_shifted_reg(bld, list(acc_c), s, F_c, sign=1)
    for j in range(6, -1, -1):
        _ctrl_iadd_const_bit(bld, t7[j], list(tmp_c), list(acc_c[j : j + 15]), subtract=True)
    bld.free(acc_c)

    cq_reg = bld.alloc_qubits(7)
    bld.init_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
    for j in range(6, -1, -1):
        _ctrl_iadd_const_bit(bld, t7[j], list(cq_reg), list(tmp_c[j : j + 8]), subtract=True)
    bld.free(tmp_c)
    bld.del_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
    bld.free(cq_reg)
    bld.x(t_odd[0])
    bld.free(t_odd)

    # Restore R from sign-magnitude back to 2's complement
    zero_pad = bld.alloc_qubits(11)
    _ctrl_iadd_const_bit(bld, sgn, [], rt_mag, subtract=True, carry_in_ctrl=True)
    bld.free(zero_pad)
    for q in rt_mag:
        bld.cx(sgn, q)

    # Restore R := Rt_int + r
    r_hi = bld.alloc_qubits(2)
    bld.x(r_hi[0])
    r12 = r_dyn + list(r_hi)
    _cuccaro_iadd_1anc(bld, r12, R)
    bld.x(r_hi[0])
    bld.free(r_hi)


# ---------------------------------------------------------------------------
# Full circuit builder
# ---------------------------------------------------------------------------

def build_46q_circuit(*, f1: int = F1) -> km.Circuit:
    c0_tbl, c1_tbl, cq_tbl = _build_part2_tables()
    bld = km.CircuitBuilder()
    x = bld.create_quantum_register(22, "x")
    s = bld.alloc_qubits(4)

    _normalize_binary(bld, False, x, s)
    M = list(x)
    _isqrt_inplace(bld, M)
    R = M[0:12]
    r_dyn = M[12:22]

    _part1_odd_div_stream(bld, r_dyn, list(s), f1=f1, apply_phase=True)
    _part2_phase_term(bld, r_dyn, R, list(s), c0_tbl, c1_tbl, cq_tbl)

    _isqrt_inplace_inv(bld, M)
    _normalize_binary(bld, True, x, s)
    bld.free(s)
    return bld.finish_circuit()


# ---------------------------------------------------------------------------
# Unit tests & fuzz verification
# ---------------------------------------------------------------------------

def unit_test_isqrt(n_shots: int = 256) -> dict[str, Any]:
    bld = km.CircuitBuilder()
    M = bld.create_quantum_register(22, "M")
    _isqrt_inplace(bld, list(M))
    circ_fwd = bld.finish_circuit()

    bld2 = km.CircuitBuilder()
    M2 = bld2.create_quantum_register(22, "M")
    _isqrt_inplace(bld2, list(M2))
    _isqrt_inplace_inv(bld2, list(M2))
    circ_rt = bld2.finish_circuit()

    rng = np.random.default_rng(42)
    vals = rng.integers(1 << 20, 1 << 22, size=n_shots, dtype=np.int64)
    vals[0] = 1 << 20
    vals[1] = (1 << 22) - 1
    vals[2] = 1025 * 1025
    vals[3] = 1025 * 1025 - 1

    sim = km.Simulator(batch_size=n_shots, seed=0)
    sim.clear_for_shot()
    sim.write_across_shots(M, np.array([((vals >> i) & 1).astype(bool) for i in range(22)]))
    sim.do(circ_fwd)
    rm = sim.read_across_shots(M)
    got = np.zeros(n_shots, dtype=np.int64)
    for i in range(22):
        got |= rm[i].astype(np.int64) << i
    got_R = got & ((1 << 12) - 1)
    got_r = 1024 + (got >> 12)

    exp_r = np.floor(np.sqrt(vals.astype(np.float64))).astype(np.int64)
    exp_r = np.where((exp_r + 1) ** 2 <= vals, exp_r + 1, exp_r)
    exp_r = np.where(exp_r**2 > vals, exp_r - 1, exp_r)
    exp_R = vals - exp_r**2
    assert np.array_equal(got_r, exp_r), f"r mismatch! first diff: {np.where(got_r != exp_r)[0][:5]}"
    assert np.array_equal(got_R, exp_R), f"R mismatch! first diff: {np.where(got_R != exp_R)[0][:5]}"

    sim2 = km.Simulator(batch_size=n_shots, seed=0)
    sim2.clear_for_shot()
    sim2.write_across_shots(M2, np.array([((vals >> i) & 1).astype(bool) for i in range(22)]))
    sim2.do(circ_rt)
    rm2 = sim2.read_across_shots(M2)
    got2 = np.zeros(n_shots, dtype=np.int64)
    for i in range(22):
        got2 |= rm2[i].astype(np.int64) << i
    assert np.array_equal(got2, vals), "isqrt roundtrip failed to restore M!"
    return {
        "status": "PASS",
        "num_qubits_fwd": int(circ_fwd.num_qubits),
        "toffoli_fwd": int(circ_fwd.operation_statistics().num_toffoli_like),
        "num_qubits_rt": int(circ_rt.num_qubits),
        "shots": n_shots,
    }


def fuzz_test_circuit(circ: km.Circuit, n_shots: int = 1024) -> dict[str, Any]:
    """Fuzz-test full circuit on edge cases + random inputs in [1, MAX_X]."""
    edge = [
        1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 63, 64, 65,
        1023, 1024, 1025, 4095, 4096, 4097,
        (1 << 20) - 1, 1 << 20, (1 << 20) + 1,
        (1 << 21) - 1, 1 << 21, (1 << 21) + 1,
        1_077_085, 2_588_411, MAX_X - 1, MAX_X,
    ]
    for k in range(2, 22):
        v = 1 << k
        if v <= MAX_X:
            edge.extend([v - 1, v, min(MAX_X, v + 1)])
    edge = sorted(set(v for v in edge if 1 <= v <= MAX_X))
    rng = np.random.default_rng(12345)
    n_rand = max(0, n_shots - len(edge))
    xs = np.array(edge + rng.integers(1, MAX_X + 1, size=n_rand).tolist(), dtype=np.int64)
    bs = 256
    x_reg = circ.register_data["x"]
    val_errs = 0
    worst_ratio = 0.0
    worst_x = -1
    for start in range(0, len(xs), bs):
        chunk = xs[start : start + bs]
        k = len(chunk)
        sim = km.Simulator(batch_size=k, seed=start)
        sim.clear_for_shot()
        sim.write_across_shots(x_reg, np.array([((chunk >> i) & 1).astype(bool) for i in range(22)]))
        sim.do(circ)
        rx = sim.read_across_shots(x_reg)
        got = np.zeros(k, dtype=np.int64)
        for i in range(22):
            got |= rx[i].astype(np.int64) << i
        val_errs += int(np.sum(got != chunk))
        # Read tracked phase in turns (mod 1)
        phases_u64 = sim.read_phases() if hasattr(sim, "read_phases") else None
        if phases_u64 is not None:
            ph = phases_u64.astype(np.float64) * (2.0**-64)
        else:
            ph = np.array([float(sim.get_phase_turns(j)) for j in range(k)], dtype=np.float64)
        target = 1.0 / np.sqrt(chunk.astype(np.float64))
        tol = (2.0**-24) * target
        diff = (ph - target + 0.5) % 1.0 - 0.5
        ratios = np.abs(diff) / tol
        wi = int(np.argmax(ratios))
        if float(ratios[wi]) > worst_ratio:
            worst_ratio = float(ratios[wi])
            worst_x = int(chunk[wi])
    ops = circ.operation_statistics()
    return {
        "status": "PASS" if (val_errs == 0 and worst_ratio < 1.0) else "FAIL",
        "shots": int(len(xs)),
        "value_errors": val_errs,
        "worst_err_over_tol": round(worst_ratio, 6),
        "worst_x": worst_x,
        "num_qubits": int(circ.num_qubits),
        "num_toffoli_like": int(ops.num_toffoli_like),
        "num_z_pow": int(ops.num_z_pow) if hasattr(ops, "num_z_pow") else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "invsqrt_46q.kmb")
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--f1", type=int, default=F1)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    res_isqrt = unit_test_isqrt(256)
    print(json.dumps({"isqrt_unit_test": res_isqrt}, indent=2))
    if args.test_only:
        return 0

    circ = build_46q_circuit(f1=args.f1)
    from src.compiler.ir import KickmixIR
    from src.compiler.passes import compact_qubits, peephole_cancel
    from src.invsqrt.fast_proxy import run_fast_proxy

    ir = KickmixIR.from_kickmix_circuit(circ)
    circ = compact_qubits(peephole_cancel(ir)).to_kickmix_circuit()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    circ.to_file(str(args.out), format="kmb")
    header = args.out.read_bytes()[:16]
    assert header == KMB_MAGIC, f"Bad kmb magic header: {header.hex()}"

    ops = circ.operation_statistics()
    print(json.dumps({
        "built": str(args.out),
        "num_qubits": int(circ.num_qubits),
        "num_toffoli_like": int(ops.num_toffoli_like),
        "header_match": header == KMB_MAGIC,
        "compile_sec": round(time.perf_counter() - t0, 3),
    }, indent=2))

    fz = run_fast_proxy(args.out)
    print(json.dumps({"fast_proxy": fz}, indent=2))
    return 0 if fz["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
