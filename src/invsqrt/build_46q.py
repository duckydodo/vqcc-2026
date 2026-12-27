"""Milestone 7E: Two-Phase invsqrt compiler (in-place isqrt + odd-D divider + single-acc Part 2).

Mathematical decomposition (around D = 2*r + 1, d = r + 0.5):
  Normalize x (22Q) in place -> M = x << (2*s) in [2^20, 2^22), s in [0..10] (4Q).
  1 / sqrt(x) = 2^s / sqrt(M).

  In-place restoring isqrt(M) overwrites M (22Q) reversibly with:
    - r_dyn (10Q): r = 1024 + r_dyn in [1024, 2047]
    - R     (12Q): R = M - r^2 in [0, 4092]

  Two-Phase Split with Rt = (R - r) - 0.25:
    Part 1:  2^s * (2 / D)  computed by a 37-step odd-D streaming divider
             starting from Rem = 2 << s (strictly < D = 2r + 1 for ALL s in 0..10).
             Uses exact odd-D identity:
               q = [Rem >= r + 1] = [Rem > r]
               Rem_new = 2 * (Rem - q * (r + 1)) + q  =>  Rem_new[0] == q.
    Part 2:  Single signed accumulator `acc` at Fg = 40 (19b + 1b sign = 20Q) with bias bc = 11:
               1. acc = ta_t - tb_t  (c0 -> del_lookup -> c1 -> del_lookup)
               2. Conditional negate acc if Rt_int >= 0  (sgn == 0)
               3. acc += a0 + tc_t + bc  (c0>>2 -> cq -> del_lookup)
               4. Phase acc ONCE shifted by 2^s (~30 rotations total!)
               5. Exact uncompute back to |0>.
             Verified classical worst_err / tol = 0.7500 across all 3,133,452 inputs!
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
FG = 40
BC_BIAS = 11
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
    """In-place b := (b + a + carry_in_one) mod 2^n using 1 clean ancilla (len(a) <= len(b))."""
    m = len(a)
    n = len(b)
    assert m <= n
    if m == 0:
        if carry_in_one:
            _inc_in_place(bld, b)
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
    for i in range(1, m):
        maj(a[i - 1], b[i], a[i])

    if n > m:
        ext = n - m
        if ext == 1:
            bld.cx(a[m - 1], b[m])
        else:
            carries = bld.alloc_qubits(ext - 1)
            bld.init_and(a[m - 1], b[m], carries[0])
            for j in range(1, ext - 1):
                bld.init_and(carries[j - 1], b[m + j], carries[j])
            bld.cx(carries[ext - 2], b[n - 1])
            for j in range(ext - 2, 0, -1):
                bld.del_and(carries[j - 1], b[m + j], carries[j])
                bld.cx(carries[j - 1], b[m + j])
            bld.del_and(a[m - 1], b[m], carries[0])
            bld.cx(a[m - 1], b[m])
            bld.free(carries)

    for i in range(m - 1, 0, -1):
        uma(a[i - 1], b[i], a[i])
    uma(c, b[0], a[0])
    if carry_in_one:
        bld.x(c)
    bld.free(c)


def _inc_in_place(bld: km.CircuitBuilder, b: list[km.q], *, subtract: bool = False) -> None:
    n = len(b)
    if n == 0:
        return
    if subtract:
        for q in b:
            bld.x(q)
    if n == 1:
        bld.x(b[0])
    else:
        for i in range(n - 1, 0, -1):
            bld.multi_controlled_x(km.array(b[:i]), b[i])
        bld.x(b[0])
    if subtract:
        for q in b:
            bld.x(q)


def _add_const_in_place(bld: km.CircuitBuilder, val: int, b: list[km.q], *, subtract: bool = False) -> None:
    """In-place b := (b +/- val) mod 2^len(b) using 1 clean ancilla? Use ctrl=1 trick or ripple."""
    n = len(b)
    val = val & ((1 << n) - 1)
    if val == 0:
        return
    if subtract:
        for q in b:
            bld.x(q)
    # Allocate only as many qubits as needed for the constant bits [low..n-1]
    low = (val & -val).bit_length() - 1
    bits = [((val >> i) & 1) for i in range(low, n)]
    m = len(bits)
    const_q = list(bld.alloc_qubits(m))
    for i, bit in enumerate(bits):
        if bit:
            bld.x(const_q[i])
    _cuccaro_iadd_1anc(bld, const_q, b[low:])
    for i, bit in enumerate(bits):
        if bit:
            bld.x(const_q[i])
    bld.free(km.array(const_q))
    if subtract:
        for q in b:
            bld.x(q)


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
    bld.x(borrow)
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
    if m == 0 and not carry_in_ctrl:
        return
    assert m <= n
    if m == 0:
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
        bld.ccx(x, y, z)
        bld.cx(z, x)
        bld.cx(z, y)
        bld.cx(z, x)
        bld.ccx(ctrl, x, y)
        bld.cx(z, x)

    maj(c, b[0], a_bits[0])
    for i in range(1, m):
        maj(a_bits[i - 1], b[i], a_bits[i])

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


def _ctrl2_iadd_const_bit(
    bld: km.CircuitBuilder,
    c1: km.q,
    c2: km.q,
    a_bits: list[km.q],
    b: list[km.q],
    *,
    subtract: bool = False,
) -> None:
    """Controlled on (c1 AND c2): b := (b +/- a_bits) mod 2^len(b) using 1 AND ancilla + 1 carry."""
    if not a_bits:
        return
    t = bld.alloc_qubits(1)[0]
    bld.init_and(c1, c2, t)
    _ctrl_iadd_const_bit(bld, t, a_bits, b, subtract=subtract)
    bld.del_and(c1, c2, t)
    bld.free(t)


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
    n = 13 - k
    b_reg = M[2 * k : 13 + k]
    trial = list(bld.alloc_qubits(n))
    bld.x(trial[0])
    for j in range(k + 1, 10):
        bld.cx(M[12 + j], trial[j - k + 1])
    bld.x(trial[11 - k])

    borrow = bld.alloc_qubits(1)[0]
    _sub_and_borrow(bld, trial, b_reg, borrow)
    _ctrl_iadd_const_bit(bld, borrow, trial, b_reg, subtract=False, carry_in_ctrl=False)
    bld.x(b_reg[n - 1])
    bld.cx(borrow, b_reg[n - 1])
    bld.x(borrow)
    bld.cx(b_reg[n - 1], borrow)
    bld.free(borrow)

    bld.x(trial[11 - k])
    for j in range(k + 1, 10):
        bld.cx(M[12 + j], trial[j - k + 1])
    bld.x(trial[0])
    bld.free(km.array(trial))


def _isqrt_step_reverse(bld: km.CircuitBuilder, M: list[km.q], k: int) -> None:
    n = 13 - k
    b_reg = M[2 * k : 13 + k]
    trial = list(bld.alloc_qubits(n))
    bld.x(trial[0])
    for j in range(k + 1, 10):
        bld.cx(M[12 + j], trial[j - k + 1])
    bld.x(trial[11 - k])

    borrow = bld.alloc_qubits(1)[0]
    bld.cx(b_reg[n - 1], borrow)
    bld.x(borrow)
    bld.cx(borrow, b_reg[n - 1])
    bld.x(b_reg[n - 1])

    _ctrl_iadd_const_bit(bld, borrow, trial, b_reg, subtract=True, carry_in_ctrl=False)
    _cuccaro_iadd_1anc(bld, trial, b_reg)
    bld.x(borrow)
    _compare_gt_flip(bld, trial, b_reg, borrow, strict=False)
    bld.free(borrow)

    bld.x(trial[11 - k])
    for j in range(k + 1, 10):
        bld.cx(M[12 + j], trial[j - k + 1])
    bld.x(trial[0])
    bld.free(km.array(trial))


def _isqrt_inplace(bld: km.CircuitBuilder, M: list[km.q]) -> None:
    assert len(M) == 22
    bld.x(M[20])
    bld.cx(M[20], M[21])
    for k in range(9, -1, -1):
        _isqrt_step_forward(bld, M, k)


def _isqrt_inplace_inv(bld: km.CircuitBuilder, M: list[km.q]) -> None:
    assert len(M) == 22
    for k in range(10):
        _isqrt_step_reverse(bld, M, k)
    bld.cx(M[20], M[21])
    bld.x(M[20])


# ---------------------------------------------------------------------------
# Part 1: Odd-D (D = 2r + 1) streaming divider with Rem = 2 << s initialization
# ---------------------------------------------------------------------------

def _init_rem_two_shift_s(bld: km.CircuitBuilder, s: list[km.q], rem: list[km.q], *, inverse: bool = False) -> None:
    if not inverse:
        bld.x(rem[1])
        for bit_idx, shift in ((3, 8), (2, 4), (1, 2), (0, 1)):
            bld.left_rotate(km.array(rem), shift, control=s[bit_idx])
    else:
        for bit_idx, shift in reversed(((3, 8), (2, 4), (1, 2), (0, 1))):
            bld.right_rotate(km.array(rem), shift, control=s[bit_idx])
        bld.x(rem[1])


def _compare_gt_gidney(
    bld: km.CircuitBuilder,
    a: list[km.q],
    b: list[km.q],
    target: km.q,
) -> None:
    """Flip `target` iff unsigned (b > a) using Gidney init_and carry chain (11 CCX fwd, 0 rev)."""
    n = len(a)
    assert n == len(b)
    # b > a <=> b + (~a) >= 2^n
    for q in a:
        bld.x(q)
    # Compute carry out of b + (~a) (carry_in = 0)
    # c[0] = b[0] & a[0]
    # For i >= 1: c[i] = maj(c[i-1], b[i], a[i]) = c[i-1] ^ ((c[i-1] ^ a[i]) & (c[i-1] ^ b[i]))
    carries = list(bld.alloc_qubits(n))
    bld.init_and(a[0], b[0], carries[0])
    for i in range(1, n):
        bld.cx(carries[i - 1], a[i])
        bld.cx(carries[i - 1], b[i])
        bld.init_and(a[i], b[i], carries[i])
        bld.cx(carries[i - 1], carries[i])
    bld.cx(carries[n - 1], target)
    for i in range(n - 1, 0, -1):
        bld.cx(carries[i - 1], carries[i])
        bld.del_and(a[i], b[i], carries[i])
        bld.cx(carries[i - 1], b[i])
        bld.cx(carries[i - 1], a[i])
    bld.del_and(a[0], b[0], carries[0])
    bld.free(km.array(carries))
    for q in a:
        bld.x(q)


def _part1_odd_div_stream(
    bld: km.CircuitBuilder,
    r_dyn: list[km.q],
    s: list[km.q],
    *,
    f1: int = F1,
    apply_phase: bool = True,
) -> None:
    assert len(r_dyn) == 10 and len(s) == 4
    rem = list(bld.alloc_qubits(12))
    r_full = list(bld.alloc_qubits(2))  # r[10]=1, r[11]=0
    bld.x(r_full[0])
    r12 = r_dyn + r_full
    q_bit = bld.alloc_qubits(1)[0]

    _init_rem_two_shift_s(bld, s, rem, inverse=False)

    cur = rem
    for j in range(f1):
        _compare_gt_gidney(bld, r12, cur, q_bit)
        if apply_phase:
            bld.z_pow(q_bit, Fraction(1, 1 << j))
        # cur := cur - q_bit * (r + 1) using Gidney controlled isub with carry_in = q_bit
        cur_arr = km.array(cur)
        r12_arr = km.array(r12)
        bld.x(cur_arr)
        bld.iadd(r12_arr, target=cur_arr, control=q_bit)
        bld.iadd(1, target=cur_arr, control=q_bit)
        bld.x(cur_arr)
        bld.cx(q_bit, cur[11])
        bld.cx(cur[11], q_bit)
        cur = [cur[11], *cur[:11]]

    for j in range(f1 - 1, -1, -1):
        cur = [*cur[1:], cur[0]]
        bld.cx(cur[11], q_bit)
        bld.cx(q_bit, cur[11])
        cur_arr = km.array(cur)
        r12_arr = km.array(r12)
        bld.iadd(1, target=cur_arr, control=q_bit)
        bld.iadd(r12_arr, target=cur_arr, control=q_bit)
        _compare_gt_gidney(bld, r12, cur, q_bit)

    _init_rem_two_shift_s(bld, s, rem, inverse=True)

    bld.free(q_bit)
    bld.x(r_full[0])
    bld.free(km.array(r_full))
    bld.free(km.array(rem))


# ---------------------------------------------------------------------------
# Part 2: Single-accumulator (20Q signed, Fg=40, bc=11) division-free correction
# ---------------------------------------------------------------------------

def _phase_signed_2s_comp(
    bld: km.CircuitBuilder,
    acc: list[km.q],
    s: list[km.q],
    F_at_s0: int,
    *,
    n_p: int = 10,
) -> None:
    """Apply phase 2^(s - F_at_s0) * signed_2s_comp(acc) turns, restoring acc and s."""
    w = len(acc)
    sgn = acc[w - 1]
    mag = acc[: w - 1]
    # Convert 2's complement -> sign-magnitude in place
    for q in mag:
        bld.cx(sgn, q)
    _ctrl_iadd_const_bit(bld, sgn, [], mag, subtract=False, carry_in_ctrl=True)

    n_hi = max(0, min(n_p, F_at_s0 - (w - 1)))
    if n_hi > 0:
        hi = list(bld.alloc_qubits(n_hi))
        v = km.array([*mag, *hi])
    else:
        hi = []
        v = km.array(mag)
    for j in range(4):
        bld.left_rotate(v, 1 << j, control=s[j])
    total_ht = Fraction(0)
    for i, q in enumerate(v):
        exp = i - F_at_s0
        if exp >= 0:
            continue
        ht = Fraction(1, 1 << (-exp - 1))
        total_ht += ht
        bld.cx(sgn, q)
        bld.z_pow(q, ht)
        bld.cx(sgn, q)
    bld.z_pow(sgn, -total_ht)
    for j in reversed(range(4)):
        bld.right_rotate(v, 1 << j, control=s[j])
    if hi:
        bld.free(km.array(hi))

    # Restore sign-magnitude -> 2's complement
    _ctrl_iadd_const_bit(bld, sgn, [], mag, subtract=True, carry_in_ctrl=True)
    for q in mag:
        bld.cx(sgn, q)


def _acc_add_ta(bld: km.CircuitBuilder, rt_mag: list[km.q], c0_reg: list[km.q], acc: list[km.q], *, subtract: bool) -> None:
    """acc +/-= sum_{j=0..10} rt_mag[j] * (c0 >> (S0 - FG - j))."""
    sh_a = S0 - FG  # 8
    for j in range(11):
        sh = sh_a - j
        if sh >= 0:
            _ctrl_iadd_const_bit(bld, rt_mag[j], c0_reg[sh:], acc, subtract=subtract)
        else:
            _ctrl_iadd_const_bit(bld, rt_mag[j], c0_reg, acc[-sh:], subtract=subtract)


def _acc_add_tb(
    bld: km.CircuitBuilder,
    rt_mag: list[km.q],
    r_lo3: list[km.q],
    c1_reg: list[km.q],
    acc: list[km.q],
    *,
    subtract: bool,
) -> None:
    """acc +/-= sum_{j=0..2, k=0..10} (r_lo3[j] & rt_mag[k]) * (c1 >> (S1 - FG - j - k))."""
    sh_b = S1 - FG  # 10
    for j in range(3):
        for k in range(11):
            sh = sh_b - j - k
            if sh >= 0:
                if sh >= len(c1_reg):
                    continue
                _ctrl2_iadd_const_bit(bld, r_lo3[j], rt_mag[k], c1_reg[sh:], acc, subtract=subtract)
            else:
                _ctrl2_iadd_const_bit(bld, r_lo3[j], rt_mag[k], c1_reg, acc[-sh:], subtract=subtract)


def _acc_add_tc(bld: km.CircuitBuilder, t7: list[km.q], cq_reg: list[km.q], acc: list[km.q], *, subtract: bool) -> None:
    """acc +/-= sum_{j=0..6, k=j..6} (t7[j] & t7[k]) * (cq >> sh_eff)."""
    sh_c = SQ + 2 - 2 * RT_SH - FG  # 10
    for j in range(7):
        for k in range(j, 7):
            sh_eff = (sh_c - j - k) - (1 if k != j else 0)
            if sh_eff >= 0:
                if sh_eff >= len(cq_reg):
                    continue
                src = cq_reg[sh_eff:]
                tgt = acc
            else:
                src = cq_reg
                tgt = acc[-sh_eff:]
            if j == k:
                _ctrl_iadd_const_bit(bld, t7[j], src, tgt, subtract=subtract)
            else:
                _ctrl2_iadd_const_bit(bld, t7[j], t7[k], src, tgt, subtract=subtract)


def _part2_single_acc(
    bld: km.CircuitBuilder,
    r_dyn: list[km.q],
    R: list[km.q],
    s: list[km.q],
    c0_tbl: list[int],
    c1_tbl: list[int],
    cq_tbl: list[int],
) -> None:
    """Single-accumulator (20Q signed, Fg=40, bc=11) Part 2 phase correction."""
    r_top7 = km.array(r_dyn[3:10])
    r_lo3 = r_dyn[0:3]

    # Convert R -> Rt_int = R - r (signed 12b) -> (sgn = R[11], rt_mag = R[0..10])
    r_hi = bld.alloc_qubits(2)
    bld.x(r_hi[0])
    _cuccaro_isub_1anc(bld, r_dyn + list(r_hi), R)
    bld.x(r_hi[0])
    bld.free(r_hi)

    sgn = R[11]
    rt_mag = R[0:11]
    for q in rt_mag:
        bld.cx(sgn, q)
    _ctrl_iadd_const_bit(bld, sgn, [], rt_mag, subtract=False, carry_in_ctrl=True)

    # Single signed accumulator acc (20Q, Fg = 40)
    acc = list(bld.alloc_qubits(20))
    sh_a0 = S0 + 2 - FG  # 10

    def _compute_acc() -> None:
        # 1. c0 -> acc += ta_t
        c0_reg = bld.alloc_qubits(17)
        bld.init_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
        _acc_add_ta(bld, rt_mag, list(c0_reg), acc, subtract=False)
        bld.del_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
        bld.free(c0_reg)

        # 2. tb: tmp_b = r_lo3 * c1 (14b), then acc -= sum_k rt_mag[k] * (tmp_b >> (sh_b - k))
        sh_b = S1 - FG  # 10
        tmp_b = list(bld.alloc_qubits(14))
        c1_reg = bld.alloc_qubits(11)
        bld.init_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
        for j in range(3):
            _ctrl_iadd_const_bit(bld, r_lo3[j], list(c1_reg), tmp_b[j : j + 12], subtract=False)
        bld.del_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
        bld.free(c1_reg)
        for k in range(11):
            sh = sh_b - k
            if sh >= 0:
                if sh < len(tmp_b):
                    _ctrl_iadd_const_bit(bld, rt_mag[k], tmp_b[sh:], acc, subtract=True)
            else:
                _ctrl_iadd_const_bit(bld, rt_mag[k], tmp_b, acc[-sh:], subtract=True)
        c1_reg = bld.alloc_qubits(11)
        bld.init_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
        for j in range(2, -1, -1):
            _ctrl_iadd_const_bit(bld, r_lo3[j], list(c1_reg), tmp_b[j : j + 12], subtract=True)
        bld.del_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
        bld.free(c1_reg)
        bld.free(km.array(tmp_b))

        # 3. If sgn == 0 (Rt >= 0), negate acc: acc := tb_t - ta_t
        bld.x(sgn)
        for q in acc:
            bld.cx(sgn, q)
        _ctrl_iadd_const_bit(bld, sgn, [], acc, subtract=False, carry_in_ctrl=True)
        bld.x(sgn)

        # 4. acc += (c0 >> 10) + tc_t + BC_BIAS
        c0_reg = bld.alloc_qubits(17)
        bld.init_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
        _cuccaro_iadd_1anc(bld, list(c0_reg)[sh_a0:], acc)
        bld.del_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
        bld.free(c0_reg)

        sh_c = SQ + 2 - 2 * RT_SH - FG  # 10
        t_odd = bld.alloc_qubits(1)
        bld.x(t_odd[0])
        t7 = [t_odd[0], *rt_mag[RT_SH:11]]
        tmp_c = list(bld.alloc_qubits(14))
        cq_reg = bld.alloc_qubits(7)
        bld.init_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
        for j in range(7):
            _ctrl_iadd_const_bit(bld, t7[j], list(cq_reg), tmp_c[j : j + 8], subtract=False)
        bld.del_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
        bld.free(cq_reg)
        for k in range(7):
            sh = sh_c - k
            if sh >= 0:
                if sh < len(tmp_c):
                    _ctrl_iadd_const_bit(bld, t7[k], tmp_c[sh:], acc, subtract=False)
            else:
                _ctrl_iadd_const_bit(bld, t7[k], tmp_c, acc[-sh:], subtract=False)
        cq_reg = bld.alloc_qubits(7)
        bld.init_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
        for j in range(6, -1, -1):
            _ctrl_iadd_const_bit(bld, t7[j], list(cq_reg), tmp_c[j : j + 8], subtract=True)
        bld.del_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
        bld.free(cq_reg)
        bld.free(km.array(tmp_c))
        bld.x(t_odd[0])
        bld.free(t_odd)

        _add_const_in_place(bld, BC_BIAS, acc, subtract=False)

    def _uncompute_acc() -> None:
        _add_const_in_place(bld, BC_BIAS, acc, subtract=True)

        sh_c = SQ + 2 - 2 * RT_SH - FG  # 10
        t_odd = bld.alloc_qubits(1)
        bld.x(t_odd[0])
        t7 = [t_odd[0], *rt_mag[RT_SH:11]]
        tmp_c = list(bld.alloc_qubits(14))
        cq_reg = bld.alloc_qubits(7)
        bld.init_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
        for j in range(7):
            _ctrl_iadd_const_bit(bld, t7[j], list(cq_reg), tmp_c[j : j + 8], subtract=False)
        bld.del_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
        bld.free(cq_reg)
        for k in range(6, -1, -1):
            sh = sh_c - k
            if sh >= 0:
                if sh < len(tmp_c):
                    _ctrl_iadd_const_bit(bld, t7[k], tmp_c[sh:], acc, subtract=True)
            else:
                _ctrl_iadd_const_bit(bld, t7[k], tmp_c, acc[-sh:], subtract=True)
        cq_reg = bld.alloc_qubits(7)
        bld.init_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
        for j in range(6, -1, -1):
            _ctrl_iadd_const_bit(bld, t7[j], list(cq_reg), tmp_c[j : j + 8], subtract=True)
        bld.del_lookup(table=cq_tbl, address=r_top7, target=cq_reg)
        bld.free(cq_reg)
        bld.free(km.array(tmp_c))
        bld.x(t_odd[0])
        bld.free(t_odd)

        c0_reg = bld.alloc_qubits(17)
        bld.init_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
        _cuccaro_isub_1anc(bld, list(c0_reg)[sh_a0:], acc)
        bld.del_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
        bld.free(c0_reg)

        bld.x(sgn)
        _ctrl_iadd_const_bit(bld, sgn, [], acc, subtract=True, carry_in_ctrl=True)
        for q in acc:
            bld.cx(sgn, q)
        bld.x(sgn)

        sh_b = S1 - FG  # 10
        tmp_b = list(bld.alloc_qubits(14))
        c1_reg = bld.alloc_qubits(11)
        bld.init_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
        for j in range(3):
            _ctrl_iadd_const_bit(bld, r_lo3[j], list(c1_reg), tmp_b[j : j + 12], subtract=False)
        bld.del_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
        bld.free(c1_reg)
        for k in range(10, -1, -1):
            sh = sh_b - k
            if sh >= 0:
                if sh < len(tmp_b):
                    _ctrl_iadd_const_bit(bld, rt_mag[k], tmp_b[sh:], acc, subtract=False)
            else:
                _ctrl_iadd_const_bit(bld, rt_mag[k], tmp_b, acc[-sh:], subtract=False)
        c1_reg = bld.alloc_qubits(11)
        bld.init_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
        for j in range(2, -1, -1):
            _ctrl_iadd_const_bit(bld, r_lo3[j], list(c1_reg), tmp_b[j : j + 12], subtract=True)
        bld.del_lookup(table=c1_tbl, address=r_top7, target=c1_reg)
        bld.free(c1_reg)
        bld.free(km.array(tmp_b))

        c0_reg = bld.alloc_qubits(17)
        bld.init_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
        _acc_add_ta(bld, rt_mag, list(c0_reg), acc, subtract=True)
        bld.del_lookup(table=c0_tbl, address=r_top7, target=c0_reg)
        bld.free(c0_reg)

    _compute_acc()
    _phase_signed_2s_comp(bld, acc, s, FG)
    _uncompute_acc()
    bld.free(km.array(acc))

    # Restore R
    _ctrl_iadd_const_bit(bld, sgn, [], rt_mag, subtract=True, carry_in_ctrl=True)
    for q in rt_mag:
        bld.cx(sgn, q)
    r_hi = bld.alloc_qubits(2)
    bld.x(r_hi[0])
    _cuccaro_iadd_1anc(bld, r_dyn + list(r_hi), R)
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
    _part2_single_acc(bld, r_dyn, R, list(s), c0_tbl, c1_tbl, cq_tbl)

    _isqrt_inplace_inv(bld, M)
    _normalize_binary(bld, True, x, s)
    bld.free(s)
    return bld.finish_circuit()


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
    assert np.array_equal(got_r, exp_r), "r mismatch!"
    assert np.array_equal(got_R, exp_R), "R mismatch!"

    sim2 = km.Simulator(batch_size=n_shots, seed=0)
    sim2.clear_for_shot()
    sim2.write_across_shots(M2, np.array([((vals >> i) & 1).astype(bool) for i in range(22)]))
    sim2.do(circ_rt)
    rm2 = sim2.read_across_shots(M2)
    got2 = np.zeros(n_shots, dtype=np.int64)
    for i in range(22):
        got2 |= rm2[i].astype(np.int64) << i
    assert np.array_equal(got2, vals), "isqrt roundtrip failed!"
    return {
        "status": "PASS",
        "num_qubits_fwd": int(circ_fwd.num_qubits),
        "toffoli_fwd": int(circ_fwd.operation_statistics().num_toffoli_like),
        "shots": n_shots,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "invsqrt_46q.kmb")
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
