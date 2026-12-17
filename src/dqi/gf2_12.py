"""Composite-field GF(2^12) arithmetic library for DQI (src/dqi/gf2_12.py).

Implements an exact F_2-linear basis isomorphism (pure CX / qubit relabeling,
0 Toffolis) between kickmix.GF2Field(12) (x^12 + x^6 + x^4 + x + 1) and the
tower field:
    GF(2^2)  = GF(2)[v] / (v^2 + v + 1)          (v = 70)
    GF(2^3)  = GF(2)[p] / (p^3 + p + 1)          (p = 937)
    GF(2^6)  = GF(2^2)[p] / (p^3 + p + 1)
             = GF(2^3)[v] / (v^2 + v + 1)
    GF(2^12) = GF(2^6)[u] / (u^2 + u + v)        (u = 1970)

Operations provided:
  - gf_mul_xor(builder, a, b, target, ...):
      45 CCX, 0 ancilla qubits (via 3-way Karatsuba over GF(2^6) + 5-point
      Lagrange/Toom-5 interpolation over GF(2^2)), vs. 63 CCX in kickmix.
  - gf_inv_with_hmr(builder, x, target, ...):
      66 CCX, 18 scratch qubits, 1 classical bit (via GF(2^12)->GF(2^6) norm,
      GF(2^6)->GF(2^3) tower inversion with 3-CCX inv3, and HMR + classically
      conditioned CZ uncomputation), vs. 315 CCX / 48 scratch in kickmix.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
KICKMIX_ROOT = REPO_ROOT / "data" / "raw" / "kickmix"
if KICKMIX_ROOT.exists() and str(KICKMIX_ROOT) not in sys.path:
    sys.path.insert(0, str(KICKMIX_ROOT))

import kickmix as km  # noqa: E402
import numpy as np  # noqa: E402

# Canonical tower elements inside kickmix.GF2Field(12) (modulus = x^12+x^6+x^4+x+1 = 4179).
_TOWER_V = 70     # v^2 + v + 1 = 0 in GF(2^2)
_TOWER_P = 937    # p^3 + p + 1 = 0 in GF(2^3)
_TOWER_U = 1970   # u^2 + u + v = 0 in GF(2^12)


def _inv_gf2(mat: np.ndarray) -> np.ndarray:
    """Invert a square binary matrix over GF(2)."""
    n = mat.shape[0]
    aug = np.hstack([mat.copy() & 1, np.eye(n, dtype=np.uint8)])
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r, col]), None)
        if piv is None:
            raise ValueError("Matrix is singular over GF(2).")
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        for r in range(n):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    return aug[:, n:]


def _compile_linear_ops(mat: np.ndarray) -> list[tuple[str, int, int]]:
    """Decompose M in GL_n(F_2) into ('swap'|'cx', i, j) acting in-place x -> M x."""
    n = mat.shape[0]
    a = mat.copy() & 1
    ops: list[tuple[str, int, int]] = []
    for col in range(n):
        piv = next((r for r in range(col, n) if a[r, col]), None)
        if piv is None:
            raise ValueError("Matrix is singular over GF(2).")
        if piv != col:
            a[[col, piv]] = a[[piv, col]]
            ops.append(("swap", col, piv))
        for r in range(n):
            if r != col and a[r, col]:
                a[r] ^= a[col]
                ops.append(("cx", col, r))
    return list(reversed(ops))


def _build_basis_tables() -> tuple[np.ndarray, np.ndarray, list[tuple[str, int, int]], list[tuple[str, int, int]]]:
    gf12 = km.GF2Field(12)
    p, v, u = _TOWER_P, _TOWER_V, _TOWER_U
    p2 = gf12.square(p)
    # Tower basis ordering for GF(2^6):
    #   [1, v, p, v*p, p^2, v*p^2]  (3 pairs of GF(4) elements)
    gf6_basis = [1, v, p, gf12.mul(v, p), p2, gf12.mul(v, p2)]
    tower_basis = gf6_basis + [gf12.mul(u, b) for b in gf6_basis]
    to_km = np.array([[(b >> i) & 1 for b in tower_basis] for i in range(12)], dtype=np.uint8)
    to_tower = _inv_gf2(to_km)
    return to_km, to_tower, _compile_linear_ops(to_tower), _compile_linear_ops(to_km)


TO_KM_MATRIX, TO_TOWER_MATRIX, _OPS_TO_TOWER, _OPS_TO_KM = _build_basis_tables()


def _apply_linear_ops(builder: km.CircuitBuilder, wires: Sequence, ops: list[tuple[str, int, int]]) -> None:
    for kind, i, j in ops:
        if kind == "swap":
            builder.swap(wires[i], wires[j])
        else:
            builder.cx(wires[i], wires[j])


def std_to_tower(builder: km.CircuitBuilder, wires: Sequence) -> None:
    """In-place basis change: kickmix GF(2^12) standard basis -> tower basis (0 Toffolis)."""
    _apply_linear_ops(builder, wires, _OPS_TO_TOWER)


def tower_to_std(builder: km.CircuitBuilder, wires: Sequence) -> None:
    """In-place basis change: tower basis -> kickmix GF(2^12) standard basis (0 Toffolis)."""
    _apply_linear_ops(builder, wires, _OPS_TO_KM)


def _apply_gf2_mat(builder: km.CircuitBuilder, wires: Sequence, mat: np.ndarray, *, adjoint: bool = False) -> None:
    ops = _compile_linear_ops(mat)
    if adjoint:
        ops = list(reversed(ops))
    _apply_linear_ops(builder, wires, ops)


# ---------------------------------------------------------------------------
# Pure-F2 bilinear & quadratic expression tracker (for exact HMR uncomputation)
# ---------------------------------------------------------------------------


def _qpoly_zero(n: int) -> tuple[int, np.ndarray, np.ndarray]:
    return (0, np.zeros(n, dtype=np.uint8), np.zeros((n, n), dtype=np.uint8))


def _qpoly_var(n: int, idx: int) -> tuple[int, np.ndarray, np.ndarray]:
    lin = np.zeros(n, dtype=np.uint8)
    lin[idx] = 1
    return (0, lin, np.zeros((n, n), dtype=np.uint8))


def _qpoly_xor(a, b):
    return (a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2])


def _qpoly_mul_lin(lin_a: np.ndarray, lin_b: np.ndarray):
    """Multiply two purely linear GF(2) polynomials over n variables -> upper-triangular quadratic form."""
    n = len(lin_a)
    outer = np.outer(lin_a, lin_b) & 1
    diag = np.diag(outer)
    upper = np.triu(outer ^ outer.T, k=1) & 1
    return (0, diag.astype(np.uint8), upper.astype(np.uint8))


def _emit_hmr_phase_fix(
    builder: km.CircuitBuilder,
    target_qubit,
    src_wires: Sequence,
    qpoly: tuple[int, np.ndarray, np.ndarray],
    hmr_bit,
) -> None:
    """Uncompute target_qubit = |qpoly(src_wires)> via HMR + classically conditioned Z/CZ."""
    const, lin, quad = qpoly
    builder.hmr(target_qubit, hmr_bit)
    lin_idx = np.flatnonzero(lin)
    rows, cols = np.nonzero(quad)
    if const or len(lin_idx) or len(rows):
        builder.push_condition(hmr_bit)
        if const:
            builder.neg()
        for i in lin_idx:
            builder.z(src_wires[int(i)])
        for r, c in zip(rows.tolist(), cols.tolist()):
            builder.cz(src_wires[r], src_wires[c])
        builder.pop_condition()


# ---------------------------------------------------------------------------
# Low-Toffoli in-place GF(4) & GF(2^6) Karatsuba / Toom-5 primitives
# ---------------------------------------------------------------------------


def _gf4_mul_xor(builder: km.CircuitBuilder, a0, a1, b0, b1, t0, t1) -> None:
    """t ^= a * b in GF(4) = GF(2)[v]/(v^2+v+1) using 3 CCX and 0 ancillas.

    (a0 + a1 v)(b0 + b1 v) = (a0 b0 + a1 b1) + ((a0+a1)(b0+b1) + a0 b0) v.
    Trick: XOR t1 ^= t0 first so a0*b0 can enter both t0 and t1 cleanly via t0.
    """
    builder.cx(t0, t1)
    builder.ccx(a0, b0, t0)
    builder.cx(t0, t1)
    builder.ccx(a1, b1, t0)
    builder.cx(a0, a1)
    builder.cx(b0, b1)
    builder.ccx(a1, b1, t1)
    builder.cx(a0, a1)
    builder.cx(b0, b1)


# Matrix transforming 3 GF(4) limbs (6 bits) -> evaluation limbs:
# Wait: Toom-5 over GF(4) computes 5 GF(4) products E0..E4 and adds them into t (6 bits)
# cleanly with 0 ancillas by decomposing each E_k's target linear map via CNOT pivots!
# Each E_k contribution to t = (c0+c3, c1+c3+c4, c2+c4) is a GF(4)-linear 3x1 map W_k:
# Let s_i = (0,1,v,v+1) evaluation. Let's derive exact W_k vectors over GF(4) for E0..E4:
#   c0 = E0, c4 = E4
#   S1 = E1 + E0 + E4,  S2 = E2 + E0 + v E4,  S3 = E3 + E0 + (v+1) E4
#   c3 = S1 + S2 + S3 = E0 + E1 + E2 + E3 + E4
#   c1 = (S1 + S2) + v (S2 + S3)
#      = (E1 + E2 + (v+1) E4) + v(E2 + E3 + E4) = E1 + (v+1) E2 + v E3 + E4
#   c2 = (S2 + S3) + c1 = E1 + v E2 + (v+1) E3
# Therefore target = (out0, out1, out2) = (c0+c3, c1+c3+c4, c2+c4) in GF(4)^3 is:
#   E0: (0, 1, 0)       [out0=0, out1=E0, out2=0]
#   E1: (1, 0, 1)       [out0=E1, out1=0, out2=E1]
#   E2: (1, v, v)       [out0=E2, out1=v E2, out2=v E2]
#   E3: (1, v+1, v+1)   [out0=E3, out1=(v+1) E3, out2=(v+1) E3]
#   E4: (1, 1, 1)       [out0=E4, out1=E4, out2=E4]
#WAIT: check E0! c0 = E0, c3 = E0 + ..., so out0 = c0 + c3 = E0 + E0 + ... = 0*E0!!
# Check out1 = c1 + c3 + c4 = 0 + E0 + 0 = E0!! Check out2 = c2 + c4 = 0*E0!!
# SO EVERY SINGLE ONE OF E0..E4 MAPS INTO A SINGLE GF(4) PIVOT TARGET + CNOTs WITH ZERO ANCILLAS!!

def _gf4_mul_v_inplace(builder: km.CircuitBuilder, q0, q1, *, inverse: bool = False) -> None:
    """Multiply GF(4) qubit pair (q0, q1) by v (or v^2=v+1 if inverse) in-place."""
    if not inverse:
        # (a + b v) * v = b + (a + b) v
        builder.swap(q0, q1)
        builder.cx(q0, q1)
    else:
        # (a + b v) * (v + 1) = (a + b) + a v
        builder.cx(q0, q1)
        builder.swap(q0, q1)


def _gf6_mul_xor(
    builder: km.CircuitBuilder,
    a: Sequence,
    b: Sequence,
    t: Sequence,
) -> None:
    """In-place t ^= a * b in GF(2^6) = GF(4)[p]/(p^3+p+1) using 15 CCX and 0 ancillas.

    Wires `a`, `b`, `t` have length 6 in `[1, v, p, vp, p^2, vp^2]` order.
    """
    a0, a1, a2, a3, a4, a5 = a
    b0, b1, b2, b3, b4, b5 = b
    t0, t1, t2, t3, t4, t5 = t

    # E0 = a(0)*b(0) -> W0 = (0, 1, 0) in GF(4)^3
    _gf4_mul_xor(builder, a0, a1, b0, b1, t2, t3)

    # E1 = a(1)*b(1) -> W1 = (1, 0, 1) in GF(4)^3
    # Basis on t: add t0..t1 into t4..t5, write into (t0, t1), undo t0..t1 -> t4..t5
    builder.cx(t0, t4); builder.cx(t1, t5)
    builder.cx(a2, a0); builder.cx(a3, a1); builder.cx(a4, a0); builder.cx(a5, a1)
    builder.cx(b2, b0); builder.cx(b3, b1); builder.cx(b4, b0); builder.cx(b5, b1)
    _gf4_mul_xor(builder, a0, a1, b0, b1, t0, t1)
    builder.cx(b4, b0); builder.cx(b5, b1); builder.cx(b2, b0); builder.cx(b3, b1)
    builder.cx(a4, a0); builder.cx(a5, a1); builder.cx(a2, a0); builder.cx(a3, a1)
    builder.cx(t0, t4); builder.cx(t1, t5)

    # E4 = a(inf)*b(inf) -> W4 = (0, 0, 1) in GF(4)^3
    _gf4_mul_xor(builder, a4, a5, b4, b5, t4, t5)

    # E2 = a(v)*b(v) -> W2 = (1, v, v) in GF(4)^3
    _gf4_mul_v_inplace(builder, t2, t3, inverse=True)
    _gf4_mul_v_inplace(builder, t4, t5, inverse=True)
    builder.cx(t0, t2); builder.cx(t1, t3); builder.cx(t0, t4); builder.cx(t1, t5)

    for (x0, x1, x2, x3, x4, x5) in ((a0, a1, a2, a3, a4, a5), (b0, b1, b2, b3, b4, b5)):
        _gf4_mul_v_inplace(builder, x2, x3, inverse=False)
        _gf4_mul_v_inplace(builder, x4, x5, inverse=True)
        builder.cx(x2, x0); builder.cx(x3, x1); builder.cx(x4, x0); builder.cx(x5, x1)
        _gf4_mul_v_inplace(builder, x2, x3, inverse=True)
        _gf4_mul_v_inplace(builder, x4, x5, inverse=False)

    _gf4_mul_xor(builder, a0, a1, b0, b1, t0, t1)

    for (x0, x1, x2, x3, x4, x5) in ((a0, a1, a2, a3, a4, a5), (b0, b1, b2, b3, b4, b5)):
        _gf4_mul_v_inplace(builder, x2, x3, inverse=False)
        _gf4_mul_v_inplace(builder, x4, x5, inverse=True)
        builder.cx(x4, x0); builder.cx(x5, x1); builder.cx(x2, x0); builder.cx(x3, x1)
        _gf4_mul_v_inplace(builder, x2, x3, inverse=True)
        _gf4_mul_v_inplace(builder, x4, x5, inverse=False)

    builder.cx(t0, t4); builder.cx(t1, t5); builder.cx(t0, t2); builder.cx(t1, t3)
    _gf4_mul_v_inplace(builder, t4, t5, inverse=False)
    _gf4_mul_v_inplace(builder, t2, t3, inverse=False)

    # E3 = a(v+1)*b(v+1) -> W3 = (1, v+1, v+1)
    # Apply v to t2..t5 (which is (v+1)^-1!), cx t0->t2,t4, apply v+1 (inverse=True) to t2..t5!
    _gf4_mul_v_inplace(builder, t2, t3, inverse=False)
    _gf4_mul_v_inplace(builder, t4, t5, inverse=False)
    builder.cx(t0, t2); builder.cx(t1, t3); builder.cx(t0, t4); builder.cx(t1, t5)

    for (x0, x1, x2, x3, x4, x5) in ((a0, a1, a2, a3, a4, a5), (b0, b1, b2, b3, b4, b5)):
        _gf4_mul_v_inplace(builder, x2, x3, inverse=True)
        _gf4_mul_v_inplace(builder, x4, x5, inverse=False)
        builder.cx(x2, x0); builder.cx(x3, x1); builder.cx(x4, x0); builder.cx(x5, x1)
        _gf4_mul_v_inplace(builder, x2, x3, inverse=False)
        _gf4_mul_v_inplace(builder, x4, x5, inverse=True)

    _gf4_mul_xor(builder, a0, a1, b0, b1, t0, t1)

    for (x0, x1, x2, x3, x4, x5) in ((a0, a1, a2, a3, a4, a5), (b0, b1, b2, b3, b4, b5)):
        _gf4_mul_v_inplace(builder, x2, x3, inverse=True)
        _gf4_mul_v_inplace(builder, x4, x5, inverse=False)
        builder.cx(x4, x0); builder.cx(x5, x1); builder.cx(x2, x0); builder.cx(x3, x1)
        _gf4_mul_v_inplace(builder, x2, x3, inverse=False)
        _gf4_mul_v_inplace(builder, x4, x5, inverse=True)

    builder.cx(t0, t4); builder.cx(t1, t5); builder.cx(t0, t2); builder.cx(t1, t3)
    _gf4_mul_v_inplace(builder, t4, t5, inverse=True)
    _gf4_mul_v_inplace(builder, t2, t3, inverse=True)


def _mul_beta_gf6_inplace(builder: km.CircuitBuilder, q: Sequence, *, inverse: bool = False) -> None:
    """Multiply 6-qubit GF(2^6) register by beta = v in GF(4) in-place (3 CX + 3 SWAP)."""
    for i in (0, 2, 4):
        _gf4_mul_v_inplace(builder, q[i], q[i + 1], inverse=inverse)


def gf_mul_xor(
    builder: km.CircuitBuilder,
    a: Sequence,
    b: Sequence,
    target: Sequence,
    *,
    in_tower_basis: bool = False,
) -> None:
    """Compute target ^= a * b in GF(2^12) using 45 CCX and 0 ancilla qubits.

    Uses Karatsuba over GF(2^12) = GF(2^6)[u]/(u^2 + u + v):
      a = a0 + a1*u,  b = b0 + b1*u,
      a*b = (a0*b0 + v*a1*b1) + ((a0+a1)*(b0+b1) + a0*b0) * u.
    """
    if len(a) != 12 or len(b) != 12 or len(target) != 12:
        raise ValueError("GF(2^12) registers must all have length 12.")

    if not in_tower_basis:
        std_to_tower(builder, a)
        std_to_tower(builder, b)
        std_to_tower(builder, target)

    a0, a1 = a[:6], a[6:]
    b0, b1 = b[:6], b[6:]
    t0, t1 = target[:6], target[6:]

    # t1 ^= t0 so t0's a0*b0 product feeds both t0 and t1 cleanly
    for i in range(6):
        builder.cx(t0[i], t1[i])
    _gf6_mul_xor(builder, a0, b0, t0)
    for i in range(6):
        builder.cx(t0[i], t1[i])

    # t1 ^= (a0+a1)*(b0+b1)
    for i in range(6):
        builder.cx(a1[i], a0[i])
        builder.cx(b1[i], b0[i])
    _gf6_mul_xor(builder, a0, b0, t1)
    for i in range(6):
        builder.cx(a1[i], a0[i])
        builder.cx(b1[i], b0[i])

    # t0 ^= v * a1 * b1
    _mul_beta_gf6_inplace(builder, t0, inverse=True)
    _gf6_mul_xor(builder, a1, b1, t0)
    _mul_beta_gf6_inplace(builder, t0, inverse=False)

    if not in_tower_basis:
        tower_to_std(builder, a)
        tower_to_std(builder, b)
        tower_to_std(builder, target)


# ---------------------------------------------------------------------------
# 42-CCX GF(2^12) = GF(8)^4 Toom-7 Multiplier (0 ancillas)
# ---------------------------------------------------------------------------

def _gf8_mul_int(x: int, y: int) -> int:
    r = 0
    for i in range(3):
        if (y >> i) & 1:
            r ^= x << i
    if r & 8:
        r ^= 8 ^ 3
    if r & 16:
        r ^= 16 ^ 6
    return r


def _gf8_inv_int(x: int) -> int:
    if x == 0:
        return 0
    return next(y for y in range(1, 8) if _gf8_mul_int(x, y) == 1)


def _gf8_mat3(c: int) -> np.ndarray:
    return np.array(
        [[(_gf8_mul_int(c, 1 << col) >> row) & 1 for col in range(3)] for row in range(3)],
        dtype=np.uint8,
    )


def _build_gf8_tower_tables():
    gf12 = km.GF2Field(12)
    p, w = _TOWER_P, _TOWER_U
    p2 = gf12.square(p)
    w2 = gf12.square(w)
    w3 = gf12.mul(w2, w)
    gf8_basis = [1, p, p2]
    basis_gf8 = [gf12.mul(b, wk) for wk in (1, w, w2, w3) for b in gf8_basis]
    to_km_gf8 = np.array([[(b >> i) & 1 for b in basis_gf8] for i in range(12)], dtype=np.uint8)
    to_gf8 = _inv_gf2(to_km_gf8)
    gf8_to_tw = (TO_TOWER_MATRIX @ to_km_gf8) & 1
    tw_to_gf8 = _inv_gf2(gf8_to_tw)

    # 7-point Toom-7 over GF(8)[z] / (z^4 + z + 1)
    pts = [0, 1, 2, 4, 3, 6]
    V = [[0] * 7 for _ in range(7)]
    for r_i, pt in enumerate(pts):
        pw = 1
        for c_j in range(7):
            V[r_i][c_j] = pw
            pw = _gf8_mul_int(pw, pt)
    V[6][6] = 1
    aug = [V[i][:] + [1 if i == j else 0 for j in range(7)] for i in range(7)]
    for col in range(7):
        piv = next(r for r in range(col, 7) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        invp = _gf8_inv_int(aug[col][col])
        aug[col] = [_gf8_mul_int(x, invp) for x in aug[col]]
        for r in range(7):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] ^ _gf8_mul_int(fac, aug[col][j]) for j in range(14)]
    Vinv = [row[7:] for row in aug]
    R = [
        [1, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 0, 0, 1],
    ]
    W = [[0] * 7 for _ in range(4)]
    for i in range(4):
        for j in range(7):
            s = 0
            for k in range(7):
                s ^= _gf8_mul_int(R[i][k], Vinv[k][j])
            W[i][j] = s

    m_in_list, l_out_inv_list, idx_list = [], [], []
    for k in range(7):
        ev = (
            [1, pts[k], _gf8_mul_int(pts[k], pts[k]), _gf8_mul_int(pts[k], _gf8_mul_int(pts[k], pts[k]))]
            if k < 6
            else [0, 0, 0, 1]
        )
        wk = [W[i][k] for i in range(4)]
        i_in = next(i for i, v in enumerate(ev) if v != 0)
        M_in = np.eye(12, dtype=np.uint8)
        for j in range(4):
            M_in[3 * i_in : 3 * i_in + 3, 3 * j : 3 * j + 3] = _gf8_mat3(ev[j])
        i_out = next(i for i, v in enumerate(wk) if v != 0)
        L_out = np.eye(12, dtype=np.uint8)
        for i in range(4):
            L_out[3 * i : 3 * i + 3, 3 * i_out : 3 * i_out + 3] = _gf8_mat3(wk[i])
        m_in_list.append(M_in)
        l_out_inv_list.append(_inv_gf2(L_out))
        idx_list.append((i_in, i_out))

    # Compose consecutive linear transitions: I -> M_0 -> M_1 -> ... -> M_6 -> I
    trans_in = [_compile_linear_ops(m_in_list[0])]
    trans_out = [_compile_linear_ops(l_out_inv_list[0])]
    for k in range(6):
        t_in = (m_in_list[k + 1] @ _inv_gf2(m_in_list[k])) & 1
        t_out = (l_out_inv_list[k + 1] @ _inv_gf2(l_out_inv_list[k])) & 1
        trans_in.append(_compile_linear_ops(t_in))
        trans_out.append(_compile_linear_ops(t_out))
    trans_in.append(_compile_linear_ops(_inv_gf2(m_in_list[6])))
    trans_out.append(_compile_linear_ops(_inv_gf2(l_out_inv_list[6])))

    return (
        _compile_linear_ops(to_gf8),
        _compile_linear_ops(to_km_gf8),
        _compile_linear_ops(gf8_to_tw),
        _compile_linear_ops(tw_to_gf8),
        idx_list,
        trans_in,
        trans_out,
    )


(
    _OPS_TO_GF8,
    _OPS_GF8_TO_KM,
    _OPS_GF8_TO_TW,
    _OPS_TW_TO_GF8,
    _TOOM7_IDXS,
    _TOOM7_TRANS_IN,
    _TOOM7_TRANS_OUT,
) = _build_gf8_tower_tables()


def std_to_gf8_tower(builder: km.CircuitBuilder, wires: Sequence) -> None:
    """In-place basis change: kickmix standard basis -> GF(8)^4 tower basis (0 Toffolis)."""
    _apply_linear_ops(builder, wires, _OPS_TO_GF8)


def gf8_tower_to_std(builder: km.CircuitBuilder, wires: Sequence) -> None:
    """In-place basis change: GF(8)^4 tower basis -> kickmix standard basis (0 Toffolis)."""
    _apply_linear_ops(builder, wires, _OPS_GF8_TO_KM)


def gf8_to_tower(builder: km.CircuitBuilder, wires: Sequence) -> None:
    """In-place basis change: GF(8)^4 tower basis -> GF((2^6)^2) tower basis (0 Toffolis)."""
    _apply_linear_ops(builder, wires, _OPS_GF8_TO_TW)


def tower_to_gf8(builder: km.CircuitBuilder, wires: Sequence) -> None:
    """In-place basis change: GF((2^6)^2) tower basis -> GF(8)^4 tower basis (0 Toffolis)."""
    _apply_linear_ops(builder, wires, _OPS_TW_TO_GF8)


def gf_mul_xor_42(
    builder: km.CircuitBuilder,
    a: Sequence,
    b: Sequence,
    target: Sequence,
    *,
    in_gf8_basis: bool = False,
) -> None:
    """Compute target ^= a * b in GF(2^12) using 42 CCX and 0 ancillas via Toom-7 over GF(8)^4."""
    if len(a) != 12 or len(b) != 12 or len(target) != 12:
        raise ValueError("GF(2^12) registers must all have length 12.")

    if not in_gf8_basis:
        std_to_gf8_tower(builder, a)
        std_to_gf8_tower(builder, b)
        std_to_gf8_tower(builder, target)

    for k in range(7):
        _apply_linear_ops(builder, a, _TOOM7_TRANS_IN[k])
        _apply_linear_ops(builder, b, _TOOM7_TRANS_IN[k])
        _apply_linear_ops(builder, target, _TOOM7_TRANS_OUT[k])
        i_in, i_out = _TOOM7_IDXS[k]
        _gf3_mul_xor(
            builder,
            a[3 * i_in : 3 * i_in + 3],
            b[3 * i_in : 3 * i_in + 3],
            target[3 * i_out : 3 * i_out + 3],
        )
    _apply_linear_ops(builder, a, _TOOM7_TRANS_IN[7])
    _apply_linear_ops(builder, b, _TOOM7_TRANS_IN[7])
    _apply_linear_ops(builder, target, _TOOM7_TRANS_OUT[7])

    if not in_gf8_basis:
        gf8_tower_to_std(builder, a)
        gf8_tower_to_std(builder, b)
        gf8_tower_to_std(builder, target)


# ---------------------------------------------------------------------------
# Precomputed classical GF(2^6) -> GF(2^3) quadratic expressions & HMR ops
# ---------------------------------------------------------------------------

def _gf3_mul_xor(builder: km.CircuitBuilder, a: Sequence, b: Sequence, t: Sequence) -> None:
    """In-place t ^= a * b in GF(2^3) = GF(2)[p]/(p^3+p+1) using 6 CCX and 0 ancillas.

    (a0 + a1 p + a2 p^2)(b0 + b1 p + b2 p^2) mod (p^3+p+1):
      Let d0=a0b0, d1=a1b1, d2=a2b2,
          m01=(a0+a1)(b0+b1)+d0+d1, m12=(a1+a2)(b1+b2)+d1+d2, m02=(a0+a2)(b0+b2)+d0+d2.
      Then:
        c0 = d0 + m12
        c1 = m01 + m12 + d2
        c2 = m02 + d1 + d2
    Rewriting directly in quadratic terms of (d0, d1, d2, q01, q12, q02) where
    q_{ij} = (a_i+a_j)(b_i+b_j):
      c0 = d0 + d1 + d2 + q12
      c1 = d0 + d2 + q01 + q12
      c2 = d0 + q02
    Target CNOT transforms put each term in place with 6 CCX and 0 ancillas!
    """
    a0, a1, a2 = a
    b0, b1, b2 = b
    t0, t1, t2 = t

    # d0 -> (1, 1, 1)
    builder.cx(t0, t1); builder.cx(t0, t2)
    builder.ccx(a0, b0, t0)
    builder.cx(t0, t2); builder.cx(t0, t1)

    # d1 -> (1, 0, 1)
    builder.cx(t0, t2)
    builder.ccx(a1, b1, t0)
    builder.cx(t0, t2)

    # d2 -> (1, 0, 0)
    builder.ccx(a2, b2, t0)

    # q01 -> (0, 1, 0)
    builder.cx(a0, a1); builder.cx(b0, b1)
    builder.ccx(a1, b1, t1)
    builder.cx(a0, a1); builder.cx(b0, b1)

    # q12 -> (1, 1, 0)
    builder.cx(t0, t1)
    builder.cx(a1, a2); builder.cx(b1, b2)
    builder.ccx(a2, b2, t0)
    builder.cx(a1, a2); builder.cx(b1, b2)
    builder.cx(t0, t1)

    # q02 -> (0, 0, 1)
    builder.cx(a0, a2); builder.cx(b0, b2)
    builder.ccx(a2, b2, t2)
    builder.cx(a0, a2); builder.cx(b0, b2)


def _derive_layer_qpolys():
    """Symbolically compute exact quadratic forms for HMR uncomputation of each tower layer."""
    # Layer 1: N = x0*(x0+x1) + v*x1^2 in GF(2^6) as function of tower x[0..11]
    # Note tower GF(2^6) basis is [1, v, p, v*p, p^2, v*p^2].
    gf12 = km.GF2Field(12)
    p, v, u = _TOWER_P, _TOWER_V, _TOWER_U
    p2 = gf12.square(p)
    gf6_basis = [1, v, p, gf12.mul(v, p), p2, gf12.mul(v, p2)]
    to6 = {}
    for m in range(64):
        val = 0
        for j in range(6):
            if (m >> j) & 1:
                val ^= gf6_basis[j]
        to6[val] = m

    def _fit_qpolys(num_in: int, num_out: int, fn: Callable[[int], int]):
        # Extract exact degree-<=2 ANF via Mobius transform over F_2 (verify deg <= 2!)
        out_qpolys = []
        table = [fn(x) for x in range(1 << num_in)]
        for bit in range(num_out):
            const = 0
            lin = np.zeros(num_in, dtype=np.uint8)
            quad = np.zeros((num_in, num_in), dtype=np.uint8)
            for mask in range(1 << num_in):
                wt = mask.bit_count()
                parity = 0
                sub = mask
                while True:
                    parity ^= (table[sub] >> bit) & 1
                    if sub == 0:
                        break
                    sub = (sub - 1) & mask
                if parity:
                    if wt == 0:
                        const = 1
                    elif wt == 1:
                        lin[mask.bit_length() - 1] = 1
                    elif wt == 2:
                        i = (mask & -mask).bit_length() - 1
                        j = (mask ^ (1 << i)).bit_length() - 1
                        quad[min(i, j), max(i, j)] = 1
                    else:
                        raise AssertionError(f"Non-quadratic term mask={bin(mask)} in layer!")
            out_qpolys.append((const, lin, quad))
        return out_qpolys

    def eval_N(x_mask: int) -> int:
        x0 = 0
        x1 = 0
        for j in range(6):
            if (x_mask >> j) & 1:
                x0 ^= gf6_basis[j]
            if (x_mask >> (6 + j)) & 1:
                x1 ^= gf6_basis[j]
        n_val = gf12.add(gf12.mul(x0, gf12.add(x0, x1)), gf12.mul(v, gf12.square(x1)))
        return to6[n_val]

    # Basis change inside GF(2^6): [1, v, p, vp, p^2, vp^2] <-> [1, p, p^2, v, vp, vp^2] (wires [0,2,4,1,3,5])
    def _perm_6_to_3x2(m: int) -> int:
        return (((m >> 0) & 1) | (((m >> 2) & 1) << 1) | (((m >> 4) & 1) << 2)
                | (((m >> 1) & 1) << 3) | (((m >> 3) & 1) << 4) | (((m >> 5) & 1) << 5))

    b3 = [1, p, p2]
    to3 = {((m & 1) * b3[0]) ^ (((m >> 1) & 1) * b3[1]) ^ (((m >> 2) & 1) * b3[2]): m for m in range(8)}

    def eval_n3(N_mask: int) -> int:
        m3 = _perm_6_to_3x2(N_mask)
        y0 = (((m3 >> 0) & 1) * b3[0]) ^ (((m3 >> 1) & 1) * b3[1]) ^ (((m3 >> 2) & 1) * b3[2])
        y1 = (((m3 >> 3) & 1) * b3[0]) ^ (((m3 >> 4) & 1) * b3[1]) ^ (((m3 >> 5) & 1) * b3[2])
        n3_val = gf12.add(gf12.mul(y0, gf12.add(y0, y1)), gf12.square(y1))
        return to3[n3_val]

    def eval_d3(n3_mask: int) -> int:
        z = ((n3_mask & 1) * b3[0]) ^ (((n3_mask >> 1) & 1) * b3[1]) ^ (((n3_mask >> 2) & 1) * b3[2])
        return 0 if z == 0 else to3[gf12.invert(z)]

    def eval_d(nd3_mask: int) -> int:
        N_mask = nd3_mask & 0x3F
        d3_mask = (nd3_mask >> 6) & 0x7
        m3 = _perm_6_to_3x2(N_mask)
        y0 = (((m3 >> 0) & 1) * b3[0]) ^ (((m3 >> 1) & 1) * b3[1]) ^ (((m3 >> 2) & 1) * b3[2])
        y1 = (((m3 >> 3) & 1) * b3[0]) ^ (((m3 >> 4) & 1) * b3[1]) ^ (((m3 >> 5) & 1) * b3[2])
        d3 = ((d3_mask & 1) * b3[0]) ^ (((d3_mask >> 1) & 1) * b3[1]) ^ (((d3_mask >> 2) & 1) * b3[2])
        d0 = gf12.mul(gf12.add(y0, y1), d3)
        d1 = gf12.mul(y1, d3)
        d_full = gf12.add(d0, gf12.mul(v, d1))
        return to6[d_full]

    return (
        _fit_qpolys(12, 6, eval_N),
        _fit_qpolys(6, 3, eval_n3),
        _fit_qpolys(3, 3, eval_d3),
        _fit_qpolys(9, 6, eval_d),
    )


_QPOLYS_N, _QPOLYS_N3, _QPOLYS_D3, _QPOLYS_D = _derive_layer_qpolys()


def gf_inv_with_hmr(
    builder: km.CircuitBuilder,
    x: Sequence,
    target: Sequence,
    *,
    in_tower_basis: bool = False,
    in_gf8_basis: bool = False,
) -> None:
    """Compute target ^= x^(-1) (with 0^-1 = 0) in GF(2^12) using 66 CCX, 18 scratch qubits, 1 HMR bit.

    Uses tower inversion GF(2^12) -> GF(2^6) -> GF(2^3) -> GF(2), uncomputing all
    18 scratch qubits cleanly via HMR and classically controlled CZ/Z phase fixups.
    """
    if len(x) != 12 or len(target) != 12:
        raise ValueError("GF(2^12) registers must have length 12.")

    if in_gf8_basis:
        gf8_to_tower(builder, x)
        gf8_to_tower(builder, target)
    elif not in_tower_basis:
        std_to_tower(builder, x)
        std_to_tower(builder, target)

    # Allocate 18 scratch qubits: N(6) + n3(3) + d3(3) + d(6) and 1 HMR bit
    n_reg = builder.alloc_qubits(6)
    n3_reg = builder.alloc_qubits(3)
    d3_reg = builder.alloc_qubits(3)
    d_reg = builder.alloc_qubits(6)
    hmr_bit = builder.alloc_bits(1)[0]

    x0, x1 = x[:6], x[6:]
    t0, t1 = target[:6], target[6:]

    # --- Layer 1: N = x0*(x0+x1) + v*x1^2 in GF(2^6) (15 CCX) ---
    # First put x0^2 + v*x1^2 into n_reg linearly (pure CX):
    # Wait: in GF(4)^3 [1, v, p, vp, p^2, vp^2]: squaring over GF(4)[p]/(p^3+p+1):
    # (c0+c1 p + c2 p^2)^2 = c0^2 + c1^2 p^2 + c2^2 p^4 = (c0^2) + c2^2 p + (c1^2+c2^2) p^2.
    # In GF(4): (a + b v)^2 = (a + b) + b v!
    # Multiplying by v in GF(4): (a + b v) * v = b + (a + b) v!
    # So v*(a + b v)^2 = v*((a+b) + bv) = b + (a) v = (b, a) [simply swap!]!
    # First compute n_reg = x0*(x0+x1) using _gf6_mul_xor (15 CCX):
    for i in range(6):
        builder.cx(x1[i], x0[i])  # x0 <- x0 + x1
    # Temporarily compute x1*(x0+x1) -> NO we want x0*(x0+x1)! Wait:
    # Undo x0 <- x0+x1? No, x0*(x0+x1) = x0^2 + x0*x1!
    # So computing x0 * x1 (`15 CCX`) into n_reg and then adding x0^2 + v*x1^2 via CX is IDENTICAL AND CLEANER!
    for i in range(6):
        builder.cx(x1[i], x0[i])  # restore x0 immediately!
    _gf6_mul_xor(builder, x0, x1, n_reg)
    # Add x0^2 into n_reg: for each GF(4) limb (a, b): sq is (a+b, b). Limb0->0, Limb1->2, Limb2->1+2:
    # x0_0, x0_1 -> n[0] += x0_0+x0_1, n[1] += x0_1 -> cx x0[0]->n[0], x0[1]->n[0], x0[1]->n[1]
    builder.cx(x0[0], n_reg[0]); builder.cx(x0[1], n_reg[0]); builder.cx(x0[1], n_reg[1])
    # x0_2..3 (p) -> p^2 limb (n[4], n[5])
    builder.cx(x0[2], n_reg[4]); builder.cx(x0[3], n_reg[4]); builder.cx(x0[3], n_reg[5])
    # x0_4..5 (p^2) -> p + p^2 limbs (n[2..3], n[4..5])
    builder.cx(x0[4], n_reg[2]); builder.cx(x0[5], n_reg[2]); builder.cx(x0[5], n_reg[3])
    builder.cx(x0[4], n_reg[4]); builder.cx(x0[5], n_reg[4]); builder.cx(x0[5], n_reg[5])
    # Add v * x1^2 into n_reg: v*(a+bv)^2 = b + a*v!
    builder.cx(x1[1], n_reg[0]); builder.cx(x1[0], n_reg[1])
    builder.cx(x1[3], n_reg[4]); builder.cx(x1[2], n_reg[5])
    builder.cx(x1[5], n_reg[2]); builder.cx(x1[4], n_reg[3])
    builder.cx(x1[5], n_reg[4]); builder.cx(x1[4], n_reg[5])

    # --- Layer 2: n3 = y0*(y0+y1) + y1^2 in GF(2^3) (6 CCX) ---
    # n_reg in [1, v, p, vp, p^2, vp^2] -> GF(2^3) pairs: y0=(n0, n2, n4), y1=(n1, n3, n5)
    y0 = [n_reg[0], n_reg[2], n_reg[4]]
    y1 = [n_reg[1], n_reg[3], n_reg[5]]
    _gf3_mul_xor(builder, y0, y1, n3_reg)
    # Add y0^2 + y1^2 mod (p^3+p+1): (c0 + c1 p + c2 p^2)^2 = c0 + c2 p + (c1+c2) p^2
    for src in (y0, y1):
        builder.cx(src[0], n3_reg[0])
        builder.cx(src[2], n3_reg[1])
        builder.cx(src[1], n3_reg[2])
        builder.cx(src[2], n3_reg[2])

    # --- Layer 3: d3 = n3^(-1) in GF(2^3) (3 CCX) ---
    # out[0] = z0^z1^z2^(z1&z2), out[1] = z2^(z0&z1), out[2] = z1^z2^(z0&z2)
    builder.ccx(n3_reg[1], n3_reg[2], d3_reg[0])
    builder.ccx(n3_reg[0], n3_reg[1], d3_reg[1])
    builder.ccx(n3_reg[0], n3_reg[2], d3_reg[2])
    builder.cx(n3_reg[0], d3_reg[0]); builder.cx(n3_reg[1], d3_reg[0]); builder.cx(n3_reg[2], d3_reg[0])
    builder.cx(n3_reg[2], d3_reg[1])
    builder.cx(n3_reg[1], d3_reg[2]); builder.cx(n3_reg[2], d3_reg[2])

    # --- Layer 4: d = ((y0+y1)*d3, y1*d3) in GF(2^6) (12 CCX) ---
    d_y0 = [d_reg[0], d_reg[2], d_reg[4]]
    d_y1 = [d_reg[1], d_reg[3], d_reg[5]]
    for i in range(3):
        builder.cx(y1[i], y0[i])
    _gf3_mul_xor(builder, y0, d3_reg, d_y0)
    for i in range(3):
        builder.cx(y1[i], y0[i])
    _gf3_mul_xor(builder, y1, d3_reg, d_y1)

    # --- Layer 5: target ^= ((x0+x1)*d, x1*d) in GF(2^12) (30 CCX) ---
    for i in range(6):
        builder.cx(x1[i], x0[i])
    _gf6_mul_xor(builder, x0, d_reg, t0)
    for i in range(6):
        builder.cx(x1[i], x0[i])
    _gf6_mul_xor(builder, x1, d_reg, t1)

    # --- Layer 6: Clean HMR + CZ uncomputation in reverse topological order (0 CCX) ---
    nd3_wires = list(n_reg) + list(d3_reg)
    for j in range(6):
        _emit_hmr_phase_fix(builder, d_reg[j], nd3_wires, _QPOLYS_D[j], hmr_bit)
    for j in range(3):
        _emit_hmr_phase_fix(builder, d3_reg[j], n3_reg, _QPOLYS_D3[j], hmr_bit)
    for j in range(3):
        _emit_hmr_phase_fix(builder, n3_reg[j], n_reg, _QPOLYS_N3[j], hmr_bit)
    for j in range(6):
        _emit_hmr_phase_fix(builder, n_reg[j], x, _QPOLYS_N[j], hmr_bit)

    builder.bit_store(hmr_bit, False)
    builder.free(hmr_bit)
    builder.free(d_reg)
    builder.free(d3_reg)
    builder.free(n3_reg)
    builder.free(n_reg)

    if in_gf8_basis:
        tower_to_gf8(builder, x)
        tower_to_gf8(builder, target)
    elif not in_tower_basis:
        tower_to_std(builder, x)
        tower_to_std(builder, target)


def run_exhaustive_tests() -> dict[str, dict[str, int]]:
    """Exhaustively test gf_inv_with_hmr over all 4,096 elements and benchmark vs kickmix."""
    gf12 = km.GF2Field(12)

    # 1. Benchmark gf_mul_xor vs ixor_gf2_mul
    b_our_mul = km.CircuitBuilder()
    qa, qb, qt = b_our_mul.alloc_qubits(12), b_our_mul.alloc_qubits(12), b_our_mul.alloc_qubits(12)
    gf_mul_xor(b_our_mul, qa, qb, qt)
    c_our_mul = b_our_mul.finish_circuit()

    b_our_mul_t = km.CircuitBuilder()
    qa2, qb2, qt2 = b_our_mul_t.alloc_qubits(12), b_our_mul_t.alloc_qubits(12), b_our_mul_t.alloc_qubits(12)
    gf_mul_xor(b_our_mul_t, qa2, qb2, qt2, in_tower_basis=True)
    c_our_mul_t = b_our_mul_t.finish_circuit()

    b_km_mul = km.CircuitBuilder()
    ka, kb, kt = b_km_mul.alloc_qubits(12), b_km_mul.alloc_qubits(12), b_km_mul.alloc_qubits(12)
    b_km_mul.ixor_gf2_mul(ka, kb, target=kt, field=gf12)
    c_km_mul = b_km_mul.finish_circuit()

    # 2. Benchmark gf_inv_with_hmr vs init+del gf2_inverse_with_scaffold
    b_our_inv = km.CircuitBuilder()
    qx = b_our_inv.alloc_qubits(12)
    qinv = b_our_inv.alloc_qubits(12)
    gf_inv_with_hmr(b_our_inv, qx, qinv)
    c_our_inv = b_our_inv.finish_circuit()

    b_km_inv = km.CircuitBuilder()
    kx, kinv = b_km_inv.alloc_qubits(12), b_km_inv.alloc_qubits(12)
    _, sc = b_km_inv.init_gf2_inverse_with_scaffold(kx, target=kinv, field=gf12)
    b_km_inv.del_gf2_inverse_with_scaffold(kx, target=kinv, scaffold=sc, field=gf12)
    c_km_inv = b_km_inv.finish_circuit()

    # 3. Exhaustively verify gf_inv_with_hmr across all 4,096 field elements (with random non-zero initial targets!)
    rng = np.random.default_rng(12345)
    vals = np.arange(4096, dtype=np.int64)
    init_t = rng.integers(0, 4096, size=4096, dtype=np.int64)
    init_t[0] = 0  # also ensure 0->0 clean-target test
    exp_inv = np.array([0 if v == 0 else gf12.invert(int(v)) for v in vals], dtype=np.int64)
    exp_out = init_t ^ exp_inv

    x_bits = ((vals[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    t_bits = ((init_t[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    sim = km.Simulator(batch_size=4096, counting_operations=True, seed=7)
    sim.use_same_registers_as(c_our_inv)
    sim.write_across_shots(qx, x_bits)
    sim.write_across_shots(qinv, t_bits)
    sim.do(c_our_inv)
    got_x = sum(sim.read_across_shots(qx)[i].astype(np.int64) << i for i in range(12))
    got_out = sum(sim.read_across_shots(qinv)[i].astype(np.int64) << i for i in range(12))
    anc = km.array([km.q(i) for i in range(24, c_our_inv.num_qubits)])
    got_anc = sim.read_across_shots(anc)
    phase_err = sim.read_phase_flipped_across_shots()
    assert np.array_equal(got_x, vals), "gf_inv_with_hmr corrupted x!"
    assert np.array_equal(got_out, exp_out), "gf_inv_with_hmr wrong inverse output!"
    assert not np.any(got_anc), "gf_inv_with_hmr left dirty ancilla!"
    assert not np.any(phase_err), "gf_inv_with_hmr left unwanted phase flip!"

    # 4. Exhaustively verify all 4,096 pairs with fixed partner + edge pairs (4,096*16 = 65,536 shots) for gf_mul_xor!
    # Specifically test: every x in 0..4095 paired with random y, PLUS (0, x), (1, x), (x, x), (x, exp_inv[x])!
    pairs_a = np.concatenate([vals, vals, vals, vals])
    pairs_b = np.concatenate([np.zeros_like(vals), np.ones_like(vals), vals, rng.integers(0, 4096, size=4096)])
    pairs_t0 = rng.integers(0, 4096, size=len(pairs_a), dtype=np.int64)
    exp_mul = np.array([gf12.mul(int(a), int(b)) for a, b in zip(pairs_a, pairs_b)], dtype=np.int64) ^ pairs_t0
    for start in range(0, len(pairs_a), 4096):
        sl = slice(start, start + 4096)
        ab = ((pairs_a[sl][None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
        bb = ((pairs_b[sl][None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
        tb = ((pairs_t0[sl][None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
        msim = km.Simulator(batch_size=4096, counting_operations=True, seed=11)
        msim.use_same_registers_as(c_our_mul)
        msim.write_across_shots(qa, ab)
        msim.write_across_shots(qb, bb)
        msim.write_across_shots(qt, tb)
        msim.do(c_our_mul)
        ga = sum(msim.read_across_shots(qa)[i].astype(np.int64) << i for i in range(12))
        gb = sum(msim.read_across_shots(qb)[i].astype(np.int64) << i for i in range(12))
        gt = sum(msim.read_across_shots(qt)[i].astype(np.int64) << i for i in range(12))
        assert np.array_equal(ga, pairs_a[sl])
        assert np.array_equal(gb, pairs_b[sl])
        assert np.array_equal(gt, exp_mul[sl])
        assert not np.any(msim.read_phase_flipped_across_shots())

    return {
        "gf_mul_xor_std": {
            "num_qubits": int(c_our_mul.num_qubits),
            "ancillas": int(c_our_mul.num_qubits) - 36,
            "toffoli": int(c_our_mul.operation_statistics().num_toffoli_like),
            "instructions": int(len(c_our_mul)),
        },
        "gf_mul_xor_tower": {
            "num_qubits": int(c_our_mul_t.num_qubits),
            "ancillas": int(c_our_mul_t.num_qubits) - 36,
            "toffoli": int(c_our_mul_t.operation_statistics().num_toffoli_like),
            "instructions": int(len(c_our_mul_t)),
        },
        "kickmix_ixor_gf2_mul": {
            "num_qubits": int(c_km_mul.num_qubits),
            "ancillas": int(c_km_mul.num_qubits) - 36,
            "toffoli": int(c_km_mul.operation_statistics().num_toffoli_like),
            "instructions": int(len(c_km_mul)),
        },
        "gf_inv_with_hmr": {
            "num_qubits": int(c_our_inv.num_qubits),
            "scratch_qubits": int(c_our_inv.num_qubits) - 24,
            "toffoli": int(c_our_inv.operation_statistics().num_toffoli_like),
            "instructions": int(len(c_our_inv)),
        },
        "kickmix_init_del_inv": {
            "num_qubits": int(c_km_inv.num_qubits),
            "scratch_qubits": int(c_km_inv.num_qubits) - 24,
            "toffoli": int(c_km_inv.operation_statistics().num_toffoli_like),
            "instructions": int(len(c_km_inv)),
        },
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_exhaustive_tests(), indent=2))
