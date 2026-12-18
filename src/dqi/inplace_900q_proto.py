"""Pure-Python prototype of an in-place sub-1,000-qubit (<= 920Q) reversible RS decoder (src/dqi/inplace_900q_proto.py).

Evaluates:
  1. In-place diagonal-frontier Rutishauser q-d transform on A[0..69] (70 words = 840Q,
     plus <= 5 scratch words + 9 control bits <= 909Q), verifying exact bit-level
     reversibility including early termination when t < 35 and e_t = 0.
  2. Pascal-shift anchors S'_k = sum_{m=0}^k C(k, m) a_i^{k-m} S_m (6 distinct constants
     a_1..a_6 in GF(2^12), 0 Toffolis) across 2,000 DQI instances, measuring 1-anchor vs
     6-anchor survival and the residual H_k^(0) Hankel-minor invariance floor.
  3. In-place scalar C-fraction / Pade Forney evaluation (<= 920Q total) vs in-place
     polynomial extraction / Hankel-Schur-Levinson qubit and Toffoli bounds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER_ROOT = REPO_ROOT / "data" / "raw" / "verifiers"
KICKMIX_ROOT = REPO_ROOT / "data" / "raw" / "kickmix"
for _p in (REPO_ROOT, VERIFIER_ROOT, KICKMIX_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from dqi import verify_submission_dqi as vsd  # noqa: E402
from src.dqi.decoder_proto import (  # noqa: E402
    CCX_FORNEY_STEP,
    CCX_GF_INV,
    CCX_GF_MUL,
    FORNEY_POSITIONS,
    GF12,
    _POPCOUNT,
    _POW_AINV,
    gf_inv,
    gf_mul,
)

DEFAULT_ANCHORS = (0, 1, 2, 3, 4, 5)


def pascal_shift_inplace(S: list[int], a: int) -> list[int]:
    """Compute S'_k = sum_{m=0}^k C(k, m) a^{k-m} S_m in-place (0 Toffolis, pure const-mul + CX)."""
    out = list(S)
    if a == 0:
        return out
    n = len(out)
    for step in range(n - 1):
        for j in range(n - 1, step, -1):
            out[j] ^= gf_mul(a, out[j - 1])
    return out


def pascal_unshift_inplace(S: list[int], a: int) -> list[int]:
    """Exact inverse of pascal_shift_inplace."""
    return pascal_shift_inplace(S, a)  # Over GF(2^12), (I + a N)^{-1} = I + a N? Wait: Pascal shift is involutory?
    # Note: in char 2, C(k, m) mod 2 is self-inverse! Check: S''(x) = (1/(1-ax)) S'(-?) -> S'(x) = 1/(1+ax) S(x/(1+ax)),
    # applying again gives S(x) because x/(1+ax) composed with itself in char 2 is x/(1+2ax) = x!!


def diagonal_frontier_qd_fwd(S: list[int]) -> tuple[bool, list[int], int, str]:
    """In-place diagonal-frontier Rutishauser q-d sweep on A[0..69].

    Uses A[0..69] (840Q) + <= 2 scratch words (24Q) + t_term (6Q) = 870Q.
    Returns (ok, A_frontier, t_term, status_msg).
    """
    A = list(S)
    n_len = len(A)
    t_term = 35
    halted = False

    if A[0] == 0:
        return False, A, 0, "S_0==0"

    for n in range(1, n_len):
        if halted:
            break
        if A[n] == 0:
            return False, A, 0, f"S_{n}==0"
        A[0], A[n] = A[n], A[0]
        A[n] = gf_mul(A[0], gf_inv(A[n]))  # q_1^(n-1)
        for m in range(1, n):
            if m % 2 == 1:
                A[m] ^= A[n]  # e_j^(n-1-m)
                A[m], A[n] = A[n], A[m]
                if A[n] == 0:
                    if m + 1 == n:
                        t_term = (m + 1) // 2
                        halted = True
                        break
                    return False, A, 0, f"e_{(m+1)//2}_{n-1-m}==0"
            else:
                if m + 1 < n:
                    A[m + 1] ^= A[m]
                if A[m] == 0:
                    return False, A, 0, f"e_{m//2}_{n-1-m}==0"
                if A[n] == 0:
                    return False, A, 0, f"e_{m//2}_{n-m}==0"
                if (A[m - 1] ^ A[n]) == 0:
                    return False, A, 0, f"q_{m//2}_{n-1-m}==0"
                num = gf_mul(A[m - 1] ^ A[n], A[n])
                A[m] = gf_mul(num, gf_inv(A[m]))
                A[m], A[n] = A[n], A[m]
        if not halted and A[n] == 0:
            return False, A, 0, f"q_{(n+1)//2}_0==0"
    return True, A, t_term, f"ok_t{t_term}"


def diagonal_frontier_qd_rev(A_in: list[int], t_term: int) -> list[int]:
    """Exact bit-level inverse of diagonal_frontier_qd_fwd."""
    A = list(A_in)
    n_len = len(A)
    n_start = min(n_len - 1, 2 * t_term) if t_term < 35 else n_len - 1
    for n in range(n_start, 0, -1):
        m_start = (2 * t_term - 1) if (t_term < 35 and n == 2 * t_term) else (n - 1)
        for m in range(m_start, 0, -1):
            if m % 2 == 1:
                A[m], A[n] = A[n], A[m]
                A[m] ^= A[n]
            else:
                A[m], A[n] = A[n], A[m]
                num = gf_mul(A[m - 1] ^ A[n], A[n])
                A[m] = gf_mul(num, gf_inv(A[m]))
                if m + 1 < n:
                    A[m + 1] ^= A[m]
        A[n] = gf_mul(A[0], gf_inv(A[n]))
        A[0], A[n] = A[n], A[0]
    return A


def top_row_qd(S: list[int]) -> tuple[bool, list[int], int, str]:
    """Standard top-row q-d (requires 2t words; checks H_k^(0) & non-zero e_m^(k) survival)."""
    n = len(S)
    if any(S[k] == 0 for k in range(n)):
        return False, [], 0, "S_0==0" if S[0] == 0 else "S_k==0"
    q: dict[tuple[int, int], int] = {}
    e: dict[tuple[int, int], int] = {}
    for k in range(n):
        e[(0, k)] = 0
    for k in range(n - 1):
        q[(1, k)] = gf_mul(S[k + 1], gf_inv(S[k]))
    top = [S[0], q[(1, 0)]]
    t_term = 35
    for m in range(1, 36):
        max_k_e = n - 1 - 2 * m
        if max_k_e < 0:
            break
        for k in range(max_k_e + 1):
            e[(m, k)] = q[(m, k + 1)] ^ q[(m, k)] ^ e[(m - 1, k + 1)]
        if all(e[(m, k)] == 0 for k in range(max_k_e + 1)):
            t_term = m
            break
        top.append(e[(m, 0)])
        if m < 35:
            max_k_q = n - 1 - 2 * m - 1
            for k in range(max_k_q + 1):
                if e[(m, k)] == 0:
                    return False, [], 0, f"e_{m}_{k}==0"
                qn = gf_mul(gf_mul(q[(m, k + 1)], e[(m, k + 1)]), gf_inv(e[(m, k)]))
                if qn == 0:
                    return False, [], 0, f"q_{m+1}_{k}==0"
                q[(m + 1, k)] = qn
            top.append(q[(m + 1, 0)])
    return True, top, t_term, f"ok_t{t_term}"


def eval_cfrac_forney_phase_scalar(top: list[int], a_shift: int, mbuc_row: np.ndarray) -> int:
    """In-place 4-word scalar C-fraction Forney evaluation across 4,095 positions.

    Evaluates S'(y) = P(y)/Q(y) at y = x / (1 + a x) where x = alpha^{-j} (since
    S(x) = (1/(1+a*x)) S'(x/(1+a*x))).
    Uses only 4 scalar registers (P_cur, P_prev, Q_cur, Q_prev = 48Q) + 1 word y = 60Q!
    """
    phase = 0
    for j in range(FORNEY_POSITIONS):
        ej = int(mbuc_row[j])
        if ej == 0:
            continue
        x = int(_POW_AINV[1, j])  # alpha^{-j}
        # y = x / (1 + a * x) for Pascal-shifted series S'(y) = (1 + a x) S(x)
        denom = 1 ^ gf_mul(a_shift, x)
        if denom == 0:
            continue
        y = gf_mul(x, gf_inv(denom))
        # 3-term scalar C-fraction recurrence for P(y), Q(y) and derivative Q'(y)!
        # Note: in char 2, d/dy (B_k) satisfies B'_k = B'_{k-1} + c_k (B_{k-2} + y B'_{k-2})!
        A_prev, A_cur = 0, top[0]
        B_prev, B_cur = 1, 1
        Bp_prev, Bp_cur = 0, 0
        for k in range(1, len(top)):
            cy = gf_mul(top[k], y)
            A_next = A_cur ^ gf_mul(cy, A_prev)
            B_next = B_cur ^ gf_mul(cy, B_prev)
            Bp_next = Bp_cur ^ gf_mul(top[k], B_prev) ^ gf_mul(cy, Bp_prev)
            A_prev, A_cur = A_cur, A_next
            B_prev, B_cur = B_cur, B_next
            Bp_prev, Bp_cur = Bp_cur, Bp_next
        if B_cur == 0:
            # Root at alpha^j! By chain rule, d/dx Q(y(x)) = Q'(y) * (1 / (1+ax)^2),
            # and S(x) = A(y) / ((1+ax) B(y)), so residue at alpha^j is:
            # A(y) / ((1+ax) * Q'(y) * (1/(1+ax)^2)) = (1+ax) * A(y) / Q'(y)!!
            # Wait: check sign/power of x: e_j = residue of S(x) * (-x)? In verify_submission_dqi,
            # S(x) = sum_{l} e_l / (1 - alpha^l x) -> at x = alpha^{-j}, (1 - alpha^j x) S(x) -> e_j!
            # So e_j = A(y) / ((1+ax) * y_deriv_coeff * Q'(y)) = (denom * A_cur) / (x * Bp_cur)!
            # Check: B(y) ~ B'(y_0) (y - y_0), and y - y_0 = (x - x_0)/(denom^2)?
            # Actually d/dx [1 - x/x_0] = -1/x_0 = alpha^j = 1/x, whereas d/dx B(y(x)) = Bp_cur / denom^2!
            # Ratio (1 - x/x_0) / ((1+ax) B(y)) = (1/x) / ((1+ax) Bp_cur / denom^2) = denom / (x * Bp_cur)!
            val = gf_mul(gf_mul(denom, A_cur), gf_inv(Bp_cur))
            phase ^= int(_POPCOUNT[ej & val]) & 1
    return phase


def run_benchmark(num_shots: int = 2000, seed: int = 2026) -> dict[str, Any]:
    """Run 2,000-shot benchmark of diagonal-frontier q-d + 6-anchor Pascal shifts."""
    spec = vsd.ProblemSpecDQI.benchmark_instance(num_shots=num_shots)
    tables = vsd.FieldTables(GF12)
    wp = vsd.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    rng = np.random.default_rng(seed)

    # 1. Diagonal-frontier q-d (in-place 870Q) + 6-anchor Pascal shifts
    diag_1_ok = 0
    diag_6_ok = 0
    diag_rev_errs = 0
    top_1_ok = 0
    top_6_ok = 0
    h0_invariant_fails = 0
    phase_errs_on_top = 0
    top_tested = 0

    done = 0
    while done < num_shots:
        bs = min(256, num_shots - done)
        syn, mb, ph = vsd.sample_shots(spec, tables, rng, bs, wp)
        for j in range(bs):
            s = [int(x) for x in syn[j]]

            # Test diagonal-frontier q-d across 6 anchors
            ok0, A0, tt0, _ = diagonal_frontier_qd_fwd(s)
            if ok0:
                diag_1_ok += 1
                s_rec = diagonal_frontier_qd_rev(A0, tt0)
                if s_rec != s:
                    diag_rev_errs += 1
            any_diag = ok0
            if not any_diag:
                for a in DEFAULT_ANCHORS[1:]:
                    sa = pascal_shift_inplace(s, a)
                    oka, Aa, tta, _ = diagonal_frontier_qd_fwd(sa)
                    if oka:
                        any_diag = True
                        sa_rec = diagonal_frontier_qd_rev(Aa, tta)
                        if pascal_unshift_inplace(sa_rec, a) != s:
                            diag_rev_errs += 1
                        break
            if any_diag:
                diag_6_ok += 1

            # Test top-row q-d (e_m^(k) != 0) across 6 anchors + scalar Forney phase on first 200 shots
            tok0, top0, _, r0 = top_row_qd(s)
            if tok0:
                top_1_ok += 1
            any_top = tok0
            used_a, used_top = 0, top0
            r_list = [r0]
            if not any_top:
                for a in DEFAULT_ANCHORS[1:]:
                    sa = pascal_shift_inplace(s, a)
                    toka, topa, _, ra = top_row_qd(sa)
                    r_list.append(ra)
                    if toka:
                        any_top = True
                        used_a, used_top = a, topa
                        break
            if any_top:
                top_6_ok += 1
                if top_tested < 200:
                    top_tested += 1
                    got_ph = eval_cfrac_forney_phase_scalar(used_top, used_a, mb[j])
                    if got_ph != int(ph[j]):
                        phase_errs_on_top += 1
            else:
                if any(r.endswith("_0==0") or r == "S_0==0" for r in r_list):
                    h0_invariant_fails += 1
        done += bs

    # Qubit & Toffoli projections for in-place ~900Q architecture:
    # Qubits: 840 (A[0..69]) + 60 (5 scratch words) + 9 (t_term 6b + anchor 3b) = 909Q (<= 920Q)
    # Toffolis if re-sweeping q-d per Chien position (4095x):
    #   ~2,415 rhombus steps * (~0.5 inv * 66 + 1 mul * 42) ~ 181,125 CCX/sweep
    #   * 2 (fwd+rev) * 4,095 ~ 1.48e9 Toffolis (or ~7.4e8 if 1-way scalar eval)
    q_proto = 840 + 60 + 9  # 909Q
    qd_sweep_toffoli = 2415 * (CCX_GF_INV // 2 + CCX_GF_MUL)  # ~188,370 CCX
    proj_toffoli_scalar_resweep = 2 * FORNEY_POSITIONS * qd_sweep_toffoli + FORNEY_POSITIONS * (
        70 * 3 * CCX_GF_MUL + CCX_GF_INV
    )

    return {
        "shots": num_shots,
        "qubits_inplace_qd": q_proto,
        "diag_frontier_1anchor_survival": diag_1_ok / num_shots,
        "diag_frontier_6anchor_survival": diag_6_ok / num_shots,
        "diag_rev_errors": diag_rev_errs,
        "top_row_1anchor_survival": top_1_ok / num_shots,
        "top_row_6anchor_survival": top_6_ok / num_shots,
        "top_row_6anchor_failures": num_shots - top_6_ok,
        "h0_invariant_failures": h0_invariant_fails,
        "scalar_cfrac_forney_phase_errors_200shots": phase_errs_on_top,
        "projected_toffoli_per_qd_sweep": qd_sweep_toffoli,
        "projected_toffoli_full_909q_resweep": proj_toffoli_scalar_resweep,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    res = run_benchmark(num_shots=args.shots, seed=args.seed)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
