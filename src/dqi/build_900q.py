"""Milestone 8B: Classical verification of single-buffer 72-word GF(2^12) key-equation solver.

Tests:
  1. Exact live word count of Sugiyama EEA (R_{r-1}, R_r, W_{r-1}, W_r) at every round r.
  2. Exact live word count of (R_r, W_r) alone (71 words = (omega, sigma) at halt).
  3. Exact live word count and bijection test of the single-buffer continued-fraction /
     in-place Schur-Euclidean map S[0..69] <-> state[0..69] across 2,000 random DQI shots.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "data" / "raw" / "kickmix", REPO_ROOT / "data" / "raw" / "verifiers"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as vsd  # noqa: E402

GF12 = km.GF2Field(12)
TABLES = vsd.FieldTables(GF12)
LOG = [int(x) for x in TABLES.log]
ANTILOG = [int(x) for x in TABLES.antilog]
ORDER = int(TABLES.order)  # 4095


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return ANTILOG[(LOG[a] + LOG[b]) % ORDER]


def gf_inv(a: int) -> int:
    if a == 0:
        return 0
    return ANTILOG[(ORDER - LOG[a]) % ORDER]


def poly_deg(p: list[int]) -> int:
    for i in range(len(p) - 1, -1, -1):
        if p[i] != 0:
            return i
    return -1


def poly_mul(a: list[int], b: list[int]) -> list[int]:
    if not a or not b:
        return [0]
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj:
                out[i + j] ^= gf_mul(ai, bj)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_divmod(num: list[int], den: list[int]) -> tuple[list[int], list[int]]:
    r = list(num)
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    d = poly_deg(den)
    if d < 0:
        raise ZeroDivisionError
    inv_lc = gf_inv(den[d])
    rd = poly_deg(r)
    if rd < d:
        return [0], r
    q = [0] * (rd - d + 1)
    while rd >= d and not (rd == 0 and r[0] == 0):
        c = gf_mul(r[rd], inv_lc)
        shift = rd - d
        q[shift] = c
        for j in range(d + 1):
            if den[j]:
                r[shift + j] ^= gf_mul(c, den[j])
        while len(r) > 1 and r[-1] == 0:
            r.pop()
        rd = poly_deg(r)
    return q, r


def run_classical_eea_audit(n_shots: int = 2000, seed: int = 0) -> dict:
    spec = vsd.ProblemSpecDQI.benchmark_instance(num_shots=n_shots)
    wp = vsd.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    rng = np.random.default_rng(seed)
    syn, _, _ = vsd.sample_shots(spec, TABLES, rng, n_shots, wp)

    dr_gt1_shots = 0
    max_pair_words = 0          # max non-trivial coeffs across (R_r, W_r)
    max_four_words = 0          # max non-trivial coeffs across (R_{r-1}, R_r, W_{r-1}, W_r)
    max_four_excl_x70 = 0       # same, excluding r=0 constant x^70
    max_omega_sigma_words = 0   # at halt: (omega, sigma)
    all_reversible = 0

    for shot in range(n_shots):
        s_vec = [int(x) for x in syn[shot, :]]
        r_prev = [0] * 70 + [1]
        r_cur = list(s_vec)
        w_prev = [0]
        w_cur = [1]
        had_dr_gt1 = False
        r_idx = 0
        history_q: list[list[int]] = []

        while poly_deg(r_cur) >= 35:
            q, r_next = poly_divmod(r_prev, r_cur)
            dr = poly_deg(q)
            if dr > 1:
                had_dr_gt1 = True
            history_q.append(q)
            qw = poly_mul(q, w_cur)
            w_next = [0] * max(len(w_prev), len(qw))
            for i, v in enumerate(w_prev):
                w_next[i] ^= v
            for i, v in enumerate(qw):
                w_next[i] ^= v
            while len(w_next) > 1 and w_next[-1] == 0:
                w_next.pop()

            r_prev, r_cur = r_cur, r_next
            w_prev, w_cur = w_cur, w_next
            r_idx += 1

            c_pair = (poly_deg(r_cur) + 1) + (poly_deg(w_cur) + 1)
            c_four = (poly_deg(r_prev) + 1) + (poly_deg(r_cur) + 1) + (poly_deg(w_prev) + 1) + (poly_deg(w_cur) + 1)
            if c_pair > max_pair_words:
                max_pair_words = c_pair
            if c_four > max_four_words:
                max_four_words = c_four
            if r_idx >= 1 and c_four > max_four_excl_x70:
                max_four_excl_x70 = c_four

        if had_dr_gt1:
            dr_gt1_shots += 1
        os_words = (poly_deg(r_cur) + 1) + (poly_deg(w_cur) + 1)
        if os_words > max_omega_sigma_words:
            max_omega_sigma_words = os_words

        # Verify reverse using stored quotients
        rp, rc = list(r_prev), list(r_cur)
        wp_, wc = list(w_prev), list(w_cur)
        for q in reversed(history_q):
            qr = poly_mul(q, rp)
            r_old = [0] * max(len(rc), len(qr))
            for i, v in enumerate(rc):
                r_old[i] ^= v
            for i, v in enumerate(qr):
                r_old[i] ^= v
            qw = poly_mul(q, wp_)
            w_old = [0] * max(len(wc), len(qw))
            for i, v in enumerate(wc):
                w_old[i] ^= v
            for i, v in enumerate(qw):
                w_old[i] ^= v
            rc, rp = rp, r_old
            wc, wp_ = wp_, w_old
        rc_pad = (rc + [0] * 70)[:70]
        if rc_pad == s_vec:
            all_reversible += 1

    # Also test the exact single-buffer 70-word in-place C-fraction bijection
    cf_pass = 0
    cf_zero_pivot = 0
    for shot in range(n_shots):
        s_vec = [int(x) for x in syn[shot, :]]
        a = list(s_vec)
        ok = True
        for k in range(70):
            if a[k] == 0:
                ok = False
                break
            inv_lead = gf_inv(a[k])
            m_len = 69 - k
            if m_len > 0:
                tail = [gf_mul(a[k + 1 + i], inv_lead) for i in range(m_len)]
                b = [0] * m_len
                for i in range(m_len):
                    v = tail[i]
                    for j in range(i):
                        v ^= gf_mul(tail[j], b[i - 1 - j])
                    b[i] = v
                for i in range(m_len):
                    a[k + 1 + i] = b[i]
        if not ok:
            cf_zero_pivot += 1
            continue
        for k in range(69, -1, -1):
            m_len = 69 - k
            if m_len > 0:
                b = [a[k + 1 + i] for i in range(m_len)]
                c = [0] * m_len
                for i in range(m_len):
                    v = b[i]
                    for j in range(i):
                        v ^= gf_mul(b[j], c[i - 1 - j])
                    c[i] = v
                for i in range(m_len):
                    a[k + 1 + i] = gf_mul(c[i], a[k])
        if a == s_vec:
            cf_pass += 1

    return {
        "n_shots": n_shots,
        "eea_reverse_pass": all_reversible,
        "dr_gt1_shots": dr_gt1_shots,
        "dr_gt1_rate": round(dr_gt1_shots / n_shots, 6),
        "max_pair_words_Rr_Wr": max_pair_words,
        "max_omega_sigma_words": max_omega_sigma_words,
        "max_four_words_Rp_Rr_Wp_Wr": max_four_words,
        "max_four_words_excl_x70": max_four_excl_x70,
        "in_place_70w_cfrac_pass": cf_pass,
        "in_place_70w_cfrac_zero_pivot": cf_zero_pivot,
        "in_place_70w_cfrac_zero_pivot_rate": round(cf_zero_pivot / n_shots, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=2000)
    args = parser.parse_args()
    t0 = time.perf_counter()
    res = run_classical_eea_audit(n_shots=args.shots)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
