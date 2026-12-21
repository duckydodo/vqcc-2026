"""Offline piecewise minimax (Chebyshev) polynomial design for Benchmark I (invsqrt).

Exploits x = 2^(2s) * m with m in [1, 4), s in 0..10, and shift-invariant relative
tolerance tol(x) = 2^-24 * beta / sqrt(x) (beta = 1). Evaluates candidate (d, K, bit_widths)
configurations with truncated Horner arithmetic and verifies the winning table across ALL
3,133,452 domain values x in [1, 3,133,452] in vectorized NumPy (< 1s).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER_ROOT = REPO_ROOT / "data" / "raw" / "verifiers"
KICKMIX_ROOT = REPO_ROOT / "data" / "raw" / "kickmix"
for _p in (REPO_ROOT, VERIFIER_ROOT, KICKMIX_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from invsqrt import verify_submission_invsqrt as vsi  # noqa: E402


@dataclasses.dataclass(frozen=True)
class PolyConfig:
    """Configuration for piecewise polynomial f(m) = 1/sqrt(m) on m in [1, 4)."""
    degree: int          # 2 (quadratic) or 3 (cubic)
    seg_bits: int        # b: K = 3 * 2^b equal segments of width h = 2^-b
    delta_bits: int      # bits of local offset delta = m - m_lo kept for Horner
    coef_bits: tuple[int, ...]  # fractional bit widths for c_0, c_1, ..., c_d
    # Note: coefficients are stored as positive magnitudes with alternating signs:
    #   f(m_lo + d) = c_0 - d * (c_1 - d * (c_2 - d * c_3))
    # where all c_j > 0 for 1/sqrt(m)!

    @property
    def num_segments(self) -> int:
        return 3 * (1 << self.seg_bits)


def chebyshev_segment_coeffs(m_lo: float, m_hi: float, degree: int) -> list[float]:
    """Fit minimax-like Chebyshev polynomial to 1/sqrt(m_lo + delta) for delta in [0, m_hi - m_lo].

    Returns positive magnitude coefficients [c0, c1, ..., c_d] for alternating-sign Horner:
        c0 - d * (c1 - d * (c2 - ...)).
    """
    h = m_hi - m_lo
    # Chebyshev nodes of the first kind on [0, h]
    n_nodes = max(64, degree + 20)
    k = np.arange(n_nodes, dtype=np.float64)
    u = np.cos((2.0 * k + 1.0) * math.pi / (2.0 * n_nodes))  # in [-1, 1]
    delta = 0.5 * h * (u + 1.0)
    y = 1.0 / np.sqrt(m_lo + delta)
    # Fit in Chebyshev basis T_j(u) and convert to monomial in delta via polyfit (well-conditioned on small h)
    # Use high-precision nodes & 1 Remez-style reweighting pass (actually equioscillating fit via numpy.polynomial.chebyshev)
    cheb = np.polynomial.chebyshev.Chebyshev.fit(delta, y, deg=degree, domain=[0.0, h])
    poly = cheb.convert(kind=np.polynomial.Polynomial, domain=[-1.0, 1.0], window=[-1.0, 1.0])
    coeffs = poly.coef  # [a0, a1, a2, ...] in powers of delta
    # Magnitudes with alternating signs: a_j = (-1)^j c_j
    return [float(((-1) ** j) * coeffs[j]) for j in range(degree + 1)]


def build_table(cfg: PolyConfig) -> np.ndarray:
    """Return int64 coefficient table of shape (K, degree+1), rounded to nearest."""
    b = cfg.seg_bits
    h = 2.0 ** (-b)
    K = cfg.num_segments
    # Segment index idx in 0..K-1 maps to m_lo = 1.0 + idx * h (covers [1, 4))
    table = np.zeros((K, cfg.degree + 1), dtype=np.int64)
    for idx in range(K):
        m_lo = 1.0 + idx * h
        m_hi = m_lo + h
        c_float = chebyshev_segment_coeffs(m_lo, m_hi, cfg.degree)
        for j in range(cfg.degree + 1):
            val = round(c_float[j] * (2.0 ** cfg.coef_bits[j]))
            if val < 0:
                raise ValueError(f"Negative coeff magnitude at seg={idx}, j={j}: {c_float[j]}")
            table[idx, j] = val
    return table


def eval_table_fixed_point(
    cfg: PolyConfig,
    table: np.ndarray,
    xs: np.ndarray,
    *,
    n_p: int = 10,
) -> np.ndarray:
    """Vectorized fixed-point truncated Horner evaluation matching quantum circuit semantics.

    Returns integer `y` such that `y / 2^(coef_bits[0] + n_p - s) ~ 1/sqrt(x)` (equivalently
    `y_shifted = y << s` with `F = coef_bits[0] + n_p` fractional bits).
    """
    width = 2 * n_p + 2  # 22
    b = cfg.seg_bits
    d = cfg.degree
    wc = cfg.coef_bits
    xs64 = np.asarray(xs, dtype=np.int64)

    # 1. Normalize: s leading zero pairs, x_norm = x << (2*s) in [2^20, 2^22)
    s = (width - (np.floor(np.log2(xs64)).astype(np.int64) + 1)) // 2
    x_norm = xs64 << (2 * s)

    # 2. Segment index in [0, 3*2^b - 1]: top (2+b) bits minus 2^b
    shift_seg = (width - 2) - b  # 20 - b
    seg = (x_norm >> shift_seg) - (1 << b)

    # 3. Local offset delta bits (weight 2^-(b + m) for m = 1..delta_bits)
    rem_mask = (1 << shift_seg) - 1
    rem = x_norm & rem_mask
    if shift_seg > cfg.delta_bits:
        delta_int = rem >> (shift_seg - cfg.delta_bits)
    else:
        delta_int = rem << (cfg.delta_bits - shift_seg)

    # 4. Truncated Horner: r_{j} = c_j - floor(r_{j+1} * delta / 2^(wc[j+1] - wc[j] + b + delta_bits))
    r = table[seg, d].copy()
    for j in range(d - 1, -1, -1):
        # Product r * delta has fractional bits wc[j+1] + b + delta_bits
        # Shift down to wc[j] fractional bits (floor truncation, matching quantum bit-drop!)
        sh = (wc[j + 1] + b + cfg.delta_bits) - wc[j]
        if sh >= 0:
            prod = (r * delta_int) >> sh
        else:
            prod = (r * delta_int) << (-sh)
        r = table[seg, j] - prod
    return r << s


def verify_full_domain(cfg: PolyConfig, table: np.ndarray, *, n_p: int = 10) -> dict[str, Any]:
    """Verify exact relative error over ALL 3,133,452 inputs x in [1, max_x]."""
    t0 = time.perf_counter()
    max_x = 3 * (2**n_p - 2) ** 2
    xs = np.arange(1, max_x + 1, dtype=np.uint64)
    F = cfg.coef_bits[0] + n_p

    y_shifted = eval_table_fixed_point(cfg, table, xs, n_p=n_p)
    # Relative error: |y/2^F - 1/sqrt(x)| / (1/sqrt(x)) = |y/2^F * sqrt(x) - 1|
    # Compare against exact tolerance 2^-24
    tol_rel = 2.0 ** (-24)
    approx = y_shifted.astype(np.float64) * (2.0 ** (-F))
    rel_err = np.abs(approx * np.sqrt(xs.astype(np.float64)) - 1.0)
    ratio = rel_err / tol_rel
    worst_idx = int(np.argmax(ratio))
    worst_ratio = float(ratio[worst_idx])
    worst_x = int(xs[worst_idx])
    elapsed = time.perf_counter() - t0

    # Estimate optimal rotation_eps and T_rot penalty if remaining margin is (1 - worst_ratio)
    margin = max(1e-12, 1.0 - worst_ratio)
    n_rot = F - 1  # rough bound (all fractional bits except Clifford 1/2, 1/4)
    eps_est = math.pi * (2.0 ** (-24)) * (1.0 / math.sqrt(max_x)) * margin / max(1, n_rot)
    t_rot_total = n_rot * vsi.rotation_t_count(eps_est) if worst_ratio < 1.0 else float("inf")

    return {
        "degree": cfg.degree,
        "seg_bits": cfg.seg_bits,
        "num_segments": cfg.num_segments,
        "delta_bits": cfg.delta_bits,
        "coef_bits": list(cfg.coef_bits),
        "output_bits_F": F,
        "table_max_bits": [int(table[:, j].max()).bit_length() for j in range(cfg.degree + 1)],
        "worst_error_over_tolerance": worst_ratio,
        "worst_x": worst_x,
        "margin": margin,
        "est_n_rot": n_rot,
        "est_rot_toffoli_eq": round(t_rot_total / 4.0, 2) if math.isfinite(t_rot_total) else None,
        "elapsed_sec": round(elapsed, 3),
    }


def eval_row_truncated(
    cfg: PolyConfig,
    table: np.ndarray,
    *,
    bias_c0: int = 0,
    bias_c1: int = 0,
    n_p: int = 10,
) -> dict[str, Any]:
    """Exact row-by-row floor-truncation quantum model over ALL 3,133,452 domain inputs."""
    width = 2 * n_p + 2
    b = cfg.seg_bits
    d = cfg.degree
    wc = cfg.coef_bits
    del_b = cfg.delta_bits
    F = wc[0] + n_p
    max_x = 3 * (2**n_p - 2) ** 2
    xs = np.arange(1, max_x + 1, dtype=np.uint64)
    xs64 = xs.astype(np.int64)
    s = (width - (np.floor(np.log2(xs64)).astype(np.int64) + 1)) // 2
    x_norm = xs64 << (2 * s)
    shift_seg = (width - 2) - b
    seg = (x_norm >> shift_seg) - (1 << b)
    rem = x_norm & ((1 << shift_seg) - 1)
    delta = rem >> (shift_seg - del_b) if shift_seg > del_b else rem << (del_b - shift_seg)

    r = table[seg, d].copy()
    for j in range(d - 1, -1, -1):
        sh = (wc[j + 1] + b + del_b) - wc[j]
        acc = table[seg, j].copy()
        if j == 0 and bias_c0:
            acc = np.clip(acc + bias_c0, 0, (1 << wc[0]) - 1)
        if j == 1 and bias_c1:
            acc = np.maximum(0, acc + bias_c1)
        for m in range(1, del_b + 1):
            dbit = (delta >> (del_b - m)) & 1
            rsh = sh - (del_b - m)
            term = (r >> rsh) if rsh >= 0 else (r << (-rsh))
            acc -= dbit * term
        r = acc

    sq = np.sqrt(xs.astype(np.float64))
    signed = ((r << s).astype(np.float64) * (2.0 ** (-F)) * sq - 1.0) / (2.0 ** (-24))
    abs_err = np.abs(signed)
    wi = int(np.argmax(abs_err))
    return {
        "signed_min": float(signed.min()),
        "signed_max": float(signed.max()),
        "worst_error_over_tolerance": float(abs_err[wi]),
        "worst_x": int(xs[wi]),
    }


def optimize_bias(cfg: PolyConfig, table: np.ndarray, *, n_p: int = 10) -> dict[str, Any]:
    """Find optimal constant integer bias_c0 compensating mean row-truncation error."""
    raw = eval_row_truncated(cfg, table, bias_c0=0, n_p=n_p)
    b0_est = -round(0.5 * (raw["signed_min"] + raw["signed_max"]) * (2.0 ** (-24)) * (2.0 ** cfg.coef_bits[0]))
    best = {"bias_c0": 0, **raw}
    for b0 in range(b0_est - 2, b0_est + 3):
        cand = eval_row_truncated(cfg, table, bias_c0=b0, n_p=n_p)
        if cand["worst_error_over_tolerance"] < best["worst_error_over_tolerance"]:
            best = {"bias_c0": b0, **cand}
    return {"raw": raw, "best": best}


def search_configs(*, target_max_ratio: float = 0.85) -> list[dict[str, Any]]:
    """Sweep (d, K, bit_widths) over the full 3,133,452 domain and return sorted passing designs."""
    candidates = [
        # Quadratic (d = 2)
        PolyConfig(degree=2, seg_bits=6, delta_bits=14, coef_bits=(28, 22, 16)),
        PolyConfig(degree=2, seg_bits=7, delta_bits=11, coef_bits=(27, 20, 14)),
        PolyConfig(degree=2, seg_bits=7, delta_bits=12, coef_bits=(27, 21, 14)),
        PolyConfig(degree=2, seg_bits=7, delta_bits=12, coef_bits=(28, 21, 15)),
        PolyConfig(degree=2, seg_bits=7, delta_bits=13, coef_bits=(28, 22, 15)),
        # Cubic (d = 3)
        PolyConfig(degree=3, seg_bits=4, delta_bits=15, coef_bits=(28, 23, 18, 13)),
        PolyConfig(degree=3, seg_bits=5, delta_bits=12, coef_bits=(27, 21, 15, 10)),
        PolyConfig(degree=3, seg_bits=5, delta_bits=13, coef_bits=(27, 22, 16, 11)),
        PolyConfig(degree=3, seg_bits=5, delta_bits=14, coef_bits=(28, 22, 17, 12)),
        PolyConfig(degree=3, seg_bits=5, delta_bits=15, coef_bits=(28, 23, 17, 12)),
        PolyConfig(degree=3, seg_bits=6, delta_bits=11, coef_bits=(27, 21, 15, 10)),
        PolyConfig(degree=3, seg_bits=6, delta_bits=12, coef_bits=(28, 21, 16, 10)),
    ]

    results = []
    for cfg in candidates:
        tbl = build_table(cfg)
        res = verify_full_domain(cfg, tbl)
        # Rough quantum cost estimate (Q ~ 40-50, T ~ QROM + Horner)
        # Note: in Horner, each step multiplies r_j (wc[j+1] - b*j bits) by delta_bits
        # Actual effective bit-widths of stored coefficients:
        eff_bits = res["table_max_bits"]
        res["total_table_bits"] = sum(eff_bits)
        res["pass_margin"] = res["worst_error_over_tolerance"] <= target_max_ratio
        results.append(res)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-ratio", type=float, default=0.85)
    args = parser.parse_args()
    results = search_configs(target_max_ratio=args.max_ratio)
    print(f"{'d':>2} {'b':>2} {'K':>4} {'delta':>5} {'coef_bits':>18} {'tbl_w':>16} {'err/tol':>8} {'worst_x':>8} {'rot_Teq':>8} {'pass':>5}")
    for r in results:
        print(
            f"{r['degree']:>2} {r['seg_bits']:>2} {r['num_segments']:>4} {r['delta_bits']:>5} "
            f"{str(r['coef_bits']):>18} {str(r['table_max_bits']):>16} "
            f"{r['worst_error_over_tolerance']:>8.4f} {r['worst_x']:>8} "
            f"{str(r['est_rot_toffoli_eq']):>8} {str(r['pass_margin']):>5}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
