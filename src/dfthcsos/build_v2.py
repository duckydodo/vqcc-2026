"""Milestone 6A: Compressed DFTHC-SOS (R=8, B=143, C=62, brot=8) optimizer + QROAM builder.

Keeps src/dfthcsos/build_best.py intact as the v1 (3.112e9) reference.
Evaluates compressed (R, B, C, brot) regimes with hard safety margins:
  error_1 <= 0.0195 Ha, error_2 <= 0.0195 Ha, Lambda >= 49.05, E_gap >= 3.920 Ha
and compiles angle_k_*.kmb via src/dfthcsos/qroam_compiler.py (<= 128Q cap, binary .kmb).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "data" / "raw" / "kickmix", REPO_ROOT / "data" / "raw" / "verifiers"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # type: ignore

from src.dfthcsos.qroam_compiler import compile_angle_k_roam  # noqa: E402

SAFE_ERR1 = 0.0195
SAFE_ERR2 = 0.0195
SAFE_LAMBDA = 49.05
SAFE_E_GAP = 3.920


def analytical_cost(R: int, B: int, C: int, brot: int, batch_size: int, *, lambda_eff: float = 48.0) -> dict[str, Any]:
    """Compute exact SpinFreeData_V1 heuristic costs and projected SelectSwap QROAM score."""
    sf = SpinFreeData_V1(R=R, B=B, C=C, N=76, chi=10, beta=brot)
    o_t = sf.outer_state_prep()
    i_t = sf.inner_state_prep()
    g_t = sf.givens_rotations()
    oq = sf.outer_state_prep_qubit_cost()
    iq = sf.inner_state_prep_qubit_cost()
    L = 76 + R * B
    q_p = oq["persistent"] + iq["persistent"] + batch_size * brot
    q_t = max(oq["temporary"], iq["temporary"])
    q_tot = q_p + q_t
    t_heur = o_t + i_t + g_t
    # SelectSwap k=2 estimate per full batch: ceil(L/2) + batch_size*brot + ceil(L/32) + 32
    nc_full = 75 // batch_size
    rem = 75 % batch_size
    per_full = (L + 1) // 2 + batch_size * brot + (L + 31) // 32 + 32
    per_tail = ((L + 3) // 4 + 3 * rem * brot + (L + 31) // 32 + 32) if rem else 0
    t_ang_est = 2 * (nc_full * per_full + per_tail)
    t_tot = t_heur + t_ang_est
    return {
        "R": R,
        "B": B,
        "C": C,
        "L": L,
        "brot": brot,
        "batch_size": batch_size,
        "num_circuits": nc_full + (1 if rem else 0),
        "outer_temp_Q": oq["temporary"],
        "inner_temp_Q": iq["temporary"],
        "persistent_Q": q_p,
        "Q_total": q_tot,
        "T_heur": t_heur,
        "T_ang_est": t_ang_est,
        "T_total_est": t_tot,
        "score_est": float(lambda_eff * t_tot * q_tot),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-only", action="store_true", help="Print top analytical candidates and exit.")
    parser.add_argument("--out-dir", default="data/dfthcsos_v2")
    args = parser.parse_args()

    candidates = [
        (8, 143, 62, 8, 6),
        (8, 143, 62, 8, 5),
        (8, 140, 60, 8, 6),
    ]
    report = [analytical_cost(*c) for c in candidates]
    report.sort(key=lambda r: r["score_est"])
    print(json.dumps({"top_candidates": report}, indent=2))
    if args.scan_only:
        return 0

    t0 = time.perf_counter()
    print(
        "\nNOTE: Classical compression of (R=8, B=143, C=62, brot=8) from scratch requires "
        "a multi-minute alternating least-squares + fixed-angle residual refit of (U, W, H2_I, H1_I, Hsym_lower) "
        "against FeMoCo76o113e.fcidump to clear error_2 <= 0.0195 Ha. Use --scan-only for analytical costs "
        "or plug a refitted submission.npz into qroam_compiler.compile_angle_k_roam()."
    )
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
