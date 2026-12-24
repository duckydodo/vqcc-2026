"""Clopper-Pearson (N=102,400, delta=2^-128) multi-salt gate helper for DQI."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "data" / "raw" / "kickmix", REPO_ROOT / "data" / "raw" / "verifiers"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dqi.verify_submission_dqi import clopper_pearson_upper_bound  # type: ignore


def repetition_factor(eps: float) -> float:
    """Official DQI repetition factor R(eps) = ln(2) / -ln(1/2 + 2*sqrt(eps))."""
    if eps >= 1.0 / 16.0:
        return float("inf")
    return math.log(2.0) / (-math.log(0.5 + 2.0 * math.sqrt(eps)))


def evaluate_multi_salt_gate(
    salt_errors: list[int],
    *,
    num_qubits: int,
    mean_toffoli: float,
    shots_per_salt: int = 102_400,
    log2_delta: int = -128,
    max_score: float | None = None,
) -> dict[str, Any]:
    """Evaluate per-salt Clopper-Pearson upper bound eps_+, R(eps_+), and R*Q^2*T."""
    per_salt = []
    for idx, k_err in enumerate(salt_errors):
        eps_plus = clopper_pearson_upper_bound(k_err, shots_per_salt, log2_delta=log2_delta)
        r_fac = repetition_factor(eps_plus)
        score = r_fac * (num_qubits**2) * mean_toffoli
        per_salt.append(
            {
                "salt_idx": idx,
                "errors": int(k_err),
                "eps_hat": k_err / shots_per_salt,
                "eps_plus": float(eps_plus),
                "R_eps_plus": float(r_fac),
                "score": float(score),
                "valid_eps": bool(eps_plus < 1.0 / 16.0),
            }
        )
    mean_score = sum(s["score"] for s in per_salt) / len(per_salt)
    worst_score = max(s["score"] for s in per_salt)
    passed = all(s["valid_eps"] for s in per_salt) and (max_score is None or worst_score <= max_score)
    return {
        "passed": passed,
        "shots_per_salt": shots_per_salt,
        "log2_delta": log2_delta,
        "num_qubits": num_qubits,
        "mean_toffoli": mean_toffoli,
        "mean_score": mean_score,
        "worst_score": worst_score,
        "salts": per_salt,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--errors", required=True, help="Comma-separated error counts per salt.")
    parser.add_argument("--qubits", type=int, default=1796)
    parser.add_argument("--toffoli", type=float, default=876632.0)
    parser.add_argument("--shots", type=int, default=102_400)
    parser.add_argument("--max-score", type=float, default=None)
    args = parser.parse_args()
    errs = [int(x.strip()) for x in args.errors.split(",") if x.strip()]
    res = evaluate_multi_salt_gate(
        errs, num_qubits=args.qubits, mean_toffoli=args.toffoli, shots_per_salt=args.shots, max_score=args.max_score
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
