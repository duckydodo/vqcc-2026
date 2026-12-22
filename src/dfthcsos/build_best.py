"""Deterministic CLI builder for our best verified dfthcsos submission (3.112e9).

Regenerates the (R=65, B=60, C=60, brot=11, batch_size=9) factorization and
compiles angle_k_0..8.kmb from VQCC_DATA_ROOT / --data-dir in a single command.
Works both locally (data/raw) and on Kaggle CPU (/kaggle/input/...) without
requiring a data/raw symlink inside the repo.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_data_root(data_dir: str | None) -> Path:
    if data_dir:
        return Path(data_dir).resolve()
    env = os.environ.get("VQCC_DATA_ROOT")
    if env:
        return Path(env).resolve()
    local = REPO_ROOT / "data" / "raw"
    if local.exists():
        return local.resolve()
    raise FileNotFoundError("Could not resolve VQCC_DATA_ROOT; pass --data-dir.")


def _install_data_raw_shim(data_root: Path) -> None:
    """Expose data_root as `data.raw` package when running outside local data/raw."""
    for p in (REPO_ROOT, data_root / "kickmix", data_root / "verifiers"):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if (REPO_ROOT / "data" / "raw" / "verifiers").resolve() == (data_root / "verifiers").resolve():
        return
    # Lightweight namespace package shim for `data.raw.verifiers.*`
    data_mod = sys.modules.setdefault("data", types.ModuleType("data"))
    if not hasattr(data_mod, "__path__"):
        data_mod.__path__ = [str(data_root.parent)]  # type: ignore[attr-defined]
    raw_mod = sys.modules.setdefault("data.raw", types.ModuleType("data.raw"))
    raw_mod.__path__ = [str(data_root)]  # type: ignore[attr-defined]
    data_mod.raw = raw_mod  # type: ignore[attr-defined]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, help="Output directory for submission.npz + angle_k_*.kmb")
    parser.add_argument("--data-dir", default=None, help="Override VQCC_DATA_ROOT (defaults to env or data/raw).")
    parser.add_argument("--R", type=int, default=65)
    parser.add_argument("--B", type=int, default=60)
    parser.add_argument("--C", type=int, default=60)
    parser.add_argument("--brot", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=9)
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_root = _resolve_data_root(args.data_dir)
    _install_data_raw_shim(data_root)

    import numpy as np  # noqa: E402

    from src.dfthcsos.factorizer import (  # noqa: E402
        OptimizationConfig,
        build_and_compile_candidate,
        optimize_factorization,
    )
    from src.dfthcsos.surrogate import DFTHCSurrogate  # noqa: E402

    base_npz = data_root / "sample_submission" / "dfthcsos" / "submission.npz"
    if not base_npz.is_file():
        raise FileNotFoundError(f"Missing baseline submission.npz at {base_npz}")

    sur = DFTHCSurrogate.load(data_root=data_root) if "data_root" in DFTHCSurrogate.load.__code__.co_varnames else DFTHCSurrogate.load()
    with np.load(base_npz, allow_pickle=False) as d:
        base_params = {k: np.array(d[k]) for k in d.files}

    cfg = OptimizationConfig(
        rank_r=args.R,
        bases_b=args.B,
        ensemble_c=args.C,
        brot=args.brot,
        batch_size=args.batch_size,
        ste_outer_iters=4,
        u_lbfgs_iters=60,
        w_lbfgs_iters=100,
        discrete_polish_rounds=4,
    )
    res = optimize_factorization(sur, base_params, cfg)
    if not res.get("valid", False):
        raise RuntimeError(f"dfthcsos candidate failed validity check: {res['metrics']}")
    out_dir = Path(args.out_dir).resolve()
    build_and_compile_candidate(out_dir, res, args.brot, args.batch_size)

    summary = {
        "out_dir": str(out_dir),
        "data_root": str(data_root),
        "params": {"R": args.R, "B": args.B, "C": args.C, "brot": args.brot, "batch_size": args.batch_size},
        "safe_valid": bool(res.get("safe_valid", False)),
        "valid": bool(res.get("valid", False)),
        "score": float(res["score"]),
        "metrics": res["metrics"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
