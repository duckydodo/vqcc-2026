"""Unified local & Kaggle verification harness for VQCC 2026."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "data" / "raw"
LEDGER_PATH = ROOT / "experiments" / "ledger.jsonl"


def _resolve_paths(data_dir: Path | None = None) -> tuple[Path, Path]:
    base = data_dir if data_dir is not None else Path(os.environ.get("VQCC_DATA_DIR", DEFAULT_DATA_DIR))
    return base / "verifiers", base / "kickmix"


def compute_artifact_sha256(target: Path) -> str:
    """Compute a deterministic SHA-256 over a file or directory of files."""
    digest = hashlib.sha256()
    target = Path(target)
    if target.is_file():
        with target.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                digest.update(chunk)
        return digest.hexdigest()
    if target.is_dir():
        for p in sorted(p for p in target.rglob("*") if p.is_file()):
            rel = p.relative_to(target).as_posix().encode("utf-8")
            digest.update(rel)
            digest.update(b"\x00")
            with p.open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    digest.update(chunk)
        return digest.hexdigest()
    raise FileNotFoundError(f"Target not found: {target}")


def _run_verifier(
    script: Path,
    args: list[str],
    verifiers_dir: Path,
    kickmix_dir: Path,
) -> dict[str, Any]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(verifiers_dir), str(kickmix_dir)]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    proc = subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(verifiers_dir),
    )
    if proc.returncode != 0:
        try:
            payload = json.loads(proc.stdout)
            payload.setdefault("status", "FAIL")
            payload["returncode"] = proc.returncode
            if proc.stderr:
                payload["stderr"] = proc.stderr
            return payload
        except json.JSONDecodeError:
            return {
                "status": "FAIL",
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
    return json.loads(proc.stdout)


def run_dfthcsos(
    submission_dir: Path,
    *,
    salt: str = "",
    data_dir: Path | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run the official dfthcsos verifier on a submission directory."""
    verifiers_dir, kickmix_dir = _resolve_paths(data_dir)
    args = [str(Path(submission_dir).resolve())]
    if salt:
        args.extend(["--salt", salt])
    if extra_args:
        args.extend(extra_args)
    return _run_verifier(verifiers_dir / "dfthcsos" / "verify.py", args, verifiers_dir, kickmix_dir)


def run_dqi(
    circuit_path: Path,
    *,
    salt: str = "",
    data_dir: Path | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run the official dqi verifier on a circuit file."""
    verifiers_dir, kickmix_dir = _resolve_paths(data_dir)
    args = [str(Path(circuit_path).resolve())]
    if salt:
        args.extend(["--salt", salt])
    if extra_args:
        args.extend(extra_args)
    return _run_verifier(verifiers_dir / "dqi" / "verify_submission_dqi.py", args, verifiers_dir, kickmix_dir)


def run_invsqrt(
    circuit_path: Path,
    *,
    salt: str = "",
    data_dir: Path | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run the official invsqrt verifier on a circuit file."""
    verifiers_dir, kickmix_dir = _resolve_paths(data_dir)
    args = [str(Path(circuit_path).resolve())]
    if salt:
        args.extend(["--salt", salt])
    if extra_args:
        args.extend(extra_args)
    return _run_verifier(verifiers_dir / "invsqrt" / "verify_submission_invsqrt.py", args, verifiers_dir, kickmix_dir)


def log_experiment(problem: str, name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Append a structured experiment record to experiments/ledger.jsonl."""
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "problem": problem,
        "name": name,
        **result,
    }
    with LEDGER_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def verify_task(
    task: str,
    target: Path,
    *,
    salts: int = 1,
    name: str | None = None,
    data_dir: Path | None = None,
    extra_args: list[str] | None = None,
    log: bool = True,
) -> dict[str, Any]:
    """Run an official verifier over `salts` deterministic salts and log to ledger."""
    if salts < 1:
        raise ValueError(f"salts must be >= 1, got {salts}")
    target = Path(target).resolve()
    artifact_sha = compute_artifact_sha256(target)
    runner = {"dfthcsos": run_dfthcsos, "dqi": run_dqi, "invsqrt": run_invsqrt}[task]

    salt_list = [""] if salts == 1 else [str(i) for i in range(salts)]
    runs: list[dict[str, Any]] = []
    for s in salt_list:
        res = runner(target, salt=s, data_dir=data_dir, extra_args=extra_args)
        res["salt"] = s
        runs.append(res)

    all_pass = all(r.get("status") == "PASS" for r in runs)
    if salts == 1:
        summary: dict[str, Any] = {
            **runs[0],
            "salts_tested": 1,
            "artifact_sha256": artifact_sha,
        }
    else:
        scores = [float(r["score"]) for r in runs if "score" in r]
        summary = {
            "status": "PASS" if all_pass else "FAIL",
            "salts_tested": salts,
            "salts_passed": sum(1 for r in runs if r.get("status") == "PASS"),
            "worst_score": max(scores) if scores else None,
            "mean_score": (sum(scores) / len(scores)) if scores else None,
            "artifact_sha256": artifact_sha,
            "runs": runs,
        }

    if log:
        entry = log_experiment(task, name or target.name, summary)
        return entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="VQCC 2026 official verifier harness.")
    parser.add_argument(
        "--task",
        choices=("dfthcsos", "dqi", "invsqrt"),
        required=True,
        help="Competition task to verify.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Path to submission dir (dfthcsos) or .kmb/.kmx file (dqi/invsqrt). Defaults to official sample.",
    )
    parser.add_argument(
        "--salts",
        type=int,
        default=1,
        help="Number of deterministic salts to evaluate (default: 1; use 20 on Kaggle CPU for dqi).",
    )
    parser.add_argument("--name", type=str, default=None, help="Label recorded in experiments/ledger.jsonl.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data/raw directory (e.g. Kaggle input).")
    parser.add_argument("--no-log", action="store_true", help="Do not append to experiments/ledger.jsonl.")
    args, unknown = parser.parse_known_args()

    base = args.data_dir if args.data_dir is not None else Path(os.environ.get("VQCC_DATA_DIR", DEFAULT_DATA_DIR))
    sample_root = base / "sample_submission"
    default_targets = {
        "dfthcsos": sample_root / "dfthcsos",
        "dqi": sample_root / "dqi.kmb",
        "invsqrt": sample_root / "invsqrt.kmb",
    }
    target = args.target if args.target is not None else default_targets[args.task]
    entry = verify_task(
        args.task,
        target,
        salts=args.salts,
        name=args.name,
        data_dir=base,
        extra_args=unknown or None,
        log=not args.no_log,
    )
    print(json.dumps(entry, indent=2))
    sys.exit(0 if entry.get("status") == "PASS" else 1)


if __name__ == "__main__":
    main()
