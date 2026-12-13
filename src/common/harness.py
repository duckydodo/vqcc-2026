"""Unified local verification harness for VQCC 2026."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
VERIFIERS_DIR = ROOT / "data" / "raw" / "verifiers"
KICKMIX_DIR = ROOT / "data" / "raw" / "kickmix"
LEDGER_PATH = ROOT / "experiments" / "ledger.jsonl"


def run_dfthcsos(submission_dir: Path) -> dict[str, Any]:
    """Run the official dfthcsos verifier on a submission directory."""
    env = {
        "PYTHONPATH": f"{VERIFIERS_DIR}:{KICKMIX_DIR}",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    proc = subprocess.run(
        [sys.executable, str(VERIFIERS_DIR / "dfthcsos" / "verify.py"), str(submission_dir.resolve())],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(VERIFIERS_DIR),
    )
    if proc.returncode != 0:
        return {"status": "FAIL", "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
    return json.loads(proc.stdout)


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


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "sample_submission" / "dfthcsos"
    res = run_dfthcsos(target)
    entry = log_experiment("dfthcsos", target.name, res)
    print(json.dumps(entry, indent=2))
    sys.exit(0 if res.get("status") == "PASS" else 1)
