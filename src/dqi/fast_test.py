"""Fast single-process local DQI test harness (src/dqi/fast_test.py).

Samples N valid random (S, E) instances from the exact DQI weight/field
distribution in ``verify_submission_dqi.py``, simulates the circuit in a single
process (<2 GB RAM), and prints qubit, mean Toffoli, error, and estimated
full-run (102,400-shot) score metrics in seconds.
"""
from __future__ import annotations

import argparse
import json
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

import kickmix as km  # noqa: E402
import numpy as np  # noqa: E402

from dqi import verify_submission_dqi as vsd  # noqa: E402


def run_fast_test(
    circuit_or_path: km.Circuit | str | Path,
    *,
    num_shots: int = 128,
    batch_size: int = 64,
    m: int = vsd.DEFAULT_M,
    n: int = vsd.DEFAULT_N,
    degree: int = vsd.DEFAULT_DEGREE,
    r: int | None = None,
    seed: int = 2026,
    salt: str = "",
) -> dict[str, Any]:
    """Verify a DQI circuit on ``num_shots`` random instances in one process."""
    t0 = time.perf_counter()
    if isinstance(circuit_or_path, km.Circuit):
        circuit = circuit_or_path
        circuit_path = None
    else:
        circuit_path = Path(circuit_or_path)
        circuit = km.Circuit.from_file(str(circuit_path))

    circuit_stats = circuit.operation_statistics()
    if "Z_POW" in circuit_stats:
        raise ValueError("Z_POW gates are not allowed in Benchmark II.")

    spec = vsd.ProblemSpecDQI.benchmark_instance(
        m=m,
        n=n,
        degree=degree,
        r=r,
        num_shots=num_shots,
    )
    syndrome_qubits, mbuc_bits, ancilla_qubits = vsd.validate_registers(circuit, spec)
    syndrome_array = km.array(syndrome_qubits)
    mbuc_array = km.array(mbuc_bits)

    weight_probs = vsd.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vsd.FieldTables(km.GF2Field(spec.degree))

    bs = max(1, min(int(batch_size), int(num_shots)))
    rng = np.random.default_rng(seed)

    value_errors = 0
    phase_errors = 0
    total_toffolis = 0
    done = 0
    batch_idx = 0
    while done < num_shots:
        cur_bs = min(bs, num_shots - done)
        syndromes, mbuc, phases = vsd.sample_shots(spec, tables, rng, cur_bs, weight_probs)

        sim = km.Simulator(
            batch_size=cur_bs,
            debug_print=False,
            counting_operations=True,
            seed=seed + 1000 + batch_idx,
        )
        sim.use_same_registers_as(circuit)
        input_syndromes = vsd.to_bits(syndromes, spec.degree)
        sim.write_across_shots(syndrome_array, input_syndromes)
        sim.write_across_shots(mbuc_array, vsd.to_bits(mbuc, spec.degree))
        sim.do(circuit)

        phase_flipped = sim.read_phase_flipped_across_shots()
        reg_diff = sim.read_across_shots(syndrome_array) ^ input_syndromes
        junk = (
            sim.read_across_shots(ancilla_qubits)
            if len(ancilla_qubits)
            else np.zeros((0, cur_bs), dtype=bool)
        )

        val_err = reg_diff.any(axis=0) | junk.any(axis=0)
        phase_err = (phase_flipped ^ phases) & ~val_err
        stats = sim.operation_statistics()

        value_errors += int(val_err.sum())
        phase_errors += int(phase_err.sum())
        total_toffolis += int(stats.num_toffoli_like)
        done += cur_bs
        batch_idx += 1

    elapsed = time.perf_counter() - t0
    total_errors = value_errors + phase_errors
    eps_hat = total_errors / num_shots
    mean_toffoli = total_toffolis / num_shots
    num_qubits = int(circuit.num_qubits)

    # Project full-benchmark (102,400 shots, log2_delta=-128) R(eps_+) from empirical rate.
    proj_k = min(vsd.DEFAULT_NUM_SHOTS, round(eps_hat * vsd.DEFAULT_NUM_SHOTS))
    proj_eps_plus = vsd.clopper_pearson_upper_bound(
        proj_k, vsd.DEFAULT_NUM_SHOTS, log2_delta=vsd.DEFAULT_LOG2_DELTA
    )
    if proj_eps_plus < 1.0 / 16.0:
        proj_rep = vsd.repetition_overhead(proj_eps_plus)
        est_score: float | None = float(proj_rep * (num_qubits ** 2) * mean_toffoli)
    else:
        proj_rep = float("inf")
        est_score = None

    return {
        "status": "PASS" if total_errors == 0 or (proj_eps_plus < 1.0 / 16.0) else "WARN",
        "circuit": str(circuit_path) if circuit_path is not None else "<in-memory>",
        "shots": num_shots,
        "batch_size": bs,
        "num_qubits": num_qubits,
        "static_toffoli": int(circuit_stats.num_toffoli_like),
        "mean_toffoli": mean_toffoli,
        "value_errors": value_errors,
        "phase_errors": phase_errors,
        "empirical_error_rate": eps_hat,
        "projected_eps_plus_102k": proj_eps_plus,
        "projected_repetition_factor": proj_rep,
        "estimated_score": est_score,
        "elapsed_sec": round(elapsed, 3),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fast single-process DQI local test harness.")
    p.add_argument("circuit", type=Path, nargs="?", default=REPO_ROOT / "data/raw/sample_submission/dqi.kmb")
    p.add_argument("--shots", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--m", type=int, default=vsd.DEFAULT_M)
    p.add_argument("--n", type=int, default=vsd.DEFAULT_N)
    p.add_argument("--degree", type=int, default=vsd.DEFAULT_DEGREE)
    args = p.parse_args(argv)

    res = run_fast_test(
        args.circuit,
        num_shots=args.shots,
        batch_size=args.batch_size,
        m=args.m,
        n=args.n,
        degree=args.degree,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0 if (res["value_errors"] == 0 and res["phase_errors"] == 0) or res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
