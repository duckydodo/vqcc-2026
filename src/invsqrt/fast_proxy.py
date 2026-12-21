"""Fast ~10,240-point deterministic adversarial proxy verifier for Benchmark I (invsqrt).

Runs single-process kickmix simulation in < 3s over:
  - All small inputs x in [1, 2048]
  - Power-of-2 and dyadic interval boundaries 2^k +/- delta and 3*2^(k-1) +/- delta (k = 11..21)
  - Max-x boundary (3,133,452 - delta)
  - Known baseline worst_x = 2,588,411
  - Stratified random points across all bit-lengths up to 10,240 total unique points.
"""
from __future__ import annotations

import argparse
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

import kickmix as km  # noqa: E402
import numpy as np  # noqa: E402

from invsqrt import verify_submission_invsqrt as vsi  # noqa: E402

BASELINE_WORST_X = 2_588_411


def build_adversarial_xs(
    max_x: int = 3_133_452,
    *,
    target_count: int = 10_240,
    batch_size: int = 256,
    seed: int = 2026,
) -> np.ndarray:
    """Return deterministic sorted unique uint64 inputs covering adversarial regions."""
    pts: set[int] = set()

    # 1. All small x in [1, 2048]
    pts.update(range(1, min(2048, max_x) + 1))

    # 2. Power-of-2 and dyadic interval boundaries for k = 11..21
    for k in range(11, 22):
        base = 1 << k
        for d in range(-32, 33):
            v = base + d
            if 1 <= v <= max_x:
                pts.add(v)
        mid = 3 << (k - 1)  # 1.5 * 2^k (interval boundary in NR reference)
        for d in range(-16, 17):
            v = mid + d
            if 1 <= v <= max_x:
                pts.add(v)

    # 3. Max-x boundary
    for d in range(0, 129):
        v = max_x - d
        if 1 <= v <= max_x:
            pts.add(v)

    # 4. Known baseline worst_x
    if 1 <= BASELINE_WORST_X <= max_x:
        pts.add(BASELINE_WORST_X)

    # 5. Stratified random points across bit-lengths 12..22
    total_target = max(len(pts), ((target_count + batch_size - 1) // batch_size) * batch_size)
    rng = np.random.default_rng(seed)
    bit_ranges = []
    for k in range(11, 22):
        lo = 1 << k
        hi = min((1 << (k + 1)) - 1, max_x)
        if lo <= hi:
            bit_ranges.append((lo, hi))

    remaining = total_target - len(pts)
    per_bin = max(1, remaining // len(bit_ranges)) if bit_ranges else 0
    for lo, hi in bit_ranges:
        span = hi - lo + 1
        want = min(per_bin, span)
        if want > 0:
            draws = rng.integers(lo, hi + 1, size=want * 2, dtype=np.int64)
            for v in draws.tolist():
                if len(pts) >= total_target:
                    break
                pts.add(v)

    # Fill any shortfall deterministically from [2049, max_x]
    while len(pts) < total_target:
        v = int(rng.integers(1, max_x + 1))
        pts.add(v)

    # Trim if boundary set exceeded target_count while preserving batch alignment
    xs_list = sorted(pts)
    if len(xs_list) > total_target:
        xs_list = xs_list[:total_target]
    return np.array(xs_list, dtype=np.uint64)


def run_fast_proxy(
    circuit_or_path: km.Circuit | str | Path,
    *,
    n_p: int = vsi.N_P,
    batch_size: int = 256,
    target_count: int = 10_240,
    seed: int = 2026,
    salt: str = "",
) -> dict[str, Any]:
    """Verify an invsqrt circuit on ~10,240 deterministic adversarial inputs in < 3s."""
    t0 = time.perf_counter()
    if isinstance(circuit_or_path, km.Circuit):
        circuit = circuit_or_path
        circuit_path = None
    else:
        circuit_path = Path(circuit_or_path)
        circuit = km.Circuit.from_file(str(circuit_path))

    spec = vsi.ProblemSpecInvSqrt.for_n_p(n_p, shots_per_x=1)
    x_reg, scratch = vsi.validate_registers(circuit, spec)
    xs_all = build_adversarial_xs(spec.max_x, target_count=target_count, batch_size=batch_size, seed=seed)
    target_all, tol_all = vsi.reference_values(spec, xs_all)

    sim = km.Simulator(
        batch_size=batch_size,
        debug_print=False,
        counting_operations=True,
        seed=seed,
    )

    min_margin = 1 << 64
    worst = (-1.0, 0)
    num_shots = len(xs_all)

    for start in range(0, num_shots, batch_size):
        xs = xs_all[start : start + batch_size]
        target = target_all[start : start + batch_size]
        allowed = tol_all[start : start + batch_size]

        sim.clear_for_shot()
        sim.write_across_shots(x_reg, vsi.to_bits(xs, spec.width))
        sim.do(circuit)

        if not np.array_equal(vsi.from_bits(sim.read_across_shots(x_reg)), xs):
            raise AssertionError("x was not restored.")
        if len(scratch):
            dirty = sim.read_across_shots(scratch).any(axis=1)
            if dirty.any():
                raise AssertionError(
                    f"Scratch qubit {scratch[int(np.argmax(dirty))]} did not return to |0>."
                )

        theta = np.array(
            [vsi.half_turns_to_units(sim.read_shot_phase(i)) for i in range(batch_size)],
            dtype=np.uint64,
        )
        error = (theta - target).view(np.int64)
        used = np.abs(error).view(np.uint64)
        bad = np.flatnonzero(used > allowed)
        if len(bad):
            i = bad[0]
            raise AssertionError(
                f"x={int(xs[i])}: phase error {error[i] / 2**64:.3e} turns "
                f"exceeds tolerance {allowed[i] / 2**64:.3e}."
            )

        ratio = np.divide(used, allowed, out=np.zeros(batch_size), where=allowed > 0)
        min_margin = min(min_margin, int((allowed - used).min()))
        worst = max(worst, (float(ratio.max()), -int(xs[ratio == ratio.max()].min())))

    stats = sim.operation_statistics()
    toffoli_count = float(stats.num_toffoli_like) / num_shots
    t_base = float(stats.num_t_like) / num_shots
    n_rot = float(stats.num_z_pow(min_clifford_hierarchy_level=4)) / num_shots
    eps = math.pi * min_margin / 2**64 / n_rot if n_rot else None
    if n_rot and not (eps and eps > 0):
        raise AssertionError("No tolerance left for rotation synthesis error.")
    t_count = t_base + (n_rot * vsi.rotation_t_count(eps) if n_rot else 0.0)
    toffoli_eq = toffoli_count + t_count / vsi.T_PER_TOFFOLI
    elapsed = time.perf_counter() - t0

    return {
        "status": "PASS",
        "circuit": str(circuit_path) if circuit_path is not None else "<in-memory>",
        "score": float(circuit.num_qubits * toffoli_eq),
        "toffoli_equivalent": toffoli_eq,
        "toffoli_count": toffoli_count,
        "max_toffoli_count": int(circuit.operation_statistics().num_toffoli_like),
        "t_count": t_base,
        "rotation_count": n_rot,
        "rotation_eps": eps,
        "num_qubits": int(circuit.num_qubits),
        "reaction_depth": int(circuit.reaction_depth()),
        "num_ops": len(circuit),
        "verified_shots": num_shots,
        "worst_error_over_tolerance": float(worst[0]),
        "worst_x": int(-worst[1]),
        "elapsed_sec": round(elapsed, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit_file", help="Path to .kmb or .kmx circuit file.")
    parser.add_argument("--n-p", type=int, default=vsi.N_P)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--target-count", type=int, default=10_240)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    res = run_fast_proxy(
        args.circuit_file,
        n_p=args.n_p,
        batch_size=args.batch_size,
        target_count=args.target_count,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
