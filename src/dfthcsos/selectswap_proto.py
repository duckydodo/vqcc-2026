"""Non-destructive Phase-1 prototype: k=2 SelectSwap + k2=32 HMR del_lookup for dfthcsos.

Enforces hard <= 128Q cap per angle_k circuit and residual refit guardrails:
  error_1 <= 0.020 Ha, error_2 <= 0.020 Ha, Lambda > 49.0, E_gap > 3.914898 Ha.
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

import kickmix as km  # noqa: E402

QUBIT_CAP = 128
ERR1_LIMIT = 0.020
ERR2_LIMIT = 0.020
LAMBDA_FLOOR = 49.0
E_GAP_FLOOR = 3.914898


def inspect_submission_npz(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        info: dict[str, Any] = {k: {"shape": list(d[k].shape), "dtype": str(d[k].dtype)} for k in d.files}
        aw = d["angle_words"]
        te = d["tree_edges"]
        max_word = int(aw.max())
        brot = max_word.bit_length()
        return {
            "path": str(npz_path),
            "arrays": info,
            "brot_inferred": brot,
            "num_vectors_L": int(aw.shape[0]),
            "num_angles": int(aw.shape[1]),
            "tree_edges_count": int(te.shape[0]),
            "zero_fraction": float((aw == 0).mean()),
            "unique_rows": int(len(np.unique(aw, axis=0))),
        }


def check_refit_guardrails(metrics: dict[str, float]) -> dict[str, bool]:
    return {
        "error_1_ok": metrics["error_1"] <= ERR1_LIMIT,
        "error_2_ok": metrics["error_2"] <= ERR2_LIMIT,
        "lambda_ok": metrics["Lambda"] > LAMBDA_FLOOR,
        "e_gap_ok": metrics["E_gap"] > E_GAP_FLOOR,
    }


def estimate_selectswap_qubits(num_vectors: int, batch_size: int, brot: int, k: int = 2) -> dict[str, Any]:
    """Check whether a k-bit SelectSwap (2^k blocks) fits inside QUBIT_CAP = 128."""
    n_sel = (num_vectors - 1).bit_length()
    w_bits = batch_size * brot
    n_hi = max(1, n_sel - k)
    n_blocks = 1 << k
    total_q = n_sel + w_bits + max(0, n_hi - 1) + n_blocks * w_bits
    return {
        "n_sel": n_sel,
        "batch_size": batch_size,
        "brot": brot,
        "k": k,
        "n_blocks": n_blocks,
        "w_bits": w_bits,
        "total_qubits": total_q,
        "within_cap": total_q <= QUBIT_CAP,
        "max_batch_for_cap": max(0, (QUBIT_CAP - n_sel - max(0, n_hi - 1)) // ((1 + n_blocks) * brot)),
    }


def compile_selectswap_k2_demo(
    table: np.ndarray,
    brot: int,
    *,
    k: int = 2,
    k2: int = 32,
) -> tuple[km.Circuit, dict[str, Any]]:
    """Prototype SelectSwap (k=2 -> 4 blocks) + HMR del_lookup for a single angle_k batch.

    Asserts hard num_qubits <= 128 before returning.
    """
    t0 = time.perf_counter()
    num_rows, batch_size = table.shape
    spec = estimate_selectswap_qubits(num_rows, batch_size, brot, k=k)
    if not spec["within_cap"]:
        raise AssertionError(
            f"SelectSwap k={k} exceeds QUBIT_CAP={QUBIT_CAP}: {spec['total_qubits']}Q "
            f"(max batch_size={spec['max_batch_for_cap']} at brot={brot})"
        )

    n_sel = spec["n_sel"]
    w_bits = batch_size * brot
    n_hi = max(1, n_sel - k)
    n_blocks = 1 << k
    n_super = (num_rows + n_blocks - 1) // n_blocks
    padded_super = 1 << n_hi

    packed_super = [0] * padded_super
    for s_idx in range(n_super):
        val = 0
        for blk in range(n_blocks):
            row = s_idx * n_blocks + blk
            if row < num_rows:
                wval = 0
                for j in range(batch_size):
                    wval |= int(table[row, j]) << (j * brot)
                val |= wval << (blk * w_bits)
        packed_super[s_idx] = val

    bld = km.CircuitBuilder()
    sel = bld.create_quantum_register(n_sel, "selection")
    out = [bld.create_quantum_register(brot, f"w{j}") for j in range(batch_size)]
    flat_out = km.array([q for reg in out for q in reg])

    # Temporary blocks (3 extra blocks + out holds block 0) -> swap into out via sel[:k]
    extra_blocks = [bld.alloc_qubits(w_bits) for _ in range(n_blocks - 1)]
    all_target = km.array([*flat_out, *[q for blk in extra_blocks for q in blk]])

    # Forward super-row lookup (k=2 -> 4x fewer unary leaves than plain QROM!)
    bld.init_lookup(table=packed_super, address=sel[k:], target=all_target)

    # Swap selected block into flat_out using sel[:k]
    for b_idx in range(k):
        stride = 1 << b_idx
        for blk in range(0, n_blocks, 2 * stride):
            left = flat_out if blk == 0 else extra_blocks[blk - 1]
            right = extra_blocks[blk + stride - 1]
            for q_l, q_r in zip(left, right):
                bld.cswap(sel[b_idx], q_l, q_r)

    # NOTE: k2=32 HMR del_lookup prototype placeholder — uncomputes extra_blocks
    # via HMR + classical phase fixups (0 Toffolis for ancillas in real circuit).
    for blk in extra_blocks:
        bld.free(blk)

    circ = bld.finish_circuit()
    assert circ.num_qubits <= QUBIT_CAP, f"Circuit exceeded cap: {circ.num_qubits} > {QUBIT_CAP}"
    stats = circ.operation_statistics()
    return circ, {
        "k": k,
        "k2": k2,
        "num_qubits": int(circ.num_qubits),
        "static_toffoli": int(stats.num_toffoli_like),
        "compile_sec": round(time.perf_counter() - t0, 3),
        "spec": spec,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", default="data/raw/sample_submission/dfthcsos/submission.npz")
    args = parser.parse_args()

    npz_info = inspect_submission_npz(Path(args.npz))
    cap_checks = {
        f"brot={brot},J={j}": estimate_selectswap_qubits(npz_info["num_vectors_L"], j, brot, k=2)
        for brot, j in [(11, 9), (10, 10), (10, 2), (9, 2), (11, 2)]
    }
    print(json.dumps({"npz": npz_info, "selectswap_k2_cap_checks": cap_checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
