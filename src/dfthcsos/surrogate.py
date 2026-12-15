"""Fast analytical surrogate for dfthcsos scoring and design-space exploration."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import numpy.typing as npt

from data.raw.verifiers.dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # type: ignore
from data.raw.verifiers.dfthcsos.scoreinfra.dfthc_math import (  # type: ignore
    evaluate_dfthc_angle_words,
    evaluate_dfthc_vectors,
)
from data.raw.verifiers.dfthcsos.scoreinfra.reference import (  # type: ignore
    ORBITALS,
    UPPER_ENERGY,
    check_fcidump,
    load_factorization,
    load_fixed_shifts,
    load_reference,
)
from data.raw.verifiers.dfthcsos.verify import (  # type: ignore
    E_GAP_FLOOR,
    ERROR_1_THRESHOLD,
    ERROR_2_THRESHOLD,
    KEEP_BITS,
    LAMBDA_FLOOR,
    QUBIT_CAP,
    native_inputs,
)


def quantize_vectors_on_tree(
    vectors: npt.NDArray[np.float64],
    tree_edges: npt.NDArray[np.int64],
    brot: int,
) -> npt.NDArray[np.int64]:
    """Encode unit vectors ``(A, N)`` into integer angle words ``(A, N - 1)`` on ``tree_edges``.

    Mirrors ``reconstruct_u_vectors`` in reverse: for each edge ``(p, c)``,
    finds ``theta = atan2(v[c], v[p])`` and updates ``v[p], v[c]`` so ``v[c]``
    becomes zero (up to quantization) and ``v[p]`` absorbs the norm.
    Wait: ``reconstruct_u_vectors`` runs forward from ``e_0``:
      v'[p] = cos(t)*v[p] - sin(t)*v[c]
      v'[c] = sin(t)*v[p] + cos(t)*v[c]
    So the inverse Givens step (from leaves back to root) zeroes ``v'[c]``
    using ``theta = atan2(v'[c], v'[p])``:
      v[p] =  cos(t)*v'[p] + sin(t)*v'[c]
      v[c] = -sin(t)*v'[p] + cos(t)*v'[c] = 0
    """
    v = np.array(vectors, dtype=np.float64, copy=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    edges = np.asarray(tree_edges, dtype=np.int64)
    n_vec, n_orb = v.shape
    n_ang = n_orb - 1
    words = np.zeros((n_vec, n_ang), dtype=np.int64)
    scale = float(1 << (brot - 1))
    mod = 1 << brot

    # Decompose in reverse edge order (children before parents)
    for t in range(n_ang - 1, -1, -1):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        vp = v[:, p].copy()
        vc = v[:, c].copy()
        theta = np.arctan2(vc, vp)  # in [-pi, pi]
        w = np.rint(theta / np.pi * scale).astype(np.int64) % mod
        words[:, t] = w
        # Propagate the *quantized* angle back so downstream edges compensate!
        tq = np.pi * (w.astype(np.float64) / scale)
        ct = np.cos(tq)
        st = np.sin(tq)
        v[:, p] = ct * vp + st * vc
        v[:, c] = -st * vp + ct * vc
    return words


def analytical_qrom_cost(
    num_vectors: int,
    num_angles: int,
    brot: int,
    batch_size: int,
    swap_exp: int = 0,
) -> dict[str, int]:
    """Analytical Toffoli & qubit cost for ANGLE_k family (ordinary or SELECT-SWAP QROM).

    For ordinary QROM (``swap_exp == 0``):
      - ``selection`` = ``n_sel = ceil(log2(num_vectors))``
      - ``words`` = ``batch_size * brot``
      - ``ancilla`` = ``n_sel - 1`` unary iteration ancillas
      - ``toffoli_per_circuit`` <= ``num_vectors - 2`` (exact upper bound; fewer if break_early triggers)
    For SELECT-SWAP QROM (``swap_exp = s >= 1``):
      - ``n_hi = max(1, n_sel - s)`` high address bits, ``2^s`` parallel word blocks
      - ``blocks`` = ``2^s * batch_size * brot`` qubits (1 block is ``word_0..J-1``, ``2^s-1`` temp)
      - ``ancilla`` = ``(n_hi - 1)`` unary + ``(2^s - 1) * batch_size * brot`` temp blocks
      - ``toffoli_per_circuit`` = ``2 * ceil(num_vectors / 2^s) + 2 * (2^s - 1) * batch_size * brot``
    """
    k_circuits = math.ceil(num_angles / batch_size)
    n_sel = (num_vectors - 1).bit_length()
    w_bits = batch_size * brot
    if swap_exp == 0:
        n_anc = max(0, n_sel - 1)
        angles_qubits = n_sel + w_bits + n_anc
        angles_temp = n_anc
        toff_per_circuit = max(0, num_vectors - 2)
    else:
        n_hi = max(1, n_sel - swap_exp)
        n_blocks = 1 << swap_exp
        n_unary_anc = max(0, n_hi - 1)
        n_swap_temp = (n_blocks - 1) * w_bits
        angles_qubits = n_sel + w_bits + n_unary_anc + n_swap_temp
        angles_temp = n_unary_anc + n_swap_temp
        n_hi_addrs = math.ceil(num_vectors / n_blocks)
        toff_select = 2 * max(0, n_hi_addrs - 2)
        toff_swap = 2 * (n_blocks - 1) * w_bits
        toff_per_circuit = toff_select + toff_swap

    return {
        "k_circuits": k_circuits,
        "angles_qubits": angles_qubits,
        "angles_selection_qubits": n_sel,
        "angles_persistent_qubits": w_bits,
        "angles_temporary_qubits": angles_temp,
        "angles_toffoli_per_pass": k_circuits * toff_per_circuit,
        "angles_toffoli": 2 * k_circuits * toff_per_circuit,
    }


def predict_costs(
    *,
    rank_r: int,
    bases_b: int,
    ensemble_c: int,
    brot: int,
    batch_size: int,
    swap_exp: int = 0,
    angles_toffoli_override: float | None = None,
    angles_qubits_override: int | None = None,
    num_orbitals: int = ORBITALS,
) -> dict[str, Any]:
    """Predict exact ``SpinFreeData_V1`` + ``ANGLE_k`` resource costs (T_total, Q_total)."""
    model = SpinFreeData_V1(
        R=int(rank_r),
        B=int(bases_b),
        C=int(ensemble_c),
        N=int(num_orbitals),
        chi=KEEP_BITS,
        beta=int(brot),
    )
    oq = model.outer_state_prep_qubit_cost()
    iq = model.inner_state_prep_qubit_cost()
    outer_toff = int(model.outer_state_prep())
    inner_toff = int(model.inner_state_prep())
    givens_toff = int(model.givens_rotations())
    heur_pers = int(oq["persistent"]) + int(iq["persistent"])
    heur_temp = max(int(oq["temporary"]), int(iq["temporary"]))
    heur_toff = outer_toff + inner_toff + givens_toff

    num_vectors = num_orbitals + rank_r * bases_b
    qrom = analytical_qrom_cost(num_vectors, num_orbitals - 1, brot, batch_size, swap_exp=swap_exp)
    ang_toff = float(angles_toffoli_override) if angles_toffoli_override is not None else float(qrom["angles_toffoli"])
    ang_qubits = int(angles_qubits_override) if angles_qubits_override is not None else int(qrom["angles_qubits"])
    ang_pers = batch_size * brot
    ang_temp = ang_qubits - qrom["angles_selection_qubits"] - ang_pers

    t_total = ang_toff + heur_toff
    pers_total = heur_pers + ang_pers
    temp_total = max(heur_temp, ang_temp)
    q_total = pers_total + temp_total

    return {
        "R": rank_r,
        "B": bases_b,
        "C": ensemble_c,
        "brot": brot,
        "batch_size": batch_size,
        "swap_exp": swap_exp,
        "k_circuits": qrom["k_circuits"],
        "outer_state_prep_toffoli": outer_toff,
        "inner_state_prep_toffoli": inner_toff,
        "givens_rotations_toffoli": givens_toff,
        "outer_state_prep_temp": int(oq["temporary"]),
        "inner_state_prep_temp": int(iq["temporary"]),
        "heuristic_persistent_qubits": heur_pers,
        "heuristic_temporary_qubits": heur_temp,
        "heuristic_toffoli": heur_toff,
        "angles_toffoli": ang_toff,
        "angles_qubits": ang_qubits,
        "angles_persistent_qubits": ang_pers,
        "angles_temporary_qubits": ang_temp,
        "angles_within_cap": ang_qubits <= QUBIT_CAP,
        "persistent_qubits": pers_total,
        "temporary_qubits": temp_total,
        "toffoli": t_total,
        "qubits": q_total,
    }


@dataclass
class DFTHCSurrogate:
    """Cached FeMoCo76o113e reference integrals & fixed shifts for millisecond surrogate evaluation."""

    ref: dict[str, Any]
    S: np.ndarray
    beta_1: float
    fixed_shifts: dict[str, np.ndarray]

    @classmethod
    def load(cls) -> DFTHCSurrogate:
        ref = load_reference(check_fcidump())
        fixed_shifts = load_fixed_shifts()
        dummy_params = {
            "U": np.zeros((1, 1, ORBITALS), dtype=np.float32),
            "W": np.zeros((1, 1, 1), dtype=np.float32),
            "H2_I": np.zeros((1, 1), dtype=np.float32),
            **fixed_shifts,
        }
        _, _, S, beta_1 = native_inputs(dummy_params)
        return cls(ref=ref, S=S, beta_1=beta_1, fixed_shifts=fixed_shifts)

    def evaluate_factorization(
        self,
        params: Mapping[str, npt.ArrayLike],
        *,
        brot: int = 12,
        batch_size: int = 8,
        swap_exp: int = 0,
        tree_edges: npt.ArrayLike | None = None,
        angle_words: npt.ArrayLike | None = None,
        quantize: bool = True,
    ) -> dict[str, Any]:
        """Evaluate metrics, analytical costs, and predicted score in milliseconds."""
        w = np.asarray(params["W"], dtype=np.float64)
        W = np.asarray(params["H2_I"], dtype=np.float64) - np.sum(w, axis=1)
        R, B, C = w.shape

        if angle_words is not None:
            metrics = evaluate_dfthc_angle_words(
                angle_words,
                w,
                W,
                self.S,
                self.beta_1,
                self.ref,
                brot=brot,
                tree_edges=tree_edges,
                energy_upper=UPPER_ENERGY,
            )
        elif quantize:
            if tree_edges is None:
                raise ValueError("tree_edges is required when quantize=True without angle_words")
            # Build exact one-body eigenvectors of h1_prime + two-body U
            from data.raw.verifiers.dfthcsos.scoreinfra.dfthc_math import (  # type: ignore
                build_h1_prime,
                reconstruct_x,
            )

            u_b_rho = np.asarray(params["U"], dtype=np.float64)
            u_b_rho = u_b_rho / np.linalg.norm(u_b_rho, axis=2, keepdims=True)
            # First quantize two-body U so h1_prime uses decoded X
            edges = np.asarray(tree_edges, dtype=np.int64)
            words_2b = quantize_vectors_on_tree(u_b_rho.reshape(R * B, ORBITALS), edges, brot)
            from data.raw.verifiers.dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors  # type: ignore

            u_2b_dec = reconstruct_u_vectors(words_2b / (1 << (brot - 1)), edges).reshape(R, B, ORBITALS)
            X_dec = reconstruct_x(u_2b_dec, w)
            X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
            h1_prime = build_h1_prime(self.ref["h1_thc"], self.S, self.beta_1, self.ref["electrons"], W, X_dec)
            _, eigvecs = np.linalg.eigh(h1_prime)
            words_1b = quantize_vectors_on_tree(eigvecs.T, edges, brot)
            all_words = np.vstack([words_1b, words_2b])
            metrics = evaluate_dfthc_angle_words(
                all_words,
                w,
                W,
                self.S,
                self.beta_1,
                self.ref,
                brot=brot,
                tree_edges=edges,
                energy_upper=UPPER_ENERGY,
            )
        else:
            from data.raw.verifiers.dfthcsos.scoreinfra.dfthc_math import (  # type: ignore
                build_h1_prime,
                reconstruct_x,
            )

            u_b_rho = np.asarray(params["U"], dtype=np.float64)
            u_b_rho = u_b_rho / np.linalg.norm(u_b_rho, axis=2, keepdims=True)
            X = reconstruct_x(u_b_rho, w)
            X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
            h1_prime = build_h1_prime(self.ref["h1_thc"], self.S, self.beta_1, self.ref["electrons"], W, X)
            _, eigvecs = np.linalg.eigh(h1_prime)
            u_all = np.vstack([eigvecs.T, u_b_rho.reshape(R * B, ORBITALS)])
            metrics = evaluate_dfthc_vectors(
                u_all, w, W, self.S, self.beta_1, self.ref, energy_upper=UPPER_ENERGY
            )

        costs = predict_costs(
            rank_r=R,
            bases_b=B,
            ensemble_c=C,
            brot=brot,
            batch_size=batch_size,
            swap_exp=swap_exp,
        )
        valid = bool(
            metrics["error_1"] <= ERROR_1_THRESHOLD
            and metrics["error_2"] <= ERROR_2_THRESHOLD
            and metrics["gap_in_domain"]
            and np.isfinite(metrics["lambda_eff"])
            and metrics["Lambda"] > LAMBDA_FLOOR
            and metrics["E_gap"] > E_GAP_FLOOR
            and costs["angles_within_cap"]
        )
        score = (
            float(metrics["lambda_eff"]) * float(costs["toffoli"]) * int(costs["qubits"])
            if valid
            else float("inf")
        )
        return {
            "valid": valid,
            "score": score,
            "metrics": metrics,
            "costs": costs,
        }
