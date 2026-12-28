"""Reusable H2_I SOS refit helper extracted from src/dfthcsos/build_v2.py."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "data" / "raw" / "kickmix", REPO_ROOT / "data" / "raw" / "verifiers"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dfthcsos.scoreinfra.dfthc_math import (  # type: ignore
    build_h1_prime,
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import ORBITALS, UPPER_ENERGY  # type: ignore

from src.dfthcsos.surrogate import DFTHCSurrogate, quantize_vectors_on_tree  # noqa: E402


def refit_h2i(
    sur: DFTHCSurrogate,
    U_cur: np.ndarray,
    w_cur: np.ndarray,
    h2i_cur: np.ndarray,
    edges: np.ndarray,
    brot: int,
    *,
    base_params: dict[str, np.ndarray] | None = None,
    batch_size: int = 6,
    safe_e_gap: float = 3.920,
    safe_lambda: float = 49.05,
    maxiter: int = 120,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Optimize H2_I via L-BFGS-B using the exact analytic gradient of lambda_eff + SOS penalties.

    Returns (h2i_opt, params, metrics) after recomputing W_opt, h1p, words_1b, and all_words.
    """
    R, B, _ = U_cur.shape
    C = w_cur.shape[2]
    rc = R * C
    scale_ang = float(1 << (brot - 1))
    edges_i = np.asarray(edges, dtype=np.int64)

    words_2b = quantize_vectors_on_tree(U_cur.reshape(R * B, ORBITALS), edges_i, brot)
    u_dec = reconstruct_u_vectors(words_2b / scale_ang, edges_i).reshape(R, B, ORBITALS)
    X_dec = reconstruct_x(u_dec, w_cur)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
    X_flat = X_dec.reshape(rc, ORBITALS * ORBITALS)

    h1_base = sur.ref["h1_thc"] - 0.5 * sur.ref["electrons"] * sur.S + sur.beta_1 * np.eye(ORBITALS)
    w_sum = np.sum(w_cur, axis=1).ravel()
    w_l1 = np.linalg.norm(w_cur, ord=1, axis=1).ravel()
    ecore = sur.ref["ecore"]
    eta = sur.ref["electrons"]

    def h2i_obj(h2i_flat: np.ndarray) -> tuple[float, np.ndarray]:
        W_flat = h2i_flat - w_sum
        h1p = h1_base - (W_flat @ X_flat).reshape(ORBITALS, ORBITALS)
        ev, evec = np.linalg.eigh(h1p)
        lh1 = float(np.sum(np.abs(ev)))
        tr1 = float(np.sum(ev))
        lam_h2 = 0.25 * float(np.sum((w_l1 + np.abs(h2i_flat)) ** 2))
        Lam = lh1 + lam_h2
        e_sos = ecore - eta * sur.beta_1 - (lh1 - tr1) - 0.5 * float(np.sum(W_flat**2))
        e_gap = UPPER_ENERGY - e_sos
        rad = max(1e-8, e_gap * (2.0 * Lam - e_gap))
        leff = float(np.sqrt(rad))
        pen_gap = max(0.0, safe_e_gap + 0.004 - e_gap)
        pen_lam = max(0.0, safe_lambda + 0.5 - Lam)
        total = leff + 1e4 * pen_gap**2 + 1e3 * pen_lam**2
        d_Lam = e_gap / leff - 2e3 * pen_lam
        d_gap = (Lam - e_gap) / leff - 2e4 * pen_gap
        d_lh1 = d_Lam + d_gap
        dh1p = (evec * (d_lh1 * np.sign(ev) - d_gap)[None, :]) @ evec.T
        dW = -(X_flat @ dh1p.ravel()) + d_gap * W_flat
        dh2i = dW + d_Lam * 0.5 * (w_l1 + np.abs(h2i_flat)) * np.sign(h2i_flat)
        return total, dh2i

    res_h = minimize(h2i_obj, h2i_cur.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    h2i_opt = res_h.x.reshape(R, C)

    W_opt = h2i_opt - np.sum(w_cur, axis=1)
    h1p = build_h1_prime(sur.ref["h1_thc"], sur.S, sur.beta_1, sur.ref["electrons"], W_opt, X_dec)
    _, ev1 = np.linalg.eigh(h1p)
    words_1b = quantize_vectors_on_tree(ev1.T, edges_i, brot)
    all_words = np.vstack([words_1b, words_2b])

    h1_i = np.array(base_params["H1_I"], dtype=np.float32) if (base_params and "H1_I" in base_params) else np.zeros((ORBITALS,), dtype=np.float32)
    hsym = np.array(base_params["Hsym_lower"], dtype=np.float32) if (base_params and "Hsym_lower" in base_params) else np.zeros((ORBITALS * (ORBITALS + 1) // 2,), dtype=np.float32)
    params = {
        "U": u_dec.astype(np.float32),
        "W": w_cur.astype(np.float32),
        "H2_I": h2i_opt.astype(np.float32),
        "H1_I": h1_i,
        "Hsym_lower": hsym,
        "tree_edges": edges_i.astype(np.int64),
        "angle_words": all_words.astype(np.int64),
    }
    ev_res = sur.evaluate_factorization(params, brot=brot, batch_size=batch_size, tree_edges=edges_i, angle_words=all_words)
    return h2i_opt, params, ev_res["metrics"]
