"""Rank, precision, and tensor refitting optimizer for dfthcsos (src/dfthcsos/factorizer.py)."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from data.raw.verifiers.dfthcsos.scoreinfra.dfthc_math import (  # type: ignore
    build_h1_prime,
    lambda_h2,
    reconstruct_u_vectors,
    reconstruct_x,
)
from data.raw.verifiers.dfthcsos.scoreinfra.reference import (  # type: ignore
    ORBITALS,
    UPPER_ENERGY,
)
from data.raw.verifiers.dfthcsos.verify import QUBIT_CAP  # type: ignore
from src.dfthcsos.qrom_compiler import compile_angle_k_family
from src.dfthcsos.surrogate import DFTHCSurrogate, quantize_vectors_on_tree

# Cross-platform safety buffers (strictly tighter than official verifier limits)
SAFE_ERROR_1 = 0.0195
SAFE_ERROR_2 = 0.0195
SAFE_LAMBDA = 49.05
SAFE_E_GAP = 3.9160


@dataclass(frozen=True)
class OptimizationConfig:
    rank_r: int = 65
    bases_b: int = 60
    ensemble_c: int = 32
    brot: int = 11
    batch_size: int = 9
    ste_outer_iters: int = 4
    u_lbfgs_iters: int = 60
    w_lbfgs_iters: int = 100
    discrete_polish_rounds: int = 4
    lambda_weight: float = 0.02


def _build_t_sym(sur: DFTHCSurrogate) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    n = ORBITALS
    rows, cols = np.tril_indices(n)
    scale = np.where(rows == cols, 1.0, np.sqrt(2.0))
    diag = np.arange(n)
    t_full = sur.ref["tei"].copy()
    t_full[:, :, diag, diag] += 0.5 * sur.S[:, :, None]
    t_full[diag, diag, :, :] += 0.5 * sur.S[None, :, :]
    t_sym = t_full[rows, cols, :, :][:, rows, cols] * (scale[:, None] * scale[None, :])
    t_norm2 = float(np.sum(t_sym**2))
    return t_sym, t_norm2, rows, cols, scale


def _passes_safety_buffers(metrics: dict[str, Any], costs: dict[str, Any]) -> bool:
    return bool(
        metrics["error_1"] <= SAFE_ERROR_1
        and metrics["error_2"] <= SAFE_ERROR_2
        and metrics["gap_in_domain"]
        and np.isfinite(metrics["lambda_eff"])
        and metrics["Lambda"] >= SAFE_LAMBDA
        and metrics["E_gap"] >= SAFE_E_GAP
        and costs["angles_qubits"] <= QUBIT_CAP
    )


def discrete_word_polish(
    words_2b: np.ndarray,
    w_arr: np.ndarray,
    edges: np.ndarray,
    brot: int,
    t_sym: np.ndarray,
    t_norm2: float,
    rows: np.ndarray,
    cols: np.ndarray,
    scale: np.ndarray,
    *,
    rounds: int = 4,
    batch_flip: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy +/- 1 LSB coordinate polish on quantized 2-body angle_words to reduce error_2."""
    R, B, C = w_arr.shape
    rc = R * C
    mod = 1 << brot
    scale_ang = float(1 << (brot - 1))
    diag = np.arange(ORBITALS)
    words = words_2b.copy()

    for _ in range(rounds):
        u_dec = reconstruct_u_vectors(words / scale_ang, edges).reshape(R, B, ORBITALS)
        Bv = (u_dec[:, :, rows] * u_dec[:, :, cols]) * scale[None, None, :]
        Xv = np.matmul(w_arr.swapaxes(1, 2), Bv).reshape(rc, -1)
        G = Xv @ Xv.T
        XT = Xv @ t_sym
        cur_loss = float(np.sum(G * G) - 2.0 * np.sum(Xv * XT) + t_norm2)

        dX = (4.0 * (G @ Xv - XT)).reshape(R, C, -1)
        dB = np.matmul(w_arr, dX) * scale[None, None, :]
        dM = np.zeros((R, B, ORBITALS, ORBITALS))
        dM[:, :, rows, cols] = dB
        dM[:, :, cols, rows] = dM[:, :, rows, cols]
        dM[:, :, diag, diag] *= 2.0
        du = np.matmul(dM, u_dec[:, :, :, None])[:, :, :, 0]  # (R, B, 76)

        # Pick top (r, b) vectors by ||du|| norm and verify exact loss decrease
        rb_scores = np.linalg.norm(du.reshape(R * B, ORBITALS), axis=1)
        top_rb = np.argsort(-rb_scores)[:batch_flip]
        cand_words = words.copy()
        changed_rbs: list[int] = []
        for rb in top_rb:
            r, b = divmod(int(rb), B)
            row_w = words[rb]
            cand_w = np.repeat(row_w[None, :], 2 * (ORBITALS - 1), axis=0)
            idx_e = np.arange(ORBITALS - 1)
            cand_w[idx_e, idx_e] = (cand_w[idx_e, idx_e] + 1) % mod
            cand_w[ORBITALS - 1 + idx_e, idx_e] = (cand_w[ORBITALS - 1 + idx_e, idx_e] - 1) % mod
            u_cands = reconstruct_u_vectors(cand_w / scale_ang, edges)
            dots = (u_cands - u_dec[r, b][None, :]) @ du[r, b]
            j_min = int(np.argmin(dots))
            if dots[j_min] < -1e-9:
                t_col = j_min if j_min < ORBITALS - 1 else j_min - (ORBITALS - 1)
                step_val = 1 if j_min < ORBITALS - 1 else -1
                cand_words[rb, t_col] = (cand_words[rb, t_col] + step_val) % mod
                changed_rbs.append(int(rb))
        if not changed_rbs:
            break
        # Line search fraction of top changes (1.0, 0.5, 0.25, 0.1) to guarantee monotonic exact decrease
        accepted = False
        for frac in (1.0, 0.5, 0.25, 0.1):
            k_keep = max(1, int(len(changed_rbs) * frac))
            trial_words = words.copy()
            keep_idx = changed_rbs[:k_keep]
            trial_words[keep_idx] = cand_words[keep_idx]
            u_try = reconstruct_u_vectors(trial_words / scale_ang, edges).reshape(R, B, ORBITALS)
            Bv_t = (u_try[:, :, rows] * u_try[:, :, cols]) * scale[None, None, :]
            Xv_t = np.matmul(w_arr.swapaxes(1, 2), Bv_t).reshape(rc, -1)
            G_t = Xv_t @ Xv_t.T
            XT_t = Xv_t @ t_sym
            loss_t = float(np.sum(G_t * G_t) - 2.0 * np.sum(Xv_t * XT_t) + t_norm2)
            if loss_t < cur_loss:
                words = trial_words
                accepted = True
                break
        if not accepted:
            break

    u_final = reconstruct_u_vectors(words / scale_ang, edges).reshape(R, B, ORBITALS)
    return words, u_final


def optimize_factorization(
    sur: DFTHCSurrogate,
    base_params: dict[str, np.ndarray],
    cfg: OptimizationConfig,
) -> dict[str, Any]:
    """Compress and refit (U, W, H2_I) for target (R, B, C, brot, batch_size)."""
    t0 = time.time()
    t_sym, t_norm2, rows, cols, scale = _build_t_sym(sur)
    inv_s = np.where(rows == cols, 1.0, 1.0 / np.sqrt(2.0))
    diag = np.arange(ORBITALS)

    evals, evecs = np.linalg.eigh(t_sym)
    V = evecs[:, -450:] * np.sqrt(np.maximum(evals[-450:], 0.0))[None, :]
    V_norm2 = float(np.sum(evals[-450:] ** 2))

    U0 = np.asarray(base_params["U"], dtype=np.float64)
    U0 = U0 / np.linalg.norm(U0, axis=2, keepdims=True)
    w0 = np.asarray(base_params["W"], dtype=np.float64)
    H2_I0 = np.asarray(base_params["H2_I"], dtype=np.float64)
    edges = np.asarray(base_params["tree_edges"], dtype=np.int64)

    X0 = np.einsum("tjp,tjq,tjl->tlpq", U0, U0, w0)
    X0_vec = (X0[:, :, rows, cols]) * scale[None, None, :]
    rho_order = np.argsort(-np.linalg.norm(X0_vec.reshape(U0.shape[0], -1), axis=1))

    R, B, C = cfg.rank_r, cfg.bases_b, cfg.ensemble_c
    rc = R * C
    U_cur = np.zeros((R, B, ORBITALS), dtype=np.float64)
    w_cur = np.zeros((R, B, C), dtype=np.float64)
    W_keep = np.zeros((R, C), dtype=np.float64)

    for i, r in enumerate(rho_order[:R]):
        b_idx = np.argsort(-np.linalg.norm(w0[r], axis=1))[:B]
        U_cur[i] = U0[r, b_idx]
        if C == w0.shape[2] and B == U0.shape[1]:
            w_cur[i] = w0[r, b_idx, :]
            W_keep[i] = H2_I0[r] - np.sum(w0[r], axis=0)
        else:
            u_svd, s, vt = np.linalg.svd(X0_vec[r], full_matrices=False)
            B_mat = (U_cur[i][:, rows] * U_cur[i][:, cols]) * scale[None, :]
            w_cur[i] = np.linalg.lstsq(B_mat.T, (s[:C, None] * vt[:C]).T, rcond=None)[0]
            W_keep[i] = u_svd[:, :C].T @ (H2_I0[r] - np.sum(w0[r], axis=0))

    def cont_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        ur = x[: R * B * ORBITALS].reshape(R, B, ORBITALS)
        wa = x[R * B * ORBITALS :].reshape(R, B, C)
        nrm = np.linalg.norm(ur, axis=2, keepdims=True)
        u = ur / nrm
        Bv = (u[:, :, rows] * u[:, :, cols]) * scale[None, None, :]
        Xv = np.matmul(wa.swapaxes(1, 2), Bv).reshape(rc, -1)
        G = Xv @ Xv.T
        XV = Xv @ V
        loss = float(np.sum(G * G) - 2.0 * np.sum(XV * XV) + V_norm2)
        reg = cfg.lambda_weight * 1e-6 * float(np.sum(wa**2))
        dX = (4.0 * (G @ Xv - XV @ V.T)).reshape(R, C, -1)
        dw = np.matmul(Bv, dX.swapaxes(1, 2)) + 2e-6 * cfg.lambda_weight * wa
        dB = np.matmul(wa, dX) * scale[None, None, :]
        dM = np.zeros((R, B, ORBITALS, ORBITALS))
        dM[:, :, rows, cols] = dB
        dM[:, :, cols, rows] = dM[:, :, rows, cols]
        dM[:, :, diag, diag] *= 2.0
        du = np.matmul(dM, u[:, :, :, None])[:, :, :, 0]
        dur = (du - np.sum(du * u, axis=2, keepdims=True) * u) / nrm
        return loss + reg, np.concatenate([dur.ravel(), dw.ravel()])

    # Alternating STE: quantize U -> optimize w (with exact Lambda/E_gap balance) -> optimize U
    scale_ang = float(1 << (cfg.brot - 1))
    words_2b = quantize_vectors_on_tree(U_cur.reshape(R * B, ORBITALS), edges, cfg.brot)
    u_dec = reconstruct_u_vectors(words_2b / scale_ang, edges).reshape(R, B, ORBITALS)

    for it in range(cfg.ste_outer_iters):
        words_2b = quantize_vectors_on_tree(U_cur.reshape(R * B, ORBITALS), edges, cfg.brot)
        u_dec = reconstruct_u_vectors(words_2b / scale_ang, edges).reshape(R, B, ORBITALS)
        Bv_dec = (u_dec[:, :, rows] * u_dec[:, :, cols]) * scale[None, None, :]

        def w_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            wa = x.reshape(R, B, C)
            Xv = np.matmul(wa.swapaxes(1, 2), Bv_dec).reshape(rc, -1)
            G = Xv @ Xv.T
            XV = Xv @ V
            loss = float(np.sum(G * G) - 2.0 * np.sum(XV * XV) + V_norm2)
            # Soft L1 regularization to keep Lambda from inflating during C compression
            abs_w = np.sqrt(wa**2 + 1e-8)
            reg = cfg.lambda_weight * 1e-6 * float(np.sum(abs_w))
            dX = (4.0 * (G @ Xv - XV @ V.T)).reshape(R, C, -1)
            dw = np.matmul(Bv_dec, dX.swapaxes(1, 2)) + cfg.lambda_weight * 1e-6 * (wa / abs_w)
            return loss + reg, dw.ravel()

        res_w = minimize(
            w_obj, w_cur.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": cfg.w_lbfgs_iters}
        )
        w_cur = res_w.x.reshape(R, B, C)

        if it < cfg.ste_outer_iters - 1:
            res_u = minimize(
                cont_obj,
                np.concatenate([u_dec.ravel(), w_cur.ravel()]),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": cfg.u_lbfgs_iters},
            )
            U_cur = res_u.x[: R * B * ORBITALS].reshape(R, B, ORBITALS)
            U_cur /= np.linalg.norm(U_cur, axis=2, keepdims=True)
            w_cur = res_u.x[R * B * ORBITALS :].reshape(R, B, C)

    # Discrete +/- 1 LSB word polish directly on quantized angle_words
    if cfg.discrete_polish_rounds > 0:
        words_2b, u_dec = discrete_word_polish(
            words_2b,
            w_cur,
            edges,
            cfg.brot,
            t_sym,
            t_norm2,
            rows,
            cols,
            scale,
            rounds=cfg.discrete_polish_rounds,
        )
        # Final w refit on polished u_dec
        Bv_dec = (u_dec[:, :, rows] * u_dec[:, :, cols]) * scale[None, None, :]

        def w_final_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            wa = x.reshape(R, B, C)
            Xv = np.matmul(wa.swapaxes(1, 2), Bv_dec).reshape(rc, -1)
            G = Xv @ Xv.T
            XT = Xv @ t_sym
            loss = float(np.sum(G * G) - 2.0 * np.sum(Xv * XT) + t_norm2)
            abs_w = np.sqrt(wa**2 + 1e-8)
            reg = cfg.lambda_weight * 1e-6 * float(np.sum(abs_w))
            dX = (4.0 * (G @ Xv - XT)).reshape(R, C, -1)
            dw = np.matmul(Bv_dec, dX.swapaxes(1, 2)) + cfg.lambda_weight * 1e-6 * (wa / abs_w)
            return loss + reg, dw.ravel()

        res_wf = minimize(w_final_obj, w_cur.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 80})
        w_cur = res_wf.x.reshape(R, B, C)

    # Optimize H2_I (keeping w_cur and u_dec fixed) to minimize lambda_eff within E_gap >= SAFE_E_GAP
    X_dec = reconstruct_x(u_dec, w_cur)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
    X_flat = X_dec.reshape(rc, ORBITALS * ORBITALS)
    h1_base = sur.ref["h1_thc"] - 0.5 * sur.ref["electrons"] * sur.S + sur.beta_1 * np.eye(ORBITALS)
    w_sum = np.sum(w_cur, axis=1).ravel()
    w_l1 = np.linalg.norm(w_cur, ord=1, axis=1).ravel()
    ecore = sur.ref["ecore"]
    eta = sur.ref["electrons"]
    h2i_init = (W_keep + np.sum(w_cur, axis=1)).ravel()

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
        pen_gap = max(0.0, SAFE_E_GAP + 0.004 - e_gap)
        pen_lam = max(0.0, SAFE_LAMBDA + 0.5 - Lam)
        total = leff + 1e4 * pen_gap**2 + 1e3 * pen_lam**2

        d_Lam = e_gap / leff - 2e3 * pen_lam
        d_gap = (Lam - e_gap) / leff - 2e4 * pen_gap
        d_lh1 = d_Lam + d_gap
        dh1p = (evec * (d_lh1 * np.sign(ev) - d_gap)[None, :]) @ evec.T
        dW = -(X_flat @ dh1p.ravel()) + d_gap * W_flat
        dh2i = dW + d_Lam * 0.5 * (w_l1 + np.abs(h2i_flat)) * np.sign(h2i_flat)
        return total, dh2i

    res_h = minimize(h2i_obj, h2i_init, jac=True, method="L-BFGS-B", options={"maxiter": 120})
    h2i_opt = res_h.x.reshape(R, C)

    # Quantize 1-body eigenvectors of h1_prime built from decoded X_dec
    W_opt = h2i_opt - np.sum(w_cur, axis=1)
    h1_prime = build_h1_prime(sur.ref["h1_thc"], sur.S, sur.beta_1, eta, W_opt, X_dec)
    _, eigvecs = np.linalg.eigh(h1_prime)
    words_1b = quantize_vectors_on_tree(eigvecs.T, edges, cfg.brot)
    all_words = np.vstack([words_1b, words_2b])

    params_out = {
        "U": u_dec.astype(np.float32),
        "W": w_cur.astype(np.float32),
        "H2_I": h2i_opt.astype(np.float32),
        "H1_I": np.array(base_params["H1_I"], dtype=np.float32),
        "Hsym_lower": np.array(base_params["Hsym_lower"], dtype=np.float32),
        "tree_edges": edges.astype(np.int64),
        "angle_words": all_words.astype(np.int64),
    }
    ev_res = sur.evaluate_factorization(
        params_out,
        brot=cfg.brot,
        batch_size=cfg.batch_size,
        tree_edges=edges,
        angle_words=all_words,
    )
    ev_res["safe_valid"] = _passes_safety_buffers(ev_res["metrics"], ev_res["costs"])
    ev_res["elapsed_s"] = round(time.time() - t0, 2)
    ev_res["params"] = params_out
    return ev_res


def build_and_compile_candidate(
    out_dir: Path,
    res: dict[str, Any],
    brot: int,
    batch_size: int,
) -> Path:
    """Write submission.npz and compile angle_k_*.kmb circuits via qrom_compiler."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = res["params"]
    np.savez(out_dir / "submission.npz", **params)
    compile_angle_k_family(
        params["angle_words"],
        brot=brot,
        batch_size=batch_size,
        swap_exp=0,
        prune_constants=True,
        gray_order=True,
        break_early_dontcare=True,
        out_dir=out_dir,
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize dfthcsos factorization & compile circuits.")
    parser.add_argument("--R", type=int, default=65)
    parser.add_argument("--B", type=int, default=60)
    parser.add_argument("--C", type=int, default=32)
    parser.add_argument("--brot", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=9)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/dfthcsos_opt"))
    parser.add_argument("--base-npz", type=Path, default=Path("data/raw/sample_submission/dfthcsos/submission.npz"))
    args = parser.parse_args()

    sur = DFTHCSurrogate.load()
    with np.load(args.base_npz, allow_pickle=False) as d:
        base_params = {k: np.array(d[k]) for k in d.files}

    cfg = OptimizationConfig(
        rank_r=args.R,
        bases_b=args.B,
        ensemble_c=args.C,
        brot=args.brot,
        batch_size=args.batch_size,
    )
    res = optimize_factorization(sur, base_params, cfg)
    summary = {
        "safe_valid": res["safe_valid"],
        "valid": res["valid"],
        "score": res["score"],
        "elapsed_s": res["elapsed_s"],
        "metrics": res["metrics"],
        "costs": res["costs"],
    }
    print(json.dumps(summary, indent=2))
    if res["safe_valid"]:
        build_and_compile_candidate(args.out_dir, res, args.brot, args.batch_size)
        print(f"Compiled verified candidate to {args.out_dir}")


if __name__ == "__main__":
    main()
