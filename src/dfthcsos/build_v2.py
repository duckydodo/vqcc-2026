"""Milestone 6E: Compressed DFTHC-SOS (R=8, B=143, C=62, brot=8) optimizer + QROAM builder.

Keeps src/dfthcsos/build_best.py and src/dfthcsos/qroam_compiler.py untouched.
Initializes (R, B, C) from the top R*C eigenvectors of T_sym, runs fast alternating
L-BFGS-B + quantized STE + H2_I SOS optimization with hard safety margins:
  error_1 <= 0.0195 Ha, error_2 <= 0.0195 Ha, Lambda >= 49.05, E_gap >= 3.920 Ha
then compiles angle_k_*.kmb with the verified two-tree k2=32 QROAM compiler.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "data" / "raw" / "kickmix", REPO_ROOT / "data" / "raw" / "verifiers"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # type: ignore
from dfthcsos.scoreinfra.dfthc_math import (  # type: ignore
    build_h1_prime,
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import ORBITALS, UPPER_ENERGY  # type: ignore

from src.dfthcsos.factorizer import _build_t_sym  # noqa: E402
from src.dfthcsos.qroam_compiler import compile_angle_k_roam, verify_angle_k_dir  # noqa: E402
from src.dfthcsos.surrogate import DFTHCSurrogate, quantize_vectors_on_tree  # noqa: E402

SAFE_ERR1 = 0.0195
SAFE_ERR2 = 0.0195
SAFE_LAMBDA = 49.05
SAFE_E_GAP = 3.920


def analytical_cost(R: int, B: int, C: int, brot: int, batch_size: int, *, lambda_eff: float = 48.0) -> dict[str, Any]:
    sf = SpinFreeData_V1(R=R, B=B, C=C, N=76, chi=10, beta=brot)
    o_t = sf.outer_state_prep()
    i_t = sf.inner_state_prep()
    g_t = sf.givens_rotations()
    oq = sf.outer_state_prep_qubit_cost()
    iq = sf.inner_state_prep_qubit_cost()
    L = 76 + R * B
    q_p = oq["persistent"] + iq["persistent"] + batch_size * brot
    q_t = max(oq["temporary"], iq["temporary"])
    q_tot = q_p + q_t
    t_heur = o_t + i_t + g_t
    nc_full = 75 // batch_size
    rem = 75 % batch_size
    per_full = (L + 1) // 2 + batch_size * brot + (L + 31) // 32 + 32
    per_tail = ((L + 3) // 4 + 3 * rem * brot + (L + 31) // 32 + 32) if rem else 0
    t_ang_est = 2 * (nc_full * per_full + per_tail)
    t_tot = t_heur + t_ang_est
    return {
        "R": R,
        "B": B,
        "C": C,
        "L": L,
        "brot": brot,
        "batch_size": batch_size,
        "num_circuits": nc_full + (1 if rem else 0),
        "outer_temp_Q": oq["temporary"],
        "inner_temp_Q": iq["temporary"],
        "persistent_Q": q_p,
        "Q_total": q_tot,
        "T_heur": t_heur,
        "T_ang_est": t_ang_est,
        "T_total_est": t_tot,
        "score_est": float(lambda_eff * t_tot * q_tot),
    }


def _passes_margins(m: dict[str, Any]) -> bool:
    return bool(
        m["error_1"] <= SAFE_ERR1
        and m["error_2"] <= SAFE_ERR2
        and m["gap_in_domain"]
        and np.isfinite(m["lambda_eff"])
        and m["Lambda"] >= SAFE_LAMBDA
        and m["E_gap"] >= SAFE_E_GAP
    )


def _optimize_compressed(
    sur: DFTHCSurrogate,
    base_params: dict[str, np.ndarray],
    R: int,
    B: int,
    C: int,
    brot: int,
    batch_size: int,
    *,
    ste_iters: int = 3,
    u_maxiter: int = 40,
    w_maxiter: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    t_sym, t_norm2, rows, cols, scale = _build_t_sym(sur)
    inv_s = np.where(rows == cols, 1.0, 1.0 / np.sqrt(2.0))
    diag = np.arange(ORBITALS)
    edges = np.asarray(base_params["tree_edges"], dtype=np.int64)
    rc = R * C

    evals, evecs = np.linalg.eigh(t_sym)
    k_eig = min(rc, len(evals))
    V = evecs[:, -k_eig:] * np.sqrt(np.maximum(evals[-k_eig:], 0.0))[None, :]
    V_norm2 = float(np.sum(evals[-k_eig:] ** 2))
    # Initial target factor vectors in symmetric space: top rc = R*C eigenvectors
    X_target = V.T.reshape(R, C, -1)

    rng = np.random.default_rng(seed)
    U_cur = np.zeros((R, B, ORBITALS), dtype=np.float64)
    w_cur = np.zeros((R, B, C), dtype=np.float64)
    for r in range(R):
        # Accumulate Gram energy of the C matrices in block r to pick top B orbitals/directions
        blk_mats = np.zeros((C, ORBITALS, ORBITALS), dtype=np.float64)
        for c in range(C):
            vec = X_target[r, c] * inv_s
            mat = np.zeros((ORBITALS, ORBITALS), dtype=np.float64)
            mat[rows, cols] = vec
            mat[cols, rows] = vec
            blk_mats[c] = mat
        # Initialize U_cur[r] via top eigenvectors of the sum of squared matrices
        G_r = np.sum(blk_mats @ blk_mats, axis=0)
        _, e_u = np.linalg.eigh(G_r)
        # First 76 directions = exact eigenbasis of G_r; remaining (B-76) = random unit combos
        n_base = min(B, ORBITALS)
        U_cur[r, :n_base] = e_u[:, -n_base:].T
        if B > ORBITALS:
            extra = rng.standard_normal((B - ORBITALS, ORBITALS))
            extra /= np.linalg.norm(extra, axis=1, keepdims=True)
            U_cur[r, ORBITALS:] = extra
        # Initial weights by least squares against X_target[r]
        B_mat = (U_cur[r][:, rows] * U_cur[r][:, cols]) * scale[None, :]
        w_cur[r] = np.linalg.lstsq(B_mat.T, X_target[r].T, rcond=None)[0]

    def eval_stage(tag: str, u_arr: np.ndarray, w_arr: np.ndarray, h2i_arr: np.ndarray) -> dict[str, Any]:
        words_2b = quantize_vectors_on_tree(u_arr.reshape(R * B, ORBITALS), edges, brot)
        u_dec = reconstruct_u_vectors(words_2b / float(1 << (brot - 1)), edges).reshape(R, B, ORBITALS)
        W_opt = h2i_arr - np.sum(w_arr, axis=1)
        X_dec = reconstruct_x(u_dec, w_arr)
        X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
        h1p = build_h1_prime(sur.ref["h1_thc"], sur.S, sur.beta_1, sur.ref["electrons"], W_opt, X_dec)
        _, ev1 = np.linalg.eigh(h1p)
        words_1b = quantize_vectors_on_tree(ev1.T, edges, brot)
        all_words = np.vstack([words_1b, words_2b])
        params = {
            "U": u_dec.astype(np.float32),
            "W": w_arr.astype(np.float32),
            "H2_I": h2i_arr.astype(np.float32),
            "H1_I": np.array(base_params["H1_I"], dtype=np.float32),
            "Hsym_lower": np.array(base_params["Hsym_lower"], dtype=np.float32),
            "tree_edges": edges.astype(np.int64),
            "angle_words": all_words.astype(np.int64),
        }
        ev = sur.evaluate_factorization(params, brot=brot, batch_size=batch_size, tree_edges=edges, angle_words=all_words)
        m = ev["metrics"]
        print(
            f"[{tag}] elapsed={time.perf_counter()-t0:.1f}s "
            f"err1={m['error_1']:.5f} err2={m['error_2']:.5f} "
            f"Lam={m['Lambda']:.2f} Egap={m['E_gap']:.4f} leff={m['lambda_eff']:.3f}",
            flush=True,
        )
        return {"params": params, "metrics": m, "eval": ev}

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
        dX = (4.0 * (G @ Xv - XV @ V.T)).reshape(R, C, -1)
        dw = np.matmul(Bv, dX.swapaxes(1, 2))
        dB = np.matmul(wa, dX) * scale[None, None, :]
        dM = np.zeros((R, B, ORBITALS, ORBITALS))
        dM[:, :, rows, cols] = dB
        dM[:, :, cols, rows] = dM[:, :, rows, cols]
        dM[:, :, diag, diag] *= 2.0
        du = np.matmul(dM, u[:, :, :, None])[:, :, :, 0]
        dur = (du - np.sum(du * u, axis=2, keepdims=True) * u) / nrm
        return loss, np.concatenate([dur.ravel(), dw.ravel()])

    # 1. Initial continuous L-BFGS-B
    h2i_cur = np.sum(w_cur, axis=1)
    res0 = minimize(
        cont_obj,
        np.concatenate([U_cur.ravel(), w_cur.ravel()]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": u_maxiter},
    )
    U_cur = res0.x[: R * B * ORBITALS].reshape(R, B, ORBITALS)
    U_cur /= np.linalg.norm(U_cur, axis=2, keepdims=True)
    w_cur = res0.x[R * B * ORBITALS :].reshape(R, B, C)
    h2i_cur = np.sum(w_cur, axis=1)
    eval_stage("init_cont", U_cur, w_cur, h2i_cur)

    # 2. Alternating STE: quantize U -> refit w -> refit U
    scale_ang = float(1 << (brot - 1))
    for it in range(ste_iters):
        words_2b = quantize_vectors_on_tree(U_cur.reshape(R * B, ORBITALS), edges, brot)
        u_dec = reconstruct_u_vectors(words_2b / scale_ang, edges).reshape(R, B, ORBITALS)
        Bv_dec = (u_dec[:, :, rows] * u_dec[:, :, cols]) * scale[None, None, :]

        def w_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            wa = x.reshape(R, B, C)
            Xv = np.matmul(wa.swapaxes(1, 2), Bv_dec).reshape(rc, -1)
            G = Xv @ Xv.T
            XV = Xv @ V
            loss = float(np.sum(G * G) - 2.0 * np.sum(XV * XV) + V_norm2)
            dX = (4.0 * (G @ Xv - XV @ V.T)).reshape(R, C, -1)
            dw = np.matmul(Bv_dec, dX.swapaxes(1, 2))
            return loss, dw.ravel()

        res_w = minimize(w_obj, w_cur.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": w_maxiter})
        w_cur = res_w.x.reshape(R, B, C)
        h2i_cur = np.sum(w_cur, axis=1)
        last = eval_stage(f"ste_{it}", U_cur, w_cur, h2i_cur)
        if it < ste_iters - 1:
            res_u = minimize(
                cont_obj,
                np.concatenate([u_dec.ravel(), w_cur.ravel()]),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": u_maxiter},
            )
            U_cur = res_u.x[: R * B * ORBITALS].reshape(R, B, ORBITALS)
            U_cur /= np.linalg.norm(U_cur, axis=2, keepdims=True)
            w_cur = res_u.x[R * B * ORBITALS :].reshape(R, B, C)

    # 3. Final H2_I SOS optimization
    words_2b = quantize_vectors_on_tree(U_cur.reshape(R * B, ORBITALS), edges, brot)
    u_dec = reconstruct_u_vectors(words_2b / scale_ang, edges).reshape(R, B, ORBITALS)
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

    res_h = minimize(h2i_obj, h2i_cur.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    h2i_opt = res_h.x.reshape(R, C)
    final = eval_stage("final_h2i", U_cur, w_cur, h2i_opt)
    final["passed_margins"] = _passes_margins(final["metrics"])
    final["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--out-dir", default="data/dfthcsos_v2")
    parser.add_argument("--R", type=int, default=8)
    parser.add_argument("--B", type=int, default=143)
    parser.add_argument("--C", type=int, default=62)
    parser.add_argument("--brot", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--ste-iters", type=int, default=3)
    parser.add_argument("--u-maxiter", type=int, default=40)
    parser.add_argument("--w-maxiter", type=int, default=60)
    args = parser.parse_args()

    if args.scan_only:
        candidates = [(8, 143, 62, 8, 6), (8, 143, 62, 8, 5), (8, 140, 60, 8, 6)]
        report = sorted([analytical_cost(*c) for c in candidates], key=lambda r: r["score_est"])
        print(json.dumps({"top_candidates": report}, indent=2))
        return 0

    sur = DFTHCSurrogate.load()
    base_npz = REPO_ROOT / "data" / "raw" / "sample_submission" / "dfthcsos" / "submission.npz"
    with np.load(base_npz, allow_pickle=False) as d:
        base_params = {k: np.array(d[k]) for k in d.files}

    res = _optimize_compressed(
        sur, base_params, args.R, args.B, args.C, args.brot, args.batch_size,
        ste_iters=args.ste_iters, u_maxiter=args.u_maxiter, w_maxiter=args.w_maxiter,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "submission.npz", **res["params"])

    if not res["passed_margins"]:
        print("MARGINS NOT MET:", json.dumps(res["metrics"], indent=2))
        return 2

    comp = compile_angle_k_roam(
        res["params"]["angle_words"],
        brot=args.brot,
        batch_size=args.batch_size,
        k_full=2,
        k_tail=4,
        k2_fixup=32,
        out_dir=out_dir,
    )
    ver = verify_angle_k_dir(out_dir, res["params"]["angle_words"], brot=args.brot, batch_size=args.batch_size)
    print(json.dumps({"metrics": res["metrics"], "compile": comp, "verify": ver}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
