"""Optimized low-Q*T_eq 1-step Newton-Raphson invsqrt compiler (Milestone 4D).

Exploits the modular residual identity for 1-step NR:
  y_0(a, delta) = a_0(a) - a_1(a) * delta          (linear QROM, K = 96 for b = 5, 15 bits)
  sq            = T(y_0^2)                          (26 fractional bits)
  r_pos         = (offset + 2^wr - T(M * sq)) mod 2^(rmax_b + 1)
                                                    (ONLY 15-16 UNSIGNED bits! Upper bits wrap FREE!)
  corr          = T(y_0 * r_pos / 2)                (ONLY 15-16 bits!)
  y_1           = alpha * y_0 + corr / 2^wc         (where alpha = 1 - offset / 2^(wr + 1))

Key savings vs. baseline nr_reference_circuit.py (260Q, 7,987 T_eq, 2.077M):
  1. 4-qubit binary normalization (vs 10-qubit unary flags).
  2. Linear y_0 with K = 96 (126 Toffolis QROM, 15-bit y_0 vs 17-bit cubic Horner).
  3. Modular unsigned residual r_pos discards all 11-12 known top bits of 1 - M*y_0^2
     for FREE (15 bits instead of 28+2 bits).
  4. Exact constant scaling `alpha` folded directly into the Z_POW angles on y_0
     (0 extra qubits, 0 extra Toffolis!).
  5. Separate barrel-shift phase kickback on y_0 (15Q) and corr (15Q) — never allocates
     a 40Q full-width y_1 register!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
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

from src.compiler.ir import KickmixIR  # noqa: E402
from src.compiler.passes import compact_qubits, differential_fuzz_check, peephole_cancel  # noqa: E402
from src.invsqrt.build_poly import _add_or_sub, _normalize_binary  # noqa: E402
from src.invsqrt.fast_proxy import run_fast_proxy  # noqa: E402
from src.invsqrt.poly_design import PolyConfig, build_table  # noqa: E402


def _add_row_pool(
    bld: km.CircuitBuilder,
    control: km.q,
    terms: list[tuple[km.q, int]],
    target: km.array,
    scratch: km.array,
    *,
    subtract: bool,
    mode: str,
) -> None:
    if not terms:
        return
    sources = km.array([q for q, _ in terms])
    idxs = [i for _, i in terms]
    low = min(idxs)
    high = max(idxs)
    products = km.array([scratch[i - low] for i in idxs])
    width = high - low + 1
    bld.init_and(control, sources, products)
    _add_or_sub(
        bld,
        scratch[:width],
        target[low:],
        subtract=subtract,
        mode=mode,
        extra_clean=scratch[width:],
    )
    bld.del_and(control, sources, products)


def _packed_linear_table(
    cfg: PolyConfig,
    tbl: np.ndarray,
    w0: int,
    w1: int,
) -> tuple[list[int], list[int]]:
    """Return (packed_a01_table, padded_a1_table) indexed directly by x_norm[20-b:22]."""
    b = cfg.seg_bits
    full_k = 1 << (2 + b)
    seg_offset = 1 << b
    t01 = [0] * full_k
    t1 = [0] * full_k
    for idx in range(cfg.num_segments):
        a0 = int(tbl[idx, 0])
        a1 = int(tbl[idx, 1])
        t01[seg_offset + idx] = a0 | (a1 << w0)
        t1[seg_offset + idx] = a1
    return t01, t1


def _phase_scaled_register(
    bld: km.CircuitBuilder,
    reg: km.array,
    s: km.array,
    F_at_s0: int,
    *,
    scale: Fraction = Fraction(1),
    n_p: int = 10,
) -> None:
    """Apply exp(2 pi i * scale * 2^s * val(reg) / 2^F_at_s0) and restore reg."""
    w = len(reg)
    # Overflow buffer of n_p bits (all bits shifted up by s <= n_p).
    y_hi = bld.alloc_qubits(n_p)
    v = km.array([*reg, *y_hi])
    for j in range(4):
        bld.left_rotate(v, 1 << j, control=s[j])
    for i, q in enumerate(v):
        exp = i - F_at_s0
        if exp >= 0:
            # For scale == 1, integer turns are identity. For scale != 1, keep exact fraction!
            if scale == 1:
                continue
            half_turns = (scale * (1 << (exp + 1))) % 2
        else:
            half_turns = (scale / (1 << (-exp - 1))) % 2
        if half_turns != 0:
            bld.z_pow(q, half_turns)
    for j in reversed(range(4)):
        bld.right_rotate(v, 1 << j, control=s[j])
    bld.free(y_hi)


def _compute_y0(
    bld: km.CircuitBuilder,
    cfg: PolyConfig,
    t01: list[int],
    t1: list[int],
    seg_addr: km.array,
    delta_qubits: list[km.q],
    y0: km.array,
    w1: int,
    *,
    mode: str,
    inverse: bool,
) -> None:
    b = cfg.seg_bits
    wy = cfg.coef_bits[0]
    sh = (cfg.coef_bits[1] + b + cfg.delta_bits) - wy
    a1 = bld.alloc_qubits(w1)

    if not inverse:
        bld.init_lookup(table=t01, address=seg_addr, target=km.array([*y0, *a1]))
        scr = bld.alloc_qubits(w1)
        for m in range(1, cfg.delta_bits + 1):
            pos = cfg.delta_bits - m
            terms = [(a1[k], k + pos - sh) for k in range(w1) if 0 <= k + pos - sh < wy]
            _add_row_pool(bld, delta_qubits[m - 1], terms, y0, scr, subtract=True, mode=mode)
        bld.free(scr)
        bld.del_lookup(table=t1, address=seg_addr, target=a1)
    else:
        bld.init_lookup(table=t1, address=seg_addr, target=a1)
        scr = bld.alloc_qubits(w1)
        for m in reversed(range(1, cfg.delta_bits + 1)):
            pos = cfg.delta_bits - m
            terms = [(a1[k], k + pos - sh) for k in range(w1) if 0 <= k + pos - sh < wy]
            _add_row_pool(bld, delta_qubits[m - 1], terms, y0, scr, subtract=False, mode=mode)
        bld.free(scr)
        bld.del_lookup(table=t01, address=seg_addr, target=km.array([*y0, *a1]))

    bld.free(a1)


def _compute_sq(
    bld: km.CircuitBuilder,
    y0: km.array,
    sq: km.array,
    *,
    mode: str,
    inverse: bool,
) -> None:
    """sq := T(y0^2) (or uncompute): diagonal bits by CX, cross terms doubled."""
    wy, wsq = len(y0), len(sq)
    y = {k: y0[wy - k] for k in range(1, wy + 1)}  # bit of weight 2^-k
    diag = [k for k in range(1, wy + 1) if 2 * k <= wsq]
    ctls = km.array([y[k] for k in diag])
    tgts = km.array([sq[wsq - 2 * k] for k in diag])

    if not inverse:
        bld.cx(ctls, tgts)
        scr = bld.alloc_qubits(wsq)
        for k in range(1, wy + 1):
            terms = [(y[l], wsq - (k + l - 1)) for l in range(k + 1, wy + 1) if k + l - 1 <= wsq]
            if terms:
                _add_row_pool(bld, y[k], terms, sq, scr, subtract=False, mode=mode)
        bld.free(scr)
    else:
        scr = bld.alloc_qubits(wsq)
        for k in reversed(range(1, wy + 1)):
            terms = [(y[l], wsq - (k + l - 1)) for l in range(k + 1, wy + 1) if k + l - 1 <= wsq]
            if terms:
                _add_row_pool(bld, y[k], terms, sq, scr, subtract=True, mode=mode)
        bld.free(scr)
        bld.cx(ctls, tgts)


def _compute_r_pos(
    bld: km.CircuitBuilder,
    x_norm: km.array,
    sq: km.array,
    r_pos: km.array,
    wr: int,
    offset: int,
    *,
    mode: str,
    inverse: bool,
) -> None:
    """r_pos := (offset + 2^wr - T(M * sq)) mod 2^len(r_pos), where M = x_norm / 2^20."""
    width = len(x_norm)
    wsq = len(sq)
    w_r = len(r_pos)
    sh_z = (width - 2) + wsq - wr  # 20 + wsq - wr
    init_val = offset & ((1 << w_r) - 1)

    if not inverse:
        bld.gf2_iadd(init_val, target=r_pos)
        scr = bld.alloc_qubits(w_r)
        for i in range(width):
            terms = []
            for j in range(wsq):
                t_idx = i + j - sh_z
                if 0 <= t_idx < w_r:
                    terms.append((sq[j], t_idx))
            if terms:
                _add_row_pool(bld, x_norm[i], terms, r_pos, scr, subtract=True, mode=mode)
        bld.free(scr)
    else:
        scr = bld.alloc_qubits(w_r)
        for i in reversed(range(width)):
            terms = []
            for j in range(wsq):
                t_idx = i + j - sh_z
                if 0 <= t_idx < w_r:
                    terms.append((sq[j], t_idx))
            if terms:
                _add_row_pool(bld, x_norm[i], terms, r_pos, scr, subtract=False, mode=mode)
        bld.free(scr)
        bld.gf2_iadd(init_val, target=r_pos)


def _compute_corr(
    bld: km.CircuitBuilder,
    y0: km.array,
    r_pos: km.array,
    corr: km.array,
    wy: int,
    wr: int,
    wc: int,
    *,
    mode: str,
    inverse: bool,
) -> None:
    """corr := T(y0 * r_pos / 2^(wy + wr + 1 - wc))."""
    sh_c = wy + wr + 1 - wc
    w_r = len(r_pos)
    w_c = len(corr)
    scr = bld.alloc_qubits(w_c)

    indices = list(range(wy))
    if inverse:
        indices = list(reversed(indices))
    for i in indices:
        terms = []
        for j in range(w_r):
            t_idx = i + j - sh_c
            if 0 <= t_idx < w_c:
                terms.append((r_pos[j], t_idx))
        if terms:
            _add_row_pool(bld, y0[i], terms, corr, scr, subtract=inverse, mode=mode)
    bld.free(scr)


def build_invsqrt_opt_circuit(
    *,
    seg_bits: int = 5,
    delta_bits: int = 9,
    wy: int = 15,
    wsq: int = 26,
    wr: int = 26,
    wc: int = 27,
    mode: str = "cuccaro",
    n_p: int = 10,
) -> tuple[km.Circuit, dict[str, Any]]:
    """Build modular-residual 1-step NR invsqrt circuit."""
    width = 2 * n_p + 2
    cfg = PolyConfig(degree=1, seg_bits=seg_bits, delta_bits=delta_bits, coef_bits=(wy, wy - 1))
    tbl = build_table(cfg)
    w0 = int(tbl[:, 0].max()).bit_length()
    w1 = int(tbl[:, 1].max()).bit_length()
    if w0 > wy:
        # Clamp rare m=1 rounding to 2^wy - 1 so y0 fits cleanly in wy bits
        tbl[:, 0] = np.minimum(tbl[:, 0], (1 << wy) - 1)
        w0 = wy

    # Compute exact r_pos bounds across ALL 3,133,452 inputs
    max_x = 3 * (2**n_p - 2) ** 2
    xs64 = np.arange(1, max_x + 1, dtype=np.int64)
    s_arr = (width - (np.floor(np.log2(xs64)).astype(np.int64) + 1)) // 2
    x_norm_arr = xs64 << (2 * s_arr)
    shift_seg = (width - 2) - seg_bits
    seg_arr = (x_norm_arr >> shift_seg) - (1 << seg_bits)
    rem_arr = x_norm_arr & ((1 << shift_seg) - 1)
    delta_arr = rem_arr >> (shift_seg - delta_bits)
    sh_y = (cfg.coef_bits[1] + seg_bits + delta_bits) - wy
    y0_arr = tbl[seg_arr, 0] - ((tbl[seg_arr, 1] * delta_arr) >> sh_y)
    sq_arr = (y0_arr * y0_arr) >> (2 * wy - wsq)
    z_arr = (x_norm_arr * sq_arr) >> (20 + wsq - wr)
    r_signed = (1 << wr) - z_arr
    r_abs_max = int(np.abs(r_signed).max())
    # Choose offset = next power of 2 strictly larger than |r_signed| (plus tiny row-trunc headroom)
    offset = 1 << (r_abs_max.bit_length() + 1)
    w_r = (2 * offset).bit_length() - 1  # r_pos in [0, 2 * offset)
    sh_c = wy + wr + 1 - wc
    corr_max = int(((y0_arr * (offset + r_signed)) >> sh_c).max())
    w_c = max(1, corr_max.bit_length())
    # Exact scaling factor folded into y0's Z_POW angles:
    #   alpha = 1 - offset / 2^(wr + 1)
    alpha = Fraction(1) - Fraction(offset, 1 << (wr + 1))

    t01, t1 = _packed_linear_table(cfg, tbl, wy, w1)

    bld = km.CircuitBuilder()
    x = bld.create_quantum_register(width, "x")
    s = bld.alloc_qubits(4)
    seg_addr = x[shift_seg:width]
    delta_qubits = [x[shift_seg - m] for m in range(1, delta_bits + 1)]

    # 1. Normalize x in place
    _normalize_binary(bld, False, x, s)

    # 2. Compute linear y0 (wy qubits)
    y0 = bld.alloc_qubits(wy)
    _compute_y0(bld, cfg, t01, t1, seg_addr, delta_qubits, y0, w1, mode=mode, inverse=False)

    # 3. Compute sq = T(y0^2) (wsq qubits)
    sq = bld.alloc_qubits(wsq)
    _compute_sq(bld, y0, sq, mode=mode, inverse=False)

    # 4. Compute modular unsigned residual r_pos (w_r qubits)
    r_pos = bld.alloc_qubits(w_r)
    _compute_r_pos(bld, x, sq, r_pos, wr, offset, mode=mode, inverse=False)

    # 5. Free sq immediately before computing corr!
    _compute_sq(bld, y0, sq, mode=mode, inverse=True)
    bld.free(sq)

    # 6. Compute corr = T(y0 * r_pos / 2^(wy + wr + 1 - wc)) (w_c qubits)
    corr = bld.alloc_qubits(w_c)
    _compute_corr(bld, y0, r_pos, corr, wy, wr, wc, mode=mode, inverse=False)

    # 7. Phase corr (+2^(s-10) * corr / 2^wc)
    _phase_scaled_register(bld, corr, s, wc + n_p, scale=Fraction(1), n_p=n_p)

    # 8. Uncompute corr and r_pos
    _compute_corr(bld, y0, r_pos, corr, wy, wr, wc, mode=mode, inverse=True)
    bld.free(corr)

    sq = bld.alloc_qubits(wsq)
    _compute_sq(bld, y0, sq, mode=mode, inverse=False)
    _compute_r_pos(bld, x, sq, r_pos, wr, offset, mode=mode, inverse=True)
    bld.free(r_pos)
    _compute_sq(bld, y0, sq, mode=mode, inverse=True)
    bld.free(sq)

    # 9. Phase scaled y0 (+alpha * 2^(s-10) * y0 / 2^wy)
    _phase_scaled_register(bld, y0, s, wy + n_p, scale=alpha, n_p=n_p)

    # 10. Uncompute y0 and normalization
    _compute_y0(bld, cfg, t01, t1, seg_addr, delta_qubits, y0, w1, mode=mode, inverse=True)
    bld.free(y0)
    _normalize_binary(bld, True, x, s)
    bld.free(s)

    circuit = bld.finish_circuit()
    stats = circuit.operation_statistics()
    meta = {
        "mode": mode,
        "params": {
            "seg_bits": seg_bits,
            "num_segments": cfg.num_segments,
            "delta_bits": delta_bits,
            "wy": wy,
            "w1": w1,
            "wsq": wsq,
            "wr": wr,
            "wc": wc,
            "w_r": w_r,
            "w_c": w_c,
            "offset": offset,
        },
        "num_qubits": int(circuit.num_qubits),
        "static_toffoli": int(stats.num_toffoli_like),
        "static_t": int(stats.num_t_like),
        "num_rot": int(stats.num_z_pow(min_clifford_hierarchy_level=4)),
    }
    return circuit, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/invsqrt_opt.kmb")
    parser.add_argument("--seg-bits", type=int, default=5)
    parser.add_argument("--delta-bits", type=int, default=9)
    parser.add_argument("--wy", type=int, default=15)
    parser.add_argument("--wsq", type=int, default=26)
    parser.add_argument("--wr", type=int, default=26)
    parser.add_argument("--wc", type=int, default=27)
    parser.add_argument("--mode", choices=("cuccaro", "gidney"), default="cuccaro")
    parser.add_argument("--optimize-passes", action="store_true")
    parser.add_argument("--verify-proxy", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    circuit, meta = build_invsqrt_opt_circuit(
        seg_bits=args.seg_bits,
        delta_bits=args.delta_bits,
        wy=args.wy,
        wsq=args.wsq,
        wr=args.wr,
        wc=args.wc,
        mode=args.mode,
    )
    if args.optimize_passes:
        ir0 = KickmixIR.from_kickmix_circuit(circuit)
        ir1 = compact_qubits(peephole_cancel(ir0))
        meta["fuzz"] = differential_fuzz_check(ir0, ir1, num_inputs=128)
        circuit = ir1.to_kickmix_circuit()
        meta["num_qubits_after_passes"] = int(circuit.num_qubits)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    circuit.to_file(str(out_path), format="kmb")
    meta["compile_sec"] = round(time.perf_counter() - t0, 3)
    meta["output_path"] = str(out_path)
    meta["file_bytes"] = out_path.stat().st_size

    if args.verify_proxy:
        meta["proxy"] = run_fast_proxy(circuit)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
