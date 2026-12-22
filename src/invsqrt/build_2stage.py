"""2-stage (c0 then -(c1*delta - c2*delta^2)) + bias-compensated HMR invsqrt compiler.

Exploits phase additivity without repeating chunked QROMs or expanding delta^2:
  - Stage A (c0 only, zero chunking):
      init_lookup(c0) -> phase(+2^(s-10) * c0) -> del_lookup(c0)   [HMR]
      (c0 is completely freed before Stage B begins!)
  - Stage B (-(c1*delta - c2*delta^2) only):
      init_lookup(c1, c2) -> c1 -= T(c2*delta) -> del_lookup(c2)
      -> acc := T(c1*delta)   [only ~19-20 bits, NOT 28!]
      -> phase(-2^(s-10) * acc)
      -> uncompute acc, re-load c2, uncompute c1, del_lookup(c1, c2)

Also supports two phasing modes for side-by-side comparison:
  - "barrel":  +10Q overflow buffer y_hi + 4-stage controlled rotate (~302 Toff/pass)
  - "target1": zero-buffer 1-qubit target t phasing using unary-decoded s flags
               (for each output weight p, XOR t over u[s0] & bit, Z_POW(t), uncompute t).

Deterministic row-by-row floor-truncation bias is compensated directly into c0 (and c1)
offline (0 extra qubits, 0 extra Toffolis).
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
from src.invsqrt.build_poly import (  # noqa: E402
    _add_or_sub,
    _ctrl_cuccaro_iadd,
    _ctrl_cuccaro_isub,
    _normalize_binary,
)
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
    if mode == "ctrl_cuccaro":
        idxs = [i for _, i in terms]
        low = min(idxs)
        high = max(idxs)
        if len(idxs) == high - low + 1:
            ordered = [q for q, _ in sorted(terms, key=lambda pair: pair[1])]
            src_arr = km.array(ordered)
            if subtract:
                _ctrl_cuccaro_isub(bld, control, src_arr, target[low:], extra_clean=scratch)
            else:
                _ctrl_cuccaro_iadd(bld, control, src_arr, target[low:], extra_clean=scratch)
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
        mode="cuccaro" if mode == "ctrl_cuccaro" else mode,
        extra_clean=scratch[width:],
    )
    bld.del_and(control, sources, products)


def _packed_table(
    cfg: PolyConfig,
    tbl: np.ndarray,
    cols: list[int],
    widths: list[int],
) -> list[int]:
    b = cfg.seg_bits
    full_k = 1 << (2 + b)
    seg_offset = 1 << b
    offsets = []
    cur = 0
    for w in widths:
        offsets.append(cur)
        cur += w
    out = [0] * full_k
    for idx in range(cfg.num_segments):
        val = 0
        for col, off in zip(cols, offsets):
            val |= int(tbl[idx, col]) << off
        out[seg_offset + idx] = val
    return out


def _phase_reg(
    bld: km.CircuitBuilder,
    reg: km.array,
    s: km.array,
    F_at_s0: int,
    *,
    sign: int = 1,
    phase_mode: str = "barrel",
    n_p: int = 10,
) -> None:
    """Apply exp(2 pi i * sign * 2^s * val(reg) / 2^F_at_s0) and restore reg."""
    w = len(reg)
    if phase_mode == "barrel":
        max_useful = max(w, F_at_s0)
        n_hi = max(0, min(n_p, max_useful - w))
        if n_hi > 0:
            y_hi = bld.alloc_qubits(n_hi)
            v = km.array([*reg, *y_hi])
        else:
            y_hi = None
            v = reg
        for j in range(4):
            bld.left_rotate(v, 1 << j, control=s[j])
        for i, q in enumerate(v):
            exp = i - F_at_s0
            if exp >= 0:
                continue
            bld.z_pow(q, Fraction(sign, 1 << (-exp - 1)))
        for j in reversed(range(4)):
            bld.right_rotate(v, 1 << j, control=s[j])
        if y_hi is not None:
            bld.free(y_hi)
    elif phase_mode == "target1":
        # Zero-y_hi 1-qubit target phasing using unary-decoded s in [0..n_p].
        t = bld.alloc_qubits(1)[0]
        # Unary iteration over s (4 bits -> 11 active leaves 0..10).
        u_len = n_p + 1
        # Collect pairs per output fractional weight p in [1..F_at_s0]:
        #   bit k of reg shifted by s0 lands at weight 2^(k + s0 - F_at_s0) = 2^-p
        #   iff k = F_at_s0 - p - s0.
        weight_terms: dict[int, list[tuple[int, int]]] = {}
        for s0 in range(u_len):
            for k in range(w):
                p = F_at_s0 - (k + s0)
                if p >= 1:
                    weight_terms.setdefault(p, []).append((s0, k))
        # Use kickmix unary_iteration to build a single clean parity? No, store u[0..n_p]
        # temporarily? Even leaner: iterate p inside unary_iteration? No, then Z_POW runs
        # 11x! Instead decode u[0..n_p] once (10 Toffolis, 11Q).
        u = bld.alloc_qubits(u_len)
        for s0 in range(u_len):
            # Flip u[s0] iff s == s0 (simple X-mask + MCX on 4 qubits = ~22 Toff total)
            zeros = [s[j] for j in range(4) if not ((s0 >> j) & 1)]
            if zeros:
                bld.x(km.array(zeros))
            bld.multi_controlled_x(s, u[s0])
            if zeros:
                bld.x(km.array(zeros))
        for p in sorted(weight_terms.keys()):
            pairs = weight_terms[p]
            # XOR mutually exclusive u[s0] & reg[k] into t
            for s0, k in pairs:
                bld.ccx(u[s0], reg[k], t)
            bld.z_pow(t, Fraction(sign, 1 << (p - 1)))
            for s0, k in reversed(pairs):
                bld.ccx(u[s0], reg[k], t)
        for s0 in reversed(range(u_len)):
            zeros = [s[j] for j in range(4) if not ((s0 >> j) & 1)]
            if zeros:
                bld.x(km.array(zeros))
            bld.multi_controlled_x(s, u[s0])
            if zeros:
                bld.x(km.array(zeros))
        bld.free(u)
        bld.free(t)
    else:
        raise ValueError(f"Unknown phase_mode: {phase_mode}")


def _build_bias_table(
    cfg: PolyConfig,
    bias_c0: int = 0,
    bias_c1: int = 0,
) -> tuple[np.ndarray, int]:
    """Build table with offline integer bias_c0/bias_c1 applied."""
    tbl = build_table(cfg).copy()
    tbl[:, 0] = np.clip(tbl[:, 0] + bias_c0, 0, (1 << cfg.coef_bits[0]) - 1)
    if cfg.degree >= 1 and bias_c1:
        tbl[:, 1] = np.maximum(0, tbl[:, 1] + bias_c1)
    return tbl, cfg.coef_bits[0]


def _eval_2stage_exact(
    cfg: PolyConfig,
    tbl: np.ndarray,
    *,
    n_p: int = 10,
) -> dict[str, Any]:
    """Exact row-by-row quantum model of 2-stage evaluation over ALL 3,133,452 inputs."""
    width = 2 * n_p + 2
    b = cfg.seg_bits
    wc = cfg.coef_bits
    del_b = cfg.delta_bits
    F0 = wc[0]
    F_s0 = F0 + n_p

    max_x = 3 * (2**n_p - 2) ** 2
    xs = np.arange(1, max_x + 1, dtype=np.uint64)
    xs64 = xs.astype(np.int64)
    s = (width - (np.floor(np.log2(xs64)).astype(np.int64) + 1)) // 2
    x_norm = xs64 << (2 * s)
    shift_seg = (width - 2) - b
    seg = (x_norm >> shift_seg) - (1 << b)
    rem = x_norm & ((1 << shift_seg) - 1)
    delta = rem >> (shift_seg - del_b) if shift_seg > del_b else rem << (del_b - shift_seg)

    # Step 1: r1 = c1 - row_trunc(c2 * delta)
    sh1 = (wc[2] + b + del_b) - wc[1]
    r1 = tbl[seg, 1].copy()
    c2 = tbl[seg, 2]
    for m in range(1, del_b + 1):
        dbit = (delta >> (del_b - m)) & 1
        rsh = sh1 - (del_b - m)
        term = (c2 >> rsh) if rsh >= 0 else (c2 << (-rsh))
        r1 -= dbit * term

    # Step 2: acc = row_trunc(r1 * delta) in units of 2^-F0
    sh0 = (wc[1] + b + del_b) - F0
    acc = np.zeros_like(xs64)
    for m in range(1, del_b + 1):
        dbit = (delta >> (del_b - m)) & 1
        rsh = sh0 - (del_b - m)
        term = (r1 >> rsh) if rsh >= 0 else (r1 << (-rsh))
        acc += dbit * term

    y_sh = (tbl[seg, 0] - acc) << s
    sq = np.sqrt(xs.astype(np.float64))
    signed_err = (y_sh.astype(np.float64) * (2.0**(-F_s0)) * sq - 1.0) / (2.0**(-24))
    abs_err = np.abs(signed_err)
    wi = int(np.argmax(abs_err))
    return {
        "max_signed_min": float(signed_err.min()),
        "max_signed_max": float(signed_err.max()),
        "worst_err_over_tol": float(abs_err[wi]),
        "worst_x": int(xs[wi]),
        "w_acc": max(1, int(acc.max()).bit_length()),
    }


def build_invsqrt_2stage_circuit(
    cfg: PolyConfig | None = None,
    *,
    bias_c0: int = 0,
    bias_c1: int = 0,
    mode: str = "cuccaro",
    phase_mode: str = "barrel",
    n_p: int = 10,
) -> tuple[km.Circuit, dict[str, Any]]:
    """Build 2-stage (c0 then -(c1*delta - c2*delta^2)) invsqrt circuit."""
    if cfg is None:
        cfg = PolyConfig(degree=2, seg_bits=7, delta_bits=13, coef_bits=(28, 22, 15))
    tbl, _ = _build_bias_table(cfg, bias_c0=bias_c0, bias_c1=bias_c1)
    model = _eval_2stage_exact(cfg, tbl, n_p=n_p)

    width = 2 * n_p + 2
    b = cfg.seg_bits
    wc = cfg.coef_bits
    del_b = cfg.delta_bits
    F0 = wc[0]
    F_s0 = F0 + n_p
    max_bits = [int(tbl[:, j].max()).bit_length() for j in range(3)]
    w0, w1, w2 = max_bits
    w_acc = model["w_acc"]

    shift_seg = (width - 2) - b
    t0 = _packed_table(cfg, tbl, [0], [w0])
    t12 = _packed_table(cfg, tbl, [1, 2], [w1, w2])
    t2 = _packed_table(cfg, tbl, [2], [w2])

    bld = km.CircuitBuilder()
    x = bld.create_quantum_register(width, "x")
    s = bld.alloc_qubits(4)
    seg_addr = x[shift_seg:width]
    delta_qubits = [x[shift_seg - m] for m in range(1, del_b + 1)]

    # 1. Normalize x in place
    _normalize_binary(bld, False, x, s)

    # 2. Stage A: c0 only (+2^(s-10) * c0)
    c0 = bld.alloc_qubits(w0)
    bld.init_lookup(table=t0, address=seg_addr, target=c0)
    _phase_reg(bld, c0, s, F_s0, sign=1, phase_mode=phase_mode, n_p=n_p)
    bld.del_lookup(table=t0, address=seg_addr, target=c0)
    bld.free(c0)

    # 3. Stage B: -(c1*delta - c2*delta^2) only (c0 is completely freed!)
    c1 = bld.alloc_qubits(w1)
    c2 = bld.alloc_qubits(w2)
    bld.init_lookup(table=t12, address=seg_addr, target=km.array([*c1, *c2]))

    # r1 = c1 - T(c2 * delta)
    sh1 = (wc[2] + b + del_b) - wc[1]
    scr1 = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(w2)
    for m in range(1, del_b + 1):
        pos = del_b - m
        terms = [(c2[k], k + pos - sh1) for k in range(w2) if 0 <= k + pos - sh1 < w1]
        _add_row_pool(bld, delta_qubits[m - 1], terms, c1, scr1, subtract=True, mode=mode)
    if mode != "ctrl_cuccaro":
        bld.free(scr1)

    # Free c2 via HMR del_lookup BEFORE allocating acc!
    bld.del_lookup(table=t2, address=seg_addr, target=c2)
    bld.free(c2)

    # acc = T(r1 * delta) (only w_acc ~ 19-20 bits!)
    sh0 = (wc[1] + b + del_b) - F0
    acc = bld.alloc_qubits(w_acc)
    scr0 = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(w_acc)
    for m in range(1, del_b + 1):
        pos = del_b - m
        terms = [(c1[k], k + pos - sh0) for k in range(w1) if 0 <= k + pos - sh0 < w_acc]
        _add_row_pool(bld, delta_qubits[m - 1], terms, acc, scr0, subtract=False, mode=mode)
    if mode != "ctrl_cuccaro":
        bld.free(scr0)

    # Phase acc negatively (-2^(s-10) * acc)
    _phase_reg(bld, acc, s, F_s0, sign=-1, phase_mode=phase_mode, n_p=n_p)

    # Uncompute acc
    scr0 = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(w_acc)
    for m in reversed(range(1, del_b + 1)):
        pos = del_b - m
        terms = [(c1[k], k + pos - sh0) for k in range(w1) if 0 <= k + pos - sh0 < w_acc]
        _add_row_pool(bld, delta_qubits[m - 1], terms, acc, scr0, subtract=True, mode=mode)
    if mode != "ctrl_cuccaro":
        bld.free(scr0)
    bld.free(acc)

    # Re-load c2, uncompute r1, del_lookup (c1, c2)
    c2 = bld.alloc_qubits(w2)
    bld.init_lookup(table=t2, address=seg_addr, target=c2)
    scr1 = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(w2)
    for m in reversed(range(1, del_b + 1)):
        pos = del_b - m
        terms = [(c2[k], k + pos - sh1) for k in range(w2) if 0 <= k + pos - sh1 < w1]
        _add_row_pool(bld, delta_qubits[m - 1], terms, c1, scr1, subtract=False, mode=mode)
    if mode != "ctrl_cuccaro":
        bld.free(scr1)
    bld.del_lookup(table=t12, address=seg_addr, target=km.array([*c1, *c2]))
    bld.free(c2)
    bld.free(c1)

    # 4. Un-normalize
    _normalize_binary(bld, True, x, s)
    bld.free(s)

    circuit = bld.finish_circuit()
    stats = circuit.operation_statistics()
    meta = {
        "mode": mode,
        "phase_mode": phase_mode,
        "bias_c0": bias_c0,
        "bias_c1": bias_c1,
        "params": {
            "seg_bits": b,
            "num_segments": cfg.num_segments,
            "delta_bits": del_b,
            "coef_bits": list(wc),
            "table_max_bits": max_bits,
            "w_acc": w_acc,
            "F_s0": F_s0,
        },
        "full_domain_exact": model,
        "num_qubits": int(circuit.num_qubits),
        "static_toffoli": int(stats.num_toffoli_like),
        "static_t": int(stats.num_t_like),
        "num_rot": int(stats.num_z_pow(min_clifford_hierarchy_level=4)),
    }
    return circuit, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("best",), default=None, help="Use verified best preset (d2b6_29_22_15 + passes + fuzz).")
    parser.add_argument("--out", default="data/invsqrt_2stage.kmb")
    parser.add_argument("--seg-bits", type=int, default=7)
    parser.add_argument("--delta-bits", type=int, default=13)
    parser.add_argument("--coef-bits", default="28,22,15")
    parser.add_argument("--bias-c0", type=int, default=0)
    parser.add_argument("--bias-c1", type=int, default=0)
    parser.add_argument("--mode", choices=("cuccaro", "gidney"), default="cuccaro")
    parser.add_argument("--phase-mode", choices=("barrel", "target1"), default="barrel")
    parser.add_argument("--optimize-passes", action="store_true")
    parser.add_argument("--verify-proxy", action="store_true")
    args = parser.parse_args()

    if args.preset == "best":
        args.seg_bits = 6
        args.delta_bits = 14
        args.coef_bits = "29,22,15"
        args.bias_c0 = 0
        args.bias_c1 = 0
        args.mode = "cuccaro"
        args.phase_mode = "barrel"
        args.optimize_passes = True

    wc = tuple(int(v) for v in args.coef_bits.split(","))
    cfg = PolyConfig(degree=2, seg_bits=args.seg_bits, delta_bits=args.delta_bits, coef_bits=wc)
    t0 = time.perf_counter()
    circuit, meta = build_invsqrt_2stage_circuit(
        cfg,
        bias_c0=args.bias_c0,
        bias_c1=args.bias_c1,
        mode=args.mode,
        phase_mode=args.phase_mode,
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
