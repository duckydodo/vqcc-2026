"""Sub-60Q sequential additive-phase invsqrt circuit compiler (Benchmark I).

Exploits phase additivity:
  theta(s, a, delta) = 2^(s - 10) * (c_0(a) - c_1(a)*delta + c_2(a)*delta^2)  (mod 1)

Because diagonal phase gates commute and add mod 1 turn, c_0, c_1, and c_2 are
NEVER live simultaneously:
  - Term 0 (+2^(s-10) * c_0(a)):
      Chunk c_0 into `c0_chunks` slices; for each slice, init_lookup -> barrel-shift
      phase kickback -> del_lookup (HMR).
  - Term 1 (-2^(s-10) * c_1(a) * delta):
      Allocate tight accumulator `p1` (width = max_p1 bits). Chunk c_1 into `c1_chunks`
      slices; accumulate each slice * delta into p1 via truncated additions (with
      del_lookup freeing each c_1 slice before loading the next). Barrel-shift phase
      p1 negatively, then uncompute p1.
  - Term 2 (+2^(s-10) * c_2(a) * delta^2):
      Compute `delta_sq` (or accumulate c_2 * delta_i * delta_j for pairs with weight
      above truncation threshold!) into tight accumulator `p2` (width = max_p2 bits).
      Barrel-shift phase p2 positively, then uncompute p2.

Note on barrel-shift phase kickback:
  For any register `reg` whose bit 0 has fractional weight 2^(-F0) turns at s = 0,
  shifting `[*reg, *y_hi]` left by s (with `n_hi = max(0, min(n_p, F0 - len(reg) - 1))`
  or n_p) places bit i at fractional weight 2^(i - F0) turns. Negative phase for
  Term 1 simply negates the Z_POW angle!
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

from src.invsqrt.build_poly import _add_or_sub, _normalize_binary  # noqa: E402
from src.invsqrt.fast_proxy import run_fast_proxy  # noqa: E402
from src.invsqrt.poly_design import PolyConfig, build_table  # noqa: E402


def _padded_slice_table(
    cfg: PolyConfig,
    table: np.ndarray,
    col: int,
    lo_bit: int,
    hi_bit: int,
) -> list[int]:
    """Return size-2^(2+b) lookup table for bits [lo_bit, hi_bit) of column `col`."""
    b = cfg.seg_bits
    full_k = 1 << (2 + b)
    seg_offset = 1 << b
    mask = (1 << (hi_bit - lo_bit)) - 1
    out = [0] * full_k
    for idx in range(cfg.num_segments):
        out[seg_offset + idx] = (int(table[idx, col]) >> lo_bit) & mask
    return out


def _phase_shifted_register(
    bld: km.CircuitBuilder,
    reg: km.array,
    s: km.array,
    F_at_s0: int,
    *,
    sign: int = 1,
    n_p: int = 10,
) -> None:
    """Apply exp(2 pi i * sign * 2^s * val(reg) / 2^F_at_s0) and restore reg.

    Only allocates overflow qubits that can actually hold a sub-turn bit (exp < 0).
    """
    w = len(reg)
    # After shifting left by s <= n_p, bit i has exponent i - F_at_s0.
    # Bits with i >= F_at_s0 are integer turns (identity), so max useful index is F_at_s0 - 1.
    max_useful_len = max(w, F_at_s0)
    n_hi = max(0, min(n_p, max_useful_len - w))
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
        half_turns = Fraction(sign, 1 << (-exp - 1))
        bld.z_pow(q, half_turns)
    for j in reversed(range(4)):
        bld.right_rotate(v, 1 << j, control=s[j])

    if y_hi is not None:
        bld.free(y_hi)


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


def _term1_accum(
    bld: km.CircuitBuilder,
    cfg: PolyConfig,
    tbl: np.ndarray,
    seg_addr: km.array,
    delta_qubits: list[km.q],
    p1: km.array,
    *,
    c1_width: int,
    c1_chunks: int,
    F0: int,
    mode: str,
    inverse: bool,
) -> None:
    """Accumulate (or uncompute) p1 += floor(c1(seg) * delta / 2^sh1) in chunked passes."""
    b = cfg.seg_bits
    wc = cfg.coef_bits
    sh1 = (wc[1] + b + cfg.delta_bits) - F0
    w_p1 = len(p1)

    chunk_bounds = []
    step = (c1_width + c1_chunks - 1) // c1_chunks
    for lo in range(0, c1_width, step):
        hi = min(c1_width, lo + step)
        chunk_bounds.append((lo, hi))
    if inverse:
        chunk_bounds = list(reversed(chunk_bounds))

    for lo, hi in chunk_bounds:
        cw = hi - lo
        tbl_slice = _padded_slice_table(cfg, tbl, 1, lo, hi)
        c1_s = bld.alloc_qubits(cw)
        bld.init_lookup(table=tbl_slice, address=seg_addr, target=c1_s)
        scr = bld.alloc_qubits(cw)

        m_list = list(range(1, cfg.delta_bits + 1))
        if inverse:
            m_list = list(reversed(m_list))
        for m in m_list:
            delta_bit_pos = cfg.delta_bits - m
            terms = []
            for k in range(cw):
                bit_idx = lo + k
                t_idx = bit_idx + delta_bit_pos - sh1
                if 0 <= t_idx < w_p1:
                    terms.append((c1_s[k], t_idx))
            _add_row_pool(bld, delta_qubits[m - 1], terms, p1, scr, subtract=inverse, mode=mode)

        bld.free(scr)
        bld.del_lookup(table=tbl_slice, address=seg_addr, target=c1_s)
        bld.free(c1_s)


def _term2_accum(
    bld: km.CircuitBuilder,
    cfg: PolyConfig,
    tbl: np.ndarray,
    seg_addr: km.array,
    delta_qubits: list[km.q],
    p2: km.array,
    *,
    c2_width: int,
    F0: int,
    mode: str,
    inverse: bool,
) -> None:
    """Accumulate (or uncompute) p2 += floor(c2(seg) * delta^2 / 2^sh2).

    Uses delta^2 = sum_i delta_i 2^(2*pos_i) + sum_{i<j} (delta_i & delta_j) 2^(pos_i + pos_j + 1).
    Only pairs whose shifted product can reach bit 0 of p2 are emitted!
    """
    b = cfg.seg_bits
    wc = cfg.coef_bits
    sh2 = (wc[2] + 2 * (b + cfg.delta_bits)) - F0
    w_p2 = len(p2)

    tbl_c2 = _padded_slice_table(cfg, tbl, 2, 0, c2_width)
    c2 = bld.alloc_qubits(c2_width)
    bld.init_lookup(table=tbl_c2, address=seg_addr, target=c2)
    scr = bld.alloc_qubits(c2_width)

    # Diagonal terms: delta_m^2 = delta_m at bit weight 2 * (delta_bits - m)
    diag_items = []
    for m in range(1, cfg.delta_bits + 1):
        pos = cfg.delta_bits - m
        w_d = 2 * pos
        terms = []
        for k in range(c2_width):
            t_idx = k + w_d - sh2
            if 0 <= t_idx < w_p2:
                terms.append((c2[k], t_idx))
        if terms:
            diag_items.append((m, terms))

    # Cross terms: 2 * delta_m1 * delta_m2 at bit weight pos1 + pos2 + 1
    cross_items = []
    for m1 in range(1, cfg.delta_bits + 1):
        pos1 = cfg.delta_bits - m1
        for m2 in range(m1 + 1, cfg.delta_bits + 1):
            pos2 = cfg.delta_bits - m2
            w_d = pos1 + pos2 + 1
            terms = []
            for k in range(c2_width):
                t_idx = k + w_d - sh2
                if 0 <= t_idx < w_p2:
                    terms.append((c2[k], t_idx))
            if terms:
                cross_items.append((m1, m2, terms))

    if not inverse:
        for m, terms in diag_items:
            _add_row_pool(bld, delta_qubits[m - 1], terms, p2, scr, subtract=False, mode=mode)
        and_q = bld.alloc_qubits(1)[0]
        for m1, m2, terms in cross_items:
            bld.init_and(delta_qubits[m1 - 1], delta_qubits[m2 - 1], and_q)
            _add_row_pool(bld, and_q, terms, p2, scr, subtract=False, mode=mode)
            bld.del_and(delta_qubits[m1 - 1], delta_qubits[m2 - 1], and_q)
        bld.free(and_q)
    else:
        and_q = bld.alloc_qubits(1)[0]
        for m1, m2, terms in reversed(cross_items):
            bld.init_and(delta_qubits[m1 - 1], delta_qubits[m2 - 1], and_q)
            _add_row_pool(bld, and_q, terms, p2, scr, subtract=True, mode=mode)
            bld.del_and(delta_qubits[m1 - 1], delta_qubits[m2 - 1], and_q)
        bld.free(and_q)
        for m, terms in reversed(diag_items):
            _add_row_pool(bld, delta_qubits[m - 1], terms, p2, scr, subtract=True, mode=mode)

    bld.free(scr)
    bld.del_lookup(table=tbl_c2, address=seg_addr, target=c2)
    bld.free(c2)


def build_invsqrt_stream_circuit(
    cfg: PolyConfig | None = None,
    *,
    c0_chunks: int = 2,
    c1_chunks: int = 2,
    mode: str = "cuccaro",
    n_p: int = 10,
) -> tuple[km.Circuit, dict[str, Any]]:
    """Build sequential additive-phase quadratic invsqrt circuit."""
    if cfg is None:
        cfg = PolyConfig(degree=2, seg_bits=7, delta_bits=13, coef_bits=(28, 21, 14))
    if cfg.degree != 2:
        raise ValueError("build_stream currently supports degree=2.")

    tbl = build_table(cfg)
    width = 2 * n_p + 2  # 22
    b = cfg.seg_bits
    wc = cfg.coef_bits
    F0 = wc[0]
    F_s0 = F0 + n_p

    # Exact max widths over [1, max_x]
    max_bits = [int(tbl[:, j].max()).bit_length() for j in range(3)]
    max_x = 3 * (2**n_p - 2) ** 2
    xs64 = np.arange(1, max_x + 1, dtype=np.int64)
    s_arr = (width - (np.floor(np.log2(xs64)).astype(np.int64) + 1)) // 2
    x_norm = xs64 << (2 * s_arr)
    shift_seg = (width - 2) - b
    seg = (x_norm >> shift_seg) - (1 << b)
    rem = x_norm & ((1 << shift_seg) - 1)
    delta_int = rem >> (shift_seg - cfg.delta_bits) if shift_seg > cfg.delta_bits else rem << (cfg.delta_bits - shift_seg)

    sh1 = (wc[1] + b + cfg.delta_bits) - F0
    sh2 = (wc[2] + 2 * (b + cfg.delta_bits)) - F0
    max_p1_val = int(((tbl[seg, 1] * delta_int) >> sh1).max())
    max_p2_val = int(((tbl[seg, 2] * delta_int * delta_int) >> sh2).max())
    # Add 1-bit safety headroom? No, row-by-row floor <= exact floor!
    w_p1 = max(1, max_p1_val.bit_length())
    w_p2 = max(1, max_p2_val.bit_length())

    bld = km.CircuitBuilder()
    x = bld.create_quantum_register(width, "x")
    s = bld.alloc_qubits(4)

    seg_addr = x[shift_seg:width]
    delta_qubits = [x[shift_seg - m] for m in range(1, cfg.delta_bits + 1)]

    # 1. Normalize x in place
    _normalize_binary(bld, False, x, s)

    # 2. Term 0: +2^(s-10) * c0(a), chunked into `c0_chunks` slices
    c0_w = max_bits[0]
    step0 = (c0_w + c0_chunks - 1) // c0_chunks
    for lo in range(0, c0_w, step0):
        hi = min(c0_w, lo + step0)
        cw = hi - lo
        tbl_c0 = _padded_slice_table(cfg, tbl, 0, lo, hi)
        buf = bld.alloc_qubits(cw)
        bld.init_lookup(table=tbl_c0, address=seg_addr, target=buf)
        _phase_shifted_register(bld, buf, s, F_s0 - lo, sign=1, n_p=n_p)
        bld.del_lookup(table=tbl_c0, address=seg_addr, target=buf)
        bld.free(buf)

    # 3. Term 1: -2^(s-10) * c1(a) * delta
    p1 = bld.alloc_qubits(w_p1)
    _term1_accum(
        bld, cfg, tbl, seg_addr, delta_qubits, p1,
        c1_width=max_bits[1], c1_chunks=c1_chunks, F0=F0, mode=mode, inverse=False,
    )
    _phase_shifted_register(bld, p1, s, F_s0, sign=-1, n_p=n_p)
    _term1_accum(
        bld, cfg, tbl, seg_addr, delta_qubits, p1,
        c1_width=max_bits[1], c1_chunks=c1_chunks, F0=F0, mode=mode, inverse=True,
    )
    bld.free(p1)

    # 4. Term 2: +2^(s-10) * c2(a) * delta^2
    p2 = bld.alloc_qubits(w_p2)
    _term2_accum(
        bld, cfg, tbl, seg_addr, delta_qubits, p2,
        c2_width=max_bits[2], F0=F0, mode=mode, inverse=False,
    )
    _phase_shifted_register(bld, p2, s, F_s0, sign=1, n_p=n_p)
    _term2_accum(
        bld, cfg, tbl, seg_addr, delta_qubits, p2,
        c2_width=max_bits[2], F0=F0, mode=mode, inverse=True,
    )
    bld.free(p2)

    # 5. Un-normalize
    _normalize_binary(bld, True, x, s)
    bld.free(s)

    circuit = bld.finish_circuit()
    stats = circuit.operation_statistics()
    meta = {
        "mode": mode,
        "c0_chunks": c0_chunks,
        "c1_chunks": c1_chunks,
        "poly_config": {
            "degree": cfg.degree,
            "seg_bits": cfg.seg_bits,
            "num_segments": cfg.num_segments,
            "delta_bits": cfg.delta_bits,
            "coef_bits": list(cfg.coef_bits),
            "table_max_bits": max_bits,
            "w_p1": w_p1,
            "w_p2": w_p2,
            "F_s0": F_s0,
        },
        "num_qubits": int(circuit.num_qubits),
        "static_toffoli": int(stats.num_toffoli_like),
        "static_t": int(stats.num_t_like),
        "num_rot": int(stats.num_z_pow(min_clifford_hierarchy_level=4)),
    }
    return circuit, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/invsqrt_stream.kmb")
    parser.add_argument("--seg-bits", type=int, default=7)
    parser.add_argument("--delta-bits", type=int, default=13)
    parser.add_argument("--coef-bits", default="28,21,14")
    parser.add_argument("--c0-chunks", type=int, default=2)
    parser.add_argument("--c1-chunks", type=int, default=2)
    parser.add_argument("--mode", choices=("gidney", "cuccaro"), default="cuccaro")
    parser.add_argument("--verify-proxy", action="store_true")
    args = parser.parse_args()

    wc = tuple(int(v) for v in args.coef_bits.split(","))
    cfg = PolyConfig(degree=2, seg_bits=args.seg_bits, delta_bits=args.delta_bits, coef_bits=wc)
    t0 = time.perf_counter()
    circuit, meta = build_invsqrt_stream_circuit(
        cfg, c0_chunks=args.c0_chunks, c1_chunks=args.c1_chunks, mode=args.mode
    )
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
