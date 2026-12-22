"""Low-qubit piecewise-polynomial invsqrt circuit compiler (Benchmark I).

Implements:
  |x>|0> -> exp(2 pi i / sqrt(x)) |x>|0>  for x in [1, 3,133,452], width=22.

Architecture:
  1. 4-qubit binary normalization: x -> (s, x_norm = x << 2s) in place via 4-stage
     controlled left-rotate (s in 0..10), freeing x[0..2s-1] = |0>.
  2. Staged compact QROM (init_lookup / del_lookup) on the top (2 + b) bits of x_norm.
     Note: x_norm[20:22] is never 00, so top (2 + b) bits directly index the table.
  3. Truncated fixed-point alternating-sign Horner evaluation:
       r_j = c_j - floor(r_{j+1} * delta / 2^sh)
     matching src/invsqrt/poly_design.py bit-for-bit.
     Supports adder modes:
       - "gidney":  kickmix built-in Gidney ripple-carry adder (min T)
       - "cuccaro": 1-ancilla Cuccaro ripple-carry adder (low Q, linear T)
  4. Barrel-shift phase kickback reusing freed Horner/scratch qubits for the n_p
     overflow bits, applying one Z_POW per bit, and un-shifting cleanly.
  5. Exact reverse uncomputation of Horner, QROM, and normalization.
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

from src.invsqrt.fast_proxy import run_fast_proxy  # noqa: E402
from src.invsqrt.poly_design import PolyConfig, build_table, verify_full_domain  # noqa: E402


# ---------------------------------------------------------------------------
# Low-ancilla Cuccaro (2004) in-place ripple-carry adder (1 clean carry bit)
# ---------------------------------------------------------------------------

def _cuccaro_iadd(
    builder: km.CircuitBuilder,
    a: km.array,
    b: km.array,
    extra_clean: km.array | None = None,
) -> None:
    """In-place b := (b + a) mod 2^len(b) using 1 clean ancilla (carry)."""
    m = len(a)
    n = len(b)
    if m == 0 or n == 0:
        return
    if m == 1 and n == 1:
        builder.cx(a[0], b[0])
        return
    k = min(m, n)
    n_extra = len(extra_clean) if extra_clean is not None else 0
    if n_extra >= 1:
        c = extra_clean[0]
        pool = extra_clean[1:]
        free_c = False
    else:
        c = builder.alloc_qubits(1)[0]
        pool = km.array([])
        free_c = True

    def maj(x: km.q, y: km.q, z: km.q) -> None:
        builder.cx(z, y)
        builder.cx(z, x)
        builder.ccx(x, y, z)

    def uma(x: km.q, y: km.q, z: km.q) -> None:
        builder.ccx(x, y, z)
        builder.cx(z, x)
        builder.cx(x, y)

    maj(c, b[0], a[0])
    for i in range(1, k):
        maj(a[i - 1], b[i], a[i])

    # Linear-T ripple carry into b[k:n], reusing clean pool qubits before allocating.
    if n > k:
        ext = n - k
        if ext == 1:
            builder.cx(a[k - 1], b[k])
        else:
            need = ext - 1
            if len(pool) >= need:
                carries = pool[:need]
                free_carries = False
            else:
                extra_alloc = builder.alloc_qubits(need - len(pool))
                carries = km.array([*pool, *extra_alloc])
                free_carries = True
            builder.init_and(a[k - 1], b[k], carries[0])
            for j in range(1, need):
                builder.init_and(carries[j - 1], b[k + j], carries[j])
            builder.cx(carries[need - 1], b[n - 1])
            for j in range(need - 1, 0, -1):
                builder.del_and(carries[j - 1], b[k + j], carries[j])
                builder.cx(carries[j - 1], b[k + j])
            builder.del_and(a[k - 1], b[k], carries[0])
            builder.cx(a[k - 1], b[k])
            if free_carries:
                builder.free(extra_alloc)

    for i in range(k - 1, 0, -1):
        uma(a[i - 1], b[i], a[i])
    uma(c, b[0], a[0])
    if free_c:
        builder.free(c)


def _cuccaro_isub(
    builder: km.CircuitBuilder,
    a: km.array,
    b: km.array,
    extra_clean: km.array | None = None,
) -> None:
    """In-place b := (b - a) mod 2^len(b) via bitwise complement trick."""
    builder.x(b)
    _cuccaro_iadd(builder, a, b, extra_clean=extra_clean)
    builder.x(b)


def _add_or_sub(
    builder: km.CircuitBuilder,
    a: km.array,
    b: km.array,
    *,
    subtract: bool,
    mode: str,
    extra_clean: km.array | None = None,
) -> None:
    if mode == "cuccaro":
        if subtract:
            _cuccaro_isub(builder, a, b, extra_clean=extra_clean)
        else:
            _cuccaro_iadd(builder, a, b, extra_clean=extra_clean)
    elif mode == "gidney":
        if subtract:
            builder.isub(a, target=b)
        else:
            builder.iadd(a, target=b)
    else:
        raise ValueError(f"Unknown adder mode: {mode}")


# ---------------------------------------------------------------------------
# Controlled add/sub of a row: target += (-1)^sub * control * sum(2^idx * src)
# ---------------------------------------------------------------------------

def _ctrl_cuccaro_iadd(
    builder: km.CircuitBuilder,
    control: km.q,
    a: km.array,
    b: km.array,
    extra_clean: km.array | None = None,
) -> None:
    """In-place b := (b + control * a) mod 2^len(b) using 1 carry ancilla (no init_and scratch array)."""
    m = len(a)
    n = len(b)
    if m == 0 or n == 0:
        return
    k = min(m, n)
    if extra_clean is not None and len(extra_clean) >= 1:
        c = extra_clean[0]
        pool = extra_clean[1:]
        free_c = False
    else:
        c = builder.alloc_qubits(1)[0]
        pool = km.array([])
        free_c = True

    def maj(x: km.q, y: km.q, z: km.q) -> None:
        builder.cx(z, y)
        builder.cx(z, x)
        builder.ccx(x, y, z)

    def uma_ctrl(x: km.q, y: km.q, z: km.q) -> None:
        builder.ccx(x, y, z)
        builder.cx(z, x)
        builder.cx(z, y)
        builder.cx(z, x)
        builder.ccx(control, x, y)
        builder.cx(z, x)

    maj(c, b[0], a[0])
    for i in range(1, k):
        maj(a[i - 1], b[i], a[i])

    if n > k:
        ext = n - k
        if len(pool) >= 1:
            top_c = pool[0]
            rest = pool[1:]
            free_top = False
        else:
            top_c = builder.alloc_qubits(1)[0]
            rest = km.array([])
            free_top = True
        builder.init_and(control, a[k - 1], top_c)
        if ext == 1:
            builder.cx(top_c, b[k])
        else:
            need = ext - 1
            if len(rest) >= need:
                carries = rest[:need]
                free_carries = False
            else:
                extra_alloc = builder.alloc_qubits(need - len(rest))
                carries = km.array([*rest, *extra_alloc])
                free_carries = True
            builder.init_and(top_c, b[k], carries[0])
            for j in range(1, need):
                builder.init_and(carries[j - 1], b[k + j], carries[j])
            builder.cx(carries[need - 1], b[n - 1])
            for j in range(need - 1, 0, -1):
                builder.del_and(carries[j - 1], b[k + j], carries[j])
                builder.cx(carries[j - 1], b[k + j])
            builder.del_and(top_c, b[k], carries[0])
            builder.cx(top_c, b[k])
            if free_carries:
                builder.free(extra_alloc)
        builder.del_and(control, a[k - 1], top_c)
        if free_top:
            builder.free(top_c)

    for i in range(k - 1, 0, -1):
        uma_ctrl(a[i - 1], b[i], a[i])
    uma_ctrl(c, b[0], a[0])
    if free_c:
        builder.free(c)


def _ctrl_cuccaro_isub(
    builder: km.CircuitBuilder,
    control: km.q,
    a: km.array,
    b: km.array,
    extra_clean: km.array | None = None,
) -> None:
    """In-place b := (b - control * a) mod 2^len(b) via bitwise complement trick."""
    builder.x(b)
    _ctrl_cuccaro_iadd(builder, control, a, b, extra_clean=extra_clean)
    builder.x(b)


def _add_row_compact(
    builder: km.CircuitBuilder,
    control: km.q,
    terms: list[tuple[km.q, int]],
    target: km.array,
    scratch: km.array,
    *,
    subtract: bool,
    mode: str,
) -> None:
    """Compute target +/-= control * (sources aligned at target indices)."""
    if not terms:
        return
    if mode == "ctrl_cuccaro":
        # Requires contiguous indices from low to high (if gap exists, skip or use clean 0?
        # Here Horner terms are always contiguous [low..high] with no gaps!).
        idxs = [i for _, i in terms]
        low = min(idxs)
        high = max(idxs)
        if len(idxs) == high - low + 1:
            ordered = [q for q, _ in sorted(terms, key=lambda pair: pair[1])]
            src_arr = km.array(ordered)
            if subtract:
                _ctrl_cuccaro_isub(builder, control, src_arr, target[low:], extra_clean=scratch)
            else:
                _ctrl_cuccaro_iadd(builder, control, src_arr, target[low:], extra_clean=scratch)
            return
    sources = km.array([q for q, _ in terms])
    idxs = [i for _, i in terms]
    low = min(idxs)
    high = max(idxs)
    products = km.array([scratch[i - low] for i in idxs])
    width = high - low + 1
    builder.init_and(control, sources, products)
    _add_or_sub(
        builder,
        scratch[:width],
        target[low:],
        subtract=subtract,
        mode="cuccaro" if mode == "ctrl_cuccaro" else mode,
        extra_clean=scratch[width:],
    )
    builder.del_and(control, sources, products)


# ---------------------------------------------------------------------------
# 4-qubit binary normalization: x -> (s, x << 2s) in place
# ---------------------------------------------------------------------------

def _flag_all_zero(builder: km.CircuitBuilder, inverse: bool, bits: km.array, flag: km.q) -> None:
    """flag ^= (bits == 0)."""
    builder.x(bits)
    if len(bits) == 2:
        if inverse:
            builder.del_and(bits[0], bits[1], flag)
        else:
            builder.init_and(bits[0], bits[1], flag)
    else:
        builder.multi_controlled_x(bits, flag)
    builder.x(bits)


def _normalize_binary(builder: km.CircuitBuilder, inverse: bool, x: km.array, s: km.array) -> None:
    """In-place binary normalization with 4-qubit s in [0, 10].

    Shifts x left by 2*s bits so x_norm in [2^20, 2^22), leaving x[0..2s-1] == 0.
    Note: in kickmix, left_rotate(arr, k) shifts little-endian indices UP (i -> i + k).
    """
    stages = [(3, 16), (2, 8), (1, 4), (0, 2)]
    if inverse:
        for bit_idx, shift in reversed(stages):
            builder.right_rotate(x, shift, control=s[bit_idx])
            _flag_all_zero(builder, True, x[-shift:], s[bit_idx])
    else:
        for bit_idx, shift in stages:
            _flag_all_zero(builder, False, x[-shift:], s[bit_idx])
            builder.left_rotate(x, shift, control=s[bit_idx])


def _packed_table(cfg: PolyConfig, table: np.ndarray, cols: list[int], widths: list[int]) -> list[int]:
    """Pack selected coefficient columns into a size-2^(2+b) table indexed by x_norm[20-b:22]."""
    b = cfg.seg_bits
    full_k = 1 << (2 + b)
    seg_offset = 1 << b
    offsets = []
    cur = 0
    for w in widths:
        offsets.append(cur)
        cur += w
    packed = [0] * full_k
    for idx in range(cfg.num_segments):
        val = 0
        for col, off in zip(cols, offsets):
            val |= int(table[idx, col]) << off
        packed[seg_offset + idx] = val
    return packed


# ---------------------------------------------------------------------------
# Main circuit builder
# ---------------------------------------------------------------------------

def build_invsqrt_poly_circuit(
    cfg: PolyConfig | None = None,
    *,
    mode: str = "cuccaro",
    staged_qrom: bool = True,
    bias_c0: int = 0,
    n_p: int = 10,
) -> tuple[km.Circuit, dict[str, Any]]:
    """Build piecewise-polynomial invsqrt circuit and return (circuit, metadata)."""
    if cfg is None:
        cfg = PolyConfig(degree=2, seg_bits=6, delta_bits=14, coef_bits=(28, 22, 15))
    table = build_table(cfg).copy()
    if bias_c0:
        table[:, 0] = np.clip(table[:, 0] + bias_c0, 0, (1 << cfg.coef_bits[0]) - 1)
    model_info = verify_full_domain(cfg, table, n_p=n_p)
    if model_info["worst_error_over_tolerance"] >= 1.0:
        raise ValueError(f"Poly config fails domain error check: {model_info}")

    width = 2 * n_p + 2  # 22
    b = cfg.seg_bits
    d = cfg.degree
    wc = cfg.coef_bits
    max_bits = [int(table[:, j].max()).bit_length() for j in range(d + 1)]
    F = wc[0] + n_p

    bld = km.CircuitBuilder()
    x = bld.create_quantum_register(width, "x")
    s = bld.alloc_qubits(4)

    shift_seg = (width - 2) - b
    seg_addr = x[shift_seg:width]
    delta_qubits = [x[shift_seg - m] for m in range(1, cfg.delta_bits + 1)]

    def _horner_step(j: int, acc: km.array, mult: km.array, scratch: km.array, inverse: bool) -> None:
        sh = (wc[j + 1] + b + cfg.delta_bits) - wc[j]
        m_indices = list(range(1, cfg.delta_bits + 1))
        if inverse:
            m_indices = list(reversed(m_indices))
        for m in m_indices:
            delta_bit_pos = cfg.delta_bits - m
            terms = []
            for k in range(len(mult)):
                t_idx = k + delta_bit_pos - sh
                if 0 <= t_idx < len(acc):
                    terms.append((mult[k], t_idx))
            _add_row_compact(
                bld,
                delta_qubits[m - 1],
                terms,
                acc,
                scratch,
                subtract=not inverse,
                mode=mode,
            )

    # Stage 1: Binary normalization
    _normalize_binary(bld, False, x, s)

    if staged_qrom and d == 2:
        # Low-Q staged QROM for quadratic (d=2): never keep c0 and c2 live simultaneously!
        tbl_c12 = _packed_table(cfg, table, [1, 2], [max_bits[1], max_bits[2]])
        tbl_c2 = _packed_table(cfg, table, [2], [max_bits[2]])
        tbl_c0 = _packed_table(cfg, table, [0], [max_bits[0]])

        c1 = bld.alloc_qubits(max_bits[1])
        c2 = bld.alloc_qubits(max_bits[2])
        bld.init_lookup(table=tbl_c12, address=seg_addr, target=km.array([*c1, *c2]))

        scr = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(max_bits[2])
        _horner_step(1, c1, c2, scr, inverse=False)
        if mode != "ctrl_cuccaro":
            bld.free(scr)

        bld.del_lookup(table=tbl_c2, address=seg_addr, target=c2)
        bld.free(c2)

        # Now only x (22) + s (4) + c1 (21) live. Load c0 (28).
        c0 = bld.alloc_qubits(max_bits[0])
        bld.init_lookup(table=tbl_c0, address=seg_addr, target=c0)

        scr = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(max_bits[1])
        _horner_step(0, c0, c1, scr, inverse=False)
        if mode != "ctrl_cuccaro":
            bld.free(scr)

        # Stage 4: Barrel-shift phase kickback (y = c0)
        y_hi = bld.alloc_qubits(n_p)
        virtual_v = km.array([*c0, *y_hi])
        for j in range(4):
            bld.left_rotate(virtual_v, 1 << j, control=s[j])
        for i, q in enumerate(virtual_v):
            exp = i - F
            if exp >= 0:
                continue
            half_turns = Fraction(1, 1 << (-exp - 1)) if exp <= -1 else Fraction(1)
            bld.z_pow(q, half_turns)
        for j in reversed(range(4)):
            bld.right_rotate(virtual_v, 1 << j, control=s[j])
        bld.free(y_hi)

        # Reverse Stage 5
        scr = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(max_bits[1])
        _horner_step(0, c0, c1, scr, inverse=True)
        if mode != "ctrl_cuccaro":
            bld.free(scr)

        bld.del_lookup(table=tbl_c0, address=seg_addr, target=c0)
        bld.free(c0)

        c2 = bld.alloc_qubits(max_bits[2])
        bld.init_lookup(table=tbl_c2, address=seg_addr, target=c2)

        scr = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(max_bits[2])
        _horner_step(1, c1, c2, scr, inverse=True)
        if mode != "ctrl_cuccaro":
            bld.free(scr)

        bld.del_lookup(table=tbl_c12, address=seg_addr, target=km.array([*c1, *c2]))
        bld.free(c2)
        bld.free(c1)
    else:
        # Single-QROM path (general degree d)
        coef_regs = [bld.alloc_qubits(max_bits[j]) for j in range(d + 1)]
        packed = _packed_table(cfg, table, list(range(d + 1)), max_bits)
        all_coefs = km.array([q for reg in coef_regs for q in reg])
        bld.init_lookup(table=packed, address=seg_addr, target=all_coefs)

        max_mult_w = max(max_bits[1:])
        scr = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(max_mult_w)
        for j in range(d - 1, -1, -1):
            _horner_step(j, coef_regs[j], coef_regs[j + 1], scr, inverse=False)
        if mode != "ctrl_cuccaro":
            bld.free(scr)

        y_hi = bld.alloc_qubits(n_p)
        virtual_v = km.array([*coef_regs[0], *y_hi])
        for j in range(4):
            bld.left_rotate(virtual_v, 1 << j, control=s[j])
        for i, q in enumerate(virtual_v):
            exp = i - F
            if exp >= 0:
                continue
            half_turns = Fraction(1, 1 << (-exp - 1)) if exp <= -1 else Fraction(1)
            bld.z_pow(q, half_turns)
        for j in reversed(range(4)):
            bld.right_rotate(virtual_v, 1 << j, control=s[j])
        bld.free(y_hi)

        scr = km.array([]) if mode == "ctrl_cuccaro" else bld.alloc_qubits(max_mult_w)
        for j in range(d):
            _horner_step(j, coef_regs[j], coef_regs[j + 1], scr, inverse=True)
        if mode != "ctrl_cuccaro":
            bld.free(scr)

        bld.del_lookup(table=packed, address=seg_addr, target=all_coefs)
        for reg in coef_regs:
            bld.free(reg)

    _normalize_binary(bld, True, x, s)
    bld.free(s)

    circuit = bld.finish_circuit()
    stats = circuit.operation_statistics()
    meta = {
        "mode": mode,
        "staged_qrom": staged_qrom,
        "poly_config": {
            "degree": cfg.degree,
            "seg_bits": cfg.seg_bits,
            "num_segments": cfg.num_segments,
            "delta_bits": cfg.delta_bits,
            "coef_bits": list(cfg.coef_bits),
            "table_max_bits": max_bits,
            "output_bits_F": F,
        },
        "model_check": model_info,
        "num_qubits": int(circuit.num_qubits),
        "static_toffoli": int(stats.num_toffoli_like),
        "static_t": int(stats.num_t_like),
        "num_rot": int(stats.num_z_pow(min_clifford_hierarchy_level=4)),
    }
    return circuit, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/invsqrt_poly.kmb")
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--seg-bits", type=int, default=6)
    parser.add_argument("--delta-bits", type=int, default=14)
    parser.add_argument("--coef-bits", default="28,22,15")
    parser.add_argument("--mode", choices=("gidney", "cuccaro"), default="cuccaro")
    parser.add_argument("--bias-c0", type=int, default=0)
    parser.add_argument("--no-staged-qrom", action="store_true")
    parser.add_argument("--verify-proxy", action="store_true")
    args = parser.parse_args()

    wc = tuple(int(v) for v in args.coef_bits.split(","))
    cfg = PolyConfig(degree=args.degree, seg_bits=args.seg_bits, delta_bits=args.delta_bits, coef_bits=wc)

    t0 = time.perf_counter()
    circuit, meta = build_invsqrt_poly_circuit(
        cfg, mode=args.mode, staged_qrom=not args.no_staged_qrom, bias_c0=args.bias_c0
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
