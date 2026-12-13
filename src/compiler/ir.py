"""Kickmix IR, dependency DAG & flame profiler (src/compiler/ir.py)."""
from __future__ import annotations

import argparse
import io
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import kickmix as km
import numpy as np

KMB_MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
KMB_VERSION = 2

# Base opcodes (low 7 bits; bit 0x80 = conditioned `if b<j>`)
OP_NEG = 0x00
OP_POP_COND = 0x01
OP_PUSH_COND = 0x01  # always stored as 0x81 (conditioned)
OP_INFO_TAG = 0x06

OP_Z = 0x10
OP_X = 0x11
OP_R = 0x12
OP_Z_POW = 0x13

OP_CZ = 0x20
OP_CX = 0x21
OP_SWAP = 0x22

OP_CCZ = 0x30
OP_CCX = 0x31
OP_CSWAP = 0x32

OP_BIT_STORE0 = 0x40
OP_BIT_STORE1 = 0x41
OP_BIT_INVERT = 0x42
OP_HMR = 0x50

COND_FLAG = 0x80

OPCODE_NAMES: dict[int, str] = {
    OP_NEG: "NEG",
    OP_POP_COND: "POP_CONDITION",
    OP_INFO_TAG: "INFO_TAG",
    OP_Z: "Z",
    OP_X: "X",
    OP_R: "R",
    OP_Z_POW: "Z_POW",
    OP_CZ: "CZ",
    OP_CX: "CX",
    OP_SWAP: "SWAP",
    OP_CCZ: "CCZ",
    OP_CCX: "CCX",
    OP_CSWAP: "CSWAP",
    OP_BIT_STORE0: "BIT_STORE0",
    OP_BIT_STORE1: "BIT_STORE1",
    OP_BIT_INVERT: "BIT_INVERT",
    OP_HMR: "HMR",
}

Q3_BASES = (OP_CCZ, OP_CCX, OP_CSWAP)
Q2_BASES = (OP_CZ, OP_CX, OP_SWAP)
Q1_BASES = (OP_Z, OP_X, OP_R, OP_Z_POW, OP_HMR)
BT_BASES = (OP_BIT_STORE0, OP_BIT_STORE1, OP_BIT_INVERT, OP_HMR)


@dataclass(frozen=True)
class RegisterDef:
    name: str
    elements: np.ndarray  # uint32 raw ids: (id | 0x80000000) for qubit, id for bit

    @property
    def is_qubit(self) -> bool:
        return bool(len(self.elements) > 0 and (int(self.elements[0]) & 0x80000000) != 0)

    @property
    def ids(self) -> np.ndarray:
        return (self.elements & np.uint32(0x7FFFFFFF)).astype(np.int64)


@dataclass(frozen=True)
class LiveInterval:
    qubit: int
    start: int
    end: int
    segment: int
    is_public: bool


@dataclass
class KickmixIR:
    """Structure-of-Arrays IR matching kickmix .kmb v2 binary encoding."""

    num_qubits: int
    num_bits: int
    registers: list[RegisterDef]
    opcodes: np.ndarray  # uint8[N]
    q3_0: np.ndarray  # uint32[n_3q]
    q3_1: np.ndarray  # uint32[n_3q]
    q3_2: np.ndarray  # uint32[n_3q]
    q2_0: np.ndarray  # uint32[n_2q]
    q2_1: np.ndarray  # uint32[n_2q]
    q1_0: np.ndarray  # uint32[n_1q]
    b_target: np.ndarray  # uint32[n_bt]
    b_cond: np.ndarray  # uint32[n_bc]
    zpow_angles: np.ndarray  # uint64[n_zpow, 2]
    info_tags: list[str]
    _source_path: Path | None = field(default=None, repr=False, compare=False)

    @property
    def num_ops(self) -> int:
        return int(len(self.opcodes))

    def public_qubit_ids(self) -> set[int]:
        pub: set[int] = set()
        for reg in self.registers:
            for elem in reg.elements:
                if int(elem) & 0x80000000:
                    pub.add(int(elem) & 0x7FFFFFFF)
        return pub

    @classmethod
    def from_kmb_bytes(cls, raw: bytes | memoryview, *, source_path: Path | None = None) -> KickmixIR:
        mv = memoryview(raw)
        if bytes(mv[:16]) != KMB_MAGIC:
            raise ValueError("Invalid .kmb magic header")
        ver, nq, nb, nreg = struct.unpack_from("<4I", mv, 16)
        if ver != KMB_VERSION:
            raise ValueError(f"Unsupported .kmb version {ver} (expected {KMB_VERSION})")
        pos = 104

        registers: list[RegisterDef] = []
        for _ in range(nreg):
            cid, clen = struct.unpack_from("<2Q", mv, pos)
            if cid != 0:
                raise ValueError(f"Expected register chunk id 0, got {cid}")
            pos += 16
            rec = mv[pos : pos + clen]
            pos += clen
            nlen, nelem = struct.unpack_from("<2I", rec, 0)
            name = bytes(rec[8 : 8 + nlen]).decode("utf-8")
            elems = np.frombuffer(rec, dtype="<u4", count=nelem, offset=8 + nlen).copy()
            registers.append(RegisterDef(name=name, elements=elems))

        sections: dict[int, memoryview] = {}
        while pos < len(mv):
            sid, blen = struct.unpack_from("<2Q", mv, pos)
            pos += 16
            sections[sid] = mv[pos : pos + blen]
            pos += blen

        opcodes = np.frombuffer(sections[1], dtype=np.uint8).copy()
        q3_0 = np.frombuffer(sections[2], dtype="<u4").copy()
        q3_1 = np.frombuffer(sections[3], dtype="<u4").copy()
        q3_2 = np.frombuffer(sections[4], dtype="<u4").copy()
        q2_0 = np.frombuffer(sections[5], dtype="<u4").copy()
        q2_1 = np.frombuffer(sections[6], dtype="<u4").copy()
        q1_0 = np.frombuffer(sections[7], dtype="<u4").copy()
        b_target = np.frombuffer(sections[8], dtype="<u4").copy()
        b_cond = np.frombuffer(sections[9], dtype="<u4").copy()
        zpow_raw = np.frombuffer(sections[10], dtype="<u8").copy()
        zpow_angles = zpow_raw.reshape(-1, 2) if len(zpow_raw) else np.zeros((0, 2), dtype="<u8")

        sec11 = sections[11]
        n_tags = struct.unpack_from("<Q", sec11, 0)[0]
        info_tags: list[str] = []
        if n_tags > 0:
            ends = np.frombuffer(sec11, dtype="<u8", count=n_tags, offset=8)
            str_blob = bytes(sec11[8 + 8 * n_tags :])
            prev = 0
            for end in ends:
                e = int(end)
                info_tags.append(str_blob[prev:e].decode("utf-8"))
                prev = e

        return cls(
            num_qubits=int(nq),
            num_bits=int(nb),
            registers=registers,
            opcodes=opcodes,
            q3_0=q3_0,
            q3_1=q3_1,
            q3_2=q3_2,
            q2_0=q2_0,
            q2_1=q2_1,
            q1_0=q1_0,
            b_target=b_target,
            b_cond=b_cond,
            zpow_angles=zpow_angles,
            info_tags=info_tags,
            _source_path=source_path,
        )

    @classmethod
    def from_kickmix_circuit(cls, circuit: km.Circuit) -> KickmixIR:
        buf = io.BytesIO()
        circuit.to_file(buf, format="kmb")
        return cls.from_kmb_bytes(buf.getvalue())

    @classmethod
    def from_file(cls, path: str | Path, format: str = "auto") -> KickmixIR:
        path = Path(path)
        if format == "auto":
            with path.open("rb") as fh:
                head = fh.read(16)
            format = "kmb" if head == KMB_MAGIC else "kmx"
        if format == "kmb":
            return cls.from_kmb_bytes(path.read_bytes(), source_path=path)
        if format == "kmx":
            circ = km.Circuit.from_file(path, format="kmx")
            ir = cls.from_kickmix_circuit(circ)
            ir._source_path = path
            return ir
        raise ValueError(f"Unsupported format {format!r}")

    def to_kmb_bytes(self) -> bytes:
        tag_bytes = [t.encode("utf-8") for t in self.info_tags]
        total_tag_bytes = sum(len(b) for b in tag_bytes)
        hdr = struct.pack(
            "<16s4I9Q",
            KMB_MAGIC,
            KMB_VERSION,
            self.num_qubits,
            self.num_bits,
            len(self.registers),
            len(self.opcodes),
            len(self.q3_0),
            len(self.q2_0),
            len(self.q1_0),
            len(self.b_target),
            len(self.b_cond),
            len(self.zpow_angles),
            len(self.info_tags),
            total_tag_bytes,
        )
        out = bytearray(hdr)
        for reg in self.registers:
            name_b = reg.name.encode("utf-8")
            rec_len = 8 + len(name_b) + 4 * len(reg.elements)
            out.extend(struct.pack("<2Q2I", 0, rec_len, len(name_b), len(reg.elements)))
            out.extend(name_b)
            out.extend(np.asarray(reg.elements, dtype="<u4").tobytes())

        def emit_sec(sid: int, data: bytes) -> None:
            out.extend(struct.pack("<2Q", sid, len(data)))
            out.extend(data)

        emit_sec(1, np.asarray(self.opcodes, dtype=np.uint8).tobytes())
        emit_sec(2, np.asarray(self.q3_0, dtype="<u4").tobytes())
        emit_sec(3, np.asarray(self.q3_1, dtype="<u4").tobytes())
        emit_sec(4, np.asarray(self.q3_2, dtype="<u4").tobytes())
        emit_sec(5, np.asarray(self.q2_0, dtype="<u4").tobytes())
        emit_sec(6, np.asarray(self.q2_1, dtype="<u4").tobytes())
        emit_sec(7, np.asarray(self.q1_0, dtype="<u4").tobytes())
        emit_sec(8, np.asarray(self.b_target, dtype="<u4").tobytes())
        emit_sec(9, np.asarray(self.b_cond, dtype="<u4").tobytes())
        emit_sec(10, np.asarray(self.zpow_angles, dtype="<u8").tobytes())

        sec11 = bytearray(struct.pack("<Q", len(tag_bytes)))
        if tag_bytes:
            acc = 0
            for b in tag_bytes:
                acc += len(b)
                sec11.extend(struct.pack("<Q", acc))
            for b in tag_bytes:
                sec11.extend(b)
        emit_sec(11, bytes(sec11))
        return bytes(out)

    def to_file(self, path: str | Path, format: str = "kmb") -> Path:
        path = Path(path)
        if format == "kmb":
            path.write_bytes(self.to_kmb_bytes())
        elif format == "kmx":
            circ = self.to_kickmix_circuit()
            circ.to_file(path, format="kmx")
        else:
            raise ValueError(f"Unsupported format {format!r}")
        return path

    def to_kickmix_circuit(self) -> km.Circuit:
        buf = io.BytesIO(self.to_kmb_bytes())
        return km.Circuit.from_file(buf, format="kmb")

    def gate_histogram(self) -> dict[str, int]:
        uniq, cnts = np.unique(self.opcodes, return_counts=True)
        hist: dict[str, int] = {}
        for op_val, cnt in zip(uniq.tolist(), cnts.tolist()):
            base = op_val & 0x7F
            if op_val == 0x81:
                name = "PUSH_CONDITION"
            elif base in OPCODE_NAMES:
                name = OPCODE_NAMES[base]
            else:
                name = f"OP_{op_val:#04x}"
            hist[name] = hist.get(name, 0) + int(cnt)
        return hist

    def zpow_t_breakdown(self) -> dict[str, int]:
        """Classify Z_POW phases into Clifford, T (odd quarter-turns), and non-Clifford."""
        n_zpow = len(self.zpow_angles)
        if n_zpow == 0:
            return {"clifford": 0, "t": 0, "rotation": 0, "t_direct": 0}
        clifford = 0
        t_cnt = 0
        rot = 0
        mask_clifford = (1 << 126) - 1
        mask_t = (1 << 125) - 1
        for lo, hi in zip(self.zpow_angles[:, 0].tolist(), self.zpow_angles[:, 1].tolist()):
            val = lo | (hi << 64)
            if (val & mask_clifford) == 0:
                clifford += 1
            elif (val & mask_t) == 0:
                t_cnt += 1
            else:
                rot += 1
        return {"clifford": clifford, "t": t_cnt, "rotation": rot, "t_direct": t_cnt}

    def compute_liveness_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Vectorized reset-split liveness computation.

        Only *unconditional* ``R`` and ``HMR`` outside ``PUSH_CONDITION`` blocks
        are treated as clean reset boundaries.

        Returns ``(seg_qubits, seg_starts, seg_ends, seg_is_public, peak_live)``.
        """
        n_ops = self.num_ops
        if n_ops == 0 or self.num_qubits == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, np.zeros(0, dtype=bool), 0

        # Compute condition nesting depth per op using cumsum(+1 on PUSH, -1 on POP)
        cond_delta = np.zeros(n_ops, dtype=np.int32)
        cond_delta[self.opcodes == 0x81] = 1
        cond_delta[self.opcodes == OP_POP_COND] = -1
        cond_depth = np.cumsum(cond_delta)

        base = self.opcodes & np.uint8(0x7F)
        is_q3 = np.isin(base, Q3_BASES)
        is_q2 = np.isin(base, Q2_BASES)
        is_q1 = np.isin(base, Q1_BASES)
        is_uncond_reset = ((self.opcodes == OP_R) | (self.opcodes == OP_HMR)) & (cond_depth == 0)

        idx3 = np.flatnonzero(is_q3).astype(np.uint64)
        idx2 = np.flatnonzero(is_q2).astype(np.uint64)
        idx1 = np.flatnonzero(is_q1).astype(np.uint64)

        q_touches = np.concatenate(
            [
                self.q3_0.astype(np.uint64),
                self.q3_1.astype(np.uint64),
                self.q3_2.astype(np.uint64),
                self.q2_0.astype(np.uint64),
                self.q2_1.astype(np.uint64),
                self.q1_0.astype(np.uint64),
            ]
        )
        op_touches = np.concatenate([idx3, idx3, idx3, idx2, idx2, idx1])

        public_qs = self.public_qubit_ids()
        pub_mask_q = np.zeros(self.num_qubits, dtype=bool)
        if public_qs:
            pub_mask_q[list(public_qs)] = True

        # Filter out public qubits before sorting so huge circuits only sort ancilla touches
        anc_touch_mask = ~pub_mask_q[q_touches]
        anc_q = q_touches[anc_touch_mask]
        anc_op = op_touches[anc_touch_mask]

        is_rst_q1 = is_uncond_reset[idx1]
        anc_rst_touch = np.zeros(len(q_touches), dtype=np.uint8)
        q1_off = len(idx3) * 3 + len(idx2) * 2
        anc_rst_touch[q1_off:] = is_rst_q1.astype(np.uint8)
        anc_rst = anc_rst_touch[anc_touch_mask].astype(np.uint64)

        if len(anc_q) > 0:
            if self.num_qubits >= (1 << 20) or n_ops >= (1 << 42):
                raise ValueError("Circuit exceeds bit-packing bounds")
            packed = (anc_q << np.uint64(44)) | (anc_op << np.uint64(1)) | anc_rst
            packed.sort()

            qs = (packed >> np.uint64(44)).astype(np.int64)
            ops = ((packed >> np.uint64(1)) & np.uint64((1 << 43) - 1)).astype(np.int64)
            rsts = (packed & np.uint64(1)).astype(bool)

            seg_starts_mask = np.empty(len(qs), dtype=bool)
            seg_starts_mask[0] = True
            seg_starts_mask[1:] = (qs[1:] != qs[:-1]) | rsts[:-1]
            s_idx = np.flatnonzero(seg_starts_mask)
            e_idx = np.empty_like(s_idx)
            e_idx[:-1] = s_idx[1:] - 1
            e_idx[-1] = len(qs) - 1

            anc_seg_q = qs[s_idx]
            anc_seg_s = ops[s_idx]
            anc_seg_e = ops[e_idx]
        else:
            anc_seg_q = np.zeros(0, dtype=np.int64)
            anc_seg_s = np.zeros(0, dtype=np.int64)
            anc_seg_e = np.zeros(0, dtype=np.int64)

        pub_list = np.array(sorted(public_qs), dtype=np.int64)
        pub_s = np.zeros(len(pub_list), dtype=np.int64)
        pub_e = np.full(len(pub_list), n_ops - 1, dtype=np.int64)

        seg_q = np.concatenate([pub_list, anc_seg_q])
        seg_s = np.concatenate([pub_s, anc_seg_s])
        seg_e = np.concatenate([pub_e, anc_seg_e])
        seg_pub = np.concatenate([np.ones(len(pub_list), dtype=bool), np.zeros(len(anc_seg_q), dtype=bool)])

        if len(seg_q) == 0:
            return seg_q, seg_s, seg_e, seg_pub, 0

        # Peak live qubits via sweep-line using packed (time, delta) sort
        # Pack (time << 1) | (1 for start, 0 for end) so end at t+1 precedes start at t+1
        n_seg = len(seg_q)
        ev_start = (seg_s.astype(np.uint64) << np.uint64(1)) | np.uint64(1)
        ev_end = ((seg_e + 1).astype(np.uint64) << np.uint64(1))
        ev_packed = np.concatenate([ev_start, ev_end])
        ev_packed.sort()
        ev_d = np.where((ev_packed & np.uint64(1)) == 1, 1, -1).astype(np.int64)
        peak_live = int(np.cumsum(ev_d).max())
        return seg_q, seg_s, seg_e, seg_pub, peak_live

    def compute_liveness(self) -> tuple[list[LiveInterval], int]:
        seg_q, seg_s, seg_e, seg_pub, peak_live = self.compute_liveness_arrays()
        intervals: list[LiveInterval] = []
        seg_counts: dict[int, int] = {}
        for q, s, e, isp in zip(seg_q.tolist(), seg_s.tolist(), seg_e.tolist(), seg_pub.tolist()):
            idx = seg_counts.get(q, 0)
            seg_counts[q] = idx + 1
            intervals.append(LiveInterval(qubit=q, start=s, end=e, segment=idx, is_public=isp))
        return intervals, peak_live

    def reaction_depth(self) -> int:
        """Compute exact kickmix reaction depth."""
        if self.num_ops == 0:
            return 0
        if self._source_path is not None and self._source_path.is_file():
            return int(km.Circuit.from_file(self._source_path).reaction_depth())
        return int(self.to_kickmix_circuit().reaction_depth())

    def dependency_dag_stats(self) -> dict[str, int]:
        """Compute topological DAG depth & critical path over qubit/bit hazards."""
        if self.num_ops == 0:
            return {"dag_depth": 0, "num_nodes": 0}
        if self.num_ops > 2_000_000:
            return {"dag_depth": -1, "num_nodes": self.num_ops}

        q_layer = [0] * self.num_qubits
        b_layer = [0] * self.num_bits
        cond_stack = [0]
        i3 = i2 = i1 = ibt = ibc = 0
        max_layer = 0
        q3_0, q3_1, q3_2 = self.q3_0.tolist(), self.q3_1.tolist(), self.q3_2.tolist()
        q2_0, q2_1 = self.q2_0.tolist(), self.q2_1.tolist()
        q1_0 = self.q1_0.tolist()
        bt_l, bc_l = self.b_target.tolist(), self.b_cond.tolist()

        for op in self.opcodes.tolist():
            d = cond_stack[-1]
            if op & COND_FLAG:
                cb = bc_l[ibc]
                ibc += 1
                if b_layer[cb] > d:
                    d = b_layer[cb]
            base = op & 0x7F
            if op == 0x81:
                cond_stack.append(d)
                continue
            if base == OP_POP_COND:
                if len(cond_stack) > 1:
                    cond_stack.pop()
                continue
            if base in (OP_NEG, OP_INFO_TAG):
                continue
            if base in Q3_BASES:
                a, b, c = q3_0[i3], q3_1[i3], q3_2[i3]
                i3 += 1
                nd = max(d, q_layer[a], q_layer[b], q_layer[c]) + 1
                q_layer[a] = q_layer[b] = q_layer[c] = nd
            elif base in Q2_BASES:
                a, b = q2_0[i2], q2_1[i2]
                i2 += 1
                nd = max(d, q_layer[a], q_layer[b]) + 1
                q_layer[a] = q_layer[b] = nd
            elif base == OP_HMR:
                q = q1_0[i1]
                i1 += 1
                b = bt_l[ibt]
                ibt += 1
                nd = max(d, q_layer[q]) + 1
                q_layer[q] = b_layer[b] = nd
            elif base in Q1_BASES:
                q = q1_0[i1]
                i1 += 1
                nd = max(d, q_layer[q]) + 1
                q_layer[q] = nd
            elif base in (OP_BIT_STORE0, OP_BIT_STORE1, OP_BIT_INVERT):
                b = bt_l[ibt]
                ibt += 1
                nd = max(d, b_layer[b]) + 1
                b_layer[b] = nd
            else:
                continue
            if nd > max_layer:
                max_layer = nd
        return {"dag_depth": max_layer, "num_nodes": self.num_ops}

    def profile(self, *, include_intervals: bool = False) -> dict[str, Any]:
        hist = self.gate_histogram()
        toffoli_count = hist.get("CCX", 0) + hist.get("CCZ", 0) + hist.get("CSWAP", 0)
        zpow_info = self.zpow_t_breakdown()
        t_equiv = 4 * toffoli_count + zpow_info["t_direct"]
        seg_q, seg_s, seg_e, seg_pub, peak_live = self.compute_liveness_arrays()
        active_qubits = int(len(np.unique(seg_q))) if len(seg_q) else 0
        dag = self.dependency_dag_stats()
        out: dict[str, Any] = {
            "num_qubits": self.num_qubits,
            "active_qubits": active_qubits,
            "peak_live_qubits": peak_live,
            "wasted_qubit_width": self.num_qubits - peak_live,
            "num_bits": self.num_bits,
            "num_registers": len(self.registers),
            "num_instructions": self.num_ops,
            "toffoli_count": toffoli_count,
            "t_equivalent_direct": t_equiv,
            "zpow_breakdown": zpow_info,
            "hmr_count": hist.get("HMR", 0),
            "r_count": hist.get("R", 0),
            "reaction_depth": self.reaction_depth(),
            "dag_depth": dag["dag_depth"],
            "liveness_segments": int(len(seg_q)),
            "gate_histogram": hist,
        }
        if include_intervals:
            intervals: list[LiveInterval] = []
            seg_counts: dict[int, int] = {}
            for q, s, e, isp in zip(seg_q.tolist(), seg_s.tolist(), seg_e.tolist(), seg_pub.tolist()):
                idx = seg_counts.get(q, 0)
                seg_counts[q] = idx + 1
                intervals.append(LiveInterval(qubit=q, start=s, end=e, segment=idx, is_public=isp))
            out["intervals"] = intervals
        return out


def profile_path(path: Path) -> dict[str, Any]:
    """Profile a single .kmb/.kmx file or directory of angle_k_*.kmb files."""
    path = Path(path)
    if path.is_dir():
        files = sorted(
            [p for p in path.iterdir() if p.is_file() and p.name.startswith("angle_k_") and p.suffix in (".kmb", ".kmx")],
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        per_circuit = [KickmixIR.from_file(p).profile() for p in files]
        return {
            "path": str(path),
            "num_circuits": len(files),
            "max_num_qubits": max(r["num_qubits"] for r in per_circuit),
            "max_peak_live_qubits": max(r["peak_live_qubits"] for r in per_circuit),
            "total_instructions": sum(r["num_instructions"] for r in per_circuit),
            "total_toffoli_per_pass": sum(r["toffoli_count"] for r in per_circuit),
            "total_toffoli_both_passes": 2 * sum(r["toffoli_count"] for r in per_circuit),
            "total_hmr": sum(r["hmr_count"] for r in per_circuit),
            "total_reaction_depth": sum(r["reaction_depth"] for r in per_circuit),
            "circuits": [{"file": f.name, **r} for f, r in zip(files, per_circuit)],
        }
    return {"path": str(path), **KickmixIR.from_file(path).profile()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile kickmix .kmb/.kmx circuits.")
    parser.add_argument("target", type=Path, help="Path to .kmb, .kmx, or dfthcsos circuit dir.")
    args = parser.parse_args()
    print(json.dumps(profile_path(args.target), indent=2))


if __name__ == "__main__":
    main()
