"""Submission packager for VQCC 2026 with strict contract assertions."""
from __future__ import annotations

import os
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np

from data.raw.verifiers.dfthcsos.scoreinfra.reference import FACTORIZATION_KEYS  # type: ignore


_ANGLE_RE = re.compile(r"^angle_k_(\d+)\.(kmb|kmx)$")

DEFAULT_NOTICE = """VQCC 2026 Submission Notice
===========================
All submitted circuits and factorizations are original or derived from the
official competition starter baseline under the competition's Apache-2.0 license.
"""


def validate_submission_inputs(dfthcsos_dir: Path, dqi_kmb: Path, invsqrt_kmb: Path) -> None:
    """Validate file layout and array contracts before building the submission zip."""
    if not dqi_kmb.is_file():
        raise FileNotFoundError(f"Missing dqi circuit: {dqi_kmb}")
    if not invsqrt_kmb.is_file():
        raise FileNotFoundError(f"Missing invsqrt circuit: {invsqrt_kmb}")
    if not dfthcsos_dir.is_dir():
        raise NotADirectoryError(f"Missing dfthcsos directory: {dfthcsos_dir}")

    npz_path = dfthcsos_dir / "submission.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing dfthcsos submission.npz: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        required = (*FACTORIZATION_KEYS, "tree_edges")
        missing = [k for k in required if k not in data.files]
        if missing:
            raise KeyError(f"{npz_path} missing required arrays: {missing}")

    angle_indices: dict[str, list[int]] = {"kmb": [], "kmx": []}
    for entry in dfthcsos_dir.iterdir():
        if entry.is_file() and (m := _ANGLE_RE.match(entry.name)):
            angle_indices[m.group(2)].append(int(m.group(1)))

    if angle_indices["kmb"] and angle_indices["kmx"]:
        raise ValueError(f"{dfthcsos_dir} mixes .kmb and .kmx angle_k files")
    indices = sorted(angle_indices["kmb"] or angle_indices["kmx"])
    if not indices:
        raise FileNotFoundError(f"No angle_k_0..n-1 files found in {dfthcsos_dir}")
    if indices != list(range(len(indices))):
        raise ValueError(f"Non-contiguous angle_k indices in {dfthcsos_dir}: {indices}")


def package_submission(
    dfthcsos_dir: Path,
    dqi_kmb: Path,
    invsqrt_kmb: Path,
    out_zip: Path,
    *,
    notice_text: str = DEFAULT_NOTICE,
) -> Path:
    """Package dfthcsos/, dqi.kmb, invsqrt.kmb, and NOTICE.txt into a verified submission zip."""
    dfthcsos_dir = Path(dfthcsos_dir)
    dqi_kmb = Path(dqi_kmb)
    invsqrt_kmb = Path(invsqrt_kmb)
    out_zip = Path(out_zip)

    validate_submission_inputs(dfthcsos_dir, dqi_kmb, invsqrt_kmb)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    staging = out_zip.parent / "_staging_submission"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        target_dfthc = staging / "dfthcsos"
        target_dfthc.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dfthcsos_dir / "submission.npz", target_dfthc / "submission.npz")
        for entry in sorted(dfthcsos_dir.iterdir()):
            if entry.is_file() and _ANGLE_RE.match(entry.name):
                shutil.copy2(entry, target_dfthc / entry.name)

        shutil.copy2(dqi_kmb, staging / "dqi.kmb")
        shutil.copy2(invsqrt_kmb, staging / "invsqrt.kmb")
        (staging / "NOTICE.txt").write_text(notice_text, encoding="utf-8")

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(p for p in staging.rglob("*") if p.is_file()):
                zf.write(file_path, file_path.relative_to(staging).as_posix())
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    if not out_zip.is_file() or out_zip.stat().st_size == 0:
        raise RuntimeError(f"Failed to create non-empty submission zip at {out_zip}")
    return out_zip
