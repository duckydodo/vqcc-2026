"""Submission packager for VQCC 2026."""
from __future__ import annotations

import shutil
from pathlib import Path


def package_submission(
    dfthcsos_dir: Path,
    dqi_kmb: Path,
    invsqrt_kmb: Path,
    out_zip: Path,
) -> Path:
    """Package dfthcsos, dqi.kmb, and invsqrt.kmb into a submission zip."""
    staging = out_zip.parent / "_staging_submission"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    shutil.copytree(dfthcsos_dir, staging / "dfthcsos")
    shutil.copy2(dqi_kmb, staging / "dqi.kmb")
    shutil.copy2(invsqrt_kmb, staging / "invsqrt.kmb")

    archive = shutil.make_archive(str(out_zip.with_suffix("")), "zip", root_dir=staging)
    shutil.rmtree(staging)
    return Path(archive)
