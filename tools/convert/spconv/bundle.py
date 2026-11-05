"""Model bundle: stage files + manifest.json (PLAN.md §4.5)."""

from __future__ import annotations

import json
import platform
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import sharp

from . import AMLR_NOTICE, MODEL_ID, MODEL_URL
from .litert import converter_version
from .model import sha256_file
from .stages import STAGE_NAMES, SpnLayout, calls_per_photo, sample_inputs

BUNDLE_FORMAT = 1


def find_license_model() -> Path | None:
    """LICENSE_MODEL sits at the root of the ml-sharp checkout (editable install)."""
    candidate = Path(sharp.__file__).resolve().parents[2] / "LICENSE_MODEL"
    return candidate if candidate.exists() else None


def write_bundle(
    stages_dir: Path,
    out_dir: Path,
    layout: SpnLayout,
    checkpoint: Path,
    target: str,
    weights: str = "fp32",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    license_file = find_license_model()
    if license_file is None:
        raise FileNotFoundError("LICENSE_MODEL not found; install sharp editable from an ml-sharp checkout.")
    shutil.copyfile(license_file, out_dir / "LICENSE_MODEL")

    stages = []
    for name in STAGE_NAMES:
        src = stages_dir / f"{name}.tflite"
        dst = out_dir / src.name
        shutil.copyfile(src, dst)
        stages.append(
            {
                "name": name,
                "file": dst.name,
                "sha256": sha256_file(dst),
                "bytes": dst.stat().st_size,
                "precision": weights,
                "inputs": [list(t.shape) for t in sample_inputs(name, layout)],
                "calls": calls_per_photo(name, layout),
            }
        )

    manifest = {
        "format": BUNDLE_FORMAT,
        "model": {
            "id": MODEL_ID,
            "source_url": MODEL_URL,
            "source_sha256": sha256_file(checkpoint),
            "license": "Apple Machine Learning Research Model License (research use only)",
            "notice": AMLR_NOTICE,
            "modified": "Graph split into 6 stages (5 networks + weightless compose) and converted to LiteRT by spconv"
            + (", weights cast to fp16." if weights == "fp16" else "."),
        },
        "target": target,
        "layout": {"overlap": layout.padding > 0, "n0": layout.n0, "n1": layout.n1, "padding": layout.padding},
        "stages": stages,
        "toolchain": {
            "converter": converter_version(),
            "torch": version("torch"),
            "python": platform.python_version(),
        },
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path
