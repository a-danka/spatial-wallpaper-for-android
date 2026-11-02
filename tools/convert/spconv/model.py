"""Checkpoint download and predictor construction."""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

import torch

from sharp.models import PredictorParams, RGBGaussianPredictor, create_predictor

from . import MODEL_ID, MODEL_URL

LOGGER = logging.getLogger(__name__)


def default_cache_dir() -> Path:
    return Path(os.environ.get("SPCONV_CACHE", Path.home() / ".cache" / "spatial-wallpaper"))


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_checkpoint(cache_dir: Path | None = None) -> Path:
    """Download the SHARP checkpoint from Apple's CDN, once, into the cache."""
    cache_dir = cache_dir or default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{MODEL_ID}.pt"
    if path.exists():
        return path
    tmp = path.with_suffix(".part")
    LOGGER.info("Downloading %s -> %s", MODEL_URL, path)

    def _progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0 and blocks % 512 == 0:
            LOGGER.info("  %.0f%%", 100.0 * blocks * block_size / total)

    urllib.request.urlretrieve(MODEL_URL, tmp, _progress)
    tmp.rename(path)
    return path


def load_predictor(checkpoint: Path | None = None, use_patch_overlap: bool = True) -> RGBGaussianPredictor:
    """Build SHARP with Apple's weights, in eval mode on the CPU.

    use_patch_overlap=False is the experimental 21-patch "fast" layout (PLAN.md §4.1);
    the checkpoint was trained with overlap, so its quality cost must be measured.
    """
    checkpoint = checkpoint or download_checkpoint()
    params = PredictorParams()
    params.monodepth.use_patch_overlap = use_patch_overlap
    predictor = create_predictor(params)
    predictor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return predictor.eval()
