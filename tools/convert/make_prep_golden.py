"""Golden values for the phone's image preparation (generation/src/test: PrepGoldenTest).

The desktop pipeline's own `preprocess` (ml-sharp's resize) and `make_vit_inputs` (the
1536 / 768 / 384 pyramid and the 35 overlapping ViT patches) run on two synthetic images
built from a fixed formula, one smaller and one larger than 1536 px. Sampled values (a
seeded set of positions) go to a small text file ("case W H", then "i index value" for
the 1536 image and "p patch index value" for the patches); the Kotlin test rebuilds the same
images and must reproduce them. No model weights are loaded.

    python make_prep_golden.py   (from tools/convert, in the spconv venv)
"""
from pathlib import Path

import numpy as np
import torch

from spconv.pipeline import make_vit_inputs, preprocess
from spconv.stages import SpnLayout

OUT = Path(__file__).resolve().parents[2] / "generation/src/test/resources/prep_golden.txt"
SIZES = ((401, 300), (2051, 1539))  # (width, height): upscaled, and downscaled
IMAGE_SAMPLES = 3000
PATCH_SAMPLES = 60  # per patch


def pattern(width: int, height: int) -> np.ndarray:
    """uint8 H x W x 3; the same formula as PrepGoldenTest.pattern."""
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    r = (x * 37 + y * 11) & 255
    g = (x * x * 3 + y * y * 5 + x * y) & 255
    b = (((x >> 2) ^ (y >> 1)) * 7) & 255
    return np.stack((r, g, b), axis=-1).astype(np.uint8)


def main() -> None:
    rng = np.random.default_rng(1234)
    layout = SpnLayout(n0=25, n1=9, padding=3)  # SHARP's overlapping layout (PatchLayout.OVERLAP)
    lines = []
    for width, height in SIZES:
        image01, _ = preprocess(pattern(width, height), f_px=1000.0)
        patches, _ = make_vit_inputs(image01, layout)
        img = image01[0].numpy().reshape(-1)  # [3, 1536, 1536]
        pat = patches.numpy()  # [35, 3, 384, 384]
        lines.append(f"case {width} {height}")
        for i in rng.integers(0, img.size, IMAGE_SAMPLES):
            lines.append(f"i {i} {img[i]:.7g}")
        for p in range(pat.shape[0]):
            flat = pat[p].reshape(-1)
            for i in rng.integers(0, flat.size, PATCH_SAMPLES):
                lines.append(f"p {p} {i} {flat[i]:.7g}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
