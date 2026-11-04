"""Staged SHARP pipeline driver.

The non-stage steps here (preprocess, patching, compose, unproject) are the glue the
app runs on the CPU. They are kept in PyTorch so they are bit-identical to ml-sharp,
and serve as the reference for the C++ port (PLAN.md §4.2).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from sharp.models import RGBGaussianPredictor
from sharp.models.encoders.spn_encoder import split
from sharp.utils.gaussians import Gaussians3D, unproject_gaussians

from .stages import IMAGE_RES, TILES, VIT_RES, SpnLayout

# A stage runner takes and returns torch tensors; the backend (PyTorch module,
# LiteRT interpreter, ...) is up to the caller.
StageRunner = Callable[..., Any]


def preprocess(image: np.ndarray, f_px: float) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 HxWx3 -> [1,3,1536,1536] in [0,1] (aspect stretched) and f_px / width."""
    x = torch.from_numpy(image.copy()).float().permute(2, 0, 1)[None] / 255.0
    disparity_factor = torch.tensor([f_px / image.shape[1]], dtype=torch.float32)
    x = F.interpolate(x, size=(IMAGE_RES, IMAGE_RES), mode="bilinear", align_corners=True)
    return x, disparity_factor


def make_vit_inputs(image01: torch.Tensor, layout: SpnLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize to [-1,1], build the 1536/768/384 pyramid and cut ViT patches.

    The 0.5x and 0.25x bilinear (align_corners=False) downsamples are exact 2x2 and
    centre-2x2-of-4x4 box filters, which keeps the C++ port simple.
    """
    x = image01 * 2.0 - 1.0  # AffineRangeNormalizer((0,1) -> (-1,1))
    x1 = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
    x2 = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)
    overlap = layout.padding > 0
    patches = torch.cat(
        (
            split(x, overlap_ratio=0.25 if overlap else 0.0, patch_size=VIT_RES),
            split(x1, overlap_ratio=0.5 if overlap else 0.0, patch_size=VIT_RES),
            x2,
        ),
        dim=0,
    )
    assert patches.shape[0] == layout.num_patches, patches.shape
    return patches, x2


def compose(
    predictor: RGBGaussianPredictor,
    image01: torch.Tensor,
    disparity: torch.Tensor,
    disparity_factor: torch.Tensor,
    deltas: torch.Tensor,
) -> Gaussians3D:
    """Base Gaussians from image + depth, plus predicted deltas -> NDC Gaussians."""
    depth = disparity_factor[:, None, None, None] / disparity.clamp(min=1e-4, max=1e4)
    init = predictor.init_model(image01, depth)
    return predictor.gaussian_composer(
        delta=deltas.unflatten(1, (14, 2)),
        base_values=init.gaussian_base_values,
        global_scale=init.global_scale,
    )


def unproject(gaussians_ndc: Gaussians3D, f_px: float, width: int, height: int) -> Gaussians3D:
    """NDC -> metric camera space (OpenCV axes), as in `sharp predict`."""
    intrinsics = torch.tensor(
        [[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
    )
    intrinsics[0] *= IMAGE_RES / width
    intrinsics[1] *= IMAGE_RES / height
    return unproject_gaussians(gaussians_ndc, torch.eye(4), intrinsics, (IMAGE_RES, IMAGE_RES))


def _as_tuple(out: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(out, torch.Tensor):
        return (out,)
    return tuple(out)


def tail_inputs(body: torch.Tensor, lat0: torch.Tensor, wy: int, wx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Crops of the depth body (384 grid) and merged latent (96 grid) for the depth_tail
    window starting at (wy, wx) on the 768 grid."""
    w = TILES.window
    return (
        body[..., wy // 2 : (wy + w) // 2, wx // 2 : (wx + w) // 2],
        lat0[..., wy // 8 : (wy + w) // 8, wx // 8 : (wx + w) // 8],
    )


def all_tail_inputs(body: torch.Tensor, lat0: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [tail_inputs(body, lat0, wy, wx) for _, _, wy, wx in TILES.windows()]


def stitch_depth_tail(windows: list[torch.Tensor]) -> torch.Tensor:
    """Keep each window's tile (dropping the halo) and assemble [1, 2, 1536, 1536]."""
    disparity = torch.empty(1, 2, IMAGE_RES, IMAGE_RES)
    t2 = 2 * TILES.tile
    for window, (ty, tx, wy, wx) in zip(windows, TILES.windows(), strict=True):
        oy, ox = 2 * (ty - wy), 2 * (tx - wx)  # tile offset inside the 1536-scale window
        disparity[..., 2 * ty : 2 * ty + t2, 2 * tx : 2 * tx + t2] = window[..., oy : oy + t2, ox : ox + t2]
    return disparity


def run_depth_tail(
    runner: StageRunner,
    body: torch.Tensor,
    lat0: torch.Tensor,
    timed: Callable[[str, Callable[[], Any]], Any] = lambda _, fn: fn(),
) -> torch.Tensor:
    """Run depth_tail per window and stitch the tiles into [1, 2, 1536, 1536]."""
    return stitch_depth_tail(
        [_as_tuple(timed("depth_tail", lambda: runner(*args)))[0] for args in all_tail_inputs(body, lat0)]
    )


@torch.no_grad()
def run_staged(
    predictor: RGBGaussianPredictor,
    runners: dict[str, StageRunner],
    image: np.ndarray,
    f_px: float,
) -> tuple[Gaussians3D, dict[str, torch.Tensor], dict[str, float]]:
    """Run the stages + glue. Returns metric Gaussians, stage outputs, seconds per step."""
    layout = SpnLayout.of(predictor)
    timings: dict[str, float] = {}
    outputs: dict[str, torch.Tensor] = {}

    def timed(name: str, fn: Callable[[], Any]) -> Any:
        t = time.perf_counter()
        result = fn()
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - t
        return result

    image01, disparity_factor = timed("preprocess", lambda: preprocess(image, f_px))
    patches, lowres = timed("patching", lambda: make_vit_inputs(image01, layout))

    enc, lat0, lat1 = [], [], []
    for i in range(layout.num_patches):
        e, l0, l1 = _as_tuple(timed("patch_vit", lambda: runners["patch_vit"](patches[i : i + 1])))
        enc.append(e)
        if i < layout.n0:  # SPN only merges latents from the full-resolution patches.
            lat0.append(l0)
            lat1.append(l1)
    outputs["patch_enc"] = torch.cat(enc)
    outputs["patch_lat0"] = torch.cat(lat0)
    outputs["patch_lat1"] = torch.cat(lat1)
    (outputs["image_enc"],) = _as_tuple(timed("image_vit", lambda: runners["image_vit"](lowres)))

    body, *features = _as_tuple(
        timed(
            "depth_decoder",
            lambda: runners["depth_decoder"](
                outputs["patch_enc"], outputs["patch_lat0"], outputs["patch_lat1"], outputs["image_enc"]
            ),
        )
    )
    outputs["depth_body"] = body
    for i, f in enumerate(features):
        outputs[f"feature{i}"] = f
    disparity = run_depth_tail(runners["depth_tail"], body, features[0], timed)
    outputs["disparity"] = disparity

    (deltas,) = _as_tuple(
        timed(
            "gaussian_decoder",
            lambda: runners["gaussian_decoder"](image01, disparity, disparity_factor, *features),
        )
    )
    outputs["deltas"] = deltas

    height, width = image.shape[:2]
    gaussians = timed(
        "compose",
        lambda: unproject(compose(predictor, image01, disparity, disparity_factor, deltas), f_px, width, height),
    )
    return gaussians, outputs, timings


@torch.no_grad()
def run_monolithic(predictor: RGBGaussianPredictor, image: np.ndarray, f_px: float) -> Gaussians3D:
    """The unmodified ml-sharp forward pass, as the golden reference."""
    image01, disparity_factor = preprocess(image, f_px)
    height, width = image.shape[:2]
    return unproject(predictor(image01, disparity_factor), f_px, width, height)


def compare(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.double(), b.double()
    err = (a - b).abs()
    return {
        "max_abs": err.max().item(),
        "mean_abs": err.mean().item(),
        "rel": (err.norm() / b.norm().clamp(min=1e-12)).item(),
    }


def compare_gaussians(a: Gaussians3D, b: Gaussians3D) -> dict[str, dict[str, float]]:
    return {field: compare(getattr(a, field), getattr(b, field)) for field in Gaussians3D._fields}
