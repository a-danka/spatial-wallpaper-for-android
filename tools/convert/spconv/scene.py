"""Pack a SHARP PLY into a `.spscene` file the wallpaper renderer loads (PLAN.md §5.4).

Version 0, little-endian, laid out so the splat array can be uploaded to a Vulkan
storage buffer as-is (std430, 4 x vec4 per splat):

    header (64 bytes)
        char[4]  magic "SPSC"
        u32      version (0)
        u32      splat count
        f32      focal length (px, of the source image)
        u32      image width, image height (px)
        f32      depth near (q0.001), focus (max(2 m, q0.1)), far (q0.999) in metres
        f32      max lateral eye offset, max medial (dolly) offset in metres (SHARP budget)
        u32      colour space (1 = linear sRGB primaries)
        pad to 64 bytes
    splats, sorted back to front (largest z first)
        vec4  x, y, z, opacity              (metres, OpenCV camera: x right, y down, z forward)
        vec4  cov xx, xy, xz, yy            (3D covariance, m^2)
        vec4  cov yz, zz, 0, 0
        vec4  r, g, b, 0                    (linear)

The camera only moves a few centimetres and always looks at the focus point, so a
single back-to-front order by depth stays (nearly) valid for every frame and the
renderer never sorts (PLAN.md §5.2).
"""

from __future__ import annotations

import dataclasses
import struct
from pathlib import Path

import numpy as np
import torch

from sharp.utils.camera import TrajectoryParams, _compute_depth_quantiles, compute_max_offset
from sharp.utils.gaussians import compose_covariance_matrices, load_ply

MAGIC = b"SPSC"
VERSION = 0
HEADER_BYTES = 64
MIN_OPACITY = 1.0 / 255.0
MIN_DEPTH_FOCUS = 2.0  # PinholeCameraModel.min_depth_focus


@dataclasses.dataclass
class SceneInfo:
    count: int
    pruned: int
    f_px: float
    width: int
    height: int
    depth_near: float
    focus: float
    depth_far: float
    max_lateral: float
    max_medial: float
    bytes: int


def write_scene(ply: Path, out: Path) -> SceneInfo:
    gaussians, meta = load_ply(ply)  # colours come back linear
    width, height = (int(v) for v in meta.resolution_px)
    f_px = float(meta.focal_length_px)

    # Camera metadata from the full scene, exactly as SHARP's renderer computes it.
    near, focus_q, far = _compute_depth_quantiles(gaussians.mean_vectors[0], torch.eye(4))
    max_offset = compute_max_offset(gaussians, TrajectoryParams(), (width, height), f_px)

    keep = gaussians.opacities[0] >= MIN_OPACITY
    means = gaussians.mean_vectors[0][keep]
    covs = compose_covariance_matrices(gaussians.quaternions[0][keep], gaussians.singular_values[0][keep])
    opacities = gaussians.opacities[0][keep]
    colors = gaussians.colors[0][keep]

    order = torch.argsort(means[:, 2], descending=True)  # back to front
    means, covs, opacities, colors = means[order], covs[order], opacities[order], colors[order]

    n = means.shape[0]
    splats = np.zeros((n, 16), dtype=np.float32)
    splats[:, 0:3] = means.numpy()
    splats[:, 3] = opacities.numpy()
    c = covs.numpy()
    splats[:, 4:8] = np.stack((c[:, 0, 0], c[:, 0, 1], c[:, 0, 2], c[:, 1, 1]), axis=1)
    splats[:, 8:10] = np.stack((c[:, 1, 2], c[:, 2, 2]), axis=1)
    splats[:, 12:15] = colors.numpy()

    header = struct.pack(
        "<4sIIfIIfffffI",
        MAGIC,
        VERSION,
        n,
        f_px,
        width,
        height,
        near,
        max(MIN_DEPTH_FOCUS, focus_q),
        far,
        float(max_offset[0]),
        float(max_offset[2]),
        1,
    ).ljust(HEADER_BYTES, b"\0")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(header)
        f.write(splats.tobytes())
    return SceneInfo(
        count=n,
        pruned=int((~keep).sum()),
        f_px=f_px,
        width=width,
        height=height,
        depth_near=near,
        focus=max(MIN_DEPTH_FOCUS, focus_q),
        depth_far=far,
        max_lateral=float(max_offset[0]),
        max_medial=float(max_offset[2]),
        bytes=out.stat().st_size,
    )
