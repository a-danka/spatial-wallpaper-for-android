"""Pack a SHARP PLY into a `.spscene` file the wallpaper renderer loads (PLAN.md §5.4).

Version 1, little-endian, laid out so the splat array can be uploaded to a Vulkan
storage buffer as-is (std430, 2 x uvec4 = 32 bytes per splat):

    header (64 bytes)
        char[4]  magic "SPSC"
        u32      version (1)
        u32      splat count
        f32      focal length (px, of the source image)
        u32      image width, image height (px)
        f32      depth near (q0.001), focus (max(2 m, q0.1)), far (q0.999) in metres
        f32      max lateral eye offset, max medial (dolly) offset in metres (SHARP budget)
        u32      colour space (1 = linear sRGB primaries)
        f32      covariance scale: stored covariance = true covariance (m^2) * scale
        pad to 64 bytes
    splats, sorted back to front (largest z first), 8 x u32 each
        f32 x 3      x, y, z        (metres, OpenCV camera: x right, y down, z forward)
        f16 x 6      cov xx, xy, xz, yy, yz, zz  (times the covariance scale)
        f16 x 4      r, g, b (linear), opacity

The camera only moves a few centimetres and always looks at the focus point, so a
single back-to-front order by depth stays (nearly) valid for every frame and the
renderer never sorts (PLAN.md §5.2). For the same reason splats that stay hidden from
every reachable eye can be dropped here (`occlusion_threshold`, see prune.py).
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
VERSION = 1
HEADER_BYTES = 64
SPLAT_BYTES = 32
MIN_OPACITY = 1.0 / 255.0
MIN_DEPTH_FOCUS = 2.0  # PinholeCameraModel.min_depth_focus
FP16_TARGET_MAX = 16384.0  # largest stored covariance entry, well inside fp16 range


@dataclasses.dataclass
class SceneInfo:
    count: int
    pruned: int
    occluded: int
    f_px: float
    width: int
    height: int
    depth_near: float
    focus: float
    depth_far: float
    max_lateral: float
    max_medial: float
    cov_scale: float
    cov_rel_error_p50: float
    cov_rel_error_p99: float
    not_positive_definite: int
    bytes: int


def write_scene(
    ply: Path,
    out: Path,
    occlusion_threshold: float = 0.0,
    occlusion_grid: int = 5,
    screen_aspect: float | None = None,
    log=None,
) -> SceneInfo:
    """Packs `ply` into `out`. With occlusion_threshold > 0, also drops splats whose
    contribution alpha * T never reaches it from any of occlusion_grid^2 eyes spanning
    the full lateral motion box (needs the renderer-matching tile renderer in prune.py).
    With screen_aspect (width / height), splats that never reach the part of the image
    a screen of that shape shows (cover fit) are dropped too; the scene is then only
    for screens of that aspect."""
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

    occluded = 0
    if occlusion_threshold > 0.0 or screen_aspect:
        from .prune import Camera, eye_grid, max_contribution

        device = "cuda" if torch.cuda.is_available() else "cpu"
        crop = Camera.cover_crop(width, height, screen_aspect) if screen_aspect else None
        cam = Camera(width, height, f_px, max(MIN_DEPTH_FOCUS, focus_q), crop)
        best = max_contribution(
            *(t.float().to(device) for t in (means, covs, opacities, colors)),
            cam,
            eye_grid(float(max_offset[0]), occlusion_grid),
            log=log,
        ).cpu()
        visible = best >= occlusion_threshold if occlusion_threshold > 0.0 else best > 0.0
        occluded = int((~visible).sum())
        means, covs, opacities, colors = means[visible], covs[visible], opacities[visible], colors[visible]

    c = covs.double().numpy()
    upper = np.stack((c[:, 0, 0], c[:, 0, 1], c[:, 0, 2], c[:, 1, 1], c[:, 1, 2], c[:, 2, 2]), axis=1)
    # A power-of-two scale that puts the largest entry near FP16_TARGET_MAX keeps
    # small splats' variances out of fp16's subnormal range as far as possible.
    cov_scale = float(2.0 ** np.floor(np.log2(FP16_TARGET_MAX / np.abs(upper).max())))
    upper16 = (upper * cov_scale).astype(np.float16)

    # Round-trip check: relative error and positive-definiteness of the stored covariances.
    back = upper16.astype(np.float64) / cov_scale
    full = np.empty_like(c)
    full[:, 0, 0], full[:, 0, 1], full[:, 0, 2] = back[:, 0], back[:, 1], back[:, 2]
    full[:, 1, 0], full[:, 1, 1], full[:, 1, 2] = back[:, 1], back[:, 3], back[:, 4]
    full[:, 2, 0], full[:, 2, 1], full[:, 2, 2] = back[:, 2], back[:, 4], back[:, 5]
    rel = np.linalg.norm(full - c, axis=(1, 2)) / np.linalg.norm(c, axis=(1, 2))
    not_pd = int((np.linalg.eigvalsh(full)[:, 0] <= 0).sum())

    n = means.shape[0]
    words = np.zeros((n, 8), dtype=np.uint32)
    words[:, 0:3] = means.numpy().astype(np.float32).view(np.uint32)
    halves = np.concatenate(
        (upper16, colors.numpy().astype(np.float16), opacities.numpy().astype(np.float16)[:, None]), axis=1
    )  # 6 cov + 3 colour + opacity = 10 halves = 5 words
    words[:, 3:8] = halves.view(np.uint16).reshape(n, 5, 2).astype(np.uint32) @ np.array([1, 1 << 16], np.uint32)

    header = struct.pack(
        "<4sIIfIIfffffIf",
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
        cov_scale,
    ).ljust(HEADER_BYTES, b"\0")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(header)
        f.write(words.tobytes())
    return SceneInfo(
        count=n,
        pruned=int((~keep).sum()),
        occluded=occluded,
        f_px=f_px,
        width=width,
        height=height,
        depth_near=near,
        focus=max(MIN_DEPTH_FOCUS, focus_q),
        depth_far=far,
        max_lateral=float(max_offset[0]),
        max_medial=float(max_offset[2]),
        cov_scale=cov_scale,
        cov_rel_error_p50=float(np.percentile(rel, 50)),
        cov_rel_error_p99=float(np.percentile(rel, 99)),
        not_positive_definite=not_pd,
        bytes=out.stat().st_size,
    )


def read_scene(path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """Header fields and float32 splat tensors (means, covs [N, 3, 3] in m^2, colors, opacities)."""
    data = Path(path).read_bytes()
    fields = struct.unpack_from("<4sIIfIIfffffIf", data)
    names = ("magic", "version", "count", "f_px", "width", "height", "depth_near", "focus", "depth_far",
             "max_lateral", "max_medial", "color_space", "cov_scale")
    header = dict(zip(names, fields))
    assert header["magic"] == MAGIC and header["version"] == VERSION, header
    n = header["count"]
    words = np.frombuffer(data, dtype=np.uint32, count=n * 8, offset=HEADER_BYTES).reshape(n, 8)
    means = words[:, 0:3].copy().view(np.float32)
    halves = words[:, 3:8].copy().view(np.uint16).reshape(n, 10).view(np.float16).astype(np.float32)
    c = halves[:, 0:6] / header["cov_scale"]
    covs = np.stack((c[:, [0, 1, 2]], c[:, [1, 3, 4]], c[:, [2, 4, 5]]), axis=1)
    return header, {
        "means": torch.from_numpy(means.copy()),
        "covs": torch.from_numpy(covs),
        "colors": torch.from_numpy(halves[:, 6:9].copy()),
        "opacities": torch.from_numpy(halves[:, 9].copy()),
    }
