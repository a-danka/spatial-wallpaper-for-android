"""Offline occlusion pruning for the wallpaper's bounded camera (PLAN.md §5.2 item 2).

The wallpaper eye only moves inside a known box in the z = 0 plane, always looking at
the focus point. So a splat that never contributes visibly from any reachable eye can
be dropped at pack time. This module renders the scene exactly as the Vulkan renderer
does (same projection, same alpha rule, same fixed back-to-front order), but front to
back in 16 x 16 tiles, and records each splat's largest contribution alpha * T to any
pixel. The same tile renderer also produces images, so the pruned scene can be checked
against the full one from eyes that were not used for pruning.

Torch on CUDA if available; CPU works but is slow.
"""

from __future__ import annotations

import dataclasses
import math

import torch

TILE = 16
MIN_ALPHA = 1.0 / 255.0
MAX_ALPHA = 0.999
CHUNK_ELEMENTS = 1 << 24  # tile-chunk working set: Kmax x 256 px per tile


@dataclasses.dataclass
class Camera:
    """SHARP's look-at model with the source image's intrinsics (principal point centred)."""

    width: int
    height: int
    f_px: float
    focus: float
    # Part of the source image that reaches the screen, (x0, y0, x1, y1) in source px.
    # Only tiles that overlap it are rendered, so splats seen only outside it score 0.
    crop: tuple[float, float, float, float] | None = None

    @staticmethod
    def cover_crop(width: int, height: int, aspect: float, margin: float = 2.0) -> tuple[float, float, float, float]:
        """Centred crop the renderer shows when it covers a screen of this width / height
        aspect with the source image (renderer.cpp: f = f_px * max(w / W, h / H))."""
        cw, ch = min(width, height * aspect), min(height, width / aspect)
        return (
            max(0.0, 0.5 * (width - cw) - margin),
            max(0.0, 0.5 * (height - ch) - margin),
            min(float(width), 0.5 * (width + cw) + margin),
            min(float(height), 0.5 * (height + ch) + margin),
        )

    def view(self, eye: tuple[float, float, float]) -> tuple[torch.Tensor, torch.Tensor]:
        """World -> camera rotation (rows right, down, front) and translation, as renderer.cpp lookAt."""
        e = torch.tensor(eye, dtype=torch.float64)
        front = torch.tensor([0.0, 0.0, self.focus], dtype=torch.float64) - e
        front = front / front.norm()
        up = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float64)
        right = torch.linalg.cross(front, up)
        right = right / right.norm()
        down = torch.linalg.cross(front, right)
        r = torch.stack((right, down, front))
        return r, -r @ e


def eye_grid(max_lateral: float, n: int) -> list[tuple[float, float, float]]:
    """n x n eyes covering the full lateral box [-L, L]^2 (intensity 1), corners included."""
    steps = [max_lateral * (2.0 * i / (n - 1) - 1.0) for i in range(n)] if n > 1 else [0.0]
    return [(x, y, 0.0) for y in steps for x in steps]


def _project(means, covs, opacities, cam: Camera, eye):
    """Per splat: pixel centre, conic (A, B, C), opacity and tile rectangle; invalid = culled."""
    r, t = cam.view(eye)
    r = r.to(means)
    p = means @ r.T + t.to(means)
    z = p[:, 2]
    valid = (z >= 0.01) & (opacities * 255.0 > 1.0)
    z = z.clamp_min(0.01)
    inv_z = 1.0 / z
    f = cam.f_px
    # J R Sigma R^T J^T with J = [[f/z, 0, -f x/z^2], [0, f/z, -f y/z^2]].
    jac = torch.zeros(means.shape[0], 2, 3, dtype=means.dtype, device=means.device)
    jac[:, 0, 0] = f * inv_z
    jac[:, 1, 1] = f * inv_z
    jac[:, 0, 2] = -f * p[:, 0] * inv_z * inv_z
    jac[:, 1, 2] = -f * p[:, 1] * inv_z * inv_z
    tr = jac @ r
    cov2 = tr @ covs @ tr.transpose(1, 2)
    a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]  # eps2d = 0, as the renderer
    det = a * c - b * b
    valid &= det > 0.0
    det = torch.where(valid, det, torch.ones_like(det))
    conic = torch.stack((c / det, -b / det, a / det), dim=1)
    centre = torch.stack((f * p[:, 0] * inv_z + 0.5 * cam.width, f * p[:, 1] * inv_z + 0.5 * cam.height), dim=1)

    # Axis-aligned bound of the ellipse out to where alpha < 1/255 (the renderer's quad
    # is larger by up to 1 px, but the fragment shader discards there).
    extent = torch.sqrt(2.0 * torch.log((255.0 * opacities).clamp_min(1.0 + 1e-6)))
    half = extent[:, None] * torch.sqrt(torch.stack((a, c), dim=1).clamp_min(0.0))
    lo = torch.floor((centre - half - 0.5) / TILE).long()
    hi = torch.floor((centre + half - 0.5) / TILE).long()
    tiles = (math.ceil(cam.width / TILE), math.ceil(cam.height / TILE))
    x0, y0, x1, y1 = cam.crop or (0.0, 0.0, float(cam.width), float(cam.height))
    lo[:, 0].clamp_(min=int(x0 // TILE))
    lo[:, 1].clamp_(min=int(y0 // TILE))
    hi[:, 0].clamp_(max=math.ceil(x1 / TILE) - 1)
    hi[:, 1].clamp_(max=math.ceil(y1 / TILE) - 1)
    valid &= (hi >= lo).all(dim=1)
    return centre, conic, valid, lo, hi, tiles


def _pairs(valid, lo, hi, tiles):
    """(tile, splat) pairs sorted by tile, then front to back (descending file index)."""
    idx = valid.nonzero().squeeze(1)
    lo, hi = lo[idx], hi[idx]
    span = hi - lo + 1
    count = span[:, 0] * span[:, 1]
    splat = torch.repeat_interleave(idx, count)
    start = torch.cumsum(count, 0) - count
    k = torch.arange(splat.shape[0], device=idx.device) - torch.repeat_interleave(start, count)
    w = torch.repeat_interleave(span[:, 0], count)
    tx = torch.repeat_interleave(lo[:, 0], count) + k % w
    ty = torch.repeat_interleave(lo[:, 1], count) + k // w
    tile = ty * tiles[0] + tx
    n = valid.shape[0]
    order = torch.argsort(tile * n + (n - 1 - splat))
    return tile[order], splat[order]


def render_view(means, covs, opacities, colors, cam: Camera, eye, want_image: bool):
    """Returns (max contribution per splat, linear RGB image [H, W, 3] or None)."""
    device = means.device
    centre, conic, valid, lo, hi, tiles = _project(means, covs, opacities, cam, eye)
    tile, splat = _pairs(valid, lo, hi, tiles)
    best = torch.zeros(means.shape[0], dtype=torch.float32, device=device)
    image = torch.zeros(tiles[1] * TILE, tiles[0] * TILE, 3, dtype=torch.float32, device=device) if want_image else None
    if tile.numel() == 0:
        return best, image

    uniq, counts = torch.unique_consecutive(tile, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    # Chunk tiles of similar depth complexity together so little of a chunk is padding.
    by_count = torch.argsort(counts)
    uniq, counts, starts = uniq[by_count], counts[by_count], starts[by_count]
    py, px = torch.meshgrid(torch.arange(TILE, device=device), torch.arange(TILE, device=device), indexing="ij")
    local = torch.stack((px.reshape(-1), py.reshape(-1)), dim=1).float() + 0.5  # pixel centres

    counts_cpu = counts.cpu().tolist()
    i = 0
    while i < len(counts_cpu):
        # Greedy chunk of consecutive tiles whose padded working set fits the budget.
        j, kmax = i, 0
        while j < len(counts_cpu):
            k2 = max(kmax, counts_cpu[j])
            if j > i and k2 * (j - i + 1) * TILE * TILE > CHUNK_ELEMENTS:
                break
            kmax, j = k2, j + 1
        nt = j - i
        t_ids, t_start, t_count = uniq[i:j], starts[i:j], counts[i:j]
        slot = torch.arange(kmax, device=device)
        mask = slot[None, :] < t_count[:, None]  # [nt, kmax]
        pair = (t_start[:, None] + slot[None, :]).clamp(max=tile.numel() - 1)
        s = splat[pair]  # [nt, kmax]
        origin = torch.stack(((t_ids % tiles[0]) * TILE, (t_ids // tiles[0]) * TILE), dim=1).float()
        pix = origin[:, None, :] + local[None, :, :]  # [nt, 256, 2]
        d = pix[:, None, :, :] - centre[s][:, :, None, :]  # [nt, kmax, 256, 2]
        cn = conic[s]
        power = -0.5 * (cn[..., 0, None] * d[..., 0] ** 2 + cn[..., 2, None] * d[..., 1] ** 2) - cn[..., 1, None] * d[..., 0] * d[..., 1]
        alpha = torch.clamp(opacities[s][..., None] * torch.exp(power), max=MAX_ALPHA)
        alpha = torch.where((power <= 0.0) & (alpha >= MIN_ALPHA) & mask[..., None], alpha, torch.zeros_like(alpha))
        del d, power
        # Transmittance in front of each splat (exclusive cumulative product, front to back).
        trans = torch.cumprod(1.0 - alpha, dim=1)
        trans = torch.cat((torch.ones_like(trans[:, :1]), trans[:, :-1]), dim=1)
        contrib = alpha * trans  # [nt, kmax, 256]
        del alpha, trans
        best.scatter_reduce_(0, s[mask], contrib.amax(dim=2)[mask], reduce="amax")
        if want_image:
            rgb = torch.einsum("tkp,tkc->tpc", contrib, colors[s] * mask[..., None])  # [nt, 256, 3]
            rgb = rgb.reshape(nt, TILE, TILE, 3)
            for n in range(nt):
                x0, y0 = int(origin[n, 0]), int(origin[n, 1])
                image[y0 : y0 + TILE, x0 : x0 + TILE] = rgb[n]
        del contrib
        i = j
    if image is not None:
        image = image[: cam.height, : cam.width]
    return best, image


def max_contribution(means, covs, opacities, colors, cam: Camera, eyes, log=None) -> torch.Tensor:
    """Largest alpha * T of each splat over all pixels of all eyes."""
    best = torch.zeros(means.shape[0], dtype=torch.float32, device=means.device)
    for n, eye in enumerate(eyes):
        b, _ = render_view(means, covs, opacities, colors, cam, eye, want_image=False)
        torch.maximum(best, b, out=best)
        if log:
            log(f"view {n + 1}/{len(eyes)} eye=({eye[0]:+.4f}, {eye[1]:+.4f}) visible so far {(best > 0).float().mean():.3f}")
    return best


def srgb8(linear: torch.Tensor) -> torch.Tensor:
    x = linear.clamp(0.0, 1.0)
    s = torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.pow(1.0 / 2.4) - 0.055)
    return torch.round(s * 255.0)


def psnr8(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((srgb8(a) - srgb8(b)) ** 2).mean().item()
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
