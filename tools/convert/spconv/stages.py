"""SHARP split into static-shape stages for LiteRT (PLAN.md §4.2).

Each stage is a thin nn.Module that reuses the predictor's own submodules and
weights, so the staged pipeline computes exactly what RGBGaussianPredictor.forward
computes. All tensors at stage boundaries are NCHW float32.

    image (C++)    --> 35 patches [1,3,384,384], 1 low-res view [1,3,384,384]
    patch_vit  x35 --> enc [1,1024,24,24], lat0, lat1 (lat0/1 kept for the first n0 patches)
    image_vit  x1  --> enc [1,1024,24,24]
    depth_decoder  --> decoder state [1,256,384,384] + 5 encoder maps (lat0 kept at 96x96)
    depth_tail x16 --> disparity [1,2,416,416] per window; tiles make [1,2,1536,1536]
    gaussian_decoder --> deltas [1,28,768,768]  (14 attributes x 2 layers)
    compose        --> [1179648, 13] metric Gaussians, ready to sort and pack (.spscene)
"""

from __future__ import annotations

import dataclasses

import torch
from torch import nn

from sharp.models import RGBGaussianPredictor
from sharp.models.encoders.spn_encoder import merge
from sharp.models.initializer import _rescale_depth

from .vit4d import ViT4D

VIT_RES = 384
VIT_GRID = 24
VIT_DIM = 1024
IMAGE_RES = 1536
# (channels, stride vs IMAGE_RES) of the 5 encoder maps passed from depth_decoder to
# gaussian_decoder. The first is the merged block-5 latent at 96x96, which
# gaussian_decoder upsamples itself (to 256@768, 600 MB in fp32, if it were passed).
ENCODER_FEATURES = ((1024, 16), (256, 4), (512, 8), (1024, 16), (1024, 32))


@dataclasses.dataclass(frozen=True)
class SpnLayout:
    """How the 1536/768/384 pyramid is cut into ViT patches."""

    n0: int  # patches at 1536 (5x5 with overlap, 4x4 without)
    n1: int  # patches at 768 (3x3 / 2x2)
    padding: int  # tokens trimmed at interior patch edges when merging

    @property
    def num_patches(self) -> int:
        return self.n0 + self.n1 + 1

    @staticmethod
    def of(predictor: RGBGaussianPredictor) -> SpnLayout:
        if _spn(predictor).use_patch_overlap:
            return SpnLayout(n0=25, n1=9, padding=3)
        return SpnLayout(n0=16, n1=4, padding=0)


def _spn(predictor: RGBGaussianPredictor):
    return predictor.monodepth_model.monodepth_predictor.encoder


class PatchViT(nn.Module):
    """DINOv2-L patch encoder, one 384x384 patch per call (4D-only form, see vit4d)."""

    def __init__(self, predictor: RGBGaussianPredictor):
        super().__init__()
        spn = _spn(predictor)
        self.ids = spn.patch_intermediate_features_ids[:2]
        self.vit = ViT4D(spn.patch_encoder, self.ids)

    def forward(self, patch: torch.Tensor):
        enc, features = self.vit(patch)
        return enc, features[self.ids[0]], features[self.ids[1]]


class ImageViT(nn.Module):
    """DINOv2-L image encoder on the 384x384 global view (4D-only form)."""

    def __init__(self, predictor: RGBGaussianPredictor):
        super().__init__()
        self.vit = ViT4D(_spn(predictor).image_encoder, None)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.vit(image)[0]


class DepthDecoder(nn.Module):
    """SPN merge/upsample/fuse, DPT depth decoder and 2-layer disparity head."""

    def __init__(self, predictor: RGBGaussianPredictor):
        super().__init__()
        mono = predictor.monodepth_model.monodepth_predictor
        self.spn = mono.encoder
        self.decoder = mono.decoder
        self.head = mono.head
        self.layout = SpnLayout.of(predictor)

    def forward(
        self,
        patch_enc: torch.Tensor,  # [num_patches, 1024, 24, 24]
        patch_lat0: torch.Tensor,  # [n0, 1024, 24, 24]
        patch_lat1: torch.Tensor,  # [n0, 1024, 24, 24]
        image_enc: torch.Tensor,  # [1, 1024, 24, 24]
    ):
        spn, n0, n1, pad = self.spn, self.layout.n0, self.layout.n1, self.layout.padding
        lat0 = merge(patch_lat0, batch_size=1, padding=pad)
        lat1 = merge(patch_lat1, batch_size=1, padding=pad)
        x0 = merge(patch_enc[:n0], batch_size=1, padding=pad)
        x1 = merge(patch_enc[n0 : n0 + n1], batch_size=1, padding=2 * pad)
        x2 = patch_enc[n0 + n1 :]

        x2 = spn.upsample2(x2)
        lowres = spn.fuse_lowres(torch.cat((x2, spn.upsample_lowres(image_enc)), dim=1))
        f1, f2, f3, f4 = spn.upsample_latent1(lat1), spn.upsample0(x0), spn.upsample1(x1), lowres

        # MultiresConvDecoder.forward, from the lowest resolution up to level 1 before
        # its 2x upsample; DepthTail does the rest per tile.
        dec = self.decoder
        x = dec.fusions[4](dec.convs[4](f4))
        x = dec.fusions[3](x, dec.convs[3](f3))
        x = dec.fusions[2](x, dec.convs[2](f2))
        fusion1 = dec.fusions[1]
        x = fusion1.resnet2(x + fusion1.resnet1(dec.convs[1](f1)))
        # lat0 stays at 96x96: upsample_latent0 is pointwise (1x1 conv, then 2x2
        # stride-2 transposed convs), so each consumer upsamples just what it needs.
        return x, lat0, f1, f2, f3, f4


@dataclasses.dataclass(frozen=True)
class TileLayout:
    """Tiles of the 768x768 level-0 decoder grid processed by DepthTail.

    Each call sees a WINDOW = TILE + 2*HALO square, clamped inside the grid instead
    of padded, so convolutions at the true image border see the same zero padding as
    the untiled model. The tail's receptive field is 6 px at 768 (4 convs in the
    level-0 fusion, 1 in the head, 1 at 1536); HALO = 8 also keeps every window on
    the 96x96 latent grid (stride 8).
    """

    grid: int = 768
    tile: int = 192
    halo: int = 8

    @property
    def window(self) -> int:
        return self.tile + 2 * self.halo

    def windows(self) -> list[tuple[int, int, int, int]]:
        """(tile_y, tile_x, window_y, window_x) in 768-grid pixels, row-major."""
        starts = [min(max(t - self.halo, 0), self.grid - self.window) for t in range(0, self.grid, self.tile)]
        tiles = range(0, self.grid, self.tile)
        return [(ty, tx, sy, sx) for ty, sy in zip(tiles, starts) for tx, sx in zip(tiles, starts)]


TILES = TileLayout()


class DepthTail(nn.Module):
    """Level-0 decoder fusion and disparity head on one window of the 768 grid."""

    def __init__(self, predictor: RGBGaussianPredictor):
        super().__init__()
        mono = predictor.monodepth_model.monodepth_predictor
        self.upsample_latent0 = mono.encoder.upsample_latent0
        self.decoder = mono.decoder
        self.head = mono.head

    def forward(
        self,
        body: torch.Tensor,  # [1, 256, W/2, W/2] crop of DepthDecoder's 384x384 output
        lat0: torch.Tensor,  # [1, 1024, W/8, W/8] crop of the merged 96x96 latent
    ) -> torch.Tensor:
        dec = self.decoder
        fusion1 = dec.fusions[1]
        x = fusion1.out_conv(fusion1.deconv(body))
        x = dec.fusions[0](x, dec.convs[0](self.upsample_latent0(lat0)))
        return self.head(x)  # [1, 2, 2W, 2W]


class GaussianDecoder(nn.Module):
    """Initializer feature input, Gaussian decoder and delta head."""

    def __init__(self, predictor: RGBGaussianPredictor):
        super().__init__()
        self.init = predictor.init_model
        self.decoder = predictor.feature_model
        self.head = predictor.prediction_head
        self.upsample_latent0 = predictor.monodepth_model.monodepth_predictor.encoder.upsample_latent0

    def forward(
        self,
        image: torch.Tensor,  # [1, 3, 1536, 1536] in [0, 1]
        disparity: torch.Tensor,  # [1, 2, 1536, 1536]
        disparity_factor: torch.Tensor,  # [1] = f_px / width
        lat0: torch.Tensor,  # [1, 1024, 96, 96] merged latent; upsampled here to 256@768
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
        f4: torch.Tensor,
    ) -> torch.Tensor:
        depth = disparity_factor[:, None, None, None] / disparity.clamp(min=1e-4, max=1e4)
        depth, _ = _rescale_depth(depth)
        features_in = self.init.prepare_feature_input(image, depth)
        f0 = self.upsample_latent0(lat0)
        image_features = self.decoder(features_in, encodings=[f0, f1, f2, f3, f4])
        # DirectPredictionHead unflattens to [1, 14, 2, H, W] and back; the GPU delegate
        # rejects 5D. Its output flattened over (attribute, layer) is exactly the two
        # convolutions concatenated on channels.
        return torch.cat(
            (
                self.head.geometry_prediction_head(image_features.geometry_features),
                self.head.texture_prediction_head(image_features.texture_features),
            ),
            dim=1,
        )


class Compose(nn.Module):
    """Base Gaussians from image and depth, plus the predicted deltas, unprojected to
    metric camera space (OpenCV axes) with the covariance composed: one row per
    Gaussian of x, y, z, cov xx, xy, xz, yy, yz, zz, r, g, b (linear), opacity.

    This is `compose` + `unproject` in pipeline.py, except that the covariance is kept
    as a matrix (ml-sharp decomposes it again for the PLY; the renderer wants it). With
    the principal point at the image centre the unprojection is diag(W / 2f, H / 2f, 1),
    passed in as `unproject_xy` = [[W / 2f, H / 2f]]. Elementwise and small matmuls
    only, so it runs on the CPU accelerator.
    """

    def __init__(self, predictor: RGBGaussianPredictor):
        super().__init__()
        self.init = predictor.init_model
        self.composer = predictor.gaussian_composer
        # Base NDC grid as constants (arange lowers to STABLEHLO_IOTA, which the LiteRT
        # runtime lacks).
        stride = self.init.stride
        centres = 2 * torch.arange(0.5 * stride, IMAGE_RES, stride) / IMAGE_RES - 1.0
        self.register_buffer("ndc_centres", centres, persistent=False)

    def forward(
        self,
        image: torch.Tensor,  # [1, 3, 1536, 1536] in [0, 1]
        disparity: torch.Tensor,  # [1, 2, 1536, 1536]
        disparity_factor: torch.Tensor,  # [1] = f_px / width
        deltas: torch.Tensor,  # [1, 28, 768, 768]
        unproject_xy: torch.Tensor,  # [1, 2]
    ) -> torch.Tensor:
        depth = disparity_factor[:, None, None, None] / disparity.clamp(min=1e-4, max=1e4)
        comp = self.composer
        layers, h, w = deltas.shape[1] // 14, deltas.shape[2], deltas.shape[3]
        # Everything below works on [B, C, L*h, w]: ml-sharp's [B, C, L, h, w] with the
        # layer axis folded into height. Both the initializer and the composer are
        # elementwise per Gaussian, and LiteRT cannot lower some ops (pow, broadcast_to)
        # on 5D tensors.
        inv_z, base_x, base_y, base_scales, base_colors, base_opacity, global_scale = self._base_values(
            image, depth, layers, h, w
        )

        delta = deltas.reshape(1, 14, layers * h, w)  # channel = attribute * layers + layer
        df = comp.delta_factor
        factor = torch.tensor([df.xy, df.xy, df.z], dtype=delta.dtype)[None, :, None, None]
        means = comp._mean_activation(torch.cat((base_x, base_y, inv_z), dim=1), factor * delta[:, :3])
        if comp.base_scale_on_predicted_mean:
            base_scales = base_scales * inv_z * means[:, 2:3]
        singular = comp._scale_activation(base_scales, delta[:, 3:6], comp.min_scale, comp.max_scale)
        base_quats = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=delta.dtype)[None, :, None, None]
        quats = comp._quaternion_activation(base_quats, delta[:, 6:10])
        colors = comp._color_activation(base_colors, delta[:, 10:13])
        opacities = comp._opacity_activation(base_opacity, delta[:, 13])

        rows = lambda t: t.permute(0, 2, 3, 1).reshape(-1, t.shape[1])  # noqa: E731  (layer, y, x) order
        means, singular, quats, colors = rows(means), rows(singular), rows(quats), rows(colors)
        if global_scale is not None:
            means, singular = global_scale * means, global_scale * singular
        opacities = opacities.reshape(-1, 1)

        scale = torch.cat((unproject_xy[0], torch.ones_like(unproject_xy[0, :1])))  # [3]
        means = means * scale
        # cov = (S R D)(S R D)^T with S = diag(scale), D = diag(singular values) and R
        # from the normalised quaternion, written out per component (ml-sharp's
        # rotation_matrices_from_quaternions builds an eye(), which LiteRT lowers to IOTA).
        q = quats / torch.linalg.vector_norm(quats, dim=1, keepdim=True)
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        r = (
            (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)),
            (2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)),
            (2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)),
        )
        d2 = singular * singular
        m = [[scale[i] * r[i][k] for k in range(3)] for i in range(3)]
        cov = lambda i, j: sum(m[i][k] * m[j][k] * d2[:, k] for k in range(3))  # noqa: E731
        upper = torch.stack((cov(0, 0), cov(0, 1), cov(0, 2), cov(1, 1), cov(1, 2), cov(2, 2)), dim=1)
        return torch.cat((means, upper, colors, opacities), dim=1)

    def _base_values(self, image: torch.Tensor, depth: torch.Tensor, layers: int, h: int, w: int):
        """MultiLayerInitializer.forward's base values in the folded layout, for the
        configuration SHARP ships (surface_* depth layers); anything else is refused."""
        ini = self.init
        assert ini.num_layers == layers == 2, ini.num_layers
        assert ini.first_layer_depth_option in ("surface_min", "surface_max"), ini.first_layer_depth_option
        assert ini.rest_layer_depth_option in ("surface_min", "surface_max"), ini.rest_layer_depth_option
        stride, image_w = ini.stride, depth.shape[-1]
        assert image_w == depth.shape[-2] == IMAGE_RES and image_w // stride == w == h

        global_scale = None
        if ini.normalize_depth:
            depth, depth_factor = _rescale_depth(depth)
            global_scale = (1.0 / depth_factor).reshape(())

        def surface(d: torch.Tensor, mode: str) -> torch.Tensor:
            disparity = 1.0 / d
            if mode == "surface_min":
                return torch.max_pool2d(disparity, stride, stride)
            return -torch.max_pool2d(-disparity, stride, stride)

        following = depth if depth.shape[1] == 1 else depth[:, 1:]
        inv_z = torch.cat(
            (surface(depth[:, 0:1], ini.first_layer_depth_option), surface(following, ini.rest_layer_depth_option)),
            dim=2,
        )

        c = self.ndc_centres
        base_x = c[None, None, None, :].expand(1, 1, layers * h, w)
        base_y = torch.cat([c] * layers)[None, None, :, None].expand(1, 1, layers * h, w)
        base_scales = (1.0 / inv_z) * (2 * ini.scale_factor * stride / float(image_w))

        pooled = torch.nn.functional.avg_pool2d(image, stride, stride)
        if ini.color_option == "first_layer":
            base_colors = torch.cat((pooled, torch.full_like(pooled, 0.5)), dim=2)
        elif ini.color_option == "all_layers":
            base_colors = torch.cat((pooled, pooled), dim=2)
        elif ini.color_option == "none":
            base_colors = torch.full((1, 3, layers * h, w), 0.5, dtype=depth.dtype)
        else:
            raise ValueError(ini.color_option)
        base_opacity = torch.full((1, layers * h, w), min(1.0 / layers, 0.5), dtype=depth.dtype)
        return inv_z, base_x, base_y, base_scales, base_colors, base_opacity, global_scale


STAGE_NAMES = ("patch_vit", "image_vit", "depth_decoder", "depth_tail", "gaussian_decoder", "compose")


def build_stages(predictor: RGBGaussianPredictor) -> dict[str, nn.Module]:
    return {
        "patch_vit": PatchViT(predictor).eval(),
        "image_vit": ImageViT(predictor).eval(),
        "depth_decoder": DepthDecoder(predictor).eval(),
        "depth_tail": DepthTail(predictor).eval(),
        "gaussian_decoder": GaussianDecoder(predictor).eval(),
        "compose": Compose(predictor).eval(),
    }


def calls_per_photo(name: str, layout: SpnLayout) -> int:
    return {"patch_vit": layout.num_patches, "depth_tail": len(TILES.windows())}.get(name, 1)


def sample_inputs(name: str, layout: SpnLayout) -> tuple[torch.Tensor, ...]:
    """Static-shape example inputs, used for export tracing."""
    feat = lambda n: torch.randn(n, VIT_DIM, VIT_GRID, VIT_GRID)  # noqa: E731
    if name in ("patch_vit", "image_vit"):
        return (torch.rand(1, 3, VIT_RES, VIT_RES) * 2 - 1,)
    if name == "depth_decoder":
        return (feat(layout.num_patches), feat(layout.n0), feat(layout.n0), feat(1))
    if name == "depth_tail":
        w = TILES.window
        return (torch.randn(1, 256, w // 2, w // 2), torch.randn(1, VIT_DIM, w // 8, w // 8))
    if name == "gaussian_decoder":
        r = IMAGE_RES
        return (
            torch.rand(1, 3, r, r),
            torch.rand(1, 2, r, r) + 0.1,
            torch.tensor([1.0]),
            *(torch.randn(1, c, r // s, r // s) for c, s in ENCODER_FEATURES),
        )
    if name == "compose":
        r = IMAGE_RES
        return (
            torch.rand(1, 3, r, r),
            torch.rand(1, 2, r, r) + 0.1,
            torch.tensor([1.0]),
            torch.randn(1, 28, r // 2, r // 2) * 0.1,
            torch.tensor([[0.6, 0.3]]),
        )
    raise KeyError(name)
