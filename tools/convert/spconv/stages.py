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
    compose (C++)  --> 1,179,648 Gaussians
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


STAGE_NAMES = ("patch_vit", "image_vit", "depth_decoder", "depth_tail", "gaussian_decoder")


def build_stages(predictor: RGBGaussianPredictor) -> dict[str, nn.Module]:
    return {
        "patch_vit": PatchViT(predictor).eval(),
        "image_vit": ImageViT(predictor).eval(),
        "depth_decoder": DepthDecoder(predictor).eval(),
        "depth_tail": DepthTail(predictor).eval(),
        "gaussian_decoder": GaussianDecoder(predictor).eval(),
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
    raise KeyError(name)
