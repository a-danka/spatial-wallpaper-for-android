"""SHARP split into static-shape stages for LiteRT (PLAN.md §4.2).

Each stage is a thin nn.Module that reuses the predictor's own submodules and
weights, so the staged pipeline computes exactly what RGBGaussianPredictor.forward
computes. All tensors at stage boundaries are NCHW float32.

    image (C++)    --> 35 patches [1,3,384,384], 1 low-res view [1,3,384,384]
    patch_vit  x35 --> enc [1,1024,24,24], lat0, lat1 (lat0/1 kept for the first n0 patches)
    image_vit  x1  --> enc [1,1024,24,24]
    depth_decoder  --> disparity [1,2,1536,1536] + 5 encoder feature maps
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
# (channels, stride vs IMAGE_RES) of the 5 encoder feature maps passed from
# depth_decoder to gaussian_decoder. The 768x768x256 map alone is 600 MB in fp32.
ENCODER_FEATURES = ((256, 2), (256, 4), (512, 8), (1024, 16), (1024, 32))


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
        features = [
            spn.upsample_latent0(lat0),
            spn.upsample_latent1(lat1),
            spn.upsample0(x0),
            spn.upsample1(x1),
            lowres,
        ]
        disparity = self.head(self.decoder(features))
        return (disparity, *features)


class GaussianDecoder(nn.Module):
    """Initializer feature input, Gaussian decoder and delta head."""

    def __init__(self, predictor: RGBGaussianPredictor):
        super().__init__()
        self.init = predictor.init_model
        self.decoder = predictor.feature_model
        self.head = predictor.prediction_head

    def forward(
        self,
        image: torch.Tensor,  # [1, 3, 1536, 1536] in [0, 1]
        disparity: torch.Tensor,  # [1, 2, 1536, 1536]
        disparity_factor: torch.Tensor,  # [1] = f_px / width
        f0: torch.Tensor,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
        f4: torch.Tensor,
    ) -> torch.Tensor:
        depth = disparity_factor[:, None, None, None] / disparity.clamp(min=1e-4, max=1e4)
        depth, _ = _rescale_depth(depth)
        features_in = self.init.prepare_feature_input(image, depth)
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


STAGE_NAMES = ("patch_vit", "image_vit", "depth_decoder", "gaussian_decoder")


def build_stages(predictor: RGBGaussianPredictor) -> dict[str, nn.Module]:
    return {
        "patch_vit": PatchViT(predictor).eval(),
        "image_vit": ImageViT(predictor).eval(),
        "depth_decoder": DepthDecoder(predictor).eval(),
        "gaussian_decoder": GaussianDecoder(predictor).eval(),
    }


def sample_inputs(name: str, layout: SpnLayout) -> tuple[torch.Tensor, ...]:
    """Static-shape example inputs, used for export tracing."""
    feat = lambda n: torch.randn(n, VIT_DIM, VIT_GRID, VIT_GRID)  # noqa: E731
    if name in ("patch_vit", "image_vit"):
        return (torch.rand(1, 3, VIT_RES, VIT_RES) * 2 - 1,)
    if name == "depth_decoder":
        return (feat(layout.num_patches), feat(layout.n0), feat(layout.n0), feat(1))
    if name == "gaussian_decoder":
        r = IMAGE_RES
        return (
            torch.rand(1, 3, r, r),
            torch.rand(1, 2, r, r) + 0.1,
            torch.tensor([1.0]),
            *(torch.randn(1, c, r // s, r // s) for c, s in ENCODER_FEATURES),
        )
    raise KeyError(name)
