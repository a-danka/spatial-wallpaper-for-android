"""DINOv2-L ViT rewritten for the LiteRT GPU delegate.

timm's ViT keeps tokens as [B, N, C] and builds a 5D QKV tensor; the GPU delegate
rejects tensors above 4D, and lowers Linear on [1, N, C] with N as the batch, which
fails to compile. Here tokens live as an image, [1, C, 1, N], so every Linear is a
1x1 convolution, LayerNorm reduces over channels, and attention stays 4D. Weights
are shared with the original module; outputs match it to float rounding.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _conv_weight(linear: nn.Linear) -> torch.Tensor:
    return linear.weight[:, :, None, None]


# DINOv2's residual stream reaches |x| ~ 1200 on real photos (high-norm tokens), so
# (x - mean)^2 hits 1.4e6, beyond fp16's 65504: on the fp16 GPU path the variance became
# inf and every LayerNorm output collapsed to its bias. Normalising x / 32 instead is the
# same function (eps scaled to match) and keeps the squares below ~1400 (overflow only
# past |x| ~ 8000).
_LN_SCALE = 32.0


def _layer_norm(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
    """LayerNorm over the channel dim of [1, C, 1, N], safe for fp16 arithmetic."""
    x = x * (1.0 / _LN_SCALE)
    centered = x - x.mean(dim=1, keepdim=True)
    var = (centered * centered).mean(dim=1, keepdim=True)
    x = centered * torch.rsqrt(var + norm.eps / (_LN_SCALE * _LN_SCALE))
    return x * norm.weight[None, :, None, None] + norm.bias[None, :, None, None]


def _linear(x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    return F.conv2d(x, _conv_weight(linear), linear.bias)


class ViT4D(nn.Module):
    """Same forward contract as sharp's TimmViT, without the classifier head:
    returns ([1, C, 24, 24] final features, {block id: [1, C, 24, 24] pre-norm features})."""

    def __init__(self, vit: nn.Module, feature_ids: list[int] | None):
        super().__init__()
        self.vit = vit
        self.feature_ids = set(feature_ids or ())
        self.grid = vit.patch_embed.grid_size
        assert vit.num_prefix_tokens == 1 and not vit.no_embed_class and not vit.dynamic_img_size

    def _attention(self, x: torch.Tensor, attn: nn.Module) -> torch.Tensor:
        _, channels, _, tokens = x.shape
        heads, head_dim = attn.num_heads, attn.head_dim
        q, k, v = _linear(x, attn.qkv).split(channels, dim=1)  # each [1, C, 1, N]
        q = q.reshape(heads, head_dim, tokens).unsqueeze(0)  # [1, H, D, N]
        k = k.reshape(heads, head_dim, tokens).unsqueeze(0)
        v = v.reshape(heads, head_dim, tokens).unsqueeze(0)
        scores = torch.matmul(q.transpose(2, 3) * attn.scale, k)  # [1, H, N, N]
        weights = scores.softmax(dim=-1)
        out = torch.matmul(v, weights.transpose(2, 3))  # [1, H, D, N]
        return _linear(out.reshape(1, channels, 1, tokens), attn.proj)

    def _tokens_to_grid(self, x: torch.Tensor) -> torch.Tensor:
        """Drop the class token and fold [1, C, 1, 1+HW] into [1, C, H, W]."""
        return x[..., 1:].reshape(1, x.shape[1], *self.grid)

    def forward(self, image: torch.Tensor):
        vit = self.vit
        x = vit.patch_embed.proj(image)  # [1, C, 24, 24]
        channels = x.shape[1]
        x = x.reshape(1, channels, 1, -1)
        cls = vit.cls_token.reshape(1, channels, 1, 1)
        x = torch.cat((cls, x), dim=3)
        x = x + vit.pos_embed.permute(0, 2, 1).unsqueeze(2)

        features = {}
        for idx, block in enumerate(vit.blocks):
            x = x + self._attention(_layer_norm(x, block.norm1), block.attn) * block.ls1.gamma[None, :, None, None]
            h = _linear(_layer_norm(x, block.norm2), block.mlp.fc1)
            h = _linear(F.gelu(h), block.mlp.fc2)
            x = x + h * block.ls2.gamma[None, :, None, None]
            if idx in self.feature_ids:
                features[idx] = self._tokens_to_grid(x)
        return self._tokens_to_grid(_layer_norm(x, vit.norm)), features
