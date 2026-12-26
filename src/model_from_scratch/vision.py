"""Vision front-end for a vision-language model (VLM), OpenVLA style.

A modern VLM has three parts (OpenVLA, arXiv:2406.09246, Section 3.1):

1. a visual encoder that turns an image into patch embeddings,
2. a projector (small 2-layer MLP) mapping those embeddings into the
   language model's embedding space,
3. the LLM backbone, which then sees image tokens + text tokens as one
   sequence and is trained with next-token prediction.

OpenVLA's Prismatic backbone fuses two pretrained encoders (SigLIP for
semantic features, DINOv2 for spatial features) by concatenating their
per-patch features channel-wise before the projector. ``DualEncoderFusion``
implements that fusion; ``PatchEmbed`` is a from-scratch ViT patchifier so
the whole path can run without pretrained weights.

Image-token count formula (square image H, patch size P):
    num_image_tokens = (H / P) ** 2
Attention cost grows quadratically in total sequence length, which is why
OpenVLA found 384px inputs took ~3x longer to train than 224px with no
measured gain on their robot tasks.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def num_image_tokens(image_size: int, patch_size: int) -> int:
    if image_size % patch_size != 0:
        raise ValueError("image_size must be divisible by patch_size")
    return (image_size // patch_size) ** 2


class PatchEmbed(nn.Module):
    """Split an image into patches and linearly embed each one (ViT style).

    Input:  (batch, channels, H, W)
    Output: (batch, num_patches, embed_dim)
    """

    def __init__(self, image_size: int = 224, patch_size: int = 14,
                 in_channels: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_image_tokens(image_size, patch_size), embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                    # (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)    # (B, num_patches, D)
        return x + self.pos_embed[:, : x.size(1)]


class DualEncoderFusion(nn.Module):
    """Concatenate two encoders' patch features channel-wise (SigLIP+DINOv2).

    Both encoders must emit the same number of patches. Output dim is the
    sum of the two input dims.
    """

    def forward(self, feats_a: torch.Tensor, feats_b: torch.Tensor) -> torch.Tensor:
        if feats_a.shape[:2] != feats_b.shape[:2]:
            raise ValueError("encoders must agree on batch and patch count")
        return torch.cat([feats_a, feats_b], dim=-1)


class VisionProjector(nn.Module):
    """2-layer MLP projector: vision dim -> LLM hidden dim (GELU between)."""

    def __init__(self, vision_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def splice_image_tokens(
    text_embeds: torch.Tensor, image_embeds: torch.Tensor
) -> torch.Tensor:
    """Prepend projected image tokens to text embeddings.

    Returns (batch, num_image_tokens + seq_len, hidden_dim) -- the single
    sequence the LLM backbone consumes.
    """
    if text_embeds.size(0) != image_embeds.size(0):
        raise ValueError("batch mismatch between text and image embeddings")
    if text_embeds.size(-1) != image_embeds.size(-1):
        raise ValueError("hidden dim mismatch: project image features first")
    return torch.cat([image_embeds, text_embeds], dim=1)
