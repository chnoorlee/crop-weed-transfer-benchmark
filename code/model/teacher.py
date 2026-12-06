"""
SegField Teacher Model
======================
SAM encoder (via SAMEncoderWrapper) + FAA adapters + dense upsampling decoder.
This is the full teacher we train in Stage 1.

Uses SAMEncoderWrapper for robust SAM integration with:
  - Automatic checkpoint download
  - Strict official checkpoint loading
  - Proper training/eval mode handling for frozen backbones
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict

from .sam_wrapper import SAMEncoderWrapper, build_sam_with_faa


class DenseDecoder(nn.Module):
    """Two upsampling stages from the final ViT grid; no feature pyramid."""

    def __init__(self, in_channels: int, out_channels: int = 256, num_classes: int = 4):
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, 1)
        self.up1 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(out_channels, num_classes, 1)

    def forward(self, x: torch.Tensor, H: int, W: int,
                grid_size: Tuple[int, int]) -> torch.Tensor:
        """
        Args:
            x: (B, N, C) — ViT patch features
            H, W: original input resolution
        Returns:
            logits: (B, num_classes, H, W)
        """
        B, N, C_in = x.shape
        feat_h, feat_w = grid_size
        if feat_h * feat_w != N:
            raise ValueError("Decoder grid does not match the number of ViT tokens")

        x_2d = x.transpose(1, 2).reshape(B, C_in, feat_h, feat_w)
        x = self.reduce(x_2d)
        x = self.up1(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        x = self.up2(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        logits = self.classifier(x)
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        return logits


class SegFieldTeacher(nn.Module):
    """
    SegField teacher prototype: SAM + FAA + a dense upsampling decoder.

    Uses SAMEncoderWrapper for robust SAM integration.

    Usage:
        teacher = SegFieldTeacher(sam_checkpoint="sam_vit_b.pth")
        logits, boundary_maps = teacher(images)
    """

    def __init__(
        self,
        sam_checkpoint: str,
        sam_model_type: str = "vit_b",
        num_classes: int = 4,
        adapter_hidden_dim: int = 64,
        insert_every_n_blocks: int = 2,
        mfa_scales: Tuple[int, ...] = (1, 2, 4),
        mfa_num_heads: int = 4,
        mfa_head_dim: int = 32,
        decoder_channels: int = 256,
        freeze_backbone: bool = True,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.insert_every_n_blocks = insert_every_n_blocks

        # Build SAM encoder with FAA adapters pre-registered
        self.sam_encoder, adapter_map = build_sam_with_faa(
            model_type=sam_model_type,
            checkpoint=sam_checkpoint,
            freeze_backbone=freeze_backbone,
            insert_every_n_blocks=insert_every_n_blocks,
            adapter_kwargs=dict(
                adapter_hidden_dim=adapter_hidden_dim,
                mfa_scales=mfa_scales,
                mfa_num_heads=mfa_num_heads,
                mfa_head_dim=mfa_head_dim,
            ),
        )

        self.embed_dim = self.sam_encoder.embed_dim
        self.adapter_positions = sorted(adapter_map.keys())
        self.adapter_map = adapter_map
        self.sam_encoder.gradient_checkpointing = gradient_checkpointing

        # Decoder
        self.decoder = DenseDecoder(
            in_channels=self.embed_dim,
            out_channels=decoder_channels,
            num_classes=num_classes,
        )

        # Adapters are registered in sam_encoder._adapters (one state-dict path).

    def forward(
        self, images: torch.Tensor, return_boundary_logits: bool = False
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            images: (B, 3, H, W) — input images
        Returns:
            logits: (B, num_classes, H, W)
            boundary_maps: list of (B, 1, h_i, w_i) from each ACBG
        """
        B, _, H, W = images.shape

        # Forward through SAM + adapters
        enc_out = self.sam_encoder(images, return_block_features=False)
        x = enc_out.patch_features  # (B, N, embed_dim)

        # Collect boundary maps from adapters
        boundary_maps = []
        for idx in self.adapter_positions:
            adapter = self.adapter_map[idx]
            if hasattr(adapter, 'last_boundary_map'):
                boundary_maps.append(adapter.acbg.last_boundary_logits if return_boundary_logits
                                     else adapter.last_boundary_map)

        # Decode
        logits = self.decoder(x, H, W, enc_out.grid_size)
        return logits, boundary_maps

    def get_intermediate_features(self, images: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract features from the SAM encoder (with FAA applied) for distillation.
        Returns four transformer depths on the same spatial patch grid.
        """
        B, _, H, W = images.shape

        # Forward with block feature collection
        enc_out = self.sam_encoder(
            images,
            return_block_features=True,
            block_indices=[2, 5, 8, 11],  # quarter-point blocks
        )

        # Convert collected features from (B, N, C) to (B, C, H', W')
        features = []
        H_p, W_p = enc_out.grid_size
        for feat in enc_out.block_features:
            feat_2d = feat.transpose(1, 2).reshape(B, self.embed_dim, H_p, W_p)
            features.append(feat_2d)

        return features
