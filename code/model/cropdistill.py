"""
CropDistill: Two-Stage Knowledge Distillation
=============================================
Stage 1: Feature-level distillation (MSE on normalized features)
Stage 2: Crop-boundary-aware logit distillation (weighted KL)

Also defines the lightweight student architecture (MobileNetV3 + BiSeNet-style dual-path decoder).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
import torchvision.models as tv_models


# ═══════════════════════════════════════════════════════════════════════════════
# Student Architecture: MobileNetV3 + Dual-Path Decoder
# ═══════════════════════════════════════════════════════════════════════════════

class DetailBranch(nn.Module):
    """High-resolution detail branch (BiSeNet-style)."""

    def __init__(self, in_channels: int = 3, detail_channels: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, detail_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(detail_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(detail_channels, detail_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(detail_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(detail_channels, detail_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(detail_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SegFieldStudent(nn.Module):
    """
    Lightweight student for edge deployment.
    Uses MobileNetV3-Large backbone + BiSeNet-style dual-path decoder.
    """

    def __init__(
        self,
        num_classes: int = 4,
        backbone: str = "mobilenet_v3_large",
        pretrained: bool = True,
        detail_channels: int = 64,
        semantic_channels: int = 128,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Detail branch (spatial path)
        self.detail_branch = DetailBranch(3, detail_channels)

        # Semantic branch (MobileNetV3 context path)
        if backbone == "mobilenet_v3_large":
            weights = tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            mobilenet = tv_models.mobilenet_v3_large(weights=weights)
            self.semantic_stage1 = mobilenet.features[:4]   # /4
            self.semantic_stage2 = mobilenet.features[4:8]   # /8
            self.semantic_stage3 = mobilenet.features[8:13]  # /16
            self.semantic_stage4 = mobilenet.features[13:]   # /32
            # Channel outputs for MobileNetV3-Large (approximate)
            self._sem_channels = [24, 40, 112, 960]
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Feature adaptation layers (1x1 conv to unify channels for distillation)
        self.adapt_layers = nn.ModuleDict({
            "layer1": nn.Conv2d(self._sem_channels[0], 128, 1),
            "layer2": nn.Conv2d(self._sem_channels[1], 128, 1),
            "layer3": nn.Conv2d(self._sem_channels[2], 128, 1),
            "layer4": nn.Conv2d(self._sem_channels[3], 128, 1),
        })

        # ARM: Attention Refinement Modules for context path
        self.arm_stage3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self._sem_channels[2], self._sem_channels[2], 1),
            nn.BatchNorm2d(self._sem_channels[2]),
            nn.Sigmoid(),
        )
        self.arm_stage4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self._sem_channels[3], self._sem_channels[3], 1),
            nn.BatchNorm2d(self._sem_channels[3]),
            nn.Sigmoid(),
        )

        # Project before upsampling, so both semantic scales reach the decoder.
        self.semantic_projection3 = nn.Conv2d(self._sem_channels[2], semantic_channels, 1)
        self.semantic_projection4 = nn.Conv2d(self._sem_channels[3], semantic_channels, 1)

        # FFM: Feature Fusion Module
        fuse_in = detail_channels + semantic_channels
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(fuse_in, semantic_channels, 3, padding=1),
            nn.BatchNorm2d(semantic_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(semantic_channels, semantic_channels, 1),
            nn.BatchNorm2d(semantic_channels),
            nn.ReLU(inplace=True),
        )

        # Final classifier
        self.classifier = nn.Conv2d(semantic_channels, num_classes, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Returns a dict with:
          - 'logits': (B, C, H, W) at the input resolution
          - 'feat_layer1'..'feat_layer4': intermediate features for distillation
        """
        features = {}
        input_size = x.shape[-2:]

        # Detail branch
        detail = self.detail_branch(x)  # (B, 64, H/4, W/4)

        # Semantic branch stages
        s1 = self.semantic_stage1(x)     # /4
        s2 = self.semantic_stage2(s1)    # /8
        s3 = self.semantic_stage3(s2)    # /16
        s4 = self.semantic_stage4(s3)    # /32

        # Store features for distillation
        features["feat_layer1"] = s1
        features["feat_layer2"] = s2
        features["feat_layer3"] = s3
        features["feat_layer4"] = s4

        # Attention refinement
        s3 = s3 * self.arm_stage3(s3)
        s4 = s4 * self.arm_stage4(s4)

        # Upsample semantic to match detail spatial size
        s4_up = F.interpolate(self.semantic_projection4(s4), size=detail.shape[-2:],
                              mode="bilinear", align_corners=False)
        s3_up = F.interpolate(self.semantic_projection3(s3), size=detail.shape[-2:],
                              mode="bilinear", align_corners=False)
        fused = torch.cat([detail, s4_up + s3_up], dim=1)
        fused = self.fuse_conv(fused)
        features["fused"] = fused

        # Classifier
        logits = self.classifier(fused)
        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        features["logits"] = logits

        return features

    def get_adapted_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return adapted feature maps for distillation Stage 1."""
        features = self.forward(x)
        return [
            self.adapt_layers["layer1"](features["feat_layer1"]),
            self.adapt_layers["layer2"](features["feat_layer2"]),
            self.adapt_layers["layer3"](features["feat_layer3"]),
            self.adapt_layers["layer4"](features["feat_layer4"]),
        ]


# ═══════════════════════════════════════════════════════════════════════════════
# Distillation Losses
# ═══════════════════════════════════════════════════════════════════════════════

def feature_distillation_loss(
    teacher_feats: List[torch.Tensor],
    student_feats: List[torch.Tensor],
) -> torch.Tensor:
    """
    MSE between L2-normalized teacher & student features (Eq. 5 in paper).

    Args:
        teacher_feats: list of teacher feature tensors at each layer
        student_feats: list of adapted student feature tensors (same spatial size)
    """
    loss = 0.0
    for t_feat, s_feat in zip(teacher_feats, student_feats):
        # Normalize
        t_norm = F.normalize(t_feat.flatten(2), p=2, dim=-1)
        s_norm = F.normalize(s_feat.flatten(2), p=2, dim=-1)
        loss += F.mse_loss(s_norm, t_norm)
    return loss / len(teacher_feats)


def crop_boundary_aware_distillation_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    boundary_mask: torch.Tensor,
    temperature: float = 3.0,
    boundary_emphasis: float = 2.0,
) -> torch.Tensor:
    """
    KL divergence with boundary-weighted importance (Eq. 7-8 in paper).

    Args:
        teacher_logits: (B, C, H, W)
        student_logits: (B, C, H, W)
        boundary_mask: (B, H, W) bool tensor, True = boundary region
        temperature: softmax temperature
        boundary_emphasis: lambda — weight multiplier at boundaries
    """
    B, C, H, W = teacher_logits.shape

    # Softened probabilities
    t_prob = F.softmax(teacher_logits / temperature, dim=1)
    s_prob = F.log_softmax(student_logits / temperature, dim=1)

    # Per-pixel KL divergence (no reduction)
    kl = F.kl_div(s_prob, t_prob, reduction="none").sum(dim=1)  # (B, H, W)

    # Weight map: boundary pixels get (1 + boundary_emphasis) weight
    weights = torch.ones_like(kl)
    weights[boundary_mask] = 1.0 + boundary_emphasis

    # Weighted mean
    return (kl * weights).sum() / weights.sum()


def boundary_mask_from_gt(
    gt_mask: torch.Tensor,
    band_width: int = 15,
    crop_class_idx: int = 0,
    weed_class_idx: int = 1,
) -> torch.Tensor:
    """
    Generate a boundary mask for the crop-weed interface.

    Args:
        gt_mask: (B, H, W) integer class labels
        band_width: delta — dilation band width in pixels
        crop_class_idx, weed_class_idx: class indices for crop and weed
    Returns:
        boundary: (B, H, W) bool tensor
    """
    B, H, W = gt_mask.shape
    boundary = torch.zeros(B, H, W, dtype=torch.bool, device=gt_mask.device)

    for b in range(B):
        crop = (gt_mask[b] == crop_class_idx).float().unsqueeze(0).unsqueeze(0)
        weed = (gt_mask[b] == weed_class_idx).float().unsqueeze(0).unsqueeze(0)

        # Dilate to get boundary band
        kernel_size = 2 * band_width + 1
        crop_dil = F.max_pool2d(crop, kernel_size=kernel_size, stride=1, padding=band_width)
        weed_dil = F.max_pool2d(weed, kernel_size=kernel_size, stride=1, padding=band_width)

        # Boundary = where both dilated masks overlap
        boundary[b] = ((crop_dil.squeeze() > 0) & (weed_dil.squeeze() > 0))

    return boundary


def boundary_bce_loss(
    pred_boundary: torch.Tensor,
    gt_mask: torch.Tensor,
    band_width: int = 15,
) -> torch.Tensor:
    """
    Boundary supervision for ACBG.
    Uses Sobel-filtered ground truth as target.
    """
    B, _, H, W = pred_boundary.shape

    # Extract crop-weed boundary from GT using Sobel
    target = torch.zeros(B, 1, H, W, device=gt_mask.device)
    for b in range(B):
        crop_weed = ((gt_mask[b] == 0) | (gt_mask[b] == 1)).float()

        # Simple Sobel-like gradient
        sobel_x = crop_weed[:, 2:] - crop_weed[:, :-2]
        sobel_y = crop_weed[2:, :] - crop_weed[:-2, :]
        grad = torch.zeros_like(crop_weed)
        grad[:, 1:-1] = sobel_x.abs()
        grad[1:-1, :] = grad[1:-1, :] + sobel_y.abs()
        target[b, 0] = (grad > 0).float()

    # Interpolate pred_boundary to match target size if needed
    if pred_boundary.shape[-2:] != target.shape[-2:]:
        pred_boundary = F.interpolate(pred_boundary, size=target.shape[-2:],
                                       mode="bilinear", align_corners=False)

    return F.binary_cross_entropy(pred_boundary, target)
