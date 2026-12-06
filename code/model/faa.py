"""
Field-Aware Adapter (FAA)
=========================
Parameter-efficient adaptation of frozen SAM features for agricultural scenes.
Implements Multi-Scale Field Attention (MFA) and Adaptive Crop-Boundary Gate (ACBG).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-Scale Field Attention
# ═══════════════════════════════════════════════════════════════════════════════

class MultiScaleFieldAttention(nn.Module):
    """
    Captures agricultural spatial patterns at three scales:
      - s=1: Fine textures (leaf vs weed at pixel level)
      - s=2: Plant-level structures
      - s=4: Row/field layout
    """

    def __init__(
        self,
        dim: int,
        scales: Tuple[int, ...] = (1, 2, 4),
        num_heads: int = 8,
        head_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.scales = scales
        self.num_heads = num_heads
        self.inner_dim = num_heads * head_dim

        self.q_proj = nn.Linear(dim, self.inner_dim)
        self.k_proj = nn.Linear(dim, self.inner_dim)
        self.v_proj = nn.Linear(dim, self.inner_dim)
        self.out_proj = nn.Linear(self.inner_dim * len(scales), dim)
        self.dropout = nn.Dropout(dropout)
        self.scale_factor = head_dim ** -0.5

    def _pool_kv(self, x: torch.Tensor, scale: int, H: int, W: int) -> torch.Tensor:
        """Downsample spatial dims by `scale` using average pooling."""
        if scale == 1:
            return x
        B, N, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = F.avg_pool2d(x, kernel_size=scale, stride=scale)
        x = x.flatten(2).transpose(1, 2)
        return x

    def _attention(self, q, k, v) -> torch.Tensor:
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout.p if self.training else 0.0,
            scale=self.scale_factor)

    def forward(self, x: torch.Tensor, H: Optional[int] = None, W: Optional[int] = None) -> torch.Tensor:
        """
        Args:
            x: (B, N, C) — patch tokens from a ViT block
        Returns:
            out: (B, N, C) — adaptively enhanced features
        """
        B, N, C = x.shape
        if H is None:
            H = W = int(N ** 0.5)
        if H * W != N:
            raise ValueError("Token count does not match the spatial grid")
        residual = x

        q = self.q_proj(x)  # (B, N, inner_dim)
        keys, values = self.k_proj(x), self.v_proj(x)

        multi_scale_outputs = []
        for scale in self.scales:
            k = self._pool_kv(keys, scale, H, W)
            v = self._pool_kv(values, scale, H, W)

            # Reshape to multi-head
            q_h = q.view(B, N, self.num_heads, -1).transpose(1, 2)
            k_h = k.view(B, k.shape[1], self.num_heads, -1).transpose(1, 2)
            v_h = v.view(B, v.shape[1], self.num_heads, -1).transpose(1, 2)

            attn_out = self._attention(q_h, k_h, v_h)
            attn_out = attn_out.transpose(1, 2).reshape(B, N, -1)
            multi_scale_outputs.append(attn_out)

        # Concatenate all scales → project back
        concat = torch.cat(multi_scale_outputs, dim=-1)
        out = self.out_proj(concat)
        return out + residual


# ═══════════════════════════════════════════════════════════════════════════════
# Adaptive Crop-Boundary Gate
# ═══════════════════════════════════════════════════════════════════════════════

class AdaptiveCropBoundaryGate(nn.Module):
    """
    Learns a spatial gating map that amplifies features near crop-weed boundaries.
    Supervised with a boundary BCE loss during training.
    """

    def __init__(self, dim: int, alpha_init: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

        # Lightweight boundary predictor
        self.conv1 = nn.Conv2d(dim, dim // 4, 1)
        self.conv2 = nn.Conv2d(dim // 4, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, N, C) — MFA output features
            H, W: spatial resolution
        Returns:
            gated: (B, N, C) — boundary-amplified features
            boundary_map: (B, 1, H, W) — predicted boundary attention (for loss)
        """
        B, N, C = x.shape

        # Reshape to 2D
        x_2d = x.transpose(1, 2).reshape(B, C, H, W)

        # Boundary prediction
        h = F.gelu(self.conv1(x_2d))
        self.last_boundary_logits = self.conv2(h)
        boundary_map = torch.sigmoid(self.last_boundary_logits)  # (B, 1, H, W)

        # Gate: amplify features at predicted boundaries
        gated_2d = (1.0 + self.alpha * boundary_map) * x_2d
        gated = gated_2d.flatten(2).transpose(1, 2)  # back to (B, N, C)

        return gated, boundary_map


# ═══════════════════════════════════════════════════════════════════════════════
# Field-Aware Adapter (Bottleneck wrapper)
# ═══════════════════════════════════════════════════════════════════════════════

class FieldAwareAdapter(nn.Module):
    """
    Complete FAA module inserted after selected ViT blocks.

    Architecture:
        Input (frozen ViT feature)
          ├─ Linear ↓ (bottleneck)
          ├─ GELU
          ├─ Multi-Scale Field Attention
          ├─ Linear ↑ (expansion)
          ├─ + residual
          └─ Adaptive Crop-Boundary Gate
    """

    def __init__(
        self,
        dim: int,
        adapter_hidden_dim: int = 256,
        mfa_scales: Tuple[int, ...] = (1, 2, 4),
        mfa_num_heads: int = 8,
        mfa_head_dim: int = 64,
        dropout: float = 0.1,
        alpha_init: float = 0.5,
    ):
        super().__init__()
        self.down = nn.Linear(dim, adapter_hidden_dim)
        self.act = nn.GELU()

        self.mfa = MultiScaleFieldAttention(
            dim=adapter_hidden_dim,
            scales=mfa_scales,
            num_heads=mfa_num_heads,
            head_dim=mfa_head_dim,
            dropout=dropout,
        )

        self.up = nn.Linear(adapter_hidden_dim, dim)
        self.acbg = AdaptiveCropBoundaryGate(dim, alpha_init=alpha_init)

    def forward(
        self, x: torch.Tensor, H: Optional[int] = None, W: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, N, C) — features from frozen ViT block
            H, W: spatial dims (auto-inferred if None)
        Returns:
            adapted: (B, N, C)
            boundary_map: (B, 1, H, W) — for boundary supervision
        """
        residual = x

        # Bottleneck
        h = self.down(x)
        h = self.act(h)

        # Multi-scale field attention
        h = self.mfa(h, H, W)

        # Expand back
        h = self.up(h)
        h = h + residual  # residual with original

        # Compute spatial resolution for ACBG
        if H is None:
            N = x.shape[1]
            H = W = int(N ** 0.5)

        # Boundary gate
        adapted, boundary_map = self.acbg(h, H, W)

        # Store for external access (e.g., teacher model collection)
        self.last_boundary_map = boundary_map

        return adapted, boundary_map
