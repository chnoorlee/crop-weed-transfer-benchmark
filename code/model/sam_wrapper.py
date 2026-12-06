"""
SAM Encoder Wrapper
===================
Wrapper around Meta's official Segment Anything Model (SAM) image encoder.
Loads official weights strictly and applies adapters to the BHWC patch grid.
Missing packages or checkpoints raise errors; no random encoder is substituted.

Key Features:
  - Seamless ViT-B / ViT-L / ViT-H support
  - Automatic checkpoint download (or local path)
  - Freeze/unfreeze control per component
  - Adapter hook interface for FAA injection
  - Mixed-precision compatible forward
  - Compatibility with both torch.compile and standard training

Usage:
    from sam_wrapper import SAMEncoderWrapper

    encoder = SAMEncoderWrapper(
        model_type="vit_b",
        checkpoint="sam_vit_b_01ec64.pth",
        freeze_backbone=True,
    )

    features = encoder(images)  # (B, N, embed_dim) patch features
"""

import os
import sys
import logging
import warnings
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable, Any
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_block

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

SAM_CHECKPOINTS = {
    "vit_b": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "filename": "sam_vit_b_01ec64.pth",
        "embed_dim": 768,
        "patch_size": 16,
        "num_blocks": 12,
        "num_heads": 12,
        "img_size": 1024,
    },
    "vit_l": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "filename": "sam_vit_l_0b3195.pth",
        "embed_dim": 1024,
        "patch_size": 16,
        "num_blocks": 24,
        "num_heads": 16,
        "img_size": 1024,
    },
    "vit_h": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "filename": "sam_vit_h_4b8939.pth",
        "embed_dim": 1280,
        "patch_size": 16,
        "num_blocks": 32,
        "num_heads": 16,
        "img_size": 1024,
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# SAM Availability Detection
# ═══════════════════════════════════════════════════════════════════════════════

_SAM_AVAILABLE = False
_sam_import_error = None

try:
    from segment_anything import sam_model_registry
    _SAM_AVAILABLE = True
except ImportError as e:
    _sam_import_error = str(e)

def is_sam_available() -> bool:
    """Check if segment-anything package is installed."""
    return _SAM_AVAILABLE


def get_sam_error() -> Optional[str]:
    """Get the import error message if SAM is unavailable."""
    return _sam_import_error


# ═══════════════════════════════════════════════════════════════════════════════
# Checkpoint Download
# ═══════════════════════════════════════════════════════════════════════════════

def download_sam_checkpoint(
    model_type: str = "vit_b",
    cache_dir: Optional[str] = None,
) -> str:
    """
    Download SAM checkpoint if not present locally.

    Args:
        model_type: "vit_b", "vit_l", or "vit_h"
        cache_dir: directory to store checkpoints (default: ~/.cache/sam/)
    Returns:
        Path to the checkpoint file.
    """
    if model_type not in SAM_CHECKPOINTS:
        raise ValueError(f"Unknown SAM model type: {model_type}. "
                         f"Choose from {list(SAM_CHECKPOINTS.keys())}")

    info = SAM_CHECKPOINTS[model_type]

    if cache_dir is None:
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "sam")
    os.makedirs(cache_dir, exist_ok=True)

    local_path = os.path.join(cache_dir, info["filename"])

    if os.path.exists(local_path):
        logger.info(f"SAM checkpoint found: {local_path}")
        return local_path

    # Download
    logger.info(f"Downloading SAM {model_type} from {info['url']}...")
    try:
        from urllib.request import urlretrieve
        urlretrieve(info["url"], local_path)
        logger.info(f"Downloaded to {local_path}")
    except Exception as e:
        # Clean up partial download
        if os.path.exists(local_path):
            os.remove(local_path)
        raise RuntimeError(
            f"Failed to download SAM checkpoint. Please manually download from:\n"
            f"  {info['url']}\n"
            f"and place it at: {local_path}\n"
            f"Error: {e}"
        )

    return local_path


# ═══════════════════════════════════════════════════════════════════════════════
# Main Wrapper
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SAMEncoderOutput:
    """Structured output from SAM encoder forward pass."""
    patch_features: torch.Tensor        # (B, N, embed_dim) — final transformer output
    block_features: List[torch.Tensor]  # list of (B, N, embed_dim) — per-block outputs
    grid_size: Tuple[int, int]          # (H_patch, W_patch)
    original_size: Tuple[int, int]      # (H, W) of input


class SAMEncoderWrapper(nn.Module):
    """
    Wraps the SAM image encoder with full training/inference support.

    Architecture:
        Image → PatchEmbed + PosEmbed → [Transformer Block × N] → Neck(opt) → Output

    Adapter hooks can be registered at specific block indices to inject
    custom modules (e.g., FieldAwareAdapter) between transformer blocks.

    Example with FAA:
        >>> encoder = SAMEncoderWrapper("vit_b", "sam_vit_b.pth", freeze_backbone=True)
        >>> encoder.register_adapter(2, faa_module_2)
        >>> encoder.register_adapter(4, faa_module_4)
        >>> output = encoder(images, return_block_features=True)
    """

    def __init__(
        self,
        model_type: str = "vit_b",
        checkpoint: Optional[str] = None,
        freeze_backbone: bool = True,
        cache_dir: Optional[str] = None,
        device: Optional[str] = None,
        strict_checkpoint_loading: bool = True,
    ):
        """
        Args:
            model_type: "vit_b", "vit_l", or "vit_h"
            checkpoint: path to .pth file, or None to auto-download
            freeze_backbone: if True, backbone params require no grad
            cache_dir: checkpoint cache directory
            device: target device (None = auto-detect)
            strict_checkpoint_loading: if True, raise on missing/unexpected keys
        """
        super().__init__()
        self.model_type = model_type
        self.freeze_backbone = freeze_backbone
        self.gradient_checkpointing = False
        if not strict_checkpoint_loading:
            raise ValueError("Non-strict SAM checkpoint loading is disabled for experiments")

        if model_type not in SAM_CHECKPOINTS:
            raise ValueError(f"Unknown model_type '{model_type}'. "
                             f"Must be one of {list(SAM_CHECKPOINTS.keys())}")

        self.config = SAM_CHECKPOINTS[model_type]
        if not _SAM_AVAILABLE:
            raise ImportError("Install segment-anything to use SAM. Random fallback encoders are disabled.")

        # Get or download checkpoint
        if checkpoint is None:
            checkpoint = download_sam_checkpoint(model_type, cache_dir)
        elif not os.path.exists(checkpoint):
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")

        self.checkpoint_path = checkpoint

        # --- Build the encoder ---
        self._build_from_official(checkpoint, strict_checkpoint_loading)

        # --- Freeze if requested ---
        if freeze_backbone:
            self._freeze_backbone()

        # --- Adapter registry ---
        self._adapters = nn.ModuleDict()

        # --- Move to device ---
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.to(device)

        # --- Stats ---
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"SAMEncoderWrapper({model_type}): "
            f"Total={total:,} Trainable={trainable:,} "
            f"({100*trainable/total:.1f}%)"
        )

    # ── Building ────────────────────────────────────────────────────────────

    def _build_from_official(self, checkpoint: str, strict: bool):
        """Load the official SAM image encoder."""
        sam = sam_model_registry[self.model_type](checkpoint=checkpoint)
        encoder = sam.image_encoder

        # Extract components
        self.patch_embed = encoder.patch_embed
        self.pos_embed = encoder.pos_embed
        self.blocks = encoder.blocks
        # The dense decoder consumes transformer features, before SAM's prompt neck.
        self.neck = None
        self.embed_dim = encoder.patch_embed.proj.out_channels
        self.num_blocks = len(self.blocks)

        logger.info(f"Loaded official SAM {self.model_type} encoder "
                     f"({self.num_blocks} blocks, dim={self.embed_dim})")

    def _build_fallback(self, strict: bool):
        """
        Build a minimal ViT encoder when segment-anything is not installed.
        This is a simplified version — train with the official package for best results.
        """
        warnings.warn(
            "segment-anything not installed! Using fallback ViT encoder. "
            "Install with: pip install segment-anything\n"
            "The fallback has NOT been loaded with SAM weights and will produce "
            "random features unless you manually load a checkpoint."
        )

        cfg = self.config

        # Patch embedding
        self.patch_embed = nn.Conv2d(
            3, cfg["embed_dim"],
            kernel_size=cfg["patch_size"],
            stride=cfg["patch_size"],
        )

        # Positional embedding (learnable)
        num_patches = (cfg["img_size"] // cfg["patch_size"]) ** 2
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, cfg["embed_dim"])
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            _ViTBlock(
                dim=cfg["embed_dim"],
                num_heads=cfg["num_heads"],
                mlp_ratio=4.0,
                dropout=0.0,
            )
            for _ in range(cfg["num_blocks"])
        ])

        self.neck = None  # No neck in fallback
        self.embed_dim = cfg["embed_dim"]
        self.num_blocks = cfg["num_blocks"]

        # Try to load SAM weights into fallback (best-effort mapping)
        if os.path.exists(self.checkpoint_path):
            self._load_weights_to_fallback(self.checkpoint_path)

    def _load_weights_to_fallback(self, checkpoint: str):
        """Attempt to load SAM checkpoint into fallback ViT."""
        try:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state_dict = {}

            # Map SAM keys to our fallback keys
            key_map = {
                "image_encoder.patch_embed.proj.weight": "patch_embed.weight",
                "image_encoder.patch_embed.proj.bias": "patch_embed.bias",
                "image_encoder.pos_embed": "pos_embed",
            }

            for sam_key, our_key in key_map.items():
                if sam_key in ckpt:
                    state_dict[our_key] = ckpt[sam_key]

            # Map transformer blocks
            for i in range(self.num_blocks):
                prefix = f"image_encoder.blocks.{i}."
                our_prefix = f"blocks.{i}."
                for sam_key, val in ckpt.items():
                    if sam_key.startswith(prefix):
                        our_key = our_prefix + sam_key[len(prefix):]
                        state_dict[our_key] = val

            self.load_state_dict(state_dict, strict=False)
            logger.info(f"Loaded {len(state_dict)} parameters from SAM checkpoint into fallback")
        except Exception as e:
            logger.warning(f"Could not load SAM weights into fallback: {e}")

    # ── Freeze / Unfreeze ────────────────────────────────────────────────────

    def _freeze_backbone(self):
        """Freeze all backbone parameters (patch_embed, blocks, pos_embed, neck)."""
        for name, param in self.named_parameters():
            if not name.startswith("_adapters"):
                param.requires_grad = False
        logger.info("Backbone frozen.")

    def unfreeze_backbone(self):
        """Unfreeze backbone for full fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen (full fine-tuning mode).")

    def unfreeze_last_n_blocks(self, n: int):
        """Unfreeze only the last N transformer blocks (partial fine-tuning)."""
        for i in range(self.num_blocks - n, self.num_blocks):
            for param in self.blocks[i].parameters():
                param.requires_grad = True
        logger.info(f"Last {n} blocks unfrozen.")

    # ── Adapter Management ───────────────────────────────────────────────────

    def register_adapter(self, block_idx: int, adapter: nn.Module):
        """
        Register an adapter module to be called after a specific transformer block.

        Args:
            block_idx: index of the ViT block (0-indexed)
            adapter: nn.Module with forward(x: Tensor) -> Tensor
        """
        if block_idx < 0 or block_idx >= self.num_blocks:
            raise ValueError(f"block_idx {block_idx} out of range [0, {self.num_blocks-1}]")
        self._adapters[str(block_idx)] = adapter.to(self.pos_embed.device)
        logger.info(f"Adapter registered at block {block_idx} "
                     f"({sum(p.numel() for p in adapter.parameters()):,} params)")

    def register_adapters(self, adapter_map: Dict[int, nn.Module]):
        """Register multiple adapters at once."""
        for idx, adapter in adapter_map.items():
            self.register_adapter(idx, adapter)

    def clear_adapters(self):
        """Remove all registered adapters."""
        self._adapters.clear()

    def get_adapted_params(self) -> List[nn.Parameter]:
        """Get all trainable parameters from registered adapters."""
        params = []
        for adapter in self._adapters.values():
            params.extend(adapter.parameters())
        return params

    # ── Forward Pass ─────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        return_block_features: bool = False,
        block_indices: Optional[List[int]] = None,
    ) -> SAMEncoderOutput:
        """
        Forward pass through SAM encoder with adapter injection.

        Args:
            x: (B, 3, H, W) input images, any resolution
            return_block_features: if True, return per-block outputs
            block_indices: which blocks to collect (None = all)
        Returns:
            SAMEncoderOutput with patch_features, block_features, grid_size, original_size
        """
        B, C, H, W = x.shape
        original_size = (H, W)

        if H % self.get_patch_size() or W % self.get_patch_size():
            raise ValueError("SAM input dimensions must be multiples of the patch size")
        # Official SAM blocks use BHWC, including window partitioning and relative positions.
        x = self.patch_embed(x)
        H_p, W_p = x.shape[1:3]
        N = H_p * W_p

        # --- Positional Embedding ---
        if self.pos_embed is not None:
            # Interpolate if input size differs from pre-trained size
            if (H_p, W_p) != tuple(self.pos_embed.shape[1:3]):
                pe = self._interpolate_pos_embed(H_p, W_p)
            else:
                pe = self.pos_embed
            x = x + pe

        # --- Transformer Blocks + Adapters ---
        block_features = []
        for i, block in enumerate(self.blocks):
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled() and x.requires_grad:
                x = checkpoint_block(block, x, use_reentrant=False)
            else:
                x = block(x)

            # Apply registered adapter if exists
            if str(i) in self._adapters:
                adapter = self._adapters[str(i)]
                adapter_out = adapter(x.reshape(B, N, self.embed_dim), H_p, W_p)

                # Handle adapter returning tuple (features, boundary_map)
                if isinstance(adapter_out, tuple):
                    x = adapter_out[0].reshape(B, H_p, W_p, self.embed_dim)
                else:
                    x = adapter_out.reshape(B, H_p, W_p, self.embed_dim)

            if return_block_features:
                if block_indices is None or i in block_indices:
                    block_features.append(x.reshape(B, N, self.embed_dim))

        x = x.reshape(B, N, self.embed_dim)

        # --- Neck (optional) ---
        if self.neck is not None:
            # SAM neck expects (B, C, H_p, W_p)
            x_2d = x.transpose(1, 2).reshape(B, self.embed_dim, H_p, W_p)
            x_2d = self.neck(x_2d)
            x = x_2d.flatten(2).transpose(1, 2)

            if return_block_features:
                block_features[-1] = x  # update last feature with neck output

        return SAMEncoderOutput(
            patch_features=x,
            block_features=block_features,
            grid_size=(H_p, W_p),
            original_size=original_size,
        )

    def _interpolate_pos_embed(self, H_p: int, W_p: int) -> torch.Tensor:
        """Interpolate positional embedding to match input resolution."""
        pe = self.pos_embed.permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(H_p, W_p), mode="bicubic", align_corners=False)
        return pe.permute(0, 2, 3, 1)

    # ── Utility ──────────────────────────────────────────────────────────────

    def get_feature_dim(self) -> int:
        return self.embed_dim

    def get_num_blocks(self) -> int:
        return self.num_blocks

    def get_patch_size(self) -> int:
        return self.config["patch_size"]

    def train(self, mode: bool = True):
        """
        Override train() to keep frozen backbone in eval mode during training.
        This preserves BatchNorm statistics when backbone is frozen.
        """
        super().train(mode)
        if self.freeze_backbone and mode:
            # Keep frozen backbone in eval mode
            self.patch_embed.eval()
            for block in self.blocks:
                block.eval()
            if self.neck is not None:
                self.neck.eval()
        return self


# ═══════════════════════════════════════════════════════════════════════════════
# Fallback ViT Block (used when segment-anything is not installed)
# ═══════════════════════════════════════════════════════════════════════════════

class _ViTBlock(nn.Module):
    """Standard ViT transformer block with pre-norm."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        # MLP
        x = x + self.mlp(self.norm2(x))
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience: Build Teacher with FAA pre-integrated
# ═══════════════════════════════════════════════════════════════════════════════

def build_sam_with_faa(
    model_type: str = "vit_b",
    checkpoint: Optional[str] = None,
    freeze_backbone: bool = True,
    insert_every_n_blocks: int = 2,
    adapter_kwargs: Optional[Dict] = None,
    device: Optional[str] = None,
) -> Tuple[SAMEncoderWrapper, Dict[int, nn.Module]]:
    """
    Build a SAM encoder with FAA adapters pre-registered.

    Args:
        model_type: "vit_b", "vit_l", or "vit_h"
        checkpoint: path or None
        freeze_backbone: freeze SAM params
        insert_every_n_blocks: adapter insertion frequency
        adapter_kwargs: kwargs for FieldAwareAdapter
        device: target device

    Returns:
        (encoder, adapter_map) — encoder with adapters registered;
        adapter_map is {block_idx: adapter_module}
    """
    # Build encoder
    encoder = SAMEncoderWrapper(
        model_type=model_type,
        checkpoint=checkpoint,
        freeze_backbone=freeze_backbone,
        device=device,
    )

    # Dynamically import FAA (avoid circular dependency)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model.faa import FieldAwareAdapter

    if adapter_kwargs is None:
        adapter_kwargs = {}

    default_kwargs = {
        "dim": encoder.embed_dim,
        "adapter_hidden_dim": 256,
        "mfa_scales": (1, 2, 4),
        "mfa_num_heads": 8,
        "mfa_head_dim": 64,
    }
    default_kwargs.update(adapter_kwargs)

    adapter_map = {}
    for block_idx in range(0, encoder.num_blocks, insert_every_n_blocks):
        adapter = FieldAwareAdapter(**default_kwargs)
        encoder.register_adapter(block_idx, adapter)
        adapter_map[block_idx] = adapter

    return encoder, adapter_map


# ═══════════════════════════════════════════════════════════════════════════════
# Test
# ═══════════════════════════════════════════════════════════════════════════════

def _test():
    """Quick smoke test."""
    print("Testing SAMEncoderWrapper...")
    print(f"  SAM available: {is_sam_available()}")

    # Test with fallback if SAM not installed
    encoder = SAMEncoderWrapper(
        model_type="vit_b",
        checkpoint=None,  # will try download
        freeze_backbone=True,
    )

    dummy = torch.randn(2, 3, 1024, 1024, device=next(encoder.parameters()).device)
    with torch.no_grad():
        out = encoder(dummy, return_block_features=True)

    print(f"  Input:  {dummy.shape}")
    print(f"  Output: {out.patch_features.shape}")
    print(f"  Block features: {len(out.block_features)}")
    print(f"  Grid: {out.grid_size}")
    print("  OK!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _test()
