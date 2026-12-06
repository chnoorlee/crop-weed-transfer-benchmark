"""
Utility functions: metrics, logging, checkpointing.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
import json
import time
from collections import defaultdict


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════════

class SegmentationMetrics:
    """Dataset-level, unweighted mean IoU; absent classes have IoU zero.

    Pixels with an ignored target do not enter any intersection or union.
    The absent-class convention matches PhenoBench's three-class evaluator.
    """

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @property
    def intersection(self):
        return self.confusion.diagonal()

    @property
    def union(self):
        return self.confusion.sum(0) + self.confusion.sum(1) - self.intersection

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """pred: (B, H, W) class indices; target: (B, H, W)"""
        if pred.shape != target.shape:
            raise ValueError("Prediction and target shapes must match")
        pred = pred.detach().cpu().numpy()
        target = target.detach().cpu().numpy()
        if pred.dtype.kind not in "iu" or target.dtype.kind not in "iu":
            raise ValueError("Metrics require integer class indices")
        valid = target != self.ignore_index
        pred, target = pred[valid], target[valid]
        if ((target < 0) | (target >= self.num_classes)).any():
            raise ValueError("Target contains an undeclared class")
        if ((pred < 0) | (pred >= self.num_classes)).any():
            raise ValueError("Prediction contains an undeclared class")
        counts = np.bincount(self.num_classes * target.astype(np.int64) + pred,
                             minlength=self.num_classes ** 2)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, float]:
        if self.confusion.sum() == 0:
            raise ValueError("Cannot evaluate without labeled pixels")
        iou = np.divide(
            self.intersection, self.union,
            out=np.zeros(self.num_classes, dtype=np.float64),
            where=self.union > 0,
        )
        miou = iou.mean()
        return {"mIoU": float(miou), "per_class_IoU": iou.tolist(),
                "confusion_matrix": self.confusion.tolist(),
                "valid_pixels": int(self.confusion.sum())}


def compute_fps(
    model: torch.nn.Module,
    input_size: tuple = (1, 3, 1024, 1024),
    device: str = "cuda",
    num_warmup: int = 50,
    num_runs: int = 1000,
    use_fp16: bool = False,
) -> float:
    """
    Measure inference FPS. Use after TensorRT/ONNX export for deployment numbers,
    or for rough PyTorch estimates.
    """
    model.eval()
    dummy = torch.randn(*input_size, device=device)

    with torch.no_grad():
        # Warmup
        for _ in range(num_warmup):
            _ = model(dummy)

        # Timed runs
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(num_runs):
            _ = model(dummy)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    return num_runs / elapsed


# ═══════════════════════════════════════════════════════════════════════════════
# AverageMeter
# ═══════════════════════════════════════════════════════════════════════════════

class AverageMeter:
    """Tracks mean and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ═══════════════════════════════════════════════════════════════════════════════
# Checkpointing
# ═══════════════════════════════════════════════════════════════════════════════

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    iteration: int,
    best_miou: float,
    path: str,
    extra: Optional[dict] = None,
):
    """Save training checkpoint."""
    checkpoint = {
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_miou": best_miou,
    }
    if extra:
        checkpoint.update(extra)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    print(f"[Checkpoint] Saved to {path}")


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler,
    path: str,
    device: str = "cuda",
) -> dict:
    """Load training checkpoint. Returns checkpoint dict."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and checkpoint.get("scheduler_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    print(f"[Checkpoint] Loaded from {path} (iter {checkpoint['iteration']})")
    return checkpoint


# ═══════════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════════

class Logger:
    """Simple JSON Logger."""

    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.entries = []

    def log(self, iteration: int, metrics: Dict[str, float]):
        entry = {"iteration": iteration, **metrics}
        self.entries.append(entry)

    def save(self):
        path = self.log_dir / "metrics.json"
        with open(path, "w") as f:
            json.dump(self.entries, f, indent=2)

    def flush(self, iteration: int, metrics: Dict[str, float]):
        self.log(iteration, metrics)
        self.save()


# ═══════════════════════════════════════════════════════════════════════════════
# Learning Rate utilities
# ═══════════════════════════════════════════════════════════════════════════════

def cosine_lr(
    optimizer: torch.optim.Optimizer,
    current_iter: int,
    max_iter: int,
    base_lr: float,
    warmup_iters: int = 1500,
    min_lr_ratio: float = 0.001,
):
    """Cosine LR schedule with linear warmup."""
    if current_iter < warmup_iters:
        lr = base_lr * current_iter / warmup_iters
    else:
        progress = (current_iter - warmup_iters) / max(max_iter - warmup_iters, 1)
        lr = base_lr * (min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + np.cos(np.pi * progress)))

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr
