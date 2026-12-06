"""Prospective spatial-KD quotient candidate and its single-factor controls.

See research/SEMANTIC_QUOTIENT_KD_PROTOCOL.md. This module implements a
candidate, not an established improvement. Centering and conditional KL are
known operations; utility and the claimed joint mechanism require experiments.
"""

import math

import torch
import torch.nn.functional as F


QUOTIENT_MODES = {
    "student_kd_centered_cwd": (True, False),
    "student_kd_conditional_cwd": (False, True),
    "student_kd_sqd": (True, True),
}


def quotient_recipe(model_name):
    """Return the fixed loss-specific recipe, shared by runner and audit."""
    centered, conditional = QUOTIENT_MODES[model_name]
    return {
        "method": "semantic quotient spatial KD candidate v1",
        "coefficient": 3.0,
        "temperature": 4.0,
        "emphasis": None,
        "radius": None,
        "boundary_kind": None,
        "weight_normalization": "batch size times class count",
        "logit_grid": "full resized input grid, no additional downsampling",
        "class_centering": centered,
        "semantic_conditioning": conditional,
        "region_weights": "ground-truth area fraction" if conditional else None,
        "mechanism_role": "prospective candidate or registered single-factor control",
    }


def quotient_spatial_distillation(teacher, student, mask, temperature=4.0,
                                 *, centered=True, conditional=True):
    """T²/(B*C) times (optionally conditional) spatial KL(T||S).

    For conditional KL, each present ground-truth region is normalized
    independently and weighted by its fraction of the image. Absent regions
    contribute zero. Centering subtracts the class mean separately at each
    pixel. Teacher tensors never receive gradients. FP64 inputs are supported
    for derivative verification; ordinary/AMP training uses FP32 loss math.
    """
    if (teacher.ndim != 4 or teacher.shape != student.shape
            or teacher.shape[:1] + teacher.shape[2:] != mask.shape
            or not all(teacher.shape) or teacher.shape[1] < 2):
        raise ValueError("Expected nonempty, matching BCHW logits and BHW labels, C >= 2")
    if not teacher.is_floating_point() or not student.is_floating_point():
        raise ValueError("Logits must be floating point")
    if (teacher.device != student.device or mask.device != student.device
            or mask.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
        raise ValueError("Logits and integer labels must share a device")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if ((mask < 0) | (mask >= student.shape[1])).any():
        raise ValueError("Quotient protocol requires fully annotated class labels")
    if not torch.isfinite(teacher).all() or not torch.isfinite(student).all():
        raise ValueError("Nonfinite logits cannot define a distillation distribution")
    dtype = torch.float64 if torch.float64 in (teacher.dtype, student.dtype) else torch.float32
    target = teacher.detach().to(dtype).flatten(2)
    prediction = student.to(dtype).flatten(2)
    if centered:
        target = target - target.mean(dim=1, keepdim=True)
        prediction = prediction - prediction.mean(dim=1, keepdim=True)
    target, prediction = target / temperature, prediction / temperature
    batch, channels, pixels = target.shape
    if not conditional:
        value = F.kl_div(F.log_softmax(prediction, -1),
                         F.softmax(target, -1), reduction="sum")
        return temperature ** 2 * value / (batch * channels)

    labels = mask.flatten(1)
    value = prediction.sum() * 0.0
    for group in range(channels):
        region = labels.eq(group).unsqueeze(1)
        counts = region.sum(-1)
        # A missing region gets a harmless full-support distribution and zero
        # weight. This avoids all-negative-infinity softmax and NaN gradients.
        support = region | counts.eq(0).unsqueeze(-1)
        target_log = F.log_softmax(target.masked_fill(~support, -torch.inf), -1)
        prediction_log = F.log_softmax(prediction.masked_fill(~support, -torch.inf), -1)
        difference = (target_log.masked_fill(~support, 0.0)
                      - prediction_log.masked_fill(~support, 0.0))
        per_channel = (target_log.exp() * difference).sum(-1)
        value = value + (per_channel * (counts.to(dtype) / pixels)).sum()
    return temperature ** 2 * value / (batch * channels)
