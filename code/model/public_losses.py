"""Explicit three-class losses for public agricultural experiments."""

import torch
import torch.nn.functional as F


def crop_weed_interface(mask, radius=3, crop=1, weed=2, ignore=255):
    """Dilate four-connected crop/weed contacts, excluding ignored pixels.

    Radius is measured in the resized training input, not the native image.
    Nearby plants separated by background are not counted as contacts.
    """
    if mask.ndim != 3 or radius < 0 or crop == weed:
        raise ValueError("Expected BHW labels, nonnegative radius and distinct classes")
    boundary = torch.zeros_like(mask, dtype=torch.bool)
    left, right = mask[:, :, :-1], mask[:, :, 1:]
    horizontal = ((left == crop) & (right == weed)) | ((left == weed) & (right == crop))
    boundary[:, :, :-1] |= horizontal
    boundary[:, :, 1:] |= horizontal
    top, bottom = mask[:, :-1], mask[:, 1:]
    vertical = ((top == crop) & (bottom == weed)) | ((top == weed) & (bottom == crop))
    boundary[:, :-1] |= vertical
    boundary[:, 1:] |= vertical
    if radius:
        boundary = F.max_pool2d(boundary[:, None].float(), 2 * radius + 1, stride=1,
                                padding=radius)[:, 0].bool()
    return boundary & (mask != ignore)


def interface_supervision(boundary_maps, mask, radius=3, *, from_logits=False):
    """BCE against coarse boundary occupancy; use logits for stable AMP training.

    The probability path is retained to reproduce the original failed pilot.
    Casting rounded FP16 probabilities to FP32 does not repair saturation.
    """
    if not boundary_maps:
        raise ValueError("Teacher returned no boundary maps")
    if (mask == 255).any():
        raise ValueError("This public-data boundary BCE expects fully annotated targets")
    target = crop_weed_interface(mask, radius)[:, None].float()
    losses = []
    for prediction in boundary_maps:
        occupancy = F.adaptive_avg_pool2d(target, prediction.shape[-2:])
        loss_fn = F.binary_cross_entropy_with_logits if from_logits else F.binary_cross_entropy
        losses.append(loss_fn(prediction.float(), occupancy))
    return torch.stack(losses).mean()


def all_class_interfaces(mask, radius=3, ignore=255):
    """Dilate four-connected transitions between any two annotated classes."""
    if mask.ndim != 3 or radius < 0:
        raise ValueError("Expected BHW labels and nonnegative radius")
    boundary = torch.zeros_like(mask, dtype=torch.bool)
    left, right = mask[:, :, :-1], mask[:, :, 1:]
    horizontal = (left != right) & (left != ignore) & (right != ignore)
    boundary[:, :, :-1] |= horizontal
    boundary[:, :, 1:] |= horizontal
    top, bottom = mask[:, :-1], mask[:, 1:]
    vertical = (top != bottom) & (top != ignore) & (bottom != ignore)
    boundary[:, :-1] |= vertical
    boundary[:, 1:] |= vertical
    if radius:
        boundary = F.max_pool2d(boundary[:, None].float(), 2 * radius + 1, stride=1,
                                padding=radius)[:, 0].bool()
    return boundary & (mask != ignore)


def weighted_logit_distillation(teacher, student, mask, radius=3, temperature=3.0,
                               emphasis=2.0, boundary_kind="crop_weed"):
    """KL(T||S), with T^2 scaling and normalized, label-defined weights.

    ``uniform`` uses unit weights regardless of ``emphasis``. All three modes
    use the same denominator convention and exclude ignored pixels.
    """
    if teacher.shape != student.shape or teacher.shape[0:1] + teacher.shape[2:] != mask.shape:
        raise ValueError("Teacher, student and labels must have matching spatial shapes")
    if temperature <= 0 or emphasis < 0 or not (mask != 255).any():
        raise ValueError("Invalid temperature, emphasis or all-ignored target")
    if boundary_kind == "crop_weed":
        boundary = crop_weed_interface(mask, radius)
    elif boundary_kind == "all":
        boundary = all_class_interfaces(mask, radius)
    elif boundary_kind == "uniform":
        boundary = torch.zeros_like(mask, dtype=torch.bool)
    else:
        raise ValueError(f"Unknown boundary kind: {boundary_kind}")
    weights = (1 + emphasis * boundary.float()) * (mask != 255)
    per_pixel = F.kl_div(F.log_softmax(student.float() / temperature, dim=1),
                         F.softmax(teacher.detach().float() / temperature, dim=1),
                         reduction="none").sum(1)
    return temperature ** 2 * (weights * per_pixel).sum() / weights.sum()


def teacher_correct_logit_distillation(teacher, student, mask, temperature=3.0):
    """KL(T||S) only where the frozen teacher predicts the source label correctly."""
    if teacher.shape != student.shape or teacher.shape[0:1] + teacher.shape[2:] != mask.shape:
        raise ValueError("Teacher, student and labels must have matching spatial shapes")
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    selected = (mask != 255) & (teacher.detach().argmax(dim=1) == mask)
    if not selected.any():
        raise ValueError("Teacher-correct KD requires at least one selected pixel")
    teacher_probability = F.softmax(teacher.detach().float() / temperature, dim=1)
    student_log_probability = F.log_softmax(student.float() / temperature, dim=1)
    per_pixel = F.kl_div(student_log_probability, teacher_probability,
                         reduction="none").sum(dim=1)
    return temperature ** 2 * per_pixel[selected].mean()
