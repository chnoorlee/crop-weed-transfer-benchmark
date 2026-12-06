"""Registered SQD mechanism controls; no control is an established improvement.

These functions prepare Stage 2 of SEMANTIC_QUOTIENT_KD_PROTOCOL.md. They do
not enter the frozen pilot, authorize further training, or change its recipe.
All teacher values are detached; loss math is FP32 except FP64 verification.
"""

import hashlib
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from model.public_cwd import channelwise_logit_distillation
from model.public_quotient_kd import quotient_spatial_distillation


SCRAMBLE_NAMESPACE = "sqd-count-matched-label-permutation-v1"
INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
QUOTIENT_CONTROL_MODES = (
    "student_kd_teacher_mass_conditional", "student_kd_zscore_cwd",
    "student_kd_scrambled_sqd", "student_kd_residual_mse", "student_kd_scaled_cwd",
)


def control_recipe(model_name, calibration=None):
    """Return only the registered loss settings, without changing the teacher."""
    if model_name not in QUOTIENT_CONTROL_MODES:
        raise ValueError("Unknown registered SQD control")
    scaled = model_name == "student_kd_scaled_cwd"
    if scaled != (calibration is not None):
        raise ValueError("Only scaled CWD requires an initial-loss calibration")
    recipe = {"method": model_name.removeprefix("student_kd_"),
              "coefficient": 3.0, "temperature": 4.0,
              "emphasis": None, "radius": None, "boundary_kind": None,
              "weight_normalization": "batch size times class count",
              "logit_grid": "full resized input grid, no additional downsampling",
              "mechanism_role": "registered SQD mechanism control; not a new candidate"}
    if scaled:
        statistics = initial_loss_scale(calibration["sqd_losses"], calibration["cwd_losses"])
        if calibration["statistics"] != statistics:
            raise ValueError("Calibration statistics disagree with individual image losses")
        recipe.update(coefficient=statistics["coefficient"], scale_calibration=calibration)
    elif model_name == "student_kd_teacher_mass_conditional":
        recipe.update(class_centering=True, semantic_conditioning=True,
                      region_weights="teacher region masses from centered full spatial softmax")
    elif model_name == "student_kd_zscore_cwd":
        recipe.update(standardization="per-pixel class mean and population standard deviation",
                      minimum_standard_deviation=1e-6)
    elif model_name == "student_kd_scrambled_sqd":
        recipe.update(class_centering=True, semantic_conditioning=False,
                      partition="count-matched scrambled labels", region_weights="label area fraction",
                      permutation="PCG64 with full SHA256 big-endian integer of compact UTF-8 JSON",
                      permutation_namespace=SCRAMBLE_NAMESPACE)
    elif model_name == "student_kd_residual_mse":
        recipe.update(temperature=None, class_centering=True, semantic_conditioning=True,
                      objective="half mean squared double-centered logit residual",
                      weight_normalization="2 * batch size * class count * pixel count")
    return recipe


def validate_scale_calibration(calibration, seed, manifest, manifest_sha256, teacher):
    """Bind the calibration to the same images, teacher and pre-update recipe."""
    expected = {"status": "measured_before_any_optimizer_update", "seed": seed,
                "manifest_sha256": manifest_sha256, "teacher": teacher,
                "training_images": [row["image"] for row in manifest["splits"]["train"][:32]],
                "model_mode": "eval", "augmentation": "none", "optimizer_updates": 0,
                "long_side": 512, "temperature": 4.0,
                "held_out_predictions_evaluated": False}
    if any(calibration.get(key) != value for key, value in expected.items()):
        raise ValueError("Calibration differs from the registered initial train-input protocol")
    state = calibration.get("model_state_sha256", "")
    if len(state) != 64 or any(char not in "0123456789abcdef" for char in state):
        raise ValueError("Calibration requires an initial student tensor digest")
    control_recipe("student_kd_scaled_cwd", calibration)


def control_distillation(model_name, teacher, student, mask, image_names=None):
    """Compute the unweighted control loss; the runner applies its coefficient."""
    if model_name == "student_kd_teacher_mass_conditional":
        return teacher_mass_conditional_distillation(teacher, student, mask)
    if model_name == "student_kd_zscore_cwd":
        return zscore_spatial_distillation(teacher, student, mask)
    if model_name == "student_kd_residual_mse":
        return residual_mse_distillation(teacher, student, mask)
    if model_name == "student_kd_scrambled_sqd":
        if image_names is None:
            raise ValueError("Scrambled SQD requires training image names")
        return scrambled_quotient_distillation(teacher, student, mask, image_names)
    if model_name == "student_kd_scaled_cwd":
        return channelwise_logit_distillation(teacher, student, mask, temperature=4.0)
    raise ValueError("Unknown registered SQD control")


def _validated(teacher, student, mask, temperature=4.0):
    if (teacher.ndim != 4 or teacher.shape != student.shape
            or mask.shape != teacher.shape[:1] + teacher.shape[2:]
            or not all(teacher.shape) or teacher.shape[1] < 2):
        raise ValueError("Expected matching nonempty BCHW logits and BHW labels, C >= 2")
    if (not teacher.is_floating_point() or not student.is_floating_point()
            or mask.dtype not in INTEGER_DTYPES
            or teacher.device != student.device or mask.device != student.device):
        raise ValueError("Floating logits and integer labels must share a device")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if ((mask < 0) | (mask >= teacher.shape[1])).any():
        raise ValueError("Fully annotated semantic labels are required")
    if not torch.isfinite(teacher).all() or not torch.isfinite(student).all():
        raise ValueError("Nonfinite logits are not supported")
    dtype = torch.float64 if torch.float64 in (teacher.dtype, student.dtype) else torch.float32
    return teacher.detach().to(dtype), student.to(dtype)


def centered_spatial_kl_components(teacher, student, mask, temperature=4.0):
    """Exact centered-CWD chain rule: full = mass + teacher-mass conditional.

    Returns T-squared-scaled, batch/channel-averaged terms. The conditional
    term alone is the registered deletion control; its weights are teacher
    probability masses, NOT ground-truth area fractions. Missing regions have
    zero weight and a harmless full-support conditional distribution.
    """
    target, prediction = _validated(teacher, student, mask, temperature)
    target = (target - target.mean(1, keepdim=True)).flatten(2) / temperature
    prediction = (prediction - prediction.mean(1, keepdim=True)).flatten(2) / temperature
    target_log, prediction_log = F.log_softmax(target, -1), F.log_softmax(prediction, -1)
    full = (target_log.exp() * (target_log - prediction_log)).sum(-1)
    mass, conditional = torch.zeros_like(full), torch.zeros_like(full)
    labels = mask.flatten(1)
    for group in range(teacher.shape[1]):
        region = labels.eq(group).unsqueeze(1)
        present = region.any(-1)
        support = region | ~present.unsqueeze(-1)
        # For an absent group, log mass is log(1); its explicit weight is zero.
        target_mass_log = torch.logsumexp(target_log.masked_fill(~support, -torch.inf), -1)
        prediction_mass_log = torch.logsumexp(prediction_log.masked_fill(~support, -torch.inf), -1)
        weight = target_mass_log.exp() * present
        target_cond = F.log_softmax(target.masked_fill(~support, -torch.inf), -1)
        prediction_cond = F.log_softmax(prediction.masked_fill(~support, -torch.inf), -1)
        difference = target_cond.masked_fill(~support, 0) - prediction_cond.masked_fill(~support, 0)
        conditional = conditional + weight * (target_cond.exp() * difference).sum(-1)
        mass = mass + weight * (target_mass_log - prediction_mass_log)
    return {"full": temperature ** 2 * full.mean(),
            "mass": temperature ** 2 * mass.mean(),
            "conditional": temperature ** 2 * conditional.mean()}


def teacher_mass_conditional_distillation(teacher, student, mask, temperature=4.0):
    """Drop only the region-mass KL from class-centered spatial CWD."""
    return centered_spatial_kl_components(teacher, student, mask, temperature)["conditional"]


def zscore_spatial_distillation(teacher, student, mask, temperature=4.0):
    """Declared spatial adaptation of per-pixel class logit standardization.

    Population standard deviation is clamped below at 1e-6. Original spatial
    CWD is applied afterward; this is not an official Logit Standardization run.
    """
    target, prediction = _validated(teacher, student, mask, temperature)
    target = (target - target.mean(1, keepdim=True)) / target.std(1, correction=0, keepdim=True).clamp_min(1e-6)
    prediction = ((prediction - prediction.mean(1, keepdim=True))
                  / prediction.std(1, correction=0, keepdim=True).clamp_min(1e-6))
    return channelwise_logit_distillation(target, prediction, mask, temperature)


def residual_mse_distillation(teacher, student, mask):
    """Half mean squared double-centered error, the SQD high-T limit."""
    target, prediction = _validated(teacher, student, mask)
    difference = target - prediction
    difference = (difference - difference.mean(1, keepdim=True)).flatten(2)
    labels = mask.flatten(1)
    square_sum = difference.sum() * 0.0
    for group in range(teacher.shape[1]):
        region = labels.eq(group).unsqueeze(1)
        count = region.sum(-1, keepdim=True).clamp_min(1)
        mean = (difference * region).sum(-1, keepdim=True) / count
        square_sum = square_sum + ((difference - mean).square() * region).sum()
    return 0.5 * square_sum / difference.numel()


def scramble_seed(image_name):
    """SHA256 of UTF-8 compact JSON [namespace, exact image stem], big-endian."""
    if not isinstance(image_name, str) or not image_name:
        raise ValueError("An exact nonempty training image stem is required")
    serialized = json.dumps([SCRAMBLE_NAMESPACE, image_name], ensure_ascii=False,
                            separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(serialized).digest(), "big")


def scrambled_semantic_groups(mask, image_names):
    """Permute each flattened label grid independently; preserve class counts.

    Use a local NumPy Generator(PCG64(full SHA256 integer)); never mutate the
    augmentation/training RNG. Labels are the already resized and augmented
    training labels. The same per-image permutation is used across epochs and
    seeds and applied to all channels. Native-resolution labels are not used.
    """
    if (mask.ndim != 3 or not all(mask.shape) or mask.dtype not in INTEGER_DTYPES
            or len(image_names) != mask.shape[0]):
        raise ValueError("Expected BHW integer labels and one image name per image")
    labels = mask.detach().cpu().numpy()
    output = []
    for name, values in zip(image_names, labels):
        generator = np.random.Generator(np.random.PCG64(scramble_seed(name)))
        permutation = generator.permutation(values.size)
        output.append(values.reshape(-1)[permutation].reshape(values.shape))
    return torch.from_numpy(np.stack(output)).to(device=mask.device, dtype=mask.dtype)


def scrambled_quotient_distillation(teacher, student, mask, image_names, temperature=4.0):
    _validated(teacher, student, mask, temperature)
    groups = scrambled_semantic_groups(mask, image_names)
    return quotient_spatial_distillation(teacher, student, groups, temperature)


def initial_loss_scale(sqd_losses, cwd_losses):
    """Fixed alpha = 3 sum(SQD)/sum(CWD), exactly 32 per-image initial losses.

    Inputs must come from the first 32 manifest-ordered TRAIN images without
    augmentation, teacher/student eval mode and before any optimizer updates.
    This arithmetic helper cannot establish that provenance; the launcher must.
    """
    sqd, cwd = list(sqd_losses), list(cwd_losses)
    if len(sqd) != 32 or len(cwd) != 32:
        raise ValueError("Exactly 32 per-image losses are required")
    if any(isinstance(x, bool) or not math.isfinite(x) or x < 0 for x in (*sqd, *cwd)):
        raise ValueError("Calibration losses must be finite and nonnegative")
    sqd_sum, cwd_sum = math.fsum(sqd), math.fsum(cwd)
    if cwd_sum == 0:
        raise ValueError("Zero CWD calibration sum cannot define a scale")
    coefficient = 3.0 * sqd_sum / cwd_sum
    if not math.isfinite(coefficient):
        raise ValueError("Calibration coefficient is nonfinite")
    return {"coefficient": coefficient, "sqd_sum": sqd_sum, "cwd_sum": cwd_sum,
            "images": 32, "scope": "initial loss magnitude only, not gradient magnitude"}
