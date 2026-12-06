"""Output CWD for the public-data runner (Shu et al., ICCV 2021).

Equation and normalization checked against the authors' CriterionCWD:
https://github.com/irfanICMLL/TorchDistiller/blob/78bac7cbe50634e0b880ef37eb8cd7e2560806e4/SemSeg-distill/utils/criterion.py
This implementation uses FP32 log_softmax for numerical stability.
"""

import math

import torch
import torch.nn.functional as F


def channelwise_logit_distillation(teacher, student, mask, temperature=4.0):
    """T^2/(B*C) times spatial KL(T||S), independently for every class.

    The current protocol has fully annotated labels. Reject ignored targets
    rather than silently inventing an extension to the original spatial loss.
    """
    if (teacher.ndim != 4 or teacher.shape != student.shape
            or teacher.shape[0:1] + teacher.shape[2:] != mask.shape
            or not all(teacher.shape)):
        raise ValueError("Expected nonempty, matching BCHW logits and BHW labels")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if ((mask < 0) | (mask >= student.shape[1])).any():
        raise ValueError("CWD protocol requires fully annotated class labels")
    teacher_probabilities = F.softmax(teacher.detach().float().flatten(2) / temperature, dim=-1)
    student_log_probabilities = F.log_softmax(student.float().flatten(2) / temperature, dim=-1)
    return temperature ** 2 * F.kl_div(
        student_log_probabilities, teacher_probabilities, reduction="sum"
    ) / (student.shape[0] * student.shape[1])
