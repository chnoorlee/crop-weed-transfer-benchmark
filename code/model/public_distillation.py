"""Teacher provenance and frozen inference for public-data logit KD runs."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from dataset.public_agriculture import sha256
from model.public_quotient_kd import QUOTIENT_MODES
from model.public_quotient_controls import QUOTIENT_CONTROL_MODES


KD_MODELS = {
    "student_kd_uniform": "uniform",
    "student_kd_crop_weed": "crop_weed",
    "student_kd_all_boundaries": "all",
    "student_kd_cwd": "channelwise",
    "student_kd_teacher_correct": "teacher_correct",
    **{name: "quotient_spatial" for name in QUOTIENT_MODES},
    **{name: "quotient_control" for name in QUOTIENT_CONTROL_MODES},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def teacher_provenance(run, manifest, long_side, sam_checkpoint, code_root):
    """Reject unmatched, unverified or changed teachers before KD training."""
    run = Path(run).resolve()
    result, config = read_json(run / "result.json"), read_json(run / "config.json")
    if (result["status"] != "completed" or result["evidence_kind"] != "measured_public_data"
            or result["distillation_evaluated"] or result["jetson_evaluated"]):
        raise ValueError("KD requires a completed, supervised public-data teacher")
    if config["model"] not in ("sam_frozen_decoder", "sam_faa_logit_bce"):
        raise ValueError("Unsupported teacher; record a separate comparison protocol")
    for key in ("dataset", "model", "seed", "epochs", "train_size", "eval_size", "eval_split"):
        if result[key] != config[key]:
            raise ValueError(f"Teacher result/config disagree: {key}")
    for filename, key in (("last.pt", "checkpoint_sha256"), ("config.json", "config_sha256"),
                          ("dataset_manifest.json", "manifest_sha256")):
        if sha256(run / filename) != result[key]:
            raise ValueError(f"Teacher artifact hash mismatch: {filename}")
    if read_json(run / "dataset_manifest.json") != manifest or config["long_side"] != long_side:
        raise ValueError("Teacher and student must use identical data, labels and input geometry")
    if manifest["classes"] != ["background", "crop", "weed"]:
        raise ValueError("Teacher class order does not match the public-data convention")
    if sha256(sam_checkpoint) != config["sam_checkpoint_sha256"]:
        raise ValueError("Official SAM initialization differs from the teacher record")
    replay = read_json(run / "checkpoint_replay.json")
    if (replay["status"] != "passed" or replay["different_pixels"] != 0
            or replay["images"] != result["eval_size"]
            or any(replay[key] != result[key] for key in ("checkpoint_sha256", "config_sha256"))):
        raise ValueError("Teacher needs a matching, successful full checkpoint replay")
    for relative, expected in config["source_sha256"].items():
        archived = (run / "source_archive" / relative).resolve()
        if not archived.is_relative_to(run / "source_archive") or sha256(archived) != expected:
            raise ValueError(f"Teacher source archive changed: {relative}")
    inference_files = ("model/teacher.py", "model/sam_wrapper.py", "model/faa.py")
    for relative in inference_files:
        if sha256(Path(code_root) / relative) != config["source_sha256"][relative]:
            raise ValueError(f"Teacher inference implementation changed: {relative}")
    return {"run": str(run), "model": config["model"],
            "checkpoint_sha256": result["checkpoint_sha256"],
            "config_sha256": result["config_sha256"],
            "result_sha256": sha256(run / "result.json"),
            "manifest_sha256": result["manifest_sha256"],
            "replay_sha256": sha256(run / "checkpoint_replay.json"),
            "sam_checkpoint_sha256": config["sam_checkpoint_sha256"],
            "source_sha256": {name: config["source_sha256"][name] for name in inference_files},
            "inference": "frozen eval mode, no gradient, FP16 autocast, microbatch 1",
            "feature_distillation": False}


@contextmanager
def preserve_random_state():
    """Teacher construction must not change student dropout or augmentation RNG."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def state_digest(model):
    """Hash named tensor contents, avoiding serialization metadata differences."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        descriptor = [name, str(value.dtype), list(value.shape)]
        digest.update(json.dumps(descriptor, separators=(",", ":")).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def load_frozen_teacher(provenance, sam_checkpoint, factory, device="cuda"):
    run = Path(provenance["run"])
    if sha256(run / "last.pt") != provenance["checkpoint_sha256"]:
        raise ValueError("Teacher checkpoint changed after provenance validation")
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if (saved["config"] != read_json(run / "config.json")
            or saved["epoch"] != saved["config"]["epochs"]):
        raise ValueError("Teacher checkpoint is not the final recorded training epoch")
    if any(not value.isfinite().all() for value in saved["model_state_dict"].values()
           if value.is_floating_point()):
        raise ValueError("Teacher checkpoint contains nonfinite model values")
    with preserve_random_state():
        model = factory(provenance["model"], pretrained=False, sam_checkpoint=sam_checkpoint)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        model.requires_grad_(False)
        model.eval()
        model = model.to(device)
    return model


@torch.no_grad()
def frozen_teacher_logits(teacher, images):
    if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
        raise ValueError("Distillation teacher must remain frozen and in eval mode")
    predictions = []
    for image in images.split(1):
        result = teacher(image)
        predictions.append(result[0] if isinstance(result, tuple) else result["logits"])
    return torch.cat(predictions)
