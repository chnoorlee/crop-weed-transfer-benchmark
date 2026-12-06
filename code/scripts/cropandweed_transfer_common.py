"""Artifact and label checks for the fixed CropAndWeed transfer experiment."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


MODELS = ("student_supervised", "sam_faa_logit_bce", "student_kd_uniform",
          "student_kd_crop_weed", "student_kd_all_boundaries")
COHORT_SHA = "301a7561a784899a8b7989bce9b140b4d576bb741033322cb2e87ae9c485e3ef"
INFERENCE = {"long_side": 512, "input_hw": [288, 512], "batch_size": 1,
             "precision": "AMP FP16", "normalization_mean": [0.485, 0.456, 0.406],
             "normalization_std": [0.229, 0.224, 0.225],
             "resize": "torchvision PIL bilinear, antialias=True",
             "output_resize": "bilinear logits, align_corners=False, then argmax",
             "ignore_index": 255, "test_time_augmentation": False}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def checked_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact path leaves its recorded root")
    return path


def exact_files(directory, names):
    entries = list(Path(directory).iterdir())
    if any(not path.is_file() for path in entries) or {path.name for path in entries} != set(names):
        raise ValueError("Incomplete, extra or non-file prediction/data entries")


def check_hashes(root, hashes):
    for relative, expected in hashes.items():
        if digest(checked_path(root, relative)) != expected:
            raise ValueError(f"Changed artifact: {relative}")


def load_data(root, verification_path):
    root = Path(root)
    cohort = read_json(root / "cohort.json")
    verification = read_json(verification_path)
    download = read_json(root / "download_complete.json")
    if (digest(root / "cohort.json") != COHORT_SHA
            or verification.get("status") != "passed"
            or verification["cohort_sha256"] != COHORT_SHA
            or download.get("status") != "completed"
            or download["cohort_sha256"] != COHORT_SHA
            or verification["download_receipt_sha256"] != digest(root / "download_complete.json")
            or verification["images"] != 605 or verification["sessions"] != 48
            or verification["byte_duplicate_images"] != 0
            or not verification["mapped_masks_exactly_match_original_source"]):
        raise ValueError("Incomplete or changed fixed-cohort data verification")
    rows = verification["files"]
    names = [row["id"] for row in rows]
    source_rows = {row["id"]: row for row in cohort["source_annotations"]}
    if (len(names) != 605 or len(set(names)) != 605
            or set(names) != set(source_rows)
            or {row["session"] for row in rows} != set(cohort["sessions"])):
        raise ValueError("Data verification does not cover the fixed cohort")
    exact_files(root / "images", [name + ".jpg" for name in names])
    exact_files(root / "semantics", [name + ".png" for name in names])
    for row in rows:
        if row["session"] != source_rows[row["id"]]["session"]:
            raise ValueError("Recording-session assignment changed")
        check_hashes(root, {f"images/{row['id']}.jpg": row["image_sha256"],
                            f"semantics/{row['id']}.png": row["mask_sha256"]})
    return rows, verification


def label_confusion(prediction, target):
    if (prediction.shape != target.shape or prediction.ndim != 2
            or prediction.dtype.kind not in "iu" or target.dtype.kind not in "iu"
            or not np.isin(prediction, [0, 1, 2]).all()
            or not np.isin(target, [0, 1, 2, 255]).all()):
        raise ValueError("Invalid native prediction/target labels or geometry")
    valid = target != 255
    encoded = 3 * target[valid].astype(np.int64) + prediction[valid]
    return np.bincount(encoded, minlength=9).reshape(3, 3)


def metrics(confusion):
    intersection = np.diag(confusion).astype(np.float64)
    union = confusion.sum(0) + confusion.sum(1) - intersection
    iou = np.divide(intersection, union, out=np.zeros(3), where=union > 0)
    return {"confusion_matrix": confusion.tolist(), "valid_pixels": int(confusion.sum()),
            "per_class_IoU_percent": (iou * 100).tolist(), "mIoU_percent": float(iou.mean() * 100)}


def add_session(sessions, session, confusion, ignored):
    row = sessions.setdefault(session, {"images": 0, "ignored_pixels": 0,
                                        "confusion_matrix": np.zeros((3, 3), np.int64)})
    row["images"] += 1
    row["ignored_pixels"] += ignored
    row["confusion_matrix"] += confusion


def session_records(sessions):
    return {key: {"images": row["images"], "ignored_pixels": row["ignored_pixels"],
                  **metrics(row["confusion_matrix"])} for key, row in sorted(sessions.items())}


def validate_replay(replay, result):
    if (replay.get("status") != "passed" or replay["different_pixels"] != 0
            or replay["images"] != 772 or len(replay["per_image"]) != 772
            or len({row["name"] for row in replay["per_image"]}) != 772
            or any(row["different_pixels"] != 0 for row in replay["per_image"])
            or replay["checkpoint_sha256"] != result["checkpoint_sha256"]
            or replay["config_sha256"] != result["config_sha256"]):
        raise ValueError("Source checkpoint replay incomplete or mismatched")


def load_gate(path, rehash=True):
    gate = read_json(path)
    if (gate.get("status") != "ready" or gate["inference"] != INFERENCE
            or set(gate["models"]) != set(MODELS) or gate["cohort_sha256"] != COHORT_SHA):
        raise ValueError("Incomplete model gate or changed inference protocol")
    if rehash:
        for artifact in gate["artifacts"]:
            if digest(artifact["path"]) != artifact["sha256"]:
                raise ValueError("Changed gate dependency")
        for model, row in gate["models"].items():
            check_hashes(row["run"], row["artifacts"])
            config = read_json(Path(row["run"]) / "config.json")
            if config["model"] != model or config["seed"] != 0:
                raise ValueError("Model gate and source identity disagree")
            check_hashes(Path(row["run"]) / "source_archive", config["source_sha256"])
    return gate
