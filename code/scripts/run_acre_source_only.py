"""Gate, infer, independently verify, and summarize source-only ACRE runs."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import importlib.util
import json
from pathlib import Path, PurePosixPath
import platform
import shutil
import statistics
import sys
import zipfile

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms import functional as TF


MODELS = ("student_kd_uniform", "student_kd_teacher_correct")
SEEDS = (0, 1, 2)
RUN_ORDER = tuple((model, seed) for model in MODELS for seed in SEEDS)
MODEL_LABELS = {
    "student_kd_uniform": "Uniform KD",
    "student_kd_teacher_correct": "Teacher-correct KD",
}
SOURCE_RUNS = {
    ("student_kd_uniform", 0):
        "results/real/phenobench_logit_kd_v1/student_kd_uniform_seed0",
    ("student_kd_uniform", 1):
        "results/real/phenobench_student_replication_v1/student_kd_uniform_seed1",
    ("student_kd_uniform", 2):
        "results/real/phenobench_student_replication_v1/student_kd_uniform_seed2",
    ("student_kd_teacher_correct", 0):
        "results/real/phenobench_teacher_correct_kd_v1/student_kd_teacher_correct_seed0",
    ("student_kd_teacher_correct", 1):
        "results/real/phenobench_teacher_correct_kd_v1/student_kd_teacher_correct_seed1",
    ("student_kd_teacher_correct", 2):
        "results/real/phenobench_teacher_correct_kd_v1/student_kd_teacher_correct_seed2",
}
SOURCE_CHECKPOINT_SHA256 = {
    ("student_kd_uniform", 0):
        "f879d20d359eb96145784e6b584e0cabfcb1efae81af225d44ac676a1029cecd",
    ("student_kd_uniform", 1):
        "c6e062526d84e6f34c207ffdd3f533be70350248fe5f1d0191cf14013c7e26ef",
    ("student_kd_uniform", 2):
        "136a144f676e060734af6dc90c9fe0391c6ce7dcc901052df06fe39007b0da4e",
    ("student_kd_teacher_correct", 0):
        "2d76addee65dfe2ec518c55f0858f78b7c3b8604cd3f031a23988c11ac86a055",
    ("student_kd_teacher_correct", 1):
        "7e5543980e8f65bcfcd2d4cdd1cfc6b0b49632a6a93fe66174c0c309a56bb7ef",
    ("student_kd_teacher_correct", 2):
        "1ad345473a92dfc20a00a4735443883a636fa4bfdda47129fbee66ffe698b095",
}
SOURCE_ARTIFACTS = (
    "last.pt",
    "config.json",
    "result.json",
    "dataset_manifest.json",
    "checkpoint_replay.json",
    "per_image.json",
    "initialization.json",
    "official_evaluation/all/eval_semantics.yaml",
)
PHENOBENCH_MANIFEST_SHA256 = (
    "217983c5a63959995b7095cb8f0260601ff9e6b32baf94c79a69b2c4a00874f0"
)
ARCHIVE_RELATIVE = "data/downloads/The_ACRE_Crop-Weed_Dataset.zip"
SEMANTIC_RELATIVE = "results/real/acre_semantic_masks_v2"
PROTOCOL_RELATIVE = "research/ACRE_SOURCE_ONLY_EVALUATION_PROTOCOL.md"
ARCHIVE_SHA256 = "9dc580237619e9cfc618d325a8e500775d30131a2f4a42eab22d37eecf6eb781"
SEMANTIC_MANIFEST_SHA256 = (
    "0f9818bc5ac82f9fb3d557d540b0676f9fcf1f57212a64b5e704670e8c683c03"
)
SEMANTIC_RECEIPT_SHA256 = (
    "524f811126060baf6ee3af7cae052444f1dfe8b0fa21f7dad12dad3cb31becc3"
)
SEMANTIC_VERIFICATION_SHA256 = (
    "be1065ef19da705516e9d5f329d586dcc1149161661d0092d5e427678a2e98db"
)
SEMANTIC_PROTOCOL_SHA256 = (
    "7d9f8aacfcdee56c7d3ca9b1ecd559897dbd8e6453b350c77a247aab98e94c56"
)
WIDTH, HEIGHT = 2046, 1080
INPUT_HW = (270, 512)
BATCHES = (
    "Bean/2022-06-08-16-09",
    "Bean/2022-06-08-17-24",
    "Bean/2022-06-09-10-18",
    "Bean/2022-06-09-11-06",
    "Bean/2022-06-10-10-50",
    "Maize/2022-06-08-16-44",
    "Maize/2022-06-08-17-38",
    "Maize/2022-06-09-10-26",
    "Maize/2022-06-09-10-58",
    "Maize/2022-06-10-10-39",
)
CROPS = ("Bean", "Maize")
INFERENCE = {
    "source_geometry_wh": [WIDTH, HEIGHT],
    "input_hw": list(INPUT_HW),
    "long_side": 512,
    "batch_size": 1,
    "precision": "CUDA AMP FP16",
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "input_resize": "torchvision PIL bilinear, antialias=True",
    "output_resize": "FP32 bilinear logits to 1080x2046, align_corners=False, then argmax",
    "ignore_index": 255,
    "test_time_augmentation": False,
    "cudnn_benchmark": False,
    "cudnn_deterministic": True,
    "tf32": False,
}
PRIMARY_RULE = {
    "positive_global_delta_seeds_required": 2,
    "mean_global_delta_strictly_positive": True,
    "positive_batch_macro_delta_seeds_required": 2,
    "mean_batch_macro_delta_strictly_positive": True,
    "all_conditions_conjunctive": True,
}
IMPLEMENTATION_FILES = ("run_acre_source_only.py", "verify_public_results.py")
METRIC_TOLERANCE = 1e-12


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def byte_digest(value):
    return hashlib.sha256(value).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def checked_path(root, relative):
    logical = PurePosixPath(relative)
    if logical.is_absolute() or not logical.parts or any(
            part in {"", ".", ".."} for part in logical.parts):
        raise ValueError(f"Unsafe relative path: {relative}")
    root = Path(root).resolve()
    result = root.joinpath(*logical.parts).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Path escapes root: {relative}")
    return result


def check_hashes(root, hashes):
    for relative, expected in hashes.items():
        if digest(checked_path(root, relative)) != expected:
            raise ValueError(f"Changed artifact: {relative}")


def implementation_hashes():
    root = Path(__file__).resolve().parent
    return {name: digest(root / name) for name in IMPLEMENTATION_FILES}


def archive_implementation(out, expected):
    destination = Path(out) / "source_archive"
    destination.mkdir()
    root = Path(__file__).resolve().parent
    for name in IMPLEMENTATION_FILES:
        shutil.copyfile(root / name, destination / name)
    check_hashes(destination, expected)


def prediction_path(root, identity):
    return checked_path(root, identity + ".png")


def check_prediction_set(root, identities):
    root = Path(root)
    expected = {identity + ".png" for identity in identities}
    expected_directories = set()
    for relative in expected:
        parent = PurePosixPath(relative).parent
        while parent != PurePosixPath("."):
            expected_directories.add(parent.as_posix())
            parent = parent.parent
    actual = {path.relative_to(root).as_posix()
              for path in root.rglob("*") if path.is_file()}
    actual_directories = {path.relative_to(root).as_posix()
                          for path in root.rglob("*") if path.is_dir()}
    if (len(expected) != len(identities) or actual != expected
            or actual_directories != expected_directories):
        raise ValueError("Missing, extra, or duplicated native predictions")


def confusion(prediction, target):
    if (prediction.shape != target.shape or prediction.ndim != 2
            or prediction.dtype.kind not in "iu" or target.dtype.kind not in "iu"
            or not np.isin(prediction, [0, 1, 2]).all()
            or not np.isin(target, [0, 1, 2, 255]).all()):
        raise ValueError("Invalid native prediction or target")
    valid = target != 255
    encoded = target[valid].astype(np.int64) * 3 + prediction[valid].astype(np.int64)
    return np.bincount(encoded, minlength=9).reshape(3, 3)


def independent_confusion(prediction, target):
    if (prediction.dtype != np.uint8 or prediction.shape != target.shape
            or prediction.ndim != 2 or not np.isin(prediction, [0, 1, 2]).all()
            or not np.isin(target, [0, 1, 2, 255]).all()):
        raise ValueError("Independent scorer received invalid native labels")
    matrix = np.zeros((3, 3), dtype=np.int64)
    valid = target != 255
    np.add.at(matrix, (
        target[valid].astype(np.int64), prediction[valid].astype(np.int64)), 1)
    return matrix


def metrics(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.shape != (3, 3) or np.any(matrix < 0):
        raise ValueError("Invalid confusion matrix")
    intersection = np.diag(matrix).astype(np.float64)
    union = matrix.sum(0) + matrix.sum(1) - intersection
    iou = np.divide(intersection, union, out=np.zeros(3), where=union > 0)
    return {
        "confusion_matrix": matrix.tolist(),
        "valid_pixels": int(matrix.sum()),
        "per_class_IoU_percent": (100.0 * iou).tolist(),
        "mIoU_percent": float(100.0 * iou.mean()),
    }


def independent_metrics(matrix):
    matrix = np.asarray(matrix)
    if matrix.shape != (3, 3) or matrix.dtype.kind not in "iu" or np.any(matrix < 0):
        raise ValueError("Independent scorer received an invalid confusion matrix")
    values = []
    for index in range(3):
        intersection = int(matrix[index, index])
        union = int(matrix[index, :].sum()) + int(matrix[:, index].sum()) - intersection
        values.append(0.0 if union == 0 else 100.0 * intersection / union)
    return {
        "confusion_matrix": matrix.tolist(),
        "valid_pixels": int(matrix.sum()),
        "per_class_IoU_percent": values,
        "mIoU_percent": float(sum(values) / 3.0),
    }


def metric_difference(first, second):
    required = {"confusion_matrix", "valid_pixels", "per_class_IoU_percent", "mIoU_percent"}
    if (not isinstance(first, dict) or not isinstance(second, dict)
            or not required.issubset(first) or not required.issubset(second)):
        raise ValueError("Metric records are incomplete or nonfinite")
    if (first["confusion_matrix"] != second["confusion_matrix"]
            or first["valid_pixels"] != second["valid_pixels"]):
        raise ValueError("Integer metric sufficient statistics disagree")
    left = first["per_class_IoU_percent"]
    right = second["per_class_IoU_percent"]
    if not isinstance(left, list) or not isinstance(right, list):
        raise ValueError("Metric records are incomplete or nonfinite")
    left_values = [*left, first["mIoU_percent"]]
    right_values = [*right, second["mIoU_percent"]]
    values = left_values + right_values
    if (len(left_values) != 4 or len(right_values) != 4
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   for value in values)
            or not np.isfinite(values).all()):
        raise ValueError("Metric records are incomplete or nonfinite")
    return float(np.max(np.abs(np.asarray(left_values) - np.asarray(right_values))))


def add_group(groups, key, matrix, ignored):
    row = groups.setdefault(key, {
        "images": 0,
        "ignored_pixels": 0,
        "confusion_matrix": np.zeros((3, 3), dtype=np.int64),
    })
    row["images"] += 1
    row["ignored_pixels"] += int(ignored)
    row["confusion_matrix"] += matrix


def group_records(groups, expected_keys):
    if set(groups) != set(expected_keys):
        raise ValueError("Group inventory differs from the frozen cohort")
    return {
        key: {
            "images": groups[key]["images"],
            "ignored_pixels": groups[key]["ignored_pixels"],
            **metrics(groups[key]["confusion_matrix"]),
        }
        for key in expected_keys
    }


def independent_group_records(groups, expected_keys):
    if set(groups) != set(expected_keys):
        raise ValueError("Independent group inventory differs from the frozen cohort")
    return {
        key: {
            "images": groups[key]["images"],
            "ignored_pixels": groups[key]["ignored_pixels"],
            **independent_metrics(groups[key]["confusion_matrix"]),
        }
        for key in expected_keys
    }


def group_metric_difference(first, second):
    if set(first) != set(second):
        raise ValueError("Group metric identities disagree")
    difference = 0.0
    for key in first:
        if (first[key].get("images") != second[key].get("images")
                or first[key].get("ignored_pixels") != second[key].get("ignored_pixels")):
            raise ValueError("Group counts disagree")
        difference = max(difference, metric_difference(first[key], second[key]))
    return difference


def batch_macro(records):
    if list(records) != list(BATCHES):
        raise ValueError("Batch macro requires the ten frozen acquisition batches in order")
    values = [records[batch]["mIoU_percent"] for batch in BATCHES]
    if (any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values)
            or not np.isfinite(values).all()):
        raise ValueError("Batch metrics must be finite numeric values")
    return float(statistics.mean(values))


def mean_sd(values):
    values = [float(value) for value in values]
    if len(values) != 3 or not np.isfinite(values).all():
        raise ValueError("Exactly three finite seed values are required")
    return {
        "mean": float(statistics.mean(values)),
        "sample_sd": float(statistics.stdev(values)),
        "values": values,
    }


def confirmation_decision(global_deltas, batch_macro_deltas, rule):
    if rule != PRIMARY_RULE:
        raise ValueError("Decision rule differs from the prospectively frozen rule")
    if set(global_deltas) != set(SEEDS) or set(batch_macro_deltas) != set(SEEDS):
        raise ValueError("Decision inputs must cover exactly three paired seeds")
    global_values = [float(global_deltas[seed]) for seed in SEEDS]
    macro_values = [float(batch_macro_deltas[seed]) for seed in SEEDS]
    if not np.isfinite(global_values + macro_values).all():
        raise ValueError("Decision inputs must be finite")
    global_positive = sum(value > 0 for value in global_values)
    macro_positive = sum(value > 0 for value in macro_values)
    result = {
        "positive_global_delta_seed_count": global_positive,
        "positive_global_delta_seeds_required":
            rule["positive_global_delta_seeds_required"],
        "condition_1_pass":
            global_positive >= rule["positive_global_delta_seeds_required"],
        "mean_global_delta": float(statistics.mean(global_values)),
        "condition_2_pass": statistics.mean(global_values) > 0,
        "positive_batch_macro_delta_seed_count": macro_positive,
        "positive_batch_macro_delta_seeds_required":
            rule["positive_batch_macro_delta_seeds_required"],
        "condition_3_pass":
            macro_positive >= rule["positive_batch_macro_delta_seeds_required"],
        "mean_batch_macro_delta": float(statistics.mean(macro_values)),
        "condition_4_pass": statistics.mean(macro_values) > 0,
    }
    result["passed"] = all(result[f"condition_{index}_pass"] for index in range(1, 5))
    return result


def source_image_member(record):
    member = PurePosixPath(record["source_xml_member"])
    expected = PurePosixPath("data") / (record["id"] + ".xml")
    if member != expected or member.suffix != ".xml":
        raise ValueError("Semantic identity does not map to the expected archive member")
    return member.with_suffix(".jpg").as_posix()


def load_target(semantic_root, record):
    path = checked_path(semantic_root, record["mask"])
    if digest(path) != record["mask_png_sha256"]:
        raise ValueError("Target PNG bytes changed")
    with Image.open(path) as image:
        image.load()
        if image.mode != "L" or image.size != (WIDTH, HEIGHT):
            raise ValueError("Unexpected target encoding or geometry")
        target = np.asarray(image).copy()
    if byte_digest(target.tobytes()) != record["mask_decoded_sha256"]:
        raise ValueError("Decoded target pixels changed")
    return target


def validate_dataset(workspace, rehash_masks=True):
    workspace = Path(workspace).resolve()
    archive = workspace / ARCHIVE_RELATIVE
    semantic_root = workspace / SEMANTIC_RELATIVE
    manifest_path = semantic_root / "manifest.json"
    receipt_path = semantic_root / "receipt.json"
    verification_path = semantic_root / "independent_verification.json"
    observed = {
        "archive": digest(archive),
        "manifest": digest(manifest_path),
        "receipt": digest(receipt_path),
        "verification": digest(verification_path),
    }
    expected = {
        "archive": ARCHIVE_SHA256,
        "manifest": SEMANTIC_MANIFEST_SHA256,
        "receipt": SEMANTIC_RECEIPT_SHA256,
        "verification": SEMANTIC_VERIFICATION_SHA256,
    }
    if observed != expected:
        raise ValueError("ACRE archive or semantic evidence hash changed")
    manifest = read_json(manifest_path)
    receipt = read_json(receipt_path)
    verification = read_json(verification_path)
    if (manifest.get("archive_sha256") != ARCHIVE_SHA256
            or manifest.get("protocol_sha256") != SEMANTIC_PROTOCOL_SHA256
            or receipt.get("status") != "built_pending_independent_verification"
            or receipt.get("manifest_sha256") != SEMANTIC_MANIFEST_SHA256
            or receipt.get("model_evaluation_permitted") is not False
            or receipt.get("predictions_generated") is not False
            or receipt.get("accuracy_measured") is not False
            or verification.get("status") != "passed"
            or verification.get("semantic_rasterization_gate") != "passed"
            or verification.get("masks_replayed") != 1000
            or verification.get("different_masks") != 0
            or verification.get("different_pixels") != 0
            or verification.get("receipt_sha256") != SEMANTIC_RECEIPT_SHA256
            or verification.get("manifest_sha256") != SEMANTIC_MANIFEST_SHA256
            or verification.get("archive_sha256") != ARCHIVE_SHA256):
        raise ValueError("ACRE semantic-rasterization evidence is incomplete")
    records = manifest.get("samples")
    if (not isinstance(records, list) or len(records) != 1000
            or len({row.get("id") for row in records}) != 1000):
        raise ValueError("ACRE semantic manifest lacks 1,000 unique samples")
    included = [row for row in records if row.get("included") is True]
    excluded = [row for row in records if row.get("included") is False]
    if (len(included) != 997 or len(excluded) != 3
            or any(row.get("state") != "done" for row in included)
            or any(row.get("state") == "done" for row in excluded)
            or tuple(sorted({row.get("batch") for row in included})) != tuple(sorted(BATCHES))
            or tuple(sorted({row.get("crop") for row in included})) != tuple(sorted(CROPS))):
        raise ValueError("ACRE evaluation cohort differs from the frozen protocol")
    mask_inventory = {row["mask"] for row in records}
    observed_masks = {
        path.relative_to(semantic_root).as_posix()
        for path in (semantic_root / "masks").rglob("*.png")
    }
    if observed_masks != mask_inventory:
        raise ValueError("ACRE semantic-mask inventory changed")
    support = Counter()
    ignored = 0
    batch_counts = Counter()
    crop_counts = Counter()
    for row in included:
        if (row.get("filename") != PurePosixPath(row["id"]).name + ".jpg"
                or row.get("mask") != "masks/" + row["id"] + ".png"
                or not isinstance(row.get("source_image_sha256"), str)
                or len(row["source_image_sha256"]) != 64):
            raise ValueError("ACRE source identity or mask path changed")
        source_image_member(row)
        labels = row.get("label_pixels", {})
        if set(labels) != {"0", "1", "2", "255"}:
            raise ValueError("ACRE per-image support schema changed")
        if sum(labels.values()) != WIDTH * HEIGHT:
            raise ValueError("ACRE per-image support does not cover native geometry")
        for label in (0, 1, 2):
            support[label] += labels[str(label)]
        ignored += labels["255"]
        batch_counts[row["batch"]] += 1
        crop_counts[row["crop"]] += 1
        if rehash_masks:
            load_target(semantic_root, row)
    if (set(batch_counts) != set(BATCHES) or set(crop_counts) != set(CROPS)
            or sum(support.values()) + ignored != 997 * WIDTH * HEIGHT):
        raise ValueError("ACRE aggregate evaluation support changed")
    return {
        "archive": archive,
        "semantic_root": semantic_root,
        "records": included,
        "hashes": expected,
        "support": [support[index] for index in range(3)],
        "ignored_pixels": ignored,
        "batch_counts": {key: batch_counts[key] for key in BATCHES},
        "crop_counts": {key: crop_counts[key] for key in CROPS},
    }


def validate_replay(replay, result):
    if (replay.get("status") != "passed" or replay.get("different_pixels") != 0
            or replay.get("images") != 772
            or not isinstance(replay.get("per_image"), list)
            or len(replay["per_image"]) != 772
            or len({row.get("name") for row in replay["per_image"]}) != 772
            or any(row.get("different_pixels") != 0 for row in replay["per_image"])
            or replay.get("checkpoint_sha256") != result.get("checkpoint_sha256")
            or replay.get("config_sha256") != result.get("config_sha256")):
        raise ValueError("Source checkpoint replay is incomplete or mismatched")


def verify_source_predictions(run, model, source_data_root):
    import verify_public_results as verifier

    registered = model not in verifier.KD_KINDS
    if registered:
        if model != "student_kd_teacher_correct":
            raise ValueError("Unexpected unregistered source model")
        verifier.KD_KINDS[model] = "teacher_correct"
    try:
        return verifier.verify_run(run, source_data_root)
    finally:
        if registered:
            del verifier.KD_KINDS[model]


def source_record(workspace, model, seed, perform_independent_verification):
    run = (workspace / SOURCE_RUNS[(model, seed)]).resolve()
    config = read_json(run / "config.json")
    result = read_json(run / "result.json")
    replay = read_json(run / "checkpoint_replay.json")
    if (config.get("dataset") != "phenobench" or config.get("model") != model
            or config.get("seed") != seed or config.get("epochs") != 30
            or config.get("long_side") != 512
            or config.get("manifest_sha256") != PHENOBENCH_MANIFEST_SHA256
            or result.get("status") != "completed" or result.get("dataset") != "phenobench"
            or result.get("model") != model or result.get("seed") != seed
            or result.get("epochs") != 30 or result.get("manifest_sha256") !=
            PHENOBENCH_MANIFEST_SHA256 or result.get("jetson_evaluated") is not False
            or result.get("checkpoint_sha256") != digest(run / "last.pt")
            or result.get("checkpoint_sha256") != SOURCE_CHECKPOINT_SHA256[(model, seed)]
            or result.get("config_sha256") != digest(run / "config.json")):
        raise ValueError(f"Incomplete or changed source run: {model} seed {seed}")
    validate_replay(replay, result)
    source_hashes = config.get("source_sha256")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise ValueError("Source code snapshot is not hash-bound")
    check_hashes(run / "source_archive", source_hashes)
    artifacts = {name: digest(run / name) for name in SOURCE_ARTIFACTS}
    if perform_independent_verification:
        receipt, verified_config = verify_source_predictions(
            run, model, workspace / "data/PhenoBench")
        if (verified_config != config or receipt.get("model") != model
                or receipt.get("seed") != seed
                or receipt.get("checkpoint_sha256") != artifacts["last.pt"]):
            raise ValueError("Independent source verification disagrees with the run")
        source_metrics = {
            "mIoU_percent": receipt["mIoU_percent"],
            "per_class_IoU_percent": receipt["per_class_IoU_percent"],
        }
    else:
        source_metrics = {
            "mIoU_percent": 100.0 * result["metrics"]["mIoU"],
            "per_class_IoU_percent": [
                100.0 * value for value in result["metrics"]["per_class_IoU"]],
        }
    return {
        "model": model,
        "seed": seed,
        "run": str(run),
        "source_metrics": source_metrics,
        "artifacts": artifacts,
        "training_source_sha256": source_hashes,
        "source_prediction_verification": "independently rescored from 772 saved native predictions",
    }


def dataset_gate_record(data):
    return {
        "archive": str(data["archive"]),
        "semantic_root": str(data["semantic_root"]),
        "hashes": data["hashes"],
        "images": len(data["records"]),
        "native_geometry_wh": [WIDTH, HEIGHT],
        "class_support": data["support"],
        "ignored_pixels": data["ignored_pixels"],
        "batches": data["batch_counts"],
        "crops": data["crop_counts"],
    }


def validate_gate_schema(gate):
    expected_order = [{"model": model, "seed": seed} for model, seed in RUN_ORDER]
    if (gate.get("status") != "ready_before_acre_source_only_inference"
            or gate.get("models") != list(MODELS) or gate.get("seeds") != list(SEEDS)
            or gate.get("run_order") != expected_order
            or gate.get("inference") != INFERENCE
            or gate.get("primary_rule") != PRIMARY_RULE
            or gate.get("target_tuning") is not False
            or gate.get("target_inference_performed") is not False
            or gate.get("claim_boundary") !=
            "external-cohort confirmation of a prior-art diagnostic; not a novel method"
            or set(gate.get("implementation_sha256", {})) != set(IMPLEMENTATION_FILES)
            or len(gate.get("source_runs", [])) != 6
            or gate.get("all_six_runs_required_regardless_of_interim_values") is not True
            or gate.get("jetson_evaluated") is not False):
        raise ValueError("Incomplete or changed ACRE source-only gate")
    identities = [(row.get("model"), row.get("seed")) for row in gate["source_runs"]]
    if identities != list(RUN_ORDER):
        raise ValueError("Gate source runs differ from the frozen run order")


def validate_gated_sources(gate, workspace):
    checkpoints = set()
    for row, identity in zip(gate["source_runs"], RUN_ORDER, strict=True):
        model, seed = identity
        expected_run = (workspace / SOURCE_RUNS[identity]).resolve()
        run = Path(row.get("run", "")).resolve()
        if (run != expected_run or row.get("model") != model or row.get("seed") != seed
                or set(row.get("artifacts", {})) != set(SOURCE_ARTIFACTS)
                or not isinstance(row.get("training_source_sha256"), dict)):
            raise ValueError("Gated source-run identity or inventory changed")
        check_hashes(run, row["artifacts"])
        check_hashes(run / "source_archive", row["training_source_sha256"])
        refreshed = source_record(workspace, model, seed, False)
        gated_without_metrics = {key: value for key, value in row.items()
                                 if key != "source_metrics"}
        refreshed_without_metrics = {key: value for key, value in refreshed.items()
                                     if key != "source_metrics"}
        gated_metrics = row.get("source_metrics", {})
        refreshed_metrics = refreshed["source_metrics"]
        gated_values = [gated_metrics.get("mIoU_percent"),
                        *gated_metrics.get("per_class_IoU_percent", [])]
        refreshed_values = [refreshed_metrics["mIoU_percent"],
                            *refreshed_metrics["per_class_IoU_percent"]]
        if (gated_without_metrics != refreshed_without_metrics
                or len(gated_values) != 4
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       for value in gated_values + refreshed_values)
                or not np.isfinite(gated_values + refreshed_values).all()
                or np.max(np.abs(np.asarray(gated_values)
                                 - np.asarray(refreshed_values))) > METRIC_TOLERANCE):
            raise ValueError("Gated source run no longer matches its frozen evidence")
        if row["artifacts"]["last.pt"] != SOURCE_CHECKPOINT_SHA256[identity]:
            raise ValueError("Gated source checkpoint differs from the known verified checkpoint")
        checkpoints.add(row["artifacts"]["last.pt"])
    if len(checkpoints) != 6:
        raise ValueError("The six source runs do not have six distinct checkpoints")


def prepare(args):
    workspace = args.workspace.resolve()
    if args.out.exists() or (args.out.parent / "runs").exists():
        raise FileExistsError("ACRE gate and run outputs are immutable")
    data = validate_dataset(workspace)
    protocol = workspace / PROTOCOL_RELATIVE
    sources = [
        source_record(workspace, model, seed, True)
        for model, seed in RUN_ORDER
    ]
    if len({row["artifacts"]["last.pt"] for row in sources}) != 6:
        raise ValueError("The six source checkpoints are not distinct")
    gate = {
        "status": "ready_before_acre_source_only_inference",
        "prepared_utc": now(),
        "workspace": str(workspace),
        "protocol": str(protocol.resolve()),
        "protocol_sha256": digest(protocol),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "run_order": [{"model": model, "seed": seed} for model, seed in RUN_ORDER],
        "source_runs": sources,
        "data": dataset_gate_record(data),
        "inference": INFERENCE,
        "reporting": {
            "global": "pixel-pooled three-class IoU and unweighted mIoU",
            "primary_grouped": "unweighted mean of ten acquisition-batch mIoUs",
            "secondary_groups": ["ten acquisition batches", "Bean and Maize"],
            "missing_class_iou": 0.0,
        },
        "primary_rule": PRIMARY_RULE,
        "implementation_sha256": implementation_hashes(),
        "target_tuning": False,
        "target_inference_performed": False,
        "all_six_runs_required_regardless_of_interim_values": True,
        "claim_boundary":
            "external-cohort confirmation of a prior-art diagnostic; not a novel method",
        "jetson_evaluated": False,
    }
    validate_gate_schema(gate)
    write_new(args.out, gate)
    print(json.dumps({
        "status": gate["status"],
        "source_runs": len(sources),
        "target_images": len(data["records"]),
        "target_batches": len(BATCHES),
        "target_inference_performed": False,
    }, indent=2), flush=True)


def load_gate(path):
    gate = read_json(path)
    validate_gate_schema(gate)
    workspace = Path(gate["workspace"]).resolve()
    expected_protocol = (workspace / PROTOCOL_RELATIVE).resolve()
    if (Path(gate["protocol"]).resolve() != expected_protocol
            or digest(expected_protocol) != gate["protocol_sha256"]
            or implementation_hashes() != gate["implementation_sha256"]):
        raise ValueError("Frozen ACRE protocol or implementation changed")
    data = validate_dataset(workspace)
    if dataset_gate_record(data) != gate.get("data"):
        raise ValueError("Gated ACRE cohort differs from current verified data")
    validate_gated_sources(gate, workspace)
    return gate, data


def source_row(gate, model, seed):
    for row in gate["source_runs"]:
        if row["model"] == model and row["seed"] == seed:
            return row
    raise ValueError("Requested source run is absent from the gate")


def run_name(model, seed):
    if (model, seed) not in RUN_ORDER:
        raise ValueError("Model/seed identity is outside the frozen run order")
    return f"{model}_seed{seed}"


def expected_run_path(gate_path, model, seed):
    return Path(gate_path).resolve().parent / "runs" / run_name(model, seed)


def expected_verification_path(gate_path, model, seed):
    return Path(gate_path).resolve().parent / "runs" / (run_name(model, seed) + "_verified")


def prior_verification_is_valid(gate_path, gate, model, seed):
    run = expected_run_path(gate_path, model, seed)
    verified = expected_verification_path(gate_path, model, seed)
    result_path, receipt_path = run / "result.json", verified / "verification.json"
    if not result_path.is_file() or not receipt_path.is_file():
        return False
    try:
        result, receipt = read_json(result_path), read_json(receipt_path)
        validate_result(result, gate, gate_path)
        check_hashes(run, result["artifact_sha256"])
        check_hashes(run / "source_archive", result["implementation_sha256"])
        check_hashes(verified / "source_archive", gate["implementation_sha256"])
        records = read_json(run / "per_image.json")
        identities = [row.get("id") for row in records]
        if len(identities) != 997 or len(set(identities)) != 997:
            return False
        check_prediction_set(run / "predictions/semantics", identities)
        prediction_hashes = []
        for row in records:
            path = prediction_path(run / "predictions/semantics", row["id"])
            if digest(path) != row.get("prediction_sha256"):
                return False
            prediction_hashes.append({
                "id": row["id"],
                "prediction_sha256": row["prediction_sha256"],
            })
        source = source_row(gate, model, seed)
        return bool(
            receipt.get("status") == "passed"
            and receipt.get("model") == model
            and receipt.get("seed") == seed
            and receipt.get("result_sha256") == digest(result_path)
            and receipt.get("checkpoint_sha256") == source["artifacts"]["last.pt"]
            and receipt.get("gate_sha256") == digest(gate_path)
            and receipt.get("integer_confusion_exact_match") is True
            and receipt.get("metric_max_absolute_difference", float("inf"))
            <= METRIC_TOLERANCE
            and receipt.get("batch_metric_max_absolute_difference", float("inf"))
            <= METRIC_TOLERANCE
            and receipt.get("crop_metric_max_absolute_difference", float("inf"))
            <= METRIC_TOLERANCE
            and receipt.get("batch_macro_absolute_difference", float("inf"))
            <= METRIC_TOLERANCE
            and receipt.get("implementation_sha256") == gate["implementation_sha256"]
            and receipt.get("prediction_hashes") == prediction_hashes
            and receipt.get("images") == 997
            and receipt.get("batches") == 10
            and receipt.get("metric_absolute_tolerance") == METRIC_TOLERANCE
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def enforce_run_order(gate_path, gate, model, seed):
    identity = (model, seed)
    if identity not in RUN_ORDER:
        raise ValueError("Requested run is not in the frozen order")
    index = RUN_ORDER.index(identity)
    for prior_model, prior_seed in RUN_ORDER[:index]:
        if not prior_verification_is_valid(
                gate_path, gate, prior_model, prior_seed):
            raise ValueError(
                f"Prior run must be independently verified first: "
                f"{run_name(prior_model, prior_seed)}")
    if any(prior_verification_is_valid(gate_path, gate, *later)
           for later in RUN_ORDER[index + 1:]):
        raise ValueError("A later run already exists, violating the frozen order")


def archived_runner(run, config):
    root = (Path(run) / "source_archive").resolve()
    check_hashes(root, config["source_sha256"])
    prefixes = ("model", "dataset", "boundary", "utils", "run_public_baseline")
    if any(name == prefix or name.startswith(prefix + ".")
           for name in sys.modules for prefix in prefixes):
        raise RuntimeError("Model imports already loaded; use a fresh inference process")
    sys.path[:0] = [str(root), str(root / "scripts")]
    source = root / "scripts/run_public_baseline.py"
    spec = importlib.util.spec_from_file_location("acre_archived_runner", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, imported in list(sys.modules.items()):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            filename = getattr(imported, "__file__", None)
            if filename and not Path(filename).resolve().is_relative_to(root):
                raise RuntimeError(f"Model import escaped source archive: {name}")
    return module


def acre_input_tensor(image):
    if image.mode != "RGB" or image.size != (WIDTH, HEIGHT):
        raise ValueError("Expected native 2046 x 1080 ACRE RGB")
    resized = TF.resize(image, list(INPUT_HW), antialias=True)
    tensor = TF.to_tensor(resized)
    return TF.normalize(
        tensor, INFERENCE["normalization_mean"], INFERENCE["normalization_std"])


def native_prediction(output):
    if (output.ndim != 4 or tuple(output.shape[:2]) != (1, 3)
            or not torch.isfinite(output).all()):
        raise ValueError("Expected finite batch-one three-class logits")
    return F.interpolate(
        output.float(), (HEIGHT, WIDTH), mode="bilinear", align_corners=False,
    ).argmax(1)[0].cpu().numpy().astype(np.uint8)


def infer(args):
    if args.out.resolve() != expected_run_path(args.gate, args.model, args.seed):
        raise ValueError("Run output path must match the frozen study layout")
    if args.out.exists():
        raise FileExistsError("Run outputs are immutable, including interrupted runs")
    gate, data = load_gate(args.gate)
    enforce_run_order(args.gate, gate, args.model, args.seed)
    row = source_row(gate, args.model, args.seed)
    run = Path(row["run"])
    config = read_json(run / "config.json")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen ACRE protocol requires CUDA FP16")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    runner = archived_runner(run, config)
    model = runner.build_model(args.model, pretrained=False)
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if (json.loads(json.dumps(saved.get("config"))) != config
            or saved.get("epoch") != config["epochs"]):
        raise ValueError("Checkpoint does not contain the gated final source state")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    del saved
    model = model.cuda().eval()
    args.out.mkdir(parents=True)
    archive_implementation(args.out, gate["implementation_sha256"])
    environment = {
        "started_utc": now(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "pillow": PILLOW_VERSION,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "platform": platform.platform(),
        "command": sys.argv,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "cudnn_tf32": False,
        "matmul_tf32": False,
    }
    write_new(args.out / "environment.json", environment)
    predictions = args.out / "predictions/semantics"
    global_matrix = np.zeros((3, 3), dtype=np.int64)
    batches, crops, records = {}, {}, []
    with zipfile.ZipFile(data["archive"]) as zipped, torch.inference_mode():
        members = {row.filename: row for row in zipped.infolist() if not row.is_dir()}
        for index, item in enumerate(data["records"], 1):
            member = source_image_member(item)
            if member not in members:
                raise ValueError(f"Missing source JPEG in archive: {member}")
            raw = zipped.read(members[member])
            if byte_digest(raw) != item["source_image_sha256"]:
                raise ValueError("Source JPEG bytes changed")
            with Image.open(BytesIO(raw)) as image:
                image.load()
                rgb = image.convert("RGB") if image.mode == "RGB" else None
            if rgb is None:
                raise ValueError("ACRE source JPEG is not RGB")
            target = load_target(data["semantic_root"], item)
            tensor = acre_input_tensor(rgb).unsqueeze(0).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                output = runner.logits(model, tensor)
            prediction = native_prediction(output)
            current = confusion(prediction, target)
            ignored = int(np.count_nonzero(target == 255))
            global_matrix += current
            add_group(batches, item["batch"], current, ignored)
            add_group(crops, item["crop"], current, ignored)
            destination = prediction_path(predictions, item["id"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(prediction).save(destination)
            records.append({
                "id": item["id"],
                "batch": item["batch"],
                "crop": item["crop"],
                "prediction_sha256": digest(destination),
                "target_png_sha256": item["mask_png_sha256"],
                "source_image_sha256": item["source_image_sha256"],
                "ignored_pixels": ignored,
                "confusion_matrix": current.tolist(),
            })
            if index % 100 == 0 or index == len(data["records"]):
                print(f"{args.model} seed{args.seed}: {index}/{len(data['records'])}",
                      flush=True)
    if global_matrix.sum(1).tolist() != data["support"]:
        raise ValueError("Not all nonignored ACRE pixels were scored")
    per_batch = group_records(batches, BATCHES)
    per_crop = group_records(crops, CROPS)
    write_new(args.out / "per_image.json", records)
    write_new(args.out / "per_batch.json", per_batch)
    write_new(args.out / "per_crop.json", per_crop)
    result = {
        "status": "completed",
        "evidence_kind": "measured_acre_source_only_external_cohort",
        "model": args.model,
        "seed": args.seed,
        "images": len(records),
        "batches": len(per_batch),
        "gate": str(args.gate.resolve()),
        "gate_sha256": digest(args.gate),
        "checkpoint_sha256": row["artifacts"]["last.pt"],
        "config_sha256": row["artifacts"]["config.json"],
        "inference": INFERENCE,
        "metrics": metrics(global_matrix),
        "batch_macro_mIoU_percent": batch_macro(per_batch),
        "source_metrics": row["source_metrics"],
        "finished_utc": now(),
        "artifact_sha256": {
            name: digest(args.out / name)
            for name in ("per_image.json", "per_batch.json", "per_crop.json", "environment.json")
        },
        "implementation_sha256": gate["implementation_sha256"],
        "trained_on_acre": False,
        "target_tuned": False,
        "jetson_evaluated": False,
    }
    write_new(args.out / "result.json", result)
    print(json.dumps({
        "global_mIoU_percent": result["metrics"]["mIoU_percent"],
        "batch_macro_mIoU_percent": result["batch_macro_mIoU_percent"],
    }, indent=2), flush=True)


def validate_result(result, gate, gate_path):
    identity = (result.get("model"), result.get("seed"))
    if identity not in RUN_ORDER:
        raise ValueError("Run result has an unknown model/seed identity")
    row = source_row(gate, *identity)
    if (result.get("status") != "completed"
            or result.get("evidence_kind") != "measured_acre_source_only_external_cohort"
            or result.get("images") != 997 or result.get("batches") != 10
            or result.get("gate_sha256") != digest(gate_path)
            or result.get("checkpoint_sha256") != row["artifacts"]["last.pt"]
            or result.get("config_sha256") != row["artifacts"]["config.json"]
            or result.get("gate") != str(Path(gate_path).resolve())
            or result.get("inference") != INFERENCE
            or result.get("source_metrics") != row["source_metrics"]
            or result.get("implementation_sha256") != gate["implementation_sha256"]
            or set(result.get("artifact_sha256", {})) != {
                "per_image.json", "per_batch.json", "per_crop.json", "environment.json"}
            or result.get("trained_on_acre") is not False
            or result.get("target_tuned") is not False
            or result.get("jetson_evaluated") is not False):
        raise ValueError("Run result differs from the frozen ACRE gate")
    return identity


def verify(args):
    gate, data = load_gate(args.gate)
    result = read_json(args.run / "result.json")
    model, seed = validate_result(result, gate, args.gate)
    expected_run = expected_run_path(args.gate, model, seed)
    expected_out = expected_verification_path(args.gate, model, seed)
    if args.run.resolve() != expected_run or args.out.resolve() != expected_out:
        raise ValueError("Verification paths must match the frozen study layout")
    if args.out.exists():
        raise FileExistsError("Independent verification outputs are immutable")
    enforce_run_order(args.gate, gate, model, seed)
    check_hashes(args.run, result["artifact_sha256"])
    check_hashes(args.run / "source_archive", result["implementation_sha256"])
    records = read_json(args.run / "per_image.json")
    identities = [row.get("id") for row in records]
    expected_identities = [row["id"] for row in data["records"]]
    if identities != expected_identities or len(set(identities)) != 997:
        raise ValueError("Per-image result inventory or order changed")
    prediction_root = args.run / "predictions/semantics"
    check_prediction_set(prediction_root, identities)
    global_matrix = np.zeros((3, 3), dtype=np.int64)
    batches, crops, checked = {}, {}, []
    for item, record in zip(data["records"], records, strict=True):
        path = prediction_path(prediction_root, item["id"])
        if (digest(path) != record.get("prediction_sha256")
                or record.get("target_png_sha256") != item["mask_png_sha256"]
                or record.get("source_image_sha256") != item["source_image_sha256"]
                or record.get("batch") != item["batch"]
                or record.get("crop") != item["crop"]):
            raise ValueError("Saved prediction or source identity changed")
        with Image.open(path) as image:
            image.load()
            if image.mode != "L" or image.size != (WIDTH, HEIGHT):
                raise ValueError("Prediction PNG encoding or geometry changed")
            prediction = np.asarray(image).copy()
        target = load_target(data["semantic_root"], item)
        current = independent_confusion(prediction, target)
        ignored = int(np.count_nonzero(target == 255))
        if (current.tolist() != record.get("confusion_matrix")
                or ignored != record.get("ignored_pixels")):
            raise ValueError("Independent per-image confusion disagrees")
        global_matrix += current
        add_group(batches, item["batch"], current, ignored)
        add_group(crops, item["crop"], current, ignored)
        checked.append({"id": item["id"], "prediction_sha256": record["prediction_sha256"]})
    if global_matrix.sum(1).tolist() != data["support"]:
        raise ValueError("Independent scorer did not cover the gated ACRE support")
    observed = independent_metrics(global_matrix)
    observed_batches = independent_group_records(batches, BATCHES)
    observed_crops = independent_group_records(crops, CROPS)
    global_difference = metric_difference(observed, result["metrics"])
    batch_difference = group_metric_difference(
        observed_batches, read_json(args.run / "per_batch.json"))
    crop_difference = group_metric_difference(
        observed_crops, read_json(args.run / "per_crop.json"))
    observed_macro = batch_macro(observed_batches)
    macro_difference = abs(observed_macro - result["batch_macro_mIoU_percent"])
    if max(global_difference, batch_difference, crop_difference, macro_difference) > METRIC_TOLERANCE:
        raise ValueError("Independent ACRE replay exceeds the fixed roundoff tolerance")
    args.out.mkdir(parents=True)
    archive_implementation(args.out, gate["implementation_sha256"])
    receipt = {
        "status": "passed",
        "evidence_kind": "verified_acre_source_only_external_cohort",
        "model": model,
        "seed": seed,
        "checked_utc": now(),
        "images": len(checked),
        "batches": len(observed_batches),
        "metrics": observed,
        "batch_macro_mIoU_percent": observed_macro,
        "integer_confusion_exact_match": True,
        "gate_sha256": digest(args.gate),
        "result_sha256": digest(args.run / "result.json"),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "prediction_hashes": checked,
        "implementation_sha256": gate["implementation_sha256"],
        "independent_scorer": "NumPy indexed accumulation from saved native PNGs",
        "metric_max_absolute_difference": global_difference,
        "batch_metric_max_absolute_difference": batch_difference,
        "crop_metric_max_absolute_difference": crop_difference,
        "batch_macro_absolute_difference": macro_difference,
        "metric_absolute_tolerance": METRIC_TOLERANCE,
    }
    write_new(args.out / "verification.json", receipt)
    print(json.dumps({
        "status": "passed",
        "model": model,
        "seed": seed,
        "global_mIoU_percent": observed["mIoU_percent"],
        "batch_macro_mIoU_percent": observed_macro,
        "images": len(checked),
    }, indent=2), flush=True)


def checked_run(gate_path, gate, model, seed):
    run = expected_run_path(gate_path, model, seed)
    verified = expected_verification_path(gate_path, model, seed)
    result_path, receipt_path = run / "result.json", verified / "verification.json"
    if not result_path.is_file() or not receipt_path.is_file():
        raise ValueError(f"Missing run or verification: {run_name(model, seed)}")
    result, receipt = read_json(result_path), read_json(receipt_path)
    validate_result(result, gate, gate_path)
    if not prior_verification_is_valid(gate_path, gate, model, seed):
        raise ValueError(f"Invalid verification: {run_name(model, seed)}")
    if (receipt.get("implementation_sha256") != gate["implementation_sha256"]
            or receipt.get("images") != 997 or receipt.get("batches") != 10
            or receipt.get("metric_absolute_tolerance") != METRIC_TOLERANCE
            or receipt.get("crop_metric_max_absolute_difference", float("inf")) >
            METRIC_TOLERANCE
            or receipt.get("batch_macro_absolute_difference", float("inf")) >
            METRIC_TOLERANCE
            or metric_difference(receipt["metrics"], result["metrics"]) > METRIC_TOLERANCE
            or abs(receipt["batch_macro_mIoU_percent"] -
                   result["batch_macro_mIoU_percent"]) > METRIC_TOLERANCE):
        raise ValueError(f"Verification receipt disagrees: {run_name(model, seed)}")
    check_hashes(verified / "source_archive", gate["implementation_sha256"])
    return result, receipt


def write_summary_tables(out, records, aggregates, decision, batch_rows):
    with (out / "per_seed.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = (
            "seed", "uniform_global_mIoU_percent", "teacher_correct_global_mIoU_percent",
            "global_delta", "uniform_batch_macro_mIoU_percent",
            "teacher_correct_batch_macro_mIoU_percent", "batch_macro_delta",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    with (out / "per_batch.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ("seed", "batch", "uniform_mIoU_percent",
                  "teacher_correct_mIoU_percent", "delta")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(batch_rows)
    lines = [
        "% Generated from independently replayed ACRE predictions. Do not edit values.",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Method & Global mIoU & Batch-macro mIoU \\",
        r"\midrule",
    ]
    for model in MODELS:
        global_stats = aggregates[model]["global_mIoU_percent"]
        macro_stats = aggregates[model]["batch_macro_mIoU_percent"]
        lines.append(
            f"{MODEL_LABELS[model]} & {global_stats['mean']:.2f} $\\pm$ "
            f"{global_stats['sample_sd']:.2f} & {macro_stats['mean']:.2f} $\\pm$ "
            f"{macro_stats['sample_sd']:.2f}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    with (out / "acre_source_only_table.tex").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    verdict = "passed" if decision["passed"] else "failed"
    decision_lines = [
        "% Generated from the frozen four-condition ACRE rule.",
        f"The prospectively frozen ACRE confirmation rule {verdict}. ",
        f"The mean paired global-mIoU delta was {decision['mean_global_delta']:+.2f} points ",
        f"and the mean paired batch-macro delta was "
        f"{decision['mean_batch_macro_delta']:+.2f} points. ",
        "These three-seed values are descriptive and do not establish population-level superiority.",
    ]
    with (out / "acre_source_only_decision.tex").open("x", encoding="utf-8") as stream:
        stream.write("".join(decision_lines) + "\n")


def summarize(args):
    if args.out.exists():
        raise FileExistsError("Summary outputs are immutable")
    gate, _ = load_gate(args.gate)
    results = {}
    for model, seed in RUN_ORDER:
        results[(model, seed)] = checked_run(args.gate, gate, model, seed)[0]
    records, batch_rows = [], []
    global_deltas, macro_deltas = {}, {}
    for seed in SEEDS:
        uniform = results[("student_kd_uniform", seed)]
        corrected = results[("student_kd_teacher_correct", seed)]
        global_delta = corrected["metrics"]["mIoU_percent"] - uniform["metrics"]["mIoU_percent"]
        macro_delta = (corrected["batch_macro_mIoU_percent"]
                       - uniform["batch_macro_mIoU_percent"])
        global_deltas[seed], macro_deltas[seed] = global_delta, macro_delta
        records.append({
            "seed": seed,
            "uniform_global_mIoU_percent": uniform["metrics"]["mIoU_percent"],
            "teacher_correct_global_mIoU_percent": corrected["metrics"]["mIoU_percent"],
            "global_delta": global_delta,
            "uniform_batch_macro_mIoU_percent": uniform["batch_macro_mIoU_percent"],
            "teacher_correct_batch_macro_mIoU_percent":
                corrected["batch_macro_mIoU_percent"],
            "batch_macro_delta": macro_delta,
        })
        uniform_batches = read_json(
            expected_run_path(args.gate, "student_kd_uniform", seed) / "per_batch.json")
        corrected_batches = read_json(
            expected_run_path(args.gate, "student_kd_teacher_correct", seed)
            / "per_batch.json")
        for batch in BATCHES:
            left = uniform_batches[batch]["mIoU_percent"]
            right = corrected_batches[batch]["mIoU_percent"]
            batch_rows.append({
                "seed": seed,
                "batch": batch,
                "uniform_mIoU_percent": left,
                "teacher_correct_mIoU_percent": right,
                "delta": right - left,
            })
    decision = confirmation_decision(global_deltas, macro_deltas, gate["primary_rule"])
    aggregates = {}
    for model in MODELS:
        aggregates[model] = {
            "global_mIoU_percent": mean_sd([
                results[(model, seed)]["metrics"]["mIoU_percent"] for seed in SEEDS]),
            "batch_macro_mIoU_percent": mean_sd([
                results[(model, seed)]["batch_macro_mIoU_percent"] for seed in SEEDS]),
            "per_class_IoU_percent": [
                mean_sd([results[(model, seed)]["metrics"]["per_class_IoU_percent"][index]
                         for seed in SEEDS])
                for index in range(3)
            ],
        }
    batch_delta_statistics = {
        batch: mean_sd([row["delta"] for row in batch_rows if row["batch"] == batch])
        for batch in BATCHES
    }
    args.out.mkdir(parents=True)
    write_summary_tables(args.out, records, aggregates, decision, batch_rows)
    summary = {
        "status": "passed_primary_rule" if decision["passed"] else "failed_primary_rule",
        "evidence_kind": "verified_acre_source_only_external_cohort_confirmation",
        "created_utc": now(),
        "gate": str(args.gate.resolve()),
        "gate_sha256": digest(args.gate),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "images_per_run": 997,
        "batches": list(BATCHES),
        "records": records,
        "aggregates": aggregates,
        "batch_delta_statistics": batch_delta_statistics,
        "primary_rule": gate["primary_rule"],
        "decision": decision,
        "interpretation": (
            "Three-seed descriptive external-cohort confirmation of a fixed prior-art "
            "diagnostic comparison; not a novel-method or population-level claim."
        ),
        "limitations": [
            "Teacher-correct KD was motivated and evaluated on earlier external datasets.",
            "Only three source-training seeds are available; no inferential claim is made.",
            "ACRE adjacent frames are correlated; batch macro averaging mitigates but does not remove this.",
            "No ACRE training, target tuning, Jetson, TensorRT, robot, or field-deployment evidence.",
        ],
        "artifact_sha256": {
            name: digest(args.out / name)
            for name in ("per_seed.csv", "per_batch.csv", "acre_source_only_table.tex",
                         "acre_source_only_decision.tex")
        },
    }
    write_new(args.out / "summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "decision": decision,
        "aggregates": aggregates,
    }, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--workspace", type=Path, required=True)
    prepare_parser.add_argument("--out", type=Path, required=True)
    infer_parser = sub.add_parser("infer")
    infer_parser.add_argument("--gate", type=Path, required=True)
    infer_parser.add_argument("--model", choices=MODELS, required=True)
    infer_parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    infer_parser.add_argument("--out", type=Path, required=True)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("--gate", type=Path, required=True)
    verify_parser.add_argument("--run", type=Path, required=True)
    verify_parser.add_argument("--out", type=Path, required=True)
    summary_parser = sub.add_parser("summarize")
    summary_parser.add_argument("--gate", type=Path, required=True)
    summary_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.gate = args.gate.resolve() if hasattr(args, "gate") else None
    if hasattr(args, "out"):
        args.out = args.out.resolve()
    if hasattr(args, "run"):
        args.run = args.run.resolve()
    {"prepare": prepare, "infer": infer, "verify": verify, "summarize": summarize}[
        args.command](args)


if __name__ == "__main__":
    main()
