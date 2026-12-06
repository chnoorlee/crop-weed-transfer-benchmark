"""Read the audited WeedsGalore release under the frozen RGB protocol."""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from audit_weedsgalore import (ARCHIVE_BYTES, ARCHIVE_SHA256, BAND_RANGES, DATES,
    OFFICIAL_REPOSITORY_COMMIT, SEMANTIC_COUNTS, SPLIT_DATE_COUNTS, SPLIT_SIZES,
    decoded_identity, map_semantics)
from cropandweed_transfer_common import check_hashes, digest, read_json


AUDIT_RECEIPT_SHA = "12a8967c07896b2cf5c6b64f60c8d8b025ca10bb46079886a481b2bae6288891"
AUDIT_MANIFEST_SHA = "785fdf57fe9184a14478696d5d2eb5703fd9917ab556ff15cbb51b41decec83a"
PROTOCOL_SHA = "0de33bd13d1969f919e60a63adc7b2a142fd1d03c644e71c6b54429c91fdf280"
STUDY_SHA = "d5f0c0be87ab0257e6d9487b2a89a976cc7d8d151c7f6bf381b285b259a0cfa3"
STUDENTS = ("student_supervised", "student_kd_uniform", "student_kd_crop_weed",
            "student_kd_all_boundaries", "student_kd_cwd")
TEST_COUNTS = {"0": 8_676_179, "1": 186_585, "2": 497_236}
TEST_DATE_COUNTS = SPLIT_DATE_COUNTS["test"]
INFERENCE = {
    "channels": ["R", "G", "B"], "source_dtype": "uint16",
    "source_scaling": "exact float32 division by 65535", "long_side": 512,
    "input_hw": [512, 512], "native_hw": [600, 600], "batch_size": 1,
    "precision": "AMP FP16", "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "resize": "torchvision float-tensor bilinear, antialias=True",
    "output_resize": "FP32 bilinear logits, align_corners=False, then argmax",
    "label_mapping": {"0": 0, "1": 1, "2-5": 2}, "ignore_index": None,
    "test_time_augmentation": False, "crop_padding": False, "target_tuning": False,
}


def identity_key(record):
    return tuple(record["shape"]), record["dtype"], record["decoded_sha256"]


def validate_manifest(manifest):
    if (manifest.get("dataset") != "WeedsGalore"
            or manifest.get("archive_sha256") != ARCHIVE_SHA256
            or manifest.get("repository_commit") != OFFICIAL_REPOSITORY_COMMIT
            or {key: len(value) for key, value in manifest["split_order"].items()} != SPLIT_SIZES
            or len(manifest["samples"]) != 156 or len(manifest["release_files"]) != 1097):
        raise ValueError("Incomplete WeedsGalore audit manifest")
    expected = [(split, identity) for split in ("train", "val", "test")
                for identity in manifest["split_order"][split]]
    actual = [(row["split"], row["id"]) for row in manifest["samples"]]
    if actual != expected or len({identity for _, identity in actual}) != 156:
        raise ValueError("Missing, reordered or duplicated audited samples")
    keys = [identity_key(row["rgb_identity"]) for row in manifest["samples"]]
    if len(set(keys)) != 156:
        raise ValueError("Unexpected exact decoded-RGB duplicate")
    return manifest["samples"]


def load_audit(directory):
    directory = Path(directory).resolve()
    if (digest(directory / "receipt.json") != AUDIT_RECEIPT_SHA
            or digest(directory / "manifest.json") != AUDIT_MANIFEST_SHA):
        raise ValueError("Recorded WeedsGalore audit artifacts changed")
    receipt, manifest = read_json(directory / "receipt.json"), read_json(directory / "manifest.json")
    validate_manifest(manifest)
    source = directory / "source_archive"
    check_hashes(source, receipt["source_sha256"])
    if (receipt["status"] != "passed_data_audit" or receipt["archive_bytes"] != ARCHIVE_BYTES
            or receipt["archive_sha256"] != ARCHIVE_SHA256 or receipt["samples"] != 156
            or receipt["split_sizes"] != SPLIT_SIZES
            or receipt["split_date_counts"] != SPLIT_DATE_COUNTS
            or receipt["semantic_counts"] != SEMANTIC_COUNTS
            or receipt["band_ranges_uint16"] != BAND_RANGES
            or receipt["official_repository_commit"] != OFFICIAL_REPOSITORY_COMMIT
            or receipt["manifest_sha256"] != AUDIT_MANIFEST_SHA
            or receipt["protocol_sha256"] != PROTOCOL_SHA
            or receipt["predictions_generated"] or receipt["accuracy_measured"]):
        raise ValueError("WeedsGalore audit receipt is incomplete or inconsistent")
    archive, root = Path(receipt["archive"]), Path(receipt["extracted_root"])
    if archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA256 or not root.is_dir():
        raise ValueError("Original package or extracted root changed")
    return root, manifest


def checked_file(root, record):
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root.resolve()) or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Changed audited sample file: {record['path']}")
    return path


def decoded_png(path, shape, dtype):
    with Image.open(path) as image:
        image.load()
        array = np.asarray(image)
    if array.shape != shape or array.dtype != np.dtype(dtype):
        raise ValueError(f"Unexpected decoded PNG geometry or dtype: {path}")
    return array


def read_sample(root, row, full=False):
    files = row["files"]
    required = ("R", "G", "B", "semantics")
    checked = {name: checked_file(root, files[name]) for name in required}
    if full:
        for name in ("RE", "NIR", "instances"):
            checked[name] = checked_file(root, files[name])
    bands = [decoded_png(checked[name], (600, 600), np.uint16) for name in ("R", "G", "B")]
    rgb = np.stack(bands, axis=-1)
    labels = decoded_png(checked["semantics"], (600, 600), np.uint8)
    target = map_semantics(labels)
    counts = {str(value): int((labels == value).sum()) for value in range(6)}
    mapped = {str(value): int((target == value).sum()) for value in range(3)}
    if (decoded_identity(rgb) != row["rgb_identity"]
            or decoded_identity(target) != row["target_identity"]
            or counts != row["semantic_counts"] or mapped != row["mapped_counts"]):
        raise ValueError(f"Decoded sample identity or class support changed: {row['id']}")
    if full:
        for name in ("RE", "NIR"):
            decoded_png(checked[name], (600, 600), np.uint16)
        instances = decoded_png(checked["instances"], (600, 600), np.uint8)
        if decoded_identity(instances) != row["instance_identity"]:
            raise ValueError(f"Decoded instance mask changed: {row['id']}")
    return rgb, target


def iter_samples(root, manifest, split=None, full=False):
    rows = validate_manifest(manifest)
    for row in rows:
        if split is None or row["split"] == split:
            rgb, target = read_sample(root, row, full=full)
            yield row, rgb, target


def verify_test_rows(rows):
    if (len(rows) != 26 or len({row["id"] for row in rows}) != 26
            or dict(Counter(row["date"] for row in rows)) != TEST_DATE_COUNTS):
        raise ValueError("Incomplete or duplicated official test cohort")
    for label, expected in TEST_COUNTS.items():
        if sum(row["mapped_counts"][label] for row in rows) != expected:
            raise ValueError("Mapped test support changed")
    if any(sum(row["mapped_counts"].values()) != 600 * 600 for row in rows):
        raise ValueError("Test image has incomplete native label support")
    return rows
