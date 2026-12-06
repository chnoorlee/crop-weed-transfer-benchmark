"""Read the audited WeedMap archive under the recorded RGB transfer protocol."""

from collections import Counter
from contextlib import ExitStack
import hashlib
from pathlib import Path
import zipfile

import numpy as np

from audit_weedmap_tiles import (COLLECTIONS, collection_archive, digest, load_png,
                               normalize_empty_annotations)
from cropandweed_transfer_common import read_json


ARCHIVE_SHA = "dacb80545c98a39fa6dfac0662882d8b508add7db6bbb7e3ad5e46c5235ef928"
AUDIT_SHA = "c7d13352a90e8cd951c8024d85d5e9b8030db5c4655b6f5f7a6a315fe950295f"
MANIFEST_SHA = "7399ff3fde99dc367da171a4bea2c5fb3f34e620f853fb9fd6b0a749db4fa1e1"
ANNOTATION_SHA = "6c0f01fa5bab617f0a4bafe9f698c7e286e41c639f7350df8cdf517d06e6a624"
SOURCE_MANIFEST_SHA = "217983c5a63959995b7095cb8f0260601ff9e6b32baf94c79a69b2c4a00874f0"
STUDY_SHA = "d5f0c0be87ab0257e6d9487b2a89a976cc7d8d151c7f6bf381b285b259a0cfa3"
CROP_RECEIPT_SHA = "c8bd5639e73acdf74dd0d019b78482de1ab8ed8eccf565f0a8b86a4df9488aed"
SELECTED_COUNTS = {"000": 117, "001": 97, "002": 159, "003": 102, "004": 82}
VALID_COUNTS = {"0": 67965648, "1": 3272067, "2": 2535777}
STUDENTS = ("student_supervised", "student_kd_uniform", "student_kd_crop_weed",
            "student_kd_all_boundaries", "student_kd_cwd")
INFERENCE = {
    "long_side": 512, "input_hw": [384, 512], "native_hw": [360, 480],
    "batch_size": 1, "precision": "AMP FP16",
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "resize": "torchvision PIL bilinear, antialias=True",
    "output_resize": "FP32 bilinear logits, align_corners=False, then argmax",
    "ignore_index": 255, "test_time_augmentation": False,
    "crop_padding": False, "target_tuning": False,
}


def decoded_identity(array):
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "decoded_sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def identity_key(record):
    return tuple(record["shape"]), record["dtype"], record["decoded_sha256"]


def map_target(rgb, labels, mask, color):
    """Use observed release encoding, never infer validity from semantic labels."""
    labels, color = normalize_empty_annotations(labels, color)
    if (rgb.shape != (360, 480, 3) or rgb.dtype != np.uint8
            or labels.shape != (360, 480) or labels.dtype.kind not in "ui"
            or mask.shape != labels.shape or mask.dtype != np.uint8
            or color.shape != rgb.shape or color.dtype != np.uint8):
        raise ValueError("Unexpected native annotation geometry or dtype")
    if not np.isin(labels, (0, 2, 10000)).all():
        raise ValueError("Unexpected indexed label ID for this audited release")
    if not np.isin(mask, (0, 255)).all():
        raise ValueError("Unexpected binary mask encoding for this release")
    valid = mask == 0
    if not np.array_equal(valid, np.any(rgb != 0, axis=-1)):
        raise ValueError("RGB support and recorded mask polarity disagree")
    for raw, expected in ((0, (0, 0, 0)), (10000, (0, 255, 0)), (2, (255, 0, 0))):
        if not np.all(color[labels == raw] == expected):
            raise ValueError("Indexed label and color annotation disagree")
    target = np.full(labels.shape, 255, dtype=np.uint8)
    for raw, mapped in ((0, 0), (10000, 1), (2, 2)):
        target[valid & (labels == raw)] = mapped
    return target


def validate_manifest(manifest):
    rows = manifest["frames"]
    expected = [f"{collection}/{index:04d}" for collection, count in COLLECTIONS.items()
                for index in range(count)]
    if [row["id"] for row in rows] != expected or set(manifest["containers"]) != set(COLLECTIONS):
        raise ValueError("Incomplete, reordered or duplicate collection/frame inventory")
    for row in rows:
        if row["id"] != row["collection"] + "/" + row["frame"]:
            raise ValueError("Frame identity does not match its collection")
        if set(row["files"]) != {"rgb", "labels", "mask", "color"}:
            raise ValueError("Incomplete paired frame files")
    return rows


def load_audit(audit_directory, annotation_path, *, archive_path=None):
    directory = Path(audit_directory)
    if (digest(directory / "receipt.json") != AUDIT_SHA
            or digest(directory / "manifest.json") != MANIFEST_SHA
            or digest(annotation_path) != ANNOTATION_SHA):
        raise ValueError("Audited data/annotation receipts changed")
    receipt = read_json(directory / "receipt.json")
    annotation = read_json(annotation_path)
    if (receipt["status"] != "passed_data_audit" or receipt["predictions_generated"]
            or receipt["accuracy_measured"] or receipt["archive"]["sha256"] != ARCHIVE_SHA
            or annotation["status"] != "passed_annotation_count_check"
            or annotation["input_audit_sha256"] != AUDIT_SHA
            or annotation["manifest_sha256"] != MANIFEST_SHA
            or annotation["archive_sha256"] != ARCHIVE_SHA
            or annotation["predictions_generated"] or annotation["accuracy_measured"]):
        raise ValueError("Data audit is incomplete or inconsistent")
    archive = Path(archive_path) if archive_path is not None else Path(receipt["archive"]["path"])
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Original WeedMap archive changed")
    manifest = read_json(directory / "manifest.json")
    validate_manifest(manifest)
    return archive, manifest


def iter_frames(archive, manifest):
    """Yield all frames with original RGB and mapped targets, verifying each PNG."""
    rows = validate_manifest(manifest)
    with zipfile.ZipFile(archive) as outer, ExitStack() as stack:
        current_collection = None
        for row in rows:
            if row["collection"] != current_collection:
                stack.close()
                current_collection = row["collection"]
                zipped, members, container = stack.enter_context(collection_archive(outer, current_collection))
                if container != manifest["containers"][current_collection]:
                    raise ValueError("Nested collection archive changed")
            decoded = {}
            for kind, expected in row["files"].items():
                array, actual = load_png(zipped, members, expected["member"])
                if actual != expected:
                    raise ValueError(f"Raw or decoded PNG changed: {row['id']} {kind}")
                decoded[kind] = array
            target = map_target(*(decoded[key] for key in ("rgb", "labels", "mask", "color")))
            if int((target != 255).sum()) != row["mask_zero"]:
                raise ValueError("Valid pixel support differs from audited inventory")
            yield row, decoded["rgb"], target


def verify_cohort_counts(rows):
    if len(rows) != 970 or len({row["id"] for row in rows}) != 970:
        raise ValueError("Missing or duplicated prepared frames")
    selected = [row for row in rows if row["included"]]
    if dict(Counter(row["collection"] for row in selected)) != SELECTED_COUNTS:
        raise ValueError("Selected collection support changed")
    for label, expected in VALID_COUNTS.items():
        if sum(row["pixel_counts"][label] for row in rows) != expected:
            raise ValueError("Mapped label support changed")
    identities = [identity_key(row["rgb_identity"]) for row in selected]
    if len(set(identities)) != 557:
        raise ValueError("Unexpected nonempty decoded-RGB duplicate")
    for row in rows:
        counts = row["pixel_counts"]
        valid = sum(counts[str(label)] for label in range(3))
        if (set(counts) != {"0", "1", "2", "255"}
                or any(type(value) is not int or value < 0 for value in counts.values())
                or sum(counts.values()) != 360 * 480
                or type(row["included"]) is not bool or row["included"] != (valid > 0)):
            raise ValueError("Invalid frame selection or mapped label support")
    return selected
