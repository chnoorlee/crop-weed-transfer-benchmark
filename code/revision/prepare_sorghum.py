"""Download and audit public UAV Sorghum v5 without running any model."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import urllib.request
import zipfile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "data/UAVSorghum_v5"
ARCHIVE_URL = ("https://data.mendeley.com/public-files/datasets/4hh45vkp38/files/"
               "97ff27dd-b9bb-4d47-a793-80d75f7258ad/file_downloaded")
ARCHIVE_BYTES = 203726909
ARCHIVE_SHA256 = "f53d93ab9bcef2aa17110ff75cad2a3955af2b36a5b787375c676a852bc3d2b9"
DATASET_URL = "https://data.mendeley.com/datasets/4hh45vkp38/5"
REPOSITORY_COMMIT = "514a08d1aca6bf3d04fe95844e987d8dba0343d7"
REPOSITORY_RAW = "https://raw.githubusercontent.com/grimmlab/UAVWeedSegmentation/" + REPOSITORY_COMMIT
SOURCES = {"official_dataset_page.html": DATASET_URL,
           "official_metadata.json": "https://data.mendeley.com/public-api/datasets/4hh45vkp38/snapshot/5",
           "official_files.json": ("https://data.mendeley.com/public-api/datasets/4hh45vkp38/files"
                                   "?folder_id=root&version=5&$start=0&$limit=1000"),
           "official_README.md": REPOSITORY_RAW + "/README.md",
           "official_patch_utils.py": REPOSITORY_RAW + "/utils/patch_utils.py"}
COLORS = ((199, 199, 199), (31, 119, 180), (255, 127, 14))
CLASSES = ("background", "crop", "weed")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def publish_json(path, payload):
    """Publish complete bytes exclusively; retain a partial file on interruption."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.link(temporary, path)
    temporary.unlink()


def next_attempt(folder, prefix):
    for index in range(1, 10000):
        name = f"{prefix}_{index:04d}"
        if not any(folder.glob(name + "*")):
            return folder / name
    raise RuntimeError("Too many retained attempts")


def reject_managed_links(destination):
    destination = Path(destination)
    paths = [destination, *destination.parents]
    paths += [destination / name for name in ("attempts", "sources", "raw", "data.zip",
                                              "manifest.json", "manifest.json.tmp")]
    paths += [destination / "sources" / name for name in SOURCES]
    if any(path.is_symlink() or path.is_junction() for path in paths):
        raise ValueError("Dataset managed paths must not contain links or junctions")


def fetch_file(url, target, maximum_bytes):
    headers = {"User-Agent": "UAV-Sorghum-provenance-audit/1.0"}
    if url.startswith("https://data.mendeley.com/public-api/"):
        headers["Accept"] = "application/vnd.mendeley-public-dataset.1+json"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response, Path(target).open("xb") as stream:
        if response.status != 200 or not response.url.startswith("https://"):
            raise ValueError("Unexpected download status or non-HTTPS redirect")
        count = 0
        while block := response.read(1024 * 1024):
            count += len(block)
            if count > maximum_bytes:
                raise ValueError("Download exceeds the registered size bound")
            stream.write(block)
    return {"requested_url": url, "resolved_url": response.url, "bytes": count,
            "sha256": digest(target), "fetched_utc": utc_now()}


def archive_inventory(archive):
    rows, paths = [], set()
    total = 0
    with zipfile.ZipFile(archive) as zipped:
        if len(zipped.infolist()) > 10000:
            raise ValueError("Archive entry limit exceeded")
        for member in zipped.infolist():
            name = member.orig_filename
            parts = name.rstrip("/").split("/")
            if (not name or name != member.filename or name.startswith("/") or "\\" in name or "\0" in name
                    or any(not part or part in {".", ".."} or ":" in part
                           or part.rstrip(" .") != part for part in parts)
                    or PurePosixPath(name).is_absolute()):
                raise ValueError(f"Unsafe archive path: {name!r}")
            if any(re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?", part,
                                re.IGNORECASE) for part in parts):
                raise ValueError("Reserved Windows path in archive")
            key = "/".join(parts).casefold()
            if key in paths:
                raise ValueError("Duplicate or case-colliding archive path")
            paths.add(key)
            mode = member.external_attr >> 16
            kind = stat.S_IFMT(mode)
            if kind not in {0, stat.S_IFREG, stat.S_IFDIR} or member.flag_bits & 1:
                raise ValueError("Archive contains a link, special or encrypted entry")
            total += member.file_size
            if member.file_size > 1024 ** 3 or total > 4 * 1024 ** 3:
                raise ValueError("Archive uncompressed-size limit exceeded")
            if member.file_size / max(1, member.compress_size) > 10000:
                raise ValueError("Archive compression-ratio limit exceeded")
            rows.append({"path": "/".join(parts), "directory": member.is_dir(),
                         "bytes": member.file_size, "compressed_bytes": member.compress_size,
                         "crc32": member.CRC})
    files = {row["path"].casefold() for row in rows if not row["directory"]}
    for row in rows:
        if any(parent.as_posix().casefold() in files
               for parent in PurePosixPath(row["path"]).parents if parent.as_posix() != "."):
            raise ValueError("An archive file is another member's parent")
    with zipfile.ZipFile(archive) as zipped:
        for row in rows:
            if not row["directory"]:
                with zipped.open(row["path"]) as stream:
                    row["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return rows


def extract_archive(archive, destination, inventory):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Extraction requires a fresh directory")
    destination.mkdir()
    with zipfile.ZipFile(archive) as zipped:
        for row in inventory:
            target = destination.joinpath(*PurePosixPath(row["path"]).parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Extraction leaves its registered root")
            if row["directory"]:
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(row["path"]) as source, target.open("xb") as stream:
                shutil.copyfileobj(source, stream, length=1024 * 1024)
            if target.stat().st_size != row["bytes"] or digest(target) != row["sha256"]:
                raise ValueError("Extracted file length or SHA256 differs")


def validate_extracted(raw, inventory):
    raw = Path(raw)
    if raw.is_symlink() or raw.is_junction():
        raise ValueError("Extracted data root must not be a link or junction")
    expected = {row["path"]: (row["bytes"], row["sha256"])
                for row in inventory if not row["directory"]}
    actual = {}
    for path in raw.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError("A link or junction is present in extracted data")
        if path.is_file():
            actual[path.relative_to(raw).as_posix()] = (path.stat().st_size, digest(path))
    if expected != actual:
        raise ValueError("Extracted inventory differs from the validated archive")


def decode_mask(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 annotation")
    labels = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    for index, color in enumerate(COLORS):
        labels[np.all(rgb == color, axis=-1)] = index
    unknown = labels == 255
    if np.any(unknown):
        first = int(np.argmax(unknown))
        color = rgb.reshape(-1, 3)[first].tolist()
        raise ValueError(f"Unknown annotation color {color}; {np.count_nonzero(unknown)} pixels")
    return labels


def paired_paths(raw):
    raw = Path(raw)
    images = sorted(path for path in raw.rglob("*") if path.is_file()
                    and path.parent.name == "img" and path.suffix.lower() in {".jpg", ".jpeg"})
    masks = {path for path in raw.rglob("*") if path.is_file()
             and path.parent.name == "msk" and path.suffix.lower() == ".png"}
    if not images or not masks:
        raise ValueError("No native img/*.jpg and msk/*.png frame pairs")
    pairs, used = [], set()
    for image in images:
        expected_stem = image.stem
        if (image.parent.parent.name == "test_different_bbch"
                and re.fullmatch(r"bbch(15|19)_img", image.stem)):
            expected_stem = image.stem.removesuffix("_img") + "_msk"
        candidates = [path for path in masks if path.parent.parent == image.parent.parent
                      and path.stem == expected_stem]
        if len(candidates) != 1 or candidates[0] in used:
            raise ValueError(f"Missing or ambiguous image-mask pair: {image.relative_to(raw)}")
        used.add(candidates[0])
        pairs.append((image, candidates[0]))
    if masks != used:
        raise ValueError("Unpaired native masks exist")
    return pairs


def phase_metadata(image, raw):
    subset = image.parent.parent.relative_to(raw).as_posix()
    key = (subset + "/" + image.stem).lower().replace("_", "").replace("-", "")
    matches = re.findall(r"bbch(15|17|19)", key)
    phase = "BBCH" + matches[0] if len(set(matches)) == 1 else None
    if phase is None and image.parent.parent.name.lower() in {"trainval", "test"}:
        phase = "BBCH17"
    return {"original_subset": subset, "growth_stage": phase,
            "capture_id": subset + "/" + image.stem,
            "group_basis": "original full-frame path/stem, not an independent farm"}


def duplicate_groups(frames):
    by_image = {}
    for row in frames:
        by_image.setdefault(row["image_rgb_sha256"], []).append(row)
    duplicates = []
    for rows in by_image.values():
        if len({row["semantic_pixels_sha256"] for row in rows}) != 1:
            raise ValueError("Identical decoded image has conflicting native annotations")
        if len(rows) > 1:
            duplicates.append({"image_rgb_sha256": rows[0]["image_rgb_sha256"],
                               "captures": sorted(row["capture_id"] for row in rows),
                               "canonical_capture": min(row["capture_id"] for row in rows)})
    return sorted(duplicates, key=lambda row: row["canonical_capture"])


def audit_raw(raw):
    raw = Path(raw)
    inventory = [{"path": path.relative_to(raw).as_posix(), "bytes": path.stat().st_size,
                  "sha256": digest(path)} for path in sorted(raw.rglob("*")) if path.is_file()]
    frames = []
    for image, mask in paired_paths(raw):
        with Image.open(image) as decoded:
            decoded.load()
            if decoded.mode != "RGB":
                raise ValueError("Native input is not RGB")
            width, height = decoded.size
            image_rgb_hash = hashlib.sha256(
                f"{width}x{height}:RGB:".encode("ascii") + decoded.tobytes()).hexdigest()
        with Image.open(mask) as decoded:
            if decoded.mode not in {"RGB", "RGBA", "P"} or decoded.size != (width, height):
                raise ValueError("Annotation mode or native image/mask dimensions differ")
            if (decoded.mode == "RGBA" or "transparency" in decoded.info) and (
                    np.any(np.asarray(decoded.convert("RGBA"))[:, :, 3] != 255)):
                raise ValueError("Transparent native annotation pixels")
            labels = decode_mask(np.asarray(decoded.convert("RGB")))
        frames.append({**phase_metadata(image, raw), "image": image.relative_to(raw).as_posix(),
                       "mask": mask.relative_to(raw).as_posix(), "width": width, "height": height,
                       "image_sha256": digest(image), "mask_sha256": digest(mask),
                       "image_rgb_sha256": image_rgb_hash,
                       "semantic_pixels_sha256": hashlib.sha256(
                           f"{width}x{height}:semantic:".encode("ascii") + labels.tobytes()).hexdigest(),
                       "class_pixels": [int(np.count_nonzero(labels == index)) for index in range(3)]})
    duplicates = duplicate_groups(frames)
    excluded = {capture for group in duplicates for capture in group["captures"]
                if capture != group["canonical_capture"]}
    return {"frames": frames, "frame_count": len(frames), "raw_file_inventory": inventory,
            "duplicate_decoded_images": duplicates,
            "canonical_unique_captures": sorted(row["capture_id"] for row in frames
                                                 if row["capture_id"] not in excluded)}


def validate_snapshot_records(snapshots):
    if not isinstance(snapshots, dict) or set(snapshots) != set(SOURCES):
        raise ValueError("Official provenance snapshot set differs")
    for name, url in SOURCES.items():
        row = snapshots[name]
        expected = "sources/" + name
        if not isinstance(row, dict) or row.get("status") not in {"captured", "unavailable"}:
            raise ValueError("Unknown official snapshot status")
        if row["status"] == "captured":
            if (row.get("file") != expected or row.get("requested_url") != url
                    or not str(row.get("resolved_url", "")).startswith("https://")
                    or "retained_partial_file" in row
                    or type(row.get("bytes")) is not int or not 0 <= row["bytes"] <= 2 * 1024 ** 2):
                raise ValueError("Official provenance snapshot binding differs")
            hashes = [row.get("sha256")]
        else:
            if row.get("url") != url or "file" in row:
                raise ValueError("Unavailable official snapshot binding differs")
            partial = "retained_partial_file" in row
            if partial != ("retained_partial_sha256" in row):
                raise ValueError("Partial official snapshot binding differs")
            if partial and row["retained_partial_file"] != expected:
                raise ValueError("Partial official snapshot path differs")
            hashes = [row["retained_partial_sha256"]] if partial else []
        if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
               for value in hashes):
            raise ValueError("Official snapshot SHA256 is invalid")


def verify_existing(destination):
    destination = Path(destination)
    reject_managed_links(destination)
    payload = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    validate_snapshot_records(payload.get("source_snapshots"))
    if (payload.get("archive_sha256") != ARCHIVE_SHA256
            or digest(destination / "data.zip") != ARCHIVE_SHA256
            or (destination / "data.zip").stat().st_size != ARCHIVE_BYTES):
        raise ValueError("Existing archive binding differs")
    inventory = archive_inventory(destination / "data.zip")
    if payload.get("archive_inventory") != inventory:
        raise ValueError("Existing archive inventory differs")
    validate_extracted(destination / "raw", inventory)
    current = audit_raw(destination / "raw")
    for key, value in current.items():
        if payload.get(key) != value:
            raise ValueError(f"Existing audit differs: {key}")
    for row in payload["source_snapshots"].values():
        if row["status"] == "captured":
            snapshot = destination / row["file"]
            if snapshot.stat().st_size != row["bytes"] or digest(snapshot) != row["sha256"]:
                raise ValueError("Official provenance snapshot changed")
        if (row.get("retained_partial_file") is not None and
                digest(destination / row["retained_partial_file"]) != row["retained_partial_sha256"]):
            raise ValueError("Retained partial provenance snapshot changed")
    return payload


def prepare(destination):
    destination = Path(destination).absolute()
    reject_managed_links(destination)
    if (destination / "manifest.json").exists():
        return verify_existing(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination).free < 4 * 1024 ** 3:
        raise RuntimeError("At least 4 GiB free is required for the data audit")
    attempts = destination / "attempts"
    attempts.mkdir(exist_ok=True)
    archive = destination / "data.zip"
    if archive.exists():
        if archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA256:
            raise ValueError("Retain and inspect the changed/partial existing archive")
    else:
        attempt = next_attempt(attempts, "download")
        partial = attempt.with_suffix(".zip.part")
        try:
            receipt = fetch_file(ARCHIVE_URL, partial, ARCHIVE_BYTES)
            if receipt["bytes"] != ARCHIVE_BYTES or receipt["sha256"] != ARCHIVE_SHA256:
                raise ValueError("Official archive length or SHA256 differs")
            os.link(partial, archive)
            partial.unlink()
            publish_json(attempt.with_suffix(".complete.json"), receipt)
        except Exception as exc:
            publish_json(attempt.with_suffix(".failed.json"), {
                "status": "failed", "url": ARCHIVE_URL, "error": str(exc),
                "retained_file": partial.name if partial.exists() else None, "utc": utc_now()})
            raise
    inventory = archive_inventory(archive)
    raw = destination / "raw"
    if not raw.exists():
        required = sum(row["bytes"] for row in inventory) + 1024 ** 3
        if shutil.disk_usage(destination).free < required:
            raise RuntimeError("Insufficient free space for extraction plus a 1 GiB reserve")
        attempt = next_attempt(attempts, "extraction")
        try:
            extract_archive(archive, attempt, inventory)
            attempt.rename(raw)
        except Exception as exc:
            publish_json(attempt.with_suffix(".failed.json"), {"error": str(exc), "utc": utc_now()})
            raise
    validate_extracted(raw, inventory)
    try:
        audited = audit_raw(raw)
    except Exception as exc:
        attempt = next_attempt(attempts, "native_audit")
        publish_json(attempt.with_suffix(".failed.json"), {
            "status": "failed", "error": str(exc), "utc": utc_now(),
            "archive_sha256": ARCHIVE_SHA256, "preparation_source_sha256": digest(__file__)})
        raise
    snapshots = {}
    sources = destination / "sources"
    sources.mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        target = sources / name
        if target.exists():
            raise FileExistsError("A snapshot exists without a final manifest; retain and inspect")
        try:
            receipt = fetch_file(url, target, 2 * 1024 * 1024)
            snapshots[name] = {"status": "captured", "file": target.relative_to(destination).as_posix(),
                               **receipt}
        except Exception as exc:
            snapshots[name] = {"status": "unavailable", "url": url, "error": str(exc)}
            if target.exists():
                snapshots[name]["retained_partial_file"] = target.relative_to(destination).as_posix()
                snapshots[name]["retained_partial_sha256"] = digest(target)
    validate_snapshot_records(snapshots)
    payload = {"schema_version": 1, "status": "ground_truth_data_audit_complete",
               "evidence_kind": "public_native_rgb_semantic_annotations_no_model_evaluation",
               "audited_utc": utc_now(), "dataset_url": DATASET_URL,
               "dataset_doi": "10.17632/4hh45vkp38.5", "paper_doi": "10.1016/j.compag.2022.107388",
               "license_as_listed_by_official_dataset": "MIT",
               "archive_url": ARCHIVE_URL, "archive_bytes": ARCHIVE_BYTES,
               "archive_sha256": ARCHIVE_SHA256, "archive_inventory": inventory,
               "official_repository_commit": REPOSITORY_COMMIT, "source_snapshots": snapshots,
               "classes": list(CLASSES), "rgb_to_class": [
                   {"rgb": list(color), "class_id": index, "class_name": CLASSES[index]}
                   for index, color in enumerate(COLORS)],
               "decoding": "Pillow native grids; no EXIF transpose, crop, resize or coverage filtering",
               "group_limit": "Original frames may overlap; capture IDs are not independent farms",
               "preparation_source_sha256": digest(__file__), **audited}
    publish_json(destination / "manifest.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT)
    args = parser.parse_args()
    payload = prepare(args.destination)
    print(json.dumps({"status": payload["status"], "frames": payload["frame_count"],
                      "manifest": str(args.destination / "manifest.json"),
                      "manifest_sha256": digest(args.destination / "manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
