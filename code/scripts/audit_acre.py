"""Audit the official ACRE Crop-Weed release without extracting or scoring it.

The audit pins the publisher archive, validates every JPEG/XML pair, records
annotation defects without silently repairing them, and quantifies temporal
adjacency across the suggested random split. It never rasterizes labels or
runs a model.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import zipfile

from defusedxml import ElementTree as ET
from PIL import Image


ARCHIVE_BYTES = 1_220_608_171
ARCHIVE_SHA256 = "9dc580237619e9cfc618d325a8e500775d30131a2f4a42eab22d37eecf6eb781"
PUBLISHER_MD5 = "f3b1b21534c6691a4be48922d7bf2740"
UNCOMPRESSED_BYTES = 1_288_796_794
ZENODO_RECORD_ID = 8_102_217
ZENODO_RECORD_URL = "https://zenodo.org/records/8102217"
DATASET_LICENSE_ID = "cc-by-4.0"
EXPECTED_FILE_COUNTS = {".jpg": 1_000, ".xml": 1_000, ".md": 2, ".json": 2, ".py": 2}
EXPECTED_SPLIT_SIZES = {"train": 700, "test_dev": 100, "test_final": 200}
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
EXPECTED_BATCH_SPLITS = {
    "Bean/2022-06-08-16-09": {"train": 64, "test_dev": 13, "test_final": 23},
    "Bean/2022-06-08-17-24": {"train": 73, "test_dev": 10, "test_final": 17},
    "Bean/2022-06-09-10-18": {"train": 73, "test_dev": 12, "test_final": 15},
    "Bean/2022-06-09-11-06": {"train": 76, "test_dev": 4, "test_final": 20},
    "Bean/2022-06-10-10-50": {"train": 64, "test_dev": 8, "test_final": 28},
    "Maize/2022-06-08-16-44": {"train": 65, "test_dev": 9, "test_final": 26},
    "Maize/2022-06-08-17-38": {"train": 74, "test_dev": 11, "test_final": 15},
    "Maize/2022-06-09-10-26": {"train": 71, "test_dev": 9, "test_final": 20},
    "Maize/2022-06-09-10-58": {"train": 68, "test_dev": 12, "test_final": 20},
    "Maize/2022-06-10-10-39": {"train": 72, "test_dev": 12, "test_final": 16},
}
EXPECTED_TRANSITIONS = {
    "train": {"train": 479, "test_dev": 72, "test_final": 140},
    "test_dev": {"train": 70, "test_dev": 8, "test_final": 21},
    "test_final": {"train": 144, "test_dev": 18, "test_final": 38},
}
EXPECTED_ANNOTATION_TOTALS = {
    "classes": {"crop": 5_995, "unknow": 130, "weed": 50_405},
    "trusted": {"false": 11, "true": 56_519},
    "usable": {"true": 1_000},
    "visible": {"true": 1_000},
    "blurred": {"false": 995, "true": 5},
    "states": {"done": 997, "inProgress": 1, "notModified": 2},
    "has_center": {"false": 2_561, "true": 53_969},
    "clippings": 56_530,
    "empty_images": 2,
    "out_of_bounds_points": 1_366,
    "missing_declared_centers": 42,
    "nonsequential_clipping_id_images": 245,
}
REQUIRED_AUXILIARY = {
    "ACRE_datasheet.md",
    "README.md",
    "data/ACRE_COCO_annotations.json",
    "scripts/acre_xml_to_coco_obj_det.py",
    "scripts/coco_fo_visualization.py",
    "split_dictionary.json",
}
DATA_PATTERN = re.compile(
    r"data/(Bean|Maize)/(\d{4}-\d{2}-\d{2}-\d{2}-\d{2})/(rgb-[A-Za-z0-9-]+)\.(jpg|xml)"
)


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def byte_digest(value):
    return hashlib.sha256(value).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate_metadata(document):
    if not isinstance(document, dict) or document.get("id") != ZENODO_RECORD_ID:
        raise ValueError("Unexpected Zenodo record identity")
    metadata = document.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("title") != "The ACRE Crop-Weed Dataset":
        raise ValueError("Unexpected Zenodo metadata")
    license_row = metadata.get("license")
    if not isinstance(license_row, dict) or license_row.get("id") != DATASET_LICENSE_ID:
        raise ValueError("The official record does not establish the expected data license")
    files = document.get("files")
    if not isinstance(files, list) or len(files) != 1:
        raise ValueError("Unexpected Zenodo file inventory")
    row = files[0]
    if (row.get("key") != "The_ACRE_Crop-Weed_Dataset.zip"
            or row.get("size") != ARCHIVE_BYTES
            or row.get("checksum") != "md5:" + PUBLISHER_MD5):
        raise ValueError("Zenodo archive metadata changed")
    return {
        "record_id": ZENODO_RECORD_ID,
        "record_url": ZENODO_RECORD_URL,
        "publication_date": metadata.get("publication_date"),
        "license_id": DATASET_LICENSE_ID,
        "archive_bytes": ARCHIVE_BYTES,
        "archive_md5": PUBLISHER_MD5,
    }


def inventory(zipped):
    members, folded = {}, set()
    directories = 0
    for member in zipped.infolist():
        original = getattr(member, "orig_filename", member.filename)
        path = PurePosixPath(member.filename)
        if (path.is_absolute() or ".." in path.parts or "\\" in original
                or ":" in original or stat.S_ISLNK(member.external_attr >> 16)):
            raise ValueError(f"Unsafe archive member: {original}")
        key = member.filename.casefold()
        if key in folded:
            raise ValueError(f"Duplicate archive member: {member.filename}")
        folded.add(key)
        if member.flag_bits & 1:
            raise ValueError(f"Encrypted archive member: {member.filename}")
        if member.is_dir():
            directories += 1
            continue
        if member.compress_type != zipfile.ZIP_DEFLATED or member.file_size > 32 * 1024 ** 2:
            raise ValueError(f"Unexpected archive encoding or member size: {member.filename}")
        members[member.filename] = member
    return members, directories


def release_pairs(members):
    files = Counter(PurePosixPath(name).suffix.lower() for name in members)
    if dict(files) != EXPECTED_FILE_COUNTS or set(REQUIRED_AUXILIARY) - set(members):
        raise ValueError("Unexpected ACRE release inventory")
    pairs = defaultdict(dict)
    batch_counts = Counter()
    for name in members:
        match = DATA_PATTERN.fullmatch(name)
        if not match:
            continue
        crop, batch, stem, suffix = match.groups()
        key = f"{crop}/{batch}/{stem}"
        if suffix in pairs[key]:
            raise ValueError(f"Duplicate paired member: {name}")
        pairs[key][suffix] = name
        if suffix == "jpg":
            batch_counts[f"{crop}/{batch}"] += 1
    if (len(pairs) != 1_000 or any(set(row) != {"jpg", "xml"} for row in pairs.values())
            or dict(batch_counts) != {batch: 100 for batch in BATCHES}):
        raise ValueError("JPEG/XML pairs or acquisition batches are incomplete")
    data_members = {name for row in pairs.values() for name in row.values()}
    if set(members) != data_members | REQUIRED_AUXILIARY:
        raise ValueError("Unexpected files outside the documented release layout")
    return dict(sorted(pairs.items()))


def analyze_splits(document, image_paths, expected_sizes=None):
    expected_sizes = expected_sizes or EXPECTED_SPLIT_SIZES
    if not isinstance(document, dict) or set(document) != set(expected_sizes):
        raise ValueError("Unexpected split names")
    split_names = tuple(expected_sizes)
    owners = {}
    ordered = {}
    for split in split_names:
        rows = document[split]
        if (not isinstance(rows, dict) or len(rows) != expected_sizes[split]
                or any(not isinstance(name, str) or "/" in name or value is not None
                       for name, value in rows.items())):
            raise ValueError(f"Malformed split: {split}")
        ordered[split] = list(rows)
        for name in rows:
            if name in owners:
                raise ValueError(f"Split overlap: {name}")
            owners[name] = split
    by_basename = {}
    for path in image_paths:
        name = PurePosixPath(path).name
        if name in by_basename:
            raise ValueError(f"Non-unique image basename: {name}")
        by_basename[name] = path
    if set(owners) != set(by_basename):
        raise ValueError("Official split is not a complete image partition")
    by_batch = defaultdict(list)
    for name, path in by_basename.items():
        parts = PurePosixPath(path).parts
        if len(parts) != 4 or parts[0] != "data":
            raise ValueError(f"Unexpected image path: {path}")
        by_batch[f"{parts[1]}/{parts[2]}"].append(name)
    transitions = {left: Counter() for left in split_names}
    adjacent_pairs = 0
    cross_split = 0
    train_final = 0
    for names in by_batch.values():
        names.sort()
        for left, right in zip(names, names[1:]):
            source, target = owners[left], owners[right]
            transitions[source][target] += 1
            adjacent_pairs += 1
            if source != target:
                cross_split += 1
            if {source, target} == {"train", "test_final"}:
                train_final += 1
    batch_splits = {
        batch: {split: sum(owners[name] == split for name in names) for split in split_names}
        for batch, names in sorted(by_batch.items())
    }
    return {
        "sizes": {split: len(ordered[split]) for split in split_names},
        "ordered_filenames": ordered,
        "batch_split_counts": batch_splits,
        "adjacent_pairs": adjacent_pairs,
        "ordered_adjacent_transitions": {
            left: {right: transitions[left][right] for right in split_names} for left in split_names
        },
        "cross_split_adjacent_pairs": cross_split,
        "train_test_final_adjacent_pairs": train_final,
        "all_batches_mix_all_splits": all(all(count > 0 for count in row.values())
                                             for row in batch_splits.values()),
        "owner_by_filename": owners,
    }


def required_text(element, path, context):
    found = element.find(path)
    if found is None or found.text is None or not found.text.strip():
        raise ValueError(f"Missing {context}")
    return found.text.strip()


def boolean_text(element, path, context):
    value = required_text(element, path, context)
    if value not in {"true", "false"}:
        raise ValueError(f"Invalid Boolean {context}: {value}")
    return value


def integer_text(element, path, context):
    try:
        return int(required_text(element, path, context))
    except ValueError as error:
        raise ValueError(f"Invalid integer {context}") from error


def parse_annotation(raw, member_name):
    if len(raw) > 8 * 1024 ** 2:
        raise ValueError(f"Oversized XML annotation: {member_name}")
    root = ET.fromstring(raw)
    if root.tag != "root" or required_text(root, "version", "annotation version") != "2.3.2":
        raise ValueError(f"Unexpected XML root or version: {member_name}")
    width = integer_text(root, "./metadata/size/width", "image width")
    height = integer_text(root, "./metadata/size/height", "image height")
    state = required_text(root, "./metadata/annotation/state", "annotation state")
    usable = boolean_text(root, "./data/usable/isUsable", "usable flag")
    visible = boolean_text(root, "./data/isVisible", "visible flag")
    blurred = boolean_text(root, "./data/isBlurred", "blurred flag")
    container = root.find("./data/clippings")
    if container is None:
        raise ValueError(f"Missing clipping container: {member_name}")
    clippings = container.findall("clipping")
    if integer_text(container, "number", "clipping count") != len(clippings):
        raise ValueError(f"Declared clipping count differs from XML: {member_name}")
    ids = [row.get("id") for row in clippings]
    if any(value is None or not value.isdigit() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Missing or duplicated clipping ID: {member_name}")
    classes, names, trusted, centers = Counter(), Counter(), Counter(), Counter()
    out_of_bounds_points = out_of_bounds_polygons = missing_centers = out_of_bounds_centers = 0
    point_count = 0
    for clipping in clippings:
        label = required_text(clipping, "class", "clipping class")
        classes[label] += 1
        name = clipping.findtext("name") or ""
        names[f"{label}:{name.strip()}"] += 1
        trust = boolean_text(clipping, "./trusted/isTrusted", "trusted flag")
        trusted[trust] += 1
        points = clipping.findall("./points/point")
        if integer_text(clipping, "./points/number", "point count") != len(points):
            raise ValueError(f"Declared polygon size differs from XML: {member_name}")
        if len(points) < 3:
            raise ValueError(f"Polygon has fewer than three points: {member_name}")
        point_ids = [point.get("id") for point in points]
        if (any(value is None or not value.isdigit() for value in point_ids)
                or len(set(point_ids)) != len(point_ids)):
            raise ValueError(f"Missing or duplicated point ID: {member_name}")
        polygon_outside = False
        for point in points:
            try:
                x, y = int(point.attrib["x"]), int(point.attrib["y"])
            except (KeyError, ValueError) as error:
                raise ValueError(f"Invalid polygon coordinate: {member_name}") from error
            point_count += 1
            if not (0 <= x < width and 0 <= y < height):
                out_of_bounds_points += 1
                polygon_outside = True
        out_of_bounds_polygons += int(polygon_outside)
        no_center = boolean_text(clipping, "./center/hasNoCenter", "center flag")
        centers[no_center] += 1
        x_text = (clipping.findtext("./center/x") or "").strip()
        y_text = (clipping.findtext("./center/y") or "").strip()
        if no_center == "false" and (not x_text or not y_text):
            missing_centers += 1
        elif no_center == "false":
            try:
                x, y = int(x_text), int(y_text)
            except ValueError as error:
                raise ValueError(f"Invalid center coordinate: {member_name}") from error
            out_of_bounds_centers += int(not (0 <= x < width and 0 <= y < height))
        elif x_text or y_text:
            raise ValueError(f"Center coordinates exist despite hasNoCenter=true: {member_name}")
    return {
        "width": width,
        "height": height,
        "state": state,
        "usable": usable,
        "visible": visible,
        "blurred": blurred,
        "clippings": len(clippings),
        "points": point_count,
        "classes": dict(sorted(classes.items())),
        "names": dict(sorted(names.items())),
        "trusted": dict(sorted(trusted.items())),
        "has_no_center": dict(sorted(centers.items())),
        "out_of_bounds_points": out_of_bounds_points,
        "out_of_bounds_polygons": out_of_bounds_polygons,
        "missing_declared_centers": missing_centers,
        "out_of_bounds_centers": out_of_bounds_centers,
        "sequential_clipping_ids": ids == [str(index) for index in range(1, len(ids) + 1)],
    }


def decode_jpeg(raw, member_name, expected_size):
    if len(raw) > 4 * 1024 ** 2:
        raise ValueError(f"Oversized JPEG: {member_name}")
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        if image.format != "JPEG" or image.mode != "RGB" or image.size != expected_size:
            raise ValueError(f"Unexpected JPEG encoding or geometry: {member_name}")
        decoded = image.tobytes()
    return {
        "bytes": len(raw),
        "sha256": byte_digest(raw),
        "decoded_sha256": byte_digest(decoded),
        "mode": "RGB",
        "size": list(expected_size),
    }


def validate_coco(document, image_paths):
    if not isinstance(document, dict):
        raise ValueError("Malformed COCO example")
    categories = document.get("categories")
    if categories != [{"id": 1, "name": "crop", "supercategory": ""},
                      {"id": 2, "name": "weed", "supercategory": ""}]:
        raise ValueError("Unexpected COCO categories")
    images, annotations = document.get("images"), document.get("annotations")
    if not isinstance(images, list) or not isinstance(annotations, list) or len(images) != 1_000:
        raise ValueError("Incomplete COCO example")
    expected = {name.removeprefix("data/") for name in image_paths}
    observed = {row.get("file_name") for row in images if isinstance(row, dict)}
    if (observed != expected or len(observed) != 1_000
            or any(row.get("width") != 2046 or row.get("height") != 1080 for row in images)):
        raise ValueError("COCO image inventory differs from JPEG release")
    if any(row.get("segmentation") not in (None, []) for row in annotations):
        raise ValueError("COCO example unexpectedly contains segmentation polygons")
    return {"images": len(images), "object_detection_annotations": len(annotations),
            "contains_segmentation": False}


def counter_add(total, values):
    total.update({key: int(value) for key, value in values.items()})


def audit_archive(archive, metadata, protocol, out):
    if (archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA256
            or digest(archive, "md5") != PUBLISHER_MD5):
        raise ValueError("Official ACRE archive identity changed")
    metadata_raw = metadata.read_bytes()
    metadata_record = validate_metadata(json.loads(metadata_raw))
    totals = {
        "classes": Counter(), "trusted": Counter(), "usable": Counter(),
        "visible": Counter(), "blurred": Counter(), "states": Counter(),
        "has_center": Counter(), "names": Counter(),
    }
    scalars = Counter()
    samples = []
    raw_images, decoded_images = defaultdict(list), defaultdict(list)
    with zipfile.ZipFile(archive) as zipped:
        members, directories = inventory(zipped)
        if (len(zipped.infolist()) != 2_018 or len(members) != 2_006 or directories != 12
                or sum(row.file_size for row in members.values()) != UNCOMPRESSED_BYTES):
            raise ValueError("Archive entry counts or uncompressed size changed")
        pairs = release_pairs(members)
        image_paths = [row["jpg"] for row in pairs.values()]
        split_document = json.loads(zipped.read(members["split_dictionary.json"]))
        split = analyze_splits(split_document, image_paths)
        if (split["batch_split_counts"] != EXPECTED_BATCH_SPLITS
                or split["ordered_adjacent_transitions"] != EXPECTED_TRANSITIONS
                or split["adjacent_pairs"] != 990
                or split["cross_split_adjacent_pairs"] != 465
                or split["train_test_final_adjacent_pairs"] != 284
                or not split["all_batches_mix_all_splits"]):
            raise ValueError("Suggested split leakage profile changed")
        coco = validate_coco(
            json.loads(zipped.read(members["data/ACRE_COCO_annotations.json"])), image_paths)
        auxiliary = {
            name: {"bytes": members[name].file_size, "sha256": byte_digest(zipped.read(members[name]))}
            for name in sorted(REQUIRED_AUXILIARY)
        }
        for index, (identity, pair) in enumerate(pairs.items(), 1):
            xml_raw = zipped.read(members[pair["xml"]])
            annotation = parse_annotation(xml_raw, pair["xml"])
            if (annotation["width"], annotation["height"]) != (2046, 1080):
                raise ValueError(f"Unexpected annotation geometry: {pair['xml']}")
            jpg_raw = zipped.read(members[pair["jpg"]])
            image = decode_jpeg(jpg_raw, pair["jpg"], (2046, 1080))
            raw_images[image["sha256"]].append(pair["jpg"])
            decoded_images[image["decoded_sha256"]].append(pair["jpg"])
            counter_add(totals["classes"], annotation["classes"])
            counter_add(totals["trusted"], annotation["trusted"])
            totals["usable"][annotation["usable"]] += 1
            totals["visible"][annotation["visible"]] += 1
            totals["blurred"][annotation["blurred"]] += 1
            totals["states"][annotation["state"]] += 1
            totals["has_center"]["true"] += annotation["has_no_center"].get("false", 0)
            totals["has_center"]["false"] += annotation["has_no_center"].get("true", 0)
            counter_add(totals["names"], annotation["names"])
            scalars.update({
                "clippings": annotation["clippings"],
                "empty_images": int(annotation["clippings"] == 0),
                "points": annotation["points"],
                "out_of_bounds_points": annotation["out_of_bounds_points"],
                "out_of_bounds_polygons": annotation["out_of_bounds_polygons"],
                "missing_declared_centers": annotation["missing_declared_centers"],
                "out_of_bounds_centers": annotation["out_of_bounds_centers"],
                "nonsequential_clipping_id_images": int(not annotation["sequential_clipping_ids"]),
            })
            filename = PurePosixPath(pair["jpg"]).name
            parts = PurePosixPath(pair["jpg"]).parts
            samples.append({
                "id": identity,
                "filename": filename,
                "crop": parts[1],
                "batch": f"{parts[1]}/{parts[2]}",
                "split": split["owner_by_filename"][filename],
                "image": {"member": pair["jpg"], **image},
                "annotation": {"member": pair["xml"], "bytes": len(xml_raw),
                               "sha256": byte_digest(xml_raw), **annotation},
            })
            if index % 100 == 0:
                print(json.dumps({"audited_pairs": index, "total": 1_000}), flush=True)
    observed = {key: dict(sorted(value.items())) for key, value in totals.items() if key != "names"}
    expected = {key: value for key, value in EXPECTED_ANNOTATION_TOTALS.items()
                if isinstance(value, dict)}
    if observed != expected:
        raise ValueError(f"Annotation categorical totals changed: {observed}")
    for key, expected_value in EXPECTED_ANNOTATION_TOTALS.items():
        if not isinstance(expected_value, dict) and scalars[key] != expected_value:
            raise ValueError(f"Annotation total changed for {key}: {scalars[key]}")
    raw_duplicates = [rows for rows in raw_images.values() if len(rows) > 1]
    decoded_duplicates = [rows for rows in decoded_images.values() if len(rows) > 1]
    if raw_duplicates or decoded_duplicates:
        raise ValueError("Exact duplicate JPEGs were found in the official release")
    out.mkdir(parents=True, exist_ok=False)
    source_archive = out / "source_archive"
    source_archive.mkdir()
    shutil.copyfile(__file__, source_archive / Path(__file__).name)
    shutil.copyfile(metadata, source_archive / metadata.name)
    shutil.copyfile(protocol, out / protocol.name)
    manifest = {
        "dataset": "The ACRE Crop-Weed Dataset",
        "samples": samples,
        "split": split,
        "auxiliary_files": auxiliary,
        "coco_example": coco,
    }
    write_new(out / "manifest.json", manifest)
    receipt = {
        "status": "passed_data_audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "archive": {"path": str(archive), "bytes": ARCHIVE_BYTES,
                    "sha256": ARCHIVE_SHA256, "publisher_md5": PUBLISHER_MD5,
                    "uncompressed_bytes": UNCOMPRESSED_BYTES},
        "publisher_metadata": {**metadata_record, "path": str(metadata),
                               "sha256": byte_digest(metadata_raw)},
        "license_gate": {
            "status": "passed",
            "license": "Creative Commons Attribution 4.0 International",
            "license_id": DATASET_LICENSE_ID,
            "evidence": "Zenodo record API metadata",
            "package_contains_license_file": False,
        },
        "release": {"zip_entries": 2_018, "files": 2_006, "directories": 12,
                    "file_counts": EXPECTED_FILE_COUNTS, "image_annotation_pairs": 1_000,
                    "batches": 10, "raw_duplicate_images": 0, "decoded_duplicate_images": 0},
        "annotations": {**observed, **dict(scalars),
                        "names": dict(sorted(totals["names"].items()))},
        "split_leakage": {key: value for key, value in split.items()
                          if key not in {"ordered_filenames", "owner_by_filename"}},
        "semantic_rasterization_gate": {
            "status": "blocked",
            "reasons": [
                "No frozen policy yet for out-of-frame polygon coordinates.",
                "No frozen policy yet for untrusted instances, class 'unknow', or annotation states other than done.",
                "No frozen overlap/occlusion ordering policy for converting instances to semantic masks.",
            ],
        },
        "independent_domain_shift_gate": {
            "status": "failed_for_suggested_split",
            "reason": "All ten acquisition batches mix all splits and 465/990 adjacent pairs cross splits.",
        },
        "model_evaluation_permitted": False,
        "predictions_generated": False,
        "accuracy_measured": False,
        "manifest_sha256": digest(out / "manifest.json"),
        "protocol_sha256": digest(protocol),
        "source_sha256": digest(source_archive / Path(__file__).name),
    }
    write_new(out / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.resolve()
    metadata = args.metadata.resolve()
    protocol = args.protocol.resolve()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError("Preserve existing ACRE audit output")
    if not archive.is_file() or not metadata.is_file() or not protocol.is_file():
        raise FileNotFoundError("Archive, Zenodo metadata, and frozen protocol are required")
    audit_archive(archive, metadata, protocol, out)


if __name__ == "__main__":
    main()
