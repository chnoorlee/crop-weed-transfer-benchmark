"""Build conservative ACRE semantic masks without running a model."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import zipfile

from defusedxml import ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw, __version__ as PILLOW_VERSION


ARCHIVE_SHA256 = "9dc580237619e9cfc618d325a8e500775d30131a2f4a42eab22d37eecf6eb781"
AUDIT_MANIFEST_SHA256 = "6c1d6f232c076103b8ce765723a0404cbde13de602a44f6ff348c6195f96be2f"
PROTOCOL_SHA256 = "7d9f8aacfcdee56c7d3ca9b1ecd559897dbd8e6453b350c77a247aab98e94c56"
WIDTH, HEIGHT = 2046, 1080
LABELS = (0, 1, 2, 255)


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


def required_text(element, path, context):
    found = element.find(path)
    if found is None or found.text is None or not found.text.strip():
        raise ValueError(f"Missing {context}")
    return found.text.strip()


def integer_text(element, path, context):
    try:
        return int(required_text(element, path, context))
    except ValueError as error:
        raise ValueError(f"Invalid integer {context}") from error


def safe_relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe relative path: {value}")
    return path


def polygon_is_disjoint(points):
    xs, ys = [point[0] for point in points], [point[1] for point in points]
    return max(xs) < 0 or min(xs) >= WIDTH or max(ys) < 0 or min(ys) >= HEIGHT


def parse_and_rasterize(raw, member):
    root = ET.fromstring(raw)
    if (root.tag != "root" or required_text(root, "version", "annotation version") != "2.3.2"
            or integer_text(root, "./metadata/size/width", "image width") != WIDTH
            or integer_text(root, "./metadata/size/height", "image height") != HEIGHT):
        raise ValueError(f"Unexpected annotation schema or geometry: {member}")
    state = required_text(root, "./metadata/annotation/state", "annotation state")
    if state not in {"done", "inProgress", "notModified"}:
        raise ValueError(f"Unexpected annotation state: {member}")
    container = root.find("./data/clippings")
    if container is None:
        raise ValueError(f"Missing clipping container: {member}")
    rows = container.findall("clipping")
    if integer_text(container, "number", "clipping count") != len(rows):
        raise ValueError(f"Clipping count changed: {member}")

    planes = {key: Image.new("L", (WIDTH, HEIGHT), 0) for key in ("crop", "weed", "uncertain")}
    draws = {key: ImageDraw.Draw(value) for key, value in planes.items()}
    polygon_counts, trust_counts = Counter(), Counter()
    zero_area = 0
    for row in rows:
        label = required_text(row, "class", "class")
        trusted = required_text(row, "./trusted/isTrusted", "trusted flag")
        if label not in {"crop", "weed", "unknow"} or trusted not in {"true", "false"}:
            raise ValueError(f"Unexpected class or trust value: {member}")
        point_rows = row.findall("./points/point")
        if integer_text(row, "./points/number", "point count") != len(point_rows) or len(point_rows) < 3:
            raise ValueError(f"Invalid polygon size: {member}")
        try:
            points = [(int(point.attrib["x"]), int(point.attrib["y"])) for point in point_rows]
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid polygon coordinate: {member}") from error
        polygon_counts[label] += 1
        trust_counts[trusted] += 1
        plane = "uncertain" if label == "unknow" or trusted == "false" else label
        draws[plane].polygon(points, fill=1)
        zero_area += int(polygon_is_disjoint(points))

    crop = np.asarray(planes["crop"], dtype=np.uint8).astype(bool)
    weed = np.asarray(planes["weed"], dtype=np.uint8).astype(bool)
    uncertain = np.asarray(planes["uncertain"], dtype=np.uint8).astype(bool)
    conflict = crop & weed
    ignored = uncertain | conflict
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[crop] = 1
    mask[weed] = 2
    mask[ignored] = 255
    included = state == "done"
    if not included:
        mask.fill(255)
    counts = {str(label): int(np.count_nonzero(mask == label)) for label in LABELS}
    if sum(counts.values()) != WIDTH * HEIGHT:
        raise AssertionError("Rasterized labels do not cover the image")
    return mask, {
        "state": state,
        "included": included,
        "polygon_counts": dict(sorted(polygon_counts.items())),
        "trust_counts": dict(sorted(trust_counts.items())),
        "zero_area_polygons": zero_area,
        "uncertainty_pixels": int(np.count_nonzero(uncertain)),
        "class_conflict_pixels": int(np.count_nonzero(conflict)),
        "uncertainty_conflict_overlap_pixels": int(np.count_nonzero(uncertain & conflict)),
        "label_pixels": counts,
    }


def validate_inputs(audit, protocol):
    receipt_path = audit / "receipt.json"
    manifest_path = audit / "manifest.json"
    verification_path = audit / "independent_verification.json"
    receipt, manifest, verification = map(read_json, (receipt_path, manifest_path, verification_path))
    if (receipt.get("status") != "passed_data_audit"
            or receipt.get("model_evaluation_permitted") is not False
            or receipt.get("semantic_rasterization_gate", {}).get("status") != "blocked"
            or digest(manifest_path) != AUDIT_MANIFEST_SHA256
            or receipt.get("manifest_sha256") != AUDIT_MANIFEST_SHA256):
        raise ValueError("ACRE data audit is incomplete or changed")
    if (verification.get("status") != "passed" or verification.get("samples_replayed") != 1_000
            or verification.get("different_raw_members") != 0
            or verification.get("different_decoded_images") != 0
            or verification.get("manifest_sha256") != AUDIT_MANIFEST_SHA256
            or verification.get("model_evaluation_permitted") is not False):
        raise ValueError("ACRE independent data verification is incomplete")
    if digest(protocol) != PROTOCOL_SHA256:
        raise ValueError("Semantic-rasterization protocol changed")
    archive = Path(receipt["archive"]["path"])
    if (not archive.is_file() or digest(archive) != ARCHIVE_SHA256
            or receipt["archive"].get("sha256") != ARCHIVE_SHA256):
        raise ValueError("Official ACRE archive identity changed")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != 1_000:
        raise ValueError("ACRE audit manifest does not contain 1,000 samples")
    return archive, samples, {
        "receipt": digest(receipt_path),
        "manifest": digest(manifest_path),
        "independent_verification": digest(verification_path),
    }


def build(audit, protocol, out):
    if out.exists():
        raise FileExistsError("Semantic-mask outputs are immutable")
    stage = out.parent / f".{out.name}.incomplete"
    if stage.exists():
        raise FileExistsError(f"Remove or inspect interrupted staging directory: {stage}")
    archive, samples, audit_hashes = validate_inputs(audit, protocol)
    stage.mkdir(parents=True)
    records = []
    aggregate_labels, states = Counter(), Counter()
    aggregate_polygons, aggregate_trust = Counter(), Counter()
    aggregate = Counter()
    seen_paths = set()
    with zipfile.ZipFile(archive) as zipped:
        members = {row.filename: row for row in zipped.infolist() if not row.is_dir()}
        for index, sample in enumerate(samples, 1):
            identity = safe_relative(sample["id"])
            annotation = sample["annotation"]
            member = annotation["member"]
            if member not in members:
                raise ValueError(f"Missing XML member: {member}")
            raw = zipped.read(members[member])
            if len(raw) != annotation["bytes"] or byte_digest(raw) != annotation["sha256"]:
                raise ValueError(f"Changed XML member: {member}")
            mask, row = parse_and_rasterize(raw, member)
            mask_relative = PurePosixPath("masks", *identity.parts[:-1], identity.parts[-1] + ".png")
            if mask_relative.as_posix() in seen_paths:
                raise ValueError("Duplicated semantic-mask path")
            seen_paths.add(mask_relative.as_posix())
            destination = stage.joinpath(*mask_relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(
                destination, format="PNG", optimize=False, compress_level=9)
            with Image.open(destination) as saved:
                saved.load()
                if saved.mode != "L" or np.asarray(saved).dtype != np.uint8:
                    raise ValueError("Unexpected saved mask encoding")
            states[row["state"]] += 1
            aggregate_labels.update({key: value for key, value in row["label_pixels"].items()})
            aggregate_polygons.update(row["polygon_counts"])
            aggregate_trust.update(row["trust_counts"])
            for key in ("zero_area_polygons", "uncertainty_pixels", "class_conflict_pixels",
                        "uncertainty_conflict_overlap_pixels"):
                aggregate[key] += row[key]
            aggregate["included_images"] += int(row["included"])
            aggregate["excluded_images"] += int(not row["included"])
            records.append({
                "id": sample["id"], "filename": sample["filename"],
                "crop": sample["crop"], "batch": sample["batch"],
                "source_image_sha256": sample["image"]["sha256"],
                "source_xml_member": member, "source_xml_sha256": annotation["sha256"],
                "mask": mask_relative.as_posix(), "mask_png_sha256": digest(destination),
                "mask_decoded_sha256": byte_digest(mask.tobytes()), **row,
            })
            if index % 100 == 0:
                print(json.dumps({"rasterized": index, "total": 1_000}), flush=True)
    if (len(records) != 1_000 or aggregate["included_images"] != 997
            or aggregate["excluded_images"] != 3
            or dict(states) != {"done": 997, "inProgress": 1, "notModified": 2}
            or sum(aggregate_labels.values()) != 1_000 * WIDTH * HEIGHT):
        raise ValueError("Rasterized cohort totals differ from the frozen release")

    source_archive = stage / "source_archive"
    source_archive.mkdir()
    source_copy = source_archive / Path(__file__).name
    protocol_copy = source_archive / protocol.name
    shutil.copyfile(Path(__file__).resolve(), source_copy)
    shutil.copyfile(protocol, protocol_copy)
    source_sha256 = digest(source_copy)
    manifest = {
        "schema_version": 1, "dataset": "The ACRE Crop-Weed Dataset",
        "created_utc": now(), "archive_sha256": ARCHIVE_SHA256,
        "audit_sha256": audit_hashes, "protocol_sha256": PROTOCOL_SHA256,
        "source_sha256": source_sha256,
        "geometry": {"width": WIDTH, "height": HEIGHT},
        "labels": {"0": "background", "1": "crop", "2": "weed", "255": "ignore"},
        "rasterizer": {"library": "Pillow", "version": PILLOW_VERSION,
                       "operation": "ImageDraw.polygon on native 2046 x 1080 mode-L planes"},
        "samples": records,
    }
    write_new(stage / "manifest.json", manifest)
    receipt = {
        "status": "built_pending_independent_verification", "created_utc": now(),
        "dataset": manifest["dataset"], "archive_sha256": ARCHIVE_SHA256,
        "protocol_sha256": PROTOCOL_SHA256, "source_sha256": source_sha256,
        "manifest_sha256": digest(stage / "manifest.json"),
        "audit_sha256": audit_hashes,
        "environment": {"python": platform.python_version(), "pillow": PILLOW_VERSION,
                        "numpy": np.__version__, "platform": platform.platform()},
        "images": 1_000, "included_images": aggregate["included_images"],
        "excluded_images": aggregate["excluded_images"], "annotation_states": dict(states),
        "polygon_counts": dict(sorted(aggregate_polygons.items())),
        "trust_counts": dict(sorted(aggregate_trust.items())),
        "label_pixels": dict(sorted(aggregate_labels.items())),
        "zero_area_polygons": aggregate["zero_area_polygons"],
        "uncertainty_pixels": aggregate["uncertainty_pixels"],
        "class_conflict_pixels": aggregate["class_conflict_pixels"],
        "uncertainty_conflict_overlap_pixels": aggregate["uncertainty_conflict_overlap_pixels"],
        "model_evaluation_permitted": False, "predictions_generated": False,
        "accuracy_measured": False,
    }
    write_new(stage / "receipt.json", receipt)
    os.replace(stage, out)
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.audit.resolve(), args.protocol.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
