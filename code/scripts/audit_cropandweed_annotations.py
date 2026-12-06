"""Audit original CropAndWeed annotations without extracting or scoring images."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

import numpy as np
from PIL import Image


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def definitions(path, name):
    # Read literal label declarations without importing upstream executable code.
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and target.value.id == "DATASETS" and isinstance(target.slice, ast.Constant)
                and target.slice.value == name):
            if not isinstance(node.value, ast.Call) or len(node.value.args) != 1:
                raise ValueError("Unexpected upstream declaration")
            return ast.literal_eval(node.value.args[0])
    raise ValueError(f"Missing upstream label set: {name}")


def safe_members(archive):
    members = {}
    for member in archive.getmembers():
        path = PurePosixPath(member.name)
        if (path.is_absolute() or ".." in path.parts or "\\" in member.name
                or ":" in member.name or member.name in members):
            raise ValueError(f"Unsafe or duplicate member: {member.name}")
        if not member.isfile() and not member.isdir():
            raise ValueError(f"Unsupported archive member: {member.name}")
        members[member.name] = member
    return members


def read_member(archive, member):
    with archive.extractfile(member) as stream:
        value = stream.read()
    if len(value) != member.size:
        raise ValueError(f"Truncated member: {member.name}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--definitions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Completed annotation audits are not overwritten")
    labels = definitions(args.definitions, "CropAndWeed")
    binary = definitions(args.definitions, "CropOrWeed2")
    crop_ids, weed_ids = binary[0][2], binary[1][2]
    if set(crop_ids) & set(weed_ids) or {0, 255} & set(crop_ids + weed_ids):
        raise ValueError("Overlapping or invalid official binary mapping")
    rows, totals, sessions, dimensions, properties = [], np.zeros(256, np.int64), {}, Counter(), {}
    with tarfile.open(args.archive, "r:") as archive:
        members = safe_members(archive)
        mask_names = sorted(name for name in members if name.startswith("labelIds/CropAndWeed/")
                            and name.endswith(".png"))
        if not mask_names:
            raise ValueError("No original label masks")
        stems = {PurePosixPath(name).stem for name in mask_names}
        for prefix in ("params/", "bboxes/"):
            found = {PurePosixPath(name).stem for name in members
                     if name.startswith(prefix) and name.endswith(".csv")}
            if found != stems:
                raise ValueError(f"Mismatched annotation coverage: {prefix}")
        for index, name in enumerate(mask_names, 1):
            stem = PurePosixPath(name).stem
            if not re.fullmatch(r"(?:ave|vwg)-\d{4}-\d{4}", stem):
                raise ValueError(f"Unexpected image identity: {stem}")
            raw = read_member(archive, members[name])
            with Image.open(io.BytesIO(raw)) as image:
                if image.mode != "L":
                    raise ValueError(f"Unexpected label encoding: {name}")
                target = np.array(image)
            counts = np.bincount(target.ravel(), minlength=256)
            present = np.flatnonzero(counts)
            if not set(present).issubset(labels):
                raise ValueError(f"Unknown source label: {name}")
            param_raw = read_member(archive, members[f"params/{stem}.csv"])
            params = list(csv.DictReader(io.StringIO(param_raw.decode("utf-8-sig"))))
            expected = {"moisture": {0, 1, 2}, "soil": {0, 1, 2},
                        "lighting": {0, 1}, "separability": {0, 1, 2}}
            if len(params) != 1 or set(params[0]) != set(expected):
                raise ValueError(f"Unexpected metadata schema: {stem}")
            params = {key: int(value) for key, value in params[0].items()}
            if any(value not in expected[key] for key, value in params.items()):
                raise ValueError(f"Metadata outside documented range: {stem}")
            for key, value in params.items():
                properties.setdefault(key, Counter())[value] += 1
            sugar_beet = int(counts[7:13].sum())
            session = stem.rsplit("-", 1)[0]
            summary = sessions.setdefault(session, {"images": 0, "beet_present_images": 0,
                                                    "pixels": 0, "beet_pixels": 0})
            summary["images"] += 1
            summary["beet_present_images"] += int(sugar_beet > 0)
            summary["pixels"] += target.size
            summary["beet_pixels"] += sugar_beet
            totals += counts
            dimensions[f"{target.shape[1]}x{target.shape[0]}"] += 1
            rows.append({"id": stem, "session": session, "set": stem[:3],
                         "label_sha256": hashlib.sha256(raw).hexdigest(),
                         "params_sha256": hashlib.sha256(param_raw).hexdigest(),
                         "shape_hw": list(target.shape), "params": params,
                         "label_counts": {int(key): int(counts[key]) for key in present},
                         "beet_present": sugar_beet > 0})
            if index % 1000 == 0:
                print(json.dumps({"audited_masks": index, "total_masks": len(mask_names)}), flush=True)
        licence_names = [name for name in members if PurePosixPath(name).name.upper().startswith("LICEN")]
        licences = {name: {"sha256": hashlib.sha256(read_member(archive, members[name])).hexdigest(),
                           "text": read_member(archive, members[name]).decode("utf-8-sig")}
                    for name in licence_names if members[name].isfile()}
    beet_rows = [row for row in rows if row["beet_present"]]
    mapped = {"soil": int(totals[0]), "official_crop": int(totals[crop_ids].sum()),
              "official_weed": int(totals[weed_ids].sum())}
    mapped["ignored_unmapped_or_vegetation"] = int(totals.sum()) - sum(mapped.values())
    report = {"evidence_kind": "annotation_only_audit_no_model_evaluation",
              "completed_utc": datetime.now(timezone.utc).isoformat(),
              "archive": str(args.archive.resolve()), "archive_bytes": args.archive.stat().st_size,
              "archive_sha256": digest(args.archive), "publisher_checksum_available": False,
              "source_definitions_sha256": digest(args.definitions), "script_sha256": digest(Path(__file__)),
              "images": len(rows), "pixels": int(totals.sum()), "dimensions": dict(dimensions),
              "label_names": {key: value[0] for key, value in labels.items()},
              "label_counts": {int(key): int(totals[key]) for key in np.flatnonzero(totals)},
              "binary_mapping_source_ids": {"soil": [0], "crop": crop_ids, "weed": weed_ids},
              "binary_mapping_counts": mapped, "metadata_distributions": properties,
              "beet_present_candidate": {"images": len(beet_rows),
                                         "sessions": len({row["session"] for row in beet_rows}),
                                         "sets": dict(Counter(row["set"] for row in beet_rows))},
              "sessions": sessions, "licences": licences, "annotations": rows,
              "limitations": ["RGB images have not been downloaded or inspected.",
                               "Label 255 is unspecified vegetation, not soil.",
                               "Beet-present selection is label-conditional and is not an official split.",
                               "Recording sessions do not establish independent sites or seasons.",
                               "No cross-dataset accuracy has been computed."]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("images", "pixels", "dimensions", "archive_sha256",
                                                  "binary_mapping_counts", "beet_present_candidate")}, indent=2))


if __name__ == "__main__":
    main()
