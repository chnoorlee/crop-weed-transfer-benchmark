"""Prepare all Application-Set frames in beet-bearing recording sessions.

Selection uses annotation metadata only. No model is loaded or evaluated.
Only selected image files are retained while upstream tar archives are streamed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
from PIL import Image
import requests

from audit_cropandweed_annotations import digest, read_member, safe_members


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new directory; existing data are not overwritten")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    archive_path = Path(audit["archive"])
    if digest(archive_path) != audit["archive_sha256"]:
        raise ValueError("Annotation archive differs from audited bytes")
    selected_sessions = sorted({row["session"] for row in audit["annotations"]
                                if row["set"] == "ave" and row["beet_present"]})
    selected = [row for row in audit["annotations"] if row["session"] in selected_sessions]
    if not selected or len({row["id"] for row in selected}) != len(selected):
        raise ValueError("Empty or duplicated cohort")
    mapping = np.full(256, 255, dtype=np.uint8)
    mapping[0] = 0
    mapping[audit["binary_mapping_source_ids"]["crop"]] = 1
    mapping[audit["binary_mapping_source_ids"]["weed"]] = 2
    classes = {"0": "soil", "1": "official_crop", "2": "official_weed", "255": "ignored"}
    args.out.mkdir(parents=True)
    (args.out / "images").mkdir()
    (args.out / "semantics").mkdir()
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "selection": "all ave frames in sessions with any source sugar-beet ID 7..12",
                "sessions": selected_sessions, "images": len(selected),
                "beet_absent_images_retained": sum(not row["beet_present"] for row in selected),
                "audit_sha256": digest(args.audit), "annotation_archive_sha256": audit["archive_sha256"],
                "source_mapping_ids": audit["binary_mapping_source_ids"], "classes": classes,
                "mapping_lut": mapping.tolist(), "script_sha256": digest(Path(__file__)),
                "source_annotations": selected,
                "status": "cohort_fixed_before_image_download_and_model_evaluation"}
    write_json(args.out / "cohort.json", manifest)
    expected = {row["id"]: row for row in selected}
    masks = {}
    with tarfile.open(archive_path, "r:") as archive:
        members = safe_members(archive)
        for name, row in expected.items():
            raw = read_member(archive, members[f"labelIds/CropAndWeed/{name}.png"])
            if hashlib.sha256(raw).hexdigest() != row["label_sha256"]:
                raise ValueError("Annotation content differs from audited mask")
            with Image.open(io.BytesIO(raw)) as image:
                target = mapping[np.asarray(image)]
            path = args.out / "semantics" / f"{name}.png"
            Image.fromarray(target).save(path)
            masks[name] = {"sha256": digest(path),
                           "pixel_counts": {str(value): int((target == value).sum()) for value in (0, 1, 2, 255)}}
    downloaded, archives, seen_hashes = {}, [], {}
    prefix = "https://vitro-testing.com/wp-content/uploads/2022/12/"
    for part in range(1, 5):
        if len(downloaded) == len(expected):
            break
        url = f"{prefix}cropandweed_images{part}of4.tar"
        visited = 0
        print(json.dumps({"opening_archive": part, "images_saved": len(downloaded)}), flush=True)
        with requests.get(url, stream=True, timeout=(30, 120), headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            if response.status_code != 200 or response.headers.get("Content-Encoding") not in (None, "identity"):
                raise ValueError("Expected an uncompressed complete HTTP response")
            archives.append({"url": url, "etag": response.headers.get("ETag"),
                             "last_modified": response.headers.get("Last-Modified"),
                             "content_length": response.headers.get("Content-Length"),
                             "whole_archive_checksum_verified": False})
            with tarfile.open(fileobj=response.raw, mode="r|") as archive:
                for member in archive:
                    path = PurePosixPath(member.name)
                    if (path.is_absolute() or ".." in path.parts or "\\" in member.name
                            or ":" in member.name or not (member.isfile() or member.isdir())):
                        raise ValueError(f"Unsafe archive member: {member.name}")
                    if not member.isfile():
                        continue
                    visited += 1
                    if path.suffix.lower() == ".jpg" and path.stem in expected:
                        name = path.stem
                        if name in downloaded or path.parts != ("images", name + ".jpg"):
                            raise ValueError(f"Duplicate or unexpected image: {member.name}")
                        raw = read_member(archive, member)
                        sha = hashlib.sha256(raw).hexdigest()
                        if sha in seen_hashes:
                            raise ValueError(f"Duplicate RGB file content: {name}, {seen_hashes[sha]}")
                        with Image.open(io.BytesIO(raw)) as image:
                            image.load()
                            if list(reversed(image.size)) != expected[name]["shape_hw"] or image.mode != "RGB":
                                raise ValueError(f"Image/annotation geometry or mode mismatch: {name}")
                        with (args.out / "images" / f"{name}.jpg").open("xb") as stream:
                            stream.write(raw)
                        downloaded[name] = {"sha256": sha, "bytes": len(raw), "archive_url": url,
                                            "archive_member": member.name, "mask": masks[name]}
                        seen_hashes[sha] = name
                    if visited % 250 == 0:
                        print(json.dumps({"archive": part, "visited_files": visited,
                                          "images_saved": len(downloaded)}), flush=True)
                    if len(downloaded) == len(expected):
                        break
            archives[-1]["visited_files"] = visited
        write_json(args.out / f"download_part{part}.json", {"archives": archives, "files": downloaded})
    if set(downloaded) != set(expected):
        raise ValueError(f"Missing selected images: {sorted(set(expected) - set(downloaded))}")
    result = {"status": "completed", "evidence_kind": "data_preparation_not_model_evaluation",
              "cohort_sha256": digest(args.out / "cohort.json"), "files": downloaded,
              "archives": archives, "completed_utc": datetime.now(timezone.utc).isoformat()}
    write_json(args.out / "download_complete.json", result)
    print(json.dumps({"status": result["status"], "images": len(downloaded),
                      "retained_rgb_bytes": sum(row["bytes"] for row in downloaded.values()),
                      "cohort_sha256": result["cohort_sha256"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
