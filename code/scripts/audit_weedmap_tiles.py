"""Download verified WeedMap tiles and audit RedEdge RGB/label/mask correspondence.

No models are loaded. Original indexed labels are preserved; the disagreement
between README and the stitching script about label 10000 is reported explicitly.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import time
from urllib.request import Request, urlopen
import zipfile

import numpy as np
from PIL import Image


SIZE = 2294199316
MD5 = "080e6ef875c2ce8f0dcb179e64dd6889"
UUID = "3f3f5565-f89c-4dbf-b074-b695fc8121d5"
BASE = "https://www.research-collection.ethz.ch/server/api/core/bitstreams/"
COLLECTIONS = {"000": 221, "001": 176, "002": 252, "003": 204, "004": 117}


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def source_record(metadata):
    listing = json.loads(Path(metadata).read_text(encoding="utf-8"))
    matches = [row for row in listing["_embedded"]["bitstreams"] if row["name"] == "Tiles.zip"]
    if len(matches) != 1:
        raise ValueError("Ambiguous or missing Tiles.zip metadata")
    row = matches[0]
    if (row["uuid"] != UUID or row["sizeBytes"] != SIZE or row["checkSum"] != {
            "checkSumAlgorithm": "MD5", "value": MD5}):
        raise ValueError("Official release metadata changed")
    if row["_links"]["content"]["href"] != BASE + UUID + "/content":
        raise ValueError("Unexpected archive URL")
    return row


def validate_range(status, headers, start, size):
    if start == 0 and status == 200:
        expected = size
    elif status == 206 and headers.get("Content-Range") == f"bytes {start}-{size - 1}/{size}":
        expected = size - start
    else:
        raise ValueError("Server did not honor the requested archive range")
    length = headers.get("Content-Length")
    if length is not None and int(length) != expected:
        raise ValueError("Unexpected HTTP response length")


def download(archive, row):
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        for attempt in range(6):
            start = partial.stat().st_size if partial.exists() else 0
            if start > SIZE:
                raise ValueError("Oversized partial archive; preserve it for inspection")
            if start == SIZE:
                break
            if shutil.disk_usage(archive.parent).free < SIZE - start + 2 * 1024 ** 3:
                raise ValueError("Insufficient disk space for archive and reserve")
            request = Request(row["_links"]["content"]["href"], headers={
                "User-Agent": "SegField-research-data-audit/1.0",
                "Range": f"bytes={start}-{SIZE - 1}", "Accept-Encoding": "identity"})
            try:
                with urlopen(request, timeout=60) as response:
                    validate_range(response.status, response.headers, start, SIZE)
                    received = start
                    progress = start
                    with partial.open("ab") as handle:
                        while block := response.read(1024 * 1024):
                            if received + len(block) > SIZE:
                                raise ValueError("Oversized archive response")
                            handle.write(block)
                            received += len(block)
                            if received - progress >= 64 * 1024 ** 2:
                                print(json.dumps({"downloaded_bytes": received, "total_bytes": SIZE}), flush=True)
                                progress = received
                if received != SIZE:
                    raise OSError("Incomplete archive response")
                break
            except (OSError, TimeoutError) as error:
                print(json.dumps({"attempt": attempt + 1, "error": str(error)}), flush=True)
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 16))
        if partial.stat().st_size != SIZE or digest(partial, "md5") != MD5:
            raise ValueError("Downloaded archive fails publisher size/MD5 verification")
        partial.rename(archive)
    if archive.stat().st_size != SIZE or digest(archive, "md5") != MD5:
        raise ValueError("Existing archive fails publisher size/MD5 verification")
    return {"path": str(archive.resolve()), "bytes": SIZE, "publisher_md5": MD5,
            "sha256": digest(archive), "url": row["_links"]["content"]["href"]}


def inventory(zipped, allowed_large=()):
    members, folded = {}, set()
    for member in zipped.infolist():
        path = PurePosixPath(member.filename)
        if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                or ":" in member.filename or stat.S_ISLNK(member.external_attr >> 16)):
            raise ValueError(f"Unsafe archive member: {member.filename}")
        key = member.filename.casefold()
        if key in folded:
            raise ValueError(f"Duplicate archive member: {member.filename}")
        folded.add(key)
        if member.is_dir():
            continue
        if member.file_size > 32 * 1024 ** 2 and member.filename not in allowed_large:
            raise ValueError(f"Unexpectedly large tile: {member.filename}")
        if member.file_size > 1024 ** 3:
            raise ValueError(f"Unexpectedly large nested archive: {member.filename}")
        members[member.filename] = member
    return members


@contextmanager
def collection_archive(outer, collection):
    name = f"Tiles/RedEdge/{collection}.zip"
    raw = outer.read(name)
    record = {"member": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    with zipfile.ZipFile(io.BytesIO(raw)) as nested:
        yield nested, inventory(nested), record


def normalize_empty_annotations(labels, color):
    # The release writes all-zero placeholders as 8-bit grayscale PNGs.
    if labels.dtype == np.uint8 and np.any(labels):
        raise ValueError("Nonempty indexed labels must preserve 16-bit values")
    if color.ndim == 2 and not np.any(color):
        color = np.repeat(color[..., None], 3, axis=-1)
    return labels, color


def load_png(zipped, members, name):
    raw = zipped.read(members[name])
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "PNG":
            raise ValueError(f"Expected PNG: {name}")
        array = np.asarray(image).copy()
        mode = image.mode
    return array, {"member": name, "bytes": len(raw),
                   "sha256": hashlib.sha256(raw).hexdigest(), "mode": mode,
                   "decoded_sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def inspect_arrays(rgb, labels, mask, color):
    labels, color = normalize_empty_annotations(labels, color)
    if rgb.shape != (360, 480, 3) or rgb.dtype != np.uint8:
        raise ValueError("Unexpected RGB geometry or dtype")
    if labels.shape != rgb.shape[:2] or labels.dtype.kind not in "ui":
        raise ValueError("Indexed labels must preserve 16-bit values")
    if mask.shape != labels.shape or color.shape != rgb.shape:
        raise ValueError("Label/mask/color geometry mismatch")
    if not set(np.unique(labels).tolist()) <= {0, 1, 2, 10000}:
        raise ValueError("Unexpected indexed label ID")
    mask_ids = set(np.unique(mask).tolist())
    if not (mask_ids <= {0, 1} or mask_ids <= {0, 255}):
        raise ValueError("Mask must be binary")
    nonzero = mask != 0
    uncertain = labels == 10000
    colors, counts = np.unique(color[uncertain], axis=0, return_counts=True)
    return {
        "pixels": int(labels.size), "mask_nonzero": int(nonzero.sum()),
        "mask_zero": int((~nonzero).sum()),
        "mask_nonzero_label_counts": {str(c): int(((labels == c) & nonzero).sum()) for c in (0, 1, 2, 10000)},
        "raw_label_counts": {str(c): int((labels == c).sum()) for c in (0, 1, 2, 10000)},
        "label_10000_color_counts": {','.join(map(str, c)): int(n) for c, n in zip(colors, counts)},
        "mask_ids": sorted(mask_ids), "all_mask_zero": not bool(nonzero.any()),
    }


def audit_archive(archive, out):
    frames, counts = [], Counter()
    duplicate_rgb = defaultdict(list)
    totals = Counter()
    containers = {}
    with zipfile.ZipFile(archive) as outer:
        allowed = {"Tiles/RedEdge.zip", "Tiles/Sequoia.zip"}
        allowed.update(f"Tiles/RedEdge/{c}.zip" for c in COLLECTIONS)
        allowed.update(f"Tiles/Sequoia/{c}.zip" for c in ("005", "006", "007"))
        outer_members = inventory(outer, allowed)
        for collection in COLLECTIONS:
            with collection_archive(outer, collection) as (zipped, members, container):
                containers[collection] = container
                selected = []
                pattern = re.compile(rf"{collection}/tile/RGB/frame(\d{{4}})\.png")
                for name in sorted(members):
                    match = pattern.fullmatch(name)
                    if match:
                        selected.append((match.group(1), name))
                if len(selected) != COLLECTIONS[collection]:
                    raise ValueError(f"Unexpected RGB count in collection {collection}")
                expected_paths = set()
                for frame, rgb_name in selected:
                    prefix = collection
                    names = {"rgb": rgb_name, "labels": f"{prefix}/groundtruth/{collection}_frame{frame}_GroundTruth_iMap.png",
                             "mask": f"{prefix}/mask/frame{frame}.png",
                             "color": f"{prefix}/groundtruth/{collection}_frame{frame}_GroundTruth_color.png"}
                    if not set(names.values()) <= members.keys():
                        raise ValueError(f"Missing paired files for {collection}/{frame}")
                    expected_paths.update(names[k] for k in ("labels", "mask", "color"))
                    decoded = {kind: load_png(zipped, members, name) for kind, name in names.items()}
                    stats = inspect_arrays(*(decoded[k][0] for k in ("rgb", "labels", "mask", "color")))
                    identity = collection + "/" + frame
                    duplicate_rgb[decoded["rgb"][1]["decoded_sha256"]].append(identity)
                    frames.append({"id": identity, "collection": collection, "frame": frame,
                                   "files": {k: v[1] for k, v in decoded.items()}, **stats})
                    counts[collection] += 1
                    for key in ("pixels", "mask_nonzero", "mask_zero", "all_mask_zero"):
                        totals[key] += stats[key]
                    if len(frames) % 100 == 0:
                        print(json.dumps({"audited_rgb_frames": len(frames)}), flush=True)
                paired = re.compile(rf"{collection}/(mask/frame\d{{4}}\.png|groundtruth/{collection}_frame\d{{4}}_GroundTruth_(iMap|color)\.png)")
                if {n for n in members if paired.fullmatch(n)} != expected_paths:
                    raise ValueError("Orphan or unexpected paired annotation files")
        if dict(counts) != COLLECTIONS:
            raise ValueError(f"RGB frame counts differ from documented grids: {dict(counts)}")
        for collection, count in COLLECTIONS.items():
            observed = {f["frame"] for f in frames if f["collection"] == collection}
            if observed != {f"{i:04d}" for i in range(count)}:
                raise ValueError("Noncontiguous frame IDs")
    manifest = {"dataset": "WeedMap RedEdge RGB", "frames": frames, "containers": containers,
                "selection": "All RGB frames from collections 000 through 004; no model-score filtering"}
    write_json(out / "manifest.json", manifest)
    return {"archive_file_members": len(outer_members), "rgb_frames": len(frames), "collection_frames": dict(counts),
            "totals": dict(totals), "manifest_sha256": digest(out / "manifest.json"),
            "duplicate_decoded_rgb_groups": [ids for ids in duplicate_rgb.values() if len(ids) > 1],
            "raw_label_counts": {str(c): sum(f["raw_label_counts"][str(c)] for f in frames) for c in (0, 1, 2, 10000)},
            "label_10000_color_counts": dict(sum((Counter(f["label_10000_color_counts"]) for f in frames), Counter())),
            "archive_layout": "Read five collection ZIPs; do not double-count expanded 000 or aggregate ZIPs."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Audit output already exists")
    row = source_record(args.metadata)
    archive_record = download(args.archive, row)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / Path(__file__).name)
    shutil.copyfile(args.metadata, args.out / "bitstreams.json")
    write_json(args.out / "archive_verified.json", archive_record)
    result = audit_archive(args.archive, args.out)
    receipt = {"status": "passed_data_audit", "utc": datetime.now(timezone.utc).isoformat(),
               "archive": archive_record, "metadata_sha256": digest(args.metadata),
               "source_sha256": digest(__file__), **result,
               "predictions_generated": False, "accuracy_measured": False,
               "label_policy_status": "README calls 10000 non-class; MATLAB stitching maps it to crop. "
                                      "Counts are audited without deciding a model evaluation policy.",
               "limitations": ["Tiles within a collection share an orthomosaic and are not independent sites.",
                               "Duplicate audit compares exact decoded RGB within this release only.",
                               "Data audit does not establish geographic independence from training data."]}
    write_json(args.out / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
