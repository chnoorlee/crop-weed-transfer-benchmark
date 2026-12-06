"""Audit the complete official WeedsGalore package without running a model."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image

from cropandweed_transfer_common import digest, now, write_new


ARCHIVE_BYTES = 336_989_804
ARCHIVE_SHA256 = "5d8395c274d990cd8fbfa728445f65c398be2b5d777bd5145eb9ae5ca4d9b68c"
OFFICIAL_REPOSITORY_COMMIT = "0ddf3a77bce282daf9d795de6f6c3d98e7fc9dcc"
OFFICIAL_DATA_URL = "https://doidata.gfz.de/weedsgalore_e_celikkan_2024/weedsgalore-dataset.zip"
OFFICIAL_REPOSITORY = "https://github.com/GFZ/weedsgalore"
ROOT_NAME = "weedsgalore-dataset"
DATES = ("2023-05-25", "2023-05-30", "2023-06-06", "2023-06-15")
BANDS = ("R", "G", "B", "RE", "NIR")
SPLIT_SIZES = {"train": 104, "val": 26, "test": 26}
SPLIT_DATE_COUNTS = {
    "train": {"2023-05-25": 32, "2023-05-30": 32, "2023-06-06": 32, "2023-06-15": 8},
    "val": {"2023-05-25": 8, "2023-05-30": 8, "2023-06-06": 8, "2023-06-15": 2},
    "test": {"2023-05-25": 8, "2023-05-30": 8, "2023-06-06": 8, "2023-06-15": 2},
}
SEMANTIC_COUNTS = {
    "train": {"0": 34_950_932, "1": 915_459, "2": 1_016_336,
              "3": 336_285, "4": 67_903, "5": 153_085},
    "val": {"0": 8_652_608, "1": 266_797, "2": 326_733,
            "3": 39_453, "4": 35_404, "5": 39_005},
    "test": {"0": 8_676_179, "1": 186_585, "2": 332_960,
             "3": 102_272, "4": 9_548, "5": 52_456},
}
BAND_RANGES = {
    "R": [4_736, 65_216], "G": [4_672, 65_216], "B": [4_864, 65_344],
    "RE": [5_184, 65_280], "NIR": [5_376, 65_280],
}
AUXILIARY_FILE = "2023-05-25/semantics/2023-05-25_0750.png.aux.xml"


def stream_sha256(stream):
    value = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        value.update(chunk)
    return value.hexdigest()


def decoded_identity(array):
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "decoded_sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def read_split(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or any(not line or line != line.strip() for line in lines):
        raise ValueError(f"Malformed split file: {path}")
    return lines


def load_png(path, shape, dtype):
    with Image.open(path) as image:
        image.load()
        array = np.asarray(image)
        mode = image.mode
    if array.shape != shape or array.dtype != np.dtype(dtype):
        raise ValueError(f"Unexpected PNG geometry or dtype: {path}")
    return array, mode


def map_semantics(labels):
    if labels.shape != (600, 600) or labels.dtype != np.uint8:
        raise ValueError("Expected native 600 x 600 uint8 semantics")
    if not np.isin(labels, np.arange(6, dtype=np.uint8)).all():
        raise ValueError("Unexpected WeedsGalore semantic ID")
    mapped = labels.copy()
    mapped[mapped > 1] = 2
    return mapped


def expected_sample_files(identity):
    date = identity[:10]
    files = [f"{date}/images/{identity}_{band}.png" for band in BANDS]
    files += [f"{date}/instances/{identity}.png", f"{date}/semantics/{identity}.png"]
    return files


def verify_release_inventory(archive, root, identities):
    with zipfile.ZipFile(archive) as zipped:
        infos = [info for info in zipped.infolist() if not info.is_dir()]
        members = {}
        for info in infos:
            prefix = ROOT_NAME + "/"
            if not info.filename.startswith(prefix):
                raise ValueError("Archive member leaves the expected package root")
            relative = info.filename[len(prefix):]
            if not relative or relative in members or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError("Duplicate or unsafe archive member")
            members[relative] = info
        extracted = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
        if set(members) != set(extracted):
            raise ValueError("Extracted file inventory differs from the official ZIP")
        required = {"LICENSE.txt", *(f"splits/{split}.txt" for split in SPLIT_SIZES), AUXILIARY_FILE}
        for identity in identities:
            required.update(expected_sample_files(identity))
        if set(members) != required or len(members) != 1097:
            raise ValueError("Unexpected complete release inventory")
        rows = []
        for index, relative in enumerate(sorted(members)):
            info, path = members[relative], extracted[relative]
            if info.file_size != path.stat().st_size:
                raise ValueError(f"Extracted byte count changed: {relative}")
            with zipped.open(info) as stream:
                archive_hash = stream_sha256(stream)
            extracted_hash = digest(path)
            if archive_hash != extracted_hash:
                raise ValueError(f"Extracted bytes differ from ZIP: {relative}")
            rows.append({"path": relative, "bytes": info.file_size, "sha256": archive_hash})
            if (index + 1) % 200 == 0:
                print(f"Verified package files: {index + 1}/1097", flush=True)
    return rows


def audit_samples(root, splits):
    records, semantic = [], {split: Counter() for split in splits}
    ranges = {band: [np.iinfo(np.uint16).max, 0] for band in BANDS}
    identities = []
    for split, names in splits.items():
        for identity in names:
            date = identity[:10]
            if date not in DATES or not identity.startswith(date + "_"):
                raise ValueError(f"Unexpected sample identity: {identity}")
            files, arrays = {}, {}
            for band in BANDS:
                relative = f"{date}/images/{identity}_{band}.png"
                path = root / relative
                array, mode = load_png(path, (600, 600), np.uint16)
                if mode != "I;16":
                    raise ValueError(f"Unexpected 16-bit PNG mode: {relative}")
                files[band] = {"path": relative, "bytes": path.stat().st_size, "sha256": digest(path)}
                arrays[band] = array
                ranges[band][0] = min(ranges[band][0], int(array.min()))
                ranges[band][1] = max(ranges[band][1], int(array.max()))
            semantic_relative = f"{date}/semantics/{identity}.png"
            labels, mode = load_png(root / semantic_relative, (600, 600), np.uint8)
            if mode != "L":
                raise ValueError(f"Unexpected semantic PNG mode: {semantic_relative}")
            mapped = map_semantics(labels)
            instance_relative = f"{date}/instances/{identity}.png"
            instances, instance_mode = load_png(root / instance_relative, (600, 600), np.uint8)
            if instance_mode != "L":
                raise ValueError(f"Unexpected instance PNG mode: {instance_relative}")
            counts = {str(value): int((labels == value).sum()) for value in range(6)}
            semantic[split].update({key: value for key, value in counts.items()})
            rgb = np.stack([arrays[band] for band in ("R", "G", "B")], axis=-1)
            rgb_identity, target_identity = decoded_identity(rgb), decoded_identity(mapped)
            identities.append(rgb_identity["decoded_sha256"])
            files["semantics"] = {"path": semantic_relative, "bytes": (root / semantic_relative).stat().st_size,
                                  "sha256": digest(root / semantic_relative)}
            files["instances"] = {"path": instance_relative, "bytes": (root / instance_relative).stat().st_size,
                                  "sha256": digest(root / instance_relative)}
            records.append({"id": identity, "split": split, "date": date, "files": files,
                            "semantic_counts": counts,
                            "mapped_counts": {str(value): int((mapped == value).sum()) for value in range(3)},
                            "rgb_identity": rgb_identity, "target_identity": target_identity,
                            "instance_identity": decoded_identity(instances)})
            if len(records) % 25 == 0:
                print(f"Decoded samples: {len(records)}/156", flush=True)
    if len(records) != 156 or len(set(identities)) != 156:
        raise ValueError("Missing, duplicated or exact-decoded-duplicate RGB sample")
    if {split: dict(counts) for split, counts in semantic.items()} != SEMANTIC_COUNTS:
        raise ValueError("Six-class semantic support differs from the audited package")
    if ranges != BAND_RANGES:
        raise ValueError("Global band range differs from the audited package")
    return records, ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Preserve an existing WeedsGalore audit")
    archive, root, protocol = args.archive.resolve(), args.root.resolve(), args.protocol.resolve()
    if archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Official WeedsGalore archive identity changed")
    if root.name != ROOT_NAME or not protocol.is_file():
        raise ValueError("Unexpected extracted root or missing frozen protocol")
    splits = {split: read_split(root / f"splits/{split}.txt") for split in SPLIT_SIZES}
    if ({split: len(names) for split, names in splits.items()} != SPLIT_SIZES
            or len({name for names in splits.values() for name in names}) != 156):
        raise ValueError("Official splits are incomplete, duplicated or overlapping")
    if {split: dict(Counter(name[:10] for name in names)) for split, names in splits.items()} != SPLIT_DATE_COUNTS:
        raise ValueError("Official split/date support changed")
    identities = [name for split in ("train", "val", "test") for name in splits[split]]
    release_files = verify_release_inventory(archive, root, identities)
    records, ranges = audit_samples(root, splits)
    args.out.mkdir(parents=True, exist_ok=False)
    source_archive = args.out / "source_archive"
    source_archive.mkdir()
    shutil.copyfile(Path(__file__), source_archive / Path(__file__).name)
    shutil.copyfile(protocol, args.out / protocol.name)
    manifest = {"dataset": "WeedsGalore", "archive_sha256": ARCHIVE_SHA256,
                "repository_commit": OFFICIAL_REPOSITORY_COMMIT,
                "split_order": splits, "samples": records, "release_files": release_files}
    write_new(args.out / "manifest.json", manifest)
    mapped = {split: {"0": counts["0"], "1": counts["1"],
                      "2": sum(counts[str(value)] for value in range(2, 6))}
              for split, counts in SEMANTIC_COUNTS.items()}
    write_new(args.out / "receipt.json", {
        "status": "passed_data_audit", "created_utc": now(), "archive": str(archive),
        "archive_bytes": ARCHIVE_BYTES, "archive_sha256": ARCHIVE_SHA256,
        "extracted_root": str(root), "official_data_url": OFFICIAL_DATA_URL,
        "official_repository": OFFICIAL_REPOSITORY,
        "official_repository_commit": OFFICIAL_REPOSITORY_COMMIT,
        "license": "CC BY 4.0", "samples": 156, "split_sizes": SPLIT_SIZES,
        "split_date_counts": SPLIT_DATE_COUNTS, "semantic_counts": SEMANTIC_COUNTS,
        "mapped_counts": mapped, "band_ranges_uint16": ranges,
        "test_pixels": 26 * 600 * 600, "release_files": len(release_files),
        "manifest_sha256": digest(args.out / "manifest.json"),
        "protocol_sha256": digest(protocol),
        "source_sha256": {Path(__file__).name: digest(source_archive / Path(__file__).name)},
        "predictions_generated": False, "accuracy_measured": False,
        "limitations": ["Decoded whole-array identity does not detect transformed or cropped overlap.",
                        "Label inspection and class counts precede inference; this is not external preregistration."]})
    print("passed_data_audit: 1097 files, 156 samples, 26 test images; no model inference", flush=True)


if __name__ == "__main__":
    main()
