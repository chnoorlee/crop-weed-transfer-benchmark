"""Public, disjoint agricultural splits with explicit label conventions."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import yaml


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def cwfid_color_audit(root):
    """Verify color meaning against the author's typed polygon annotations."""
    counts = {"crop": np.zeros(2, dtype=np.int64), "weed": np.zeros(2, dtype=np.int64)}
    for path in sorted((Path(root) / "annotations").glob("*.yaml")):
        annotation = yaml.safe_load(path.read_text(encoding="utf-8"))
        rgb = np.asarray(Image.open(path.with_suffix(".png")).convert("RGB"))
        for item in annotation["annotation"]:
            mask = Image.new("1", (rgb.shape[1], rgb.shape[0]))
            points = list(zip(np.atleast_1d(item["points"]["x"]), np.atleast_1d(item["points"]["y"])))
            if len(points) < 3:
                continue
            ImageDraw.Draw(mask).polygon(points, fill=1)
            pixels = rgb[np.asarray(mask, dtype=bool)]
            counts[item["type"]] += [np.all(pixels == [0, 255, 0], axis=1).sum(),
                                     np.all(pixels == [255, 0, 0], axis=1).sum()]
    if counts["crop"][0] <= counts["crop"][1] or counts["weed"][1] <= counts["weed"][0]:
        raise ValueError(f"CWFID color interpretation not verified: {counts}")
    return {key: value.tolist() for key, value in counts.items()}


def public_splits(root, dataset):
    root = Path(root)
    if dataset == "cwfid":
        original = yaml.safe_load((root / "train_test_split.yaml").read_text())
        overlap = sorted(set(original["train"]) & set(original["test"]))
        # The upstream file lists image 028 in both sets. Retain it in train only.
        split_ids = {"train": sorted(original["train"]),
                     "test": sorted(set(original["test"]) - set(original["train"]))}
        pairs = {split: [(root / "images" / f"{i:03d}_image.png",
                          root / "annotations" / f"{i:03d}_annotation.png") for i in ids]
                 for split, ids in split_ids.items()}
        metadata = {"source_url": "https://github.com/cwfid/dataset",
                    "license": "non-commercial research only; see upstream README",
                    "upstream_split_overlap_removed_from_test": overlap,
                    "color_audit_green_red_counts": cwfid_color_audit(root)}
    else:
        source = json.loads((root / "source.json").read_text())
        if source["md5"] != "5168bba762053725890478432cdbdb1d":
            raise ValueError("Official PhenoBench archive has not been verified")
        pairs = {split: [(path, root / split / "semantics" / path.name)
                         for path in sorted((root / split / "images").glob("*.png"))]
                 for split in ("train", "val")}
        if len(pairs["train"]) != 1407 or len(pairs["val"]) != 772:
            raise ValueError("PhenoBench split incomplete")
        metadata = source
    manifest = {"dataset": dataset, "source": metadata,
                "classes": ["background", "crop", "weed"], "splits": {}}
    image_hashes = {}
    for split, samples in pairs.items():
        if not samples:
            raise ValueError(f"Empty {split} split")
        records = []
        for image, label in samples:
            digest = sha256(image)
            if digest in image_hashes:
                raise ValueError(f"Duplicate image content: {image}, {image_hashes[digest]}")
            image_hashes[digest] = str(image)
            records.append({"image": image.relative_to(root).as_posix(),
                            "label": label.relative_to(root).as_posix(),
                            "image_sha256": digest, "label_sha256": sha256(label)})
        manifest["splits"][split] = records
    return pairs, manifest


class PublicAgriculture(Dataset):
    def __init__(self, pairs, dataset, train, long_side=512):
        self.pairs, self.dataset, self.train = pairs, dataset, train
        self.long_side = long_side

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, label_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        raw = np.asarray(Image.open(label_path))
        if self.dataset == "cwfid":
            valid = (raw == 0).all(-1) | (raw == [0, 255, 0]).all(-1) | (raw == [255, 0, 0]).all(-1)
            if not valid.all():
                raise ValueError(f"Undeclared annotation color: {label_path}")
            mask = np.zeros(raw.shape[:2], dtype=np.uint8)
            mask[(raw == [0, 255, 0]).all(-1)] = 1
            mask[(raw == [255, 0, 0]).all(-1)] = 2
        else:
            if not np.isin(raw, [0, 1, 2, 3, 4]).all():
                raise ValueError(f"Undeclared PhenoBench label: {label_path}")
            mask = raw.astype(np.uint8)
            mask[mask == 3] = 1
            mask[mask == 4] = 2
        width, height = image.size
        size = (max(32, round(height / max(width, height) * self.long_side / 32) * 32),
                max(32, round(width / max(width, height) * self.long_side / 32) * 32))
        image = TF.resize(image, list(size), antialias=True)
        if self.train:
            mask = np.array(Image.fromarray(mask).resize((size[1], size[0]), Image.Resampling.NEAREST))
            if random.random() < 0.5:
                image, mask = TF.hflip(image), np.fliplr(mask)
            if random.random() < 0.5:
                image, mask = TF.vflip(image), np.flipud(mask)
        tensor = TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return {"image": tensor, "mask": torch.from_numpy(mask.copy()).long(), "name": image_path.stem}
