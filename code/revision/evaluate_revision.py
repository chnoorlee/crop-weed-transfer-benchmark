"""Evaluate revision checkpoints zero-shot on the four external cohorts.

The preprocessing, native-grid scoring and ignore handling match the verified
transfer scripts. This runner exists because the revision arms (feature KD and
DeepLab-teacher KD) were not part of the frozen five-recipe gate.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))
sys.path.insert(0, str(ROOT / "code" / "revision"))
from train_revision import build_deeplab, build_student, forward_logits  # noqa: E402

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
INPUT_HW = {"cropandweed": (288, 512), "weedmap": (384, 512),
            "weedsgalore": (512, 512), "acre": (270, 512)}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_from_run(run):
    config = read_json(run / "config.json")
    arm = config["arm"]
    if arm == "teacher_deeplab":
        model = build_deeplab(pretrained=False)
    else:
        model = build_student(pretrained=False)
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    if saved.get("epoch") != config["epochs"]:
        raise ValueError("Not the final recorded checkpoint")
    return model.cuda().eval(), config


def predict(model, image, input_hw):
    tensor = TF.normalize(TF.to_tensor(image), MEAN, STD).unsqueeze(0).cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        logits = forward_logits(model, tensor)
    return logits


def metrics(confusion):
    intersection = np.diag(confusion).astype(np.float64)
    union = confusion.sum(0) + confusion.sum(1) - intersection
    iou = np.divide(intersection, union, out=np.zeros(3), where=union > 0)
    return {"confusion_matrix": confusion.tolist(),
            "valid_pixels": int(confusion.sum()),
            "per_class_IoU_percent": (iou * 100).tolist(),
            "mIoU_percent": float(iou.mean() * 100)}


def add(store, key, confusion):
    entry = store.setdefault(key, np.zeros((3, 3), dtype=np.int64))
    entry += confusion


def cropandweed(model, out):
    from cropandweed_transfer_common import label_confusion, load_data
    root = ROOT / "data/CropAndWeedTransfer-v1"
    rows, _ = load_data(root, ROOT / "results/real/cropandweed_transfer_data_v1/verification.json")
    total = np.zeros((3, 3), dtype=np.int64)
    sessions, per_image = {}, []
    for index, row in enumerate(rows, 1):
        name = row["id"]
        with Image.open(root / "images" / (name + ".jpg")) as image:
            if image.mode != "RGB" or image.size != (1920, 1088):
                raise ValueError("Unexpected CropAndWeed image")
            image = image.copy()
        target = np.asarray(Image.open(root / "semantics" / (name + ".png")))
        resized = TF.resize(image, list(INPUT_HW["cropandweed"]), antialias=True)
        logits = predict(model, resized, INPUT_HW["cropandweed"])
        prediction = F.interpolate(logits.float(), (1088, 1920), mode="bilinear",
                                   align_corners=False).argmax(1)[0].cpu().numpy()
        current = label_confusion(prediction.astype(np.uint8), target)
        total += current
        add(sessions, row["session"], current)
        per_image.append({"id": name, "session": row["session"],
                          "confusion_matrix": current.tolist()})
        if index % 100 == 0:
            print(f"cropandweed {index}/{len(rows)}", flush=True)
    return metrics(total), sessions, per_image


def weedmap(model, out, *, archive_path=None):
    from weedmap_transfer_common import iter_frames, load_audit
    archive, manifest = load_audit(
        ROOT / "results/diagnostics/weedmap_tiles_v2",
        ROOT / "results/diagnostics/weedmap_label_semantics_v1/annotation_check.json",
        archive_path=archive_path)
    cohort = read_json(ROOT / "results/real/weedmap_transfer_data_v1/cohort.json")
    included = {row["id"]: row["included"] for row in cohort["frames"]}
    total = np.zeros((3, 3), dtype=np.int64)
    groups, per_image = {}, []
    used = 0
    for row, rgb, target in iter_frames(archive, manifest):
        if not included[row["id"]]:
            continue
        image = Image.fromarray(rgb)
        resized = TF.resize(image, list(INPUT_HW["weedmap"]), antialias=True)
        logits = predict(model, resized, INPUT_HW["weedmap"])
        prediction = F.interpolate(logits.float(), (360, 480), mode="bilinear",
                                   align_corners=False).argmax(1)[0].cpu().numpy()
        valid = target != 255
        encoded = 3 * target[valid].astype(np.int64) + prediction[valid]
        current = np.bincount(encoded, minlength=9).reshape(3, 3)
        total += current
        add(groups, row["collection"], current)
        per_image.append({"id": row["id"], "collection": row["collection"],
                          "confusion_matrix": current.tolist()})
        used += 1
        if used % 100 == 0:
            print(f"weedmap {used}/557", flush=True)
    return metrics(total), groups, per_image


def weedsgalore(model, out):
    from weedsgalore_transfer_common import iter_samples, validate_manifest
    audit = ROOT / "results/diagnostics/weedsgalore_audit_v1"
    manifest = read_json(audit / "manifest.json")
    validate_manifest(manifest)
    root = ROOT / "data/WeedsGalore/weedsgalore-dataset"
    total = np.zeros((3, 3), dtype=np.int64)
    groups, per_image = {}, []
    for row, rgb, target in iter_samples(root, manifest, split="test", full=False):
        stack = rgb.astype(np.float32) / 65535.0
        tensor = torch.from_numpy(stack).permute(2, 0, 1)
        tensor = TF.resize(tensor, list(INPUT_HW["weedsgalore"]), antialias=True)
        tensor = TF.normalize(tensor, MEAN, STD).unsqueeze(0).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            logits = forward_logits(model, tensor)
        prediction = F.interpolate(logits.float(), (600, 600), mode="bilinear",
                                   align_corners=False).argmax(1)[0].cpu().numpy()
        valid = target != 255
        encoded = 3 * target[valid].astype(np.int64) + prediction[valid]
        current = np.bincount(encoded, minlength=9).reshape(3, 3)
        total += current
        add(groups, row["date"], current)
        per_image.append({"id": row["id"], "date": row["date"],
                          "confusion_matrix": current.tolist()})
    return metrics(total), groups, per_image


def acre(model, out):
    from run_acre_source_only import (acre_input_tensor, byte_digest, load_target,
                                      native_prediction, source_image_member,
                                      validate_dataset)
    data = validate_dataset(ROOT)
    total = np.zeros((3, 3), dtype=np.int64)
    groups, per_image = {}, []
    import zipfile
    from io import BytesIO
    with zipfile.ZipFile(data["archive"]) as zipped, torch.inference_mode():
        members = {row.filename: row for row in zipped.infolist() if not row.is_dir()}
        for index, item in enumerate(data["records"], 1):
            member = source_image_member(item)
            if member not in members:
                raise ValueError("Missing ACRE source image")
            raw = zipped.read(members[member])
            if byte_digest(raw) != item["source_image_sha256"]:
                raise ValueError("ACRE source image bytes changed")
            with Image.open(BytesIO(raw)) as image:
                image.load()
                rgb = image.convert("RGB")
            target = load_target(data["semantic_root"], item)
            tensor = acre_input_tensor(rgb).unsqueeze(0).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = forward_logits(model, tensor)
            prediction = native_prediction(logits)
            valid = target != 255
            encoded = 3 * target[valid].astype(np.int64) + prediction[valid]
            current = np.bincount(encoded, minlength=9).reshape(3, 3)
            total += current
            add(groups, item["batch"], current)
            per_image.append({"id": item["id"], "batch": item["batch"],
                              "confusion_matrix": current.tolist()})
            if index % 100 == 0:
                print(f"acre {index}/{len(data['records'])}", flush=True)
    return metrics(total), groups, per_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cohort", choices=list(INPUT_HW), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh output directory")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, config = build_from_run(args.run)
    args.out.mkdir(parents=True)
    result, groups, per_image = {
        "cropandweed": cropandweed, "weedmap": weedmap,
        "weedsgalore": weedsgalore, "acre": acre,
    }[args.cohort](model, args.out)
    payload = {
        "status": "completed",
        "evidence_kind": "revision_external_evaluation",
        "run": str(args.run.resolve()),
        "arm": config["arm"],
        "seed": config["seed"],
        "cohort": args.cohort,
        "checkpoint_sha256": digest(args.run / "last.pt"),
        "config_sha256": digest(args.run / "config.json"),
        "metrics": result,
        "per_group": {key: metrics(np.asarray(value)) for key, value in sorted(groups.items())},
        "per_image": per_image,
    }
    (args.out / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
