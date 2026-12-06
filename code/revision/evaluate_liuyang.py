"""Evaluate the frozen 24-run matrix zero-shot on the Liuyang tobacco cohort."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "revision"))
import cea_matched_campaign as camp
from cea_matched_campaign import MODELS, SEEDS, EPOCHS, STEPS, RUNS
from model.cropdistill import SegFieldStudent
from run_horizon_campaign import read_json, sha256, write_json
from summarize_horizon import outcomes
from train_revision import forward_logits

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
INPUT_HW = (384, 512)
NATIVE_HW = (1008, 1344)
T_CRITICAL_DF7 = 2.3646242515927844
OUTCOMES = ("mIoU_percent", "weed_miss_percent", "crop_to_weed_percent")


def interval(values):
    """Return the registered paired-seed mean and 95% Student-t interval."""
    if len(values) != len(SEEDS) or any(not math.isfinite(v) for v in values):
        raise ValueError("Expected eight finite paired seed values")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = T_CRITICAL_DF7 * sd / math.sqrt(len(SEEDS))
    return {"mean": mean, "sd": sd, "ci95_low": mean - half,
            "ci95_high": mean + half, "values": list(values)}


def load_checkpoint(run):
    """Load a registered terminal checkpoint into a three-class student."""
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    config = read_json(run / "config.json")
    if saved.get("epoch") != EPOCHS or saved.get("global_step") != STEPS:
        raise ValueError(f"Not the registered terminal checkpoint: {run}")
    if saved.get("config") != config or saved.get("history") != read_json(run / "training.json"):
        raise ValueError(f"Checkpoint history/config differs: {run}")
    model = SegFieldStudent(num_classes=3, pretrained=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.cuda().eval()


def read_manifest(path):
    """Read the frozen 138-patch test manifest and its date/group fields."""
    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 138:
        raise ValueError(f"Expected 138 test rows, found {len(rows)}")
    return rows


def metrics_from_confusion(confusion):
    """Compute the registered outcomes with an explicit confusion-derived mIoU."""
    array = np.asarray(confusion, dtype=np.int64)
    support = array.sum(axis=1)
    iou = [100 * array[i, i] / (support[i] + array[:, i].sum() - array[i, i])
           for i in range(3)]
    return outcomes({"confusion_matrix": array.tolist(),
                     "valid_pixels": int(array.sum()),
                     "mIoU_percent": float(np.mean(iou))})


def evaluate_run(model, rows, data_root):
    """Predict one checkpoint on all test patches and verify mask counts."""
    total = np.zeros((3, 3), dtype=np.int64)
    per_image = []
    by_stage = {}
    for row in rows:
        image_path = data_root / row["image_path"]
        mask_path = data_root / row["mask_path"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            resized = TF.resize(image, list(INPUT_HW), antialias=True)
        tensor = TF.normalize(TF.to_tensor(resized), MEAN, STD).unsqueeze(0).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            logits = forward_logits(model, tensor)
        prediction = F.interpolate(logits.float(), NATIVE_HW, mode="bilinear",
                                   align_corners=False).argmax(1)[0].cpu().numpy()
        target = np.asarray(Image.open(mask_path))
        if target.shape != NATIVE_HW:
            raise ValueError(f"Unexpected mask shape: {mask_path}")
        counts = {value: int((target == value).sum()) for value in (0, 1, 2, 255)}
        if counts[1] != int(row["tobacco_pixels"]) or counts[2] != int(row["weed_pixels"]):
            raise ValueError(f"Manifest pixel counts differ: {row['image_id']}")
        valid = target != 255
        encoded = 3 * target[valid].astype(np.int64) + prediction[valid]
        current = np.bincount(encoded, minlength=9).reshape(3, 3)
        total += current
        by_stage.setdefault(row["stage"], np.zeros((3, 3), dtype=np.int64))
        by_stage[row["stage"]] += current
        per_image.append({"id": row["image_id"], "stage": row["stage"],
                          "original_image": row["original_image"],
                          "confusion_matrix": current.tolist()})
    metrics = metrics_from_confusion(total)
    stage_metrics = {stage: metrics_from_confusion(cm)
                     for stage, cm in sorted(by_stage.items())}
    return {"metrics": metrics, "by_stage": stage_metrics, "per_image": per_image}


def summarize(campaign, scores):
    """Summarize arms and paired contrasts; retain the campaign source winner."""
    summaries = {model: {outcome: interval([scores[model][seed][outcome]
                                            for seed in SEEDS]) for outcome in OUTCOMES}
                 for model in MODELS}
    contrasts = {model: {outcome: interval([scores[model][seed][outcome]
                                            - scores[MODELS[0]][seed][outcome]
                                            for seed in SEEDS]) for outcome in OUTCOMES}
                 for model in MODELS[1:]}
    source_winner = read_json(campaign / "summary.json")["source_mean_winner"]
    oracle = max(MODELS, key=lambda model: summaries[model]["mIoU_percent"]["mean"])
    return {"arm_summaries": summaries, "paired_minus_supervised": contrasts,
            "source_mean_winner_in_campaign": source_winner,
            "cohort_mean_winner": oracle,
            "descriptive_regret_points": summaries[oracle]["mIoU_percent"]["mean"]
            - summaries[source_winner]["mIoU_percent"]["mean"],
            "interval_scope": "unadjusted two-sided 95% Student t, df=7; seeds on one fixed cohort"}


def main():
    """Run the frozen matrix on the Liuyang test split and write receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, default=camp.DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    protocol = camp.validate_protocol(campaign)
    rows = read_manifest(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    scores = {model: {} for model in MODELS}
    stage_scores = {model: {} for model in MODELS}
    signatures = {}
    for model, seed in RUNS:
        run = campaign / "train" / model / f"seed{seed}"
        camp.validate_run(run, model, seed, protocol)
        model_instance = load_checkpoint(run)
        payload = evaluate_run(model_instance, rows, args.data_root)
        payload.update({"model": model, "seed": seed, "cohort": "liuyang",
                        "checkpoint_sha256": sha256(run / "last.pt"),
                        "input_hw": list(INPUT_HW), "native_hw": list(NATIVE_HW)})
        out_path = args.output / model / f"seed{seed}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(out_path, payload)
        scores[model][seed] = payload["metrics"]
        stage_scores[model][seed] = payload["by_stage"]
        signature = [row["id"] for row in payload["per_image"]]
        if signatures.setdefault(model, signature) != signature:
            raise ValueError("Per-image order changed")
        del model_instance
        torch.cuda.empty_cache()
        print(f"done {model} seed{seed}", flush=True)
    summary = summarize(campaign, scores)
    summary.update({"status": "complete", "cohort": "liuyang",
                    "manifest_sha256": sha256(args.manifest),
                    "protocol_sha256": sha256(campaign / "protocol.json"),
                    "stage_summaries": stage_scores})
    write_json(args.output / "summary.json", summary)
    print(json.dumps({"status": "complete", "summary": str(args.output / "summary.json")}, indent=2))


if __name__ == "__main__":
    main()
