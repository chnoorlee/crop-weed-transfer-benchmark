"""Independently rescore saved predictions and emit tables from verified runs.

Requires the declared seed set for every model. Counts complete dataset pixels,
checks hashes and split identities, and never substitutes missing experiments.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchmetrics.classification import MulticlassJaccardIndex


KD_KINDS = {"student_kd_uniform": "uniform", "student_kd_crop_weed": "crop_weed",
            "student_kd_all_boundaries": "all"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves data root: {relative}")
    return path


def decode_target(path, dataset):
    # Independent of the training loader, including color and partial-label mapping.
    with Image.open(path) as image:
        raw = np.asarray(image)
    if dataset == "cwfid":
        target = np.full(raw.shape[:2], -1, dtype=np.int64)
        for index, color in enumerate(([0, 0, 0], [0, 255, 0], [255, 0, 0])):
            target[np.all(raw == color, axis=-1)] = index
        if np.any(target < 0):
            raise ValueError(f"Unknown CWFID color in {path}")
        return target
    if dataset != "phenobench" or not np.isin(raw, [0, 1, 2, 3, 4]).all():
        raise ValueError(f"Unknown dataset or semantic labels: {path}")
    return np.array([0, 1, 2, 1, 2], dtype=np.int64)[raw]


def score_prediction(prediction, target):
    if prediction.shape != target.shape or prediction.dtype.kind not in "iu":
        raise ValueError("Predictions must be integer labels at native target resolution")
    if not np.isin(prediction, [0, 1, 2]).all():
        raise ValueError("Prediction contains undeclared classes")
    return np.bincount((3 * target + prediction).ravel(), minlength=9).reshape(3, 3)


def scores_from_confusion(confusion):
    intersection = np.diag(confusion).astype(np.float64)
    union = confusion.sum(0) + confusion.sum(1) - intersection
    iou = np.divide(intersection, union, out=np.zeros(3), where=union > 0)
    return iou


def verify_independent_metric(confusion, metric):
    if not np.array_equal(confusion, metric.confmat.cpu().numpy()):
        raise ValueError("Independent TorchMetrics confusion matrix disagrees")
    difference = float(np.max(np.abs(scores_from_confusion(confusion) - metric.compute().cpu().numpy())))
    # TorchMetrics divides FP32 counts; counts above 2**24 round before division.
    # Exact integer agreement above is mandatory, regardless of this roundoff bound.
    tolerance = 2 * np.finfo(np.float32).eps
    if difference > tolerance:
        raise ValueError("Independent TorchMetrics IoU exceeds the FP32 roundoff bound")
    return difference


def verify_run(run, data_root):
    result = read_json(run / "result.json")
    if (result["status"] != "completed" or result["evidence_kind"] != "measured_public_data"
            or result["jetson_evaluated"]):
        raise ValueError("This verifier accepts completed public-data runs, without Jetson claims")
    for filename, key in (("last.pt", "checkpoint_sha256"), ("config.json", "config_sha256"),
                          ("dataset_manifest.json", "manifest_sha256")):
        if digest(run / filename) != result[key]:
            raise ValueError(f"Hash mismatch: {run / filename}")
    config, manifest = read_json(run / "config.json"), read_json(run / "dataset_manifest.json")
    if config["manifest_sha256"] != result["manifest_sha256"]:
        raise ValueError("Configuration and result refer to different data manifests")
    archive_root = (run / "source_archive").resolve()
    for relative, expected_hash in config["source_sha256"].items():
        if digest(checked_path(archive_root, relative)) != expected_hash:
            raise ValueError(f"Archived training source changed: {relative}")
    is_cwd = config["model"] == "student_kd_cwd"
    is_kd = config["model"] in KD_KINDS or is_cwd
    if bool(result["distillation_evaluated"]) != is_kd or ("distillation" in config) != is_kd:
        raise ValueError("Distillation claim does not match the recorded model/protocol")
    if is_kd:
        distillation = config["distillation"]
        expected_boundary = None if is_cwd else KD_KINDS[config["model"]]
        if (distillation["boundary_kind"] != expected_boundary or distillation["feature_distillation"]
                or distillation["teacher"]["feature_distillation"]):
            raise ValueError("Logit KD configuration does not match the declared arm")
        if is_cwd:
            expected_cwd = {"coefficient": 3.0, "temperature": 4.0, "emphasis": None, "radius": None,
                            "weight_normalization": "batch size times class count",
                            "logit_grid": "full resized input grid, no additional downsampling",
                            "reference_commit": "78bac7cbe50634e0b880ef37eb8cd7e2560806e4",
                            "reference_path": "SemSeg-distill/utils/criterion.py"}
            if any(distillation.get(key) != value for key, value in expected_cwd.items()):
                raise ValueError("CWD configuration differs from the fixed reference adaptation")
        teacher = distillation["teacher"]
        teacher_root = Path(teacher["run"])
        for filename, key in (("last.pt", "checkpoint_sha256"), ("config.json", "config_sha256"),
                              ("result.json", "result_sha256"), ("dataset_manifest.json", "manifest_sha256"),
                              ("checkpoint_replay.json", "replay_sha256")):
            if digest(teacher_root / filename) != teacher[key]:
                raise ValueError(f"KD teacher provenance no longer matches: {filename}")
        if teacher["manifest_sha256"] != result["manifest_sha256"]:
            raise ValueError("KD teacher and student data manifests differ")
        if "initialization_sha256" not in result:
            raise ValueError("KD run is missing its initial-state record hash")
    if "initialization_sha256" in result:
        if digest(run / "initialization.json") != result["initialization_sha256"]:
            raise ValueError("Initial-state record hash mismatch")
    for key in ("dataset", "model", "seed", "epochs", "train_size", "eval_size", "eval_split"):
        if config[key] != result[key]:
            raise ValueError(f"Inconsistent result/config field: {key}")
    history = read_json(run / "training.json")
    if [row["epoch"] for row in history] != list(range(1, config["epochs"] + 1)):
        raise ValueError("Training log does not cover the fixed epoch budget")
    if not all(np.isfinite(row["train_loss"]) for row in history):
        raise ValueError("Nonfinite training loss")
    if manifest["classes"] != ["background", "crop", "weed"] or result["classes"] != manifest["classes"]:
        raise ValueError("Class order does not match public-data protocol")
    seen = set()
    for split, rows in manifest["splits"].items():
        for row in rows:
            for kind in ("image", "label"):
                if digest(checked_path(data_root, row[kind])) != row[kind + "_sha256"]:
                    raise ValueError(f"Source data changed: {row[kind]}")
            if row["image_sha256"] in seen:
                raise ValueError("Duplicate images within or across splits")
            seen.add(row["image_sha256"])
    samples = manifest["splits"][result["eval_split"]]
    if len(samples) != result["eval_size"] or len(manifest["splits"]["train"]) != result["train_size"]:
        raise ValueError("Dataset split count mismatch")
    prediction_dir = run / "predictions" / "semantics"
    expected = {Path(row["image"]).stem + ".png" for row in samples}
    actual = {path.name for path in prediction_dir.iterdir() if path.is_file()}
    if len(expected) != len(samples) or actual != expected:
        raise ValueError("Prediction set must match every held-out image exactly")
    confusion = np.zeros((3, 3), dtype=np.int64)
    metric = MulticlassJaccardIndex(num_classes=3, average=None)
    records = []
    per_image = read_json(run / "per_image.json")
    by_name = {row["name"]: row for row in per_image}
    if len(by_name) != len(per_image) or set(by_name) != {Path(r["image"]).stem for r in samples}:
        raise ValueError("Per-image results incomplete or duplicated")
    for row in samples:
        name = Path(row["image"]).stem
        path = prediction_dir / (name + ".png")
        with Image.open(path) as image:
            prediction = np.asarray(image).astype(np.int64)
        target = decode_target(checked_path(data_root, row["label"]), result["dataset"])
        current = score_prediction(prediction, target)
        if not np.array_equal(current, by_name[name]["confusion_matrix"]):
            raise ValueError(f"Per-image confusion mismatch: {name}")
        confusion += current
        metric.update(torch.from_numpy(prediction), torch.from_numpy(target))
        records.append({"file": path.relative_to(run).as_posix(), "sha256": digest(path)})
    iou = scores_from_confusion(confusion)
    if not np.array_equal(confusion, result["metrics"]["confusion_matrix"]):
        raise ValueError("Dataset confusion matrix differs from saved predictions")
    if int(confusion.sum()) != result["metrics"]["valid_pixels"]:
        raise ValueError("Evaluated pixel count differs from saved predictions")
    if not np.allclose(iou, result["metrics"]["per_class_IoU"], atol=1e-12, rtol=0):
        raise ValueError("Reported class IoU mismatch")
    if not np.isclose(iou.mean(), result["metrics"]["mIoU"], atol=1e-12, rtol=0):
        raise ValueError("Reported mIoU mismatch")
    metric_difference = verify_independent_metric(confusion, metric)
    receipt = {"run": str(run.resolve()), "model": result["model"], "seed": result["seed"],
               "result_sha256": digest(run / "result.json"), "checkpoint_sha256": result["checkpoint_sha256"],
               "mIoU_percent": float(iou.mean() * 100), "per_class_IoU_percent": (iou * 100).tolist(),
               "parameters": result["parameters"], "prediction_files": records,
               "independent_confusion_exact_match": True,
               "torchmetrics_fp32_max_absolute_difference": metric_difference}
    return receipt, config


def comparison_protocol(config, comparison="strict"):
    """Exclude only the intervention specified by the chosen comparison."""
    protocol = {k: v for k, v in config.items() if k not in ("seed", "model", "source_sha256")}
    if comparison in ("logit_kd", "paired_teachers"):
        protocol["source_sha256"] = config["source_sha256"]
    if comparison == "logit_kd":
        if config["model"] not in KD_KINDS:
            raise ValueError("Logit KD comparison accepts only student_kd_* arms")
        distillation = dict(protocol["distillation"])
        if distillation.pop("boundary_kind") != KD_KINDS[config["model"]]:
            raise ValueError("KD boundary policy does not match the model name")
        protocol["distillation"] = distillation
    elif comparison == "paired_teachers":
        expected = {
            "sam_frozen_decoder": {"loss": "unweighted CE", "boundary": None,
                                   "adapter_after_blocks_zero_based": []},
            "sam_faa_logit_bce": {
                "loss": "unweighted CE + 0.1 * mean gate BCEWithLogits in FP32",
                "boundary": "four-connected crop/weed contacts, radius 3 input pixels, area-pooled targets",
                "adapter_after_blocks_zero_based": [0, 2, 4, 6, 8, 10]},
        }
        if config["model"] not in expected:
            raise ValueError("Paired teacher comparison accepts only the two registered arms")
        for key, value in expected[config["model"]].items():
            if protocol.pop(key) != value:
                raise ValueError(f"Teacher intervention differs from the recorded protocol: {key}")
    elif comparison != "strict":
        raise ValueError(f"Unknown comparison: {comparison}")
    return protocol


def verify_collection(root, data_root, models, seeds, comparison="strict"):
    if len(seeds) != len(set(seeds)) or len(models) != len(set(models)):
        raise ValueError("Models and seeds must be unique")
    receipts, config_reference, checkpoints = [], None, set()
    initializations, parameter_count = {}, None
    for model in models:
        for seed in seeds:
            receipt, config = verify_run(root / f"{model}_seed{seed}", data_root)
            if receipt["model"] != model or receipt["seed"] != seed:
                raise ValueError("Run directory and result identity disagree")
            if receipt["checkpoint_sha256"] in checkpoints:
                raise ValueError("Repeated checkpoint is not an independent training run")
            checkpoints.add(receipt["checkpoint_sha256"])
            if comparison == "logit_kd":
                initialization = read_json(root / f"{model}_seed{seed}" / "initialization.json")
                if seed in initializations and initialization != initializations[seed]:
                    raise ValueError("Paired KD arms must have identical student initialization per seed")
                initializations[seed] = initialization
                if parameter_count is not None and receipt["parameters"] != parameter_count:
                    raise ValueError("Paired KD arms must have the same student parameter count")
                parameter_count = receipt["parameters"]
            protocol = comparison_protocol(config, comparison)
            if config_reference is None:
                config_reference = protocol
            elif config_reference != protocol:
                raise ValueError("Training/evaluation protocols differ across compared runs")
            receipts.append(receipt)
    return receipts, config_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["lraspp", "student_supervised"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comparison", choices=["strict", "paired_teachers", "logit_kd"], default="strict")
    args = parser.parse_args()
    torch.set_num_threads(4)
    receipts, protocol = verify_collection(args.runs, args.data_root, args.models, args.seeds, args.comparison)
    aggregates = []
    latex = ["% Generated from independently verified predictions. Do not edit values.",
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Model & Seeds & mIoU (\%) & Background & Crop & Weed \\", r"\midrule"]
    names = {"lraspp": "LR-ASPP", "student_supervised": "Student (supervised)",
             "sam_faa": "SAM + FAA teacher", "sam_frozen_decoder": "Frozen SAM + decoder",
             "sam_faa_logit_bce": "SAM + FAA (logit BCE)", "segformer_b0": "SegFormer-B0",
             "student_kd_uniform": "Student + uniform KD", "student_kd_crop_weed": "Student + crop/weed KD",
             "student_kd_all_boundaries": "Student + all-boundary KD",
             "student_kd_cwd": "Student + CWD (adapted)"}
    for model in args.models:
        group = [r for r in receipts if r["model"] == model]
        scores = np.array([r["mIoU_percent"] for r in group])
        class_means = np.mean([r["per_class_IoU_percent"] for r in group], axis=0)
        sd = float(scores.std(ddof=1)) if len(scores) > 1 else None
        aggregates.append({"model": model, "seeds": args.seeds, "mIoU_mean_percent": float(scores.mean()),
                           "mIoU_sample_std_percent": sd, "per_class_IoU_mean_percent": class_means.tolist()})
        display = f"{scores.mean():.2f}" + (rf" $\pm$ {sd:.2f}" if sd is not None else "")
        latex.append(f"{names.get(model, model)} & {len(scores)} & {display} & "
                     + " & ".join(f"{value:.2f}" for value in class_means) + r" \\")
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"verified_utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol,
              "comparison": args.comparison,
              "aggregation": "mean and sample SD over training seeds; not a geographic generalization CI",
              "independent_scorer": "TorchMetrics MulticlassJaccardIndex, num_classes=3, average=None",
              "runs": receipts, "aggregates": aggregates,
              "limitations": ["These runs do not evaluate the full two-stage CropDistill pipeline",
                              "No AgriSeg-5K, Jetson or robot deployment measurements",
                              "No claim of improvement over published methods from this small comparison"]}
    (args.out / "verified_results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (args.out / "public_baselines.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    print(json.dumps(aggregates, indent=2), flush=True)


if __name__ == "__main__":
    main()
