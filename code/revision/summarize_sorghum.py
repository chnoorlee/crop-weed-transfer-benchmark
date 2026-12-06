"""Summarize only the complete, independently CPU-rescored 22-by-2 matrix."""

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import statistics

from evaluate_sorghum import (FEATURE, FEATURE_GAP, MODES, MODELS, SEEDS, TEACHER,
                              aggregate_frames, checked_path, digest, expected_models,
                              load_gate, model_id, object_digest, output_dir,
                              provenance, publish_json, read_json)
from summarize_horizon import OUTCOMES, interval, outcomes


LIMITATIONS = (
    "One public acquisition source with overlapping UAV frames; no new self-collected field data.",
    "Seed intervals describe training variation on a fixed cohort, not uncertainty over farms, images or tiles.",
    "Unadjusted exploratory two-sided Student-t 95% intervals use three paired seeds and df=2.",
    "Sorghum is reported separately and is not added to the existing three-cohort macro endpoint.",
    "Pixel weed-miss and crop-to-weed errors do not measure plant loss, crop damage or actuation success.",
    "Thirty- and sixty-epoch models have separate candidate sets; equal epochs do not imply equal compute.",
    "Historical seed-0 supervised initialization was not recorded; 30/60 comparisons retain cross-batch caveats.",
    "V2 reruns all cells after a pre-readback implementation amendment; original V1 failure and 43 results are retained.",
    "Only the descriptive teacher whole-frame input is patch-padded; padding changes context relative to students.",
    FEATURE_GAP,
)


def descriptive_outcomes(value):
    """Describe all declared groups, including those with absent crop/weed support."""
    matrix = value["confusion_matrix"]
    crop, weed = sum(matrix[1]), sum(matrix[2])
    return {**value, "weed_miss_percent": 100 * (weed - matrix[2][2]) / weed if weed else None,
            "crop_to_weed_percent": 100 * matrix[1][2] / crop if crop else None,
            "zero_support_policy": "IoU uses the existing absent-class-zero convention; undefined error rates are null"}


def validate_receipt(destination, payload, receipt, binding, frames):
    if (receipt.get("status") != "passed" or receipt.get("exact_native_confusion_match") is not True
            or receipt.get("result_sha256") != digest(destination / "result.json")
            or any(receipt.get(key) != value for key, value in binding.items())
            or any(payload.get(key) != value for key, value in binding.items())
            or payload.get("status") != "completed"):
        raise ValueError("Independent CPU verification is missing or no longer bound to this result")
    actual = payload["frames"]
    if (payload.get("frame_count") != len(frames) or receipt.get("frame_count") != len(frames)
            or len(actual) != len(frames) or object_digest(actual) != receipt["frame_records_sha256"]):
        raise ValueError("CPU receipt frame coverage differs")
    predictions = {}
    for index, (native, saved) in enumerate(zip(frames, actual)):
        for key in ("capture_id", "original_subset", "growth_stage", "width", "height",
                    "image_sha256", "mask_sha256", "class_pixels"):
            if saved.get(key) != native[key]:
                raise ValueError("Frame inventory changed after CPU verification")
        relative = f"predictions/{index:06d}.png"
        if saved.get("prediction") != relative:
            raise ValueError("Prediction inventory differs from the full native population")
        predictions[relative] = digest(checked_path(destination, relative))
        if saved["prediction_sha256"] != predictions[relative]:
            raise ValueError("Prediction PNG changed after CPU verification")
    if predictions != receipt["prediction_sha256"]:
        raise ValueError("Prediction receipt inventory differs")
    on_disk = {path.relative_to(destination).as_posix()
               for path in (destination / "predictions").rglob("*") if path.is_file()}
    if on_disk != set(predictions):
        raise ValueError("Extra or missing prediction files after CPU verification")
    pooled, grouped = aggregate_frames(actual)
    if pooled != payload["metrics"] or grouped != payload["descriptive_groups"]:
        raise ValueError("Saved per-frame and pooled/group metrics differ")


def load_matrix(gate_path):
    gate, manifest, frames = load_gate(gate_path, audit_data=True)
    records = {row["id"]: row for row in gate["models"]}
    rows, receipts, expected_paths = {}, {}, set()
    for mode in MODES:
        for expected in expected_models():
            identity = expected["id"]
            destination = output_dir(gate_path, identity, mode)
            path = destination / "result.json"
            expected_paths.add(path.resolve())
            payload = read_json(path)
            receipt_path = destination / "cpu_verification.json"
            receipt = read_json(receipt_path)
            validate_receipt(destination, payload, receipt,
                             provenance(gate_path, gate, records[identity], mode), frames)
            rows[(mode, identity)] = {**expected, "source_miou_percent": records[identity]["source_miou_percent"],
                                      "outcomes": outcomes(payload["metrics"]), "metrics": payload["metrics"],
                                      "descriptive_groups": payload["descriptive_groups"]}
            receipts[f"{mode}/{identity}"] = {"result_sha256": digest(path),
                                               "cpu_verification_sha256": digest(receipt_path)}
    discovered = {path.resolve() for path in (Path(gate_path).resolve().parent / "evaluations").rglob("result.json")}
    if discovered != expected_paths or len(rows) != 44:
        raise ValueError("The complete fixed 44-result matrix is required, with no extra result identities")
    return gate, manifest, frames, rows, receipts


def value(rows, mode, model, epochs, seed, outcome="mIoU_percent"):
    identity = model_id(model, epochs, seed)
    row = rows[(mode, identity)]
    if row["model"] != model or row["epochs"] != epochs or row["seed"] != seed:
        raise ValueError("A paired comparison crossed model, seed or budget identities")
    result = row["outcomes"][outcome]
    if not math.isfinite(result):
        raise ValueError("Nonfinite paired outcome")
    return result


def paired_contrast(rows, mode, epochs, model, reference):
    return {outcome: interval([value(rows, mode, model, epochs, seed, outcome)
                               - value(rows, mode, reference, epochs, seed, outcome) for seed in SEEDS])
            for outcome in OUTCOMES}


def selection(rows, mode, epochs, candidates):
    if tuple(candidates) != (MODELS + (FEATURE,) if epochs == 30 else MODELS):
        raise ValueError("Source selection must use the correct fixed matched-budget candidate set")
    source_means = {model: statistics.mean(rows[(mode, model_id(model, epochs, seed))]["source_miou_percent"]
                                          for seed in SEEDS) for model in candidates}
    target_means = {model: statistics.mean(value(rows, mode, model, epochs, seed) for seed in SEEDS)
                    for model in candidates}
    selected = max(candidates, key=source_means.get)
    oracle = max(candidates, key=target_means.get)
    per_seed = []
    for seed in SEEDS:
        chosen = max(candidates, key=lambda model: rows[(mode, model_id(model, epochs, seed))]["source_miou_percent"])
        best = max(candidates, key=lambda model: value(rows, mode, model, epochs, seed))
        per_seed.append({"seed": seed, "source_selected": chosen, "target_oracle": best,
                         "regret_miou_points": value(rows, mode, best, epochs, seed)
                         - value(rows, mode, chosen, epochs, seed)})
    return {"candidates": list(candidates), "ties": "first in declared candidate order",
            "source_mean_selection": {"source_mean_miou_percent": source_means,
                                      "target_mean_miou_percent": target_means,
                                      "source_selected": selected, "target_oracle": oracle,
                                      "regret_miou_points": target_means[oracle] - target_means[selected]},
            "per_seed_source_selection": per_seed,
            "mean_per_seed_regret_miou_points": statistics.mean(row["regret_miou_points"] for row in per_seed)}


def analyze_budget(rows, mode, epochs):
    candidates = MODELS + (FEATURE,) if epochs == 30 else MODELS
    comparisons = {f"{model}_minus_{MODELS[0]}": paired_contrast(rows, mode, epochs, model, MODELS[0])
                   for model in candidates[1:]}
    if epochs == 30:
        for reference in MODELS[1:]:
            comparisons[f"{FEATURE}_minus_{reference}"] = paired_contrast(rows, mode, epochs, FEATURE, reference)
    models = {model: {"source_miou_percent": [rows[(mode, model_id(model, epochs, seed))]["source_miou_percent"]
                                              for seed in SEEDS],
                      "target_outcomes": {outcome: interval([value(rows, mode, model, epochs, seed, outcome)
                                                            for seed in SEEDS]) for outcome in OUTCOMES}}
              for model in candidates}
    ranking = sorted(candidates, key=lambda model: -models[model]["target_outcomes"]["mIoU_percent"]["mean"])
    return {"candidate_set": list(candidates), "target_mean_miou_ranking": ranking,
            "models": models, "paired_contrasts": comparisons,
            "selection": selection(rows, mode, epochs, candidates)}


def summarize(gate_path, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Summaries are never overwritten")
    gate, manifest, frames, rows, receipts = load_matrix(gate_path)
    modes = {mode: {f"epochs_{epochs}": analyze_budget(rows, mode, epochs) for epochs in (30, 60)}
             for mode in MODES}
    teacher = {mode: rows[(mode, model_id(TEACHER, 30, 0))] for mode in MODES}
    descriptive = {}
    for (mode, identity), row in rows.items():
        descriptive[f"{mode}/{identity}"] = {
            field: {group: {"frame_count": values["frame_count"],
                            "outcomes": descriptive_outcomes(values["metrics"])} for group, values in groups.items()}
            for field, groups in row["descriptive_groups"].items()}
    payload = {"status": "completed", "gate_sha256": digest(gate_path),
               "protocol_sha256": gate["protocol"]["sha256"], "manifest_sha256": gate["manifest"]["sha256"],
               "evaluator_sources": gate["evaluator_sources"], "completed_records": 44,
               "native_unique_frame_count": len(frames), "archive_frame_count": manifest["frame_count"],
               "population": "all audited canonical unique paired frames, no split/frame/class-support filtering",
               "primary": {"mode": "native_tiles", "epochs": 60,
                           "contrasts": [f"{model}_minus_{MODELS[0]}" for model in MODELS[1:]],
                           "outcome": "mIoU_percent"},
               "modes": modes, "teacher_seed0_descriptive_only": teacher,
               "descriptive_phase_and_original_split": descriptive, "result_receipts": receipts,
               "limitations": list(LIMITATIONS), "finished_utc": datetime.now(timezone.utc).isoformat()}
    destination.mkdir(parents=True)
    publish_json(destination / "summary.json", payload)
    lines = ["# Complete Sorghum validation", "", "All 44 checkpoint/mode records passed independent native-mask CPU scoring.",
             "", "Primary: native tiles, 60 epochs. Values below are KD minus supervised mIoU percentage points.", "",
             "| Contrast | Seed 0 | Seed 1 | Seed 2 | Mean | Unadjusted 95% CI |",
             "|---|---:|---:|---:|---:|---:|"]
    primary = modes["native_tiles"]["epochs_60"]["paired_contrasts"]
    for name in payload["primary"]["contrasts"]:
        estimate = primary[name]["mIoU_percent"]
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in estimate["values"])
                     + f" | {estimate['mean']:.4f} | [{estimate['ci95_low']:.4f}, {estimate['ci95_high']:.4f}] |")
    lines += ["", "The JSON includes every fixed comparison, separate 30/60 rankings, source-mean and per-seed selection, "
              "teacher diagnostics, and all phase/split descriptive results.", ""]
    lines.extend(f"- {limitation}" for limitation in LIMITATIONS)
    with (destination / "summary.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.gate, args.out)


if __name__ == "__main__":
    main()
