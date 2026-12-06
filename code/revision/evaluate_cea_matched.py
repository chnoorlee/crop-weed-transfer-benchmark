"""Evaluate all matched terminal checkpoints and summarize paired seed contrasts."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

from cea_matched_campaign import (COHORTS, DEFAULT, EPOCHS, MODELS, ROOT, RUNS, SEEDS,
                                  STEPS, validate_matrix, validate_protocol)
from evaluate_horizon import EVALUATOR_SOURCES, EXPECTED_IMAGES, evaluation_provenance
from run_horizon_campaign import read_json, sha256, write_json
from summarize_horizon import OUTCOMES, execution_receipt, image_signature, outcomes


DOMAINS = ("source", *COHORTS, "macro")
T_CRITICAL_DF7 = 2.3646242515927844


def interval(values):
    if len(values) != len(SEEDS) or any(not math.isfinite(value) for value in values):
        raise ValueError("The interval requires all eight finite paired seed observations")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = T_CRITICAL_DF7 * sd / math.sqrt(len(SEEDS))
    return {"mean": mean, "sd": sd, "ci95_low": mean - half, "ci95_high": mean + half,
            "seeds": list(SEEDS), "values": list(values)}


def summarize(scores):
    def value(model, seed, domain, outcome):
        return scores[model, seed][domain][outcome]

    summary = {model: {domain: {outcome: interval([
        value(model, seed, domain, outcome) for seed in SEEDS]) for outcome in OUTCOMES}
        for domain in DOMAINS} for model in MODELS}
    contrasts = {model: {domain: {outcome: interval([
        value(model, seed, domain, outcome) - value(MODELS[0], seed, domain, outcome)
        for seed in SEEDS]) for outcome in OUTCOMES} for domain in DOMAINS} for model in MODELS[1:]}

    def winner(domain):
        return max(MODELS, key=lambda model: summary[model][domain]["mIoU_percent"]["mean"])

    selected = winner("source")
    selection = {}
    for domain in (*COHORTS, "macro"):
        oracle = winner(domain)
        selection[domain] = {"external_mean_oracle": oracle, "regret_points":
                            summary[oracle][domain]["mIoU_percent"]["mean"]
                            - summary[selected][domain]["mIoU_percent"]["mean"]}
    return {"arm_summaries": summary, "paired_kd_minus_supervised": contrasts,
            "source_mean_winner": selected, "retrospective_selection": selection,
            "tie_break": "registered recipe order for exact ties",
            "interval_scope": "unadjusted two-sided 95% Student t, df=7; seeds on fixed cohorts",
            "selection_scope": "observed ranking and oracle regret on previously examined cohorts",
            "units": {"arm_summaries": "percent", "contrasts_and_regret": "percentage points"}}


def result_path(campaign, cohort, model, seed):
    return campaign / "external" / cohort / model / f"seed{seed}" / "result.json"


def validate_external(payload, identity, cohort):
    if any(payload.get(key) != value for key, value in identity.items()):
        raise ValueError("External result identity or provenance differs")
    signature, total = image_signature(payload["per_image"], EXPECTED_IMAGES[cohort])
    if total != payload["metrics"]["confusion_matrix"]:
        raise ValueError("External aggregate differs from the per-image sum")
    return outcomes(payload["metrics"]), signature


def evaluate(campaign, protocol, gate, *, summarize_only=False, weedmap_archive=None):
    source_names = (*EVALUATOR_SOURCES, "revision/evaluate_cea_matched.py",
                    "revision/summarize_horizon.py")
    for name in source_names:
        if sha256(ROOT / "code" / name) != protocol["source_sha256"][name]:
            raise ValueError(f"Current evaluator code differs from the frozen campaign: {name}")
    cohort_provenance = {cohort: evaluation_provenance(cohort) for cohort in COHORTS}
    frozen_receipts = protocol["external_data_receipt_sha256"]
    if any(frozen_receipts[name] != digest for row in cohort_provenance.values()
           for name, digest in row["data_receipt_sha256"].items()):
        raise ValueError("External cohort receipts differ from campaign preparation")
    if not summarize_only:
        sys.path.insert(0, str(ROOT / "code"))
        sys.path.insert(0, str(ROOT / "code/scripts"))
        import torch
        import torchvision
        from model.cropdistill import SegFieldStudent
        import evaluate_revision as reference

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the recorded external inference protocol")
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        runtime = {"torch": torch.__version__, "torchvision": torchvision.__version__,
                   "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "gpu": torch.cuda.get_device_name(0)}

    scores, signatures, artifact_hashes, wall_seconds = {}, {}, {}, {}
    common_runtime = None
    for model, seed in RUNS:
        run = campaign / "train" / model / f"seed{seed}"
        locator = f"{model}/seed{seed}"
        source = read_json(run / "result.json")
        result_hash = gate["source_result_sha256"][locator]
        if sha256(run / "result.json") != result_hash:
            raise ValueError("Source result changed after matrix validation")
        record = {"source": outcomes(source["metrics"])}
        wall_seconds[locator] = execution_receipt(campaign, model, seed, validated_result=True)
        checkpoint_model = None
        for cohort in COHORTS:
            path = result_path(campaign, cohort, model, seed)
            identity = {"status": "completed", "evidence_kind": "matched_known_cohort_evaluation",
                        "model": model, "seed": seed, "epochs": EPOCHS, "cohort": cohort,
                        "matrix_protocol_sha256": gate["protocol_sha256"],
                        "source_result_sha256": result_hash, "checkpoint_sha256": source["checkpoint_sha256"],
                        **cohort_provenance[cohort]}
            if path.exists() or summarize_only:
                payload = read_json(path)
            else:
                if checkpoint_model is None:
                    if sha256(run / "last.pt") != source["checkpoint_sha256"]:
                        raise ValueError("Checkpoint changed after matrix validation")
                    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
                    if (saved["epoch"] != EPOCHS or saved["global_step"] != STEPS
                            or saved["config"] != read_json(run / "config.json")
                            or saved["history"] != read_json(run / "training.json")
                            or saved["initialization_sha256"] != source["initialization_sha256"]):
                        raise ValueError("Checkpoint is not the registered final update")
                    checkpoint_model = SegFieldStudent(num_classes=3, pretrained=False)
                    checkpoint_model.load_state_dict(saved["model_state_dict"], strict=True)
                    del saved
                    checkpoint_model = checkpoint_model.cuda().eval()
                evaluator = getattr(reference, cohort)
                options = {"archive_path": weedmap_archive} if cohort == "weedmap" else {}
                metrics, _, images = evaluator(checkpoint_model, path.parent, **options)
                if evaluation_provenance(cohort) != cohort_provenance[cohort]:
                    raise ValueError("External receipts or scoring source changed during evaluation")
                payload = {**identity, "metrics": metrics, "per_image": images, "runtime": runtime}
                validate_external(payload, identity, cohort)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, payload)
            if common_runtime is None:
                common_runtime = payload["runtime"]
            if payload["runtime"] != common_runtime or (not summarize_only and common_runtime != runtime):
                raise ValueError("External inference environments differ across runs")
            record[cohort], signature = validate_external(payload, identity, cohort)
            if signatures.setdefault(cohort, signature) != signature:
                raise ValueError(f"Image IDs, groups or true class pixel counts differ: {cohort}")
            artifact_hashes[f"{cohort}/{locator}"] = sha256(path)
        record["macro"] = {outcome: statistics.mean(record[cohort][outcome] for cohort in COHORTS)
                           for outcome in OUTCOMES}
        scores[model, seed] = record
    return {"status": "complete", "training_gate": gate, "external_files_sha256": artifact_hashes,
            "external_runtime": common_runtime, "training_process_wall_time": wall_seconds,
            **summarize(scores)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT)
    parser.add_argument("--weedmap-archive", type=Path,
                        help="Relocated WeedMap archive, verified against the original audit hash")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Verify and summarize saved evaluations at the original campaign path")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    protocol = validate_protocol(campaign)
    gate = validate_matrix(campaign, protocol)
    if read_json(campaign / "training_matrix_complete.json") != gate:
        raise ValueError("Training matrix completion receipt differs")
    lock = campaign / "evaluation.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        result = evaluate(campaign, protocol, gate, summarize_only=args.summarize_only,
                          weedmap_archive=args.weedmap_archive)
        write_json(campaign / "summary.json", result)
    finally:
        lock.unlink()
    print(json.dumps({"status": result["status"], "summary": str(campaign / "summary.json")}, indent=2))


if __name__ == "__main__":
    main()
