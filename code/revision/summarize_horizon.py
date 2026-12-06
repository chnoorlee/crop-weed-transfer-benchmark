"""Summarize the complete registered horizon matrix, never a favorable subset."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics

from evaluate_horizon import (CAMPAIGN, COHORTS, EXPECTED_IMAGES, MODELS, ROOT,
                              SEEDS, digest, evaluation_provenance, read_json,
                              validate_run, validate_training_matrix)


T_CRITICAL_DF2 = 4.302652729911275
OUTCOMES = ("mIoU_percent", "weed_miss_percent", "crop_to_weed_percent")


def interval(values):
    if len(values) != 3 or any(not math.isfinite(value) for value in values):
        raise ValueError("The registered estimand requires three finite seed values")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half_width = T_CRITICAL_DF2 * sd / math.sqrt(3)
    return {"n": 3, "seeds": list(SEEDS), "values": list(values), "mean": mean,
            "sd": sd, "ci95_low": mean - half_width, "ci95_high": mean + half_width,
            "interval": "two-sided Student t, df=2; training seeds, fixed cohorts"}


def outcomes(metrics):
    confusion = metrics["confusion_matrix"]
    if (len(confusion) != 3 or any(len(row) != 3 for row in confusion)
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                   for row in confusion for value in row)):
        raise ValueError("Expected nonnegative integer 3x3 confusion matrix")
    support = [sum(row) for row in confusion]
    if metrics["valid_pixels"] != sum(support) or min(support) <= 0:
        raise ValueError("Unexpected valid-pixel or class-support counts")
    iou = []
    for index in range(3):
        union = support[index] + sum(row[index] for row in confusion) - confusion[index][index]
        iou.append(100 * confusion[index][index] / union)
    miou = statistics.mean(iou)
    recorded = metrics.get("mIoU_percent", 100 * metrics.get("mIoU", float("nan")))
    if not math.isclose(miou, recorded, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Recorded mIoU differs from confusion-derived metric")
    return {"mIoU_percent": miou,
            "weed_miss_percent": 100 * (support[2] - confusion[2][2]) / support[2],
            "crop_to_weed_percent": 100 * confusion[1][2] / support[1],
            "per_class_IoU_percent": iou}


def training_receipt(history, resumed=None):
    attempted = history[-1]["step"]
    skips = [row["amp_skipped_updates"] for row in history]
    increments = [row["step"] - (history[index - 1]["step"] if index else 0)
                  for index, row in enumerate(history)]
    if any(not isinstance(value, int) or value < 0 or value > increment
           for value, increment in zip(skips, increments)):
        raise ValueError("Invalid AMP skip count")
    elapsed = [row["elapsed_seconds_this_invocation"] for row in history]
    if any(not math.isfinite(value) or value < 0 for value in elapsed):
        raise ValueError("Invalid training timer")
    resets = [index for index in range(1, len(elapsed)) if elapsed[index] < elapsed[index - 1]]
    segments = [elapsed[index - 1] for index in resets] + [elapsed[-1]]
    seconds = sum(segments)
    return {"attempted_updates": attempted, "amp_skipped_updates": sum(skips),
            "successful_updates": attempted - sum(skips),
            "recorded_training_seconds": seconds, "recorded_training_hours": seconds / 3600,
            "detected_timer_resets": len(resets),
            "timing_scope": "recorded training-loop wall time; excludes setup and final evaluation",
            "timer_completeness": "not guaranteed; recorded lower bound" if resumed is not False or resets
                                  else "single recorded invocation",
            "timing_limitation": ("recorded segment sum is a lower bound; invocation boundaries can be "
                                  "undetectable from timer decreases; use execution receipts for process time"
                                  if resumed is not False or resets else
                                  "single monotonic training timer; not GPU kernel time or equal compute")}


def execution_receipt(campaign, model, seed, *, validated_result=False):
    """Retain failed attempts and only call finalized, hash-bound timing complete."""
    files = list((campaign / "logs").glob(f"{model}_seed{seed}_attempt*.json"))
    numbered = []
    for path in files:
        match = re.fullmatch(re.escape(f"{model}_seed{seed}_attempt") + r"(\d+)\.json", path.name)
        if match is None:
            raise ValueError(f"Malformed execution receipt filename: {path}")
        numbered.append((int(match.group(1)), path))
    numbered.sort()
    if not numbered or [number for number, _ in numbered] != list(range(1, len(numbered) + 1)):
        raise ValueError("Execution receipts must retain every numbered training attempt")
    rows, known_seconds, complete = [], 0, True
    run = (campaign / "train" / model / f"seed{seed}").resolve()
    for number, path in numbered:
        payload = read_json(path)
        command = payload.get("command")
        expected = {"--model": model, "--seed": str(seed), "--epochs": "60"}
        if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
            raise ValueError("Execution command is not a structured argument vector")
        for flag, value in expected.items():
            if command.count(flag) != 1 or command.index(flag) + 1 >= len(command) \
                    or command[command.index(flag) + 1] != value:
                raise ValueError(f"Execution receipt identity differs: {flag}")
        if command.count("--output") != 1 or command.index("--output") + 1 >= len(command) \
                or Path(command[command.index("--output") + 1]).resolve() != run:
            raise ValueError("Execution output is outside the registered run")
        finalized = payload.get("status") in ("completed", "failed")
        seconds = payload.get("process_wall_seconds")
        if finalized:
            if (isinstance(seconds, bool) or not isinstance(seconds, (float, int))
                    or not math.isfinite(seconds) or seconds < 0):
                raise ValueError("Invalid finalized process timer")
            if digest(path.with_suffix(".log")) != payload.get("log_sha256"):
                raise ValueError("Training attempt log changed")
            known_seconds += seconds
        else:
            complete = False
        rows.append({"attempt": number, "status": payload.get("status"),
                     "resume": "--resume" in command,
                     "process_wall_seconds": seconds if finalized else None,
                     "receipt_sha256": digest(path), "log_sha256": payload.get("log_sha256")})
    if rows[-1]["status"] != "completed":
        if not validated_result or rows[-1]["status"] not in ("running", "failed"):
            raise ValueError("A completed matrix requires a completed final training attempt")
        complete = False
    return {"attempts": rows, "all_attempt_durations_recorded": complete,
            "known_process_wall_seconds": known_seconds,
            "total_process_wall_seconds": known_seconds if complete else None,
            "timing_scope": "all retained training attempts, including failed attempts; setup and final source scoring included",
            "timing_limitation": "host process wall time; not GPU kernel time, FLOPs or equal compute"}


def image_signature(images, expected_count):
    if not isinstance(images, list) or len(images) != expected_count:
        raise ValueError("Unexpected external image count")
    signature = {}
    total = [[0] * 3 for _ in range(3)]
    for row in images:
        identity = row["id"]
        if identity in signature:
            raise ValueError("Repeated external image ID")
        confusion = row["confusion_matrix"]
        if len(confusion) != 3 or any(len(line) != 3 for line in confusion):
            raise ValueError("Malformed per-image confusion matrix")
        if any(not isinstance(value, int) or value < 0 for line in confusion for value in line):
            raise ValueError("Malformed per-image pixel counts")
        group = row.get("session", row.get("collection", row.get("date")))
        if not isinstance(group, str):
            raise ValueError("External image lacks an acquisition group")
        signature[identity] = {"group": group, "true_class_pixels": [sum(line) for line in confusion]}
        for truth in range(3):
            for prediction in range(3):
                total[truth][prediction] += confusion[truth][prediction]
    return signature, total


def load_external(path, model, seed, source_result, cohort, modern=True):
    payload = read_json(path)
    if (payload.get("status") != "completed" or payload.get("model") != model
            or payload.get("seed") != seed
            or payload.get("checkpoint_sha256") != source_result["checkpoint_sha256"]):
        raise ValueError(f"External/source binding differs: {path}")
    if modern and (payload.get("epochs") != 60 or payload.get("cohort") != cohort
                   or payload.get("config_sha256") != source_result["config_sha256"]
                   or payload.get("evidence_kind") != "horizon_known_cohort_evaluation"):
        raise ValueError(f"Unexpected horizon evaluation provenance: {path}")
    if modern:
        validate_external_provenance(payload, cohort)
        images = payload["per_image"]
    else:
        image_path = path.parent / "per_image.json"
        if digest(image_path) != payload["artifact_sha256"]["per_image.json"]:
            raise ValueError(f"Historical per-image artifact changed: {image_path}")
        images = read_json(image_path)
    signature, total = image_signature(images, EXPECTED_IMAGES[cohort])
    if total != payload["metrics"]["confusion_matrix"]:
        raise ValueError("External aggregate differs from the per-image sum")
    return outcomes(payload["metrics"]), signature, payload


def validate_external_provenance(payload, cohort):
    expected = evaluation_provenance(cohort)
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"External {key} differs across evaluations or from current artifacts")


def historical_paths(model, seed, cohort=None):
    name = f"{model}_seed{seed}"
    real = ROOT / "results/real"
    if cohort is None:
        if seed:
            return real / "phenobench_student_replication_v1" / name
        parent = {"student_supervised": "phenobench_baselines_v1",
                  "student_kd_uniform": "phenobench_logit_kd_v1",
                  "student_kd_cwd": "phenobench_cwd_v1"}[model]
    elif cohort == "cropandweed":
        if seed:
            parent = "cropandweed_student_replication_v1"
        else:
            parent = "cropandweed_cwd_v1" if model == "student_kd_cwd" else "cropandweed_transfer_v1"
    else:
        parent = f"{cohort}_transfer_v1"
    return real / parent / name


def load_matrix(campaign, epochs, provenance, reference_signatures=None):
    matrix_gate = validate_training_matrix(campaign) if epochs == 60 else None
    runs, signatures = {}, {} if reference_signatures is None else dict(reference_signatures)
    source_maps, manifests = [], set()
    for model in MODELS:
        runs[model] = {}
        for seed in SEEDS:
            run = (campaign / "train" / model / f"seed{seed}" if epochs == 60
                   else historical_paths(model, seed))
            config, source, history, initialization = validate_run(run, epochs, model, seed)
            process = execution_receipt(campaign, model, seed) if epochs == 60 else None
            environment = read_json(run / "environment.json")
            resumed = (any(row["resume"] for row in process["attempts"]) if process is not None
                       else "--resume" in environment.get("command", []))
            record = {"source": outcomes(source["metrics"]),
                      "initialization_digest": initialization["model_state_sha256"],
                      "training": training_receipt(history, resumed), "external": {},
                      "teacher_checkpoint": config.get("distillation", {}).get("teacher", {}).get("checkpoint_sha256")}
            if process is not None:
                record["training"]["execution"] = process
            record["training"]["teacher_forward_images_from_protocol"] = (
                0 if model == MODELS[0] else config["train_size"] * epochs)
            source_maps.append(config["source_sha256"])
            manifests.add(source["manifest_sha256"])
            provenance.append({"path": str((run / "result.json").resolve()),
                               "sha256": digest(run / "result.json"),
                               "training_sha256": digest(run / "training.json")})
            for cohort in COHORTS:
                path = (campaign / "external" / cohort / model / f"seed{seed}" / "result.json"
                        if epochs == 60 else historical_paths(model, seed, cohort) / "result.json")
                scores, signature, payload = load_external(path, model, seed, source, cohort, epochs == 60)
                if epochs == 60 and payload.get("source_result_sha256") != digest(run / "result.json"):
                    raise ValueError("External source-result receipt changed")
                if epochs == 60 and payload.get("training_matrix_gate") != matrix_gate:
                    raise ValueError("External evaluation was not bound to the complete training matrix")
                if cohort in signatures and signatures[cohort] != signature:
                    raise ValueError(f"Image IDs, acquisition groups or truth pixels differ: {cohort}")
                signatures[cohort] = signature
                record["external"][cohort] = scores
                provenance.append({"path": str(path.resolve()), "sha256": digest(path)})
            record["external"]["macro"] = {
                key: statistics.mean(record["external"][cohort][key] for cohort in COHORTS)
                for key in OUTCOMES}
            runs[model][seed] = record
    if len(manifests) != 1:
        raise ValueError("Training dataset manifests differ")
    if epochs == 60 and any(mapping != source_maps[0] for mapping in source_maps[1:]):
        raise ValueError("The 60-epoch training matrix did not use one frozen source archive")
    for seed in SEEDS:
        digests = {runs[model][seed]["initialization_digest"] for model in MODELS}
        if (epochs == 60 and None in digests) or len(digests - {None}) > 1:
            raise ValueError(f"Paired initializations differ for seed {seed}")
        if runs[MODELS[1]][seed]["teacher_checkpoint"] != runs[MODELS[2]][seed]["teacher_checkpoint"]:
            raise ValueError("Uniform and CWD do not use the same teacher")
    teachers = {runs[model][seed]["teacher_checkpoint"] for model in MODELS[1:] for seed in SEEDS}
    if len(teachers) != 1 or None in teachers:
        raise ValueError("The training matrix requires one fixed teacher checkpoint")
    return runs, signatures


def score(runs, model, seed, domain, outcome="mIoU_percent"):
    record = runs[model][seed]
    return (record["source"] if domain == "source" else record["external"][domain])[outcome]


def analyze(runs):
    domains = ("source", *COHORTS, "macro")
    descriptives = {model: {domain: {outcome: interval([
        score(runs, model, seed, domain, outcome) for seed in SEEDS])
        for outcome in OUTCOMES} for domain in domains} for model in MODELS}
    contrasts = {model: {domain: {outcome: interval([
        score(runs, model, seed, domain, outcome) - score(runs, MODELS[0], seed, domain, outcome)
        for seed in SEEDS]) for outcome in OUTCOMES} for domain in domains} for model in MODELS[1:]}
    source_winner = max(MODELS, key=lambda model: descriptives[model]["source"]["mIoU_percent"]["mean"])
    per_seed = []
    for seed in SEEDS:
        winner = max(MODELS, key=lambda model: score(runs, model, seed, "source"))
        per_seed.append({"seed": seed, "source_winner": winner,
                         "external": {domain: {
                             "selected_mIoU_percent": score(runs, winner, seed, domain),
                             "oracle_mIoU_percent": max(score(runs, model, seed, domain) for model in MODELS),
                             "regret_points": max(score(runs, model, seed, domain) for model in MODELS)
                             - score(runs, winner, seed, domain)} for domain in (*COHORTS, "macro")}})
    selection = {"tie_break": "registered model order; exact numerical ties only",
                 "candidate_set": list(MODELS), "source_mean_winner": source_winner,
                 "per_seed_selection": per_seed, "source_mean_selection": {}}
    for domain in (*COHORTS, "macro"):
        oracle = max(MODELS, key=lambda model: descriptives[model][domain]["mIoU_percent"]["mean"])
        selected = descriptives[source_winner][domain]["mIoU_percent"]["mean"]
        selection["source_mean_selection"][domain] = {
            "selected_mIoU_percent": selected, "external_mean_oracle": oracle,
            "oracle_mIoU_percent": descriptives[oracle][domain]["mIoU_percent"]["mean"],
            "regret_points": descriptives[oracle][domain]["mIoU_percent"]["mean"] - selected}
    compute = {model: {"individual_seeds": [runs[model][seed]["training"] for seed in SEEDS],
                       "recorded_training_hours_sum": sum(runs[model][seed]["training"]["recorded_training_hours"]
                                                          for seed in SEEDS)} for model in MODELS}
    for model in MODELS:
        execution = [runs[model][seed]["training"].get("execution") for seed in SEEDS]
        if all(row is not None for row in execution):
            compute[model]["known_training_process_hours_sum"] = sum(
                row["known_process_wall_seconds"] for row in execution) / 3600
            compute[model]["total_training_process_hours_sum"] = (sum(
                row["total_process_wall_seconds"] for row in execution) / 3600
                if all(row["all_attempt_durations_recorded"] for row in execution) else None)
    return {"descriptives": descriptives, "paired_KD_minus_SUP": contrasts,
            "selection": selection, "compute": compute}


def horizon_interaction(current, historical):
    return {model: {domain: {outcome: interval([
        (score(current, model, seed, domain, outcome) - score(current, MODELS[0], seed, domain, outcome))
        - (score(historical, model, seed, domain, outcome) - score(historical, MODELS[0], seed, domain, outcome))
        for seed in SEEDS]) for outcome in OUTCOMES}
        for domain in ("source", *COHORTS, "macro")} for model in MODELS[1:]}


def markdown(payload):
    block = payload["horizon60"]
    lines = ["# Complete 60-Epoch Horizon Experiment", "", payload["interpretation"], "",
             "| Recipe | Source mIoU | CropAndWeed | WeedMap | WeedsGalore | External macro |",
             "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        cells = [model]
        for domain in ("source", *COHORTS, "macro"):
            result = block["descriptives"][model][domain]["mIoU_percent"]
            cells.append(f"{result['mean']:.2f} ({result['sd']:.2f})")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "Values are three-seed mean (sample SD), in percentage points.", "",
                  "| Paired contrast | Domain | Mean | 95% t interval |", "|---|---|---:|---:|"])
    for model in MODELS[1:]:
        for domain in ("source", *COHORTS, "macro"):
            result = block["paired_KD_minus_SUP"][model][domain]["mIoU_percent"]
            lines.append(f"| {model} - SUP | {domain} | {result['mean']:+.2f} | "
                         f"[{result['ci95_low']:+.2f}, {result['ci95_high']:+.2f}] |")
    lines.extend(["", "The candidate set contains only the three registered recipes. "
                  "Intervals describe training-seed uncertainty on fixed known cohorts. "
                  "Equal epochs are not equal compute.", "",
                  f"Source-mean winner: `{block['selection']['source_mean_winner']}`.", ""])
    if "historical30" in payload:
        lines.extend(["The JSON also includes all historical 30-epoch outcomes and paired horizon interactions. "
                      "These cross-campaign differences are retrospective sensitivity results; "
                      "they are not an isolated randomized effect of training horizon.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--with-30", action="store_true", help="Require the complete historical 30-epoch comparison")
    args = parser.parse_args()
    out = args.out or args.campaign / "summary"
    if out.exists():
        raise FileExistsError("Use a fresh summary directory")
    provenance = []
    current, signatures = load_matrix(args.campaign, 60, provenance)
    payload = {"status": "completed", "matrix": {"models": list(MODELS), "seeds": list(SEEDS),
                                                  "epochs": 60, "external_cohorts": list(COHORTS),
                                                  "training_runs": 9, "external_evaluations": 27},
               "interpretation": "Retrospective sensitivity on three previously observed external cohorts; "
                                 "not independent farm/season validation and not an equal-compute experiment.",
               "metric_definitions": {"weed_miss_percent": "100 * (weed truth predicted background or crop) / all weed truth pixels",
                                      "crop_to_weed_percent": "100 * (crop truth predicted weed) / all crop truth pixels",
                                      "macro": "unweighted arithmetic mean across the three cohort-level metrics"},
               "horizon60": analyze(current)}
    if args.with_30:
        historical, _ = load_matrix(args.campaign, 30, provenance, signatures)
        payload["historical30"] = analyze(historical)
        payload["horizon_interaction_60_minus_30_of_KD_minus_SUP"] = horizon_interaction(current, historical)
        payload["historical_comparison_limitation"] = (
            "Historical 30-epoch and new 60-epoch runs belong to different campaigns. "
            "Same seed labels and verified within-campaign initialization pairing do not imply identical "
            "augmentation trajectories, software environments or an isolated causal horizon effect. "
            "The original seed-0 supervised run has no initialization digest; its historical initial-state "
            "pairing cannot be verified and is not asserted.")
    payload["provenance"] = provenance
    payload["analysis_source_sha256"] = digest(Path(__file__))
    payload["finished_utc"] = datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    (out / "summary.md").write_text(markdown(payload), encoding="utf-8")
    print(str((out / "summary.json").resolve()))


if __name__ == "__main__":
    main()
