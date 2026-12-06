"""Freeze and finish the separate, complete 22-checkpoint Sorghum validation."""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import evaluate_sorghum as evaluation
from amend_sorghum import check_retained
from finish_horizon_campaign import run_logged, validate_logs
from prepare_sorghum import publish_json, verify_existing
from run_horizon_campaign import utc_now
from summarize_horizon import historical_paths


ROOT = evaluation.ROOT
DEFAULT = evaluation.CAMPAIGN
HORIZON = ROOT / "results/reviewer_20261114_horizon_v1"
DATA = ROOT / "data/UAVSorghum_v5"
DESIGN = ROOT / "research/REVIEWER_SORGHUM_PROTOCOL_20261115.md"
AMENDMENT = ROOT / "results/reviewer_20261115_sorghum_v1_retained_20261115/amendment.json"
EXECUTION_FILES = (
    "code/revision/finish_sorghum_campaign.py",
    "code/revision/finish_horizon_campaign.py",
    "code/revision/run_horizon_campaign.py",
)


def execution_sources():
    return {relative: evaluation.digest(ROOT / relative) for relative in EXECUTION_FILES}


def declared_models(campaign, horizon):
    rows = evaluation.expected_models()
    for row in rows:
        if row["family"] == "public":
            run = (horizon / "train" / row["model"] / f"seed{row['seed']}"
                   if row["epochs"] == 60 else historical_paths(row["model"], row["seed"]))
        elif row["family"] == "feature":
            run = ROOT / "results/revision/feature_cwd_sam" / f"seed{row['seed']}"
            relative = "model/cropdistill.py"
            snapshot = campaign / "feature_inference_snapshot"
            row["inference_snapshot"] = {
                "root": str(snapshot),
                "source_sha256": {relative: evaluation.digest(ROOT / "code" / relative)},
            }
        else:
            run = ROOT / "results/real/phenobench_teachers_v1/sam_faa_logit_bce_seed0"
        row["run"] = str(run.resolve())
    return rows


def prepare(campaign, data_root=DATA, horizon=HORIZON, amendment_path=AMENDMENT):
    """Freeze only after the original campaign and the native-data audit finish."""
    campaign, data_root, horizon = map(lambda path: Path(path).resolve(),
                                     (campaign, data_root, horizon))
    if campaign.exists():
        raise FileExistsError("Preserve the existing or partial Sorghum campaign")
    binding = {"path": str(horizon),
               "protocol_sha256": evaluation.digest(horizon / "protocol.json"),
               "completion_sha256": evaluation.digest(horizon / "campaign_complete.json")}
    evaluation.horizon_binding(binding)
    manifest = verify_existing(data_root)
    evaluation.cohort_frames(manifest)
    amendment_path = Path(amendment_path).resolve()
    check_retained(evaluation.read_json(amendment_path))
    sam = ROOT / "weights/sam_vit_b_01ec64.pth"
    protocol = {
        "schema_version": 2, "status": "frozen_before_amended_sorghum_inference",
        "implementation_amendment": {"path": str(amendment_path),
                                     "sha256": evaluation.digest(amendment_path)},
        "frozen_utc": utc_now(), "human_design": {"path": str(DESIGN),
                                                   "sha256": evaluation.digest(DESIGN)},
        "population": "all_canonical_unique_paired_frames_no_filter",
        "manifest": {"path": str(data_root / "manifest.json"),
                     "sha256": evaluation.digest(data_root / "manifest.json"),
                     "data_root": str(data_root)},
        "horizon_campaign": binding,
        "models": declared_models(campaign, horizon),
        "inference": evaluation.INFERENCE,
        "evaluator_sources": {name: evaluation.digest(ROOT / name)
                              for name in evaluation.SOURCE_FILES},
        "execution_sources": execution_sources(),
        "sam_checkpoint": {"path": str(sam.resolve()), "sha256": evaluation.digest(sam)},
        "primary_endpoints": {
            "mode": "native_tiles", "epochs": 60,
            "contrasts": ["student_kd_uniform minus student_supervised",
                          "student_kd_cwd minus student_supervised"],
            "outcome": "pooled native-pixel three-class mIoU percent",
            "uncertainty": "paired seeds 0,1,2; unadjusted 95% Student-t interval; df=2",
        },
        "secondary_endpoints": [
            "all original 30-epoch public-recipe contrasts",
            "feature CWD versus each other 30-epoch recipe",
            "both inference modes, all seeds, weed miss and crop-to-weed rates",
            "source-mean and per-seed selection/regret within each horizon",
            "descriptive original-split and growth-stage results; single teacher",
        ],
        "interpretation": [
            "separate public acquisition source; no author-collected field validation",
            "overlapping captures from one field do not establish independent farms",
            "Sorghum is not added to the original three-cohort macro endpoint",
            "30/60 comparisons retain cross-campaign and historical initialization caveats",
            evaluation.FEATURE_GAP,
            "Teacher-only whole-frame patch padding changes context; teacher is descriptive, not a selection candidate.",
        ],
        "failure_policy": "retain every failed or partial output; no silent rerun or overwrite",
        "analysis_gate": "all 44 evaluations and saved-mask CPU verifications before summary",
    }
    evaluation.validate_protocol(protocol)
    campaign.mkdir(parents=True)
    source_snapshot = campaign / "evaluator_source_snapshot"
    source_hashes = {**protocol["evaluator_sources"], **protocol["execution_sources"]}
    for relative, expected in source_hashes.items():
        destination = source_snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
        if evaluation.digest(destination) != expected:
            raise ValueError("V2 sources changed while freezing; retain the partial campaign")
    protocol["source_snapshot"] = {"root": str(source_snapshot), "files_sha256": source_hashes}
    snapshot_file = campaign / "feature_inference_snapshot/model/cropdistill.py"
    snapshot_file.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "code/model/cropdistill.py", snapshot_file)
    feature = next(row for row in protocol["models"] if row["family"] == "feature")
    snapshot_hash = feature["inference_snapshot"]["source_sha256"]["model/cropdistill.py"]
    if evaluation.digest(snapshot_file) != snapshot_hash:
        raise ValueError("Feature inference source changed while freezing")
    publish_json(campaign / "protocol.json", protocol)
    print(json.dumps({"status": "frozen", "campaign": str(campaign),
                      "protocol_sha256": evaluation.digest(campaign / "protocol.json")}), flush=True)
    return protocol


def check_execution_sources(protocol):
    if protocol.get("execution_sources") != execution_sources():
        raise ValueError("Sorghum orchestration implementation differs from the frozen protocol")
    human = protocol["human_design"]
    if evaluation.digest(Path(human["path"])) != human["sha256"]:
        raise ValueError("The pre-outcome human design changed")
    snapshot = protocol["source_snapshot"]
    expected = {**protocol["evaluator_sources"], **protocol["execution_sources"]}
    if snapshot["files_sha256"] != expected:
        raise ValueError("V2 source snapshot inventory differs")
    directory = Path(snapshot["root"])
    actual = {path.relative_to(directory).as_posix(): evaluation.digest(path)
              for path in directory.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError("V2 source snapshot changed")


def validate_prior_campaign(protocol):
    return check_retained(evaluation.read_json(
        evaluation.check_binding(protocol["implementation_amendment"])))


def validate_result(gate_path, gate, frames, row, mode):
    destination = evaluation.output_dir(gate_path, row["id"], mode)
    expected = {"started.json", "predictions", "result.json"}
    if {path.name for path in destination.iterdir()} - {"cpu_verification.json"} != expected:
        raise ValueError("An evaluation is partial or contains unexpected artifacts")
    payload = evaluation.read_json(destination / "result.json")
    binding = evaluation.provenance(gate_path, gate, row, mode)
    started = evaluation.read_json(destination / "started.json")
    if (payload.get("status") != "completed" or started.get("status") != "started"
            or any(payload.get(key) != value or started.get(key) != value
                   for key, value in binding.items())
            or payload.get("frame_count") != len(frames)
            or [frame["capture_id"] for frame in payload["frames"]]
            != [frame["capture_id"] for frame in frames]):
        raise ValueError("Evaluation identity, provenance or full frame coverage differs")
    return evaluation.digest(destination / "result.json")


def validate_verification(gate_path, gate, frames, row, mode):
    destination = evaluation.output_dir(gate_path, row["id"], mode)
    actual = evaluation.verify_saved(destination, frames, Path(gate["manifest"]["data_root"]),
                                     evaluation.provenance(gate_path, gate, row, mode))
    saved = evaluation.read_json(destination / "cpu_verification.json")
    if ({key: value for key, value in actual.items() if key != "verified_utc"}
            != {key: value for key, value in saved.items() if key != "verified_utc"}):
        raise ValueError("Saved CPU receipt differs from current native predictions and raw labels")
    return evaluation.digest(destination / "cpu_verification.json")


def validate_summary(campaign, gate_path):
    import summarize_sorghum as summary

    directory = campaign / "summary"
    if {path.name for path in directory.iterdir()} != {"summary.json", "summary.md"}:
        raise ValueError("Summary is partial or contains unexpected artifacts")
    with tempfile.TemporaryDirectory(prefix="sorghum_summary_check_") as folder:
        out = Path(folder) / "summary"
        previous = sys.argv
        try:
            sys.argv = ["summarize_sorghum.py", "--gate", str(gate_path), "--out", str(out)]
            with redirect_stdout(io.StringIO()):
                summary.main()
        finally:
            sys.argv = previous
        for name in ("summary.json", "summary.md"):
            if name.endswith(".json"):
                actual = evaluation.read_json(out / name)
                saved = evaluation.read_json(directory / name)
                if ({key: value for key, value in actual.items() if key != "finished_utc"}
                        != {key: value for key, value in saved.items() if key != "finished_utc"}):
                    raise ValueError("Summary differs from the full currently verified matrix")
            elif (out / name).read_bytes() != (directory / name).read_bytes():
                raise ValueError("Summary Markdown differs from its recomputed counterpart")
    return {name: evaluation.digest(directory / name) for name in ("summary.json", "summary.md")}


def finish(campaign):
    campaign = Path(campaign).resolve()
    protocol_path = campaign / "protocol.json"
    protocol = evaluation.read_json(protocol_path)
    check_execution_sources(protocol)
    validate_prior_campaign(protocol)
    gate_path = campaign / "gate.json"
    completion = campaign / "campaign_complete.json"
    if not gate_path.exists():
        if completion.exists():
            raise ValueError("Completed campaign lost its bound gate")
        evaluation.bind_gate(protocol_path, gate_path)
    gate, _, frames = evaluation.load_gate(gate_path, audit_data=True)
    logs = campaign / "execution_logs"
    logs.mkdir(exist_ok=True)
    environment = dict(os.environ)
    environment["PYTHONUNBUFFERED"] = "1"
    commands, results, verifications = {}, {}, {}
    script = ROOT / "code/revision/evaluate_sorghum.py"
    for operation in ("infer", "verify"):
        for mode in evaluation.MODES:
            for row in gate["models"]:
                identity = row["id"]
                command = [sys.executable, str(script), operation, "--gate", str(gate_path),
                           "--model-id", identity, "--mode", mode]
                stem = f"{operation}_{mode}_{identity}"
                commands[stem] = command
                destination = evaluation.output_dir(gate_path, identity, mode)
                artifact = destination / ("result.json" if operation == "infer" else "cpu_verification.json")
                if not artifact.exists():
                    if completion.exists() or (operation == "infer" and destination.exists()):
                        raise ValueError("Preserve the incomplete evaluation for inspection")
                    print(json.dumps({"status": "launching", "operation": operation,
                                      "model_id": identity, "mode": mode}), flush=True)
                    run_logged(command, stem, logs, environment)
                key = f"{mode}/{identity}"
                if operation == "infer":
                    results[key] = validate_result(gate_path, gate, frames, row, mode)
                else:
                    verifications[key] = validate_verification(gate_path, gate, frames, row, mode)
    command = [sys.executable, str(ROOT / "code/revision/summarize_sorghum.py"),
               "--gate", str(gate_path), "--out", str(campaign / "summary")]
    commands["summary"] = command
    if not (campaign / "summary").exists():
        if completion.exists():
            raise ValueError("Completed campaign lost its summary")
        run_logged(command, "summary", logs, environment)
    summary_hashes = validate_summary(campaign, gate_path)
    evaluation.load_gate(gate_path, audit_data=True)
    check_execution_sources(protocol)
    validate_prior_campaign(protocol)
    receipt = {"status": "completed", "gate_sha256": evaluation.digest(gate_path),
               "protocol_sha256": evaluation.digest(protocol_path),
               "evaluations": 44, "independent_cpu_verifications": 44,
               "result_sha256": results, "verification_sha256": verifications,
               "summary_sha256": summary_hashes,
               "execution_log_sha256": validate_logs(logs, commands)}
    if completion.exists():
        previous = evaluation.read_json(completion)
        if {key: value for key, value in previous.items() if key != "finished_utc"} != receipt:
            raise ValueError("Completed Sorghum campaign evidence changed")
    else:
        publish_json(completion, {**receipt, "finished_utc": utc_now()})
    print(json.dumps({"status": "completed", "receipt": str(completion)}), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "finish"))
    parser.add_argument("--campaign", type=Path, default=DEFAULT)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--horizon", type=Path, default=HORIZON)
    parser.add_argument("--amendment", type=Path, default=AMENDMENT)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.campaign, args.data_root, args.horizon, args.amendment)
    else:
        finish(args.campaign)


if __name__ == "__main__":
    main()
