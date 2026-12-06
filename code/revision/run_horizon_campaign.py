"""Freeze and run the reviewer-requested, complete 60-epoch training block."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("student_supervised", "student_kd_uniform", "student_kd_cwd")
SEEDS = (0, 1, 2)
COHORTS = ("cropandweed", "weedmap", "weedsgalore")
DEFAULT = ROOT / "results/reviewer_20261114_horizon_v1"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def prepare(campaign):
    if campaign.exists():
        raise FileExistsError("Preparation requires a fresh campaign directory")
    if shutil.disk_usage(ROOT).free < 2 * 1024 ** 3:
        raise RuntimeError("At least 2 GiB free disk is required before freezing")
    campaign.mkdir(parents=True)
    frozen = campaign / "frozen_code"
    shutil.copytree(ROOT / "code", frozen,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    teacher = ROOT / "results/real/phenobench_teachers_v1/sam_faa_logit_bce_seed0"
    teacher_config = read_json(teacher / "config.json")
    inference_files = ("model/teacher.py", "model/sam_wrapper.py", "model/faa.py")
    for relative in inference_files:
        archived = teacher / "source_archive" / relative
        if sha256(archived) != teacher_config["source_sha256"][relative]:
            raise ValueError(f"Teacher archived implementation changed: {relative}")
        shutil.copyfile(archived, frozen / relative)
    sam = ROOT / "weights/sam_vit_b_01ec64.pth"
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in (
        teacher / "result.json", teacher / "config.json", teacher / "last.pt",
        teacher / "dataset_manifest.json", teacher / "checkpoint_replay.json", sam)}
    protocol = {
        "schema_version": 1, "frozen_utc": utc_now(),
        "question": "Does a doubled training horizon alter source-to-external recipe selection?",
        "status": "frozen_before_new_training", "models": list(MODELS), "seeds": list(SEEDS),
        "epochs": 60, "batch_size": 4, "long_side": 512, "learning_rate": 0.0003,
        "optimizer": "AdamW; weight decay 0.0001; per-step polynomial exponent 0.9",
        "initialization": "from ImageNet initialization for every run; no 30+30 continuation",
        "training_data": "official PhenoBench train (1407); val (772) only after final epoch",
        "teacher": str(teacher), "sam_checkpoint": str(sam),
        "teacher_implementation": {
            "origin": "exact supervised-teacher source archive, copied only into frozen_code",
            "files": {name: teacher_config["source_sha256"][name] for name in inference_files}},
        "cohorts": list(COHORTS),
        "primary_endpoints": [
            "paired-seed KD minus supervised mIoU on each of three external cohorts",
            "equal-cohort external macro mIoU; all three seeds; Student-t 95% intervals",
            "source-selected recipe and external regret within this three-recipe set"],
        "secondary_endpoints": [
            "weed-miss and crop-to-weed pixel rates from native-grid confusion matrices",
            "60 versus existing 30-epoch KD-supervised differences, with batch-of-runs caveat",
            "actual training elapsed time, attempted/successful updates and AMP skips"],
        "stopping": "complete all nine runs; no target-dependent changes or extra seeds",
        "analysis_gate": "no new external evaluation until all nine training runs are complete",
        "interpretation": "retrospective sensitivity on known cohorts; not independent field validation",
        "budget_scope": "equal epochs and attempted updates, not equal wall-clock or FLOPs",
        "exclusions": ["reserved 710-image Experimental-beet cohort", "ACRE", "target tuning"],
        "failure_policy": "retain failed logs; exact checkpoint resume only; no result overwrites",
        "minimum_free_bytes_during_training": 1024 ** 3,
        "input_sha256": inputs,
        "frozen_source_sha256": {
            path.relative_to(frozen).as_posix(): sha256(path)
            for path in sorted(frozen.rglob("*")) if path.is_file()},
    }
    write_json(campaign / "protocol.json", protocol)
    print(json.dumps({"status": "prepared", "protocol_sha256": sha256(campaign / "protocol.json"),
                      "campaign": str(campaign)}, indent=2), flush=True)


def validate_protocol(campaign):
    protocol = read_json(campaign / "protocol.json")
    if (protocol["models"] != list(MODELS) or protocol["seeds"] != list(SEEDS)
            or protocol["epochs"] != 60 or protocol["cohorts"] != list(COHORTS)):
        raise ValueError("Campaign matrix differs from the frozen specification")
    for relative, expected in protocol["input_sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Campaign input changed: {relative}")
    frozen = campaign / "frozen_code"
    actual_files = {p.relative_to(frozen).as_posix() for p in frozen.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    if actual_files != set(protocol["frozen_source_sha256"]):
        raise ValueError("Frozen source inventory changed")
    for relative, expected in protocol["frozen_source_sha256"].items():
        if sha256(frozen / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    return protocol


def validate_completed(run, model, seed):
    result = read_json(run / "result.json")
    config = read_json(run / "config.json")
    if result["status"] != "completed":
        raise ValueError("Incomplete result")
    for key, expected in (("model", model), ("seed", seed), ("epochs", 60),
                          ("train_size", 1407), ("eval_size", 772)):
        if config[key] != expected or result[key] != expected:
            raise ValueError(f"Unexpected completed-run field: {key}")
    for filename, key in (("last.pt", "checkpoint_sha256"), ("config.json", "config_sha256"),
                          ("dataset_manifest.json", "manifest_sha256")):
        if sha256(run / filename) != result[key]:
            raise ValueError(f"Completed-run artifact changed: {filename}")
    history = read_json(run / "training.json")
    if [row["epoch"] for row in history] != list(range(1, 61)):
        raise ValueError("Training history is not a complete 60-epoch run")


def execute(command, logfile, receipt, environment):
    if receipt.exists():
        raise FileExistsError("Execution receipt already exists")
    started = time.perf_counter()
    row = {"command": command, "started_utc": utc_now()}
    write_json(receipt, {**row, "status": "running"})
    with logfile.open("x", encoding="utf-8") as stream:
        process = subprocess.run(command, cwd=ROOT, env=environment,
                                 stdout=stream, stderr=subprocess.STDOUT, check=False)
    row.update({"status": "completed" if process.returncode == 0 else "failed",
                "returncode": process.returncode, "finished_utc": utc_now(),
                "process_wall_seconds": time.perf_counter() - started,
                "log_sha256": sha256(logfile)})
    write_json(receipt, row)
    if process.returncode:
        raise RuntimeError(f"Experiment failed; retained log: {logfile}")


def train(campaign):
    protocol = validate_protocol(campaign)
    logs = campaign / "logs"
    logs.mkdir(exist_ok=True)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(campaign / "frozen_code/_vendor")
    environment["PYTHONUNBUFFERED"] = "1"
    for seed in SEEDS:
        for model in MODELS:
            run = campaign / "train" / model / f"seed{seed}"
            if (run / "result.json").exists():
                validate_completed(run, model, seed)
                continue
            if shutil.disk_usage(campaign).free < protocol["minimum_free_bytes_during_training"]:
                raise RuntimeError("Free disk fell below the recorded 1 GiB safety margin")
            command = [sys.executable, str(campaign / "frozen_code/scripts/run_public_baseline.py"),
                       "--dataset", "phenobench", "--data-root", str(ROOT / "data/PhenoBench"),
                       "--model", model, "--output", str(run), "--seed", str(seed),
                       "--epochs", "60", "--batch-size", "4", "--long-side", "512",
                       "--workers", "2", "--lr", "0.0003"]
            if model != "student_supervised":
                command += ["--teacher-run", protocol["teacher"],
                            "--sam-checkpoint", protocol["sam_checkpoint"]]
            if (run / "config.json").exists():
                if not (run / "last.pt").exists():
                    raise RuntimeError("Interrupted before first checkpoint; retain and inspect partial run")
                command += ["--resume"]
            attempt = len(list(logs.glob(f"{model}_seed{seed}_attempt*.json"))) + 1
            stem = f"{model}_seed{seed}_attempt{attempt}"
            print(json.dumps({"status": "launching", "model": model, "seed": seed,
                              "attempt": attempt, "utc": utc_now()}), flush=True)
            execute(command, logs / (stem + ".log"), logs / (stem + ".json"), environment)
            validate_completed(run, model, seed)
            print(json.dumps({"status": "run_completed", "model": model, "seed": seed}), flush=True)
    write_json(campaign / "training_matrix_complete.json", {
        "status": "completed", "runs": 9, "epochs_per_run": 60,
        "protocol_sha256": sha256(campaign / "protocol.json"), "finished_utc": utc_now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train"))
    parser.add_argument("--campaign", type=Path, default=DEFAULT)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    {"prepare": prepare, "train": train}[args.phase](campaign)


if __name__ == "__main__":
    main()
