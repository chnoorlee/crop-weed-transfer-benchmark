"""Prepare and validate the CEA 24-run matched-update PhenoBench campaign."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

from evaluate_horizon import DATA_RECEIPTS
from run_horizon_campaign import execute, read_json, sha256, utc_now, write_json


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "results/cea_matched_fp32_v1"
DATA = ROOT / "data/PhenoBench"
TEACHER = ROOT / "results/real/phenobench_teachers_v1/sam_faa_logit_bce_seed0"
SAM = ROOT / "weights/sam_vit_b_01ec64.pth"
TEACHER_FILES = ("result.json", "config.json", "last.pt", "dataset_manifest.json",
                 "checkpoint_replay.json")
TEACHER_INFERENCE = ("model/teacher.py", "model/sam_wrapper.py", "model/faa.py")
MODELS = ("student_supervised", "student_kd_uniform", "student_kd_cwd")
SEEDS = tuple(range(3100, 3108))
COHORTS = ("cropandweed", "weedmap", "weedsgalore")
EPOCHS, BATCH_SIZE, WORKERS, LONG_SIDE, LR = 60, 4, 2, 512, 0.0003
TRAIN_SIZE, VAL_SIZE = 1407, 772
STEPS_PER_EPOCH = (TRAIN_SIZE + BATCH_SIZE - 1) // BATCH_SIZE
STEPS = STEPS_PER_EPOCH * EPOCHS
RUNS = tuple((model, seed) for seed in SEEDS for model in MODELS)
ENVIRONMENT_FIELDS = ("python", "torch", "torchvision", "cuda", "cudnn", "gpu",
                      "gpu_memory_bytes", "platform")
MIN_FREE_BYTES = 2 * 1024 ** 3


def specification():
    return {"models": list(MODELS), "seeds": list(SEEDS), "train_size": TRAIN_SIZE,
            "val_size": VAL_SIZE, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "data_workers": WORKERS, "long_side": LONG_SIDE, "learning_rate": LR,
            "steps_per_epoch": STEPS_PER_EPOCH, "successful_updates_per_run": STEPS,
            "student_training_precision": "FP32, TF32 disabled",
            "optimizer": "AdamW", "weight_decay": 0.0001,
            "schedule": "per-step polynomial, exponent 0.9",
            "teacher_inference": "frozen, FP16 autocast, microbatch 1",
            "source_eval": "official PhenoBench val, final checkpoint, AMP FP16",
            "external_cohorts": list(COHORTS),
            "primary_endpoint": "equal-cohort macro mIoU, paired recipe minus supervised contrasts",
            "recipe_selection": "maximum mean final-checkpoint source mIoU over the eight seeds",
            "secondary_endpoints": ["cohort mIoU", "weed miss", "crop-to-weed", "external selection regret"],
            "pairing": "same initial model tensors, worker seeds and batch order per seed",
            "analysis_gate": "validate all 24 runs before external evaluation",
            "budget_scope": "matched data exposures and updates; report wall time separately"}


def command(campaign, model, seed):
    run = campaign / "train" / model / f"seed{seed}"
    args = [sys.executable, str(campaign / "frozen_code/scripts/run_public_baseline.py"),
            "--dataset", "phenobench", "--data-root", str(DATA), "--model", model,
            "--output", str(run), "--seed", str(seed), "--epochs", str(EPOCHS),
            "--batch-size", str(BATCH_SIZE), "--workers", str(WORKERS),
            "--long-side", str(LONG_SIDE), "--lr", str(LR), "--strict-fp32"]
    if model != MODELS[0]:
        args += ["--teacher-run", str(TEACHER), "--sam-checkpoint", str(SAM)]
    return args


def inventory(root):
    return {item.relative_to(root).as_posix(): sha256(item)
            for item in sorted(root.rglob("*")) if item.is_file()
            and "__pycache__" not in item.parts and item.suffix != ".pyc"}


def inspect_inputs():
    teacher_config = read_json(TEACHER / "config.json")
    teacher_result = read_json(TEACHER / "result.json")
    expected_teacher = {"model": "sam_faa_logit_bce", "dataset": "phenobench", "seed": 0,
                        "train_size": TRAIN_SIZE, "eval_size": VAL_SIZE, "eval_split": "val"}
    if any(teacher_config.get(key) != value or teacher_result.get(key) != value
           for key, value in expected_teacher.items()):
        raise ValueError("Teacher does not match the fixed PhenoBench recipe")
    if teacher_config["long_side"] != LONG_SIDE or teacher_result["status"] != "completed":
        raise ValueError("Teacher is incomplete or uses a different input geometry")
    files = [TEACHER / name for name in TEACHER_FILES]
    files += [TEACHER / "source_archive" / name for name in teacher_config["source_sha256"]]
    files += [SAM, DATA / "source.json"]
    hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in files}
    for filename, key in (("last.pt", "checkpoint_sha256"), ("config.json", "config_sha256"),
                          ("dataset_manifest.json", "manifest_sha256")):
        if hashes[(TEACHER / filename).relative_to(ROOT).as_posix()] != teacher_result[key]:
            raise ValueError(f"Teacher artifact changed: {filename}")
    if hashes[SAM.relative_to(ROOT).as_posix()] != teacher_config["sam_checkpoint_sha256"]:
        raise ValueError("Official SAM weights changed")
    replay = read_json(TEACHER / "checkpoint_replay.json")
    if (replay["status"] != "passed" or replay["different_pixels"] != 0
            or replay["images"] != VAL_SIZE
            or any(replay[key] != teacher_result[key] for key in ("checkpoint_sha256", "config_sha256"))):
        raise ValueError("Teacher has no matching full checkpoint replay")
    for name, expected in teacher_config["source_sha256"].items():
        path = TEACHER / "source_archive" / name
        if hashes[path.relative_to(ROOT).as_posix()] != expected:
            raise ValueError(f"Teacher source archive changed: {name}")
    manifest = read_json(TEACHER / "dataset_manifest.json")
    if read_json(DATA / "source.json") != manifest["source"]:
        raise ValueError("PhenoBench source receipt differs from the teacher record")
    for split, count in (("train", TRAIN_SIZE), ("val", VAL_SIZE)):
        records = manifest["splits"][split]
        if len(records) != count or {path.relative_to(DATA).as_posix() for path in
                                    (DATA / split / "images").glob("*.png")} != {
                row["image"] for row in records}:
            raise ValueError(f"PhenoBench image inventory differs for {split}")
        for row in records:
            for key in ("image", "label"):
                if sha256(DATA / row[key]) != row[f"{key}_sha256"]:
                    raise ValueError(f"PhenoBench {key} changed: {row[key]}")
    return hashes


def external_receipt_hashes():
    return {name: sha256(ROOT / name) for cohort in COHORTS for name in DATA_RECEIPTS[cohort]}


def prepare(campaign, dry_run=False):
    if campaign.exists():
        raise FileExistsError("Preparation requires a fresh campaign directory")
    hashes = inspect_inputs()
    receipts = external_receipt_hashes()
    if dry_run:
        print(json.dumps({"status": "verified_inputs_no_training", "specification": specification(),
                          "external_data_receipt_sha256": receipts, "run_count": len(RUNS),
                          "commands": [command(campaign, *row) for row in RUNS]},
                         indent=2))
        return
    campaign.mkdir(parents=True)
    frozen = campaign / "frozen_code"
    shutil.copytree(ROOT / "code", frozen,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    for name in TEACHER_INFERENCE:
        shutil.copyfile(TEACHER / "source_archive" / name, frozen / name)
    write_json(campaign / "protocol.json", {"frozen_utc": utc_now(), "specification": specification(),
                                           "input_sha256": hashes, "external_data_receipt_sha256": receipts,
                                           "source_sha256": inventory(frozen)})
    print(json.dumps({"status": "prepared", "campaign": str(campaign),
                      "protocol_sha256": sha256(campaign / "protocol.json")}))


def validate_protocol(campaign):
    protocol = read_json(campaign / "protocol.json")
    if protocol["specification"] != specification():
        raise ValueError("The frozen campaign matrix or recipe changed")
    if protocol["input_sha256"] != inspect_inputs():
        raise ValueError("Frozen input hashes changed")
    if protocol["external_data_receipt_sha256"] != external_receipt_hashes():
        raise ValueError("Frozen external cohort receipts changed")
    if protocol["source_sha256"] != inventory(campaign / "frozen_code"):
        raise ValueError("Frozen source files changed")
    return protocol


def validate_history(history):
    if len(history) != EPOCHS:
        raise ValueError("Incomplete fixed-horizon update history")
    order = []
    for epoch, row in enumerate(history, 1):
        expected = {"epoch": epoch, "step": epoch * STEPS_PER_EPOCH,
                    "successful_updates": epoch * STEPS_PER_EPOCH, "samples_seen": TRAIN_SIZE,
                    "amp_skipped_updates": 0, "amp_scale": None}
        if any(key not in row or row[key] != value for key, value in expected.items()):
            raise ValueError(f"Data exposure or successful update mismatch at epoch {epoch}")
        digest = row["sample_order_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or bytes.fromhex(digest).hex() != digest:
            raise ValueError("Missing or invalid batch-order digest")
        order.append(digest)
    return tuple(order)


def validate_run(run, model, seed, protocol):
    result, config = read_json(run / "result.json"), read_json(run / "config.json")
    protocol_config = specification()
    keys = ("epochs", "batch_size", "data_workers", "long_side", "learning_rate", "schedule",
            "train_size", "optimizer", "weight_decay", "student_training_precision")
    expected_config = {key: protocol_config[key] for key in keys}
    identity = {"dataset": "phenobench", "model": model, "seed": seed, "eval_split": "val",
                "epochs": EPOCHS, "train_size": TRAIN_SIZE, "eval_size": VAL_SIZE}
    expected_config.update(identity, reject_nonfinite_gradients=True,
                           source_evaluation_precision="AMP FP16",
                           selection="final epoch, fixed budget; no held-out checkpoint selection")
    expected_result = dict(identity, status="completed", evidence_kind="measured_public_data",
                           attempted_updates=STEPS, successful_updates=STEPS,
                           classes=["background", "crop", "weed"])
    for payload, expected in ((config, expected_config), (result, expected_result)):
        if any(payload.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Run identity or fixed recipe differs: {run}")
    bound_files = {"last.pt": "checkpoint_sha256", "initialization.json": "initialization_sha256",
                   "training.json": "training_sha256", "config.json": "config_sha256",
                   "dataset_manifest.json": "manifest_sha256"}
    for filename, key in bound_files.items():
        if sha256(run / filename) != result[key]:
            raise ValueError(f"Result artifact changed: {run / filename}")
    if (result["manifest_sha256"] != config["manifest_sha256"]
            or read_json(run / "dataset_manifest.json") != read_json(TEACHER / "dataset_manifest.json")):
        raise ValueError("Run used a different PhenoBench manifest")
    expected_sources = {name: digest for name, digest in protocol["source_sha256"].items()
                        if Path(name).suffix == ".py"}
    if config["source_sha256"] != expected_sources or inventory(run / "source_archive") != expected_sources:
        raise ValueError("Run used different training code")
    recipe = config.get("distillation")
    if model == MODELS[0]:
        if recipe is not None:
            raise ValueError("Supervised arm unexpectedly used a teacher")
    else:
        coefficient, temperature, boundary = (1.0, 3.0, "uniform") if model == MODELS[1] else (3.0, 4.0, None)
        expected_teacher = protocol["input_sha256"][(TEACHER / "last.pt").relative_to(ROOT).as_posix()]
        if (recipe["coefficient"] != coefficient or recipe["temperature"] != temperature
                or recipe["boundary_kind"] != boundary or recipe["feature_distillation"] is not False
                or recipe["teacher_receives_same_augmented_input"] is not True
                or recipe["teacher"]["checkpoint_sha256"] != expected_teacher):
            raise ValueError("Run used a different distillation recipe")
    initialization = read_json(run / "initialization.json")
    if initialization["seed"] != seed or len(initialization["model_state_sha256"]) != 64:
        raise ValueError("Missing or mismatched initialized student state digest")
    environment = read_json(run / "environment.json")
    return {"initialization": initialization["model_state_sha256"],
            "sample_order": validate_history(read_json(run / "training.json")),
            "runtime": tuple(environment[field] for field in ENVIRONMENT_FIELDS),
            "result_sha256": sha256(run / "result.json")}


def validate_matrix(campaign, protocol):
    runs = {}
    for model, seed in RUNS:
        runs[model, seed] = validate_run(campaign / "train" / model / f"seed{seed}", model, seed, protocol)
    if len({row["runtime"] for row in runs.values()}) != 1:
        raise ValueError("Run environments differ across the campaign")
    for seed in SEEDS:
        for key in ("initialization", "sample_order"):
            if len({runs[model, seed][key] for model in MODELS}) != 1:
                raise ValueError(f"Paired {key} differs for seed {seed}")
    if len({runs[MODELS[0], seed]["initialization"] for seed in SEEDS}) != len(SEEDS):
        raise ValueError("Distinct seeds produced duplicate model initializations")
    return {"status": "validated_training_matrix", "runs": len(RUNS), "epochs_per_run": EPOCHS,
            "successful_updates_per_run": STEPS, "protocol_sha256": sha256(campaign / "protocol.json"),
            "source_result_sha256": {f"{model}/seed{seed}": runs[model, seed]["result_sha256"]
                                     for model, seed in RUNS}}


def train(campaign, protocol):
    logs = campaign / "logs"
    logs.mkdir(exist_ok=True)
    environment = dict(os.environ, PYTHONPATH=str(campaign / "frozen_code/_vendor"), PYTHONUNBUFFERED="1")
    lock = campaign / "training.lock"
    with lock.open("x", encoding="utf-8") as lease:
        lease.write(str(os.getpid()))
    try:
        for model, seed in RUNS:
            run = campaign / "train" / model / f"seed{seed}"
            if (run / "result.json").exists():
                validate_run(run, model, seed, protocol)
                continue
            if shutil.disk_usage(campaign).free < MIN_FREE_BYTES:
                raise RuntimeError("Campaign disk has less than 2 GiB free")
            args = command(campaign, model, seed)
            if run.exists():
                if not (run / "last.pt").is_file():
                    raise RuntimeError(f"Interrupted before first checkpoint. Preserve and inspect {run}")
                args += ["--resume"]
            attempts = list(logs.glob(f"{model}_seed{seed}_attempt*.json"))
            stem = f"{model}_seed{seed}_attempt{len(attempts) + 1}"
            print(json.dumps({"status": "launching", "model": model, "seed": seed, "utc": utc_now()}),
                  flush=True)
            execute(args, logs / f"{stem}.log", logs / f"{stem}.json", environment)
            validate_run(run, model, seed, protocol)
        receipt = validate_matrix(campaign, protocol)
        write_json(campaign / "training_matrix_complete.json", receipt)
        print(json.dumps(receipt, indent=2))
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "validate"))
    parser.add_argument("--campaign", type=Path, default=DEFAULT)
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs and print commands without writing")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.phase == "prepare":
        prepare(campaign, dry_run=args.dry_run)
        return
    if args.dry_run:
        parser.error("--dry-run is available for prepare only")
    protocol = validate_protocol(campaign)
    if args.phase == "train":
        train(campaign, protocol)
    else:
        receipt = validate_matrix(campaign, protocol)
        if read_json(campaign / "training_matrix_complete.json") != receipt:
            raise ValueError("The saved matrix receipt does not match the validated results")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
