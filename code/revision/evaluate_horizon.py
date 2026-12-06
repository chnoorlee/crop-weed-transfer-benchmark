"""Evaluate the registered 60-epoch student matrix on three known cohorts."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
MODELS = ("student_supervised", "student_kd_uniform", "student_kd_cwd")
SEEDS = (0, 1, 2)
COHORTS = ("cropandweed", "weedmap", "weedsgalore")
CAMPAIGN = ROOT / "results/reviewer_20261114_horizon_v1"
EXPECTED_IMAGES = {"cropandweed": 605, "weedmap": 557, "weedsgalore": 26}
DATA_RECEIPTS = {
    "cropandweed": ("data/CropAndWeedTransfer-v1/cohort.json",
                    "data/CropAndWeedTransfer-v1/download_complete.json",
                    "results/real/cropandweed_transfer_data_v1/verification.json"),
    "weedmap": ("results/diagnostics/weedmap_tiles_v2/manifest.json",
                "results/diagnostics/weedmap_tiles_v2/receipt.json",
                "results/diagnostics/weedmap_label_semantics_v1/annotation_check.json",
                "results/real/weedmap_transfer_data_v1/cohort.json"),
    "weedsgalore": ("results/diagnostics/weedsgalore_audit_v1/manifest.json",
                     "results/diagnostics/weedsgalore_audit_v1/receipt.json"),
}
EVALUATOR_SOURCES = ("revision/evaluate_horizon.py", "revision/evaluate_revision.py",
                     "revision/train_revision.py", "model/cropdistill.py",
                     "scripts/cropandweed_transfer_common.py", "scripts/weedmap_transfer_common.py",
                     "scripts/weedsgalore_transfer_common.py", "scripts/audit_weedmap_tiles.py",
                     "scripts/audit_weedsgalore.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluation_provenance(cohort):
    return {"data_receipt_sha256": {name: digest(ROOT / name) for name in DATA_RECEIPTS[cohort]},
            "source_sha256": {name: digest(CODE / name) for name in EVALUATOR_SOURCES}}


def validate_run(run, epochs=60, model=None, seed=None):
    """Bind recorded source results to the final checkpoint and archived code."""
    run = Path(run)
    config, result = read_json(run / "config.json"), read_json(run / "result.json")
    if (result.get("status") != "completed"
            or result.get("evidence_kind") != "measured_public_data"):
        raise ValueError("A completed public-data run is required")
    if config.get("model") not in MODELS or config.get("seed") not in SEEDS:
        raise ValueError("Run is outside the registered model/seed matrix")
    if ((model is not None and config["model"] != model)
            or (seed is not None and config["seed"] != seed)):
        raise ValueError("Unexpected run identity")
    expected = {"dataset": "phenobench", "epochs": epochs, "batch_size": 4,
                "long_side": 512, "learning_rate": 0.0003, "optimizer": "AdamW",
                "weight_decay": 0.0001, "schedule": "per-step polynomial, exponent 0.9",
                "augmentations": "horizontal/vertical flips p=0.5",
                "train_size": 1407, "eval_size": 772, "eval_split": "val"}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Run differs from the fixed training protocol")
    for key in ("dataset", "model", "seed", "epochs", "train_size", "eval_size", "eval_split"):
        if result.get(key) != config[key]:
            raise ValueError(f"Result/config disagree: {key}")
    if result.get("classes") != ["background", "crop", "weed"]:
        raise ValueError("Unexpected class order")
    recipe = config.get("distillation")
    if config["model"] == "student_supervised":
        if recipe is not None:
            raise ValueError("Supervised control unexpectedly uses distillation")
    else:
        coefficient, temperature, boundary = ((1.0, 3.0, "uniform")
                                               if config["model"] == "student_kd_uniform"
                                               else (3.0, 4.0, None))
        if (not isinstance(recipe, dict) or recipe.get("coefficient") != coefficient
                or recipe.get("temperature") != temperature or recipe.get("boundary_kind") != boundary
                or recipe.get("feature_distillation") is not False
                or recipe.get("teacher_receives_same_augmented_input") is not True):
            raise ValueError("Distillation recipe differs from the registered comparison")
    bindings = [("last.pt", "checkpoint_sha256"), ("config.json", "config_sha256"),
                ("dataset_manifest.json", "manifest_sha256")]
    if epochs == 60 or "initialization_sha256" in result:
        bindings.append(("initialization.json", "initialization_sha256"))
    for filename, key in bindings:
        if digest(run / filename) != result.get(key):
            raise ValueError(f"Run artifact changed: {filename}")
    if config["manifest_sha256"] != result["manifest_sha256"]:
        raise ValueError("Config manifest binding differs")
    archive = (run / "source_archive").resolve()
    if not config.get("source_sha256") or "model/cropdistill.py" not in config["source_sha256"]:
        raise ValueError("Missing student inference source provenance")
    for relative, expected_hash in config["source_sha256"].items():
        source = (archive / relative).resolve()
        if not source.is_relative_to(archive) or digest(source) != expected_hash:
            raise ValueError(f"Archived training source changed: {relative}")
    history = read_json(run / "training.json")
    if len(history) != epochs or any(
            row.get("epoch") != index or row.get("step") != 352 * index
            for index, row in enumerate(history, 1)):
        raise ValueError("Incomplete or inconsistent fixed-horizon history")
    initialization = (read_json(run / "initialization.json") if "initialization_sha256" in result
                      else {"seed": config["seed"], "model_state_sha256": None,
                            "status": "not recorded in this historical run"})
    if initialization.get("seed") != config["seed"]:
        raise ValueError("Initialization seed differs")
    return config, result, history, initialization


def validate_training_matrix(campaign):
    """Refuse external evaluation until all nine frozen runs are validated."""
    from run_horizon_campaign import validate_completed, validate_protocol

    campaign = Path(campaign).resolve()
    completion = read_json(campaign / "training_matrix_complete.json")
    protocol_hash = digest(campaign / "protocol.json")
    if (completion.get("status") != "completed" or completion.get("runs") != 9
            or completion.get("epochs_per_run") != 60
            or completion.get("protocol_sha256") != protocol_hash):
        raise ValueError("The complete training matrix is not bound to the frozen protocol")
    protocol = validate_protocol(campaign)
    expected_sources = {name: value for name, value in protocol["frozen_source_sha256"].items()
                        if Path(name).suffix == ".py" and "__pycache__" not in Path(name).parts}
    teacher_path = (Path(protocol["teacher"]) / "last.pt").resolve()
    teacher_hashes = [value for name, value in protocol["input_sha256"].items()
                      if (ROOT / name).resolve() == teacher_path]
    if len(teacher_hashes) != 1:
        raise ValueError("The frozen protocol must bind exactly one teacher checkpoint")
    manifests, initializations, results = set(), {}, {}
    for seed in SEEDS:
        initializations[seed] = set()
        for model in MODELS:
            run = campaign / "train" / model / f"seed{seed}"
            validate_completed(run, model, seed)
            config, result, _, initialization = validate_run(run, 60, model, seed)
            if config["source_sha256"] != expected_sources:
                raise ValueError(f"Training sources differ from frozen protocol: {model}, seed {seed}")
            state_hash = initialization.get("model_state_sha256")
            if not isinstance(state_hash, str) or len(state_hash) != 64:
                raise ValueError("The complete matrix requires recorded initialization hashes")
            initializations[seed].add(state_hash)
            manifests.add(result["manifest_sha256"])
            if model != MODELS[0]:
                teacher_hash = config["distillation"].get("teacher", {}).get("checkpoint_sha256")
                if teacher_hash != teacher_hashes[0]:
                    raise ValueError("Training used a teacher outside the frozen protocol")
            results[f"{model}/seed{seed}"] = digest(run / "result.json")
        if len(initializations[seed]) != 1:
            raise ValueError(f"Student initializations are not paired for seed {seed}")
    if len(manifests) != 1:
        raise ValueError("The complete training matrix has inconsistent data manifests")
    return {"status": "passed", "training_runs": 9, "epochs_per_run": 60,
            "protocol_sha256": protocol_hash,
            "completion_sha256": digest(campaign / "training_matrix_complete.json"),
            "source_result_sha256": results,
            "paired_initialization_sha256": {str(seed): next(iter(values))
                                             for seed, values in initializations.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.run is None and (args.model is None or args.seed is None):
        parser.error("Supply --run, or both --model and --seed")
    args.campaign = args.campaign.resolve()
    matrix_gate = validate_training_matrix(args.campaign)
    run = args.run or args.campaign / "train" / args.model / f"seed{args.seed}"
    config, source_result, history, _ = validate_run(run, model=args.model, seed=args.seed)
    registered_run = args.campaign / "train" / config["model"] / f"seed{config['seed']}"
    if run.resolve() != registered_run.resolve():
        raise ValueError("Evaluation run is outside the validated training matrix")
    out = args.out or args.campaign / "external" / args.cohort / config["model"] / f"seed{config['seed']}"
    if out.exists():
        raise FileExistsError("Use a fresh external evaluation directory")
    sys.path.insert(0, str(CODE))
    sys.path.insert(0, str(CODE / "scripts"))
    sys.path.insert(0, str(CODE / "revision"))
    import numpy as np
    import torch
    import torchvision
    from model.cropdistill import SegFieldStudent
    import evaluate_revision as reference

    if not torch.cuda.is_available():
        raise RuntimeError("The recorded external protocol requires CUDA")
    if digest(CODE / "model/cropdistill.py") != config["source_sha256"]["model/cropdistill.py"]:
        raise ValueError("Student inference code differs from the training archive")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if saved.get("config") != config or saved.get("epoch") != 60:
        raise ValueError("Checkpoint is not the final registered configuration")
    if saved.get("initialization_sha256") != source_result["initialization_sha256"]:
        raise ValueError("Checkpoint initialization binding differs")
    if saved.get("history") != history or saved.get("global_step") != 60 * 352:
        raise ValueError("Checkpoint and recorded training history differ")
    model = SegFieldStudent(num_classes=3, pretrained=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    del saved
    model = model.cuda().eval()
    provenance = evaluation_provenance(args.cohort)
    out.mkdir(parents=True)
    result, groups, images = getattr(reference, args.cohort)(model, out)
    if len(images) != EXPECTED_IMAGES[args.cohort]:
        raise ValueError("External cohort size differs from the registered cohort")
    if evaluation_provenance(args.cohort) != provenance:
        raise ValueError("External data receipts or evaluator sources changed during evaluation")
    payload = {"status": "completed", "evidence_kind": "horizon_known_cohort_evaluation",
               "run": str(run.resolve()), "model": config["model"], "seed": config["seed"],
               "epochs": 60, "cohort": args.cohort, "images": len(images),
               "checkpoint_sha256": source_result["checkpoint_sha256"],
               "config_sha256": source_result["config_sha256"],
               "source_result_sha256": digest(run / "result.json"),
               "training_matrix_gate": matrix_gate,
               **provenance,
               "metrics": result,
               "per_group": {key: reference.metrics(np.asarray(value)) for key, value in sorted(groups.items())},
               "per_image": images,
               "inference": {"input_hw": list(reference.INPUT_HW[args.cohort]),
                             "normalization_mean": reference.MEAN, "normalization_std": reference.STD,
                             "precision": "AMP FP16", "target_tuning": False,
                             "scoring": "native grid; FP32 bilinear logits before argmax"},
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
                               "gpu": torch.cuda.get_device_name(0)},
               "finished_utc": datetime.now(timezone.utc).isoformat()}
    temporary = out / "result.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(out / "result.json")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
