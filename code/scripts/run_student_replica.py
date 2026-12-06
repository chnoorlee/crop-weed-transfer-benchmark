"""Freeze and launch the recorded fixed-teacher student seed replications.

The training runner is copied without edits. Its config and initialization
writes are checked before its first optimizer construction. These checks do
not replace final checkpoint, source-prediction or external verification.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

from cropandweed_transfer_common import check_hashes, digest, read_json, write_new
from student_replication_common import MODELS, validate_replica


PROTOCOL_SHA = "faeee660774c5637d3a6bfcd45861f35eb3ca5758fb29c51472f74e912a22fe5"
AUDIT_SHA = "4e757b6a1758a0a5714b27a4cce99a26e80a25f8b908d673b7dfabe8b22754b9"
REVIEW_SHA = "33ef68b4d7095d6d4aead4d1b1d407f317c71ef5dbcc1501962c1d4303c6895b"
RUNNER_SHA = "934c4dab7c74f6cc7bf3beb867232255f00c2b62e5da53ee776d7a770e87521c"
WEIGHTS_SHA = "8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04"
STUDY_RELATIVE = "results/real/phenobench_student_replication_v1"


def inventory(root):
    return {path.relative_to(root).as_posix(): digest(path)
            for path in sorted(root.rglob("*.py")) if "__pycache__" not in path.parts}


def validate_initialization(record, seed, expected):
    if record != {"model_state_sha256": expected, "seed": seed,
                  "scope": "model tensors before the first optimizer update"}:
        raise ValueError("Actual student initialization differs from the frozen seed reference")


class LaunchChecks:
    """Check the two existing runner writes; delegate their contents unchanged."""

    def __init__(self, run, reference, seed, initial_state, sources, writer, on_initialization):
        self.run = run.resolve()
        self.reference, self.seed = reference, seed
        self.initial_state, self.sources = initial_state, sources
        self.writer, self.on_initialization = writer, on_initialization
        self.config_checked = self.initialization_checked = False

    def check_config(self, config):
        validate_replica(config, self.reference)
        if config["seed"] != self.seed or config["source_sha256"] != self.sources:
            raise ValueError("Replica seed or source inventory differs from the frozen launch")
        self.config_checked = True

    def check_initialization(self, record):
        if not self.config_checked:
            raise ValueError("Configuration must be checked before initialization")
        validate_initialization(record, self.seed, self.initial_state)
        self.initialization_checked = True

    def __call__(self, path, record):
        if path.resolve().parent == self.run:
            if path.name == "config.json":
                self.check_config(record)
            elif path.name == "initialization.json":
                self.check_initialization(record)
            elif path.name in ("training.json", "result.json"):
                if not self.config_checked or not self.initialization_checked:
                    raise ValueError("Training output preceded the launch checks")
        self.writer(path, record)
        if path.resolve() == self.run / "initialization.json":
            self.on_initialization(record)


def freeze(args):
    import numpy as np
    import torch
    import run_public_baseline as runner

    workspace = args.workspace.resolve()
    code = workspace / "code"
    study = workspace / STUDY_RELATIVE
    if study.exists():
        raise FileExistsError("The replication study is never overwritten")
    if Path(__file__).resolve() != code / "scripts/run_student_replica.py":
        raise ValueError("Freeze from the workspace's reviewed implementation")
    paths = {
        "protocol": workspace / "research/PHENOBENCH_STUDENT_REPLICATION_PROTOCOL.md",
        "source_audit": workspace / "results/diagnostics/student_replication_source_audit_v2/audit.json",
        "source_review": workspace / "research/STUDENT_REPLICATION_SOURCE_REVIEW.md",
    }
    for name, expected in zip(paths, (PROTOCOL_SHA, AUDIT_SHA, REVIEW_SHA)):
        if digest(paths[name]) != expected:
            raise ValueError(f"Recorded replication evidence changed: {name}")
    if digest(code / "scripts/run_public_baseline.py") != RUNNER_SHA:
        raise ValueError("Reviewed training runner changed")
    audit = read_json(paths["source_audit"])
    check_hashes(code, audit["current_source_sha256"])
    references = {}
    for row in audit["references"]:
        run = Path(row["run"])
        config, result = read_json(run / "config.json"), read_json(run / "result.json")
        if (digest(run / "config.json") != row["reference_config_sha256"]
                or result["status"] != "completed" or config["seed"] != 0
                or config["model"] != row["model"]
                or result["config_sha256"] != row["reference_config_sha256"]
                or digest(run / "last.pt") != result["checkpoint_sha256"]):
            raise ValueError("Seed-0 reference artifacts changed")
        check_hashes(run / "source_archive", config["source_sha256"])
        references[row["model"]] = {"run": str(run), "config": config,
                                    "config_sha256": row["reference_config_sha256"],
                                    "checkpoint_sha256": result["checkpoint_sha256"]}
    if set(references) != set(MODELS):
        raise ValueError("All five seed-0 references are required")
    weights = Path(torch.hub.get_dir()) / "checkpoints/mobilenet_v3_large-8738ca79.pth"
    if not weights.is_file() or digest(weights) != WEIGHTS_SHA:
        raise ValueError("The recorded MobileNet weights must be cached and unchanged")
    torch.set_num_threads(2)
    initializations = {}
    for seed in (1, 2):
        hashes = {}
        for name in MODELS:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = runner.build_model(name, pretrained=True)
            if sum(parameter.numel() for parameter in model.parameters()) != 4507459:
                raise ValueError("Student parameter count changed")
            hashes[name] = runner.state_digest(model)
            del model
        if len(set(hashes.values())) != 1:
            raise ValueError("Student arms do not share initialization within a seed")
        initializations[str(seed)] = hashes
    sources = inventory(code)
    study.mkdir(parents=True)
    for relative in sources:
        destination = study / "frozen_code" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(code / relative, destination)
    if inventory(study / "frozen_code") != sources or inventory(code) != sources:
        raise ValueError("Source changed while freezing the study")
    evidence = {}
    for name, path in paths.items():
        destination = study / "protocol_evidence" / path.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, destination)
        evidence[destination.relative_to(study).as_posix()] = digest(path)
    plan = {"status": "frozen_before_seed_1_2_training", "workspace": str(workspace),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": sources, "protocol_evidence_sha256": evidence,
            "references": references, "initial_model_states": initializations,
            "initialization_scope": "CPU pre-training reference; actual launch tensors must match",
            "mobilenet_weights_path": str(weights), "mobilenet_weights_sha256": WEIGHTS_SHA,
            "order": [{"model": model, "seed": seed} for seed in (1, 2) for model in MODELS],
            "training_runner_changed": False,
            "launch_behavior": "Validate existing config/initialization writes before optimizer construction",
            "accuracy_evaluated": False}
    write_new(study / "study.json", plan)
    print(json.dumps({"status": plan["status"], "study": str(study),
                      "source_files": len(sources), "initial_model_states": initializations,
                      "accuracy_evaluated": False}, indent=2), flush=True)


def load_study(study):
    study = study.resolve()
    plan = read_json(study / "study.json")
    if (plan["status"] != "frozen_before_seed_1_2_training" or plan["accuracy_evaluated"]
            or study != Path(plan["workspace"]) / STUDY_RELATIVE
            or plan["order"] != [{"model": model, "seed": seed} for seed in (1, 2) for model in MODELS]
            or plan["source_sha256"]["scripts/run_public_baseline.py"] != RUNNER_SHA):
        raise ValueError("Unexpected frozen replication plan")
    if inventory(study / "frozen_code") != plan["source_sha256"]:
        raise ValueError("Frozen source inventory changed")
    check_hashes(study, plan["protocol_evidence_sha256"])
    if digest(plan["mobilenet_weights_path"]) != WEIGHTS_SHA:
        raise ValueError("Cached ImageNet weights changed")
    return plan


def launch(args):
    study = args.study.resolve()
    plan = load_study(study)
    frozen_script = study / "frozen_code/scripts/run_student_replica.py"
    if Path(__file__).resolve() != frozen_script:
        command = [sys.executable, "-u", str(frozen_script), "run", "--study", str(study),
                   "--model", args.model, "--seed", str(args.seed)]
        if args.resume:
            command.append("--resume")
        subprocess.run(command, check=True)
        return
    import run_public_baseline as runner

    workspace = Path(plan["workspace"])
    run = study / f"{args.model}_seed{args.seed}"
    reference = plan["references"][args.model]
    reference_path = Path(reference["run"]) / "config.json"
    if (digest(reference_path) != reference["config_sha256"]
            or read_json(reference_path) != reference["config"]):
        raise ValueError("Seed-0 configuration changed after freezing")
    position = plan["order"].index({"model": args.model, "seed": args.seed})
    for previous in plan["order"][:position]:
        previous_run = study / f"{previous['model']}_seed{previous['seed']}"
        result = read_json(previous_run / "result.json")
        receipt = read_json(previous_run / "replication_launch.json")
        if (result["status"] != "completed" or receipt["study_sha256"] != digest(study / "study.json")
                or result["model"] != previous["model"] or result["seed"] != previous["seed"]):
            raise ValueError("An earlier registered replica has not completed")
    initial_state = plan["initial_model_states"][str(args.seed)][args.model]
    receipt = {"status": "passed_before_optimizer", "model": args.model, "seed": args.seed,
               "study_sha256": digest(study / "study.json"),
               "reference_config_sha256": reference["config_sha256"],
               "model_state_sha256": initial_state, "runner_sha256": RUNNER_SHA,
               "launcher_sha256": digest(__file__), "training_recipe_unchanged_except_seed": True}

    def record_launch(_):
        write_new(run / "replication_launch.json", receipt)

    guard = LaunchChecks(run, reference["config"], args.seed, initial_state,
                         plan["source_sha256"], runner.write_json, record_launch)
    if args.resume:
        guard.check_config(read_json(run / "config.json"))
        guard.check_initialization(read_json(run / "initialization.json"))
        if read_json(run / "replication_launch.json") != receipt:
            raise ValueError("Original pre-update launch receipt changed")
    runner.write_json = guard
    command = [str(Path(runner.__file__).resolve()), "--dataset", "phenobench",
               "--data-root", str(workspace / "data/PhenoBench"), "--model", args.model,
               "--output", str(run), "--seed", str(args.seed), "--epochs", "30",
               "--batch-size", "4", "--long-side", "512", "--workers", "2", "--lr", "0.0003"]
    if args.model != "student_supervised":
        command += ["--teacher-run", reference["config"]["distillation"]["teacher"]["run"],
                    "--sam-checkpoint", str(workspace / "weights/sam_vit_b_01ec64.pth")]
    if args.resume:
        command.append("--resume")
    sys.argv = command
    runner.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("freeze")
    prepare.add_argument("--workspace", type=Path, default=Path.cwd())
    run = commands.add_parser("run")
    run.add_argument("--study", type=Path, required=True)
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--seed", type=int, choices=(1, 2), required=True)
    run.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    freeze(args) if args.command == "freeze" else launch(args)


if __name__ == "__main__":
    main()
