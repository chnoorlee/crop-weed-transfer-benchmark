"""Verify teacher checkpoint optimizer counts and generate a stability table."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from run_public_baseline import write_json
from dataset.public_agriculture import sha256


def inspect(run, training_only):
    record = json.loads((run / ("training_completion.json" if training_only else "result.json")).read_text())
    config = json.loads((run / "config.json").read_text())
    for filename, key in (("last.pt", "checkpoint_sha256"), ("config.json", "config_sha256")):
        if sha256(run / filename) != record[key]:
            raise ValueError(f"Changed artifact: {filename}")
    for relative, expected in config["source_sha256"].items():
        if sha256(run / "source_archive" / relative) != expected:
            raise ValueError(f"Source archive changed: {relative}")
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    history = json.loads((run / "training.json").read_text())
    stored_config = json.loads(json.dumps(saved["config"], allow_nan=False))
    if stored_config != config or saved["history"] != history or saved["epoch"] != config["epochs"]:
        raise ValueError("Incomplete or mismatched checkpoint")
    if [row["epoch"] for row in history] != list(range(1, config["epochs"] + 1)):
        raise ValueError("Incomplete training history")
    batches, remainder = divmod(config["train_size"], config["batch_size"])
    batches += int(remainder > 1)
    if any(row["step"] != row["epoch"] * batches for row in history):
        raise ValueError("Training updates do not match the recorded data and batch budget")
    if not all(torch.isfinite(value).all() for value in saved["model_state_dict"].values()):
        raise ValueError("Checkpoint contains nonfinite model state")
    optimizer_states = saved["optimizer"]["state"]
    if any(not torch.isfinite(value).all() for state in optimizer_states.values()
           for value in state.values() if torch.is_tensor(value)):
        raise ValueError("Checkpoint contains nonfinite optimizer state")
    steps = {float(value["step"]) for value in optimizer_states.values()}
    if len(steps) != 1:
        raise ValueError("Optimizer parameter step counts disagree")
    updates = steps.pop()
    if updates < 0 or not updates.is_integer():
        raise ValueError("Optimizer update count must be a nonnegative integer")
    updates = int(updates)
    attempts = saved["global_step"]
    if attempts != history[-1]["step"] or updates > attempts:
        raise ValueError("Invalid update count")
    scale = saved["scaler"]["scale"]
    log_skips = sum(row["amp_skipped_updates"] for row in history)
    if (any(not 0 <= row["amp_skipped_updates"] <= batches for row in history)
            or log_skips != attempts - updates or history[-1]["amp_scale"] != scale):
        raise ValueError("AMP history and optimizer checkpoint disagree")
    if "initialization_sha256" in saved:
        if (sha256(run / "initialization.json") != saved["initialization_sha256"]
                or record.get("initialization_sha256", saved["initialization_sha256"])
                != saved["initialization_sha256"]):
            raise ValueError("Initial-state record and checkpoint disagree")
    if training_only:
        if not config.get("training_only") or config["eval_size"] != 0 or config["eval_split"] is not None:
            raise ValueError("Expected training-only configuration")
        if (run / "result.json").exists() or (run / "predictions").exists():
            raise ValueError("The stability run must not contain held-out evaluation artifacts")
        if (record["attempted_updates"] != attempts or record["skipped_updates"] != attempts - updates
                or record["skipped_updates"] != sum(row["amp_skipped_updates"] for row in history)
                or record["final_amp_scale"] != scale):
            raise ValueError("Completion record and checkpoint disagree")
    return config, {"run": str(run.resolve()), "attempted_updates": attempts,
                    "optimizer_updates": updates, "skipped_updates": attempts - updates,
                    "final_amp_scale": scale, "all_model_state_finite": True,
                    "all_optimizer_state_finite": True,
                    "training_log_skips": log_skips,
                    "archived_python_files_verified": len(config["source_sha256"]),
                    "optimizer_parameter_states": len(saved["optimizer"]["state"]),
                    "checkpoint_sha256": record["checkpoint_sha256"],
                    "config_sha256": record["config_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--original-run", type=Path)
    mode.add_argument("--run", type=Path, help="Audit one completed public-data checkpoint")
    parser.add_argument("--fixed-run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.run:
        if args.fixed_run:
            parser.error("--fixed-run belongs to the original/fixed comparison")
        _, report = inspect(args.run, False)
        report["checked_utc"] = datetime.now(timezone.utc).isoformat()
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "checkpoint_integrity.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return
    if args.fixed_run is None:
        parser.error("--original-run requires --fixed-run")
    original_config, original = inspect(args.original_run, False)
    fixed_config, fixed = inspect(args.fixed_run, True)
    for key in ("dataset", "seed", "epochs", "batch_size", "long_side", "learning_rate",
                "weight_decay", "optimizer", "schedule", "augmentations", "manifest_sha256",
                "sam_checkpoint_sha256", "adapter_after_blocks_zero_based", "decoder", "boundary"):
        if original_config[key] != fixed_config[key]:
            raise ValueError(f"Training protocols differ: {key}")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"evidence_kind": "verified_training_stability_diagnostic", "original": original,
              "fixed": fixed, "accuracy_gain_evaluated": False,
              "checked_utc": datetime.now(timezone.utc).isoformat()}
    write_json(args.out / "verified_stability.json", report)
    latex = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Boundary BCE & Attempts & Updates & Skipped & Final scale \\", r"\midrule"]
    for name, row in (("FP16 probability", original), ("FP32 logit", fixed)):
        latex.append(f"{name} & {row['attempted_updates']} & {row['optimizer_updates']} & "
                     f"{row['skipped_updates']} & {row['final_amp_scale']:.8g}" + r" \\")
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    (args.out / "training_stability.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
