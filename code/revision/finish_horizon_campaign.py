"""Verify and finish the complete horizon campaign without overwriting evidence."""

import argparse
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

from evaluate_horizon import (CAMPAIGN, CODE, COHORTS, EVALUATOR_SOURCES, EXPECTED_IMAGES,
                              MODELS, ROOT, SEEDS, digest, evaluation_provenance,
                              read_json, validate_training_matrix)
from run_horizon_campaign import execute, utc_now, write_json
import summarize_horizon as summary


POSTPROCESS_SOURCES = tuple(sorted(set(EVALUATOR_SOURCES) | {
    "revision/finish_horizon_campaign.py", "revision/run_horizon_campaign.py",
    "revision/summarize_horizon.py", "scripts/replay_public_checkpoint.py",
    "scripts/verify_public_results.py", "scripts/run_cropandweed_transfer.py"}))


def write_once(path, payload):
    if path.exists() or path.with_suffix(path.suffix + ".tmp").exists():
        raise FileExistsError(f"Preserve existing or partial receipt: {path}")
    write_json(path, payload)


def recorded_attempts(command, stem, logs):
    """Reject incomplete, changed or out-of-order numbered executions."""
    files = list(logs.glob(stem + "_attempt*"))
    entries = {}
    for path in files:
        match = re.fullmatch(re.escape(stem) + r"_attempt(\d+)\.(json|log)", path.name)
        if match is None:
            raise ValueError(f"Unexpected execution artifact: {path}")
        entries.setdefault(int(match.group(1)), set()).add(match.group(2))
    if sorted(entries) != list(range(1, len(entries) + 1)):
        raise ValueError("Missing numbered postprocessing attempt")
    rows = []
    for attempt, suffixes in sorted(entries.items()):
        if suffixes != {"json", "log"}:
            raise ValueError("Partial postprocessing log/receipt pair; retain it for inspection")
        base = logs / f"{stem}_attempt{attempt}"
        recorded = read_json(base.with_suffix(".json"))
        status = recorded.get("status")
        duration = recorded.get("process_wall_seconds")
        if (recorded.get("command") != command or status not in {"failed", "completed"}
                or not isinstance(recorded.get("returncode"), int)
                or (recorded["returncode"] == 0) != (status == "completed")
                or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 0
                or recorded.get("log_sha256") != digest(base.with_suffix(".log"))):
            raise ValueError("An execution receipt is unfinished, changed or inconsistent")
        if status == "completed" and attempt != len(entries):
            raise ValueError("A completed execution was repeated")
        rows.append(recorded)
    return rows


def run_logged(command, stem, logs, environment):
    """Retain every failed attempt; reject unfinished or completed executions."""
    rows = recorded_attempts(command, stem, logs)
    if rows and rows[-1]["status"] == "completed":
        raise ValueError("A completed execution cannot be silently repeated")
    base = logs / f"{stem}_attempt{len(rows) + 1}"
    execute(command, base.with_suffix(".log"), base.with_suffix(".json"), environment)


def validate_logs(logs, commands):
    for path in logs.iterdir():
        if (not path.is_file() or not any(re.fullmatch(re.escape(stem) + r"_attempt\d+\.(json|log)",
                                                      path.name) for stem in commands)):
            raise ValueError(f"Unexpected postprocessing log: {path}")
    for stem, command in commands.items():
        rows = recorded_attempts(command, stem, logs)
        if rows and rows[-1]["status"] != "completed":
            raise ValueError("Completed evidence has no successful final execution receipt")
    return {path.name: digest(path) for path in sorted(logs.iterdir())}


def validate_source_replay(run, source_result):
    replay = read_json(run / "checkpoint_replay.json")
    rows = replay.get("per_image", [])
    if (replay.get("status") != "passed" or replay.get("images") != 772
            or replay.get("different_pixels") != 0 or len(rows) != 772
            or len({row["name"] for row in rows}) != 772
            or any(row.get("different_pixels") != 0 for row in rows)
            or replay.get("checkpoint_sha256") != source_result["checkpoint_sha256"]
            or replay.get("config_sha256") != source_result["config_sha256"]):
        raise ValueError("Source replay is incomplete, differs from saved masks or binds another run")
    archived = digest(run / "checkpoint_replay_source.py")
    if (archived != replay.get("replay_source_sha256")
            or archived != digest(CODE / "scripts/replay_public_checkpoint.py")):
        raise ValueError("Source replay implementation changed")
    return digest(run / "checkpoint_replay.json")


def source_data_map(run):
    manifest = read_json(run / "dataset_manifest.json")
    return {row[kind]: row[kind + "_sha256"] for rows in manifest["splits"].values()
            for row in rows for kind in ("image", "label")}


def source_verification_path(campaign, model, seed):
    return campaign / "source_verification" / model / f"seed{seed}.json"


def create_source_verification(campaign, model, seed):
    gate = validate_training_matrix(campaign)
    run = campaign / "train" / model / f"seed{seed}"
    out = source_verification_path(campaign, model, seed)
    if out.exists() or out.with_suffix(".json.tmp").exists():
        raise FileExistsError("Preserve existing or partial independent source verification")
    sys.path.insert(0, str(CODE / "scripts"))
    from verify_public_results import verify_run
    import torch
    torch.set_num_threads(4)
    receipt, _ = verify_run(run, ROOT / "data/PhenoBench")
    payload = {"status": "passed", "training_matrix_gate": gate, "verification": receipt,
               "config_sha256": digest(run / "config.json"),
               "manifest_sha256": digest(run / "dataset_manifest.json"),
               "per_image_sha256": digest(run / "per_image.json"),
               "data_sha256": source_data_map(run),
               "verifier_sha256": digest(CODE / "scripts/verify_public_results.py"),
               "checked_utc": utc_now()}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_once(out, payload)


def validate_source_verification(campaign, model, seed, gate, cache):
    run = campaign / "train" / model / f"seed{seed}"
    path = source_verification_path(campaign, model, seed)
    payload = read_json(path)
    receipt = payload["verification"]
    result = read_json(run / "result.json")
    if (payload.get("status") != "passed" or payload.get("training_matrix_gate") != gate
            or payload.get("verifier_sha256") != digest(CODE / "scripts/verify_public_results.py")
            or payload.get("data_sha256") != source_data_map(run)
            or receipt.get("run") != str(run.resolve()) or receipt.get("model") != model
            or receipt.get("seed") != seed or receipt.get("result_sha256") != digest(run / "result.json")
            or receipt.get("checkpoint_sha256") != result["checkpoint_sha256"]
            or receipt.get("independent_confusion_exact_match") is not True):
        raise ValueError("Independent source verification identity or provenance changed")
    for name, key in (("config.json", "config_sha256"), ("dataset_manifest.json", "manifest_sha256"),
                      ("per_image.json", "per_image_sha256")):
        if payload.get(key) != digest(run / name):
            raise ValueError(f"Source verification artifact changed: {name}")
    predictions = receipt["prediction_files"]
    manifest = read_json(run / "dataset_manifest.json")
    expected = {"predictions/semantics/" + Path(row["image"]).stem + ".png"
                for row in manifest["splits"][result["eval_split"]]}
    if len(predictions) != 772 or {row["file"] for row in predictions} != expected or len(expected) != 772:
        raise ValueError("Independent source prediction inventory differs")
    bindings = [(ROOT / "data/PhenoBench", name, value) for name, value in payload["data_sha256"].items()]
    bindings += [(run, row["file"], row["sha256"]) for row in predictions]
    for base, relative, expected_hash in bindings:
        target = (base / relative).resolve()
        if not target.is_relative_to(base.resolve()):
            raise ValueError("Source verification path leaves its registered root")
        if target not in cache:
            cache[target] = digest(target)
        if cache[target] != expected_hash:
            raise ValueError(f"Source data or prediction changed: {target}")
    return digest(path)


def validate_external(path, run, model, seed, cohort, gate):
    _, _, payload = summary.load_external(path, model, seed, read_json(run / "result.json"), cohort)
    if (payload.get("run") != str(run.resolve()) or payload.get("images") != EXPECTED_IMAGES[cohort]
            or payload.get("source_result_sha256") != digest(run / "result.json")
            or payload.get("training_matrix_gate") != gate):
        raise ValueError("External result identity or complete-matrix binding differs")
    if {item.name for item in path.parent.iterdir()} != {"result.json"}:
        raise ValueError("External output contains partial or unexpected artifacts")
    return digest(path)


def validate_summary(campaign):
    directory = campaign / "summary"
    if {path.name for path in directory.iterdir()} != {"summary.json", "summary.md"}:
        raise ValueError("Summary directory is incomplete or contains unexpected artifacts")
    payload = read_json(directory / "summary.json")
    with tempfile.TemporaryDirectory(prefix="horizon_summary_check_") as temporary:
        out = Path(temporary) / "summary"
        previous_argv = sys.argv
        try:
            sys.argv = ["summarize_horizon.py", "--campaign", str(campaign), "--with-30", "--out", str(out)]
            with redirect_stdout(io.StringIO()):
                summary.main()
        finally:
            sys.argv = previous_argv
        canonical = read_json(out / "summary.json")
    if ({key: value for key, value in payload.items() if key != "finished_utc"}
            != {key: value for key, value in canonical.items() if key != "finished_utc"}):
        raise ValueError("Existing summary differs from the complete, currently validated evidence or interpretation")
    if (directory / "summary.md").read_text(encoding="utf-8") != summary.markdown(payload):
        raise ValueError("Summary Markdown differs from its validated JSON")
    return {name: digest(directory / name) for name in ("summary.json", "summary.md")}


def finish(campaign):
    campaign = Path(campaign).resolve()
    gate = validate_training_matrix(campaign)
    plan = {"training_matrix_gate": gate,
            "source_sha256": {name: digest(CODE / name) for name in POSTPROCESS_SOURCES},
            "external_provenance": {cohort: evaluation_provenance(cohort) for cohort in COHORTS},
            "order": "all nine source replays, then all 27 known-cohort evaluations, then complete 30/60 summary",
            "source_verification": "replay_public_checkpoint.verify_run independently hashes and rescores all saved masks with TorchMetrics"}
    plan_path = campaign / "postprocess_protocol.json"
    completion_path = campaign / "campaign_complete.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("Postprocessing code, data receipts or training matrix changed")
    elif completion_path.exists():
        raise ValueError("Completion receipt has no postprocessing protocol")
    else:
        write_once(plan_path, plan)
    logs = campaign / "postprocess_logs"
    logs.mkdir(exist_ok=True)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(campaign / "frozen_code/_vendor")
    environment["PYTHONUNBUFFERED"] = "1"
    replays, verifications, evaluations, commands = {}, {}, {}, {}
    for seed in SEEDS:
        for model in MODELS:
            run = campaign / "train" / model / f"seed{seed}"
            replay = run / "checkpoint_replay.json"
            replay_source = run / "checkpoint_replay_source.py"
            command = [sys.executable, str(CODE / "scripts/replay_public_checkpoint.py"),
                       "--run", str(run), "--data-root", str(ROOT / "data/PhenoBench")]
            stem = f"replay_{model}_seed{seed}"
            commands[stem] = command
            if not replay.exists() and not replay_source.exists():
                if completion_path.exists():
                    raise ValueError("A completed campaign lost a source replay")
                run_logged(command, stem, logs, environment)
            elif replay.exists() != replay_source.exists():
                raise ValueError("Partial source replay; preserve it for inspection")
            replays[f"{model}/seed{seed}"] = validate_source_replay(run, read_json(run / "result.json"))
    source_cache = {}
    for seed in SEEDS:
        for model in MODELS:
            out = source_verification_path(campaign, model, seed)
            command = [sys.executable, str(CODE / "revision/finish_horizon_campaign.py"),
                       "--campaign", str(campaign), "--verify-source", model, "--seed", str(seed)]
            stem = f"verify_{model}_seed{seed}"
            commands[stem] = command
            if not out.exists():
                if completion_path.exists() or out.with_suffix(".json.tmp").exists():
                    raise ValueError("Source verification is missing or partial; retain existing evidence")
                run_logged(command, stem, logs, environment)
            verifications[f"{model}/seed{seed}"] = validate_source_verification(
                campaign, model, seed, gate, source_cache)
    for cohort in COHORTS:
        for seed in SEEDS:
            for model in MODELS:
                run = campaign / "train" / model / f"seed{seed}"
                out = campaign / "external" / cohort / model / f"seed{seed}"
                command = [sys.executable, str(CODE / "revision/evaluate_horizon.py"),
                           "--campaign", str(campaign), "--model", model, "--seed", str(seed),
                           "--cohort", cohort]
                stem = f"external_{cohort}_{model}_seed{seed}"
                commands[stem] = command
                if not out.exists():
                    if completion_path.exists():
                        raise ValueError("A completed campaign lost an external evaluation")
                    run_logged(command, stem, logs, environment)
                evaluations[f"{cohort}/{model}/seed{seed}"] = validate_external(
                    out / "result.json", run, model, seed, cohort, gate)
    command = [sys.executable, str(CODE / "revision/summarize_horizon.py"),
               "--campaign", str(campaign), "--with-30"]
    commands["summary"] = command
    if not (campaign / "summary").exists():
        if completion_path.exists():
            raise ValueError("A completed campaign lost its summary")
        run_logged(command, "summary", logs, environment)
    summary_hashes = validate_summary(campaign)
    for target, expected_hash in source_cache.items():
        if digest(target) != expected_hash:
            raise ValueError(f"Source data or predictions changed during postprocessing: {target}")
    if validate_training_matrix(campaign) != gate or {
            "training_matrix_gate": gate,
            "source_sha256": {name: digest(CODE / name) for name in POSTPROCESS_SOURCES},
            "external_provenance": {cohort: evaluation_provenance(cohort) for cohort in COHORTS},
            "order": plan["order"], "source_verification": plan["source_verification"]} != plan:
        raise ValueError("Campaign inputs changed during postprocessing")
    receipt = {"status": "completed", "training_matrix_gate": gate,
               "postprocess_protocol_sha256": digest(plan_path), "source_replay_sha256": replays,
               "source_verification_sha256": verifications,
               "external_result_sha256": evaluations, "summary_sha256": summary_hashes,
               "postprocess_log_sha256": validate_logs(logs, commands)}
    if completion_path.exists():
        previous = read_json(completion_path)
        if {key: value for key, value in previous.items() if key != "finished_utc"} != receipt:
            raise ValueError("Completed campaign evidence changed")
    else:
        write_once(completion_path, {**receipt, "finished_utc": utc_now()})
    print(json.dumps({"status": "completed", "receipt": str(completion_path)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN)
    parser.add_argument("--verify-source", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, choices=SEEDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.verify_source is None) != (args.seed is None):
        parser.error("--verify-source and --seed must be supplied together")
    if args.verify_source is not None:
        create_source_verification(args.campaign.resolve(), args.verify_source, args.seed)
    else:
        finish(args.campaign)


if __name__ == "__main__":
    main()
