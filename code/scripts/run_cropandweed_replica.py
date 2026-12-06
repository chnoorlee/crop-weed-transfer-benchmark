"""Evaluate a verified student replica on the unchanged CropAndWeed cohort.

The inference and independent recount follow the seed-0 CWD runner. New gates
bind each seed-1/2 source checkpoint to the frozen replication study.
"""

import argparse
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms import functional as TF
import yaml

from cropandweed_transfer_common import (COHORT_SHA, INFERENCE, add_session, check_hashes,
    digest, exact_files, label_confusion, load_data, load_gate, metrics, now, read_json,
    session_records, validate_replay, write_new)
from run_cropandweed_transfer import archived_runner
from run_student_replica import load_study, validate_initialization
from student_replication_common import MODELS, validate_replica


STUDY_SHA = "d5f0c0be87ab0257e6d9487b2a89a976cc7d8d151c7f6bf381b285b259a0cfa3"
BASE_GATE_SHA = "2df399599b4f3ab9d7fe2a6cdd6809fb08b0181466292146a60116f300fd2d79"
SOURCE_FILES = ("run_cropandweed_replica.py", "run_cropandweed_transfer.py",
                "cropandweed_transfer_common.py", "run_student_replica.py",
                "student_replication_common.py", "verify_public_results.py",
                "summarize_teacher_stability.py")


def validate_source(config, result, initialization, launch, study):
    name, seed = config["model"], config["seed"]
    if name not in MODELS or type(seed) is not int or seed not in (1, 2):
        raise ValueError("Expected a registered student seed-1/2 replica")
    validate_replica(config, study["references"][name]["config"])
    if (result["status"] != "completed" or result["model"] != name or result["seed"] != seed
            or result["parameters"] != 4507459 or result["jetson_evaluated"]
            or result["distillation_evaluated"] != (name != "student_supervised")
            or config["source_sha256"] != study["source_sha256"]):
        raise ValueError("Replica result or executed source differs from the frozen study")
    expected = study["initial_model_states"][str(seed)][name]
    validate_initialization(initialization, seed, expected)
    if (launch["status"] != "passed_before_optimizer" or launch["study_sha256"] != STUDY_SHA
            or launch["model"] != name or launch["seed"] != seed
            or launch["model_state_sha256"] != expected
            or launch["reference_config_sha256"] != study["references"][name]["config_sha256"]
            or launch["runner_sha256"] != study["source_sha256"]["scripts/run_public_baseline.py"]
            or launch["launcher_sha256"] != study["source_sha256"]["scripts/run_student_replica.py"]
            or not launch["training_recipe_unchanged_except_seed"]):
        raise ValueError("Actual replica launch is not bound to the frozen study")


def prepare(args):
    from verify_public_results import verify_run
    from summarize_teacher_stability import inspect

    if args.out.exists():
        raise FileExistsError("Replica inference gates are not overwritten")
    if digest(args.study / "study.json") != STUDY_SHA or digest(args.base_gate) != BASE_GATE_SHA:
        raise ValueError("Frozen study or original transfer gate changed")
    study = load_study(args.study)
    base = load_gate(args.base_gate)
    receipt, config = verify_run(args.run, args.source_data_root)
    result = read_json(args.run / "result.json")
    validate_source(config, result, read_json(args.run / "initialization.json"),
                    read_json(args.run / "replication_launch.json"), study)
    validate_replay(read_json(args.run / "checkpoint_replay.json"), result)
    _, integrity = inspect(args.run, False)
    if integrity["attempted_updates"] != 10560:
        raise ValueError("Replica did not complete the fixed training budget")
    official_path = args.run / "official_evaluation/all/eval_semantics.yaml"
    official = yaml.safe_load(official_path.read_text(encoding="utf-8"))
    expected = dict(zip(("soil", "crop", "weed"), receipt["per_class_IoU_percent"]))
    expected["mIoU"] = receipt["mIoU_percent"]
    if any(abs(official[key] - value) > 0.005001 for key, value in expected.items()):
        raise ValueError("Official source evaluation disagrees")
    files = ("last.pt", "config.json", "result.json", "dataset_manifest.json", "training.json",
             "checkpoint_replay.json", "official_evaluation/all/eval_semantics.yaml",
             "initialization.json", "replication_launch.json")
    gate = {"status": "ready", "study": "fixed_teacher_student_replication_v1",
            "prepared_utc": now(), "study_directory": str(args.study.resolve()),
            "study_sha256": STUDY_SHA, "base_gate": str(args.base_gate.resolve()),
            "base_gate_sha256": BASE_GATE_SHA, "cohort_sha256": COHORT_SHA, "inference": INFERENCE,
            "model": config["model"], "seed": config["seed"], "run": str(args.run.resolve()),
            "source_metrics": {key: receipt[key] for key in ("mIoU_percent", "per_class_IoU_percent")},
            "source_integrity": integrity,
            "source_artifacts": {name: digest(args.run / name) for name in files},
            "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in SOURCE_FILES},
            "seed_zero_external_results_already_known": True, "target_tuning": False,
            "data_verification_sha256": digest(base["data_verification"])}
    write_new(args.out, gate)
    print(f"Prepared {config['model']} seed {config['seed']}; no external inference", flush=True)


def load_replica_gate(path):
    gate = read_json(path)
    if (gate["status"] != "ready" or gate["study"] != "fixed_teacher_student_replication_v1"
            or gate["model"] not in MODELS or type(gate["seed"]) is not int or gate["seed"] not in (1, 2)
            or gate["study_sha256"] != STUDY_SHA or gate["base_gate_sha256"] != BASE_GATE_SHA
            or gate["cohort_sha256"] != COHORT_SHA or gate["inference"] != INFERENCE
            or gate["target_tuning"] or not gate["seed_zero_external_results_already_known"]
            or set(gate["source_sha256"]) != set(SOURCE_FILES)):
        raise ValueError("Invalid external replica gate")
    if digest(Path(gate["study_directory"]) / "study.json") != STUDY_SHA or digest(gate["base_gate"]) != BASE_GATE_SHA:
        raise ValueError("Frozen study or original transfer gate changed")
    study, base = load_study(Path(gate["study_directory"])), load_gate(gate["base_gate"])
    if digest(base["data_verification"]) != gate["data_verification_sha256"]:
        raise ValueError("Original external data receipt changed")
    check_hashes(Path(__file__).parent, gate["source_sha256"])
    run = Path(gate["run"])
    check_hashes(run, gate["source_artifacts"])
    config, result = read_json(run / "config.json"), read_json(run / "result.json")
    validate_source(config, result, read_json(run / "initialization.json"),
                    read_json(run / "replication_launch.json"), study)
    if config["model"] != gate["model"] or config["seed"] != gate["seed"]:
        raise ValueError("Gate model or seed differs from the actual source")
    check_hashes(run / "source_archive", config["source_sha256"])
    validate_replay(read_json(run / "checkpoint_replay.json"), result)
    return gate, base


def archive_sources(out):
    directory = out / "source_archive"
    directory.mkdir()
    for name in SOURCE_FILES:
        shutil.copyfile(Path(__file__).with_name(name), directory / name)
    return {name: digest(directory / name) for name in SOURCE_FILES}


def infer(args):
    if args.out.exists():
        raise FileExistsError("Use a fresh replica prediction directory")
    gate, base = load_replica_gate(args.gate)
    rows, data = load_data(base["data_root"], base["data_verification"])
    run = Path(gate["run"])
    config = read_json(run / "config.json")
    if not torch.cuda.is_available():
        raise RuntimeError("The recorded external protocol requires CUDA FP16")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    runner = archived_runner(run, config)
    model = runner.build_model(gate["model"], pretrained=False)
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if json.loads(json.dumps(saved["config"], allow_nan=False)) != config or saved["epoch"] != config["epochs"]:
        raise ValueError("Not the recorded final source checkpoint")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    del saved
    model = model.cuda().eval()
    args.out.mkdir(parents=True)
    predictions = args.out / "predictions/semantics"
    predictions.mkdir(parents=True)
    sources = archive_sources(args.out)
    write_new(args.out / "environment.json", {"started_utc": now(), "python": platform.python_version(),
              "torch": torch.__version__, "torchvision": torchvision.__version__,
              "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
              "gpu": torch.cuda.get_device_name(0), "platform": platform.platform(), "command": sys.argv})
    root = Path(base["data_root"])
    confusion, sessions, records = np.zeros((3, 3), np.int64), {}, []
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            name = row["id"]
            with Image.open(root / "images" / (name + ".jpg")) as image:
                if image.mode != "RGB" or image.size != (1920, 1088):
                    raise ValueError("Unexpected native RGB image geometry")
                tensor = TF.to_tensor(TF.resize(image, INFERENCE["input_hw"], antialias=True))
            tensor = TF.normalize(tensor, INFERENCE["normalization_mean"], INFERENCE["normalization_std"])
            with torch.autocast("cuda", dtype=torch.float16):
                output = runner.logits(model, tensor.unsqueeze(0).cuda())
            if output.ndim != 4 or output.shape[:2] != (1, 3) or not torch.isfinite(output).all():
                raise ValueError("Invalid or nonfinite replica logits")
            prediction = F.interpolate(output.float(), (1088, 1920), mode="bilinear",
                                       align_corners=False).argmax(1)[0].cpu().numpy().astype(np.uint8)
            with Image.open(root / "semantics" / (name + ".png")) as image:
                target = np.array(image)
            current = label_confusion(prediction, target)
            ignored = int((target == 255).sum())
            if ignored != row["pixel_counts"]["255"]:
                raise ValueError("Ignored annotation support changed")
            confusion += current
            add_session(sessions, row["session"], current, ignored)
            destination = predictions / (name + ".png")
            Image.fromarray(prediction).save(destination)
            records.append({"id": name, "session": row["session"], "sha256": digest(destination),
                            "ignored_pixels": ignored, "confusion_matrix": current.tolist()})
            if index % 100 == 0:
                print(f"{gate['model']} seed {gate['seed']}: {index}/{len(rows)} predictions saved", flush=True)
    if confusion.sum(1).tolist() != [data["pixel_counts"][str(i)] for i in range(3)]:
        raise ValueError("Incomplete replica pixel support")
    write_new(args.out / "per_image.json", records)
    write_new(args.out / "per_session.json", session_records(sessions))
    result = {"status": "completed", "evidence_kind": "measured_external_student_replica",
              "model": gate["model"], "seed": gate["seed"], "images": len(rows), "sessions": len(sessions),
              "gate": str(args.gate.resolve()), "gate_sha256": digest(args.gate),
              "checkpoint_sha256": gate["source_artifacts"]["last.pt"], "inference": INFERENCE,
              "cohort_sha256": COHORT_SHA, "metrics": metrics(confusion), "source_sha256": sources,
              "ignored_pixels": data["pixel_counts"]["255"], "finished_utc": now(),
              "artifact_sha256": {name: digest(args.out / name) for name in
                                  ("per_image.json", "per_session.json", "environment.json")},
              "trained_on_external_data": False, "jetson_evaluated": False}
    write_new(args.out / "result.json", result)
    print(f"{gate['model']} seed {gate['seed']}: {result['metrics']}", flush=True)


def verify(args):
    from torchmetrics.classification import MulticlassJaccardIndex

    if args.out.exists():
        raise FileExistsError("Verified replica artifacts are not overwritten")
    gate, base = load_replica_gate(args.gate)
    rows, data = load_data(base["data_root"], base["data_verification"])
    result = read_json(args.run / "result.json")
    if (result["status"] != "completed" or result["model"] != gate["model"]
            or result["evidence_kind"] != "measured_external_student_replica"
            or result["seed"] != gate["seed"] or result["images"] != 605 or result["sessions"] != 48
            or result["cohort_sha256"] != COHORT_SHA or result["inference"] != INFERENCE
            or result["gate_sha256"] != digest(args.gate)
            or result["checkpoint_sha256"] != gate["source_artifacts"]["last.pt"]
            or result["trained_on_external_data"] or result["jetson_evaluated"]
            or result["source_sha256"] != gate["source_sha256"]
            or set(result["artifact_sha256"]) != {"per_image.json", "per_session.json", "environment.json"}):
        raise ValueError("Replica result differs from frozen source/inference settings")
    check_hashes(args.run, result["artifact_sha256"])
    check_hashes(args.run / "source_archive", result["source_sha256"])
    records = read_json(args.run / "per_image.json")
    by_name = {row["id"]: row for row in records}
    if len(by_name) != len(records) or set(by_name) != {row["id"] for row in rows}:
        raise ValueError("Incomplete or duplicated replica prediction records")
    directory = args.run / "predictions/semantics"
    exact_files(directory, [row["id"] + ".png" for row in rows])
    metric = MulticlassJaccardIndex(num_classes=3, average=None, ignore_index=255)
    sessions, prediction_hashes = {}, []
    for row in rows:
        name, stored = row["id"], by_name[row["id"]]
        path = directory / (name + ".png")
        if digest(path) != stored["sha256"] or stored["session"] != row["session"]:
            raise ValueError("Prediction hash or recording session changed")
        with Image.open(path) as image:
            prediction = np.array(image)
        with Image.open(Path(base["data_root"]) / "semantics" / (name + ".png")) as image:
            target = np.array(image)
        if (prediction.shape != (1088, 1920) or target.shape != prediction.shape
                or prediction.dtype != np.uint8 or target.dtype != np.uint8
                or not np.isin(prediction, [0, 1, 2]).all()
                or not np.isin(target, [0, 1, 2, 255]).all()):
            raise ValueError("Invalid native replica prediction/target")
        previous = metric.confmat.clone()
        metric.update(torch.from_numpy(prediction.astype(np.int64)), torch.from_numpy(target.astype(np.int64)))
        current = (metric.confmat - previous).numpy()
        ignored = int((target == 255).sum())
        if (current.tolist() != stored["confusion_matrix"] or ignored != stored["ignored_pixels"]
                or ignored != row["pixel_counts"]["255"]):
            raise ValueError("Independent replica image confusion disagrees")
        add_session(sessions, row["session"], current, ignored)
        prediction_hashes.append({"id": name, "sha256": stored["sha256"]})
    confusion = metric.confmat.numpy()
    measured = metrics(confusion)
    if (confusion.sum(1).tolist() != [data["pixel_counts"][str(i)] for i in range(3)]
            or measured != result["metrics"] or result["ignored_pixels"] != data["pixel_counts"]["255"]
            or session_records(sessions) != read_json(args.run / "per_session.json")):
        raise ValueError("Independent replica global/session confusion disagrees")
    difference = float(np.max(np.abs(np.array(measured["per_class_IoU_percent"]) / 100 - metric.compute().numpy())))
    if difference > 2 * np.finfo(np.float32).eps:
        raise ValueError("Replica IoU exceeds FP32 roundoff bound")
    args.out.mkdir(parents=True)
    write_new(args.out / "verified_replica.json", {
        "status": "passed", "evidence_kind": "verified_external_student_replica",
        "model": gate["model"], "seed": gate["seed"], "checked_utc": now(),
        "images": len(rows), "sessions": len(sessions), "source_metrics": gate["source_metrics"],
        "metrics": measured, "integer_confusion_exact_match": True,
        "torchmetrics_fp32_max_absolute_difference": difference, "gate_sha256": digest(args.gate),
        "result_sha256": digest(args.run / "result.json"), "checkpoint_sha256": result["checkpoint_sha256"],
        "prediction_hashes": prediction_hashes, "source_sha256": archive_sources(args.out),
        "independent_scorer": "TorchMetrics, ignore_index=255",
        "seed_zero_external_results_already_known": True})
    print(f"Verified {gate['model']} seed {gate['seed']}: {measured}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    for name in ("study", "base-gate", "run", "source-data-root", "out"):
        preparation.add_argument("--" + name, type=Path, required=True)
    inference = commands.add_parser("infer")
    for name in ("gate", "out"):
        inference.add_argument("--" + name, type=Path, required=True)
    verification = commands.add_parser("verify")
    for name in ("gate", "run", "out"):
        verification.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"prepare": prepare, "infer": infer, "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
