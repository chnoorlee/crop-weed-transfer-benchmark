"""Gate all registered models before any WeedMap RGB transfer inference."""

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms import functional as TF

from cropandweed_transfer_common import (add_session, checked_path, check_hashes,
    digest, label_confusion, metrics, now, read_json, session_records,
    validate_replay, write_new)
from prepare_weedmap_transfer import CONTROLS, registered_models
from weedmap_transfer_common import (INFERENCE, SELECTED_COUNTS, STUDENTS,
    STUDY_SHA, VALID_COUNTS, decoded_identity, iter_frames, load_audit,
    verify_cohort_counts)


DATA_RECEIPT_SHA = "df8f497513860c3c61d8c366a636c93f718a7207f232540b5be3e99bab741669"
PROTOCOL_SHA = "c10fc4388804e5a9d160a5a6e6f51225be0143478e44b40870305a500dfacf8e"
SOURCES = ("run_weedmap_transfer.py", "weedmap_transfer_common.py",
           "prepare_weedmap_transfer.py", "audit_weedmap_tiles.py",
           "cropandweed_transfer_common.py", "run_cropandweed_transfer.py",
           "run_cropandweed_replica.py", "run_student_replica.py",
           "student_replication_common.py", "summarize_student_replicas.py",
           "summarize_cropandweed_cwd.py", "run_cropandweed_cwd.py",
           "verify_public_results.py", "summarize_teacher_stability.py",
           "summarize_weedmap_transfer.py")
MODEL_FILES = ("last.pt", "config.json", "result.json", "dataset_manifest.json",
               "training.json", "checkpoint_replay.json",
               "official_evaluation/all/eval_semantics.yaml")


def model_key(row):
    return f"{row['model']}_seed{row['seed']}"


def validate_model_set(rows):
    expected = {(model, seed) for seed in (0, 1, 2) for model in STUDENTS}
    expected.update((model, 0) for model in CONTROLS)
    actual = [(row["model"], row["seed"]) for row in rows]
    if (len(actual) != 20 or set(actual) != expected
            or any(type(row["seed"]) is not int for row in rows)):
        raise ValueError("All 20 registered model/seed identities are required")


def load_preparation(directory):
    directory = Path(directory).resolve()
    if digest(directory / "receipt.json") != DATA_RECEIPT_SHA:
        raise ValueError("Recorded WeedMap preparation receipt changed")
    receipt = read_json(directory / "receipt.json")
    check_hashes(directory, receipt["artifact_sha256"])
    check_hashes(directory / "source_archive", receipt["source_sha256"])
    check_hashes(Path(__file__).parent, receipt["source_sha256"])
    plan = read_json(directory / "evaluation_plan.json")
    cohort = read_json(directory / "cohort.json")
    overlap = read_json(directory / "exact_rgb_comparison.json")
    if (receipt["status"] != "passed_data_preparation"
            or receipt["protocol_sha256"] != PROTOCOL_SHA
            or receipt["model_gate_complete"] or receipt["accuracy_measured"]
            or receipt["predictions_generated"] or overlap["matches"]
            or len(overlap["images"]) != 2784 or plan["study_sha256"] != STUDY_SHA
            or plan["inference"] != INFERENCE or plan["protocol_sha256"] != PROTOCOL_SHA
            or plan["target_results_known"] or plan["model_inference_authorized_by_this_record"]):
        raise ValueError("Preparation does not match the no-inference protocol")
    validate_model_set(plan["models"])
    verify_cohort_counts(cohort["frames"])
    workspace = Path(receipt["workspace"])
    if plan["models"] != registered_models(workspace):
        raise ValueError("Registered source model identities changed")
    archive, manifest = load_audit(workspace / "results/diagnostics/weedmap_tiles_v2",
        workspace / "results/diagnostics/weedmap_label_semantics_v1/annotation_check.json")
    return receipt, plan, cohort, archive, manifest


def selected_frames(archive, manifest, cohort):
    """Recheck all 970 frames, including the 413 declared exclusions."""
    rows = cohort["frames"]
    if [row["id"] for row in rows] != [row["id"] for row in manifest["frames"]]:
        raise ValueError("Prepared frame order differs from the audited inventory")
    count = 0
    for original, rgb, target in iter_frames(archive, manifest):
        row = rows[count]
        counts = {str(i): int((target == i).sum()) for i in (0, 1, 2, 255)}
        if (original["files"] != row["files"] or decoded_identity(rgb) != row["rgb_identity"]
                or decoded_identity(target) != row["target_identity"] or counts != row["pixel_counts"]):
            raise ValueError("Prepared frame identity or annotation support changed")
        count += 1
        if row["included"]:
            yield row, rgb, target
    if count != 970:
        raise ValueError("Incomplete WeedMap frame inventory")


def validate_summary(summary):
    from cropandweed_transfer_common import COHORT_SHA, INFERENCE as CROP_INFERENCE
    from student_replication_common import summarize_complete

    if (summary["status"] != "passed"
            or summary["evidence_kind"] != "complete_verified_student_replication"
            or summary["study_sha256"] != STUDY_SHA or summary["cohort_sha256"] != COHORT_SHA
            or summary["inference"] != CROP_INFERENCE
            or summary["statistics"] != summarize_complete(summary["records"])):
        raise ValueError("Complete replication summary or paired arithmetic disagrees")
    expected = {(model, seed) for model in STUDENTS for seed in (0, 1, 2)}
    source = summary["source_verification"]
    if (len(source) != 15 or {(row["model"], row["seed"]) for row in source} != expected
            or any(type(row["seed"]) is not int or not row["independent_confusion_exact_match"]
                   for row in source)):
        raise ValueError("Summary requires all 15 independently checked source runs")


def checked_summary(workspace, summary_path):
    from summarize_student_replicas import checked_external, require_complete
    from summarize_cropandweed_cwd import collect

    study = workspace / "results/real/phenobench_student_replication_v1"
    external = workspace / "results/real/cropandweed_student_replication_v1"
    require_complete(study, external)
    summary = read_json(summary_path)
    validate_summary(summary)
    check_hashes(summary_path.parent / "source_archive", summary["source_sha256"])
    if (summary["generator_sha256"] != digest(Path(__file__).with_name("summarize_student_replicas.py"))
            or digest(study / "study.json") != STUDY_SHA):
        raise ValueError("Replication generator or study changed")
    original, evidence = collect(workspace / "results/real/cropandweed_transfer_v1",
                                 workspace / "results/real/cropandweed_cwd_v1")
    original = {row["model"]: row for row in original}
    for row in summary["records"]:
        model, seed = row["model"], row["seed"]
        if seed == 0:
            external_metrics = original[model]["metrics"]
        else:
            verified, _, hashes = checked_external(external, model, seed)
            external_metrics = verified["metrics"]
            evidence.update(hashes)
        if row["external"] != {key: external_metrics[key] for key in row["external"]}:
            raise ValueError("Summary external scores differ from verified predictions")
    if evidence != summary["evidence_sha256"]:
        raise ValueError("Summary does not bind the complete external evidence set")
    return summary


def source_record(row, workspace, summary):
    import yaml
    from verify_public_results import verify_run
    from summarize_teacher_stability import inspect

    run = Path(row["run"])
    source, config = verify_run(run, workspace / "data/PhenoBench")
    result = read_json(run / "result.json")
    if (config["model"] != row["model"] or config["seed"] != row["seed"]
            or config["dataset"] != "phenobench" or config["epochs"] != 30
            or config["long_side"] != 512 or config["train_size"] != 1407 or config["eval_size"] != 772
            or (row.get("checkpoint_sha256") and row["checkpoint_sha256"] != result["checkpoint_sha256"])
            or (row.get("config_sha256") and row["config_sha256"] != result["config_sha256"])):
        raise ValueError("Source checkpoint differs from its registered final recipe")
    validate_replay(read_json(run / "checkpoint_replay.json"), result)
    _, integrity = inspect(run, False)
    official_path = run / "official_evaluation/all/eval_semantics.yaml"
    official = yaml.safe_load(official_path.read_text(encoding="utf-8"))
    scores = dict(zip(("soil", "crop", "weed"), source["per_class_IoU_percent"]))
    scores["mIoU"] = source["mIoU_percent"]
    if any(not np.isfinite(official[k]) or abs(official[k] - v) > 0.005001 for k, v in scores.items()):
        raise ValueError("Official source evaluator disagrees")
    if row["model"] in STUDENTS:
        recorded = next(item for item in summary["source_verification"]
                        if item["model"] == row["model"] and item["seed"] == row["seed"])
        values = next(item["source"] for item in summary["records"]
                      if item["model"] == row["model"] and item["seed"] == row["seed"])
        if source != recorded or values != {key: source[key] for key in values}:
            raise ValueError("Student source evidence differs from the complete summary")
        if integrity["attempted_updates"] != 10560:
            raise ValueError("Student training budget is incomplete")
    filenames = list(MODEL_FILES)
    filenames += [name for name in ("initialization.json", "replication_launch.json") if (run / name).is_file()]
    return {"model": row["model"], "seed": row["seed"], "run": str(run.resolve()),
            "source_artifacts": {name: digest(run / name) for name in filenames},
            "source_verification": source, "integrity": integrity,
            "training_source_sha256": config["source_sha256"]}


def implementation_checks():
    test_path = Path(__file__).resolve().parents[1] / "tests/test_weedmap_evaluation.py"
    before = {name: digest(Path(__file__).with_name(name)) for name in SOURCES}
    with tempfile.TemporaryDirectory(prefix="weedmap-tests-") as directory:
        junit = Path(directory) / "junit.xml"
        subprocess.run([sys.executable, "-m", "pytest", str(test_path), "-q", f"--junitxml={junit}"],
                       cwd=test_path.parent.parent, check=True)
        root = ET.parse(junit).getroot()
        cases = root.findall(".//testcase")
        if len(cases) < 10 or any(case.find(tag) is not None for case in cases for tag in ("failure", "error", "skipped")):
            raise ValueError("Incomplete implementation checks")
        report = {"passed_tests": len(cases), "junit_xml": junit.read_text(encoding="utf-8"),
                  "test_sha256": digest(test_path), "source_sha256": before}
    check_hashes(Path(__file__).parent, before)
    return report


def prepare(args):
    if args.out.exists():
        raise FileExistsError("Completed WeedMap gates are never overwritten")
    workspace = args.workspace.resolve()
    summary = checked_summary(workspace, args.summary)
    receipt, plan, cohort, archive, manifest = load_preparation(args.data)
    if Path(receipt["workspace"]).resolve() != workspace:
        raise ValueError("Preparation and source study belong to different workspaces")
    checks = implementation_checks()
    models = []
    for row in plan["models"]:
        models.append(source_record(row, workspace, summary))
        print(f"Source gate: {len(models)}/20", flush=True)
    if sum(1 for _ in selected_frames(archive, manifest, cohort)) != 557:
        raise ValueError("Incomplete target cohort")
    check_hashes(Path(__file__).parent, checks["source_sha256"])
    gate = {"status": "ready", "study": "weedmap_rgb_transfer_v1", "prepared_utc": now(),
            "data_directory": str(args.data.resolve()), "data_receipt_sha256": DATA_RECEIPT_SHA,
            "protocol_sha256": PROTOCOL_SHA, "study_sha256": STUDY_SHA,
            "replication_summary": str(args.summary.resolve()), "summary_sha256": digest(args.summary),
            "inference": INFERENCE, "models": models, "source_sha256": checks["source_sha256"],
            "implementation_checks": checks, "external_inference_performed": False,
            "target_tuning": False}
    write_new(args.out, gate)
    print("Ready: all 20 checkpoints verified; no WeedMap inference", flush=True)


def validate_gate(gate):
    validate_model_set(gate["models"])
    if (gate["status"] != "ready" or gate["study"] != "weedmap_rgb_transfer_v1"
            or gate["data_receipt_sha256"] != DATA_RECEIPT_SHA or gate["protocol_sha256"] != PROTOCOL_SHA
            or gate["study_sha256"] != STUDY_SHA or gate["inference"] != INFERENCE
            or gate["target_tuning"] or gate["external_inference_performed"]
            or set(gate["source_sha256"]) != set(SOURCES)
            or gate["implementation_checks"]["passed_tests"] < 10
            or gate["implementation_checks"]["source_sha256"] != gate["source_sha256"]):
        raise ValueError("Incomplete gate or altered WeedMap inference protocol")


def validate_source_binding(row, registered, config, result, summary):
    artifacts = row["source_artifacts"]
    if (row["run"] != registered["run"] or not set(MODEL_FILES).issubset(artifacts)
            or config["model"] != row["model"] or config["seed"] != row["seed"]
            or config["epochs"] != 30 or config["long_side"] != 512
            or config["source_sha256"] != row["training_source_sha256"]
            or result["model"] != row["model"] or result["seed"] != row["seed"]
            or result["status"] != "completed"
            or artifacts["last.pt"] != result["checkpoint_sha256"]
            or artifacts["config.json"] != result["config_sha256"]
            or (registered.get("checkpoint_sha256") and
                artifacts["last.pt"] != registered["checkpoint_sha256"])
            or (registered.get("config_sha256") and
                artifacts["config.json"] != registered["config_sha256"])):
        raise ValueError("Source identity differs from its registered final checkpoint")
    integrity = row["integrity"]
    if (integrity["checkpoint_sha256"] != artifacts["last.pt"]
            or integrity["config_sha256"] != artifacts["config.json"]
            or not integrity["all_model_state_finite"] or not integrity["all_optimizer_state_finite"]):
        raise ValueError("Checkpoint integrity record differs from the gated artifacts")
    if row["model"] in STUDENTS:
        source = next(item for item in summary["source_verification"]
                      if item["model"] == row["model"] and item["seed"] == row["seed"])
        if row["source_verification"] != source or integrity["attempted_updates"] != 10560:
            raise ValueError("Source evidence differs from the complete replication summary")


def load_gate(path):
    gate = read_json(path)
    validate_gate(gate)
    check_hashes(Path(__file__).parent, gate["source_sha256"])
    if digest(gate["replication_summary"]) != gate["summary_sha256"]:
        raise ValueError("Complete replication summary changed after the gate")
    summary = read_json(gate["replication_summary"])
    validate_summary(summary)
    check_hashes(Path(gate["replication_summary"]).parent / "source_archive", summary["source_sha256"])
    for filename, expected in summary["evidence_sha256"].items():
        if digest(filename) != expected:
            raise ValueError("Prior source/external replication evidence changed")
    prepared = load_preparation(gate["data_directory"])
    registered = {model_key(row): row for row in prepared[1]["models"]}
    for row in gate["models"]:
        run = Path(row["run"])
        check_hashes(run, row["source_artifacts"])
        check_hashes(run / "source_archive", row["training_source_sha256"])
        config, result = read_json(run / "config.json"), read_json(run / "result.json")
        validate_source_binding(row, registered[model_key(row)], config, result, summary)
    return gate, prepared


def input_tensor(rgb):
    if rgb.shape != (360, 480, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected native 360 x 480 uint8 RGB")
    image = Image.fromarray(rgb)
    tensor = TF.to_tensor(TF.resize(image, INFERENCE["input_hw"], antialias=True))
    return TF.normalize(tensor, INFERENCE["normalization_mean"], INFERENCE["normalization_std"])


def native_prediction(output):
    if output.ndim != 4 or output.shape[:2] != (1, 3) or not torch.isfinite(output).all():
        raise ValueError("Expected finite batch-one three-class logits")
    return F.interpolate(output.float(), INFERENCE["native_hw"], mode="bilinear",
                         align_corners=False).argmax(1)[0].cpu().numpy().astype(np.uint8)


def archive_sources(out, expected):
    archive = out / "source_archive"
    archive.mkdir()
    for name in SOURCES:
        shutil.copyfile(Path(__file__).with_name(name), archive / name)
    check_hashes(archive, expected)


def prediction_path(directory, row):
    return checked_path(directory, row["id"] + ".png")


def check_prediction_set(directory, rows):
    expected = {row["id"] + ".png" for row in rows}
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
    expected_dirs = {str(Path(name).parent).replace("\\", "/") for name in expected}
    actual_dirs = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_dir()}
    if len(expected) != len(rows) or actual != expected or actual_dirs != expected_dirs:
        raise ValueError("Missing, extra or duplicated native predictions")


def infer(args):
    from run_cropandweed_transfer import archived_runner

    if args.out.exists():
        raise FileExistsError("Preserve any existing WeedMap evaluation, including interruptions")
    gate, (_, _, cohort, archive, manifest) = load_gate(args.gate)
    row = next((item for item in gate["models"] if model_key(item) == args.model), None)
    if row is None:
        raise ValueError("Unregistered model/seed")
    run = Path(row["run"])
    config = read_json(run / "config.json")
    if args.model.startswith("sam_"):
        if args.sam_checkpoint is None or digest(args.sam_checkpoint) != config["sam_checkpoint_sha256"]:
            raise ValueError("SAM control requires its recorded official initialization")
    if not torch.cuda.is_available():
        raise RuntimeError("Recorded WeedMap protocol requires CUDA FP16")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    runner = archived_runner(run, config)
    model = runner.build_model(row["model"], pretrained=False, sam_checkpoint=args.sam_checkpoint)
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if json.loads(json.dumps(saved["config"])) != config or saved["epoch"] != 30:
        raise ValueError("Not the registered final checkpoint")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    del saved
    model = model.cuda().eval()
    args.out.mkdir(parents=True)
    archive_sources(args.out, gate["source_sha256"])
    write_new(args.out / "environment.json", {"started_utc": now(), "python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
        "command": sys.argv, "platform": platform.platform(), "cudnn_benchmark": False,
        "cudnn_deterministic": True, "cudnn_tf32": False, "matmul_tf32": False})
    confusion, collections, records = np.zeros((3, 3), np.int64), {}, []
    with torch.inference_mode():
        for frame, rgb, target in selected_frames(archive, manifest, cohort):
            tensor = input_tensor(rgb).unsqueeze(0).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                output = runner.logits(model, tensor)
            prediction = native_prediction(output)
            current = label_confusion(prediction, target)
            ignored = frame["pixel_counts"]["255"]
            confusion += current
            add_session(collections, frame["collection"], current, ignored)
            destination = prediction_path(args.out / "predictions/semantics", frame)
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(prediction).save(destination)
            records.append({"id": frame["id"], "collection": frame["collection"],
                            "sha256": digest(destination), "ignored_pixels": ignored,
                            "confusion_matrix": current.tolist()})
            if len(records) % 100 == 0:
                print(f"{args.model}: {len(records)}/557", flush=True)
    if len(records) != 557 or confusion.sum(1).tolist() != list(VALID_COUNTS.values()):
        raise ValueError("Incomplete native annotation support")
    write_new(args.out / "per_image.json", records)
    write_new(args.out / "per_collection.json", session_records(collections))
    write_new(args.out / "result.json", {"status": "completed", "evidence_kind": "measured_weedmap_transfer",
        "model": row["model"], "seed": row["seed"], "images": 557, "collections": SELECTED_COUNTS,
        "gate": str(args.gate.resolve()), "gate_sha256": digest(args.gate),
        "checkpoint_sha256": row["source_artifacts"]["last.pt"], "inference": INFERENCE,
        "data_receipt_sha256": DATA_RECEIPT_SHA, "metrics": metrics(confusion),
        "source_sha256": gate["source_sha256"], "finished_utc": now(),
        "artifact_sha256": {name: digest(args.out / name) for name in
                            ("per_image.json", "per_collection.json", "environment.json")},
        "trained_on_external_data": False, "jetson_evaluated": False})
    print(json.dumps(metrics(confusion)), flush=True)


def independent_update(metric, prediction, target, stored):
    if (prediction.dtype != np.uint8 or prediction.shape != (360, 480)
            or target.dtype != np.uint8 or target.shape != prediction.shape
            or not np.isin(prediction, [0, 1, 2]).all() or not np.isin(target, [0, 1, 2, 255]).all()):
        raise ValueError("Invalid native prediction/target geometry or labels")
    previous = metric.confmat.clone()
    metric.update(torch.from_numpy(prediction.astype(np.int64)), torch.from_numpy(target.astype(np.int64)))
    current = (metric.confmat - previous).numpy()
    if (current.tolist() != stored["confusion_matrix"]
            or stored["ignored_pixels"] != int((target == 255).sum())):
        raise ValueError("Independent per-image confusion or padding count disagrees")
    return current


def verify(args):
    from torchmetrics.classification import MulticlassJaccardIndex

    if args.out.exists():
        raise FileExistsError("Existing independent verification is immutable")
    gate, (_, _, cohort, archive, manifest) = load_gate(args.gate)
    result = read_json(args.run / "result.json")
    row = next((item for item in gate["models"] if model_key(item) == model_key(result)), None)
    if (row is None or type(result["seed"]) is not int or result["status"] != "completed"
            or result["evidence_kind"] != "measured_weedmap_transfer" or result["images"] != 557
            or result["collections"] != SELECTED_COUNTS or result["gate_sha256"] != digest(args.gate)
            or result["checkpoint_sha256"] != row["source_artifacts"]["last.pt"]
            or result["inference"] != INFERENCE or result["data_receipt_sha256"] != DATA_RECEIPT_SHA
            or result["source_sha256"] != gate["source_sha256"] or result["trained_on_external_data"]
            or result["jetson_evaluated"] or set(result["artifact_sha256"]) !=
            {"per_image.json", "per_collection.json", "environment.json"}):
        raise ValueError("Inference result differs from the frozen gate")
    check_hashes(args.run, result["artifact_sha256"])
    check_hashes(args.run / "source_archive", result["source_sha256"])
    selected = [frame for frame in cohort["frames"] if frame["included"]]
    directory = args.run / "predictions/semantics"
    check_prediction_set(directory, selected)
    records = read_json(args.run / "per_image.json")
    if [record["id"] for record in records] != [frame["id"] for frame in selected]:
        raise ValueError("Missing, reordered or duplicated image records")
    metric = MulticlassJaccardIndex(num_classes=3, average=None, ignore_index=255)
    collections, predictions = {}, []
    for frame, _, target in selected_frames(archive, manifest, cohort):
        stored = records[len(predictions)]
        path = prediction_path(directory, frame)
        if digest(path) != stored["sha256"] or stored["collection"] != frame["collection"]:
            raise ValueError("Prediction bytes or collection assignment changed")
        with Image.open(path) as image:
            prediction = np.array(image)
        current = independent_update(metric, prediction, target, stored)
        add_session(collections, frame["collection"], current, stored["ignored_pixels"])
        predictions.append({"id": frame["id"], "sha256": stored["sha256"]})
    confusion = metric.confmat.numpy()
    measured = metrics(confusion)
    if (len(predictions) != 557 or confusion.sum(1).tolist() != list(VALID_COUNTS.values())
            or measured != result["metrics"]
            or session_records(collections) != read_json(args.run / "per_collection.json")):
        raise ValueError("Independent collection/global confusion or support disagrees")
    difference = float(np.max(np.abs(np.array(measured["per_class_IoU_percent"]) / 100 - metric.compute().numpy())))
    if not np.isfinite(difference) or difference > 2 * np.finfo(np.float32).eps:
        raise ValueError("Independent IoU exceeds FP32 roundoff tolerance")
    args.out.mkdir(parents=True)
    archive_sources(args.out, gate["source_sha256"])
    write_new(args.out / "verified_transfer.json", {"status": "passed", "evidence_kind": "verified_weedmap_transfer",
        "model": row["model"], "seed": row["seed"], "checked_utc": now(), "images": 557,
        "collections": SELECTED_COUNTS, "metrics": measured, "integer_confusion_exact_match": True,
        "torchmetrics_fp32_max_absolute_difference": difference, "gate_sha256": digest(args.gate),
        "result_sha256": digest(args.run / "result.json"), "checkpoint_sha256": result["checkpoint_sha256"],
        "data_receipt_sha256": DATA_RECEIPT_SHA, "prediction_hashes": predictions,
        "source_sha256": gate["source_sha256"], "independent_scorer": "TorchMetrics, ignore_index=255"})
    print(f"Verified {model_key(row)}: {measured}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    for name in ("workspace", "data", "summary", "out"):
        preparation.add_argument("--" + name, type=Path, required=True)
    inference = commands.add_parser("infer")
    for name in ("gate", "out"):
        inference.add_argument("--" + name, type=Path, required=True)
    inference.add_argument("--model", required=True, help="Registered model_seedN identity")
    inference.add_argument("--sam-checkpoint", type=Path)
    verification = commands.add_parser("verify")
    for name in ("gate", "run", "out"):
        verification.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"prepare": prepare, "infer": infer, "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
