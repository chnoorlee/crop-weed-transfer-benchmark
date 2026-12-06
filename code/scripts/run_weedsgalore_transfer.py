"""Gate, evaluate and independently verify source models on WeedsGalore RGB."""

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
from torchvision.transforms import InterpolationMode

from cropandweed_transfer_common import (add_session, checked_path, check_hashes,
    digest, label_confusion, metrics, now, read_json, session_records, write_new)
from prepare_weedmap_transfer import registered_models
from prepare_weedsgalore_transfer import CONTROLS
from run_weedmap_transfer import (load_gate as load_source_gate,
    model_key, validate_model_set)
from weedsgalore_transfer_common import (INFERENCE, PROTOCOL_SHA, STUDENTS,
    STUDY_SHA, TEST_COUNTS, TEST_DATE_COUNTS, iter_samples, load_audit,
    verify_test_rows)


DATA_RECEIPT_SHA = "b218ddeff44ea183d22de4150941288af449cac1d0c307e06a14da3762c4bc01"
SOURCES = ("run_weedsgalore_transfer.py", "summarize_weedsgalore_transfer.py",
           "weedsgalore_transfer_common.py", "prepare_weedsgalore_transfer.py",
           "audit_weedsgalore.py", "run_weedmap_transfer.py",
           "prepare_weedmap_transfer.py", "weedmap_transfer_common.py",
           "audit_weedmap_tiles.py", "cropandweed_transfer_common.py")


def load_preparation(directory):
    directory = Path(directory).resolve()
    if digest(directory / "receipt.json") != DATA_RECEIPT_SHA:
        raise ValueError("Recorded WeedsGalore preparation receipt changed")
    receipt = read_json(directory / "receipt.json")
    check_hashes(directory, receipt["artifact_sha256"])
    check_hashes(directory / "source_archive", receipt["source_sha256"])
    check_hashes(Path(__file__).parent, receipt["source_sha256"])
    plan = read_json(directory / "evaluation_plan.json")
    cohort = read_json(directory / "cohort.json")
    overlap = read_json(directory / "exact_rgb_comparison.json")
    if (receipt["status"] != "passed_data_preparation" or receipt["protocol_sha256"] != PROTOCOL_SHA
            or receipt["model_gate_complete"] or receipt["accuracy_measured"]
            or receipt["predictions_generated"] or receipt["target_tuning"]
            or receipt["exact_overlap_comparison_images"] != 3341 or overlap["matches"]
            or len(overlap["images"]) != 3341 or plan["study_sha256"] != STUDY_SHA
            or plan["protocol_sha256"] != PROTOCOL_SHA or plan["inference"] != INFERENCE
            or plan["weedsgalore_results_known"] or plan["target_tuning"]
            or plan["model_inference_authorized_by_this_record"]):
        raise ValueError("Preparation differs from the frozen no-inference protocol")
    validate_model_set(plan["models"])
    verify_test_rows(cohort["frames"])
    workspace = Path(receipt["workspace"])
    if plan["models"] != registered_models(workspace):
        raise ValueError("Registered source model identities changed")
    root, manifest = load_audit(receipt["audit_directory"])
    return receipt, plan, cohort, root, manifest


def selected_samples(root, manifest, cohort):
    expected = cohort["frames"]
    rows = []
    for row, rgb, target in iter_samples(root, manifest, split="test"):
        prepared = expected[len(rows)]
        if row != prepared:
            raise ValueError("Prepared test identity differs from the complete audit")
        rows.append(row)
        yield row, rgb, target
    verify_test_rows(rows)


def validate_parent_models(parent, plan):
    validate_model_set(parent["models"])
    registered = {model_key(row): row for row in plan["models"]}
    if set(registered) != {model_key(row) for row in parent["models"]}:
        raise ValueError("Parent source gate and target plan model sets differ")
    for row in parent["models"]:
        planned = registered[model_key(row)]
        if row["run"] != planned["run"]:
            raise ValueError("Parent source gate binds a different run")
        if planned.get("checkpoint_sha256") and row["source_artifacts"]["last.pt"] != planned["checkpoint_sha256"]:
            raise ValueError("Parent source gate binds a different final checkpoint")


def implementation_checks():
    test_path = Path(__file__).resolve().parents[1] / "tests/test_weedsgalore_evaluation.py"
    before = {name: digest(Path(__file__).with_name(name)) for name in SOURCES}
    with tempfile.TemporaryDirectory(prefix="weedsgalore-tests-") as directory:
        junit = Path(directory) / "junit.xml"
        subprocess.run([sys.executable, "-m", "pytest", str(test_path), "-q", f"--junitxml={junit}"],
                       cwd=test_path.parent.parent, check=True)
        root = ET.parse(junit).getroot()
        cases = root.findall(".//testcase")
        if len(cases) < 20 or any(case.find(tag) is not None for case in cases
                                  for tag in ("failure", "error", "skipped")):
            raise ValueError("Incomplete WeedsGalore implementation checks")
        report = {"passed_tests": len(cases), "junit_xml": junit.read_text(encoding="utf-8"),
                  "test_sha256": digest(test_path), "source_sha256": before}
    check_hashes(Path(__file__).parent, before)
    return report


def prepare(args):
    if args.out.exists():
        raise FileExistsError("Completed WeedsGalore gates are never overwritten")
    workspace = args.workspace.resolve()
    parent, _ = load_source_gate(args.source_gate)
    receipt, plan, cohort, root, manifest = load_preparation(args.data)
    if Path(receipt["workspace"]).resolve() != workspace:
        raise ValueError("Preparation and source study belong to different workspaces")
    validate_parent_models(parent, plan)
    checks = implementation_checks()
    if sum(1 for _ in selected_samples(root, manifest, cohort)) != 26:
        raise ValueError("Incomplete target cohort")
    check_hashes(Path(__file__).parent, checks["source_sha256"])
    gate = {"status": "ready", "study": "weedsgalore_rgb_source_only_v1",
            "prepared_utc": now(), "data_directory": str(args.data.resolve()),
            "data_receipt_sha256": DATA_RECEIPT_SHA, "protocol_sha256": PROTOCOL_SHA,
            "study_sha256": STUDY_SHA, "source_gate": str(args.source_gate.resolve()),
            "source_gate_sha256": digest(args.source_gate), "inference": INFERENCE,
            "models": parent["models"], "source_sha256": checks["source_sha256"],
            "implementation_checks": checks, "external_inference_performed": False,
            "target_tuning": False}
    write_new(args.out, gate)
    print("Ready: source gate, all 20 checkpoints and 26 target images verified; no inference", flush=True)


def validate_gate(gate):
    validate_model_set(gate["models"])
    if (gate["status"] != "ready" or gate["study"] != "weedsgalore_rgb_source_only_v1"
            or gate["data_receipt_sha256"] != DATA_RECEIPT_SHA
            or gate["protocol_sha256"] != PROTOCOL_SHA or gate["study_sha256"] != STUDY_SHA
            or gate["inference"] != INFERENCE or gate["target_tuning"]
            or gate["external_inference_performed"] or set(gate["source_sha256"]) != set(SOURCES)
            or gate["implementation_checks"]["passed_tests"] < 20
            or gate["implementation_checks"]["source_sha256"] != gate["source_sha256"]):
        raise ValueError("Incomplete gate or altered WeedsGalore inference protocol")


def load_gate(path):
    gate = read_json(path)
    validate_gate(gate)
    check_hashes(Path(__file__).parent, gate["source_sha256"])
    if digest(gate["source_gate"]) != gate["source_gate_sha256"]:
        raise ValueError("Frozen source-model gate changed")
    parent, _ = load_source_gate(gate["source_gate"])
    prepared = load_preparation(gate["data_directory"])
    validate_parent_models(parent, prepared[1])
    if gate["models"] != parent["models"]:
        raise ValueError("WeedsGalore gate model records differ from the frozen source gate")
    return gate, prepared


def input_tensor(rgb):
    if rgb.shape != (600, 600, 3) or rgb.dtype != np.uint16:
        raise ValueError("Expected native 600 x 600 uint16 RGB")
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).to(torch.float32).div_(65535.0)
    tensor = TF.resize(tensor, INFERENCE["input_hw"], interpolation=InterpolationMode.BILINEAR,
                       antialias=True)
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
    actual = {path.name for path in directory.iterdir() if path.is_file()}
    if (len(expected) != len(rows) or actual != expected
            or any(path.is_dir() for path in directory.iterdir())):
        raise ValueError("Missing, extra or duplicated native predictions")


def infer(args):
    from run_cropandweed_transfer import archived_runner

    if args.out.exists():
        raise FileExistsError("Preserve any existing WeedsGalore evaluation, including interruptions")
    gate, (_, _, cohort, root, manifest) = load_gate(args.gate)
    row = next((item for item in gate["models"] if model_key(item) == args.model), None)
    if row is None:
        raise ValueError("Unregistered model/seed")
    run = Path(row["run"])
    config = read_json(run / "config.json")
    if args.model.startswith("sam_"):
        if args.sam_checkpoint is None or digest(args.sam_checkpoint) != config["sam_checkpoint_sha256"]:
            raise ValueError("SAM control requires its recorded official initialization")
    if not torch.cuda.is_available():
        raise RuntimeError("Recorded WeedsGalore protocol requires CUDA FP16")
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
    confusion, dates, records = np.zeros((3, 3), np.int64), {}, []
    with torch.inference_mode():
        for frame, rgb, target in selected_samples(root, manifest, cohort):
            tensor = input_tensor(rgb).unsqueeze(0).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                output = runner.logits(model, tensor)
            prediction = native_prediction(output)
            current = label_confusion(prediction, target)
            confusion += current
            add_session(dates, frame["date"], current, 0)
            destination = prediction_path(args.out / "predictions/semantics", frame)
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(prediction).save(destination)
            records.append({"id": frame["id"], "date": frame["date"],
                            "sha256": digest(destination), "ignored_pixels": 0,
                            "confusion_matrix": current.tolist()})
            print(f"{args.model}: {len(records)}/26", flush=True)
    if len(records) != 26 or confusion.sum(1).tolist() != list(TEST_COUNTS.values()):
        raise ValueError("Incomplete native WeedsGalore annotation support")
    write_new(args.out / "per_image.json", records)
    write_new(args.out / "per_date.json", session_records(dates))
    write_new(args.out / "result.json", {"status": "completed",
        "evidence_kind": "measured_weedsgalore_source_only_transfer",
        "model": row["model"], "seed": row["seed"], "images": 26,
        "dates": TEST_DATE_COUNTS, "gate": str(args.gate.resolve()),
        "gate_sha256": digest(args.gate), "checkpoint_sha256": row["source_artifacts"]["last.pt"],
        "inference": INFERENCE, "data_receipt_sha256": DATA_RECEIPT_SHA,
        "metrics": metrics(confusion), "source_sha256": gate["source_sha256"],
        "finished_utc": now(), "artifact_sha256": {name: digest(args.out / name) for name in
        ("per_image.json", "per_date.json", "environment.json")},
        "trained_on_weedsgalore": False, "target_tuned": False,
        "multispectral_input": False, "jetson_evaluated": False})
    print(json.dumps(metrics(confusion)), flush=True)


def independent_update(metric, prediction, target, stored):
    if (prediction.dtype != np.uint8 or prediction.shape != (600, 600)
            or target.dtype != np.uint8 or target.shape != prediction.shape
            or not np.isin(prediction, [0, 1, 2]).all()
            or not np.isin(target, [0, 1, 2]).all()):
        raise ValueError("Invalid native prediction/target geometry or labels")
    previous = metric.confmat.clone()
    metric.update(torch.from_numpy(prediction.astype(np.int64)),
                  torch.from_numpy(target.astype(np.int64)))
    current = (metric.confmat - previous).numpy()
    if current.tolist() != stored["confusion_matrix"] or stored["ignored_pixels"] != 0:
        raise ValueError("Independent per-image confusion disagrees")
    return current


def verify(args):
    from torchmetrics.classification import MulticlassJaccardIndex

    if args.out.exists():
        raise FileExistsError("Existing independent verification is immutable")
    gate, (_, _, cohort, root, manifest) = load_gate(args.gate)
    result = read_json(args.run / "result.json")
    row = next((item for item in gate["models"] if model_key(item) == model_key(result)), None)
    if (row is None or type(result["seed"]) is not int or result["status"] != "completed"
            or result["evidence_kind"] != "measured_weedsgalore_source_only_transfer"
            or result["images"] != 26 or result["dates"] != TEST_DATE_COUNTS
            or result["gate_sha256"] != digest(args.gate)
            or result["checkpoint_sha256"] != row["source_artifacts"]["last.pt"]
            or result["inference"] != INFERENCE or result["data_receipt_sha256"] != DATA_RECEIPT_SHA
            or result["source_sha256"] != gate["source_sha256"] or result["trained_on_weedsgalore"]
            or result["target_tuned"] or result["multispectral_input"] or result["jetson_evaluated"]
            or set(result["artifact_sha256"]) != {"per_image.json", "per_date.json", "environment.json"}):
        raise ValueError("Inference result differs from the frozen WeedsGalore gate")
    check_hashes(args.run, result["artifact_sha256"])
    check_hashes(args.run / "source_archive", result["source_sha256"])
    rows = cohort["frames"]
    directory = args.run / "predictions/semantics"
    check_prediction_set(directory, rows)
    records = read_json(args.run / "per_image.json")
    if [record["id"] for record in records] != [frame["id"] for frame in rows]:
        raise ValueError("Missing, reordered or duplicated image records")
    metric = MulticlassJaccardIndex(num_classes=3, average=None)
    dates, predictions = {}, []
    for frame, _, target in selected_samples(root, manifest, cohort):
        stored = records[len(predictions)]
        path = prediction_path(directory, frame)
        if digest(path) != stored["sha256"] or stored["date"] != frame["date"]:
            raise ValueError("Prediction bytes or acquisition date changed")
        with Image.open(path) as image:
            prediction = np.asarray(image)
        current = independent_update(metric, prediction, target, stored)
        add_session(dates, frame["date"], current, 0)
        predictions.append({"id": frame["id"], "sha256": stored["sha256"]})
    confusion = metric.confmat.numpy()
    measured = metrics(confusion)
    if (len(predictions) != 26 or confusion.sum(1).tolist() != list(TEST_COUNTS.values())
            or measured != result["metrics"]
            or session_records(dates) != read_json(args.run / "per_date.json")):
        raise ValueError("Independent date/global confusion or support disagrees")
    difference = float(np.max(np.abs(np.array(measured["per_class_IoU_percent"]) / 100
                                     - metric.compute().numpy())))
    if not np.isfinite(difference) or difference > 2 * np.finfo(np.float32).eps:
        raise ValueError("Independent IoU exceeds FP32 roundoff tolerance")
    args.out.mkdir(parents=True)
    archive_sources(args.out, gate["source_sha256"])
    write_new(args.out / "verified_transfer.json", {"status": "passed",
        "evidence_kind": "verified_weedsgalore_source_only_transfer",
        "model": row["model"], "seed": row["seed"], "checked_utc": now(),
        "images": 26, "dates": TEST_DATE_COUNTS, "metrics": measured,
        "integer_confusion_exact_match": True,
        "torchmetrics_fp32_max_absolute_difference": difference,
        "gate_sha256": digest(args.gate), "result_sha256": digest(args.run / "result.json"),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "data_receipt_sha256": DATA_RECEIPT_SHA, "prediction_hashes": predictions,
        "source_sha256": gate["source_sha256"], "independent_scorer": "TorchMetrics, no ignored pixels"})
    print(f"Verified {model_key(row)}: {measured}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    for name in ("workspace", "data", "source-gate", "out"):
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
