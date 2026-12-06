"""Fixed CWD follow-up, derived from the frozen v2 external-control runner."""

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

from cropandweed_transfer_common import (COHORT_SHA, INFERENCE, add_session,
    check_hashes, digest, exact_files, label_confusion, load_data, load_gate,
    metrics, now, read_json, session_records, validate_replay, write_new)
from run_cropandweed_transfer import archived_runner


CONTROLS = ("student_kd_cwd",)
SOURCE_CONFIG_SHA = "0866ce994f17ab70b06f6e0dfbdaf869859817df2da7c4cd22cb4d3e9f626bf3"
SOURCE_PROTOCOL_SHA = "44c839f2a79ff76ae137dbf9e4311f8920631a1d0509fc9987e6cffd986d4662"
INITIAL_STATE_SHA = "53acb53c0a74b5e64ad54bd6b92e4589d8d4a3d243f24c4bf230c69809131a8f"
SOURCE_FILES = ("run_cropandweed_cwd.py", "run_cropandweed_transfer.py",
                "cropandweed_transfer_common.py", "verify_public_results.py")


def validate_source(config, result, base):
    if (result["config_sha256"] != SOURCE_CONFIG_SHA
            or config["model"] != "student_kd_cwd" or result["model"] != config["model"]
            or not result["distillation_evaluated"] or result["jetson_evaluated"]
            or config["dataset"] != "phenobench" or config["seed"] != 0
            or config["epochs"] != 30 or config["long_side"] != 512
            or config["batch_size"] != 4 or config["train_size"] != 1407
            or config["eval_size"] != 772 or config["eval_split"] != "val"
            or config["learning_rate"] != 0.0003 or config["weight_decay"] != 0.0001
            or config["optimizer"] != "AdamW"
            or config["loss"] != "unweighted CE + 3 * channelwise spatial KL(T||S) * temperature^2"
            or config["schedule"] != "per-step polynomial, exponent 0.9"
            or config["augmentations"] != "horizontal/vertical flips p=0.5"
            or config["selection"] != "final epoch, fixed budget; no held-out checkpoint selection"):
        raise ValueError("CWD source differs from the fixed launch configuration")
    teacher = base["models"]["sam_faa_logit_bce"]
    reference = read_json(Path(base["models"]["student_kd_uniform"]["run"]) / "config.json")
    distillation = config["distillation"]
    if (config["manifest_sha256"] != reference["manifest_sha256"]
            or config["pretraining"] != reference["pretraining"]
            or distillation["teacher"] != reference["distillation"]["teacher"]
            or distillation["teacher"]["checkpoint_sha256"] != teacher["artifacts"]["last.pt"]):
        raise ValueError("CWD teacher, pretraining or source data differs from prior KD")
    expected = dict(reference["distillation"],
                    method="CWD output-logit adaptation, Shu et al. ICCV 2021",
                    coefficient=3.0, temperature=4.0, emphasis=None, radius=None,
                    boundary_kind=None, weight_normalization="batch size times class count",
                    logit_grid="full resized input grid, no additional downsampling",
                    reference_commit="78bac7cbe50634e0b880ef37eb8cd7e2560806e4",
                    reference_path="SemSeg-distill/utils/criterion.py")
    if distillation != expected:
        raise ValueError("CWD loss recipe differs from the fixed adaptation")
    for name in ("model/cropdistill.py", "dataset/public_agriculture.py", "model/public_losses.py"):
        if config["source_sha256"][name] != reference["source_sha256"][name]:
            raise ValueError(f"CWD student, dataset or comparison loss changed: {name}")


def prepare(args):
    from verify_public_results import verify_run

    if args.out.exists():
        raise FileExistsError("Control gates are not overwritten")
    base = load_gate(args.base_gate)
    if (digest(args.run / "config.json") != SOURCE_CONFIG_SHA
            or digest(args.source_protocol) != SOURCE_PROTOCOL_SHA
            or read_json(args.run / "initialization.json")["model_state_sha256"] != INITIAL_STATE_SHA):
        raise ValueError("CWD launch configuration, source protocol or initialization changed")
    receipt, config = verify_run(args.run, args.source_data_root)
    result = read_json(args.run / "result.json")
    validate_source(config, result, base)
    validate_replay(read_json(args.run / "checkpoint_replay.json"), result)
    official_path = args.run / "official_evaluation/all/eval_semantics.yaml"
    official = yaml.safe_load(official_path.read_text(encoding="utf-8"))
    expected = dict(zip(("soil", "crop", "weed"), receipt["per_class_IoU_percent"]))
    expected["mIoU"] = receipt["mIoU_percent"]
    if any(abs(official[key] - value) > 0.005001 for key, value in expected.items()):
        raise ValueError("Official source evaluation disagrees")
    files = ("last.pt", "config.json", "result.json", "dataset_manifest.json",
             "checkpoint_replay.json", "official_evaluation/all/eval_semantics.yaml", "initialization.json")
    dependencies = [Path(__file__).with_name(name) for name in SOURCE_FILES] + [args.protocol, args.source_protocol]
    gate = {"status": "ready", "study": "cwd_followup_v1", "prepared_utc": now(),
            "base_gate": str(args.base_gate.resolve()), "base_gate_sha256": digest(args.base_gate),
            "cohort_sha256": COHORT_SHA, "inference": INFERENCE,
            "model": config["model"], "run": str(args.run.resolve()),
            "source_mIoU_percent": receipt["mIoU_percent"],
            "source_artifacts": {name: digest(args.run / name) for name in files},
            "dependencies": [{"path": str(path.resolve()), "sha256": digest(path)} for path in dependencies],
            "original_external_results_already_known": True, "target_tuning": False}
    write_new(args.out, gate)
    print(f"Prepared supplementary control: {config['model']}", flush=True)


def load_control_gate(path):
    gate = read_json(path)
    if (gate.get("status") != "ready" or gate["study"] != "cwd_followup_v1"
            or gate["model"] not in CONTROLS or gate["cohort_sha256"] != COHORT_SHA
            or gate["inference"] != INFERENCE or gate["target_tuning"]
            or not gate["original_external_results_already_known"]):
        raise ValueError("Invalid supplementary control gate")
    if digest(gate["base_gate"]) != gate["base_gate_sha256"]:
        raise ValueError("Original model gate changed")
    base = load_gate(gate["base_gate"])
    for row in gate["dependencies"]:
        if digest(row["path"]) != row["sha256"]:
            raise ValueError("Control code or protocol changed")
    run = Path(gate["run"])
    check_hashes(run, gate["source_artifacts"])
    config, result = read_json(run / "config.json"), read_json(run / "result.json")
    if (digest(run / "config.json") != SOURCE_CONFIG_SHA
            or read_json(run / "initialization.json")["model_state_sha256"] != INITIAL_STATE_SHA):
        raise ValueError("CWD source identity changed")
    if config["model"] != gate["model"]:
        raise ValueError("Control gate and source identity disagree")
    validate_source(config, result, base)
    check_hashes(run / "source_archive", config["source_sha256"])
    return gate, base


def archive_sources(out):
    directory = out / "source_archive"
    directory.mkdir()
    for name in SOURCE_FILES:
        shutil.copyfile(Path(__file__).with_name(name), directory / name)
    return {name: digest(directory / name) for name in SOURCE_FILES}


def infer(args):
    if args.out.exists():
        raise FileExistsError("Use a new control output directory")
    gate, base = load_control_gate(args.gate)
    rows, data = load_data(base["data_root"], base["data_verification"])
    run = Path(gate["run"])
    config = read_json(run / "config.json")
    if not torch.cuda.is_available():
        raise RuntimeError("Control protocol requires CUDA FP16")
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
                raise ValueError("Invalid or nonfinite control logits")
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
                print(f"{gate['model']}: {index}/{len(rows)} native predictions saved", flush=True)
    if confusion.sum(1).tolist() != [data["pixel_counts"][str(i)] for i in range(3)]:
        raise ValueError("Incomplete control pixel support")
    write_new(args.out / "per_image.json", records)
    write_new(args.out / "per_session.json", session_records(sessions))
    result = {"status": "completed", "evidence_kind": "measured_external_cwd_followup",
              "model": gate["model"], "seed": 0, "images": len(rows), "sessions": len(sessions),
              "gate": str(args.gate.resolve()), "gate_sha256": digest(args.gate),
              "checkpoint_sha256": gate["source_artifacts"]["last.pt"], "inference": INFERENCE,
              "cohort_sha256": COHORT_SHA, "metrics": metrics(confusion), "source_sha256": sources,
              "ignored_pixels": data["pixel_counts"]["255"], "finished_utc": now(),
              "artifact_sha256": {name: digest(args.out / name) for name in
                                  ("per_image.json", "per_session.json", "environment.json")},
              "trained_on_external_data": False, "jetson_evaluated": False}
    write_new(args.out / "result.json", result)
    print(f"{gate['model']}: {result['metrics']}", flush=True)


def verify(args):
    from torchmetrics.classification import MulticlassJaccardIndex

    if args.out.exists():
        raise FileExistsError("Verified control artifacts are not overwritten")
    gate, base = load_control_gate(args.gate)
    rows, data = load_data(base["data_root"], base["data_verification"])
    result = read_json(args.run / "result.json")
    if (result.get("status") != "completed" or result["model"] != gate["model"]
            or result["evidence_kind"] != "measured_external_cwd_followup"
            or result["seed"] != 0 or result["images"] != 605 or result["sessions"] != 48
            or result["cohort_sha256"] != COHORT_SHA or result["inference"] != INFERENCE
            or result["gate_sha256"] != digest(args.gate)
            or result["checkpoint_sha256"] != gate["source_artifacts"]["last.pt"]
            or result["trained_on_external_data"] or result["jetson_evaluated"]
            or set(result["source_sha256"]) != set(SOURCE_FILES)
            or set(result["artifact_sha256"]) != {"per_image.json", "per_session.json", "environment.json"}):
        raise ValueError("Control result differs from frozen source/inference settings")
    check_hashes(args.run, result["artifact_sha256"])
    check_hashes(args.run / "source_archive", result["source_sha256"])
    records = read_json(args.run / "per_image.json")
    by_name = {row["id"]: row for row in records}
    if len(by_name) != len(records) or set(by_name) != {row["id"] for row in rows}:
        raise ValueError("Incomplete or duplicated control prediction records")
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
            raise ValueError("Invalid native control prediction/target")
        previous = metric.confmat.clone()
        metric.update(torch.from_numpy(prediction.astype(np.int64)), torch.from_numpy(target.astype(np.int64)))
        current = (metric.confmat - previous).numpy()
        ignored = int((target == 255).sum())
        if (current.tolist() != stored["confusion_matrix"] or ignored != stored["ignored_pixels"]
                or ignored != row["pixel_counts"]["255"]):
            raise ValueError("Independent control image confusion disagrees")
        add_session(sessions, row["session"], current, ignored)
        prediction_hashes.append({"id": name, "sha256": stored["sha256"]})
    confusion = metric.confmat.numpy()
    measured = metrics(confusion)
    if (confusion.sum(1).tolist() != [data["pixel_counts"][str(i)] for i in range(3)]
            or measured != result["metrics"] or result["ignored_pixels"] != data["pixel_counts"]["255"]
            or session_records(sessions) != read_json(args.run / "per_session.json")):
        raise ValueError("Independent control global/session confusion disagrees")
    difference = float(np.max(np.abs(np.array(measured["per_class_IoU_percent"]) / 100 - metric.compute().numpy())))
    if difference > 2 * np.finfo(np.float32).eps:
        raise ValueError("Control IoU exceeds FP32 roundoff bound")
    args.out.mkdir(parents=True)
    receipt = {"status": "passed", "evidence_kind": "verified_external_cwd_followup",
               "model": gate["model"], "checked_utc": now(), "images": len(rows), "sessions": len(sessions),
               "source_mIoU_percent": gate["source_mIoU_percent"], "metrics": measured,
               "integer_confusion_exact_match": True, "torchmetrics_fp32_max_absolute_difference": difference,
               "gate_sha256": digest(args.gate), "result_sha256": digest(args.run / "result.json"),
               "checkpoint_sha256": result["checkpoint_sha256"], "prediction_hashes": prediction_hashes,
               "source_sha256": archive_sources(args.out), "independent_scorer": "TorchMetrics, ignore_index=255",
               "original_external_results_already_known": True}
    write_new(args.out / "verified_control.json", receipt)
    label = "Student + CWD (adapted)"
    line = (f"{label} & {gate['source_mIoU_percent']:.2f} & {measured['mIoU_percent']:.2f} & "
            + " & ".join(f"{value:.2f}" for value in measured["per_class_IoU_percent"]) + r" \\")
    (args.out / "external_control.tex").write_text("\n".join([
        "% Supplementary control selected after original external results were known.",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Model & Source mIoU & External mIoU & Soil & Crop & Weed \\",
        r"\midrule", line, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    print(f"Verified {gate['model']}: {measured}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("prepare")
    for name in ("base-gate", "run", "source-data-root", "protocol", "source-protocol", "out"):
        preparation.add_argument("--" + name, type=Path, required=True)
    inference = sub.add_parser("infer")
    inference.add_argument("--gate", type=Path, required=True)
    inference.add_argument("--out", type=Path, required=True)
    verification = sub.add_parser("verify")
    for name in ("gate", "run", "out"):
        verification.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"prepare": prepare, "infer": infer, "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
