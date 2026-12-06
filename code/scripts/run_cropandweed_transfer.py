"""Prepare the verified five-model gate, then infer one archived model per process."""

import argparse
import importlib.util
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

from cropandweed_transfer_common import (MODELS, COHORT_SHA, INFERENCE, add_session,
    check_hashes, digest, label_confusion, load_data, load_gate, metrics, now,
    read_json, session_records, validate_replay, write_new)


def prepare(args):
    # This mode performs no model inference and does not import model code.
    from verify_public_results import verify_collection, verify_run

    if args.out.exists():
        raise FileExistsError("Model gates are not overwritten")
    _, data = load_data(args.data_root, args.data_verification)
    receipts, _ = verify_collection(args.kd_root, args.source_data_root, list(MODELS[2:]), [0], "logit_kd")
    runs = {MODELS[0]: args.supervised_run, MODELS[1]: args.teacher_run,
            **{name: args.kd_root / f"{name}_seed0" for name in MODELS[2:]}}
    for name in MODELS[:2]:
        receipt, _ = verify_run(runs[name], args.source_data_root)
        receipts.append(receipt)
    by_model = {row["model"]: row for row in receipts}
    models = {}
    for name, run in runs.items():
        config, result = read_json(run / "config.json"), read_json(run / "result.json")
        if (config["dataset"] != "phenobench" or config["seed"] != 0
                or config["epochs"] != 30 or config["long_side"] != 512
                or config["manifest_sha256"] != data["source_manifest_sha256"]):
            raise ValueError("Source model does not match the frozen transfer protocol")
        if name in MODELS[2:]:
            if config["distillation"]["teacher"]["checkpoint_sha256"] != by_model[MODELS[1]]["checkpoint_sha256"]:
                raise ValueError("KD teacher differs from the teacher selected for transfer")
        replay = read_json(run / "checkpoint_replay.json")
        validate_replay(replay, result)
        official_path = run / "official_evaluation/all/eval_semantics.yaml"
        official = yaml.safe_load(official_path.read_text(encoding="utf-8"))
        scores = by_model[name]
        expected = dict(zip(("soil", "crop", "weed"), scores["per_class_IoU_percent"]))
        expected["mIoU"] = scores["mIoU_percent"]
        if any(abs(official[key] - value) > 0.005001 for key, value in expected.items()):
            raise ValueError("Official PhenoBench evaluation disagrees")
        files = ["last.pt", "config.json", "result.json", "dataset_manifest.json",
                 "checkpoint_replay.json", "official_evaluation/all/eval_semantics.yaml"]
        models[name] = {"run": str(run.resolve()), "source_mIoU_percent": scores["mIoU_percent"],
                        "artifacts": {filename: digest(run / filename) for filename in files},
                        "parameters": scores["parameters"]}
    artifact_paths = [args.protocol, args.data_verification, args.data_root / "cohort.json",
                      args.data_root / "download_complete.json", Path(__file__),
                      Path(__file__).with_name("cropandweed_transfer_common.py"),
                      Path(__file__).with_name("verify_public_results.py")]
    gate = {"status": "ready", "prepared_utc": now(), "cohort_sha256": COHORT_SHA,
            "data_root": str(args.data_root.resolve()),
            "data_verification": str(args.data_verification.resolve()),
            "inference": INFERENCE, "models": models,
            "artifacts": [{"path": str(path.resolve()), "sha256": digest(path)} for path in artifact_paths],
            "source_verification": "all five saved prediction sets independently rescored; official rounded scores and full checkpoint replay agree",
            "external_inference_performed": False}
    write_new(args.out, gate)
    print(f"Ready: {len(models)} source models; no external inference performed", flush=True)


def archived_runner(run, config):
    root = (run / "source_archive").resolve()
    check_hashes(root, config["source_sha256"])
    prefixes = ("model", "dataset", "boundary", "utils", "run_public_baseline")
    if any(name == prefix or name.startswith(prefix + ".") for name in sys.modules for prefix in prefixes):
        raise RuntimeError("Model imports already loaded; use a fresh inference process")
    sys.path[:0] = [str(root), str(root / "scripts")]
    path = root / "scripts/run_public_baseline.py"
    spec = importlib.util.spec_from_file_location("transfer_archived_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, imported in list(sys.modules.items()):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            filename = getattr(imported, "__file__", None)
            if filename and not Path(filename).resolve().is_relative_to(root):
                raise RuntimeError(f"Model import escaped source archive: {name}")
    return module


def infer(args):
    if args.out.exists():
        raise FileExistsError("Use a fresh output directory; predictions are not overwritten")
    gate = load_gate(args.gate)
    rows, data = load_data(gate["data_root"], gate["data_verification"])
    run = Path(gate["models"][args.model]["run"])
    config = read_json(run / "config.json")
    if args.model == "sam_faa_logit_bce":
        if args.sam_checkpoint is None or digest(args.sam_checkpoint) != config["sam_checkpoint_sha256"]:
            raise ValueError("Teacher needs its recorded official SAM initialization")
    if not torch.cuda.is_available():
        raise RuntimeError("This fixed experiment requires CUDA FP16")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    runner = archived_runner(run, config)
    model = runner.build_model(args.model, pretrained=False, sam_checkpoint=args.sam_checkpoint)
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if saved["config"] != config or saved["epoch"] != config["epochs"]:
        raise ValueError("Not the recorded final source checkpoint")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    del saved
    model = model.cuda().eval()
    args.out.mkdir(parents=True)
    predictions = args.out / "predictions/semantics"
    predictions.mkdir(parents=True)
    source_dir = args.out / "source_archive"
    source_dir.mkdir()
    sources = {}
    for filename in ("run_cropandweed_transfer.py", "cropandweed_transfer_common.py"):
        shutil.copyfile(Path(__file__).with_name(filename), source_dir / filename)
        sources[filename] = digest(source_dir / filename)
    environment = {"started_utc": now(), "python": platform.python_version(), "torch": torch.__version__,
                   "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                   "platform": platform.platform(), "command": sys.argv}
    write_new(args.out / "environment.json", environment)
    root = Path(gate["data_root"])
    confusion, sessions, records = np.zeros((3, 3), np.int64), {}, []
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            name = row["id"]
            with Image.open(root / "images" / (name + ".jpg")) as image:
                if image.mode != "RGB" or image.size != (1920, 1088):
                    raise ValueError("Unexpected image mode or native geometry")
                tensor = TF.to_tensor(TF.resize(image, INFERENCE["input_hw"], antialias=True))
            tensor = TF.normalize(tensor, INFERENCE["normalization_mean"], INFERENCE["normalization_std"])
            with torch.autocast("cuda", dtype=torch.float16):
                output = runner.logits(model, tensor.unsqueeze(0).cuda())
            if output.ndim != 4 or output.shape[:2] != (1, 3) or not torch.isfinite(output).all():
                raise ValueError("Invalid or nonfinite model logits")
            prediction = F.interpolate(output.float(), (1088, 1920), mode="bilinear",
                                       align_corners=False).argmax(1)[0].cpu().numpy().astype(np.uint8)
            with Image.open(root / "semantics" / (name + ".png")) as image:
                target = np.array(image)
            current = label_confusion(prediction, target)
            ignored = int(np.count_nonzero(target == 255))
            if ignored != row["pixel_counts"]["255"]:
                raise ValueError("Ignored pixel count changed")
            confusion += current
            add_session(sessions, row["session"], current, ignored)
            destination = predictions / (name + ".png")
            Image.fromarray(prediction).save(destination)
            records.append({"id": name, "session": row["session"], "sha256": digest(destination),
                            "ignored_pixels": ignored, "confusion_matrix": current.tolist()})
            if index % 100 == 0:
                print(f"{args.model}: {index}/{len(rows)} native predictions saved", flush=True)
    expected_support = [data["pixel_counts"][str(i)] for i in range(3)]
    if confusion.sum(1).tolist() != expected_support:
        raise ValueError("Not all nonignored cohort pixels were scored")
    write_new(args.out / "per_image.json", records)
    write_new(args.out / "per_session.json", session_records(sessions))
    result = {"status": "completed", "evidence_kind": "measured_external_transfer",
              "model": args.model, "seed": 0, "images": len(rows), "sessions": len(sessions),
              "cohort_sha256": COHORT_SHA, "gate": str(args.gate.resolve()), "gate_sha256": digest(args.gate),
              "checkpoint_sha256": gate["models"][args.model]["artifacts"]["last.pt"],
              "config_sha256": gate["models"][args.model]["artifacts"]["config.json"],
              "inference": INFERENCE, "metrics": metrics(confusion), "source_sha256": sources,
              "ignored_pixels": data["pixel_counts"]["255"], "finished_utc": now(),
              "artifact_sha256": {name: digest(args.out / name) for name in
                                  ("per_image.json", "per_session.json", "environment.json")},
              "trained_on_external_data": False, "jetson_evaluated": False}
    write_new(args.out / "result.json", result)
    print(f"{args.model}: {result['metrics']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gate = sub.add_parser("prepare")
    for name in ("supervised-run", "teacher-run", "kd-root", "source-data-root", "data-root",
                 "data-verification", "protocol", "out"):
        gate.add_argument("--" + name, type=Path, required=True)
    inference = sub.add_parser("infer")
    inference.add_argument("--gate", type=Path, required=True)
    inference.add_argument("--model", choices=MODELS, required=True)
    inference.add_argument("--sam-checkpoint", type=Path)
    inference.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    (prepare if args.command == "prepare" else infer)(args)


if __name__ == "__main__":
    main()
