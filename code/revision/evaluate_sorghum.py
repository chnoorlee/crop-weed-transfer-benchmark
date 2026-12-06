"""Gated native-grid Sorghum inference and independent saved-mask CPU scoring.

No target inference is performed by import, bind, check, or verify. A separately
frozen protocol declares the exact 22 run records, data manifest and code hashes.
CLI: bind --protocol P --out G; check --gate G; infer/verify --gate G
--model-id h60_student_supervised_seed0 --mode native_tiles. Each infer invocation
loads one checkpoint only. Failed output directories are intentionally retained.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image

from evaluate_horizon import (COHORTS, ROOT, MODELS, SEEDS, digest, read_json,
                              validate_run, validate_training_matrix)
from prepare_sorghum import CLASSES, decode_mask, verify_existing, publish_json
from amend_sorghum import ALIGNMENT, validate_amendment


SCRIPTS = ROOT / "code/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))
from cropandweed_transfer_common import checked_path, label_confusion, metrics  # noqa: E402


CAMPAIGN = ROOT / "results/reviewer_20261115_sorghum_v2"
FEATURE = "kd_cwd_feature_sam"
TEACHER = "sam_faa_logit_bce"
MODES = ("native_tiles", "whole_frame")
SOURCE_FILES = (
    "code/revision/evaluate_sorghum.py", "code/revision/summarize_sorghum.py",
    "code/revision/prepare_sorghum.py", "code/revision/evaluate_horizon.py",
    "code/revision/summarize_horizon.py", "code/scripts/run_cropandweed_transfer.py",
    "code/scripts/cropandweed_transfer_common.py", "code/revision/run_horizon_campaign.py",
    "code/revision/amend_sorghum.py",
)
INFERENCE = {
    "modes": list(MODES), "tile_size": 512, "whole_frame_long_side": 512,
    "tile_order": "top-left row-major; non-overlapping; no tile filtering",
    "padding": "black RGB right/bottom; native valid pixels only",
    "whole_frame_resize": "aspect-preserving RGB bilinear antialias; rounded short side",
    "teacher_whole_frame_alignment": ALIGNMENT,
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "precision": "CUDA FP16 autocast; FP32 bilinear logits before argmax",
    "align_corners": False, "batch_size": 1, "test_time_augmentation": False,
    "postprocessing": None, "deterministic_algorithms": True,
}
FEATURE_GAP = ("Historical feature-CWD training did not archive inference sources. "
               "The explicitly frozen current student snapshot and strict state load do not "
               "establish equivalence to the historical training implementation.")
_INFERENCE_STARTED = False


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def object_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def model_id(model, epochs, seed):
    return f"h{epochs}_{model}_seed{seed}"


def expected_models():
    records = [{"id": model_id(model, epoch, seed), "family": "public", "model": model,
                "epochs": epoch, "seed": seed}
               for epoch in (30, 60) for model in MODELS for seed in SEEDS]
    records += [{"id": model_id(FEATURE, 30, seed), "family": "feature", "model": FEATURE,
                 "epochs": 30, "seed": seed} for seed in SEEDS]
    records.append({"id": model_id(TEACHER, 30, 0), "family": "teacher", "model": TEACHER,
                    "epochs": 30, "seed": 0})
    return records


def validate_identities(records):
    if not isinstance(records, list) or len(records) != 22:
        raise ValueError("The frozen matrix requires exactly 22 model records")
    by_id = {row["id"]: row for row in records}
    if len(by_id) != 22 or set(by_id) != {row["id"] for row in expected_models()}:
        raise ValueError("Missing, repeated or unexpected checkpoint identity")
    for expected in expected_models():
        row = by_id[expected["id"]]
        if any(type(row.get(key)) is not type(value) or row.get(key) != value
               for key, value in expected.items()):
            raise ValueError("Checkpoint identity differs from the fixed matrix")
    return by_id


def check_binding(binding):
    path = Path(binding["path"]).resolve()
    if digest(path) != binding["sha256"]:
        raise ValueError(f"Artifact changed: {path}")
    return path


def check_sources(sources):
    if set(sources) != set(SOURCE_FILES):
        raise ValueError("Evaluator source inventory differs")
    for relative, expected in sources.items():
        if digest(checked_path(ROOT, relative)) != expected:
            raise ValueError(f"Evaluator source changed: {relative}")


def validate_protocol(protocol):
    if protocol.get("schema_version") != 2 or protocol.get("status") != "frozen_before_amended_sorghum_inference":
        raise ValueError("A V2 protocol frozen before the amended full rerun is required")
    validate_amendment(read_json(check_binding(protocol["implementation_amendment"])))
    validate_identities(protocol["models"])
    if protocol.get("inference") != INFERENCE:
        raise ValueError("Inference settings differ from the fixed two-mode design")
    check_sources(protocol["evaluator_sources"])
    if protocol.get("population") != "all_canonical_unique_paired_frames_no_filter":
        raise ValueError("The full audited unique paired population is required")


def cohort_frames(manifest):
    if manifest.get("classes") != list(CLASSES):
        raise ValueError("Unexpected class order")
    frames = manifest["frames"]
    by_id = {row["capture_id"]: row for row in frames}
    selected = manifest["canonical_unique_captures"]
    if (len(by_id) != len(frames) or not selected or selected != sorted(set(selected))
            or any(identity not in by_id for identity in selected)):
        raise ValueError("Invalid native capture inventory")
    excluded = {capture for group in manifest["duplicate_decoded_images"]
                for capture in group["captures"] if capture != group["canonical_capture"]}
    if set(selected) != set(by_id) - excluded:
        raise ValueError("The cohort omits nonduplicate paired frames")
    for row in frames:
        if (any(type(row.get(key)) is not int or row[key] <= 0 for key in ("width", "height"))
                or len(row["class_pixels"]) != 3
                or any(type(n) is not int or n < 0 for n in row["class_pixels"])
                or sum(row["class_pixels"]) != row["width"] * row["height"]):
            raise ValueError("Invalid native geometry or class support")
    return [by_id[identity] for identity in selected]


def horizon_binding(binding):
    campaign = Path(binding["path"]).resolve()
    if digest(campaign / "campaign_complete.json") != binding["completion_sha256"]:
        raise ValueError("The completed 9/27 campaign receipt changed")
    receipt = read_json(campaign / "campaign_complete.json")
    gate = receipt["training_matrix_gate"]
    if (receipt.get("status") != "completed" or gate.get("status") != "passed"
            or gate.get("training_runs") != 9 or gate.get("epochs_per_run") != 60
            or gate.get("protocol_sha256") != binding["protocol_sha256"]
            or len(receipt["source_replay_sha256"]) != 9
            or len(receipt["source_verification_sha256"]) != 9
            or len(receipt["external_result_sha256"]) != 27):
        raise ValueError("The original 9 training / 27 external campaign is incomplete")
    # Completion is bound to the campaign's protocol and every finalized receipt.
    if digest(campaign / "protocol.json") != binding["protocol_sha256"]:
        raise ValueError("The original horizon protocol changed")
    if validate_training_matrix(campaign) != gate:
        raise ValueError("The original completed training matrix changed")
    expected_runs = {f"{model}/seed{seed}" for model in MODELS for seed in SEEDS}
    replay_files = {identity: campaign / "train" / identity / "checkpoint_replay.json"
                    for identity in expected_runs}
    verification_files = {f"{model}/seed{seed}": campaign / "source_verification" / model / f"seed{seed}.json"
                          for model in MODELS for seed in SEEDS}
    external_files = {f"{cohort}/{model}/seed{seed}": campaign / "external" / cohort / model / f"seed{seed}/result.json"
                      for cohort in COHORTS for model in MODELS for seed in SEEDS}
    for field, paths in (("source_replay_sha256", replay_files),
                         ("source_verification_sha256", verification_files),
                         ("external_result_sha256", external_files)):
        if set(receipt[field]) != set(paths) or any(digest(path) != receipt[field][key] for key, path in paths.items()):
            raise ValueError(f"The completed horizon evidence changed: {field}")
    return receipt


def source_score(result):
    value = result["metrics"]
    confusion = np.asarray(value["confusion_matrix"])
    if (confusion.shape != (3, 3) or not np.issubdtype(confusion.dtype, np.integer)
            or (confusion < 0).any() or int(confusion.sum()) != value["valid_pixels"]):
        raise ValueError("Invalid source confusion matrix")
    score = metrics(confusion)["mIoU_percent"]
    recorded = value.get("mIoU_percent", 100 * value.get("mIoU", float("nan")))
    if not math.isclose(score, recorded, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Source score differs from its saved confusion matrix")
    return score


def bind_model(declared):
    """Called only after the original campaign is complete, never during training."""
    row = dict(declared)
    run = Path(row["run"]).resolve()
    config, result = read_json(run / "config.json"), read_json(run / "result.json")
    if row["family"] == "public":
        config, result, _, _ = validate_run(run, row["epochs"], row["model"], row["seed"])
    else:
        identity_key = "arm" if row["family"] == "feature" else "model"
        if (config.get(identity_key) != row["model"] or config.get("seed") != row["seed"]
                or config.get("epochs") != row["epochs"] or result.get("status") != "completed"
                or any(result.get(key) != config[key] for key in (identity_key, "seed", "epochs"))):
            raise ValueError("Historical feature/teacher identity or completion differs")
        for filename, key in (("last.pt", "checkpoint_sha256"), ("config.json", "config_sha256"),
                              ("dataset_manifest.json", "manifest_sha256")):
            if digest(run / filename) != result.get(key):
                raise ValueError(f"Historical model artifact changed: {filename}")
    files = ["config.json", "result.json", "last.pt", "dataset_manifest.json"]
    files += [name for name in ("training.json", "initialization.json") if (run / name).is_file()]
    row.update(run=str(run), artifacts={name: digest(run / name) for name in files},
               source_miou_percent=source_score(result))
    if row["family"] == "feature":
        snapshot = row["inference_snapshot"]
        if set(snapshot["source_sha256"]) != {"model/cropdistill.py"}:
            raise ValueError("Feature inference snapshot must freeze the standalone student module")
        for relative, expected in snapshot["source_sha256"].items():
            if digest(checked_path(Path(snapshot["root"]), relative)) != expected:
                raise ValueError("Feature inference snapshot changed")
        row["historical_source_limitation"] = FEATURE_GAP
    else:
        if not config.get("source_sha256"):
            raise ValueError("Missing original inference source archive")
        for relative, expected in config["source_sha256"].items():
            if digest(checked_path(run / "source_archive", relative)) != expected:
                raise ValueError("Original source archive changed")
    return row


def bind_gate(protocol_path, destination):
    """Bind declared runs after all 9/27 work completes; no target inference."""
    protocol_path, destination = Path(protocol_path).resolve(), Path(destination)
    protocol = read_json(protocol_path)
    validate_protocol(protocol)
    check_binding(protocol["manifest"])
    manifest = verify_existing(Path(protocol["manifest"]["data_root"]))
    cohort_frames(manifest)
    horizon_binding(protocol["horizon_campaign"])
    sam = protocol["sam_checkpoint"]
    check_binding(sam)
    records = [bind_model(row) for row in protocol["models"]]
    teacher = next(row for row in records if row["family"] == "teacher")
    if read_json(Path(teacher["run"]) / "config.json").get("sam_checkpoint_sha256") != sam["sha256"]:
        raise ValueError("Teacher SAM initialization differs")
    gate = {"status": "ready", "prepared_utc": utc_now(), "target_inference_performed": False,
            "protocol": {"path": str(protocol_path), "sha256": digest(protocol_path)},
            "manifest": protocol["manifest"], "horizon_campaign": protocol["horizon_campaign"],
            "evaluator_sources": protocol["evaluator_sources"], "sam_checkpoint": sam,
            "implementation_amendment": protocol["implementation_amendment"],
            "inference": INFERENCE, "models": records}
    destination.parent.mkdir(parents=True, exist_ok=True)
    publish_json(destination, gate)
    return gate


def load_gate(path, audit_data=False):
    gate = read_json(path)
    if gate.get("status") != "ready" or gate.get("inference") != INFERENCE:
        raise ValueError("A completed bound gate is required")
    protocol = read_json(check_binding(gate["protocol"]))
    validate_protocol(protocol)
    for key in ("manifest", "horizon_campaign", "evaluator_sources", "sam_checkpoint", "implementation_amendment"):
        if gate[key] != protocol[key]:
            raise ValueError(f"Gate differs from frozen protocol: {key}")
    horizon_binding(gate["horizon_campaign"])
    check_binding(gate["sam_checkpoint"])
    manifest_path = check_binding(gate["manifest"])
    data_root = Path(gate["manifest"]["data_root"]).resolve()
    if manifest_path != data_root / "manifest.json":
        raise ValueError("Manifest path and audited data root disagree")
    manifest = verify_existing(data_root) if audit_data else read_json(manifest_path)
    frames = cohort_frames(manifest)
    models = validate_identities(gate["models"])
    declared = validate_identities(protocol["models"])
    for identity, row in models.items():
        for key, value in declared[identity].items():
            if row.get(key) != value:
                raise ValueError("Model binding differs from frozen declaration")
        run = Path(row["run"])
        for name, expected in row["artifacts"].items():
            if digest(checked_path(run, name)) != expected:
                raise ValueError("A final source artifact changed")
        if not {"last.pt", "config.json", "result.json", "dataset_manifest.json"}.issubset(row["artifacts"]):
            raise ValueError("Incomplete model artifact binding")
        if bind_model(row) != row:
            raise ValueError("Source score or provenance differs from bound model")
    return gate, manifest, frames


def output_dir(gate_path, identity, mode):
    if identity not in {row["id"] for row in expected_models()} or mode not in MODES:
        raise ValueError("Unregistered checkpoint/mode")
    return Path(gate_path).resolve().parent / "evaluations" / mode / identity


def provenance(gate_path, gate, row, mode):
    return {"gate_sha256": digest(gate_path), "protocol_sha256": gate["protocol"]["sha256"],
            "manifest_sha256": gate["manifest"]["sha256"],
            "evaluator_sources": gate["evaluator_sources"], "model_record_sha256": object_digest(row),
            "model_id": row["id"], "mode": mode, "inference": INFERENCE}


def native_tiles(rgb, tile_size=512):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or tile_size <= 0:
        raise ValueError("Expected native uint8 RGB and positive tile size")
    height, width = rgb.shape[:2]
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            valid_h, valid_w = min(tile_size, height - top), min(tile_size, width - left)
            tile = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            tile[:valid_h, :valid_w] = rgb[top:top + valid_h, left:left + valid_w]
            yield top, left, valid_h, valid_w, tile


def predict_native(rgb, predict, tile_size=512):
    stitched = np.empty(rgb.shape[:2], dtype=np.uint8)
    for top, left, height, width, tile in native_tiles(rgb, tile_size):
        prediction = np.asarray(predict(Image.fromarray(tile), (tile_size, tile_size)))
        if prediction.shape != (tile_size, tile_size) or not np.isin(prediction, (0, 1, 2)).all():
            raise ValueError("Tile prediction does not match the complete tile grid")
        stitched[top:top + height, left:left + width] = prediction[:height, :width]
    return stitched


def whole_frame_size(width, height):
    return (max(1, round(height * 512 / max(width, height))),
            max(1, round(width * 512 / max(width, height))))


def teacher_whole_frame_input(image, model_name, mode):
    """Pad only the descriptive SAM whole-frame call, before normalization."""
    if model_name != TEACHER or mode != "whole_frame":
        return image, None
    if image.mode != "RGB":
        raise ValueError("Teacher padding requires RGB")
    width, height = image.size
    patch = ALIGNMENT["patch_size"]
    padded = Image.new("RGB", (((width + patch - 1) // patch) * patch,
                               ((height + patch - 1) // patch) * patch), (0, 0, 0))
    padded.paste(image, (0, 0))
    return padded, (height, width)


def crop_teacher_logits(output, content_hw, padded_hw):
    import torch

    if (output.ndim != 4 or output.shape[:2] != (1, 3)
            or not output.is_floating_point() or not torch.isfinite(output).all()):
        raise ValueError("Expected finite floating-point teacher logits")
    if (len(content_hw) != 2 or len(padded_hw) != 2
            or any(type(n) is not int or n <= 0 for n in (*content_hw, *padded_hw))
            or any(n > p for n, p in zip(content_hw, padded_hw))):
        raise ValueError("Teacher content must fit the padded input grid")
    restored = torch.nn.functional.interpolate(output.float(), size=padded_hw,
                                                mode="bilinear", align_corners=False)
    if not torch.isfinite(restored).all():
        raise ValueError("Teacher logits became nonfinite during padded-grid restoration")
    return restored[:, :, :content_hw[0], :content_hw[1]]


def native_argmax(output, native_hw):
    import torch

    if (output.ndim != 4 or output.shape[:2] != (1, 3)
            or not output.is_floating_point() or not torch.isfinite(output).all()):
        raise ValueError("Expected finite floating-point logits with one batch and three classes")
    restored = torch.nn.functional.interpolate(output.float(), size=native_hw,
                                                mode="bilinear", align_corners=False)
    if not torch.isfinite(restored).all():
        raise ValueError("Native-grid logits became nonfinite during FP32 restoration")
    return restored.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)


def load_frame(data_root, frame):
    paths = {kind: checked_path(data_root / "raw", frame[kind]) for kind in ("image", "mask")}
    for kind, path in paths.items():
        if digest(path) != frame[kind + "_sha256"]:
            raise ValueError(f"Native {kind} changed: {frame['capture_id']}")
    with Image.open(paths["image"]) as image:
        if image.mode != "RGB":
            raise ValueError("Native frame is no longer RGB")
        rgb = np.asarray(image).copy()
    with Image.open(paths["mask"]) as image:
        labels = decode_mask(np.asarray(image))
    if rgb.shape != (frame["height"], frame["width"], 3) or labels.shape != rgb.shape[:2]:
        raise ValueError("Native image/annotation geometry differs")
    if [int(np.count_nonzero(labels == k)) for k in range(3)] != frame["class_pixels"]:
        raise ValueError("Native semantic support differs")
    for kind, path in paths.items():
        if digest(path) != frame[kind + "_sha256"]:
            raise ValueError("Native data changed during decoding")
    return rgb, labels


def frame_record(frame, relative, prediction_hash, confusion):
    return {key: frame[key] for key in ("capture_id", "original_subset", "growth_stage", "width", "height",
                                       "image_sha256", "mask_sha256", "class_pixels")} | {
        "prediction": relative, "prediction_sha256": prediction_hash,
        "confusion_matrix": confusion.tolist()}


def aggregate_frames(frames):
    total = np.zeros((3, 3), dtype=np.int64)
    groups = {"growth_stage": {}, "original_subset": {}}
    for frame in frames:
        matrix = np.asarray(frame["confusion_matrix"])
        if (matrix.shape != (3, 3) or not np.issubdtype(matrix.dtype, np.integer)
                or (matrix < 0).any() or matrix.sum(axis=1).tolist() != frame["class_pixels"]):
            raise ValueError("Invalid per-frame native confusion matrix")
        total += matrix
        for field in groups:
            name = frame[field] if frame[field] is not None else "unreported"
            if name not in groups[field]:
                groups[field][name] = {"frame_count": 0, "confusion": np.zeros((3, 3), dtype=np.int64)}
            groups[field][name]["frame_count"] += 1
            groups[field][name]["confusion"] += matrix
    descriptive = {field: {name: {"frame_count": row["frame_count"], "metrics": metrics(row["confusion"])}
                           for name, row in sorted(values.items())} for field, values in groups.items()}
    return metrics(total), descriptive


def load_model(row, gate):
    import torch

    run = Path(row["run"])
    config = read_json(run / "config.json")
    if row["family"] == "feature":
        snapshot = row["inference_snapshot"]
        path = checked_path(Path(snapshot["root"]), "model/cropdistill.py")
        spec = importlib.util.spec_from_file_location("sorghum_frozen_student", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.SegFieldStudent(num_classes=3, pretrained=False)
        def logits(network, images):
            return network(images)["logits"]
    else:
        from run_cropandweed_transfer import archived_runner

        runner = archived_runner(run, config)
        model = runner.build_model(row["model"], pretrained=False,
                                   sam_checkpoint=Path(gate["sam_checkpoint"]["path"]))
        logits = runner.logits
    saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    if saved["config"] != config or saved["epoch"] != row["epochs"]:
        raise ValueError("Checkpoint is not the declared final training epoch")
    # The feature projector is training-only; strict loading applies to the student state.
    model.load_state_dict(saved["model_state_dict"], strict=True)
    del saved
    return model.cuda().eval(), logits


def infer(gate_path, identity, mode):
    global _INFERENCE_STARTED

    if _INFERENCE_STARTED:
        raise RuntimeError("Use a fresh process for every checkpoint/mode")
    _INFERENCE_STARTED = True
    destination = output_dir(gate_path, identity, mode)
    if destination.exists():
        raise FileExistsError("Retain the previous attempt; evaluation outputs are never overwritten")
    gate, _, frames = load_gate(gate_path, audit_data=True)
    row = validate_identities(gate["models"])[identity]
    import torch
    import torchvision
    from torchvision.transforms import functional as TF

    if not torch.cuda.is_available():
        raise RuntimeError("This fixed inference protocol requires CUDA FP16")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    destination.mkdir(parents=True)
    start = time.perf_counter()
    binding = provenance(gate_path, gate, row, mode)
    publish_json(destination / "started.json", {"status": "started", **binding, "started_utc": utc_now()})
    try:
        model, logits = load_model(row, gate)
        if (row["model"] == TEACHER and mode == "whole_frame"
                and model.sam_encoder.get_patch_size() != ALIGNMENT["patch_size"]):
            raise ValueError("Teacher patch size differs from the prospective amendment")

        def predict(image, native_hw):
            if mode == "whole_frame":
                image = TF.resize(image, whole_frame_size(*image.size), antialias=True)
            image, teacher_content_hw = teacher_whole_frame_input(image, row["model"], mode)
            padded_hw = (image.height, image.width)
            tensor = TF.normalize(TF.to_tensor(image), INFERENCE["normalization_mean"],
                                  INFERENCE["normalization_std"]).unsqueeze(0).cuda()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                output = logits(model, tensor)
            if isinstance(output, tuple):
                output = output[0]
            if teacher_content_hw is not None:
                output = crop_teacher_logits(output, teacher_content_hw, padded_hw)
            return native_argmax(output, native_hw)

        rows = []
        data_root = Path(gate["manifest"]["data_root"])
        for index, frame in enumerate(frames):
            rgb, labels = load_frame(data_root, frame)
            prediction = (predict_native(rgb, predict) if mode == "native_tiles"
                          else predict(Image.fromarray(rgb), rgb.shape[:2]))
            confusion = label_confusion(prediction, labels)
            relative = f"predictions/{index:06d}.png"
            path = destination / relative
            path.parent.mkdir(exist_ok=True)
            temporary = path.with_suffix(".png.tmp")
            with temporary.open("xb") as stream:
                Image.fromarray(prediction).save(stream, format="PNG")
            os.link(temporary, path)
            temporary.unlink()
            rows.append(frame_record(frame, relative, digest(path), confusion))
            print(f"{identity} {mode}: {index + 1}/{len(frames)}", flush=True)
        pooled, grouped = aggregate_frames(rows)
        check_sources(gate["evaluator_sources"])
        check_binding(gate["protocol"])
        check_binding(gate["manifest"])
        if digest(gate_path) != binding["gate_sha256"]:
            raise ValueError("Gate changed during inference")
        payload = {"status": "completed", "evidence_kind": "measured_public_data", **binding,
                   "frames": rows, "frame_count": len(rows), "metrics": pooled,
                   "descriptive_groups": grouped, "environment": {"python": platform.python_version(),
                   "torch": torch.__version__, "torchvision": torchvision.__version__,
                   "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0)},
                   "elapsed_seconds": time.perf_counter() - start, "finished_utc": utc_now(),
                   "historical_source_limitation": row.get("historical_source_limitation"),
                   "scoring_grid": "native valid pixels; ground truth rows / prediction columns"}
        publish_json(destination / "result.json", payload)
        return payload
    except BaseException as error:
        publish_json(destination / "failure.json", {"status": "failed", **binding,
                     "error": repr(error), "finished_utc": utc_now()})
        raise


def verify_saved(destination, frames, data_root, binding):
    """Recompute native confusion matrices from PNG files, independently on CPU."""
    destination = Path(destination)
    result_path = destination / "result.json"
    result_hash = digest(result_path)
    payload = read_json(result_path)
    if payload.get("status") != "completed" or any(payload.get(k) != v for k, v in binding.items()):
        raise ValueError("Completed result provenance differs")
    if payload.get("frame_count") != len(frames) or len(payload["frames"]) != len(frames):
        raise ValueError("Saved prediction frame coverage differs")
    actual, hashes = [], {}
    for index, (frame, recorded) in enumerate(zip(frames, payload["frames"])):
        relative = f"predictions/{index:06d}.png"
        path = checked_path(destination, relative)
        if recorded.get("prediction") != relative or digest(path) != recorded["prediction_sha256"]:
            raise ValueError("Saved native prediction changed or inventory differs")
        _, labels = load_frame(data_root, frame)
        with Image.open(path) as image:
            if image.mode != "L" or image.size != (frame["width"], frame["height"]):
                raise ValueError("Prediction PNG is not native-grid uint8 labels")
            prediction = np.asarray(image)
        confusion = label_confusion(prediction, labels)
        recomputed = frame_record(frame, relative, digest(path), confusion)
        if recomputed != recorded:
            raise ValueError("CPU native per-frame confusion or metadata differs")
        actual.append(recomputed)
        hashes[relative] = recomputed["prediction_sha256"]
    if {p.relative_to(destination).as_posix() for p in (destination / "predictions").rglob("*") if p.is_file()} != set(hashes):
        raise ValueError("Missing or extra prediction files")
    pooled, grouped = aggregate_frames(actual)
    if pooled != payload["metrics"] or grouped != payload["descriptive_groups"]:
        raise ValueError("CPU pooled/group confusion differs")
    if digest(result_path) != result_hash:
        raise ValueError("Result changed during CPU verification")
    return {"status": "passed", **binding, "result_sha256": result_hash,
            "prediction_sha256": hashes, "frame_records_sha256": object_digest(actual),
            "frame_count": len(actual), "exact_native_confusion_match": True,
            "verification": "CPU recomputation from saved native PNGs and raw RGB annotations",
            "verified_utc": utc_now()}


def verify(gate_path, identity, mode):
    gate, _, frames = load_gate(gate_path, audit_data=True)
    row = validate_identities(gate["models"])[identity]
    binding = provenance(gate_path, gate, row, mode)
    destination = output_dir(gate_path, identity, mode)
    receipt = verify_saved(destination, frames, Path(gate["manifest"]["data_root"]), binding)
    check_sources(gate["evaluator_sources"])
    check_binding(gate["protocol"])
    check_binding(gate["manifest"])
    if digest(gate_path) != binding["gate_sha256"]:
        raise ValueError("Gate changed during CPU verification")
    publish_json(destination / "cpu_verification.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("bind", "check", "infer", "verify"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--model-id")
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.command == "bind":
        if args.protocol is None or args.out is None:
            parser.error("bind requires --protocol and --out")
        bind_gate(args.protocol, args.out)
    elif args.command == "check":
        if args.gate is None:
            parser.error("check requires --gate")
        load_gate(args.gate, audit_data=True)
    else:
        if args.gate is None or args.model_id is None or args.mode is None:
            parser.error("infer/verify require --gate, --model-id and --mode")
        (infer if args.command == "infer" else verify)(args.gate, args.model_id, args.mode)


if __name__ == "__main__":
    main()
