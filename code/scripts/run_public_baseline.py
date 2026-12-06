"""Train fixed-budget public-data baselines and save auditable results.

CWFID is a pilot, with the duplicate upstream test ID removed before training.
No early stopping or checkpoint selection uses the CWFID test set. PhenoBench
uses the official train/val split. The optional SAM + FAA teacher is supervised;
the student_kd_* arms separately evaluate output-logit distillation. They do
not evaluate the original two-stage feature/logit CropDistill pipeline.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.public_agriculture import PublicAgriculture, public_splits, sha256
from model.cropdistill import SegFieldStudent
from model.teacher import SegFieldTeacher
from model.public_losses import (interface_supervision, teacher_correct_logit_distillation,
                                 weighted_logit_distillation)
from model.public_cwd import channelwise_logit_distillation
from model.public_quotient_kd import (QUOTIENT_MODES, quotient_recipe,
                                      quotient_spatial_distillation)
from model.public_quotient_controls import (QUOTIENT_CONTROL_MODES, control_recipe,
                                            control_distillation, validate_scale_calibration)
from model.public_distillation import (KD_MODELS, teacher_provenance, load_frozen_teacher,
                                       frozen_teacher_logits, state_digest)
from utils import SegmentationMetrics

ADAPTER_CONTROLS = ("sam_faa_ce", "sam_mlp_adapter")
CANDIDATE_MODELS = ("sam_periodic_row_adapter",)
MATCHED_STUDENT_MODELS = ("student_supervised", "student_kd_uniform", "student_kd_cwd")


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def load_resume_checkpoint(path, config, initialization_hash):
    """Validate the stored objective before restoring any mutable training state."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("config") != config:
        raise ValueError("Checkpoint configuration differs from the current training recipe")
    if saved.get("initialization_sha256") != initialization_hash:
        raise ValueError("Student initialization record changed since training started")
    return saved


def build_model(name, pretrained=True, sam_checkpoint=None, mit_directory=None):
    if name == "segformer_b0":
        from model.public_segformer import build_segformer_b0
        return build_segformer_b0(pretrained=pretrained, directory=mit_directory)
    if name in ("sam_faa", "sam_faa_logit_bce", "sam_frozen_decoder",
                *ADAPTER_CONTROLS, *CANDIDATE_MODELS):
        if sam_checkpoint is None:
            raise ValueError("SAM teacher requires an explicit official checkpoint path")
        model = SegFieldTeacher(sam_checkpoint=str(sam_checkpoint), num_classes=3,
                                gradient_checkpointing=True)
        if name == "sam_frozen_decoder":
            # Construct the same decoder initialization before removing FAA.
            model.sam_encoder.clear_adapters()
            model.adapter_map = {}
            model.adapter_positions = []
        elif name == "sam_mlp_adapter":
            from model.public_adapter_controls import replace_with_mlp_adapters
            replace_with_mlp_adapters(model)
        elif name == "sam_periodic_row_adapter":
            from model.periodic_row_adapter import replace_with_periodic_row_adapters
            replace_with_periodic_row_adapters(model)
        return model
    if name == "student_supervised" or name in KD_MODELS:
        return SegFieldStudent(num_classes=3, pretrained=pretrained)
    if name != "lraspp":
        raise ValueError(f"Unknown public-data model: {name}")
    return lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None,
        num_classes=3)


def logits(model, images):
    result = model(images)
    if isinstance(result, tuple):
        return result[0]
    return result["logits"] if "logits" in result else result["out"]


@torch.inference_mode()
def evaluate(model, loader, output, amp):
    model.eval()
    metric = SegmentationMetrics(3)
    per_image = []
    prediction_dir = output / "predictions" / "semantics"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for batch in loader:
        images = batch["image"].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            prediction_logits = logits(model, images)
        prediction = F.interpolate(prediction_logits.float(), batch["mask"].shape[-2:],
                                   mode="bilinear", align_corners=False).argmax(1).cpu()
        metric.update(prediction, batch["mask"])
        local = SegmentationMetrics(3)
        local.update(prediction, batch["mask"])
        per_image.append({"name": batch["name"][0], **local.compute()})
        Image.fromarray(prediction[0].numpy().astype(np.uint8)).save(
            prediction_dir / (batch["name"][0] + ".png"))
    write_json(output / "per_image.json", per_image)
    return metric.compute()


@torch.inference_mode()
def benchmark(model, shape, amp):
    """GPU model latency only; exclude decode, transfers, and postprocessing."""
    model.eval()
    image = torch.zeros((1, 3, *shape), device="cuda")
    times = []
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for _ in range(30):
            logits(model, image)
        torch.cuda.synchronize()
        for _ in range(100):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            logits(model, image)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    return {"backend": "PyTorch CUDA", "precision": "AMP FP16" if amp else "FP32",
            "device": torch.cuda.get_device_name(0), "input_shape": [1, 3, *shape],
            "warmup": 30, "iterations": 100, "latency_ms_samples": times,
            "latency_ms_median": float(np.median(times)),
            "latency_ms_p95": float(np.percentile(times, 95)),
            "fps_from_mean_latency": 1000.0 / float(np.mean(times)),
            "power_mode": "uncontrolled laptop", "scope": "GPU model inference only",
            "jetson_measurement": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cwfid", "phenobench"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", choices=["lraspp", "student_supervised", "segformer_b0", "sam_faa", "sam_faa_logit_bce", "sam_frozen_decoder", *ADAPTER_CONTROLS, *CANDIDATE_MODELS, *KD_MODELS], required=True)
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--mit-directory", type=Path)
    parser.add_argument("--adapter-control-reference", type=Path,
                        help="Passed pre-training initialization diagnostic directory")
    parser.add_argument("--adapter-control-protocol", type=Path)
    parser.add_argument("--candidate-reference", type=Path,
                        help="Recorded seed-0 MLP run used by the frozen development gate")
    parser.add_argument("--candidate-protocol", type=Path)
    parser.add_argument("--candidate-validation", type=Path,
                        help="Passed pre-training candidate integration receipt")
    parser.add_argument("--teacher-run", type=Path,
                        help="Completed public teacher run with successful full checkpoint replay")
    parser.add_argument("--kd-scale-calibration", type=Path,
                        help="Frozen initial training-input calibration for scaled CWD only")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--long-side", type=int, default=512)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--training-only", action="store_true",
                        help="Save a stability diagnostic without held-out prediction or timing")
    parser.add_argument("--strict-fp32", action="store_true",
                        help="Use FP32 student training and fail on nonfinite gradients")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment protocol requires a CUDA GPU")
    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError("Positive epochs and batch size >= 2 required")
    if args.strict_fp32 and (args.model not in MATCHED_STUDENT_MODELS or args.workers < 1):
        raise ValueError("Strict FP32 requires a registered student and at least one data worker")
    is_kd = args.model in KD_MODELS
    if is_kd and (args.teacher_run is None or args.sam_checkpoint is None):
        raise ValueError("Logit KD requires --teacher-run and --sam-checkpoint")
    if not is_kd and args.teacher_run is not None:
        raise ValueError("--teacher-run is valid only for student_kd_* arms")
    if (args.model == "student_kd_scaled_cwd") != (args.kd_scale_calibration is not None):
        raise ValueError("Exactly the scaled-CWD control requires --kd-scale-calibration")
    if args.model not in ADAPTER_CONTROLS and (args.adapter_control_reference or args.adapter_control_protocol):
        raise ValueError("Adapter-control references are valid only for the registered adapter controls")
    if args.model in ADAPTER_CONTROLS and args.training_only:
        raise ValueError("The recorded adapter controls require full fixed-budget evaluation")
    candidate_inputs = (args.candidate_reference, args.candidate_protocol, args.candidate_validation)
    if args.model not in CANDIDATE_MODELS and any(value is not None for value in candidate_inputs):
        raise ValueError("Candidate provenance inputs are valid only for candidate models")
    if args.model in CANDIDATE_MODELS and (any(value is None for value in candidate_inputs)
                                           or args.training_only):
        raise ValueError("The candidate pilot requires all provenance inputs and full evaluation")
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.strict_fp32:
        torch.backends.cudnn.allow_tf32 = False
    pairs, manifest = public_splits(args.data_root, args.dataset)
    eval_split = "test" if args.dataset == "cwfid" else "val"
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if (run / "result.json").exists() or (run / "training_completion.json").exists():
        raise FileExistsError(f"Completed result already exists: {run}")
    if (run / "config.json").exists() and not args.resume:
        raise FileExistsError("Use a new output path, or --resume for this exact configuration")
    manifest_path = run / "dataset_manifest.json"
    if args.resume:
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Dataset contents changed since the original run")
    else:
        write_json(manifest_path, manifest)
    code_root = Path(__file__).resolve().parents[1]
    sources = {path.relative_to(code_root).as_posix(): sha256(path)
               for path in code_root.rglob("*.py") if "__pycache__" not in path.parts}
    config = {"schema_version": 1, "dataset": args.dataset, "model": args.model,
              "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
              "long_side": args.long_side, "learning_rate": args.lr,
              "optimizer": "AdamW", "weight_decay": 0.0001, "loss": "unweighted CE",
              "schedule": "per-step polynomial, exponent 0.9", "augmentations": "horizontal/vertical flips p=0.5",
              "pretraining": "torchvision MobileNet_V3_Large_Weights.IMAGENET1K_V1",
              "selection": "final epoch, fixed budget; no held-out checkpoint selection",
              "eval_split": eval_split, "eval_targets": "native resolution; upsample logits before argmax",
              "train_size": len(pairs["train"]), "eval_size": len(pairs[eval_split]),
              "manifest_sha256": sha256(manifest_path), "source_sha256": sources,
              "cudnn_deterministic": True,
              "bitwise_determinism_guaranteed": False}
    if args.strict_fp32:
        config.update({"student_training_precision": "FP32, TF32 disabled",
                       "data_workers": args.workers, "reject_nonfinite_gradients": True,
                       "source_evaluation_precision": "AMP FP16"})
    if args.model in ("sam_faa", "sam_faa_logit_bce", "sam_frozen_decoder",
                      *ADAPTER_CONTROLS, *CANDIDATE_MODELS):
        if args.sam_checkpoint is None or not args.sam_checkpoint.is_file():
            raise FileNotFoundError("--sam-checkpoint must identify downloaded official weights")
        config.update({"pretraining": "official SAM ViT-B", "sam_checkpoint_sha256": sha256(args.sam_checkpoint),
                       "loss": "unweighted CE + 0.1 * mean gate BCE",
                       "boundary": "four-connected crop/weed contacts, radius 3 input pixels, area-pooled targets",
                       "adapter_after_blocks_zero_based": [0, 2, 4, 6, 8, 10],
                       "decoder": "single final ViT grid, two upsampling stages, width 256",
                       "sam_geometry": "interpolated absolute positions; no padding to 1024",
                       "frozen_sam_backbone": True, "gradient_checkpointing": True})
        if args.model == "sam_frozen_decoder":
            config.update({"loss": "unweighted CE", "boundary": None,
                           "adapter_after_blocks_zero_based": []})
        elif args.model == "sam_faa_logit_bce":
            config["loss"] = "unweighted CE + 0.1 * mean gate BCEWithLogits in FP32"
        elif args.model in ADAPTER_CONTROLS:
            from public_adapter_control_protocol import control_provenance
            config.update({"loss": "unweighted CE", "boundary": None})
            config["adapter_control"] = control_provenance(
                config, args.adapter_control_reference, args.adapter_control_protocol, code_root)
        elif args.model in CANDIDATE_MODELS:
            from periodic_row_protocol import candidate_provenance
            config.update({"loss": "unweighted CE", "boundary": None})
            config["candidate"] = candidate_provenance(
                config, args.candidate_reference, args.candidate_protocol,
                args.candidate_validation, code_root)
    if args.model == "segformer_b0":
        from model.public_segformer import pretraining_provenance
        config.update({"pretraining": "official nvidia/mit-b0 ImageNet-1k encoder",
                       "segformer": pretraining_provenance(args.mit_directory),
                       "training_logits": "bilinear to mask resolution before CE, align_corners=False"})
    if is_kd:
        teacher_record = teacher_provenance(args.teacher_run, manifest, args.long_side,
                                             args.sam_checkpoint, code_root)
        config.update({"loss": "unweighted CE + normalized logit KL(T||S) * temperature^2",
                       "distillation": {"teacher": teacher_record, "coefficient": 1.0,
                                        "temperature": 3.0, "emphasis": 2.0, "radius": 3,
                                        "boundary_kind": KD_MODELS[args.model],
                                        "weight_normalization": "sum over all valid pixels in the batch",
                                        "feature_distillation": False,
                                        "teacher_receives_same_augmented_input": True}})
        if args.model == "student_kd_teacher_correct":
            config.update({
                "loss": "unweighted CE + teacher-correct normalized logit KL(T||S) * temperature^2"
            })
            config["distillation"].update({
                "emphasis": None,
                "radius": None,
                "weight_normalization": "sum over teacher-correct valid pixels in the batch",
                "teacher_correct_mask": (
                    "argmax(teacher logits) equals source ground truth; ignore label excluded"
                ),
                "mechanism_role": "prior-art diagnostic baseline; not claimed as a novel method",
            })
        if args.model == "student_kd_cwd":
            config["loss"] = "unweighted CE + 3 * channelwise spatial KL(T||S) * temperature^2"
            config["distillation"].update({
                "method": "CWD output-logit adaptation, Shu et al. ICCV 2021",
                "coefficient": 3.0, "temperature": 4.0, "emphasis": None, "radius": None,
                "boundary_kind": None, "weight_normalization": "batch size times class count",
                "logit_grid": "full resized input grid, no additional downsampling",
                "reference_commit": "78bac7cbe50634e0b880ef37eb8cd7e2560806e4",
                "reference_path": "SemSeg-distill/utils/criterion.py",
            })
        if args.model in QUOTIENT_MODES:
            config["loss"] = "unweighted CE + 3 * quotient spatial KL(T||S) * temperature^2"
            config["distillation"].update(quotient_recipe(args.model))
        if args.model in QUOTIENT_CONTROL_MODES:
            calibration = None
            if args.kd_scale_calibration is not None:
                calibration = json.loads(args.kd_scale_calibration.read_text(encoding="utf-8"))
                validate_scale_calibration(calibration, args.seed, manifest,
                                           config["manifest_sha256"], teacher_record)
            config["loss"] = "unweighted CE + registered SQD control loss * coefficient"
            config["distillation"].update(control_recipe(args.model, calibration))
            if args.kd_scale_calibration is not None:
                config["distillation"]["scale_calibration_sha256"] = sha256(args.kd_scale_calibration)
    if args.training_only:
        config.update({"training_only": True, "eval_split": None, "eval_size": 0,
                       "eval_targets": "not evaluated"})
    if args.resume:
        if json.loads((run / "config.json").read_text()) != config:
            raise ValueError("Configuration or source files differ; start a new run")
    else:
        write_json(run / "config.json", config)
    for relative, expected_hash in sources.items():
        source = code_root / relative
        destination = run / "source_archive" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if sha256(destination) != expected_hash:
                raise ValueError(f"Archived source changed: {relative}")
        else:
            shutil.copyfile(source, destination)
        if sha256(destination) != expected_hash:
            raise ValueError(f"Source changed during archiving: {relative}")
    environment = {"started_utc": datetime.now(timezone.utc).isoformat(),
                   "python": platform.python_version(), "torch": torch.__version__,
                   "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                   "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                   "platform": platform.platform(), "command": sys.argv}
    if args.strict_fp32 and args.resume:
        previous_environment = json.loads((run / "environment.json").read_text())
        if any(previous_environment.get(key) != value for key, value in environment.items()
               if key not in {"started_utc", "command"}):
            raise ValueError("The strict FP32 runtime differs from the original run")
    write_json(run / "environment.json", environment)
    train_data = PublicAgriculture(pairs["train"], args.dataset, True, args.long_side)
    eval_data = PublicAgriculture(pairs[eval_split], args.dataset, False, args.long_side)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True,
                              drop_last=len(train_data) % args.batch_size == 1,
                              worker_init_fn=seed_worker, generator=generator)
    eval_loader = DataLoader(eval_data, batch_size=1, shuffle=False,
                             num_workers=args.workers, pin_memory=True,
                             worker_init_fn=seed_worker)
    model = build_model(args.model, pretrained=not args.resume, sam_checkpoint=args.sam_checkpoint,
                        mit_directory=args.mit_directory).cuda()
    teacher = None
    if is_kd:
        teacher = load_frozen_teacher(teacher_record, args.sam_checkpoint, build_model)
    initial_state = state_digest(model) if not args.resume else None
    if not args.resume:
        initialization = {"model_state_sha256": initial_state,
                          "seed": args.seed, "scope": "model tensors before the first optimizer update"}
        if args.model in ADAPTER_CONTROLS:
            from public_adapter_control_protocol import verify_initialization
            initialization = verify_initialization(model, config)
        elif args.model in CANDIDATE_MODELS:
            from periodic_row_protocol import verify_initialization
            initialization = verify_initialization(model, config)
        write_json(run / "initialization.json", initialization)
    initialization_hash = sha256(run / "initialization.json")
    if args.model in ADAPTER_CONTROLS:
        initialization = json.loads((run / "initialization.json").read_text())
        if (initialization["model_state_sha256"] != config["adapter_control"]["initial_model_state_sha256"]
                or initialization["decoder_state_sha256"] != config["adapter_control"]["initial_decoder_state_sha256"]
                or not initialization["reference_decoder_exact_match"]):
            raise ValueError("Adapter-control initialization receipt changed")
    elif args.model in CANDIDATE_MODELS:
        initialization = json.loads((run / "initialization.json").read_text())
        if (initialization["model_state_sha256"] != config["candidate"]["initial_model_state_sha256"]
                or initialization["decoder_state_sha256"] != config["candidate"]["initial_decoder_state_sha256"]
                or not initialization["reference_decoder_exact_match"]):
            raise ValueError("Candidate initialization receipt changed")
    if args.model == "student_kd_scaled_cwd":
        initialization = json.loads((run / "initialization.json").read_text())
        if initialization["model_state_sha256"] != calibration["model_state_sha256"]:
            raise ValueError("Scaled CWD student initialization differs from calibration")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda", enabled=not args.strict_fp32)
    first_epoch, global_step, history = 0, 0, []
    if args.resume:
        saved = load_resume_checkpoint(run / "last.pt", config, initialization_hash)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        first_epoch, global_step, history = saved["epoch"], saved["global_step"], saved["history"]
        generator.set_state(saved["loader_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
    total_steps = args.epochs * len(train_loader)
    started = time.perf_counter()
    print(json.dumps({k: v for k, v in config.items() if k != "source_sha256"}), flush=True)
    for epoch in range(first_epoch, args.epochs):
        model.train()
        total_loss, seen, skipped_updates = 0.0, 0, 0
        total_ce, total_kd = 0.0, 0.0
        sample_order = hashlib.sha256() if args.strict_fp32 else None
        for batch in train_loader:
            lr = args.lr * (1 - global_step / total_steps) ** 0.9
            for group in optimizer.param_groups:
                group["lr"] = lr
            image, mask = batch["image"].cuda(non_blocking=True), batch["mask"].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=not args.strict_fp32):
                if is_kd:
                    with torch.autocast("cuda", dtype=torch.float16):
                        target_logits = frozen_teacher_logits(teacher, image)
                    prediction_logits = logits(model, image)
                    ce_loss = F.cross_entropy(prediction_logits, mask)
                    if args.model == "student_kd_cwd":
                        kd_loss = channelwise_logit_distillation(target_logits, prediction_logits, mask,
                                                                 temperature=config["distillation"]["temperature"])
                    elif args.model in QUOTIENT_MODES:
                        centered, conditional = QUOTIENT_MODES[args.model]
                        kd_loss = quotient_spatial_distillation(
                            target_logits, prediction_logits, mask,
                            temperature=config["distillation"]["temperature"],
                            centered=centered, conditional=conditional)
                    elif args.model in QUOTIENT_CONTROL_MODES:
                        kd_loss = control_distillation(args.model, target_logits, prediction_logits,
                                                       mask, batch["name"])
                    elif args.model == "student_kd_teacher_correct":
                        kd_loss = teacher_correct_logit_distillation(
                            target_logits, prediction_logits, mask,
                            temperature=config["distillation"]["temperature"])
                    else:
                        kd_loss = weighted_logit_distillation(target_logits, prediction_logits, mask,
                                                              boundary_kind=KD_MODELS[args.model])
                    loss = ce_loss + config["distillation"]["coefficient"] * kd_loss
                elif args.model in ("sam_faa", "sam_faa_logit_bce"):
                    use_logits = args.model == "sam_faa_logit_bce"
                    prediction_logits, boundary_maps = model(image, return_boundary_logits=use_logits)
                    loss = F.cross_entropy(prediction_logits, mask)
                    # Probability BCE must run outside autocast; gates are cast to FP32.
                    with torch.autocast("cuda", enabled=False):
                        loss = loss + 0.1 * interface_supervision(boundary_maps, mask, from_logits=use_logits)
                else:
                    prediction_logits = logits(model, image)
                    if prediction_logits.shape[-2:] != mask.shape[-2:]:
                        prediction_logits = F.interpolate(prediction_logits.float(), mask.shape[-2:],
                                                          mode="bilinear", align_corners=False)
                    loss = F.cross_entropy(prediction_logits, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            if sample_order is not None:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"),
                                         error_if_nonfinite=True)
                optimizer.step()
                sample_order.update(json.dumps(batch["name"]).encode("ascii"))
            else:
                scaler.scale(loss).backward()
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped_updates += int(scaler.get_scale() < previous_scale)
            total_loss += loss.item() * image.shape[0]
            if is_kd:
                total_ce += ce_loss.item() * image.shape[0]
                total_kd += kd_loss.item() * image.shape[0]
            seen += image.shape[0]
            global_step += 1
        row = {"epoch": epoch + 1, "train_loss": total_loss / seen,
               "step": global_step, "amp_skipped_updates": skipped_updates,
               "amp_scale": None if args.strict_fp32 else scaler.get_scale(),
               "elapsed_seconds_this_invocation": time.perf_counter() - started}
        if sample_order is not None:
            row.update({"successful_updates": global_step, "samples_seen": seen,
                        "sample_order_sha256": sample_order.hexdigest()})
        if is_kd:
            loss_name = "distillation_loss" if args.model == "student_kd_residual_mse" else "distillation_kl"
            row.update({"cross_entropy": total_ce / seen, loss_name: total_kd / seen})
        history.append(row)
        write_json(run / "training.json", history)
        saved = {"model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch + 1, "global_step": global_step,
                 "history": history, "loader_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all(), "python_rng": random.getstate(),
                 "numpy_rng": np.random.get_state(), "config": config}
        saved["initialization_sha256"] = initialization_hash
        torch.save(saved, run / "last.pt.tmp")
        (run / "last.pt.tmp").replace(run / "last.pt")
        print(json.dumps(row), flush=True)
    if teacher is not None:
        del teacher
        torch.cuda.empty_cache()
    if args.training_only:
        completion = {"status": "completed", "evidence_kind": "training_stability_diagnostic",
                      "held_out_predictions_evaluated": False, "epochs": args.epochs,
                      "attempted_updates": global_step,
                      "skipped_updates": sum(row["amp_skipped_updates"] for row in history),
                      "final_amp_scale": scaler.get_scale(),
                      "checkpoint_sha256": sha256(run / "last.pt"),
                      "config_sha256": sha256(run / "config.json"),
                      "finished_utc": datetime.now(timezone.utc).isoformat()}
        write_json(run / "training_completion.json", completion)
        print(json.dumps(completion, indent=2), flush=True)
        return
    metrics = evaluate(model, eval_loader, run, amp=True)
    timing = benchmark(model, eval_data[0]["image"].shape[-2:], amp=True)
    if args.strict_fp32:
        timing["power_mode"] = "uncontrolled"
    write_json(run / "timing.json", timing)
    result = {"schema_version": 1, "status": "completed", "evidence_kind": "measured_public_data",
              "scope": "public_logit_distillation" if is_kd else (
                  "candidate_development_pilot" if args.model in CANDIDATE_MODELS else (
                      "supervised_pilot" if args.dataset == "cwfid" else "supervised_baseline")),
              "dataset": args.dataset, "model": args.model, "seed": args.seed,
              "epochs": args.epochs, "train_size": len(train_data), "eval_size": len(eval_data),
              "eval_split": eval_split, "classes": manifest["classes"], "metrics": metrics,
              "checkpoint_sha256": sha256(run / "last.pt"), "config_sha256": sha256(run / "config.json"),
              "initialization_sha256": initialization_hash,
              "manifest_sha256": sha256(manifest_path), "parameters": sum(p.numel() for p in model.parameters()),
              "distillation_evaluated": is_kd, "jetson_evaluated": False,
              "finished_utc": datetime.now(timezone.utc).isoformat()}
    if args.strict_fp32:
        result.update({"attempted_updates": global_step, "successful_updates": global_step,
                       "training_sha256": sha256(run / "training.json")})
    write_json(run / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
