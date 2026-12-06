"""Revision experiments: stronger teacher, feature-level KD, and ablations.

This is a separate runner; it does not modify the frozen public-data protocol.
All arms use the same PhenoBench split, 30-epoch budget, optimizer, schedule,
augmentation, and MobileNetV3-Large student as the original study.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.segmentation import (deeplabv3_resnet50,
                                             DeepLabV3_ResNet50_Weights)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from dataset.public_agriculture import PublicAgriculture, public_splits, sha256
from model.cropdistill import SegFieldStudent
from model.public_losses import weighted_logit_distillation


ARMS = ("teacher_deeplab", "kd_uniform_deeplab", "kd_crop_weed_deeplab",
        "kd_at_deeplab", "kd_cwd_feature_sam", "kd_uniform_segformer",
        "kd_crop_weed_segformer", "kd_wide_sam", "kd_ablation_sam")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False


def build_student(pretrained=True):
    return SegFieldStudent(num_classes=3, pretrained=pretrained)


def build_deeplab(pretrained=True):
    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
    model = deeplabv3_resnet50(weights=weights)
    model.classifier[4] = nn.Conv2d(256, 3, 1)
    return model


def build_sam_teacher(sam_checkpoint):
    from model.teacher import SegFieldTeacher
    model = SegFieldTeacher(sam_checkpoint=str(sam_checkpoint), num_classes=3,
                            gradient_checkpointing=True)
    return model


def forward_logits(model, images):
    out = model(images)
    if isinstance(out, tuple):
        return out[0]
    if isinstance(out, dict):
        return out.get("logits", out.get("out"))
    if hasattr(out, "logits"):
        return out.logits
    return out


def load_deeplab_teacher(path):
    model = build_deeplab(pretrained=False)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    return model


def load_sam_teacher(path, sam_checkpoint):
    model = build_sam_teacher(sam_checkpoint)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    return model


def load_segformer_teacher(path):
    from model.public_segformer import build_segformer_b0
    model = build_segformer_b0(pretrained=False)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    return model


def attention_map(feature):
    attention = feature.pow(2).sum(dim=1, keepdim=True)
    attention = F.normalize(attention.flatten(2), p=2, dim=-1)
    return attention


def channelwise_feature_distillation(teacher_feature, student_feature, temperature=4.0):
    """Spatial-softmax channel distillation on matched decoder feature maps.

    This is the feature-level form of Shu et al. (ICCV 2021), applied to the
    teacher's pre-classifier decoder feature and a trainable projection of the
    student's fused decoder feature. The projection is training-only and is
    discarded at inference.
    """
    if teacher_feature.ndim != 4 or student_feature.ndim != 4:
        raise ValueError("Feature distillation expects BCHW tensors")
    if teacher_feature.shape[0] != student_feature.shape[0]:
        raise ValueError("Teacher and student batch sizes differ")
    if teacher_feature.shape[1] != student_feature.shape[1]:
        raise ValueError("Projection must match the teacher channel count")
    if student_feature.shape[-2:] != teacher_feature.shape[-2:]:
        student_feature = F.interpolate(student_feature.float(), teacher_feature.shape[-2:],
                                        mode="bilinear", align_corners=False)
    teacher_probability = F.softmax(
        teacher_feature.detach().float().flatten(2) / temperature, dim=-1)
    student_log_probability = F.log_softmax(
        student_feature.float().flatten(2) / temperature, dim=-1)
    return temperature ** 2 * F.kl_div(
        student_log_probability, teacher_probability, reduction="sum"
    ) / (student_feature.shape[0] * student_feature.shape[1])


def attention_transfer_loss(teacher_feature, student_feature):
    teacher_attention = attention_map(teacher_feature.detach().float())
    student_attention = attention_map(student_feature.float())
    if student_attention.shape[-2:] != teacher_attention.shape[-2:]:
        student_attention = F.interpolate(
            student_attention.view(student_attention.shape[0], 1,
                                   *student_feature.shape[-2:]),
            teacher_feature.shape[-2:], mode="bilinear", align_corners=False).flatten(2)
    return F.mse_loss(student_attention, teacher_attention)


def evaluate(model, loader, device):
    from utils import SegmentationMetrics
    model.eval()
    metric = SegmentationMetrics(3)
    per_image = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = forward_logits(model, images)
            logits = F.interpolate(logits.float(), masks.shape[-2:], mode="bilinear",
                                   align_corners=False)
            prediction = logits.argmax(1)
            metric.update(prediction.cpu(), masks.cpu())
            local = SegmentationMetrics(3)
            local.update(prediction.cpu(), masks.cpu())
            per_image.append({"name": batch["name"][0], **local.compute()})
    return metric.compute(), per_image


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/PhenoBench")
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--sam-teacher-checkpoint", type=Path)
    parser.add_argument("--segformer-teacher-checkpoint", type=Path)
    parser.add_argument("--sam-checkpoint", type=Path, default=ROOT / "weights/sam_vit_b_01ec64.pth")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--teacher-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--at-weight", type=float, default=1000.0)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--emphasis", type=float, default=4.0)
    parser.add_argument("--radius", type=int, default=12)
    parser.add_argument("--kd-coefficient", type=float, default=1.0)
    parser.add_argument("--feature-weight", type=float, default=3.0)
    parser.add_argument("--feature-temperature", type=float, default=4.0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.output.exists() and (args.output / "result.json").exists():
        raise FileExistsError(f"Completed run exists: {args.output}")

    seed_everything(args.seed)
    torch.set_num_threads(4)
    pairs, manifest = public_splits(args.data_root, "phenobench")
    train_data = PublicAgriculture(pairs["train"], "phenobench", True, 512)
    val_data = PublicAgriculture(pairs["val"], "phenobench", False, 512)
    batch_size = args.teacher_batch_size if args.arm == "teacher_deeplab" else args.batch_size
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False,
                            num_workers=2, pin_memory=True)

    student = None
    teacher = None
    projector = None
    if args.arm == "teacher_deeplab":
        model = build_deeplab(pretrained=True)
    else:
        model = build_student(pretrained=True)
        if args.arm in ("kd_uniform_deeplab", "kd_crop_weed_deeplab", "kd_at_deeplab"):
            if args.teacher_checkpoint is None:
                raise ValueError("DeepLab teacher checkpoint required")
            teacher = load_deeplab_teacher(args.teacher_checkpoint)
        elif args.arm in ("kd_uniform_segformer", "kd_crop_weed_segformer"):
            if args.segformer_teacher_checkpoint is None:
                raise ValueError("SegFormer teacher checkpoint required")
            teacher = load_segformer_teacher(args.segformer_teacher_checkpoint)
        else:
            if args.sam_teacher_checkpoint is None:
                raise ValueError("SAM teacher checkpoint required")
            teacher = load_sam_teacher(args.sam_teacher_checkpoint, args.sam_checkpoint)
        teacher = teacher.cuda()
        if args.arm == "kd_cwd_feature_sam":
            # The student fused feature has 128 channels; the SAM teacher
            # decoder feature has 256. This projection is training-only.
            projector = nn.Conv2d(128, 256, 1).cuda()
    model = model.cuda()

    parameters = list(model.parameters())
    if projector is not None:
        parameters += list(projector.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    total_steps = args.epochs * len(train_loader)
    history = []
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)

    config = {"arm": args.arm, "seed": args.seed, "epochs": args.epochs,
              "batch_size": batch_size, "learning_rate": args.lr,
              "optimizer": "AdamW", "weight_decay": 1e-4,
              "schedule": "per-step polynomial, exponent 0.9",
              "train_size": len(train_data), "eval_size": len(val_data),
              "manifest_sha256": sha256(args.output / "dataset_manifest.json")
              if (args.output / "dataset_manifest.json").exists() else None,
              "at_weight": args.at_weight if args.arm == "kd_at_deeplab" else None,
              "temperature": args.temperature,
              "kd_coefficient": args.kd_coefficient,
              "emphasis": args.emphasis if args.arm in ("kd_wide_sam", "kd_ablation_sam",
                                                         "kd_crop_weed_deeplab",
                                                         "kd_crop_weed_segformer") else None,
              "radius": args.radius if args.arm in ("kd_wide_sam", "kd_ablation_sam",
                                                     "kd_crop_weed_deeplab",
                                                     "kd_crop_weed_segformer") else None,
              "feature_cwd": ({"temperature": args.feature_temperature,
                               "coefficient": args.feature_weight,
                               "teacher_feature": "SAM decoder pre-classifier, 256 channels",
                               "student_feature": "fused decoder, projected 128->256",
                               "projection": "training-only 1x1 convolution"}
                              if args.arm == "kd_cwd_feature_sam" else None)}
    write_json(args.output / "dataset_manifest.json", manifest)
    config["manifest_sha256"] = sha256(args.output / "dataset_manifest.json")
    write_json(args.output / "config.json", config)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_aux = 0.0
        seen = 0
        for step, batch in enumerate(train_loader):
            global_step = epoch * len(train_loader) + step
            lr = args.lr * (1 - global_step / total_steps) ** 0.9
            for group in optimizer.param_groups:
                group["lr"] = lr
            images = batch["image"].cuda(non_blocking=True)
            masks = batch["mask"].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                if args.arm == "teacher_deeplab":
                    logits = forward_logits(model, images)
                    logits = F.interpolate(logits.float(), masks.shape[-2:], mode="bilinear",
                                           align_corners=False)
                    loss = F.cross_entropy(logits, masks)
                    ce_loss = loss
                    aux_loss = torch.zeros((), device=loss.device)
                else:
                    features = model(images)
                    logits = features["logits"]
                    ce_loss = F.cross_entropy(logits, masks)
                    if args.arm in ("kd_uniform_deeplab", "kd_crop_weed_deeplab",
                                    "kd_uniform_segformer", "kd_crop_weed_segformer"):
                        with torch.no_grad():
                            teacher_logits = forward_logits(teacher, images)
                        teacher_logits = F.interpolate(teacher_logits.float(), logits.shape[-2:],
                                                       mode="bilinear", align_corners=False)
                        boundary_kind = ("uniform" if args.arm in
                                         ("kd_uniform_deeplab", "kd_uniform_segformer")
                                         else "crop_weed")
                        aux_loss = weighted_logit_distillation(
                            teacher_logits, logits, masks, radius=args.radius,
                            temperature=args.temperature, emphasis=args.emphasis,
                            boundary_kind=boundary_kind)
                    elif args.arm == "kd_at_deeplab":
                        with torch.no_grad():
                            teacher_feature = teacher.backbone(images)["out"]
                        aux_loss = attention_transfer_loss(teacher_feature, features["feat_layer2"])
                        aux_loss = args.at_weight * aux_loss
                    elif args.arm == "kd_cwd_feature_sam":
                        with torch.no_grad():
                            _, _, teacher_feature = teacher(images, return_decoder_feature=True)
                        projected = projector(features["fused"])
                        aux_loss = args.feature_weight * channelwise_feature_distillation(
                            teacher_feature, projected,
                            temperature=args.feature_temperature)
                    else:
                        with torch.no_grad():
                            teacher_logits = forward_logits(teacher, images)
                        teacher_logits = F.interpolate(teacher_logits.float(), logits.shape[-2:],
                                                       mode="bilinear", align_corners=False)
                        aux_loss = weighted_logit_distillation(
                            teacher_logits, logits, masks, radius=args.radius,
                            temperature=args.temperature, emphasis=args.emphasis,
                            boundary_kind="crop_weed")
                    loss = ce_loss + args.kd_coefficient * aux_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * images.shape[0]
            total_ce += ce_loss.item() * images.shape[0]
            total_aux += float(aux_loss) * images.shape[0]
            seen += images.shape[0]
        row = {"epoch": epoch + 1, "train_loss": total_loss / seen,
               "ce": total_ce / seen, "aux": total_aux / seen,
               "step": (epoch + 1) * len(train_loader),
               "elapsed_seconds": time.perf_counter() - started}
        history.append(row)
        write_json(args.output / "training.json", history)
        checkpoint = {"model_state_dict": model.state_dict(), "epoch": epoch + 1,
                      "config": config, "history": history}
        if projector is not None:
            checkpoint["projector_state_dict"] = projector.state_dict()
        torch.save(checkpoint, args.output / "last.pt.tmp")
        (args.output / "last.pt.tmp").replace(args.output / "last.pt")
        print(json.dumps(row), flush=True)

    metric, per_image = evaluate(model, val_loader, torch.device("cuda"))
    write_json(args.output / "per_image.json", per_image)
    result = {"status": "completed", "arm": args.arm, "seed": args.seed,
              "epochs": args.epochs, "train_size": len(train_data), "eval_size": len(val_data),
              "metrics": metric, "checkpoint_sha256": sha256(args.output / "last.pt"),
              "config_sha256": sha256(args.output / "config.json"),
              "manifest_sha256": config["manifest_sha256"],
              "parameters": sum(p.numel() for p in model.parameters()),
              "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(args.output / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
