"""Freeze WeedMap RGB cohort and inference rules without loading any model."""

import argparse
from collections import Counter
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from cropandweed_transfer_common import (checked_path, digest, load_data, now,
                                        read_json, write_new)
from weedmap_transfer_common import (ANNOTATION_SHA, ARCHIVE_SHA, AUDIT_SHA,
    CROP_RECEIPT_SHA, INFERENCE, MANIFEST_SHA, SELECTED_COUNTS, SOURCE_MANIFEST_SHA,
    STUDENTS, STUDY_SHA, VALID_COUNTS, decoded_identity, identity_key, iter_frames,
    load_audit, verify_cohort_counts)


SOURCES = ("prepare_weedmap_transfer.py", "weedmap_transfer_common.py",
           "audit_weedmap_tiles.py", "cropandweed_transfer_common.py")
CONTROLS = {
    "sam_faa_logit_bce": "phenobench_teachers_v1/sam_faa_logit_bce_seed0",
    "sam_faa_ce": "phenobench_adapter_controls_v1/sam_faa_ce_seed0",
    "sam_mlp_adapter": "phenobench_adapter_controls_v1/sam_mlp_adapter_seed0",
    "sam_frozen_decoder": "phenobench_teachers_v1/sam_frozen_decoder_seed0",
    "segformer_b0": "phenobench_segformer_v1/segformer_b0_seed0",
}


def compare_image(path, expected_hash, target_index, identity):
    if digest(path) != expected_hash:
        raise ValueError("Comparison image differs from its recorded manifest")
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError("Expected native RGB comparison image")
        array = np.asarray(image)
        decoded = decoded_identity(array)
    return {"id": identity, "sha256": expected_hash, **decoded,
            "target_matches": target_index.get(identity_key(decoded), [])}


def comparison_images(workspace, target_rows):
    target_index = {identity_key(row["rgb_identity"]): [row["id"]]
                    for row in target_rows if row["included"]}
    manifest_path = (workspace / "results/real/phenobench_student_replication_v1"
                     / "student_supervised_seed1/dataset_manifest.json")
    crop_receipt = workspace / "results/real/cropandweed_transfer_data_v1/verification.json"
    if digest(manifest_path) != SOURCE_MANIFEST_SHA or digest(crop_receipt) != CROP_RECEIPT_SHA:
        raise ValueError("Source or previous external image manifest changed")
    source = read_json(manifest_path)
    if set(source["splits"]) != {"train", "val"} or {
            key: len(value) for key, value in source["splits"].items()} != {"train": 1407, "val": 772}:
        raise ValueError("Unexpected source comparison split coverage")
    records = []
    for split in ("train", "val"):
        for row in source["splits"][split]:
            path = checked_path(workspace / "data/PhenoBench", row["image"])
            records.append(compare_image(path, row["image_sha256"], target_index,
                                         "phenobench/" + row["image"]))
            if len(records) % 400 == 0:
                print(f"Decoded comparison images: {len(records)}/2784", flush=True)
    root = workspace / "data/CropAndWeedTransfer-v1"
    rows, _ = load_data(root, crop_receipt)
    for row in rows:
        path = root / "images" / (row["id"] + ".jpg")
        records.append(compare_image(path, row["image_sha256"], target_index,
                                     "cropandweed/" + row["id"]))
        if len(records) % 400 == 0:
            print(f"Decoded comparison images: {len(records)}/2784", flush=True)
    if len(records) != 2784 or len({row["id"] for row in records}) != 2784:
        raise ValueError("Incomplete source/external image identity inventory")
    return {"images": records, "matches": [row for row in records if row["target_matches"]],
            "source_images": 2179, "previous_external_images": 605,
            "source_manifest_sha256": SOURCE_MANIFEST_SHA,
            "previous_external_receipt_sha256": CROP_RECEIPT_SHA,
            "comparison": "Exact complete decoded RGB arrays, including shape and dtype; no near-duplicate test"}


def registered_models(workspace):
    study_dir = workspace / "results/real/phenobench_student_replication_v1"
    if digest(study_dir / "study.json") != STUDY_SHA:
        raise ValueError("Registered student training study changed")
    study = read_json(study_dir / "study.json")
    models = []
    for seed in (0, 1, 2):
        for model in STUDENTS:
            reference = study["references"][model]
            run = Path(reference["run"]) if seed == 0 else study_dir / f"{model}_seed{seed}"
            row = {"model": model, "seed": seed, "run": str(run.resolve()),
                   "selection": "final epoch 30 under the unchanged registered recipe",
                   "reference_config_sha256": reference["config_sha256"]}
            if seed == 0:
                if digest(run / "last.pt") != reference["checkpoint_sha256"]:
                    raise ValueError("Registered seed-0 checkpoint changed")
                row["checkpoint_sha256"] = reference["checkpoint_sha256"]
            else:
                row["required_initial_state_sha256"] = study["initial_model_states"][str(seed)][model]
                row["checkpoint_binding"] = "required in complete model gate before target inference"
            models.append(row)
    for model, relative in CONTROLS.items():
        run = workspace / "results/real" / relative
        result, config = read_json(run / "result.json"), read_json(run / "config.json")
        if (result["status"] != "completed" or result["model"] != model or result["seed"] != 0
                or config["epochs"] != 30 or config["model"] != model or config["seed"] != 0
                or config["manifest_sha256"] != SOURCE_MANIFEST_SHA
                or digest(run / "last.pt") != result["checkpoint_sha256"]
                or digest(run / "config.json") != result["config_sha256"]):
            raise ValueError("Existing control identity differs from its final source checkpoint")
        models.append({"model": model, "seed": 0, "run": str(run.resolve()),
                       "checkpoint_sha256": result["checkpoint_sha256"],
                       "config_sha256": result["config_sha256"],
                       "selection": "existing final epoch 30, descriptive single-seed control"})
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Preserve existing preparation receipts")
    workspace = args.workspace.resolve()
    protocol = workspace / "research/WEEDMAP_TRANSFER_PROTOCOL.md"
    protocol_sha = digest(protocol)
    audit = workspace / "results/diagnostics/weedmap_tiles_v2"
    annotation = workspace / "results/diagnostics/weedmap_label_semantics_v1/annotation_check.json"
    archive, manifest = load_audit(audit, annotation)
    models = registered_models(workspace)
    rows = []
    for original, rgb, target in iter_frames(archive, manifest):
        valid = int((target != 255).sum())
        rows.append({"id": original["id"], "collection": original["collection"],
                     "frame": original["frame"], "included": bool(valid),
                     "selection_reason": "nonzero valid support" if valid else "all-black all-invalid placeholder",
                     "pixel_counts": {str(i): int((target == i).sum()) for i in (0, 1, 2, 255)},
                     "rgb_identity": decoded_identity(rgb), "target_identity": decoded_identity(target),
                     "files": original["files"]})
        if len(rows) % 100 == 0:
            print(f"Mapped and verified WeedMap frames: {len(rows)}/970", flush=True)
    selected = verify_cohort_counts(rows)
    overlap = comparison_images(workspace, rows)
    args.out.mkdir(parents=True, exist_ok=False)
    sources = args.out / "source_archive"
    sources.mkdir()
    for name in SOURCES:
        shutil.copyfile(Path(__file__).with_name(name), sources / name)
    shutil.copyfile(protocol, args.out / protocol.name)
    if digest(args.out / protocol.name) != protocol_sha:
        raise ValueError("Protocol changed during preparation")
    cohort = {"dataset": "WeedMap RedEdge RGB", "frames": rows, "included_frames": len(selected),
              "excluded_frames": len(rows) - len(selected), "collections": SELECTED_COUNTS,
              "valid_pixel_counts": VALID_COUNTS, "archive_sha256": ARCHIVE_SHA,
              "manifest_sha256": MANIFEST_SHA, "protocol_sha256": protocol_sha}
    write_new(args.out / "cohort.json", cohort)
    write_new(args.out / "exact_rgb_comparison.json", overlap)
    write_new(args.out / "evaluation_plan.json", {
        "protocol_sha256": protocol_sha, "study_sha256": STUDY_SHA, "models": models,
        "inference": INFERENCE, "model_count": 20,
        "required_before_inference": "complete verified 15-run replication summary and 20-checkpoint model gate",
        "model_inference_authorized_by_this_record": False, "target_results_known": False})
    status = "blocked_exact_overlap" if overlap["matches"] else "passed_data_preparation"
    receipt = {"status": status, "created_utc": now(), "workspace": str(workspace),
               "archive": str(archive.resolve()), "archive_sha256": ARCHIVE_SHA,
               "audit_sha256": AUDIT_SHA, "manifest_sha256": MANIFEST_SHA,
               "annotation_sha256": ANNOTATION_SHA, "protocol_sha256": protocol_sha,
               "frames": 970, "included_frames": 557, "excluded_frames": 413,
               "collections": dict(Counter(row["collection"] for row in selected)),
               "valid_pixels": sum(VALID_COUNTS.values()), "valid_pixel_counts": VALID_COUNTS,
               "exact_overlap_comparison_images": len(overlap["images"]),
               "exact_overlap_matches": len(overlap["matches"]),
               "artifact_sha256": {name: digest(args.out / name) for name in
                                   ("cohort.json", "exact_rgb_comparison.json", "evaluation_plan.json", protocol.name)},
               "source_sha256": {name: digest(sources / name) for name in SOURCES},
               "predictions_generated": False, "accuracy_measured": False,
               "model_gate_complete": False,
               "limitations": ["Exact whole-image comparison does not detect related scenes or spatial overlap.",
                               "Five orthomosaics are not five independent sites.",
                               "Same geographic region as source; exact field overlap unresolved."]}
    write_new(args.out / "receipt.json", receipt)
    if overlap["matches"]:
        raise ValueError("Exact cross-dataset overlap found; preserved blocked receipt, no inference permitted")
    print(f"{status}: 557 frames, 73773492 valid pixels, {len(models)} registered models; no inference", flush=True)


if __name__ == "__main__":
    main()
