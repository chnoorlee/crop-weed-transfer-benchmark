"""Freeze the audited WeedsGalore test cohort without loading any model."""

import argparse
from pathlib import Path
import shutil

from cropandweed_transfer_common import digest, now, write_new
from prepare_weedmap_transfer import comparison_images, registered_models
from run_weedmap_transfer import load_preparation as load_weedmap_preparation, selected_frames
from weedsgalore_transfer_common import (AUDIT_MANIFEST_SHA, AUDIT_RECEIPT_SHA,
    INFERENCE, PROTOCOL_SHA, STUDY_SHA, decoded_identity, identity_key, iter_samples,
    load_audit, verify_test_rows)


CONTROLS = {
    "sam_faa_logit_bce": "phenobench_teachers_v1/sam_faa_logit_bce_seed0",
    "sam_faa_ce": "phenobench_adapter_controls_v1/sam_faa_ce_seed0",
    "sam_mlp_adapter": "phenobench_adapter_controls_v1/sam_mlp_adapter_seed0",
    "sam_frozen_decoder": "phenobench_teachers_v1/sam_frozen_decoder_seed0",
    "segformer_b0": "phenobench_segformer_v1/segformer_b0_seed0",
}
SOURCES = ("prepare_weedsgalore_transfer.py", "weedsgalore_transfer_common.py",
           "audit_weedsgalore.py", "prepare_weedmap_transfer.py",
           "run_weedmap_transfer.py", "weedmap_transfer_common.py",
           "audit_weedmap_tiles.py", "cropandweed_transfer_common.py")


def weedmap_comparison(workspace, target_rows):
    target_index = {}
    for row in target_rows:
        target_index.setdefault(identity_key(row["rgb_identity"]), []).append(row["id"])
    preparation = load_weedmap_preparation(workspace / "results/real/weedmap_transfer_data_v1")
    _, _, cohort, archive, manifest = preparation
    records = []
    for row, rgb, _ in selected_frames(archive, manifest, cohort):
        identity = decoded_identity(rgb)
        records.append({"id": "weedmap/" + row["id"], **identity,
                        "target_matches": target_index.get(identity_key(identity), [])})
    if len(records) != 557 or len({row["id"] for row in records}) != 557:
        raise ValueError("Incomplete prior WeedMap image comparison")
    return records


def exact_comparison(workspace, target_rows):
    compatible = [{**row, "included": True} for row in target_rows]
    prior = comparison_images(workspace, compatible)
    weedmap = weedmap_comparison(workspace, target_rows)
    images = prior["images"] + weedmap
    matches = [row for row in images if row["target_matches"]]
    if len(images) != 3341 or len({row["id"] for row in images}) != 3341:
        raise ValueError("Incomplete source/prior-external image comparison")
    return {"images": images, "matches": matches, "source_images": 2179,
            "cropandweed_images": 605, "weedmap_images": 557,
            "target_images": len(target_rows),
            "comparison": "Exact complete decoded RGB arrays including shape and dtype; no transformed/near-duplicate test"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Preserve existing WeedsGalore preparation receipts")
    workspace = args.workspace.resolve()
    protocol = workspace / "research/WEEDSGALORE_TRANSFER_PROTOCOL.md"
    if digest(protocol) != PROTOCOL_SHA:
        raise ValueError("Frozen WeedsGalore protocol changed")
    root, manifest = load_audit(args.audit)
    all_rows = []
    for row, _, _ in iter_samples(root, manifest, full=True):
        all_rows.append(row)
        if len(all_rows) % 25 == 0:
            print(f"Rechecked audited samples: {len(all_rows)}/156", flush=True)
    if all_rows != manifest["samples"]:
        raise ValueError("Complete decoded inventory differs from the audit")
    test_rows = verify_test_rows([row for row in all_rows if row["split"] == "test"])
    overlap = exact_comparison(workspace, all_rows)
    models = registered_models(workspace)
    args.out.mkdir(parents=True, exist_ok=False)
    source_archive = args.out / "source_archive"
    source_archive.mkdir()
    for name in SOURCES:
        shutil.copyfile(Path(__file__).with_name(name), source_archive / name)
    shutil.copyfile(protocol, args.out / protocol.name)
    cohort = {"dataset": "WeedsGalore official RGB test split", "frames": test_rows,
              "images": 26, "native_hw": [600, 600], "test_pixels": 9_360_000,
              "date_counts": {"2023-05-25": 8, "2023-05-30": 8,
                              "2023-06-06": 8, "2023-06-15": 2},
              "valid_pixel_counts": {"0": 8_676_179, "1": 186_585, "2": 497_236},
              "audit_receipt_sha256": AUDIT_RECEIPT_SHA,
              "audit_manifest_sha256": AUDIT_MANIFEST_SHA,
              "protocol_sha256": PROTOCOL_SHA}
    write_new(args.out / "cohort.json", cohort)
    write_new(args.out / "exact_rgb_comparison.json", overlap)
    write_new(args.out / "evaluation_plan.json", {
        "protocol_sha256": PROTOCOL_SHA, "study_sha256": STUDY_SHA, "models": models,
        "inference": INFERENCE, "model_count": 20,
        "required_before_inference": "existing frozen 20-checkpoint source model gate plus new implementation gate",
        "model_inference_authorized_by_this_record": False,
        "weedsgalore_results_known": False, "target_tuning": False})
    artifacts = ("cohort.json", "exact_rgb_comparison.json", "evaluation_plan.json", protocol.name)
    status = "blocked_exact_overlap" if overlap["matches"] else "passed_data_preparation"
    write_new(args.out / "receipt.json", {
        "status": status, "created_utc": now(), "workspace": str(workspace),
        "audit_directory": str(args.audit.resolve()), "audit_receipt_sha256": AUDIT_RECEIPT_SHA,
        "audit_manifest_sha256": AUDIT_MANIFEST_SHA, "protocol_sha256": PROTOCOL_SHA,
        "images": 26, "test_pixels": 9_360_000,
        "valid_pixel_counts": cohort["valid_pixel_counts"], "date_counts": cohort["date_counts"],
        "exact_overlap_comparison_images": len(overlap["images"]),
        "exact_overlap_matches": len(overlap["matches"]),
        "artifact_sha256": {name: digest(args.out / name) for name in artifacts},
        "source_sha256": {name: digest(source_archive / name) for name in SOURCES},
        "predictions_generated": False, "accuracy_measured": False,
        "model_gate_complete": False, "target_tuning": False,
        "limitations": ["Exact whole-array comparison does not detect transformed, cropped or geographically related imagery.",
                        "This subsequent study was designed after prior-dataset results were known.",
                        "Twenty-six UAV tiles are not independent sites."]})
    if overlap["matches"]:
        raise ValueError("Exact cross-dataset overlap found; blocked receipt preserved, no inference permitted")
    print("passed_data_preparation: 26 test images, 9360000 pixels, 20 models; no inference", flush=True)


if __name__ == "__main__":
    main()
