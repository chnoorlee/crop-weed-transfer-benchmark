"""Retain the failed V1 without decoding outcomes before a prospective V2 repair."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[2]
FAILED_CELL = "whole_frame/h30_sam_faa_logit_bce_seed0"
TRACE = "execution_logs/infer_whole_frame_h30_sam_faa_logit_bce_seed0_attempt1.log"
STATUS = "implementation_amendment_after_failure_before_outcome_review"
V1_SOURCES = (
    "code/revision/evaluate_sorghum.py", "code/revision/summarize_sorghum.py",
    "code/revision/prepare_sorghum.py", "code/revision/evaluate_horizon.py",
    "code/revision/summarize_horizon.py", "code/scripts/run_cropandweed_transfer.py",
    "code/scripts/cropandweed_transfer_common.py", "code/revision/run_horizon_campaign.py",
    "code/revision/finish_sorghum_campaign.py", "code/revision/finish_horizon_campaign.py",
)
ALIGNMENT = {
    "model": "sam_faa_logit_bce", "mode": "whole_frame", "patch_size": 16,
    "padding": "black RGB right/bottom after resize and before normalization",
    "logits": "FP32 bilinear to padded grid; top-left crop to resized content; FP32 bilinear to native grid before argmax",
}
CHANGE = {
    "model": "sam_faa_logit_bce", "mode": "whole_frame", "patch_size": 16,
    "input": "after original aspect-preserving long-side-512 resize, black RGB right/bottom padding to patch multiple before normalization",
    "output": "FP32 bilinear logits to padded input grid; top-left crop to resized content; FP32 bilinear to native grid; argmax",
    "unchanged": "all students and all native-tile computation; checkpoints, 21 frames, endpoints, pairing and selection candidates",
    "limitation": "Teacher padding changes context; the single teacher is descriptive only and does not share exactly the student whole-frame input context.",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(folder):
    folder = Path(folder).resolve()
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError("Retained campaign contains an internal link")
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = digest(path)
    return result


def validate_amendment(value):
    if (type(value.get("format")) is not int or value["format"] != 1
            or any(not isinstance(value.get(key), str) or not value[key]
                   for key in ("recorded_utc", "v1_campaign", "retained_snapshot"))
            or value.get("status") != STATUS or value.get("outcome_values_read") is not False
            or type(value.get("completed_inferences")) is not int or value["completed_inferences"] != 43
            or type(value.get("cpu_verifications")) is not int or value["cpu_verifications"] != 0
            or value.get("failed_cell") != FAILED_CELL or value.get("change") != CHANGE):
        raise ValueError("The explicit pre-readback failure amendment differs")
    files = value.get("v1_files_sha256", {})
    results = [name for name in files if name.startswith("evaluations/") and name.endswith("/result.json")]
    models = [(f"h{epoch}_{model}_seed{seed}") for epoch in (30, 60)
              for model in ("student_supervised", "student_kd_uniform", "student_kd_cwd") for seed in range(3)]
    models += [f"h30_kd_cwd_feature_sam_seed{seed}" for seed in range(3)] + ["h30_sam_faa_logit_bce_seed0"]
    expected = {f"evaluations/{mode}/{identity}/result.json" for mode in ("native_tiles", "whole_frame")
                for identity in models} - {f"evaluations/{FAILED_CELL}/result.json"}
    if (set(results) != expected
            or "campaign_complete.json" in files or TRACE not in files
            or any(name.endswith("/cpu_verification.json") for name in files)
            or "protocol.json" not in files or "gate.json" not in files
            or any(not isinstance(sha, str) or len(sha) != 64
                   or any(c not in "0123456789abcdef" for c in sha) for sha in files.values())):
        raise ValueError("The retained V1 inventory does not describe the exact failure")
    originals = ("protocol.json", "gate.json", TRACE, TRACE[:-4] + ".json",
                 f"evaluations/{FAILED_CELL}/started.json", f"evaluations/{FAILED_CELL}/failure.json")
    retained = value.get("retained_files_sha256", {})
    expected_retained = {"sources/" + name for name in V1_SOURCES} | {
        "original/" + name for name in originals} | {"original/human_design.md"}
    if (set(retained) != expected_retained
            or any(retained["original/" + name] != files.get(name) for name in originals)
            or any(not isinstance(sha, str) or len(sha) != 64
                   or any(c not in "0123456789abcdef" for c in sha) for sha in retained.values())):
        raise ValueError("The retained source and original failure bindings differ")
    return value


def check_retained(value):
    validate_amendment(value)
    if inventory(value["v1_campaign"]) != value["v1_files_sha256"]:
        raise ValueError("The original failed V1 campaign changed")
    snapshot = Path(value["retained_snapshot"])
    for relative, expected in value["retained_files_sha256"].items():
        path = snapshot / relative
        if path.resolve() != path.absolute() or not path.resolve().is_relative_to(snapshot.resolve()) or digest(path) != expected:
            raise ValueError("The retained V1 source/exception snapshot changed")
    return value


def freeze(original, snapshot, root=ROOT):
    original, snapshot, root = map(lambda p: Path(p).resolve(), (original, snapshot, root))
    if (not original.is_relative_to(root / "results") or not snapshot.is_relative_to(root / "results")
            or snapshot.is_relative_to(original) or original.is_relative_to(snapshot)):
        raise ValueError("Use distinct campaign and retained directories within results")
    if snapshot.exists():
        raise FileExistsError("Preserve the existing retained snapshot")
    before = inventory(original)
    protocol = json.loads((original / "protocol.json").read_text(encoding="utf-8"))
    sources = {**protocol["evaluator_sources"], **protocol["execution_sources"]}
    if set(sources) != set(V1_SOURCES):
        raise ValueError("Original frozen source inventory differs")
    retained = {"original/" + name: original / name for name in (
        "protocol.json", "gate.json", TRACE, TRACE[:-4] + ".json",
        f"evaluations/{FAILED_CELL}/started.json", f"evaluations/{FAILED_CELL}/failure.json")}
    for relative, expected in sources.items():
        path = root / relative
        if not path.resolve().is_relative_to(root) or digest(path) != expected:
            raise ValueError("Original frozen sources changed before retention")
        retained["sources/" + relative] = path
    human = Path(protocol["human_design"]["path"])
    if digest(human) != protocol["human_design"]["sha256"]:
        raise ValueError("Original design changed")
    retained["original/human_design.md"] = human
    hashes = {name: digest(path) for name, path in retained.items()}
    value = {"format": 1, "status": STATUS,
             "recorded_utc": datetime.now(timezone.utc).isoformat(),
             "v1_campaign": str(original), "retained_snapshot": str(snapshot),
             "outcome_values_read": False, "completed_inferences": 43,
             "cpu_verifications": 0, "failed_cell": FAILED_CELL,
             "failure": "ValueError: SAM input dimensions must be multiples of the patch size",
             "v1_files_sha256": before, "retained_files_sha256": hashes, "change": CHANGE,
             "decision": "Retain V1 unchanged; rerun all 44 cells in a fresh V2; independently CPU verify all 44 before numerical readback."}
    validate_amendment(value)
    snapshot.mkdir(parents=True)
    for name, source in retained.items():
        destination = snapshot / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if digest(destination) != hashes[name]:
            raise ValueError("Source changed during retention; preserve the partial snapshot")
    path = snapshot / "amendment.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    check_retained(value)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ROOT / "results/reviewer_20261115_sorghum_v1")
    parser.add_argument("--snapshot", type=Path, default=ROOT / "results/reviewer_20261115_sorghum_v1_retained_20261115")
    args = parser.parse_args()
    path = freeze(args.original, args.snapshot)
    print(json.dumps({"status": "retained_before_repair", "amendment": str(path), "sha256": digest(path)}))


if __name__ == "__main__":
    main()
