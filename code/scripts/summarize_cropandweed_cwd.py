"""Compare the verified CWD follow-up with the original four student controls."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from cropandweed_transfer_common import (COHORT_SHA, INFERENCE, check_hashes,
    digest, exact_files, load_gate, metrics, now, read_json, write_new)
from run_cropandweed_cwd import load_control_gate


STUDENTS = ("student_supervised", "student_kd_uniform", "student_kd_crop_weed",
            "student_kd_all_boundaries", "student_kd_cwd")
LABELS = ("Student (supervised)", "Student + uniform KD", "Student + crop/weed KD",
          "Student + all-boundary KD", "Student + CWD (adapted)")


def checked_row(receipt, run, gate_path, source, expected_kind):
    result = read_json(run / "result.json")
    if (result["status"] != "completed" or result["evidence_kind"] != expected_kind
            or receipt["model"] != result["model"] or result["seed"] != 0
            or receipt["images"] != 605 or result["images"] != 605
            or receipt["sessions"] != 48 or result["sessions"] != 48
            or not receipt["integer_confusion_exact_match"]
            or receipt["result_sha256"] != digest(run / "result.json")
            or receipt["checkpoint_sha256"] != source["last.pt"]
            or result["checkpoint_sha256"] != source["last.pt"]
            or result["gate_sha256"] != digest(gate_path)
            or result["inference"] != INFERENCE or result["cohort_sha256"] != COHORT_SHA
            or result["trained_on_external_data"] or result["jetson_evaluated"]
            or receipt["metrics"] != result["metrics"]):
        raise ValueError("Verified student receipt does not match the frozen inference run")
    confusion = np.asarray(receipt["metrics"]["confusion_matrix"], dtype=np.int64)
    if confusion.shape != (3, 3) or (confusion < 0).any() or metrics(confusion) != receipt["metrics"]:
        raise ValueError("Metrics do not match the verified integer confusion matrix")
    check_hashes(run, result["artifact_sha256"])
    check_hashes(run / "source_archive", result["source_sha256"])
    predictions = receipt["prediction_hashes"]
    names = [row["id"] + ".png" for row in predictions]
    if len(names) != 605 or len(set(names)) != 605:
        raise ValueError("Incomplete or duplicated prediction receipt")
    exact_files(run / "predictions/semantics", names)
    check_hashes(run / "predictions/semantics",
                 {row["id"] + ".png": row["sha256"] for row in predictions})
    return {"model": receipt["model"], "metrics": receipt["metrics"],
            "source_mIoU_percent": receipt["source_mIoU_percent"],
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "result_sha256": receipt["result_sha256"], "run": str(run.resolve())}


def collect(original_root, cwd_root):
    base_path, cwd_path = original_root / "model_gate.json", cwd_root / "model_gate.json"
    base = load_gate(base_path)
    cwd, _ = load_control_gate(cwd_path)
    original_receipt_path = original_root / "verified/verified_transfer.json"
    cwd_receipt_path = cwd_root / "verified/verified_control.json"
    original, followup = read_json(original_receipt_path), read_json(cwd_receipt_path)
    if (original["status"] != "passed" or original["evidence_kind"] != "verified_external_transfer"
            or original["gate_sha256"] != digest(base_path)
            or original["cohort_sha256"] != COHORT_SHA
            or original["data_verification_sha256"] != digest(base["data_verification"])
            or cwd["base_gate_sha256"] != digest(base_path)
            or followup["status"] != "passed" or followup["model"] != "student_kd_cwd"
            or followup["evidence_kind"] != "verified_external_cwd_followup"
            or followup["gate_sha256"] != digest(cwd_path)
            or not followup["original_external_results_already_known"]
            or followup["source_mIoU_percent"] != cwd["source_mIoU_percent"]):
        raise ValueError("Independent receipts or common evaluation gate changed")
    for path, receipt in ((original_receipt_path, original), (cwd_receipt_path, followup)):
        check_hashes(path.parent / "source_archive", receipt["source_sha256"])
    by_model = {row["model"]: row for row in original["runs"]}
    if len(by_model) != len(original["runs"]) or set(by_model) != set(base["models"]):
        raise ValueError("Original verified model coverage changed")
    rows = []
    for model in STUDENTS[:-1]:
        receipt, source = by_model[model], base["models"][model]
        if receipt["source_mIoU_percent"] != source["source_mIoU_percent"]:
            raise ValueError("Original source score differs from its gate")
        rows.append(checked_row(receipt, original_root / f"{model}_seed0", base_path,
                                source["artifacts"], "measured_external_transfer"))
    rows.append(checked_row(followup, cwd_root / "student_kd_cwd_seed0", cwd_path,
                            cwd["source_artifacts"], "measured_external_cwd_followup"))
    evidence = [base_path, cwd_path, original_receipt_path, cwd_receipt_path]
    return rows, {str(path.resolve()): digest(path) for path in evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-runs", type=Path, required=True)
    parser.add_argument("--cwd-runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new summary output directory")
    rows, evidence = collect(args.original_runs, args.cwd_runs)
    cwd = rows[-1]
    differences = {row["model"]: {
        "source_mIoU_pp": cwd["source_mIoU_percent"] - row["source_mIoU_percent"],
        "external_mIoU_pp": cwd["metrics"]["mIoU_percent"] - row["metrics"]["mIoU_percent"]}
        for row in rows[:-1]}
    table = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Model & Source mIoU & External mIoU & Soil & Crop & Weed \\", r"\midrule"]
    for label, row in zip(LABELS, rows):
        measured = row["metrics"]
        table.append(f"{label} & {row['source_mIoU_percent']:.2f} & {measured['mIoU_percent']:.2f} & "
                     + " & ".join(f"{value:.2f}" for value in measured["per_class_IoU_percent"])
                     + r" \\")
    table.extend([r"\bottomrule", r"\end{tabular}"])
    args.out.mkdir(parents=True)
    shutil.copyfile(__file__, args.out / Path(__file__).name)
    write_new(args.out / "cwd_summary.json", {
        "status": "passed", "evidence_kind": "summary_of_verified_cwd_followup",
        "generated_utc": now(), "generator_sha256": digest(__file__),
        "evidence_sha256": evidence, "cohort_sha256": COHORT_SHA,
        "inference": INFERENCE, "models": rows, "cwd_minus_control": differences,
        "limitations": ["One seed and one fixed teacher; not a training-variance estimate.",
                        "CWD follow-up selected after the original external results were known.",
                        "Same development cohort, not a fresh confirmatory test."]})
    (args.out / "cwd_comparison.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    print({"models": len(rows), "cwd_minus_control": differences}, flush=True)


if __name__ == "__main__":
    main()
