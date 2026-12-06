"""Summarize all 20 completed and independently scored WeedsGalore runs."""

import argparse
from pathlib import Path

import numpy as np

from cropandweed_transfer_common import check_hashes, digest, metrics, now, read_json, write_new
from run_weedsgalore_transfer import (DATA_RECEIPT_SHA, INFERENCE, STUDENTS,
    TEST_COUNTS, TEST_DATE_COUNTS, archive_sources, check_prediction_set,
    load_gate, model_key, validate_model_set)
from student_replication_common import summarize_complete


LABELS = dict(zip(STUDENTS, ("Supervised", "Uniform KD", "Crop--weed KD",
                             "All-boundary KD", "CWD")))
LABELS.update({"sam_faa_logit_bce": "SAM + FAA + gate BCE",
               "sam_faa_ce": "SAM + FAA (CE)",
               "sam_mlp_adapter": "SAM + MLP adapter",
               "sam_frozen_decoder": "Frozen SAM + decoder",
               "segformer_b0": "SegFormer-B0"})


def validate_metrics(record):
    values = record["confusion_matrix"]
    if (len(values) != 3 or any(len(row) != 3 for row in values)
            or any(type(value) is not int or value < 0 for row in values for value in row)):
        raise ValueError("Expected nonnegative integer three-class confusion")
    matrix = np.array(values, np.int64)
    if matrix.sum(1).tolist() != list(TEST_COUNTS.values()) or metrics(matrix) != record:
        raise ValueError("WeedsGalore support or confusion-derived metrics disagree")


def checked_result(root, row, gate_path, gate, selected):
    key = model_key(row)
    run, verified = root / key, root / (key + "_verified")
    result = read_json(run / "result.json")
    receipt = read_json(verified / "verified_transfer.json")
    for artifact in (result, receipt):
        if (artifact["model"] != row["model"] or type(artifact["seed"]) is not int
                or artifact["seed"] != row["seed"] or artifact["images"] != 26
                or artifact["dates"] != TEST_DATE_COUNTS
                or artifact["gate_sha256"] != digest(gate_path)
                or artifact["checkpoint_sha256"] != row["source_artifacts"]["last.pt"]
                or artifact["data_receipt_sha256"] != DATA_RECEIPT_SHA
                or artifact["source_sha256"] != gate["source_sha256"]):
            raise ValueError("Result identity differs from the complete checkpoint gate")
    if (result["status"] != "completed"
            or result["evidence_kind"] != "measured_weedsgalore_source_only_transfer"
            or result["inference"] != INFERENCE or result["trained_on_weedsgalore"]
            or result["target_tuned"] or result["multispectral_input"] or result["jetson_evaluated"]
            or receipt["status"] != "passed"
            or receipt["evidence_kind"] != "verified_weedsgalore_source_only_transfer"
            or not receipt["integer_confusion_exact_match"] or receipt["metrics"] != result["metrics"]
            or receipt["result_sha256"] != digest(run / "result.json")
            or set(result["artifact_sha256"]) != {"per_image.json", "per_date.json", "environment.json"}):
        raise ValueError("Independent verification and measured result disagree")
    difference = receipt["torchmetrics_fp32_max_absolute_difference"]
    if not np.isfinite(difference) or not 0 <= difference <= 2 * np.finfo(np.float32).eps:
        raise ValueError("Independent scorer exceeds its FP32 tolerance")
    validate_metrics(receipt["metrics"])
    check_hashes(run, result["artifact_sha256"])
    for directory in (run, verified):
        check_hashes(directory / "source_archive", gate["source_sha256"])
    predictions = receipt["prediction_hashes"]
    if [item["id"] for item in predictions] != [frame["id"] for frame in selected]:
        raise ValueError("Verification omits or reorders registered predictions")
    check_prediction_set(run / "predictions/semantics", selected)
    check_hashes(run / "predictions/semantics",
                 {item["id"] + ".png": item["sha256"] for item in predictions})
    return {"model": row["model"], "seed": row["seed"], "metrics": receipt["metrics"],
            "per_date": read_json(run / "per_date.json"),
            "verification": str((verified / "verified_transfer.json").resolve()),
            "verification_sha256": digest(verified / "verified_transfer.json"),
            "result_sha256": digest(run / "result.json"),
            "checkpoint_sha256": row["source_artifacts"]["last.pt"]}


def statistics(records, gate):
    validate_model_set(records)
    by_key = {model_key(row): row for row in gate["models"]}
    paired = []
    for row in records:
        validate_metrics(row["metrics"])
        if row["model"] in STUDENTS:
            source = by_key[model_key(row)]["source_verification"]
            keys = ("mIoU_percent", "per_class_IoU_percent")
            paired.append({"model": row["model"], "seed": row["seed"],
                           "source": {key: source[key] for key in keys},
                           "external": {key: row["metrics"][key] for key in keys}})
    complete = summarize_complete(paired)
    return {"student_models": complete["models"]["external"],
            "paired_mIoU_differences_pp": complete["paired_mIoU_differences_pp"]["external"],
            "uncertainty_scope": complete["uncertainty_scope"]}


def latex_tables(records, stats):
    all_rows = [r"\begin{tabular}{llrrrr}", r"\toprule",
                r"Model & Seed & mIoU & Background & Crop & Weed \\", r"\midrule"]
    for row in records:
        values = row["metrics"]
        all_rows.append(f"{LABELS[row['model']]} & {row['seed']} & " + " & ".join(
            f"{value:.2f}" for value in [values["mIoU_percent"], *values["per_class_IoU_percent"]]) + r" \\")
    means = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Student & mIoU & Background & Crop & Weed \\", r"\midrule"]
    for model in STUDENTS:
        row = stats["student_models"][model]
        means.append(LABELS[model] + " & " + " & ".join(
            f"${value['mean']:.2f} \\pm {value['sample_std_ddof1']:.2f}$"
            for value in [row["mIoU_percent"], *row["per_class_IoU_percent"]]) + r" \\")
    contrasts = [r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"Contrast & Seed 0 & Seed 1 & Seed 2 & Mean $\pm$ SD \\", r"\midrule"]
    for key, row in stats["paired_mIoU_differences_pp"].items():
        left, right = key.split("_minus_")
        contrasts.append(f"{LABELS[left]} minus {LABELS[right]} & "
                         + " & ".join(f"{value:+.2f}" for value in row["values_by_seed"])
                         + f" & ${row['mean']:+.2f} \\pm {row['sample_std_ddof1']:.2f}$" + r" \\")
    return {name: "\n".join(rows + [r"\bottomrule", r"\end{tabular}"]) + "\n"
            for name, rows in (("weedsgalore_all_models.tex", all_rows),
                               ("weedsgalore_student_seeds.tex", means),
                               ("weedsgalore_paired_contrasts.tex", contrasts))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gate", "runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new complete-study summary directory")
    gate, (_, _, cohort, _, _) = load_gate(args.gate)
    selected = cohort["frames"]
    records = []
    for row in gate["models"]:
        records.append(checked_result(args.runs, row, args.gate, gate, selected))
        print(f"Verified summary input: {model_key(row)}", flush=True)
    stats = statistics(records, gate)
    tables = latex_tables(records, stats)
    args.out.mkdir(parents=True)
    archive_sources(args.out, gate["source_sha256"])
    write_new(args.out / "weedsgalore_summary.json", {
        "status": "passed", "evidence_kind": "complete_verified_weedsgalore_comparison",
        "created_utc": now(), "gate_sha256": digest(args.gate),
        "data_receipt_sha256": DATA_RECEIPT_SHA, "records": records,
        "statistics": stats, "source_sha256": gate["source_sha256"],
        "limitations": ["Three student seeds conditional on one fixed teacher; five single-seed controls.",
                        "Twenty-six UAV test tiles are not independent sites.",
                        "RGB-only source transfer does not evaluate the target-trained or multispectral setting.",
                        "Subsequent study; prior source and external-dataset results were known."]})
    for name, table in tables.items():
        (args.out / name).write_text(table, encoding="utf-8")
    print("Complete: 20 independently verified WeedsGalore evaluations, three tables", flush=True)


if __name__ == "__main__":
    main()
