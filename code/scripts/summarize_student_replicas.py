"""Generate seed and paired-contrast tables only for the complete 15-run study."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from cropandweed_transfer_common import (COHORT_SHA, INFERENCE, check_hashes, digest,
    exact_files, metrics, now, read_json, validate_replay, write_new)
from run_cropandweed_replica import STUDY_SHA, load_replica_gate
from run_student_replica import load_study
from student_replication_common import MODELS, summarize_complete
from summarize_cropandweed_cwd import LABELS, collect as collect_seed_zero
from verify_public_results import verify_run


def require_complete(study, external):
    missing = []
    for seed in (1, 2):
        for model in MODELS:
            name = f"{model}_seed{seed}"
            paths = (study / name / "result.json", study / name / "checkpoint_replay.json",
                     external / f"{name}_gate.json", external / name / "result.json",
                     external / f"{name}_verified/verified_replica.json")
            missing.extend(str(path) for path in paths if not path.is_file())
    if missing:
        raise ValueError(f"Incomplete replication study: {len(missing)} required artifacts missing; first: {missing[0]}")


def checked_external(root, model, seed):
    name = f"{model}_seed{seed}"
    gate_path, run = root / f"{name}_gate.json", root / name
    receipt_path = root / f"{name}_verified/verified_replica.json"
    gate, _ = load_replica_gate(gate_path)
    result, receipt = read_json(run / "result.json"), read_json(receipt_path)
    if (gate["model"] != model or gate["seed"] != seed or receipt["status"] != "passed"
            or receipt["evidence_kind"] != "verified_external_student_replica"
            or result["status"] != "completed" or result["evidence_kind"] != "measured_external_student_replica"
            or any(row["model"] != model or row["seed"] != seed or row["images"] != 605
                   or row["sessions"] != 48 or row["gate_sha256"] != digest(gate_path)
                   or row["checkpoint_sha256"] != gate["source_artifacts"]["last.pt"]
                   for row in (result, receipt))
            or result["inference"] != INFERENCE or result["cohort_sha256"] != COHORT_SHA
            or result["trained_on_external_data"] or result["jetson_evaluated"]
            or receipt["result_sha256"] != digest(run / "result.json")
            or receipt["source_metrics"] != gate["source_metrics"]
            or not receipt["integer_confusion_exact_match"] or receipt["metrics"] != result["metrics"]
            or result["source_sha256"] != gate["source_sha256"]
            or receipt["source_sha256"] != gate["source_sha256"]):
        raise ValueError("External replica receipt, result or gate disagrees")
    confusion = np.asarray(receipt["metrics"]["confusion_matrix"], dtype=np.int64)
    if confusion.shape != (3, 3) or (confusion < 0).any() or metrics(confusion) != receipt["metrics"]:
        raise ValueError("External replica metrics disagree with the integer confusion")
    check_hashes(run, result["artifact_sha256"])
    check_hashes(run / "source_archive", result["source_sha256"])
    check_hashes(receipt_path.parent / "source_archive", receipt["source_sha256"])
    names = [row["id"] + ".png" for row in receipt["prediction_hashes"]]
    if len(names) != 605 or len(set(names)) != 605:
        raise ValueError("External replica prediction coverage is incomplete")
    exact_files(run / "predictions/semantics", names)
    check_hashes(run / "predictions/semantics",
                 {row["id"] + ".png": row["sha256"] for row in receipt["prediction_hashes"]})
    return receipt, gate, {str(path.resolve()): digest(path) for path in (gate_path, receipt_path)}


def latex_tables(records, statistics):
    labels = dict(zip(MODELS, LABELS))
    short_labels = dict(zip(MODELS, ("CE", "Uniform KD", "Crop--weed KD", "All-boundary KD", "CWD")))
    tables = {}
    for domain in ("source", "external"):
        rows = [r"\begin{tabular}{llrrrr}", r"\toprule",
                r"Model & Seed & mIoU & Soil & Crop & Weed \\", r"\midrule"]
        for model in MODELS:
            for seed in (0, 1, 2):
                values = next(row[domain] for row in records if row["model"] == model and row["seed"] == seed)
                numbers = [values["mIoU_percent"], *values["per_class_IoU_percent"]]
                rows.append(f"{labels[model]} & {seed} & " + " & ".join(f"{x:.2f}" for x in numbers) + r" \\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        tables[f"{domain}_individual_seeds.tex"] = "\n".join(rows) + "\n"
        means = [r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"Model & mIoU & Soil & Crop & Weed \\", r"\midrule"]
        for model in MODELS:
            row = statistics["models"][domain][model]
            values = [row["mIoU_percent"], *row["per_class_IoU_percent"]]
            means.append(labels[model] + " & " + " & ".join(
                f"${x['mean']:.2f} \\pm {x['sample_std_ddof1']:.2f}$" for x in values) + r" \\")
        means += [r"\bottomrule", r"\end{tabular}"]
        tables[f"{domain}_seed_summary.tex"] = "\n".join(means) + "\n"
        contrasts = [r"\begin{tabular}{lrrrr}", r"\toprule",
                     r"Contrast & Seed 0 & Seed 1 & Seed 2 & Mean $\pm$ SD \\", r"\midrule"]
        for key, value in statistics["paired_mIoU_differences_pp"][domain].items():
            left, right = key.split("_minus_")
            contrasts.append(f"{short_labels[left]} minus {short_labels[right]} & "
                             + " & ".join(f"{x:+.2f}" for x in value["values_by_seed"])
                             + f" & ${value['mean']:+.2f} \\pm {value['sample_std_ddof1']:.2f}$" + r" \\")
        contrasts += [r"\bottomrule", r"\end{tabular}"]
        tables[f"{domain}_paired_contrasts.tex"] = "\n".join(contrasts) + "\n"
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "external-runs", "original-external", "cwd-external", "source-data-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new verified replication summary directory")
    require_complete(args.study, args.external_runs)
    if digest(args.study / "study.json") != STUDY_SHA:
        raise ValueError("Frozen replication plan changed")
    study = load_study(args.study)
    seed_zero, evidence = collect_seed_zero(args.original_external, args.cwd_external)
    original = {row["model"]: row for row in seed_zero}
    records, source_receipts = [], []
    torch.set_num_threads(4)
    for model in MODELS:
        for seed in (0, 1, 2):
            run = Path(study["references"][model]["run"]) if seed == 0 else args.study / f"{model}_seed{seed}"
            source, config = verify_run(run, args.source_data_root)
            result = read_json(run / "result.json")
            validate_replay(read_json(run / "checkpoint_replay.json"), result)
            if config["model"] != model or config["seed"] != seed:
                raise ValueError("Unexpected source model or seed")
            source_receipts.append(source)
            if seed == 0:
                row = original[model]
                if (result["checkpoint_sha256"] != study["references"][model]["checkpoint_sha256"]
                        or result["config_sha256"] != study["references"][model]["config_sha256"]
                        or result["checkpoint_sha256"] != row["checkpoint_sha256"]
                        or source["mIoU_percent"] != row["source_mIoU_percent"]):
                    raise ValueError("Seed-0 source and external comparison differ")
                external = row["metrics"]
            else:
                receipt, gate, paths = checked_external(args.external_runs, model, seed)
                evidence.update(paths)
                if (source["mIoU_percent"] != gate["source_metrics"]["mIoU_percent"]
                        or source["per_class_IoU_percent"] != gate["source_metrics"]["per_class_IoU_percent"]
                        or result["checkpoint_sha256"] != receipt["checkpoint_sha256"]):
                    raise ValueError("Replica source scores or checkpoint differ from external gate")
                external = receipt["metrics"]
            keys = ("mIoU_percent", "per_class_IoU_percent")
            records.append({"model": model, "seed": seed, "source": {key: source[key] for key in keys},
                            "external": {key: external[key] for key in keys}})
            print(f"Verified summary input {model} seed {seed}", flush=True)
    statistics = summarize_complete(records)
    args.out.mkdir(parents=True)
    archive = args.out / "source_archive"
    archive.mkdir()
    sources = {}
    for path in sorted(Path(__file__).parent.glob("*.py")):
        shutil.copyfile(path, archive / path.name)
        sources[path.name] = digest(archive / path.name)
    write_new(args.out / "replication_summary.json", {
        "status": "passed", "evidence_kind": "complete_verified_student_replication",
        "created_utc": now(), "study_sha256": STUDY_SHA, "cohort_sha256": COHORT_SHA,
        "inference": INFERENCE, "evidence_sha256": evidence, "records": records,
        "source_verification": source_receipts, "statistics": statistics,
        "generator_sha256": digest(__file__), "source_sha256": sources,
        "limitations": ["Three student seeds conditional on one fixed teacher.",
                        "Existing development cohort; no fresh geographic test.",
                        "Seed standard deviation is not a geographic confidence interval."]})
    for name, table in latex_tables(records, statistics).items():
        (args.out / name).write_text(table, encoding="utf-8")
    print(json.dumps({"status": "passed", "run_count": len(records), "tables": 6}), flush=True)


if __name__ == "__main__":
    main()
