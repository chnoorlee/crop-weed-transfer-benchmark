"""Fixed-recipe checks and paired summaries for the recorded replication study.

Metric records must first pass the separate prediction/checkpoint verifiers.
This module checks completeness and arithmetic; it does not certify evidence.
"""

import copy
import math
from statistics import mean, stdev


MODELS = ("student_supervised", "student_kd_uniform", "student_kd_crop_weed",
          "student_kd_all_boundaries", "student_kd_cwd")
SEEDS = (0, 1, 2)
TEACHER_SHA = "96b1cf632a7b5b6d40f96ed2cdbc06268b1406e8fb20da651279d21c66f6ac1c"


def validate_replica(config, reference):
    """Only the seed and archived source inventory may change from seed zero."""
    if (reference.get("seed") != 0 or config.get("seed") not in (1, 2)
            or type(config.get("seed")) is not int
            or config.get("model") not in MODELS
            or reference.get("model") != config.get("model")):
        raise ValueError("Expected a registered seed-1/2 replica and its seed-0 reference")
    if config.get("model") != "student_supervised":
        teacher = config.get("distillation", {}).get("teacher", {})
        if teacher.get("checkpoint_sha256") != TEACHER_SHA:
            raise ValueError("The fixed seed-0 FAA teacher must not change")
    candidate, original = copy.deepcopy(config), copy.deepcopy(reference)
    for key in ("seed", "source_sha256"):
        candidate.pop(key, None)
        original.pop(key, None)
    if candidate != original:
        different = sorted(key for key in candidate.keys() | original.keys()
                           if candidate.get(key) != original.get(key))
        raise ValueError(f"Replica changes the recorded recipe: {different}")


def _numbers(values):
    if len(values) != 3 or any(isinstance(value, bool) or not isinstance(value, (int, float))
                               or not math.isfinite(value) or not 0 <= value <= 100
                               for value in values):
        raise ValueError("Expected three finite class IoUs in percent")


def _summary(values):
    return {"values_by_seed": values, "mean": mean(values), "sample_std_ddof1": stdev(values)}


def summarize_complete(records):
    """Require all 15 runs and pair training seeds, never images or best scores."""
    indexed = {}
    for row in records:
        key = row["model"], row["seed"]
        if (key in indexed or key[0] not in MODELS or type(key[1]) is not int
                or key[1] not in SEEDS):
            raise ValueError(f"Duplicate or unexpected model/seed: {key}")
        for domain in ("source", "external"):
            metrics = row[domain]
            values = metrics["per_class_IoU_percent"]
            _numbers(values)
            miou = metrics["mIoU_percent"]
            if (isinstance(miou, bool) or not isinstance(miou, (int, float))
                    or not math.isfinite(miou) or abs(miou - mean(values)) > 1e-8):
                raise ValueError("mIoU must equal the mean of all three class IoUs")
        indexed[key] = row
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if set(indexed) != expected:
        raise ValueError(f"Incomplete study; missing {sorted(expected - set(indexed))}")
    models, contrasts = {}, {}
    for domain in ("source", "external"):
        models[domain] = {}
        for model in MODELS:
            metrics = [indexed[model, seed][domain] for seed in SEEDS]
            models[domain][model] = {
                "mIoU_percent": _summary([row["mIoU_percent"] for row in metrics]),
                "per_class_IoU_percent": [_summary([row["per_class_IoU_percent"][i]
                                                    for row in metrics]) for i in range(3)]}
        pairs = [(model, MODELS[0]) for model in MODELS[1:]]
        pairs.extend((model, control) for model in MODELS[2:4]
                     for control in (MODELS[1], MODELS[4]))
        contrasts[domain] = {
            f"{left}_minus_{right}": _summary([
                indexed[left, seed][domain]["mIoU_percent"]
                - indexed[right, seed][domain]["mIoU_percent"] for seed in SEEDS])
            for left, right in pairs}
    return {"evidence_kind": "arithmetic_summary_of_supplied_metrics",
            "input_evidence_verified_by_this_module": False,
            "seeds": list(SEEDS), "model_count": len(MODELS), "run_count": len(indexed),
            "models": models, "paired_mIoU_differences_pp": contrasts,
            "uncertainty_scope": "Student training seeds conditional on one fixed teacher; not site variation"}
