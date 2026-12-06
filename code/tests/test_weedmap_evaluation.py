"""Exercise evaluation contracts with CPU fixtures, never target predictions."""

import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F
from torchmetrics.classification import MulticlassJaccardIndex

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_weedmap_transfer as evaluation
from cropandweed_transfer_common import COHORT_SHA, INFERENCE as CROP_INFERENCE
from student_replication_common import summarize_complete


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def model_rows():
    rows = [{"model": model, "seed": seed}
            for model in evaluation.STUDENTS for seed in (0, 1, 2)]
    return rows + [{"model": model, "seed": 0} for model in evaluation.CONTROLS]


def summary_fixture():
    records = []
    for index, model in enumerate(evaluation.STUDENTS):
        for seed in (0, 1, 2):
            score = 50 + index + 2 * seed
            values = {"mIoU_percent": score, "per_class_IoU_percent": [score - 10, score, score + 10]}
            records.append({"model": model, "seed": seed, "source": values,
                            "external": copy.deepcopy(values)})
    return {"status": "passed", "evidence_kind": "complete_verified_student_replication",
            "study_sha256": evaluation.STUDY_SHA, "cohort_sha256": COHORT_SHA,
            "inference": copy.deepcopy(CROP_INFERENCE), "records": records,
            "statistics": summarize_complete(records),
            "source_verification": [{"model": row["model"], "seed": row["seed"],
                                     "independent_confusion_exact_match": True} for row in records]}


def test_requires_exact_twenty_registered_models():
    evaluation.validate_model_set(list(reversed(model_rows())))


@pytest.mark.parametrize("change", ["missing", "duplicate", "boolean", "new_control"])
def test_rejects_incomplete_or_substituted_model_set(change):
    rows = model_rows()
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "boolean":
        rows[0]["seed"] = False
    else:
        rows[-1]["model"] = "selected_control"
    with pytest.raises(ValueError):
        evaluation.validate_model_set(rows)


def test_complete_summary_requires_independent_receipts_and_recomputed_statistics():
    evaluation.validate_summary(summary_fixture())


@pytest.mark.parametrize("change", ["record", "receipt", "duplicate_receipt", "unverified", "arithmetic"])
def test_rejects_partial_or_inconsistent_replication_summary(change):
    summary = summary_fixture()
    if change == "record":
        summary["records"].pop()
    elif change == "receipt":
        summary["source_verification"].pop()
    elif change == "duplicate_receipt":
        summary["source_verification"][-1] = summary["source_verification"][0]
    elif change == "unverified":
        summary["source_verification"][0]["independent_confusion_exact_match"] = False
    else:
        summary["statistics"]["models"]["source"]["student_supervised"]["mIoU_percent"]["mean"] += 1
    with pytest.raises(ValueError):
        evaluation.validate_summary(summary)


def gate_fixture():
    sources = {name: "fixture" for name in evaluation.SOURCES}
    return {"status": "ready", "study": "weedmap_rgb_transfer_v1", "models": model_rows(),
            "data_receipt_sha256": evaluation.DATA_RECEIPT_SHA, "protocol_sha256": evaluation.PROTOCOL_SHA,
            "study_sha256": evaluation.STUDY_SHA, "inference": copy.deepcopy(evaluation.INFERENCE),
            "target_tuning": False, "external_inference_performed": False, "source_sha256": sources,
            "implementation_checks": {"passed_tests": 10, "source_sha256": copy.deepcopy(sources)}}


@pytest.mark.parametrize("change", ["none", "precision", "partial", "tuning", "tests", "source"])
def test_gate_checks_protocol_and_complete_implementation(change):
    gate = gate_fixture()
    if change == "none":
        evaluation.validate_gate(gate)
        return
    if change == "precision":
        gate["inference"]["precision"] = "FP32"
    elif change == "partial":
        gate["models"].pop()
    elif change == "tuning":
        gate["target_tuning"] = True
    elif change == "tests":
        gate["implementation_checks"]["passed_tests"] = 9
    else:
        gate["implementation_checks"]["source_sha256"].pop(evaluation.SOURCES[0])
    with pytest.raises(ValueError):
        evaluation.validate_gate(gate)


def test_incomplete_study_refuses_before_loading_target_or_creating_output(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("Incomplete source study must not read target data or run implementation checks")
    monkeypatch.setattr(evaluation, "load_preparation", forbidden)
    monkeypatch.setattr(evaluation, "implementation_checks", forbidden)
    args = SimpleNamespace(workspace=tmp_path, summary=tmp_path / "summary.json",
                           data=tmp_path / "target", out=tmp_path / "new_gate.json")
    with pytest.raises(ValueError, match="Incomplete replication study"):
        evaluation.prepare(args)
    assert not args.out.exists()


def test_native_rgb_resize_matches_pillow_bilinear_and_imagenet_normalization():
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (360, 480, 3), dtype=np.uint8)
    actual = evaluation.input_tensor(rgb)
    resized = np.array(Image.fromarray(rgb).resize((512, 384), Image.Resampling.BILINEAR))
    expected = resized.transpose(2, 0, 1).astype(np.float32) / 255
    expected = (expected - np.array([.485, .456, .406], np.float32)[:, None, None])
    expected /= np.array([.229, .224, .225], np.float32)[:, None, None]
    assert actual.shape == (3, 384, 512) and actual.dtype == torch.float32
    np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize("rgb", [np.zeros((384, 512, 3), np.uint8), np.zeros((360, 480, 3), np.float32)])
def test_rejects_resized_or_nonbyte_input(rgb):
    with pytest.raises(ValueError, match="native"):
        evaluation.input_tensor(rgb)


def test_logits_are_resized_before_argmax_in_fp32():
    logits = torch.tensor([[[[10., 0.]], [[0., 1.]], [[-2., -2.]]]], dtype=torch.float16)
    prediction = evaluation.native_prediction(logits)
    expected = F.interpolate(logits.float(), (360, 480), mode="bilinear", align_corners=False).argmax(1)[0]
    wrong = F.interpolate(logits.argmax(1, keepdim=True).float(), (360, 480), mode="nearest")[0, 0]
    np.testing.assert_array_equal(prediction, expected.numpy())
    assert prediction.dtype == np.uint8 and np.any(prediction != wrong.numpy())


@pytest.mark.parametrize("logits", [torch.zeros(2, 3, 2, 2), torch.zeros(1, 4, 2, 2),
                                   torch.full((1, 3, 2, 2), float("nan"))])
def test_rejects_invalid_output(logits):
    with pytest.raises(ValueError, match="finite batch-one"):
        evaluation.native_prediction(logits)


@pytest.mark.parametrize("change", ["none", "missing", "extra", "directory", "duplicate"])
def test_prediction_inventory_is_exact(tmp_path, change):
    rows = [{"id": "000/0000"}, {"id": "001/0000"}]
    for row in rows:
        path = evaluation.prediction_path(tmp_path, row)
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(np.zeros((2, 2), np.uint8)).save(path)
    if change == "none":
        evaluation.check_prediction_set(tmp_path, rows)
        return
    if change == "missing":
        (tmp_path / "000/0000.png").unlink()
    elif change == "extra":
        Image.fromarray(np.zeros((2, 2), np.uint8)).save(tmp_path / "000/0001.png")
    elif change == "directory":
        (tmp_path / "unexpected").mkdir()
    else:
        rows.append(rows[0])
    with pytest.raises(ValueError):
        evaluation.check_prediction_set(tmp_path, rows)


def test_prediction_path_cannot_escape_inventory_root(tmp_path):
    with pytest.raises(ValueError, match="root"):
        evaluation.prediction_path(tmp_path, {"id": "../outside"})


def scoring_fixture():
    prediction = np.zeros((360, 480), np.uint8)
    target = np.full((360, 480), 255, np.uint8)
    target[0, :8] = [0, 0, 0, 1, 1, 2, 2, 2]
    prediction[0, :8] = [0, 0, 1, 1, 2, 0, 2, 2]
    return prediction, target, {"confusion_matrix": [[2, 1, 0], [0, 1, 1], [1, 0, 2]],
                                "ignored_pixels": 360 * 480 - 8}


def test_independent_counts_exclude_padding_and_track_each_image():
    prediction, target, stored = scoring_fixture()
    metric = MulticlassJaccardIndex(num_classes=3, average=None, ignore_index=255)
    for _ in range(2):
        current = evaluation.independent_update(metric, prediction, target, stored)
        np.testing.assert_array_equal(current, stored["confusion_matrix"])
    np.testing.assert_array_equal(metric.confmat.numpy(), 2 * np.array(stored["confusion_matrix"]))
    np.testing.assert_allclose(metric.compute().numpy(), [0.5, 1 / 3, 0.5])


@pytest.mark.parametrize("change", ["confusion", "padding", "label", "dtype", "shape"])
def test_independent_rescorer_rejects_invalid_predictions_or_counts(change):
    prediction, target, stored = scoring_fixture()
    if change == "confusion":
        stored["confusion_matrix"][0][0] += 1
    elif change == "padding":
        stored["ignored_pixels"] -= 1
    elif change == "label":
        prediction[0, 0] = 3
    elif change == "dtype":
        prediction = prediction.astype(np.int64)
    else:
        prediction = prediction[:359]
    metric = MulticlassJaccardIndex(num_classes=3, average=None, ignore_index=255)
    with pytest.raises(ValueError):
        evaluation.independent_update(metric, prediction, target, stored)


@pytest.mark.parametrize("change", ["none", "checkpoint", "config", "receipt", "finite", "budget"])
def test_source_binding_rejects_substituted_checkpoint_or_evidence(change):
    summary = summary_fixture()
    source = summary["source_verification"][0]
    identity = {"model": source["model"], "seed": source["seed"]}
    row = {**identity, "run": "fixture_run", "source_artifacts": dict.fromkeys(evaluation.MODEL_FILES, "fixture"),
           "training_source_sha256": {"runner.py": "fixture"}, "source_verification": copy.deepcopy(source),
           "integrity": {"checkpoint_sha256": "fixture", "config_sha256": "fixture",
                         "attempted_updates": 10560, "all_model_state_finite": True,
                         "all_optimizer_state_finite": True}}
    registered = {**identity, "run": row["run"], "checkpoint_sha256": "fixture"}
    config = {**identity, "epochs": 30, "long_side": 512, "source_sha256": row["training_source_sha256"]}
    result = {**identity, "status": "completed", "checkpoint_sha256": "fixture", "config_sha256": "fixture"}
    if change == "none":
        evaluation.validate_source_binding(row, registered, config, result, summary)
        return
    if change == "checkpoint":
        registered["checkpoint_sha256"] = "different_final_checkpoint"
    elif change == "config":
        result["config_sha256"] = "different_config"
    elif change == "receipt":
        row["source_verification"]["independent_confusion_exact_match"] = False
    elif change == "finite":
        row["integrity"]["all_optimizer_state_finite"] = False
    else:
        row["integrity"]["attempted_updates"] -= 1
    with pytest.raises(ValueError):
        evaluation.validate_source_binding(row, registered, config, result, summary)


def target_summary_fixture():
    records, models = [], []
    for index, row in enumerate(model_rows()):
        confusion = np.diag(list(evaluation.VALID_COUNTS.values()))
        moved = (index + 1) * 10000
        confusion[1, 1] -= moved
        confusion[1, 0] += moved
        records.append({**row, "metrics": evaluation.metrics(confusion)})
        models.append({**row, "source_verification": {
            "mIoU_percent": 60., "per_class_IoU_percent": [50., 60., 70.]}})
    return records, {"models": models}


def test_tables_keep_all_models_seeds_and_eight_registered_contrasts():
    from statistics import mean, stdev
    from summarize_weedmap_transfer import latex_tables, statistics
    records, gate = target_summary_fixture()
    stats = statistics(list(reversed(records)), gate)
    scores = [row["metrics"]["mIoU_percent"] for row in records if row["model"] == "student_supervised"]
    assert stats["student_models"]["student_supervised"]["mIoU_percent"] == {
        "values_by_seed": scores, "mean": mean(scores), "sample_std_ddof1": stdev(scores)}
    assert len(stats["paired_mIoU_differences_pp"]) == 8
    tables = latex_tables(records, stats)
    assert len(tables) == 3
    assert "Background" in tables["weedmap_all_models.tex"]
    assert "Soil" not in tables["weedmap_all_models.tex"]
    assert tables["weedmap_all_models.tex"].count(" & ") == 21 * 5
    assert tables["weedmap_paired_contrasts.tex"].count(" minus ") == 8
    assert tables["weedmap_student_seeds.tex"].count(r"\pm") == 20


@pytest.mark.parametrize("change", ["missing_control", "missing_seed", "float_count", "support", "metric"])
def test_summary_rejects_missing_evaluations_or_inconsistent_counts(change):
    from summarize_weedmap_transfer import statistics
    records, gate = target_summary_fixture()
    if change == "missing_control":
        records.pop()
    elif change == "missing_seed":
        records.pop(1)
    elif change == "float_count":
        records[0]["metrics"]["confusion_matrix"][0][0] += .5
    elif change == "support":
        records[0]["metrics"]["confusion_matrix"][0][0] += 1
    else:
        records[0]["metrics"]["mIoU_percent"] += 1
    with pytest.raises(ValueError):
        statistics(records, gate)
