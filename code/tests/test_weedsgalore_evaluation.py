"""Exercise WeedsGalore evaluation contracts using synthetic CPU fixtures."""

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
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_weedsgalore_transfer as evaluation
from audit_weedsgalore import map_semantics


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def model_rows():
    rows = [{"model": model, "seed": seed}
            for seed in (0, 1, 2) for model in evaluation.STUDENTS]
    return rows + [{"model": model, "seed": 0} for model in evaluation.CONTROLS]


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


def gate_fixture():
    sources = {name: "fixture" for name in evaluation.SOURCES}
    return {"status": "ready", "study": "weedsgalore_rgb_source_only_v1",
            "models": model_rows(), "data_receipt_sha256": evaluation.DATA_RECEIPT_SHA,
            "protocol_sha256": evaluation.PROTOCOL_SHA, "study_sha256": evaluation.STUDY_SHA,
            "inference": copy.deepcopy(evaluation.INFERENCE), "target_tuning": False,
            "external_inference_performed": False, "source_sha256": sources,
            "implementation_checks": {"passed_tests": 20, "source_sha256": copy.deepcopy(sources)}}


@pytest.mark.parametrize("change", ["none", "scaling", "partial", "tuning", "tests", "source"])
def test_gate_checks_protocol_and_complete_implementation(change):
    gate = gate_fixture()
    if change == "none":
        evaluation.validate_gate(gate)
        return
    if change == "scaling":
        gate["inference"]["source_scaling"] = "per-image min-max"
    elif change == "partial":
        gate["models"].pop()
    elif change == "tuning":
        gate["target_tuning"] = True
    elif change == "tests":
        gate["implementation_checks"]["passed_tests"] = 19
    else:
        gate["implementation_checks"]["source_sha256"].pop(evaluation.SOURCES[0])
    with pytest.raises(ValueError):
        evaluation.validate_gate(gate)


def test_parent_model_gate_requires_same_runs_and_checkpoints():
    plan = [{**row, "run": f"run/{index}", "checkpoint_sha256": f"sha{index}"}
            for index, row in enumerate(model_rows())]
    parent = {"models": [{**row, "source_artifacts": {"last.pt": row["checkpoint_sha256"]}}
                         for row in plan]}
    evaluation.validate_parent_models(parent, {"models": plan})
    parent["models"][0]["source_artifacts"]["last.pt"] = "different"
    with pytest.raises(ValueError):
        evaluation.validate_parent_models(parent, {"models": plan})


def test_six_class_mapping_matches_official_three_class_rule():
    labels = np.resize(np.arange(6, dtype=np.uint8), (600, 600))
    mapped = map_semantics(labels)
    assert mapped.dtype == np.uint8 and mapped.shape == labels.shape
    np.testing.assert_array_equal(np.unique(mapped), [0, 1, 2])
    np.testing.assert_array_equal(mapped[0, :6], [0, 1, 2, 2, 2, 2])


@pytest.mark.parametrize("change", ["label", "dtype", "shape"])
def test_mapping_rejects_unknown_or_non_native_labels(change):
    labels = np.zeros((600, 600), np.uint8)
    if change == "label":
        labels[0, 0] = 6
    elif change == "dtype":
        labels = labels.astype(np.uint16)
    else:
        labels = labels[:599]
    with pytest.raises(ValueError):
        map_semantics(labels)


def test_uint16_rgb_scaling_resize_and_imagenet_normalization_are_exact():
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 65536, (600, 600, 3), dtype=np.uint16)
    actual = evaluation.input_tensor(rgb)
    expected = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float() / 65535.0
    expected = TF.resize(expected, [512, 512], interpolation=InterpolationMode.BILINEAR,
                         antialias=True)
    expected = TF.normalize(expected, [.485, .456, .406], [.229, .224, .225])
    assert actual.shape == (3, 512, 512) and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rgb", [np.zeros((512, 512, 3), np.uint16),
                                  np.zeros((600, 600, 3), np.uint8),
                                  np.zeros((600, 600, 5), np.uint16)])
def test_rejects_resized_wrong_depth_or_multispectral_input(rgb):
    with pytest.raises(ValueError, match="native"):
        evaluation.input_tensor(rgb)


def test_logits_are_resized_before_argmax_in_fp32():
    logits = torch.tensor([[[[10., 0.]], [[0., 1.]], [[-2., -2.]]]], dtype=torch.float16)
    prediction = evaluation.native_prediction(logits)
    expected = F.interpolate(logits.float(), (600, 600), mode="bilinear",
                             align_corners=False).argmax(1)[0]
    wrong = F.interpolate(logits.argmax(1, keepdim=True).float(), (600, 600),
                          mode="nearest")[0, 0]
    np.testing.assert_array_equal(prediction, expected.numpy())
    assert prediction.dtype == np.uint8 and np.any(prediction != wrong.numpy())


@pytest.mark.parametrize("logits", [torch.zeros(2, 3, 2, 2), torch.zeros(1, 4, 2, 2),
                                    torch.full((1, 3, 2, 2), float("nan"))])
def test_rejects_invalid_output(logits):
    with pytest.raises(ValueError, match="finite batch-one"):
        evaluation.native_prediction(logits)


@pytest.mark.parametrize("change", ["none", "missing", "extra", "directory", "duplicate"])
def test_prediction_inventory_is_exact_and_flat(tmp_path, change):
    rows = [{"id": "2023-05-25_0001"}, {"id": "2023-05-30_0002"}]
    tmp_path.mkdir(exist_ok=True)
    for row in rows:
        Image.fromarray(np.zeros((2, 2), np.uint8)).save(evaluation.prediction_path(tmp_path, row))
    if change == "none":
        evaluation.check_prediction_set(tmp_path, rows)
        return
    if change == "missing":
        (tmp_path / "2023-05-25_0001.png").unlink()
    elif change == "extra":
        Image.fromarray(np.zeros((2, 2), np.uint8)).save(tmp_path / "extra.png")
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
    target = np.zeros((600, 600), np.uint8)
    prediction = np.zeros_like(target)
    target[0, :8] = [0, 0, 0, 1, 1, 2, 2, 2]
    prediction[0, :8] = [0, 0, 1, 1, 2, 0, 2, 2]
    confusion = evaluation.label_confusion(prediction, target)
    return prediction, target, {"confusion_matrix": confusion.tolist(), "ignored_pixels": 0}


def test_independent_counts_track_every_native_pixel():
    prediction, target, stored = scoring_fixture()
    metric = MulticlassJaccardIndex(num_classes=3, average=None)
    for _ in range(2):
        current = evaluation.independent_update(metric, prediction, target, stored)
        np.testing.assert_array_equal(current, stored["confusion_matrix"])
    np.testing.assert_array_equal(metric.confmat.numpy(), 2 * np.array(stored["confusion_matrix"]))
    assert int(metric.confmat.sum()) == 2 * 600 * 600


@pytest.mark.parametrize("change", ["confusion", "ignored", "label", "dtype", "shape"])
def test_independent_rescorer_rejects_invalid_predictions_or_counts(change):
    prediction, target, stored = scoring_fixture()
    if change == "confusion":
        stored["confusion_matrix"][0][0] += 1
    elif change == "ignored":
        stored["ignored_pixels"] = 1
    elif change == "label":
        prediction[0, 0] = 3
    elif change == "dtype":
        prediction = prediction.astype(np.int64)
    else:
        prediction = prediction[:599]
    metric = MulticlassJaccardIndex(num_classes=3, average=None)
    with pytest.raises(ValueError):
        evaluation.independent_update(metric, prediction, target, stored)


def target_summary_fixture():
    records, models = [], []
    for index, row in enumerate(model_rows()):
        confusion = np.diag(list(evaluation.TEST_COUNTS.values()))
        moved = (index + 1) * 1_000
        confusion[2, 2] -= moved
        confusion[2, 0] += moved
        records.append({**row, "metrics": evaluation.metrics(confusion)})
        models.append({**row, "source_verification": {
            "mIoU_percent": 60., "per_class_IoU_percent": [50., 60., 70.]}})
    return records, {"models": models}


def test_tables_keep_all_models_seeds_and_fixed_eight_contrasts():
    from statistics import mean, stdev
    from summarize_weedsgalore_transfer import latex_tables, statistics
    records, gate = target_summary_fixture()
    stats = statistics(list(reversed(records)), gate)
    scores = [row["metrics"]["mIoU_percent"] for row in records
              if row["model"] == "student_supervised"]
    assert stats["student_models"]["student_supervised"]["mIoU_percent"] == {
        "values_by_seed": scores, "mean": mean(scores), "sample_std_ddof1": stdev(scores)}
    assert len(stats["paired_mIoU_differences_pp"]) == 8
    tables = latex_tables(records, stats)
    assert len(tables) == 3
    assert "Background" in tables["weedsgalore_all_models.tex"]
    assert tables["weedsgalore_all_models.tex"].count(" & ") == 21 * 5
    assert tables["weedsgalore_paired_contrasts.tex"].count(" minus ") == 8
    assert tables["weedsgalore_student_seeds.tex"].count(r"\pm") == 20


@pytest.mark.parametrize("change", ["missing_control", "missing_seed", "float_count", "support", "metric"])
def test_summary_rejects_missing_evaluations_or_inconsistent_counts(change):
    from summarize_weedsgalore_transfer import statistics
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


def test_incomplete_source_gate_refuses_before_target_read_or_output(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "load_preparation", lambda _: pytest.fail("target read"))
    args = SimpleNamespace(workspace=tmp_path, data=tmp_path / "data",
                           source_gate=tmp_path / "missing.json", out=tmp_path / "gate.json")
    with pytest.raises(Exception):
        evaluation.prepare(args)
    assert not args.out.exists()
