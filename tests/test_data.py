from collections import Counter
import json
import pytest
from modelforge.data import (
    LABELS, balanced_subset, dataset_digest, read_dataset, split_data,
    validate_splits, write_dataset,
)
from modelforge.metrics import classification_metrics, latency_metrics
from modelforge.config import TrainConfig


def test_dataset_counts_and_balance():
    split = split_data()
    assert {k: len(v) for k, v in split.items()} == {"train": 400, "validation": 60, "test": 100}
    assert Counter(r["label"] for r in split["test"]) == dict.fromkeys(LABELS, 20)


def test_dataset_has_disjoint_scenarios():
    split = split_data()
    groups = [{r["group"] for r in split[key]} for key in ("train", "validation", "test")]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]


def test_deterministic_generation():
    assert dataset_digest(split_data(42)) == dataset_digest(split_data(42))
    assert dataset_digest(split_data(42)) != dataset_digest(split_data(43))


def test_duplicate_detected():
    split = split_data()
    split["test"].append(split["test"][0])
    with pytest.raises(ValueError):
        validate_splits(split)


def test_group_leakage_detected():
    split = split_data()
    split["test"][0]["group"] = split["train"][0]["group"]
    with pytest.raises(ValueError, match="leakage"):
        validate_splits(split)


def test_balanced_subset():
    subset = balanced_subset(split_data()["test"], 10)
    assert Counter(r["label"] for r in subset) == dict.fromkeys(LABELS, 2)
    with pytest.raises(ValueError):
        balanced_subset(subset, 0)


def test_dataset_roundtrip_and_manifest(tmp_path):
    info = write_dataset(tmp_path)
    assert dataset_digest(read_dataset(tmp_path)) == info["sha256"]
    file = tmp_path / "test.jsonl"
    text = file.read_text().replace("Follow-up requested", "Please follow up", 1)
    file.write_text(text)
    with pytest.raises(ValueError, match="digest"):
        read_dataset(tmp_path)


def test_metrics_perfect_classification():
    metrics = classification_metrics(list(LABELS), list(LABELS))
    assert metrics["accuracy"] == metrics["macro_f1"] == 1


def test_metrics_all_one_class():
    metrics = classification_metrics(list(LABELS), ["ACCESS"] * 5)
    assert metrics["accuracy"] == pytest.approx(0.2)
    assert metrics["macro_f1"] == pytest.approx((2 / 6) / 5)
    assert metrics["confusion"]["HARDWARE"]["ACCESS"] == 1


def test_latency_statistics():
    report = latency_metrics([0.1, 0.2, 0.3, 0.4, 0.5])
    assert report["p50_ms"] == pytest.approx(300)
    assert report["p95_ms"] == pytest.approx(500)
    assert report["tickets_per_second"] == pytest.approx(5 / 1.5)


def test_invalid_config():
    with pytest.raises(ValueError):
        TrainConfig(batch_size=0).validate()
    with pytest.raises(ValueError):
        TrainConfig(mode="magic").validate()


def test_invalid_metrics():
    with pytest.raises(ValueError):
        classification_metrics([], [])
    with pytest.raises(ValueError):
        latency_metrics([0])
