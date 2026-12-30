"""Metrics independent of torch, with a stable class ordering."""
from __future__ import annotations

from math import ceil
from statistics import median
from .data import LABELS


def classification_metrics(actual: list[str], predicted: list[str]) -> dict:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Actual and predicted labels must be non-empty and equally sized")
    confusion = {a: {p: 0 for p in LABELS} for a in LABELS}
    for a, p in zip(actual, predicted, strict=True):
        if a not in LABELS or p not in LABELS:
            raise ValueError("Unknown label")
        confusion[a][p] += 1
    by_label = {}
    for label in LABELS:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_n = sum(row[label] for row in confusion.values())
        precision = tp / predicted_n if predicted_n else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        by_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return {
        "accuracy": sum(confusion[label][label] for label in LABELS) / len(actual),
        "macro_f1": sum(row["f1"] for row in by_label.values()) / len(LABELS),
        "per_label": by_label, "confusion": confusion, "sample_count": len(actual),
    }


def latency_metrics(seconds: list[float]) -> dict:
    if not seconds or any(s <= 0 for s in seconds):
        raise ValueError("Latencies must contain positive observations")
    ordered = sorted(seconds)
    return {
        "p50_ms": median(ordered) * 1000,
        "p95_ms": ordered[ceil(0.95 * len(ordered)) - 1] * 1000,
        "tickets_per_second": len(ordered) / sum(ordered),
        "observations": len(ordered),
    }
