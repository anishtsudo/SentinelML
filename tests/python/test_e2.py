"""Tests for E2 — coarse attack-family multiclass (stdlib-only core)."""

from __future__ import annotations

import pytest

from sentinelml.experiments.e2 import E2Report, format_report, run_models
from sentinelml.models.baseline import MostFrequentClassifier
from sentinelml.models.dataset import Dataset, to_family


def test_to_family_maps_known_labels() -> None:
    labels = ["Benign", "DoS-Hulk", "DoS-GoldenEye", "DDoS", "Infiltration-PortScan", "FTP-Patator"]
    assert to_family(labels) == ["Benign", "DoS", "DoS", "DDoS", "PortScan", "BruteForce"]


def test_to_family_web_and_patator_families() -> None:
    labels = ["WebAttack-XSS", "WebAttack-SQLi", "SSH-Patator", "Heartbleed", "Infiltration"]
    expected = ["WebAttack", "WebAttack", "BruteForce", "Heartbleed", "Infiltration"]
    assert to_family(labels) == expected


def test_to_family_raises_on_unknown_label() -> None:
    with pytest.raises(KeyError, match="no family mapping"):
        to_family(["Benign", "SomeNewAttack"])


class _PerfectClassifier:
    """Memorises train rows → labels; exact lookup at predict time."""

    def fit(self, X, y):
        self._lookup = {tuple(row): label for row, label in zip(X, y, strict=True)}
        return self

    def predict(self, X):
        return [self._lookup[tuple(row)] for row in X]


def _toy_dataset() -> Dataset:
    # Canonical labels spanning four families; distinct feature rows.
    canon = ["Benign", "DoS-Hulk", "PortScan", "FTP-Patator", "Benign", "DoS-GoldenEye"]
    X = [[float(i), float(i * i)] for i in range(len(canon))]
    return Dataset(feature_names=["a", "b"], X=X, y=canon)


def test_run_models_perfect_classifier_scores_one() -> None:
    data = _toy_dataset()
    families = ("Benign", "BruteForce", "DoS", "PortScan")
    report = run_models(
        data, data, [("perfect", _PerfectClassifier())], families=families
    )
    result = report.results[0]
    assert result.report.accuracy == 1.0
    assert result.report.macro_f1 == 1.0
    assert result.family_recall()["DoS"] == 1.0


def test_most_frequent_floor_only_recovers_benign() -> None:
    data = _toy_dataset()  # Benign is the majority family (2 of 6)
    families = ("Benign", "BruteForce", "DoS", "PortScan")
    report = run_models(
        data, data, [("most_frequent", MostFrequentClassifier())], families=families
    )
    recall = report.results[0].family_recall()
    assert recall["Benign"] == 1.0
    assert recall["DoS"] == 0.0
    assert recall["PortScan"] == 0.0


def test_report_to_dict_and_format() -> None:
    data = _toy_dataset()
    families = ("Benign", "BruteForce", "DoS", "PortScan")
    report = run_models(data, data, [("perfect", _PerfectClassifier())], families=families)

    d = report.to_dict()
    assert d["experiment"] == "E2"
    assert d["families"] == list(families)
    assert "weighted_f1" in d["models"]["perfect"]
    assert d["support"]["Benign"] == 2

    text = format_report(report)
    assert "coarse-family multiclass" in text
    assert "per-family recall" in text
    for fam in families:
        assert fam in text


def test_support_consistent_across_models() -> None:
    data = _toy_dataset()
    report: E2Report = run_models(
        data,
        data,
        [("a", _PerfectClassifier()), ("b", MostFrequentClassifier())],
        families=("Benign", "BruteForce", "DoS", "PortScan"),
    )
    assert report.support()["Benign"] == 2
