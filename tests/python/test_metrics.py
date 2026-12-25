"""Tests for the classification metrics harness (sentinelml.models.metrics)."""

from __future__ import annotations

import pytest

from sentinelml.models.metrics import (
    classification_report,
    confusion_matrix,
)


def test_confusion_matrix_basic() -> None:
    y_true = ["a", "a", "b", "b", "c"]
    y_pred = ["a", "b", "b", "b", "c"]
    labels, matrix = confusion_matrix(y_true, y_pred)
    assert labels == ["a", "b", "c"]
    assert matrix == [
        [1, 1, 0],  # true a: 1 -> a, 1 -> b
        [0, 2, 0],  # true b: 2 -> b
        [0, 0, 1],  # true c: 1 -> c
    ]


def test_confusion_matrix_respects_label_order() -> None:
    labels, matrix = confusion_matrix(["a", "b"], ["a", "b"], labels=["b", "a"])
    assert labels == ["b", "a"]
    assert matrix == [[1, 0], [0, 1]]


def test_confusion_matrix_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        confusion_matrix(["a"], ["a", "b"])


def test_classification_report_values() -> None:
    y_true = ["a", "a", "b", "b", "c"]
    y_pred = ["a", "b", "b", "b", "c"]
    report = classification_report(y_true, y_pred)
    by_label = {c.label: c for c in report.per_class}

    assert by_label["a"].precision == pytest.approx(1.0)
    assert by_label["a"].recall == pytest.approx(0.5)
    assert by_label["a"].f1 == pytest.approx(2 / 3)
    assert by_label["a"].support == 2

    assert by_label["b"].precision == pytest.approx(2 / 3)
    assert by_label["b"].recall == pytest.approx(1.0)
    assert by_label["b"].f1 == pytest.approx(0.8)

    assert by_label["c"].precision == pytest.approx(1.0)
    assert by_label["c"].recall == pytest.approx(1.0)

    assert report.accuracy == pytest.approx(0.8)
    assert report.n == 5


def test_report_averages() -> None:
    y_true = ["a", "a", "b", "b", "c"]
    y_pred = ["a", "b", "b", "b", "c"]
    report = classification_report(y_true, y_pred)
    macro = report.average("macro")
    assert macro.precision == pytest.approx((1.0 + 2 / 3 + 1.0) / 3)
    assert macro.f1 == pytest.approx((2 / 3 + 0.8 + 1.0) / 3)
    assert report.macro_f1 == pytest.approx(macro.f1)

    weighted = report.average("weighted")
    # supports: a=2, b=2, c=1, total=5
    assert weighted.recall == pytest.approx((0.5 * 2 + 1.0 * 2 + 1.0 * 1) / 5)


def test_zero_division_is_zero_not_error() -> None:
    # Class 'a' is never predicted correctly; precision/recall/f1 -> 0.0.
    report = classification_report(["a", "a"], ["b", "b"])
    by_label = {c.label: c for c in report.per_class}
    assert by_label["a"].precision == 0.0
    assert by_label["a"].recall == 0.0
    assert by_label["a"].f1 == 0.0
    assert report.accuracy == 0.0


def test_imbalanced_majority_has_high_accuracy_low_macro_f1() -> None:
    # 9 benign + 1 attack, predict all benign: accuracy 0.9 but macro-F1 low.
    y_true = ["benign"] * 9 + ["attack"]
    y_pred = ["benign"] * 10
    report = classification_report(y_true, y_pred)
    assert report.accuracy == pytest.approx(0.9)
    assert report.macro_f1 < 0.5  # attack recall is 0


def test_report_to_dict_shape() -> None:
    report = classification_report(["a", "b"], ["a", "b"])
    d = report.to_dict()
    assert set(d) == {"accuracy", "n", "per_class", "macro_avg", "weighted_avg"}
    assert set(d["per_class"]) == {"a", "b"}  # type: ignore[arg-type]
    assert d["accuracy"] == pytest.approx(1.0)


def test_unknown_average_raises() -> None:
    report = classification_report(["a"], ["a"])
    with pytest.raises(ValueError, match="unknown average"):
        report.average("micro")
