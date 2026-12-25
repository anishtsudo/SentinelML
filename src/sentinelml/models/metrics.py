"""Classification metrics (standard library only).

The shared evaluation harness for every Phase 3 model: a confusion matrix and a
per-class precision / recall / F1 report with macro and weighted averages, plus
overall accuracy. Defined once, dependency-free, so the evaluation protocol is
fixed and identical across the stdlib baselines and the later scikit-learn /
XGBoost models.

Conventions (matching scikit-learn's ``classification_report`` so numbers are
comparable): precision, recall and F1 are ``0.0`` when their denominator is zero
(e.g. a class never predicted), ``support`` is the number of true instances of a
class, ``macro avg`` is the unweighted mean over classes, and ``weighted avg`` is
the support-weighted mean. For single-label classification micro-average
precision = recall = F1 = accuracy, so only accuracy is reported.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassMetrics:
    """Per-class precision / recall / F1 / support."""

    label: Hashable
    precision: float
    recall: float
    f1: float
    support: int


def _labels_of(
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable],
    labels: Sequence[Hashable] | None,
) -> list[Hashable]:
    if labels is not None:
        return list(labels)
    seen = set(y_true) | set(y_pred)
    # Sort when the labels are mutually orderable (e.g. strings); else by repr.
    try:
        return sorted(seen)  # type: ignore[type-var]
    except TypeError:
        return sorted(seen, key=repr)


def confusion_matrix(
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable],
    labels: Sequence[Hashable] | None = None,
) -> tuple[list[Hashable], list[list[int]]]:
    """Return ``(labels, matrix)`` where ``matrix[i][j]`` counts true ``i``, pred ``j``.

    ``labels`` fixes the row/column order; by default it is the sorted union of
    the labels that appear. Raises on length mismatch.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} true vs {len(y_pred)} pred")
    order = _labels_of(y_true, y_pred, labels)
    index = {label: i for i, label in enumerate(order)}
    matrix = [[0] * len(order) for _ in order]
    for t, p in zip(y_true, y_pred, strict=True):
        if t not in index or p not in index:
            continue  # label outside the requested set is ignored
        matrix[index[t]][index[p]] += 1
    return order, matrix


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


@dataclass(frozen=True)
class ClassificationReport:
    """Full report: per-class metrics, accuracy and averages."""

    per_class: list[ClassMetrics]
    accuracy: float
    n: int

    @property
    def macro_f1(self) -> float:
        return _safe_div(sum(c.f1 for c in self.per_class), len(self.per_class))

    def average(self, kind: str) -> ClassMetrics:
        """``kind`` is ``"macro"`` (unweighted) or ``"weighted"`` (by support)."""
        if kind == "macro":
            k = len(self.per_class)
            return ClassMetrics(
                "macro avg",
                _safe_div(sum(c.precision for c in self.per_class), k),
                _safe_div(sum(c.recall for c in self.per_class), k),
                _safe_div(sum(c.f1 for c in self.per_class), k),
                self.n,
            )
        if kind == "weighted":
            total = sum(c.support for c in self.per_class)
            return ClassMetrics(
                "weighted avg",
                _safe_div(sum(c.precision * c.support for c in self.per_class), total),
                _safe_div(sum(c.recall * c.support for c in self.per_class), total),
                _safe_div(sum(c.f1 * c.support for c in self.per_class), total),
                total,
            )
        raise ValueError(f"unknown average {kind!r} (use 'macro' or 'weighted')")

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable form (labels rendered as strings)."""
        macro, weighted = self.average("macro"), self.average("weighted")
        return {
            "accuracy": self.accuracy,
            "n": self.n,
            "per_class": {
                str(c.label): {
                    "precision": c.precision,
                    "recall": c.recall,
                    "f1": c.f1,
                    "support": c.support,
                }
                for c in self.per_class
            },
            "macro_avg": {"precision": macro.precision, "recall": macro.recall, "f1": macro.f1},
            "weighted_avg": {
                "precision": weighted.precision,
                "recall": weighted.recall,
                "f1": weighted.f1,
            },
        }


def classification_report(
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable],
    labels: Sequence[Hashable] | None = None,
) -> ClassificationReport:
    """Compute per-class precision/recall/F1/support, accuracy and averages."""
    order, matrix = confusion_matrix(y_true, y_pred, labels)
    col_sums = [sum(matrix[r][c] for r in range(len(order))) for c in range(len(order))]
    per_class: list[ClassMetrics] = []
    correct = 0
    total = 0
    for i, label in enumerate(order):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = col_sums[i]
        precision = _safe_div(tp, predicted)
        recall = _safe_div(tp, support)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class.append(ClassMetrics(label, precision, recall, f1, support))
        correct += tp
        total += support
    accuracy = _safe_div(correct, total)
    return ClassificationReport(per_class=per_class, accuracy=accuracy, n=total)
