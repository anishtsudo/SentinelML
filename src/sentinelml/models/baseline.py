"""Baseline classifiers and the shared model interface (standard library only).

Every Phase 3 model — these stdlib baselines and the later scikit-learn / XGBoost
models — implements the same minimal, scikit-learn-shaped interface:

    model.fit(X, y)        # X: sequence of feature rows, y: sequence of labels
    preds = model.predict(X)

so they are interchangeable under the :mod:`.metrics` harness. The baselines
here are the reference floor every real model must beat: on CICIDS2017, where
Benign is ~75 % of flows, a most-frequent-class classifier already scores ~0.75
accuracy, so accuracy alone is meaningless — the macro-F1 and per-class recall
from :mod:`.metrics` are what matter.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from typing import Protocol, runtime_checkable

FeatureRow = Sequence[float]


@runtime_checkable
class Classifier(Protocol):
    """Minimal fit/predict interface shared by all models."""

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> Classifier: ...

    def predict(self, X: Sequence[FeatureRow]) -> list[Hashable]: ...


class NotFittedError(RuntimeError):
    """Raised when predict is called before fit."""


class MostFrequentClassifier:
    """Predicts the most frequent training label for every input (majority vote).

    Ties are broken by the first label seen in the training order, so the result
    is deterministic. This is the primary accuracy floor on imbalanced data.
    """

    def __init__(self) -> None:
        self._label: Hashable | None = None

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> MostFrequentClassifier:
        if len(y) == 0:
            raise ValueError("cannot fit on empty labels")
        counts: Counter[Hashable] = Counter()
        first_seen: dict[Hashable, int] = {}
        for i, label in enumerate(y):
            counts[label] += 1
            first_seen.setdefault(label, i)
        # max count, then earliest appearance -> deterministic tie-break.
        self._label = min(counts, key=lambda lb: (-counts[lb], first_seen[lb]))
        return self

    def predict(self, X: Sequence[FeatureRow]) -> list[Hashable]:
        if self._label is None:
            raise NotFittedError("MostFrequentClassifier.predict called before fit")
        return [self._label] * len(X)


class ConstantClassifier:
    """Always predicts a fixed label (e.g. ``"attack"`` for a recall-1 reference)."""

    def __init__(self, label: Hashable) -> None:
        self.label = label

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> ConstantClassifier:
        return self

    def predict(self, X: Sequence[FeatureRow]) -> list[Hashable]:
        return [self.label] * len(X)
