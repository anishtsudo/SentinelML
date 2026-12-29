"""Metrics on continuous attack scores (requires numpy).

Complements :mod:`sentinelml.models.metrics`, which works on hard predictions.
Everywhere here a higher score means "more likely an attack", and a flow is flagged
when its score is strictly above the threshold.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from sentinelml.models.dataset import ATTACK, BENIGN, BENIGN_BINARY

# Name -> allowed false-positive rate (None: the model's own cut-off).
OPERATING_POINTS: dict[str, float | None] = {"default": None, "0.1% FPR": 0.001, "1% FPR": 0.01}

# False-alarm budgets for measures that should not hang on a single threshold: from about
# what the 50 % cut-off costs up to what the exported model allows, evenly spaced in log.
BUDGETS = np.geomspace(1e-4, 1e-2, 21)


class ScoringModel(Protocol):
    """What the score-based experiments (E1, E3, E5) need from a detector."""

    default_threshold: float  # score above which the model's own predictions say attack
    uses_attack_labels: bool  # False for anomaly detectors, which fit on benign only

    def fit(self, X: np.ndarray, y: np.ndarray) -> object: ...

    def attack_scores(self, X: np.ndarray) -> np.ndarray: ...


def binary_labels(y: np.ndarray) -> np.ndarray:
    """Collapse canonical labels to ``benign`` / ``attack``."""
    return np.where(y == BENIGN, BENIGN_BINARY, ATTACK)


def threshold_at_fpr(benign_scores: np.ndarray, fpr: float) -> float:
    """Lowest threshold t such that at most ``fpr`` of benign scores are > t."""
    ordered = np.sort(benign_scores)[::-1]
    return float(ordered[min(int(fpr * len(ordered)), len(ordered) - 1)])


def budget_thresholds(benign_scores: np.ndarray) -> np.ndarray:
    """:func:`threshold_at_fpr` for every rate in ``BUDGETS``."""
    ordered = np.sort(benign_scores)[::-1]
    return ordered[np.minimum((BUDGETS * len(ordered)).astype(int), len(ordered) - 1)]


def recall_at(thresholds: np.ndarray, attack_scores: np.ndarray) -> np.ndarray:
    """Share of attacks above each threshold."""
    return (attack_scores[:, None] > thresholds).mean(axis=0)


def operating_thresholds(model: ScoringModel, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """The threshold for each operating point, set on the benign rows of ``X`` only.

    Pass the validation split: attacks in it are ignored, and test rows must not set
    thresholds.
    """
    quiet = model.attack_scores(X[y == BENIGN])
    return {
        name: model.default_threshold if fpr is None else threshold_at_fpr(quiet, fpr)
        for name, fpr in OPERATING_POINTS.items()
    }


def serving_threshold(benign_scores: np.ndarray, fpr: float) -> float:
    """:func:`threshold_at_fpr`, moved halfway to the next higher benign score.

    It flags the same benign flows, but none of them sits exactly on it. Many flows
    share one score, so without the gap a last-bit difference between two
    implementations of the same model could flip all of them at once. Rounded to
    float32, which is what model files store.
    """
    threshold = threshold_at_fpr(benign_scores, fpr)
    higher = benign_scores[benign_scores > threshold]
    if higher.size:
        threshold = (threshold + float(higher.min())) / 2
    return float(np.float32(threshold))


def roc_auc(attack_scores: np.ndarray, benign_scores: np.ndarray) -> float:
    """Chance that a random attack outscores a random benign flow (ties count half)."""
    ordered = np.sort(benign_scores)
    below = np.searchsorted(ordered, attack_scores, "left")
    up_to = np.searchsorted(ordered, attack_scores, "right")
    return float((below + up_to).mean() / (2 * len(ordered)))


def roc_auc_interval(
    scores: np.ndarray, is_attack: np.ndarray, *, n_boot: int = 200, seed: int = 0
) -> tuple[float, tuple[float, float]]:
    """ROC-AUC with a 95 % Poisson-bootstrap interval over rows.

    The interval covers sampling of flows only. It says nothing about how results
    would vary across other networks or attack campaigns.
    """
    _, group = np.unique(scores, return_inverse=True)
    n_groups = int(group.max()) + 1

    def auc(weights: np.ndarray) -> float:
        pos = np.bincount(group, weights=weights * is_attack, minlength=n_groups)
        neg = np.bincount(group, weights=weights * ~is_attack, minlength=n_groups)
        below = np.cumsum(neg) - neg
        return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))

    rng = np.random.default_rng(seed)
    draws = [auc(rng.poisson(1.0, len(scores)).astype(float)) for _ in range(n_boot)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return auc(np.ones(len(scores))), (float(low), float(high))
