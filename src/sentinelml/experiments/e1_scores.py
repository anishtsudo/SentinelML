"""E1 on attack scores: which model detects known attacks best, and at what cost?

Requires the scientific stack. :mod:`sentinelml.experiments.e1` compares hard
predictions and runs on the standard library alone. This adds the rest of what
research/methodology.md asks of E1: PR-AUC, detection at fixed false-alarm rates
(thresholds set on benign validation flows), and training and scoring time.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

import numpy as np

from sentinelml.data.table import FlowTable
from sentinelml.models.dataset import BENIGN
from sentinelml.models.scoring import (
    OPERATING_POINTS,
    ScoringModel,
    binary_labels,
    operating_thresholds,
)

SCORE_PASSES = 5


@dataclass(frozen=True)
class ScoredModel:
    """One trained model on the test split."""

    model: str
    seed: int
    pr_auc: float
    macro_f1: float  # at the model's own cut-off, as in e1.py
    recall: dict[str, float]  # share of attacks caught, by operating point
    benign_fpr: dict[str, float]  # share of benign flows flagged, by operating point
    fit_seconds: float
    score_seconds: float  # the whole test split, in Python; median of SCORE_PASSES

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def score_models(
    splits: Mapping[str, FlowTable],
    models: Mapping[str, Callable[[], ScoringModel]],
    *,
    seed: int = 0,
    log: Callable[[str], None] = lambda _: None,
) -> list[ScoredModel]:
    """Fit every model on the train split and score it on the test split.

    ``seed`` is only recorded; ``models`` must already have been built with it.
    """
    from sklearn.metrics import average_precision_score, f1_score

    train, val, test = splits["train"], splits["val"], splits["test"]
    is_attack = test.y != BENIGN
    results = []
    for name, build in models.items():
        model = build()
        start = time.perf_counter()
        model.fit(train.X, binary_labels(train.y))
        fit_seconds = time.perf_counter() - start
        passes = []
        for _ in range(SCORE_PASSES):
            start = time.perf_counter()
            scores = model.attack_scores(test.X)
            passes.append(time.perf_counter() - start)

        thresholds = operating_thresholds(model, val.X, val.y)
        flagged = {point: scores > threshold for point, threshold in thresholds.items()}
        results.append(
            ScoredModel(
                model=name,
                seed=seed,
                pr_auc=float(average_precision_score(is_attack, scores)),
                macro_f1=float(f1_score(is_attack, flagged["default"], average="macro")),
                recall={point: float(f[is_attack].mean()) for point, f in flagged.items()},
                benign_fpr={point: float(f[~is_attack].mean()) for point, f in flagged.items()},
                fit_seconds=fit_seconds,
                score_seconds=float(np.median(passes)),
            )
        )
        log(f"{name}, seed {seed}: fitted in {fit_seconds:.1f} s")
    return results


def format_scores(results: list[ScoredModel]) -> str:
    """Two lines per model: the median over its seeds, then the range."""
    points = list(OPERATING_POINTS)
    lines = [
        f"{'model':<18}{'runs':>5}{'PR-AUC':>10}{'macro-F1':>10}"
        + "".join(f"{f'caught, {p}':>20}" for p in points)
        + f"{'false alarms, default':>24}{'fit s':>8}{'score s':>9}",
    ]
    lines.append("-" * len(lines[0]))
    for name in dict.fromkeys(r.model for r in results):
        runs = [r for r in results if r.model == name]
        columns = [
            ([r.pr_auc for r in runs], 10, 5),
            ([r.macro_f1 for r in runs], 10, 4),
            *(([r.recall[p] for r in runs], 20, 4) for p in points),
            ([r.benign_fpr["default"] for r in runs], 24, 6),
            ([r.fit_seconds for r in runs], 8, 1),
            ([r.score_seconds for r in runs], 9, 2),
        ]
        lines.append(
            f"{name:<18}{len(runs):>5}"
            + "".join(f"{np.median(v):>{width}.{digits}f}" for v, width, digits in columns)
        )
        if len(runs) > 1:
            for label, pick in (("  lowest", min), ("  highest", max)):
                lines.append(
                    f"{label:<18}{'':>5}"
                    + "".join(f"{pick(v):>{width}.{digits}f}" for v, width, digits in columns)
                )
    return "\n".join(lines)
