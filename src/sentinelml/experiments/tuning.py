"""Choose XGBoost settings for attacks the detector was never trained on.

Requires the scientific stack. Leaving a family out of training is not enough here. The
validation and test flows of an attack are random parts of the same run (decision D13), so
settings that suit a family's validation flows suit its test flows too, and the result
would flatter them. The family has to be kept out of the *choice* as well.

So every model is trained without **two** families and scored on both. All pairs together
give the final settings. To judge what tuning is worth on a new attack F, settings are also
chosen from the pairs that contain F, by how well they catch the other member. Those models
never saw F, and its own score is not looked at. E3 then tests those settings on F.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sentinelml.data.table import FlowTable
from sentinelml.experiments.e3 import family_labels
from sentinelml.models.dataset import BENIGN
from sentinelml.models.scoring import BUDGETS, budget_thresholds, recall_at
from sentinelml.models.zoo import _as_matrix

# Families with enough flows to score. The two others (92 flows in all) are always trained on.
FAMILIES = ("Bot", "BruteForce", "DDoS", "DoS", "PortScan", "WebAttack")

GRID: dict[str, tuple[float, ...]] = {
    "max_depth": (3, 4, 6, 8),
    "learning_rate": (0.05, 0.1, 0.3),
    "min_child_weight": (1, 10, 100),
    "subsample": (0.5, 1.0),
    "colsample_bynode": (0.3, 0.6, 1.0),
    "reg_lambda": (1, 10, 100),
}
CURRENT: dict[str, float] = {
    "max_depth": 6,
    "learning_rate": 0.3,
    "min_child_weight": 1,
    "subsample": 1.0,
    "colsample_bynode": 1.0,
    "reg_lambda": 1,
}
# Read off one training run, so they cost nothing. No more than today's 200 trees, because
# the C++ engine's work grows with them.
TREES = (50, 100, 200)

KNOWN_BUDGET = int(np.argmin(np.abs(BUDGETS - 0.001)))
KNOWN_MARGIN = 0.005  # known attacks a setting may lose against the current one
SCORE_MARGIN = 0.01  # a gain in recall too small to pay for a slower model


def draw_settings(n: int, seed: int = 0) -> list[dict[str, float]]:
    """``n`` random settings in which each value of a parameter occurs equally often."""
    rng = np.random.default_rng(seed)
    columns = []
    for name, values in GRID.items():
        if n % len(values):
            raise ValueError(f"n must be a multiple of {len(values)} to balance {name}")
        columns.append(rng.permutation(np.repeat(values, n // len(values))).tolist())
    return [dict(zip(GRID, row, strict=True)) for row in zip(*columns, strict=True)]


def score_pair(
    train: FlowTable,
    val: FlowTable,
    settings: Sequence[dict[str, float]],
    held_out: tuple[str, str],
    seed: int,
    *,
    fraction: float = 0.5,
) -> list[dict]:
    """Fit every setting on the same random part of ``train`` without two families.

    One row per setting and number of trees: recall at every budget for the two families,
    and recall at the 0.1 % budget for each family that was trained on.
    """
    import xgboost as xgb

    family = family_labels(train.y)
    drawn = np.random.default_rng(seed).random(len(family)) < fraction
    rows = drawn & ~np.isin(family, held_out)
    # Binned once and shared. Benign is class 1, as in zoo.XGBoost, hence the minus below.
    matrix = xgb.QuantileDMatrix(_as_matrix(train.X[rows]), train.y[rows] == BENIGN)
    X, val_family = _as_matrix(val.X), family_labels(val.y)
    out = []
    for index, setting in enumerate(settings):
        fixed = {"objective": "binary:logistic", "tree_method": "hist", "seed": seed}
        booster = xgb.train({**fixed, **setting}, matrix, max(TREES))
        for trees in TREES:
            scores = -booster.inplace_predict(X, iteration_range=(0, trees), predict_type="margin")
            thresholds = budget_thresholds(scores[val_family == BENIGN])
            recall = {f: recall_at(thresholds, scores[val_family == f]) for f in FAMILIES}
            out.append(
                {
                    "setting": index,
                    "trees": trees,
                    "held_out": list(held_out),
                    "seed": seed,
                    "unseen": {f: recall[f].round(5).tolist() for f in held_out},
                    "known": {
                        f: float(r[KNOWN_BUDGET]) for f, r in recall.items() if f not in held_out
                    },
                }
            )
    return out


def summarise(
    rows: Sequence[dict], settings: Sequence[dict[str, float]], *, without: str | None = None
) -> list[dict]:
    """Average every candidate over the training sets, best first.

    ``score`` is the share of never-seen attacks caught, averaged over ``BUDGETS`` and over
    families. With ``without``, only models that never trained on that family count, and
    its own score is ignored.
    """
    if without is not None:
        rows = [r for r in rows if without in r["held_out"]]
    groups: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for r in rows:
        unseen = [np.mean(curve) for f, curve in r["unseen"].items() if f != without]
        cell = (float(np.mean(unseen)), float(np.mean(list(r["known"].values()))))
        groups.setdefault((r["setting"], r["trees"]), []).append(cell)
    summary = []
    for (index, trees), cells in groups.items():
        score, known = np.mean(cells, axis=0)
        summary.append(
            {
                "settings": {"n_estimators": trees, **settings[index]},
                "score": float(score),
                "known": float(known),
                # Steps per flow in the C++ engine, which always walks to the full depth.
                "cost": int(trees * settings[index]["max_depth"]),
            }
        )
    return sorted(summary, key=lambda c: -c["score"])


def choose(summary: Sequence[dict]) -> dict:
    """The cheapest candidate whose score is as good as the best, known attacks permitting."""
    current = next(c for c in summary if c["settings"] == {"n_estimators": 200, **CURRENT})
    eligible = [c for c in summary if c["known"] >= current["known"] - KNOWN_MARGIN]
    best = max(c["score"] for c in eligible)
    close = [c for c in eligible if c["score"] >= best - SCORE_MARGIN]
    return min(close, key=lambda c: (c["cost"], -c["score"]))
