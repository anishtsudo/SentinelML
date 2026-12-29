"""How much does the usual random split flatter a detector, compared with ours?

Requires the scientific stack. Published CICIDS2017 results mostly shuffle all flows and
cut 60/20/20, so a model trains on traffic from the very minutes it is tested on. Our split
(decision D13) tests benign traffic from later in the day than any it trains on.

Two scores can differ because the training data differ or because the test flows do. So
this compares both ways:

* each split on its own test flows, which is what a paper would report;
* both on *our* test flows. The random splits are folds: every flow is a test flow in
  exactly one of them, so each of our test flows can be scored by a model that was trained
  on a random split but never saw that flow. Only the training data differ.

Attacks are divided at random in our split too, by whole connections, so this cannot show
what a random split does to the detection of attacks. Exact copies were removed before
either split, which most published work does not do.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from sentinelml.data.table import SPLITS, FlowTable
from sentinelml.models.dataset import BENIGN
from sentinelml.models.scoring import ScoringModel, binary_labels, operating_thresholds

OURS, RANDOM = "ours", "random"
N_FOLDS = 5  # one to test, one to validate, three to train: 60/20/20


def random_folds(y: np.ndarray, seed: int = 0) -> np.ndarray:
    """A fold number per row. Every class is spread evenly over the folds."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=np.int8)
    for label in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == label))
        folds[rows] = np.arange(len(rows)) % N_FOLDS
    return folds


def split_rows(tables: Mapping[str, FlowTable], split: str, k: int) -> dict[str, np.ndarray]:
    """Row numbers of train, val and test, counted through our three splits in order.

    ``k`` picks the random split, in which fold k is tested. Our own split ignores it.
    """
    if split == OURS:
        ends = np.cumsum([len(tables[s].y) for s in SPLITS])
        return dict(zip(SPLITS, np.split(np.arange(ends[-1]), ends[:-1]), strict=True))
    folds = random_folds(np.concatenate([tables[s].y for s in SPLITS]))
    test, val = folds == k, folds == (k + 1) % N_FOLDS
    return {
        "train": np.flatnonzero(~test & ~val),
        "val": np.flatnonzero(val),
        "test": np.flatnonzero(test),
    }


def take(tables: Mapping[str, FlowTable], rows: np.ndarray) -> FlowTable:
    """The flows with these (ascending) row numbers, without first joining the tables."""
    parts, start = [], 0
    for split in SPLITS:
        table = tables[split]
        here = rows[(rows >= start) & (rows < start + len(table.y))] - start
        parts.append(table.rows(here))
        start += len(table.y)
    return FlowTable(
        parts[0].feature_names,
        np.concatenate([p.X for p in parts]),
        np.concatenate([p.y for p in parts]),
    )


@dataclass(frozen=True)
class Run:
    """One trained model and its scores on the test flows of the split it was trained on."""

    model: str
    split: str
    seed: int  # of the model; for a random split also which fold is tested
    rows: np.ndarray
    is_attack: np.ndarray
    scores: np.ndarray
    thresholds: dict[str, float]


@dataclass(frozen=True)
class Verdict:
    """How one run does on a set of flows. Counts and macro-F1 are at the model's own cut-off."""

    attacks: int
    benign: int
    missed: int
    false_alarms: int
    macro_f1: float
    pr_auc: float
    recall: dict[str, float]  # by operating point
    benign_fpr: dict[str, float]  # false-alarm rate actually reached, by operating point

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def train_and_score(
    tables: Mapping[str, FlowTable],
    build: Callable[[], ScoringModel],
    model: str,
    split: str,
    seed: int,
) -> Run:
    """Fit on the split's train rows, set thresholds on its val rows, score its test rows."""
    rows = split_rows(tables, split, seed)
    detector = build()
    train = take(tables, rows["train"])
    detector.fit(train.X, binary_labels(train.y))
    del train
    val, test = take(tables, rows["val"]), take(tables, rows["test"])
    return Run(
        model=model,
        split=split,
        seed=seed,
        rows=rows["test"],
        is_attack=test.y != BENIGN,
        scores=detector.attack_scores(test.X),
        thresholds=operating_thresholds(detector, val.X, val.y),
    )


def judge(run: Run, among: np.ndarray | None = None) -> Verdict:
    """Judge a run on its test flows, or on those whose row number is in ``among``."""
    from sklearn.metrics import average_precision_score, f1_score

    use = slice(None) if among is None else np.isin(run.rows, among)
    is_attack, scores = run.is_attack[use], run.scores[use]
    flagged = {point: scores > threshold for point, threshold in run.thresholds.items()}
    default = flagged["default"]
    return Verdict(
        attacks=int(is_attack.sum()),
        benign=int((~is_attack).sum()),
        missed=int((is_attack & ~default).sum()),
        false_alarms=int((default & ~is_attack).sum()),
        macro_f1=float(f1_score(is_attack, default, average="macro")),
        pr_auc=float(average_precision_score(is_attack, scores)),
        recall={point: float(f[is_attack].mean()) for point, f in flagged.items()},
        benign_fpr={point: float(f[~is_attack].mean()) for point, f in flagged.items()},
    )


def on_same_flows(ours: Sequence[Run], random: Sequence[Run]) -> list[tuple[Verdict, Verdict]]:
    """Per random split, both models on the flows that are test flows in either split.

    Together the pairs cover each of our test flows once. The run on our split with the same
    seed is used, or the only one there is if the model trains the same way every time.
    """
    by_seed = {run.seed: run for run in ours}
    pairs = []
    for run in random:
        mine = ours[0] if len(ours) == 1 else by_seed[run.seed]
        shared = np.intersect1d(mine.rows, run.rows)
        pairs.append((judge(mine, shared), judge(run, shared)))
    return pairs


def flatters(ours: Sequence[Verdict], random: Sequence[Verdict]) -> bool:
    """The rule fixed before the first run: every random split beats every run on ours."""
    return min(v.macro_f1 for v in random) > max(v.macro_f1 for v in ours)
