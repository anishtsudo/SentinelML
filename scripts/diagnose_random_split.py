#!/usr/bin/env python3
"""Why does a random split look better? The side checks behind its write-up.

1. Logistic regression on a 0.1 % false-alarm budget: which benign validation flows set the
   threshold. They turn out to be one kind of flow that came in bursts: empty connections
   that end in a reset, in which only the replying side announced a window. (The scan-like
   flows of E6, finding 4, are some of them.)
2. XGBoost: which attacks the random-split models catch more of, on our test flows. They
   turn out to be the pings of the port scans. Pings have no port, so all of them between
   two machines are one connection, which our split keeps on one side.

    PYTHONPATH=src $PY scripts/diagnose_random_split.py data/processed/cicids2017_improved \\
        --jobs 4
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np

from sentinelml.data.table import FlowTable, load_tables
from sentinelml.experiments.e3 import family_labels
from sentinelml.experiments.random_split import (
    N_FOLDS,
    OURS,
    RANDOM,
    Run,
    split_rows,
    take,
    train_and_score,
)
from sentinelml.experiments.repeat import run_all
from sentinelml.models.dataset import BENIGN
from sentinelml.models.scoring import binary_labels, threshold_at_fpr
from sentinelml.models.zoo import SklearnLogisticRegression, XGBoost

BUDGET = 0.001
ICMP = 1


def _column(table: FlowTable, name: str) -> np.ndarray:
    return np.asarray(table.X[:, table.feature_names.index(name)])


def one_sided_reset(table: FlowTable) -> np.ndarray:
    """Empty connections with a reset and a high port; only the replying side has a window."""
    empty = (_column(table, "Total Length of Fwd Packet") == 0) & (
        _column(table, "Total Length of Bwd Packet") == 0
    )
    one_sided = (_column(table, "FWD Init Win Bytes") == 0) & (
        _column(table, "Bwd Init Win Bytes") > 0
    )
    return (
        empty
        & one_sided
        & (_column(table, "RST Flag Count") > 0)
        & (_column(table, "Dst Port") > 1023)
    )


def scan_ping(table: FlowTable) -> np.ndarray:
    return (_column(table, "Protocol") == ICMP) & (family_labels(table.y) == "PortScan")


def strict_budget(tables: dict[str, FlowTable], split: str) -> str:
    """Where logistic regression's threshold for the budget comes from on one split."""
    train, val, test = (take(tables, rows) for rows in split_rows(tables, split, 0).values())
    model = SklearnLogisticRegression().fit(train.X, binary_labels(train.y))
    lines = [f"logistic regression, {split} split, {BUDGET:.1%} budget"]
    for name, table in (("train", train), ("val", val), ("test", test)):
        quiet = table.y == BENIGN
        alike = one_sided_reset(table) & quiet
        lines.append(
            f"  {name:6}one-sided resets labelled benign: {alike.sum():>5}, "
            f"{alike.sum() / quiet.sum():.3%} of the benign flows"
        )
    quiet = val.y == BENIGN
    alike, scores = one_sided_reset(val)[quiet], model.attack_scores(val.X)[quiet]
    attacks = model.attack_scores(test.X[test.y != BENIGN])
    benign = model.attack_scores(test.X[test.y == BENIGN])
    top = scores >= threshold_at_fpr(scores, BUDGET)
    lines.append(f"  benign validation flows at or above the threshold: {top.sum()}")
    lines.append(f"    of which one-sided resets: {(top & alike).sum()}")
    for name, chosen in (
        ("all benign validation flows", scores),
        ("the same without one-sided resets", scores[~alike]),
        ("the benign test flows themselves", benign),
    ):
        threshold = threshold_at_fpr(chosen, BUDGET)
        lines.append(
            f"  threshold from {name}: {threshold:.2f}, catches "
            f"{(attacks > threshold).mean():.2%}, false alarms {(benign > threshold).mean():.3%}"
        )
    return "\n".join(lines)


def work(cic_dir: Path, task: tuple[str, str, int]) -> str | Run:
    model, split, k = task
    tables = load_tables(cic_dir)
    if model == "sklearn_logreg":
        return strict_budget(tables, split)
    return train_and_score(tables, XGBoost, model, split, k)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="parallel runs, ~1.5 GB each")
    args = parser.parse_args(argv)
    tasks = [
        *(("sklearn_logreg", split, 0) for split in (OURS, RANDOM)),
        ("xgboost", OURS, 0),
        *(("xgboost", RANDOM, k) for k in range(N_FOLDS)),
    ]
    mine_report, theirs_report, ours, *random = run_all(
        partial(work, args.cic_dir), tasks, args.jobs
    )
    print(f"{mine_report}\n\n{theirs_report}\n")

    tables = load_tables(args.cic_dir)
    pings = {split: int(scan_ping(table).sum()) for split, table in tables.items()}
    print(f"pings in the port scans, by our split: {pings}")
    mine = ours.scores > ours.thresholds["default"]
    theirs = np.zeros(len(mine), dtype=bool)
    for run in random:
        _, here, there = np.intersect1d(ours.rows, run.rows, return_indices=True)
        theirs[here] = run.scores[there] > run.thresholds["default"]
    family = family_labels(tables["test"].y).astype("<U20")
    family[scan_ping(tables["test"])] = "PortScan, pings"
    print("xgboost, mistakes on our test flows (missed, or false alarms for benign flows)")
    print(f"  {'':16}{'flows':>8}{'ours':>8}{'random':>8}{'both':>8}")
    for name in np.unique(family):
        those = family == name
        wrong_mine, wrong_theirs = (those & (f if name == BENIGN else ~f) for f in (mine, theirs))
        print(
            f"  {name:16}{those.sum():>8}{wrong_mine.sum():>8}{wrong_theirs.sum():>8}"
            f"{(wrong_mine & wrong_theirs).sum():>8}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
