#!/usr/bin/env python3
"""Why E5 fails: the measurements behind "Why it fails" in research/dataset_analysis.md.

    PYTHONPATH=src $PY scripts/diagnose_e5.py data/processed/cicids2017_improved \\
        data/raw/cic_unsw_nb15
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from sentinelml.data.table import FlowTable, load_tables
from sentinelml.data.unsw import drop_duplicates, load_unsw, stratified_split
from sentinelml.models.dataset import ATTACK, BENIGN, BENIGN_BINARY
from sentinelml.models.scoring import ScoringModel, binary_labels, roc_auc, threshold_at_fpr
from sentinelml.models.zoo import XGBoost, detection_panel

Splits = Mapping[str, FlowTable]


def fit(table: FlowTable) -> ScoringModel:
    model = detection_panel()["xgboost"]()
    model.fit(table.X, binary_labels(table.y))
    return model


def auc(scores: np.ndarray, attack: np.ndarray) -> float:
    return roc_auc(scores[attack], scores[~attack])


def feature_directions(cic: FlowTable, unsw: FlowTable) -> None:
    """How often a feature that separates attacks on both networks flips direction."""

    def alone(t: FlowTable) -> np.ndarray:
        X, attack = np.nan_to_num(t.X, posinf=np.finfo(np.float32).max), t.y != BENIGN
        return np.array([auc(X[:, j], attack) for j in range(X.shape[1])])

    a, b = alone(cic), alone(unsw)
    both = (np.abs(a - 0.5) > 0.05) & (np.abs(b - 0.5) > 0.05)
    flipped = both & ((a > 0.5) != (b > 0.5))
    print(f"\n{both.sum()} features carry signal alone on both networks; {flipped.sum()} flip")
    for j in np.argsort(-np.abs(a - b))[:8]:
        print(f"  {cic.feature_names[j]:26} AUC alone: CIC {a[j]:.2f}  UNSW {b[j]:.2f}")


def shortcuts(model: ScoringModel, cic: FlowTable, unsw: FlowTable) -> None:
    """The features the CIC model leans on, and whether UNSW even has them."""
    gain = model.booster().get_score(importance_type="total_gain")
    total = sum(gain.values())
    print("\nshare of total gain, and flows where the feature is non-zero")
    for key, value in sorted(gain.items(), key=lambda kv: -kv[1])[:4]:
        j = int(key[1:])
        shares = [
            (t.X[(t.y != BENIGN) == attack, j] != 0).mean()
            for t in (cic, unsw)
            for attack in (False, True)
        ]
        print(
            f"  {cic.feature_names[j]:24}{value / total:6.1%}   CIC benign {shares[0]:.3f} "
            f"attack {shares[1]:.3f}   UNSW benign {shares[2]:.4f} attack {shares[3]:.4f}"
        )


def per_class(scores: np.ndarray, unsw: FlowTable) -> None:
    print("\nCIC model on each UNSW class (ROC-AUC against UNSW benign)")
    for label in np.unique(unsw.y[unsw.y != BENIGN]):
        print(f"  {label:16}{roc_auc(scores[unsw.y == label], scores[unsw.y == BENIGN]):.3f}")


def fragments(scores: np.ndarray, threshold: float, unsw: FlowTable) -> None:
    """TCP flows with ACKs but no SYN: pieces of connections the old extractor split."""
    column = unsw.feature_names.index
    tcp = unsw.X[:, column("ACK Flag Count")] > 0
    piece = tcp & (unsw.X[:, column("SYN Flag Count")] == 0)
    attack = unsw.y != BENIGN
    print(
        f"\nUNSW TCP-like flows without a SYN: benign {piece[tcp & ~attack].mean():.3f}, "
        f"attack {piece[tcp & attack].mean():.3f}"
        f"\n  CIC model on UNSW without them: AUC {auc(scores[~piece], attack[~piece]):.4f}, "
        f"benign flagged {(scores[~piece & ~attack] > threshold).mean():.3f}"
    )


def domain_classifier(cic: Splits, unsw: Splits, rng: np.random.Generator) -> None:
    """Can benign flows from the two networks be told apart?"""

    def mix(split: str, n: int) -> tuple[np.ndarray, np.ndarray]:
        X = [
            t[split].X[rng.choice(np.flatnonzero(t[split].y == BENIGN), n, replace=False)]
            for t in (cic, unsw)
        ]
        return np.concatenate(X), np.repeat([BENIGN_BINARY, ATTACK], n)

    model = XGBoost(n_estimators=100, max_depth=4)
    model.fit(*mix("train", 40_000))
    X, y = mix("test", 20_000)
    print(
        f"\nwhich network is a benign flow from? AUC {auc(model.attack_scores(X), y == ATTACK):.4f}"
    )


def rank_normaliser(reference: np.ndarray, rng: np.random.Generator):
    """Replace each value by its rank among one network's own (unlabelled) flows."""
    clean = lambda X: np.nan_to_num(X, posinf=np.finfo(np.float32).max)  # noqa: E731
    sample = reference[rng.choice(len(reference), min(100_000, len(reference)), replace=False)]
    ordered = np.sort(clean(sample), axis=0)

    def apply(X: np.ndarray) -> np.ndarray:
        X = clean(X)
        out = np.empty(X.shape, np.float32)
        for j in range(X.shape[1]):
            low = np.searchsorted(ordered[:, j], X[:, j], "left")
            high = np.searchsorted(ordered[:, j], X[:, j], "right")
            out[:, j] = (low + high) / (2 * len(ordered))
        return out

    return apply


def rank_normalised(cic: Splits, unsw: Splits, rng: np.random.Generator) -> None:
    norm = [rank_normaliser(t["train"].X, rng) for t in (cic, unsw)]
    tables = [
        {s: FlowTable(t[s].feature_names, f(t[s].X), t[s].y) for s in ("train", "test")}
        for t, f in zip((cic, unsw), norm, strict=True)
    ]
    print("\nevery feature rank-normalised within its own network")
    for name, source, target in (("CIC -> UNSW", 0, 1), ("UNSW -> CIC", 1, 0)):
        test = tables[target]["test"]
        scores = fit(tables[source]["train"]).attack_scores(test.X)
        attack = test.y != BENIGN
        own = threshold_at_fpr(scores[~attack], 0.01)
        print(
            f"  {name}: AUC {auc(scores, attack):.4f}, "
            f"recall at 1% FPR on the target {(scores[attack] > own).mean():.4f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("unsw_dir", type=Path)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(0)

    unsw = stratified_split(drop_duplicates(load_unsw(args.unsw_dir)))
    shared = unsw["train"].feature_names
    cic = {split: table.select(shared) for split, table in load_tables(args.cic_dir).items()}

    model = fit(cic["train"])
    quiet = cic["val"].rows(cic["val"].y == BENIGN)
    threshold = threshold_at_fpr(model.attack_scores(quiet.X), 0.01)
    scores = model.attack_scores(unsw["test"].X)
    print(f"CIC -> UNSW: AUC {auc(scores, unsw['test'].y != BENIGN):.4f}")
    feature_directions(cic["test"], unsw["test"])
    shortcuts(model, cic["test"], unsw["test"])
    per_class(scores, unsw["test"])
    fragments(scores, threshold, unsw["test"])
    domain_classifier(cic, unsw, rng)
    rank_normalised(cic, unsw, rng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
