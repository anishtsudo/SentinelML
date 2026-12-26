#!/usr/bin/env python3
"""Run the full E1 model panel (stdlib + scikit-learn + XGBoost) on real data.

Requires the scientific stack (``environment.yml``). Fits every model on the same
train subsample and scores each on the full evaluation split through the shared
E1 harness, so the stdlib logistic regression, the scikit-learn models and the
anomaly detector are compared on identical data with identical metrics.

    PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/sentinel/bin/python \\
        scripts/run_e1_zoo.py data/processed/cicids2017_improved \\
        --max-train-rows 40000 --json results/e1_zoo.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sentinelml.experiments.e1 import _subsample, format_report, run_models
from sentinelml.models.baseline import Classifier, MostFrequentClassifier
from sentinelml.models.dataset import load_split


def build_panel(lr_iters: int) -> list[tuple[str, Classifier]]:
    from sentinelml.models.linear import LogisticRegression
    from sentinelml.models.zoo import (
        MLP,
        IsolationForest,
        RandomForest,
        SklearnLogisticRegression,
        XGBoost,
    )

    return [
        ("most_frequent", MostFrequentClassifier()),
        ("stdlib_logreg", LogisticRegression(learning_rate=0.5, n_iterations=lr_iters)),
        ("sklearn_logreg", SklearnLogisticRegression()),
        ("random_forest", RandomForest(n_estimators=100)),
        ("xgboost", XGBoost(n_estimators=200, max_depth=6)),
        ("mlp", MLP()),
        ("isolation_forest", IsolationForest(benign_label="benign")),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=40000,
        help="subsample the train split to at most this many rows; 0 = use all rows",
    )
    parser.add_argument("--lr-iters", type=int, default=300)
    parser.add_argument(
        "--exclude",
        default="",
        help="comma-separated model names to drop (e.g. stdlib_logreg for full-set runs)",
    )
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)

    excluded = {name.strip() for name in args.exclude.split(",") if name.strip()}
    panel = [(name, model) for name, model in build_panel(args.lr_iters) if name not in excluded]
    if excluded:
        print(f"excluding: {sorted(excluded)}")

    max_rows = args.max_train_rows if args.max_train_rows > 0 else None
    train = _subsample(load_split(args.out_dir, "train"), max_rows)
    evaluate = load_split(args.out_dir, args.eval_split)
    report = run_models(train, evaluate, panel, eval_split=args.eval_split)
    print(format_report(report))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
