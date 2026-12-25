#!/usr/bin/env python3
"""Run the E2 coarse-family multiclass panel (scikit-learn + XGBoost) on real data.

Requires the scientific stack (``environment.yml``). The panel is the multiclass-
capable models only: the majority-class floor plus scikit-learn logistic
regression, random forest and XGBoost. (The stdlib logistic regression is binary
and the isolation forest is a one-class anomaly detector, so neither applies to
the family task.)

    PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/sentinel/bin/python \\
        scripts/run_e2_zoo.py data/processed/cicids2017_improved \\
        --max-train-rows 0 --json results/e2_zoo_full.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sentinelml.experiments.e1 import _subsample
from sentinelml.experiments.e2 import format_report, run_models
from sentinelml.models.baseline import Classifier, MostFrequentClassifier
from sentinelml.models.dataset import load_split


def build_panel() -> list[tuple[str, Classifier]]:
    from sentinelml.models.zoo import RandomForest, SklearnLogisticRegression, XGBoost

    return [
        ("most_frequent", MostFrequentClassifier()),
        ("sklearn_logreg", SklearnLogisticRegression(max_iter=2000)),
        ("random_forest", RandomForest(n_estimators=100)),
        ("xgboost", XGBoost(n_estimators=200, max_depth=6)),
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
    parser.add_argument(
        "--exclude", default="", help="comma-separated model names to drop"
    )
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)

    excluded = {name.strip() for name in args.exclude.split(",") if name.strip()}
    panel = [(name, model) for name, model in build_panel() if name not in excluded]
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
