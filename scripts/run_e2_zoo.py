#!/usr/bin/env python3
"""Run the E2 coarse-family multiclass panel (scikit-learn + XGBoost) on real data.

Requires the scientific stack (``environment.yml``). The panel is the multiclass-
capable models only: the majority-class floor plus scikit-learn logistic
regression, random forest, XGBoost and the neural network. (The stdlib logistic
regression is binary and the isolation forest is a one-class anomaly detector, so
neither applies to the family task.)

    PYTHONPATH=src /opt/homebrew/Caskroom/miniconda/base/envs/sentinel/bin/python \\
        scripts/run_e2_zoo.py data/processed/cicids2017_improved \\
        --max-train-rows 0 --json results/e2_zoo_full.json

``--models mlp --seeds 5 --jobs 4`` repeats the neural network over five training seeds,
four at a time, and prints the median and range.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from functools import partial
from pathlib import Path

from sentinelml.data.table import load_tables
from sentinelml.experiments.e1 import _subsample
from sentinelml.experiments.e2 import E2Report, format_report, run_models
from sentinelml.experiments.repeat import run_all
from sentinelml.models.baseline import Classifier, MostFrequentClassifier
from sentinelml.models.dataset import Dataset


def build_panel(seed: int = 0) -> list[tuple[str, Classifier]]:
    from sentinelml.models.zoo import MLP, RandomForest, SklearnLogisticRegression, XGBoost

    return [
        ("most_frequent", MostFrequentClassifier()),
        ("sklearn_logreg", SklearnLogisticRegression(max_iter=2000)),
        ("random_forest", RandomForest(n_estimators=100, random_state=seed)),
        ("xgboost", XGBoost(n_estimators=200, max_depth=6)),
        ("mlp", MLP(random_state=seed)),
    ]


def run_seed(args: argparse.Namespace, names: list[str], seed: int) -> E2Report:
    tables = load_tables(args.out_dir)
    splits = {
        name: Dataset(tables[name].feature_names, tables[name].X, tables[name].y)
        for name in ("train", args.eval_split)
    }
    max_rows = args.max_train_rows if args.max_train_rows > 0 else None
    panel = [(name, model) for name, model in build_panel(seed) if name in names]
    return run_models(
        _subsample(splits["train"], max_rows),
        splits[args.eval_split],
        panel,
        eval_split=args.eval_split,
    )


def format_seeds(reports: list[E2Report]) -> str:
    """Median and range over seeds of macro-F1 and of each family's recall."""

    def cell(values: list[float]) -> str:
        return f"{statistics.median(values):.4f} [{min(values):.4f}-{max(values):.4f}]"

    lines = [f"median [min-max] over {len(reports)} seeds"]
    for same_model in zip(*(report.results for report in reports), strict=True):
        macro_f1 = cell([r.report.macro_f1 for r in same_model])
        lines.append(f"{same_model[0].name}: macro-F1 {macro_f1}")
        for family, support in reports[0].support().items():
            recall = cell([r.family_recall()[family] for r in same_model])
            lines.append(f"  {family:<14}{support:>8}  recall {recall if support else '-'}")
    return "\n".join(lines)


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
    parser.add_argument("--models", default="", help="comma-separated; default: all")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)

    excluded = {name.strip() for name in args.exclude.split(",") if name.strip()}
    if excluded:
        print(f"excluding: {sorted(excluded)}")
    wanted = {name.strip() for name in args.models.split(",") if name.strip()}
    names = [
        name
        for name, _ in build_panel()
        if name not in excluded and (not wanted or name in wanted)
    ]
    reports = run_all(partial(run_seed, args, names), range(args.seeds), args.jobs)
    print(format_report(reports[0]) if len(reports) == 1 else format_seeds(reports))
    if args.json_out:
        dicts = [report.to_dict() for report in reports]
        payload = dicts[0] if len(dicts) == 1 else {"experiment": "E2", "runs": dicts}
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
