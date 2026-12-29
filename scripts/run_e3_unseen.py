#!/usr/bin/env python3
"""E3: hold out one attack family at a time and see whether it is still detected.

    PYTHONPATH=src $PY scripts/run_e3_unseen.py data/processed/cicids2017_improved \\
        --models xgboost --json results/e3_xgboost.json

Variants:
    --drop "FWD Init Win Bytes,..."        leave features out (ablation)
    --attempts drop|benign                 treat failed attempts differently (see e3.py)
    --families PortScan,BruteForce         hold out only these
    --repeats 5 --train-fraction 0.5       refit on random halves (stability)
    --models mlp --repeats 5 --jobs 4      five training seeds, four at a time
    --mlp '{"epochs": 10}'                 other settings for the neural network
    --xgboost '{"max_depth": 4}'           other settings for XGBoost
    --pairs                                train on one family at a time instead
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

from sentinelml.data.table import load_tables
from sentinelml.experiments.e3 import (
    ATTEMPT_POLICIES,
    UnseenResult,
    apply_attempt_policy,
    format_pairs,
    format_results,
    run_pairs,
    run_unseen,
)
from sentinelml.experiments.repeat import run_all
from sentinelml.models.scoring import OPERATING_POINTS
from sentinelml.models.zoo import detection_panel

_START = time.perf_counter()


def log(message: str) -> None:
    print(f"[{time.perf_counter() - _START:6.1f}s] {message}", file=sys.stderr, flush=True)


def format_stability(runs: list[list[UnseenResult]]) -> str:
    """Median and range over repeats: recall when trained on the family (its test flows,
    default cut-off), then never-seen recall (every flow of the family)."""

    def summary(values: list[float]) -> str:
        return f"{np.median(values):8.3f} [{min(values):.3f}-{max(values):.3f}]"

    lines = [
        f"recall, median [min-max] over {len(runs)} refits",
        f"{'model':18}{'family':14}{'trained on it, default':>22}"
        + "".join(f"{f'unseen, {point}':>22}" for point in OPERATING_POINTS)
        + f"{'unseen, 0.01-1% avg':>22}",
    ]
    for cell in zip(*runs, strict=True):
        line = f"{cell[0].model:18}{cell[0].family:14}"
        seen = [r.seen.recall["default"] for r in cell if r.seen]
        line += summary(seen) if seen else f"{'no test flows':>22}"
        for point in OPERATING_POINTS:
            line += summary([r.unseen_all.recall[point] for r in cell])
        lines.append(line + summary([r.unseen_all.budget_recall for r in cell]))
    return "\n".join(lines)


def run_repeat(args: argparse.Namespace, features: list[str], seed: int) -> list[UnseenResult]:
    """One pass over every model and family. ``seed`` drives the models and the rows used."""
    splits = {
        name: apply_attempt_policy(table, args.attempts)
        for name, table in load_tables(args.cic_dir).items()
    }
    keep = np.random.default_rng(seed).random(len(splits["train"].y)) < args.train_fraction
    panel = detection_panel(seed, args.mlp, args.xgboost)
    return run_unseen(
        splits,
        {name: panel[name] for name in args.models.split(",")},
        features=features,
        families=[f.strip() for f in args.families.split(",") if f.strip()] or None,
        fit_rows=None if args.train_fraction >= 1 else keep,
        log=lambda message: log(f"repeat {seed}: {message}"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("--models", default=",".join(detection_panel()))
    parser.add_argument("--drop", default="", help="comma-separated features to leave out")
    parser.add_argument("--attempts", choices=ATTEMPT_POLICIES, default="attack")
    parser.add_argument("--families", default="", help="comma-separated; default: all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1, help="repeats to run at the same time")
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--mlp", type=json.loads, default={}, help="JSON; see zoo.MLP")
    parser.add_argument("--xgboost", type=json.loads, default={}, help="JSON; see zoo.XGBoost")
    parser.add_argument("--pairs", action="store_true")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    splits = {
        name: apply_attempt_policy(table, args.attempts)
        for name, table in load_tables(args.cic_dir).items()
    }
    log(", ".join(f"{name} {len(table.y):,}" for name, table in splits.items()))
    dropped = {name.strip() for name in args.drop.split(",") if name.strip()}
    unknown = dropped - set(splits["train"].feature_names)
    if unknown:
        parser.error(f"--drop: unknown features: {sorted(unknown)}")
    features = [n for n in splits["train"].feature_names if n not in dropped]
    payload: dict[str, object] = {
        "experiment": "E3",
        "dropped": sorted(dropped),
        "attempts": args.attempts,
        "mlp": args.mlp,
        "xgboost": args.xgboost,
    }

    if args.pairs:
        matrices = {}
        for name in args.models.split(","):
            build = detection_panel(0, args.mlp, args.xgboost)[name]
            matrices[name] = run_pairs(splits, build, features=features, log=log)
            print(f"{name}\n{format_pairs(matrices[name])}\n")
        payload["pairs"] = matrices
    else:
        runs = run_all(partial(run_repeat, args, features), range(args.repeats), args.jobs)
        print(format_results(runs[0]) if len(runs) == 1 else format_stability(runs))
        payload["train_fraction"] = args.train_fraction
        payload["runs"] = [[r.to_dict() for r in run] for run in runs]

    if args.json_out:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        log(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
