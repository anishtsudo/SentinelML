#!/usr/bin/env python3
"""How much does a random 60/20/20 split flatter each detector, compared with ours?

Five random splits, each testing a different fifth of the flows, against our split (see
sentinelml.experiments.random_split). Models that train randomly are also trained five
times on ours. Fixed before the first run:

* a random split flatters a model only if its macro-F1 is higher in all five random splits
  than in every run on our split;
* the training data are the cause only if, on the very same test flows, the models trained
  on random splits make fewer mistakes in all five pairs.

    PYTHONPATH=src $PY scripts/run_random_split.py data/processed/cicids2017_improved \\
        --models xgboost,sklearn_logreg,isolation_forest --jobs 5 \\
        --json results/random_split.json

Run random_forest with --jobs 1, because it uses every core by itself.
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
from sentinelml.experiments.random_split import (
    N_FOLDS,
    OURS,
    RANDOM,
    Run,
    Verdict,
    flatters,
    judge,
    on_same_flows,
    train_and_score,
)
from sentinelml.experiments.repeat import run_all
from sentinelml.models.zoo import detection_panel

DETERMINISTIC = ("xgboost", "sklearn_logreg")  # with the settings of detection_panel
Task = tuple[str, str, int]  # model, split, seed


def run(cic_dir: Path, task: Task) -> Run:
    model, split, seed = task
    start = time.perf_counter()
    result = train_and_score(load_tables(cic_dir), detection_panel(seed)[model], model, split, seed)
    seconds = time.perf_counter() - start
    print(f"{model}, {split} {seed}: {seconds:.0f} s", file=sys.stderr, flush=True)
    return result


def _spread(values: list[float], form: str) -> str:
    low, high = format(min(values), form), format(max(values), form)
    middle = format(float(np.median(values)), form)
    return middle if low == high else f"{middle} [{low}-{high}]"


def format_own(model: str, verdicts: dict[str, list[Verdict]]) -> str:
    lines = [f"{model}, each split on its own test flows: median [min-max]"]
    for split, vs in verdicts.items():
        lines.append(
            f"  {split:8}macro-F1 {_spread([v.macro_f1 for v in vs], '.5f')}   "
            f"missed {_spread([v.missed for v in vs], '.0f')} of {vs[0].attacks:,}   "
            f"false alarms {_spread([v.false_alarms for v in vs], '.0f')} of {vs[0].benign:,}   "
            f"PR-AUC {_spread([v.pr_auc for v in vs], '.5f')}"
        )
        for point in ("0.1% FPR", "1% FPR"):
            caught = [100 * v.recall[point] for v in vs]
            reached = [100 * v.benign_fpr[point] for v in vs]
            lines.append(
                f"          budget {point[:-4]}: caught {_spread(caught, '.2f')} %, "
                f"false alarms really {_spread(reached, '.3f')} %"
            )
    verdict = "yes" if flatters(verdicts[OURS], verdicts[RANDOM]) else "no"
    lines.append(f"  random split flatters it: {verdict}")
    return "\n".join(lines)


def format_same(pairs: list[tuple[Verdict, Verdict]]) -> str:
    def mistakes(v: Verdict) -> int:
        return v.missed + v.false_alarms

    lines = [f"  on our {sum(o.attacks + o.benign for o, _ in pairs):,} test flows:"]
    for i, name in enumerate((f"trained on {OURS}", f"trained on {RANDOM}")):
        side = [pair[i] for pair in pairs]
        lines.append(
            f"    {name:20}missed {sum(v.missed for v in side):>6}   "
            f"false alarms {sum(v.false_alarms for v in side):>6}   mistakes by pair "
            + " ".join(f"{mistakes(v):>5}" for v in side)
        )
    fewer = sum(mistakes(r) < mistakes(o) for o, r in pairs)
    lines.append(f"    random makes fewer mistakes in {fewer} of {len(pairs)} pairs")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("--models", default="xgboost,sklearn_logreg,isolation_forest")
    parser.add_argument("--jobs", type=int, default=1, help="parallel runs, ~1.5 GB each")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    models = args.models.split(",")
    tasks: list[Task] = [
        (model, split, seed)
        for model in models
        for split in (OURS, RANDOM)
        for seed in range(1 if split == OURS and model in DETERMINISTIC else N_FOLDS)
    ]
    runs = run_all(partial(run, args.cic_dir), tasks, args.jobs)

    payload: dict[str, object] = {"experiment": "random split against ours", "models": {}}
    for model in models:
        by_split = {
            s: [r for r in runs if (r.model, r.split) == (model, s)] for s in (OURS, RANDOM)
        }
        own = {split: [judge(r) for r in rs] for split, rs in by_split.items()}
        pairs = on_same_flows(by_split[OURS], by_split[RANDOM])
        print(format_own(model, own) + "\n" + format_same(pairs) + "\n")
        payload["models"][model] = {
            "own_test_flows": {split: [v.to_dict() for v in vs] for split, vs in own.items()},
            "our_test_flows": [
                {OURS: ours.to_dict(), RANDOM: random.to_dict()} for ours, random in pairs
            ],
        }
    if args.json_out:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
