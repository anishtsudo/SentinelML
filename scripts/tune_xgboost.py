#!/usr/bin/env python3
"""Choose XGBoost settings for attacks it was never trained on (decisions D27).

Trains 24 random settings and the current ones without two attack families at a time, on
random halves of the train split, and scores the two on the validation split. The test
split is never scored. sentinelml.experiments.tuning explains why two at a time.

The rule, fixed before the first run:

1. A setting's score is the share of never-seen attacks it catches, averaged over
   false-alarm budgets from 0.01 % to 1 % and over the six larger families.
2. It may not lose more than half a percentage point of the known attacks, at the 0.1 %
   budget, compared with the current settings.
3. Of the settings within one percentage point of the best, take the cheapest to run.
4. The result replaces the current settings only if tuning also helps on families that had
   no part in the choice: with the settings chosen without each family, tested on that
   family's test flows (run_e3_unseen.py --xgboost), the same score averaged over the six
   must beat the current settings in all five refits on random halves.

    PYTHONPATH=src $PY scripts/tune_xgboost.py data/processed/cicids2017_improved \\
        --json results/xgboost_tuning.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

from sentinelml.data.table import load_tables
from sentinelml.experiments.repeat import run_all
from sentinelml.experiments.tuning import (
    CURRENT,
    FAMILIES,
    GRID,
    choose,
    draw_settings,
    score_pair,
    summarise,
)


def run(
    cic_dir: Path, settings: list[dict[str, float]], task: tuple[tuple[str, str], int]
) -> list[dict]:
    held_out, seed = task
    start = time.perf_counter()
    tables = load_tables(cic_dir)
    rows = score_pair(tables["train"], tables["val"], settings, held_out, seed)
    print(f"{held_out}: {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)
    return rows


def describe(candidate: dict) -> str:
    s = candidate["settings"]
    return (
        f"{100 * candidate['score']:>7.2f}{100 * candidate['known']:>8.2f}{candidate['cost']:>6}"
        f"{s['n_estimators']:>7}{s['max_depth']:>6}{s['learning_rate']:>6}"
        f"{s['min_child_weight']:>8}{s['subsample']:>8}{s['colsample_bynode']:>8}"
        f"{s['reg_lambda']:>7}"
    )


HEADER = (
    f"{'unseen':>7}{'known':>8}{'cost':>6}{'trees':>7}{'depth':>6}{'rate':>6}{'min wt':>8}"
    f"{'rows':>8}{'columns':>8}{'lambda':>7}"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("--settings", type=int, default=24, help="random settings to try")
    parser.add_argument("--repeats", type=int, default=2, help="random halves per pair")
    parser.add_argument("--jobs", type=int, default=8, help="parallel runs, ~0.6 GB each")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    settings = [CURRENT, *draw_settings(args.settings)]
    pairs = list(itertools.combinations(FAMILIES, 2)) * args.repeats
    # E3 refits on the halves drawn with seeds 0 to 4. Tuning must not have seen those.
    tasks = [(pair, seed) for seed, pair in enumerate(pairs, start=100)]
    parts = run_all(partial(run, args.cic_dir, settings), tasks, args.jobs)
    rows = [row for part in parts for row in part]

    summary = summarise(rows, settings)
    chosen = choose(summary)
    current = next(c for c in summary if c["settings"] == {"n_estimators": 200, **CURRENT})
    print(f"validation split, % caught, {len(tasks)} training sets\n{HEADER}")
    for candidate in summary[:12]:
        print(describe(candidate))
    print(f"current:\n{describe(current)}\nchosen:\n{describe(chosen)}")

    print("\naverage unseen score by value, each value tried equally often:")
    drawn = [c for c in summary if any(c["settings"].items() >= s.items() for s in settings[1:])]
    for name in ("n_estimators", *GRID):
        values = sorted({c["settings"][name] for c in drawn})
        means = [np.mean([c["score"] for c in drawn if c["settings"][name] == v]) for v in values]
        cells = "  ".join(f"{v:g}: {100 * m:.1f}" for v, m in zip(values, means, strict=True))
        print(f"  {name:18}{cells}")

    chosen_without = {f: choose(summarise(rows, settings, without=f)) for f in FAMILIES}
    print(f"\nchosen without looking at one family:\n{'':12}{HEADER}")
    for family, candidate in chosen_without.items():
        print(f"{family:12}{describe(candidate)}")

    if args.json_out:
        payload = {
            "settings": settings,
            "rows": rows,
            "summary": summary,
            "current": current,
            "chosen": chosen,
            "chosen_without": chosen_without,
        }
        args.json_out.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
