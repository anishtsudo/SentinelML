#!/usr/bin/env python3
"""Is tuning worth anything on an attack that had no part in it? (decisions D27, rule 4)

Reads the settings tune_xgboost.py chose and holds out each larger family in turn (E3),
with three XGBoost settings:

    current            what the detector uses today
    chosen without it  chosen without looking at this family: the honest test of tuning
    chosen             the final settings, which this family helped to choose

Rule 4 compares the first two on the family's test flows, over five refits on random
halves of the train split: the ones run_e3_unseen.py --repeats 5 --train-fraction 0.5
uses. ``--full`` also fits once on all training rows, as the main E3 table does.

    PYTHONPATH=src $PY scripts/check_xgboost_tuning.py data/processed/cicids2017_improved \\
        results/xgboost_tuning.json --full --json results/e3_xgboost_tuned.json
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
from sentinelml.experiments.e3 import Detection, UnseenResult, run_unseen
from sentinelml.experiments.repeat import run_all
from sentinelml.experiments.tuning import FAMILIES
from sentinelml.models.zoo import XGBoost

ROLES = ("current", "chosen without it", "chosen")
FULL = "full"
Task = tuple[int | str, str, tuple[str, ...]]  # refit, settings as JSON, families


def settings_for(tuning: dict, role: str, family: str) -> str:
    """The settings a role uses for a family, as JSON so that they can be a key."""
    found = tuning["chosen_without"][family] if role == "chosen without it" else tuning[role]
    return json.dumps(found["settings"], sort_keys=True)


def run(cic_dir: Path, task: Task) -> list[UnseenResult]:
    refit, key, families = task
    start = time.perf_counter()
    splits = load_tables(cic_dir)
    seed = 0 if refit == FULL else int(refit)
    half = np.random.default_rng(seed).random(len(splits["train"].y)) < 0.5
    results = run_unseen(
        splits,
        {key: partial(XGBoost, random_state=seed, **json.loads(key))},
        families=families,
        fit_rows=None if refit == FULL else half,
    )
    print(
        f"refit {refit}, {len(families)} families: {time.perf_counter() - start:.0f} s",
        file=sys.stderr,
        flush=True,
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("tuning", type=Path, help="JSON written by tune_xgboost.py")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--full", action="store_true", help="also fit on all training rows")
    parser.add_argument("--jobs", type=int, default=6, help="parallel runs, ~0.8 GB each")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)
    tuning = json.loads(args.tuning.read_text(encoding="utf-8"))

    # Settings that serve several roles or families are fitted only once.
    wanted: dict[str, list[str]] = {}
    for family in FAMILIES:
        for key in dict.fromkeys(settings_for(tuning, role, family) for role in ROLES):
            wanted.setdefault(key, []).append(family)
    refits = list(range(args.repeats))
    tasks: list[Task] = [(refit, k, tuple(f)) for refit in refits for k, f in wanted.items()]
    tasks.sort(key=lambda task: -len(task[2]))  # the slow ones must not be left for the end
    done = run_all(partial(run, args.cic_dir), tasks, args.jobs)
    if args.full:  # twice the memory and all cores each, so one at a time
        whole: list[Task] = [(FULL, k, tuple(f)) for k, f in wanted.items()]
        done += [run(args.cic_dir, task) for task in whole]
        tasks += whole
    found = {
        (refit, r.model, r.family): r
        for (refit, _, _), results in zip(tasks, done, strict=True)
        for r in results
    }

    def result(refit: int | str, role: str, family: str) -> UnseenResult:
        return found[refit, settings_for(tuning, role, family), family]

    def test_flows(refit: int | str, role: str, family: str) -> Detection:
        detection = result(refit, role, family).unseen
        assert detection is not None  # the larger families all have test flows
        return detection

    print(f"never-seen family, its test flows, % caught, median [min-max] of {len(refits)} refits")
    print(f"{'':12}{'':19}{'0.01-1 % average':>20}{'at 0.1 %':>20}{'at 1 %':>20}")
    for family in FAMILIES:
        for role in ROLES:
            flows = [test_flows(refit, role, family) for refit in refits]
            columns = (
                [d.budget_recall for d in flows],
                [d.recall["0.1% FPR"] for d in flows],
                [d.recall["1% FPR"] for d in flows],
            )
            cells = "".join(
                f"{100 * np.median(c):>7.1f} [{100 * min(c):>4.1f}-{100 * max(c):>5.1f}]"
                for c in columns
            )
            print(f"{family:12}{role:19}{cells}")

    scores = {
        role: [
            float(np.mean([test_flows(refit, role, f).budget_recall for f in FAMILIES]))
            for refit in refits
        ]
        for role in ROLES
    }
    print("\naverage over the six families, by refit:")
    for role, values in scores.items():
        print(f"  {role:19}" + "".join(f"{100 * v:>7.2f}" for v in values))
    wins = sum(t > c for t, c in zip(scores["chosen without it"], scores["current"], strict=True))
    print(f"rule 4: chosen without it beats current in {wins} of {len(refits)} refits")

    if args.full:
        print("\nfitted once on all training rows, every flow of the family, % caught:")
        print(f"{'':12}{'':19}{'0.01-1 % average':>17}{'at 0.1 %':>10}{'at 1 %':>8}")
        for family in FAMILIES:
            for role in ROLES:
                d = result(FULL, role, family).unseen_all
                print(
                    f"{family:12}{role:19}{100 * d.budget_recall:>17.1f}"
                    f"{100 * d.recall['0.1% FPR']:>10.1f}{100 * d.recall['1% FPR']:>8.1f}"
                )

    if args.json_out:
        payload = {
            "settings": {
                role: {f: json.loads(settings_for(tuning, role, f)) for f in FAMILIES}
                for role in ROLES
            },
            "scores": scores,
            "wins": wins,
            "results": [
                {"refit": refit, "settings": json.loads(key), **{**r.to_dict(), "model": "xgboost"}}
                for (refit, key, _), r in found.items()
            ],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
