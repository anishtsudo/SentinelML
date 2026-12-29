#!/usr/bin/env python3
"""E6: train XGBoost without the features that may identify the testbed, and on them alone.

Each variant is fitted once on the whole train split and five times on random halves, the
same halves for every variant. One fit cannot tell a real effect from luck when a model
makes 60 mistakes in 360,000. So, fixed before the first run: a variant counts as worse
than all features only if its PR-AUC on the new flows (see sentinelml.experiments.e6) is
lower in all five pairs of refits. (The reset and TCP-stack variants were added after the
first run, which showed the model leaning on the reset count.)

    PYTHONPATH=src $PY scripts/run_e6_ablations.py data/processed/cicids2017_improved \\
        --json results/e6_xgboost.json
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
from sentinelml.experiments.e6 import (
    BASELINE,
    STRICTEST,
    Ablation,
    Scores,
    new_flows,
    run_ablation,
    variants,
)
from sentinelml.experiments.repeat import run_all
from sentinelml.models.zoo import detection_panel

FULL = "full"
Task = tuple[int | str, str]  # refit, variant


def run(cic_dir: Path, is_new: np.ndarray, task: Task) -> Ablation:
    refit, variant = task
    start = time.perf_counter()
    splits = load_tables(cic_dir)
    seed = 0 if refit == FULL else int(refit)
    half = np.random.default_rng(seed).random(len(splits["train"].y)) < 0.5
    result = run_ablation(
        splits,
        detection_panel(seed)["xgboost"],
        variant,
        is_new,
        fit_rows=None if refit == FULL else half,
    )
    seconds = time.perf_counter() - start
    print(f"refit {refit}, {variant}: {seconds:.0f} s", file=sys.stderr, flush=True)
    return result


def format_scores(title: str, full: dict[str, Scores], refits: dict[str, list[Scores]]) -> str:
    families = list(full[BASELINE].family_recall)
    size = full[BASELINE]
    lines = [
        f"{title}: {size.attacks:,} attacks, {size.benign:,} benign. Fitted once on all training "
        "rows; [min-max] over refits on random halves",
        f"{'':28}{'missed':>8}{'':>15}{'false alarms':>14}{'':>15}{'PR-AUC':>9}"
        f"{'0.1 %':>8}{'1 %':>8}" + "".join(f"{f[:10]:>12}" for f in families),
    ]
    for name, s in full.items():
        missed = [r.missed for r in refits[name]]
        alarms = [r.false_alarms for r in refits[name]]
        lines.append(
            f"{name:28}{s.missed:>8}{f'[{min(missed)}-{max(missed)}]':>15}"
            f"{s.false_alarms:>14}{f'[{min(alarms)}-{max(alarms)}]':>15}{s.pr_auc:>9.5f}"
            f"{100 * s.recall['0.1% FPR']:>8.2f}{100 * s.recall['1% FPR']:>8.2f}"
            + "".join(f"{100 * s.family_recall[f]:>12.2f}" for f in families)
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4, help="parallel runs, ~1.2 GB each")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    splits = load_tables(args.cic_dir)
    features = variants(splits["train"].feature_names)
    is_new = new_flows(splits["train"], splits["test"], features[STRICTEST])

    names = list(features)
    tasks: list[Task] = [(refit, v) for refit in (FULL, *range(args.repeats)) for v in names]
    results = run_all(partial(run, args.cic_dir, is_new), tasks, args.jobs)
    full = dict(zip(names, results, strict=False))
    refits = {v: [r for r in results[len(names) :] if r.variant == v] for v in names}

    for title, field in (("every test flow", "all_flows"), ("new flows only", "new_flows")):
        scores = {v: getattr(r, field) for v, r in full.items()}
        again = {v: [getattr(r, field) for r in runs] for v, runs in refits.items()}
        print(format_scores(title, scores, again) + "\n")

    print("PR-AUC on the new flows, by refit, and refits in which it is below all features:")
    base = [r.new_flows.pr_auc for r in refits[BASELINE]]
    for name in names:
        values = [r.new_flows.pr_auc for r in refits[name]]
        lower = sum(v < b for v, b in zip(values, base, strict=True))
        verdict = "" if name == BASELINE else f"   {lower} of {len(base)}"
        print(f"  {name:28}" + "".join(f"{v:>9.5f}" for v in values) + verdict)

    share = sorted(full[BASELINE].gain_share.items(), key=lambda item: -item[1])
    print("\nshare of the total gain, all features:")
    print("  " + ", ".join(f"{name} {100 * value:.1f} %" for name, value in share[:12]))

    if args.json_out:
        payload = {
            "experiment": "E6",
            "features": features,
            "new_flows": int(is_new.sum()),
            "full": [r.to_dict() for r in full.values()],
            "refits": {v: [r.to_dict() for r in runs] for v, runs in refits.items()},
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
