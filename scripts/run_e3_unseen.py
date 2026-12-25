#!/usr/bin/env python3
"""E3: hold out one attack family at a time and see whether it is still detected.

    PYTHONPATH=src $PY scripts/run_e3_unseen.py data/processed/cicids2017_improved \\
        --models xgboost --json results/e3_xgboost.json

Variants:
    --drop "FWD Init Win Bytes,..."        leave features out (ablation)
    --attempts drop|benign                 treat failed attempts differently (see e3.py)
    --families PortScan,BruteForce         hold out only these
    --repeats 5 --train-fraction 0.5       refit on random halves (stability)
    --pairs                                train on one family at a time instead
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from sentinelml.data.table import load_tables
from sentinelml.experiments.e3 import (
    ATTEMPT_POLICIES,
    OPERATING_POINTS,
    UnseenResult,
    apply_attempt_policy,
    format_pairs,
    format_results,
    run_pairs,
    run_unseen,
)
from sentinelml.models.zoo import detection_panel


def format_stability(runs: list[list[UnseenResult]]) -> str:
    """Median and range over repeats of never-seen recall (every flow of the family)."""
    lines = [
        f"never-seen recall, median [min-max] over {len(runs)} refits",
        f"{'model':18}{'family':14}" + "".join(f"{point:>22}" for point in OPERATING_POINTS),
    ]
    for cell in zip(*runs, strict=True):
        line = f"{cell[0].model:18}{cell[0].family:14}"
        for point in OPERATING_POINTS:
            values = [r.unseen_all.recall[point] for r in cell]
            line += f"{np.median(values):8.3f} [{min(values):.3f}-{max(values):.3f}]"
        lines.append(line)
    return "\n".join(lines)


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
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--pairs", action="store_true")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    start = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - start:6.1f}s] {message}", file=sys.stderr, flush=True)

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
    families = [f.strip() for f in args.families.split(",") if f.strip()] or None
    panel = detection_panel()
    models = {name: panel[name] for name in args.models.split(",")}
    payload: dict[str, object] = {
        "experiment": "E3",
        "dropped": sorted(dropped),
        "attempts": args.attempts,
    }

    if args.pairs:
        matrices = {}
        for name, build in models.items():
            matrices[name] = run_pairs(splits, build, features=features, log=log)
            print(f"{name}\n{format_pairs(matrices[name])}\n")
        payload["pairs"] = matrices
    else:
        runs = []
        for seed in range(args.repeats):
            rng = np.random.default_rng(seed)
            keep = rng.random(len(splits["train"].y)) < args.train_fraction
            rows = None if args.train_fraction >= 1 else keep
            runs.append(
                run_unseen(
                    splits, models, features=features, families=families, fit_rows=rows, log=log
                )
            )
        print(format_results(runs[0]) if len(runs) == 1 else format_stability(runs))
        payload["train_fraction"] = args.train_fraction
        payload["runs"] = [[r.to_dict() for r in run] for run in runs]

    if args.json_out:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        log(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
