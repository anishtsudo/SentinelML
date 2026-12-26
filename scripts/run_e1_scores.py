#!/usr/bin/env python3
"""E1 with the plan's metrics: PR-AUC, detection at fixed false-alarm rates, cost.

Trains on every row and loads the splits memory-mapped, so it needs far less memory
than run_e1_zoo.py, which also covers the standard-library model.

    PYTHONPATH=src $PY scripts/run_e1_scores.py data/processed/cicids2017_improved \\
        --models xgboost,sklearn_logreg --json results/e1_scores.json

Seeds run in parallel with --jobs, which suits the neural network. Times are only
meaningful with --jobs 1 and nothing else running:

    PYTHONPATH=src $PY scripts/run_e1_scores.py data/processed/cicids2017_improved \\
        --models mlp --seeds 5 --jobs 4
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

from sentinelml.data.table import load_tables
from sentinelml.experiments.e1_scores import ScoredModel, format_scores, score_models
from sentinelml.experiments.repeat import run_all
from sentinelml.models.zoo import detection_panel


def run_seed(cic_dir: Path, names: list[str], seed: int) -> list[ScoredModel]:
    panel = detection_panel(seed)
    return score_models(
        load_tables(cic_dir),
        {name: panel[name] for name in names},
        seed=seed,
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("--models", default=",".join(detection_panel()))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    runs = run_all(
        partial(run_seed, args.cic_dir, args.models.split(",")), range(args.seeds), args.jobs
    )
    results = [result for run in runs for result in run]
    print(format_scores(results))
    if args.json_out:
        payload = {
            "experiment": "E1",
            "times_valid": args.jobs == 1,
            "results": [r.to_dict() for r in results],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
