#!/usr/bin/env python3
"""Choose the neural network's settings on the validation split (decisions D26).

Trains every setting in the grid on the train split and scores the validation split
after each number of epochs in EPOCHS. The test split is never scored. The measure is
PR-AUC, the primary metric in research/methodology.md.

The rule, fixed before the first run: take the best mean over seeds, then pick the
smallest network, and among equals the fewest epochs, whose mean is within one standard
error of it. Differences smaller than that are seed noise.

    PYTHONPATH=src $PY scripts/tune_mlp.py data/processed/cicids2017_improved \\
        --json results/mlp_tuning.json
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
from sentinelml.models.dataset import BENIGN
from sentinelml.models.scoring import binary_labels, threshold_at_fpr
from sentinelml.models.zoo import MLP

HIDDEN = ((64, 32), (256, 128))
LOG_INPUTS = (True, False)
EPOCHS = (5, 10, 20, 30)


def run(cic_dir: Path, setting: tuple[tuple[int, ...], bool, int]) -> list[dict]:
    """One training run, read off at every epoch count."""
    from sklearn.metrics import average_precision_score

    hidden, log_inputs, seed = setting
    start = time.perf_counter()
    tables = load_tables(cic_dir)
    train, val = tables["train"], tables["val"]
    is_attack = val.y != BENIGN
    model = MLP(hidden=hidden, log_inputs=log_inputs, epochs=max(EPOCHS), random_state=seed)
    rows = []

    def record(epoch: int) -> None:
        if epoch not in EPOCHS:
            return
        scores = model.attack_scores(val.X)
        row = {"hidden": list(hidden), "log_inputs": log_inputs, "epochs": epoch, "seed": seed}
        row["pr_auc"] = float(average_precision_score(is_attack, scores))
        for fpr in (0.001, 0.01):
            threshold = threshold_at_fpr(scores[~is_attack], fpr)
            row[f"recall_at_{fpr}"] = float((scores[is_attack] > threshold).mean())
        rows.append(row)

    model.fit(train.X, binary_labels(train.y), after_epoch=record)
    print(f"{setting}: {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """Mean over seeds for every setting."""
    summary = []
    for hidden, log_inputs, epochs in itertools.product(HIDDEN, LOG_INPUTS, EPOCHS):
        same = [
            r
            for r in rows
            if (tuple(r["hidden"]), r["log_inputs"], r["epochs"]) == (hidden, log_inputs, epochs)
        ]
        if not same:
            continue
        pr_auc = np.array([r["pr_auc"] for r in same])
        summary.append(
            {
                "hidden": hidden,
                "log_inputs": log_inputs,
                "epochs": epochs,
                "pr_auc": float(pr_auc.mean()),
                "pr_auc_range": (float(pr_auc.min()), float(pr_auc.max())),
                "standard_error": float(pr_auc.std(ddof=1) / len(pr_auc) ** 0.5),
                "recall_at_0.001": float(np.mean([r["recall_at_0.001"] for r in same])),
                "recall_at_0.01": float(np.mean([r["recall_at_0.01"] for r in same])),
            }
        )
    return summary


def choose(summary: list[dict]) -> dict:
    """The smallest setting within one standard error of the best."""
    best = max(summary, key=lambda s: s["pr_auc"])
    close = [s for s in summary if s["pr_auc"] >= best["pr_auc"] - best["standard_error"]]
    return min(close, key=lambda s: (sum(s["hidden"]), s["epochs"], -s["pr_auc"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4, help="parallel runs, ~1 GB each")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    # Largest first, so the slow runs are not the ones left over at the end.
    settings = sorted(
        itertools.product(HIDDEN, LOG_INPUTS, range(args.seeds)), key=lambda s: -sum(s[0])
    )
    rows = [
        row
        for one_run in run_all(partial(run, args.cic_dir), settings, args.jobs)
        for row in one_run
    ]
    summary = summarise(rows)
    print(
        f"validation split, mean of {args.seeds} seeds\n"
        f"{'network':>10}{'inputs':>8}{'epochs':>8}{'PR-AUC':>10}{'range':>20}{'std err':>10}"
        f"{'R@0.1%':>9}{'R@1%':>8}"
    )
    for s in summary:
        low, high = s["pr_auc_range"]
        print(
            f"{'-'.join(map(str, s['hidden'])):>10}{'log' if s['log_inputs'] else 'plain':>8}"
            f"{s['epochs']:>8}{s['pr_auc']:>10.6f}{f'{low:.6f}-{high:.6f}':>20}"
            f"{s['standard_error']:>10.6f}{s['recall_at_0.001']:>9.4f}{s['recall_at_0.01']:>8.4f}"
        )
    chosen = choose(summary)
    print(f"chosen: {chosen}")
    if args.json_out:
        payload = {"rows": rows, "summary": summary, "chosen": chosen}
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
