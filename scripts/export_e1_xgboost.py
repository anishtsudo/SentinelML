#!/usr/bin/env python3
"""Train the E1 XGBoost detector on the full train split and export it to .stm.

Same hyperparameters as the E1 zoo run (decisions D18). Writes two files to the
git-ignored ``models/`` directory: the ``.stm`` the C++ engine serves, and
XGBoost's own ``.ubj`` model, which ``check_tree_parity.py`` and
``bench_xgboost.py`` load as the ground truth.

The ``.stm`` also carries the alert threshold (decisions D25). It is chosen so that at
most ``--false-alarms`` of the benign *validation* flows raise an alert, so neither the
training rows nor the test rows influence it. ``--false-alarms none`` keeps the usual
50 % cut-off.

    PYTHONPATH=src python scripts/export_e1_xgboost.py \\
        data/processed/cicids2017_improved models/cicids2017_e1_xgboost.stm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sentinelml.data.table import load_tables
from sentinelml.models.dataset import ATTACK, BENIGN_BINARY
from sentinelml.models.scoring import binary_labels, serving_threshold
from sentinelml.models.tree_export import export_xgboost_binary
from sentinelml.models.zoo import XGBoost, _as_matrix


def _rate(text: str) -> float | None:
    if text == "none":
        return None
    rate = float(text)
    if not 0.0 < rate < 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1, or 'none'")
    return rate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="materialised split directory")
    parser.add_argument("model_path", type=Path, help="destination .stm path")
    parser.add_argument(
        "--false-alarms",
        type=_rate,
        default=0.01,
        metavar="RATE",
        help="share of benign validation flows allowed to raise an alert, or 'none' for "
        "the 50 %% cut-off (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    tables = load_tables(args.out_dir)
    train, val = tables["train"], tables["val"]
    k = len(train.feature_names)
    model = XGBoost(n_estimators=200, max_depth=6).fit(train.X, binary_labels(train.y))
    if model.classes_ != (ATTACK, BENIGN_BINARY):
        raise SystemExit(f"unexpected class order {model.classes_}")
    booster = model.booster()

    alert_above = 0.0
    if args.false_alarms is not None:
        benign = model.attack_scores(val.X[binary_labels(val.y) == BENIGN_BINARY])
        alert_above = serving_threshold(benign, args.false_alarms)
        flagged = int((benign > alert_above).sum())
        print(
            f"alert threshold: log-odds of attack above {alert_above:.6g}, which flags "
            f"{flagged} of {len(benign)} benign validation flows ({flagged / len(benign):.4%})"
        )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    reference = _as_matrix(train.X[:: max(1, len(train.X) // 500)])
    export_xgboost_binary(
        booster,
        k,
        model.classes_,
        args.model_path,
        reference_rows=reference,
        # The file's threshold is on the log-odds of classes_[1], which is benign.
        threshold=-alert_above,
    )
    native = args.model_path.with_suffix(".ubj")
    booster.save_model(native)
    print(
        f"trained on {len(train.X)} rows, {k} features; classes {model.classes_}; "
        f"{booster.num_boosted_rounds()} trees"
    )
    print(f"wrote {args.model_path} ({args.model_path.stat().st_size} bytes) and {native}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
