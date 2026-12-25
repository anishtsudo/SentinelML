"""E1 — binary benign-vs-attack detection experiment (standard library only).

Loads a materialised split directory, collapses the canonical multiclass labels
to ``benign`` / ``attack`` (:func:`sentinelml.models.dataset.to_binary`), fits a
panel of models on the train split and scores each on an evaluation split with
the shared :mod:`sentinelml.models.metrics` harness.

The panel is the two reference floors plus the learned model:

* :class:`~sentinelml.models.baseline.MostFrequentClassifier` — the accuracy
  floor. On CICIDS2017 (~75 % benign) it scores ~0.75 accuracy while catching
  **zero** attacks, which is exactly why accuracy alone is reported as useless.
* :class:`~sentinelml.models.baseline.ConstantClassifier` (``"attack"``) — the
  recall-1 reference: catches every attack at the cost of flagging everything.
* :class:`~sentinelml.models.linear.LogisticRegression` — the real learned
  model; the one whose macro-F1 and attack recall actually mean something.

``core`` logic (:func:`run_models`) takes in-memory :class:`Dataset`\\ s and is
independent of disk, so it is tested on tiny synthetic fixtures. :func:`run_e1`
is the thin disk-loading wrapper.

Performance note: :class:`LogisticRegression` here is pure-Python full-batch
gradient descent. It is fine on the fixtures and on down-sampled data, but on the
full ~1.3M-row train split it is slow — ``--iters`` / ``--max-train-rows`` keep
it tractable until the scikit-learn models (and the scientific stack) land.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sentinelml.models.baseline import Classifier, ConstantClassifier, MostFrequentClassifier
from sentinelml.models.dataset import ATTACK, BENIGN, BENIGN_BINARY, Dataset, load_split, to_binary
from sentinelml.models.linear import LogisticRegression
from sentinelml.models.metrics import ClassificationReport, classification_report

# Fixed label order so the confusion matrix / report columns are stable across
# models and runs: attack is the positive (detection) class.
BINARY_LABELS: tuple[str, str] = (ATTACK, BENIGN_BINARY)


@dataclass(frozen=True)
class ModelResult:
    """One model's evaluation on the binary detection task."""

    name: str
    report: ClassificationReport

    @property
    def attack_recall(self) -> float:
        """Recall on the ``attack`` class — the detection rate that matters."""
        for c in self.report.per_class:
            if c.label == ATTACK:
                return c.recall
        return 0.0

    @property
    def attack_precision(self) -> float:
        for c in self.report.per_class:
            if c.label == ATTACK:
                return c.precision
        return 0.0


@dataclass(frozen=True)
class E1Report:
    """All model results for one E1 run, plus the split sizes they came from."""

    results: list[ModelResult]
    n_train: int
    n_eval: int
    eval_split: str

    def to_dict(self) -> dict[str, object]:
        return {
            "experiment": "E1",
            "task": "binary benign-vs-attack",
            "n_train": self.n_train,
            "n_eval": self.n_eval,
            "eval_split": self.eval_split,
            "labels": list(BINARY_LABELS),
            "models": {
                r.name: {
                    "accuracy": r.report.accuracy,
                    "macro_f1": r.report.macro_f1,
                    "attack_recall": r.attack_recall,
                    "attack_precision": r.attack_precision,
                    "report": r.report.to_dict(),
                }
                for r in self.results
            },
        }


def default_models(*, learning_rate: float, iters: int, l2: float) -> list[tuple[str, Classifier]]:
    """The standard E1 panel: majority floor, recall-1 reference, logistic regression."""
    return [
        ("most_frequent", MostFrequentClassifier()),
        ("always_attack", ConstantClassifier(ATTACK)),
        (
            "logistic_regression",
            LogisticRegression(learning_rate=learning_rate, n_iterations=iters, l2=l2),
        ),
    ]


def _subsample(dataset: Dataset, max_rows: int | None) -> Dataset:
    """Deterministically keep at most ``max_rows`` rows (every ``stride``-th row).

    Striding (rather than taking a prefix) keeps both classes represented even
    when the materialised split is grouped by label.
    """
    if max_rows is None or dataset.n_rows <= max_rows:
        return dataset
    stride = (dataset.n_rows + max_rows - 1) // max_rows
    idx = range(0, dataset.n_rows, stride)
    return Dataset(
        feature_names=dataset.feature_names,
        X=[dataset.X[i] for i in idx],
        y=[dataset.y[i] for i in idx],
    )


def run_models(
    train: Dataset,
    evaluate: Dataset,
    models: Sequence[tuple[str, Classifier]],
    *,
    benign: str = BENIGN,
    eval_split: str = "test",
) -> E1Report:
    """Fit each model on ``train`` and score it on ``evaluate`` (binary labels).

    Disk-independent core of the experiment: operates on in-memory
    :class:`Dataset`\\ s so it can be exercised on synthetic fixtures.
    """
    y_train: list[Hashable] = list(to_binary(train.y, benign))
    y_eval: list[Hashable] = list(to_binary(evaluate.y, benign))
    results: list[ModelResult] = []
    for name, model in models:
        model.fit(train.X, y_train)
        preds = model.predict(evaluate.X)
        report = classification_report(y_eval, preds, labels=list(BINARY_LABELS))
        results.append(ModelResult(name=name, report=report))
    return E1Report(
        results=results,
        n_train=train.n_rows,
        n_eval=evaluate.n_rows,
        eval_split=eval_split,
    )


def run_e1(
    out_dir: str | Path,
    *,
    eval_split: str = "test",
    benign: str = BENIGN,
    learning_rate: float = 0.1,
    iters: int = 500,
    l2: float = 0.0,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
) -> E1Report:
    """Load splits from a materialisation directory and run the E1 panel."""
    train = _subsample(load_split(out_dir, "train"), max_train_rows)
    evaluate = _subsample(load_split(out_dir, eval_split), max_eval_rows)
    models = default_models(learning_rate=learning_rate, iters=iters, l2=l2)
    return run_models(train, evaluate, models, benign=benign, eval_split=eval_split)


def format_report(report: E1Report) -> str:
    """Render an E1 report as a plain-text table (stdout-friendly)."""
    lines = [
        f"E1  binary benign-vs-attack   train={report.n_train}  "
        f"{report.eval_split}={report.n_eval}",
        "",
        f"{'model':<22}{'accuracy':>10}{'macro_f1':>10}{'atk_recall':>12}{'atk_prec':>10}",
        "-" * 64,
    ]
    for r in report.results:
        lines.append(
            f"{r.name:<22}{r.report.accuracy:>10.4f}{r.report.macro_f1:>10.4f}"
            f"{r.attack_recall:>12.4f}{r.attack_precision:>10.4f}"
        )
    lines.append("")
    lines.append(
        "note: accuracy alone is misleading on imbalanced data — most_frequent "
        "scores high accuracy\n      while catching zero attacks (attack recall 0). "
        "macro_f1 and attack recall are the real signal."
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sentinelml.experiments.e1",
        description="E1: binary benign-vs-attack detection on a materialised split directory.",
    )
    parser.add_argument("out_dir", help="materialisation output directory (from stage 3)")
    parser.add_argument(
        "--eval-split",
        default="test",
        help="split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--benign",
        default=BENIGN,
        help=f"canonical benign label to treat as negative (default: {BENIGN!r})",
    )
    parser.add_argument("--lr", type=float, default=0.1, help="logistic-regression learning rate")
    parser.add_argument("--iters", type=int, default=500, help="gradient-descent iterations")
    parser.add_argument("--l2", type=float, default=0.0, help="L2 penalty strength")
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="cap training rows (deterministic stride subsample) to keep pure-Python GD tractable",
    )
    parser.add_argument(
        "--max-eval-rows", type=int, default=None, help="cap evaluation rows the same way"
    )
    parser.add_argument(
        "--json", dest="json_out", default=None, help="also write the full report as JSON here"
    )
    args = parser.parse_args(argv)

    report = run_e1(
        args.out_dir,
        eval_split=args.eval_split,
        benign=args.benign,
        learning_rate=args.lr,
        iters=args.iters,
        l2=args.l2,
        max_train_rows=args.max_train_rows,
        max_eval_rows=args.max_eval_rows,
    )
    print(format_report(report))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
