"""E2 — coarse attack-family multiclass classification (standard library core).

Where E1 asks "benign or attack?", E2 asks "which *kind* of attack?": the
canonical CICIDS2017 labels are collapsed to coarse families
(:func:`sentinelml.models.dataset.to_family`) and the models must name the family.
This is a harder task than E1 — the rare families (Heartbleed, Infiltration) have
tiny support and are where macro-F1, which weights every class equally, actually
bites — so per-family recall is reported alongside the headline averages.

``run_models`` is the disk-independent core (synthetic-fixture testable); the
learned models themselves (scikit-learn / XGBoost) live in
:mod:`sentinelml.models.zoo` and are assembled by ``scripts/run_e2_zoo.py``, which
is why the default panel here is just the majority-class floor.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sentinelml.models.baseline import Classifier, MostFrequentClassifier
from sentinelml.models.dataset import Dataset, load_split, to_family
from sentinelml.models.metrics import ClassificationReport, classification_report

# Fixed family order so report columns are stable across models and runs. Benign
# first, then attack families alphabetically.
FAMILIES: tuple[str, ...] = (
    "Benign",
    "Bot",
    "BruteForce",
    "DDoS",
    "DoS",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "WebAttack",
)


@dataclass(frozen=True)
class ModelResult:
    """One model's evaluation on the multiclass family task."""

    name: str
    report: ClassificationReport

    def family_recall(self) -> dict[Hashable, float]:
        return {c.label: c.recall for c in self.report.per_class}


@dataclass(frozen=True)
class E2Report:
    results: list[ModelResult]
    n_train: int
    n_eval: int
    eval_split: str
    families: list[str]

    def support(self) -> dict[Hashable, int]:
        """True-instance count per family (identical across models: same y_eval)."""
        if not self.results:
            return {}
        return {c.label: c.support for c in self.results[0].report.per_class}

    def to_dict(self) -> dict[str, object]:
        return {
            "experiment": "E2",
            "task": "coarse attack-family multiclass",
            "n_train": self.n_train,
            "n_eval": self.n_eval,
            "eval_split": self.eval_split,
            "families": self.families,
            "support": {str(k): v for k, v in self.support().items()},
            "models": {
                r.name: {
                    "accuracy": r.report.accuracy,
                    "macro_f1": r.report.macro_f1,
                    "weighted_f1": r.report.average("weighted").f1,
                    "family_recall": {str(k): v for k, v in r.family_recall().items()},
                    "report": r.report.to_dict(),
                }
                for r in self.results
            },
        }


def default_models() -> list[tuple[str, Classifier]]:
    """Stdlib-only default panel: the majority-class floor (predicts Benign).

    The learned multiclass models are added by ``scripts/run_e2_zoo.py`` so this
    module stays importable without the scientific stack.
    """
    return [("most_frequent", MostFrequentClassifier())]


def run_models(
    train: Dataset,
    evaluate: Dataset,
    models: Sequence[tuple[str, Classifier]],
    *,
    families: Sequence[str] = FAMILIES,
    eval_split: str = "test",
) -> E2Report:
    """Fit each model on ``train`` and score it on ``evaluate`` (family labels)."""
    y_train: list[Hashable] = list(to_family(train.y))
    y_eval: list[Hashable] = list(to_family(evaluate.y))
    results: list[ModelResult] = []
    for name, model in models:
        model.fit(train.X, y_train)
        preds = model.predict(evaluate.X)
        report = classification_report(y_eval, preds, labels=list(families))
        results.append(ModelResult(name=name, report=report))
    return E2Report(
        results=results,
        n_train=train.n_rows,
        n_eval=evaluate.n_rows,
        eval_split=eval_split,
        families=list(families),
    )


def run_e2(
    out_dir: str | Path,
    *,
    eval_split: str = "test",
    models: Sequence[tuple[str, Classifier]] | None = None,
) -> E2Report:
    """Load splits from a materialisation directory and run the E2 panel."""
    train = load_split(out_dir, "train")
    evaluate = load_split(out_dir, eval_split)
    return run_models(
        train, evaluate, list(models) if models is not None else default_models(),
        eval_split=eval_split,
    )


def format_report(report: E2Report) -> str:
    """Render an E2 report: headline averages, then per-family recall."""
    lines = [
        f"E2  coarse-family multiclass   train={report.n_train}  "
        f"{report.eval_split}={report.n_eval}",
        f"classes: {', '.join(report.families)}",
        "",
        f"{'model':<22}{'accuracy':>10}{'macro_f1':>10}{'weighted_f1':>13}",
        "-" * 55,
    ]
    for r in report.results:
        lines.append(
            f"{r.name:<22}{r.report.accuracy:>10.4f}{r.report.macro_f1:>10.4f}"
            f"{r.report.average('weighted').f1:>13.4f}"
        )

    # Per-family recall matrix (families as rows, models as columns).
    support = report.support()
    names = [r.name for r in report.results]
    header = f"\nper-family recall (detection rate by family)\n{'family':<14}{'support':>9}"
    header += "".join(f"{n[:13]:>15}" for n in names)
    lines.append(header)
    lines.append("-" * (14 + 9 + 15 * len(names)))
    recalls = {r.name: r.family_recall() for r in report.results}
    for fam in report.families:
        row = f"{fam:<14}{support.get(fam, 0):>9}"
        row += "".join(f"{recalls[n].get(fam, 0.0):>15.4f}" for n in names)
        lines.append(row)

    lines.append(
        "\nnote: macro_f1 weights every family equally, so the rare families "
        "(Heartbleed,\n      Infiltration) dominate it — per-family recall shows "
        "where a model actually fails."
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sentinelml.experiments.e2",
        description="E2: coarse attack-family multiclass on a materialised split directory.",
    )
    parser.add_argument("out_dir", help="materialisation output directory (from stage 3)")
    parser.add_argument("--eval-split", default="test", help="split to evaluate on (default: test)")
    parser.add_argument(
        "--json", dest="json_out", default=None, help="also write the full report as JSON here"
    )
    args = parser.parse_args(argv)

    report = run_e2(args.out_dir, eval_split=args.eval_split)
    print(format_report(report))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
