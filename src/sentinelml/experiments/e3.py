"""E3 — unseen attacks: leave one attack family out (binary detection).

Requires the scientific stack. For each attack family, train with that family
removed and check whether the detector still flags it. A **control** model trained on
every family is scored on the same flows, which separates "missed because it was never
seen" from "missed because it is hard".

Alert thresholds use benign validation flows only, so nothing about the held-out
family leaks into them. Recall is reported at three operating points: the model's own
cut-off (what it does out of the box), and the thresholds giving 0.1 % and 1 % false
positives.

Two properties of CICIDS2017 shape how to read the results:

* All families were launched from the same few attacker machines, so a detector can
  flag an unseen family by recognising the *machine*. The ``features`` argument exists
  to test that by leaving out features that fingerprint a host.
* Our labels count failed attempts as attacks (decision D10). The dataset's authors
  mark flows in which the attacker sent no payload as "Attempted", and those dominate
  some families. Recall is therefore also reported on the flows that did carry a
  payload, and :func:`apply_attempt_policy` can drop or relabel the empty ones.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass

import numpy as np

from sentinelml.data.table import FlowTable
from sentinelml.models.dataset import BENIGN, to_family
from sentinelml.models.scoring import (
    OPERATING_POINTS,
    ScoringModel,
    binary_labels,
    budget_thresholds,
    operating_thresholds,
    recall_at,
    roc_auc,
)

HEADLINE = "1% FPR"
PAYLOAD_FEATURE = "Total Length of Fwd Packet"
ATTEMPT_POLICIES = ("attack", "drop", "benign")

Builder = Callable[[], ScoringModel]


@dataclass(frozen=True)
class Detection:
    """How well one set of attack flows stands out from the benign test flows."""

    n: int
    recall: dict[str, float]  # by operating point
    budget_recall: float  # average over scoring.BUDGETS (0.01 % to 1 % false alarms)
    auc: float


@dataclass(frozen=True)
class UnseenResult:
    """One (model, held-out family) cell."""

    model: str
    family: str
    seen: Detection | None  # control model on the family's test flows
    unseen: Detection | None  # held-out model on those same flows
    unseen_all: Detection  # held-out model on every flow of the family
    unseen_payload: Detection | None  # ... that carried an attacker payload
    benign_fpr: dict[str, float]  # held-out model on benign test flows
    recall_by_label: dict[str, float]  # held-out model at HEADLINE, every flow

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def family_labels(y: np.ndarray) -> np.ndarray:
    """Canonical labels to coarse families. An unmapped label raises ``KeyError``."""
    names, inverse = np.unique(y, return_inverse=True)
    return np.array(to_family(names.tolist()))[inverse]


def apply_attempt_policy(table: FlowTable, policy: str) -> FlowTable:
    """Treat attack flows in which the attacker sent no payload as ``policy`` says.

    ``attack`` leaves them as they are (decision D10), ``drop`` removes them and
    ``benign`` relabels them, which is what the dataset's authors recommend.

    The rule is the authors' "Attempted, category 0". Port scans are exempt, because a
    scan probe is empty by design and the authors do not mark them. Their other
    "Attempted" categories need columns the materialised data does not have.
    """
    if policy not in ATTEMPT_POLICIES:
        raise ValueError(f"policy must be one of {ATTEMPT_POLICIES}, got {policy!r}")
    if policy == "attack":
        return table
    empty = table.X[:, table.feature_names.index(PAYLOAD_FEATURE)] == 0
    failed = empty & ~np.isin(family_labels(table.y), [BENIGN, "PortScan"])
    if policy == "drop":
        return table.rows(~failed)
    return FlowTable(table.feature_names, table.X, np.where(failed, BENIGN, table.y))


class _Detector:
    """A fitted model with its thresholds and its benign test scores."""

    def __init__(self, model: ScoringModel, tables: Mapping[str, FlowTable]) -> None:
        val, test = tables["val"], tables["test"]
        self.model = model
        self.thresholds = operating_thresholds(model, val.X, val.y)
        self.budget_thresholds = budget_thresholds(model.attack_scores(val.X[val.y == BENIGN]))
        self.benign = model.attack_scores(test.X[test.y == BENIGN])
        self.benign_fpr = self._rates(self.benign)

    def _rates(self, scores: np.ndarray) -> dict[str, float]:
        return {name: float((scores > t).mean()) for name, t in self.thresholds.items()}

    def detect(self, scores: np.ndarray) -> Detection | None:
        if len(scores) == 0:
            return None
        return Detection(
            n=len(scores),
            recall=self._rates(scores),
            budget_recall=float(recall_at(self.budget_thresholds, scores).mean()),
            auc=roc_auc(scores, self.benign),
        )


class _Experiment:
    """Tables, family labels and per-family evaluation flows, shared by both runs."""

    def __init__(
        self,
        splits: Mapping[str, FlowTable],
        features: list[str] | None,
        fit_rows: np.ndarray | None,
    ) -> None:
        names = features or splits["train"].feature_names
        self.tables = {split: table.select(names) for split, table in splits.items()}
        self.family = {split: family_labels(table.y) for split, table in splits.items()}
        # Always from the full table: the payload column may be ablated from training.
        column = splits["train"].feature_names.index(PAYLOAD_FEATURE)
        self.has_payload = {split: t.X[:, column] > 0 for split, t in splits.items()}
        self.fit_rows = np.ones(len(splits["train"].y), bool) if fit_rows is None else fit_rows
        present = {f for labels in self.family.values() for f in np.unique(labels).tolist()}
        self.families = sorted(present - {BENIGN})
        if len(self.families) < 2:
            raise ValueError("leaving a family out needs at least two attack families")

    def fit(self, build: Builder, rows: np.ndarray) -> _Detector:
        train = self.tables["train"]
        rows = rows & self.fit_rows
        model = build()
        model.fit(train.X[rows], binary_labels(train.y[rows]))
        return _Detector(model, self.tables)

    def flows(self, family: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Every flow of a family (X, label, has_payload), test flows first."""
        order = ("test", "train", "val")
        mask = {s: self.family[s] == family for s in order}
        return (
            np.concatenate([self.tables[s].X[mask[s]] for s in order]),
            np.concatenate([self.tables[s].y[mask[s]] for s in order]),
            np.concatenate([self.has_payload[s][mask[s]] for s in order]),
            int(mask["test"].sum()),
        )


def run_unseen(
    splits: Mapping[str, FlowTable],
    models: Mapping[str, Builder],
    *,
    features: list[str] | None = None,
    families: Collection[str] | None = None,
    fit_rows: np.ndarray | None = None,
    log: Callable[[str], None] = lambda _: None,
) -> list[UnseenResult]:
    """Hold out each attack family (or just ``families``) in turn, for every model.

    A model whose ``uses_attack_labels`` is false never learns from attacks, so every
    family is already unseen to it and it is fitted once. ``fit_rows`` restricts which training
    rows are used for fitting (to measure stability), not which flows are scored.
    """
    data = _Experiment(splits, features, fit_rows)
    unknown = set(families or ()) - set(data.families)
    if unknown:
        raise ValueError(f"no such attack family: {sorted(unknown)}")
    held_out_families = [f for f in data.families if families is None or f in families]
    results = []
    for name, build in models.items():
        control = data.fit(build, np.ones(len(data.fit_rows), bool))
        log(f"{name}: control fitted")
        for family in held_out_families:
            held_out = control
            if control.model.uses_attack_labels:
                held_out = data.fit(build, data.family["train"] != family)
            X, labels, payload, n_test = data.flows(family)
            scores = held_out.model.attack_scores(X)
            flagged = scores > held_out.thresholds[HEADLINE]
            everything = held_out.detect(scores)
            assert everything is not None  # a listed family has at least one flow
            results.append(
                UnseenResult(
                    model=name,
                    family=family,
                    seen=control.detect(control.model.attack_scores(X[:n_test]))
                    if n_test
                    else None,
                    unseen=held_out.detect(scores[:n_test]),
                    unseen_all=everything,
                    unseen_payload=held_out.detect(scores[payload]),
                    benign_fpr=held_out.benign_fpr,
                    recall_by_label={
                        str(c): float(flagged[labels == c].mean()) for c in np.unique(labels)
                    },
                )
            )
            log(f"{name}: held out {family}")
    return results


def run_pairs(
    splits: Mapping[str, FlowTable],
    build: Builder,
    *,
    features: list[str] | None = None,
    log: Callable[[str], None] = lambda _: None,
) -> dict[str, dict[str, float]]:
    """Train on benign plus **one** family; recall on every family at 1 % FPR.

    Shows which known attack makes which unknown one detectable. Returned as
    ``matrix[trained_on][tested_on]``. The diagonal uses test flows only, because the
    model has seen the others.
    """
    data = _Experiment(splits, features, None)
    matrix: dict[str, dict[str, float]] = {}
    for known in data.families:
        labels = data.family["train"]
        if not (labels == known).any():
            continue
        detector = data.fit(build, (labels == BENIGN) | (labels == known))
        row = {}
        for family in data.families:
            X, _, _, n_test = data.flows(family)
            result = detector.detect(
                detector.model.attack_scores(X[:n_test] if family == known else X)
                if n_test or family != known
                else np.empty(0)
            )
            if result is not None:
                row[family] = result.recall[HEADLINE]
        matrix[known] = row
        log(f"trained on {known} only")
    return matrix


def format_results(results: list[UnseenResult]) -> str:
    """One block per model: seen vs never-seen recall for each family."""

    def cells(d: Detection | None) -> str:
        if d is None:
            return f"{'-':>9}" * len(OPERATING_POINTS)
        return "".join(f"{d.recall[p]:>9.3f}" for p in OPERATING_POINTS)

    points = "".join(f"{p:>9}" for p in OPERATING_POINTS)
    lines = []
    for model in dict.fromkeys(r.model for r in results):
        rows = [r for r in results if r.model == model]
        lines += [
            f"{model}   (realised benign FPR at {HEADLINE}: "
            f"{min(r.benign_fpr[HEADLINE] for r in rows):.4f}"
            f"-{max(r.benign_fpr[HEADLINE] for r in rows):.4f})",
            f"{'':14}{'':>7} |{'trained on it':^27} |{'never seen it':^27}{'':>7} |"
            f"{'never seen, all flows':^23} |{'... with payload':^16}",
            f"{'family':14}{'test':>7} |{points} |{points}{'AUC':>7} |"
            f"{'flows':>9}{HEADLINE:>9}{'':>5} |{'flows':>8}{'1% FPR':>8}",
            "-" * 128,
        ]
        for r in rows:
            auc = f"{r.unseen.auc:>7.3f}" if r.unseen else f"{'-':>7}"
            payload = (
                f"{r.unseen_payload.n:>8}{r.unseen_payload.recall[HEADLINE]:>8.3f}"
                if r.unseen_payload
                else f"{0:>8}{'-':>8}"
            )
            lines.append(
                f"{r.family:14}{r.unseen.n if r.unseen else 0:>7} |{cells(r.seen)} |"
                f"{cells(r.unseen)}{auc} |{r.unseen_all.n:>9}"
                f"{r.unseen_all.recall[HEADLINE]:>9.3f}{'':>5} |{payload}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def format_pairs(matrix: Mapping[str, Mapping[str, float]]) -> str:
    """Rows: the one family trained on. Columns: the family being detected."""
    families = sorted({f for row in matrix.values() for f in row} | set(matrix))
    lines = [
        f"recall at {HEADLINE}, trained on benign + one family (rows), tested on (columns)",
        f"{'':14}" + "".join(f"{f[:11]:>13}" for f in families),
    ]
    for known in families:
        if known in matrix:
            cells = (matrix[known].get(f) for f in families)
            lines.append(
                f"{known:14}" + "".join(f"{'-' if c is None else f'{c:.3f}':>13}" for c in cells)
            )
    return "\n".join(lines)
