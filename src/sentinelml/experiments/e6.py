"""E6 — feature ablations: does the detector lean on features that identify the testbed?

Requires the scientific stack. Some features can give an attack away without describing
it: the destination port, because each attack had its own target service; features that
fingerprint a machine, because all attacks came from a few hosts; and TCP resets, which say
that a connection failed. XGBoost is trained without them, and on nothing but them.

Dropping features needs care here. Duplicates were removed with every feature present
(decision D11), and port-scan probes differ only by port. Without the port, 95 % of the
test scans are exact copies of training rows, so a good score could be memory. Every
variant is therefore also scored on the *new* flows only: test rows that are not in the
training split even when all three groups are ignored, the same rows for all variants.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from sentinelml.data.table import FlowTable, row_keys
from sentinelml.experiments.e3 import family_labels
from sentinelml.models.dataset import BENIGN
from sentinelml.models.scoring import ScoringModel, binary_labels, operating_thresholds

PORT = ("Dst Port",)
# Starting window sizes and the smallest header depend on the operating system.
TCP_STACK = ("FWD Init Win Bytes", "Bwd Init Win Bytes", "Fwd Seg Size Min")
# The group E3 and E5 leave out. The two header lengths are sums over all packets of a flow,
# so they also measure its size.
FINGERPRINTS = (*TCP_STACK, "Fwd Header Length", "Bwd Header Length")
RESETS = ("Fwd RST Flags", "Bwd RST Flags", "RST Flag Count")
BASELINE = "all features"
STRICTEST = "without all three"


def variants(names: Sequence[str]) -> dict[str, list[str]]:
    """Features each variant trains on, in table order."""
    groups = {
        BASELINE: (),
        "without port": PORT,
        "without fingerprints": FINGERPRINTS,
        "without port + fingerprints": (*PORT, *FINGERPRINTS),
        "without resets": RESETS,
        STRICTEST: (*PORT, *FINGERPRINTS, *RESETS),
        "only port": PORT,
        "only port + fingerprints": (*PORT, *FINGERPRINTS),
        "only port + TCP stack": (*PORT, *TCP_STACK),
    }
    missing = set(groups[STRICTEST]) - set(names)
    if missing:
        raise KeyError(f"features not in table: {sorted(missing)}")
    return {
        variant: [n for n in names if (n in group) == variant.startswith("only")]
        for variant, group in groups.items()
    }


def new_flows(train: FlowTable, test: FlowTable, features: list[str]) -> np.ndarray:
    """Test rows whose values for ``features`` occur nowhere in the training split."""
    known = row_keys(train.select(features).X)
    return ~np.isin(row_keys(test.select(features).X), known)


@dataclass(frozen=True)
class Scores:
    """One model on one set of test flows."""

    attacks: int
    benign: int
    missed: int  # at the model's own cut-off, like false_alarms and family_recall
    false_alarms: int
    pr_auc: float
    recall: dict[str, float]  # by operating point
    family_recall: dict[str, float]


@dataclass(frozen=True)
class Ablation:
    variant: str
    n_features: int
    all_flows: Scores
    new_flows: Scores
    gain_share: dict[str, float]  # of the total loss reduction, by feature

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _scores(scores: np.ndarray, family: np.ndarray, thresholds: Mapping[str, float]) -> Scores:
    from sklearn.metrics import average_precision_score

    is_attack = family != BENIGN
    flagged = scores > thresholds["default"]
    return Scores(
        attacks=int(is_attack.sum()),
        benign=int((~is_attack).sum()),
        missed=int((is_attack & ~flagged).sum()),
        false_alarms=int((flagged & ~is_attack).sum()),
        pr_auc=float(average_precision_score(is_attack, scores)),
        recall={p: float((scores[is_attack] > t).mean()) for p, t in thresholds.items()},
        family_recall={
            str(f): float(flagged[family == f].mean()) for f in np.unique(family[is_attack])
        },
    )


def _gain_share(model: ScoringModel, features: list[str]) -> dict[str, float]:
    if not hasattr(model, "booster"):
        return {}
    gain = model.booster().get_score(importance_type="total_gain")  # keys are f0, f1, ...
    total = sum(gain.values()) or 1.0  # no splits at all if the features say nothing
    return {name: gain.get(f"f{i}", 0.0) / total for i, name in enumerate(features)}


def run_ablation(
    splits: Mapping[str, FlowTable],
    build: Callable[[], ScoringModel],
    variant: str,
    is_new: np.ndarray,
    *,
    fit_rows: np.ndarray | None = None,
) -> Ablation:
    """Fit one variant and score it on every test flow and on the ``is_new`` ones."""
    features = variants(splits["train"].feature_names)[variant]
    train = splits["train"] if fit_rows is None else splits["train"].rows(fit_rows)
    train = train.select(features)
    val, test = splits["val"].select(features), splits["test"].select(features)
    model = build()
    model.fit(train.X, binary_labels(train.y))
    thresholds = operating_thresholds(model, val.X, val.y)
    scores, family = model.attack_scores(test.X), family_labels(test.y)
    return Ablation(
        variant=variant,
        n_features=len(features),
        all_flows=_scores(scores, family, thresholds),
        new_flows=_scores(scores[is_new], family[is_new], thresholds),
        gain_share=_gain_share(model, features),
    )
