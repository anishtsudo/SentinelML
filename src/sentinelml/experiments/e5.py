"""E5 — cross-dataset generalisation: CICIDS2017 vs UNSW-NB15 (binary detection).

Requires the scientific stack. Trains the same model on each network (and on both
pooled) and scores every version on the same two test sets, so "trained elsewhere"
is always compared with "trained at home" on identical rows.

Two kinds of number are reported, and the difference between them matters:

* **Deployed**: the alert threshold is the one giving 1 % false positives on the
  *training* network's validation split. This is all an operator would have.
* **Ranking** (ROC-AUC, PR-AUC, best recall at 1 % false positives): threshold-free
  or tuned on the target's own labels. If these are good while the deployed numbers
  are bad, recalibration would fix it. If they are bad too, it would not.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

import numpy as np

from sentinelml.data.unsw import FlowTable
from sentinelml.models.dataset import ATTACK, BENIGN, BENIGN_BINARY

TARGET_FPR = 0.01


@dataclass(frozen=True)
class CrossResult:
    """One (model, training source, test network) cell."""

    model: str
    trained_on: str
    tested_on: str
    n_test: int
    attack_share: float
    roc_auc: float
    roc_auc_ci: tuple[float, float]
    pr_auc: float
    recall_at_1pct_fpr: float
    deployed_threshold: float
    deployed_recall: float
    deployed_fpr: float
    recall_by_class: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def binary_labels(y: np.ndarray) -> np.ndarray:
    return np.where(y == BENIGN, BENIGN_BINARY, ATTACK)


def threshold_at_fpr(benign_scores: np.ndarray, fpr: float = TARGET_FPR) -> float:
    """Lowest threshold t such that at most ``fpr`` of benign scores are > t."""
    ordered = np.sort(benign_scores)[::-1]
    return float(ordered[min(int(fpr * len(ordered)), len(ordered) - 1)])


def roc_auc_interval(
    scores: np.ndarray, is_attack: np.ndarray, *, n_boot: int = 200, seed: int = 0
) -> tuple[float, tuple[float, float]]:
    """ROC-AUC (ties count half) with a 95 % Poisson-bootstrap interval over rows.

    The interval covers sampling of flows only. It says nothing about how results
    would vary across other networks, which is the larger uncertainty here.
    """
    _, group = np.unique(scores, return_inverse=True)
    n_groups = int(group.max()) + 1

    def auc(weights: np.ndarray) -> float:
        pos = np.bincount(group, weights=weights * is_attack, minlength=n_groups)
        neg = np.bincount(group, weights=weights * ~is_attack, minlength=n_groups)
        below = np.cumsum(neg) - neg
        return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))

    rng = np.random.default_rng(seed)
    draws = [auc(rng.poisson(1.0, len(scores)).astype(float)) for _ in range(n_boot)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return auc(np.ones(len(scores))), (float(low), float(high))


def evaluate(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    *,
    model: str,
    trained_on: str,
    tested_on: str,
    n_boot: int = 200,
) -> CrossResult:
    """Score one model on one test network. ``labels`` are the multiclass labels."""
    from sklearn.metrics import average_precision_score

    is_attack = labels != BENIGN
    auc, interval = roc_auc_interval(scores, is_attack, n_boot=n_boot)
    best_threshold = threshold_at_fpr(scores[~is_attack])
    flagged = scores > threshold
    return CrossResult(
        model=model,
        trained_on=trained_on,
        tested_on=tested_on,
        n_test=len(scores),
        attack_share=float(is_attack.mean()),
        roc_auc=auc,
        roc_auc_ci=interval,
        pr_auc=float(average_precision_score(is_attack, scores)),
        recall_at_1pct_fpr=float((scores[is_attack] > best_threshold).mean()),
        deployed_threshold=threshold,
        deployed_recall=float(flagged[is_attack].mean()),
        deployed_fpr=float(flagged[~is_attack].mean()),
        recall_by_class={
            str(c): float(flagged[labels == c].mean()) for c in np.unique(labels) if c != BENIGN
        },
    )


def pool(a: FlowTable, b: FlowTable) -> FlowTable:
    if a.feature_names != b.feature_names:
        raise ValueError("cannot pool tables with different features")
    return FlowTable(a.feature_names, np.concatenate([a.X, b.X]), np.concatenate([a.y, b.y]))


def run_cross(
    networks: Mapping[str, Mapping[str, FlowTable]],
    models: Mapping[str, Callable[[], object]],
    *,
    n_boot: int = 200,
    log: Callable[[str], None] = lambda _: None,
) -> list[CrossResult]:
    """Fit every model on each network and on both pooled; test on each network.

    ``networks`` maps a name to its ``train``/``val``/``test`` tables. Models need
    ``fit(X, y)`` and ``attack_scores(X)`` (higher means more likely an attack).
    """
    (name_a, a), (name_b, b) = networks.items()
    sources = {name_a: a, name_b: b, "both": {s: pool(a[s], b[s]) for s in ("train", "val")}}
    results = []
    for model_name, build in models.items():
        for source, splits in sources.items():
            model = build()
            model.fit(splits["train"].X, binary_labels(splits["train"].y))
            val = splits["val"]
            threshold = threshold_at_fpr(model.attack_scores(val.X[val.y == BENIGN]))
            for target, target_splits in networks.items():
                test = target_splits["test"]
                results.append(
                    evaluate(
                        model.attack_scores(test.X),
                        test.y,
                        threshold,
                        model=model_name,
                        trained_on=source,
                        tested_on=target,
                        n_boot=n_boot,
                    )
                )
            log(f"done: {model_name} trained on {source}")
    return results


def format_results(results: list[CrossResult]) -> str:
    lines = [
        f"{'model':<16}{'trained on':<12}{'tested on':<12}{'ROC-AUC':>9}{'95% CI':>17}"
        f"{'PR-AUC':>8}{'R@1%FPR':>9}{'| deployed recall':>18}{'FPR':>8}",
        "-" * 109,
    ]
    for r in results:
        ci = f"{r.roc_auc_ci[0]:.4f}-{r.roc_auc_ci[1]:.4f}"
        lines.append(
            f"{r.model:<16}{r.trained_on:<12}{r.tested_on:<12}{r.roc_auc:>9.4f}{ci:>17}"
            f"{r.pr_auc:>8.4f}{r.recall_at_1pct_fpr:>9.4f}{r.deployed_recall:>18.4f}"
            f"{r.deployed_fpr:>8.4f}"
        )
    shares = {r.tested_on: r.attack_share for r in results}
    lines.append("")
    lines.append(
        "PR-AUC of random guessing (= attack share): "
        + ", ".join(f"{name} {share:.3f}" for name, share in shares.items())
    )
    return "\n".join(lines)
