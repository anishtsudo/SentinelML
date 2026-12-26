"""Tests for E1 on attack scores."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from sentinelml.data.table import FlowTable  # noqa: E402
from sentinelml.experiments.e1_scores import format_scores, score_models  # noqa: E402
from sentinelml.models.scoring import operating_thresholds  # noqa: E402


class FirstFeature:
    """Scores by the first feature; remembers what it was trained on."""

    default_threshold = 5.0
    uses_attack_labels = True
    trained_on: tuple[int, list[str]] | None = None

    def fit(self, X, y):
        type(self).trained_on = (len(X), sorted(set(y.tolist())))

    def attack_scores(self, X):
        return np.asarray(X)[:, 0]


def _table(benign: list[float], attacks: list[float]) -> FlowTable:
    X = np.array([*benign, *attacks], dtype=np.float32)[:, None]
    return FlowTable(["score"], X, np.array(["Benign"] * len(benign) + ["DDoS"] * len(attacks)))


def _splits() -> dict[str, FlowTable]:
    return {
        "train": _table([0.0, 1.0], [9.0]),
        # 1,000 quiet flows scoring 0..0.999 and 2 noisy ones. The attack must be ignored.
        "val": _table([i / 1000 for i in range(998)] + [3.0, 4.0], [100.0]),
        "test": _table([0.5, 0.5, 2.0, 6.0], [0.5, 2.0, 3.5, 7.0]),
    }


def test_thresholds_use_benign_rows_only():
    val = _splits()["val"]
    thresholds = operating_thresholds(FirstFeature(), val.X, val.y)
    assert thresholds["default"] == 5.0
    assert thresholds["0.1% FPR"] == 3.0  # one benign flow (4.0) stays above it
    assert thresholds["1% FPR"] == pytest.approx(0.989)  # ten stay above it


def test_scores_are_measured_on_test_with_thresholds_from_validation():
    (result,) = score_models(_splits(), {"first": FirstFeature}, seed=3)
    assert FirstFeature.trained_on == (3, ["attack", "benign"])
    assert (result.model, result.seed) == ("first", 3)
    assert result.recall == {"default": 0.25, "0.1% FPR": 0.5, "1% FPR": 0.75}
    assert result.benign_fpr == {"default": 0.25, "0.1% FPR": 0.25, "1% FPR": 0.5}
    # Default cut-off: 1 attack caught, 3 missed, 1 false alarm, 3 benign flows left alone.
    f1_attack, f1_benign = 2 * 1 / (2 * 1 + 1 + 3), 2 * 3 / (2 * 3 + 3 + 1)
    assert result.macro_f1 == pytest.approx((f1_attack + f1_benign) / 2)
    assert 0 < result.pr_auc < 1
    assert result.fit_seconds >= 0 and result.score_seconds >= 0


def test_format_shows_the_range_only_for_repeated_models():
    once = score_models(_splits(), {"once": FirstFeature})
    twice = [
        r for seed in (0, 1) for r in score_models(_splits(), {"twice": FirstFeature}, seed=seed)
    ]
    lines = format_scores(once + twice).splitlines()
    assert [line.split()[0] for line in lines[2:]] == ["once", "twice", "lowest", "highest"]
