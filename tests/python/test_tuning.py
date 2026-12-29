"""Tests for choosing XGBoost settings on attacks left out of training."""

from __future__ import annotations

from collections import Counter

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
xgb = pytest.importorskip("xgboost")

from sentinelml.data.table import FlowTable  # noqa: E402
from sentinelml.experiments.e3 import family_labels  # noqa: E402
from sentinelml.experiments.tuning import (  # noqa: E402
    CURRENT,
    FAMILIES,
    GRID,
    KNOWN_BUDGET,
    TREES,
    choose,
    draw_settings,
    score_pair,
    summarise,
)
from sentinelml.models.scoring import (  # noqa: E402
    BUDGETS,
    binary_labels,
    budget_thresholds,
    recall_at,
)
from sentinelml.models.zoo import XGBoost, detection_panel  # noqa: E402

LABELS = ("Bot", "FTP-Patator", "DDoS", "DoS-Hulk", "PortScan", "WebAttack-XSS")
CHEAP = {**CURRENT, "max_depth": 3}


def _table(seed: int) -> FlowTable:
    """Each family shifts its own feature a little and one shared feature a lot."""
    rng = np.random.default_rng(seed)
    y = np.array(["Benign"] * 3000 + [label for label in LABELS for _ in range(200)])
    X = rng.normal(size=(len(y), len(LABELS) + 1)).astype(np.float32)
    for i, label in enumerate(LABELS):
        X[y == label, i] += 2
        X[y == label, -1] += 2.5
    return FlowTable([f"f{i}" for i in range(X.shape[1])], X, y)


def _row(setting: int, held_out: tuple[str, str], scores: tuple[float, float], known=1.0) -> dict:
    return {
        "setting": setting,
        "trees": 200,
        "held_out": list(held_out),
        "unseen": {f: [s] * len(BUDGETS) for f, s in zip(held_out, scores, strict=True)},
        "known": {f: known for f in FAMILIES if f not in held_out},
    }


def test_drawn_settings_are_balanced_and_repeatable():
    drawn = draw_settings(24)
    assert drawn == draw_settings(24)
    assert len({tuple(s.items()) for s in drawn}) == 24
    for name, values in GRID.items():
        assert Counter(s[name] for s in drawn) == {v: 24 // len(values) for v in values}
    with pytest.raises(ValueError, match="multiple"):
        draw_settings(10)


def test_a_pair_is_scored_as_the_real_model_trained_without_it_would_be():
    train, val = _table(0), _table(1)
    setting = {**CURRENT, "max_depth": 3, "subsample": 0.5, "colsample_bynode": 0.6}
    held_out = ("Bot", "DDoS")
    rows = score_pair(train, val, [CURRENT, setting], held_out, seed=7)
    assert [(r["setting"], r["trees"]) for r in rows] == [(s, t) for s in (0, 1) for t in TREES]

    drawn = np.random.default_rng(7).random(len(train.y)) < 0.5
    kept = drawn & ~np.isin(family_labels(train.y), held_out)
    family = family_labels(val.y)
    assert BUDGETS[KNOWN_BUDGET] == pytest.approx(0.001)
    for row in rows:
        model = XGBoost(
            n_estimators=row["trees"], random_state=7, **[CURRENT, setting][row["setting"]]
        )
        scores = model.fit(train.X[kept], binary_labels(train.y[kept])).attack_scores(val.X)
        thresholds = budget_thresholds(scores[family == "Benign"])
        expected = {f: recall_at(thresholds, scores[family == f]) for f in FAMILIES}
        for f in held_out:
            assert row["unseen"][f] == pytest.approx(expected[f], abs=1e-5)
            assert 0 < np.mean(row["unseen"][f]) < 1  # otherwise the comparison proves little
        assert row["known"] == {
            f: pytest.approx(expected[f][KNOWN_BUDGET]) for f in FAMILIES if f not in held_out
        }


def test_choosing_without_a_family_ignores_its_score_and_models_that_knew_it():
    settings = [CURRENT, {**CURRENT, "max_depth": 8}]
    rows = [
        _row(0, ("Bot", "DoS"), (0.1, 0.6)),
        _row(1, ("Bot", "DoS"), (0.9, 0.5)),  # better on Bot only
        _row(0, ("DDoS", "DoS"), (0.5, 0.5)),
        _row(1, ("DDoS", "DoS"), (0.9, 0.9)),  # trained on Bot
    ]
    assert choose(summarise(rows, settings))["settings"]["max_depth"] == 8
    alone = summarise(rows, settings, without="Bot")
    assert {c["settings"]["max_depth"]: c["score"] for c in alone} == pytest.approx(
        {6: 0.6, 8: 0.5}
    )
    assert choose(alone)["settings"]["max_depth"] == 6


@pytest.mark.parametrize(
    ("cheap_score", "known", "expected_depth"),
    [
        (0.695, 1.0, 3),  # as good as the best, and cheaper
        (0.65, 1.0, 6),  # clearly worse
        (0.80, 0.99, 6),  # best on new attacks, but loses too many known ones
        (0.80, 0.996, 3),
    ],
)
def test_the_rule(cheap_score, known, expected_depth):
    pair = ("Bot", "DoS")
    rows = [_row(0, pair, (0.7, 0.7)), _row(1, pair, (cheap_score, cheap_score), known)]
    assert choose(summarise(rows, [CURRENT, CHEAP]))["settings"]["max_depth"] == expected_depth


def test_spelling_out_the_defaults_does_not_change_the_detector():
    """Results recorded before the wrapper had these parameters must still hold."""
    table = _table(2)
    plain = xgb.XGBClassifier(n_estimators=200, max_depth=6, tree_method="hist")
    plain.fit(table.X, table.y == "Benign")
    for seed in (0, 3):
        model = detection_panel(seed)["xgboost"]()
        model.fit(table.X, binary_labels(table.y))
        expected = -plain.predict(table.X, output_margin=True)
        assert (model.attack_scores(table.X) == expected).all()
    changed = detection_panel(3, xgboost={"max_depth": 2})["xgboost"]()
    assert (changed.settings["max_depth"], changed.settings["random_state"]) == (2, 3)
