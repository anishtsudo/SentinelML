"""Tests for the neural network in the model zoo (needs the scientific stack)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from sentinelml.models.zoo import MLP, detection_panel  # noqa: E402

SMALL = {"hidden": (8,), "batch_size": 32}


def _flows(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Heavy-tailed features, like flow statistics; the label depends on two of them."""
    X = np.random.default_rng(seed).lognormal(sigma=3.0, size=(n, 4)).astype(np.float32)
    return X, np.where(X[:, 0] > X[:, 1], "attack", "benign")


def test_scores_are_the_networks_own_log_odds() -> None:
    X, y = _flows()
    model = MLP(epochs=5, **SMALL).fit(X, y)
    benign = model._net.predict_proba(model._standardised(model._logged(X)))[:, 1]
    expected = np.log(1 - benign.astype(np.float64)) - np.log(benign.astype(np.float64))
    assert model.attack_scores(X) == pytest.approx(expected, abs=1e-3)


def test_observing_epoch_n_equals_training_for_n_epochs() -> None:
    """tune_mlp.py reads every epoch count off one long run, so this must hold."""
    X, y = _flows()
    seen = {}
    long = MLP(epochs=6, **SMALL)
    long.fit(X, y, after_epoch=lambda n: seen.update({n: long.attack_scores(X)}))
    assert list(seen) == [1, 2, 3, 4, 5, 6]
    for n in (1, 4):
        assert (MLP(epochs=n, **SMALL).fit(X, y).attack_scores(X) == seen[n]).all()


def test_every_epoch_sees_the_rows_in_a_new_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: an integer seed restarts on every partial_fit call, repeating one order."""
    from sklearn.neural_network import _multilayer_perceptron as internals

    orders = []
    shuffle = internals.shuffle

    def recording_shuffle(*args, **kwargs):
        orders.append(shuffle(*args, **kwargs))
        return orders[-1]

    monkeypatch.setattr(internals, "shuffle", recording_shuffle)
    MLP(epochs=5, **SMALL).fit(*_flows())
    assert len(orders) == 5
    assert len({order.tobytes() for order in orders}) == 5


def test_only_the_seed_makes_runs_differ() -> None:
    X, y = _flows()
    first, again, other = (
        MLP(epochs=3, random_state=seed, **SMALL).fit(X, y).attack_scores(X) for seed in (0, 0, 1)
    )
    assert (first == again).all()
    assert (first != other).any()
    built = [detection_panel(seed)["mlp"]() for seed in (0, 7)]
    assert [m.random_state for m in built] == [0, 7]


def test_panel_can_override_the_networks_settings() -> None:
    model = detection_panel(3, {"hidden": [8], "log_inputs": True})["mlp"]()
    assert (model.random_state, model.hidden, model.log_inputs) == (3, [8], True)
    assert model.epochs == MLP().epochs


def test_awkward_values_give_finite_scores() -> None:
    X, y = _flows()
    X[:, 3] = 7.0  # constant column
    model = MLP(epochs=5, **SMALL).fit(X, y)
    typical = np.median(X, axis=0)
    rows = np.tile(typical, (4, 1))
    rows[0, 0], rows[1, 0], rows[2, 1] = np.nan, np.inf, -1e30
    assert np.isfinite(model.attack_scores(rows)).all()
    # Infinity counts as missing, as in the other models (decisions D16).
    assert model.attack_scores(rows)[0] == model.attack_scores(rows)[1]


def test_extreme_values_cannot_push_a_score_without_limit() -> None:
    X, y = _flows()
    model = MLP(epochs=5, **SMALL).fit(X, y)
    rows = np.tile(np.median(X, axis=0), (2, 1))
    rows[:, 0] = 1e30, 1e38  # both far beyond the clip
    scores = model.attack_scores(rows)
    assert scores[0] == scores[1]


def test_log_inputs_keep_the_sign() -> None:
    logged = MLP(log_inputs=True)._logged([[-100.0, 0.0, 100.0]])[0]
    assert logged[0] == -logged[2] < 0
    assert logged[1] == 0


def test_multiclass_predicts_but_has_no_attack_score() -> None:
    X, _ = _flows()
    y = np.array(["DoS", "Benign", "Bot"])[np.digitize(X[:, 0], [0.2, 5.0])]
    model = MLP(epochs=60, learning_rate=1e-2, log_inputs=True, **SMALL).fit(X, y)
    predicted = np.array(model.predict(X))
    assert (predicted == y).mean() > 0.9
    own = model._net.predict(model._standardised(model._logged(X)))
    assert (predicted == model._classes[own]).all()
    with pytest.raises(ValueError, match="binary"):
        model.attack_scores(X)
