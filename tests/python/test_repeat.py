"""Tests for running parts of an experiment in parallel processes."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from sentinelml.experiments.repeat import run_all  # noqa: E402
from sentinelml.models.zoo import MLP  # noqa: E402


def _threads_and_scores(seed: int) -> tuple[int, list[float]]:
    from threadpoolctl import threadpool_info

    X = np.random.default_rng(0).normal(size=(200, 4))
    y = np.where(X[:, 0] > 0, "attack", "benign")
    model = MLP(hidden=(8,), epochs=3, random_state=seed).fit(X, y)
    return max(pool["num_threads"] for pool in threadpool_info()), model.attack_scores(X).tolist()


def test_parallel_runs_are_single_threaded_and_give_the_same_results_in_order():
    serial = run_all(_threads_and_scores, range(3))
    parallel = run_all(_threads_and_scores, range(3), jobs=2)
    assert [threads for threads, _ in parallel] == [1, 1, 1]
    for (_, expected), (_, scores) in zip(serial, parallel, strict=True):
        assert scores == pytest.approx(expected, rel=1e-5)
    assert parallel[0][1] != parallel[1][1]  # different seeds
