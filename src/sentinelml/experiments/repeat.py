"""Run independent parts of an experiment, optionally in parallel processes."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def _single_threaded() -> None:
    """Worker set-up. Without it every worker starts one BLAS thread per core.

    Set through threadpoolctl because the environment variable that works depends on the
    BLAS build: this one (OpenMP) ignores ``OPENBLAS_NUM_THREADS``.
    """
    import sklearn  # noqa: F401  (loads the libraries that are to be limited)
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def run_all[Argument, Result](
    run: Callable[[Argument], Result], arguments: Iterable[Argument], jobs: int = 1
) -> list[Result]:
    """``[run(a) for a in arguments]``, up to ``jobs`` at a time.

    Parallel workers get one thread each, which suits the neural network. Run the tree
    models with ``jobs=1``, because they already use every core. ``run`` must be
    picklable, and timings taken inside parallel runs are not meaningful.
    """
    if jobs <= 1:
        return [run(argument) for argument in arguments]
    with ProcessPoolExecutor(
        jobs, mp_context=get_context("spawn"), initializer=_single_threaded
    ) as pool:
        return list(pool.map(run, arguments))
