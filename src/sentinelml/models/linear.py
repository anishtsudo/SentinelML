"""From-scratch binary logistic regression (standard library only).

A dependency-free reference model that plugs into the same ``fit`` / ``predict``
interface as the :mod:`.baseline` classifiers (see :class:`.baseline.Classifier`)
and is scored by the same :mod:`.metrics` harness. It exists so the detection
task (methodology E1: benign vs attack) has a real learned model that beats the
:class:`.baseline.MostFrequentClassifier` floor without installing the scientific
stack — the scikit-learn / XGBoost models come later, behind that interface too.

Design notes:

* **Binary only.** Multiclass is intentionally out of scope here — it is the job
  of the scikit-learn models. ``fit`` raises if it sees other than two classes.
* **Standardisation from train statistics.** Each feature is centred and scaled by
  the mean / population std computed on the training rows only (a zero-variance
  feature is left unscaled), and the same statistics are reused at ``predict``
  time. Without this, gradient descent on raw CICIDS2017 features (byte counts in
  the millions next to 0/1 flags) does not converge at any sane learning rate.
* **Deterministic.** Weights start at zero and there is no randomness, so a given
  ``(X, y, hyper-parameters)`` always yields the same model — important for the
  reproducibility the benchmarking phase depends on.
* **Full-batch gradient descent** with optional L2 regularisation. Small and slow
  relative to a tuned solver, but correct and easy to verify on synthetic data.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

from .baseline import FeatureRow, NotFittedError


def _sigmoid(z: float) -> float:
    """Numerically stable logistic function (no overflow for large |z|)."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    # For very negative z, exp(z) -> 0; this form avoids overflow in exp(-z).
    ez = math.exp(z)
    return ez / (1.0 + ez)


class LogisticRegression:
    """Binary logistic regression trained by full-batch gradient descent.

    Parameters
    ----------
    learning_rate:
        Step size for each gradient-descent update.
    n_iterations:
        Number of full passes over the training set.
    l2:
        L2 (ridge) penalty strength; ``0.0`` disables regularisation. The bias
        term is never penalised.

    The two training labels are ordered deterministically (sorted, falling back
    to ``repr`` order for unorderable labels); the second becomes the positive
    class (probability modelled by the sigmoid), the first the negative class.
    ``predict`` returns labels from this original space, never ``0``/``1``.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        n_iterations: int = 1000,
        l2: float = 0.0,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if n_iterations <= 0:
            raise ValueError("n_iterations must be positive")
        if l2 < 0.0:
            raise ValueError("l2 must be non-negative")
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.l2 = l2

        self.classes_: tuple[Hashable, Hashable] | None = None
        self.weights_: list[float] | None = None
        self.bias_: float = 0.0
        self._mean: list[float] = []
        self._scale: list[float] = []
        self.n_features_: int = 0

    # -- fitting -----------------------------------------------------------

    def _standardise_fit(self, X: Sequence[FeatureRow]) -> list[list[float]]:
        """Compute per-feature mean / std on X, store them, return scaled rows."""
        n = len(X)
        k = self.n_features_
        mean = [0.0] * k
        for row in X:
            for j in range(k):
                mean[j] += row[j]
        mean = [m / n for m in mean]

        var = [0.0] * k
        for row in X:
            for j in range(k):
                d = row[j] - mean[j]
                var[j] += d * d
        # Population std; a zero-variance feature gets scale 1.0 (left unscaled).
        scale = [math.sqrt(v / n) if v > 0.0 else 1.0 for v in var]

        self._mean = mean
        self._scale = scale
        return [[(row[j] - mean[j]) / scale[j] for j in range(k)] for row in X]

    def _standardise_apply(self, X: Sequence[FeatureRow]) -> list[list[float]]:
        k = self.n_features_
        return [[(row[j] - self._mean[j]) / self._scale[j] for j in range(k)] for row in X]

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> LogisticRegression:
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)} labels")
        if len(y) == 0:
            raise ValueError("cannot fit on empty data")

        classes = sorted(set(y)) if _orderable(y) else sorted(set(y), key=repr)
        if len(classes) != 2:
            raise ValueError(
                f"LogisticRegression is binary; got {len(classes)} classes: {classes!r}"
            )
        self.classes_ = (classes[0], classes[1])
        pos = classes[1]
        targets = [1.0 if label == pos else 0.0 for label in y]

        self.n_features_ = len(X[0])
        for row in X:
            if len(row) != self.n_features_:
                raise ValueError("all feature rows must have the same length")

        Xs = self._standardise_fit(X)
        n = len(Xs)
        k = self.n_features_
        w = [0.0] * k
        b = 0.0

        for _ in range(self.n_iterations):
            grad_w = [0.0] * k
            grad_b = 0.0
            for i in range(n):
                row = Xs[i]
                z = b
                for j in range(k):
                    z += w[j] * row[j]
                error = _sigmoid(z) - targets[i]
                grad_b += error
                for j in range(k):
                    grad_w[j] += error * row[j]
            inv = 1.0 / n
            b -= self.learning_rate * grad_b * inv
            for j in range(k):
                step = grad_w[j] * inv + self.l2 * w[j] * inv
                w[j] -= self.learning_rate * step

        self.weights_ = w
        self.bias_ = b
        return self

    # -- prediction --------------------------------------------------------

    def _check_fitted(self) -> None:
        if self.weights_ is None or self.classes_ is None:
            raise NotFittedError("LogisticRegression.predict called before fit")

    def _decision(self, X: Sequence[FeatureRow]) -> list[float]:
        self._check_fitted()
        assert self.weights_ is not None
        w, b, k = self.weights_, self.bias_, self.n_features_
        for row in X:
            if len(row) != k:
                raise ValueError(f"expected {k} features per row, got {len(row)}")
        Xs = self._standardise_apply(X)
        out: list[float] = []
        for row in Xs:
            z = b
            for j in range(k):
                z += w[j] * row[j]
            out.append(z)
        return out

    def predict_proba(self, X: Sequence[FeatureRow]) -> list[float]:
        """Probability of the positive class (``classes_[1]``) for each row."""
        return [_sigmoid(z) for z in self._decision(X)]

    def predict(self, X: Sequence[FeatureRow]) -> list[Hashable]:
        """Predict a label per row (threshold 0.5 on the positive-class probability)."""
        self._check_fitted()
        assert self.classes_ is not None
        neg, pos = self.classes_
        return [pos if p >= 0.5 else neg for p in self.predict_proba(X)]


def _orderable(values: Sequence[Hashable]) -> bool:
    """True if the distinct values can be sorted by ``<`` (homogeneous type)."""
    try:
        sorted(set(values))  # type: ignore[type-var]
    except TypeError:
        return False
    return True
