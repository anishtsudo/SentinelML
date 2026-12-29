"""scikit-learn / XGBoost models behind the shared ``Classifier`` interface.

Unlike the rest of :mod:`sentinelml.models`, this module **requires the scientific
stack** (numpy, scikit-learn, xgboost — see ``environment.yml``). Importing it
without the stack raises ``ImportError``; the stdlib baselines (:mod:`.baseline`)
and logistic regression (:mod:`.linear`) do not need it, and nothing in the stdlib
pipeline imports this module, so the install-free path is unaffected.

Every wrapper takes the same inputs as the stdlib models — ``X`` a sequence of
feature rows, ``y`` a sequence of labels — converts to ``float32`` internally, and
returns ``list[str]`` predictions in the original label space, so they are drop-in
under :mod:`.metrics` and :mod:`sentinelml.experiments.e1`.

The supervised models (logistic regression, random forest, gradient-boosted trees, a
small neural network) learn benign-vs-attack directly. :class:`IsolationForest` is
unsupervised: it is fit on the *benign* training rows only and flags anomalies as the
attack class, the standard way an anomaly detector is used for intrusion detection.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import numpy as np

from sentinelml.models.scoring import ScoringModel

FeatureRow = Sequence[float]


def _as_matrix(X: Sequence[FeatureRow]) -> np.ndarray:
    """Feature matrix as float32, with non-finite values marked missing (NaN).

    CICIDS2017 contains ``inf`` flow-rate features (e.g. Flow Bytes/s for
    zero-duration flows). scikit-learn's ``check_array`` rejects non-finite input,
    so we map ``±inf`` to ``NaN`` and let each model handle missingness: the
    scikit-learn pipelines median-impute, XGBoost uses its native missing-value
    split. (The stdlib logistic regression instead saturates ``inf`` internally;
    this is a cleaner, model-agnostic handling — see docs/decisions.md D16.)
    """
    arr = np.array(X, dtype=np.float32)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _towards_attack(log_odds: np.ndarray, classes: Sequence[str], attack_label: str) -> np.ndarray:
    """Flip binary log-odds, which favour ``classes[1]``, to favour ``attack_label``."""
    if len(classes) != 2:
        raise ValueError(f"attack scores need a binary model, got classes {list(classes)}")
    return log_odds if list(classes).index(attack_label) == 1 else -log_odds


class SklearnLogisticRegression:
    """Standardised logistic regression (StandardScaler + sklearn LogisticRegression).

    The scikit-learn counterpart of :class:`sentinelml.models.linear.LogisticRegression`,
    for a like-for-like comparison of our from-scratch model against a tuned solver.
    """

    default_threshold = 0.0  # log-odds
    uses_attack_labels = True

    def __init__(self, *, max_iter: int = 1000) -> None:
        self.max_iter = max_iter
        self._model = None

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> SklearnLogisticRegression:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # Default regularisation: scikit-learn deprecated the `C` argument in 1.10
        # in favour of `alpha`; leaving it unset keeps this version-agnostic.
        self._model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=self.max_iter),
        )
        self._model.fit(_as_matrix(X), np.asarray(y))
        return self

    def predict(self, X: Sequence[FeatureRow]) -> list[str]:
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return [str(p) for p in self._model.predict(_as_matrix(X))]

    def attack_scores(self, X: Sequence[FeatureRow], attack_label: str = "attack") -> np.ndarray:
        """Log-odds of attack per row.

        Not probabilities: those round to exactly 1.0 for confident rows, which ties
        flows that differ and corrupts rankings and low false-positive thresholds.
        """
        if self._model is None:
            raise RuntimeError("model is not fitted")
        classes = [str(c) for c in self._model.classes_]
        return _towards_attack(self._model.decision_function(_as_matrix(X)), classes, attack_label)


class RandomForest:
    """Random forest classifier (scikit-learn)."""

    default_threshold = 0.5  # share of votes
    uses_attack_labels = True

    def __init__(
        self, *, n_estimators: int = 100, max_depth: int | None = None, random_state: int = 0
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self._model = None

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> RandomForest:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline

        self._model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
                n_jobs=-1,
            ),
        )
        self._model.fit(_as_matrix(X), np.asarray(y))
        return self

    def predict(self, X: Sequence[FeatureRow]) -> list[str]:
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return [str(p) for p in self._model.predict(_as_matrix(X))]

    def attack_scores(self, X: Sequence[FeatureRow], attack_label: str = "attack") -> np.ndarray:
        """Share of the forest voting attack, per row."""
        if self._model is None:
            raise RuntimeError("model is not fitted")
        column = [str(c) for c in self._model.classes_].index(attack_label)
        return self._model.predict_proba(_as_matrix(X))[:, column]


class XGBoost:
    """Gradient-boosted trees (XGBoost). Labels are integer-encoded internally.

    Everything but the number of trees defaults to the library's own value. Training is
    deterministic unless ``subsample`` or ``colsample_bynode`` is below 1.
    """

    default_threshold = 0.0  # log-odds
    uses_attack_labels = True

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.3,
        min_child_weight: float = 1.0,
        subsample: float = 1.0,
        colsample_bynode: float = 1.0,
        reg_lambda: float = 1.0,
        random_state: int = 0,
    ) -> None:
        self.settings = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "min_child_weight": min_child_weight,
            "subsample": subsample,
            "colsample_bynode": colsample_bynode,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
        }
        self._model = None
        self._encoder = None

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> XGBoost:
        from sklearn.preprocessing import LabelEncoder
        from xgboost import XGBClassifier

        self._encoder = LabelEncoder()
        y_enc = self._encoder.fit_transform(np.asarray(y))
        self._model = XGBClassifier(**self.settings, tree_method="hist", n_jobs=-1, verbosity=0)
        self._model.fit(_as_matrix(X), y_enc)
        return self

    def predict(self, X: Sequence[FeatureRow]) -> list[str]:
        if self._model is None or self._encoder is None:
            raise RuntimeError("model is not fitted")
        enc = self._model.predict(_as_matrix(X))
        return [str(p) for p in self._encoder.inverse_transform(enc)]

    def attack_scores(self, X: Sequence[FeatureRow], attack_label: str = "attack") -> np.ndarray:
        """Log-odds of attack per row (see SklearnLogisticRegression.attack_scores)."""
        if self._model is None:
            raise RuntimeError("model is not fitted")
        log_odds = self._model.predict(_as_matrix(X), output_margin=True)
        return _towards_attack(log_odds, self.classes_, attack_label)

    @property
    def classes_(self) -> tuple[str, ...]:
        """Label classes in encoded order (index 0 = negative for binary)."""
        if self._encoder is None:
            raise RuntimeError("model is not fitted")
        return tuple(str(c) for c in self._encoder.classes_)

    def booster(self):
        """The underlying XGBoost Booster (for serialisation via tree_export)."""
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return self._model.get_booster()


class MLP:
    """Feed-forward neural network (scikit-learn), trained for a fixed number of epochs.

    Inputs are standardised on the training rows and clipped at 10 standard deviations.
    Without the clip a few rows would dominate: 49 of the 83 features have values beyond
    20 standard deviations, up to 975. It also limits how far traffic unlike the training
    data can push a score. Missing values become the mean. ``log_inputs`` takes a signed
    log first, the usual remedy for such tails. It is off because it did not help on known
    attacks, which the defaults are tuned on, but it helps a lot on unseen ones (D26).

    There is no early stopping. scikit-learn's version holds out random training rows,
    and near-copies of those (same attack run, seconds apart) would stay in the part it
    trains on. The defaults were chosen on the validation split instead (tune_mlp.py).
    """

    default_threshold = 0.0  # log-odds
    uses_attack_labels = True
    clip = 10.0  # standard deviations

    def __init__(
        self,
        *,
        hidden: tuple[int, ...] = (256, 128),
        epochs: int = 30,
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        log_inputs: bool = False,
        random_state: int = 0,
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.log_inputs = log_inputs
        self.random_state = random_state
        self._net = None
        self._classes: np.ndarray | None = None

    def fit(
        self,
        X: Sequence[FeatureRow],
        y: Sequence[Hashable],
        *,
        after_epoch: Callable[[int], None] | None = None,
    ) -> MLP:
        """Train. ``after_epoch(n)`` is called with the model as ``epochs=n`` would leave it."""
        from sklearn.neural_network import MLPClassifier

        Z = self._logged(X)
        self._mean = np.nanmean(Z, axis=0, dtype=np.float64).astype(np.float32)
        scale = np.nanstd(Z, axis=0, dtype=np.float64)
        self._scale = np.where(scale > 0, scale, 1.0).astype(np.float32)  # constant columns
        Z = self._standardised(Z)

        self._classes, encoded = np.unique(np.asarray(y, dtype=str), return_inverse=True)
        self._net = MLPClassifier(
            hidden_layer_sizes=self.hidden,
            batch_size=min(self.batch_size, len(Z)),
            learning_rate_init=self.learning_rate,
            # A generator, not the integer: partial_fit would restart an integer seed on
            # every call, so each epoch would visit the rows in the same order.
            random_state=np.random.RandomState(self.random_state),
        )
        for epoch in range(1, self.epochs + 1):
            self._net.partial_fit(Z, encoded, classes=np.arange(len(self._classes)))
            if after_epoch is not None:
                after_epoch(epoch)
        return self

    def predict(self, X: Sequence[FeatureRow]) -> list[str]:
        out = self._outputs(X)
        encoded = (out[:, 0] >= 0).astype(int) if out.shape[1] == 1 else out.argmax(axis=1)
        return self._classes[encoded].tolist()

    def attack_scores(self, X: Sequence[FeatureRow], attack_label: str = "attack") -> np.ndarray:
        """Log-odds of attack per row (see SklearnLogisticRegression.attack_scores)."""
        out = self._outputs(X)
        return _towards_attack(out[:, 0], self._classes.tolist(), attack_label)

    def _logged(self, X: Sequence[FeatureRow]) -> np.ndarray:
        Z = _as_matrix(X)
        if self.log_inputs:  # signed log, reusing buffers: the train split is 360 MB
            size = np.abs(Z)
            np.copysign(np.log1p(size, out=size), Z, out=Z)
        return Z

    def _standardised(self, Z: np.ndarray) -> np.ndarray:
        """Standardise in place."""
        Z -= self._mean
        Z /= self._scale
        np.clip(Z, -self.clip, self.clip, out=Z)
        return np.nan_to_num(Z, copy=False, nan=0.0)

    def _outputs(self, X: Sequence[FeatureRow]) -> np.ndarray:
        """The output layer before its sigmoid or softmax, which scikit-learn does not expose."""
        if self._net is None:
            raise RuntimeError("model is not fitted")
        h = self._standardised(self._logged(X))
        *hidden, (weights, bias) = zip(self._net.coefs_, self._net.intercepts_, strict=True)
        for w, b in hidden:
            h = np.maximum(h @ w + b, 0.0)
        return h @ weights + bias


class IsolationForest:
    """Unsupervised anomaly detector used as a detector: fit on benign, flag anomalies.

    Trains only on rows whose label equals ``benign_label``; at predict time an
    inlier is called ``benign_label`` and an outlier the attack label. The attack
    label is taken from the (binary) training labels.
    """

    default_threshold = 0.5  # scikit-learn's own cut-off on the anomaly score
    # Attack rows are discarded before fitting, so every attack is unseen to it (E3).
    uses_attack_labels = False

    def __init__(
        self, *, benign_label: str = "benign", n_estimators: int = 100, random_state: int = 0
    ) -> None:
        self.benign_label = benign_label
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._model = None
        self._attack_label: str | None = None

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> IsolationForest:
        from sklearn.ensemble import IsolationForest as _IsolationForest
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline

        labels = np.asarray([str(v) for v in y])
        others = [lbl for lbl in dict.fromkeys(labels.tolist()) if lbl != self.benign_label]
        if not others:
            raise ValueError("IsolationForest needs at least one non-benign label in y")
        if len(others) > 1:
            raise ValueError(f"IsolationForest is binary; got attack labels {others!r}")
        self._attack_label = others[0]

        benign_rows = _as_matrix(X)[labels == self.benign_label]
        if benign_rows.shape[0] == 0:
            raise ValueError(f"no rows with benign_label {self.benign_label!r} to fit on")
        self._model = make_pipeline(
            SimpleImputer(strategy="median"),
            _IsolationForest(
                n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=-1
            ),
        )
        self._model.fit(benign_rows)
        return self

    def predict(self, X: Sequence[FeatureRow]) -> list[str]:
        if self._model is None or self._attack_label is None:
            raise RuntimeError("model is not fitted")
        # IsolationForest.predict: +1 inlier (benign), -1 outlier (attack).
        preds = self._model.predict(_as_matrix(X))
        return [self.benign_label if p == 1 else self._attack_label for p in preds]

    def attack_scores(self, X: Sequence[FeatureRow]) -> np.ndarray:
        """Anomaly score per row (higher is more anomalous)."""
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return -self._model.score_samples(_as_matrix(X))


def detection_panel(
    seed: int = 0,
    mlp: Mapping[str, Any] | None = None,
    xgboost: Mapping[str, Any] | None = None,
) -> dict[str, Callable[[], ScoringModel]]:
    """Builders for the detectors E1, E3 and E5 compare, with E1's settings.

    ``seed`` changes the models that train randomly. XGBoost (as configured) and
    logistic regression are deterministic and ignore it. ``mlp`` and ``xgboost`` override
    settings of those two, to test whether a result depends on them.
    """
    return {
        "xgboost": lambda: XGBoost(random_state=seed, **(xgboost or {})),
        "random_forest": lambda: RandomForest(n_estimators=100, random_state=seed),
        "sklearn_logreg": SklearnLogisticRegression,
        "mlp": lambda: MLP(random_state=seed, **(mlp or {})),
        "isolation_forest": lambda: IsolationForest(random_state=seed),
    }
