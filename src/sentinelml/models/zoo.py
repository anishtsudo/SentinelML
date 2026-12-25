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

The supervised models (logistic regression, random forest, gradient-boosted trees)
learn benign-vs-attack directly. :class:`IsolationForest` is unsupervised: it is fit
on the *benign* training rows only and flags anomalies as the attack class, the
standard way an anomaly detector is used for intrusion detection.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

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
    """Gradient-boosted trees (XGBoost). Labels are integer-encoded internally."""

    default_threshold = 0.0  # log-odds
    uses_attack_labels = True

    def __init__(
        self, *, n_estimators: int = 200, max_depth: int = 6, learning_rate: float = 0.3
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self._model = None
        self._encoder = None

    def fit(self, X: Sequence[FeatureRow], y: Sequence[Hashable]) -> XGBoost:
        from sklearn.preprocessing import LabelEncoder
        from xgboost import XGBClassifier

        self._encoder = LabelEncoder()
        y_enc = self._encoder.fit_transform(np.asarray(y))
        self._model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            tree_method="hist",
            n_jobs=-1,
            verbosity=0,
        )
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


def detection_panel() -> dict[str, Callable[[], ScoringModel]]:
    """Builders for the detectors E3 and E5 compare, with E1's settings."""
    return {
        "xgboost": lambda: XGBoost(n_estimators=200, max_depth=6),
        "random_forest": lambda: RandomForest(n_estimators=100),
        "sklearn_logreg": SklearnLogisticRegression,
        "isolation_forest": IsolationForest,
    }
