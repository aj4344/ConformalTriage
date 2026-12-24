"""Base probabilistic classifiers and temperature scaling.

The conformal guarantees do not depend on the base model, so scikit-learn estimators are
used here. Only ``D_train`` and ``D_val`` are ever read by `fit_base_pipeline`.

References
----------
Guo, Pleiss, Sun and Weinberger (2017). On calibration of modern neural networks. ICML.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import SplitIndices
from .scores import FloatArray, IntArray

ModelName = Literal["logistic", "gbdt", "mlp"]
_EPS = 1e-12


def _make_estimator(name: ModelName, seed: int) -> Any:
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if name == "gbdt":
        return HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=seed,
        )
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=300, random_state=seed),
        )
    raise ValueError(f"unknown model {name!r}")


class TemperatureScaler:
    r"""Temperature scaling :math:`\hat p^{(T)} = \mathrm{softmax}(\log \hat p / T)`.

    ``T`` minimizes the negative log-likelihood on the tuning split (Guo et al., 2017).
    """

    def __init__(self) -> None:
        self.temperature_: float = 1.0

    def fit(self, probs: FloatArray, y: IntArray) -> TemperatureScaler:
        """Fit the temperature by bounded scalar minimization over log T."""
        logits = np.log(np.clip(probs, _EPS, None))
        rows = np.arange(y.size)

        def nll(log_t: float) -> float:
            return float(-np.mean(log_softmax(logits / np.exp(log_t), axis=1)[rows, y]))

        res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
        self.temperature_ = float(np.exp(res.x)) if res.fun < nll(0.0) else 1.0
        return self

    def transform(self, probs: FloatArray) -> FloatArray:
        """Rescale probabilities."""
        logits = np.log(np.clip(probs, _EPS, None))
        return np.asarray(softmax(logits / self.temperature_, axis=1), dtype=np.float64)


@dataclass
class BaseClassifier:
    """A fitted estimator followed by temperature scaling.

    Classes missing from the training split get probability zero, so the output always has
    ``n_classes`` columns.
    """

    estimator: Any
    scaler: TemperatureScaler
    n_classes: int

    def predict_uncalibrated(self, x: NDArray[np.float64]) -> FloatArray:
        """Probabilities before temperature scaling."""
        raw = np.asarray(self.estimator.predict_proba(x), dtype=np.float64)
        out = np.zeros((x.shape[0], self.n_classes))
        out[:, np.asarray(self.estimator.classes_, dtype=int)] = raw
        return out / out.sum(axis=1, keepdims=True)

    def predict_proba(self, x: NDArray[np.float64]) -> FloatArray:
        """Temperature-scaled probabilities."""
        return self.scaler.transform(self.predict_uncalibrated(x))


def fit_classifier(
    name: ModelName,
    x_train: FloatArray,
    y_train: IntArray,
    x_val: FloatArray,
    y_val: IntArray,
    n_classes: int,
    seed: int = 0,
) -> BaseClassifier:
    """Train on ``D_train`` and fit the temperature on ``D_val``."""
    estimator = _make_estimator(name, seed)
    with warnings.catch_warnings():
        # The MLP is run for a fixed epoch budget; reaching it is not an error.
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(x_train, y_train)
    model = BaseClassifier(estimator, TemperatureScaler(), n_classes)
    model.scaler.fit(model.predict_uncalibrated(x_val), y_val)
    return model


def fit_base_pipeline(
    name: ModelName,
    x: FloatArray,
    y: IntArray,
    splits: SplitIndices,
    n_classes: int,
    seed: int = 0,
) -> BaseClassifier:
    """Fit from the full arrays, reading only the rows in ``splits.train`` and ``splits.val``."""
    return fit_classifier(
        name, x[splits.train], y[splits.train], x[splits.val], y[splits.val], n_classes, seed
    )
