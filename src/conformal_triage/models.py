"""Base probabilistic classifiers and temperature scaling.

The conformal guarantees do not depend on the base model, so scikit-learn estimators are
used here. Only ``D_train`` and ``D_val`` are ever read by `fit_base_pipeline`.

References
----------
Guo, Pleiss, Sun and Weinberger (2017). On calibration of modern neural networks. ICML.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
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
    """Temperature scaling p̂_T = softmax(log p̂ / T).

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
    ``n_classes`` columns. ``penalty_c`` records the chosen C of `fit_penalized_logistic`.
    """

    estimator: Any
    scaler: TemperatureScaler
    n_classes: int
    penalty_c: float | None = None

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


C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


class TriageFeaturizer:
    """Model inputs from triage records with missing numbers and an optional free-text field.

    `fit` learns everything from the rows it is given, which must be ``D_train`` only:

    * the median that fills each missing number (a separate indicator column marks the gap);
    * the mean and standard deviation that standardize the numeric and indicator columns;
    * the TF-IDF vocabulary and weights of word unigrams and bigrams.

    A column that is constant on the training rows is centred and not rescaled. A numeric
    column with no value at all on the training rows is filled with zero.

    Parameters
    ----------
    min_df : int
        Training rows a term must occur in to enter the vocabulary.
    """

    def __init__(self, min_df: int = 2) -> None:
        self.min_df = min_df
        self.median_: FloatArray = np.empty(0)
        self.mean_: FloatArray = np.empty(0)
        self.scale_: FloatArray = np.empty(0)
        self.vectorizer_: TfidfVectorizer | None = None

    def fit(self, x: FloatArray, text: Sequence[str] | None = None) -> TriageFeaturizer:
        """Learn medians, scaling and, if ``text`` is given, the vocabulary."""
        observed = ~np.isnan(x)
        self.median_ = np.array([
            np.median(col[ok]) if ok.any() else 0.0
            for col, ok in zip(x.T, observed.T, strict=True)
        ])
        filled = np.where(observed, x, self.median_)
        self.mean_ = filled.mean(axis=0)
        scale = filled.std(axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        self.vectorizer_ = None
        if text is not None:
            self.vectorizer_ = TfidfVectorizer(
                lowercase=True, ngram_range=(1, 2), min_df=self.min_df,
                token_pattern=r"(?u)\b\w+\b",
            ).fit(text)
        return self

    def transform(self, x: FloatArray, text: Sequence[str] | None = None) -> FloatArray:
        """Dense input matrix: standardized columns, then TF-IDF columns."""
        z = (np.where(np.isnan(x), self.median_, x) - self.mean_) / self.scale_
        if self.vectorizer_ is None:
            return np.asarray(z, dtype=np.float64)
        if text is None:
            raise ValueError("the featurizer was fitted with text")
        words = self.vectorizer_.transform(text).toarray()
        return np.asarray(np.hstack([z, words]), dtype=np.float64)


def _logistic_with_c(c: float) -> LogisticRegression:
    # scikit-learn 1.10 renames C to alpha = 1 / C and will drop C later.
    renamed = "alpha" in inspect.signature(LogisticRegression).parameters
    penalty = {"alpha": 1.0 / c} if renamed else {"C": c}
    return LogisticRegression(max_iter=5000, **penalty)


def fit_penalized_logistic(
    x_train: FloatArray,
    y_train: IntArray,
    x_val: FloatArray,
    y_val: IntArray,
    n_classes: int,
    grid: Sequence[float] = C_GRID,
) -> BaseClassifier:
    """Multinomial L2 logistic regression with the penalty chosen on ``D_val``.

    ``C`` is the grid value with the lowest log loss on ``D_val``; the smallest one wins a tie.
    The temperature is then fitted on ``D_val``. No class weights are used.
    """
    best: BaseClassifier | None = None
    best_loss = np.inf
    rows = np.arange(y_val.size)
    for c in grid:
        estimator = _logistic_with_c(c).fit(x_train, y_train)
        model = BaseClassifier(estimator, TemperatureScaler(), n_classes, c)
        p = np.clip(model.predict_uncalibrated(x_val)[rows, y_val], _EPS, None)
        loss = float(-np.log(p).mean())
        if loss < best_loss:
            best, best_loss = model, loss
    if best is None:
        raise ValueError("no finite validation loss; check the inputs and the grid")
    best.scaler.fit(best.predict_uncalibrated(x_val), y_val)
    return best
