"""Set-valued predictors: split CP, Mondrian CP, conformal risk control, weighted CP.

Every predictor consumes class probabilities from an already trained model. Prediction sets
are boolean membership matrices of shape ``(N, K)``.

References
----------
Vovk, Gammerman and Shafer (2005). Algorithmic Learning in a Random World.
Tibshirani, Foygel Barber, Candes and Ramdas (2019). Conformal prediction under covariate
    shift. NeurIPS.
Angelopoulos, Bates, Fisch, Lei and Schuster (2024). Conformal risk control. ICLR.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit

from .bounds import kish_effective_sample_size
from .quantiles import conformal_quantile, min_calibration_size, weighted_conformal_quantile
from .scores import (
    BoolArray,
    FloatArray,
    IntArray,
    ScoreFunction,
    UnderTriageLoss,
    true_label_scores,
    validate_labels,
    validate_simplex,
)

logger = logging.getLogger(__name__)

DensityRatio = Callable[[FloatArray], FloatArray]


class _ScorePredictor:
    """Shared score evaluation. ``rng`` drives the uniforms of randomized scores."""

    def __init__(self, score: ScoreFunction, rng: np.random.Generator | None) -> None:
        if score.randomized and score.score_type != "lac" and rng is None:
            raise ValueError("a randomized score needs a numpy Generator")
        self.score = score
        self.rng = rng
        self.n_classes_: int | None = None

    def _calibration_scores(
        self, probs: ArrayLike, y: ArrayLike
    ) -> tuple[FloatArray, IntArray]:
        p = validate_simplex(probs)
        labels = validate_labels(y, *p.shape)
        self.n_classes_ = p.shape[1]
        return self.score(p, self.rng), labels

    def _test_scores(self, probs: ArrayLike) -> FloatArray:
        if self.n_classes_ is None:
            raise RuntimeError("calibrate must be called before predict")
        p = validate_simplex(probs)
        if p.shape[1] != self.n_classes_:
            raise ValueError(f"calibrated with K={self.n_classes_}, got K={p.shape[1]}")
        return self.score(p, self.rng)


class SplitConformalPredictor(_ScorePredictor):
    """Marginal split conformal prediction (Vovk et al., 2005).

    C(x) = {y : s(x, y) ≤ q̂}, with guarantee
    P(Y_new ∈ C(X_new)) ≥ 1 − α under exchangeability.
    """

    def __init__(
        self,
        alpha: float,
        score: ScoreFunction | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(score or ScoreFunction(), rng)
        self.alpha = alpha
        self.threshold_: float = math.nan

    def calibrate(self, probs: ArrayLike, y: ArrayLike) -> SplitConformalPredictor:
        """Set the threshold from the calibration split."""
        s, labels = self._calibration_scores(probs, y)
        self.threshold_ = conformal_quantile(true_label_scores(s, labels), self.alpha)
        return self

    def predict(self, probs: ArrayLike) -> BoolArray:
        """Return the (N, K) membership matrix."""
        return np.asarray(self._test_scores(probs) <= self.threshold_)


class MondrianConformalPredictor(_ScorePredictor):
    """Class-conditional (Mondrian) conformal prediction (Vovk et al., 2005; Vovk, 2012).

    Each class has its own threshold q̂_y, computed from the calibration points
    with label y at level α_y, and
    C(x) = {y : s(x, y) ≤ q̂_y}. Guarantee:
    P(Y ∈ C(X) | Y = y) ≥ 1 − α_y for every class.

    Parameters
    ----------
    alpha : float or mapping of int to float
        A common level, or one level per class.
    score, rng
        As in `SplitConformalPredictor`.
    """

    def __init__(
        self,
        alpha: float | Mapping[int, float],
        score: ScoreFunction | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(score or ScoreFunction(), rng)
        self.alpha = alpha
        self.alphas_: FloatArray = np.empty(0)
        self.thresholds_: FloatArray = np.empty(0)
        self.class_counts_: IntArray = np.empty(0, dtype=np.int64)
        self.saturated_: BoolArray = np.empty(0, dtype=bool)

    def _resolve_alphas(self, n_classes: int) -> FloatArray:
        if isinstance(self.alpha, Mapping):
            if set(self.alpha) != set(range(n_classes)):
                raise ValueError(
                    f"alpha_per_class needs keys 0..{n_classes - 1}, got {sorted(self.alpha)}"
                )
            return np.array([self.alpha[c] for c in range(n_classes)], dtype=np.float64)
        return np.full(n_classes, float(self.alpha))

    def calibrate(self, probs: ArrayLike, y: ArrayLike) -> MondrianConformalPredictor:
        """Set one threshold per class and warn about saturated strata."""
        s, labels = self._calibration_scores(probs, y)
        k = s.shape[1]
        self.alphas_ = self._resolve_alphas(k)
        self.class_counts_ = np.bincount(labels, minlength=k).astype(np.int64)
        self.thresholds_ = np.empty(k)
        self.saturated_ = np.zeros(k, dtype=bool)
        for c in range(k):
            alpha_c = float(self.alphas_[c])
            self.thresholds_[c] = conformal_quantile(s[labels == c, c], alpha_c)
            needed = min_calibration_size(alpha_c)
            if self.class_counts_[c] < needed:
                self.saturated_[c] = True
                logger.warning(
                    "Mondrian stratum %d is saturated: n_y=%d < %d required at alpha=%g; "
                    "the threshold is +inf and the class enters every prediction set.",
                    c, self.class_counts_[c], needed, alpha_c,
                )
        return self

    def predict(self, probs: ArrayLike) -> BoolArray:
        """Return the (N, K) membership matrix."""
        return np.asarray(self._test_scores(probs) <= self.thresholds_[None, :])


def crc_threshold(
    scores: FloatArray, y: IntArray, loss: UnderTriageLoss, alpha_risk: float
) -> float:
    """Exact conformal-risk-control threshold (Angelopoulos et al., 2024, Theorem 1).

    ::

        τ̂ = smallest τ with  n/(n+1) · R̂_n(τ) + B/(n+1) ≤ α_risk

    The mean calibration loss R̂_n is a right-continuous step function that changes only where
    some label of some calibration point enters its set, so the candidates are all ``n * K``
    values ``s(X_i, c)``. The true-label scores alone are not enough: the under-triage indicator
    can switch off when a label more urgent than ``Y_i`` enters. The risk at every
    breakpoint is obtained from one sort and a cumulative sum of loss decrements.

    Returns
    -------
    float
        The threshold; ``+inf`` if no finite value satisfies the inequality, ``-inf`` if the
        inequality already holds for empty sets.
    """
    n, k = scores.shape
    if not 0 < alpha_risk:
        raise ValueError(f"alpha_risk must be positive, got {alpha_risk}")
    if n == 0:
        return math.inf
    w = loss.severity_weights[y]
    order = np.argsort(scores, axis=1, kind="stable")
    most_urgent = np.minimum.accumulate(order, axis=1)
    covered = np.logical_or.accumulate(order == y[:, None], axis=1)
    path = np.where(
        most_urgent > y[:, None], w[:, None], np.where(covered, 0.0, loss.eta)
    )
    decrements = np.diff(np.column_stack([w, path]), axis=1).ravel()
    points = np.take_along_axis(scores, order, axis=1).ravel()

    by_value = np.argsort(points, kind="stable")
    points = points[by_value]
    total_loss = float(w.sum()) + np.cumsum(decrements[by_value])
    budget = alpha_risk * (n + 1) - loss.bound
    slack = 1e-10 * n * loss.bound  # rounding of the cumulative sum only
    if w.sum() <= budget:
        return -math.inf
    # Within a run of tied breakpoints only the last entry is the risk at that value.
    is_last = np.append(points[1:] != points[:-1], True)
    admissible = np.flatnonzero(is_last & (total_loss <= budget + slack))
    if budget < 0 or admissible.size == 0:
        return math.inf
    return float(points[admissible[0]])


class ConformalRiskController(_ScorePredictor):
    """Conformal risk control for a monotone bounded loss (Angelopoulos et al., 2024).

    Uses the nested family C_τ(x) = {y : s(x, y) ≤ τ}. Guarantee:
    E[loss on a new patient] ≤ α_risk.
    """

    def __init__(
        self,
        alpha_risk: float,
        loss: UnderTriageLoss,
        score: ScoreFunction | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(score or ScoreFunction(), rng)
        self.alpha_risk = alpha_risk
        self.loss = loss
        self.threshold_: float = math.nan

    def calibrate(self, probs: ArrayLike, y: ArrayLike) -> ConformalRiskController:
        """Set the threshold from the calibration split."""
        s, labels = self._calibration_scores(probs, y)
        self.threshold_ = crc_threshold(s, labels, self.loss, self.alpha_risk)
        return self

    def predict(self, probs: ArrayLike) -> BoolArray:
        """Return the (N, K) membership matrix."""
        return np.asarray(self._test_scores(probs) <= self.threshold_)


class DomainClassifierRatio:
    """Density ratio estimated by L2-regularized logistic regression.

    With D = 0 for source and D = 1 for target covariates (Tibshirani et al., 2019, Sec. 2.3),

    ::

        ŵ(x) = P̂(D=1 | x) / (1 − P̂(D=1 | x)) · n_src / n_tgt

    The model is fitted by Newton's method on standardized covariates; the intercept is not
    penalized. A linear logit is exactly right for exponential tilting and only an
    approximation for other shifts.

    Parameters
    ----------
    l2 : float
        Penalty ``l2 / 2 * ||coef||^2`` added to the summed log loss.
    max_weight : float, optional
        Upper cap on the estimated ratio. Capping lowers variance and introduces bias.
    """

    def __init__(self, l2: float = 1.0, max_weight: float | None = None) -> None:
        if l2 <= 0:
            raise ValueError("l2 must be positive")
        if max_weight is not None and max_weight <= 0:
            raise ValueError("max_weight must be positive")
        self.l2 = l2
        self.max_weight = max_weight
        self._coef: FloatArray | None = None

    def fit(self, x_source: FloatArray, x_target: FloatArray) -> DomainClassifierRatio:
        """Fit on unlabeled source and target covariates."""
        xs, xt = np.asarray(x_source, dtype=float), np.asarray(x_target, dtype=float)
        x = np.vstack([xs, xt])
        d = np.concatenate([np.zeros(len(xs)), np.ones(len(xt))])
        self._mean = x.mean(axis=0)
        scale = x.std(axis=0)
        self._scale = np.where(scale > 0, scale, 1.0)
        z = self._design(x)
        penalty = np.full(z.shape[1], self.l2)
        penalty[0] = 0.0

        def objective(b: FloatArray) -> float:
            eta = z @ b
            return float(np.sum(np.logaddexp(0, eta) - d * eta) + 0.5 * np.sum(penalty * b**2))

        beta = np.zeros(z.shape[1])
        value = objective(beta)
        for _ in range(100):
            p = expit(z @ beta)
            grad = z.T @ (p - d) + penalty * beta
            hess = (z * (p * (1 - p))[:, None]).T @ z + np.diag(penalty)
            hess[np.diag_indices_from(hess)] += 1e-10
            step = np.linalg.solve(hess, grad)
            t = 1.0
            while objective(beta - t * step) > value and t > 1e-8:
                t *= 0.5
            beta = beta - t * step
            new_value = objective(beta)
            converged = abs(value - new_value) <= 1e-10 * (1 + abs(value))
            value = new_value
            if converged:
                break
        self._coef = beta
        self._log_prior = math.log(len(xs) / len(xt))
        return self

    def _design(self, x: FloatArray) -> FloatArray:
        return np.column_stack([np.ones(len(x)), (x - self._mean) / self._scale])

    def __call__(self, x: FloatArray) -> FloatArray:
        """Evaluate the estimated ratio at the rows of ``x``."""
        if self._coef is None:
            raise RuntimeError("fit must be called first")
        log_w = self._design(np.asarray(x, dtype=float)) @ self._coef + self._log_prior
        w = np.exp(np.clip(log_w, -700, 700))
        return w if self.max_weight is None else np.minimum(w, self.max_weight)


class WeightedShiftConformalPredictor(_ScorePredictor):
    """Weighted split conformal prediction under covariate shift (Tibshirani et al., 2019).

    Parameters
    ----------
    alpha : float
        Target miscoverage.
    density_ratio : callable, optional
        Oracle w(x) = target density / source density, known up to a constant. If omitted, the
        ratio is estimated by `DomainClassifierRatio` from the ``x_target`` passed to
        `calibrate`; the coverage guarantee then holds only up to the estimation error.
    l2, max_weight
        Passed to `DomainClassifierRatio`. They do not modify an oracle ratio.
    score, rng
        As in `SplitConformalPredictor`.

    Attributes
    ----------
    n_eff_ : float
        Kish effective sample size of the calibration weights.
    """

    def __init__(
        self,
        alpha: float,
        density_ratio: DensityRatio | None = None,
        l2: float = 1.0,
        max_weight: float | None = None,
        score: ScoreFunction | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(score or ScoreFunction(), rng)
        self.alpha = alpha
        self.density_ratio = density_ratio
        self.l2 = l2
        self.max_weight = max_weight
        self.ratio_: DensityRatio | None = None
        self.n_eff_: float = math.nan
        self.thresholds_: FloatArray = np.empty(0)

    def calibrate(
        self,
        probs: ArrayLike,
        y: ArrayLike,
        x_cal: FloatArray,
        x_target: FloatArray | None = None,
    ) -> WeightedShiftConformalPredictor:
        """Store calibration scores and weights, fitting the ratio if no oracle was given."""
        s, labels = self._calibration_scores(probs, y)
        self._cal_scores = true_label_scores(s, labels)
        if self.density_ratio is not None:
            self.ratio_ = self.density_ratio
        else:
            if x_target is None:
                raise ValueError("x_target is required when no oracle density ratio is given")
            self.ratio_ = DomainClassifierRatio(self.l2, self.max_weight).fit(x_cal, x_target)
        self._cal_weights = np.asarray(self.ratio_(x_cal), dtype=np.float64)
        self.n_eff_ = kish_effective_sample_size(self._cal_weights)
        return self

    def predict(self, probs: ArrayLike, x: FloatArray) -> BoolArray:
        """Return the (N, K) membership matrix; per-point thresholds go to ``thresholds_``."""
        s = self._test_scores(probs)
        if self.ratio_ is None:
            raise RuntimeError("calibrate must be called before predict")
        self.thresholds_ = weighted_conformal_quantile(
            self._cal_scores, self._cal_weights, self.ratio_(x), self.alpha
        )
        return np.asarray(s <= self.thresholds_[:, None])


class WeightedMondrianConformalPredictor(WeightedShiftConformalPredictor):
    """Class-conditional weighted conformal prediction under covariate shift.

    Each class c has its own weighted quantile, computed from the calibration points with label
    c only, with the weight w(x) of the test point on +inf. If P(Y | X) is the same at source
    and target, then

    ::

        target density of x given y  =  constant(y) · w(x) · source density of x given y

    so the marginal ratio w is, up to a constant that cancels, also the right ratio inside
    every class, and Corollary 1 of Tibshirani et al. (2019) applies class by class:
    P(Y ∈ C(X) | Y = y) ≥ 1 − α on the target. The argument fails if P(Y | X) changes.

    Parameters and attributes are those of `WeightedShiftConformalPredictor`; after `predict`,
    ``thresholds_`` has shape (N, K). ``class_n_eff_`` is the effective sample size per class.
    """

    def calibrate(
        self,
        probs: ArrayLike,
        y: ArrayLike,
        x_cal: FloatArray,
        x_target: FloatArray | None = None,
    ) -> WeightedMondrianConformalPredictor:
        """Store calibration scores, weights and labels."""
        super().calibrate(probs, y, x_cal, x_target)
        self._cal_labels = np.asarray(y, dtype=np.int64)
        assert self.n_classes_ is not None
        self.class_n_eff_ = np.array([
            kish_effective_sample_size(self._cal_weights[self._cal_labels == c])
            if (self._cal_labels == c).any() else 0.0
            for c in range(self.n_classes_)
        ])
        return self

    def predict(self, probs: ArrayLike, x: FloatArray) -> BoolArray:
        """Return the (N, K) membership matrix."""
        s = self._test_scores(probs)
        if self.ratio_ is None:
            raise RuntimeError("calibrate must be called before predict")
        w = self.ratio_(x)
        self.thresholds_ = np.column_stack([
            weighted_conformal_quantile(
                self._cal_scores[self._cal_labels == c],
                self._cal_weights[self._cal_labels == c], w, self.alpha,
            )
            for c in range(s.shape[1])
        ])
        return np.asarray(s <= self.thresholds_)


__all__ = [
    "ConformalRiskController",
    "DomainClassifierRatio",
    "MondrianConformalPredictor",
    "SplitConformalPredictor",
    "WeightedMondrianConformalPredictor",
    "WeightedShiftConformalPredictor",
    "crc_threshold",
]

