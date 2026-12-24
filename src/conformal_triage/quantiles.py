"""Finite-sample conformal quantiles and the exact coverage law.

References
----------
Vovk, Gammerman and Shafer (2005). Algorithmic Learning in a Random World.
Vovk (2012). Conditional validity of inductive conformal predictors. ACML.
Tibshirani, Foygel Barber, Candes and Ramdas (2019). Conformal prediction
    under covariate shift. NeurIPS.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

# Relative slack used when comparing cumulative floating-point weights with their target.
_WEIGHT_RTOL = 1e-12


class BetaCoverageLaw(NamedTuple):
    """Parameters and moments of the Beta(a, b) law of realized coverage."""

    a: int
    b: int
    mean: float
    variance: float


def _exact_alpha(alpha: float) -> Fraction:
    """Return ``alpha`` as the exact rational of its shortest decimal representation.

    Ranks such as ``ceil(0.9 * 1000)`` depend on a comparison at an integer, where binary
    rounding can shift the result by one. Rational arithmetic on the decimal value the
    caller wrote (0.1 is read as 1/10) removes that dependence.
    """
    value = float(alpha)
    if not 0.0 < value < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    return Fraction(repr(value))


def allowed_errors(n: int, level: float) -> int:
    """Largest error count m with m / n ≤ ``level``, in exact arithmetic."""
    return math.floor(_exact_alpha(level) * n)


def conformal_rank(n: int, alpha: float) -> int:
    """Order-statistic rank k = ceil((1 − α)(n + 1)).

    Parameters
    ----------
    n : int
        Number of calibration scores, ``n >= 0``.
    alpha : float
        Target miscoverage in (0, 1).

    Returns
    -------
    int
        The rank ``k``. ``k > n`` signals finite-sample saturation.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return math.ceil((1 - _exact_alpha(alpha)) * (n + 1))


def min_calibration_size(alpha: float) -> int:
    """Smallest n with a finite conformal quantile, ceil(1/α) − 1.

    Derivation: ``k <= n`` iff ``(1 - alpha)(n + 1) <= n`` iff ``n >= 1/alpha - 1``.
    """
    return math.ceil(1 / _exact_alpha(alpha)) - 1


def conformal_quantile(scores: ArrayLike, alpha: float) -> float:
    """Split-conformal threshold q̂ = S(k), the k-th smallest score.

    With k = ceil((1 − α)(n + 1)), returns the k-th smallest score, or
    +inf if ``k > n`` (the prediction set is then the full label space) and
    -inf if ``k <= 0``. See Vovk et al. (2005).

    Parameters
    ----------
    scores : array_like, shape (n,)
        Calibration nonconformity scores. NaN is rejected; ``+inf`` is allowed.
    alpha : float
        Target miscoverage in (0, 1).

    Returns
    -------
    float
        The threshold.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"scores must be one-dimensional, got shape {s.shape}")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    n = s.size
    k = conformal_rank(n, alpha)
    if k > n:
        return math.inf
    if k <= 0:
        return -math.inf
    return float(np.sort(s)[k - 1])


def weighted_conformal_quantile(
    scores: ArrayLike,
    weights: ArrayLike,
    test_weights: ArrayLike,
    alpha: float,
) -> FloatArray:
    """Exact weighted conformal quantile, one threshold per test point.

    For a test point with weight w(x), returns the (1 − α)-quantile of

    ::

        Σᵢ pᵢ(x) · [point mass at Sᵢ]  +  p_new(x) · [point mass at +inf]
        pᵢ(x) = w(Xᵢ) / (Σⱼ w(Xⱼ) + w(x))

    that is, the smallest score S(m) whose cumulative weight reaches
    (1 − α)(Σⱼ w(Xⱼ) + w(x)), or +inf if none does. See
    Tibshirani et al. (2019), Lemma 3 and Corollary 1. The result is invariant to a common
    rescaling of all weights, so unnormalized density ratios may be passed.

    Parameters
    ----------
    scores : array_like, shape (n,)
        Calibration scores.
    weights : array_like, shape (n,)
        Non-negative weights ``w(X_i)`` of the calibration points.
    test_weights : array_like, shape (m,) or scalar
        Non-negative weights ``w(x)`` of the test points.
    alpha : float
        Target miscoverage in (0, 1).

    Returns
    -------
    ndarray, shape (m,)
        Thresholds.
    """
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    wt = np.atleast_1d(np.asarray(test_weights, dtype=np.float64))
    if s.ndim != 1 or w.shape != s.shape:
        raise ValueError(f"scores and weights must be matching vectors, got {s.shape}, {w.shape}")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    for name, arr in (("weights", w), ("test_weights", wt)):
        if not np.isfinite(arr).all() or (arr < 0).any():
            raise ValueError(f"{name} must be finite and non-negative")

    level = float(1 - _exact_alpha(alpha))
    order = np.argsort(s, kind="stable")
    cumulative = np.cumsum(w[order])
    total = cumulative[-1] if s.size else 0.0
    target = level * (total + wt)
    idx = np.searchsorted(cumulative, target * (1.0 - _WEIGHT_RTOL), side="left")
    padded = np.append(s[order], np.inf)
    thresholds = padded[idx]
    # Zero total mass leaves the quantile undefined; the full label set is the safe value.
    return np.asarray(np.where(total + wt > 0, thresholds, np.inf), dtype=np.float64)


def beta_coverage_params(n: int, alpha: float) -> BetaCoverageLaw:
    """Law of coverage conditional on the calibration set (Vovk, 2012).

    For i.i.d. data with continuous scores,

    ::

        coverage given D_cal  ~  Beta(k, n + 1 − k),   k = ceil((1 − α)(n + 1))

    When ``k > n`` the threshold is infinite and coverage is the constant 1, which is not a
    Beta law; that case raises ``ValueError``.

    Returns
    -------
    BetaCoverageLaw
        ``(a, b, mean, variance)`` with ``a = k`` and ``b = n + 1 - k``.
    """
    k = conformal_rank(n, alpha)
    if k > n:
        raise ValueError(
            f"saturated: n={n} < {min_calibration_size(alpha)} at alpha={alpha}; coverage is 1"
        )
    a, b = k, n + 1 - k
    total = a + b
    return BetaCoverageLaw(a, b, a / total, a * b / (total**2 * (total + 1)))
