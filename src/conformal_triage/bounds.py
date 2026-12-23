"""Binomial confidence bounds, calibration error, and set-valued diagnostics.

References
----------
Clopper and Pearson (1934). The use of confidence or fiducial limits illustrated in the
    case of the binomial. Biometrika.
Hoeffding (1963). Probability inequalities for sums of bounded random variables. JASA.
Kish (1965). Survey Sampling. Wiley.
Guo, Pleiss, Sun and Weinberger (2017). On calibration of modern neural networks. ICML.
Angelopoulos, Bates, Malik and Jordan (2021). Uncertainty sets for image classifiers using
    conformal prediction. ICLR.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


def _check_counts(m: int, n: int, delta: float) -> None:
    if n <= 0 or not 0 <= m <= n:
        raise ValueError(f"need 0 <= m <= N and N > 0, got m={m}, N={n}")
    if not 0 < delta < 1:
        raise ValueError(f"delta must lie in (0, 1), got {delta}")


def clopper_pearson_upper(m: int, n: int, delta: float = 0.05) -> float:
    r"""Exact one-sided upper confidence bound on a binomial proportion.

    :math:`u = F^{-1}_{\mathrm{Beta}(m+1,\,N-m)}(1-\delta)`, and 1 when ``m == N``
    (Clopper and Pearson, 1934). ``P(p <= u) >= 1 - delta`` for i.i.d. trials.

    Parameters
    ----------
    m : int
        Number of errors.
    n : int
        Number of trials.
    delta : float
        One minus the confidence level.
    """
    _check_counts(m, n, delta)
    if m == n:
        return 1.0
    return float(stats.beta.ppf(1 - delta, m + 1, n - m))


def hoeffding_upper(m: int, n: int, delta: float = 0.05) -> float:
    r"""One-sided Hoeffding bound :math:`\min(1, m/N + \sqrt{\ln(1/\delta)/(2N)})`."""
    _check_counts(m, n, delta)
    return min(1.0, m / n + math.sqrt(math.log(1 / delta) / (2 * n)))


def kish_effective_sample_size(weights: ArrayLike) -> float:
    r"""Kish (1965): :math:`n_{eff} = (\sum_i w_i)^2 / \sum_i w_i^2`; 0 if all weights are 0."""
    w = np.asarray(weights, dtype=np.float64)
    peak = float(w.max(initial=0.0))
    if peak <= 0:
        return 0.0
    w = w / peak  # guards against overflow in the squares
    return float(w.sum() ** 2 / np.sum(w**2))


def expected_calibration_error(probs: FloatArray, y: IntArray, n_bins: int = 15) -> float:
    r"""Top-label ECE with equal-width bins (Guo et al., 2017).

    :math:`\sum_b \frac{|B_b|}{N} |\mathrm{acc}(B_b) - \mathrm{conf}(B_b)|`.
    """
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    bins = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)
    gap = np.bincount(bins, weights=correct - confidence, minlength=n_bins)
    return float(np.abs(gap).sum() / y.size)


def top_label_brier(probs: FloatArray, y: IntArray) -> float:
    r"""Top-label Brier score :math:`N^{-1}\sum_i (\max_y \hat p_y(x_i) - 1[\hat y_i = y_i])^2`."""
    correct = probs.argmax(axis=1) == y
    return float(np.mean((probs.max(axis=1) - correct) ** 2))


def class_conditional_coverage(sets: BoolArray, y: IntArray) -> FloatArray:
    """Coverage within each true class; NaN for classes absent from ``y``."""
    n, k = sets.shape
    covered = sets[np.arange(n), y]
    counts = np.bincount(y, minlength=k)
    hits = np.bincount(y, weights=covered, minlength=k)
    out: FloatArray = np.full(k, np.nan)
    np.divide(hits, counts, out=out, where=counts > 0)
    return out


def worst_class_coverage_gap(sets: BoolArray, y: IntArray, alphas: ArrayLike) -> float:
    r"""Worst shortfall :math:`\max_y \max(0, (1-\alpha_y) - \widehat{\mathrm{Cov}}_y)`."""
    coverage = class_conditional_coverage(sets, y)
    target = 1 - np.broadcast_to(np.asarray(alphas, dtype=float), coverage.shape)
    gap = (target - coverage)[~np.isnan(coverage)]
    return float(max(0.0, gap.max(initial=0.0)))


def size_stratified_coverage_violation(
    sets: BoolArray, y: IntArray, alpha: float, min_count: int = 1
) -> float:
    r"""SSCV (Angelopoulos et al., 2021): :math:`\sup_j |\widehat{\mathrm{Cov}}_j - (1-\alpha)|`.

    Strata are the realized set sizes ``0, ..., K``. Strata with fewer than ``min_count``
    points are skipped, since their empirical coverage is mostly noise.
    """
    n, k = sets.shape
    sizes = sets.sum(axis=1)
    covered = sets[np.arange(n), y]
    counts = np.bincount(sizes, minlength=k + 1)
    hits = np.bincount(sizes, weights=covered, minlength=k + 1)
    keep = counts >= max(min_count, 1)
    if not keep.any():
        return math.nan
    return float(np.abs(hits[keep] / counts[keep] - (1 - alpha)).max())


def set_diagnostics(
    sets: BoolArray, y: IntArray, alphas: ArrayLike, alpha_marginal: float, min_count: int = 1
) -> dict[str, float | list[float]]:
    """Collect coverage, size and conditional-coverage diagnostics for one test split."""
    sizes = sets.sum(axis=1)
    return {
        "coverage": float(sets[np.arange(y.size), y].mean()),
        "class_coverage": [float(c) for c in class_conditional_coverage(sets, y)],
        "worst_class_gap": worst_class_coverage_gap(sets, y, alphas),
        "sscv": size_stratified_coverage_violation(sets, y, alpha_marginal, min_count),
        "mean_size": float(sizes.mean()),
        "empty_rate": float(np.mean(sizes == 0)),
        "singleton_rate": float(np.mean(sizes == 1)),
    }
