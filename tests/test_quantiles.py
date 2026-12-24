"""Finite-sample quantiles: ranks, saturation, ties, and the weighted generalization."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from conformal_triage.quantiles import (
    beta_coverage_params,
    conformal_quantile,
    conformal_rank,
    min_calibration_size,
    weighted_conformal_quantile,
)

ALPHAS = (0.01, 0.02, 0.05, 0.07, 0.1, 0.15, 0.2, 0.29, 0.5)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_quantile_finite_sample_saturation(alpha: float) -> None:
    """The threshold is +inf exactly when alpha < 1/(n+1), i.e. n < ceil(1/alpha) - 1."""
    n_min = min_calibration_size(alpha)
    assert n_min == math.ceil(1 / Fraction(str(alpha))) - 1
    rng = np.random.default_rng(0)
    for n in range(n_min + 3):
        q = conformal_quantile(rng.random(n), alpha)
        assert math.isinf(q) == (Fraction(str(alpha)) < Fraction(1, n + 1))
        assert math.isinf(q) == (n < n_min)


def test_rank_is_exact_at_integer_boundaries() -> None:
    """Ranks match rational arithmetic where the naive float formula can be off by one."""
    naive_errors = 0
    for hundredths in range(1, 100):
        alpha = hundredths / 100
        for n in range(0, 400):
            exact = math.ceil((1 - Fraction(hundredths, 100)) * (n + 1))
            assert conformal_rank(n, alpha) == exact
            naive_errors += math.ceil((1 - alpha) * (n + 1)) != exact
    assert naive_errors > 0  # the rational path is needed, not decorative


def test_quantile_is_kth_order_statistic_with_ties() -> None:
    scores = np.array([0.3, 0.1, 0.3, 0.3, 0.2, 0.9, 0.3, 0.1, 0.5])
    # n = 9, alpha = 0.2: k = 8, and the 8th smallest value is 0.5.
    assert conformal_quantile(scores, 0.2) == 0.5
    # alpha = 0.5: k = 5, inside the run of ties at 0.3.
    assert conformal_quantile(scores, 0.5) == 0.3


def test_quantile_rejects_bad_input() -> None:
    for bad in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            conformal_quantile([0.1, 0.2], bad)
    with pytest.raises(ValueError):
        conformal_quantile([0.1, np.nan], 0.5)


def test_beta_params_match_rank_and_mean_bounds() -> None:
    for alpha in ALPHAS:
        for n in (min_calibration_size(alpha), 100, 333, 1000):
            law = beta_coverage_params(max(n, min_calibration_size(alpha)), alpha)
            m = law.a + law.b - 1
            assert law.a == conformal_rank(m, alpha)
            assert 1 - alpha - 1e-12 <= law.mean < 1 - alpha + 1 / (m + 1) + 1e-12
    with pytest.raises(ValueError):
        beta_coverage_params(5, 0.1)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_weighted_quantile_reduces_to_unweighted(alpha: float) -> None:
    """Equal weights of any scale reproduce the unweighted quantile, saturation included."""
    rng = np.random.default_rng(1)
    for n in (1, 5, 9, 19, 49, 99, 100, 257):
        s = rng.random(n).round(2)
        for scale in (1.0, 1e-8, 3.7e6):
            q = weighted_conformal_quantile(s, np.full(n, scale), scale, alpha)
            assert q[0] == conformal_quantile(s, alpha)


def test_weighted_quantile_matches_definition() -> None:
    """Compare with a direct scan of the weighted distribution function."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        n = int(rng.integers(1, 30))
        s = rng.integers(0, 8, n).astype(float)
        w, wt = rng.exponential(size=n), rng.exponential(size=3)
        got = weighted_conformal_quantile(s, w, wt, 0.2)
        for value, t in zip(got, wt, strict=True):
            total = w.sum() + t
            reach = [v for v in np.unique(s) if w[s <= v].sum() / total >= 0.8]
            assert value == (min(reach) if reach else math.inf)


def test_weighted_quantile_monotone_in_alpha_and_test_weight() -> None:
    rng = np.random.default_rng(3)
    s, w = rng.normal(size=80), rng.exponential(size=80)
    by_alpha = [weighted_conformal_quantile(s, w, 1.0, a)[0] for a in (0.02, 0.05, 0.1, 0.3)]
    assert all(a >= b for a, b in zip(by_alpha, by_alpha[1:], strict=False))
    # A heavier test point puts more mass at +inf, so its threshold cannot decrease.
    q = weighted_conformal_quantile(s, w, np.linspace(0, 40, 200), 0.1)
    assert (np.diff(q[np.isfinite(q)]) >= 0).all()
    assert np.isinf(q[-1])


def test_weighted_quantile_degenerate_weights() -> None:
    assert np.isinf(weighted_conformal_quantile([0.1, 0.2], [0.0, 0.0], 0.0, 0.1)[0])
    assert np.isinf(weighted_conformal_quantile([], [], 1.0, 0.1)[0])
    with pytest.raises(ValueError):
        weighted_conformal_quantile([0.1], [-1.0], 1.0, 0.1)
    with pytest.raises(ValueError):
        weighted_conformal_quantile([0.1], [np.inf], 1.0, 0.1)
