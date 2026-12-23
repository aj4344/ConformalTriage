"""Experiment 1: realized coverage given the calibration set follows Beta(k, n+1-k).

Each trial draws a new calibration set from the clinical DGP, computes the LAC threshold for
a fixed logistic model, and evaluates coverage. With m test points the observed coverage is
Beta-Binomial, not Beta, so the Beta law is tested with coverage read off a pool of two
million independent points (sampling s.d. about 0.0002). The finite-m law is checked
separately through its mean and variance with m = 500 test points per trial.

One Kolmogorov-Smirnov p-value is itself random: under a true null it is Uniform(0, 1). The
whole test is therefore repeated 100 times per calibration size on independent streams, and
the share of p-values below 0.05 is reported next to the three headline p-values. The model
and the evaluation pool are shared by all repeats. In the 100 repeats at n = 100 the p-values
look non-uniform, so a follow-up of 1,000 repeats at that size, on new streams, separates
chance from a defect. Both outcomes are saved.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from common import (
    ALPHA,
    OKABE_ITO,
    STREAM_BETA,
    ClinicalShiftDGP,
    child_rng,
    parallel,
    save_figure,
    save_results,
    set_style,
)
from scipy import stats

from conformal_triage.models import BaseClassifier, fit_classifier
from conformal_triage.quantiles import beta_coverage_params, conformal_quantile

N_CAL = (100, 300, 1000)
TRIALS = 1000
POOL_CHUNKS, POOL_CHUNK_SIZE = 20, 100_000
M_TEST = 500
KS_REPEATS, KS_FOLLOWUP_REPEATS, KS_LEVEL = 100, 1000, 0.05


def _scores(model: BaseClassifier, n: int, *key: int) -> np.ndarray:
    x, y = ClinicalShiftDGP().sample(n, child_rng(STREAM_BETA, *key))
    return 1.0 - model.predict_proba(x)[np.arange(n), y]


def _coverage(model: BaseClassifier, pool: np.ndarray, n: int, *key: int) -> np.ndarray:
    """Realized coverage of ``TRIALS`` independent calibration sets of size ``n``."""
    cal = _scores(model, TRIALS * n, *key).reshape(TRIALS, n)
    q = np.array([conformal_quantile(row, ALPHA) for row in cal])
    return np.searchsorted(pool, q, side="right") / pool.size


def _repeat_pvalue(model: BaseClassifier, pool: np.ndarray, stream: int, i: int,
                   repeat: int) -> float:
    law = beta_coverage_params(N_CAL[i], ALPHA)
    coverage = _coverage(model, pool, N_CAL[i], stream, i, repeat)
    return float(stats.kstest(coverage, stats.beta(law.a, law.b).cdf).pvalue)


def ks_repeats(model: BaseClassifier, pool: np.ndarray) -> dict[str, Any]:
    """Repeat the whole test and summarize the distribution of its p-values."""
    jobs = [(model, pool, 5, i, r) for i in range(len(N_CAL)) for r in range(KS_REPEATS)]
    p = np.array(parallel(_repeat_pvalue, jobs)).reshape(len(N_CAL), KS_REPEATS)
    followup = np.array(parallel(
        _repeat_pvalue, [(model, pool, 6, 0, r) for r in range(KS_FOLLOWUP_REPEATS)]))

    def describe(values: np.ndarray) -> dict[str, Any]:
        uniform = stats.kstest(values, "uniform")
        below = int(np.sum(values < KS_LEVEL))
        lo, hi = stats.binom.interval(0.95, values.size, KS_LEVEL)
        return {
            "n_repeats": values.size, "n_below": below, "fraction_below": below / values.size,
            "null_count_low": int(lo), "null_count_high": int(hi),
            "uniformity_ks_statistic": uniform.statistic,
            "uniformity_ks_pvalue": uniform.pvalue,
        }

    return {
        "level": KS_LEVEL, "pooled": describe(p.ravel()),
        "by_n": [{"n_cal": n, **describe(row), "pvalues": row}
                 for n, row in zip(N_CAL, p, strict=True)],
        "followup": {"n_cal": N_CAL[0], **describe(followup), "pvalues": followup},
    }


def run() -> dict[str, Any]:
    dgp = ClinicalShiftDGP()
    x_train, y_train = dgp.sample(2000, child_rng(STREAM_BETA, 0))
    x_val, y_val = dgp.sample(500, child_rng(STREAM_BETA, 1))
    model = fit_classifier("logistic", x_train, y_train, x_val, y_val, dgp.n_classes)
    pool = np.sort(np.concatenate(
        parallel(_scores, [(model, POOL_CHUNK_SIZE, 2, c) for c in range(POOL_CHUNKS)])
    ))

    results = []
    for i, n in enumerate(N_CAL):
        cal = _scores(model, TRIALS * n, 3, i).reshape(TRIALS, n)
        test = _scores(model, TRIALS * M_TEST, 4, i).reshape(TRIALS, M_TEST)
        q = np.array([conformal_quantile(row, ALPHA) for row in cal])
        coverage = np.searchsorted(pool, q, side="right") / pool.size
        finite = (test <= q[:, None]).mean(axis=1)
        law = beta_coverage_params(n, ALPHA)
        ks = stats.kstest(coverage, stats.beta(law.a, law.b).cdf)
        finite_var = law.variance + (law.mean * (1 - law.mean) - law.variance) / M_TEST
        results.append({
            "n_cal": n, "k": law.a, "beta_a": law.a, "beta_b": law.b,
            "theory_mean": law.mean, "theory_std": np.sqrt(law.variance),
            "empirical_mean": coverage.mean(), "empirical_std": coverage.std(ddof=1),
            "ks_statistic": ks.statistic, "ks_pvalue": ks.pvalue,
            "finite_test_m": M_TEST, "finite_test_mean": finite.mean(),
            "finite_test_std": finite.std(ddof=1), "finite_test_theory_std": np.sqrt(finite_var),
            "coverage": coverage,
        })
    config = {"alpha": ALPHA, "trials": TRIALS, "pool_size": pool.size, "score": "lac",
              "model": "logistic", "ks_repeats": KS_REPEATS}
    out = save_results("exp1_beta_coverage_law", config, {
        "rows": results, "bonferroni_level": KS_LEVEL / len(N_CAL),
        "ks_repeats": ks_repeats(model, pool)})
    plot(out["rows"])
    return out


def plot(rows: list[dict[str, Any]]) -> None:
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(5.0, 2.2), sharex=True)
    grid = np.linspace(0.78, 0.99, 600)
    for ax, r in zip(axes, rows, strict=True):
        ax.hist(r["coverage"], bins=30, density=True, color=OKABE_ITO["sky"],
                edgecolor="white", linewidth=0.4, label="Realized coverage")
        ax.plot(grid, stats.beta(r["beta_a"], r["beta_b"]).pdf(grid), color=OKABE_ITO["black"],
                label="Beta density")
        ax.axvline(1 - ALPHA, color=OKABE_ITO["vermillion"], linestyle="--", linewidth=1.1,
                   label=r"$1-\alpha$")
        ax.set_title(rf"$n={r['n_cal']}$" "\n" rf"Beta$({r['beta_a']},\,{r['beta_b']})$")
        ax.text(0.03, 0.96, f"$D={r['ks_statistic']:.3f}$\n$p={r['ks_pvalue']:.2f}$",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlim(0.78, 0.99)
        ax.set_xticks([0.8, 0.85, 0.9, 0.95], ["0.8", "", "0.9", ""])
        ax.set_ylim(0, 1.3 * max(p.get_height() for p in ax.patches))
    axes[0].set_ylabel("Density")
    axes[1].set_xlabel("Coverage given calibration set")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    save_figure(fig, "fig1_beta_coverage_law")


if __name__ == "__main__":
    run()
