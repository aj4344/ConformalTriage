"""Experiment 4: covariate shift, oracle and estimated weighted conformal prediction.

Synthetic arm: exponential tilting of the clinical DGP, where the density ratio is known.
Magnitudes 1.8 and 2.4 extend the main range to expose the collapse of the effective sample
size.

Real arm (UCI CTG): cohorts are defined by baseline fetal heart rate (column LB), with "high"
the upper third. In the overlapping design the target is enriched in the high cohort by
thinning normal-cohort test points, so the ratio is a known two-valued function of LB. In the
disjoint design the source holds only normal and the target only high-baseline exams, which
violates the support condition of weighted conformal prediction; no oracle exists.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from common import (
    ALPHA,
    N_TRIALS,
    OKABE_ITO,
    STREAM_COHORT,
    STREAM_SHIFT,
    ClinicalShiftDGP,
    child_rng,
    parallel,
    save_figure,
    save_results,
    set_style,
    summarize_records,
    trial_dataset,
)

from conformal_triage.models import fit_classifier
from conformal_triage.predictors import SplitConformalPredictor, WeightedShiftConformalPredictor

MAGNITUDES = (0.0, 0.3, 0.6, 0.9, 1.2, 1.8, 2.4)
MAIN_RANGE_MAX = 1.2
# Older patients with more abnormal vitals; the subgroup flag is not tilted.
DIRECTION = np.array([1.0, 0.3, 0.3, 0.0, 0.3, 0.0])
DIRECTION = DIRECTION / np.linalg.norm(DIRECTION)
N_TRAIN, N_VAL, N_CAL, N_TEST = 2000, 500, 1000, 2000
MAX_WEIGHT = 10.0
HIGH_QUANTILE = 2 / 3
TARGET_HIGH_FRACTION = 0.8

METHODS = {
    "split": ("Split CP (unweighted)", "vermillion", "s", "--"),
    "oracle": ("Weighted CP, oracle ratio", "blue", "o", "-"),
    "estimated": ("Weighted CP, estimated ratio", "green", "^", "-."),
}


def _evaluate(p_cal, y_cal, x_cal, p_test, y_test, x_test, oracle) -> dict[str, Any]:
    """Coverage, size and effective sample size of each method on one trial."""
    rows = np.arange(y_test.size)
    out: dict[str, Any] = {}
    sets = SplitConformalPredictor(ALPHA).calibrate(p_cal, y_cal).predict(p_test)
    out["split"] = {"coverage": sets[rows, y_test].mean(), "size": sets.sum(axis=1).mean()}
    variants = {
        "estimated": WeightedShiftConformalPredictor(ALPHA),
        "estimated_clipped": WeightedShiftConformalPredictor(ALPHA, max_weight=MAX_WEIGHT),
    }
    if oracle is not None:
        variants["oracle"] = WeightedShiftConformalPredictor(ALPHA, oracle)
    for name, cp in variants.items():
        cp.calibrate(p_cal, y_cal, x_cal, x_test)
        sets = cp.predict(p_test, x_test)
        out[name] = {
            "coverage": sets[rows, y_test].mean(), "size": sets.sum(axis=1).mean(),
            "ess_fraction": cp.n_eff_ / y_cal.size,
            "infinite_rate": np.isinf(cp.thresholds_).mean(),
        }
    return out


def dgp_trial(magnitude: float, trial: int) -> dict[str, Any]:
    # The stream ignores the magnitude, so all magnitudes share source data in a trial.
    dgp = ClinicalShiftDGP()
    rng = child_rng(STREAM_SHIFT, trial)
    beta = magnitude * DIRECTION
    (x_tr, y_tr), (x_va, y_va), (x_ca, y_ca) = (dgp.sample(n, rng) for n in
                                               (N_TRAIN, N_VAL, N_CAL))
    x_te, y_te = dgp.sample(N_TEST, rng, beta)
    model = fit_classifier("logistic", x_tr, y_tr, x_va, y_va, dgp.n_classes)
    return _evaluate(model.predict_proba(x_ca), y_ca, x_ca, model.predict_proba(x_te), y_te, x_te,
                     lambda x: dgp.density_ratio(x, beta))


def ctg_trial(design: str, trial: int) -> dict[str, Any]:
    data, sp = trial_dataset("ctg", trial)
    lb = data.x[:, data.feature_names.index("LB")]
    # The cohort definition uses the covariate only, never the label.
    cut = np.quantile(lb, HIGH_QUANTILE)
    high = lb > cut
    rng = child_rng(STREAM_COHORT, trial)
    train, val, cal, test = sp.train, sp.val, sp.cal, sp.test
    oracle = None
    if design == "overlap":
        share = high.mean()
        keep_normal = share / (1 - share) * (1 - TARGET_HIGH_FRACTION) / TARGET_HIGH_FRACTION
        test = test[high[test] | (rng.random(test.size) < keep_normal)]
        lb_col = data.feature_names.index("LB")

        def oracle(x: np.ndarray) -> np.ndarray:
            return np.where(x[:, lb_col] > cut, 1.0, keep_normal)
    elif design == "disjoint":
        train, val, cal = (s[~high[s]] for s in (train, val, cal))
        test = test[high[test]]
    model = fit_classifier("gbdt", data.x[train], data.y[train], data.x[val], data.y[val],
                           data.n_classes, trial)
    return _evaluate(model.predict_proba(data.x[cal]), data.y[cal], data.x[cal],
                     model.predict_proba(data.x[test]), data.y[test], data.x[test], oracle)


def run() -> dict[str, Any]:
    dgp = ClinicalShiftDGP()
    synthetic = []
    for mag in MAGNITUDES:
        trials = parallel(dgp_trial, [(mag, t) for t in range(N_TRIALS)])
        synthetic.append({
            "magnitude": mag,
            "ess_theory": dgp.asymptotic_ess_fraction(mag * DIRECTION),
            "methods": {m: summarize_records([t[m] for t in trials]) for m in trials[0]},
        })
    real = {}
    for design in ("none", "overlap", "disjoint"):
        trials = parallel(ctg_trial, [(design, t) for t in range(N_TRIALS)])
        real[design] = {m: summarize_records([t[m] for t in trials]) for m in trials[0]}
    config = {
        "alpha": ALPHA, "trials": N_TRIALS, "magnitudes": MAGNITUDES,
        "n_train": N_TRAIN, "n_val": N_VAL, "n_cal": N_CAL, "n_test": N_TEST,
        "direction": DIRECTION, "max_weight_clipped": MAX_WEIGHT,
        "ctg_high_quantile": HIGH_QUANTILE, "ctg_target_high_fraction": TARGET_HIGH_FRACTION,
    }
    out = save_results("exp4_covariate_shift", config, {"dgp": synthetic, "ctg": real})
    plot(out)
    return out


def plot(results: dict[str, Any]) -> None:
    set_style()
    rows = results["dgp"]
    mags = np.array([r["magnitude"] for r in rows])
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(8.6, 3.1),
                                     gridspec_kw={"width_ratios": [1.35, 1.1, 1.0]})
    for m, (label, color, marker, line) in METHODS.items():
        mean = np.array([r["methods"][m]["coverage"]["mean"] for r in rows])
        std = np.array([r["methods"][m]["coverage"]["std"] for r in rows])
        ax.fill_between(mags, mean - std, np.minimum(mean + std, 1), color=OKABE_ITO[color],
                        alpha=0.15, linewidth=0)
        ax.plot(mags, mean, color=OKABE_ITO[color], marker=marker, linestyle=line, label=label)
    ax.axhline(1 - ALPHA, color="black", linewidth=1.0, linestyle=(0, (4, 3)),
               label=r"$1-\alpha$")
    ax.set_title(r"(a) Simulated data (mean $\pm$ s.d.)")
    ax.set_ylabel("Coverage on shifted target")

    for m in ("oracle", "estimated"):
        label, color, marker, line = METHODS[m]
        bx.plot(mags, [r["methods"][m]["ess_fraction"]["mean"] for r in rows],
                color=OKABE_ITO[color], marker=marker, linestyle=line)
    fine = np.linspace(0, mags[-1], 200)
    dgp = ClinicalShiftDGP()
    bx.plot(fine, [dgp.asymptotic_ess_fraction(f * DIRECTION) for f in fine], color="black",
            linewidth=1.0, label=r"Theory, $e^{-\beta^{\top}\Sigma\beta}$")
    bx.set_yscale("log")
    bx.set_title("(b) Effective sample size")
    bx.set_ylabel(r"$n_{\mathrm{eff}}/n$ (log scale)")
    bx.legend(loc="lower left")
    for a in (ax, bx):
        a.set_xlabel(r"Shift magnitude $\|\beta\|_2$")
        a.set_xticks(mags)

    designs = {"none": "No\nshift", "overlap": "Overlapping\ncohorts",
               "disjoint": "Disjoint\ncohorts"}
    for off, (m, (_, color, marker, _)) in zip((-0.2, 0.0, 0.2), METHODS.items(), strict=True):
        pts = [(i + off, results["ctg"][d][m]["coverage"]) for i, d in enumerate(designs)
               if m in results["ctg"][d]]
        cx.errorbar([p[0] for p in pts], [p[1]["mean"] for p in pts],
                    yerr=[p[1]["std"] for p in pts], fmt=marker, color=OKABE_ITO[color],
                    elinewidth=1.0)
    cx.axhline(1 - ALPHA, color="black", linewidth=1.0, linestyle=(0, (4, 3)))
    cx.set_xticks(range(3), designs.values())
    cx.set_xlim(-0.5, 2.5)
    cx.grid(axis="x", visible=False)
    cx.set_title("(c) UCI CTG, baseline-FHR shift")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    save_figure(fig, "fig4_covariate_shift_recovery")


if __name__ == "__main__":
    run()
