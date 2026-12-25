"""Experiment 2: class-conditional coverage of marginal and Mondrian conformal prediction."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from common import (
    ALPHA,
    N_TRIALS,
    OKABE_ITO,
    SPECS,
    ClinicalShiftDGP,
    available_datasets,
    method_rng,
    parallel,
    prepare_trial,
    save_figure,
    save_results,
    set_style,
    shown_title,
    summarize_records,
    trial_dataset,
)

from conformal_triage.bounds import (
    expected_calibration_error,
    set_diagnostics,
    top_label_brier,
)
from conformal_triage.data import CTG_METADATA, Dataset, make_grouped_splits
from conformal_triage.models import fit_base_pipeline
from conformal_triage.predictors import MondrianConformalPredictor, SplitConformalPredictor
from conformal_triage.quantiles import min_calibration_size
from conformal_triage.scores import ScoreFunction, select_raps_hyperparameters

METHODS = {
    "argmax": "Softmax argmax",
    "lac": "Marginal LAC",
    "aps": "Marginal APS",
    "raps": "Marginal RAPS",
    "mondrian": "Mondrian LAC",
    "mondrian_clinical": "Mondrian LAC, clinical",
}
STYLE = {
    "argmax": ("grey", "x"), "lac": ("orange", "o"), "aps": ("sky", "s"),
    "raps": ("purple", "D"), "mondrian": ("blue", "^"), "mondrian_clinical": ("green", "v"),
}
MODELS = ("logistic", "gbdt", "mlp")
ABLATION_TRIALS = 50
SSCV_MIN_COUNT = 20


def one_trial(key: str, trial: int) -> dict[str, dict[str, Any]]:
    """All methods on one split. Set sizes, coverage and diagnostics per method."""
    t = prepare_trial(key, trial)
    k = t.data.n_classes
    clinical = dict(enumerate(SPECS[key].alpha_clinical))
    chosen = select_raps_hyperparameters(t.p_val, t.y_val, ALPHA, method_rng(key, trial, 0))
    uniform = np.full(k, ALPHA)
    out: dict[str, dict[str, Any]] = {}

    argmax_sets = np.zeros_like(t.p_test, dtype=bool)
    argmax_sets[np.arange(t.y_test.size), t.p_test.argmax(axis=1)] = True
    out["argmax"] = set_diagnostics(argmax_sets, t.y_test, uniform, ALPHA, SSCV_MIN_COUNT)
    marginal = {
        "lac": ScoreFunction("lac"),
        "aps": ScoreFunction("aps", randomized=True),
        "raps": ScoreFunction("raps", randomized=True, lam=chosen.lam, k_reg=chosen.k_reg),
    }
    for i, (name, score) in enumerate(marginal.items(), start=1):
        cp = SplitConformalPredictor(ALPHA, score, method_rng(key, trial, i))
        sets = cp.calibrate(t.p_cal, t.y_cal).predict(t.p_test)
        out[name] = set_diagnostics(sets, t.y_test, uniform, ALPHA, SSCV_MIN_COUNT)
    for name, alpha in (("mondrian", ALPHA), ("mondrian_clinical", clinical)):
        mo = MondrianConformalPredictor(alpha).calibrate(t.p_cal, t.y_cal)
        sets = mo.predict(t.p_test)
        out[name] = set_diagnostics(sets, t.y_test, mo.alphas_, ALPHA, SSCV_MIN_COUNT)
        out[name]["saturated"] = [float(v) for v in mo.saturated_]
    out["calibration_counts"] = {"count": np.bincount(t.y_cal, minlength=k).tolist()}
    return out


def ablation_trial(key: str, model: str, trial: int) -> dict[str, float]:
    """Base-model quality, temperature scaling and its effect on class-0 coverage."""
    t = prepare_trial(key, trial, model)  # type: ignore[arg-type]
    raw = t.model.predict_uncalibrated(t.data.x[t.splits.test])
    lac = SplitConformalPredictor(ALPHA).calibrate(t.p_cal, t.y_cal).predict(t.p_test)
    mon = MondrianConformalPredictor(ALPHA).calibrate(t.p_cal, t.y_cal).predict(t.p_test)
    top = t.y_test == 0
    return {
        "accuracy": float(np.mean(raw.argmax(axis=1) == t.y_test)),
        "temperature": t.model.scaler.temperature_,
        "ece_raw": expected_calibration_error(raw, t.y_test),
        "ece_scaled": expected_calibration_error(t.p_test, t.y_test),
        "brier_raw": top_label_brier(raw, t.y_test),
        "brier_scaled": top_label_brier(t.p_test, t.y_test),
        "class0_coverage_lac": float(lac[top, 0].mean()),
        "class0_coverage_mondrian": float(mon[top, 0].mean()),
        "size_lac": float(lac.sum(axis=1).mean()),
        "size_mondrian": float(mon.sum(axis=1).mean()),
    }


def date_grouped_trial(key: str, trial: int) -> dict[str, float]:
    """Sensitivity check: whole acquisition dates, hence whole recordings, per split."""
    data, _ = trial_dataset(key, trial)
    assert data.groups is not None
    sp = make_grouped_splits(data.groups, method_rng(key, trial, 50), SPECS[key].fractions)
    clf = fit_base_pipeline(SPECS[key].model, data.x, data.y, sp, data.n_classes, trial)
    p_cal, p_test = clf.predict_proba(data.x[sp.cal]), clf.predict_proba(data.x[sp.test])
    y_cal, y_test = data.y[sp.cal], data.y[sp.test]
    out = {"accuracy": float(np.mean(p_test.argmax(axis=1) == y_test))}
    for name, cp in (("lac", SplitConformalPredictor(ALPHA)),
                     ("mondrian", MondrianConformalPredictor(ALPHA))):
        sets = cp.calibrate(p_cal, y_cal).predict(p_test)
        diag = set_diagnostics(sets, y_test, ALPHA, ALPHA)
        out[f"{name}_coverage"] = diag["coverage"]  # type: ignore[assignment]
        out[f"{name}_pathologic_coverage"] = diag["class_coverage"][0]  # type: ignore[index]
        out[f"{name}_size"] = diag["mean_size"]  # type: ignore[assignment]
    return out


def describe_dataset(key: str, data: Dataset) -> dict[str, Any]:
    """Size of the benchmark, with the provenance of anything not computed from the data."""
    out: dict[str, Any] = {"rows": data.y.size, "features": data.x.shape[1]}
    if key == "ctg":
        assert data.groups is not None
        out |= {"acquisition_dates": np.unique(data.groups).size, **CTG_METADATA}
    return out


def calibration_counts(trials: list[dict[str, Any]], names: tuple[str, ...]) -> dict[str, Any]:
    """Mean, minimum and maximum number of calibration points per class over the splits."""
    counts = np.array([t["calibration_counts"]["count"] for t in trials])
    return {name.lower(): {"mean": c.mean(), "min": c.min(), "max": c.max()}
            for name, c in zip(names, counts.T, strict=True)}


def run() -> dict[str, Any]:
    results: dict[str, Any] = {}
    for key in available_datasets():
        trials = parallel(one_trial, [(key, t) for t in range(N_TRIALS)])
        data = prepare_trial(key, 0).data
        results[key] = {
            "title": SPECS[key].title, "class_names": data.class_names,
            "dataset": describe_dataset(key, data),
            "calibration_counts": calibration_counts(trials, data.class_names),
            "min_calibration_size": [min_calibration_size(a) for a in SPECS[key].alpha_clinical],
            "class_frequencies": np.bincount(data.y, minlength=data.n_classes) / data.y.size,
            "alpha_clinical": SPECS[key].alpha_clinical, "model": SPECS[key].model,
            "methods": {m: summarize_records([t[m] for t in trials]) for m in METHODS},
            "ablation": {
                m: summarize_records(
                    parallel(ablation_trial, [(key, m, t) for t in range(ABLATION_TRIALS)])
                )
                for m in MODELS
            },
        }
        if data.groups is not None:
            results[key]["date_grouped"] = summarize_records(
                parallel(date_grouped_trial, [(key, t) for t in range(N_TRIALS)])
            )
    config = {
        "alpha": ALPHA, "trials": N_TRIALS, "ablation_trials": ABLATION_TRIALS,
        "sscv_min_count": SSCV_MIN_COUNT, "splits": {k: SPECS[k].fractions for k in results},
        "split_sizes": {k: [idx.size for idx in trial_dataset(k, 0)[1].as_dict().values()]
                        for k in results},
        "dgp_prevalence": ClinicalShiftDGP().prevalence,
    }
    out = save_results("exp2_marginal_vs_mondrian", config, results)
    plot(out)
    return out


def plot(results: dict[str, Any], figure: str = "fig2_class_conditional_coverage") -> None:
    set_style()
    keys = list(results)
    widths = [len(results[k]["class_names"]) for k in keys]
    fig, axes = plt.subplots(1, len(keys), figsize=(1.0 + 0.95 * sum(widths), 3.3), sharey=True,
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    offsets = np.linspace(-0.32, 0.32, len(METHODS))
    for ax, key in zip(axes[0], keys, strict=True):
        res = results[key]
        k = len(res["class_names"])
        for off, (m, label) in zip(offsets, METHODS.items(), strict=True):
            cov = res["methods"][m]["class_coverage"]
            color, marker = STYLE[m]
            ax.errorbar(np.arange(k) + off, [c["mean"] for c in cov], yerr=[c["std"] for c in cov],
                        fmt=marker, color=OKABE_ITO[color], elinewidth=1.0, markersize=4.8,
                        label=label)
        ax.axhline(1 - ALPHA, color="black", linestyle="--", linewidth=1.0,
                   label=r"$1-\alpha = 0.90$")
        for c, a in enumerate(res["alpha_clinical"]):
            ax.plot([c + offsets[-1] - 0.09, c + offsets[-1] + 0.09], [1 - a] * 2,
                    color="black", linewidth=1.6, solid_capstyle="butt",
                    label=r"Clinical target $1-\alpha_y$" if c == 0 else None)
        freq = res["class_frequencies"]
        ax.set_xticks(range(k), [f"{n}\n({f:.1%})" for n, f in
                                 zip(res["class_names"], freq, strict=True)])
        ax.set_title(shown_title(res["title"]))
        ax.grid(axis="x", visible=False)
    lowest = min(c["mean"] - c["std"] for r in results.values() for m in r["methods"].values()
                 for c in m["class_coverage"])
    axes[0][0].set_ylim(lowest - 0.02, 1.02)
    axes[0][0].set_ylabel(r"Coverage given true class (mean $\pm$ s.d.)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    save_figure(fig, figure)


if __name__ == "__main__":
    run()
