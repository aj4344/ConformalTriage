"""Experiment 5: automation rate against undetected high-acuity miss rate.

A miss is a high-acuity patient routed to auto-accept. The Clopper-Pearson bound needs
i.i.d. trials, so it is computed inside each test split and then averaged over splits; misses
are never pooled across splits that reuse the same patients.

Two softmax baselines are kept apart. The primary one tunes its threshold on D_cal, the split
that also calibrates the conformal methods, and is then evaluated once on D_test. The other
sweeps a fixed grid of thresholds on D_test; choosing a point on that curve needs the test
labels, so it is a hindsight reference and not a policy that could be deployed.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from common import (
    N_TRIALS,
    OKABE_ITO,
    SPECS,
    available_datasets,
    method_rng,
    parallel,
    prepare_trial,
    save_figure,
    save_results,
    set_style,
    shown_title,
    summarize_records,
)

from conformal_triage.escalation import (
    evaluate_routing,
    pareto_front,
    route_sets,
    route_softmax,
    tune_softmax_threshold,
)
from conformal_triage.predictors import (
    ConformalRiskController,
    MondrianConformalPredictor,
    SplitConformalPredictor,
)
from conformal_triage.scores import ScoreFunction, UnderTriageLoss

ALPHAS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
TAUS = (0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5)  # strict to lax, like ALPHAS
DELTA = 0.05
ETA = 0.1
METHODS = {
    "softmax_tuned": (r"Softmax threshold, tuned on $D_{\mathrm{cal}}$", "vermillion", "D", "-"),
    "softmax_hindsight": ("Softmax Threshold (hindsight oracle, non-deployable)",
                          "grey", "x", ":"),
    "marginal_aps": ("Marginal APS", "orange", "s", "--"),
    "mondrian_aps": ("Mondrian APS", "blue", "^", "-"),
    "crc": ("Conformal risk control", "green", "o", "-."),
}
METRICS = ("auto_rate", "alert_rate", "escalate_rate", "miss_rate", "miss_ucb")


def one_trial(key: str, trial: int) -> dict[str, dict[str, list[float]]]:
    t = prepare_trial(key, trial)
    high = t.data.high_acuity
    aps = ScoreFunction("aps", randomized=True)
    loss = UnderTriageLoss.default(t.data.n_classes, ETA)
    routes: dict[str, list[np.ndarray]] = {
        "softmax_tuned": [
            route_softmax(t.p_test, tune_softmax_threshold(t.p_cal, t.y_cal, high, a), high)
            for a in ALPHAS
        ],
        "softmax_hindsight": [route_softmax(t.p_test, tau, high) for tau in TAUS],
        "marginal_aps": [], "mondrian_aps": [], "crc": [],
    }
    for i, a in enumerate(ALPHAS):
        predictors = {
            "marginal_aps": SplitConformalPredictor(a, aps, method_rng(key, trial, 100 + i)),
            "mondrian_aps": MondrianConformalPredictor(a, aps, method_rng(key, trial, 200 + i)),
            "crc": ConformalRiskController(a, loss),
        }
        for name, cp in predictors.items():
            sets = cp.calibrate(t.p_cal, t.y_cal).predict(t.p_test)
            routes[name].append(route_sets(sets, high))
    out: dict[str, dict[str, list[float]]] = {}
    for name, rs in routes.items():
        rows = [asdict(evaluate_routing(r, t.y_test, high, DELTA)) for r in rs]
        out[name] = {metric: [row[metric] for row in rows] for metric in METRICS}
    return out


def run(
    keys: list[str] | None = None,
    name: str = "exp5_escalation_pareto",
    figure: str = "fig5_escalation_pareto",
) -> dict[str, Any]:
    """Run on ``keys`` (default: the benchmarks) and write one result file and one figure."""
    results: dict[str, Any] = {}
    for key in keys or available_datasets():
        trials = parallel(one_trial, [(key, t) for t in range(N_TRIALS)])
        methods = {m: summarize_records([t[m] for t in trials]) for m in METHODS}
        points = [(m, i) for m in METHODS for i in range(len(methods[m]["auto_rate"]))]
        front = pareto_front(
            np.array([methods[m]["auto_rate"][i]["mean"] for m, i in points]),
            np.array([methods[m]["miss_rate"][i]["mean"] for m, i in points]),
        )
        for m in METHODS:
            methods[m]["on_pareto_front"] = [
                bool(f) for f, (name, _) in zip(front, points, strict=True) if name == m]
        results[key] = {"title": SPECS[key].title, "methods": methods}
    config = {"alphas": ALPHAS, "taus": TAUS, "softmax_tuning_split": "cal",
              "delta": DELTA, "eta": ETA, "trials": N_TRIALS}
    out = save_results(name, config, results)
    plot(out, figure)
    return out


def plot(results: dict[str, Any], figure: str) -> None:
    set_style()
    fig, axes = plt.subplots(1, len(results), figsize=(2.5 * len(results), 2.9), squeeze=False)
    for ax, res in zip(axes[0], results.values(), strict=True):
        for m, (label, color, marker, line) in METHODS.items():
            auto, miss, ucb = (np.array([v["mean"] for v in res["methods"][m][k]])
                               for k in ("auto_rate", "miss_rate", "miss_ucb"))
            # Points are joined in order of the risk level: automation can fall again at large
            # alpha, when sets become empty, so the curves are not functions of the x-axis.
            # The bound is shaded on the branch up to the maximum automation rate.
            branch = slice(0, int(auto.argmax()) + 1)
            ax.fill_between(auto[branch], miss[branch], ucb[branch], color=OKABE_ITO[color],
                            alpha=0.13, linewidth=0)
            ax.plot(auto, miss, color=OKABE_ITO[color], marker=marker,
                    linestyle=line, linewidth=1.3, markersize=4.5, label=label)
        ax.set_title(shown_title(res["title"]))
        ax.set_xlabel("Automated triage rate")
        ax.set_ylim(0, None)
    axes[0][0].set_ylabel("High-acuity miss rate")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    save_figure(fig, figure)


if __name__ == "__main__":
    run()
