"""Experiment 3: conformal risk control of the asymmetric under-triage loss.

Three ways to use a risk budget a:

* CRC at alpha_risk = a (guarantee: expected loss at most a);
* split CP at alpha = a. The loss never exceeds the miscoverage indicator, so its expected
  loss is at most a as well, with slack because errors of low severity are counted in full;
* naive cumulative softmax: smallest top-probability set with raw mass at least 1 - a, taking
  the unscaled model probabilities at face value (no guarantee).

CRC is nearly tight, so its distance to the target is smaller than the Monte Carlo error of
200 splits. For the gap panel, every trial therefore also redraws the calibration/test cut of
its held-out pool 25 times with the model fixed, and averages the test risk over the redraws.
Standard errors use the 200 trial means.
"""

from __future__ import annotations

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

from conformal_triage.predictors import ConformalRiskController, SplitConformalPredictor
from conformal_triage.scores import UnderTriageLoss, aps_scores

ALPHA_RISK = tuple(round(0.01 * i, 2) for i in range(1, 16))
ETA = 0.1
N_RESHUFFLES = 25
METHODS = {
    "crc": ("Conformal risk control", "blue", "o", "-"),
    "split": ("Split CP (LAC)", "orange", "s", "--"),
    "naive": ("Naive cumulative softmax", "grey", "x", ":"),
}


def naive_sets(probs: np.ndarray, mass: float) -> np.ndarray:
    """Smallest top-probability set with cumulative probability at least ``mass``."""
    return aps_scores(probs) - probs < mass


def one_trial(key: str, trial: int) -> dict[str, dict[str, list[float]]]:
    t = prepare_trial(key, trial)
    loss = UnderTriageLoss.default(t.data.n_classes, ETA)
    raw = t.model.predict_uncalibrated(t.data.x[t.splits.test])
    out: dict[str, dict[str, list[float]]] = {
        m: {"risk": [], "size": [], "under_triage": []} for m in METHODS
    }
    for a in ALPHA_RISK:
        sets = {
            "crc": ConformalRiskController(a, loss).calibrate(t.p_cal, t.y_cal).predict(t.p_test),
            "split": SplitConformalPredictor(a).calibrate(t.p_cal, t.y_cal).predict(t.p_test),
            "naive": naive_sets(raw, 1 - a),
        }
        for m, s in sets.items():
            values = loss(s, t.y_test)
            out[m]["risk"].append(float(values.mean()))
            out[m]["size"].append(float(s.sum(axis=1).mean()))
            out[m]["under_triage"].append(
                float(np.mean(np.isclose(values, loss.severity_weights[t.y_test])))
            )

    p = np.vstack([t.p_cal, t.p_test])
    y = np.concatenate([t.y_cal, t.y_test])
    rng, n = method_rng(key, trial, 300), t.y_cal.size
    risk = np.zeros((N_RESHUFFLES, len(ALPHA_RISK)))
    for r in range(N_RESHUFFLES):
        order = rng.permutation(y.size)
        cal, test = order[:n], order[n:]
        for j, a in enumerate(ALPHA_RISK):
            crc = ConformalRiskController(a, loss).calibrate(p[cal], y[cal])
            risk[r, j] = loss(crc.predict(p[test]), y[test]).mean()
    out["crc"]["risk_reshuffled"] = risk.mean(axis=0).tolist()
    return out


def run(
    keys: list[str] | None = None,
    name: str = "exp3_conformal_risk_control",
    figure: str = "fig3_crc_undertriage_risk",
) -> dict[str, Any]:
    """Run on ``keys`` (default: the benchmarks) and write one result file and one figure."""
    results: dict[str, Any] = {}
    for key in keys or available_datasets():
        trials = parallel(one_trial, [(key, t) for t in range(N_TRIALS)])
        methods = {m: summarize_records([t[m] for t in trials]) for m in METHODS}
        for m in methods.values():
            m["n_above_target"] = int(sum(
                r["mean"] > a for r, a in zip(m["risk"], ALPHA_RISK, strict=True)))
        first = prepare_trial(key, 0)
        k = first.data.n_classes
        methods["crc"]["n_above_target_reshuffled"] = int(sum(
            r["mean"] > a for r, a in zip(methods["crc"]["risk_reshuffled"], ALPHA_RISK,
                                          strict=True)))
        results[key] = {
            "title": SPECS[key].title, "alpha_risk": ALPHA_RISK, "methods": methods,
            "n_cal": first.y_cal.size,
            "severity_weights": UnderTriageLoss.default(k, ETA).severity_weights,
        }
    out = save_results(name,
                       {"trials": N_TRIALS, "eta": ETA, "score": "lac",
                        "reshuffles_per_trial": N_RESHUFFLES}, results)
    plot(out, figure)
    return out


def plot(results: dict[str, Any], figure: str) -> None:
    set_style()
    fig, axes = plt.subplots(len(results), 3, figsize=(7.4, 0.5 + 1.75 * len(results)),
                             sharex=True, sharey="col", squeeze=False)
    for (ax, bx, cx), res in zip(axes, results.values(), strict=True):
        a = np.array(res["alpha_risk"])
        for m, (label, color, marker, line) in METHODS.items():
            for panel, metric in ((ax, "risk"), (cx, "size")):
                mean = np.array([v["mean"] for v in res["methods"][m][metric]])
                half = 1.96 * np.array([v["se"] for v in res["methods"][m][metric]])
                panel.fill_between(a, mean - half, mean + half, color=OKABE_ITO[color],
                                   alpha=0.25, linewidth=0)
                panel.plot(a, mean, color=OKABE_ITO[color], marker=marker, linestyle=line,
                           markersize=3.5, linewidth=1.2, label=label)
        ax.plot([0, 0.155], [0, 0.155], color="black", linewidth=1.0,
                label=r"Risk $= \alpha_{\mathrm{risk}}$")
        reshuffled = res["methods"]["crc"]["risk_reshuffled"]
        gap = 1e3 * (np.array([v["mean"] for v in reshuffled]) - a)
        half = 1.96e3 * np.array([v["se"] for v in reshuffled])
        bx.fill_between(a, gap - half, gap + half, color=OKABE_ITO["blue"], alpha=0.25,
                        linewidth=0)
        bx.plot(a, gap, color=OKABE_ITO["blue"], marker="o", markersize=3.5, linewidth=1.2)
        bx.axhline(0, color="black", linewidth=1.0)
        bx.axhline(-2e3 / (res["n_cal"] + 1), color="black", linewidth=1.0, linestyle="--",
                   label=r"Tightness bound $-2B/(n+1)$")
        ax.set_ylim(0, 0.16)
        ax.set_yticks([0, 0.05, 0.10, 0.15])
        ax.set_xlim(0, 0.155)
        ax.set_xticks([0, 0.05, 0.10, 0.15])
        ax.set_ylabel(shown_title(res["title"]))
    axes[0][0].set_title("(a) Test risk")
    axes[0][1].set_title(r"(b) CRC risk $-\ \alpha_{\mathrm{risk}}$ ($\times 10^{-3}$)")
    axes[0][2].set_title("(c) Mean set size")
    for panel in axes[-1]:
        panel.set_xlabel(r"Target risk $\alpha_{\mathrm{risk}}$")
    handles, labels = axes[0][0].get_legend_handles_labels()
    extra = axes[0][1].get_legend_handles_labels()
    fig.legend(handles + extra[0], labels + extra[1], loc="outside lower center", ncol=3)
    save_figure(fig, figure)


if __name__ == "__main__":
    run()
