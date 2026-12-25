"""Turn ``results/*.json`` into ``summary.json``, Markdown sections and ``report/results.tex``.

Measured numbers are never typed by hand. The sections of README.md and SUMMARY.md between
``<!-- name:begin -->`` and ``<!-- name:end -->`` are written here from the summary. The report
reads values by key with ``\\res{key}``; an unknown key stops the LaTeX run. ``audit.py`` checks
all three documents.
"""

from __future__ import annotations

import json
from typing import Any

from common import RESULTS, ROOT, shown_title
from render_patients import (
    KTAS_FILES,
    build_patients,
    patient_limitations,
    patients_section,
    summary_text,
    tex_tables,
)

METHODS_EXP2 = {
    "argmax": "Softmax argmax", "lac": "Marginal LAC", "aps": "Marginal APS",
    "raps": "Marginal RAPS", "mondrian": "Mondrian LAC",
    "mondrian_clinical": "Mondrian LAC, clinical levels",
}
METHODS_EXP3 = {"crc": "Conformal risk control", "split": "Split CP (LAC)",
                "naive": "Naive cumulative softmax"}
METHODS_EXP4 = {"split": "Split CP", "oracle": "Weighted CP, oracle ratio",
                "estimated": "Weighted CP, estimated ratio",
                "estimated_clipped": "Weighted CP, estimated ratio, capped at 10"}
METHODS_EXP5 = {"softmax_tuned": "Softmax threshold, tuned on calibration data",
                "softmax_hindsight": "Softmax Threshold (hindsight oracle, non-deployable)",
                "marginal_aps": "Marginal APS",
                "mondrian_aps": "Mondrian APS", "crc": "Conformal risk control"}
EXPERIMENTS = ("exp1_beta_coverage_law", "exp2_marginal_vs_mondrian",
               "exp3_conformal_risk_control", "exp4_covariate_shift", "exp5_escalation_pareto")

Stat = dict[str, float]


def _load() -> dict[str, Any]:
    return {name: json.loads((RESULTS / f"{name}.json").read_text())
            for name in (*EXPERIMENTS, *KTAS_FILES)}


def _without_pvalues(node: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in node.items() if k != "pvalues"}


def build_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Select the headline statistics; every entry is copied from an experiment file."""
    e1, e2, e3, e4, e5 = (raw[n]["results"] for n in EXPERIMENTS)
    cfg3 = {k: v["alpha_risk"] for k, v in e3.items()}
    cfg5 = raw["exp5_escalation_pareto"]["metadata"]["config"]
    out: dict[str, Any] = {
        "settings": {"master_seed": raw[EXPERIMENTS[0]]["metadata"]["master_seed"],
                     **{n.split("_")[0]: raw[n]["metadata"]["config"]
                        for n in EXPERIMENTS}},
        "coverage_law": {
            "rows": [{k: v for k, v in r.items() if k != "coverage"} for r in e1["rows"]],
            "bonferroni_level": e1["bonferroni_level"],
            "ks_repeats": {
                "level": e1["ks_repeats"]["level"], "pooled": e1["ks_repeats"]["pooled"],
                "by_n": [_without_pvalues(r) for r in e1["ks_repeats"]["by_n"]],
                "followup": _without_pvalues(e1["ks_repeats"]["followup"]),
            },
        },
        "class_conditional": {}, "risk_control": {}, "shift": {}, "escalation": {},
    }
    for key, res in e2.items():
        out["class_conditional"][key] = {
            "title": res["title"], "class_names": res["class_names"],
            "class_frequencies": res["class_frequencies"],
            "alpha_clinical": res["alpha_clinical"], "methods": res["methods"],
            "ablation": res["ablation"], "dataset": res["dataset"],
            "calibration_counts": res["calibration_counts"],
            "min_calibration_size": res["min_calibration_size"],
            "date_grouped": res.get("date_grouped"),
        }
    for key, res in e3.items():
        out["risk_control"][key] = {
            "title": res["title"], "n_levels": len(cfg3[key]),
            "methods": {
                m: {
                    "n_above_target": res["methods"][m]["n_above_target"],
                    "max_z_above_target": max(
                        (r["mean"] - a) / r["se"] if r["se"] else 0.0
                        for r, a in zip(res["methods"][m]["risk"], cfg3[key], strict=True)),
                    **({"n_above_target_reshuffled":
                        res["methods"][m]["n_above_target_reshuffled"],
                        "max_gap_reshuffled": max(
                            r["mean"] - a for r, a in zip(
                                res["methods"][m]["risk_reshuffled"], cfg3[key], strict=True))}
                       if m == "crc" else {}),
                    "by_target": {
                        f"{a:g}": {k: res["methods"][m][k][i]
                                   for k in ("risk", "size", "risk_reshuffled")
                                   if k in res["methods"][m]}
                        for i, a in enumerate(cfg3[key])
                    },
                } for m in METHODS_EXP3
            },
        }
    out["shift"] = {
        "dgp": {f"{r['magnitude']:g}": {"ess_theory": r["ess_theory"], **r["methods"]}
                for r in e4["dgp"]},
        "ctg": e4["ctg"],
    }
    for key, res in e5.items():
        out["escalation"][key] = {"title": res["title"], "methods": {
            m: {
                f"{lvl:g}": {k: res["methods"][m][k][i]
                             for k in ("auto_rate", "miss_rate", "miss_ucb")}
                for i, lvl in enumerate(
                    cfg5["taus"] if m == "softmax_hindsight" else cfg5["alphas"])
            } for m in METHODS_EXP5
        }}
    out["patients"] = build_patients(raw)
    return out


def flatten(node: Any, prefix: str = "") -> dict[str, float]:
    """Flatten nested dictionaries and lists to ``a.b.0.mean -> value``."""
    if isinstance(node, dict):
        items = [(str(k), v) for k, v in node.items()]
    elif isinstance(node, list):
        items = [(str(i), v) for i, v in enumerate(node)]
    else:
        return {prefix: node} if isinstance(node, (int, float)) else {}
    out: dict[str, float] = {}
    for k, v in items:
        out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    return out


def _ms(s: Stat, digits: int = 3) -> str:
    return f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f}"


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def _mse(s: Stat, digits: int = 4) -> str:
    return f"{s['mean']:.{digits}f} ± {s['se']:.{digits}f}"


def _coverage_law_section(s: dict[str, Any]) -> list[str]:
    law, cfg = s["coverage_law"], s["settings"]["exp1"]
    rep = law["ks_repeats"]
    rows = [[f"{r['n_cal']:,}", f"Beta({r['beta_a']}, {r['beta_b']})",
             f"{r['theory_mean']:.4f} / {r['empirical_mean']:.4f}",
             f"{r['theory_std']:.4f} / {r['empirical_std']:.4f}",
             f"{r['ks_statistic']:.3f}", f"{r['ks_pvalue']:.3f}",
             f"{b['n_below']} of {b['n_repeats']}", f"{b['uniformity_ks_pvalue']:.3f}"]
            for r, b in zip(law["rows"], rep["by_n"], strict=True)]
    low = min(law["rows"], key=lambda r: r["ks_pvalue"])
    odd = min(rep["by_n"], key=lambda r: r["uniformity_ks_pvalue"])
    pooled, follow = rep["pooled"], rep["followup"]
    return [
        "### Experiment 1: coverage law", "",
        f"Realized coverage over {cfg['trials']:,} calibration sets per size at "
        f"α = {cfg['alpha']:.2f}, tested against Beta(k, n + 1 − k) with a Kolmogorov-Smirnov "
        "(KS) test. The last two columns repeat the whole test on independent streams: the "
        f"number of p-values below {rep['level']:.2f}, and a KS test of the repeated p-values "
        "against Uniform(0, 1), their distribution when the Beta law holds.", "",
        _md_table(["n", "Law", "Mean, theory / observed", "S.d., theory / observed", "KS D",
                   "KS p", f"Repeats with p < {rep['level']:.2f}", "Uniformity p"], rows), "",
        f"The headline p-value at n = {low['n_cal']} is {low['ks_pvalue']:.3f}: below "
        f"{rep['level']:.2f}, above the Bonferroni level {law['bonferroni_level']:.3f} for "
        f"three tests. The seed was not changed. Over all {pooled['n_repeats']} repeats, "
        f"{pooled['n_below']} p-values ({_pct(pooled['fraction_below'])}) are below "
        f"{rep['level']:.2f}; under the law the count lies between {pooled['null_count_low']} "
        f"and {pooled['null_count_high']} with probability 95%. At n = {odd['n_cal']} the "
        f"{odd['n_repeats']} repeated p-values look non-uniform "
        f"(p = {odd['uniformity_ks_pvalue']:.3f}). A follow-up of {follow['n_repeats']:,} "
        f"repeats at n = {follow['n_cal']} on new streams gives {_pct(follow['fraction_below'])} "
        f"below {rep['level']:.2f} and a uniformity p-value of "
        f"{follow['uniformity_ks_pvalue']:.3f}, which is consistent with Uniform(0, 1).", "",
    ]


def _class_conditional_section(s: dict[str, Any], key: str) -> list[str]:
    cfg, res = s["settings"]["exp2"], s["class_conditional"][key]
    names, freq = res["class_names"], res["class_frequencies"]
    levels = " / ".join(f"{a:.2f}" for a in res["alpha_clinical"])
    rows = []
    for m, label in METHODS_EXP2.items():
        r = res["methods"][m]
        rows.append([label, _ms(r["coverage"]), *[_ms(c) for c in r["class_coverage"][:2]],
                     _ms(r["mean_size"], 2), _ms(r["empty_rate"]), _ms(r["sscv"], 2)])
    head = ["Method", "Overall coverage",
            *[f"{n} ({f:.1%})" for n, f in zip(names[:2], freq[:2], strict=True)],
            "Set size", "Empty rate", "SSCV"]
    parts = [
        "### Experiment 2: class-conditional coverage", "",
        f"Mean ± standard deviation over {cfg['trials']} independent splits at "
        f"α = {cfg['alpha']:.2f}. The clinical variant uses levels {levels}.", "",
        _md_table(head, rows), ""]
    if key == "ctg":
        parts += [
            f"SSCV is the largest deviation from {1 - cfg['alpha']:.2f} over strata of equal set "
            f"size with at least {cfg['sscv_min_count']} test points. A stratum of empty sets has "
            "coverage zero by definition, which accounts for the large values of methods with a "
            "non-zero empty rate.", ""]
    return parts


def _exchangeability_section(s: dict[str, Any]) -> list[str]:
    res = s["class_conditional"]["ctg"]
    d, g, m = res["dataset"], res["date_grouped"], res["methods"]
    argmax, lac, mon = m["argmax"], m["lac"], m["mondrian"]
    rows = [[label, _ms(row), _ms(g[key])] for label, row, key in (
        ("Accuracy", argmax["coverage"], "accuracy"),
        ("Marginal LAC, overall coverage", lac["coverage"], "lac_coverage"),
        ("Marginal LAC, pathologic coverage", lac["class_coverage"][0],
         "lac_pathologic_coverage"),
        ("Mondrian LAC, overall coverage", mon["coverage"], "mondrian_coverage"),
        ("Mondrian LAC, pathologic coverage", mon["class_coverage"][0],
         "mondrian_pathologic_coverage"))]
    ratio = g["lac_coverage"]["std"] / lac["coverage"]["std"]
    return [
        "### Exchangeability audit on CTG", "",
        f"**The CTG rows are not independent patients.** The {d['rows']:,} rows are overlapping "
        f"segments cut from {d['recordings']} recordings made on {d['acquisition_dates']} dates. "
        "Assigning whole dates, hence whole recordings, to a split gives a different picture "
        "from assigning rows:", "",
        _md_table(["UCI CTG", "Split by row", "Split by date"], rows), "",
        f"Accuracy falls from {argmax['coverage']['mean']:.3f} to {g['accuracy']['mean']:.3f}, "
        f"and the spread of marginal coverage between splits is {ratio:.1f} times as large. "
        "This is what a violation of row-level exchangeability looks like when the model meets "
        "a new recording. Mean Mondrian coverage of pathologic cases is "
        f"{g['mondrian_pathologic_coverage']['mean']:.3f} with standard error "
        f"{g['mondrian_pathologic_coverage']['se']:.3f}: the mean stays near the target because "
        "dates are themselves assigned at random, but a single deployment can be far from it "
        f"(standard deviation {g['mondrian_pathologic_coverage']['std']:.3f}). All other CTG "
        "results in this file use row splits and concern new segments, not new patients.", "",
    ]


def _risk_control_section(s: dict[str, Any], key: str) -> list[str]:
    cfg, rc = s["settings"]["exp3"], s["risk_control"][key]
    targets = ("0.02", "0.05", "0.1")
    rows = []
    for m, label in METHODS_EXP3.items():
        t = rc["methods"][m]["by_target"]
        rows.append([label, *[_mse(t[a]["risk"]) for a in targets],
                     f"{t['0.05']['size']['mean']:.2f}"])
        if m == "crc":
            rows.append([f"{label}, {cfg['reshuffles_per_trial']} redraws",
                         *[_mse(t[a]["risk_reshuffled"], 5) for a in targets], ""])
    crc = rc["methods"]["crc"]
    parts = [
        "### Experiment 3: conformal risk control", "",
        f"Test under-triage risk, mean ± standard error over {cfg['trials']} splits, at three "
        f"of the {rc['n_levels']} target levels.", "",
        _md_table(["Method", "Risk at 0.02", "Risk at 0.05", "Risk at 0.10",
                   "Set size at 0.05"], rows), ""]
    if key == "ctg":
        return [*parts,
            f"The theorem bounds an expectation. The mean over {cfg['trials']} splits lies "
            f"above the target at {crc['n_above_target']} of {rc['n_levels']} levels, by at "
            f"most {crc['max_z_above_target']:.2f} standard errors, which is "
            "consistent with Monte Carlo variation around a nearly tight bound. "
            "Redrawing the calibration/test cut "
            f"{cfg['reshuffles_per_trial']} times per split reduces that variation; the mean is "
            f"then above the target at {crc['n_above_target_reshuffled']} levels.", ""]
    esc = s["escalation"]["dgp"]["methods"]
    return [*parts,
        f"After the redraws the mean is above the target at {crc['n_above_target_reshuffled']} "
        "levels.", "",
        "**Risk control bounds a population average, not the risk of a subgroup.** At target "
        f"0.10 it meets the target and still auto-handles "
        f"{_pct(esc['crc']['0.1']['miss_rate']['mean'])} of high-acuity patients (experiment 5), "
        "because they are few and barely move the average. Mondrian APS at the same nominal "
        f"level auto-handles {_pct(esc['mondrian_aps']['0.1']['miss_rate']['mean'])}. Protecting "
        "a rare class needs class-conditional calibration, or a loss whose severity weights grow "
        "with inverse class prevalence.", ""]


def _shift_section(s: dict[str, Any], key: str) -> list[str]:
    cfg = s["settings"]["exp4"]
    data = s["shift"][key]
    shown = {"0": "0", "0.6": "0.6", "1.2": "1.2", "2.4": "2.4"} if key == "dgp" else {
        "overlap": "Overlapping cohorts", "disjoint": "Disjoint cohorts"}
    rows = [[label, *[_ms(data[d][m]["coverage"]) if m in data[d] else "undefined"
                      for d in shown]] for m, label in METHODS_EXP4.items()]
    for name, metric in (("Oracle, effective share of sample", "ess_fraction"),
                         ("Oracle, share of infinite thresholds", "infinite_rate")):
        rows.append([name, *[f"{data[d]['oracle'][metric]['mean']:.3f}" if "oracle" in data[d]
                             else "undefined" for d in shown]])
    head = [
        "### Experiment 4: covariate shift", "",
        f"Coverage at target {1 - cfg['alpha']:.2f}, mean ± standard deviation over "
        f"{cfg['trials']} trials. "]
    if key == "ctg":
        head[-1] += ("The shift is in baseline heart rate. In the overlapping design the target "
                     "has more high-baseline records; in the disjoint design it has only those, "
                     "and calibration has none.")
        return [*head, "", _md_table(["Method", *shown.values()], rows), ""]
    head[-1] += "The columns are shift magnitudes ‖β‖."
    worst = data["2.4"]
    return [
        *head, "", _md_table(["Method", *shown.values()], rows), "",
        "![Covariate shift](figures/fig4_covariate_shift_recovery.png)", "",
        "*(a) Coverage under exponential tilting. (b) Effective sample size of the calibration "
        "weights against its large-sample limit; at strong shift a sample of "
        f"{cfg['n_cal']:,} rarely contains the points that dominate the limit, so the empirical "
        "value is optimistic. (c) Shift between baseline-heart-rate cohorts of CTG.*", "",
        f"At ‖β‖ = 2.4, {_pct(worst['oracle']['infinite_rate']['mean'])} of the oracle "
        "thresholds are infinite. This is the finite-sample abstention rule of weighted "
        "conformal prediction at work: when the new patient's own share of the total weight "
        "exceeds α, no finite threshold is valid, so the method returns every label and leaves "
        "the decision to a physician. It becomes frequent as the effective share of the "
        "calibration sample (Kish n_eff / n) falls to "
        f"{worst['oracle']['ess_fraction']['mean']:.3f}. Capping estimated weights at "
        f"{cfg['max_weight_clipped']:.0f} removes the abstentions and lets coverage drop to "
        f"{worst['estimated_clipped']['coverage']['mean']:.3f}.", "",
    ]


def _escalation_section(s: dict[str, Any], key: str) -> list[str]:
    cfg = s["settings"]["exp5"]
    methods = s["escalation"][key]["methods"]
    rows = []
    for m, label in METHODS_EXP5.items():
        hindsight = m == "softmax_hindsight"
        for lvl in ("0.95", "0.8") if hindsight else ("0.02", "0.05", "0.1"):
            r = methods[m][lvl]
            name = f"{'τ' if hindsight else 'level' if m == 'softmax_tuned' else 'α'}"
            rows.append([f"{label}, {name} = {float(lvl):.2f}", _ms(r["auto_rate"]),
                         _ms(r["miss_rate"]), f"{r['miss_ucb']['mean']:.3f}"])
    table = _md_table(["Policy", "Auto", "Miss rate", "Miss UCB"], rows)
    tuned, mon = methods["softmax_tuned"], methods["mondrian_aps"]
    if key == "dgp":
        return [
            "### Experiment 5: escalation policy", "", table, "",
            "Mondrian APS is ahead of the tuned softmax threshold at higher automation: "
            f"{_pct(mon['0.2']['auto_rate']['mean'])} at {mon['0.2']['miss_rate']['mean']:.3f} "
            f"against {_pct(tuned['0.15']['auto_rate']['mean'])} at "
            f"{tuned['0.15']['miss_rate']['mean']:.3f}.", ""]
    return [
        "### Experiment 5: escalation policy", "",
        "Auto = share of all cases handled without a physician; miss rate = share of high-acuity "
        "patients who are auto-handled; mean ± standard deviation over "
        f"{cfg['trials']} splits. UCB = one-sided "
        f"{_pct(1 - cfg['delta'], 0)} Clopper-Pearson bound per test split, averaged.", "",
        table, "",
        "**Two softmax baselines.** The primary one picks the smallest threshold whose miss rate "
        "on the calibration split is at most the stated level and is then evaluated once on the "
        "test split, so it uses "
        "the same labels as the conformal methods and never sees the test split. Its "
        "Clopper-Pearson bound is valid because the threshold is fixed before testing. The rule "
        "itself carries no finite-sample guarantee: it equates the empirical and the true miss "
        "rate and omits the +1 correction. Its test miss rate at level 0.02 is "
        f"{tuned['0.02']['miss_rate']['mean']:.3f} ± {tuned['0.02']['miss_rate']['se']:.3f} "
        "(standard error). The hindsight curve sweeps fixed thresholds on the test split. "
        "Choosing a point on it uses the test labels, so neither the point nor a bound "
        "computed there is "
        "valid for new patients; it is shown for reference only.", "",
        "**Conformal routing does not give a better frontier on CTG.** At a miss rate of "
        f"{tuned['0.05']['miss_rate']['mean']:.3f} the tuned softmax threshold automates "
        f"{_pct(tuned['0.05']['auto_rate']['mean'])} of cases; Mondrian APS automates "
        f"{_pct(mon['0.1']['auto_rate']['mean'])} at {mon['0.1']['miss_rate']['mean']:.3f}. What "
        "Mondrian calibration adds is a bound on the miss rate that holds in finite samples.", "",
    ]


def _limitations(s: dict[str, Any]) -> str:
    res = s["class_conditional"]["ctg"]
    d, g, c = res["dataset"], res["date_grouped"], res["calibration_counts"]["pathologic"]
    row_accuracy = res["methods"]["argmax"]["coverage"]["mean"]
    return "\n".join([
        *patient_limitations(s["patients"]),
        f"- **Row-level exchangeability fails on CTG.** The {d['rows']:,} rows come from "
        f"{d['recordings']} recordings on {d['acquisition_dates']} dates. Holding out whole dates "
        f"lowers accuracy from {row_accuracy:.3f} to {g['accuracy']['mean']:.3f} and gives "
        f"Mondrian pathologic coverage {_ms(g['mondrian_pathologic_coverage'])}. Guarantees from "
        "row splits concern another segment, not a new patient.",
        f"- **Small strata.** Mondrian CP at α = {res['alpha_clinical'][0]:.2f} needs "
        f"{res['min_calibration_size'][0]} calibration cases in the class. CTG supplies "
        f"{c['mean']:.1f} pathologic cases on average (minimum {c['min']}, maximum {c['max']} "
        f"over {s['settings']['exp2']['trials']} splits), so that threshold is close to the "
        "maximum score and unstable.",
    ])


def _join(*parts: list[str]) -> str:
    return "\n".join(line for part in parts for line in part).strip()


def readme_blocks(s: dict[str, Any]) -> dict[str, str]:
    """Markdown for each generated README section."""
    fetal, simulated = (
        [make(s, key) for make in (_class_conditional_section, _risk_control_section,
                                   _shift_section, _escalation_section)]
        for key in ("ctg", "dgp"))
    return {
        "patients": patients_section(s["patients"]),
        "fetal": _join(fetal[0], _exchangeability_section(s), *fetal[1:]),
        "simulated": _join(_coverage_law_section(s), *simulated),
        "limitations": _limitations(s),
    }


def documents(s: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Generated blocks of every Markdown document."""
    return {"README.md": readme_blocks(s), "SUMMARY.md": {
        "summary": summary_text(s["patients"], s)}}


def _tex_ms(s: Stat, digits: int = 3) -> str:
    return f"{s['mean']:.{digits}f}\\,{{\\scriptsize$\\pm$\\,{s['std']:.{digits}f}}}"


def tex_block(s: dict[str, Any]) -> str:
    """LaTeX key-value definitions and table bodies."""
    lines = ["% Generated by experiments/render.py from results/*.json. Do not edit.",
             r"\makeatletter",
             r"\newcommand{\setres}[2]{\expandafter\gdef\csname res@#1\endcsname{#2}}",
             r"\newcommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname"
             r"\else\errmessage{Unknown result key #1}\fi}",
             r"\makeatother"]
    for key, value in flatten(s).items():
        if key.endswith(".n"):
            continue
        text = f"{value:,}".replace(",", "{,}") if isinstance(value, int) else f"{value:.3f}"
        lines.append(rf"\setres{{{key}}}{{{text}}}")
        if key.startswith("risk_control"):
            lines.append(rf"\setres{{{key}.d4}}{{{value:.4f}}}")
        elif (key.endswith((".mean", ".std", ".estimate", ".low", ".high", "high_share",
                             "any_infinite_threshold"))
              or "frequencies" in key or "fraction" in key):
            lines.append(rf"\setres{{{key}.pct}}{{{100 * value:.1f}}}")
        if "openml_id" in key:
            lines.append(rf"\setres{{{key}_plain}}{{{value}}}")  # an identifier, not a count
        if "calibration_counts" in key or "ess_high" in key:
            lines.append(rf"\setres{{{key}.d1}}{{{value:.1f}}}")

    def body(name: str, rows: list[str]) -> None:
        lines.append(rf"\newcommand{{\{name}}}{{%")
        lines.extend(rows)
        lines.append("}")

    rows = []
    for res in s["class_conditional"].values():
        rows.append(rf"\midrule \multicolumn{{7}}{{l}}{{\emph{{{shown_title(res['title'])}}}}} \\")
        for m, label in METHODS_EXP2.items():
            r = res["methods"][m]
            cells = [_tex_ms(r["coverage"]), *[_tex_ms(c) for c in r["class_coverage"][:2]],
                     _tex_ms(r["mean_size"], 2), _tex_ms(r["empty_rate"]), _tex_ms(r["sscv"], 2)]
            rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    body("tableClassConditional", rows)

    rows = []
    for res in s["class_conditional"].values():
        for m, label in (("logistic", "Logistic"), ("gbdt", "GBDT"), ("mlp", "MLP")):
            r = res["ablation"][m]
            cells = [f"{r[k]['mean']:.3f}" for k in (
                "accuracy", "ece_raw", "ece_scaled", "brier_raw", "brier_scaled",
                "class0_coverage_lac", "class0_coverage_mondrian")]
            rows.append(f"{shown_title(res['title'])}, {label} & " + " & ".join(cells) + r" \\")
    body("tableAblation", rows)
    for name, table in tex_tables(s["patients"]).items():
        body(name, table)
    return "\n".join(lines) + "\n"


def render() -> None:
    """Write ``summary.json``, the generated Markdown sections and ``report/results.tex``."""
    raw = _load()
    summary = build_summary(raw)
    meta = {"generated_from": [f"results/{n}.json" for n in raw],
            "master_seed": raw[EXPERIMENTS[0]]["metadata"]["master_seed"]}
    (RESULTS / "summary.json").write_text(
        json.dumps({"metadata": meta, "results": summary}, indent=1) + "\n")
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "results.tex").write_text(tex_block(summary))
    for file, blocks in documents(summary).items():
        path = ROOT / file
        text = path.read_text()
        for name, block in blocks.items():
            begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
            head, rest = text.split(begin, 1)
            text = f"{head}{begin}\n\n{block}\n\n{end}{rest.split(end, 1)[1]}"
        path.write_text(text)


if __name__ == "__main__":
    render()
