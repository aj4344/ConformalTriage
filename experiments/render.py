"""Turn ``results/*.json`` into ``summary.json``, the README tables and ``report/results.tex``.

No number in the README tables or in the report is typed by hand. The report reads values by
key with ``\\res{key}``; an unknown key stops the LaTeX run.
"""

from __future__ import annotations

import json
from typing import Any

from common import RESULTS, ROOT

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
METHODS_EXP5 = {"softmax": "Softmax threshold", "marginal_aps": "Marginal APS",
                "mondrian_aps": "Mondrian APS", "crc": "Conformal risk control"}
EXPERIMENTS = ("exp1_beta_coverage_law", "exp2_marginal_vs_mondrian",
               "exp3_conformal_risk_control", "exp4_covariate_shift", "exp5_escalation_pareto")
BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"

Stat = dict[str, float]


def _load() -> dict[str, Any]:
    return {name: json.loads((RESULTS / f"{name}.json").read_text()) for name in EXPERIMENTS}


def build_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Select the headline statistics; every entry is copied from an experiment file."""
    e1, e2, e3, e4, e5 = (raw[n]["results"] for n in EXPERIMENTS)
    cfg3 = {k: v["alpha_risk"] for k, v in e3.items()}
    cfg5 = raw["exp5_escalation_pareto"]["metadata"]["config"]
    out: dict[str, Any] = {
        "coverage_law": [{k: v for k, v in r.items() if k != "coverage"} for r in e1],
        "class_conditional": {}, "risk_control": {}, "shift": {}, "escalation": {},
    }
    for key, res in e2.items():
        out["class_conditional"][key] = {
            "title": res["title"], "class_names": res["class_names"],
            "class_frequencies": res["class_frequencies"], "methods": res["methods"],
            "ablation": res["ablation"], "blocked": res.get("blocked"),
        }
    for key, res in e3.items():
        out["risk_control"][key] = {
            "title": res["title"],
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
                        f"{a:g}": {k: res["methods"][m][k][i] for k in ("risk", "size")}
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
                for i, lvl in enumerate(cfg5["taus"] if m == "softmax" else cfg5["alphas"])
            } for m in METHODS_EXP5
        }}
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


def readme_block(s: dict[str, Any], trials: int) -> str:
    """Markdown tables for the README."""
    parts = [
        f"Entries are mean ± standard deviation over {trials} independent splits "
        "(experiment 1: 1,000 calibration draws). Generated from `results/summary.json` by "
        "`experiments/render.py`.", "",
        "**Class-conditional coverage at α = 0.10 (experiment 2).** The clinical variant uses "
        "stricter levels for urgent classes: 0.02 / 0.05 / 0.10 on CTG and "
        "0.02 / 0.02 / 0.05 / 0.10 / 0.10 on the DGP.", "",
    ]
    for res in s["class_conditional"].values():
        names, freq = res["class_names"], res["class_frequencies"]
        rows = []
        for m, label in METHODS_EXP2.items():
            r = res["methods"][m]
            rows.append([label, _ms(r["coverage"]),
                         *[_ms(c) for c in r["class_coverage"][:2]],
                         _ms(r["mean_size"], 2), _ms(r["empty_rate"]), _ms(r["sscv"], 2)])
        head = [res["title"], "Overall coverage",
                *[f"{n} ({f:.1%})" for n, f in zip(names[:2], freq[:2], strict=True)],
                "Set size", "Empty rate", "SSCV"]
        parts += [_md_table(head, rows), ""]

    for res in s["class_conditional"].values():
        b = res["blocked"]
        if b:
            parts += [
                f"Splitting {res['title']} by acquisition date instead of by row: accuracy "
                f"{_ms(b['accuracy'])}, marginal LAC coverage {_ms(b['lac_coverage'])} "
                f"({_ms(b['lac_class0_coverage'])} on {res['class_names'][0].lower()} cases), "
                f"Mondrian LAC coverage {_ms(b['mondrian_coverage'])} "
                f"({_ms(b['mondrian_class0_coverage'])}).", ""]

    parts += ["**Conformal risk control, test under-triage risk at three targets "
              "(experiment 3).**", ""]
    rows = []
    for res in s["risk_control"].values():
        for m, label in METHODS_EXP3.items():
            t = res["methods"][m]["by_target"]
            rows.append([f"{res['title']}: {label}",
                         *[_ms(t[a]["risk"]) for a in ("0.02", "0.05", "0.1")],
                         f"{t['0.05']['size']['mean']:.2f}"])
    parts += [_md_table(["Method", "Risk at 0.02", "Risk at 0.05", "Risk at 0.10",
                         "Set size at 0.05"], rows), ""]

    parts += ["**Coverage under covariate shift, target 0.90 (experiment 4).** "
              "DGP columns are shift magnitudes ‖β‖; the last two columns are the CTG "
              "baseline-heart-rate cohorts.", ""]
    dgp, ctg = s["shift"]["dgp"], s["shift"]["ctg"]
    rows = []
    for m, label in METHODS_EXP4.items():
        cells = [_ms(dgp[b][m]["coverage"]) for b in ("0", "0.6", "1.2", "2.4")]
        cells += [_ms(ctg[d][m]["coverage"]) if m in ctg[d] else "undefined"
                  for d in ("overlap", "disjoint")]
        rows.append([label, *cells])
    rows.append(["Oracle n_eff / n",
                 *[f"{dgp[b]['oracle']['ess_fraction']['mean']:.3f}"
                   for b in ("0", "0.6", "1.2", "2.4")],
                 f"{ctg['overlap']['oracle']['ess_fraction']['mean']:.3f}", "undefined"])
    parts += [_md_table(["Method", "0", "0.6", "1.2", "2.4", "CTG overlapping",
                         "CTG disjoint"], rows), ""]

    parts += ["**Escalation policy (experiment 5).** Auto = share of cases handled without a "
              "physician; miss = share of high-acuity patients among those; UCB = one-sided "
              "95% Clopper-Pearson bound per split, averaged.", ""]
    rows = []
    for res in s["escalation"].values():
        for m, label in METHODS_EXP5.items():
            levels = ("0.95", "0.8") if m == "softmax" else ("0.05", "0.1")
            for lvl in levels:
                r = res["methods"][m][lvl]
                name = "τ" if m == "softmax" else "α"
                rows.append([f"{res['title']}: {label}, {name} = {float(lvl):.2f}",
                             _ms(r["auto_rate"]), _ms(r["miss_rate"]),
                             f"{r['miss_ucb']['mean']:.3f}"])
    parts += [_md_table(["Policy", "Auto", "Miss rate", "Miss UCB"], rows), ""]
    return "\n".join(parts)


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
        if key.endswith((".se", ".n")) or value is None:
            continue
        text = str(value) if isinstance(value, int) else f"{value:.3f}"
        lines.append(rf"\setres{{{key}}}{{{text}}}")
        if key.endswith((".mean", ".std")) or "frequencies" in key:
            lines.append(rf"\setres{{{key}.pct}}{{{100 * value:.1f}}}")

    def body(name: str, rows: list[str]) -> None:
        lines.append(rf"\newcommand{{\{name}}}{{%")
        lines.extend(rows)
        lines.append("}")

    rows = []
    for res in s["class_conditional"].values():
        rows.append(rf"\midrule \multicolumn{{7}}{{l}}{{\emph{{{res['title']}}}}} \\")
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
            rows.append(f"{res['title']}, {label} & " + " & ".join(cells) + r" \\")
    body("tableAblation", rows)
    return "\n".join(lines) + "\n"


def render() -> None:
    """Write ``summary.json``, the README block and ``report/results.tex``."""
    raw = _load()
    summary = build_summary(raw)
    meta = {"generated_from": [f"results/{n}.json" for n in EXPERIMENTS],
            "master_seed": raw[EXPERIMENTS[0]]["metadata"]["master_seed"]}
    (RESULTS / "summary.json").write_text(
        json.dumps({"metadata": meta, "results": summary}, indent=1) + "\n")
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "results.tex").write_text(tex_block(summary))
    readme = ROOT / "README.md"
    text = readme.read_text()
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        tail = rest.split(END, 1)[1]
        trials = raw["exp2_marginal_vs_mondrian"]["metadata"]["config"]["trials"]
        block = readme_block(summary, trials)
        readme.write_text(f"{head}{BEGIN}\n\n{block}\n{END}{tail}")


if __name__ == "__main__":
    render()
