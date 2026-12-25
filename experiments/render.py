"""Turn ``results/*.json`` into ``summary.json``, the README results table and ``results.tex``.

The results table of README.md and all tables of the report are built here from the stored
results. The report reads single values by key with ``\\res{key}``; an unknown key stops the
LaTeX run. ``audit.py`` checks both documents.
"""

from __future__ import annotations

import json
from typing import Any

from common import RESULTS, ROOT, shown_title
from render_patients import KTAS_FILES, build_patients, tex_tables

METHODS_EXP2 = {
    "argmax": "Softmax argmax", "lac": "Marginal LAC", "aps": "Marginal APS",
    "raps": "Marginal RAPS", "mondrian": "Mondrian LAC",
    "mondrian_clinical": "Mondrian LAC, clinical levels",
}
METHODS_EXP3 = {"crc": "Conformal risk control", "split": "Split CP (LAC)",
                "naive": "Naive cumulative softmax"}
METHODS_EXP5 = {"softmax_tuned": "Softmax threshold, tuned on calibration data",
                "softmax_hindsight": "Softmax Threshold (hindsight oracle, non-deployable)",
                "marginal_aps": "Marginal APS",
                "mondrian_aps": "Mondrian APS", "crc": "Conformal risk control"}
EXPERIMENTS = ("exp1_beta_coverage_law", "exp2_marginal_vs_mondrian",
               "exp3_conformal_risk_control", "exp4_covariate_shift", "exp5_escalation_pareto")
README_HEADER = ["Data", "Method", "Overall coverage", "Most urgent class", "Set size"]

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
             "|" + "|".join(["---"] * 2 + ["---:"] * (len(header) - 2)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def readme_table(s: dict[str, Any]) -> str:
    """The results table of README.md; "most urgent" is the high or the pathologic class."""
    p, ctg = s["patients"], s["class_conditional"]["ctg"]
    three, grouped = p["coverage"]["ktas3"]["methods"], ctg["date_grouped"]
    nurse = p["models"]["nurse"]
    caught = {**nurse["missed_high"], "mean": 1 - nurse["missed_high"]["mean"]}

    def cells(r: dict[str, Any]) -> list[str]:
        return [_ms(r["coverage"]), _ms(r["class_coverage"][0]),
                f"{r['mean_size']['mean']:.2f}"]

    def by_date(m: str) -> list[str]:
        return [_ms(grouped[f"{m}_coverage"]), _ms(grouped[f"{m}_pathologic_coverage"]),
                f"{grouped[f'{m}_size']['mean']:.2f}"]

    pooled = "KTAS, both hospitals"
    rows = [[pooled, "Triage nurse", _ms(nurse["accuracy"]), _ms(caught), "1.00"],
            [pooled, "Point prediction", *cells(three["argmax"])],
            [pooled, "Marginal LAC", *cells(three["lac"])],
            [pooled, "Mondrian LAC", *cells(three["mondrian"])]]
    for key, name in (("1_to_2", "KTAS, hospital 1 to 2"), ("2_to_1", "KTAS, hospital 2 to 1")):
        move = p["transfer"][key]
        n = str(move["smallest_restoring_size"])
        rows += [[name, "Mondrian LAC, home hospital", *cells(move["home"]["mondrian"])],
                 [name, "Mondrian LAC, new hospital", *cells(move["transfer"]["mondrian"])],
                 [name, f"Mondrian LAC, recalibrated on {n} local patients",
                  *cells(move["recalibration"][n])]]
    for m, label in (("argmax", "Point prediction"), ("lac", "Marginal LAC"),
                     ("mondrian", "Mondrian LAC")):
        rows.append(["CTG, split by row", label, *cells(ctg["methods"][m])])
    rows += [["CTG, split by date", "Marginal LAC", *by_date("lac")],
             ["CTG, split by date", "Mondrian LAC", *by_date("mondrian")]]
    return _md_table(README_HEADER, rows)


def find_readme_table(text: str) -> str:
    """The results table as it stands in the README, located by its header row."""
    start = text.index("| " + " | ".join(README_HEADER) + " |")
    return text[start:text.index("\n\n", start)]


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
    """Write ``summary.json``, ``report/results.tex`` and the README results table."""
    raw = _load()
    summary = build_summary(raw)
    meta = {"generated_from": [f"results/{n}.json" for n in raw],
            "master_seed": raw[EXPERIMENTS[0]]["metadata"]["master_seed"]}
    (RESULTS / "summary.json").write_text(
        json.dumps({"metadata": meta, "results": summary}, indent=1) + "\n")
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "results.tex").write_text(tex_block(summary))
    readme = ROOT / "README.md"
    text = readme.read_text()
    readme.write_text(text.replace(find_readme_table(text), readme_table(summary)))


if __name__ == "__main__":
    render()
