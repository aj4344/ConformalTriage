"""Check that the numbers in README.md, SUMMARY.md and report/report.tex come from ``results/``.

Usage: python experiments/audit.py [--rerun]

1. ``summary.json``, the generated README and SUMMARY sections and ``report/results.tex`` equal what
   ``render.py`` builds from the experiment files now on disk.
2. Every numeral in a generated section equals some stored value at printed precision.
3. Every numeral typed elsewhere in these documents is listed below, with the key that stores
   its value or with the reason why it is not a result. An unlisted numeral is an error.
4. Every key the report reads exists.
5. No tracked text file contains an emoji.

``--rerun`` also repeats all experiments and requires every output file to be byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS, ROOT  # noqa: E402
from render import _load, build_summary, documents, flatten, tex_block  # noqa: E402

NUMERAL = re.compile(r"(?<![\w.\\])\d+(?:,\d{3})*(?:\.\d+)?")
CTG, DGP = "class_conditional.ctg", "class_conditional.dgp"

# Numeral -> result key, or "1 - key". The stored value must round to the numeral.
README_KEYS = {
    "1,267": "patients.dataset.rows",
    "2,126": f"{CTG}.dataset.rows",
    "21": f"{CTG}.dataset.features",
    "1466": f"{CTG}.dataset.openml_id_without_acuity_label",
    "1560": f"{CTG}.dataset.openml_id",
    "10": f"{CTG}.dataset.dropped_leaking_columns",
    "1,000": "settings.exp4.n_cal",
    "0.90": "1 - settings.exp2.alpha",
    "90": "1 - settings.exp2.alpha",
    "42": "settings.master_seed",
    "3": "settings.exp2.dgp_prevalence.0",
    "7": "settings.exp2.dgp_prevalence.1",
    "25": "settings.exp2.dgp_prevalence.2",
    "40": "settings.exp2.dgp_prevalence.3",
}
REPORT_KEYS = {
    "0.10": "settings.exp2.alpha",
    "0.90": "1 - settings.exp2.alpha",
    "90": "1 - settings.exp2.alpha",
    "95": "1 - settings.exp5.delta",
    "98": f"1 - {DGP}.alpha_clinical.0",
    "0.02": f"{CTG}.alpha_clinical.0",
    "0.05": f"{CTG}.alpha_clinical.1",
    "0.1": "settings.exp3.eta",
    "0.01": "settings.exp5.alphas.0",
    "0.20": "settings.exp5.alphas.5",
    "200": "settings.exp2.trials",
    "50": "settings.exp2.ablation_trials",
    "25": "settings.exp3.reshuffles_per_trial",
    "100": "coverage_law.rows.0.n_cal",
    "300": "coverage_law.rows.1.n_cal",
    "1,000": "coverage_law.rows.2.n_cal",
    "2,000": "settings.exp2.split_sizes.dgp.0",
    "500": "settings.exp2.split_sizes.dgp.1",
    "2,500": "settings.exp2.split_sizes.dgp.2",
    "5,000": "settings.exp2.split_sizes.dgp.3",
    "40": "settings.exp2.dgp_prevalence.3",
    "35": "settings.exp2.splits.ctg.0",
    "10": "settings.exp2.splits.ctg.1",
    "20": "settings.exp2.splits.ctg.3",
    "1.2": "settings.exp4.magnitudes.4",
    "2.4": "settings.exp4.magnitudes.6",
}
SMALL = {str(i) for i in range(10)}  # class indices, list and panel numbers, formulas
README_OTHER = SMALL | {"14", "2019", "4.0"}  # volume, year and licence of the KTAS paper
REPORT_OTHER = SMALL


def _summary() -> dict[str, Any]:
    return build_summary(_load())


def _matches(numeral: str, value: float) -> bool:
    text = numeral.replace(",", "")
    digits = len(text.split(".")[1]) if "." in text else 0
    return any(f"{abs(v):.{digits}f}" == text for v in (value, 100 * value))


def _resolve(key: str, flat: dict[str, float]) -> float:
    return 1 - flat[key[4:]] if key.startswith("1 - ") else flat[key]


def _numerals(text: str) -> Iterator[tuple[str, str]]:
    for m in NUMERAL.finditer(text):
        yield m.group(), " ".join(text[max(0, m.start() - 40):m.end() + 30].split())


def _check_typed(name: str, text: str, keys: dict[str, str], other: set[str],
                 flat: dict[str, float]) -> list[str]:
    errors = []
    for numeral, context in _numerals(text):
        if numeral in keys:
            if not _matches(numeral, _resolve(keys[numeral], flat)):
                errors.append(f"{name}: {numeral} differs from {keys[numeral]}: {context!r}")
        elif numeral not in other:
            errors.append(f"{name}: {numeral} is not traced to results/: {context!r}")
    return errors


def check_markdown(summary: dict[str, Any]) -> list[str]:
    """Generated sections are current and typed numerals are traced."""
    flat = flatten(summary)
    lac = "methods.lac.coverage.std"
    pool = [*flat.values(), *(1 - flat[f"settings.{k}"] for k in
                              ("exp2.alpha", "exp4.alpha", "exp5.delta")),
            flat[f"{CTG}.date_grouped.lac_coverage.std"] / flat[f"{CTG}.{lac}"]]
    errors = []
    for file, blocks in documents(summary).items():
        text = (ROOT / file).read_text()
        for name, block in blocks.items():
            begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
            head, rest = text.split(begin, 1)
            found, tail = rest.split(end, 1)
            if found.strip() != block.strip():
                errors.append(f"{file}: section {name} is stale; run run_all.py --render-only")
            body = re.sub(r"### Experiment \d|\(experiment \d\)|\+1 correction", "", found)
            body = re.sub(r"Uniform\(0, 1\)|n \+ 1 − k|\]\([^)]*\)", "", body)
            errors += [f"{file} ({name}): {num} matches no stored value: {ctx!r}"
                       for num, ctx in _numerals(body)
                       if not any(_matches(num, v) for v in pool)]
            text = head + tail
        text = text.split("## References")[0]
        text = re.sub(r"```.*?```|`(?!data_id)[^`]*`|\]\([^)]*\)|e0216972", " ", text,
                      flags=re.S)
        errors += _check_typed(file, text, README_KEYS, README_OTHER, flat)
    return errors


def check_report(summary: dict[str, Any]) -> list[str]:
    """``results.tex`` is current, its keys exist, and typed numerals are traced."""
    generated = tex_block(summary)
    errors = [] if (ROOT / "report" / "results.tex").read_text() == generated else [
        "report/results.tex is stale; run run_all.py --render-only"]
    known = set(re.findall(r"\\setres\{([^}]*)\}", generated))
    text = (ROOT / "report" / "report.tex").read_text()
    text = text.split(r"\begin{document}")[1].split(r"\begin{thebibliography}")[0]
    used = set(re.findall(r"\\res\{([^}]*)\}", text))
    for macro, suffixes in (("pmv", ("mean", "std")), ("pmse", ("mean.d4", "se.d4"))):
        for key in re.findall(rf"\\{macro}\{{([^}}]*)\}}", text):
            used |= {f"{key}.{s}" for s in suffixes}
    errors += [f"report.tex: unknown key {key}" for key in sorted(used - known)]
    layout = (r"\\(?:res|pmv|pmse|ref|eqref|label|cite\w*|setlength|resizebox|multicolumn)"
              r"(?:\{[^}]*\})+|\\includegraphics\[[^]]*\]\{[^}]*\}|(?<!\\)%.*")
    text = re.sub(layout, " ", text).replace("{,}", ",")
    return errors + _check_typed("report.tex", text, REPORT_KEYS, REPORT_OTHER, flatten(summary))


def check_emoji() -> list[str]:
    """No emoji in any tracked text file."""
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.split()
    emoji = re.compile("[\U0001f000-\U0001faff\u2600-\u27bf\ufe0f\u2b50\u2b55]")
    return [f"{f}: emoji" for f in listed if not f.endswith((".png", ".pdf", ".xlsx"))
            and (ROOT / f).exists() and emoji.search((ROOT / f).read_text())]


def check_documents() -> list[str]:
    """All static checks; an empty list means the documents pass."""
    summary = _summary()
    stored = json.loads((RESULTS / "summary.json").read_text())["results"]
    errors = [] if stored == summary else ["results/summary.json is stale"]
    return errors + check_markdown(summary) + check_report(summary) + check_emoji()


def _digests() -> dict[str, str]:
    files = [*RESULTS.glob("*.json"), *(ROOT / "figures").iterdir(),
             ROOT / "report" / "results.tex", ROOT / "README.md", ROOT / "SUMMARY.md"]
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def check_rerun() -> list[str]:
    """Repeat every experiment and compare all outputs byte by byte."""
    before = _digests()
    subprocess.run([sys.executable, str(ROOT / "experiments" / "run_all.py")], check=True)
    after = _digests()
    print(f"compared {len(after)} output files")
    return [f"{f}: changed by the rerun" for f in sorted(before.keys() | after.keys())
            if before.get(f) != after.get(f)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true", help="also repeat all experiments")
    args = parser.parse_args()
    errors = check_documents() + (check_rerun() if args.rerun else [])
    print("\n".join(errors) if errors else "audit passed")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
