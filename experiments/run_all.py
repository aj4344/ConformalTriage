"""Run every experiment, then regenerate the summary, README table and report values.

Usage: python experiments/run_all.py [--only 1 3] [--render-only]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp1_beta_coverage_law  # noqa: E402
import exp2_marginal_vs_mondrian  # noqa: E402
import exp3_conformal_risk_control  # noqa: E402
import exp4_covariate_shift  # noqa: E402
import exp5_escalation_pareto  # noqa: E402
import ktas_internal  # noqa: E402
import ktas_transfer  # noqa: E402
import render  # noqa: E402
from common import available_datasets  # noqa: E402

EXPERIMENTS = {
    1: exp1_beta_coverage_law, 2: exp2_marginal_vs_mondrian, 3: exp3_conformal_risk_control,
    4: exp4_covariate_shift, 5: exp5_escalation_pareto,
    6: ktas_internal, 7: ktas_transfer,  # real emergency patients, see docs/PROTOCOL.md
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, nargs="+", choices=sorted(EXPERIMENTS),
                        default=sorted(EXPERIMENTS), help="experiment numbers to run")
    parser.add_argument("--render-only", action="store_true",
                        help="rebuild tables from existing results/*.json")
    args = parser.parse_args()
    if not args.render_only:
        datasets = available_datasets()
        print(f"experiments 1 to 5 use: {', '.join(datasets)}; 6 and 7 use: datasets/ktas")
        for i in args.only:
            start = time.perf_counter()
            EXPERIMENTS[i].run()
            print(f"experiment {i} finished in {time.perf_counter() - start:.0f} s", flush=True)
    render.render()
    print("wrote results/summary.json, report/results.tex and the README table")


if __name__ == "__main__":
    main()
