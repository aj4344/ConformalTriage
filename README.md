# ConformalTriage

A triage model that reports 90% accuracy can still miss a large share of the few patients who need immediate care. Conformal prediction replaces the single predicted acuity by a set of acuities with a finite-sample coverage guarantee that needs no assumption on the model or the data distribution beyond exchangeability. This repository implements marginal, class-conditional (Mondrian), risk-controlling and covariate-shift-weighted conformal prediction from first principles in NumPy and SciPy, and measures on real and synthetic triage data where each guarantee holds, what it costs, and where it fails.

Derivations are in [THEORY.md](THEORY.md); a short technical report is in [report/report.tex](report/report.tex).

## Methods and guarantees

Labels are ordered with class 0 the most urgent. For calibration size n, k = ⌈(1 − α)(n + 1)⌉.

| Method | Guarantee | Assumption | Code |
|---|---|---|---|
| Split CP with LAC, APS or RAPS scores | P(Y ∈ C(X)) ≥ 1 − α; realized coverage follows Beta(k, n + 1 − k) for continuous scores | exchangeable data (i.i.d. for the Beta law) | `SplitConformalPredictor`, `beta_coverage_params` |
| Mondrian CP | P(Y ∈ C(X) \| Y = y) ≥ 1 − α_y for every class; finite threshold iff n_y ≥ ⌈1/α_y⌉ − 1 | exchangeable data | `MondrianConformalPredictor` |
| Conformal risk control | E[L(C(X), Y)] ≤ α_risk for the under-triage loss | exchangeable data; loss monotone, which needs η ≤ min w(y) | `ConformalRiskController`, `UnderTriageLoss` |
| Weighted CP | P(Y ∈ C(X)) ≥ 1 − α on the shifted target | known density ratio, unchanged P(Y \| X); approximate if the ratio is estimated | `WeightedShiftConformalPredictor` |
| Clopper-Pearson bound | P(true rate ≤ bound) ≥ 1 − δ | i.i.d. test cases | `clopper_pearson_upper` |

No conformal prediction library is used. scikit-learn supplies only the base classifiers and the OpenML download.

## Results

<!-- results:begin -->

Entries are mean ± standard deviation over 200 independent splits (experiment 1: 1,000 calibration draws). Generated from `results/summary.json` by `experiments/render.py`.

**Class-conditional coverage at α = 0.10 (experiment 2).** The clinical variant uses stricter levels for urgent classes: 0.02 / 0.05 / 0.10 on CTG and 0.02 / 0.02 / 0.05 / 0.10 / 0.10 on the DGP.

| UCI CTG | Overall coverage | Pathologic (8.3%) | Suspect (13.9%) | Set size | Empty rate | SSCV |
|---|---:|---:|---:|---:|---:|---:|
| Softmax argmax | 0.933 ± 0.012 | 0.819 ± 0.074 | 0.745 ± 0.069 | 1.00 ± 0.00 | 0.000 ± 0.000 | 0.03 ± 0.01 |
| Marginal LAC | 0.898 ± 0.018 | 0.744 ± 0.084 | 0.637 ± 0.083 | 0.94 ± 0.02 | 0.062 ± 0.021 | 0.70 ± 0.36 |
| Marginal APS | 0.899 ± 0.018 | 0.882 ± 0.061 | 0.838 ± 0.054 | 1.05 ± 0.03 | 0.067 ± 0.015 | 0.85 ± 0.20 |
| Marginal RAPS | 0.899 ± 0.018 | 0.818 ± 0.074 | 0.754 ± 0.074 | 0.98 ± 0.03 | 0.039 ± 0.018 | 0.32 ± 0.41 |
| Mondrian LAC | 0.902 ± 0.017 | 0.917 ± 0.060 | 0.902 ± 0.047 | 1.02 ± 0.04 | 0.024 ± 0.017 | 0.13 ± 0.27 |
| Mondrian LAC, clinical levels | 0.915 ± 0.016 | 0.985 ± 0.026 | 0.954 ± 0.033 | 1.22 ± 0.11 | 0.001 ± 0.002 | 0.06 ± 0.03 |

| Clinical DGP | Overall coverage | Resuscitation (3.0%) | Emergent (6.7%) | Set size | Empty rate | SSCV |
|---|---:|---:|---:|---:|---:|---:|
| Softmax argmax | 0.718 ± 0.006 | 0.447 ± 0.073 | 0.298 ± 0.055 | 1.00 ± 0.00 | 0.000 ± 0.000 | 0.18 ± 0.01 |
| Marginal LAC | 0.900 ± 0.008 | 0.700 ± 0.050 | 0.717 ± 0.037 | 1.55 ± 0.03 | 0.000 ± 0.000 | 0.08 ± 0.02 |
| Marginal APS | 0.900 ± 0.007 | 0.757 ± 0.045 | 0.835 ± 0.028 | 1.72 ± 0.03 | 0.008 ± 0.002 | 0.90 ± 0.06 |
| Marginal RAPS | 0.901 ± 0.007 | 0.697 ± 0.055 | 0.825 ± 0.029 | 1.69 ± 0.03 | 0.002 ± 0.003 | 0.35 ± 0.38 |
| Mondrian LAC | 0.901 ± 0.007 | 0.907 ± 0.045 | 0.902 ± 0.027 | 1.61 ± 0.04 | 0.000 ± 0.000 | 0.07 ± 0.01 |
| Mondrian LAC, clinical levels | 0.922 ± 0.007 | 0.986 ± 0.015 | 0.983 ± 0.011 | 2.10 ± 0.17 | 0.000 ± 0.000 | 0.08 ± 0.02 |

Splitting UCI CTG by acquisition date instead of by row: accuracy 0.873 ± 0.053, marginal LAC coverage 0.898 ± 0.065 (0.697 ± 0.220 on pathologic cases), Mondrian LAC coverage 0.898 ± 0.071 (0.888 ± 0.121).

**Conformal risk control, test under-triage risk at three targets (experiment 3).**

| Method | Risk at 0.02 | Risk at 0.05 | Risk at 0.10 | Set size at 0.05 |
|---|---:|---:|---:|---:|
| UCI CTG: Conformal risk control | 0.019 ± 0.007 | 0.050 ± 0.011 | 0.100 ± 0.015 | 0.97 |
| UCI CTG: Split CP (LAC) | 0.011 ± 0.005 | 0.029 ± 0.008 | 0.061 ± 0.012 | 1.04 |
| UCI CTG: Naive cumulative softmax | 0.008 ± 0.004 | 0.013 ± 0.005 | 0.018 ± 0.006 | 1.16 |
| Clinical DGP: Conformal risk control | 0.020 ± 0.003 | 0.050 ± 0.005 | 0.099 ± 0.006 | 1.50 |
| Clinical DGP: Split CP (LAC) | 0.008 ± 0.002 | 0.022 ± 0.003 | 0.045 ± 0.004 | 1.89 |
| Clinical DGP: Naive cumulative softmax | 0.004 ± 0.001 | 0.008 ± 0.001 | 0.013 ± 0.002 | 2.37 |

**Coverage under covariate shift, target 0.90 (experiment 4).** DGP columns are shift magnitudes ‖β‖; the last two columns are the CTG baseline-heart-rate cohorts.

| Method | 0 | 0.6 | 1.2 | 2.4 | CTG overlapping | CTG disjoint |
|---|---:|---:|---:|---:|---:|---:|
| Split CP | 0.900 ± 0.012 | 0.857 ± 0.015 | 0.817 ± 0.018 | 0.791 ± 0.020 | 0.831 ± 0.034 | 0.591 ± 0.071 |
| Weighted CP, oracle ratio | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.899 ± 0.026 | 0.928 ± 0.060 | 0.897 ± 0.030 | undefined |
| Weighted CP, estimated ratio | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.899 ± 0.026 | 0.929 ± 0.054 | 0.906 ± 0.029 | 0.996 ± 0.006 |
| Weighted CP, estimated ratio, capped at 10 | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.893 ± 0.021 | 0.882 ± 0.033 | 0.907 ± 0.029 | 0.995 ± 0.008 |
| Oracle n_eff / n | 1.000 | 0.613 | 0.170 | 0.017 | 0.457 | undefined |

**Escalation policy (experiment 5).** Auto = share of cases handled without a physician; miss = share of high-acuity patients among those; UCB = one-sided 95% Clopper-Pearson bound per split, averaged.

| Policy | Auto | Miss rate | Miss UCB |
|---|---:|---:|---:|
| UCI CTG: Softmax threshold, τ = 0.95 | 0.700 ± 0.050 | 0.017 ± 0.024 | 0.111 |
| UCI CTG: Softmax threshold, τ = 0.80 | 0.837 ± 0.020 | 0.071 ± 0.051 | 0.186 |
| UCI CTG: Marginal APS, α = 0.05 | 0.742 ± 0.029 | 0.035 ± 0.032 | 0.136 |
| UCI CTG: Marginal APS, α = 0.10 | 0.771 ± 0.023 | 0.070 ± 0.048 | 0.184 |
| UCI CTG: Mondrian APS, α = 0.05 | 0.634 ± 0.068 | 0.025 ± 0.029 | 0.122 |
| UCI CTG: Mondrian APS, α = 0.10 | 0.715 ± 0.036 | 0.052 ± 0.042 | 0.161 |
| UCI CTG: Conformal risk control, α = 0.05 | 0.895 ± 0.021 | 0.134 ± 0.073 | 0.264 |
| UCI CTG: Conformal risk control, α = 0.10 | 0.804 ± 0.026 | 0.049 ± 0.042 | 0.156 |
| Clinical DGP: Softmax threshold, τ = 0.95 | 0.070 ± 0.010 | 0.000 ± 0.000 | 0.006 |
| Clinical DGP: Softmax threshold, τ = 0.80 | 0.213 ± 0.043 | 0.007 ± 0.009 | 0.017 |
| Clinical DGP: Marginal APS, α = 0.05 | 0.147 ± 0.014 | 0.003 ± 0.003 | 0.010 |
| Clinical DGP: Marginal APS, α = 0.10 | 0.295 ± 0.024 | 0.028 ± 0.012 | 0.044 |
| Clinical DGP: Mondrian APS, α = 0.05 | 0.171 ± 0.015 | 0.005 ± 0.004 | 0.013 |
| Clinical DGP: Mondrian APS, α = 0.10 | 0.321 ± 0.024 | 0.027 ± 0.009 | 0.042 |
| Clinical DGP: Conformal risk control, α = 0.05 | 0.494 ± 0.036 | 0.178 ± 0.031 | 0.209 |
| Clinical DGP: Conformal risk control, α = 0.10 | 0.808 ± 0.025 | 0.434 ± 0.036 | 0.472 |

<!-- results:end -->

![Class-conditional coverage](figures/fig2_class_conditional_coverage.png)

*Coverage within each true class. Marginal methods reach 0.90 overall and fall below it on the rare urgent classes; Mondrian calibration restores each class to its own target.*

![Covariate shift](figures/fig4_covariate_shift_recovery.png)

*(a) Coverage under exponential tilting. (b) Effective sample size of the calibration weights against its large-sample limit; at strong shift a sample of 1,000 rarely contains the points that dominate the limit, so the empirical value is optimistic. (c) Shift between baseline-heart-rate cohorts of CTG.*

What the experiments show:

- **Marginal coverage hides failures on urgent classes.** This holds for all three marginal scores and both datasets. On CTG the shortfall is largest for LAC, which also gives the smallest sets: the model is more than 90% accurate, so LAC reaches 0.90 overall by leaving some sets empty.
- **Class-conditional guarantees cost set size.** The cost is small at a uniform level and larger when emergencies get α = 0.02.
- **Risk control uses its budget almost exactly.** Split CP at the same nominal level also controls the under-triage loss, with larger sets. The naive softmax sets are conservative here, but nothing guarantees that.
- **Risk control does not protect rare classes.** It bounds a population average. In experiment 5 it reaches a high miss rate on the synthetic data while meeting its own target.
- **Conformal routing does not beat a softmax threshold chosen with hindsight on CTG.** Risk control traces the same frontier, and Mondrian APS lies above it (more misses at equal automation). On the synthetic data Mondrian APS is better at high automation. The benefit of conformal calibration is that the operating point has a known error level before any test data are seen, not a better frontier.
- **Weighting repairs covariate shift until the effective sample runs out.** Mean coverage stays at the target, but its spread between calibration sets grows and more patients receive the full label set. Capping the estimated weights avoids the full sets and brings under-coverage back.

SSCV is the largest deviation from 0.90 over strata of equal set size with at least 20 test points. A stratum of empty sets has coverage zero by definition, which accounts for the large values of methods with a non-zero empty rate.

## Reproduction

```bash
pip install -e .
pytest
python experiments/run_all.py
```

The full run takes about five minutes on four cores. It downloads CTG from OpenML on first use, writes `results/*.json` and `figures/`, and regenerates the tables above and `report/results.tex`. All randomness derives from master seed 42 through `numpy.random.SeedSequence` spawn keys, so results do not depend on the number of workers. `make report` compiles the PDF with `pdflatex`.

## Datasets

- **UCI Cardiotocography (CTG).** 2,126 exams, 21 features, three fetal states: pathologic (0), suspect (1), normal (2). OpenML has two versions: `data_id=1466` carries only the 10-class morphology target, so the 3-class version `data_id=1560` is used. Ten further columns encode the experts' morphology class, which nearly determines the fetal state; they are dropped to avoid label leakage.
- **Clinical DGP.** Synthetic five-level acuity (3 / 7 / 25 / 40 / 25%) from a heteroscedastic ordered probit on physiological covariates. Exponential tilting has a closed form, so shifted samples and the density ratio are exact. The noise grows with age by design; without such a dependence a covariate shift need not hurt coverage.
- **KTAS (optional).** To include the Korean Triage and Acuity Scale data in experiments 2, 3 and 5:
  1. Obtain the record-level file of Moon, Shim, Park and Park (2019), PLOS ONE 14(9): e0216972 (semicolon-separated, with columns such as `KTAS_expert`, `NRS_pain`, `SBP`).
  2. Save it as `data/ktas.csv` and rerun `python experiments/run_all.py`.

  The parser is tested against a hand-written file in the published layout, not against the original, and no KTAS results are reported here.

`adapters/healstation_adapter.py` applies Mondrian sets, Clopper-Pearson bounds and the escalation policy to any CSV or JSON export of `(case_id, true_acuity, prob_0, ..., subgroup)`. It is an optional interface; the repository contains no HealStation data or results.

## Layout

```text
src/conformal_triage/   scores, quantiles, predictors, bounds, escalation, models, data
experiments/            exp1 to exp5, run_all.py, common.py (plumbing), render.py (tables)
tests/                  theorem checks, edge cases, leakage checks
adapters/               optional command-line interface for exported probabilities
results/, figures/      generated output
```

## Limitations

- The guarantees are averages over calibration draws and over patients in the stated group. They say nothing about an individual or about subgroups that were not calibrated.
- CTG rows are overlapping segments of 352 recordings. Random row splits are exchangeable within this collection, but the resulting guarantee concerns another segment, not a new patient. With splits by acquisition date (experiment 2, `blocked`), accuracy is lower and coverage varies several times more between splits.
- Weighted CP corrects a change in patient mix. It does not correct a change in P(Y | X), and it is undefined when the target contains patients of a kind the source never saw.
- The logistic domain classifier is correctly specified for exponential tilting, so the synthetic experiment is favourable to the estimated density ratio.
- Mondrian CP at α = 0.02 needs 49 calibration cases per class. CTG supplies about 61 pathologic cases, so that threshold is close to the maximum score and unstable.
- Neither dataset is a prospective emergency-department cohort. Nothing here is validated for clinical use.

## References

```bibtex
@book{vovk2005algorithmic, title={Algorithmic Learning in a Random World},
  author={Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn}, publisher={Springer}, year={2005}}
@inproceedings{vovk2012conditional, title={Conditional validity of inductive conformal predictors},
  author={Vovk, Vladimir}, booktitle={Asian Conference on Machine Learning}, year={2012}}
@article{sadinle2019least, title={Least ambiguous set-valued classifiers with bounded error levels},
  author={Sadinle, Mauricio and Lei, Jing and Wasserman, Larry},
  journal={Journal of the American Statistical Association}, volume={114}, number={525}, pages={223--234}, year={2019}}
@inproceedings{tibshirani2019conformal, title={Conformal prediction under covariate shift},
  author={Tibshirani, Ryan J. and Foygel Barber, Rina and Cand{\`e}s, Emmanuel J. and Ramdas, Aaditya},
  booktitle={Advances in Neural Information Processing Systems}, year={2019}}
@inproceedings{romano2020classification, title={Classification with valid and adaptive coverage},
  author={Romano, Yaniv and Sesia, Matteo and Cand{\`e}s, Emmanuel J.},
  booktitle={Advances in Neural Information Processing Systems}, year={2020}}
@inproceedings{angelopoulos2021uncertainty, title={Uncertainty sets for image classifiers using conformal prediction},
  author={Angelopoulos, Anastasios N. and Bates, Stephen and Malik, Jitendra and Jordan, Michael I.},
  booktitle={International Conference on Learning Representations}, year={2021}}
@inproceedings{angelopoulos2024conformal, title={Conformal risk control},
  author={Angelopoulos, Anastasios N. and Bates, Stephen and Fisch, Adam and Lei, Lihua and Schuster, Tal},
  booktitle={International Conference on Learning Representations}, year={2024}}
@article{ayres2000sisporto, title={SisPorto 2.0: a program for automated analysis of cardiotocograms},
  author={Ayres-de-Campos, Diogo and Bernardes, Jo{\~a}o and Garrido, Ant{\'o}nio and Marques-de-S{\'a}, Joaquim and Pereira-Leite, Lu{\'i}s},
  journal={Journal of Maternal-Fetal Medicine}, volume={9}, number={5}, pages={311--318}, year={2000}}
```
