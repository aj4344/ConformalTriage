# ConformalTriage

A triage model with high overall accuracy can still miss a large share of the few patients who need immediate care. Conformal prediction replaces the single predicted acuity by a set of acuities with a finite-sample coverage guarantee that needs no assumption on the model or the data distribution beyond exchangeability. This repository implements marginal, class-conditional (Mondrian), risk-controlling and covariate-shift-weighted conformal prediction from first principles in NumPy and SciPy, and measures on real and synthetic triage data where each guarantee holds, what it costs, and where it fails.

Derivations are in [THEORY.md](THEORY.md); the technical report is [report/report.pdf](report/report.pdf) ([source](report/report.tex)).

## Methods and guarantees

Labels are ordered with class 0 the most urgent. In the table:

- x is a patient's measurements, y an acuity label, and C(x) the set of labels predicted for that patient.
- α is the error rate you accept, and α_y or α_risk the same for one class or for the loss.
- n is the number of calibration patients, n_y the number in class y, and k = ⌈(1 − α)(n + 1)⌉.

[THEORY.md](THEORY.md) explains each method in plain words with small examples.

| Method | Guarantee | Assumption | Code |
|---|---|---|---|
| Split CP with LAC, APS or RAPS scores | P(Y ∈ C(X)) ≥ 1 − α; realized coverage follows Beta(k, n + 1 − k) for continuous scores | exchangeable data (i.i.d. for the Beta law) | `SplitConformalPredictor`, `beta_coverage_params` |
| Mondrian CP | P(Y ∈ C(X) \| Y = y) ≥ 1 − α_y for every class; finite threshold iff n_y ≥ ⌈1/α_y⌉ − 1 | exchangeable data | `MondrianConformalPredictor` |
| Conformal risk control | E[L(C(X), Y)] ≤ α_risk for the under-triage loss | exchangeable data; loss monotone, which needs η ≤ min w(y) | `ConformalRiskController`, `UnderTriageLoss` |
| Weighted CP | P(Y ∈ C(X)) ≥ 1 − α on the shifted target | known density ratio, unchanged P(Y \| X); approximate if the ratio is estimated | `WeightedShiftConformalPredictor` |
| Clopper-Pearson bound | P(true rate ≤ bound) ≥ 1 − δ | i.i.d. test cases | `clopper_pearson_upper` |

No conformal prediction library is used. scikit-learn supplies only the base classifiers and the OpenML download.

## Results

- Marginal coverage hides failures on urgent classes, for all three scores and both datasets. Class-conditional calibration removes them at the cost of larger sets.
- Risk control uses its budget almost exactly but bounds a population average, so it does not protect rare classes.
- Weighting repairs covariate shift until the effective sample runs out; the method then abstains by returning every label.
- Conformal routing does not improve on the trade-off of a tuned softmax threshold on CTG. It adds an error bound that holds in finite samples.
- CTG rows are not independent patients, and splitting by date shows it.

![Class-conditional coverage](figures/fig2_class_conditional_coverage.png)

*Coverage within each true class. Marginal methods reach 0.90 overall and fall below it on the rare urgent classes; Mondrian calibration restores each class to its own target.*

![Covariate shift](figures/fig4_covariate_shift_recovery.png)

*(a) Coverage under exponential tilting. (b) Effective sample size of the calibration weights against its large-sample limit; at strong shift a sample of 1,000 rarely contains the points that dominate the limit, so the empirical value is optimistic. (c) Shift between baseline-heart-rate cohorts of CTG.*


<!-- results:begin -->

### Experiment 1: coverage law

Realized coverage over 1,000 calibration sets per size at α = 0.10, tested against Beta(k, n + 1 − k) with a Kolmogorov-Smirnov (KS) test. The last two columns repeat the whole test on independent streams: the number of p-values below 0.05, and a KS test of the repeated p-values against Uniform(0, 1), their distribution when the Beta law holds.

| n | Law | Mean, theory / observed | S.d., theory / observed | KS D | KS p | Repeats with p < 0.05 | Uniformity p |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | Beta(91, 10) | 0.9010 / 0.9012 | 0.0296 / 0.0288 | 0.017 | 0.917 | 1 of 100 | 0.006 |
| 300 | Beta(271, 30) | 0.9003 / 0.9015 | 0.0172 / 0.0169 | 0.045 | 0.033 | 9 of 100 | 0.857 |
| 1,000 | Beta(901, 100) | 0.9001 / 0.9000 | 0.0095 / 0.0091 | 0.025 | 0.561 | 6 of 100 | 0.426 |

The headline p-value at n = 300 is 0.033: below 0.05, above the Bonferroni level 0.017 for three tests. The seed was not changed. Over all 300 repeats, 16 p-values (5.3%) are below 0.05; under the law the count lies between 8 and 23 with probability 95%. At n = 100 the 100 repeated p-values look non-uniform (p = 0.006). A follow-up of 1,000 repeats at n = 100 on new streams gives 6.1% below 0.05 and a uniformity p-value of 0.613, which is consistent with Uniform(0, 1).

### Experiment 2: class-conditional coverage

Mean ± standard deviation over 200 independent splits at α = 0.10. The clinical variant uses stricter levels for urgent classes: 0.02 / 0.05 / 0.10 on UCI CTG and 0.02 / 0.02 / 0.05 / 0.10 / 0.10 on Clinical DGP.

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

SSCV is the largest deviation from 0.90 over strata of equal set size with at least 20 test points. A stratum of empty sets has coverage zero by definition, which accounts for the large values of methods with a non-zero empty rate.

### Exchangeability audit on CTG

**The CTG rows are not independent patients.** The 2,126 rows are overlapping segments cut from 352 recordings made on 48 dates. Assigning whole dates, hence whole recordings, to a split gives a different picture from assigning rows:

| UCI CTG | Split by row | Split by date |
|---|---:|---:|
| Accuracy | 0.933 ± 0.012 | 0.873 ± 0.053 |
| Marginal LAC, overall coverage | 0.898 ± 0.018 | 0.898 ± 0.065 |
| Marginal LAC, pathologic coverage | 0.744 ± 0.084 | 0.697 ± 0.220 |
| Mondrian LAC, overall coverage | 0.902 ± 0.017 | 0.898 ± 0.071 |
| Mondrian LAC, pathologic coverage | 0.917 ± 0.060 | 0.888 ± 0.121 |

Accuracy falls from 0.933 to 0.873, and the spread of marginal coverage between splits is 3.6 times as large. This is what a violation of row-level exchangeability looks like when the model meets a new recording. Mean Mondrian coverage of pathologic cases is 0.888 with standard error 0.009: the mean stays near the target because dates are themselves assigned at random, but a single deployment can be far from it (standard deviation 0.121). All other CTG results in this file use row splits and concern new segments, not new patients.

### Experiment 3: conformal risk control

Test under-triage risk, mean ± standard error over 200 splits, at three of the 15 target levels.

| Method | Risk at 0.02 | Risk at 0.05 | Risk at 0.10 | Set size at 0.05 |
|---|---:|---:|---:|---:|
| UCI CTG: Conformal risk control | 0.0191 ± 0.0005 | 0.0504 ± 0.0008 | 0.0998 ± 0.0011 | 0.97 |
| UCI CTG: Conformal risk control, 25 redraws | 0.01921 ± 0.00011 | 0.04910 ± 0.00015 | 0.09869 ± 0.00018 |  |
| UCI CTG: Split CP (LAC) | 0.0111 ± 0.0004 | 0.0287 ± 0.0006 | 0.0615 ± 0.0009 | 1.04 |
| UCI CTG: Naive cumulative softmax | 0.0081 ± 0.0003 | 0.0131 ± 0.0004 | 0.0181 ± 0.0004 | 1.16 |
| Clinical DGP: Conformal risk control | 0.0198 ± 0.0002 | 0.0497 ± 0.0003 | 0.0995 ± 0.0005 | 1.50 |
| Clinical DGP: Conformal risk control, 25 redraws | 0.01972 ± 0.00004 | 0.04970 ± 0.00006 | 0.09971 ± 0.00008 |  |
| Clinical DGP: Split CP (LAC) | 0.0078 ± 0.0001 | 0.0217 ± 0.0002 | 0.0449 ± 0.0003 | 1.89 |
| Clinical DGP: Naive cumulative softmax | 0.0037 ± 0.0001 | 0.0076 ± 0.0001 | 0.0134 ± 0.0001 | 2.37 |

The theorem bounds an expectation. On CTG the mean over 200 splits lies above the target at 7 of 15 levels, by at most 0.57 standard errors, which is consistent with Monte Carlo variation around a nearly tight bound. Redrawing the calibration/test cut 25 times per split reduces that variation; the mean is then above the target at 0 levels on CTG and 0 on the DGP.

**Risk control bounds a population average, not the risk of a subgroup.** At target 0.10 on the DGP it meets the target and still auto-handles 43.4% of high-acuity patients (experiment 5), because they are few and barely move the average. Mondrian APS at the same nominal level auto-handles 2.7%. Protecting a rare class needs class-conditional calibration, or a loss whose severity weights grow with inverse class prevalence.

### Experiment 4: covariate shift

Coverage at target 0.90, mean ± standard deviation over 200 trials. The numbered columns are shift magnitudes ‖β‖ on the DGP; the last two columns are the CTG baseline-heart-rate cohorts.

| Method | 0 | 0.6 | 1.2 | 2.4 | CTG overlapping | CTG disjoint |
|---|---:|---:|---:|---:|---:|---:|
| Split CP | 0.900 ± 0.012 | 0.857 ± 0.015 | 0.817 ± 0.018 | 0.791 ± 0.020 | 0.831 ± 0.034 | 0.591 ± 0.071 |
| Weighted CP, oracle ratio | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.899 ± 0.026 | 0.928 ± 0.060 | 0.897 ± 0.030 | undefined |
| Weighted CP, estimated ratio | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.899 ± 0.026 | 0.929 ± 0.054 | 0.906 ± 0.029 | 0.996 ± 0.006 |
| Weighted CP, estimated ratio, capped at 10 | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.893 ± 0.021 | 0.882 ± 0.033 | 0.907 ± 0.029 | 0.995 ± 0.008 |
| Oracle, effective share of sample | 1.000 | 0.613 | 0.170 | 0.017 | 0.457 | undefined |
| Oracle, share of infinite thresholds | 0.000 | 0.000 | 0.004 | 0.413 | 0.000 | undefined |

At ‖β‖ = 2.4, 41.3% of the oracle thresholds are infinite. This is the finite-sample abstention rule of weighted conformal prediction at work: when the new patient's own share of the total weight exceeds α, no finite threshold is valid, so the method returns every label and leaves the decision to a physician. It becomes frequent as the effective share of the calibration sample (Kish n_eff / n) falls to 0.017. Capping estimated weights at 10 removes the abstentions and lets coverage drop to 0.882.

### Experiment 5: escalation policy

Auto = share of all cases handled without a physician; miss rate = share of high-acuity patients who are auto-handled; mean ± standard deviation over 200 splits. UCB = one-sided 95% Clopper-Pearson bound per test split, averaged.

| Policy | Auto | Miss rate | Miss UCB |
|---|---:|---:|---:|
| UCI CTG: Softmax threshold, tuned on calibration data, level = 0.02 | 0.737 ± 0.079 | 0.030 ± 0.036 | 0.129 |
| UCI CTG: Softmax threshold, tuned on calibration data, level = 0.05 | 0.805 ± 0.060 | 0.052 ± 0.045 | 0.160 |
| UCI CTG: Softmax threshold, tuned on calibration data, level = 0.10 | 0.866 ± 0.043 | 0.099 ± 0.063 | 0.221 |
| UCI CTG: Softmax Threshold (hindsight oracle, non-deployable), τ = 0.95 | 0.700 ± 0.050 | 0.017 ± 0.024 | 0.111 |
| UCI CTG: Softmax Threshold (hindsight oracle, non-deployable), τ = 0.80 | 0.837 ± 0.020 | 0.071 ± 0.051 | 0.186 |
| UCI CTG: Marginal APS, α = 0.02 | 0.654 ± 0.042 | 0.012 ± 0.020 | 0.103 |
| UCI CTG: Marginal APS, α = 0.05 | 0.742 ± 0.029 | 0.035 ± 0.032 | 0.136 |
| UCI CTG: Marginal APS, α = 0.10 | 0.771 ± 0.023 | 0.070 ± 0.048 | 0.184 |
| UCI CTG: Mondrian APS, α = 0.02 | 0.419 ± 0.153 | 0.006 ± 0.014 | 0.093 |
| UCI CTG: Mondrian APS, α = 0.05 | 0.634 ± 0.068 | 0.025 ± 0.029 | 0.122 |
| UCI CTG: Mondrian APS, α = 0.10 | 0.715 ± 0.036 | 0.052 ± 0.042 | 0.161 |
| UCI CTG: Conformal risk control, α = 0.02 | 0.842 ± 0.030 | 0.079 ± 0.050 | 0.197 |
| UCI CTG: Conformal risk control, α = 0.05 | 0.895 ± 0.021 | 0.134 ± 0.073 | 0.264 |
| UCI CTG: Conformal risk control, α = 0.10 | 0.804 ± 0.026 | 0.049 ± 0.042 | 0.156 |
| Clinical DGP: Softmax threshold, tuned on calibration data, level = 0.02 | 0.314 ± 0.063 | 0.021 ± 0.011 | 0.034 |
| Clinical DGP: Softmax threshold, tuned on calibration data, level = 0.05 | 0.406 ± 0.053 | 0.050 ± 0.017 | 0.069 |
| Clinical DGP: Softmax threshold, tuned on calibration data, level = 0.10 | 0.499 ± 0.039 | 0.101 ± 0.024 | 0.126 |
| Clinical DGP: Softmax Threshold (hindsight oracle, non-deployable), τ = 0.95 | 0.070 ± 0.010 | 0.000 ± 0.000 | 0.006 |
| Clinical DGP: Softmax Threshold (hindsight oracle, non-deployable), τ = 0.80 | 0.213 ± 0.043 | 0.007 ± 0.009 | 0.017 |
| Clinical DGP: Marginal APS, α = 0.02 | 0.072 ± 0.010 | 0.000 ± 0.000 | 0.006 |
| Clinical DGP: Marginal APS, α = 0.05 | 0.147 ± 0.014 | 0.003 ± 0.003 | 0.010 |
| Clinical DGP: Marginal APS, α = 0.10 | 0.295 ± 0.024 | 0.028 ± 0.012 | 0.044 |
| Clinical DGP: Mondrian APS, α = 0.02 | 0.093 ± 0.014 | 0.000 ± 0.001 | 0.007 |
| Clinical DGP: Mondrian APS, α = 0.05 | 0.171 ± 0.015 | 0.005 ± 0.004 | 0.013 |
| Clinical DGP: Mondrian APS, α = 0.10 | 0.321 ± 0.024 | 0.027 ± 0.009 | 0.042 |
| Clinical DGP: Conformal risk control, α = 0.02 | 0.158 ± 0.031 | 0.007 ± 0.007 | 0.016 |
| Clinical DGP: Conformal risk control, α = 0.05 | 0.494 ± 0.036 | 0.178 ± 0.031 | 0.209 |
| Clinical DGP: Conformal risk control, α = 0.10 | 0.808 ± 0.025 | 0.434 ± 0.036 | 0.472 |

**Two softmax baselines.** The primary one picks the smallest threshold whose miss rate on the calibration split is at most the stated level and is then evaluated once on the test split, so it uses the same labels as the conformal methods and never sees the test split. Its Clopper-Pearson bound is valid because the threshold is fixed before testing. The rule itself carries no finite-sample guarantee: it equates the empirical and the true miss rate and omits the +1 correction. On CTG its test miss rate at level 0.02 is 0.030 ± 0.003 (standard error). The hindsight curve sweeps fixed thresholds on the test split. Choosing a point on it uses the test labels, so neither the point nor a bound computed there is valid for new patients; it is shown for reference only.

**Conformal routing does not give a better frontier on CTG.** At a miss rate of 0.052 the tuned softmax threshold automates 80.5% of cases; Mondrian APS automates 71.5% at 0.052. On the DGP Mondrian APS is ahead at higher automation: 59.1% at 0.113 against 56.6% at 0.150. What Mondrian calibration adds is a bound on the miss rate that holds in finite samples.

<!-- results:end -->

## Reproduction

```bash
pip install -e .
pytest
python experiments/run_all.py
```

The full run takes about five minutes on four cores. It downloads CTG from OpenML on first use, writes `results/*.json` and `figures/`, and regenerates the tables above and `report/results.tex`. All randomness derives from master seed 42 through `numpy.random.SeedSequence` spawn keys, so results do not depend on the number of workers. `make report` compiles the PDF with `pdflatex`.

`python experiments/audit.py` checks that every number in this file and in the report comes from `results/`; with `--rerun` it also repeats all experiments and requires byte-identical output.

## Datasets

- **UCI Cardiotocography (CTG).** 2,126 exams, 21 features, three fetal states: pathologic (0), suspect (1), normal (2). OpenML has two versions: `data_id=1466` carries only the 10-class morphology target, so the 3-class version `data_id=1560` is used. Ten further columns encode the experts' morphology class, which nearly determines the fetal state; they are dropped to avoid label leakage. The OpenML file omits recording names, so the number of recordings is taken from the original UCI file and stored with its source.
- **Clinical DGP.** Synthetic five-level acuity (3 / 7 / 25 / 40 / 25%) from a heteroscedastic ordered probit on physiological covariates. Exponential tilting has a closed form, so shifted samples and the density ratio are exact. The noise grows with age by design; without such a dependence a covariate shift need not hurt coverage.
- **KTAS (optional, external use only).** The CSV loader `load_ktas_csv` is provided for users who have the Korean Triage and Acuity Scale data. KTAS is not part of the reproduced benchmark: no table or figure in this repository uses it. To include it in experiments 2, 3 and 5:
  1. Obtain the record-level file of Moon, Shim, Park and Park (2019), PLOS ONE 14(9): e0216972 (semicolon-separated, with columns such as `KTAS_expert`, `NRS_pain`, `SBP`).
  2. Save it as `data/ktas.csv` and rerun `python experiments/run_all.py`.

  The parser is tested against a hand-written file in the published layout, not against the original.

`adapters/healstation_adapter.py` applies Mondrian sets, Clopper-Pearson bounds and the escalation policy to any CSV or JSON export of `(case_id, true_acuity, prob_0, ..., subgroup)`. It is an optional interface; the repository contains no HealStation data or results.

## Layout

```text
src/conformal_triage/   scores, quantiles, predictors, bounds, escalation, models, data
experiments/            exp1 to exp5, run_all.py, common.py (plumbing), render.py (tables), audit.py
tests/                  theorem checks, edge cases, leakage checks, reported numbers
adapters/               optional command-line interface for exported probabilities
results/, figures/      generated output
```

## Limitations

<!-- limitations:begin -->

- **Row-level exchangeability fails on CTG.** The 2,126 rows come from 352 recordings on 48 dates. Holding out whole dates lowers accuracy from 0.933 to 0.873 and gives Mondrian pathologic coverage 0.888 ± 0.121. Guarantees from row splits concern another segment, not a new patient.
- **Small strata.** Mondrian CP at α = 0.02 needs 49 calibration cases in the class. CTG supplies 61.1 pathologic cases on average (minimum 49, maximum 72 over 200 splits), so that threshold is close to the maximum score and unstable.

<!-- limitations:end -->

- The guarantees are averages over calibration draws and over patients in the stated group. They say nothing about an individual or about subgroups that were not calibrated.
- Weighted CP corrects a change in patient mix. It does not correct a change in P(Y | X), and it is undefined when the target contains patients of a kind the source never saw.
- The logistic domain classifier is correctly specified for exponential tilting, so the synthetic experiment is favourable to the estimated density ratio.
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
