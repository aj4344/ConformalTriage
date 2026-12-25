# ConformalTriage: Finite-Sample Guarantees for Clinical Triage and Where They Stop

A triage model that outputs a single acuity level gives no finite-sample guarantee on how often it misses a high-acuity patient. Its accuracy can look acceptable while the errors fall on the few patients for whom they matter most. Conformal prediction replaces the single level by a set of levels that contains the true one with a chosen probability, for any model and any data distribution, as long as calibration and test patients are exchangeable. This repository asks two questions on real emergency-department records graded with the Korean Triage and Acuity Scale (KTAS). Does distribution-free calibration control under-triage when the training set is small? Does the guarantee survive a move to a different hospital? The answer is yes to the first, at the price of larger sets, and no to the second.

- [Technical report](report/report.pdf) (6 pages): methods, experiments and full results.
- [Theory](docs/THEORY.md): derivations and proofs, with small worked examples.
- [Study protocol](docs/PROTOCOL.md): questions, inputs, splits and comparisons, fixed before the KTAS results were computed, with every later change.

## Findings

The KTAS study uses 1,267 visits to two Korean emergency departments, graded by an expert panel (Moon et al., 2019). The levels are grouped into high (KTAS 1 and 2; 246 patients), urgent (3) and lower (4 and 5). The base model is a multinomial logistic regression on the measurements and the chief complaint recorded at triage.

- **Point predictions miss too many urgent patients.** The model misses 46.1% of high-acuity patients and has accuracy 68.4%. The triage nurse misses 13.4% and has accuracy 88.7%.
- **Class-conditional calibration controls this within the same population.** Marginal conformal sets reach their 90% target overall but cover only 77.2% of high-acuity patients. Mondrian sets cover 90.1% of them, with 1.86 of 3 classes per set on average.
- **The guarantee does not survive cross-hospital transfer.** Mondrian coverage of high-acuity patients falls from 91.8% to 80.7% in one direction and from 90.2% to 69.2% in the other. Weighting by an estimated density ratio does not repair it: coverage is 71.8% in the first direction, and in the second 78.3% of the high-class thresholds are infinite, so the sets carry little information. Recalibrating on 50 (a borderline case) and 200 labelled local patients restores coverage, but 88.3% and 87.9% of all patients are then flagged as possibly high.
- **As a second reader, conformal prediction adds no ranking ability.** Among patients the nurse graded 3 to 5, Mondrian sets flag 80.3% of the 34 cases the nurse under-triaged, and 45.6% of the others. Sorting by predicted risk flags the same patients; calibration only decides how many.

## Results

Target coverage is 90% (α = 0.10). "Most urgent class" is coverage of high-acuity patients on KTAS and of pathologic cases on UCI Cardiotocography (CTG), a second real dataset with a rare critical class. For a reader that names a single class, coverage is accuracy.

| Data | Method | Overall coverage | Most urgent class | Set size |
|---|---|---:|---:|---:|
| KTAS, both hospitals | Triage nurse | 0.887 ± 0.019 | 0.866 ± 0.045 | 1.00 |
| KTAS, both hospitals | Point prediction | 0.684 ± 0.029 | 0.539 ± 0.079 | 1.00 |
| KTAS, both hospitals | Marginal LAC | 0.902 ± 0.022 | 0.772 ± 0.067 | 1.74 |
| KTAS, both hospitals | Mondrian LAC | 0.904 ± 0.022 | 0.901 ± 0.052 | 1.86 |
| KTAS, hospital 1 to 2 | Mondrian LAC, home hospital | 0.904 ± 0.032 | 0.918 ± 0.082 | 2.14 |
| KTAS, hospital 1 to 2 | Mondrian LAC, new hospital | 0.873 ± 0.043 | 0.807 ± 0.128 | 2.16 |
| KTAS, hospital 1 to 2 | Mondrian LAC, recalibrated on 50 local patients | 0.928 ± 0.037 | 0.937 ± 0.065 | 2.45 |
| KTAS, hospital 2 to 1 | Mondrian LAC, home hospital | 0.900 ± 0.034 | 0.902 ± 0.061 | 1.90 |
| KTAS, hospital 2 to 1 | Mondrian LAC, new hospital | 0.849 ± 0.029 | 0.692 ± 0.067 | 1.79 |
| KTAS, hospital 2 to 1 | Mondrian LAC, recalibrated on 200 local patients | 0.906 ± 0.022 | 0.922 ± 0.059 | 2.42 |
| CTG, split by row | Point prediction | 0.933 ± 0.012 | 0.819 ± 0.074 | 1.00 |
| CTG, split by row | Marginal LAC | 0.898 ± 0.018 | 0.744 ± 0.084 | 0.94 |
| CTG, split by row | Mondrian LAC | 0.902 ± 0.017 | 0.917 ± 0.060 | 1.02 |
| CTG, split by date | Marginal LAC | 0.898 ± 0.065 | 0.697 ± 0.220 | 1.08 |
| CTG, split by date | Mondrian LAC | 0.898 ± 0.071 | 0.888 ± 0.121 | 1.22 |

Mean ± standard deviation over 200 random splits. The splits reuse the same patients, so the spread is not the uncertainty for new patients; the report gives bootstrap intervals over patients. LAC is the score 1 − p(y | x). Results for every method, error level and dataset are in the [report](report/report.pdf) and in `results/`.

![Coverage by acuity class on emergency patients](figures/ktas_fig1_coverage.png)

*Coverage by acuity class on KTAS. Marginal methods meet the overall target by over-covering the common classes and under-covering the high-acuity class. Mondrian calibration brings each class to the target. Right: with all five KTAS levels, level 1 has too few patients for a stable threshold.*

![Coverage after moving to another hospital](figures/ktas_fig2_transfer.png)

*Transfer between hospitals. (a) High-acuity coverage without labels from the new hospital. (b), (c) Thresholds recomputed on local patients: coverage, and the share of patients flagged as possibly high. Hollow markers: the high-class threshold is infinite in more than 5% of cases.*

## Methods Implemented

All conformal methods are written from first principles in NumPy and SciPy, without a conformal prediction library. scikit-learn supplies the base classifiers.

| Method | Guarantee | Requires |
|---|---|---|
| Split CP with LAC, APS and RAPS scores | P(Y ∈ C(X)) ≥ 1 − α | exchangeability |
| Mondrian CP | P(Y ∈ C(X) \| Y = y) ≥ 1 − α_y for every class y | exchangeability |
| Conformal risk control | E[L(C(X), Y)] ≤ α for an asymmetric under-triage loss | exchangeability, monotone loss |
| Weighted CP, marginal and Mondrian | as above, on the shifted target population | known density ratio, unchanged P(Y \| X) |
| Clopper-Pearson bound | upper confidence bound on the miss rate | i.i.d. test cases |

A simulated five-level dataset with a known density ratio is used only to check the theorems, including the Beta law of realized coverage and the recovery of coverage under covariate shift.

## Reproduction

```bash
pip install -e .
pytest
python experiments/run_all.py
```

The full run takes five to seven minutes on four cores. The KTAS records are included; CTG is downloaded from OpenML on first use. All randomness derives from master seed 42. The run rewrites `results/`, `figures/` and the table above; `make report` then compiles the PDF. `python experiments/audit.py` checks that the numbers in this file and in the report match `results/`, and with `--rerun` it repeats every experiment and requires byte-identical output.

## Repository Layout

```text
src/conformal_triage/   scores, quantiles, predictors, bounds, escalation, models, data
experiments/            exp1 to exp5 (CTG and simulated data), ktas_internal.py,
                        ktas_transfer.py, run_all.py, audit.py
datasets/ktas/          published KTAS records with source, licence and hashes
docs/                   THEORY.md, PROTOCOL.md
report/                 LaTeX source and PDF
results/, figures/      generated output
tests/                  theorem checks, edge cases, leakage checks, reported numbers
adapters/               optional command-line interface
```

`adapters/healstation_adapter.py` is an optional CLI that applies Mondrian sets, risk bounds and the escalation policy to exported triage probabilities (CSV or JSON). No external HealStation data or results are included.

The KTAS data are from Moon et al. (2019), PLOS ONE 14(9): e0216972, under CC BY 4.0; see [SOURCE.md](datasets/ktas/SOURCE.md). The nurse's grade, the hospital and everything recorded after triage are never model inputs.

## Limitations

- **Not validated for clinical use.** The methods are known, and conformal prediction has been applied to triage before. This is a careful application and test, not a new method or a clinical tool.
- **One small retrospective study.** The data come from two hospitals in one country. The labels are expert judgements, not patient outcomes. They were made from the nurse's records, which may favour the nurse in the comparison.
- **Not a blind pre-registration.** An exploratory run on the KTAS data came before the protocol, which states this.
- **The cause of the transfer failure is not identified.** The patient mix and the relation between symptoms and acuity may both change. Weighting can only correct the first.
- **Simple rules are competitive.** On KTAS, a softmax threshold tuned on calibration data handles 32.1% of cases automatically, against 21.0% for Mondrian APS, but misses more high-acuity patients (10.5% against 4.6%). On CTG, at a miss rate of 5.2%, it handles 80.5% against 71.5%. It carries no finite-sample guarantee.
- **Risk control protects the average, not the subgroup.** At target risk 0.10 it still handles 23.2% of high-acuity KTAS patients automatically.
- **Row-level exchangeability fails on CTG.** The 2,126 rows are segments of 352 recordings made on 48 dates. Holding out whole dates lowers accuracy from 0.933 to 0.873, and Mondrian coverage of pathologic cases becomes 0.888 ± 0.121. Row splits therefore speak about new segments, not new patients.
- **Small classes give unstable thresholds.** At α = 0.02 a class needs 49 calibration cases for a finite threshold; CTG supplies 61.1 pathologic cases on average.

## References

```bibtex
@article{moon2019triage,
  title = {Triage accuracy and causes of mistriage using the {Korean Triage and Acuity Scale}},
  author = {Moon, S.-H. and Shim, J. L. and Park, K.-S. and Park, C.-S.},
  journal = {PLOS ONE}, volume = {14}, number = {9}, pages = {e0216972}, year = {2019}
}
@book{vovk2005algorithmic,
  title = {Algorithmic Learning in a Random World},
  author = {Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn},
  publisher = {Springer}, year = {2005}
}
@inproceedings{vovk2012conditional,
  title = {Conditional validity of inductive conformal predictors},
  author = {Vovk, Vladimir},
  booktitle = {Asian Conference on Machine Learning}, year = {2012}
}
@article{sadinle2019least,
  title = {Least ambiguous set-valued classifiers with bounded error levels},
  author = {Sadinle, Mauricio and Lei, Jing and Wasserman, Larry},
  journal = {Journal of the American Statistical Association}, volume = {114}, number = {525}, pages = {223--234}, year = {2019}
}
@inproceedings{tibshirani2019conformal,
  title = {Conformal prediction under covariate shift},
  author = {Tibshirani, Ryan J. and Foygel Barber, Rina and Cand{\`e}s, Emmanuel J. and Ramdas, Aaditya},
  booktitle = {Advances in Neural Information Processing Systems}, year = {2019}
}
@inproceedings{romano2020classification,
  title = {Classification with valid and adaptive coverage},
  author = {Romano, Yaniv and Sesia, Matteo and Cand{\`e}s, Emmanuel J.},
  booktitle = {Advances in Neural Information Processing Systems}, year = {2020}
}
@inproceedings{angelopoulos2021uncertainty,
  title = {Uncertainty sets for image classifiers using conformal prediction},
  author = {Angelopoulos, Anastasios N. and Bates, Stephen and Malik, Jitendra and Jordan, Michael I.},
  booktitle = {International Conference on Learning Representations}, year = {2021}
}
@inproceedings{angelopoulos2024conformal,
  title = {Conformal risk control},
  author = {Angelopoulos, Anastasios N. and Bates, Stephen and Fisch, Adam and Lei, Lihua and Schuster, Tal},
  booktitle = {International Conference on Learning Representations}, year = {2024}
}
@article{ayres2000sisporto,
  title = {SisPorto 2.0: a program for automated analysis of cardiotocograms},
  author = {Ayres-de-Campos, Diogo and Bernardes, Jo{\~a}o and Garrido, Ant{\'o}nio and Marques-de-S{\'a}, Joaquim and Pereira-Leite, Lu{\'i}s},
  journal = {Journal of Maternal-Fetal Medicine}, volume = {9}, number = {5}, pages = {311--318}, year = {2000}
}
```
