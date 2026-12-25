# ConformalTriage

This project tests conformal prediction for triage on real patients from two Korean emergency departments, on public fetal monitoring records, and on simulated data.

**The question.** When a triage model is trained on a small real dataset, how often does it miss urgent patients, can conformal prediction control that, and does the control survive a move to a different hospital?

Conformal prediction replaces the single predicted urgency class by a set of classes. The set contains the true class at least as often as asked, for any model, as long as new patients resemble the calibration patients. The methods are known. This repository implements them from first principles in NumPy and SciPy, without a conformal prediction library, and reports where each guarantee holds, what it costs, and where it fails.

- [SUMMARY.md](SUMMARY.md): one page in simple English.
- [PROTOCOL.md](PROTOCOL.md): the plan of the emergency-patient study, committed before its results, with every later change.
- [THEORY.md](THEORY.md): why each method works, with small examples.
- [report/report.pdf](report/report.pdf): the technical report ([source](report/report.tex)).

Built with Claude Code.

## Results on real emergency patients

1,267 visits to two hospitals, rated by an expert panel (Moon et al., 2019). Three classes: high (KTAS levels 1 and 2), urgent (3) and lower (4 and 5). The model is a logistic regression on what is known at triage: age, vital signs, mental status, pain, arrival mode and the chief complaint.

<!-- patients:begin -->

**In short**

1. **The model alone is not safe.** It misses 46.1% of high-acuity patients. The triage nurse misses 13.4% of the same patients.
2. **Conformal prediction controls the misses, at a price.** Mondrian sets contain "high" for 90.1% of high-acuity patients (target 90%), but keep 1.86 of 3 classes on average. The usual marginal method reaches the overall target and covers only 77.2% of high-acuity patients.
3. **The control does not survive a move to another hospital.** High-acuity coverage falls to 80.7% from hospital 1 to 2 and to 69.2% from 2 to 1. Weighting does not repair it. Recalibration needs 50 and 200 labelled patients from the new hospital, and then sends 88.3% and 87.9% of all patients to the high-acuity stream.
4. **As a second reader it catches many nurse misses, but conformal prediction does not rank patients better.** It flags 80.3% of the 34 patients the nurse under-rated and 45.6% of the others. Flagging the same number by predicted risk gives the same patients.

### A. The model and the nurse

Both are compared with the expert panel on the same test patients. "Missed" means that a high-acuity patient was placed in a lower class.

| Reader | Accuracy | Macro-F1 | Calibration error | High-acuity missed |
|---|---:|---:|---:|---:|
| Model, measurements only | 0.612 ± 0.030 | 0.573 ± 0.035 | 0.076 ± 0.020 | 0.662 ± 0.077 |
| Model, measurements and chief complaint | 0.684 ± 0.029 | 0.667 ± 0.032 | 0.075 ± 0.018 | 0.461 ± 0.079 |
| Triage nurse | 0.887 ± 0.019 | 0.885 ± 0.020 |  | 0.134 ± 0.045 |

*Mean ± standard deviation over 200 random splits. The splits reuse the same 1,267 patients, so the spread is not the uncertainty for new patients.*

**The nurse is better than the model.** The model's accuracy is lower by 20.2 points (95% interval 17.8 to 22.5), and it misses more high-acuity patients by 32.0 points (95% interval 26.6 to 37.5). The experts judged from the nurse's records, which may favour the nurse.

For new patients, the interval for the model's missed share is 45.8% (41.0 to 50.6). With Mondrian sets it is 9.7% (7.2 to 12.5). Intervals count every patient once, so their centres can differ slightly from the table.

### B. Coverage at error rate 0.10

Coverage is the share of patients whose set contains the expert's class. The number of patients in each class is in brackets.

| Method | Overall | High (246) | Urgent (487) | Lower (534) | Set size |
|---|---:|---:|---:|---:|---:|
| Most probable class only | 0.684 ± 0.029 | 0.539 ± 0.079 | 0.671 ± 0.059 | 0.762 ± 0.050 | 1.00 ± 0.00 |
| Marginal LAC | 0.902 ± 0.022 | 0.772 ± 0.067 | 0.923 ± 0.030 | 0.943 ± 0.027 | 1.74 ± 0.09 |
| Marginal APS | 0.904 ± 0.023 | 0.779 ± 0.068 | 0.925 ± 0.031 | 0.942 ± 0.027 | 1.85 ± 0.09 |
| Marginal RAPS | 0.903 ± 0.023 | 0.769 ± 0.069 | 0.929 ± 0.033 | 0.942 ± 0.026 | 1.84 ± 0.09 |
| Mondrian LAC | 0.904 ± 0.022 | 0.901 ± 0.052 | 0.907 ± 0.035 | 0.903 ± 0.035 | 1.86 ± 0.12 |
| Mondrian LAC, stricter for urgent classes | 0.940 ± 0.019 | 0.988 ± 0.019 | 0.957 ± 0.026 | 0.903 ± 0.035 | 2.33 ± 0.11 |

*Mean ± standard deviation over 200 random splits. The splits reuse the same 1,267 patients, so the spread is not the uncertainty for new patients.*

The last row uses error rates 0.02 / 0.05 / 0.10. No threshold was infinite.

![Coverage by class on emergency patients](figures/ktas_fig1_coverage.png)

**Five levels do not work with this many patients.** Level 1 has 26 patients, of whom 8.8 reach calibration on average (4 to 14). A finite threshold needs 9. In 44.5% of splits Mondrian therefore puts level 1 in every set.

| Method | Overall | Level 1 (26) | Level 2 (220) | Level 3 (487) | Level 4 (459) | Level 5 (75) | Set size | Splits with an infinite threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Most probable class only | 0.628 ± 0.033 | 0.586 | 0.450 | 0.712 | 0.716 | 0.076 | 1.00 | 0.0% |
| Marginal LAC | 0.902 ± 0.025 | 0.682 | 0.836 | 0.961 | 0.962 | 0.437 | 2.23 | 0.0% |
| Marginal APS | 0.901 ± 0.024 | 0.657 | 0.825 | 0.957 | 0.956 | 0.509 | 2.34 | 0.0% |
| Marginal RAPS | 0.901 ± 0.025 | 0.692 | 0.820 | 0.963 | 0.954 | 0.485 | 2.30 | 0.0% |
| Mondrian LAC | 0.905 ± 0.023 | 0.960 | 0.904 | 0.903 | 0.904 | 0.915 | 3.30 | 44.5% |
| Mondrian LAC, stricter for urgent classes | 0.940 ± 0.019 | 1.000 | 0.986 | 0.954 | 0.904 | 0.915 | 4.04 | 100.0% |

*Mean ± standard deviation over 200 random splits. The splits reuse the same 1,267 patients, so the spread is not the uncertainty for new patients.*

### C. Risk control and routing

Test under-triage risk of conformal risk control, mean ± standard error over the splits:

| Target risk | Risk | Set size |
|---|---:|---:|
| 0.02 | 0.0198 ± 0.0007 | 2.36 |
| 0.05 | 0.0493 ± 0.0011 | 1.86 |
| 0.10 | 0.0986 ± 0.0015 | 1.40 |

*Mean ± standard error over 200 random splits. The splits reuse the same 1,267 patients, so the spread is not the uncertainty for new patients.*

The mean is above the target at 1 of 15 levels, and at 0 after 25 redraws per split. The average is controlled, but high-acuity patients are not protected: at target 0.10 this policy handles 23.2% of them automatically.

Routing: a case is handled automatically if its set holds one class and that class is not high. Miss rate = share of high-acuity patients handled automatically. UCB = one-sided 95% Clopper-Pearson bound per split, averaged.

| Policy | Handled automatically | Miss rate | Miss UCB |
|---|---:|---:|---:|
| Softmax threshold, tuned on calibration data, level = 0.02 | 0.103 ± 0.066 | 0.026 ± 0.031 | 0.099 |
| Softmax threshold, tuned on calibration data, level = 0.05 | 0.201 ± 0.072 | 0.056 ± 0.044 | 0.141 |
| Softmax threshold, tuned on calibration data, level = 0.10 | 0.322 ± 0.078 | 0.105 ± 0.057 | 0.203 |
| Softmax Threshold (hindsight oracle, non-deployable), τ = 0.95 | 0.028 ± 0.024 | 0.006 ± 0.013 | 0.070 |
| Softmax Threshold (hindsight oracle, non-deployable), τ = 0.80 | 0.198 ± 0.072 | 0.059 ± 0.045 | 0.145 |
| Marginal APS, level = 0.02 | 0.009 ± 0.011 | 0.003 ± 0.008 | 0.065 |
| Marginal APS, level = 0.05 | 0.065 ± 0.035 | 0.018 ± 0.022 | 0.088 |
| Marginal APS, level = 0.10 | 0.205 ± 0.051 | 0.066 ± 0.043 | 0.154 |
| Mondrian APS, level = 0.02 | 0.010 ± 0.012 | 0.001 ± 0.005 | 0.062 |
| Mondrian APS, level = 0.05 | 0.083 ± 0.038 | 0.013 ± 0.019 | 0.081 |
| Mondrian APS, level = 0.10 | 0.211 ± 0.049 | 0.046 ± 0.033 | 0.128 |
| Conformal risk control, level = 0.02 | 0.073 ± 0.037 | 0.017 ± 0.023 | 0.087 |
| Conformal risk control, level = 0.05 | 0.231 ± 0.062 | 0.075 ± 0.047 | 0.166 |
| Conformal risk control, level = 0.10 | 0.512 ± 0.081 | 0.232 ± 0.073 | 0.351 |

*Mean ± standard deviation over 200 random splits. The splits reuse the same 1,267 patients, so the spread is not the uncertainty for new patients.*

![Routing on emergency patients](figures/ktas_fig4_routing.png)

**Neither policy wins outright at level 0.10.** The tuned softmax threshold handles 32.1% (30.2 to 34.0) of cases against 21.0% (19.7 to 22.2) for Mondrian APS, and misses 10.5% (8.1 to 13.1) of high-acuity patients against 4.6% (3.4 to 5.9). Both differences exclude zero. At a similar miss rate the two are close: softmax at level 0.05 handles 20.1% and misses 5.6%; Mondrian APS at 0.10 handles 21.1% and misses 4.6%. The softmax rule has no guarantee: its mean miss rate is slightly above its level at 6 of 6 levels.

### D. Moving to another hospital

The model and its thresholds come from one hospital only. Hospital 1 is a local department (688 patients, 12.5% high-acuity), hospital 2 a regional one (579, 27.6%). "Home" tests on held-out patients of the same hospital, "new hospital" on every patient of the other one.

![Moving to another hospital](figures/ktas_fig2_transfer.png)

| Method | 1 to 2: high-acuity coverage | Set size | Infinite thresholds | 2 to 1: high-acuity coverage | Set size | Infinite thresholds |
|---|---:|---:|---:|---:|---:|---:|
| Home: Most probable class only | 0.361 ± 0.137 | 1.00 |  | 0.575 ± 0.106 | 1.00 |  |
| Home: Marginal LAC | 0.556 ± 0.170 | 1.81 |  | 0.852 ± 0.071 | 1.84 |  |
| Home: Mondrian LAC | 0.918 ± 0.082 | 2.14 | 0.0% | 0.902 ± 0.061 | 1.90 | 0.0% |
| New hospital: Most probable class only | 0.154 ± 0.080 | 1.00 |  | 0.455 ± 0.067 | 1.00 |  |
| New hospital: Marginal LAC | 0.357 ± 0.167 | 1.83 |  | 0.642 ± 0.067 | 1.75 |  |
| New hospital: Mondrian LAC | 0.807 ± 0.128 | 2.16 | 0.0% | 0.692 ± 0.067 | 1.79 | 0.0% |
| New hospital: Weighted marginal LAC | 0.649 ± 0.160 | 2.02 | 24.0% | 0.836 ± 0.063 | 2.42 | 41.7% |
| New hospital: Weighted marginal LAC, capped | 0.553 ± 0.225 | 2.16 | 0.0% | 0.775 ± 0.092 | 2.24 | 7.5% |
| New hospital: Weighted Mondrian LAC | 0.718 ± 0.211 | 2.24 | 38.8% | 0.937 ± 0.068 | 2.70 | 78.3% |
| New hospital: Weighted Mondrian LAC, capped | 0.972 ± 0.026 | 2.68 | 69.6% | 0.956 ± 0.030 | 2.74 | 80.8% |

*Mean ± standard deviation over 200 random splits. The splits reuse the same 1,267 patients, so the spread is not the uncertainty for new patients.*

**Mondrian coverage drops in both directions.** From hospital 1 to 2 it goes from 92.4% (89.2 to 95.1) to 80.7% (77.6 to 83.7), and from 2 to 1 from 90.6% (87.5 to 93.4) to 69.2% (61.4 to 76.5) (95% intervals over patients). Both drops exclude zero.

**Weighting does not repair it.** The estimated weights put almost everything on a few calibration patients: the high class is left with an effective 2.1 and 5.5 patients, when a finite threshold needs 9 even without weights. Part of this may come from the weight model, which has many text columns and few patients. From 1 to 2 coverage is 0.718, lower than without weights. Where weighted coverage is above the target, the threshold is infinite for 69.6% to 80.8% of patients: their sets contain high because the method gave up. This study cannot tell how much of the loss comes from a different patient mix and how much from a different relation between symptoms and urgency. [THEORY.md](THEORY.md) explains why weighting could only fix the first.

**Recalibration works, but the result is not very useful.** Only the thresholds are recomputed, on labelled patients of the new hospital. "Restored" was defined in advance: mean coverage of at least 0.88 and a finite threshold in at least 95% of splits.

| Direction and sample | High-acuity in sample | High-acuity coverage | Finite threshold | Splits under 0.80 | Set size | All patients flagged high | Restored |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 to 2, 25 patients | 7.0 | 0.978 ± 0.054 | 22.5% | 2.5% | 2.69 | 96.2% | no |
| 1 to 2, 50 patients | 13.9 | 0.937 ± 0.065 | 95.0% | 4.0% | 2.45 | 88.3% | yes |
| 1 to 2, 100 patients | 27.9 | 0.914 ± 0.059 | 100.0% | 3.5% | 2.34 | 84.4% | yes |
| 1 to 2, 200 patients | 55.8 | 0.908 ± 0.050 | 100.0% | 2.5% | 2.28 | 83.4% | yes |
| 2 to 1, 25 patients | 3.2 | 0.998 ± 0.017 | 1.0% | 0.0% | 2.69 | 99.8% | no |
| 2 to 1, 50 patients | 6.3 | 0.987 ± 0.043 | 16.0% | 1.5% | 2.60 | 97.7% | no |
| 2 to 1, 100 patients | 12.5 | 0.934 ± 0.073 | 92.5% | 7.5% | 2.47 | 89.2% | no |
| 2 to 1, 200 patients | 24.8 | 0.922 ± 0.059 | 100.0% | 5.0% | 2.42 | 87.9% | yes |

*Mean ± standard deviation over 200 random splits. The splits reuse the same 1,267 patients, so the spread is not the uncertainty for new patients.*

The smallest size that restores coverage is 50 from 1 to 2 and 200 from 2 to 1. The first result is borderline: exactly 95% of its thresholds are finite. From 2 to 1, 100 patients just miss (92.5% finite). Read these as rough sizes: other random splits could move either by one step. Coverage near 100% at the smallest sizes means that every set contains high. Large sets are not only a transfer problem: at home, 69.1% (hospital 1) and 59.0% (hospital 2) of patients are already flagged high, because the model separates the classes poorly.

### E. Second reader for the nurse

The nurse rated 1,035 patients as level 3 to 5. The experts put 34 of them in the high class. A second reader flags patients for another look.

| Rule | Nurse misses caught (of 34) | Others flagged (of 1,001) |
|---|---:|---:|
| Mondrian LAC set contains high | 80.3% (72.1 to 87.6) | 45.6% (43.4 to 47.9) |
| Same number, highest risk | 80.3% (72.1 to 87.6) | 45.6% (43.4 to 47.9) |
| Same number, at random | 47.0% (46.4 to 47.5) | 46.6% (46.5 to 46.7) |
| Mondrian APS set contains high | 82.0% (75.2 to 88.1) | 53.1% (51.2 to 55.0) |
| Same number, highest risk | 84.5% (76.9 to 90.9) | 52.9% (50.7 to 55.2) |
| Same number, at random | 54.3% (53.7 to 54.9) | 53.9% (53.8 to 54.0) |

*95% intervals from 10,000 bootstrap resamples of patients. The splits reuse the same 1,267 patients, so the spread across splits is not the uncertainty for new patients, and it is not shown here. The intervals do not include the effect of training on other patients.*

- **Better than chance:** the Mondrian LAC rule catches more nurse misses than random flagging, by 33.3 points (95% interval 25.4 to 40.4).
- **Not better than sorting by risk:** the LAC rule is a cut-off on the predicted probability of high, so it flags the same patients. What calibration adds is the choice of how many to flag. The APS rule differs from sorting by risk by -2.5 points (95% interval -4.8 to 0.0), which does not show a winner.
- **The cost is high:** close to half of the other 1,001 patients are flagged too. The 90% guarantee is for all high-acuity patients, not for those the nurse missed.

<!-- patients:end -->

The risk-control sweep over all targets is drawn in [figures/ktas_fig3_risk_control.png](figures/ktas_fig3_risk_control.png).

## Results on fetal monitoring records

UCI Cardiotocography (CTG): real records, with the fetal state in the role of urgency. The pathologic class is rare, so marginal methods can fail on it.

![Class-conditional coverage](figures/fig2_class_conditional_coverage.png)

*Coverage within each true class on CTG and on simulated data. Marginal methods reach 0.90 overall and fall below it on the rare urgent classes; Mondrian calibration restores each class to its own target.*

<!-- fetal:begin -->

### Experiment 2: class-conditional coverage

Mean ± standard deviation over 200 independent splits at α = 0.10. The clinical variant uses levels 0.02 / 0.05 / 0.10.

| Method | Overall coverage | Pathologic (8.3%) | Suspect (13.9%) | Set size | Empty rate | SSCV |
|---|---:|---:|---:|---:|---:|---:|
| Softmax argmax | 0.933 ± 0.012 | 0.819 ± 0.074 | 0.745 ± 0.069 | 1.00 ± 0.00 | 0.000 ± 0.000 | 0.03 ± 0.01 |
| Marginal LAC | 0.898 ± 0.018 | 0.744 ± 0.084 | 0.637 ± 0.083 | 0.94 ± 0.02 | 0.062 ± 0.021 | 0.70 ± 0.36 |
| Marginal APS | 0.899 ± 0.018 | 0.882 ± 0.061 | 0.838 ± 0.054 | 1.05 ± 0.03 | 0.067 ± 0.015 | 0.85 ± 0.20 |
| Marginal RAPS | 0.899 ± 0.018 | 0.818 ± 0.074 | 0.754 ± 0.074 | 0.98 ± 0.03 | 0.039 ± 0.018 | 0.32 ± 0.41 |
| Mondrian LAC | 0.902 ± 0.017 | 0.917 ± 0.060 | 0.902 ± 0.047 | 1.02 ± 0.04 | 0.024 ± 0.017 | 0.13 ± 0.27 |
| Mondrian LAC, clinical levels | 0.915 ± 0.016 | 0.985 ± 0.026 | 0.954 ± 0.033 | 1.22 ± 0.11 | 0.001 ± 0.002 | 0.06 ± 0.03 |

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
| Conformal risk control | 0.0191 ± 0.0005 | 0.0504 ± 0.0008 | 0.0998 ± 0.0011 | 0.97 |
| Conformal risk control, 25 redraws | 0.01921 ± 0.00011 | 0.04910 ± 0.00015 | 0.09869 ± 0.00018 |  |
| Split CP (LAC) | 0.0111 ± 0.0004 | 0.0287 ± 0.0006 | 0.0615 ± 0.0009 | 1.04 |
| Naive cumulative softmax | 0.0081 ± 0.0003 | 0.0131 ± 0.0004 | 0.0181 ± 0.0004 | 1.16 |

The theorem bounds an expectation. The mean over 200 splits lies above the target at 7 of 15 levels, by at most 0.57 standard errors, which is consistent with Monte Carlo variation around a nearly tight bound. Redrawing the calibration/test cut 25 times per split reduces that variation; the mean is then above the target at 0 levels.

### Experiment 4: covariate shift

Coverage at target 0.90, mean ± standard deviation over 200 trials. The shift is in baseline heart rate. In the overlapping design the target has more high-baseline records; in the disjoint design it has only those, and calibration has none.

| Method | Overlapping cohorts | Disjoint cohorts |
|---|---:|---:|
| Split CP | 0.831 ± 0.034 | 0.591 ± 0.071 |
| Weighted CP, oracle ratio | 0.897 ± 0.030 | undefined |
| Weighted CP, estimated ratio | 0.906 ± 0.029 | 0.996 ± 0.006 |
| Weighted CP, estimated ratio, capped at 10 | 0.907 ± 0.029 | 0.995 ± 0.008 |
| Oracle, effective share of sample | 0.457 | undefined |
| Oracle, share of infinite thresholds | 0.000 | undefined |

### Experiment 5: escalation policy

Auto = share of all cases handled without a physician; miss rate = share of high-acuity patients who are auto-handled; mean ± standard deviation over 200 splits. UCB = one-sided 95% Clopper-Pearson bound per test split, averaged.

| Policy | Auto | Miss rate | Miss UCB |
|---|---:|---:|---:|
| Softmax threshold, tuned on calibration data, level = 0.02 | 0.737 ± 0.079 | 0.030 ± 0.036 | 0.129 |
| Softmax threshold, tuned on calibration data, level = 0.05 | 0.805 ± 0.060 | 0.052 ± 0.045 | 0.160 |
| Softmax threshold, tuned on calibration data, level = 0.10 | 0.866 ± 0.043 | 0.099 ± 0.063 | 0.221 |
| Softmax Threshold (hindsight oracle, non-deployable), τ = 0.95 | 0.700 ± 0.050 | 0.017 ± 0.024 | 0.111 |
| Softmax Threshold (hindsight oracle, non-deployable), τ = 0.80 | 0.837 ± 0.020 | 0.071 ± 0.051 | 0.186 |
| Marginal APS, α = 0.02 | 0.654 ± 0.042 | 0.012 ± 0.020 | 0.103 |
| Marginal APS, α = 0.05 | 0.742 ± 0.029 | 0.035 ± 0.032 | 0.136 |
| Marginal APS, α = 0.10 | 0.771 ± 0.023 | 0.070 ± 0.048 | 0.184 |
| Mondrian APS, α = 0.02 | 0.419 ± 0.153 | 0.006 ± 0.014 | 0.093 |
| Mondrian APS, α = 0.05 | 0.634 ± 0.068 | 0.025 ± 0.029 | 0.122 |
| Mondrian APS, α = 0.10 | 0.715 ± 0.036 | 0.052 ± 0.042 | 0.161 |
| Conformal risk control, α = 0.02 | 0.842 ± 0.030 | 0.079 ± 0.050 | 0.197 |
| Conformal risk control, α = 0.05 | 0.895 ± 0.021 | 0.134 ± 0.073 | 0.264 |
| Conformal risk control, α = 0.10 | 0.804 ± 0.026 | 0.049 ± 0.042 | 0.156 |

**Two softmax baselines.** The primary one picks the smallest threshold whose miss rate on the calibration split is at most the stated level and is then evaluated once on the test split, so it uses the same labels as the conformal methods and never sees the test split. Its Clopper-Pearson bound is valid because the threshold is fixed before testing. The rule itself carries no finite-sample guarantee: it equates the empirical and the true miss rate and omits the +1 correction. Its test miss rate at level 0.02 is 0.030 ± 0.003 (standard error). The hindsight curve sweeps fixed thresholds on the test split. Choosing a point on it uses the test labels, so neither the point nor a bound computed there is valid for new patients; it is shown for reference only.

**Conformal routing does not give a better frontier on CTG.** At a miss rate of 0.052 the tuned softmax threshold automates 80.5% of cases; Mondrian APS automates 71.5% at 0.052. What Mondrian calibration adds is a bound on the miss rate that holds in finite samples.

<!-- fetal:end -->

## Results on simulated data

Simulated patients are used for one purpose: checking the theorems where the truth is known. The exact label probabilities and the exact density ratio are available, which no real dataset offers. These numbers say nothing about real patients.

<!-- simulated:begin -->

### Experiment 1: coverage law

Realized coverage over 1,000 calibration sets per size at α = 0.10, tested against Beta(k, n + 1 − k) with a Kolmogorov-Smirnov (KS) test. The last two columns repeat the whole test on independent streams: the number of p-values below 0.05, and a KS test of the repeated p-values against Uniform(0, 1), their distribution when the Beta law holds.

| n | Law | Mean, theory / observed | S.d., theory / observed | KS D | KS p | Repeats with p < 0.05 | Uniformity p |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | Beta(91, 10) | 0.9010 / 0.9012 | 0.0296 / 0.0288 | 0.017 | 0.917 | 1 of 100 | 0.006 |
| 300 | Beta(271, 30) | 0.9003 / 0.9015 | 0.0172 / 0.0169 | 0.045 | 0.033 | 9 of 100 | 0.857 |
| 1,000 | Beta(901, 100) | 0.9001 / 0.9000 | 0.0095 / 0.0091 | 0.025 | 0.561 | 6 of 100 | 0.426 |

The headline p-value at n = 300 is 0.033: below 0.05, above the Bonferroni level 0.017 for three tests. The seed was not changed. Over all 300 repeats, 16 p-values (5.3%) are below 0.05; under the law the count lies between 8 and 23 with probability 95%. At n = 100 the 100 repeated p-values look non-uniform (p = 0.006). A follow-up of 1,000 repeats at n = 100 on new streams gives 6.1% below 0.05 and a uniformity p-value of 0.613, which is consistent with Uniform(0, 1).

### Experiment 2: class-conditional coverage

Mean ± standard deviation over 200 independent splits at α = 0.10. The clinical variant uses levels 0.02 / 0.02 / 0.05 / 0.10 / 0.10.

| Method | Overall coverage | Resuscitation (3.0%) | Emergent (6.7%) | Set size | Empty rate | SSCV |
|---|---:|---:|---:|---:|---:|---:|
| Softmax argmax | 0.718 ± 0.006 | 0.447 ± 0.073 | 0.298 ± 0.055 | 1.00 ± 0.00 | 0.000 ± 0.000 | 0.18 ± 0.01 |
| Marginal LAC | 0.900 ± 0.008 | 0.700 ± 0.050 | 0.717 ± 0.037 | 1.55 ± 0.03 | 0.000 ± 0.000 | 0.08 ± 0.02 |
| Marginal APS | 0.900 ± 0.007 | 0.757 ± 0.045 | 0.835 ± 0.028 | 1.72 ± 0.03 | 0.008 ± 0.002 | 0.90 ± 0.06 |
| Marginal RAPS | 0.901 ± 0.007 | 0.697 ± 0.055 | 0.825 ± 0.029 | 1.69 ± 0.03 | 0.002 ± 0.003 | 0.35 ± 0.38 |
| Mondrian LAC | 0.901 ± 0.007 | 0.907 ± 0.045 | 0.902 ± 0.027 | 1.61 ± 0.04 | 0.000 ± 0.000 | 0.07 ± 0.01 |
| Mondrian LAC, clinical levels | 0.922 ± 0.007 | 0.986 ± 0.015 | 0.983 ± 0.011 | 2.10 ± 0.17 | 0.000 ± 0.000 | 0.08 ± 0.02 |

### Experiment 3: conformal risk control

Test under-triage risk, mean ± standard error over 200 splits, at three of the 15 target levels.

| Method | Risk at 0.02 | Risk at 0.05 | Risk at 0.10 | Set size at 0.05 |
|---|---:|---:|---:|---:|
| Conformal risk control | 0.0198 ± 0.0002 | 0.0497 ± 0.0003 | 0.0995 ± 0.0005 | 1.50 |
| Conformal risk control, 25 redraws | 0.01972 ± 0.00004 | 0.04970 ± 0.00006 | 0.09971 ± 0.00008 |  |
| Split CP (LAC) | 0.0078 ± 0.0001 | 0.0217 ± 0.0002 | 0.0449 ± 0.0003 | 1.89 |
| Naive cumulative softmax | 0.0037 ± 0.0001 | 0.0076 ± 0.0001 | 0.0134 ± 0.0001 | 2.37 |

After the redraws the mean is above the target at 0 levels.

**Risk control bounds a population average, not the risk of a subgroup.** At target 0.10 it meets the target and still auto-handles 43.4% of high-acuity patients (experiment 5), because they are few and barely move the average. Mondrian APS at the same nominal level auto-handles 2.7%. Protecting a rare class needs class-conditional calibration, or a loss whose severity weights grow with inverse class prevalence.

### Experiment 4: covariate shift

Coverage at target 0.90, mean ± standard deviation over 200 trials. The columns are shift magnitudes ‖β‖.

| Method | 0 | 0.6 | 1.2 | 2.4 |
|---|---:|---:|---:|---:|
| Split CP | 0.900 ± 0.012 | 0.857 ± 0.015 | 0.817 ± 0.018 | 0.791 ± 0.020 |
| Weighted CP, oracle ratio | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.899 ± 0.026 | 0.928 ± 0.060 |
| Weighted CP, estimated ratio | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.899 ± 0.026 | 0.929 ± 0.054 |
| Weighted CP, estimated ratio, capped at 10 | 0.900 ± 0.012 | 0.900 ± 0.016 | 0.893 ± 0.021 | 0.882 ± 0.033 |
| Oracle, effective share of sample | 1.000 | 0.613 | 0.170 | 0.017 |
| Oracle, share of infinite thresholds | 0.000 | 0.000 | 0.004 | 0.413 |

![Covariate shift](figures/fig4_covariate_shift_recovery.png)

*(a) Coverage under exponential tilting. (b) Effective sample size of the calibration weights against its large-sample limit; at strong shift a sample of 1,000 rarely contains the points that dominate the limit, so the empirical value is optimistic. (c) Shift between baseline-heart-rate cohorts of CTG.*

At ‖β‖ = 2.4, 41.3% of the oracle thresholds are infinite. This is the finite-sample abstention rule of weighted conformal prediction at work: when the new patient's own share of the total weight exceeds α, no finite threshold is valid, so the method returns every label and leaves the decision to a physician. It becomes frequent as the effective share of the calibration sample (Kish n_eff / n) falls to 0.017. Capping estimated weights at 10 removes the abstentions and lets coverage drop to 0.882.

### Experiment 5: escalation policy

| Policy | Auto | Miss rate | Miss UCB |
|---|---:|---:|---:|
| Softmax threshold, tuned on calibration data, level = 0.02 | 0.314 ± 0.063 | 0.021 ± 0.011 | 0.034 |
| Softmax threshold, tuned on calibration data, level = 0.05 | 0.406 ± 0.053 | 0.050 ± 0.017 | 0.069 |
| Softmax threshold, tuned on calibration data, level = 0.10 | 0.499 ± 0.039 | 0.101 ± 0.024 | 0.126 |
| Softmax Threshold (hindsight oracle, non-deployable), τ = 0.95 | 0.070 ± 0.010 | 0.000 ± 0.000 | 0.006 |
| Softmax Threshold (hindsight oracle, non-deployable), τ = 0.80 | 0.213 ± 0.043 | 0.007 ± 0.009 | 0.017 |
| Marginal APS, α = 0.02 | 0.072 ± 0.010 | 0.000 ± 0.000 | 0.006 |
| Marginal APS, α = 0.05 | 0.147 ± 0.014 | 0.003 ± 0.003 | 0.010 |
| Marginal APS, α = 0.10 | 0.295 ± 0.024 | 0.028 ± 0.012 | 0.044 |
| Mondrian APS, α = 0.02 | 0.093 ± 0.014 | 0.000 ± 0.001 | 0.007 |
| Mondrian APS, α = 0.05 | 0.171 ± 0.015 | 0.005 ± 0.004 | 0.013 |
| Mondrian APS, α = 0.10 | 0.321 ± 0.024 | 0.027 ± 0.009 | 0.042 |
| Conformal risk control, α = 0.02 | 0.158 ± 0.031 | 0.007 ± 0.007 | 0.016 |
| Conformal risk control, α = 0.05 | 0.494 ± 0.036 | 0.178 ± 0.031 | 0.209 |
| Conformal risk control, α = 0.10 | 0.808 ± 0.025 | 0.434 ± 0.036 | 0.472 |

Mondrian APS is ahead of the tuned softmax threshold at higher automation: 59.1% at 0.113 against 56.6% at 0.150.

<!-- simulated:end -->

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
| Weighted Mondrian CP | the same for every class separately | as above | `WeightedMondrianConformalPredictor` |
| Clopper-Pearson bound | P(true rate ≤ bound) ≥ 1 − δ | i.i.d. test cases | `clopper_pearson_upper` |

No conformal prediction library is used. scikit-learn supplies only the base classifiers and the OpenML download.

## Reproduction

```bash
pip install -e .
pytest
python experiments/run_all.py
```

The full run takes about seven minutes on four cores. The emergency records are stored in `datasets/ktas/`; CTG is downloaded from OpenML on first use. The run writes `results/*.json` and `figures/`, and regenerates the tables above, `SUMMARY.md` and `report/results.tex`. All randomness derives from master seed 42 through `numpy.random.SeedSequence` spawn keys, so results do not depend on the number of workers. `make report` compiles the PDF with `pdflatex`.

`python experiments/audit.py` checks that every number in this file, in `SUMMARY.md` and in the report comes from `results/`; with `--rerun` it also repeats all experiments and requires byte-identical output.

## Datasets

- **Emergency patients (KTAS).** Moon, Shim, Park and Park (2019), PLOS ONE 14(9): e0216972, CC BY 4.0. The original files, their hashes and their differences from the codebook are in [datasets/ktas/SOURCE.md](datasets/ktas/SOURCE.md). `load_ktas` reads the published XLSX. Columns recorded after triage, the nurse's rating, the hospital and oxygen saturation (missing for one whole hospital) are never inputs. No patient is added, resampled or filled in; a missing number is replaced by the training median and marked as missing.
- **UCI Cardiotocography (CTG).** 2,126 exams, 21 features, three fetal states: pathologic (0), suspect (1), normal (2). OpenML has two versions: `data_id=1466` carries only the 10-class morphology target, so the 3-class version `data_id=1560` is used. Ten further columns encode the experts' morphology class, which nearly determines the fetal state; they are dropped to avoid label leakage. The OpenML file omits recording names, so the number of recordings is taken from the original UCI file and stored with its source.
- **Simulated data.** Five-level acuity (3 / 7 / 25 / 40 / 25%) from a heteroscedastic ordered probit on physiological covariates (`ClinicalShiftDGP`). Exponential tilting has a closed form, so shifted samples and the density ratio are exact. The noise grows with age by design; without such a dependence a covariate shift need not hurt coverage.

An older option, `load_ktas_csv`, adds a five-level version without text to experiments 2, 3 and 5 when a file `data/ktas.csv` exists. No reported number uses it.

`adapters/healstation_adapter.py` applies Mondrian sets, Clopper-Pearson bounds and the escalation policy to any CSV or JSON export of `(case_id, true_acuity, prob_0, ..., subgroup)`. It is an optional interface; the repository contains no HealStation data or results.

## Layout

```text
src/conformal_triage/   scores, quantiles, predictors, bounds, escalation, models, data
experiments/            exp1 to exp5, ktas_internal.py, ktas_transfer.py, run_all.py, audit.py
                        common.py (plumbing), render.py and render_patients.py (tables)
datasets/ktas/          the published emergency records and their source
tests/                  theorem checks, edge cases, leakage checks, reported numbers
adapters/               optional command-line interface for exported probabilities
results/, figures/      generated output
```

## Limitations

- **Not validated for clinical use.** Nothing here should inform the care of a patient.
- **Not a new idea.** Conformal prediction has been applied to triage before. This is a careful application and test of known methods.

<!-- limitations:begin -->

- **One small retrospective study.** 1,267 patients from two hospitals in one country. Repeated splits do not make it larger.
- **Labels are opinions, not outcomes.** The expert panel judged urgency from the nurse's records. Whether a patient got worse is not known.
- **The nurse is better than the model:** accuracy 0.887 against 0.684, and 13.4% against 46.1% of high-acuity patients missed.
- **Simpler methods match conformal prediction in places.** Sorting by predicted risk is as good as the conformal second reader. A tuned softmax threshold handles more emergency cases automatically at level 0.10 (32.2% against 21.1%), at a higher miss rate, and it gives a better trade-off on the fetal records.
- **Not a blind study.** An exploratory run came before [PROTOCOL.md](PROTOCOL.md), which says so.
- **Row-level exchangeability fails on CTG.** The 2,126 rows come from 352 recordings on 48 dates. Holding out whole dates lowers accuracy from 0.933 to 0.873 and gives Mondrian pathologic coverage 0.888 ± 0.121. Guarantees from row splits concern another segment, not a new patient.
- **Small strata.** Mondrian CP at α = 0.02 needs 49 calibration cases in the class. CTG supplies 61.1 pathologic cases on average (minimum 49, maximum 72 over 200 splits), so that threshold is close to the maximum score and unstable.

<!-- limitations:end -->

- The guarantees are averages over calibration draws and over patients in the stated group. They say nothing about an individual or about subgroups that were not calibrated.
- Weighted CP corrects a change in patient mix. It does not correct a change in P(Y | X), and it is undefined when the target contains patients of a kind the source never saw.
- The logistic domain classifier is correctly specified for exponential tilting, so the simulated experiment is favourable to the estimated density ratio.

## References

```bibtex
@article{moon2019triage, title={Triage accuracy and causes of mistriage using the {Korean Triage and Acuity Scale}},
  author={Moon, S.-H. and Shim, J. L. and Park, K.-S. and Park, C.-S.}, journal={PLOS ONE}, volume={14}, number={9}, pages={e0216972}, year={2019}}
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
