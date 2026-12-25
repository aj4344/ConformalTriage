# Protocol: conformal triage on real emergency patients

## Status of this document

Committed before any test result of this study was computed. **It is not a blind
pre-registration.** A quick exploratory run on this dataset (three levels, chief complaint
added, hospital transfer) was done before this protocol was written. Those three choices
appear below, so they should not be read as made blind. Code and numbers from that run are
not in this repository and are not used.

While writing this protocol, only counts were looked at: labels (overall and by hospital),
missing values, disagreement between nurse and experts, repeated rows, and chief complaint
texts (how many are distinct and which are most frequent). No model had been fitted.

## 1. Question

When a triage model is trained on a small real dataset, how often does it miss urgent
patients, can conformal prediction control that, and does the control survive a move to a
different hospital?

## 2. Data

Moon et al. (2019), 1,267 visits to two Korean emergency departments, one row per visit
(see `datasets/ktas/SOURCE.md`). Hospital 1 is a local department (688 visits), hospital 2 a
regional one (579).

## 3. Labels

The target is the level set by the expert panel (`KTAS_expert`).

| Analysis | Classes | Patients |
|---|---|---|
| Primary | high (KTAS 1, 2), urgent (3), lower (4, 5) | 246, 487, 534 |
| Secondary | KTAS 1, 2, 3, 4, 5 | 26, 220, 487, 459, 75 |

Three levels are primary because level 1 has only 26 patients, about 9 of whom reach
calibration. A class threshold at error rate 0.10 needs at least 9. The five-level analysis
is run to show this problem.

"High-acuity" means expert level 1 or 2 in both analyses.

Known before modeling: the high-acuity share is 12.5% at hospital 1 and 27.6% at hospital 2.

## 4. Inputs

**Allowed:** age, sex, arrival mode, injury, mental status, pain (yes or no), pain score,
systolic and diastolic blood pressure, heart rate, breathing rate, temperature, chief
complaint text.

**Forbidden,** because they are recorded after triage or give away the answer: `KTAS_RN`,
`Diagnosis in ED`, `Disposition`, `Error_group`, `Length of stay_min`, `KTAS duration_min`,
`mistriage`. `KTAS_RN` is used only as the human comparison.

**Excluded:** `Saturation` (missing for every hospital 1 patient, so it would mostly reveal
the hospital), `Group` (it is the hospital) and `Patients number per hour` (not on the
allowed list).

**Encoding**

- A vital sign that could not be measured gets its own indicator, and so does a missing pain
  score. The missing number is filled with the training-split median.
- Categories are one-hot coded with the codes of the codebook.
- Numeric and indicator columns are standardized with training-split means and deviations.
- Chief complaint: TF-IDF on lowercased word unigrams and bigrams, words of one or more
  characters, kept if they occur in at least 2 training rows. Vocabulary and weights are
  fitted on the training split only.

No row is added, removed, resampled or synthesized.

## 5. Models

Multinomial logistic regression with an L2 penalty, no class weights.

| Model | Inputs |
|---|---|
| Structured | all allowed inputs except the text |
| **Structured + text (primary)** | all allowed inputs |

The penalty `C` is chosen from 0.01, 0.03, 0.1, 0.3, 1, 3, 10 by log loss on the validation
split. Temperature scaling and the RAPS parameters are then fitted on the same validation
split, as in the existing experiments. Calibration and test rows are never used for any of
this.

## 6. Splits

200 random splits: 0.35 train, 0.10 validation, 0.35 calibration, 0.20 test. Training and
validation are stratified by class. Seeds are spawned from the master seed 42, as in the
existing experiments. Expected sizes with three levels: 443, 127, 444 and 253, with about 86
high-acuity patients in calibration (72 to 98) and 49 in test.

**Repeated splits reuse the same 1,267 patients. The spread across splits is not the
uncertainty for new patients.** Every table will say so.

## 7. Experiments

"Set contains high" below means the prediction set includes the high class.
**High-acuity coverage** is the share of high-acuity test patients whose set contains high.

### A. Base model

Both models: accuracy, macro-F1, top-label calibration error (15 bins, after temperature
scaling) and **missed high-acuity share**: the share of high-acuity patients whose most
probable class is not high.

### B. Coverage at error rate 0.10

Argmax, marginal LAC, APS and RAPS, Mondrian LAC, and, as in experiment 2, Mondrian LAC with
class error rates 0.02 (high), 0.05 (urgent), 0.10 (lower). Overall coverage, coverage for
each class, mean set size, and the share of splits with an infinite threshold. Five-level
analysis: the same, with rates 0.02, 0.02, 0.05, 0.10, 0.10.

### C. Risk control and routing

Experiments 3 and 5 with their existing settings: risk targets 0.01 to 0.15, under-triage
weights (K − y)/K with η = 0.1, routing error rates 0.01 to 0.20, softmax threshold tuned on
the calibration split, and the hindsight softmax curve labelled non-deployable.

### D. Moving to another hospital (key experiment)

Both directions: 1 to 2 and 2 to 1. In each of 200 splits the source hospital alone is split
0.35, 0.10, 0.35, 0.20. The model, temperature and thresholds come from the source. They are
tested on

1. the source test part (**same-model home reference**), and
2. every patient of the other hospital (**transfer**).

As context only, a model built and calibrated at the target is tested on the target's own
test part.

Methods at error rate 0.10: argmax, marginal LAC, Mondrian LAC, and weighted marginal LAC
with an estimated density ratio (uncapped, and capped at 10). The ratio comes from the
existing L2 logistic domain classifier on the model's input matrix, fitted on source
calibration inputs and target inputs, without labels. Effective sample size and the share of
infinite thresholds are reported.

**Weighted Mondrian LAC** (added, see section 11) uses the same estimated ratio, uncapped and
capped at 10, but applies the weighted quantile separately to the calibration patients of each
class.

**Recalibration.** The source model is kept. Thresholds are recomputed from 25, 50, 100 or
200 labelled target patients drawn at random, not stratified (each smaller sample is part of
the next larger one), and tested on all other target patients. A sample size **restores**
high-acuity coverage if, over the splits,

- mean high-acuity coverage is at least 0.88, and
- the high class has a finite threshold in at least 95% of splits.

The second condition matters. With too few high-acuity patients the threshold is infinite,
every set contains high, and coverage is 100% while telling us nothing. Mean set size, the
share of all patients whose set contains high, and the share of splits with high-acuity
coverage below 0.80 are reported with it.

### E. Nurse comparison

On the same test patients as the primary model: accuracy, macro-F1 and missed high-acuity
share of the nurse's level.

**Second reader.** Among test patients the nurse rated 3 to 5, flag those whose Mondrian set
contains high (error rate 0.10). Report the share of nurse misses caught and the share of the
other patients flagged. Compare with flagging the same number of patients by highest
predicted probability of high, and at random.

- With the LAC score, "set contains high" is a cut-off on the predicted probability of high.
  The LAC version therefore flags exactly the same patients as the highest-risk rule. What
  conformal calibration adds is the choice of how many to flag. The Mondrian APS version,
  which ranks a little differently, is reported beside it.
- The 0.90 guarantee is for high-acuity patients as a whole. It does not cover the subgroup
  the nurse missed, which may be harder.
- There are 34 nurse misses in total. For each patient, the flag rate is averaged over the
  splits in which the patient is in the test part. 95% intervals come from 10,000 bootstrap
  resamples of patients, and differences between rules are resampled in pairs. No rule is
  called better unless the interval of the difference excludes zero. These intervals do not
  include the uncertainty from training on a different sample of patients.

## 8. Primary comparisons

1. Missed high-acuity share of the primary model (argmax), against high-acuity coverage of
   Mondrian LAC at 0.10.
2. Mondrian LAC high-acuity coverage, home against transfer, in both directions.
3. Number of labelled target patients needed to restore it.
4. Routing: Mondrian APS at 0.10 against the softmax threshold tuned at level 0.10
   (automation rate and missed share). If softmax is better, that is reported as the result.

Everything else is secondary.

## 9. Output

New files `results/ktas_*.json`. Existing CTG and simulation result files are not changed.
Every number in the README, report and summary is read from `results/`.

## 10. Known limits, stated in advance

One small retrospective study at two hospitals. Labels are expert judgements made from the
records, not patient outcomes. A few rows are identical on every allowed input and can fall
on both sides of a split. A change of hospital may change how symptoms relate to urgency, not
only the patient mix, and weighting cannot correct that. Nothing here is validated for
clinical use.

## 11. Changes after the first commit

Listed here with the reason.

**Before any model was fitted to this dataset in this repository**

1. *Weighted Mondrian LAC added to 7D.* Weighted marginal prediction targets overall coverage,
   but the main measure is high-acuity coverage. The class-wise version compares like with
   like.
2. *Patient-level intervals added to 7C, 7D and 7E.* The bootstrap of section 7E is also used
   for primary comparisons 1, 2 and 4 and for nurse against model (accuracy, missed high-acuity
   share). Reason: the spread across splits is not the uncertainty for new patients, so these
   comparisons need an interval that treats patients as the unit. Home and transfer patients
   are different people and are resampled independently; all other differences are paired.
3. *Random flagging is computed exactly.* Its expected flag rate is the number flagged divided
   by the number eligible, so no random draws are needed.
4. *The context model of 7D* (built and tested at the target) is the home reference of the
   opposite direction. It is not fitted twice.
5. *Worked example for the summary.* Fixed rule: in split 0, the high-acuity test patient with
   the lowest row number whose most probable class is not high. The example is shown whether or
   not its prediction set contains high.

**After the results**

6. *Worked example no longer shown in a document.* The one-page summary that contained it was
   merged into the README. The example, chosen by the rule in item 5, stays in
   `results/ktas_example.json`: the prediction set misses the experts' class.
