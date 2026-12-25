# Summary

ConformalTriage asks one question: when a computer model helps to sort emergency patients by urgency, can we control how often it misses the urgent ones?

A normal model gives one answer and no warning when it is wrong. Conformal prediction gives a short list of possible answers instead. The list is built so that it contains the right answer at least as often as you ask, for example 90% of the time, as long as new patients resemble the ones used to set it up.

<!-- summary:begin -->

## The data

- **Emergency patients (main evidence):** 1,267 real visits to two Korean emergency departments. Experts rated how urgent each patient was. Three classes are used: high (246 patients), urgent (487) and lower (534).
- **Fetal monitoring:** 2,126 public heart-rate records, a second real dataset.
- **Simulated data:** used only to check the theorems, because there the truth is known.

## Three main findings

1. **The model alone misses too many urgent patients.** It misses 46.1% of high-acuity patients. The triage nurse misses 13.4%.
2. **Conformal prediction controls this inside the same population.** Calibrated class by class, the set contains "high" for 90.1% of high-acuity patients. The usual version covers only 77.2% of them, although it is right for 90.2% of patients overall. The price is a longer list: 1.86 of 3 classes on average.
3. **The control breaks at a different hospital.** Coverage of high-acuity patients falls from 91.8% to 80.7% in one direction and from 90.2% to 69.2% in the other. Weighting did not fix it. New thresholds from 50 or 200 labelled local patients did, but then 88.3% and 87.9% of all patients are flagged as possibly high.

These are averages over 200 random splits of the same patients. The spread across splits is not the uncertainty for new patients; the [README](README.md) gives intervals.

## What it cannot claim

- It is not a new method. It is a careful application and test of known ones.
- It is not validated for clinical use. The study is small, looks back at old records, and covers two hospitals.
- The labels are expert opinions made from the nurse's records, not what happened to the patients.
- It does not beat the nurse. As a second reader it finds 80.3% of the 34 patients the nurse under-rated, but flags 45.6% of the others, and simply sorting by predicted risk does equally well.
- The 90% promise is an average over a group. It says nothing certain about one patient.

## One worked example

This patient was chosen by a rule fixed before any result was seen: the first high-acuity test patient in the first split whose most probable class is not high.

Chief complaint: "headache". Experts: **high**. Nurse: urgent.

| Class | Model probability | Needed to enter the set | In the set |
|---|---:|---:|---|
| High | 0.014 | 0.057 | no |
| Urgent | 0.954 | 0.204 | yes |
| Lower | 0.032 | 0.272 | no |

The prediction set is {Urgent}. **It misses the experts' class.** The probability of high is below the cut-off, so the set is confident and wrong. This is one of the roughly one in ten high-acuity patients that a 90% target allows to be missed. A larger set would have been a warning; this one gives none.

<!-- summary:end -->

Built with Claude Code. More detail: [README](README.md), [protocol](PROTOCOL.md), [theory](THEORY.md), [report](report/report.pdf).
