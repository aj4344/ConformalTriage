# Theory

This page explains why each method in this repository works. Every section has the same layout: the question, the short answer, a small example, and then the proof. Proofs are folded; click one to open it.

## 0. The idea in one minute

A classifier gives each patient a probability for every acuity level. A single "best guess" can be wrong without warning. Conformal prediction returns a **set** of levels instead, such as {Emergency, Urgent}, built so that the true level is in the set at least as often as you asked for.

It takes three steps:

1. **Score.** For a patient and a label, compute a number that is large when the label fits badly.
2. **Calibrate.** On patients the model has never seen, compute the score of each true label. Pick a threshold that most of these scores stay under.
3. **Predict.** For a new patient, keep every label whose score is at or under the threshold.

### Symbols

| Symbol | Meaning |
|---|---|
| K | number of acuity levels, numbered 0 (most urgent) to K − 1 (least urgent) |
| x, y | a patient's measurements, and an acuity label |
| n | number of calibration patients |
| α | error rate you accept; α = 0.10 asks for 90% coverage |
| s(x, y) | score of label y for patient x; larger means a worse fit |
| C(x) | the prediction set for patient x |
| coverage | how often the true label is in the set |

The score is fixed before calibration. The model, the temperature and the RAPS parameters all come from other data splits.

**The one assumption.** Calibration patients and new patients must be *exchangeable*: shuffling their order would not change how likely the data are. Independent patients from the same clinic are exchangeable. Patients from a different clinic may not be.

## 1. Split conformal prediction

### 1.1 How is the threshold chosen?

Sort the n calibration scores from smallest to largest. Take the score at position k:

```math
k = \lceil (1-\alpha)(n+1) \rceil
```

The symbol ⌈ ⌉ means "round up". The set for a new patient is then

```math
\mathcal{C}(x) = \lbrace y : s(x,y) \le S_{(k)} \rbrace
```

where $`S_{(k)}`$ is the k-th smallest calibration score. If k is larger than n, the threshold is infinite and every label is kept.

**Example** with α = 0.10:

| Calibration patients n | Position k | Threshold |
|---:|---:|---|
| 8 | 9 | infinite, because there is no 9th score |
| 9 | 9 | the largest score |
| 19 | 18 | the 18th smallest score |

**Lemma 1.** With exchangeable scores, the true label is covered with probability at least 1 − α. If no two scores are equal, the probability is also at most 1 − α + 1/(n + 1).

**Why it is true.** A new patient's score is equally likely to fall in any position among the n + 1 scores. So the chance that it lands in one of the first k positions is k/(n + 1), and k was chosen to make this at least 1 − α.

<details>
<summary>Full proof</summary>

If k > n, the threshold is infinite, so coverage is certain. This can only happen with k = n + 1, so the probability 1 = k/(n + 1) also meets the upper bound.

Now let k ≤ n. Let $`S'_{(k)}`$ be the k-th smallest of all n + 1 scores, including the new one, $`S_{n+1}`$.

The two events "new score ≤ $`S_{(k)}`$" and "new score ≤ $`S'_{(k)}`$" are the same. Adding the new score to the sample changes the k-th smallest value only when the new score is below $`S_{(k)}`$, and then both events occur.

By exchangeability every one of the n + 1 scores is equally likely to be the new one, so

```text
P( new score ≤ S'(k) )
    =  (expected number of scores ≤ S'(k))  /  (n+1)
    ≥  k / (n+1)
    ≥  1 − α
```

Without ties the first inequality is an equality, and k/(n + 1) < 1 − α + 1/(n + 1). ∎

</details>

**When is the threshold finite?** Exactly when $`n \ge \lceil 1/\alpha \rceil - 1`$. The code computes k with exact fractions, because a rounding error in floating-point arithmetic can shift k by one.

### 1.2 How much can coverage vary between calibration sets?

Lemma 1 is an average over all possible calibration sets. A hospital has only one. Its actual coverage is a random number, and its distribution is known exactly.

**Proposition 1** (Vovk, 2012). If the scores are independent, identically distributed and continuous, and k ≤ n, then the coverage for one calibration set follows a Beta distribution:

```math
\text{coverage} \sim \mathrm{Beta}(k,\; n+1-k)
```

Its mean is k/(n + 1). Its variance is

```math
\frac{k\,(n+1-k)}{(n+1)^2\,(n+2)} \approx \frac{\alpha(1-\alpha)}{n}
```

**Example.** With n = 300 and α = 0.10, coverage follows Beta(271, 30). The standard deviation is about 0.017. About one calibration set in four ends up at 88% or below, or at 92% or above, instead of 90%.

<details>
<summary>Full proof</summary>

Let F be the distribution function of one score. The coverage for a given calibration set is $`F(S_{(k)})`$.

The values $`U_i = F(S_i)`$ are independent and uniform on [0, 1]. Because F never decreases, $`F(S_{(k)})`$ equals $`U_{(k)}`$, the k-th smallest of these values.

The event "$`U_{(k)} \le u`$" means that at least k of the n uniform values are below u. Differentiating this binomial probability gives the density

```text
density(u)  =  n! / ( (k−1)! (n−k)! )  ×  u^(k−1)  ×  (1−u)^(n−k)
```

which is the Beta(k, n + 1 − k) density. ∎

</details>

**A trap when testing this.** With m test patients, the *measured* coverage adds counting noise on top of the true coverage. Its distribution is Beta-Binomial, which is wider than Beta. Experiment 1 therefore measures coverage on two million points for the Beta test, and checks the wider distribution separately at m = 500.

## 2. Scores

All three scores start from the model's probabilities.

| Score | In words | Formula |
|---|---|---|
| LAC | one minus the probability of the label | $`1-\hat p_y(x)`$ |
| APS | total probability of all labels ranked above y, plus a random share of y's own | $`\sum_{j \lt r} \hat p_{(j)} + U\,\hat p_y`$ |
| RAPS | APS plus a penalty for low-ranked labels | APS score $`+\ \lambda \max(r - k_{reg},\, 0)`$ |

Here r is the rank of label y (1 for the most probable label), $`\hat p_{(j)}`$ is the j-th largest probability, and U is a random number between 0 and 1.

**Example.** The model says Urgent 0.6, Emergency 0.3, Routine 0.1. Take U = 0.5, λ = 0.1 and $`k_{reg}`$ = 1.

| Label | Rank | LAC | APS | RAPS |
|---|---:|---:|---:|---:|
| Urgent | 1 | 0.40 | 0.30 | 0.30 |
| Emergency | 2 | 0.70 | 0.75 | 0.85 |
| Routine | 3 | 0.90 | 0.95 | 1.15 |

With a threshold of 0.80, LAC and APS keep {Urgent, Emergency}. RAPS keeps only {Urgent}.

Three details matter:

- **One random U per patient.** All labels of a patient share the same U. This keeps the sets in order of probability: a more probable label is always added first. With a separate U per label this order would break.
- **Why randomize.** If the model's probabilities were exactly right, the randomized APS score would give the requested coverage for every single patient x, not only on average. Without randomization (U = 1) this property is lost.
- **Sets can be empty.** This happens when even the best label is above the threshold. Empty sets are reported, and the escalation policy sends them to a physician. They also drive the large size-stratified violation (SSCV) of some methods, because a set of size zero never contains the true label.

<details>
<summary>Why one U keeps the order, and why randomizing is exact</summary>

**Order.** For neighbouring ranks r and r + 1,

```math
s_{r+1} - s_r = (1-U)\,\hat p_{(r)} + U\,\hat p_{(r+1)} \ge 0 .
```

**Exactness.** Suppose the probabilities are the true ones. For a fixed patient x and true label y, the score is uniform on an interval whose length is the probability of y. These intervals fit end to end and fill [0, 1]. Averaging over y therefore gives a uniform score on [0, 1] for every x, so the threshold tends to 1 − α.

</details>

## 3. Class-conditional (Mondrian) prediction

**The problem.** 90% coverage overall says nothing about any one class.

**Example.** Out of 100 patients, 92 are routine and 8 are emergencies. A method can cover 90 routine patients and none of the emergencies, and still report 90% coverage. In the CTG data, pathologic cases are 8.3%, which is less than α = 0.10.

**The fix.** Compute a separate threshold for each class, using only the calibration patients of that class. Each class can have its own error rate $`\alpha_y`$, for example a stricter one for emergencies.

**Proposition 2.** With exchangeable data, every class y gets its own guarantee:

```math
P\big( Y \in \mathcal{C}(X) \mid Y = y \big) \ge 1 - \alpha_y
```

**Why it is true.** Patients of the same class are exchangeable among themselves, so Lemma 1 applies inside each class.

<details>
<summary>Full proof</summary>

Let $`I_y`$ be the set of calibration patients with label y, and $`n_y`$ their number. Take a new patient whose true label is y. Shuffling the $`n_y + 1`$ patients of this class does not change the event we condition on, so their scores are exchangeable. The new patient is covered exactly when their score is at most the class threshold $`\hat q_y`$. Lemma 1 with $`n_y`$ in place of n gives the bound. Averaging over which calibration patients fall in class y finishes the proof. ∎

</details>

**The cost: each class needs enough patients.** The threshold of class y is finite only if

```math
n_y \ge \lceil 1/\alpha_y \rceil - 1
```

| Error rate for the class | Calibration patients needed |
|---:|---:|
| 0.10 | 9 |
| 0.05 | 19 |
| 0.02 | 49 |

With fewer patients the guarantee still holds, but only because that label is added to every set.

## 4. Conformal risk control for under-triage

**The question.** Not all errors are equal. Can we limit the *cost* of errors instead of counting them?

**The loss.** Each class y has a severity weight w(y); more urgent classes weigh more, and the most urgent weighs 1. A set can fall in one of three states:

| State of the set | Meaning | Loss |
|---|---|---:|
| Under-triage | every label in the set is less urgent than the truth, or the set is empty | w(y) |
| Over-triage miss | the truth is not in the set, but the set has a label at least as urgent | η (small) |
| Covered | the truth is in the set | 0 |

As one formula, where $`\mathbb{1}[\cdot]`$ is 1 if the statement is true and 0 if not:

```math
L(\mathcal{C}, y) = w(y)\, \mathbb{1}\big[\min \mathcal{C} > y\big] + \eta\, \mathbb{1}\big[y \notin \mathcal{C} \text{ and } \min \mathcal{C} \le y\big]
```

An empty set has loss w(y).

**Example** with three levels, weights 1, 2/3, 1/3 and η = 0.1. The true level is Urgent (y = 1):

| Prediction set | Loss |
|---|---:|
| {Routine} | 0.67 |
| {Emergency} | 0.10 |
| {Urgent} | 0.00 |

### 4.1 A bigger set must never cost more

Risk control only works if adding labels to a set cannot increase the loss.

**Proposition 3.** This holds for every set and label exactly when η is no larger than the smallest weight, w(K − 1).

**Example of what goes wrong.** Take weights 1, 0.5, 0.1 and η = 0.2, with the truth at level 2. The empty set costs 0.1. Adding the Emergency label costs 0.2. The loss went up. So a limit such as "η at most 0.25" is not enough. `UnderTriageLoss` rejects such settings. The experiments use w(y) = (K − y)/K and η = 0.1.

<details>
<summary>Full proof</summary>

Count an empty set as under-triage. Adding labels cannot raise the most urgent level in the set, and cannot remove the true label. So a set can only move from under-triage to over-triage, from under-triage to covered, from over-triage to covered, or stay. Every move lowers the loss except possibly under-triage to over-triage, which changes it from w(y) to η.

That move exists only when some label is more urgent than y, that is when y ≥ 1. So η ≤ w(y) for all y ≥ 1 is enough. It is also needed: going from the empty set to {0} makes exactly this move. ∎

</details>

### 4.2 Choosing the threshold

Sets grow as a threshold τ grows: $`\mathcal{C}_\tau(x) = \lbrace y : s(x,y) \le \tau \rbrace`$. Let $`\hat R_n(\tau)`$ be the average loss on the n calibration patients, and B the largest possible loss (here 1). Choose the smallest threshold that satisfies

```math
\frac{n}{n+1}\, \hat R_n(\tau) + \frac{B}{n+1} \le \alpha_{risk}
```

The second term treats the unseen patient as if they had the worst possible loss. If no threshold works, it is infinite.

**Theorem 1** (Angelopoulos et al., 2024). With exchangeable patients and a loss that never increases as τ grows, the expected loss on a new patient is at most $`\alpha_{risk}`$.

**Example.** With n = 99 and a target of 0.05, the average calibration loss must be at most about 0.0404.

<details>
<summary>Proof sketch</summary>

The theorem also needs the loss to be continuous from the right in τ, and at most the target for large τ.

Imagine we could also see the new patient. Let $`\hat R_{n+1}`$ be the average loss over all n + 1 patients, and $`\tau^*`$ the smallest threshold with $`\hat R_{n+1} \le \alpha_{risk}`$.

1. The new patient's loss is at most B, so $`\hat R_{n+1}(\tau) \le \frac{n}{n+1}\hat R_n(\tau) + \frac{B}{n+1}`$.
2. Therefore $`\tau^* \le \hat\tau`$: our threshold is at least as large as the ideal one.
3. A larger threshold never costs more, so the new patient's loss at $`\hat\tau`$ is at most their loss at $`\tau^*`$.
4. $`\tau^*`$ treats all n + 1 patients alike. By exchangeability the new patient's expected loss at $`\tau^*`$ equals the expected average, which is at most $`\alpha_{risk}`$. ∎

</details>

**Where the code searches.** The average loss changes whenever *any* label of a calibration patient enters their set, not only the true label: when a more urgent label enters, an under-triage error ends. So the code searches the scores of all labels of all patients (nK values). Searching only the true-label scores is still valid but can give a larger threshold.

**Compared with ordinary split conformal prediction.** The loss is never larger than 1 and is zero when the truth is covered. So split conformal prediction with the same α also keeps this risk under control, but with more room to spare. Risk control uses the budget more fully, so for the same score its sets are never larger.

**What it does not promise.** The limit is an average over all patients. If emergencies are 3% of patients and have weight 1, missing *every one of them* adds only 0.03 to the average, which fits inside a budget of 0.05. In general, a class with share $`\pi_y`$ of patients can be under-triaged as often as $`\alpha_{risk} / (w(y)\,\pi_y)`$.

## 5. Covariate shift

**The problem.** The calibration patients come from one clinic, the new patients from another with a different mix, for example more elderly people. Exchangeability fails.

**The key condition.** The mix of patients may change, but the meaning of their measurements may not: for the same measurements x, the chance of each label stays the same.

**The fix** (Tibshirani et al., 2019). Count calibration patients who are common in the new clinic more, and those who are rare there less. The weight w(x) says how much more common patient x is now.

**Example.** Elderly patients were 20% of calibration and are 40% now. Each elderly calibration patient gets weight 2, and each other patient gets weight 0.75.

**Lemma 2.** Give each of the n calibration patients, and the new patient, a share of the total weight:

```math
p_i = \frac{w(X_i)}{\sum_{j \le n} w(X_j) + w(X_{n+1})}
```

Put each calibration share on that patient's score, and the new patient's share on +∞. The threshold is the smallest score at which the running total reaches 1 − α. If w is the true weight and the key condition holds, the resulting sets cover the true label with probability at least 1 − α in the new clinic.

Only ratios of weights matter, so w is needed only up to a constant factor.

<details>
<summary>Proof sketch</summary>

The chance of seeing these n + 1 patients, with the last one from the new clinic, is the new patient's weight times a product that does not depend on the order. So, knowing which n + 1 patients appeared but not which one is new, patient i is the new one with probability $`p_i`$. The new patient's score is then a draw from the weighted scores, and lies at or below their (1 − α) point with probability at least 1 − α. As in Lemma 1, moving the new patient's share to +∞ does not change whether their score is at or below that point. ∎

</details>

### How much data is left after weighting?

Unequal weights waste data. The **Kish effective sample size** says how many equally weighted patients the weighted sample is worth:

```math
n_{eff} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2}
```

**Example.** Four patients with equal weights are worth 4. With weights 5, 1, 1, 1 they are worth about 2.3.

A smaller effective sample means coverage varies more between calibration sets. This is a guide, not an exact law: the Beta distribution of Section 1.2 no longer applies.

<details>
<summary>Where the formula comes from</summary>

The weighted share of scores below a value t is an estimate of the new clinic's true share F(t). A first-order (delta method) calculation gives its variance:

```math
\mathrm{Var} \approx \frac{E\big[w^2 (\mathbb{1}[S \le t] - F(t))^2\big]}{n\, E[w]^2} \approx \frac{F(t)\,(1-F(t))}{n_{eff}}
```

The second step assumes that the squared weight is unrelated to the squared error.

</details>

### When the method gives up

The threshold is finite only if

```math
w(x) \le \frac{\alpha}{1-\alpha} \sum_{i \le n} w(X_i)
```

In words: if the new patient's own share of the weight is larger than α, no finite threshold is valid. The method then returns **every label**. This is deliberate. It keeps coverage by giving no information and leaving the case to a clinician. It happens often when the shift is strong.

### Weights inside each class

Section 3 gave every class its own threshold. The same can be done with weights: use only the calibration patients of one class, weight them by the same w(x), and repeat for each class.

**Proposition 4.** If the key condition holds, this covers each class y with probability at least 1 − α in the new clinic.

<details>
<summary>Full proof</summary>

Write p for densities at the old clinic and q for the new one. By Bayes' rule and the key condition q(y | x) = p(y | x):

```math
q(x \mid y) = \frac{q(x)\, p(y \mid x)}{q(y)} = w(x)\, \frac{p(x)\, p(y \mid x)}{q(y)} = \frac{p(y)}{q(y)}\, w(x)\, p(x \mid y)
```

So inside class y the right weight is w(x) times a number that does not depend on x. Only ratios of weights matter, so w(x) itself can be used, and Lemma 2 applies within the class. ∎

</details>

### What weighting can fix, and what it cannot

Take only the high-acuity patients, with α = 0.10. Suppose there are two kinds:

- **Typical** patients, whom the model recognises. Their score is 0.2.
- **Hidden** patients, whom the model rates as harmless. Their score is 0.9.

At the old hospital 95% are typical and 5% are hidden. A threshold of 0.2 covers 95% of them, which is enough.

| At the new hospital | What is different | Without weights | With the right weights |
|---|---|---|---|
| **The patient mix changes:** 60% typical, 40% hidden | how often each kind of patient comes | threshold 0.2, coverage 60% | hidden patients get weight 8 (0.40 / 0.05) and typical ones 0.63, so the threshold rises to 0.9, coverage 100% |
| **The meaning of symptoms changes:** the same measurements now lead to a different urgency level | which label belongs to the same x | coverage can take any value | nothing changes: the measurements look the same, so every weight is 1 |

Weights are computed from the measurements x alone, never from labels. In the first row the measurements show the change, and weighting corrects for it. In the second row they show nothing. New staff rules, another way of writing down symptoms, or stricter experts are changes of this second kind. No method that sees only unlabelled patients can detect or repair them.

Labelled patients from the new hospital can. Recomputing the thresholds on them makes calibration and new patients exchangeable again, so Section 3 applies directly, whatever changed. The price is labels: at α = 0.10 at least 9 high-acuity patients are needed, which means far more patients in total when high acuity is rare.

A move between real hospitals usually changes both things at once. The weights may also be too uneven to use, as the emergency-patient results in the README show.

### The simulated experiment

The generator tilts the patient mix by a factor $`e^{\beta^\top x}`$. For normally distributed measurements with covariance Σ, this only moves the mean from 0 to Σβ. The yes/no subgroup flag stays yes/no, with its odds multiplied by $`e^{\beta_j}`$. So shifted patients can be sampled exactly, and the true weights are known. The experiments do not shift the flag, so the effective share of the sample shrinks as

```math
\frac{n_{eff}}{n} \to e^{-\beta^\top \Sigma \beta}
```

### When the weights are estimated

In practice w is unknown and is estimated with a second model that tells the two clinics apart. The guarantee then holds for the clinic that the *estimated* weights describe. Coverage in the real new clinic can fall short by at most the total variation distance between the two. In the simulated experiment this model has exactly the right form, which favours the estimate. The estimate is also fitted on the same measurements it then weights, so even this statement is approximate.

## 6. Guarantees for the escalation policy

Let the high-acuity classes be $`H = \lbrace 0, \dots, h \rbrace`$. A patient is handled automatically (AUTO) only if the set has exactly one label and that label is not high-acuity. So a high-acuity patient who is handled automatically was always missed by the set.

**Corollary.** Among high-acuity patients, the chance of being handled automatically is limited as follows:

| Method | Limit |
|---|---|
| Mondrian | at most $`\alpha_y`$ for each high-acuity class y |
| Marginal | at most $`\alpha / P(Y \in H)`$ |
| Risk control | at most $`\alpha_{risk} / (w(h)\, P(Y \in H))`$ |

**Example.** If high-acuity patients are 10% of all patients and α = 0.10, the marginal limit is 0.10/0.10 = 1. That is no limit at all.

Only the Mondrian limit is unaffected by how rare the class is. Weights that grow as a class gets rarer would tighten the risk-control limit.

<details>
<summary>Proof</summary>

The Mondrian line is Proposition 2. The marginal line holds because being AUTO and high-acuity implies being missed, which happens with probability at most α. The risk-control line holds because such a case has loss at least w(h), and Theorem 1 limits the average loss. ∎

</details>

### Softmax thresholds

The baseline handles a case automatically when the top label is not high-acuity and its probability is at least a threshold t.

- **Tuning t on calibration data** means picking the smallest t whose miss rate there is at most α. This is not a guarantee. With 25 high-acuity patients and α = 0.10, it allows 2 misses, and the expected miss rate on a new patient can reach 3/26, about 0.115.
- **The valid version** allows m misses only if $`m + 1 \le \alpha\,(n_H + 1)`$, where $`n_H`$ is the number of high-acuity calibration patients. This is risk control applied to misses.
- **Reading t off the test results** gives no guarantee of either kind, and a Clopper-Pearson bound at that point is not valid, because the same labels were used to choose it.

The limits in the table average over calibration sets. The Clopper-Pearson bound on a test split answers a different question: how bad could one deployed threshold be?

## 7. Implementation notes

Three points refine the original specification of this project.

1. **CTG version and label leakage.** OpenML `data_id=1466` has only the 10-class shape pattern as its label. The fetal state used here as acuity is in `data_id=1560`, which has the same rows. Its columns V26 to V35 record the shape pattern chosen by the same experts, and nearly give away the fetal state, so these 10 columns are removed.
2. **The loss.** η must be at most the smallest weight (Section 4). A fixed limit such as 0.25 is not enough.
3. **Risk-control search.** The threshold is searched over the scores of all labels, not only the true ones (Section 4).

## 8. Limitations and failure modes

| Limitation | What it means |
|---|---|
| Concept drift | All results assume the same measurements mean the same thing at calibration and at test time. A new disease or a new triage rule breaks this, and weighting cannot detect or repair it. |
| Few patients | The emergency study has 1,267 patients. Repeated splits reuse them, so the spread over splits says how much the result depends on the split, not how much it would change with new patients. |
| Support mismatch | If the new clinic has kinds of patients that calibration never saw, no valid weight exists. A second model still returns numbers. In the disjoint-cohort test of experiment 4 most thresholds are infinite, so the high coverage there comes from full sets, not from a correction. |
| Small classes | Just above the minimum size, a class threshold is close to its largest score. Sets are large and vary between calibration sets. |
| Dependent rows | The 2,126 CTG rows are overlapping pieces of 352 recordings made on 48 dates. Splitting by row gives guarantees about another piece of a known recording, not about a new patient. Splitting by date lowers accuracy and makes coverage vary more (see the README, "Exchangeability audit"). |
| Averages only | Every guarantee is an average over calibration sets and over a group of patients. None applies to one individual, or to a subgroup that was not calibrated. |

## References

- Angelopoulos, A. N., Bates, S., Malik, J., Jordan, M. I. (2021). Uncertainty sets for image classifiers using conformal prediction. ICLR.
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., Schuster, T. (2024). Conformal risk control. ICLR.
- Romano, Y., Sesia, M., Candès, E. (2020). Classification with valid and adaptive coverage. NeurIPS.
- Sadinle, M., Lei, J., Wasserman, L. (2019). Least ambiguous set-valued classifiers with bounded error levels. JASA 114(525).
- Tibshirani, R. J., Foygel Barber, R., Candès, E., Ramdas, A. (2019). Conformal prediction under covariate shift. NeurIPS.
- Vovk, V., Gammerman, A., Shafer, G. (2005). Algorithmic Learning in a Random World. Springer.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. ACML.
