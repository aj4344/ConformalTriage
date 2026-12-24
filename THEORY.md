# Theory

Notation. Calibration points $(X_i, Y_i)$, $i = 1, \dots, n$, and a test point $(X_{n+1}, Y_{n+1})$. The score $s(x, y)$ is fixed before calibration (the model, temperature and RAPS parameters come from disjoint splits), and $S_i = s(X_i, Y_i)$. Labels are ordered by acuity, with $0$ the most urgent and $K-1$ the least. $S_{(k)}$ is the $k$-th smallest of $S_1, \dots, S_n$, with $S_{(k)} = +\infty$ for $k > n$.

## 1. Split conformal prediction

### 1.1 Quantile lemma

**Lemma 1.** If $S_1, \dots, S_{n+1}$ are exchangeable and $k = \lceil (1-\alpha)(n+1) \rceil$, then $P(S_{n+1} \le S_{(k)}) \ge 1 - \alpha$. If the scores are almost surely distinct, the probability is also at most $1 - \alpha + \frac{1}{n+1}$.

*Proof.* For $k > n$ the threshold is infinite and the first claim is trivial; moreover $k = n+1$, so the probability $1 = k/(n+1)$ also satisfies the upper bound. For $k \le n$, let $S'_{(k)}$ be the $k$-th smallest of all $n+1$ scores. Then $S_{n+1} \le S_{(k)}$ if and only if $S_{n+1} \le S'_{(k)}$: adding $S_{n+1}$ to the sample changes the $k$-th smallest value only when $S_{n+1} < S_{(k)}$, in which case both inequalities hold. By exchangeability,

$$P(S_{n+1} \le S'_{(k)}) = E\Big[\tfrac{1}{n+1}\#\{i \le n+1 : S_i \le S'_{(k)}\}\Big] \ge \frac{k}{n+1} \ge 1 - \alpha,$$

with equality in the first inequality when there are no ties, and $k/(n+1) < 1 - \alpha + 1/(n+1)$. $\square$

Taking $\mathcal C(x) = \{y : s(x, y) \le S_{(k)}\}$ gives $P(Y_{n+1} \in \mathcal C(X_{n+1})) \ge 1 - \alpha$.

**Saturation.** $k \le n$ holds if and only if $(1-\alpha)(n+1) \le n$, that is $n \ge 1/\alpha - 1$, so a finite threshold needs $n \ge \lceil 1/\alpha \rceil - 1$. The code computes $k$ in rational arithmetic, because a floating-point product that should be an integer can round upwards and shift the rank by one.

### 1.2 Coverage given the calibration set

**Proposition 1** (Vovk, 2012). Let the scores be i.i.d. with continuous distribution function $F$, and $k \le n$. The coverage given the calibration data, $C(\mathcal D_{cal}) = P(S_{n+1} \le S_{(k)} \mid \mathcal D_{cal})$, satisfies

$$C(\mathcal D_{cal}) \sim \mathrm{Beta}(k,\, n+1-k).$$

*Proof.* $C(\mathcal D_{cal}) = F(S_{(k)})$. The variables $U_i = F(S_i)$ are i.i.d. uniform and $F$ is monotone, so $F(S_{(k)}) = U_{(k)}$. The event $U_{(k)} \le u$ means that at least $k$ of $n$ uniforms fall below $u$; differentiating this binomial tail gives the density $\frac{n!}{(k-1)!(n-k)!}u^{k-1}(1-u)^{n-k}$. $\square$

The mean is $k/(n+1)$ and the variance is $\frac{k(n+1-k)}{(n+1)^2(n+2)} \approx \alpha(1-\alpha)/n$.

**Finite test sets.** With $m$ test points, the observed coverage given $C$ is $\mathrm{Binomial}(m, C)/m$. Its marginal law is Beta-Binomial, with variance $\mathrm{Var}(C) + E[C(1-C)]/m$, which exceeds the Beta variance. A goodness-of-fit test against the Beta law therefore needs $m \gg n$ or a closed-form $F$. Experiment 1 uses a pool of two million points for the Beta test and checks the Beta-Binomial variance separately at $m = 500$.

## 2. Scores

The randomized APS score is $s(x, y; U) = \sum_{j < r_x(y)} \hat p_{\pi_x(j)}(x) + U \hat p_y(x)$.

**Nestedness.** One $U$ is drawn per patient and shared by all labels. For consecutive ranks, $s_{r+1} - s_r = (1-U)\hat p_{\pi(r)} + U \hat p_{\pi(r+1)} \ge 0$, so the set always contains labels in order of probability. Independent draws per label would break this order.

**Exactness.** If $\hat p = P_{Y \mid X}$, then given $X = x$ and $Y = y$ the score is uniform on an interval of length $\hat p_y(x)$, and these intervals tile $[0, 1]$. The mixture over $y$ is uniform on $[0,1]$ for every $x$, so the threshold tends to $1 - \alpha$ and coverage holds for each $x$. The deterministic score ($U = 1$) loses this property.

**Empty sets.** Sets are defined by $s(x, y) \le \hat q$ with no exception for the top label, so they can be empty when even the best label exceeds the threshold. Empty sets are reported, and the escalation policy sends them to a physician. They also determine the size-stratified violation (SSCV) of some methods: the stratum of size zero has coverage zero by definition.

## 3. Class-conditional (Mondrian) validity

**Why marginal coverage is not enough.** Let $\pi_y = P(Y = y)$. Marginal coverage is the mixture $\sum_y \pi_y\,\mathrm{Cov}_y$. A class with $\pi_y \le \alpha$ can have coverage zero while the marginal guarantee holds. Pathologic cases are 8.3% of CTG, below $\alpha = 0.10$.

**Proposition 2.** Let $\mathcal I_y = \{i \le n : Y_i = y\}$, $n_y = |\mathcal I_y|$, and let $\hat q_y$ be the conformal quantile of $\{S_i : i \in \mathcal I_y\}$ at level $\alpha_y$. If the data are exchangeable, then for every $y$ with $\pi_y > 0$

$$P(Y_{n+1} \in \mathcal C(X_{n+1}) \mid Y_{n+1} = y) \ge 1 - \alpha_y .$$

*Proof.* Condition on $Y_{n+1} = y$ and on the index set $\mathcal I_y$. Permutations of $\mathcal I_y \cup \{n+1\}$ leave this event unchanged, so the $n_y + 1$ scores with label $y$ are exchangeable. Given $Y_{n+1} = y$, coverage is the event $S_{n+1} \le \hat q_y$, and Lemma 1 applies with $n_y$ in place of $n$. Averaging over $\mathcal I_y$ gives the claim. $\square$

**Minimum stratum size.** By Section 1.1, $\hat q_y$ is finite if and only if $n_y \ge \lceil 1/\alpha_y \rceil - 1$: 9 points at $\alpha_y = 0.10$, 19 at 0.05, 49 at 0.02. Below that size the guarantee still holds, but only because label $y$ enters every set.

## 4. Conformal risk control for under-triage

For severity weights $w(0) > \dots > w(K-1) > 0$ with $B = w(0)$, and $\eta \ge 0$,

$$L(\mathcal C, y) = w(y)\,\mathbb I[\min \mathcal C > y] + \eta\,\mathbb I[y \notin \mathcal C,\ \min \mathcal C \le y], \qquad L(\emptyset, y) = w(y).$$

### 4.1 Monotonicity

**Proposition 3.** $L(\mathcal C', y) \le L(\mathcal C, y)$ for all $\mathcal C \subseteq \mathcal C'$ and all $y$ if and only if $\eta \le w(y)$ for all $y \ge 1$, that is $\eta \le w(K-1)$.

*Proof.* With the convention $\min \emptyset = +\infty$, each set is in one of three states with respect to $y$: *under* ($\min \mathcal C > y$, loss $w(y)$), *over* ($y \notin \mathcal C$, $\min \mathcal C \le y$, loss $\eta$) and *covered* (loss 0). Enlarging a set cannot raise its minimum or remove $y$, so the possible transitions are under to over, under to covered, over to covered, and none. All reduce the loss except possibly under to over, which changes it from $w(y)$ to $\eta$. That transition exists exactly when some label more urgent than $y$ exists, that is for $y \ge 1$. Hence $\eta \le w(y)$ for $y \ge 1$ is sufficient, and the pair $\emptyset \subset \{0\}$ shows it is necessary. $\square$

Restricting $\eta$ to $[0, 0.25]$ is therefore not enough: $w = (1, 0.5, 0.1)$ with $\eta = 0.2$ violates monotonicity at $y = 2$. `UnderTriageLoss` rejects such parameters. The experiments use $w(y) = (K-y)/K$ and $\eta = 0.1$.

### 4.2 Risk bound

**Theorem 1** (Angelopoulos et al., 2024). Let $L_i(\tau) = L(\mathcal C_\tau(X_i), Y_i)$ with $\mathcal C_\tau(x) = \{y : s(x,y) \le \tau\}$ be exchangeable, non-increasing and right-continuous in $\tau$, bounded by $B$, and at most $\alpha_{risk}$ for large $\tau$. For

$$\hat\tau = \inf\Big\{\tau : \tfrac{n}{n+1}\hat R_n(\tau) + \tfrac{B}{n+1} \le \alpha_{risk}\Big\}$$

(with $\hat\tau = +\infty$ if the set is empty), $E[L_{n+1}(\hat\tau)] \le \alpha_{risk}$.

*Proof sketch.* Let $\hat R_{n+1}$ be the mean loss over all $n+1$ points and $\tau^* = \inf\{\tau : \hat R_{n+1}(\tau) \le \alpha_{risk}\}$. Since $L_{n+1} \le B$, we have $\hat R_{n+1}(\tau) \le \frac{n}{n+1}\hat R_n(\tau) + \frac{B}{n+1}$, so $\tau^* \le \hat\tau$ and, by monotonicity, $L_{n+1}(\hat\tau) \le L_{n+1}(\tau^*)$. The threshold $\tau^*$ is a symmetric function of the $n+1$ points, so by exchangeability $E[L_{n+1}(\tau^*)] = E[\hat R_{n+1}(\tau^*)]$, which is at most $\alpha_{risk}$ by right-continuity. $\square$

**Breakpoints.** $\hat R_n$ is a step function. It jumps where *any* label of a calibration point enters its set, not only the true label, because the entry of a more urgent label ends an under-triage error. The infimum is searched over all $nK$ values $s(X_i, c)$. Using only the $n$ true-label scores gives a valid but larger threshold.

**Relation to split CP.** Whenever $L > 0$ the true label is missed, and $w, \eta \le 1$, so $L \le \mathbb I[y \notin \mathcal C]$. Split CP at $\alpha = \alpha_{risk}$ therefore also controls this risk, conservatively. The gain from risk control is smaller sets at the same risk budget.

**What it does not say.** The bound averages over patients. When urgent classes are rare, most of the budget can be spent on them: $E[L] \le \alpha_{risk}$ permits a miss rate of up to $\alpha_{risk} / (w(y)\pi_y)$ within class $y$.

## 5. Covariate shift

Calibration data come from $P_X \times P_{Y|X}$ and the test point from $\tilde P_X \times P_{Y|X}$, with $\tilde P_X \ll P_X$ and $w = d\tilde P_X / dP_X$.

**Lemma 2** (Tibshirani et al., 2019). Let $p_i^w = w(X_i) / (\sum_{j \le n} w(X_j) + w(X_{n+1}))$ for $i \le n+1$. The set $\{y : s(X_{n+1}, y) \le \hat q^w(X_{n+1})\}$, with $\hat q^w$ the $(1-\alpha)$-quantile of $\sum_{i \le n} p_i^w \delta_{S_i} + p_{n+1}^w \delta_{\infty}$, has coverage at least $1 - \alpha$ under $\tilde P_X \times P_{Y|X}$.

*Proof sketch.* The joint density of the $n+1$ points is $w(x_{n+1}) \prod_{i \le n+1} f(z_i)$ with $f$ the source density. The product is symmetric, so given the unordered set of points $\{z_1, \dots, z_{n+1}\}$, the probability that $z_i$ is the test point is proportional to $w(x_i)$. Conditionally on that set, $S_{n+1}$ is a draw from $\sum_i p_i^w \delta_{S_i}$ and lies at or below its $(1-\alpha)$-quantile with probability at least $1 - \alpha$. Moving the mass at $S_{n+1}$ to $+\infty$ does not change whether $S_{n+1}$ lies at or below the quantile, by the argument of Lemma 1. $\square$

The weights enter only through ratios, so $w$ is needed only up to a constant.

**Exponential tilting.** For $X \sim N(0, \Sigma)$ and $\tilde p(x) \propto p(x)e^{\beta^\top x}$, completing the square gives $\tilde P_X = N(\Sigma\beta, \Sigma)$ and $w^*(x) \propto e^{\beta^\top x}$. An independent Bernoulli($p$) coordinate stays Bernoulli, with its odds multiplied by $e^{\beta_j}$. The generator uses both facts, so shifted samples are exact and the oracle weight has no approximation error.

**Effective sample size.** The weighted empirical distribution function $\hat F_w(t) = \sum_i w_i \mathbb I[S_i \le t] / \sum_i w_i$ estimates $\tilde F(t)$. The delta method gives

$$\mathrm{Var}\big(\hat F_w(t)\big) \approx \frac{E\big[w^2(\mathbb I[S \le t] - \tilde F(t))^2\big]}{n\,E[w]^2} \approx \frac{\tilde F(t)(1 - \tilde F(t))}{n_{eff}}, \qquad n_{eff} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}.$$

The second step treats $w^2$ as uncorrelated with the squared residual, so $n_{eff}$ is a guide to the spread of realized coverage and not an exact law; the Beta law of Section 1.2 does not carry over. For the Gaussian tilt, $n_{eff}/n \to E[w]^2/E[w^2] = e^{-\beta^\top\Sigma\beta}$, which decays exponentially in the squared shift.

**Infinite thresholds.** $\hat q^w(x)$ is finite if and only if $w(x) \le \frac{\alpha}{1-\alpha}\sum_i w(X_i)$. With equal weights this is $n \ge 1/\alpha - 1$. The condition is the same as $p_{n+1}^w(x) \le \alpha$. When the normalized weight of the test point itself exceeds $\alpha$, the calibration points together carry less than $1-\alpha$ of the mass, no finite threshold is valid, and the set is the full label space. This is a finite-sample abstention rule: coverage is kept by giving no information and leaving the case to a clinician. It becomes frequent under strong shift, when a few points dominate the weights and $n_{eff}$ collapses.

**Estimated ratios.** With $\hat w$ in place of $w$, the guarantee applies to the distribution $\hat P_X \propto \hat w\,P_X$ instead of $\tilde P_X$, so coverage under $\tilde P$ can fall short by up to $d_{TV}(\hat P_X, \tilde P_X)$ for a fixed $\hat w$. For exponential tilting the log ratio is linear in $x$ and the logistic domain classifier is correctly specified, which favours the estimated method in the synthetic experiment. In these experiments $\hat w$ is also fitted on the same covariates that are weighted, so the fixed-$\hat w$ statement is itself an approximation.

## 6. Guarantees for the escalation policy

Let $\mathcal H = \{0, \dots, h\}$ be the high-acuity classes. AUTO requires $|\mathcal C| = 1$ and $\mathcal C \cap \mathcal H = \emptyset$, so an auto-handled patient with $Y \in \mathcal H$ is always miscovered, and is an under-triage error.

**Corollary.**

1. Mondrian CP: $P(\mathrm{AUTO} \mid Y = y) \le \alpha_y$ for every $y \in \mathcal H$.
2. Marginal CP: $P(\mathrm{AUTO} \mid Y \in \mathcal H) \le \alpha / P(Y \in \mathcal H)$.
3. Risk control: $P(\mathrm{AUTO} \mid Y \in \mathcal H) \le \alpha_{risk} / (w(h)\,P(Y \in \mathcal H))$.

*Proof.* (1) is Proposition 2. (2) follows from $P(\mathrm{AUTO}, Y \in \mathcal H) \le P(Y \notin \mathcal C) \le \alpha$. (3) follows from $w(h)\,\mathbb I[\mathrm{AUTO}, Y \in \mathcal H] \le L(\mathcal C, Y)$ and Theorem 1. $\square$

Only the first bound does not depend on prevalence. For rare emergencies the other two are close to vacuous. A loss whose severity weights grow with inverse class prevalence would tighten the third.

**Softmax thresholds.** The baseline sends a case to AUTO when the argmax is not high acuity and $\max_y \hat p_y(x) \ge t$. Choosing the smallest $t$ whose empirical miss rate on $\mathcal D_{cal}$ is at most $\alpha$ is a plug-in rule. With $n_{\mathcal H}$ high-acuity calibration cases it allows $m = \lfloor \alpha n_{\mathcal H} \rfloor$ misses, and by exchangeability the expected miss rate on a new high-acuity case can be as large as $(m+1)/(n_{\mathcal H}+1)$, which can exceed $\alpha$. Requiring $m + 1 \le \alpha(n_{\mathcal H}+1)$ instead gives a valid rule, which is conformal risk control for the miss indicator within $\mathcal H$. Reading a threshold off the test curve has no guarantee of either kind, and a Clopper-Pearson bound at the selected point is invalid because the selection used the same labels.

The bounds of the corollary average over calibration sets; the Clopper-Pearson bound on a test split addresses the complementary question of one deployed threshold.

## 7. Implementation notes

Three points refine the original specification of this project.

1. **CTG version and label leakage.** OpenML `data_id=1466` carries only the 10-class morphologic pattern. The fetal state used as acuity label is in `data_id=1560`, which has the same rows. Its columns V26 to V35 indicate the morphologic pattern assigned by the same experts and nearly determine the fetal state, so these 10 columns are dropped.
2. **Monotonicity of the loss.** Bounding $\eta$ by a constant such as 0.25 is not sufficient. The loss is non-increasing in the set if and only if $\eta \le \min_y w(y)$ (Section 4), and `UnderTriageLoss` enforces this.
3. **Breakpoints for risk control.** The empirical risk changes when any label of a calibration point enters its set. The threshold is searched over the scores of all $nK$ point-label pairs, not only the $n$ true-label scores; the smaller grid is valid but conservative.

## 8. Limitations and failure modes

**Concept drift.** Every result assumes that $P_{Y|X}$ is the same at calibration and test time. Weighting by $w(x)$ corrects a change in the patient mix, not a change in what a given presentation means, such as a new pathogen or a revised triage protocol. No method here detects or repairs that.

**Support mismatch.** If the target puts mass where the source has none, $w$ does not exist. A domain classifier still returns finite numbers. The disjoint-cohort arm of experiment 4 shows the outcome: the threshold is infinite for most patients, so high coverage there reflects full label sets and not a valid correction.

**Small strata.** Mondrian CP needs $n_y \ge \lceil 1/\alpha_y \rceil - 1$ per class. Just above that size the threshold is close to the largest score in the class, so sets are large and vary between calibration draws.

**Dependent rows.** The 2,126 CTG rows are overlapping segments of 352 recordings made on 48 dates. Random row splits satisfy exchangeability within this collection of rows, but the guarantee is then about another segment from the same recordings, not about a new patient. Experiment 2 repeats the analysis with whole dates assigned to splits; accuracy falls and coverage varies more between splits (README, Exchangeability audit). With few dates per split, the blocks and not the rows determine the effective calibration size.

**Average guarantees.** Marginal, class-conditional and risk-control statements average over the calibration draw and over patients within the stated group. They do not give a guarantee for an individual or for an unlisted subgroup.

## References

- Angelopoulos, A. N., Bates, S., Malik, J., Jordan, M. I. (2021). Uncertainty sets for image classifiers using conformal prediction. ICLR.
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., Schuster, T. (2024). Conformal risk control. ICLR.
- Romano, Y., Sesia, M., Candès, E. (2020). Classification with valid and adaptive coverage. NeurIPS.
- Sadinle, M., Lei, J., Wasserman, L. (2019). Least ambiguous set-valued classifiers with bounded error levels. JASA 114(525).
- Tibshirani, R. J., Foygel Barber, R., Candès, E., Ramdas, A. (2019). Conformal prediction under covariate shift. NeurIPS.
- Vovk, V., Gammerman, A., Shafer, G. (2005). Algorithmic Learning in a Random World. Springer.
- Vovk, V. (2012). Conditional validity of inductive conformal predictors. ACML.
