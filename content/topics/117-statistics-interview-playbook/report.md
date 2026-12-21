# 117 — Statistics Interview Playbook

**Part:** 03 Mathematical Foundations
**Section:** Regression, Causality & Time Series
**Status:** done
**Started:** 2026-12-21
**Method:** Question first, then the statistics that answers it; every number in this note was re-run and checked.

## What this is

A statistics interview is not a vocabulary quiz. The interviewer gives a vague, business-shaped situation and watches whether you can:

1. turn it into a precise question,
2. choose a valid method,
3. check the assumptions,
4. read the result honestly,
5. explain it to someone who does not know what a p-value is.

This playbook covers the six situations that come up most: explaining a p-value to a PM, designing an A/B test, choosing a test, diagnosing a broken experiment, checking regression assumptions, and the classic traps.

## The answer skeleton

Use this for every "how would you…" question.

1. **Clarify the decision.** What will you do differently with the answer?
2. **Define the estimand.** A difference in means, a proportion, a ratio, an average treatment effect, a correlation.
3. **State the design.** Randomized? Paired? Clustered? How many groups? What is the unit?
4. **Name the assumptions.** Independence, SUTVA, distribution shape, equal variance, no interference, correct model.
5. **Pick the test and the interval.** Say what you would check and what you would do if a check fails.
6. **Report the effect, its uncertainty, and what would change your mind.**

Then give the one-sentence version for the PM.

---

## 1. Explaining a p-value to a PM

### The 20-second script

> "If the change did nothing, we would see a difference this big or bigger about 3% of the time. So it is the false-alarm rate under 'no effect' — not the chance that the change works."

Then the numbers:

> "The estimated lift is +0.8 percentage points on conversion, with a 95% interval from +0.1 to +1.5. Given the cost of shipping, that is worth it / not worth it."

### What a p-value is

For a test statistic T and observed value t:

```text
p = P(T ≥ t | H0 and all other model assumptions)
```

It is a probability about the **data**, computed **assuming** the hypothesis and the model. It is not a probability about the hypothesis.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A null distribution curve with the observed effect marked on the right. The p-value is the shaded tail area at or beyond the observed effect, not the probability that the null hypothesis is true.">
<defs><marker id="r117a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">p-value = tail area, not hypothesis probability</text>
<path class="fa" opacity="0.22" d="M340,160 L340,116.7 L348,123.5 L356,129.6 L364,135.0 L372,139.7 L380,143.8 L388,147.2 L396,150.0 L404,152.3 L412,154.1 L420,155.6 L428,156.7 L436,157.6 L440,160 Z"/>
<path class="ln" d="M40,158.0 L48,157.2 L56,156.2 L64,154.9 L72,153.3 L80,151.2 L88,148.6 L96,145.5 L104,141.8 L112,137.5 L120,132.4 L128,126.6 L136,120.2 L144,113.1 L152,105.5 L160,97.5 L168,89.3 L176,81.0 L184,72.9 L192,65.1 L200,58.1 L208,51.9 L216,46.8 L224,43.1 L232,40.8 L240,40.0 L248,40.8 L256,43.1 L264,46.8 L272,51.9 L280,58.1 L288,65.1 L296,72.9 L304,81.0 L312,89.3 L320,97.5 L328,105.5 L336,113.1 L344,120.2 L352,126.6 L360,132.4 L368,137.5 L376,141.8 L384,145.5 L392,148.6 L400,151.2 L408,153.3 L416,154.9 L424,156.2 L432,157.2 L440,158.0"/>
<line class="gr" x1="40" y1="160" x2="440" y2="160"/>
<line class="lw dash" x1="340" y1="160" x2="340" y2="117"/>
<text class="s" x="340" y="180" text-anchor="middle">observed effect</text>
<text class="s m" x="120" y="196" text-anchor="middle">null distribution: no effect</text>
<path class="la" d="M398,92 L384,120" marker-end="url(#r117a)"/>
<text class="ac" x="405" y="88">p</text>
<text class="s" x="20" y="226">p = P(effect this big or bigger | no effect)</text>
<text class="s wa" x="20" y="247">not P(no effect | data)</text>
</svg>
<figcaption>The p-value is the area beyond the observed result under the no-effect curve. It says nothing directly about the chance the hypothesis is true.</figcaption>
</figure>

The ASA statement makes the same point in six principles (Wasserstein & Lazar, 2016), paraphrased:

1. p-values can indicate how incompatible the data are with a specified model.
2. They do not measure the probability that the hypothesis is true, or that the data came from chance alone.
3. Decisions should not be based only on whether p crosses a threshold.
4. Proper inference needs full reporting and transparency.
5. Significance does not measure the size of an effect or its importance.
6. By itself, a p-value is not a good measure of evidence for a model or hypothesis.

### What never to say

| Wrong | Why it is wrong |
|---|---|
| "There is a 3% chance the feature does nothing." | That is `P(H0 ∣ data)`; the p-value is `P(data ∣ H0)`. |
| "There is a 97% chance it works." | `1 - p` is not the probability of the alternative. |
| "The result is 97% reliable." | No such guarantee attaches to one result. |
| "p = .03 means the result is due to chance 3% of the time." | Chance was assumed to be the only cause when computing p. |
| "p = .06 means the feature does not work." | Absence of evidence is not evidence of absence; the interval may still include a useful effect. |
| "p = .03 means the effect is big." | Significance and size are different questions. |
| "If we ship, we have only a 5% chance of being wrong." | The 5% is a property of the procedure over many uses, not of this decision. |

Greenland et al. (2016) list 25 versions of these misinterpretations, including the confidence-interval ones. Two worth memorizing:

- A 95% CI does **not** mean "95% probability the true value is in this interval". It means intervals built this way contain the truth 95% of the time across repeated experiments.
- Overlapping 95% CIs do **not** imply the difference is non-significant.

### Why the base rate matters

Suppose 1 in 10 features like this one is real, and the test has 80% power at alpha = .05.

```text
P(real | significant) = (.10 × .80) / (.10 × .80 + .90 × .05) = .08 / .125 = 64%
```

So even a "significant" result is close to a coin flip for a low-prior idea. If only 1 in 100 ideas is real, the same test gives about 14%. This is the same arithmetic as medical screening: 1% prevalence, 99% sensitivity, 99% specificity gives a 50% positive predictive value.

The point is not "don't test". It is: a p-value is not a posterior, and decisions should combine the effect size, the cost of being wrong, and the prior plausibility.

### The smoke-alarm analogy

- p is the chance the alarm rings when there is no fire, under the model.
- 1 - p is **not** the chance there is a fire when the alarm rings; that needs the base rate.
- Lowering alpha is making the alarm less sensitive: fewer false alarms, more missed fires.
- Power is how loudly the alarm rings when there really is a fire.

Say where the analogy breaks: the "no fire" state is the null hypothesis, and the wiring is the model assumptions.

### Interview follow-ups

- **"The PM asks: can we stop the test now that p < .05?"** No. Peeking inflates the false-positive rate. Pre-commit the horizon, or use a sequential design.
- **"p = .049 vs p = .051?"** The threshold is a convention. Report the interval and the effect size; do not let the binary drive the decision.
- **"The lift is big but p = .2. Ship?"** The test is underpowered. Show the interval (it may include both zero and a large effect), then decide by cost and risk, extend the test, or replicate.
- **"Explain a 95% CI."** "Intervals built this way contain the true effect 95% of the time. It is not a 95% probability for this one interval."
- **"What is a p-value not?"** Run the table above.

---

## 2. Designing an A/B test from scratch

### The ten decisions

1. **Decision and hypothesis.** What ships if the test wins, loses, or is flat? Write a falsifiable hypothesis and the smallest effect worth shipping (the MDE).
2. **Metric.** One primary OEC, plus guardrails and pre-specified segments. Define numerator, denominator, unit, and time window. Prefer a sensitive, low-variance metric.
3. **Unit.** User, session, page, account, market. Randomize at the level you analyze; if that is impossible, use cluster-robust standard errors.
4. **Design.** 50/50 (or more traffic to treatment), stratified/blocked by device or market, an A/A test first, and a ramp-up.
5. **Power.** Baseline mean or rate, MDE, alpha (usually .05, two-sided), power (usually .8).
6. **Duration.** n divided by eligible traffic, at least one full week, ideally one or two business cycles. Do not stop at the first significant look.
7. **Validity.** SUTVA (no interference), no spillover, no carryover, no differential attrition, no instrumentation bias.
8. **Analysis plan.** Fixed-horizon test, or sequential; covariate adjustment (CUPED); winsorization; multiplicity control; ratio metrics; clustered errors; pre-specified segments.
9. **Diagnosis.** SRM check before reading the result, A/A, pre-period balance, metric sanity.
10. **Decision.** Effect plus interval, guardrails, cost, long-term holdout. Record the decision and why.

<figure class="dg">
<svg viewBox="0 0 480 415" role="img" aria-label="A seven-step A/B test pipeline: decide the hypothesis, pick the metric, compute power, randomize, run to a fixed horizon, check sample ratio mismatch, then read the effect and decide.">
<defs><marker id="r117b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="100" y="14" width="280" height="40" rx="6"/>
<text class="s" x="240" y="31" text-anchor="middle">1. Decision + hypothesis</text>
<text class="s m" x="240" y="47" text-anchor="middle">what ships if win, lose, flat?</text>
<path class="ln" d="M240,54 V64" marker-end="url(#r117b)"/>
<rect class="bx" x="100" y="64" width="280" height="40" rx="6"/>
<text class="s" x="240" y="81" text-anchor="middle">2. Primary metric + guardrails</text>
<text class="s m" x="240" y="97" text-anchor="middle">numerator, denominator, unit, window</text>
<path class="ln" d="M240,104 V114" marker-end="url(#r117b)"/>
<rect class="bx" x="100" y="114" width="280" height="40" rx="6"/>
<text class="s" x="240" y="131" text-anchor="middle">3. Power</text>
<text class="s m" x="240" y="147" text-anchor="middle">alpha .05, power .8, MDE → n per arm</text>
<path class="ln" d="M240,154 V164" marker-end="url(#r117b)"/>
<rect class="bx" x="100" y="164" width="280" height="40" rx="6"/>
<text class="s" x="240" y="181" text-anchor="middle">4. Randomize 50/50</text>
<text class="s m" x="240" y="197" text-anchor="middle">run A/A first, then ramp up</text>
<path class="ln" d="M240,204 V214" marker-end="url(#r117b)"/>
<rect class="bx" x="100" y="214" width="280" height="40" rx="6"/>
<text class="s" x="240" y="231" text-anchor="middle">5. Run to the fixed horizon</text>
<text class="s m" x="240" y="247" text-anchor="middle">no peeking; or use a sequential design</text>
<path class="ln" d="M240,254 V264" marker-end="url(#r117b)"/>
<rect class="bxw" x="100" y="264" width="280" height="40" rx="6"/>
<text class="s" x="240" y="281" text-anchor="middle">6. SRM check, then read</text>
<text class="s m" x="240" y="297" text-anchor="middle">effect + 95% interval, guardrails</text>
<path class="ln" d="M240,304 V314" marker-end="url(#r117b)"/>
<rect class="bxo" x="100" y="314" width="280" height="40" rx="6"/>
<text class="s" x="240" y="331" text-anchor="middle">7. Ship / kill / iterate</text>
<text class="s m" x="240" y="347" text-anchor="middle">record the decision and the reason</text>
<text class="s m" x="20" y="390">If you must peek: alpha spending or always-valid p-values.</text>
</svg>
<figcaption>Write the plan before launch. The two places most tests die are step 5 (peeking) and step 6 (a broken split).</figcaption>
</figure>

### The sample-size formula

For a two-sided test with equal groups, per arm:

```text
n = 2 (z(1-alpha/2) + z(1-beta))² σ² / δ²
```

With alpha = .05 and power = .8: 2(1.96 + 0.84)² ≈ 15.7, so the rule of thumb is

```text
n ≈ 16 σ² / δ²
```

For a proportion, σ² = p(1-p), so n ≈ 16 p(1-p) / δ².

### Worked example

Baseline conversion p = 10%, MDE δ = 1 percentage point (10% relative), alpha = .05, power = .8.

```text
n ≈ 16 × .10 × .90 / .01² = 14,400 per arm
```

Using the pooled variance at p1 = .10, p2 = .11 gives about 14,750 per arm. The rule of thumb is fine for planning; the exact number depends on the alternative.

At 20,000 eligible users per day, a 50/50 split gives 10,000 per arm per day, so 1.5 days of traffic. Run two weeks anyway: weekday/weekend mix and novelty can easily reverse a short test. With 140,000 per arm you can also look at major segments.

The reverse calculation, the MDE at a fixed n:

```text
δ = (z(1-alpha/2) + z(1-beta)) σ √(2/n)
```

At n = 10,000 per arm and p = .10: δ ≈ 2.8 × .3 × .0141 ≈ 1.2 percentage points.

### Power traps

- Using the pilot's observed variance, which is often too small, gives an underpowered test.
- Powering the primary metric but testing 20 secondary metrics at .05 produces false positives by construction.
- Ratio metrics do not have variance p(1-p)/n; use the delta method or a bootstrap at the randomization unit.
- Cluster randomization loses power: design effect 1 + (m-1)ρ.
- Multiple treatments need multiplicity control (Bonferroni, Holm, or Dunnett against a shared control).
- An underpowered "flat" result is not evidence of no effect. Report the interval.

### Interview phrasing

> "First I'd ask what decision the experiment informs. Then I'd choose one primary metric and guardrails, fix the randomization unit, compute the sample size from the baseline and the MDE, run an A/A test, and write the analysis plan before launch. I would not peek, or if the business must peek I'd use a sequential design. At the end I'd report the effect with an interval and a ship/kill recommendation."

---

## 3. Choosing the right statistical test

### The four questions

1. **Outcome type:** continuous, binary, count, ordinal, categorical, time-to-event.
2. **Design:** one group, two independent, two paired, three or more independent, three or more repeated, factorial, clustered.
3. **Question:** difference, association, equivalence, prediction.
4. **Assumptions:** independence, normality, equal variance, expected counts, proportional hazards.

### The decision table

| Situation | Default test | Alternative | Notes |
|---|---|---|---|
| One mean vs a value | one-sample t | Wilcoxon signed-rank, sign test | z if σ known |
| Two independent means | Welch t | Mann-Whitney U | Welch is the safe default |
| Two paired means | paired t | Wilcoxon signed-rank | Analyze the differences |
| Three or more independent means | one-way ANOVA | Kruskal-Wallis | Post-hoc: Tukey, Dunnett, Games-Howell, Dunn |
| Three or more repeated means | repeated-measures ANOVA | Friedman | Mixed model if missing data |
| Two proportions | two-proportion z / chi-square | Fisher exact | Small counts |
| r x c categorical | chi-square independence | Fisher exact, G-test | Expected counts at least 5 |
| Paired binary | McNemar | Exact McNemar | Uses discordant pairs |
| Correlation | Pearson | Spearman, Kendall | Linear vs monotone |
| Equal variances | Bartlett | Levene, Brown-Forsythe | Bartlett is sensitive to non-normality |
| Normality | Shapiro-Wilk, Anderson-Darling | Kolmogorov-Smirnov | Use on residuals |
| Equivalence | TOST | | Two one-sided tests |
| Time to event | log-rank, Cox | | Check proportional hazards |
| Counts | Poisson / negative binomial regression | | Check overdispersion |
| Two classifiers over datasets | Wilcoxon signed-rank | | Demšar (2006) |
| Many classifiers over datasets | Friedman + Nemenyi / Holm | | Demšar (2006) |

### What each test assumes

- **t-test / ANOVA:** independent observations, approximately normal residuals (or large n), and for the pooled versions equal variances. The Welch t-test drops the equal-variance assumption.
- **Mann-Whitney / Kruskal-Wallis:** exchangeability under the null. They test whether one distribution tends to be larger, not "the medians are equal" in general. Under a pure shift model, the median interpretation is fair.
- **Chi-square:** independent observations and expected cell counts of at least about 5. Fisher exact is the small-count alternative, but it assumes fixed margins and is conservative.
- **McNemar:** paired binary data; it uses only the two discordant cells.
- **Paired tests:** the pairs are independent of each other, not the observations within a pair.
- **Regression:** the assumptions in section 5.

### Parametric vs nonparametric

| | Parametric | Nonparametric |
|---|---|---|
| Power when assumptions hold | Higher | Lower |
| Robustness | Depends on the violation | Better |
| What it estimates | Effect on the original scale | Often a rank/shift quantity |
| Confidence interval | Easy | Harder, often needs bootstrap |

"Nonparametric" does not mean "assumption-free". It usually trades a distribution assumption for an exchangeability or symmetry assumption.

### Comparing ML models

Demšar (2006) is the reference to cite: comparing classifiers over many datasets is a multiple-comparison problem. Use the Wilcoxon signed-rank test for two classifiers, and the Friedman test with a post-hoc test (Nemenyi, Holm) for more. He also warns that a paired t-test over cross-validation folds is overconfident because the folds are not independent. The critical-difference diagram is the standard picture.

### Interview traps

- "Mann-Whitney tests the medians." Not in general.
- "The t-test needs normally distributed data." For large n the CLT covers the mean; independence matters more.
- "ANOVA says which group differs." No, it is an omnibus test.
- "Chi-square is fine with expected counts of 2." Use Fisher exact.
- "I have 10 measurements per patient, so n = 100." Pseudo-replication.
- "I ran 8 tests; the best one has p = .01." Multiplicity.

---

## 4. Diagnosing a broken experiment

### The first number: SRM

**Sample Ratio Mismatch:** the observed group sizes differ from the planned split.

```text
χ² = Σ (O_i - E_i)² / E_i,    df = k - 1
```

Examples with a planned 50/50 split:

| Observed | Chi-square | p |
|---|---|---|
| 5050 / 4950 | 1.0 | .32 |
| 5100 / 4900 | 4.0 | .045 |
| 600 / 400 | 40.0 | 2.5e-10 |

A p of .045 looks "significant", but at an experimentation platform you run thousands of checks, so a lower threshold is used in practice (commonly p < .0005 or .001). Whatever the threshold, **if SRM is detected, treat the result as invalid until the cause is found.**

Causes reported by practitioners (Fabijan et al., 2019): assignment or randomization bugs, redirects, bot filtering, latency (a slower treatment loses users before the metric fires), data-pipeline loss, incorrect filters, exposure logging, cookie issues, and calendar effects.

Diagnosis: compare assignment logs with the analysis table, split by browser/device/date, walk the funnel step by step, check the pre-period ratio (it should be balanced), and re-run an A/A test.

### The triage ladder, in order

0. **SRM** → stop if bad.
1. **A/A and pre-period balance** → is the metric balanced before treatment?
2. **Metric definition** → denominator, missing values, units, time zone, outliers, pipeline.
3. **Design** → novelty, primacy, carryover, interference, ramp-up, seasonality, differential attrition.
4. **Analysis** → peeking, multiple testing, the wrong test, ignored clustering, ratio metrics, Simpson's paradox.
5. **Plausibility** → Twyman's law: a figure that looks interesting or different is usually wrong.
6. **Decision** → discard, debug, or re-run. Never patch the output.

### Worked stories

- **Latency-induced SRM.** The treatment page is 200 ms slower, so more users abandon before the metric fires. Session metrics look better; revenue looks worse. The SRM and the funnel reveal it.
- **Simpson's paradox.** Overall lift +2%, but every market is negative. The treatment accidentally got more high-converting users. Check segment weights and the assignment.
- **Novelty.** Days 1-3 show +5%, then the effect fades. Analyze by user tenure or cohort age, and pre-register the duration.
- **Peeking.** Ten looks at a nominal 1% is about 5% in reality (Evan Miller, 2010). Use alpha spending or always-valid inference.
- **Metric fishing.** Twenty independent metrics at .05 gives a 64% chance of at least one "significant" result: 1 - .95²⁰ = .642.
- **One whale.** A single outlier drives the lift. Winsorize, use a percentile, and report both.
- **Ratio metric.** Clicks per session rise because sessions fell, not because clicks rose. Decompose numerator and denominator; use the delta method for the variance.

### Interview phrasing

> "Before interpreting any lift I check SRM with a chi-square and check the pre-period balance. If those pass, I look at metric definitions, then novelty or interference, then the analysis choices. I trust a surprising result only after the boring explanations are ruled out."

---

## 5. Checking regression assumptions

### The model

```text
y = Xβ + ε
```

Each assumption buys something different:

| Assumption | What it buys | If violated |
|---|---|---|
| Correct functional form / linearity | Unbiased β | Add nonlinear terms, transform, splines |
| Exogeneity E[ε ∣ X] = 0 | Unbiased, causal if no confounders | Omitted-variable bias; add controls, IV, fixed effects |
| Independence | Correct standard errors | Clustered, HAC, mixed models, block bootstrap |
| Homoscedasticity | Efficient OLS, correct SE | Robust SE, WLS, transform |
| Normal residuals | Exact t/F in small samples | Bootstrap, transform; matters less in large n |
| No perfect multicollinearity | Unique coefficients | Drop, combine, PCA, ridge |
| No influential outliers | Stable estimates | Check data, robust regression, sensitivity |

Unbiasedness needs linearity and exogeneity, not normality. Inference needs the standard errors to be right, which is mostly about independence and variance.

### The plots

Always plot; tests are supporting evidence.

1. **Residuals vs fitted.** A curve means nonlinearity. A funnel means heteroscedasticity. Clusters mean dependence or a missing group variable.
2. **Normal Q-Q.** Heavy tails, skew, or a few off-line points in the tails.
3. **Scale-location.** |residual| vs fitted, for variance.
4. **Residuals vs leverage** with Cook's contours, for influence.
5. **ACF of residuals** for time series.
6. **Added-variable / partial-residual plots** for per-predictor nonlinearity.

### The tests

- **Breusch-Pagan:** regress e² on X; LM = nR² ~ χ²_k. The White test adds squares and cross-products. Both test whether variance depends on X; neither detects every form of heteroscedasticity.
- **Durbin-Watson:** d = Σ(e_t - e_{t-1})² / Σe_t² ≈ 2(1 - r1). Around 2 is fine; below 2 suggests positive autocorrelation; above 2 negative. The bounds depend on X, so confirm with the ACF or Ljung-Box.
- **VIF:** VIF_j = 1/(1 - R_j²), where R_j² comes from regressing x_j on the other predictors. Rules of thumb: above 5 is moderate, above 10 is serious. They are conventions, not laws.
- **Shapiro-Wilk on residuals:** oversensitive at large n, underpowered at small n. Read the Q-Q plot.
- **Cook's D:** above 4/n or 1 is worth a look. It combines leverage and residual size: D_i ∝ e_i² h_ii / (1 - h_ii)².
- **Leverage h_ii:** the diagonal of the hat matrix H = X(X'X)⁻¹X'. Average is p/n; above 2p/n or 3p/n is high.
- **RESET:** tests for missed nonlinearity.

### What to do about it

| Problem | Fix |
|---|---|
| Nonlinearity | Polynomial, splines, GAM, log transform; check with RESET |
| Heteroscedasticity | HC3 robust SE, cluster-robust SE, WLS, log/Box-Cox |
| Autocorrelation | Newey-West, clustered SE, ARIMA/GLS, block bootstrap |
| Non-normal residuals | Bootstrap or permutation inference; transform; robust regression |
| Multicollinearity | Drop/combine, PCA, ridge; it hurts coefficient interpretation, not prediction |
| Influential points | Check for data errors first; report with and without; robust regression |
| Omitted variables | Add controls, fixed effects, IV; sensitivity analysis |

### What not to do

- Drop outliers until p < .05.
- Run stepwise selection and then interpret the p-values as if you had not selected.
- Test the normality of Y. The assumption is about residuals, and mostly matters in small samples.
- Use R² to choose a causal model.
- Interpret coefficients causally without a design.

### Anscombe's quartet

Four datasets, eleven points each, with the same mean of x (9), mean of y (7.5), variance of x (11), variance of y (4.125), correlation (.816), regression line (y = 3 + .5x), and R² (.67). One is curved, one has an outlier, one has a leverage point. The lesson: summary statistics are not the data. Plot first. Box's line is the right caption: "All models are wrong, but some are useful."

---

## 6. Common statistics interview traps

| # | The trap | The right answer |
|---|---|---|
| 1 | "p = .05 means a 5% chance H0 is true." | No: P(data ∣ H0), not P(H0 ∣ data). |
| 2 | "p > .05 means no effect." | No: not enough evidence at this n. Report the interval. |
| 3 | "The 95% CI has a 95% chance of containing the truth." | No: 95% coverage over repeated samples. |
| 4 | "Overlapping CIs mean no significant difference." | No: the direct difference test can still be significant. |
| 5 | "Significant means important." | No: effect size, cost, and context decide. |
| 6 | "One of 20 metrics was significant." | Multiplicity: 64% chance under the global null. |
| 7 | "We peeked and stopped when p < .05." | Alpha inflation. Pre-commit, or use a sequential design. |
| 8 | "With big data everything is significant." | Tiny effects become significant; ask about practical significance. |
| 9 | "Correlation .8 means X causes Y." | Confounders, reverse causation, selection. |
| 10 | "Simpson's paradox is a rarity." | Aggregation can reverse the sign; always check segments. |
| 11 | "The effect is real: the worst group improved most." | Regression to the mean; compare with a control. |
| 12 | "The test is 99% accurate, so a positive means 99%." | Base rate: at 1% prevalence, PPV is 50%. |
| 13 | "The DNA match is 1 in a million, so innocence is 1 in a million." | Prosecutor's fallacy: P(E ∣ I) ≠ P(I ∣ E). |
| 14 | "The mean is the summary." | Skewed data: report the median and both. |
| 15 | "SD and SE are the same." | SE = SD/√n; error bars must say which. |
| 16 | "The t-test needs normal data." | Large n handles the mean; independence matters more. |
| 17 | "Use Student's t-test by default." | Use Welch unless equal variances are established. |
| 18 | "ANOVA is significant, so all groups differ." | At least one differs; run post-hoc tests. |
| 19 | "Chi-square with an expected count of 2 is fine." | Use Fisher exact. |
| 20 | "Treat 20 measurements from 10 patients as 20 independent units." | Pseudo-replication: use a paired or mixed model. |
| 21 | "More cross-validation folds means more power." | Folds are dependent; use Demšar's protocol. |
| 22 | "The model with the smallest p is the best." | Multiplicity; compare with a proper benchmark design. |
| 23 | "A Bayesian credible interval is a confidence interval." | Different guarantees: posterior probability vs coverage. |
| 24 | "Nonparametric means no assumptions." | Still exchangeability, independence, symmetry. |
| 25 | "The test was one-sided because the result was in that direction." | Direction chosen after seeing data inflates alpha. |
| 26 | "Power 80% means an 80% chance the alternative is true." | It is P(reject ∣ effect). |
| 27 | "The experiment was flat, so nothing shipped." | It may have been underpowered; the CI may include a big effect. |
| 28 | "A 10% lift in a ratio metric is 10% more revenue." | Decompose numerator and denominator. |
| 29 | "An A/A test should never show significance." | It should 5% of the time at alpha = .05. |
| 30 | "R² = .9, so the model is causal." | Fit is not identification. |

---

## 7. Six mock questions

### Q1. "Explain to a PM what p = .03 means."

> "If the change truly did nothing, we'd see a difference this big or bigger 3% of the time. It is the false-alarm rate, not the chance the change works. The lift is +0.8 points with an interval of +0.1 to +1.5, so the direction is clear but the size is uncertain. Shipping also depends on cost and guardrails."

What a strong answer contains: the correct conditional probability, what it is not, the effect size, and the decision.

### Q2. "Design a test for a new checkout banner."

> "Decision: ship or not. Primary metric: checkout conversion; guardrails: revenue per session, latency, refund rate. Unit: user, randomized 50/50, stratified by device. Baseline 10%, MDE 0.5 points, alpha = .05, power .8 → about 57,000 per arm; run two weeks to cover the weekly cycle. A/A first, SRM check, no peeking, pre-register segments. Analyze with a two-proportion z or logistic regression with device covariates; CUPED on pre-period spend if available. Ship if the interval excludes the cost threshold and the guardrails are neutral."

### Q3. "Three pricing groups, revenue is skewed. Which test?"

> "One-way question, three independent groups, continuous but skewed. I'd start with Kruskal-Wallis, and if it is significant use Dunn's test with a multiplicity correction. If I care about the mean revenue, I'd also report a bootstrap CI for the mean difference, because a rank test does not answer the mean question. If I need to adjust for covariates, quantile or log-transformed regression with robust SEs is the alternative."

### Q4. "The experiment shows a 15% lift but SRM p = .0001. What now?"

> "I don't trust the lift. SRM means the assignment or the data collection is broken. I'd check the assignment logs against the analysis table, the funnel step by step, the latency, the bot filters, and the pre-period balance. If I cannot find and fix the cause, I discard the experiment. A 15% lift on a mature product is also a Twyman's-law red flag."

### Q5. "The residual-vs-fitted plot is a funnel. What is wrong and what do you do?"

> "Heteroscedasticity: the error variance grows with the fitted value. OLS stays unbiased but the standard errors are wrong. I'd confirm with Breusch-Pagan or White, and fix it with HC3 robust SEs (or cluster-robust if the dependence is by group), or model the variance with WLS. If the response is positive and skewed, a log or Box-Cox transform may fix both the funnel and the shape. I would report which SE I used."

### Q6. "Rapid fire: p = .05, n = 10,000, tiny effect. Ship?"

> "Statistical significance is not practical significance. A tiny effect with a big n can be precisely estimated and still not worth the cost. I'd look at the interval, the guardrails, the maintenance cost, and whether a larger effect is plausible. If the interval is entirely below the break-even effect, I'd kill it even though it is significant."

---

## 8. Formula card

| Quantity | Formula |
|---|---|
| p-value | P(T ≥ t ∣ H0) |
| Sample size per arm | n = 2(z(1-alpha/2)+z(1-beta))² σ²/δ² ≈ 16 σ²/δ² |
| MDE at fixed n | δ = (z(1-alpha/2)+z(1-beta)) σ √(2/n) |
| Two-proportion z | (p̂1 - p̂2) / √(p̂1(1-p̂1)/n1 + p̂2(1-p̂2)/n2) |
| Welch t | t = (x̄1 - x̄2) / √(s1²/n1 + s2²/n2) |
| Welch df | (s1²/n1 + s2²/n2)² / [(s1²/n1)²/(n1-1) + (s2²/n2)²/(n2-1)] |
| Paired t | t = d̄ / (s_d/√n), df = n - 1 |
| ANOVA F | MS_between / MS_within |
| Chi-square | Σ (O - E)² / E |
| McNemar | (b - c)² / (b + c) |
| Bonferroni | alpha / m |
| Holm | sorted p: reject while p(k) ≤ alpha/(m-k+1) |
| Benjamini-Hochberg | largest k with p(k) ≤ kq/m; reject 1..k |
| SRM | Σ (O_i - E_i)² / E_i on group counts, df = k - 1 |
| PPV | sens·prev / [sens·prev + (1-spec)(1-prev)] |
| VIF | 1 / (1 - R_j²) |
| Breusch-Pagan | LM = nR² from regressing e² on X |
| Durbin-Watson | Σ(e_t - e_{t-1})² / Σe_t² ≈ 2(1 - r1) |
| Cook's D | ∝ e_i² h_ii / (1 - h_ii)² |
| CUPED | Y_cv = Y - θ(X - E[X]), θ = Cov(Y,X) / Var(X) |

---

## Sources

Primary and authoritative sources read while writing this note:

- Wasserstein, R. L., & Lazar, N. A. (2016). "The ASA Statement on p-Values: Context, Process, and Purpose." *The American Statistician* 70(2), 129-133. doi:10.1080/00031305.2016.1154108
- Wasserstein, R. L., Schirm, A. L., & Lazar, N. A. (2019). "Moving to a World Beyond 'p < 0.05'." *The American Statistician* 73(S1), 1-19.
- Greenland, S., Senn, S. J., Rothman, K. J., Carlin, J. B., Poole, C., Goodman, S. N., & Altman, D. G. (2016). "Statistical tests, P values, confidence intervals, and power: a guide to misinterpretations." *European Journal of Epidemiology* 31, 337-350. https://pmc.ncbi.nlm.nih.gov/articles/PMC4877414/
- Fisher, R. A. (1925). *Statistical Methods for Research Workers*. Oliver & Boyd.
- Neyman, J., & Pearson, E. S. (1933). "On the Problem of the Most Efficient Tests of Statistical Hypotheses." *Philosophical Transactions of the Royal Society A* 231, 289-337.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press. https://experimentguide.com/
- Kohavi, R., Longbotham, R., Sommerfield, D., & Henne, R. M. (2009). "Controlled experiments on the web: survey and practical guide." *Data Mining and Knowledge Discovery* 18, 140-181. https://www.exp-platform.com/Documents/GuideControlledExperiments.pdf
- Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data." WSDM 2013. https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf
- Fabijan, A., Gupchup, J., Gupta, S., Omhover, J., Qin, W., Vermeer, L., & Dmitriev, P. (2019). "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments." KDD 2019, 2156-2164. doi:10.1145/3292500.3330722
- Miller, E. (2010). "How Not To Run an A/B Test." https://www.evanmiller.org/how-not-to-run-an-ab-test.html
- Miller, E. (2015). "Simple Sequential A/B Testing." https://www.evanmiller.org/sequential-ab-testing.html
- Miller, E. (2015). "Bayesian A/B Testing." https://www.evanmiller.org/bayesian-ab-testing.html
- Johari, R., Pekelis, L., & Walsh, D. (2022). "Always Valid Inference: Continuous Monitoring of A/B Tests." *Operations Research* 70(3). arXiv:1705.04337 (2017).
- Benjamini, Y., & Hochberg, Y. (1995). "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *JRSS-B* 57(1), 289-300.
- Holm, S. (1979). "A Simple Sequentially Rejective Multiple Test Procedure." *Scandinavian Journal of Statistics* 6(2), 65-70.
- Bonferroni, C. E. (1936). *Teoria statistica delle classi e calcolo delle probabilità*. Seeber.
- Anscombe, F. J. (1973). "Graphs in Statistical Analysis." *The American Statistician* 27(1), 17-21.
- Box, G. E. P. (1976). "Science and Statistics." *JASA* 71(356), 791-799.
- Gelman, A., & Hill, J. (2007). *Data Analysis Using Regression and Multilevel/Hierarchical Models*. Cambridge University Press. https://www.stat.columbia.edu/~gelman/arm/
- Cook, R. D. (1977). "Detection of Influential Observation in Linear Regression." *Technometrics* 19(1), 15-18.
- Breusch, T. S., & Pagan, A. R. (1979). "A Simple Test for Heteroscedasticity and Random Coefficient Variation." *Econometrica* 47(5), 1287-1294.
- White, H. (1980). "A Heteroskedasticity-Consistent Covariance Matrix Estimator and a Direct Test for Heteroskedasticity." *Econometrica* 48(4), 817-838.
- Durbin, J., & Watson, G. S. (1950). "Testing for Serial Correlation in Least Squares Regression I." *Biometrika* 37(3/4), 409-428.
- Levene, H. (1960). "Robust Tests for Equality of Variances." In *Contributions to Probability and Statistics*, Stanford University Press.
- Welch, B. L. (1947). "The Generalization of 'Student's' Problem when Several Different Population Variances are Involved." *Biometrika* 34(1/2), 28-35.
- Shapiro, S. S., & Wilk, M. B. (1965). "An Analysis of Variance Test for Normality (Complete Samples)." *Biometrika* 52(3/4), 591-611.
- McNemar, Q. (1947). "Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages." *Psychometrika* 12(2), 153-157.
- Mann, H. B., & Whitney, D. R. (1947). "On a Test of Whether One of Two Random Variables is Stochastically Larger than the Other." *Annals of Mathematical Statistics* 18(1), 50-60.
- Kruskal, W. H., & Wallis, W. A. (1952). "Use of Ranks in One-Criterion Variance Analysis." *JASA* 47(260), 583-621.
- Demšar, J. (2006). "Statistical Comparisons of Classifiers over Multiple Data Sets." *JMLR* 7, 1-30. https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf
- NIST/SEMATECH. *e-Handbook of Statistical Methods*. https://www.itl.nist.gov/div898/handbook/
- UCLA Institute for Digital Research and Education. "What statistical analysis should I use?" https://stats.oarc.ucla.edu/other/mult-pkg/whatstat/
- SciPy. *Statistical functions* (`scipy.stats`). https://docs.scipy.org/doc/scipy/reference/stats.html
- statsmodels. *Ordinary Least Squares* example. https://www.statsmodels.org/stable/examples/notebooks/generated/ols.html
- Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). "False-Positive Psychology: Undisclosed Flexibility in Data Collection and Analysis Allows Presenting Anything as Significant." *Psychological Science* 22(11), 1359-1366.
- Gelman, A., & Loken, E. (2014). "The Statistical Crisis in Science." *American Scientist* 102(6), 460.
- Ioannidis, J. P. A. (2005). "Why Most Published Research Findings Are False." *PLoS Medicine* 2(8), e124.
