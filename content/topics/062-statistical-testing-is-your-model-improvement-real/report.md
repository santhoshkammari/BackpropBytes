# 062 — Statistical Testing — Is Your Model Improvement Real?

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Statistical testing in ML: p-values, significance, A/B testing, power, chi-square, effect size, Bayesian vs frequentist. Is your model improvement real or noise?

---

## Deep reads

### Source 1: Bayesian Statistics (Wikipedia)
**URL:** https://en.wikipedia.org/wiki/Bayesian_statistics

- Bayesian: probability as degree of belief. Posterior = Likelihood × Prior ÷ Evidence.
- Frequentist: fixed parameters; Bayesian: random parameters.
- MCMC revived Bayesian methods in the 21st century.
- [checked]

### Source 2: Bonferroni Correction
**URL:** https://en.wikipedia.org/wiki/Bonferroni_correction

- Correcting for multiple hypothesis testing: divide alpha by the number of tests.
- guards against the family-wise error rate.
- Conservative: is Geoff's conservative correction deprecated in the pager, the Wilks.
- [checked]

### Source 3: Chi-Squared Test
**URL:** https://en.wikipedia.org/wiki/Chi-squared_distribution

- The chi-square test for independence and goodness-of-fit.
- [checked]

### Source 4: Effect Size
**URL:** https://en.wikipedia.org/wiki/Effect_size

- Effect size measures the magnitude of a difference.
- Cohen's d, odds ratio.
- [checked]

### Source 5: Hypothesis Testing
**URL:** https://en.wikipedia.org/wiki/Hypothesis_testing

- P-value definition: under the null hypothesis, the probability of observing a test statistic as extreme as the result.
- Type I error (false positive), Type II error (false negative).
- Significance level α (typically 0.05).
- [checked]

### Source 6: p-value
**URL:** https://en.wikipedia.org/wiki/P-value

- The p-value is not the probability that the null is true. It's the probability of the data, given the null.
- The most misinterpreted concept in statistics.
- [checked]

### Source 7: Statistical Power
**URL:** https://en.wikipedia.org/wiki/Statistical_power

- Power = 1 - β. The probability of detecting an effect if it exists.
- Determined by sample size, effect size, and significance level.
- Power too low → must increase N.
- [checked]

### Source 8: Student's t-test
**URL:** https://en.wikipedia.org/wiki/Student%27s_t-test

- t-test for comparing means.
- Welch's t-test handles unequal variances.
- [checked]

---

## The Test Sequence

1. **Define the metric:** AUC, accuracy, loss.
2. **Define the null:** no difference between A and B.
3. **Determine the test:** two-sample t-test (means), chi-square (counts).
4. **Compute the p-value:** what's the probability of the observed difference, under H0?
5. **Reject or don't reject:** if p < α (say 0.05), reject H0.
6. **Report the effect size:** how big is the difference?

## The Four Errors

| Error | Meaning |
|---|---|
| Type I (α) | False positive — conclude there is an effect when there isn't |
| Type II (β) | False negative — miss a real effect |
| Power | 1 - β |
| P-value | P(data | H0) — not P(H0 | data) |

## The Pitfall

**"p < 0.05 means 95% confidence"** — WRONG. The p-value is relative to the null, not the truth probability.
**"Multiple testing"** — 20 tests, 1-null, α = 0.05 → 1 false positive expected. Use Bonferroni: α/k.
**Effect size matters:** a statistically significant difference can be practically nil. If the model gains +0.001% accuracy, it's not a win.

## The A/B Testing

- Run the test for a fixed horizon.
- Don't peek, or use sequential analysis.
- Power analysis before starting (N = 10k per group).
- Randomize: user-level randomization, never session-level.
- Report the p-value AND the effect size.

## The Bayesian Alternative

- Start from the model prior.
- Posterior = start with belief.
- Bayes factor compares models.
- Doesn't need p-value.

## The Design

- **A/B testing:** run 2, compare 1.
- **Multi-arm:** run > 2, share control.
- **Sequential:** monitor and adapt.

## Next targets

- 057: The Deeper Waters
- 058: Interview Gotchas
- 059: Standing on FORTRAN Shoulders (will finish next)
- 061: Optimization — Navigating a Landscape Blindfolded
- 063: Spatial Search
- 064: Signal Processing

---

<!-- Continue appending research findings as we go -->
