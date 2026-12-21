# 111 — Power, Effect Size & Multiple Testing

**Part:** Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A hypothesis test is a decision rule with two ways to be wrong: reject a true null (false positive) or keep a false null (miss). α fixes the first rate. Power is the chance of not making the second mistake. Effect size says how big the thing is, in units that compare across studies. Multiple testing is what happens to α when you run many tests at once: with m = 100 independent tests and α = 0.05, the chance of at least one false positive under a global null is 1 − 0.95¹⁰⁰ ≈ 99.4%.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A two by two table of test outcomes. When there is no effect, a rejection is a Type I error at rate alpha and keeping the null is correct at rate 1 minus alpha. When an effect exists, a rejection is correct with probability equal to power, 1 minus beta, and keeping the null is a Type II error at rate beta.">
<text class="h" x="20" y="22">The four outcomes of a test</text>
<text class="s m" x="210" y="50" text-anchor="middle">H0 true: no effect</text>
<text class="s m" x="370" y="50" text-anchor="middle">H1 true: effect exists</text>
<text class="s" x="20" y="88">reject</text>
<text class="s" x="20" y="106">H0</text>
<rect class="bxw" x="130" y="64" width="160" height="56" rx="5"/>
<text class="s" x="210" y="87" text-anchor="middle">Type I error</text>
<text class="s wa" x="210" y="107" text-anchor="middle">rate α</text>
<rect class="bxo" x="290" y="64" width="160" height="56" rx="5"/>
<text class="s" x="370" y="87" text-anchor="middle">correct</text>
<text class="s ok" x="370" y="107" text-anchor="middle">power = 1 − β</text>
<text class="s" x="20" y="144">keep</text>
<text class="s" x="20" y="162">H0</text>
<rect class="bxo" x="130" y="120" width="160" height="56" rx="5"/>
<text class="s" x="210" y="143" text-anchor="middle">correct</text>
<text class="s ok" x="210" y="163" text-anchor="middle">rate 1 − α</text>
<rect class="bxw" x="290" y="120" width="160" height="56" rx="5"/>
<text class="s" x="370" y="143" text-anchor="middle">Type II error</text>
<text class="s wa" x="370" y="163" text-anchor="middle">rate β</text>
<text class="s m" x="20" y="206">You fix α. You design for power.</text>
</svg>
<figcaption>α is the false-positive rate you accept; power is the true-positive rate you buy with sample size and effect size.</figcaption>
</figure>

## Deep reads

### Source 1: Power (statistics) — Wikipedia
**URL:** https://en.wikipedia.org/wiki/Power_(statistics)

- Power is the probability a test rejects H0 when H1 is true: power = 1 − β.
- Power rises with the effect size, with n, and with α; it falls as the noise σ grows.
- At zero effect (H1 = H0) power equals α: the test rejects at its false-positive rate.
- 80% is the usual convention, so β = 0.2: a real effect of the target size is missed 1 time in 5.
- "Post hoc power" computed from the observed p is criticized: it is a one-to-one function of p, so it adds nothing after the fact.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Power against sample size per group, alpha 0.05 two-sided. Three curves for d = 0.2, 0.5 and 0.8. Power rises with sample size and with effect size, and the d = 0.5 curve crosses 80 percent near 63 per group.">
<text class="h" x="20" y="22">Power vs sample size (α = 0.05, two-sided)</text>
<line class="gr dash" x1="60" y1="130" x2="440" y2="130"/>
<line class="gr dash" x1="60" y1="76" x2="440" y2="76"/>
<text class="s" x="440" y="96" text-anchor="end">80% power</text>
<polyline class="ln" points="69.5,211 79,208.3 98,203.4 136,194.3 179.7,183.8 250,167.3 345,146.2 440,127.1"/>
<polyline class="la" points="69.5,198.2 79,184 98,156.6 136,110.4 179.7,75.8 250,50.3 345,41.6 440,40.2"/>
<polyline class="lo" points="69.5,176.1 79,142.2 98,91.1 136,49.5 179.7,41.1 250,40 345,40 440,40"/>
<text class="s" x="122" y="70">d = 0.8</text>
<text class="s ac" x="122" y="139">d = 0.5</text>
<text class="s" x="122" y="197">d = 0.2</text>
<line class="ln" x1="60" y1="40" x2="60" y2="220"/>
<line class="ln" x1="60" y1="220" x2="440" y2="220"/>
<text class="s m" x="60" y="238" text-anchor="middle">0</text>
<text class="s m" x="155" y="238" text-anchor="middle">50</text>
<text class="s m" x="250" y="238" text-anchor="middle">100</text>
<text class="s m" x="345" y="238" text-anchor="middle">150</text>
<text class="s m" x="440" y="238" text-anchor="middle">200</text>
<text class="s m" x="50" y="224" text-anchor="end">0</text>
<text class="s m" x="50" y="134" text-anchor="end">0.5</text>
<text class="s m" x="50" y="44" text-anchor="end">1.0</text>
<text class="s m" x="60" y="254">n per group</text>
</svg>
<figcaption>Power rises with n and with d. The 80% line is the usual target; at d = 0.5 it is reached at about 63 per group.</figcaption>
</figure>

The four levers, in one place:

| lever | direction | why |
|---|---|---|
| effect size δ/σ | power up | the signal sits further from H0 |
| sample size n | power up | the standard error falls like 1/√n |
| noise σ | power down | more spread hides the same δ |
| α | power up | an easier gate (and more false positives) |

### Source 2: Sample size determination and the MDE
**URL:** https://en.wikipedia.org/wiki/Sample_size_determination
**URL:** https://www.evanmiller.org/ab-testing/sample-size.html

For a two-sample test of means with a normal approximation:

`n per group = 2((z₁₋α/₂ + z₁₋β) / d)²`, with `d = δ/σ`.

- α = 0.05 (z = 1.96) and 80% power (z = 0.84) give `2 × 2.8² ≈ 15.7`, so `n ≈ 16/d²` per group (Lehr's rule).
- d = 0.5 → 63 per group.
- Rearranged, the same formula gives the minimum detectable effect (MDE) at a given n: `δ = (z₁₋α/₂ + z₁₋β)σ√(2/n)`. At n = 100 per group and σ = 1, δ ≈ 0.40.
- Evan Miller's calculator defines the MDE as "the smallest effect that will be detected (1−β)% of the time". It is not the effect you hope for; it is the smallest one your design can see.

R's `power.t.test` solves for exactly one of `n`, `delta`, `power`, `sd`, `sig.level` while the rest stay fixed. The `pwr` package gathers the same formulas for t, proportion, chi-squared, ANOVA and correlation tests.

### Source 3: Effect size
**URL:** https://en.wikipedia.org/wiki/Effect_size
**URL:** Cohen (1988), *Statistical Power Analysis for the Behavioral Sciences*; Cohen (1992), "A power primer", *Psychological Bulletin* 112:155–159.

- Cohen's d = (x̄₁ − x̄₂)/s_pooled: the mean gap in standard-deviation units.
- Cohen's labels: d = 0.2 small, 0.5 medium, 0.8 large. He meant them as context-dependent; they came from the spread of effects in behavioural research, not from physics.
- `r = d/√(d² + 4)`: d = 0.5 ↔ r ≈ 0.24.
- Odds ratio = (a/b)/(c/d), comparing odds, not probabilities. OR = 1 means independence. Chinn (2000): `d ≈ 0.551 ln(OR)` for a logistic model.
- Proportions: Cohen's h = 2 arcsin√p₁ − 2 arcsin√p₂.

| measure | formula | small / medium / large |
|---|---|---|
| d (means) | (x̄₁ − x̄₂)/s | 0.2 / 0.5 / 0.8 |
| r (correlation) | d/√(d² + 4) | 0.1 / 0.3 / 0.5 |
| h (proportions) | 2 arcsin√p₁ − 2 arcsin√p₂ | 0.2 / 0.5 / 0.8 |
| OR (odds ratio) | (a/b)/(c/d) | ≈ 1.4 / 2.5 / 4.3 |
| f (ANOVA) | sd of group means / sd | 0.1 / 0.25 / 0.4 |

The OR row is the d convention pushed through `OR = exp(dπ/√3)`, so read it as approximate. ORs are not comparable across studies with different baseline rates; d and r are.

### Source 4: Statistical significance and the p-value
**URL:** https://en.wikipedia.org/wiki/Statistical_significance
**URL:** https://en.wikipedia.org/wiki/P-value
**URL:** Wasserstein & Lazar (2016), "The ASA Statement on p-Values", *The American Statistician* 70:129–133.

- A result is significant when the p-value is below the threshold α. It says the data are unlikely under H0, not that H1 is likely.
- The ASA's six principles:
  1. P-values can indicate how incompatible the data are with a specified model.
  2. P-values do not measure the probability that the hypothesis is true, or that the data came from chance alone.
  3. Decisions should not rest only on whether p passes a threshold.
  4. Proper inference needs full reporting and transparency.
  5. A p-value does not measure the size of an effect or the importance of a result.
  6. By itself a p-value is not a good measure of evidence for a model or hypothesis.
- p shrinks with n even when the effect is fixed: r = 0.1 (1% of variance) is significant at n = 1,000 (t ≈ 3.2, p ≈ 0.0015).

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="The same gap between two group means, drawn twice. With 8 per group the standard error bars overlap and the result is not significant. With 8000 per group the bars are tiny and miss each other, so the result is significant.">
<text class="h" x="20" y="22">Same gap, two sample sizes</text>
<text class="s m" x="125" y="48" text-anchor="middle">n = 8 per group</text>
<text class="s m" x="355" y="48" text-anchor="middle">n = 8,000 per group</text>
<line class="ln" x1="30" y1="120" x2="220" y2="120"/>
<line class="ln" x1="66" y1="114" x2="66" y2="126"/>
<line class="ln" x1="114" y1="114" x2="114" y2="126"/>
<line class="la" x1="66" y1="120" x2="114" y2="120"/>
<circle class="fa" cx="90" cy="120" r="4"/>
<line class="ln" x1="106" y1="114" x2="106" y2="126"/>
<line class="ln" x1="154" y1="114" x2="154" y2="126"/>
<line class="la" x1="106" y1="120" x2="154" y2="120"/>
<circle class="fa" cx="130" cy="120" r="4"/>
<text class="s m" x="90" y="146" text-anchor="middle">A</text>
<text class="s m" x="130" y="146" text-anchor="middle">B</text>
<line class="ln" x1="260" y1="120" x2="450" y2="120"/>
<line class="ln" x1="316" y1="114" x2="316" y2="126"/>
<line class="ln" x1="324" y1="114" x2="324" y2="126"/>
<line class="la" x1="316" y1="120" x2="324" y2="120"/>
<circle class="fa" cx="320" cy="120" r="4"/>
<line class="ln" x1="356" y1="114" x2="356" y2="126"/>
<line class="ln" x1="364" y1="114" x2="364" y2="126"/>
<line class="la" x1="356" y1="120" x2="364" y2="120"/>
<circle class="fa" cx="360" cy="120" r="4"/>
<text class="s m" x="320" y="146" text-anchor="middle">A</text>
<text class="s m" x="360" y="146" text-anchor="middle">B</text>
<text class="s wa" x="125" y="174" text-anchor="middle">bars overlap → p &gt; 0.05</text>
<text class="s ok" x="355" y="174" text-anchor="middle">bars miss → p &lt; 0.001</text>
<text class="s m" x="240" y="202" text-anchor="middle">the gap is identical; only its standard error changed</text>
</svg>
<figcaption>Significance is the gap measured in standard errors, so more data makes the same gap significant.</figcaption>
</figure>

### Source 5: Multiple comparisons, FWER and FDR
**URL:** https://en.wikipedia.org/wiki/Multiple_comparisons_problem
**URL:** https://en.wikipedia.org/wiki/False_discovery_rate
**URL:** Benjamini & Hochberg (1995), *JRSS B* 57:289–300.

With m tests, let V be the number of false rejections and R the total rejections.

- FWER = P(V ≥ 1): the chance of even one false positive.
- FDR = E[V / max(R, 1)]: the expected share of false positives among the rejected.
- Bonferroni: reject when p ≤ α/m. Boole's inequality gives FWER ≤ α under any dependence.
- Holm (step-down): sort p(1) ≤ … ≤ p(m); reject while p(k) ≤ α/(m + 1 − k). It controls FWER and is uniformly more powerful than Bonferroni.
- Benjamini–Hochberg (step-up): find the largest k with p(k) ≤ (k/m)q, then reject everything up to k. It controls FDR ≤ (m₀/m)q ≤ q under independence or positive dependence.
- Why bother: 100 independent true nulls at α = 0.05 give P(at least one rejection) = 1 − 0.95¹⁰⁰ ≈ 99.4%.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two grids of 100 tests. On the left, each test uses alpha 0.05 and about 5 squares are expected to be false positives. On the right, Bonferroni uses 0.0005 per test, so fewer than one false positive is expected.">
<text class="h" x="20" y="22">100 tests, every null true</text>
<text class="s m" x="98" y="44" text-anchor="middle">per test α = 0.05</text>
<text class="s m" x="348" y="44" text-anchor="middle">Bonferroni α/100 = 0.0005</text>
<rect class="bx" x="20" y="56" width="12" height="12"/>
<rect class="bx" x="36" y="56" width="12" height="12"/>
<rect class="bx" x="52" y="56" width="12" height="12"/>
<rect class="bx" x="68" y="56" width="12" height="12"/>
<rect class="bx" x="84" y="56" width="12" height="12"/>
<rect class="bx" x="100" y="56" width="12" height="12"/>
<rect class="bx" x="116" y="56" width="12" height="12"/>
<rect class="bxw" x="132" y="56" width="12" height="12"/>
<rect class="bx" x="148" y="56" width="12" height="12"/>
<rect class="bx" x="164" y="56" width="12" height="12"/>
<rect class="bx" x="20" y="72" width="12" height="12"/>
<rect class="bx" x="36" y="72" width="12" height="12"/>
<rect class="bx" x="52" y="72" width="12" height="12"/>
<rect class="bx" x="68" y="72" width="12" height="12"/>
<rect class="bx" x="84" y="72" width="12" height="12"/>
<rect class="bx" x="100" y="72" width="12" height="12"/>
<rect class="bx" x="116" y="72" width="12" height="12"/>
<rect class="bx" x="132" y="72" width="12" height="12"/>
<rect class="bx" x="148" y="72" width="12" height="12"/>
<rect class="bx" x="164" y="72" width="12" height="12"/>
<rect class="bx" x="20" y="88" width="12" height="12"/>
<rect class="bx" x="36" y="88" width="12" height="12"/>
<rect class="bx" x="52" y="88" width="12" height="12"/>
<rect class="bxw" x="68" y="88" width="12" height="12"/>
<rect class="bx" x="84" y="88" width="12" height="12"/>
<rect class="bx" x="100" y="88" width="12" height="12"/>
<rect class="bx" x="116" y="88" width="12" height="12"/>
<rect class="bx" x="132" y="88" width="12" height="12"/>
<rect class="bx" x="148" y="88" width="12" height="12"/>
<rect class="bx" x="164" y="88" width="12" height="12"/>
<rect class="bx" x="20" y="104" width="12" height="12"/>
<rect class="bx" x="36" y="104" width="12" height="12"/>
<rect class="bx" x="52" y="104" width="12" height="12"/>
<rect class="bx" x="68" y="104" width="12" height="12"/>
<rect class="bx" x="84" y="104" width="12" height="12"/>
<rect class="bx" x="100" y="104" width="12" height="12"/>
<rect class="bx" x="116" y="104" width="12" height="12"/>
<rect class="bx" x="132" y="104" width="12" height="12"/>
<rect class="bx" x="148" y="104" width="12" height="12"/>
<rect class="bx" x="164" y="104" width="12" height="12"/>
<rect class="bx" x="20" y="120" width="12" height="12"/>
<rect class="bx" x="36" y="120" width="12" height="12"/>
<rect class="bx" x="52" y="120" width="12" height="12"/>
<rect class="bxw" x="68" y="120" width="12" height="12"/>
<rect class="bx" x="84" y="120" width="12" height="12"/>
<rect class="bx" x="100" y="120" width="12" height="12"/>
<rect class="bx" x="116" y="120" width="12" height="12"/>
<rect class="bx" x="132" y="120" width="12" height="12"/>
<rect class="bx" x="148" y="120" width="12" height="12"/>
<rect class="bx" x="164" y="120" width="12" height="12"/>
<rect class="bx" x="20" y="136" width="12" height="12"/>
<rect class="bx" x="36" y="136" width="12" height="12"/>
<rect class="bx" x="52" y="136" width="12" height="12"/>
<rect class="bx" x="68" y="136" width="12" height="12"/>
<rect class="bx" x="84" y="136" width="12" height="12"/>
<rect class="bx" x="100" y="136" width="12" height="12"/>
<rect class="bx" x="116" y="136" width="12" height="12"/>
<rect class="bx" x="132" y="136" width="12" height="12"/>
<rect class="bx" x="148" y="136" width="12" height="12"/>
<rect class="bx" x="164" y="136" width="12" height="12"/>
<rect class="bx" x="20" y="152" width="12" height="12"/>
<rect class="bx" x="36" y="152" width="12" height="12"/>
<rect class="bx" x="52" y="152" width="12" height="12"/>
<rect class="bx" x="68" y="152" width="12" height="12"/>
<rect class="bx" x="84" y="152" width="12" height="12"/>
<rect class="bx" x="100" y="152" width="12" height="12"/>
<rect class="bx" x="116" y="152" width="12" height="12"/>
<rect class="bxw" x="132" y="152" width="12" height="12"/>
<rect class="bx" x="148" y="152" width="12" height="12"/>
<rect class="bx" x="164" y="152" width="12" height="12"/>
<rect class="bx" x="20" y="168" width="12" height="12"/>
<rect class="bx" x="36" y="168" width="12" height="12"/>
<rect class="bx" x="52" y="168" width="12" height="12"/>
<rect class="bx" x="68" y="168" width="12" height="12"/>
<rect class="bx" x="84" y="168" width="12" height="12"/>
<rect class="bx" x="100" y="168" width="12" height="12"/>
<rect class="bx" x="116" y="168" width="12" height="12"/>
<rect class="bx" x="132" y="168" width="12" height="12"/>
<rect class="bx" x="148" y="168" width="12" height="12"/>
<rect class="bx" x="164" y="168" width="12" height="12"/>
<rect class="bx" x="20" y="184" width="12" height="12"/>
<rect class="bx" x="36" y="184" width="12" height="12"/>
<rect class="bx" x="52" y="184" width="12" height="12"/>
<rect class="bx" x="68" y="184" width="12" height="12"/>
<rect class="bx" x="84" y="184" width="12" height="12"/>
<rect class="bx" x="100" y="184" width="12" height="12"/>
<rect class="bx" x="116" y="184" width="12" height="12"/>
<rect class="bx" x="132" y="184" width="12" height="12"/>
<rect class="bx" x="148" y="184" width="12" height="12"/>
<rect class="bx" x="164" y="184" width="12" height="12"/>
<rect class="bx" x="20" y="200" width="12" height="12"/>
<rect class="bx" x="36" y="200" width="12" height="12"/>
<rect class="bx" x="52" y="200" width="12" height="12"/>
<rect class="bx" x="68" y="200" width="12" height="12"/>
<rect class="bx" x="84" y="200" width="12" height="12"/>
<rect class="bx" x="100" y="200" width="12" height="12"/>
<rect class="bx" x="116" y="200" width="12" height="12"/>
<rect class="bx" x="132" y="200" width="12" height="12"/>
<rect class="bx" x="148" y="200" width="12" height="12"/>
<rect class="bx" x="164" y="200" width="12" height="12"/>
<rect class="bx" x="270" y="56" width="12" height="12"/>
<rect class="bx" x="286" y="56" width="12" height="12"/>
<rect class="bx" x="302" y="56" width="12" height="12"/>
<rect class="bx" x="318" y="56" width="12" height="12"/>
<rect class="bx" x="334" y="56" width="12" height="12"/>
<rect class="bx" x="350" y="56" width="12" height="12"/>
<rect class="bx" x="366" y="56" width="12" height="12"/>
<rect class="bx" x="382" y="56" width="12" height="12"/>
<rect class="bx" x="398" y="56" width="12" height="12"/>
<rect class="bx" x="414" y="56" width="12" height="12"/>
<rect class="bx" x="270" y="72" width="12" height="12"/>
<rect class="bx" x="286" y="72" width="12" height="12"/>
<rect class="bx" x="302" y="72" width="12" height="12"/>
<rect class="bx" x="318" y="72" width="12" height="12"/>
<rect class="bx" x="334" y="72" width="12" height="12"/>
<rect class="bx" x="350" y="72" width="12" height="12"/>
<rect class="bx" x="366" y="72" width="12" height="12"/>
<rect class="bx" x="382" y="72" width="12" height="12"/>
<rect class="bx" x="398" y="72" width="12" height="12"/>
<rect class="bx" x="414" y="72" width="12" height="12"/>
<rect class="bx" x="270" y="88" width="12" height="12"/>
<rect class="bx" x="286" y="88" width="12" height="12"/>
<rect class="bx" x="302" y="88" width="12" height="12"/>
<rect class="bx" x="318" y="88" width="12" height="12"/>
<rect class="bx" x="334" y="88" width="12" height="12"/>
<rect class="bx" x="350" y="88" width="12" height="12"/>
<rect class="bx" x="366" y="88" width="12" height="12"/>
<rect class="bx" x="382" y="88" width="12" height="12"/>
<rect class="bx" x="398" y="88" width="12" height="12"/>
<rect class="bx" x="414" y="88" width="12" height="12"/>
<rect class="bx" x="270" y="104" width="12" height="12"/>
<rect class="bx" x="286" y="104" width="12" height="12"/>
<rect class="bx" x="302" y="104" width="12" height="12"/>
<rect class="bx" x="318" y="104" width="12" height="12"/>
<rect class="bx" x="334" y="104" width="12" height="12"/>
<rect class="bx" x="350" y="104" width="12" height="12"/>
<rect class="bx" x="366" y="104" width="12" height="12"/>
<rect class="bx" x="382" y="104" width="12" height="12"/>
<rect class="bx" x="398" y="104" width="12" height="12"/>
<rect class="bx" x="414" y="104" width="12" height="12"/>
<rect class="bx" x="270" y="120" width="12" height="12"/>
<rect class="bx" x="286" y="120" width="12" height="12"/>
<rect class="bx" x="302" y="120" width="12" height="12"/>
<rect class="bx" x="318" y="120" width="12" height="12"/>
<rect class="bx" x="334" y="120" width="12" height="12"/>
<rect class="bx" x="350" y="120" width="12" height="12"/>
<rect class="bx" x="366" y="120" width="12" height="12"/>
<rect class="bx" x="382" y="120" width="12" height="12"/>
<rect class="bx" x="398" y="120" width="12" height="12"/>
<rect class="bx" x="414" y="120" width="12" height="12"/>
<rect class="bx" x="270" y="136" width="12" height="12"/>
<rect class="bx" x="286" y="136" width="12" height="12"/>
<rect class="bx" x="302" y="136" width="12" height="12"/>
<rect class="bx" x="318" y="136" width="12" height="12"/>
<rect class="bx" x="334" y="136" width="12" height="12"/>
<rect class="bx" x="350" y="136" width="12" height="12"/>
<rect class="bx" x="366" y="136" width="12" height="12"/>
<rect class="bx" x="382" y="136" width="12" height="12"/>
<rect class="bx" x="398" y="136" width="12" height="12"/>
<rect class="bx" x="414" y="136" width="12" height="12"/>
<rect class="bx" x="270" y="152" width="12" height="12"/>
<rect class="bx" x="286" y="152" width="12" height="12"/>
<rect class="bx" x="302" y="152" width="12" height="12"/>
<rect class="bx" x="318" y="152" width="12" height="12"/>
<rect class="bx" x="334" y="152" width="12" height="12"/>
<rect class="bx" x="350" y="152" width="12" height="12"/>
<rect class="bx" x="366" y="152" width="12" height="12"/>
<rect class="bx" x="382" y="152" width="12" height="12"/>
<rect class="bx" x="398" y="152" width="12" height="12"/>
<rect class="bx" x="414" y="152" width="12" height="12"/>
<rect class="bx" x="270" y="168" width="12" height="12"/>
<rect class="bx" x="286" y="168" width="12" height="12"/>
<rect class="bx" x="302" y="168" width="12" height="12"/>
<rect class="bx" x="318" y="168" width="12" height="12"/>
<rect class="bx" x="334" y="168" width="12" height="12"/>
<rect class="bx" x="350" y="168" width="12" height="12"/>
<rect class="bx" x="366" y="168" width="12" height="12"/>
<rect class="bx" x="382" y="168" width="12" height="12"/>
<rect class="bx" x="398" y="168" width="12" height="12"/>
<rect class="bx" x="414" y="168" width="12" height="12"/>
<rect class="bx" x="270" y="184" width="12" height="12"/>
<rect class="bx" x="286" y="184" width="12" height="12"/>
<rect class="bx" x="302" y="184" width="12" height="12"/>
<rect class="bx" x="318" y="184" width="12" height="12"/>
<rect class="bx" x="334" y="184" width="12" height="12"/>
<rect class="bx" x="350" y="184" width="12" height="12"/>
<rect class="bx" x="366" y="184" width="12" height="12"/>
<rect class="bx" x="382" y="184" width="12" height="12"/>
<rect class="bx" x="398" y="184" width="12" height="12"/>
<rect class="bx" x="414" y="184" width="12" height="12"/>
<rect class="bx" x="270" y="200" width="12" height="12"/>
<rect class="bx" x="286" y="200" width="12" height="12"/>
<rect class="bx" x="302" y="200" width="12" height="12"/>
<rect class="bx" x="318" y="200" width="12" height="12"/>
<rect class="bx" x="334" y="200" width="12" height="12"/>
<rect class="bx" x="350" y="200" width="12" height="12"/>
<rect class="bx" x="366" y="200" width="12" height="12"/>
<rect class="bx" x="382" y="200" width="12" height="12"/>
<rect class="bx" x="398" y="200" width="12" height="12"/>
<rect class="bx" x="414" y="200" width="12" height="12"/>
<text class="s wa" x="98" y="230" text-anchor="middle">≈ 5 expected</text>
<text class="s ok" x="348" y="230" text-anchor="middle">≈ 0.05 expected</text>
<text class="s m" x="20" y="252">BH at q = 0.05: among the rejected, ≤ 5% expected false.</text>
</svg>
<figcaption>Bonferroni divides α by the number of tests, so the expected count of false positives falls from 5 to 0.05; BH instead caps the share among rejections.</figcaption>
</figure>

| method | threshold for the k-th smallest p | controls | assumption |
|---|---|---|---|
| Bonferroni | α/m | FWER | any dependence |
| Holm | α/(m + 1 − k) | FWER | any dependence |
| BH | (k/m)q | FDR | independence or PRDS |

### Source 6: Practical vs statistical significance
**URL:** https://en.wikipedia.org/wiki/Statistical_significance
**URL:** Gelman & Carlin (2014), "Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors", *Perspectives on Psychological Science* 9:641–651.
**URL:** Ioannidis (2005), "Why Most Published Research Findings Are False", *PLOS Medicine* 2:e124.
**URL:** Open Science Collaboration (2015), *Science* 349:aac4716.

- ASA principle 5 already says it: significant is not important. A product or policy decision needs the effect size and its cost, not just p below 0.05.
- Type S error: among significant results, the sign is wrong. Type M error: the magnitude is exaggerated. Both are worst when power is low, because only the luckiest estimates clear the gate.
- This is the winner's curse: selecting on significance selects on noise that happened to point the same way.
- Ioannidis: the positive predictive value is `R(1−β)/(R(1−β) + α)`, with R the prior odds of a true association. With R = 0.1, α = 0.05 and power 0.8, PPV = 0.08/0.13 ≈ 62%: about 4 in 10 "significant" findings would be false. Lower R or lower power makes it worse.
- Replication is the check: the Open Science Collaboration repeated 100 psychology studies. 97 were significant the first time, 36% of the replications were, and the mean replicated effect was about half the original.

In ML the same trap appears when you tune 200 configurations on one validation set and report the best: the winner's score is optimistic. Keep a test set you never looked at.

## What to do

1. Before the run: pick the smallest effect you care about (SESOI), then size n for 80–90% power at that effect.
2. Report the estimate and its confidence interval, not just p.
3. Many tests: pre-register, use Holm or Bonferroni for confirmatory claims, BH for screening, and replicate before believing.
4. Ask two questions separately: is it real (p, CI) and does it matter (effect size vs cost).

## Takeaways

- power = 1 − β = P(reject H0 | H1 true). Four levers: effect size, n, noise, α.
- Sample size and MDE are the same formula read in two directions: `n = 2(z₁₋α/₂ + z₁₋β)²/d²` and `δ = (z₁₋α/₂ + z₁₋β)σ√(2/n)`.
- Effect size makes studies comparable: d for means, r for correlation, h for proportions, OR for odds.
- Testing m things multiplies false positives; Bonferroni and Holm cap the family-wise rate, BH caps the false discovery rate.
- Significant results from low-power studies are biased upward; significance answers "is it real", not "does it matter".

## Sources

- Power (statistics): https://en.wikipedia.org/wiki/Power_(statistics)
- Sample size determination: https://en.wikipedia.org/wiki/Sample_size_determination
- Evan Miller, sample size calculator: https://www.evanmiller.org/ab-testing/sample-size.html
- Effect size: https://en.wikipedia.org/wiki/Effect_size
- Statistical significance: https://en.wikipedia.org/wiki/Statistical_significance
- p-value: https://en.wikipedia.org/wiki/P-value
- Multiple comparisons problem: https://en.wikipedia.org/wiki/Multiple_comparisons_problem
- False discovery rate: https://en.wikipedia.org/wiki/False_discovery_rate
- Cohen, J. (1992). A power primer. *Psychological Bulletin*, 112(1), 155–159.
- Chinn, S. (2000). A simple method for converting an odds ratio to effect size for use in meta-analysis. *Statistics in Medicine*, 19(22), 3127–3131.
- Wasserstein, R. L., & Lazar, N. A. (2016). The ASA statement on p-values. *The American Statistician*, 70(2), 129–133.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS B*, 57(1), 289–300.
- Gelman, A., & Carlin, J. (2014). Beyond power calculations. *Perspectives on Psychological Science*, 9(6), 641–651.
- Ioannidis, J. P. A. (2005). Why most published research findings are false. *PLOS Medicine*, 2(8), e124.
- Open Science Collaboration (2015). Estimating the reproducibility of psychological science. *Science*, 349, aac4716.
