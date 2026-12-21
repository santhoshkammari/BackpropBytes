# 109 — Hypothesis testing

**Part:** 03 Mathematical Foundations > Statistical Inference & Experimentation > Hypothesis testing
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What a statistical test is

A statistical test is a rule that turns data into a yes/no decision about a claim. NIST states it plainly: a test "provides a mechanism for making quantitative decisions about a process or processes", and its intent is to decide whether there is enough evidence to reject a conjecture about that process (https://www.itl.nist.gov/div898/handbook/prc/section1/prc13.htm).

The conjecture is the **null hypothesis** `H0`. A classic NIST example: photomasks must have mean linewidth 500 µm, so `H0: μ = 500`; a photomask whose mean is far from 500 gets flagged (https://www.itl.nist.gov/div898/handbook/prc/section1/prc13.htm).

Every test has the same five parts:

1. **`H0` and `H1`** - the claim under test and the alternative.
2. **A test statistic** - one number computed from the sample (a t value, a z value, a chi-square...).
3. **Its sampling distribution under `H0`** - what that number would look like if `H0` were true.
4. **A significance level `α`** - the risk of a false alarm we accept, fixed before looking.
5. **A decision** - reject `H0` if the statistic lands in the critical region, equivalently if the p-value is `≤ α`.

NIST groups these classic methods under "confirmatory statistics", alongside interval estimation: an interval estimate and a hypothesis test are two views of the same computation (https://www.itl.nist.gov/div898/handbook/eda/section3/eda35.htm).

## The two hypotheses

- **`H0`, the null hypothesis.** The default, "no effect", "no difference", or a specific value. It is usually written with an equality (`μ = 50`, `p_A = p_B`) because the sampling distribution must be computable when it is true.
- **`H1`, the alternative hypothesis.** What you would conclude if `H0` is rejected: `μ ≠ 50` (two-sided), `μ > 50` or `μ < 50` (one-sided).

Two habits matter:

- **Never "accept" `H0`.** The test only says the data are not surprising enough under `H0`. NIST: not rejecting "may be a good result if we want to continue to act as if we 'believe' the null hypothesis is true", or a disappointing one meaning we lack data to prove anything (https://www.itl.nist.gov/div898/handbook/prc/section1/prc13.htm).
- **`H0` is usually the boring world.** The test is built to be skeptical of it, the way a court presumes innocence.

## Test statistic and sampling distribution

A **statistic** is any number computed from the sample (mean, proportion, difference of means). Its distribution across all possible samples, when `H0` holds, is the **sampling distribution**. Every test is "put the observed statistic on that distribution and see how far out it is".

| Question | Statistic | Distribution under `H0` |
| --- | --- | --- |
| Mean, σ known | `z = (x̄ − μ0) / (σ/√n)` | standard normal |
| Mean, σ estimated | `t = (x̄ − μ0) / (s/√n)` | t, `df = n − 1` |
| Two proportions | `z = (p̂1 − p̂2) / SE_pooled` | approx. standard normal |
| Variance, counts | `F`, `χ²` | `F`, `χ²` |

The t statistic replaces the unknown `σ` with the sample standard deviation `s`, so it is noisier than z; the t distribution has thicker tails, and it approaches the normal as `df` grows (https://en.wikipedia.org/wiki/Student%27s_t-test).

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Two bell curves of the test statistic: one if the null hypothesis is true, centered left, and one if a real effect exists, centered right. A dashed critical value sits between them. The area to its right under the null curve is alpha, 0.05. The area to its left under the alternative curve is beta, about 0.14, so power is about 0.86.">
<text class="h" x="20" y="22">Same test, two worlds</text>
<path class="fa" fill-opacity="0.45" d="M240.5,220.0 L240.5,210.2 L243.5,211.1 L246.5,211.9 L249.5,212.6 L252.5,213.3 L255.5,214.0 L258.5,214.6 L261.5,215.1 L264.5,215.7 L267.5,216.1 L270.5,216.6 L273.5,216.9 L276.5,217.3 L279.5,217.6 L282.5,217.9 L285.5,218.2 L288.5,218.4 L291.5,218.6 L294.5,218.8 L297.5,219.0 L300.5,219.1 L303.5,219.2 L306.5,219.3 L309.5,219.4 L312.5,219.5 L315.5,219.6 L318.5,219.7 L321.5,219.7 L324.5,219.8 L327.5,219.8 L330.5,219.8 L333.5,219.9 L336.5,219.9 L339.5,219.9 L342.5,219.9 L345.5,219.9 L348.5,219.9 L351.5,220.0 L354.5,220.0 L357.5,220.0 L360.5,220.0 L363.5,220.0 L366.5,220.0 L369.5,220.0 L372.5,220.0 L375.5,220.0 L378.5,220.0 L381.5,220.0 L384.5,220.0 L387.5,220.0 L390.5,220.0 L393.5,220.0 L396.5,220.0 L399.5,220.0 L402.5,220.0 L405.5,220.0 L408.5,220.0 L411.5,220.0 L414.5,220.0 L417.5,220.0 L420.5,220.0 L423.5,220.0 L426.5,220.0 L429.5,220.0 L432.5,220.0 L435.5,220.0 L438.5,220.0 L441.5,220.0 L444.5,220.0 L447.5,220.0 L450.5,220.0 L453.5,220.0 L456.5,220.0 L459.5,220.0 L460.0,220.0 Z"/>
<path class="fo" fill-opacity="0.45" d="M20.0,220.0 L20.0,220.0 L23.0,220.0 L26.0,220.0 L29.0,220.0 L32.0,220.0 L35.0,220.0 L38.0,220.0 L41.0,220.0 L44.0,220.0 L47.0,220.0 L50.0,220.0 L53.0,220.0 L56.0,220.0 L59.0,220.0 L62.0,220.0 L65.0,220.0 L68.0,220.0 L71.0,220.0 L74.0,220.0 L77.0,220.0 L80.0,220.0 L83.0,220.0 L86.0,220.0 L89.0,220.0 L92.0,220.0 L95.0,220.0 L98.0,220.0 L101.0,219.9 L104.0,219.9 L107.0,219.9 L110.0,219.9 L113.0,219.9 L116.0,219.9 L119.0,219.8 L122.0,219.8 L125.0,219.8 L128.0,219.7 L131.0,219.7 L134.0,219.6 L137.0,219.5 L140.0,219.4 L143.0,219.4 L146.0,219.2 L149.0,219.1 L152.0,219.0 L155.0,218.8 L158.0,218.6 L161.0,218.4 L164.0,218.2 L167.0,218.0 L170.0,217.7 L173.0,217.4 L176.0,217.0 L179.0,216.6 L182.0,216.2 L185.0,215.7 L188.0,215.2 L191.0,214.7 L194.0,214.1 L197.0,213.4 L200.0,212.7 L203.0,212.0 L206.0,211.2 L209.0,210.4 L212.0,209.5 L215.0,208.5 L218.0,207.5 L221.0,206.5 L224.0,205.4 L227.0,204.3 L230.0,203.1 L233.0,202.0 L236.0,200.7 L239.0,199.5 L240.5,220.0 Z"/>
<path class="la" d="M20.0,217.7 L23.0,217.4 L26.0,217.0 L29.0,216.6 L32.0,216.2 L35.0,215.7 L38.0,215.2 L41.0,214.7 L44.0,214.1 L47.0,213.4 L50.0,212.7 L53.0,212.0 L56.0,211.2 L59.0,210.4 L62.0,209.5 L65.0,208.5 L68.0,207.5 L71.0,206.5 L74.0,205.4 L77.0,204.3 L80.0,203.1 L83.0,202.0 L86.0,200.7 L89.0,199.5 L92.0,198.3 L95.0,197.0 L98.0,195.8 L101.0,194.5 L104.0,193.3 L107.0,192.1 L110.0,190.9 L113.0,189.8 L116.0,188.7 L119.0,187.7 L122.0,186.7 L125.0,185.8 L128.0,185.0 L131.0,184.3 L134.0,183.7 L137.0,183.1 L140.0,182.7 L143.0,182.4 L146.0,182.2 L149.0,182.1 L152.0,182.1 L155.0,182.3 L158.0,182.5 L161.0,182.9 L164.0,183.3 L167.0,183.9 L170.0,184.5 L173.0,185.3 L176.0,186.1 L179.0,187.0 L182.0,188.0 L185.0,189.0 L188.0,190.1 L191.0,191.3 L194.0,192.5 L197.0,193.7 L200.0,194.9 L203.0,196.2 L206.0,197.4 L209.0,198.7 L212.0,199.9 L215.0,201.1 L218.0,202.4 L221.0,203.5 L224.0,204.7 L227.0,205.8 L230.0,206.8 L233.0,207.9 L236.0,208.8 L239.0,209.8 L242.0,210.6 L245.0,211.5 L248.0,212.3 L251.0,213.0 L254.0,213.7 L257.0,214.3 L260.0,214.9 L263.0,215.4 L266.0,215.9 L269.0,216.4 L272.0,216.8 L275.0,217.1 L278.0,217.5 L281.0,217.8 L284.0,218.1 L287.0,218.3 L290.0,218.5 L293.0,218.7 L296.0,218.9 L299.0,219.0 L302.0,219.2 L305.0,219.3 L308.0,219.4 L311.0,219.5 L314.0,219.6 L317.0,219.6 L320.0,219.7 L323.0,219.7 L326.0,219.8 L329.0,219.8 L332.0,219.8 L335.0,219.9 L338.0,219.9 L341.0,219.9 L344.0,219.9 L347.0,219.9 L350.0,219.9 L353.0,220.0 L356.0,220.0 L359.0,220.0 L362.0,220.0 L365.0,220.0 L368.0,220.0 L371.0,220.0 L374.0,220.0 L377.0,220.0 L380.0,220.0 L383.0,220.0 L386.0,220.0 L389.0,220.0 L392.0,220.0 L395.0,220.0 L398.0,220.0 L401.0,220.0 L404.0,220.0 L407.0,220.0 L410.0,220.0 L413.0,220.0 L416.0,220.0 L419.0,220.0 L422.0,220.0 L425.0,220.0 L428.0,220.0 L431.0,220.0 L434.0,220.0 L437.0,220.0 L440.0,220.0 L443.0,220.0 L446.0,220.0 L449.0,220.0 L452.0,220.0 L455.0,220.0 L458.0,220.0"/>
<path class="lo" d="M20.0,220.0 L23.0,220.0 L26.0,220.0 L29.0,220.0 L32.0,220.0 L35.0,220.0 L38.0,220.0 L41.0,220.0 L44.0,220.0 L47.0,220.0 L50.0,220.0 L53.0,220.0 L56.0,220.0 L59.0,220.0 L62.0,220.0 L65.0,220.0 L68.0,220.0 L71.0,220.0 L74.0,220.0 L77.0,220.0 L80.0,220.0 L83.0,220.0 L86.0,220.0 L89.0,220.0 L92.0,220.0 L95.0,220.0 L98.0,220.0 L101.0,219.9 L104.0,219.9 L107.0,219.9 L110.0,219.9 L113.0,219.9 L116.0,219.9 L119.0,219.8 L122.0,219.8 L125.0,219.8 L128.0,219.7 L131.0,219.7 L134.0,219.6 L137.0,219.5 L140.0,219.4 L143.0,219.4 L146.0,219.2 L149.0,219.1 L152.0,219.0 L155.0,218.8 L158.0,218.6 L161.0,218.4 L164.0,218.2 L167.0,218.0 L170.0,217.7 L173.0,217.4 L176.0,217.0 L179.0,216.6 L182.0,216.2 L185.0,215.7 L188.0,215.2 L191.0,214.7 L194.0,214.1 L197.0,213.4 L200.0,212.7 L203.0,212.0 L206.0,211.2 L209.0,210.4 L212.0,209.5 L215.0,208.5 L218.0,207.5 L221.0,206.5 L224.0,205.4 L227.0,204.3 L230.0,203.1 L233.0,202.0 L236.0,200.7 L239.0,199.5 L242.0,198.3 L245.0,197.0 L248.0,195.8 L251.0,194.5 L254.0,193.3 L257.0,192.1 L260.0,190.9 L263.0,189.8 L266.0,188.7 L269.0,187.7 L272.0,186.7 L275.0,185.8 L278.0,185.0 L281.0,184.3 L284.0,183.7 L287.0,183.1 L290.0,182.7 L293.0,182.4 L296.0,182.2 L299.0,182.1 L302.0,182.1 L305.0,182.3 L308.0,182.5 L311.0,182.9 L314.0,183.3 L317.0,183.9 L320.0,184.5 L323.0,185.3 L326.0,186.1 L329.0,187.0 L332.0,188.0 L335.0,189.0 L338.0,190.1 L341.0,191.3 L344.0,192.5 L347.0,193.7 L350.0,194.9 L353.0,196.2 L356.0,197.4 L359.0,198.7 L362.0,199.9 L365.0,201.1 L368.0,202.4 L371.0,203.5 L374.0,204.7 L377.0,205.8 L380.0,206.8 L383.0,207.9 L386.0,208.8 L389.0,209.8 L392.0,210.6 L395.0,211.5 L398.0,212.3 L401.0,213.0 L404.0,213.7 L407.0,214.3 L410.0,214.9 L413.0,215.4 L416.0,215.9 L419.0,216.4 L422.0,216.8 L425.0,217.1 L428.0,217.5 L431.0,217.8 L434.0,218.1 L437.0,218.3 L440.0,218.5 L443.0,218.7 L446.0,218.9 L449.0,219.0 L452.0,219.2 L455.0,219.3 L458.0,219.4"/>
<path class="ln dash" d="M240.5,110 V220"/>
<text class="s m" x="240.5" y="102" text-anchor="middle">critical value c</text>
<text class="s ac" x="70" y="62">H0: no effect</text>
<text class="s ok" x="345" y="62">H1: real effect</text>
<text class="s ac" x="360" y="180">α = 0.05</text>
<text class="s ok" x="112" y="207">β ≈ 0.14</text>
<path class="ln" d="M20,220 H460"/>
<path class="lw" d="M240.5,220 H460"/>
<text class="s m" x="460" y="240" text-anchor="end">test statistic →</text>
<text class="s ok" x="235" y="266">power = 1 − β ≈ 0.86</text>
</svg>
<figcaption>The critical value splits the axis. α is the tail of H0 past it; β is the part of H1 before it; power is the rest of H1.</figcaption>
</figure>

The picture shows why the whole design works: `H0` and `H1` are two possible worlds for the same statistic. The critical value splits the axis. The tail of `H0` past it is `α`; the part of `H1` before it is `β`; the rest of `H1` is power.

## Significance level and the critical region

- **`α`, the significance level**, is the probability of rejecting `H0` when it is true: `P(reject | H0)`. It is chosen *before* the test, conventionally 0.05, sometimes 0.01 or 0.10.
- The **critical region** is the set of statistic values that lead to rejection. Its boundary is the **critical value** `c`, e.g. `c = 1.96` for a two-sided z-test at `α = 0.05`.
- The two decision rules are identical for a fixed test: `reject ⇔ statistic ∈ critical region ⇔ p ≤ α`.

The level is a budget, not a result. Lowering `α` makes the test more conservative (fewer false alarms) and, with a fixed sample size, less powerful (more misses).

## Type I and Type II errors

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A two by two table of test outcomes. If the null hypothesis is true and we fail to reject it, that is correct, probability 1 minus alpha. If it is true and we reject it, that is a Type I error, probability alpha. If it is false and we fail to reject it, that is a Type II error, probability beta. If it is false and we reject it, that is power, 1 minus beta.">
<text class="h" x="205" y="26" text-anchor="middle">H0 is true</text>
<text class="h" x="355" y="26" text-anchor="middle">H0 is false</text>
<text class="s m" x="65" y="78" text-anchor="middle">fail to</text>
<text class="s m" x="65" y="94" text-anchor="middle">reject H0</text>
<text class="s m" x="65" y="158" text-anchor="middle">reject H0</text>
<rect class="bxo" x="130" y="42" width="150" height="72" rx="4"/>
<text class="s" x="205" y="72" text-anchor="middle">correct</text>
<text class="s mono ok" x="205" y="94" text-anchor="middle">1 − α</text>
<rect class="bxw" x="280" y="42" width="150" height="72" rx="4"/>
<text class="s" x="355" y="72" text-anchor="middle">Type II error</text>
<text class="s mono wa" x="355" y="94" text-anchor="middle">β  (miss)</text>
<rect class="bxw" x="130" y="114" width="150" height="72" rx="4"/>
<text class="s" x="205" y="144" text-anchor="middle">Type I error</text>
<text class="s mono wa" x="205" y="166" text-anchor="middle">α  (false alarm)</text>
<rect class="bxo" x="280" y="114" width="150" height="72" rx="4"/>
<text class="s" x="355" y="144" text-anchor="middle">power</text>
<text class="s mono ok" x="355" y="166" text-anchor="middle">1 − β  (detect)</text>
<text class="s m" x="20" y="226">Lower α means fewer false alarms but more misses, unless n grows.</text>
</svg>
<figcaption>Two ways to be right and two ways to be wrong: α is the false-alarm rate, β the miss rate, and power is 1 − β.</figcaption>
</figure>

| Reality \ Decision | Fail to reject `H0` | Reject `H0` |
| --- | --- | --- |
| `H0` true | correct, `1 − α` | **Type I error**, `α` (false positive) |
| `H0` false | **Type II error**, `β` (false negative) | correct, **power** `1 − β` |

- `α = P(Type I)` is set by you.
- `β = P(Type II)` depends on `α`, the sample size, the noise, and how big the real effect is.
- **Power** `1 − β` is the chance of detecting an effect that is really there.

Everyday aliases: a fire alarm that rings with no fire is Type I; one that stays silent during a fire is Type II. A spam filter that blocks a real email is Type I (from the user's view); one that lets spam through is Type II.

For a fixed `n` and effect, shrinking `α` grows `β`. You escape the trade-off only with more data (or a bigger effect). With `n = 25`, `σ = 6.1`, `α = 0.05` (two-sided), the power is only 0.12 against a true mean of 51, 0.35 against 52, and 0.66 against 53; reaching 80% power against a shift of 2 needs `n ≈ 75`. A small study that finds nothing is often just a small study.

**Multiple tests inflate `α`.** Twenty independent tests at `α = 0.05` give `P(at least one false positive) = 1 − 0.95²⁰ ≈ 0.64`, not 0.05. That is why A/B dashboards with many metrics need a correction (Bonferroni divides `α` by the number of tests) or a pre-registered primary metric.

## p-values

The **p-value** is the probability, computed assuming `H0` is true, of a test statistic at least as extreme as the one observed (https://en.wikipedia.org/wiki/P-value). "At least as extreme" is judged in the direction(s) of `H1`:

- two-sided: `p = 2 · P(T ≥ |t_obs|)`
- one-sided (`>`): `p = P(T ≥ t_obs)`

Facts that follow from the definition:

- **`p` is uniform under `H0`.** So `p ≤ 0.05` happens exactly 5% of the time when `H0` is true - that is where `α` comes from.
- **`p` is not `P(H0 | data)`.** It is `P(data this extreme | H0)`. The prior on `H0` is not in the formula, so the same p-value can be strong or weak evidence depending on what `H0` and `H1` were.
- **`p` is not the probability the result is "due to chance",** and it does not measure the size of the effect. A tiny effect with huge `n` can give a tiny p; a big effect with small `n` can give a large one.
- **`p` is a data-dependent number.** Reporting only `p < 0.05` throws away the effect size and the uncertainty.

The ASA's statement on p-values makes similar points (six principles: p-values can indicate incompatibility with a model, do not measure evidence for `H0` or the size of an effect, and should be reported with context and effect sizes). The PDF was not reachable from this machine, so it is cited from memory of its principles, not quoted.

## One- versus two-tailed tests

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Two normal curves. In the two-tailed test the rejection region is split into two tails, each 0.025, beyond minus and plus 1.96. In the one-tailed test the whole rejection region, 0.05, is in the right tail beyond 1.645.">
<text class="h" x="20" y="22">Two-tailed: α split in both tails</text>
<path class="fa" fill-opacity="0.45" d="M20.0,120.0 L20.0,120.0 L23.0,120.0 L26.0,119.9 L29.0,119.9 L32.0,119.9 L35.0,119.9 L38.0,119.9 L41.0,119.9 L44.0,119.9 L47.0,119.8 L50.0,119.8 L53.0,119.8 L56.0,119.7 L59.0,119.7 L62.0,119.6 L65.0,119.6 L68.0,119.5 L71.0,119.4 L74.0,119.3 L77.0,119.2 L80.0,119.1 L83.0,119.0 L86.0,118.8 L89.0,118.7 L92.0,118.5 L95.0,118.3 L98.0,118.1 L101.0,117.9 L104.0,117.6 L107.0,117.3 L110.0,117.0 L113.0,116.7 L116.0,116.3 L119.0,115.9 L122.0,115.5 L122.4,120.0 Z"/>
<path class="fa" fill-opacity="0.45" d="M357.6,120.0 L357.6,115.4 L360.6,115.9 L363.6,116.3 L366.6,116.6 L369.6,117.0 L372.6,117.3 L375.6,117.6 L378.6,117.8 L381.6,118.1 L384.6,118.3 L387.6,118.5 L390.6,118.7 L393.6,118.8 L396.6,119.0 L399.6,119.1 L402.6,119.2 L405.6,119.3 L408.6,119.4 L411.6,119.5 L414.6,119.5 L417.6,119.6 L420.6,119.7 L423.6,119.7 L426.6,119.8 L429.6,119.8 L432.6,119.8 L435.6,119.8 L438.6,119.9 L441.6,119.9 L444.6,119.9 L447.6,119.9 L450.6,119.9 L453.6,119.9 L456.6,120.0 L459.6,120.0 L460.0,120.0 Z"/>
<path class="la" d="M20.0,120.0 L23.0,120.0 L26.0,119.9 L29.0,119.9 L32.0,119.9 L35.0,119.9 L38.0,119.9 L41.0,119.9 L44.0,119.9 L47.0,119.8 L50.0,119.8 L53.0,119.8 L56.0,119.7 L59.0,119.7 L62.0,119.6 L65.0,119.6 L68.0,119.5 L71.0,119.4 L74.0,119.3 L77.0,119.2 L80.0,119.1 L83.0,119.0 L86.0,118.8 L89.0,118.7 L92.0,118.5 L95.0,118.3 L98.0,118.1 L101.0,117.9 L104.0,117.6 L107.0,117.3 L110.0,117.0 L113.0,116.7 L116.0,116.3 L119.0,115.9 L122.0,115.5 L125.0,115.0 L128.0,114.6 L131.0,114.0 L134.0,113.5 L137.0,112.9 L140.0,112.2 L143.0,111.6 L146.0,110.9 L149.0,110.1 L152.0,109.4 L155.0,108.6 L158.0,107.8 L161.0,106.9 L164.0,106.0 L167.0,105.2 L170.0,104.2 L173.0,103.3 L176.0,102.4 L179.0,101.4 L182.0,100.5 L185.0,99.6 L188.0,98.6 L191.0,97.7 L194.0,96.8 L197.0,95.9 L200.0,95.1 L203.0,94.3 L206.0,93.5 L209.0,92.8 L212.0,92.1 L215.0,91.5 L218.0,90.9 L221.0,90.4 L224.0,90.0 L227.0,89.6 L230.0,89.3 L233.0,89.1 L236.0,89.0 L239.0,88.9 L242.0,88.9 L245.0,89.0 L248.0,89.2 L251.0,89.4 L254.0,89.7 L257.0,90.1 L260.0,90.6 L263.0,91.1 L266.0,91.7 L269.0,92.3 L272.0,93.0 L275.0,93.8 L278.0,94.5 L281.0,95.4 L284.0,96.2 L287.0,97.1 L290.0,98.0 L293.0,98.9 L296.0,99.9 L299.0,100.8 L302.0,101.8 L305.0,102.7 L308.0,103.6 L311.0,104.5 L314.0,105.5 L317.0,106.3 L320.0,107.2 L323.0,108.0 L326.0,108.9 L329.0,109.6 L332.0,110.4 L335.0,111.1 L338.0,111.8 L341.0,112.5 L344.0,113.1 L347.0,113.7 L350.0,114.2 L353.0,114.7 L356.0,115.2 L359.0,115.6 L362.0,116.1 L365.0,116.4 L368.0,116.8 L371.0,117.1 L374.0,117.4 L377.0,117.7 L380.0,118.0 L383.0,118.2 L386.0,118.4 L389.0,118.6 L392.0,118.7 L395.0,118.9 L398.0,119.0 L401.0,119.1 L404.0,119.3 L407.0,119.4 L410.0,119.4 L413.0,119.5 L416.0,119.6 L419.0,119.6 L422.0,119.7 L425.0,119.7 L428.0,119.8 L431.0,119.8 L434.0,119.8 L437.0,119.9 L440.0,119.9 L443.0,119.9 L446.0,119.9 L449.0,119.9 L452.0,119.9 L455.0,119.9 L458.0,120.0"/>
<path class="lw" d="M20.0,120 H122.4"/>
<path class="lw" d="M357.6,120 H460.0"/>
<text class="s wa" x="75" y="108" text-anchor="middle">2.5%</text>
<text class="s wa" x="405" y="108" text-anchor="middle">2.5%</text>
<path class="ln dash" d="M122.4,38.0 V120"/>
<path class="ln dash" d="M357.6,38.0 V120"/>
<path class="ln" d="M20,120 H460"/>
<text class="s m" x="240" y="138" text-anchor="middle">0</text>
<text class="s m" x="122.4" y="138" text-anchor="middle">−1.96</text>
<text class="s m" x="357.6" y="138" text-anchor="middle">1.96</text>
<text class="h" x="20" y="186">One-tailed: all α in one tail</text>
<path class="fa" fill-opacity="0.45" d="M338.7,290.0 L338.7,282.0 L341.7,282.6 L344.7,283.2 L347.7,283.8 L350.7,284.3 L353.7,284.8 L356.7,285.3 L359.7,285.7 L362.7,286.2 L365.7,286.5 L368.7,286.9 L371.7,287.2 L374.7,287.5 L377.7,287.8 L380.7,288.0 L383.7,288.2 L386.7,288.4 L389.7,288.6 L392.7,288.8 L395.7,288.9 L398.7,289.1 L401.7,289.2 L404.7,289.3 L407.7,289.4 L410.7,289.5 L413.7,289.5 L416.7,289.6 L419.7,289.6 L422.7,289.7 L425.7,289.7 L428.7,289.8 L431.7,289.8 L434.7,289.8 L437.7,289.9 L440.7,289.9 L443.7,289.9 L446.7,289.9 L449.7,289.9 L452.7,289.9 L455.7,290.0 L458.7,290.0 L460.0,290.0 Z"/>
<path class="la" d="M20.0,290.0 L23.0,290.0 L26.0,289.9 L29.0,289.9 L32.0,289.9 L35.0,289.9 L38.0,289.9 L41.0,289.9 L44.0,289.9 L47.0,289.8 L50.0,289.8 L53.0,289.8 L56.0,289.7 L59.0,289.7 L62.0,289.6 L65.0,289.6 L68.0,289.5 L71.0,289.4 L74.0,289.3 L77.0,289.2 L80.0,289.1 L83.0,289.0 L86.0,288.8 L89.0,288.7 L92.0,288.5 L95.0,288.3 L98.0,288.1 L101.0,287.9 L104.0,287.6 L107.0,287.3 L110.0,287.0 L113.0,286.7 L116.0,286.3 L119.0,285.9 L122.0,285.5 L125.0,285.0 L128.0,284.6 L131.0,284.0 L134.0,283.5 L137.0,282.9 L140.0,282.2 L143.0,281.6 L146.0,280.9 L149.0,280.1 L152.0,279.4 L155.0,278.6 L158.0,277.8 L161.0,276.9 L164.0,276.0 L167.0,275.2 L170.0,274.2 L173.0,273.3 L176.0,272.4 L179.0,271.4 L182.0,270.5 L185.0,269.6 L188.0,268.6 L191.0,267.7 L194.0,266.8 L197.0,265.9 L200.0,265.1 L203.0,264.3 L206.0,263.5 L209.0,262.8 L212.0,262.1 L215.0,261.5 L218.0,260.9 L221.0,260.4 L224.0,260.0 L227.0,259.6 L230.0,259.3 L233.0,259.1 L236.0,259.0 L239.0,258.9 L242.0,258.9 L245.0,259.0 L248.0,259.2 L251.0,259.4 L254.0,259.7 L257.0,260.1 L260.0,260.6 L263.0,261.1 L266.0,261.7 L269.0,262.3 L272.0,263.0 L275.0,263.8 L278.0,264.5 L281.0,265.4 L284.0,266.2 L287.0,267.1 L290.0,268.0 L293.0,268.9 L296.0,269.9 L299.0,270.8 L302.0,271.8 L305.0,272.7 L308.0,273.6 L311.0,274.5 L314.0,275.5 L317.0,276.3 L320.0,277.2 L323.0,278.0 L326.0,278.9 L329.0,279.6 L332.0,280.4 L335.0,281.1 L338.0,281.8 L341.0,282.5 L344.0,283.1 L347.0,283.7 L350.0,284.2 L353.0,284.7 L356.0,285.2 L359.0,285.6 L362.0,286.1 L365.0,286.4 L368.0,286.8 L371.0,287.1 L374.0,287.4 L377.0,287.7 L380.0,288.0 L383.0,288.2 L386.0,288.4 L389.0,288.6 L392.0,288.7 L395.0,288.9 L398.0,289.0 L401.0,289.1 L404.0,289.3 L407.0,289.4 L410.0,289.4 L413.0,289.5 L416.0,289.6 L419.0,289.6 L422.0,289.7 L425.0,289.7 L428.0,289.8 L431.0,289.8 L434.0,289.8 L437.0,289.9 L440.0,289.9 L443.0,289.9 L446.0,289.9 L449.0,289.9 L452.0,289.9 L455.0,289.9 L458.0,290.0"/>
<path class="lw" d="M338.7,290 H460.0"/>
<text class="s wa" x="400" y="278" text-anchor="middle">5%</text>
<path class="ln dash" d="M338.7,208.0 V290"/>
<path class="ln" d="M20,290 H460"/>
<text class="s m" x="240" y="308" text-anchor="middle">0</text>
<text class="s m" x="338.7" y="308" text-anchor="middle">1.645</text>
<text class="s m" x="20" y="338">Same α = 0.05, different critical values.</text>
</svg>
<figcaption>A one-tailed test puts all of α in the direction you predicted, so its cutoff (1.645) is easier to pass than the two-tailed cutoff (1.96).</figcaption>
</figure>

- **Two-tailed** (`H1: μ ≠ μ0`): `α` is split, `α/2` per tail; critical values `±z_{1−α/2}` (1.96 at 5%).
- **One-tailed** (`H1: μ > μ0` or `μ < μ0`): all of `α` sits in one tail; critical value `z_{1−α}` (1.645 at 5%).

For the same data and a one-sided p, `p_one = p_two / 2` *when the observed effect points in the predicted direction* (otherwise `p_one = 1 − p_two/2`).

Example: 14 heads in 20 fair-coin flips. `P(X ≥ 14) = 0.0577` one-tailed; `0.1153` two-tailed. At `α = 0.05` neither rejects, but the one-tailed p is close - exactly the temptation to switch the test after seeing the data. The tail(s) must be chosen from the question *before* the data, or the reported p is no longer honest.

Use one tail only when a result in the other direction would be uninteresting or impossible to act on (e.g. "does this drug lower blood pressure" - a rise is a failure, not a finding).

## Worked example: one-sample t-test

Does a sample of `n = 25` scores with `x̄ = 52.3` and `s = 6.1` come from a population with mean 50?

1. Stating it: `H0: μ = 50`, `H1: μ ≠ 50`.
2. Standard error: `SE = s/√n = 6.1/5 = 1.22`.
3. Statistic: `t = (52.3 − 50)/1.22 = 1.885`, `df = 24`.
4. Critical value at `α = 0.05`, two-sided: `t_{0.975, 24} = 2.064`.
5. Decision: `1.885 < 2.064`, so do not reject `H0`. Two-sided `p = 0.0716`.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A t distribution with 24 degrees of freedom. The observed t is 1.885, inside the two-tailed critical values of plus and minus 2.064. The shaded area beyond plus and minus 1.885 is the two-sided p value, 0.072, which is larger than 0.05, so the null hypothesis is not rejected.">
<text class="h" x="20" y="22">t distribution, df = 24</text>
<path class="fa" fill-opacity="0.45" d="M20.0,210.0 L20.0,209.3 L23.0,209.2 L26.0,209.1 L29.0,209.0 L32.0,208.8 L35.0,208.7 L38.0,208.6 L41.0,208.4 L44.0,208.2 L47.0,208.0 L50.0,207.8 L53.0,207.6 L56.0,207.3 L59.0,207.0 L62.0,206.7 L65.0,206.4 L68.0,206.0 L71.0,205.6 L74.0,205.2 L77.0,204.7 L80.0,204.3 L83.0,203.7 L86.0,203.1 L86.9,210.0 Z"/>
<path class="fa" fill-opacity="0.45" d="M313.1,210.0 L313.1,203.0 L316.1,203.6 L319.1,204.1 L322.1,204.6 L325.1,205.1 L328.1,205.5 L331.1,205.9 L334.1,206.3 L337.1,206.6 L340.1,206.9 L343.1,207.2 L346.1,207.5 L349.1,207.7 L352.1,208.0 L355.1,208.2 L358.1,208.4 L361.1,208.5 L364.1,208.7 L367.1,208.8 L370.1,208.9 L373.1,209.0 L376.1,209.1 L379.1,209.2 L382.1,209.3 L385.1,209.4 L388.1,209.5 L391.1,209.5 L394.1,209.6 L397.1,209.6 L400.1,209.7 L403.1,209.7 L406.1,209.7 L409.1,209.8 L412.1,209.8 L415.1,209.8 L418.1,209.8 L421.1,209.9 L424.1,209.9 L427.1,209.9 L430.1,209.9 L433.1,209.9 L436.1,209.9 L439.1,209.9 L442.1,209.9 L445.1,209.9 L448.1,210.0 L451.1,210.0 L454.1,210.0 L457.1,210.0 L460.0,210.0 Z"/>
<path class="la" d="M20.0,209.3 L23.0,209.2 L26.0,209.1 L29.0,209.0 L32.0,208.8 L35.0,208.7 L38.0,208.6 L41.0,208.4 L44.0,208.2 L47.0,208.0 L50.0,207.8 L53.0,207.6 L56.0,207.3 L59.0,207.0 L62.0,206.7 L65.0,206.4 L68.0,206.0 L71.0,205.6 L74.0,205.2 L77.0,204.7 L80.0,204.3 L83.0,203.7 L86.0,203.1 L89.0,202.5 L92.0,201.9 L95.0,201.2 L98.0,200.5 L101.0,199.7 L104.0,198.9 L107.0,198.0 L110.0,197.1 L113.0,196.2 L116.0,195.2 L119.0,194.2 L122.0,193.1 L125.0,192.1 L128.0,190.9 L131.0,189.8 L134.0,188.7 L137.0,187.5 L140.0,186.3 L143.0,185.1 L146.0,183.9 L149.0,182.7 L152.0,181.6 L155.0,180.4 L158.0,179.3 L161.0,178.3 L164.0,177.2 L167.0,176.2 L170.0,175.3 L173.0,174.5 L176.0,173.7 L179.0,173.0 L182.0,172.3 L185.0,171.8 L188.0,171.3 L191.0,171.0 L194.0,170.7 L197.0,170.6 L200.0,170.5 L203.0,170.6 L206.0,170.7 L209.0,171.0 L212.0,171.3 L215.0,171.8 L218.0,172.3 L221.0,173.0 L224.0,173.7 L227.0,174.5 L230.0,175.3 L233.0,176.2 L236.0,177.2 L239.0,178.3 L242.0,179.3 L245.0,180.4 L248.0,181.6 L251.0,182.7 L254.0,183.9 L257.0,185.1 L260.0,186.3 L263.0,187.5 L266.0,188.7 L269.0,189.8 L272.0,190.9 L275.0,192.1 L278.0,193.1 L281.0,194.2 L284.0,195.2 L287.0,196.2 L290.0,197.1 L293.0,198.0 L296.0,198.9 L299.0,199.7 L302.0,200.5 L305.0,201.2 L308.0,201.9 L311.0,202.5 L314.0,203.1 L317.0,203.7 L320.0,204.3 L323.0,204.7 L326.0,205.2 L329.0,205.6 L332.0,206.0 L335.0,206.4 L338.0,206.7 L341.0,207.0 L344.0,207.3 L347.0,207.6 L350.0,207.8 L353.0,208.0 L356.0,208.2 L359.0,208.4 L362.0,208.6 L365.0,208.7 L368.0,208.8 L371.0,209.0 L374.0,209.1 L377.0,209.2 L380.0,209.3 L383.0,209.3 L386.0,209.4 L389.0,209.5 L392.0,209.5 L395.0,209.6 L398.0,209.6 L401.0,209.7 L404.0,209.7 L407.0,209.7 L410.0,209.8 L413.0,209.8 L416.0,209.8 L419.0,209.8 L422.0,209.9 L425.0,209.9 L428.0,209.9 L431.0,209.9 L434.0,209.9 L437.0,209.9 L440.0,209.9 L443.0,209.9 L446.0,209.9 L449.0,210.0 L452.0,210.0 L455.0,210.0 L458.0,210.0"/>
<path class="ln dash" d="M76.2,92 V210"/>
<path class="ln dash" d="M323.8,92 V210"/>
<path class="lw" d="M313.1,105 V210"/>
<path class="ln" d="M20,210 H460"/>
<text class="s m" x="200" y="228" text-anchor="middle">0</text>
<text class="s m" x="76.2" y="228" text-anchor="middle">−2.064</text>
<text class="s m" x="323.8" y="228" text-anchor="middle">2.064</text>
<text class="s wa" x="313.1" y="246" text-anchor="middle">t = 1.885</text>
<text class="s m" x="20" y="266">dashed: α = 0.05 cut</text>
<text class="s ac" x="352" y="190">p = 0.072</text>
</svg>
<figcaption>The observed t sits inside the critical values, so the null survives: the shaded two-sided p is 0.072, above 0.05.</figcaption>
</figure>

What changes with the alternative:

- one-sided `μ > 50`: critical `t_{0.95, 24} = 1.711`, `p = 0.0358`, reject at 5%.
- The same data rejects or not depending on a choice made before the test. That is why the choice must not be made after.

Assumptions of the one-sample t-test: observations are independent, the data are approximately normal (or `n` is large enough for the central limit theorem to make `x̄` normal), and `s` estimates the population `σ` (https://en.wikipedia.org/wiki/Student%27s_t-test; https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html).

A confidence interval is the same computation upside down: `52.3 ± 2.064 · 1.22 = (49.8, 54.8)` contains 50, matching the non-rejection. That interval does not mean "95% chance the mean is inside" - the interval either covers the true mean or not; 95% is the long-run coverage of the procedure (https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm).

## A/B testing as a hypothesis test

Two variants, 1000 users each: A converts 50 (5%), B converts 30 (3%).

- `H0: p_A = p_B`, `H1: p_A ≠ p_B`.
- Pooled rate `p̄ = 80/2000 = 0.04`, `SE = √(p̄(1−p̄)(1/n_A + 1/n_B)) = 0.00876`.
- `z = (0.05 − 0.03)/0.00876 = 2.282`, two-sided `p = 0.0225` → reject at 5%.

The arithmetic is easy; the design is where A/B tests fail:

- **Peeking.** Checking the p-value daily and stopping when it drops below 0.05 inflates the Type I rate far beyond 5%, because each look is another test.
- **Multiple metrics.** Ten metrics at 5% give a ~40% chance of some false winner. Pick a primary metric first.
- **Underpowered tests.** With small samples, a non-significant result is "we did not detect it", not "it is not there" - and the winner's curse means the first significant result overstates the effect.
- **Practical vs statistical significance.** A 0.2% lift can be significant with millions of users and worthless in revenue.
- **Bad randomization.** Sample-ratio mismatch, novelty effects, and segment mix changes can fake or hide an effect.

A power analysis belongs before the test: choose the minimum effect worth detecting, `α`, power 0.8, estimate the variance, then compute the sample size.

## Traps

- **p-hacking / optional stopping:** trying variants, metrics, or subgroups until `p < 0.05`.
- **HARKing:** forming `H1` after seeing the result.
- **Garden of forking paths:** many reasonable analysis choices, each one innocent, together inflating `α`.
- **Reading `p` backwards:** "there is a 5% chance `H0` is true" is wrong.
- **Equating significant with large:** report the effect and its interval.
- **Ignoring assumptions:** normality, independence (clustered or paired data), variance equality.
- **Underpowered nulls:** absence of evidence is not evidence of absence.
- **Many comparisons:** correct with Bonferroni, Holm, or Benjamini-Hochberg when testing families of hypotheses.

## Sources

- NIST/SEMATECH e-Handbook, "What are statistical tests?" - https://www.itl.nist.gov/div898/handbook/prc/section1/prc13.htm (null hypothesis, decision mechanism)
- NIST/SEMATECH e-Handbook, "Quantitative Techniques" - https://www.itl.nist.gov/div898/handbook/eda/section3/eda35.htm (interval estimation vs hypothesis tests)
- NIST/SEMATECH e-Handbook, "Confidence Limits for the Mean" - https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm (t-interval, what 95% means)
- Wikipedia, "Statistical hypothesis test" - https://en.wikipedia.org/wiki/Statistical_hypothesis_test
- Wikipedia, "Null hypothesis" - https://en.wikipedia.org/wiki/Null_hypothesis
- Wikipedia, "Alternative hypothesis" - https://en.wikipedia.org/wiki/Alternative_hypothesis
- Wikipedia, "Test statistic" - https://en.wikipedia.org/wiki/Test_statistic
- Wikipedia, "Sampling distribution" - https://en.wikipedia.org/wiki/Sampling_distribution
- Wikipedia, "P-value" - https://en.wikipedia.org/wiki/P-value
- Wikipedia, "Type I and type II errors" - https://en.wikipedia.org/wiki/Type_I_and_type_II_errors
- Wikipedia, "One- and two-tailed tests" - https://en.wikipedia.org/wiki/One-_and_two-tailed_tests
- Wikipedia, "Student's t-test" - https://en.wikipedia.org/wiki/Student%27s_t-test
- Wikipedia, "A/B testing" - https://en.wikipedia.org/wiki/A/B_testing
- SciPy docs, `scipy.stats.ttest_1samp` - https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html
