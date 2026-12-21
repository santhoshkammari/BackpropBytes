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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A bell curve of the test statistic if H0 is true. The cut-offs for alpha 0.05 are at minus and plus 1.96. The observed value is 2.6; the shaded tails beyond plus and minus 2.6 add up to p = 0.009, which is below 0.05, so H0 is rejected."><title>A bell curve of the test statistic if H0 is true. The cut-offs for alpha 0.05 are at minus and plus 1.96. The observed value is 2.6; the shaded tails beyond plus and minus 2.6 add up to p = 0.009, which is below 0.05, so H0 is rejected.</title><desc>The p-value is the shaded tail area: how often a result this extreme shows up when there is truly no difference.</desc>
<defs><marker id="d091awm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">If H0 is true, the statistic looks like this</text>
<path class="bxw" d="M40.0,210.0 L40.0,209.9 L42.3,209.9 L44.7,209.9 L47.0,209.9 L49.3,209.9 L51.7,209.9 L54.0,209.8 L56.3,209.8 L58.7,209.8 L61.0,209.7 L63.3,209.7 L65.7,209.6 L68.0,209.6 L70.3,209.5 L72.7,209.4 L75.0,209.3 L77.3,209.2 L79.7,209.1 L82.0,208.9 L84.3,208.7 L86.7,208.6 L89.0,208.3 L91.3,208.1 L93.7,207.8 L96.0,207.5 L98.3,207.1 L100.7,206.7 L103.0,206.3 L105.3,205.8 L107.7,205.2 L110.0,204.6 L110.0,210.0 Z"/>
<path class="bxw" d="M370.0,210.0 L370.0,204.6 L372.3,205.2 L374.7,205.8 L377.0,206.3 L379.3,206.7 L381.7,207.1 L384.0,207.5 L386.3,207.8 L388.7,208.1 L391.0,208.3 L393.3,208.6 L395.7,208.7 L398.0,208.9 L400.3,209.1 L402.7,209.2 L405.0,209.3 L407.3,209.4 L409.7,209.5 L412.0,209.6 L414.3,209.6 L416.7,209.7 L419.0,209.7 L421.3,209.8 L423.7,209.8 L426.0,209.8 L428.3,209.9 L430.7,209.9 L433.0,209.9 L435.3,209.9 L437.7,209.9 L440.0,209.9 L440.0,210.0 Z"/>
<path class="la" d="M40.0,209.9 L42.5,209.9 L45.0,209.9 L47.5,209.9 L50.0,209.9 L52.5,209.9 L55.0,209.8 L57.5,209.8 L60.0,209.8 L62.5,209.7 L65.0,209.7 L67.5,209.6 L70.0,209.5 L72.5,209.4 L75.0,209.3 L77.5,209.2 L80.0,209.0 L82.5,208.9 L85.0,208.7 L87.5,208.5 L90.0,208.2 L92.5,207.9 L95.0,207.6 L97.5,207.3 L100.0,206.8 L102.5,206.4 L105.0,205.8 L107.5,205.2 L110.0,204.6 L112.5,203.8 L115.0,203.0 L117.5,202.1 L120.0,201.0 L122.5,199.9 L125.0,198.7 L127.5,197.3 L130.0,195.8 L132.5,194.2 L135.0,192.4 L137.5,190.5 L140.0,188.4 L142.5,186.2 L145.0,183.8 L147.5,181.2 L150.0,178.4 L152.5,175.5 L155.0,172.4 L157.5,169.1 L160.0,165.6 L162.5,162.0 L165.0,158.2 L167.5,154.2 L170.0,150.1 L172.5,145.8 L175.0,141.5 L177.5,136.9 L180.0,132.3 L182.5,127.6 L185.0,122.9 L187.5,118.0 L190.0,113.2 L192.5,108.4 L195.0,103.6 L197.5,98.8 L200.0,94.1 L202.5,89.5 L205.0,85.1 L207.5,80.8 L210.0,76.7 L212.5,72.8 L215.0,69.2 L217.5,65.8 L220.0,62.7 L222.5,59.9 L225.0,57.4 L227.5,55.3 L230.0,53.6 L232.5,52.2 L235.0,51.2 L237.5,50.6 L240.0,50.4 L242.5,50.6 L245.0,51.2 L247.5,52.2 L250.0,53.6 L252.5,55.3 L255.0,57.4 L257.5,59.9 L260.0,62.7 L262.5,65.8 L265.0,69.2 L267.5,72.8 L270.0,76.7 L272.5,80.8 L275.0,85.1 L277.5,89.5 L280.0,94.1 L282.5,98.8 L285.0,103.6 L287.5,108.4 L290.0,113.2 L292.5,118.0 L295.0,122.9 L297.5,127.6 L300.0,132.3 L302.5,136.9 L305.0,141.5 L307.5,145.8 L310.0,150.1 L312.5,154.2 L315.0,158.2 L317.5,162.0 L320.0,165.6 L322.5,169.1 L325.0,172.4 L327.5,175.5 L330.0,178.4 L332.5,181.2 L335.0,183.8 L337.5,186.2 L340.0,188.4 L342.5,190.5 L345.0,192.4 L347.5,194.2 L350.0,195.8 L352.5,197.3 L355.0,198.7 L357.5,199.9 L360.0,201.0 L362.5,202.1 L365.0,203.0 L367.5,203.8 L370.0,204.6 L372.5,205.2 L375.0,205.8 L377.5,206.4 L380.0,206.8 L382.5,207.3 L385.0,207.6 L387.5,207.9 L390.0,208.2 L392.5,208.5 L395.0,208.7 L397.5,208.9 L400.0,209.0 L402.5,209.2 L405.0,209.3 L407.5,209.4 L410.0,209.5 L412.5,209.6 L415.0,209.7 L417.5,209.7 L420.0,209.8 L422.5,209.8 L425.0,209.8 L427.5,209.9 L430.0,209.9 L432.5,209.9 L435.0,209.9 L437.5,209.9 L440.0,209.9"/>
<path class="ln" d="M30,210 H450"/>
<path class="ln dash" d="M142.0,156.6 V210"/>
<path class="ln dash" d="M338.0,156.6 V210"/>
<text class="s m" x="338" y="226" text-anchor="middle">1.96</text>
<text class="s m" x="142" y="226" text-anchor="middle">−1.96</text>
<text class="s wa" x="370" y="244" text-anchor="middle">2.6</text>
<text class="s wa" x="110" y="244" text-anchor="middle">−2.6</text>
<path class="lw" d="M370.0,200 V232"/>
<path class="lw dash" d="M110.0,200 V232"/>
<text class="s wa" x="376" y="130">observed</text>
<path class="lw" d="M390.0,136 L378.0,190" marker-end="url(#d091awm)"/>
<text class="s ac" x="240" y="170" text-anchor="middle">H0: no difference</text>
<text class="s wa" x="290" y="62">p = shaded area = 0.009</text>
<text class="s ok" x="290" y="80">0.009 &lt; α = 0.05</text>
<text class="s ok" x="290" y="98">→ reject H0</text>
<text class="s m" x="20" y="262">dashed lines: α = 0.05 cut (two tails)</text>
</svg>
<figcaption>The p-value is the shaded tail area: how often a result this extreme shows up when there is truly no difference.</figcaption>
</figure>

## The Four Errors

| Error | Meaning |
|---|---|
| Type I (α) | False positive — conclude there is an effect when there isn't |
| Type II (β) | False negative — miss a real effect |
| Power | 1 - β |
| P-value | P(data | H0) — not P(H0 | data) |

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Two bell curves: H0 centered at 0 and H1 centered at 2.5. A cut at 1.645. The H0 area right of the cut is alpha = 0.05, a false positive. The H1 area left of the cut is beta about 0.20, a missed effect. The H1 area right of the cut is power about 0.80."><title>Two bell curves: H0 centered at 0 and H1 centered at 2.5. A cut at 1.645. The H0 area right of the cut is alpha = 0.05, a false positive. The H1 area left of the cut is beta about 0.20, a missed effect. The H1 area right of the cut is power about 0.80.</title><desc>One cut line sets both errors: moving it right shrinks α but grows β; more data narrows both curves and raises power.</desc>
<defs><marker id="d091bam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d091bwm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">α, β and power around one cut</text>
<path class="bxa dash" d="M30.0,230.0 L30.0,230.0 L33.8,230.0 L37.5,230.0 L41.3,230.0 L45.1,230.0 L48.9,230.0 L52.6,230.0 L56.4,230.0 L60.2,230.0 L64.0,230.0 L67.7,230.0 L71.5,230.0 L75.3,230.0 L79.0,230.0 L82.8,230.0 L86.6,230.0 L90.4,230.0 L94.1,230.0 L97.9,230.0 L101.7,230.0 L105.5,230.0 L109.2,230.0 L113.0,230.0 L116.8,230.0 L120.6,229.9 L124.3,229.9 L128.1,229.9 L131.9,229.8 L135.6,229.8 L139.4,229.7 L143.2,229.6 L147.0,229.4 L150.7,229.2 L154.5,229.0 L158.3,228.7 L162.1,228.3 L165.8,227.8 L169.6,227.2 L173.4,226.5 L177.1,225.5 L180.9,224.4 L184.7,223.1 L188.5,221.5 L192.2,219.5 L196.0,217.3 L199.8,214.7 L203.6,211.7 L207.3,208.2 L211.1,204.3 L214.9,199.9 L218.6,195.0 L222.4,189.6 L226.2,183.8 L230.0,177.4 L233.7,170.6 L237.5,163.5 L241.3,156.0 L245.1,148.3 L248.8,140.5 L252.6,132.6 L256.4,124.8 L256.4,230.0 Z"/>
<path class="bxo" d="M256.4,230.0 L256.4,124.8 L259.6,118.4 L262.8,112.2 L266.0,106.3 L269.2,100.7 L272.3,95.7 L275.5,91.2 L278.7,87.3 L281.9,84.0 L285.1,81.5 L288.3,79.7 L291.5,78.6 L294.7,78.4 L297.9,79.0 L301.1,80.4 L304.3,82.5 L307.5,85.4 L310.7,88.9 L313.9,93.1 L317.1,97.9 L320.3,103.1 L323.4,108.8 L326.6,114.9 L329.8,121.2 L333.0,127.7 L336.2,134.3 L339.4,141.0 L342.6,147.6 L345.8,154.2 L349.0,160.6 L352.2,166.8 L355.4,172.7 L358.6,178.4 L361.8,183.7 L365.0,188.7 L368.2,193.4 L371.4,197.7 L374.5,201.6 L377.7,205.2 L380.9,208.5 L384.1,211.4 L387.3,214.0 L390.5,216.3 L393.7,218.4 L396.9,220.2 L400.1,221.7 L403.3,223.1 L406.5,224.2 L409.7,225.2 L412.9,226.1 L416.1,226.8 L419.3,227.4 L422.5,227.9 L425.6,228.3 L428.8,228.6 L432.0,228.9 L435.2,229.1 L438.4,229.3 L441.6,229.5 L444.8,229.6 L448.0,229.7 L448.0,230.0 Z"/>
<path class="bxw" d="M256.4,230.0 L256.4,190.8 L259.6,195.3 L262.8,199.5 L266.0,203.3 L269.2,206.7 L272.3,209.8 L275.5,212.6 L278.7,215.1 L281.9,217.3 L285.1,219.2 L288.3,220.9 L291.5,222.3 L294.7,223.6 L297.9,224.7 L301.1,225.6 L304.3,226.4 L307.5,227.0 L310.7,227.6 L313.9,228.1 L317.1,228.4 L320.3,228.7 L323.4,229.0 L326.6,229.2 L329.8,229.4 L333.0,229.5 L336.2,229.6 L339.4,229.7 L342.6,229.8 L345.8,229.8 L349.0,229.9 L352.2,229.9 L355.4,229.9 L358.6,229.9 L361.8,230.0 L365.0,230.0 L368.2,230.0 L371.4,230.0 L374.5,230.0 L377.7,230.0 L380.9,230.0 L384.1,230.0 L387.3,230.0 L390.5,230.0 L393.7,230.0 L396.9,230.0 L400.1,230.0 L403.3,230.0 L406.5,230.0 L409.7,230.0 L412.9,230.0 L416.1,230.0 L419.3,230.0 L422.5,230.0 L425.6,230.0 L428.8,230.0 L432.0,230.0 L435.2,230.0 L438.4,230.0 L441.6,230.0 L444.8,230.0 L448.0,230.0 L448.0,230.0 Z"/>
<path class="ln" d="M30.0,229.7 L32.6,229.6 L35.2,229.5 L37.8,229.4 L40.4,229.3 L43.1,229.1 L45.7,228.9 L48.3,228.7 L50.9,228.4 L53.5,228.1 L56.1,227.8 L58.7,227.4 L61.3,226.9 L64.0,226.3 L66.6,225.7 L69.2,225.0 L71.8,224.1 L74.4,223.2 L77.0,222.1 L79.6,220.9 L82.2,219.5 L84.9,218.0 L87.5,216.3 L90.1,214.5 L92.7,212.4 L95.3,210.1 L97.9,207.6 L100.5,204.9 L103.2,202.0 L105.8,198.8 L108.4,195.4 L111.0,191.7 L113.6,187.9 L116.2,183.7 L118.8,179.4 L121.4,174.8 L124.1,170.1 L126.7,165.1 L129.3,160.1 L131.9,154.8 L134.5,149.5 L137.1,144.1 L139.7,138.6 L142.3,133.2 L144.9,127.8 L147.6,122.4 L150.2,117.2 L152.8,112.1 L155.4,107.3 L158.0,102.7 L160.6,98.4 L163.2,94.4 L165.8,90.8 L168.5,87.6 L171.1,84.8 L173.7,82.5 L176.3,80.7 L178.9,79.4 L181.5,78.6 L184.1,78.4 L186.8,78.7 L189.4,79.5 L192.0,80.9 L194.6,82.7 L197.2,85.1 L199.8,87.9 L202.4,91.1 L205.0,94.8 L207.6,98.8 L210.3,103.1 L212.9,107.8 L215.5,112.6 L218.1,117.7 L220.7,123.0 L223.3,128.3 L225.9,133.7 L228.6,139.2 L231.2,144.6 L233.8,150.1 L236.4,155.4 L239.0,160.6 L241.6,165.7 L244.2,170.6 L246.8,175.3 L249.4,179.9 L252.1,184.2 L254.7,188.3 L257.3,192.1 L259.9,195.8 L262.5,199.1 L265.1,202.3 L267.7,205.2 L270.4,207.9 L273.0,210.4 L275.6,212.6 L278.2,214.7 L280.8,216.5 L283.4,218.2 L286.0,219.7 L288.6,221.0 L291.2,222.2 L293.9,223.3 L296.5,224.2 L299.1,225.0 L301.7,225.8 L304.3,226.4 L306.9,226.9 L309.5,227.4 L312.1,227.8 L314.8,228.2 L317.4,228.5 L320.0,228.7 L322.6,228.9 L325.2,229.1 L327.8,229.3 L330.4,229.4 L333.1,229.5 L335.7,229.6 L338.3,229.7 L340.9,229.7 L343.5,229.8 L346.1,229.8 L348.7,229.9 L351.3,229.9 L353.9,229.9 L356.6,229.9 L359.2,229.9 L361.8,230.0 L364.4,230.0 L367.0,230.0 L369.6,230.0 L372.2,230.0 L374.9,230.0 L377.5,230.0 L380.1,230.0 L382.7,230.0 L385.3,230.0 L387.9,230.0 L390.5,230.0 L393.1,230.0 L395.8,230.0 L398.4,230.0 L401.0,230.0 L403.6,230.0 L406.2,230.0 L408.8,230.0 L411.4,230.0 L414.0,230.0 L416.6,230.0 L419.3,230.0 L421.9,230.0 L424.5,230.0 L427.1,230.0 L429.7,230.0 L432.3,230.0 L434.9,230.0 L437.5,230.0 L440.2,230.0 L442.8,230.0 L445.4,230.0 L448.0,230.0"/>
<path class="la" d="M30.0,230.0 L32.6,230.0 L35.2,230.0 L37.8,230.0 L40.4,230.0 L43.1,230.0 L45.7,230.0 L48.3,230.0 L50.9,230.0 L53.5,230.0 L56.1,230.0 L58.7,230.0 L61.3,230.0 L64.0,230.0 L66.6,230.0 L69.2,230.0 L71.8,230.0 L74.4,230.0 L77.0,230.0 L79.6,230.0 L82.2,230.0 L84.9,230.0 L87.5,230.0 L90.1,230.0 L92.7,230.0 L95.3,230.0 L97.9,230.0 L100.5,230.0 L103.2,230.0 L105.8,230.0 L108.4,230.0 L111.0,230.0 L113.6,230.0 L116.2,230.0 L118.8,229.9 L121.4,229.9 L124.1,229.9 L126.7,229.9 L129.3,229.9 L131.9,229.8 L134.5,229.8 L137.1,229.7 L139.7,229.7 L142.3,229.6 L144.9,229.5 L147.6,229.4 L150.2,229.3 L152.8,229.1 L155.4,228.9 L158.0,228.7 L160.6,228.5 L163.2,228.2 L165.8,227.8 L168.5,227.4 L171.1,226.9 L173.7,226.4 L176.3,225.8 L178.9,225.0 L181.5,224.2 L184.1,223.3 L186.8,222.2 L189.4,221.0 L192.0,219.7 L194.6,218.2 L197.2,216.5 L199.8,214.7 L202.4,212.6 L205.0,210.4 L207.6,207.9 L210.3,205.2 L212.9,202.3 L215.5,199.1 L218.1,195.8 L220.7,192.1 L223.3,188.3 L225.9,184.2 L228.6,179.9 L231.2,175.3 L233.8,170.6 L236.4,165.7 L239.0,160.6 L241.6,155.4 L244.2,150.1 L246.8,144.6 L249.4,139.2 L252.1,133.7 L254.7,128.3 L257.3,123.0 L259.9,117.7 L262.5,112.6 L265.1,107.8 L267.7,103.1 L270.4,98.8 L273.0,94.8 L275.6,91.1 L278.2,87.9 L280.8,85.1 L283.4,82.7 L286.0,80.9 L288.6,79.5 L291.2,78.7 L293.9,78.4 L296.5,78.6 L299.1,79.4 L301.7,80.7 L304.3,82.5 L306.9,84.8 L309.5,87.6 L312.1,90.8 L314.8,94.4 L317.4,98.4 L320.0,102.7 L322.6,107.3 L325.2,112.1 L327.8,117.2 L330.4,122.4 L333.1,127.8 L335.7,133.2 L338.3,138.6 L340.9,144.1 L343.5,149.5 L346.1,154.8 L348.7,160.1 L351.3,165.1 L353.9,170.1 L356.6,174.8 L359.2,179.4 L361.8,183.7 L364.4,187.9 L367.0,191.7 L369.6,195.4 L372.2,198.8 L374.9,202.0 L377.5,204.9 L380.1,207.6 L382.7,210.1 L385.3,212.4 L387.9,214.5 L390.5,216.3 L393.1,218.0 L395.8,219.5 L398.4,220.9 L401.0,222.1 L403.6,223.2 L406.2,224.1 L408.8,225.0 L411.4,225.7 L414.0,226.3 L416.6,226.9 L419.3,227.4 L421.9,227.8 L424.5,228.1 L427.1,228.4 L429.7,228.7 L432.3,228.9 L434.9,229.1 L437.5,229.3 L440.2,229.4 L442.8,229.5 L445.4,229.6 L448.0,229.7"/>
<path class="ln" d="M20,230 H460"/>
<path class="ln dash" d="M256.4,96 V230"/>
<text class="s m" x="256.38" y="248" text-anchor="middle">cut</text>
<text class="s" x="184" y="74" text-anchor="middle">H0</text>
<text class="s ac" x="342.4" y="84">H1: real effect</text>
<text class="s ok" x="312" y="196" text-anchor="middle">power ≈ 0.80</text>
<text class="s ac" x="96" y="130" text-anchor="middle">β ≈ 0.20</text>
<path class="la" d="M118.0,136 L241.2,208" marker-end="url(#d091bam)"/>
<text class="s wa" x="324.8" y="272" text-anchor="middle">α = 0.05</text>
<path class="lw" d="M302.8,260 L272.0,226" marker-end="url(#d091bwm)"/>
<text class="s m" x="20" y="272">β: miss a real effect</text>
</svg>
<figcaption>One cut line sets both errors: moving it right shrinks α but grows β; more data narrows both curves and raises power.</figcaption>
</figure>

## The Pitfall

**"p < 0.05 means 95% confidence"** — WRONG. The p-value is relative to the null, not the truth probability.
**"Multiple testing"** — 20 tests, 1-null, α = 0.05 → 1 false positive expected. Use Bonferroni: α/k.
**Effect size matters:** a statistically significant difference can be practically nil. If the model gains +0.001% accuracy, it's not a win.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="20 tests where every null is true, alpha 0.05 each: on average 1 false hit, and the chance of at least one false hit is 64%. With Bonferroni alpha/20 = 0.0025 the chance drops to 4.9%."><title>20 tests where every null is true, alpha 0.05 each: on average 1 false hit, and the chance of at least one false hit is 64%. With Bonferroni alpha/20 = 0.0025 the chance drops to 4.9%.</title><desc>Run 20 tests on pure noise and a false win is more likely than not; dividing α by 20 brings the risk back under 5%.</desc>
<text class="h" x="20" y="22">20 tests, every null true</text>
<rect class="bx" x="20" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="42" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="64" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="86" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="108" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="130" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="152" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="174" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="196" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="218" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="240" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="262" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="284" y="36" width="18" height="18" rx="2"/>
<rect class="bxw" x="306" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="328" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="350" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="372" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="394" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="416" y="36" width="18" height="18" rx="2"/>
<rect class="bx" x="438" y="36" width="18" height="18" rx="2"/>
<text class="s wa" x="20" y="74">α = 0.05 each → 20 × 0.05 = 1 false hit expected</text>
<text class="s m" x="20" y="106">P(at least one false hit), independent tests</text>
<text class="s mono" x="20" y="138">α = 0.05</text>
<rect class="bxw" x="140" y="124" width="192.454" height="20"/>
<text class="s wa" x="338.454" y="139">64%</text>
<text class="s mono" x="20" y="176">α/20</text>
<text class="s mono" x="20" y="192">= 0.0025</text>
<rect class="bxo" x="140" y="166" width="14.649" height="20"/>
<text class="s ok" x="160.649" y="181">4.9%</text>
<path class="ln" d="M140,116 V200"/>
<path class="ln dash" d="M155.0,200 V116"/>
<text class="s m" x="155" y="214" text-anchor="middle">5%</text>
<text class="s m" x="440" y="214" text-anchor="middle">100%</text>
<path class="ln" d="M440.0,200 V206"/>
<path class="ln" d="M140,200 H440.0"/>
<text class="s m" x="20" y="238">1 − 0.95²⁰ = 0.64</text>
<text class="s m" x="250" y="238">1 − 0.9975²⁰ = 0.049</text>
</svg>
<figcaption>Run 20 tests on pure noise and a false win is more likely than not; dividing α by 20 brings the risk back under 5%.</figcaption>
</figure>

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
