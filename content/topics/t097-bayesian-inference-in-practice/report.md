# 097 — Bayesian Inference in Practice

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** read the section's long read, recomputed every example, cross-checked against primary sources.

## What we are looking at

MLE returns one number. MAP returns one number plus a prior nudge. Full Bayesian inference returns a distribution over the parameter, which is the only object that can answer "how sure are we?". The topic is one equation plus three practical questions: how do I compute it, how do I update it when data keeps coming, and what do I do when the integral has no closed form.

This note covers the full picture, the first update, sequential updating, grid approximation and conjugate priors. MAP, credible intervals, prior choice and decision theory are the next leaves in the same branch, so they appear only where they connect.

## Bayesian Inference — The Full Picture

Bayes' theorem for a parameter θ and data D:

```text
p(θ | D) = p(D | θ) p(θ) / p(D),    p(D) = ∫ p(D | θ) p(θ) dθ

posterior = likelihood × prior / evidence
```

or, dropping the constant, `posterior ∝ likelihood × prior`.

The evidence p(D) does not depend on θ. It is a constant while comparing values of θ, so almost every computation skips it and normalizes at the end. It becomes important when comparing models: the marginal likelihood is the probability the model assigns to the data, and Bayes factors are ratios of it.

The parameter is treated as random and the data as fixed once observed; the frequentist treats the parameter as fixed and the data as random. That is why a Bayesian can say "there is a 95% probability θ is in this interval" and a frequentist cannot.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The Bayesian loop: a prior times a likelihood gives a posterior, which answers questions and then becomes the prior for the next batch of data. When there is no closed form you compute it with conjugacy, a grid, Laplace, MCMC or variational inference.">
<defs><marker id="p97a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p97b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The Bayesian loop</text>
<rect class="bxa" x="20" y="36" width="120" height="48" rx="6"/>
<text x="80" y="57" text-anchor="middle">prior</text>
<text class="s mono" x="80" y="74" text-anchor="middle">P(θ)</text>
<circle class="bx" cx="170" cy="60" r="14"/>
<text x="170" y="65" text-anchor="middle">×</text>
<rect class="bx" x="196" y="36" width="124" height="48" rx="6"/>
<text x="258" y="57" text-anchor="middle">likelihood</text>
<text class="s mono" x="258" y="74" text-anchor="middle">P(D | θ)</text>
<rect class="bxo" x="336" y="36" width="124" height="48" rx="6"/>
<text x="398" y="57" text-anchor="middle">posterior</text>
<text class="s mono" x="398" y="74" text-anchor="middle">P(θ | D)</text>
<path class="la" d="M140,60 H154" marker-end="url(#p97a)"/>
<path class="la" d="M184,60 H194" marker-end="url(#p97a)"/>
<path class="la" d="M320,60 H334" marker-end="url(#p97a)"/>
<rect class="bxw" x="196" y="102" width="124" height="28" rx="4"/>
<text class="s" x="258" y="120" text-anchor="middle">data D arrives</text>
<path class="lw" d="M258,102 V86" marker-end="url(#p97b)"/>
<text class="h" x="20" y="142">the posterior answers:</text>
<rect class="bx" x="20" y="150" width="104" height="30" rx="4"/>
<text class="s mono" x="72" y="169" text-anchor="middle">mean 0.30</text>
<rect class="bx" x="132" y="150" width="112" height="30" rx="4"/>
<text class="s mono" x="188" y="169" text-anchor="middle">95% interval</text>
<rect class="bx" x="252" y="150" width="104" height="30" rx="4"/>
<text class="s mono" x="304" y="169" text-anchor="middle">P(θ &gt; 0.1)</text>
<rect class="bx" x="364" y="150" width="96" height="30" rx="4"/>
<text class="s mono" x="412" y="169" text-anchor="middle">best action</text>
<path class="la" d="M398,84 H470 V198 H80 V86" marker-end="url(#p97a)"/>
<text class="s ac" x="240" y="192" text-anchor="middle">today&#8217;s posterior is tomorrow&#8217;s prior</text>
<text class="h" x="20" y="224">compute it with:</text>
<rect class="bx" x="20" y="232" width="82" height="28" rx="4"/>
<text class="s" x="61" y="250" text-anchor="middle">conjugate</text>
<rect class="bx" x="110" y="232" width="70" height="28" rx="4"/>
<text class="s" x="145" y="250" text-anchor="middle">grid</text>
<rect class="bx" x="188" y="232" width="82" height="28" rx="4"/>
<text class="s" x="229" y="250" text-anchor="middle">Laplace</text>
<rect class="bx" x="278" y="232" width="78" height="28" rx="4"/>
<text class="s" x="317" y="250" text-anchor="middle">MCMC</text>
<rect class="bx" x="364" y="232" width="96" height="28" rx="4"/>
<text class="s" x="412" y="250" text-anchor="middle">VI / ABC</text>
<text class="s m" x="20" y="284">grid costs m^d; MCMC and VI scale further.</text>
</svg>
<figcaption>The whole workflow: update, read the posterior, decide, then feed it back as the prior for the next batch.</figcaption>
</figure>

The posterior is a complete answer; everything else is a summary of it:

- point estimate: mean (minimizes squared error), median (absolute error), mode (0-1 loss).
- interval: equal-tailed credible interval, or the highest-density interval (shortest).
- event probability: P(θ > 0.1 | D) or P(lift > 3pp | D), a sum over the posterior.
- prediction: posterior predictive p(x̃ | D) = ∫ p(x̃ | θ) p(θ | D) dθ.
- decision: a* = argmin over a of ∫ L(θ, a) p(θ | D) dθ.

The practical loop is: model → prior predictive check → compute → diagnose → posterior predictive check → use → repeat. "Today's posterior is tomorrow's prior" is the engine.

The computation menu:

- Conjugate: exact and instant, only for special likelihood-prior pairs.
- Grid: exact up to discretization, only in low dimensions.
- Laplace: a Gaussian around the MAP, fast, misses skew and multiple modes.
- MCMC: asymptotically exact, needs convergence checks, can be slow.
- Variational inference: fast and approximate, often too narrow.
- ABC: when you can simulate but not write the likelihood.

## Our First Bayesian Update

Click-through rate. Prior Beta(2, 2), mean 0.5. Ten visitors, three clicks, Binomial likelihood.

```text
p(θ)    ∝ θ^(2−1) (1−θ)^(2−1)
p(D | θ) ∝ θ^3 (1−θ)^7
p(θ | D) ∝ θ^(2+3−1) (1−θ)^(2+7−1) = Beta(5, 9)
```

### Bayesian update

In general, for a Beta(α, β) prior and k hits in n trials:

```text
Beta(α, β)  +  (k hits, n − k misses)  →  Beta(α + k, β + n − k)
```

The posterior mean is 5/14 ≈ 0.357: not the raw 0.3 and not the prior 0.5, but a compromise weighted by how much data there is. The 95% equal-tailed interval is [0.139, 0.614].

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Prior Beta(2,2) peaks at 0.5 with mean 0.5. After 3 hits and 7 misses the posterior is Beta(5,9), which peaks near 0.33 with mean 0.357 and a 95 percent interval from 0.139 to 0.614.">
<text class="h" x="20" y="22">One update: 3 clicks in 10 visits</text>
<path class="ln" d="M50,160 H460"/>
<path class="ln" d="M50,160 v5 M132.0,160 v5 M214.0,160 v5 M296.0,160 v5 M378.0,160 v5 M460,160 v5"/>
<text class="s m" x="50" y="180" text-anchor="middle">0</text>
<text class="s m" x="132.0" y="180" text-anchor="middle">0.2</text>
<text class="s m" x="214.0" y="180" text-anchor="middle">0.4</text>
<text class="s m" x="296.0" y="180" text-anchor="middle">0.6</text>
<text class="s m" x="378.0" y="180" text-anchor="middle">0.8</text>
<text class="s m" x="460" y="180" text-anchor="middle">1</text>
<text class="s m" x="40" y="120" text-anchor="middle" transform="rotate(-90 40 120)">density</text>
<path class="ln dash" d="M50.0,160.0 L51.9,158.8 L53.7,157.6 L55.6,156.4 L57.5,155.3 L59.4,154.1 L61.2,153.0 L63.1,151.9 L65.0,150.7 L66.8,149.6 L68.7,148.5 L70.6,147.5 L72.5,146.4 L74.3,145.3 L76.2,144.3 L78.1,143.2 L80.0,142.2 L81.8,141.2 L83.7,140.2 L85.6,139.2 L87.4,138.2 L89.3,137.2 L91.2,136.3 L93.1,135.3 L94.9,134.4 L96.8,133.4 L98.7,132.5 L100.5,131.6 L102.4,130.7 L104.3,129.8 L106.2,129.0 L108.0,128.1 L109.9,127.2 L111.8,126.4 L113.7,125.6 L115.5,124.7 L117.4,123.9 L119.3,123.1 L121.1,122.3 L123.0,121.6 L124.9,120.8 L126.8,120.0 L128.6,119.3 L130.5,118.6 L132.4,117.8 L134.2,117.1 L136.1,116.4 L138.0,115.7 L139.9,115.1 L141.7,114.4 L143.6,113.7 L145.5,113.1 L147.4,112.5 L149.2,111.8 L151.1,111.2 L153.0,110.6 L154.8,110.0 L156.7,109.5 L158.6,108.9 L160.5,108.3 L162.3,107.8 L164.2,107.2 L166.1,106.7 L167.9,106.2 L169.8,105.7 L171.7,105.2 L173.6,104.7 L175.4,104.3 L177.3,103.8 L179.2,103.3 L181.1,102.9 L182.9,102.5 L184.8,102.1 L186.7,101.7 L188.5,101.3 L190.4,100.9 L192.3,100.5 L194.2,100.2 L196.0,99.8 L197.9,99.5 L199.8,99.1 L201.6,98.8 L203.5,98.5 L205.4,98.2 L207.3,97.9 L209.1,97.7 L211.0,97.4 L212.9,97.1 L214.7,96.9 L216.6,96.7 L218.5,96.5 L220.4,96.2 L222.2,96.1 L224.1,95.9 L226.0,95.7 L227.9,95.5 L229.7,95.4 L231.6,95.2 L233.5,95.1 L235.3,95.0 L237.2,94.9 L239.1,94.8 L241.0,94.7 L242.8,94.6 L244.7,94.5 L246.6,94.5 L248.4,94.4 L250.3,94.4 L252.2,94.4 L254.1,94.4 L255.9,94.4 L257.8,94.4 L259.7,94.4 L261.6,94.4 L263.4,94.5 L265.3,94.5 L267.2,94.6 L269.0,94.7 L270.9,94.8 L272.8,94.9 L274.7,95.0 L276.5,95.1 L278.4,95.2 L280.3,95.4 L282.1,95.5 L284.0,95.7 L285.9,95.9 L287.8,96.1 L289.6,96.2 L291.5,96.5 L293.4,96.7 L295.3,96.9 L297.1,97.1 L299.0,97.4 L300.9,97.7 L302.7,97.9 L304.6,98.2 L306.5,98.5 L308.4,98.8 L310.2,99.1 L312.1,99.5 L314.0,99.8 L315.8,100.2 L317.7,100.5 L319.6,100.9 L321.5,101.3 L323.3,101.7 L325.2,102.1 L327.1,102.5 L328.9,102.9 L330.8,103.3 L332.7,103.8 L334.6,104.3 L336.4,104.7 L338.3,105.2 L340.2,105.7 L342.1,106.2 L343.9,106.7 L345.8,107.2 L347.7,107.8 L349.5,108.3 L351.4,108.9 L353.3,109.5 L355.2,110.0 L357.0,110.6 L358.9,111.2 L360.8,111.8 L362.6,112.5 L364.5,113.1 L366.4,113.7 L368.3,114.4 L370.1,115.1 L372.0,115.7 L373.9,116.4 L375.8,117.1 L377.6,117.8 L379.5,118.6 L381.4,119.3 L383.2,120.0 L385.1,120.8 L387.0,121.6 L388.9,122.3 L390.7,123.1 L392.6,123.9 L394.5,124.7 L396.3,125.6 L398.2,126.4 L400.1,127.2 L402.0,128.1 L403.8,129.0 L405.7,129.8 L407.6,130.7 L409.5,131.6 L411.3,132.5 L413.2,133.4 L415.1,134.4 L416.9,135.3 L418.8,136.3 L420.7,137.2 L422.6,138.2 L424.4,139.2 L426.3,140.2 L428.2,141.2 L430.0,142.2 L431.9,143.2 L433.8,144.3 L435.7,145.3 L437.5,146.4 L439.4,147.5 L441.3,148.5 L443.2,149.6 L445.0,150.7 L446.9,151.9 L448.8,153.0 L450.6,154.1 L452.5,155.3 L454.4,156.4 L456.3,157.6 L458.1,158.8 L460.0,160.0"/>
<path class="la" d="M50.0,160.0 L51.9,160.0 L53.7,160.0 L55.6,160.0 L57.5,160.0 L59.4,159.9 L61.2,159.9 L63.1,159.8 L65.0,159.6 L66.8,159.4 L68.7,159.2 L70.6,158.8 L72.5,158.4 L74.3,157.8 L76.2,157.2 L78.1,156.5 L80.0,155.6 L81.8,154.6 L83.7,153.5 L85.6,152.3 L87.4,150.9 L89.3,149.3 L91.2,147.7 L93.1,145.9 L94.9,143.9 L96.8,141.8 L98.7,139.6 L100.5,137.3 L102.4,134.8 L104.3,132.2 L106.2,129.5 L108.0,126.6 L109.9,123.7 L111.8,120.7 L113.7,117.5 L115.5,114.3 L117.4,111.1 L119.3,107.8 L121.1,104.4 L123.0,101.0 L124.9,97.5 L126.8,94.1 L128.6,90.6 L130.5,87.1 L132.4,83.7 L134.2,80.3 L136.1,76.9 L138.0,73.5 L139.9,70.2 L141.7,66.9 L143.6,63.8 L145.5,60.7 L147.4,57.7 L149.2,54.7 L151.1,51.9 L153.0,49.2 L154.8,46.6 L156.7,44.1 L158.6,41.8 L160.5,39.6 L162.3,37.5 L164.2,35.6 L166.1,33.8 L167.9,32.2 L169.8,30.7 L171.7,29.4 L173.6,28.2 L175.4,27.2 L177.3,26.3 L179.2,25.6 L181.1,25.1 L182.9,24.7 L184.8,24.5 L186.7,24.4 L188.5,24.5 L190.4,24.7 L192.3,25.1 L194.2,25.6 L196.0,26.2 L197.9,27.0 L199.8,28.0 L201.6,29.0 L203.5,30.2 L205.4,31.5 L207.3,33.0 L209.1,34.5 L211.0,36.1 L212.9,37.9 L214.7,39.7 L216.6,41.6 L218.5,43.6 L220.4,45.7 L222.2,47.9 L224.1,50.1 L226.0,52.4 L227.9,54.7 L229.7,57.1 L231.6,59.5 L233.5,62.0 L235.3,64.5 L237.2,67.0 L239.1,69.5 L241.0,72.1 L242.8,74.7 L244.7,77.2 L246.6,79.8 L248.4,82.4 L250.3,84.9 L252.2,87.5 L254.1,90.0 L255.9,92.5 L257.8,95.0 L259.7,97.5 L261.6,99.9 L263.4,102.3 L265.3,104.6 L267.2,106.9 L269.0,109.2 L270.9,111.4 L272.8,113.6 L274.7,115.7 L276.5,117.8 L278.4,119.8 L280.3,121.8 L282.1,123.7 L284.0,125.6 L285.9,127.4 L287.8,129.1 L289.6,130.8 L291.5,132.4 L293.4,134.0 L295.3,135.5 L297.1,136.9 L299.0,138.3 L300.9,139.7 L302.7,140.9 L304.6,142.2 L306.5,143.3 L308.4,144.4 L310.2,145.5 L312.1,146.5 L314.0,147.5 L315.8,148.4 L317.7,149.2 L319.6,150.0 L321.5,150.8 L323.3,151.5 L325.2,152.2 L327.1,152.8 L328.9,153.4 L330.8,154.0 L332.7,154.5 L334.6,155.0 L336.4,155.4 L338.3,155.9 L340.2,156.2 L342.1,156.6 L343.9,156.9 L345.8,157.2 L347.7,157.5 L349.5,157.8 L351.4,158.0 L353.3,158.2 L355.2,158.4 L357.0,158.6 L358.9,158.8 L360.8,158.9 L362.6,159.0 L364.5,159.2 L366.4,159.3 L368.3,159.4 L370.1,159.4 L372.0,159.5 L373.9,159.6 L375.8,159.6 L377.6,159.7 L379.5,159.7 L381.4,159.8 L383.2,159.8 L385.1,159.8 L387.0,159.9 L388.9,159.9 L390.7,159.9 L392.6,159.9 L394.5,159.9 L396.3,160.0 L398.2,160.0 L400.1,160.0 L402.0,160.0 L403.8,160.0 L405.7,160.0 L407.6,160.0 L409.5,160.0 L411.3,160.0 L413.2,160.0 L415.1,160.0 L416.9,160.0 L418.8,160.0 L420.7,160.0 L422.6,160.0 L424.4,160.0 L426.3,160.0 L428.2,160.0 L430.0,160.0 L431.9,160.0 L433.8,160.0 L435.7,160.0 L437.5,160.0 L439.4,160.0 L441.3,160.0 L443.2,160.0 L445.0,160.0 L446.9,160.0 L448.8,160.0 L450.6,160.0 L452.5,160.0 L454.4,160.0 L456.3,160.0 L458.1,160.0 L460.0,160.0"/>
<circle class="fm" cx="255.0" cy="160" r="4"/>
<circle class="fa" cx="196.4" cy="160" r="4"/>
<path class="la" d="M107.0,172 H301.7 M107.0,167 v10 M301.7,167 v10"/>
<text class="s ac" x="204.4" y="192" text-anchor="middle">95%: 0.139 to 0.614</text>
<text class="s m" x="263.0" y="152">mean 0.50</text>
<text class="s ac" x="188.4" y="152" text-anchor="end">mean 0.357</text>
<text class="s m" x="60" y="44">prior Beta(2,2)</text>
<text class="s ac" x="456" y="66" text-anchor="end">posterior Beta(5,9)</text>
<rect class="bx" x="20" y="204" width="132" height="38" rx="5"/>
<text class="s mono" x="86" y="220" text-anchor="middle">Beta(2,2)</text>
<text class="s m" x="86" y="235" text-anchor="middle">mean 0.50</text>
<text class="l" x="169" y="229" text-anchor="middle">+</text>
<rect class="bxa" x="178" y="204" width="144" height="38" rx="5"/>
<text class="s mono" x="250" y="220" text-anchor="middle">3 hits, 7 misses</text>
<text class="s m" x="250" y="235" text-anchor="middle">10 visits</text>
<text class="l" x="339" y="229" text-anchor="middle">=</text>
<rect class="bxo" x="348" y="204" width="112" height="38" rx="5"/>
<text class="s mono" x="404" y="220" text-anchor="middle">Beta(5,9)</text>
<text class="s m" x="404" y="235" text-anchor="middle">mean 0.357</text>
</svg>
<figcaption>Multiplying the prior by the likelihood and normalizing gives the posterior: the peak moves from 0.5 toward the data's 0.3 and the curve gets narrower.</figcaption>
</figure>

Same data, different prior:

| Prior | Posterior | Mean |
|---|---|---|
| Beta(1,1) flat | Beta(4,8) | 0.333 |
| Beta(2,2) | Beta(5,9) | 0.357 |
| Beta(10,10) | Beta(13,17) | 0.433 |

The three answers differ because 10 observations are weak evidence. With 1000 observations they would nearly coincide. This is the prior sensitivity check: refit with a few reasonable priors; if the conclusion changes, the data are not carrying the answer.

## Sequential Updating

Today's posterior is tomorrow's prior:

```text
p(θ | D1, D2) ∝ p(D2 | θ) p(D1 | θ) p(θ)
```

which is exactly p(θ | D1 ∪ D2). Three batches (3/10, 6/20, 14/50) give Beta(25, 59), the same as one batch of 23 hits and 57 misses. Multiplication is associative; on the log scale, log-likelihoods add.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: Beta(2,2) updated in three batches, plus 3 and 7, plus 6 and 14, plus 14 and 36, ends at Beta(25,59). Right: the same prior updated once with all 23 hits and 57 misses also ends at Beta(25,59).">
<defs><marker id="p97c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="105" y="24" text-anchor="middle">three batches</text>
<text class="h" x="375" y="24" text-anchor="middle">all at once</text>
<rect class="bx" x="20" y="36" width="170" height="34" rx="5"/>
<text class="s mono" x="105" y="57" text-anchor="middle">Beta(2,2) mean 0.500</text>
<path class="la" d="M105,70 V92" marker-end="url(#p97c)"/>
<text class="s ac" x="117" y="85">+3 hits, +7 misses</text>
<rect class="bxa" x="20" y="94" width="170" height="34" rx="5"/>
<text class="s mono" x="105" y="115" text-anchor="middle">Beta(5,9) mean 0.357</text>
<path class="la" d="M105,128 V150" marker-end="url(#p97c)"/>
<text class="s ac" x="117" y="143">+6 hits, +14 misses</text>
<rect class="bxa" x="20" y="152" width="170" height="34" rx="5"/>
<text class="s mono" x="105" y="173" text-anchor="middle">Beta(11,23) mean 0.324</text>
<path class="la" d="M105,186 V208" marker-end="url(#p97c)"/>
<text class="s ac" x="117" y="201">+14 hits, +36 misses</text>
<rect class="bxo" x="20" y="210" width="170" height="34" rx="5"/>
<text class="s mono" x="105" y="231" text-anchor="middle">Beta(25,59) mean 0.298</text>
<rect class="bx" x="290" y="36" width="170" height="34" rx="5"/>
<text class="s mono" x="375" y="57" text-anchor="middle">Beta(2,2) mean 0.500</text>
<path class="la" d="M375,70 V208" marker-end="url(#p97c)"/>
<text class="s ac" x="387" y="140">+23 hits</text>
<text class="s ac" x="387" y="158">+57 misses</text>
<text class="s m" x="387" y="176">(all 80)</text>
<rect class="bxo" x="290" y="210" width="170" height="34" rx="5"/>
<text class="s mono" x="375" y="231" text-anchor="middle">Beta(25,59) mean 0.298</text>
<path class="lo dash" d="M192,227 H288"/>
<text class="s ok" x="240" y="258" text-anchor="middle">same posterior</text>
<text class="s m" x="240" y="276" text-anchor="middle">multiplication does not care about order</text>
</svg>
<figcaption>Three small updates and one big update land on exactly the same Beta(25, 59): sequential updating is just multiplication in a different order.</figcaption>
</figure>

### Sequential evidence updating

What follows from the update rule:

- Streaming: keep the hyperparameters (the sufficient statistics), not the raw data.
- Order does not matter for exchangeable data.
- Peeking is allowed: the posterior is the same whether you looked after 10 or 80 observations. A p-value does not have this property; optional stopping inflates its error rate. The caveat is that a decision rule ("stop when P(H | D) > 0.95") is not a frequentist error guarantee. The posterior is valid; the procedure's error rate is a separate question.
- Real systems exploit it: the Kalman filter, the forward algorithm for HMMs, particle filters, spam filters, online A/B tests.
- Non-stationary data: exponentially discount old pseudo-counts (α ← λα + k, β ← λβ + f). That is a pragmatic approximation, not an exact posterior under a fixed model.

## Grid Approximation — Discrete Bayesian Computation

When no conjugate pair exists and θ has one or two dimensions, discretize.

1. Choose grid θ₁ … θ_m covering the region where the posterior has mass.
2. Evaluate log-prior and log-likelihood at each point.
3. Add them, subtract the maximum, exponentiate.
4. Normalize: p_i = u_i / Σ u_j. (For a density multiply by Δθ, but it cancels in every ratio and in the mean.)
5. Summarize with weighted sums: Σ θ_i p_i, Σ over a region p_i, quantiles from the cumulative sum.

Worked example: prior Beta(2, 2), 3 hits in 10, grid 0 to 1 step 0.1. The unnormalized posterior is prior × likelihood. The posterior mean is 0.357, matching the exact Beta(5, 9) mean 5/14 to four decimals; the 95% interval is [0.1, 0.6] on the coarse grid versus [0.139, 0.614] exact. Step 0.01 gives [0.14, 0.61]. The mean is robust; the tails need a fine grid.

<figure class="dg">
<svg viewBox="0 0 480 334" role="img" aria-label="Three rows of eleven bars on the grid theta equals 0 to 1 in steps of 0.1. The prior is a hill, the likelihood is a hill shifted left, and their normalized product is a narrower hill with mean 0.357.">
<text class="h" x="20" y="24">1. prior</text>
<text class="s m" x="460" y="24" text-anchor="end">Beta(2,2)</text>
<path class="ln" d="M40,88 H460"/>
<rect class="bx" x="50" y="88.0" width="28" height="0.0"/>
<rect class="bx" x="86" y="71.4" width="28" height="16.6"/>
<rect class="bx" x="122" y="58.6" width="28" height="29.4"/>
<rect class="bxa" x="158" y="49.4" width="28" height="38.6"/>
<rect class="bx" x="194" y="43.8" width="28" height="44.2"/>
<rect class="bx" x="230" y="42.0" width="28" height="46.0"/>
<rect class="bx" x="266" y="43.8" width="28" height="44.2"/>
<rect class="bx" x="302" y="49.4" width="28" height="38.6"/>
<rect class="bx" x="338" y="58.6" width="28" height="29.4"/>
<rect class="bx" x="374" y="71.4" width="28" height="16.6"/>
<rect class="bx" x="410" y="88.0" width="28" height="0.0"/>
<text class="s m" x="50" y="104" text-anchor="middle">0</text>
<text class="s m" x="410" y="104" text-anchor="middle">1</text>
<text class="h" x="20" y="122">2. likelihood</text>
<text class="s m" x="460" y="122" text-anchor="end">3 hits in 10</text>
<path class="ln" d="M40,186 H460"/>
<rect class="bx" x="50" y="186.0" width="28" height="0.0"/>
<rect class="bx" x="86" y="176.1" width="28" height="9.9"/>
<rect class="bx" x="122" y="151.3" width="28" height="34.7"/>
<rect class="bxa" x="158" y="140.0" width="28" height="46.0"/>
<rect class="bx" x="194" y="148.9" width="28" height="37.1"/>
<rect class="bx" x="230" y="165.8" width="28" height="20.2"/>
<rect class="bx" x="266" y="178.7" width="28" height="7.3"/>
<rect class="bx" x="302" y="184.4" width="28" height="1.6"/>
<rect class="bx" x="338" y="185.9" width="28" height="0.1"/>
<rect class="bx" x="374" y="186.0" width="28" height="0.0"/>
<rect class="bx" x="410" y="186.0" width="28" height="0.0"/>
<text class="s m" x="50" y="202" text-anchor="middle">0</text>
<text class="s m" x="410" y="202" text-anchor="middle">1</text>
<text class="h" x="20" y="220">3. multiply, then normalize</text>
<text class="s m" x="460" y="220" text-anchor="end">posterior</text>
<path class="ln" d="M40,284 H460"/>
<rect class="bx" x="50" y="284.0" width="28" height="0.0"/>
<rect class="bx" x="86" y="279.8" width="28" height="4.2"/>
<rect class="bx" x="122" y="257.6" width="28" height="26.4"/>
<rect class="bxa" x="158" y="238.0" width="28" height="46.0"/>
<rect class="bx" x="194" y="241.6" width="28" height="42.4"/>
<rect class="bx" x="230" y="259.9" width="28" height="24.1"/>
<rect class="bx" x="266" y="275.6" width="28" height="8.4"/>
<rect class="bx" x="302" y="282.4" width="28" height="1.6"/>
<rect class="bx" x="338" y="283.9" width="28" height="0.1"/>
<rect class="bx" x="374" y="284.0" width="28" height="0.0"/>
<rect class="bx" x="410" y="284.0" width="28" height="0.0"/>
<text class="s m" x="50" y="300" text-anchor="middle">0</text>
<text class="s m" x="410" y="300" text-anchor="middle">1</text>
<text class="s m" x="240" y="300" text-anchor="middle">θ = click rate, grid step 0.1</text>
<text class="s m" x="20" y="312">step 0.1: mean 0.357, same as exact Beta(5,9).</text>
<text class="s m" x="20" y="328">step 0.01: same mean, tighter tails.</text>
</svg>
<figcaption>Grid approximation: evaluate prior and likelihood on a grid, multiply, then divide by the sum. The highlighted bar is θ = 0.3.</figcaption>
</figure>

Cost: m points per dimension, m^d total. 100 points for 10 parameters is 100^10 = 10^20, impossible. That is why real models move to MCMC or VI. The grid is still the clearest way to learn, and a good sanity check for a sampler on a small problem.

Practical tips:

- Work on the log scale; never exponentiate before subtracting the max.
- Put the grid where the mass is; check the posterior is ~0 at both edges, otherwise you truncated mass.
- A grid represents skew and multiple modes exactly, unlike a Laplace approximation.
- Vectorize with numpy; 10k points is nothing.

## Conjugate Priors — The Algebraic Shortcut

A prior family is conjugate to a likelihood if the posterior stays in the same family. The update then reduces to arithmetic on hyperparameters.

| Likelihood | Conjugate prior | Posterior |
|---|---|---|
| Bernoulli / Binomial(n, θ) | Beta(α, β) | Beta(α + k, β + n − k) |
| Poisson(λ) | Gamma(shape α, rate β) | Gamma(α + Σx, β + n) |
| Multinomial(θ) | Dirichlet(α) | Dirichlet(α + counts) |
| Normal, σ² known | Normal(μ₀, σ₀²) | Normal(μ₁, σ₁²) |
| Normal, μ and σ² unknown | Normal–Inverse-Gamma | Normal–Inverse-Gamma |
| Exponential(λ) | Gamma | Gamma(α + n, β + Σx) |

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A map of conjugate pairs: binomial with Beta, Poisson with Gamma, normal with known variance with Normal, multinomial with Dirichlet, and normal with unknown mean and variance with Normal-Inverse-Gamma. In each row the posterior has the same family with parameters increased by the data counts.">
<text class="h" x="20" y="22">Conjugate pairs: posterior stays in the family</text>
<text class="s m" x="90" y="46" text-anchor="middle">likelihood</text>
<text class="s m" x="240" y="46" text-anchor="middle">prior</text>
<text class="s m" x="390" y="46" text-anchor="middle">posterior</text>
<rect class="bx" x="20" y="56" width="140" height="34" rx="5"/>
<text class="s mono" x="90" y="78" text-anchor="middle">Binomial</text>
<rect class="bxa" x="170" y="56" width="140" height="34" rx="5"/>
<text class="s mono" x="240" y="78" text-anchor="middle">Beta(α,β)</text>
<rect class="bxo" x="320" y="56" width="140" height="34" rx="5"/>
<text class="s mono" x="390" y="78" text-anchor="middle">Beta(α+k, β+n−k)</text>
<path class="ln" d="M160,73 H170 M310,73 H320"/>
<rect class="bx" x="20" y="102" width="140" height="34" rx="5"/>
<text class="s mono" x="90" y="124" text-anchor="middle">Poisson</text>
<rect class="bxa" x="170" y="102" width="140" height="34" rx="5"/>
<text class="s mono" x="240" y="124" text-anchor="middle">Gamma(α,β)</text>
<rect class="bxo" x="320" y="102" width="140" height="34" rx="5"/>
<text class="s mono" x="390" y="124" text-anchor="middle">Gamma(α+Σx, β+n)</text>
<path class="ln" d="M160,119 H170 M310,119 H320"/>
<rect class="bx" x="20" y="148" width="140" height="34" rx="5"/>
<text class="s mono" x="90" y="170" text-anchor="middle">Normal, known σ²</text>
<rect class="bxa" x="170" y="148" width="140" height="34" rx="5"/>
<text class="s mono" x="240" y="170" text-anchor="middle">Normal(μ₀,σ₀²)</text>
<rect class="bxo" x="320" y="148" width="140" height="34" rx="5"/>
<text class="s mono" x="390" y="170" text-anchor="middle">Normal(μ₁, σ₁²)</text>
<path class="ln" d="M160,165 H170 M310,165 H320"/>
<rect class="bx" x="20" y="194" width="140" height="34" rx="5"/>
<text class="s mono" x="90" y="216" text-anchor="middle">Multinomial</text>
<rect class="bxa" x="170" y="194" width="140" height="34" rx="5"/>
<text class="s mono" x="240" y="216" text-anchor="middle">Dirichlet(α)</text>
<rect class="bxo" x="320" y="194" width="140" height="34" rx="5"/>
<text class="s mono" x="390" y="216" text-anchor="middle">Dirichlet(α+counts)</text>
<path class="ln" d="M160,211 H170 M310,211 H320"/>
<rect class="bx" x="20" y="240" width="140" height="34" rx="5"/>
<text class="s mono" x="90" y="262" text-anchor="middle">Normal, μ and σ²</text>
<rect class="bxa" x="170" y="240" width="140" height="34" rx="5"/>
<text class="s mono" x="240" y="262" text-anchor="middle">Normal–InvGamma</text>
<rect class="bxo" x="320" y="240" width="140" height="34" rx="5"/>
<text class="s mono" x="390" y="262" text-anchor="middle">Normal–InvGamma</text>
<text class="s m" x="20" y="300">update = add the data&#8217;s sufficient statistics</text>
<text class="s m" x="20" y="316">to the prior&#8217;s pseudo-counts.</text>
</svg>
<figcaption>One row per workhorse pair: pick the likelihood, read the prior, add counts to get the posterior.</figcaption>
</figure>

### Conjugate priors ⭐

Why it works: these likelihoods are exponential families, p(x | θ) = h(x) exp(η(θ)·T(x) − A(θ)), and the conjugate prior has the same kernel with hyperparameters in place of the sufficient statistics T(x). The posterior hyperparameters are prior + data.

Interpretation: hyperparameters are pseudo-observations. Beta(α, β) behaves like α − 1 hits and β − 1 misses for the mode, or α hits and β misses for the mean. That is why Beta(1, 1) is add-one smoothing, and why the rule of succession (k + 1)/(n + 2) is the posterior mean under a flat prior.

Normal–Normal detail: prior N(μ₀, σ₀²), n observations with known σ²:

```text
precision  1/σ₁² = 1/σ₀² + n/σ²
mean       μ₁ = (μ₀/σ₀² + n x̄/σ²) / (1/σ₀² + n/σ²)
```

The posterior mean is a weighted average of the prior mean and the sample mean, with weights equal to precisions. As n grows, μ₁ → x̄ and σ₁² → σ²/n, matching the MLE and its standard error. Shrinkage: the estimate is pulled toward μ₀, more so when σ₀² is small or n is small. Ridge regression is this idea applied to all coefficients at once, and MAP with a Gaussian prior is exactly Ridge.

Gamma–Poisson detail: Gamma(α, β) plus n Poisson observations summing to S gives Gamma(α + S, β + n), mean (α + S)/(β + n): the sample rate S/n shrunk toward the prior rate α/β with weight n/(β + n).

Limits: conjugacy exists only for special pairs. It fails for neural networks, logistic regression with a non-Gaussian prior, hierarchical models with unknown hyperparameters, and most real generative models. Then you need grid, Laplace, MCMC or VI. But conjugacy remains a building block: Gibbs sampling updates one conjugate block at a time, variational updates are often conjugate, empirical Bayes tunes hyperparameters by maximizing the marginal likelihood, and a conjugate solution is the first unit test for any sampler.

## What to remember in practice

1. posterior ∝ likelihood × prior; normalize at the end.
2. Update sequentially; store sufficient statistics, not data.
3. Conjugate if you can, grid if you must, MCMC/VI if it is big.
4. Always check the prior predictive and the posterior predictive.
5. Report a distribution or an interval, not just a point.
6. Check prior sensitivity; with little data the prior is the answer.
7. The evidence (marginal likelihood) is only needed for model comparison, and it is the hardest part to compute.

## Recall

1. With a Beta(α, β) prior and k successes in n trials, what is the posterior?
2. Why does updating in three batches give the same posterior as one batch?
3. What does the evidence p(D) do, and when do you actually need it?
4. Why does a grid die in high dimensions, and what replaces it?
5. Which prior turns MAP into Ridge regression? Into Lasso?

<details><summary>Answers</summary>

1. Beta(α + k, β + n − k).
2. Because p(θ | D1, D2) ∝ p(D2 | θ) p(D1 | θ) p(θ), and multiplication is associative; on the log scale the log-likelihoods add.
3. It normalizes the posterior. It is a constant in θ, so you can skip it for inference about θ; you need it for model comparison (Bayes factors) and for prior predictive checks.
4. Cost grows like m^d. MCMC, variational inference, the Laplace approximation or ABC replace it.
5. A Gaussian prior (L2 penalty) gives Ridge; a Laplace prior (L1 penalty) gives Lasso.

</details>

## Sources

Primary:

- Bayes, T., communicated by R. Price (1763), "An Essay Towards Solving a Problem in the Doctrine of Chances", *Philosophical Transactions of the Royal Society*. https://www.york.ac.uk/depts/maths/histstat/bayes1763.pdf
- Laplace, P.-S. (1812), *Théorie analytique des probabilités*.
- Gelman, Carlin, Stern, Dunson, Vehtari, Rubin, *Bayesian Data Analysis*, 3rd ed., ch. 1–2. http://www.stat.columbia.edu/~gelman/book/
- MacKay, *Information Theory, Inference, and Learning Algorithms*, ch. 3. https://www.inference.org.uk/itprnn/book.pdf
- Downey, *Think Bayes 2*, ch. 2, 4, 13, 18. https://allendowney.github.io/ThinkBayes2/
- McElreath, *Statistical Rethinking*, 2nd ed., ch. 2 (grid approximation) and ch. 4.
- Kruschke, *Doing Bayesian Data Analysis*, ch. 2–6.
- Stan prior choice recommendations: https://github.com/stan-dev/stan/wiki/Prior-Choice-Recommendations
- Robert, *The Bayesian Choice*.

Reference articles read for this note:

- Wikipedia: Bayes' theorem; Bayesian inference; Prior probability; Posterior probability; Likelihood function; Marginal likelihood; Conjugate prior; Beta distribution; Beta-binomial distribution; Dirichlet distribution; Gamma distribution; Maximum a posteriori estimation; Credible interval; Bayes estimator; Empirical Bayes method; Bayesian hierarchical modeling; Bayes factor; Laplace's approximation; Markov chain Monte Carlo; Variational Bayesian methods; Posterior predictive distribution; Prior predictive distribution; Bayesian linear regression; Recursive Bayesian estimation; Kalman filter; Particle filter; Hidden Markov model; Exponential family; Sufficient statistic; Jeffreys prior; Shrinkage (statistics); Stein's example; Rule of succession; Additive smoothing; Naive Bayes spam filtering; Thompson sampling; Base rate fallacy; Principle of indifference; Likelihood principle.

Computed for this note:

- Beta(5, 9): mean 0.35714, 95% interval [0.13858, 0.61426].
- Beta(25, 59): mean 0.29762, 95% interval [0.20531, 0.39906].
- Grid 0 to 1 step 0.1, Beta(2, 2) prior, 3 hits in 10: posterior mean 0.35706. Step 0.01: 95% interval [0.14, 0.61].
- Sequential (2+3+6+14, 2+7+14+36) = (25, 59) = batch (2+23, 2+57).
