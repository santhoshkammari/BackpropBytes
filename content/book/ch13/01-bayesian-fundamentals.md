# Bayesian Fundamentals

*Bayes’ Theorem · Priors · Posteriors · Bayesian Updating*

## Idea
Bayes' theorem turns a prior belief plus new data into a posterior belief. You get an answer and a measure of how much to trust it.

## Picture
```mermaid
flowchart LR
    accTitle: Bayesian Fundamentals
    accDescr: Flowchart: Prior P(θ) belief before data; Multiply; Likelihood P(D given θ) how well θ explains data; Divide by evidence P(D); Posterior P(θ given D) updated belief; Point ...
  P["Prior P(θ)<br/>belief before data"] --> M["Multiply"]
  L["Likelihood P(D given θ)<br/>how well θ explains data"] --> M
  M --> N["Divide by evidence P(D)"]
  N --> Q["Posterior P(θ given D)<br/>updated belief"]
  Q -->|"next batch of data"| P
  Q --> E["Point estimate<br/>MAP / mean / median"]
  Q --> C["Credible interval"]
  Q --> D["Decision<br/>minimize expected loss"]
```

Maximum likelihood gives single number — answer. Bayesian inference gives distribution — answer plus trust measure. Difference matters when decision happens under uncertainty. Build machinery from scratch.

Bayesian inference updates beliefs using new evidence. Thomas Bayes formalized it in 1760s (published posthumously). Pierre-Simon Laplace developed it independently. Today it powers spam filters, A/B testing, Gaussian processes, probabilistic programming. Core question: “Given what I’ve seen, what should I believe now?”

## Two Camps of Probability

Before Bayesian inference, face old statistics fight: what does “probability” mean?

Imagine coin in hand. **Frequentists** say heads probability is 0.5 because ten thousand flips give about half heads. Probability is property of coin and flipping process. Long-run frequency. Coin does not care what you think.

**Bayesians** say probability is degree of belief. Before flip, heads and tails look equally likely. After ten flips with eight heads, belief shifts. Coin did not change. Knowledge changed. Probability lives in your head, not coin.

First read felt like philosophy, not math. “Degree of belief” sounded mushy. Useful mush. It lets you start with imperfect knowledge, add evidence as it arrives, and keep calibrated picture of what you know and do not know. Frequentist statistics cannot do that same way.

That is Bayesian promise. Now build machinery to make it work.

## Flipping the Question

Tiny scenario. You run website and test new green button against current blue button. Question: if someone clicked, was button more likely green or blue?

Known facts. 30% of visitors see green button. 10% of green viewers click. 4% of blue viewers click. Someone clicked. Which button were they probably seeing?

Gut says green — higher click rate. But 70% of visitors see blue. Many more blue viewers. So which button makes more clickers?

Count it. Imagine 1000 visitors. 300 see green; 10% click: 30 clickers. 700 see blue; 4% click: 28 clickers. Total clickers: 58. Green made 30 of them. So given click, probability it came from green is 30/58, about 52%. Not slam dunk gut predicted.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Tree of 1000 visitors: 300 see green and 30 of them click; 700 see blue and 28 click. Of 58 clickers, 30 came from green, so the chance is 30 over 58, about 52 percent."><title>Tree of 1000 visitors: 300 see green and 30 of them click; 700 see blue and 28 click. Of 58 clickers, 30 came from green, so the chance is 30 over 58, about 52 percent.</title><desc>Count clickers on each branch: 30 green and 28 blue, so a click points to green only 30 times in 58.</desc>
<defs><marker id="b1301aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1301ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="165" y="10" width="150" height="34" rx="5"/>
<text x="240" y="32" text-anchor="middle">1000 visitors</text>
<rect class="bxa" x="40" y="84" width="160" height="34" rx="5"/>
<text x="120" y="106" text-anchor="middle">300 see green</text>
<rect class="bx" x="280" y="84" width="160" height="34" rx="5"/>
<text x="360" y="106" text-anchor="middle">700 see blue</text>
<path class="la" d="M205,44 L132,82" marker-end="url(#b1301aa)"/>
<path class="ln" d="M275,44 L348,82" marker-end="url(#b1301ab)"/>
<text class="s ac" x="150" y="62" text-anchor="end">30%</text>
<text class="s m" x="330" y="62">70%</text>
<rect class="bxa" x="20" y="160" width="96" height="34" rx="5"/>
<text class="s" x="68" y="182" text-anchor="middle">30 click</text>
<rect class="bx" x="124" y="160" width="96" height="34" rx="5"/>
<text class="s m" x="172" y="182" text-anchor="middle">270 no click</text>
<rect class="bx" x="262" y="160" width="96" height="34" rx="5"/>
<text class="s" x="310" y="182" text-anchor="middle">28 click</text>
<rect class="bx" x="366" y="160" width="96" height="34" rx="5"/>
<text class="s m" x="414" y="182" text-anchor="middle">672 no click</text>
<path class="la" d="M100,118 L72,158" marker-end="url(#b1301aa)"/>
<path class="ln" d="M140,118 L168,158" marker-end="url(#b1301ab)"/>
<path class="ln" d="M340,118 L312,158" marker-end="url(#b1301ab)"/>
<path class="ln" d="M380,118 L410,158" marker-end="url(#b1301ab)"/>
<text class="s ac" x="80" y="142" text-anchor="end">10%</text>
<text class="s m" x="320" y="142" text-anchor="end">4%</text>
<rect class="bxa" x="40" y="236" width="206.897" height="34"/>
<rect class="bx" x="246.897" y="236" width="193.103" height="34"/>
<text class="s" x="143.448" y="258" text-anchor="middle">30 from green</text>
<text class="s" x="343.448" y="258" text-anchor="middle">28 from blue</text>
<path class="la" d="M68,194 L100,234" marker-end="url(#b1301aa)"/>
<path class="ln" d="M310,194 L330,234" marker-end="url(#b1301ab)"/>
<text class="s m" x="240" y="226" text-anchor="middle">all 58 clickers</text>
<text class="h ac" x="240" y="302" text-anchor="middle">P(green | click) = 30/58 ≈ 52%</text>
</svg>
<figcaption>Count clickers on each branch: 30 green and 28 blue, so a click points to green only 30 times in 58.</figcaption>
</figure>

No formula used. We counted. What we computed has name: **Bayes’ theorem**. We took hard question (“given click, which button?”) and split it into measurable pieces (“given each button, how often do people click?” and “how often does each button appear?”). Counting approach *is* theorem. Formula is counting, compressed.

## The Four Characters

Bayes’ theorem has four moving parts. Each part has job. Understanding jobs is whole game.

```text
P(θ | D) = P(D | θ) × P(θ) / P(D)

posterior = likelihood × prior / evidence
```

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Bayes theorem with the click numbers: posterior 0.52 equals likelihood 0.10 times prior 0.30 divided by evidence 0.058."><title>Bayes theorem with the click numbers: posterior 0.52 equals likelihood 0.10 times prior 0.30 divided by evidence 0.058.</title><desc>The four parts of Bayes on the click example; the evidence is the likelihood averaged over both buttons, weighted by the prior.</desc>
<rect class="bxo" x="10" y="92" width="130" height="62" rx="5"/>
<text class="s m" x="75" y="111" text-anchor="middle">posterior</text>
<text class="s mono" x="75" y="128" text-anchor="middle">P(green|click)</text>
<text class="ok" x="75" y="145" text-anchor="middle">≈ 0.52</text>
<text class="l" x="157" y="129" text-anchor="middle">=</text>
<rect class="bxa" x="175" y="20" width="136" height="62" rx="5"/>
<text class="s m" x="243" y="39" text-anchor="middle">likelihood</text>
<text class="s mono" x="243" y="56" text-anchor="middle">P(click|green)</text>
<text class="ac" x="243" y="73" text-anchor="middle">= 0.10</text>
<text class="l" x="322" y="57" text-anchor="middle">×</text>
<rect class="bxa" x="334" y="20" width="136" height="62" rx="5"/>
<text class="s m" x="402" y="39" text-anchor="middle">prior</text>
<text class="s mono" x="402" y="56" text-anchor="middle">P(green)</text>
<text class="ac" x="402" y="73" text-anchor="middle">= 0.30</text>
<path class="la" d="M175,121 H470"/>
<rect class="bx" x="247" y="160" width="150" height="62" rx="5"/>
<text class="s m" x="322" y="179" text-anchor="middle">evidence</text>
<text class="s mono" x="322" y="196" text-anchor="middle">P(click)</text>
<text x="322" y="213" text-anchor="middle">= 0.058</text>
<text class="s mono" x="20" y="250">evidence = 0.30 × 0.10 + 0.70 × 0.04 = 0.058</text>
<text class="s mono ok" x="20" y="270">posterior = 0.030 / 0.058 ≈ 0.52</text>
</svg>
<figcaption>The four parts of Bayes on the click example; the evidence is the likelihood averaged over both buttons, weighted by the prior.</figcaption>
</figure>

Meet them one at time with button example. Let θ be “click-through rate of green button” and D be “click data we observed.” **Prior**, P(θ), is belief about click-through rate before experiment. Maybe past green buttons converted between 5% and 15%. That prior knowledge goes here. Think starting position on map — exact spot unknown, rough neighborhood known.

**Likelihood**, P(D|θ), measures how well each possible click-through rate explains observed data. If θ were 10%, how probable are observed clicks? If θ were 2%? Likelihood scores each candidate θ by how well it predicts observations. Same likelihood frequentists maximize in MLE (Maximum Likelihood Estimation). Bayesians and frequentists agree on this piece completely.

**Evidence**, P(D), is probability of seeing this data regardless of θ. It averages likelihood across all possible θ values, weighted by prior. Normalizing constant — makes posterior add up to one. Key point: for most practical problems, you do not need to compute it. Posterior is *proportional* to likelihood times prior, and that is often enough.

**Posterior**, P(θ|D), is payoff. Updated belief after seeing data. It combines prior knowledge with evidence from experiment. In map analogy, prior was rough location, likelihood was GPS signal, posterior is refined position — sharper than either alone.

That is it. Four characters. Rest of section makes them practical.

## Our First Bayesian Update

Get concrete. Back to website. You launched new green “Sign Up” button and want true click-through rate θ. No historical data for this exact button, but past experiments say signup button click-through rates hover around 5% to 15%. So prior belief about θ centers near 10%, with some spread.

Now 20 visitors see green button. 4 click. Observed click rate is 20%. Should you believe true rate is 20%?

Probably not. Twenty visitors is tiny sample. Prior knowledge says rates like 20% are unusual for signup buttons. Bayesian update pulls estimate between prior (around 10%) and raw data (20%), weighted by how much data you have.

With only 20 visitors, prior pulls hard. Posterior might land around 12–14%. If you saw 4 clicks in 20 visits *and* another 15 clicks in next 100 visits (19 clicks total in 120 visits, about 16%), data would start to dominate and posterior would move toward observed rate.

Core Bayesian dynamic: posterior is compromise between prior and data. Little data, prior matters a lot. Lots of data, data overwhelms prior. Given enough evidence, Bayesians and frequentists converge on same answer. Prior is like rubber band tied to starting belief — it pulls hard when data is scarce, then stretches and loosens as evidence accumulates.

Rubber band analogy comes back. Keep it in mind.

## Conjugate Priors — The Algebraic Shortcut

Problem exists. Computing posterior requires denominator integral — evidence P(D). For most real problems, integral has no closed-form solution. You need numerical methods, sampling, or approximations. Fine for concept. Headache for paper math or fast production updates.

Escape hatch exists. For certain prior-likelihood combinations, posterior has same mathematical form as prior, with updated parameters. Start with one distribution family, see data, end with same family — new numbers plugged in. No integrals needed. Algebra works.

Prior with this property is called **conjugate prior** for that likelihood. “Conjugate” means “paired with” — prior and likelihood form matched set that gives clean posterior.

Most important conjugate pairs look like this. Coin-flip data (Bernoulli or Binomial likelihood) pairs with Beta distribution. Normally distributed data with known variance pairs with another Normal. Event counts (Poisson likelihood) pair with Gamma distribution. Category proportions (Multinomial likelihood) pair with Dirichlet.

Same update pattern each time: take prior parameters, add something from data, get posterior parameters. No sampling. No optimization. Arithmetic.

Limitation is real. Conjugate priors exist only for certain likelihood-prior pairs. If model is neural network, or likelihood is exotic, no conjugate shortcut exists. You need heavier tools from later sections — MCMC, variational inference, and friends. But for many practical problems, conjugacy is enough.

## The Beta-Binomial, Step by Step

Beta-Binomial is workhorse of Bayesian inference. It is conjugate pair you will use most in practice, and easiest pair to understand fully. Build it from nothing.

Scenario: still testing green signup button. You want θ, true probability that visitor clicks. Data is binary — each visitor either clicks (success) or does not (failure). That makes likelihood Binomial.

Beta distribution lives on interval [0, 1], exact range of probability. It has two parameters, α and β. Intuition: α counts “imaginary successes already seen,” and β counts “imaginary failures already seen.” Beta(1, 1) is flat — every θ value from 0 to 1 is equally likely. That is “I have no idea” prior. Beta(10, 10) peaks at 0.5 — you are fairly confident rate is near 50%, as if 10 heads and 10 tails were already seen. Beta(2, 8) peaks near 0.125 — belief says rate is low.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Three Beta curves over theta from 0 to 1: Beta(1,1) is flat at height 1, Beta(10,10) peaks at 0.5, Beta(2,8) peaks near 0.125."><title>Three Beta curves over theta from 0 to 1: Beta(1,1) is flat at height 1, Beta(10,10) peaks at 0.5, Beta(2,8) peaks near 0.125.</title><desc>Alpha and beta act like counts of past successes and failures: they set where the curve peaks and how sharp it is.</desc>
<path class="ln" d="M56,20 V230 H462"/>
<path class="ln" d="M56.0,230 v5"/>
<text class="s m" x="56" y="250" text-anchor="middle">0</text>
<path class="ln" d="M136.0,230 v5"/>
<text class="s m" x="136" y="250" text-anchor="middle">0.2</text>
<path class="ln" d="M216.0,230 v5"/>
<text class="s m" x="216" y="250" text-anchor="middle">0.4</text>
<path class="ln" d="M296.0,230 v5"/>
<text class="s m" x="296" y="250" text-anchor="middle">0.6</text>
<path class="ln" d="M376.0,230 v5"/>
<text class="s m" x="376" y="250" text-anchor="middle">0.8</text>
<path class="ln" d="M456.0,230 v5"/>
<text class="s m" x="456" y="250" text-anchor="middle">1</text>
<path class="ln" d="M51,180.0 h5"/>
<text class="s m" x="47" y="184" text-anchor="end">1</text>
<path class="ln" d="M51,130.0 h5"/>
<text class="s m" x="47" y="134" text-anchor="end">2</text>
<path class="ln" d="M51,80.0 h5"/>
<text class="s m" x="47" y="84" text-anchor="end">3</text>
<path class="ln" d="M51,30.0 h5"/>
<text class="s m" x="47" y="34" text-anchor="end">4</text>
<text class="s m" x="14" y="22">density</text>
<text class="s m" x="256" y="272" text-anchor="middle">θ = click rate</text>
<path class="ln dash" d="M56.0,180.0 L156.0,180.0 L256.0,180.0 L356.0,180.0 L456.0,180.0"/>
<path class="la" d="M56.4,230.0 L59.7,230.0 L63.1,230.0 L66.4,230.0 L69.7,230.0 L73.0,230.0 L76.4,230.0 L79.7,230.0 L83.0,230.0 L86.3,230.0 L89.7,230.0 L93.0,230.0 L96.3,230.0 L99.6,230.0 L103.0,229.9 L106.3,229.9 L109.6,229.8 L113.0,229.7 L116.3,229.6 L119.6,229.4 L122.9,229.1 L126.3,228.7 L129.6,228.2 L132.9,227.6 L136.2,226.8 L139.6,225.8 L142.9,224.5 L146.2,223.0 L149.5,221.2 L152.9,219.1 L156.2,216.6 L159.5,213.8 L162.9,210.5 L166.2,206.8 L169.5,202.7 L172.8,198.1 L176.2,193.1 L179.5,187.6 L182.8,181.7 L186.1,175.4 L189.5,168.7 L192.8,161.7 L196.1,154.3 L199.4,146.8 L202.8,139.0 L206.1,131.2 L209.4,123.3 L212.8,115.5 L216.1,107.8 L219.4,100.3 L222.7,93.1 L226.1,86.3 L229.4,80.0 L232.7,74.2 L236.0,69.0 L239.4,64.5 L242.7,60.7 L246.0,57.7 L249.3,55.6 L252.7,54.2 L256.0,53.8 L259.3,54.2 L262.7,55.6 L266.0,57.7 L269.3,60.7 L272.6,64.5 L276.0,69.0 L279.3,74.2 L282.6,80.0 L285.9,86.3 L289.3,93.1 L292.6,100.3 L295.9,107.8 L299.2,115.5 L302.6,123.3 L305.9,131.2 L309.2,139.0 L312.6,146.8 L315.9,154.3 L319.2,161.7 L322.5,168.7 L325.9,175.4 L329.2,181.7 L332.5,187.6 L335.8,193.1 L339.2,198.1 L342.5,202.7 L345.8,206.8 L349.1,210.5 L352.5,213.8 L355.8,216.6 L359.1,219.1 L362.5,221.2 L365.8,223.0 L369.1,224.5 L372.4,225.8 L375.8,226.8 L379.1,227.6 L382.4,228.2 L385.7,228.7 L389.1,229.1 L392.4,229.4 L395.7,229.6 L399.0,229.7 L402.4,229.8 L405.7,229.9 L409.0,229.9 L412.4,230.0 L415.7,230.0 L419.0,230.0 L422.3,230.0 L425.7,230.0 L429.0,230.0 L432.3,230.0 L435.6,230.0 L439.0,230.0 L442.3,230.0 L445.6,230.0 L448.9,230.0 L452.3,230.0 L455.6,230.0"/>
<path class="lo" d="M56.4,226.4 L58.9,205.2 L61.4,185.9 L63.9,168.3 L66.4,152.3 L68.9,137.8 L71.4,124.9 L73.9,113.2 L76.4,102.9 L78.9,93.7 L81.3,85.7 L83.8,78.8 L86.3,72.8 L88.8,67.7 L91.3,63.6 L93.8,60.2 L96.3,57.5 L98.8,55.5 L101.3,54.2 L103.8,53.5 L106.3,53.3 L108.8,53.6 L111.3,54.4 L113.8,55.5 L116.3,57.1 L118.8,59.0 L121.3,61.2 L123.8,63.7 L126.3,66.4 L128.8,69.4 L131.2,72.5 L133.7,75.9 L136.2,79.3 L138.7,82.9 L141.2,86.7 L143.7,90.5 L146.2,94.3 L148.7,98.2 L151.2,102.2 L153.7,106.2 L156.2,110.2 L158.7,114.2 L161.2,118.2 L163.7,122.1 L166.2,126.1 L168.7,129.9 L171.2,133.8 L173.7,137.6 L176.2,141.3 L178.7,145.0 L181.2,148.5 L183.6,152.1 L186.1,155.5 L188.6,158.8 L191.1,162.1 L193.6,165.3 L196.1,168.4 L198.6,171.4 L201.1,174.3 L203.6,177.1 L206.1,179.8 L208.6,182.4 L211.1,185.0 L213.6,187.4 L216.1,189.8 L218.6,192.0 L221.1,194.2 L223.6,196.3 L226.1,198.3 L228.6,200.2 L231.0,202.0 L233.5,203.7 L236.0,205.4 L238.5,206.9 L241.0,208.4 L243.5,209.9 L246.0,211.2 L248.5,212.5 L251.0,213.7 L253.5,214.9 L256.0,215.9 L258.5,217.0 L261.0,217.9 L263.5,218.8 L266.0,219.7 L268.5,220.5 L271.0,221.2 L273.5,221.9 L276.0,222.6 L278.5,223.2 L280.9,223.8 L283.4,224.3 L285.9,224.8 L288.4,225.3 L290.9,225.7 L293.4,226.1 L295.9,226.4 L298.4,226.8 L300.9,227.1 L303.4,227.4 L305.9,227.6 L308.4,227.9 L310.9,228.1 L313.4,228.3 L315.9,228.5 L318.4,228.7 L320.9,228.8 L323.4,228.9 L325.9,229.1 L328.4,229.2 L330.9,229.3 L333.3,229.4 L335.8,229.4 L338.3,229.5 L340.8,229.6 L343.3,229.6 L345.8,229.7 L348.3,229.7 L350.8,229.8 L353.3,229.8 L355.8,229.8 L358.3,229.9 L360.8,229.9 L363.3,229.9 L365.8,229.9 L368.3,229.9 L370.8,229.9 L373.3,230.0 L375.8,230.0 L378.3,230.0 L380.8,230.0 L383.2,230.0 L385.7,230.0 L388.2,230.0 L390.7,230.0 L393.2,230.0 L395.7,230.0 L398.2,230.0 L400.7,230.0 L403.2,230.0 L405.7,230.0 L408.2,230.0 L410.7,230.0 L413.2,230.0 L415.7,230.0 L418.2,230.0 L420.7,230.0 L423.2,230.0 L425.7,230.0 L428.2,230.0 L430.6,230.0 L433.1,230.0 L435.6,230.0 L438.1,230.0 L440.6,230.0 L443.1,230.0 L445.6,230.0 L448.1,230.0 L450.6,230.0 L453.1,230.0 L455.6,230.0"/>
<text class="s m" x="456" y="172" text-anchor="end">Beta(1,1)</text>
<text class="s m" x="456" y="198" text-anchor="end">flat</text>
<text class="s ac" x="304" y="60">Beta(10,10)</text>
<text class="s ac" x="304" y="76">peak at 0.5</text>
<text class="s ok" x="124" y="42.5">Beta(2,8)</text>
<text class="s ok" x="124" y="58.5">peak near 0.125</text>
</svg>
<figcaption>Alpha and beta act like counts of past successes and failures: they set where the curve peaks and how sharp it is.</figcaption>
</figure>

Now magic. Suppose prior is Beta(α₀, β₀) and you observe k successes in n trials. Posterior is:

```text
Posterior = Beta(α₀ + k, β₀ + n - k)
```

That is it. Add successes to α. Add failures to β. Trace it with real numbers.

Start with Beta(2, 2). Gentle prior saying “rate is somewhere around 50%, but confidence is low.” Mean is α/(α+β) = 2/4 = 0.5. Think of it as 2 imaginary clicks and 2 imaginary non-clicks before experiment starts.

Day one: 10 visitors, 3 click. Update. α becomes 2 + 3 = 5. β becomes 2 + 7 = 9. Posterior is Beta(5, 9), with mean 5/14 ≈ 0.357. Raw data said 30% clicked, prior said 50%, posterior landed near 36% — compromise leaning toward data because 10 real observations beat 4 imaginary ones.

Day two: 20 more visitors, 6 click. Do not return to original prior. Use yesterday’s posterior as today’s prior. α becomes 5 + 6 = 11. β becomes 9 + 14 = 23. Posterior: Beta(11, 23), mean ≈ 0.324. With 30 real data points, prior influence is fading. Rubber band is stretching.

Day three: 50 visitors, 14 click. α = 11 + 14 = 25. β = 23 + 36 = 59. Posterior: Beta(25, 59), mean ≈ 0.298. After 80 observations, estimate settles near 30%. Original prior centered at 50% is barely detectable. Data did its job.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Posterior curves after each day: Beta(2,2), Beta(5,9), Beta(11,23), Beta(25,59). The curve narrows and moves toward 0.3, and the 95 percent interval shrinks from 0.09 to 0.91 down to 0.21 to 0.40."><title>Posterior curves after each day: Beta(2,2), Beta(5,9), Beta(11,23), Beta(25,59). The curve narrows and moves toward 0.3, and the 95 percent interval shrinks from 0.09 to 0.91 down to 0.21 to 0.40.</title><desc>Each day the curve gets taller and narrower, and its mean slides from 0.5 to about 0.3.</desc>
<path class="ln" d="M130,20 V200 H406"/>
<path class="ln" d="M130.0,200 v5"/>
<text class="s m" x="130" y="220" text-anchor="middle">0</text>
<path class="ln" d="M184.0,200 v5"/>
<text class="s m" x="184" y="220" text-anchor="middle">0.2</text>
<path class="ln" d="M238.0,200 v5"/>
<text class="s m" x="238" y="220" text-anchor="middle">0.4</text>
<path class="ln" d="M292.0,200 v5"/>
<text class="s m" x="292" y="220" text-anchor="middle">0.6</text>
<path class="ln" d="M346.0,200 v5"/>
<text class="s m" x="346" y="220" text-anchor="middle">0.8</text>
<path class="ln" d="M400.0,200 v5"/>
<text class="s m" x="400" y="220" text-anchor="middle">1</text>
<text class="s m" x="122" y="40" text-anchor="end">density</text>
<text class="s m" x="412" y="220">θ</text>
<path class="ln dash" d="M130.5,199.8 L131.9,199.2 L133.2,198.6 L134.6,198.0 L135.9,197.4 L137.3,196.9 L138.6,196.3 L140.0,195.7 L141.3,195.2 L142.6,194.6 L144.0,194.1 L145.3,193.6 L146.7,193.0 L148.0,192.5 L149.4,192.0 L150.7,191.5 L152.1,191.0 L153.4,190.5 L154.7,190.0 L156.1,189.5 L157.4,189.0 L158.8,188.6 L160.1,188.1 L161.5,187.6 L162.8,187.2 L164.2,186.7 L165.5,186.3 L166.8,185.9 L168.2,185.4 L169.5,185.0 L170.9,184.6 L172.2,184.2 L173.6,183.8 L174.9,183.4 L176.3,183.0 L177.6,182.6 L178.9,182.2 L180.3,181.8 L181.6,181.4 L183.0,181.1 L184.3,180.7 L185.7,180.4 L187.0,180.0 L188.4,179.7 L189.7,179.3 L191.0,179.0 L192.4,178.7 L193.7,178.4 L195.1,178.0 L196.4,177.7 L197.8,177.4 L199.1,177.1 L200.5,176.9 L201.8,176.6 L203.1,176.3 L204.5,176.0 L205.8,175.8 L207.2,175.5 L208.5,175.2 L209.9,175.0 L211.2,174.8 L212.6,174.5 L213.9,174.3 L215.2,174.1 L216.6,173.9 L217.9,173.6 L219.3,173.4 L220.6,173.2 L222.0,173.0 L223.3,172.9 L224.7,172.7 L226.0,172.5 L227.4,172.3 L228.7,172.2 L230.0,172.0 L231.4,171.9 L232.7,171.7 L234.1,171.6 L235.4,171.4 L236.8,171.3 L238.1,171.2 L239.5,171.1 L240.8,171.0 L242.1,170.9 L243.5,170.8 L244.8,170.7 L246.2,170.6 L247.5,170.5 L248.9,170.4 L250.2,170.4 L251.6,170.3 L252.9,170.2 L254.2,170.2 L255.6,170.1 L256.9,170.1 L258.3,170.1 L259.6,170.0 L261.0,170.0 L262.3,170.0 L263.7,170.0 L265.0,170.0 L266.3,170.0 L267.7,170.0 L269.0,170.0 L270.4,170.0 L271.7,170.1 L273.1,170.1 L274.4,170.1 L275.8,170.2 L277.1,170.2 L278.4,170.3 L279.8,170.4 L281.1,170.4 L282.5,170.5 L283.8,170.6 L285.2,170.7 L286.5,170.8 L287.9,170.9 L289.2,171.0 L290.5,171.1 L291.9,171.2 L293.2,171.3 L294.6,171.4 L295.9,171.6 L297.3,171.7 L298.6,171.9 L300.0,172.0 L301.3,172.2 L302.6,172.3 L304.0,172.5 L305.3,172.7 L306.7,172.9 L308.0,173.0 L309.4,173.2 L310.7,173.4 L312.1,173.6 L313.4,173.9 L314.8,174.1 L316.1,174.3 L317.4,174.5 L318.8,174.8 L320.1,175.0 L321.5,175.2 L322.8,175.5 L324.2,175.8 L325.5,176.0 L326.9,176.3 L328.2,176.6 L329.5,176.9 L330.9,177.1 L332.2,177.4 L333.6,177.7 L334.9,178.0 L336.3,178.4 L337.6,178.7 L339.0,179.0 L340.3,179.3 L341.6,179.7 L343.0,180.0 L344.3,180.4 L345.7,180.7 L347.0,181.1 L348.4,181.4 L349.7,181.8 L351.1,182.2 L352.4,182.6 L353.7,183.0 L355.1,183.4 L356.4,183.8 L357.8,184.2 L359.1,184.6 L360.5,185.0 L361.8,185.4 L363.2,185.9 L364.5,186.3 L365.8,186.7 L367.2,187.2 L368.5,187.6 L369.9,188.1 L371.2,188.6 L372.6,189.0 L373.9,189.5 L375.3,190.0 L376.6,190.5 L377.9,191.0 L379.3,191.5 L380.6,192.0 L382.0,192.5 L383.3,193.0 L384.7,193.6 L386.0,194.1 L387.4,194.6 L388.7,195.2 L390.0,195.7 L391.4,196.3 L392.7,196.9 L394.1,197.4 L395.4,198.0 L396.8,198.6 L398.1,199.2 L399.5,199.8"/>
<path class="ln" d="M130.5,200.0 L131.9,200.0 L133.2,200.0 L134.6,200.0 L135.9,200.0 L137.3,199.9 L138.6,199.9 L140.0,199.8 L141.3,199.7 L142.6,199.6 L144.0,199.4 L145.3,199.2 L146.7,198.9 L148.0,198.5 L149.4,198.1 L150.7,197.6 L152.1,197.1 L153.4,196.5 L154.7,195.8 L156.1,195.0 L157.4,194.2 L158.8,193.3 L160.1,192.3 L161.5,191.2 L162.8,190.0 L164.2,188.8 L165.5,187.5 L166.8,186.2 L168.2,184.8 L169.5,183.3 L170.9,181.8 L172.2,180.3 L173.6,178.7 L174.9,177.0 L176.3,175.3 L177.6,173.7 L178.9,171.9 L180.3,170.2 L181.6,168.5 L183.0,166.8 L184.3,165.0 L185.7,163.3 L187.0,161.6 L188.4,160.0 L189.7,158.3 L191.0,156.7 L192.4,155.2 L193.7,153.6 L195.1,152.2 L196.4,150.8 L197.8,149.4 L199.1,148.1 L200.5,146.9 L201.8,145.7 L203.1,144.6 L204.5,143.6 L205.8,142.7 L207.2,141.9 L208.5,141.1 L209.9,140.4 L211.2,139.8 L212.6,139.3 L213.9,138.9 L215.2,138.5 L216.6,138.3 L217.9,138.1 L219.3,138.0 L220.6,138.0 L222.0,138.1 L223.3,138.3 L224.7,138.5 L226.0,138.8 L227.4,139.2 L228.7,139.7 L230.0,140.2 L231.4,140.8 L232.7,141.5 L234.1,142.2 L235.4,143.0 L236.8,143.8 L238.1,144.7 L239.5,145.7 L240.8,146.7 L242.1,147.7 L243.5,148.8 L244.8,149.9 L246.2,151.0 L247.5,152.2 L248.9,153.4 L250.2,154.6 L251.6,155.9 L252.9,157.1 L254.2,158.4 L255.6,159.7 L256.9,160.9 L258.3,162.2 L259.6,163.5 L261.0,164.8 L262.3,166.1 L263.7,167.3 L265.0,168.6 L266.3,169.8 L267.7,171.1 L269.0,172.3 L270.4,173.5 L271.7,174.6 L273.1,175.8 L274.4,176.9 L275.8,178.0 L277.1,179.1 L278.4,180.2 L279.8,181.2 L281.1,182.2 L282.5,183.1 L283.8,184.1 L285.2,185.0 L286.5,185.8 L287.9,186.7 L289.2,187.5 L290.5,188.3 L291.9,189.0 L293.2,189.7 L294.6,190.4 L295.9,191.1 L297.3,191.7 L298.6,192.3 L300.0,192.8 L301.3,193.4 L302.6,193.9 L304.0,194.3 L305.3,194.8 L306.7,195.2 L308.0,195.6 L309.4,196.0 L310.7,196.3 L312.1,196.6 L313.4,196.9 L314.8,197.2 L316.1,197.5 L317.4,197.7 L318.8,197.9 L320.1,198.1 L321.5,198.3 L322.8,198.5 L324.2,198.7 L325.5,198.8 L326.9,198.9 L328.2,199.1 L329.5,199.2 L330.9,199.3 L332.2,199.4 L333.6,199.4 L334.9,199.5 L336.3,199.6 L337.6,199.6 L339.0,199.7 L340.3,199.7 L341.6,199.8 L343.0,199.8 L344.3,199.8 L345.7,199.9 L347.0,199.9 L348.4,199.9 L349.7,199.9 L351.1,199.9 L352.4,199.9 L353.7,200.0 L355.1,200.0 L356.4,200.0 L357.8,200.0 L359.1,200.0 L360.5,200.0 L361.8,200.0 L363.2,200.0 L364.5,200.0 L365.8,200.0 L367.2,200.0 L368.5,200.0 L369.9,200.0 L371.2,200.0 L372.6,200.0 L373.9,200.0 L375.3,200.0 L376.6,200.0 L377.9,200.0 L379.3,200.0 L380.6,200.0 L382.0,200.0 L383.3,200.0 L384.7,200.0 L386.0,200.0 L387.4,200.0 L388.7,200.0 L390.0,200.0 L391.4,200.0 L392.7,200.0 L394.1,200.0 L395.4,200.0 L396.8,200.0 L398.1,200.0 L399.5,200.0"/>
<path class="la" d="M130.5,200.0 L131.9,200.0 L133.2,200.0 L134.6,200.0 L135.9,200.0 L137.3,200.0 L138.6,200.0 L140.0,200.0 L141.3,200.0 L142.6,200.0 L144.0,200.0 L145.3,200.0 L146.7,200.0 L148.0,200.0 L149.4,200.0 L150.7,199.9 L152.1,199.9 L153.4,199.9 L154.7,199.8 L156.1,199.7 L157.4,199.5 L158.8,199.3 L160.1,199.1 L161.5,198.7 L162.8,198.3 L164.2,197.7 L165.5,197.0 L166.8,196.2 L168.2,195.2 L169.5,194.1 L170.9,192.7 L172.2,191.2 L173.6,189.4 L174.9,187.4 L176.3,185.1 L177.6,182.7 L178.9,180.0 L180.3,177.0 L181.6,173.9 L183.0,170.5 L184.3,167.0 L185.7,163.2 L187.0,159.4 L188.4,155.4 L189.7,151.3 L191.0,147.1 L192.4,143.0 L193.7,138.8 L195.1,134.7 L196.4,130.7 L197.8,126.8 L199.1,123.1 L200.5,119.5 L201.8,116.2 L203.1,113.2 L204.5,110.4 L205.8,107.9 L207.2,105.8 L208.5,104.0 L209.9,102.6 L211.2,101.6 L212.6,100.9 L213.9,100.6 L215.2,100.6 L216.6,101.0 L217.9,101.8 L219.3,102.9 L220.6,104.3 L222.0,106.1 L223.3,108.1 L224.7,110.3 L226.0,112.8 L227.4,115.6 L228.7,118.4 L230.0,121.5 L231.4,124.7 L232.7,127.9 L234.1,131.3 L235.4,134.7 L236.8,138.1 L238.1,141.5 L239.5,144.9 L240.8,148.3 L242.1,151.6 L243.5,154.8 L244.8,157.9 L246.2,161.0 L247.5,163.9 L248.9,166.7 L250.2,169.4 L251.6,172.0 L252.9,174.4 L254.2,176.7 L255.6,178.8 L256.9,180.8 L258.3,182.7 L259.6,184.4 L261.0,186.0 L262.3,187.5 L263.7,188.8 L265.0,190.1 L266.3,191.2 L267.7,192.2 L269.0,193.2 L270.4,194.0 L271.7,194.8 L273.1,195.4 L274.4,196.0 L275.8,196.6 L277.1,197.0 L278.4,197.5 L279.8,197.8 L281.1,198.1 L282.5,198.4 L283.8,198.7 L285.2,198.9 L286.5,199.0 L287.9,199.2 L289.2,199.3 L290.5,199.4 L291.9,199.5 L293.2,199.6 L294.6,199.7 L295.9,199.7 L297.3,199.8 L298.6,199.8 L300.0,199.9 L301.3,199.9 L302.6,199.9 L304.0,199.9 L305.3,199.9 L306.7,200.0 L308.0,200.0 L309.4,200.0 L310.7,200.0 L312.1,200.0 L313.4,200.0 L314.8,200.0 L316.1,200.0 L317.4,200.0 L318.8,200.0 L320.1,200.0 L321.5,200.0 L322.8,200.0 L324.2,200.0 L325.5,200.0 L326.9,200.0 L328.2,200.0 L329.5,200.0 L330.9,200.0 L332.2,200.0 L333.6,200.0 L334.9,200.0 L336.3,200.0 L337.6,200.0 L339.0,200.0 L340.3,200.0 L341.6,200.0 L343.0,200.0 L344.3,200.0 L345.7,200.0 L347.0,200.0 L348.4,200.0 L349.7,200.0 L351.1,200.0 L352.4,200.0 L353.7,200.0 L355.1,200.0 L356.4,200.0 L357.8,200.0 L359.1,200.0 L360.5,200.0 L361.8,200.0 L363.2,200.0 L364.5,200.0 L365.8,200.0 L367.2,200.0 L368.5,200.0 L369.9,200.0 L371.2,200.0 L372.6,200.0 L373.9,200.0 L375.3,200.0 L376.6,200.0 L377.9,200.0 L379.3,200.0 L380.6,200.0 L382.0,200.0 L383.3,200.0 L384.7,200.0 L386.0,200.0 L387.4,200.0 L388.7,200.0 L390.0,200.0 L391.4,200.0 L392.7,200.0 L394.1,200.0 L395.4,200.0 L396.8,200.0 L398.1,200.0 L399.5,200.0"/>
<path class="lo" d="M130.5,200.0 L131.9,200.0 L133.2,200.0 L134.6,200.0 L135.9,200.0 L137.3,200.0 L138.6,200.0 L140.0,200.0 L141.3,200.0 L142.6,200.0 L144.0,200.0 L145.3,200.0 L146.7,200.0 L148.0,200.0 L149.4,200.0 L150.7,200.0 L152.1,200.0 L153.4,200.0 L154.7,200.0 L156.1,200.0 L157.4,200.0 L158.8,200.0 L160.1,200.0 L161.5,200.0 L162.8,200.0 L164.2,199.9 L165.5,199.9 L166.8,199.8 L168.2,199.7 L169.5,199.5 L170.9,199.2 L172.2,198.7 L173.6,198.1 L174.9,197.2 L176.3,195.9 L177.6,194.3 L178.9,192.1 L180.3,189.4 L181.6,186.0 L183.0,181.9 L184.3,177.0 L185.7,171.2 L187.0,164.6 L188.4,157.1 L189.7,148.8 L191.0,139.7 L192.4,130.1 L193.7,120.0 L195.1,109.6 L196.4,99.2 L197.8,89.0 L199.1,79.2 L200.5,70.1 L201.8,61.8 L203.1,54.7 L204.5,48.8 L205.8,44.3 L207.2,41.4 L208.5,40.0 L209.9,40.2 L211.2,41.9 L212.6,45.2 L213.9,49.7 L215.2,55.5 L216.6,62.2 L217.9,69.9 L219.3,78.2 L220.6,86.9 L222.0,95.9 L223.3,105.0 L224.7,114.0 L226.0,122.8 L227.4,131.3 L228.7,139.3 L230.0,146.8 L231.4,153.8 L232.7,160.1 L234.1,165.9 L235.4,171.1 L236.8,175.6 L238.1,179.6 L239.5,183.1 L240.8,186.1 L242.1,188.6 L243.5,190.8 L244.8,192.6 L246.2,194.1 L247.5,195.3 L248.9,196.3 L250.2,197.1 L251.6,197.8 L252.9,198.3 L254.2,198.7 L255.6,199.0 L256.9,199.3 L258.3,199.4 L259.6,199.6 L261.0,199.7 L262.3,199.8 L263.7,199.8 L265.0,199.9 L266.3,199.9 L267.7,199.9 L269.0,200.0 L270.4,200.0 L271.7,200.0 L273.1,200.0 L274.4,200.0 L275.8,200.0 L277.1,200.0 L278.4,200.0 L279.8,200.0 L281.1,200.0 L282.5,200.0 L283.8,200.0 L285.2,200.0 L286.5,200.0 L287.9,200.0 L289.2,200.0 L290.5,200.0 L291.9,200.0 L293.2,200.0 L294.6,200.0 L295.9,200.0 L297.3,200.0 L298.6,200.0 L300.0,200.0 L301.3,200.0 L302.6,200.0 L304.0,200.0 L305.3,200.0 L306.7,200.0 L308.0,200.0 L309.4,200.0 L310.7,200.0 L312.1,200.0 L313.4,200.0 L314.8,200.0 L316.1,200.0 L317.4,200.0 L318.8,200.0 L320.1,200.0 L321.5,200.0 L322.8,200.0 L324.2,200.0 L325.5,200.0 L326.9,200.0 L328.2,200.0 L329.5,200.0 L330.9,200.0 L332.2,200.0 L333.6,200.0 L334.9,200.0 L336.3,200.0 L337.6,200.0 L339.0,200.0 L340.3,200.0 L341.6,200.0 L343.0,200.0 L344.3,200.0 L345.7,200.0 L347.0,200.0 L348.4,200.0 L349.7,200.0 L351.1,200.0 L352.4,200.0 L353.7,200.0 L355.1,200.0 L356.4,200.0 L357.8,200.0 L359.1,200.0 L360.5,200.0 L361.8,200.0 L363.2,200.0 L364.5,200.0 L365.8,200.0 L367.2,200.0 L368.5,200.0 L369.9,200.0 L371.2,200.0 L372.6,200.0 L373.9,200.0 L375.3,200.0 L376.6,200.0 L377.9,200.0 L379.3,200.0 L380.6,200.0 L382.0,200.0 L383.3,200.0 L384.7,200.0 L386.0,200.0 L387.4,200.0 L388.7,200.0 L390.0,200.0 L391.4,200.0 L392.7,200.0 L394.1,200.0 L395.4,200.0 L396.8,200.0 L398.1,200.0 L399.5,200.0"/>
<text class="s m" x="332.5" y="170">start</text>
<text class="s m" x="249.2" y="140">day 1</text>
<text class="s ac" x="243.1" y="102.6">day 2</text>
<text class="s ok" x="229" y="46">day 3</text>
<text class="h" x="20" y="250">95% interval</text>
<text class="h" x="470" y="250" text-anchor="end">mean</text>
<text class="s mono" x="20" y="282">Beta(2,2)</text>
<path class="ln" d="M155.4,278 H374.6 M155.4,273 v10 M374.6,273 v10"/>
<circle class="fm" cx="265" cy="278" r="4"/>
<text class="s m" x="470" y="282" text-anchor="end">0.500</text>
<text class="s mono" x="20" y="312">Beta(5,9)</text>
<path class="ln" d="M167.5,308 H295.8 M167.5,303 v10 M295.8,303 v10"/>
<circle class="fm" cx="226.39" cy="308" r="4"/>
<text class="s m" x="470" y="312" text-anchor="end">0.357</text>
<text class="s mono" x="20" y="342">Beta(11,23)</text>
<path class="la" d="M178.6,338 H261.5 M178.6,333 v10 M261.5,333 v10"/>
<circle class="fa" cx="217.48" cy="338" r="4"/>
<text class="s ac" x="470" y="342" text-anchor="end">0.324</text>
<text class="s mono" x="20" y="372">Beta(25,59)</text>
<path class="lo" d="M185.3,368 H237.7 M185.3,363 v10 M237.7,363 v10"/>
<circle class="fo" cx="210.46" cy="368" r="4"/>
<text class="s ok" x="470" y="372" text-anchor="end">0.298</text>
</svg>
<figcaption>Each day the curve gets taller and narrower, and its mean slides from 0.5 to about 0.3.</figcaption>
</figure>

Notice this: posterior mean, α/(α+β), is weighted average of prior mean and data proportion. Weights are effective sample sizes — prior pseudocounts versus real observation count. As real data accumulates, prior pseudocounts become negligible. That is why Bayesian and frequentist answers converge with enough data. Not coincidence. Arithmetic.

## Sequential Updating

Most elegant Bayesian property already appeared: today’s posterior becomes tomorrow’s prior. Worth pausing on why that matters.

In frequentist statistics, adding new data usually means re-analyzing everything from scratch. If data came in three batches, you combine all raw data and run test once. Worse, if you *peeked* after each batch — checked whether p-value was significant yet — you committed multiple testing. False positive rate inflates. Results stop being trustworthy at stated significance level.

Bayesian updating has no such problem. Posterior stays valid no matter when or how often you inspect it. Check after 10 visitors, after 50, after 200. Each time, posterior reflects all evidence seen so far. No corrections needed.

```python
from scipy import stats

alpha, beta_param = 2, 2    # prior: Beta(2, 2)

batches = [
    (3, 7),     # day 1: 3 clicks, 7 no-clicks
    (6, 14),    # day 2: 6 clicks, 14 no-clicks
    (14, 36),   # day 3: 14 clicks, 36 no-clicks
]
print(f"Start:       Beta({alpha}, {beta_param}), "
      f"mean = {alpha/(alpha+beta_param):.3f}")

for i, (hits, misses) in enumerate(batches, 1):
    alpha += hits
    beta_param += misses
    lo = stats.beta.ppf(0.025, alpha, beta_param)
    hi = stats.beta.ppf(0.975, alpha, beta_param)
    print(f"After day {i}: Beta({alpha}, {beta_param}), "
          f"mean = {alpha/(alpha+beta_param):.3f}, "
          f"95% interval = [{lo:.3f}, {hi:.3f}]")
```

Run this and interval shrinks with each batch. Estimate stabilizes. Punchline: exact same posterior appears whether you process all 80 observations at once or in three batches. Math does not care about schedule. That is why Bayesian methods fit A/B testing, online learning, and stream data settings.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: Beta(2,2) updated in three batches gives Beta(25,59). Right: Beta(2,2) updated once with all 23 clicks and 57 misses also gives Beta(25,59)."><title>Left: Beta(2,2) updated in three batches gives Beta(25,59). Right: Beta(2,2) updated once with all 23 clicks and 57 misses also gives Beta(25,59).</title><desc>Three small updates and one big update land on the same posterior, Beta(25, 59).</desc>
<defs><marker id="b1301ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">three batches</text>
<text class="h" x="360" y="22" text-anchor="middle">all at once</text>
<rect class="bx" x="60" y="36" width="120" height="34" rx="5"/>
<text class="mono" x="120" y="58" text-anchor="middle">Beta(2,2)</text>
<path class="la" d="M120,70 V94" marker-end="url(#b1301ea)"/>
<text class="s ac" x="132" y="87">day 1: +3, +7</text>
<rect class="bxa" x="60" y="96" width="120" height="34" rx="5"/>
<text class="mono" x="120" y="118" text-anchor="middle">Beta(5,9)</text>
<path class="la" d="M120,130 V154" marker-end="url(#b1301ea)"/>
<text class="s ac" x="132" y="147">day 2: +6, +14</text>
<rect class="bxa" x="60" y="156" width="120" height="34" rx="5"/>
<text class="mono" x="120" y="178" text-anchor="middle">Beta(11,23)</text>
<path class="la" d="M120,190 V220" marker-end="url(#b1301ea)"/>
<text class="s ac" x="132" y="210">day 3: +14, +36</text>
<rect class="bxo" x="60" y="222" width="120" height="34" rx="5"/>
<text class="mono" x="120" y="244" text-anchor="middle">Beta(25,59)</text>
<rect class="bx" x="300" y="36" width="120" height="34" rx="5"/>
<text class="mono" x="360" y="58" text-anchor="middle">Beta(2,2)</text>
<path class="la" d="M360,70 V220" marker-end="url(#b1301ea)"/>
<text class="s ac" x="372" y="140">+23, +57</text>
<text class="s m" x="372" y="158">(all 80)</text>
<rect class="bxo" x="300" y="222" width="120" height="34" rx="5"/>
<text class="mono" x="360" y="244" text-anchor="middle">Beta(25,59)</text>
<path class="lo dash" d="M182,239 H298"/>
<text class="s ok" x="240" y="278" text-anchor="middle">same posterior: mean ≈ 0.298</text>
<text class="s m" x="240" y="296" text-anchor="middle">pairs are (clicks, misses)</text>
</svg>
<figcaption>Three small updates and one big update land on the same posterior, Beta(25, 59).</figcaption>
</figure>

## MAP vs. MLE — The Regularization Secret

So far, we used full posterior distributions — whole curves describing uncertainty. Ideal case. But sometimes one number is needed. Point estimate. Best guess.

Two obvious ways extract number from posterior. **Maximum Likelihood Estimation (MLE)** ignores prior and asks: what parameter value makes observed data most probable? It maximizes P(D|θ). **Maximum A Posteriori (MAP)** asks different question: what parameter value is most probable given data and prior? It maximizes P(θ|D), which is proportional to P(D|θ) × P(θ).

Difference is prior term. This is where things get interesting.

Take log of MAP objective. You get: log P(D|θ) + log P(θ). First term is log-likelihood — same thing MLE maximizes. Second term is log-prior. If prior is Gaussian centered at zero — P(θ) ∝ exp(-θ²/2σ²) — then log P(θ) = -θ²/2σ² plus constant. That is L2 penalty on θ. MAP with Gaussian prior is *exactly* Ridge regression. Regularization strength λ equals 1/σ².

If prior is Laplace distribution instead — peaked at zero with heavier tails — then log P(θ) = -|θ|/b plus constant. That is L1 penalty. MAP with Laplace prior is *exactly* Lasso regression.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: a Gaussian prior; its negative log is a parabola, the L2 penalty of Ridge. Right: a Laplace prior; its negative log is a V shape, the L1 penalty of Lasso."><title>Left: a Gaussian prior; its negative log is a parabola, the L2 penalty of Ridge. Right: a Laplace prior; its negative log is a V shape, the L1 penalty of Lasso.</title><desc>Take minus the log of the prior and you get the penalty: a Gaussian gives the Ridge bowl, a Laplace gives the Lasso V.</desc>
<defs><marker id="b1301fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">Gaussian prior</text>
<path class="ln" d="M15,112 H225"/>
<path class="ln" d="M120,112 v4"/>
<path class="la" d="M18.0,111.2 L19.7,111.1 L21.4,111.0 L23.1,110.8 L24.8,110.6 L26.5,110.4 L28.2,110.2 L29.9,109.9 L31.6,109.6 L33.3,109.3 L35.0,108.9 L36.7,108.5 L38.4,108.1 L40.1,107.6 L41.8,107.0 L43.5,106.4 L45.2,105.8 L46.9,105.1 L48.6,104.3 L50.3,103.4 L52.0,102.5 L53.7,101.5 L55.4,100.5 L57.1,99.4 L58.8,98.1 L60.5,96.9 L62.2,95.5 L63.9,94.1 L65.6,92.5 L67.3,90.9 L69.0,89.3 L70.7,87.5 L72.4,85.7 L74.1,83.9 L75.8,81.9 L77.5,80.0 L79.2,77.9 L80.9,75.9 L82.6,73.8 L84.3,71.7 L86.0,69.5 L87.7,67.4 L89.4,65.3 L91.1,63.2 L92.8,61.2 L94.5,59.2 L96.2,57.2 L97.9,55.3 L99.6,53.5 L101.3,51.8 L103.0,50.2 L104.7,48.7 L106.4,47.4 L108.1,46.2 L109.8,45.1 L111.5,44.2 L113.2,43.4 L114.9,42.8 L116.6,42.3 L118.3,42.1 L120.0,42.0 L121.7,42.1 L123.4,42.3 L125.1,42.8 L126.8,43.4 L128.5,44.2 L130.2,45.1 L131.9,46.2 L133.6,47.4 L135.3,48.7 L137.0,50.2 L138.7,51.8 L140.4,53.5 L142.1,55.3 L143.8,57.2 L145.5,59.2 L147.2,61.2 L148.9,63.2 L150.6,65.3 L152.3,67.4 L154.0,69.5 L155.7,71.7 L157.4,73.8 L159.1,75.9 L160.8,77.9 L162.5,80.0 L164.2,81.9 L165.9,83.9 L167.6,85.7 L169.3,87.5 L171.0,89.3 L172.7,90.9 L174.4,92.5 L176.1,94.1 L177.8,95.5 L179.5,96.9 L181.2,98.1 L182.9,99.4 L184.6,100.5 L186.3,101.5 L188.0,102.5 L189.7,103.4 L191.4,104.3 L193.1,105.1 L194.8,105.8 L196.5,106.4 L198.2,107.0 L199.9,107.6 L201.6,108.1 L203.3,108.5 L205.0,108.9 L206.7,109.3 L208.4,109.6 L210.1,109.9 L211.8,110.2 L213.5,110.4 L215.2,110.6 L216.9,110.8 L218.6,111.0 L220.3,111.1 L222.0,111.2"/>
<text class="s m" x="224" y="128" text-anchor="end">θ</text>
<text class="s m" x="16" y="128">P(θ)</text>
<path class="ln" d="M120,134 V158" marker-end="url(#b1301fa)"/>
<text class="s m" x="128" y="151">−log</text>
<path class="ln" d="M15,268 H225"/>
<path class="lw" d="M18.0,169.0 L19.7,172.3 L21.4,175.5 L23.1,178.7 L24.8,181.8 L26.5,184.8 L28.2,187.8 L29.9,190.8 L31.6,193.6 L33.3,196.5 L35.0,199.2 L36.7,202.0 L38.4,204.6 L40.1,207.3 L41.8,209.8 L43.5,212.3 L45.2,214.8 L46.9,217.2 L48.6,219.5 L50.3,221.8 L52.0,224.0 L53.7,226.2 L55.4,228.3 L57.1,230.4 L58.8,232.4 L60.5,234.3 L62.2,236.2 L63.9,238.1 L65.6,239.8 L67.3,241.6 L69.0,243.2 L70.7,244.9 L72.4,246.4 L74.1,248.0 L75.8,249.4 L77.5,250.8 L79.2,252.2 L80.9,253.5 L82.6,254.7 L84.3,255.9 L86.0,257.0 L87.7,258.1 L89.4,259.1 L91.1,260.1 L92.8,261.0 L94.5,261.8 L96.2,262.6 L97.9,263.4 L99.6,264.0 L101.3,264.7 L103.0,265.2 L104.7,265.8 L106.4,266.2 L108.1,266.7 L109.8,267.0 L111.5,267.3 L113.2,267.6 L114.9,267.8 L116.6,267.9 L118.3,268.0 L120.0,268.0 L121.7,268.0 L123.4,267.9 L125.1,267.8 L126.8,267.6 L128.5,267.3 L130.2,267.0 L131.9,266.7 L133.6,266.2 L135.3,265.8 L137.0,265.2 L138.7,264.7 L140.4,264.0 L142.1,263.4 L143.8,262.6 L145.5,261.8 L147.2,261.0 L148.9,260.1 L150.6,259.1 L152.3,258.1 L154.0,257.0 L155.7,255.9 L157.4,254.7 L159.1,253.5 L160.8,252.2 L162.5,250.8 L164.2,249.4 L165.9,248.0 L167.6,246.4 L169.3,244.9 L171.0,243.2 L172.7,241.6 L174.4,239.8 L176.1,238.1 L177.8,236.2 L179.5,234.3 L181.2,232.4 L182.9,230.4 L184.6,228.3 L186.3,226.2 L188.0,224.0 L189.7,221.8 L191.4,219.5 L193.1,217.2 L194.8,214.8 L196.5,212.3 L198.2,209.8 L199.9,207.3 L201.6,204.6 L203.3,202.0 L205.0,199.2 L206.7,196.5 L208.4,193.6 L210.1,190.8 L211.8,187.8 L213.5,184.8 L215.2,181.8 L216.9,178.7 L218.6,175.5 L220.3,172.3 L222.0,169.0"/>
<text class="s wa" x="120" y="206" text-anchor="middle">penalty θ²/2σ²</text>
<text class="s" x="120" y="290" text-anchor="middle">Ridge, L2</text>
<text class="h" x="360" y="22" text-anchor="middle">Laplace prior</text>
<path class="ln" d="M255,112 H465"/>
<path class="ln" d="M360,112 v4"/>
<path class="la" d="M258.0,110.1 L259.7,110.0 L261.4,109.8 L263.1,109.7 L264.8,109.6 L266.5,109.4 L268.2,109.3 L269.9,109.1 L271.6,108.9 L273.3,108.7 L275.0,108.5 L276.7,108.3 L278.4,108.1 L280.1,107.8 L281.8,107.6 L283.5,107.3 L285.2,107.0 L286.9,106.7 L288.6,106.4 L290.3,106.0 L292.0,105.6 L293.7,105.3 L295.4,104.8 L297.1,104.4 L298.8,103.9 L300.5,103.4 L302.2,102.9 L303.9,102.3 L305.6,101.7 L307.3,101.1 L309.0,100.4 L310.7,99.7 L312.4,99.0 L314.1,98.1 L315.8,97.3 L317.5,96.4 L319.2,95.4 L320.9,94.4 L322.6,93.3 L324.3,92.1 L326.0,90.9 L327.7,89.6 L329.4,88.2 L331.1,86.8 L332.8,85.2 L334.5,83.5 L336.2,81.8 L337.9,79.9 L339.6,77.9 L341.3,75.8 L343.0,73.6 L344.7,71.2 L346.4,68.7 L348.1,66.0 L349.8,63.2 L351.5,60.1 L353.2,56.9 L354.9,53.5 L356.6,49.9 L358.3,46.1 L360.0,42.0 L361.7,46.1 L363.4,49.9 L365.1,53.5 L366.8,56.9 L368.5,60.1 L370.2,63.2 L371.9,66.0 L373.6,68.7 L375.3,71.2 L377.0,73.6 L378.7,75.8 L380.4,77.9 L382.1,79.9 L383.8,81.8 L385.5,83.5 L387.2,85.2 L388.9,86.8 L390.6,88.2 L392.3,89.6 L394.0,90.9 L395.7,92.1 L397.4,93.3 L399.1,94.4 L400.8,95.4 L402.5,96.4 L404.2,97.3 L405.9,98.1 L407.6,99.0 L409.3,99.7 L411.0,100.4 L412.7,101.1 L414.4,101.7 L416.1,102.3 L417.8,102.9 L419.5,103.4 L421.2,103.9 L422.9,104.4 L424.6,104.8 L426.3,105.3 L428.0,105.6 L429.7,106.0 L431.4,106.4 L433.1,106.7 L434.8,107.0 L436.5,107.3 L438.2,107.6 L439.9,107.8 L441.6,108.1 L443.3,108.3 L445.0,108.5 L446.7,108.7 L448.4,108.9 L450.1,109.1 L451.8,109.3 L453.5,109.4 L455.2,109.6 L456.9,109.7 L458.6,109.8 L460.3,110.0 L462.0,110.1"/>
<text class="s m" x="464" y="128" text-anchor="end">θ</text>
<text class="s m" x="256" y="128">P(θ)</text>
<path class="ln" d="M360,134 V158" marker-end="url(#b1301fa)"/>
<text class="s m" x="368" y="151">−log</text>
<path class="ln" d="M255,268 H465"/>
<path class="lw" d="M258.0,188.8 L259.7,190.1 L261.4,191.4 L263.1,192.8 L264.8,194.1 L266.5,195.4 L268.2,196.7 L269.9,198.0 L271.6,199.4 L273.3,200.7 L275.0,202.0 L276.7,203.3 L278.4,204.6 L280.1,206.0 L281.8,207.3 L283.5,208.6 L285.2,209.9 L286.9,211.2 L288.6,212.6 L290.3,213.9 L292.0,215.2 L293.7,216.5 L295.4,217.8 L297.1,219.2 L298.8,220.5 L300.5,221.8 L302.2,223.1 L303.9,224.4 L305.6,225.8 L307.3,227.1 L309.0,228.4 L310.7,229.7 L312.4,231.0 L314.1,232.4 L315.8,233.7 L317.5,235.0 L319.2,236.3 L320.9,237.6 L322.6,239.0 L324.3,240.3 L326.0,241.6 L327.7,242.9 L329.4,244.2 L331.1,245.6 L332.8,246.9 L334.5,248.2 L336.2,249.5 L337.9,250.8 L339.6,252.2 L341.3,253.5 L343.0,254.8 L344.7,256.1 L346.4,257.4 L348.1,258.8 L349.8,260.1 L351.5,261.4 L353.2,262.7 L354.9,264.0 L356.6,265.4 L358.3,266.7 L360.0,268.0 L361.7,266.7 L363.4,265.4 L365.1,264.0 L366.8,262.7 L368.5,261.4 L370.2,260.1 L371.9,258.8 L373.6,257.4 L375.3,256.1 L377.0,254.8 L378.7,253.5 L380.4,252.2 L382.1,250.8 L383.8,249.5 L385.5,248.2 L387.2,246.9 L388.9,245.6 L390.6,244.2 L392.3,242.9 L394.0,241.6 L395.7,240.3 L397.4,239.0 L399.1,237.6 L400.8,236.3 L402.5,235.0 L404.2,233.7 L405.9,232.4 L407.6,231.0 L409.3,229.7 L411.0,228.4 L412.7,227.1 L414.4,225.8 L416.1,224.4 L417.8,223.1 L419.5,221.8 L421.2,220.5 L422.9,219.2 L424.6,217.8 L426.3,216.5 L428.0,215.2 L429.7,213.9 L431.4,212.6 L433.1,211.2 L434.8,209.9 L436.5,208.6 L438.2,207.3 L439.9,206.0 L441.6,204.6 L443.3,203.3 L445.0,202.0 L446.7,200.7 L448.4,199.4 L450.1,198.0 L451.8,196.7 L453.5,195.4 L455.2,194.1 L456.9,192.8 L458.6,191.4 L460.3,190.1 L462.0,188.8"/>
<text class="s wa" x="360" y="206" text-anchor="middle">penalty |θ|/b</text>
<text class="s" x="360" y="290" text-anchor="middle">Lasso, L1</text>
<path class="gr" d="M240,12 V292"/>
</svg>
<figcaption>Take minus the log of the prior and you get the penalty: a Gaussian gives the Ridge bowl, a Laplace gives the Lasso V.</figcaption>
</figure>

Every time you add regularization penalty to loss function, you do Bayesian MAP estimation with specific prior distribution. Bayesian move was there all along.

Full Bayesian inference — integrating over entire posterior instead of taking mode — costs more than MAP. Worth it most when data is scarce and uncertainty is main target. With large datasets, MAP and full Bayes usually agree. With small datasets, full posterior gives calibrated uncertainty MAP cannot. Posterior mean is also often better point estimate than posterior mode, especially for skewed distributions.

## Credible Intervals vs. Confidence Intervals

This trips up everyone. Pause and think carefully here.

A **95% credible interval** says: “Given observed data, there is 95% probability true parameter lies in this interval.” That is intuitive statement. That is what you *want* to say when reporting results.

A **95% confidence interval** says something different: “If this entire experiment were repeated infinitely many times, and each time an interval were built with this procedure, 95% of those intervals would contain true parameter.” It says nothing about whether *this particular* interval contains true value. Parameter is either in interval or not — fixed number, and fixed numbers do not have probabilities in frequentist worldview.

Feel difference this way. Suppose you computed 95% confidence interval [0.23, 0.41]. Can you say “there’s a 95% chance true value is between 0.23 and 0.41”? Strictly, no. Not as frequentist. True value is fixed. Interval is random thing. In Bayesian framework, you can say it, because parameter is treated as random variable with distribution.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Left: one posterior curve with the middle 95 percent shaded: there is a 95 percent chance theta lies there. Right: 20 intervals from 20 repeated experiments around a fixed true value; 19 cover it and 1 misses."><title>Left: one posterior curve with the middle 95 percent shaded: there is a 95 percent chance theta lies there. Right: 20 intervals from 20 repeated experiments around a fixed true value; 19 cover it and 1 misses.</title><desc>A credible interval is a statement about this one posterior; a confidence interval is a promise about the procedure over many repeats.</desc>
<text class="h" x="116" y="22" text-anchor="middle">credible: one curve</text>
<text class="h" x="356" y="22" text-anchor="middle">confidence: many runs</text>
<path class="fa" opacity="0.25" d="M57.0,199.3 L57.6,194.7 L58.3,189.7 L58.9,184.2 L59.6,178.4 L60.2,172.3 L60.9,165.7 L61.5,158.9 L62.2,151.8 L62.8,144.5 L63.5,137.0 L64.1,129.4 L64.8,121.8 L65.4,114.2 L66.1,106.8 L66.7,99.5 L67.3,92.5 L68.0,85.8 L68.6,79.5 L69.3,73.7 L69.9,68.4 L70.6,63.7 L71.2,59.6 L71.9,56.2 L72.5,53.5 L73.2,51.6 L73.8,50.3 L74.5,49.9 L75.1,50.2 L75.8,51.2 L76.4,52.9 L77.0,55.3 L77.7,58.4 L78.3,62.0 L79.0,66.3 L79.6,71.0 L80.3,76.1 L80.9,81.7 L81.6,87.6 L82.2,93.7 L82.9,100.1 L83.5,106.6 L84.2,113.2 L84.8,119.9 L85.5,126.5 L86.1,133.1 L86.7,139.5 L87.4,145.9 L88.0,152.0 L88.7,158.0 L89.3,163.7 L90.0,169.2 L90.6,174.4 L91.3,179.3 L91.9,184.0 L92.6,188.3 L93.2,192.4 L93.9,196.2 L94.5,199.7 L95.2,202.9 L95.8,205.9 L95.8,230.0 L57.0,230.0 Z"/>
<path class="la" d="M26.0,230.0 L26.9,230.0 L27.8,230.0 L28.8,230.0 L29.7,230.0 L30.6,230.0 L31.5,230.0 L32.4,230.0 L33.3,230.0 L34.2,230.0 L35.2,230.0 L36.1,230.0 L37.0,230.0 L37.9,230.0 L38.8,230.0 L39.8,230.0 L40.7,230.0 L41.6,229.9 L42.5,229.9 L43.4,229.8 L44.3,229.6 L45.2,229.4 L46.2,229.1 L47.1,228.7 L48.0,228.0 L48.9,227.2 L49.8,226.1 L50.8,224.6 L51.7,222.6 L52.6,220.2 L53.5,217.2 L54.4,213.6 L55.3,209.2 L56.2,204.1 L57.2,198.1 L58.1,191.3 L59.0,183.7 L59.9,175.3 L60.8,166.2 L61.7,156.5 L62.7,146.2 L63.6,135.6 L64.5,124.9 L65.4,114.1 L66.3,103.6 L67.2,93.5 L68.2,84.1 L69.1,75.5 L70.0,67.9 L70.9,61.5 L71.8,56.4 L72.8,52.7 L73.7,50.6 L74.6,49.9 L75.5,50.7 L76.4,53.0 L77.3,56.6 L78.2,61.5 L79.2,67.5 L80.1,74.5 L81.0,82.4 L81.9,90.8 L82.8,99.8 L83.8,109.0 L84.7,118.4 L85.6,127.8 L86.5,137.1 L87.4,146.1 L88.3,154.7 L89.2,163.0 L90.2,170.7 L91.1,177.9 L92.0,184.5 L92.9,190.6 L93.8,196.0 L94.7,200.9 L95.7,205.3 L96.6,209.1 L97.5,212.5 L98.4,215.4 L99.3,217.9 L100.2,220.0 L101.2,221.9 L102.1,223.4 L103.0,224.7 L103.9,225.7 L104.8,226.6 L105.7,227.3 L106.7,227.9 L107.6,228.3 L108.5,228.7 L109.4,229.0 L110.3,229.2 L111.2,229.4 L112.2,229.6 L113.1,229.7 L114.0,229.8 L114.9,229.8 L115.8,229.9 L116.8,229.9 L117.7,229.9 L118.6,229.9 L119.5,230.0 L120.4,230.0 L121.3,230.0 L122.2,230.0 L123.2,230.0 L124.1,230.0 L125.0,230.0 L125.9,230.0 L126.8,230.0 L127.8,230.0 L128.7,230.0 L129.6,230.0 L130.5,230.0 L131.4,230.0 L132.3,230.0 L133.2,230.0 L134.2,230.0 L135.1,230.0 L136.0,230.0"/>
<path class="ln" d="M16,230 H216"/>
<path class="la" d="M57.0,236 V244 M95.8,236 V244 M57.0,240 H95.8"/>
<text class="s ac" x="116" y="262" text-anchor="middle">95% chance θ</text>
<text class="s ac" x="116" y="280" text-anchor="middle">is in here,</text>
<text class="s ac" x="116" y="298" text-anchor="middle">given this data</text>
<path class="gr" d="M236,12 V310"/>
<path class="lo" d="M317.9,44 H385.9"/>
<path class="lo" d="M330.2,54 H398.2"/>
<path class="lo" d="M318.4,64 H386.4"/>
<path class="lo" d="M317.0,74 H385.0"/>
<path class="lo" d="M307.1,84 H375.1"/>
<path class="lo" d="M318.6,94 H386.6"/>
<path class="lo" d="M339.8,104 H407.8"/>
<path class="lo" d="M328.8,114 H396.8"/>
<path class="lo" d="M338.6,124 H406.6"/>
<path class="lo" d="M326.0,134 H394.0"/>
<path class="lo" d="M328.3,144 H396.3"/>
<path class="lo" d="M325.0,154 H393.0"/>
<path class="lw" d="M368.0,164 H436.0"/>
<path class="lo" d="M335.7,174 H403.7"/>
<path class="lo" d="M330.1,184 H398.1"/>
<path class="lo" d="M330.0,194 H398.0"/>
<path class="lo" d="M294.9,204 H362.9"/>
<path class="lo" d="M294.1,214 H362.1"/>
<path class="lo" d="M307.8,224 H375.8"/>
<path class="lo" d="M314.5,234 H382.5"/>
<path class="ln dash" d="M356,36 V248"/>
<text class="s m" x="356" y="262" text-anchor="middle">true θ (fixed)</text>
<text class="s ok" x="356" y="280" text-anchor="middle">19 of 20 intervals</text>
<text class="s wa" x="356" y="298" text-anchor="middle">cover it, 1 misses</text>
</svg>
<figcaption>A credible interval is a statement about this one posterior; a confidence interval is a promise about the procedure over many repeats.</figcaption>
</figure>

Irony: nearly everyone interprets confidence intervals like credible intervals. When colleague says “there’s a 95% chance true effect is in this range,” colleague is thinking Bayesian — whether known or not.

For large samples with vague priors, two intervals are nearly identical numerically. Philosophical difference shows up most with small data or strong priors — exactly when Bayesian approach earns its keep.

## Choosing Priors Wisely

Prior makes people nervous. “You’re putting thumb on scale,” they say. Not wrong. But alternative — pretending no prior knowledge exists — also puts thumb on scale. Flat prior over all real numbers is not “no assumption.” It assumes parameter value 10 billion is as plausible as 0.5. Very strong statement. Usually absurd.

Practical wisdom, shaped largely by Andrew Gelman and Stan community, breaks into three tiers.

**Weakly informative priors** are sweet spot for most problems. They rule out absurd values without locking onto specific ones. For regression coefficients on standardized data, Normal(0, 2.5) is good default. For standard deviations, Half-Normal or Half-Cauchy centered at zero keeps parameter positive and moderate without being dogmatic. Guiding question: “Would true value outside this range shock me?” If yes, prior should make such values unlikely. If no, widen it.

**Informative priors** encode real domain knowledge. If previous experiments consistently show click-through rates between 2% and 15%, encode that. If physics constrains coefficient to be positive, say so. Informative priors are powerful when knowledge is real and dangerous when it is wishful thinking.

**Non-informative priors** (flat, Jeffreys’) try to “let data speak.” Jeffreys’ prior has elegant property — it is invariant under reparameterization, so switching from meters to feet does not change inference. For Bernoulli parameter, Jeffreys’ prior is Beta(0.5, 0.5). But truly non-informative priors can behave pathologically in high dimensions or complex models. Starting point, not destination.

No one agrees on “right” prior for given problem. Fine. Standard practice is **prior predictive check**: simulate data from prior and see whether predictions look reasonable. If prior implies 99% click-through rate is plausible, something is off. Adjust and repeat. Iterative process, not one-shot decision.

## Bayesian Decision Theory

Everything so far gives posterior — distribution over belief. But at some point, you must *do* something. Ship green button or keep blue one. Treat patient or wait. Approve loan or decline it. Bayesian decision theory bridges belief to action.

Core idea: different mistakes cost different amounts. Declaring button “better” when it is worse is annoying — conversions are lost until someone notices. Telling patient they do not have cancer when they do is catastrophic. Optimal action depends not only on belief (posterior) but also on stakes (loss function).

Back to button example. Suppose green button’s posterior mean conversion rate is 12%, and blue button’s is 10%. Green looks better. But what if switching costs $5,000 in engineering time, and revenue difference is negligible unless true lift is at least 3 percentage points? Posterior tells probability that true lift exceeds 3 points. If that probability is low, optimal decision may be keeping blue button despite green’s higher point estimate.

Formally, given possible actions a, loss function L(θ, a) that measures cost of taking action a when true state is θ, and posterior P(θ|D), **Bayes-optimal action** minimizes expected posterior loss:

```text
a* = argmin_a  E[L(θ, a)]
   = argmin_a  ∫ L(θ, a) × P(θ|D) dθ
```

When loss is symmetric (equal care about over- and under-estimating), optimal point estimate is posterior mean. When loss is absolute (care about magnitude, not direction), it is posterior median. When you want single most probable value, it is posterior mode (MAP). Different loss functions, different optimal actions — all from same posterior.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A skewed posterior Beta(2,6). The mode at 0.167 is the best estimate for picking the most probable value, the median at 0.23 for absolute loss, and the mean at 0.25 for squared loss."><title>A skewed posterior Beta(2,6). The mode at 0.167 is the best estimate for picking the most probable value, the median at 0.23 for absolute loss, and the mean at 0.25 for squared loss.</title><desc>One skewed posterior gives three different best guesses, one for each loss.</desc>
<path class="ln" d="M50,200 H460"/>
<path class="ln" d="M50.0,200 v5"/>
<text class="s m" x="50" y="220" text-anchor="middle">0</text>
<path class="ln" d="M167.1,200 v5"/>
<text class="s m" x="167.143" y="220" text-anchor="middle">0.2</text>
<path class="ln" d="M284.3,200 v5"/>
<text class="s m" x="284.286" y="220" text-anchor="middle">0.4</text>
<path class="ln" d="M401.4,200 v5"/>
<text class="s m" x="401.429" y="220" text-anchor="middle">0.6</text>
<text class="s m" x="460" y="240" text-anchor="end">θ</text>
<path class="la" d="M50.0,200.0 L52.9,191.8 L55.9,184.0 L58.8,176.6 L61.7,169.6 L64.6,163.0 L67.6,156.7 L70.5,150.8 L73.4,145.2 L76.4,139.9 L79.3,135.0 L82.2,130.4 L85.1,126.0 L88.1,122.0 L91.0,118.2 L93.9,114.7 L96.9,111.4 L99.8,108.4 L102.7,105.6 L105.6,103.1 L108.6,100.8 L111.5,98.7 L114.4,96.8 L117.4,95.1 L120.3,93.6 L123.2,92.3 L126.1,91.1 L129.1,90.2 L132.0,89.4 L134.9,88.7 L137.9,88.2 L140.8,87.8 L143.7,87.6 L146.6,87.5 L149.6,87.5 L152.5,87.6 L155.4,87.9 L158.4,88.2 L161.3,88.7 L164.2,89.3 L167.1,89.9 L170.1,90.6 L173.0,91.4 L175.9,92.3 L178.9,93.3 L181.8,94.3 L184.7,95.4 L187.6,96.6 L190.6,97.8 L193.5,99.0 L196.4,100.3 L199.4,101.7 L202.3,103.1 L205.2,104.5 L208.1,106.0 L211.1,107.5 L214.0,109.0 L216.9,110.5 L219.9,112.1 L222.8,113.7 L225.7,115.3 L228.6,116.9 L231.6,118.5 L234.5,120.2 L237.4,121.8 L240.4,123.5 L243.3,125.1 L246.2,126.8 L249.1,128.5 L252.1,130.1 L255.0,131.8 L257.9,133.4 L260.9,135.1 L263.8,136.7 L266.7,138.3 L269.6,139.9 L272.6,141.5 L275.5,143.1 L278.4,144.7 L281.4,146.2 L284.3,147.7 L287.2,149.3 L290.1,150.8 L293.1,152.2 L296.0,153.7 L298.9,155.1 L301.9,156.5 L304.8,157.9 L307.7,159.3 L310.6,160.6 L313.6,162.0 L316.5,163.2 L319.4,164.5 L322.4,165.8 L325.3,167.0 L328.2,168.2 L331.1,169.3 L334.1,170.5 L337.0,171.6 L339.9,172.7 L342.9,173.8 L345.8,174.8 L348.7,175.8 L351.6,176.8 L354.6,177.7 L357.5,178.7 L360.4,179.6 L363.4,180.5 L366.3,181.3 L369.2,182.1 L372.1,182.9 L375.1,183.7 L378.0,184.5 L380.9,185.2 L383.9,185.9 L386.8,186.6 L389.7,187.3 L392.6,187.9 L395.6,188.5 L398.5,189.1 L401.4,189.7 L404.4,190.2 L407.3,190.8 L410.2,191.3 L413.1,191.7 L416.1,192.2 L419.0,192.7 L421.9,193.1 L424.9,193.5 L427.8,193.9 L430.7,194.3 L433.6,194.6 L436.6,195.0 L439.5,195.3 L442.4,195.6 L445.4,195.9 L448.3,196.2 L451.2,196.4 L454.1,196.7 L457.1,196.9 L460.0,197.1"/>
<path class="la dash" d="M147.8,200 V30"/>
<text class="s ac" x="155.814" y="28">mode 0.167: most probable (MAP)</text>
<path class="lo dash" d="M184.1,200 V54"/>
<text class="s ok" x="192.129" y="52">median 0.23: absolute loss</text>
<path class="lw dash" d="M196.4,200 V78"/>
<text class="s wa" x="204.429" y="76">mean 0.25: squared loss</text>
<text class="s m" x="50" y="266">Beta(2, 6): long tail to the right</text>
</svg>
<figcaption>One skewed posterior gives three different best guesses, one for each loss.</figcaption>
</figure>

```python
import numpy as np

# A/B test decision with asymmetric costs
# Green button posterior: Beta(25, 59), mean ≈ 0.298
# Blue button posterior: Beta(40, 360), mean ≈ 0.100

alpha_green, beta_green = 25, 59
alpha_blue, beta_blue = 40, 360

samples_green = np.random.beta(alpha_green, beta_green, 100_000)
samples_blue = np.random.beta(alpha_blue, beta_blue, 100_000)

# What fraction of the time does green beat blue?
p_green_wins = np.mean(samples_green > samples_blue)

# What's the probability the lift exceeds 3 percentage points?
lift = samples_green - samples_blue
p_meaningful_lift = np.mean(lift > 0.03)

print(f"P(green > blue) = {p_green_wins:.3f}")
print(f"P(lift > 3pp) = {p_meaningful_lift:.3f}")
print(f"Expected lift = {np.mean(lift):.3f}")
print(f"95% credible interval for lift: "
      f"[{np.percentile(lift, 2.5):.3f}, "
      f"{np.percentile(lift, 97.5):.3f}]")
```

This is question business needs answered. Not “is difference statistically significant?” but “what’s probability difference is big enough to justify action?” Decision question. Bayesian inference answers it directly.

## Recall
1. Name the four parts of Bayes' theorem and the job of each.
2. With a Beta(α, β) prior and k successes in n trials, what is the posterior?
3. Why is MAP with a Gaussian prior the same as Ridge regression?
4. What does a 95% credible interval say that a 95% confidence interval does not?
5. Why can you peek at a Bayesian posterior after every batch without a multiple-testing problem?

<details><summary>Answers</summary>

1. Prior P(θ) is belief before data; likelihood P(D|θ) scores how well each θ explains the data; evidence P(D) is the normalizing constant; posterior P(θ|D) is the updated belief.
2. Beta(α + k, β + n − k): add successes to α, add failures to β.
3. The log of a Gaussian prior centered at zero is −θ²/2σ² plus a constant, which is an L2 penalty, with λ = 1/σ².
4. It says there is a 95% probability the true parameter is in this interval, given the data. A confidence interval only says 95% of intervals built by the procedure would contain the true value.
5. Today's posterior becomes tomorrow's prior, and the posterior stays valid whenever you inspect it. You get the same posterior whether you process the data at once or in batches.

</details>

## Related on BackpropBytes
- [143 — Prereq: Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [SciPy](../learn/29-scipy.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
