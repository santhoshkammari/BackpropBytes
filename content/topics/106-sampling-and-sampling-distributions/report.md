# 106 — Sampling & sampling distributions

**Part:** 03 Mathematical Foundations > Statistical Inference & Experimentation > Sampling & sampling distributions
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Every inference question has the same shape: measure a few things, say something about all of them. The few things are a **sample**; all of them are the **population**. Sampling is the bridge, and it is where the quality of the answer is decided. A huge sample of the wrong people can be worse than a small sample of the right ones (the 1936 Literary Digest poll is the canonical proof), while a well-designed sample of 1,000 people pins a national proportion to about ±3 points.

This note covers the vocabulary (population/sample, parameter/statistic), the property that makes a sample usable (randomness, representativeness), the ways samples go wrong (sampling bias, selection bias, nonresponse, coverage, survivorship), the standard designs (simple, stratified, cluster, systematic, multistage), two knobs that change the arithmetic (with/without replacement, the finite population correction), observational vs experimental data, and the object all of it feeds: the **sampling distribution** of the mean, its standard error, and the central limit theorem.

Syllabus: `content/syllabus/03.md`, section "Statistical Inference & Experimentation" (t105-t112). Neighbours: 105 descriptive statistics, 107 estimation & confidence intervals, 108 resampling.

## 1. Population and sample; parameter and statistic

- **Population**: the complete set of units we want to say something about (all RBI filings, all voters, all emails this classifier will ever see). It can be finite and real (1,000 employees) or hypothetical and unbounded (all future emails).
- **Sample**: the subset we actually observe, size `n`.
- **Census**: measure every unit, so `n = N`. It is rarely used because it is "costly, time consuming, or impracticable" (Wiley, *Random Sample*: https://onlinelibrary.wiley.com/doi/10.1002/9781405165518.wbeosr018).
- **Parameter**: a summary of the population (`μ`, `σ`, `p`, `N`). Fixed, but usually unknown.
- **Statistic**: a summary of the sample (`x̄`, `s`, `p̂`, `n`). Known once the data is in hand, but random before the draw.

That last point is the one to internalise: a statistic is a random variable with its own distribution, while a parameter is one fixed number. All of "inference" is the business of using the first to learn about the second (Illinois STAT 100: https://exploration.stat.illinois.edu/learn/Statistical-Inference-for-Populations/Population-Parameters-and-Sample-Statistics).

Two kinds of error, worth keeping apart (Australian Bureau of Statistics: https://www.abs.gov.au/statistics/understanding-statistics/statistical-terms-and-concepts/types-error):

- **Sampling error**: the gap between the estimate and the census value, caused only by looking at a sample. In probability designs it can be measured and controlled.
- **Non-sampling error**: coverage, nonresponse, measurement, processing. It cannot be measured from the data alone; it has to be designed away.

## 2. Random sampling and representativeness

A **simple random sample (SRS)** of size `n` from a finite population of size `N` is a sample in which each of the `C(N, n)` subsets of size `n` is equally likely. Equivalently, units are drawn uniformly at random without replacement (MathWorld: https://mathworld.wolfram.com/SimpleRandomSample.html).

Representativeness, the sloppy version, means "the sample looks like the population". The rigorous version ("RR") is: the sample is representative if it is a simple random sample of the target population; randomisation secures representativeness with high probability when every unit has the same selection probability (or the draws are exchangeable) (PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC12183537). The same paper notes the debate: Rothman et al. argue that representative samples are often *not* what you want, because many deliberately non-representative samples can be more informative (same URL). So "representative" is a design property, not a magic guarantee, and it is not always the goal (case-control studies over-sample cases on purpose).

Two ideas both called "random", which must not be confused:

- **Random sampling**: from the population into the study. Buys *generalizability* (external validity).
- **Random assignment**: into treatment groups inside the study. Buys *causation* (internal validity).

A study can have either, both, or neither. See section 7.

The alternative to probability sampling is **non-probability sampling** (quota, convenience, volunteer). Its defining weakness: selection probabilities are unknown, so there is no design-based error bar (Government Analysis Function, *Quota sampling guidance*: https://gss.civilservice.gov.uk/wp-content/uploads/2018/03/Quota-sampling-guidance-4.pdf).

## 3. Sampling bias and selection bias

APA dictionary (https://dictionary.apa.org/sampling-bias): sampling bias is "a systematic and directional error involved in the choice of units, cases, or participants from a larger group for study." It threatens internal validity when pre-existing differences from the selection interact with the variable of interest, and external validity when the procedure favours a particular segment of society. "Also called recruitment bias; selection bias."

The family, all meaning *the sample differs systematically from the population, and more data does not fix it*:

- **Coverage / frame error**: the frame misses units (undercoverage) or counts them twice (overcoverage). Census ACS methodology: coverage error is "the failure to give some units in the target population any chance of selection into the sample or giving units more than one chance of selection" (https://www2.census.gov/programs-surveys/acs/methodology/design_and_methodology/2024/acs_design_methodology_ch15_2024.pdf).
- **Nonresponse bias**: the people who answer differ from the people who don't (Scribbr: https://www.scribbr.com/research-bias/nonresponse-bias/).
- **Self-selection / voluntary response**: units choose themselves in (SAGE, *Self-Selected Sample*: https://sk.sagepub.com/ency/edvol/embed/survey/chpt/selfselected-sample).
- **Survivorship bias**: only the units that survived some selection process are visible.
- **Interviewer discretion** inside quota cells, and undercoverage of hard-to-reach groups.

### The canonical stories (know these cold)

**Literary Digest, 1936.** After correctly predicting every US presidential election since 1916, the Digest mailed about 10 million ballots, got about 2.4 million back, and predicted Landon would beat Roosevelt 57% to 43%. Roosevelt won 62% to 38%. Its frame was telephone books, car registrations and club lists, which in 1936 skewed wealthy (NCBI, *Reference Guide on Statistics*: https://www.ncbi.nlm.nih.gov/books/NBK621595; OpenStax *Contemporary Mathematics*: https://openstax.org/books/contemporary-mathematics/pages/8-1-gathering-and-organizing-data). The modern twist: Lohr & Brick (2017, *Survey Practice*) reanalysed the poll and argue that **nonresponse** (only 24% of the ballots came back) was at least as important as the frame, since the people who bother to mail a ballot back are not a random 24%. Both lessons stand: 2.4 million responses do not cancel a systematic bias.

**Gallup, 1948.** Gallup's final estimate had Dewey at 49.5% and Truman at 44.5%; Truman won 49.6% (Dewey 45.1%). Roper said 53% Dewey, Crossley 50%. They used quota sampling, so interviewers within quotas tended to pick more educated, better-off respondents, and they assumed undecideds would split like decided voters (Zetterberg: http://zetterberg.org/Papers/Lectures/l041115.html). This failure is part of why probability sampling became the standard.

**Wald and the bombers (WWII).** Returning planes showed the most damage on wings and fuselage, little on engines or cockpit. The naive reading is "reinforce the most-hit parts". Wald's reading: planes hit in the places that show *no* damage on survivors are the ones that did not come back, so reinforce the least-damaged areas (Britannica, *Survivorship bias*: https://www.britannica.com/science/survivorship-bias).

**The supermarket managers.** You survey managers about workload; the busiest ones don't answer; you conclude workload is low (Scribbr, same nonresponse URL).

Why "just get more data" does not save a biased sample: if the selection mechanism stays the same, the estimate converges to `E[Y | selected]`, not `E[Y]`. Meng (2018, "Statistical paradises and paradoxes in big data") formalises this: the error of a mean from a self-selected sample depends on the correlation between the variable and the selection indicator, not just on `n`. Bigger `n` can make a biased estimate look *more precise*, not smaller.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="Four routes from the population into a biased sample: coverage error (the frame misses units), nonresponse (silent units differ), self-selection (units pick themselves), survivorship (only survivors are visible). All four end in the same place: the sample differs systematically from the population, so a bigger sample does not help.">
<defs><marker id="p106ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="105" width="120" height="50" rx="6"/>
<text class="h" x="80" y="127" text-anchor="middle">Population</text>
<text class="s m" x="80" y="145" text-anchor="middle">N units</text>
<path class="ln" d="M140,115 L200,42" marker-end="url(#p106ra)"/>
<path class="ln" d="M140,124 L200,102" marker-end="url(#p106ra)"/>
<path class="ln" d="M140,136 L200,162" marker-end="url(#p106ra)"/>
<path class="ln" d="M140,145 L200,222" marker-end="url(#p106ra)"/>
<rect class="bxw" x="200" y="20" width="210" height="44" rx="5"/>
<text class="s" x="305" y="39" text-anchor="middle">Coverage error</text>
<text class="s m" x="305" y="55" text-anchor="middle">frame misses units</text>
<rect class="bxw" x="200" y="80" width="210" height="44" rx="5"/>
<text class="s" x="305" y="99" text-anchor="middle">Nonresponse</text>
<text class="s m" x="305" y="115" text-anchor="middle">silent units differ</text>
<rect class="bxw" x="200" y="140" width="210" height="44" rx="5"/>
<text class="s" x="305" y="159" text-anchor="middle">Self-selection</text>
<text class="s m" x="305" y="175" text-anchor="middle">units pick themselves</text>
<rect class="bxw" x="200" y="200" width="210" height="44" rx="5"/>
<text class="s" x="305" y="219" text-anchor="middle">Survivorship</text>
<text class="s m" x="305" y="235" text-anchor="middle">only survivors seen</text>
<text class="s m" x="220" y="278" text-anchor="middle">all four: the sample differs from the population</text>
<text class="s m" x="220" y="294" text-anchor="middle">larger n shrinks only the random part</text>
</svg>
<figcaption>Every route into a biased sample ends in the same place: the sample differs systematically from the population, so a bigger sample makes the error look more precise without removing it.</figcaption>
</figure>

## 4. Designs: simple, stratified, cluster (plus systematic and multistage)

### Simple random sampling

Every subset equally likely. The gold standard, but it needs a complete list of units and is logistically hard when the population is large or spread out.

### Stratified sampling

Split the population into strata (mutually exclusive groups: state, age band, bank vs non-bank), then take an SRS inside each stratum. It guarantees each group appears, which SRS does not (OpenStax: https://openstax.org/books/contemporary-mathematics/pages/8-1-gathering-and-organizing-data).

Estimate `μ̂ = Σ W_h x̄_h` with `W_h = N_h / N`, and

```
Var(μ̂) = Σ_h W_h² (1 − f_h) S_h² / n_h ,   f_h = n_h / N_h
```

(bookdown survey book: https://bookdown.org/content/78e0de27-f084-46fb-be7c-c77a199d2abf/stratification.html).

With proportional allocation `n_h = n W_h`, the variance is `(1 − f)/n · Σ W_h S_h²`, while SRS gives `(1 − f)/n · S²`. Since

```
S² = Σ_h W_h S_h² + Σ_h W_h (μ_h − μ)²
     (within)          (between)
```

proportional stratification never hurts, and it helps exactly by the between-stratum variance: the more the stratum means differ, the bigger the win.

**Neyman allocation** minimises the variance for fixed `n`:

```
n_h = n · W_h S_h / Σ_j W_j S_j
```

i.e. sample more from big and variable strata (Caltech lecture: http://www.its.caltech.edu/~zuev/teaching/2013Spring/Math408-Lecture-20-21.pdf). With costs, use `n_h ∝ W_h S_h / √c_h`.

### Cluster sampling

Select whole clusters (schools, villages, hospital wards) and measure everyone inside. Cheap when a cluster frame exists and travel dominates cost. The price: units in a cluster are alike, so they carry overlapping information.

The intraclass correlation `ρ` is the share of variance that lives between clusters. For equal clusters of size `m`, Kish's design effect is

```
DEFF ≈ 1 + (m − 1) ρ        n_eff = n / DEFF
```

(Chabefer, *Statistical Tools for Causal Inference*: https://chabefer.github.io/STCI/cluster.html; SAGE *Cluster Sampling*: https://methods.sagepub.com/Reference/the-sage-encyclopedia-of-educational-research-measurement-and-evaluation/i4962.xml).

Numbers: `m = 30`, `ρ = 0.05` → `DEFF = 2.45`, so 3,000 interviews behave like about 1,224 independent ones. `ρ = 0` → no penalty; `ρ = 1` → each cluster is one observation, `DEFF = m`.

**Multistage** sampling clusters in stages: county → census tract → block → household → person (SAGE *Multistage Sample*: https://methods.sagepub.com/ency/edvol/encyclopedia-of-survey-research-methods/chpt/multistage-sample).

### Systematic sampling

Random start `r` in `1..k`, then every `k`-th unit. It spreads the sample evenly and is easy in the field, but it breaks when the list is periodic with a period that matches `k` (every 10th record alternates landlord/tenant, and `k = 10`). See egyankosh, *Simple Random Sampling and Systematic Sampling*: https://egyankosh.ac.in/bitstream/123456789/62736/1/Block-4.pdf.

### Side by side

| Design | How | Strength | Weakness |
|---|---|---|---|
| SRS | every subset equally likely | unbiased, simple theory | needs a full frame; may miss small groups |
| Stratified | SRS inside each group | guaranteed representation; variance ↓ | needs stratum info; allocation matters |
| Cluster | sample groups, measure inside | cheap; only a cluster frame | similar units → DEFF > 1 |
| Systematic | every k-th after a random start | even spread, easy | aliases with periodic lists |

## 5. With vs without replacement

Two ways to draw `n` units:

- **With replacement (SRSWR)**: draws are independent and identically distributed. `P(unit i ever selected) = 1 − ((N−1)/N)^n`, and `Var(x̄) = σ²/n`.
- **Without replacement (SRSWOR)**: each unit at most once. `P(unit i selected) = n/N`, and `Var(x̄) = (1 − n/N) S²/n = ((N−n)/(N−1)) · σ²/n`, using `S² = Nσ²/(N−1)`.

The ratio is always above 1:

```
Var_WR / Var_WOR = [σ²/n] / [(1 − f) S²/n] = N/(N−1) / (1 − f) > 1
```

Sampling with replacement can repeat units, which wastes information, so it is always noisier (Gibbons, *Sampling Techniques* notes: http://gibbons.bio/courses/are210/SamplingNotes.pdf).

In practice: with-replacement is the theory default (i.i.d., bootstrap, CLT proofs); without-replacement is the survey default and what `train_test_split` / `sample` do. The difference between the two formulas is exactly the FPC.

## 6. Finite population correction (FPC)

For the standard error: `√((N − n)/(N − 1))`. For the variance: `(N − n)/(N − 1)`.

Limits: `n = N` → 0 (a census has no sampling error); `N → ∞` → 1 (the i.i.d. formula is the infinite-population special case).

Worked example: `N = 1000`, `n = 100`, `f = 0.1` → `FPC = √(900/999) = 0.9492`, variance multiplier `0.9009`. The SE is about 5% smaller than the i.i.d. formula would say.

The **10% condition**: if `n ≤ N/10`, the FPC is at least `√0.9 ≈ 0.949` (0.9492 exactly for N = 1000, n = 100), so ignoring it overstates the SE by at most ~5% (UT Austin note: https://web.ma.utexas.edu/users/mks/M358KInstr/TenPctCond.pdf). OpenStax applies the correction once more than ~5% of a known finite population is sampled (https://openstax.org/books/introductory-business-statistics-2e/pages/7-4-finite-population-correction-factor).

Why the formula is exactly that: write `x̄ = (1/n) Σ I_i y_i` with `I_i` the selection indicators, `P(I_i = 1) = n/N`. Then `Var(I_i) = p(1 − p)` and `Cov(I_i, I_j) = −p(1 − p)/(N − 1)`, and summing over units gives `Var(x̄) = (1 − n/N) S²/n`.

Same correction for a proportion: `SE = √(p(1 − p)/n · (N − n)/(N − 1))`.

<figure class="dg">
<svg viewBox="0 0 440 240" role="img" aria-label="Finite population correction factor against the sampling fraction n over N. At n over N equal to 0 the factor is 1. At 10 percent it is 0.949. At 50 percent it is about 0.707. At 100 percent it is 0.">
<text class="h" x="30" y="22">FPC = √((N−n)/(N−1))</text>
<path class="gr" d="M50,190 H410"/>
<path class="gr" d="M50,190 V30"/>
<text class="s m" x="410" y="228" text-anchor="end">n/N</text>
<text class="s m" x="42" y="34" text-anchor="end">1</text>
<text class="s m" x="42" y="190" text-anchor="end">0</text>
<text class="s m" x="50" y="210" text-anchor="middle">0</text>
<text class="s m" x="140" y="210" text-anchor="middle">25%</text>
<text class="s m" x="230" y="210" text-anchor="middle">50%</text>
<text class="s m" x="320" y="210" text-anchor="middle">75%</text>
<text class="s m" x="410" y="210" text-anchor="middle">100%</text>
<path class="la" d="M50,30 L64,33 L79,37 L93,40 L108,43 L122,47 L136,51 L151,54 L165,58 L180,62 L194,66 L208,70 L223,75 L237,79 L252,84 L266,89 L280,94 L295,99 L309,105 L324,112 L338,118 L352,126 L367,135 L381,145 L396,158 L410,190"/>
<path class="gr dash" d="M86,190 V38"/>
<text class="s ac" x="92" y="172">10%: 0.949</text>
<path class="gr dash" d="M230,190 V77"/>
<text class="s ac" x="238" y="72">50%: 0.707</text>
<text class="s ac" x="402" y="184" text-anchor="end">census: 0</text>
</svg>
<figcaption>The correction only matters when the sample is a large share of a finite population: at 10% it is 0.949, at 50% it is 0.707, and at a census there is no sampling error left.</figcaption>
</figure>

## 7. Observational vs experimental data

- **Observational study**: we watch units and record treatment and outcome as they happen; comparison groups form by self-selection, physician choice, policy, etc.
- **Experiment**: the investigator assigns the treatment. With **random assignment**, groups are "probabilistically equivalent on all variables" before treatment, measured or not, so a difference in means estimates the causal effect (SAGE, *Observational Studies*: https://sk.sagepub.com/ency/edvol/statistics/chpt/observational-studies).

Observational data still dominates, for good reasons: ethics and practicality (you cannot randomise mothers to cocaine exposure, or banks to a regulation), speed, and realism. But two groups that differ in a hundred ways cannot isolate one cause without strong assumptions (no unmeasured confounding, positivity, a correct model).

The confounding trap, in the shape of Simpson's paradox (phenomenon documented in PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC5936043). The numbers below are made up to show the shape, not real data:

| | mild | severe | overall |
|---|---|---|---|
| Treatment A | 20/20 (100%) | 30/80 (37.5%) | 50/100 (50%) |
| Treatment B | 60/80 (75%) | 5/20 (25%) | 65/100 (65%) |

A wins in *both* strata and loses overall, because A was given mostly to severe cases. Any model that ignores severity reverses the answer.

Random assignment removes this problem: severity is balanced in expectation, including variables nobody measured. The clean mental split:

| | no random assignment | random assignment |
|---|---|---|
| **random sampling** | survey + natural experiment | randomised trial on a representative sample |
| **no random sampling** | convenience sample | lab experiment on volunteers |

Random sampling buys generalizability; random assignment buys causation. Neither replaces the other.

## 8. Sampling distribution of the mean

**Definition.** The sampling distribution of a statistic `T` is its probability distribution over repeated samples of size `n` from the population (STA 130A lecture: https://dogyoons.github.io/teaching/sta130a/fall2026/lectures/STA130A_Lecture23_Fall2026.pdf). It is the distribution of the *summary*, not of the data.

For the mean of i.i.d. draws:

```
E[x̄] = μ          Var(x̄) = σ²/n          SE(x̄) = σ/√n
```

For SRSWOR from a finite population, multiply by the FPC: `SE = (σ/√n)·√((N − n)/(N − 1))`.

For a sample proportion: `E[p̂] = p`, `SE = √(p(1 − p)/n)`, approximately normal when `np` and `n(1 − p)` are both large enough (PSU STAT 500: https://online.stat.psu.edu/stat500/Lesson04).

**Central limit theorem.** For i.i.d. draws with finite variance, `(x̄ − μ)/(σ/√n)` converges to `N(0, 1)` as `n` grows, whatever the population shape (Duke lab: https://www2.stat.duke.edu/courses/Spring02/sta103/labs/lab3.html).

**How big is big enough?** The folk rule `n ≥ 30` is not a theorem. It works for mildly skewed data and fails for heavy tails, and simulation work suggests the guideline should include skewness, not just n (SIAM paper: https://www.siam.org/media/piwchjrs/s167108rr.pdf). The practical answer: simulate the sampling distribution for the population shape you actually have, or bootstrap it.

**σ unknown.** Replace `σ` with `s` and `(x̄ − μ)/(s/√n) ~ t_{n−1}` (Gosset at Guinness; OpenStax: https://openstax.org/books/introductory-statistics-2e/pages/8-2-a-single-population-mean-using-the-student-t-distribution).

**Law of large numbers vs CLT.** The LLN says `x̄ → μ` (where it settles); the CLT says the *fluctuations* around `μ` are approximately normal with size `σ/√n` (MIT 18.05: https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_class06-prep-b.pdf).

**Margin of error and sample size.** At 95% confidence,

```
MOE = 1.96·√(p(1 − p)/n) ≤ 1.96·0.5/√n ≈ 0.98/√n ≈ 1/√n
```

So `n = 100` → ±9.8 points, `n = 400` → ±4.9, `n = 1000` → ±3.1. Required size for a target `E`: `n = z² p(1 − p)/E²`; for ±3% at 95% that is ~1,067 (margin-of-error calculator: https://mathcalculate.com/tools/margin-of-error). Quadrupling n halves the error: the √n tax.

**Bootstrap.** When no formula exists, resample the observed data with replacement, recompute the statistic B times, and use the spread of the replicates as the SE (Stata bootstrap manual: https://www.stata.com/manuals/rbootstrap.pdf). It is the empirical version of "sampling distribution".

<figure class="dg">
<svg viewBox="0 0 440 320" role="img" aria-label="Four targets. Top left: dots tight around the centre, low bias and low variance. Top right: dots tight but shifted off the centre, biased. Bottom left: dots spread widely around the centre, high variance. Bottom right: spread and shifted, both problems.">
<circle class="gr" cx="110" cy="90" r="48"/>
<circle class="gr" cx="110" cy="90" r="24"/>
<path class="gr dash" d="M52,90 H168"/>
<path class="gr dash" d="M110,32 V148"/>
<circle class="fa" cx="120" cy="96" r="3"/><circle class="fa" cx="99" cy="98" r="3"/><circle class="fa" cx="124" cy="84" r="3"/><circle class="fa" cx="97" cy="85" r="3"/><circle class="fa" cx="113" cy="104" r="3"/><circle class="fa" cx="128" cy="95" r="3"/><circle class="fa" cx="92" cy="90" r="3"/><circle class="fa" cx="115" cy="76" r="3"/><circle class="fa" cx="104" cy="88" r="3"/>
<text class="s m" x="110" y="158" text-anchor="middle">low bias, low variance</text>
<circle class="gr" cx="330" cy="90" r="48"/>
<circle class="gr" cx="330" cy="90" r="24"/>
<path class="gr dash" d="M272,90 H388"/>
<path class="gr dash" d="M330,32 V148"/>
<circle class="fa" cx="362" cy="78" r="3"/><circle class="fa" cx="341" cy="80" r="3"/><circle class="fa" cx="366" cy="66" r="3"/><circle class="fa" cx="339" cy="67" r="3"/><circle class="fa" cx="355" cy="86" r="3"/><circle class="fa" cx="370" cy="77" r="3"/><circle class="fa" cx="334" cy="72" r="3"/><circle class="fa" cx="357" cy="58" r="3"/><circle class="fa" cx="346" cy="70" r="3"/>
<text class="s m" x="330" y="158" text-anchor="middle">biased: centre off μ</text>
<circle class="gr" cx="110" cy="235" r="48"/>
<circle class="gr" cx="110" cy="235" r="24"/>
<path class="gr dash" d="M52,235 H168"/>
<path class="gr dash" d="M110,177 V293"/>
<circle class="fa" cx="118" cy="239" r="3.5"/><circle class="fa" cx="98" cy="243" r="3.5"/><circle class="fa" cx="126" cy="227" r="3.5"/><circle class="fa" cx="106" cy="223" r="3.5"/><circle class="fa" cx="110" cy="251" r="3.5"/><circle class="fa" cx="130" cy="247" r="3.5"/><circle class="fa" cx="94" cy="231" r="3.5"/><circle class="fa" cx="114" cy="219" r="3.5"/><circle class="fa" cx="102" cy="235" r="3.5"/>
<text class="s m" x="110" y="303" text-anchor="middle">high variance: wide spread</text>
<circle class="gr" cx="330" cy="235" r="48"/>
<circle class="gr" cx="330" cy="235" r="24"/>
<path class="gr dash" d="M272,235 H388"/>
<path class="gr dash" d="M330,177 V293"/>
<circle class="fa" cx="348" cy="229" r="3.5"/><circle class="fa" cx="318" cy="233" r="3.5"/><circle class="fa" cx="356" cy="217" r="3.5"/><circle class="fa" cx="326" cy="213" r="3.5"/><circle class="fa" cx="340" cy="241" r="3.5"/><circle class="fa" cx="360" cy="237" r="3.5"/><circle class="fa" cx="314" cy="221" r="3.5"/><circle class="fa" cx="334" cy="209" r="3.5"/><circle class="fa" cx="322" cy="225" r="3.5"/>
<text class="s m" x="330" y="303" text-anchor="middle">both</text>
</svg>
<figcaption>Bias moves the centre away from the parameter; variance widens the spread. More data fixes the second, never the first.</figcaption>
</figure>

## Quick reference

| Quantity | Formula | Note |
|---|---|---|
| SE of mean, WR | `σ/√n` | infinite population |
| SE of mean, WOR | `√((N−n)/(N−1))·σ/√n` | FPC |
| FPC | `√((N−n)/(N−1))` | ≈ 1 when `n/N ≤ 10%` |
| SE of proportion | `√(p(1−p)/n)` | max `0.5/√n` |
| 95% MOE | `≈ 1/√n` | at `p = 0.5` |
| Stratified variance | `Σ W_h²(1−f_h)S_h²/n_h` | ≤ SRS |
| Neyman allocation | `n_h ∝ W_h S_h` | optimal |
| Cluster DEFF | `1 + (m−1)ρ` | `n_eff = n/DEFF` |

## Recall

1. A poll reports "52% ± 3%". Which symbol is the parameter, which is the statistic, and which part is the standard error?
2. You take 100 of 1,000 employees. How much does the finite population correction shrink the SE, and when may you ignore it?
3. Cluster sampling 3,000 people gives `DEFF = 2.45`. How many independent responses is that worth, and why is the number smaller?
4. Treatment A beats B in every severity stratum but loses overall. What is this called, and does random assignment prevent it?
5. Why does quadrupling a poll's sample size only halve its margin of error?

<details><summary>Answers</summary>

1. `p = 0.52` is the statistic (sample proportion); the true population proportion `p` is the parameter; ±3% is roughly `1.96 · SE` with `SE = √(p(1−p)/n)`.
2. `FPC = √(900/999) = 0.949`, so the SE shrinks by ~5% (variance by ~10%). Ignore it when `n ≤ 10%` of the population; the correction only matters for sampling a large share of a finite population.
3. `n_eff = 3000/2.45 ≈ 1,224`. People inside a cluster are similar (`ρ > 0`), so each extra one adds less new information than an independent person would.
4. Simpson's paradox (confounding by severity, which drove who got A). Random assignment balances severity in expectation, so yes, it prevents it; an observational comparison does not.
5. `MOE ≈ 1/√n`, so `n × 4` gives `√4 = 2` times smaller error. Each extra digit of precision costs a lot more data.

</details>

## Related

- 105 Descriptive statistics & correlation
- 107 Estimation & confidence intervals
- 108 Resampling
- Syllabus: `content/syllabus/03.md`
