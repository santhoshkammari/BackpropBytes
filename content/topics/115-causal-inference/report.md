# 115 — Causal inference: correlation → graphs → quasi-experiments → ML estimators

**Part:** 03 Mathematical Foundations
**Section:** Regression, Causality & Time Series
**Status:** done
**Research base:** 211 recorded searches, 157 Wikipedia articles, and dozens of primary papers and books (Hernán & Robins, Pearl, Wager, Chernozhukov et al., Künzel et al., Wager & Athey, Shalit et al., Shi et al., Louizos et al., Callaway & Sant'Anna, de Chaisemartin & D'Haultfœuille).

## What we are looking at

Causal inference is the problem of predicting what happens **when you change something**, not what tends to happen alongside it. A regression coefficient, a correlation, or a next-token prediction can all be excellent associational tools and still answer the wrong question: they describe the world as it was observed, with all its confounders, selection effects and feedback loops baked in.

The field has a useful ladder:

1. **Association** — what is: `P(Y | X)`.
2. **Intervention** — what if: `P(Y | do(X = x))`.
3. **Counterfactual** — what would have been: `P(Y_x | X = x', Y = y')`.

Each level needs more than the one below. Data alone gets you level 1. Level 2 needs assumptions, a design, or both. Level 3 needs a model of the individual unit. The rest of this note is the path from the bottom of that ladder to the top: why association misleads, how potential outcomes make the question precise, how graphs encode assumptions, how quasi-experiments borrow randomness from the world, and how machine learning fits into estimation without pretending to solve identification.

## 1. Association is not intervention

### Correlation is symmetric; causation is directed

`cor(X, Y)` does not care whether `X` causes `Y`, `Y` causes `X`, or a third variable causes both. Causation does. "Ice-cream sales and drowning deaths rise together" is a statement about a third variable, hot weather, and about people being outdoors; "eating ice cream causes drowning" is a different, much stronger claim.

The cleanest historical example is John Snow's 1854 cholera work in London. He compared households supplied by the Southwark and Vauxhall Waterworks Company, which drew water from sewage-polluted stretches of the Thames, with households supplied by Lambeth, which drew from the cleaner Seething Wells upstream. The Southwark and Vauxhall cholera rate was **fourteen times** the Lambeth rate. That is still an association, but Snow had a mechanism, a natural contrast, and a timing argument. The Broad Street pump investigation added a second kind of evidence: removing the pump handle is an intervention. The point is not that correlation is worthless; it is that correlation becomes causal evidence only when paired with a design or assumptions that explain why the comparison is fair.

### Simpson's paradox: the same table, two directions

Simpson's paradox is the phenomenon where an association in every stratum reverses when the strata are pooled. It was described by Pearson (1899) and Yule (1903) before Edward Simpson's 1951 paper; Colin Blyth named it "Simpson's paradox" in 1972.

The kidney-stone example is a real medical case. Treatment A is open surgery; treatment B is a less invasive procedure.

| Group | Treatment A | Treatment B |
|---|---:|---:|
| Small stones | **93%** (81/87) | 87% (234/270) |
| Large stones | **73%** (192/263) | 69% (55/80) |
| Combined | 78% (273/350) | **83%** (289/350) |

A wins in both strata, B wins overall. The reason is not mysterious: doctors gave the more effective but more invasive treatment A more often to the severe large-stone cases, and B more often to the easier small-stone cases. The pooled rate for each treatment is a weighted average of its stratum rates, with different weights. B's average is dominated by easy cases.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Kidney stone success rates. In small stones treatment A is 93 percent and B 87 percent. In large stones A is 73 percent and B 69 percent. Combined A is 78 percent and B 83 percent. A wins both strata but B wins the pooled comparison because B was used more on small, easier stones.">
<text class="h" x="20" y="22">Kidney stones: A wins each stratum, B wins pooled</text>
<text class="s m" x="20" y="55">Small</text>
<text class="s m" x="20" y="111">Large</text>
<text class="s m" x="20" y="167">Combined</text>
<rect class="bxa" x="120" y="40" width="205" height="20"/>
<text class="s" x="333" y="55">A 93% (81/87)</text>
<rect class="bx" x="120" y="64" width="191" height="20"/>
<text class="s" x="319" y="79">B 87% (234/270)</text>
<rect class="bxa" x="120" y="96" width="161" height="20"/>
<text class="s" x="289" y="111">A 73% (192/263)</text>
<rect class="bx" x="120" y="120" width="152" height="20"/>
<text class="s" x="280" y="135">B 69% (55/80)</text>
<rect class="bxa" x="120" y="152" width="172" height="20"/>
<text class="s" x="300" y="167">A 78% (273/350)</text>
<rect class="bx" x="120" y="176" width="183" height="20"/>
<text class="s" x="311" y="191">B 83% (289/350)</text>
<line class="gr" x1="20" y1="212" x2="460" y2="212"/>
<text class="s wa" x="20" y="236">A is given to more severe cases.</text>
<text class="s m" x="20" y="256">The pooled rate weights strata by sample size,</text>
<text class="s m" x="20" y="274">so it mixes treatment effect with case mix.</text>
<text class="s ok" x="20" y="294">Which number is causal depends on the graph and target.</text>
</svg>
<figcaption>Stratum-specific rates favour A; the pooled rate favours B because the strata are weighted differently. Pooling is not adjustment.</figcaption>
</figure>

The right reaction is not "always trust the stratified number." It depends on the causal question. If stone size is a confounder and you want the average effect in a population with a given stone-size mix, standardize both treatments to that same mix. If stone size modifies the effect, there may be no single number: report the stratum-specific effects. The graph tells you which variables to adjust for; the target population tells you how to weight them.

The UC Berkeley admissions example is the same structure with a different moral. In fall 1973, 12,763 graduate applicants were admitted at **41%** overall: **44%** of men (8,442 applicants) and **35%** of women (4,321). That looks like a large bias against women. But women applied disproportionately to departments with low admission rates. Within the six largest departments, women had higher admission rates in A, B, D and F, and lower rates in C and E. The aggregate gap was mostly a composition effect. A pooled analysis after correcting for department showed a small but statistically significant bias **in favour of** women. "Adjust for department" changes the estimand from "overall admissions" to "admissions within department"; neither number is automatically the right one.

### Ecological fallacy: groups are not people

The ecological fallacy is inferring an individual-level relationship from a group-level one. Robinson's 1950 study of US states found a **negative** correlation (−0.53, later corrected to −0.46) between the proportion of foreign-born residents and illiteracy; at the individual level, the correlation between foreign-born status and illiteracy was **positive** (+0.12). Immigrants tended to settle in more literate states, which created the aggregate negative association. The aggregate correlation is not wrong about states; it is wrong about individuals.

The baseball version is the Jeter/Justice reversal:

| Season | Derek Jeter | David Justice |
|---|---:|---:|
| 1995 | .250 (12/48) | **.253** (104/411) |
| 1996 | .314 (183/582) | **.321** (45/140) |
| Combined | **.310** (195/630) | .270 (149/551) |

Justice was better each year; Jeter was better combined, because the number of at-bats per year differed so much. This is the same arithmetic as Simpson's paradox, and the same warning: a rate is a ratio, and ratios do not add.

### Confounding: the third variable

A confounder is a common cause of treatment and outcome. It is the classical reason an association differs from an effect. The traditional definition (associated with treatment, associated with outcome, not on the path) is a useful slogan but not a complete criterion. Modern causal inference defines confounding through exchangeability: after conditioning on a sufficient adjustment set, the treated and untreated would have had the same counterfactual outcomes. In graph language, confounding is an open **backdoor path** between treatment and outcome.

Bradford Hill's 1965 list is often taught as "criteria," but Hill explicitly called them **viewpoints**: strength, consistency, specificity, temporality, biological gradient, plausibility, coherence, experiment, analogy. He wrote that none can bring indisputable evidence for or against a hypothesis and none is a sine qua non. Temporality (cause before effect) is the one most people treat as essential; the others are evidence weights, not checkboxes.

## 2. Potential outcomes: the definition that forces clarity

### Two numbers per unit, one observed

The potential-outcomes framework was introduced by Jerzy Neyman in 1923 for randomized experiments and generalized to observational studies by Donald Rubin in 1974. Paul Holland coined the name "Rubin causal model" in 1986.

For a binary treatment `A ∈ {0,1}` and unit `i`, let `Y_i(1)` be the outcome if treated and `Y_i(0)` the outcome if untreated. The observed outcome is

```text
Y_i = A_i * Y_i(1) + (1 - A_i) * Y_i(0)
```

The individual causal effect is `τ_i = Y_i(1) - Y_i(0)`. We can never see both for the same unit: this is the **fundamental problem of causal inference**. Every causal estimand is therefore a comparison of distributions, not a comparison of two observed numbers for one person.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Potential outcomes table for three units. Each row shows Y of 1, Y of 0, the individual effect and the observed outcome. Only one of the two potential outcomes is observed per unit; the other is missing. The average effect is the average of the effect column, but that column is never fully observed.">
<text class="h" x="20" y="24">The fundamental problem: one cell per row</text>
<text class="s m" x="30" y="56">unit</text>
<text class="s m" x="130" y="56" text-anchor="middle">Y(1)</text>
<text class="s m" x="230" y="56" text-anchor="middle">Y(0)</text>
<text class="s m" x="330" y="56" text-anchor="middle">effect</text>
<text class="s m" x="425" y="56" text-anchor="middle">observed</text>
<rect class="bxo" x="100" y="68" width="60" height="34"/>
<text class="mono" x="130" y="90" text-anchor="middle">1</text>
<rect class="bx dash" x="200" y="68" width="60" height="34"/>
<text class="mono m" x="230" y="90" text-anchor="middle">?</text>
<text class="mono" x="330" y="90" text-anchor="middle">?</text>
<text class="mono ok" x="425" y="90" text-anchor="middle">1</text>
<text class="s" x="30" y="90">Zeus</text>
<rect class="bx dash" x="100" y="112" width="60" height="34"/>
<text class="mono m" x="130" y="134" text-anchor="middle">?</text>
<rect class="bxo" x="200" y="112" width="60" height="34"/>
<text class="mono" x="230" y="134" text-anchor="middle">0</text>
<text class="mono" x="330" y="134" text-anchor="middle">?</text>
<text class="mono ok" x="425" y="134" text-anchor="middle">0</text>
<text class="s" x="30" y="134">Hera</text>
<rect class="bxo" x="100" y="156" width="60" height="34"/>
<text class="mono" x="130" y="178" text-anchor="middle">0</text>
<rect class="bx dash" x="200" y="156" width="60" height="34"/>
<text class="mono m" x="230" y="178" text-anchor="middle">?</text>
<text class="mono" x="330" y="178" text-anchor="middle">?</text>
<text class="mono ok" x="425" y="178" text-anchor="middle">0</text>
<text class="s" x="30" y="178">Demeter</text>
<line class="gr" x1="20" y1="204" x2="460" y2="204"/>
<text class="s ok" x="20" y="226">Solid box: observed. Dashed: counterfactual, missing.</text>
<text class="s m" x="20" y="248">ATE = E[Y(1) − Y(0)] is a contrast of distributions,</text>
<text class="s m" x="20" y="266">not an average of observed individual differences.</text>
</svg>
<figcaption>Each unit contributes one potential outcome. The effect column exists in principle but is never observed, which is why identification needs assumptions.</figcaption>
</figure>

### Estimands

- **ATE:** `E[Y(1) - Y(0)]` — average effect in the whole population.
- **ATT:** `E[Y(1) - Y(0) | A = 1]` — average effect on the treated.
- **CATE:** `E[Y(1) - Y(0) | X = x]` — effect for a covariate profile, used for targeting.
- **LATE:** average effect for compliers, the units whose treatment changes with an instrument.

For binary outcomes, report the scale: risk difference, risk ratio, or odds ratio. They can disagree about magnitude and even about which group looks better when baseline risk differs.

### The three identification conditions

For the ATE from observational data with covariates `L`, the standard conditions are:

1. **Exchangeability:** `Y(a) ⟂ A | L` for `a = 0,1`. Within `L`, treatment is as good as random.
2. **Positivity:** `P(A = a | L = l) > 0` for every `l` with `P(L = l) > 0`. Every covariate stratum has both treated and untreated units.
3. **Consistency:** `Y = Y(a)` when `A = a`, with a sufficiently well-defined intervention. This includes **SUTVA** (no interference between units, and one version of treatment), named by Rubin in 1980; Cox had already called the no-interaction part "no interaction between units" in 1958.

Under these conditions the g-formula identifies the ATE:

```text
E[Y(a)] = Σ_l E[Y | A = a, L = l] P(L = l)
```

Randomization makes exchangeability hold (in expectation) without covariates. Observational studies must argue for it. It cannot be tested from the data alone: you can never compare `Y(1)` and `Y(0)` for the same person. This is why causal inference is as much a design discipline as a statistical one.

### Target trial emulation

Hernán and Robins recommend specifying the **target trial** you would run if you could, then emulating each component with observational data:

- eligibility criteria,
- treatment strategies (intervention and comparator),
- assignment procedure,
- start of follow-up (time zero),
- outcome, follow-up period, and censoring,
- causal contrast,
- analysis plan.

This is not a ritual. It forces you to say which intervention you mean, whether it is sustained or point treatment, and which patients could plausibly have received either strategy. "The effect of obesity" is usually too vague; "the effect of a sustained 10 kg weight loss induced by diet" is a target trial. The phrase "no causation without manipulation" (Holland 1986) is a reminder to define the intervention, not a rule that only physically manipulable variables can be studied: a genetic variant, a policy, or a social exposure can be a well-defined cause even when we cannot intervene on it directly.

### Two traps: Lord's paradox and the Table 2 fallacy

**Lord's paradox (1967):** two statisticians analyze the same pre/post data. One compares change scores and sees no effect of the intervention; the other adjusts for baseline and sees an effect. Both analyses can be correct for different questions. If the question is "did the treatment change the change?", use the change analysis. If the question is "is the post-score different given baseline?", use the adjusted analysis. The causal question decides; the model does not.

**Table 2 fallacy (Westreich & Greenland, 2013):** a multivariable model reports coefficients for treatment and for every covariate. It is tempting to read each as a causal effect. But the covariates may be confounders of the treatment, mediators, colliders, or proxies, and the model that is valid for the treatment coefficient may be invalid for the others. A single table of coefficients is not a set of independent causal claims.

## 3. Pearl's framework: graphs, `do()`, and backdoor paths

### Structural causal models

Pearl's structural causal model (SCM) has endogenous variables `V`, exogenous variables `U`, and a set of functions

```text
V_i = f_i(pa_i, U_i)
```

where `pa_i` are the parents of `V_i` in the causal graph. The graph is a directed acyclic graph (DAG). An intervention `do(X = x)` replaces the equation for `X` with the constant `x`; it does not condition on `X = x`. That distinction is the whole point:

```text
P(Y | X = x)     seeing
P(Y | do(X = x)) doing
```

`do()` removes the arrows into `X`, so the backdoor paths that made `X` correlated with `Y` disappear. Conditioning leaves them open.

### Reading a DAG: chains, forks and colliders

- **Chain** `X → M → Y`: `M` is a mediator. Conditioning on `M` blocks the path, but it also removes the indirect effect. For a total effect, do not adjust for `M`.
- **Fork** `X ← C → Y`: `C` is a confounder. Conditioning on `C` blocks the backdoor path.
- **Collider** `X → S ← Y`: `S` is a common effect. Conditioning on `S` **opens** the path between `X` and `Y`. Not conditioning leaves it closed.

The collider rule is the one that surprises people. It is Berkson's paradox: if you only look at hospitalized patients, two diseases that are unrelated in the population can appear negatively associated, because either one gets you into the hospital. Selection on a common effect creates exactly this bias.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Three graph motifs. In a chain X to M to Y, conditioning on M blocks the path. In a fork X from C to Y, conditioning on C blocks the path. In a collider X to S from Y, conditioning on S opens the path. The verdict column says block, block, open.">
<defs><marker id="r115ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Conditioning: what it does to a path</text>
<text class="s m" x="20" y="60">chain</text>
<rect class="bx" x="110" y="42" width="40" height="26" rx="4"/><text class="s" x="130" y="60" text-anchor="middle">X</text>
<rect class="bxa" x="200" y="42" width="40" height="26" rx="4"/><text class="s" x="220" y="60" text-anchor="middle">M</text>
<rect class="bx" x="290" y="42" width="40" height="26" rx="4"/><text class="s" x="310" y="60" text-anchor="middle">Y</text>
<path class="ln" d="M150,55 H198" marker-end="url(#r115ca)"/><path class="ln" d="M240,55 H288" marker-end="url(#r115ca)"/>
<text class="s ok" x="360" y="60">adjust M: blocks</text>
<text class="s m" x="20" y="145">fork</text>
<rect class="bx" x="110" y="127" width="40" height="26" rx="4"/><text class="s" x="130" y="145" text-anchor="middle">X</text>
<rect class="bxa" x="200" y="127" width="40" height="26" rx="4"/><text class="s" x="220" y="145" text-anchor="middle">C</text>
<rect class="bx" x="290" y="127" width="40" height="26" rx="4"/><text class="s" x="310" y="145" text-anchor="middle">Y</text>
<path class="ln" d="M198,140 H152" marker-end="url(#r115ca)"/><path class="ln" d="M242,140 H288" marker-end="url(#r115ca)"/>
<text class="s ok" x="360" y="145">adjust C: blocks</text>
<text class="s m" x="20" y="230">collider</text>
<rect class="bx" x="110" y="212" width="40" height="26" rx="4"/><text class="s" x="130" y="230" text-anchor="middle">X</text>
<rect class="bxw" x="200" y="212" width="40" height="26" rx="4"/><text class="s" x="220" y="230" text-anchor="middle">S</text>
<rect class="bx" x="290" y="212" width="40" height="26" rx="4"/><text class="s" x="310" y="230" text-anchor="middle">Y</text>
<path class="ln" d="M150,225 H198" marker-end="url(#r115ca)"/><path class="ln" d="M290,225 H242" marker-end="url(#r115ca)"/>
<text class="s wa" x="360" y="230">adjust S: OPENS</text>
<line class="gr" x1="20" y1="270" x2="460" y2="270"/>
<text class="s m" x="20" y="294">Adjust for confounders and for pre-treatment variables that block</text>
<text class="s m" x="20" y="312">backdoor paths. Do not adjust for mediators (for a total effect)</text>
<text class="s wa" x="20" y="328">or for colliders. More covariates is not more causal.</text>
</svg>
<figcaption>A path is blocked by conditioning on a chain middle or a fork, but opened by conditioning on a collider. The graph tells you which is which.</figcaption>
</figure>

### Backdoor criterion and the adjustment formula

A **backdoor path** from `X` to `Y` is a path that starts with an arrow into `X`. It is a non-causal route that makes `X` and `Y` associated even if `X` has no effect on `Y`.

A set `Z` satisfies the **backdoor criterion** relative to `(X, Y)` if:

1. no element of `Z` is a descendant of `X`; and
2. `Z` blocks every backdoor path from `X` to `Y`.

Then

```text
P(y | do(x)) = Σ_z P(y | x, z) P(z)
```

This is the adjustment formula (also called the g-formula or standardization formula). It says: compare units with the same `Z`, then reweight to the population distribution of `Z`. Regression adjustment, matching, stratification and IP weighting are all computational routes to the same identifying expression.

### Frontdoor: when the mediator is the escape hatch

Sometimes there is unmeasured confounding between `X` and `Y`, but a mediator `M` is measured. The **frontdoor criterion** for `M` requires:

1. `M` intercepts every directed path from `X` to `Y`.
2. There is no unblocked backdoor path from `X` to `M`.
3. Every backdoor path from `M` to `Y` is blocked by `X`.

Then

```text
P(y | do(x)) = Σ_m P(m | x) Σ_x' P(y | m, x') P(x')
```

The intuition: `X → M` is clean, so the effect of `X` on `M` is identified; `M → Y` can be adjusted for `X`; combine the two. It is a beautiful result, but it needs a strong story: a mediator that is fully measured and not itself confounded with the outcome in ways `X` cannot block.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Left: backdoor. X points to Y, and C points to both X and Y. Adjusting for C blocks the backdoor path. Right: frontdoor. X points to M points to Y, while an unmeasured U points to X and Y. M is clean of backdoor paths from X and X blocks the M to Y backdoor, so the frontdoor formula identifies the effect.">
<defs><marker id="r115da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Two ways to identify an effect</text>
<text class="s ac" x="110" y="52" text-anchor="middle">backdoor</text>
<rect class="bxa" x="40" y="78" width="44" height="28" rx="4"/><text class="s" x="62" y="97" text-anchor="middle">C</text>
<rect class="bx" x="30" y="140" width="44" height="28" rx="4"/><text class="s" x="52" y="159" text-anchor="middle">X</text>
<rect class="bx" x="130" y="140" width="44" height="28" rx="4"/><text class="s" x="152" y="159" text-anchor="middle">Y</text>
<path class="ln" d="M62,106 V138" marker-end="url(#r115da)"/>
<path class="ln" d="M62,106 H150 V138" marker-end="url(#r115da)"/>
<path class="la" d="M74,154 H128" marker-end="url(#r115da)"/>
<text class="s ok" x="110" y="196" text-anchor="middle">adjust C</text>
<text class="s mono m" x="110" y="218" text-anchor="middle">P(y|x,z)P(z)</text>
<line class="gr" x1="240" y1="44" x2="240" y2="240"/>
<text class="s ac" x="360" y="52" text-anchor="middle">frontdoor</text>
<rect class="bx" x="270" y="78" width="44" height="28" rx="4"/><text class="s" x="292" y="97" text-anchor="middle">X</text>
<rect class="bxo" x="338" y="78" width="44" height="28" rx="4"/><text class="s" x="360" y="97" text-anchor="middle">M</text>
<rect class="bx" x="406" y="78" width="44" height="28" rx="4"/><text class="s" x="428" y="97" text-anchor="middle">Y</text>
<path class="ln" d="M314,92 H336" marker-end="url(#r115da)"/><path class="ln" d="M382,92 H404" marker-end="url(#r115da)"/>
<rect class="bxw dash" x="338" y="160" width="44" height="28" rx="4"/><text class="s" x="360" y="179" text-anchor="middle">U</text>
<path class="lw dash" d="M382,160 L430,108" marker-end="url(#r115da)"/>
<path class="lw dash" d="M338,160 L286,108" marker-end="url(#r115da)"/>
<text class="s wa" x="360" y="208" text-anchor="middle">unmeasured confounding</text>
<text class="s ok" x="360" y="230" text-anchor="middle">M is clean; X blocks M→Y</text>
<text class="s mono m" x="360" y="252" text-anchor="middle">Σ_m P(m|x) Σ_x' P(y|m,x')P(x')</text>
<line class="gr" x1="20" y1="272" x2="460" y2="272"/>
<text class="s m" x="20" y="296">Backdoor needs the confounders measured. Frontdoor needs a</text>
<text class="s m" x="20" y="314">mediator that is measured and itself unconfounded with Y.</text>
</svg>
<figcaption>The backdoor route adjusts for common causes; the frontdoor route uses a clean mediator when the common cause is unmeasured.</figcaption>
</figure>

### Do-calculus

The do-calculus is a set of three rules for rewriting expressions that contain `do()` into ordinary conditional probabilities, when the graph licenses it. They cover:

1. **Insert or delete observations:** under a `do()`, an observation can be dropped if it is d-separated from the outcome in the graph with incoming arrows to the intervention node removed.
2. **Exchange action and observation:** an action can be replaced by an observation if the corresponding graph (with arrows into the action node removed) licenses the exchange.
3. **Insert or delete actions:** an action can be dropped if it is d-separated from the outcome in a graph with appropriate arrows removed.

The details are easy to get wrong; the point is the theorem: if the rules can derive an expression with no `do()`, the effect is identified, and the resulting expression is estimable. For semi-Markovian models the do-calculus is complete: if it cannot identify the effect, no other method can either (Shpitser & Pearl 2006; Huang et al. 2006). If identification fails, do not report a point estimate as if it were identified. Report bounds, or a sensitivity analysis, or a different design.

### M-bias and the "adjust for everything" instinct

M-bias is the pre-treatment collider problem. Suppose `X ← U1 → M ← U2 → Y`, with `M` measured and unrelated to `X` or `Y` except as a common effect. Adjusting for `M` opens the path `X ← U1 → M ← U2 → Y`, creating bias that was not there before. Greenland described the structure in 2003. The practical rule is not "never adjust for pre-treatment variables"; it is "adjust for a set justified by the graph, not for everything you measured."

A related trap is adjusting for a descendant of treatment, a "bad control." If it is a mediator, you change the estimand; if it is a collider, you add bias.

## 4. Quasi-experiments: borrow randomness from the world

Quasi-experiments try to mimic a randomized contrast using a policy discontinuity, a natural assignment mechanism, or a timing shock. Each one trades a design assumption for the randomization you cannot do. The assumption is the price; state it and attack it.

### Instrumental variables

An instrument `Z` affects treatment `X` but affects the outcome `Y` only through `X`. The three core conditions are:

1. **Relevance:** `Z` is associated with `X`.
2. **Exclusion restriction:** `Z` affects `Y` only through `X` (no direct effect, no other pathway).
3. **Independence/exchangeability:** `Z` is as good as randomly assigned with respect to the potential outcomes (no common causes of `Z` and `Y`).

Under these conditions the IV estimand is the Wald ratio:

```text
β_IV = Cov(Z, Y) / Cov(Z, X)
```

which is also the reduced-form effect on `Y` divided by the first-stage effect on `X`. Two-stage least squares (2SLS) generalizes it: regress `X` on `Z` (and covariates), then regress `Y` on the fitted `X`. The first stage measures relevance; a weak first stage inflates variance and biases 2SLS toward OLS. A first-stage F above 10 is a common heuristic, not a guarantee.

With heterogeneous effects, a binary instrument and a monotonicity assumption (no defiers), IV identifies the **LATE** for compliers: people whose treatment would follow the instrument. Always-takers and never-takers contribute nothing. An IV estimate can differ from the ATE because it is a different estimand, for a different group.

<figure class="dg">
<svg viewBox="0 0 480 405" role="img" aria-label="Three quasi-experiment panels. IV: Z points to X points to Y, and unmeasured U points to X and Y; exclusion forbids Z pointing directly to Y. RDD: an outcome against a running variable jumps at cutoff c. DiD: two parallel pre-trends, then a treated group jumps after treatment while the control continues its trend; the effect is the extra jump.">
<defs><marker id="r115ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three designs, three identifying assumptions</text>
<text class="s ac" x="20" y="52">IV</text>
<rect class="bx" x="70" y="42" width="40" height="26" rx="4"/><text class="s" x="90" y="60" text-anchor="middle">Z</text>
<rect class="bx" x="160" y="42" width="40" height="26" rx="4"/><text class="s" x="180" y="60" text-anchor="middle">X</text>
<rect class="bx" x="250" y="42" width="40" height="26" rx="4"/><text class="s" x="270" y="60" text-anchor="middle">Y</text>
<path class="ln" d="M110,55 H158" marker-end="url(#r115ea)"/><path class="ln" d="M200,55 H248" marker-end="url(#r115ea)"/>
<rect class="bxw dash" x="160" y="100" width="40" height="26" rx="4"/><text class="s" x="180" y="118" text-anchor="middle">U</text>
<path class="lw dash" d="M180,100 V70" marker-end="url(#r115ea)"/><path class="lw dash" d="M200,113 H250" marker-end="url(#r115ea)"/>
<text class="s m" x="300" y="62">relevance</text><text class="s m" x="300" y="80">exclusion</text><text class="s m" x="300" y="98">independence</text>
<line class="gr" x1="20" y1="140" x2="460" y2="140"/>
<text class="s ac" x="20" y="168">RDD</text>
<path class="ln" d="M70,230 H300" marker-end="url(#r115ea)"/><path class="ln" d="M70,230 V170" marker-end="url(#r115ea)"/>
<text class="s m" x="285" y="250">running var</text><text class="s m" x="40" y="180">Y</text>
<path class="lw dash" d="M185,170 V238"/>
<text class="s m" x="185" y="258" text-anchor="middle">cutoff c</text>
<path class="la" d="M80,214 L180,198" /><path class="la" d="M190,190 L290,176"/>
<circle class="fa" cx="185" cy="198" r="3"/><circle class="fa" cx="190" cy="190" r="3"/>
<text class="s m" x="315" y="190">jump at c</text><text class="s m" x="315" y="208">continuity</text>
<line class="gr" x1="20" y1="276" x2="460" y2="276"/>
<text class="s ac" x="20" y="304">DiD</text>
<path class="ln" d="M70,366 H300" marker-end="url(#r115ea)"/><path class="ln" d="M70,366 V310" marker-end="url(#r115ea)"/>
<text class="s m" x="285" y="386">time</text><text class="s m" x="40" y="320">Y</text>
<path class="ln" d="M80,352 L180,336"/>
<path class="ln" d="M80,360 L180,344"/>
<path class="ln dash" d="M180,336 L290,320"/>
<path class="ln" d="M180,344 L290,328"/>
<path class="lo" d="M180,336 L290,300"/>
<text class="s m" x="300" y="314">dashed: counterfactual</text>
<text class="s ok" x="300" y="334">effect = extra jump</text>
<text class="s m" x="300" y="354">parallel trends</text>
<text class="s m" x="300" y="372">assumption</text>
</svg>
<figcaption>IV needs an exclusion restriction, RDD needs continuity at the cutoff, DiD needs parallel trends. None is proven by the estimate itself.</figcaption>
</figure>

**Mendelian randomization** is IV with genetic variants as instruments. Because alleles are randomly segregated at conception, genotype is plausibly independent of many lifestyle confounders and cannot be caused by the outcome. The same three assumptions return under different names: relevance, independence (no population stratification, dynastic effects, assortative mating), and exclusion (no horizontal pleiotropy). The design has produced useful corrections to observational epidemiology: hormone replacement therapy looked cardioprotective observationally but did not reduce cardiovascular events in randomized trials, and selenium supplementation looked protective against prostate cancer observationally but the SELECT trial found increased risk of prostate cancer. Neither example proves MR always right; they show why an instrument with a biological story can be more credible than a regression with a long covariate list.

### Regression discontinuity

RDD uses a cutoff. If treatment switches on at `X = c`, units just below and just above `c` are similar except for treatment, provided nothing else jumps at `c`. The estimand is the limit difference:

```text
τ_RDD = lim_{x↓c} E[Y | X = x] - lim_{x↑c} E[Y | X = x]
```

It is identified under continuity of the potential outcomes at the cutoff. Estimate with local linear regression on each side, a bandwidth chosen for bias-variance trade-off, and a triangular kernel if you want to weight near-cutoff points more. Check:

- no manipulation of the running variable (the McCrary density test, 2008),
- no discontinuity in pre-determined covariates,
- no other treatment changing at the same cutoff,
- robustness to bandwidth, polynomial order, and donut holes.

**Fuzzy RDD** is the case where the cutoff changes the probability of treatment rather than determining it. It is IV with the cutoff as the instrument; the estimand is a LATE for compliers at the cutoff. Regression kink designs exploit a change in slope rather than a jump (Nielsen, Sørensen & Taber 2010).

RDD's strength is also its limit: it identifies an effect **at the cutoff**, for the units near it. A scholarship effect at 80% is not the effect for a student at 50%.

### Difference-in-differences

The 2×2 DiD estimator is

```text
τ_DiD = (Y_treat,post - Y_treat,pre) - (Y_control,post - Y_control,pre)
```

It identifies the ATT under **parallel trends**: absent treatment, the treated and control groups would have changed by the same amount. It allows the groups to start at different levels, but not to be on different trends. It fails if the groups are on different trajectories for reasons unrelated to treatment, or if something else changes at the same time.

Card and Krueger's 1994 minimum-wage study is the canonical example. New Jersey raised its minimum wage from $4.25 to $5.05 in April 1992; Pennsylvania did not. Comparing fast-food employment in NJ and PA before and after, they estimated an average **+2.75 FTE** per store, contrary to the simple prediction that a higher wage reduces employment. The design is a DiD, and the result is a DiD estimate; the controversy is about measurement, not about whether the arithmetic is DiD.

With more than two periods and staggered adoption, the simple two-way fixed-effects regression can badly misbehave. Goodman-Bacon (2021) showed it is a weighted average of all 2×2 comparisons, including already-treated units used as controls; de Chaisemartin and D'Haultfœuille (2020) showed the weights can be negative, so the coefficient can be negative even when every group-time effect is positive. Modern alternatives estimate group-time ATTs and then aggregate them (Callaway & Sant'Anna 2021), or use estimators designed for heterogeneous timing.

### Synthetic control

When there is one treated unit (a state, a city, a company), synthetic control builds a counterfactual as a weighted average of untreated donor units. The weights are chosen so that the synthetic unit matches the treated unit's pre-treatment outcome path (and predictors) as closely as possible. Post-treatment, the gap between treated and synthetic is the estimated effect. It is DiD-like but allows the donor weights to fit the pre-period rather than assuming a common trend. Inference is usually by placebo: reassign treatment to each donor and see how unusual the real gap is. Abadie and coauthors developed the method; it has been used for tobacco-control policy, German reunification, and many other single-unit questions.

The target-trial framework applies to all of these designs. The question "what experiment would I run?" tells you whether the natural experiment is close enough: same eligibility, same treatment contrast, same time zero, same outcome.

## 5. Machine learning estimators: split identification from estimation

Once the effect is identified, ML has two jobs:

1. **Nuisance estimation:** estimate the outcome model `μ(a, x) = E[Y | A = a, X = x]` and the propensity score `e(x) = P(A = 1 | X = x)` flexibly.
2. **Heterogeneity:** estimate how the effect varies with `X`, for targeting or policy.

ML does not solve identification. A perfectly flexible model of `E[Y | A, X]` is still biased for a causal effect if `X` does not block all backdoor paths. Keep the two steps separate in your head and in your report.

### The classical estimators

- **G-formula / plug-in:** fit `μ(0,x)` and `μ(1,x)`, then average `μ(1,X) - μ(0,X)` over the sample. Correct if the outcome model is correct and the adjustment set is sufficient.
- **IP weighting:** weight each unit by `1 / e(x)` if treated and `1 / (1 - e(x))` if control. Correct if the propensity model is correct. Weights explode when `e(x)` is near 0 or 1, which is positivity failing.
- **Propensity-score matching:** Rosenbaum and Rubin (1983) showed `e(X)` is a balancing score: if ignorability holds given `X`, it holds given `e(X)`. Match or stratify on the score, then check covariate balance. Matching only uses observed covariates, and discarding unmatched units changes the estimand.
- **AIPW / doubly robust:** combine both models:

```text
ψ_AIPW = E[ μ(1,X) - μ(0,X)
           + A (Y - μ(1,X)) / e(X)
           - (1-A) (Y - μ(0,X)) / (1-e(X)) ]
```

The estimator is consistent if either the outcome model or the propensity model is correct, not necessarily both. That is the double-robustness property. It is not a free lunch: both models can be wrong, and extreme weights still hurt.
- **TMLE:** a plug-in estimator with a targeting step that fluctuates the initial outcome model so that the efficient influence function is solved. Also doubly robust, and it respects the bounds of the outcome. van der Laan and Rubin introduced it in 2006.

### Double machine learning

DML handles a subtle failure: if you plug a regularized ML model into an estimating equation, its regularization bias can dominate the variance. The fix has two parts:

1. **Neyman orthogonality:** use a moment whose derivative with respect to the nuisance functions is zero at the truth. In the partially linear model `Y = θ D + g(X) + ε`, with `m(X) = E[D | X]`, the orthogonalized regressor is `V = D - m(X)` and

```text
θ̂ = (Σ V_i D_i)^(-1) Σ V_i (Y_i - ĝ(X_i))
```

2. **Cross-fitting:** estimate the nuisances on folds that exclude the fold used for the moment. Your own observation never helps predict your own treatment or outcome, so overfitting cannot manufacture a spurious relationship.

The result is `√n`-consistent and asymptotically normal even when the nuisance learners converge slowly, provided their error product is `o(n^(-1/2))`. Chernozhukov et al. (2018) formalize this. The same recipe gives DML for ATEs, IV, and structural parameters.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Cross-fitting with three folds. For fold 1, models g and m are trained on folds 2 and 3, then predictions are made on fold 1. For fold 2, training uses folds 1 and 3, prediction on fold 2. For fold 3, training uses folds 1 and 2, prediction on fold 3. The three out-of-fold residual sets are combined into the orthogonal moment.">
<text class="h" x="20" y="24">Cross-fitting: out-of-fold predictions</text>
<text class="s m" x="20" y="58">fold 1</text>
<rect class="bxa" x="80" y="42" width="80" height="24" rx="4"/><text class="s" x="120" y="58" text-anchor="middle">train</text>
<rect class="bxa" x="170" y="42" width="80" height="24" rx="4"/><text class="s" x="210" y="58" text-anchor="middle">train</text>
<rect class="bxo" x="260" y="42" width="80" height="24" rx="4"/><text class="s" x="300" y="58" text-anchor="middle">predict</text>
<text class="s ok" x="355" y="58">→ residuals 1</text>
<text class="s m" x="20" y="104">fold 2</text>
<rect class="bxa" x="80" y="88" width="80" height="24" rx="4"/><text class="s" x="120" y="104" text-anchor="middle">train</text>
<rect class="bxo" x="170" y="88" width="80" height="24" rx="4"/><text class="s" x="210" y="104" text-anchor="middle">predict</text>
<rect class="bxa" x="260" y="88" width="80" height="24" rx="4"/><text class="s" x="300" y="104" text-anchor="middle">train</text>
<text class="s ok" x="355" y="104">→ residuals 2</text>
<text class="s m" x="20" y="150">fold 3</text>
<rect class="bxa" x="80" y="134" width="80" height="24" rx="4"/><text class="s" x="120" y="150" text-anchor="middle">train</text>
<rect class="bxa" x="170" y="134" width="80" height="24" rx="4"/><text class="s" x="210" y="150" text-anchor="middle">train</text>
<rect class="bxo" x="260" y="134" width="80" height="24" rx="4"/><text class="s" x="300" y="150" text-anchor="middle">predict</text>
<text class="s ok" x="355" y="150">→ residuals 3</text>
<line class="gr" x1="20" y1="178" x2="460" y2="178"/>
<text class="s m" x="20" y="202">Every observation is predicted by a model that did not train on it.</text>
<text class="s mono ac" x="20" y="232">θ̂ = (Σ V_i D_i)⁻¹ Σ V_i (Y_i − ĝ(X_i))</text>
<text class="s m" x="20" y="258">V_i = D_i − m̂(X_i): treatment residualized on X.</text>
<text class="s m" x="20" y="280">Neyman orthogonality + cross-fitting = valid √n inference</text>
<text class="s m" x="20" y="298">even when each nuisance model converges slowly.</text>
</svg>
<figcaption>Cross-fitting removes the own-observation overfitting that would otherwise bias a plug-in ML estimator; orthogonality removes first-order nuisance bias.</figcaption>
</figure>

### Heterogeneous effects

- **S-learner:** one outcome model with treatment as a feature, `μ(x, a)`. Simple, but the treatment effect is just one coefficient among many and regularization may shrink it to zero.
- **T-learner:** separate models for treated and control, `μ1(x)` and `μ0(x)`, effect `μ1 - μ0`. Good with balanced arms; bad when one arm is small.
- **X-learner:** impute individual effects in each arm, model them, then combine the two models with weights. Designed for imbalanced treatment groups (Künzel et al. 2019).
- **Causal trees and forests:** split to maximize heterogeneity in treatment effect, not outcome. Athey and Imbens (2016) introduced causal trees with "honest" splitting; Wager and Athey (2018) proved pointwise consistency and asymptotic normality for causal forests under unconfoundedness. Generalized random forests (Athey, Tibshirani & Wager 2019) extend the idea to local moment estimation. These give CATE estimates and confidence intervals, but they are only as good as the identification assumptions.
- **R-learner:** residualize `Y` on `X` and `D` on `X`, then minimize the R-loss `[(Y - m(X)) - (D - e(X)) τ(X)]^2` over `τ`. It isolates the causal signal from the nuisance components (Nie & Wager 2021).

### Neural and representation approaches

- **TARNet / CFR (Shalit et al. 2017):** a shared representation `Φ(x)` with separate outcome heads for treated and control. CFR adds an integral probability metric penalty to make the treated and control representations similar. The generalization bound is a sum of representation error and distribution mismatch.
- **Dragonnet (Shi et al. 2019):** a shared representation with an outcome head and a propensity head, plus targeted regularization. It exploits the sufficiency of the propensity score for adjustment.
- **CEVAE (Louizos et al. 2017):** when confounders are only indirectly observed through proxies, a latent-variable VAE models the hidden confounder and the treatment/outcome heads. It is a modeling idea, not a license to ignore unmeasured confounding: the latent variable is identified only through its proxies and assumptions.

The honest summary: neural nets are flexible nuisance estimators and representation learners. They can reduce misspecification, and they can share strength across arms. They cannot create overlap or measure an unmeasured confounder.

### Causal discovery, representation learning, transportability

- **Causal discovery:** the PC algorithm (Spirtes & Glymour 1990) uses conditional-independence tests to recover a Markov equivalence class of DAGs, assuming faithfulness. Constraint-based, score-based and functional methods each add assumptions (acyclicity, no hidden confounders, linearity, non-Gaussianity). Discovery is useful for generating hypotheses; it is not a substitute for design.
- **Causal representation learning:** in images, text and audio, the "variables" are not given. Schölkopf et al. (2021) frame the problem of learning disentangled, causally meaningful representations from low-level observations. This is an open research area, not a solved preprocessing step.
- **Transportability:** an effect estimated in one population may not hold in another. Pearl and Bareinboim's transportability theory uses selection diagrams to state which mechanisms differ and which can be reweighted. External validity is a causal problem, not a footnote.

## 6. What goes wrong, and how to check

Causal errors are usually structural, not computational. The useful taxonomy from Hernán and Robins is **confounding, selection, measurement**:

| Failure | What it looks like | A check |
|---|---|---|
| Unmeasured confounding | Treatment and outcome share an unmeasured cause | Negative control outcome; sensitivity analysis; IV/RDD/DiD with a different assumption |
| Selection / collider | You conditioned on a common effect (hospital, survival, responding to a survey) | Draw the selection node; test whether inclusion opens a path; weight for attrition |
| Measurement error | Treatment or outcome measured with noise | Validate against a second source; simulate the expected attenuation |
| Reverse causation | Outcome causes treatment | Temporal ordering; lagged exposure; instrument |
| Interference | One unit's outcome depends on another's treatment | Cluster/network designs; exposure mapping; SUTVA is not optional |
| Noncompliance | Assigned ≠ received | ITT and per-protocol/LATE; never call the as-treated comparison randomized |
| Positivity violation | Some covariate strata have only one treatment | Overlap diagnostics; trim or change the target population |
| Model misspecification | Wrong functional form, wrong adjustment set | Flexible nuisances; DML; pre-specified sensitivity analyses |
| p-hacking / multiverse | Many specifications, one reported | Pre-registration; multiverse table; holdout |

Useful falsification tests:

- **Pre-trends** in DiD (necessary, not sufficient; flat pre-trends do not prove parallel post-trends).
- **Placebo outcomes** that treatment should not affect.
- **Negative control exposures** that cannot affect the outcome.
- **Dose-response**: more exposure, more effect, if the mechanism predicts it.
- **Overidentification**: with more instruments than endogenous variables, test whether they agree.
- **Bandwidth/functional-form sensitivity** in RDD.
- **Sensitivity analysis**: how strong would an unmeasured confounder have to be to explain away the effect? Report the threshold, not just "robust."
- **Calibration on held-out data** for CATE models: does the predicted effect match the observed effect in each score decile?

A good causal report states the estimand, the identification assumption, the design, the estimator, the diagnostics, and the sensitivity analysis. It does not report a coefficient as "the effect" without that chain.

## 7. History and ethics

The field's history is a sequence of hard-won distinctions:

- **1854:** John Snow's cholera work; water source contrast and the Broad Street pump.
- **1923:** Neyman's potential outcomes for randomized experiments.
- **1950s–60s:** Doll and Hill's smoking–lung cancer studies; Bradford Hill's 1965 viewpoints.
- **1974:** Rubin generalizes potential outcomes to observational studies.
- **1980s–90s:** Rosenbaum and Rubin's propensity score (1983); Robins' g-methods for time-varying treatments; Pearl's graphical methods.
- **2000s–2020s:** target trial emulation, doubly robust ML, causal forests, DML, and the modern DiD literature.

The ethics are not separable from the methods. The **Tuskegee Study of Untreated Syphilis in the Negro Male** ran from 1932 to 1972: 399 men with latent syphilis and 201 controls, mostly impoverished African-American sharecroppers in Macon County, Alabama. Penicillin became standard treatment by the mid-1940s; the men were not told their diagnosis and were prevented from getting treatment. By the end, **28 men had died directly from syphilis, 100 from related complications, 40 wives had been infected, and 19 children were born with congenital syphilis**. The study ended after a press leak in 1972. The revelation led to the 1979 Belmont Report and to modern IRB and informed-consent rules.

The methodological lesson: a study can be perfectly "observational" and still be an unethical experiment on people. The ethical lesson: who bears the risk and who gets the knowledge is part of the design, not an afterthought. Target-trial thinking helps here too: it makes the intervention and the comparison explicit, so the people affected can see what is being proposed.

## Sources

**Textbooks and overviews**

- Hernán, M. A. & Robins, J. M. *Causal Inference: What If* (2025 online edition) — potential outcomes, identifiability conditions, target trial, g-methods, IV. <https://miguelhernan.org/whatifbook>
- Pearl, J. *Causality: Models, Reasoning, and Inference* (2nd ed., 2009) — SCMs, do-calculus, backdoor/frontdoor.
- Pearl, J. "Causal Inference in Statistics: An Overview" (2009) — the backdoor criterion and adjustment formula.
- Pearl, J. "The Seven Tools of Causal Inference" (2019) — the causal hierarchy, do-calculus, transportability.
- Wager, S. *Causal Inference: A Statistical Learning Approach* (draft, 2026) — propensity scores, DML, heterogeneous effects.

**Foundational papers**

- Neyman, J. (1923). "On the Application of Probability Theory to Agricultural Experiments."
- Rubin, D. B. (1974). "Estimating Causal Effects of Treatments in Randomized and Nonrandomized Studies."
- Holland, P. W. (1986). "Statistics and Causal Inference." *JASA*.
- Rosenbaum, P. R. & Rubin, D. B. (1983). "The Central Role of the Propensity Score in Observational Studies for Causal Effects." *Biometrika*.
- Robins, J. M. (1986). "A New Approach to Causal Inference in Mortality Studies with a Sustained Exposure Period."
- Hernán, M. A. & Robins, J. M. (2016). "Using Big Data to Emulate a Target Trial When a Randomized Trial Is Not Available." *AJE*.
- Greenland, S. (2003). "Quantifying Biases in Causal Models: Classical Confounding vs Collider-Stratification Bias." *Epidemiology*.
- Westreich, D. & Greenland, S. (2013). "The Table 2 Fallacy." *AJE*.
- Bradford Hill, A. (1965). "The Environment and Disease: Association or Causation?" *Proc R Soc Med*.

**Quasi-experiments**

- Thistlethwaite, D. L. & Campbell, D. T. (1960). "Regression-Discontinuity Analysis."
- McCrary, J. (2008). "Manipulation of the Running Variable in the Regression Discontinuity Design." *Journal of Econometrics*.
- Card, D. & Krueger, A. B. (1994). "Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New Jersey and Pennsylvania." *AER*.
- Imbens, G. W. & Angrist, J. D. (1994). "Identification and Estimation of Local Average Treatment Effects." *Econometrica*.
- Angrist, J. D., Imbens, G. W. & Rubin, D. B. (1996). "Identification of Causal Effects Using Instrumental Variables." *JASA*.
- Abadie, A., Diamond, A. & Hainmueller, J. (2010). "Synthetic Control Methods for Comparative Case Studies." *JASA*.
- Callaway, B. & Sant'Anna, P. H. C. (2021). "Difference-in-Differences with Multiple Time Periods." *Journal of Econometrics*. arXiv:1803.09015.
- de Chaisemartin, C. & D'Haultfœuille, X. (2020). "Two-Way Fixed Effects Estimators with Heterogeneous Treatment Effects." *AER*. arXiv:1803.08807.
- Goodman-Bacon, A. (2021). "Difference-in-Differences with Variation in Treatment Timing." *Journal of Econometrics*.

**ML estimators**

- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. & Robins, J. (2018). "Double/Debiased Machine Learning for Treatment and Structural Parameters." *Econometrics Journal*. arXiv:1608.00060.
- van der Laan, M. J. & Rubin, D. (2006). "Targeted Maximum Likelihood Learning." *International Journal of Biostatistics*.
- Künzel, S. R., Sekhon, J. S., Bickel, P. J. & Yu, B. (2019). "Metalearners for Estimating Heterogeneous Treatment Effects Using Machine Learning." *PNAS*. arXiv:1706.03461.
- Wager, S. & Athey, S. (2018). "Estimation and Inference of Heterogeneous Treatment Effects Using Random Forests." *JASA*. arXiv:1510.04342.
- Athey, S., Tibshirani, J. & Wager, S. (2019). "Generalized Random Forests." *Annals of Statistics*. arXiv:1610.01271.
- Nie, X. & Wager, S. (2021). "Quasi-Oracle Estimation of Heterogeneous Treatment Effects." *Biometrika*. arXiv:1712.04912.
- Shalit, U., Johansson, F. D. & Sontag, D. (2017). "Estimating Individual Treatment Effect: Generalization Bounds and Algorithms." arXiv:1606.03976.
- Shi, C., Blei, D. M. & Veitch, V. (2019). "Adapting Neural Networks for the Estimation of Treatment Effects." arXiv:1906.02120.
- Louizos, C., Shalit, U., Mooij, J., Sontag, D., Zemel, R. & Welling, M. (2017). "Causal Effect Inference with Deep Latent-Variable Models." arXiv:1705.08821.

**Discovery, representation and transportability**

- Spirtes, P., Glymour, C. & Scheines, R. (2000). *Causation, Prediction, and Search*.
- Schölkopf, B., Locatello, F., Bauer, S., Ke, N. R., Kalchbrenner, N., Goyal, A. & Bengio, Y. (2021). "Towards Causal Representation Learning." arXiv:2102.11107.
- Pearl, J. & Bareinboim, E. (2014). "External Validity: From Do-Calculus to Transportability Across Populations." *Statistical Science*.
