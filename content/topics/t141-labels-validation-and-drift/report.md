# 141 — Labels, validation & drift

**Part:** 04 Classical Machine Learning · Data Preparation & Feature Engineering
**Status:** done
**Method:** read the section's long reads, follow each lead to a primary source, keep only what two sources agree on

## What we are looking at

Supervised learning needs pairs `(x, y)`. The `x` is usually given; the `y` is usually made by a person. Everything in this topic is about that second half: how to produce `y` consistently, how to check that you did, how to get more `y` for less money, and how to notice when the world that produced `y` has changed.

Labels behave like measurements, not like facts. They have a process, an error rate, and a drift. A model cannot be more accurate than the labels used to measure it, and it cannot learn a distinction the labels never encode. That is why label work pays better than another architecture most of the time.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="The label lifecycle as a loop: define the task, write guidelines, run a pilot and measure agreement, annotate, adjudicate, train, validate the data, monitor drift, then revise the guidelines when drift or bad labels appear.">
<defs><marker id="t141d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The label lifecycle</text>
<rect class="bxa" x="10" y="40" width="105" height="34" rx="5"/><text class="s" x="62" y="62" text-anchor="middle">define task</text>
<rect class="bxa" x="135" y="40" width="105" height="34" rx="5"/><text class="s" x="187" y="62" text-anchor="middle">guidelines</text>
<rect class="bxa" x="260" y="40" width="105" height="34" rx="5"/><text class="s" x="312" y="62" text-anchor="middle">pilot + IAA</text>
<rect class="bxa" x="385" y="40" width="85" height="34" rx="5"/><text class="s" x="427" y="62" text-anchor="middle">annotate</text>
<path class="la" d="M115,57 H133" marker-end="url(#t141d1a)"/>
<path class="la" d="M240,57 H258" marker-end="url(#t141d1a)"/>
<path class="la" d="M365,57 H383" marker-end="url(#t141d1a)"/>
<path class="la" d="M427,74 V128" marker-end="url(#t141d1a)"/>
<rect class="bxo" x="385" y="130" width="85" height="34" rx="5"/><text class="s" x="427" y="152" text-anchor="middle">adjudicate</text>
<rect class="bxo" x="260" y="130" width="105" height="34" rx="5"/><text class="s" x="312" y="152" text-anchor="middle">train</text>
<rect class="bxo" x="135" y="130" width="105" height="34" rx="5"/><text class="s" x="187" y="152" text-anchor="middle">validate</text>
<rect class="bxo" x="10" y="130" width="105" height="34" rx="5"/><text class="s" x="62" y="152" text-anchor="middle">monitor drift</text>
<path class="lo" d="M385,147 H367" marker-end="url(#t141d1a)"/>
<path class="lo" d="M260,147 H242" marker-end="url(#t141d1a)"/>
<path class="lo" d="M135,147 H117" marker-end="url(#t141d1a)"/>
<path class="lw dash" d="M62,130 V100 H187 V76" marker-end="url(#t141d1a)"/>
<text class="s wa" x="202" y="117">drift or bad labels: revise</text>
<text class="s" x="20" y="188">Every stage leaves evidence; monitoring closes the loop.</text>
<text class="s m" x="20" y="210">A gold set is the slice you trust to measure everything.</text>
</svg>
<figcaption>Labels are a process with a feedback edge, not a one-time file drop.</figcaption>
</figure>

## The labeling problem

The label is the target, and the target is a judgment. "Is this email spam?" has an answer in most cases, but "is this comment toxic?", "is this scan malignant?", "is this reply helpful?" all sit on a boundary that a person draws. Two reasonable people can draw it differently, and both can be right about different things.

Four costs show up in every labeling project:

- **Time.** A trained annotator might do 200 short emails an hour. 50,000 emails is 250 hours, about six person-weeks before review. Medical images, legal spans, or long documents are far slower.
- **Expertise.** The people who can decide may be radiologists, lawyers, or the two engineers who understand the system. Their hours are the scarcest resource in the project.
- **Consistency.** One annotator's boundary can drift across a week, or differ from another's from the start. Unchecked, this becomes invisible label noise.
- **Re-labeling.** When the taxonomy changes, old labels may no longer mean what the new ones mean. A taxonomy change is a data migration, not a docs edit.

The fourth cost is the one people forget. A label is a tuple `(value, definition, annotator, time)`. If you keep only `value`, you cannot tell later whether "spam" in January means what "spam" means in June. Datasheets for datasets make this explicit by asking for the process that produced the data, not just the data ([Gebru et al., 2021](https://arxiv.org/abs/1803.09010)).

### Noise is not one thing

It helps to name the failure modes, because each has a different fix:

| Kind | What it looks like | Usual fix |
|---|---|---|
| Overt / random | flipped labels, unrelated to content | audit, confident learning, relabel |
| Systematic | an annotator or a rule is biased in one direction | per-annotator analysis, strata, adjudication |
| Ambiguous | the item genuinely admits more than one label | priority rules in the guideline, a "flag" label |
| Boundary | two categories overlap by definition | merge, split, or order the taxonomy |
| Missing | abstain or "skip" | decide whether abstain is a class or a gap |
| Stale | the definition changed, the old labels did not | version labels, re-label a sample |

The ceiling argument is simple. If the evaluation labels are right with probability `q`, a perfect model agrees with them about `q` of the time. A model that learns the annotator's quirks can score higher on that test set while being worse in reality. That is not a hypothetical: label noise is often correlated with features (long emails get marked spam), so a model can learn the bias. This is why fixing labels moves metrics more than tuning models: in the often-cited audit, about 8% of a sentiment training set was flipped, and relabeling lifted the same baseline model from 87% to 94%.

The public numbers are just as sobering. Northcutt, Athalye and Mueller checked the test sets of ten standard datasets and estimated at least **3.3% label errors on average**, at least **6% in the ImageNet validation set**, with **51% of the algorithmically flagged candidates confirmed wrong** by human review ([Northcutt et al., 2021](https://arxiv.org/abs/2103.14749)). They also found that with enough test noise, a smaller model can be the better deployment choice. The measuring stick, not the model, was the problem.

## Writing annotation guidelines that actually work

A guideline is the specification of the label. "Label each email spam or not" is a topic, not a specification. A specification answers the cases:

- What is the **unit**? The whole email, the sender, one link, one sentence?
- What is the **decision**? Which properties must hold, in operational terms?
- What is the **priority** when two labels apply? (e.g. phishing beats marketing)
- What is the **boundary**? A user who opted in to a newsletter: spam or ham?
- What is **not** the task? Sarcasm, opinion, or intent may be out of scope.
- What do I do when I **cannot decide**? Flag it; do not guess silently.

The three ingredients that make a guideline usable are positive examples for each class, near-miss negatives ("this looks like spam but is not, because the user signed up"), and an escalation path ("if undecided after 30 seconds, flag for review"). One day of writing saved weeks of re-labeling is a common experience, not an exaggeration.

Two practices make the guideline empirical instead of aspirational:

1. **Pilot on 100–200 items** with a handful of annotators, then compute agreement **per category**, not just overall. Low agreement on one category is evidence of an ambiguous definition, not of a bad annotator. Revise and re-pilot.
2. **Version the guideline.** Date every change, and keep the label's version with the label. When you change the definition, re-label the pilot and a sample of the old data, and treat the rest as a different dataset.

The tooling matters less than the loop, but pick one that supports the loop: [Label Studio](https://labelstud.io/guide/) for text, image, audio and video, [CVAT](https://docs.cvat.ai/) for video and bounding boxes, [Prodigy](https://prodi.gy/docs/) for NLP with active learning built in.

One more finding worth carrying: in a study of 57,648 segmented images from 924 annotators across four annotation companies and MTurk, vendors beat MTurk, but the vendors' internal QA added only marginal improvement. Improving the labeling instructions did more than adding QA layers ([Boor et al., 2025](https://arxiv.org/abs/2407.17596)). Instructions are the intervention with the best return.

## Measuring annotator agreement

Agreement is a check on the process, not a proof of correctness. It answers three questions:

- Is the task defined well enough that two careful people apply the same rule?
- Which annotator, category, or stratum is drifting?
- How much noise is in the labels that will be used for evaluation?

It does **not** answer "are the labels right". Two annotators can share the same misconception and agree perfectly. Agreement is the upper bound of accuracy, not accuracy.

### Why raw percent agreement fails

Suppose 95% of emails are ham. Two annotators who always answer "ham" agree 95% of the time and have learned nothing. Raw agreement is inflated by the class distribution, so it cannot compare tasks with different prevalence or annotators with different tendencies.

The fix is chance correction. Estimate how often the annotators would agree if each kept their own labeling tendencies but assigned labels at random, then subtract that:

```
κ = (p_observed − p_expected) / (1 − p_expected)
```

The numerator is agreement above chance; the denominator is the room above chance, so perfect agreement gives 1 and chance gives 0. The same idea underlies Cohen's κ, Fleiss' κ, Scott's π and Krippendorff's α; they differ in how `p_expected` is defined and what designs they allow.

### Designing the measurement

- **Overlap:** double-label a sample, commonly 10–20% of items, either random or stratified by difficulty and class. For 100,000 items, 15% is 15,000 double-labeled items, enough for per-category and per-annotator estimates.
- **Report per category and per annotator**, not only one global number. A global 0.7 can hide a 0.9 category and a 0.3 one.
- **Report uncertainty.** Numbers on a sample need confidence intervals (bootstrap over items is the standard for α and κ). A kappa of 0.65 ± 0.1 is a different statement from 0.65 ± 0.02.
- **Set the target by task subjectivity.** Objective tasks can aim high (0.8+); inherently subjective ones (offensiveness, preference, aesthetics) often top out lower, and there the disagreement pattern is itself the signal.
- **Do not tune the metric to the threshold.** Deciding the coefficient after seeing the number is how agreement gets gamed.

When more than one label per item exists, you also have to decide how to turn many judgments into one gold label: majority vote (simple, biases toward the majority class), Dawid–Skene (an EM model of each annotator's error rates, [Dawid & Skene, 1979](https://doi.org/10.2307/2346806)), MACE ([Hovy et al., 2013](https://aclanthology.org/N13-1020/)), or adjudication by an expert. Aggregation is a model, and it deserves the same skepticism as any other model.

### Which coefficient fits which design

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="A decision chart. For two raters with no missing data use Cohen's kappa, or weighted kappa for ordinal labels. For three or more raters with the same number of ratings per item use Fleiss' kappa. For any design with missing values or any scale use Krippendorff's alpha. Alpha generalizes the others.">
<text class="h" x="20" y="22">Which agreement coefficient?</text>
<rect class="bxa" x="10" y="40" width="145" height="52" rx="5"/><text class="s" x="82" y="62" text-anchor="middle">2 raters</text><text class="s m" x="82" y="80" text-anchor="middle">no missing items</text>
<rect class="bxa" x="170" y="40" width="145" height="52" rx="5"/><text class="s" x="242" y="62" text-anchor="middle">3+ raters</text><text class="s m" x="242" y="80" text-anchor="middle">same n per item</text>
<rect class="bxa" x="330" y="40" width="145" height="52" rx="5"/><text class="s" x="402" y="62" text-anchor="middle">any design</text><text class="s m" x="402" y="80" text-anchor="middle">missing allowed</text>
<path class="la" d="M82,92 V118" marker-end="url(#t141d2a)"/>
<path class="la" d="M242,92 V118" marker-end="url(#t141d2a)"/>
<path class="la" d="M402,92 V118" marker-end="url(#t141d2a)"/>
<defs><marker id="t141d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="120" width="145" height="46" rx="5"/><text class="s" x="82" y="142" text-anchor="middle">Cohen's κ</text><text class="s m" x="82" y="160" text-anchor="middle">weighted κ</text>
<rect class="bx" x="170" y="120" width="145" height="46" rx="5"/><text class="s" x="242" y="142" text-anchor="middle">Fleiss' κ</text><text class="s m" x="242" y="160" text-anchor="middle">Scott's π, pooled</text>
<rect class="bx" x="330" y="120" width="145" height="46" rx="5"/><text class="s" x="402" y="142" text-anchor="middle">Krippendorff's α</text><text class="s m" x="402" y="160" text-anchor="middle">any scale</text>
<rect class="bx" x="10" y="195" width="465" height="56" rx="5"/>
<text class="s" x="242" y="216" text-anchor="middle">α generalizes: Scott's π and Fleiss' κ asymptotically,</text>
<text class="s" x="242" y="234" text-anchor="middle">ICC for interval data, Spearman's ρ for ordinal ranks.</text>
<text class="s" x="242" y="250" text-anchor="middle">It also accepts unequal numbers of raters per item.</text>
<text class="s wa" x="20" y="276">Skewed marginals? κ can look low while agreement is high:</text>
<text class="s wa" x="20" y="294">also report PABAK or AC1.</text>
</svg>
<figcaption>Choose by design first: rater count, missing data, and the scale of the labels decide which coefficient is legitimate.</figcaption>
</figure>

## Cohen's kappa

Cohen's κ ([Cohen, 1960](https://doi.org/10.1177/001316446002000104)) is for **two raters**, the **same items**, **no missing values**, and nominal categories (weighted versions handle ordinal).

For the 2×2 table with cells `a` (both yes), `b` (1 yes, 2 no), `c` (1 no, 2 yes), `d` (both no):

```
p_o = (a + d) / n
p_e = [(a+b)(a+c) + (c+d)(b+d)] / n²
κ   = (p_o − p_e) / (1 − p_e)
```

A worked example with 10 emails, one disagreement:

- annotator 1: S S H S H H S S H S (6 spam, 4 ham)
- annotator 2: S S H H H H S S H S (5 spam, 5 ham)
- `p_o = 9/10 = 0.90`
- `p_e = 0.6·0.5 + 0.4·0.5 = 0.50`
- `κ = (0.90 − 0.50) / (1 − 0.50) = 0.80`

`p_e` is the product of each rater's marginal probabilities, summed over categories. It is the agreement expected if each rater kept their own yes/no tendency but assigned it randomly.

### Interpreting and misinterpreting kappa

The often-quoted bands are Landis and Koch's: `< 0` poor, `0–0.20` slight, `0.21–0.40` fair, `0.41–0.60` moderate, `0.61–0.80` substantial, `0.81–1` almost perfect ([Landis & Koch, 1977](https://doi.org/10.2307/2529310)). The authors called them arbitrary, and later writers agree; Fleiss's own bands were `> 0.75` excellent, `0.40–0.75` fair to good, `< 0.40` poor. Use them as vocabulary, not as a pass/fail gate.

Two structural complaints matter:

- **Prevalence:** when one class is rare, κ is pulled down even with high agreement (the "high agreement, low kappa" paradox, [Feinstein & Cicchetti, 1990](https://doi.org/10.1016/0895-4356(90)90158-L)). PABAK ([Byrt et al., 1993](https://doi.org/10.1016/0895-4356(93)90018-V)) removes this by using `2·p_o − 1` for two raters, and Gwet's AC1 ([Gwet, 2014](https://agreestat.com)) uses a chance model that is less sensitive to skewed marginals.
- **Chance model:** Kane's criticism is that κ assumes raters are statistically independent, which is the wrong baseline for coders applying a shared codebook. Krippendorff makes the same point and argues for α.

Neither complaint says kappa is useless. It says: report the coefficient, the marginals, and raw agreement together, and do not compare kappas across tasks with different prevalence.

## Fleiss' kappa

Fleiss' κ ([Fleiss, 1971](https://doi.org/10.1037/h0031619)) extends the chance-corrected idea to **any number of raters** when every item receives the **same number `n`** of ratings (the raters may differ from item to item; only the count must be fixed). Categories are nominal.

For item `i` with `n_ij` raters choosing category `j`:

```
P_i = 1/(n(n−1)) · Σ_j n_ij(n_ij − 1)
P̄   = mean(P_i)
p_j = (Σ_i n_ij) / (N·n)          # overall share of category j
P̄_e = Σ_j p_j²
κ   = (P̄ − P̄_e) / (1 − P̄_e)
```

`P_i` is the share of rater pairs on item `i` that agree; it is 1 when all raters agree and 0 when they are all split. `P̄_e` is the chance agreement implied by the pooled category shares.

A small worked example: 6 items, 3 raters, categories A/B/C.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Six items rated by three raters. Item one is A A A with P_i 1.000; item two A A B with 0.333; item three B B C with 0.333; item four C C C with 1.000; item five A B C with 0.000; item six B B B with 1.000. The mean P_i is 0.611, expected agreement from category shares is 0.340, and Fleiss' kappa is 0.411.">
<text class="h" x="20" y="22">Fleiss' κ: 6 items, 3 raters</text>
<text class="s m" x="40" y="54" text-anchor="middle">item</text>
<text class="s m" x="110" y="54" text-anchor="middle">r1</text>
<text class="s m" x="150" y="54" text-anchor="middle">r2</text>
<text class="s m" x="190" y="54" text-anchor="middle">r3</text>
<text class="s m" x="280" y="54" text-anchor="middle">P_i</text>
<text class="mono s" x="40" y="79" text-anchor="middle">1</text>
<rect class="bx" x="92" y="62" width="36" height="24"/><text class="mono s" x="110" y="79" text-anchor="middle">A</text>
<rect class="bx" x="132" y="62" width="36" height="24"/><text class="mono s" x="150" y="79" text-anchor="middle">A</text>
<rect class="bx" x="172" y="62" width="36" height="24"/><text class="mono s" x="190" y="79" text-anchor="middle">A</text>
<text class="mono s" x="280" y="79" text-anchor="middle">1.000</text>
<text class="mono s" x="40" y="107" text-anchor="middle">2</text>
<rect class="bx" x="92" y="90" width="36" height="24"/><text class="mono s" x="110" y="107" text-anchor="middle">A</text>
<rect class="bx" x="132" y="90" width="36" height="24"/><text class="mono s" x="150" y="107" text-anchor="middle">A</text>
<rect class="bx" x="172" y="90" width="36" height="24"/><text class="mono s" x="190" y="107" text-anchor="middle">B</text>
<text class="mono s wa" x="280" y="107" text-anchor="middle">0.333</text>
<text class="mono s" x="40" y="135" text-anchor="middle">3</text>
<rect class="bx" x="92" y="118" width="36" height="24"/><text class="mono s" x="110" y="135" text-anchor="middle">B</text>
<rect class="bx" x="132" y="118" width="36" height="24"/><text class="mono s" x="150" y="135" text-anchor="middle">B</text>
<rect class="bx" x="172" y="118" width="36" height="24"/><text class="mono s" x="190" y="135" text-anchor="middle">C</text>
<text class="mono s wa" x="280" y="135" text-anchor="middle">0.333</text>
<text class="mono s" x="40" y="163" text-anchor="middle">4</text>
<rect class="bx" x="92" y="146" width="36" height="24"/><text class="mono s" x="110" y="163" text-anchor="middle">C</text>
<rect class="bx" x="132" y="146" width="36" height="24"/><text class="mono s" x="150" y="163" text-anchor="middle">C</text>
<rect class="bx" x="172" y="146" width="36" height="24"/><text class="mono s" x="190" y="163" text-anchor="middle">C</text>
<text class="mono s" x="280" y="163" text-anchor="middle">1.000</text>
<text class="mono s" x="40" y="191" text-anchor="middle">5</text>
<rect class="bx" x="92" y="174" width="36" height="24"/><text class="mono s" x="110" y="191" text-anchor="middle">A</text>
<rect class="bx" x="132" y="174" width="36" height="24"/><text class="mono s" x="150" y="191" text-anchor="middle">B</text>
<rect class="bx" x="172" y="174" width="36" height="24"/><text class="mono s" x="190" y="191" text-anchor="middle">C</text>
<text class="mono s wa" x="280" y="191" text-anchor="middle">0.000</text>
<text class="mono s" x="40" y="219" text-anchor="middle">6</text>
<rect class="bx" x="92" y="202" width="36" height="24"/><text class="mono s" x="110" y="219" text-anchor="middle">B</text>
<rect class="bx" x="132" y="202" width="36" height="24"/><text class="mono s" x="150" y="219" text-anchor="middle">B</text>
<rect class="bx" x="172" y="202" width="36" height="24"/><text class="mono s" x="190" y="219" text-anchor="middle">B</text>
<text class="mono s" x="280" y="219" text-anchor="middle">1.000</text>
<text class="mono s" x="20" y="252">P̄ = 3.666/6 = 0.611</text>
<text class="mono s" x="20" y="272">p = (6,7,5)/18 → P̄e = 0.340</text>
<text class="mono s ac" x="20" y="292">κ = (0.611 − 0.340)/(1 − 0.340) = 0.411</text>
</svg>
<figcaption>The average pairwise agreement is 0.611, but the category shares already predict 0.340, so κ is 0.411.</figcaption>
</figure>

What Fleiss' κ fixes and what it inherits:

- **Fixes:** more than two raters, and raters need not be the same people for every item.
- **Inherits:** nominal categories (ordinal information is ignored), a chance model based on pooled marginals, and no tolerance for missing ratings. An item with 2 of 3 ratings breaks the `n` assumption; drop it or impute, and say which.
- It is a generalization of Scott's π, not of Cohen's κ, because it pools the marginals across raters instead of keeping each rater's own ([Krippendorff, 2013](https://en.wikipedia.org/wiki/Krippendorff%27s_alpha)). The `statsmodels` implementation also offers Randolph's free-marginal variant, which assumes a uniform category distribution instead of the observed one ([Randolph, 2005](https://eric.ed.gov/?id=ED490661)).

## Krippendorff's alpha

Krippendorff's α ([Krippendorff, 2004](https://doi.org/10.4135/9781412983150)) is the general agreement coefficient: any number of coders, any number of categories, missing values, and any level of measurement.

```
α = 1 − D_o / D_e
```

`D_o` is the observed disagreement and `D_e` the disagreement expected by chance. Both are averages over **pairable values** (values in a unit where at least two coders coded something), computed from a **coincidence matrix**. The coincidence matrix is like a confusion matrix without coders: each unit with `m` values contributes its `m(m−1)` ordered pairs, each weighted `1/(m−1)`, so every unit contributes exactly as much as it has pairable values.

The difference function `δ(v, v')` encodes the scale:

- nominal: `0` if equal, `1` otherwise
- ordinal: based on rank distances, weighted by category frequencies
- interval: `(v − v')²`
- ratio: `((v − v')/(v + v'))²`
- polar and circular variants for special scales

Worked example: 2 coders, 5 units, one missing value.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Coder A rates units one to five as 1, 2, 2, 3, missing. Coder B rates 1, 2, 3, 3, 2. The coincidence matrix is 2 0 0 over 0 2 1 over 0 1 2 with counts 2, 3, 3 and 8 pairable values. Observed disagreement is 0.25, expected is 0.75, and alpha is 0.667.">
<text class="h" x="20" y="22">Krippendorff's α with one missing value</text>
<text class="s m" x="120" y="50" text-anchor="middle">u1</text><text class="s m" x="156" y="50" text-anchor="middle">u2</text><text class="s m" x="192" y="50" text-anchor="middle">u3</text><text class="s m" x="228" y="50" text-anchor="middle">u4</text><text class="s m" x="264" y="50" text-anchor="middle">u5</text>
<text class="s m" x="100" y="78" text-anchor="end">A</text>
<rect class="bx" x="104" y="58" width="32" height="24"/><text class="mono s" x="120" y="75" text-anchor="middle">1</text>
<rect class="bx" x="140" y="58" width="32" height="24"/><text class="mono s" x="156" y="75" text-anchor="middle">2</text>
<rect class="bx" x="176" y="58" width="32" height="24"/><text class="mono s" x="192" y="75" text-anchor="middle">2</text>
<rect class="bx" x="212" y="58" width="32" height="24"/><text class="mono s" x="228" y="75" text-anchor="middle">3</text>
<rect class="bx dash" x="248" y="58" width="32" height="24"/><text class="mono s m" x="264" y="75" text-anchor="middle">–</text>
<text class="s m" x="100" y="106" text-anchor="end">B</text>
<rect class="bx" x="104" y="86" width="32" height="24"/><text class="mono s" x="120" y="103" text-anchor="middle">1</text>
<rect class="bx" x="140" y="86" width="32" height="24"/><text class="mono s" x="156" y="103" text-anchor="middle">2</text>
<rect class="bx" x="176" y="86" width="32" height="24"/><text class="mono s" x="192" y="103" text-anchor="middle">3</text>
<rect class="bx" x="212" y="86" width="32" height="24"/><text class="mono s" x="228" y="103" text-anchor="middle">3</text>
<rect class="bx" x="248" y="86" width="32" height="24"/><text class="mono s" x="264" y="103" text-anchor="middle">2</text>
<text class="s" x="20" y="140">coincidence matrix o (pairs, not items)</text>
<text class="s m" x="130" y="160" text-anchor="middle">1</text><text class="s m" x="162" y="160" text-anchor="middle">2</text><text class="s m" x="194" y="160" text-anchor="middle">3</text>
<text class="s m" x="120" y="184" text-anchor="end">1</text>
<rect class="bx" x="115" y="168" width="30" height="24"/><text class="mono s" x="130" y="185" text-anchor="middle">2</text>
<rect class="bx" x="147" y="168" width="30" height="24"/><text class="mono s" x="162" y="185" text-anchor="middle">0</text>
<rect class="bx" x="179" y="168" width="30" height="24"/><text class="mono s" x="194" y="185" text-anchor="middle">0</text>
<text class="s m" x="120" y="210" text-anchor="end">2</text>
<rect class="bx" x="115" y="194" width="30" height="24"/><text class="mono s" x="130" y="211" text-anchor="middle">0</text>
<rect class="bx" x="147" y="194" width="30" height="24"/><text class="mono s" x="162" y="211" text-anchor="middle">2</text>
<rect class="bx" x="179" y="194" width="30" height="24"/><text class="mono s" x="194" y="211" text-anchor="middle">1</text>
<text class="s m" x="120" y="236" text-anchor="end">3</text>
<rect class="bx" x="115" y="220" width="30" height="24"/><text class="mono s" x="130" y="237" text-anchor="middle">0</text>
<rect class="bx" x="147" y="220" width="30" height="24"/><text class="mono s" x="162" y="237" text-anchor="middle">1</text>
<rect class="bx" x="179" y="220" width="30" height="24"/><text class="mono s" x="194" y="237" text-anchor="middle">2</text>
<text class="s mono" x="240" y="184">n_v = (2, 3, 3)</text>
<text class="s mono" x="240" y="206">n = 8 pairable values</text>
<text class="s m" x="240" y="228">u5 has one value:</text>
<text class="s m" x="240" y="244">not pairable, dropped</text>
<text class="mono s" x="20" y="276">D_o = (1 + 1) / 8 = 0.25</text>
<text class="mono s" x="20" y="298">D_e = 42 / (8·7) = 0.75</text>
<text class="mono s ac" x="20" y="322">α = 1 − 0.25 / 0.75 = 0.667</text>
</svg>
<figcaption>Missing values are allowed: unit 5 contributes one value, so it is dropped rather than breaking the calculation.</figcaption>
</figure>

Reading the result: `0.667` lands exactly on Krippendorff's line between "tentative" and "discard". His guidance is `α ≥ 0.800` for reliable data, `0.667 ≤ α < 0.800` for tentative conclusions, and `α < 0.667` to discard ([Krippendorff, 2004](https://doi.org/10.4135/9781412983150), pp. 241–243). The threshold is not a law either; it should rise with the cost of a wrong conclusion.

Where α sits in the family:

- It reduces to Scott's π for two coders and nominal data, to Fleiss' κ asymptotically when every unit has the same `m` coders, to intraclass correlation for interval data with two coders, and to Spearman's ρ for ordinal ranks ([Krippendorff, 2013](https://en.wikipedia.org/wiki/Krippendorff%27s_alpha)).
- It treats coders as interchangeable, which is the right model for annotation: the data matter, not who typed which label.
- It handles missing data and any difference function, which is why it is the default in content analysis and a good default for NLP annotation.

The cost is complexity: the metric choice changes the answer (nominal α ≤ interval α when disagreements are between neighboring categories), the difference function must match the scale, and a single number still hides per-category problems. Report the matrix and the per-category counts when you can.

## Weak supervision

Manual labels are the bottleneck. Weak supervision replaces some of them with **programmatic labels**: functions that encode what a person knows, applied at scale.

**Data programming** ([Ratner et al., 2016](https://arxiv.org/abs/1605.07723)) is the formal version. You write **labeling functions** (LFs): small programs that each label a subset of the data, may be wrong, and may abstain. A spam LF might be "contains 'free money' → spam", "sender in contacts → ham", "short email → ham", "shortened URL → spam". Each is narrow and noisy; together they cover much more data than any one of them.

Then a **generative label model** treats the unknown true label as a latent variable and learns each LF's accuracy (and, in later versions, correlations between LFs) from how often they agree and disagree. It outputs **probabilistic labels** such as `P(spam | votes) = 0.82`, which can be used as soft targets or thresholded. The end model can also use a noise-aware loss, so the label uncertainty is carried into training instead of being thrown away.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Four labeling functions, keyword, knowledge base, small model and LLM, vote on five emails. Emails one and four get consistent spam votes, email two gets ham votes, email three gets conflicting votes, and email five gets no votes at all. The votes go to a label model, then soft labels, then an end model.">
<text class="h" x="20" y="22">Labeling functions vote; the model weighs</text>
<rect class="bx" x="180" y="36" width="190" height="30" rx="5"/><text class="s" x="275" y="55" text-anchor="middle">unlabeled emails</text>
<text class="s m" x="214" y="82" text-anchor="middle">e1</text><text class="s m" x="242" y="82" text-anchor="middle">e2</text><text class="s m" x="270" y="82" text-anchor="middle">e3</text><text class="s m" x="298" y="82" text-anchor="middle">e4</text><text class="s m" x="326" y="82" text-anchor="middle">e5</text>
<text class="s m" x="194" y="106" text-anchor="end">keyword</text>
<text class="s m" x="194" y="134" text-anchor="end">KB</text>
<text class="s m" x="194" y="162" text-anchor="end">model</text>
<text class="s m" x="194" y="190" text-anchor="end">LLM</text>
<rect class="bxa" x="200" y="88" width="26" height="24"/><text class="s mono" x="213" y="104" text-anchor="middle">S</text>
<rect class="bx dash" x="228" y="88" width="26" height="24"/><text class="s mono m" x="241" y="104" text-anchor="middle">–</text>
<rect class="bx dash" x="256" y="88" width="26" height="24"/><text class="s mono m" x="269" y="104" text-anchor="middle">–</text>
<rect class="bxa" x="284" y="88" width="26" height="24"/><text class="s mono" x="297" y="104" text-anchor="middle">S</text>
<rect class="bx dash" x="312" y="88" width="26" height="24"/><text class="s mono m" x="325" y="104" text-anchor="middle">–</text>
<rect class="bx dash" x="200" y="116" width="26" height="24"/><text class="s mono m" x="213" y="132" text-anchor="middle">–</text>
<rect class="bxo" x="228" y="116" width="26" height="24"/><text class="s mono" x="241" y="132" text-anchor="middle">H</text>
<rect class="bxo" x="256" y="116" width="26" height="24"/><text class="s mono" x="269" y="132" text-anchor="middle">H</text>
<rect class="bxa" x="284" y="116" width="26" height="24"/><text class="s mono" x="297" y="132" text-anchor="middle">S</text>
<rect class="bx dash" x="312" y="116" width="26" height="24"/><text class="s mono m" x="325" y="132" text-anchor="middle">–</text>
<rect class="bx dash" x="200" y="144" width="26" height="24"/><text class="s mono m" x="213" y="160" text-anchor="middle">–</text>
<rect class="bxo" x="228" y="144" width="26" height="24"/><text class="s mono" x="241" y="160" text-anchor="middle">H</text>
<rect class="bxo" x="256" y="144" width="26" height="24"/><text class="s mono" x="269" y="160" text-anchor="middle">H</text>
<rect class="bx dash" x="284" y="144" width="26" height="24"/><text class="s mono m" x="297" y="160" text-anchor="middle">–</text>
<rect class="bx dash" x="312" y="144" width="26" height="24"/><text class="s mono m" x="325" y="160" text-anchor="middle">–</text>
<rect class="bxa" x="200" y="172" width="26" height="24"/><text class="s mono" x="213" y="188" text-anchor="middle">S</text>
<rect class="bx dash" x="228" y="172" width="26" height="24"/><text class="s mono m" x="241" y="188" text-anchor="middle">–</text>
<rect class="bxa" x="256" y="172" width="26" height="24"/><text class="s mono" x="269" y="188" text-anchor="middle">S</text>
<rect class="bx dash" x="284" y="172" width="26" height="24"/><text class="s mono m" x="297" y="188" text-anchor="middle">–</text>
<rect class="bx dash" x="312" y="172" width="26" height="24"/><text class="s mono m" x="325" y="188" text-anchor="middle">–</text>
<path class="la" d="M346,140 H368" marker-end="url(#t141d5a)"/>
<defs><marker id="t141d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="370" y="100" width="100" height="40" rx="5"/><text class="s" x="420" y="118" text-anchor="middle">LabelModel</text><text class="s m" x="420" y="133" text-anchor="middle">learns trust</text>
<path class="la" d="M420,140 V158" marker-end="url(#t141d5a)"/>
<rect class="bxo" x="370" y="160" width="100" height="40" rx="5"/><text class="s" x="420" y="178" text-anchor="middle">soft labels</text><text class="s m" x="420" y="193" text-anchor="middle">0.82 spam</text>
<path class="la" d="M420,200 V218" marker-end="url(#t141d5a)"/>
<rect class="bx" x="370" y="220" width="100" height="40" rx="5"/><text class="s" x="420" y="238" text-anchor="middle">end model</text><text class="s m" x="420" y="253" text-anchor="middle">classifier</text>
<text class="s" x="20" y="230">S = spam · H = ham · – = abstain</text>
<text class="s m" x="20" y="258">Rows are functions, columns are emails.</text>
<text class="s m" x="20" y="278">e3: votes conflict, weights decide.</text>
<text class="s m" x="20" y="298">e5: no votes, no label.</text>
</svg>
<figcaption>Each function is narrow and may abstain; the label model turns agreement patterns into probabilistic labels.</figcaption>
</figure>

The evidence that this works at scale is strong:

- **Snorkel** ([Ratner et al., 2017](https://arxiv.org/abs/1711.10160)): in a user study, subject-matter experts built models **2.8× faster** and improved predictive performance by **45.5% on average** versus seven hours of hand labeling.
- **Snorkel DryBell** at Google ([Bach et al., 2019](https://arxiv.org/abs/1812.00417)): weak supervision from existing organizational knowledge resources produced classifiers **comparable to tens of thousands of hand-labeled examples**, gave a **52% average improvement** by turning non-servable resources into servable models, and executed over millions of data points in tens of minutes.
- **FlyingSquid** ([Fu et al., 2020](https://arxiv.org/abs/2002.11955)): a triplet-method formulation with a closed-form solution instead of SGD, **orders of magnitude faster** than earlier weak supervision while requiring fewer assumptions.
- **skweak** ([Lison et al., 2021](https://arxiv.org/abs/2104.09683)): the same idea for NLP, with labeling functions from heuristics, gazetteers, neural models and linguistic constraints, aggregated by a generative model.

The catch is that a label model is still a model, with assumptions:

- LFs should be **conditionally independent given the true label**. Two LFs that both fire on "has a link" are correlated, and the model may double-count that evidence unless the dependency is modeled.
- Each LF should be **better than random**. A systematically wrong LF can poison the estimate.
- **Class imbalance** makes accuracies hard to estimate from agreement alone.
- **No ground truth**: the label model can produce confident labels that are all wrong together. Keep a small hand-labeled gold set to check accuracy, not just agreement.

Treat the LF set as code: version it, unit-test each function on examples, measure its coverage and accuracy on the gold set, and prune functions that add correlation without adding information.

## Weak labeling sources and strategies

"Weak" covers many things. A useful map:

| Source | Example | Strength | Failure mode |
|---|---|---|---|
| Heuristic / rule | regex, keywords, length | cheap, transparent | brittle, low coverage |
| Knowledge base | gazetteer, Freebase, curated list | precise on covered items | misses new entities, KB bias |
| Distant supervision | align KB facts to text spans | free labels at scale | false positives from noisy alignment |
| Existing model | pre-trained classifier, embedding + head | broad coverage | inherits its bias and errors |
| LLM prompting | zero/few-shot annotation | flexible, handles nuance | cost, prompt sensitivity, hallucinated rationales |
| Crowd | MTurk, vendor | scale for simple tasks | quality varies, needs aggregation |
| Expert | radiologist, lawyer | highest quality on hard cases | scarce, expensive |
| Active learning | pick the most uncertain items | label budget goes where it matters | needs a loop and a model |
| Semi-supervised | self-training, co-training | uses unlabeled data | confirmation bias, drift |
| Data augmentation | flips, crops, paraphrase | free extra examples | must preserve the label |

A few of these deserve a note:

**Distant supervision** ([Mintz et al., 2009](https://aclanthology.org/P09-1113/)) labels text automatically by matching it against a knowledge base: if the KB says `(Obama, born_in, Hawaii)`, every sentence containing both gets a positive relation label. It is a weak labeling source by construction: the alignment is noisy and produces false positives. A survey of PGM-based variants is [here](https://arxiv.org/abs/1705.03751).

**LLM labeling** is the newest source and the fastest-moving. Gilardi, Alizadeh and Kubli ([2023](https://arxiv.org/abs/2303.15056)) annotated 2,382 tweets and found ChatGPT's zero-shot accuracy beat crowd workers on 4 of 5 tasks, its agreement was higher than both crowd workers and trained annotators, and the cost was **under $0.003 per annotation, about 20× cheaper than MTurk**. Törnberg ([2023](https://arxiv.org/abs/2304.06588)) found ChatGPT-4 outperformed both experts and crowd workers on a political-affiliation task. Earlier, Wang et al. ([2021](https://arxiv.org/abs/2108.13487)) showed GPT-3 labels could improve downstream models over weak baselines. Two cautions: LLM labels inherit the model's biases and are often overconfident, and the "agreement with humans" result depends on the task and the human baseline. Use them as one LF among several, validated on a gold set, not as ground truth.

**Active learning** ([Settles, 2009](https://burrsettles.com/pub/settles.activelearning.pdf)) flips the question from "how do I label everything" to "what should I label next". Uncertainty sampling picks the items where the model's top probability is lowest; query-by-committee picks items where several models disagree most. Both spend the annotation budget on the decision boundary instead of on easy examples.

**Self-training** ([Yarowsky, 1995](https://aclanthology.org/P95-1026/)) bootstraps: train on a seed set, predict the unlabeled pool, add the confident predictions, retrain. It can reach surprisingly high accuracy (over 96% on word sense disambiguation in the original paper) but it amplifies its own errors. **Co-training** ([Blum & Mitchell, 1998](https://doi.org/10.1145/279943.279962)) uses two independent views of the data, lets each model label data for the other, and relies on the views being conditionally independent.

**Data augmentation** is weak supervision with the label preserved: a transform is only valid if it cannot change the answer. A horizontal flip keeps "cat"; a 180° rotation turns a handwritten 6 into a 9. Never augment the validation or test set, because you would then be evaluating on synthetic inputs.

**Crowd aggregation** turns many noisy votes into one label. Majority vote is the baseline. Dawid–Skene ([1979](https://doi.org/10.2307/2346806)) models each annotator's confusion matrix with EM; MACE adds per-item difficulty; Fast Dawid–Skene ([2018](https://arxiv.org/abs/1803.02781)) speeds up the EM by up to about 8×.

**How to choose:** estimate coverage and accuracy per source on the gold set, prefer sources that are accurate where they cover, and check correlation between sources before trusting the combination. A source that is 95% accurate on 10% of the data is often worth more than one that is 70% accurate on everything, because the label model can learn when to trust it.

## Label validation after the fact

Sometimes the labels are already there and possibly wrong. The options, in increasing order of cost:

1. **Audit a random sample** of a few hundred labels, stratified by class and annotator. Measure how often the label is wrong and in which direction. This is the cheapest sanity check and it should happen before training, not after.
2. **Gold questions / honeypots**: items with known answers, mixed into the queue. A consistent miss rate is a signal about the annotator or the batch, not about one item.
3. **Consensus and adjudication**: for double-labeled items, accept agreement, send disagreements to a senior reviewer. This catches errors without reviewing everything.
4. **Model-based error finding**: [Cleanlab](https://docs.cleanlab.ai/) implements confident learning ([Northcutt et al., 2021](https://arxiv.org/abs/1911.00068)). Train a classifier with cross-validation so every example gets an out-of-sample predicted probability, estimate the joint distribution of given labels and true labels (the "confident joint"), and rank examples where a high predicted probability for another class conflicts with the given label. It found errors even in MNIST, and it is model-agnostic: any classifier with `predict_proba` works.
5. **Noise-robust training**: if you cannot relabel, train with sample selection or loss correction (e.g. co-teaching, which trains two networks and lets each select the other's small-loss examples). It helps, but it is a treatment, not a cure.

Whatever you find, **record the change**. A label fix is a data version: keep the old value, the new value, who changed it and why. Silent relabeling makes experiments irreproducible.

## Data validation

The same distrust applied to features, not just labels. A validation gate is a unit test for a DataFrame: schema, types, ranges, nullability, uniqueness, allowed sets, referential integrity, freshness, row counts.

- [Great Expectations](https://docs.greatexpectations.io/) expresses declarative expectations (`expect_column_values_to_be_between`, `expect_table_row_count_to_be_between`) and runs them as checkpoints in an orchestrator.
- [Pandera](https://pandera.readthedocs.io/) is the light version: a `DataFrameSchema` with typed columns and checks, raising on validation, easy to put inside a training script or a pytest.
- [TensorFlow Data Validation](https://www.tensorflow.org/tfx/data_validation/get_started) computes statistics, infers a schema, and flags anomalies and training/serving skew.
- [Deequ](https://github.com/awslabs/deequ) does constraint checks and anomaly detection on Spark data.
- A **data contract** turns these into an agreement between the producer and the consumer: columns, types, semantics, ranges, cadence. Then a change is negotiated, not discovered at 2 a.m.

The order matters: validate structural problems (schema, types, nulls) before statistical ones (drift), and both before training. A failure should be loud and should stop the pipeline, not emit a warning into a log nobody reads.

## Drift

**Drift** is any change between the distribution you trained on and the distribution you serve. Three kinds, distinguished by which term changes ([Moreno-Torres et al., 2012](https://doi.org/10.1016/j.patcog.2011.07.005); [Gama et al., 2014](https://doi.org/10.1145/2523813)):

- **Covariate shift:** `p(x)` changes, `p(y|x)` stays. Example: seasonal traffic changes the age mix of applicants; the decision rule still applies.
- **Label shift (prior shift):** `p(y)` changes, `p(x|y)` stays. Example: fraud rate doubles during a campaign; each class still looks the same.
- **Concept drift:** `p(y|x)` itself changes. Example: fraudsters adapt to the features your model relies on.
- **Data quality drift** is the fourth, unglamorous one: a column changes units, encoding, or null rate. It is not statistical drift, it is a bug, and schema validation catches it first.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Three small panels. Covariate shift: two curves for train and production, one shifted right, with p(y|x) fixed. Label shift: two bar pairs where the class proportions change but the shapes per class do not. Concept drift: two decision boundaries, before and after, over the same points. Below, a PSI band bar: under 0.1 no drift, 0.1 to 0.2 watch, over 0.2 act. Binned shares 50/30/20 to 40/35/25 give PSI 0.041; to 30/30/40 give 0.241.">
<text class="h" x="20" y="22">Three kinds of drift</text>
<rect class="bx" x="10" y="32" width="146" height="170" rx="6"/>
<text class="s" x="83" y="52" text-anchor="middle">covariate shift</text>
<path class="ln" d="M26,140 H142"/>
<path class="ln" d="M26,140 V62"/>
<path class="la" d="M27.0,134.3 L31.0,129.4 L35.1,122.1 L39.1,112.5 L43.1,101.7 L47.2,91.6 L51.2,84.4 L55.2,82.0 L59.3,85.1 L63.3,92.7 L67.4,103.1 L71.4,113.8 L75.4,123.1 L79.5,130.1 L83.5,134.8 L87.5,137.5 L91.6,138.9 L95.6,139.6 L99.6,139.8 L103.7,139.9 L107.7,140.0 L111.8,140.0 L115.8,140.0 L119.8,140.0 L123.9,140.0 L127.9,140.0 L131.9,140.0 L136.0,140.0 L140.0,140.0"/>
<path class="lw dash" d="M27.0,140.0 L31.0,140.0 L35.1,140.0 L39.1,140.0 L43.1,139.9 L47.2,139.7 L51.2,139.3 L55.2,138.4 L59.3,136.4 L63.3,132.9 L67.4,127.3 L71.4,119.2 L75.4,109.1 L79.5,98.2 L83.5,88.8 L87.5,83.0 L91.6,82.4 L95.6,87.2 L99.6,95.9 L103.7,106.7 L107.7,117.1 L111.8,125.7 L115.8,131.9 L119.8,135.8 L123.9,138.0 L127.9,139.2 L131.9,139.7 L136.0,139.9 L140.0,140.0"/>
<text class="s m" x="30" y="158">train</text><text class="s m" x="80" y="158">prod</text>
<text class="s" x="83" y="182" text-anchor="middle">p(x) moves</text>
<text class="s ok" x="83" y="198" text-anchor="middle">p(y|x) fixed</text>
<rect class="bx" x="167" y="32" width="146" height="170" rx="6"/>
<text class="s" x="240" y="52" text-anchor="middle">label shift</text>
<path class="ln" d="M183,140 H299"/>
<path class="ln" d="M183,140 V62"/>
<rect class="bxa" x="188" y="70" width="20" height="70"/>
<rect class="bxo" x="212" y="120" width="20" height="20"/>
<rect class="bxa" x="238" y="95" width="20" height="45"/>
<rect class="bxo" x="262" y="95" width="20" height="45"/>
<text class="s m" x="210" y="156" text-anchor="middle">A</text><text class="s m" x="260" y="156" text-anchor="middle">B</text>
<text class="s m" x="190" y="176">train 80/20</text><text class="s m" x="190" y="192">prod 50/50</text>
<rect class="bx" x="324" y="32" width="146" height="170" rx="6"/>
<text class="s" x="397" y="45" text-anchor="middle">concept drift</text>
<path class="ln" d="M340,140 H456"/>
<path class="ln" d="M340,140 V62"/>
<circle class="fm" cx="362" cy="104" r="3"/><circle class="fm" cx="372" cy="112" r="3"/><circle class="fm" cx="380" cy="100" r="3"/><circle class="fm" cx="368" cy="120" r="3"/>
<circle class="fb" cx="415" cy="96" r="3"/><circle class="fb" cx="427" cy="104" r="3"/><circle class="fb" cx="438" cy="92" r="3"/><circle class="fb" cx="432" cy="116" r="3"/>
<path class="lw dash" d="M370,62 L400,140"/>
<path class="lo" d="M390,62 L425,140"/>
<text class="s wa" x="366" y="58" text-anchor="middle">before</text><text class="s ok" x="432" y="58" text-anchor="middle">after</text>
<text class="s" x="397" y="182" text-anchor="middle">p(y|x) moves</text>
<text class="s wa" x="397" y="198" text-anchor="middle">the rule changes</text>
<text class="s m" x="20" y="226">covariate shift keeps p(y|x) · label shift keeps p(x|y)</text>
<text class="s m" x="20" y="244">concept drift keeps neither</text>
<text class="s m" x="20" y="266">PSI: 50/30/20 → 40/35/25 = 0.041 · → 30/30/40 = 0.241</text>
<rect class="bxo" x="20" y="280" width="140" height="20"/><rect class="bx" x="160" y="280" width="140" height="20"/><rect class="bxw" x="300" y="280" width="160" height="20"/>
<text class="s ok" x="90" y="295" text-anchor="middle">&lt; 0.1: no drift</text>
<text class="s" x="230" y="295" text-anchor="middle">0.1–0.2: watch</text>
<text class="s wa" x="380" y="295" text-anchor="middle">&gt; 0.2: act</text>
<text class="s m" x="20" y="322">Bands are conventions: alert on sustained drift, not a spike.</text>
</svg>
<figcaption>Which distribution moved decides both the diagnosis and the fix: reweight, recalibrate, or retrain.</figcaption>
</figure>

### Detection methods

For a numeric feature, compare the reference (training) sample with the current sample:

- **Kolmogorov–Smirnov (KS)**: the maximum gap between the two empirical CDFs, `D = sup_x |F_ref(x) − F_cur(x)|`. It detects any difference in distribution, not just a mean shift. The p-value is a test of "same distribution", but with large samples it becomes tiny for practically irrelevant differences, so report `D` and look at the curves, not only `p < 0.05` ([Massey, 1951](https://doi.org/10.1080/01621459.1951.10500769)).
- **Population Stability Index (PSI)**: bin the feature (same bins for both samples, often quantiles of the reference), then

  ```
  PSI = Σ_bins (share_current − share_reference) · ln(share_current / share_reference)
  ```

  It is a symmetric divergence, easy to explain and easy to alert on. Common bands: `< 0.1` no meaningful change, `0.1–0.2` moderate, `> 0.2` significant ([Siddiqi, 2006](https://www.wiley.com/en-us/Credit+Risk+Scorecards%3A+Developing+and+Implementing+Intelligent+Credit+Scoring-p-9780471754510)); credit-risk teams often use 0.25 as the upper threshold. Its weakness: the result depends on the binning, and it is undefined for empty bins (add a small epsilon or merge bins).
- **Chi-square**: for categorical features, compare observed counts per category against the reference proportions.
- **Maximum mean discrepancy (MMD)**: a kernel two-sample test ([Gretton et al., 2012](https://www.jmlr.org/papers/v13/gretton12a.html)). It works on multivariate data and detects differences beyond means and variances; it needs a kernel bandwidth choice and a permutation test for the p-value.
- **Wasserstein distance / Jensen–Shannon divergence**: also distribution-level, with an interpretable units-based reading for Wasserstein.

For model outputs, monitor the prediction distribution as well: a shift in `p(y_hat)` often shows up before the labels arrive. For the target itself, you need labels, which are delayed or missing in production; that is the subject of the next paragraph.

### Concept-drift detectors and monitoring without labels

Streaming-learning detectors watch the model's error rate instead of the features:

- **DDM** (Drift Detection Method) tracks the error rate and its standard deviation; a warning zone at `p + 2σ` and a drift decision at `p + 3σ` against the best minimum so far ([Gama et al., 2004](https://doi.org/10.1007/978-3-540-28645-5_29)).
- **ADWIN** (Adaptive Windowing) keeps a variable-length window and splits it when two subwindows differ by more than a Hoeffding bound, dropping old data when a change is detected ([Bifet & Gavaldà, 2007](https://doi.org/10.1137/1.9781611972771.42)).

The hard operational problem is that labels arrive late or never. Three practical answers: (1) monitor proxies that correlate with quality (input drift, prediction distribution, confidence, business metrics); (2) estimate performance from unlabeled data, e.g. NannyML's confidence-based performance estimation (CBPE) and direct loss estimation (DLE), or BBSE for label shift ([Lipton et al., 2018](https://arxiv.org/abs/1802.03916)); (3) join the delayed labels when they land and backtest the alarm. Tools that implement much of this: [Evidently](https://docs.evidentlyai.com/), [NannyML](https://nannyml.readthedocs.io/), [Alibi Detect](https://github.com/SeldonIO/alibi-detect), and the classic production-debt warning in [Sculley et al., 2015](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf).

### What to do when drift fires

Drift is a signal, not a verdict. A shift in `p(x)` with an unchanged `p(y|x)` does not require retraining; it may require reweighting or just a new calibration. A change in `p(y|x)` does. A reasonable playbook:

1. Check schema and data-quality metrics first. Most "drift" is a broken column.
2. Localize: which features, which segment, since when, by how much.
3. Decide the kind: covariate, label, or concept. Compare the label distribution when labels arrive.
4. Choose the response: reweight/calibrate, retrain on recent data, or roll back the model.
5. Close the loop: add a validation check or an alert so the same failure is caught automatically next time.

Alert fatigue is the failure mode of drift monitoring. Alert on sustained drift (several days, not one spike), on drift in features the model actually relies on, and on business metrics moving with it.

## The whole loop

The pieces fit together as one pipeline:

- **Before labels:** define the task, write the guideline, pilot, measure agreement.
- **While labeling:** double-label a sample, run honeypots, adjudicate disagreements, keep guideline and label versions.
- **Before training:** validate schema and distributions; audit labels; find likely errors with confident learning.
- **While training:** use weak labels and soft labels where they help; keep a gold set; never augment the test set.
- **After deployment:** monitor input drift, prediction drift and (when they arrive) labels; distinguish covariate shift from concept drift before acting.

The one-line version: trust the labels only as much as you can measure them, and measure them again after deployment.

## Primary sources

1. Cohen, J. (1960). [A coefficient of agreement for nominal scales](https://doi.org/10.1177/001316446002000104). *Educational and Psychological Measurement* 20(1), 37–46.
2. Fleiss, J. L. (1971). [Measuring nominal scale agreement among many raters](https://doi.org/10.1037/h0031619). *Psychological Bulletin* 76(5), 378–382.
3. Krippendorff, K. (2004). *Content Analysis: An Introduction to Its Methodology* (2nd ed.). Sage. 3rd ed. 2013.
4. Krippendorff, K. (2011). [Computing Krippendorff's alpha-reliability](https://repository.upenn.edu/asc_papers/43). University of Pennsylvania.
5. Hayes, A. F., & Krippendorff, K. (2007). [Answering the call for a standard reliability measure for coding data](https://doi.org/10.1080/19312450709336664). *Communication Methods and Measures* 1(1), 77–89.
6. Artstein, R., & Poesio, M. (2008). [Inter-coder agreement for computational linguistics](https://aclanthology.org/J08-4004/). *Computational Linguistics* 34(4), 555–596.
7. Carletta, J. (1996). [Assessing agreement on classification tasks: the kappa statistic](https://aclanthology.org/J96-2004/). *Computational Linguistics* 22(2), 249–254.
8. Landis, J. R., & Koch, G. G. (1977). [The measurement of observer agreement for categorical data](https://doi.org/10.2307/2529310). *Biometrics* 33(1), 159–174.
9. Byrt, T., Bishop, J., & Carlin, J. B. (1993). [Bias, prevalence and kappa](https://doi.org/10.1016/0895-4356(93)90018-V). *Journal of Clinical Epidemiology* 46(5), 423–429.
10. Feinstein, A. R., & Cicchetti, D. V. (1990). [High agreement but low kappa](https://doi.org/10.1016/0895-4356(90)90158-L). *Journal of Clinical Epidemiology* 43(6), 543–549.
11. Gwet, K. L. (2014). *Handbook of Inter-Rater Reliability* (4th ed.). Advanced Analytics.
12. McHugh, M. L. (2012). [Interrater reliability: the kappa statistic](https://pmc.ncbi.nlm.nih.gov/articles/PMC3900052/). *Biochemia Medica* 22(3), 276–282.
13. Dawid, A. P., & Skene, A. M. (1979). [Maximum likelihood estimation of observer error-rates using the EM algorithm](https://doi.org/10.2307/2346806). *Applied Statistics* 28(1), 20–28.
14. Ratner, A., De Sa, C., Wu, S., Selsam, D., & Ré, C. (2016). [Data programming: creating large training sets, quickly](https://arxiv.org/abs/1605.07723). *NeurIPS* 29.
15. Ratner, A., Bach, S., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017). [Snorkel: rapid training data creation with weak supervision](https://arxiv.org/abs/1711.10160). *VLDB* 11(3).
16. Bach, S. H., et al. (2019). [Snorkel DryBell: a case study in deploying weak supervision at industrial scale](https://arxiv.org/abs/1812.00417). *SIGMOD*.
17. Fu, D., Chen, M., Sala, F., Hooper, S., Fatahalian, K., & Ré, C. (2020). [Fast and three-rious: speeding up weak supervision with triplet methods](https://arxiv.org/abs/2002.11955). *ICML*.
18. Lison, P., Barnes, J., & Hubin, A. (2021). [skweak: weak supervision made easy for NLP](https://arxiv.org/abs/2104.09683). *ACL demo*.
19. Mintz, M., Bills, S., Snow, R., & Jurafsky, D. (2009). [Distant supervision for relation extraction without labeled data](https://aclanthology.org/P09-1113/). *ACL-IJCNLP*.
20. Blum, A., & Mitchell, T. (1998). [Combining labeled and unlabeled data with co-training](https://doi.org/10.1145/279943.279962). *COLT*.
21. Yarowsky, D. (1995). [Unsupervised word sense disambiguation rivaling supervised methods](https://aclanthology.org/P95-1026/). *ACL*.
22. Settles, B. (2009). [Active learning literature survey](https://burrsettles.com/pub/settles.activelearning.pdf). University of Wisconsin–Madison.
23. Hovy, D., Berg-Kirkpatrick, T., Vaswani, A., & Hovy, E. (2013). [Learning whom to trust with MACE](https://aclanthology.org/N13-1020/). *NAACL*.
24. Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021). [Confident learning: estimating uncertainty in dataset labels](https://arxiv.org/abs/1911.00068). *JAIR* 70.
25. Northcutt, C. G., Athalye, A., & Mueller, J. (2021). [Pervasive label errors in test sets destabilize machine learning benchmarks](https://arxiv.org/abs/2103.14749). *NeurIPS Datasets & Benchmarks*.
26. Gilardi, F., Alizadeh, M., & Kubli, M. (2023). [ChatGPT outperforms crowd-workers for text-annotation tasks](https://arxiv.org/abs/2303.15056). *PNAS*.
27. Törnberg, P. (2023). [ChatGPT-4 outperforms experts and crowd workers in annotating political Twitter messages](https://arxiv.org/abs/2304.06588).
28. Wang, S., Liu, Y., Xu, Y., Zhu, C., & Zeng, M. (2021). [Want to reduce labeling cost? GPT-3 can help](https://arxiv.org/abs/2108.13487).
29. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). [A survey on concept drift adaptation](https://doi.org/10.1145/2523813). *ACM Computing Surveys* 46(4).
30. Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., & Herrera, F. (2012). [A unifying view on dataset shift](https://doi.org/10.1016/j.patcog.2011.07.005). *Pattern Recognition* 45(1), 521–530.
31. Lipton, Z. C., Wang, Y.-X., & Smola, A. J. (2018). [Detecting and correcting for label shift with black box predictors](https://arxiv.org/abs/1802.03916). *ICML*.
32. Bifet, A., & Gavaldà, R. (2007). [Learning from time-changing data with adaptive windowing](https://doi.org/10.1137/1.9781611972771.42). *SDM*.
33. Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004). [Learning with drift detection](https://doi.org/10.1007/978-3-540-28645-5_29). *SBIA*.
34. Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A. (2012). [A kernel two-sample test](https://www.jmlr.org/papers/v13/gretton12a.html). *JMLR* 13, 723–773.
35. Massey, F. J. (1951). [The Kolmogorov–Smirnov test for goodness of fit](https://doi.org/10.1080/01621459.1951.10500769). *JASA* 46(253), 68–78.
36. Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.
37. Gebru, T., et al. (2021). [Datasheets for datasets](https://arxiv.org/abs/1803.09010). *Communications of the ACM* 64(12).
38. Sculley, D., et al. (2015). [Hidden technical debt in machine learning systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf). *NeurIPS*.
39. Boor, P., et al. (2025). [Quality assured: rethinking annotation strategies in imaging AI](https://arxiv.org/abs/2407.17596).
40. Paullada, A., Raji, I. D., Bender, E. M., Denton, E., & Hanna, A. (2021). [Data and its (dis)contents](https://doi.org/10.1016/j.patter.2021.100346). *Patterns* 2(11).
41. Tooling: [scikit-learn `cohen_kappa_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html), [statsmodels `fleiss_kappa`](https://www.statsmodels.org/stable/generated/statsmodels.stats.inter_rater.fleiss_kappa.html), [Cleanlab](https://docs.cleanlab.ai/), [Great Expectations](https://docs.greatexpectations.io/), [Pandera](https://pandera.readthedocs.io/), [TensorFlow Data Validation](https://www.tensorflow.org/tfx/data_validation/get_started), [Deequ](https://github.com/awslabs/deequ), [Evidently](https://docs.evidentlyai.com/), [NannyML](https://nannyml.readthedocs.io/), [Label Studio](https://labelstud.io/guide/), [Prodigy](https://prodi.gy/docs/), [CVAT](https://docs.cvat.ai/).
