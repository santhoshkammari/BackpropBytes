# 085 — Events, Axioms & Conditioning

**Part:** 03 Mathematical Foundations
**Section:** Probability: Axioms → Random Variables → Expectation → Limit Theorems
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Probability is not a property of the world. It is a number we attach to *sets of outcomes*, chosen so the numbers behave like area. This note builds that machine in three layers and then does the one thing that makes it useful: conditioning, which is nothing more than re-measuring when we know something happened.

1. **Events** — the sample space Ω and the collection of sets we are allowed to ask about.
2. **Axioms** — Kolmogorov's three rules that turn those sets into numbers.
3. **Conditioning** — the definition `P(A|B) = P(A∩B)/P(B)`, what follows from it (multiplication rule, chain rule, Bayes), and where people get it wrong (inversion, base rates, conditioning on zero).

Everything later in the chapter (random variables, expectation, limit theorems) is built on this layer, and most of the classic probability mistakes happen inside it.

## The language of uncertainty

The modern object is the **probability triple** `(Ω, F, P)`:

- `Ω` is the **sample space**: one outcome per element, e.g. `{H, T}` for a coin, `{0,1}²` for two coins, or the set of all token sequences for a language model.
- `F` is the **event space**: a collection of subsets of Ω we are willing to assign probabilities to. It must be a **σ-algebra**: it contains Ω, is closed under complement, and is closed under countable unions (so also under countable intersections).
- `P` is a function from `F` to `[0, 1]` obeying the axioms below.

Why not "all subsets"? Because not every subset of an uncountable Ω can be measured consistently. Under the axiom of choice there are **non-measurable sets** (Vitali's set on the circle): if every set had a length, you could split the unit interval into countably many sets equal by translation, and length would have to be both 0 and infinite. Restricting to a σ-algebra is not pedantry; it is what makes the theory consistent. In practice F is always the Borel sets or something bigger, and nobody writes it down.

Interpretation is a separate question from the axioms: **frequentist** (probability = long-run frequency), **Bayesian** (probability = degree of belief updated by Bayes), **subjective** (de Finetti: betting odds that avoid a sure loss). All three use the same Kolmogorov machinery; they disagree about where the numbers come from, not about how they combine.

## Sample space & events

An **event** is just a subset of Ω. Set operations are logic:

| sets | logic | probability |
|---|---|---|
| `A ∪ B` | A or B | `P(A) + P(B) − P(A∩B)` |
| `A ∩ B` | A and B | `P(A|B)·P(B)` |
| `Aᶜ` | not A | `1 − P(A)` |
| `A ∩ B = ∅` | A and B cannot both happen | `P(A) + P(B)` |
| `A ⊆ B` | A implies B | `P(A) ≤ P(B)` |

De Morgan: `(A ∪ B)ᶜ = Aᶜ ∩ Bᶜ`, so "neither A nor B" is "not A and not B". **Disjoint** (no overlap) is not **independent** (no influence): two disjoint events with positive probability are as dependent as possible, since one rules out the other.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The probability triple. Omega is the box of all outcomes. Events A and B are regions inside it, and their overlap is A intersect B. F is the collection of measurable regions and P gives each region a number, with P of Omega equal to 1.">
<text class="h" x="20" y="24">The triple (Ω, F, P)</text>
<rect class="bx dash" x="20" y="56" width="260" height="190" rx="8"/>
<text class="s m" x="30" y="48">Ω = every outcome</text>
<circle class="bxa" cx="120" cy="150" r="58"/>
<circle class="bx" cx="180" cy="150" r="58"/>
<text class="s" x="96" y="146" text-anchor="middle">A</text>
<text class="s" x="206" y="146" text-anchor="middle">B</text>
<text class="s m" x="150" y="182" text-anchor="middle">A ∩ B</text>
<text class="s" x="300" y="80">Ω</text>
<text class="s m" x="322" y="80">all outcomes</text>
<text class="s" x="300" y="112">F</text>
<text class="s m" x="322" y="112">events we can measure</text>
<text class="s" x="300" y="144">P</text>
<text class="s m" x="322" y="144">a number per event</text>
<text class="s mono" x="300" y="176">P(Ω) = 1</text>
<text class="s mono" x="300" y="204">P(A) = 0.3</text>
<text class="s m" x="20" y="270">Aᶜ = Ω \ A: the complement is "not A"</text>
</svg>
<figcaption>An event is a region of Ω; F says which regions count; P gives each region a number between 0 and 1 with P(Ω) = 1.</figcaption>
</figure>

The subtlety that bites: the sample space must describe **how the information arrived**, not just the final fact. The two-child problem is the classic. A family has two children.

- If you ask every family with at least one boy, then among `{BB, BG, GB}` only `BB` has two boys: `1/3`.
- If you meet a random child of the family and see it is a boy, then the other child is independently boy or girl: `1/2`.

Same sentence ("at least one is a boy"), different selection procedure, different answer. Writing down Ω and the conditioning event honestly resolves it.

## Kolmogorov's axioms

For events `A, B, A₁, A₂, … ∈ F`:

1. **Non-negativity:** `P(A) ≥ 0`.
2. **Normalization:** `P(Ω) = 1`.
3. **Countable additivity:** if `A₁, A₂, …` are pairwise disjoint, then `P(⋃ᵢ Aᵢ) = Σᵢ P(Aᵢ)`.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="The sample space drawn as a unit square cut into non-overlapping pieces: A 0.3, B 0.2, C 0.2 and the rest 0.3. The areas add to 1. Because the pieces do not overlap, the probability of A union B union C is 0.3 plus 0.2 plus 0.2 equals 0.7.">
<text class="h" x="20" y="24">Axioms = area</text>
<rect class="bx" x="40" y="44" width="200" height="200"/>
<rect class="fa" x="40" y="44" width="120" height="100"/>
<text class="s" x="100" y="100" text-anchor="middle">A 0.3</text>
<rect class="fb" x="160" y="44" width="80" height="100"/>
<text class="s" x="200" y="100" text-anchor="middle">B 0.2</text>
<rect class="fw" x="40" y="144" width="80" height="100"/>
<text class="s" x="80" y="200" text-anchor="middle">C 0.2</text>
<rect class="fm" x="120" y="144" width="120" height="100"/>
<text class="s" x="180" y="200" text-anchor="middle">rest 0.3</text>
<text class="s mono" x="262" y="70">P(A) ≥ 0</text>
<text class="s mono" x="262" y="100">P(Ω) = 1</text>
<text class="s mono" x="262" y="130">disjoint → add</text>
<text class="s mono" x="262" y="160">P(A∪B) = 0.5</text>
<text class="s mono" x="262" y="190">P(A∪B∪C) = 0.7</text>
<text class="s mono" x="262" y="220">P(rest) = 0.3</text>
<text class="s m" x="40" y="264">non-overlapping pieces: areas add</text>
</svg>
<figcaption>P is a measure: the whole square has area 1 and disjoint pieces add. Everything else (complement, monotonicity, inclusion–exclusion) is a theorem, not an axiom.</figcaption>
</figure>

Consequences (each proved from the three axioms):

- `P(∅) = 0` (from additivity: `P(Ω) = P(Ω ∪ ∅) = P(Ω) + P(∅)`).
- `P(Aᶜ) = 1 − P(A)`.
- **Monotonicity:** `A ⊆ B ⇒ P(A) ≤ P(B)`.
- **Inclusion–exclusion** for any two events, disjoint or not (next section).

Two warnings.

**Zero probability is not impossibility.** A continuous distribution gives every single point probability 0, yet one point always happens. The honest statement is "almost surely": an event can have probability 0 and still be possible, and probability 1 does not mean certain. This is exactly why conditioning on a zero-probability event is dangerous (see below).

**The axioms do not tell you the probabilities.** They constrain the numbers; choosing them (a model, a prior, a frequency estimate) is the modelling step.

## The addition rule

For any two events,

`P(A ∪ B) = P(A) + P(B) − P(A ∩ B)`.

Adding `P(A)` and `P(B)` counts the overlap twice, so subtract it once. For three events:

`P(A∪B∪C) = P(A)+P(B)+P(C) − P(A∩B) − P(A∩C) − P(B∩C) + P(A∩B∩C)`.

The **union bound** drops the subtraction and keeps `P(A∪B) ≤ P(A) + P(B)`. It is loose but never wrong, which is why it is everywhere in error analysis and generalization proofs.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="52 cards. A is the 4 queens, B is the 13 hearts, and their overlap is the queen of hearts, 1 card. A union B has 3 plus 1 plus 12 equals 16 cards, so the probability is 16 over 52.">
<text class="h" x="20" y="24">P(A ∪ B) = P(A) + P(B) − P(A ∩ B)</text>
<rect class="bx dash" x="30" y="44" width="420" height="160" rx="8"/>
<circle class="bxa" cx="190" cy="124" r="70"/>
<circle class="bx" cx="290" cy="124" r="70"/>
<text class="s" x="170" y="82" text-anchor="middle">queens</text>
<text class="s" x="310" y="82" text-anchor="middle">hearts</text>
<text class="s mono" x="160" y="132" text-anchor="middle">3</text>
<text class="s mono" x="240" y="132" text-anchor="middle">1</text>
<text class="s mono" x="320" y="132" text-anchor="middle">12</text>
<text class="s mono m" x="410" y="132" text-anchor="middle">36</text>
<text class="s" x="20" y="238">A = queen (4/52), B = heart (13/52), A∩B = 1/52</text>
<text class="s ok" x="20" y="262">P(A∪B) = 4/52 + 13/52 − 1/52 = 16/52</text>
</svg>
<figcaption>The queen of hearts sits in both circles. Adding 4 + 13 counts it twice; subtracting 1 gives 16 distinct cards.</figcaption>
</figure>

## Conditional probability ⭐

**Definition.** For events A and B with `P(B) > 0`,

`P(A|B) = P(A ∩ B) / P(B)`.

Read it as: shrink the universe to B, then measure A inside it. The numerator is the part of A that survives the shrink; the denominator renormalizes so the new universe has total 1.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: a bar of the whole population split into spam only 0.05, both 0.40, free only 0.10 and neither 0.45. Free is 0.50 and spam is 0.45. Bottom: after conditioning on free, the universe is only the free slice, where spam is 0.40 over 0.50 equals 0.80.">
<text class="h" x="20" y="24">Conditioning = shrink the universe</text>
<text class="s m" x="20" y="50">before: the whole population</text>
<rect class="fw" x="20" y="64" width="22" height="40"/>
<rect class="fa" x="42" y="64" width="176" height="40"/>
<rect class="fb" x="218" y="64" width="44" height="40"/>
<rect class="fm" x="262" y="64" width="198" height="40"/>
<text class="s mono" x="130" y="89" text-anchor="middle">0.40</text>
<text class="s mono" x="361" y="89" text-anchor="middle">0.45</text>
<path class="ln" d="M42,120 V112 H262 V120"/>
<text class="s" x="152" y="136" text-anchor="middle">free = 0.50</text>
<path class="ln" d="M20,156 V148 H218 V156"/>
<text class="s" x="119" y="172" text-anchor="middle">spam = 0.45</text>
<text class="s m" x="20" y="200">spam only 0.05 · both 0.40 · free only 0.10 · neither 0.45</text>
<text class="s m" x="20" y="238">after: only free emails</text>
<rect class="fa" x="42" y="252" width="176" height="40"/>
<rect class="fb" x="218" y="252" width="44" height="40"/>
<text class="s mono" x="130" y="277" text-anchor="middle">0.80</text>
<text class="s mono" x="240" y="277" text-anchor="middle">0.20</text>
<text class="s ok" x="20" y="320">P(spam | free) = 0.40 / 0.50 = 0.80</text>
</svg>
<figcaption>Inside "free", the spam mass 0.40 is renormalized by 0.50: 80% of free emails are spam, even though only 45% of all emails are.</figcaption>
</figure>

**It is a probability measure.** Fix B with `P(B) > 0` and define `Q(A) = P(A|B)`. Then `Q` satisfies all three axioms on the new universe: `Q(A) ≥ 0`, `Q(B) = 1`, and `Q` is countably additive on disjoint events. So every theorem about P applies to `P(·|B)`: complement rule `P(Aᶜ|B) = 1 − P(A|B)`, monotonicity, inclusion–exclusion, everything.

**Multiplication rule.** Rearranging the definition:

`P(A ∩ B) = P(A|B) · P(B) = P(B|A) · P(A)`.

**Chain rule.** Apply it repeatedly:

`P(A₁ ∩ ⋯ ∩ Aₙ) = P(A₁) · P(A₂|A₁) · P(A₃|A₁∩A₂) ⋯ P(Aₙ|A₁∩⋯∩Aₙ₋₁)`.

For tokens this is exactly the language-model factorization: `P(x₁…x_T) = ∏ₜ P(xₜ | x₁…xₜ₋₁)`. An autoregressive LLM is a chain rule with a neural network for each factor.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three steps in a chain: x1 with probability 0.5, x2 given x1 with 0.4, x3 given x1 and x2 with 0.25. The joint probability is 0.5 times 0.4 times 0.25 equals 0.05. A sentence factors the same way: the probability of the cat sat is the product of each next-token probability given the words before it.">
<text class="h" x="20" y="24">The multiplication rule, chained</text>
<defs><marker id="r85m6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="30" y="50" width="100" height="40" rx="6"/>
<text class="s mono" x="80" y="75" text-anchor="middle">x1</text>
<rect class="bxa" x="190" y="50" width="100" height="40" rx="6"/>
<text class="s mono" x="240" y="75" text-anchor="middle">x2</text>
<rect class="bxa" x="350" y="50" width="100" height="40" rx="6"/>
<text class="s mono" x="400" y="75" text-anchor="middle">x3</text>
<path class="ln" d="M130,70 H180" marker-end="url(#r85m6)"/>
<path class="ln" d="M290,70 H340" marker-end="url(#r85m6)"/>
<text class="s mono" x="80" y="116" text-anchor="middle">P(x1) = 0.5</text>
<text class="s mono" x="240" y="116" text-anchor="middle">P(x2|x1) = 0.4</text>
<text class="s mono" x="400" y="116" text-anchor="middle">P(x3|x1,x2) = 0.25</text>
<text class="s mono ok" x="20" y="164">P(x1, x2, x3) = 0.5 × 0.4 × 0.25 = 0.05</text>
<text class="s mono" x="20" y="204">P(the cat sat) = P(the) · P(cat|the) · P(sat|the cat)</text>
<text class="s m" x="20" y="236">each factor: the next token given everything before it</text>
</svg>
<figcaption>Every joint probability factors into a first guess times revisions given the past; that product is the training objective of an autoregressive model.</figcaption>
</figure>

**Independence.** A and B are independent when `P(A ∩ B) = P(A)P(B)`, equivalently `P(A|B) = P(A)` when `P(B) > 0`: knowing B does not change A.

**Conditional independence.** A and B are independent *given C* when `P(A ∩ B | C) = P(A|C) · P(B|C)`. Conditional independence does not imply independence and vice versa (Berkson's paradox: two independent causes become dependent once you condition on their common effect). Naive Bayes assumes features are conditionally independent given the class: `P(c | f₁…fₙ) ∝ P(c) ∏ᵢ P(fᵢ | c)`. The assumption is usually false but the classifier is often still decent, because the ranking of classes survives many violations.

**Bayes.** Swap the two sides of the multiplication rule: `P(A|B) = P(B|A) P(A) / P(B)`. With the law of total probability, `P(B) = Σᵢ P(B|Aᵢ)P(Aᵢ)` for a partition `{Aᵢ}`.

## Where the mistakes live

**1. Inversion: `P(A|B)` is not `P(B|A)`.** They are only close when `P(A) ≈ P(B)`. The prosecutor's fallacy is exactly this swap: a DNA match `P(match | innocent)` is tiny, so a jury hears "the chance of innocence is tiny" — but `P(innocent | match)` depends on how many people could match.

The medical test makes it numeric. Disease prevalence 0.1%, sensitivity `P(+|D) = 0.99`, specificity `P(−|healthy) = 0.95`:

- `P(+) = 0.99 × 0.001 + 0.05 × 0.999 = 0.00099 + 0.04995 = 0.05094`
- `P(D|+) = 0.00099 / 0.05094 ≈ 0.0194` (about 2%)

Per 100,000 people: 100 sick, 99 of them test positive; 99,900 healthy, 4,995 false positives. Of 5,094 positives only 99 are sick. The test is 99% sensitive, yet a positive result is 98% likely to be a false alarm, because the disease is rare and the healthy group is huge. This is **base-rate neglect**: the prior is part of the answer.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Among 5,094 positive tests, 99 come from sick people and 4,995 from healthy people. A bar shows the sick share as only 1.9 percent, even though the test detects 99 percent of sick people.">
<text class="h" x="20" y="24">All positive tests are not equal</text>
<rect class="bxo" x="20" y="48" width="23" height="44"/>
<rect class="bxw" x="43" y="48" width="417" height="44"/>
<text class="s mono" x="31" y="76" text-anchor="middle">99</text>
<text class="s mono" x="250" y="76" text-anchor="middle">4,995 false positives</text>
<text class="s ok" x="20" y="118">99 sick</text>
<text class="s wa" x="90" y="118">4,995 healthy</text>
<text class="s" x="20" y="150">P(disease | positive) = 99 / 5,094 ≈ 0.019</text>
<text class="s m" x="20" y="176">the healthy majority dominates even with 95% specificity</text>
</svg>
<figcaption>The same test that catches 99% of sick people produces 50 false alarms for every true one when only 1 in 1,000 is sick.</figcaption>
</figure>

**2. Guessing after the fact.** Monty Hall: three doors, one car. You pick door 1; the host, who knows where the car is, opens a goat door among the other two. Your pick wins with probability `1/3`. Switching wins exactly when your first pick was wrong: `2/3`. The host's action is information, but only about the doors you did not pick. If a host opens a door at random and happens to show a goat, switching is `1/2` instead; again the procedure, not the sentence, decides.

**3. Conditioning on a zero-probability event.** The formula divides by `P(B)`, so `P(B) = 0` is undefined. One can sometimes take a limit, but the limit depends on how you approach the event. The **Borel–Kolmogorov paradox**: pick a uniform point on a sphere. Condition on "the point lies on a great circle" by taking a thin band around the equator: longitude is uniform. Take a thin band around a meridian instead: latitude has density `½ cos φ` on the circle. A great circle is a great circle, yet the answers differ; a conditional probability given an isolated null event is not defined by the axioms. Kolmogorov's own verdict: "The concept of a conditional probability with regard to an isolated hypothesis whose probability equals 0 is inadmissible." (Foundations of the Theory of Probability, 1933, ch. V, §2.) The fix is a **regular conditional probability**: a family of measures `P(·|σ(X))` defined by the σ-algebra generated by a random variable, not by a single null event.

**4. Simpson's paradox.** A trend in every subgroup can reverse when the groups are pooled, because the group sizes differ. A treatment can beat the control in mild and severe cases yet lose overall if it is mostly given to severe ones. Conditioning changes the comparison; decide which question you are asking before you pool.

**5. `P(A) = 0` is not `A` impossible.** Equally, `P(A) = 1` is not certainty. Continuous distributions live entirely on "almost surely".

## Why ML cares

- **Losses are negative log probabilities.** Cross-entropy is `−log P(label | x)`; the chain rule is how a language model's loss per token multiplies into a sequence likelihood.
- **Naive Bayes, HMMs, CRFs, VAEs** are all products of conditionals with different independence assumptions.
- **Calibration** is a statement about `P(y | score)`, not `P(score | y)`: the inversion trap in model monitoring.
- **Evaluation on rare classes** is base-rate neglect in disguise: 99% accuracy on a 1% class can mean nothing.
- **Sampling and Monte Carlo** needs a probability measure before it can draw from it; conditioning is what posterior inference is.

## Deep reads

### Source 1: Wikipedia — Probability axioms
**URL:** https://en.wikipedia.org/wiki/Probability_axioms
- Kolmogorov's three axioms, as above: non-negativity, normalization, countable additivity for pairwise disjoint sets.
- Consequences drawn on the page include `P(∅) = 0`, the complement rule and monotonicity; these are theorems, not axioms.
- The axioms alone do not determine the numbers; they constrain them.

### Source 2: Wikipedia — Conditional probability
**URL:** https://en.wikipedia.org/wiki/Conditional_probability
- Definition `P(A|B) = P(A∩B)/P(B)` for `P(B) > 0`, and the note that `P(·|B)` is itself a probability measure, so all axioms apply in the new universe.
- Multiplication rule `P(A∩B) = P(A|B)P(B)` and its chained form.
- Independence as `P(A∩B) = P(A)P(B)`, and conditional independence as a separate notion.
- Caution about `P(A|B)` vs `P(B|A)` (the confusion of the inverse).

### Source 3: Kolmogorov, *Foundations of the Theory of Probability* (1933)
**URL:** https://archive.org/details/foundationsofthe00kolm
- The triple `(Ω, F, P)` with F a σ-algebra (he called it a field of sets, up to the countable version).
- On conditioning on a null event: "The concept of a conditional probability with regard to an isolated hypothesis whose probability equals 0 is inadmissible." (ch. V, §2)

### Source 4: Wikipedia — Borel–Kolmogorov paradox
**URL:** https://en.wikipedia.org/wiki/Borel%E2%80%93Kolmogorov_paradox
- Conditioning on a zero-probability event via limits is not unique: the answer depends on the limiting procedure.
- The worked example: a uniform point on the sphere conditioned on a great circle; a band around the equator gives uniform longitude, a band around a meridian gives latitude density `½ cos φ`.
- The resolution: condition on a σ-algebra (regular conditional probability), not on an isolated null event.

### Source 5: Wikipedia — Prosecutor's fallacy and base rate fallacy
**URLs:** https://en.wikipedia.org/wiki/Prosecutor%27s_fallacy · https://en.wikipedia.org/wiki/Base_rate_fallacy
- The fallacy is `P(evidence | innocent)` presented as `P(innocent | evidence)`.
- Correction is Bayes: the prior odds of guilt multiply by the likelihood ratio.
- Base-rate neglect: a highly accurate test on a rare condition produces mostly false positives.

### Source 6: Monty Hall problem
**URL:** https://en.wikipedia.org/wiki/Monty_Hall_problem
- Switching wins with probability 2/3, staying 1/3, when the host always opens a goat door and always offers the switch.
- If the host's behaviour differs (random door, or only sometimes offers), the answer changes; the protocol is part of the problem.

## Synthesis

Three sentences carry the topic. **Events are sets**, and the sample space has to encode how you learned what you learned. **P is a measure**: non-negative, total 1, additive on disjoint pieces; every other rule is derived. **Conditioning is renormalization**: `P(A|B) = P(A∩B)/P(B)` is a probability measure on B, it chains into the language-model factorization, and it inverts through Bayes. The errors are all one of three: swapping the two sides of a conditional, forgetting the base rate, or conditioning on something too thin for the axioms to define.
