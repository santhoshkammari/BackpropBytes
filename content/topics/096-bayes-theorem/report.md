# 096 — Bayes' theorem

**Part:** 03 Mathematical Foundations
**Section:** Estimation & Bayesian Inference: MLE → MAP → Full Posterior
**Status:** done
**Started:** 2026-12-21
**Method:** Read the primary sources and the long read in this section → count every example by hand → keep only what the numbers confirm

## What we are looking at

Bayes' theorem is a two-line identity about conditional probability. It says:

```text
P(A | B) = P(B | A) × P(A) / P(B)
```

That is all of the mathematics. The interesting part is what the letters mean when you use it: `A` is a hypothesis, `B` is data, and the theorem turns a probability you can measure (data given hypothesis) into a probability you actually want (hypothesis given data). This report follows that idea through its eight guises: the equation, its forms, the question it flips, the four characters it moves, the medical example that makes it vivid, the odds form that makes it additive, and the base-rate errors it prevents.

The long read in this same section, *Bayesian Fundamentals*, goes on from here into conjugate priors, sequential updating, MAP versus MLE, and credible intervals. This note sticks to the theorem itself and its most common failure modes.

---

## Bayes' Theorem — The One Equation

Start from the product rule for two events. The probability that both happen can be written in two ways:

```text
P(A ∩ B) = P(A | B) P(B)      (first A given B)
P(A ∩ B) = P(B | A) P(A)      (first B given A)
```

The left sides are the same event, so the right sides are equal. Divide by `P(B)` (assuming it is not zero):

```text
P(A | B) = P(B | A) P(A) / P(B)
```

That is the derivation. It is a triviality, and that is the point: Bayes' theorem is not an assumption, it is a consequence of the axioms of probability. Any coherent system of belief must obey it. The theorem is named after Thomas Bayes, a minister and mathematician whose *An Essay Towards Solving a Problem in the Doctrine of Chances* was published posthumously in 1763, edited by Richard Price ([Bayes 1763, reprinted in Biometrika 1958](https://doi.org/10.1093/biomet/45.3-4.296); [overview](https://en.wikipedia.org/wiki/An_Essay_Towards_Solving_a_Problem_in_the_Doctrine_of_Chances)). Pierre-Simon Laplace derived and extended the same relation independently in 1774 and summarized his results in *Théorie analytique des probabilités* (1812) ([Laplace](https://en.wikipedia.org/wiki/Pierre-Simon_Laplace)). For a long time the formula was known as "inverse probability"; the word "Bayesian" is a twentieth-century label.

Harold Jeffreys put its status plainly: Bayes' theorem "is to the theory of probability what Pythagoras's theorem is to geometry" ([Jeffreys, *Scientific Inference*](https://en.wikipedia.org/wiki/Harold_Jeffreys)). A theorem you cannot avoid, applied to a question you cannot answer directly.

Two things make it more than a curiosity.

1. **The inverse probability is usually the one you need.** You know how often a test fires when a disease is present. You need to know how likely the disease is when the test fired. Those are different numbers.
2. **The denominator is often hard, and often unnecessary.** `P(B)` requires summing over every possible way `B` could happen. In real models that sum is an integral with no closed form. But for choosing between hypotheses it is a constant, so `posterior ∝ likelihood × prior` is enough.

---

## Bayes' theorem ⭐

Here is the same theorem in every form you will meet, so you recognize it when it changes clothes.

```text
event form        P(A | B) = P(B | A) P(A) / P(B)                for P(B) > 0

partition form    P(A_i | B) = P(B | A_i) P(A_i) / Σ_j P(B | A_j) P(A_j)

two-hypothesis    P(A | B) = P(B | A) P(A) /
   form                       [P(B | A) P(A) + P(B | ¬A) P(¬A)]

density form      f(θ | x) = f(x | θ) f(θ) / ∫ f(x | θ') f(θ') dθ'

proportional      f(θ | x) ∝ f(x | θ) f(θ)

odds form         O(A | B) = O(A) × P(B | A) / P(B | ¬A)

log-odds form     log O(A | B) = log O(A) + log [P(B | A) / P(B | ¬A)]
```

Each line is the same identity written for a different object. The partition form is the theorem plus the law of total probability. The density form replaces events with a continuous parameter `θ` and a dataset `x`. The proportional form drops the normalizer. The odds form divides the theorem for `A` by the theorem for `¬A`, which cancels `P(B)`.

Two notes on words that trip people up:

- **Likelihood is not a probability of the hypothesis.** `P(B | A)` is a function of `A` once `B` is fixed, and it does not have to sum to one over hypotheses. `P(A | B)` does.
- **Evidence is a name, not a new quantity.** It is `P(B)`, also called the marginal likelihood. It is the denominator of every form above.

The theorem is exact for any events with positive probability. Nothing about priors, beliefs, or philosophy is needed to state it. Where people disagree is what `P(A)` means before the data arrives. That is the Bayesian-versus-frequentist argument, and it is about interpretation, not about the formula ([SEP: Bayes' Theorem](https://plato.stanford.edu/entries/bayes-theorem/)).

---

## Flipping the Question

The reason Bayes matters is that the easy conditional and the useful conditional point in opposite directions.

A test is built to answer: *given the disease, how often does the test fire?* That is `P(positive | sick)`, and it is what a lab measures: take sick people, run the test, count positives. The doctor needs the opposite: *given a positive test, how likely is the disease?* That is `P(sick | positive)`, and it cannot be measured by testing only sick people. You need to know how many healthy people also test positive.

The same flip appears everywhere:

| You can measure | You want |
|---|---|
| `P(click | green button)` | `P(green button | click)` |
| `P(word | spam)` | `P(spam | word)` |
| `P(match | innocent)` | `P(innocent | match)` |
| `P(data | θ)` | `P(θ | data)` |

The left column is a forward model: a cause produces an effect, and you can run it. The right column is inference: you saw the effect and want the cause. Bayes is the machine that runs the model backwards.

The counting version makes the flip concrete. Suppose 1,000 people are tested. The two numbers you need are counts, not percentages:

```text
                 test +      test -     total
sick                99           1        100
healthy             99       9,801      9,900
total              198       9,802     10,000
```

Read the flip in the column: `P(positive | sick) = 99/100 = 99%`, but `P(sick | positive) = 99/198 = 50%`. Same 99 in the numerator, different denominators. The denominator changed from "all sick people" to "all positive people". That denominator is the evidence, and it is the part people forget.

This is why the question flip is not cosmetic. Getting the direction wrong is the single most common probabilistic error, and it has a name: **confusion of the inverse**, assuming `P(A|B) ≈ P(B|A)` ([Confusion of the inverse](https://en.wikipedia.org/wiki/Confusion_of_the_inverse)). It is the same error the prosecutor makes in court and the same error a physician makes with a lab result.

---

## The Four Characters

Every application of Bayes has four quantities. Learn their jobs and the rest is bookkeeping.

```text
                    likelihood
                 P(data | θ)
                       │
                       ▼
     prior  ──►  [ multiply ]  ──►  posterior
   P(θ)                          P(θ | data)
                       ▲
                       │
                  evidence P(data)
                (divide, to normalize)
```

- **Prior** `P(θ)` is what you believed about the hypothesis before this data. It can come from earlier studies, from a physical constraint, from a previous posterior, or from a deliberate choice of "I know nothing".
- **Likelihood** `P(data | θ)` is how well each candidate hypothesis predicts what you saw. It is the same object a frequentist maximizes in maximum likelihood estimation. Both camps agree completely on this piece.
- **Evidence** `P(data)` is how likely the data are under all hypotheses combined, weighted by the prior. Its only job is normalization: it makes the posterior sum to one. It is also the quantity that compares models (next section).
- **Posterior** `P(θ | data)` is the answer: belief after the data. It is a whole distribution, not a number. Point estimates (mean, median, mode) and intervals are things you do to it afterwards.

The rubber-band intuition from the long read is worth keeping: the prior pulls hard when data are few, and stretches thin as data accumulate. With enough data the likelihood dominates, and the posterior concentrates near the true value regardless of a reasonable prior. Bayesians and frequentists then agree, not by coincidence but because the prior's contribution becomes negligible in the product.

A small worked example with the Beta-Binomial pair (details in *Bayesian Fundamentals*):

```text
prior        Beta(2, 2)          mean 0.500
day 1        3 hits, 7 misses   → Beta(5, 9)    mean 0.357
day 2        6 hits, 14 misses  → Beta(11, 23)  mean 0.324
day 3       14 hits, 36 misses  → Beta(25, 59)  mean 0.298
```

The update rule is just addition: add successes to the first parameter, failures to the second. The three batches and the pooled 80 observations land on exactly the same `Beta(25, 59)`. That is sequential updating: today's posterior is tomorrow's prior, and the order of the data does not matter.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Three stacked curves over theta from 0 to 1. The prior Beta(2,2) peaks at 0.5. The likelihood of 3 hits in 10 peaks at 0.3. The posterior Beta(5,9) peaks at 0.33 with mean 0.36.">
<text class="s m" x="60" y="46">prior  Beta(2,2) · peak 0.50</text>
<path class="ln dash" d="M60.0,100.0 L64.2,98.1 L68.4,96.2 L72.7,94.3 L76.9,92.5 L81.1,90.8 L85.3,89.0 L89.6,87.4 L93.8,85.7 L98.0,84.2 L102.2,82.6 L106.4,81.1 L110.7,79.7 L114.9,78.2 L119.1,76.9 L123.3,75.6 L127.6,74.3 L131.8,73.0 L136.0,71.8 L140.2,70.7 L144.4,69.6 L148.7,68.5 L152.9,67.5 L157.1,66.5 L161.3,65.6 L165.6,64.7 L169.8,63.8 L174.0,63.0 L178.2,62.3 L182.4,61.6 L186.7,60.9 L190.9,60.3 L195.1,59.7 L199.3,59.1 L203.6,58.6 L207.8,58.2 L212.0,57.8 L216.2,57.4 L220.4,57.1 L224.7,56.8 L228.9,56.5 L233.1,56.3 L237.3,56.2 L241.6,56.1 L245.8,56.0 L250.0,56.0 L254.2,56.0 L258.4,56.1 L262.7,56.2 L266.9,56.3 L271.1,56.5 L275.3,56.8 L279.6,57.1 L283.8,57.4 L288.0,57.8 L292.2,58.2 L296.4,58.6 L300.7,59.1 L304.9,59.7 L309.1,60.3 L313.3,60.9 L317.6,61.6 L321.8,62.3 L326.0,63.0 L330.2,63.8 L334.4,64.7 L338.7,65.6 L342.9,66.5 L347.1,67.5 L351.3,68.5 L355.6,69.6 L359.8,70.7 L364.0,71.8 L368.2,73.0 L372.4,74.3 L376.7,75.6 L380.9,76.9 L385.1,78.2 L389.3,79.7 L393.6,81.1 L397.8,82.6 L402.0,84.2 L406.2,85.7 L410.4,87.4 L414.7,89.0 L418.9,90.8 L423.1,92.5 L427.3,94.3 L431.6,96.2 L435.8,98.1 L440.0,100.0"/>
<path class="ln" d="M60,100 H440"/>
<text class="s m" x="60" y="146">likelihood  θ³(1−θ)⁷ · peak 0.30</text>
<path class="la" d="M60.0,200.0 L64.2,200.0 L68.4,199.8 L72.7,199.4 L76.9,198.7 L81.1,197.7 L85.3,196.4 L89.6,194.7 L93.8,192.8 L98.0,190.5 L102.2,188.1 L106.4,185.5 L110.7,182.8 L114.9,180.0 L119.1,177.2 L123.3,174.4 L127.6,171.8 L131.8,169.2 L136.0,166.8 L140.2,164.6 L144.4,162.6 L148.7,160.9 L152.9,159.4 L157.1,158.2 L161.3,157.2 L165.6,156.5 L169.8,156.1 L174.0,156.0 L178.2,156.1 L182.4,156.5 L186.7,157.1 L190.9,157.9 L195.1,158.9 L199.3,160.1 L203.6,161.5 L207.8,163.0 L212.0,164.5 L216.2,166.2 L220.4,168.0 L224.7,169.8 L228.9,171.6 L233.1,173.5 L237.3,175.3 L241.6,177.1 L245.8,178.9 L250.0,180.7 L254.2,182.4 L258.4,184.0 L262.7,185.5 L266.9,187.0 L271.1,188.4 L275.3,189.7 L279.6,190.9 L283.8,192.0 L288.0,193.0 L292.2,193.9 L296.4,194.8 L300.7,195.5 L304.9,196.2 L309.1,196.8 L313.3,197.3 L317.6,197.8 L321.8,198.2 L326.0,198.5 L330.2,198.8 L334.4,199.0 L338.7,199.3 L342.9,199.4 L347.1,199.6 L351.3,199.7 L355.6,199.8 L359.8,199.8 L364.0,199.9 L368.2,199.9 L372.4,199.9 L376.7,200.0 L380.9,200.0 L385.1,200.0 L389.3,200.0 L393.6,200.0 L397.8,200.0 L402.0,200.0 L406.2,200.0 L410.4,200.0 L414.7,200.0 L418.9,200.0 L423.1,200.0 L427.3,200.0 L431.6,200.0 L435.8,200.0 L440.0,200.0"/>
<path class="ln" d="M60,200 H440"/>
<text class="s m" x="60" y="246">posterior  Beta(5,9) · peak 0.33 · mean 0.36</text>
<path class="lo" d="M60.0,300.0 L64.2,300.0 L68.4,300.0 L72.7,299.9 L76.9,299.8 L81.1,299.4 L85.3,299.0 L89.6,298.3 L93.8,297.3 L98.0,296.1 L102.2,294.6 L106.4,292.8 L110.7,290.8 L114.9,288.6 L119.1,286.2 L123.3,283.6 L127.6,280.9 L131.8,278.2 L136.0,275.5 L140.2,272.8 L144.4,270.2 L148.7,267.7 L152.9,265.4 L157.1,263.2 L161.3,261.4 L165.6,259.7 L169.8,258.4 L174.0,257.3 L178.2,256.6 L182.4,256.1 L186.7,256.0 L190.9,256.1 L195.1,256.6 L199.3,257.3 L203.6,258.2 L207.8,259.4 L212.0,260.7 L216.2,262.3 L220.4,263.9 L224.7,265.8 L228.9,267.7 L233.1,269.6 L237.3,271.6 L241.6,273.7 L245.8,275.7 L250.0,277.7 L254.2,279.7 L258.4,281.6 L262.7,283.4 L266.9,285.1 L271.1,286.8 L275.3,288.3 L279.6,289.7 L283.8,291.0 L288.0,292.2 L292.2,293.3 L296.4,294.3 L300.7,295.2 L304.9,296.0 L309.1,296.7 L313.3,297.2 L317.6,297.8 L321.8,298.2 L326.0,298.6 L330.2,298.9 L334.4,299.1 L338.7,299.3 L342.9,299.5 L347.1,299.6 L351.3,299.7 L355.6,299.8 L359.8,299.9 L364.0,299.9 L368.2,299.9 L372.4,300.0 L376.7,300.0 L380.9,300.0 L385.1,300.0 L389.3,300.0 L393.6,300.0 L397.8,300.0 L402.0,300.0 L406.2,300.0 L410.4,300.0 L414.7,300.0 L418.9,300.0 L423.1,300.0 L427.3,300.0 L431.6,300.0 L435.8,300.0 L440.0,300.0"/>
<path class="ln" d="M60,300 H440"/>
<path class="ln" d="M60.0,300 v5"/>
<text class="s m" x="60.0" y="320" text-anchor="middle">0</text>
<path class="ln" d="M155.0,300 v5"/>
<text class="s m" x="155.0" y="320" text-anchor="middle">0.25</text>
<path class="ln" d="M250.0,300 v5"/>
<text class="s m" x="250.0" y="320" text-anchor="middle">0.5</text>
<path class="ln" d="M345.0,300 v5"/>
<text class="s m" x="345.0" y="320" text-anchor="middle">0.75</text>
<path class="ln" d="M440.0,300 v5"/>
<text class="s m" x="440.0" y="320" text-anchor="middle">1</text>
<text class="s m" x="440" y="338" text-anchor="end">θ = click rate</text>
<path class="lo dash" d="M173.1,300 V326"/>
<text class="s ok" x="179.1" y="338">mean</text>
</svg>
<figcaption>The prior is a broad arch at 0.5; the 3-hits-in-10 likelihood peaks at 0.3; the posterior is sharper than both and sits between them, nearer the data. Each curve is scaled to its own peak.</figcaption>
</figure>

---

## Prior, Likelihood, Posterior, Evidence ⭐

The four characters deserve a closer look, because each one has its own practical traps.

### Prior

The prior is the only place where a human judgment enters, and that is why it draws the most argument.

- **Where priors come from:** previous experiments (yesterday's posterior), domain constraints (a probability is in `[0, 1]`), symmetry (a fair coin), hierarchical structure (a parameter drawn from a population distribution), or a rule such as Jeffreys' prior, `p(θ) ∝ sqrt(det I(θ))`, which is invariant to reparameterization ([Jeffreys prior](https://en.wikipedia.org/wiki/Jeffreys_prior)).
- **Priors are claims, and they are testable.** You can and should re-run with a range of priors and report how much the answer moves. That is prior sensitivity analysis. If the conclusion flips with a mild change of prior, you never had evidence for it.
- **A flat prior is still a prior.** "No information" is a choice, and on a transformed parameter it can be informative. Uniform on `θ` is not uniform on `log θ`.
- **The prior is not cheating.** In a regression, an L2 penalty is exactly a Gaussian prior and an L1 penalty is exactly a Laplace prior. Every regularized model is a MAP estimate in disguise. You have been doing Bayesian estimation without naming it.

### Likelihood

The likelihood is data-fixed and parameter-varying: a function of `θ`, not a distribution over `θ`.

- It is defined up to a positive constant. Multiplying by `c` changes nothing in the posterior, because it cancels between numerator and denominator.
- Maximum likelihood estimation (MLE) takes its argmax and ignores the prior. MAP takes the argmax of likelihood times prior.
- The likelihood is where the model lives: Bernoulli for clicks, Gaussian for noise, Poisson for counts, multinomial for tokens.
- With i.i.d. data the likelihood is a product, so the log-likelihood is a sum. That is why everything is done in logs.

### Evidence

The evidence, or marginal likelihood, is `P(D) = ∫ P(D | θ) P(θ) dθ`: the average prediction of the model, weighted by the prior over its own parameters.

- It normalizes the posterior, which is why you can often skip it.
- It is the key to Bayesian model comparison: `BF₁₀ = P(D | M₁) / P(D | M₀)` is the Bayes factor, and a Bayes factor of 10 means the data are ten times more likely under model 1 than model 0 ([Bayes factor](https://en.wikipedia.org/wiki/Bayes_factor); [marginal likelihood](https://en.wikipedia.org/wiki/Marginal_likelihood)).
- It automatically penalizes pointless complexity. A model that spreads its prior over many parameter values predicts each dataset less sharply. This is the Occam factor, and it falls out of the integral rather than being added by hand.
- It is hard to compute. The integral is over the whole parameter space, and in high dimensions almost all of the mass is in a tiny region. That is the entire motivation for the later topics on MCMC, variational inference, and nested sampling.

### Posterior

The posterior is the full answer: `P(θ | D)`.

- **Summaries.** Mean minimizes squared error, median minimizes absolute error, mode (MAP) is the most probable point. For skewed posteriors these differ, and the mean is usually the better default.
- **Intervals.** A 95% credible interval contains the parameter with 95% posterior probability. That is not what a 95% confidence interval says; the confidence interval is a statement about repeated procedures, not about this parameter ([Credible interval](https://en.wikipedia.org/wiki/Credible_interval)). The long read has the full contrast.
- **MAP is not the posterior.** The mode is a single point; the posterior also tells you how sharp it is. Reporting `θ̂ = 0.3` without a width hides the whole uncertainty.

One identity ties the odds and log forms together, and it is worth memorizing:

```text
posterior odds = prior odds × likelihood ratio
log posterior odds = log prior odds + log likelihood ratio
```

On the log-odds scale, evidence is *additive*. Each new observation adds its own log likelihood ratio. That is why Turing's Bletchley Park team totaled evidence in "decibans" (10 log₁₀ of the likelihood ratio) and why Peirce called the log ratio the "weight of evidence" ([Bayes' theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem)).

---

## Medical Test Example

The classic. It is worth doing by hand until it is boring.

> A disease affects 1% of a population. A test is 99% sensitive (catches 99 of 100 sick people) and 99% specific (clears 99 of 100 healthy people). You test positive. What is the chance you have the disease?

Most people say 99%, or at least 95%. The true answer is 50%.

By the formula:

```text
P(sick)        = 0.01
P(+ | sick)    = 0.99        sensitivity
P(+ | healthy) = 0.01        1 − specificity
P(+)           = 0.99 × 0.01 + 0.01 × 0.99 = 0.0198
P(sick | +)    = 0.0099 / 0.0198 = 0.50
```

By counting 10,000 people:

```text
                 test +      test -     total
sick                 99           1        100
healthy              99       9,801      9,900
total               198       9,802     10,000
```

There are as many false positives (99) as true positives (99). The test is accurate for each person, but the disease is rare, so the positive pool is half healthy people. The rare condition, not the test, is the problem.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Count 10,000 people: 10,000 people, 100 sick, 99 of them test positive, 9,900 healthy, 99 of them test positive. So 99 of 198 positives are sick, 50 percent.">
<text class="h" x="20" y="24">10,000 people · 1% sick</text>
<text class="s m" x="20" y="42">sensitivity 99% · specificity 99%</text>
<text class="s m" x="210" y="66" text-anchor="middle">test +</text>
<text class="s m" x="310" y="66" text-anchor="middle">test −</text>
<text class="s m" x="410" y="66" text-anchor="middle">total</text>
<text class="s m" x="150" y="99" text-anchor="end">sick</text>
<rect class="bxa" x="160" y="74" width="100" height="40" rx="4"/>
<text class="mono" x="210" y="99" text-anchor="middle">99</text>
<rect class="bx" x="260" y="74" width="100" height="40" rx="4"/>
<text class="mono" x="310" y="99" text-anchor="middle">1</text>
<rect class="bx" x="360" y="74" width="100" height="40" rx="4"/>
<text class="mono" x="410" y="99" text-anchor="middle">100</text>
<text class="s m" x="150" y="157" text-anchor="end">healthy</text>
<rect class="bxw" x="160" y="132" width="100" height="40" rx="4"/>
<text class="mono" x="210" y="157" text-anchor="middle">99</text>
<rect class="bx" x="260" y="132" width="100" height="40" rx="4"/>
<text class="mono" x="310" y="157" text-anchor="middle">9,801</text>
<rect class="bx" x="360" y="132" width="100" height="40" rx="4"/>
<text class="mono" x="410" y="157" text-anchor="middle">9,900</text>
<text class="s m" x="150" y="215" text-anchor="end">total</text>
<rect class="bx" x="160" y="190" width="100" height="40" rx="4"/>
<text class="mono" x="210" y="215" text-anchor="middle">198</text>
<rect class="bx" x="260" y="190" width="100" height="40" rx="4"/>
<text class="mono" x="310" y="215" text-anchor="middle">9,802</text>
<rect class="bx" x="360" y="190" width="100" height="40" rx="4"/>
<text class="mono" x="410" y="215" text-anchor="middle">10,000</text>
<text class="s ac" x="210" y="256" text-anchor="middle">99 true</text>
<text class="s wa" x="310" y="256" text-anchor="middle">99 false</text>
<text class="h ok" x="240" y="282" text-anchor="middle">P(sick | +) = 99/198 = 50%</text>
</svg>
<figcaption>Counting 10,000 people makes the 50% obvious: the true positives and the false positives are both 99.</figcaption>
</figure>

Same test, different prevalence, different answer:

- Prevalence 10%: `P(sick | +) = 0.099 / (0.099 + 0.009) = 91.7%`.
- Prevalence 1%: 50%.
- Prevalence 0.1%: `0.00099 / (0.00099 + 0.00999) = 9.0%`.

A positive result means "update", not "diagnosis". The posterior is only as strong as the prior is common.

Real numbers from screening are even less comfortable. For mammography, take 10,000 women, 100 with breast cancer, 90 of whom test positive, and 9,900 healthy, 990 of whom test positive. Then `P(cancer | positive) = 90 / 1,080 = 8.3%`, not 90% ([Natural frequency](https://en.wikipedia.org/wiki/Natural_frequency_(statistics))). A 1% prevalence with 80% sensitivity and a 10% false-positive rate gives `80 / (80 + 990) = 7.5%`.

Experts make the same mistake. In Eddy's informal sample, about 95 of 100 physicians given a 1% prior, 80% sensitivity and a 10% false-positive rate estimated the posterior at about 75%; the correct value is 7.5% ([Eddy 1982](https://doi.org/10.1017/CBO9780511809477.019)). Casscells, Schoenberger and Graboys found the same overestimation in physicians interpreting a positive lab result ([Casscells et al. 1978](https://doi.org/10.1056/NEJM197811022991808)).

The fix that reliably works is not "teach Bayes' theorem". It is to change the format from probabilities to natural frequencies: "out of 10,000 people, 100 are sick, 99 test positive..." Gigerenzer and Hoffrage showed that this format sharply improves Bayesian reasoning in laypeople and experts ([Gigerenzer & Hoffrage 1995](https://doi.org/10.1037/0033-295X.102.4.684)), and frequency trees and icon arrays help further ([Gigerenzer et al. 2007](https://doi.org/10.1111/j.1539-6053.2008.00033.x)). The arithmetic is identical. The presentation is not.

One more version, because it is the same lesson in a different costume. A breathalyzer never misses a drunk driver and falsely flags 5% of sober ones. One driver in 1,000 is drunk. Given a positive reading, `P(drunk) = 1 / (1 + 49.95) ≈ 2%`, not 95% ([Base rate fallacy](https://en.wikipedia.org/wiki/Base_rate_fallacy)). A 99%-accurate drug test with 0.3% users gives a 23% posterior for a positive, not 99% ([Bayes' theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem)).

---

## Odds Form & Likelihood Ratios

Probabilities add badly. Odds multiply well. The odds form of Bayes:

```text
O(A | B) = O(A) × P(B | A) / P(B | ¬A)
```

where `O(A) = P(A) / (1 − P(A))` and `P(A) = O(A) / (1 + O(A))`.

The ratio `P(B | A) / P(B | ¬A)` is the **likelihood ratio** (LR), also called the Bayes factor for the two hypotheses. It is the whole evidential content of `B` for `A` versus `¬A`. A likelihood ratio of 1 means the data are useless. 10 means the data are ten times more likely under `A` than under `¬A`. 0.1 means they argue the other way.

For a medical test the LRs have standard forms:

```text
LR+ = P(+ | sick) / P(+ | healthy) = sensitivity / (1 − specificity)
LR− = P(− | sick) / P(− | healthy) = (1 − sensitivity) / specificity
```

With 99% sensitivity and 99% specificity, `LR+ = 0.99/0.01 = 99` and `LR− = 0.01/0.99 ≈ 0.0101`.

Now the same example in one line:

```text
prior odds       = 0.01 / 0.99 = 1:99
posterior odds   = (1:99) × 99 = 1:1
posterior probability = 1/(1+1) = 50%
```

That is the whole medical example without a single denominator integral. The test moves you from 1:99 to 1:1. It is a strong test (LR 99) that lands you on a coin flip because you started so far away.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Prior odds of 1 to 99 multiply by a likelihood ratio of 99 to give posterior odds of 1 to 1, which is 50 percent.">
<defs><marker id="t96ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="26">Odds form: one positive test</text>
<rect class="bx" x="30" y="46" width="420" height="46" rx="5"/>
<text class="mono" x="240" y="75" text-anchor="middle">prior odds  1 : 99   (p = 1%)</text>
<path class="la" d="M240,96 V140" marker-end="url(#t96ca)"/>
<text class="s ac" x="252" y="118">× likelihood ratio 99</text>
<text class="s m" x="252" y="134">LR = 0.99 / 0.01</text>
<rect class="bxo" x="30" y="146" width="420" height="46" rx="5"/>
<text class="mono" x="240" y="175" text-anchor="middle">posterior odds  1 : 1   (p = 50%)</text>
<text class="s m" x="240" y="220" text-anchor="middle">odds multiply · probabilities do not</text>
</svg>
<figcaption>Odds are multiplicative: one positive test multiplies 1:99 by 99 and lands on 1:1, a coin flip.</figcaption>
</figure>

Why the odds form matters:

- **Two people with different priors agree on the LR.** The test is the test. They disagree only on the starting odds. This is the cleanest way to separate evidence from belief.
- **Multiple tests compose.** `posterior odds = prior odds × LR₁ × LR₂ × ...`. Assuming the tests are conditionally independent given the disease, you just multiply. Sequential testing is one multiplication per test, which is exactly what a Bayesian update does.
- **It is additive in logs.** `log O = log O_prior + log LR`. In decibans, `LR = 99` is about 20 decibans (`10 log₁₀ 99 ≈ 19.96`): a strong but finite push, not a verdict.
- **It connects to model comparison.** The Bayes factor is just the LR where the hypotheses are models rather than sick/healthy. The same arithmetic decides "which model explains the data better".

A caution about LRs. `LR+` is a property of the test, but the posterior is a property of the test *and* the prior. A test with `LR = 1,000` can still leave a rare condition unlikely if the prior is `1:1,000,000`. The LR tells you how far the evidence moves you, never where you end up.

---

## Base Rates & Prosecutor's Fallacy

The **base rate** is the prevalence of a hypothesis before the evidence: `P(A)`. It is the prior in plain clothes. Ignoring it while attending to the evidence is the **base rate fallacy** ([Kahneman & Tversky 1973](https://doi.org/10.1037/h0034747); [Base rate fallacy](https://en.wikipedia.org/wiki/Base_rate_fallacy)).

The most consequential version is legal. The **prosecutor's fallacy** is the claim:

```text
P(evidence | innocent) is tiny  ⇒  P(innocent | evidence) is tiny
```

That is the confusion of the inverse with a prior of 50% smuggled in. The correct statement is:

```text
P(guilty | evidence) = P(evidence | guilty) P(guilty)
                       / [P(evidence | guilty) P(guilty)
                          + P(evidence | innocent) P(innocent)]
```

The term the prosecutor drops is `P(guilty)`, the prior. In a city of a million people, a "one in a million" match is expected to find about one innocent match even if nobody is guilty. The evidence is real; the conclusion depends on how the suspect got there.

A small example. A crime-scene blood type is shared by 10% of the population. A suspect is arrested and matches. The prosecutor says "90% guilty". If the suspect was picked at random, 100 of 1,000 people in the town match and only one is the culprit, so `P(guilty | match) = 1%`. If the suspect was picked because of independent evidence, the prior is high and the posterior can be near certainty. The match is the same; the prior is not ([Base rate fallacy](https://en.wikipedia.org/wiki/Base_rate_fallacy)).

The mirror-image error is the **defense attorney's fallacy**: arguing that because many people share the match, the evidence is worthless. That also ignores the prior. The right question is always the posterior, which uses both the LR and the prior. Neither side gets to use only one of them.

The canonical disaster is the Sally Clark case. She was convicted in November 1999 of murdering two infants after the paediatrician Roy Meadow testified that the probability of two SIDS deaths in an affluent family was about 1 in 73 million, computed as `8,543 × 8,543` ([Sally Clark](https://en.wikipedia.org/wiki/Sally_Clark)). Several things were wrong:

- **Independence was assumed without warrant.** Two cot deaths in one family are not independent; shared genetic and environmental factors make the second far more likely after the first. Squaring a probability is an ecological fallacy when the events are correlated.
- **The number answered the wrong question.** "1 in 73 million" is a statement about two SIDS deaths, not about innocence. Even if it were accurate, it must be compared with the probability of the alternative explanation (double homicide) before it means anything.
- **The base rate was never in the comparison.** Ray Hill's re-analysis put successive accidents at roughly 4.5 to 9 times more likely than successive murders, i.e. prior odds of guilt against Clark of 4.5:1 to 9:1 ([Sally Clark](https://en.wikipedia.org/wiki/Sally_Clark)).

The Royal Statistical Society said the 1-in-73-million figure had no statistical basis, and the conviction was quashed in January 2003. The lesson is not "statistics is dangerous". It is that a conditional probability without its denominator, and a likelihood without its prior, is not evidence about the question anyone is asking.

Other fields where the base rate decides outcomes:

- **Screening and diagnostics.** A positive result in a low-prevalence population is mostly false positive. That is the false positive paradox, not a broken test.
- **Fraud and spam detection.** Precision depends on prevalence. A 99%-accurate detector over a million mostly-clean messages will still flood you with false alarms. Naive Bayes classifiers are the same theorem with the independence assumption bolted on.
- **Security and surveillance.** The lower the base rate of the target, the more data you need before an alarm means anything. With 100 terrorists among a million people, a camera with a 1% false alarm rate rings for about 10,000 people, fewer than 1% of whom are actual targets ([Base rate fallacy](https://en.wikipedia.org/wiki/Base_rate_fallacy)).
- **A/B testing and experiments.** The prior on effect size matters when samples are small. Bayesian A/B tests report a posterior on the lift instead of a p-value, and can be checked any time without the peeking penalty, because the posterior is a state of belief, not a repeated-sample procedure.

The remedy is the same everywhere: write the 2×2 table, fill in counts, and read the posterior off the column. Bayes' theorem is what that table is doing.

---

## In one line

A likelihood tells you how well a hypothesis predicts the data; Bayes' theorem says that is not enough, because the prior decides how much a given prediction should move you, and the evidence decides how many other hypotheses could have produced the same data.

## Where this goes next

- **Bayesian inference in practice** (next topic): choosing priors, computing or approximating posteriors, checking them, and reporting them.
- **Conjugate priors** and the Beta-Binomial: closed-form updates you can do by hand. See the long read *Bayesian Fundamentals* in this section.
- **MAP and MLE**: the two point estimates you get by taking the mode. Gaussian prior → L2/Ridge, Laplace prior → L1/Lasso.
- **Sampling and variational inference**: what to do when the evidence integral has no closed form. MCMC, HMC, variational inference, nested sampling.
- **Credible vs confidence intervals**: the two things people mean by "95% sure".
- **Bayes factors and model comparison**: the evidence as an Occam-aware score.

## Sources

Read and checked for this note:

- Wikipedia, [Bayes' theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem) — statement, derivation, history, odds form, 1% medical example, drug-test example.
- Stanford Encyclopedia of Philosophy, [Bayes' Theorem](https://plato.stanford.edu/entries/bayes-theorem/) — interpretation, likelihood ratio, odds rule, model comparison.
- Wikipedia, [Base rate fallacy](https://en.wikipedia.org/wiki/Base_rate_fallacy) and [Prosecutor's fallacy](https://en.wikipedia.org/wiki/Prosecutor%27s_fallacy) (redirect) — breathalyzer, blood type, terrorist alarm, O.J. Simpson, Sally Clark, natural frequencies.
- Wikipedia, [Confusion of the inverse](https://en.wikipedia.org/wiki/Confusion_of_the_inverse) — the 99/99 test giving 50%, the Eddy physician study.
- Wikipedia, [Natural frequency (statistics)](https://en.wikipedia.org/wiki/Natural_frequency_(statistics)) — mammography counts, 6% vs 42% student performance, Cochrane recommendation.
- Wikipedia, [Sally Clark](https://en.wikipedia.org/wiki/Sally_Clark) — conviction 1999, quashing 2003, the 1-in-73-million calculation, Ray Hill's odds.
- Cross-checked primary metadata through Crossref and PubMed: Bayes (1763/Biometrika 1958) [doi:10.1093/biomet/45.3-4.296]; Laplace (1774, 1812); Casscells, Schoenberger & Graboys (NEJM 1978) [doi:10.1056/NEJM197811022991808]; Eddy (1982) [doi:10.1017/CBO9780511809477.019]; Kahneman & Tversky (1973) [doi:10.1037/h0034747]; Gigerenzer & Hoffrage (1995) [doi:10.1037/0033-295X.102.4.684]; Thompson & Schumann (1987) [doi:10.1007/BF01044641]; Gigerenzer et al. (2007) [doi:10.1111/j.1539-6053.2008.00033.x]; Fenton, Neil & Berger (2016) "Bayes and the Law" [doi:10.1146/annurev-statistics-041715-033428].

All arithmetic in this note (the 50%, 8.3%, 7.5%, 2%, 23%, 91.7%, 9%, and the odds updates) was computed by hand and re-checked with a calculator.
