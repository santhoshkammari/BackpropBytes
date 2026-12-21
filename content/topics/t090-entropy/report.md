# Entropy

**Part:** 03 Mathematical Foundations > Information Theory: Entropy → Cross-Entropy → KL → Mutual Information > Entropy
**Status:** done
**Method:** Read the long read `content/book/ch02/06-information-theory.md` → primary sources (Shannon 1948, Hartley 1928, Cover & Thomas, MacKay) → worked the numbers in Python → report

## The one idea

Entropy is the **average surprise** of a random variable. You cannot know a random outcome in advance, so you pay a price when you learn it: the surprise `−log p(x)`. Entropy is that price averaged over all outcomes, weighted by how often each one happens. It measures uncertainty in bits: 0 bits means you already know the answer, 1 bit means one fair coin, `log₂ n` bits is the worst case for `n` outcomes.

Shannon named it entropy because the formula is the same as in statistical mechanics, where Boltzmann's `H` measures the spread of a system's microstates. The information-theory reading is independent of physics: it is a property of a probability distribution.

## Surprise as a number

An event with probability `p` carries surprise

```
s(p) = −log₂ p      (bits)
```

Why does this match intuition?

| p | s(p) |
|---|---|
| 1 | 0 bits: no surprise, it was certain |
| ½ | 1 bit: one fair yes/no question |
| ¼ | 2 bits: two yes/no questions |
| 0.01 | 6.64 bits: rare, so surprising |
| → 0 | → ∞: a miracle carries unbounded surprise |

Four properties force this choice (Khinchin's axioms, stated for entropy in the next section but visible already at the level of a single event):

1. `s` is continuous in `p`.
2. `s(1) = 0`: certainty carries no information.
3. `s` decreases as `p` grows: likely events are less informative.
4. **Additivity:** if two events are independent, `p(x, y) = p(x)p(y)`, so `s(p(x)p(y)) = s(p(x)) + s(p(y))`. Learning both pieces is worth the sum of the two surprises.

The logarithm is the only continuous function that turns a product into a sum, which is why it appears and not `1/p` or `1 − p`. Hartley used `log N` for `N` equally likely symbols in 1928; Shannon generalized it to unequal probabilities in 1948.

The base is only a unit. Base 2 gives **bits** (Shannon's binary digits), base `e` gives **nats**, base 10 gives **hartleys** or dits. `1 nat = 1/ln 2 ≈ 1.443 bits`. ML losses usually use nats because `d/dx ln x = 1/x`; storage and coding arguments use bits.

## Entropy as average surprise

The surprise of one outcome is a random quantity. Its expectation is entropy:

```
H(X) = E[s(p(X))] = −Σ_x p(x) log₂ p(x)
```

with the convention `0 log 0 = 0`, justified by `lim_{p→0} p log p = 0`. Multiplying by `p` is what makes rare events count: a rare event has huge surprise but also tiny probability, so it contributes a bounded amount.

Worked example, a three-state weather variable `W = [0.7, 0.2, 0.1]`:

```
H(W) = −(0.7 log₂0.7 + 0.2 log₂0.2 + 0.1 log₂0.1)
     = 0.360 + 0.464 + 0.332 = 1.157 bits
```

A uniform die (`6 × 1/6`) gives `log₂ 6 = 2.585` bits. A uniform 26-letter alphabet gives `log₂ 26 = 4.70` bits. Shannon estimated printed English at roughly 1 bit per character, so most of English text is redundant: the letters are far from uniform, and context predicts them.

**Properties** (all proved in Cover & Thomas, chapter 2):

- `H(X) ≥ 0`, and `H(X) = 0` iff one outcome has probability 1.
- `H(X) ≤ log |X|`, with equality iff `X` is uniform. Uniform is the most uncertain distribution on a fixed set of outcomes.
- `H` is concave in `p`: mixing two distributions cannot lower entropy below the mix of their entropies.
- `H` depends only on the probabilities, not on the labels: renaming outcomes changes nothing.
- `H(X, X) = H(X)`, not `2H(X)`: repeating a variable adds no uncertainty.
- Adding a deterministic function of `X` adds nothing: `H(X, g(X)) = H(X)`.

## Binary entropy

The most used special case, a coin with bias `p`:

```
h(p) = −p log₂ p − (1 − p) log₂(1 − p)
```

`h(0) = h(1) = 0`, `h(½) = 1`, and `h(p) = h(1 − p)`. Its derivative is `h'(p) = log₂((1 − p)/p)`, zero at `p = ½`, so the peak is exactly 1 bit. Useful values: `h(0.01) = 0.081`, `h(0.1) = 0.469`, `h(0.25) = 0.811`, `h(0.5) = 1`. A coin that is 99/1 is still worth 0.08 bits of uncertainty, not zero.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The binary entropy curve h of p from 0 to 1, a hump peaking at 1 bit when p is one half. A dashed chord between p equals 0.1 and p equals 0.9 sits at 0.469 bits, below the curve at the peak, showing concavity.">
<text class="h" x="20" y="22">binary entropy h(p)</text>
<path class="ln" d="M50,200 H450"/>
<path class="ln" d="M50,200 V50"/>
<path class="gr" d="M50,50 H450"/>
<text class="s m" x="42" y="54" text-anchor="end">1</text>
<text class="s m" x="42" y="204" text-anchor="end">0</text>
<polyline class="la" points="50.0,200.0 60.0,174.7 70.0,157.0 80.0,142.4 90.0,129.7 100.0,118.5 110.0,108.5 120.0,99.6 130.0,91.7 140.0,84.6 150.0,78.3 160.0,72.7 170.0,67.8 180.0,63.5 190.0,59.9 200.0,56.8 210.0,54.4 220.0,52.4 230.0,51.1 240.0,50.3 250.0,50.0 260.0,50.3 270.0,51.1 280.0,52.4 290.0,54.4 300.0,56.8 310.0,59.9 320.0,63.5 330.0,67.8 340.0,72.7 350.0,78.3 360.0,84.6 370.0,91.7 380.0,99.6 390.0,108.5 400.0,118.5 410.0,129.7 420.0,142.4 430.0,157.0 440.0,174.7 450.0,200.0"/>
<path class="lw dash" d="M90,174.7 H410"/>
<circle class="fw" cx="90" cy="174.7" r="4"/>
<circle class="fw" cx="410" cy="174.7" r="4"/>
<circle class="fo" cx="250" cy="50" r="5"/>
<text class="s ok" x="250" y="42" text-anchor="middle">h(½) = 1</text>
<text class="s wa" x="250" y="192" text-anchor="middle">chord ½h(0.1) + ½h(0.9) = 0.469</text>
<text class="s m" x="50" y="224" text-anchor="middle">0</text>
<text class="s m" x="250" y="224" text-anchor="middle">½</text>
<text class="s m" x="450" y="224" text-anchor="middle">1</text>
<text class="s m" x="250" y="244" text-anchor="middle">p, chance of heads</text>
</svg>
<figcaption>The curve is concave: between two points it always lies above the straight chord, and the peak is 1 bit at p = ½.</figcaption>
</figure>

## Joint entropy

For a pair of variables, use the joint distribution:

```
H(X, Y) = −Σ_x Σ_y p(x, y) log₂ p(x, y)
```

This is just the entropy of the single random variable `(X, Y)`, so every property above applies. Two new facts matter:

- **Subadditivity:** `H(X, Y) ≤ H(X) + H(Y)`, with equality iff `X` and `Y` are independent. Dependence means knowing one tells you something about the other, so the pair holds less uncertainty than the sum.
- **Chain rule:** `H(X, Y) = H(X) + H(Y | X)`.

## Conditional entropy

The uncertainty left in `Y` after `X` is known:

```
H(Y | X) = H(X, Y) − H(X)
         = Σ_x p(x) H(Y | X = x)
```

The second form makes it concrete: compute the entropy of `Y` inside each slice `X = x`, then average over slices. It is an average, so `H(Y | X)` may be larger than some individual `H(Y | X = x)` and smaller than others.

Facts:

- `H(Y | X) ≤ H(Y)`: conditioning never adds uncertainty (it can only be equal, when `X` and `Y` are independent). This is "conditioning reduces entropy".
- `H(X | X) = 0`.
- `H(X | Y) ≠ H(Y | X)` in general. They measure different things, and the joint chain gives `H(X | Y) − H(Y | X) = H(X) − H(Y)`.
- `H(Y | X) = H(Y)` iff independent.

## Chain rule

Applied repeatedly to `n` variables:

```
H(X₁, …, Xₙ) = H(X₁) + H(X₂ | X₁) + H(X₃ | X₁, X₂) + … + H(Xₙ | X₁, …, Xₙ₋₁)
```

The order is free: `H(X) + H(Y | X) = H(Y) + H(X | Y)`. Each term is the new uncertainty a variable adds once the earlier ones are known. In ML this is exactly the decomposition used by autoregressive language models: the entropy of a sentence equals the sum of the conditional entropies of each token given its prefix.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Two stacked bars of equal total length decomposing the joint entropy of A, B and C. The top bar splits into H of A, H of B given A, and H of C given A and B. The bottom bar splits into H of C, H of B given C, and H of A given B and C. Both bars have the same total length.">
<text class="h" x="20" y="22">chain rule: any order works</text>
<rect class="bxa" x="40" y="44" width="100" height="34"/>
<text class="s mono" x="90" y="65" text-anchor="middle">H(A)</text>
<rect class="bx" x="140" y="44" width="140" height="34"/>
<text class="s mono" x="210" y="65" text-anchor="middle">H(B | A)</text>
<rect class="bxo" x="280" y="44" width="160" height="34"/>
<text class="s mono" x="360" y="65" text-anchor="middle">H(C | A, B)</text>
<text class="s m" x="40" y="100">= H(A) + H(B | A) + H(C | A, B)</text>
<rect class="bxo" x="40" y="124" width="160" height="34"/>
<text class="s mono" x="120" y="145" text-anchor="middle">H(C)</text>
<rect class="bx" x="200" y="124" width="140" height="34"/>
<text class="s mono" x="270" y="145" text-anchor="middle">H(B | C)</text>
<rect class="bxa" x="340" y="124" width="100" height="34"/>
<text class="s mono" x="390" y="145" text-anchor="middle">H(A | B, C)</text>
<text class="s m" x="40" y="180">= H(C) + H(B | C) + H(A | B, C)</text>
<text class="s ok" x="40" y="206">both bars = H(A, B, C)</text>
</svg>
<figcaption>The same total entropy split in two different conditioning orders; each segment is what one variable adds given those already known.</figcaption>
</figure>

## Worked example: weather and barometer

Let `W` be weather (0 = sun, 1 = rain) and `B` the barometer reading (0, 1, 2). The joint table:

| W \ B | 0 | 1 | 2 | p(W) |
|---|---|---|---|---|
| 0 | 0.56 | 0.02 | 0.02 | 0.60 |
| 1 | 0.14 | 0.18 | 0.08 | 0.40 |
| p(B) | 0.70 | 0.20 | 0.10 | 1 |

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The joint probability table for weather W rows 0 and 1 and barometer B columns 0, 1 and 2. Entries are 0.56, 0.02, 0.02 in the first row and 0.14, 0.18, 0.08 in the second. Right marginals are 0.60 and 0.40; bottom marginals are 0.70, 0.20 and 0.10.">
<text class="h" x="20" y="22">joint table p(W, B)</text>
<text class="s m" x="140" y="48" text-anchor="middle">B = 0</text>
<text class="s m" x="230" y="48" text-anchor="middle">B = 1</text>
<text class="s m" x="320" y="48" text-anchor="middle">B = 2</text>
<text class="s m" x="410" y="48" text-anchor="middle">p(W)</text>
<text class="s mono" x="88" y="83" text-anchor="end">W = 0</text>
<rect class="bx" x="100" y="62" width="80" height="32"/>
<text class="s mono" x="140" y="83" text-anchor="middle">0.56</text>
<rect class="bx" x="190" y="62" width="80" height="32"/>
<text class="s mono" x="230" y="83" text-anchor="middle">0.02</text>
<rect class="bx" x="280" y="62" width="80" height="32"/>
<text class="s mono" x="320" y="83" text-anchor="middle">0.02</text>
<rect class="bxa" x="370" y="62" width="80" height="32"/>
<text class="s mono" x="410" y="83" text-anchor="middle">0.60</text>
<text class="s mono" x="88" y="123" text-anchor="end">W = 1</text>
<rect class="bx" x="100" y="102" width="80" height="32"/>
<text class="s mono" x="140" y="123" text-anchor="middle">0.14</text>
<rect class="bx" x="190" y="102" width="80" height="32"/>
<text class="s mono" x="230" y="123" text-anchor="middle">0.18</text>
<rect class="bx" x="280" y="102" width="80" height="32"/>
<text class="s mono" x="320" y="123" text-anchor="middle">0.08</text>
<rect class="bxa" x="370" y="102" width="80" height="32"/>
<text class="s mono" x="410" y="123" text-anchor="middle">0.40</text>
<text class="s mono" x="88" y="163" text-anchor="end">p(B)</text>
<rect class="bx" x="100" y="142" width="80" height="32"/>
<text class="s mono" x="140" y="163" text-anchor="middle">0.70</text>
<rect class="bx" x="190" y="142" width="80" height="32"/>
<text class="s mono" x="230" y="163" text-anchor="middle">0.20</text>
<rect class="bx" x="280" y="142" width="80" height="32"/>
<text class="s mono" x="320" y="163" text-anchor="middle">0.10</text>
<text class="s m" x="20" y="198">Rows sum to p(W); columns sum to p(B).</text>
<text class="s m" x="20" y="220">Divide a row by its sum to get p(B | W = w).</text>
</svg>
<figcaption>The joint table holds everything: marginals by summing rows or columns, conditionals by dividing a row by its sum.</figcaption>
</figure>

Now compute, in bits:

```
H(W)    = 0.971      H(B)    = 1.157
H(W, B) = 1.828
H(W | B) = 1.828 − 1.157 = 0.671
H(B | W) = 1.828 − 0.971 = 0.857
```

Checks:

- `H(W) + H(B) = 2.128 > 1.828 = H(W, B)`: the two variables are dependent, so the pair holds less uncertainty than the sum.
- `H(W) + H(B | W) = 0.971 + 0.857 = 1.828` and `H(B) + H(W | B) = 1.157 + 0.671 = 1.828`: both chain-rule orders give the same total.
- `H(W | B) < H(B | W)`: conditional entropy is not symmetric. `B` has three states and more entropy to start with, so learning `B` removes less relative uncertainty from `W` than the other way round.
- The reduction `H(W) − H(W | B) = H(B) − H(B | W) = 0.300` is the mutual information `I(W; B)`, the shared information. It is always ≥ 0.

Row by row, `H(B | W = 0) = 0.420` and `H(B | W = 1) = 1.513`; the average `0.6 × 0.420 + 0.4 × 1.513 = 0.857` is `H(B | W)`. Sunny weather makes the barometer predictable; rain makes it less so. The average hides that difference, which is why conditional entropy alone is not the whole story.

## Entropy in ML

- **Cross-entropy loss:** training a classifier or language model minimizes `H(p, q) = H(p) + KL(p ‖ q)`. Since `H(p)` is fixed by the data, minimizing cross-entropy is minimizing the KL divergence from the model `q` to the truth `p`. This is the next topic.
- **Perplexity:** `2^H` for a uniform-ish model, or `exp` of the mean negative log-likelihood in nats. It is the effective number of equally likely choices.
- **Decision trees:** information gain at a split is `H(Y) − H(Y | X) = I(Y; X)`. ID3 and C4.5 pick the feature that reduces label entropy most.
- **Exploration:** Soft Actor-Critic adds an entropy bonus to the policy objective, so the policy stays stochastic instead of collapsing to one action early.
- **Max-entropy principle (Jaynes 1957):** when you know only constraints, the least-committed distribution is the one with maximum entropy subject to them. This is why uniform and Gaussian distributions show up everywhere as defaults.

## Pitfalls

- **`0 log 0 = 0`**, not `NaN`. Skip zero-probability outcomes; they are impossible, not infinitely surprising on average.
- **Entropy is not per-outcome surprise.** A single outcome can have 6 bits of surprise while the variable has 1 bit of entropy.
- **Base matters for numbers, not for comparisons.** `1 bit = 0.693 nats`; any entropy inequality holds in every base.
- **Independence, not just zero correlation.** `H(X, Y) = H(X) + H(Y)` needs independence; uncorrelated is weaker.
- **Conditional entropy is not symmetric** and is an average over slices.
- **Differential entropy is different.** For continuous variables, `h(X) = −∫ p log p dx` can be negative (e.g. a Gaussian with `σ = 0.1` gives `½ log₂(2πe·0.01) ≈ −1.27` bits) and changes with the units of `X`. Discrete entropy is always ≥ 0 and unit-free.
- **Plug-in estimates are biased.** Estimating `H` from samples with `−Σ p̂ log p̂` underestimates it, badly when many symbols are rare. Need many samples per symbol, or a bias correction.

## Cheat sheet

```
H(X)      = −Σ p(x) log p(x)
h(p)      = −p log p − (1−p) log(1−p)
H(X, Y)   = H(X) + H(Y | X) = H(Y) + H(X | Y)
H(Y | X)  = H(X, Y) − H(X) = Σ_x p(x) H(Y | X = x)
I(X; Y)   = H(X) − H(X | Y) = H(X) + H(Y) − H(X, Y)
H(X) ≤ log |X|, equality iff uniform
H(Y | X) ≤ H(Y), equality iff independent
```

## Sources

- Shannon, "A Mathematical Theory of Communication" (1948): https://jontalle.web.engr.illinois.edu/uploads/537.F18/Papers/OLD/Shannon48.pdf
- Shannon, "Prediction and Entropy of Printed English" (1951): https://vtda.org/pubs/BSTJ/vol30-1951/articles/bstj30-1-50.pdf
- Hartley, "Transmission of Information" (1928): https://monoskop.org/images/a/a6/Hartley_Ralph_VL_1928_Transmission_of_Information.pdf
- Cover & Thomas, *Elements of Information Theory*, chapter 2: https://pages.hmc.edu/ruye/book2/ElementsofInformationTheory.pdf
- MacKay, *Information Theory, Inference, and Learning Algorithms*, chapter 2: https://www.inference.org.uk/mackay/itprnn/ps/22.40.pdf
- Jaynes, "Information Theory and Statistical Mechanics" (1957): https://bayes.wustl.edu/etj/articles/theory.1.pdf
- Quinlan, "Induction of Decision Trees" (1986): https://storm.cis.fordham.edu/~gweiss/selected-papers/quinlan86.pdf
- Jurafsky & Martin, *Speech and Language Processing*, 3rd ed.: https://web.stanford.edu/~jurafsky/slp3/
- Goodfellow, Bengio & Courville, *Deep Learning*, section 3.13: https://www.deeplearningbook.org/contents/prob.html
- Duke ECE 587 notes: https://pfister.ee.duke.edu/courses/ece587/lec2.pdf
- UIUC ECE 563 notes: https://courses.grainger.illinois.edu/ece563/fa2025/Notes3-IT2025.pdf
- NYU information theory notes: https://cs.nyu.edu/~mmb586/courses/Fall26-IT/lecture-1-entropy-and-information.pdf
- Wikipedia: https://en.wikipedia.org/wiki/Entropy_(information_theory), https://en.wikipedia.org/wiki/Binary_entropy_function, https://en.wikipedia.org/wiki/Joint_entropy, https://en.wikipedia.org/wiki/Conditional_entropy
