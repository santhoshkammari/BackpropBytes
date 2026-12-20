# 172 — The Perceptron: A Neuron That Learns

**Part:** 05 Deep Learning > From Neuron to Multilayer Perceptron
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The perceptron is one artificial neuron with a **learning rule**: it changes its own weights whenever it predicts the wrong label. The task title is "The Perceptron — A Neuron That Learns", and this item is about exactly that half of the story: the update rule, the **perceptron convergence theorem** that says the rule finishes if the data is linearly separable, and what happens when it is not. The model itself (weighted sum + threshold) is item 171; the XOR wall that ended the first hype cycle is item 173.

The interesting claim is not "a neuron can draw a line" but "a neuron can *find* the line from examples, with a guarantee". Rosenblatt's 1958 paper introduced the model and the learning rule [Rosenblatt 1958]; the clean margin proof is Novikoff's [Novikoff 1962], with an independent convergence result by Block [Block 1962]. Minsky and Papert later showed the limits of one layer [Minsky & Papert 1969].

## The model: one neuron, one line

For an input `x ∈ R^d`, weights `w ∈ R^d` and bias `b`:

```
ŷ = sign(w·x + b)          # +1 or −1
```

Folding the bias in as an extra weight `w₀ = b` with a constant input `x₀ = 1` gives the shorter form `ŷ = sign(w·x)`. The decision boundary `w·x + b = 0` is a hyperplane: a point in 1-D, a line in 2-D, a plane in 3-D. The vector `w` is perpendicular to it and points toward the positive side.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="One neuron: inputs x1, x2, x3 and a bias enter weighted lines into a sum box, the sum goes through a step function to the output y-hat, and a dashed arrow back says that on a mistake the weights change by eta times the label times the input.">
<defs><marker id="r172a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r172b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One neuron, one learning rule</text>
<circle class="bx" cx="42" cy="60" r="13"/><text class="mono" x="42" y="65" text-anchor="middle">x₁</text>
<circle class="bx" cx="42" cy="95" r="13"/><text class="mono" x="42" y="100" text-anchor="middle">x₂</text>
<circle class="bx" cx="42" cy="130" r="13"/><text class="mono" x="42" y="135" text-anchor="middle">x₃</text>
<circle class="bx" cx="42" cy="165" r="13"/><text class="mono" x="42" y="170" text-anchor="middle">1</text>
<path class="ln" d="M55,60 L178,95" marker-end="url(#r172a)"/>
<path class="ln" d="M55,95 L178,110" marker-end="url(#r172a)"/>
<path class="ln" d="M55,130 L178,125" marker-end="url(#r172a)"/>
<path class="ln" d="M55,165 L178,140" marker-end="url(#r172a)"/>
<text class="s mono ac" x="117" y="70" text-anchor="middle">w₁</text>
<text class="s mono ac" x="117" y="96" text-anchor="middle">w₂</text>
<text class="s mono ac" x="117" y="121" text-anchor="middle">w₃</text>
<text class="s mono ac" x="117" y="146" text-anchor="middle">b</text>
<rect class="bxa" x="180" y="70" width="120" height="110" rx="6"/>
<text class="s m" x="240" y="100" text-anchor="middle">sum</text>
<text class="s mono" x="240" y="125" text-anchor="middle">z = Σ wᵢxᵢ + b</text>
<path class="ln" d="M300,125 H328" marker-end="url(#r172a)"/>
<rect class="bx" x="330" y="100" width="64" height="50" rx="6"/>
<text class="mono" x="362" y="120" text-anchor="middle">h(z)</text>
<text class="s m" x="362" y="138" text-anchor="middle">step</text>
<path class="ln" d="M394,125 H419" marker-end="url(#r172a)"/>
<circle class="bxo" cx="435" cy="125" r="14"/><text class="mono" x="435" y="130" text-anchor="middle">ŷ</text>
<path class="lw dash" d="M435,139 V196 H240 V182" marker-end="url(#r172b)"/>
<text class="s wa" x="337" y="214" text-anchor="middle">if ŷ ≠ y: w ← w + η y x</text>
</svg>
<figcaption>The perceptron is one neuron with a feedback rule: on a mistake, the weights move by η times the label times the input.</figcaption>
</figure>

## The learning rule

Rosenblatt's rule is one line. For an example `(x, y)` with `y ∈ {−1, +1}`:

```
if ŷ ≠ y:
    w ← w + η y x          # and b ← b + η y
# otherwise: do nothing
```

`η > 0` is the **learning rate**. Two ways to read it:

- **Geometric.** `y x` is the example `x` flipped to the positive side. Adding it to `w` rotates and stretches `w` toward the region where the example would be classified correctly. The boundary, being perpendicular to `w`, turns toward the misclassified point.
- **Algebraic.** For the example just seen, the score strictly improves:
  `y(w′·x) = y(w·x) + η y²(x·x) = y(w·x) + η||x||²`.
  So the update buys exactly `η||x||²` on that example. It can hurt other examples at the same time; the convergence proof is what shows the good effects win when a separator exists.

`η` only scales `w` (and `b`): with `η = 10` all weights are 10 times larger and the boundary is unchanged. That is why the mistake bound below does not contain `η`.

## Worked example: the AND gate

AND on `{(0,0), (0,1), (1,0), (1,1)}` with labels `(−1,−1,−1,+1)`, `w = 0`, `b = 0`, `η = 0.1`, prediction `+1 if w·x + b ≥ 0 else −1` (the code in the course book, `content/book/ch07/01-neural-network-basics.md`):

| epoch | mistakes | w after the epoch | b after the epoch |
|---|---|---|---|
| 1 | 2 | (0.1, 0.1) | 0.0 |
| 2 | 3 | (0.2, 0.1) | −0.1 |
| 3 | 3 | (0.2, 0.1) | −0.2 |
| 4 | 0 (printed) | (0.2, 0.1) | −0.2 |

The printed run stops at epoch 4, but that last epoch is a **floating-point accident**. After epoch 3, the point `(1,0)` has score `0.2·1 + 0.1·0 − 0.2 = 0` exactly. Under the `≥ 0` rule a zero score predicts `+1`, which is wrong for `(1,0)` (label `−1`). In the actual run the accumulated bias was `−0.20000000000000004`, so the score was `−2.8·10⁻¹⁷ < 0` and the point passed. Rerunning the same code with exact fractions takes **6 epochs** and ends at `w = (0.2, 0.1)`, `b = −0.3`. Tie-breaking at zero is a real choice: `≥ 0` and `> 0` give different mistake counts on points that land exactly on the boundary.

How good is the bound on this problem? Take `w* = (1,1,−1.5)/√4.25` (bias folded in). Then `R = √2` and `γ = 0.5/√4.25 ≈ 0.2425`, so `(R/γ)² ≈ 34`. The run above made 8 mistakes. The bound is worst-case, not a forecast.

## The convergence theorem

**Theorem (perceptron convergence, Novikoff 1962).** Let `(x₁,y₁), …, (x_T,y_T)` be examples with `y_t ∈ {−1,+1}` and `||x_t|| ≤ R`. Suppose there is a unit vector `w*` and a margin `γ > 0` with

```
y_t (w*·x_t) ≥ γ        for every t.
```

Then for any learning rate `η > 0` and any order of the examples, the perceptron starting at `w₀ = 0` makes at most

```
M ≤ (R/γ)²
```

mistakes (and therefore at most that many weight updates).

Different sources write the same statement with different letters: `(R/γ)²` with `R` the radius and `γ` the geometric margin [Wikipedia, Perceptron]; `r²/ρ²` with `ρ` the *normalized* margin `min y(v·x)/||v||` [Mohri & Rostamizadeh 2013, Theorem 1]; `1/γ²` when the inputs are normalized to `||x|| ≤ 1`. The convention matters: `γ` must be measured against a **unit** `w*`, or divided by `||w*||`. The bound is dimension-free: `d` does not appear.

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="A separating line w-star dot x equals zero. Filled points y equals plus one sit above it, hollow points y equals minus one below it. The shortest distance from a point to the line is the margin gamma, and w-star is a unit arrow perpendicular to the line.">
<defs><marker id="r172c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Margin: the closest point sets γ</text>
<path class="ln" d="M60,90 L400,190"/>
<text class="s m" x="318" y="152" text-anchor="middle">w*·x = 0</text>
<path class="la" d="M180,125 L204,44" marker-end="url(#r172c)"/>
<text class="s ac" x="212" y="42">w*</text>
<circle class="fa" cx="110" cy="60" r="7"/>
<circle class="fa" cx="230" cy="80" r="7"/>
<circle class="fa" cx="360" cy="130" r="7"/>
<circle class="bx" cx="90" cy="150" r="7"/>
<circle class="bx" cx="140" cy="160" r="7"/>
<circle class="bx" cx="330" cy="200" r="7"/>
<path class="lw dash" d="M230,80 L213.8,135.2"/>
<text class="s wa" x="238" y="112">γ</text>
<circle class="fa" cx="40" cy="230" r="6"/><text class="s" x="52" y="234">y = +1</text>
<circle class="bx" cx="140" cy="230" r="6"/><text class="s" x="152" y="234">y = −1</text>
<text class="s m" x="250" y="234">distance = γ when ||w*|| = 1</text>
</svg>
<figcaption>The margin γ is the closest distance from a sample to the separator; w* points across the line and has length 1.</figcaption>
</figure>

## The proof (Novikoff)

The proof compares two ways to measure `||w||` after `M` mistakes: from below using the unknown separator, and from above using the data radius.

**Lower bound: progress along `w*`.** Only mistakes change `w`. On each mistake `w ← w + η y_t x_t`, so

```
w*·w_{t+1} = w*·w_t + η y_t (w*·x_t)
           ≥ w*·w_t + η γ.
```

Starting from `w₀ = 0`, after `M` mistakes: `w*·w ≥ M η γ`. Since `||w*|| = 1`, Cauchy–Schwarz gives

```
||w|| ≥ w*·w ≥ M η γ.                                   (1)
```

**Upper bound: the norm grows slowly.** On a mistake, `y_t (w_t·x_t) ≤ 0`, so

```
||w_{t+1}||² = ||w_t + η y_t x_t||²
             = ||w_t||² + 2η y_t (w_t·x_t)
               + η² ||x_t||²
             ≤ ||w_t||² + η² R².
```

After `M` mistakes: `||w||² ≤ M η² R²`, that is

```
||w|| ≤ η R √M.                                        (2)
```

**Combine.** Put (1) and (2) together:

```
M η γ ≤ ||w|| ≤ η R √M
=>  M γ ≤ R √M
=>  √M ≤ R/γ
=>  M ≤ (R/γ)².
```

`η` cancels in the last step, which is why the learning rate does not matter, and nothing in the argument used the order of the examples, which is why the sampling order does not matter either. The proof assumes `w₀ = 0`; a nonzero starting vector only adds an extra term that grows with `||w₀||`.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two bounds on the weight norm after M mistakes. The straight line M gamma grows with every mistake; the curve R root M grows more slowly. They cross at M equals R over gamma squared, after which the lower bound would exceed the upper bound, so that many mistakes are impossible.">
<text class="h" x="20" y="22">Two bounds must agree</text>
<path class="ln" d="M70,240 H430"/>
<path class="ln" d="M70,240 V60"/>
<text class="s m" x="436" y="245" text-anchor="end">M</text>
<text class="s m" x="62" y="66" text-anchor="end">||w||</text>
<path class="la" d="M70,240 L330,140"/>
<path class="lw" d="M330,140 L400,113"/>
<text class="s ac" x="196" y="168">Mγ</text>
<polyline class="lo" points="70,240.0 85,216.0 100,206.0 115,198.4 130,192.0 145,186.3 160,181.2 175,176.5 190,172.1 205,167.9 220,164.0 235,160.3 250,156.8 265,153.4 280,150.1 295,147.0 310,143.9 325,141.0 340,138.1 355,135.3 370,132.6 385,129.9 400,127.3"/>
<text class="s ok" x="140" y="164">R√M</text>
<path class="gr dash" d="M330,140 V240"/>
<text class="s m" x="330" y="262" text-anchor="middle">(R/γ)²</text>
<circle class="fa" cx="330" cy="140" r="4"/>
<text class="s wa" x="345" y="100">no M can pass this</text>
</svg>
<figcaption>Below the crossing both bounds can hold; past it the lower bound Mγ is larger than the upper bound R√M, so the perceptron cannot make that many mistakes.</figcaption>
</figure>

## Reading the bound

- **Dimension-free.** `d` is absent: 2 features or 2 million features give the same guarantee for the same `R` and `γ`. That is the perceptron's real strength and the reason the kernel trick works.
- **Scale-free.** Scaling every input by `c` scales `R` by `c` and `γ` by `c`, so `R/γ` is unchanged. You can normalize inputs freely.
- **Margin is everything.** With `R = 1`: `γ = 0.5` → 4 mistakes, `γ = 0.1` → 100, `γ = 0.01` → 10,000. A thin margin means a long training run.
- **Worst case, not a forecast.** The bound must hold for the hardest separable data, so it is usually loose on easy data (AND: bound ≈ 34, actual 8). The actual count depends on the order and on `w₀`.
- **It does not say which separator.** The perceptron stops at the *first* separator it reaches, which may be a poor one: many separators can fit the same data [Wikipedia, Perceptron]. Finding the max-margin one is a different algorithm (the SVM).
- **γ is unknown.** You cannot compute the bound from the data alone: `γ` depends on the best separator, which is what you are looking for.
- **Runtime consequence.** At most `M` updates, so if you cycle through the data, at most `M + 1` passes are needed. Each pass costs `O(nd)`, so training is `O(nd · (R/γ)²)` in the worst case.

## Non-separable data: no convergence, but bounded weights

If the data is not linearly separable, the margin is at most zero for every `w*` and the theorem says nothing: the algorithm never stops making mistakes. But it does not blow up either.

**Perceptron cycling theorem** [Block & Levin 1970]. If the data set is finite, there is a constant `M` such that for every starting vector `w₀`,

```
||w_t|| ≤ ||w₀|| + M      for all t.
```

This was first proved by Efron [Efron 1964] and published by Block and Levin. Because the weights stay in a bounded region and are built from integer combinations of finitely many vectors, they take only finitely many values, so the sequence eventually repeats: the algorithm **cycles** instead of converging.

<figure class="dg">
<svg viewBox="0 0 460 240" role="img" aria-label="A dashed circle is the ball of radius M around w zero. A wandering arrow path stays inside it. On non-separable data the weight vector never escapes, so the algorithm never converges.">
<defs><marker id="r172g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Non-separable: weights stay bounded</text>
<circle class="gr dash" cx="200" cy="130" r="90"/>
<polyline class="la" points="200,130 250,90 285,130 260,180 210,170 170,120 220,60 270,90" marker-end="url(#r172g)"/>
<circle class="fa" cx="200" cy="130" r="4"/>
<text class="s m" x="208" y="146">w₀</text>
<text class="s m" x="300" y="130">all w_t stay in this ball</text>
<text class="mono" x="230" y="226" text-anchor="middle">||w_t|| ≤ ||w₀|| + M</text>
</svg>
<figcaption>With no separating line the perceptron keeps updating, but the weight vector is trapped in a bounded ball: it cycles instead of converging.</figcaption>
</figure>

## The update in vector form

<figure class="dg">
<svg viewBox="0 0 460 240" role="img" aria-label="Vector picture of one update: w is an arrow from the origin, the misclassified example scaled by eta is added at its tip, and the new weight w prime equals w plus eta x is the diagonal of the parallelogram.">
<defs><marker id="r172d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r172e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="r172f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A mistake adds ηx to w</text>
<path class="la" d="M70,180 L190,140" marker-end="url(#r172d)"/>
<path class="lw" d="M190,140 L290,180" marker-end="url(#r172e)"/>
<path class="lw dash" d="M70,180 L170,220" marker-end="url(#r172e)"/>
<path class="la dash" d="M170,220 L290,180"/>
<path class="lo" d="M70,180 L290,180" marker-end="url(#r172f)"/>
<text class="s ac" x="122" y="152">w</text>
<text class="s wa" x="246" y="152">ηx</text>
<text class="s wa" x="112" y="214">ηx</text>
<text class="s ok" x="180" y="203">w′ = w + ηx</text>
<text class="s m" x="20" y="232">x = misclassified example, y = +1</text>
</svg>
<figcaption>On a mistake the example (scaled by η) is added to w; the new boundary is perpendicular to the new w.</figcaption>
</figure>

## Variants that patch the weaknesses

The plain perceptron has three practical problems: it does not converge on non-separable data, it returns whatever separator it hits first, and it has no notion of confidence. The standard fixes:

- **Pocket algorithm** [Gallant 1990]: keep the best weight vector seen so far "in your pocket", judged by the number of consecutive correct classifications, and return it at the end. It works on non-separable data (it returns a low-error classifier) but has no guarantee of finding the optimum in a given time.
- **Voted perceptron** [Freund & Schapire 1999]: store every weight vector produced by a mistake, weight each by how many rounds it survived, and predict by weighted majority vote. This is a leave-one-out-style conversion of the online algorithm into a batch one, with margin-based generalization bounds.
- **Averaged perceptron** [Collins 2002]: return the average of all weight vectors seen during training instead of the last one. It is one extra accumulator, usually generalizes better, and became the default in NLP.
- **Multiclass / structured perceptron** [Collins 2002]: with features `f(x,y)`, predict `argmax_y w·f(x,y)` and update `w ← w + f(x,y) − f(x,ŷ)`. The binary rule is the special case `f(x,y) = y x`. This is what made the perceptron the workhorse of tagging and parsing.
- **Kernel perceptron** [Aizerman et al. 1964]: keep the updates as `w = Σ α_i y_i x_i` and replace every dot product with `K(x_i,x_j)`. The mistake bound becomes `(R_K/γ_K)²` with the radius and margin measured in feature space.

## History and the XOR wall

| year | event |
|---|---|
| 1943 | McCulloch & Pitts: the artificial neuron as a threshold unit |
| 1957 | Rosenblatt simulates the perceptron on an IBM 704 (Report 85-460-1) |
| 1958 | Rosenblatt, *The perceptron: a probabilistic model for information storage and organization in the brain*, Psychological Review 65(6):386–408 |
| 1959–60 | Mark I Perceptron hardware built; first public demonstration 23 June 1960 |
| 1962 | Rosenblatt, *Principles of Neurodynamics*; Novikoff's convergence proof; Block's convergence result |
| 1964 | Efron: bounded weights in the non-separable case |
| 1969 | Minsky & Papert, *Perceptrons*: single-layer limits (XOR), first AI winter |
| 1970 | Block & Levin publish the cycling theorem |
| 1986 | Rumelhart, Hinton & Williams: backpropagation, multilayer networks become trainable |
| 1990 | Gallant: pocket algorithm |
| 1999 | Freund & Schapire: voted perceptron |
| 2002 | Collins: averaged and structured perceptron |

The Minsky–Papert point is narrower than the folklore: they proved that a single-layer perceptron cannot compute XOR (or parity, or connectedness), and they were well aware that multilayer networks can [Wikipedia, Perceptrons (book)]. The book still had a huge effect on funding and interest. The fix is one hidden layer: two neurons draw two lines, and an output neuron combines them (item 173).

## The single fact

**The perceptron learns by adding the misclassified example to its weights, and the convergence theorem says that if a unit vector `w*` separates the data with margin `γ` while every input has norm at most `R`, then it makes at most `(R/γ)²` mistakes, whatever the learning rate and whatever the order.** The proof is two estimates of `||w||` after `M` mistakes: at least `Mγ` because each mistake advances by `γ` along `w*`, and at most `R√M` because each mistake adds at most `R²` to `||w||²`. Cauchy–Schwarz forces `Mγ ≤ R√M`. When the data is not separable, `γ = 0`, the bound is empty, and the weights merely cycle in a bounded ball.

## Sources

- Wikipedia, *Perceptron* — https://en.wikipedia.org/wiki/Perceptron (model, history, convergence theorem, cycling theorem)
- M. Mohri & A. Rostamizadeh, *Perceptron Mistake Bounds*, arXiv:1305.0208, 2013 — https://arxiv.org/abs/1305.0208 (Novikoff's theorem `r²/ρ²`, proof, non-separable bounds)
- Y. Freund & R. Schapire, *Large Margin Classification Using the Perceptron Algorithm*, Machine Learning 37(3):277–296, 1999 — https://cseweb.ucsd.edu/~yfreund/papers/LargeMarginsUsingPerceptron.pdf
- F. Rosenblatt, *The perceptron: a probabilistic model for information storage and organization in the brain*, Psychological Review 65(6):386–408, 1958 — doi:10.1037/h0042519
- F. Rosenblatt, *Principles of Neurodynamics*, Spartan Books, 1962
- A. B. J. Novikoff, *On convergence proofs on perceptrons*, Symposium on the Mathematical Theory of Automata 12:615–622, 1962
- H. D. Block, *The perceptron: a model for brain functioning. I*, Reviews of Modern Physics 34(1):123–135, 1962
- M. Minsky & S. Papert, *Perceptrons*, MIT Press, 1969
- H. D. Block & S. A. Levin, *On the boundedness of an iterative procedure for solving a system of linear inequalities*, Proc. AMS 26(2):229–235, 1970
- B. Efron, *The perceptron correction procedure in nonseparable situations*, Rome Air Development Center Tech. Doc. Rept., 1964
- S. I. Gallant, *Perceptron-based learning algorithms*, IEEE Transactions on Neural Networks 1(2):179–191, 1990
- M. Collins, *Discriminative training methods for hidden Markov models: theory and experiments with perceptron algorithms*, EMNLP 2002 — https://www.aclweb.org/anthology/W02-1001
- M. A. Aizerman, E. M. Braverman & L. I. Rozonoer, *Theoretical foundations of the potential function method in pattern recognition learning*, Automation and Remote Control 25:821–837, 1964
- scikit-learn, `Perceptron` — https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Perceptron.html
- Course book: `content/book/ch07/01-neural-network-basics.md` (the perceptron and XOR sections)

## What is still missing

- A **hand trace** of the AND example update by update (the table above is per epoch).
- The **voted perceptron's** actual margin bound, read line by line from the paper (only its idea is covered here).
- **Kernel perceptron** in detail: it belongs with the kernel item.
- **Multiclass** perceptron: the structured version deserves its own run on a small tagging task.

## Next targets

- Item 173: The XOR Wall.
- Item 174: Stacking Layers — The Multilayer Perceptron.
- Item 175: The Universal Approximation Theorem.
