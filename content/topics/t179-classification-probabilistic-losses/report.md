# 179 — Classification & Probabilistic Losses

**Part:** 05 Deep Learning
**Section:** Loss Functions — What You Optimize
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A classifier does not output a class; it outputs a score, and the loss is the bridge between that score and a probability. The two workhorse losses are **binary cross-entropy** (one sigmoid, two outcomes) and **categorical cross-entropy** (one softmax, K outcomes). Both are the negative log probability the model assigned to the correct answer, both are maximum likelihood in disguise, and both decompose into an irreducible entropy term plus a KL divergence the model can actually remove. The practical danger is never the formula; it is computing `log(0)` after a sigmoid or softmax has rounded to exactly 0 or 1. The fix is to keep the raw logits and let a fused operator do the algebra. **Hinge loss** is the other family: no probabilities, just a margin, zero penalty once the correct class wins by enough.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Two paths from a logit to a loss. The separate path goes logit, sigmoid or softmax, probability, minus log of the true probability; the probability can round to exactly 0 or 1. The fused path goes logit straight into BCEWithLogits or CrossEntropy and produces the loss without ever forming a probability.">
<defs><marker id="p179a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="20">separate path: activation, then log</text>
<rect class="bx" x="10" y="36" width="88" height="36" rx="5"/><text x="54" y="59" text-anchor="middle">z (logit)</text>
<path class="ln" d="M98,54 H126" marker-end="url(#p179a)"/>
<rect class="bx" x="128" y="36" width="118" height="36" rx="5"/><text x="187" y="59" text-anchor="middle">σ / softmax</text>
<path class="ln" d="M246,54 H276" marker-end="url(#p179a)"/>
<rect class="bx" x="278" y="36" width="86" height="36" rx="5"/><text x="321" y="59" text-anchor="middle">p</text>
<path class="ln" d="M364,54 H392" marker-end="url(#p179a)"/>
<rect class="bxw" x="394" y="36" width="76" height="36" rx="5"/><text x="432" y="59" text-anchor="middle">−log p_t</text>
<text class="s wa" x="10" y="92">p can round to exactly 0 or 1 → log 0 = −∞</text>
<line class="gr" x1="10" y1="108" x2="470" y2="108"/>
<text class="h" x="10" y="132">fused path: keep the logits</text>
<rect class="bx" x="10" y="146" width="88" height="36" rx="5"/><text x="54" y="169" text-anchor="middle">z (logit)</text>
<path class="la" d="M98,164 H126" marker-end="url(#p179a)"/>
<rect class="bxo" x="128" y="146" width="238" height="36" rx="5"/><text x="247" y="169" text-anchor="middle">BCEWithLogits / CrossEntropy</text>
<path class="la" d="M366,164 H394" marker-end="url(#p179a)"/>
<rect class="bxo" x="396" y="146" width="74" height="36" rx="5"/><text x="433" y="169" text-anchor="middle">loss</text>
<text class="s m" x="10" y="202">softplus / log-sum-exp never materializes p</text>
</svg>
<figcaption>Both paths compute the same number in exact arithmetic; only the lower one never creates a 0 or a 1 that the logarithm cannot handle.</figcaption>
</figure>

## 1. Crossing into probability: logits, sigmoid, softmax

A linear layer gives a raw score `z`, called a **logit**. A logit is not a probability: it can be any real number, and only its differences matter. Two maps turn it into one.

**Binary.** The sigmoid

```text
σ(z) = 1 / (1 + e⁻ᶻ)
```

squashes one score into (0, 1). Its inverse is the log-odds:

```text
z = log(p / (1 − p))     so     p = σ(z) means z = log-odds of class 1
```

**Multiclass.** The softmax

```text
p_k = e^(z_k) / Σ_j e^(z_j)
```

turns K scores into K probabilities that sum to 1. Two properties matter later:

- **Shift invariance:** adding the same constant to every logit changes nothing, because it cancels between numerator and denominator. This is exactly why the max-shift trick works.
- **Sigmoid is softmax over two logits:** `σ(z) = softmax([z, 0])[0]`, since `eᶻ / (eᶻ + e⁰) = 1 / (1 + e⁻ᶻ)`. Binary classification is the K = 2 case wearing a one-number costume.

The logit is also where the geometry lives: the decision boundary `z = 0` is a hyperplane, and `|z|` is roughly how far from it a point sits. A loss that works on logits can use that margin directly; a loss that works on probabilities has already thrown the scale away.

## 2. Binary cross-entropy: paying for the probability you gave the truth

Take a spam classifier on three emails:

```text
Email 1:  actually spam,      model says 95% spam   → confident and correct
Email 2:  actually not spam,  model says 10% spam   → confident and correct
Email 3:  actually spam,      model says 3% spam    → confident and WRONG
```

The model's probability for what actually happened is `p_t`:

```text
Email 1: p_t = 0.95     Email 2: p_t = 0.90     Email 3: p_t = 0.03
```

A good model makes `p_t` large on every row. Maximizing a product of probabilities is numerically fragile (the product underflows), so we minimize the negative log instead:

```text
Email 1: −log(0.95) = 0.051
Email 2: −log(0.90) = 0.105
Email 3: −log(0.03) = 3.507
```

Email 3 costs about 68 times Email 1. The reason is not that it was wrong; it is that it was **confidently** wrong. A 50/50 guess on the same email would cost only 0.693.

The standard form, with `y ∈ {0, 1}` and `p` the predicted probability of class 1:

```text
BCE(y, p) = −[ y · log(p) + (1 − y) · log(1 − p) ] = −log p_t
```

Only one term is ever active: when `y = 1` we get `−log p`, when `y = 0` we get `−log(1 − p)`. That is the whole trick of probabilistic classification losses: they do not score the class, they score the probability assigned to the truth.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Curve of loss = minus log p for p from 0.02 to 1. At p 0.95 the loss is 0.05, at p 0.90 it is 0.11, and at p 0.03 it is 3.51. The curve dives to infinity as p approaches 0.">
<line class="gr" x1="60" y1="200" x2="450" y2="200"/>
<line class="gr" x1="60" y1="206" x2="60" y2="30"/>
<path class="la" d="M60.0,33.7 L68.0,63.2 L75.9,80.4 L83.9,92.7 L91.8,102.1 L99.8,109.9 L107.8,116.4 L115.7,122.1 L123.7,127.1 L131.6,131.6 L139.6,135.6 L147.6,139.3 L155.5,142.7 L163.5,145.9 L171.4,148.8 L179.4,151.6 L187.3,154.2 L195.3,156.6 L203.3,158.9 L211.2,161.1 L219.2,163.1 L227.1,165.1 L235.1,167.0 L243.1,168.8 L251.0,170.5 L259.0,172.2 L266.9,173.8 L274.9,175.4 L282.9,176.8 L290.8,178.3 L298.8,179.7 L306.7,181.0 L314.7,182.3 L322.7,183.6 L330.6,184.8 L338.6,186.0 L346.5,187.2 L354.5,188.3 L362.4,189.4 L370.4,190.5 L378.4,191.6 L386.3,192.6 L394.3,193.6 L402.2,194.6 L410.2,195.5 L418.2,196.5 L426.1,197.4 L434.1,198.3 L442.0,199.1 L450.0,200.0"/>
<circle class="fo" cx="430.1" cy="197.8" r="4.5"/><text class="s" x="430" y="189" text-anchor="middle">1</text>
<circle class="fo" cx="410.2" cy="195.5" r="4.5"/><text class="s" x="410" y="186" text-anchor="middle">2</text>
<circle class="fw" cx="64.0" cy="51.0" r="4.5"/><text class="s wa" x="76" y="55">3</text>
<text class="s m" x="60" y="220" text-anchor="middle">0</text>
<text class="s m" x="255" y="220" text-anchor="middle">0.5</text>
<text class="s m" x="450" y="220" text-anchor="middle">1</text>
<text class="s m" x="450" y="238" text-anchor="end">p given to the true answer</text>
<text class="s m" x="68" y="26">loss = −log p</text>
<text class="s m" x="52" y="115" text-anchor="end">2</text>
<text class="s m" x="52" y="33" text-anchor="end">4</text>
<text class="s" x="90" y="50">p = 0.03 → 3.51</text>
<text class="s m" x="90" y="68">confident and wrong</text>
<text class="s ok" x="250" y="238" text-anchor="middle">1, 2: 0.05 and 0.11</text>
</svg>
<figcaption>One curve covers every classifier: the loss depends only on the probability the model gave the true answer.</figcaption>
</figure>

### Why not MSE on probabilities?

MSE on `p` looks reasonable: `(p − y)²` is small when `p` is right and large when it is wrong. The problem is the **gradient through the sigmoid**, not the loss value. With `p = σ(z)`:

```text
d/dz (p − y)² / 2 = (p − y) · p · (1 − p)
d/dz BCE        = (p − y)
```

The MSE gradient carries the sigmoid derivative `p(1 − p)`, which goes to 0 exactly when the model is confidently wrong (`p → 0` with `y = 1`, or `p → 1` with `y = 0`). The worst mistakes get the weakest signal. BCE's gradient is just the error in probability space, bounded between −1 and 1, and it does not vanish at saturation. For email 3 (`p = 0.03`, `y = 1`): MSE sends `−0.028`, BCE sends `−0.97`, about 34 times more.

That is the real argument for cross-entropy on classifiers: it is the loss whose gradient is the error.

## 3. Why logarithm? The information surprise

The logarithm is not bookkeeping. Shannon's **self-information** of an outcome with probability `p` is

```text
I(p) = −log p
```

and it is forced by three reasonable requirements:

1. A certain event carries no information: `I(1) = 0`.
2. Rarer events carry more: `I` decreases as `p` grows.
3. Independent events add: if `p₁` and `p₂` are independent, `I(p₁p₂) = I(p₁) + I(p₂)`.

Because probabilities multiply but information should add, the only continuous solutions are `I(p) = −k log p`; the constant picks the unit. Base 2 gives **bits**, base e gives **nats** (1 bit = ln 2 ≈ 0.693 nats).

Consequences used everywhere:

- **Entropy** is expected surprise: `H(P) = E_{x~P}[−log P(x)] = −Σ p log p`. A fair coin has `H = ln 2`; a K-way uniform has `H = log K`. That is why an untrained 10-class classifier reports about `ln 10 ≈ 2.303`.
- **Cross-entropy** is expected surprise when the world is P but you believe Q: `H(P, Q) = E_P[−log Q(x)] = −Σ p log q`.
- **Surprise belongs to the predictor.** A model that believes an ordinary event is impossible finds that event enormously surprising, and the loss says so.
- **Source coding** gives the same quantity an operational meaning: `H(P, Q)` is the average code length when you design the code for Q but the data come from P (Shannon 1948; Cover and Thomas, chapter 5). The best possible average length is `H(P)`.

The shape also matters at the edges. `−log p` is convex, hits 0 at `p = 1`, and diverges as `p → 0`. Improving a terrible prediction is rewarded much more than polishing a good one: moving from 0.01 to 0.05 cuts the loss by 1.61 nats, while moving from 0.95 to 0.99 cuts only 0.041, about 39 times less. That is the desired asymmetry: rescuing a confident mistake matters more than fine-tuning a confident success.

### The likelihood connection

If the model says `P(y = 1 | x) = p`, the likelihood of a batch of independent labels is

```text
L = Π pᵢ^yᵢ · (1 − pᵢ)^(1−yᵢ)
```

and its negative log is exactly the sum of the BCE terms:

```text
−log L = −Σ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
```

So minimizing BCE **is** maximum likelihood estimation under a Bernoulli model. Nothing is approximate about the identity. The same holds for K classes with a categorical model: the negative log likelihood is `−Σ log p_{yᵢ}`.

## 4. Cross-entropy for classification

With K classes, a one-hot label `y` and a softmax output `p`, categorical cross-entropy is

```text
CE(y, p) = −Σ_k y_k · log p_k
```

Because `y` is one-hot, every term vanishes except the true class:

```text
CE = −log p_correct
```

Same loss as BCE, same interpretation: the price of the probability you gave the truth. A worked example with logits `z = [2.0, 1.0, 0.1]`:

```text
softmax(z) = [0.659, 0.242, 0.099]
y = 0  →  CE = −log(0.659) = 0.417
```

Written directly on logits, this is the log-sum-exp form:

```text
CE(z, y) = logsumexp(z) − z_y = log(Σ_j e^(z_j)) − z_y
```

which is the form every framework implements, for reasons in section 7.

**The gradient is the error.** For softmax plus CE:

```text
∂CE/∂z_j = p_j − y_j
```

Derivation in one line: `∂CE/∂p_k = −y_k/p_k`, `∂p_k/∂z_j = p_k(δ_kj − p_j)`, so `∂CE/∂z_j = −y_j(1 − p_j) + p_j Σ_{k≠j} y_k = p_j − y_j` because `Σ y_k = 1`. The gradient is bounded, it is zero only when the prediction is exactly right, and it points from the predicted distribution toward the label. For a one-hot label it is `p − e_y`: raise the true logit, lower the rest in proportion to their mass.

Two structural facts fall out:

- **The Hessian is `diag(p) − p pᵀ`**, positive semidefinite with a zero direction along `p`. Adding a constant to all logits leaves `p` unchanged, so it is a flat direction. That is shift invariance again.
- **The minimum is `H(P)`**, not zero, when labels are soft. With hard one-hot labels `H(P) = 0`, but with noisy or smoothed labels the loss has an irreducible floor. A model that reaches 0 has memorized, not learned.

## 5. Categorical cross-entropy and KL divergence

Cross-entropy decomposes against the true distribution:

```text
H(P, Q) = H(P) + D_KL(P ‖ Q)
```

`H(P)` is the entropy of the labels: fixed by the data, invisible to the model. `D_KL(P ‖ Q)` is the Kullback–Leibler divergence, the extra surprise from using Q when P is true. Since `H(P)` does not depend on parameters, for a fixed dataset

```text
min_θ H(P, Q_θ)  ≡  min_θ D_KL(P ‖ Q_θ)
```

The three stories are one operation:

```text
minimizing cross-entropy  =  maximizing likelihood  =  minimizing KL(P ‖ Q)
```

For one-hot labels `H(P) = 0`, so CE and KL are literally the same number.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two distributions over three classes. P is 0.7, 0.2, 0.1; Q is 0.4, 0.4, 0.2. A stacked bar splits cross-entropy into H(P), the entropy floor of 0.80, and KL divergence of 0.18, giving 0.99.">
<text class="h" x="10" y="20">three classes: P truth, Q model</text>
<text class="s m" x="18" y="52">P</text>
<rect class="bxa" x="60" y="34" width="210" height="24"/><text class="s" x="165" y="51" text-anchor="middle">0.7</text>
<rect class="bxa" x="270" y="34" width="60" height="24"/><text class="s" x="300" y="51" text-anchor="middle">0.2</text>
<rect class="bxa" x="330" y="34" width="30" height="24"/><text class="s" x="345" y="51" text-anchor="middle">0.1</text>
<text class="s m" x="18" y="88">Q</text>
<rect class="bx" x="60" y="70" width="120" height="24"/><text class="s" x="120" y="87" text-anchor="middle">0.4</text>
<rect class="bx" x="180" y="70" width="120" height="24"/><text class="s" x="240" y="87" text-anchor="middle">0.4</text>
<rect class="bx" x="300" y="70" width="60" height="24"/><text class="s" x="330" y="87" text-anchor="middle">0.2</text>
<text class="h" x="10" y="130">cross-entropy, split</text>
<rect class="bxo" x="60" y="144" width="309" height="30"/><text class="s" x="214" y="164" text-anchor="middle">H(P) = 0.80</text>
<rect class="bxw" x="369" y="144" width="71" height="30"/><text class="s" x="404" y="164" text-anchor="middle">KL 0.18</text>
<text class="s m" x="60" y="196">CE(P,Q) = H(P) + KL(P‖Q) = 0.80 + 0.18 = 0.99</text>
<text class="s m" x="60" y="218">H(P) is fixed by the data; no model can go below it.</text>
<text class="s ok" x="60" y="240">KL is what training removes: it hits 0 when Q = P.</text>
</svg>
<figcaption>Cross-entropy is the data's own entropy plus the penalty for the model being wrong, so minimizing it only moves the KL part.</figcaption>
</figure>

### Soft labels, label smoothing, distillation

When `y` is a distribution rather than a one-hot vector, CE is a full expectation and `H(P)` is no longer zero. **Label smoothing** replaces the target with

```text
y' = (1 − ε) · y + ε / K
```

and the loss becomes a mixture:

```text
CE(y', p) = (1 − ε) · CE(y, p) + ε · [ log K + KL(U ‖ p) ]
```

where `U` is uniform. So smoothing adds a KL penalty that pulls the model away from absolute certainty. It was introduced as a regularizer in Inception-v3 (Szegedy et al. 2016), improves calibration, and was later shown to hurt knowledge distillation because it destroys the fine-grained "dark knowledge" in the teacher's soft targets (Müller, Kornblith and Hinton 2019). PyTorch exposes it as `label_smoothing` on `nn.CrossEntropyLoss`.

**Knowledge distillation** uses the same machinery in the other direction: train the student against the teacher's softened distribution with a temperature `T`, typically as `KL(teacher_T ‖ student_T)` (Hinton, Vinyals and Dean 2015). The temperature controls how much of the tail is visible; the KL is what makes "match the whole distribution" a loss.

## 6. KL divergence for distributions

```text
D_KL(P ‖ Q) = Σ_x P(x) · log( P(x) / Q(x) ) = E_P[ log P − log Q ]
```

It is the expected excess surprise from believing Q when P is true, or equivalently the expected extra code length. Properties that matter:

- **Non-negative**, by Jensen or Gibbs' inequality: `D_KL ≥ 0`, with equality iff `P = Q` (almost everywhere).
- **Asymmetric**: `D_KL(P ‖ Q) ≠ D_KL(Q ‖ P)` in general. With `P = [0.6, 0.3, 0.1]` and `Q = [0.2, 0.5, 0.3]`, the two directions are 0.396 and 0.365 nats.
- **No triangle inequality**, so it is a divergence, not a distance.
- **Infinite if Q excludes something P allows**: `Q(x) = 0` where `P(x) > 0` gives `+∞`, because no finite amount of data can talk Q out of certainty.
- **Chain rule**: `KL(P(X,Y) ‖ Q(X,Y)) = KL(P(X) ‖ Q(X)) + E_P[ KL(P(Y|X) ‖ Q(Y|X)) ]`.

The asymmetry is not a bug; the two directions encode different behaviour:

- **Forward** `KL(P ‖ Q)` averages under P. Wherever P has mass, Q must have mass too, or the log ratio explodes. The optimum spreads Q to cover all of P: **mass-covering**, or mean-seeking.
- **Reverse** `KL(Q ‖ P)` averages under Q. Q is free to ignore regions where P has mass but Q does not, as long as it stays where P is also plausible. The optimum concentrates on a mode: **mode-seeking**, or zero-forcing.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two panels comparing forward and reverse KL between P, a spiky distribution 0.8, 0.1, 0.1, and Q, a flatter one 0.4, 0.3, 0.3. Forward KL is 0.33 and forces Q to cover P's peak; reverse KL is 0.38 and lets Q drop P's rare classes.">
<line class="gr" x1="240" y1="12" x2="240" y2="215"/>
<text class="h" x="10" y="20">forward KL(P‖Q) = 0.33</text>
<text class="h" x="250" y="20">reverse KL(Q‖P) = 0.38</text>
<line class="gr" x1="20" y1="140" x2="230" y2="140"/>
<rect class="bxa" x="30" y="60" width="22" height="80"/><rect class="bx" x="54" y="100" width="22" height="40"/>
<rect class="bxa" x="100" y="130" width="22" height="10"/><rect class="bx" x="124" y="110" width="22" height="30"/>
<rect class="bxa" x="170" y="130" width="22" height="10"/><rect class="bx" x="194" y="110" width="22" height="30"/>
<text class="s m" x="41" y="158" text-anchor="middle">a</text><text class="s m" x="111" y="158" text-anchor="middle">b</text><text class="s m" x="181" y="158" text-anchor="middle">c</text>
<line class="gr" x1="255" y1="140" x2="465" y2="140"/>
<rect class="bx" x="265" y="100" width="22" height="40"/><rect class="bxa" x="289" y="60" width="22" height="80"/>
<rect class="bx" x="335" y="110" width="22" height="30"/><rect class="bxa" x="359" y="130" width="22" height="10"/>
<rect class="bx" x="405" y="110" width="22" height="30"/><rect class="bxa" x="429" y="130" width="22" height="10"/>
<text class="s m" x="276" y="158" text-anchor="middle">a</text><text class="s m" x="346" y="158" text-anchor="middle">b</text><text class="s m" x="416" y="158" text-anchor="middle">c</text>
<text class="s" x="115" y="188" text-anchor="middle">Q must cover P's peak</text>
<text class="s" x="355" y="188" text-anchor="middle">Q may drop P's rare classes</text>
<text class="s m" x="115" y="212" text-anchor="middle">Q pays wherever P has mass</text>
<text class="s m" x="355" y="212" text-anchor="middle">Q pays only where Q has mass</text>
<text class="s m" x="10" y="240">accent bars = P (0.8, 0.1, 0.1); plain bars = Q (0.4, 0.3, 0.3)</text>
</svg>
<figcaption>The same two distributions, two directions: forward KL forces coverage, reverse KL permits mode dropping.</figcaption>
</figure>

Where each direction shows up:

- **Supervised CE** is forward KL with P fixed, so the distinction is invisible during training; it matters for what the optimum looks like.
- **Variational inference / VAEs** minimize `KL(q(z|x) ‖ p(z))`, the reverse direction, which is why approximate posteriors tend to be mode-seeking (Kingma and Welling 2014).
- **Knowledge distillation** usually minimizes `KL(teacher ‖ student)`, forward, so the student is pushed to cover all of the teacher's mass.
- **RLHF / policy regularization** adds `KL(π ‖ π_ref)` to keep a policy near a reference.
- **Language-model evaluation** reports CE, not KL, because the true `H(P)` of text is unknown; perplexity is `exp(CE)`.

## 7. The numerical landmine and the logits trick

`log(0) = −∞`. A sigmoid or softmax can produce exactly 0 or exactly 1 in floating point, and then the loss is infinite and the next backward pass is NaN.

Float32 has about 7 significant decimal digits. For `z = 100`:

```text
σ(100) = 1 / (1 + e⁻¹⁰⁰) = 0.9999999999999999999...
float32 rounds it to exactly 1.0
log(1 − 1.0) = log(0) = −∞
```

The symmetric case `z = −100` rounds to 0 and `log(0)` is `−∞` directly. Softmax has the same failure: if one logit is far below the rest, its exponential underflows to 0. The naive fix, clamping to `[ε, 1−ε]`, avoids the infinity but flattens the gradient near the boundary and still loses precision, because sigmoid and log were evaluated separately.

The proper fix is algebraic. For binary classification, with `p = σ(z)`:

```text
−log σ(z)      = log(1 + e⁻ᶻ)  = softplus(−z)
−log(1 − σ(z)) = log(1 + eᶻ)   = softplus(z)
```

so the whole loss is

```text
BCE(z, y) = softplus(z) − y·z = max(z, 0) − z·y + log(1 + e^(−|z|))
```

The last form never exponentiates a positive number: `e^(−|z|) ≤ 1`, so it cannot overflow, and `log1p` keeps precision when the exponential is tiny. No sigmoid is ever formed, so no 0 or 1 is ever created.

For K classes the same idea is the **log-sum-exp** trick:

```text
log_softmax(z)_k = z_k − logsumexp(z)
logsumexp(z)     = m + log( Σ_j e^(z_j − m) ),   m = max_j z_j
CE               = logsumexp(z) − z_y
```

After subtracting the max, every exponent is at most 0, so the sum is between 1 and K: no overflow, no total underflow. This is exactly why `nn.CrossEntropyLoss` takes logits and not probabilities.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Separate path: logit 100 goes through sigmoid, float32 rounds it to 1.0, log of 1 minus 1.0 is minus infinity and the loss is NaN. Fused path: the logit goes into softplus without sigmoid and gives 100.0 for label 0.">
<defs>
<marker id="p179e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="p179ew" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker>
<marker id="p179ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="10" y="20">separate: sigmoid, then log</text>
<rect class="bx" x="10" y="34" width="80" height="36" rx="5"/><text x="50" y="57" text-anchor="middle">z = 100</text>
<path class="ln" d="M90,52 H116" marker-end="url(#p179e)"/>
<rect class="bx" x="118" y="34" width="100" height="36" rx="5"/><text x="168" y="57" text-anchor="middle">sigmoid</text>
<path class="lw" d="M218,52 H244" marker-end="url(#p179ew)"/>
<rect class="bxw" x="246" y="34" width="100" height="36" rx="5"/><text class="s" x="296" y="57" text-anchor="middle">log(1 − 1.0)</text>
<path class="lw" d="M346,52 H372" marker-end="url(#p179ew)"/>
<rect class="bxw" x="374" y="34" width="96" height="36" rx="5"/><text x="422" y="57" text-anchor="middle">−∞, NaN</text>
<text class="s m" x="10" y="92">float32 rounds σ(100) to exactly 1.0</text>
<line class="gr" x1="10" y1="108" x2="470" y2="108"/>
<text class="h" x="10" y="132">fused: logits straight in</text>
<rect class="bx" x="10" y="146" width="80" height="36" rx="5"/><text x="50" y="169" text-anchor="middle">z = 100</text>
<path class="la" d="M90,164 H116" marker-end="url(#p179ea)"/>
<rect class="bxa" x="118" y="146" width="200" height="36" rx="5"/><text x="218" y="169" text-anchor="middle">softplus, no sigmoid</text>
<path class="la" d="M318,164 H344" marker-end="url(#p179ea)"/>
<rect class="bxo" x="346" y="146" width="124" height="36" rx="5"/><text x="408" y="169" text-anchor="middle">100.0 (label 0)</text>
<text class="s m" x="10" y="204">label 1 gives 0.0: huge, but finite</text>
<text class="s m" x="10" y="224">the gradient stays σ(z) − y, here 1 or 0</text>
</svg>
<figcaption>Computing the sigmoid first rounds it to exactly 1.0 and breaks the log; the fused operator never makes that 1.0.</figcaption>
</figure>

## 8. PyTorch patterns that keep you safe

The rule: **pass raw logits to the loss, never a probability.**

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 0.5, -1.0]])
y = torch.tensor([0])

ce   = F.cross_entropy(logits, y)                 # log_softmax + NLL, stable
bce  = F.binary_cross_entropy_with_logits(
           torch.tensor([100.0]), torch.tensor([0.0]))   # 100.0, no NaN
logp = F.log_softmax(logits, dim=1)               # if you need probabilities
```

The API map:

| You have | Use | Target shape |
| --- | --- | --- |
| Binary / multi-label logits | `nn.BCEWithLogitsLoss` | same shape as input, floats in [0, 1] |
| K-class logits, integer labels | `nn.CrossEntropyLoss` | `(N,)` long, values in `[0, K)` |
| K-class logits, soft labels | `nn.CrossEntropyLoss` | `(N, K)` float, rows summing to 1 |
| Log-probabilities | `nn.NLLLoss` | `(N,)` long |

Gotchas:

- **`nn.CrossEntropyLoss` is not "CE on probabilities".** It is `LogSoftmax` + `NLLLoss`. Passing `softmax(z)` is a double normalization and silently wrong. If you already have log-probabilities, use `NLLLoss` instead.
- **`nn.NLLLoss` expects log-probabilities**, not probabilities. The names are the trap.
- **`ignore_index=-100`** is the default for masked targets in both CE and NLL.
- **`reduction='mean'`** is the default. With class weights, CE's mean divides by the sum of weights of the present classes, not by the batch size (documented in the PyTorch CE docs), so the effective scale changes with the weight vector.
- **`pos_weight`** in `BCEWithLogitsLoss` multiplies only the positive term; a dataset with 100 positives and 300 negatives wants `pos_weight = 3`. `weight` in CE rescales whole classes.
- **Multi-label is not multiclass.** Use BCE with one sigmoid per label when labels are independent (a photo can be "dog" and "outdoor"); use softmax CE when they are mutually exclusive.
- **Class imbalance** can be handled with weights or with focal loss, `FL = −(1 − p_t)^γ log p_t`, which multiplies CE by a factor that goes to 0 as the example gets easy (Lin et al. 2017; γ = 2 in RetinaNet).

## 9. Hinge loss and margins

Not every classifier wants a probability. A margin classifier only wants the correct score to be larger than the others by a gap. For `y ∈ {−1, +1}` and score `z`, define the margin `m = y·z` (positive means correct). The **hinge loss** is

```text
L_hinge(m) = max(0, 1 − m)
```

- `m ≥ 1`: the point is correct with room to spare, loss 0, gradient 0.
- `0 ≤ m < 1`: correct but inside the margin, linear penalty.
- `m < 0`: wrong, penalty grows with how wrong.

The subgradient with respect to `z` is `−y` while `m < 1` and `0` once `m > 1` (any value in between at the kink). Points beyond the margin contribute nothing, which is why SVM solutions are sparse: only the **support vectors** near or across the boundary matter.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three losses against the margin m = y times z. Zero-one loss is a step at 0. Hinge is 1 minus m until m = 1 then flat at 0. Logistic loss decays smoothly and never reaches 0.">
<line class="gr" x1="50" y1="200" x2="450" y2="200"/>
<line class="gr" x1="50" y1="200" x2="50" y2="30"/>
<line class="gr dash" x1="200" y1="30" x2="200" y2="200"/>
<line class="gr dash" x1="300" y1="30" x2="300" y2="200"/>
<path class="ln dash" d="M50.0,143.3 L200.0,143.3 L200.0,200.0 L450.0,200.0"/>
<path class="la" d="M50.0,58.3 L60.0,64.0 L70.0,69.7 L80.0,75.3 L90.0,81.0 L100.0,86.7 L110.0,92.3 L120.0,98.0 L130.0,103.7 L140.0,109.3 L150.0,115.0 L160.0,120.7 L170.0,126.3 L180.0,132.0 L190.0,137.7 L200.0,143.3 L210.0,149.0 L220.0,154.7 L230.0,160.3 L240.0,166.0 L250.0,171.7 L260.0,177.3 L270.0,183.0 L280.0,188.7 L290.0,194.3 L300.0,200.0 L310.0,200.0 L320.0,200.0 L330.0,200.0 L340.0,200.0 L350.0,200.0 L360.0,200.0 L370.0,200.0 L380.0,200.0 L390.0,200.0 L400.0,200.0 L410.0,200.0 L420.0,200.0 L430.0,200.0 L440.0,200.0 L450.0,200.0"/>
<path class="lo" d="M50.0,103.6 L60.0,108.2 L70.0,112.7 L80.0,117.1 L90.0,121.4 L100.0,125.6 L110.0,129.7 L120.0,133.6 L130.0,137.5 L140.0,141.2 L150.0,144.8 L160.0,148.3 L170.0,151.6 L180.0,154.8 L190.0,157.8 L200.0,160.7 L210.0,163.5 L220.0,166.1 L230.0,168.6 L240.0,170.9 L250.0,173.1 L260.0,175.2 L270.0,177.2 L280.0,179.0 L290.0,180.7 L300.0,182.2 L310.0,183.7 L320.0,185.1 L330.0,186.3 L340.0,187.5 L350.0,188.6 L360.0,189.6 L370.0,190.5 L380.0,191.3 L390.0,192.1 L400.0,192.8 L410.0,193.5 L420.0,194.0 L430.0,194.6 L440.0,195.1 L450.0,195.5"/>
<text class="s m" x="200" y="220" text-anchor="middle">0</text>
<text class="s m" x="300" y="220" text-anchor="middle">1</text>
<text class="s m" x="50" y="220" text-anchor="middle">−1.5</text>
<text class="s m" x="450" y="220" text-anchor="middle">2.5</text>
<text class="s m" x="450" y="238" text-anchor="end">margin m = y · z</text>
<text class="s m" x="44" y="203" text-anchor="end">0</text>
<text class="s m" x="44" y="146" text-anchor="end">1</text>
<text class="s m" x="44" y="90" text-anchor="end">2</text>
<text class="s m" x="10" y="20">loss</text>
<text class="s m" x="208" y="42">boundary</text>
<text class="s m" x="308" y="42">unit margin</text>
<text class="s ac" x="320" y="70">hinge: exactly 0 past 1</text>
<text class="s ok" x="320" y="90">logistic: never 0</text>
<text class="s m" x="320" y="110">0-1: step</text>
</svg>
<figcaption>Hinge stops caring once the margin passes 1; logistic keeps a small pull forever; the 0-1 loss they both bound is discontinuous.</figcaption>
</figure>

The comparison with the probabilistic losses:

| Loss | Formula | Smooth? | Zero gradient? | Gives probabilities? |
| --- | --- | --- | --- | --- |
| 0-1 | `1[m ≤ 0]` | no | almost everywhere | no |
| Hinge | `max(0, 1 − m)` | no (kink at 1) | yes, for `m > 1` | no |
| Squared hinge | `max(0, 1 − m)²` | yes | yes, for `m > 1` | no |
| Logistic / BCE | `log(1 + e^(−m))` | yes | no (→ 0 only) | yes |

Both hinge and logistic are convex surrogates that upper-bound the 0-1 loss (logistic up to the factor `1/ln 2`), which is why they are used for classification at all: 0-1 is what we want, but it has no useful gradient.

**SVM.** The soft-margin SVM is hinge plus an L2 penalty on the weights:

```text
min_{w,b}  ½‖w‖² + C Σ_i max(0, 1 − y_i(w·x_i + b))
```

(Cortes and Vapnik 1995). The `C` sets the trade-off: large `C` fits the margin violations, small `C` widens the margin and ignores more points.

**Multiclass.** The Crammer–Singer extension for K scores is

```text
L = max(0, 1 + max_{j≠y} z_j − z_y)
```

i.e. the hinge on the gap between the true class and the strongest wrong class (Crammer and Singer 2001; PyTorch's `nn.MultiMarginLoss` is the Weston–Watkins sum variant).

**Hinge does not give calibrated probabilities.** It is not a proper scoring rule: it only constrains the margin, so a score of `+3` and `+1` both have zero loss and mean different things. If you need a probability, fit a sigmoid on top of the margin afterwards (Platt scaling).

## 10. The wider family

- **Focal loss** `FL = −(1 − p_t)^γ log p_t`: CE with a factor that down-weights easy examples, built for extreme foreground/background imbalance in detection (Lin et al. 2017).
- **Calibration**: CE is a strictly proper scoring rule, so in the infinite-data limit it rewards honest probabilities, but modern networks are systematically overconfident. Temperature scaling `p = softmax(z / T)` with a single `T` fit on validation NLL is the cheap fix (Guo et al. 2017), and ECE measures the gap between confidence and accuracy.
- **Perplexity**: `PPL = exp(CE)` is the effective number of equally likely choices a language model feels it has. Uniform over K classes gives `PPL = K`; a token CE of 3 nats gives about 20.
- **KL applications**: VAE ELBO `E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))` (Kingma and Welling 2014); distillation; RLHF regularization; mutual information `I(X;Y) = KL(P(X,Y) ‖ P(X)P(Y))`.

## The single fact

**A classification loss is the negative log probability assigned to the truth.** Cross-entropy computes it as `H(P) + KL(P‖Q)` and is identical to maximum likelihood; hinge replaces the probability with a margin. Implement it on logits with softplus/log-sum-exp, because the probability itself is where the numerics die.

## Deep reads

### Source: PyTorch documentation — BCEWithLogitsLoss, CrossEntropyLoss, NLLLoss
**URL:** https://docs.pytorch.org/docs/2.16/generated/torch.nn.BCEWithLogitsLoss.html · .../torch.nn.CrossEntropyLoss.html · .../torch.nn.NLLLoss.html
- BCEWithLogitsLoss "combines a Sigmoid layer and the BCELoss in one single class. This version is more numerically stable than using a plain Sigmoid followed by a BCELoss as, by combining the operations into one layer, we take advantage of the log-sum-exp trick for numerical stability."
- CrossEntropyLoss "computes the cross entropy loss between input logits and target"; the input is "expected to contain the unnormalized logits for each class". With class indices it is "equivalent to applying LogSoftmax on an input, followed by NLLLoss".
- CrossEntropyLoss accepts either class indices or class probabilities as target; the probability form enables "blended labels, label smoothing, etc." and PyTorch warns that it does not validate that targets are valid distributions.
- NLLLoss input "is expected to contain log-probabilities of each class"; targets are class indices in `[0, C−1]`; `ignore_index` defaults to −100.
- `label_smoothing` "specifies the amount of smoothing ... The targets become a mixture of the original ground truth and a uniform distribution".

### Source: TensorFlow documentation — tf.nn.sigmoid_cross_entropy_with_logits
**URL:** https://www.tensorflow.org/api_docs/python/tf/nn/sigmoid_cross_entropy_with_logits
- The loss is `x − x·z + log(1 + exp(−x))` for logits `x` and labels `z`.
- "For x < 0, to avoid overflow in exp(−x), we reformulate the above" and the implementation "uses this equivalent formulation: `max(x, 0) − x·z + log(1 + exp(−abs(x)))`".
- "sigmoid(x) = softmax([x, 0])[0]" and the function works for soft binary labels as well as hard ones.

### Source: Dive into Deep Learning — Information Theory and Divergences
**URL:** https://d2l.ai/chapter_mdl-information-theory/mdl-information-theory.html
- Self-information `I(x) = −log p(x)` is forced by three properties: certainty carries zero information, rarer events carry more, and independent events add (`I(p₁p₂) = I(p₁) + I(p₂)`); "the only decreasing functions satisfying this identity are positive multiples of −log p".
- Entropy is expected self-information, `H(X) = −E_{x~P}[log p(x)]`.
- KL divergence "is the average extra surprisal incurred by someone who believes Q when outcomes are actually drawn from P"; in general `D_KL(P‖Q) ≠ D_KL(Q‖P)`.
- Gibbs' inequality gives `D_KL(P‖Q) ≥ 0`, hence cross-entropy is minimized at `H(P)`, and the KL is the part of the loss a model can remove.
- The classification loss section notes the irreducible loss, proper scoring rules, label smoothing and distillation as the same information-theoretic object.

### Source: Wikipedia — Cross-entropy, Kullback–Leibler divergence, Hinge loss
**URL:** https://en.wikipedia.org/wiki/Cross-entropy · https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence · https://en.wikipedia.org/wiki/Hinge_loss
- Cross-entropy `H(p,q) = −E_p[log q] = H(p) + D_KL(p‖q)`, and minimizing it is equivalent to maximizing likelihood.
- KL divergence is non-negative (Gibbs' inequality), asymmetric, and not a metric; it is the expected extra message length when coding with Q instead of P.
- Hinge loss `ℓ(y) = max(0, 1 − t·y)` for `t = ±1`; it is convex but not differentiable; "hinge loss is not a proper scoring rule"; Crammer and Singer defined the multiclass version `max(0, 1 + max_{y≠t} w_y·x − w_t·x)`.

### Source: Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press, 2016), chapter 5
**URL:** https://www.deeplearningbook.org/contents/ml.html
- Maximum likelihood as the "principle of maximum likelihood" and the equivalence between minimizing the negative log-likelihood and minimizing cross-entropy.
- The KL divergence is the extra cost of encoding with the wrong distribution; it is non-negative and zero only when the distributions match.
- The book's loss-function discussion frames the loss as a design choice tied to the assumed noise model, the same point the MSE/BCE comparison makes for probabilities.

## Source list

1. Shannon, C. E. (1948). *A Mathematical Theory of Communication.* Bell System Technical Journal 27(3):379–423. https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf
2. Cover, T. M. and Thomas, J. A. (2006). *Elements of Information Theory*, 2nd ed. Wiley. Chapters 2 (entropy, KL) and 5 (source coding).
3. Kullback, S. and Leibler, R. A. (1951). *On Information and Sufficiency.* Annals of Mathematical Statistics 22(1):79–86.
4. Good, I. J. (1952). *Rational Decisions.* Journal of the Royal Statistical Society B 14(1):107–114. (Log score.)
5. Goodfellow, I., Bengio, Y. and Courville, A. (2016). *Deep Learning.* MIT Press. §5.5 (maximum likelihood), §3.13 (KL divergence). https://www.deeplearningbook.org
6. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning.* Springer. §4.3.4 (cross-entropy for logistic regression).
7. MacKay, D. J. C. (2003). *Information Theory, Inference, and Learning Algorithms.* Cambridge University Press. https://www.inference.org.uk/itprnn/book.pdf
8. Cortes, C. and Vapnik, V. (1995). *Support-vector networks.* Machine Learning 20(3):273–297.
9. Crammer, K. and Singer, Y. (2001). *On the algorithmic implementation of multiclass kernel-based vector machines.* JMLR 2:265–292.
10. Gneiting, T. and Raftery, A. E. (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA 102(477):359–378.
11. Lin, T.-Y., Goyal, P., Girshick, R., He, K. and Dollár, P. (2017). *Focal Loss for Dense Object Detection.* ICCV. https://arxiv.org/abs/1708.02002
12. Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J. and Wojna, Z. (2016). *Rethinking the Inception Architecture for Computer Vision.* CVPR. https://arxiv.org/abs/1512.00567 (label smoothing)
13. Müller, R., Kornblith, S. and Hinton, G. (2019). *When Does Label Smoothing Help?* NeurIPS. https://arxiv.org/abs/1906.02629
14. Hinton, G., Vinyals, O. and Dean, J. (2015). *Distilling the Knowledge in a Neural Network.* https://arxiv.org/abs/1503.02531
15. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML. https://arxiv.org/abs/1706.04599
16. Kingma, D. P. and Welling, M. (2014). *Auto-Encoding Variational Bayes.* ICLR. https://arxiv.org/abs/1312.6114
17. Rosasco, L., De Vito, E., Caponnetto, A., Piana, M. and Verri, A. (2004). *Are Loss Functions All the Same?* Neural Computation 16(5):1063–1076.
18. PyTorch documentation: BCEWithLogitsLoss, CrossEntropyLoss, NLLLoss. https://docs.pytorch.org/docs/stable/nn.html#loss-functions
19. TensorFlow documentation: tf.nn.sigmoid_cross_entropy_with_logits. https://www.tensorflow.org/api_docs/python/tf/nn/sigmoid_cross_entropy_with_logits
20. Dive into Deep Learning, *Information Theory and Divergences.* https://d2l.ai/chapter_mdl-information-theory/mdl-information-theory.html
