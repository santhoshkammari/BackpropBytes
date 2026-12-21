# 180 — Representation losses

**Part:** 05 Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** primary papers -> derive the formulas -> numeric checks -> diagrams

## What we are looking at

Every loss so far in this section compares one prediction with one label. MSE compares a number, cross-entropy compares a distribution. A **representation loss** does something different: it compares **items with each other**. What is being learned is a space. An encoder `f(x)` maps inputs to vectors, and the loss says which vectors should be near each other and which should be far apart. The supervision is a relationship (same/different), a ranking (A is closer to P than to N), or a position (the 90th percentile), not a single target value.

Two branches belong here:

1. **Metric and embedding losses** - contrastive, triplet, InfoNCE, and their descendants (NT-Xent, SupCon, ArcFace).
2. **Asymmetric regression** - quantile (pinball) loss, where the model represents a conditional quantile instead of a conditional mean.

They share a consequence: the loss defines the **geometry** of the output space. Changing the margin or the temperature changes the shape of the space, not just the speed of training.

## Why label matching is not enough

Suppose you train a classifier on 1,000 classes. It reaches 95% accuracy. Now you use its penultimate layer as an embedding for retrieval: find the 10 nearest neighbours of a query. The classifier can be accurate and the embedding still useless, because accuracy only requires each class to sit on the right side of a boundary. It says nothing about which classes are close, or whether one class is split into five islands.

Retrieval, verification, face matching, clustering, deduplication and cross-modal search all use the embedding directly. The evaluation is a ranking: are the right items in the top k? So the training loss should be a ranking loss too. That is the whole idea behind contrastive and triplet losses: put the loss on **distances**, not on class scores.

## Contrastive loss - pairs with a margin

Hadsell, Chopra and LeCun (2006) introduced this in DrLIM for non-linear dimensionality reduction. A siamese encoder processes a pair `(X₁, X₂)`, producing `G(X₁)`, `G(X₂)`, and we take the Euclidean distance `D = ‖G(X₁) − G(X₂)‖₂`. Each pair carries a binary label `Y`: `Y = 0` when the pair is similar, `Y = 1` when it is dissimilar. The loss is

```text
L = (1 − Y) · ½D²  +  Y · ½ · max(0, m − D)²
```

with margin `m > 0`. Read it as two different springs:

- **Similar pair** (`Y = 0`): `½D²`. The farther apart, the bigger the loss and the pull. Gradient with respect to `D` is `D`, so it never stops pulling until `D = 0`.
- **Dissimilar pair** (`Y = 1`): `½(m − D)²` while `D < m`. The push is largest at `D = 0` (equal to `m`) and fades to zero at `D = m`. Beyond the margin the pair costs nothing.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Contrastive loss against pair distance D with margin m = 2. Similar pairs follow one half D squared, so the pull grows with distance. Dissimilar pairs follow one half (m minus D) squared, so the push is strongest at D = 0 and disappears at D = m.">
<text class="h" x="10" y="20">contrastive loss against distance D</text>
<line class="gr" x1="60" y1="190" x2="440" y2="190"/>
<line class="gr" x1="60" y1="196" x2="60" y2="30"/>
<path class="la" d="M60.0,190.0 L72.3,189.7 L84.7,188.7 L97.0,187.1 L109.3,184.9 L121.7,182.0 L134.0,178.5 L146.3,174.3 L158.7,169.5 L171.0,164.1 L183.3,158.0 L195.7,151.3 L208.0,143.9 L220.3,135.9 L232.7,127.3 L245.0,118.0 L257.3,108.1 L269.7,97.5 L282.0,86.3 L294.3,74.5 L306.7,62.0 L319.0,48.9 L331.3,35.1"/>
<path class="lw" d="M60.0,62.0 L72.3,74.5 L84.7,86.3 L97.0,97.5 L109.3,108.1 L121.7,118.0 L134.0,127.3 L146.3,135.9 L158.7,143.9 L171.0,151.3 L183.3,158.0 L195.7,164.1 L208.0,169.5 L220.3,174.3 L232.7,178.5 L245.0,182.0 L257.3,184.9 L269.7,187.1 L282.0,188.7 L294.3,189.7 L306.7,190.0 L319.0,190.0 L331.3,190.0 L343.7,190.0 L356.0,190.0 L368.3,190.0 L380.7,190.0 L393.0,190.0 L405.3,190.0 L417.7,190.0 L430.0,190.0"/>
<line class="gr dash" x1="306.7" y1="190" x2="306.7" y2="55"/>
<text class="s m" x="306.7" y="208" text-anchor="middle">margin m = 2</text>
<text class="s ac" x="345" y="48">same: ½D²</text>
<text class="s wa" x="66" y="50">different: ½(m−D)²</text>
<text class="s m" x="430" y="208" text-anchor="end">distance D</text>
<text class="s m" x="66" y="38">loss</text>
<text class="s mono" x="10" y="234">same: dL/dD = D        different: dL/dD = −(m−D), zero at m</text>
</svg>
<figcaption>Similar pairs are pulled harder the farther they are; dissimilar pairs are pushed only while they sit inside the margin.</figcaption>
</figure>

The spring picture is exact. Hadsell et al. call the similar term an *attract-only* spring (rest length zero) and the dissimilar term an *m-repulse-only* spring (rest length `m`): compressed inside `m` it repels, stretched beyond `m` it goes slack.

**Why the negative term exists.** If you minimize only `½D²` over similar pairs, the trivial solution is `G(x) = constant`: every distance zero, loss zero. Hadsell et al. point this out explicitly. The dissimilar term is what makes the space non-collapsed. Every pair-based loss has this tension: attraction alone collapses, repulsion alone explodes.

**Convention trap.** Hadsell uses `Y = 0` for similar and `Y = 1` for dissimilar. PyTorch's `nn.CosineEmbeddingLoss` uses `y = 1` for similar and `y = −1` for dissimilar:

```text
loss = 1 − cos(x₁, x₂)                    if y = 1
     = max(0, cos(x₁, x₂) − margin)       if y = −1
```

Same fence, different sign convention. Read the docstring before you copy a formula.

**Distance choice.** On ℓ2-normalized vectors, Euclidean distance and cosine similarity carry the same information: `‖x − y‖² = 2 − 2·x·y`. Normalizing the embedding and using Euclidean distance is therefore the same as optimizing cosine similarity, up to a monotone transform. Many pipelines normalize and then use a dot product for exactly this reason.

## Triplet loss - relative instead of absolute

A triplet is `(a, p, n)`: anchor, positive (same class as anchor), negative (different class). The loss asks only that the positive be closer than the negative by a margin:

```text
L = max(0, ‖f(a) − f(p)‖ − ‖f(a) − f(n)‖ + m)
```

or, with squared distances, `max(0, ‖f(a)−f(p)‖² − ‖f(a)−f(n)‖² + m)`. The margin idea is older than FaceNet: Weinberger and Saul's LMNN used the same triplet-style constraint for metric learning in 2009. FaceNet (Schroff et al., 2015) made it famous at scale.

**FaceNet's numbers.** Embeddings are 128-D and constrained to the unit hypersphere (`‖f(x)‖₂ = 1`), the distance is squared L2, the margin is `α = 0.2`, and training uses batches of about 1,800 images with roughly 40 images per identity. The loss is summed over active triplets.

**What the margin means on the unit sphere.** This is worth doing once by hand:

```text
‖a − p‖² = ‖a‖² + ‖p‖² − 2a·p = 2 − 2a·p        (unit vectors)
‖a − p‖² − ‖a − n‖² = −2a·p + 2a·n = 2(a·n − a·p)
L = max(0, 2(a·n − a·p) + α) = 2 · max(0, (a·n − a·p) + α/2)
```

So `α = 0.2` on normalized vectors is exactly the requirement `a·p − a·n ≥ 0.1`: a **cosine gap** of 0.1. The same loss has different units depending on the distance. If you switch from squared L2 to cosine, do not carry the margin over unchanged.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="The triplet margin in two units. In squared Euclidean distance the gap between anchor-positive and anchor-negative is alpha = 0.2, here 0.27 versus 0.47. On the unit sphere the same constraint is a cosine gap of alpha over 2 = 0.1, here 0.87 versus 0.77.">
<defs><marker id="p180r2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="20">the same margin, two units</text>
<text class="s m" x="10" y="48">squared distance (FaceNet): α = 0.2</text>
<line class="gr" x1="60" y1="72" x2="440" y2="72"/>
<circle class="fa" cx="231.0" cy="72" r="4.5"/>
<circle class="fw" cx="357.7" cy="72" r="4.5"/>
<text class="s" x="231.0" y="62" text-anchor="middle">d²(A,P) = 0.27</text>
<text class="s wa" x="357.7" y="62" text-anchor="middle">d²(A,N) = 0.47</text>
<path class="la" d="M236,84 H352" marker-end="url(#p180r2)"/>
<text class="s ac" x="294" y="102" text-anchor="middle">gap = α = 0.2</text>
<text class="s m" x="10" y="132">cosine, unit vectors: α/2 = 0.1</text>
<line class="gr" x1="60" y1="156" x2="440" y2="156"/>
<circle class="fa" cx="341.2" cy="156" r="4.5"/>
<circle class="fw" cx="265.2" cy="156" r="4.5"/>
<text class="s" x="341.2" y="146" text-anchor="middle">A·P = 0.87</text>
<text class="s wa" x="265.2" y="146" text-anchor="middle">A·N = 0.77</text>
<path class="la" d="M270,168 H336" marker-end="url(#p180r2)"/>
<text class="s ac" x="303" y="186" text-anchor="middle">gap = α/2 = 0.1</text>
<text class="s mono" x="10" y="216">‖A−P‖² = 2 − 2·A·P   on the unit sphere</text>
</svg>
<figcaption>A margin of 0.2 in squared distance is the same fence as 0.1 in cosine once the vectors are normalized.</figcaption>
</figure>

**Mining is the real algorithm.** With random triplets most are already satisfied: `d(a,p) + m < d(a,n)`, zero loss, zero gradient. The useful triplets are the violated ones, and which violated ones you pick changes everything:

- **Easy / random** - no gradient most of the time, slow.
- **Hard** - hardest positive and hardest negative in the batch. FaceNet found this can collapse the model to `f(x) = 0` early in training.
- **Semi-hard** - negative farther from the anchor than the positive, but still inside the margin: `d(a,p) < d(a,n) < d(a,p) + α`. FaceNet's compromise; it avoids the very hardest negatives.
- **Batch-hard** (Hermans et al., 2017) - hardest positive and hardest negative within each identity-balanced batch. On person re-identification it beat batch-all, where many zero-loss triplets dilute the average.
- **Distance-weighted sampling** (Wu et al., 2017) - sample pairs with probability increasing in distance instead of uniformly. More informative than random, lower variance than always-hard.

**Why hard mining collapses (the precise mechanism).** With squared distances the gradient with respect to the negative embedding has magnitude `2‖a − n‖`. As a negative gets harder, `‖a − n‖ → 0`, so its repulsive gradient vanishes, while the positive term still pulls with magnitude `2‖a − p‖`. The net effect is attraction everywhere and no repulsion where it is needed: all points gather at one spot. Wu et al. point this out and recommend the non-squared L2 `(‖a−p‖ − ‖a−n‖ + m)₊`, whose gradient magnitude is constant. PyTorch's `nn.TripletMarginLoss` uses the p-norm distance (default `p = 2`, `margin = 1.0`), not the squared distance. FaceNet used the squared version with careful semi-hard mining.

## InfoNCE - all negatives in one softmax

Triplet loss uses one negative per update. Batches contain many more. InfoNCE, introduced with Contrastive Predictive Coding (van den Oord, Li and Vinyals, 2018), turns the whole set into one classification problem.

Given a context `c` and `N` candidate samples `X = {x₁, …, x_N}` - one positive drawn from `p(x|c)` and `N − 1` negatives drawn from the proposal `p(x)` - the loss is

```text
L_N = −E_X [ log  f(x⁺, c) / Σ_j f(x_j, c) ]
```

with a log-bilinear critic `f(x, c) = exp(z_x · W c)`, or in the symmetric embedding form `f(q, k) = exp(q·k / τ)`.

Three facts make this the workhorse:

1. **It is an N-way cross-entropy.** The model outputs a categorical distribution `f / Σf` over "which candidate is the positive". Standard softmax classification, just with the classes being the batch items.
2. **The optimal critic is the density ratio.** At the optimum `f(x,c) ∝ p(x|c)/p(x)`, independent of `N`. That is why it learns useful features: to solve the task it has to model what makes the positive special.
3. **It bounds mutual information.** `I(x; c) ≥ log N − L_N`. Minimizing the loss maximizes a lower bound on MI, and the bound tightens as `N` grows. It is also at most `log N`, so it saturates once the true MI exceeds that.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A five by five similarity matrix with the diagonal marked as positive pairs, and the softmax of one row. Row similarities 0.1, minus 0.2, 0.8, 0.0, 0.2 at temperature 0.5 give probabilities 0.13, 0.07, 0.53, 0.11, 0.16. The loss for the positive is minus log 0.53 = 0.63.">
<text class="h" x="10" y="20">InfoNCE: one row, one positive</text>
<rect class="bx" x="20" y="48" width="30" height="30"/>
<rect class="bx" x="50" y="48" width="30" height="30"/>
<rect class="bx" x="80" y="48" width="30" height="30"/>
<rect class="bx" x="110" y="48" width="30" height="30"/>
<rect class="bx" x="140" y="48" width="30" height="30"/>
<rect class="bx" x="20" y="78" width="30" height="30"/>
<rect class="bxo" x="50" y="78" width="30" height="30"/>
<rect class="bx" x="80" y="78" width="30" height="30"/>
<rect class="bx" x="110" y="78" width="30" height="30"/>
<rect class="bx" x="140" y="78" width="30" height="30"/>
<rect class="bx" x="20" y="108" width="30" height="30"/>
<rect class="bx" x="50" y="108" width="30" height="30"/>
<rect class="bxo" x="80" y="108" width="30" height="30"/>
<rect class="bx" x="110" y="108" width="30" height="30"/>
<rect class="bx" x="140" y="108" width="30" height="30"/>
<rect class="bx" x="20" y="138" width="30" height="30"/>
<rect class="bx" x="50" y="138" width="30" height="30"/>
<rect class="bx" x="80" y="138" width="30" height="30"/>
<rect class="bxo" x="110" y="138" width="30" height="30"/>
<rect class="bx" x="140" y="138" width="30" height="30"/>
<rect class="bx" x="20" y="168" width="30" height="30"/>
<rect class="bx" x="50" y="168" width="30" height="30"/>
<rect class="bx" x="80" y="168" width="30" height="30"/>
<rect class="bx" x="110" y="168" width="30" height="30"/>
<rect class="bxo" x="140" y="168" width="30" height="30"/>
<path class="ln" d="M12,108 H16 V138 H12"/>
<text class="s m" x="8" y="127" text-anchor="end">row i</text>
<text class="s m" x="20" y="214">rows = queries, columns = keys, diagonal = positive</text>
<text class="s m" x="240" y="42">softmax of s/τ, τ = 0.5</text>
<rect class="bx" x="240" y="52" width="23.6" height="22"/>
<text class="s" x="270" y="68">0.13</text>
<rect class="bx" x="240" y="86" width="13.0" height="22"/>
<text class="s" x="259" y="102">0.07</text>
<rect class="bxo" x="240" y="120" width="95.6" height="22"/>
<text class="s" x="342" y="136">0.53  positive</text>
<rect class="bx" x="240" y="154" width="19.3" height="22"/>
<text class="s" x="266" y="170">0.11</text>
<rect class="bx" x="240" y="188" width="28.8" height="22"/>
<text class="s" x="275" y="204">0.16</text>
<text class="s mono" x="10" y="252">L = −log( e^(s⁺/τ) / Σ_j e^(s_j/τ) ) = −log 0.53 = 0.63</text>
<text class="s mono m" x="10" y="276">I(x;c) ≥ log N − L = log 5 − 0.63 = 0.98 nats</text>
</svg>
<figcaption>The row is a 5-way softmax: one positive on the diagonal, four negatives, and the loss is the negative log-probability of the positive.</figcaption>
</figure>

**Temperature is a real hyperparameter.** The similarity is `s = q·k / τ`. As `τ → 0` the softmax becomes an argmax and the gradient concentrates on the highest-scoring negatives. As `τ → ∞` it flattens and every negative gets an equal share. A small `τ` is an automatic hard-negative miner, with the same risk as hard mining: if the hardest negative is actually a positive that the labels missed (a false negative), it gets most of the gradient. SimCLR's ablation makes the point numerically: with normalized embeddings, `τ = 0.1` gave 64.4% top-1 versus 60.7% at `τ = 0.5` (batch 4096), while removing normalization dropped to 57.2%.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Weights from the same five similarities at two temperatures. At temperature 0.2 the hardest negative (similarity 0.8) gets 0.88 of the softmax weight and the positive gets 0.04. At temperature 0.5 the hardest negative gets 0.55 and the positive 0.17.">
<text class="h" x="10" y="20">same similarities, two temperatures</text>
<text class="s m" x="10" y="42">τ = 0.2</text>
<text class="s" x="100" y="72" text-anchor="end">pos 0.2</text>
<text class="s" x="100" y="100" text-anchor="end">neg 0.8</text>
<text class="s" x="100" y="128" text-anchor="end">neg 0.3</text>
<text class="s" x="100" y="156" text-anchor="end">neg −0.2</text>
<rect class="bxo" x="110" y="56" width="8.7" height="20"/>
<text class="s" x="124" y="71">0.04</text>
<rect class="bxa" x="110" y="84" width="175.6" height="20"/>
<text class="s" x="291" y="99">0.88</text>
<rect class="bx" x="110" y="112" width="14.4" height="20"/>
<text class="s" x="130" y="127">0.07</text>
<rect class="bx" x="110" y="140" width="1.2" height="20"/>
<text class="s" x="117" y="155">0.01</text>
<text class="s m" x="10" y="196">τ = 0.5</text>
<text class="s" x="100" y="226" text-anchor="end">pos 0.2</text>
<text class="s" x="100" y="254" text-anchor="end">neg 0.8</text>
<text class="s" x="100" y="282" text-anchor="end">neg 0.3</text>
<text class="s" x="100" y="310" text-anchor="end">neg −0.2</text>
<rect class="bxo" x="110" y="210" width="33.4" height="20"/>
<text class="s" x="149" y="225">0.17</text>
<rect class="bxa" x="110" y="238" width="110.8" height="20"/>
<text class="s" x="226" y="253">0.55</text>
<rect class="bx" x="110" y="266" width="40.8" height="20"/>
<text class="s" x="156" y="281">0.20</text>
<rect class="bx" x="110" y="294" width="15.0" height="20"/>
<text class="s" x="131" y="309">0.07</text>
<text class="s m" x="10" y="332">smaller τ puts almost all the weight on the hardest negative</text>
</svg>
<figcaption>Temperature does not change the similarities, only how sharply the softmax rewards the hardest negative - and how much a false negative can hurt.</figcaption>
</figure>

**From pairs to batches.** InfoNCE scales the pair idea to `N` candidates, and every modern contrastive method is a particular way of choosing the positive set and the negatives:

- **SimCLR** (Chen et al., 2020): two augmented views per image, `2N` views in the batch, one positive per anchor and `2N − 2` negatives. The loss is called NT-Xent (normalized temperature-scaled cross entropy). Default batch 4,096, 100 epochs, LARS optimizer, `τ = 0.5` in the main experiments.
- **MoCo** (He et al., 2020): a momentum encoder (`m = 0.999`) fills a FIFO queue of `K = 65,536` negative keys, and the query encoder is trained against it with `τ = 0.07`. The queue decouples the number of negatives from the batch size, which is what large-batch methods like SimCLR need memory for.
- **CLIP** (Radford et al., 2021): two encoders, one for images and one for text, trained on 32,768 image-text pairs per batch. The similarity matrix is `N × N`, and the loss is the symmetric sum of row and column cross-entropies (image-to-text and text-to-image). Temperature is learned, initialized at the equivalent of `τ = 0.07`, and clipped so the logit scale stays at most 100. At test time zero-shot classification is a nearest-text-embedding lookup: a multinomial logistic regression whose weights are produced by the text encoder.
- **SupCon** (Khosla et al., 2020): when labels exist, every same-class item is a positive, not only the augmented view. The loss averages over all positives per anchor, with `τ = 0.1`.
- **ArcFace** (Deng et al., 2019): the classification branch of the same idea. Instead of comparing pairs, compare each embedding with class centers on the sphere and add an angular margin: `s·cos(θ_y + m)` in the softmax, with `s = 64`, `m = 0.5`, and 512-D embeddings. It is a metric loss with global prototypes instead of local negatives.

**Alignment and uniformity.** Wang and Isola (2020) show that the contrastive objective, in the limit of many negatives, decomposes into two measurable properties: **alignment** (positive pairs should be close) and **uniformity** (features should spread over the sphere, not collapse into a cone). This is a useful diagnostic pair: a loss can improve one and hurt the other, and both can be measured on held-out embeddings.

**Do you need negatives at all?** No, but you need something else that prevents collapse. **BYOL** (Grill et al., 2020) trains an online network to predict the output of a momentum-updated target network, with a predictor on the online branch and no negatives at all. **VICReg** (Bardes et al., 2021) uses three terms: invariance (MSE between views), variance (keep each embedding dimension's std above a threshold) and covariance (decorrelate dimensions). **Barlow Twins** (Zbontar et al., 2021) pushes the cross-correlation matrix between two views toward the identity - ones on the diagonal for invariance, zeros off it for redundancy reduction. Different mechanisms, same goal: an informative, non-collapsed space.

## Quantile (pinball) loss - asymmetry on purpose

Everything above shapes a space. Quantile loss shapes a **conditional distribution**: it trains the model to output the `q`-th quantile of `y` given `x`, not its mean. For a residual `u = y − ŷ` and `q ∈ (0, 1)`:

```text
ρ_q(u) = q·u          if u ≥ 0     (underprediction)
       = (q − 1)·u    if u < 0     (overprediction)

       = max(q·u, (q − 1)·u)
```

The gradient with respect to the prediction `ŷ` is

```text
dρ/dŷ = −q       if y > ŷ   (push prediction up)
       = 1 − q    if y ≤ ŷ   (push prediction down)
```

At `q = 0.5` both branches have slope `½`, so the loss is `½|u|` - mean absolute error up to a factor of ½. At `q = 0.9` an underprediction costs `0.9` per unit and an overprediction only `0.1`: a 9:1 penalty ratio. The model is rewarded for aiming high, and the optimum is the 90th percentile.

The check that it really estimates the quantile: the expected loss is

```text
E[ρ_q(Y − ŷ)] = q∫_{ŷ}^{∞}(y−ŷ)dF + (1−q)∫_{-∞}^{ŷ}(ŷ−y)dF
d/dŷ = −q(1 − F(ŷ)) + (1−q)F(ŷ) = F(ŷ) − q
```

Setting the derivative to zero gives `F(ŷ) = q`, i.e. `ŷ` is the `q`-quantile. This is exactly Koenker and Bassett's 1978 regression quantile estimator: minimize a sum of asymmetrically weighted absolute residuals.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Pinball loss for three quantile levels against residual u. q = 0.9 is a shallow line on the left and a steep line on the right, q = 0.1 the reverse, and q = 0.5 is symmetric like mean absolute error. All three meet at zero.">
<text class="h" x="10" y="20">pinball loss ρ_q(u), u = y − ŷ</text>
<line class="gr" x1="100" y1="140" x2="380" y2="140"/>
<line class="gr" x1="240" y1="170" x2="240" y2="30"/>
<path class="la" d="M120,129.5 L240,140 L360,45.5"/>
<path class="ln dash" d="M120,87.5 L240,140 L360,87.5"/>
<path class="lw" d="M120,45.5 L240,140 L360,129.5"/>
<text class="s ac" x="368" y="48">q = 0.9</text>
<text class="s m" x="368" y="92">q = 0.5</text>
<text class="s wa" x="368" y="136">q = 0.1</text>
<text class="s m" x="120" y="158" text-anchor="middle">−3</text>
<text class="s m" x="240" y="158" text-anchor="middle">0</text>
<text class="s m" x="360" y="158" text-anchor="middle">+3</text>
<text class="s m" x="372" y="158">u</text>
<text class="s" x="10" y="190">underpredict (u &gt; 0): slope q</text>
<text class="s" x="10" y="208">overpredict (u &lt; 0): slope 1 − q</text>
<text class="s m" x="10" y="230">q = 0.5 is MAE · q = 0.9 targets the 90th percentile</text>
</svg>
<figcaption>The V is asymmetric except at q = 0.5. The steeper branch is the side the model is told to avoid.</figcaption>
</figure>

**Why it matters.** A point forecast gives you no uncertainty. Fit two models, `q = 0.1` and `q = 0.9`, and you get an 80% prediction interval around the median. That is how demand forecasting, energy load, inventory and financial risk models produce ranges instead of numbers. Gradient boosting has it built in: `GradientBoostingRegressor(loss="quantile", alpha=0.9)`.

**Practical gotchas.**

- **Quantile crossing.** Fit each quantile separately and the 0.9 curve can dip below the 0.1 curve at some `x`. The estimates are individually valid but the interval is not. Fixes: monotone constraints, joint estimation, or post-hoc rearrangement/sorting of the fitted quantiles.
- **Pinball is a likelihood in disguise.** Up to scale it is the negative log-likelihood of an asymmetric Laplace distribution, so quantile regression is a proper probabilistic model, not just a heuristic.
- **Do not judge it by average loss alone.** The loss is asymmetric by design. Report interval coverage and width on held-out data, not only the mean pinball value.
- **The median is not the mean.** At `q = 0.5` you fit the conditional median, which is robust to outliers but differs from MSE's conditional mean whenever the distribution is skewed.

## The decision table

| You want | Loss | Watch |
| --- | --- | --- |
| Similarity from pairs, simple setup | contrastive | margin, sign convention, collapse without negatives |
| Relative ranking from triplets | triplet | mining strategy, squared vs plain distance |
| Many classes or self-supervised pretraining | InfoNCE / NT-Xent | temperature, batch size or queue, false negatives |
| Labeled retrieval | SupCon | multiple positives, τ |
| Closed-set classification with a metric embedding | CE + margin softmax (ArcFace) | angular margin, scale |
| Prediction interval | pinball at several q | crossing, coverage, width |

## The single fact

**A representation loss puts the loss on relationships between embeddings instead of on a single prediction: contrastive loss pulls same pairs together and pushes different pairs apart only up to a margin, triplet loss enforces `d(a,p) + m < d(a,n)`, and InfoNCE turns one positive plus `N − 1` negatives into an `N`-way softmax that lower-bounds mutual information and is controlled by temperature; quantile (pinball) loss is the asymmetric regression counterpart, weighting underprediction by `q` and overprediction by `1 − q`, so its optimum is the `q`-th conditional quantile.** The recurring failure mode on the embedding side is collapse - attraction without a working repulsive gradient - and the recurring fix is better negative sampling, normalization, or a non-squared distance.

## Sources

- Hadsell, Chopra, LeCun (2006), *Dimensionality Reduction by Learning an Invariant Mapping*, CVPR. [PDF](http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf) · [DOI](https://doi.org/10.1109/CVPR.2006.100)
- Schroff, Kalenichenko, Philbin (2015), *FaceNet: A Unified Embedding for Face Recognition and Clustering*, arXiv:1503.03832. [paper](https://arxiv.org/abs/1503.03832)
- Weinberger, Saul (2009), *Distance Metric Learning for Large Margin Nearest Neighbor Classification*, JMLR 10. [paper](https://www.jmlr.org/papers/v10/weinberger09a.html)
- van den Oord, Li, Vinyals (2018), *Representation Learning with Contrastive Predictive Coding*, arXiv:1807.03748. [paper](https://arxiv.org/abs/1807.03748)
- Chen et al. (2020), *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR), arXiv:2002.05709. [paper](https://arxiv.org/abs/2002.05709)
- He et al. (2020), *Momentum Contrast for Unsupervised Visual Representation Learning* (MoCo), arXiv:1911.05722. [paper](https://arxiv.org/abs/1911.05722)
- Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), arXiv:2103.00020. [paper](https://arxiv.org/abs/2103.00020)
- Khosla et al. (2020), *Supervised Contrastive Learning*, arXiv:2004.11362. [paper](https://arxiv.org/abs/2004.11362)
- Deng et al. (2019), *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, arXiv:1801.07698. [paper](https://arxiv.org/abs/1801.07698)
- Wang, Isola (2020), *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere*, arXiv:2005.10242. [paper](https://arxiv.org/abs/2005.10242)
- Hermans, Beyer, Leibe (2017), *In Defense of the Triplet Loss for Person Re-Identification*, arXiv:1703.07737. [paper](https://arxiv.org/abs/1703.07737)
- Wu et al. (2017), *Sampling Matters in Deep Embedding Learning*, arXiv:1706.07567. [paper](https://arxiv.org/abs/1706.07567)
- Koenker, Bassett (1978), *Regression Quantiles*, Econometrica 46(1), 33-50. [DOI](https://doi.org/10.2307/1913643) · [PDF](https://www.maths.usyd.edu.au/u/jchan/GLM/Koenker%26Bassett1978QuantileReg.pdf)
- Koenker, Hallock (2001), *Quantile Regression: An Introduction*. [PDF](http://www.econ.uiuc.edu/~roger/research/intro/rq.pdf)
- Steinwart, Christmann (2011), *Estimating Conditional Quantiles with the Help of the Pinball Loss*, Bernoulli 17(1), 211-225. [DOI](https://doi.org/10.3150/10-BEJ267)
- Grill et al. (2020), *Bootstrap Your Own Latent* (BYOL), arXiv:2006.07733. [paper](https://arxiv.org/abs/2006.07733)
- Bardes, Ponce, LeCun (2021), *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*, arXiv:2105.04906. [paper](https://arxiv.org/abs/2105.04906)
- Zbontar et al. (2021), *Barlow Twins: Self-Supervised Learning via Redundancy Reduction*, arXiv:2103.03230. [paper](https://arxiv.org/abs/2103.03230)
- PyTorch docs: [TripletMarginLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.TripletMarginLoss.html), [CosineEmbeddingLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CosineEmbeddingLoss.html), [MarginRankingLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.MarginRankingLoss.html)
- scikit-learn docs: [GradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html)
