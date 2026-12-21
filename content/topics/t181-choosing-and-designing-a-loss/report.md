# 181 — Choosing and designing a loss

**Part:** 05 Deep Learning > Loss Functions — What You Optimize > Choosing and designing a loss
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The previous notes in this section walk the zoo: regression losses, classification and
probabilistic losses, representation losses. This one is the meta-skill on top of the zoo:
**how do you pick a loss, and what do you do when nothing in the zoo fits?**

The syllabus splits it into two items:

- **The Decision Rule** -> *Loss selection by task*: a short procedure from "what does the
  model output?" to a default loss, plus the exceptions that make you leave the default.
- **Custom loss design**: the checklist to write a new loss that actually optimizes what you
  want, instead of something that merely goes down.

Starting point inside the site: the long read **Loss Functions** (`content/book/ch07/02-loss-functions.md`,
published as `notes/loss-functions.html`). It establishes the running examples (three houses,
three emails) and the key claim this note builds on: *"Change loss, change model."* What it
does not do is give the selection procedure or the design method. That is here. Primary
sources are cited inline and collected at the end.

Scope boundaries: the landscape metaphor is topic 177; MSE/MAE/Huber are 178; BCE/CE/focal
are 179; contrastive/triplet/InfoNCE are 180. This note refers to them but does not re-derive
them.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One loss seen through three lenses: the likelihood it assumes, the gradient shape it creates, and the weights it gives to examples.">
<defs><marker id="p181r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="104" width="140" height="44" rx="8"/>
<text x="240" y="124" text-anchor="middle">loss</text>
<text class="s m" x="240" y="140" text-anchor="middle">L(ŷ, y)</text>
<rect class="bx" x="20" y="28" width="150" height="44" rx="6"/>
<text x="95" y="48" text-anchor="middle">likelihood</text>
<text class="s m" x="95" y="64" text-anchor="middle">which noise?</text>
<rect class="bx" x="310" y="28" width="150" height="44" rx="6"/>
<text x="385" y="48" text-anchor="middle">gradient</text>
<text class="s m" x="385" y="64" text-anchor="middle">how hard to push?</text>
<rect class="bx" x="165" y="190" width="150" height="44" rx="6"/>
<text x="240" y="210" text-anchor="middle">weights</text>
<text class="s m" x="240" y="226" text-anchor="middle">who counts?</text>
<path class="ln" d="M200,104 L132,74" marker-end="url(#p181r1)"/>
<path class="ln" d="M280,104 L348,74" marker-end="url(#p181r1)"/>
<path class="ln" d="M240,148 V188" marker-end="url(#p181r1)"/>
</svg>
<figcaption>Every loss does three jobs at once: it states a noise model, it shapes the gradient, and it decides which examples count.</figcaption>
</figure>

## The one idea: a loss is three things at once

Write the training objective as

```text
L(θ) = E_(x,y)~D [ ℓ( f_θ(x), y ) ]
```

Three independent choices hide in that line, and a good loss makes all three on purpose:

1. **The likelihood.** For almost every standard loss, `ℓ` is the negative log-likelihood of
   some distribution. "Most of those standard losses turn out to be negative log-likelihoods
   in disguise, which means that choosing a loss function amounts to choosing a probabilistic
   model" (d2l, [Maximum Likelihood](https://d2l.ai/chapter_mdl-probability-statistics/mdl-maximum-likelihood.html)).
   MSE is Gaussian noise, MAE is Laplace, BCE is Bernoulli, CE is categorical, Poisson NLL is
   Poisson, pinball is the asymmetric Laplace. The more general statement: there is a unique
   Bregman divergence for every exponential family, and matching a loss to a likelihood is
   exactly choosing that divergence (Banerjee et al., [Clustering with Bregman Divergences](https://www.jmlr.org/papers/volume6/banerjee05b/banerjee05b.pdf), JMLR 2005).
2. **The geometry.** The same likelihood with a different parameterization has different
   gradients. Sigmoid + MSE and sigmoid + BCE see the same data but the second has gradient
   `p - y` on the logit while the first has `2(p - y) p (1 - p)`, which collapses when the model
   is saturated. That is why "use cross-entropy for classification" is not just a convention.
3. **The weights.** The expectation over `D` already weights every example equally. Class
   weights, focal factors, hard-negative mining, oversampling and per-token masks all change
   that weighting, and therefore change the distribution you are really fitting.

*Change one of the three and you change the model.* Most "my loss doesn't work" bugs are a
mismatch between the three: you wrote a likelihood but wanted a metric, or you added weights
and forgot that the optimum moved.

## The Decision Rule

The rule is a short cascade. Do it in this order; each step can veto the previous one.

### Step 0 — What does the output mean?

The output type, not the dataset name, picks the family.

```text
a real number                 -> regression
a probability in [0, 1]        -> binary / multi-label classification
one of K classes              -> multi-class classification
an ordered class              -> ordinal regression
an embedding / score          -> metric learning, retrieval, ranking
a distribution                -> probabilistic forecasting, generative model
a pairwise preference         -> reward model, alignment
an action value               -> reinforcement learning
a mask / set / sequence       -> segmentation, detection, structured output
```

This matters because the same data can be used with different outputs. Age can be a number
(regression), a bucket (ordinal), or a distribution (probabilistic). The loss follows the
output you chose, not the data you have.

### Step 1 — Write the likelihood, then take the negative log

If you can say how the target is generated around the prediction, you are done:

```text
y = f(x) + ε,  ε ~ N(0, σ²)         ->  (y - f)² / (2σ²)        = MSE (up to scale)
y = f(x) + ε,  ε ~ Laplace(0, b)    ->  |y - f| / b             = MAE (up to scale)
y ∈ {0, 1},    y ~ Bernoulli(p)    ->  -[y log p + (1-y) log(1-p)] = BCE
y ∈ {1..K},    y ~ Categorical(p)  ->  -log p_y                = CE
y ∈ {0,1,2..}, y ~ Poisson(λ)      ->  λ - y log λ             = Poisson NLL
y ~ quantile q                    ->  q(y-ŷ) if y>ŷ, else (1-q)(ŷ-y) = pinball
```

Each row is the same operation: write `p(y | f)`, take `-log`. The scale factor (`1/(2σ²)`,
`1/b`) drops out if the noise is fixed; keep it if the noise is learned (that is exactly the
uncertainty weighting of Kendall et al., see below). For a full predictive distribution, use a
**proper scoring rule** instead of a single likelihood: the log score, the Brier score and the
CRPS are strictly proper, meaning the best expected score is achieved by reporting your true
belief (Gneiting & Raftery, [Strictly Proper Scoring Rules, Prediction, and Estimation](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf), JASA 2007).

Two warnings from that same source:

- **Improper rules can rank a dishonest forecast above an honest one.** Accuracy, absolute
  error and (for probabilities) raw hit rate are not proper. If you evaluate probabilistic
  output with an improper score, you are selecting for overconfidence.
- **Properness is about the reported distribution, not the model.** A proper loss still lets a
  miscalibrated network win on a finite sample. Check calibration separately.

### Step 2 — Check the minimizer

Ask: *what constant prediction minimizes the expected loss?* This is the population optimum,
and it is what the model converges to when it has no information.

| Loss | Minimizer of E[loss] | Meaning |
|---|---|---|
| MSE | mean of y | sensitive to the tail |
| MAE | median of y | robust, non-unique on plateaus |
| Huber(δ) | a trimmed mean-ish compromise | between the two |
| Pinball(q) | q-quantile of y | asymmetric on purpose |
| BCE / CE | true conditional probability | calibrated by construction |
| Focal | a tilted, less confident distribution | **not** calibrated |
| Dice | any mask with perfect overlap | ignores true negatives |
| IoU / GIoU | best-overlapping box | scale-invariant, plateau when disjoint |
| Triplet | ordering satisfied by margin | no incentive past the margin |
| InfoNCE | density ratio up to a constant | depends on the negatives |

If the minimizer is not the thing you want, the model will happily give you the minimizer you
wrote. Two common cases:

- You want the mean but the data has a fat tail, so MSE chases the outlier. Either clean the
  data, or switch to Huber/MAE and accept that you now predict the median.
- You want calibrated probabilities but added a `(1-p)^γ` factor. Focal loss is a *weighted*
  CE, and weights that depend on the prediction move the optimum: it is no longer proper.
  That is the price of focusing on hard examples.

The same check applies to class weights. Weighted CE with weights `w_y` has optimum

```text
q_y ∝ w_y · p(y|x)
```

i.e. weighting a class is exactly changing its prior. If you weight to fix imbalance, the
output is no longer calibrated for the original distribution; subtract `log w_y` from the
logits at inference (the "logit adjustment" trick) if you need the original posterior back.

### Step 3 — Check the gradient where the errors matter

Loss is for the optimizer; the gradient is what it sees. Inspect `∂ℓ/∂z` on the logit `z`, not
just `∂ℓ/∂ŷ`:

```text
CE  on logits:   ∂ℓ/∂z = p - y          bounded, never vanishes, big when confidently wrong
BCE on logits:   ∂ℓ/∂z = σ(z) - y       same
MSE on ŷ:        ∂ℓ/∂ŷ = 2(ŷ - y)       grows without bound
MSE through σ:   ∂ℓ/∂z = 2(ŷ-y)·p(1-p)  vanishes at p -> 0 or 1
MAE:             ∂ℓ/∂ŷ = sign(ŷ - y)    constant magnitude, undefined at 0
Huber:           ∂ℓ/∂ŷ = e inside δ, ±δ outside
```

The sigmoid + MSE case is the classic trap. With `y = 1` and `p = 0.02`, CE pushes with
`-0.98` while MSE pushes with `2(-0.98)(0.02)(0.98) ≈ -0.038`, about 25 times less, exactly
when the model is confidently wrong. Cross-entropy's gradient is bounded (`Szegedy et al.,
[Rethinking the Inception Architecture](https://arxiv.org/html/1512.00567)`: "The gradient has a
rather simple form: ∂ℓ/∂z_k = p(k) − q(k), which is bounded between −1 and 1").

Also check the *scale across samples*. If one term's gradient is 1000× the other's, the smaller
term is decoration; weighting methods in the next section exist because of this.

### Step 4 — Check the weights and the reduction

Reduction is part of the loss, not an implementation detail:

- `reduction='mean'` divides by the number of elements (or, for weighted CE, by the sum of the
  weights), so the gradient does not depend on batch size. `reduction='sum'` makes it scale
  with batch size, and you must compensate with the learning rate (PyTorch docs and forum).
- For masked losses (padding, ignored pixels), `mean` over *all* positions under-weights real
  tokens. Divide by the number of unmasked elements, or by a per-sample count.
- Per-token vs per-sequence averaging in language modelling changes the loss: summing tokens
  and dividing by the batch makes long sequences dominate; mean over tokens makes every token
  equal.
- Gradient accumulation needs a division by the number of accumulation steps.
- Distributed training needs a weighted average over ranks (by sample count or token count),
  not a plain mean of per-rank means.
- Class weights, focal factors and sampling all multiply into the same weight. Using two of
  them "to be safe" is double-counting the same imbalance.

### Step 5 — Separate the loss from the decision

Training gives you a score or probability. The decision (threshold, class, action) is a
separate step with its own costs. With a cost matrix `C(i,j)` = cost of predicting `i` when the
truth is `j`, the optimal decision is

```text
predict argmin_i Σ_j P(j|x) · C(i,j)
```

and for two classes the optimal threshold is `p* = (c10 - c00) / [(c10 - c00) + (c01 - c11)]`,
not 0.5 (Elkan, [The Foundations of Cost-Sensitive Learning](https://ijcai.org/proceedings/2001/0133.pdf), IJCAI 2001).
Elkan's key practical point: rebalancing the training set is *one* way to move the threshold,
but it is usually better to learn a good probability estimate and then threshold explicitly at
`p*`. If your loss already bakes in a threshold (pos_weight, hard-coded weights), document the
implied threshold and check it against the cost matrix.

For ranking and non-decomposable metrics (NDCG, mAP, F1, IoU) there is no per-example loss that
directly equals the metric. You use a surrogate, or push the metric's gradient through the
ordering (LambdaRank), or relax the metric to something differentiable (Lovász-Softmax for
IoU). The mismatch is real, not cosmetic: *"When the loss does not match the target metric,
inferior performance can be obtained"* (Huang et al., [MetricOpt](https://openaccess.thecvf.com/content/CVPR2021/papers/Huang_MetricOpt_Learning_To_Optimize_Black-Box_Evaluation_Metrics_CVPR_2021_paper.pdf), CVPR 2021).

### Step 6 — Validate the choice

The decision rule ends with an experiment, not an opinion:

1. Ablate one term at a time. A term that does not change the metric is not paying rent.
2. Log every term separately, plus the total. When the total is flat you need to know which term is flat.
3. Compare against the *metric*, on held-out data, with seeds (loss changes are often smaller than seed noise).
4. Check the failure cases: empty masks, all-negative batches, rare classes, longest sequences.
5. Check calibration and the chosen threshold, not just the loss.
6. Watch for overfitting the *loss*: weights tuned on the validation set are hyperparameters too.

### The default card

Most problems are solved by five losses (the long read's rule, kept here as the starting point):

```text
Regression, clean data          -> MSE
Regression, outliers likely     -> Huber (or MAE)
Binary classification           -> BCE with logits
Multi-class classification      -> Cross-entropy with logits
Extreme class imbalance         -> Focal loss
```

Then leave the default only for a reason: the output is not a label (embedding, distribution,
ranking, preference), the noise is not Gaussian/Laplace, the metric is not accuracy, or the
classes are ordered. The next section is that list.

<figure class="dg">
<svg viewBox="0 0 480 404" role="img" aria-label="A decision table: each model output maps to a task family and a starting loss. A number goes to regression and MSE, Huber or pinball. A probability goes to binary or multilabel and BCE with logits. A class index goes to multi-class cross-entropy. An ordered class goes to ordinal conditional BCE. An embedding goes to triplet or InfoNCE. A distribution goes to NLL, ELBO or epsilon-MSE. A preference goes to Bradley-Terry or DPO.">
<defs><marker id="p181r2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="24">Pick a loss by what the output means</text>
<text class="s m" x="79" y="52" text-anchor="middle">output</text>
<text class="s m" x="227" y="52" text-anchor="middle">task family</text>
<text class="s m" x="392" y="52" text-anchor="middle">start with</text>
<rect class="bx" x="14" y="66" width="124" height="30" rx="4"/><text class="s" x="79" y="85.5" text-anchor="middle">a number</text>
<rect class="bx" x="144" y="66" width="158" height="30" rx="4"/><text class="s" x="227" y="85.5" text-anchor="middle">regression</text>
<rect class="bxa" x="308" y="66" width="166" height="30" rx="4"/><text class="s" x="392" y="85.5" text-anchor="middle">MSE · Huber · pinball</text>
<path class="ln" d="M144,81 H150" marker-end="url(#p181r2)"/><path class="ln" d="M302,81 H308" marker-end="url(#p181r2)"/>
<rect class="bx" x="14" y="110" width="124" height="30" rx="4"/><text class="s" x="79" y="129.5" text-anchor="middle">a probability</text>
<rect class="bx" x="144" y="110" width="158" height="30" rx="4"/><text class="s" x="227" y="129.5" text-anchor="middle">binary / multilabel</text>
<rect class="bxa" x="308" y="110" width="166" height="30" rx="4"/><text class="s" x="392" y="129.5" text-anchor="middle">BCE with logits</text>
<path class="ln" d="M144,125 H150" marker-end="url(#p181r2)"/><path class="ln" d="M302,125 H308" marker-end="url(#p181r2)"/>
<rect class="bx" x="14" y="154" width="124" height="30" rx="4"/><text class="s" x="79" y="173.5" text-anchor="middle">a class index</text>
<rect class="bx" x="144" y="154" width="158" height="30" rx="4"/><text class="s" x="227" y="173.5" text-anchor="middle">multi-class</text>
<rect class="bxa" x="308" y="154" width="166" height="30" rx="4"/><text class="s" x="392" y="173.5" text-anchor="middle">cross-entropy</text>
<path class="ln" d="M144,169 H150" marker-end="url(#p181r2)"/><path class="ln" d="M302,169 H308" marker-end="url(#p181r2)"/>
<rect class="bx" x="14" y="198" width="124" height="30" rx="4"/><text class="s" x="79" y="217.5" text-anchor="middle">an ordinal</text>
<rect class="bx" x="144" y="198" width="158" height="30" rx="4"/><text class="s" x="227" y="217.5" text-anchor="middle">ordinal</text>
<rect class="bxa" x="308" y="198" width="166" height="30" rx="4"/><text class="s" x="392" y="217.5" text-anchor="middle">conditional BCE</text>
<path class="ln" d="M144,213 H150" marker-end="url(#p181r2)"/><path class="ln" d="M302,213 H308" marker-end="url(#p181r2)"/>
<rect class="bx" x="14" y="242" width="124" height="30" rx="4"/><text class="s" x="79" y="261.5" text-anchor="middle">an embedding</text>
<rect class="bx" x="144" y="242" width="158" height="30" rx="4"/><text class="s" x="227" y="261.5" text-anchor="middle">retrieval / metric</text>
<rect class="bxa" x="308" y="242" width="166" height="30" rx="4"/><text class="s" x="392" y="261.5" text-anchor="middle">triplet · InfoNCE</text>
<path class="ln" d="M144,257 H150" marker-end="url(#p181r2)"/><path class="ln" d="M302,257 H308" marker-end="url(#p181r2)"/>
<rect class="bx" x="14" y="286" width="124" height="30" rx="4"/><text class="s" x="79" y="305.5" text-anchor="middle">a distribution</text>
<rect class="bx" x="144" y="286" width="158" height="30" rx="4"/><text class="s" x="227" y="305.5" text-anchor="middle">generative</text>
<rect class="bxa" x="308" y="286" width="166" height="30" rx="4"/><text class="s" x="392" y="305.5" text-anchor="middle">NLL · ELBO · ε-MSE</text>
<path class="ln" d="M144,301 H150" marker-end="url(#p181r2)"/><path class="ln" d="M302,301 H308" marker-end="url(#p181r2)"/>
<rect class="bx" x="14" y="330" width="124" height="30" rx="4"/><text class="s" x="79" y="349.5" text-anchor="middle">a preference</text>
<rect class="bx" x="144" y="330" width="158" height="30" rx="4"/><text class="s" x="227" y="349.5" text-anchor="middle">alignment</text>
<rect class="bxa" x="308" y="330" width="166" height="30" rx="4"/><text class="s" x="392" y="349.5" text-anchor="middle">Bradley-Terry · DPO</text>
<path class="ln" d="M144,345 H150" marker-end="url(#p181r2)"/><path class="ln" d="M302,345 H308" marker-end="url(#p181r2)"/>
<text class="s m" x="14" y="388">same output, different noise → different loss</text>
</svg>
<figcaption>The output type picks the family and the family picks the default. Everything after this table is an exception you have to justify.</figcaption>
</figure>

## Loss selection by task

The table above is the skeleton. This is the flesh: for each family, the default, the
exceptions that justify leaving it, and the one check that catches the usual bug.

### Regression

**Default:** MSE for clean, Gaussian-ish targets; Huber (smooth L1) when the target has outliers.

**Leave it when:**

- the target is a count -> Poisson NLL (`λ - y log λ`; `PoissonNLLLoss(log_input=True)` takes
  `log λ` and computes `exp(x) - y·x`).
- you care about one tail -> pinball at the quantile you care about (the asymmetric Laplace
  likelihood; its minimizer is exactly the q-quantile).
- the noise is multiplicative or the target is positive -> model `log y` with MSE (that is
  relative error) or use a Gamma/Tweedie NLL.
- the target is bounded in (0, 1) -> Beta likelihood, not a clipped Gaussian.

**Check:** plot residuals against prediction. A funnel means heteroscedasticity: learn `σ`
(see multi-task below). A hard edge means the target is censored, not Gaussian.

### Binary and multi-label

**Default:** `BCEWithLogitsLoss`.

**Leave it when:**

- positives are rare -> `pos_weight`, focal, or asymmetric loss for multi-label (ASL
  down-weights easy negatives with `(p-m)^γ-` and easy positives with `(1-p)^γ+`).
- exactly one candidate per group is correct -> softmax CE over the group. This is the real
  difference between "is this the answer?" (independent BCE) and "which one is the answer?"
  (competing candidates). InfoNCE is the same move with many negatives.
- labels are noisy -> generalized cross-entropy (GCE) or symmetric CE.

**Check:** per-class base rate and calibration. `pos_weight=10` on a 1% positive class moves
the optimum to `q ∝ 10 p`, i.e. the model now predicts for a world with ten times more
positives. Subtract `log 10` from the positive logit (or retune the threshold) before you
report probabilities.

### Multi-class

**Default:** cross-entropy on logits.

**Leave it when:**

- classes are long-tailed -> class weights, effective-number weights
  `(1-β^n)/(1-β)`, logit adjustment, or resampling. All of them move the prior; pick *one*.
- labels are noisy -> label smoothing (caps confidence), GCE, or bootstrapping.
- you are distilling -> KL to soft targets at temperature `T`, scaled by `T²` (Hinton et al.).
- there are thousands of classes -> sampled softmax or hierarchical softmax.
- classes are ordered -> ordinal (next).

**Check:** the confusion matrix, not the loss. Label smoothing with `ε=0.1` and `K=1000`
caps the true-vs-other logit gap at `log((1-ε+ε/K)/(ε/K)) = log(9001) ≈ 9.1`. That is a
feature when you want regularization and a bug when you need sharp probabilities.

### Ordinal

**Default:** none in most libraries. Plain CE ignores order; plain regression assumes equal
spacing.

**Use:** `K-1` binary tasks on cumulative labels.

- **CORAL:** one shared weight, `K-1` thresholds, independent BCE on `y > r_k`.
- **CORN:** conditional BCE on `P(y > r_k | y > r_{k-1})`. Chaining the conditionals
  guarantees rank consistency (`P(y>r_1) ≥ P(y>r_2) ≥ ...`) by construction.

**Check:** the predicted rank distribution should be sensible (roughly unimodal), and you
should report MAE over ranks and quadratic weighted kappa, not accuracy.

### Segmentation

**Default:** per-pixel cross-entropy (or BCE for binary masks).

**Leave it when:**

- the foreground is rare -> Dice `1 - (2|X∩Y| + s)/(|X| + |Y| + s)`, Tversky, or a
  CE+Dice combo. Dice optimizes overlap directly and ignores true negatives.
- boundaries are the metric -> boundary loss or a distance-weighted CE.
- many classes with very different sizes -> generalized Dice (weights classes by inverse
  volume).

**Check:** the empty-mask case (Dice is `0/0`), `ignore_index` pixels, and per-class IoU.
Dice's gradient is unstable when `|X| + |Y|` is tiny; the smoothing constant `s` is what
keeps it finite.

### Detection

**Default:** classification loss (CE or focal) + box regression (L1 / smooth L1 / IoU family)
per assigned anchor or query.

**Leave it when:**

- boxes are the whole story -> `1 - IoU`, but note IoU has zero gradient for disjoint boxes;
  GIoU adds the enclosing-box penalty, DIoU/CIoU add center distance and aspect ratio.
- background dominates -> focal (RetinaNet) or hard-negative mining.
- the metric is mAP -> the assignment rule and NMS matter more than the loss. Ablate them.

**Check:** the box loss on small objects (it is scale-dependent), and the classification
loss on the hardest negatives.

### Ranking

**Default:** pointwise regression or CE on relevance.

**Leave it when:**

- order is the product -> pairwise. RankNet is BCE on `σ(s_i - s_j)` with target
  `1{i above j}`; its gradient weight `λ_ij = ρ(1 - σ(s_i - s_j))` is small for already
  correct pairs.
- the metric is NDCG -> LambdaRank multiplies `λ_ij` by `|ΔNDCG|` for swapping the pair.
  That is the metric's gradient pushed through the ordering.
- the list is the unit -> listwise softmax over items (ListNet) or an NDCG surrogate.

**Check:** group by query. Never average a per-item loss across queries; average the
per-query metric and report it with the random baseline.

### Retrieval / metric learning

**Default:** InfoNCE (contrastive with in-batch negatives) or triplet with margin.

**Leave it when:**

- you have labels -> supervised contrastive (positives are all same-class samples).
- you need hard negatives -> semi-hard triplet mining (FaceNet's margin is `α = 0.2`).
- the batch is small -> memory bank or queue (MoCo-style), because InfoNCE's quality comes
  from the number of negatives.

**Check:** recall@k / mAP, not the loss. Mining strategy changes the result more than the
loss formula does. Temperature `τ` decides how much the hardest negatives dominate.

### Language modelling

**Default:** token CE, mean over the target tokens (mask the prompt).

**Leave it when:**

- you care about full-sequence likelihood -> sum the token log-probs and divide by length
  only for reporting.
- you want calibration -> label smoothing hurts it; temperature-scale after training.
- you are aligning to preferences -> after SFT, a reward model (Bradley-Terry,
  `-log σ(r_w - r_l)`) plus a policy objective with a KL penalty (PPO), or DPO, which
  skips the reward model:
  `-log σ(β log π(y_w|x)/π_ref(y_w|x) - β log π(y_l|x)/π_ref(y_l|x))`.
  SimPO drops the reference model and length-normalizes:
  `-log σ(β/|y_w| log π(y_w) - β/|y_l| log π(y_l) - γ)`.

**Check:** the token mask, the per-token vs per-sequence reduction, and for alignment the
implicit reward `β log π/π_ref` and the KL budget.

### Reinforcement learning

**Default:** policy gradient `-E[A log π(a|s)]` + value loss (MSE/Huber) + entropy bonus.

**Leave it when:**

- value-based -> TD error. DQN clips it to `[-1, 1]`, which is exactly Huber with `δ=1`.
- the value is noisy -> double Q to fight maximization bias.
- you are offline -> a conservative or implicit value loss (BCQ, CQL, IQL).

**Check:** the reward you actually return, not the proxy you log. Reward shaping changes
the optimal policy; so does a bad value estimate.

### Generative models

**Default:** the model's likelihood, i.e. the same rule as everything else.

- Autoregressive: token CE (discrete) or Gaussian NLL (continuous).
- VAE: ELBO = reconstruction NLL + `KL(q(z|x) || p(z))`. The reconstruction term is the
  likelihood you choose (MSE = Gaussian with fixed variance; BCE = Bernoulli). `β-VAE`
  scales the KL.
- Diffusion: DDPM's simplified objective is `ε`-MSE, which is a weighted ELBO with the
  per-timestep coefficient dropped. Predicting `x0` or `v` instead of `ε` changes the
  weighting per timestep.
- GAN: the minimax objective, with `-log D(G(z))` for the generator in practice.

**Check:** the loss is not comparable across likelihoods; use bits/dim or the downstream metric.

### Probabilistic forecasting

**Default:** a proper scoring rule. Log score for densities, CRPS for full forecasts,
pinball for quantiles, Brier for events.

**Why:** CRPS is `∫ (F(x) - 1{y ≤ x})² dx`, equal to `E|X - y| - 0.5 E|X - X'|`, and it is
the integral of the quantile loss over all levels. It is strictly proper but more robust
than the log score when one observation lands in a tail.

**Check:** reliability diagrams, and whether `σ` collapsed to zero.

### Distillation

**Default:** KL on soft targets at temperature `T`, multiplied by `T²` so the gradient scale
does not collapse as `T` grows (Hinton et al.).

**Leave it when:** you want feature-level transfer -> MSE on normalized hidden states, or
attention transfer. Reward distillation for alignment is the same idea with a scalar target.

**Check:** the student's calibration, and that the teacher's soft targets are not already
saturated (temperature exists for that).

### Multi-task

**Default:** a weighted sum, but the weights are the whole design.

- **Uncertainty weighting** (Kendall et al. 2018): `Σ L_i/(2σ_i²) + log σ_i`, with `σ_i`
  learned. It down-weights noisy tasks; it does not equalize learning speed.
- **GradNorm** (Chen et al. 2018): set a target gradient norm per task from its relative
  training rate `r_i = L̃_i/L̃_i(0)`, update `w_i ← w_i + α(G_i - Ḡ r_i^α)`, and renormalize
  `Σ w_i = T`.
- **PCGrad** (Yu et al. 2020): if `g_i · g_j < 0`, remove the conflicting component
  `g_i ← g_i - (g_i·g_j/‖g_j‖²) g_j`.
- **Task sampling** is a weight too, and often the cheapest one to tune.

**Check:** per-task metrics on a shared held-out set, and the gradient norm ratio between
tasks at several points in training.

## Custom loss design

You need a custom loss when what you care about is not a standard likelihood: a metric, a
constraint, a business cost, a balance between tasks. The method is a loop, not a flash of
inspiration.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The custom loss design loop: goal, likelihood, minimizer check, gradient check, stable implementation with a toy test, ablation, then back to the likelihood when a term does not pay for itself.">
<defs><marker id="p181r3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="90" y="10" width="300" height="30" rx="5"/><text x="240" y="29.5" text-anchor="middle">1 · what should go down?</text>
<rect class="bx" x="90" y="54" width="300" height="30" rx="5"/><text x="240" y="73.5" text-anchor="middle">2 · write p(y|f)</text>
<rect class="bx" x="90" y="98" width="300" height="30" rx="5"/><text x="240" y="117.5" text-anchor="middle">3 · minimizer check</text>
<rect class="bx" x="90" y="142" width="300" height="30" rx="5"/><text x="240" y="161.5" text-anchor="middle">4 · gradient check</text>
<rect class="bx" x="90" y="186" width="300" height="30" rx="5"/><text x="240" y="205.5" text-anchor="middle">5 · stable code + toy test</text>
<rect class="bxo" x="90" y="230" width="300" height="30" rx="5"/><text x="240" y="249.5" text-anchor="middle">6 · ablate on the real metric</text>
<path class="ln" d="M240,40 V52" marker-end="url(#p181r3)"/>
<path class="ln" d="M240,84 V96" marker-end="url(#p181r3)"/>
<path class="ln" d="M240,128 V140" marker-end="url(#p181r3)"/>
<path class="ln" d="M240,172 V184" marker-end="url(#p181r3)"/>
<path class="ln" d="M240,216 V228" marker-end="url(#p181r3)"/>
<path class="ln dash" d="M390,245 H420 V69 H394" marker-end="url(#p181r3)"/>
<text class="s m" x="428" y="160">repeat</text>
</svg>
<figcaption>The design loop. Step 6 sends you back to step 2 whenever a term does not pay for itself.</figcaption>
</figure>

### Ten principles

1. **Start from a likelihood or a proper score.** If you can write `p(y | f)` or name a
   strictly proper scoring rule, the loss is `-log p` or the score, and you inherit all of
   its theory. If you cannot, you are designing a heuristic: fine, but say so and test it
   harder, because it has no minimizer guarantee.

2. **Check the minimizer before you train.** What constant prediction minimizes
   `E[ℓ(c, y)]`? On a tiny two-point dataset, solve it by hand. If the answer is not the
   behavior you want, no amount of training will fix it. This one check catches most bad
   custom losses.

3. **Check the gradient on the logits.** Plot `∂ℓ/∂z` against `z` for `y=1` and `y=0`.
   Look for: correct sign, no vanishing in the region where the model is wrong, no
   explosion in the region where it is right, and comparable scale across terms.

4. **Know the units.** A loss is defined up to a positive scale, but the optimizer is not:
   scale changes the effective learning rate. Normalize per term, and state what one unit
   of each term means.

5. **Reduce and normalize on purpose.** Per example, per token, per class, per positive?
   `sum` makes the gradient grow with batch size; `mean` over all positions under-weights
   real tokens when there is padding; weighted means divide by the sum of weights. Masked
   mean is `(ℓ * mask).sum() / mask.sum().clamp_min(1)`.

6. **Decompose and balance.** One term per goal. Log every term separately. If two terms
   always move together, they are one term. If one term's gradient is 1000× the other's,
   the smaller one is decoration.

7. **Design for the noise you have.** Bounded losses (Huber, GCE, NCE) reduce the influence
   of outliers and label errors. The theoretical property is symmetry: for a symmetric
   loss, the minimizer under symmetric label noise is still the clean optimum. Check it,
   don't assume it.

8. **Align with the metric, or admit the surrogate.** For non-decomposable metrics (F1,
   IoU, NDCG, mAP) there is no per-example loss equal to the metric. Use a tight surrogate
   (Dice for IoU, Lovász-Softmax for IoU, LambdaRank for NDCG), or learn the metric's
   gradient (MetricOpt). Report both the surrogate and the metric.

9. **Be numerically boring.** `log_softmax` instead of `log(softmax)`, `log1p(-p)` instead
   of `log(1-p)`, `xlogy` for `0 log 0`, `clamp_min` in denominators, and compute the loss in
   fp32 under AMP. A clamp that hides a NaN is a bug with a lid on it.

10. **Validate like a hypothesis.** Toy test (can a tiny model fit separable data?), unit
    test (known inputs, known outputs, gradient-check against autograd), ablation (each
    term on/off), seeds (loss deltas are often smaller than seed noise), failure cases
    (empty masks, all-negative batches, longest sequences), and calibration.

### A worked example: imbalanced defect segmentation

512×512 images, defects on average 0.3% of pixels, many images with no defect at all, metric
= per-class IoU.

- **Step 0, output:** per-pixel probability -> segmentation.
- **Step 1, likelihood:** Bernoulli per pixel -> BCE. The likelihood is not the problem.
- **Step 2, minimizer:** BCE's optimum is the true conditional probability, which is what
  we want. So far so good.
- **Step 3, gradient:** the background pixels outnumber the defect pixels about 300:1, and
  the summed gradient is dominated by background. BCE is proper but the *expected update* is
  not aimed at the mask.
- **Step 4, weights:** a positive weight of ~300 balances the two classes. This is now a
  prior change: the model predicts for a balanced world. If you need the true posterior,
  subtract `log 300` from the positive logit at inference.
- **Step 5, metric:** the metric is IoU, so add Dice. `L = 0.5·BCE_w + 0.5·Dice` is the
  standard combo. Dice is not proper, but it is the metric's surrogate.
- **Step 6, validate:** ablate BCE vs Dice vs combo, report per-class IoU, handle the empty
  mask explicitly (Dice = 1 when both are empty, else 0 when the prediction is empty), and
  tune the threshold on validation against the cost of false negatives.

The lesson: the loss was "wrong" at steps 3-5 even though the likelihood at step 1 was
right. Debug the objective in that order, not by trying losses at random.

### Balancing several losses

<figure class="dg">
<svg viewBox="0 0 480 160" role="img" aria-label="Three levels of multi-task balancing: fixed weights, learned uncertainty weights, and gradient-level balancing with GradNorm or PCGrad.">
<text class="h" x="14" y="20">Balancing several losses</text>
<rect class="bx" x="10" y="32" width="148" height="118" rx="6"/>
<text x="84" y="52" text-anchor="middle">fixed weights</text>
<text class="s m" x="84" y="78" text-anchor="middle">Σ wᵢ Lᵢ</text>
<text class="s m" x="84" y="102" text-anchor="middle">wᵢ is a knob</text>
<text class="s m" x="84" y="120" text-anchor="middle">units matter</text>
<text class="s m" x="84" y="138" text-anchor="middle">cheap, fragile</text>
<rect class="bx" x="166" y="32" width="148" height="118" rx="6"/>
<text x="240" y="52" text-anchor="middle">uncertainty</text>
<text class="s m" x="240" y="78" text-anchor="middle">Lᵢ/2σᵢ²+logσᵢ</text>
<text class="s m" x="240" y="102" text-anchor="middle">σᵢ learned</text>
<text class="s m" x="240" y="120" text-anchor="middle">noisy → less weight</text>
<text class="s m" x="240" y="138" text-anchor="middle">not slowed down</text>
<rect class="bx" x="322" y="32" width="148" height="118" rx="6"/>
<text x="396" y="52" text-anchor="middle">gradient</text>
<text class="s m" x="396" y="78" text-anchor="middle">‖gᵢ‖ → target</text>
<text class="s m" x="396" y="98" text-anchor="middle">gᵢ⊥gⱼ on conflict</text>
<text class="s m" x="396" y="122" text-anchor="middle">GradNorm · PCGrad</text>
<text class="s m" x="396" y="140" text-anchor="middle">fixes conflict</text>
</svg>
<figcaption>Three levels of multi-task balancing: the value, the noise, the gradient. Use the cheapest one that fixes the observed failure.</figcaption>
</figure>

The decision between them:

```text
losses have different units / scales       -> normalize, then fixed weights
one task is intrinsically noisier           -> uncertainty weighting
one task learns much faster and dominates  -> GradNorm (target ratios) or task sampling
gradients point in opposite directions      -> PCGrad
one task is only auxiliary                 -> a small weight, and ablate it
```

Uncertainty weighting is often mistaken for a balancer. It is not: it learns the *noise*
level, so a hard but low-noise task keeps a high weight. If the problem is "task A trains
much faster", use GradNorm or sampling.

### The catalogue

| Loss | NLL of / rule | Minimizer | Reach for it when | Watch out |
|---|---|---|---|---|
| MSE | Gaussian | mean | clean regression | outliers, units |
| MAE | Laplace | median | robust regression | flat gradient at 0, slow |
| Huber | Gaussian core, linear tail | mean -> median as δ -> 0 | regression with outliers | δ is in target units |
| Pinball | asymmetric Laplace | q-quantile | quantile, asymmetric cost | quantile crossing |
| Poisson NLL | Poisson | λ | count targets | log link, overdispersion |
| BCE | Bernoulli | true p | binary, multi-label | reduction, `pos_weight` |
| CE | categorical | true p | multi-class | logits not probs, `ignore_index` |
| Label-smoothed CE | none (regularized) | capped confidence | noisy labels, teachers | calibration |
| Focal | none | less confident, tilted | extreme imbalance | not proper, γ and α |
| GCE | interpolation CE-MAE | robust | noisy labels | q |
| Dice | none | perfect overlap | segmentation metric | unstable, not proper |
| IoU / GIoU | none | best overlap | box regression | IoU plateaus when disjoint |
| Triplet | none | margin satisfied | embeddings | mining matters more |
| InfoNCE | categorical over negatives | density ratio | retrieval, contrastive | τ, batch size |
| RankNet | pairwise Bernoulli | correct order | ranking | group by query |
| Bradley-Terry | pairwise Bernoulli on rewards | correct order | reward models | reward scale |
| DPO | implicit reward difference | KL-regularized optimum | alignment | β, reference model |
| ELBO | variational bound | maximum likelihood | VAE | posterior collapse |
| ε-MSE | weighted diffusion ELBO | denoiser | diffusion | per-t weighting |
| TD / Huber | none (bootstrapped) | Q* | RL | target network, clip |
| CRPS | proper score | true forecast | probabilistic forecasting | more robust than log score |

### Anti-patterns

- A loss with terms you never log separately. When it stalls you cannot tell which term is flat.
- Tuning loss weights on the test set. They are hyperparameters; use validation.
- "Optimizing accuracy" with a proxy that is not one (accuracy is piecewise constant; use a
  calibrated surrogate and then the decision rule).
- MSE on probabilities through a sigmoid. The gradient vanishes exactly when the model is
  confidently wrong.
- `mean` over padded tokens, or over a batch of variable-length sequences.
- Stacking class weights + focal + resampling. That is the same imbalance counted three times.
- Clamping to stop a NaN instead of finding it (`log(0)`, `sqrt(0)`, division by an empty mask).
- Reporting a loss value as if it were a probability, with no calibration step.
- Changing the reduction and the learning rate independently.
- A `detach()` in a custom loss that silently removes a term from the gradient.

### Gotchas that bite

- PyTorch `CrossEntropyLoss` takes **logits**; `NLLLoss` takes **log-probabilities**. A double
  softmax is a silent bug: the loss still goes down, just to the wrong place.
- Weighted `CrossEntropyLoss` with `reduction='mean'` divides by the sum of the weights of the
  target classes, not by the number of samples.
- `ignore_index` defaults to `-100`. `nan` in a target is not ignored.
- Focal implementations that use `p` instead of `log p` overflow on `log(1-p)`; use
  `log_softmax` and `log1p(-p)`.
- Dice on an empty mask is `0/0`. Define it explicitly.
- AMP: the loss can underflow in fp16; compute it in fp32.
- `reduction='none'` plus a masked mean is the only correct masked reduction.
- `pos_weight` and class weights change the implied decision threshold; document it.
- In-place operations on the logits can break autograd.

## Recall

1. What is the first check on a new loss, before any training?
2. Why is focal loss not a proper scoring rule, and what do you do if you need probabilities?
3. You add `pos_weight=10` to BCE on a 1% positive class. What happened to the implied threshold?
4. Two tasks share a backbone and one dominates. Give two different fixes and say when each applies.
5. When is Dice a better training loss than CE, and when is it worse?

<details><summary>Answers</summary>

1. Find the constant prediction that minimizes the expected loss. If it is not what you
   want the model to do when it has no information, the loss is wrong.
2. Focal multiplies CE by `(1-p_t)^γ`, a weight that depends on the prediction, so the
   optimum is a tilted, less confident distribution rather than the true posterior.
   Train with focal if it helps, then recalibrate (temperature or isotonic) on held-out
   data before you report probabilities.
3. The optimum becomes `q ∝ 10·p` for the positive class, i.e. the model is calibrated for
   a world with ten times more positives. The threshold moved down; subtract `log 10` from
   the positive logit (or retune the threshold) to recover the original posterior.
4. If the losses have different units or noise levels, use uncertainty weighting
   (`Σ L_i/(2σ_i²) + log σ_i`) or normalize them. If the gradients conflict
   (`g_i·g_j < 0`), use PCGrad. If one task simply learns faster, use GradNorm's target
   ratios or change task sampling.
5. Dice is better when the metric is overlap and the foreground is rare. It is worse when
   masks are small or noisy (the denominator is unstable), when you need calibrated
   probabilities (Dice is not proper), and when true negatives matter. The CE+Dice combo is
   usually the best of both.

</details>

## References

1. d2l, [Maximum Likelihood](https://d2l.ai/chapter_mdl-probability-statistics/mdl-maximum-likelihood.html) — every standard loss as a negative log-likelihood.
2. Banerjee, Merugu, Dhillon, Ghosh, [Clustering with Bregman Divergences](https://www.jmlr.org/papers/volume6/banerjee05b/banerjee05b.pdf), JMLR 2005 — exponential families and their matching Bregman divergences.
3. Gneiting & Raftery, [Strictly Proper Scoring Rules, Prediction, and Estimation](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf), JASA 2007.
4. Szegedy et al., [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567), CVPR 2016 — label smoothing and the bounded CE gradient.
5. Lin et al., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002), ICCV 2017.
6. Cui et al., [Class-Balanced Loss Based on Effective Number of Samples](https://arxiv.org/abs/1901.05555), CVPR 2019.
7. Ben-Baruch et al., [Asymmetric Loss for Multi-Label Classification](https://arxiv.org/abs/2009.14119), ICCV 2021.
8. Milletari et al., [V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation](https://arxiv.org/abs/1606.04797), 3DV 2016 — the Dice loss.
9. Rezatofighi et al., [Generalized Intersection over Union](https://arxiv.org/abs/1902.09630), CVPR 2019.
10. Schroff, Kalenichenko, Philbin, [FaceNet](https://arxiv.org/abs/1503.03832), CVPR 2015.
11. van den Oord, Li, Vinyals, [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748), 2018 — InfoNCE.
12. Burges et al., [Learning to Rank using Gradient Descent](https://icml.cc/Conferences/2005/proceedings/papers/012_LearningToRank_BurgesEtAl.pdf), ICML 2005 — RankNet and LambdaRank.
13. Chen et al., [GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks](https://arxiv.org/abs/1711.02257), ICML 2018.
14. Yu et al., [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782), NeurIPS 2020 — PCGrad.
15. Kendall, Gal, Cipolla, [Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics](https://arxiv.org/abs/1705.07115), CVPR 2018.
16. Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290), NeurIPS 2023.
17. Meng, Xia, Chen, [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734), NeurIPS 2024.
18. Elkan, [The Foundations of Cost-Sensitive Learning](https://ijcai.org/proceedings/2001/0133.pdf), IJCAI 2001.
19. Zhang & Sabuncu, [Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels](https://arxiv.org/abs/1805.07836), NeurIPS 2018.
20. Hinton, Vinyals, Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015.
21. Kingma & Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), ICLR 2014.
22. Ho, Jain, Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), NeurIPS 2020.
23. Mnih et al., [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236), Nature 2015.
24. Shi, Cao, Raschka, [Deep Neural Networks for Rank-Consistent Ordinal Regression Based On Conditional Probabilities](https://arxiv.org/abs/2111.08851), 2021 — CORN.
25. Huang et al., [MetricOpt: Learning to Optimize Black-Box Evaluation Metrics](https://arxiv.org/abs/2104.02523), CVPR 2021.
