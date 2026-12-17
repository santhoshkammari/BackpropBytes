# Loss Functions

## Idea

Loss function turns "how wrong?" into one number, and optimizer only makes that number smaller. The loss you pick is a statement about your data's noise — change loss, change model.

## Picture

```mermaid
flowchart TD
  T["What is the task?"] --> R["Regression"]
  T --> C["Classification"]
  T --> E["Embeddings and similarity"]
  R -->|"clean data"| MSE["MSE: Gaussian noise, fits mean"]
  R -->|"outliers likely"| HUB["Huber or MAE: Laplace noise, fits median"]
  R -->|"need intervals"| Q["Quantile (pinball) loss"]
  C -->|"two classes"| BCE["BCE with logits"]
  C -->|"many classes"| CE["Cross-entropy with logits"]
  C -->|"flood of easy negatives"| FL["Focal loss"]
  E --> CON["Contrastive, triplet, InfoNCE"]
```

## The Confession

Used same loss function for everything way too long. Regression? MSE. Classification? Cross-entropy. No thought about why. Copied tutorial, loss went down, moved on. Like cooking with only salt — seasoning exists, spice rack missing.

Then came dataset with handful of corrupted labels — sensor readings entered in wrong units. Predictions went wild. Loss huge, model bent itself into knots to fit five garbage points out of ten thousand. Realization hit: loss function not detail. It defines what model tries to become. **Change loss, change model.** Here dive.

A **loss function** takes prediction and ground truth, outputs one number: how wrong? Optimizer has one job: make number smaller. Training loop. Hidden part: loss encodes philosophy of "wrong." Same architecture, same data, same optimizer. Train one with squared error, one with absolute error. Get different models. Not randomness. Different weighting of mistakes.

## The Landscape Metaphor

Picture loss function as landscape — mountains, valleys, ridges. Every parameter setting marks one location. Altitude at location = loss value. Training = optimizer hiking downhill toward lowest valley.

Key point: **loss function not only measures terrain. It creates terrain.** Swap MSE for MAE, geography changes. Smooth bowl becomes sharp creases. One deep valley may split into ridge with two paths. Same optimizer, different world. Choice of loss sculpts mountains.

Keep this landscape metaphor throughout. "Smooth gradients near optimum" means valley floor slopes gently, hiker takes small precise steps to exact bottom. "Constant regardless of error size" means terrain keeps same steepness everywhere, hiker charges full speed near floor too, overshoots, oscillates.

## A Tiny Prediction Problem

Need running example. Imagine tiniest house price predictor. Three houses, three predictions. Model looked at each house and guessed price:

```text
House A:  true price = $200k,  predicted = $210k,  error = +$10k
House B:  true price = $350k,  predicted = $340k,  error = -$10k
House C:  true price = $180k,  predicted = $400k,  error = +$220k
```

Houses A and B have reasonable errors — off by $10k in opposite directions. House C is disaster. Maybe model confused cottage with mansion, maybe label is wrong — someone entered $180k instead of $380k. Either way, $220k error sits there. How loss handles it decides what kind of model we get.

Every loss function below hits same three houses. Watch response to outlier in House C. Personality shows.

## Mean Squared Error — The Judge Who Hates Big Mistakes

MSE usually comes first. Square each error. Average results.

```text
MSE = (1/n) × Σ(yᵢ - ŷᵢ)²
```

Apply it to three houses.

```text
House A:  (10)²   =    100
House B:  (-10)²  =    100
House C:  (220)²  = 48,400

MSE = (100 + 100 + 48,400) / 3 = 16,200
```

Look at result. Houses A and B contribute 200 total. House C contributes 48,400. One sample out of three drives 99.6% of loss. If optimizer can reduce one error, it pours effort into House C, even if A and B get worse. Squaring causes this. Error 220 is not 22 times worse than error 10 — it is **484 times worse**. MSE shouts: fix biggest mistakes first.

When data is clean and errors are roughly symmetric — many small near zero, few large — this is good. Model attacks worst predictions and converges fast.

Gradient tells same story. Partial derivative of squared error with respect to prediction is 2(ŷ - y) — linear in error. Bigger errors give bigger gradients, then bigger parameter updates. Great when big errors are real mistakes. Catastrophic when big errors come from corrupted data model should ignore.

### The Gaussian Secret Hiding Inside MSE

Most tutorials bury this, but it changes everything. Minimizing MSE is mathematically identical to **maximum likelihood estimation under assumption that errors follow Gaussian (normal) distribution.**

Setup: assume true relationship is y = f(x) + ε, where ε is random noise from Gaussian distribution N(0, σ²). Probability of observing target y given model prediction ŷ is:

```text
P(y | ŷ) = (1 / √(2πσ²)) × exp(-(y - ŷ)² / (2σ²))
```

For all data points, assume independence. Total probability — likelihood — is product of individual probabilities. We want predictions that make observed data most probable. Take logarithm because products become sums and maximization gets easier:

```text
log P(data | model) = -1/(2σ²) × Σ(yᵢ - ŷᵢ)² + constant
```

Maximizing this equals minimizing Σ(yᵢ - ŷᵢ)². That is MSE.

So every time you use MSE, model hears: "Noise in data is Gaussian — symmetric, near zero, light tails." If belief is roughly true, MSE is statistically optimal. If wrong — heavy tails or corrupted labels — you optimize fantasy, and model contorts itself to fit fantasy.

Used MSE for years without seeing this link. Once it clicked, view changed. Loss not measuring tool. Loss is statistical assumption.

## Mean Absolute Error — The Stoic Judge

MAE takes different stance. Instead of squaring errors, take absolute value.

```text
MAE = (1/n) × Σ|yᵢ - ŷᵢ|
```

Same three houses.

```text
House A:  |10|   =  10
House B:  |-10|  =  10
House C:  |220|  = 220

MAE = (10 + 10 + 220) / 3 = 80
```

House C still dominates, but less. It contributes 220 of 240 — about 92% of loss. MSE gave 99.6%. MAE cares less about outlier. Error 220 is 22 times worse than error 10 — exactly 22 times, no amplification. Outlier cannot hijack whole gradient signal.

Statistical link mirrors MSE. Minimizing MAE equals maximum likelihood under **Laplace distribution** — like Gaussian with heavier tails and sharper peak. Gaussian makes large errors very unlikely. Laplace allows them more easily. If data has wild errors — sensor glitches, labeling mistakes, fat-tailed noise — Laplace fits reality better, and MAE becomes optimal.

Useful insight: MSE fits conditional **mean** of y|x. MAE fits conditional **median**. For symmetric distributions, same point. For skewed or heavy-tailed ones, median is more robust — extreme values drag it less. MAE gives that robustness automatically.

Tradeoff lives in gradients. Derivative of |x| is step function: +1 when x is positive, -1 when x is negative, undefined at zero. Gradient ignores distance from right answer. Off by $100k or $0.001, same magnitude. In landscape terms, slope stays constant everywhere. Hiker charges downhill, overshoots floor, turns back, overshoots again. Convergence near optimum gets noisy and imprecise. Adam smooths some of this, but MSE stays friendlier near bottom.

## Huber Loss — The Diplomat

Once MSE-MAE tradeoff is clear, next question appears: can we get both? Smooth precise convergence near optimum like MSE, plus outlier resistance like MAE?

Peter Huber asked this in 1964. Answer carries his name. Huber loss is quadratic for small errors and linear for large ones, with parameter δ setting crossover point:

```text
Huber(y, ŷ) =
  0.5 × (y - ŷ)²             if |y - ŷ| ≤ δ
  δ × (|y - ŷ| - 0.5 × δ)    if |y - ŷ| > δ
```

With δ = 15 (in thousands), same three houses:

```text
House A:  |10| ≤ 15  → 0.5 × 10²  = 50       (quadratic zone)
House B:  |10| ≤ 15  → 0.5 × 10²  = 50       (quadratic zone)
House C:  |220| > 15 → 15 × (220 - 7.5) = 3,187.5  (linear zone)
```

Compare with MSE: House C alone was 48,400. Here outlier contribution drops 93%. But Houses A and B still get smooth quadratic treatment, so convergence near optimum stays precise.

Landscape view: Huber makes smooth bowl near valley floor like MSE, then flattens into gentle constant-slope planes far from center like MAE. Hiker gets precise footing where it matters and does not get dragged away by distant distortions.

δ encodes definition of outlier. Too small, everything becomes outlier — MAE with extra steps. Too large, nothing becomes outlier — MSE with wasted hyperparameter. Practical start: set δ to median absolute deviation of residuals, then tune. PyTorch's `nn.HuberLoss(delta=1.0)` works well when targets are standardized to unit variance. In reinforcement learning, especially DQN, Huber loss — also called **smooth L1 loss** — is default because TD-error targets are noisy.

Reach for Huber when data may contain few bad labels but MSE-style convergence still matters. Diplomat of regression losses — balanced, practical, rarely bad choice.

## Crossing into Probability — Binary Cross-Entropy

Need new running example. House price predictor outputs number. Classifier outputs probability. Different world, different loss.

Imagine spam model. It looks at email and predicts probability of spam. Three emails:

```text
Email 1:  actually spam,    model says 95% spam   → confident and correct
Email 2:  actually not spam, model says 10% spam   → confident and correct
Email 3:  actually spam,    model says 3% spam     → confident and WRONG
```

How score this? MSE on probabilities fails — it would not punish Email 3 enough. Model said "3% chance this is spam" and email *was* spam. Small mistake? No. Catastrophic confidence failure.

Think like betting. Before answer appears, model places bet on each email. For Email 1, it bet 95% on spam, and spam was correct — it assigned 0.95 to reality. For Email 3, it bet 3% on spam, and spam was correct — it assigned only 0.03 to reality. Need loss that rewards high bets on truth and crushes confident wrong bets.

Define pₜ as probability model assigned to what actually happened:

```text
Email 1:  pₜ = 0.95   (assigned 95% to the correct outcome: spam)
Email 2:  pₜ = 0.90   (assigned 90% to the correct outcome: not spam)
Email 3:  pₜ = 0.03   (assigned 3% to the correct outcome: spam)
```

Good model makes pₜ large for every sample. We want to maximize it. But products of probabilities get tiny fast, so maximize becomes numerically ugly. Take negative logarithm and minimize instead:

```text
Email 1:  -log(0.95) = 0.05    barely any loss
Email 2:  -log(0.90) = 0.11    small loss
Email 3:  -log(0.03) = 3.51    enormous loss
```

Email 3 loss is 70 times Email 1 loss. Not because model was merely wrong — 50% and wrong would be smaller problem — but because model was confident and wrong. It said "almost certainly not spam" about spam. Log gives exact penalty structure we need.

Standard form, where y ∈ {0, 1} and p is predicted probability of class 1:

```text
BCE = -[y · log(p) + (1-y) · log(1-p)]
```

When y = 1, first term activates: -log(p). When y = 0, second term activates: -log(1-p). Either way, computation is -log(pₜ) — negative log of probability assigned to truth. That is binary cross-entropy.

## Why Logarithm? The Information Surprise

Log in cross-entropy confused me long time. Looked like arbitrary math convenience. Not so. Logarithm does something deep.

In information theory, -log(p) measures **surprise** — how shocked you should be when event with probability p happens. High-probability event? Little surprise: -log(0.99) ≈ 0.01. Coin flip? Medium surprise: -log(0.5) ≈ 0.69. Nearly impossible event? Huge surprise: -log(0.01) ≈ 4.6.

Surprise function has two critical properties. First, zero when you are perfectly certain and correct (p = 1 → -log(1) = 0). Second, it goes to infinity as confidence in wrong answer goes to infinity (p → 0 → -log(p) → ∞). No upper bound on punishment for confident wrong predictions.

Asymmetry matters. Improve from p = 0.95 to p = 0.99, loss drops from 0.05 to 0.01 — only 0.04. Improve from p = 0.01 to p = 0.05, loss drops from 4.6 to 3.0 — 1.6. Model gets 40 times more reward for rescuing terrible prediction than polishing good one. Correct behavior. Classifier saying "98% class A" when answer is B deserves far more punishment than one saying "55% class A."

Log also gives clean math: it turns product of probabilities (likelihood) into sum (log-likelihood). Products of many small numbers underflow to zero in floating-point arithmetic. Sums of logs stay manageable. That is why batches with thousands of samples do not collapse into numerical noise.

### The Likelihood Connection

Cross-entropy and maximum likelihood are same thing wearing different hats. If model predicts P(y=1|x) = p for each sample, likelihood of all observed labels is:

```text
L = Π pᵢ^yᵢ × (1-pᵢ)^(1-yᵢ)
```

Take negative log:

```text
-log L = -Σ [yᵢ · log(pᵢ) + (1-yᵢ) · log(1-pᵢ)]
```

That is sum of binary cross-entropies across samples. Minimizing BCE *is* maximum likelihood estimation. Not analogy. Not inspiration. Identity. Every time you train classifier with cross-entropy, you fit Bernoulli distribution to each data point and find parameters that make observed labels most probable. Once you see loss through likelihood lens, whole machinery of statistical inference connects to it — confidence intervals, hypothesis tests, model comparison.

## Categorical Cross-Entropy and KL Divergence

Binary cross-entropy handles two classes. For K classes, same principle scales. True label becomes one-hot vector. Model outputs probability distribution over K classes via softmax. Loss is:

```text
CE = -Σₖ yₖ · log(pₖ)
```

Because y is one-hot, all terms vanish except true class term. Loss collapses to -log(p_correct) — negative log of probability model gave right answer. Spam classifier becomes ten-class email categorizer: if model gives 0.9 to correct category, loss is 0.105. If it gives 0.01, loss is 4.605.

Deeper result connects cross-entropy to core idea from information theory. Cross-entropy between true distribution P and model distribution Q decomposes as:

```text
H(P, Q) = H(P) + D_KL(P ‖ Q)
```

H(P) is entropy of true distribution — for hard one-hot labels, zero. D_KL(P ‖ Q) is **Kullback-Leibler divergence**, measuring how different Q is from P in information-theoretic terms. Because H(P) stays constant with respect to model parameters, minimizing cross-entropy equals minimizing KL divergence. Model distribution moves as close as possible to true distribution under information theory's natural distance.

This equality chain matters: **minimizing cross-entropy = maximizing likelihood = minimizing KL divergence**. Three frameworks, one operation. Lens changes, gradients do not. Optimum does not. Multiple views help explain why methods work.

### Sparse vs Dense Labels

Same math, different input format. Dense cross-entropy expects one-hot labels: `[0, 0, 1, 0, 0]`. Sparse expects integer index: `2`. Computation is identical — both look up -log(p_correct). Use sparse when class count is large. ImageNet has 1,000 classes — storing 999 zeros per sample wastes memory. PyTorch's `nn.CrossEntropyLoss` takes integer labels by default. TensorFlow names split explicitly: `CategoricalCrossentropy` vs `SparseCategoricalCrossentropy`.

## The Numerical Landmine and the Logits Trick

Practical trap hits almost every deep learning practitioner once. Log in cross-entropy means log(0) = -∞. If model predicts exactly p = 0 or p = 1 — sigmoid or softmax can reach this through floating-point rounding — loss becomes infinite and training blows up into NaN.

Naive fix: clamp predictions away from 0 and 1:

```python
eps = 1e-7
pred = torch.clamp(pred, eps, 1 - eps)
loss = -(y * torch.log(pred) + (1 - y) * torch.log(1 - pred))
```

This works, but cost exists. Gradients near boundaries get distorted, and sigmoid plus log still run as separate floating-point operations, losing precision at extremes.

Proper fix: never compute activation and log separately. PyTorch's `F.binary_cross_entropy_with_logits` takes **raw logits** — values before sigmoid — and fuses sigmoid + log into one numerically stable operation using identity:

```text
-log(sigmoid(z)) = log(1 + e⁻ᶻ) = softplus(-z)
```

This never computes sigmoid explicitly, so it never creates 0.0 or 1.0 that would explode log. Same idea holds for multi-class: `nn.CrossEntropyLoss` takes raw logits and computes softmax + log internally with log-sum-exp trick.

```python
# CORRECT: always pass raw logits
loss_bce = F.binary_cross_entropy_with_logits(logits, labels)
loss_ce  = F.cross_entropy(logits, integer_labels)

# DANGEROUS: separate activation then loss
probs = torch.sigmoid(logits)
loss = F.binary_cross_entropy(probs, labels)  # can produce NaN
```

#### The Rule

If you ever write `torch.sigmoid()` or `F.softmax()` and then separate loss computation, stop. Refactor. `_with_logits` variants and `CrossEntropyLoss` exist because fused computation is mandatory, not optional. Only safe way to handle extreme logits without numerical catastrophe. Input logit 100 makes sigmoid(100) ≈ 1.0 in float32, then log(1 - 1.0) = log(0) = -∞. Fused version handles this cleanly.

## Focal Loss — When Easy Examples Drown the Signal

Standard cross-entropy treats every sample equally. Fine for balanced datasets. Problem appears in object detection. Each image has thousands of candidate regions. Maybe 10 contain object. Other 9,990 are background. Each background region is easy negative — model quickly says "no object here" with 99.9% confidence. But easy negatives still add to total loss. Thousands of tiny contributions combine into giant signal that drowns few hard positives model actually needs.

Model spends gradient budget polishing already-correct predictions instead of fighting hard cases. Like student rereading chapters already understood because it feels productive.

Focal loss, introduced in RetinaNet paper (Lin et al., 2017), fixes this with modulating factor that downweights easy examples:

```text
FL(pₜ) = -αₜ × (1 - pₜ)ᵞ × log(pₜ)
```

Factor (1 - pₜ)^γ does heavy lifting. When pₜ is near 1, model is confident and correct, so (1 - pₜ) is near 0 and power γ makes it even smaller. Easy example contributes almost nothing. When pₜ is near 0, model is wrong, factor stays near 1, and loss is basically standard cross-entropy.

Numbers with γ = 2, value from original paper:

```text
Easy example:  pₜ = 0.95 → (1 - 0.95)² × (-log 0.95) = 0.0025 × 0.05 = 0.000125
Hard example:  pₜ = 0.10 → (1 - 0.10)² × (-log 0.10) = 0.81 × 2.30   = 1.863
```

Easy example shrinks by factor 400 versus standard cross-entropy. Hard example barely changes. Gradient signal now comes mostly from samples model still needs.

Parameter αₜ handles class frequency — per-class weight, like weighted cross-entropy. Parameter γ handles prediction difficulty — feature that makes focal loss different. Weighted CE adjusts for how often class appears. Focal loss adjusts for how confidently model handles each sample. Different problems. Use focal loss when issue is flood of easy negatives, not raw class counts.

Choice of γ still needs tuning for each application. Original paper found γ = 2 best for object detection. At γ = 0, focal loss collapses to standard cross-entropy. At very high γ, even moderately difficult examples get suppressed, which hurts when dataset has gradual difficulty spectrum instead of clean easy/hard split.

RetinaNet result was striking. Single-stage detector — architecturally simpler than competing two-stage models — beat existing architectures. Bottleneck was not model. Bottleneck was loss function. Model had capacity; loss blocked learning.

## Beyond the Basics — Contrastive, Triplet, and Quantile Losses

Everything so far compares model output to ground-truth label. Contrastive and triplet losses break that pattern. Instead of asking "how close is prediction to right answer?" they ask "are similar things close together and dissimilar things far apart in model's internal representation?"

### Contrastive Loss

**Contrastive loss** works on pairs. Given two inputs, it pulls embeddings together if same class, pushes apart if different. **Margin** parameter m sets minimum distance we want between dissimilar pairs:

```text
L = (1-y) × ½D² + y × ½max(0, m - D)²
```

When pair is similar (y = 0), loss penalizes any distance — it wants D = 0. When pair is dissimilar (y = 1), loss activates only if D < m. If pair is already far enough apart, nothing left to optimize. Margin m is fence. Once dissimilar pair sits on opposite sides, loss stops caring. This idea powered Siamese networks in face verification — same person, pull together; different person, push apart.

### Triplet Loss

**Triplet loss** uses groups of three: anchor, positive (same class as anchor), negative (different class). Loss forces anchor-positive distance to be smaller than anchor-negative distance by at least margin m:

```text
L = max(0, D(anchor, positive) - D(anchor, negative) + m)
```

If negative is already far enough away, loss is zero — no gradient, no update. Efficient when it works, but catch exists: with random sampling, most triplets are easy. Negative is already well separated, so batch gets zero gradient most of time. **Hard negative mining** — deliberately choosing negatives close to anchor — becomes essential. FaceNet, Google's landmark face recognition system, trained on triplet loss with careful hard negative mining. Without it, training stalled.

### InfoNCE and Modern Contrastive Learning

Self-supervised learning revolution — SimCLR, MoCo, CLIP — runs on **InfoNCE loss**, which extends contrastive loss to many negatives at once:

```text
L = -log(exp(sim(z, z⁺)/τ) / Σᵢ exp(sim(z, zᵢ⁻)/τ))
```

It is softmax over similarities: numerator is similarity to positive, denominator is sum of similarities to all negatives. Temperature τ controls how sharply distribution concentrates on most similar items. Lower τ makes loss pickier — clearer separation required. Higher τ is more forgiving. This loss lets CLIP match images to text and SimCLR learn visual features with no labels.

### Quantile (Pinball) Loss

Back to regression, but with twist. MSE and MAE are symmetric — overpredict by 10 and underpredict by 10 cost same. **Quantile loss** (pinball loss) breaks symmetry on purpose. For target quantile q:

```text
L_q(y, ŷ) = q × (y - ŷ)      if y > ŷ   (underprediction)
           = (1-q) × (ŷ - y)  if y ≤ ŷ   (overprediction)
```

At q = 0.5, this is MAE — symmetric penalty. At q = 0.9, underprediction costs 9 times more than overprediction, so model learns 90th percentile. Train separate models at q = 0.1 and q = 0.9, and you get prediction intervals: 80% confidence band around forecast. Modern demand forecasting, energy prediction, and financial risk models use this to produce uncertainty estimates instead of single point predictions.

### A Few More Worth Knowing

**Hinge loss** — max(0, 1 - y · f(x)) — drives Support Vector Machines. It ignores correct predictions that are already confident; loss is zero when y · f(x) ≥ 1. All attention goes to margin boundary. Result: max-margin classifier.

**Label smoothing** replaces hard one-hot targets [0, 0, 1, 0] with softened targets [0.025, 0.025, 0.925, 0.025]. Regularization trick. It stops model from becoming pathologically confident. Cross-entropy with hard labels pushes logits toward ±∞ — label smoothing caps that push and improves calibration.

**Knowledge distillation loss** combines standard cross-entropy (student vs true labels) with KL divergence (student vs teacher's soft predictions). Teacher's softened outputs carry "dark knowledge" — relationships between classes that hard labels throw away. Teacher giving 30% dog, 25% wolf, 45% cat says something about dog-wolf similarity that hard label "cat" cannot.

## The Decision Rule

After all that, practical truth: 95% of problems need one of five losses. Decision takes ten seconds:

```text
Regression, clean data         → MSE
Regression, outliers likely    → Huber (or MAE)
Binary classification          → BCE with logits
Multi-class classification     → Cross-entropy with logits
Extreme class imbalance        → Focal loss
```

Embeddings and similarity learning use contrastive or triplet loss, or InfoNCE for self-supervised pretraining. Use quantile loss when prediction intervals matter. Use hinge loss when building SVM.

If you reach for something exotic, exhaust basics first. Loss function is rarely bottleneck — data quality, model capacity, and regularization matter more in most pipelines. But when loss *is* wrong, nothing else compensates. Model optimizing wrong objective gets better and better at thing you do not care about.

## PyTorch Patterns That Keep You Safe

```python
import torch
import torch.nn.functional as F

# ── Our house prices: same three houses ──────────────────
y_true = torch.tensor([200.0, 350.0, 180.0])
y_pred = torch.tensor([210.0, 340.0, 400.0])

mse   = F.mse_loss(y_pred, y_true)                    # 16,200.0 — outlier dominates
mae   = F.l1_loss(y_pred, y_true)                      #     80.0 — outlier tamed
huber = F.huber_loss(y_pred, y_true, delta=15.0)       #  1,095.8 — compromise

# ── Binary classification: ALWAYS pass raw logits ────────
labels = torch.tensor([1.0, 0.0, 1.0])
logits = torch.tensor([3.0, -2.5, -3.5])  # raw scores BEFORE sigmoid

loss_bce = F.binary_cross_entropy_with_logits(logits, labels)

# ── Multi-class: CrossEntropyLoss expects raw logits + integer labels ──
logits_mc  = torch.randn(4, 10)
targets_mc = torch.tensor([3, 7, 0, 2])

loss_ce = F.cross_entropy(logits_mc, targets_mc)

# ── Extreme logit: this is why fused operations matter ───
z = torch.tensor([100.0])
safe = F.binary_cross_entropy_with_logits(z, torch.tensor([0.0]))
# Returns 100.0 — correct, no NaN
```

Code above captures three key patterns. Regression losses hit same data and show how each reacts to outlier. Binary and multi-class classification always get raw logits, never post-activation probabilities. Extreme logit test proves fused operation handles what separate computation cannot.

## Recall

1. For the three houses (errors +10, −10, +220), what share of the MSE comes from House C, and why so much?
2. Which noise distribution does MSE assume, and which does MAE assume? What statistic does each fit?
3. How does Huber loss combine MSE and MAE, and what does δ mean?
4. Why pass raw logits to F.binary_cross_entropy_with_logits instead of sigmoid then BCE?
5. Minimizing cross-entropy is the same as which two other operations?
6. What does the factor (1 − pₜ)^γ in focal loss do to easy and hard examples?

<details><summary>Answers</summary>

1. About 99.6% (48,400 of 48,600). Squaring makes an error of 220 not 22 but 484 times worse than an error of 10, so MSE shouts "fix the biggest mistakes first".
2. MSE = maximum likelihood under Gaussian noise; it fits the conditional mean. MAE = maximum likelihood under a Laplace distribution (heavier tails); it fits the conditional median.
3. Quadratic (0.5·error²) when |error| ≤ δ, linear (δ·(|error| − 0.5δ)) when |error| > δ. δ is your definition of an outlier: too small → MAE with extra steps, too large → MSE.
4. The fused version computes −log(sigmoid(z)) = softplus(−z) and never makes a 0.0 or 1.0 probability, so log(0) = −∞ and NaN cannot appear. Example: sigmoid(100) ≈ 1.0 in float32, then log(1 − 1.0) = −∞.
5. Maximizing likelihood and minimizing KL divergence (H(P, Q) = H(P) + D_KL(P ‖ Q), and H(P) is constant).
6. When pₜ is near 1 (easy, confident and correct) the factor is near 0, so the example adds almost nothing (with γ = 2, pₜ = 0.95 shrinks by about 400×). When pₜ is near 0 (hard) the factor stays near 1, so it is plain cross-entropy.

</details>

## Related on BackpropBytes

- [038 — Loss functions, callbacks, transforms, data pipelines](../topics/038-loss-functions-callbacks-transforms-data-pipelines.html)
- [050 — The Log-Sum-Exp Trick](../topics/050-the-log-sum-exp-trick.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*](../topics/143-prereq-optimization-probability-statistics.html)
- [Floating point and stability](../learn/26-floating-point-and-stability.html)
