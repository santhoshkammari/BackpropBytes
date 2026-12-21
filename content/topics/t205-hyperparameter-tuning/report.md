# 205 — Hyperparameter tuning

**Part:** 05 Deep Learning > Making Training Work — Regularization, Debugging, Monitoring, Tuning
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section's long reads first (`content/book/ch08/02-training-techniques-normalization-regularization-g.md`, `content/book/ch08/05-training-debugging-stability.md`), then primary papers and official docs, cross-checking every number in at least two sources.

## The problem in one paragraph

A model has two kinds of numbers. **Parameters** (`θ`, the weights) are learned by the inner loop, gradient descent. **Hyperparameters** (`λ`) are set before that loop runs: learning rate, batch size, weight decay, dropout rate, number of layers, kernel choice. Training solves `min_θ L(θ; λ, D_train)`. Tuning solves the outer problem `max_λ M(λ)`, where `M` is validation performance after training with `λ`. Each evaluation of `M` is a full training run, so tuning is an **expensive, noisy, derivative-free optimization** problem wrapped around another optimization problem. The goal is not to find "the best hyperparameters"; it is to spend a fixed budget so that the final model is better, or so that you learn which knobs matter.

## Vocabulary and the shape of the outer loop

- **Search space** (`Λ`): the ranges and types of each knob. Continuous (learning rate), integer (batch size), categorical (activation), or conditional (number of heads only if attention is used).
- **Objective** (`M(λ)`): usually validation loss or accuracy, possibly averaged over seeds, possibly with a cost penalty (wall-clock, memory).
- **Budget**: trials, epochs, GPU-hours, or dollars. Every comparison must state its budget, because "method A beats B" often means "A used more compute".
- **Sampler**: proposes the next configuration (random, quasi-random, Bayesian optimization, TPE, evolutionary).
- **Pruner**: stops unpromising trials early (median stopping, successive halving, Hyperband, ASHA).
- **Trial**: one sampled configuration plus its training run and recorded metric curve.

The loop is: propose `λ` -> train -> observe `M(λ)` (and intermediate curves) -> update the sampler's beliefs -> repeat. Tuning is an experiment, so treat it like one: fix the protocol, change one thing at a time when you are trying to learn, and measure noise before declaring a winner.

## 1. Tuning priorities

### Most of the variance lives in a few knobs

Functional ANOVA (fANOVA) over random-forest surrogates found that, even in very high-dimensional configuration spaces, **most performance variation is attributable to just a few hyperparameters** ([Hutter, Hoos & Leyton-Brown 2014](https://proceedings.mlr.press/v32/hutter14.html)). The same paper quantifies interactions, not only main effects. But which knobs matter is not universal: a Gaussian-process analysis of the hyperparameter-to-validation mapping found that for most data sets only a few hyperparameters really matter, **and different hyperparameters are important on different data sets** ([Bergstra & Bengio 2012](https://www.jmlr.org/papers/v13/bergstra12a.html)). Priorities are therefore a prior, not a law. Measure sensitivity on your own problem when the budget allows.

### A default order

This order is a synthesis of the practical guidance in the [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) (Godbole, Dahl, Gilmer, Shallue & Nado), [Karpathy's training recipe](http://karpathy.github.io/2019/04/25/recipe/), and [Smith's disciplined hyperparameter report](https://arxiv.org/abs/1803.09820). It is the order I would defend for a new supervised project.

1. **Data, metric, split, and a baseline.** Before any tuning, make sure the validation metric is trustworthy and a trivial model runs end to end. Karpathy's first two stages are "become one with the data" and "set up the training/evaluation skeleton plus a dumb baseline"; a fast, correct pipeline is worth more than any search algorithm. The playbook makes the same point from the other side: a study is only meaningful once the metric represents what you care about in deployment.
2. **Learning rate (and its schedule).** The learning rate is the most sensitive knob and the one that most often turns a working model into a diverging or undertrained one ([Smith 2015](https://arxiv.org/abs/1506.01186)). The playbook treats optimizer hyperparameters as the ones that interact the most with everything else, and therefore as nuisance parameters that must be re-tuned whenever anything else changes.
3. **Batch size, for throughput.** Choose it to use the hardware, not to maximize validation accuracy; then re-tune the learning rate and regularization for that batch size ([Godbole et al.](https://github.com/google-research/tuning_playbook); [Shallue et al. 2019](https://arxiv.org/abs/1811.03600)).
4. **Architecture and model size.** Only if the model is underfitting, or if you are deliberately trading compute for accuracy. Start from a known-good architecture; tune a few shape knobs around it.
5. **Regularization strength.** Only if the model is overfitting. Tune it jointly with the learning rate, because they trade off ([Smith 2018](https://arxiv.org/abs/1803.09820)).
6. **Optimizer internals.** `β1`, `β2`, `ε` and friends matter, but later. With fewer than 10 trials in a study, the playbook says tune only the learning rate; 10–25 trials: learning rate and `β1`; 25+: also `ε`; substantially more: also `β2`.

### Diagnose underfitting vs overfitting before choosing a knob

This is the single most useful branch in tuning. Compare training and validation curves:

- **Training loss high, validation loss high (underfit).** The model cannot represent or optimize the data yet. Spend the next experiment on capacity (width, depth, longer training), optimization (learning rate, warmup, normalization), or a better input representation. Adding regularization here makes things worse.
- **Training loss low, validation loss high (overfit).** Now regularization, augmentation, early stopping, or more data can pay off.
- **Both low but validation still noisy.** The remaining gap is variance, not bias: more seeds, better evaluation, or a bigger validation set will teach you more than another knob.

Karpathy's recipe encodes this: first get a model that can overfit a tiny batch, then regularize it. The playbook encodes it differently: for each round of experiments, classify every knob as **scientific** (the thing you are measuring), **nuisance** (must be optimized over so the scientific comparison is fair), or **fixed** (deliberately held constant, accepting the caveat). This classification changes the experiment design and prevents the classic mistake of comparing architectures while holding the learning rate fixed.

### When to stop

Tuning has diminishing returns and a real opportunity cost. Stop when (a) improvements are inside seed-to-seed noise, (b) the best trial is no longer near a search-space boundary and the sensitivity plots are flat, or (c) a change adds complexity without a gain that survives re-training. Variance from data sampling, initialization, and hyperparameter choice is often comparable to the effect you are chasing; a benchmarking model that accounts for all three is worth reading before trusting a small gain ([Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)).

## 2. Learning rate

### Why it dominates

The learning rate multiplies the gradient, so it sets the effective step size in a landscape whose curvature changes during training. Too large: the loss spikes, oscillates, or becomes NaN. Too small: training is slow, may stall in a plateau, and often ends underfit. Smith's cyclical-learning-rate paper opens with the field's working assumption: the learning rate is **the most important hyper-parameter to tune** for training deep networks ([Smith 2015](https://arxiv.org/abs/1506.01186)). The playbook's treatment is consistent: optimizer hyperparameters are the ones that interact most strongly with batch size, architecture, and regularization, so they are rarely safe to fix.

### Finding the range: the LR sweep

Smith's recipe is simple and still the best first move:

1. Start from a very small learning rate and increase it exponentially (or linearly in log space) over a few epochs, recording loss.
2. Plot loss against learning rate on a log x-axis.
3. Pick the **valley**: the rate where loss is still falling but before it turns up. The cyclical-LR paper uses the sweep to set the minimum and maximum bounds of a triangle cycle ([Smith 2015](https://arxiv.org/abs/1506.01186)); the disciplined-approach report uses the same curve to diagnose under/overfitting and to choose momentum and weight decay ([Smith 2018](https://arxiv.org/abs/1803.09820)).

The curve is usually flat and high at the left, drops steeply, bottoms out, then rises (sometimes explosively). If the right side is a cliff, the usable maximum is below the cliff, not at the bottom. If there is no valley at all, the search range or the model setup is wrong.

### Schedules

A schedule is a function `η(t)` that replaces the constant rate. The common families, in increasing order of sophistication:

- **Constant.** The honest baseline. Karpathy deliberately tunes with a constant LR and adds decay at the very end, because schedules confound every other comparison.
- **Step decay.** Multiply by 0.1 at fixed epochs. Classic ImageNet recipe; dangerous when copied across data sets because it is defined in epochs, and "epoch 30" means something different on a small data set ([Karpathy 2019](http://karpathy.github.io/2019/04/25/recipe/)).
- **Cosine annealing** to zero over the run. Smooth, few knobs, a strong modern default.
- **Cosine with warm restarts (SGDR).** Periodic restarts with a cosine-shaped decay inside each cycle. Loshchilov and Hutter report 3.14% error on CIFAR-10 and 16.21% on CIFAR-100, new state of the art at the time, and argue the restarts improve anytime performance ([Loshchilov & Hutter 2017](https://arxiv.org/abs/1608.03983)).
- **One cycle / super-convergence.** One cycle that ramps up to a large maximum and anneals down, with a large max LR. Smith and Topin report training an order of magnitude faster than standard recipes on CIFAR-10/100, MNIST and ImageNet across ResNet, Wide-ResNet, DenseNet and Inception, and explain the mechanism as regularization: a large LR regularizes, so other regularization should be reduced to keep the balance ([Smith & Topin 2018](https://arxiv.org/abs/1708.07120)).
- **Warmup + decay.** Linearly (or otherwise) ramp the LR up for the first few thousand steps, then decay. Warmup is what makes very large batches and deep Transformers trainable: Goyal et al. needed a new gradual warmup to avoid early optimization difficulties at batch 8192 ([Goyal et al. 2018](https://arxiv.org/abs/1706.02677)), and the playbook discusses warmup as the first remedy for instability when the best LR sits next to a divergence boundary ([Godbole et al.](https://github.com/google-research/tuning_playbook)).

Two rules keep schedules honest. First, a schedule is defined relative to the **total step budget**; decide how long you will train before you tune the shape. Second, schedules are a form of regularization and interact with everything else, so compare them at equal budget and with the rest of the recipe re-tuned.

### Defaults and typical values

- Adam's paper defaults are `lr = 1e-3`, `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8` ([Kingma & Ba 2015](https://arxiv.org/abs/1412.6980)). PyTorch's `torch.optim.Adam` uses the same defaults.
- `3e-4` is a widely used "safe" Adam LR for early baselines; Karpathy calls Adam with `3e-4` forgiving of a bad LR, while a well-tuned SGD usually slightly beats it on ConvNets with a much narrower optimal region ([Karpathy 2019](http://karpathy.github.io/2019/04/25/recipe/)).
- SGD with momentum on ImageNet-style CNNs commonly starts near `0.1` for batch 256 and is scaled with batch size ([Goyal et al. 2018](https://arxiv.org/abs/1706.02677)).
- Transformers are usually trained with Adam/AdamW and a warmup plus inverse-square-root or cosine decay. The exact constants are workload-specific; treat published ones as priors, not laws.

### The learning rate's partners

The LR does not have an independent optimum. It is coupled to:

- **Batch size.** Larger batch, less gradient noise, larger stable step: scale the LR up with the batch (section 3).
- **Momentum.** More momentum keeps more of the previous update; Smith shows the optimal LR and momentum move together ([Smith 2018](https://arxiv.org/abs/1803.09820)).
- **Weight decay.** With plain SGD and L2, the effective shrinkage per step is `η · λ_wd`, so the optimal weight decay moves inversely with the LR. AdamW decouples the decay from the gradient step, which makes the optimal weight decay much less LR-dependent ([Loshchilov & Hutter 2019](https://arxiv.org/abs/1711.05101)).
- **Regularization in general.** A large LR already regularizes; adding dropout and weight decay on top can over-regularize (the super-convergence argument).

So: find the LR first, but do not freeze it forever. Every time you change batch size, architecture, or regularization, re-check it.

## 3. Batch size

### What the batch size actually changes

The mini-batch gradient is an average of `B` per-example gradients. Its mean is the full gradient; its variance falls roughly as `1/B`. So batch size trades:

- **Gradient noise** (regularization and stability),
- **Number of optimizer steps** for a fixed number of examples (time to finish an epoch),
- **Hardware efficiency** (a bigger matmul is cheaper per example until memory or communication limits bite),
- **Batch-normalization statistics** (small batches give noisy mean/variance).

### Two budgets that must not be confused

Comparing batch sizes under a **fixed epoch budget** (same number of examples seen) only probes the regime where doubling the batch halves the steps. Comparing under a **fixed step budget** asks a different question. The playbook calls this out explicitly and recommends being clear about which budget a comparison uses ([Godbole et al.](https://github.com/google-research/tuning_playbook)). Many contradictory batch-size claims come from mixing these two.

### Perfect scaling and the critical batch size

Up to a **critical batch size**, doubling the batch halves the number of steps needed to reach a fixed loss: perfect scaling. Beyond it, returns diminish and eventually vanish: bigger batches no longer shorten training, they just cost more. The playbook describes this curve and recommends using the largest batch that still reduces steps ([Godbole et al.](https://github.com/google-research/tuning_playbook)).

The critical batch size is not a constant of nature. It is closely tracked by the **gradient noise scale**, a simple statistic computed from the ratio of gradient signal to gradient noise; McCandlish et al. show it predicts the largest useful batch across supervised tasks (MNIST, SVHN, CIFAR-10, ImageNet, Billion Word), reinforcement learning (Atari, Dota) and generative models. The noise scale **increases as the loss decreases** during a run, so the critical batch size grows over training ([McCandlish et al. 2018](https://arxiv.org/abs/1812.06162)). It also depends on the optimizer: preconditioned methods such as Adam and K-FAC have much larger critical batch sizes than SGD with momentum in both experiments and a noisy quadratic model ([Zhang et al. 2019](https://arxiv.org/abs/1907.04164)).

<figure class="dg">
<svg viewBox="0 0 520 280" role="img" aria-label="Steps to reach a target loss against batch size: the curve falls in half each time the batch doubles, then flattens after the critical batch size.">
<defs><marker id="r205s3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M70,230 H480" marker-end="url(#r205s3a)"/>
<path class="ln" d="M70,230 V50" marker-end="url(#r205s3a)"/>
<path class="gr dash" d="M250,230 V75"/>
<path class="la" d="M90,85 L250,205 C320,218 390,220 455,221"/>
<circle class="fa" cx="250" cy="205" r="4"/>
<text class="s m" x="30" y="140" text-anchor="middle" transform="rotate(-90 30 140)">steps to target loss</text>
<text class="s m" x="275" y="255" text-anchor="middle">batch size (log scale)</text>
<text class="s ac" x="85" y="72">2× batch → ½ steps</text>
<text class="s" x="258" y="62">critical batch size</text>
<text class="s m" x="318" y="205">diminishing returns</text>
</svg>
<figcaption>Up to the critical batch size, doubling the batch halves the steps to a target loss; past it, bigger batches barely help.</figcaption>
</figure>

### The generalization debate

- **Keskar et al. (2017)** found that large-batch methods converge to **sharp minima** and generalize worse than small-batch methods, which find flat minima thanks to gradient noise. They suggest strategies to close the gap ([Keskar et al. 2017](https://arxiv.org/abs/1609.04836)).
- **Goyal et al. (2018)** showed that with a **linear LR scaling rule plus warmup**, batch 8192 matches small-batch accuracy: ResNet-50 on ImageNet in one hour on 256 GPUs, about 90% scaling efficiency from 8 to 256 GPUs ([Goyal et al. 2018](https://arxiv.org/abs/1706.02677)).
- **Shallue et al. (2019)** measured 71,638,836 loss values from 168,160 models across 35 workloads and found **no evidence that larger batch sizes degrade out-of-sample performance** once metaparameters are tuned per batch size. They argue that disagreements in the literature are largely explained by differences in tuning and compute budgets ([Shallue et al. 2019](https://arxiv.org/abs/1811.03600)).

The synthesis: large batches are not inherently worse. They are **harder to tune**, because the interaction with LR and regularization is strong. If you change the batch size and keep the old LR, you will often see a "generalization gap" that is really a tuning gap. The playbook says the same: differences between batch sizes typically disappear when the pipeline is optimized independently for each, and the knobs that interact most are optimizer and regularization hyperparameters ([Godbole et al.](https://github.com/google-research/tuning_playbook)).

### Learning-rate scaling rules

The standard starting point is the **linear scaling rule**: when you multiply the batch by `k`, multiply the LR by `k`, and warm up over the first epochs ([Goyal et al. 2018](https://arxiv.org/abs/1706.02677)). Intuition: the average gradient is the same, but its noise falls as `1/B`, so a `k` times larger step has similar variance.

Two refinements:

- The rule is an approximation valid in the perfect-scaling regime. Once the batch exceeds the critical batch size, more LR does not buy speed ([McCandlish et al. 2018](https://arxiv.org/abs/1812.06162)).
- LR and batch are partly interchangeable: "Don't Decay the Learning Rate, Increase the Batch Size" shows that decaying the LR over training can often be matched by increasing the batch, with `B ∝ ε`, for SGD, momentum, Nesterov and Adam. They train ResNet-50 to 76.1% validation accuracy on ImageNet in under 30 minutes ([Smith et al. 2018](https://arxiv.org/abs/1711.00489)).

Very large batches may need a layer-wise adaptive optimizer instead of a single global LR: LARS scaled AlexNet to batch 8K and ResNet-50 to 32K without accuracy loss ([You et al. 2017](https://arxiv.org/abs/1708.03888)), and LAMB scaled BERT to batch 32,868, cutting training from 3 days to 76 minutes on a TPUv3 pod ([You et al. 2020](https://arxiv.org/abs/1904.00962)).

### Small batches

Small batches are noisy, which regularizes but also destabilizes batch normalization: BN's error grows rapidly as the batch shrinks. GroupNorm is batch-independent and was 10.6% lower error than BN on ResNet-50 at batch size 2, while matching BN at typical batch sizes ([Wu & He 2018](https://arxiv.org/abs/1803.08494)). Gradient accumulation simulates a large batch for the gradient but does **not** give the throughput benefit of a real large batch, and the playbook recommends avoiding it in applied work for that reason ([Godbole et al.](https://github.com/google-research/tuning_playbook)).

### A practical batch-size recipe

1. Measure throughput (examples/second) for powers of two until it stops improving or memory runs out.
2. Pick the largest batch that still improves throughput and shortens time to target.
3. Run an LR sweep at that batch (section 2).
4. Re-tune weight decay and other regularization; larger batches often need stronger regularization because they have less gradient noise ([Godbole et al.](https://github.com/google-research/tuning_playbook)).
5. Record whether you are comparing at equal epochs or equal steps.

## 4. Architecture choices

### Reuse before you search

Architecture is the most expensive hyperparameter family: each choice can change compute, memory, latency and accuracy. The playbook's first recommendation for a new project is to **reuse a model that already works**, ideally reproducing a paper close to your problem, and only later build something custom ([Godbole et al.](https://github.com/google-research/tuning_playbook)). Karpathy's version is "don't be a hero": copy the simplest architecture from the most related paper for your first run ([Karpathy 2019](http://karpathy.github.io/2019/04/25/recipe/)). Architecture search is justified when architecture is the actual bottleneck and you have the compute.

Choosing an architecture is choosing a **family** of models, one per setting of its shape knobs (layers, width, heads, kernel size, resolution). Those knobs are hyperparameters like any other, with the complication that they change cost.

### Width vs depth vs resolution

- **Depth helps when it is trainable.** ResNet showed that residual connections let networks go far deeper (up to 152 layers on ImageNet, 1000 on CIFAR-10) and gain accuracy ([He et al. 2016](https://arxiv.org/abs/1512.03385)).
- **Width is often a better use of compute than extreme depth.** Wide Residual Networks found that a 16-layer wide ResNet outperformed 1000-layer thin ones in accuracy and efficiency ([Zagoruyko & Komodakis 2017](https://arxiv.org/abs/1605.07146)).
- **Scale all dimensions together.** EfficientNet's compound scaling of depth, width and image resolution gave 84.3% top-1 ImageNet accuracy while being 8.4x smaller and 6.1x faster than the best existing ConvNet at the time ([Tan & Le 2019](https://arxiv.org/abs/1905.11946)).

### Scaling laws say: shape matters less than budget

Kaplan et al. found cross-entropy loss follows power laws in model size, data size and compute, spanning more than seven orders of magnitude. Notably, "other architectural details such as network width or depth have minimal effects within a wide range" ([Kaplan et al. 2020](https://arxiv.org/abs/2001.08361)). Hoffmann et al. then showed that many large models were badly **undertrained**: at fixed compute, parameter count and training tokens should be increased together, and a 70B model with four times Gopher's data beat 280B Gopher, 175B GPT-3 and much larger models across many tasks ([Hoffmann et al. 2022](https://arxiv.org/abs/2203.15556)).

The tuning implication is strong: before spending trials on architecture minutiae, check that you are in a sensible regime for model size, data size and training length. A slightly worse architecture that is trained properly beats a clever one that is starved.

### Neural architecture search (NAS)

When you do need to search:

- **Reinforcement learning** over architecture strings: Zoph and Le's RNN controller reached 3.65% test error on CIFAR-10, 0.09% better and 1.05x faster than the previous state of the art with a similar scheme ([Zoph & Le 2017](https://arxiv.org/abs/1611.01578)).
- **Evolution**: Real et al. evolved CIFAR-10 models to 94.6% accuracy (95.6% ensemble) and CIFAR-100 to 77.0%, starting from trivial initial conditions ([Real et al. 2017](https://arxiv.org/abs/1703.01041)).
- **Differentiable search**: DARTS relaxes the discrete architecture choice into a continuous one and optimizes it with gradient descent, orders of magnitude faster than non-differentiable NAS ([Liu et al. 2019](https://arxiv.org/abs/1806.09055)).

NAS is powerful but expensive, and it optimizes a proxy (a small data set, a short schedule) whose ranking may not transfer. For most projects the right move is: pick a known-good family, tune 1–3 shape knobs around it, and always re-tune the LR for each architecture, because the optimal LR depends on the architecture ([Godbole et al.](https://github.com/google-research/tuning_playbook)).

### Normalization is part of the architecture

BatchNorm, LayerNorm, GroupNorm and RMSNorm change both optimization and regularization. They interact with batch size (BN), with depth (pre-LN vs post-LN stability), and with dropout (variance shift). Treat the normalization choice as an architecture decision that must be re-validated when the batch size changes.

## 5. Regularization strength

### The menu

Regularization is anything that trades training fit for validation performance. Roughly in order of how often it pays off:

- **More real data.** Karpathy calls it "by far the best and preferred way to regularize" and the only guaranteed way to monotonically improve a well-configured network ([Karpathy 2019](http://karpathy.github.io/2019/04/25/recipe/)).
- **Data augmentation.** Cheap, effective, and tunable. RandAugment reduced the augmentation search space to two scalars (how many operations, how strong), removing the separate proxy search and letting the regularization strength adapt to model and data set; it matched or beat AutoAugment on CIFAR, SVHN and ImageNet ([Cubuk et al. 2019](https://arxiv.org/abs/1909.13719)).
- **Weight decay.** Keeps weights small. With Adam it must be **decoupled** from the gradient update (AdamW), otherwise L2 and the adaptive preconditioner interact and the optimal decay depends on the LR ([Loshchilov & Hutter 2019](https://arxiv.org/abs/1711.05101)).
- **Dropout.** Randomly zero units during training. Hinton et al. dropped half the feature detectors to prevent co-adaptation ([Hinton et al. 2012](https://arxiv.org/abs/1207.0580)); Srivastava et al. formalized it as a cheap ensemble of exponentially many thinned networks ([Srivastava et al. 2014](https://jmlr.org/papers/v15/srivastava14a.html)). Do not stack it carelessly on BatchNorm: dropout before BN causes a train/test variance shift that can hurt accuracy ([Li et al. 2018](https://arxiv.org/abs/1801.05134)).
- **Label smoothing.** Softens targets, e.g. `ε = 0.1` in the original Transformer ([Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)). It improves calibration in some settings but can hurt knowledge distillation ([Müller et al. 2019](https://arxiv.org/abs/1906.02629)).
- **Mixup / CutMix.** Train on convex combinations of examples and labels (mixup, [Zhang et al. 2018](https://arxiv.org/abs/1710.09412)) or cut-and-paste patches with proportional labels (CutMix, [Yun et al. 2019](https://arxiv.org/abs/1905.04899)). These are strong and they interact with training length and with each other.
- **Early stopping.** Free, effective, and already part of most loops. It is also a source of selection bias if you report the best epoch from a noisy curve.
- **Smaller model, stochastic depth, noise injection, ensembles.** Ensembling is the reliable fallback: several models are almost always better than one, at proportional inference cost.

The section's own long read on training techniques covers the same families from the implementation side: dropout, weight decay (AdamW), label smoothing, mixup/CutMix, gradient clipping and accumulation (`content/book/ch08/02-training-techniques-normalization-regularization-g.md`).

### Tune after you can overfit

Regularization is a cure for overfitting, so first establish that overfitting is the disease. Karpathy's order is explicit: get a model large enough to overfit, *then* regularize it, giving up some training accuracy to gain validation accuracy ([Karpathy 2019](http://karpathy.github.io/2019/04/25/recipe/)). If your model cannot even fit a small batch, adding dropout will just make everything worse.

### Strength is coupled to the learning rate

Smith's experiments show that "it is crucial to balance every manner of regularization for each dataset and architecture" and that the optimal weight decay is tightly coupled with the learning rate and momentum ([Smith 2018](https://arxiv.org/abs/1803.09820)). Super-convergence makes the same point from the other direction: a large learning rate itself regularizes, so when you raise the maximum LR you should reduce the other regularization to preserve the balance ([Smith & Topin 2018](https://arxiv.org/abs/1708.07120)).

Practical consequence: do not tune dropout at LR 0.1 and then switch to LR 0.001 and keep the dropout rate. Re-check the regularization strength after any LR or batch-size change.

### Do not assume the validation curve is a single hill

Classical bias-variance intuition says more regularization is better until it is not: one peak. **Double descent** breaks that picture. Nakkiran et al. show that as model size (or training epochs) increases, test error can first get worse, peak at the interpolation threshold, and then get better again ([Nakkiran et al. 2019](https://arxiv.org/abs/1912.02292)). The peak moves with the amount of data and with regularization. So sweep the regularization strength over a wide log range and look at the whole curve; a local hill climb can stop at the wrong side of the peak.

<figure class="dg">
<svg viewBox="0 0 520 280" role="img" aria-label="Test error against model size: it falls, rises to a peak at the interpolation threshold, then falls again below the first minimum.">
<defs><marker id="r205s5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M70,230 H480" marker-end="url(#r205s5a)"/>
<path class="ln" d="M70,230 V50" marker-end="url(#r205s5a)"/>
<path class="gr dash" d="M320,230 V60"/>
<path class="la" d="M85,105 C150,160 180,185 215,183 C255,181 285,68 320,68 C355,68 385,140 445,187"/>
<circle class="fa" cx="320" cy="68" r="4"/>
<text class="s m" x="30" y="140" text-anchor="middle" transform="rotate(-90 30 140)">test error</text>
<text class="s m" x="275" y="255" text-anchor="middle">model size or training time</text>
<text class="s" x="322" y="52">interpolation threshold</text>
<text class="s m" x="120" y="215">classical regime</text>
<text class="s m" x="360" y="215">modern regime</text>
</svg>
<figcaption>Double descent: test error can peak where the model just fits the training data, then fall again with more capacity.</figcaption>
</figure>

### A regularization workflow

1. Fix the architecture and LR. Confirm the model overfits (train loss much lower than validation).
2. Add the cheapest effective regularizer first: more data, then augmentation.
3. Tune weight decay on a log grid; for Adam use AdamW.
4. Add dropout only if still overfitting, and keep it away from BN.
5. Re-tune LR once, then re-check the regularization strength.
6. Verify with multiple seeds; regularization gains are often small relative to seed noise.

## 6. Hyperparameter interactions

### The interactions that actually bite

- **Learning rate x batch size.** The linear scaling rule; the critical batch size; the equivalence `B ∝ ε` ([Goyal et al. 2018](https://arxiv.org/abs/1706.02677); [McCandlish et al. 2018](https://arxiv.org/abs/1812.06162); [Smith et al. 2018](https://arxiv.org/abs/1711.00489)).
- **Learning rate x momentum.** Their optima move together ([Smith 2018](https://arxiv.org/abs/1803.09820)).
- **Learning rate x weight decay.** Coupled for SGD+L2; decoupled by AdamW ([Smith 2018](https://arxiv.org/abs/1803.09820); [Loshchilov & Hutter 2019](https://arxiv.org/abs/1711.05101)).
- **Learning rate x architecture.** The optimal LR depends on the model; the playbook makes LR a nuisance parameter whenever architectures are compared ([Godbole et al.](https://github.com/google-research/tuning_playbook)).
- **Batch size x regularization.** Smaller batches inject more noise, which regularizes; larger batches often need stronger explicit regularization ([Godbole et al.](https://github.com/google-research/tuning_playbook)).
- **Dropout x BatchNorm.** Variance shift ([Li et al. 2018](https://arxiv.org/abs/1801.05134)).
- **Augmentation x training length.** Stronger augmentation needs longer training to pay off.
- **Model size x data size.** The compute-optimal allocation (Chinchilla) says these must be chosen together ([Hoffmann et al. 2022](https://arxiv.org/abs/2203.15556)).
- **Optimizer x search space.** Optimizer rankings can flip when the hyperparameter search space changes, which is why "Adam beats SGD" claims need a tuning protocol attached ([Choi et al. 2019](https://arxiv.org/abs/1910.05446)).

### Why one-at-a-time tuning misleads

Coordinate descent on a non-separable surface can oscillate or converge to a different point than joint search. fANOVA explicitly quantifies interaction variance, not only main effects, and finds that interactions can matter ([Hutter et al. 2014](https://proceedings.mlr.press/v32/hutter14.html)). One-at-a-time tuning also hides the fact that the *best value of A depends on B*, so the "best" configuration found by alternating can be worse than any point on the diagonal.

### A protocol that respects interactions

1. **Coarse joint exploration.** Quasi-random or random search over 4–6 knobs you believe matter, with early pruning. This is cheap and reveals the shape.
2. **Fix the insensitive knobs.** Use basic axis plots: validation metric vs one knob. If the curve is flat, stop tuning it.
3. **Refine locally.** Bayesian optimization or TPE in the narrowed region.
4. **Re-tune partners whenever one moves.** At minimum LR, weight decay and batch size travel together.
5. **Verify.** Multiple seeds; compare at equal budget.
6. **If training is long and the schedule itself matters, consider PBT.** Population-based training optimizes a population of models during training, copying and perturbing weights and hyperparameters, and discovers *schedules* rather than one fixed configuration ([Jaderberg et al. 2017](https://arxiv.org/abs/1711.09846)).

## 7. Hyperparameter optimization: searching wisely

### Set up the problem before choosing an algorithm

Write down:

- **Search space**: type, range, scale, conditionality. Positive scale parameters (LR, weight decay, gradient noise) are usually log-uniform. Rates bounded in [0,1] are often uniform or logit-normal. Integers and categoricals need explicit handling.
- **Objective**: which metric, averaged how, evaluated at which checkpoint. Validation loss is smoother than accuracy; accuracy is what you often care about.
- **Budget**: trials x epochs x hardware. Put it in the comparison.
- **Parallelism**: how many trials can run at once.
- **Pruning signal**: an intermediate metric that correlates with the final one.

Two failure modes are common. A search space that is too narrow shows its best point at the boundary; expand it. A space that is too wide wastes most trials on infeasible regions; a large fraction of diverging trials is also a hint of a stability bug, not just a wide space. The playbook's basic-axis plots are the standard diagnostic ([Godbole et al.](https://github.com/google-research/tuning_playbook)).

### Grid vs random vs quasi-random

- **Grid search** costs `k^d` trials for `k` values in `d` dimensions. It is exhaustive only in a small box and it is exponential in the number of knobs. For 1–2 knobs it is fine and interpretable.
- **Random search** samples each trial independently. Bergstra and Bengio showed it is empirically and theoretically more efficient than grid search for hyperparameter optimization: when only a few dimensions matter, random search varies those dimensions over many more distinct values, while grid search repeats them at fixed levels. Compared with networks configured by pure grid search, random search found models as good or better in a small fraction of the compute; over a 32-dimensional DBN space it was statistically equal on four of seven data sets and better on one ([Bergstra & Bengio 2012](https://www.jmlr.org/papers/v13/bergstra12a.html)).
- **Quasi-random search** (low-discrepancy sequences such as Sobol) is "jittered, shuffled grid search": it spreads points more evenly than random while staying non-adaptive. The playbook prefers it during the exploration phase because non-adaptive sampling lets you re-analyze the same runs under a different objective, is reproducible, and behaves the same whether trials run in parallel or sequentially ([Godbole et al.](https://github.com/google-research/tuning_playbook)).

### Bayesian optimization

The idea: fit a cheap surrogate to the `(λ, M)` points seen so far, then choose the next point by optimizing an acquisition function that trades mean against uncertainty. The classic surrogate is a Gaussian process (section 8); the classic acquisition is expected improvement.

- Frazier's tutorial states the standard scope: Bayesian optimization is best suited to continuous domains of **fewer than 20 dimensions**, and it tolerates stochastic noise ([Frazier 2018](https://arxiv.org/abs/1807.02811)).
- Snoek et al. showed that the GP prior and inference choices matter a lot in practice, added cost-aware and parallel variants, and matched or surpassed human experts on LDA, structured SVMs and CNNs ([Snoek et al. 2012](https://arxiv.org/abs/1206.2944)).
- **TPE** (tree-structured Parzen estimator) replaces the GP with two densities: `l(x)` fitted to the best trials and `g(x)` fitted to the rest, then proposes the `x` that maximizes `l(x)/g(x)`. It handles mixed and conditional spaces naturally and scales to more trials than a GP. Optuna's `TPESampler` does exactly this, with Gaussian mixture models and a random startup phase ([Bergstra et al. 2011](https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization); [Optuna docs](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)).
- Other surrogates: random forests (SMAC), neural networks (DNGO scales linearly in the number of observations instead of the GP's cubic cost, enabling more parallelism) ([Snoek et al. 2015](https://arxiv.org/abs/1502.05700)).

Bayesian optimization is a poor fit when trials are cheap and numerous, when the space is high-dimensional and unstructured, or when most trials can be killed early: there, adaptive sampling is overhead compared with many random trials plus pruning.

### Bandit methods: stop bad trials early

If a trial can be evaluated at increasing resource levels (epochs, data fractions), treat it as a multi-armed bandit and allocate more resource to promising arms.

- **Successive halving**: evaluate `n` configurations at a small budget, keep the best `1/η`, multiply the budget by `η`, repeat. Jamieson and Talwalkar formalize this as non-stochastic best-arm identification and report comparable accuracy an order of magnitude faster than baselines ([Jamieson & Talwalkar 2015](https://arxiv.org/abs/1502.07943)).
- **Hyperband**: run several successive-halving brackets with different exploration/exploitation trade-offs, so it is robust to whether early performance predicts final performance. It reported over an order of magnitude speedup over its competitor set on deep-learning and kernel problems ([Li et al. 2018](https://arxiv.org/abs/1603.06560)).
- **ASHA**: asynchronous successive halving, which does not wait for slow trials and scales linearly with the number of workers; demonstrated with 500 workers ([Li et al. 2020](https://arxiv.org/abs/1810.05934)).
- **BOHB**: Hyperband's brackets with TPE-style Bayesian sampling inside each bracket, giving strong anytime performance and fast convergence; it outperformed both BO and Hyperband across toy functions, SVMs, feed-forward nets, Bayesian neural nets, RL and CNNs ([Falkner et al. 2018](https://arxiv.org/abs/1807.01774)).
- **Freeze-thaw BO**: a GP that models partial learning curves and decides whether to pause or resume training ([Swersky et al. 2014](https://arxiv.org/abs/1406.3896)).

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="One Hyperband bracket with three rungs: nine trials at one epoch, the best three at three epochs, the best one at nine epochs.">
<defs><marker id="r205s7a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="60" y="240" width="30" height="26" rx="4"/>
<rect class="bxo" x="100" y="240" width="30" height="26" rx="4"/>
<rect class="bx" x="140" y="240" width="30" height="26" rx="4"/>
<rect class="bx" x="180" y="240" width="30" height="26" rx="4"/>
<rect class="bxo" x="220" y="240" width="30" height="26" rx="4"/>
<rect class="bx" x="260" y="240" width="30" height="26" rx="4"/>
<rect class="bx" x="300" y="240" width="30" height="26" rx="4"/>
<rect class="bxo" x="340" y="240" width="30" height="26" rx="4"/>
<rect class="bx" x="380" y="240" width="30" height="26" rx="4"/>
<rect class="bxo" x="100" y="160" width="30" height="26" rx="4"/>
<rect class="bxa" x="220" y="160" width="30" height="26" rx="4"/>
<rect class="bxo" x="340" y="160" width="30" height="26" rx="4"/>
<rect class="bxa" x="220" y="80" width="30" height="26" rx="4"/>
<path class="ln" d="M115,240 V190" marker-end="url(#r205s7a)"/>
<path class="ln" d="M235,240 V190" marker-end="url(#r205s7a)"/>
<path class="ln" d="M355,240 V190" marker-end="url(#r205s7a)"/>
<path class="ln" d="M235,160 V110" marker-end="url(#r205s7a)"/>
<text class="s m" x="52" y="258" text-anchor="end">9 trials</text>
<text class="s m" x="52" y="178" text-anchor="end">3 trials</text>
<text class="s m" x="52" y="98" text-anchor="end">1 trial</text>
<text class="s m" x="425" y="258">1 epoch</text>
<text class="s m" x="425" y="178">3 epochs</text>
<text class="s m" x="425" y="98">9 epochs</text>
</svg>
<figcaption>Successive halving inside one Hyperband bracket: keep the best third and triple the budget at each rung.</figcaption>
</figure>

### Choosing an algorithm

| Situation | Sensible default |
|---|---|
| Few knobs, cheap trials, lots of parallelism | Quasi-random search + ASHA/Hyperband |
| Expensive trials, continuous, < 20 dims | GP Bayesian optimization (EI/qEI) |
| Mixed/conditional space, medium budget | TPE (Optuna) or BOHB |
| Very long training, schedule matters | Population-based training, or short-horizon search then PBT |
| High dimensions, expensive | Trust-region/local BO or random + pruning; reduce dimensions first |
| High noise | Multiple seeds, noisy EI, larger budget |

The playbook's own split is the same: quasi-random during exploration, then Bayesian optimization once the search space is understood and you are exploiting ([Godbole et al.](https://github.com/google-research/tuning_playbook)).

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="How to pick a search method: cheap trials use random search with ASHA, expensive smooth spaces use Gaussian-process Bayesian optimization, mixed spaces use TPE or BOHB, and long runs use population-based training.">
<defs><marker id="r205s7b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="180" y="16" width="160" height="34" rx="6"/>
<text class="h" x="260" y="38" text-anchor="middle">Which search method?</text>
<path class="ln" d="M260,50 L67,80" marker-end="url(#r205s7b)"/>
<path class="ln" d="M260,50 L192,80" marker-end="url(#r205s7b)"/>
<path class="ln" d="M260,50 L317,80" marker-end="url(#r205s7b)"/>
<path class="ln" d="M260,50 L442,80" marker-end="url(#r205s7b)"/>
<rect class="bx" x="10" y="84" width="115" height="48" rx="6"/>
<rect class="bx" x="135" y="84" width="115" height="48" rx="6"/>
<rect class="bx" x="260" y="84" width="115" height="48" rx="6"/>
<rect class="bx" x="385" y="84" width="115" height="48" rx="6"/>
<text class="s" x="67" y="104" text-anchor="middle"><tspan x="67" dy="0">cheap trials,</tspan><tspan x="67" dy="15">many workers</tspan></text>
<text class="s" x="192" y="104" text-anchor="middle"><tspan x="192" dy="0">expensive, smooth,</tspan><tspan x="192" dy="15">&lt; 20 dims</tspan></text>
<text class="s" x="317" y="104" text-anchor="middle"><tspan x="317" dy="0">mixed or</tspan><tspan x="317" dy="15">conditional space</tspan></text>
<text class="s" x="442" y="104" text-anchor="middle"><tspan x="442" dy="0">long runs,</tspan><tspan x="442" dy="15">schedule matters</tspan></text>
<rect class="bxo" x="10" y="188" width="115" height="36" rx="6"/>
<rect class="bxo" x="135" y="188" width="115" height="36" rx="6"/>
<rect class="bxo" x="260" y="188" width="115" height="36" rx="6"/>
<rect class="bxo" x="385" y="188" width="115" height="36" rx="6"/>
<text x="67" y="211" text-anchor="middle">Random + ASHA</text>
<text x="192" y="211" text-anchor="middle">GP + EI</text>
<text x="317" y="211" text-anchor="middle">TPE / BOHB</text>
<text x="442" y="211" text-anchor="middle">PBT</text>
<text class="s m" x="260" y="290" text-anchor="middle">In doubt: sample at random, prune early, then model the surface.</text>
</svg>
<figcaption>A decision map from trial cost and search-space shape to a sensible default algorithm.</figcaption>
</figure>

### Evaluation: noise is part of the problem

A tuning run can easily "find" a 0.3% accuracy gain that is seed noise. Defend against that:

- Use multiple seeds for the final comparison (3–5 is common) and report mean and spread.
- Compare methods at **equal tuning budget**, not at their best-ever result ([Choi et al. 2019](https://arxiv.org/abs/1910.05446)).
- Do not select on the test set. Use validation for tuning, a separate test set once.
- Be careful with best-checkpoint selection: choosing the best epoch on validation biases the estimate. Retrain the winning configuration and evaluate once.
- Model the variance sources explicitly if the decision is close: data sampling, initialization and hyperparameter choice can each dominate ([Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)).

### Bookkeeping and reproducibility

Log for every trial: configuration, metric curve, final metric, seed, wall-clock, hardware, git commit, and the search-space definition. Store trials in a database (Optuna storage, MLflow, Weights & Biases, TensorBoard) so parallel workers share results and the study can resume. Fix the split and preprocessing before searching; a leak invalidates every trial.

## 8. Gaussian processes

### Definition

A Gaussian process is a distribution over functions such that any finite set of function values has a joint Gaussian distribution:

`f ~ GP(m(x), k(x, x'))`, with `m(x) = E[f(x)]` and `k(x, x') = Cov(f(x), f(x'))`.

The mean function encodes prior belief (often zero after centering `y`) and the kernel encodes smoothness, periodicity, additivity and other structure. This is the surrogate at the heart of classic Bayesian optimization: a posterior over `M(λ)` that comes with uncertainty, not just a point prediction. Rasmussen and Williams is the standard reference, in particular chapter 5 on model selection and adaptation of hyperparameters ([GPML, Rasmussen & Williams 2006](https://gaussianprocess.org/gpml/chapters/)).

### Kernels

- **Squared exponential / RBF**: `k = σ_f² exp(-||x - x'||² / (2ℓ²))`. Very smooth; often too smooth for real response surfaces.
- **Matérn**: smoothness controlled by `ν`. `ν = 1/2` is the exponential kernel (continuous but rough), `ν = 3/2` once differentiable, `ν = 5/2` twice differentiable. Matérn 5/2 is a common default for Bayesian optimization; GPyTorch's `MaternKernel` defaults to `ν = 2.5` ([GPyTorch docs](https://docs.gpytorch.ai/en/stable/kernels.html)).
- **ARD** (automatic relevance determination): one lengthscale per input dimension. Dimensions with long lengthscales matter less. GPyTorch supports this with `ard_num_dims`.
- **Others**: linear, constant, periodic, rational quadratic; sums and products build structure.

### Posterior predictive distribution

For noisy observations `y = f(X) + ε`, `ε ~ N(0, σ_n² I)`, and test inputs `X*`:

`μ* = m(X*) + K(X*, X) [K(X, X) + σ_n² I]⁻¹ (y - m(X))`

`Σ* = K(X*, X*) − K(X*, X) [K(X, X) + σ_n² I]⁻¹ K(X, X*)`

The mean is a linear combination of observed values, with weights that depend on the kernel; the covariance shrinks near data and grows away from it. Cost is `O(n³)` to invert the `n x n` matrix once, `O(n²)` per test point. That cubic cost is why GP-based BO is comfortable for tens to a few hundred trials, and why scalable alternatives (sparse GPs, neural surrogates) exist for thousands ([Snoek et al. 2015](https://arxiv.org/abs/1502.05700)).

### Fitting the GP's own hyperparameters

The GP has hyperparameters too: lengthscales `ℓ`, signal variance `σ_f²`, noise variance `σ_n²`. They are usually set by maximizing the **log marginal likelihood**:

`log p(y | X, θ) = -½ (y - m)ᵀ K_y⁻¹ (y - m) - ½ log |K_y| - (n/2) log 2π`, where `K_y = K(X, X) + σ_n² I`.

This objective is the Occam's razor of the GP: the data-fit term rewards explaining `y`, and the `log |K_y|` term penalizes functions that could have produced many different outputs. GPML chapter 5 covers this for GP regression, alongside cross-validation and Bayesian model selection ([GPML](https://gaussianprocess.org/gpml/chapters/)). In practice: optimize with L-BFGS from several starts, put priors on lengthscales and noise (a common failure mode is the noise collapsing to zero and the GP interpolating noisy points), and lower-bound the noise to the measurement noise you actually expect.

### Acquisition functions

The acquisition function scores candidate points using the posterior, and is cheap to optimize:

- **Probability of improvement (PI)**: `Φ((f* - μ)/σ)`.
- **Expected improvement (EI)**: `E[max(f* - f(x), 0)]`. For a Gaussian posterior with `z = (f* - μ)/σ`:

  `EI(x) = (f* - μ) Φ(z) + σ φ(z)`

  where `Φ` and `φ` are the standard normal CDF and PDF. When `σ = 0`, EI is `max(f* - μ, 0)`. EI is large when the mean is good, when uncertainty is high, or both, which is the exploration/exploitation trade-off made explicit. It was introduced into global optimization by Jones, Schonlau and Welch's EGO algorithm ([Jones et al. 1998](https://link.springer.com/article/10.1023/A:1008306431147)).
- **Upper/lower confidence bound (UCB/GP-UCB)**: `μ - κσ` for minimization. Srinivas et al. give regret bounds linking it to experimental design ([Srinivas et al. 2012](https://arxiv.org/abs/0912.3995)).
- **Knowledge gradient, entropy search, predictive entropy search, Thompson sampling**: more expressive, more expensive, often better when the number of trials is small and each matters.

Two practical wrinkles. First, EI assumes noiseless observations of `f`; with heavy noise you want noisy EI or an estimate of the latent objective ([Letham et al. 2017](https://arxiv.org/abs/1706.07094)). Second, acquisition optimization is itself a non-convex problem: use many random starts, or sample a dense candidate set and pick the best.

### What GPs are good at, and where they break

Good: calibrated uncertainty from few points, closed-form posterior, smooth interpolation, principled hyperparameter fitting, and a natural way to handle noisy observations. These are exactly the properties you want when each `M(λ)` costs hours.

Weak: cubic scaling in `n`; stationarity assumptions that can be wrong (the response surface may be flat in one region and steep in another); poor scaling to high dimensions (hence the `< 20` rule of thumb); categorical and conditional spaces that need special kernels; heteroscedastic or non-Gaussian noise. The acquisition function can also over-explore when the GP is misspecified, and the GP can be overconfident with too few points.

### Alternatives to a GP surrogate

- **TPE**: two Parzen densities, no matrix inversion, handles conditional spaces ([Bergstra et al. 2011](https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization)).
- **Random forest** (SMAC) and **neural network** (DNGO) surrogates: more scalable, less smooth.
- **Trust-region methods** for high-dimensional BO: restrict the search to a small local box around the incumbent.
- **Evolutionary and bandit methods**: no surrogate at all, but strong anytime behavior with pruning.

The GP is not "the" Bayesian optimization model. It is the default when the function is smooth, low-dimensional, expensive, and noisy, which describes a lot of hyperparameter tuning.

## Putting it together: a workflow

1. **Fix the problem**: data, split, metric, baseline. No tuning until this is trustworthy.
2. **Start from a known-good architecture** and a reasonable recipe. Get it to train.
3. **Diagnose**: underfit or overfit?
4. **Learning rate**: sweep to find the range, pick the valley, set a schedule that matches the step budget.
5. **Batch size**: choose for throughput, then scale the LR and re-tune regularization.
6. **Coarse search**: quasi-random or random over 4–6 important knobs, with early pruning.
7. **Read the axis plots**: expand boundaries, drop flat knobs, look at interactions.
8. **Refine**: GP-BO/TPE/BOHB in the narrowed region.
9. **Re-tune the coupled knobs** after any change.
10. **Verify**: multiple seeds, equal budget, separate test set.
11. **Retrain** the winner on the full training set (if the protocol allows) and report once.

## Common mistakes

- Tuning on the test set, or reusing it so many times it becomes a validation set.
- Comparing models with unequal tuning effort, then crediting the difference to the model ([Choi et al. 2019](https://arxiv.org/abs/1910.05446)).
- Single-seed conclusions.
- Tuning regularization before the model can overfit.
- Changing batch size without re-tuning LR and weight decay.
- Reporting the best checkpoint from a noisy validation curve.
- Search spaces that are too narrow (best point at the boundary), too wide (mostly infeasible), or on the wrong scale (linear LR).
- Believing that one-at-a-time tuning found the joint optimum.
- Forgetting that the tuning itself costs compute; a 2% gain for 10x the search budget may not be worth it.

## Sources

**Starting points (this repo)**
- `content/book/ch08/02-training-techniques-normalization-regularization-g.md` — Training Techniques: Normalization, Regularization & Gradients.
- `content/book/ch08/05-training-debugging-stability.md` — Training Debugging & Stability.
- `content/book/ch08/01-optimization-algorithms-schedules.md` — Optimization Algorithms & Schedules.

**Practical guides**
- Godbole, Dahl, Gilmer, Shallue & Nado, *Deep Learning Tuning Playbook*: https://github.com/google-research/tuning_playbook
- Karpathy, *A Recipe for Training Neural Networks* (2019): http://karpathy.github.io/2019/04/25/recipe/
- Bengio, *Practical recommendations for gradient-based training of deep architectures* (2012): https://arxiv.org/abs/1206.5533
- Bischl et al., *Hyperparameter Optimization: Foundations, Algorithms, Best Practices and Open Challenges* (2021): https://arxiv.org/abs/2107.05847
- Smith, *A disciplined approach to neural network hyper-parameters* (2018): https://arxiv.org/abs/1803.09820

**Learning rate and schedules**
- Smith, *Cyclical Learning Rates for Training Neural Networks* (2015): https://arxiv.org/abs/1506.01186
- Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts* (2017): https://arxiv.org/abs/1608.03983
- Smith & Topin, *Super-Convergence* (2018): https://arxiv.org/abs/1708.07120
- Goyal et al., *Accurate, Large Minibatch SGD* (2018): https://arxiv.org/abs/1706.02677
- Smith et al., *Don't Decay the Learning Rate, Increase the Batch Size* (2018): https://arxiv.org/abs/1711.00489

**Batch size and optimizers**
- Keskar et al., *On Large-Batch Training for Deep Learning* (2017): https://arxiv.org/abs/1609.04836
- Shallue et al., *Measuring the Effects of Data Parallelism on Neural Network Training* (2019): https://arxiv.org/abs/1811.03600
- McCandlish et al., *An Empirical Model of Large-Batch Training* (2018): https://arxiv.org/abs/1812.06162
- Zhang et al., *Which Algorithmic Choices Matter at Which Batch Sizes?* (2019): https://arxiv.org/abs/1907.04164
- You et al., *Large Batch Training of Convolutional Networks* (2017): https://arxiv.org/abs/1708.03888
- You et al., *Large Batch Optimization for Deep Learning: Training BERT in 76 minutes* (2020): https://arxiv.org/abs/1904.00962
- Wu & He, *Group Normalization* (2018): https://arxiv.org/abs/1803.08494
- Kingma & Ba, *Adam* (2015): https://arxiv.org/abs/1412.6980
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (2019): https://arxiv.org/abs/1711.05101

**Architecture and scaling**
- He et al., *Deep Residual Learning for Image Recognition* (2016): https://arxiv.org/abs/1512.03385
- Zagoruyko & Komodakis, *Wide Residual Networks* (2017): https://arxiv.org/abs/1605.07146
- Tan & Le, *EfficientNet* (2019): https://arxiv.org/abs/1905.11946
- Kaplan et al., *Scaling Laws for Neural Language Models* (2020): https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022): https://arxiv.org/abs/2203.15556
- Zoph & Le, *Neural Architecture Search with Reinforcement Learning* (2017): https://arxiv.org/abs/1611.01578
- Real et al., *Large-Scale Evolution of Image Classifiers* (2017): https://arxiv.org/abs/1703.01041
- Liu, Simonyan & Yang, *DARTS* (2019): https://arxiv.org/abs/1806.09055
- Vaswani et al., *Attention Is All You Need* (2017): https://arxiv.org/abs/1706.03762
- Ioffe & Szegedy, *Batch Normalization* (2015): https://arxiv.org/abs/1502.03167

**Regularization**
- Hinton et al., *Improving neural networks by preventing co-adaptation* (2012): https://arxiv.org/abs/1207.0580
- Srivastava et al., *Dropout* (2014): https://jmlr.org/papers/v15/srivastava14a.html
- Li et al., *Understanding the Disharmony between Dropout and Batch Normalization* (2018): https://arxiv.org/abs/1801.05134
- Zhang et al., *mixup* (2018): https://arxiv.org/abs/1710.09412
- Yun et al., *CutMix* (2019): https://arxiv.org/abs/1905.04899
- Cubuk et al., *RandAugment* (2019): https://arxiv.org/abs/1909.13719
- Müller, Kornblith & Hinton, *When Does Label Smoothing Help?* (2019): https://arxiv.org/abs/1906.02629
- Nakkiran et al., *Deep Double Descent* (2019): https://arxiv.org/abs/1912.02292
- He et al., *Bag of Tricks for Image Classification* (2018): https://arxiv.org/abs/1812.01187

**Hyperparameter optimization and importance**
- Bergstra & Bengio, *Random Search for Hyper-Parameter Optimization* (2012): https://www.jmlr.org/papers/v13/bergstra12a.html
- Bergstra, Bardenet, Bengio & Kégl, *Algorithms for Hyper-Parameter Optimization* (2011): https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization
- Hutter, Hoos & Leyton-Brown, *An Efficient Approach for Assessing Hyperparameter Importance* (2014): https://proceedings.mlr.press/v32/hutter14.html
- Probst, Bischl & Boulesteix, *Tunability: Importance of Hyperparameters of Machine Learning Algorithms* (2018): https://arxiv.org/abs/1802.09596
- Snoek, Larochelle & Adams, *Practical Bayesian Optimization of Machine Learning Algorithms* (2012): https://arxiv.org/abs/1206.2944
- Frazier, *A Tutorial on Bayesian Optimization* (2018): https://arxiv.org/abs/1807.02811
- Li et al., *Hyperband* (2018): https://arxiv.org/abs/1603.06560
- Falkner, Klein & Hutter, *BOHB* (2018): https://arxiv.org/abs/1807.01774
- Li et al., *A System for Massively Parallel Hyperparameter Tuning* (ASHA, 2020): https://arxiv.org/abs/1810.05934
- Jamieson & Talwalkar, *Non-stochastic Best Arm Identification and Hyperparameter Optimization* (2015): https://arxiv.org/abs/1502.07943
- Jaderberg et al., *Population Based Training of Neural Networks* (2017): https://arxiv.org/abs/1711.09846
- Akiba et al., *Optuna* (2019): https://arxiv.org/abs/1907.10902
- Choi et al., *On Empirical Comparisons of Optimizers for Deep Learning* (2019): https://arxiv.org/abs/1910.05446
- Wilson et al., *The Marginal Value of Adaptive Gradient Methods in Machine Learning* (2018): https://arxiv.org/abs/1705.08292
- Bouthillier et al., *Accounting for Variance in Machine Learning Benchmarks* (2021): https://arxiv.org/abs/2103.03098

**Gaussian processes**
- Rasmussen & Williams, *Gaussian Processes for Machine Learning* (2006), chapter 5: https://gaussianprocess.org/gpml/chapters/
- Jones, Schonlau & Welch, *Efficient Global Optimization of Expensive Black-Box Functions* (1998): https://link.springer.com/article/10.1023/A:1008306431147
- Shahriari et al., *Taking the Human Out of the Loop: A Review of Bayesian Optimization* (2016): https://doi.org/10.1109/JPROC.2015.2494218
- Srinivas et al., *Gaussian Process Optimization in the Bandit Setting* (2012): https://arxiv.org/abs/0912.3995
- Snoek et al., *Scalable Bayesian Optimization Using Deep Neural Networks* (2015): https://arxiv.org/abs/1502.05700
- Swersky, Snoek & Adams, *Freeze-Thaw Bayesian Optimization* (2014): https://arxiv.org/abs/1406.3896
- Letham et al., *Constrained Bayesian Optimization with Noisy Experiments* (2017): https://arxiv.org/abs/1706.07094
- GPyTorch kernels documentation: https://docs.gpytorch.ai/en/stable/kernels.html
- Optuna TPE sampler documentation: https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
