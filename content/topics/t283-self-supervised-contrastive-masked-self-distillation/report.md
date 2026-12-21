# 283 — Self-supervised: contrastive → non-contrastive → masked → self-distillation

**Part:** 07 Computer Vision · **Section:** Representation Learning & Foundation Models
**Status:** done · **Started:** 2026-12-22

**Method:** primary papers deep-read (arXiv full text), every number taken from the paper that reports it, cross-checked against *A Cookbook of Self-Supervised Learning* (2304.12210) and Lilian Weng's contrastive notes.

## What we are looking at

Self-supervised learning (SSL) trains an encoder with **no labels**. The trick is to invent a
label from the data itself: take an image, make two distorted views of it, and ask the network to
recognise that they came from the same image. Or hide part of the image and ask the network to
rebuild it. Either way the loss is computed from the input, so the dataset can be as big as we like.

The representation that comes out is then used two ways:

- **linear probe** — freeze the encoder, train one logistic-regression layer on top. This is the
  standard yardstick ("ImageNet linear evaluation").
- **fine-tune** — unfreeze and train on a downstream task with a small head.

Everything below is about how the *pretext task* and the *thing that prevents collapse* changed
between 2018 and 2023. Four families, in the order the field moved:

1. **Contrastive** (CPC, MoCo, SimCLR): pull two views together, push other images away.
2. **Non-contrastive** (BYOL, SimSiam, Barlow Twins, VICReg): pull only; stop collapse with
   asymmetry or redundancy reduction.
3. **Masked** (BEiT, MAE, SimMIM, data2vec): hide patches, predict them.
4. **Self-distillation** (DINO, iBOT, DINOv2): a student matches a slowly moving teacher.

They are not strictly sequential (SwAV and BYOL came the same month as SimCLR v2) but the
emphasis moved exactly like that, and later methods mix families (DINOv2 is self-distillation on
masked patches).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Three ways to stop representation collapse. Contrastive learning pulls the positive view close and pushes negatives away. Non-contrastive learning predicts a target produced by a stop-gradient or momentum network, with a predictor on the online side. Redundancy-reduction methods make the cross-correlation matrix of the two views close to the identity, keeping variance and removing correlation.">
<defs><marker id="r283aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r283ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="r283ac" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three ways to stop collapse</text>
<text class="s" x="20" y="48">A · contrastive: pull the positive, push the negatives</text>
<rect class="bxa" x="20" y="58" width="100" height="34" rx="6"/><text x="70" y="80" text-anchor="middle">anchor z</text>
<rect class="bxo" x="170" y="58" width="110" height="34" rx="6"/><text x="225" y="80" text-anchor="middle">positive z⁺</text>
<rect class="bxw" x="340" y="58" width="110" height="34" rx="6"/><text x="395" y="80" text-anchor="middle">negative z⁻</text>
<path class="lo" d="M120,75 H170" marker-end="url(#r283aa)"/><text class="s ok" x="145" y="68" text-anchor="middle">pull</text>
<path class="lw" d="M285,75 H330" marker-end="url(#r283ab)"/><text class="s wa" x="308" y="68" text-anchor="middle">push</text>
<text class="s m" x="240" y="112" text-anchor="middle">needs many negatives: big batch or a queue</text>
<line class="gr" x1="20" y1="128" x2="460" y2="128"/>
<text class="s" x="20" y="150">B · non-contrastive: predict the target, no negatives</text>
<rect class="bxa" x="20" y="160" width="130" height="34" rx="6"/><text class="s" x="85" y="182" text-anchor="middle">online f, g, q</text>
<rect class="bxo" x="190" y="160" width="70" height="34" rx="6"/><text x="225" y="182" text-anchor="middle">p</text>
<rect class="bx" x="320" y="160" width="120" height="34" rx="6"/><text class="s" x="380" y="176" text-anchor="middle">target f, g</text><text class="s wa" x="380" y="190" text-anchor="middle">stop-grad</text>
<path class="la" d="M150,177 H190" marker-end="url(#r283ac)"/>
<path class="ln" d="M260,177 H320" marker-end="url(#r283ac)"/><text class="s m" x="290" y="170" text-anchor="middle">match</text>
<path class="lw dash" d="M85,160 V144 H380 V160" marker-end="url(#r283ab)"/><text class="s m" x="232" y="138" text-anchor="middle">EMA (BYOL) or no EMA (SimSiam)</text>
<line class="gr" x1="20" y1="212" x2="460" y2="212"/>
<text class="s" x="20" y="234">C · redundancy: make the cross-correlation identity</text>
<rect class="bxo" x="20" y="248" width="26" height="26"/><text x="33" y="266" text-anchor="middle">1</text>
<rect class="bx" x="46" y="248" width="26" height="26"/><text x="59" y="266" text-anchor="middle">0</text>
<rect class="bx" x="72" y="248" width="26" height="26"/><text x="85" y="266" text-anchor="middle">0</text>
<rect class="bx" x="20" y="274" width="26" height="26"/><text x="33" y="292" text-anchor="middle">0</text>
<rect class="bxo" x="46" y="274" width="26" height="26"/><text x="59" y="292" text-anchor="middle">1</text>
<rect class="bx" x="72" y="274" width="26" height="26"/><text x="85" y="292" text-anchor="middle">0</text>
<rect class="bx" x="20" y="300" width="26" height="26"/><text x="33" y="318" text-anchor="middle">0</text>
<rect class="bx" x="46" y="300" width="26" height="26"/><text x="59" y="318" text-anchor="middle">0</text>
<rect class="bxo" x="72" y="300" width="26" height="26"/><text x="85" y="318" text-anchor="middle">1</text>
<text class="s" x="120" y="270">diagonal: keep each feature's variance</text>
<text class="s" x="120" y="292">off-diagonal: remove redundancy</text>
<text class="s m" x="120" y="312">Barlow Twins, VICReg</text>
</svg>
<figcaption>Every family needs a different answer to the same failure: a network that outputs one constant vector for every image has zero loss. Contrastive repels, non-contrastive uses asymmetry, redundancy methods reshape the embedding.</figcaption>
</figure>

## Why: labels are the bottleneck

Supervised ImageNet is 1.28M labelled images, 1000 classes, and a human labelled every one. That
does not scale to the long tail, to video, or to medical images where the label needs an expert.
Language models already showed the alternative: GPT and BERT are pretrained on raw text, no labels
at all (MoCo's introduction makes exactly this comparison). The question for vision was what the
equivalent of "next token" is when the input is a continuous, high-dimensional pixel array with no
words in it.

Before 2018 the answer was **pretext tasks**, each hand-designed: predict the rotation applied to
an image (0°, 90°, 180°, 270°; Gidaris et al., 1803.07728), solve a jigsaw, colorize a grayscale
image, or inpaint a hole. They work, but each one is a guess about what a useful feature is, and the
features are only as good as the guess. Contrastive learning replaced the guess with a general
statement: *two views of the same thing should match, different things should not*.

## The arc in one table

Numbers are ImageNet-1K linear probe unless the metric column says fine-tune (ft). They are
**not** directly comparable across rows: backbone, width, epochs, batch and pretraining data differ.

| year | method | what predicts what | what stops collapse | number |
| --- | --- | --- | --- | --- |
| 2018 | CPC | future latent from past latent | negatives in InfoNCE | speech/text/RL, no ImageNet |
| 2018 | InstDisc | image from its own class index | memory bank + NCE | memory bank precursor |
| 2018 | Rotation | rotation angle from image | 4-way classification | pretext baseline |
| 2019 | MoCo | view from view | queue + momentum encoder | 60.6% (R50, 200 ep) |
| 2020 | SimCLR | view from view | in-batch negatives | 69.3% (R50), 76.5% (R50 4×) |
| 2020 | MoCo v2 | view from view | queue + MLP head + stronger aug | 71.1% (R50, 800 ep) |
| 2020 | SwAV | cluster code from other view | Sinkhorn + multi-crop | 75.3% (R50) |
| 2020 | BYOL | target view | predictor + EMA target | 74.3% (R50), 79.6% (R200 2×) |
| 2020 | SimSiam | view from view | predictor + stop-grad | 68.1% (R50, 100 ep) |
| 2021 | Barlow Twins | view from view | redundancy reduction | 73.2% (R50) |
| 2021 | VICReg | view from view | variance + covariance terms | 73.2% (R50) |
| 2021 | DINO | teacher output | centering + sharpening | 78.3% kNN / 80.1% lin (ViT-S/8, ViT-B/8) |
| 2021 | BEiT | masked visual tokens | masked prediction | 83.2% ft (ViT-B) |
| 2021 | MAE | masked pixels | masked prediction | 87.8% ft (ViT-H) |
| 2021 | SimMIM | masked pixels | masked prediction | 87.1% ft (SwinV2-H) |
| 2021 | iBOT | masked teacher tokens | masked + self-distillation | 82.3% lin / 87.8% ft (ViT-L, 22K) |
| 2023 | DINOv2 | teacher output | centering + KoLeo + curated data | general-purpose features |

## 1. Contrastive learning fundamentals

### 1.1 InfoNCE: a classifier that asks "which one is the positive?"

CPC (1807.03748) is the source. Given a context vector `c_t` and a future sample `x_{t+k}`, the
model scores them with `f_k(x, c) ∝ exp(z_{t+k}^T W_k c_t)`, and the loss is a softmax over **one
positive and N−1 negatives** drawn from the proposal distribution:

```
L_N = - E_X [ log  exp(f_k(x_{t+k}, c_t)) / sum_{x_j in X} exp(f_k(x_j, c_t)) ]
```

That is exactly categorical cross-entropy where the class is "the true future". CPC proves that
`I(x; c) >= log(N) - L_N`: minimising the loss maximises a lower bound on mutual information
between the context and the future, and the bound gets tighter as you use more negatives. The
paper's own gloss: predict the future **in latent space**, not in pixel space, and use negative
sampling to make it tractable. This one loss, with different encoders, is the base of MoCo,
SimCLR, and every contrastive method after it.

### 1.2 NT-Xent: normalize, scale, cross-entropy

SimCLR's loss (called NT-Xent, "normalized temperature-scaled cross entropy") is InfoNCE with
cosine similarity. For a batch of B images you make 2B views, `z_i = g(f(t(x_i)))`, L2-normalise,
and for each view `i` the positive is its other view `j`:

```
l(i, j) = - log  exp(sim(z_i, z_j) / tau) / sum_{k != i} exp(sim(z_i, z_k) / tau)
```

Two details carry weight:

- **temperature `tau`** controls how peaked the softmax is. SimCLR studies the optimal temperature
  per batch size and finds the loss benefits from an "appropriately adjusted" one.
- **the denominator is every other view in the batch**, so the number of negatives is `2(B−1)`.
  At batch 8192 that is **16382 negatives per positive pair** (SimCLR §2.2).

### 1.3 Alignment and uniformity: what the loss really optimizes

Wang & Isola (2005.10242) decompose the contrastive objective into two measurable properties on
the unit sphere:

- **alignment** `E_{positive pairs} ||f(x) - f(y)||^alpha` — positive views should be close.
- **uniformity** `log E_{all pairs} exp(-t ||f(x) - f(y)||^2)` — features should spread out.

They show asymptotically that the contrastive loss optimises both, and that these two numbers
predict downstream accuracy well. This is the cleanest answer to "why does pushing negatives away
help": it is not about the negatives being wrong, it is about keeping the embedding from
collapsing into a narrow cone while the positives collapse together.

### 1.4 The projection head

The loss is applied to `z = g(h)`, not to the encoder output `h`, and `g` is thrown away after
pretraining. SimCLR measured that a nonlinear projection beats a linear one by **+3%** and beats no
projection by **>10%**; and `h` is itself **>10%** better than `z` for downstream tasks. The
explanation in the paper: the contrastive loss throws away whatever is not invariant (color,
orientation), so `g` absorbs that damage and `h` keeps the information. This "projector then
discard" pattern survives in every later method.

## 2. Two views: the augmentation defines the task

Contrastive learning has no labels and no decoder; the only thing that says what "same" means is
the augmentation. Change the augmentation and you change the task.

### 2.1 SimCLR's ablation

SimCLR applies random crop+resize+flip, color distortion and Gaussian blur. Their Figure 5 sweeps
single transforms and pairs, applied to one branch:

- **no single transformation suffices**, even though the model can almost perfectly solve the
  contrastive task with it.
- **composing** them makes the task harder but the representation much better; crop + color
  distortion is the standout pair.
- the reason: patches from one image share a color histogram, so a network can solve "same image?"
  from color alone. Color distortion destroys that shortcut.
- stronger color augmentation **helps** unsupervised training and **hurts** supervised training
  (SimCLR Table 1). SSL needs stronger augmentation than supervised learning.

### 2.2 Multi-crop

Two full-resolution views is wasteful: you pay full encoder cost for every view. SwAV (2006.09882)
introduced **multi-crop**: 2 crops at 160×160 plus 4 at 96×96 (in their main runs), mixing
resolutions without increasing memory or compute. It became standard:

- DINO: **2 global views at 224² + 6 local views at 96²**. The student sees all 8, the teacher only
  the 2 global ones, which forces local-to-global matching.
- SwAV also avoids pairwise comparisons entirely by predicting a *cluster code* instead of
  comparing features, with 3000 prototypes and Sinkhorn-Knopp to split a batch evenly across codes.

Masking is the other way to make a view: MAE's "augmentation" is just a random crop plus removing
75% of the patches. No color jitter at all.

## 3. Negative sampling: the hard part

Contrastive learning needs negatives, and negatives are where the cost and the failure modes live.

### 3.1 Batch negatives (SimCLR)

The negatives are simply the other views in the batch. That is clean but forces **huge batches**:
SimCLR's main runs use 4096, and it benefits up to 8192. Memory grows with the batch because every
view must be in memory and compared with every other. SimCLR also needed LARS to keep the large-batch
training stable, and 100–1000 epochs to catch up with supervised training.

### 3.2 A dictionary in a queue (MoCo)

MoCo frames contrastive learning as **dictionary look-up**: an encoded query should match its key
and differ from the others. Two properties matter: the dictionary should be **large** and
**consistent** (all keys from a similar encoder). MoCo gets both with:

- a **queue** of K = 65,536 keys, enqueuing the current batch and dropping the oldest, so K is
  decoupled from the batch size;
- a **momentum encoder** for the keys, `theta_k <- m theta_k + (1-m) theta_q`, m = 0.999, so keys in
  the queue stay consistent even though they were produced at different steps. Backprop through
  the queue is impossible (gradients would go into all stored keys), hence the momentum update
  instead of a copy.

The momentum ablation (K=4096, ImageNet linear): m=0 (a direct copy) fails, 0.9 → 55.2%, 0.99 → 57.8%,
0.999 → 59.0%, 0.9999 → 58.9%. A slowly moving key encoder is not optional: the copy fails, and the
0.99–0.9999 range is worth about 4 points over 0.9.

### 3.3 False negatives and other biases

- **False negatives.** Two different images of the same class are treated as negatives. Chuang et
  al. (2020) show this sampling bias can cost real accuracy and propose a debiased loss. Contrastive
  learning has no way to know they should be positive.
- **Staleness.** Queue keys are old (MoCo's m=0.999 is exactly the fix). Memory-bank methods are
  staler still.
- **Hard negatives.** The softmax already weights hard pairs more, which is why *big batches* help:
  more negatives means more chance of a hard one (Cookbook §2.6). That is a hidden cost, not a free
  lunch.
- **Cost.** Pairwise comparison is O(N²) per batch. SwAV's prototypes reduce that to codebook
  assignment.

## 4. SimCLR: the clean baseline

SimCLR (2002.05709) has four parts: stochastic augmentation, ResNet-50 encoder `f`, 2-layer MLP
projection `g` (to 128-d), and NT-Xent. Trained with LARS at batch 4096 for 100 epochs by default.

Results, all linear probe on ImageNet-1K:

- **69.3%** with a standard ResNet-50, **74.2%** with 2× width, **76.5%** with 4× width (375M params).
  The supervised ResNet-50 baseline in the same paper is 76.3%, so the 76.5% headline is "matches
  supervised R50" only at 4× width.
- with **1% of labels** and fine-tuning, **85.8% top-5** (SimCLRv2 with a bigger model reaches
  73.9% top-1 at 1% labels, 2006.10029).
- it takes ~1.5h on 128 TPU v3 cores for 100 epochs at batch 4096.

The paper's three findings are the ones that stuck: augmentation composition matters, the
projection head matters, and contrastive learning benefits *more* from bigger batches and longer
training than supervised learning does. The weakness is equally clear: 4096-batch training is
expensive, and the queue-free design ties dictionary size to batch size.

## 5. MoCo: the moving dictionary

MoCo (1911.05722) is the answer to "I want many negatives but I cannot afford a big batch". Its
contributions are exactly the queue and the momentum encoder from §3.2, plus Shuffling BN (BN must
not leak information across the two views of the same image through batch statistics).

- **60.6%** linear probe with ResNet-50 (200 epochs).
- transfer beats its supervised counterpart on **7 detection/segmentation tasks** (PASCAL VOC,
  COCO, LVIS, keypoints, dense pose, and more), sometimes by large margins. This was the moment
  "unsupervised pretraining" stopped being only a classification curiosity.
- **MoCo v2** (2003.04297) adds SimCLR's MLP head and stronger augmentation: **67.5%** at 200
  epochs (batch 256, +5.6 over SimCLR at the same budget) and **71.1%** at 800 epochs, beating
  SimCLR's 69.3% at 1000 epochs, without large batches.
- **MoCo v3** (2104.02057) moves to ViT and documents the real problem there: training
  **instability** that looks like a good result for a while (the loss can be low while accuracy is
  stuck). With fixes it reaches 83.2% (ViT-B) and 84.1% (ViT-L) fine-tune.

## 6. Non-contrastive: BYOL and SimSiam

The question after MoCo/SimCLR: are negatives really necessary? Two views of the same image are
already a positive pair; if you only pull them together, the trivial solution is a constant
embedding. The non-contrastive family is a set of tricks that make the constant solution
unattractive without ever comparing to other images.

### 6.1 BYOL

BYOL (2006.07733) has two networks:

- **online**: encoder `f_theta`, projector `g_theta`, **predictor `q_theta`**.
- **target**: encoder `f_xi`, projector `g_xi`, **no predictor**, parameters are an EMA of the
  online ones, `xi <- tau xi + (1 - tau) theta`, with `tau_base = 0.996` ramped to 1 by a cosine
  schedule.

The loss is the normalised squared error between `q_theta(z_theta)` and `z_xi` (equivalently
`2 - 2 cos`), symmetrised over the two views, and the target side is stop-gradient. No negatives,
no queue, no big batch needed. Results: **74.3%** linear with ResNet-50 and **79.6%** with
ResNet-200 (2×), beating contrastive methods of the time.

### 6.2 The collapse debate

Why doesn't it collapse? The paper's hypothesis: (i) the predictor makes the architecture
asymmetric, (ii) the slow-moving target keeps the targets stable. There was a prominent objection:
maybe **batch norm** is doing the work, because BN mixes information across the batch and thus acts as an
implicit negative term.

The counter-experiment (2010.10241) replaces BN with group norm + weight standardisation, which is
batch-independent, and gets **73.9% vs 74.3%** — essentially the same. So BN's batch statistics are
not the essential ingredient. Tian et al. (2102.06810) analyse the dynamics and argue the predictor
+ EMA combination is what matters; SimSiam then shows EMA is not even necessary.

### 6.3 SimSiam: strip it to the bone

SimSiam (2011.10566) is BYOL minus the momentum encoder, minus negatives, minus large batches:
same encoder/projector, a predictor on one side, **stop-gradient on the other**, loss
`-cos(p, z).mean()` symmetrised. Trained with batch 256 and 100 epochs, it gets 68.1%.

The ablations are the whole point:

| variant | ImageNet linear (%) |
| --- | --- |
| with stop-grad | 67.7 ± 0.1 |
| **without stop-grad** | **0.1** (chance) |
| no predictor MLP | 0.1 |
| predictor with fixed random init | 1.5 |
| baseline (predictor, lr decay) | 67.7 |

Batch size barely matters: 64 → 66.1, 256 → 68.1, 1024 → 68.0, 4096 → 64.0. Compare SimCLR, where
batch size is everything. Longer training: 68.1 / 70.0 / 70.8 / 71.3 at 100 / 200 / 400 / 800 epochs.

The paper's hypothesis: stop-gradient turns the update into an alternating optimisation, and the
predictor is solving for the expectation of `z` over the augmentation distribution. Whatever the
exact mechanism, the empirical lesson is sharp: **a Siamese network with only a positive term
collapses unless something breaks the symmetry** (stop-grad, predictor, EMA, or a redundancy term).

Barlow Twins (2103.03230) and VICReg (2105.04906) take the fourth route: regularise the embedding
directly. Barlow makes the cross-correlation matrix of the two views' features close to the
identity (`sum_i (1-C_ii)^2 + lambda sum_{i != j} C_ij^2`, lambda = 5e-3), so the diagonal keeps
variance and the off-diagonal removes redundancy. VICReg spells the same idea out as three terms:
invariance (MSE between views), variance (hinge on per-dimension std), covariance (off-diagonal
penalty). Both reach **73.2%** with ResNet-50, no negatives, no EMA, no stop-grad.

## 7. Masked image modeling

The BERT recipe moved to pixels: mask patches, predict them. The difficulty is that pixels are
low-level; predicting them exactly is hard and not necessarily semantic. So the variants differ
mainly in **what the target is**.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Four kinds of prediction target in masked image modeling, from low-level to high-level: raw pixels used by MAE and SimMIM, discrete dVAE tokens used by BEiT, contextualized features used by data2vec and iBOT, and a teacher's probability distribution used by DINO and DINOv2.">
<defs><marker id="r283ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">What does the masked model predict?</text>
<text class="s m" x="20" y="46">target</text><text class="s m" x="330" y="46">methods</text>
<rect class="bx" x="20" y="58" width="180" height="34" rx="6"/><text x="110" y="80" text-anchor="middle">raw pixels (RGB)</text>
<path class="ln" d="M200,75 H250" marker-end="url(#r283ba)"/>
<text class="s" x="330" y="80">MAE · SimMIM</text>
<rect class="bxa" x="20" y="108" width="180" height="34" rx="6"/><text x="110" y="130" text-anchor="middle">dVAE tokens (8192)</text>
<path class="ln" d="M200,125 H250" marker-end="url(#r283ba)"/>
<text class="s" x="330" y="130">BEiT · MaskFeat</text>
<rect class="bxa" x="20" y="158" width="180" height="34" rx="6"/><text x="110" y="180" text-anchor="middle">contextual features</text>
<path class="ln" d="M200,175 H250" marker-end="url(#r283ba)"/>
<text class="s" x="330" y="180">data2vec · iBOT</text>
<rect class="bxo" x="20" y="208" width="180" height="34" rx="6"/><text x="110" y="230" text-anchor="middle">teacher distribution</text>
<path class="ln" d="M200,225 H250" marker-end="url(#r283ba)"/>
<text class="s" x="330" y="230">DINO · DINOv2</text>
<path class="gr" d="M300,58 V242" marker-end="url(#r283ba)"/>
<text class="s m" x="292" y="150" text-anchor="end" transform="rotate(-90 292 150)">more semantic</text>
</svg>
<figcaption>The masked objective is the same in all four; only the target changes, from pixels up to a teacher's soft distribution.</figcaption>
</figure>

### 7.1 BEiT: BERT on image tokens

BEiT (2106.08254) tokenises each image with a pretrained dVAE (8192-token vocabulary, 14×14 token
grid for 224² images), masks **40%** of the patches with **blockwise** masking (like BERT's whole-word
mask, contiguous blocks are masked together), and trains the ViT to predict the token ids of the
masked positions. ViT-B reaches **83.2%** fine-tune. It is the proof that the BERT objective
transfers to images, and it inherits BERT's cost: a separate tokenizer stage.

### 7.2 MAE: mask a lot, encode only what is visible

MAE (2111.06377) makes two design changes:

1. **Asymmetric encoder–decoder.** The encoder sees only the visible patches, no mask tokens at
   all. A lightweight decoder (default **8 blocks, 512-d**, ~9% of the encoder's FLOPs per token)
   receives the encoded visible tokens plus mask tokens and reconstructs pixels.
2. **A very high masking ratio, 75%.** 196 patches of a 224² image at 16×16 → 49 visible.

Results: ViT-H reaches **87.8%** fine-tune on ImageNet-1K, pretraining is **3× faster or more**
than comparable masked methods (because the encoder only processes 25% of tokens), and transfer to
detection/segmentation beats supervised pretraining. The masking-ratio ablation is the interesting
part: for linear probing the accuracy climbs up to the 75% sweet spot, with a gap of about **20
points** (54.6% vs 73.5%) between low ratios and the optimum; fine-tuning is flat over 40–80%. BERT
masks 15%; images tolerate and even need 75%, because image patches are redundant (neighbouring
pixels predict each other) while words are not.

### 7.3 SimMIM: the simplest version

SimMIM (2111.09886) removes the tokenizer and the fancy heads: mask with a large patch size
(**32×32**), predict raw RGB with a **linear** head, done. With a 32-pixel mask patch the method is
robust to masking ratios over 10–70% (with 8-pixel patches you need ~80% to stop the model from
copying neighbours). ViT-B **83.8%** fine-tune, SwinV2-H (658M) **87.1%**, and a 3B SwinV2-G trained
with **40× less labelled data** than JFT-3B practice.

### 7.4 data2vec: predict features, not pixels

data2vec (2202.03555) keeps one objective across speech, text and vision: the student sees a masked
input, the teacher (EMA of the student) sees the full input, and the student predicts the teacher's
**contextualised latent representations** at the masked positions. The target is high-level because
the teacher is high-level. iBOT (2111.07832) does the same in vision with an **online tokenizer**:
the teacher's output is the token distribution, so no dVAE stage is needed. It gets **82.3%** linear
and **87.8%** fine-tune (ViT-L/16, ImageNet-22K).

## 8. Self-distillation

Self-distillation is the masked idea without the mask: the student matches a teacher, and the
teacher is a moving average of the student. The target is the teacher's own output.

### 8.1 DINO

DINO (2104.14294) runs a ViT student and a ViT teacher, both producing a distribution over K
dimensions with a softmax. The loss is cross-entropy `-sum p_t log p_s` over views, the teacher is
an EMA of the student (cosine 0.996 → 1), and the teacher is stop-gradient. Two normalisations stop
collapse:

- **centering**: subtract a running mean from the teacher logits. It stops one dimension from
  dominating, but alone it pushes toward the **uniform** (collapsed) distribution.
- **sharpening**: a low teacher temperature `tau_t`. It does the opposite, pushing toward a
  one-hot (collapsed) distribution.

Applied together they cancel: centering prevents a single dimension from winning while sharpening
keeps the target informative. The sharpening ablation is brutal: `tau_t` must be below 0.06 or the
model collapses; kNN accuracy at `tau_t` = 0.04 is 69.6, at 0.08 it is **0.1**. Default settings:
`tau_s` = 0.1, `tau_t` warmed from 0.04 to 0.07 in 30 epochs.

Results: **78.3%** kNN top-1 with ViT-S/8 (no classifier, no labels, just nearest neighbour) and
**80.1%** linear with ViT-B/8. The other headline was qualitative: the self-attention maps of a DINO ViT
show clean object segmentation, something neither supervised ViT nor convnets show as clearly.

### 8.2 iBOT

iBOT combines both objectives: DINO on the class token, masked patch prediction with the teacher
as tokenizer on patch tokens. That combination (82.3 linear / 87.8 fine-tune) became the template
for DINOv2.

### 8.3 DINOv2

DINOv2 (2304.07193) is DINO + iBOT losses with SwAV-style centering, a KoLeo regulariser (spreads
features), and a curated dataset **LVD-142M** (142M images retrieved to look like curated corpora
instead of raw web data). The largest model is a **ViT-g with 1.1B parameters**, distilled into
smaller ViTs. The point is no longer ImageNet accuracy but "general-purpose features": frozen
backbone, no fine-tuning, strong across image and pixel tasks, surpassing OpenCLIP on most
benchmarks. It is the endpoint of the line: no labels, no task head, just a feature extractor you
can use anywhere.

## 9. The thread: collapse

Put the four families next to each other and the same problem shows up in four costumes:

| family | what prevents the constant solution |
| --- | --- |
| contrastive | explicit repulsion between different images |
| non-contrastive | asymmetry: predictor, stop-grad, EMA target, or redundancy/variance terms |
| masked | the target is the input; a constant output cannot reconstruct 75% of varied patches |
| self-distillation | teacher centering + sharpening (+ EMA), and a high-level target |

The empirical evidence that this is *the* problem: SimSiam without stop-grad gets 0.1% (chance),
DINO with too-high `tau_t` gets 0.1%, MoCo with m=0 fails. Collapse is not a rare bug; it is the
default outcome of removing whichever ingredient was doing the work.

## 10. What to use when

- **Small batch / one GPU**: MoCo (queue), SimSiam, Barlow Twins, VICReg, or a masked model. Avoid
  SimCLR at batch 4096.
- **Many GPUs / TPU pods**: SimCLR-style contrastive is simple and scales; DINO needs a teacher but
  scales well too.
- **Dense prediction (detection, segmentation)**: masked pretraining (MAE) or DINO/DINOv2 features;
  contrastive global features are weaker for dense tasks (MoCo transfer was the early exception).
- **Few-shot / low-label downstream**: DINOv2-style general features + linear probe or kNN; masked
  models need fine-tuning to shine (linear probing on MAE is much weaker than fine-tuning).
- **Cheapest good baseline in 2020**: SimSiam at batch 256. **Cheapest good baseline in 2023**:
  frozen DINOv2 features.

## 11. Evaluation traps

- **Linear probe is a protocol, not a property.** Different papers use different epochs, batch,
  width and resolution. SimCLR's 76.5% is 4× width; its 1× number is 69.3%. iBOT's 87.8% uses
  ImageNet-22K pretraining. Always check the backbone and the pretraining data before comparing.
- **kNN is not linear probe.** DINO's 78.3% is kNN with ViT-S/8; its 80.1% is linear with ViT-B/8.
- **Fine-tune vs linear can rank methods differently.** MAE is excellent fine-tuned and mediocre
  linearly probed (masked pixel targets are not linearly separable features); DINO is the reverse.
- **Pretraining data is part of the method.** MAE on ImageNet-1K is not iBOT on ImageNet-22K.
- **Epochs matter enormously** for contrastive methods: MoCo 200 ep = 60.6%, but MoCo v2 800 ep =
  71.1%.

## Sources

Primary papers, all read in full text:

- CPC — van den Oord et al., 1807.03748
- MoCo — He et al., 1911.05722; MoCo v2 — Chen et al., 2003.04297; MoCo v3 — Chen et al., 2104.02057
- SimCLR — Chen et al., 2002.05709; SimCLR v2 — 2006.10029
- SwAV — Caron et al., 2006.09882
- BYOL — Grill et al., 2006.07733; BYOL without batch statistics — Richemond et al., 2010.10241
- SimSiam — Chen & He, 2011.10566
- Understanding SSL dynamics without contrastive pairs — Tian et al., 2102.06810
- Barlow Twins — Zbontar et al., 2103.03230
- VICReg — Bardes et al., 2105.04906
- Alignment and uniformity — Wang & Isola, 2005.10242
- Instance discrimination — Wu et al., 1805.01978
- Rotation prediction — Gidaris et al., 1803.07728
- Supervised contrastive learning — Khosla et al., 2004.11362
- BEiT — Bao et al., 2106.08254; BEiT v2 — 2208.06366
- MAE — He et al., 2111.06377
- SimMIM — Xie et al., 2111.09886
- MaskFeat — Wei et al., 2112.09133
- data2vec — Baevski et al., 2202.03555; data2vec 2.0 — 2212.07525
- DINO — Caron et al., 2104.14294
- iBOT — Zhou et al., 2111.07832
- MSN — Assran et al., 2204.07141
- DINOv2 — Oquab et al., 2304.07193
- I-JEPA — Assran et al., 2301.08243
- ConvNeXt V2 / FCMAE — Woo et al., 2301.00808
- EVA — Fang et al., 2211.07636
- A Cookbook of Self-Supervised Learning — Balestriero et al., 2304.12210
- Lilian Weng, *Contrastive Representation Learning* (blog, 2021)
- Amit Chaudhary, *The Illustrated Self-Supervised Learning* (blog, 2020)
