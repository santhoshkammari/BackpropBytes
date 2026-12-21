# 219 — Knowledge distillation

**Part:** 05 Deep Learning > Training Lifecycle & Reuse — Checkpoints, Curricula, Transfer, PEFT, Distillation
**Status:** done
**Started:** 2026-12-21
**Method:** read the primary papers and surveys (Hinton et al. 2015; FitNets; Born-Again; Deep Mutual Learning; DKD; DistilBERT; TinyBERT; MiniLM; SeqKD; GKD; MiniLLM; the Gou and Xu surveys), plus the PyTorch KLDivLoss docs, and cross-checked every number against at least one other source.

## 1. What knowledge distillation is

Knowledge distillation (KD) trains a small **student** model to reproduce the behaviour of a larger **teacher** model. The teacher may be a single big network, an ensemble, or even the student's own earlier version. The student is trained on the teacher's *outputs* rather than (only) on the ground-truth labels.

The idea predates the name. Buciluǎ, Caruana and Niculescu-Mizil's "Model compression" (KDD 2006) trained a small model on pseudo-data labelled by an ensemble and matched the ensemble's logits (https://arxiv.org/abs/1503.02531 cites it; https://en.wikipedia.org/wiki/Knowledge_distillation). Hinton, Vinyals and Dean's 2015 paper gave the modern formulation with soft targets and temperature, and coined the "dark knowledge" story (https://arxiv.org/abs/1503.02531).

Hinton's key reframing: knowledge is not the weights, it is a **learned mapping from inputs to output distributions**. That is why it can move from one architecture to another. The teacher's distribution over wrong classes encodes how it generalizes: a BMW may have a tiny chance of being called a garbage truck, but that is still many times more likely than being called a carrot (https://arxiv.org/html/1503.02531v1, §1).

## 2. The teacher's mistakes are the lesson

A trained classifier rarely outputs a clean one-hot vector. It outputs something like `[0.90, 0.06, 0.01, 0.03]`. The 0.90 is the answer; the rest is the interesting part.

- **Class similarity.** The mass on class 3 says "this 2 resembles a 3 more than a 7". A hard label throws that away.
- **Uncertainty / difficulty.** A teacher that is 60/40 on an ambiguous example tells the student that this example is hard, so the student should not be pushed to memorize it as if it were easy.
- **Regularization.** Soft targets have higher entropy and lower variance across examples, so the student's gradients are less noisy and it can be trained on less data with a higher learning rate (Hinton et al., https://arxiv.org/html/1503.02531v1, §1).

Hinton's MNIST experiment is the clean demonstration. A small 2×800 ReLU net trained on hard labels made **146 test errors**. The same small net, regularized only by matching a big net's soft targets at T = 20, made **74 errors**; the big teacher itself made 67. When all 3s were removed from the transfer set, the distilled net still got 98.6% of the test 3s right after a bias fix, i.e. it could recognize a class it had never seen (https://arxiv.org/html/1503.02531v1, §3).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Three bars of MNIST test errors: the big teacher net makes 67 errors, the small net trained with soft targets makes 74, and the same small net trained on hard labels makes 146.">
<text class="h" x="20" y="22">MNIST test errors (Hinton et al. 2015)</text>
<text class="s m" x="140" y="68" text-anchor="end">big teacher</text>
<rect class="bxo" x="150" y="50" width="119" height="26"/>
<text class="s ok" x="275" y="68">67</text>
<text class="s m" x="140" y="112" text-anchor="end">distilled small</text>
<rect class="bxa" x="150" y="94" width="132" height="26"/>
<text class="s ac" x="288" y="112">74</text>
<text class="s m" x="140" y="156" text-anchor="end">small, hard labels</text>
<rect class="bxw" x="150" y="138" width="260" height="26"/>
<text class="s wa" x="416" y="156">146</text>
<path class="ln" d="M150,174 H410"/>
<text class="s m" x="150" y="192">0</text>
<text class="s m" x="410" y="192" text-anchor="end">146 errors</text>
<text class="s m" x="20" y="216">Same small architecture in the last two bars;</text>
<text class="s m" x="20" y="234">soft targets at T = 20.</text>
</svg>
<figcaption>The same small net lands much closer to its teacher when it learns the full distribution (74 errors) instead of one-hot labels (146).</figcaption>
</figure>

Two cautions. First, a bad teacher's mistakes are not a lesson, they are noise: distilling from a weak or badly calibrated teacher can hurt. Second, the student does not actually match the teacher in general, even when it has the capacity to do so (Stanton et al., "Does Knowledge Distillation Really Work?", https://arxiv.org/abs/2106.05945). The "mistakes are the lesson" slogan describes where the signal comes from, not a guarantee that it arrives.

## 3. Teacher-student training

The classic setup is offline, one-way:

1. Train (or download) the teacher. Freeze it, put it in `eval()` mode.
2. Feed the same batch to teacher and student.
3. Compute the teacher's softened distribution; no gradient flows into the teacher (`torch.no_grad()`, or `detach()`).
4. Backprop only through the student.
5. Deploy the student alone, at T = 1. The teacher is thrown away.

The transfer set can be the original labelled training set, an unlabelled set, or synthetic data. When labels exist, the loss usually combines the distillation term with a normal cross-entropy term. When they do not, only the distillation term remains. Hinton's speech experiment distilled a 10-model ensemble (61.1% frame accuracy) into one model (60.8%) versus a 58.9% baseline trained the same way (https://arxiv.org/html/1503.02531v1, §4.1).

Practical variants:

- **Student initialization.** Start from scratch, or from a subset of the teacher's weights. DistilBERT takes every other layer of BERT as its initialization, which it found important (https://arxiv.org/html/1910.01108v4, §3).
- **Architecture.** The student can be shallower, narrower, a different family entirely, or even the same size as the teacher.
- **Multi-step.** Insert an intermediate "teacher assistant" when the teacher-student gap is too big (Mirzadeh et al., https://arxiv.org/abs/1902.03393).
- **Data-free / black-box.** Distill from generated data or from API outputs only; the teacher's weights are not needed, just its answers.

## 4. Hard and soft labels

A **hard label** is one-hot: `y = [0, 0, 1, 0]`. The cross-entropy is `-log p_y`, and every wrong class contributes nothing.

A **soft label** is the teacher's full distribution: `q = [0.02, 0.11, 0.84, 0.03]`. It carries:

- the relative similarity between classes,
- the teacher's confidence (its implicit uncertainty),
- information about examples the teacher has seen and the student has not.

Information-theoretically, a hard label has entropy 0. A soft label has positive entropy: for the toy distribution `[0.844, 0.114, 0.042]` (logits `[3, 1, 0]` at T = 1), `H = -Σ p ln p ≈ 0.52` nats (0.76 bits). The higher the temperature, the more entropy, up to `ln C` for a uniform distribution.

Soft labels also act as a **regularizer**. In Hinton's speech experiment, training on only 3% of the data gave 44.5% test frame accuracy with hard labels (it overfit, and early stopping was needed) but 57.0% with soft targets, close to the 58.9% of the model trained on 100% (https://arxiv.org/html/1503.02531v1, §6).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two panels. Left, a hard label over three classes A, B and C is 1, 0, 0 with entropy 0. Right, a soft label is 0.844, 0.114 and 0.042 with entropy about 0.52 nats.">
<text class="h" x="120" y="28" text-anchor="middle">hard label</text>
<text class="h" x="360" y="28" text-anchor="middle">soft label (teacher)</text>
<text class="s m" x="72" y="62" text-anchor="middle">A</text>
<text class="s m" x="146" y="62" text-anchor="middle">B</text>
<text class="s m" x="220" y="62" text-anchor="middle">C</text>
<rect class="bxa" x="40" y="72" width="64" height="34"/>
<text class="mono" x="72" y="94" text-anchor="middle">1.00</text>
<rect class="bx" x="114" y="72" width="64" height="34"/>
<text class="mono" x="146" y="94" text-anchor="middle">0.00</text>
<rect class="bx" x="188" y="72" width="64" height="34"/>
<text class="mono" x="220" y="94" text-anchor="middle">0.00</text>
<text class="s m" x="308" y="62" text-anchor="middle">A</text>
<text class="s m" x="372" y="62" text-anchor="middle">B</text>
<text class="s m" x="436" y="62" text-anchor="middle">C</text>
<rect class="bxa" x="280" y="72" width="56" height="34"/>
<text class="mono" x="308" y="94" text-anchor="middle">0.844</text>
<rect class="bx" x="344" y="72" width="56" height="34"/>
<text class="mono" x="372" y="94" text-anchor="middle">0.114</text>
<rect class="bx" x="408" y="72" width="56" height="34"/>
<text class="mono" x="436" y="94" text-anchor="middle">0.042</text>
<text class="s m" x="120" y="140" text-anchor="middle">H = 0</text>
<text class="s m" x="372" y="140" text-anchor="middle">H ≈ 0.52 nats</text>
<text class="s m" x="120" y="176" text-anchor="middle">only the answer</text>
<text class="s m" x="372" y="168" text-anchor="middle">the answer +</text>
<text class="s m" x="372" y="186" text-anchor="middle">how classes relate</text>
<text class="s m" x="240" y="216" text-anchor="middle">same example, logits z = [3, 1, 0]</text>
</svg>
<figcaption>A hard label says which class; a soft label also says how much the others were considered, and that is the extra signal.</figcaption>
</figure>

## 5. Temperature scaling

The softmax with temperature is

```
q_i = exp(z_i / T) / sum_j exp(z_j / T)
```

`T = 1` is the normal softmax. `T > 1` flattens the distribution ("softens" it); `T → ∞` gives the uniform distribution `1/C`; `T < 1` sharpens it. The logits are unchanged, only the scale before the exponential changes.

Why it matters: a confident teacher puts `10^-6` on a wrong class and `10^-9` on another. The ratio is meaningful, but both are essentially zero for the cross-entropy gradient. Raising T lifts the tail into a range where it contributes, so the "dark knowledge" is actually learned (https://arxiv.org/html/1503.02531v1, §2).

For logits `[3, 1, 0]`:

| T | class A | class B | class C |
|---|---|---|---|
| 1 | 0.844 | 0.114 | 0.042 |
| 2 | 0.629 | 0.231 | 0.140 |
| 4 | 0.481 | 0.292 | 0.227 |

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two curves of class probability against temperature for logits 3, 1 and 0. The top class falls from 0.844 at T equal 1 to 0.481 at T equal 4; the bottom class rises from 0.042 to 0.227. Both approach one third.">
<text class="h" x="20" y="22">Softening with temperature</text>
<text class="s m" x="20" y="42">logits z = [3, 1, 0]; p = softmax(z / T)</text>
<path class="gr" d="M70,56 V220"/>
<path class="gr" d="M70,220 H430"/>
<path class="gr dash" d="M70,165 H430"/>
<text class="s m" x="64" y="60" text-anchor="end">1.0</text>
<text class="s m" x="64" y="142" text-anchor="end">0.5</text>
<text class="s m" x="64" y="224" text-anchor="end">0</text>
<text class="s m" x="70" y="238" text-anchor="middle">1</text>
<text class="s m" x="160" y="238" text-anchor="middle">2</text>
<text class="s m" x="250" y="238" text-anchor="middle">3</text>
<text class="s m" x="340" y="238" text-anchor="middle">4</text>
<text class="s m" x="430" y="238" text-anchor="middle">5</text>
<text class="s m" x="250" y="258" text-anchor="middle">temperature T</text>
<text class="s m" x="64" y="169" text-anchor="end">1/3</text>
<path class="la" d="M70,81.6 L160,117 L250,132.8 L340,141.1 L430,146.1"/>
<path class="lo" d="M70,213.1 L160,197 L250,187.9 L340,182.7 L430,179.5"/>
<circle class="fa" cx="70" cy="81.6" r="3"/>
<circle class="fa" cx="340" cy="141.1" r="3"/>
<circle class="fo" cx="70" cy="213.1" r="3"/>
<circle class="fo" cx="340" cy="182.7" r="3"/>
<text class="s ac" x="76" y="76">0.844</text>
<text class="s ac" x="346" y="136">0.481</text>
<text class="s ok" x="76" y="205">0.042</text>
<text class="s ok" x="346" y="198">0.227</text>
<text class="s ac" x="440" y="150">A</text>
<text class="s ok" x="440" y="184">C</text>
</svg>
<figcaption>Higher T compresses the gap between the top class and the rest, so the small probabilities become visible to the student.</figcaption>
</figure>

### The T² factor

With soft targets and temperature T, the gradient of the cross-entropy with respect to a logit is

```
dC/dz_i = (1/T) (q_i - p_i)
```

so its magnitude scales as `1/T`. In the high-temperature limit, expanding `exp(z/T)` and assuming zero-mean logits gives

```
dC/dz_i ≈ (z_i - v_i) / (N T²)
```

which is the gradient of `(1/2) ||z - v||²`. Two consequences (https://arxiv.org/html/1503.02531v1, §2.1):

1. At high T, distillation is equivalent to matching the teacher's logits (zero-meaned per example). Caruana-style logit matching is a special case.
2. When you add a hard-label cross-entropy term, you should multiply the soft term by **T²** so that changing T does not silently change the balance between the two terms. This is the most commonly forgotten detail in KD code.

At lower T the student pays less attention to logits far below the mean. Hinton argues that can help when the student is much smaller than the teacher, because those very negative logits are noisy; empirically the best T depends on student size (T between 2.5 and 4 for a 30-unit MNIST net, T > 8 for a wide one).

## 6. The distillation loss

The standard objective is

```
L = α · T² · KL(q_T || p_S) + (1 - α) · CE(y, p_S)
```

where `q_T = softmax(v / T)` is the teacher distribution, `p_S = softmax(z / T)` the student's, `y` the hard label, and `CE` is computed at T = 1 on the raw student logits. Because `H(q_T)` does not depend on the student, minimizing `KL(q_T || p_S)` is the same as minimizing the cross-entropy with soft targets, which is how Hinton wrote it (https://arxiv.org/html/1503.02531v1, §2).

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="The loss split into two cards. The soft-target card computes KL between the teacher and student distributions and multiplies by T squared and alpha. The hard-label card computes cross entropy between the student and label, times one minus alpha. The two add into L.">
<text class="h" x="20" y="22">The distillation loss, in two terms</text>
<rect class="bx" x="20" y="36" width="440" height="86" rx="6"/>
<text class="s m" x="32" y="56">soft-target term</text>
<rect class="bxa" x="32" y="66" width="58" height="30"/>
<text class="mono" x="61" y="86" text-anchor="middle">p_T</text>
<rect class="bxa" x="104" y="66" width="72" height="30"/>
<text class="mono" x="140" y="86" text-anchor="middle">log p_S</text>
<rect class="bx" x="196" y="66" width="48" height="30"/>
<text class="mono" x="220" y="86" text-anchor="middle">KL</text>
<rect class="bx" x="264" y="66" width="54" height="30"/>
<text class="mono" x="291" y="86" text-anchor="middle">× T²</text>
<rect class="bx" x="338" y="66" width="54" height="30"/>
<text class="mono" x="365" y="86" text-anchor="middle">× α</text>
<text class="s" x="404" y="86">= L_kd</text>
<rect class="bx" x="20" y="132" width="440" height="76" rx="6"/>
<text class="s m" x="32" y="152">hard-label term</text>
<rect class="bxa" x="32" y="160" width="58" height="30"/>
<text class="mono" x="61" y="180" text-anchor="middle">y</text>
<rect class="bxa" x="104" y="160" width="72" height="30"/>
<text class="mono" x="140" y="180" text-anchor="middle">p_S(T=1)</text>
<rect class="bx" x="196" y="160" width="48" height="30"/>
<text class="mono" x="220" y="180" text-anchor="middle">CE</text>
<rect class="bx" x="264" y="160" width="66" height="30"/>
<text class="mono" x="297" y="180" text-anchor="middle">× (1−α)</text>
<text class="s" x="342" y="180">= L_ce</text>
<rect class="bxo" x="20" y="220" width="440" height="32" rx="6"/>
<text class="mono" x="240" y="241" text-anchor="middle">L = α·T²·KL + (1−α)·CE</text>
</svg>
<figcaption>Only the soft-target term uses the high temperature; the hard-label term always runs at T = 1, and T² keeps the two balanced.</figcaption>
</figure>

Practical points:

- **KL direction.** Forward `KL(q_T || p_S)` forces the student to cover all of the teacher's mass ("mass-covering"). Reverse `KL(p_S || q_T)` lets it focus on the teacher's modes ("mode-seeking"). MiniLLM argues reverse KL is better for generative LMs, because forward KL makes the student overestimate the teacher's low-probability regions (https://arxiv.org/abs/2306.08543).
- **PyTorch.** `nn.KLDivLoss` expects the input in log-space (`log_softmax`) and the target as probabilities (or log-probabilities with `log_target=True`). Its default `reduction="mean"` divides by all elements, which is not the true KL; use `reduction="batchmean"` (https://docs.pytorch.org/docs/2.16/generated/torch.nn.KLDivLoss.html).
- **Extras.** DistilBERT adds a cosine embedding loss between student and teacher hidden states on top of KD and masked LM (https://arxiv.org/html/1910.01108v4, §2).
- **Relation to label smoothing.** Yuan et al. prove that KD is a form of *learned* label smoothing, and that label smoothing is a virtual teacher. Their teacher-free KD, where the student learns from its own T=1 predictions or a fixed designed distribution, is competitive with distillation from a superior teacher (https://arxiv.org/abs/1909.11723).

## 7. What actually transfers (and whether it works)

The naive story is "the student learns the teacher's knowledge". Careful experiments give a more interesting picture.

**Target vs non-target classes.** DKD (Zhao et al., CVPR 2022) splits the KD loss into

```
KD = TCKD + (1 - p_t^T) · NCKD
```

where TCKD is a binary KL on "target class vs all the rest" and NCKD is a KL over the renormalized non-target classes. Findings (https://arxiv.org/abs/2203.08679):

- TCKD alone is useless or harmful on easy data (a 2.3% drop for WRN-16-2), but it helps on hard data (strong augmentation, noisy labels, ImageNet). It transfers the *difficulty* of an example.
- NCKD alone is as good or better than full KD. The non-target classes are the main "dark knowledge".
- Classic KD couples NCKD with `(1 - p_t^T)`, so the more confident the teacher, the weaker the useful term. Decoupling with `α·TCKD + β·NCKD` beat plain KD by 1–3 points on CIFAR-100 (e.g. ResNet32×4 → ResNet8×4: 73.33 → 76.32).

**Capacity gap.** A more accurate teacher is not automatically a better teacher. Cho and Hariharan ("On the Efficacy of Knowledge Distillation", ICCV 2019) show that larger teachers often distill worse, because a small student cannot mimic them, and that stopping the teacher's training early can help (https://arxiv.org/abs/1910.01348). The teacher-assistant fix inserts an intermediate model: teacher → assistant → student (https://arxiv.org/abs/1902.03393).

**Matching is not the goal.** Stanton et al. (NeurIPS 2021) measure the teacher-student distribution gap and find it surprisingly large even when the student has enough capacity to match the teacher. They attribute much of it to optimization difficulty, and show that a closer match to the teacher does not always generalize better (https://arxiv.org/abs/2106.05945).

**Students can beat teachers.** With identical student and teacher architecture, Born-Again networks improve on their teachers over generations (3.5% validation error on CIFAR-10, 15.5% on CIFAR-100) (https://arxiv.org/abs/1805.04770). Mutual learning does the same without any pretrained teacher (https://arxiv.org/abs/1706.00384). KD is therefore partly a regularizer and an ensemble effect, not only compression.

## 8. Feature distillation

Matching only the output distribution is *logit distillation*. *Feature distillation* also matches intermediate representations: hidden states, attention maps, or relations between examples.

- **FitNets** (Romero et al., 2015): the student has a *hint layer*; a small learned regressor maps its features to the teacher's hint-layer shape, and MSE is minimized there in a first stage, followed by normal KD. This lets a student that is deeper and thinner than the teacher outperform it on CIFAR-10 with 10.4× fewer parameters (https://arxiv.org/abs/1412.6550).
- **Attention transfer** (Zagoruyko and Komodakis, 2017): match the attention maps (per-channel squared activations, summed over channels and normalized) instead of raw features (https://arxiv.org/abs/1612.03928).
- **RKD** (Park et al., CVPR 2019): transfer relations between examples, with distance-wise and angle-wise losses, rather than each example's activation (https://arxiv.org/abs/1904.05068).
- **CRD** (Tian et al., ICLR 2020): treat representation matching as contrastive learning, which captures more structural information than KL on logits (https://arxiv.org/abs/1910.10699).
- **ReviewKD** (Chen et al., CVPR 2021): connect teacher and student features across *levels*, not only same-stage pairs, with a nested review mechanism (https://arxiv.org/abs/2104.09044).
- **Transformers:** TinyBERT distills embedding, attention matrices, hidden states and the prediction layer, in both general and task-specific stages (https://arxiv.org/abs/1909.10351); MiniLM distills the last layer's self-attention (attention distributions plus value dot-products) (https://arxiv.org/abs/2002.10957).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Teacher blocks on the left and student blocks on the right. The student's second block goes through a learned regressor and is compared by MSE with the teacher's second block. Both logits are compared by KL.">
<text class="h" x="20" y="22">Feature (hint) distillation</text>
<rect class="bx" x="20" y="38" width="140" height="34"/>
<text class="s" x="90" y="59" text-anchor="middle">teacher block 1</text>
<rect class="bxa" x="20" y="90" width="140" height="34"/>
<text class="s" x="90" y="111" text-anchor="middle">teacher block 2</text>
<rect class="bx" x="20" y="142" width="140" height="34"/>
<text class="s" x="90" y="163" text-anchor="middle">teacher block 3</text>
<rect class="bx" x="20" y="206" width="140" height="30"/>
<text class="s" x="90" y="226" text-anchor="middle">teacher logits</text>
<rect class="bx" x="280" y="38" width="140" height="34"/>
<text class="s" x="350" y="59" text-anchor="middle">student block 1</text>
<rect class="bxo" x="280" y="90" width="140" height="34"/>
<text class="s" x="350" y="111" text-anchor="middle">student block 2</text>
<rect class="bx" x="280" y="206" width="140" height="30"/>
<text class="s" x="350" y="226" text-anchor="middle">student logits</text>
<rect class="bx" x="190" y="90" width="70" height="34"/>
<text class="s" x="225" y="111" text-anchor="middle">regressor</text>
<path class="ln" d="M280,107 H262" marker-end="url(#r219a)"/>
<path class="ln" d="M190,107 H162" marker-end="url(#r219a)"/>
<text class="s ac" x="225" y="142" text-anchor="middle">MSE</text>
<path class="ln dash" d="M280,221 H162" marker-end="url(#r219a)"/>
<text class="s ac" x="225" y="240" text-anchor="middle">KL on logits</text>
<defs><marker id="r219a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Hints pull a middle student layer toward a middle teacher layer (through a regressor if the widths differ); logits are still matched at the end.</figcaption>
</figure>

Note the `defs` at the end: SVG allows it anywhere. I put it last here to keep the drawing readable.

## 9. Self-distillation

Self-distillation uses the model itself as the teacher.

- **Born-Again networks** (Furlanello et al., ICML 2018): train a student with the same architecture as the teacher, then repeat. Each generation outperforms the previous one on CIFAR-10/100. They also study confidence-weighted targets and permuted teacher predictions to separate what in the teacher output matters (https://arxiv.org/abs/1805.04770).
- **Be Your Own Teacher** (Zhang et al., 2019): split a deep CNN into sections; the deeper sections teach the shallower ones through their own soft outputs and attention maps. Average accuracy gain 2.65% across architectures (https://arxiv.org/abs/1905.08094).
- **Dropout self-KD** (Lee et al., 2022): different dropout masks produce different sub-models; distill their posteriors into each other, no extra parameters or data (https://arxiv.org/abs/2208.05642).
- **Progressive self-KD** (Kim et al., ICCV 2021): blend the hard target with the model's own past predictions, which softens targets progressively and acts like hard-example mining (https://arxiv.org/abs/2006.12000).
- **Teacher-free KD** (Yuan et al., CVPR 2020): a manually designed distribution or the student's own T=1 prediction is enough; it shows the regularizing effect is a big part of the gain (https://arxiv.org/abs/1909.11723).

Why it works is still debated. Candidate explanations: softer targets regularize, the student sees a "smoothed" version of its own decision boundary, and sequential training has an ensemble-like effect. It is not simply "more knowledge", since the teacher and student are identical.

## 10. Online distillation

Offline KD needs a pretrained teacher. **Online KD** trains several models at once and lets them teach each other during training.

- **Deep Mutual Learning (DML)** (Zhang et al., CVPR 2018): each student minimizes its own CE plus a KL to its peer, in both directions. No teacher is needed, and a pair of simple students can outperform distillation from a stronger static teacher (https://arxiv.org/abs/1706.00384).
- **OKDDip** (Chen et al., AAAI 2020): multiple auxiliary peers plus a group leader; each peer has its own attention-based aggregation of the others' predictions, which preserves diversity, and the ensemble is distilled into the leader (https://arxiv.org/abs/1912.00350).
- **SOKD / SwitOKD**: combine the stable supervision of a real teacher with peer learning; SwitOKD switches the teacher off and on to keep the "distillation gap" in a useful range (https://arxiv.org/abs/2111.11747, https://arxiv.org/abs/2209.04996).

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Three modes side by side. Offline: a frozen teacher sends one-way knowledge to a student. Self: a model sends knowledge to its own next generation. Online: two peers send knowledge to each other in both directions.">
<text class="h" x="75" y="22" text-anchor="middle">offline</text>
<text class="h" x="240" y="22" text-anchor="middle">self</text>
<text class="h" x="400" y="22" text-anchor="middle">online</text>
<rect class="bx dash" x="20" y="40" width="110" height="40"/>
<text class="s" x="75" y="64" text-anchor="middle">teacher (fixed)</text>
<rect class="bxa" x="20" y="110" width="110" height="40"/>
<text class="s" x="75" y="134" text-anchor="middle">student</text>
<path class="ln" d="M75,80 V108" marker-end="url(#r219b)"/>
<text class="s m" x="75" y="176" text-anchor="middle">one-way</text>
<rect class="bx" x="185" y="40" width="110" height="40"/>
<text class="s" x="240" y="64" text-anchor="middle">model</text>
<rect class="bxa" x="185" y="110" width="110" height="40"/>
<text class="s" x="240" y="134" text-anchor="middle">next generation</text>
<path class="ln" d="M240,80 V108" marker-end="url(#r219b)"/>
<text class="s m" x="240" y="176" text-anchor="middle">own targets</text>
<rect class="bxa" x="345" y="40" width="110" height="40"/>
<text class="s" x="400" y="64" text-anchor="middle">peer A</text>
<rect class="bxa" x="345" y="110" width="110" height="40"/>
<text class="s" x="400" y="134" text-anchor="middle">peer B</text>
<path class="ln" d="M380,80 V108" marker-end="url(#r219b)"/>
<path class="ln" d="M420,110 V82" marker-end="url(#r219b)"/>
<text class="s m" x="400" y="176" text-anchor="middle">mutual, no teacher</text>
<defs><marker id="r219b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Who teaches whom is the whole difference: a fixed teacher, yourself, or your peers.</figcaption>
</figure>

## 11. Sequence models and LLMs

For classification the teacher's distribution is a vector. For sequence models it is a distribution over whole sequences, which is intractable. Three approaches dominate:

- **Word-level KD**: match the teacher's next-token distribution at each position, as in classification.
- **Sequence-level KD (SeqKD)** (Kim and Rush, EMNLP 2016): generate sequences with the teacher (beam search) and train the student on those hard sequences. Surprisingly effective: the best student runs 10× faster than the teacher with little loss and beats a non-distilled baseline by 4.2/1.7 BLEU (greedy/beam). The authors even report that seq-level KD on the *original* teacher reduces the need for beam search (https://arxiv.org/abs/1606.07947).
- **On-policy KD**: let the student generate, then ask the teacher to score those sequences. GKD (Agarwal et al., ICLR 2024) generalizes this, supports forward KL, reverse KL or JSD, and can be mixed with RL fine-tuning (https://arxiv.org/abs/2306.13649). MiniLLM uses reverse KL with an on-policy policy-gradient objective for white-box LLM distillation (https://arxiv.org/abs/2306.08543).

Landmark model distillations:

- **DistilBERT** (Sanh et al., 2019): 40% fewer parameters, 60% faster inference, 97% of BERT-base's GLUE score, with a triple loss (masked LM + KD + cosine embedding) and layer-skipping initialization (https://arxiv.org/html/1910.01108v4).
- **TinyBERT** (Jiao et al., 2020): 4 layers reach 96.8% of BERT-base on GLUE, 7.5× smaller and 9.4× faster; two-stage general + task-specific distillation (https://arxiv.org/abs/1909.10351).
- **MiniLM** (Wang et al., 2020): 50% of the parameters with more than 99% of the accuracy on SQuAD 2.0 and several GLUE tasks (https://arxiv.org/abs/2002.10957).

Two negative results worth remembering. Imitation models trained on a proprietary LLM's outputs can look excellent to human raters while closing little of the actual capability gap, because they copy style but not factuality (Gudibande et al., https://arxiv.org/abs/2305.15717). And distillation is not free accuracy: "distillation scaling laws" finds compute-optimal allocations, and notes that if you must train the teacher *and* only want one student, plain supervised learning is generally preferable (Busbridge et al., ICML 2025, https://arxiv.org/abs/2502.08606).

## 12. Compression trade-offs and a practical recipe

KD is one point in a family of compression tools. Pruning removes weights, quantization reduces bits per weight, and KD trains a new, usually smaller, model. They compose: DistilBERT is 40% smaller and 60% faster; pruning on top of SeqKD gave a student with 13× fewer parameters at −0.4 BLEU (https://arxiv.org/abs/1606.07947).

A defensible default recipe:

1. Start from the best teacher you can afford, but validate the student's gain; try early stopping or a teacher assistant if the gap is large.
2. Use T = 2–4 for small students, higher for very small ones; tune T and α together, and always multiply the KD term by T².
3. Keep the hard-label CE term (α < 1), unless labels are unavailable or noisy.
4. Initialize the student from the teacher when the architectures allow it.
5. Add feature hints only if you have the compute and a sensible layer pairing.
6. Evaluate the student on the downstream metric, not on how well it matches the teacher: the two can disagree.

## 13. Gotchas

- Forgetting the **T²** factor, then blaming T for changing the balance.
- Using temperature at inference. Deploy at T = 1.
- Leaving the teacher in train mode (dropout, batch norm updates) and getting noisy targets.
- Not detaching the teacher's logits, so gradients flow into the teacher.
- Passing probabilities instead of log-probabilities to `KLDivLoss`, or using `reduction="mean"` and getting a loss that is off by the number of classes.
- Mismatched class order between teacher and student.
- Distilling from an overconfident or miscalibrated teacher: the dark knowledge has been squashed.
- Assuming a bigger teacher is better. Measure.
- Expecting the student to match the teacher. It often does not, and that is not always bad.

## 14. Sources

- Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network*, 2015: https://arxiv.org/abs/1503.02531
- Romero et al., *FitNets: Hints for Thin Deep Nets*, 2015: https://arxiv.org/abs/1412.6550
- Furlanello et al., *Born Again Neural Networks*, ICML 2018: https://arxiv.org/abs/1805.04770
- Zhang et al., *Deep Mutual Learning*, CVPR 2018: https://arxiv.org/abs/1706.00384
- Zhao et al., *Decoupled Knowledge Distillation*, CVPR 2022: https://arxiv.org/abs/2203.08679
- Gou et al., *Knowledge Distillation: A Survey*, IJCV 2021: https://arxiv.org/abs/2006.05525
- Sanh et al., *DistilBERT*, 2019: https://arxiv.org/abs/1910.01108
- Jiao et al., *TinyBERT*, 2020: https://arxiv.org/abs/1909.10351
- Wang et al., *MiniLM*, 2020: https://arxiv.org/abs/2002.10957
- Kim and Rush, *Sequence-Level Knowledge Distillation*, EMNLP 2016: https://arxiv.org/abs/1606.07947
- Agarwal et al., *GKD: On-Policy Distillation of Language Models*, ICLR 2024: https://arxiv.org/abs/2306.13649
- Gu et al., *MiniLLM: On-Policy Distillation of Large Language Models*, ICLR 2024: https://arxiv.org/abs/2306.08543
- Zagoruyko and Komodakis, *Paying More Attention to Attention*, ICLR 2017: https://arxiv.org/abs/1612.03928
- Park et al., *Relational Knowledge Distillation*, CVPR 2019: https://arxiv.org/abs/1904.05068
- Tian et al., *Contrastive Representation Distillation*, ICLR 2020: https://arxiv.org/abs/1910.10699
- Chen et al., *Distilling Knowledge via Knowledge Review*, CVPR 2021: https://arxiv.org/abs/2104.09044
- Zhang et al., *Be Your Own Teacher*, 2019: https://arxiv.org/abs/1905.08094
- Lee et al., *Self-Knowledge Distillation via Dropout*, 2022: https://arxiv.org/abs/2208.05642
- Kim et al., *Self-Knowledge Distillation with Progressive Refinement of Targets*, ICCV 2021: https://arxiv.org/abs/2006.12000
- Yuan et al., *Revisiting Knowledge Distillation via Label Smoothing Regularization*, CVPR 2020: https://arxiv.org/abs/1909.11723
- Cho and Hariharan, *On the Efficacy of Knowledge Distillation*, ICCV 2019: https://arxiv.org/abs/1910.01348
- Mirzadeh et al., *Improved Knowledge Distillation via Teacher Assistant*, AAAI 2020: https://arxiv.org/abs/1902.03393
- Stanton et al., *Does Knowledge Distillation Really Work?*, NeurIPS 2021: https://arxiv.org/abs/2106.05945
- Chen et al., *Online Knowledge Distillation with Diverse Peers*, AAAI 2020: https://arxiv.org/abs/1912.00350
- Liu et al., *Semi-Online Knowledge Distillation*, BMVC 2021: https://arxiv.org/abs/2111.11747
- Qian et al., *Switchable Online Knowledge Distillation*, ECCV 2022: https://arxiv.org/abs/2209.04996
- Gudibande et al., *The False Promise of Imitating Proprietary LLMs*, 2023: https://arxiv.org/abs/2305.15717
- Busbridge et al., *Distillation Scaling Laws*, ICML 2025: https://arxiv.org/abs/2502.08606
- Xu et al., *A Survey on Knowledge Distillation of Large Language Models*, 2024: https://arxiv.org/abs/2402.13116
- PyTorch, *KLDivLoss* docs: https://docs.pytorch.org/docs/2.16/generated/torch.nn.KLDivLoss.html
- Wikipedia, *Knowledge distillation*: https://en.wikipedia.org/wiki/Knowledge_distillation
