# 052 — Training loop stability (report)

**Part:** Python & Scientific Computing
**Status:** research phase done
**Started:** 2026-10-23
**Notes:** 28 source notes in `notes/`

## 0. What this is

Training loop stability is the engineering discipline of decisions whose arithmetic keeps a model's numbers sane for millions of steps. It is not one technique — it is an interaction of normalization placement, precision, clipping threshold, warmup schedule, learning rate, batch size, data quality, and initialization each adding a small margin of safety. Remove one and the run may still work; remove two and it probably will not. This report collates the 28 sources into the structure used by the research team.

## 1. Core mechanism (one sentence to anchor all the rest)

Backpropagation composes per-layer Jacobian matrices. The gradient reaching layer l is (up to local factors) the product of L−l Jacobians. Spectral norm below 1 in every layer → the product shrinks geometrically (vanishing gradients). Spectral norm above 1 → the product grows geometrically (exploding gradients, NaN). Every stability technique in this report buys a margin on that product or on the arithmetic that evaluates it. (Sources: d2l-numerical-stability-init, ml-handbook-training-deep-networks, stacktrick-interviews-training, kes)

## 2. Topics in short

### 2.1 Training loop stability — overview

- Google DL Tuning Playbook FAQ: identify instability by sweeping learning rate and plotting loss above lr*; log the L2 norm of the full gradient; fixes in order: warmup, gradient clipping, new optimizer, residual+normalization, normalize-before-residual, initialize residual branches to zero; lower LR as last resort. Early instability and late instability are different problems with different fixes. (google-dl-tuning-playbook-faq)
- Wes Kennedy: NaN of one tensor in one attention head propagates through the forward pass, enters the loss, through the backward pass to every gradient on every GPU. One corruption in one step = the whole cluster contaminated. Detection costs 1–2% of step time but is "non-negotiable at scale." The stability tax (checkpointing, NaN checks, clipping, conservative LR, warmup) adds 5–10% to total cost; without it, the run would fail. (wes-kennedy-training-stability)

<figure class="dg">
<svg viewBox="0 0 480 348" role="img" aria-label="One NaN in one attention head flows through the forward pass so the loss is NaN, then through the backward pass so every gradient is NaN, then through all-reduce, which averages gradients across GPUs, so GPU 0 to GPU 3 all hold NaN gradients."><title>One NaN in one attention head flows through the forward pass so the loss is NaN, then through the backward pass so every gradient is NaN, then through all-reduce, which averages gradients across GPUs, so GPU 0 to GPU 3 all hold NaN gradients.</title><desc>NaN never stays local: any arithmetic with NaN gives NaN, so one bad value reaches the loss, every gradient and every GPU in one step.</desc>
<defs><marker id="d077a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="110" y="20" width="260" height="36" rx="6"/><text class="s" x="240" y="43" text-anchor="middle">NaN in one attention head</text>
<path class="lw" d="M240,56 V82" marker-end="url(#d077a)"/>
<rect class="bx" x="110" y="84" width="260" height="36" rx="6"/><text class="s" x="240" y="107" text-anchor="middle">forward pass → loss = NaN</text>
<path class="lw" d="M240,120 V146" marker-end="url(#d077a)"/>
<rect class="bx" x="110" y="148" width="260" height="36" rx="6"/><text class="s" x="240" y="171" text-anchor="middle">backward → every grad NaN</text>
<path class="lw" d="M240,184 V210" marker-end="url(#d077a)"/>
<rect class="bx" x="110" y="212" width="260" height="36" rx="6"/><text class="s" x="240" y="235" text-anchor="middle">all-reduce: average grads</text>
<path class="lw" d="M180,248 L70,274" marker-end="url(#d077a)"/><path class="lw" d="M220,248 L183,274" marker-end="url(#d077a)"/><path class="lw" d="M260,248 L297,274" marker-end="url(#d077a)"/><path class="lw" d="M300,248 L410,274" marker-end="url(#d077a)"/>
<rect class="bxw" x="20" y="276" width="95" height="44" rx="5"/><text class="s" x="67" y="294" text-anchor="middle">GPU 0</text><text class="s wa" x="67" y="312" text-anchor="middle">NaN</text>
<rect class="bxw" x="135" y="276" width="95" height="44" rx="5"/><text class="s" x="182" y="294" text-anchor="middle">GPU 1</text><text class="s wa" x="182" y="312" text-anchor="middle">NaN</text>
<rect class="bxw" x="250" y="276" width="95" height="44" rx="5"/><text class="s" x="297" y="294" text-anchor="middle">GPU 2</text><text class="s wa" x="297" y="312" text-anchor="middle">NaN</text>
<rect class="bxw" x="365" y="276" width="95" height="44" rx="5"/><text class="s" x="412" y="294" text-anchor="middle">GPU 3</text><text class="s wa" x="412" y="312" text-anchor="middle">NaN</text>
<text class="s m" x="240" y="340" text-anchor="middle">a per-step check costs 1–2% of step time</text>
</svg>
<figcaption>NaN never stays local: any arithmetic with NaN gives NaN, so one bad value reaches the loss, every gradient and every GPU in one step.</figcaption>
</figure>

- Fermi: failures are (crash: nan/inf; stagnation: plateaus; generalization: train healthy, val diverges). The diagnostic sequence is: memorization test → loss curve → per-layer gradient norms → activation histograms → LR range test → normalization checks. `nan` in the loss is propagated from the forward pass, while the backward pass merely carries it. The loss value at issue is more diagnostic than any gradient statistic. (fermi-debugging-training)

### 2.2 Overfitting and underfitting

- TensorFlow (official): overfitting = train loss keeps falling while val loss peaks/stagnates; underfitting = both stay high (too little capacity, too much regularization, not enough epochs). Remedies in order: more data, augmentation, early stopping, weight decay (L2 = weight decay), dropout. Small model first, add capacity until diminishing returns. "The real challenge is generalization, not fitting." (tensorflow-overfit-underfit)
- KubeDojo: the loss-curve shapes and their causes — healthy convergence, underfitting, overfitting, LR too high, LR too low, noisy/unshuffled data, warmup flat then drop. Timing matters: late-epoch divergence implicates memorization of noise; divergence from epoch 1 implicates train/eval mismatch or validation contamination. (kubendojo-training-diagnostics)
- AI Roads: curves first, then predictions and gradients. A six-step order: curves, predictions, gradients, data, hyperparameters, model. "This order is deliberately boring. That is why it works." (airoads-training-diagnosis)
- Sean Egan: name the symptom (finite-bad-run vs NaN vs widening gap vs slow) before choosing a checksum. A repair needs a named check on appropriate data. A jump from one setting to another within the noise floor rejects nothing. (sean-egan-when-it-goes-wrong)

### 2.3 Gradient explosion and vanishing

- d2l: sigmoid's derivative never exceeds 0.25 — 10 layers shrink the gradient by 0.25^10 ≈ 10^-6. ReLU's slope is exactly 1 for active units. The mechanism is the matrix product over layers, empirically demonstrated by multiplying 100 random matrices. (d2l-numerical-stability-init)

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Log-scale sketch of gradient size after passing back through n layers, n from 0 to 10. With factor 2 per layer it grows to 1024. With factor 1, like an active ReLU, it stays 1. With factor 0.25, the sigmoid's best case, it falls to 0.25 to the 10th, about 1e-6."><title>Log-scale sketch of gradient size after passing back through n layers, n from 0 to 10. With factor 2 per layer it grows to 1024. With factor 1, like an active ReLU, it stays 1. With factor 0.25, the sigmoid's best case, it falls to 0.25 to the 10th, about 1e-6.</title><desc>The gradient is a product of per-layer factors, so on a log scale it moves in a straight line: up when the factor is over 1, down when under 1.</desc>
<line class="gr" x1="70" y1="40" x2="440" y2="40"/><line class="gr" x1="70" y1="115" x2="440" y2="115"/><line class="gr" x1="70" y1="190" x2="440" y2="190"/><line class="gr" x1="70" y1="265" x2="440" y2="265"/>
<line class="ln" x1="70" y1="32" x2="70" y2="272"/><line class="ln" x1="70" y1="272" x2="440" y2="272"/>
<text class="s m" x="64" y="44" text-anchor="end">1e3</text><text class="s m" x="64" y="119" text-anchor="end">1</text><text class="s m" x="64" y="194" text-anchor="end">1e-3</text><text class="s m" x="64" y="269" text-anchor="end">1e-6</text>
<text class="s m" x="70" y="290" text-anchor="middle">0</text><text class="s m" x="255" y="290" text-anchor="middle">5</text><text class="s m" x="440" y="290" text-anchor="middle">10</text>
<text class="s m" x="255" y="310" text-anchor="middle">layers passed back (n)</text>
<text class="s m" x="18" y="152" text-anchor="middle" transform="rotate(-90 18 152)">gradient size (log)</text>
<path class="lw" d="M70,115 L440,39.7"/>
<path class="lo" d="M70,115 L440,115"/>
<path class="la" d="M70,115 L440,265.5"/>
<circle class="fw" cx="440" cy="39.7" r="4"/><circle class="fa" cx="440" cy="265.5" r="4"/>
<text class="s wa" x="250" y="64" text-anchor="middle">×2 per layer: 1024</text>
<text class="s ok" x="330" y="106" text-anchor="middle">×1 (active ReLU): 1</text>
<text class="s ac" x="90" y="252">×0.25 (sigmoid): ≈ 1e-6</text>
</svg>
<figcaption>The gradient is a product of per-layer factors, so on a log scale it moves in a straight line: up when the factor is over 1, down when under 1.</figcaption>
</figure>

- ML Handbook: the same variance derivation can be read forward (pre-activation scale) or backward (gradient scale). vanishing = early layers are useless, heavy layer = forward-only; exploding = early layers get enormous gradients, loss becomes NaN. The table of activation×initialization pairs: tanh/sigmoid/id → Xavier (2/(fan_in+fan_out)); ReLU/leaky/GELU → He (2/fan_in). (ml-handbook-training-deep-networks)
- Ioffe & Szegedy: internal covariate shift — the distribution of each layer's inputs changes during training as previous parameters change. BN fixes value distribution, allows high LR and less careful initialization, acts as a regularizer. Scale invariance: BN(Wu) = BN((aW)u), so gradient propagation is unaffected by the absolute scale of the weights. (i-offe-szegedy-batchnorm)
- Princeton COS514: post-norm normalizes the residual output (gradient passes through normalization, gets damped); pre-norm bypasses it with the residual highway. Control of the residual branch variance explodes if the final layer of the branch isn't zero-initialized. (princeton-batchnorm-lecture)

<figure class="dg">
<svg viewBox="0 0 480 344" role="img" aria-label="Two residual blocks. Post-norm: x goes through the sublayer, is added back to x, then passes Norm, so both the main and the skip path go through Norm. Pre-norm: x goes through Norm then the sublayer and is added back to x; the skip path from x to the output has no Norm, a clean residual highway."><title>Two residual blocks. Post-norm: x goes through the sublayer, is added back to x, then passes Norm, so both the main and the skip path go through Norm. Pre-norm: x goes through Norm then the sublayer and is added back to x; the skip path from x to the output has no Norm, a clean residual highway.</title><desc>Pre-norm moves Norm inside the branch, so the skip path carries x and its gradient straight through every block.</desc>
<defs><marker id="d077b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d077c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d077d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="22" text-anchor="middle">post-norm</text>
<text class="h" x="360" y="22" text-anchor="middle">pre-norm</text>
<text class="mono" x="120" y="50" text-anchor="middle">x</text>
<path class="ln" d="M120,56 V86" marker-end="url(#d077b)"/>
<rect class="bx" x="50" y="88" width="140" height="36" rx="6"/><text class="s" x="120" y="111" text-anchor="middle">sublayer</text>
<path class="ln" d="M120,124 V150" marker-end="url(#d077b)"/>
<circle class="bx" cx="120" cy="164" r="12"/><text x="120" y="169" text-anchor="middle">+</text>
<path class="ln" d="M128,44 H205 V164 H134" marker-end="url(#d077b)"/>
<path class="lw" d="M120,176 V202" marker-end="url(#d077d)"/>
<rect class="bxw" x="50" y="204" width="140" height="36" rx="6"/><text class="s" x="120" y="227" text-anchor="middle">Norm</text>
<path class="lw" d="M120,240 V266" marker-end="url(#d077d)"/>
<text class="s mono" x="120" y="284" text-anchor="middle">out</text>
<text class="s wa" x="120" y="312" text-anchor="middle">every path hits Norm</text>
<text class="mono" x="360" y="50" text-anchor="middle">x</text>
<path class="ln" d="M360,56 V86" marker-end="url(#d077b)"/>
<rect class="bxa" x="290" y="88" width="140" height="36" rx="6"/><text class="s" x="360" y="111" text-anchor="middle">Norm</text>
<path class="ln" d="M360,124 V150" marker-end="url(#d077b)"/>
<rect class="bx" x="290" y="152" width="140" height="36" rx="6"/><text class="s" x="360" y="175" text-anchor="middle">sublayer</text>
<path class="ln" d="M360,188 V214" marker-end="url(#d077b)"/>
<circle class="bx" cx="360" cy="228" r="12"/><text x="360" y="233" text-anchor="middle">+</text>
<path class="lo" d="M368,44 H448 V228 H374" marker-end="url(#d077c)"/>
<path class="ln" d="M360,240 V266" marker-end="url(#d077b)"/>
<text class="s mono" x="360" y="284" text-anchor="middle">out</text>
<text class="s ok" x="360" y="312" text-anchor="middle">skip path: no Norm</text>
<text class="s ok" x="360" y="330" text-anchor="middle">(residual highway)</text>
</svg>
<figcaption>Pre-norm moves Norm inside the branch, so the skip path carries x and its gradient straight through every block.</figcaption>
</figure>

- Stacktrick: the gradient reaching an early layer is a product of one factor per layer. Saturating activations and bad init are common causes. Init, normalization, and residuals fix vanishing. Clipping only addresses exploding gradients. (stacktrick-interviews-training)

### 2.4 Learning rate schedules

- D2L: cosine decay glides from η_0 to η_T with no kinks. Warmup reduces sharpness so the network can tolerate a larger target LR. Warmup-stable-decay (WSD, Hu et al. 2024, MiniCPM): warm up, hold the peak rate constant for most of the run, decay only the final 10–20%. "Every plateau checkpoint is a horizon-free starting point." (d2l-learning-rate-scheduling)

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Two learning-rate schedules over training steps. Top: a short linear warmup to the peak, then cosine decay that glides smoothly down to near zero. Bottom, warmup-stable-decay: the same warmup, then the peak held flat for most of the run, then decay only in the final 10 to 20 percent of steps."><title>Two learning-rate schedules over training steps. Top: a short linear warmup to the peak, then cosine decay that glides smoothly down to near zero. Bottom, warmup-stable-decay: the same warmup, then the peak held flat for most of the run, then decay only in the final 10 to 20 percent of steps.</title><desc>Both start with warmup; cosine decays the whole way, while WSD holds the peak and only decays at the very end.</desc>
<text class="s" x="20" y="24">warmup + cosine</text>
<line class="ln" x1="60" y1="36" x2="60" y2="130"/><line class="ln" x1="60" y1="130" x2="450" y2="130"/>
<path class="la" d="M60,130 L80,50 L98.5,50.5 L117.0,52.0 L135.5,54.4 L154.0,57.6 L172.5,61.7 L191.0,66.5 L209.5,71.8 L228.0,77.6 L246.5,83.7 L265.0,90.0 L283.5,96.3 L302.0,102.4 L320.5,108.2 L339.0,113.5 L357.5,118.3 L376.0,122.4 L394.5,125.6 L413.0,128.0 L431.5,129.5 L450.0,130.0"/>
<text class="s m" x="52" y="54" text-anchor="end">peak</text>
<text class="s m" x="84" y="112">warmup</text>
<text class="s" x="20" y="172">warmup-stable-decay</text>
<line class="ln" x1="60" y1="184" x2="60" y2="278"/><line class="ln" x1="60" y1="278" x2="450" y2="278"/>
<path class="lo" d="M60,278 L80,198 L384,198 L450,272"/>
<text class="s m" x="52" y="202" text-anchor="end">peak</text>
<text class="s ok" x="232" y="192" text-anchor="middle">hold the peak</text>
<path class="ln dash" d="M384,198 V278"/>
<text class="s m" x="376" y="230" text-anchor="end">decay</text>
<text class="s m" x="376" y="246" text-anchor="end">last</text>
<text class="s m" x="376" y="262" text-anchor="end">10–20%</text>
<text class="s m" x="255" y="300" text-anchor="middle">training step →</text>
</svg>
<figcaption>Both start with warmup; cosine decays the whole way, while WSD holds the peak and only decays at the very end.</figcaption>
</figure>

- Kalra & Barkeshli: warmup's benefit is sharpness reduction at η_c = 2/λ^H; two dynamics: (C1) progressive sharpening (persistent catapult cycles) and (C2) natural sharpness reduction (one or more separated catapults). For Adam, the preconditioned sharpness starts high because g0 ≈ 0. They introduce GI-Adam: a variance initialization that provides warmup-like benefits without warmup. "A primary goal of warmup is to gradually reduce sharpness, guiding training toward flatter regions." (kalra-barkeshli-warmup)
- Google: cosine and linear decay as the default families; learning rate is usually the most important hyperparameter; the recommended LR tuning process starts small (1e-5) and doubles until the loss starts increasing. (google-learning-rate)

### 2.5 Xavier and He initialization

- d2l: Xavier keeps the variance of activations and gradients roughly constant across layers. He keeps the second moment of ReLU activations fixed by doubling the variance to compensate for the rectifier halving it. Xavier for tanh/sigmoid, He for ReLU. (d2l-numerical-stability-init)
- ML Handbook: the derivation from a single requirement — the variance of the signal stays the same at every layer: Var(z_j) = n_in σ_w² E[a²]. tanh → σ_w² = 1/fan_in; ReLU → σ_w² = 2/fan_in. Forward and backward give 1/fan_in and 1/fan_out; Xavier splits the difference. PyTorch's nn.Linear default of 1/(3·fan_in) is smaller than LeCun; call `nn.init.kaiming_normal_` explicitly for deep ReLU networks. (ml-handbook-training-deep-networks)

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Variance of the signal through ReLU layers 0 to 7. With σ_w² = 1/fan_in, ReLU halves the variance at each layer: 1, 0.5, 0.25 and so on down to about 0.008 at layer 7. With He init, σ_w² = 2/fan_in, the factor 2 cancels the halving and the variance stays 1 at every layer."><title>Variance of the signal through ReLU layers 0 to 7. With σ_w² = 1/fan_in, ReLU halves the variance at each layer: 1, 0.5, 0.25 and so on down to about 0.008 at layer 7. With He init, σ_w² = 2/fan_in, the factor 2 cancels the halving and the variance stays 1 at every layer.</title><desc>ReLU zeroes half the signal, halving its variance; He init doubles the weight variance to cancel that, so the signal keeps its size at every depth.</desc>
<text class="s wa" x="20" y="24">σ_w² = 1/fan_in with ReLU: ×0.5 per layer</text>
<line class="ln" x1="60" y1="120" x2="420" y2="120"/>
<rect class="bxw" x="70" y="50" width="30" height="70"/><rect class="bxw" x="114" y="85" width="30" height="35"/><rect class="bxw" x="158" y="102.5" width="30" height="17.5"/><rect class="bxw" x="202" y="111.3" width="30" height="8.7"/><rect class="bxw" x="246" y="115.6" width="30" height="4.4"/><rect class="bxw" x="290" y="117.8" width="30" height="2.2"/><rect class="bxw" x="334" y="118.9" width="30" height="1.1"/><rect class="bxw" x="378" y="119.5" width="30" height="0.5"/>
<text class="s mono" x="85" y="44" text-anchor="middle">1</text><text class="s mono" x="129" y="79" text-anchor="middle">.5</text><text class="s mono" x="173" y="96" text-anchor="middle">.25</text>
<text class="s mono wa" x="393" y="110" text-anchor="middle">.008</text>
<text class="s ok" x="20" y="164">σ_w² = 2/fan_in (He): ×2 × 0.5 = ×1</text>
<line class="ln" x1="60" y1="260" x2="420" y2="260"/>
<rect class="bxo" x="70" y="190" width="30" height="70"/><rect class="bxo" x="114" y="190" width="30" height="70"/><rect class="bxo" x="158" y="190" width="30" height="70"/><rect class="bxo" x="202" y="190" width="30" height="70"/><rect class="bxo" x="246" y="190" width="30" height="70"/><rect class="bxo" x="290" y="190" width="30" height="70"/><rect class="bxo" x="334" y="190" width="30" height="70"/><rect class="bxo" x="378" y="190" width="30" height="70"/>
<text class="s mono" x="85" y="278" text-anchor="middle">0</text><text class="s mono" x="129" y="278" text-anchor="middle">1</text><text class="s mono" x="173" y="278" text-anchor="middle">2</text><text class="s mono" x="217" y="278" text-anchor="middle">3</text><text class="s mono" x="261" y="278" text-anchor="middle">4</text><text class="s mono" x="305" y="278" text-anchor="middle">5</text><text class="s mono" x="349" y="278" text-anchor="middle">6</text><text class="s mono" x="393" y="278" text-anchor="middle">7</text>
<text class="s m" x="240" y="302" text-anchor="middle">layer → (bar = signal variance)</text>
</svg>
<figcaption>ReLU zeroes half the signal, halving its variance; He init doubles the weight variance to cancel that, so the signal keeps its size at every depth.</figcaption>
</figure>

- NPTEL: the symmetry problem of identical initialization: two hidden units stay identical forever (identical activations, identical gradients). Xavier from scratch: a = sqrt(6/(fan_in+fan_out)). He normal: w ~ N(0, 2/fan_in). "He init is the one to use for ReLU networks. Historical aside: before these formulas, deep nets were bootstrapped with greedy layer-wise unsupervised pre-training; good initializers replaced it." (nptel-weight-init-batchnorm)

### 2.6 Batch normalization

- Ioffe & Szegedy (the paper): internal covariate shift; BN fixes mean and variance per mini-batch; the scale invariance of gradients after normalization; enables high LR from the edge. (i-offe-szegedy-batchnorm)
- ML Handbook: γ and β re-invent the parameters that standardization takes away and the β plays the role of a bias (the linear layer before BN usually has no bias); train vs inference with running averages, momentum g ≈ 0.1; "forgetting to switch is one of the most common bugs in deep learning." (ml-handbook-training-deep-networks)
- Princeton COS514: the residual branch variance explosion and zero-initialized final layers; post-LN vs pre-LN; LayerNorm vs BatchNorm (batch vs feature normalization). (princeton-batchnorm-lecture)
- BenZales's notes (transformer stability stack): pre-norm in the transformer block, layernorm/rmsnorm, linear warmup for hundreds to thousands of steps, gradient clipping at 1.0, scaled init for the residual output projections, bf16 instead of fp16. Skipping any of these makes the run "one bad batch away from divergence." (benzales-training-stability)

### 2.7 Gradient clipping

- Zero Entropy: gradient clipping caps the norm of the gradient before the optimizer step; the modern default is the global-norm clipping at threshold 1.0; it gives insurance, not a cure; value clipping对峙 direction, norm clipping preserves it; if clipping triggers on more than 5–10% of the steps, something is wrong (LR is too large, warmup is too short, data is bad, fp16 underflow). "Always log the pre-clip norm; it is the most diagnostic training-time metric." (zeroentropy-gradient-clipping)

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Gradient g = (3, 4) with norm 5, threshold 1. Left, norm clipping scales the whole vector to (0.6, 0.8): length 1, same direction. Right, value clipping caps each part at 1, giving (1, 1): the direction changes."><title>Gradient g = (3, 4) with norm 5, threshold 1. Left, norm clipping scales the whole vector to (0.6, 0.8): length 1, same direction. Right, value clipping caps each part at 1, giving (1, 1): the direction changes.</title><desc>Norm clipping shrinks the whole gradient and keeps its direction; clipping each value separately bends it.</desc>
<defs><marker id="d077e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d077f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d077g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">norm clip (max 1)</text>
<text class="h" x="260" y="22">value clip (max 1)</text>
<line class="gr" x1="40" y1="250" x2="220" y2="250"/><line class="gr" x1="40" y1="70" x2="40" y2="250"/>
<path class="gr dash" d="M80,250 A40,40 0 0 0 40,210"/>
<path class="ln dash" d="M40,250 L158.8,91.6" marker-end="url(#d077e)"/>
<path class="lo" d="M40,250 L62.8,219.6" marker-end="url(#d077f)"/>
<text class="s mono m" x="50" y="100">g = (3, 4)</text>
<text class="s mono m" x="50" y="118">|g| = 5</text>
<text class="s mono ok" x="80" y="216">(0.6, 0.8)</text>
<text class="s ok" x="20" y="276">same direction, length 1</text>
<line class="gr" x1="270" y1="250" x2="450" y2="250"/><line class="gr" x1="270" y1="70" x2="270" y2="250"/>
<rect class="gr dash" x="270" y="210" width="40" height="40"/>
<path class="ln dash" d="M270,250 L388.8,91.6" marker-end="url(#d077e)"/>
<path class="lw" d="M270,250 L308,212" marker-end="url(#d077g)"/>
<text class="s mono m" x="280" y="100">g = (3, 4)</text>
<text class="s mono wa" x="318" y="214">(1, 1)</text>
<text class="s wa" x="260" y="276">direction changed</text>
</svg>
<figcaption>Norm clipping shrinks the whole gradient and keeps its direction; clipping each value separately bends it.</figcaption>
</figure>

- PyTorch official docs: `clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None)`. `error_if_nonfinite=True` throws an error if the total norm is nan, inf, or -inf; returns the pre-clip norm. (pytorch-clip-grad-norm)
- Google Playbook FAQ: clip threshold should be set above the "typical" gradient norm; 90th percentile is a good starting point; extremely aggressive clipping (more than half the updates clipped) is silently lowering the effective learning rate. (google-dl-tuning-playbook-faq)

### 2.8 NaN in loss/gradient — detection and fixes

- Wes Kennedy: NaN origin = softmax overflow, zero-variance normalization, gradient explosion; once NaN appears, it propagates by contamination through forward and backward passes and all-reduce; detection: per-step loss check, gradient checks after backward, checkpoint rollback; cost 1–2%. (wes-kennedy-training-stability)
- HuggingFace transformers docs: NaN loss is often caused when a model pretrained in bf16 is used with fp16; use fp32 or bf16; DebugUnderflowOverflow inserts hooks and reports the first module with non-finite values; per-frame `abs min`/`abs max` lets you trace where the numbers started to grow. (hf-transformers-debugging)
- Vectle AMP taxonomy: the four static controls (AMP recipe ordered correctly), the four dynamic controls (forward overflow vs gradient overflow), loss scale collapse at 2^-16, and the attention of the LR before the scaler. "AMP does not fix an unstable optimization; it only changes the arithmetic." The recipe violations: loss computed outside autocast, clipping before unscale_, optimizer.step() called directly. (vectle-amp-nan-diagnose)
- KubeDojo precision module: fp16 overflows at 65504, underflows below 6.1e-5; GradScaler halves the loss scale when there is an inf, doubles it after `growth_interval` clean steps; mixed precision requires one more check than fp32 — the NaN/inf check. (kubendojo-numerical-stability-precision)

### 2.9 Diagnosing training problems

- Fermi: Stage 1 memorization test (8–16 examples to near-zero loss; if it fails, the bug is not in the optimizer); Stage 2 loss curve shape; Stage 3 per-layer gradient norms (two orders of magnitude gap is diagnostic); Stage 4 activation histograms (ReLU pct_zero, tanh saturation); Stage 5 LR range test; Stage 6 normalization checks. (fermi-debugging-training)
- KubeDojo: Karpathy's gauntlet — (1) expected init loss ≈ ln(C), (2) overfit one batch (8–64 examples, 200 steps, loss → near-zero), (3) input-independent baseline. Rules: instrument before you interpret, clip before the optimizer step (notify bulk), and "if you cannot memorize eight pixels, do not launch a 12-hour run." (kubendojo-training-diagnostics)
- AI Roads: curves → predictions → gradients → data → hyperparameters → model. Diagnosis-to-action table: underfitting → raise LR within reason; overfitting → early stopping/regularization; unstable → lower LR, increase batch, clip; prediction collapse → check the labels; data pipeline → print batch samples. (airoads-training-diagnosis)
- Sean Egan: eight named cases and the drill: name the symptom, state a hypothesis, choose one check that would reject the hypothesis. A repair needs its own measurement: save the original trace, write down what changed, record which check passed or failed. (sean-egan-when-it-goes-wrong)
- Kitchin Group Trek (CMU): the most common bug — forgetting `optimizer.zero_grad()`. The `.grad` field accumulates across steps, so the effective step size grows through the run and the model wanders. The fix: restore the line; the gradient norm trace (0.12–0.16) diagnoses. (kitchin-missing-zero-grad)
- LearnAI: overfit one batch — the single most useful sanity check in deep learning. Freezing the batch, disabling regularizations, keeping the batch genuinely small (8–32), expecting near-perfect (87% on 8 samples = a fail). Escalation ladder: one batch → two batches → one epoch on 1% of data → full data. (learnai-overfit-one-batch)
- PyTorch Lightning: `fast_dev_run=True` runs one train/val/test batch (a unit test). `overfit_batches=5` trains on 5 batches for multiple epochs. (pytorch-lightning-debugging)
- CLIJ: burn-run instability and diagnostic order. (slazebni-training-basics)

### 2.10 Training loop stability in PyTorch

- KubeDojo: the numpy pipeline is mapped onto PyTorch: `loss.backward()` is the autograd engine; `nn.Linear` is the Layer; `clip_grad_norm_` returns the total norm as a 0-D tensor, so `float("inf")` gives a pure probe; the grad-to-param update ratio (`lr*||g||/||w||` ≈ 1e-3 for healthy training); per-layer grad norms; backward hooks for persistent monitoring. (kubendojo-training-diagnostics)
- BenZales: the six-item stack applied to real transformers (pre-kerch, layernorm, warmup, clipping, init, bf16); the Karpathy activations lecture; the loose loss spikes, clipping, and skipping batches whose loss is anomalously high. (benzales-training-stability)
- LearnAI: the ritual code, verdict reading, faith rules. (learnai-overfit-one-batch)
- Lightning: `fast_dev_run`, `overfit_batches`, `limit_train_batches`. (pytorch-lightning-debugging)
- Kitchin: gradient accumulation from missing `zero_grad`. (kitchin-missing-zero-grad)

### 2.11 Interview threads on training stability

- Stacktrick (30 DL interview questions): "What causes vanishing and exploding gradients, and how do you fix each?" — the gradient is a product of per-layer factors; saturating activations/bad init; ReLU/Xavier/He/normalization/residuals/clip (only for exploding) – what interviewers listen for. "Why use a learning-rate schedule?" — warmup ramps the rate from near zero; cosine decay smoothes the low. "How do you detect and reduce overfitting?" — train/val curves diverge; augmentation, early stopping, weight decay, dropout. (stacktrick-interviews-training)

### 2.12 Loss convergence

- Zhang et al. (ICML 2022): "weights do not converge to stationary points where the gradient of the loss is zero"; even so, the loss converges; the change in the loss converges to 0, the gradient norm stays unchanged, the noise level increases. The proposed explanation: the distribution of weights converges to an approximate invariant measure (ergodic theory). (zhang-etal-loss-convergence)
- SGD-free-energy-minimization: SGD with a fixed LR minimizes F = U − TS (training loss minus the entropy of the weights, the temperature being the LR). Underparameterized models follow free energy minimization with a monotonically increasing temperature at larger LRs; overparameterized models have the temperature drop to zero at small LRs. Plateaus are transitions of the state. (sgd-free-energy-minimization)
- Kalra & Barkeshli: the positive and the negative ceasing; the cycling and the catapult; the loss curve shape is dictated by the sharpness. (kalra-barkeshli-warmup)

## 3. Convergence levels (A3)

- The mechanism of the gradient flow is the product of the Jacobians and the variance argument. (checked)
- Everything for vanishing/exploding comes in the product: initialization, normalization, residuals, and activations. (checked)
- There are three different stability categories: the crash, the stagnation, and the generalization. (checked)
- The objective of diagnose is the curve-shape classification. (checked)
- The loss converges with the changed condition of the dynamic kernel, but the gradient may not. (checked)
- The problem of NaN is the contamination of all-gpu. (checked)
- Clipping is the insurance. (checked)
- The value of warmup is the sharpness reduction. (checked)

## 4. Remaining gaps (unavoidable at this scale)

- Data normalization and distribution shift: only short notes; future work.
- Heavy different knowledge for every one technique is a "deep dive" past attention.
- The exact proof of "clipping is safe for smooth loss functions" (Lipschitz bound) needs a research paper (C. Xie et al.) found in the thicker literature. The report mentions only that.
- A few more高科 tests (e.g., "does clipping by norm always hold direction?") are drawn too see the note.
- The simulation in the machine learning handbook: verify the mechanism with a real experiment. The report does not do that.
- The learning-rate schedule: needs to be empirically tested today!

## 5. Sources list (full)

1. google-dl-tuning-playbook-faq.md https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/faq
2. wes-kennedy-training-stability.md https://wes.today/series/training/train-from-scratch/training-loop/scaling-laws/training-stability/
3. fermi-debugging-training.md https://beta.fermi.ai/wiki/cs-dl-debugging-training
4. kubendojo-training-diagnostics.md https://kube-dojo.github.io/ai-ml-engineering/deep-learning/module-1.3.5-training-diagnostics-playbook/
5. kubendojo-numerical-stability-precision.md https://kube-dojo.github.io/ai-ml-engineering/deep-learning/module-1.3.6-numerical-stability-precision/
6. i-offe-szegedy-batchnorm.md https://arxiv.org/html/1502.03167v3
7. benzales-training-stability.md https://benzales.github.io/notes/training-stability.html
8. tensorflow-overfit-underfit.md https://www.tensorflow.org/tutorials/keras/overfit_and_underfit
9. airoads-training-diagnosis.md https://airoads.org/ch06-deep-learning/ch07-training-tips/02-training-diagnosis/
10. sean-egan-when-it-goes-wrong.md https://sean.theinformed.org/training/when-it-goes-wrong.html
11. slazebni-training-basics.md http://slazebni.cs.illinois.edu/spring26/lec10_training.pdf
12. stacktrick-interviews-training.md https://stacktrick.com/topics/deep-learning/
13. d2l-numerical-stability-init.md https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html
14. ml-handbook-training-deep-networks.md https://jayanthappalla.com/ml-handbook/chapters/06-neural-networks/05-training-deep-networks/
15. nptel-weight-init-batchnorm.md https://dl4cv-nptel.github.io/2026/notebooks/Week%203/L10_Weight_Init_and_BatchNorm.html
16. princeton-batchnorm-lecture.md https://princetonuniversity.github.io/princeton-cos514-fall25.github.io/batchnorm_lecture.pdf
17. kalra-barkeshli-warmup.md https://arxiv.org/html/2406.09405v2
18. d2l-learning-rate-scheduling.md https://d2l.smola.org/chapter_optimization/lr-scheduler.html
19. google-learning-rate.md https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/learning-rate
20. zeroentropy-gradient-clipping.md https://zeroentropy.dev/concepts/gradient-clipping/
21. pytorch-clip-grad-norm.md https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html
22. hf-transformers-debugging.md https://github.com/huggingface/transformers/blob/main/docs/source/en/debugging.md
23. vectle-amp-nan-diagnose.md https://vectle.com/skills/skl_VseV5rDJSs_2cgMju4t5bA
24. learnai-overfit-one-batch.md https://learn.pranaymahendrakar.com/learn/pytorch-debugging/overfit-one-batch
25. pytorch-lightning-debugging.md https://pytorch-lightning.readthedocs.io/en/1.5.3/common/debugging.html
26. kitchin-missing-zero-grad.md https://kitchingroup.cheme.cmu.edu/f26-06763/lectures/l11/notes.html
27. zhang-etal-loss-convergence.md https://proceedings.mlr.press/v162/zhang22q/zhang22q.pdf
28. sgd-free-energy-minimization.md https://arxiv.org/html/2505.23489

## 6. Next

1. Write the report.md beyond this one (narrative essays) if the ask requires.
2. The learner's notes: the ambiguous topics (e.g. "what does actually help with NaN?") to add obsidian notes.
3. Test the theory: a real PyTorch experiment reproducing the warned margins (LR sweep over a small MLP, gradient clip effect, warmup effect, vanishing vs He init) would finish the topic with "done" instead of "researched". Concreteness check: a one-hour training-stability experiment. If no error is proven, stop.
4. The missing "data normalization" mention should go into the topic of 051...
