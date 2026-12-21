# 200 — Regularization

**Part:** 05 Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Regularization is everything that trades training-set fit for better behaviour on unseen data. In deep nets it appears as noise (dropout, stochastic depth), as a constraint on the weights (weight decay), as softer targets (label smoothing, mixup, CutMix), or as augmentation. The eight items in this topic are the standard toolbox, and the interesting part is that they are not interchangeable: each one biases the model in a different direction, and real recipes stack several at once.

The test for every method here is the same: validation loss goes down while training loss goes up.

## Dropout Mechanism

Dropout [Srivastava et al. 2014] randomly zeroes each unit of a layer, independently, on every training example. With keep probability p (the paper's convention), unit j survives a Bernoulli draw:

r_j ~ Bernoulli(p),   y_j = r_j · x_j

Nothing changes in the forward pass at test time except the weights: the full network runs, with each layer's weights multiplied by its keep probability p. That single scaling is what turns a noisy training trick into a usable model.

Why it works: a unit can no longer rely on a specific partner being present, so features are forced to be useful on their own. The paper calls this preventing co-adaptation of feature detectors. The other view is an ensemble: one training step samples one of 2^n thinned subnetworks that all share weights, and the scaled full network approximates the geometric mean of their predictions.

The original defaults were p = 0.5 for hidden units and p = 0.8 for inputs (keep probabilities). Input dropout is rare today; dropout on recurrent connections got its own treatment later [Gal and Ghahramani 2016b].

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Dropout with p equal to 0.5 on five units. In training the mask keeps units 1, 3 and 5 and zeroes 2 and 4, then the survivors are multiplied by 2. At eval the mask is off and the values pass unchanged.">
<defs><marker id="r200f1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Dropout: train vs eval (p = 0.5)</text>
<text class="s mono m" x="20" y="73">h</text>
<text class="s mono m" x="20" y="111">mask</text>
<text class="s mono m" x="20" y="149">train</text>
<text class="s mono m" x="20" y="207">eval</text>
<rect class="bx" x="100" y="54" width="48" height="28"/><text class="mono" x="124" y="73" text-anchor="middle">1</text>
<rect class="bx" x="160" y="54" width="48" height="28"/><text class="mono" x="184" y="73" text-anchor="middle">2</text>
<rect class="bx" x="220" y="54" width="48" height="28"/><text class="mono" x="244" y="73" text-anchor="middle">3</text>
<rect class="bx" x="280" y="54" width="48" height="28"/><text class="mono" x="304" y="73" text-anchor="middle">4</text>
<rect class="bx" x="340" y="54" width="48" height="28"/><text class="mono" x="364" y="73" text-anchor="middle">5</text>
<rect class="bxo" x="100" y="92" width="48" height="28"/><text class="mono" x="124" y="111" text-anchor="middle">1</text>
<rect class="bxw dash" x="160" y="92" width="48" height="28"/><text class="mono" x="184" y="111" text-anchor="middle">0</text>
<rect class="bxo" x="220" y="92" width="48" height="28"/><text class="mono" x="244" y="111" text-anchor="middle">1</text>
<rect class="bxw dash" x="280" y="92" width="48" height="28"/><text class="mono" x="304" y="111" text-anchor="middle">0</text>
<rect class="bxo" x="340" y="92" width="48" height="28"/><text class="mono" x="364" y="111" text-anchor="middle">1</text>
<rect class="bxo" x="100" y="130" width="48" height="28"/><text class="mono" x="124" y="149" text-anchor="middle">2</text>
<rect class="bxw dash" x="160" y="130" width="48" height="28"/><text class="mono" x="184" y="149" text-anchor="middle">0</text>
<rect class="bxo" x="220" y="130" width="48" height="28"/><text class="mono" x="244" y="149" text-anchor="middle">6</text>
<rect class="bxw dash" x="280" y="130" width="48" height="28"/><text class="mono" x="304" y="149" text-anchor="middle">0</text>
<rect class="bxo" x="340" y="130" width="48" height="28"/><text class="mono" x="364" y="149" text-anchor="middle">10</text>
<path class="ln" d="M60,166 V184" marker-end="url(#r200f1a)"/>
<text class="s m" x="72" y="180">model.eval(): mask off, no rescale</text>
<rect class="bx" x="100" y="188" width="48" height="28"/><text class="mono" x="124" y="207" text-anchor="middle">1</text>
<rect class="bx" x="160" y="188" width="48" height="28"/><text class="mono" x="184" y="207" text-anchor="middle">2</text>
<rect class="bx" x="220" y="188" width="48" height="28"/><text class="mono" x="244" y="207" text-anchor="middle">3</text>
<rect class="bx" x="280" y="188" width="48" height="28"/><text class="mono" x="304" y="207" text-anchor="middle">4</text>
<rect class="bx" x="340" y="188" width="48" height="28"/><text class="mono" x="364" y="207" text-anchor="middle">5</text>
<text class="s mono m" x="20" y="246">train: h · r / (1 − p) = 2h for kept units</text>
<text class="s mono m" x="20" y="268">eval: h (r = 1, no scaling)</text>
<text class="s m" x="20" y="290">same expectation; inference pays nothing extra</text>
</svg>
<figcaption>Training zeroes half the units and doubles the rest; eval passes everything through unchanged, which is why calling eval() matters.</figcaption>
</figure>

## Inverted Dropout

The classic form rescales at test time, which is awkward: every inference path must remember to multiply by p. Inverted dropout moves the scale into training:

train: y = r · x / (1 − p_drop),   eval: y = x

PyTorch's nn.Dropout(p) uses this form, and its p is the drop probability, not the keep probability (default 0.5). The two conventions are the most common source of confusion when reading dropout code: keep = 1 − drop.

The rescale leaves the expectation unchanged, E[y] = x, but not the variance. For a unit with activation h and drop probability p:

Var[y] = h² · p / (1 − p)

So p = 0.5 doubles the variance of the survivors, and p = 0.1 adds about 11%. That noise is the regularizer, and it is also why dropout interacts with BatchNorm: BN normalises with batch statistics computed on noisy activations during training and clean ones at eval.

The practical gotchas:

- `model.eval()` is what turns dropout off. `torch.inference_mode()` or `torch.no_grad()` does not; forgetting eval gives random outputs at inference.
- In RNNs an independent mask at every time step destroys long-range information. Variational dropout reuses the same mask at every time step [Gal and Ghahramani 2016a].
- Dropout before a BatchNorm layer shifts its statistics; many modern convnets therefore use no dropout at all and regularize elsewhere.

## Dropout Rate Selection

The rate is a capacity dial: a higher p means a smaller effective model and stronger noise.

Typical values:

- 0.1 in transformer blocks (attention and MLP), the value in the original Transformer [Vaswani et al. 2017].
- 0.1 in ViT when pretraining on ImageNet or ImageNet-21k, 0.0 on JFT-300M [Dosovitskiy et al. 2021, Table 3].
- 0.0 in large language model pretraining: PaLM trained without dropout and used 0.1 only for finetuning [Chowdhery et al. 2022].
- 0.2 to 0.5 in classic MLPs and convnets; the original paper's 0.5 for hidden units.
- 0.1 to 0.3 between recurrent layers, when used at all.

How to choose: start from the family default, then sweep on validation loss. More data, longer training and bigger models need less dropout; small data needs more. Too little p overfits, too much p underfits.

Two findings from the ViT study [Steiner et al. 2021]:

- "Prefer augmentation to regularization": on ImageNet-21k at fixed compute, dropout and stochastic depth hurt almost every model, while augmentation helped more often.
- Regularization helps small datasets: on ImageNet-1k any AugReg helped.

When dropout is applied also matters. Early dropout (on at the start, off later) lowers final training loss in underfitting models; late dropout (off first, on later) helps overfitting ones [Liu et al. 2023].

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Loss against dropout rate. Training loss rises steadily with p. Validation loss is U-shaped, lowest near p = 0.2, with typical zones marked: 0.1 for transformer blocks, 0.2 for convolutional nets, 0.5 for classic MLPs.">
<text class="h" x="20" y="22">Choosing p: the validation U-curve</text>
<path class="ln" d="M60,50 V250 H440"/>
<text class="s m" x="24" y="56">loss</text>
<text class="s m" x="250" y="292" text-anchor="middle">dropout rate p</text>
<path class="gr dash" d="M108,250 V60"/>
<path class="gr dash" d="M155,250 V60"/>
<path class="gr dash" d="M298,250 V60"/>
<path class="lw" d="M60,120 L108,130 L155,140 L203,150 L298,175 L393,205 L440,220"/>
<path class="la" d="M60,190 L108,150 L155,130 L203,135 L298,160 L393,195 L440,215"/>
<circle class="fo" cx="155" cy="130" r="4"/>
<text class="s ok" x="163" y="122">best p</text>
<path class="lw" d="M330,70 H360"/><text class="s m" x="366" y="74">train</text>
<path class="la" d="M330,90 H360"/><text class="s m" x="366" y="94">validation</text>
<text class="s m" x="100" y="48" text-anchor="middle">LLM 0.1</text>
<text class="s m" x="155" y="48" text-anchor="middle">conv 0.2</text>
<text class="s m" x="298" y="48" text-anchor="middle">MLP 0.5</text>
<text class="s m" x="60" y="270">0</text>
<text class="s m" x="108" y="270" text-anchor="middle">0.1</text>
<text class="s m" x="155" y="270" text-anchor="middle">0.2</text>
<text class="s m" x="203" y="270" text-anchor="middle">0.3</text>
<text class="s m" x="298" y="270" text-anchor="middle">0.5</text>
<text class="s m" x="393" y="270" text-anchor="middle">0.7</text>
<text class="s m" x="20" y="312">more data or a bigger model moves the best p left</text>
</svg>
<figcaption>Training loss only goes up with p; validation loss has a minimum, and that minimum is the rate to pick.</figcaption>
</figure>

## Weight Decay

Weight decay shrinks every weight toward zero at every step:

w ← w − η(g + λw) = (1 − ηλ)w − ηg

For plain SGD this is exactly L2 regularization (a λ/2 · ||w||² term in the loss): the gradient of the penalty is λw. There, the two names are interchangeable.

For Adam they are not. Adam divides the whole gradient, penalty included, by √v̂ (the running RMS of the gradient per coordinate). A weight that rarely sees a large gradient has a small √v̂, so its λw term is amplified enormously; a weight with a large √v̂ barely decays. The L2 penalty is distorted by the adaptive scaling.

AdamW fixes this by decoupling the decay from the gradient [Loshchilov and Hutter 2019]:

θ ← θ − η · m̂/(√v̂ + ε) − ηλθ

The decay is a separate multiplicative step, exactly like SGD's, applied after the Adam update. This is the default in modern transformer training.

Typical values:

- ResNet, SGD: λ = 1e-4 [He et al. 2016].
- ViT, AdamW: λ = 0.1 [Dosovitskiy et al. 2021].
- GPT-3: λ = 0.1 [Brown et al. 2020].
- LLaMA: λ = 0.1 [Touvron et al. 2023].
- DeiT, Swin, ConvNeXt: λ = 0.05.
- PaLM: dynamic weight decay that scales with the learning rate squared [Chowdhery et al. 2022].
- PyTorch AdamW default: weight_decay = 0.01.

Do not decay everything. Biases, LayerNorm/RMSNorm weights and embeddings are usually excluded or handled separately; nanoGPT, for instance, decays only parameters with dim ≥ 2.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Effective weight decay per step. With Adam plus L2, a weight whose second-moment root is 0.5 is shrunk twice as much as one at 1, and one at 2 only half as much. With AdamW every weight gets the same shrink.">
<text class="h" x="20" y="22">Adam + L2 vs AdamW: effective decay</text>
<text class="s m" x="22" y="150" transform="rotate(-90 22 150)" text-anchor="middle">shrink per step</text>
<text class="h" x="60" y="62">Adam + L2</text>
<text class="s mono m" x="100" y="82">≈ ηλw / √v̂</text>
<path class="ln" d="M50,230 H220"/>
<rect class="bxa" x="60" y="70" width="34" height="160"/>
<rect class="bxa" x="110" y="150" width="34" height="80"/>
<rect class="bxa" x="160" y="190" width="34" height="40"/>
<text class="s m" x="77" y="248" text-anchor="middle">0.5</text>
<text class="s m" x="127" y="248" text-anchor="middle">1</text>
<text class="s m" x="177" y="248" text-anchor="middle">2</text>
<text class="s m" x="135" y="268" text-anchor="middle">√v̂</text>
<text class="h" x="270" y="62">AdamW</text>
<text class="s mono m" x="270" y="82">= ηλw</text>
<path class="ln" d="M260,230 H440"/>
<rect class="bxo" x="280" y="150" width="34" height="80"/>
<rect class="bxo" x="330" y="150" width="34" height="80"/>
<rect class="bxo" x="380" y="150" width="34" height="80"/>
<text class="s m" x="297" y="248" text-anchor="middle">0.5</text>
<text class="s m" x="347" y="248" text-anchor="middle">1</text>
<text class="s m" x="397" y="248" text-anchor="middle">2</text>
<text class="s m" x="350" y="268" text-anchor="middle">√v̂</text>
<text class="s m" x="20" y="292">same λ, same lr, same weight: only the path differs</text>
</svg>
<figcaption>Inside Adam the L2 penalty is divided by √v̂, so rarely-updated weights decay much harder; AdamW subtracts ηλw from every weight equally.</figcaption>
</figure>

## Label Smoothing

Instead of a one-hot target q, train against

q′(k) = (1 − ε)·q(k) + ε/K

with K classes and ε usually 0.1 [Szegedy et al. 2016]. The cross-entropy gradient is still p − q′, so the model is pushed toward 0.9 on the true class and 0.1/K spread over the rest, not toward 1.0 and 0.

Two consequences:

1. It caps confidence. For the true-class-versus-other logit gap, the best the model can do is
   gap = ln(1 + K(1 − ε)/ε)
   which is about 9.1 for K = 1000, ε = 0.1, and about 3.6 for K = 4.
2. It changes what the model learns, not just how fast. Müller et al. show that it improves calibration and helps beam search, but hurts distillation from a smoothed teacher and erases information about which classes are similar [Müller et al. 2019].

Evidence: Inception-v3 gained about 0.2% absolute on both top-1 and top-5 [Szegedy et al. 2016]. The Transformer used ε = 0.1 and reported that it "hurts perplexity ... but improves accuracy and BLEU score" [Vaswani et al. 2017].

In PyTorch: nn.CrossEntropyLoss(label_smoothing=0.1).

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Label smoothing with five classes. The hard target puts all mass on the true class. The smoothed target gives 0.92 to the true class and 0.02 to each of the other four. For 1000 classes and epsilon 0.1 the best possible logit gap is about 9.1; for 4 classes it is about 3.6.">
<text class="h" x="20" y="22">Label smoothing: q′ = (1 − ε)q + ε/K</text>
<text class="s m" x="40" y="60">hard target q</text>
<path class="gr" d="M30,140 H220"/>
<rect class="bxa" x="40" y="50" width="24" height="90"/>
<rect class="bx" x="72" y="138" width="24" height="2"/>
<rect class="bx" x="104" y="138" width="24" height="2"/>
<rect class="bx" x="136" y="138" width="24" height="2"/>
<rect class="bx" x="168" y="138" width="24" height="2"/>
<text class="s m" x="40" y="175">smoothed q′ (ε = 0.1)</text>
<path class="gr" d="M30,270 H220"/>
<rect class="bxa" x="40" y="187" width="24" height="83"/>
<text class="s mono m" x="52" y="181" text-anchor="middle">0.92</text>
<rect class="bx" x="72" y="268" width="24" height="2"/>
<text class="s mono m" x="84" y="262" text-anchor="middle">0.02</text>
<rect class="bx" x="104" y="268" width="24" height="2"/>
<rect class="bx" x="136" y="268" width="24" height="2"/>
<rect class="bx" x="168" y="268" width="24" height="2"/>
<text class="s m" x="30" y="288">one true class, four others</text>
<text class="s m" x="250" y="70">K = 5 classes</text>
<text class="s mono m" x="250" y="100">true: 0.9 + 0.02 = 0.92</text>
<text class="s mono m" x="250" y="125">others: 0.02 each</text>
<path class="gr" d="M250,150 H460"/>
<text class="s m" x="250" y="185">K = 1000, ε = 0.1</text>
<text class="s mono m" x="250" y="210">logit gap ≈ 9.1</text>
<text class="s m" x="250" y="235">K = 4 → gap ≈ 3.6</text>
<text class="s mono m" x="250" y="268">gap = ln(1 + K(1 − ε)/ε)</text>
</svg>
<figcaption>The mass taken from the true class is spread over all others, so the logits can never separate: the gap is capped by K and ε.</figcaption>
</figure>

## Mixup and CutMix

Both turn a batch into convex combinations of pairs, so the loss sees soft targets.

mixup [Zhang et al. 2018]:

x̃ = λ·x_i + (1 − λ)·x_j
ỹ = λ·y_i + (1 − λ)·y_j
λ ~ Beta(α, α), α = 0.2 typical

It is a prior that the model should behave linearly between training points. The paper's ImageNet numbers: ResNet-50 top-1 error 23.5 → 23.3 at 90 epochs, and 23.6 → 22.1 at 200 epochs. α in [0.1, 0.4] helps; large α underfits.

CutMix [Yun et al. 2019] instead pastes a rectangular patch from image j into image i, and weights the label by the area actually kept:

x̃ = M ⊙ x_i + (1 − M) ⊙ x_j
ỹ = λ·y_i + (1 − λ)·y_j,   λ = 1 − box_area/(W·H)

The paper uses α = 1.0 for the Beta that samples the box size. On ResNet-50/ImageNet it improved top-1 error from 23.68 to 21.40 (+2.28 points), against Mixup's 22.58 in the same table.

Why both are regularizers: they force interpolation instead of memorisation, and they cost nothing at inference. The difference is locality: mixup mixes everything, while CutMix keeps a real patch, which also helps localisation. DeiT uses both at once (mixup 0.8, CutMix 1.0).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: mixup blends a cat image and a dog image and their labels. Bottom: CutMix keeps the cat image but pastes a box from the dog image, and the label weight equals the pasted area.">
<defs><marker id="r200f5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">mixup: blend images and labels</text>
<rect class="bx" x="30" y="40" width="90" height="70"/>
<circle class="fa" cx="75" cy="75" r="20"/>
<text class="s m" x="75" y="128" text-anchor="middle">cat</text>
<rect class="bx" x="150" y="40" width="90" height="70"/>
<path class="fw" d="M195,55 L215,95 L175,95 Z"/>
<text class="s m" x="195" y="128" text-anchor="middle">dog</text>
<path class="ln" d="M245,75 H285" marker-end="url(#r200f5a)"/>
<rect class="bxa" x="295" y="40" width="90" height="70"/>
<circle class="fa" cx="335" cy="80" r="16"/>
<path class="fw" d="M350,60 L364,92 L336,92 Z"/>
<text class="s m" x="340" y="128" text-anchor="middle">0.7 cat + 0.3 dog</text>
<text class="h" x="20" y="180">CutMix: paste a box, weight by area</text>
<rect class="bx" x="30" y="198" width="90" height="70"/>
<circle class="fa" cx="60" cy="233" r="18"/>
<text class="s m" x="75" y="290" text-anchor="middle">cat</text>
<rect class="bx" x="150" y="198" width="90" height="70"/>
<path class="fw" d="M195,213 L215,253 L175,253 Z"/>
<text class="s m" x="195" y="290" text-anchor="middle">dog</text>
<path class="ln" d="M245,233 H285" marker-end="url(#r200f5a)"/>
<rect class="bxa" x="295" y="198" width="90" height="70"/>
<circle class="fa" cx="325" cy="233" r="18"/>
<rect class="bxw dash" x="340" y="203" width="40" height="35"/>
<path class="fw" d="M360,211 L374,232 L346,232 Z"/>
<text class="s m" x="340" y="290" text-anchor="middle">λ = 1 − box area</text>
<text class="s m" x="20" y="318">mixup mixes everywhere; CutMix keeps a real patch</text>
</svg>
<figcaption>Both mix the labels, but mixup blends the whole image while CutMix keeps a real patch and weights by its area.</figcaption>
</figure>

## Stochastic Depth

Dropout on depth: each residual block is skipped with some probability during training, and the identity path carries the signal:

H_l = b_l · f_l(H_{l−1}) + H_{l−1},   b_l ~ Bernoulli(p_l)

The survival probability decays linearly:

p_l = 1 − (l/L)(1 − p_L),   p_L = 0.5

which gives an expected depth of

E[L̃] = Σ p_l = (3L − 1)/4

For the paper's 110-layer ResNet (L = 54 blocks) that is about 40 blocks, and about 25% less training time [Huang et al. 2016]. At test time all blocks are used.

The original paper scales each block's output by p_l at test time to keep the expected output the same. Modern implementations (timm's DropPath, used by ViT, Swin, ConvNeXt and DeiT) use the inverted form instead: divide by the keep probability during training and do nothing at test.

Stochastic depth is now the main regularizer in vision transformers, where dropout is often set to 0: DeiT uses drop path 0.1, Swin uses 0.2/0.3/0.5 for tiny/small/base.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Eight residual blocks with survival probability decaying from 0.94 to 0.5. Two blocks are dropped in a training step and replaced by the identity path. The expected depth is (3L minus 1)/4, about 40 of 54 blocks, saving about 25 percent of training time.">
<text class="h" x="20" y="22">Stochastic depth: drop whole blocks</text>
<text class="s m" x="20" y="42">survival p_l decays linearly to p_L = 0.5</text>
<rect class="bxo" x="30" y="54" width="42" height="34"/><text class="s" x="51" y="76" text-anchor="middle">on</text>
<rect class="bxo" x="82" y="54" width="42" height="34"/><text class="s" x="103" y="76" text-anchor="middle">on</text>
<rect class="bxo" x="134" y="54" width="42" height="34"/><text class="s" x="155" y="76" text-anchor="middle">on</text>
<rect class="bxw dash" x="186" y="54" width="42" height="34"/><text class="s wa" x="207" y="76" text-anchor="middle">off</text>
<rect class="bxo" x="238" y="54" width="42" height="34"/><text class="s" x="259" y="76" text-anchor="middle">on</text>
<rect class="bxo" x="290" y="54" width="42" height="34"/><text class="s" x="311" y="76" text-anchor="middle">on</text>
<rect class="bxw dash" x="342" y="54" width="42" height="34"/><text class="s wa" x="363" y="76" text-anchor="middle">off</text>
<rect class="bxo" x="394" y="54" width="42" height="34"/><text class="s" x="415" y="76" text-anchor="middle">on</text>
<text class="s m" x="51" y="106" text-anchor="middle">0.94</text>
<text class="s m" x="103" y="106" text-anchor="middle">0.88</text>
<text class="s m" x="155" y="106" text-anchor="middle">0.81</text>
<text class="s m" x="207" y="106" text-anchor="middle">0.75</text>
<text class="s m" x="259" y="106" text-anchor="middle">0.69</text>
<text class="s m" x="311" y="106" text-anchor="middle">0.63</text>
<text class="s m" x="363" y="106" text-anchor="middle">0.56</text>
<text class="s m" x="415" y="106" text-anchor="middle">0.50</text>
<path class="gr dash" d="M30,124 H436"/>
<text class="s m" x="30" y="142">dropped block = identity (skip connection)</text>
<text class="s mono m" x="30" y="172">E[depth] = (3L − 1)/4</text>
<text class="s m" x="30" y="194">L = 54 → 40 blocks, about 25% less training time</text>
<text class="s m" x="30" y="216">at test every block is on</text>
</svg>
<figcaption>Later blocks survive less often, so training runs on a shorter network on average while testing uses the full depth.</figcaption>
</figure>

## Regularization Combinations

The methods stack, but they overlap, and each has a cost. What real recipes use:

| Recipe | Regularizers (verified) |
|---|---|
| ResNet-50, ImageNet | weight decay 1e-4 (SGD); no dropout |
| Transformer, WMT | dropout 0.1; label smoothing 0.1 |
| ViT, JFT-300M | weight decay 0.1; dropout 0.0 |
| ViT, ImageNet-21k | weight decay 0.1; dropout 0.1 |
| DeiT, ImageNet | weight decay 0.05; drop path 0.1; label smoothing 0.1; mixup 0.8; CutMix 1.0; RandAugment; random erasing |
| Swin, ImageNet | weight decay 0.05; drop path 0.2/0.3/0.5; Mixup/CutMix; RandAugment |
| ConvNeXt, ImageNet | AdamW 0.05; mixup/CutMix; RandAugment; random erasing; stochastic depth; label smoothing; EMA |
| GPT-3 | weight decay 0.1; no dropout mentioned |
| PaLM | no dropout in pretraining (0.1 finetune); dynamic weight decay |

The interaction rules that fall out:

- **Tune one knob at a time.** A regularizer that helps alone can hurt when stacked, and the optimum of each shifts as the others change.
- **Prefer augmentation when data is large.** Regularization is a substitute for data; with plenty of it, noise and soft targets mostly cost capacity [Steiner et al. 2021].
- **Prefer regularization when data is small.** On ImageNet-1k every AugReg setting helped ViT [Steiner et al. 2021].
- **Match the regularizer to the architecture.** Dropout fights BatchNorm statistics; stochastic depth fits residual stacks; weight decay is the one thing every recipe keeps.
- **Label smoothing and distillation conflict.** A smoothed teacher passes on less information [Müller et al. 2019].
- **Mixup wants long training.** Its gains grow with epochs (0.2 points at 90 epochs, 1.5 at 200 for ResNet-50).
- **Watch training loss.** If it is already high, the model is underfitting and more regularization is the wrong direction (or use early dropout [Liu et al. 2023]).

## The single fact

**Regularization is controlled underfitting: each method adds a bias that only pays off if the model would otherwise overfit, so the amount is measured on validation data, not chosen by taste.**

## Source list

1. Srivastava et al., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, JMLR 2014 — https://jmlr.org/papers/v15/srivastava14a.html
2. PyTorch, *torch.nn.Dropout* — https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html
3. PyTorch, *torch.nn.CrossEntropyLoss* (label_smoothing) — https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
4. PyTorch, *torch.optim.AdamW* (weight_decay) — https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
5. Vaswani et al., *Attention Is All You Need*, 2017 — https://arxiv.org/abs/1706.03762
6. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT), 2020 — https://arxiv.org/abs/2010.11929
7. Steiner et al., *How to Train Your ViT? Data, Augmentation, and Regularization in Vision Transformers*, 2021 — https://arxiv.org/abs/2106.10270
8. Touvron et al., *Training data-efficient image transformers and distillation through attention* (DeiT), 2020 — https://arxiv.org/abs/2012.12877
9. Liu et al., *Swin Transformer*, 2021 — https://arxiv.org/abs/2103.14030
10. Liu et al., *A ConvNet for the 2020s* (ConvNeXt), 2022 — https://arxiv.org/abs/2201.03545
11. Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*, 2022 — https://arxiv.org/abs/2204.02311
12. Brown et al., *Language Models are Few-Shot Learners* (GPT-3), 2020 — https://arxiv.org/abs/2005.14165
13. Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, 2023 — https://arxiv.org/abs/2302.13971
14. He et al., *Deep Residual Learning for Image Recognition* (ResNet), 2015 — https://arxiv.org/abs/1512.03385
15. Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (AdamW), ICLR 2019 — https://arxiv.org/abs/1711.05101
16. Szegedy et al., *Rethinking the Inception Architecture for Computer Vision*, 2015 — https://arxiv.org/abs/1512.00567
17. Müller et al., *When Does Label Smoothing Help?*, 2019 — https://arxiv.org/abs/1906.02629
18. Zhang et al., *mixup: Beyond Empirical Risk Minimization*, ICLR 2018 — https://arxiv.org/abs/1710.09412
19. Yun et al., *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features*, ICCV 2019 — https://arxiv.org/abs/1905.04899
20. Huang et al., *Deep Networks with Stochastic Depth*, ECCV 2016 — https://arxiv.org/abs/1603.09382
21. Gal and Ghahramani, *Dropout as a Bayesian Approximation* (MC dropout), 2015 — https://arxiv.org/abs/1506.02142
22. Gal and Ghahramani, *A Theoretically Grounded Application of Dropout in Recurrent Neural Networks* (variational dropout), 2015 — https://arxiv.org/abs/1512.05287
23. Ghiasi et al., *DropBlock*, 2018 — https://arxiv.org/abs/1810.12890
24. Liu et al., *Dropout Reduces Underfitting*, 2023 — https://arxiv.org/abs/2303.01500
25. Wightman, *timm/layers/drop.py* (DropPath) — https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py
26. Karpathy, *nanoGPT model.py* (decay only dim ≥ 2) — https://github.com/karpathy/nanoGPT/blob/master/model.py
27. Godbole et al., *Deep Learning Tuning Playbook* — https://github.com/google-research/tuning_playbook
