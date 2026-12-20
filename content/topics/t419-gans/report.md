# 419 — GANs (Generative Adversarial Networks)

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Generative Model Families & Their Evaluation
**Status:** done
**Started:** 2026-12-20
**Method:** long reads (ch14/01, ch14/05) → primary papers → cross-check on Wikipedia → notes → page

## What we are looking at

A GAN is not one network that learns a density. It is a *game* between two networks: a
generator that turns noise into samples, and a discriminator that tries to tell those samples
from real data. The generator never sees the training set directly. It only sees the
discriminator's gradient, and that indirect signal is both the power and the pathology of the
whole family.

The idea arrived in June 2014 (Goodfellow et al., arXiv:1406.2661), one year after the VAE.
For about six years GANs held the crown for sharp image synthesis, and their vocabulary
(adversarial loss, latent style, Gram matrix) leaked into almost everything that followed.

## The adversarial game

Two players, one value function:

```text
min_G max_D V(D, G) = E_(x~p_data)[log D(x)] + E_(z~p_z)[log(1 − D(G(z)))]
```

- `G(z)` is a sample from the implicit distribution `p_g`.
- `D(x)` is a probability: how likely `x` is real.
- `D` wants to push `D(real)` to 1 and `D(fake)` to 0, so it *maximizes* `V`.
- `G` wants `D(fake)` to be 1, so it *minimizes* `V`.

For a fixed `G`, the best discriminator is

```text
D*(x) = p_data(x) / (p_data(x) + p_g(x))
```

Plug that back in and the game becomes a divergence between the two distributions:

```text
V(D*, G) = 2 · JSD(p_data ‖ p_g) − 2 ln 2
```

So in function space the generator's job is exactly "minimize the Jensen–Shannon divergence".
At the optimum `p_g = p_data`, the JS term is zero, `V = −2 ln 2`, and `D* = ½` everywhere:
the detective has no information left. The original paper proves this equilibrium exists
when `G` and `D` range over arbitrary functions (arXiv:1406.2661).

Two caveats matter in practice. First, neural networks are a tiny, non-convex subset of that
function space, so the equilibrium is not guaranteed for the models we actually train; the
game can cycle instead of converging. Second, JS divergence is a poor signal when the two
distributions have disjoint support, which is exactly the situation early in training and in
high dimensions. That observation leads straight to WGAN, below.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="The GAN game: noise z goes through generator G to a fake sample. Real data and the fake both go to discriminator D, which outputs a probability between 0 and 1. D maximizes log D(x) + log(1 - D(G(z))) while G minimizes the same value. At equilibrium G matches the data and D outputs one half everywhere.">
<defs><marker id="t419f1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The adversarial game</text>
<text class="s m" x="20" y="42">noise</text>
<rect class="bx" x="20" y="50" width="50" height="32" rx="5"/><text x="45" y="71" text-anchor="middle">z</text>
<path class="ln" d="M70,66 H92" marker-end="url(#t419f1a)"/>
<rect class="bxa" x="94" y="50" width="82" height="32" rx="5"/><text x="135" y="71" text-anchor="middle">G forger</text>
<path class="ln" d="M176,66 H204" marker-end="url(#t419f1a)"/>
<rect class="bxw" x="206" y="50" width="82" height="32" rx="5"/><text x="247" y="71" text-anchor="middle">fake G(z)</text>
<rect class="bxo" x="206" y="108" width="82" height="32" rx="5"/><text x="247" y="129" text-anchor="middle">real x</text>
<path class="ln" d="M288,66 H318 M288,124 H318" marker-end="url(#t419f1a)"/>
<rect class="bxa" x="320" y="50" width="70" height="90" rx="5"/><text x="355" y="88" text-anchor="middle">D</text><text class="s m" x="355" y="108" text-anchor="middle">detective</text>
<path class="ln" d="M390,95 H416" marker-end="url(#t419f1a)"/>
<rect class="bx" x="418" y="80" width="44" height="30" rx="5"/><text class="s mono" x="440" y="100" text-anchor="middle">0..1</text>
<text class="s ac" x="20" y="170">D maximizes  log D(x) + log(1 − D(G(z)))</text>
<text class="s ac" x="20" y="190">G minimizes the same value</text>
<line class="gr" x1="20" y1="206" x2="460" y2="206"/>
<text class="s ok" x="20" y="230">equilibrium: G = data, D = ½ everywhere</text>
<text class="s m" x="20" y="250">best D turns the game into 2·JS(data ‖ G) − 2 ln 2</text>
</svg>
<figcaption>The forger only ever gets the detective's verdict; at the ideal equilibrium the verdict carries no information.</figcaption>
</figure>

## GANs Forger-Detective

The analogy is worth keeping because it predicts the failure modes:

- **The forger (G)** sees only the verdict, never the real paintings. If the detective is
  blind to some style of forgery, the forger has no reason to learn it.
- **The detective (D)** is trained on both piles. It is a classifier, so its job is easy to
  measure and it usually learns faster than the generator.
- **The arms race** is the training signal. A better detective defines a harder exam; a better
  forger forces a finer exam.
- **The equilibrium** is a forger whose work is indistinguishable from the studio's, and a
  detective who can only guess. That is a *distribution* match, not a memorization of the
  training set.

The analogy also explains why training is fragile. The forger's curriculum is set by the
detective, and the detective's curriculum is set by the forger. Either one can stall the
other.

## Training a GAN: the delicate dance

One iteration alternates two steps.

```text
for each batch:
    # 1. detective
    fake = G(z).detach()                 # no gradient into G
    loss_D = BCE(D(real), 1) + BCE(D(fake), 0)
    update D

    # 2. forger
    fake = G(z)                         # gradient must pass through D
    loss_G = BCE(D(fake), 1)             # non-saturating
    update G
```

`.detach()` is the whole reason step 1 does not accidentally train the generator. In step 2
the discriminator's weights are frozen, but the *gradient* still flows through `D` into `G`.

**Why the generator loss is rewritten.** The minimax loss for `G` is
`log(1 − D(G(z)))`. When fakes are obviously fake, `D(G(z)) ≈ 0` and that term is flat, so the
gradient vanishes just when the generator needs it most. The standard fix is the
*non-saturating* loss `−log D(G(z))`, which is steep near zero. Same fixed point, much better
early signal (arXiv:1406.2661).

**Why balance is everything.** If `D` gets too strong, it saturates at 0/1 and the generator
gets no gradient. If `D` is too weak, its verdict is noise. Standard levers, in rough order of
importance:

- non-saturating generator loss;
- more `D` steps per `G` step (`n_critic`), or separate learning rates (TTUR, arXiv:1706.08500);
- one-sided label smoothing: real targets at 0.9 instead of 1.0 (arXiv:1606.03498);
- spectral normalization of `D` (arXiv:1802.05957), used by SAGAN and BigGAN;
- gradient penalty for Wasserstein critics (arXiv:1704.00028);
- an exponential moving average of `G`'s weights for sampling (decay 0.9999 in BigGAN);
- minibatch discrimination, feature matching, historical averaging (arXiv:1606.03498);
- unrolling the discriminator's updates when computing `G`'s loss (arXiv:1611.02163).

**Monitoring.** Loss curves are close to useless: they oscillate even when training is
healthy. People look at sample grids, FID/Inception Score, and precision/recall. FID was
introduced together with TTUR (arXiv:1706.08500) and compares Gaussians fitted to
Inception-v3 features of real and generated images; lower is better.

## Mode collapse and the dirt-pile fix

**Mode collapse** is the signature failure. The generator discovers one output that reliably
fools the discriminator and keeps producing it. Train on faces with many ages and
expressions, and a thousand samples come back as near-copies of one face.

Why it happens: `G` is rewarded for fooling `D` *now*, not for covering `p_data`. Against a
fixed `D`, the best `G` puts all mass on the points `D` likes most. `D` adapts, `G` jumps to
another mode, and the pair can cycle through modes forever without ever covering them all
together. The WGAN paper states this as the reason mode collapse is a natural attractor of
the original objective (arXiv:1701.07875).

Fixes target the missing diversity signal:

- **Minibatch discrimination** (arXiv:1606.03498): `D` sees statistics across a batch, so it
  notices when every fake is the same.
- **Unrolled GAN** (arXiv:1611.02163): compute `G`'s loss against a discriminator that has
  already taken a few more steps, so `G` cannot chase the current `D` only.
- **Wasserstein GAN** (arXiv:1701.07875): change the distance, not the architecture.

### The dirt-pile fix

The book's image is the right one. Real data is one pile of dirt, generated samples another.
The Wasserstein distance (earth mover's distance) is the *minimum work* to reshape one pile
into the other: dirt moved × distance moved. Unlike JS, it is meaningful even when the piles
do not touch: if the fake pile sits θ away, the cost grows with θ, so the gradient always says
which way to move.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Top: the data has three modes but the generator puts all its mass on one, which is mode collapse. Bottom: two non-overlapping dirt piles separated by theta. The Jensen-Shannon divergence is flat for every theta, while the Wasserstein distance grows in proportion to theta, so it still points the generator toward the real pile.">
<defs><marker id="t419f3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t419f3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Mode collapse</text>
<line class="gr" x1="30" y1="96" x2="230" y2="96"/>
<path class="bxo" d="M30,96 Q50,50 70,96 Z"/>
<path class="bxo" d="M80,96 Q100,40 120,96 Z"/>
<path class="bxo" d="M130,96 Q150,58 170,96 Z"/>
<text class="s ok" x="20" y="116">data p(x): three modes</text>
<line class="gr" x1="30" y1="150" x2="230" y2="150"/>
<path class="bxw" d="M88,150 L96,108 L104,108 L112,150 Z"/>
<text class="s wa" x="20" y="170">G(z): one mode, many z</text>
<line class="gr" x1="20" y1="190" x2="460" y2="190"/>
<text class="h" x="20" y="214">The dirt-pile fix (WGAN)</text>
<line class="gr" x1="40" y1="270" x2="440" y2="270"/>
<path class="bxo" d="M60,270 Q90,225 120,270 Z"/>
<path class="bxw" d="M260,270 Q290,225 320,270 Z"/>
<text class="s ok" x="90" y="288" text-anchor="middle">real</text>
<text class="s wa" x="290" y="288" text-anchor="middle">fake</text>
<path class="la" d="M248,246 H134" marker-end="url(#t419f3b)"/>
<text class="s ac" x="190" y="238" text-anchor="middle">move dirt: θ</text>
<path class="ln" d="M40,330 H440" marker-end="url(#t419f3a)"/>
<path class="ln" d="M40,330 V300" marker-end="url(#t419f3a)"/>
<path class="lw" d="M40,312 H430"/>
<text class="s wa" x="120" y="306">JS: flat, no gradient</text>
<path class="la" d="M40,330 L420,296"/>
<text class="s ac" x="240" y="326">Wasserstein: grows with θ</text>
<text class="s m" x="40" y="348">0</text>
<text class="s m" x="240" y="348" text-anchor="middle">θ: distance between piles</text>
</svg>
<figcaption>Top: one spike covers a three-mode dataset. Bottom: when the piles do not overlap, JS is constant but the earth-mover distance still has a slope.</figcaption>
</figure>

Mechanically, WGAN replaces the discriminator with a **critic** `f` that outputs a real score
(no sigmoid) and is constrained to be 1-Lipschitz. The Kantorovich–Rubinstein duality gives

```text
W(p_data, p_g) = sup_(‖f‖_L ≤ 1)  E_data[f(x)] − E_g[f(x)]
```

so the training loss is simply `E_data[f(x)] − E_z[f(G(z))]`: maximize it for the critic,
minimize it for the generator. The original paper enforces the Lipschitz constraint by
clamping weights to `[-0.01, 0.01]`. That works, but it is crude: too tight and gradients
vanish, too loose and the critic is not Lipschitz. WGAN-GP replaces clipping with a penalty on
the critic's gradient norm at interpolated points, `λ = 10`, `n_critic = 5`
(arXiv:1704.00028). The result is more stable training and a loss curve that correlates with
sample quality.

WGAN is not a cure. It removes one bad gradient geometry, but mode collapse can still happen
and the Lipschitz constraint is itself an approximation. Treat it as "a better-behaved game",
not "a solved game".

## Conditional generation: steering the output

A plain GAN samples whatever it wants. A **conditional GAN (cGAN)** feeds `y` into both
players (Mirza & Osindero, arXiv:1411.1784):

```text
min_G max_D E_x[log D(x|y)] + E_z[log(1 − D(G(z|y)|y))]
```

`G` must make an image that is both realistic *and* right for `y`; `D` must judge both. The
same idea works for VAEs (`q(z|x,y)`, `p(x|z,y)`).

The `y` can be a class label, a caption, another image, or a segmentation mask:

- **ACGAN** (arXiv:1610.09585): the discriminator also predicts the class, so it is forced to
  keep class information rather than only real/fake.
- **pix2pix** (arXiv:1611.07004): cGAN plus an L1 reconstruction term for paired
  image-to-image translation; the discriminator judges patches (PatchGAN). L1 keeps colors
  close, the adversarial term keeps edges sharp.
- **CycleGAN** (arXiv:1703.10593): no pairs needed. Two generators `G: X→Y` and `F: Y→X`, two
  discriminators, and a cycle loss `‖F(G(x)) − x‖₁` (both directions). An identity loss keeps
  colors sane when translating paintings to photos.
- **BigGAN** (arXiv:1809.11096): class-conditional ImageNet at scale, with the class embedding
  fed through conditional batch norm and the truncation trick to trade variety for fidelity.
- **Text-to-image** followed: StackGAN, AttnGAN, then the large-scale models of the 2020s. The
  conditioning signal moved from a label to a sentence embedding.

Conditioning is also how GANs became useful outside art: super-resolution, colorization,
inpainting, face editing, and the style-based generators below.

## GAN milestones: DCGAN, CycleGAN, BigGAN, StyleGAN 1–3

| Year | Model | What it established |
|---|---|---|
| 2014 | GAN | The minimax game and the JS-divergence analysis. |
| 2015 | DCGAN | Convolutional rules for stable GANs; latent vector arithmetic. |
| 2015 | NST (Gatys) | Style and content can be separated by a pretrained CNN. |
| 2014–17 | cGAN, ACGAN, pix2pix, CycleGAN | Conditioning and image-to-image translation, paired and unpaired. |
| 2017 | WGAN / WGAN-GP | Earth-mover loss; critic; weight clipping → gradient penalty. |
| 2018 | BigGAN | Class-conditional scale; truncation; IS 166.5, FID 7.4. |
| 2018–19 | StyleGAN | Style-based generator; mapping network; AdaIN; FFHQ. |
| 2019–20 | StyleGAN2 | Weight demodulation; path-length regularization; FID 2.84 on FFHQ. |
| 2021 | StyleGAN3 | Alias-free, translation/rotation-equivariant generator. |

**DCGAN** (Radford, Metz & Chintala, arXiv:1511.06434) turned the GAN from a fragile MLP trick
into a recipe. Replace pooling with strided convolutions (fractionally strided in `G`), use
batch norm in both networks (but not at `G`'s output or `D`'s input), drop fully connected
hidden layers, use ReLU + Tanh in `G` and LeakyReLU in `D`. It used a 100-dimensional uniform
`z`, showed that `z` arithmetic edits semantics (the "turn" vector for pose is one example),
and demonstrated that the discriminator's features transfer to classification. Most of the
2016–2018 GAN zoo stands on this recipe.

**CycleGAN** (Zhu et al., arXiv:1703.10593) made unpaired translation practical. Its cycle loss
is a soft invertibility constraint: translating a horse to a zebra and back should return the
horse. Same generator handles Monet→photo, winter→summer, aerial→map. The limitation is that a
cycle can be consistent while being wrong in ways the adversarial loss does not see; it also
only learns one direction of style per model.

**BigGAN** (Brock, Donahue & Simonyan, arXiv:1809.11096) showed that scale itself is a
technique. It used batch size 2048 (8× prior work), wider channels, spectral normalization,
orthogonal regularization on `G`, shared class embeddings, and skip connections from `z`.
Orthogonal regularization made `G` well-conditioned enough for the **truncation trick**:
sample `z` from a truncated normal, shrinking the latent variance and trading variety for
fidelity. At 128×128 on ImageNet it reached Inception Score 166.5 and FID 7.4 (the prior best
was IS 52.52 / FID 18.65 from SAGAN).

**StyleGAN 1** (Karras, Laine & Aila, arXiv:1812.04948) borrowed the style-transfer idea of
separating content from style. `z` goes through an 8-layer mapping MLP to `w` in `W`
(512-d); `w` is injected at every synthesis layer through AdaIN (scale and bias), and a
per-layer noise input supplies stochastic detail (freckles, hair). Style mixing regularization
swaps `w` between layers during training, so each layer learns to control its own scale.
The paper also introduced the FFHQ face dataset and two disentanglement metrics (perceptual
path length, linear separability), plus the `W`-space truncation trick (`ψ = 0.7` in the
paper's samples). The `W` space matters: it is less entangled than `Z` because the mapping
network can reshape the latent distribution.

**StyleGAN2** (arXiv:1912.04958) found and fixed StyleGAN's artifacts. AdaIN's normalization
created "water droplet" blobs; the fix is **weight demodulation**, which folds the style into
the convolution weights and removes instance normalization entirely. It also adds **path
length regularization** (encourage a fixed change in `w` to produce a fixed change in the
image, which conditions the mapping and makes inversion easier), revisits progressive growing
(residual architecture instead), and uses lazy regularization to cut the cost. FID on FFHQ
went from 4.40 (StyleGAN) to 2.84 (StyleGAN2, large config).

**StyleGAN3** (arXiv:2106.12423) attacked a subtler problem: the generator was using absolute
pixel coordinates. Details looked "glued" to the image grid instead of the object's surface,
so interpolating or translating gave texture that stuck to the pixels. The cause is aliasing
in the generator's signal processing. Treating feature maps as continuous signals and adding
anti-aliasing (low-pass filtering) at each layer, with proper up/downsampling, makes the
generator fully equivariant to translation and rotation even at subpixel scales, while
matching StyleGAN2's FID. This is the version that matters for video and animation, where
the latent should move the object, not the pixel grid.

## Neural Style Transfer

Neural style transfer (NST) is not a GAN, but it belongs here because it gave GANs their
style vocabulary. Gatys, Ecker & Bethge (arXiv:1508.06576, CVPR 2016) took a pretrained
VGG-19 and optimized the *pixels* of a generated image so that:

- **content loss** at `conv4_2` keeps deep activations close to the content photo's;
- **style loss** at `conv1_1, conv2_1, conv3_1, conv4_1, conv5_1` keeps Gram matrices close to
  the painting's.

The Gram matrix is `G[i,j] = Σ_k F[i,k]·F[j,k]` for a feature map `F` of shape `C × HW`. It
correlates each pair of channels over all spatial positions, so it records *which textures
co-occur* but throws away *where* they are. That is exactly why it transfers texture and color
but not structure.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A feature map F of shape C by HW is multiplied by its transpose to give the Gram matrix G of shape C by C, where entry i j is the sum over positions of channel i times channel j. Content loss compares deep features of generated and content images at conv4_2; style loss compares Gram matrices of generated and style images at several early layers. The weighted sum is minimized by changing the generated pixels.">
<defs><marker id="t419f5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Gram matrix: style as channel correlations</text>
<rect class="bxa" x="20" y="44" width="144" height="88"/>
<path class="gr" d="M44,44 V132 M68,44 V132 M92,44 V132 M116,44 V132 M140,44 V132 M20,66 H164 M20,88 H164 M20,110 H164"/>
<text class="s mono" x="92" y="152" text-anchor="middle">F: C × HW</text>
<path class="ln" d="M176,88 H204" marker-end="url(#t419f5a)"/>
<rect class="bxo" x="216" y="44" width="104" height="104"/>
<path class="gr" d="M242,44 V148 M268,44 V148 M294,44 V148 M216,70 H320 M216,96 H320 M216,122 H320"/>
<rect class="bx" x="268" y="70" width="26" height="26"/>
<text class="s mono" x="268" y="168" text-anchor="middle">G = F·Fᵀ: C × C</text>
<text class="s mono" x="350" y="90">G[i,j] = Σ_k F[i,k]·F[j,k]</text>
<text class="s m" x="350" y="110">positions summed out</text>
<text class="s ok" x="350" y="130">→ texture, not layout</text>
<rect class="bx" x="20" y="196" width="210" height="58" rx="5"/>
<text class="s ac" x="34" y="218">content loss</text>
<text class="s mono" x="34" y="238">‖F₄(gen) − F₄(content)‖²  at conv4_2</text>
<rect class="bx" x="250" y="196" width="210" height="58" rx="5"/>
<text class="s ac" x="264" y="218">style loss</text>
<text class="s mono" x="264" y="238">Σ_l ‖G_l(gen) − G_l(style)‖²</text>
<path class="la" d="M125,254 V268" marker-end="url(#t419f5a)"/>
<path class="la" d="M355,254 V268" marker-end="url(#t419f5a)"/>
<rect class="bxa" x="120" y="270" width="240" height="24" rx="5"/>
<text class="s mono ac" x="240" y="287" text-anchor="middle">α·content + β·style</text>
</svg>
<figcaption>The Gram matrix keeps channel correlations and drops position, so matching it copies texture; matching deep features keeps the layout.</figcaption>
</figure>

The original method is slow because each image needs thousands of gradient steps on pixels.
Johnson, Alahi & Fei-Fei (arXiv:1603.08155) trained a feedforward network with a *perceptual
loss* instead: one forward pass at test time, three orders of magnitude faster. AdaIN
(Huang & Belongie, arXiv:1703.06868) made arbitrary styles possible by swapping the feature
statistics of content and style. StyleGAN then turned this around: instead of using a CNN to
measure style, it uses AdaIN inside the generator to *synthesize* it. The Gram-matrix idea and
the GAN idea meet in the middle.

## Where GANs stand now

GANs are one-shot samplers with no likelihood. That is their advantage (fast inference, sharp
texture) and their cost (unstable training, mode collapse, hard to evaluate). Diffusion models
(DDPM 2020 onward) took over high-fidelity image synthesis because they optimize a stable
denoising objective and cover modes better, at the price of many sampling steps. GAN losses
survived where their weaknesses matter less: VQGAN uses one to sharpen a decoder, StyleGAN-XL
scales style-based generation, and adversarial fine-tuning is still a common tool for making
outputs crisp.

Three ideas outlived the architecture war:

1. **Adversarial training as a loss** — a learned critic is often sharper than a pixel loss.
2. **Latent style spaces** — `W`-space editing is still the most controllable image interface.
3. **Feature statistics as style** — Gram matrices, AdaIN, and their descendants.

## Recall

1. What is the optimal discriminator for a fixed generator, and what does the GAN value become?
2. Why is the non-saturating generator loss preferred at the start of training?
3. What is mode collapse, and how does Wasserstein distance address it?
4. What does the Gram matrix capture, and why does that make style transfer texture-like?
5. What did StyleGAN's mapping network add over feeding `z` directly to the synthesis layers?

<details><summary>Answers</summary>

1. `D*(x) = p_data(x)/(p_data(x)+p_g(x))`; substituting gives `V = 2·JSD(p_data‖p_g) − 2 ln 2`, so `G` is minimizing JS divergence.
2. `log(1 − D(G(z)))` is flat when `D(G(z)) ≈ 0` (early training), so its gradient vanishes. `−log D(G(z))` is steep there and gives the generator a usable signal.
3. The generator puts all its mass on a few outputs that fool `D`, instead of covering the data modes. Wasserstein distance stays informative when the supports do not overlap, so the gradient keeps pointing toward the real distribution; WGAN-GP makes the Lipschitz constraint practical with a gradient penalty.
4. `G = F·Fᵀ` correlates each pair of channels across all positions. It keeps which textures co-occur but loses where they are, so matching it copies texture and color, not the layout.
5. `W` is a learned, less entangled space than `Z`; the mapping network can reshape the latent distribution before styles are injected, which improves disentanglement and makes scale-specific control possible.

</details>

## Sources

Primary papers read (each cited above by arXiv id):

1. Goodfellow et al., *Generative Adversarial Networks* — arXiv:1406.2661 (2014)
2. Mirza & Osindero, *Conditional Generative Adversarial Nets* — arXiv:1411.1784 (2014)
3. Radford, Metz & Chintala, *Unsupervised Representation Learning with DCGAN* — arXiv:1511.06434 (2015)
4. Gatys, Ecker & Bethge, *A Neural Algorithm of Artistic Style* — arXiv:1508.06576 (2015)
5. Johnson, Alahi & Fei-Fei, *Perceptual Losses for Real-Time Style Transfer* — arXiv:1603.08155 (2016)
6. Salimans et al., *Improved Techniques for Training GANs* — arXiv:1606.03498 (2016)
7. Odena, Olah & Shlens, *Conditional Image Synthesis with AC-GANs* — arXiv:1610.09585 (2016)
8. Metz et al., *Unrolled Generative Adversarial Networks* — arXiv:1611.02163 (2016)
9. Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks* (pix2pix) — arXiv:1611.07004 (2016)
10. Arjovsky, Chintala & Bottou, *Wasserstein GAN* — arXiv:1701.07875 (2017)
11. Zhu et al., *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks* (CycleGAN) — arXiv:1703.10593 (2017)
12. Gulrajani et al., *Improved Training of Wasserstein GANs* (WGAN-GP) — arXiv:1704.00028 (2017)
13. Heusel et al., *GANs Trained by a Two Time-Scale Update Rule* (TTUR, FID) — arXiv:1706.08500 (2017)
14. Karras et al., *Progressive Growing of GANs* (PGGAN) — arXiv:1710.10196 (2017)
15. Zhang et al., *Self-Attention Generative Adversarial Networks* (SAGAN) — arXiv:1805.08318 (2018)
16. Brock, Donahue & Simonyan, *Large Scale GAN Training* (BigGAN) — arXiv:1809.11096 (2018)
17. Karras, Laine & Aila, *A Style-Based Generator Architecture* (StyleGAN) — arXiv:1812.04948 (2018)
18. Karras et al., *Analyzing and Improving the Image Quality of StyleGAN* (StyleGAN2) — arXiv:1912.04958 (2019)
19. Karras et al., *Alias-Free Generative Adversarial Networks* (StyleGAN3) — arXiv:2106.12423 (2021)
20. Huang & Belongie, *Arbitrary Style Transfer in Real-Time with Adaptive Instance Normalization* (AdaIN) — arXiv:1703.06868 (2017)

Secondary cross-checks: Wikipedia articles *Generative adversarial network*, *StyleGAN* and
*Neural style transfer* (for the JS-divergence derivation, the StyleGAN family summary, and the
NST layer weights). Long reads used as starting points: `content/book/ch14/01-classic-generative-models.md`
and `content/book/ch14/05-nice-to-know.md`.

## Related on BackpropBytes

- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [418 — Autoencoders → VAEs](418.html)
- [420 — Flows, energy & score models, autoregressive](420.html)
- [421 — Evaluating generative models](421.html)
