# Classic Generative Models

*Autoencoders · VAEs · GANs · Flows · EBMs*

## Idea
Generative models learn how training data is spread out, so they can make new data. This section shows the classic families (autoencoders and VAEs, GANs, flows, energy-based models) and the price each one pays.

## Picture
```mermaid
flowchart TD
    accTitle: Classic Generative Models
    accDescr: Flowchart: Goal: learn data distribution, sample new data; Autoencoder: compress to latent code; VAE: encode to a distribution + KL; GAN: generator vs discriminator; WGAN: ...
  A["Goal: learn data distribution, sample new data"] --> B["Autoencoder: compress to latent code"]
  B -->|"latent space has gaps"| C["VAE: encode to a distribution + KL"]
  A --> D["GAN: generator vs discriminator"]
  D -->|"mode collapse, unstable"| E["WGAN: Wasserstein distance"]
  A --> F["Normalizing flow: invertible steps"]
  F --> G["Exact likelihood"]
  A --> H["Energy-based model: energy landscape"]
  H --> I["Score matching + Langevin sampling"]
  I -->|"leads to"| J["Diffusion models"]
```

Generative models feel like magic: neural networks *create*, not classify. Terms like "latent spaces," "adversarial training," and "evidence lower bound" sound separate. Not separate. Different math attacks on same problem: learn data distribution well enough to sample new data. Next: unpack.

Generative models learn training-data distribution, then sample new examples from it. Idea existed in earlier forms since 1980s. Modern wave started around 2013–2014 with Variational Autoencoders and Generative Adversarial Networks. Then came normalizing flows, energy-based models, and diffusion models. Same problem. Different math angle.

## The compression game

Imagine tiny portrait studio. Thousands of 28×28 grayscale headshots. Each image: 784 numbers. Goal: store them efficiently. Many of those 784 numbers are redundant. Faces share structure — two eyes, nose, mouth, similar layout. If you keep *essential* information that separates one face from another, you can store each face with far fewer numbers.

Core idea behind an **autoencoder**. Two neural networks glued together. **Encoder** takes 784-dimensional image and squeezes it to, say, 20 numbers. **Decoder** takes those 20 numbers and reconstructs original 784-dimensional image. Middle 20-number representation is **latent code**. Narrow passage is **bottleneck**.

Training objective: make output match input as closely as possible. Loss is usually mean squared error — average squared difference between original pixels and reconstructed pixels.

Why interesting? Bottleneck tiny. 784 dimensions in, 20 in middle, 784 out. Network *cannot* memorize inputs; not enough room. It must learn which face features matter — angle, expression, glasses — and drop rest. Bottleneck *forces* compressed representation. Representation learning.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="An autoencoder: a 784-number image goes into an encoder, is squeezed to a 20-number latent code z, and a decoder rebuilds a 784-number image. The loss is the mean squared error between input and output."><title>An autoencoder: a 784-number image goes into an encoder, is squeezed to a 20-number latent code z, and a decoder rebuilds a 784-number image. The loss is the mean squared error between input and output.</title><desc>784 numbers go in, only 20 fit through the middle, and the decoder must rebuild all 784 from them.</desc>
<defs><marker id="b1401a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Autoencoder: squeeze, then rebuild</text>
<rect class="bxa" x="20" y="50" width="44" height="150" rx="4"/><text x="42" y="130" text-anchor="middle">x</text>
<path class="ln" d="M64,125 H78" marker-end="url(#b1401a)"/>
<polygon class="bx" points="80,50 180,105 180,145 80,200"/><text x="130" y="130" text-anchor="middle">Encoder</text>
<path class="ln" d="M180,125 H194" marker-end="url(#b1401a)"/>
<rect class="bxo" x="196" y="105" width="44" height="40" rx="4"/><text x="218" y="130" text-anchor="middle">z</text>
<text class="s m" x="218" y="96" text-anchor="middle">bottleneck</text>
<path class="ln" d="M240,125 H254" marker-end="url(#b1401a)"/>
<polygon class="bx" points="256,105 356,50 356,200 256,145"/><text x="306" y="130" text-anchor="middle">Decoder</text>
<path class="ln" d="M356,125 H370" marker-end="url(#b1401a)"/>
<rect class="bxa" x="372" y="50" width="44" height="150" rx="4"/><text x="394" y="130" text-anchor="middle">x̂</text>
<text class="mono s" x="42" y="218" text-anchor="middle">784</text>
<text class="mono s ok" x="218" y="164" text-anchor="middle">20</text>
<text class="s m" x="218" y="186" text-anchor="middle">no room to copy</text>
<text class="mono s" x="394" y="218" text-anchor="middle">784</text>
<path class="lw dash" d="M42,226 V238 H394 V226"/>
<text class="s wa" x="218" y="258" text-anchor="middle">loss = MSE(x, x̂)</text>
</svg>
<figcaption>784 numbers go in, only 20 fit through the middle, and the decoder must rebuild all 784 from them.</figcaption>
</figure>

## Vanilla autoencoders

Concrete example. Tiny portrait studio, 4-pixel grayscale images. Each image is vector of 4 numbers between 0 and 1. Encoder compresses to 2 numbers. Decoder expands 2 numbers back to 4.

```text
Input image:     [0.9, 0.1, 0.8, 0.2]   (4 pixels)
                        │
                   ┌────▼────┐
                   │ Encoder  │   (4 → 2)
                   └────┬────┘
                        │
Latent code:         [0.7, -0.3]           (2 numbers)
                        │
                   ┌────▼────┐
                   │ Decoder  │   (2 → 4)
                   └────┬────┘
                        │
Reconstruction:  [0.85, 0.15, 0.78, 0.22] (4 pixels)
```

Reconstruction is not perfect — bottleneck loses information. But close. Loss, usually mean squared error between input and reconstruction, measures closeness. Training updates encoder and decoder weights to minimize it.

Mental model: encoder summarizes book into tweet. Decoder reads only tweet and rewrites book. If tweet keeps story essence, rewrite stays recognizable. If not, nonsense. Training makes both summarizer and rewriter better.

Important detail: if bottleneck matched input size, or got larger, network could learn identity function — pass everything through unchanged, reconstruct perfectly, learn little. Single-layer linear autoencoder with MSE loss learns same subspace as PCA. Deep nonlinear version learns richer structure. Same spirit: keep dimensions that matter, drop rest.

## Denoising and sparse autoencoders

Vanilla autoencoder has problem: laziness. If bottleneck is too generous, or network too strong, model starts memorizing inputs instead of learning structure. Two fixes matter.

**Denoising autoencoder** corrupts input before encoder — Gaussian noise, randomly zeroed pixels, or both. Loss still compares against *clean* original. Model cannot memorize corrupted input; it changes every pass. Model must learn underlying clean signal. Portrait studio version: give blurry, scratched photo, ask decoder for clean original. Encoder must learn what face *is*, not what noisy copy looks like.

Idea came early. BERT's masked language modeling — corrupt words, predict originals — uses same trick on text more than a decade later.

**Sparse autoencoder** uses different fix. Instead of corrupting input, it adds loss penalty that discourages too many active latent neurons at once. Common choice: KL divergence penalty pushing average hidden activation toward small target like 0.05. Result: for any input, only few latent dimensions fire. Each active dimension carries distinct feature. Like forcing tweet summarizer to use only 5 of 20 words — each word must matter.

Denoising and sparse autoencoders learn better representations than vanilla autoencoders. But same limit remains: latent space is unstructured. Points land wherever optimization puts them. Nearby latent codes need not map to similar images. Random latent points need not decode to valid *new* images. Decoder reconstructs seen-style codes. Random point usually gives garbage.

That limit pushes us to next idea.

## The problem with autoencoder latent spaces

Concrete picture. Train vanilla autoencoder on portrait-studio headshots and inspect 2D latent space. Each face maps to one point, but points form irregular clusters with huge empty gaps. Smiling woman maybe at (3.7, -1.2). Frowning man maybe at (-8.4, 5.6). At (0, 0)? Probably nothing coherent.

We cannot *generate* new faces from this space because we do not know which coordinates give valid faces and which give noise. We cannot *interpolate* safely because path between two points may cross dead zones that decode to static. Autoencoder learned compression and reconstruction, not face *distribution*. It knows individual faces, not face-ness.

Why big deal? Compression helps, but *generative* models need more. To create new data, latent space must be navigable. Pick point, get something meaningful. Need structure. Need probability.

## Variational autoencoders: encoding to distributions

Variational Autoencoder, introduced by Kingma and Welling in 2013, changes one idea and changes everything. Encoder no longer outputs single latent point. It outputs parameters of a *probability distribution*.

Portrait studio version: feed headshot in. Encoder does not emit one code like [0.7, −0.3]. It emits two vectors: **mean μ** = [0.7, −0.3] and **log-variance log σ²** = [−1.0, −0.8]. Together they define Gaussian centered at μ with spread σ. Then we *sample* latent code z from that distribution and send it to decoder.

```text
Input image → Encoder → μ = [0.7, -0.3], log σ² = [-1.0, -0.8]
                              │
                         Sample z from N(μ, σ²)
                              │
                         z = [0.65, -0.25]  (a random draw)
                              │
                         Decoder → Reconstructed image
```

Why log-variance, not variance? Variance must stay positive. Log-variance can be any real number, so neural network can output it easily. Recover σ with exp(0.5 × log σ²).

Crucial part: loss has *two* terms. First is reconstruction loss: make decoder output match input. Second is **KL divergence**: measure how far each encoding distribution is from standard normal N(0, I). This term penalizes encoder for scattering images across unrelated latent regions. It pulls encoding distributions toward origin and toward each other. Result: overlap and continuity.

Result: structured latent space. Nearby points decode to similar images. Paths between points give smooth transitions. Also, we can sample z from standard normal, feed decoder, and get coherent new portrait not present in training data. VAE did not memorize faces. It learned face-ness.

Portrait studio analogy: vanilla autoencoder was filing system — each photo in arbitrary drawer. VAE is map. Similar photos sit nearby. Walk from "smiling woman" to "smiling man," images morph smoothly. Pick random map location, still find reasonable face.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Left: an autoencoder latent space with scattered clusters and empty gaps; the origin decodes to static. Right: a VAE latent space where Gaussian blobs overlap near the origin inside N(0, I), so a random point decodes to a face."><title>Left: an autoencoder latent space with scattered clusters and empty gaps; the origin decodes to static. Right: a VAE latent space where Gaussian blobs overlap near the origin inside N(0, I), so a random point decodes to a face.</title><desc>Autoencoder codes sit in islands with empty gaps; VAE codes are overlapping blobs kept near the origin by the KL term.</desc>
<text class="h" x="20" y="24">Autoencoder latent</text>
<line class="gr" x1="20" y1="130" x2="220" y2="130"/><line class="gr" x1="120" y1="40" x2="120" y2="220"/>
<circle class="fa" cx="48" cy="60" r="3"/><circle class="fa" cx="56" cy="70" r="3"/><circle class="fa" cx="62" cy="58" r="3"/><circle class="fa" cx="50" cy="74" r="3"/><circle class="fa" cx="66" cy="68" r="3"/>
<circle class="fa" cx="178" cy="80" r="3"/><circle class="fa" cx="190" cy="88" r="3"/><circle class="fa" cx="186" cy="76" r="3"/><circle class="fa" cx="196" cy="82" r="3"/><circle class="fa" cx="182" cy="94" r="3"/>
<circle class="fa" cx="70" cy="185" r="3"/><circle class="fa" cx="82" cy="195" r="3"/><circle class="fa" cx="78" cy="182" r="3"/><circle class="fa" cx="66" cy="198" r="3"/>
<circle class="fa" cx="185" cy="188" r="3"/><circle class="fa" cx="195" cy="196" r="3"/><circle class="fa" cx="200" cy="184" r="3"/>
<circle class="bxw" cx="120" cy="130" r="6"/>
<text class="s wa" x="130" y="152">(0,0): static</text>
<line class="gr" x1="240" y1="10" x2="240" y2="270"/>
<text class="h" x="260" y="24">VAE latent</text>
<line class="gr" x1="262" y1="130" x2="458" y2="130"/><line class="gr" x1="360" y1="40" x2="360" y2="220"/>
<circle class="ln dash" cx="360" cy="130" r="72"/>
<text class="s m" x="264" y="54">N(0, I)</text>
<ellipse class="bxa" cx="335" cy="110" rx="26" ry="18"/>
<ellipse class="bxa" cx="385" cy="105" rx="24" ry="20"/>
<ellipse class="bxa" cx="345" cy="155" rx="26" ry="18"/>
<ellipse class="bxa" cx="390" cy="150" rx="22" ry="18"/>
<circle class="fo" cx="364" cy="128" r="4"/>
<text class="s wa" x="20" y="246">gaps: random z → garbage</text>
<text class="s m" x="20" y="266">near codes ≠ near faces</text>
<text class="s ok" x="262" y="246">overlap: random z → a face</text>
<text class="s ac" x="262" y="266">KL pulls each blob to N(0,I)</text>
</svg>
<figcaption>Autoencoder codes sit in islands with empty gaps; VAE codes are overlapping blobs kept near the origin by the KL term.</figcaption>
</figure>

## The reparameterization trick

Mechanical problem: training needs gradients through whole network — reconstruction loss, decoder, latent code z, encoder. But z was *sampled*. Sampling is random. Derivative of randomness not available.

Reparameterization trick fixes this. Instead of sampling z directly from N(μ, σ²), do this:

First sample ε from standard normal N(0, I). Pure randomness. No model parameters. Then compute z = μ + σ ⊙ ε, where ⊙ means element-wise multiplication.

z is same random variable — same distribution. But now z is deterministic, differentiable function of μ and σ, which come from encoder weights. Randomness lives in ε outside main computation graph. Gradients flow through μ and σ back into encoder.

```python
# The trick in three lines of PyTorch:
std = torch.exp(0.5 * logvar)   # σ = exp(½ log σ²)
eps = torch.randn_like(std)      # ε ~ N(0, I) — no gradients needed
z = mu + std * eps               # z = μ + σ ⊙ ε — differentiable in μ, σ
```

<figure class="dg">
<svg viewBox="0 0 480 324" role="img" aria-label="Reparameterization graph: the encoder outputs mu and log sigma squared; sigma is exp of half log sigma squared; epsilon comes from N(0, I) outside the graph; z equals mu plus sigma times epsilon and goes to the decoder. Gradients flow back through mu and sigma, not epsilon."><title>Reparameterization graph: the encoder outputs mu and log sigma squared; sigma is exp of half log sigma squared; epsilon comes from N(0, I) outside the graph; z equals mu plus sigma times epsilon and goes to the decoder. Gradients flow back through mu and sigma, not epsilon.</title><desc>Randomness enters only through ε, so z is a plain sum of μ and σ·ε and gradients reach the encoder through μ and σ.</desc>
<defs><marker id="b1401b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1401b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="70" y="38" text-anchor="middle">x</text>
<path class="la" d="M70,44 V58" marker-end="url(#b1401b2)"/>
<rect class="bxa" x="20" y="60" width="100" height="40" rx="5"/><text x="70" y="85" text-anchor="middle">Encoder</text>
<path class="la" d="M120,72 L158,48" marker-end="url(#b1401b2)"/>
<path class="la" d="M120,88 L158,96" marker-end="url(#b1401b2)"/>
<rect class="bxa" x="160" y="30" width="150" height="32" rx="5"/><text class="s mono" x="235" y="51" text-anchor="middle">μ  [0.7, −0.3]</text>
<rect class="bxa" x="160" y="80" width="150" height="32" rx="5"/><text class="s mono" x="235" y="101" text-anchor="middle">log σ² [−1.0, −0.8]</text>
<path class="la" d="M235,112 V138" marker-end="url(#b1401b2)"/>
<text class="s m" x="245" y="130">exp(½ ·)</text>
<rect class="bxa" x="160" y="140" width="150" height="32" rx="5"/><text class="s mono" x="235" y="161" text-anchor="middle">σ  [0.61, 0.67]</text>
<path class="la" d="M310,46 H400 V148" marker-end="url(#b1401b2)"/>
<path class="la" d="M310,160 H338" marker-end="url(#b1401b2)"/>
<rect class="bx" x="20" y="200" width="120" height="32" rx="5"/><text class="s" x="80" y="221" text-anchor="middle">ε ~ N(0, I)</text>
<text class="s m" x="20" y="252">no parameters</text>
<path class="ln dash" d="M140,216 H370 V192" marker-end="url(#b1401b)"/>
<rect class="bxo" x="340" y="150" width="120" height="40" rx="5"/><text x="400" y="175" text-anchor="middle">z = μ + σ⊙ε</text>
<path class="la" d="M430,190 V248" marker-end="url(#b1401b2)"/>
<rect class="bxa" x="340" y="250" width="120" height="34" rx="5"/><text x="400" y="272" text-anchor="middle">Decoder → x̂</text>
<text class="s ac" x="20" y="296">highlighted path: gradients flow back</text>
<text class="s m" x="20" y="314">dashed: ε sits outside, needs none</text>
</svg>
<figcaption>Randomness enters only through ε, so z is a plain sum of μ and σ·ε and gradients reach the encoder through μ and σ.</figcaption>
</figure>

First reaction often: "Wait, that's it?" Yes. That is it. Trick made VAEs trainable with standard backpropagation. Without it, you need reinforcement-learning-style gradient estimators: noisy, slow. With it, gradients stay clean and low-variance.

## The ELBO: why the loss looks the way it does

VAE loss is **Evidence Lower Bound**, or ELBO. Name sounds heavy. Logic is simple.

Goal: maximize training-data probability under model, log p(x). Problem: log p(x) requires integrating over all latent codes z. Intractable. Cannot compute directly.

Practical move: introduce approximate encoder q(z|x) and derive lower bound on log p(x). Math uses Jensen's inequality. Result:

```text
log p(x) ≥ 𝔼_q(z|x)[log p(x|z)] − D_KL(q(z|x) ∥ p(z))
```

That is ELBO. Two terms. Constant tension.

First term, 𝔼_q(z|x)[log p(x|z)], is **reconstruction loss**. Question: for codes encoder produces, how well does decoder rebuild original input? Maximizing it pushes toward perfect reconstruction. In practice, usually mean squared error or binary cross-entropy between input and output.

Second term, D_KL(q(z|x) ∥ p(z)), is **KL divergence** between encoder distribution and prior. Question: how different is learned distribution from simple standard normal prior? Minimizing it pushes encodings toward N(0, I).

For Gaussian encoders with standard normal prior, KL term has closed-form solution. No sampling. No approximation:

```text
D_KL = −½ Σ_j(1 + log σ_j² − μ_j² − σ_j²)
```

Here j indexes latent dimensions. Computation stays cheap and exact.

These two terms pull opposite ways. Reconstruction term wants different inputs far apart — separate codes make reconstruction easier. KL term wants everything near origin. Training a VAE means balancing fidelity against structure. That tension makes VAE outputs smoother and often blurrier than GAN outputs. KL smoothing costs sharpness.

**β-VAE** changes one knob. Multiply KL term by scalar β > 1. Higher β pushes harder toward structured latent space and encourages **disentanglement** — separate dimensions capture factors like rotation, color, size. Cost: blurrier reconstructions. Tradeoff is real. Choosing β is part science, part art.

## The adversarial game

In 2014, Ian Goodfellow proposed wild idea: train *two* networks that fight each other instead of one network that generates data alone.

**Generator** G takes random noise z, usually from standard normal, and produces fake sample — say, fake portrait. **Discriminator** D sees real training images and fake images from G, then outputs probability input is real.

Portrait studio version: generator is forger given random noise and command: make face. Discriminator is detective labeling photos "real" or "fake." Better detective forces better forger. Better forger forces sharper detective. Competition drives both.

Formal objective: **minimax game**.

```text
min_G max_D V(D, G) = 𝔼_(x~p_data)[log D(x)] + 𝔼_(z~p_z)[log(1 − D(G(z)))]
```

Unpack objective. D wants to *maximize* it: push D(x) toward 1 on real data and D(G(z)) toward 0 on fakes. G wants to *minimize* it: push D(G(z)) toward 1 so fakes look real.

In theory, game has **Nash equilibrium**: generator matches data distribution and discriminator cannot beat random guessing, so D(x) = 0.5 everywhere. In practice, reaching that point is extremely hard. That is GAN drama.

One practical detail matters. Generator loss is often changed from log(1 − D(G(z))) to −log D(G(z)). Reason: early in training, generator output is obvious garbage. Discriminator says D(G(z)) ≈ 0 with high confidence. Then gradient of log(1 − D(G(z))) becomes tiny, so generator gets almost no learning signal. −log D(G(z)) gives steeper gradients near zero. Generator gets usable signal and starts improving. Small math change. Huge training difference.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Plot of two generator losses against D(G(z)) from 0 to 1. log(1 − D) is almost flat near 0, so it gives weak gradients early. −log D is steep near 0, so it gives a strong signal when fakes are easy to catch."><title>Plot of two generator losses against D(G(z)) from 0 to 1. log(1 − D) is almost flat near 0, so it gives weak gradients early. −log D is steep near 0, so it gives a strong signal when fakes are easy to catch.</title><desc>Both losses fall as fakes improve, but only −log D has a steep slope where training starts, near D(G(z)) ≈ 0.</desc>
<text class="h" x="20" y="18">Generator loss vs D(G(z))</text>
<rect class="bxw" x="60" y="46" width="38" height="188"/>
<text class="s wa" x="104" y="42">early training: fakes caught</text>
<path class="ln" d="M60,240 V40"/>
<path class="ln" d="M60,140 H440"/>
<text class="s m" x="52" y="54" text-anchor="end">+3</text>
<text class="s m" x="52" y="144" text-anchor="end">0</text>
<text class="s m" x="52" y="234" text-anchor="end">−3</text>
<path class="la" d="M79,50.1 L88.5,62.3 L98,70.9 L117,83.1 L136,91.7 L174,103.9 L212,112.5 L250,119.2 L288,124.7 L326,129.3 L364,133.3 L402,136.8 L440,140"/>
<path class="lw" d="M60,140 L98,143.2 L136,146.7 L174,150.7 L212,155.3 L250,160.8 L288,167.5 L326,176.1 L364,188.3 L402,209.1 L421,229.9"/>
<text class="s ac" x="300" y="100">−log D(G(z))</text>
<text class="s ac" x="300" y="116">steep near 0</text>
<text class="s wa" x="150" y="200">log(1 − D(G(z)))</text>
<text class="s wa" x="150" y="216">flat near 0</text>
<text class="s m" x="60" y="256" text-anchor="middle">0</text>
<text class="s m" x="250" y="256" text-anchor="middle">0.5</text>
<text class="s m" x="440" y="256" text-anchor="middle">1</text>
<text class="s m" x="250" y="274" text-anchor="middle">D(G(z)): how real D thinks a fake is</text>
</svg>
<figcaption>Both losses fall as fakes improve, but only −log D has a steep slope where training starts, near D(G(z)) ≈ 0.</figcaption>
</figure>

## Training a GAN: the delicate dance

GAN training feels alien if you know classifiers or regression. No single loss falls steadily. Two losses. Two networks. Oscillation. Discriminator improves at catching fakes, generator adapts, discriminator responds. No natural "done" signal.

Training loop alternates two steps. First, freeze generator and update discriminator: show real images (label 1) and fake images from G (label 0), compute binary cross-entropy loss, update D weights. Second, freeze discriminator and update generator: make fake images, pass them through D, compute loss from how well they fool D, update G weights.

```text
for each training batch:

    # Step 1: Train the detective
    z = sample_noise(batch_size)
    fake = G(z).detach()       # .detach() stops gradients into G
    loss_D = BCE(D(real), 1) + BCE(D(fake), 0)
    update D

    # Step 2: Train the forger
    z = sample_noise(batch_size)
    fake = G(z)                # no detach — G needs gradients through D
    loss_G = BCE(D(fake), 1)   # G wants D to think fakes are real
    update G
```

`.detach()` is critical. When training D, gradients must not flow back into G. Only detective improves. When training G, gradients must pass through D because G learns what D finds convincing.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="GAN training in two steps. Step 1: z goes through G to a fake image, detach cuts the gradient, D sees fake and real images and only D is updated. Step 2: D is frozen, the gradient of the loss flows back through D into G, and only G is updated."><title>GAN training in two steps. Step 1: z goes through G to a fake image, detach cuts the gradient, D sees fake and real images and only D is updated. Step 2: D is frozen, the gradient of the loss flows back through D into G, and only G is updated.</title><desc>Plain boxes are frozen in that step: D learns on detached fakes, then G learns from gradients that pass through a frozen D.</desc>
<defs><marker id="b1401c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1401c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Step 1: train D</text>
<rect class="bx" x="20" y="44" width="44" height="30" rx="4"/><text x="42" y="64" text-anchor="middle">z</text>
<path class="ln" d="M64,59 H82" marker-end="url(#b1401c)"/>
<rect class="bx" x="84" y="44" width="60" height="30" rx="4"/><text x="114" y="64" text-anchor="middle">G</text>
<path class="ln" d="M144,59 H162" marker-end="url(#b1401c)"/>
<rect class="bx" x="164" y="44" width="70" height="30" rx="4"/><text x="199" y="64" text-anchor="middle">fake</text>
<path class="ln" d="M234,59 H292" marker-end="url(#b1401c)"/>
<path class="lw" d="M258,48 L266,70"/>
<text class="s wa" x="262" y="38" text-anchor="middle">.detach()</text>
<rect class="bxo" x="164" y="92" width="70" height="30" rx="4"/><text x="199" y="112" text-anchor="middle">real</text>
<path class="ln" d="M234,107 H292" marker-end="url(#b1401c)"/>
<rect class="bxa" x="294" y="44" width="60" height="80" rx="4"/><text x="324" y="89" text-anchor="middle">D</text>
<path class="la" d="M354,84 H382" marker-end="url(#b1401c2)"/>
<rect class="bxa" x="384" y="68" width="84" height="32" rx="4"/><text class="s" x="426" y="89" text-anchor="middle">update D</text>
<text class="s m" x="164" y="146">BCE(real,1) + BCE(fake,0)</text>
<line class="gr" x1="20" y1="162" x2="460" y2="162"/>
<text class="h" x="20" y="188">Step 2: train G</text>
<text class="s m" x="300" y="198">loss = BCE(D(fake), 1)</text>
<rect class="bx" x="20" y="206" width="44" height="30" rx="4"/><text x="42" y="226" text-anchor="middle">z</text>
<path class="la" d="M64,221 H82" marker-end="url(#b1401c2)"/>
<rect class="bxa" x="84" y="206" width="60" height="30" rx="4"/><text x="114" y="226" text-anchor="middle">G</text>
<path class="la" d="M144,221 H162" marker-end="url(#b1401c2)"/>
<rect class="bxa" x="164" y="206" width="70" height="30" rx="4"/><text x="199" y="226" text-anchor="middle">fake</text>
<path class="la" d="M234,221 H292" marker-end="url(#b1401c2)"/>
<rect class="bx" x="294" y="206" width="60" height="44" rx="4"/><text x="324" y="233" text-anchor="middle">D</text>
<path class="la" d="M354,228 H382" marker-end="url(#b1401c2)"/>
<rect class="bxa" x="384" y="212" width="84" height="32" rx="4"/><text class="s" x="426" y="233" text-anchor="middle">update G</text>
<path class="la dash" d="M324,250 V268 H114 V238" marker-end="url(#b1401c2)"/>
<text class="s ac" x="130" y="290">gradient flows through D into G</text>
</svg>
<figcaption>Plain boxes are frozen in that step: D learns on detached fakes, then G learns from gradients that pass through a frozen D.</figcaption>
</figure>

Balance between networks is *everything*. If D gets too strong too fast, it rejects everything with near-100% confidence. D saturates, gradients to G vanish, G stops learning. If G gets too far ahead, D's gradients become useless too. Both networks must improve at roughly same pace. Common tricks: multiple D steps per G step, label smoothing, input noise for D. Big toolbox built from years of frustration.

Loss curves alone tell you almost nothing. They often oscillate wildly even when training is normal. Reliable monitoring means looking at generated samples or computing FID scores, which compare generated-image distribution with real-image distribution.

## Mode collapse and the dirt-pile fix

Signature GAN failure: train on diverse face dataset — men, women, ages, expressions — then inspect samples and every face is same middle-aged woman. Thousand samples. Thousand near-copies.

This is **mode collapse**. Generator finds one output that fools discriminator reliably and repeats it. Portrait-studio forger learns one fake detective misses, then mass-produces that fake instead of learning full style range.

Reason is subtle. Generator optimizes to fool D *right now*, not to cover whole data distribution. If one data mode is easier to imitate, G overuses it. D eventually adapts, G jumps to another mode, and system can cycle through modes without covering all at once. GAN objective rewards fooling discriminator, not diversity.

Big fix arrived in 2017: **Wasserstein GAN** (WGAN). Original GAN loss is closely tied to **Jensen-Shannon divergence** between real and generated distributions. Problem: when distributions do not overlap — common in high dimensions, especially early — JS divergence becomes constant. Useful gradient disappears. Generator stands on flat field.

**Wasserstein distance**, or earth mover's distance, fixes this. Think of real distribution as one dirt pile and generated distribution as another. Wasserstein distance measures minimum work — dirt times distance moved — needed to reshape one pile into other. Crucially, this distance stays smooth and meaningful even when piles do not overlap. Gradient still points generator toward real data.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Top: a real pile and a fake pile of dirt that do not overlap, separated by distance theta. Bottom: as theta grows, JS divergence stays flat so it gives no gradient, while Wasserstein distance grows with theta so it always points the generator toward the real data."><title>Top: a real pile and a fake pile of dirt that do not overlap, separated by distance theta. Bottom: as theta grows, JS divergence stays flat so it gives no gradient, while Wasserstein distance grows with theta so it always points the generator toward the real data.</title><desc>When the piles do not overlap, JS divergence is the same for every distance, but Wasserstein distance still says which way to move.</desc>
<defs><marker id="b1401d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1401d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two piles that do not overlap</text>
<line class="gr" x1="40" y1="90" x2="440" y2="90"/>
<path class="bxo" d="M80,90 Q120,30 160,90 Z"/>
<path class="bxw" d="M290,90 Q330,30 370,90 Z"/>
<text class="s ok" x="120" y="106" text-anchor="middle">real</text>
<text class="s wa" x="330" y="106" text-anchor="middle">fake</text>
<path class="la" d="M286,66 H168" marker-end="url(#b1401d2)"/>
<text class="s ac" x="227" y="58" text-anchor="middle">move dirt: θ</text>
<path class="ln" d="M60,240 H446" marker-end="url(#b1401d)"/>
<path class="ln" d="M60,240 V130" marker-end="url(#b1401d)"/>
<text class="s m" x="68" y="140">value</text>
<circle class="fw" cx="60" cy="240" r="4"/>
<path class="lw" d="M64,180 H440"/>
<text class="s wa" x="80" y="172">JS divergence: flat, no gradient</text>
<path class="la" d="M60,240 L440,142"/>
<text class="s ac" x="250" y="228">Wasserstein: grows with θ</text>
<text class="s m" x="60" y="256" text-anchor="middle">0</text>
<text class="s m" x="250" y="262" text-anchor="middle">θ: distance between piles</text>
</svg>
<figcaption>When the piles do not overlap, JS divergence is the same for every distance, but Wasserstein distance still says which way to move.</figcaption>
</figure>

WGAN replaces discriminator with **critic** that outputs score, not probability. It enforces **Lipschitz constraint** — first via weight clipping, later via gradient penalty in WGAN-GP — and uses Wasserstein distance as loss. Result: much more stable training, loss curve that tracks sample quality better, and less mode collapse because gradient signal stays informative.

Theme appears again later: smooth, informative gradients fix training problems. Same idea returns in normalizing flows and energy-based models.

## Conditional generation: steering the output

So far, models generate random outputs. Sample noise, decode or generate, get whatever model gives. Interesting, not always useful. Sometimes you want specific output: smiling woman, sketch-to-photo conversion, or chosen digit.

Standard fix across model families: feed extra information into network. In **Conditional GAN** (cGAN), concatenate label y — class label, text embedding, or input image — to generator noise input and discriminator input. G learns image generation conditioned on y. D learns whether image is realistic for category y.

Objective:

```text
min_G max_D 𝔼_x[log D(x|y)] + 𝔼_z[log(1 − D(G(z|y)|y))]
```

Same idea works for VAEs. **Conditional VAE** (CVAE) feeds label y into encoder and decoder. Encoder learns q(z|x, y), distribution over latent codes given image and label. Decoder learns p(x|z, y). Then you can fix y = "smiling" and sample different z values to get diverse smiling faces.

Applications are wide. Pix2Pix uses GAN conditioning on input image for paired image-to-image translation: sketch to photo, segmentation map to street scene, day to night. CycleGAN extends this to unpaired translation: horses to zebras, photos to paintings, no matched pairs needed. Simple extra condition opened huge application space.

Portrait studio version: vanilla GAN makes random faces. Conditional GAN takes commissions. "Bearded man in his 40s." Model produces that type.

## Normalizing flows: invertible transformations

VAEs and GANs each have annoying weakness. VAEs give tractable approximate likelihood and structured latent space, but outputs blur. GANs give sharp outputs, but no likelihood and unstable training. Question: can one model give exact likelihoods *and* high-quality samples?

Normalizing flows take different route. Start with simple distribution, usually standard normal, then warp it through series of **invertible transformations** until it matches data distribution. Because every step is invertible, you can go both directions: noise to data for generation, data to noise for density evaluation.

Math backbone is **change of variables formula**. If z has known density p_z(z) and x = f(z) where f is invertible and differentiable, then:

```text
log p_x(x) = log p_z(f⁻¹(x)) + log |det(∂f⁻¹/∂x)|
```

Hard part is second term: log-absolute-determinant of Jacobian. For transform f from ℝ^d to ℝ^d, Jacobian is d×d matrix. Naive determinant cost is O(d³). For 784-dimensional image, too expensive.

Clever engineering enters here. **Coupling layers**, from NICE (2014) and refined in **RealNVP** (2017), are transformations built for tractable Jacobian determinants. Split input into x_a and x_b. Leave x_a unchanged. Transform x_b with function conditioned on x_a.

```text
y_a = x_a                                     (unchanged)
y_b = x_b ⊙ exp(s(x_a)) + t(x_a)            (scaled and shifted)
```

Here s() and t() are neural networks that output scale and translation parameters. They can be arbitrarily complex. Coupling layer does not require them to be invertible because they operate only on conditioning half. Inverse stays easy:

```text
x_a = y_a
x_b = (y_b - t(y_a)) ⊙ exp(-s(y_a))
```

Jacobian here is *triangular*, so determinant is product of diagonal elements — sum of s(x_a) in log space. No expensive matrix operations. Stack many coupling layers, alternate which half gets transformed, and composition stays invertible. Total log-determinant is sum of per-layer log-determinants.

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="A coupling layer: x_a is copied to y_a and also feeds networks s and t; x_b is scaled by exp(s) and shifted by t to give y_b. The Jacobian has identity, zero, a lower block and a diagonal block, so it is triangular and log det is the sum of s(x_a)."><title>A coupling layer: x_a is copied to y_a and also feeds networks s and t; x_b is scaled by exp(s) and shifted by t to give y_b. The Jacobian has identity, zero, a lower block and a diagonal block, so it is triangular and log det is the sum of s(x_a).</title><desc>Half the input passes through untouched, so the Jacobian has a zero block and its log-determinant is just the sum of s(x_a).</desc>
<defs><marker id="b1401e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1401e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Coupling layer</text>
<rect class="bxa" x="20" y="40" width="80" height="32" rx="5"/><text x="60" y="61" text-anchor="middle">x_a</text>
<rect class="bx" x="20" y="140" width="80" height="32" rx="5"/><text x="60" y="161" text-anchor="middle">x_b</text>
<path class="la" d="M100,56 H378" marker-end="url(#b1401e2)"/>
<text class="s m" x="300" y="50" text-anchor="middle">unchanged</text>
<path class="la" d="M150,56 V84" marker-end="url(#b1401e2)"/>
<rect class="bxa" x="120" y="86" width="140" height="32" rx="5"/><text class="s" x="190" y="107" text-anchor="middle">s(x_a), t(x_a)</text>
<path class="la" d="M240,118 V138" marker-end="url(#b1401e2)"/>
<path class="ln" d="M100,156 H178" marker-end="url(#b1401e)"/>
<rect class="bx" x="180" y="140" width="170" height="32" rx="5"/><text x="265" y="161" text-anchor="middle">x_b⊙exp(s) + t</text>
<path class="ln" d="M350,156 H378" marker-end="url(#b1401e)"/>
<rect class="bxo" x="380" y="40" width="80" height="32" rx="5"/><text x="420" y="61" text-anchor="middle">y_a</text>
<rect class="bxo" x="380" y="140" width="80" height="32" rx="5"/><text x="420" y="161" text-anchor="middle">y_b</text>
<text class="h" x="20" y="208">Jacobian ∂y/∂x</text>
<rect class="bx" x="40" y="218" width="100" height="40"/><text x="90" y="243" text-anchor="middle">I</text>
<rect class="bxo" x="140" y="218" width="100" height="40"/><text x="190" y="243" text-anchor="middle">0</text>
<rect class="bx" x="40" y="258" width="100" height="40"/><text class="s" x="90" y="283" text-anchor="middle">∂y_b/∂x_a</text>
<rect class="bxa" x="140" y="258" width="100" height="40"/><text class="s" x="190" y="283" text-anchor="middle">diag(exp s)</text>
<text class="s" x="260" y="238">triangular: det = product</text>
<text class="s" x="260" y="254">of the diagonal</text>
<text class="s ac" x="260" y="276">log|det| = Σ s(x_a)</text>
<text class="s ok" x="260" y="296">no O(d³) work</text>
</svg>
<figcaption>Half the input passes through untouched, so the Jacobian has a zero block and its log-determinant is just the sum of s(x_a).</figcaption>
</figure>

**Glow** (Kingma and Dhariwal, 2018) added **invertible 1×1 convolutions** between coupling layers — learnable permutations mixing information across channels before each coupling step. This boosted expressiveness and produced first flow-based model with genuinely convincing face images.

Flows have real tradeoffs. Invertibility constrains architecture. No bottleneck allowed, because that breaks invertibility, so no dimensionality reduction. Models tend to be large. Sample quality improved a lot, but historically trails GANs and later diffusion models on hardest image-generation tasks. But when exact likelihoods matter — anomaly detection, density estimation, lossless compression — flows are hard to beat.

## Energy-based models: the landscape view

Previous generative models used specific architecture and specific generation mechanism: encode/decode, adversarial game, invertible transform. Energy-based models strip that down to most general formulation.

Define function Eθ(x) assigning scalar **energy** to every input x. Low energy means "looks like real data." High energy means "unlikely." Probability of x is:

```text
pθ(x) = exp(−Eθ(x)) / Zθ
```

Zθ = ∫ exp(−Eθ(x)) dx is **partition function**, normalizing constant that makes probabilities sum to 1.

Picture energy landscape. Valleys are likely data points. Peaks are unlikely ones. Faces sit in deep valleys. Random noise sits on peaks. Portrait studio headshots occupy one valley.

Big problem: Zθ requires integrating over *all possible inputs*. For 784-dimensional image, that means integral over ℝ^784. Intractable. We can evaluate *unnormalized* density exp(−E(x)) for given x, but not full probability. We know which valley is deeper, not exact probability relative to whole landscape.

**Score matching** (Hyvärinen, 2005) sidesteps this. Instead of learning density p(x), learn **score function**: gradient of log p(x) with respect to x. Score is ∇ₓ log p(x) = −∇ₓ E(x). Key point: partition function Z disappears. It is constant with respect to x, so gradient is zero. We can learn score without computing Z.

But how do you sample if you only know score? Use **Langevin dynamics**. Start from random point x₀, usually noise. Then iterate:

```text
x_(t+1) = x_t + (ε/2) ∇ₓ log p(x_t) + √ε · noise
```

Each step nudges x toward higher probability by following score, while adding random noise. Over many steps, x moves from peaks down into valleys where real data lives. Like rolling ball downhill on energy landscape, with random bumps preventing traps in shallow dips.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="A one-dimensional energy landscape with two valleys where real data lives and a peak between them. A sample starts high on the left as noise and takes small noisy Langevin steps down into a valley."><title>A one-dimensional energy landscape with two valleys where real data lives and a peak between them. A sample starts high on the left as noise and takes small noisy Langevin steps down into a valley.</title><desc>Langevin dynamics follows the score downhill in small steps, and the added noise lets the sample jiggle out of shallow dips.</desc>
<defs><marker id="b1401f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Energy landscape E(x)</text>
<text class="s ac" x="270" y="30">score = −∇ₓE(x): downhill</text>
<path class="ln" d="M30,60 C80,60 90,200 140,200 C190,200 200,90 250,90 C300,90 310,220 360,220 C410,220 420,70 460,60"/>
<path class="la dash" d="M40,50 L62,64 L66,84 L88,104 L84,126 L104,146 L98,160 L124,178 L134,188" marker-end="url(#b1401f)"/>
<circle class="fa" cx="40" cy="50" r="5"/><circle class="fa" cx="66" cy="84" r="4"/><circle class="fa" cx="84" cy="126" r="4"/><circle class="fa" cx="98" cy="160" r="4"/><circle class="fa" cx="140" cy="192" r="5"/>
<text class="s wa" x="250" y="82" text-anchor="middle">peak: unlikely</text>
<text class="s ok" x="140" y="224" text-anchor="middle">data valley</text>
<text class="s ok" x="360" y="244" text-anchor="middle">data valley</text>
<text class="s mono ac" x="20" y="258">x ← x + (ε/2)·∇log p(x) + √ε·noise</text>
</svg>
<figcaption>Langevin dynamics follows the score downhill in small steps, and the added noise lets the sample jiggle out of shallow dips.</figcaption>
</figure>

Connection to diffusion models matters. Diffusion models can be viewed as specific way to do score matching across multiple noise levels. Boundary between "EBM with Langevin sampling" and "diffusion model" is blurrier than many presentations imply. Song and Ermon's 2019 score-based generative models made this link explicit and helped start diffusion revolution.

Energy-based models are most flexible generative framework. Energy function E(x) can be any neural network, with no constraints like invertibility or encoder-decoder structure. Cost is slow iterative sampling — often hundreds or thousands of Langevin steps — and tricky training. But framework is elegant and underpins much of modern generative modeling.

## The generative model landscape

We covered five generative-model families. Side-by-side view helps. Each makes different tradeoff.

| **Model Family** | **How It Generates** | **Likelihood?** | **Sample Quality** | **Key Weakness** |
|---|---|---|---|---|
| VAE | Sample z ~ N(0,I), decode | Approximate (ELBO) | Smooth, sometimes blurry | Reconstruction-KL tension |
| GAN | Sample z, one forward pass through G | None | Sharp, realistic | Mode collapse, training instability |
| Normalizing Flow | Sample z, apply inverse transforms | Exact | Good, improving | Invertibility limits architecture |
| Energy-Based | Langevin dynamics (iterative) | Unnormalized | Varies | Slow sampling, tricky training |
| Diffusion (preview) | Iterative denoising | Approximate | Excellent | Slow (many denoising steps) |

Pattern: no free lunch. Exact likelihoods in flows cost architectural flexibility. Sharp samples in GANs cost training stability and mode coverage. Flexible architectures in EBMs cost efficient sampling. Diffusion models, next section, hit strong compromise by combining ideas from score matching and denoising autoencoders — but they still pay with slow multi-step generation.

Portrait studio analogy still works. VAE forger makes acceptable work, but slightly fuzzy. GAN forger makes photorealistic work, but can get stuck forging same face. Flow forger can tell you exact probability of any face, but needs very specific tools. Energy-based forger is most versatile, but painfully slow. Each model has its place.

## Recall
1. Why can a vanilla autoencoder not generate new faces from random latent points?
2. What does the reparameterization trick do, and why does a VAE need it?
3. What are the two terms of the ELBO, and how do they pull against each other?
4. What is mode collapse, and how does WGAN reduce it?
5. Why do coupling layers make normalizing flows practical?
6. How does score matching avoid the partition function Z?

<details><summary>Answers</summary>

1. Its latent space is unstructured: points form irregular clusters with empty gaps, so we do not know which coordinates decode to valid faces. It learned compression and reconstruction, not the face distribution.
2. It samples ε from N(0, I) and computes z = μ + σ ⊙ ε. The randomness moves outside the graph, so gradients flow through μ and σ into the encoder with standard backpropagation.
3. Reconstruction term 𝔼_q(z|x)[log p(x|z)] wants the decoder to rebuild the input well (codes far apart). KL term D_KL(q(z|x) ∥ p(z)) pulls encodings toward N(0, I) (everything near the origin). Balancing them trades fidelity against structure, which makes VAE outputs smoother and often blurrier.
4. The generator finds one output that fools the discriminator and repeats it, instead of covering all modes. WGAN uses Wasserstein (earth mover's) distance with a critic and a Lipschitz constraint, which keeps gradients informative even when distributions do not overlap.
5. They leave one half of the input unchanged and scale/shift the other half with networks conditioned on the first half. The Jacobian is triangular, so the log-determinant is just the sum of s(x_a), and the inverse is easy.
6. It learns the score ∇ₓ log p(x) = −∇ₓ E(x). Z is constant in x, so its gradient is zero and it disappears. Sampling then uses Langevin dynamics.

</details>

## Related on BackpropBytes
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [11 Retrieval, Search & Generative Models · Full syllabus](../syllabus/11-retrieval-search-generative-models.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
- [143 — prereq: 03 Math › Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
