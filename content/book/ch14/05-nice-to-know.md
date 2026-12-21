# Nice to Know

## Idea
Short tour of generative ideas beyond GANs, VAEs and diffusion. You do not need to build them today, but you should know what they are when they show up in papers and interviews.

## Picture
```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Nice to know; Neural style transfer: content + Gram style loss; Deepfakes and detection; Adversarial examples and purification; Score matching + Langevin dynamics; ...
  A["Nice to know"] --> B["Neural style transfer: content + Gram style loss"]
  A --> C["Deepfakes and detection"]
  A --> D["Adversarial examples and purification"]
  A --> E["Score matching + Langevin dynamics"]
  E --> F["Poisson flow: electric field lines"]
  E --> G["Neural ODEs and continuous flows"]
  A --> H["Discrete diffusion for text: masking"]
  A --> I["Autoregressive images: PixelCNN, VQ-VAE, VQGAN"]
  A --> J["Creative tools ecosystem"]
```

Generative models go beyond GANs, VAEs, and diffusion. Bigger constellation: paint photographs in Van Gogh style, generate images one pixel at time, model data as electric fields. No need to implement them today. When they show up in papers, interviews, and rabbit holes, you know what they are and why they matter.

## Neural Style Transfer

First time I saw photo rendered in style of *Starry Night*, I assumed elaborate Photoshop filter. Wrong. Gatys et al. (2015) showed deceptively clever trick. No generative model. Uses *pre-trained* image classifier. Surprise part.

Setup: take content image (city skyline photo) and style image (Van Gogh painting). Goal: new image keeps city structure but looks like Van Gogh painted it. Two goals: preserve *what* image contains, transform *how* it looks.

Insight: CNN like VGG-19 already separates these concerns across layers. Early layers capture textures and patterns — brushstrokes, color palettes, repeating motifs. Deep layers capture high-level structure — "building here, sky there." Style transfer exploits separation.

Process: optimize image from scratch (random noise or content-image copy) to minimize two losses. **Content loss** measures difference between generated image's deep-layer activations and content image's — keeps buildings, skyline, layout. **Style loss** measures difference in texture statistics between generated image and style image. Those statistics come from **Gram matrix** — matrix recording how much every pair of feature channels correlates across image. If Van Gogh painting has swirling blue-yellow textures, Gram matrix captures correlation pattern, and style loss pushes generated image toward same correlations.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="A feature map of shape C by H by W is reshaped to F with shape C by HW. Multiplying F by its transpose gives the Gram matrix G of shape C by C. Entry i, j says how much channels i and j fire together; positions are summed out, so G keeps texture, not layout."><title>A feature map of shape C by H by W is reshaped to F with shape C by HW. Multiplying F by its transpose gives the Gram matrix G of shape C by C. Entry i, j says how much channels i and j fire together; positions are summed out, so G keeps texture, not layout.</title><desc>The Gram matrix multiplies channel activations across all positions, so it records which features co-occur but not where.</desc>
<defs><marker id="b1405a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="32" y="48" width="50" height="50"/><rect class="bx" x="26" y="54" width="50" height="50"/><rect class="bx" x="20" y="60" width="50" height="50"/>
<text class="s mono" x="50" y="130" text-anchor="middle">C×H×W</text>
<path class="ln" d="M88,80 H112" marker-end="url(#b1405a)"/>
<rect class="bxa" x="116" y="60" width="120" height="40"/><text x="176" y="85" text-anchor="middle">F</text>
<text class="s mono" x="176" y="118" text-anchor="middle">C × HW</text>
<text class="l" x="249" y="86" text-anchor="middle">·</text>
<rect class="bxa" x="262" y="30" width="40" height="120"/><text x="282" y="95" text-anchor="middle">Fᵀ</text>
<text class="s mono" x="282" y="168" text-anchor="middle">HW × C</text>
<text class="l" x="320" y="86" text-anchor="middle">=</text>
<rect class="bxo" x="338" y="60" width="40" height="40"/><text x="358" y="85" text-anchor="middle">G</text>
<text class="s mono" x="358" y="118" text-anchor="middle">C × C</text>
<text class="s" x="20" y="194">G[i, j]: how much channels i and j fire together</text>
<text class="s ok" x="20" y="212">positions are summed out → texture, not layout</text>
</svg>
<figcaption>The Gram matrix multiplies channel activations across all positions, so it records which features co-occur but not where.</figcaption>
</figure>

Total loss: α × content\_loss + β × style\_loss. Raise β, get wild painterly effects. Raise α, photo stays almost unchanged. Balance point makes art.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Neural style transfer: the content image, the generated image and the style image all pass through a frozen VGG-19. Deep-layer features of content and generated images give the content loss; Gram matrices of early-layer features of generated and style images give the style loss. The total alpha times content loss plus beta times style loss is minimised by changing the generated image's pixels."><title>Neural style transfer: the content image, the generated image and the style image all pass through a frozen VGG-19. Deep-layer features of content and generated images give the content loss; Gram matrices of early-layer features of generated and style images give the style loss. The total alpha times content loss plus beta times style loss is minimised by changing the generated image's pixels.</title><desc>Deep features pin down what is in the picture; Gram matrices of early features pin down how it is painted.</desc>
<defs><marker id="b1405b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1405b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="34" width="110" height="44" rx="5"/><text class="s" x="75" y="52" text-anchor="middle">content</text><text class="s m" x="75" y="69" text-anchor="middle">city photo</text>
<rect class="bxa" x="20" y="118" width="110" height="44" rx="5"/><text class="s" x="75" y="136" text-anchor="middle">generated</text><text class="s ac" x="75" y="153" text-anchor="middle">pixels learn</text>
<rect class="bx" x="20" y="202" width="110" height="44" rx="5"/><text class="s" x="75" y="220" text-anchor="middle">style</text><text class="s m" x="75" y="237" text-anchor="middle">Van Gogh</text>
<path class="ln" d="M130,56 H148" marker-end="url(#b1405b)"/><path class="ln" d="M130,140 H148" marker-end="url(#b1405b)"/><path class="ln" d="M130,224 H148" marker-end="url(#b1405b)"/>
<rect class="bx" x="150" y="30" width="90" height="220" rx="5"/><text x="195" y="136" text-anchor="middle">VGG-19</text><text class="s m" x="195" y="154" text-anchor="middle">frozen</text>
<path class="ln" d="M240,56 H328" marker-end="url(#b1405b)"/>
<text class="s m" x="284" y="48" text-anchor="middle">deep</text>
<rect class="bx" x="330" y="36" width="140" height="40" rx="5"/><text x="400" y="61" text-anchor="middle">content loss</text>
<path class="ln" d="M240,224 H328" marker-end="url(#b1405b)"/>
<text class="s m" x="284" y="216" text-anchor="middle">early, Gram</text>
<rect class="bx" x="330" y="204" width="140" height="40" rx="5"/><text x="400" y="229" text-anchor="middle">style loss</text>
<path class="la" d="M400,76 V114" marker-end="url(#b1405b2)"/><path class="la" d="M400,204 V166" marker-end="url(#b1405b2)"/>
<rect class="bxa" x="330" y="116" width="140" height="48" rx="5"/><text x="400" y="136" text-anchor="middle">total loss</text><text class="s mono ac" x="400" y="154" text-anchor="middle">α·Lc + β·Ls</text>
<text class="s ac" x="20" y="266">gradient descent changes the generated pixels</text>
</svg>
<figcaption>Deep features pin down what is in the picture; Gram matrices of early features pin down how it is painted.</figcaption>
</figure>

Original approach was slow — minutes per image, because gradient descent runs on *pixels* themselves. Johnson et al. (2016) fixed this with **fast style transfer**: train feedforward network to produce stylized image in one forward pass. Once trained for particular style, it runs in real time. Most phone style-transfer apps work this way.

Key limitation: style transfer works well for textures and color palettes, but struggles with *structural* style. It can make photo look painted, but not like Picasso cubist rearrangement of face. Gram matrix captures statistical texture patterns, not spatial rearrangements. Problem is harder. Limitation helped motivate more powerful generative approaches.

## Deepfakes and Detection

Deepfakes happen when generative models meet human faces with malicious — or at least mischievous — intent. Term started with specific Reddit user who used autoencoders to swap faces in videos. Now catch-all for AI-generated face manipulation.

Core face-swapping technique is straightforward. Train two autoencoders that share encoder but use different decoders — one for face A, one for face B. Shared encoder learns common "face representation" space. At inference time, feed face A through shared encoder, then decode with face B's decoder. Result: face A's expressions and pose, face B's identity. Blending is imperfect, so post-processing handles color correction, edge smoothing, and alignment.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Training: face A goes through a shared encoder and decoder A back to face A; face B goes through the same encoder and decoder B back to face B. Swap: face A goes through the shared encoder and decoder B, giving A's pose and expression with B's identity."><title>Training: face A goes through a shared encoder and decoder A back to face A; face B goes through the same encoder and decoder B back to face B. Swap: face A goes through the shared encoder and decoder B, giving A's pose and expression with B's identity.</title><desc>One shared encoder learns a common face code; decoding A's code with B's decoder puts B's face on A's movements.</desc>
<defs><marker id="b1405c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1405c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Train</text>
<rect class="bx" x="20" y="40" width="80" height="32" rx="5"/><text x="60" y="61" text-anchor="middle">face A</text>
<rect class="bx" x="20" y="104" width="80" height="32" rx="5"/><text x="60" y="125" text-anchor="middle">face B</text>
<path class="ln" d="M100,56 H128" marker-end="url(#b1405c)"/><path class="ln" d="M100,120 H128" marker-end="url(#b1405c)"/>
<rect class="bxa" x="130" y="40" width="90" height="96" rx="5"/><text x="175" y="84" text-anchor="middle">shared</text><text x="175" y="102" text-anchor="middle">encoder</text>
<path class="ln" d="M220,56 H258" marker-end="url(#b1405c)"/><path class="ln" d="M220,120 H258" marker-end="url(#b1405c)"/>
<rect class="bx" x="260" y="40" width="100" height="32" rx="5"/><text x="310" y="61" text-anchor="middle">decoder A</text>
<rect class="bx" x="260" y="104" width="100" height="32" rx="5"/><text x="310" y="125" text-anchor="middle">decoder B</text>
<path class="ln" d="M360,56 H388" marker-end="url(#b1405c)"/><path class="ln" d="M360,120 H388" marker-end="url(#b1405c)"/>
<rect class="bx" x="390" y="40" width="70" height="32" rx="5"/><text x="425" y="61" text-anchor="middle">face A</text>
<rect class="bx" x="390" y="104" width="70" height="32" rx="5"/><text x="425" y="125" text-anchor="middle">face B</text>
<line class="gr" x1="20" y1="162" x2="460" y2="162"/>
<text class="h" x="20" y="190">Swap</text>
<rect class="bx" x="20" y="204" width="80" height="32" rx="5"/><text x="60" y="225" text-anchor="middle">face A</text>
<path class="la" d="M100,220 H128" marker-end="url(#b1405c2)"/>
<rect class="bxa" x="130" y="204" width="90" height="32" rx="5"/><text x="175" y="225" text-anchor="middle">encoder</text>
<path class="la" d="M220,220 H258" marker-end="url(#b1405c2)"/>
<rect class="bxw" x="260" y="204" width="100" height="32" rx="5"/><text x="310" y="225" text-anchor="middle">decoder B</text>
<path class="la" d="M360,220 H388" marker-end="url(#b1405c2)"/>
<rect class="bxo" x="390" y="204" width="70" height="32" rx="5"/><text x="425" y="225" text-anchor="middle">swap</text>
<text class="s ok" x="460" y="258" text-anchor="end">A's pose and expression</text>
<text class="s ok" x="460" y="276" text-anchor="end">B's identity</text>
</svg>
<figcaption>One shared encoder learns a common face code; decoding A's code with B's decoder puts B's face on A's movements.</figcaption>
</figure>

GAN-based deepfakes pushed further. Models like StyleGAN generate fully synthetic faces or interpolate between real identities with unnerving smoothness. Realism got so good humans could not reliably distinguish real from synthetic. Then detection arms race started.

**Deepfake detection** is its own subfield. Hard problem. Main approaches: CNN- and Transformer-based detectors trained on real/fake media to spot pixel-level artifacts — compression inconsistencies, unnatural skin textures, weird eye reflections. Temporal analysis checks frame-to-frame inconsistencies: overly regular blinking, head movement-body mismatch, jittery facial landmarks. Biological signal analysis looks for subtle skin-color changes from blood flow (photoplethysmography). Real faces pulse with heartbeat. Synthetic faces do not. Audio-visual mismatch detectors compare lip movements and spoken words, catching cases where face and voice came from different models.

Uncomfortable truth: detection plays catch-up. Each new generation model leaves fewer artifacts, and detectors trained on one generation often fail on newer ones. Field is shifting toward provenance-based solutions — cryptographic watermarks embedded at capture time — instead of post hoc forgery detection. Long-run winner still unclear.

## Adversarial Examples for Generative Models

Most adversarial-example discussion targets classifiers — tiny invisible perturbations turn panda into "gibbon." Generative models have adversarial vulnerabilities too, maybe more concerning because outputs are things people see and trust.

Concept transfers directly. For classifier, adversarial example makes wrong label. For generative model, adversarial example is input — or latent-space manipulation, or conditioning-signal perturbation — that produces wildly wrong or harmful output. Example: text-to-image system where carefully optimized prompt embedding — numerical vector, not natural-language prompt — yields image far from what human expects.

With diffusion models, researchers showed imperceptible perturbations to initial noise can steer generation toward specific target images. Model thinks it is doing normal denoising, but chosen starting point funnels it toward predetermined destination. Like rigged marble run — marble follows physics each step, track sends it where you want.

Defensive angle exists too. **Adversarial purification** flips script — use diffusion denoising to *remove* adversarial perturbations before passing images to classifier. Idea: denoising destroys crafted perturbation while preserving real content. Works surprisingly well. Signal: denoising process implicitly knows what "natural" looks like and pushes images back toward data manifold.

Open question: why some adversarial attacks transfer between generative models and some do not. Transferability remains active, unsettled area.

## Score Matching and Langevin Dynamics

If you worked through diffusion section, you already met score matching without naming it. Here math underneath diffusion shows up.

Core generative-modeling problem: learn probability distribution p(x) from data. Trouble: computing p(x) needs normalizing constant — integral of unnormalized density over all possible x so probabilities sum to one. For high-dimensional data like images, integral is intractable. Cannot compute it.

**Score matching** (Hyvärinen, 2005) sidesteps this by learning **score function** — ∇ₓ log p(x), gradient of log-density with respect to data. Key insight: taking gradient of log p(x) removes normalizing constant. Constant's gradient is zero. So neural network s\_θ(x) can approximate ∇ₓ log p(x) without ever computing p(x) itself.

Once you have score function, you can sample with **Langevin dynamics** — iterative process starting from random noise and walking toward high-probability regions by following score. Each step nudges sample toward higher log-probability plus small random perturbation for diversity. Like marble rolling downhill on negative-log-probability landscape, with little jiggling so it does not stick in nearest valley.

Song and Ermon (2019) made this practical by training score networks at multiple noise levels — whole family, one per noise scale. Start with heavily corrupted data, then progressively denoise using right score function at each level. Sounds like diffusion because it is. Denoising score matching and DDPM (Ho et al., 2020) turned out mathematically equivalent — different starting points, same destination.

Bridge: energy-based models define energy function. Score is gradient of negative energy. Score matching learns gradient. Langevin dynamics uses it for sampling. Diffusion models do this across multiple noise scales. One story, different angles.

## Poisson Flow Generative Models

Most generative models borrow math from probability theory or thermodynamics. Poisson Flow Generative Models (PFGM), introduced in 2022, borrow from *electrostatics*. Idea makes you wonder why nobody tried it sooner.

Analogy: every training data point is tiny electric charge on flat surface. Charges create electric field above surface. Drop test particle from far away and let it follow field lines; it moves toward regions where charges are dense — high data density. That is generative process. Start from random noise, follow field, reach realistic sample.

Formally, PFGM embeds data in (d+1)-dimensional space and solves **Poisson equation** — core electrostatics equation — to compute vector field guiding generation. Neural network learns vector field, and generation integrates along it from random starting point on spherical shell down to data hyperplane.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="PFGM: training points sit as charges on a flat data plane. Starting points lie on a large half-sphere above it. Electric field lines run from the sphere down to where the charges are dense, and generation follows them."><title>PFGM: training points sit as charges on a flat data plane. Starting points lie on a large half-sphere above it. Electric field lines run from the sphere down to where the charges are dense, and generation follows them.</title><desc>Generation drops a point from a far sphere and lets it ride the field lines down to where training data is dense.</desc>
<defs><marker id="b1405d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="24">(d+1)-D space</text>
<text class="s" x="300" y="24">start: on a big sphere</text>
<text class="s ac" x="330" y="42">follow the field</text>
<path class="ln dash" d="M50,214 A190,190 0 0 1 430,214"/>
<path class="ln" d="M30,214 H450"/>
<path class="la" d="M75.5,119 Q120,170 158,206" marker-end="url(#b1405d)"/>
<path class="la" d="M145,49.5 Q160,140 170,206" marker-end="url(#b1405d)"/>
<path class="la" d="M240,24 Q270,120 298,206" marker-end="url(#b1405d)"/>
<path class="la" d="M335,49.5 Q320,140 312,206" marker-end="url(#b1405d)"/>
<path class="la" d="M404.5,119 Q360,170 324,206" marker-end="url(#b1405d)"/>
<circle class="fa" cx="75.5" cy="119" r="4"/><circle class="fa" cx="145" cy="49.5" r="4"/><circle class="fa" cx="240" cy="24" r="4"/><circle class="fa" cx="335" cy="49.5" r="4"/><circle class="fa" cx="404.5" cy="119" r="4"/>
<circle class="fo" cx="160" cy="214" r="4"/><circle class="fo" cx="172" cy="214" r="4"/><circle class="fo" cx="184" cy="214" r="4"/><circle class="fo" cx="300" cy="214" r="4"/><circle class="fo" cx="312" cy="214" r="4"/><circle class="fo" cx="324" cy="214" r="4"/>
<text class="s ok" x="20" y="238">data plane: charges = training points</text>
</svg>
<figcaption>Generation drops a point from a far sphere and lets it ride the field lines down to where training data is dense.</figcaption>
</figure>

Practical appeal: PFGM can reach high-quality samples with fewer integration steps than vanilla diffusion, because field lines give more direct path from noise to data than diffusion's stochastic back-and-forth. Theoretical appeal: different math lens on same problem. Things hard in diffusion frame may be natural in Poisson frame, and vice versa.

Approach is still young. I have not seen large-scale production deployment yet. But physics-inspired framing is elegant enough to keep on radar. Marble analogy from score matching still works — now hill is shaped by Coulomb's law instead of thermodynamic noise.

## Neural ODEs for Generation

In standard neural network, each layer is discrete step: transform hidden state, pass forward. Neural ODEs (Chen et al., 2018) replace step sequence with *continuous* transformation described by ordinary differential equation. Instead of h₁ = f(h₀), h₂ = f(h₁), ..., define dh/dt = f(h(t), t, θ) and let numerical ODE solver evolve hidden state from time 0 to time T. Network depth becomes continuous — no layers, just smooth trajectory through state space.

For generation, this becomes **Continuous Normalizing Flows (CNFs)**. Traditional normalizing flows need each layer invertible and must compute Jacobian determinant at each step — expensive and architecture-constraining. CNFs avoid this. ODE-defined transformation is automatically invertible if you run ODE backward, and log-density change over time depends only on Jacobian *trace*, not full determinant. Trace is much cheaper and loosens architecture constraints.

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="Left: a normal network moves the hidden state in discrete jumps, h1 = f(h0), h2 = f(h1). Right: a neural ODE moves it along a smooth path dh/dt = f(h(t), t, theta) from t = 0 to t = T, and a solver evaluates f at chosen points. For generation the density change needs only the trace of the Jacobian."><title>Left: a normal network moves the hidden state in discrete jumps, h1 = f(h0), h2 = f(h1). Right: a neural ODE moves it along a smooth path dh/dt = f(h(t), t, theta) from t = 0 to t = T, and a solver evaluates f at chosen points. For generation the density change needs only the trace of the Jacobian.</title><desc>A neural ODE replaces the stack of jumps with one smooth path that a solver follows; dots mark where it evaluates f.</desc>
<text class="h" x="20" y="24">Layers: jumps</text>
<path class="ln" d="M20,180 H220 M20,180 V40"/>
<path class="la" d="M40,166 L90,128 L140,108 L190,60"/>
<circle class="fa" cx="40" cy="166" r="4"/><circle class="fa" cx="90" cy="128" r="4"/><circle class="fa" cx="140" cy="108" r="4"/><circle class="fa" cx="190" cy="60" r="4"/>
<text class="s" x="50" y="174">h₀</text><text class="s" x="94" y="146">h₁</text><text class="s" x="144" y="126">h₂</text><text class="s" x="196" y="78">h₃</text>
<text class="s m" x="120" y="196" text-anchor="middle">layer</text>
<line class="gr" x1="240" y1="10" x2="240" y2="200"/>
<text class="h" x="260" y="24">Neural ODE: smooth</text>
<path class="ln" d="M260,180 H460 M260,180 V40"/>
<path class="lo" d="M280,166 C330,150 380,120 440,60"/>
<circle class="fo" cx="280" cy="166" r="4"/><circle class="fo" cx="318" cy="153" r="3"/><circle class="fo" cx="352" cy="137" r="3"/><circle class="fo" cx="382" cy="119" r="3"/><circle class="fo" cx="410" cy="94" r="3"/><circle class="fo" cx="440" cy="60" r="4"/>
<text class="s m" x="280" y="196" text-anchor="middle">t = 0</text>
<text class="s m" x="440" y="196" text-anchor="middle">t = T</text>
<text class="s mono" x="20" y="216">h₁ = f(h₀), h₂ = f(h₁) …</text>
<text class="s mono" x="260" y="216">dh/dt = f(h(t), t, θ)</text>
<text class="s ok" x="20" y="238">CNF: density change needs trace(∂f/∂h), not det</text>
</svg>
<figcaption>A neural ODE replaces the stack of jumps with one smooth path that a solver follows; dots mark where it evaluates f.</figcaption>
</figure>

Trade-off: ODE solvers add computational cost, and function-evaluation count depends on trajectory complexity. Simple transformations are fast; complex ones need many solver steps. Memory story is better — adjoint method gives gradients with constant memory regardless of solver-step count, because intermediate states need not be stored.

Neural ODEs connect beautifully to score-based models. Song et al. (2021) showed diffusion can be written as stochastic differential equation (SDE), and reverse process — generation — can be cast as either SDE or probability flow ODE. ODE version produces same samples as SDE version but without stochastic noise, swapping randomness for deterministic trajectory. That probability flow ODE is continuous normalizing flow. Ideas converge.

## Discrete Diffusion for Text

One nagging issue: diffusion adds Gaussian noise, then learns reversal. That makes sense for continuous data like images — pixel values are real numbers, and small noise keeps them real. Text is different. Words are discrete. You cannot add little noise to word "cat" and land between "cat" and "car." No "between" in discrete space.

**Discrete diffusion models** solve this by replacing Gaussian noise with discrete corruption processes. Instead of adding noise, they *mask* or *randomly substitute* tokens. Forward process gradually replaces more tokens with [MASK] or random vocabulary tokens, and reverse process learns to reconstruct original tokens from corrupted sequence.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Discrete diffusion on the sentence the cat sat on the mat: going down, more tokens are replaced by MASK until all are masked; going up, the model predicts masked tokens back, in any order."><title>Discrete diffusion on the sentence the cat sat on the mat: going down, more tokens are replaced by MASK until all are masked; going up, the model predicts masked tokens back, in any order.</title><desc>Masking plays the role of Gaussian noise; the reverse model fills tokens back in, not only left to right.</desc>
<defs><marker id="b1405e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1405e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="45">t=0</text>
<rect class="bxo" x="80" y="26" width="50" height="30" rx="4"/><text class="s mono" x="105" y="45" text-anchor="middle">the</text>
<rect class="bxo" x="136" y="26" width="50" height="30" rx="4"/><text class="s mono" x="161" y="45" text-anchor="middle">cat</text>
<rect class="bxo" x="192" y="26" width="50" height="30" rx="4"/><text class="s mono" x="217" y="45" text-anchor="middle">sat</text>
<rect class="bxo" x="248" y="26" width="50" height="30" rx="4"/><text class="s mono" x="273" y="45" text-anchor="middle">on</text>
<rect class="bxo" x="304" y="26" width="50" height="30" rx="4"/><text class="s mono" x="329" y="45" text-anchor="middle">the</text>
<rect class="bxo" x="360" y="26" width="50" height="30" rx="4"/><text class="s mono" x="385" y="45" text-anchor="middle">mat</text>
<text class="s m" x="20" y="85">t=1</text>
<rect class="bx" x="80" y="66" width="50" height="30" rx="4"/><text class="s mono" x="105" y="85" text-anchor="middle">the</text>
<rect class="bxw" x="136" y="66" width="50" height="30" rx="4"/><text class="s mono" x="161" y="85" text-anchor="middle">[M]</text>
<rect class="bx" x="192" y="66" width="50" height="30" rx="4"/><text class="s mono" x="217" y="85" text-anchor="middle">sat</text>
<rect class="bx" x="248" y="66" width="50" height="30" rx="4"/><text class="s mono" x="273" y="85" text-anchor="middle">on</text>
<rect class="bxw" x="304" y="66" width="50" height="30" rx="4"/><text class="s mono" x="329" y="85" text-anchor="middle">[M]</text>
<rect class="bx" x="360" y="66" width="50" height="30" rx="4"/><text class="s mono" x="385" y="85" text-anchor="middle">mat</text>
<text class="s m" x="20" y="125">t=2</text>
<rect class="bxw" x="80" y="106" width="50" height="30" rx="4"/><text class="s mono" x="105" y="125" text-anchor="middle">[M]</text>
<rect class="bxw" x="136" y="106" width="50" height="30" rx="4"/><text class="s mono" x="161" y="125" text-anchor="middle">[M]</text>
<rect class="bx" x="192" y="106" width="50" height="30" rx="4"/><text class="s mono" x="217" y="125" text-anchor="middle">sat</text>
<rect class="bxw" x="248" y="106" width="50" height="30" rx="4"/><text class="s mono" x="273" y="125" text-anchor="middle">[M]</text>
<rect class="bxw" x="304" y="106" width="50" height="30" rx="4"/><text class="s mono" x="329" y="125" text-anchor="middle">[M]</text>
<rect class="bx" x="360" y="106" width="50" height="30" rx="4"/><text class="s mono" x="385" y="125" text-anchor="middle">mat</text>
<text class="s m" x="20" y="165">t=T</text>
<rect class="bxw" x="80" y="146" width="50" height="30" rx="4"/><text class="s mono" x="105" y="165" text-anchor="middle">[M]</text>
<rect class="bxw" x="136" y="146" width="50" height="30" rx="4"/><text class="s mono" x="161" y="165" text-anchor="middle">[M]</text>
<rect class="bxw" x="192" y="146" width="50" height="30" rx="4"/><text class="s mono" x="217" y="165" text-anchor="middle">[M]</text>
<rect class="bxw" x="248" y="146" width="50" height="30" rx="4"/><text class="s mono" x="273" y="165" text-anchor="middle">[M]</text>
<rect class="bxw" x="304" y="146" width="50" height="30" rx="4"/><text class="s mono" x="329" y="165" text-anchor="middle">[M]</text>
<rect class="bxw" x="360" y="146" width="50" height="30" rx="4"/><text class="s mono" x="385" y="165" text-anchor="middle">[M]</text>
<path class="lw" d="M430,28 V172" marker-end="url(#b1405e)"/>
<path class="la" d="M456,174 V30" marker-end="url(#b1405e2)"/>
<text class="s wa" x="20" y="208">down: mask more tokens (forward)</text>
<text class="s ac" x="20" y="228">up: predict masked tokens, any order</text>
</svg>
<figcaption>Masking plays the role of Gaussian noise; the reverse model fills tokens back in, not only left to right.</figcaption>
</figure>

Sounds like BERT masked language modeling because it is — but with principled probabilistic footing. **D3PM** (Discrete Denoising Diffusion Probabilistic Models) formalized this in 2021, defining discrete transition matrices that play same role as Gaussian noise schedule in continuous diffusion. **MDLM** (Masked Diffusion Language Models, 2024) simplified framework sharply. Training loss becomes weighted mixture of masked-language-modeling losses at different corruption levels. Weighting comes from diffusion math, but training loop looks familiar.

Practical result: MDLM reaches perplexity competitive with autoregressive language models — first for diffusion-based text generation. It also gets capability autoregressive models lack: fill tokens in any order, not only left-to-right. Useful for text infilling, constrained generation, and editing, where middle changes but beginning and end stay fixed.

Limitation: text generation from scratch still usually needs many denoising steps (10–1000), while autoregressive models generate each token in one step. Semi-autoregressive variants help — generate a few tokens in parallel, then refine — but speed gap remains. For most practical text generation, autoregressive models still win on throughput. Discrete diffusion still opens doors autoregressive models cannot.

## Autoregressive Image Models: PixelCNN to VQGAN

Before diffusion took over, another image-generation lineage asked simple question: what if images were generated like text — one piece at time, each piece conditioned on everything before it?

**PixelCNN** (van den Oord et al., 2016) took this literally. It models probability of each pixel conditioned on all earlier pixels, using masked convolutions to preserve causality — prediction for pixel (i, j) can see only pixels above and left. Model scans image like book: left to right, top to bottom. At each position it predicts color distribution, samples, then moves on.

Results were sharp and diverse — no mode collapse. Generation speed was brutal. For 256×256 image with 3 color channels, you need about 200,000 sequential predictions. Each depends on previous ones, so no parallelization. Training was parallel via teacher forcing. Generation was painfully serial.

**VQ-VAE** (van den Oord et al., 2017) changed game with one trick: do not model pixels directly. Train autoencoder with discrete bottleneck — **codebook** of learned vectors. Encoder maps image patches to nearest codebook entry, producing grid of discrete codes much smaller than original image. Decoder reconstructs image from codes. Then train autoregressive model like PixelCNN over *codes*, not pixels. Code grid might be 32×32 instead of 256×256 — 64× fewer sequential predictions.

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Left, PixelCNN: pixels are predicted one at a time in raster order; the current pixel sees only pixels above and to the left; a 256 by 256 by 3 image needs about 200,000 steps. Right, VQ-VAE: an encoder maps each patch to the nearest codebook entry, giving a 32 by 32 grid of codes, 1,024 steps, 64 times fewer, and VQGAN adds a GAN loss and a Transformer prior."><title>Left, PixelCNN: pixels are predicted one at a time in raster order; the current pixel sees only pixels above and to the left; a 256 by 256 by 3 image needs about 200,000 steps. Right, VQ-VAE: an encoder maps each patch to the nearest codebook entry, giving a 32 by 32 grid of codes, 1,024 steps, 64 times fewer, and VQGAN adds a GAN loss and a Transformer prior.</title><desc>PixelCNN predicts every pixel in turn; VQ-VAE first turns the image into a small grid of code ids and predicts those instead.</desc>
<defs><marker id="b1405f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="28">PixelCNN</text>
<rect class="bxo" x="20" y="44" width="132" height="44"/>
<rect class="bxo" x="20" y="88" width="66" height="22"/>
<rect class="bxa" x="86" y="88" width="22" height="22"/>
<rect class="bx" x="108" y="88" width="44" height="22"/>
<rect class="bx" x="20" y="110" width="132" height="66"/>
<path class="gr" d="M42,44 V176 M64,44 V176 M86,44 V176 M108,44 V176 M130,44 V176 M20,66 H152 M20,88 H152 M20,110 H152 M20,132 H152 M20,154 H152"/>
<text class="s ac" x="160" y="104">now</text>
<text class="s m" x="20" y="200">seen: above and left</text>
<text class="s wa" x="20" y="220">256×256×3 ≈ 200,000 steps</text>
<text class="s m" x="20" y="240">one at a time, serial</text>
<line class="gr" x1="252" y1="10" x2="252" y2="246"/>
<text class="h" x="270" y="28">VQ-VAE / VQGAN</text>
<rect class="bx" x="270" y="50" width="60" height="60" rx="4"/><text class="s" x="300" y="85" text-anchor="middle">image</text>
<path class="ln" d="M330,80 H356" marker-end="url(#b1405f)"/>
<rect class="bxa" x="360" y="50" width="96" height="96"/>
<path class="gr" d="M384,50 V146 M408,50 V146 M432,50 V146 M360,74 H456 M360,98 H456 M360,122 H456"/>
<text class="s mono" x="372" y="67" text-anchor="middle">12</text><text class="s mono" x="396" y="67" text-anchor="middle">7</text><text class="s mono" x="420" y="67" text-anchor="middle">33</text><text class="s mono" x="444" y="67" text-anchor="middle">7</text>
<text class="s mono" x="372" y="91" text-anchor="middle">5</text><text class="s mono" x="396" y="91" text-anchor="middle">12</text><text class="s mono" x="420" y="91" text-anchor="middle">40</text><text class="s mono" x="444" y="91" text-anchor="middle">2</text>
<text class="s mono" x="372" y="115" text-anchor="middle">9</text><text class="s mono" x="396" y="115" text-anchor="middle">9</text><text class="s mono" x="420" y="115" text-anchor="middle">18</text><text class="s mono" x="444" y="115" text-anchor="middle">33</text>
<text class="s mono" x="372" y="139" text-anchor="middle">1</text><text class="s mono" x="396" y="139" text-anchor="middle">5</text><text class="s mono" x="420" y="139" text-anchor="middle">5</text><text class="s mono" x="444" y="139" text-anchor="middle">21</text>
<text class="s m" x="270" y="166">patch → codebook id</text>
<text class="s m" x="270" y="184">grid 32×32 (drawn 4×4)</text>
<text class="s ok" x="270" y="206">1,024 steps: 64× fewer</text>
<text class="s ac" x="270" y="226">VQGAN: + GAN loss,</text>
<text class="s ac" x="270" y="244">Transformer prior</text>
</svg>
<figcaption>PixelCNN predicts every pixel in turn; VQ-VAE first turns the image into a small grid of code ids and predicts those instead.</figcaption>
</figure>

**VQGAN** (Esser et al., 2021) pushed further by adding adversarial training to autoencoder. GAN loss forces decoder to make texture-realistic images, not blurry reconstructions. Codebook learns richer entries. Autoregressive prior also upgrades from PixelCNN to Transformer, which handles long-range dependencies across code grid better. This powered DALL·E 1 — tokenize images into visual "words," then generate those words with Transformer, treating image generation as sequence modeling.

Evolution is clean: PixelCNN proved autoregressive image generation works but is slow. VQ-VAE compressed problem into smaller discrete space. VQGAN made that space high-fidelity with adversarial training and paired it with Transformers. Diffusion later beat these on raw image quality, but VQ-VAE/VQGAN tokenization survived — many multimodal models still encode images as discrete tokens living in same "language" as text.

## The Creative AI Tools Ecosystem

Everything in this chapter — GANs, VAEs, diffusion models, autoregressive generation — has converged into fast-moving ecosystem of creative tools reshaping how people make things. Knowing landscape matters, not because you must use every tool, but because generative-model interviews increasingly end with "...and how is this used in practice?"

For **image generation**, major players are **Midjourney** (high aesthetic quality, stylized outputs), **DALL·E** (OpenAI, integrated with ChatGPT), and **Stable Diffusion** (open-source backbone of open ecosystem). Stable Diffusion's open weights spawned fine-tuned models, LoRA adapters, ControlNet conditioning, and community-driven work on Civitai and Hugging Face. Distinction matters: Midjourney and DALL·E are walled gardens; Stable Diffusion is infrastructure you can run, modify, and build on.

For **video generation**, **Runway** (Gen-2, Gen-4) leads with creative professionals, offering AI video generation, inpainting, and motion editing. **Pika** and **Sora** (OpenAI) are newer entrants pushing toward longer, more coherent video generation. Architectures vary — diffusion in pixel space, diffusion in latent space, autoregressive methods — but user experience converges on "describe what you want, get video."

For **audio and music**, **Suno** and **Udio** generate full songs from text descriptions. Most use two-stage architecture: compress audio into discrete tokens with neural codec like Meta's EnCodec, then generate tokens with language model or diffusion model. **ElevenLabs** leads voice synthesis — voice cloning, emotionally expressive speech, real-time dubbing across languages.

Emerging pattern is **multimodal pipeline**: sketch concept in Midjourney, animate it in Runway, add voiceover with ElevenLabs, score it with Suno. Work that once needed studio, team, and months can now be prototyped by one person in one afternoon. Not hyperbole. Actual workflow for solo creators and small studios today.

Most interesting part of ecosystem is not any single tool. Gap between "understands generative models" and "ships creative products with them" has nearly vanished. Five years ago, using GAN meant writing training loops. Today models are infrastructure. Value shifted to knowing *which* model to use, *how* to control it, and *when* outputs need human judgment. Different expertise. Industry is hiring for that.

## Recall
1. In neural style transfer, what do the content loss and the style loss each compare?
2. How does the classic face-swap deepfake use two autoencoders?
3. What is adversarial purification?
4. How do continuous normalizing flows avoid the full Jacobian determinant?
5. How does discrete diffusion corrupt text, and what can MDLM do that autoregressive models cannot?
6. What problem did VQ-VAE solve for PixelCNN-style image generation?

<details><summary>Answers</summary>

1. Content loss compares deep-layer activations of the generated image and the content image (keeps layout). Style loss compares texture statistics from Gram matrices of the generated image and the style image.
2. Two autoencoders share one encoder but have different decoders (face A, face B). Feed face A through the shared encoder and decode with face B's decoder: face A's expression and pose, face B's identity.
3. Using diffusion denoising to remove adversarial perturbations before images reach a classifier. Denoising destroys the crafted perturbation but keeps real content.
4. The log-density change over time depends only on the Jacobian trace, not the full determinant, and the ODE is invertible by running it backward.
5. It masks or randomly substitutes tokens instead of adding Gaussian noise. MDLM can fill tokens in any order, not only left to right, which helps infilling and editing.
6. Generation was too slow (about 200,000 sequential predictions for a 256×256 RGB image). VQ-VAE maps patches to a small grid of discrete codebook codes (for example 32×32), so the autoregressive model has about 64× fewer steps.

</details>

## Related on BackpropBytes
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [11 Retrieval, Search & Generative Models · Full syllabus](../syllabus/11-retrieval-search-generative-models.html)
- [07 Computer Vision](../parts/07-computer-vision.html)
- [08 NLP & Applications](../parts/08-nlp-applications.html)
- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
