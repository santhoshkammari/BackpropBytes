# 418 — Autoencoders → VAEs

**Part:** 11 Retrieval, Search & Generative Models > Generative Model Families & Their Evaluation > Autoencoders → VAEs
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

An **autoencoder** is two networks around a narrow passage: an encoder `E_φ: R^m → R^n` and a decoder `D_θ: R^n → R^m`, trained so `D(E(x)) ≈ x`. It is a lossy codec learned from data, with no labels needed. A **variational autoencoder** (VAE) keeps that shape but changes what the code *is*: the encoder outputs the parameters of a distribution `q(z|x)` instead of one point, a prior `p(z)` is fixed in advance, and training maximizes a lower bound on `log p(x)` instead of only reconstruction.

That one change buys a sampler. You can draw `z` from the prior and decode it, something a plain autoencoder cannot do. It also costs something: the KL term that pulls codes toward the prior is exactly what makes VAE outputs smoother and often blurrier than GAN outputs.

This topic is the ancestor of the rest of the section. Diffusion models are trained as denoising autoencoders (and DDPM is, formally, a VAE with a fixed encoder); latent diffusion uses a VAE as its image compressor; the ELBO and the reparameterization trick reappear in flows, diffusion, and every latent-variable model after this one.

## The compression game

Start with the data. An MNIST digit is 28×28 = 784 numbers; a face photo is millions. But real data does not fill that space evenly. It lies near a much lower-dimensional surface: the **manifold hypothesis** (Bengio et al., *Representation Learning*, arXiv:1206.5538; Wikipedia, *Manifold hypothesis*). An autoencoder exploits this by forcing everything through `n ≪ m` numbers.

"Best compression" is meaningless without a price for errors. **Rate-distortion theory** (Shannon, *Coding theorems for a discrete source with a fidelity criterion*, 1959; Cover & Thomas, *Elements of Information Theory*) says that for a source and a distortion measure there is a function `R(D)`: the minimum number of bits per sample needed to keep distortion at or below `D`. You cannot beat it; you can only approach it. An autoencoder is a parametric attempt to sit somewhere on that plane: the bottleneck width and the noise in the code set the *rate*, the reconstruction loss sets the *distortion*.

Three anchors make the game precise:

- **Linear case.** The best linear code under squared error is PCA (Eckart & Young, 1936). A one-hidden-layer linear autoencoder with MSE loss learns exactly the PCA subspace: the encoder spans the top-k eigenvectors and the decoder learns their transpose. This was shown in the late 1980s (Bourlard & Kamp, *Auto-association by multilayer perceptrons and singular value decomposition*, 1988; Baldi & Hornik, *Neural networks and principal component analysis*, 1989) and restated in the Wikipedia *Autoencoder* article: a single-layer linear autoencoder's latent vectors "span the same subspace as the eigenvectors found in Principal component analysis".
- **Code-length case.** Minimum Description Length says the best model is the one that describes the data shortest, model included (Rissanen, 1978). An autoencoder loss is a code length in disguise: `-log p(x|z)` pays for the residual and the cost of `z` under a prior pays for the code. The VAE objective is exactly such a two-part code, and *bits-back coding* turns it into a real lossless compressor (Townsend et al., *Practical Lossless Compression with Latent Variables using Bits Back Coding*, arXiv:1901.04866).
- **Information case.** The information bottleneck asks for a representation `T` that keeps `I(T; Y)` while discarding `I(T; X)` (Tishby, Pereira & Bialek, *The information bottleneck method*, 1999). An autoencoder with no target is the unsupervised limit: keep enough about `X` to rebuild it, throw the rest away.

The game has a trap. If the code is as wide as the input, or wider, and the decoder is powerful enough, the optimal solution is the **identity**: perfect reconstruction, nothing learned (Wikipedia, *Autoencoder*). Undercompleteness is the simplest defense; noise, sparsity and a prior are the others.

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="Rate-distortion plane: rate in bits on the horizontal axis, distortion on the vertical axis, higher means worse. The R(D) curve runs from high distortion at low rate down to low distortion at high rate. A two-dimensional code sits near the top left of the curve, a twenty-dimensional code in the middle, and the identity code at the bottom right. Points below the curve are not achievable.">
<defs><marker id="r418a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Rate–distortion: pick a point</text>
<path class="ln" d="M60,220 H452" marker-end="url(#r418a1)"/>
<path class="ln" d="M60,220 V40" marker-end="url(#r418a1)"/>
<text class="s m" x="446" y="240" text-anchor="end">rate R (bits)</text>
<text class="s m" x="48" y="48" text-anchor="end">D</text>
<text class="s m" x="48" y="62" text-anchor="end">worse</text>
<path class="la" d="M76,62 C170,82 280,148 434,198"/>
<text class="s ok" x="250" y="44">achievable (above)</text>
<text class="s wa" x="200" y="196">not achievable (below)</text>
<circle class="fw" cx="110" cy="70" r="5"/>
<text class="s" x="120" y="66">2-d code: cheap, coarse</text>
<circle class="fa" cx="262" cy="146" r="5"/>
<text class="s" x="272" y="142">20-d code</text>
<circle class="fo" cx="424" cy="194" r="5"/>
<text class="s" x="414" y="184" text-anchor="end">784-d: identity</text>
<text class="s m" x="60" y="244">better rate → less distortion</text>
</svg>
<figcaption>The curve is the best possible trade-off. A bottleneck chooses a point: wider code, lower error, more bits.</figcaption>
</figure>

## Vanilla autoencoders

Formally, for data distribution `μ_ref` and reconstruction quality `d`, the loss is `L(θ, φ) = E_{x~μ_ref}[d(x, D_θ(E_φ(x)))]` (Wikipedia, *Autoencoder*). With MSE this is least squares through a bottleneck. In practice both halves are MLPs (or CNNs), trained with SGD/Adam and minibatches.

The idea is old. Early autoassociative networks appear in the 1980s (LeCun's 1987 thesis; Bourlard & Kamp, 1988), and Kramer's *autoassociative networks* applied it to nonlinear PCA in chemical engineering (Kramer, *Nonlinear principal component analysis using autoassociative neural networks*, AIChE Journal, 1991). The paper that made autoencoders mainstream in deep learning was Hinton & Salakhutdinov, *Reducing the dimensionality of data with neural networks* (Science, 2006): a deep autoencoder, pretrained greedily as stacked RBMs, compressed MNIST digits, faces and document vectors better than PCA. That is the template every "deep AE" paper still follows.

What a vanilla AE gives you:

- **Nonlinear coordinates.** Unlike PCA, it can unroll a curved manifold (the Swiss roll) instead of slicing it.
- **Features for downstream tasks.** The code is a learned representation; classifiers trained on it often beat raw inputs.
- **Reconstruction-based anomaly scores.** Train on normal data, flag inputs with high error (the *Anomaly detection* section of the book builds on this).
- **Denoising and imputation.** Feed a corrupted input, ask for the clean one.
- **Embeddings for retrieval and recommenders.** Encoder output becomes the vector you index.

What it does not give you: a density model. The AE defines a function, not a probability distribution over `x`. That gap is the next section but one.

Depth matters. Deep encoders can represent some functions with exponentially fewer units and less data than shallow ones, and empirically deep AEs compress better than shallow or linear ones (Wikipedia, *Autoencoder*, citing the Hinton & Salakhutdinov line of work). Depth in a purely linear AE adds nothing, though: a composition of linear maps is linear, so the PCA result still holds.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: a Swiss roll, a curled two-dimensional sheet in three dimensions, with a straight projection slicing across the curls. Right: the same sheet unrolled flat by a nonlinear autoencoder. A linear autoencoder is PCA and only projects; a nonlinear one can unroll.">
<defs><marker id="r418b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Linear AE = PCA: slice</text>
<text class="h" x="260" y="22">Nonlinear AE: unroll</text>
<path class="ln" d="M145,120 a45,45 0 1,1 -90,0 a34,34 0 1,1 68,0 a23,23 0 1,1 -46,0 a12,12 0 1,1 24,0"/>
<path class="lw dash" d="M20,170 H210"/>
<text class="s wa" x="24" y="190">a straight cut cannot unroll it</text>
<path class="bxo" d="M262,80 H458 V160 H262 Z"/>
<path class="gr" d="M262,100 H458 M262,120 H458 M262,140 H458"/>
<path class="la" d="M215,120 H252" marker-end="url(#r418b1)"/>
<text class="s ok" x="266" y="176">flat sheet: neighbours stay</text>
<text class="s m" x="20" y="220">A linear AE can only rotate and project.</text>
<text class="s m" x="20" y="238">A nonlinear AE can bend the map, so it can flatten the roll.</text>
</svg>
<figcaption>PCA takes a straight cut through the roll; a nonlinear autoencoder can learn the unrolling map itself.</figcaption>
</figure>

## Denoising and sparse autoencoders

Vanilla AEs are lazy. With a generous bottleneck or a strong decoder they memorize their inputs, and the code stops being useful. Two classic regularizers fix that, and both are still in use.

**Denoising autoencoder (DAE).** Corrupt the input with a random `T` (additive Gaussian noise, masking, salt-and-pepper), then ask the decoder to rebuild the *clean* original:

`min_{θ,φ} E_{x,T}[ d(x, D_θ(E_φ(T(x)))) ]`

The model cannot copy, because the target is not the input it sees. It must learn the structure of the clean data. Vincent (*A connection between score matching and denoising autoencoders*, Neural Computation, 2011) proved what this really optimizes: for Gaussian corruption, the optimal denoising reconstruction is, up to a constant, the **score** `∇_x log p(x)` of the data distribution. That connects DAEs to score matching (Hyvärinen, 2005) and directly to diffusion models (Song & Ermon, arXiv:1907.05600; Ho et al., arXiv:2006.11239), where the network learns the score of a noised distribution. Masked language modeling (BERT) is the same trick applied to tokens.

**Sparse autoencoder.** Keep the hidden layer overcomplete (more units than input), but penalize how many units fire. Ng et al. (*Sparse autoencoder*, CS294A lecture notes, 2011) use a KL penalty between the average activation `ρ̂_j` of unit `j` and a small target `ρ` (e.g. 0.05):

`KL(ρ ‖ ρ̂_j) = ρ log(ρ/ρ̂_j) + (1−ρ) log((1−ρ)/(1−ρ̂_j))`

L1 on activations is the other standard choice. The k-sparse autoencoder clamps all but the top-k activations (Makhzani & Frey, *k-Sparse Autoencoders*, 2014); winner-take-all keeps one per group. The aim is that each active unit stands for a distinct feature, so the code is easier to read and to use.

The sparse AE is **amortized sparse coding**. Sparse coding (Olshausen & Field, *Emergence of simple-cell receptive field properties by learning a sparse code for natural images*, Nature, 1996) solves, for each input, `min_a ‖x − Φa‖² + λ‖a‖₁`; the autoencoder trains a network that predicts `a` in one forward pass. That is the same amortization idea as the VAE encoder.

**Contractive autoencoder.** Rifai et al. (*Contractive auto-encoders*, ICML 2011) add `λ‖∂E(x)/∂x‖_F²` to the loss, so the representation is locally invariant to input changes. In the limit of small Gaussian noise this is the infinitesimal version of the DAE: a DAE makes reconstruction robust to finite perturbations, a CAE makes the *features* robust to infinitesimal ones (Wikipedia, *Autoencoder*).

The modern echo is loud. Sparse autoencoders are now used on language-model activations to undo **superposition** and find monosemantic features (Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models*, arXiv:2309.08600; Anthropic, *Towards Monosemanticity*, 2023). The 2011 regularizer became an interpretability instrument.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: a clean input x is corrupted to x tilde, encoded, decoded, and compared with the clean x, so the model cannot copy. Bottom: a sparse code of twelve cells with only three active, showing that an overcomplete layer can stay readable.">
<defs><marker id="r418c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Denoising: rebuild the clean input</text>
<rect class="bxo" x="20" y="40" width="70" height="34" rx="4"/>
<text class="s" x="55" y="62" text-anchor="middle">x clean</text>
<rect class="bxw" x="120" y="40" width="70" height="34" rx="4"/>
<text class="s" x="155" y="62" text-anchor="middle">T(x)</text>
<rect class="bxa" x="220" y="40" width="70" height="34" rx="4"/>
<text class="s" x="255" y="62" text-anchor="middle">encoder</text>
<rect class="bxa" x="320" y="40" width="70" height="34" rx="4"/>
<text class="s" x="355" y="62" text-anchor="middle">decoder</text>
<rect class="bx" x="410" y="40" width="50" height="34" rx="4"/>
<text class="s" x="435" y="62" text-anchor="middle">x̂</text>
<path class="ln" d="M90,57 H116" marker-end="url(#r418c1)"/>
<path class="ln" d="M190,57 H216" marker-end="url(#r418c1)"/>
<path class="ln" d="M290,57 H316" marker-end="url(#r418c1)"/>
<path class="ln" d="M390,57 H406" marker-end="url(#r418c1)"/>
<path class="lw dash" d="M435,78 V100 H55 V78" marker-end="url(#r418c1)"/>
<text class="s wa" x="245" y="116" text-anchor="middle">loss compares x̂ with clean x, never with T(x)</text>
<text class="h" x="20" y="156">Sparse: overcomplete but few active</text>
<rect class="bxa" x="20" y="172" width="24" height="30"/><rect class="bx" x="48" y="172" width="24" height="30"/><rect class="bx" x="76" y="172" width="24" height="30"/><rect class="bxa" x="104" y="172" width="24" height="30"/><rect class="bx" x="132" y="172" width="24" height="30"/><rect class="bx" x="160" y="172" width="24" height="30"/><rect class="bx" x="188" y="172" width="24" height="30"/><rect class="bxa" x="216" y="172" width="24" height="30"/><rect class="bx" x="244" y="172" width="24" height="30"/><rect class="bx" x="272" y="172" width="24" height="30"/><rect class="bx" x="300" y="172" width="24" height="30"/><rect class="bx" x="328" y="172" width="24" height="30"/>
<text class="s m" x="360" y="192">12 units, 3 on</text>
<text class="s m" x="20" y="228">penalty = KL(ρ ‖ ρ̂) or λ‖a‖₁</text>
<text class="s m" x="20" y="248">Each active unit should mean one thing.</text>
<text class="s ok" x="20" y="276">Modern use: LLM activations → monosemantic features.</text>
</svg>
<figcaption>Corruption forces the code to carry structure, not a copy; sparsity forces each unit to specialize.</figcaption>
</figure>

## The problem with autoencoder latent spaces

An autoencoder gives you `z = E(x)` for `x` on the data, and nothing at all for the rest of `R^n`. Three consequences follow.

1. **No prior, no sampler.** To generate, you would have to pick `z` from somewhere, but the AE never said which `z` are plausible. The *aggregate posterior* `q(z) = E_{p(x)}[q(z|x)]` has an arbitrary shape, and the decoder was only trained where that mass sits. Sampling from a standard normal usually lands in a hole.
2. **Holes and islands.** Nothing in the loss makes the latent space connected, smooth or isotropic. Two similar inputs can map far apart, two different ones can overlap. Interpolating between two codes can cross a dead zone that decodes to garbage. The scale is arbitrary too: any invertible linear map of `z` can be absorbed by the decoder, so coordinates have no meaning on their own.
3. **Reconstruction is not density.** An AE can reconstruct perfectly and still assign no probability to the data. It cannot tell you whether a new point is typical, and it cannot score a sample.

Regularized AEs help partially. A DAE's reconstruction behaves like a score, which implicitly defines a distribution and allows Langevin sampling. A contractive AE makes the code locally smooth. But none of them puts a *known* prior in the latent space, and that is exactly the piece a VAE adds.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Left: autoencoder codes form scattered islands with empty gaps; the origin decodes to nothing. Right: VAE codes are overlapping Gaussian blobs kept inside a dashed standard-normal circle by the KL term, so any point in the prior decodes to something plausible.">
<text class="h" x="20" y="22">Autoencoder latent</text>
<text class="h" x="260" y="22">VAE latent</text>
<path class="gr" d="M20,140 H220 M120,50 V230"/>
<path class="gr" d="M260,140 H460 M360,50 V230"/>
<circle class="fa" cx="50" cy="70" r="3"/><circle class="fa" cx="58" cy="80" r="3"/><circle class="fa" cx="64" cy="66" r="3"/><circle class="fa" cx="52" cy="86" r="3"/>
<circle class="fa" cx="180" cy="90" r="3"/><circle class="fa" cx="190" cy="98" r="3"/><circle class="fa" cx="186" cy="84" r="3"/>
<circle class="fa" cx="80" cy="195" r="3"/><circle class="fa" cx="92" cy="205" r="3"/><circle class="fa" cx="86" cy="192" r="3"/>
<circle class="fa" cx="190" cy="200" r="3"/><circle class="fa" cx="200" cy="208" r="3"/>
<circle class="bxw" cx="120" cy="140" r="7"/>
<text class="s wa" x="132" y="160">origin: garbage</text>
<text class="s m" x="20" y="252">islands with holes; no prior</text>
<circle class="ln dash" cx="360" cy="140" r="80"/>
<text class="s m" x="264" y="64">N(0, I)</text>
<ellipse class="bxa" cx="335" cy="115" rx="27" ry="19"/>
<ellipse class="bxa" cx="390" cy="110" rx="25" ry="21"/>
<ellipse class="bxa" cx="345" cy="165" rx="27" ry="19"/>
<ellipse class="bxa" cx="392" cy="160" rx="23" ry="19"/>
<circle class="fo" cx="365" cy="138" r="4"/>
<text class="s ok" x="264" y="252">overlap: all decode</text>
</svg>
<figcaption>An autoencoder only defines codes where data landed; a VAE keeps them overlapping and inside the prior.</figcaption>
</figure>

## Variational autoencoders: encoding to distributions

One change: the encoder outputs the parameters of a distribution, `q_φ(z|x)` (a diagonal Gaussian with mean `μ(x)` and log-variance `log σ²(x)`), the decoder defines a likelihood `p_θ(x|z)`, and the prior is fixed, `p(z) = N(0, I)`. Training samples `z ~ q`, decodes, and adjusts both networks. Generation samples `z` from the prior and decodes.

**The ELBO.** The data likelihood `log p_θ(x) = log ∫ p_θ(x|z) p(z) dz` is intractable. For *any* distribution `q(z|x)`:

`log p(x) = E_q[log(p(x,z)/q(z|x))] + KL(q(z|x) ‖ p(z|x))`

The second term is a KL divergence, so it is at least zero. The first term is therefore a lower bound on the log-likelihood, the **Evidence Lower BOund**:

`ELBO = E_{q(z|x)}[log p_θ(x|z)] − KL(q_φ(z|x) ‖ p(z))`

The first term is the reconstruction term (negative cross-entropy for Bernoulli pixels, or MSE up to a constant for a fixed-variance Gaussian). The second pulls each encoding distribution toward the prior.

For a Gaussian `q` and a standard normal prior, the KL is exact and cheap:

`KL = −½ Σ_j (1 + log σ_j² − μ_j² − σ_j²)`

No sampling is needed for that half of the loss. This is the formula every VAE implementation writes in one line.

The two terms pull against each other. Reconstruction wants different inputs far apart, with small noise. KL wants everything at the origin with unit variance. The equilibrium is overlapping blobs that tile the prior, which is why VAE samples interpolate smoothly and why they are often blurrier than GAN samples: the decoder has to cover the whole prior, and the KL smoothing costs sharpness. **β-VAE** (Higgins et al., ICLR 2017; preprint arXiv:1606.05579) multiplies the KL by `β > 1` to push toward disentangled factors, at the cost of reconstruction. `β < 1` moves the other way.

**Amortized inference.** Instead of optimizing a separate `q` for every data point, the encoder is one shared network that predicts `q`'s parameters from `x` (Kingma & Welling, *Auto-Encoding Variational Bayes*, arXiv:1312.6114; Rezende, Mohamed & Wierstra, arXiv:1401.4082; the idea of amortization is named in Gershman & Goodman, *Amortized inference in probabilistic reasoning*, 2014). At test time, inference is one forward pass. That is why the "autoencoder" picture fits: the encoder is a learned inference network and the decoder is a learned generative model.

**The bound is loose.** `log p(x) − ELBO = KL(q(z|x) ‖ p(z|x))`. Better approximate posteriors tighten it: normalizing flows (Rezende & Mohamed, arXiv:1505.05770), importance weighting (IWAE; Burda et al., arXiv:1509.00519), hierarchical latents (Ladder VAE, arXiv:1602.02282; NVAE, arXiv:2007.03898). A tighter bound is nice but does not guarantee better samples: likelihood and sample quality are largely independent criteria for high-dimensional data (Theis et al., *A note on the evaluation of generative models*, arXiv:1511.01844).

**Posterior collapse.** If the decoder is very expressive (an autoregressive language model, say), the model can ignore `z` entirely: `q(z|x)` converges to the prior, KL goes to 0, and the decoder becomes a plain model of `x`. This was observed in text VAEs (Bowman et al., *Generating Sentences from a Continuous Space*, arXiv:1511.06349) and diagnosed cleanly by Alemi et al. (*Fixing a Broken ELBO*, arXiv:1711.00464): many models share the same ELBO but sit at different points of the rate-distortion curve, carrying very different amounts of information in `z`. Practical fixes: KL warm-up (Sønderby et al. found it crucial), free bits, word dropout, a weaker decoder, β tuning, or discrete latents (VQ-VAE, arXiv:1711.00937).

**The family tree.**

- **IWAE** (Burda et al., 2016): with `k` samples, bound `log p(x) ≥ E[log (1/k) Σ_i p(x,z_i)/q(z_i|x)]`, tighter than the VAE's.
- **β-VAE** and **β-TCVAE** (Higgins et al. 2017; Chen et al., *Isolating Sources of Disentanglement in VAEs*, arXiv:1802.04942): decompose the KL into index-code MI, total correlation and dimension-wise KL, then weight the total correlation.
- **AAE / WAE / InfoVAE** (Makhzani et al., arXiv:1511.05644; Tolstikhin et al., arXiv:1711.01558; Zhao et al., arXiv:1706.02262): replace the per-sample KL with a divergence between the *aggregate* posterior and the prior (adversarial, MMD or Wasserstein).
- **VQ-VAE** (van den Oord et al., arXiv:1711.00937) and **VQ-VAE-2** (Razavi et al., arXiv:1906.00446): discrete codes with a learned prior; avoids posterior collapse.
- **Hierarchical / richer priors**: Ladder VAE, NVAE (2.91 bits/dim on CIFAR-10), VampPrior (arXiv:1705.07120).
- **Deterministic cousins**: an autoencoder with noise injected before the decoder has much of the VAE's regularization; a deterministic AE plus ex-post density estimation can generate too (Ghosh et al., arXiv:1903.12436).

## The reparameterization trick

The ELBO contains an expectation over `q_φ(z|x)`, and the parameters `φ` are inside the distribution. Gradients with respect to the decoder `θ` can go inside the expectation trivially. Gradients with respect to `φ` cannot:

`∇_φ E_{q_φ}[f(z)] = ∫ ∇_φ q_φ(z) f(z) dz ≠ E[∇_φ f(z)]`

The **score-function** (REINFORCE) estimator rewrites `∇q = q ∇log q`:

`∇_φ E[f] = E_{q_φ}[∇_φ log q_φ(z) · f(z)]`

It is unbiased but high variance (Williams, *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, 1992).

The **reparameterization trick** removes the parameter from the sampling step. Write the sample as a deterministic function of `φ` and a fixed noise:

`z = g_φ(ε),  ε ~ p(ε)`  (no `φ` in `p`)

Then, by the law of the unconscious statistician, `E_{q_φ}[f(z)] = E_{p(ε)}[f(g_φ(ε))]`, and

`∇_φ E = E_{p(ε)}[ ∇_z f(g_φ(ε)) · ∇_φ g_φ(ε) ]`

The gradient now flows through `g` like through any other differentiable path. For a diagonal Gaussian: `z = μ_φ + σ_φ ⊙ ε`, with `σ = exp(½ log σ²)` and `ε ~ N(0, I)`. For a full covariance: `z = μ + L ε`, `Σ = L Lᵀ` (Cholesky). For an exponential: `z = −log(u)/λ`. For discrete variables: Gumbel-softmax / Concrete (Jang et al., arXiv:1611.01144; Maddison et al., arXiv:1611.00712).

Why it is valid: the randomness is pushed into `ε`, which carries no parameters; `φ` only shapes a deterministic map. This is the **pathwise derivative** estimator from operations research (Glasserman, *Monte Carlo Methods in Financial Engineering*, 2004), also called stochastic backpropagation (Rezende et al., 2014).

Variance is the payoff. The pathwise estimator uses `∇_z f`, which knows how the objective changes with `z`; REINFORCE only uses the value `f(z)`, so its gradient wanders with the noise. The price is that `g` must be differentiable and `q` must be reparameterizable. **Local reparameterization** (Kingma, Salimans & Welling, arXiv:1506.02557) goes one step further, moving noise from weights to activations so variance falls with minibatch size.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Reparameterization graph: x goes into the encoder, which outputs mu and log sigma squared. Sigma is the exponential of half the log variance. Epsilon is drawn from a standard normal outside the parameter graph. z equals mu plus sigma times epsilon, and the decoder rebuilds x hat. Gradients flow back along the highlighted path through mu and sigma, not through epsilon.">
<defs><marker id="r418e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r418e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Reparameterize: move the randomness out</text>
<text class="s mono" x="60" y="48" text-anchor="middle">x</text>
<path class="la" d="M60,54 V68" marker-end="url(#r418e1)"/>
<rect class="bxa" x="20" y="70" width="80" height="34" rx="4"/>
<text class="s" x="60" y="92" text-anchor="middle">encoder</text>
<path class="la" d="M100,80 L140,58" marker-end="url(#r418e1)"/>
<path class="la" d="M100,94 L140,110" marker-end="url(#r418e1)"/>
<rect class="bxa" x="142" y="40" width="130" height="30" rx="4"/>
<text class="s mono" x="207" y="60" text-anchor="middle">μ = [0.7, −0.3]</text>
<rect class="bxa" x="142" y="96" width="130" height="30" rx="4"/>
<text class="s mono" x="207" y="116" text-anchor="middle">log σ² = [−1, −0.8]</text>
<path class="la" d="M207,126 V152" marker-end="url(#r418e1)"/>
<text class="s m" x="218" y="145">exp(½ ·)</text>
<rect class="bxa" x="142" y="154" width="130" height="30" rx="4"/>
<text class="s mono" x="207" y="174" text-anchor="middle">σ = [0.61, 0.67]</text>
<rect class="bx" x="20" y="210" width="120" height="32" rx="4"/>
<text class="s mono" x="80" y="231" text-anchor="middle">ε ~ N(0, I)</text>
<text class="s m" x="20" y="260">no parameters:</text>
<text class="s m" x="20" y="276">no gradient needed</text>
<path class="ln dash" d="M140,226 H360 V196" marker-end="url(#r418e2)"/>
<path class="la" d="M272,66 H320 V166" marker-end="url(#r418e1)"/>
<path class="la" d="M272,170 H320" marker-end="url(#r418e1)"/>
<rect class="bxo" x="322" y="150" width="120" height="34" rx="4"/>
<text class="s mono" x="382" y="172" text-anchor="middle">z = μ + σ⊙ε</text>
<path class="la" d="M382,184 V220" marker-end="url(#r418e1)"/>
<rect class="bxa" x="322" y="222" width="120" height="32" rx="4"/>
<text class="s" x="382" y="243" text-anchor="middle">decoder → x̂</text>
<text class="s ac" x="20" y="304">highlighted: the gradient path back to the encoder</text>
</svg>
<figcaption>Randomness enters only through ε, so z is a differentiable function of μ and σ and the gradient reaches the encoder.</figcaption>
</figure>

## Lineage and where it shows up

- **1980s–90s:** autoassociative networks (LeCun 1987; Bourlard & Kamp 1988; Kramer 1991), Helmholtz machines and wake-sleep (Dayan et al., 1995; Hinton et al., 1995).
- **2006:** greedy layerwise pretraining makes deep autoencoders practical (Hinton & Salakhutdinov, Science).
- **2013–14:** VAE and stochastic backpropagation (Kingma & Welling; Rezende et al.), amortized variational inference.
- **2015–18:** β-VAE, IWAE, AAE, WAE, VQ-VAE, normalizing flows, NVAE.
- **2019–22:** latent diffusion and VQGAN use autoencoders as the perceptual compressor in front of a generative model (Rombach et al., arXiv:2112.10752; Esser et al., arXiv:2012.09841).
- **2023–:** sparse autoencoders for interpretability of LLM activations.

Two connections are worth keeping:

**Diffusion is a deep VAE.** DDPM is a hierarchical latent-variable model with a fixed Gaussian encoder (the forward noising process) and a learned reverse decoder; its training objective is an ELBO (Ho et al., arXiv:2006.11239; Sohl-Dickstein et al., arXiv:1503.03585). The reparameterization trick is what lets you sample the noisy state `x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε` in one shot.

**Latent diffusion is the compression game again.** A VAE compresses a 512×512×3 image (786,432 values) to 64×64×4 (16,384 values), 48× fewer, then diffusion runs in that latent space and a frozen decoder brings the result back (Rombach et al., 2022). The VAE here is not the generative model; it is the codec that makes the generative model cheap.

## Evaluation and practical notes

- **Likelihood:** report the ELBO, or the tighter IWAE bound, in nats or bits/dim. VAEs are among the few generative models with a usable likelihood bound.
- **Sample quality:** FID (Heusel et al., arXiv:1706.08500), precision/recall (Kynkäänniemi et al., arXiv:1904.06991), Inception score (Salimans et al., arXiv:1606.03498). They measure different things; report more than one.
- **Reconstruction:** MSE, SSIM or a perceptual loss. A rate-distortion curve (reconstruction error vs KL bits) says more than a single number.
- **Collapse:** count active units, look at per-dimension KL, and estimate `I(x; z)`. If most dimensions have KL near 0, the model is ignoring them.
- **Training tips:** output `log σ²` and clamp it; warm up the KL term (Sønderby et al.); free bits; tune β; learn the decoder variance or fix it deliberately; use BCE for pixels normalized to [0,1] or a Gaussian likelihood with learned variance.

## Recall

1. Why can you not sample from a vanilla autoencoder's latent space?
2. Write the ELBO in its two-term form and say what each term does.
3. Why does the KL term have a closed form for a Gaussian encoder and a standard normal prior?
4. What changes about the gradient when you reparameterize?
5. Why are VAE samples often blurrier than GAN samples?
6. What is posterior collapse, and one way to detect it?
7. What is the connection between a denoising autoencoder and score matching?

<details><summary>Answers</summary>

1. The AE learned a mapping, not a distribution: no prior says which codes are plausible, and the decoder was only trained where data mapped. Random codes land in holes and decode to garbage.
2. `ELBO = E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))`. The first term rewards good reconstruction; the second keeps the encoder near the prior so the latent space is samplable and smooth.
3. Both distributions are Gaussian, so the KL between `N(μ, σ²)` and `N(0, 1)` is `−½ Σ(1 + log σ² − μ² − σ²)`, an exact expression in the encoder's outputs.
4. The sample becomes `z = μ + σ⊙ε` with `ε` parameter-free, so the gradient of `φ` passes through `μ` and `σ` (pathwise derivative) instead of through the score `∇ log q` (REINFORCE). Same expectation, usually much lower variance.
5. The KL term forces the decoder to cover the whole prior, and the Gaussian likelihood averages over uncertainty; the result is a smooth, mean-seeking output. GANs optimize sharpness directly, with no likelihood term.
6. The decoder ignores `z`: `q(z|x)` matches the prior, the KL per dimension goes to zero and the model becomes a plain autoencoder/decoder. Detect it by counting active units or per-dimension KL.
7. For Gaussian corruption, the optimal denoising function is proportional to the score `∇_x log p(x)` of the data distribution (Vincent, 2011), which is the quantity diffusion models learn.

</details>

## Sources

- Kingma & Welling, *Auto-Encoding Variational Bayes*, arXiv:1312.6114 (ICLR 2014).
- Rezende, Mohamed & Wierstra, *Stochastic Backpropagation and Approximate Inference in Deep Generative Models*, arXiv:1401.4082 (ICML 2014).
- Doersch, *Tutorial on Variational Autoencoders*, arXiv:1606.05908.
- Kingma & Welling, *An Introduction to Variational Autoencoders*, arXiv:1906.02691.
- Bengio, Courville & Vincent, *Representation Learning: A Review and New Perspectives*, arXiv:1206.5538.
- Burda, Grosse & Salakhutdinov, *Importance Weighted Autoencoders*, arXiv:1509.00519.
- Alemi et al., *Fixing a Broken ELBO*, arXiv:1711.00464.
- Chen et al., *Isolating Sources of Disentanglement in Variational Autoencoders*, arXiv:1802.04942.
- Higgins et al., *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework*, ICLR 2017 (preprint arXiv:1606.05579); Burgess et al., *Understanding disentangling in β-VAE*, arXiv:1804.03599.
- Bowman et al., *Generating Sentences from a Continuous Space*, arXiv:1511.06349.
- van den Oord, Vinyals & Kavukcuoglu, *Neural Discrete Representation Learning*, arXiv:1711.00937; Razavi, van den Oord & Vinyals, *Generating Diverse High-Fidelity Images with VQ-VAE-2*, arXiv:1906.00446.
- Vahdat & Kautz, *NVAE: A Deep Hierarchical Variational Autoencoder*, arXiv:2007.03898; Sønderby et al., *Ladder Variational Autoencoders*, arXiv:1602.02282; Tomczak & Welling, *VAE with a VampPrior*, arXiv:1705.07120.
- Tolstikhin et al., *Wasserstein Auto-Encoders*, arXiv:1711.01558; Makhzani et al., *Adversarial Autoencoders*, arXiv:1511.05644; Zhao, Song & Ermon, *InfoVAE*, arXiv:1706.02262.
- Rezende & Mohamed, *Variational Inference with Normalizing Flows*, arXiv:1505.05770.
- Jang, Gu & Poole, *Categorical Reparameterization with Gumbel-Softmax*, arXiv:1611.01144; Maddison, Mnih & Teh, *The Concrete Distribution*, arXiv:1611.00712.
- Kingma, Salimans & Welling, *Variational Dropout and the Local Reparameterization Trick*, arXiv:1506.02557.
- Williams, *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, Machine Learning 8, 1992.
- Vincent, *A connection between score matching and denoising autoencoders*, Neural Computation 23(7), 2011; Vincent et al., *Extracting and composing robust features with denoising autoencoders*, ICML 2008.
- Ng et al., *Sparse autoencoder*, CS294A lecture notes, Stanford, 2011; Olshausen & Field, *Emergence of simple-cell receptive field properties by learning a sparse code for natural images*, Nature 381, 1996.
- Rifai et al., *Contractive Auto-Encoders*, ICML 2011; Makhzani & Frey, *k-Sparse Autoencoders*, 2014.
- Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models*, arXiv:2309.08600.
- Hinton & Salakhutdinov, *Reducing the dimensionality of data with neural networks*, Science 313, 2006; Kramer, AIChE Journal 37, 1991; Bourlard & Kamp, Biological Cybernetics 59, 1988; Baldi & Hornik, Neural Networks 2, 1989.
- Eckart & Young, *The approximation of one matrix by another of lower rank*, Psychometrika 1, 1936; Rissanen, *Modeling by shortest data description*, Automatica 14, 1978.
- Shannon, *Coding theorems for a discrete source with a fidelity criterion*, 1959; Cover & Thomas, *Elements of Information Theory*, Wiley.
- Tishby, Pereira & Bialek, *The information bottleneck method*, 1999.
- Townsend, Bird & Barber, *Practical Lossless Compression with Latent Variables using Bits Back Coding*, arXiv:1901.04866.
- Balle, Laparra & Simoncelli, *End-to-end Optimized Image Compression*, arXiv:1611.01704.
- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, arXiv:2006.11239; Sohl-Dickstein et al., *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*, arXiv:1503.03585.
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, arXiv:2112.10752; Esser et al., *Taming Transformers for High-Resolution Image Synthesis*, arXiv:2012.09841.
- Heusel et al., *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*, arXiv:1706.08500; Kynkäänniemi et al., *Improved Precision and Recall Metric for Assessing Generative Models*, arXiv:1904.06991; Salimans et al., *Improved Techniques for Training GANs*, arXiv:1606.03498; Theis, van den Oord & Bethge, *A note on the evaluation of generative models*, arXiv:1511.01844.
- Locatello et al., *Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations*, arXiv:1811.12359.
- Roberts, Engel & Raffel, *A Hierarchical Latent Vector Model for Learning Long-Term Structure in Music*, arXiv:1803.05428; Jin, Barzilay & Jaakkola, *Junction Tree Variational Autoencoder for Molecular Graph Generation*, arXiv:1802.04364; Liang et al., *Variational Autoencoders for Collaborative Filtering*, arXiv:1802.05814.
- Wikipedia articles consulted for definitions: *Autoencoder*, *Variational autoencoder*, *Reparameterization trick*, *Evidence lower bound*, *Rate–distortion theory*, *Information bottleneck method*, *Minimum description length*, *Manifold hypothesis*, *Principal component analysis*.
