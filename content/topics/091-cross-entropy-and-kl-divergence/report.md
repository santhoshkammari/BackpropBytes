# 091 — Cross-entropy & KL divergence

**Part:** 03 Mathematical Foundations
**Section:** Information Theory: Entropy → Cross-Entropy → KL → Mutual Information
**Status:** done
**Started:** 2026-12-21
**Method:** Read the primary sources → cross-check each fact in a second source → point notes → worked numbers → diagrams

## What we are looking at

Entropy measures how uncertain a distribution is. Cross-entropy asks a different question: how expensive is it to describe data from P when you believe Q? KL divergence is the part of that cost that exists only because Q is wrong. The identity

`H(P, Q) = H(P) + D_KL(P ‖ Q)`

ties the three together, and it is the reason `CrossEntropyLoss` trains classifiers: with the data distribution fixed, minimizing cross-entropy is exactly minimizing KL. Everything below is that one identity, its properties, and the places it runs the training loop.

---

## Deep reads

### Source 1: Shannon (1948) — A Mathematical Theory of Communication

**URL:** https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf

- **Surprise of one outcome:** `h(x) = log(1/p(x)) = −log p(x)`. It is 0 for a sure event and grows without bound as p → 0.
- **Why a log:** independent events should add their information (`h(x,y) = h(x) + h(y)` when p(x,y) = p(x)p(y)), and only the log turns a product of probabilities into a sum.
- **Entropy** is the average surprise, `H(X) = −Σ_x p(x) log p(x) = E_p[−log p]`.
- **Coding meaning:** H is the minimum expected number of binary symbols needed to encode samples, and Huffman coding reaches it within one bit. This is where the "cost" language comes from.
- Base = unit: base 2 → bits, base e → nats, base 10 → hartleys. ML uses nats because derivatives of `ln` are clean.
- [checked]

### Source 2: Kullback & Leibler (1951) — On Information and Sufficiency

**URL:** https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-1/On-Information-and-Sufficiency/10.1214/aoms/1177729694.full

- Introduces the "information for discrimination" between two distributions, `I(1:2) = Σ p1 log(p1/p2)` — what we now call KL divergence.
- **Non-negativity** is proved there: the mean information is ≥ 0, and 0 only when the two distributions agree.
- It is **additive** for independent products, which is what makes it the right measure of information.
- They use it to define sufficiency: a statistic is sufficient iff the information in the sample equals the information in the statistic.
- [checked]

### Source 3: Cover & Thomas — Elements of Information Theory (2nd ed.)

- **Gibbs' inequality:** `D(P‖Q) ≥ 0`, equality iff P = Q. One-line proof: `−D = E_P[log(q/p)] ≤ log E_P[q/p] = log 1 = 0` by Jensen, since log is concave.
- **Chain rule:** `D(p(x,y)‖q(x,y)) = D(p(x)‖q(x)) + E_{p(x)}[D(p(y|x)‖q(y|x))]`. Each conditional KL is ≥ 0, so `D(p(x,y)‖q(x,y)) ≥ D(p(x)‖q(x))` (information can't increase by marginalizing).
- **Conditioning increases KL:** `D(p(y|x)‖q(y|x))` can be anything, but on average it only adds.
- **KL is not a metric:** no symmetry, no triangle inequality. `D(P‖Q) ≠ D(Q‖P)` in general.
- **KL is invariant under invertible maps:** for a bijection f, `D(P_f‖Q_f) = D(P‖Q)`. Differential entropy is not (it gains `E[log|det J|]`); KL is the coordinate-free object.
- **Convexity:** `D(P‖Q)` is convex in the pair (P, Q), but not jointly strictly convex, and not convex in Q alone.
- [checked]

### Source 4: MacKay — Information Theory, Inference, and Learning Algorithms

**URL:** https://www.inference.org.uk/mackay/itila/

- **KL as expected wasted bits:** if you encode samples from P with an optimal code for Q, the expected length is `H(P) + D(P‖Q)`.
- **Maximum likelihood = minimum KL:** `argmin_q D(p̂‖q)` over a model class is exactly MLE, where p̂ is the empirical distribution. This is the bridge to every classifier loss.
- **Bayesian view:** the KL from prior to posterior is the information gained by the data.
- [checked]

### Source 5: PyTorch docs — CrossEntropyLoss

**URL:** https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

- `nn.CrossEntropyLoss` combines `nn.LogSoftmax` and `nn.NLLLoss` in one class: it expects **raw logits**, not probabilities.
- For a target class index `y`: `loss = −log( softmax(z)[y] ) = −z_y + log Σ_c exp(z_c)` (the stable log-sum-exp form).
- Options that change the objective: `weight` (per-class weights for imbalance), `ignore_index`, `label_smoothing`, `reduction` (`mean`, `sum`, `none`).
- Soft targets (a probability vector per example) are allowed, and then it computes `−Σ_c y_c log q_c`.
- [checked]

### Source 6: Hinton, Vinyals & Dean (2015) — Distilling the Knowledge in a Neural Network

**URL:** https://arxiv.org/abs/1503.02531

- Teacher and student both produce a distribution; the student is trained with `KL(p_teacher^T ‖ p_student^T)` at temperature T (`softmax(z/T)`).
- **Why temperature:** the teacher's low-probability classes carry the "dark knowledge" (which confusions are plausible). At T = 1 they are too small to contribute; raising T flattens the distribution and exposes them.
- **Gradient scale:** the distillation gradients shrink by 1/T², so the KL term is multiplied by T² to keep it comparable to the hard-label cross-entropy.
- [checked]

### Source 7: Kingma & Welling (2014) — Auto-Encoding Variational Bayes

**URL:** https://arxiv.org/abs/1312.6114

- `log p(x) = ELBO + D_KL(q(z|x) ‖ p(z|x))`, so maximizing the ELBO is minimizing reverse KL to the true posterior (plus the reconstruction term).
- `ELBO = E_q[log p(x|z)] − D_KL(q(z|x) ‖ p(z))`: one KL keeps the approximate posterior near the prior.
- For diagonal Gaussians both terms are closed form: `D_KL = ½ Σ (σ_i² + μ_i² − 1 − log σ_i²)` against N(0, I).
- The reparameterization trick (`z = μ + σ ⊙ ε`) makes the sample differentiable so the KL and reconstruction terms train together.
- [checked]

### Source 8: Schulman et al. (2015, 2017) — TRPO and PPO

**URLs:** https://arxiv.org/abs/1502.05477 · https://arxiv.org/abs/1707.06347

- **TRPO** maximizes a surrogate objective subject to `E_s[D_KL(π_old(·|s) ‖ π_θ(·|s))] ≤ δ`: the KL is a trust region, not the loss.
- **PPO** keeps the same leash in two practical forms: clipped importance ratios, or an explicit `β · KL(π_θ ‖ π_ref)` penalty (β is adapted to hit a target KL).
- Why KL here: the policy is a distribution, and the objective is only valid near the old policy. KL measures how far the distribution moved, in a way that parameter distance does not.
- [checked]

### Source 9: Ouyang et al. (2022) — InstructGPT

**URL:** https://arxiv.org/abs/2203.02155

- RLHF objective: `E[r(x,y)] − β · D_KL(π_θ(y|x) ‖ π_ref(y|x))`, with π_ref the SFT model.
- The KL term is a leash on the reward model: without it, the policy exploits the reward model's errors (reward hacking) and drifts into gibberish.
- Closed-form optimum of the KL-regularized objective: `π*(y|x) ∝ π_ref(y|x) exp(r(x,y)/β)`. DPO (Rafailov et al., 2023) inverts this to train directly on preferences.

### Source 10: Ho, Jain & Abbeel (2020) — Denoising Diffusion Probabilistic Models

**URL:** https://arxiv.org/abs/2006.11239

- The variational bound of the diffusion model is a sum of KLs between Gaussians: `KL(q(x_T|x_0) ‖ p(x_T)) + Σ_{t>1} KL(q(x_{t−1}|x_t,x_0) ‖ p_θ(x_{t−1}|x_t)) − log p_θ(x_0|x_1)`.
- Each Gaussian KL reduces to a weighted squared error, which is why the practical diffusion loss is just noise prediction MSE.
- [checked]

### Source 11: Goodfellow et al. (2014) — Generative Adversarial Nets

**URL:** https://arxiv.org/abs/1406.2661

- For a fixed generator, the optimal discriminator gives `V(D*, G) = −log 4 + 2 · JSD(p_data ‖ p_g)` (nats). The GAN game is thus a Jensen–Shannon minimization.
- **JSD** is `½ KL(P‖M) + ½ KL(Q‖M)` with `M = ½(P+Q)`: symmetric and bounded (≤ log 2 with base 2). Its square root is a metric (Endres & Schindelin, 2003).
- Why the GAN loss was replaced: when the supports barely overlap, JSD is saturated and its gradient is nearly zero; Wasserstein distance keeps a useful slope.

### Source 12: Gneiting & Raftery (2007) — Strictly Proper Scoring Rules

- Cross-entropy is the **log score**, a strictly proper scoring rule: `E_{y~P}[−log q(y)]` is minimized uniquely at q = P. Proof is Gibbs' inequality again: `H(P,Q) − H(P) = KL(P‖Q) ≥ 0`.
- That is the formal statement of "train on cross-entropy and you get calibrated probabilities, not just the right class".

---

## Point notes

### The three quantities

| quantity | formula | what it answers |
|---|---|---|
| entropy | `H(P) = −Σ p log p` | how many bits P needs, at best |
| cross-entropy | `H(P,Q) = −Σ p log q` | how many bits P costs if we believe Q |
| KL | `D(P‖Q) = Σ p log(p/q)` | how many of those bits are wasted |

- `H(P,Q) = H(P) + D(P‖Q)` falls straight out of `log q = log p − log(p/q)`.
- `H(P,Q)` is linear in P but not in Q; `D(P‖Q)` is convex in both jointly.
- For a one-hot P at class y: `H(P) = 0`, `H(P,Q) = D(P‖Q) = −log q_y`. The classifier case is the special case where the true distribution is a point mass.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Ideal code lengths under model Q for three weather symbols. Q gives sunny 0.9 a short code of 0.15 bits, rainy 0.08 a code of 3.64 bits, cloudy 0.02 a code of 5.64 bits. Expected lengths: entropy 1.16 bits, cross-entropy 1.40 bits, KL 0.24 bits.">
<text class="h" x="20" y="22">Ideal code length −log₂ q, per symbol</text>
<text class="s m" x="20" y="44">true P = [.7, .2, .1] · model Q = [.9, .08, .02]</text>
<text class="s" x="20" y="78">sunny · p=.7</text>
<rect class="bxo" x="110" y="63" width="8" height="20"/>
<text class="s" x="124" y="78">0.15 bit (Q is confident here)</text>
<text class="s" x="20" y="118">rainy · p=.2</text>
<rect class="bxa" x="110" y="103" width="190" height="20"/>
<text class="s" x="306" y="118">3.64 bits</text>
<text class="s" x="20" y="158">cloudy · p=.1</text>
<rect class="bxa" x="110" y="143" width="294" height="20"/>
<text class="s" x="410" y="158">5.64 bits</text>
<text class="s" x="110" y="192">H(P) = 1.16 bits · H(P,Q) = 1.40 bits</text>
<text class="s ok" x="110" y="214">KL = 0.24 bits: the wasted length</text>
<text class="s m" x="110" y="236">a symbol Q thinks is rare gets a long code</text>
</svg>
<figcaption>Q is overconfident on sunny, so that code is short, but it pays for it with very long codes on rainy and cloudy; in expectation the wrong code is longer by exactly the KL.</figcaption>
</figure>

### Cross-entropy as a loss

- **Softmax classifier:** logits `z ∈ R^C`, `q = softmax(z)`, loss `−log q_y = −z_y + logsumexp(z)`. The log-sum-exp form is numerically stable; `−log(softmax(z)[y])` can underflow to `inf` in float32 for large gaps.
- **Gradient:** `∂L/∂z = q − y` (one-hot y). It is a full distribution minus a point mass: it pushes every wrong logit down and the true one up. For a batch, average the per-example gradients.
- **Binary case:** `BCE = −[y log q + (1−y) log(1−q)]` with `q = σ(z)`; the gradient is again `q − y`. `BCEWithLogitsLoss` fuses sigmoid and BCE for stability.
- **Label smoothing:** replace y by `(1−ε)y + ε/C`. This caps confidence and changes the optimum: the model no longer drives q_y to 1, which reduces overconfidence and improves calibration (Szegedy et al., 2016).
- **Class weights:** weighting examples is still cross-entropy, just with a different P (reweighted data distribution). It changes the optimal q accordingly.
- **Temperature:** `softmax(z/T)`. T > 1 flattens (more entropy), T < 1 sharpens. Used for distillation and for calibration (Guo et al., 2017).
- **Perplexity:** `exp(H(P,Q))` in nats. A uniform model over V tokens has perplexity V; that is the "effective number of equally likely choices" reading.

### KL properties worth knowing

- `D(P‖Q) ≥ 0`, equality iff P = Q (Gibbs). Not bounded above: it is +∞ if p > 0 where q = 0.
- **Asymmetric:** `D(P‖Q) ≠ D(Q‖P)` in general. It is also not a metric: no triangle inequality.
- **Not bounded:** unlike JSD (≤ log 2 with base 2), KL can be arbitrarily large.
- **Invariant to invertible reparameterization**, unlike differential entropy.
- **Chain rule** and the marginal bound above.
- **Hessian at equality = Fisher information:** expanding `D(p_θ ‖ p_θ')` in `δ = θ' − θ` gives `½ δᵀ I(θ) δ + O(δ³)`. Hence natural gradient uses `I⁻¹`, and KL is the local metric on the space of distributions.
- **Exponential families:** for `p_θ = h exp(θᵀT − A(θ))`, `D(p_θ‖p_θ') = A(θ') − A(θ) − (θ'−θ)ᵀ∇A(θ)`, a Bregman divergence between mean parameters.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two points, P the truth at the left and Q the model at the right. An upper curved arrow from P to Q is labelled D of P given Q equals 0.168 nats. A lower curved arrow from Q to P is labelled D of Q given P equals 0.121 nats. Same pair, different numbers.">
<defs><marker id="p91r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p91r2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">KL is a direction, not a distance</text>
<rect class="bxa" x="90" y="92" width="86" height="48" rx="6"/>
<text class="h" x="133" y="121" text-anchor="middle">P</text>
<text class="s m" x="133" y="158" text-anchor="middle">truth</text>
<rect class="bxo" x="304" y="92" width="86" height="48" rx="6"/>
<text class="h" x="347" y="121" text-anchor="middle">Q</text>
<text class="s m" x="347" y="158" text-anchor="middle">model</text>
<path class="la" d="M180,96 Q240,54 300,96" marker-end="url(#p91r2a)"/>
<text class="s ac" x="240" y="66" text-anchor="middle">D_KL(P ‖ Q) = 0.168 nats</text>
<path class="lo" d="M300,136 Q240,178 180,136" marker-end="url(#p91r2b)"/>
<text class="s ok" x="240" y="196" text-anchor="middle">D_KL(Q ‖ P) = 0.121 nats</text>
<text class="s m" x="240" y="222" text-anchor="middle">same pair, different number · D_KL(P ‖ P) = 0</text>
</svg>
<figcaption>Swapping the two arguments changes the value, so KL measures how much one distribution wastes when used in place of the other, in that order.</figcaption>
</figure>

### Forward vs reverse KL

- **Forward** `D(P‖Q) = E_P[log(p/q)]`: wherever P has mass, Q must not be tiny, or the log blows up. Q is pushed to **cover** every mode of P → *mode-covering*, usually over-dispersed. MLE does this (P = empirical data).
- **Reverse** `D(Q‖P) = E_Q[log(q/p)]`: wherever Q has mass, P must not be tiny. Q is pulled onto one mode and avoids the empty space between modes → *mode-seeking*, usually under-dispersed. Variational inference does this.
- Neither is "right": it depends on whether missing a mode or being spread thin hurts more. In variational inference, reverse KL is also the computable one: the ELBO is `log p(x) − D(Q‖P)`, and it needs only q and p(z, x), which we can evaluate.

### Worked numbers (nats)

Weather: `P = [0.7, 0.2, 0.1]`, `Q = [0.9, 0.08, 0.02]`.

- `H(P) = 0.7·0.357 + 0.2·1.609 + 0.1·2.303 = 0.8018`
- `H(P,Q) = 0.7·0.1054 + 0.2·2.5257 + 0.1·3.9120 = 0.9701`
- `D(P‖Q) = 0.9701 − 0.8018 = 0.1683`, and `D(Q‖P) = 0.1207` (different, as expected).
- The same numbers in bits: H = 1.157, H(P,Q) = 1.399, KL = 0.243. (Divide nats by ln 2.)

Binary: true class probability p = 0.5, model q = 0.9. `H = ln 2 = 0.6931`, `H(p,q) = ½(−ln 0.9 − ln 0.1) = 1.2040`, `KL = 0.5108` nats = 0.737 bits. If q = 0.1 instead, the loss is the same by symmetry, but the KL direction flips: `D(p‖q) = 0.5108`, `D(q‖p) = 0.3681`.

Gaussians: `D(N(0,1) ‖ N(0,4)) = ln 2 + 1/8 − ½ = 0.3181`. The general form is `ln(σ₂/σ₁) + (σ₁² + (μ₁−μ₂)²)/(2σ₂²) − ½`.

Perplexity: a model with CE = 10.82 nats on a 50k vocabulary is exactly as confused as a uniform model over 50k tokens (`e^10.82 ≈ 50,000`).

---

## Where it shows up

- **Classification:** softmax + CE, gradient `q − y`.
- **Distillation:** `KL(teacher_T ‖ student_T) · T²`.
- **VAE:** `KL(q(z|x) ‖ p(z))` as the regularizer; the reconstruction term is a CE (Bernoulli) or Gaussian term.
- **RLHF / PPO / TRPO:** KL to a reference or old policy as the leash; the closed-form optimum is a tilted reference.
- **Diffusion:** the variational bound is a sum of Gaussian KLs, which collapse to MSE.
- **GANs:** Jensen–Shannon, a symmetric cousin of KL.
- **Variational inference / EM:** maximize ELBO = minimize `KL(q ‖ p)`; the E step minimizes it over q, the M step maximizes the expected complete-data log-likelihood.
- **Natural gradient / Fisher:** KL is the local metric, Fisher is its Hessian.
- **Mutual information / contrastive learning:** `I(X;Y) = KL(p(x,y) ‖ p(x)p(y))`; InfoNCE is a lower bound on it.
- **Model monitoring:** KL between training and serving feature distributions is a drift score (with the usual caveat that it needs both densities).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="One central box, KL of P and Q, points to three uses. Distillation: KL of teacher and student, to match soft labels. VAE: KL of the approximate posterior q of z given x and the prior p of z, keeping the posterior near the prior. RLHF: KL of the policy and the reference policy, staying near the reference.">
<defs><marker id="p91r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="160" y="14" width="160" height="40" rx="6"/>
<text class="h" x="240" y="39" text-anchor="middle">KL(P ‖ Q)</text>
<path class="ln" d="M200,54 V76 H92 V96" marker-end="url(#p91r3a)"/>
<path class="ln" d="M240,54 V96" marker-end="url(#p91r3a)"/>
<path class="ln" d="M280,54 V76 H388 V96" marker-end="url(#p91r3a)"/>
<rect class="bx" x="14" y="100" width="156" height="86" rx="6"/>
<text class="h" x="92" y="122" text-anchor="middle">Distillation</text>
<text class="s" x="92" y="142" text-anchor="middle">KL(teacher ‖ student)</text>
<text class="s m" x="92" y="162" text-anchor="middle">match the soft labels</text>
<rect class="bx" x="162" y="100" width="156" height="86" rx="6"/>
<text class="h" x="240" y="122" text-anchor="middle">VAE</text>
<text class="s" x="240" y="142" text-anchor="middle">KL(q(z|x) ‖ p(z))</text>
<text class="s m" x="240" y="162" text-anchor="middle">posterior near prior</text>
<rect class="bx" x="310" y="100" width="156" height="86" rx="6"/>
<text class="h" x="388" y="122" text-anchor="middle">RLHF / PPO</text>
<text class="s" x="388" y="142" text-anchor="middle">KL(π ‖ π_ref)</text>
<text class="s m" x="388" y="162" text-anchor="middle">stay near reference</text>
<text class="s m" x="240" y="214" text-anchor="middle">same term, three leashes: never drift far from a reference</text>
</svg>
<figcaption>Distillation, a VAE and RLHF use the same KL term for the same reason: keep one distribution close to a reference while optimizing something else.</figcaption>
</figure>

## Gotchas

- **`CrossEntropyLoss` takes logits.** Passing softmax probabilities double-applies the softmax and silently trains a worse model.
- **KL is not symmetric.** Write `D(P‖Q)` with the direction, and say which one the code computes.
- **q = 0 where p > 0 is infinite.** Clip q for the log, or the loss is `inf`/`nan`.
- **`0 · log 0 = nan` in floating point.** Mask zero-probability entries before summing `p log p` or `p log q`.
- **Cross-entropy is not bounded below by zero.** It is ≥ H(P), which is 0 only for a deterministic P.
- **Minimizing CE trains calibration too, in principle.** In practice networks are overconfident; temperature scaling fixes it without changing the argmax.

## Sources

- Shannon, *A Mathematical Theory of Communication*, Bell System Technical Journal 27, 1948.
- Kullback & Leibler, *On Information and Sufficiency*, Annals of Mathematical Statistics 22(1), 1951.
- Cover & Thomas, *Elements of Information Theory*, 2nd ed., Wiley.
- MacKay, *Information Theory, Inference, and Learning Algorithms*, Cambridge, 2003 (free PDF at inference.org.uk/mackay/itila).
- Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006 (§1.6, §4.3).
- Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531, 2015.
- Kingma & Welling, *Auto-Encoding Variational Bayes*, arXiv:1312.6114, 2014.
- Schulman et al., *Trust Region Policy Optimization*, arXiv:1502.05477, 2015; *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
- Ouyang et al., *Training language models to follow instructions with human feedback*, arXiv:2203.02155, 2022.
- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, arXiv:2006.11239, 2020.
- Goodfellow et al., *Generative Adversarial Nets*, arXiv:1406.2661, 2014.
- Gneiting & Raftery, *Strictly Proper Scoring Rules, Prediction, and Estimation*, JASA 102(477), 2007.
- Guo et al., *On Calibration of Modern Neural Networks*, arXiv:1706.04599, 2017.
- Szegedy et al., *Rethinking the Inception Architecture for Computer Vision*, arXiv:1512.00567, 2016.
- Amari, *Natural Gradient Works Efficiently in Learning*, Neural Computation 10(2), 1998.
- PyTorch documentation, `torch.nn.CrossEntropyLoss`.
