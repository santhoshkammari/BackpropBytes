# Part 11 cheat sheet: Retrieval, Search & Generative Models

One page for the whole part: formulas, code idioms, numbers to remember, and the mistakes that bite. Print A4, double-sided.

## 1. Retrieval, vector search & RAG

**Two pipelines.** Offline: load → chunk → embed → index (with metadata). Online: rewrite / HyDE / step-back → hybrid retrieve → rerank → prompt → answer → evaluate.

**Chunking**

- 512 tokens with 50 overlap is the classic default; older embedders cap at 512, newer ones at 8192.
- Small chunks retrieve precisely but lose context; large chunks keep context but dilute the embedding. Parent-child: embed the small chunk, send its parent to the LLM.
- Fixed size is fast but can cut an instruction in half; recursive splits on paragraphs → sentences → words; semantic splits when adjacent-sentence similarity drops.

**Hybrid + rerank**

- BM25 catches exact terms (IDs, "PL-7"); dense catches paraphrase. Fuse with reciprocal rank fusion, `k = 60`:

```text
RRF(d) = Σ over lists L: 1 / (60 + rank_L(d))
```

- Retrieve 20–50 candidates with the bi-encoder, rerank with a cross-encoder, keep 5. A reranker costs 50–100 ms and is usually the cheapest accuracy win.
- ColBERT late interaction keeps one vector per token and scores with MaxSim:

```text
Score(Q, D) = Σ over query tokens qi:
              max over doc tokens dj (qi · dj)
```

**ANN indexes**

- LSH → IVF (partition, probe `nprobe`) → PQ (compress vectors) → IVF-PQ → HNSW (graph) → DiskANN (SSD-resident, billion scale).
- The knob triangle is recall ↔ latency ↔ memory. HNSW finds a neighbour 95%+ as good as exact in a fraction of the time.
- Filter metadata *first* (date, section, tag) to raise precision; then search.

**Evaluate RAG**

- RAGAS: faithfulness (answer grounded in context), answer relevance, context precision (retrieved noise), context recall (missing evidence).
- Diagnosis: high faithfulness + low context recall = retrieval is missing documents; low faithfulness + high context recall = the LLM is ignoring good context.
- Retrieval-only: Recall@k, MRR, nDCG.
- Long context is not a free replacement: "lost in the middle" drops recall 20–30%, cost is linear (1M tokens ≈ 1000× the cost of 5 chunks of 200), and first token can take 10–30 s. Retrieve, then use a moderate window.

**Mistakes:** debug retrieval before generation (about 80% of bad answers are retrieval); wrong chunks served confidently; multi-hop questions need several retrievals; do not fine-tune embeddings before measuring (check MTEB first).

## 2. Reinforcement learning

**The MDP.** States `S`, actions `A`, transition `P(s'|s,a)`, reward `R`, discount `γ`. Markov means the future depends on the present state, not the path that reached it. Return:

```text
G_t = r_t + γ r_{t+1} + γ² r_{t+2} + …
γ = 0 myopic; 0.95–0.999 typical
V^π(s) = E_π[G_t | s]
Q^π(s,a) = E_π[G_t | s,a]
A(s,a) = Q(s,a) − V(s)
```

**Bellman equations** (the recursive engine of every RL algorithm):

```text
V^π(s) = Σ_a π(a|s) Σ_s' P(s'|s,a)
         · [ R(s,a,s') + γ V^π(s') ]
V*(s) = max_a Σ_s' P(s'|s,a)
        · [ R(s,a,s') + γ V*(s') ]
Q*(s,a) = Σ_s' P(s'|s,a)
          · [ R(s,a,s') + γ max_a' Q*(s',a') ]
```

**Tabular updates**

- Monte Carlo: average the returns seen from a state; high variance, no bootstrapping.
- TD(0): `V(s) ← V(s) + α [ r + γ V(s') − V(s) ]`; the bracket is the TD error.
- Q-learning (off-policy): target `r + γ max_a' Q(s',a')`.
- SARSA (on-policy): target `r + γ Q(s',a')` for the action actually taken. On cliff-walking Q-learning learns the risky optimal path; SARSA learns the safe one.

**Policy gradients and PPO**

```text
∇_θ J(θ) = E_π[ ∇_θ log π(a|s;θ) · Q^π(s,a) ]
r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)
L(θ) = E[ min( r_t A_t,
              clip(r_t, 1−ε, 1+ε) A_t ) ]   ε = 0.1–0.2
δ_t = r_t + γ V(s_{t+1}) − V(s_t)
GAE: A_t = δ_t + γλ δ_{t+1} + γ²λ² δ_{t+2} + …
```

- Baseline `V(s)` centres the return into an advantage; actor-critic learns both heads.
- PPO defaults: `γ = 0.99`, `λ = 0.95`, clip `0.2`, 3–10 epochs per rollout, entropy `0.01`, value coefficient `0.5`, gradient clip `0.5`.

**RLHF:** SFT → reward model on human preference pairs → PPO against the reward with a KL penalty to the SFT policy. The KL term is what stops reward hacking; `kl_coef` is a critical knob. DPO skips the reward model and fits preferences directly.

**Mistakes:** discounting matters (without it the return can diverge); too much exploitation gets stuck; sparse rewards need shaping or curiosity; simulation misses friction, latency and sensor noise (domain randomisation and system identification help); RL is hyperparameter-sensitive and hard to reproduce. Always report seeds.

## 3. Generative model families

**VAE.** Encode a distribution, not a point; sample with the reparameterisation trick.

```text
z = μ + σ ⊙ ε,  ε ~ N(0, I)
ELBO = E_q(z|x)[ log p(x|z) ]
       − D_KL( q(z|x) ‖ p(z) )
D_KL = −½ Σ_j ( 1 + log σ_j² − μ_j² − σ_j² )
       for Gaussian q and N(0,I) prior
```

Reconstruction pulls codes apart; KL pulls them to the origin. β > 1 gives more disentangling and blurrier samples.

**GAN.** Two networks, one minimax game:

```text
min_G max_D V(D,G) =
  E_{x~p_data}[ log D(x) ]
  + E_{z~p_z}[ log(1 − D(G(z))) ]
```

Train D with real = 1, fake = 0; then G. Use the non-saturating generator loss `−log D(G(z))` because `log(1−D)` has a tiny gradient when fakes are obviously fake. At the Nash equilibrium `D(x) = 0.5` everywhere. Mode collapse: G finds a few outputs that fool D and repeats them; fix with minibatch diversity, unrolled GANs, or better data coverage.

**Normalizing flow.** Exact likelihood through invertible transforms:

```text
log p_x(x) = log p_z(f⁻¹(x))
             + log |det ∂f⁻¹/∂x|
```

A coupling layer leaves `x_a` alone and transforms `x_b`:

```text
y_a = x_a
y_b = x_b ⊙ exp(s(x_a)) + t(x_a)
inverse:
x_b = (y_b − t(y_a)) ⊙ exp(−s(y_a))
```

The Jacobian is triangular, so `log|det| = Σ s(x_a)`; no `O(d³)` determinant.

**Energy-based model.** `p_θ(x) = exp(−E_θ(x)) / Z_θ`; `Z` is intractable, but the score removes it: `∇_x log p = −∇_x E`. Sample with Langevin dynamics:

```text
x ← x + (ε/2) ∇_x log p(x) + √ε · noise
```

Many steps are slow, but the framework is the most flexible; diffusion is score matching at many noise levels.

## 4. Diffusion → flow matching

**Forward process** (variance-preserving):

```text
q(x_t | x_{t−1}) = N( x_t;
    √(1−β_t) x_{t−1}, β_t I )
α_t = 1 − β_t
ᾱ_t = Π_{s=1..t} α_s
q(x_t | x_0) = N( x_t;
    √ᾱ_t x_0, (1 − ᾱ_t) I )
x_t = √ᾱ_t x_0 + √(1 − ᾱ_t) ε
```

The `√(1−β_t)` scaling keeps total variance at 1; without it the numbers explode.

**Reverse process and training**

```text
μ_θ(x_t,t) = (1/√α_t)
    · ( x_t − (β_t/√(1−ᾱ_t)) ε_θ(x_t,t) )
L = E[ ‖ ε − ε_θ(x_t,t) ‖² ]
∇_{x_t} log p(x_t) = −ε / √(1 − ᾱ_t)
noise prediction = score prediction
```

At each step remove the predicted noise, divide by `√α_t`, then add fresh noise (except at the last step).

**Classifier-free guidance**

```text
ε_guided = ε_uncond + w · ( ε_cond − ε_uncond )
```

Train by dropping the condition 10–20% of the time. `w = 1` is raw; Stable Diffusion default `w = 7.5`; at `w ≥ 20` outputs get oversaturated and repetitive. Guidance is the same quality ↔ diversity knob as GAN truncation.

**Numbers to remember:** `T = 1000`, `β` from `1e-4` to `0.02` (linear); DDPM on an A100 takes 10–30 s per 512×512 image; DDIM 50–100 steps is 10–20× faster; DPM-Solver 10–20 steps; latent diffusion compresses 512×512×3 to 64×64×4 (48× fewer numbers), CLIP text is 77×768. Flow matching predicts a velocity field `v = x − z` with plain MSE: no β schedule, no ᾱ.

**Applications.** Video: temporal attention, spacetime patches (Sora-style DiT), or keyframes + interpolation. NeRF: MLP `(x,y,z,view) → colour, density`, ray-marched (slow). 3D Gaussian splatting: millions of ellipsoidal blobs projected and blended, 60+ FPS. SDS: render a random view, ask a frozen diffusion model how to change it, backprop through the renderer into the 3D scene (Janus problem: faces on every side). Audio: 10 s at 24 kHz = 240,000 samples → about 750 tokens from a ≈1,024 vocabulary, then a plain transformer.

## 5. Evaluating generative models

- **FID** (lower is better):

```text
FID = ‖μ_real − μ_gen‖²
      + Tr( Σ_real + Σ_gen
            − 2 (Σ_real Σ_gen)^{1/2} )
```

It assumes each feature cloud is Gaussian. 0 means identical; SOTA ImageNet 256×256 is 1.5–2.0; 50 is visibly poor. Needs about 50,000 images; with 1,000 the score can swing ±10.

- **Inception Score:** `IS = exp( E_x[ KL( p(y|x) ‖ p(y) ) ] )`, higher better. It never looks at real images, and the Inception classifier only knows 1,000 ImageNet classes. Real ImageNet ≈ 250; a good 2018 GAN 50–100. Keep it as a sanity check, not a primary metric.
- **CLIP Score:** `cos( CLIP_image(img), CLIP_text(prompt) )`. Above 0.30 is strong correspondence, below 0.20 the image probably ignores the prompt. Blind to image quality; circular if the generator was optimised against CLIP.
- **LPIPS:** deep features (VGG/AlexNet), channel-wise L2 at several layers, learned weights. Closer to human perception than pixel MSE.
- **Precision / recall (for generators):** precision = quality (fraction of fakes that look real), recall = diversity (fraction of real data covered). Density and coverage are the sturdier versions.
- **Likelihood trap:** bits per dimension = `−log2 p(x) / pixels`; 3.5 is decent on CIFAR-10, 3.0 strong. High likelihood does not imply good samples (a memoriser of 100 images can score terribly yet sample perfectly).
- **Mode collapse:** sample a 64-image grid and inspect it; histogram the pretrained classifier's labels (90% "golden retriever" means broken).
- **Humans:** MOS on a 1–5 scale; 200–500 comparisons with 3 raters usually detects a real difference.
- **Goodhart:** a model claiming FID 2.0 at guidance scale 30 is hiding a diversity collapse behind a sharpness trick. Report the setting with the metric.

## 6. Trustworthy ML

**Fairness definitions**

- Demographic parity: `P(Ŷ=1|G=a) = P(Ŷ=1|G=b)`.
- Equalized odds: equal TPR *and* equal FPR. Equal opportunity: equal TPR only (qualified people get the same chance).
- Calibration / predictive parity: `P(Y=1|Ŷ=1,G)` is the same for every group.
- Impossibility (Kleinberg 2016, Chouldechova 2017): when base rates differ, you cannot have calibration + equal FPR + equal FNR at once. Pick which one the decision needs.
- Four-fifths rule: `min(selection rate) / max(selection rate) < 0.80` is prima facie disparate impact. A 70% vs 10% approval rate gives 0.14.
- Mitigate pre (reweighing), in (constraint or regulariser, e.g. exponentiated gradient), post (per-group thresholds). Audit intersections too: "neighborhood B × female × 60+" can be 8 people, so report counts with every gap.
- COMPAS: ProPublica was right about unequal FPR; Northpointe was right that scores were calibrated. Both can be true; the impossibility theorem guarantees the disagreement.

**Differential privacy**

```text
P[ M(D) ∈ S ] ≤ e^ε · P[ M(D′) ∈ S ] + δ
D, D′ differ by one record
Laplace:  noise ~ Lap( Δ / ε )
Gaussian: σ = Δ · √( 2 ln(1.25/δ) ) / ε
```

- `ε` is the wall thickness: 0 is useless noise, ∞ is no privacy. `δ` is the catastrophic-failure probability; keep it ≪ 1/n, e.g. 1/n².
- Composition: `k` queries at `ε` cost `kε` basic, about `ε√(2k ln(1/δ))` advanced; RDP and the moments accountant are tighter in practice.
- DP-SGD: clip each per-example gradient to norm `C`, average, add `N(0, σ²C²/B)`. Cost is typically 2–10 accuracy points; on CIFAR-10 at `ε = 8`, strong DP models reach about 96% vs 99% without.
- Calibration of ε: Apple used 2–8 for emoji counts; the 2020 US Census used ≈ 19.6, which many statisticians called too thin.
- Federated learning is *not* automatically private (gradients leak; add DP or secure aggregation). Homomorphic encryption is slow (10 ms inference can become seconds to hours). Synthetic data replicates the generator's leaks and can lose 5–20 points at ε 2–5.

**Explainability.** One decision needs four different explanations: the individual (actionable, counterfactual), the developer (SHAP, PDP/ICE/ALE, subgroups), the regulator (documentation, tests, complaint process), the deployer (confidence and when to override). Fidelity and comprehensibility pull against each other: a 47-feature interaction cannot fit in a head, so every explanation is lossy compression. Ship model cards (Mitchell 2019) and datasheets (Gebru 2018); audit, allow contestability, publish transparency reports. Rashomon: many equally accurate models → many different explanations. Law: GDPR Art. 22/15, EU AI Act Art. 13 (up to €15M or 3%).

**Security**

```text
FGSM: x_adv = x + ε · sign( ∇_x L(θ,x,y) )
      ε = 0.03 ≈ 8/255
PGD:  repeat x ← Proj_{‖x−x₀‖≤ε}
      ( x + α · sign(∇_x L) )
      α ≈ ε/4…ε/3, 20–40 steps
```

- Taxonomy: FGSM weak/fast, PGD strong/slow, C&W very strong/slow (L2), Square Attack black-box, AutoAttack the ensemble benchmark. Random start avoids gradient masking.
- Adversarial training is min-max `min_θ max_δ L(θ, x+δ, y)`; it costs 5–15% clean accuracy (94% → 82% is typical) to gain 50%+ robust accuracy. Certified robustness (randomized smoothing) gives a provable radius but needs hundreds of forward passes and loses more accuracy.
- Poisoning: label flipping, backdoors. A backdoor can keep 99%+ clean accuracy and 98%+ attack success → always test on trigger sets and keep data provenance.
- Membership inference: overfitting raises risk → regularise, limit epochs, or train with DP.
- Prompt injection is the SQL injection of LLMs: no complete defence. Layer input validation, instruction hierarchy, output filtering, and monitoring.

**Safety & governance**

- EU AI Act tiers: unacceptable (banned: social scoring, real-time public biometric ID with narrow exceptions), high risk (hiring, credit, medical, infrastructure, education; conformity assessment), limited risk (chatbots, deepfakes: disclose), minimal risk. Deadlines: bans Feb 2025, GPAI Aug 2025, high-risk Aug 2026.
- GPAI: all providers need technical documentation and copyright compliance; above `10^25 FLOPs` = systemic risk (red-teaming, incident reporting, cybersecurity, energy reporting). US export controls use `10^26` operations for model weights.
- Penalties: up to €35M or 7% of global turnover (banned uses), €15M or 3% (high-risk), €7.5M or 1% (wrong information); SMEs pay the lower figure. GDPR's maximum is 4%.
- US policy whiplash: EO 14110 (Oct 2023) was revoked on 20 Jan 2025 and replaced by EO 14179 three days later; build on durable standards (NIST AI RMF, ISO 42001), not one order.
- Incidents: 233 tracked in 2024, +56% from 2023; 38% hallucination/factual, 24% bias/discrimination, 18% privacy, 14% harmful content, 6% transparency.
- Deepfakes: ask "where did this come from?" C2PA provenance beats "is it fake?".
- Compute governance works because compute is physical, countable and concentrated; thresholds age badly as algorithms get cheaper.
- Compute: US data centers emitted 105M t CO₂e in the year to Aug 2024 (≈2.18% of national emissions), 48% dirtier than the grid average because 56% of their electricity is fossil; the same training in Quebec vs Poland can differ 20× in carbon intensity.

## Sources

Built from the part 11 long reads: [RAG & Semantic Search](../notes/rag-semantic-search.html), [Reinforcement Learning](../notes/reinforcement-learning.html), [Classic Generative Models](../notes/classic-generative-models.html), [Diffusion Models](../notes/diffusion-models.html), [Modern Breakthroughs in Generative AI](../notes/modern-breakthroughs-in-generative-ai.html), [Evaluating Generative Models](../notes/evaluating-generative-models.html), [Nice to know: Generative Models](../notes/generative-models-nice-to-know-generative-models.html), [Fairness & Bias Detection](../notes/fairness-bias-detection.html), [Explainability & Interpretability](../notes/explainability-interpretability-for-responsible-ai.html), [Privacy-Preserving ML](../notes/privacy-preserving-ml.html), [ML Security](../notes/ml-security.html), [Safety & Governance](../notes/safety-governance.html), [Nice to know: Responsible AI](../notes/responsible-ai-ethics-nice-to-know-responsible-ai-ethics.html).
