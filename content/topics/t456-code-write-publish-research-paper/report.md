# 456 — Project: code, write & publish a research paper

**Part:** 12 MLOps > Experimentation — Tracking, Registry, Evaluation, A/B Tests
**Status:** done
**Started:** 2026-12-22
**Method:** Course + repo deep-read → primary sources → report

## What the project is

One project that joins the whole stack: build a small LLM from scratch, compare two optimizers with real experiments, write the result as a paper, and publish it with the code.

The course is Vuk Rosić's *Code, Write & Publish AI Research Paper - Full Course - LLM From Scratch - Muon vs Adam Optimizer* (https://youtu.be/O2yAMJu8LpI). Its code and paper live in `vukrosic/noptims` (MIT): https://github.com/vukrosic/noptims. The paper is *Analysis and Design of Novel Optimizers for Neural Networks* (`paper.tex`).

The deliverable is not the model. It is a **claim, the evidence for it, and an artifact someone else can rerun**. The model is the instrument; the experiments are the measurement; the paper is the report.

<figure class="dg">
<svg viewBox="0 0 460 430" role="img" aria-label="Seven steps from a research question to a published paper.">
<defs><marker id="d456am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One project, seven steps</text>
<rect class="bx" x="70" y="40" width="320" height="36" rx="6"/>
<text x="230" y="63" text-anchor="middle">Question: Muon vs Adam on a small MoE?</text>
<path class="ln" d="M230,76 V92" marker-end="url(#d456am)"/>
<rect class="bx" x="70" y="94" width="320" height="36" rx="6"/>
<text x="230" y="117" text-anchor="middle">Build: 6-layer MoE LLM, 79M params</text>
<path class="ln" d="M230,130 V146" marker-end="url(#d456am)"/>
<rect class="bx" x="70" y="148" width="320" height="36" rx="6"/>
<text x="230" y="171" text-anchor="middle">Design: one variable, 3 seeds</text>
<path class="ln" d="M230,184 V200" marker-end="url(#d456am)"/>
<rect class="bx" x="70" y="202" width="320" height="36" rx="6"/>
<text x="230" y="225" text-anchor="middle">Run: cloud GPU, log every config</text>
<path class="ln" d="M230,238 V254" marker-end="url(#d456am)"/>
<rect class="bx" x="70" y="256" width="320" height="36" rx="6"/>
<text x="230" y="279" text-anchor="middle">Analyze: curves, error bars, ablations</text>
<path class="ln" d="M230,292 V308" marker-end="url(#d456am)"/>
<rect class="bxa" x="70" y="310" width="320" height="36" rx="6"/>
<text x="230" y="333" text-anchor="middle">Write: one claim, one number</text>
<path class="ln" d="M230,346 V362" marker-end="url(#d456am)"/>
<rect class="bxa" x="70" y="364" width="320" height="36" rx="6"/>
<text x="230" y="387" text-anchor="middle">Publish: paper + code + logs</text>
</svg>
<figcaption>The model is built only to answer the question; the artifact at the end is paper plus runnable code and the logs behind every number.</figcaption>
</figure>

## 1. Build the instrument: a small MoE LLM

### The configuration

`configs/moe_config.py` and `models/` define a decoder-only transformer:

| part | value |
|---|---|
| width `d_model` | 384 |
| heads | 8, head dim 48 |
| blocks | 6 |
| expert hidden size `d_ff` | 1536 |
| experts / active | 8 / top-2 |
| context | 512 tokens |
| vocab | 50257 (GPT-2 tokenizer) |
| output head | tied to the token embedding |
| parameters | about 79.5M |

The parameter count is worth doing by hand once. The tied embedding and head are 50257 × 384 ≈ 19.3M. Each block is attention (384 × 1152 for QKV plus 384 × 384 for the output projection ≈ 0.59M), eight experts of 2 × 384 × 1536 ≈ 9.44M, a router of 384 × 8, and two RMSNorms: about 10.0M per block. Six blocks plus the embedding gives 19.3M + 60.2M ≈ 79.5M. This is the arithmetic the paper's "small model" caveat rests on.

### Attention and RoPE

The attention block is the standard one (Vaswani et al., *Attention Is All You Need*, arXiv 1706.03762):

- `qkv = W_qkv · x` turns `(B, T, 384)` into `(B, T, 1152)`, split into `Q, K, V` of shape `(B, 8, T, 48)`.
- RoPE is applied to Q and K (Su et al., *RoFormer*, arXiv 2104.09864). It rotates pairs of channels by an angle that grows with the token position, using frequencies `θ_i = 10000^(-2i/d)` (base 10000 in `models/layers.py`). Because the same rotation is applied to Q and K, their dot product depends on the *difference* of positions, so attention gets relative-position information for free.
- `F.scaled_dot_product_attention(..., is_causal=True)` computes `softmax(QKᵀ/√48) V` with a causal mask. On GPU this dispatches to a FlashAttention-style kernel (Dao et al., arXiv 2205.14135), which is IO-aware: it tiles the computation so the full `T × T` score matrix never has to be written to HBM. That is a rare free speedup, and a good example of why you profile before you optimize.

<figure class="dg">
<svg viewBox="0 0 460 330" role="img" aria-label="Tensor shapes through one attention block: input, QKV projection, head split, RoPE, attention, and output projection.">
<defs><marker id="d456cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">One attention block: shapes</text>
<rect class="bx" x="16" y="36" width="250" height="32" rx="5"/>
<text x="141" y="57" text-anchor="middle">x</text>
<text class="mono s" x="286" y="57">(B, T, 384)</text>
<path class="ln" d="M266,52 H280" marker-end="url(#d456cm)"/>
<rect class="bx" x="16" y="82" width="250" height="32" rx="5"/>
<text x="141" y="103" text-anchor="middle">qkv = W · x</text>
<text class="mono s" x="286" y="103">(B, T, 1152)</text>
<path class="ln" d="M266,98 H280" marker-end="url(#d456cm)"/>
<rect class="bx" x="16" y="128" width="250" height="32" rx="5"/>
<text x="141" y="149" text-anchor="middle">split into 8 heads</text>
<text class="mono s" x="286" y="149">Q, K, V (B, 8, T, 48)</text>
<path class="ln" d="M266,144 H280" marker-end="url(#d456cm)"/>
<rect class="bx" x="16" y="174" width="250" height="32" rx="5"/>
<text x="141" y="195" text-anchor="middle">RoPE on Q and K</text>
<text class="mono s" x="286" y="195">rotate pairs by pos · θ</text>
<path class="ln" d="M266,190 H280" marker-end="url(#d456cm)"/>
<rect class="bx" x="16" y="220" width="250" height="32" rx="5"/>
<text x="141" y="241" text-anchor="middle">softmax(QKᵀ/√48) · V</text>
<text class="mono s" x="286" y="241">(B, 8, T, 48)</text>
<path class="ln" d="M266,236 H280" marker-end="url(#d456cm)"/>
<rect class="bx" x="16" y="266" width="250" height="32" rx="5"/>
<text x="141" y="287" text-anchor="middle">merge heads, then W_o</text>
<text class="mono s" x="286" y="287">(B, T, 384)</text>
<text class="s m" x="230" y="320" text-anchor="middle">causal mask: token t sees only positions ≤ t</text>
</svg>
<figcaption>Every row is one operation and the shape it produces; the only axis that mixes tokens is T, and the causal mask keeps that mixing one-directional.</figcaption>
</figure>

### Mixture of Experts and top-k routing

The feed-forward block is replaced by eight experts, each a two-layer SiLU MLP (`linear1 → SiLU → dropout → linear2`), plus a router (`models/components.py`).

For each token:

1. `logits = gate(x)` → 8 scores. During training, Gaussian noise (std 0.1) is added for exploration.
2. `probs = softmax(logits)` over all 8, kept for the load-balancing loss.
3. The top-2 logits are selected and softmaxed *again* to give the mixing weights.
4. The token is sent to those two experts; their outputs are summed with the weights.

With 8 experts and top-2, a token touches 2 of 8 FFNs: the FFN parameter count is 8× a dense block, but the per-token FLOPs are only 2×. That is the whole MoE bargain: capacity decoupled from compute per token, paid for in memory (Mixtral has 46.7B parameters but uses 12.9B per token; Mistral, 2023).

The routing idea has a lineage: the sparsely-gated MoE layer (Shazeer et al., arXiv 1701.06538), GShard's top-2 gating with capacity (Lepikhin et al., arXiv 2006.16668), Switch Transformer's top-1 simplification (Fedus et al., arXiv 2101.03961), DeepSeekMoE's fine-grained and shared experts (Dai et al., arXiv 2401.06066), and DeepSeek-V3's auxiliary-loss-free balancing with a per-expert bias (arXiv 2412.19437).

### Load balancing

A pure top-k router has a rich-get-richer failure: popular experts get more tokens, train faster, and become more popular, while the rest get no gradient. The standard fix is an auxiliary loss added to the language-model loss:

`aux = E · Σ_e f_e · P_e`

where `f_e` is the fraction of tokens routed to expert `e` and `P_e` is the mean router probability for `e`. Uniform routing gives `aux = 1`; the minimum is 1. Switch Transformer used this form with coefficient `α = 10⁻²`, and `configs/moe_config.py` in noptims uses `load_balancing_weight = 0.01` too.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="MoE feed-forward flow: input, RMSNorm, router gate, top-2 selection, eight experts with two active, weighted sum, and residual.">
<defs><marker id="d456bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">MoE feed-forward: 8 experts, 2 active</text>
<rect class="bx" x="140" y="36" width="200" height="32" rx="5"/>
<text x="240" y="57" text-anchor="middle">x (B, T, 384)</text>
<path class="ln" d="M240,68 V80" marker-end="url(#d456bm)"/>
<rect class="bx" x="140" y="82" width="200" height="30" rx="5"/>
<text x="240" y="103" text-anchor="middle">RMSNorm</text>
<path class="ln" d="M240,112 V124" marker-end="url(#d456bm)"/>
<rect class="bx" x="120" y="126" width="240" height="32" rx="5"/>
<text x="240" y="147" text-anchor="middle">gate: 384 → 8 logits</text>
<path class="ln" d="M240,158 V170" marker-end="url(#d456bm)"/>
<rect class="bx" x="120" y="172" width="240" height="32" rx="5"/>
<text x="240" y="193" text-anchor="middle">softmax, keep top 2</text>
<path class="ln" d="M240,204 V218"/>
<path class="ln" d="M36,218 H444"/>
<path class="ln" d="M58,218 V226"/>
<path class="ln" d="M110,218 V226"/>
<path class="ln" d="M162,218 V226"/>
<path class="ln" d="M214,218 V226"/>
<path class="ln" d="M266,218 V226"/>
<path class="ln" d="M318,218 V226"/>
<path class="ln" d="M370,218 V226"/>
<path class="ln" d="M422,218 V226"/>
<rect class="bx" x="36" y="228" width="44" height="34" rx="5"/>
<text class="mono s" x="58" y="249" text-anchor="middle">E1</text>
<rect class="bx" x="88" y="228" width="44" height="34" rx="5"/>
<text class="mono s" x="110" y="249" text-anchor="middle">E2</text>
<rect class="bxa" x="140" y="228" width="44" height="34" rx="5"/>
<text class="mono s" x="162" y="249" text-anchor="middle">E3</text>
<rect class="bx" x="192" y="228" width="44" height="34" rx="5"/>
<text class="mono s" x="214" y="249" text-anchor="middle">E4</text>
<rect class="bx" x="244" y="228" width="44" height="34" rx="5"/>
<text class="mono s" x="266" y="249" text-anchor="middle">E5</text>
<rect class="bxa" x="296" y="228" width="44" height="34" rx="5"/>
<text class="mono s" x="318" y="249" text-anchor="middle">E6</text>
<rect class="bx" x="348" y="228" width="44" height="34" rx="5"/>
<text class="mono s" x="370" y="249" text-anchor="middle">E7</text>
<rect class="bx" x="400" y="228" width="44" height="34" rx="5"/>
<text class="mono s" x="422" y="249" text-anchor="middle">E8</text>
<path class="ln" d="M162,262 V276 M318,262 V276 M162,276 H318"/>
<path class="ln" d="M240,276 V284" marker-end="url(#d456bm)"/>
<rect class="bx" x="120" y="286" width="240" height="32" rx="5"/>
<text x="240" y="307" text-anchor="middle">Σ w_i · E_i(x)</text>
<path class="ln" d="M240,318 V330" marker-end="url(#d456bm)"/>
<rect class="bx" x="120" y="332" width="240" height="32" rx="5"/>
<text x="240" y="353" text-anchor="middle">+ x → (B, T, 384)</text>
<text class="s m" x="240" y="384" text-anchor="middle">FFN params ×8, FLOPs ×2 per token</text>
</svg>
<figcaption>The router scores all eight experts, but only the top two run; their weighted outputs are added back to the residual stream.</figcaption>
</figure>

## 2. The optimizers

### Adam and AdamW

Adam (Kingma and Ba, arXiv 1412.6980) keeps two moments per parameter:

`m_t = β₁·m_{t-1} + (1-β₁)·g_t`

`v_t = β₂·v_{t-1} + (1-β₂)·g_t²`

then bias-corrects them (`m̂ = m/(1-β₁ᵗ)`, `v̂ = v/(1-β₂ᵗ)`) and steps

`θ -= lr · m̂ / (√v̂ + ε)`.

The division is elementwise. Adam is invariant to a diagonal rescaling of the gradient and gives every coordinate roughly unit-scale steps. AdamW (Loshchilov and Hutter, arXiv 1711.05101) fixes weight decay by decoupling it from the gradient: `θ -= lr·λ·θ` instead of adding `λθ` to the gradient, which matters because in Adam the L2 term would be scaled by `1/√v̂`.

### Muon

Muon (Keller Jordan, *Muon: An optimizer for hidden layers in neural networks*, 2024, https://kellerjordan.github.io/posts/muon/) is for 2-D hidden-layer weights only. It takes the momentum buffer, optionally applies a Nesterov look-ahead, orthogonalizes the update, and scales it:

```python
buf.lerp_(grad, 1 - momentum)              # momentum buffer
g = grad.lerp(buf, momentum)               # Nesterov look-ahead
g = newtonschulz5(g, steps=5)              # approximate orthogonalization
p.add_(g, alpha=-lr * max(1, p.shape[0] / p.shape[1]) ** 0.5)
```

The orthogonalization uses a quintic Newton–Schulz iteration. With `A = X·Xᵀ`, each step is

`X ← a·X + (b·A + c·A²)·X`, with `(a, b, c) = (3.4445, −4.7750, 2.0315)`.

On a matrix `X = UΣVᵀ` this applies the scalar polynomial `aσ + bσ³ + cσ⁵` to every singular value, pushing the spectrum toward a narrow band around 1. After a few steps `X ≈ U Vᵀ`, the nearest semi-orthogonal matrix. The iteration runs in bf16 and costs a handful of matmuls the size of the weight; in typical LM training that is around 1% extra FLOPs.

The idea is a different geometry from Adam. Adam equal-cost normalization is a diagonal preconditioner: it rescales coordinates. Muon normalizes the whole matrix by its singular values, so every direction in weight space gets comparable weight regardless of how ill-conditioned the gradient is. Jeremy Bernstein's *Deriving Muon* (https://jeremybernste.in/writing/deriving-muon) derives it from an exact norm-constrained update step.

The recipe that makes it work at scale (Liu et al., *Muon is Scalable for LLM Training*, arXiv 2502.16982) adds two things: weight decay, and a per-parameter update scale that matches Muon's update RMS to AdamW's. With them, the paper reports about 2× compute efficiency versus AdamW and trains Moonlight, a 3B/16B MoE, on 5.7T tokens.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Sketch of the update spectrum: the gradient has spread singular values, Adam rescales coordinates but leaves the directions uneven, Muon squeezes the singular values into a narrow band.">
<text class="h" x="20" y="24">1. Gradient</text>
<rect class="fa" x="40" y="34" width="36" height="70"/>
<rect class="fa" x="92" y="56" width="36" height="48"/>
<rect class="fa" x="144" y="72" width="36" height="32"/>
<rect class="fa" x="196" y="86" width="36" height="18"/>
<rect class="fa" x="248" y="96" width="36" height="8"/>
<path class="gr" d="M32,104 H292"/>
<text class="s m" x="58" y="120" text-anchor="middle">σ₁</text>
<text class="s m" x="110" y="120" text-anchor="middle">σ₂</text>
<text class="s m" x="162" y="120" text-anchor="middle">σ₃</text>
<text class="s m" x="214" y="120" text-anchor="middle">σ₄</text>
<text class="s m" x="266" y="120" text-anchor="middle">σ₅</text>
<text class="s m" x="312" y="60">singular values</text>
<text class="s m" x="312" y="78">spread out</text>
<text class="h" x="20" y="142">2. Adam update</text>
<rect class="fm" x="40" y="176" width="36" height="42"/>
<rect class="fm" x="92" y="182" width="36" height="36"/>
<rect class="fm" x="144" y="188" width="36" height="30"/>
<rect class="fm" x="196" y="194" width="36" height="24"/>
<rect class="fm" x="248" y="200" width="36" height="18"/>
<path class="gr" d="M32,218 H292"/>
<text class="s m" x="312" y="174">coordinates ≈ equal,</text>
<text class="s m" x="312" y="192">directions still uneven</text>
<text class="h" x="20" y="256">3. Muon update</text>
<rect class="fo" x="40" y="302" width="36" height="30"/>
<rect class="fo" x="92" y="302" width="36" height="30"/>
<rect class="fo" x="144" y="302" width="36" height="30"/>
<rect class="fo" x="196" y="302" width="36" height="30"/>
<rect class="fo" x="248" y="302" width="36" height="30"/>
<path class="gr" d="M32,332 H292"/>
<text class="s m" x="312" y="288">near-orthogonal:</text>
<text class="s m" x="312" y="306">directions ≈ equal</text>
</svg>
<figcaption>A sketch, not measured data: Adam evens out coordinate scales, while Muon squeezes the singular values of the whole update, so no direction dominates.</figcaption>
</figure>

### The hybrid in noptims

`training/trainer.py` splits the parameters: 2-D weights that are not the embedding and not a norm go to Muon; everything else (embedding, norms, biases) goes to AdamW. The config uses `muon_lr = 0.07`, `muon_momentum = 0.9`, `adamw_lr = 0.007`, and `weight_decay = 0.2`.

Two details matter when reading the results:

- The Muon group has **no weight decay** in this setup; only the AdamW group gets 0.2. That differs from the Moonlight recipe, where weight decay on Muon parameters was one of the two fixes needed for scale.
- The Muon learning rate is not comparable to an Adam learning rate. Muon's update is orthogonalized and then scaled by `√(rows/cols)`; its RMS is set by the shape, not by the gradient's scale. Comparing raw LRs across optimizers is like comparing two thermometers with different units.

## 3. Experiment design

An experiment is a question plus a decision rule. The paper's question is narrow: *at the same step budget and data, does Muon reach a lower validation loss than Adam on this model?*

The design rules that make the answer meaningful:

1. **Write the claim first.** "Muon reaches lower validation loss at 500 steps" is testable. "Muon is better" is not.
2. **One variable at a time.** Hold the model, data order, batch size, step count, and eval set fixed while sweeping the learning rate. Change one thing per sweep, or you cannot attribute the change.
3. **Tune the learning rate first.** It dominates every other hyperparameter. Sweep a geometric grid (`0.001, 0.003, 0.01, 0.03, 0.07, 0.1`), then sweep schedule, warmup, momentum, weight decay, and Newton–Schulz steps inside the best region.
4. **Give each optimizer the same tuning budget.** If Adam gets one LR and Muon gets twenty, the comparison measures tuning effort, not optimizers. The noptims harness defines experiments as dataclass configs (`ExperimentConfig` with `optimizer_type`, `muon_lr`, `adam_lr`, `adamw_lr`, schedule, warmup, momentum, `ns_steps`, weight decay) and runs them from one script, which is the right structure.
5. **Use several seeds.** A single run cannot separate an optimizer effect from initialization noise. Henderson et al., *Deep Reinforcement Learning that Matters* (arXiv 1709.06560), showed that averaging different seeds can reverse the ranking of algorithms. Three seeds is the minimum for a mean and a spread; five is better.
6. **Report the metric against compute.** Dodge et al., *Show Your Work* (arXiv 1909.03004), argue that a single score is not enough: report performance as a function of the compute budget, because the best result at one budget may not be the best at another.
7. **Hold out the eval set and never tune on it.** The noptims trainer evaluates every 10 steps on a validation loader; hyperparameter choices must be made from that split, not from the final test number.
8. **Log everything.** Config, seed, git commit, GPU, loss curve, tokens/sec, peak memory. TensorBoard, Weights & Biases, MLflow, or a CSV plus a JSON config all work; what matters is that a run can be reconstructed from its log.
9. **Ablate.** Remove the component you claim matters. For Muon that means Newton–Schulz steps (3 vs 5), momentum, and the orthogonalization itself (which is just SGD with momentum).

One more design point: the optimizer comparison should match *update scale*, not just LR. Two optimizers with the same nominal LR can have very different update RMS. Moonlight's scaling fix exists exactly because of this.

## 4. Running it on cloud GPUs

The experiments are small enough for one rented GPU. The practical loop:

- Rent a pod (RunPod, Lambda, or similar), pick the cheapest GPU that fits the model, and stop it when idle. RunPod's published prices in December 2026: RTX Pro 6000 $2.69/hr, H100 PCIe $2.89/hr, H100 NVL $3.19/hr, H100 SXM $4.39/hr, H200 $5.29/hr, B200 $8.99/hr (https://www.runpod.io/pricing, fetched 2026-12-22).
- Cost is GPU-hours × price. As an illustration: 45 runs of 30 minutes is 22.5 GPU-hours, about $65 on an H100 PCIe. Compute the number before you launch, not after.
- Pin the environment: `requirements.txt`, the exact CUDA/PyTorch versions, and the tokenizer revision. A run that cannot be recreated is an anecdote.
- Checkpoint often and auto-stop on idle. Spot instances are cheap until they are preempted mid-run.
- Run independent configs in parallel if you have several GPUs; otherwise queue them and let one script drive the queue.
- Keep eval cheap. Evaluating every step can cost more than training.

## 5. From results to a paper

The paper is an argument, not a diary. The structure that works for an empirical ML paper (see Sebastian Farquhar, *How to Write ML Papers*, https://sebastianfarquhar.com/on-research/2024/11/04/how_to_write_ml_papers/):

- **Title and abstract.** The abstract is the whole paper in five sentences: what you achieved, why it matters, what you did, the main number, and the implication. Most readers stop here.
- **Introduction.** The problem, the gap, the contribution, and a short roadmap.
- **Related work.** Place the result in its lineage; do not straw-man the baseline.
- **Method.** Enough detail to reimplement: the model, the optimizer, the loss, the hyperparameters.
- **Experiments.** Setup first (data, model, budget, seeds), then results, then ablations. Every table needs units, step counts, and the number of runs.
- **Analysis.** Why the result happened, what it does not show, and what would falsify it.
- **Limitations.** Model size, dataset, budget, single seed, one optimizer family. Say it before a reviewer does.
- **Conclusion.** The claim, the evidence, and one next step.

The discipline that separates a paper from a notebook dump is the **claim–evidence map**: every sentence in the abstract points to a table or figure, and the number in the abstract matches the number in the table. This is also where the noptims paper slips: its abstract says 3 Newton–Schulz steps give "40% computational savings", while the results bullet says 3 steps are "15% faster". Both cannot be the same claim, and the conclusion's "15% faster early convergence" conflates a loss improvement with a speed improvement. The fix is boring and effective: one canonical number per claim, defined once and reused everywhere.

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="Claim to evidence map: four abstract claims, each paired with the figure or table that supports it.">
<defs><marker id="d456em" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="110" y="24" text-anchor="middle">claim in the abstract</text>
<text class="h" x="350" y="24" text-anchor="middle">evidence in the paper</text>
<rect class="bx" x="16" y="44" width="188" height="40" rx="5"/>
<text class="s" x="110" y="69" text-anchor="middle">Muon has lower loss</text>
<path class="ln" d="M204,64 H252" marker-end="url(#d456em)"/>
<rect class="bxo" x="256" y="44" width="188" height="40" rx="5"/>
<text class="s" x="350" y="69" text-anchor="middle">loss curves + final table</text>
<rect class="bx" x="16" y="108" width="188" height="40" rx="5"/>
<text class="s" x="110" y="133" text-anchor="middle">Muon needs a higher LR</text>
<path class="ln" d="M204,128 H252" marker-end="url(#d456em)"/>
<rect class="bxo" x="256" y="108" width="188" height="40" rx="5"/>
<text class="s" x="350" y="133" text-anchor="middle">LR sweep figure</text>
<rect class="bx" x="16" y="172" width="188" height="40" rx="5"/>
<text class="s" x="110" y="197" text-anchor="middle">Muon is more robust</text>
<path class="ln" d="M204,192 H252" marker-end="url(#d456em)"/>
<rect class="bxo" x="256" y="172" width="188" height="40" rx="5"/>
<text class="s" x="350" y="197" text-anchor="middle">width of the flat region</text>
<rect class="bx" x="16" y="236" width="188" height="40" rx="5"/>
<text class="s" x="110" y="261" text-anchor="middle">3 NS steps are enough</text>
<path class="ln" d="M204,256 H252" marker-end="url(#d456em)"/>
<rect class="bxo" x="256" y="236" width="188" height="40" rx="5"/>
<text class="s" x="350" y="261" text-anchor="middle">3 vs 5 step ablation</text>
<text class="s m" x="230" y="306" text-anchor="middle">one claim, one number, one piece of evidence</text>
</svg>
<figcaption>If a claim has no box on the right, it is an opinion; if two boxes share a number, define the number once.</figcaption>
</figure>

## 6. Case study: the noptims paper

The paper compares a hybrid Muon (Muon for 2-D hidden weights, AdamW for embeddings and norms) against Adam on the 79M MoE. Its reported numbers:

| Metric | Muon | Adam | Reported difference |
|---|---|---|---|
| Validation loss, 500 steps | 5.158 | 5.548 | 7.0% |
| Validation loss, 200 steps | 5.724 | 6.726 | 14.9% |
| Best learning rate | 0.07 | 0.001 | 70× |
| LR range within tolerance | 0.02–0.09 | 0.0007–0.002 | ~30× wider |

What the evidence supports:

- The early-training gap is large (14.9% at 200 steps) and shrinks to 7% by 500 steps. That shape is consistent with Muon's known behavior: it moves fast in the first part of training. It also means the headline depends on the step count.
- The wider tolerance region is the more interesting claim. If the loss surface in LR is flat over 0.02–0.09, Muon needs less tuning, which matters more than a 7% loss difference at one point.

What to hold at arm's length:

- **Scale.** 79M parameters, 500 steps, a 500k-token training set, one model. The Moonlight result (3B/16B, 5.7T tokens, ~2× compute efficiency) is the stronger evidence for Muon; this paper is a course-scale demonstration.
- **No error bars.** The table reports one number per cell; there is no seed spread, so the 7% could include initialization noise. The harness sets seed 42.
- **The 70× LR is not like-for-like.** In the hybrid, AdamW trains embeddings and norms at 0.007, which is 7× the Adam baseline's 0.001. And Muon's update scale is shape-dependent, so the raw LR ratio mixes units. Compare update RMS or the loss-vs-LR curve, not the nominal LRs.
- **Weight decay asymmetry.** The Muon group has none, the AdamW group has 0.2. That is a confound, not a neutral choice.
- **Internal inconsistency.** The abstract's "40% computational savings" and the results' "15% faster" for 3 Newton–Schulz steps are two different claims about the same experiment.

None of this makes the project useless. It makes it a realistic example: a small result, honestly measured, written up with a clear method, and published with the code. That is the skill the course teaches.

## 7. Publishing

The artifact is as important as the PDF:

- **Repository:** README with install and one-command reproduction, `requirements.txt`, configs, the exact commands for each figure, and the raw logs or a results CSV. Add a license (noptims uses MIT).
- **Paper source:** `paper.tex` plus the compiled PDF in the repo, so the numbers can be traced to the text.
- **Preprint:** arXiv (cs.LG) is the default. Use a conference template (NeurIPS, ICLR) or the plain `article` class. New submitters may need an endorsement from an existing author.
- **Peer review:** workshops are the fastest feedback; ICLR and NeurIPS use OpenReview, where the reviews are public after the decision. Double-blind venues require removing names and links from the PDF.
- **Checklist:** the ML reproducibility checklist (Pineau et al., *Improving Reproducibility in Machine Learning Research*, JMLR 22, https://www.jmlr.org/papers/v22/20-303.html) is a good pre-submission audit: code, data, hyperparameters, compute, error bars.
- **Announce:** a project page, a blog post, and a thread with the one figure that tells the story.

The research process itself is a loop: ideation, exploration, understanding, distillation (Neel Nanda's framing, https://www.lesswrong.com/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher). Writing is the distillation step, not a separate chore after the fun part.

## 8. Reusable checklist

1. The claim is one sentence and has a number in it.
2. The baseline is tuned with the same budget as the method.
3. Only one variable changed per sweep.
4. At least three seeds, and the table shows mean ± spread.
5. The eval set was never used for tuning.
6. Every run logs config, seed, git SHA, and environment.
7. The metric is reported against compute, not only at the final step.
8. The ablation removes each component you claim matters.
9. Every abstract claim maps to a table or figure.
10. The same number is used everywhere, with the same definition.
11. Limitations are written by the author, not squeezed out by a reviewer.
12. Code, configs, and logs are public and the README reproduces the main table.

## Sources

**The project**

- Course: Vuk Rosić, *Code, Write & Publish AI Research Paper - Full Course - LLM From Scratch - Muon vs Adam Optimizer*, https://youtu.be/O2yAMJu8LpI
- Code and paper: https://github.com/vukrosic/noptims (MIT), `paper.tex`, `configs/moe_config.py`, `models/`, `optimizers/muon.py`, `training/trainer.py`, `experiments/exp1_muon_vs_adam/`

**Optimizers**

- Keller Jordan, *Muon: An optimizer for hidden layers in neural networks* (2024), https://kellerjordan.github.io/posts/muon/
- Jeremy Bernstein, *Deriving Muon* (2025), https://jeremybernste.in/writing/deriving-muon
- Liu et al., *Muon is Scalable for LLM Training*, arXiv 2502.16982
- Kingma and Ba, *Adam: A Method for Stochastic Optimization*, arXiv 1412.6980
- Loshchilov and Hutter, *Decoupled Weight Decay Regularization*, arXiv 1711.05101

**The model**

- Vaswani et al., *Attention Is All You Need*, arXiv 1706.03762
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv 2104.09864
- Zhang and Sennrich, *Root Mean Square Layer Normalization*, arXiv 1910.07467
- Shazeer, *GLU Variants Improve Transformer*, arXiv 2002.05202
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, arXiv 2205.14135
- Shazeer et al., *Outrageously Large Neural Networks*, arXiv 1701.06538
- Lepikhin et al., *GShard*, arXiv 2006.16668
- Fedus et al., *Switch Transformers*, arXiv 2101.03961
- Dai et al., *DeepSeekMoE*, arXiv 2401.06066
- DeepSeek-AI, *DeepSeek-V3 Technical Report*, arXiv 2412.19437
- Jiang et al., *Mixtral of Experts*, arXiv 2401.04088
- Touvron et al., *Llama 2*, arXiv 2307.09288

**Doing and writing research**

- Sebastian Farquhar, *How to Write ML Papers*, https://sebastianfarquhar.com/on-research/2024/11/04/how_to_write_ml_papers/
- Neel Nanda, *How to become a mechanistic interpretability researcher*, https://www.lesswrong.com/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher
- Pineau et al., *Improving Reproducibility in Machine Learning Research*, JMLR 22 (2021), https://www.jmlr.org/papers/v22/20-303.html
- Dodge et al., *Show Your Work: Improved Reporting of Experimental Results*, arXiv 1909.03004
- Henderson et al., *Deep Reinforcement Learning That Matters*, arXiv 1709.06560
- RunPod GPU pricing, https://www.runpod.io/pricing (fetched 2026-12-22)
