# 211 - Scaling laws

**Part:** 05 Deep Learning - Training at Scale
**Status:** done
**Method:** read the primary papers, trace every number to one, cross-check the fits.

## The question

Given a fixed compute budget C (in FLOPs), how should you spend it: a bigger model, or more tokens? Scaling laws are empirical power laws that answer this. They matter because one pretraining run can cost tens of millions of dollars and can only be run once; a sweep of small models plus a fit predicts the big run before you pay for it.

Four quantities:

- **N** - parameters. Kaplan et al. count non-embedding parameters; Chinchilla counts all of them.
- **D** - training tokens.
- **C** - training compute in FLOPs.
- **L** - cross-entropy test loss, in nats per token.

## Compute estimation: where 6ND comes from

Every weight does one multiply and one add per token in the forward pass: 2 FLOPs. So forward is about **2N per token**. The backward pass computes two gradients - one for the weights, one for the inputs - and each costs about as much as the forward pass: **4N more**. That is 6N per token, and over D tokens:

```
C ≈ 6 N D
```

Kaplan et al. write the same thing as C = 6NBS (batch size × steps). Chinchilla uses FLOPs(N, D) ≈ 6ND as the constraint in its optimisation. The factor 6 is not magic; it is 2 × (forward) + 4 × (backward).

Attention is the correction term. Kaplan's Table 1 gives the forward cost as C_forward = 2N + 2·n_layer·n_ctx·d_attn; the second term is the attention score and value products, and it is small when d_model > n_ctx/12 but grows with context length squared.

Inference is one forward pass: **2N FLOPs per token**, plus the attention term.

Worked numbers, all just 6ND:

| run | N | D | 6ND |
|---|---|---|---|
| GPT-3 | 175B | 300B | 3.2 × 10^23 |
| Chinchilla | 70B | 1.4T | 5.9 × 10^23 |
| Llama 3 405B | 405B | 15.6T | 3.8 × 10^25 (the paper's own figure) |

The last one is a good check: 6 × 405 × 10^9 × 15.6 × 10^12 = 3.79 × 10^25, matching the published 3.8 × 10^25.

One unit: 1 PF-day = 10^15 × 86,400 = **8.64 × 10^19 FLOPs** (Kaplan et al.).

From FLOPs to wall-clock: time = C / (n_gpu × peak × MFU). **MFU** (model FLOPs utilization) is the fraction of peak you actually reach. PaLM reports 46.2% MFU. Llama 3 reports 430 TFLOP/s per H100, i.e. 38-43% MFU. For Llama 3 405B: 3.8 × 10^25 / (16,384 × 430 × 10^12) ≈ 5.4 × 10^6 s, about 62 days of pure compute, or 24.5M H100-hours - at an assumed $2 per GPU-hour, roughly $49M.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="FLOPs per token as blocks. Forward is 2N, backward is 4N, so training is 6N per token, and inference is 2N.">
<text class="h" x="20" y="20">FLOPs per token</text>
<text class="s" x="130" y="52" text-anchor="end">forward</text>
<rect class="bxa" x="140" y="34" width="30" height="26" rx="3"/><rect class="bxa" x="174" y="34" width="30" height="26" rx="3"/>
<text class="s" x="214" y="52">2N</text>
<text class="s" x="130" y="92" text-anchor="end">backward</text>
<rect class="bx" x="140" y="74" width="30" height="26" rx="3"/><rect class="bx" x="174" y="74" width="30" height="26" rx="3"/><rect class="bx" x="208" y="74" width="30" height="26" rx="3"/><rect class="bx" x="242" y="74" width="30" height="26" rx="3"/>
<text class="s" x="282" y="92">4N</text>
<text class="s" x="130" y="132" text-anchor="end">train total</text>
<rect class="bxa" x="140" y="114" width="30" height="26" rx="3"/><rect class="bxa" x="174" y="114" width="30" height="26" rx="3"/>
<rect class="bx" x="208" y="114" width="30" height="26" rx="3"/><rect class="bx" x="242" y="114" width="30" height="26" rx="3"/><rect class="bx" x="276" y="114" width="30" height="26" rx="3"/><rect class="bx" x="310" y="114" width="30" height="26" rx="3"/>
<text class="s ac" x="350" y="132">6N, so C = 6ND</text>
<text class="s" x="130" y="172" text-anchor="end">inference</text>
<rect class="bxo" x="140" y="154" width="30" height="26" rx="3"/><rect class="bxo" x="174" y="154" width="30" height="26" rx="3"/>
<text class="s" x="214" y="172">2N per token, every token served</text>
<text class="s m" x="20" y="206">A 7B model: 14 GFLOPs forward, 42 GFLOPs per training token, 14 GFLOPs per inference token.</text>
</svg>
<figcaption>Training costs three forward passes per token (one forward, two backward); inference costs one.</figcaption>
</figure>

## Kaplan et al. 2020: the first clean laws

Setup: decoder-only Transformers on WebText2, 768 to 1.5B non-embedding parameters, 22M to 23B tokens, 1024-token context.

The three power laws from their summary:

```
L(N) = (Nc / N) ^ 0.076      Nc = 8.8 × 10^13
L(D) = (Dc / D) ^ 0.095      Dc = 5.4 × 10^13
L(C) = (Cc / C) ^ 0.050      Cc = 3.1 × 10^8 PF-days
```

and the joint law for overfitting:

```
L(N, D) = [ (Nc/N)^(0.076/0.103) + Dc/D ] ^ 0.103
```

with the joint fit αN = 0.076, αD = 0.103, Nc = 6.4 × 10^13, Dc = 1.8 × 10^13. The individual and joint fits differ slightly because they fit different slices of the data; the paper says so itself.

What follows:

- Doubling N cuts loss only 5% (2^-0.076 = 0.95); doubling D cuts 6.4%.
- Overfitting depends on N^0.74/D. To stay within seed noise you need D ≳ 5000·N^0.74.
- Architecture shape (depth, width, heads) barely moves the curve at fixed N - the paper's headline "weak dependence on shape".
- Bigger models are more sample-efficient: they reach the same loss with fewer tokens and fewer steps.
- Allocating compute: N ∝ C^0.73, batch B ∝ C^0.24, steps S ∝ C^0.03, so D = B·S ∝ C^0.27. Ten times compute buys 5.4× parameters and 1.9× tokens, and almost no extra serial time. The paper's Figure 14 caption rounds that to 5× and 2×.

Why it was convincing: seven orders of magnitude in compute with clean lines. Why the allocation was wrong: see the next section. Kaplan did note that inference changes the answer: models 0.6× to 2.2× the optimum cost only 20% more compute, so a smaller model is often the better product.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Three log-log panels for the Kaplan laws: loss falls with model size N, with dataset size D and with compute C, each a straight line with a shallow slope.">
<line class="ln" x1="40" y1="30" x2="40" y2="230"/>
<text class="s m" x="20" y="130" text-anchor="middle" transform="rotate(-90 20 130)">loss (log)</text>
<line class="ln" x1="40" y1="230" x2="160" y2="230"/>
<line class="ln" x1="190" y1="230" x2="310" y2="230"/>
<line class="ln" x1="340" y1="230" x2="460" y2="230"/>
<path class="la" d="M40.0,50.7 76.0,82.6 112.0,114.4 148.0,146.3"/>
<path class="la" d="M190.0,35.7 226.0,75.5 262.0,115.4 298.0,155.2"/>
<path class="la" d="M340.0,42.0 376.0,63.0 412.0,83.9 448.0,104.9"/>
<path class="ln" d="M40,230 v6 M76,230 v6 M112,230 v6 M148,230 v6 M190,230 v6 M226,230 v6 M262,230 v6 M298,230 v6 M340,230 v6 M376,230 v6 M412,230 v6 M448,230 v6"/>
<text class="h" x="100" y="20" text-anchor="middle">loss vs N</text>
<text class="h" x="250" y="20" text-anchor="middle">loss vs D</text>
<text class="h" x="400" y="20" text-anchor="middle">loss vs C</text>
<text class="s" x="100" y="256" text-anchor="middle">N</text>
<text class="s" x="250" y="256" text-anchor="middle">D</text>
<text class="s" x="400" y="256" text-anchor="middle">C (PF-days)</text>
<text class="s ac" x="44" y="44">L ∝ N^-0.076</text>
<text class="s ac" x="194" y="30">L ∝ D^-0.095</text>
<text class="s ac" x="344" y="36">L ∝ C^-0.050</text>
<text class="s m" x="240" y="278" text-anchor="middle">one decade right, a fixed fraction down: a power law</text>
</svg>
<figcaption>The three Kaplan laws on log-log axes: straight lines, shallow slopes. Doubling the model only buys about 5% lower loss.</figcaption>
</figure>

## Chinchilla: scale model and data equally

Hoffmann et al. 2022 trained over 400 models from 70M to 16B parameters on 5B to 500B tokens and estimated the optimum three ways:

1. Fix a model size, vary the tokens, take the envelope of the training curves.
2. IsoFLOP: fix C, vary N, fit a parabola to each loss-vs-N slice, take its minimum.
3. Fit L(N, D) = E + A/N^α + B/D^β and minimise it under C = 6ND.

The resulting exponents for N_opt ∝ C^a and D_opt ∝ C^b:

| approach | a | b |
|---|---|---|
| 1. training curves | 0.50 | 0.50 |
| 2. IsoFLOP | 0.49 | 0.51 |
| 3. parametric fit | 0.46 | 0.54 |
| Kaplan et al. 2020 | 0.73 | 0.27 |

So model size and token count grow together: double the model and you should double the data. Two practical consequences:

- **D ≈ 20N.** From their Table 3: 1B parameters → 20.2B tokens, 10B → 205B, 67B → 1.5T, 175B → 3.7T, 1T → 21.2T.
- Combined with C = 6ND, that gives **N ≈ √(C/120)** and D ≈ 20·√(C/120).

Their parametric fit is L(N, D) = 1.69 + 406.4/N^0.34 + 410.7/D^0.28. The excess loss over the floor falls as roughly C^-0.15, so 10× compute removes about 30% of the remaining gap - much steeper than Kaplan's C^-0.05.

The test: **Chinchilla**, 70B parameters on 1.4T tokens, using the same compute budget as Gopher (280B on 300B). It beats Gopher, GPT-3 175B, Jurassic-1 178B and MT-NLG 530B on most evaluations, and gains +7.6 points on MMLU (67.6 vs 60.0).

Why the two papers disagree:

- Kaplan used one learning-rate schedule and length for every run. Short runs are penalised, which biases the fit toward "big model, few tokens" (Chinchilla's Section 2 makes this argument).
- Kaplan excluded embedding parameters, studied mostly models under 100M, and assumed the irreducible loss is zero.
- Chinchilla matched the schedule to the token count, went up to 16B, included embeddings, and fit a non-zero floor.

The split is not a universal constant. DeepSeek fit a = 0.524 and b = 0.476 on their current data, 0.450/0.550 on early data, and 0.578/0.422 on OpenWebText2 - as data quality improves, their fit moves budget from data to model.

The Chinchilla fit is also not stable. Besiroglu et al. 2024 re-fit data reconstructed from the paper's plots and got E = 1.82, A = 482, B = 2085, α = 0.35, β = 0.37. They argue the published confidence intervals are implausibly narrow: they would need over 600,000 experiments, while fewer than 500 were run.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Log-log plane of tokens D against model size N. Three iso-loss curves, 2.60, 2.33 and 2.14, each touch one isoFLOP line, C = 10^20, 10^21 and 10^22, at a point on the efficient frontier, which runs diagonally through the tangency points.">
<defs><marker id="d211a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,50 V280 H420"/>
<text class="s m" x="240" y="308" text-anchor="middle">model size N →</text>
<text class="s m" x="22" y="165" text-anchor="middle" transform="rotate(-90 22 165)">tokens D →</text>
<path class="gr dash" d="M60.0,152.2 150.0,209.7 240.0,267.2"/>
<path class="gr dash" d="M60.0,94.7 150.0,152.2 240.0,209.7 330.0,267.2"/>
<path class="gr dash" d="M150.0,94.7 240.0,152.2 330.0,209.7 420.0,267.2"/>
<text class="s m" x="62" y="148">C = 10²⁰</text>
<text class="s m" x="62" y="90">C = 10²¹</text>
<text class="s m" x="152" y="90">C = 10²²</text>
<path class="gr" d="M69.0,114.5 76.7,133.6 84.4,148.4 92.1,160.3 99.7,170.2 107.4,178.5 115.1,185.6 122.8,191.8 130.5,197.3 138.2,202.1 145.9,206.4 153.6,210.2 161.2,213.6 168.9,216.7 176.6,219.5 184.3,222.0 192.0,224.3 199.7,226.4 207.4,228.4 215.1,230.1 222.8,231.7 230.4,233.2 238.1,234.6 245.8,235.9 253.5,237.0 261.2,238.1 268.9,239.1 276.6,240.0 284.2,240.9 291.9,241.7 299.6,242.4 307.3,243.1 315.0,243.7 322.7,244.3 330.4,244.8 338.1,245.4 345.7,245.8 353.4,246.3 361.1,246.7 368.8,247.1 376.5,247.4 384.2,247.7 391.9,248.0 399.6,248.3 407.2,248.6 414.9,248.9"/>
<path class="gr" d="M103.1,62.2 110.3,85.3 117.4,102.7 124.5,116.4 131.6,127.6 138.8,137.0 145.9,145.0 153.0,152.0 160.1,158.0 167.2,163.4 174.4,168.1 181.5,172.3 188.6,176.1 195.7,179.6 202.9,182.7 210.0,185.5 217.1,188.1 224.2,190.5 231.4,192.6 238.5,194.6 245.6,196.4 252.7,198.1 259.9,199.7 267.0,201.1 274.1,202.4 281.2,203.7 288.4,204.8 295.5,205.9 302.6,206.9 309.8,207.8 316.9,208.6 324.0,209.4 331.1,210.2 338.2,210.8 345.4,211.5 352.5,212.1 359.6,212.6 366.8,213.2 373.9,213.7 381.0,214.1 388.1,214.5 395.2,214.9 402.4,215.3 409.5,215.7 416.6,216.0"/>
<path class="gr" d="M150.0,51.8 156.0,67.2 162.0,79.6 168.0,90.0 174.0,98.9 180.0,106.5 186.0,113.2 192.0,119.2 198.0,124.5 204.0,129.2 210.0,133.5 216.0,137.4 222.0,140.9 228.0,144.2 234.0,147.1 240.0,149.8 246.0,152.4 252.0,154.7 258.0,156.8 264.0,158.8 270.0,160.7 276.0,162.4 282.0,164.0 288.0,165.5 294.0,166.9 300.0,168.2 306.0,169.4 312.0,170.5 318.0,171.6 324.0,172.6 330.0,173.6 336.0,174.5 342.0,175.3 348.0,176.1 354.0,176.8 360.0,177.5 366.0,178.2 372.0,178.8 378.0,179.4 384.0,179.9 390.0,180.4 396.0,180.9 402.0,181.4 408.0,181.8 414.0,182.2 420.0,182.6"/>
<text class="s" x="422" y="252">L = 2.60</text>
<text class="s" x="422" y="219">L = 2.33</text>
<text class="s" x="422" y="186">L = 2.14</text>
<path class="la dash" d="M92.2,230.3 112.5,214.6 132.9,198.8 153.2,183.0 173.5,167.3 193.8,151.5 214.1,135.7 234.5,120.0 254.8,104.2 275.1,88.4 295.4,72.7"/>
<path class="la" d="M295.4,72.7 306,66" marker-end="url(#d211a)"/>
<circle class="fa" cx="132.9" cy="198.8" r="3.5"/><circle class="fa" cx="173.5" cy="167.3" r="3.5"/><circle class="fa" cx="214.1" cy="135.7" r="3.5"/>
<text class="s ac" x="300" y="76">efficient frontier</text>
<text class="s m" x="60" y="322">fit: L = 1.69 + 406/N^0.34 + 410/D^0.28</text>
</svg>
<figcaption>Each isoFLOP line is one compute budget; each iso-loss curve is one quality level. The best you can do at a budget is the tangency point, and the frontier joins them.</figcaption>
</figure>

## Model vs data sizing: reading the valley

For fixed C, write L(N) = E + A/N^α + B/(C/6N)^β. The first term falls with N; the second rises, because more parameters means fewer tokens for the same compute. The minimum is where the two marginal gains balance - one more parameter buys as much loss as the tokens it displaces.

Properties worth knowing:

- **The valley is broad.** Kaplan's Figure 12: 0.6× to 2.2× the optimal size costs only 20% more compute. Being 2× off is not a disaster; being 10× off is.
- **The frontier is a line in log-log**: N_opt ∝ C^a, D_opt ∝ C^b with a + b = 1.
- **The coefficients are fitted, not laws.** Change the data distribution, tokenizer, precision or inference demand and the constants move (DeepSeek's exponents, above).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three U-shaped loss curves at increasing compute budgets, 10^19, 10^21 and 10^23 FLOPs, each with its minimum marked; the minima join into a frontier that moves right and down as compute grows.">
<path class="ln" d="M70,40 V260 H450"/>
<text class="s m" x="260" y="288" text-anchor="middle">model size N (log) →</text>
<text class="s m" x="26" y="150" text-anchor="middle" transform="rotate(-90 26 150)">loss →</text>
<path class="la" d="M70.0,43.0 79.5,47.3 89.0,50.4 98.5,52.3 108.0,53.2 117.5,53.0 127.0,51.8 136.5,49.5 146.0,46.1 155.5,41.7"/>
<path class="ln" d="M70.0,105.2 79.5,113.7 89.0,121.2 98.5,128.0 108.0,134.0 117.5,139.3 127.0,143.9 136.5,147.9 146.0,151.2 155.5,153.9 165.0,156.1 174.5,157.7 184.0,158.7 193.5,159.2 203.0,159.2 212.5,158.6 222.0,157.6 231.5,156.0 241.0,153.9 250.5,151.3 260.0,148.2 269.5,144.5 279.0,140.3 288.5,135.5 298.0,130.1 307.5,124.1 317.0,117.6 326.5,110.3 336.0,102.4 345.5,93.8 355.0,84.4 364.5,74.2 374.0,63.3 383.5,51.4"/>
<path class="lo" d="M70.0,122.0 79.5,131.5 89.0,140.3 98.5,148.4 108.0,155.8 117.5,162.6 127.0,168.7 136.5,174.4 146.0,179.5 155.5,184.1 165.0,188.3 174.5,192.1 184.0,195.5 193.5,198.5 203.0,201.1 212.5,203.4 222.0,205.4 231.5,207.0 241.0,208.4 250.5,209.5 260.0,210.3 269.5,210.9 279.0,211.1 288.5,211.2 298.0,210.9 307.5,210.4 317.0,209.7 326.5,208.7 336.0,207.5 345.5,206.0 355.0,204.2 364.5,202.2 374.0,199.9 383.5,197.3 393.0,194.4 402.5,191.2 412.0,187.7 421.5,183.8 431.0,179.7 440.5,175.1 450.0,170.2"/>
<text class="s" x="160" y="38">C = 10¹⁹</text>
<text class="s" x="388" y="48">C = 10²¹</text>
<text class="s" x="454" y="168" text-anchor="end">C = 10²³</text>
<circle class="fa" cx="105.8" cy="45.6" r="3.5"/><circle class="fa" cx="197.4" cy="159.2" r="3.5"/><circle class="fa" cx="283.7" cy="211.2" r="3.5"/>
<path class="la dash" d="M105.8,45.6 197.4,159.2 283.7,211.2"/>
<text class="s ac" x="120" y="70">frontier of minima</text>
<text class="s m" x="70" y="278">each curve: one budget, many model sizes</text>
</svg>
<figcaption>Each U is one compute budget: too small a model wastes parameters on too few tokens, too large a model wastes tokens. The minima form the frontier.</figcaption>
</figure>

## Overtraining past Chinchilla (2023-)

Tokens per parameter, TPP = D/N. Chinchilla's headline is about 20.

| model | N | D | TPP |
|---|---|---|---|
| Chinchilla | 70B | 1.4T | 20 |
| LLaMA-1 | 6.7B | 1.0T | 149 |
| Llama 2 | 7B | 2.0T | ~300 |
| Phi-3-mini | 3.8B | 3.3T | 868 |
| Llama 3 | 8B | 15T | ~1,900 |
| Llama 3 | 405B | 15.6T | ~39 |

The reason is inference. Training is paid once; inference is paid per token forever. A smaller model trained longer can match a bigger model's loss while costing far less per token served. Sardana et al. 2024 put inference demand into the Chinchilla objective, both in FLOPs and in dollars: for about 1B requests the optimum is much smaller and longer-trained. They trained 47 models, validated the formula up to 10,000 tokens per parameter, and found that a Chinchilla fit built only from runs at typical ratios (≤ ~100 TPP) overestimates the value of extra data at the extreme.

Evidence that the curves still work out there:

- **Gadre et al. 2024:** 104 models from 0.011B to 6.9B, three data distributions. The law extrapolates in overtraining: it predicts a 1.4B/900B run (32× over-trained) from experiments using 300× less compute, and predicts downstream error with a power law in perplexity using 20× less compute.
- **Muennighoff et al. 2023 (data-constrained):** repeating data up to 4 epochs costs almost nothing - an 8.7B model trained 4 epochs over 44B unique tokens ends 0.5% worse in validation loss than the single-epoch run on 178B unique tokens. Beyond that, repeated tokens are worth less and less, and the value of more compute decays toward zero.

Counterweights:

- At fixed **training** compute, an overtrained model has worse loss than the compute-optimal one. You are paying FLOPs for quality you could have had cheaper.
- Quantization hurts more after heavy overtraining. Kumar et al. 2024 ("Scaling Laws for Precision") find the loss penalty from weight quantization grows with TPP, so the inference savings you were chasing can shrink after post-training quantization.
- Data may run out. The supply of unique text is finite, which is why repeated epochs and synthetic data matter.

Llama 3 states the split explicitly: the 405B flagship is approximately compute-optimal for its budget, while the smaller models are trained much longer than compute-optimal on purpose.

## Diminishing returns

Every law here is a power law plus a floor: L = E + k·X^-α. Each extra unit of X helps less than the last.

- Kaplan: 10× compute → 11% lower loss (10^-0.05).
- Chinchilla's fit: 10× compute → 30% less excess loss (10^-0.154).

Both are small compared with the early gains, and both depend on the fit - which is the point. There is also a floor E (1.69 nats/token in Chinchilla's fit) that no amount of scale removes. Practically: budget many doublings for a modest loss improvement, and expect data quality to move the curve more than the last factor of 2 in compute.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Loss against log compute. The Kaplan fit, slope 0.05, keeps falling below the Chinchilla fit, slope about 0.15, which bends toward the floor E = 1.69.">
<path class="ln" d="M70,60 V250 H440"/>
<text class="s m" x="255" y="278" text-anchor="middle">training compute C (log) →</text>
<text class="s m" x="26" y="155" text-anchor="middle" transform="rotate(-90 26 155)">loss →</text>
<path class="gr dash" d="M70,204 H440"/>
<text class="s m" x="434" y="198" text-anchor="end">floor E = 1.69</text>
<path class="la" d="M122.9,53.9 149.3,77.2 175.7,99.3 202.1,120.1 228.6,139.8 255.0,158.4 281.4,175.9 307.9,192.4 334.3,208.1 360.7,222.8 387.1,236.7 413.6,249.9"/>
<path class="lo" d="M122.9,60.0 149.3,83.4 175.7,102.9 202.1,119.3 228.6,133.1 255.0,144.6 281.4,154.2 307.9,162.3 334.3,169.1 360.7,174.7 387.1,179.5 413.6,183.5 440.0,186.8"/>
<text class="s ac" x="330" y="232">Kaplan fit, C^-0.05</text>
<text class="s ok" x="330" y="160">Chinchilla fit, ≈ C^-0.15</text>
<text class="s m" x="80" y="76">these lines are extrapolations:</text>
<text class="s m" x="80" y="92">the two fits were made on different runs</text>
</svg>
<figcaption>Same axes, two fits: the shallow Kaplan law keeps falling while Chinchilla's bends toward the entropy floor. Outside the fitted range they disagree, which is why you cite the range.</figcaption>
</figure>

## Emergent abilities

Wei et al. 2022 defined an ability as emergent if it is absent in smaller models and present in larger ones, so it cannot be predicted by extrapolating small-model performance.

Schaeffer et al. 2023 argue many claimed emergent abilities are a mirage: for fixed model outputs, nonlinear or discontinuous metrics (exact match, multiple-choice accuracy) produce sharp jumps, while linear or continuous metrics (token-level loss) show smooth curves. They confirmed the metric prediction on InstructGPT/GPT-3 tasks and a BIG-Bench meta-analysis, and produced "emergence" on demand in vision models by picking a metric.

Practical reading: trust scaling laws for loss; distrust extrapolation of a specific benchmark score.

## Scaling law limitations

1. **Loss is not the product.** Downstream accuracy is a different curve (Gadre fits a power law, but that is an extra assumption).
2. **Fit uncertainty.** Different fitting choices give different coefficients (Besiroglu et al.), and reported confidence intervals are often too narrow.
3. **Data dependence.** Exponents shift with data quality and distribution (DeepSeek; Gadre et al.).
4. **Single epoch.** Chinchilla trained on less than one epoch; repeated data needs a different law (Muennighoff et al.).
5. **Inference ignored.** Training-optimal is not deployment-optimal (Sardana et al.).
6. **Tokenizer dependence.** Kaplan notes Nc and Dc depend on vocabulary and tokenization and have no fundamental meaning.
7. **Precision.** The loss curve moves with training and inference precision (Kumar et al.).
8. **Sparsity.** For mixture-of-experts, FLOPs follow the active parameters while memory follows the total - C = 6ND needs the right N.
9. **Extrapolation.** Fits are local. Chinchilla itself sees curvature in the frontier that suggests it still overestimates the optimal size at high compute.
10. **Evaluation.** Contamination and saturation are invisible to a loss-based law.

## A practical recipe

<figure class="dg">
<svg viewBox="0 0 480 414" role="img" aria-label="Planning flow: estimate the compute budget, start at N = square root of C over 120 with D = 20N, then decide whether inference demand is large (shift to a smaller model trained longer) and whether data is limited (repeat up to about 4 epochs), then fit on small runs, validate one mid-size run and commit.">
<defs><marker id="d211b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="60" y="20" width="240" height="42" rx="6"/>
<text class="s" x="180" y="38" text-anchor="middle">1. Estimate the budget C</text>
<text class="s m" x="180" y="54" text-anchor="middle">GPUs × hours × peak × MFU</text>
<path class="ln" d="M180,62 V84" marker-end="url(#d211b)"/>
<rect class="bx" x="60" y="86" width="240" height="42" rx="6"/>
<text class="s" x="180" y="104" text-anchor="middle">2. Start at N = √(C/120)</text>
<text class="s m" x="180" y="120" text-anchor="middle">and D = 20N</text>
<path class="ln" d="M180,128 V148" marker-end="url(#d211b)"/>
<polygon class="bxa" points="180,152 300,192 180,232 60,192"/>
<text class="s" x="180" y="188" text-anchor="middle">big inference</text>
<text class="s" x="180" y="204" text-anchor="middle">demand?</text>
<path class="la" d="M300,192 H322" marker-end="url(#d211b)"/>
<text class="s ac" x="306" y="184">yes</text>
<rect class="bxo" x="324" y="164" width="144" height="56" rx="6"/>
<text class="s" x="396" y="184" text-anchor="middle">shift left:</text>
<text class="s" x="396" y="200" text-anchor="middle">smaller N, more D</text>
<text class="s m" x="396" y="214" text-anchor="middle">(Sardana et al.)</text>
<path class="ln" d="M180,232 V254" marker-end="url(#d211b)"/>
<text class="s m" x="188" y="248">no</text>
<rect class="bx" x="60" y="256" width="240" height="42" rx="6"/>
<text class="s" x="180" y="274" text-anchor="middle">3. Fit on small runs</text>
<text class="s m" x="180" y="290" text-anchor="middle">L = E + A/N^α + B/D^β</text>
<path class="ln" d="M180,298 V320" marker-end="url(#d211b)"/>
<rect class="bxo" x="60" y="322" width="240" height="42" rx="6"/>
<text class="s" x="180" y="340" text-anchor="middle">4. Validate one mid-size run</text>
<text class="s m" x="180" y="356" text-anchor="middle">check the prediction, then commit</text>
<text class="s m" x="60" y="392">If data is the limit: repeat up to ~4 epochs, then expect steep decay.</text>
<text class="s m" x="60" y="408">The valley is flat: 2× off costs about 20% more compute, not 2×.</text>
</svg>
<figcaption>A budget turns into a starting point, the starting point bends for inference and data, and small runs decide the final size.</figcaption>
</figure>

## Sources

- Kaplan et al. 2020, *Scaling Laws for Neural Language Models* - arxiv.org/abs/2001.08361
- Hoffmann et al. 2022, *Training Compute-Optimal Large Language Models* (Chinchilla) - arxiv.org/abs/2203.15556
- Besiroglu et al. 2024, *Chinchilla Scaling: A replication attempt* - arxiv.org/abs/2404.10102
- Sardana et al. 2024, *Beyond Chinchilla-Optimal* - arxiv.org/abs/2401.00448
- Gadre et al. 2024, *Language models scale reliably with over-training and on downstream tasks* - arxiv.org/abs/2403.08540
- Muennighoff et al. 2023, *Scaling Data-Constrained Language Models* - arxiv.org/abs/2305.16264
- Hestness et al. 2017, *Deep Learning Scaling is Predictable, Empirically* - arxiv.org/abs/1712.00409
- DeepSeek-AI 2024, *DeepSeek LLM* - arxiv.org/abs/2401.02954
- Kumar et al. 2024, *Scaling Laws for Precision* - arxiv.org/abs/2411.04330
- Wei et al. 2022, *Emergent Abilities of Large Language Models* - arxiv.org/abs/2206.07682
- Schaeffer et al. 2023, *Are Emergent Abilities of Large Language Models a Mirage?* - arxiv.org/abs/2304.15004
- Touvron et al. 2023, *LLaMA* - arxiv.org/abs/2302.13971
- Touvron et al. 2023, *Llama 2* - arxiv.org/abs/2307.09288
- Grattafiori et al. 2024, *The Llama 3 Herd of Models* - arxiv.org/abs/2407.21783
- Abdin et al. 2024, *Phi-3 Technical Report* - arxiv.org/abs/2404.14219
- Qwen Team 2024, *Qwen2.5* - arxiv.org/abs/2412.15115
- Chowdhery et al. 2022, *PaLM* - arxiv.org/abs/2204.02311
- Wikipedia, *Neural scaling law* - en.wikipedia.org/wiki/Neural_scaling_law

## The single fact

Loss is a power law in N, D and C with a floor, and the only decision is where to sit on the C = 6ND hyperbola: Chinchilla's data says about 20 tokens per parameter, and deployment deliberately moves right of that because inference is paid forever and training once.
