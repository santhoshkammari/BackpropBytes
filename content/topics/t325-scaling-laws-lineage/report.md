# 325 — Scaling laws lineage

**Part:** 09 Large Language Models › Pretraining — Data, Objective & Scaling
**Status:** research done
**Sources:** the primary papers cited inline (arXiv ids), plus the long read in the same section and Lilian Weng's 2026 survey. Full list in §12.

## 0. What this is

A scaling law is a small empirical equation that predicts a language model's loss `L` from three numbers: parameters `N`, training tokens `D`, and training compute `C`. The value is that you can measure it on cheap runs and use it to choose an expensive one before you pay for it.

The lineage is short, and every step overturned the previous allocation advice:

| era | paper | advice |
|---|---|---|
| 2020 | Kaplan et al., arXiv:2001.08361 | loss is a power law; with more compute, grow the model much faster than the data |
| 2022 | Hoffmann et al. (Chinchilla), arXiv:2203.15556 | grow model and data equally; about 20 tokens per parameter |
| 2023 | Muennighoff et al., arXiv:2305.16264; Hernandez et al., arXiv:2205.10487 | data is finite: repetition helps, then decays; dedup matters |
| 2024 | Sardana et al., arXiv:2401.00448; Llama 3, arXiv:2407.21783 | inference is not free: train smaller and much longer |
| 2025–26 | arXiv:2503.04715, 2502.05172, 2507.17702, 2609.08690 | the law is conditional: LR, batch size, sparsity, precision each get their own law |

Two rules of interpretation before anything else:

- A scaling law is **conditional on a data distribution and a tokenizer**. Constants fitted on WebText2 or MassiveText do not transfer for free (DeepSeek LLM, arXiv:2401.02954, makes this explicit).
- A scaling law predicts **loss**, not capability. The loss curve is smooth; a benchmark score built from an all-or-nothing metric need not be (Wei et al., arXiv:2206.07682, vs Schaeffer et al., arXiv:2304.15004).

## 1. The variables and the compute identity

- `N` = parameters. Kaplan et al. counted **non-embedding** parameters; Chinchilla counted **all** parameters. The embedding matrix is `n_vocab × d_model` (Llama 3: 128,000 × 8,192 ≈ 1.05B, a large fraction of an 8B model), so the choice matters at small scale and washes out at large scale. Weng's survey (2026) notes this as one reason the two papers disagreed.
- `D` = training tokens processed. A repeated token counts again; `U` is the number of unique tokens (see §5).
- `C` = training compute in FLOPs.

The identity that ties them together:

```text
C ≈ 6 · N · D        (Kaplan et al. eq. 2.1-5, Chinchilla eq. 1)

one token through the model:
  forward    ≈ 2N   (each weight: one multiply + one add)
  backward   ≈ 4N   (gradient wrt input + gradient wrt weight)
  total      ≈ 6N   per token
  × D tokens → C ≈ 6ND
```

Kaplan writes it as `C ≈ 6NBS` (batch × steps); the two forms are the same because `D = B·S`.

The one number that summarizes an allocation is the ratio

```text
k = D / N        "tokens per parameter", or the token horizon
```

Chinchilla's answer is `k ≈ 20`; Llama 3 8B uses `k ≈ 1,875`. Most of this report is about why both can be right.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="One token costs 2N FLOPs in the forward pass and 4N in the backward pass, so 6N per token. Times D tokens this gives the training compute C = 6ND.">
<defs><marker id="p325r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="120" y="20" width="240" height="40" rx="6"/>
<text class="s" x="240" y="45" text-anchor="middle">1 token through the model</text>
<path class="ln" d="M190,60 V98" marker-end="url(#p325r1)"/>
<path class="ln" d="M290,60 V98" marker-end="url(#p325r1)"/>
<rect class="bx" x="100" y="100" width="180" height="40" rx="6"/>
<text class="s" x="190" y="125" text-anchor="middle">forward: 2N</text>
<rect class="bx" x="300" y="100" width="120" height="40" rx="6"/>
<text class="s" x="360" y="125" text-anchor="middle">backward: 4N</text>
<path class="ln" d="M190,140 V168" marker-end="url(#p325r1)"/>
<path class="ln" d="M360,140 V168" marker-end="url(#p325r1)"/>
<rect class="bx" x="100" y="170" width="320" height="40" rx="6"/>
<text class="s" x="260" y="195" text-anchor="middle">6N FLOPs per token (forward + backward)</text>
<path class="ln" d="M260,210 V238" marker-end="url(#p325r1)"/>
<rect class="bxo" x="100" y="240" width="320" height="40" rx="6"/>
<text class="s" x="260" y="265" text-anchor="middle">C ≈ 6ND  ·  D = k·N  →  N = √(C / 6k)</text>
</svg>
<figcaption>The whole budget arithmetic: 6N FLOPs per token, and once you fix tokens per parameter you can solve directly for the model size a budget buys.</figcaption>
</figure>

## 2. Kaplan et al. 2020: the power laws (arXiv:2001.08361)

**Setup.** Decoder-only Transformers on WebText2, from 768 to 1.5B non-embedding parameters, 22M to 23B tokens, 1024-token context, no data repetition.

**Three marginal laws** (their eq. 1.1–1.3):

```text
L(N)     = (Nc / N)^0.076        Nc = 8.8e13   (non-embedding params)
L(D)     = (Dc / D)^0.095        Dc = 5.4e13   tokens
L(Cmin)  = (Cc / Cmin)^0.050     Cc = 3.1e8    PF-days
```

**Joint law** (eq. 1.5, fit with `αD = 0.103`):

```text
L(N, D) = [ (Nc/N)^(0.076/0.103) + Dc/D ]^0.103
```

**Allocation** (eq. 6.1 and 1.7): `N ∝ C^0.73`, `B ∝ C^0.24`, `S ∝ C^0.03`, and since `D = C/(6N)`, `D ∝ C^0.27`. So a 10× compute increase buys 5.4× parameters (`10^0.73 = 5.37`) but only 1.9× tokens (`10^0.27 = 1.86`). Chinchilla quotes the same advice as 5.5× and 1.8×.

**Overfitting boundary** (eq. 4.4): `D ≳ 5e3 · N^0.74`. Every 8× in parameters needs only about 5× more data to avoid a penalty.

**What the paper says to do.** "Optimally compute-efficient training involves training very large models on a relatively modest amount of data and stopping significantly before convergence." That sentence justified the GPT-3 era: GPT-3 was 175B parameters on 300B tokens, `k = 1.7`.

**What survived and what did not.** The power-law form, `C ≈ 6ND`, the sample-efficiency of larger models, and the method (fit small, extrapolate) all survived. The exponents did not. Three reasons, from the sources:

1. The learning-rate schedule was fixed for every model in Kaplan's sweep. Chinchilla §2 argues that intermediate losses for runs shorter than the schedule horizon are overestimates, which makes small models look worse than they are and biases the fit toward growing `N`.
2. Most Kaplan runs were below 100M parameters (Chinchilla §2), where embedding parameters distort `N`. Weng's survey cites Pearce & Song (2024) for a careful treatment: the exponent changes once you convert between total and non-embedding parameters.
3. Extrapolating a straight-line fit over several decades amplifies small fit errors (Weng's survey's "toy simulation" point).

## 3. The Chinchilla correction (arXiv:2203.15556)

**Setup.** Over 400 models, 70M to 16B parameters, 5B to 500B tokens, MassiveText, with a cosine schedule matched to each model's token horizon.

**Three independent estimates** of `N_opt ∝ C^a`, `D_opt ∝ C^b` (their Table 2):

| method | a | b |
|---|---|---|
| 1. minimum over training curves | 0.50 (0.488–0.502) | 0.50 (0.501–0.512) |
| 2. IsoFLOP profiles | 0.49 (0.462–0.534) | 0.51 (0.483–0.529) |
| 3. parametric loss fit | 0.46 (0.454–0.455) | 0.54 (0.542–0.543) |
| Kaplan et al. (2020) | 0.73 | 0.27 |

**Parametric form** (their eq. 10):

```text
L(N, D) = E + A/N^0.34 + B/D^0.28       E = 1.69, A = 406.4, B = 410.7
```

`E` is the irreducible loss (the entropy of text); the other two terms are the finite-model and finite-data penalties.

**The result.** Since `a ≈ b ≈ 0.5`, model size and tokens should grow in equal proportion: `N ∝ D ∝ √C`. The ratio `D/N` is then constant, and the fitted constant is about 20. Their Table 3:

| parameters | compute-optimal tokens | FLOPs |
|---|---|---|
| 400M | 8.0B | 1.92e19 |
| 1B | 20.2B | 1.21e20 |
| 10B | 205.1B | 1.23e22 |
| 67B | 1.5T | 5.76e23 |
| 175B | 3.7T | 3.85e24 |
| 1T | 21.2T | 1.27e26 |

**The decisive experiment.** Gopher is 280B parameters on 300B tokens. Chinchilla is 70B on 1.4T, at the same training compute. Chinchilla wins on nearly everything: MMLU 67.5% (the abstract; 67.6% in Table 6) against Gopher's 60.0%, BIG-bench 65.1% against 54.4%, WikiText-103 perplexity 7.16 against 7.75, LAMBADA 77.4% against 74.5%. The smaller model is also cheaper to fine-tune and serve.

The consequence: every model of the GPT-3 era was badly undertrained. GPT-3's `k = 1.7` is about 12× below 20, and Gopher's `k = 1.07` is about 19× below.

### 3.1 The replication attempt (arXiv:2404.10102)

Besiroglu et al. reconstructed the plotted data behind Chinchilla's third method and tried to fit it. Their findings:

- The reported estimates are inconsistent with the paper's first two methods and do not fit the extracted data well.
- The reported confidence intervals are implausibly narrow: intervals that tight would need more than 600,000 experiments, while fewer than 500 were run.
- Their own rederivation gives `α ≈ 0.348`, `β ≈ 0.366`, `a ≈ 0.513`, `b ≈ 0.487`, which implies about **25.6 tokens per parameter**.

What survives: methods 1 and 2 and the rederived fit all land in `k ≈ 20–26`, so the practical rule is robust. What does not survive: the claim that the exponents are known to two decimals, or that 20 is exact. Treat `k = 20` as a round center of a 20–26 range.

## 4. Beyond Chinchilla-optimal (2023–24): count inference

Chinchilla minimizes loss per **training** FLOP. A deployed model also spends FLOPs on every token it serves, and inference cost per token is roughly `2N` (one forward pass). Over a model's life:

```text
C_total = C_train + C_inference ≈ 6ND + 2N·D_inf
```

where `D_inf` is the total number of tokens served. Now a parameter costs twice: once in training, once in every inference token. A training token costs once. So the optimum shifts toward **fewer parameters and more training tokens**. That is why the 20× rule is a floor for a research model, not a ceiling for a product.

**Sardana, Portes, Doubov & Frankle 2024** (arXiv:2401.00448). They add an inference-demand term to the Chinchilla parametric law and re-derive the optimum, both in compute and in dollars. Their results:

- With significant demand (about 1B requests), the optimum is "substantially smaller and longer" than Chinchilla, up to thousands of tokens per parameter.
- They trained 47 models to validate it and found quality keeps improving up to 10,000 tokens per parameter.
- Worked example: a developer who expects 2T inference tokens and is about to train a 13B model saves `1.7e22` FLOPs (17% of lifetime compute) by training a 7B model on more data instead.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Log-log plot of optimal parameters against compute. Both lines start at the same small-compute anchor. The Kaplan line rises steeply with slope 0.73, so 10 times compute buys 5.4 times parameters. The Chinchilla line rises with slope 0.50, so 10 times compute buys only 3.2 times parameters but also 3.2 times more tokens.">
<text class="s m" x="260" y="22" text-anchor="middle">optimal parameters N vs compute C (both log)</text>
<line class="gr" x1="80" y1="250" x2="440" y2="250"/>
<line class="gr" x1="80" y1="250" x2="80" y2="60"/>
<line class="gr" x1="200" y1="250" x2="200" y2="60"/>
<line class="gr" x1="320" y1="250" x2="320" y2="60"/>
<line class="gr" x1="80" y1="187" x2="440" y2="187"/>
<line class="gr" x1="80" y1="123" x2="440" y2="123"/>
<text class="s m" x="80" y="266" text-anchor="middle">C</text>
<text class="s m" x="200" y="266" text-anchor="middle">10C</text>
<text class="s m" x="320" y="266" text-anchor="middle">100C</text>
<text class="s m" x="440" y="266" text-anchor="middle">1000C</text>
<text class="s m" x="74" y="254" text-anchor="end">N</text>
<text class="s m" x="74" y="191" text-anchor="end">10N</text>
<text class="s m" x="74" y="127" text-anchor="end">100N</text>
<text class="s m" x="74" y="64" text-anchor="end">1000N</text>
<path class="la" d="M80,250 L440,111"/>
<path class="lo" d="M80,250 L440,155"/>
<circle class="fa" cx="80" cy="250" r="4"/>
<text class="s ac" x="436" y="98" text-anchor="end">Kaplan: N ∝ C^0.73</text>
<text class="s ok" x="436" y="212" text-anchor="end">Chinchilla: N ∝ C^0.50</text>
<text class="s m" x="20" y="290">10× compute → 5.4× params (Kaplan) or 3.2× (Chinchilla)</text>
</svg>
<figcaption>Kaplan's steeper line says spend new compute on parameters; Chinchilla's shallower line says split it evenly, which puts you lower on the plot (smaller N, more D).</figcaption>
</figure>

**Llama 3** (arXiv:2407.21783) is the industrial version of the same argument. The herd is 8B, 70B and 405B trained on about 15T multilingual tokens (15.6T for the 405B). Derived ratios: the 8B has `15T / 8B = 1,875` tokens per parameter (about 94× Chinchilla), the 405B has `15.6T / 405B ≈ 38.5`. The paper says it plainly: smaller Llama 3 models are "trained far beyond the point of compute optimal training, effectively trading training compute for inference efficiency."

Their own scaling fit (`α = 0.53`, `A = 0.29`) extrapolated to the 405B budget of `3.8e25` FLOPs suggests 402B parameters on 16.55T tokens. Arithmetic check: `6 × 405e9 × 15.6e12 = 3.79e25`. So the 405B is roughly compute-optimal while the 8B is deliberately not.

Intermediate points on the same path: LLaMA-1 trained 7B and 13B on 1.0T tokens (`k = 143`) and 33B/65B on 1.4T; Llama 2 scaled data again (the Llama 3 paper compares to 1.8T).

**Quality instead of quantity.** phi-3-mini (arXiv:2404.14219) is 3.8B parameters trained on 3.3T tokens (`k ≈ 868`) of heavily filtered web text plus synthetic data, reaching about 69% on MMLU. It is the same "train longer" move, but the extra tokens are curated rather than scraped.

**Precision enters the same trade-off.** "Scaling Laws for Precision" (arXiv:2411.04330) finds that the loss penalty from post-training quantization grows with the number of training tokens. At a fixed serving precision, more pretraining data can eventually be actively harmful. So the lifetime objective is not just `N` and `D`: it includes the precision you serve at.

**Test-time compute is another axis.** Snell et al. (arXiv:2408.03314) study how to spend inference compute and find it can be a better use of a fixed budget than a larger model for some prompts. The allocation problem now has three buckets: parameters, training tokens, inference tokens.

**A data-specific refit.** DeepSeek LLM (arXiv:2401.02954) re-fits the law on its own corpus, replaces raw parameter count `N` with non-embedding FLOPs per token `M` (which includes attention cost), and trains 7B and 67B models on 2T tokens. Its abstract states the motivation: prior scaling papers "present varying conclusions." That is the honest state of the art: the shape is stable, the constants are local.

## 5. Compute-optimal training and the data wall

The Chinchilla recipe assumes unlimited unique data. It is not unlimited.

**The estimate.** Villalobos et al. (arXiv:2211.04325, v2 2024) estimate the stock of public human text and project training-set growth. Their conclusion: if trends continue, datasets reach the stock of public human text between **2026 and 2032**, with a median of **2028** (one or two years earlier if models are overtrained). At that point training runs would be using around `5e28` FLOPs. Note that "stock" is not "usable": deduplication, quality filtering and licensing cut it hard, and the paper's own stock estimates (hundreds of trillions of raw web tokens) are much larger than what a clean corpus contains.

**The responses**, roughly in the order the field tried them:

1. Repeat the data.
2. Improve the data (dedup, filter, reweight).
3. Generate data (synthetic).
4. Use other modalities.
5. Overtrain small models (inference-aware).
6. Change the architecture (MoE, sparse attention).

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="A list of six responses to the data wall: repeat data, improve data, synthetic data, multimodal data, mixture of experts, and inference-aware overtraining, each with its limit noted.">
<defs><marker id="p325r5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="60" y="16" width="360" height="36" rx="6"/>
<text class="s" x="240" y="39" text-anchor="middle">unique high-quality text is finite</text>
<path class="ln" d="M60,34 H40 V322"/>
<circle class="fa" cx="40" cy="83" r="4"/><rect class="bx" x="60" y="65" width="360" height="36" rx="5"/><text class="s" x="72" y="88">repeat data</text><text class="s m" x="408" y="88" text-anchor="end">≈4 epochs, then decays</text>
<circle class="fa" cx="40" cy="128" r="4"/><rect class="bx" x="60" y="110" width="360" height="36" rx="5"/><text class="s" x="72" y="133">improve data</text><text class="s m" x="408" y="133" text-anchor="end">dedup, filter, reweight</text>
<circle class="fa" cx="40" cy="173" r="4"/><rect class="bx" x="60" y="155" width="360" height="36" rx="5"/><text class="s" x="72" y="178">synthetic data</text><text class="s m" x="408" y="178" text-anchor="end">model-collapse risk</text>
<circle class="fa" cx="40" cy="218" r="4"/><rect class="bx" x="60" y="200" width="360" height="36" rx="5"/><text class="s" x="72" y="223">multimodal</text><text class="s m" x="408" y="223" text-anchor="end">images, video, audio</text>
<circle class="fa" cx="40" cy="263" r="4"/><rect class="bx" x="60" y="245" width="360" height="36" rx="5"/><text class="s" x="72" y="268">mixture of experts</text><text class="s m" x="408" y="268" text-anchor="end">capacity per FLOP</text>
<circle class="fa" cx="40" cy="308" r="4"/><rect class="bxo" x="60" y="290" width="360" height="36" rx="5"/><text class="s" x="72" y="313">inference-aware</text><text class="s m" x="408" y="313" text-anchor="end">small model, long training</text>
</svg>
<figcaption>The data wall is not one problem, so there is no single fix: each response buys a different kind of headroom, and each has a limit.</figcaption>
</figure>

### 5.1 Repetition has a law too

- **Hernandez et al. 2022** (arXiv:2205.10487). Mostly-unique data with a small fraction repeated many times. Repeating just **0.1% of the data 100 times** degrades an 800M model to the quality of a 400M one, even though 90% of training tokens stay unique. They see a **double-descent** pattern: loss can rise midway through training and then fall. Mechanistic analysis points to damaged induction heads (copying circuits): capacity shifts from generalization to memorization.
- **Muennighoff et al. 2023** (arXiv:2305.16264). About 400 runs, 10M to 9B parameters, up to 900B tokens and hundreds of epochs. Up to **4 epochs** of repeated data is indistinguishable from unique data at fixed compute; beyond that the value of a repeated token decays. Their effective-data law:

```text
D' = U + U · R*_D · (1 − e^(−R_D / R*_D))      R_D = epochs − 1

fitted:  R*_D = 15.39   R*_N = 5.31
```

The value plateaus at `U·(1 + R*_D)`: no amount of repetition is worth more than about 16 epochs of unique data. And because `R*_N < R*_D`, excess parameters lose value faster than repeated tokens, so in a data-constrained world you should spend extra compute on **more epochs before more parameters**.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Curve of effective data D prime over unique data U against epochs on a log axis. It starts at 1 epoch equals 1, passes 4 epochs at about 3.7, 16 epochs at about 10.6, and flattens toward a cap of about 16.4 epochs.">
<text class="s m" x="270" y="22" text-anchor="middle">effective data D′/U vs epochs (Muennighoff et al.)</text>
<line class="gr" x1="100" y1="56" x2="100" y2="240"/>
<line class="gr" x1="100" y1="240" x2="445" y2="240"/>
<line class="gr" x1="100" y1="200" x2="445" y2="200"/>
<line class="gr" x1="100" y1="160" x2="445" y2="160"/>
<line class="gr" x1="100" y1="120" x2="445" y2="120"/>
<line class="gr" x1="100" y1="80" x2="445" y2="80"/>
<text class="s m" x="92" y="244" text-anchor="end">0</text>
<text class="s m" x="92" y="204" text-anchor="end">4</text>
<text class="s m" x="92" y="164" text-anchor="end">8</text>
<text class="s m" x="92" y="124" text-anchor="end">12</text>
<text class="s m" x="92" y="84" text-anchor="end">16</text>
<text class="s m" x="100" y="256" text-anchor="middle">1</text>
<text class="s m" x="163.9" y="256" text-anchor="middle">2</text>
<text class="s m" x="227.8" y="256" text-anchor="middle">4</text>
<text class="s m" x="291.6" y="256" text-anchor="middle">8</text>
<text class="s m" x="355.4" y="256" text-anchor="middle">16</text>
<text class="s m" x="419.2" y="256" text-anchor="middle">32</text>
<text class="s m" x="18" y="150" text-anchor="middle" transform="rotate(-90 18 150)">D′/U</text>
<text class="s m" x="270" y="272" text-anchor="middle">epochs (log)</text>
<path class="ln dash" d="M100,76 H440"/>
<text class="s m" x="440" y="68" text-anchor="end">cap ≈ 1 + R*_D ≈ 16.4</text>
<path class="lo" d="M100,230 L146.2,223.6 L176.8,217.5 L199.7,211.7 L218.1,206.1 L233.4,200.7 L246.5,195.5 L258.0,190.6 L268.2,185.9 L277.4,181.3 L285.7,177.0 L293.4,172.8 L300.4,168.8 L307.0,165.0 L313.1,161.3 L318.9,157.8 L324.3,154.4 L329.4,151.2 L334.3,148.1 L338.9,145.1 L343.2,142.2 L347.4,139.5 L351.4,136.9 L355.3,134.4 L358.9,132.0 L362.5,129.6 L365.9,127.4 L369.2,125.3 L372.4,123.3 L375.4,121.3 L378.4,119.5 L381.3,117.7 L384.1,115.9 L386.8,114.3 L389.4,112.7 L392.0,111.2 L394.4,109.8 L396.9,108.4 L399.2,107.1 L401.5,105.9 L403.7,104.7 L405.9,103.5 L408.0,102.4 L410.1,101.3 L412.1,100.3 L414.1,99.3 L416.0,98.3 L417.9,97.4 L419.7,96.5 L421.5,95.6 L423.3,94.8 L425.0,94.0 L426.7,93.2 L428.4,92.4 L430.0,91.7 L431.6,91.0 L433.1,90.3 L434.6,89.7 L436.1,89.0 L437.6,88.4 L439.0,87.8 L440.0,87.4"/>
<circle class="fo" cx="227.8" cy="202.7" r="5"/>
<text class="s ok" x="240" y="216">4 epochs ≈ fresh</text>
</svg>
<figcaption>Each extra epoch adds less than the one before: the effective-data curve bends toward a hard cap, so repetition is a bridge, not a substitute for unique tokens.</figcaption>
</figure>

- **Prescriptive Scaling Laws for Data Constrained Training** (arXiv:2605.01640, COLM 2026). They model the excess loss under repetition as a simple additive overfitting penalty on top of the Chinchilla form and find it fits well. Their conclusions: beyond a point further repetition is counterproductive and compute is better spent on capacity, and strong weight decay (`λ = 1.0`) reduces the overfitting coefficient by about 70%. That gives a scaling-law explanation for why data-constrained runs want weight decay an order of magnitude larger than the usual recipe.
- **Model collapse.** Shumailov et al. (arXiv:2305.17493, "The Curse of Recursion") show that training on recursively generated data causes irreversible defects: the tails of the original distribution disappear. Synthetic data works best where it can be verified (code that compiles, math that checks), not where it is merely plausible.

## 6. The rest of the lineage: laws for everything

Once `N` and `D` were understood, the same method moved to every other knob.

- **Hyperparameter transfer (μP).** Tensor Programs V (arXiv:2203.03466): in maximal update parametrization, many optimal hyperparameters stay stable as width grows, so you tune at 13M parameters and zero-shot transfer to 350M or 6.7B. This is how you choose a learning rate when you cannot afford a sweep at scale.
- **Learning rate and batch size.** "Step Law" (arXiv:2503.04715) trains 3,700 models over 100T tokens (~1M H800 GPU-hours) and finds the optimal LR is a power law in `N` and `D`, while optimal batch size is driven mainly by `D`. Their predictions are within 0.094% of exhaustive search. "Scaling Optimal LR Across Token Horizons" (arXiv:2409.19913) finds the optimal LR **decreases** as the token horizon grows, so a long run tuned for a short horizon is mis-tuned; they argue LLaMA-1 used too high an LR.
- **Mixture of Experts.** Joint MoE scaling laws (arXiv:2502.05172) fit loss in active parameters, data and expert count over 280 experiments up to 2.7B active/5B total, and find MoE can be more memory-efficient than dense under a memory budget. Efficiency Leverage (arXiv:2507.17702) defines EL as the compute advantage over a dense equivalent, finds EL follows power laws in activation ratio and compute with expert granularity as a nonlinear modulator (300 models up to 28B), and validates it: Ling-mini-beta (0.85B active) matched a 6.1B dense model on 1T tokens with over 7× less compute. Finally, hyperparameter scaling across MoE sparsity (arXiv:2609.08690, 1,800 runs, ~20T tokens, 200k H800 GPU-hours) shows that neither total nor active parameter count alone explains the optimal LR and batch size: the activation ratio enters as an extra multiplicative power-law factor, reconciling earlier conflicting findings.
- **Emergence, and its critique.** Wei et al. (arXiv:2206.07682) define emergent abilities as those absent in small models and present in large ones, so they cannot be predicted by extrapolating smaller models. Schaeffer et al. (arXiv:2304.15004) counter that the sharp jumps are an artifact of the metric: nonlinear or discontinuous metrics manufacture emergence, while linear or continuous metrics show smooth, predictable improvement. Both can be true at once, because the loss is smooth while a pass/fail score is not.
- **Predictable scaling in practice.** The GPT-4 technical report (arXiv:2303.08774) says its infrastructure allowed it to predict some aspects of GPT-4's performance from models trained with no more than 1/1,000th of its compute.
- **Architecture changes the law.** Qwen3.8-Next (arXiv:2608.30320) reports a 125B-total/6B-active sparse model that leads its 397B-A17B predecessor on 8 of 14 pretraining benchmarks while using one third of the training tokens and roughly one ninth of the training FLOPs. The exponents are properties of a recipe, not of "language models" in general.
- **The survey.** Lilian Weng's 2026 post "Scaling Laws" collects the lineage, the fitting tricks and the data-limited regime in one place.

## 7. How to use this in practice

```text
1. Convert the budget to FLOPs: C = 6ND, or GPU-hours × peak FLOPS × MFU.
2. Pick k = D/N:
     training-only research model         k ≈ 20
     model that will serve many tokens    k ≈ 100–2000 (Sardana et al. formula if D_inf is known)
3. Solve: N = sqrt(C / 6k), D = k·N.
4. Re-fit on your own data and tokenizer: at least 10 small runs over 2+ decades,
   fit L = E + A/N^α + B/D^β (Chinchilla form) and check the residuals.
5. Match the LR schedule to D (a short-horizon schedule overestimates long-run loss).
6. For MoE, count active parameters for compute per token and total parameters for memory.
7. Report C and D with every parameter count, or the comparison is meaningless.
```

## 8. Gotchas and wrong beliefs

- **"20 tokens per parameter is optimal."** Only if inference is free and data is infinite. It is the training-only optimum; production models sit far above it.
- **"Chinchilla says bigger models are worse."** It says that at fixed compute you were spending too much on parameters. The 70B Chinchilla beat a 280B Gopher at the same budget, but Chinchilla's own Table 3 still scales `N` with `C`.
- **"Scaling laws continue forever."** They are power laws plus an irreducible term (`E = 1.69` nats in Chinchilla's fit). They must bend eventually; what is uncertain is when.
- **"Loss and capability are the same curve."** Loss is smooth; a benchmark built from exact-match scoring can jump, and some apparent jumps are metric artifacts.
- **"Repeating data is free."** About 4 epochs is nearly free; after that each epoch is worth less, and small repeated fractions can be worse than none.
- **"The exponents are exact."** Three methods gave `a = 0.46–0.50` and the replication got `0.51`. Fit uncertainty is real.
- **"Kaplan was simply wrong."** The functional form, the compute identity and the method were right; the exponents were biased by the experimental setup.
- **"Tokens per parameter is universal across tokenizers."** It is not even the right comparison metric across tokenizers; use bits per byte for that.

## 9. The lineage on one table

| year | paper | question | answer | what changed |
|---|---|---|---|---|
| 2020 | Kaplan et al. 2001.08361 | how does loss scale? | `L ∝ N^-0.076, D^-0.095, C^-0.050` | power laws are real and usable |
| 2022 | Hoffmann et al. 2203.15556 | how to split a compute budget? | `N ∝ D ∝ C^0.5`, `D ≈ 20N` | models were undertrained |
| 2022 | Hernandez et al. 2205.10487 | does repeated data hurt? | yes, after a point; double descent | data quality/duplication matters |
| 2023 | Muennighoff et al. 2305.16264 | how to train with finite data? | 4 epochs ≈ fresh, then `D'` saturates | data-constrained law |
| 2024 | Besiroglu et al. 2404.10102 | is Chinchilla reproducible? | exponents uncertain, `k ≈ 20–26` | error bars on the rule |
| 2024 | Sardana et al. 2401.00448 | what if inference matters? | smaller, longer: up to 10,000 tokens/param | lifetime objective |
| 2024 | Llama 3 2407.21783 | what do frontier labs do? | 15T tokens, 1,875 tokens/param at 8B | overtraining in production |
| 2024 | Villalobos et al. 2211.04325 | when do we run out of text? | 2026–2032, median 2028 | data wall dated |
| 2024 | Kumar et al. 2411.04330 | what about precision? | quantization error grows with tokens | precision joins the objective |
| 2025 | arXiv:2503.04715 | what LR and batch at scale? | LR from `N,D`; batch from `D` | hyperparameters get laws |
| 2025 | arXiv:2502.05172, 2507.17702 | how do MoE models scale? | laws in active params/experts/sparsity | architecture-specific laws |
| 2026 | arXiv:2605.01640, 2609.08690 | data-limited and sparse MoE? | overfitting penalty; activation ratio factor | laws keep specializing |

## 10. Recall

1. At fixed training compute, what split do Kaplan et al. recommend, and what split does Chinchilla recommend?
2. Why is Llama 3 8B trained at about 1,875 tokens per parameter without contradicting Chinchilla?
3. What happens to the value of repeated data after about four epochs, and what two fitted constants describe it?
4. Why did Kaplan's and Chinchilla's exponents differ so much?
5. What is the formula for training FLOPs, and how many FLOPs per token does one forward pass cost?

<details><summary>Answers</summary>

1. Kaplan: grow parameters much faster than data (`N ∝ C^0.73`, `D ∝ C^0.27`, so 10× compute buys 5.4× parameters and 1.9× tokens). Chinchilla: grow both equally (`N ∝ D ∝ C^0.5`, 3.2× each per 10× compute), about 20 tokens per parameter.
2. Chinchilla minimizes training compute only. Inference costs about `2N` per served token, so a smaller model that serves many tokens is cheaper over its lifetime; Llama 3's paper says the smaller models trade training compute for inference efficiency on purpose.
3. It decays: each extra epoch adds less than the last, and the total plateaus at about 16 epochs' worth of unique data. Muennighoff et al. fit `D' = U + U·R*_D·(1 − e^(−R_D/R*_D))` with `R*_D ≈ 15.4` and `R*_N ≈ 5.3`.
4. Kaplan used a fixed learning-rate schedule, mostly smaller models where embedding parameters distort `N`, and extrapolated a log-log fit over several decades. Chinchilla matched the schedule to the token horizon, trained larger models, and counted total parameters. The replication attempt also showed Chinchilla's third-method fit had overstated precision.
5. `C ≈ 6ND` FLOPs for training. One forward pass costs about `2N` FLOPs per token; the backward pass about `4N`; so `6N` per token for training.

</details>

## 11. Key facts

- `C ≈ 6ND`; tokens per parameter `k = D/N` is the one number that summarizes an allocation.
- Kaplan 2020: `L ∝ N^-0.076`, `D^-0.095`, `C^-0.050`, so `N ∝ C^0.73` and `D ∝ C^0.27`.
- Chinchilla 2022: `N ∝ D ∝ C^0.5`, so `k ≈ 20`; 70B on 1.4T beat 280B on 300B at equal compute (MMLU 67.5 vs 60.0).
- Inference-aware 2024: Llama 3 8B is 15T/8B = 1,875 tokens per parameter (~94× Chinchilla), chosen to trade training compute for cheaper serving; Sardana et al. predict this from a lifetime-cost objective.
- Data is finite: the data wall is projected at 2026–2032 (median 2028); repetition is worth about 4 epochs at full value, then decays with `R*_D ≈ 15.4`.
- The exponents are fits, not constants: methods gave `a = 0.46–0.50`, the replication `0.51`, and different data/tokenizers shift the constants.

## 12. Sources

Primary papers (all arXiv):

- Kaplan et al. 2020, *Scaling Laws for Neural Language Models* — arXiv:2001.08361
- Hoffmann et al. 2022, *Training Compute-Optimal Large Language Models* — arXiv:2203.15556
- Hernandez et al. 2022, *Scaling Laws and Interpretability of Learning from Repeated Data* — arXiv:2205.10487
- Villalobos et al. 2022/2024, *Will we run out of data?* — arXiv:2211.04325
- Muennighoff et al. 2023, *Scaling Data-Constrained Language Models* — arXiv:2305.16264
- Besiroglu et al. 2024, *Chinchilla Scaling: A replication attempt* — arXiv:2404.10102
- Sardana, Portes, Doubov & Frankle 2024, *Beyond Chinchilla-Optimal* — arXiv:2401.00448
- DeepSeek-AI 2024, *DeepSeek LLM* — arXiv:2401.02954
- Grattafiori et al. 2024, *The Llama 3 Herd of Models* — arXiv:2407.21783
- Bjorck et al. 2024, *Scaling Optimal LR Across Token Horizons* — arXiv:2409.19913
- Kumar et al. 2024, *Scaling Laws for Precision* — arXiv:2411.04330
- Snell et al. 2024, *Scaling LLM Test-Time Compute Optimally* — arXiv:2408.03314
- Abdin et al. 2024, *Phi-3 Technical Report* — arXiv:2404.14219
- Yang et al. 2022, *Tensor Programs V (μP)* — arXiv:2203.03466
- Wei et al. 2022, *Emergent Abilities of Large Language Models* — arXiv:2206.07682
- Schaeffer et al. 2023, *Are Emergent Abilities of Large Language Models a Mirage?* — arXiv:2304.15004
- Shumailov et al. 2023, *The Curse of Recursion* — arXiv:2305.17493
- Li et al. 2025, *Predictable Scale: Step Law* — arXiv:2503.04715
- Ludziejewski et al. 2025, *Joint MoE Scaling Laws* — arXiv:2502.05172
- Tian et al. 2025, *Towards Greater Leverage* — arXiv:2507.17702
- Lovelace et al. 2026, *Prescriptive Scaling Laws for Data Constrained Training* — arXiv:2605.01640
- Tian et al. 2026, *Hyperparameter Scaling Laws Across MoE Sparsity* — arXiv:2609.08690
- Qwen Team 2026, *On the Design of Qwen3.8-Next Architecture* — arXiv:2608.30320
- OpenAI 2023, *GPT-4 Technical Report* — arXiv:2303.08774

Secondary and course material:

- Lilian Weng, *Scaling Laws*, 2026 — https://lilianweng.github.io/posts/2026-06-24-scaling-laws/
- Stanford CS336, *Language Modeling from Scratch*, lectures 9 and 11 — https://stanford-cs336.github.io/
- 苏剑林, *解构 Scaling Law：优化、架构、数据的三重奏* — https://kexue.fm/
- Long read in this section: `content/book/ch12/01-llm-training-pretraining-scaling-fundamentals.md`
