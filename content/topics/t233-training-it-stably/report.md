# 233 — Training it stably

**Part:** 06 Sequence Models & Transformers > The Transformer
**Status:** done
**Started:** 2026-12-21
**Method:** Primary-source deep read (arXiv papers, model reports, engineering blogs) → source notes → report

Training a Transformer so it actually finishes is a separate skill from designing one. This note covers what "stable" means, why warmup exists, what loss spikes are, how data is prepared, what real recipes look like, how to debug a failing run, and what practitioners actually do when a 100B-parameter job starts to diverge.

## What "stable" means

A stable run has four properties:

- **The loss goes down smoothly.** No sudden jumps, no long plateaus followed by a rise.
- **The gradient norm stays in a band.** It may drift slowly; it should not jump by orders of magnitude.
- **Activations and logits stay finite and bounded.** No exploding attention logits, no softmax saturating to one-hot with zero entropy.
- **The numerics stay valid.** No NaNs or infinities from low-precision overflow, and the loss scale (if used) stays healthy.

Instability is not one thing. It is a family of failures with different causes: a bad data batch, an optimizer state that has not warmed up, attention logits growing with depth, embedding gradients that are orders of magnitude larger than the rest, a learning rate too large for the current curvature, or plain FP16 overflow. The practical skill is telling them apart.

## 1. Warmup and optimization stability

**What warmup is.** The learning rate starts near zero and rises to its peak over the first few hundred to few thousand steps, then decays. The original Transformer used:

```
lrate = d_model^(-0.5) · min(step_num^(-0.5), step_num · warmup_steps^(-1.5))
```

with `warmup_steps = 4000`, Adam with β1 = 0.9, β2 = 0.98 and ε = 1e-9 (Vaswani et al. 2017: https://arxiv.org/abs/1706.03762). The formula is linear warmup followed by inverse-square-root decay.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Learning rate curve: linear warmup from zero to a peak, then a slow cosine decay. A dashed line shows the alternative of holding the learning rate constant.">
<defs><marker id="t233d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M50,190 H450" marker-end="url(#t233d1a)"/>
<path class="ln" d="M50,190 V30" marker-end="url(#t233d1a)"/>
<text class="s m" x="438" y="212">step</text>
<text class="s m" x="18" y="38">LR</text>
<path class="gr dash" d="M52,82 H440"/>
<text class="s m" x="330" y="74">constant LR</text>
<path class="la" d="M50,190 L130,50"/>
<path class="la" d="M130,50 C230,58 330,140 440,170"/>
<path class="gr dash" d="M130,50 V190"/>
<text class="s ac" x="70" y="182">warmup</text>
<text class="s ac" x="140" y="42">peak</text>
<text class="s ac" x="300" y="120">decay</text>
<text class="s m" x="112" y="212">warmup steps</text>
</svg>
<figcaption>The learning rate rises linearly during warmup, peaks, then decays. Warmup is the part that keeps early optimization from taking huge steps while Adam's second-moment estimate is still unreliable.</figcaption>
</figure>

### Why warmup helps

There are four complementary explanations, each backed by a different kind of evidence.

**1. Layer normalization placement.** Post-LN Transformers (normalization after the residual add, as in the original) have badly behaved gradients at initialization. Xiong et al. (2020) show analytically that the expected gradient norm at the output is large at init for Post-LN, and that warmup keeps early updates small enough to avoid this. Their abstract: warm-up is needed for Post-LN "because it suffers from vanishing gradients in the early training stages", while for Pre-LN (normalization inside the residual branch) "the gradients are well-behaved at initialization", which "motivates us to remove the warm-up stage for the training of Pre-LN Transformers" (https://arxiv.org/abs/2002.04745). This is why modern Pre-LN models can get away with short warmup, while Post-LN models need a long one.

**2. Adam's early variance.** In the first steps, Adam's second-moment estimate `v` is computed from very few gradients, so the adaptive learning rate `1/√v` is noisy and can be enormous. Liu et al. (2019) formalize this in RAdam: "the learning rate warmup heuristic achieves remarkable success in stabilizing training", and "we identify a problem of the adaptive learning rate – its variance is problematically large in the early stage, and presume warmup works as a variance reduction technique" (https://arxiv.org/abs/1908.03265). Without warmup on IWSLT'14, they report the training loss going "from 3 to around 10".

**3. Conditioning of the loss landscape.** Kalra & Barkeshli (2024) run controlled experiments with SGD and Adam and conclude that "the overwhelming benefit of warmup arises from allowing the network to tolerate larger η_trgt by forcing the network to more well-conditioned areas of the loss landscape" (https://arxiv.org/abs/2406.09405). In their picture, warmup is not just about the first few steps: it changes where the network ends up, and longer warmup makes the final result less sensitive to the peak learning rate.

**4. Progressive sharpening and the edge of stability.** Cohen et al. (2021) observed that during full-batch gradient descent the sharpness (largest Hessian eigenvalue, λ_max) rises until the learning rate satisfies η·λ_max ≈ 2, then hovers there, oscillating in a "self-stabilizing" regime (https://arxiv.org/abs/2103.03404). A learning rate that is fine at initialization can become too large later as sharpness grows. This explains why spikes often happen mid-training rather than at step 0, and why lowering the learning rate or reducing β2 (which effectively shrinks the optimizer's preconditioned step) can stop them.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two panels comparing Post-LN and Pre-LN Transformers. In Post-LN, the gradient is tiny near the input and huge near the output. In Pre-LN, the gradient is even across layers.">
<defs><marker id="t233d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="24" text-anchor="middle">Post-LN</text>
<text class="h" x="350" y="24" text-anchor="middle">Pre-LN</text>
<rect class="bxw" x="60" y="44" width="120" height="40"/>
<text class="s" x="120" y="61" text-anchor="middle">block 3</text>
<text class="s wa" x="120" y="77" text-anchor="middle">∇ huge</text>
<rect class="bxw" x="60" y="104" width="120" height="40"/>
<text class="s" x="120" y="121" text-anchor="middle">block 2</text>
<text class="s wa" x="120" y="137" text-anchor="middle">∇ smaller</text>
<rect class="bxw" x="60" y="164" width="120" height="40"/>
<text class="s" x="120" y="181" text-anchor="middle">block 1</text>
<text class="s wa" x="120" y="197" text-anchor="middle">∇ tiny</text>
<path class="lw" d="M120,84 V104" marker-end="url(#t233d2a)"/>
<path class="lw" d="M120,144 V164" marker-end="url(#t233d2a)"/>
<rect class="bxo" x="290" y="44" width="120" height="40"/>
<text class="s" x="350" y="61" text-anchor="middle">block 3</text>
<text class="s ok" x="350" y="77" text-anchor="middle">∇ even</text>
<rect class="bxo" x="290" y="104" width="120" height="40"/>
<text class="s" x="350" y="121" text-anchor="middle">block 2</text>
<text class="s ok" x="350" y="137" text-anchor="middle">∇ even</text>
<rect class="bxo" x="290" y="164" width="120" height="40"/>
<text class="s" x="350" y="181" text-anchor="middle">block 1</text>
<text class="s ok" x="350" y="197" text-anchor="middle">∇ even</text>
<path class="lo" d="M350,84 V104" marker-end="url(#t233d2a)"/>
<path class="lo" d="M350,144 V164" marker-end="url(#t233d2a)"/>
</svg>
<figcaption>Why placement matters: in Post-LN the gradient near the output is huge and the gradient near the input is tiny at initialization, so early steps are both unstable and useless. Pre-LN keeps the gradient scale even, which is why warmup can be shortened or removed.</figcaption>
</figure>

**Practical sizes.** Warmup is usually a small fraction of the run: 4,000 steps in the original Transformer, 10,000 steps in T5 and PaLM, 2,000 steps for Llama 2, 8,000 steps for Llama 3 405B, 375M tokens for GPT-3 and BLOOM, and 2,000 steps for DeepSeek-V3. Llama 3 also used a *smaller batch early* explicitly "to improve training stability" (https://arxiv.org/abs/2407.21783). Larger batches have less gradient noise, which usually permits a larger learning rate; the early-training period is the one place where a smaller batch is deliberately chosen.

## 2. Loss spikes at scale

A loss spike is a sudden rise in training loss, often 2–100×, over a handful of steps. Some recover on their own; some diverge and require a rollback. They are common enough at scale that most large-model reports have a paragraph about them.

### The signature: gradient norm first

In OLMo 2, "more dramatic spikes in gradient norm often preceded training loss spikes" (https://arxiv.org/abs/2501.00656). In GLM-130B, "a training collapse usually lags behind a 'spike' in gradient norm by a few training steps", and "such spikes are usually caused by the embedding layer's abnormal gradients" (https://arxiv.org/abs/2210.02414). So the gradient norm is the leading indicator to monitor, not the loss.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two stacked panels sharing a step axis. The top panel shows a gradient-norm spike at one step. The bottom panel shows the loss spiking a few steps later. A dashed vertical line connects the first gradient spike to the later loss spike.">
<defs><marker id="t233d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="30">grad norm</text>
<path class="ln" d="M60,100 H450" marker-end="url(#t233d3a)"/>
<path class="lw" d="M60,90 H240 L252,35 L264,90 H320 L332,55 L344,90 H440"/>
<text class="s wa" x="252" y="28">spike</text>
<path class="gr dash" d="M252,32 V190" marker-end="url(#t233d3a)"/>
<text class="s m" x="20" y="145">loss</text>
<path class="ln" d="M60,200 H450" marker-end="url(#t233d3a)"/>
<path class="la" d="M60,180 H262 L274,140 L286,180 H336 L348,160 L360,180 H440"/>
<text class="s ac" x="278" y="132">later spike</text>
<text class="s m" x="70" y="222">step</text>
</svg>
<figcaption>Gradient norm spikes first, loss follows. Watching the gradient norm gives an early warning, and rolling back to a checkpoint before the spike is cheaper than recovering after divergence.</figcaption>
</figure>

### What happened in real runs

| Model | Scale | What happened | What they did |
|---|---|---|---|
| PaLM | 540B | ~20 loss spikes, irregular, some late in training | Restart from ~100 steps before the spike, skip 200–500 batches (https://arxiv.org/abs/2204.02311) |
| OPT-175B | 175B | Loss divergences plus hardware failures | 35 manual restarts, 100+ hosts cycled, 70+ automatic restarts in 2 months; lowered LR; gradient clip 1.0 → 0.3 (https://arxiv.org/abs/2205.01068) |
| BLOOM | 176B | One loss spike | Model recovered quickly; no heavy intervention (https://arxiv.org/abs/2211.05100) |
| GLM-130B | 130B | Repeated collapses following gradient-norm spikes from embedding layers | Embedding gradient shrink with α = 0.1 removed most spikes (https://arxiv.org/abs/2210.02414) |
| Llama 3 | 405B | Few loss spikes | No interventions needed (https://arxiv.org/abs/2407.21783) |
| DeepSeek-V3 | 671B total | No irrecoverable spikes | No rollbacks (https://arxiv.org/abs/2412.19437) |
| OLMo 2 | 7B/13B | Frequent loss and gradient spikes | n-gram repeat filtering, QK-norm, z-loss, init and optimizer fixes (https://arxiv.org/abs/2501.00656) |

The range is the point: same decade, different architectures, data, precision, and luck. A 405B run can be calm while a 175B run needs dozens of restarts.

### Causes

**Bad data is rarely enough by itself.** PaLM's ablation is the classic result: when they took the batches around a spike and trained from an *earlier checkpoint* on the same data, no spike occurred. "This implies that spikes only occur due to the combination of specific data batches with a particular model parameter state" (https://arxiv.org/abs/2204.02311). OLMo 2 found the same nuance: a repetitive n-gram that spikes for a large model may not spike for a small one, or may not spike after reshuffling, and the same sequence can appear in non-spiking batches (https://arxiv.org/abs/2501.00656). Data is a trigger, not the whole cause.

**Attention logit growth → entropy collapse.** ViT-22B: "we observed divergent training loss after a few thousand steps… caused by extremely large values in attention logits, which lead to (almost one-hot) attention weights with near-zero entropy", fixed by applying LayerNorm to queries and keys before the dot product (https://arxiv.org/abs/2302.05442). Small-scale proxies reproduce the same failure in small models and show QK-norm fixes it (https://arxiv.org/abs/2309.14322).

**Output logit divergence.** The final logits can grow without bound, making the softmax confident and the loss landscape sharp. PaLM added an auxiliary z-loss `1e-4 · log² Z` to keep the softmax normalizer near zero and "increase the stability of training" (https://arxiv.org/abs/2204.02311). OLMo 2 adopted z-loss for the same reason (https://arxiv.org/abs/2501.00656).

**Embedding gradients.** GLM-130B found embedding-layer gradient norms "often several magnitude larger than those of other layers" early in training, and shrank them: `word_embedding = word_embedding * α + word_embedding.detach() * (1 - α)` with α = 0.1 (https://arxiv.org/abs/2210.02414).

**Optimizer second-moment issues.** PaLM uses β2 = 1 − k^(−0.8) instead of 0.99 because "rare embedding tokens can have poorly estimated second moments over shorter windows" (https://arxiv.org/abs/2204.02311). A smaller β2 forgets old squared gradients faster and reacts faster to a new large one.

**Architecture and initialization.** "Spike No More" analyzes Jacobian spectral norms and concludes that stabilizing pre-training "requires two conditions: small sub-layers and large shortcut", with embedding standard deviation close to 1 (https://arxiv.org/abs/2312.16903). OLMo 2 lists its fixes explicitly: RMSNorm, reordered normalization, QK-norm, z-loss, initialization standard deviation 0.02 for all parameters, excluding embeddings from weight decay, and setting AdamW ε to 1e-8 instead of 1e-5 (https://arxiv.org/abs/2501.00656).

**Numerics.** FP16 has a narrow exponent range; the Mixed Precision Training paper shows small weight updates flushing to zero and gradients underflowing without loss scaling (https://arxiv.org/abs/1710.03740). BF16 has FP32's exponent range, so it usually needs no loss scaling, but it has fewer mantissa bits. Unit scaling takes the design-side approach: keep weights, activations, and gradients at unit variance from initialization so low-precision formats work without per-model loss-scale tuning (https://arxiv.org/abs/2303.11257). OPT used dynamic loss scaling and watched the loss scalar when choosing restart points (https://arxiv.org/abs/2205.01068).

### Mitigations, grouped by intent

- **Prevent:** Pre-LN or reordered norm, QK-norm, z-loss, sensible init, embedding scaling, deduplicated and repetition-filtered data, sane β2.
- **Tolerate:** gradient clipping (1.0 is standard, 0.3 for OPT), lower LR, longer warmup, weight decay.
- **Recover:** roll back to a checkpoint, skip the offending batches, lower the LR, reset the loss scale, or restart with a fix.

PaLM's restart-and-skip is a patch, not a cure, and they say so: "we were not able to determine a principled strategy to mitigate these spikes" and "in the future, we plan to study more principled mitigation" (https://arxiv.org/abs/2204.02311).

## 3. Data preprocessing

Data work is stability work. Most "mystery spikes" are traceable to repeated text, garbage text, or duplicates, and the same pipeline decisions change final quality more than most architecture tweaks.

### The jobs of a preprocessing pipeline

1. **Extract** readable text from HTML (boilerplate, navigation, ads removed).
2. **Identify language** and keep what you want.
3. **Filter by heuristics**: length, symbol ratio, repeated lines, word sanity, blocklists.
4. **Deduplicate**: exact and near-duplicate documents, paragraphs, and lines.
5. **Filter by quality**: classifiers or perplexity, trained on curated data.
6. **Remove unsafe content**: toxicity, PII.
7. **Decontaminate**: remove test-set overlap.
8. **Tokenize** and pack into sequences.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A vertical data pipeline funnel with seven stages: raw crawl, text extraction, language identification, heuristic filtering, deduplication, model-based quality filtering, and tokenization. Side labels say what each stage removes.">
<defs><marker id="t233d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="40" y="14" width="200" height="30"/>
<text class="s" x="140" y="34" text-anchor="middle">raw crawl</text>
<rect class="bx" x="40" y="54" width="200" height="30"/>
<text class="s" x="140" y="74" text-anchor="middle">text extraction</text>
<rect class="bx" x="40" y="94" width="200" height="30"/>
<text class="s" x="140" y="114" text-anchor="middle">language ID</text>
<rect class="bx" x="40" y="134" width="200" height="30"/>
<text class="s" x="140" y="154" text-anchor="middle">heuristic filters</text>
<rect class="bxa" x="40" y="174" width="200" height="30"/>
<text class="s" x="140" y="194" text-anchor="middle">deduplication</text>
<rect class="bxa" x="40" y="214" width="200" height="30"/>
<text class="s" x="140" y="234" text-anchor="middle">quality classifier</text>
<rect class="bxo" x="40" y="254" width="200" height="30"/>
<text class="s" x="140" y="274" text-anchor="middle">tokenize and pack</text>
<path class="ln" d="M140,44 V54" marker-end="url(#t233d4a)"/>
<path class="ln" d="M140,84 V94" marker-end="url(#t233d4a)"/>
<path class="ln" d="M140,124 V134" marker-end="url(#t233d4a)"/>
<path class="ln" d="M140,164 V174" marker-end="url(#t233d4a)"/>
<path class="ln" d="M140,204 V214" marker-end="url(#t233d4a)"/>
<path class="ln" d="M140,244 V254" marker-end="url(#t233d4a)"/>
<text class="s m" x="258" y="34">web pages</text>
<text class="s m" x="258" y="74">boilerplate, nav</text>
<text class="s m" x="258" y="114">wrong language</text>
<text class="s m" x="258" y="154">spam, symbols, short</text>
<text class="s m" x="258" y="194">near-copies</text>
<text class="s m" x="258" y="234">low-quality text</text>
<text class="s m" x="258" y="274">training tokens</text>
</svg>
<figcaption>A modern pipeline is a sequence of removals. Deduplication and model-based quality filtering are the two stages that most changed results in recent open datasets.</figcaption>
</figure>

### Concrete pipelines

**C4 (T5).** Keep lines that end in terminal punctuation; keep pages with at least 3 sentences; keep lines with at least 5 words; drop lines with a dirty word, the word "javascript", or lorem ipsum; drop pages containing `{`; drop citation markers; drop boilerplate policy lines; deduplicate three-sentence spans; require an English probability of at least 0.99 (https://arxiv.org/abs/1910.10683). T5 itself trained with AdaFactor, an inverse-square-root schedule with a constant 0.01 for the first 10,000 steps, dropout 0.1, 524,288 steps at a 128×512 batch (65,536 tokens per step, about 34B tokens).

**Gopher.** Remove documents outside 50–100,000 words, with mean word length outside 3–10 characters, with a symbol-to-word ratio above 0.1 (hash or ellipsis), with more than 90% bullet-starting lines, more than 30% ellipsis-ending lines, fewer than 80% of words containing a letter, or fewer than two stop words. Remove repetitious text with thresholds like duplicate line fraction 0.30, duplicate paragraph fraction 0.30, and duplicate 10-gram character fraction 0.10. Deduplicate exact documents and MinHash near-duplicates at 13-gram Jaccard similarity above 0.8. Filter test-set overlap. MassiveText: 2.35B documents, ~10.5 TB of text (https://arxiv.org/abs/2112.11446).

**RefinedWeb.** Extract with trafilatura, block 4.6M domains, score URLs, filter by language confidence, apply heuristics for repeated lines and list-like pages, then exact-substring and MinHash dedup, removing about 50% of documents. The released extract is 600B tokens; the full web collection they started from is about 5T tokens (https://arxiv.org/abs/2306.01116).

**FineWeb.** 96 Common Crawl snapshots, 15T tokens. Deduplication uses MinHash over 5-grams with 112 hash functions in 14 buckets of 8, targeting documents at least 75% similar, with transitive clustering. They found per-snapshot deduplication better than global dedup. A quality classifier trained on curated data produced FineWeb-Edu (1.3T tokens) (https://arxiv.org/abs/2406.17557).

**DCLM.** A 240T-token Common Crawl pool, filtered by a fastText classifier trained on high-quality data. The model-based filter was the biggest single win in their controlled comparisons; DCLM-baseline (7B parameters, 2.6T tokens) reached 64% 5-shot MMLU (https://arxiv.org/abs/2406.11794).

**Dolma.** Three trillion tokens. Three dedup stages: exact URL dedup removes 53.2% of documents, exact document dedup removes 14.9% of what remains, and exact paragraph dedup removes 18.7% of paragraphs. PII is removed with regular expressions for emails, phone numbers, and IP addresses; documents are tagged for quality and toxicity (https://arxiv.org/abs/2402.00159).

### Why deduplication matters so much

Lee et al. (2021) studied four common NLP datasets and found near-duplicates in all of them, including a 61-word sentence repeated over 60,000 times in C4. Language models trained on duplicated data memorize: more than 1% of unprompted generated output is memorized from the training set. Deduplicating gives about 10× less memorized output and reaches the same accuracy in fewer training steps (https://arxiv.org/abs/2107.06499).

Duplicates are also a stability hazard: the same document seen many times produces large, correlated gradients. OLMo 2 "remove[s] documents with repeated sequences of 32 or more n-grams" and reports this "eliminates many spikes" (https://arxiv.org/abs/2501.00656).

### Decontamination

Test-set overlap inflates scores and teaches the model to memorize benchmarks. Gopher removes training documents similar to test sets (13-gram Jaccard), and Dolma includes decontamination in its pipeline. This is quality control for evaluation, not just for training.

## 4. Training recipes

A recipe is the whole bundle: architecture, data mixture, objective, optimizer, schedule, precision, batch size, and the monitoring that decides when to intervene.

### The common shape

Most large Transformer recipes since 2020 have this shape (with plenty of exceptions):

```
AdamW
  β1 = 0.9, β2 = 0.95 (sometimes 0.98 or 1 - k^-0.8)
  ε = 1e-8 (sometimes 1e-5 or 1e-6)
  weight decay = 0.1 (or lr² dynamic)
  gradient clip = 1.0
schedule
  linear warmup (0.1-1% of tokens) → cosine decay to 10% of peak
batch
  ramp from small to large (e.g. 4M → 8M → 16M tokens)
precision
  bf16 compute, fp32 master weights and optimizer state
```

### Recipes compared

| Model | Optimizer and schedule | Stability notes |
|---|---|---|
| Transformer (2017) | Adam β2 0.98, ε 1e-9, inverse-sqrt, warmup 4000 | dropout 0.1, label smoothing 0.1 (https://arxiv.org/abs/1706.03762) |
| T5 (2019) | AdaFactor, inverse-sqrt, constant 0.01 for 10k steps | dropout 0.1 (https://arxiv.org/abs/1910.10683) |
| GPT-3 (2020) | Adam β2 0.95, ε 1e-8, clip 1.0, cosine to 10%, warmup 375M tokens, wd 0.1 | (https://arxiv.org/abs/2005.14165) |
| Gopher (2021) | Adam, warmup 1500 steps from 1e-7, cosine decay 10×, clip 1.0 (0.25 for 7.1B and the 280B model), bf16 | Adafactor diverged at 7.1B where Adam did not (https://arxiv.org/abs/2112.11446) |
| Chinchilla (2022) | AdamW, bf16 forward/backward, fp32 master weights | 1.4T tokens for 70B (https://arxiv.org/abs/2203.15556) |
| PaLM (2022) | AdaFactor, lr 1e-2 then 1/√k, β2 = 1 − k^-0.8, clip 1.0, wd = lr², z-loss 1e-4 | ~20 spikes at the largest scale (https://arxiv.org/abs/2204.02311) |
| BLOOM (2022) | Adam β2 0.95, LR 6e-5, warmup 375M tokens, cosine, wd 0.1, clip 1.0, batch 2048 | one spike, recovered (https://arxiv.org/abs/2211.05100) |
| Llama 2 (2023) | AdamW β2 0.95, ε 1e-5, warmup 2000, cosine to 10%, wd 0.1, clip 1.0, 4M-token batch | (https://arxiv.org/abs/2307.09288) |
| Llama 3 (2024) | AdamW, peak 8e-5, warmup 8000, cosine to 8e-7 over 1.2M steps, batch 4M→16M | few spikes, no interventions (https://arxiv.org/abs/2407.21783) |
| DeepSeek-V3 (2024) | AdamW, warmup 2k to 2.2e-4, constant to 10T, cosine to 2.2e-5, clip 1.0, batch 3072→15360 | no irrecoverable spikes or rollbacks (https://arxiv.org/abs/2412.19437) |

The spread in peak LR (6e-5 to 3e-4) is mostly about model size and batch size, not about "better" settings. Smaller models tolerate and benefit from larger LRs.

### Why these particular choices

- **β2 = 0.95 instead of 0.999.** Shorter memory of squared gradients reacts faster to a new large gradient, which reduces the chance that a stale, tiny second moment produces a giant step. PaLM's dynamic β2 makes the same point explicitly (https://arxiv.org/abs/2204.02311).
- **Gradient clipping at 1.0.** Clipping bounds the parameter update from one batch, so a single bad batch cannot destroy the run. It does not prevent the spike in the loss, but it limits the damage. OPT lowered it to 0.3 when 1.0 was not enough (https://arxiv.org/abs/2205.01068).
- **Weight decay.** It is not only regularization: it interacts with the LR. PaLM sets decay proportional to the current LR squared; small-scale proxy experiments find independent (AdamW-style) weight decay helps stability across LRs (https://arxiv.org/abs/2309.14322).
- **Batch-size ramp.** Small batches early are more sample-efficient and more stable; large batches later are more hardware-efficient and give better gradient estimates. PaLM and Llama 3 both do this for the stated reasons.
- **bf16 + fp32 master weights.** BF16 has FP32's exponent range, so activations rarely overflow, while the fp32 master copy keeps small optimizer updates from underflowing, as shown by Micikevicius et al. (https://arxiv.org/abs/1710.03740).

### Tuning at small scale

muP (Tensor Programs V) showed that with the right parameterization, optimal learning rate and initialization scale stay stable as width grows, so they can be tuned on a small model and transferred to the large one (https://arxiv.org/abs/2203.03466). Small-scale proxies apply the same logic to instability: reproduce the failure in a 0.1B model, test interventions there, then confirm at scale (https://arxiv.org/abs/2309.14322). This is the cheapest way to make stability decisions. A single 100B-token run at 500B parameters can cost millions of dollars; a 0.1B proxy costs a few hundred.

## 5. Debugging training failures

### Karpathy's recipe (the general checklist)

From "A Recipe for Training Neural Networks" (https://karpathy.github.io/2019/04/25/recipe/):

1. **Become one with the data.** Inspect thousands of examples, look for imbalances, duplicates, and corruption before blaming the model.
2. **Set up an end-to-end skeleton and dumb baseline.** Get the simplest thing running and measure it.
3. **Verify the loss at initialization.** For a classification model with n classes, the loss should be about `-log(1/n)`. A wrong init or a bug in the loss shows up here immediately.
4. **Overfit one batch.** If the model cannot drive the loss to near zero on a single batch, something is broken (or the capacity is wrong).
5. **Visualize exactly what goes into the network.** Decode the tensor back to text or an image.
6. **Visualize prediction dynamics.** Watch the outputs on a fixed batch during training; they should become more confident and correct.
7. **Use backprop to chart dependencies.** Zero a middle activation's gradient and check that downstream activations change.
8. **Generalize with a small ablation.** Add a component, verify it helps, remove it if not.
9. **Watch the input-independent baseline.** A model that can't beat a constant output has a bug.
10. **Fix the seed and disable augmentation early.** Then add them back.
11. **Evaluate on the full test set at the end**, not just a batch.

### The tuning playbook (the systematic version)

Google's Deep Learning Tuning Playbook (https://github.com/google-research/tuning_playbook) recommends starting with a simple, well-understood configuration, choosing the batch size by the noise-to-scale relationship, and then doing "incremental tuning": one change at a time, with an explicit goal for each round, alternating exploration (try many things cheaply) and exploitation (refine the best). It also insists on a fixed evaluation protocol and on not tuning on the test set.

### Instrumentation that pays for itself

Log, per step:

- training loss and validation loss
- global gradient norm, and per-layer gradient norm (especially embeddings)
- update norm and parameter norm
- activation norms per layer, and maximum attention logit
- attention entropy (collapse shows up as entropy near zero)
- loss scale, if using FP16
- tokens per second and step time

OLMo 2 defines a **spike score**: the percentage of values (loss or gradient norm) that are 7 or more standard deviations from a rolling 1,000-step average (https://arxiv.org/abs/2501.00656). A number makes spikes comparable across runs; eyeballing a curve does not.

### Symptom → likely cause → fix

| Symptom | Likely cause | Check | Fix |
|---|---|---|---|
| Loss is NaN/inf at step 0 | bad mask, divide by zero, inf in data, FP16 overflow | print logits and loss scale on one batch | fix mask/clamp, use bf16, skip batch |
| Loss spike + gradient spike | repetitive or outlier data, attention-logit growth, embedding gradients | per-layer grad norms, max attention logit, the batch itself | clip, rollback and skip data, QK-norm, z-loss, shrink embedding grads |
| Slow upward drift in grad norm | progressive sharpening, LR too high, weight decay too low | sharpness proxy, LR sweep | lower LR, more warmup, weight decay, QK-norm |
| Loss plateau | LR too low, schedule too long, data mixture | LR sweep | raise LR, change schedule, rebalance data |
| Loss rises after long training | overfitting or LR too high late | train/val gap | more data, lower LR, earlier stop |
| Throughput drops | straggler, thermal throttle, dataloader stall | per-rank step times | drain/replace node, fix dataloader |
| Loss scale collapsing (FP16) | underflow from tiny gradients | loss-scale log | dynamic loss scaling, bf16 |

### Practical rules

- **Reproduce before fixing.** A spike you cannot reproduce is a spike you cannot debug.
- **Keep frequent checkpoints.** Recovery cost is the distance back to the last good one.
- **Roll back, then skip.** PaLM's recipe (restart ~100 steps early, skip 200–500 batches) works because it removes both the bad state and the bad data.
- **Change one thing.** If you lower the LR and change the data at the same time, you learn nothing.
- **Prefer a structural fix over a patch.** If the same spike keeps returning, the cause is still there.

## 6. Practitioner perspective on stability

The published reports give a clear picture of what the job actually feels like.

**Stability is a budget line, not an afterthought.** OPT-175B burned 35 manual restarts and 100+ host replacements over two months (https://arxiv.org/abs/2205.01068). PaLM restarted around 20 times for spikes alone (https://arxiv.org/abs/2204.02311). A team that has not budgeted for this will be surprised; a team that has will lose less.

**Most spikes are recoverable.** BLOOM had one and moved on (https://arxiv.org/abs/2211.05100). Llama 3 had few and did nothing (https://arxiv.org/abs/2407.21783). DeepSeek-V3 had none irrecoverable (https://arxiv.org/abs/2412.19437). The decision is not "is this a spike" but "is this spike worth a rollback", and the answer depends on whether it recovers within a few hundred steps.

**The fix often lives outside the optimizer.** GLM-130B's embedding shrink (https://arxiv.org/abs/2210.02414), ViT-22B's QK-norm (https://arxiv.org/abs/2302.05442), OLMo 2's n-gram filter (https://arxiv.org/abs/2501.00656), and PaLM's data skipping (https://arxiv.org/abs/2204.02311) are all different layers of the stack. Reaching for the LR slider every time is the amateur move.

**Small-scale proxies are the professional move.** You cannot afford 20 experiments at 500B. You can afford hundreds at 0.1B. Reproduce the instability small, test interventions, then run the chosen fix at scale once (https://arxiv.org/abs/2309.14322).

**Determinism is a debugging tool.** PaLM made the whole stack bitwise reproducible from a checkpoint: same data order, same kernels, same result (https://arxiv.org/abs/2204.02311). Without that, "it spiked again" is anecdote; with it, it is a bisectable bug.

**Most instabilities are ordinary bugs first.** Wrong mask, mis-shaped position ids, a data shard with garbage, a missing `float()` cast, an LR schedule applied twice. The theory matters after these are ruled out, not before.

**The practitioner's order of operations:**

1. Sanity checks: init loss, one-batch overfit, decode the inputs.
2. LR sweep with a short run: find the range where the loss is smooth.
3. Warmup and clipping: get through the first few thousand steps.
4. Architecture stabilizers: QK-norm, z-loss, pre-norm, init.
5. Data: dedup, repetition filter, quality filter, decontaminate.
6. Instrumentation: gradient norms, attention logits, spike score.
7. Only then: restart-and-skip, lower LR, or a bigger intervention.

**Finally, don't over-generalize.** Llama 3's calm and OPT's chaos are both real. Architecture (Pre-LN, QK-norm), data quality, precision (bf16 vs fp16), batch size, and plain luck all differ. A recipe that worked at one scale is evidence, not a guarantee.

## Prerequisite

This topic assumes the optimization and normalization material in **07 Deep Learning › Optimization & normalization**: SGD and momentum, Adam and its bias correction, weight decay (L2 vs decoupled), layer/batch normalization, and the basics of gradient flow. Warmup, β2, clipping, and QK-norm only make sense once Adam's update rule and LayerNorm's placement are clear.

## Sources

- Vaswani et al., *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- Xiong et al., *On Layer Normalization in the Transformer Architecture*: https://arxiv.org/abs/2002.04745
- Liu et al., *On the Variance of the Adaptive Learning Rate and Beyond* (RAdam): https://arxiv.org/abs/1908.03265
- Cohen et al., *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*: https://arxiv.org/abs/2103.03404
- Kalra & Barkeshli, *Why Warmup the Learning Rate? Underlying Mechanisms and Improvements*: https://arxiv.org/abs/2406.09405
- Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*: https://arxiv.org/abs/2204.02311
- Zhang et al., *OPT: Open Pre-trained Transformer Language Models*: https://arxiv.org/abs/2205.01068
- BigScience, *BLOOM: A 176B-Parameter Open-Access Multilingual Language Model*: https://arxiv.org/abs/2211.05100
- Zeng et al., *GLM-130B: An Open Bilingual Pre-trained Model*: https://arxiv.org/abs/2210.02414
- Dubey et al., *The Llama 3 Herd of Models*: https://arxiv.org/abs/2407.21783
- DeepSeek-AI, *DeepSeek-V3 Technical Report*: https://arxiv.org/abs/2412.19437
- OLMo Team, *OLMo 2*: https://arxiv.org/abs/2501.00656
- Takase et al., *Spike No More: Stabilizing the Pre-training of Large Language Models*: https://arxiv.org/abs/2312.16903
- Wortsman et al., *Small-scale proxies for large-scale Transformer training instabilities*: https://arxiv.org/abs/2309.14322
- Dehghani et al., *Scaling Vision Transformers to 22 Billion Parameters*: https://arxiv.org/abs/2302.05442
- Micikevicius et al., *Mixed Precision Training*: https://arxiv.org/abs/1710.03740
- Yang et al., *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*: https://arxiv.org/abs/2203.03466
- Blake et al., *Unit Scaling: Out-of-the-Box Low-Precision Training*: https://arxiv.org/abs/2303.11257
- Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5): https://arxiv.org/abs/1910.10683
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3): https://arxiv.org/abs/2005.14165
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla): https://arxiv.org/abs/2203.15556
- Rae et al., *Scaling Language Models: Methods, Analysis & Insights from Training Gopher*: https://arxiv.org/abs/2112.11446
- Touvron et al., *Llama 2: Open Foundation and Fine-Tuned Chat Models*: https://arxiv.org/abs/2307.09288
- Lee et al., *Deduplicating Training Data Makes Language Models Better*: https://arxiv.org/abs/2107.06499
- Penedo et al., *The RefinedWeb Dataset for Falcon LLM*: https://arxiv.org/abs/2306.01116
- Penedo et al., *The FineWeb Datasets*: https://arxiv.org/abs/2406.17557
- Li et al., *DataComp-LM (DCLM)*: https://arxiv.org/abs/2406.11794
- Soldaini et al., *Dolma: an Open Corpus of Three Trillion Tokens*: https://arxiv.org/abs/2402.00159
- Karpathy, *A Recipe for Training Neural Networks*: https://karpathy.github.io/2019/04/25/recipe/
- Godbole et al., *Deep Learning Tuning Playbook*: https://github.com/google-research/tuning_playbook
