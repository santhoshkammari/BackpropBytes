# 218 — PEFT lineage: adapters → prefix/prompt → LoRA → QLoRA → DoRA

**Part:** 05 Deep Learning
**Section:** Training Lifecycle & Reuse — Checkpoints, Curricula, Transfer, PEFT, Distillation
**Status:** done
**Started:** 2026-12-21
**Method:** primary papers read in full → each number checked in the text → cross-checked with a second source → notes grown into this report

## What we are looking at

Full fine-tuning trains a complete new copy of the model for every task. For a model with N parameters, that means storing not just the weights but also gradients and two Adam moments (plus a float32 master copy in mixed precision), roughly 16 bytes per parameter before activations. The QLoRA authors measured the cost on LLaMA-65B: **more than 780 GB of GPU memory** for 16-bit full fine-tuning. Parameter-efficient fine-tuning (PEFT) keeps the pretrained weights frozen and trains a much smaller set of new or selected weights. The same 65B model then fits in under 48 GB.

The lineage in this topic is the story of *where* those small weights go, and what each choice costs:

- **Adapters (2019):** a small bottleneck module inserted inside every block.
- **Prefix tuning, prompt tuning, P-tuning (2021):** virtual tokens prepended to the input or to the keys and values of every layer.
- **BitFit (2021):** no new weights at all; tune the existing bias terms.
- **LoRA (2021):** a low-rank update to the existing weight matrices, which can be merged away after training.
- **QLoRA (2023):** LoRA on top of a frozen 4-bit quantized base model.
- **DoRA (2024):** split the weight into magnitude and direction, and let LoRA update only the direction.

The field's own taxonomy (Delta Tuning, Ding et al. 2022) groups these into three families: **addition-based** (adapters, prefix/prompt), **specification-based** (BitFit, selecting existing weights), and **reparameterization-based** (LoRA, QLoRA, DoRA). The PEFT A2Z survey (Garg et al. 2025) uses a similar split: additive, selective, reparameterized, hybrid, unified.

## The problem in numbers

For mixed-precision training with Adam, per parameter:

| Thing stored | Bytes per parameter |
|---|---:|
| bf16 weights | 2 |
| bf16 gradients | 2 |
| Adam first moment (fp32) | 4 |
| Adam second moment (fp32) | 4 |
| fp32 master weights | 4 |
| **Total** | **16** |

So 7B parameters is about 112 GB before activations, and 65B is about 1 TB. QLoRA's measured 780 GB for 65B is this accounting with gradient checkpointing and other savings. PEFT attacks the gradient and optimizer rows of that table: if only a fraction of the parameters have gradients and optimizer states, the frozen weights are the only large cost, and those can also be quantized.

There is a second reason: **one copy per task**. Full fine-tuning of 100 tasks means 100 copies of the model for serving. Adapters and LoRAs let one base model serve many tasks, and a LoRA can even be merged into a copy for zero extra latency.

## Deep reads

### 2019 · Adapters: add a small bottleneck, keep the backbone frozen

**Source:** Houlsby et al., *Parameter-Efficient Transfer Learning for NLP*, arXiv:1902.00751

- The adapter module is a bottleneck: down-project `d → m`, apply a nonlinearity, up-project `m → d`, add a residual. The original network stays frozen; only the adapter and the task head train.
- Two adapters per Transformer block: one after the attention sub-layer, one after the feed-forward sub-layer.
- **Near-identity initialization is required.** The up-projection is initialized near zero, so at step 0 the adapter computes approximately the identity and the pretrained model is unaffected. The paper reports that if initialization deviates too far from identity, the model may fail to train.
- Bottleneck size `m` is the knob. On BERT-base, `m = 64` gives about 2M trainable parameters (roughly 2%); the paper also tries 8, 64 and 256.
- **On GLUE, adapters are within 0.4% of full fine-tuning while adding 3.6% parameters per task.** Full fine-tuning trains 100% per task.
- They evaluate on 26 text-classification tasks, including GLUE.
- Cost: the extra layers are *sequential*. On GPT-2 medium, the LoRA paper measured adapter inference latency at batch 1 of **+20.7% (Adapter L)** and **+30.3% (Adapter H)**, falling to +2.2% / +3.0% at batch 32. Parameter count is tiny, but the FLOPs are on the critical path.
- A later systematic study (Rücklé et al., *A Comprehensive Analysis of Adapter Efficiency*, arXiv:2305.07491) found that for NLU on moderately sized models, adapters are relatively expensive to train and slightly slower to deploy; full fine-tuning or multi-task training can be the better engineering choice there.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="An adapter module: the input goes through a down-projection to a small bottleneck, a nonlinearity, and an up-projection back to the original size, then is added to the residual. The up-projection starts near zero so the module is the identity at step 0.">
<defs><marker id="n218a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="n218aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="86">x</text>
<path class="ln" d="M40,82 H56" marker-end="url(#n218a)"/>
<rect class="bx" x="60" y="62" width="100" height="40" rx="4"/>
<text class="s" x="110" y="78" text-anchor="middle">W_down</text><text class="s m" x="110" y="94" text-anchor="middle">d → m</text>
<path class="ln" d="M160,82 H174" marker-end="url(#n218a)"/>
<rect class="bxa" x="178" y="62" width="80" height="40" rx="4"/>
<text class="s" x="218" y="87" text-anchor="middle">ReLU</text>
<path class="ln" d="M258,82 H272" marker-end="url(#n218a)"/>
<rect class="bx" x="276" y="62" width="100" height="40" rx="4"/>
<text class="s" x="326" y="78" text-anchor="middle">W_up</text><text class="s m" x="326" y="94" text-anchor="middle">m → d</text>
<path class="ln" d="M376,82 H394" marker-end="url(#n218a)"/>
<circle class="bx" cx="406" cy="82" r="10"/><text class="s" x="406" y="86" text-anchor="middle">+</text>
<path class="ln" d="M416,82 H438" marker-end="url(#n218a)"/>
<text class="s mono" x="444" y="86">h</text>
<path class="la" d="M30,82 V38 H406 V70" marker-end="url(#n218aa)"/>
<text class="s m" x="20" y="136">W_up ≈ 0 at init → the adapter is the identity at step 0.</text>
<text class="s m" x="20" y="158">Bottleneck m = 64: about 2% of BERT-base parameters.</text>
<text class="s m" x="20" y="180">The extra layers are sequential: +20–30% latency at batch 1.</text>
</svg>
<figcaption>The adapter is a residual bottleneck: the model keeps its depth of computation, plus a detour it must always take.</figcaption>
</figure>

The adapter family grew quickly:

- **Pfeiffer adapters (2020):** one adapter after each sub-layer, with LayerNorm applied before it, so half as many adapters as Houlsby.
- **AdapterFusion (Pfeiffer et al., arXiv:2005.00247):** a two-stage scheme. First train one adapter per task independently; then learn a fusion layer that mixes their outputs for a target task. It improves over single-task adapters by 1.27% on average, and over full fine-tuning on the target task.
- **Compacter (Mahabadi et al., arXiv:2106.04647):** replaces the adapter matrices with a sum of Kronecker products between shared "slow" weights and per-layer "fast" rank-one matrices. It trains **0.047%** of the parameters and matches full fine-tuning on GLUE.
- **MAM / unified view (He et al., arXiv:2110.04366):** shows adapters, prefix tuning and LoRA are all "modify a hidden representation" with different insertion forms (sequential vs parallel), modified representations (hidden state vs key/value vs weight update) and composition functions. The unified view lets design choices move between methods; their MAM adapter matches full fine-tuning on four task families while tuning less.

### 2021 · Prefix tuning: virtual tokens in every layer's keys and values

**Source:** Li & Liang, *Prefix-Tuning: Optimizing Continuous Prompts for Generation*, arXiv:2101.00190

- Prepend a learned prefix to the **keys and values** of multi-head attention at every layer: `P_k, P_v ∈ R^{l×d}` per layer. The tokens can attend to it as if it were a sequence of "virtual tokens", but it is free parameters, not real tokens.
- **0.1% of parameters**, comparable to full fine-tuning on table-to-text and summarization, better in low-data settings, and better on unseen topics. That is a **30× reduction** against the 3.6% of adapters.
- Default prefix length in their experiments: **10**.
- Directly optimizing the prefix is unstable and sensitive to learning rate and initialization. They reparameterize it through a small MLP (`P = MLP(P')`, with `k = 512` for table-to-text and 800 for summarization) and drop the MLP after training.
- Like adapters, it occupies sequence positions: the prefix is extra context, so long inputs must be shortened. The LoRA paper lists this as a limitation of prefix/prompt methods.

### 2021 · Prompt tuning: only the input embeddings

**Source:** Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning*, arXiv:2104.08691

- A simplification of prefix tuning: learn `p` soft tokens `P ∈ R^{p×e}` and prepend them to the **input embeddings only**. The rest of the model, including every attention key and value, is untouched.
- With T5-XXL (11B), a 5-token prompt is **20,480 parameters** per task versus 11B for a model copy, a reduction of over five orders of magnitude. Each tuned T5-XXL copy is about 42 GiB; a prompt is kilobytes.
- The method "closes the gap" with model tuning as model size grows. Default prompt length is **100**; beyond ~20 tokens the gains are marginal, and XXL still works with a single token.
- Initialization matters. Initializing prompt tokens from the embeddings of class-label words helps; LM adaptation (100K extra steps) helps too.
- Prompt tuning outperforms GPT-3 few-shot prompting by a large margin: GPT-3 175B few-shot SuperGLUE is 71.8 versus 89.3 for fine-tuned T5-XXL.

### 2021 · P-tuning and P-tuning v2: prompts for understanding, not just generation

- **P-tuning** (Liu et al., *GPT Understands, Too*, arXiv:2103.10385): continuous prompt embeddings mixed with discrete prompt tokens, optionally passed through an LSTM/MLP prompt encoder, plus anchor tokens for NLU. Its point is stability: manual discrete prompts are high-variance, and continuous prompts smooth that out.
- **P-tuning v2** (Liu et al., arXiv:2110.07602): apply the continuous prompt at **every layer** (deep prompt tuning), optimized for NLU. It matches fine-tuning from 300M to 10B parameters on hard sequence tasks such as extractive QA and NER, with **0.1%–3%** trainable parameters. It is the same idea as prefix tuning, without the KV-cache-specific framing.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Prompt tuning puts soft prompt tokens only at the input, before the first layer. Prefix tuning puts a learned prefix into the keys and values of every layer, so it is a deeper intervention that also occupies more context.">
<defs><marker id="n218b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Prompt tuning</text>
<rect class="bx" x="40" y="44" width="160" height="40" rx="4"/><text class="s" x="120" y="69" text-anchor="middle">layer 3</text>
<rect class="bx" x="40" y="94" width="160" height="40" rx="4"/><text class="s" x="120" y="119" text-anchor="middle">layer 2</text>
<rect class="bx" x="40" y="144" width="160" height="40" rx="4"/><text class="s" x="120" y="169" text-anchor="middle">layer 1</text>
<path class="ln" d="M120,196 V188" marker-end="url(#n218b)"/>
<path class="ln" d="M120,144 V138" marker-end="url(#n218b)"/>
<path class="ln" d="M120,94 V88" marker-end="url(#n218b)"/>
<rect class="bxa" x="40" y="198" width="22" height="22" rx="3"/><text class="s" x="51" y="213" text-anchor="middle">P</text>
<rect class="bxa" x="66" y="198" width="22" height="22" rx="3"/><text class="s" x="77" y="213" text-anchor="middle">P</text>
<rect class="bx" x="100" y="198" width="22" height="22" rx="3"/><text class="s" x="111" y="213" text-anchor="middle">x</text>
<rect class="bx" x="126" y="198" width="22" height="22" rx="3"/><text class="s" x="137" y="213" text-anchor="middle">x</text>
<rect class="bx" x="152" y="198" width="22" height="22" rx="3"/><text class="s" x="163" y="213" text-anchor="middle">x</text>
<text class="s m" x="20" y="248">soft tokens at the input only</text>
<line class="gr" x1="240" y1="30" x2="240" y2="250"/>
<text class="h" x="260" y="24">Prefix tuning</text>
<rect class="bx" x="270" y="44" width="180" height="40" rx="4"/><text class="s" x="360" y="69" text-anchor="middle">layer 3</text>
<rect class="bxa" x="280" y="54" width="52" height="18" rx="3"/><text class="s" x="306" y="68" text-anchor="middle">prefix</text>
<rect class="bx" x="270" y="94" width="180" height="40" rx="4"/><text class="s" x="360" y="119" text-anchor="middle">layer 2</text>
<rect class="bxa" x="280" y="104" width="52" height="18" rx="3"/><text class="s" x="306" y="118" text-anchor="middle">prefix</text>
<rect class="bx" x="270" y="144" width="180" height="40" rx="4"/><text class="s" x="360" y="169" text-anchor="middle">layer 1</text>
<rect class="bxa" x="280" y="154" width="52" height="18" rx="3"/><text class="s" x="306" y="168" text-anchor="middle">prefix</text>
<path class="ln" d="M360,196 V188" marker-end="url(#n218b)"/>
<path class="ln" d="M360,144 V138" marker-end="url(#n218b)"/>
<path class="ln" d="M360,94 V88" marker-end="url(#n218b)"/>
<rect class="bx" x="300" y="198" width="22" height="22" rx="3"/><text class="s" x="311" y="213" text-anchor="middle">x</text>
<rect class="bx" x="326" y="198" width="22" height="22" rx="3"/><text class="s" x="337" y="213" text-anchor="middle">x</text>
<rect class="bx" x="352" y="198" width="22" height="22" rx="3"/><text class="s" x="363" y="213" text-anchor="middle">x</text>
<text class="s m" x="260" y="248">prefix in K and V of every layer</text>
</svg>
<figcaption>Same "virtual tokens" idea, different depth: prompt tuning touches only the input, prefix tuning touches every attention layer.</figcaption>
</figure>

Two theory results explain the limits:

- Wu et al., *When Do Prompting and Prefix-Tuning Work?* (arXiv:2310.19698): context-based methods cannot change the *relative attention pattern* over the content; they only bias attention outputs in a fixed direction. They can elicit skills that are already in the model, but may not learn tasks that need new attention patterns.
- Zhang et al., *Revisiting Prefix-tuning* (arXiv:2410.02200): the MLP reparameterization is not just an engineering trick. It implicitly shares structure between prefix keys and values, and that sharing improves sample efficiency.

### 2021 · BitFit: if you only tune biases

**Source:** Ben Zaken, Ravfogel & Goldberg, *BitFit*, arXiv:2106.10199

- Train only the bias terms (and the task head). Bias parameters are **0.09%** of BERT-base and **0.08%** of BERT-large. Restricting to the query bias and the middle-of-MLP bias is **0.04%**.
- With small-to-medium training data, BitFit is competitive with full fine-tuning on GLUE and sometimes better. On SQuAD, BitFit beats full fine-tuning in the small-data regime and loses as data grows. The paper reports a clear reverse correlation with training set size.
- Tuning a random subset of the same size performs substantially worse, so biases are special, not just "any few weights".
- The interpretation: fine-tuning mostly *elicits* knowledge that pretraining already put there, rather than learning new task-specific linguistic knowledge. BitFit is the smallest possible test of that hypothesis.

### 2021 · LoRA: the update itself is low-rank

**Source:** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685

For a frozen weight `W0 ∈ R^{d×k}`, LoRA constrains the update:

```
W = W0 + ΔW = W0 + (α/r) · B A
A ∈ R^{r×k},  B ∈ R^{d×r},  r ≪ min(d, k)
```

- `A` is initialized from a random Gaussian, `B` is initialized to zero, so `ΔW = 0` at the start. This is the same near-identity idea as adapters, done with two matrices instead of a residual MLP.
- `α/r` is the scaling. The paper sets `α` to the first `r` it tries and does not tune it; tuning `α` is roughly equivalent to tuning the learning rate under Adam.
- **Merge at inference:** compute `W0' = W0 + (α/r) BA` once and run the model as usual. Unlike adapters or prefixes, there is **no additional inference latency by construction**.
- On GPT-3 175B with Adam, LoRA reduces trainable parameters by **10,000×** and GPU memory by **3×**. With `r = 4` on `W_q` and `W_v`, the checkpoint goes from **350 GB to 35 MB**.
- **Rank can be tiny.** `r = 1` or `2` suffices even when the full rank `d` is 12,288. Adapting `W_q` and `W_v` together beats putting all parameters in one matrix; adapting more module types at rank 4 beats a single type at rank 64.
- Rank does not help much once it is big enough on these NLU tasks: WikiSQL is 73.4 at r=1, 73.7 at r=4, 73.5 at r=64 for `W_q, W_v`. MultiNLI is 91.3, 91.3, 91.4.
- Theoretical support: Zeng & Lee, *The Expressive Power of Low-Rank Adaptation* (arXiv:2310.17513), proves that LoRA can adapt any model to represent any smaller target model if the LoRA rank is at least (width of f) × (depth of target / depth of f).

### Rank selection: the capacity dial

The rank `r` is the main capacity knob, and the evidence is more nuanced than "low rank is enough":

1. **Small tasks saturate early.** The original paper found rank 1–4 enough on GPT-3 NLU tasks. In post-training-size instruction tuning, Thinking Machines Lab (Schulman et al., *LoRA Without Regret*, 2025) found LoRA matches full fine-tuning once rank exceeds what the dataset needs.
2. **Hard domains need more.** Biderman et al., *LoRA Learns Less and Forgets Less* (arXiv:2405.09673): on code and math, full fine-tuning learns perturbations with rank **10–100×** higher than typical LoRA settings, and LoRA underperforms in continued pretraining even at high rank. In instruction tuning, higher ranks close most of the gap.
3. **The scaling factor interacts with rank.** The default `α/r` means the update shrinks as rank grows. rsLoRA (Kalajdzievski, arXiv:2312.03732) proves the correct factor is `α/√r`; without it, higher-rank adapters suffer gradient collapse and behave like low-rank ones. This is a big part of why high rank "didn't help" in earlier work.
4. **What you adapt matters more than rank.** LoRA on `W_q, W_v` is standard, but QLoRA uses every linear layer, and Thinking Machines found attention-only LoRA underperforms MLP-only LoRA, with no further gain from adding attention to MLP. Raschka's experiments agree that more layers beat a higher rank.
5. **Adaptive and initialized ranks.** AdaLoRA (Zhang et al., arXiv:2303.10512) parameterizes `ΔW = PΛQ` and prunes singular values by importance, allocating budget per module; with under 0.1% of parameters it improves SQuAD2.0 F1 by 1.2% over prior PEFT. PiSSA (Meng et al., arXiv:2404.02948) initializes the adapter from the principal singular components of `W` and freezes the residual, which converges faster; on GSM8K Gemma-7B it gets 77.7% versus LoRA's 74.53%, and QPiSSA on LLaMA-3-70B gets 86.05% versus QLoRA's 81.73%. VeRA (Kopiczko et al., arXiv:2310.11454) shares one pair of frozen random matrices across layers and trains only scaling vectors: 10× fewer trainable parameters on GLUE with RoBERTa-large, about 100× in instruction tuning, 1.8% slower training and 7.4% less memory.
6. **LoRA+ and LR scaling.** LoRA+ (Hayou et al., arXiv:2402.12354) uses a larger learning rate for `B` than for `A`, improving 1–2% with up to ~2× speedup. Later work (arXiv:2602.06204) shows the optimal LR can be rank-invariant or scale inversely with rank depending on initialization and scaling; the `1/r` prefactor is why the optimal LR is often roughly rank-independent.

A practical heuristic that follows from this: start with `r = 8–16`, `α = r` or `2r`, adapt all linear layers if memory allows, and tune the learning rate first. Raise rank (and switch to rsLoRA above ~64) only if the training loss plateaus above the full fine-tuning curve on a held-out set.

### 2023 · QLoRA: quantize the frozen base to 4 bits

**Source:** Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, arXiv:2305.14314

QLoRA keeps the base model frozen in 4-bit and trains 16-bit LoRA adapters on top of it. Gradients flow through the dequantized weights to the adapters, but never into the base weights. Three pieces:

- **NF4 (4-bit NormalFloat).** Quantile quantization puts the same expected number of values in every bin. Pretrained weights are roughly zero-centered normal, so the optimal bins are the quantiles of `N(0,1)` normalized to `[-1,1]`. NF4 is that 16-value data type (2^4), with an exact zero, applied blockwise with absmax scaling (block size 64).
- **Double quantization.** The per-block scaling constants are themselves quantized: 32 bits per 64 weights = 0.5 bits/parameter becomes `8/64 + 32/(64·256) = 0.127` bits, a saving of **0.373 bits per parameter** (about 3 GB for a 65B model).
- **Paged optimizers.** Optimizer state is allocated in NVIDIA unified memory, so it can be evicted to CPU RAM when a long-sequence batch spikes memory, instead of OOMing.

Results:

- A 65B model is fine-tuned on a **single 48 GB GPU**; 33B on a 24 GB GPU. Memory drops from **>780 GB to <48 GB** for 65B.
- Guanaco 65B reaches **99.3%** of ChatGPT's performance on the Vicuna benchmark, with 24 hours of tuning on one GPU; the paper reports the 7B model fitting in about 5 GB at inference.
- 4-bit NF4 with double quantization **matches 16-bit LoRA and 16-bit full fine-tuning** on their MMLU/GLUE comparisons. FP4 is about 1 percentage point behind, which is why the data type matters.
- The default recipe: LoRA `r=64`, `α=16`, adapters on all linear layers, dropout 0.1 (0.05 for 33B/65B).

The trade-off is speed. Sebastian Raschka's measurements on a 7B model: 21.33 GB and 1.85 h in bf16 LoRA versus 14.18 GB and 2.79 h with QLoRA, **33% less memory for 39% more runtime**. Quantization and dequantization cost time; the base weights are dequantized on every forward pass.

<figure class="dg">
<svg viewBox="0 0 440 260" role="img" aria-label="INT4 places its 16 levels evenly across the absmax range, while NF4 places them at the quantiles of a normal distribution: dense near zero and wide in the tails. One absmax scale is shared by each block of 64 weights, and those scales are quantized too, saving 0.373 bits per parameter.">
<text class="h" x="20" y="24">NF4: 16 levels for normally distributed weights</text>
<text class="s m" x="20" y="48">same 4 bits, different spacing</text>
<text class="s" x="20" y="86">INT4</text>
<line class="gr" x1="80" y1="82" x2="410" y2="82"/>
<line class="ln" x1="80" y1="74" x2="80" y2="90"/>
<line class="ln" x1="102" y1="74" x2="102" y2="90"/>
<line class="ln" x1="124" y1="74" x2="124" y2="90"/>
<line class="ln" x1="146" y1="74" x2="146" y2="90"/>
<line class="ln" x1="168" y1="74" x2="168" y2="90"/>
<line class="ln" x1="190" y1="74" x2="190" y2="90"/>
<line class="ln" x1="212" y1="74" x2="212" y2="90"/>
<line class="ln" x1="234" y1="74" x2="234" y2="90"/>
<line class="ln" x1="256" y1="74" x2="256" y2="90"/>
<line class="ln" x1="278" y1="74" x2="278" y2="90"/>
<line class="ln" x1="300" y1="74" x2="300" y2="90"/>
<line class="ln" x1="322" y1="74" x2="322" y2="90"/>
<line class="ln" x1="344" y1="74" x2="344" y2="90"/>
<line class="ln" x1="366" y1="74" x2="366" y2="90"/>
<line class="ln" x1="388" y1="74" x2="388" y2="90"/>
<line class="ln" x1="410" y1="74" x2="410" y2="90"/>
<text class="s m" x="80" y="106" text-anchor="middle">−1</text>
<text class="s m" x="245" y="106" text-anchor="middle">0</text>
<text class="s m" x="410" y="106" text-anchor="middle">+1</text>
<text class="s" x="20" y="166">NF4</text>
<line class="gr" x1="80" y1="162" x2="410" y2="162"/>
<line class="ln" x1="80" y1="154" x2="80" y2="170"/>
<line class="ln" x1="128.3" y1="154" x2="128.3" y2="170"/>
<line class="ln" x1="155.6" y1="154" x2="155.6" y2="170"/>
<line class="ln" x1="176.4" y1="154" x2="176.4" y2="170"/>
<line class="ln" x1="193.7" y1="154" x2="193.7" y2="170"/>
<line class="ln" x1="209.4" y1="154" x2="209.4" y2="170"/>
<line class="ln" x1="223.7" y1="154" x2="223.7" y2="170"/>
<line class="ln" x1="237.6" y1="154" x2="237.6" y2="170"/>
<line class="ln" x1="252.4" y1="154" x2="252.4" y2="170"/>
<line class="ln" x1="266.3" y1="154" x2="266.3" y2="170"/>
<line class="ln" x1="280.6" y1="154" x2="280.6" y2="170"/>
<line class="ln" x1="296.3" y1="154" x2="296.3" y2="170"/>
<line class="ln" x1="313.6" y1="154" x2="313.6" y2="170"/>
<line class="ln" x1="334.4" y1="154" x2="334.4" y2="170"/>
<line class="ln" x1="361.7" y1="154" x2="361.7" y2="170"/>
<line class="ln" x1="410" y1="154" x2="410" y2="170"/>
<text class="s m" x="80" y="186" text-anchor="middle">−1</text>
<text class="s m" x="245" y="186" text-anchor="middle">0</text>
<text class="s m" x="410" y="186" text-anchor="middle">+1</text>
<text class="s m" x="245" y="214" text-anchor="middle">NF4: levels where the weights are, near 0</text>
<text class="s m" x="20" y="240">1 absmax scale per 64 weights; scales quantized too</text>
</svg>
<figcaption>Pretrained weights are roughly normal, so NF4's quantile spacing puts most levels where most weights are.</figcaption>
</figure>

### 2024 · DoRA: split the weight into magnitude and direction

**Source:** Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, arXiv:2402.09353

DoRA decomposes each pretrained weight into a magnitude vector `m` and a direction matrix `V/||V||_c` (column-wise norm), then trains:

```
W' = m · (W0 + BA) / ||W0 + BA||_c
```

- `m` is a trainable `1×k` vector, initialized to `||W0||_c`; the direction is updated by ordinary LoRA, initialized at `W0`.
- Why: plotting per-column magnitude change against direction change, full fine-tuning shows a **negative** correlation (−0.62), LoRA a **positive** one (+0.83), and DoRA a negative one (−0.31). LoRA tends to change magnitude and direction together; full fine-tuning can do one without the other. DoRA recovers that ability.
- On commonsense reasoning it beats LoRA by **3.7 / 1.0** points on LLaMA-7B/13B, **2.9** on LLaMA2-7B and **4.4** on LLaMA3-8B, with **0.01%** more parameters and no inference overhead (merge as usual).
- Training memory: detaching the norm from the gradient graph cuts training memory by **24.4%** on LLaMA and 12.4% on VL-BART, with a 0.2-point accuracy difference on LLaMA.

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="DoRA writes a weight as a trainable magnitude vector m times the normalized direction of W0 plus the LoRA update BA. Three sketches compare how magnitude change and direction change correlate: full fine-tuning is negative at minus 0.62, LoRA is strongly positive at plus 0.83, and DoRA is mildly negative at minus 0.31.">
<defs><marker id="n218c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">DoRA: magnitude × direction</text>
<text class="s mono" x="20" y="50">W' = m · (W0+BA) / ‖W0+BA‖_c</text>
<rect class="bx" x="30" y="76" width="84" height="34" rx="4"/><text class="s" x="72" y="97" text-anchor="middle">W0</text>
<text class="s" x="122" y="98">+</text>
<rect class="bxa" x="134" y="76" width="64" height="34" rx="4"/><text class="s" x="166" y="97" text-anchor="middle">BA</text>
<path class="ln" d="M198,93 H250" marker-end="url(#n218c)"/>
<rect class="bx" x="256" y="76" width="80" height="34" rx="4"/><text class="s" x="296" y="97" text-anchor="middle">/‖·‖_c</text>
<path class="ln" d="M336,93 H346" marker-end="url(#n218c)"/>
<circle class="bx" cx="362" cy="93" r="10"/><text class="s" x="362" y="97" text-anchor="middle">×</text>
<path class="ln" d="M372,93 H386" marker-end="url(#n218c)"/>
<rect class="bxo" x="392" y="76" width="58" height="34" rx="4"/><text class="s" x="421" y="97" text-anchor="middle">W'</text>
<rect class="bxa" x="336" y="30" width="52" height="28" rx="4"/><text class="s" x="362" y="49" text-anchor="middle">m 1×k</text>
<path class="ln" d="M362,58 V79" marker-end="url(#n218c)"/>
<text class="s m" x="20" y="132">m: 1×k, init ‖W0‖_c. B = 0, so W' = W0 at step 0.</text>
<text class="s m" x="20" y="152">Detaching the norm from the graph: −24.4% training memory.</text>
<text class="s" x="90" y="184" text-anchor="middle">full FT</text>
<text class="s" x="240" y="184" text-anchor="middle">LoRA</text>
<text class="s" x="390" y="184" text-anchor="middle">DoRA</text>
<line class="gr" x1="50" y1="196" x2="50" y2="256"/><line class="gr" x1="50" y1="256" x2="130" y2="256"/>
<line class="gr" x1="200" y1="196" x2="200" y2="256"/><line class="gr" x1="200" y1="256" x2="280" y2="256"/>
<line class="gr" x1="350" y1="196" x2="350" y2="256"/><line class="gr" x1="350" y1="256" x2="430" y2="256"/>
<line class="ln" x1="60" y1="208" x2="120" y2="244"/>
<line class="ln" x1="210" y1="244" x2="270" y2="208"/>
<line class="ln" x1="360" y1="210" x2="420" y2="232"/>
<text class="s m" x="90" y="276" text-anchor="middle">−0.62</text>
<text class="s m" x="240" y="276" text-anchor="middle">+0.83</text>
<text class="s m" x="390" y="276" text-anchor="middle">−0.31</text>
<text class="s m" x="20" y="300">ΔM = magnitude change, ΔD = direction change (correlation)</text>
</svg>
<figcaption>LoRA moves magnitude and direction together; DoRA's separate magnitude lets it move them independently, like full fine-tuning.</figcaption>
</figure>

### The lineage in one table

| Method | Year | Where the trainable weights are | Reported trainable share | Extra inference cost |
|---|---|---|---|---|
| Adapters (Houlsby) | 2019 | bottleneck after attention and FFN | 3.6% | +20.7% to +30.3% latency at batch 1 |
| Prefix tuning | 2021 | K and V of every layer | 0.1% | prefix occupies context |
| Prompt tuning | 2021 | input embeddings | ~0.0002% (20,480 on 11B) | prompt occupies context |
| P-tuning / v2 | 2021 | input or every layer | 0.1%–3% | context |
| BitFit | 2021 | existing bias terms | 0.08%–0.09% | none |
| LoRA | 2021 | parallel low-rank `BA` on weight matrices | task-dependent | none (mergeable) |
| IA3 | 2022 | rescaling vectors on K, V, FFN | up to 10,000× fewer than full FT | none (mergeable) |
| AdaLoRA | 2023 | LoRA with adaptive rank | budget | none |
| QLoRA | 2023 | LoRA on a 4-bit base | LoRA | none (mergeable) |
| VeRA | 2023 | scaling vectors on shared random matrices | 10–100× less than LoRA | none |
| rsLoRA | 2023 | LoRA with `α/√r` | LoRA | none |
| DoRA | 2024 | magnitude vector + LoRA direction | LoRA + 0.01% | none (mergeable) |
| PiSSA | 2024 | LoRA initialized from principal SVD | LoRA | none |

IA3 (Liu et al., arXiv:2205.05638) is worth a line of its own: it learns vectors that rescale keys, values and FFN activations, up to **10,000× fewer parameters** than full fine-tuning, with the T-Few recipe matching or beating full fine-tuning on RAFT (super-human, +6% absolute over prior state of the art) and training in 30 minutes on one A100.

## What the evidence actually says

- **PEFT is not always free quality.** Adapters were within 0.4% of full fine-tuning; LoRA matched or beat it on the NLU tasks in its paper; prefix/prompt methods lag on small models and hard tasks. The honest summary is: quality depends on model size, task, rank and target modules, not on the method's name alone.
- **LoRA matches full fine-tuning in post-training, not in continued pretraining.** For instruction-tuning-size datasets and RL, the gap closes (even rank 1 for RL in Thinking Machines' experiments). For large unlabeled domains, it does not close even at high rank (Biderman).
- **LoRA forgets less.** Biderman found LoRA preserves base-model performance better than full fine-tuning, and better than dropout or weight decay. The "Illusion of Equivalence" paper adds a nuance: LoRA introduces *intruder dimensions*, singular vectors orthogonal to the pretrained ones, which hurt generalization and sequential adaptation even when in-distribution accuracy matches. Higher rank with rsLoRA looks more like full fine-tuning.
- **Where you put it beats how much you add.** Q, V only is the historical default; all linear layers, especially MLP, is the modern default for LLMs.
- **Quantization is now the default for big models.** QLoRA matches 16-bit quality on the benchmarks tested and trades ~30–40% runtime for a large memory cut. The cost is dequantization on every forward.
- **The frontier after DoRA** is a set of variations on the same theme: magnitude/direction splits, SVD initialization (PiSSA), shared random bases (VeRA), adaptive rank (AdaLoRA), and scaling fixes (rsLoRA). All of them keep the core LoRA trick: train a small `ΔW`, merge it into `W` for serving.

## How to choose in practice

1. **Serving many tasks, memory tight?** LoRA on all linear layers, `r=16`, `α=32`. Merge for single-task serving; keep adapters separate for multi-tenant serving (Punica reports 12× throughput over standard serving with +2 ms per token).
2. **Only have 24 GB for a 33B model?** QLoRA (`r=64`, `α=16`, all linear). Expect ~2× slower steps than 16-bit LoRA.
3. **Want a bit more quality at the same rank?** DoRA, or rsLoRA scaling, or PiSSA initialization. DoRA costs extra training memory; detach the norm.
4. **Tiny data, tiny model?** BitFit or adapters are strong baselines and much cheaper to reason about than a full LoRA sweep.
5. **Generation with limited context?** Prefer LoRA over prefix tuning: prefixes eat the context window.
6. **Always tune the learning rate.** The LoRA optimal LR is often ~10× the full fine-tuning LR, and the interaction with rank and scaling is bigger than most other knobs.

## Sources

Primary papers (arXiv full text read for this report):

- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* — https://arxiv.org/abs/1902.00751
- Pfeiffer et al., *AdapterFusion* — https://arxiv.org/abs/2005.00247
- Li & Liang, *Prefix-Tuning* — https://arxiv.org/abs/2101.00190
- Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning* — https://arxiv.org/abs/2104.08691
- Liu et al., *GPT Understands, Too (P-tuning)* — https://arxiv.org/abs/2103.10385
- Liu et al., *P-Tuning v2* — https://arxiv.org/abs/2110.07602
- Ben Zaken et al., *BitFit* — https://arxiv.org/abs/2106.10199
- Hu et al., *LoRA* — https://arxiv.org/abs/2106.09685
- Mahabadi et al., *Compacter* — https://arxiv.org/abs/2106.04647
- He et al., *Towards a Unified View of Parameter-Efficient Transfer Learning* — https://arxiv.org/abs/2110.04366
- Liu et al., *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning (IA3)* — https://arxiv.org/abs/2205.05638
- Ding et al., *Delta Tuning* — https://arxiv.org/abs/2203.06904
- Zhang et al., *AdaLoRA* — https://arxiv.org/abs/2303.10512
- Dettmers et al., *QLoRA* — https://arxiv.org/abs/2305.14314
- Kopiczko et al., *VeRA* — https://arxiv.org/abs/2310.11454
- Kalajdzievski, *rsLoRA* — https://arxiv.org/abs/2312.03732
- Liu et al., *DoRA* — https://arxiv.org/abs/2402.09353
- Hayou et al., *LoRA+* — https://arxiv.org/abs/2402.12354
- Meng et al., *PiSSA* — https://arxiv.org/abs/2404.02948
- Biderman et al., *LoRA Learns Less and Forgets Less* — https://arxiv.org/abs/2405.09673
- Wu et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence* — https://arxiv.org/abs/2410.21228
- Zeng & Lee, *The Expressive Power of Low-Rank Adaptation* — https://arxiv.org/abs/2310.17513
- Zhang et al., *Revisiting Prefix-tuning* — https://arxiv.org/abs/2410.02200
- Wu et al., *When Do Prompting and Prefix-Tuning Work?* — https://arxiv.org/abs/2310.19698
- Rücklé et al., *A Comprehensive Analysis of Adapter Efficiency* — https://arxiv.org/abs/2305.07491
- Garg et al., *PEFT A2Z* — https://arxiv.org/abs/2504.14117
- Chen et al., *Punica: Multi-Tenant LoRA Serving* — https://arxiv.org/abs/2310.18547

Docs and practitioner sources:

- HuggingFace PEFT, LoRA developer guide — https://huggingface.co/docs/peft/developer_guides/lora
- HuggingFace PEFT, quantization guide — https://huggingface.co/docs/peft/developer_guides/quantization
- HuggingFace blog, *Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA* — https://huggingface.co/blog/4bit-transformers-bitsandbytes
- Sebastian Raschka, *Practical Tips for Finetuning LLMs Using LoRA* — https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms
- Thinking Machines Lab, *LoRA Without Regret* (Schulman et al., 2025) — https://thinkingmachines.ai/blog/lora/
