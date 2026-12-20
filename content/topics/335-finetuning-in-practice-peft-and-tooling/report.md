# 335 — Finetuning in Practice: PEFT and Tooling

**Part:** 09 Large Language Models > Post-Training — From Base Model to Aligned Assistant
**Status:** done
**Started:** 2026-12-20
**Method:** Primary papers → library docs → numbers cross-checked → report

**Read first (prereq):** 07 Deep Learning › Parameter-efficient finetuning (LoRA family) covers the lineage adapter → prefix/prompt → LoRA → QLoRA → DoRA as a concept. This note is the practical layer on top of it: what actually fits on a GPU, which knobs matter, and which tool to reach for.

## What we are looking at

Topic 334 ends with a loss: next-token cross-entropy on (prompt, ideal answer) pairs, with the prompt tokens masked out. This topic is everything around that loss that decides whether a run happens at all.

Three questions, in the order they bite:

1. **Will it fit?** Full finetuning of a 7B model in mixed precision needs about 84 GB before activations; a 65B model needs more than 780 GB (QLoRA paper). That is multi-node territory. PEFT exists to make the answer yes on one GPU.
2. **What exactly are you training?** LoRA freezes the big matrices and learns a rank-r correction. Everything practical follows from that one decision: rank, alpha, which modules, whether the base is quantized.
3. **How do you run it without fooling yourself?** Data formatting, multi-GPU sharding, evaluation during training, and the framework that hides the boilerplate.

The one-line answer: **LoRA is the default, QLoRA is the default when memory is tight, and the layer coverage matters more than the rank.**

## The Fine-Tuning Memory Wall

### The ledger

Training with Adam in mixed precision keeps several copies of every parameter:

| Tensor | Precision | Bytes/param |
|---|---|---|
| weights used by forward/backward | BF16/FP16 | 2 |
| gradients | BF16/FP16 | 2 |
| Adam first moment `m` | FP32 | 4 |
| Adam second moment `v` | FP32 | 4 |
| **total** | | **12** |

That is the baseline 12 bytes per parameter. Two optional extras push it higher: an FP32 master copy of the weights (+4) and FP32 gradients (+2), which is how the Transformers memory guide counts it, at 18 bytes (6 for weights in two copies, 8 optimizer, 4 gradients). Either way:

```text
7B model:   7e9 × 12 B = 84 GB      (or ~126 GB with a master copy and fp32 grads)
65B model:  65e9 × 12 B = 780 GB
70B model:  70e9 × 12 B = 840 GB
```

For scale: an RTX 4090 has 24 GB, an A100 has 80 GB, and the QLoRA paper's "single GPU" was a 48 GB professional card. Full finetuning of 7B does not fit the 24 GB card and barely fits the 80 GB one once activations are added.

### Activations are the second bill

Weights, gradients and optimizer state are not the only residents. The forward pass caches every intermediate needed by the backward pass: per layer, roughly `batch × seq_len × hidden` values (more for attention scores, which grow with `seq_len²`). The Transformers memory guide's example: a 4B model, mixed precision, batch size 16, needs roughly 85 GB in total, most of it activations. This is why a model that "fits" OOMs the moment you raise sequence length or batch size.

### What actually reduces it

| Lever | What it removes | Cost |
|---|---|---|
| **LoRA / PEFT** | gradients and Adam state for every frozen weight | adapter capacity is the only limit |
| **QLoRA (4-bit base)** | 3/4 of the frozen weight bytes | dequantize overhead, ~39% slower in one measured run |
| **Gradient checkpointing** | most cached activations (recomputed in backward) | extra compute for the recomputation |
| **ZeRO / FSDP sharding** | optimizer, gradients, parameters spread over GPUs | communication; more complicated launch |
| **8-bit / paged optimizer** | Adam state precision; spikes moved to CPU | small quality risk, page faults |
| **Smaller micro-batch + accumulation** | activation peak | more steps; same effective batch |

The practical stack for one 24 GB card is QLoRA + gradient checkpointing + a small micro-batch. For many cards, FSDP or DeepSpeed ZeRO on top.

Concrete hardware table from the LLaMA-Factory docs (7B model, approximate):

```text
Full bf16            60 GB
LoRA / freeze        16 GB
QLoRA 8-bit          10 GB
QLoRA 4-bit           6 GB
```

The same table says a 70B model needs 600 GB for full finetuning but 48 GB for 4-bit QLoRA.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Memory to finetune a 7B model: full finetuning about 84 GB split into 14 GB weights, 14 GB gradients and 56 GB optimizer state; LoRA about 14.2 GB because only the weights remain; QLoRA about 3.7 GB because the frozen weights are stored in 4 bits. Dashed lines mark a 24 GB RTX 4090 and an 80 GB A100.">
<text class="h" x="14" y="22">Fine-tune a 7B model (GB)</text>
<path class="lo dash" d="M188,48 V196"/><text class="s ok" x="188" y="42" text-anchor="middle">24: RTX 4090</text>
<path class="ln dash" d="M422,48 V196"/><text class="s m" x="422" y="42" text-anchor="middle">80: A100</text>
<text x="14" y="76">full FT</text>
<rect class="bx" x="90" y="58" width="53" height="26"/><rect class="bxa" x="143" y="58" width="53" height="26"/><rect class="bxw" x="196" y="58" width="213" height="26"/>
<text class="s wa" x="413" y="76">84</text>
<text x="14" y="127">LoRA</text>
<rect class="bx" x="90" y="109" width="53" height="26"/><rect class="bxa" x="143" y="109" width="2" height="26"/><rect class="bxw" x="145" y="109" width="2" height="26"/>
<text class="s" x="156" y="127">14.2</text>
<text x="14" y="178">QLoRA</text>
<rect class="bx" x="90" y="160" width="13" height="26"/><rect class="bxa" x="103" y="160" width="2" height="26"/><rect class="bxw" x="105" y="160" width="2" height="26"/>
<text class="s ok" x="116" y="178">3.7</text>
<rect class="bx" x="14" y="206" width="12" height="12"/><text class="s" x="32" y="217">weights</text>
<rect class="bxa" x="104" y="206" width="12" height="12"/><text class="s" x="122" y="217">grads</text>
<rect class="bxw" x="180" y="206" width="12" height="12"/><text class="s" x="198" y="217">optimizer</text>
<text class="s m" x="14" y="242">65B: about 780 GB full FT vs under 48 GB QLoRA</text>
</svg>
<figcaption>LoRA removes almost all gradient and optimizer memory; QLoRA then shrinks the frozen weights to 4 bits.</figcaption>
</figure>

## LoRA: The Low-Rank Insight

For a weight matrix `W₀ ∈ ℝ^{d×k}`, full finetuning learns `ΔW` of the same shape. LoRA (Hu et al., 2021) instead learns

```text
W = W₀ + ΔW = W₀ + BA,     B ∈ ℝ^{d×r},  A ∈ ℝ^{r×k},  r ≪ min(d, k)
h = W₀x + (α/r) · BAx
```

`W₀` is frozen, `A` and `B` are trainable. For a 4096×4096 projection with `r = 16`:

```text
full ΔW: 4096 × 4096            = 16,777,216 params
LoRA:    4096 × 16 + 16 × 4096  =    131,072 params   (0.78%, 128× fewer)
```

The hypothesis is **intrinsic rank**: the update a pretrained model needs for a new task occupies a low-dimensional subspace even though the weight lives in a huge one. The paper traces the idea to prior work on low intrinsic dimension (Li et al., 2018; Aghajanyan et al., 2020) and then tests it empirically. Importantly, the argument only works because the base model is already pretrained. On a randomly initialized model the needed update is not low-rank; LoRA is a *steering* mechanism, not a training-from-scratch mechanism.

### Why the parameter count is not the whole story

LoRA's headline numbers are about memory and storage, not FLOPs:

- GPT-3 175B: 10,000× fewer trainable parameters, 3× less GPU memory (abstract).
- VRAM during training on GPT-3 175B: 1.2 TB → 350 GB.
- With `r = 4` on query and value only, the adapter checkpoint is 35 MB instead of 350 GB, a ~10,000× reduction.
- 25% higher training throughput than full finetuning at 175B (32.5 → 43.1 tokens/s per V100).

The forward pass still multiplies by the full `W₀`, so LoRA does not make a step 128× cheaper. It makes the *state* 128× smaller, which is what lets a bigger batch or a smaller GPU.

### Merging

After training, `W₀ + BA` can be folded into one matrix. The merged model has the original architecture: no extra layers, no runtime branching, no inference latency. This is LoRA's structural advantage over adapters and prefix tuning. It also makes the standard deployment pipeline possible: train several adapters, keep one base model, merge (or hot-swap) per client.

### Does LoRA match full finetuning?

Sometimes. The evidence is more nuanced than the early papers:

- **LoRA paper:** on par or better than finetuning on RoBERTa, DeBERTa, GPT-2, GPT-3 for its tasks.
- **QLoRA paper:** with LoRA on *all* linear layers, 4-bit QLoRA matches 16-bit full finetuning on its instruction-following benchmarks.
- **"LoRA Learns Less and Forgets Less" (Biderman et al., 2024):** on code and math, in both instruction tuning and continued pretraining, standard low-rank LoRA substantially *underperforms* full finetuning. It does, however, forget less of the base model, and full finetuning learns perturbations with 10-100× higher rank.
- **"LoRA vs Full Fine-tuning: An Illusion of Equivalence" (Shuttleworth et al., 2024):** LoRA weight updates contain new high-ranking singular vectors, "intruder dimensions", that full finetuning does not produce. Forgetting is concentrated in those dimensions, and scaling them down recovers base-model behavior with little task loss.

Practical reading: for style, format and instruction-following, LoRA is enough. For new knowledge or a hard domain shift, expect a gap and consider higher rank, more layers, or full finetuning.

<figure class="dg">
<svg viewBox="0 0 460 268" role="img" aria-label="A LoRA layer for a 4096 by 4096 projection with rank 16. The input x of 4096 values goes through the frozen 4096 by 4096 matrix W and, in parallel, through A of shape 16 by 4096, then B of shape 4096 by 16. The adapter output is scaled by alpha over r and added to the frozen output.">
<defs><marker id="d335ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d335bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="14" width="120" height="30" rx="5"/><text class="s" x="230" y="34" text-anchor="middle">x (4096)</text>
<path class="ln" d="M212,44 L122,74" marker-end="url(#d335ba)"/>
<path class="la" d="M250,44 L320,74" marker-end="url(#d335bb)"/>
<rect class="bx" x="34" y="76" width="140" height="120"/>
<text class="l" x="104" y="128" text-anchor="middle">W</text>
<text class="s" x="104" y="150" text-anchor="middle">4096 × 4096</text>
<text class="s m" x="104" y="170" text-anchor="middle">frozen</text>
<rect class="bxa" x="262" y="76" width="130" height="18"/>
<text class="s ac" x="404" y="90">A</text>
<text class="s" x="262" y="112">16 × 4096</text>
<text class="s m" x="262" y="130">down to r</text>
<path class="la" d="M327,94 V120" marker-end="url(#d335bb)"/>
<rect class="bxa" x="318" y="122" width="18" height="74"/>
<text class="s ac" x="342" y="142">B</text>
<text class="s" x="342" y="160">4096 × 16</text>
<text class="s m" x="342" y="178">up to d</text>
<text class="s m" x="342" y="194">starts at 0</text>
<path class="ln" d="M104,196 L218,228" marker-end="url(#d335ba)"/>
<path class="la" d="M318,196 L240,228" marker-end="url(#d335bb)"/>
<text class="s ac" x="296" y="228">× α/r</text>
<circle class="bx" cx="230" cy="236" r="12"/><text x="230" y="241" text-anchor="middle">+</text>
<path class="ln" d="M230,248 V254" marker-end="url(#d335ba)"/>
<text class="s" x="230" y="266" text-anchor="middle">h = Wx + (α/r)·BAx</text>
<text class="s wa" x="14" y="266">16.8M params</text>
</svg>
<figcaption>Only the thin A and B matrices train; the big W stays frozen and B·A adds a rank-16 update that can be merged away.</figcaption>
</figure>

## LoRA in Practice: Initialization, Scaling, and Rank

### Initialization

LoRA initializes `A` with a small random Gaussian and `B` with zeros, so `BA = 0` at step 0: the model starts exactly at the pretrained solution, with no random perturbation. PEFT's default is Kaiming-uniform for `A` and zeros for `B` (same identity behavior).

The zero-B start also explains the shape of the training curve: the adapter has to grow from nothing, so early loss is flat compared with full finetuning.

Newer initializers try to start closer to the eventual answer. PEFT documents several: **PiSSA** (initialize from the principal singular vectors of `W`), **LoftQ** (minimize quantization error for QLoRA), **OLoRA** (QR decomposition), **EVA** (data-driven, from input activation SVD), **CorDA** (task-aware), **LoRA-GA** (gradient-based), **MiCA** (minor singular components, for continued pretraining). These change convergence speed and small-data behavior, not the basic mechanism.

### Alpha scaling

The adapter output is multiplied by `α/r`:

```text
h = W₀x + (α/r)·BAx
```

The original paper's framing: since `α` is a constant and tuning it is roughly equivalent to tuning the learning rate when initialization is scaled appropriately, they set `α` to the first `r` they tried and stopped tuning it. The `1/r` factor keeps the update's magnitude roughly stable as rank changes.

Two consequences get used daily:

- **`α = 2r` is a common heuristic** (Raschka's experiments and much default config). Higher `α` = stronger adapter = faster fit but more instability.
- **At high rank, `α/r` over-shrinks**, which is why rank 256 often looks no better than rank 16. **rsLoRA** (Kalajdzievski, 2023) proves the correct denominator is `√r`, giving `α/√r`, so bigger ranks keep their learning capacity. PEFT enables it with `use_rslora=True`.
- QLoRA's own experiments fixed `α = 64` and searched the learning rate instead, noting that "LoRA α is always proportional to the learning rate".

<figure class="dg">
<svg viewBox="0 0 460 232" role="img" aria-label="Effective adapter scale against rank for alpha equal 16. With alpha over r the scale falls from 4 at rank 4 to 0.125 at rank 128, so higher ranks learn more slowly. With alpha over square root of r, the scale falls only from 8 to about 1.4, so higher ranks keep their capacity.">
<text class="h" x="20" y="22">Effective scale, α = 16</text>
<path class="ln" d="M60,200 H380"/>
<path class="ln" d="M60,200 V60"/>
<text class="s m" x="60" y="216" text-anchor="middle">4</text>
<text class="s m" x="120" y="216" text-anchor="middle">8</text>
<text class="s m" x="180" y="216" text-anchor="middle">16</text>
<text class="s m" x="240" y="216" text-anchor="middle">32</text>
<text class="s m" x="300" y="216" text-anchor="middle">64</text>
<text class="s m" x="360" y="216" text-anchor="middle">128</text>
<text class="s m" x="380" y="220" text-anchor="end">rank r</text>
<text class="s m" x="52" y="200" text-anchor="end">0</text>
<text class="s m" x="52" y="140" text-anchor="end">4</text>
<text class="s m" x="52" y="80" text-anchor="end">8</text>
<path class="la" d="M60,140 L120,170 L180,185 L240,192.5 L300,196 L360,198"/>
<circle class="fa" cx="60" cy="140" r="3"/><circle class="fa" cx="120" cy="170" r="3"/><circle class="fa" cx="180" cy="185" r="3"/><circle class="fa" cx="240" cy="192.5" r="3"/><circle class="fa" cx="300" cy="196" r="3"/><circle class="fa" cx="360" cy="198" r="3"/>
<path class="lo" d="M60,80 L120,115 L180,140 L240,157.5 L300,170 L360,178.8"/>
<circle class="fo" cx="60" cy="80" r="3"/><circle class="fo" cx="120" cy="115" r="3"/><circle class="fo" cx="180" cy="140" r="3"/><circle class="fo" cx="240" cy="157.5" r="3"/><circle class="fo" cx="300" cy="170" r="3"/><circle class="fo" cx="360" cy="178.8" r="3"/>
<text class="s ac" x="368" y="196">α/r</text>
<text class="s ok" x="368" y="176">α/√r</text>
<text class="s m" x="20" y="230">same α, two denominators: the blue line starves high ranks</text>
</svg>
<figcaption>With α/r, doubling the rank halves the update size; rsLoRA's α/√r keeps high-rank adapters learning at full strength.</figcaption>
</figure>

### Target module selection

Which matrices get an adapter turns out to matter more than rank:

- **LoRA paper (GPT-3 175B, fixed 18M budget):** adapting `Wq` and `Wv` gave the best overall result (WikiSQL 73.7, MultiNLI 91.3 at rank 4), while spending the whole budget on `Wq` or `Wk` alone was clearly worse (70.4 / 70.0 on WikiSQL). Their reading: at a fixed budget it is better to adapt more matrices at lower rank than one matrix at high rank.
- **QLoRA:** "LoRA on all linear transformer block layers are required to match full finetuning performance." Adapting only q and v did not replicate full FT for large models. Rank, by contrast, "does not affect performance" much once all layers are adapted.
- **Raschka's experiments (7B Llama 2, r=8):** q/v only = 4.19M trainable params, 14.18 GB; all layers = 20.28M params (5×), 16.62 GB, noticeably better benchmark results.
- **PEFT:** `target_modules="all-linear"` is the documented QLoRA-style setting. Module names differ per architecture (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` on Llama-family).

The default that emerged: **all linear layers in attention and MLP**, not just q/v. Embeddings and the LM head are usually left alone, though `modules_to_save`/`trainable_token_indices` exist when new tokens are added.

### Rank selection

Rank controls capacity. Evidence:

- **LoRA paper Table 6:** rank as small as 1 was enough for `{Wq, Wv}` on WikiSQL/MultiNLI; rank 64 was no better.
- **QLoRA:** rank (8 to 256) barely mattered when every layer had an adapter; dropout 0.05 helped 7B/13B but not 33B/65B.
- **"LoRA Learns Less":** full finetuning finds updates 10-100× higher rank than typical LoRA, which is one explanation for the quality gap on hard domains.
- **Raschka:** higher `r` risks overfitting; he found `r = 256` best on his Alpaca/LIMA setup, with `α = 128` (0.5× scaling) beating `α = 512`.

Practical range: `r = 8-16` for style and formatting, `16-32` for general instruction tuning, `64-128` when the domain is far from pretraining or the dataset is large and diverse, `256+` with diminishing returns. Start at 16, raise only when validation loss plateaus without overfitting.

## QLoRA: Quantized Base, Full-Precision Adapters

LoRA shrinks the *trainable* state, but the frozen base still sits in VRAM at 16 bits: 14 GB for 7B, 130 GB for 65B. QLoRA (Dettmers et al., 2023) stores the frozen base in 4 bits and keeps the adapters in BF16. The surprising result: it preserves 16-bit finetuning quality. 65B went from more than 780 GB to under 48 GB, on one GPU.

Three pieces make it work.

**1. NF4 (4-bit NormalFloat).** Pre-trained weights are roughly zero-mean Gaussian. A uniform INT4 grid spends its 16 levels evenly, so most levels land where few weights are. NF4 places the 16 levels at quantiles of a standard normal, dense near zero, sparse in the tails. Each small block of weights shares an absmax scale. Measured on Pile Common Crawl perplexity (125M to 13B models, QLoRA Table 2):

```text
Int4                 34.34
Float4 (E2M1)        31.07
Float4 (E3M0)        29.48
NFloat4 + DQ         27.41     lower is better
```

**2. Double quantization.** Every block stores a quantization constant (absmax). Those constants are millions of FP32 numbers. Double quantization quantizes the constants themselves to 8-bit, saving about **0.37 bits per parameter**, roughly 3 GB on a 65B model, with no measured quality loss.

**3. Paged optimizers.** Training spikes (a long batch, gradient checkpointing) can exceed VRAM even when the average fits. Paged optimizers use NVIDIA unified memory to move optimizer state to CPU RAM during a spike and bring it back after, like virtual memory.

Storage is 4-bit; computation is not. Weights are dequantized to the compute dtype (BF16) for each matmul, and only the BF16 adapters receive gradients. That dequantize-on-the-fly is why QLoRA is slower per step than 16-bit LoRA: one measured 7B comparison found **33% less memory but 39% longer runtime** (21.33 GB / 1.85 h → 14.18 GB / 2.79 h).

<figure class="dg">
<svg viewBox="0 0 480 274" role="img" aria-label="QLoRA memory and data flow. The frozen base is stored in 4-bit NormalFloat with per-block constants, which are themselves 8-bit quantized. For each matrix multiply it is dequantized to bfloat16, while the LoRA A and B matrices stay bfloat16 and receive all gradients. Optimizer state for the adapters can page to CPU memory during spikes.">
<defs><marker id="d335qa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">What lives where in QLoRA</text>
<rect class="bx" x="20" y="42" width="180" height="58" rx="6"/>
<text class="s" x="110" y="64" text-anchor="middle">base weights: NF4</text>
<text class="s m" x="110" y="82" text-anchor="middle">4 bits each, block absmax</text>
<text class="s m" x="110" y="96" text-anchor="middle">3.5 GB for 7B (vs 14 GB)</text>
<rect class="bx" x="20" y="112" width="180" height="40" rx="6"/>
<text class="s" x="110" y="130" text-anchor="middle">block constants: 8-bit</text>
<text class="s m" x="110" y="146" text-anchor="middle">double quantization: −0.37 bits/param</text>
<path class="ln" d="M200,71 H240" marker-end="url(#d335qa)"/>
<rect class="bxa" x="242" y="42" width="218" height="58" rx="6"/>
<text class="s ac" x="351" y="64" text-anchor="middle">dequantize to BF16, then matmul</text>
<text class="s m" x="351" y="82" text-anchor="middle">storage is 4-bit; compute is not</text>
<text class="s m" x="351" y="96" text-anchor="middle">slower per step, same result</text>
<path class="ln" d="M351,100 V124" marker-end="url(#d335qa)"/>
<rect class="bxo" x="242" y="126" width="218" height="54" rx="6"/>
<text class="s ok" x="351" y="146" text-anchor="middle">LoRA A and B: BF16</text>
<text class="s m" x="351" y="164" text-anchor="middle">the only parameters that get gradients</text>
<path class="ln" d="M351,180 V202" marker-end="url(#d335qa)"/>
<rect class="bx" x="242" y="204" width="218" height="46" rx="6"/>
<text class="s" x="351" y="223" text-anchor="middle">optimizer state: paged</text>
<text class="s m" x="351" y="240" text-anchor="middle">spike → CPU RAM, then back</text>
<text class="s m" x="20" y="266">7B total: about 3.7 GB, versus 14.2 GB for 16-bit LoRA</text>
</svg>
<figcaption>QLoRA keeps the frozen base in 4 bits and only dequantizes it for matmuls; adapters and their optimizer state stay in 16-bit.</figcaption>
</figure>

### The QLoRA recipe

```python
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)   # casts norms, enables checkpointing
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"))
# TrainingArguments(optim="paged_adamw_8bit", gradient_checkpointing=True, bf16=True, ...)
```

The `prepare_model_for_kbit_training` step matters: it casts the non-quantized layers (norms, head) to FP32, freezes the quantized weights, and turns on input-requiring-grad for checkpointing.

### The double-rounding mistake

A common pipeline error: QLoRA-train the adapter on a 4-bit base, merge it into that 4-bit base, then quantize the merged model for serving. That rounds twice, and merging into quantized weights is not exact (PEFT's own docs warn that merge/unmerge on a quantized model can accumulate error). Correct order: reload the base in FP16/BF16, merge the adapter at full precision, then quantize once for deployment.

## The Rest of the PEFT Family

LoRA is the default, but the family is worth knowing because each member says something about where a transformer's behavior can be steered.

| Method | What is trained | Size | Mergeable? | Notes |
|---|---|---|---|---|
| **Adapters** (Houlsby et al., 2019) | bottleneck MLP inserted after attention/FFN | +3.6% params | no | within 0.4% of full FT on GLUE; permanent latency |
| **Prefix tuning** (Li & Liang, 2021) | continuous key/value prefix at every layer | 0.1% | no | consumes context window |
| **Prompt tuning** (Lester et al., 2021) | soft prompt at the input only | often < 100K | no | simplification of prefix tuning; matches full tuning at T5 scale |
| **IA3** (Liu et al., 2022) | three learned vectors rescaling K, V and FFN activations | tiny | yes (rescales) | strongest when little capacity is needed |
| **LoRA** (Hu et al., 2021) | rank-r `BA` per selected matrix | 0.1-1% | yes | default; no inference cost after merge |
| **QLoRA** (Dettmers et al., 2023) | LoRA on a 4-bit base | same as LoRA | yes, at 16-bit | memory-first variant |
| **DoRA** (Liu et al., 2024) | magnitude vector + LoRA direction | slightly more than LoRA | yes | decomposes `W = m·V/‖V‖`; better low-rank accuracy |

Why the non-LoRA methods still matter:

- **Adapters** showed that a tiny inserted module can match full finetuning. Their weakness is structural: the extra depth is always in the forward path, so inference is slower forever.
- **Prefix and prompt tuning** never touch weights at all. They shine when one frozen model must serve many tasks and the adapter must be tiny, and they suffer when context is scarce because the prefix occupies tokens.
- **IA3** reduces the intervention to a rescale, which is a useful upper bound on "how little can you train and still adapt".
- **DoRA** is the current best-known upgrade to LoRA for low-rank accuracy: it separates magnitude from direction, applies LoRA to the direction, and trains the magnitude directly. After merging it costs nothing extra at inference.

The broader PEFT ecosystem in frameworks also includes VeRA, AdaLoRA, LoHa/LoKr, OFT, GaLore, PiSSA, LoftQ, and LoRA+. Most of them are variations on the same theme: choose a smaller subspace for the update.

## Choosing your method

```text
Can you fit full finetuning (many GPUs, big data)?
├─ yes, and the task needs new knowledge → full FT (or high-rank LoRA first)
└─ no
   └─ Does the frozen base fit in 16-bit on one GPU?
      ├─ yes → LoRA, r=16-32, all linear layers, alpha=2r
      └─ no  → QLoRA (NF4 + double quant + paged optimizer), same LoRA config
```

Then the deployment question:

- **One model, one task** → merge the adapter and serve the merged model.
- **Many clients, one base** → keep adapters separate (they are megabytes) and swap or serve them with a multi-LoRA engine.
- **Tiny per-task adapters, frozen base, no weight access** → prompt/prefix tuning.
- **Need the last 1% accuracy on a hard domain** → raise rank, target all layers, and compare against full finetuning on a held-out set before assuming LoRA is enough.

## Practical recipe

### Data preparation

- **Use the model's chat template.** TRL's `SFTTrainer` applies it automatically for conversational datasets; a mismatched template is a classic silent failure.
- **Mask what you don't want to learn.** `assistant_only_loss=True` (needs `{% generation %}` in the chat template) or a prompt-completion dataset with `completion_only_loss` keeps the loss off user turns and system prompts.
- **Pick the sequence length from the data.** Too short truncates real answers; too long wastes memory on padding. TRL ships a length-profiler utility for this.
- **Pack when padding dominates.** Packing groups several examples into one `max_length` row; BFD packing is the default, and "wrapped" concatenation is the aggressive, continuity-breaking option.
- **Quality beats quantity.** QLoRA's Guanaco results and LIMA both showed small curated sets beating large noisy ones. Deduplicate, check for leakage, and keep a held-out split.

### Hyperparameters that matter

```text
rank r            16 (start), 32-64 for harder domains
alpha             2r (or use rsLoRA with alpha/sqrt(r))
target modules    all-linear (attention + MLP)
dropout           0.05 for small models, 0 for large ones
learning rate     1e-4 to 2e-4 for LoRA (TRL suggests about 1e-4;
                  Unsloth's default is 2e-4)
epochs            1-3; more can hurt on a static dataset (Raschka)
batch             micro-batch to fit, then gradient accumulation
scheduler         cosine or linear with warmup
```

The 7B QLoRA run at `r=256, α=512` in Raschka's experiments took about 3 hours on an A100 for 50k Alpaca examples. A 7B LoRA run fits in 14-17 GB; with QLoRA, 6-10 GB is realistic.

### Multi-GPU infrastructure

- **DDP** replicates the whole model on every GPU. Only the gradients are all-reduced. Good when the model fits per GPU.
- **FSDP** shards parameters, gradients and optimizer state across GPUs, so a model larger than one GPU can train. FSDP + QLoRA is the combination that lets a 70B model train on two 24 GB cards (Axolotl docs, following Answer.AI's work).
- **DeepSpeed ZeRO** does the same sharding in three stages (optimizer → gradients → parameters), with CPU offload as an extra option.
- **Paged optimizers + gradient checkpointing** are per-GPU tricks that compose with all of the above.

### Evaluation during training

- Track validation loss on a held-out split, not training loss; the gap is the overfitting signal.
- Evaluate the actual task (accuracy, exact match, judge score) every N steps, because loss and quality decouple on small datasets.
- Keep a regression set of general capabilities. Raschka's LoRA models got *worse* at arithmetic after Alpaca tuning, a reminder that forgetting is real.
- Compare against the base model with the same prompt template, and save the adapter config with the weights (a bare `adapter_model.safetensors` is not reproducible).

### Frameworks

| Framework | What it gives you | Best for |
|---|---|---|
| **PEFT** | the adapters themselves: LoRA, DoRA, IA3, prefix, etc. | library-level control |
| **TRL** | `SFTTrainer`, `DPOTrainer`, packing, masking, PEFT integration | HF-native training loops |
| **Axolotl** | YAML configs, many methods, FSDP + QLoRA, preprocessing | reproducible config-driven runs |
| **LLaMA-Factory** | 100+ models, CLI and web UI, LoRA/QLoRA/full, export to vLLM |
| **Unsloth** | fused kernels, ~2× faster and up to 70% less VRAM on supported models | single-GPU speed |

They are not exclusive: a common stack is Axolotl or LLaMA-Factory for the run, PEFT for the adapter, TRL underneath, and vLLM for serving the merged or adapter model.

## The single fact

**LoRA makes the update small, not the model: the frozen base still costs what it costs, which is why QLoRA quantizes it, and why the layer coverage (all linear layers) matters more than the rank.**

## Source list

1. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (arXiv:2106.09685) — https://arxiv.org/abs/2106.09685 ; full text https://arxiv.org/html/2106.09685v2 (§4.1-4.2 memory and merge, §7.1 target modules, §7.2 rank)
2. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (arXiv:2305.14314) — https://arxiv.org/abs/2305.14314 ; full text https://arxiv.org/html/2305.14314v1 (NF4, double quantization, paged optimizers, all-linear finding, Appendix A hyperparameters)
3. Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (arXiv:1902.00751) — https://arxiv.org/abs/1902.00751
4. Li & Liang, *Prefix-Tuning* (arXiv:2101.00190) — https://arxiv.org/abs/2101.00190
5. Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning* (arXiv:2104.08691) — https://arxiv.org/abs/2104.08691
6. Liu et al., *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning* (IA3, arXiv:2205.05638) — https://arxiv.org/abs/2205.05638
7. Kalajdzievski, *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA* (rsLoRA, arXiv:2312.03732) — https://arxiv.org/abs/2312.03732
8. Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation* (arXiv:2402.09353) — https://arxiv.org/abs/2402.09353
9. Biderman et al., *LoRA Learns Less and Forgets Less* (arXiv:2405.09673) — https://arxiv.org/abs/2405.09673
10. Shuttleworth et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence* (arXiv:2410.21228) — https://arxiv.org/abs/2410.21228
11. Hugging Face PEFT, *LoRA* developer guide (initialization, rsLoRA, target modules, merging, LoRA+/PiSSA/LoftQ/DoRA) — https://huggingface.co/docs/peft/developer_guides/lora
12. Hugging Face PEFT, *Quantization* guide (bitsandbytes setup, `prepare_model_for_kbit_training`, QLoRA-style `all-linear`, merge caveats) — https://huggingface.co/docs/peft/developer_guides/quantization
13. Hugging Face Transformers, *GPU memory usage* (weights, optimizer, gradients, activations ledger) — https://huggingface.co/docs/transformers/main/en/model_memory_anatomy
14. Hugging Face TRL, *SFT Trainer* (dataset formats, assistant/completion masking, packing) — https://huggingface.co/docs/trl/sft_trainer
15. Hugging Face TRL, *Reducing Memory Usage* (packing, padding-free, activation offload/checkpointing) — https://huggingface.co/docs/trl/reducing_memory_usage
16. Hugging Face blog, *Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA* (4-bit compute, double quant saves 0.4 bits/param) — https://huggingface.co/blog/4bit-transformers-bitsandbytes
17. Sebastian Raschka, *Practical Tips for Finetuning LLMs Using LoRA* (memory, rank/alpha, all-layer results, epochs) — https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms
18. Axolotl docs, *Quickstart* and *FSDP + QLoRA* (YAML configs, hardware tables via LLaMA-Factory) — https://docs.axolotl.ai/docs/getting-started.html , https://docs.axolotl.ai/docs/fsdp_qlora.html
19. LLaMA-Factory (models, methods, hardware requirements table) — https://github.com/hiyouga/LLaMA-Factory
20. Unsloth docs, *Fine-tuning LLMs Guide* (LoRA vs QLoRA, epochs, learning rates, dataset practice) — https://docs.unsloth.ai/get-started/fine-tuning-llms-guide
