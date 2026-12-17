# Efficient LLMs — Quantization & PEFT

*Section 7*

## Idea
Big models do not fit on one GPU. Quantization stores weights in fewer bits so the model gets small. PEFT (mainly LoRA and QLoRA) trains less than 1% of parameters so you can customize the model cheaply.

## Picture
```mermaid
flowchart LR
  A["Pre-trained base model<br/>FP16, 14 GB"] --> B["QLoRA fine-tune<br/>NF4 base + LoRA r=16"]
  B --> C["Small adapter<br/>about 80 MB"]
  C --> D["Merge adapter into base<br/>at FP16"]
  D --> E{"Where to serve?"}
  E -->|"GPU"| F["AWQ 4-bit<br/>served by vLLM"]
  E -->|"CPU or laptop"| G["GGUF Q4_K_M<br/>served by Ollama"]
  F --> H["Serve and monitor quality"]
  G --> H
```

First LLM felt like museum exhibit. Look, don’t touch. Teammate suggested “quantizing to 4-bit” — physically winced. *Round* seven billion trained floats to four bits each? Felt like compressing symphony into ringtone. Avoided it. Kept renting bigger GPU instances, watching bills climb, telling myself precision was non-negotiable.

Then: $2,400 cloud bill for single week of inference. Also needed fine-tuning for three clients, each wanting domain-specific behavior. Full fine-tuning for 7B model needs 84 GB VRAM — more than A100 offers. That morning, discomfort of not understanding quantization and PEFT grew too painful. Here’s that dive.

**Quantization** = representing model weights (sometimes activations) in fewer bits — 16-bit or 32-bit float down to 8-bit, 4-bit integers, or lower. First practical 4-bit LLM methods appeared 2022–2023 (GPTQ, AWQ), now standard for deployment. **Parameter-Efficient Fine-Tuning (PEFT)** = family of techniques customizing model behavior by training &lt;1% of parameters. LoRA (2021) dominates. QLoRA (2023) married quantization with LoRA — fine-tune 65B model on single GPU.

## The Suitcase Problem

Imagine packing for two-week trip, airline says suitcase max 24 kg. Wardrobe weighs 140 kg. Two choices: buy bigger suitcase (rent more GPUs), or pack smarter (quantization). Everyone starts buying bigger suitcases. Eventually everyone learns to pack.

Concrete numbers. 7B-parameter model stores each param as FP16 = 2 bytes per parameter. Weight storage:

```text
7,000,000,000 parameters × 2 bytes = 14,000,000,000 bytes = 14 GB
```

RTX 4090 = 24 GB VRAM. A100 = 80 GB. 7B model in FP16 fits on 4090 with room to spare. 70B model (140 GB) doesn’t fit on *anything* single-GPU. That’s suitcase problem for inference.

For fine-tuning, suitcase gets heavier. Need weights, gradients (same size), and optimizer states. Adam keeps two extra copies — running mean and variance — both FP32. Math:

```text
# The memory budget for fine-tuning a 7B model

weights    = 7B × 2 bytes  =  14 GB   (FP16)
gradients  = 7B × 2 bytes  =  14 GB   (FP16)
optimizer  = 7B × 8 bytes  =  56 GB   (FP32 master + 2 × FP32 moments)
                              ─────────
total                       ≈  84 GB

# For a 70B model:  840 GB.  That’s ten A100-80GB GPUs,
# and we haven’t even counted activations yet.
```

This problem = what rest of this section solves. Pack same model into much smaller suitcase — and customize it without unpacking everything.

Running scenario throughout: you have 7B language model, works well for general conversation. Need to deploy for customer support product. Must run on single GPU. Three different clients want customized versions. This is where quantization and PEFT go from “nice to know” to “cannot ship without this.”

## What Quantization Actually Does to a Number

Before fancy methods with intimidating acronyms, need to understand one simple operation: rounding.

FP16 can represent ~65,000 distinct values. INT8 = 256 values. INT4 = 16 values. **Quantization** maps those 65,000 possible values down to 256, or 16, or fewer. Every weight gets snapped to nearest value on much coarser grid.

Tiny example. Four weights from one layer:

```text
Original (FP16):   [0.23,  -0.71,  0.02,  1.05]
```

Store as 4-bit signed integers = values from −8 to +7 (16 slots). Find largest absolute value: 1.05. Compute **scale factor** mapping 1.05 to max INT4 value (7):

```text
scale = 1.05 / 7 = 0.15
```

Divide each weight by scale, round to nearest integer:

```text
0.23  / 0.15 =  1.53  →  round to  2
-0.71 / 0.15 = -4.73  →  round to -5
0.02  / 0.15 =  0.13  →  round to  0
1.05  / 0.15 =  7.00  →  round to  7

Quantized (INT4):   [2,  -5,  0,  7]
```

Each number fits in 4 bits instead of 16. For inference, multiply back by scale factor:

```text
Dequantized:   [2 × 0.15,  -5 × 0.15,  0 × 0.15,  7 × 0.15]
             = [0.30,      -0.75,       0.00,       1.05]

Error:         [+0.07,     -0.04,       -0.02,      0.00]
```

That’s quantization. Introduced rounding error — 0.23 became 0.30, 0.02 became 0.00 — but overall structure preserved. Biggest weight still biggest. Negative still negative. 4× less memory.

Entire quantization research field = making rounding errors as small as possible. GPTQ, AWQ, NF4 — all different strategies for minimizing rounding damage.

## Symmetric vs Asymmetric Quantization

Example above used **symmetric quantization**: range centered at zero, −max to +max. One scale factor, done. Works well for LLM weight matrices — roughly centered around zero (close to Gaussian distribution).

But values not centered at zero? Activations after ReLU = always non-negative. Symmetric quantization wastes half of 16 INT4 slots on negative numbers that never appear. Wasting half precision.

**Asymmetric quantization** fixes this — allows off-center range. Maps [min, max] instead of [−max, +max]. Requires second number, **zero-point**, to track where zero falls on quantized grid.

```text
# Symmetric: one number to store (scale)
quantized = round(value / scale)
dequantized = quantized × scale

# Asymmetric: two numbers to store (scale + zero_point)
quantized = round(value / scale) + zero_point
dequantized = (quantized - zero_point) × scale
```

In practice, LLM weight quantization almost always uses symmetric. Weights well-behaved enough that centered range works, saves overhead of storing zero-point per group. Activation quantization sometimes benefits from asymmetric, especially after ReLU-style nonlinearities.

## Granularity: How Many Numbers Share a Ruler

Subtlety that breaks things: scale factor in our example was computed from entire set of four weights. Real model: single weight matrix might be 4096 × 4096 = 16 million values. One scale factor for all 16M values + single outlier 10× larger than rest = quantization grid stretched so wide that most values crush into few bins near zero.

Like using one ruler to measure both skyscraper and matchbox. Tick marks so far apart you can’t tell 2-inch matchbox from 3-inch one.

This = **per-tensor quantization**, worst option. One scale factor for millions of values. One outlier ruins everything.

**Per-channel quantization** better: each row gets own scale factor. Own ruler per row, so outlier in row 37 doesn’t affect row 4,000. Helps a lot.

**Per-group quantization** goes further: chop each row into groups of 128 consecutive values, each group gets own scale factor. 128 values sharing ruler = fine-grained enough for local weight distribution variations. Cost: one FP16 scale per 128 INT4 values — ~0.8 bits overhead per parameter. Theoretical 4.0 bits becomes ~4.8 effective bits.

Group-128 = industry standard for 4-bit LLM quantization. No clean theoretical explanation for why 128 is magic number, but empirically hits sweet spot between quality and overhead. Every major method — GPTQ, AWQ, GGUF k-quant — defaults to it.

Suitcase analogy extends: per-tensor = one compression bag for all clothes. Per-group = rolling each outfit individually — more packaging overhead, but everything arrives in better shape.

## Post-Training Quantization: GPTQ, AWQ, and GGUF

Everything so far = basic rounding. Question: can we do smarter than naive rounding to minimize damage? That’s what post-training quantization (PTQ) methods do. Take pre-trained model, run through quantization algorithm, get smaller model with minimal quality loss. No retraining required.

Three methods that matter most, in order of appearance.

### GPTQ: Error Compensation

GPTQ (Frantar et al., 2023) = first method reliably quantizing LLMs to 4 bits without catastrophic quality loss. Key insight: when you round one weight and introduce error, you can *adjust remaining unquantized weights* to compensate.

Like packing suitcase — fold shirt too tight, creates bulge. Instead of ignoring it, rearrange next items to smooth things out. GPTQ does this for every weight, using **Hessian** (second-order gradient info from small calibration dataset) to figure out which adjustments matter most.

In practice: feed 128–256 representative examples through model to compute Hessian, quantize layer by layer. Whole process takes few hours for 7B model on single GPU.

```python
# GPTQ with the AutoGPTQ library
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

quantize_config = BaseQuantizeConfig(
    bits=4,             # 4-bit quantization
    group_size=128,     # per-group with 128 values per group
    damp_percent=0.01,  # dampening for Hessian inverse stability
)

model = AutoGPTQForCausalLM.from_pretrained(model_id, quantize_config)
model.quantize(calibration_data)    # needs ~128 examples
model.save_quantized("model-gptq-4bit")
# 14 GB model → ~3.9 GB on disk
```

GPTQ was breakthrough, but has limitations. Quantization process slow. Quality depends on good calibration data. Hessian-based compensation smart but expensive to compute.

### AWQ: Protecting What Matters

AWQ (Lin et al., 2023) took different approach. Instead of compensating errors after the fact, asks: *which weights matter most, can we protect them?*

Answer comes from activations. ~1% of weight channels consistently produce large-magnitude activations — “salient” channels carrying disproportionate importance. Naive quantization crushes these = quality collapses. AWQ trick: scale up salient weights *before* quantizing (giving them more INT4 range), scale down corresponding activations to compensate. Math identical, but salient weights get much finer quantization resolution.

```text
# AWQ conceptual trick (not actual code, but the idea)
#
# Before:  y = Quantize(W) · x          ← salient weights get crushed
# After:   y = Quantize(W · s) · (x / s)   ← salient weights preserved
#
# s is chosen based on activation magnitudes
# The math is identical: (W · s) · (x / s) = W · x
```

AWQ produces slightly better quality than GPTQ at same bit width (~0.1–0.2 perplexity points closer to FP16 baseline), quantizes faster, integrates well with vLLM for production serving. Default choice for GPU deployment in 2024.

### GGUF: The Laptop Format

GPTQ and AWQ are GPU-first formats. **GGUF** (GPT-Generated Unified Format) = completely different: format used by llama.cpp, designed for **CPU inference**. This lets you run 7B model on MacBook with no GPU.

GGUF offers spectrum of quantization levels, each different tradeoff:

```text
Quant Type    Bits/Weight    7B Size     Quality
──────────────────────────────────────────────────
Q2_K          ~2.6 bits      ~2.8 GB     Barely usable
Q4_K_M        ~4.8 bits      ~4.1 GB     Good  ← sweet spot
Q5_K_M        ~5.7 bits      ~4.8 GB     Very good
Q6_K          ~6.6 bits      ~5.5 GB     Excellent
Q8_0          8.0 bits       ~7.2 GB     Near-lossless
```

“K” = **k-quant**, technique allocating more bits to important layers (attention projections) and fewer to less important ones (certain feed-forward layers). “M” = medium aggressiveness. Also “S” for small (more aggressive, lower quality) and “L” for large (less aggressive, higher quality).

GGUF democratized local LLM access. Ollama, LM Studio, Jan all use GGUF under hood. “Run LLaMA on my laptop” = almost certainly GGUF quantized model.

Back to scenario: client wants model on own hardware without GPU → GGUF Q4\_K\_M. Serving from cloud GPU → AWQ 4-bit with vLLM. Different suitcases for different trips.

## SmoothQuant: Taming the Outliers

All three methods above quantize weights only. Activations stay full precision during inference. Good reason: activations have *nasty* outliers. Some channels produce values 100× larger than others. Quantize to INT8 → either clip outliers (catastrophic quality loss) or stretch range so wide all normal values collapse to few bins near zero.

But if we *could* quantize both weights and activations to INT8, we’d unlock hardware-native INT8 matmul. On modern GPUs, INT8 matmul ~2× faster than FP16. Worth pursuing.

SmoothQuant (Xiao et al., 2023) found elegant solution: **transfer quantization difficulty from activations to weights**. Divide each activation channel by smoothing factor `s`, multiply corresponding weight column by `s`. Mathematically identical: (X / s) · (W · s) = X · W. But now activation outliers tamed, weights absorbed extra variance. Both “smooth” enough to quantize to INT8 cleanly.

```text
# SmoothQuant transform
#
# Original:    Y = X · W         (X has outlier channels)
# Smoothed:    Y = (X / s) · (W · s)
#
# s = max(|X|)^α / max(|W|)^(1-α)
# α controls migration strength (α = 0.5 is typical)
#
# After smoothing, both X/s and W·s quantize cleanly to INT8
```

SmoothQuant = go-to method for high-throughput production serving wanting W8A8 (weights and activations both INT8). 2× speedup from hardware INT8 is real and meaningful at scale.

## Quantization-Aware Training

Everything above happens *after* training. What if model could learn to be quantization-friendly during training?

**Quantization-aware training (QAT)** simulates quantization during forward pass: weights fake-quantized (rounded to low precision, cast back to float for gradient computation). Model learns to produce weights landing cleanly on quantization grid, reducing rounding errors plaguing post-training methods.

Downside: QAT requires training/fine-tuning model = expensive. For most practitioners, PTQ methods (GPTQ, AWQ) good enough. QAT worth it when pushing extreme compression (2-bit) or when every perplexity fraction matters.

Recent work: EfficientQAT (2024) made this more accessible — 2-bit 70B model on single A100 in ~41 hours, &lt;3% accuracy degradation. On frontier, Microsoft demonstrated **BitNet** — models trained from scratch in 1-bit (ternary: -1, 0, +1) — would fundamentally change hardware requirements for inference. Whether 1-bit models become practical for mainstream use remains uncertain, but direction is fascinating.

## The Fine-Tuning Memory Wall

Solved deployment problem. 7B model quantized to 4-bit fits on single GPU at ~4 GB. But now Client A wants medical Q&A, Client B legal document summarization, Client C customer support in Spanish. Need three separate fine-tuned versions.

Standard fine-tuning updates all 7B parameters. Memory: 84 GB for weights + gradients + optimizer states. More than A100-80GB can hold. Plus storing three full model copies — 42 GB each in FP16 — one per client.

This = motivation for PEFT. Not academic curiosity. Not “nice to have.” Literally cannot do what clients need without it.

## LoRA: The Low-Rank Insight

First reading LoRA paper (Hu et al., 2021), didn’t believe central claim. They argued: when you fine-tune pre-trained model, actual change to each weight matrix lives in *tiny subspace*. Weight matrix might be 4096 × 4096 (~16M numbers), but fine-tuning update has very low **intrinsic rank** — maybe 8 or 16 meaningful dimensions out of 4096.

Build from toy example. Small 4 × 4 weight matrix W. During fine-tuning, update ΔW normally another 4 × 4 matrix — 16 new parameters:

```text
W (frozen base)        ΔW (full update)
┌                 ┐     ┌                 ┐
│ 0.5  0.1 -0.3  0.2│     │ 0.02  0.01 -0.01  0.03│
│-0.1  0.8  0.4 -0.6│     │ 0.04  0.02 -0.02  0.06│
│ 0.3 -0.2  0.7  0.1│     │ 0.01  0.005 -0.005 0.015│
│ 0.6  0.0 -0.5  0.9│     │ 0.03  0.015 -0.015 0.045│
└                 ┘     └                 ┘
```

Look at ΔW. Every row = scaled version of same pattern: [2, 1, -1, 3]. Row 1 = pattern × 0.01, row 2 × 0.02, row 3 × 0.005, row 4 × 0.015. Matrix has **rank 1** — all info captured by one column vector times one row vector:

```text
ΔW = B · A

where B (4×1) = [0.01, 0.02, 0.005, 0.015]ᵀ
and   A (1×4) = [2, 1, -1, 3]

Parameters: 4 + 4 = 8  (instead of 16)
That’s a 2× reduction for our tiny example.
```

For real 4096 × 4096 matrix with rank r = 16:

```text
Full ΔW:   4096 × 4096 = 16,777,216 parameters
LoRA:       4096 × 16 + 16 × 4096 = 131,072 parameters

That’s a 128× reduction.  0.78% of the original.
```

This = LoRA decomposition. Instead of learning full ΔW, learn two small matrices: **A** (down-projection, d→r) and **B** (up-projection, r→d). Product B·A = rank-r approximation of whatever update model needs.

Why this works: **intrinsic dimensionality**. Research shows useful fine-tuning updates live in subspace of perhaps few hundred dimensions, even though parameter space has billions. Like steering ship: millions of parts, but changing course only requires turning rudder. LoRA learns the rudder, not rebuilding hull.

Important: works *because* pre-trained model already good. Rich general representations learned during pre-training. Fine-tuning = small adjustments for specific task. Training from scratch → updates wouldn’t be low-rank. Foundation must be solid before rudder metaphor applies.

## LoRA in Practice: Initialization, Scaling, and Rank

LoRA paper made specific design choices that matter a lot in practice.

**Initialization.** Matrix A initialized with small random Gaussian (Xavier/Kaiming). Matrix B initialized to **all zeros**. At training start, B · A = 0, so model = identical to pre-trained base. No random perturbation at step 0, no sudden behavior change. Training starts from exactly where pre-training left off. Small detail, big difference in training stability.

**The alpha parameter.** LoRA output scaled by α/r before adding to base model output:

```text
output = W·x + (α/r) · B·A·x
```

Ratio α/r controls how aggressively LoRA adapter modifies base model. Common choices: α = r (scaling factor 1) or α = 2r (scaling factor 2, more aggressive). Higher α = faster adaptation but more instability risk. For most tasks, α = 2r solid default.

**Which layers to adapt.** Don’t need LoRA on every weight matrix. Original paper targeted only Q and V projections in attention. In practice, targeting all linear layers (Q, K, V, O in attention + gate, up, down in FFN) gives best results. Overhead still tiny — &lt;1% of total parameters even with all layers adapted.

**Rank selection** burns people. Instinct: crank rank higher “to be safe.” Wrong. Higher rank = more capacity = more overfitting risk, especially on small datasets. Rough guide:

```text
Rank 4–8:    Simple tasks. Style transfer, single-domain classification.
             Good when your task is close to what the model already does.

Rank 16–32:  The sweet spot for most fine-tuning. Instruction following,
             domain adaptation, moderate complexity. Start here.

Rank 64–128: Complex, diverse datasets. When r=32 isn’t enough and you
             have the data to justify the extra capacity.

Rank 256+:   Diminishing returns. At this point, consider whether full
             fine-tuning with DeepSpeed might be simpler.
```

Crucial insight: 1,000 training examples + r=64 on all layers = almost certainly memorize training data. Start with r=16. Increase only when validation loss plateaus and you’ve verified no overfitting.

**Zero inference overhead.** LoRA’s killer feature. After training, compute W\_merged = W + B·A, replace original weight matrix. Merged model has exact same architecture — no extra layers, no branching, no runtime overhead. As if you did full fine-tuning, except with 128× fewer trainable parameters.

Three-client scenario: train three separate LoRA adapters, each ~80 MB (rank 16, all layers, 7B model). Store one base model (14 GB FP16) + three tiny adapter files. Switch clients = swap adapter. Deploy = merge adapter into base and quantize. Three clients, one base, 240 MB adapters total.

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,              # alpha/r = 2
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
# trainable: ~20M (0.31%)  |  total: ~6.7B
```

## QLoRA: Quantized Base, Full-Precision Adapters

LoRA brought trainable parameters from billions to millions. But still problem: need to load *base model* into VRAM in FP16 for forward pass. 7B = 14 GB. 65B = 130 GB. LoRA made optimizer lightweight, but base model still heavy luggage.

QLoRA (Dettmers et al., 2023) bold idea: base model quantized to 4-bit during training, only LoRA adapters run full precision. Intuition seems dangerous — 4-bit base weights should produce garbage gradients for adapters. But most surprising finding: **it barely matters.** QLoRA matches full 16-bit fine-tuning quality on benchmark after benchmark.

Why this works still surprises. Base weights only used to compute forward pass and route gradients to adapter parameters. Apparently 4-bit precision enough for that routing job. Adapter parameters themselves — actually being optimized — stay BF16 where they get clean gradient updates.

QLoRA introduced three innovations that made this work:

**NF4 (4-bit NormalFloat).** Standard INT4 spaces 16 quantization levels evenly. But LLM weights follow roughly Gaussian distribution — most values cluster near zero, sparse outliers in tails. NF4 spaces 16 levels to match bell curve: more levels near zero (where most weights are), fewer in tails. More levels where data is dense = less information lost per bit.

```text
# Conceptual: INT4 vs NF4 level spacing
#
# INT4 (uniform):     |.-|.-|.-|.-|.-|.-|.-|.-|.-|.-|.-|.-|.-|.-|.-|.-|
#                    -8 -7 -6 -5 -4 -3 -2 -1  0  1  2  3  4  5  6  7
#                     Even spacing. Wastes levels in sparse tails.
#
# NF4 (Gaussian):    |.|.-|..-|------|------|..-|.-|.|
#                     Dense near zero        Sparse in tails
#                     Matches where weights actually live.
```

**Double quantization.** Per-group quantization stores one FP16 scale per 128 weights. For 7B model: ~55M scale factors × 2 bytes = ~110 MB overhead. Double quantization quantizes these scale factors *themselves* to 8-bit, cutting overhead roughly in half. Quantizing quantization constants. Small per-parameter savings, meaningful at 7 billion.

**Paged optimizers.** Even with 4-bit base and tiny LoRA adapters, optimizer states can spike beyond GPU memory — especially with gradient accumulation on long sequences. Paged optimizers use CUDA unified memory to transparently move optimizer states to CPU RAM when GPU fills up, bring them back when needed. Virtual memory for GPU.

Memory budget becomes remarkable:

```text
Method                Weights    Gradients  Optimizer   Total
──────────────────────────────────────────────────────────────
Full fine-tune (FP16) 14 GB      14 GB      56 GB       ~84 GB
LoRA (FP16 base)      14 GB      ~0.04 GB   ~0.16 GB    ~14.2 GB
QLoRA (NF4 base)       3.5 GB    ~0.04 GB   ~0.16 GB    ~3.7 GB

# For 65B:
Full fine-tune        130 GB     130 GB     520 GB      ~780 GB
QLoRA                  ~35 GB    ~0.2 GB    ~0.8 GB     ~36 GB  ← one A100!
```

Running scenario: can now fine-tune all three client adapters on single A100, one after another. Each run takes few hours, costs $10–50 in cloud GPU time. That $2,400 weekly bill = distant memory.

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
import torch

# Load the base model in 4-bit NF4
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,        # double quantization
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto",
)
# This 7B model now uses ~3.5 GB of VRAM

# Prepare for LoRA training
from peft import prepare_model_for_kbit_training, get_peft_model
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)  # same config as before

# Train with paged optimizer
training_args = TrainingArguments(
    optim="paged_adamw_8bit",    # paged optimizer for memory safety
    gradient_checkpointing=True,  # trade compute for memory
    bf16=True,
    # ... other standard training args
)
```

**Common mistake:** fine-tuning with QLoRA (4-bit base), merging adapter, then quantizing merged model again to 4-bit for deployment. Double rounding. Instead: reload base in FP16, merge LoRA adapter at full precision, *then* quantize once for deployment. Adapter trained against 4-bit base, but final merge should happen at full precision.

## The Rest of the PEFT Family

LoRA dominates PEFT landscape, but not only option. Four other methods worth knowing — each teaches something about what parts of transformer are malleable.

**Adapters** (Houlsby et al., 2019) = original PEFT method. Insert small bottleneck layers — down-projection, nonlinearity, up-projection — *between* existing transformer layers. Data flows through adapter every forward pass. Unlike LoRA, adapters can’t merge away after training. Add permanent inference latency. Largely superseded.

Adapters = building detour in highway. Cars get there, but extra travel time always. LoRA = widening existing lane — once construction done, traffic flows full speed.

**Prefix tuning** (Li & Liang, 2021) = entirely different idea. Instead of modifying weights, learns “virtual tokens” — continuous key-value pairs prepended to every attention layer. Steers attention without changing model parameters. Works well for generation tasks, but virtual tokens consume context window space — scarce resource in long-context applications.

**Prompt tuning** (Lester et al., 2021) = minimal prefix tuning. Learns soft prompt embeddings prepended at input layer *only*, not every attention layer. Extremely parameter-efficient — sometimes &lt;100K trainable parameters — but less expressive. Sweet spot: many tasks, tiny adapter per task (hundreds of clients, each with 100KB adapter file).

**IA3** (Liu et al., 2022) = more minimal: learns three vectors (not matrices) that rescale key, value, and FFN activations. Even fewer parameters than LoRA. Competitive on some benchmarks, but for complex tasks needing significant behavioral change, lack of capacity shows. IA3 adjusts volume knobs on existing signal; LoRA remixes signal itself.

Practical takeaway: **use LoRA**. Memory bottleneck → use QLoRA. Ecosystem support (HuggingFace PEFT, Axolotl, LLaMA-Factory, Unsloth) overwhelmingly LoRA-focused. Quality near full fine-tuning. Inference overhead zero after merging. Reach for other methods only if LoRA doesn’t satisfy specific constraint — know exactly which constraint.

## Choosing Your Method

Decision tree distilled from expensive mistakes.

Need to **shrink model for inference**: quantize. AWQ 4-bit for GPU serving, GGUF Q4\_K\_M for CPU/laptop. First thing to try, always. Quality loss smaller than most expect.

Need to **customize model behavior**: fine-tune with LoRA (r=16, all linear layers). GPU &lt;24 GB → use QLoRA. Save adapter, merge into base, quantize merged model for deployment.

Need **both** (almost always do): QLoRA fine-tune → merge at FP16 → quantize for deployment. Pipeline most production LLM teams actually use.

```text
# The standard production pipeline:
#
# 1. Download pre-trained base model
# 2. QLoRA fine-tune on your data (r=16, NF4, all linear layers)
#    Cost: $10-50 for 7B, few hours on a single GPU
# 3. Merge LoRA adapter into base model at FP16
#    merged = model.merge_and_unload()
# 4. Quantize merged model for deployment
#    AWQ 4-bit for GPU serving (via vLLM)
#    GGUF Q4_K_M for CPU serving (via Ollama)
# 5. Serve and monitor quality
```

Running scenario final architecture: one base LLaMA-2-7B. Three QLoRA-trained adapters (medical, legal, support), each ~80 MB. Deployment: each client gets base merged with their adapter, quantized AWQ 4-bit (~4 GB), served through vLLM on single GPU. Total: ~12 GB + 240 MB adapters, served from single $1/hour cloud GPU. Compare to starting point: three full FP16 models at 42 GB each, three expensive GPU instances.

Power of this stuff. Not theoretical. Not premature optimization. Difference between product that ships and one that stays on whiteboard.

## Recall
1. Why does full fine-tuning of a 7B model need about 84 GB of memory?
2. Quantize the weights [0.23, -0.71, 0.02, 1.05] to INT4 with symmetric quantization. What is the scale and what are the integers?
3. Why is per-group quantization with groups of 128 better than per-tensor quantization, and what does it cost?
4. How do GPTQ and AWQ differ in how they limit rounding damage?
5. What trick does SmoothQuant use so both weights and activations can go to INT8?
6. Why is LoRA's matrix B initialized to zeros, and why does LoRA add zero inference overhead?
7. What three innovations made QLoRA work?
8. What is the common double-rounding mistake with QLoRA, and what should you do instead?

<details><summary>Answers</summary>

1. Weights 14 GB (FP16) + gradients 14 GB (FP16) + optimizer 56 GB (FP32 master copy and two FP32 Adam moments, 8 bytes per parameter) is about 84 GB, before activations.
2. Scale = 1.05 / 7 = 0.15. Divide and round: [2, -5, 0, 7]. Dequantized it becomes [0.30, -0.75, 0.00, 1.05].
3. Each group of 128 values gets its own scale, so one outlier cannot stretch the grid for millions of values. The cost is one FP16 scale per 128 INT4 values, about 0.8 extra bits, so 4.0 bits becomes about 4.8 effective bits.
4. GPTQ rounds a weight and then adjusts the remaining unquantized weights to compensate, using the Hessian from a small calibration set. AWQ finds the about 1% salient channels from activations and scales those weights up before quantizing (and activations down), so they get finer resolution.
5. It divides each activation channel by a smoothing factor s and multiplies the matching weight column by s: (X / s) · (W · s) = X · W. Activation outliers move into the weights, so both quantize cleanly (W8A8).
6. With B = 0, B·A = 0 at step 0, so the model starts identical to the pre-trained base and training is stable. After training you merge W_merged = W + B·A, so the architecture is unchanged and there is no extra runtime cost.
7. NF4 (4-bit NormalFloat levels shaped to the bell curve of weights), double quantization (quantizing the per-group scale factors to 8-bit), and paged optimizers (moving optimizer states to CPU RAM when GPU memory fills).
8. Merging the adapter into the 4-bit base and quantizing again causes double rounding. Instead reload the base in FP16, merge the adapter at full precision, then quantize once for deployment.

</details>

## Related on BackpropBytes
- [Lineage: training precision formats](../learn/27-lineage-training-precision-formats.html)
- [053 — Half-Precision Formats — Range, Mantissa, and Error](../topics/053-half-precision-formats-range-mantissa-and-error.html)
- [128 — FP8 E4M3/E5M2 & MXFP8 (2022–) — per-tensor/block scaling, Hopper/Blackwell pretraining](../topics/128-fp8-e4m3-e5m2-mxfp8.html)
- [129 — NVFP4 (2025) — 4-bit block-scaled pretraining matching BF16 at 12B/10T tokens](../topics/129-nvfp4-4-bit-block-scaled-pretraining.html)
- [vLLM V1 Engine and Model Runner V2 — Deep-Dive Report](../topics/vllm-understand.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
