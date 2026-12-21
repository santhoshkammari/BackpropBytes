# Efficient LLMs — Quantization & PEFT

*Section 7*

## Idea
Big models do not fit on one GPU. Quantization stores weights in fewer bits so the model gets small. PEFT (mainly LoRA and QLoRA) trains less than 1% of parameters so you can customize the model cheaply.

## Picture
```mermaid
flowchart LR
    accTitle: Efficient LLMs — Quantization & PEFT
    accDescr: Flowchart: Pre-trained base model FP16, 14 GB; QLoRA fine-tune NF4 base + LoRA r=16; Small adapter about 80 MB; Merge adapter into base at FP16; Where to serve?; AWQ 4-bit served ...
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

# For a 70B model:  840 GB.  That’s eleven A100-80GB GPUs,
# and we haven’t even counted activations yet.
```

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Full fine-tuning of a 7B model needs 14 GB weights, 14 GB gradients and 56 GB optimizer state, 84 GB in all, more than the 24 GB of an RTX 4090 and the 80 GB of an A100."><title>Full fine-tuning of a 7B model needs 14 GB weights, 14 GB gradients and 56 GB optimizer state, 84 GB in all, more than the 24 GB of an RTX 4090 and the 80 GB of an A100.</title><desc>The optimizer state, not the weights, is most of the bill; even one A100 cannot hold the 84 GB.</desc>
<text class="h" x="14" y="22">Full fine-tune, 7B model (GB)</text>
<rect class="bx" x="14" y="60" width="70" height="36"/>
<rect class="bx" x="84" y="60" width="70" height="36"/>
<rect class="bxw" x="154" y="60" width="280" height="36"/>
<text class="s" x="440" y="83">84</text>
<path class="lo dash" d="M134,50 V104"/><text class="s ok" x="134" y="44" text-anchor="middle">RTX 4090: 24</text>
<path class="lw dash" d="M414,50 V104"/><text class="s wa" x="414" y="44" text-anchor="middle">A100: 80</text>
<text class="s" x="49" y="124" text-anchor="middle">weights</text><text class="s m" x="49" y="140" text-anchor="middle">14</text>
<text class="s" x="119" y="124" text-anchor="middle">grads</text><text class="s m" x="119" y="140" text-anchor="middle">14</text>
<text class="s" x="294" y="124" text-anchor="middle">Adam optimizer state</text><text class="s m" x="294" y="140" text-anchor="middle">56 (FP32 master + 2 moments)</text>
<text class="s wa" x="14" y="176">70B: 840 GB = eleven A100s,</text>
<text class="s wa" x="14" y="194">before any activations</text>
</svg>
<figcaption>The optimizer state, not the weights, is most of the bill; even one A100 cannot hold the 84 GB.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Four FP16 weights snap to the nearest point of a 16-step INT4 grid with step 0.15: 0.23 to 2, minus 0.71 to minus 5, 0.02 to 0, 1.05 to 7."><title>Four FP16 weights snap to the nearest point of a 16-step INT4 grid with step 0.15: 0.23 to 2, minus 0.71 to minus 5, 0.02 to 0, 1.05 to 7.</title><desc>Each weight is divided by the scale and snaps to the nearest of 16 integer slots; the small gaps are the rounding error.</desc>
<defs><marker id="b1207ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="22">scale = 1.05 / 7 = 0.15 per step</text>
<text class="s m" x="14" y="50">FP16 weights</text>
<circle class="fa" cx="296.9" cy="92" r="5"/><text class="s ac" x="296.9" y="78" text-anchor="middle">0.23</text><path class="la" d="M296.9,98 L310,132" marker-end="url(#b1207ba)"/><circle class="fo" cx="310" cy="140" r="4"/><circle class="fa" cx="121.5" cy="92" r="5"/><text class="s ac" x="121.5" y="78" text-anchor="middle">−0.71</text><path class="la" d="M121.5,98 L114,132" marker-end="url(#b1207ba)"/><circle class="fo" cx="114" cy="140" r="4"/><circle class="fa" cx="257.7" cy="92" r="5"/><text class="s ac" x="257.7" y="78" text-anchor="middle">0.02</text><path class="la" d="M257.7,98 L254,132" marker-end="url(#b1207ba)"/><circle class="fo" cx="254" cy="140" r="4"/><circle class="fa" cx="450.0" cy="92" r="5"/><text class="s ac" x="450.0" y="78" text-anchor="middle">1.05</text><path class="la" d="M450.0,98 L450,132" marker-end="url(#b1207ba)"/><circle class="fo" cx="450" cy="140" r="4"/>
<path class="ln" d="M30,140 H450"/>
<path class="ln" d="M30,134 V146"/><path class="ln" d="M58,134 V146"/><path class="ln" d="M86,134 V146"/><path class="ln" d="M114,134 V146"/><path class="ln" d="M142,134 V146"/><path class="ln" d="M170,134 V146"/><path class="ln" d="M198,134 V146"/><path class="ln" d="M226,134 V146"/><path class="ln" d="M254,134 V146"/><path class="ln" d="M282,134 V146"/><path class="ln" d="M310,134 V146"/><path class="ln" d="M338,134 V146"/><path class="ln" d="M366,134 V146"/><path class="ln" d="M394,134 V146"/><path class="ln" d="M422,134 V146"/><path class="ln" d="M450,134 V146"/>
<text class="s m" x="30" y="164" text-anchor="middle">−8</text><text class="s m" x="58" y="164" text-anchor="middle">−7</text><text class="s m" x="86" y="164" text-anchor="middle">−6</text><text class="s m" x="114" y="164" text-anchor="middle">−5</text><text class="s m" x="142" y="164" text-anchor="middle">−4</text><text class="s m" x="170" y="164" text-anchor="middle">−3</text><text class="s m" x="198" y="164" text-anchor="middle">−2</text><text class="s m" x="226" y="164" text-anchor="middle">−1</text><text class="s m" x="254" y="164" text-anchor="middle">0</text><text class="s m" x="282" y="164" text-anchor="middle">1</text><text class="s m" x="310" y="164" text-anchor="middle">2</text><text class="s m" x="338" y="164" text-anchor="middle">3</text><text class="s m" x="366" y="164" text-anchor="middle">4</text><text class="s m" x="394" y="164" text-anchor="middle">5</text><text class="s m" x="422" y="164" text-anchor="middle">6</text><text class="s m" x="450" y="164" text-anchor="middle">7</text>
<text class="s m" x="30" y="182" text-anchor="middle">−1.2</text><text class="s m" x="450" y="182" text-anchor="middle">1.05</text>
<text class="s" x="14" y="210">back ×0.15: 0.30, −0.75, 0.00, 1.05</text>
<text class="s wa" x="14" y="230">error:     +0.07, −0.04, −0.02, 0.00</text>
<text class="s ok" x="14" y="248">16 slots, 4 bits each: 4× less memory</text>
</svg>
<figcaption>Each weight is divided by the scale and snaps to the nearest of 16 integer slots; the small gaps are the rounding error.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Values after ReLU are all zero or more. Symmetric quantization spans minus max to plus max, so the 8 negative slots stay empty. Asymmetric quantization spans min to max with a zero point, so all 16 slots cover real data."><title>Values after ReLU are all zero or more. Symmetric quantization spans minus max to plus max, so the 8 negative slots stay empty. Asymmetric quantization spans min to max with a zero point, so all 16 slots cover real data.</title><desc>For data that is never negative, the extra zero_point lets every slot of the grid do useful work.</desc>
<text class="h" x="14" y="22">symmetric: [−max, +max]</text>
<rect class="bxw" x="40" y="54" width="200" height="12"/>
<rect class="bxo" x="240" y="54" width="200" height="12"/>
<path class="ln" d="M40,60 H440"/>
<path class="ln" d="M40.0,53 V67"/><path class="ln" d="M66.7,53 V67"/><path class="ln" d="M93.3,53 V67"/><path class="ln" d="M120.0,53 V67"/><path class="ln" d="M146.7,53 V67"/><path class="ln" d="M173.3,53 V67"/><path class="ln" d="M200.0,53 V67"/><path class="ln" d="M226.7,53 V67"/><path class="ln" d="M253.3,53 V67"/><path class="ln" d="M280.0,53 V67"/><path class="ln" d="M306.7,53 V67"/><path class="ln" d="M333.3,53 V67"/><path class="ln" d="M360.0,53 V67"/><path class="ln" d="M386.7,53 V67"/><path class="ln" d="M413.3,53 V67"/><path class="ln" d="M440.0,53 V67"/>
<text class="s m" x="40" y="86" text-anchor="middle">−max</text><text class="s m" x="240" y="86" text-anchor="middle">0</text><text class="s m" x="440" y="86" text-anchor="middle">+max</text>
<text class="s wa" x="140" y="106" text-anchor="middle">8 slots never used</text>
<text class="s ok" x="340" y="106" text-anchor="middle">8 slots for data</text>
<line class="gr" x1="14" y1="122" x2="466" y2="122"/>
<text class="h" x="14" y="148">asymmetric: [min, max]</text>
<rect class="bxo" x="40" y="174" width="400" height="12"/>
<path class="ln" d="M40,180 H440"/>
<path class="ln" d="M40.0,173 V187"/><path class="ln" d="M66.7,173 V187"/><path class="ln" d="M93.3,173 V187"/><path class="ln" d="M120.0,173 V187"/><path class="ln" d="M146.7,173 V187"/><path class="ln" d="M173.3,173 V187"/><path class="ln" d="M200.0,173 V187"/><path class="ln" d="M226.7,173 V187"/><path class="ln" d="M253.3,173 V187"/><path class="ln" d="M280.0,173 V187"/><path class="ln" d="M306.7,173 V187"/><path class="ln" d="M333.3,173 V187"/><path class="ln" d="M360.0,173 V187"/><path class="ln" d="M386.7,173 V187"/><path class="ln" d="M413.3,173 V187"/><path class="ln" d="M440.0,173 V187"/>
<path class="la" d="M40,168 V192"/>
<text class="s ac" x="40" y="206" text-anchor="middle">zero_point</text><text class="s m" x="440" y="206" text-anchor="middle">max</text>
<text class="s ok" x="240" y="228" text-anchor="middle">all 16 slots cover the data (≥ 0 after ReLU)</text>
</svg>
<figcaption>For data that is never negative, the extra zero_point lets every slot of the grid do useful work.</figcaption>
</figure>

In practice, LLM weight quantization almost always uses symmetric. Weights well-behaved enough that centered range works, saves overhead of storing zero-point per group. Activation quantization sometimes benefits from asymmetric, especially after ReLU-style nonlinearities.

## Granularity: How Many Numbers Share a Ruler

Subtlety that breaks things: scale factor in our example was computed from entire set of four weights. Real model: single weight matrix might be 4096 × 4096 = 16 million values. One scale factor for all 16M values + single outlier 10× larger than rest = quantization grid stretched so wide that most values crush into few bins near zero.

Like using one ruler to measure both skyscraper and matchbox. Tick marks so far apart you can’t tell 2-inch matchbox from 3-inch one.

This = **per-tensor quantization**, worst option. One scale factor for millions of values. One outlier ruins everything.

**Per-channel quantization** better: each row gets own scale factor. Own ruler per row, so outlier in row 37 doesn’t affect row 4,000. Helps a lot.

**Per-group quantization** goes further: chop each row into groups of 128 consecutive values, each group gets own scale factor. 128 values sharing ruler = fine-grained enough for local weight distribution variations. Cost: one FP16 scale per 128 INT4 values — ~0.125 bits overhead per parameter. Theoretical 4.0 bits becomes ~4.125 effective bits.

Group-128 = industry standard for 4-bit LLM quantization. No clean theoretical explanation for why 128 is magic number, but empirically hits sweet spot between quality and overhead. Every major method — GPTQ, AWQ, GGUF k-quant — defaults to it.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Three grids show one weight matrix with one outlier. Per-tensor: one scale, every value shares the outlier's stretched scale. Per-channel: one scale per row, only the outlier's row suffers. Per-group: one scale per 128 values, only the outlier's group suffers."><title>Three grids show one weight matrix with one outlier. Per-tensor: one scale, every value shares the outlier's stretched scale. Per-channel: one scale per row, only the outlier's row suffers. Per-group: one scale per 128 values, only the outlier's group suffers.</title><desc>The smaller the group that shares one scale, the fewer values a single outlier can ruin.</desc>
<text class="h" x="80" y="30" text-anchor="middle">per-tensor</text>
<text class="h" x="240" y="30" text-anchor="middle">per-channel</text>
<text class="h" x="400" y="30" text-anchor="middle">per-group</text>
<rect class="bxw" x="24" y="46" width="112" height="112"/><path class="gr" d="M38,46 V158 M52,46 V158 M66,46 V158 M80,46 V158 M94,46 V158 M108,46 V158 M122,46 V158 M24,60 H136 M24,74 H136 M24,88 H136 M24,102 H136 M24,116 H136 M24,130 H136 M24,144 H136"/><rect class="fw" x="96" y="76" width="10" height="10"/>
<rect class="bx" x="184" y="46" width="112" height="112"/><rect class="bxw" x="184" y="74" width="112" height="14"/><path class="gr" d="M198,46 V158 M212,46 V158 M226,46 V158 M240,46 V158 M254,46 V158 M268,46 V158 M282,46 V158 M184,60 H296 M184,74 H296 M184,88 H296 M184,102 H296 M184,116 H296 M184,130 H296 M184,144 H296"/><path class="ln" d="M184,60 H296 M184,74 H296 M184,88 H296 M184,102 H296 M184,116 H296 M184,130 H296 M184,144 H296"/><rect class="fw" x="256" y="76" width="10" height="10"/>
<rect class="bx" x="344" y="46" width="112" height="112"/><rect class="bxw" x="400" y="74" width="56" height="14"/><path class="gr" d="M358,46 V158 M372,46 V158 M386,46 V158 M400,46 V158 M414,46 V158 M428,46 V158 M442,46 V158 M344,60 H456 M344,74 H456 M344,88 H456 M344,102 H456 M344,116 H456 M344,130 H456 M344,144 H456"/><path class="ln" d="M344,60 H456 M344,74 H456 M344,88 H456 M344,102 H456 M344,116 H456 M344,130 H456 M344,144 H456 M400,46 V158"/><rect class="fw" x="416" y="76" width="10" height="10"/>
<text class="s" x="80" y="180" text-anchor="middle">1 scale total</text>
<text class="s" x="240" y="180" text-anchor="middle">1 scale per row</text>
<text class="s" x="400" y="180" text-anchor="middle">1 per 128 values</text>
<text class="s wa" x="80" y="200" text-anchor="middle">outlier hurts all</text>
<text class="s wa" x="240" y="200" text-anchor="middle">hurts 1 row</text>
<text class="s ok" x="400" y="200" text-anchor="middle">hurts 1 group</text>
<rect class="fw" x="14" y="222" width="10" height="10"/><text class="s m" x="30" y="232">outlier; shaded = values that share its scale</text>
<text class="s m" x="14" y="252">thick lines = scale borders</text>
</svg>
<figcaption>The smaller the group that shares one scale, the fewer values a single outlier can ruin.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Before smoothing, one activation channel is about 100 times larger than the rest while weights are even. After dividing X by s and multiplying W by s, both activations and weights have moderate, even ranges."><title>Before smoothing, one activation channel is about 100 times larger than the rest while weights are even. After dividing X by s and multiplying W by s, both activations and weights have moderate, even ranges.</title><desc>Smoothing moves the outlier's size from the activations into the matching weight column, so both quantize cleanly (bar heights are a sketch).</desc>
<text class="h" x="120" y="22" text-anchor="middle">before</text>
<text class="h" x="360" y="22" text-anchor="middle">after</text>
<line class="gr" x1="240" y1="10" x2="240" y2="236"/>
<text class="s m" x="24" y="44">max |X| per channel</text>
<rect class="bx" x="24" y="118" width="16" height="12"/><rect class="bx" x="48" y="120" width="16" height="10"/><rect class="bx" x="72" y="116" width="16" height="14"/><rect class="bxw" x="96" y="56" width="16" height="74"/><rect class="bx" x="120" y="119" width="16" height="11"/><rect class="bx" x="144" y="117" width="16" height="13"/><rect class="bx" x="168" y="121" width="16" height="9"/><rect class="bx" x="192" y="118" width="16" height="12"/>
<text class="s wa" x="128" y="62">~100×</text>
<path class="ln" d="M20,130 H220"/>
<text class="s m" x="24" y="152">max |W| per channel</text>
<rect class="bx" x="24" y="210" width="16" height="20"/><rect class="bx" x="48" y="208" width="16" height="22"/><rect class="bx" x="72" y="212" width="16" height="18"/><rect class="bx" x="96" y="209" width="16" height="21"/><rect class="bx" x="120" y="211" width="16" height="19"/><rect class="bx" x="144" y="207" width="16" height="23"/><rect class="bx" x="168" y="210" width="16" height="20"/><rect class="bx" x="192" y="208" width="16" height="22"/>
<path class="ln" d="M20,230 H220"/>
<text class="s m" x="264" y="44">X / s</text>
<rect class="bxo" x="264" y="116" width="16" height="14"/><rect class="bxo" x="288" y="117" width="16" height="13"/><rect class="bxo" x="312" y="115" width="16" height="15"/><rect class="bxo" x="336" y="102" width="16" height="28"/><rect class="bxo" x="360" y="117" width="16" height="13"/><rect class="bxo" x="384" y="115" width="16" height="15"/><rect class="bxo" x="408" y="118" width="16" height="12"/><rect class="bxo" x="432" y="116" width="16" height="14"/>
<path class="ln" d="M260,130 H460"/>
<text class="s m" x="264" y="152">W · s</text>
<rect class="bxo" x="264" y="210" width="16" height="20"/><rect class="bxo" x="288" y="208" width="16" height="22"/><rect class="bxo" x="312" y="212" width="16" height="18"/><rect class="bxa" x="336" y="190" width="16" height="40"/><rect class="bxo" x="360" y="211" width="16" height="19"/><rect class="bxo" x="384" y="207" width="16" height="23"/><rect class="bxo" x="408" y="210" width="16" height="20"/><rect class="bxo" x="432" y="208" width="16" height="22"/>
<path class="ln" d="M260,230 H460"/>
<text class="s" x="240" y="258" text-anchor="middle">(X / s)·(W·s) = X·W, and both now fit INT8</text>
</svg>
<figcaption>Smoothing moves the outlier's size from the activations into the matching weight column, so both quantize cleanly (bar heights are a sketch).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 345" role="img" aria-label="LoRA layer. Input x of 4096 dims goes through the frozen 4096 by 4096 weight W and, in parallel, through A of size 16 by 4096 and B of size 4096 by 16, scaled by alpha over r. The two results are added."><title>LoRA layer. Input x of 4096 dims goes through the frozen 4096 by 4096 weight W and, in parallel, through A of size 16 by 4096 and B of size 4096 by 16, scaled by alpha over r. The two results are added.</title><desc>Only the thin A and B matrices train; the big W stays frozen, and B·A adds a rank-16 update.</desc>
<defs><marker id="b1207fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1207fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="180" y="14" width="120" height="30" rx="5"/><text class="s" x="240" y="34" text-anchor="middle">x  (4096)</text>
<path class="ln" d="M220,44 L132,78" marker-end="url(#b1207fa)"/>
<path class="la" d="M262,44 L330,78" marker-end="url(#b1207fb)"/>
<rect class="bx" x="40" y="80" width="140" height="140"/>
<text class="l" x="110" y="134" text-anchor="middle">W</text>
<text class="s" x="110" y="156" text-anchor="middle">4096 × 4096</text>
<text class="s m" x="110" y="174" text-anchor="middle">frozen</text>
<rect class="bxa" x="270" y="80" width="140" height="18"/>
<text class="s ac" x="418" y="94">A</text>
<text class="s" x="324" y="116" text-anchor="end">16 × 4096</text><text class="s m" x="324" y="132" text-anchor="end">down to r</text>
<path class="la" d="M339,98 V128" marker-end="url(#b1207fb)"/>
<rect class="bxa" x="330" y="130" width="18" height="90"/>
<text class="s ac" x="356" y="150">B</text>
<text class="s" x="356" y="168">4096 × 16</text>
<text class="s m" x="356" y="186">up to d</text>
<text class="s m" x="356" y="204">starts at 0</text>
<path class="ln" d="M110,220 L229,254" marker-end="url(#b1207fa)"/>
<path class="la" d="M339,220 L251,254" marker-end="url(#b1207fb)"/>
<text class="s ac" x="306" y="254">× α/r</text>
<circle class="bx" cx="240" cy="262" r="12"/><text x="240" y="267" text-anchor="middle">+</text>
<path class="ln" d="M240,274 V284" marker-end="url(#b1207fa)"/>
<text class="s" x="240" y="300" text-anchor="middle">h = W·x + (α/r)·B·A·x</text>
<text class="s wa" x="14" y="322">full ΔW: 16,777,216 params</text>
<text class="s ok" x="14" y="340">LoRA r = 16: 131,072 params (0.78%)</text>
</svg>
<figcaption>Only the thin A and B matrices train; the big W stays frozen, and B·A adds a rank-16 update.</figcaption>
</figure>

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
# trainable: ~40M (0.59%)  |  total: ~6.7B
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

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Weights follow a bell curve around zero. INT4 puts its 16 levels at even steps across the range. NF4 puts its 16 levels close together near zero and far apart in the tails."><title>Weights follow a bell curve around zero. INT4 puts its 16 levels at even steps across the range. NF4 puts its 16 levels close together near zero and far apart in the tails.</title><desc>Both formats have 16 levels; NF4 spends more of them where most weights actually are.</desc>
<text class="s m" x="14" y="22">how many weights sit at each value</text>
<path class="fm" d="M40.0,110.8 L45.0,110.6 L50.0,110.2 L55.0,109.9 L60.0,109.4 L65.0,108.9 L70.0,108.3 L75.0,107.6 L80.0,106.9 L85.0,106.0 L90.0,105.0 L95.0,103.8 L100.0,102.5 L105.0,101.1 L110.0,99.5 L115.0,97.8 L120.0,95.9 L125.0,93.8 L130.0,91.6 L135.0,89.3 L140.0,86.8 L145.0,84.1 L150.0,81.4 L155.0,78.5 L160.0,75.6 L165.0,72.6 L170.0,69.5 L175.0,66.5 L180.0,63.5 L185.0,60.6 L190.0,57.8 L195.0,55.1 L200.0,52.5 L205.0,50.2 L210.0,48.1 L215.0,46.3 L220.0,44.8 L225.0,43.6 L230.0,42.7 L235.0,42.2 L240.0,42.0 L245.0,42.2 L250.0,42.7 L255.0,43.6 L260.0,44.8 L265.0,46.3 L270.0,48.1 L275.0,50.2 L280.0,52.5 L285.0,55.1 L290.0,57.8 L295.0,60.6 L300.0,63.5 L305.0,66.5 L310.0,69.5 L315.0,72.6 L320.0,75.6 L325.0,78.5 L330.0,81.4 L335.0,84.1 L340.0,86.8 L345.0,89.3 L350.0,91.6 L355.0,93.8 L360.0,95.9 L365.0,97.8 L370.0,99.5 L375.0,101.1 L380.0,102.5 L385.0,103.8 L390.0,105.0 L395.0,106.0 L400.0,106.9 L405.0,107.6 L410.0,108.3 L415.0,108.9 L420.0,109.4 L425.0,109.9 L430.0,110.2 L435.0,110.6 L440.0,110.8 Z" opacity="0.35"/>
<path class="la" d="M40.0,110.8 L45.0,110.6 L50.0,110.2 L55.0,109.9 L60.0,109.4 L65.0,108.9 L70.0,108.3 L75.0,107.6 L80.0,106.9 L85.0,106.0 L90.0,105.0 L95.0,103.8 L100.0,102.5 L105.0,101.1 L110.0,99.5 L115.0,97.8 L120.0,95.9 L125.0,93.8 L130.0,91.6 L135.0,89.3 L140.0,86.8 L145.0,84.1 L150.0,81.4 L155.0,78.5 L160.0,75.6 L165.0,72.6 L170.0,69.5 L175.0,66.5 L180.0,63.5 L185.0,60.6 L190.0,57.8 L195.0,55.1 L200.0,52.5 L205.0,50.2 L210.0,48.1 L215.0,46.3 L220.0,44.8 L225.0,43.6 L230.0,42.7 L235.0,42.2 L240.0,42.0 L245.0,42.2 L250.0,42.7 L255.0,43.6 L260.0,44.8 L265.0,46.3 L270.0,48.1 L275.0,50.2 L280.0,52.5 L285.0,55.1 L290.0,57.8 L295.0,60.6 L300.0,63.5 L305.0,66.5 L310.0,69.5 L315.0,72.6 L320.0,75.6 L325.0,78.5 L330.0,81.4 L335.0,84.1 L340.0,86.8 L345.0,89.3 L350.0,91.6 L355.0,93.8 L360.0,95.9 L365.0,97.8 L370.0,99.5 L375.0,101.1 L380.0,102.5 L385.0,103.8 L390.0,105.0 L395.0,106.0 L400.0,106.9 L405.0,107.6 L410.0,108.3 L415.0,108.9 L420.0,109.4 L425.0,109.9 L430.0,110.2 L435.0,110.6 L440.0,110.8"/>
<path class="ln" d="M40,112 H440"/>
<text class="h" x="14" y="142">INT4: even steps</text>
<path class="lw" d="M40.0,150 V166"/><path class="lw" d="M65.0,150 V166"/><path class="lw" d="M90.0,150 V166"/><path class="lw" d="M115.0,150 V166"/><path class="lw" d="M140.0,150 V166"/><path class="lw" d="M165.0,150 V166"/><path class="lw" d="M190.0,150 V166"/><path class="lw" d="M215.0,150 V166"/><path class="lw" d="M240.0,150 V166"/><path class="lw" d="M265.0,150 V166"/><path class="lw" d="M290.0,150 V166"/><path class="lw" d="M315.0,150 V166"/><path class="lw" d="M340.0,150 V166"/><path class="lw" d="M365.0,150 V166"/><path class="lw" d="M390.0,150 V166"/><path class="lw" d="M415.0,150 V166"/>
<text class="s wa" x="300" y="142">levels wasted in tails</text>
<text class="h" x="14" y="198">NF4: follows the curve</text>
<path class="lo" d="M40.0,206 V222"/><path class="lo" d="M100.8,206 V222"/><path class="lo" d="M135.0,206 V222"/><path class="lo" d="M161.0,206 V222"/><path class="lo" d="M183.1,206 V222"/><path class="lo" d="M203.0,206 V222"/><path class="lo" d="M221.8,206 V222"/><path class="lo" d="M240.0,206 V222"/><path class="lo" d="M255.9,206 V222"/><path class="lo" d="M272.2,206 V222"/><path class="lo" d="M289.2,206 V222"/><path class="lo" d="M307.6,206 V222"/><path class="lo" d="M328.1,206 V222"/><path class="lo" d="M352.5,206 V222"/><path class="lo" d="M384.6,206 V222"/><path class="lo" d="M440.0,206 V222"/>
<text class="s ok" x="300" y="198">dense near zero</text>
<text class="s m" x="40" y="242" text-anchor="middle">−1</text><text class="s m" x="240" y="242" text-anchor="middle">0</text><text class="s m" x="440" y="242" text-anchor="middle">+1</text>
<text class="s m" x="240" y="258" text-anchor="middle">normalized weight value</text>
</svg>
<figcaption>Both formats have 16 levels; NF4 spends more of them where most weights actually are.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Memory to fine-tune a 7B model: full fine-tune about 84 GB, LoRA about 14.2 GB, QLoRA about 3.7 GB, against GPU limits of 24 GB for an RTX 4090 and 80 GB for an A100."><title>Memory to fine-tune a 7B model: full fine-tune about 84 GB, LoRA about 14.2 GB, QLoRA about 3.7 GB, against GPU limits of 24 GB for an RTX 4090 and 80 GB for an A100.</title><desc>LoRA removes almost all gradient and optimizer memory; QLoRA then shrinks the frozen weights to 4-bit.</desc>
<text class="h" x="14" y="22">Fine-tune a 7B model (GB)</text>
<path class="lo dash" d="M201,48 V178"/><text class="s ok" x="201" y="42" text-anchor="middle">24: RTX 4090</text>
<path class="ln dash" d="M414,48 V178"/><text class="s m" x="414" y="42" text-anchor="middle">80: A100</text>
<text x="14" y="76">full FT</text>
<rect class="bx" x="110" y="58" width="53" height="26"/><rect class="bxa" x="163" y="58" width="53" height="26"/><rect class="bxw" x="216" y="58" width="213" height="26"/>
<text class="s wa" x="435" y="76">84</text>
<text x="14" y="120">LoRA</text>
<rect class="bx" x="110" y="102" width="53" height="26"/><rect class="bxw" x="163" y="102" width="2" height="26"/>
<text class="s" x="208" y="120">14.2</text>
<text x="14" y="164">QLoRA</text>
<rect class="bx" x="110" y="146" width="13" height="26"/><rect class="bxw" x="123" y="146" width="2" height="26"/>
<text class="s ok" x="132" y="164">3.7</text>
<rect class="bx" x="14" y="190" width="12" height="12"/><text class="s" x="32" y="201">weights</text>
<rect class="bxa" x="104" y="190" width="12" height="12"/><text class="s" x="122" y="201">grads</text>
<rect class="bxw" x="180" y="190" width="12" height="12"/><text class="s" x="198" y="201">optimizer</text>
<text class="s m" x="14" y="230">65B: ~780 GB full vs ~36 GB QLoRA (one A100)</text>
</svg>
<figcaption>LoRA removes almost all gradient and optimizer memory; QLoRA then shrinks the frozen weights to 4-bit.</figcaption>
</figure>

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
3. Each group of 128 values gets its own scale, so one outlier cannot stretch the grid for millions of values. The cost is one FP16 scale per 128 INT4 values, about 0.125 extra bits, so 4.0 bits becomes about 4.125 effective bits.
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
