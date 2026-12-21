# 124 — Training loop stability

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Training-loop stability under mixed precision: FP16 has a narrow dynamic range — values above 65504 overflow to infinity and values below 6e-8 underflow to zero. Overflow to Inf or NaN corrupts every subsequent step irreversibly, while FP16's reduced precision only adds noise to each gradient. A 16-bit float covers [-65504, 65504], an 8-bit exponent for BF16 gives the same range as FP32, and the 5-bit exponent of FP16 is the source of the range problem. The AMP recipe: convert the model to FP16 compute, keep FP32 master weights, use loss scaling to shift gradients into FP16's representable range and avoid underflow. Gradient updates are tolerable to precision loss; loss of range is not. The gradient updates are very small and will be overwritten to 0 in 16-bit float — so the loss is scaled up before computing the gradient, and then the master weights are updated in FP32. Loss scaling can be dynamic: start with a large S and reduce it if overflow (NaN or Inf gradients) is detected. Use BF16 over FP16 when the model has extreme gradient magnitudes.

<figure class="dg">
<svg viewBox="0 0 460 206" role="img" aria-label="Range on a log scale. FP32 and BF16 cover about 1.2e-38 to 3.4e38. FP16 covers only about 6e-8 to 65504; below that values become 0, above it they become inf."><title>Range on a log scale. FP32 and BF16 cover about 1.2e-38 to 3.4e38. FP16 covers only about 6e-8 to 65504; below that values become 0, above it they become inf.</title><desc>BF16 keeps FP32's huge range; FP16's range is a thin slice, so large values overflow and tiny gradients underflow.</desc>
<text class="h" x="20" y="22">Range on a log scale</text>
<rect class="bxo" x="40" y="40" width="383" height="28" rx="4"/><text class="s" x="231" y="59" text-anchor="middle">FP32 and BF16: 1.2e-38 … 3.4e38</text>
<rect class="bxa" x="194" y="98" width="60" height="28" rx="4"/><text class="s" x="224" y="117" text-anchor="middle">FP16</text>
<text class="s" x="188" y="92" text-anchor="end">6e-8</text><text class="s" x="260" y="92">65504</text>
<text class="s wa" x="188" y="117" text-anchor="end">below → 0</text><text class="s wa" x="260" y="117">above → inf</text>
<path class="ln" d="M30,150 H430 M30,145 V155 M130,145 V155 M230,145 V155 M330,145 V155 M430,145 V155"/>
<text class="s m" x="30" y="170" text-anchor="middle">1e-40</text><text class="s m" x="130" y="170" text-anchor="middle">1e-20</text><text class="s m" x="230" y="170" text-anchor="middle">1</text><text class="s m" x="330" y="170" text-anchor="middle">1e20</text><text class="s m" x="430" y="170" text-anchor="middle">1e40</text>
<text class="s m" x="20" y="196">as drawn: FP16 spans 12 powers of ten, BF16 76</text>
</svg>
<figcaption>BF16 keeps FP32's huge range; FP16's range is a thin slice, so large values overflow and tiny gradients underflow.</figcaption>
</figure>

## Deep reads

### Source 1: PyTorch — What Every User Should Know About Mixed Precision Training
**URL:** https://pytorch.org/blog/what-every-user-should-know-about-mixed-precision-training-in-pytorch
**Author:** PyTorch
- "Mixed precision training techniques – the use of the lower precision float16 or bfloat16 data types alongside the float32 data type – are broadly applicable and effective."
- "Efficient training of modern neural networks often relies on using lower precision data types. Peak float16 matrix multiplication and convolution performance is 16x faster than peak float32 performance on A100 GPUs."
- "The key point about BFloat16 is that it has the same dynamic range as FP32 but less precision."
- "Using a module like torch.amp ... Figure 4 shows an example of applying AMP with grad scaling to a network."
- "The problem is that the gradient updates are very small and will be overwritten to 0 in 16 bit float. We are going to use a very sophisticated solution — scaling."

### Source 2: NVIDIA — Train With Mixed Precision
**URL:** https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html
**Author:** NVIDIA
- "The float16 data type has a narrow dynamic range compared to float32. This means values above 65504 will overflow to infinity and values below 6.0 × 10^-8 will underflow to zero."
- "x = tf.constant(256, dtype='float16'); (x**2).numpy() # Overflow ... x = tf.constant(1e-5, dtype='float16'); (x**2).numpy() # Underflow"
- "Using mixed precision training requires three steps: 1. Converting the model to use the float16 data type where possible. 2. Keeping float32 master weights to accumulate per-iteration weight updates. 3. Using loss scaling to preserve small gradient values."
- "Loss scaling is a technique to prevent this underflow."

### Source 3: Brenndoerfer — Mixed Precision Training: FP16, BF16, and Loss Scaling
**URL:** https://mbrenndoerfer.com/writing/mixed-precision-training-fp16-bf16-loss-scaling
**Author:** Marcel Brenndoerfer
- "The answer to the floating point stability question is that range, not precision, is the most critical property. FP16 has 5 bits of mantissa, FP32 has 23. Any gradient that overflows FP16's range becomes Inf or NaN. The entire training step is then corrupted. The problem is compounded for deep networks: a loss that is 100x too small will underflow to 0. There's no recovery."
- "The 8-bit exponent gives BF16 the same numerical range as FP32: values from approximately ±3.4e38. Overflow is essentially impossible in BF16 during normal training, because any gradient that would overflow FP32 would overflow BF16 as well, and training in FP32 would also be broken."
- "Dynamic loss scaling involves starting with a large S and reducing it if overflow (NaN or Inf gradients) is detected during training, while potentially increasing it if gradients remain stable for a period."
- "The overall rule is to use BF16 over FP16 when the model has extreme gradient magnitudes."

<figure class="dg">
<svg viewBox="0 0 480 410" role="img" aria-label="One AMP step with dynamic loss scaling: FP32 master weights are copied to FP16, forward in FP16 gives the loss, the loss is multiplied by S, backward in FP16 gives gradients times S. If any gradient is inf or NaN, skip the step and lower S. Otherwise divide by S and update the FP32 master weights."><title>One AMP step with dynamic loss scaling: FP32 master weights are copied to FP16, forward in FP16 gives the loss, the loss is multiplied by S, backward in FP16 gives gradients times S. If any gradient is inf or NaN, skip the step and lower S. Otherwise divide by S and update the FP32 master weights.</title><desc>Gradients are computed with the loss multiplied by S; an overflow throws the step away and lowers S, otherwise the gradients are divided by S and applied to the FP32 weights.</desc>
<defs><marker id="d131a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d131b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d131c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="120" y="20" width="220" height="32" rx="5"/><text class="s" x="230" y="41" text-anchor="middle">FP32 master weights</text>
<path class="ln" d="M230,52 V70" marker-end="url(#d131a)"/>
<rect class="bx" x="120" y="72" width="220" height="32" rx="5"/><text class="s" x="230" y="93" text-anchor="middle">copy to FP16</text>
<path class="ln" d="M230,104 V122" marker-end="url(#d131a)"/>
<rect class="bx" x="120" y="124" width="220" height="32" rx="5"/><text class="s" x="230" y="145" text-anchor="middle">forward in FP16 → loss</text>
<path class="ln" d="M230,156 V174" marker-end="url(#d131a)"/>
<rect class="bxa" x="120" y="176" width="220" height="32" rx="5"/><text class="s" x="230" y="197" text-anchor="middle">loss × S</text>
<path class="ln" d="M230,208 V226" marker-end="url(#d131a)"/>
<rect class="bx" x="120" y="228" width="220" height="32" rx="5"/><text class="s" x="230" y="249" text-anchor="middle">backward in FP16: grads × S</text>
<path class="ln" d="M230,260 V278" marker-end="url(#d131a)"/>
<rect class="bx" x="120" y="280" width="220" height="32" rx="5"/><text class="s" x="230" y="301" text-anchor="middle">any inf or NaN?</text>
<path class="lw" d="M340,296 H358" marker-end="url(#d131b)"/><text class="s wa" x="349" y="274" text-anchor="middle">yes</text>
<rect class="bxw" x="360" y="280" width="110" height="32" rx="5"/><text class="s" x="415" y="301" text-anchor="middle">skip, lower S</text>
<path class="lw dash" d="M415,280 V36 H342" marker-end="url(#d131b)"/>
<path class="lo" d="M230,312 V330" marker-end="url(#d131c)"/><text class="s ok" x="238" y="326">no</text>
<rect class="bxo" x="120" y="332" width="220" height="32" rx="5"/><text class="s" x="230" y="353" text-anchor="middle">grads ÷ S, update in FP32</text>
<path class="lo dash" d="M120,348 H60 V36 H118" marker-end="url(#d131c)"/>
<text class="s m" x="20" y="390">many steps with no overflow → raise S</text>
</svg>
<figcaption>Gradients are computed with the loss multiplied by S; an overflow throws the step away and lowers S, otherwise the gradients are divided by S and applied to the FP32 weights.</figcaption>
</figure>

## The single fact

**Range beats precision**: an overflowing FP16 gradient becomes Inf or NaN and corrupts every subsequent step, so the AMP recipe is FP16 compute + FP32 master weights + loss scaling, and BF16 wins when gradients are extreme.

## Source list

1. `pytorch-amp.md` — mixed precision basics, amp, grad scaling, FP16/BF16 range
2. `nvidia-amp.md` — FP16 range limits, AMP three steps, loss scaling
3. `brenndoerfer-mixed.md` — range vs precision for training stability, dynamic loss scaling, BF16 safety
