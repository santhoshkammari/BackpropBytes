# 126 — FP32 → FP16 mixed precision (2017) — loss scaling needed for FP16's narrow range

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

FP16 solves memory and compute at most of the cost — but it cannot represent the full FP32 range. IEEE half-precision has only 5 exponent bits, so its exponent bias centers the range of normalized values on [-14, 15]: large gradients overflow to inf, small gradients underflow to zero, and the associated Inf/NaN corrupt the weight update irreversibly. The original mixed-precision recipe (Micikevicius et al., arXiv:1710.03740, ICLR 2018) stores all weights, activations and gradients in FP16 while keeping an FP32 master copy of weights that accumulates the optimizer updates. It scales the loss computed in the forward pass before back-propagation, which by the chain rule scales all gradients so they stay inside FP16's representable range, then unscaling them after the backward pass. FP16 arithmetic accumulates partial products into FP32 under the TensorCore path. The failures show up in the paper: the SSD detector diverges on FP16 without loss scaling; bigLSTM diverges after 300K iterations without it; the Mandarin speech model loses 80% accuracy without the FP32 master weights. The reason loss scaling exists remains the same today: FP16's maximum is only 65504 and values below 6 × 10⁻⁸ underflow, and gradients "tend to be dominated by small magnitudes." When the range problem was fixed in BF16 (8-bit exponent = same range as FP32, Google Brain, 2018), loss scaling became optional, but it is compulsory for FP16.

<figure class="dg">
<svg viewBox="0 0 460 190" role="img" aria-label="Bit layout: FP16 has 1 sign bit, 5 exponent bits and 10 mantissa bits, with bias 15 and normal exponents from minus 14 to 15. FP32 has 1 sign bit, 8 exponent bits and 23 mantissa bits, with bias 127 and normal exponents from minus 126 to 127."><title>Bit layout: FP16 has 1 sign bit, 5 exponent bits and 10 mantissa bits, with bias 15 and normal exponents from minus 14 to 15. FP32 has 1 sign bit, 8 exponent bits and 23 mantissa bits, with bias 127 and normal exponents from minus 126 to 127.</title><desc>FP16 keeps 10 of FP32's 23 mantissa bits but only 5 of its 8 exponent bits, and the exponent bits set the range.</desc>
<text class="h" x="20" y="22">Bit layout</text>
<text x="20" y="57">FP16</text>
<rect class="bx" x="72" y="38" width="12" height="28"/>
<rect class="bxa" x="84" y="38" width="60" height="28"/><text class="s" x="114" y="57" text-anchor="middle">5 exp</text>
<rect class="bx" x="144" y="38" width="120" height="28"/><text class="s" x="204" y="57" text-anchor="middle">10 mantissa</text>
<text class="s m" x="72" y="86">bias 15: normal exponents −14 … 15</text>
<text class="s m" x="72" y="104">max 65504; below 6e-8 → 0</text>
<text x="20" y="141">FP32</text>
<rect class="bx" x="72" y="122" width="12" height="28"/>
<rect class="bxa" x="84" y="122" width="96" height="28"/><text class="s" x="132" y="141" text-anchor="middle">8 exp</text>
<rect class="bx" x="180" y="122" width="276" height="28"/><text class="s" x="318" y="141" text-anchor="middle">23 mantissa</text>
<text class="s m" x="72" y="170">bias 127: normal exponents −126 … 127</text>
</svg>
<figcaption>FP16 keeps 10 of FP32's 23 mantissa bits but only 5 of its 8 exponent bits, and the exponent bits set the range.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 460 222" role="img" aria-label="Weight 1.0 plus update 0.0001. In FP16 the next number after 1 is 1.000977, the update lies below the halfway point and rounds away, so the weight stays 1.0. FP32 has 8192 steps in the same span and keeps 1.0001."><title>Weight 1.0 plus update 0.0001. In FP16 the next number after 1 is 1.000977, the update lies below the halfway point and rounds away, so the weight stays 1.0. FP32 has 8192 steps in the same span and keeps 1.0001.</title><desc>Near 1.0, FP16 numbers are 0.000977 apart, so a small update rounds away; FP32 has far finer steps and keeps it.</desc>
<defs><marker id="d132b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Why keep FP32 master weights</text>
<text class="s m" x="20" y="42">weight 1.0 + update 0.0001</text>
<text class="s" x="20" y="70">FP16: next number after 1 is 1.000977</text>
<path class="ln" d="M30,100 H430"/>
<circle class="fa" cx="40" cy="100" r="5"/><circle class="fa" cx="420" cy="100" r="5"/>
<path class="ln dash" d="M230,88 V112"/><text class="s m" x="230" y="84" text-anchor="middle">halfway</text>
<circle class="fw" cx="79" cy="100" r="3.5"/>
<path class="lw" d="M78,106 Q62,120 44,107" marker-end="url(#d132b)"/>
<text class="s" x="40" y="126" text-anchor="middle">1</text><text class="s" x="420" y="126" text-anchor="middle">1.000977</text>
<text class="s wa" x="20" y="146">1.0 + 0.0001 = 1.0: the update is lost</text>
<text class="s" x="20" y="172">FP32: 8192 steps in the same span (fewer drawn)</text>
<path class="gr" d="M40,182 V194 M50,182 V194 M60,182 V194 M70,182 V194 M80,182 V194 M90,182 V194 M100,182 V194 M110,182 V194 M120,182 V194 M130,182 V194 M140,182 V194 M150,182 V194 M160,182 V194 M170,182 V194 M180,182 V194 M190,182 V194 M200,182 V194 M210,182 V194 M220,182 V194 M230,182 V194 M240,182 V194 M250,182 V194 M260,182 V194 M270,182 V194 M280,182 V194 M290,182 V194 M300,182 V194 M310,182 V194 M320,182 V194 M330,182 V194 M340,182 V194 M350,182 V194 M360,182 V194 M370,182 V194 M380,182 V194 M390,182 V194 M400,182 V194 M410,182 V194 M420,182 V194"/>
<path class="ln" d="M30,188 H430"/>
<circle class="fo" cx="79" cy="188" r="4"/>
<text class="s ok" x="20" y="214">1.0 + 0.0001 = 1.0001: the update is kept</text>
</svg>
<figcaption>Near 1.0, FP16 numbers are 0.000977 apart, so a small update rounds away; FP32 has far finer steps and keeps it.</figcaption>
</figure>

## Deep reads

### Source 1: arXiv:1710.03740v3 — Mixed Precision Training (Micikevicius, Narang, Alben, Diamos, Elsen, Garcia, Ginsburg, Houston, Kuchaiev, Venkatesh, Wu)
**URL:** https://arxiv.org/html/1710.03740v3
- "FP16 format has a narrower dynamic range than FP32, we introduce three techniques to prevent model accuracy loss: maintaining a master copy of weights in FP32, loss-scaling that minimizes gradient values becoming zeros, and FP16 arithmetic with accumulation in FP32."
- "FP16 exponent bias centers the range of normalized value exponents to [-14, 15] while gradient values in practice tend to be dominated by small magnitudes... values below 2^-27 in magnitude were irrelevant to the training of this model, but values in the [2^-27, 2^-24) range were important to preserve."
- "This particular network diverges when gradients are not scaled, but scaling them by a factor of 8 is sufficient to match the accuracy achieved with FP32 training. There is no downside to choosing a large scaling factor as long as it does not cause overflow during back-propagation — overflows will result in infinities and NaNs in the weight gradients which will irreversibly damage the weights after an update."
- "In all of these cases we were able to match the top-1 accuracy of baseline FP32 training session using identical hyper-parameters."
- "SSD detector failed to train in FP16 without loss-scaling. By losing small gradient values to zeros... training diverges. Loss-scaling factor of 8 recovers the relevant gradient values and mixed-precision training matches FP32 mAP."

<figure class="dg">
<svg viewBox="0 0 460 214" role="img" aria-label="Log base 2 axis. FP16 turns values below 2 to the minus 24 into 0, has subnormals up to 2 to the minus 14, and normal values up to 65504. Gradients between 2 to the minus 27 and 2 to the minus 24 are lost; times 8 moves them to 2 to the minus 24 to 2 to the minus 21, where FP16 keeps them."><title>Log base 2 axis. FP16 turns values below 2 to the minus 24 into 0, has subnormals up to 2 to the minus 14, and normal values up to 65504. Gradients between 2 to the minus 27 and 2 to the minus 24 are lost; times 8 moves them to 2 to the minus 24 to 2 to the minus 21, where FP16 keeps them.</title><desc>Multiplying the loss by 8 multiplies every gradient by 8, which lifts the small but important values from below FP16's smallest number into its range.</desc>
<defs><marker id="d132a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Loss scale 8 = 2³ moves gradients right</text>
<rect class="bxw" x="30" y="40" width="50" height="26"/><text class="s wa" x="55" y="58" text-anchor="middle">→ 0</text>
<rect class="bx" x="80" y="40" width="83" height="26"/><text class="s m" x="121" y="58" text-anchor="middle">subnormal</text>
<rect class="bxa" x="163" y="40" width="250" height="26"/><text class="s" x="288" y="58" text-anchor="middle">FP16 normal</text>
<rect class="bxw" x="413" y="40" width="17" height="26"/>
<text class="s m" x="30" y="94">gradients before scaling</text>
<rect class="bxw" x="55" y="102" width="25" height="20"/><text class="s wa" x="88" y="117">2⁻²⁷ … 2⁻²⁴: lost to 0</text>
<path class="la" d="M68,122 L89,146" marker-end="url(#d132a)"/>
<text class="s ac" x="112" y="144">after × 8</text>
<rect class="bxo" x="80" y="150" width="25" height="20"/><text class="s ok" x="112" y="165">2⁻²⁴ … 2⁻²¹: kept</text>
<path class="ln" d="M30,190 H430 M80,186 V194 M163,186 V194 M280,186 V194 M413,186 V194"/>
<text class="s m" x="80" y="208" text-anchor="middle">2⁻²⁴</text><text class="s m" x="163" y="208" text-anchor="middle">2⁻¹⁴</text><text class="s m" x="280" y="208" text-anchor="middle">1</text><text class="s m" x="413" y="208" text-anchor="middle">65504</text>
</svg>
<figcaption>Multiplying the loss by 8 multiplies every gradient by 8, which lifts the small but important values from below FP16's smallest number into its range.</figcaption>
</figure>

### Source 2: https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit — NVIDIA Developer Blog (Devleker, Ghodsian, Aug 2025)
**URL:** https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit
- "The float16 data type has a narrow dynamic range compared to float32. This means values above 65504 will overflow to infinity and values below 6.0 × 10^-8 will underflow to zero."
- "The problem is that the gradient updates are very small and will be overwritten to 0 in 16 bit float. We are going to use a very sophisticated solution — scaling."
- "The 8-bit exponent gives BF16 the same numerical range as FP32: values from approximately ±3.4e38. Overflow is essentially impossible in BF16 during normal training."

### Source 3: https://mbrenndoerfer.com/writing/mixed-precision-training-fp16-bf16-loss-scaling — Brenndoerfer, 2026
**URL:** https://mbrenndoerfer.com/writing/mixed-precision-training-fp16-bf16-loss-scaling
- "The answer to the floating point stability question is that range, not precision, is the most critical property. FP16 has 5 bits of mantissa, FP32 has 23."
- "Any gradient that overflows FP16's range becomes Inf or NaN. The entire training step is then corrupted. The problem is compounded for deep networks: a loss that is 100x too small will underflow to 0. There's no recovery."
- "Dynamic loss scaling involves starting with a large S and reducing it if overflow (NaN or Inf gradients) is detected during training, while potentially increasing it if gradients remain stable for a period."

## The single fact

**FP16 training needs two cheap gauges: an FP32 master copy of weights for the optimizer update, and a loss-scale factor that shifts small gradients back into the 5-bit exponent range, or the update corrupts irreversibly.**

## Source list

1. `micikevicius-mixed-precision.md` — Mixed Precision Training (ICLR 2018): FP16 storage, FP32 master weights, loss scaling, FP32 accumulation, failure modes
2. `nvidia-nvfp4-blog-fp16-range.md` — NVFP4 blog: FP16 narrow range (max 65504, underflow 6e-8), BF16 as the fix
3. `brenndoerfer-mixed.md` — Brenndoerfer: range vs precision, dynamic loss scaling, irreversible corruption
