# 127 — BF16 (2018–) — FP32 range with 8-bit exponent, no loss scaling; the common baseline

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

BF16 (Brain Floating Point Format) was invented by Google Brain and first deployed in the TPU v2, released in 2018. It keeps the 8-bit exponent of IEEE FP32, so its dynamic range is identical to FP32's, while the mantissa is only 7 bits (FP32 has 23: 1.2 × 10⁻³⁸ to 3.4 × 10³⁸ vs only two to three significant decimal digits). Deep learning is far more sensitive to the exponent width than to the mantissa width, so the precision loss is tolerated and the overflow/underflow/NaN behavior is identical to FP32. The consequence: no loss scaling, no gradient scaler, no calibration needed — BF16 is a drop-in replacement for FP32. In the TPU, matrix multiplication multiplies in BF16 in the systolic MXU (128×128) while accumulating in full FP32. XLA auto-converts models from FP32 to BF16 without manual code. NVIDIA adopted BF16 on Ampere (A100) in 2020, and it is now the default 16-bit format for training large models. The comparison to FP16 is the deciding one: FP16's 5-bit exponent underflows gradients and overflows to inf, so it needs GradScaler; BF16's 8-bit exponent does not. BF16 therefore replaced FP16 as the practical training format.

<figure class="dg">
<svg viewBox="0 0 460 236" role="img" aria-label="FP32 has 1 sign, 8 exponent and 23 mantissa bits. BF16 keeps the sign, the same 8 exponent bits and the first 7 mantissa bits, so it is the top 16 bits of FP32. FP16 has 1 sign, 5 exponent and 10 mantissa bits."><title>FP32 has 1 sign, 8 exponent and 23 mantissa bits. BF16 keeps the sign, the same 8 exponent bits and the first 7 mantissa bits, so it is the top 16 bits of FP32. FP16 has 1 sign, 5 exponent and 10 mantissa bits.</title><desc>BF16 is FP32 with the low 16 mantissa bits cut off, so the exponent, and with it the range, is unchanged; FP16 spends its bits on mantissa instead.</desc>
<text class="h" x="20" y="22">Same exponent, shorter mantissa</text>
<text x="20" y="59">FP32</text>
<rect class="bx" x="70" y="40" width="12" height="28"/>
<rect class="bxa" x="82" y="40" width="96" height="28"/><text class="s" x="130" y="59" text-anchor="middle">8 exp</text>
<rect class="bx" x="178" y="40" width="276" height="28"/><text class="s" x="316" y="59" text-anchor="middle">23 mantissa</text>
<path class="gr dash" d="M70,68 V100 M178,68 V100 M262,68 V100"/>
<text x="20" y="119">BF16</text>
<rect class="bx" x="70" y="100" width="12" height="28"/>
<rect class="bxa" x="82" y="100" width="96" height="28"/><text class="s" x="130" y="119" text-anchor="middle">8 exp</text>
<rect class="bx" x="178" y="100" width="84" height="28"/><text class="s" x="220" y="119" text-anchor="middle">7 mant</text>
<rect class="bx dash" x="262" y="100" width="192" height="28"/><text class="s m" x="358" y="119" text-anchor="middle">16 bits dropped</text>
<text class="s ac" x="70" y="148">= the top 16 bits of FP32: same range</text>
<text x="20" y="189">FP16</text>
<rect class="bx" x="70" y="170" width="12" height="28"/>
<rect class="bxw" x="82" y="170" width="60" height="28"/><text class="s" x="112" y="189" text-anchor="middle">5 exp</text>
<rect class="bx" x="142" y="170" width="120" height="28"/><text class="s" x="202" y="189" text-anchor="middle">10 mantissa</text>
<text class="s wa" x="70" y="222">only 5 exponent bits: much smaller range</text>
</svg>
<figcaption>BF16 is FP32 with the low 16 mantissa bits cut off, so the exponent, and with it the range, is unchanged; FP16 spends its bits on mantissa instead.</figcaption>
</figure>

## Deep reads

### Source 1: https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus — Wang, Kanwar, Google Cloud Blog (Aug 2019)
**URL:** https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus
- "This custom floating point format is called 'Brain Floating Point Format,' or 'bfloat16' for short. The name flows from 'Google Brain', which is an artificial intelligence research group at Google where the idea for this format was conceived."
- "Bfloat16 is a custom 16-bit floating point format for machine learning that's comprised of one sign bit, eight exponent bits, and seven mantissa bits."
- "In fact, the dynamic range of bfloat16 is identical to that of FP32."
- "To ensure identical behavior for underflows, overflows, and NaNs, bfloat16 has the same exponent size as FP32."
- "Unlike FP16, which typically requires special handling via techniques such as loss scaling, BF16 comes close to being a drop-in replacement for FP32 when training and running deep neural networks."
- "Inside the MXU, multiplications are performed in bfloat16 format, while accumulations are performed in full FP32 precision."
- "XLA... is capable of optimizing model performance by automatically expanding the use of bfloat16 as far as possible without materially changing the math in the model... no loss scaling or code changes required."

<figure class="dg">
<svg viewBox="0 0 440 270" role="img" aria-label="Inside the MXU, pairs of BF16 numbers a and b are multiplied, and each product is added into one running sum kept in FP32."><title>Inside the MXU, pairs of BF16 numbers a and b are multiplied, and each product is added into one running sum kept in FP32.</title><desc>Only the inputs are BF16; the running sum stays in FP32, so adding many products loses far less than a BF16 sum would.</desc>
<defs><marker id="d133a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d133b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">MXU: multiply BF16, add in FP32</text>
<text class="s m" x="40" y="48">BF16 inputs</text><text class="s m" x="300" y="48" text-anchor="middle">FP32 sum</text>
<rect class="bxa" x="40" y="62" width="40" height="28" rx="4"/><text class="s" x="60" y="81" text-anchor="middle">a₁</text><text x="92" y="81" text-anchor="middle">×</text><rect class="bxa" x="104" y="62" width="40" height="28" rx="4"/><text class="s" x="124" y="81" text-anchor="middle">b₁</text>
<rect class="bxa" x="40" y="102" width="40" height="28" rx="4"/><text class="s" x="60" y="121" text-anchor="middle">a₂</text><text x="92" y="121" text-anchor="middle">×</text><rect class="bxa" x="104" y="102" width="40" height="28" rx="4"/><text class="s" x="124" y="121" text-anchor="middle">b₂</text>
<rect class="bxa" x="40" y="142" width="40" height="28" rx="4"/><text class="s" x="60" y="161" text-anchor="middle">a₃</text><text x="92" y="161" text-anchor="middle">×</text><rect class="bxa" x="104" y="142" width="40" height="28" rx="4"/><text class="s" x="124" y="161" text-anchor="middle">b₃</text>
<rect class="bxa" x="40" y="182" width="40" height="28" rx="4"/><text class="s" x="60" y="201" text-anchor="middle">a₄</text><text x="92" y="201" text-anchor="middle">×</text><rect class="bxa" x="104" y="182" width="40" height="28" rx="4"/><text class="s" x="124" y="201" text-anchor="middle">b₄</text>
<path class="ln" d="M146,76 H287" marker-end="url(#d133a)"/><path class="ln" d="M146,116 H287" marker-end="url(#d133a)"/><path class="ln" d="M146,156 H287" marker-end="url(#d133a)"/><path class="ln" d="M146,196 H287" marker-end="url(#d133a)"/>
<text class="s m" x="215" y="70" text-anchor="middle">product</text>
<circle class="bxo" cx="300" cy="76" r="11"/><text class="ok" x="300" y="81" text-anchor="middle">+</text>
<circle class="bxo" cx="300" cy="116" r="11"/><text class="ok" x="300" y="121" text-anchor="middle">+</text>
<circle class="bxo" cx="300" cy="156" r="11"/><text class="ok" x="300" y="161" text-anchor="middle">+</text>
<circle class="bxo" cx="300" cy="196" r="11"/><text class="ok" x="300" y="201" text-anchor="middle">+</text>
<path class="lo" d="M300,87 V105 M300,127 V145 M300,167 V185"/><path class="lo" d="M300,207 V226" marker-end="url(#d133b)"/>
<rect class="bxo" x="240" y="228" width="120" height="30" rx="5"/><text class="s ok" x="300" y="248" text-anchor="middle">result in FP32</text>
</svg>
<figcaption>Only the inputs are BF16; the running sum stays in FP32, so adding many products loses far less than a BF16 sum would.</figcaption>
</figure>

### Source 2: https://www.ultralytics.com/glossary/bfloat16-bf16 — Ultralytics Glossary (BF16 vs FP16)
**URL:** https://www.ultralytics.com/glossary/bfloat16-bf16
- "BFloat16 (brain floating point, BF16) is a 16-bit floating-point format with 1 sign bit, 8 exponent bits, and 7 fraction bits. It keeps the same exponent width as standard 32-bit floating point (FP32), so it covers the same range of values, from about 1.2 × 10^-38 to 3.4 × 10^38, while storing each number in half the memory."
- "The cost is precision: 7 fraction bits give only two to three significant decimal digits. Deep learning tolerates that rounding well, and the format, conceived at Google Brain for Google's TPUs, has become the default 16-bit format for training large models on modern GPUs and accelerators."
- "BF16 needs no loss scaling, because its range equals FP32's, and BF16 training matches FP32 results across vision, speech, language, and recommendation models in the same number of iterations without..."
- "Use Case: LLMs, Transformers, Large Clusters (BF16) vs Legacy Hardware, Convolutional Nets (FP16)."

<figure class="dg">
<svg viewBox="0 0 460 226" role="img" aria-label="Range in powers of ten for normal numbers: FP16 9, BF16 76, FP32 76. Precision in decimal digits: FP16 3.3, BF16 2.4, FP32 7.2."><title>Range in powers of ten for normal numbers: FP16 9, BF16 76, FP32 76. Precision in decimal digits: FP16 3.3, BF16 2.4, FP32 7.2.</title><desc>BF16 matches FP32's range but has fewer digits than even FP16; for training, the range matters more.</desc>
<text class="h" x="20" y="22">Range vs precision</text>
<text class="s m" x="20" y="44">range: powers of ten covered (normal numbers)</text>
<text class="s" x="20" y="65">FP16</text><rect class="bxw" x="70" y="53" width="36" height="16"/><text class="s mono" x="112" y="65">9</text>
<text class="s" x="20" y="87">BF16</text><rect class="bxa" x="70" y="75" width="306" height="16"/><text class="s mono" x="382" y="87">76</text>
<text class="s" x="20" y="109">FP32</text><rect class="bx" x="70" y="97" width="306" height="16"/><text class="s mono" x="382" y="109">76</text>
<text class="s m" x="20" y="146">precision: decimal digits</text>
<text class="s" x="20" y="167">FP16</text><rect class="bx" x="70" y="155" width="132" height="16"/><text class="s mono" x="208" y="167">3.3</text>
<text class="s" x="20" y="189">BF16</text><rect class="bxw" x="70" y="177" width="96" height="16"/><text class="s mono" x="172" y="189">2.4</text>
<text class="s" x="20" y="211">FP32</text><rect class="bx" x="70" y="199" width="288" height="16"/><text class="s mono" x="364" y="211">7.2</text>
</svg>
<figcaption>BF16 matches FP32's range but has fewer digits than even FP16; for training, the range matters more.</figcaption>
</figure>

### Source 3: https://sebastianraschka.com/faq/docs/mixed-precision-bfloat16.html — Raschka FAQ
**URL:** https://sebastianraschka.com/faq/docs/mixed-precision-bfloat16.html
- "bfloat16 has approximately the same dynamic range as float32. Its values are spaced more coarsely because it carries fewer fraction bits. Float16 represents nearby values more precisely within its range, but its smaller exponent can overflow or underflow much sooner."
- "This is why float16 training commonly uses loss scaling, whereas bfloat16 usually works without a gradient scaler."
- "In PyTorch automatic mixed precision, autocast chooses a dtype for each eligible operation. Matrix multiplications and convolutions can run with lower-precision inputs. Reductions and other numerically sensitive operations may run in float32."

## The single fact

**BF16 trades the 16 exponent bits for 7 mantissa bits: the FP32 dynamic range survives intact and no loss scaling is needed, so it is the practical default 16-bit training format on modern accelerators.**

## Source list

1. `google-cloud-bf16.md` — Google Cloud Blog: origin (Google Brain), format spec, TPU MXU, no loss scaling, XLA conversion
2. `ultralytics-bf16.md` — Ultralytics: comparison table, no loss scaling, default for LLMs
3. `raschka-mixed-precision.md` — Raschka: same range as FP32, no gradient scaler, autocast behavior
