# 127 — BF16 (2018–) — FP32 range with 8-bit exponent, no loss scaling; the common baseline

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

BF16 (Brain Floating Point Format) was invented by Google Brain and first deployed in the TPU v2, released in 2018. It keeps the 8-bit exponent of IEEE FP32, so its dynamic range is identical to FP32's, while the mantissa is only 7 bits (FP32 has 23: 1.2 × 10⁻³⁸ to 3.4 × 10³⁸ vs only two to three significant decimal digits). Deep learning is far more sensitive to the exponent width than to the mantissa width, so the precision loss is tolerated and the overflow/underflow/NaN behavior is identical to FP32. The consequence: no loss scaling, no gradient scaler, no calibration needed — BF16 is a drop-in replacement for FP32. In the TPU, matrix multiplication multiplies in BF16 in the systolic MXU (128×128) while accumulating in full FP32. XLA auto-converts models from FP32 to BF16 without manual code. NVIDIA adopted BF16 on Ampere (A100) in 2020, and it is now the default 16-bit format for training large models. The comparison to FP16 is the deciding one: FP16's 5-bit exponent underflows gradients and overflows to inf, so it needs GradScaler; BF16's 8-bit exponent does not. BF16 therefore replaced FP16 as the practical training format.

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

### Source 2: https://www.ultralytics.com/glossary/bfloat16-bf16 — Ultralytics Glossary (BF16 vs FP16)
**URL:** https://www.ultralytics.com/glossary/bfloat16-bf16
- "BFloat16 (brain floating point, BF16) is a 16-bit floating-point format with 1 sign bit, 8 exponent bits, and 7 fraction bits. It keeps the same exponent width as standard 32-bit floating point (FP32), so it covers the same range of values, from about 1.2 × 10^-38 to 3.4 × 10^38, while storing each number in half the memory."
- "The cost is precision: 7 fraction bits give only two to three significant decimal digits. Deep learning tolerates that rounding well, and the format, conceived at Google Brain for Google's TPUs, has become the default 16-bit format for training large models on modern GPUs and accelerators."
- "BF16 needs no loss scaling, because its range equals FP32's, and BF16 training matches FP32 results across vision, speech, language, and recommendation models in the same number of iterations without..."
- "Use Case: LLMs, Transformers, Large Clusters (BF16) vs Legacy Hardware, Convolutional Nets (FP16)."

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
