# 126 — FP32 → FP16 mixed precision (2017) — loss scaling needed for FP16's narrow range

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

FP16 solves memory and compute at most of the cost — but it cannot represent the full FP32 range. IEEE half-precision has only 5 exponent bits, so its exponent bias centers the range of normalized values on [-14, 15]: large gradients overflow to inf, small gradients underflow to zero, and the associated Inf/NaN corrupt the weight update irreversibly. The original mixed-precision recipe (Micikevicius et al., arXiv:1710.03740, ICLR 2018) stores all weights, activations and gradients in FP16 while keeping an FP32 master copy of weights that accumulates the optimizer updates. It scales the loss computed in the forward pass before back-propagation, which by the chain rule scales all gradients so they stay inside FP16's representable range, then unscaling them after the backward pass. FP16 arithmetic accumulates partial products into FP32 under the TensorCore path. The failures show up in the paper: the SSD detector diverges on FP16 without loss scaling; bigLSTM diverges after 300K iterations without it; the Mandarin speech model loses 80% accuracy without the FP32 master weights. The reason loss scaling exists remains the same today: FP16's maximum is only 65504 and values below 6 × 10⁻⁸ underflow, and gradients "tend to be dominated by small magnitudes." When the range problem was fixed in BF16 (8-bit exponent = same range as FP32, Google Brain, 2018), loss scaling became optional, but it is compulsory for FP16.

## Deep reads

### Source 1: arXiv:1710.03740v3 — Mixed Precision Training (Micikevicius, Narang, Alben, Diamos, Elsen, Garcia, Ginsburg, Houston, Kuchaiev, Venkatesh, Wu)
**URL:** https://arxiv.org/html/1710.03740v3
- "FP16 format has a narrower dynamic range than FP32, we introduce three techniques to prevent model accuracy loss: maintaining a master copy of weights in FP32, loss-scaling that minimizes gradient values becoming zeros, and FP16 arithmetic with accumulation in FP32."
- "FP16 exponent bias centers the range of normalized value exponents to [-14, 15] while gradient values in practice tend to be dominated by small magnitudes... values below 2^-27 in magnitude were irrelevant to the training of this model, but values in the [2^-27, 2^-24) range were important to preserve."
- "This particular network diverges when gradients are not scaled, but scaling them by a factor of 8 is sufficient to match the accuracy achieved with FP32 training. There is no downside to choosing a large scaling factor as long as it does not cause overflow during back-propagation — overflows will result in infinities and NaNs in the weight gradients which will irreversibly damage the weights after an update."
- "In all of these cases we were able to match the top-1 accuracy of baseline FP32 training session using identical hyper-parameters."
- "SSD detector failed to train in FP16 without loss-scaling. By losing small gradient values to zeros... training diverges. Loss-scaling factor of 8 recovers the relevant gradient values and mixed-precision training matches FP32 mAP."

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
