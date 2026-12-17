# 124 — Training loop stability

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Training-loop stability under mixed precision: FP16 has a narrow dynamic range — values above 65504 overflow to infinity and values below 6e-8 underflow to zero. Overflow to Inf or NaN corrupts every subsequent step irreversibly, while FP16's reduced precision only adds noise to each gradient. A 16-bit float covers [-65504, 65504], an 8-bit exponent for BF16 gives the same range as FP32, and the 5-bit exponent of FP16 is the source of the range problem. The AMP recipe: convert the model to FP16 compute, keep FP32 master weights, use loss scaling to shift gradients into FP16's representable range and avoid underflow. Gradient updates are tolerable to precision loss; loss of range is not. The gradient updates are very small and will be overwritten to 0 in 16-bit float — so the loss is scaled up before computing the gradient, and then the master weights are updated in FP32. Loss scaling can be dynamic: start with a large S and reduce it if overflow (NaN or Inf gradients) is detected. Use BF16 over FP16 when the model has extreme gradient magnitudes.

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

## The single fact

**Range beats precision**: an overflowing FP16 gradient becomes Inf or NaN and corrupts every subsequent step, so the AMP recipe is FP16 compute + FP32 master weights + loss scaling, and BF16 wins when gradients are extreme.

## Source list

1. `pytorch-amp.md` — mixed precision basics, amp, grad scaling, FP16/BF16 range
2. `nvidia-amp.md` — FP16 range limits, AMP three steps, loss scaling
3. `brenndoerfer-mixed.md` — range vs precision for training stability, dynamic loss scaling, BF16 safety
