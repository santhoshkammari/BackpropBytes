# 207 — Precision lineage: FP32 → FP16 → BF16 → FP8 → FP4

**Part:** 05 Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every step down this lineage halves the bytes per number, and each step buys throughput and memory with a smaller mantissa and a narrower exponent field. The mantissa sets precision (how fine the steps between two neighbouring numbers are), the exponent sets range (how large and how small a number can be). Training cares about both, but it breaks on range first: a gradient that underflows to zero is silently lost, and an Inf or NaN from overflow poisons the weights on the next update. So the lineage is also a story about the machinery that keeps low-precision arithmetic honest. FP16 needed three inventions in 2017 — an FP32 master copy of the weights, loss scaling, and FP32 accumulation inside the tensor core. BF16 got the FP32 exponent range back and made loss scaling optional. FP8 and FP4 push the mantissa down to 3, 2 and 1 bits, and replace the single loss scale with a scale per tensor or per block. Throughout, the pattern is: compute in the narrow type, keep state and reductions in the wide one.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="Bit layouts from 32 to 4 bits: FP32 is 1 sign, 8 exponent and 23 mantissa bits; FP16 is 1-5-10; BF16 is 1-8-7; FP8 E4M3 is 1-4-3; FP8 E5M2 is 1-5-2; FP4 E2M1 is 1-2-1. The exponent field sets range and the mantissa field sets precision.">
<text class="h" x="20" y="22">The precision ladder: 32 → 4 bits</text>
<rect class="bxa" x="20" y="34" width="12" height="12"/><text class="s m" x="38" y="45">exponent bits = range</text>
<rect class="bx" x="180" y="34" width="12" height="12"/><text class="s m" x="198" y="45">sign + mantissa = precision</text>
<text x="20" y="88">FP32</text>
<rect class="bx" x="100" y="70" width="10" height="26"/>
<rect class="bxa" x="110" y="70" width="80" height="26"/><text class="s" x="150" y="88" text-anchor="middle">8</text>
<rect class="bx" x="190" y="70" width="230" height="26"/><text class="s" x="305" y="88" text-anchor="middle">23</text>
<text class="s m" x="430" y="88">max 3.4e38</text>
<text x="20" y="130">FP16</text>
<rect class="bx" x="100" y="112" width="10" height="26"/>
<rect class="bxa" x="110" y="112" width="50" height="26"/><text class="s" x="135" y="130" text-anchor="middle">5</text>
<rect class="bx" x="160" y="112" width="100" height="26"/><text class="s" x="210" y="130" text-anchor="middle">10</text>
<text class="s m" x="270" y="130">max 65504 · min 6e-5</text>
<text x="20" y="172">BF16</text>
<rect class="bx" x="100" y="154" width="10" height="26"/>
<rect class="bxa" x="110" y="154" width="80" height="26"/><text class="s" x="150" y="172" text-anchor="middle">8</text>
<rect class="bx" x="190" y="154" width="70" height="26"/><text class="s" x="225" y="172" text-anchor="middle">7</text>
<text class="s m" x="270" y="172">max 3.39e38 · min 1.2e-38</text>
<text x="20" y="214">E4M3</text>
<rect class="bx" x="100" y="196" width="10" height="26"/>
<rect class="bxa" x="110" y="196" width="40" height="26"/><text class="s" x="130" y="214" text-anchor="middle">4</text>
<rect class="bx" x="150" y="196" width="30" height="26"/><text class="s" x="165" y="214" text-anchor="middle">3</text>
<text class="s m" x="190" y="214">max 448 · no inf</text>
<text x="20" y="256">E5M2</text>
<rect class="bx" x="100" y="238" width="10" height="26"/>
<rect class="bxa" x="110" y="238" width="50" height="26"/><text class="s" x="135" y="256" text-anchor="middle">5</text>
<rect class="bx" x="160" y="238" width="20" height="26"/><text class="s" x="170" y="256" text-anchor="middle">2</text>
<text class="s m" x="190" y="256">max 57344 · has inf</text>
<text x="20" y="298">E2M1</text>
<rect class="bx" x="100" y="280" width="10" height="26"/>
<rect class="bxa" x="110" y="280" width="20" height="26"/><text class="s" x="120" y="298" text-anchor="middle">2</text>
<rect class="bx" x="130" y="280" width="10" height="26"/>
<text class="s m" x="150" y="298">max 6 · needs a shared scale</text>
</svg>
<figcaption>Same idea at every width: the exponent field sets how far a number can reach, the mantissa field sets how finely it can land.</figcaption>
</figure>

## Deep reads

### Source 1: arXiv:1710.03740v3 — Mixed Precision Training (Micikevicius, Narang, Alben, Diamos, Elsen, Garcia, Ginsburg, Houston, Kuchaiev, Venkatesh, Wu)
**URL:** https://arxiv.org/html/1710.03740v3
- "FP16 format has a narrower dynamic range than FP32, we introduce three techniques to prevent model accuracy loss: maintaining a master copy of weights in FP32, loss-scaling that minimizes gradient values becoming zeros, and FP16 arithmetic with accumulation in FP32."
- The three techniques attack three different failures, and each one is a separate switch: weights that stop moving (master copy), gradients that become zero (loss scaling), and sums that lose precision (FP32 accumulation).
- Keeping the master copy: the optimizer holds weights, momentum and variance in FP32, applies the update there, and only then rounds the result to FP16 for the forward pass. Without it the Mandarin speech model lost about 80% of its relative accuracy.
- Why the master copy matters: in FP16 the gap between two neighbouring numbers near a weight `w` is about `w · 2⁻¹¹`. If the update is smaller than half that gap it rounds to nothing. The paper phrases it as a ratio: when weight/update ≥ 2048 (2¹¹), the update can vanish. FP32 has 23 mantissa bits, so it keeps updates 4096 times smaller relative to the weight.
- Gradient underflow: "FP16 exponent bias centers the range of normalized value exponents to [-14, 15] while gradient values in practice tend to be dominated by small magnitudes... values below 2^-27 in magnitude were irrelevant to the training of this model, but values in the [2^-27, 2^-24) range were important to preserve."
- In their measurements about 5% of weight-gradient exponents were below −24, i.e. already in the region where FP16 has only subnormals and then zero.
- Loss scaling is a pure multiplication: scale the loss by S before `backward()`, and by the chain rule every gradient comes out multiplied by S. Divide by S before the optimizer step. S was chosen per model, from 8 up to 32K in the paper.
- The two failure stories: the SSD detector diverges in FP16 without scaling, and a factor of 8 makes it match FP32 mAP. bigLSTM diverges after 300K iterations without scaling, and ×128 recovers it.
- "There is no downside to choosing a large scaling factor as long as it does not cause overflow during back-propagation" — an overflow produces Inf/NaN weight gradients, and one update with those irreversibly damages the weights.
- FP16 tensor cores multiply FP16 inputs and accumulate in FP32, so the narrow type is used where it is fast (the multiply) and the wide type where it matters (the sum).

### Source 2: NVIDIA — Train With Mixed Precision
**URL:** https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html
- Two ways to use half precision: pure FP16 (weights, activations, gradients all 16-bit) and mixed precision (FP16 where it is fast, FP32 where it is numerically necessary). Mixed precision is the one that trains reliably.
- Dynamic range is the discriminating property: FP16 spans on the order of 40 powers of two, FP32 about 264. That gap is what loss scaling and master weights exist to bridge.
- Ops that must stay in FP32 even when the bulk of the network is FP16: softmax, batch-norm statistics, and the loss computation. They reduce over many elements or produce probabilities, where small differences matter.
- Tensor-core matmuls take FP16 inputs and accumulate in FP32, so the speed comes from the operand width and the accuracy from the accumulator width.

<figure class="dg">
<svg viewBox="0 0 500 265" role="img" aria-label="Bars on a shared log base 2 axis from 2 to the minus 150 to 2 to the 128. FP32 and BF16 span almost the whole axis; FP16 spans 40 powers of two from 2 to the minus 24 to 2 to the 16; E5M2 spans 31; E4M3 spans 17; FP4 spans 3.">
<text class="h" x="20" y="22">Dynamic range on a log₂ axis</text>
<text class="s m" x="20" y="40">bar = smallest subnormal … largest value</text>
<text x="20" y="67">FP32</text>
<rect class="bxa" x="91" y="56" width="360" height="14"/>
<text x="20" y="95">BF16</text>
<rect class="bxa" x="112" y="84" width="339" height="14"/>
<text x="20" y="123">FP16</text>
<rect class="bxo" x="254" y="112" width="52" height="14"/>
<text class="s m" x="315" y="123">40 powers of two</text>
<text x="20" y="151">E5M2</text>
<rect class="bxo" x="264" y="140" width="40" height="14"/>
<text class="s m" x="315" y="151">31</text>
<text x="20" y="179">E4M3</text>
<rect class="bxo" x="273" y="168" width="22" height="14"/>
<text class="s m" x="315" y="179">17</text>
<text x="20" y="207">FP4</text>
<rect class="bxo" x="284" y="196" width="8" height="14"/>
<text class="s m" x="315" y="207">3</text>
<path class="ln" d="M90,224 H470"/>
<path class="gr" d="M90,220 V228 M155,220 V228 M220,220 V228 M285,220 V228 M350,220 V228 M415,220 V228"/>
<text class="s m" x="90" y="244" text-anchor="middle">2⁻¹⁵⁰</text>
<text class="s m" x="155" y="244" text-anchor="middle">2⁻¹⁰⁰</text>
<text class="s m" x="220" y="244" text-anchor="middle">2⁻⁵⁰</text>
<text class="s m" x="285" y="244" text-anchor="middle">1</text>
<text class="s m" x="350" y="244" text-anchor="middle">2⁵⁰</text>
<text class="s m" x="415" y="244" text-anchor="middle">2¹⁰⁰</text>
</svg>
<figcaption>FP16 and BF16 are the same 16 bits: BF16 spends them on the exponent and keeps FP32's reach, FP16 spends them on the mantissa and covers 40 powers of two.</figcaption>
</figure>

### Source 3: Wikipedia — half-precision (FP16) and bfloat16 floating-point formats
**URL:** https://en.wikipedia.org/wiki/Half-precision_floating-point_format · https://en.wikipedia.org/wiki/Bfloat16_floating-point_format
- FP16: 1 sign, 5 exponent, 10 mantissa, bias 15. Largest finite value 65504, smallest normal 2⁻¹⁴ ≈ 6.10e-5, smallest subnormal 2⁻²⁴ ≈ 5.96e-8. About 3 significant decimal digits.
- FP32: 1-8-23, bias 127. Largest 3.40e38, smallest normal 2⁻¹²⁶ ≈ 1.18e-38, smallest subnormal 2⁻¹⁴⁹ ≈ 1.40e-45. About 7 digits.
- BF16: 1 sign, 8 exponent, 7 mantissa, bias 127. Same exponent range as FP32, largest 3.39e38, smallest normal 1.18e-38. About 2–3 decimal digits. Rounding an FP32 to BF16 is just rounding the top 16 bits (round-to-nearest-even).
- FP8 E4M3: 1-4-3, bias 7. With the OCP/NVIDIA convention (no infinity, one NaN encoding left) the largest value is 448; the IEEE-style layout would stop at 240. FP8 E5M2: 1-5-2, bias 15, largest 57344, with inf and NaN like FP32.
- FP4 E2M1: 1-2-1, and only 16 codes exist: ±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6. Without a shared scale per block it is useless for real tensors.

### Source 4: arXiv:1905.12322v3 — A Study of BFLOAT16 for Deep Learning Training (Intel, Kalamkar et al.)
**URL:** https://arxiv.org/abs/1905.12322
- BF16 was designed exactly for training: keep FP32's 8 exponent bits so no loss scaling is needed, and spend the 16 bits on a 7-bit mantissa.
- With FP32 master weights and FP32 accumulation, BF16 training matched FP32 across the model suite they tested (CNNs, RNNs, GANs, recommendation, machine translation).
- Because the range equals FP32's, the underflow/overflow failure mode that forced loss scaling in FP16 simply does not occur; what BF16 loses is precision (7 vs 10 mantissa bits), which the FP32 master copy absorbs.
- Consequence in practice: BF16 needs the master weights, but not the GradScaler, and autocast can run on CPU as well as GPU.

### Source 5: PyTorch `torch.amp` documentation
**URL:** https://pytorch.org/docs/stable/amp.html
- Two pieces, and they are independent: `autocast` chooses the dtype per operation, `GradScaler` handles loss scaling (needed for FP16, not for BF16).
- Autocast casts the inputs of the selected ops only. Ops that benefit from lower precision run in FP16/BF16; ops that need range or that reduce over many elements stay in FP32.
- Op policy on CUDA with FP16: matmul, linear (`addmm`), `bmm`, convolutions and RNN cells run in FP16; softmax, layer_norm, group_norm, norm, sum/prod/reductions, cross-entropy, binary cross-entropy, MSE/NLL losses, `pow`, `exp`, `log` run in FP32.
- Autocast never casts in-place ops, ops with an explicit `dtype=` argument, or anything inside `torch.autocast(enabled=False)`.
- `binary_cross_entropy` raises an error under autocast because its backward is numerically unstable in half precision; the documented fix is `binary_cross_entropy_with_logits`.
- The old namespace `torch.cuda.amp` (`autocast`, `GradScaler`) is deprecated in favour of `torch.amp.autocast(device_type=...)` and `torch.amp.GradScaler(device_type)`.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="Two sides of a training step. Kept in FP32: master weights, optimizer state, the weight update, softmax and normalization, losses, and the loss-scale bookkeeping. Run in FP16 or BF16: weights and activations, matmul and convolution inputs, gradients, and most elementwise math.">
<text class="h" x="20" y="22">What stays 32-bit, what runs 16-bit</text>
<text class="s ac" x="20" y="45">kept in FP32</text>
<text class="s ac" x="270" y="45">run in FP16 / BF16</text>
<rect class="bx" x="20" y="55" width="210" height="30"/><text class="s" x="30" y="74">master weights w</text>
<rect class="bx" x="20" y="93" width="210" height="30"/><text class="s" x="30" y="112">optimizer state (m, v)</text>
<rect class="bx" x="20" y="131" width="210" height="30"/><text class="s" x="30" y="150">the update w − lr·g</text>
<rect class="bx" x="20" y="169" width="210" height="30"/><text class="s" x="30" y="188">softmax, norms, losses</text>
<rect class="bx" x="20" y="207" width="210" height="30"/><text class="s" x="30" y="226">loss-scale bookkeeping</text>
<rect class="bxa" x="270" y="55" width="210" height="30"/><text class="s" x="280" y="74">weights + activations</text>
<rect class="bxa" x="270" y="93" width="210" height="30"/><text class="s" x="280" y="112">matmul / conv inputs</text>
<rect class="bxa" x="270" y="131" width="210" height="30"/><text class="s" x="280" y="150">gradients</text>
<rect class="bxa" x="270" y="169" width="210" height="30"/><text class="s" x="280" y="188">most elementwise math</text>
<path class="ln" d="M230,70 H270" marker-end="url(#p207s4a)"/>
<path class="ln" d="M270,148 H230" marker-end="url(#p207s4a)"/>
<defs><marker id="p207s4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="250" y="64" text-anchor="middle">cast</text>
<text class="s m" x="250" y="142" text-anchor="middle">grad</text>
</svg>
<figcaption>The narrow type is for the math that dominates the FLOPs; the wide type holds state that must survive thousands of small updates.</figcaption>
</figure>

### Source 6: PyTorch AMP examples and the GradScaler source
**URL:** https://pytorch.org/docs/stable/notes/amp_examples.html · https://github.com/pytorch/pytorch/blob/main/torch/amp/grad_scaler.py
- The canonical loop is four lines: `with autocast(): loss = model(x)`; `scaler.scale(loss).backward()`; `scaler.step(optimizer)`; `scaler.update()`.
- `GradScaler.step(optimizer)` unscales the gradients, checks them for Inf/NaN, and only calls `optimizer.step()` if they are finite. If any gradient overflowed, the optimizer step is skipped and `update()` halves the scale.
- Defaults in the source: `init_scale=2**16` (65536), `growth_factor=2.0`, `backoff_factor=0.5`, `growth_interval=2000`. So the scale doubles after 2000 consecutive clean steps and halves on the first overflow.
- Clip gradients after unscaling: `scaler.unscale_(optimizer)` first, then `clip_grad_norm_`, then `scaler.step`.
- With several optimizers, call `scaler.step` on each and `scaler.update()` once.
- `GradScaler` is unnecessary with BF16 (its range matches FP32) and is not used in the CPU BF16 recipe.

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="GradScaler loop. The loss is multiplied by S and backpropagated. If any gradient is infinite or NaN, the optimizer step is skipped and S is halved. Otherwise gradients are unscaled, clipped and stepped, and after 2000 clean steps S is doubled. S starts at 2 to the 16, 65536.">
<text class="h" x="20" y="22">GradScaler state machine</text>
<text class="s m" x="260" y="22">S₀ = 2¹⁶ = 65536</text>
<rect class="bxa" x="140" y="36" width="200" height="30"/><text class="s" x="240" y="55" text-anchor="middle">loss × S → backward</text>
<rect class="bx" x="140" y="96" width="200" height="34"/><text class="s" x="240" y="117" text-anchor="middle">any gradient inf or NaN?</text>
<rect class="bxw" x="360" y="96" width="120" height="34"/><text class="s" x="420" y="111" text-anchor="middle">skip step</text><text class="s" x="420" y="125" text-anchor="middle">S ← S / 2</text>
<rect class="bxo" x="140" y="156" width="200" height="34"/><text class="s" x="240" y="177" text-anchor="middle">unscale → clip → step</text>
<rect class="bx" x="140" y="216" width="200" height="34"/><text class="s" x="240" y="231" text-anchor="middle">2000 clean steps?</text><text class="s" x="240" y="245" text-anchor="middle">S ← 2S</text>
<path class="ln" d="M240,66 V96" marker-end="url(#p207s6a)"/>
<path class="ln" d="M340,113 H360" marker-end="url(#p207s6a)"/>
<text class="s m" x="350" y="105" text-anchor="middle">yes</text>
<path class="ln" d="M240,130 V156" marker-end="url(#p207s6a)"/>
<text class="s m" x="250" y="148">no</text>
<path class="ln" d="M240,190 V216" marker-end="url(#p207s6a)"/>
<path class="ln dash" d="M140,233 H60 V51 H140" marker-end="url(#p207s6a)"/>
<path class="ln dash" d="M420,96 V51 H340" marker-end="url(#p207s6a)"/>
<defs><marker id="p207s6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>One overflow costs one skipped step and halves the scale; 2000 clean steps earn a doubling. The loop finds the largest S that does not overflow.</figcaption>
</figure>

### Source 7: PyTorch blog — What Every User Should Know About Mixed Precision Training
**URL:** https://pytorch.org/blog/what-every-user-should-know-about-mixed-precision-training-in-pytorch/
- The speedup comes from two places: matrices and convolutions run on tensor cores, and half the bytes means half the memory traffic for activations, gradients and weights.
- Memory is often the binding constraint: FP16 activations roughly halve the activation footprint, so a larger batch or a longer sequence fits on the same card.
- Not every op is faster in FP16. Reductions with many terms lose accuracy, and some kernels are simply not optimized for half precision, which is why autocast keeps them in FP32 instead of casting everything blindly.
- Loss scaling is a workaround for FP16's exponent range, not for its mantissa; it does nothing for a model whose gradients are large.

### Source 8: arXiv:2209.05433v2 — FP8 Formats for Deep Learning (Micikevicius et al.)
**URL:** https://arxiv.org/abs/2209.05433
- Two 8-bit formats, and the split follows the same logic as FP16's op selection: E4M3 (more mantissa) for weights and activations in the forward pass, E5M2 (more exponent) for gradients in the backward pass.
- E4M3 gives up infinity entirely, keeping one NaN encoding, which raises its largest value from 240 to 448.
- Scaling is per tensor, computed from the tensor's amax: `scale = fp8_max / amax`, and the scale is applied before the cast and divided out after the matmul. There is no single global loss scale; each tensor gets the scale it needs.
- The weight update is orders of magnitude smaller than the weight itself, so the weight gradient needs its own scale, separate from the scale used for the weight.
- With these pieces FP8 training matched FP16/BF16 quality on the models they tested, at roughly twice the throughput on hardware with FP8 tensor cores.

### Source 9: NVIDIA developer blog and arXiv:2509.25149v2 — NVFP4
**URL:** https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit
- FP4 E2M1 has 1 sign, 2 exponent and 1 mantissa bit: 16 codes, max 6. It only works with a shared scale per block.
- NVFP4 uses blocks of 16 elements with an E4M3 scale, plus one FP32 per-tensor scale; MXFP4 uses blocks of 32 with an E8M0 power-of-two scale.
- Plain FP4 on every GEMM diverges. Convergence needed selective high precision (first 2 and last 8 of 62 linear layers kept in BF16), random Hadamard transforms on the weight-gradient inputs, 2D block scaling, and stochastic rounding of gradients.
- A 12B model trained on 10T tokens stayed within 1% of the FP8 validation loss. So each halving of the format has been bought with more scaling machinery, not less.

## The single fact

**Range is what breaks training and precision is what slows it: FP16 needs loss scaling plus FP32 master weights, BF16 needs only the master weights, and FP8/FP4 replace the one global loss scale with a scale per tensor or per block.**

## Source list

1. `micikevicius-mixed-precision.md` — Mixed Precision Training (ICLR 2018): FP32 master weights, loss scaling, FP32 accumulation, the 2⁻²⁴ underflow boundary, SSD/bigLSTM/Mandarin failure modes
2. `nvidia-mixed-precision-guide.md` — NVIDIA: pure FP16 vs mixed precision, dynamic range (40 vs 264 powers of two), softmax and batch-norm in FP32
3. `wikipedia-fp16.md`, `wikipedia-bf16.md` — bit layouts, bias, max and min values for FP16, FP32, BF16, FP8 and FP4
4. `intel-bfloat16-study.md` — arXiv:1905.12322: BF16 with FP32 master weights matches FP32, no loss scaling
5. `pytorch-amp.md` — PyTorch `torch.amp`: autocast op policy, GradScaler, deprecated `torch.cuda.amp`
6. `pytorch-amp-examples.md`, `pytorch-grad-scaler.py` — the four-line AMP loop, unscale before clipping, GradScaler defaults (2¹⁶, ×2, ÷2, 2000)
7. `pytorch-mixed-precision-blog.md` — where the speedup comes from, memory as the binding constraint, why some ops stay FP32
8. `fp8-formats-paper.md` — arXiv:2209.05433: E4M3 forward, E5M2 gradients, per-tensor amax scaling, weight-gradient scale
9. `nvidia-nvfp4-blog.md`, `nvfp4-paper.md` — E2M1 codes, block scales, the four techniques FP4 training needs
