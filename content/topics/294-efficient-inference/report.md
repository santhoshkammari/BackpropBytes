# 294 — Efficient inference

**Part:** Computer Vision > Shipping Vision Models > Efficient inference
**Status:** done
**Started:** 2026-12-22
**Method:** Read the tooling docs and the quantization papers directly (TensorRT, ONNX Runtime, MLPerf, Gholami, Jacob, Krishnamoorthi, Nagel), then turn them into a decision guide for shipping a vision model.

## What we are looking at

Training asks: can the network fit the data? Inference asks a different, constrained question:

> Given a trained model, the smallest latency, memory and power that still meet the accuracy bar on the hardware the product actually has.

"Efficient inference" is the whole set of moves that answer it: a smaller model, cheaper numbers (FP16, INT8), a better graph (fused layers, tuned kernels), and a better runtime (batching, streams, graph capture, accelerators). None of them is free; each trades accuracy, engineering time or portability for speed.

The reason this is its own subject, and not just "run the model", is that the naive path (`model.eval(); model(x)`) is often 5 to 20 times slower than what the hardware can do, and the gap is not in the math. It is in kernel choice, precision, memory traffic and the preprocessing around the model.

## The one idea: at batch 1 you are moving bytes, not doing math

A layer's speed is bounded by two resources: how many FLOPs the chip can do per second, and how many bytes it can move per second. The ratio that decides which one binds is **arithmetic intensity**: FLOPs performed per byte moved.

- arithmetic intensity = FLOPs / bytes
- machine ridge point = peak FLOP/s / peak bytes/s
- intensity below the ridge point: **memory-bound** (the chip waits on data)
- intensity above it: **compute-bound** (the chip waits on math)

Do the sum for ResNet-50. It is 25.6 M parameters and 4.09 GFLOPs at 224x224 (torchvision: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html). At batch 1 in FP32 the weights alone are about 98 MB, so the intensity is roughly 4.09e9 / 98e6 ~ 42 FLOP per byte. A T4 has about 320 GB/s of memory bandwidth and about 65 TFLOP/s of FP16 tensor math, a ridge point near 200 FLOP/byte. ResNet-50 at batch 1 sits four to five times below it: the GPU is mostly idle waiting for weights.

That single calculation explains most of the field:

- **Batching helps** because the weights are read once for B images: intensity multiplies by B, until you cross the ridge point and become compute-bound.
- **Small models are not automatically faster**: depthwise convolutions have almost no reuse, so they are deeply memory-bound. MobileNetV2 is 3.4 M parameters and 300 M multiply-adds (Sandler et al.: https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.pdf), yet on a phone it can tie a ResNet-18 that has far more FLOPs.
- **Precision helps twice**: FP16 halves the bytes and doubles the math rate; INT8 halves them again.

FLOPs is a proxy metric, and the latency-prediction literature says so directly: proxy metrics "are usually platform-independent and cannot accurately reflect the actual performance due to the diversity of platforms" (Li et al. 2024: https://qed.usc.edu/papers/li2024inference.pdf). The same paper measures MobileNet (width 0.75) at 28.4 ms and ResNet-18 (width 0.25) at 28.1 ms on one Pixel 4 core, but 11.8 ms vs 14.7 ms with three cores: the ranking flips with the runtime.

<figure class="dg">
<svg viewBox="0 0 460 270" role="img" aria-label="Roofline sketch: attained FLOPs per second rises with arithmetic intensity until it hits the compute ceiling. Depthwise convolution sits far left on the memory-bound slope, a plain convolution near the knee, and a large matrix multiply on the flat compute-bound part.">
<text class="h" x="20" y="22">FLOP/s is capped by bytes, not by math</text>
<path class="gr" d="M60,230 V40 H430"/>
<path class="ln" d="M60,230 L215,110"/>
<path class="la" d="M215,110 H430"/>
<text class="s m" x="8" y="44">FLOP/s</text>
<text class="s m" x="110" y="258">arithmetic intensity (FLOP per byte)</text>
<text class="s m" x="225" y="100">compute-bound</text>
<text class="s m" transform="translate(92,190) rotate(-38)">memory-bound</text>
<circle class="fa" cx="105" cy="195" r="5"/>
<text class="s" x="115" y="193">depthwise conv</text>
<circle class="fa" cx="190" cy="129" r="5"/>
<text class="s" x="200" y="127">plain conv</text>
<circle class="fa" cx="330" cy="110" r="5"/>
<text class="s" x="340" y="105">big GEMM</text>
</svg>
<figcaption>The roofline: a workload can never be faster than the sloped memory line or the flat compute ceiling. Where a model lands on it decides which optimization will pay.</figcaption>
</figure>

## Where the time actually goes

People benchmark the engine and ship the pipeline. At batch 1 the GPU math is often less than half of the wall clock:

1. **Input decode and resize** (JPEG decode, letterbox, resize) on the CPU.
2. **Normalize and layout** (HWC uint8 to NCHW float, mean/std).
3. **Host to device copy**.
4. **The engine** (the part everyone times).
5. **Postprocess** (decode boxes, NMS, mask upsample).
6. **Device to host copy** and result formatting.

Two rules follow. First, always measure end to end, with the same input source as production. Second, move stages 1, 2 and 5 onto the GPU and into the graph when they dominate: preprocess on the GPU, NMS as a TensorRT plugin, pinned host memory for the copies.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A vertical pipeline of six stages: decode and resize, normalize, host to device copy, engine execute, box decode and NMS, device to host copy. The first stages are marked CPU, the engine is marked GPU, and a side note says the engine is the only part most benchmarks time.">
<text class="h" x="20" y="22">The batch-1 latency budget</text>
<rect class="bx" x="90" y="40" width="230" height="30" rx="5"/>
<text class="s" x="205" y="60" text-anchor="middle">decode + resize</text>
<text class="s m" x="335" y="60">CPU</text>
<rect class="bx" x="90" y="86" width="230" height="30" rx="5"/>
<text class="s" x="205" y="106" text-anchor="middle">normalize + to tensor</text>
<text class="s m" x="335" y="106">CPU</text>
<rect class="bx" x="90" y="132" width="230" height="30" rx="5"/>
<text class="s" x="205" y="152" text-anchor="middle">host to device copy</text>
<text class="s m" x="335" y="152">copy</text>
<rect class="bxa" x="90" y="178" width="230" height="30" rx="5"/>
<text class="s" x="205" y="198" text-anchor="middle">engine execute</text>
<text class="s m" x="335" y="198">GPU math</text>
<rect class="bx" x="90" y="224" width="230" height="30" rx="5"/>
<text class="s" x="205" y="244" text-anchor="middle">box decode + NMS</text>
<text class="s m" x="335" y="244">CPU or plugin</text>
<rect class="bx" x="90" y="270" width="230" height="30" rx="5"/>
<text class="s" x="205" y="290" text-anchor="middle">copy back + format</text>
<text class="s m" x="335" y="290">copy</text>
<path class="ln" d="M205,70 V86"/>
<path class="ln" d="M205,116 V132"/>
<path class="ln" d="M205,162 V178"/>
<path class="ln" d="M205,208 V224"/>
<path class="ln" d="M205,254 V270"/>
<text class="s wa" x="40" y="330">The engine is the part benchmarks time; the rest is often the bigger half.</text>
</svg>
<figcaption>An inference request is a pipeline, not a kernel. At batch 1 the CPU stages and the two copies can outweigh the GPU math, so optimizing only the engine caps the gain.</figcaption>
</figure>

## The four levers

Every optimization belongs to one of four groups. Applying them in this order is usually the best return on effort:

1. **Numbers** (precision): FP32 to FP16 is a near-free 2x on tensor cores; INT8 is another 2x with an accuracy check.
2. **Graph** (compiler): fuse layers, pick kernels, remove dead work. Free speed, no accuracy cost.
3. **Runtime** (serving): batch, streams, CUDA graphs, concurrency, accelerators.
4. **Model** (architecture, pruning, distillation): the biggest wins, but they need training and re-validation.

## Lever 1: a smaller model

Three families, in increasing cost:

**Architecture.** Choose a model whose cost profile fits the hardware. MobileNetV2 (inverted residuals, linear bottlenecks, 3.4 M parameters, 300 M MAdds, 72.0% top-1) is built for depthwise-cheap devices; ViT-B/16 is 86.6 M parameters and 17.6 GFLOPs, and the ECCV 2022 ViT study measures it at 799 images/s on their setup (https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136840490.pdf). EfficientNet's compound scaling shows the other direction: scaling width, depth and resolution together beats scaling one of them (Tan and Le: https://proceedings.mlr.press/v97/tan19a/tan19a.pdf). But always confirm with a latency measurement on the target, because the FLOPs ordering does not always survive.

**Pruning.** Remove weights or channels and recover accuracy with fine-tuning. Unstructured pruning gives sparse matrices that a normal GPU ignores; structured pruning (whole channels, heads, layers) gives a smaller dense model that runs fast everywhere. On Ampere and later, **2:4 structured sparsity** is the middle road: two of every four weights are zero, the sparse tensor cores skip them, "reduc[ing] the data footprint and bandwidth of one matrix multiply operand by 2x and doubl[ing] throughput" (NVIDIA: https://developer.nvidia.com/blog/exploiting-ampere-structured-sparsity-with-cusparselt). It only pays if the kernel, the compiler and the accuracy recovery all cooperate.

**Distillation.** Train a small student to match a big teacher's soft outputs. Raising the softmax temperature T exposes the teacher's "dark knowledge": the relative probabilities of wrong classes. Hinton et al.: "we raise the temperature of the final softmax until the cumbersome model produces a suitably soft set of targets" (https://www.cs.toronto.edu/~hinton/absps/distillation.pdf). This is how you keep most of a large model's accuracy in a model that fits the budget.

## Lever 2: cheaper numbers

The quantized value of a real number x is

```
q = round(x / s) + z            (affine)
x ~= s * (q - z)
```

with scale `s` and zero-point `z`. Symmetric quantization drops `z` (weights are usually symmetric); asymmetric keeps it (activations after ReLU are non-negative, so a zero-point helps).

### FP16 and BF16

Half precision is the default first move: same exponent range in BF16 as FP32, 10 explicit mantissa bits in FP16 (range limits around 65504). Tensor cores run FP16 at twice the FP32 rate and the weights take half the bytes. For vision CNNs the top-1 change is typically within run-to-run noise, but keep sensitive reductions (softmax, layer norm, loss) in FP32 and watch for FP16 overflow in normalization layers.

### INT8

INT8 is the real prize: 4x the bytes-per-value of FP32 and, on tensor cores, twice the peak math of FP16. The catch is that you must choose a scale per tensor, and a bad scale loses accuracy.

- **Weights: per-channel, symmetric.** One scale per output channel costs nothing at run time and is the recommended default.
- **Activations: per-tensor.** The scale has to be known at run time from the calibration statistics.

Krishnamoorthi's whitepaper found that "per-channel quantization of weights and per-layer quantization of activations to 8-bits of precision post-training produces classification accuracies within 2% of floating point networks for a wide variety of CNN architectures" (https://arxiv.org/html/1806.08342v1).

### Post-training quantization (PTQ) and calibration

PTQ needs no labels and no retraining: run a few hundred representative images through the FP32 model, record each activation tensor's range or histogram, and pick a scale.

TensorRT's documentation is blunt about the trade-off: choosing the scale "is not an exact science - it requires balancing two sources of error": *discretization error*, which grows as each quantized step covers more range, and *truncation error*, where values outside the range are clamped. Clipping a few extreme activations can lower total error. It also reports that "about 500 images are sufficient for calibrating ImageNet classification networks" (https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html).

Three common calibrators:

| Calibrator | Rule | When it wins |
| --- | --- | --- |
| Max | scale from the largest observed value | short tail, no outliers |
| Entropy (KL) | minimize KL divergence between FP32 and quantized histograms | heavy-tailed activations (the usual case) |
| Percentile | clip at, say, 99.99% | you know how much tail is noise |

Calibration data must look like production. A model calibrated on daylight photos and deployed at night is a classic silent failure.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Quantization flow: an FP32 model and calibration images feed range collection, then a scale choice. That leads to per-channel weight scales and per-tensor activation scales, then Q and DQ nodes, then INT8 kernels, then a per-class accuracy check.">
<text class="h" x="20" y="22">From FP32 to INT8, and back to a number you trust</text>
<rect class="bx" x="10" y="45" width="100" height="42" rx="5"/>
<text class="s" x="60" y="63" text-anchor="middle">FP32 model</text>
<text class="s m" x="60" y="79" text-anchor="middle">+ weights</text>
<rect class="bx" x="130" y="45" width="100" height="42" rx="5"/>
<text class="s" x="180" y="63" text-anchor="middle">calibration</text>
<text class="s m" x="180" y="79" text-anchor="middle">~500 images</text>
<rect class="bx" x="250" y="45" width="100" height="42" rx="5"/>
<text class="s" x="300" y="63" text-anchor="middle">collect ranges</text>
<text class="s m" x="300" y="79" text-anchor="middle">min/max or hist</text>
<rect class="bxa" x="370" y="45" width="100" height="42" rx="5"/>
<text class="s" x="420" y="63" text-anchor="middle">pick a scale</text>
<text class="s m" x="420" y="79" text-anchor="middle">KL, max, pct</text>
<path class="ln" d="M110,66 H130"/>
<path class="ln" d="M230,66 H250"/>
<path class="ln" d="M350,66 H370"/>
<path class="ln" d="M420,87 V150"/>
<rect class="bx" x="370" y="150" width="100" height="42" rx="5"/>
<text class="s" x="420" y="168" text-anchor="middle">weights per</text>
<text class="s m" x="420" y="184" text-anchor="middle">channel</text>
<rect class="bx" x="250" y="150" width="100" height="42" rx="5"/>
<text class="s" x="300" y="168" text-anchor="middle">activations per</text>
<text class="s m" x="300" y="184" text-anchor="middle">tensor</text>
<rect class="bx" x="130" y="150" width="100" height="42" rx="5"/>
<text class="s" x="180" y="168" text-anchor="middle">insert Q/DQ</text>
<text class="s m" x="180" y="184" text-anchor="middle">explicit scales</text>
<rect class="bxo" x="10" y="150" width="100" height="42" rx="5"/>
<text class="s" x="60" y="168" text-anchor="middle">check per class</text>
<text class="s m" x="60" y="184" text-anchor="middle">not just top-1</text>
<path class="ln" d="M370,171 H350"/>
<path class="ln" d="M250,171 H230"/>
<path class="ln" d="M130,171 H110"/>
<text class="s m" x="10" y="225">Calibration sets the scales; the Q/DQ nodes make them explicit; the per-class check decides if you ship.</text>
</svg>
<figcaption>PTQ is a loop, not a step: calibrate, quantize, then validate the quantized model on the metric the product cares about.</figcaption>
</figure>

### Why per-channel matters: the MobileNet story

Depthwise convolutions have one weight per channel, so a single outlier channel sets the per-tensor scale for all of them and the rest collapse to a few integer levels. Nagel et al.'s Qualcomm whitepaper is the standard treatment of the fix: cross-layer equalization, bias correction and AdaRound (learned rounding) are the PTQ tricks that recover most of the gap before you need QAT (https://arxiv.org/html/2106.08295). The general lesson: quantization error is not uniform across a network, so measure per layer, not just end to end.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Two weight grids. On the left, one scale covers all sixteen values, so a single large weight squeezes the others to near zero. On the right, each row gets its own scale, so every output channel keeps its resolution.">
<text class="h" x="20" y="22">One scale vs one scale per output channel</text>
<text class="s" x="40" y="52">per-tensor</text>
<text class="s" x="270" y="52">per-channel</text>
<rect class="bx" x="40" y="65" width="28" height="28"/>
<rect class="bx" x="68" y="65" width="28" height="28"/>
<rect class="bx" x="96" y="65" width="28" height="28"/>
<rect class="bx" x="124" y="65" width="28" height="28"/>
<rect class="bx" x="40" y="93" width="28" height="28"/>
<rect class="bx" x="68" y="93" width="28" height="28"/>
<rect class="bxw" x="96" y="93" width="28" height="28"/>
<rect class="bx" x="124" y="93" width="28" height="28"/>
<rect class="bx" x="40" y="121" width="28" height="28"/>
<rect class="bx" x="68" y="121" width="28" height="28"/>
<rect class="bx" x="96" y="121" width="28" height="28"/>
<rect class="bx" x="124" y="121" width="28" height="28"/>
<rect class="bx" x="40" y="149" width="28" height="28"/>
<rect class="bx" x="68" y="149" width="28" height="28"/>
<rect class="bx" x="96" y="149" width="28" height="28"/>
<rect class="bx" x="124" y="149" width="28" height="28"/>
<text class="s wa" x="52" y="112" text-anchor="middle">12.7</text>
<text class="s m" x="54" y="84" text-anchor="middle">.3</text>
<text class="s m" x="82" y="84" text-anchor="middle">.2</text>
<text class="s m" x="110" y="84" text-anchor="middle">.4</text>
<text class="s m" x="138" y="84" text-anchor="middle">.1</text>
<rect class="bx" x="270" y="65" width="28" height="28"/>
<rect class="bx" x="298" y="65" width="28" height="28"/>
<rect class="bx" x="326" y="65" width="28" height="28"/>
<rect class="bx" x="354" y="65" width="28" height="28"/>
<rect class="bx" x="270" y="93" width="28" height="28"/>
<rect class="bx" x="298" y="93" width="28" height="28"/>
<rect class="bxw" x="326" y="93" width="28" height="28"/>
<rect class="bx" x="354" y="93" width="28" height="28"/>
<rect class="bx" x="270" y="121" width="28" height="28"/>
<rect class="bx" x="298" y="121" width="28" height="28"/>
<rect class="bx" x="326" y="121" width="28" height="28"/>
<rect class="bx" x="354" y="121" width="28" height="28"/>
<rect class="bx" x="270" y="149" width="28" height="28"/>
<rect class="bx" x="298" y="149" width="28" height="28"/>
<rect class="bx" x="326" y="149" width="28" height="28"/>
<rect class="bx" x="354" y="149" width="28" height="28"/>
<rect class="la" x="264" y="59" width="124" height="40"/>
<rect class="la" x="264" y="99" width="124" height="28"/>
<rect class="la" x="264" y="127" width="124" height="28"/>
<rect class="la" x="264" y="155" width="124" height="28"/>
<text class="s wa" x="340" y="112" text-anchor="middle">12.7</text>
<text class="s m" x="284" y="84" text-anchor="middle">.3</text>
<text class="s m" x="312" y="84" text-anchor="middle">.2</text>
<text class="s m" x="340" y="84" text-anchor="middle">.4</text>
<text class="s m" x="368" y="84" text-anchor="middle">.1</text>
<text class="s m" x="40" y="205">one scale for all 16 values: the 12.7 sets it,</text>
<text class="s m" x="40" y="221">so 0.1 to 0.4 round to almost nothing</text>
<text class="s m" x="270" y="205">four scales, one per row: each output</text>
<text class="s m" x="270" y="221">channel keeps its own resolution</text>
</svg>
<figcaption>Per-tensor scaling lets one large weight dictate the step size for a whole tensor; per-channel scaling gives each output channel its own range, which is why it is the default for weights.</figcaption>
</figure>

### Quantization-aware training (QAT)

When PTQ misses the accuracy bar, put fake-quantization nodes in the training graph and fine-tune. The gradient through `round()` is zero almost everywhere, so QAT uses the straight-through estimator: forward the quantized value, backward the identity (Jacob et al.: https://openaccess.thecvf.com/content_cvpr_2018/papers/Jacob_Quantization_and_Training_CVPR_2018_paper.pdf). QAT costs a training run but recovers most of the gap, and it is the only way to go below 8 bits on vision models.

### Explicit Q/DQ

Modern TensorRT recommends explicit quantization over the old calibrator API: the ONNX graph carries `QuantizeLinear` and `DequantizeLinear` nodes with their scales, so the compiler "performs only the conversions dictated by the semantics of the model" (https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-workflows.html). You can produce them from a PyTorch fake-quant export or from a PTQ tool, and you can inspect them, which matters when a model that "should be INT8" quietly runs in FP16.

### Validate per class, not just top-1

Aggregate accuracy hides damage. In one measured ResNet-50 INT8 conversion on a two-class chest X-ray task, overall accuracy was unchanged while recall on the minority (tuberculosis) class dropped (https://github.com/SharvenRane/tensorrt-optimization/blob/main/bench/README.md). A screening product would ship a worse product with a flat headline number. Always print the confusion matrix, per-class recall and the confidence distribution before and after.

## Lever 3: the graph

Every serious runtime rewrites your graph before running it.

**Fusion and simplification.** `conv -> batchnorm -> relu` becomes one kernel with the BN folded into the conv weights; constant subgraphs are evaluated once at load; dead branches disappear. ONNX Runtime groups these as basic (constant folding, redundant node elimination), extended (fusions such as MatMul+Add) and layout optimizations, and "all optimizations are enabled by default" (https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html).

**Kernel selection.** For each layer a compiler has several candidate implementations (tactics), and it times them on the target GPU. TensorRT's builder does exactly this: it "compiles your network and selects the fastest available kernel for each layer on your target GPU", and the output is a serialized engine, a plan file (https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html).

Two consequences:

- **Build is slow, run is fast.** Building can take minutes; it happens once per model, GPU and TensorRT version.
- **Builds are not deterministic.** The docs say timing noise, such as other GPU work or clock changes, "means the same implementation can be selected differently on successive builder runs", and different kernels reorder floating-point operations, so two builds can differ slightly in output.

**Layout.** Tensor cores want channel counts aligned to 8 or 16 and often prefer NHWC for convolutions. The compiler inserts transposes when it must; a model designed with aligned channels avoids them.

**Dynamic shapes.** TensorRT needs an *optimization profile* per input: MIN, OPT and MAX. The builder tunes tactics for OPT, so an engine profiled at 640x640 can be much slower at 320x320 even though it accepts it. Set OPT to the production shape, not the max.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Two columns: the build phase, run once per GPU and TensorRT version, parses ONNX, fuses and constant-folds, times candidate kernels and serializes the engine. The runtime phase, run every request, deserializes the engine, sets shapes and buffers, enqueues work and reads outputs.">
<text class="h" x="20" y="22">Build once, run many</text>
<text class="s m" x="20" y="42">build: seconds to minutes</text>
<text class="s m" x="270" y="42">runtime: milliseconds</text>
<rect class="bx" x="20" y="55" width="180" height="34" rx="5"/>
<text class="s" x="110" y="77" text-anchor="middle">parse ONNX</text>
<rect class="bx" x="20" y="105" width="180" height="34" rx="5"/>
<text class="s" x="110" y="127" text-anchor="middle">fuse + constant-fold</text>
<rect class="bxa" x="20" y="155" width="180" height="34" rx="5"/>
<text class="s" x="110" y="177" text-anchor="middle">time candidate kernels</text>
<rect class="bx" x="20" y="205" width="180" height="34" rx="5"/>
<text class="s" x="110" y="227" text-anchor="middle">serialize engine</text>
<path class="ln" d="M110,89 V105"/>
<path class="ln" d="M110,139 V155"/>
<path class="ln" d="M110,189 V205"/>
<rect class="bx" x="270" y="55" width="190" height="34" rx="5"/>
<text class="s" x="365" y="77" text-anchor="middle">deserialize engine</text>
<rect class="bx" x="270" y="105" width="190" height="34" rx="5"/>
<text class="s" x="365" y="127" text-anchor="middle">set shapes + buffers</text>
<rect class="bxa" x="270" y="155" width="190" height="34" rx="5"/>
<text class="s" x="365" y="177" text-anchor="middle">enqueue work</text>
<rect class="bx" x="270" y="205" width="190" height="34" rx="5"/>
<text class="s" x="365" y="227" text-anchor="middle">read outputs</text>
<path class="ln" d="M365,89 V105"/>
<path class="ln" d="M365,139 V155"/>
<path class="ln" d="M365,189 V205"/>
<path class="la" d="M200,222 H270" marker-end="url(#r5a)"/>
<defs><marker id="r5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="235" y="240" text-anchor="middle">plan file</text>
<text class="s wa" x="20" y="285">An engine is tied to the GPU and TensorRT version that built it:</text>
<text class="s m" x="20" y="303">rebuild on every deployment target, or enable compatibility modes at a cost.</text>
</svg>
<figcaption>The build phase spends the effort once (fusing, timing kernels, choosing tactics); the runtime phase only loads and executes the frozen plan.</figcaption>
</figure>

**Portability.** By default TensorRT engines are "compatible only with the version of TensorRT used to build them", and they are also specific to the GPU architecture. Version-compatibility and hardware-compatibility modes relax this at some performance cost (https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html). Keep the ONNX as the source of truth and rebuild per target in CI.

**ONNX as the hub.** Export with a fixed opset, run `onnx.checker`, and simplify. ONNX Runtime then picks an execution provider per node: each EP implements `GetCapability()` to claim a subgraph, and the rest falls back to the next provider (https://onnxruntime.ai/docs/execution-providers/). That is why provider order matters: TensorRT first, CUDA second, CPU last.

## Lever 4: the runtime and the hardware

**Batching.** Throughput rises with batch until the GPU saturates, while per-request latency also rises. For a server, pick the largest batch that still meets the p99 target, and use queueing intuition: concurrency ~ throughput x latency (Little's law). For a camera at 30 fps, batch 1 with a tight latency budget is the only option.

**Streams and execution contexts.** Multiple CUDA streams let independent inferences overlap. TensorRT documents both directions: split one inference across auxiliary streams to cut latency, or run several contexts on their own streams to raise aggregate throughput, with the caveat that concurrent streams "share SMs, register files, L2, and DRAM bandwidth", so kernels chosen on an idle GPU may no longer be optimal (https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html).

**CUDA graphs.** Each kernel launch has CPU overhead, and a vision model with hundreds of small kernels (depthwise stacks, elementwise ops) pays it hundreds of times. A CUDA graph records the launches once and replays them as one unit: "it provides a mechanism to launch multiple GPU operations through a single CPU operation, and hence reduces the launching overheads" (https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs). It matters most for small models and small batches, exactly where launch overhead is a large fraction of the total.

**Copies.** Use pinned (page-locked) host memory and asynchronous copies so the H2D transfer overlaps with preprocessing. On Jetson, where CPU and GPU share memory, zero-copy buffers avoid a copy entirely.

**Accelerators.** Jetson's DLA is a fixed-function CNN accelerator that can run parts of a network while the GPU does something else. It is not a general GPU: it has no dynamic dimensions, supports a subset of layers, and falls back to the GPU for the rest (with a GPU-fallback mode). TensorRT's restrictions list a maximum batch of 4096, non-batch dimensions up to 8192, and 16 DLA loadables per core (https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dla-layer-restrictions.html). Use it to offload a second model or to save power, not to make one model faster.

**The hardware ladder.** Tensor cores are the reason precision matters: FP16 is 2x FP32, INT8 is 2x FP16 at peak. Edge numbers, from NVIDIA: Jetson AGX Orin "up to 275 TOPS" at 15-60 W, Orin NX up to 100 TOPS at 10-25 W, Orin Nano up to 40 TOPS at 7-15 W (https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin). Peak TOPS is a marketing number: it assumes INT8, perfect utilization and full clocks. Your model will get a fraction of it.

## Measuring: the only number that counts

An inference benchmark is a protocol, not a stopwatch. MLPerf's four scenarios exist because "how fast" is four different questions:

| Scenario | Load pattern | Metric |
| --- | --- | --- |
| SingleStream | one query at a time | 90th-percentile latency |
| Server / Interactive | Poisson arrivals, latency bound | 99th-percentile latency |
| Offline | all queries available | throughput (samples/s) |
| MultiStream | several streams at once | 99th-percentile per stream |

(MLCommons inference rules: https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)

Why percentiles: a mean of 20 ms can hide a p99 of 200 ms, and the tail is what users feel. Why warmup: the first runs include context creation, lazy kernel loading and clock ramp-up. Why lock clocks: otherwise a "faster" engine may just have run on a colder GPU.

`trtexec` reports several numbers and the docs explain the difference: throughput is inferences divided by total host wall time, while GPU compute time is the kernel time only. "If [throughput] is significantly lower than the reciprocal of GPU Compute Time, the GPU can be underutilized because of host-side overheads or data transfers" (https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html). That sentence is the whole end-to-end debugging method.

Report every benchmark with its full configuration: model, input shape, batch, precision, GPU, power mode, TensorRT/runtime version, warmup, number of runs, and whether preprocessing is included.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Four MLPerf scenarios and the metric each one reports: SingleStream reports 90th-percentile latency, Server reports 99th-percentile latency, Offline reports throughput, MultiStream reports 99th-percentile latency per stream.">
<text class="h" x="20" y="22">Four questions, four metrics</text>
<rect class="bx" x="20" y="45" width="140" height="36" rx="5"/>
<text class="s" x="90" y="68" text-anchor="middle">SingleStream</text>
<text class="s m" x="180" y="68">p90 latency, one query at a time</text>
<rect class="bx" x="20" y="95" width="140" height="36" rx="5"/>
<text class="s" x="90" y="118" text-anchor="middle">Server</text>
<text class="s m" x="180" y="118">p99 latency, Poisson arrivals</text>
<rect class="bx" x="20" y="145" width="140" height="36" rx="5"/>
<text class="s" x="90" y="168" text-anchor="middle">Offline</text>
<text class="s m" x="180" y="168">throughput, all queries ready</text>
<rect class="bx" x="20" y="195" width="140" height="36" rx="5"/>
<text class="s" x="90" y="218" text-anchor="middle">MultiStream</text>
<text class="s m" x="180" y="218">p99 per stream, several at once</text>
</svg>
<figcaption>The scenario decides the metric. Quoting a throughput number for a real-time camera product, or a single-stream latency for a batch job, answers the wrong question.</figcaption>
</figure>

## The decision path

For a vision model going to production, in order:

1. **Export to ONNX, fix the shape, simplify.** Verify numerics against PyTorch on a fixed input.
2. **Build FP16** with the target runtime. Measure end to end with the production input pipeline. This is your baseline.
3. **Profile.** Is it preprocessing, copies, the engine, or postprocess? Fix the biggest one (GPU preprocess, plugin NMS, pinned memory, CUDA graph).
4. **Try INT8 PTQ** with a representative calibration set, entropy calibration, per-channel weights. Compare per-class metrics, not just top-1.
5. **If the gap is too big, QAT** (or the PTQ fixes from the Nagel paper: equalization, bias correction, AdaRound).
6. **Only then shrink the model**: distillation, structured pruning, a cheaper architecture. These cost training, so they go last.
7. **Tune the deployment**: batch for throughput, streams for concurrency, DLA for power, and re-measure under the real power mode.

## Failure modes to recognize

- **Engine loads on the dev box, not on the device.** It was built for another GPU or TensorRT version. Rebuild, or enable compatibility mode.
- **Dynamic-shape engine is slow at small inputs.** Tactics were tuned for the OPT shape.
- **INT8 looks fine overall, one class is broken.** Check per-class recall.
- **Benchmark says 3 ms, product says 30 ms.** Preprocessing, copies, NMS or Python overhead; or the benchmark did not synchronize.
- **"Faster" run was just a colder GPU.** Lock clocks, warm up, repeat.
- **Calibration data does not match production.** Night images, odd aspect ratios, different camera.
- **FP16 overflow.** Normalization or loss in FP16; keep them in FP32.
- **Batch 1 on a datacenter GPU.** The GPU starves; use more streams or a bigger batch.
- **CPU NMS dominates.** Fuse it into the graph (for example TensorRT's EfficientNMS plugin).
- **Quantized model is "INT8" but runs FP16.** Inspect the Q/DQ nodes and the engine layer report.

## Recall

1. Why can a model with fewer FLOPs be slower than one with more?
2. Why is per-channel quantization the default for weights but per-tensor for activations?
3. What does the OPT shape in an optimization profile control?
4. Why report p99 latency instead of the mean?
5. What is the difference between the build phase and the runtime phase?

<details><summary>Answers</summary>

1. Because FLOPs ignore memory traffic. Depthwise convolutions have little data reuse, so they are memory-bound: the chip waits on DRAM instead of doing math. Arithmetic intensity, not FLOP count, predicts which limit binds.
2. Weight scales are known at build time, and a per-channel scale costs nothing at run time while protecting each output channel from an outlier. Activation scales must be computed at run time from one tensor, so they are per-tensor, and that is exactly where calibration quality matters.
3. It is the shape the builder tunes kernel tactics for. The engine accepts anything between MIN and MAX, but performance is tuned at OPT, so OPT should be the production shape.
4. The mean hides the tail, and the tail is what users experience: a 20 ms mean can coexist with a 200 ms p99. MLPerf uses p90 for SingleStream and p99 for Server and MultiStream.
5. The build phase parses the graph, fuses layers, times candidate kernels and serializes an engine; it is slow, done once per GPU and TensorRT version. The runtime phase loads that plan and executes it per request.

</details>

## Takeaways

- At batch 1, vision inference is usually memory-bound; bytes moved and kernel efficiency matter more than FLOPs.
- The order that pays: FP16, then graph/runtime work, then INT8 with validation, then model changes.
- Calibration and per-channel scaling are where INT8 accuracy is won or lost; validate per class.
- An engine is tied to its GPU and runtime version; ONNX is the portable artifact.
- Measure end to end, with warmup, locked clocks and percentiles; a number without its configuration is not a result.

## Sources

- NVIDIA TensorRT, How TensorRT Works: https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html
- NVIDIA TensorRT, Engine Compatibility: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html
- NVIDIA TensorRT, Working with Quantized Types: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html
- NVIDIA TensorRT, Quantization Workflows: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-workflows.html
- NVIDIA TensorRT, Dynamic Shapes: http://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/dynamic-shapes-basics.html
- NVIDIA TensorRT, DLA Supported Layers and Restrictions: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dla-layer-restrictions.html
- NVIDIA TensorRT, Optimizing Performance: https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html
- NVIDIA TensorRT, Performance Benchmarking: https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html
- ONNX Runtime, Execution Providers: https://onnxruntime.ai/docs/execution-providers/
- ONNX Runtime, Graph Optimizations: https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html
- MLCommons, Inference Rules: https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc
- Gholami et al., A Survey of Quantization Methods: https://arxiv.org/abs/2103.13630
- Jacob et al., Integer-Arithmetic-Only Inference: https://openaccess.thecvf.com/content_cvpr_2018/papers/Jacob_Quantization_and_Training_CVPR_2018_paper.pdf
- Krishnamoorthi, Quantizing Deep Convolutional Networks: https://arxiv.org/html/1806.08342v1
- Nagel et al., A White Paper on Neural Network Quantization: https://arxiv.org/html/2106.08295
- Sandler et al., MobileNetV2: https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.pdf
- Tan and Le, EfficientNet: https://proceedings.mlr.press/v97/tan19a/tan19a.pdf
- Hinton et al., Distilling the Knowledge: https://www.cs.toronto.edu/~hinton/absps/distillation.pdf
- NVIDIA, 2:4 structured sparsity: https://developer.nvidia.com/blog/exploiting-ampere-structured-sparsity-with-cusparselt
- Jetson Orin modules: https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin
- torchvision ResNet-50: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html
- Li et al., Inference Latency Prediction: https://qed.usc.edu/papers/li2024inference.pdf
- PyTorch, CUDA Graphs: https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs
