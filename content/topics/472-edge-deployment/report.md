# 472 — Taking the Kitchen to the Customer: Edge Deployment

**Part:** 12 MLOps › Deployment & Serving
**Status:** done
**Started:** 2026-12-22
**Method:** Primary sources (runtime docs, papers, vendor specs) → notes → report

## What we are looking at

"Edge" is not one place. It is everything between a two-dollar microcontroller and a small GPU box in the customer's building. The model is the same model you would serve in the cloud; what changes is the envelope it runs in: fixed memory, a battery or a PoE budget, no shell, no autoscaler, and a fleet you cannot ssh into.

The cloud serving material assumes a machine you can restart, scale and inspect. Edge deployment removes every one of those assumptions, so the engineering moves to different questions: does the model fit, does it run fast enough on this chip, does the battery survive, how do you update ten thousand devices, and how do you find out that one of them is wrong?

## The spectrum

| Tier | Typical hardware | Memory | Power | What runs there |
|---|---|---|---|---|
| Microcontroller | Arm Cortex-M, RISC-V MCU | KB of SRAM, MB of flash | mW | keyword spotting, wake word, anomaly detection |
| Phone | SoC with CPU, GPU, NPU | GB | a few W | camera, assistant, on-device LLM |
| Edge box | Jetson Orin, Coral Edge TPU, x86 + GPU | GB to tens of GB | 2–60 W | multi-camera analytics, robotics, local gateway |
| On-prem server | customer-owned GPU box | tens to hundreds of GB | hundreds of W | hospital, bank, factory |

The tiers differ by orders of magnitude, which is why "edge AI" is not one skill. The MCU engineer worries about 16 KB of RAM; the phone engineer worries about thermal throttling and app size; the edge-box engineer worries about power budgets and CUDA drivers.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Cloud serving sends input over a network to a shared GPU and gets the answer back. Edge serving runs the model in the same device that has the input.">
<defs><marker id="r472a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same request, two places</text>
<text class="s m" x="20" y="46">Cloud</text>
<rect class="bx" x="20" y="56" width="110" height="40" rx="6"/>
<text x="75" y="81" text-anchor="middle">Device</text>
<rect class="bx" x="340" y="56" width="120" height="40" rx="6"/>
<text x="400" y="81" text-anchor="middle">Shared GPU</text>
<path class="ln" d="M130,76 H340" marker-start="url(#r472a)" marker-end="url(#r472a)"/>
<text class="s m" x="235" y="68" text-anchor="middle">network + queue</text>
<text class="s m" x="20" y="124">round trip + cold start</text>
<rect class="bxo" x="20" y="144" width="440" height="44" rx="6"/>
<text x="36" y="163">Device</text>
<text class="s m" x="36" y="180">input → model → answer, all local</text>
</svg>
<figcaption>Cloud serving puts the network and a shared GPU between the input and the answer; edge serving puts the model in the same box as the input.</figcaption>
</figure>

Why move the kitchen at all:

- **Latency.** A network round trip plus queueing plus cold start is often larger than the inference itself. A camera at 30 fps or a wake word cannot wait for the network.
- **Bandwidth.** Video is megabytes per second per camera. Run the model at the source and send events, not frames.
- **Privacy and regulation.** Health, voice, camera and documents can stay on the device. Apple's Private Cloud Compute is the hybrid answer: on-device when it fits, a hardened server when it does not. Apple Intelligence ships a ~3B on-device model plus a larger server model.
- **Offline.** Cars, factories, farms, hospitals with flaky Wi-Fi.
- **Cost.** Per-inference cloud cost times billions of inferences is real money; a fixed device is cheaper at scale.
- **Data locality.** Some data cannot legally leave the building.

What you pay: capital cost, a fleet to manage, thermal and power limits, fixed memory, long release cycles, and no autoscaler.

## The constraint that rules everything: memory

MCUNet states the scale plainly: microcontroller memory is **2–3 orders of magnitude smaller** than on phones. A phone has gigabytes of DRAM; an MCU has kilobytes of SRAM and maybe a megabyte of flash. That is roughly the same gap again as between a phone and a GPU server.

The energy hierarchy explains why memory dominates:

| Operation | Energy |
|---|---|
| 32-bit integer add | 0.1 pJ |
| 32-bit float add | 0.9 pJ |
| 32-bit SRAM read | 5 pJ |
| 32-bit DRAM read | 640 pJ |

(from Horowitz, *Computing's Energy Problem*, ISSCC 2014)

One DRAM read costs about 6,400 integer adds. Arithmetic is nearly free; moving weights and activations is what costs time and battery. Every edge technique is therefore a memory technique: fewer bits per weight, fewer weights, better data reuse, and a working set that stays in SRAM.

## The runtime stack

Every edge deployment is the same four layers, whatever the logo:

1. **Model file / IR.** `.tflite` (LiteRT flatbuffer), `.pte` (ExecuTorch), `.onnx`, `.mlpackage` (Core ML), `.gguf` (llama.cpp), `.param` + `.bin` (ncnn).
2. **Runtime.** Loads the graph, plans memory, dispatches kernels, manages inputs and outputs.
3. **Delegates / execution providers.** The plugins that map subgraphs to hardware: CPU (XNNPACK, CMSIS-NN, Arm Compute Library), GPU (Vulkan, Metal, OpenCL), NPU/DSP (Qualcomm QNN, Apple Core ML / Neural Engine, Arm Ethos-U, ArmNN, MediaTek, Samsung, Rockchip RKNPU).
4. **Hardware.** CPU cores, GPU, NPU, DSP, MCU.

The key mechanism is **partitioning**: the compiler walks the graph, marks the ops the target can run, and splits the model into supported subgraphs (handed to the accelerator) and the rest (CPU fallback). Fallback is not free: each boundary costs a tensor copy, a synchronization, and possibly a layout conversion. A "NPU-supported" model can be slower than pure CPU if it ping-pongs between the two.

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="A trained model is exported and lowered to a graph, partitioned by what the target supports into an accelerator subgraph and a CPU fallback, serialized with weights, and loaded by the device runtime.">
<defs><marker id="r472b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="100" y="28" width="280" height="40" rx="6"/>
<text x="240" y="53" text-anchor="middle">Trained model (PyTorch, ONNX)</text>
<path class="ln" d="M240,68 V92" marker-end="url(#r472b)"/>
<rect class="bx" x="100" y="92" width="280" height="40" rx="6"/>
<text x="240" y="117" text-anchor="middle">Export + lower to a graph</text>
<path class="ln" d="M240,132 V156" marker-end="url(#r472b)"/>
<rect class="bxa" x="100" y="156" width="280" height="40" rx="6"/>
<text x="240" y="181" text-anchor="middle">Partition for the target</text>
<path class="ln" d="M200,196 V210 H130 V222" marker-end="url(#r472b)"/>
<path class="ln" d="M280,196 V210 H350 V222" marker-end="url(#r472b)"/>
<rect class="bxo" x="30" y="222" width="200" height="44" rx="6"/>
<text x="130" y="241" text-anchor="middle">NPU / DSP subgraph</text>
<text class="s m" x="130" y="258" text-anchor="middle">delegate or EP</text>
<rect class="bxw" x="250" y="222" width="200" height="44" rx="6"/>
<text x="350" y="241" text-anchor="middle">CPU fallback</text>
<text class="s m" x="350" y="258" text-anchor="middle">unsupported ops</text>
<path class="ln" d="M130,266 V278 H200 V290" marker-end="url(#r472b)"/>
<path class="ln" d="M350,266 V278 H280 V290" marker-end="url(#r472b)"/>
<rect class="bx" x="100" y="290" width="280" height="40" rx="6"/>
<text x="240" y="315" text-anchor="middle">Program + weights → runtime</text>
</svg>
<figcaption>The edge compiler decides which part of the graph runs on the accelerator and which falls back to the CPU; the runtime then executes the mixed program.</figcaption>
</figure>

The Android NNAPI story is the cautionary tale. NNAPI was the OS-level abstraction over vendor accelerators (C API, Android 8.1+, API level 27), meant as a base layer for frameworks such as TensorFlow Lite. It was **deprecated in Android 15**, with Google pointing performance-critical workloads at alternatives such as the LiteRT GPU runtime. OS-level abstraction layers move slower than the hardware they abstract. Durable deployments keep a portable CPU path and treat the accelerator as an optimization, not a requirement.

## Runtimes in practice

| Runtime | Model format | Where it runs | Backends |
|---|---|---|---|
| LiteRT (Google, formerly TensorFlow Lite) | `.tflite` | Android, iOS, web, desktop, IoT | CPU, GPU, NPU |
| LiteRT for Microcontrollers | `.tflite` subset | MCUs | CMSIS-NN, reference kernels |
| ExecuTorch (PyTorch) | `.pte` | phones to embedded and MCU | XNNPACK, Vulkan, Qualcomm, MediaTek, Arm, Samsung, Core ML, Cadence, Ethos-U, NXP |
| ONNX Runtime | `.onnx` | mobile, desktop, server, edge | NNAPI, Core ML, QNN, OpenVINO, XNNPACK, ACL, ArmNN, RKNPU |
| Core ML (Apple) | `.mlpackage` | iOS, macOS, watchOS, visionOS | CPU, GPU, Neural Engine |
| ncnn (Tencent) | `.param` + `.bin` | mobile, desktop | ARM NEON, Vulkan, int8/fp16 |
| llama.cpp | `.gguf` | desktop, mobile, embedded | CPU, CUDA, Metal, Vulkan, more |
| MLC LLM | compiled library + weights | iOS, Android, web, desktop | TVM-compiled per target |

Two families: **general runtimes** (LiteRT, ExecuTorch, ONNX Runtime, Core ML) that serve many model types, and **LLM engines** (llama.cpp, MLC, LiteRT-LM) that specialize in autoregressive decode and KV cache management.

LiteRT's NPU path is worth noting: it offers both ahead-of-time compilation and on-device (JIT) compilation, and promises a unified interface so the app does not talk to each vendor's compiler and runtime directly. That is the same value proposition NNAPI had, now at the framework level.

## TinyML: the far end of the spectrum

LiteRT for Microcontrollers states the constraints cleanly: the core runtime **fits in 16 KB on an Arm Cortex-M3**, needs **no operating system**, **no standard C/C++ libraries**, and **no dynamic memory allocation**. C++17 subset, 32-bit targets, a limited op set, no on-device training.

That is a different programming model from "mobile":

- Static memory: everything is an arena sized at build time.
- No threads, no OS: the inference loop is the program.
- Flash holds weights, SRAM holds activations: the fit is the design.
- Cross-compilation and flashing are the deployment: OTA is rare and expensive.

MCUNet showed what co-design buys. With TinyNAS for the architecture and TinyEngine for the runtime, it pushed ImageNet top-1 past 70% on a commercial MCU, using **3.5× less SRAM and 5.7× less Flash** than a quantized MobileNetV2 at comparable accuracy; TinyEngine used **4.8× less memory** and ran **1.7–3.3× faster** than TF-Lite Micro with CMSIS-NN.

CMSIS-NN is the ARM library under much of this: int8/int16 kernels for Cortex-M, using the DSP extension and, on newer cores, Helium/MVE, designed to be bit-exact with the reference kernels.

MLPerf Tiny is the benchmark that keeps the claims honest: single-stream latency (and optional energy) on CIFAR-10 ResNet, visual wake words (MobileNet), keyword spotting (DS-CNN), anomaly detection and streaming wake word.

## Making the model fit

The funnel, in the order that usually pays:

1. **Architecture.** Start with something designed for the budget: MobileNetV2 (inverted residuals, linear bottlenecks), MobileNetV4 (Universal Inverted Bottleneck, Mobile MQA; MNv4-Hybrid-Large reaches 87% ImageNet at 3.8 ms on a Pixel 8 Edge TPU), or an MCU-scale family from MCUNet.
2. **Pruning.** Remove weights (unstructured) or whole channels and heads (structured). Unstructured sparsity becomes speed only if the runtime has sparse kernels; otherwise it saves size alone.
3. **Quantization.** The biggest lever. int8 integer-only inference (Jacob et al., 2018) keeps accumulators in int32 and runs on integer ALUs. Post-training quantization needs calibration data; quantization-aware training recovers more accuracy. For LLMs, weight-only 4-bit is the norm.
4. **Distillation.** Train a small student to mimic a big teacher. DistilBERT: **40% smaller, 60% faster, 97% of BERT's language understanding**.
5. **Compression coding.** Huffman or entropy coding on top, if the runtime supports it.
6. **Graph and runtime optimization.** Operator fusion, constant folding, layout choices, memory reuse.

Deep Compression (Han et al., 2015) is the canonical composition: prune, train quantization, then Huffman coding. It gave **35–49× storage reduction** (AlexNet 240 MB → 6.9 MB; VGG-16 552 MB → 11.3 MB), **3–4× layerwise speedup** and **3–7× energy efficiency**.

For LLMs the compression is weight-only and mostly post-training:

- **GPTQ** (2022): one-shot 3–4 bit quantization using approximate second-order information; a 175B model quantized in about 4 GPU hours; 3.25× (A100) and 4.5× (A6000) end-to-end speedup over FP16.
- **AWQ** (2023): protect the roughly 1% of weight channels that matter most, identified from activation statistics; TinyChat runs 4-bit on device with more than 3× speedup over Hugging Face FP16 on desktop and mobile GPUs, including a 70B Llama-2 on a mobile GPU.
- **Flash paging** (LLM in a flash, 2023): run a model up to **2× DRAM size** by streaming weights from flash with windowing and row-column bundling; **4–5× CPU** and **20–25× GPU** speedup over naive loading.

Quantization is not free. It changes numerics, can hurt rare classes or long-tail tokens, and interacts with the hardware (some NPUs support only specific per-channel or per-tensor schemes). Measure accuracy on the device's real distribution, not just perplexity.

## The roofline: why TOPS lies

Peak TOPS is the marketing number. What you actually get is:

```
attainable FLOP/s = min(peak FLOP/s, arithmetic intensity × memory bandwidth)
```

Arithmetic intensity is FLOPs per byte moved. Plotted on log-log axes it gives the roofline (Williams, Waterman, Patterson, 2009): a diagonal bandwidth limit, a flat compute ceiling, and a ridge where they meet. Every operator lands somewhere under the roof.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Roofline on log-log axes. A diagonal memory-bandwidth limit rises to a flat compute ceiling. Depthwise convolution and LLM decode sit low on the diagonal, so they are memory-bound; a large dense GEMM sits under the flat ceiling, so it is compute-bound.">
<defs><marker id="r472c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M80,200 H450" marker-end="url(#r472c)"/>
<path class="ln" d="M80,200 V30" marker-end="url(#r472c)"/>
<path class="gr" d="M151,200 V206 M267,200 V206 M384,200 V206"/>
<text class="s m" x="151" y="220" text-anchor="middle">1</text>
<text class="s m" x="267" y="220" text-anchor="middle">10</text>
<text class="s m" x="384" y="220" text-anchor="middle">100</text>
<text class="s m" x="265" y="240" text-anchor="middle">arithmetic intensity (FLOP/byte)</text>
<path class="gr" d="M80,158 H74 M80,78 H74"/>
<text class="s m" x="70" y="162" text-anchor="end">1</text>
<text class="s m" x="70" y="82" text-anchor="end">10</text>
<text class="s m" transform="rotate(-90 20 120)" x="20" y="120" text-anchor="middle">performance (TOPS)</text>
<path class="la" d="M116,182 L303,54 H440"/>
<circle class="fa" cx="151" cy="172" r="4"/>
<text class="s" x="161" y="176">depthwise conv</text>
<circle class="fa" cx="186" cy="145" r="4"/>
<text class="s" x="196" y="149">LLM decode</text>
<circle class="fa" cx="384" cy="60" r="4"/>
<text class="s" x="384" y="46" text-anchor="middle">big GEMM</text>
</svg>
<figcaption>Under the diagonal, bandwidth limits you; under the flat top, compute does. Depthwise convolutions and LLM decode have little reuse, so they sit far left and use a small fraction of peak TOPS.</figcaption>
</figure>

Depthwise convolutions and LLM decode are far left: few FLOPs per weight byte, so they are memory-bound and run at a small fraction of peak TOPS. Big dense GEMMs and prefill are far right: compute-bound, where TOPS matters. This is why a 4 TOPS Edge TPU can run MobileNetV2 in 2.6 ms while a "100 TOPS" part may not be faster on the same model. Utilization depends on the operator mix, the memory system and the compiler.

## Serving on a device is different

The word "serving" still applies, but the shape changes:

- **No cross-user batching.** One user, one device. Batching happens only across frames or tokens within a request. Latency is the product.
- **Cold start matters.** Loading weights, initializing the delegate, compiling the NPU graph and warming up can take from 100 ms to seconds. Keep the session alive.
- **Memory is fixed and shared.** The OS, the app, the camera and the model compete. Peak memory, not average, decides whether you get killed.
- **Heterogeneity is brutal.** The same app runs on hundreds of SoC, GPU and NPU combinations. You need fallbacks and a device farm.
- **Thermal throttling.** Peak for ten seconds and sustained for ten minutes are two different numbers. Benchmark the sustained one.
- **No shell.** Telemetry is opt-in, sampled and privacy-reviewed. Crash reports and aggregate metrics are often all you get.
- **The model is in the attacker's hands.** Membership inference (Shokri et al., 2017) and model extraction (Tramèr et al., 2016) are real. Sign and encrypt models if IP matters; keep sensitive data out of the model.

For LLMs, add **KV cache** management: weights are fixed, but the cache grows with context, and decode reads all weights per token (memory-bound again). Prefill is a big GEMM (compute-bound); decode is a stream of skinny GEMVs.

## The fleet: shipping, updating, watching

Deployment does not end at "it runs on my phone". It is a loop:

1. Build, convert, quantize, sign.
2. Package: app store for phones, firmware image for devices.
3. Roll out in rings: internal → 1% → 10% → 100%.
4. Collect telemetry: crashes, latency, memory, accuracy samples, drift.
5. Roll back or re-release.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="A rollout loop: build and sign, canary 1 percent, wide rollout, monitor, with a dashed telemetry path back to the build step.">
<defs><marker id="r472d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Rollout rings</text>
<rect class="bx" x="20" y="40" width="96" height="44" rx="6"/>
<text class="s" x="68" y="66" text-anchor="middle">Build + sign</text>
<rect class="bx" x="136" y="40" width="96" height="44" rx="6"/>
<text class="s" x="184" y="66" text-anchor="middle">Canary 1%</text>
<rect class="bx" x="252" y="40" width="96" height="44" rx="6"/>
<text class="s" x="300" y="66" text-anchor="middle">Wide rollout</text>
<rect class="bxo" x="368" y="40" width="92" height="44" rx="6"/>
<text class="s" x="414" y="66" text-anchor="middle">Monitor</text>
<path class="ln" d="M116,62 H136" marker-end="url(#r472d)"/>
<path class="ln" d="M232,62 H252" marker-end="url(#r472d)"/>
<path class="ln" d="M348,62 H368" marker-end="url(#r472d)"/>
<path class="ln dash" d="M414,84 V120 H68 V84" marker-end="url(#r472d)"/>
<text class="s m" x="240" y="138" text-anchor="middle">telemetry: crashes · latency · memory · sampled accuracy</text>
<text class="s m" x="240" y="166" text-anchor="middle">roll back before the fleet notices</text>
</svg>
<figcaption>Deployment is a control loop, not a release: a small ring goes first, telemetry comes back, and the next ring only opens if the numbers hold.</figcaption>
</figure>

Phones use app stores. Devices use OTA. Android's A/B (seamless) updates are the reference design: two slots, the running system keeps working while the other slot is written, the device reboots into the new slot, and if it fails to boot it rolls back to the old one. `update_engine`, the `boot_control` HAL and dm-verity make it safe. The lesson generalizes: never ship an update that can brick a remote device.

The management layer is hard, and the market reflects it: **SageMaker Edge Manager was discontinued on April 26, 2024**, after offering packaging, signing, fleet deployment and sampled drift monitoring. Device vendors (Android Enterprise, Apple MDM), fleet platforms and homegrown tools fill the gap.

## Benchmarks: measure the right thing

Report, for the target device:

- Latency p50 / p95 / p99, cold and warm.
- Throughput (frames/s, tokens/s) and batch shape.
- Energy per inference (or average power), sustained after thermal soak.
- Peak memory and model size on disk.
- Accuracy before and after quantization on a real eval set.

The standard suites:

- **MLPerf Mobile**: Llama 3.1 8B, Llama 3.2 3B, Stable Diffusion 1.5, Mobile-BERT, MobileDet, EDSR, MobileNetV4, MobileNetEdgeTPU, DeepLabV3+, SSD-MobileNetV2, MOSAIC.
- **MLPerf Tiny**: CIFAR-10 ResNet, visual wake words, keyword spotting, anomaly detection, streaming wake word; latency and optional energy.

Vendor numbers are best-case, single-model, often on a devkit with a fan:

- Coral Edge TPU: **4 TOPS at 2 TOPS/W**. MobileNetV2 224 runs **2.6 ms** on Edge TPU vs **51 ms** on a desktop CPU vs **122 ms** on an embedded CPU.
- NVIDIA Jetson Orin: **40 TOPS** (Orin Nano, 7–15 W), **100 TOPS** (Orin NX, 10–25 W), **275 TOPS** (AGX Orin, 15–60 W). The Orin Nano Super dev kit is rated 67 TOPS at 25 W.

## Choosing a tier

- **Always-on, tiny, mW budget** → MCU.
- **Battery, camera or audio, a few GB** → phone NPU.
- **Multi-camera, robotics, local LLM, wired power** → Jetson / Edge TPU / x86 + GPU.
- **Elastic, big model, no privacy constraint** → cloud.
- **Both** → hybrid: a small on-device model for the common case, escalation to a hardened cloud path for the hard case (the Apple Private Cloud Compute pattern).
- **Training without collecting data** → federated learning: devices train locally and only updates are aggregated (McMahan et al., FedAvg; 10–100× fewer communication rounds than synchronized SGD).

## Failure modes to plan for

- Runs in the emulator, fails on device: unsupported op, memory, driver.
- Accuracy drop after quantization: no per-channel scales, no QAT, bad calibration set.
- Slower with the NPU: partition boundaries and tensor copies.
- App size limits: stores and firmware partitions.
- Thermal throttle after 30 s: the demo was fast, the product is not.
- OS update breaks the accelerator: keep the CPU path.
- Cannot update the model: design the update path before shipping.
- Fleet drift with no telemetry: you find out from users.

## Sources

- LiteRT: https://ai.google.dev/edge/litert
- LiteRT for Microcontrollers: https://ai.google.dev/edge/litert/microcontrollers/overview
- LiteRT NPU acceleration: https://ai.google.dev/edge/litert/next/npu
- ExecuTorch: https://docs.pytorch.org/executorch/stable/index.html
- ONNX Runtime execution providers: https://onnxruntime.ai/docs/execution-providers/
- Android NNAPI: https://developer.android.com/ndk/guides/neuralnetworks
- Android A/B updates: https://source.android.com/docs/core/ota/ab
- Coral Edge TPU benchmarks: https://coral.ai/docs/edgetpu/benchmarks/
- NVIDIA Jetson Orin: https://developer.nvidia.com/embedded/jetson-orin
- Apple Intelligence foundation models: https://machinelearning.apple.com/research/apple-intelligence-foundation-language-models
- MLC LLM: https://llm.mlc.ai/docs/
- ncnn: https://github.com/Tencent/ncnn
- llama.cpp: https://github.com/ggml-org/llama.cpp
- CMSIS-NN: https://github.com/ARM-software/CMSIS-NN
- MLPerf Mobile: https://mlcommons.org/benchmarks/inference-mobile/
- MLPerf Tiny: https://mlcommons.org/benchmarks/inference-tiny/
- SageMaker Edge Manager: https://docs.aws.amazon.com/sagemaker/latest/dg/edge.html
- MobileNetV2: https://arxiv.org/abs/1801.04381
- MobileNetV4: https://arxiv.org/abs/2404.10518
- MCUNet: https://arxiv.org/abs/2007.10319
- Integer-only quantization: https://arxiv.org/abs/1712.05877
- DistilBERT: https://arxiv.org/abs/1910.01108
- Deep Compression: https://arxiv.org/abs/1510.00149
- AWQ: https://arxiv.org/abs/2306.00978
- GPTQ: https://arxiv.org/abs/2210.17323
- LLM in a flash: https://arxiv.org/abs/2312.11514
- Federated learning: https://arxiv.org/abs/1602.05629
- Membership inference: https://arxiv.org/abs/1609.02943
- Model extraction: https://arxiv.org/abs/1610.05820
- Horowitz, *Computing's Energy Problem* (ISSCC 2014)
- Williams, Waterman, Patterson, *Roofline* (CACM 2009)
