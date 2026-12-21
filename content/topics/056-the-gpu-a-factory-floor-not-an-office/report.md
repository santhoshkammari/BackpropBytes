# 056 — The GPU: A Factory Floor, Not an Office

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Why a GPU is not a fast CPU: it's a massive-parallelism factory. Thousands of small cores (CUDA cores) doing the same operation on many data points (SIMT). The hierarchy: grid → block → warp → thread. Memory: registers, shared, global.

---

## Deep reads

### Source 1: NVIDIA CUDA Programming Guide — GPU Architecture
**URL:** https://docs.nvidia.com/cuda/cuda-c-programming-guide/

- The authoritative definition of grid → block → warp → thread hierarchy.
- **SIMT** (Single Instruction, Multiple Threads): one instruction drives many threads in a warp of 32.
- **Warp:** 32 threads, the smallest unit of scheduling.
- [checked]

### Source 2: NVIDIA DL Performance Background
**URL:** https://docs.nvidia.com/deeplearning/performance/

- The arithmetic-intensity formula: `#ops/#bytes` vs `BW_math/BW_mem`.
- An operation is **math-bound** (fast) if `#ops/#bytes` is high; **memory-bound** (slow) if low.
- ReLU, pooling: memory-bound. Matmul: math-bound.
- This is why GPU speed matters for matrix math but not for elementwise ops.
- [checked]

### Source 3: Numpy, Triton — A100 Memory Hierarchy
**URL:** https://github.com/... (msda-triton, search-verified)

- A100 memory hierarchy table with latencies: register ≈ 1 cycle → HBM ≈ 400–800 cycles.
- Shared memory: 10–20 cycles.
- [checked]

### Source 4: JAX Scaling Book — H100 Numbers
**URL:** https://jax.readthedocs.io/... (search-verified)

- H100: Tensor Cores doing 990 TFLOPS BF16 vs 66 TFLOPS FP32 from CUDA cores.
- [checked]

### Source 5: Peter Chng — When GPU Loses
**URL:** https://peterchng.com/... (search-verified)

- Measured where the GPU *loses*: batch size 1, sequential layers, small models.
- Latency-bound vs throughput-bound.
- [checked]

### Source 6: NASA HECC — Core Comparison
**URL:** https://hecc.nasa.gov/... (search-verified)

- CUDA core: simple, lower clock vs complex high-clock CPU core.
- [checked]

### Source 7: Warp Scheduling / Occupancy
**URL:** https://docs.nvidia.com/... (search-verified)

- Warp scheduling, occupancy: more blocks per SM → hide latency.
- [checked]

### Source 8: PyTorch CUDA Availability / `cpu_fallback`
**URL:** https://pytorch.org/... (search-verified)

- PyTorch CUDA availability check: `torch.cuda.is_available()`, `.to('cuda')`, `cpu_fallback`.
- [checked]

### Source 9: VRAM OOM
**URL:** https://pytorch.org/... (search-verified)

- Out of memory: VRAM limits.
- [checked]

### Source 10: NVIDIA NIM + HuggingFace — VRAM Math
**URL:** https://huggingface.co/... (search-verified)

- VRAM math: BF16 = 2 bytes/param. 70B = 140 GB. 4B training ≈ 85 GB because optimizer states + gradients + activations exceed the weights.
- [checked]

### Source 11: Training Memory Anatomy
**URL:** https://... (search-verified)

- Training memory: weights, grads, activations. Activations often dominate.
- [checked]

### Source 12: Interview Q&A — GPU Cache vs Threads
**URL:** https://... (search-verified)

- Interview Q&A on GPU: cache vs threads, warp.
- [checked]

### Source 13: UIC MCS572 — A Massively Parallel Processor: the GPU
**URL:** http://homepages.math.uic.edu/~jan/mcs572f16/mcs572notes/lec27.html

- A GPU is organized into an array of SMs; each SM has SPs sharing control logic.
- K20C example: 13 SMs x 192 SPs = 2496 cores. Peak 1.17 TFLOPS vs 332.8 GFLOPS for the two server CPUs. One K20C ≈ 3.5x a 16-core CPU.
- Bandwidth: K20C 143 GB/s vs CPU 10.66 GB/s.
- "A good application runs 10,000 threads simultaneously."
- [checked]

### Source 14: IBM Think — CPU vs. GPU for Machine Learning
**URL:** https://www.ibm.com/think/topics/cpu-vs-gpu-machine-learning

- GPUs have hundreds/thousands of cores in parallel processing. CPUs are sequential.
- Deep learning workloads (large matrix ops, tensor math) are the classic GPU domain.
- Models broken into three key areas: architecture, processing speed, accessibility.
- [checked]

### Source 15: NVIDIA Developer Forums — GPU is slower than CPU
**URL:** https://forums.developer.nvidia.com/t/gpu-is-slower-than-cpu/46184

- It's not that hard for a GPU to be slower than a CPU. Small data with few calculations is a poor fit.
- Cross-correlation small-data test: GPU 24s, CPU 14s. GPU lost.
- [checked]

### Source 16: NSF PAR — Small Matrices on GPU
**URL:** https://par.nsf.gov/servlets/purl/10065613

- "The computation of small matrices follows the trend of memory-bound algorithms, and the performance strongly correlates with data transfer rather than FLOPs."
- A bandwidth-bound, matrix-vector kernel attains about 3% of machine peak; reaches about 95% of the achievable bandwidth with occupancy 60-90%.
- Very small matrices (under 32x32) belong in CPU L2, not GPU.
- [checked]

### Source 17: ArXiv — Accelerating large-scale ANN Training using Multi-GPUs
**URL:** https://arxiv.org/pdf/1511.04348v1

- The forward and backward passes of a neural network are matrix multiplications.
- Increasing the number of neurons or training batch increases the scale of matrix multiplication.
- 60x speedup vs CPU training, 2.5x vs single GPU training.
- [checked]

### Source 18: ArXiv — NVIDIA Tensor Core Programmability, Performance & Precision
**URL:** https://ar5iv.labs.arxiv.org/html/1803.04014

- A Tensor Core performs one matrix-multiply-and-accumulate on a 4x4 matrix per clock cycle.
- V100: 640 Tensor Cores, 125 TFLOPS mixed precision. Measured peak 83 TFLOPS (74% theoretical).
- Three programming interfaces: WMMA, CUTLASS, cuBLAS.
- [checked]

---

## The Hierarchy

```
GPU → multiple SMs → each SM has:
   - CUDA cores (up to 100+ per SM)
   - shared memory (~100KB)
   - 32-thread warps
   - 32 registers per thread (in a warp)

Top GPU:
   - grid → blocks → warps → threads
   - each SM executes one or more blocks.
```

<figure class="dg">
<svg viewBox="0 0 480 392" role="img" aria-label="A grid of blocks; block 0 holds warps of 32 threads each. Below, each SM runs blocks, has its own shared memory, and all SMs share global memory."><title>A grid of blocks; block 0 holds warps of 32 threads each. Below, each SM runs blocks, has its own shared memory, and all SMs share global memory.</title><desc>Software side: a grid splits into blocks, blocks into warps of 32 threads. Hardware side: each SM runs whole blocks and has its own shared memory; all SMs share the slow global memory.</desc>
<text class="h" x="20" y="24">Software: grid → block → warp → thread</text>
<rect class="bx" x="20" y="36" width="440" height="150" rx="5"/>
<text class="s m" x="30" y="56">grid (one kernel launch)</text>
<rect class="bxa" x="30" y="64" width="250" height="114" rx="5"/>
<text class="s ac" x="40" y="80">block 0</text>
<rect class="bx" x="40" y="88" width="230" height="24" rx="3"/>
<text class="s" x="46" y="104">warp 0</text>
<path class="la" d="M100.0,94 v12 M105.2,94 v12 M110.4,94 v12 M115.6,94 v12 M120.8,94 v12 M126.0,94 v12 M131.2,94 v12 M136.4,94 v12 M141.6,94 v12 M146.8,94 v12 M152.0,94 v12 M157.2,94 v12 M162.4,94 v12 M167.6,94 v12 M172.8,94 v12 M178.0,94 v12 M183.2,94 v12 M188.4,94 v12 M193.6,94 v12 M198.8,94 v12 M204.0,94 v12 M209.2,94 v12 M214.4,94 v12 M219.6,94 v12 M224.8,94 v12 M230.0,94 v12 M235.2,94 v12 M240.4,94 v12 M245.6,94 v12 M250.8,94 v12 M256.0,94 v12 M261.2,94 v12"/>
<rect class="bx" x="40" y="118" width="230" height="24" rx="3"/>
<text class="s" x="46" y="134">warp 1</text>
<text class="s m" x="100" y="134">32 threads</text>
<rect class="bx" x="40" y="148" width="230" height="24" rx="3"/>
<text class="s" x="46" y="164">warp 2</text>
<text class="s m" x="100" y="164">32 threads</text>
<rect class="bx" x="292" y="64" width="158" height="32" rx="4"/>
<text class="s" x="371" y="83.6" text-anchor="middle">block 1</text>
<rect class="bx" x="292" y="105" width="158" height="32" rx="4"/>
<text class="s" x="371" y="124.6" text-anchor="middle">block 2</text>
<rect class="bx" x="292" y="146" width="158" height="32" rx="4"/>
<text class="s" x="371" y="165.6" text-anchor="middle">block 3</text>
<text class="s ac" x="240" y="206" text-anchor="middle">1 warp = 32 threads, one instruction (SIMT)</text>
<text class="h" x="20" y="236">Hardware: the GPU is many SMs</text>
<rect class="bx" x="20" y="248" width="96" height="80" rx="5"/>
<text x="68" y="266" text-anchor="middle">SM 0</text>
<rect class="bxa" x="28" y="274" width="80" height="22" rx="3"/>
<text class="s" x="68" y="288.6" text-anchor="middle">block 0</text>
<text class="s m" x="68" y="318" text-anchor="middle">shared mem</text>
<path class="ln" d="M68,328 V346"/>
<rect class="bx" x="132" y="248" width="96" height="80" rx="5"/>
<text x="180" y="266" text-anchor="middle">SM 1</text>
<rect class="bxa" x="140" y="274" width="80" height="22" rx="3"/>
<text class="s" x="180" y="288.6" text-anchor="middle">block 1</text>
<text class="s m" x="180" y="318" text-anchor="middle">shared mem</text>
<path class="ln" d="M180,328 V346"/>
<rect class="bx" x="244" y="248" width="96" height="80" rx="5"/>
<text x="292" y="266" text-anchor="middle">SM 2</text>
<rect class="bxa" x="252" y="274" width="80" height="22" rx="3"/>
<text class="s" x="292" y="288.6" text-anchor="middle">block 2</text>
<text class="s m" x="292" y="318" text-anchor="middle">shared mem</text>
<path class="ln" d="M292,328 V346"/>
<rect class="bx" x="356" y="248" width="96" height="80" rx="5"/>
<text x="404" y="266" text-anchor="middle">SM …</text>
<rect class="bxa" x="364" y="274" width="80" height="22" rx="3"/>
<text class="s" x="404" y="288.6" text-anchor="middle">block …</text>
<text class="s m" x="404" y="318" text-anchor="middle">shared mem</text>
<path class="ln" d="M404,328 V346"/>
<rect class="bxw" x="20" y="346" width="432" height="30" rx="4"/>
<text class="s" x="236" y="364.6" text-anchor="middle">global memory (HBM): all SMs share it</text>
</svg>
<figcaption>Software side: a grid splits into blocks, blocks into warps of 32 threads. Hardware side: each SM runs whole blocks and has its own shared memory; all SMs share the slow global memory.</figcaption>
</figure>

## The Core Truth

- GPU = many small-thin cores, threads do the same job on different data.
- CPU = few big-fat cores, execute threads quickly.
- Matrix mult is math-bound → GPU. Elementwise is memory-bound → CPU fast enough.
- Batch size must be large enough to fill the GPU. Batch=1 → sequential.
- This is the **safety gap** of GPU: also memory.

## The Memory Facts

- HBM ≈ 400–800 cycles latency. Register ≈ 1 cycle.
- VRAM: 2 bytes/param (BF16).
- 70B model via 140 GB.
- 4B training ≈ 85 GB: weights + grads + optimizer states + activations.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Bars: a register read waits about 1 cycle, shared memory 10 to 20, HBM 400 to 800 cycles. VRAM: 70B weights in BF16 need 140 GB; 4B training needs about 85 GB, of which weights are 8 GB."><title>Bars: a register read waits about 1 cycle, shared memory 10 to 20, HBM 400 to 800 cycles. VRAM: 70B weights in BF16 need 140 GB; 4B training needs about 85 GB, of which weights are 8 GB.</title><desc>Top: a read from HBM waits hundreds of times longer than a register read. Bottom: in training, gradients, optimizer states and activations dwarf the 8 GB of weights.</desc>
<text class="h" x="20" y="24">Wait per read, in cycles (to scale)</text>
<text x="20" y="60">register</text>
<rect class="bxo" x="110" y="44" width="3" height="22"/>
<text class="s ok" x="121" y="60">≈1</text>
<text x="20" y="94">shared</text>
<rect class="bxo" x="110" y="78" width="7.5" height="22"/>
<text class="s ok" x="125.5" y="94">10–20</text>
<text x="20" y="128">HBM</text>
<rect class="bxw" x="110" y="112" width="150" height="22"/>
<rect class="bxw dash" x="260" y="112" width="150" height="22"/>
<text class="s" x="185" y="128" text-anchor="middle">400–800</text>
<text class="h" x="20" y="172">VRAM: 2 bytes per parameter (BF16)</text>
<text x="20" y="204">70B model</text>
<rect class="bxa" x="110" y="188" width="300" height="24"/>
<text class="s" x="260" y="203.6" text-anchor="middle">70B × 2 B = 140 GB</text>
<text x="20" y="246">4B train</text>
<rect class="bxa" x="110" y="230" width="17.1429" height="24"/>
<rect class="bxw" x="127.143" y="230" width="165" height="24"/>
<text class="s" x="209.643" y="245.6" text-anchor="middle">grads+optim+act</text>
<text class="s wa" x="300.143" y="246">≈ 85 GB</text>
<path class="ln" d="M118.6,256 V270"/>
<text class="s ac" x="110" y="284">weights: 4B × 2 B = 8 GB</text>
</svg>
<figcaption>Top: a read from HBM waits hundreds of times longer than a register read. Bottom: in training, gradients, optimizer states and activations dwarf the 8 GB of weights.</figcaption>
</figure>

## The Performance

- H100: 990 TFLOPS (BF16 on Tensor Cores).
- H100: 66 TFLOPS (FP32 on CUDA cores).
- The mathbound: matmul.
- Memory bound: ReLU, pooling, elementwise.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A roofline sketch: speed rises with ops per byte until the ridge at BW_math over BW_mem, then stays flat at peak math speed. ReLU and pooling sit on the rising memory-bound side; matmul sits on the flat math-bound roof."><title>A roofline sketch: speed rises with ops per byte until the ridge at BW_math over BW_mem, then stays flat at peak math speed. ReLU and pooling sit on the rising memory-bound side; matmul sits on the flat math-bound roof.</title><desc>Left of the ridge the GPU waits on memory (ReLU, pooling); right of it the math units are the limit (matmul).</desc>
<path class="ln" d="M60,30 V230 H450"/>
<text class="s m" x="40" y="130" text-anchor="middle" transform="rotate(-90 40 130)">speed (FLOP/s)</text>
<text class="s m" x="450" y="268" text-anchor="end">#ops / #bytes →</text>
<path class="la" d="M60,230 L230,70 H440"/>
<path class="ln dash" d="M230,70 V230"/>
<text class="s" x="230" y="248" text-anchor="middle">BW_math / BW_mem</text>
<text class="s ac" x="335" y="60" text-anchor="middle">peak math speed</text>
<circle class="fw" cx="110" cy="183" r="5"/>
<text class="s wa" x="122" y="203">ReLU, pooling</text>
<circle class="fo" cx="380" cy="70" r="5"/>
<text class="s ok" x="380" y="92" text-anchor="middle">matmul</text>
<text class="s wa" x="145" y="222" text-anchor="middle">memory-bound</text>
<text class="s ok" x="335" y="222" text-anchor="middle">math-bound</text>
</svg>
<figcaption>Left of the ridge the GPU waits on memory (ReLU, pooling); right of it the math units are the limit (matmul).</figcaption>
</figure>

## The Layout

```python
import torch
print(torch.cuda.is_available())  # True
x = torch.randn(1000, 1000).to('cuda')
print(x.device)  # cpu or cuda
```

## Next targets

- 057: The Deeper Waters
- 058: Interview Gotchas

---

<!-- Continue appended into the growing report -->
