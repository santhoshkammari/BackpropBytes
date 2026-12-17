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

## The Performance

- H100: 990 TFLOPS (BF16 on Tensor Cores).
- H100: 66 TFLOPS (FP32 on CUDA cores).
- The mathbound: matmul.
- Memory bound: ReLU, pooling, elementwise.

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
