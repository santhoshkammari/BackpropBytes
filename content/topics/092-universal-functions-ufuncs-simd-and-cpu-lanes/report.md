# 092 — Universal functions (ufuncs), SIMD and CPU lanes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A ufunc is a vectorized wrapper that operates on ndarrays element-by-element, supporting broadcasting, type casting, and reductions. The inner loops are C templates expanded per dtype and stride pattern — `np.add` yields `FLOAT_add`, `DOUBLE_add`, `FLOAT_subtract` from `loops_arithm_fp.dispatch.c.src`. SIMD speed lives in the cascade of specializations inside the loop: NumPy writes universal intrinsics (`npyv_add_f64` → SSE/AVX2/AVX-512 via `npyv_load_u32` etc.), compiles a baseline kernel plus dispatched kernels, and at import probes the CPU and grabs the pointer to the most appropriate kernel. A register is the lane container — `xmm` 128-bit (4 float32), `ymm` 256-bit (8 float32), `zmm` 512-bit (16 float32); halving precision doubles the lane count. Performance lives or dies on contiguity: `np.add` on contiguous arrays takes 3.30 ms vs 8.58 ms on strided (2.6x gap) because the strided call fails every contiguous-or-scalar SIMD guard and falls through to a pointer-bumping scalar `for` loop. Element-wise NumPy releases the GIL in loops and is single-threaded, while `np.matmul`/`np.linalg` run on multithreaded BLAS. The parallelism ceiling is register-width × vector pipes (typically 16–32× over scalar on modern x86).

## Deep reads

### Source 1: NumPy docs — CPU/SIMD optimizations
**URL:** https://numpy.org/doc/stable/reference/simd/
**Author:** NumPy Documentation

- "NumPy comes with a flexible working mechanism that allows it to harness the SIMD features that CPUs own, in order to provide faster and more stable performance on all popular platforms."
- "The optimization process in NumPy is carried out in three layers:"
  1. "Code is written using the universal intrinsics which is a set of types, macros and functions that are mapped to each supported instruction-sets by using guards... The first kernel represents the minimum (baseline) CPU features, and the other kernels represent the additional (dispatched) CPU features."
  2. "At compile time, CPU build options are used to define the minimum and additional features to support..."
  3. "At runtime import, the CPU is probed for the set of supported CPU features. A mechanism is used to grab the pointer to the most appropriate kernel, and this will be the one called for the function."

### Source 2: Veith's Blog — tracing np.add, all the way down
**URL:** https://blog.veitheller.de/numpy.html
**Author:** Veith Hellier

- "The elementwise loops live in template files like `loops_arithm_fp.dispatch.c.src`. At build time, a small script (`conv_template.py`) expands each `repeat` block for every value combination, so this one function body becomes `FLOAT_add`, `DOUBLE_add`, `FLOAT_subtract`, and so on, eight functions from one template."
- "Inside, the function is a cascade of specializations. There's a branch for the reduction case, then SIMD-accelerated versions for the common stride patterns (both inputs contiguous, one input a scalar), written against NumPy's 'universal intrinsics', a portable SIMD abstraction where `npyv_add_f64` maps to whatever the target CPU calls adding a vector of doubles."
- "And when no specialization fits, it falls through to the loop you would have written: `for (; len > 0; --len, src0 += ssrc0, src1 += ssrc1, dst += sdst) {...}`"
- "The SIMD specializations all guard on their operands being contiguous or scalar, so the strided call from our benchmark fails every check and spends its whole life in this scalar branch, while the contiguous call gets the vectorized one."
- Benchmark: `np.add(contig_a, contig_b, out=contig_out)` 3.30 ms vs `np.add(strided_a, strided_b, out=strided_out)` 8.58 ms — a factor of 2.6.
- "All this way down, and at the bottom of NumPy there's a pointer-bumping `for` loop adding two doubles."

### Source 3: Intel — the inside scoop on how we accelerated NumPy Umath functions
**URL:** https://www.intel.com/content/www/us/en/developer/articles/technical/the-inside-scoop-on-how-we-accelerated-numpy-umath-functions.html
**Author:** Intel

- "basic arithmetic operations in stock NumPy are hard-coded AVX intrinsics (and thus already leverage SIMD, but do not scale to other ISA, e.g. AVX-512)."
- "Intel Python's implementation allows for this scalability by utilizing the following: respective Intel MKL VML primitives, which are CPU-dispatched (to leverage appropriate ISA) and multi-threaded (leverage multiple cores) under the hood, and Intel SVML intrinsics, a compiler-provided short vector math library that vectorizes math functions for both IA-32 and Intel 64-bit architectures on supported operating systems."
- "Depending on the problem size, NumPy will choose one of the two approaches. On much smaller array sizes, Intel SVML outperforms VML due to VML's inherent cost of setting up the environment to multi-thread loops. For any other problem size, VML outperforms SVML and this is thanks to VML's ability to both vectorize math functions and multi-thread loops."
- "On Xeon®, the 10x-1000x boost is explained by leveraging both (a) AVX2 instructions in transcendentals and (b) multiple cores (32 in our setup)."

## The single fact

ufuncs are vectorized wrappers whose inner loops are templates expanded per dtype/stride, accelerated by universal intrinsics into the widest SIMD lane the CPU supports — with a 2.6x strided-vs-contiguous fallback gap and one GIL-released thread per loop.

## Source list

1. `numpy-docs-simd.md` — universal intrinsics, baseline/dispatched kernels, runtime CPU probe
2. `veith-npadd-trace.md` — template-expanded ufunc loops, the SIMD cascade, the strided failure
3. `intel-umath.md` — SVML/VML, ISA dispatch, multithreaded math, one instruction per lane
