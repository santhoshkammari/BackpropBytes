# 092 — Universal functions (ufuncs), SIMD and CPU lanes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A ufunc is a vectorized wrapper that operates on ndarrays element-by-element, supporting broadcasting, type casting, and reductions. The inner loops are C templates expanded per dtype and stride pattern — `np.add` yields `FLOAT_add`, `DOUBLE_add`, `FLOAT_subtract` from `loops_arithm_fp.dispatch.c.src`. SIMD speed lives in the cascade of specializations inside the loop: NumPy writes universal intrinsics (`npyv_add_f64` → SSE/AVX2/AVX-512 via `npyv_load_u32` etc.), compiles a baseline kernel plus dispatched kernels, and at import probes the CPU and grabs the pointer to the most appropriate kernel. A register is the lane container — `xmm` 128-bit (4 float32), `ymm` 256-bit (8 float32), `zmm` 512-bit (16 float32); halving precision doubles the lane count. Performance lives or dies on contiguity: `np.add` on contiguous arrays takes 3.30 ms vs 8.58 ms on strided (2.6x gap) because the strided call fails every contiguous-or-scalar SIMD guard and falls through to a pointer-bumping scalar `for` loop. Element-wise NumPy releases the GIL in loops and is single-threaded, while `np.matmul`/`np.linalg` run on multithreaded BLAS. The parallelism ceiling is register-width × vector pipes (typically 16–32× over scalar on modern x86).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="SIMD registers as lane containers: xmm is 128 bits and holds 4 float32 lanes, ymm is 256 bits and holds 8, zmm is 512 bits and holds 16. With float64 each holds half as many lanes."><title>SIMD registers as lane containers: xmm is 128 bits and holds 4 float32 lanes, ymm is 256 bits and holds 8, zmm is 512 bits and holds 16. With float64 each holds half as many lanes.</title><desc>A wider register holds more float32 lanes, so one add instruction does 4, 8 or 16 adds; float64 halves the count.</desc>
<text class="h" x="20" y="24">one register, many float32 lanes</text>
<text class="s" x="20" y="48">xmm  128-bit: 4 lanes (2 if float64)</text>
<rect class="bxa" x="20" y="56" width="27.5" height="28"/><text class="s" x="33.75" y="75" text-anchor="middle">0</text>
<rect class="bxa" x="47.5" y="56" width="27.5" height="28"/><text class="s" x="61.25" y="75" text-anchor="middle">1</text>
<rect class="bxa" x="75" y="56" width="27.5" height="28"/><text class="s" x="88.75" y="75" text-anchor="middle">2</text>
<rect class="bxa" x="102.5" y="56" width="27.5" height="28"/><text class="s" x="116.25" y="75" text-anchor="middle">3</text>
<text class="s" x="20" y="112">ymm  256-bit: 8 lanes (4 if float64)</text>
<rect class="bxa" x="20" y="120" width="27.5" height="28"/><text class="s" x="33.75" y="139" text-anchor="middle">0</text>
<rect class="bxa" x="47.5" y="120" width="27.5" height="28"/><text class="s" x="61.25" y="139" text-anchor="middle">1</text>
<rect class="bxa" x="75" y="120" width="27.5" height="28"/><text class="s" x="88.75" y="139" text-anchor="middle">2</text>
<rect class="bxa" x="102.5" y="120" width="27.5" height="28"/><text class="s" x="116.25" y="139" text-anchor="middle">3</text>
<rect class="bxa" x="130" y="120" width="27.5" height="28"/><text class="s" x="143.75" y="139" text-anchor="middle">4</text>
<rect class="bxa" x="157.5" y="120" width="27.5" height="28"/><text class="s" x="171.25" y="139" text-anchor="middle">5</text>
<rect class="bxa" x="185" y="120" width="27.5" height="28"/><text class="s" x="198.75" y="139" text-anchor="middle">6</text>
<rect class="bxa" x="212.5" y="120" width="27.5" height="28"/><text class="s" x="226.25" y="139" text-anchor="middle">7</text>
<text class="s" x="20" y="176">zmm  512-bit: 16 lanes (8 if float64)</text>
<rect class="bxa" x="20" y="184" width="27.5" height="28"/><text class="s" x="33.75" y="203" text-anchor="middle">0</text>
<rect class="bxa" x="47.5" y="184" width="27.5" height="28"/><text class="s" x="61.25" y="203" text-anchor="middle">1</text>
<rect class="bxa" x="75" y="184" width="27.5" height="28"/><text class="s" x="88.75" y="203" text-anchor="middle">2</text>
<rect class="bxa" x="102.5" y="184" width="27.5" height="28"/><text class="s" x="116.25" y="203" text-anchor="middle">3</text>
<rect class="bxa" x="130" y="184" width="27.5" height="28"/><text class="s" x="143.75" y="203" text-anchor="middle">4</text>
<rect class="bxa" x="157.5" y="184" width="27.5" height="28"/><text class="s" x="171.25" y="203" text-anchor="middle">5</text>
<rect class="bxa" x="185" y="184" width="27.5" height="28"/><text class="s" x="198.75" y="203" text-anchor="middle">6</text>
<rect class="bxa" x="212.5" y="184" width="27.5" height="28"/><text class="s" x="226.25" y="203" text-anchor="middle">7</text>
<rect class="bxa" x="240" y="184" width="27.5" height="28"/><text class="s" x="253.75" y="203" text-anchor="middle">8</text>
<rect class="bxa" x="267.5" y="184" width="27.5" height="28"/><text class="s" x="281.25" y="203" text-anchor="middle">9</text>
<rect class="bxa" x="295" y="184" width="27.5" height="28"/><text class="s" x="308.75" y="203" text-anchor="middle">10</text>
<rect class="bxa" x="322.5" y="184" width="27.5" height="28"/><text class="s" x="336.25" y="203" text-anchor="middle">11</text>
<rect class="bxa" x="350" y="184" width="27.5" height="28"/><text class="s" x="363.75" y="203" text-anchor="middle">12</text>
<rect class="bxa" x="377.5" y="184" width="27.5" height="28"/><text class="s" x="391.25" y="203" text-anchor="middle">13</text>
<rect class="bxa" x="405" y="184" width="27.5" height="28"/><text class="s" x="418.75" y="203" text-anchor="middle">14</text>
<rect class="bxa" x="432.5" y="184" width="27.5" height="28"/><text class="s" x="446.25" y="203" text-anchor="middle">15</text>
<text class="s m" x="20" y="242">one instruction works on every lane at once</text>
</svg>
<figcaption>A wider register holds more float32 lanes, so one add instruction does 4, 8 or 16 adds; float64 halves the count.</figcaption>
</figure>

## Deep reads

### Source 1: NumPy docs — CPU/SIMD optimizations
**URL:** https://numpy.org/doc/stable/reference/simd/
**Author:** NumPy Documentation

- "NumPy comes with a flexible working mechanism that allows it to harness the SIMD features that CPUs own, in order to provide faster and more stable performance on all popular platforms."
- "The optimization process in NumPy is carried out in three layers:"
  1. "Code is written using the universal intrinsics which is a set of types, macros and functions that are mapped to each supported instruction-sets by using guards... The first kernel represents the minimum (baseline) CPU features, and the other kernels represent the additional (dispatched) CPU features."
  2. "At compile time, CPU build options are used to define the minimum and additional features to support..."
  3. "At runtime import, the CPU is probed for the set of supported CPU features. A mechanism is used to grab the pointer to the most appropriate kernel, and this will be the one called for the function."

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="NumPy SIMD dispatch: one source written with universal intrinsics is built into a baseline kernel and dispatched kernels such as AVX2 and AVX-512. At import the CPU is probed, and a pointer to the best kernel is stored; np.add calls through that pointer."><title>NumPy SIMD dispatch: one source written with universal intrinsics is built into a baseline kernel and dispatched kernels such as AVX2 and AVX-512. At import the CPU is probed, and a pointer to the best kernel is stored; np.add calls through that pointer.</title><desc>Several kernels are built from one source, and at import NumPy keeps a pointer to the best one this CPU can run.</desc>
<defs><marker id="d112a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d112b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="62">1 write</text>
<rect class="bx" x="120" y="36" width="240" height="44" rx="5"/>
<text class="s" x="240" y="54" text-anchor="middle">universal intrinsics</text>
<text class="s mono" x="240" y="71" text-anchor="middle">npyv_add_f64</text>
<path class="ln" d="M240,80 L87,116" marker-end="url(#d112a)"/>
<path class="ln" d="M240,80 V116" marker-end="url(#d112a)"/>
<path class="ln" d="M240,80 L393,116" marker-end="url(#d112a)"/>
<text class="s m" x="20" y="100">2 build</text>
<rect class="bx" x="20" y="118" width="130" height="44" rx="5"/>
<text class="s" x="85" y="136" text-anchor="middle">baseline</text>
<text class="s m" x="85" y="153" text-anchor="middle">min CPU</text>
<rect class="bxa" x="175" y="118" width="130" height="44" rx="5"/>
<text class="s" x="240" y="136" text-anchor="middle">AVX2</text>
<text class="s m" x="240" y="153" text-anchor="middle">dispatched</text>
<rect class="bx" x="330" y="118" width="130" height="44" rx="5"/>
<text class="s" x="395" y="136" text-anchor="middle">AVX-512</text>
<text class="s m" x="395" y="153" text-anchor="middle">dispatched</text>
<text class="s m" x="20" y="194">3 import</text>
<rect class="bx" x="20" y="204" width="190" height="44" rx="5"/>
<text class="s" x="115" y="222" text-anchor="middle">probe the CPU</text>
<text class="s m" x="115" y="239" text-anchor="middle">e.g. AVX2 found</text>
<path class="ln" d="M210,226 H258" marker-end="url(#d112a)"/>
<rect class="bxo" x="260" y="204" width="200" height="44" rx="5"/>
<text class="s" x="360" y="222" text-anchor="middle">kernel pointer</text>
<text class="s ok" x="360" y="239" text-anchor="middle">→ AVX2 kernel</text>
<path class="la dash" d="M240,162 L330,202" marker-end="url(#d112b)"/>
<rect class="bxa" x="260" y="276" width="200" height="40" rx="5"/>
<text class="mono" x="360" y="301" text-anchor="middle">np.add(a, b)</text>
<path class="la" d="M360,276 V250" marker-end="url(#d112b)"/>
<text class="s m" x="250" y="301" text-anchor="end">calls through</text>
</svg>
<figcaption>Several kernels are built from one source, and at import NumPy keeps a pointer to the best one this CPU can run.</figcaption>
</figure>

### Source 2: Veith's Blog — tracing np.add, all the way down
**URL:** https://blog.veitheller.de/numpy.html
**Author:** Veith Hellier

- "The elementwise loops live in template files like `loops_arithm_fp.dispatch.c.src`. At build time, a small script (`conv_template.py`) expands each `repeat` block for every value combination, so this one function body becomes `FLOAT_add`, `DOUBLE_add`, `FLOAT_subtract`, and so on, eight functions from one template."
- "Inside, the function is a cascade of specializations. There's a branch for the reduction case, then SIMD-accelerated versions for the common stride patterns (both inputs contiguous, one input a scalar), written against NumPy's 'universal intrinsics', a portable SIMD abstraction where `npyv_add_f64` maps to whatever the target CPU calls adding a vector of doubles."
- "And when no specialization fits, it falls through to the loop you would have written: `for (; len > 0; --len, src0 += ssrc0, src1 += ssrc1, dst += sdst) {...}`"
- "The SIMD specializations all guard on their operands being contiguous or scalar, so the strided call from our benchmark fails every check and spends its whole life in this scalar branch, while the contiguous call gets the vectorized one."
- Benchmark: `np.add(contig_a, contig_b, out=contig_out)` 3.30 ms vs `np.add(strided_a, strided_b, out=strided_out)` 8.58 ms — a factor of 2.6.
- "All this way down, and at the bottom of NumPy there's a pointer-bumping `for` loop adding two doubles."

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Inside DOUBLE_add: if it is a reduction, take the reduce branch; if both inputs are contiguous or one is a scalar, take a SIMD kernel, as the contiguous call does in 3.30 ms; otherwise fall through to the scalar pointer-bumping for loop, as the strided call does in 8.58 ms."><title>Inside DOUBLE_add: if it is a reduction, take the reduce branch; if both inputs are contiguous or one is a scalar, take a SIMD kernel, as the contiguous call does in 3.30 ms; otherwise fall through to the scalar pointer-bumping for loop, as the strided call does in 8.58 ms.</title><desc>The SIMD paths only accept contiguous or scalar inputs; a strided array fails every check and runs the plain scalar loop.</desc>
<defs><marker id="d112c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="200" height="34" rx="5"/>
<text class="mono" x="120" y="42" text-anchor="middle">DOUBLE_add(...)</text>
<path class="ln" d="M120,54 V76" marker-end="url(#d112c)"/>
<rect class="bx" x="20" y="78" width="200" height="34" rx="5"/><text x="120" y="100" text-anchor="middle">reduction?</text>
<path class="ln" d="M220,95 H288" marker-end="url(#d112c)"/><text class="s m" x="254" y="89" text-anchor="middle">yes</text>
<rect class="bx" x="290" y="78" width="170" height="34" rx="5"/><text x="375" y="100" text-anchor="middle">reduce branch</text>
<path class="ln" d="M120,112 V134" marker-end="url(#d112c)"/><text class="s m" x="126" y="128">no</text>
<rect class="bx" x="20" y="136" width="200" height="34" rx="5"/><text x="120" y="158" text-anchor="middle">both contiguous?</text>
<path class="lo" d="M220,153 H288" marker-end="url(#d112c)"/><text class="s m" x="254" y="147" text-anchor="middle">yes</text>
<rect class="bxo" x="290" y="136" width="170" height="34" rx="5"/><text x="375" y="158" text-anchor="middle">SIMD kernel</text>
<text class="s ok" x="375" y="186" text-anchor="middle">contiguous call: 3.30 ms</text>
<path class="ln" d="M120,170 V192" marker-end="url(#d112c)"/><text class="s m" x="126" y="186">no</text>
<rect class="bx" x="20" y="194" width="200" height="34" rx="5"/><text x="120" y="216" text-anchor="middle">one is a scalar?</text>
<path class="lo" d="M220,211 H288" marker-end="url(#d112c)"/><text class="s m" x="254" y="205" text-anchor="middle">yes</text>
<rect class="bxo" x="290" y="194" width="170" height="34" rx="5"/><text x="375" y="216" text-anchor="middle">SIMD kernel</text>
<path class="lw" d="M120,228 V254" marker-end="url(#d112c)"/><text class="s m" x="126" y="246">no</text>
<rect class="bxw" x="20" y="256" width="300" height="50" rx="5"/>
<text x="170" y="276" text-anchor="middle">scalar for loop</text>
<text class="s mono" x="170" y="296" text-anchor="middle">src0 += ssrc0; dst += sdst</text>
<text class="s wa" x="20" y="330">strided call lands here: 8.58 ms (2.6x slower)</text>
</svg>
<figcaption>The SIMD paths only accept contiguous or scalar inputs; a strided array fails every check and runs the plain scalar loop.</figcaption>
</figure>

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
