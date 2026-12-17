# 090 — Slow distance calculation, vectorization vs loops: speed and memory

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The distance calculation is a clean test case for vectorization: a loop of `np.sqrt(np.sum(np.square(...)))` per edge pays Python overhead on every element (~9.8 ns/element: pointer fetch, type check, dynamic dispatch, box, unbox, iterator step); the array form pays zero interpreter step, contiguous streaming, and SIMD (4–16 floats per instruction via AVX/SSE). The measured payoff is large: 519 ms for a 10,000-edge loop → 668 µs with `np.einsum` (~800x), and 1850 ms for a 5000×3000 nested loop → 8.4 ms with broadcasting (220x). But vectorization is not free in memory: the pairwise diff buffer is 500×800×3 (~10 MB), and pure vectorization can allocate huge temporaries. The resolution for large working sets is the binomial trick — `||x − y||² = ||x||² + ||y||² − 2x·y` — which converts the distance into a BLAS matmul, or a scipy `cdist` that avoids temporaries. And the inverse case: vectorization is *slower* than a loop when 5000×3000 elements spill out of L1 cache into main memory (4 GB/s vs ~6 TB/s), because the whole cache is evicted per iteration. Vectorization is not a speed knob; it is a memory-placement decision.

## Deep reads

### Source 1: Times of Cloud — Vectorization
**URL:** https://timesofcloud.com/python/numpy/vectorization/
**Author:** Times of Cloud

- "Vectorization is the single most important NumPy performance technique: replace Python-level loops with operations that run in compiled C code on whole arrays at once. Done well, it produces 10×–1000× speedups. Done poorly (`np.vectorize`!), it produces no speedup at all."
- Three reasons NumPy is fast:
  1. "No Python overhead per element. The loop runs entirely in C; no PyObject boxing, no interpreter step, no GIL fight."
  2. "Contiguous memory access. Hardware prefetchers can stream data into cache."
  3. "SIMD instructions. Modern CPUs do 4–16 floats per instruction via AVX/SSE; NumPy's compiled ops use them."
- Pairwise distance: "Slow nested loop — DON'T do this... Fast broadcasting version: `diff = A[:, None, :] - B[None, :, :]` (500, 800, 3). Output: slow 1850.2 ms, fast 8.4 ms (220x faster)."
- "Broadcasting replaces a double loop with three operations. The cost: peak memory rises (the intermediate `diff` is 500×800×3 = ~10 MB). Almost always worth it."
- "`np.vectorize` looks vectorized, but it's a thin loop around a Python function... native is 86x slower."
- Memory trap: "Pure vectorization can allocate huge temporary arrays. Mitigations: chunk the computation, use `out=`, use `np.einsum` to fuse multiple ops into one pass, use Numba."

### Source 2: StackOverflow — why vectorized numpy is slower than for loops
**URL:** https://stackoverflow.com/questions/45072073/why-is-vectorized-numpy-code-slower-than-for-loops
**Author:** Stack Overflow (divakar, 2018)

- "The data isn't actually leaving the CPU at all. It's just bouncing back and forth between the CPU and the L1 cache: an array of 3000 double-precision numbers will easily fit in a 32KiB L1 cache."
- "Processing a whole chunk of 500×3000 elements per iteration is very unfriendly to the CPU cache: you basically evict the whole cache into RAM!"
- "The first one took 10ms. The second one took 13s! I'm copying the exact same amount of data." (60GB transferred).
- "Naturally, doing matrix multiplication is insanely faster, because your problem is essentially of the form: C[i,j] = Σ[f(A[i,k], B[j,k])]... If you replace f(x,y) with x*y it's just matrix multiplication."
- The binomial trick: "(X - Y)**2 = X**2 - 2XY + Y**2" to turn distance into matmul.
- "scipy.spatial.distance.cdist(X, Y) is probably going to be the fastest, as it does not need any temporaries at all."

### Source 3: StackOverflow — vectorizing euclidean distance computation in numpy
**URL:** https://stackoverflow.com/questions/41211695/vectorizing-euclidean-distance-computation-numpy
**Author:** Stack Overflow (divakar, 2016)

- Original loop: `519 ms per loop` on coords (100,3) and edges (10000,2).
- Vectorized approach 1: `np.sqrt(((coords[edges[:, 0]] - coords[edges[:, 1]])**2).sum(1)).sum()` → `822 µs per loop`.
- Vectorized approach 2 (einsum): `s = coords[edges[:, 0]] - coords[edges[:, 1]]; out = np.sqrt(np.einsum('ij,ij->i',s,s)).sum()` → `668 µs per loop`.
- All approaches verify identical: 6607.8829431403547 vs 6607.8829431403337.
- Runtime tests: 519 ms vs 822 µs vs 668 µs = about 800x to 700x speedup.

## The single fact

The pairwise distance loop pays Python overhead per element (~9.8 ns); the array form pays zero interpreter step, streaming, and SIMD — 800x on edges, 220x on a 5000×3000 matrix — but bids memory for intermediates, solvable with the binomial matmul trick or scipy, and wrong-headed when data spills out of L1 cache.

## Source list

1. `timesofcloud-vectorize.md` — the three reasons vectorization wins (C loop, contiguous memory, SIMD), 220x pairwise, memory trap
2. `stackoverflow-cache.md` — the cache inversion: L1 vs main memory, 5000×3000 spill, matmul binomial trick
3. `stackoverflow-euclidean.md` — the measured example: 519 ms → 668 µs einsum
