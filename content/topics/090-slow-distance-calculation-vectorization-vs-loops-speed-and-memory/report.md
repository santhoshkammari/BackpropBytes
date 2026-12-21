# 090 — Slow distance calculation, vectorization vs loops: speed and memory

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The distance calculation is a clean test case for vectorization: a loop of `np.sqrt(np.sum(np.square(...)))` per edge pays Python overhead on every element (~9.8 ns/element: pointer fetch, type check, dynamic dispatch, box, unbox, iterator step); the array form pays zero interpreter step, contiguous streaming, and SIMD (4–16 floats per instruction via AVX/SSE). The measured payoff is large: 519 ms for a 10,000-edge loop → 668 µs with `np.einsum` (~800x), and 1850 ms for a 5000×3000 nested loop → 8.4 ms with broadcasting (220x). But vectorization is not free in memory: the pairwise diff buffer is 500×800×3 (~10 MB), and pure vectorization can allocate huge temporaries. The resolution for large working sets is the binomial trick — `||x − y||² = ||x||² + ||y||² − 2x·y` — which converts the distance into a BLAS matmul, or a scipy `cdist` that avoids temporaries. And the inverse case: vectorization is *slower* than a loop when 5000×3000 elements spill out of L1 cache into main memory (4 GB/s vs ~6 TB/s), because the whole cache is evicted per iteration. Vectorization is not a speed knob; it is a memory-placement decision.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A row of 3000 doubles is 24,000 bytes and fits in a 32 KiB L1 cache. A chunk of 500 by 3000 doubles is 12 MB, about 366 times the L1 size, so it evicts the cache to RAM. Moving the same 60 GB took 10 ms with small pieces and 13 s with the big chunk."><title>A row of 3000 doubles is 24,000 bytes and fits in a 32 KiB L1 cache. A chunk of 500 by 3000 doubles is 12 MB, about 366 times the L1 size, so it evicts the cache to RAM. Moving the same 60 GB took 10 ms with small pieces and 13 s with the big chunk.</title><desc>Data that stays in L1 moves fast; a chunk hundreds of times bigger than L1 goes through RAM and the same work gets far slower.</desc>
<text class="h" x="20" y="24">small rows fit L1, big chunks spill</text>
<text class="s" x="20" y="46">L1 cache: 32 KiB</text>
<rect class="bx" x="20" y="54" width="320" height="34"/>
<rect class="bxo" x="20" y="54" width="234" height="34"/>
<text class="s" x="137" y="76" text-anchor="middle">3000 doubles = 24,000 B</text>
<text class="s ok" x="350" y="76">fits</text>
<text class="s" x="20" y="118">chunk: 500 × 3000 doubles = 12 MB</text>
<rect class="bxw" x="20" y="126" width="440" height="34"/>
<text class="s wa" x="240" y="148" text-anchor="middle">≈ 366 × the L1 size: cache evicted</text>
<text class="h" x="20" y="198">same 60 GB moved</text>
<text class="s" x="20" y="226">row by row</text>
<rect class="bxo" x="120" y="212" width="3" height="22"/>
<text class="s ok" x="132" y="228">10 ms</text>
<text class="s" x="20" y="262">big chunk</text>
<rect class="bxw" x="120" y="248" width="300" height="22"/>
<text class="s wa" x="428" y="264">13 s</text>
<text class="s m" x="20" y="292">bars to scale: 13 s is 1300 × 10 ms</text>
</svg>
<figcaption>Data that stays in L1 moves fast; a chunk hundreds of times bigger than L1 goes through RAM and the same work gets far slower.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Broadcasting: A with shape 500 by 1 by 3 minus B with shape 1 by 800 by 3 gives a diff buffer of shape 500 by 800 by 3, about 10 MB, which is squared, summed over the last axis and square-rooted into a 500 by 800 distance matrix."><title>Broadcasting: A with shape 500 by 1 by 3 minus B with shape 1 by 800 by 3 gives a diff buffer of shape 500 by 800 by 3, about 10 MB, which is squared, summed over the last axis and square-rooted into a 500 by 800 distance matrix.</title><desc>One line of broadcasting replaces the double loop, but it first builds a 500×800×3 temporary of about 10 MB.</desc>
<defs><marker id="d111a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">pairwise diff by broadcasting</text>
<rect class="bxa" x="20" y="44" width="30" height="110"/>
<text class="s" x="35" y="172" text-anchor="middle">A</text>
<text class="s mono" x="38" y="190" text-anchor="middle">(500,1,3)</text>
<text class="l" x="80" y="104" text-anchor="middle">−</text>
<rect class="bxa" x="100" y="44" width="110" height="30"/>
<text class="s" x="155" y="96" text-anchor="middle">B</text>
<text class="s mono" x="155" y="114" text-anchor="middle">(1,800,3)</text>
<path class="ln" d="M218,99 H260" marker-end="url(#d111a)"/>
<rect class="bxw" x="262" y="44" width="110" height="110"/>
<text x="317" y="88" text-anchor="middle">diff</text>
<text class="s mono" x="317" y="108" text-anchor="middle">(500,800,3)</text>
<text class="s wa" x="317" y="128" text-anchor="middle">≈ 10 MB</text>
<path class="ln" d="M317,154 V198" marker-end="url(#d111a)"/>
<text class="s m" x="308" y="181" text-anchor="end">square, sum, sqrt</text>
<rect class="bxo" x="262" y="200" width="110" height="70"/>
<text x="317" y="230" text-anchor="middle">dist</text>
<text class="s mono" x="317" y="250" text-anchor="middle">(500,800)</text>
<text class="s mono" x="20" y="236">500×800×3×8 B</text>
<text class="s wa" x="20" y="256">= 9.6 MB temporary</text>
</svg>
<figcaption>One line of broadcasting replaces the double loop, but it first builds a 500×800×3 temporary of about 10 MB.</figcaption>
</figure>

### Source 2: StackOverflow — why vectorized numpy is slower than for loops
**URL:** https://stackoverflow.com/questions/45072073/why-is-vectorized-numpy-code-slower-than-for-loops
**Author:** Stack Overflow (divakar, 2018)

- "The data isn't actually leaving the CPU at all. It's just bouncing back and forth between the CPU and the L1 cache: an array of 3000 double-precision numbers will easily fit in a 32KiB L1 cache."
- "Processing a whole chunk of 500×3000 elements per iteration is very unfriendly to the CPU cache: you basically evict the whole cache into RAM!"
- "The first one took 10ms. The second one took 13s! I'm copying the exact same amount of data." (60GB transferred).
- "Naturally, doing matrix multiplication is insanely faster, because your problem is essentially of the form: C[i,j] = Σ[f(A[i,k], B[j,k])]... If you replace f(x,y) with x*y it's just matrix multiplication."
- The binomial trick: "(X - Y)**2 = X**2 - 2XY + Y**2" to turn distance into matmul.
- "scipy.spatial.distance.cdist(X, Y) is probably going to be the fastest, as it does not need any temporaries at all."

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Binomial trick: the squared distance matrix of shape m by n equals the row norms of X as an m by 1 column, plus the row norms of Y as a 1 by n row, minus 2 times X at Y transpose, a matmul of m by d with d by n. No m by n by d temporary is built."><title>Binomial trick: the squared distance matrix of shape m by n equals the row norms of X as an m by 1 column, plus the row norms of Y as a 1 by n row, minus 2 times X at Y transpose, a matmul of m by d with d by n. No m by n by d temporary is built.</title><desc>Expanding the square turns pairwise distance into two norm vectors and one matrix product, so the big 3-D temporary is never made.</desc>
<defs><marker id="d111b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">binomial trick: distance as matmul</text>
<text class="mono" x="20" y="54">‖x−y‖² = ‖x‖² + ‖y‖² − 2x·y</text>
<rect class="bxa" x="20" y="80" width="20" height="100"/>
<text class="s mono" x="30" y="198" text-anchor="middle">(m,1)</text>
<text class="s m" x="30" y="216" text-anchor="middle">‖x‖²</text>
<text class="l" x="58" y="136" text-anchor="middle">+</text>
<rect class="bxa" x="76" y="80" width="100" height="20"/>
<text class="s mono" x="126" y="118" text-anchor="middle">(1,n)</text>
<text class="s m" x="126" y="140" text-anchor="middle">‖y‖²</text>
<text class="l" x="200" y="136" text-anchor="middle">−2</text>
<rect class="bxa" x="224" y="80" width="40" height="100"/>
<text class="s mono" x="244" y="198" text-anchor="middle">X (m,d)</text>
<text class="l" x="278" y="136" text-anchor="middle">@</text>
<rect class="bxa" x="294" y="80" width="100" height="40"/>
<text class="s mono" x="344" y="138" text-anchor="middle">Yᵀ (d,n)</text>
<path class="lo" d="M240,208 V226" marker-end="url(#d111b)"/>
<rect class="bxo" x="190" y="228" width="100" height="100"/>
<text x="240" y="274" text-anchor="middle">D²</text>
<text class="s mono" x="240" y="294" text-anchor="middle">(m,n)</text>
<text class="s ok" x="20" y="250">one BLAS matmul</text>
<text class="s ok" x="20" y="270">no (m,n,d) buffer</text>
<text class="s wa" x="20" y="300">broadcasting built</text>
<text class="s wa" x="20" y="318">an (m,n,d) diff</text>
<text class="s m" x="300" y="282">then sqrt</text>
</svg>
<figcaption>Expanding the square turns pairwise distance into two norm vectors and one matrix product, so the big 3-D temporary is never made.</figcaption>
</figure>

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
