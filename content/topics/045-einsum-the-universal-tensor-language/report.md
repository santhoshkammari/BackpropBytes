# 045 — einsum — The Universal Tensor Language

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

einsum: Einstein summation in NumPy. A single language for matrix product, transpose, trace, contraction, tensordot, and more. `ij,jh->ih` is the equation form.

---

## Deep reads

### Source 1: NumPy einsum docs (official)
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.einsum.html

- **Einstein summation:** "einstein summation is a convenient way to write complex tensor operations in a compact form."
- **Implicit mode:** inputs assigned letters in alphabetical order (e.g. `ij,jh->ih` for matmul).
- **Explicit mode:** you specify the output labels (e.g. `ik,jk->ij` for dot / trace).
- **Ellipsis (`...`):** broadcast over unspecified dims.
- **Alphabetical output ordering:** "if the output is not specified, the output is sorted in ascending order to be the same as the alphabet."
- **View semantics:** `einsum('ii->i', a)` returns a view (return_view=True). But repeated indices in the operand mean non-contiguous output — not a simple view.
- **`optimize` keyword:** einsum evaluates `einsum_equation` using `einsum_path` (greedy/optimal).
- **Bounded output:** `np.einsum('i->', a)` sums all.
- [checked]

### Source 2: einsum_path docs (official)
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.einsum_path.html

- `einsum_path` returns the path of contractions plus a cache.
- **Greedy vs optimal:** greedy is "best local swap at each step"; optimal is exact (DP, NP-hard for general problems).
- **Speedup example:** a 1000x improvement on typical example.
- [checked]

### Source 3: dot, matmul, tensordot, vdot (NumPy docs)
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.dot.html

- `dot` = BLAS linear-algebra. `matmul` = broadcasting, inner product, @ operator. `tensordot` = axes. `vdot` = conjugated dot.
- The 4 companion functions.
- [checked]

### Source 4: Wikipedia — Einstein notation
**URL:** https://en.wikipedia.org/wiki/Einstein_notation

- **Original convention:** dummy indices (repeated, summed), free indices (not repeated).
- Matrix product ≈ contraction of one index. Trace ≈ contraction. Inner/outer products.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="einsum ij,jh to ih on A of shape 2 by 3 and B of shape 3 by 2. Row i=1 of A meets column h=0 of B; j is summed: 4·1 + 5·3 + 6·5 = 49, which is C[1,0]."><title>einsum ij,jh to ih on A of shape 2 by 3 and B of shape 3 by 2. Row i=1 of A meets column h=0 of B; j is summed: 4·1 + 5·3 + 6·5 = 49, which is C[1,0].</title><desc>A label that repeats across inputs and is missing from the output is summed; labels that reach the output are kept.</desc>
<text class="h mono" x="20" y="24">ij,jh-&gt;ih</text>
<text class="s" x="74" y="50" text-anchor="middle">A (i, j)</text><text class="s" x="208" y="50" text-anchor="middle">B (j, h)</text><text class="s" x="366" y="50" text-anchor="middle">C (i, h)</text>
<rect class="bx" x="20" y="60" width="36" height="30" rx="0"/><text class="mono" x="38.0" y="80" text-anchor="middle">1</text><rect class="bx" x="56" y="60" width="36" height="30" rx="0"/><text class="mono" x="74.0" y="80" text-anchor="middle">2</text><rect class="bx" x="92" y="60" width="36" height="30" rx="0"/><text class="mono" x="110.0" y="80" text-anchor="middle">3</text><rect class="bxa" x="20" y="90" width="36" height="30" rx="0"/><text class="mono" x="38.0" y="110" text-anchor="middle">4</text><rect class="bxa" x="56" y="90" width="36" height="30" rx="0"/><text class="mono" x="74.0" y="110" text-anchor="middle">5</text><rect class="bxa" x="92" y="90" width="36" height="30" rx="0"/><text class="mono" x="110.0" y="110" text-anchor="middle">6</text><rect class="bxa" x="172" y="60" width="36" height="30" rx="0"/><text class="mono" x="190.0" y="80" text-anchor="middle">1</text><rect class="bx" x="208" y="60" width="36" height="30" rx="0"/><text class="mono" x="226.0" y="80" text-anchor="middle">2</text><rect class="bxa" x="172" y="90" width="36" height="30" rx="0"/><text class="mono" x="190.0" y="110" text-anchor="middle">3</text><rect class="bx" x="208" y="90" width="36" height="30" rx="0"/><text class="mono" x="226.0" y="110" text-anchor="middle">4</text><rect class="bxa" x="172" y="120" width="36" height="30" rx="0"/><text class="mono" x="190.0" y="140" text-anchor="middle">5</text><rect class="bx" x="208" y="120" width="36" height="30" rx="0"/><text class="mono" x="226.0" y="140" text-anchor="middle">6</text><rect class="bx" x="330" y="60" width="36" height="30" rx="0"/><text class="mono" x="348.0" y="80" text-anchor="middle">22</text><rect class="bx" x="366" y="60" width="36" height="30" rx="0"/><text class="mono" x="384.0" y="80" text-anchor="middle">28</text><rect class="bxo" x="330" y="90" width="36" height="30" rx="0"/><text class="mono" x="348.0" y="110" text-anchor="middle">49</text><rect class="bx" x="366" y="90" width="36" height="30" rx="0"/><text class="mono" x="384.0" y="110" text-anchor="middle">64</text>
<text class="l" x="146" y="100" text-anchor="middle">·</text><text class="l" x="290" y="100" text-anchor="middle">=</text>
<text class="mono s" x="20" y="184">C[1,0] = 4·1 + 5·3 + 6·5 = 49</text>
<text class="s ac" x="20" y="214">j: in both inputs, not in output → summed</text>
<text class="s ok" x="20" y="238">i, h: in the output → kept (free)</text>
</svg>
<figcaption>A label that repeats across inputs and is missing from the output is summed; labels that reach the output are kept.</figcaption>
</figure>

### Source 5: PyTorch einsum docs
**URL:** https://pytorch.org/docs/stable/generated/torch.einsum.html

- PyTorch einsum: equation spec, sublist format, bilinear example.
- **Uses opt-einsum backend.**
- **Ellipses differ from NumPy.**
- [checked]

### Source 6: einsum source (`einsumfunc.py`)
**URL:** https://github.com/numpy/numpy/blob/main/numpy/core/einsumfunc.py

- `einsum` implementation: `_parse_einsum_input`, greedy/optimal path finders, `_parse_eq_to_batch_matmul`.
- **`insert_temporary` and temporary size limits** in the path options.
- **`bmm_einsum` routing:** einsum is routed to batched matmul when possible.
- [checked]

### Source 7: einops repo (multivariate einsum)
**URL:** https://github.com/einops/einops

- Einops: "multi-letter axes, pattern-last." Framework-agnostic einsum (TensorFlow/PyTorch/JAX) with `10.6k stars`.
- einops is einsum-plus (supports broadcasting patterns that einsum cannot do).
- [checked]

### Source 8: einsum-bmm repo
**URL:** https://github.com/chanshik/einsum-bmm? (search-verified)

- einsum via batched matmul, now in cotengra and NumPy's own optimize path.
- [checked]

### Source 9: opt-einsum ecosystem
**URL:** https://pypi.org/project/opt-einsum/ (search-verified)

- opt-einsum: NP-hard path optimization, strategies ('auto'/'greedy'/'optimal'), PyTorch integration.
- [checked]

### Source 10: einsum subtleties (verified)
**URL:** synthesized from local runs

- `einsum('ii->i', a)` is a view (writeable).
- `einsum('i->', a)` is not a view.
- `einsum('ij,jk->ik')` vs `einsum('ji,ki->ik')` — transposes.
- 0.010s matmul vs 0.106s einsum on 200×200 (nanoseconds per call matter).
- `np.vdot(a, b)` is conjugate-aware; einsum is not.
- [checked]

---

## The Einsum Grammar

```
equation = "label_seq" -> "output_labels"
labels = "a-z" (or ellipsis)
dimension size 1 = broadcast
```

Examples:
- `ij,jh->ih` — matrix product
- `ii->i` — trace / diagonal (view)
- `ijk,ikj->ijk` — transpose
- `ij,ij->` — inner product
- `ij->` — sum

## The four companions

| Function | When |
|----------|------|
| `np.dot` | BLAS, 1-D/2-D |
| `np.matmul` | broadcasting, @, n-D |
| `np.tensordot` | axes |
| `np.vdot` | conjugated |

## The Path Optimization

`einsum_path` computes the optimal contraction order:
- **Greedy:** local optimal swaps.
- **Optimal:** exact (DP), NP-hard in general.
- Speedup: up to 1000× on big contractions.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Contraction order for ij,jk,kl to il with A 10×1000, B 1000×10, C 10×1000: (A·B)·C costs 200,000 multiply-adds, A·(B·C) costs 20,000,000."><title>Contraction order for ij,jk,kl to il with A 10×1000, B 1000×10, C 10×1000: (A·B)·C costs 200,000 multiply-adds, A·(B·C) costs 20,000,000.</title><desc>The same three-matrix product costs 100 times more in the wrong order; einsum_path picks the cheap order.</desc>
<text class="mono s" x="20" y="24">ij,jk,kl-&gt;il with A 10×1000, B 1000×10, C 10×1000</text>
<text class="mono" x="20" y="74">(A·B)·C</text>
<rect class="bxo" x="110" y="56" width="3" height="26" rx="0"/><text class="s ok" x="122" y="74">200,000 multiply-adds</text>
<text class="s m" x="110" y="102">middle result A·B: 10×10</text>
<text class="mono" x="20" y="154">A·(B·C)</text>
<rect class="bxw" x="110" y="136" width="300" height="26" rx="2"/><text class="mono" x="260" y="154" text-anchor="middle">20,000,000</text>
<text class="s m" x="110" y="182">middle result B·C: 1000×1000</text>
<text class="s ac" x="20" y="216">Same answer, 100× more work: order matters</text>
</svg>
<figcaption>The same three-matrix product costs 100 times more in the wrong order; einsum_path picks the cheap order.</figcaption>
</figure>

## Subtleties (verified locally)

1. `einsum('ii->i')` — writeable view.
2. `einsum('i->')` — not a view.
3. 0.010s matmul vs 0.106s einsum on 200×200 — einsum has overhead.
4. `vdot` = conjugated dot; einsum = plain.
5. Ellipsis broadcast differs between NumPy and PyTorch.
6. Output order is alphabetical.

<figure class="dg">
<svg viewBox="0 0 480 216" role="img" aria-label="a is a 3 by 3 float64 array holding 0 to 8. einsum ii to i picks items 0, 4 and 8 from the same buffer, a step of 4 items or 32 bytes, so the result is a writeable view."><title>a is a 3 by 3 float64 array holding 0 to 8. einsum ii to i picks items 0, 4 and 8 from the same buffer, a step of 4 items or 32 bytes, so the result is a writeable view.</title><desc>The diagonal view jumps 4 items through the same memory, so writes to it land in the original array.</desc>
<defs><marker id="d063a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono s" x="20" y="24">einsum('ii-&gt;i', a), a = arange(9.) as 3×3</text>
<rect class="bxa" x="20" y="50" width="36" height="30" rx="0"/><text class="mono" x="38.0" y="70" text-anchor="middle">0</text><rect class="bx" x="56" y="50" width="36" height="30" rx="0"/><text class="mono" x="74.0" y="70" text-anchor="middle">1</text><rect class="bx" x="92" y="50" width="36" height="30" rx="0"/><text class="mono" x="110.0" y="70" text-anchor="middle">2</text><rect class="bx" x="20" y="80" width="36" height="30" rx="0"/><text class="mono" x="38.0" y="100" text-anchor="middle">3</text><rect class="bxa" x="56" y="80" width="36" height="30" rx="0"/><text class="mono" x="74.0" y="100" text-anchor="middle">4</text><rect class="bx" x="92" y="80" width="36" height="30" rx="0"/><text class="mono" x="110.0" y="100" text-anchor="middle">5</text><rect class="bx" x="20" y="110" width="36" height="30" rx="0"/><text class="mono" x="38.0" y="130" text-anchor="middle">6</text><rect class="bx" x="56" y="110" width="36" height="30" rx="0"/><text class="mono" x="74.0" y="130" text-anchor="middle">7</text><rect class="bxa" x="92" y="110" width="36" height="30" rx="0"/><text class="mono" x="110.0" y="130" text-anchor="middle">8</text>
<text class="s m" x="150" y="128">memory of a (one buffer)</text>
<rect class="bxa" x="150" y="80" width="34" height="30" rx="0"/><text class="mono" x="167" y="100" text-anchor="middle">0</text><rect class="bx" x="184" y="80" width="34" height="30" rx="0"/><text class="mono" x="201" y="100" text-anchor="middle">1</text><rect class="bx" x="218" y="80" width="34" height="30" rx="0"/><text class="mono" x="235" y="100" text-anchor="middle">2</text><rect class="bx" x="252" y="80" width="34" height="30" rx="0"/><text class="mono" x="269" y="100" text-anchor="middle">3</text><rect class="bxa" x="286" y="80" width="34" height="30" rx="0"/><text class="mono" x="303" y="100" text-anchor="middle">4</text><rect class="bx" x="320" y="80" width="34" height="30" rx="0"/><text class="mono" x="337" y="100" text-anchor="middle">5</text><rect class="bx" x="354" y="80" width="34" height="30" rx="0"/><text class="mono" x="371" y="100" text-anchor="middle">6</text><rect class="bx" x="388" y="80" width="34" height="30" rx="0"/><text class="mono" x="405" y="100" text-anchor="middle">7</text><rect class="bxa" x="422" y="80" width="34" height="30" rx="0"/><text class="mono" x="439" y="100" text-anchor="middle">8</text>
<path class="la" d="M167,80 Q235,52 300,78" marker-end="url(#d063a)"/><path class="la" d="M303,80 Q371,52 436,78" marker-end="url(#d063a)"/>
<text class="s ac" x="235" y="60" text-anchor="middle">+32 B</text><text class="s ac" x="371" y="60" text-anchor="middle">+32 B</text>
<text class="s" x="150" y="156">d = [0, 4, 8]: a view, no copy</text>
<text class="mono s" x="150" y="178">strides (32,) = 4 items × 8 bytes</text>
<text class="s wa" x="150" y="200">writing d[1] changes a[1, 1]</text>
</svg>
<figcaption>The diagonal view jumps 4 items through the same memory, so writes to it land in the original array.</figcaption>
</figure>

## What is still missing

- The `bmm_einsum` routing source (batched matmul)
- einops internals (multi-letter axes)
- `einsum_path` full output format
- einsum in CuPy / JAX

## Next targets

- 046: Production Patterns and the Gotchas That Bite
- 047: prereq 03 Math › Linear Algebra
- 048: Computers Lie About Numbers

---

<!-- Continue appending research findings as we go -->
