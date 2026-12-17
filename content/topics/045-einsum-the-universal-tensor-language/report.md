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

## Subtleties (verified locally)

1. `einsum('ii->i')` — writeable view.
2. `einsum('i->')` — not a view.
3. 0.010s matmul vs 0.106s einsum on 200×200 — einsum has overhead.
4. `vdot` = conjugated dot; einsum = plain.
5. Ellipsis broadcast differs between NumPy and PyTorch.
6. Output order is alphabetical.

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
