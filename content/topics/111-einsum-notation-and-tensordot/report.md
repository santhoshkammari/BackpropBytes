# 111 — einsum notation and tensordot

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

einsum turns a contraction into a label string: each letter labels a dimension of an operand, repeated letters multiply the values along that axis, letters omitted from the output are summed, and the output indices define both shape and order. `'ij,jk->ik'` is matmul; `'ii'` is the trace; `'i,j->ij'` is the outer product; `'i->'` is a sum; `'ij->ji'` is a transpose. In implicit mode the output is alphabetical; explicit mode with `->` sets the output order. The ellipsis `...` enables broadcasting (`'...i->...'` is `np.sum(a, axis=-1)`), and a leftmost product is spelled `'ij...,jk...->ik...'`. tensordot is the same operation: `np.tensordot(a,b,axes=([1,0],[0,1]))` matches `np.einsum('ijk,jil->kl', a, b)`. The practical statement: einsum is a compact tensor-contraction language for common operations, suitable for 3+ dimensions where `transpose + reshape + sum` gets hard to read. Performance: built-in einsum without `optimize=True` is not always BLAS-fast; `optimize=True` activates the contraction path via tensordot.

## Deep reads

### Source 1: NumPy docs — einsum notation
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.einsum
**Author:** NumPy Documentation

- "The Einstein summation convention can be used to compute many multi-dimensional, linear algebraic array operations. einsum provides a succinct way of representing these."
- "Whenever a label is repeated it is summed, so `np.einsum('i,i', a, b)` is equivalent to `np.inner(a,b)`. If a label appears only once, it is not summed, so `np.einsum('i', a)` produces a view of `a` with no changes."
- "A further example `np.einsum('ij,jk', a, b)` describes traditional matrix multiplication and is equivalent to `np.matmul(a,b)`. Repeated subscript labels in one operand take the diagonal. For example, `np.einsum('ii', a)` is equivalent to `np.trace(a)`."
- "In implicit mode, the chosen subscripts are important since the axes of the output are reordered alphabetically. This means that `np.einsum('ij', a)` doesn't affect a 2D array, while `np.einsum('ji', a)` takes its transpose."
- "In explicit mode the output can be directly controlled by specifying output subscript labels. This requires the identifier '->'. The call `np.einsum('i->', a)` is like `np.sum(a)` if `a` is a 1-D array, and `np.einsum('ii->i', a)` is like `np.diag(a)`."
- "To enable and control broadcasting, use an ellipsis. ... `np.einsum('...i->...', a)` is like `np.sum(a, axis=-1)` for array `a` of any shape."
- Tensor contraction: "np.einsum('ijk,jil->kl', a, b)" equals "np.tensordot(a,b, axes=([1,0],[0,1]))".

### Source 2: ajcr — A basic introduction to NumPy's einsum: the three rules
**URL:** https://ajcr.net/Basic-guide-to-einsum/
**Author:** ajcr

- "To understand how the output array is calculated, remember these three rules: 1. Repeating letters between input arrays means that values along those axes will be multiplied together. 2. Omitting a letter from the output means that values along that axis will be summed. 3. We can return the unsummed axes in any order we like."
- "If we leave out the arrow `->`, NumPy will take the labels that appeared once and arrange them in alphabetical order."
- "Note that with `np.einsum('ij,jk->ik', A, B)`, the function doesn't construct a 3D array and then sum, it just accumulates the sums into a 2D array."
- Rosetta Stone: `('i,i->i', A, B)` = element-wise; `('i,i', A, B)` = inner; `('i,j->ij', A, B)` = outer; `('ii', A)` = trace; `('ij,jk', A, B)` = matmul; `('ii->i', A)` = diag.
- "Finally, einsum is not always the fastest option in NumPy. Functions such as `dot` and `inner` often link to lightening-quick BLAS routines which can outperform einsum... The `tensordot` function is also worth comparing for speed."

### Source 3: Joy of einsum — the three rules, Rosetta Stone, optimize
**URL:** https://einsum.com/
**Author:** Joy of einsum

- "One function to rule them all. NumPy's `np.einsum` uses Einstein summation notation to express tensor operations in a single, readable string."
- "The Three Rules of einsum: 1. Repeated indices are summed over... `'ik,kj->ij'` — k is repeated and absent from the output, so we sum over it. 2. Output indices determine the shape... `'ij->ji'` is a transpose; `'ij->i'` sums out j. 3. Free indices are broadcast... `'bi,ij->bj'` — b only appears in the first input, acting as a batch dimension."
- "Batch Matrix Multiply: `C = np.einsum('bik,bkj->bij', A, B)` — Just add 'b'. Done."
- Rosetta Stone table: vector dot `einsum('i,i->', a, b)` = `np.dot`; outer `einsum('i,j->ij', a, b)` = `np.outer`; matmul `einsum('ik,kj->ij', A, B)` = `A @ B`; transpose `einsum('ij->ji', A)` = `A.T`; trace `einsum('ii->', A)` = `np.trace`.
- "Use optimize=True for big contractions. `np.einsum('abc,bcd,cde->ae', X, Y, Z, optimize=True)` NumPy will find an efficient contraction order automatically (via `np.einsum_path`). For chains of 3+ tensors, this can be orders of magnitude faster."

## The single fact

einsum is a contraction language: repeat multiplies, omit sums, `->` names the output. `'ij,jk->ik'` is matmul, tensordot matches, and `optimize=True` activates the BLAS path.

## Source list

1. `numpy-docs-einsum.md` — the full spec: labels, repeated=so, omitted=sum, explicit/implicit, ellipsis, tensordot
2. `ajcr-einsum.md` — the three rules + Rosetta Stone table
3. `einsum-joy.md` — three rules, Rosetta Stone, optimize, tensordot-equivalence