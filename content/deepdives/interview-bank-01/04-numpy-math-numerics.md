# Band C — NumPy, math and numerics

Q31–Q45. Shapes, strides and the floating-point facts that decide whether a result is real.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Broadcasting: a 3 by 1 column plus a 1 by 4 row gives a 3 by 4 result. Align shapes from the right; a dimension of 1 is stretched, not copied.">
<text class="h" x="240" y="20" text-anchor="middle">(3, 1) + (1, 4) → (3, 4)</text>
<text class="s m" x="33" y="42" text-anchor="middle">(3, 1)</text>
<rect class="bxa" x="20" y="50" width="26" height="26"/><rect class="bxa" x="20" y="76" width="26" height="26"/><rect class="bxa" x="20" y="102" width="26" height="26"/>
<text class="s" x="33" y="68" text-anchor="middle">10</text><text class="s" x="33" y="94" text-anchor="middle">20</text><text class="s" x="33" y="120" text-anchor="middle">30</text>
<text x="70" y="97" text-anchor="middle">+</text>
<text class="s m" x="142" y="42" text-anchor="middle">(1, 4)</text>
<rect class="bxa" x="90" y="50" width="26" height="26"/><rect class="bxa" x="116" y="50" width="26" height="26"/><rect class="bxa" x="142" y="50" width="26" height="26"/><rect class="bxa" x="168" y="50" width="26" height="26"/>
<text class="s" x="103" y="68" text-anchor="middle">1</text><text class="s" x="129" y="68" text-anchor="middle">2</text><text class="s" x="155" y="68" text-anchor="middle">3</text><text class="s" x="181" y="68" text-anchor="middle">4</text>
<text class="s m" x="142" y="104" text-anchor="middle">=</text>
<text class="s m" x="142" y="124" text-anchor="middle">(3, 4)</text>
<rect class="bxo" x="90" y="132" width="26" height="26"/><rect class="bxo" x="116" y="132" width="26" height="26"/><rect class="bxo" x="142" y="132" width="26" height="26"/><rect class="bxo" x="168" y="132" width="26" height="26"/>
<rect class="bxo" x="90" y="158" width="26" height="26"/><rect class="bxo" x="116" y="158" width="26" height="26"/><rect class="bxo" x="142" y="158" width="26" height="26"/><rect class="bxo" x="168" y="158" width="26" height="26"/>
<rect class="bxo" x="90" y="184" width="26" height="26"/><rect class="bxo" x="116" y="184" width="26" height="26"/><rect class="bxo" x="142" y="184" width="26" height="26"/><rect class="bxo" x="168" y="184" width="26" height="26"/>
<text class="s" x="103" y="150" text-anchor="middle">11</text><text class="s" x="129" y="150" text-anchor="middle">12</text><text class="s" x="155" y="150" text-anchor="middle">13</text><text class="s" x="181" y="150" text-anchor="middle">14</text>
<text class="s" x="103" y="176" text-anchor="middle">21</text><text class="s" x="129" y="176" text-anchor="middle">22</text><text class="s" x="155" y="176" text-anchor="middle">23</text><text class="s" x="181" y="176" text-anchor="middle">24</text>
<text class="s" x="103" y="202" text-anchor="middle">31</text><text class="s" x="129" y="202" text-anchor="middle">32</text><text class="s" x="155" y="202" text-anchor="middle">33</text><text class="s" x="181" y="202" text-anchor="middle">34</text>
<line class="gr" x1="230" y1="40" x2="230" y2="215"/>
<text class="s" x="246" y="60">Align from the right:</text>
<text class="s mono" x="246" y="82">3 1</text>
<text class="s mono" x="246" y="98">1 4</text>
<text class="s mono m" x="246" y="120">3 4</text>
<text class="s" x="246" y="150">equal, or one is 1:</text>
<text class="s" x="246" y="168">that axis is stretched.</text>
<text class="s wa" x="246" y="194">No data is copied for</text>
<text class="s wa" x="246" y="210">the inputs, but the result</text>
<text class="s wa" x="246" y="226">is fully materialized.</text>
</svg>
<figcaption>Line the shapes up on the right; a 1 stretches to the other size.</figcaption>
</figure>

### 31. What are the four ingredients of an ndarray? (concept)

A pointer to a data buffer, a dtype (with an itemsize), a shape, and strides in bytes per axis. `np.arange(6, dtype=np.int64).reshape(2, 3)` has shape `(2, 3)` and strides `(24, 8)`: moving one row jumps 24 bytes, one column 8. Element `[1, 2]` sits at offset `1*24 + 2*8 = 40`. `a.T` swaps shape and strides without touching data. Strides can be negative (`a[::-1]`), zero (`np.broadcast_to`), or overlapping (`as_strided`), which is why "array" does not imply "contiguous". `a.base` and `a.flags` tell you what you actually have.

**Learn:** [Anatomy of an ndarray](../learn/21-anatomy-of-an-ndarray.html)

### 32. When does NumPy give you a view, and when a copy? (concept)

Basic slicing (`a[1:3]`, `a[:, 0]`) is a view. Advanced indexing (a list, an integer array, a boolean mask) is always a copy. `transpose` and most `reshape` calls are views when the layout allows. `ravel()` returns a view if it can and a copy otherwise; `flatten()` always copies. `a.T.reshape(-1)` copies because the transposed data is not contiguous. Mutating a view changes the original, mutating a copy does not, and `arr.base is None` usually means it owns its data. Keep a copy deliberately when you need to preserve the source or change dtype.

**Learn:** [Reshaping and indexing](../learn/22-reshaping-and-indexing.html)

### 33. State the broadcasting rules, and give a case that fails. (math)

Compare shapes from the right, padding the shorter one with 1s on the left. Each pair must be equal or contain a 1; the result takes the larger size, and the 1 side is stretched conceptually without copying. `(3, 1) + (1, 4)` → `(3, 4)`. `(3, 2) + (3, 4)` fails because the trailing 2 and 4 differ and neither is 1. A `(N,)` vector plus an `(N, 1)` column gives `(N, N)`, not per-row arithmetic, which is a common silent bug. Memory is the flip side: `(10000, 1) - (1, 10000)` allocates an 800 MB float64 result.

**Learn:** [Broadcasting](../learn/23-broadcasting.html)

### 34. Vectorize a pairwise Euclidean distance matrix. (coding)

```python
def pairwise(A, B):                       # (n, d), (m, d) -> (n, m)
    diff = A[:, None, :] - B[None, :, :]   # (n, m, d), big
    return np.sqrt(np.einsum("nmd,nmd->nm", diff, diff))

# lower memory: chunk A, or
from scipy.spatial.distance import cdist
D = cdist(A, B)                          # BLAS-backed, no n*m*d tensor
```

The vectorized version wins because the inner loop is C over a contiguous buffer (SIMD, no Python object per element), while a Python double loop boxes every number and pays interpreter overhead per operation. The first version trades memory for speed; chunk it when `n*m*d` is large.

**Learn:** [Why arrays: vectorization](../learn/20-why-arrays-vectorization.html)

### 35. Read this einsum aloud: `np.einsum("bij,bjk->bik", A, B)`. (math)

Repeated letters that appear only on the input side (`j`) are summed; letters on the output (`b`, `i`, `k`) are kept; the `b` prefix is a batch axis that just rides along. So it is batched matrix multiplication, equivalent to `A @ B`. Other useful ones: `"ij,jk->ik"` is matmul, `"ij->ji"` transpose, `"ii->i"` diagonal, `"bqd,bkd->bqk"` attention scores, `"bqk,bkd->bqd"` the weighted value sum. For three or more operands, `optimize=True` chooses a contraction order. Think of it as a loop spec with named axes; it often calls BLAS for matmul-shaped cases.

**Learn:** [einsum and tensor contractions](../learn/24-einsum-and-tensor-contractions.html)

### 36. What is surprising about `np.array([250], np.uint8) + 10`? (concept)

It prints `[4]`: 260 wraps modulo 256, because the dtype is a fixed-width C integer and there is no automatic promotion to a wider type for arrays. With NumPy 2's NEP 50 rules, Python scalars are "weak": `np.array([1], np.int8) + 200` raises `OverflowError` (200 does not fit int8) while `+ 127` wraps to `-128` with a `RuntimeWarning`. Floating point has the same trap: `np.float32(1e8) + 1 - 1e8` is 0 because the sum is accumulated in float32. Check `.dtype`, cast explicitly, and use a float64 accumulator for large sums.

**Learn:** [Anatomy of an ndarray](../learn/21-anatomy-of-an-ndarray.html)

### 37. Which shape bugs actually reach production? (concept)

Forgetting `keepdims=True` so a reduction cannot broadcast back; transposing a 1-D vector (a no-op) instead of using `v[:, None]`; mixing basic and advanced indexing, where the advanced axes jump to the front; and using `reshape` to fix an axis-order mistake, which happily returns a legal shape with the wrong logical order instead of raising. Test transforms on `np.arange(24).reshape(2, 3, 4)`, where every value is unique, and assert shapes at each step. If the axis order is wrong, `transpose` it; do not `reshape` and hope.

**Learn:** [Production gotchas](../learn/25-production-gotchas.html)

### 38. What are NaN's rules, and how do you work with missing data? (concept)

IEEE NaN means "not a number": `nan != nan` is true, every other comparison is false, and arithmetic propagates it. Test with `np.isnan` or `math.isnan`, never `==`. Reductions: `np.mean` returns nan, `np.nanmean` skips; pandas `mean` skips by default (`skipna=True`) and pandas `sum` treats NA as 0, while `numpy.std(series)` does not skip. In pandas the sentinels differ: `np.nan` for float, `NaT` for datetimes, `None` for object, `pd.NA` for nullable dtypes. `pd.NA` propagates three-valued logic and `bool(pd.NA)` raises. Decide per column whether to fill, interpolate or drop.

**Learn:** [Floating point and stability](../learn/26-floating-point-and-stability.html)

### 39. Why is `0.1 + 0.2 != 0.3`, and how do you compare floats? (math)

0.1 and 0.2 are not representable in binary floating point; each is stored as the nearest double, and their sum rounds to 0.30000000000000004. The gap between adjacent doubles (an ULP) grows with magnitude: 2.22e-16 near 1.0, much larger near 1e16. Compare with a tolerance: `math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)` or `np.allclose`, and use a relative tolerance for large values. Never use `==` on computed floats, and never use floats for money: use integer cents or `Decimal`.

**Learn:** [Floating point and stability](../learn/26-floating-point-and-stability.html)

### 40. What is catastrophic cancellation, and how do you fix it? (math)

Subtracting two nearly equal numbers cancels their leading digits, so the result is dominated by the rounding error already in the inputs. `1e16 + 1 - 1e16` evaluates to 0. The one-pass variance `E[x²] − E[x]²` returned −128 instead of 22.5 on `[1e9+4, 1e9+7, 1e9+13, 1e9+16]`. Fixes: rewrite the formula (two-pass variance, Welford, log-sum-exp), or use compensated summation. `math.fsum` is exact for this and Neumaier is robust; plain Kahan still returned 0 on `[1e16, 1, -1e16]`, so test the pathological order. Even a stable algorithm is limited by the problem's condition number: no code can recover digits the input data never had.

**Learn:** [Floating point and stability](../learn/26-floating-point-and-stability.html)

### 41. Derive the numerically stable softmax. (math)

`softmax(x) = exp(x) / Σ exp(x)` overflows when any `x > 709.8` in float64 (88.7 in float32, 11.1 in float16), giving `inf/inf = nan`. Because softmax is shift-invariant, subtract the max `m`: `softmax(x) = exp(x − m) / Σ exp(x − m)`. Now every exponent is ≤ 0 and one is exactly 1, so the denominator lies in `[1, n]` and cannot overflow or underflow to zero. `logsumexp(x) = m + log Σ exp(x − m)`; `log_softmax = x − logsumexp(x)`. `np.logaddexp.reduce` and `scipy.special.logsumexp` do it for you. Keep cross-entropy in logits.

**Learn:** [Floating point and stability](../learn/26-floating-point-and-stability.html)

### 42. Compare fp32, fp16, bf16 and fp8, and explain loss scaling. (concept)

One sign bit each: fp32 has 8 exponent and 23 mantissa bits; fp16 has 5 and 10 (max 65504, min normal 6.1e-5, eps 9.8e-4); bf16 has 8 and 7 (fp32's range, coarser precision, eps 7.8e-3); fp8 comes as e4m3 (max 448, more precision) and e5m2 (wider range, used for gradients) with per-tensor or per-block scaling. fp16's narrow range makes small gradients underflow, so mixed-precision training multiplies the loss by a scale before backward and unscales before the optimizer step (dynamic scaling halves on inf/NaN). bf16 needs no scaling because its range matches fp32. Keep master weights and reductions in fp32.

**Learn:** [Lineage: training precision formats](../learn/27-lineage-training-precision-formats.html)

### 43. Why `np.linalg.solve(A, b)` instead of `inv(A) @ b`? (math)

`solve` factors `A` once (LU, or Cholesky for SPD) and does a triangular solve; `inv(A) @ b` computes the full inverse first, which costs extra work and adds extra rounding. On an 8×8 Hilbert matrix (condition number 1.5e10), the residual was 1e-11 for `solve` versus 4e-7 for `inv`. The real limit is conditioning: a relative error in `b` can be amplified by κ(A) in `x`, so a huge condition number means few trustworthy digits regardless of algorithm. For least squares or a rank-deficient `A`, use `lstsq`; for sparse systems, a sparse solver.

**Learn:** [Linear algebra at scale](../learn/28-linear-algebra-at-scale.html)

### 44. What does the SVD give you, and when do you use a truncated one? (math)

`A = U Σ Vᵀ`, with orthonormal `U` and `V` and non-negative singular values on the diagonal of Σ. The singular values are the axis lengths of the image ellipsoid; `σmax/σmin` is the condition number for square `A`. Keeping the top `k` gives the best rank-k approximation in Frobenius and spectral norm (Eckart–Young), which is exactly what PCA, latent semantic analysis, compression and the pseudoinverse use. Dense `np.linalg.svd` is O(m n²); for a large sparse matrix use `scipy.sparse.linalg.svds`, an iterative method that returns only the top k and needs `k < min(m, n)`.

**Learn:** [SciPy](../learn/29-scipy.html)

### 45. Two models are evaluated on the same folds. Which t-test, and what does the p-value mean? (math)

Paired: `scipy.stats.ttest_rel(a, b)` on the per-fold scores (or on the differences), because each pair shares the same fold and the samples are not independent. `ttest_ind` assumes independent groups and is the wrong test here, and usually less powerful. The p-value is `P(data this extreme | H0 true)`, not the probability that H0 is true, and not an effect size: report the mean difference and its confidence interval. Correct for multiple comparisons (Bonferroni or Holm) when testing many models, and remember CV folds are not independent samples, so the p-value is optimistic; repeated or nested CV is stronger evidence.

**Learn:** [SciPy](../learn/29-scipy.html)
