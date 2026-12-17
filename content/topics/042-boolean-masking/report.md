# 42 — Boolean masking

**Part:** Python & Scientific Computing
**Status:** studying

## What we are looking at

Boolean masking (NumPy's "Boolean Array Indexing") is the practice of passing a boolean array of the same shape as a data array into `x[boolean_mask]`. The mask (a boolean array as selector) selects (or assigns to) only the elements where it is True. It is one of three forms of advanced indexing — the others are integer array indexing and basic slicing.

## Research log

### Sources collected (14 notes)

| # | File | Source | Key claim |
|---|------|--------|-----------|
| 1 | [01-numpy-official-docs-indexing.md](notes/01-numpy-official-docs-indexing.md) | https://numpy.org/doc/stable/user/basics.indexing.html | Single boolean array ≡ `x[obj.nonzero()]`. Copy, not view. NaN filter example documented. |
| 2 | [02-scipy-cookbook-indexing.md](notes/02-scipy-cookbook-indexing.md) | https://scipy.github.io/old-wiki/pages/Cookbook/Indexing | Multi-boolean mask == diagonal pairing via `nonzero()`; `ix_()` fixes it. |
| 3 | [03-so-boolean-vs-where.md](notes/03-so-boolean-vs-where.md) | https://stackoverflow.com/questions/67468493 | `arr[mask]` 534 ns vs `arr[np.where(mask)]` 2.18 µs. `np.where(cond)` = `cond.nonzero()`. |
| 4 | [04-so-weird-2d-boolean.md](notes/04-so-weird-2d-boolean.md) | https://stackoverflow.com/questions/7820809 | `a[m1,m2] == a[m1.nonzero(), m2.nonzero()]` — diagonal only. `ix_` = cross product. |
| 5 | [05-medium-high-performance-booleans.md](notes/05-medium-high-performance-booleans.md) | https://medium.com/swlh/high-performance-boolean-indexing-in-numpy-and-pandas-7fb5d84e28ed | "create a mask of True/False values, apply this mask directly". Row/column selection example. |
| 6 | [06-numpy-ma-masking-tutorial.md](notes/06-numpy-ma-masking-tutorial.md) | https://numpy.org/doc/stable/reference/maskedarray.generic.html | Masked array = ndarray + boolean mask + fill_value. `~mask` as index. `masked_invalid` for NaN. |
| 7 | [07-pandas-indexing-masking.md](notes/07-pandas-indexing-masking.md) | https://pandas.pydata.org/docs/user_guide/indexing.html | NA in boolean mask → False. `mask()` = inverse of `where()`. `df.filter(cond=...)`. |
| 8 | [08-itpathshaala-boolean-masks.md](notes/08-itpathshaala-boolean-masks.md) | https://www.itpathshaala.com/tutorials/numpy/boolean-masks-and-indexing.html | 6-step beginner tutorial. `&` not `and`. |
| 9 | [09-so-masked-array-dtype.md](notes/09-so-masked-array-dtype.md) | https://stackoverflow.com/questions/38454972 | dtype rule: int mask → length of mask (selection); bool mask → count of True (filter). Masked arrays use `.compressed()`. |
| 10 | [10-numpy-issue-30720-empty-mask.md](notes/10-numpy-issue-30720-empty-mask.md) | https://github.com/numpy/numpy/issues/30720 | `a[[False],[True,True]]` → shape mismatch (0,) vs (2,). jakevdp: boolean indices can't broadcast directly like integer ones. |
| 11 | [11-reintech-optimizing.md](notes/11-reintech-optimizing.md) | https://reintech.io/blog/optimizing-boolean-masked-array-operations-numpy | 10–100× speedup over loops. `&`/`|`/`~` not `and`/`or`. masked arrays beat NaN. |
| 12 | [12-plus2net-vectorization.md](notes/12-plus2net-vectorization.md) | https://www.plus2net.com/python/numpy-vectorization-patterns.php | `out_vec = np.where(x % 2 == 1, 0, x)` vs `out_loop`. timeit side-by-side. |
| 13 | [13-scikit-learn-preprocessing.md](notes/13-scikit-learn-preprocessing.md) | https://scikit-learn.org/0.19/modules/preprocessing.html | Binarization = threshold → boolean values. Imputation replaces NaNs. |
| 14 | [14-medium-day-36-numpy-masks.md](notes/14-medium-day-36-numpy-masks.md) | https://medium.com/@ratnesh3345/day-36-numpy-day-2-indexing-slicing-boolean-masks-8a404837ce5c | "A boolean mask is just an array of True/False values the same shape as your data" (Day 36 series). |

### Key findings

1. **Core mechanics:** A boolean array index is equivalent to `x[b.nonzero()]` where `nonzero()` returns a tuple of integer index arrays, one per dimension. Advanced indexing always returns a **copy**, never a view (docs).
2. **Efficiency:** `arr[mask]` is 4× faster than `arr[np.where(mask)]` on small arrays (534 ns vs 2.18 µs) because `np.where(cond)` detours through `nonzero()` (SO by hpaulj, NumPy maintainer).
3. **The mask-vs-dtype trap:** An integer array of 0/1 used as an index is a **selection/lookup** (`data[mask2]` → length = len(mask)); a boolean array is a **filter** (`data[mask1]` → length = count of True). Coerce with `.astype(bool)`.
4. **Multi-dimension gotcha:** Multiple boolean masks broadcast against each other's `nonzero()` counts — diagonal pairing only. `np.ix_()` is required for cross-product selection.
5. **NaN & missing data:** `np.isnan(x)` + `~mask` filters NaNs; `numpy.ma` (masked arrays) keeps the original data with a boolean `mask` + `fill_value` instead of NaN pollution. pandas propagates NA in a boolean mask as False.
6. **ML context:** scikit-learn's `Binarizer` thresholdes features to boolean values for Bernoulli models; preprocessing pipelines use boolean masks to dropout or impute missing values.

### Subtopic coverage (12 asks)

| # | Subtopic | Sources |
|---|----------|---------|
| 1 | Boolean masking — core concept | 01, 05, 08, 14 |
| 2 | Boolean indexing vs boolean mask | 01, 09 |
| 3 | Boolean array as a selector | 01, 05, 07, 08 |
| 4 | Internal representation | 01, 02, 06 |
| 5 | ML/data-science examples | 05, 07, 13 |
| 6 | Boolean masks vs np.where | 03, 07, 12 |
| 7 | Broadcasting + boolean masks | 01, 02, 04, 12 |
| 8 | Boolean masking + fancy indexing | 01, 02, 04, 10 |
| 9 | Boolean mask vs direct indexing | 09, 01, 10 |
| 10 | Efficiency examples | 03, 11, 12 |
| 11 | Interview threads | 04, 03, 14 |
| 12 | Edge cases — NaN, rounding | 06, 07, 13, 10 |

## What to verify next

- Run the examples above (534 ns / 2.18 µs citation) locally with timeit to confirm on this box.
- Check `tree.json` — this topic has no entry yet; the learner will add it after the report is complete.
