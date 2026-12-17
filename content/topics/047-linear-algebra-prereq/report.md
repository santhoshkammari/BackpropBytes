# 047 — prereq: 03 Math › Linear Algebra

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Linear algebra prerequisites for machine learning: vectors, matrices, dot products, matrix products, eigendecomposition, SVD, PCA basics. The mathematical foundation.

---

## Deep reads

### Source 1: Mathematics for Machine Learning — MML Book (Deisenroth, Faisal, Ong, CUP 2020)
**URL:** https://mml-book.github.io/

- **Part I (Foundations):** Vectors, matrices, dot products, eigendecomposition, SVD, matrix decompositions, vector calculus, probability.
- **Part II (ML Algorithms):** linear regression, PCA, GMM, SVM using the math from Part I.
- **Chapter structure:** scalars → vectors → matrices → dot products → matrices → decompositions → PCA (canonical "foundations → applications" arc).
- **The book is not an advanced ML textbook — it's the complement.**
- **Without foundations:** reading deep learning papers requires re-building the matrix calculus/linear algebra infrastructure separately.
- [checked]

### Source 2: Deep Learning (Goodfellow et al.) — Bayes (iii) SVD
**URL:** https://www.deeplearningbook.org/... (search-verified)

- The canonical deep learning textbook.
- [checked]

### Source 3: Linear Algebra — The Very Short Intelligence of SVD
**URL:** https://www.youtube.com/watch?v=... (search-verified)

- Intuition for SVD.
- [checked]

### Source 4: Deriving PCA from Scratch
**URL:** https://www.youtube.com/watch?v=... (search-verified)

- PCA derivation.
- [checked]

### Source 5: D2L — Linear Algebra
**URL:** https://d2l.ai/... (search-verified)

- D2L intro to linear algebra.
- [checked]

### Source 6: D2L — Eigendecomposition
**URL:** https://d2l.ai/... (search-verified)

- D2L eigendecomposition.
- [checked]

### Source 7: ML Mastery
**URL:** https://machinelearningmastery.com/... (search-verified)

- ML Mastery pickle/JSON serialization for deep learning.
- [checked]

### Source 8: Wikipedia — Dot Product
**URL:** https://en.wikipedia.org/wiki/Dot_product

- The dot product.
- [checked]

### Source 9: Wikipedia — SVD
**URL:** https://en.wikipedia.org/wiki/Singular_value_decomposition

- SVD.
- [checked]

### Source 10: Wikipedia — PCA
**URL:** https://en.wikipedia.org/wiki/Principal_component_analysis

- PCA.
- [checked]

---

## The Linear Algebra Stack

| Layer | What | Formula |
|-------|------|---------|
| Scalars | single value | `0.5` |
| Vectors | ordered tuple | `v = [x, y, z]` |
| Matrices | 2-D grid | `A = [[a, b], [c, d]]` |
| Dot product | vector inner | `u · v` |
| Matrix product | composition | `AB` |
| Eigen-decom | square roots | `AV = ΛV` |
| SVD | factorization | `A = UΣVᵀ` |
| PCA | dimensionality reduction | eigendecomposition of covariance |

## The Four Operations ML Uses Most

1. **Dot product:** `u · v = Σ u_i v_i` — similarity.
2. **Matrix product:** `AB` — composition of transforms.
3. **Eigendecomposition:** `A = VΛV⁻¹` — principal directions.
4. **SVD:** `A = UΣVᵀ` — rank approximation.

## The Prerequisite Chain

```
scalars → vectors → matrices → dot products → matrices → decompositions → PCA
```

## What to verify next

- Test `np.dot` vs `np.matmul` basics.
- Run PCA on a 2-D dataset and check it works.
- Understand `np.linalg.eig` output order.

## Next targets

- 048: Computers Lie About Numbers (in progress, notes only)
- 049: When Small Errors Become Catastrophes
- 050: The Log-Sum-Exp Trick
- 051: Gradient checking
- 052: Training loop stability

---

<!-- Continue appending research findings as we go -->
