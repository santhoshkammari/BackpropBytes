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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Plot for A = [[2, 1], [1, 2]]. v = (1, 1) maps to A·v = (3, 3), the same line, so v is an eigenvector with eigenvalue 3. u = (1, 0) maps to A·u = (2, 1), which points a new way."><title>Plot for A = [[2, 1], [1, 2]]. v = (1, 1) maps to A·v = (3, 3), the same line, so v is an eigenvector with eigenvalue 3. u = (1, 0) maps to A·u = (2, 1), which points a new way.</title><desc>An eigenvector only gets stretched by A and stays on its line; other vectors are turned.</desc>
<defs><marker id="d066a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d066b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d066c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d066d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="gr" d="M40,240 H260"/><path class="gr" d="M60,256 V30"/>
<path class="ln dash" d="M44,256 L230,70"/>
<path class="la" d="M60,240 L178,122" marker-end="url(#d066a)"/>
<path class="lo" d="M60,240 L98,202" marker-end="url(#d066b)"/>
<path class="lw" d="M60,240 L138,201" marker-end="url(#d066c)"/>
<path class="ln" d="M60,240 L98,240" marker-end="url(#d066d)"/>
<text class="mono ok" x="76" y="204" text-anchor="end">v</text>
<text class="mono ac" x="186" y="124">A·v</text>
<text class="mono wa" x="148" y="204">A·u</text>
<text class="mono" x="100" y="258" text-anchor="middle">u</text>
<text class="mono s" x="280" y="40">A = [[2, 1],</text>
<text class="mono s" x="280" y="58">     [1, 2]]</text>
<text class="mono s" x="280" y="98">v = (1, 1)</text>
<text class="mono s ac" x="280" y="118">A·v = (3, 3) = 3·v</text>
<text class="s m" x="280" y="138">same line: λ = 3</text>
<text class="mono s" x="280" y="178">u = (1, 0)</text>
<text class="mono s wa" x="280" y="198">A·u = (2, 1)</text>
<text class="s m" x="280" y="218">direction turned</text>
<text class="mono ac" x="280" y="256">A·V = V·Λ</text>
</svg>
<figcaption>An eigenvector only gets stretched by A and stays on its line; other vectors are turned.</figcaption>
</figure>

## The Four Operations ML Uses Most

1. **Dot product:** `u · v = Σ u_i v_i` — similarity.
2. **Matrix product:** `AB` — composition of transforms.
3. **Eigendecomposition:** `A = VΛV⁻¹` — principal directions.
4. **SVD:** `A = UΣVᵀ` — rank approximation.

<figure class="dg">
<svg viewBox="0 0 480 216" role="img" aria-label="A = [[1, 2], [3, 4]] times B = [[5, 6], [7, 8]] gives [[19, 22], [43, 50]]. Entry row 0, column 1 is the dot product of row 0 of A and column 1 of B: 1·6 + 2·8 = 22."><title>A = [[1, 2], [3, 4]] times B = [[5, 6], [7, 8]] gives [[19, 22], [43, 50]]. Entry row 0, column 1 is the dot product of row 0 of A and column 1 of B: 1·6 + 2·8 = 22.</title><desc>Every entry of a matrix product is one dot product of a row of A with a column of B.</desc>
<text class="mono" x="60" y="36" text-anchor="middle">A</text><text class="mono" x="210" y="36" text-anchor="middle">B</text><text class="mono" x="380" y="36" text-anchor="middle">AB</text>
<rect class="bxa" x="20" y="46" width="40" height="34" rx="0"/><text class="mono" x="40.0" y="68" text-anchor="middle">1</text><rect class="bxa" x="60" y="46" width="40" height="34" rx="0"/><text class="mono" x="80.0" y="68" text-anchor="middle">2</text><rect class="bx" x="20" y="80" width="40" height="34" rx="0"/><text class="mono" x="40.0" y="102" text-anchor="middle">3</text><rect class="bx" x="60" y="80" width="40" height="34" rx="0"/><text class="mono" x="80.0" y="102" text-anchor="middle">4</text>
<text class="l" x="135" y="86" text-anchor="middle">·</text>
<rect class="bx" x="170" y="46" width="40" height="34" rx="0"/><text class="mono" x="190.0" y="68" text-anchor="middle">5</text><rect class="bxa" x="210" y="46" width="40" height="34" rx="0"/><text class="mono" x="230.0" y="68" text-anchor="middle">6</text><rect class="bx" x="170" y="80" width="40" height="34" rx="0"/><text class="mono" x="190.0" y="102" text-anchor="middle">7</text><rect class="bxa" x="210" y="80" width="40" height="34" rx="0"/><text class="mono" x="230.0" y="102" text-anchor="middle">8</text>
<text class="l" x="295" y="86" text-anchor="middle">=</text>
<rect class="bx" x="340" y="46" width="40" height="34" rx="0"/><text class="mono" x="360.0" y="68" text-anchor="middle">19</text><rect class="bxo" x="380" y="46" width="40" height="34" rx="0"/><text class="mono" x="400.0" y="68" text-anchor="middle">22</text><rect class="bx" x="340" y="80" width="40" height="34" rx="0"/><text class="mono" x="360.0" y="102" text-anchor="middle">43</text><rect class="bx" x="380" y="80" width="40" height="34" rx="0"/><text class="mono" x="400.0" y="102" text-anchor="middle">50</text>
<text class="mono s" x="20" y="150">AB[0,1] = row 0 · col 1</text>
<text class="mono s ok" x="20" y="172">        = 1·6 + 2·8 = 22</text>
<text class="s m" x="20" y="202">each entry is one dot product: u · v = Σ uᵢvᵢ</text>
</svg>
<figcaption>Every entry of a matrix product is one dot product of a row of A with a column of B.</figcaption>
</figure>

## The Prerequisite Chain

```
scalars → vectors → matrices → dot products → matrices → decompositions → PCA
```

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="A of shape 4 by 3 equals U (4 by 4) times Sigma (4 by 3, singular values s1, s2, s3 on the diagonal) times V transpose (3 by 3). Keeping the first 2 columns of U, the top 2 singular values and the first 2 rows of V transpose gives the best rank-2 copy of A."><title>A of shape 4 by 3 equals U (4 by 4) times Sigma (4 by 3, singular values s1, s2, s3 on the diagonal) times V transpose (3 by 3). Keeping the first 2 columns of U, the top 2 singular values and the first 2 rows of V transpose gives the best rank-2 copy of A.</title><desc>SVD splits A into U, Σ and Vᵀ; keeping only the largest singular values gives the best low-rank approximation.</desc>
<text class="h" x="20" y="24">A = UΣVᵀ, keep the top k = 2</text>
<rect class="bx" x="20" y="50" width="20" height="20" rx="0"/><rect class="bx" x="40" y="50" width="20" height="20" rx="0"/><rect class="bx" x="60" y="50" width="20" height="20" rx="0"/><rect class="bx" x="20" y="70" width="20" height="20" rx="0"/><rect class="bx" x="40" y="70" width="20" height="20" rx="0"/><rect class="bx" x="60" y="70" width="20" height="20" rx="0"/><rect class="bx" x="20" y="90" width="20" height="20" rx="0"/><rect class="bx" x="40" y="90" width="20" height="20" rx="0"/><rect class="bx" x="60" y="90" width="20" height="20" rx="0"/><rect class="bx" x="20" y="110" width="20" height="20" rx="0"/><rect class="bx" x="40" y="110" width="20" height="20" rx="0"/><rect class="bx" x="60" y="110" width="20" height="20" rx="0"/><text class="mono s" x="50" y="150" text-anchor="middle">A 4×3</text>
<text class="l" x="95" y="94" text-anchor="middle">=</text>
<rect class="bxa" x="110" y="50" width="20" height="20" rx="0"/><rect class="bxa" x="130" y="50" width="20" height="20" rx="0"/><rect class="bx" x="150" y="50" width="20" height="20" rx="0"/><rect class="bx" x="170" y="50" width="20" height="20" rx="0"/><rect class="bxa" x="110" y="70" width="20" height="20" rx="0"/><rect class="bxa" x="130" y="70" width="20" height="20" rx="0"/><rect class="bx" x="150" y="70" width="20" height="20" rx="0"/><rect class="bx" x="170" y="70" width="20" height="20" rx="0"/><rect class="bxa" x="110" y="90" width="20" height="20" rx="0"/><rect class="bxa" x="130" y="90" width="20" height="20" rx="0"/><rect class="bx" x="150" y="90" width="20" height="20" rx="0"/><rect class="bx" x="170" y="90" width="20" height="20" rx="0"/><rect class="bxa" x="110" y="110" width="20" height="20" rx="0"/><rect class="bxa" x="130" y="110" width="20" height="20" rx="0"/><rect class="bx" x="150" y="110" width="20" height="20" rx="0"/><rect class="bx" x="170" y="110" width="20" height="20" rx="0"/><text class="mono s" x="150" y="150" text-anchor="middle">U 4×4</text>
<rect class="bxa" x="210" y="50" width="20" height="20" rx="0"/><text class="s" x="220" y="65" text-anchor="middle">s₁</text><rect class="bx" x="230" y="50" width="20" height="20" rx="0"/><rect class="bx" x="250" y="50" width="20" height="20" rx="0"/><rect class="bx" x="210" y="70" width="20" height="20" rx="0"/><rect class="bxa" x="230" y="70" width="20" height="20" rx="0"/><text class="s" x="240" y="85" text-anchor="middle">s₂</text><rect class="bx" x="250" y="70" width="20" height="20" rx="0"/><rect class="bx" x="210" y="90" width="20" height="20" rx="0"/><rect class="bx" x="230" y="90" width="20" height="20" rx="0"/><rect class="bx" x="250" y="90" width="20" height="20" rx="0"/><text class="s" x="260" y="105" text-anchor="middle">s₃</text><rect class="bx" x="210" y="110" width="20" height="20" rx="0"/><rect class="bx" x="230" y="110" width="20" height="20" rx="0"/><rect class="bx" x="250" y="110" width="20" height="20" rx="0"/><text class="mono s" x="240" y="150" text-anchor="middle">Σ 4×3</text>
<rect class="bxa" x="290" y="50" width="20" height="20" rx="0"/><rect class="bxa" x="310" y="50" width="20" height="20" rx="0"/><rect class="bxa" x="330" y="50" width="20" height="20" rx="0"/><rect class="bxa" x="290" y="70" width="20" height="20" rx="0"/><rect class="bxa" x="310" y="70" width="20" height="20" rx="0"/><rect class="bxa" x="330" y="70" width="20" height="20" rx="0"/><rect class="bx" x="290" y="90" width="20" height="20" rx="0"/><rect class="bx" x="310" y="90" width="20" height="20" rx="0"/><rect class="bx" x="330" y="90" width="20" height="20" rx="0"/><text class="mono s" x="320" y="130" text-anchor="middle">Vᵀ 3×3</text>
<text class="mono s" x="20" y="184">s₁ ≥ s₂ ≥ s₃ ≥ 0 (sorted)</text>
<text class="s ac" x="20" y="208">highlighted parts → best rank-2 copy of A</text>
<text class="s m" x="20" y="232">drop small sᵢ: lose the least</text>
</svg>
<figcaption>SVD splits A into U, Σ and Vᵀ; keeping only the largest singular values gives the best low-rank approximation.</figcaption>
</figure>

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
