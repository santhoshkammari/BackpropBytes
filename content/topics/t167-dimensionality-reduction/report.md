# 167 — Dimensionality reduction (PCA → manifold learning → t-SNE → UMAP)

**Part:** 04 Classical Machine Learning
**Section:** Unsupervised & Representation Learning
**Prereq:** 03 Math › Eigenvalues, SVD & PCA (the SVD chapter and [047 — prereq: Linear Algebra](047-linear-algebra-prereq.html) cover the linear algebra used here)

## What this is

Dimensionality reduction takes a table or a picture with many columns and returns a few new columns that keep most of what matters. It is used for three different jobs, and mixing them up is the usual source of trouble:

- **Compression and denoising** before a model: fewer features, less noise, faster training.
- **Visualization**: two coordinates per row so a human can look at the data.
- **Representation learning**: new coordinates where distance or a classifier works better than in the raw space.

The methods form a line: PCA (linear, global) → manifold learning (nonlinear, preserves neighborhoods) → t-SNE and UMAP (nonlinear, built for pictures). Each step fixes the failure of the one before it, and each pays for that with something else. This report walks the line and ends with a decision table.

## 1. A confession and an invitation

Most explanations of PCA start with "it finds the directions of maximum variance", draw an ellipse, and then jump to `eigenvectors`. That is a definition, not an explanation. The honest version is that PCA answers a very concrete question: *if I can only keep one camera angle, which angle makes the data look as spread out as possible?* Everything else follows from that question.

The same is true for t-SNE and UMAP. They are not magic. Each one makes a precise bet about what "similar" should mean and then solves an optimization problem. Once you see the bet, you can see when it is wrong for your data.

So this is an invitation: keep one concrete dataset in mind (I use a cloud of points, sometimes on a curved sheet) and ask of every method, *what does it preserve, and what does it throw away?*

## 2. The curse of dimensionality

High dimensions do not just add columns; they change the geometry that every distance-based method relies on.

**Distances concentrate.** For two random points in the unit cube `[0,1]^d`, the expected squared distance is `d/6`, so the typical distance grows like `√d`. But its *relative* spread shrinks like `1/√d`. For 500 random points:

- in 2 dimensions, the standard deviation of pairwise distances is about 48% of their mean;
- in 50 dimensions, it is about 9%.

Beyer, Goldstein, Ramakrishnan and Shao (1999) proved that under broad conditions the distance to the nearest neighbor approaches the distance to the farthest one as `d` grows, and showed that this can already happen at 10–15 dimensions on real data. A k-NN method that relies on "the nearest point is much nearer than the rest" quietly stops working.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Distribution of pairwise distances for 500 random points in a 2-D square and in a 50-D cube, each divided by its mean. The 2-D curve is broad, with spread 0.48. The 50-D curve is a narrow peak, with spread 0.09, so nearest and farthest neighbors have almost the same distance.">
<text class="h" x="20" y="22">Pairwise distances, divided by their mean</text>
<path class="ln" d="M50,230 H430"/>
<path class="ln" d="M50,230 V40"/>
<text class="s m" x="50" y="252" text-anchor="middle">0.2</text>
<text class="s m" x="97.5" y="252" text-anchor="middle">0.4</text>
<text class="s m" x="168.8" y="252" text-anchor="middle">0.7</text>
<text class="s m" x="240" y="252" text-anchor="middle">1.0</text>
<text class="s m" x="311.2" y="252" text-anchor="middle">1.3</text>
<text class="s m" x="382.5" y="252" text-anchor="middle">1.6</text>
<text class="s m" x="240" y="270" text-anchor="middle">distance ÷ mean distance</text>
<text class="s m" x="24" y="140" text-anchor="middle" transform="rotate(-90 24 140)">density</text>
<path class="la" d="M52.4,220.4 L57.1,217.7 L61.9,215.2 L66.6,213.2 L71.4,211.6 L76.1,210.3 L80.9,209.2 L85.6,208.1 L90.4,207.1 L95.1,206.1 L99.9,205.0 L104.6,204.1 L109.4,203.3 L114.1,202.6 L118.9,202.1 L123.6,201.6 L128.4,201.2 L133.1,200.7 L137.9,200.3 L142.6,199.7 L147.4,199.2 L152.1,198.5 L156.9,197.9 L161.6,197.4 L166.4,197.0 L171.1,196.6 L175.9,196.3 L180.6,196.0 L185.4,195.7 L190.1,195.5 L194.9,195.3 L199.6,195.2 L204.4,195.1 L209.1,195.1 L213.9,195.2 L218.6,195.3 L223.4,195.5 L228.1,195.6 L232.9,195.8 L237.6,195.9 L242.4,196.0 L247.1,196.1 L251.9,196.2 L256.6,196.4 L261.4,196.6 L266.1,196.8 L270.9,196.9 L275.6,197.0 L280.4,197.1 L285.1,197.4 L289.9,197.8 L294.6,198.3 L299.4,198.8 L304.1,199.4 L308.9,199.9 L313.6,200.4 L318.4,200.9 L323.1,201.4 L327.9,202.0 L332.6,202.5 L337.4,203.0 L342.1,203.6 L346.9,204.2 L351.6,204.9 L356.4,205.6 L361.1,206.4 L365.9,207.2 L370.6,207.9 L375.4,208.5 L380.1,209.1 L384.9,209.6 L389.6,210.2 L394.4,210.7 L399.1,211.4 L403.9,212.2 L408.6,213.2 L413.4,214.6 L418.1,216.4 L422.9,218.7 L427.6,221.2"/>
<path class="lo" d="M52.4,230.0 L57.1,230.0 L61.9,230.0 L66.6,230.0 L71.4,230.0 L76.1,230.0 L80.9,230.0 L85.6,230.0 L90.4,230.0 L95.1,230.0 L99.9,230.0 L104.6,230.0 L109.4,230.0 L114.1,230.0 L118.9,230.0 L123.6,230.0 L128.4,230.0 L133.1,230.0 L137.9,230.0 L142.6,230.0 L147.4,229.9 L152.1,229.9 L156.9,229.7 L161.6,229.4 L166.4,228.8 L171.1,227.8 L175.9,226.1 L180.6,223.3 L185.4,219.1 L190.1,212.8 L194.9,203.9 L199.6,192.0 L204.4,176.9 L209.1,158.6 L213.9,137.9 L218.6,115.8 L223.4,94.2 L228.1,74.9 L232.9,60.0 L237.6,51.3 L242.4,50.0 L247.1,56.2 L251.9,69.3 L256.6,87.6 L261.4,109.1 L266.1,131.7 L270.9,153.4 L275.6,172.8 L280.4,189.2 L285.1,202.1 L289.9,211.9 L294.6,218.7 L299.4,223.4 L304.1,226.3 L308.9,228.0 L313.6,229.0 L318.4,229.5 L323.1,229.8 L327.9,229.9 L332.6,230.0 L337.4,230.0 L342.1,230.0 L346.9,230.0 L351.6,230.0 L356.4,230.0 L361.1,230.0 L365.9,230.0 L370.6,230.0 L375.4,230.0 L380.1,230.0 L384.9,230.0 L389.6,230.0 L394.4,230.0 L399.1,230.0 L403.9,230.0 L408.6,230.0 L413.4,230.0 L418.1,230.0 L422.9,230.0 L427.6,230.0"/>
<path class="la" d="M62,54 H92"/>
<text class="s" x="98" y="58">2 dims · spread 0.48</text>
<path class="lo" d="M62,74 H92"/>
<text class="s" x="98" y="78">50 dims · spread 0.09</text>
</svg>
<figcaption>Same random cloud, more coordinates. In 2-D, distances vary a lot; in 50-D almost every pair is the same distance apart, which is what breaks nearest-neighbour methods (spread = standard deviation ÷ mean).</figcaption>
</figure>

**Volume moves to the corners.** The ball inscribed in the unit cube has volume `π^(d/2) / (2^d Γ(d/2+1))`, which collapses toward zero. Nearly all the cube's volume sits in the corners, far from the center. A Gaussian in high dimensions is the same story from the other side: `||x||²` is a sum of `d` squared coordinates, so the radius is about `√d` with a fluctuation of order 1 — almost all samples lie in a thin shell, not near the origin.

**You need exponentially many samples.** To place 10 points along each of `d` axes you need `10^d` points. A k-NN estimate, a histogram, or a kernel density estimate that is fine in 1–3 dimensions becomes empty in 20.

**Angles become right angles.** For random vectors, the cosine is concentrated near 0: almost every pair is nearly orthogonal. This is why random projections work so well (see section 8) and also why "similar" and "far" become hard to distinguish.

The curse is not all bad news. The same concentration makes linear separators easy (many directions separate any labeling), makes Johnson–Lindenstrauss embeddings possible, and is why random features and random projections are such effective tricks. The point is to know which methods depend on the geometry that concentration destroys.

## 3. The manifold hypothesis

Why does reduction work at all? Because real data is not spread uniformly over `R^d`. Photographs of a face vary by pose, lighting, expression: a few parameters, not millions of independent pixel directions. Speech varies by the shape of the vocal tract. Text embeddings vary by topic, style, language. The **manifold hypothesis** says that the data lies on or near a low-dimensional manifold `M` embedded in the high-dimensional space, and that the *intrinsic dimension* `k` (the number of parameters of `M`) is much smaller than the ambient dimension `d`.

If that is true, the right reduction is not "keep the largest-variance linear subspace" but "find coordinates on `M`". That is what manifold learning does. Isomap approximates distances *along* `M`, LLE and Laplacian eigenmaps reconstruct local neighborhoods, and t-SNE/UMAP preserve neighborhood probabilities.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A wavy band of points on the left is the same set of points as a flat rectangle of points on the right. An arrow labelled unroll connects them: the sheet is flattened without tearing neighbours apart.">
<defs><marker id="t167m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Unroll the sheet, do not squash it</text>
<path class="ln dash" d="M40.0,120.0 L45.9,123.8 L51.7,127.4 L57.6,130.9 L63.4,134.0 L69.3,136.7 L75.2,138.9 L81.0,140.6 L86.9,141.6 L92.8,142.0 L98.6,141.7 L104.5,140.8 L110.3,139.3 L116.2,137.2 L122.1,134.6 L127.9,131.6 L133.8,128.2 L139.7,124.6 L145.5,120.8 L151.4,117.1 L157.2,113.4 L163.1,109.9 L169.0,106.7 L174.8,103.9 L180.7,101.5 L186.6,99.8 L192.4,98.6 L198.3,98.0 L204.1,98.1 L210.0,98.9"/>
<path class="ln dash" d="M210.0,142.9 L204.1,142.1 L198.3,142.0 L192.4,142.6 L186.6,143.8 L180.7,145.5 L174.8,147.9 L169.0,150.7 L163.1,153.9 L157.2,157.4 L151.4,161.1 L145.5,164.8 L139.7,168.6 L133.8,172.2 L127.9,175.6 L122.1,178.6 L116.2,181.2 L110.3,183.3 L104.5,184.8 L98.6,185.7 L92.8,186.0 L86.9,185.6 L81.0,184.6 L75.2,182.9 L69.3,180.7 L63.4,178.0 L57.6,174.9 L51.7,171.4 L45.9,167.8 L40.0,164.0"/>
<circle class="fa" cx="55.0" cy="140.4" r="2.5"/>
<circle class="fa" cx="55.0" cy="151.4" r="2.5"/>
<circle class="fa" cx="55.0" cy="162.4" r="2.5"/>
<circle class="fa" cx="70.0" cy="148.0" r="2.5"/>
<circle class="fa" cx="70.0" cy="159.0" r="2.5"/>
<circle class="fa" cx="70.0" cy="170.0" r="2.5"/>
<circle class="fa" cx="85.0" cy="152.3" r="2.5"/>
<circle class="fa" cx="85.0" cy="163.3" r="2.5"/>
<circle class="fa" cx="85.0" cy="174.3" r="2.5"/>
<circle class="fa" cx="100.0" cy="152.6" r="2.5"/>
<circle class="fa" cx="100.0" cy="163.6" r="2.5"/>
<circle class="fa" cx="100.0" cy="174.6" r="2.5"/>
<circle class="fa" cx="115.0" cy="148.7" r="2.5"/>
<circle class="fa" cx="115.0" cy="159.7" r="2.5"/>
<circle class="fa" cx="115.0" cy="170.7" r="2.5"/>
<circle class="fa" cx="130.0" cy="141.4" r="2.5"/>
<circle class="fa" cx="130.0" cy="152.4" r="2.5"/>
<circle class="fa" cx="130.0" cy="163.4" r="2.5"/>
<circle class="fa" cx="145.0" cy="132.2" r="2.5"/>
<circle class="fa" cx="145.0" cy="143.2" r="2.5"/>
<circle class="fa" cx="145.0" cy="154.2" r="2.5"/>
<circle class="fa" cx="160.0" cy="122.7" r="2.5"/>
<circle class="fa" cx="160.0" cy="133.7" r="2.5"/>
<circle class="fa" cx="160.0" cy="144.7" r="2.5"/>
<circle class="fa" cx="175.0" cy="114.8" r="2.5"/>
<circle class="fa" cx="175.0" cy="125.8" r="2.5"/>
<circle class="fa" cx="175.0" cy="136.8" r="2.5"/>
<circle class="fa" cx="190.0" cy="110.0" r="2.5"/>
<circle class="fa" cx="190.0" cy="121.0" r="2.5"/>
<circle class="fa" cx="190.0" cy="132.0" r="2.5"/>
<circle class="fa" cx="205.0" cy="109.2" r="2.5"/>
<circle class="fa" cx="205.0" cy="120.2" r="2.5"/>
<circle class="fa" cx="205.0" cy="131.2" r="2.5"/>
<rect class="bxa" x="272" y="100" width="176" height="80" rx="4"/>
<circle class="fo" cx="280.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="280.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="280.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="296.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="296.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="296.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="312.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="312.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="312.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="328.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="328.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="328.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="344.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="344.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="344.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="360.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="360.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="360.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="376.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="376.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="376.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="392.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="392.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="392.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="408.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="408.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="408.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="424.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="424.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="424.0" cy="160.0" r="2.5"/>
<circle class="fo" cx="440.0" cy="120.0" r="2.5"/>
<circle class="fo" cx="440.0" cy="140.0" r="2.5"/>
<circle class="fo" cx="440.0" cy="160.0" r="2.5"/>
<path class="la" d="M222,140 H264" marker-end="url(#t167m)"/>
<text class="s m" x="125" y="215" text-anchor="middle">curved sheet in high-D</text>
<text class="s m" x="360" y="215" text-anchor="middle">same points, flat 2-D</text>
<text class="s" x="240" y="240" text-anchor="middle">neighbours stay neighbours</text>
</svg>
<figcaption>A linear projection would squash the folds together. Manifold learning keeps each point's neighbours and finds flat coordinates for them.</figcaption>
</figure>

Caveats worth saying out loud: real data is noisy, is often several manifolds at once (ten digits, not one), may have boundaries and varying intrinsic dimension by region, and the manifold may be curved enough that "nearest neighbors" are not on the sheet at all. Intrinsic dimension can be estimated (the Levina–Bickel maximum-likelihood estimator, 2005, or the TwoNN estimator of Facco et al., 2017), and it is a useful sanity check before trusting any embedding.

## 4. PCA: finding the best camera angle

PCA is the linear version of the question. Given `n` rows `x_i ∈ R^d`, find an orthonormal basis so that the first few coordinates carry as much of the variance as possible.

### 4.1 Mean-centering and normalization

The first step is always to center: `Xc = X − 1 μᵀ`, with `μ` the column mean. Without centering, the first component points at the mean instead of at the variation, because the covariance formula would be polluted by `μ μᵀ`.

The second step is optional and important: scaling. PCA is **not scale invariant**. If one column is measured in rupees and another in years, the rupee column dominates the variance. Standardizing (`(x − μ)/σ` per column) is equivalent to doing PCA on the correlation matrix instead of the covariance matrix.

### 4.2 Variance maximization

Project the centered data on a unit vector `w`: the scores are `z = Xc w`, and their sample variance is

```
var(z) = (1/(n-1)) ||Xc w||² = wᵀ S w,      S = Xcᵀ Xc / (n-1)
```

So PCA solves

```
maximize   wᵀ S w
subject to wᵀ w = 1
```

The constraint matters: without it, making `w` longer would always increase the variance. The Lagrangian is `wᵀSw − λ(wᵀw − 1)`, its derivative gives `2Sw − 2λw = 0`, i.e. `Sw = λw`. The maximum is the largest eigenvalue.

### 4.3 Eigenvectors and eigenvalues

`S` is symmetric and positive semidefinite, so it has an orthonormal basis of eigenvectors `v_1 … v_d` with real eigenvalues `λ_1 ≥ λ_2 ≥ … ≥ λ_d ≥ 0`. Each `v_j` is a **principal component direction** (a loading vector) and `λ_j` is the variance of the scores on it. Because the `v_j` are orthogonal, the scores are uncorrelated: `cov(z_i, z_j) = 0`.

The eigenvalues also sum to the total variance: `λ_1 + … + λ_d = trace(S) = Σ_j var(x_j)`. That identity is what makes "explained variance" meaningful.

### 4.4 Component ordering

Eigenvalues come out unordered from a numerical routine, so sort them descending. The first component is the single direction with the most variance, the second is the most variance among directions orthogonal to the first, and so on. Each component is orthogonal to all earlier ones, which is what makes the transformation a rotation followed by dropping coordinates.

Sign is arbitrary: `v` and `−v` are both valid, and different libraries may return different signs. Never interpret the sign of a loading.

### 4.5 Reconstruction error view

Maximizing the variance kept is the same as minimizing the squared error thrown away. If we keep the first `k` components, the reconstruction is `x̂ = μ + W_k z`, and

```
Σ_i ||x_i − x̂_i||² = (n-1) Σ_{j>k} λ_j
```

This is the Eckart–Young theorem: truncating the SVD to rank `k` gives the best rank-`k` approximation in both Frobenius and spectral norm. The two views are equivalent, and the reconstruction view is the one that matters for denoising.

### 4.6 PCA as a linear transformation

Keeping `k` components is the map `z = W_kᵀ (x − μ)`, with `W_k` a `d × k` matrix of orthonormal columns. It is a projection: the matrix `H = W_k W_kᵀ` is symmetric and `H² = H`. Inverting it gives `x̂ = μ + W_k z`, which is the closest point to `x` in the kept subspace.

Two useful variants: **whitening** divides each score by `√λ_j`, so the transformed data has identity covariance; it can help distance-based models and hurts interpretability. **Truncation** keeps `k < d` coordinates; the projection is determined by a `k`-dimensional subspace, so it has far fewer parameters than a full `d × d` covariance.

### 4.7 Explained variance and scree plots

The **explained variance ratio** is `λ_j / Σ λ`. A **scree plot** draws `λ_j` (or the ratio) against `j`; the elbow is where components start carrying little. Common rules:

- keep enough for 80–95% cumulative variance (the right threshold depends on the job);
- Kaiser's rule on correlation-matrix PCA: keep `λ_j > 1` (a component must beat one standardized variable);
- parallel analysis: compare with the eigenvalues of random data of the same shape, which is more reliable than the elbow.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A scree plot with eight components. The first three carry 48, 22.9 and 12.6 percent of the variance. The cumulative line reaches 83.4 percent at component 3, marked elbow, and crosses 80 percent just before it.">
<text class="h" x="20" y="22">Scree: where the cliff ends</text>
<path class="ln" d="M60,230 H420"/>
<path class="ln" d="M60,230 V30"/>
<path class="gr" d="M420,230 V30"/>
<text class="s m" x="55" y="234" text-anchor="end">0</text>
<text class="s m" x="55" y="158" text-anchor="end">20</text>
<text class="s m" x="55" y="82" text-anchor="end">40</text>
<text class="s m" x="428" y="234">0</text>
<text class="s m" x="428" y="134">50%</text>
<text class="s m" x="428" y="34">100%</text>
<rect class="bxa" x="60" y="47.6" width="30" height="182.4"/>
<text class="s m" x="75" y="248" text-anchor="middle">1</text>
<rect class="bxa" x="106" y="143.1" width="30" height="86.9"/>
<text class="s m" x="121" y="248" text-anchor="middle">2</text>
<rect class="bxa" x="152" y="182.2" width="30" height="47.8"/>
<text class="s m" x="167" y="248" text-anchor="middle">3</text>
<rect class="bxa" x="198" y="199.6" width="30" height="30.4"/>
<text class="s m" x="213" y="248" text-anchor="middle">4</text>
<rect class="bxa" x="244" y="214.8" width="30" height="15.2"/>
<text class="s m" x="259" y="248" text-anchor="middle">5</text>
<rect class="bxa" x="290" y="221.3" width="30" height="8.7"/>
<text class="s m" x="305" y="248" text-anchor="middle">6</text>
<rect class="bxa" x="336" y="224.8" width="30" height="5.2"/>
<text class="s m" x="351" y="248" text-anchor="middle">7</text>
<rect class="bxa" x="382" y="226.5" width="30" height="3.5"/>
<text class="s m" x="397" y="248" text-anchor="middle">8</text>
<text class="s m" x="240" y="268" text-anchor="middle">component</text>
<path class="gr dash" d="M60,70 H420"/>
<text class="s m" x="416" y="64" text-anchor="end">80% cumulative</text>
<path class="la" d="M75.0,134.0 L121.0,88.3 L167.0,63.1 L213.0,47.1 L259.0,39.1 L305.0,34.6 L351.0,31.8 L397.0,30.0"/>
<circle class="fo" cx="75" cy="134.0" r="3"/>
<circle class="fo" cx="121" cy="88.3" r="3"/>
<circle class="fo" cx="167" cy="63.1" r="3"/>
<circle class="fo" cx="213" cy="47.1" r="3"/>
<circle class="fo" cx="259" cy="39.1" r="3"/>
<circle class="fo" cx="305" cy="34.6" r="3"/>
<circle class="fo" cx="351" cy="31.8" r="3"/>
<circle class="fo" cx="397" cy="30.0" r="3"/>
<path class="gr dash" d="M188,40 V230"/>
<text class="s" x="196" y="120">elbow: keep 3 (83.4%)</text>
<rect class="bxa" x="112" y="278" width="14" height="12"/>
<text class="s m" x="132" y="289">per component</text>
<path class="la" d="M240,284 H266"/>
<text class="s m" x="272" y="289">cumulative</text>
</svg>
<figcaption>The bars are each component's share of variance; the line is the running total. Three components already keep 83% here, so the rest mostly add noise.</figcaption>
</figure>

### 4.8 Standardization matters

With a covariance PCA, changing the units of one column changes the result. With a correlation PCA (standardize first), every column starts equal. The trade-off:

- **Standardize** when the columns have different units or wildly different scales, and when you want to compare the *pattern* of variation rather than the largest absolute quantity.
- **Do not standardize** when the columns are on one natural scale and the size matters (pixels of an image, counts of the same thing), or when a near-constant column would get amplified into pure noise by dividing by a tiny `σ`.

Jolliffe's textbook is the standard reference for this discussion; there is no automatic right answer, only an answer you should state.

### 4.9 PCA and the SVD

Take the thin SVD of the centered matrix: `Xc = U Σ Vᵀ`. Then

```
S = XcᵀXc/(n-1) = V (Σ²/(n-1)) Vᵀ
λ_j = σ_j² / (n-1)
scores = U Σ
loadings = V
```

So PCA is the SVD of the centered data. The SVD is also the numerically stable way to compute it (never form `XcᵀXc` if `d` is large; its condition number is squared). For the top `k` components of a huge matrix, randomized SVD (Halko, Martinsson, Tropp, 2011) computes an approximate rank-`k` factorization in roughly `O(m n log k)` instead of a full decomposition.

### 4.10 Properties and limitations

Properties: optimal linear compression in squared error; uncorrelated outputs; deterministic (up to sign); cheap once you have the SVD; invertible (reconstruct); captures the *global* linear structure.

Limitations:

- **Linear only.** A curved manifold can have large variance along a direction that tears neighborhoods apart.
- **Second-order only.** It only sees the covariance. Two features with zero correlation but a strong nonlinear relationship (a parabola) are invisible to it.
- **Scale- and outlier-sensitive.** A single outlier can rotate the first component toward itself; the variance criterion gives it a lot of weight.
- **Unsupervised.** Maximum variance need not separate classes. A discriminative direction can have small variance and be discarded.
- **Dense loadings.** Every component is a combination of all features, so "PC1" is often not interpretable. Sparse PCA helps, at the cost of orthogonality.
- **Sign ambiguity and rotation ambiguity** of the individual components, though the subspace is stable.

### 4.11 PCA for visualization

A 2-D or 3-D PCA scatter is the cheapest useful picture of a dataset, and the only one that is exactly interpretable as a linear projection. Read it like this:

- the axes are the two highest-variance linear combinations, not two original features;
- look at the cumulative variance of the two shown components: if it is 20%, the picture is a pretty shadow, not a summary;
- color by a known label; if the colors mix, the variance directions are not the class directions;
- the distance between two points is meaningful only in the kept subspace;
- a biplot (points plus loading arrows) shows which original features drive each axis.

For `d ≤ 3`, PCA is just a rotation of the original scatter.

### 4.12 Denoising with reconstruction

If the signal is approximately low-rank and the noise is roughly isotropic, keeping `k` components and reconstructing removes the noise that lives in the discarded directions. This is the classic use for faces, spectra, and sensor arrays. Two cautions: the noise must not be concentrated in the top components (a correlated artifact will be kept), and a useful signal can lie in a low-variance direction (a faint star next to a bright one). Judge by the downstream metric, not by the smoothness of the picture.

### 4.13 PCA in classification pipelines

PCA before a classifier can help (fewer parameters, faster, decorrelated inputs, less overfitting) or hurt (it keeps variance, not class separation). Rules that keep it honest:

- fit the scaler and PCA **inside** a cross-validation pipeline, never on the full data (leakage);
- compare with the no-PCA baseline on the same folds;
- try whitening on and off;
- do not use PCA to "fix" a small sample: `k` must be chosen by validation, not by the scree plot alone;
- a supervised alternative (LDA, or a classifier that can ignore directions itself) may be better than PCA plus a classifier.

### 4.14 Comparing PCA variants

**Kernel PCA** (Schölkopf, Smola, Müller, 1998) replaces the covariance with a kernel matrix in a feature space: `K_ij = k(x_i, x_j)`, center `K`, and eigen-decompose it. With an RBF kernel it can unfold nonlinear structure that PCA misses. Costs: `O(n²)` memory and time, no simple inverse map, and the kernel width is another hyperparameter. It is a bridge between PCA and manifold learning.

**Incremental PCA** (`sklearn.decomposition.IncrementalPCA`) processes batches with `partial_fit`, keeping a small basis instead of the full data. Use it for streaming data or files too large for memory; the price is a slightly worse basis for any given `k` and sensitivity to batch order.

**Sparse PCA** (Zou, Hastie, Tibshirani, 2006) adds an elastic-net penalty to the loadings so each component uses a few features. The components stay correlated-ish but are far easier to explain, e.g. "this component is load, tenure and income". It is slower because it is iterative, and the explained-variance ordering is no longer exact.

**Robust PCA** decomposes `M = L + S` into a low-rank part `L` and a sparse part `S` by convex optimization (principal component pursuit; Candès, Li, Ma, Wright, 2011). Use it when a few gross corruptions (a specular highlight, a broken sensor row) would otherwise dominate the variance. It costs an SVD per iteration of an augmented-Lagrangian solver, and `λ = 1/√max(m,n)` controls the rank/sparsity trade-off.

Also worth knowing: **probabilistic PCA** (Tipping & Bishop, 1999) treats the projection as a latent Gaussian model, gives a likelihood for choosing `k`, handles missing values via EM, and motivates **randomized SVD**.

### 4.15 Persistent limitations

Even with all the variants, plain PCA cannot solve a nonlinear manifold, cannot use labels, and cannot tell signal from a high-variance nuisance. When those matter, the rest of this report is the menu.

## 5. LDA: supervised dimensionality reduction

Linear discriminant analysis (Fisher, 1936) asks for the directions where the classes are far apart *compared with* their internal spread. With class means `μ_c`, overall mean `μ`, and

```
S_b = Σ_c n_c (μ_c − μ)(μ_c − μ)ᵀ        between-class scatter
S_w = Σ_c Σ_{i in c} (x_i − μ_c)(x_i − μ_c)ᵀ   within-class scatter
```

it solves the generalized eigenproblem `S_b w = λ S_w w`, which maximizes `wᵀS_b w / wᵀS_w w`. There are at most `C − 1` nonzero discriminant directions for `C` classes, because `S_b` has rank at most `C − 1`. That is a hard limit: with 10 classes, LDA gives at most 9 dimensions, no matter how many features you have.

LDA versus PCA: PCA ignores the labels and keeps what spreads; LDA uses the labels and keeps what separates. They can disagree completely, and LDA is often the better picture for a classification problem. The classical version assumes each class is Gaussian with a shared covariance matrix; when `S_w` is singular (many features, few samples), use shrinkage (`solver='lsqr'`, Ledoit–Wolf) or a pseudo-inverse. LDA is also a classifier: project to `C−1` dims and the nearest centroid in whitened space is the Bayes rule under those assumptions.

## 6. ICA: the cocktail party solver

Independent component analysis assumes the observed vector is a linear mix of statistically independent, non-Gaussian sources:

```
x = A s,      find W ≈ A⁻¹,      y = W x
```

In the cocktail party, `x` is two microphones and `s` is two speakers. PCA can whiten and rotate but cannot separate them, because the mixture components are uncorrelated yet not independent; ICA looks for the rotation that makes `y` as non-Gaussian (equivalently, as independent) as possible.

Facts that matter:

- **Identifiability** holds up to permutation and scaling, and only if at most one source is Gaussian. A Gaussian source is rotationally symmetric, so its direction cannot be recovered.
- **Whitening first** (PCA) makes the remaining problem an orthogonal rotation, which is why ICA implementations often start from `PCA(whiten=True)`.
- **FastICA** (Hyvärinen, 1999) maximizes a negentropy approximation with a fixed-point iteration; Infomax (Bell & Sejnowski, 1995) and JADE are the other classics.
- **No variance ordering.** Components are not sorted by importance; you decide what to keep.
- It is used for EEG/MEG artifact removal, audio separation, and fMRI, and it is the right tool when the question is "what are the sources?" rather than "what is the noise?".

## 7. NMF: parts-based decomposition

Non-negative matrix factorization (Lee & Seung, 1999) writes a non-negative matrix as a product of two smaller non-negative ones:

```
X ≈ W H,     X (n × d),  W (n × k) ≥ 0,  H (k × d) ≥ 0
```

Minimizing `||X − WH||²` or the generalized KL divergence `Σ X log(X/WH) − X + WH` gives parts-based factors, because a non-negative sum can only add evidence, never cancel it. A face is an add of an eyebrow, a nose and a mouth; a document is a mix of topics; a spectrum is a mix of instrument fingerprints. The multiplicative updates are short:

```
H ← H ⊙ (WᵀX) / (WᵀWH)
W ← W ⊙ (XHᵀ) / (WHHᵀ)
```

Cautions: the factorization is not unique (there is a continuum of equivalent scalings and rotations), `k` is a choice you have to justify, and initialization matters (`nndsvd` is a good default). NMF is not a projection: a new sample is encoded by solving for its `h`, not by multiplying with a fixed matrix.

## 8. Random projections: the brute force shortcut

The Johnson–Lindenstrauss lemma (1984) says that any `n` points in any dimension can be embedded into `k = O(log n / ε²)` dimensions while preserving every pairwise distance within a factor `(1 ± ε)`, with high probability. The bound does not involve the original dimension `d` at all. A random matrix with i.i.d. Gaussian entries (scaled by `1/√k`), or the sparse ±1 matrices of Achlioptas (2003), does the job.

Why it matters: it is data-independent (no training, no pass over the data), it is one matrix multiply, and it can be applied in a stream. It is ideal for huge sparse text data or as a cheap first step before k-NN or a linear model. What it does not do: it preserves distances including the noise, it gives uninterpretable axes, and it only preserves the geometry approximately. It is a speed trick, not an analysis.

## 9. When PCA fails: the nonlinear world

### 9.1 Curved manifolds

The Swiss roll is the standard counterexample: a 2-D sheet rolled up in 3-D. PCA sees a blob with large variance along the roll direction, and projecting onto the top two components puts points from far-apart layers next to each other. The variance criterion is global; the neighborhood structure is local. A nonlinear method must keep neighbors together and only then decide on global coordinates.

### 9.2 Isomap

Tenenbaum, de Silva and Langford (2000) made the manifold hypothesis operational:

1. Build a k-NN (or ε-ball) graph over the data, with Euclidean edge weights.
2. Approximate the **geodesic** distance between every pair by the shortest path in that graph (Dijkstra from each node, or Floyd–Warshall).
3. Run classical MDS on the geodesic distance matrix: double-center the squared distances, `B = −½ J D² J`, and take the top eigenvectors as coordinates.

Classical MDS (Torgerson, 1952) is exactly PCA on double-centered distances, so Isomap is "PCA, but with distances measured along the surface".

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A curved arc of points from left to right. The straight dashed chord between the ends cuts through the fold and underestimates the true distance; the solid arc follows the points along the manifold.">
<text class="h" x="20" y="22">Distance on the manifold, not through it</text>
<path class="la" d="M90.0,210.0 L90.2,202.0 L90.8,194.1 L91.9,186.1 L93.4,178.3 L95.3,170.5 L97.6,162.9 L100.3,155.4 L103.4,148.0 L106.9,140.8 L110.8,133.9 L115.0,127.1 L119.6,120.5 L124.5,114.3 L129.8,108.3 L135.4,102.5 L141.2,97.1 L147.4,92.0 L153.8,87.3 L160.4,82.8 L167.3,78.8 L174.4,75.1 L181.7,71.8 L189.1,68.9 L196.7,66.4 L204.4,64.3 L212.2,62.6 L220.1,61.3 L228.0,60.5 L236.0,60.1 L244.0,60.1 L252.0,60.5 L259.9,61.3 L267.8,62.6 L275.6,64.3 L283.3,66.4 L290.9,68.9 L298.3,71.8 L305.6,75.1 L312.7,78.8 L319.6,82.8 L326.2,87.3 L332.6,92.0 L338.8,97.1 L344.6,102.5 L350.2,108.3 L355.5,114.3 L360.4,120.5 L365.0,127.1 L369.2,133.9 L373.1,140.8 L376.6,148.0 L379.7,155.4 L382.4,162.9 L384.7,170.5 L386.6,178.3 L388.1,186.1 L389.2,194.1 L389.8,202.0 L390.0,210.0"/>
<path class="lw dash" d="M90,210 L390,210"/>
<circle class="fo" cx="90.0" cy="210.0" r="5"/>
<circle class="fa" cx="101.4" cy="152.6" r="4"/>
<circle class="fa" cx="133.9" cy="103.9" r="4"/>
<circle class="fa" cx="182.6" cy="71.4" r="4"/>
<circle class="fa" cx="240.0" cy="60.0" r="4"/>
<circle class="fa" cx="297.4" cy="71.4" r="4"/>
<circle class="fa" cx="346.1" cy="103.9" r="4"/>
<circle class="fa" cx="378.6" cy="152.6" r="4"/>
<circle class="fo" cx="390.0" cy="210.0" r="5"/>
<text class="s ac" x="240" y="42" text-anchor="middle">geodesic: walk along the surface</text>
<text class="s wa" x="240" y="232" text-anchor="middle">straight line: cuts across the fold</text>
</svg>
<figcaption>Isomap replaces the straight-line distance with the shortest path through the neighbour graph, so two ends of a folded sheet stay far apart.</figcaption>
</figure>

Weaknesses: the graph must be connected (k too small) and must not jump between folds (k too large, "short-circuit"). Both are common with noisy data, and the result is badly wrong in each case. Time is dominated by the all-pairs shortest paths (Dijkstra from every node) and the eigen-decomposition, and memory is `O(n²)` for the distance matrix; landmark Isomap uses `m` landmark nodes to cut both to roughly `O(m n)`.

### 9.3 Locally linear embedding (LLE)

Roweis and Saul (2000) reconstruct each point from its neighbors, then keep the same reconstruction weights in low dimensions:

1. For each `x_i`, find its `k` neighbors.
2. Solve `min ||x_i − Σ_j w_ij x_j||²` with `Σ_j w_ij = 1`. This is a small linear system: with local Gram matrix `G_jk = (x_i − N_j)·(x_i − N_k)`, `w = G⁻¹ 1 / (1ᵀ G⁻¹ 1)`; regularize `G` if it is singular.
3. Fix `W`, and find coordinates `y_i` minimizing `Σ_i ||y_i − Σ_j w_ij y_j||² = tr(Yᵀ M Y)` with `M = (I − W)ᵀ(I − W)`.

The solution is the bottom eigenvectors of `M` (excluding the constant eigenvector, then scaled by their eigenvalues). It is one eigenproblem, so there are no local minima. LLE only preserves the local weights; it has no notion of global distance, and it is sensitive to `k` and noise. No out-of-sample mapping.

### 9.4 Laplacian eigenmaps

Belkin and Niyogi (2003) build a weighted graph (heat kernel or k-NN), form the degree matrix `D` and the graph Laplacian `L = D − W`, and solve the generalized eigenproblem

```
L y = λ D y
```

keeping the eigenvectors with the smallest nonzero eigenvalues. This is the discrete version of the Laplace–Beltrami operator on the manifold, so it finds coordinates that are smooth on the manifold, and the `D` normalization makes it robust to the sampling density. It is the same spectral family as LLE and Isomap, with a different graph and objective.

### 9.5 Maximum variance unfolding (MVU)

Weinberger and Saul (2004) state the goal directly: keep the distances between neighbors exactly, and *stretch* everything else as far as possible. With local distance constraints `||y_i − y_j||² = ||x_i − x_j||²` for neighbors, maximize the total variance `Σ ||y_i − y_j||²`. The constraint set is a semidefinite program (the Gram matrix of `y` must be PSD), and its solution is a kernel eigenproblem. It is the "unfold" picture of the Swiss roll made into an optimization. The price is an SDP, roughly `O(n³)`; landmark versions exist.

### 9.6 What the four share

All four (Isomap, LLE, Laplacian eigenmaps, MVU) build a neighborhood graph, then solve an eigenproblem (or an SDP) on it. All preserve local structure and distort global distances in their own way. All are sensitive to the graph construction, none has a natural out-of-sample transform (without extra work), and all were superseded for plain visualization by t-SNE and UMAP, which optimize a probabilistic neighbor objective instead of an eigenproblem. They remain useful for understanding the geometry and for small, clean datasets.

## 10. t-SNE: the visualization microscope

### 10.1 The crowding problem

In 2-D, only about 6 points fit around a center at a given radius with equal spacing; in 10-D there are exponentially many directions. If you try to place high-dimensional neighbors at their "true" relative distances in 2-D, the moderate-distance neighbors have nowhere to go and collapse toward the center, so clusters merge into a blob. This is the **crowding problem**.

### 10.2 High-dimensional neighborhood probabilities

t-SNE starts from SNE (Hinton & Roweis, 2002). For each point `i`, define

```
p_{j|i} = exp(−||x_i − x_j||² / 2σ_i²) / Σ_{k≠i} exp(−||x_i − x_k||² / 2σ_i²)
```

The bandwidth `σ_i` is chosen per point by binary search so that the entropy of `P_i`, measured as `perplexity = 2^H(P_i)`, hits a target. Perplexity is roughly the effective number of neighbors; typical values are 5–50, and it must stay well below `n` (implementations warn above roughly `n/3`).

t-SNE symmetrizes: `p_ij = (p_{j|i} + p_{i|j}) / (2n)`, so `Σ p_ij = 1`.

### 10.3 The low-dimensional map

The map uses a Student-t distribution with one degree of freedom instead of a Gaussian:

```
q_ij ∝ (1 + ||y_i − y_j||²)^{-1}
```

The heavy tail is the fix for crowding: a point that is moderately far away in the map still gets a non-negligible `q`, so it is not forced into the center. It is the "long tail" of the t distribution doing the work, not the exact value 1.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Similarity against distance in the map. The Gaussian curve exp of minus d squared falls to almost zero by distance 2, while the Student-t curve 1 over 1 plus d squared keeps a visible value: at distance 2 it is 0.20 versus 0.02, ten times larger.">
<text class="h" x="20" y="22">Why the map uses a heavy tail</text>
<path class="ln" d="M50,210 H430"/>
<path class="ln" d="M50,210 V40"/>
<text class="s m" x="50" y="228" text-anchor="middle">0</text>
<text class="s m" x="177" y="228" text-anchor="middle">1</text>
<text class="s m" x="303" y="228" text-anchor="middle">2</text>
<text class="s m" x="430" y="228" text-anchor="middle">3</text>
<text class="s m" x="240" y="246" text-anchor="middle">distance in the map</text>
<text class="s m" x="30" y="125" text-anchor="middle" transform="rotate(-90 30 125)">similarity</text>
<path class="ln dash" d="M50.0,40.0 L56.4,40.4 L62.9,41.7 L69.3,43.9 L75.8,46.9 L82.2,50.6 L88.6,55.1 L95.1,60.2 L101.5,65.9 L108.0,72.1 L114.4,78.7 L120.8,85.7 L127.3,92.8 L133.7,100.2 L140.2,107.6 L146.6,115.0 L153.1,122.3 L159.5,129.5 L165.9,136.4 L172.4,143.2 L178.8,149.6 L185.3,155.6 L191.7,161.4 L198.1,166.7 L204.6,171.7 L211.0,176.2 L217.5,180.4 L223.9,184.2 L230.3,187.6 L236.8,190.7 L243.2,193.4 L249.7,195.8 L256.1,198.0 L262.5,199.8 L269.0,201.4 L275.4,202.8 L281.9,204.0 L288.3,205.1 L294.7,205.9 L301.2,206.7 L307.6,207.3 L314.1,207.8 L320.5,208.2 L326.9,208.6 L333.4,208.9 L339.8,209.1 L346.3,209.3 L352.7,209.4 L359.2,209.6 L365.6,209.7 L372.0,209.7 L378.5,209.8 L384.9,209.8 L391.4,209.9 L397.8,209.9 L404.2,209.9 L410.7,209.9 L417.1,210.0 L423.6,210.0 L430.0,210.0"/>
<path class="la" d="M50.0,40.0 L56.4,40.4 L62.9,41.7 L69.3,43.9 L75.8,46.8 L82.2,50.3 L88.6,54.5 L95.1,59.1 L101.5,64.1 L108.0,69.4 L114.4,74.9 L120.8,80.5 L127.3,86.1 L133.7,91.7 L140.2,97.2 L146.6,102.5 L153.1,107.7 L159.5,112.7 L165.9,117.5 L172.4,122.1 L178.8,126.4 L185.3,130.6 L191.7,134.5 L198.1,138.2 L204.6,141.7 L211.0,145.0 L217.5,148.1 L223.9,151.1 L230.3,153.8 L236.8,156.4 L243.2,158.9 L249.7,161.2 L256.1,163.4 L262.5,165.4 L269.0,167.4 L275.4,169.2 L281.9,170.9 L288.3,172.6 L294.7,174.1 L301.2,175.5 L307.6,176.9 L314.1,178.2 L320.5,179.4 L326.9,180.6 L333.4,181.7 L339.8,182.7 L346.3,183.7 L352.7,184.7 L359.2,185.6 L365.6,186.4 L372.0,187.2 L378.5,188.0 L384.9,188.7 L391.4,189.4 L397.8,190.1 L404.2,190.7 L410.7,191.3 L417.1,191.9 L423.6,192.5 L430.0,193.0"/>
<path class="ln dash" d="M262,55 H292"/>
<text class="s" x="298" y="59">Gaussian (SNE): e^(−d²)</text>
<path class="la" d="M262,78 H292"/>
<text class="s" x="298" y="82">Student-t (t-SNE): 1/(1+d²)</text>
<text class="s m" x="303" y="196" text-anchor="middle">at d = 2: 0.02 vs 0.20</text>
</svg>
<figcaption>With a Gaussian, points beyond distance ~2 in the map are effectively ignored. The heavy tail keeps them repelled, so clusters can spread out instead of piling in the middle.</figcaption>
</figure>

### 10.4 KL divergence optimization

t-SNE minimizes `KL(P‖Q) = Σ_ij p_ij log(p_ij / q_ij)`. The KL is asymmetric: keeping `q` small where `p` is large is expensive (attraction), while making `q` large where `p` is small is cheap (but the normalization still produces repulsion). The gradient is

```
∂C/∂y_i = 4 Σ_j (p_ij − q_ij) (1 + ||y_i − y_j||²)^{-1} (y_i − y_j)
```

Optimization is gradient descent with momentum. **Early exaggeration** multiplies the attractive term by 12 for the first ~250 iterations so clusters form, then releases it for ~750 more. Learning rate ~200 and 1000 iterations are the classic defaults.

### 10.5 Perplexity

Perplexity is the main knob. Small (5–10): each point cares about a few neighbors, so fine structure appears but clusters fragment. Large (50–100): more neighbors per point, smoother and more global, but small clusters can be absorbed. Rule of thumb: scale it with `n`, try several values, and never compare pictures made with different perplexities as if they were the same.

### 10.6 Implementation

Exact t-SNE costs `O(n²)` per iteration. Barnes–Hut t-SNE (van der Maaten, 2014) approximates the repulsion with a space-partitioning tree, giving `O(n log n)`, and FIt-SNE (Linderman et al., 2019) uses an FFT for the interpolation, roughly `O(n)` per iteration. Practical implementations: `sklearn.manifold.TSNE` (Barnes–Hut), openTSNE, FIt-SNE, Multicore t-SNE. Two settings that improve results a lot (Kobak & Berens, 2019): initialize with PCA (not random), and use a learning rate around `n / 12` with a longer run.

### 10.7 Interpretation caveats

This is the part people skip. Wattenberg, Viégas and Johnson (2016, Distill) showed experimentally that t-SNE plots are routinely over-read:

- **Cluster sizes mean little.** A dense cluster can be small because it is tight, not because it has few points.
- **Distances between clusters mean little.** The gaps are an artifact of the optimization and the perplexity.
- **Density and shape are unreliable.** The algorithm expands dense regions and contracts sparse ones.
- **Results depend on the seed.** Run several seeds and look at what is stable.
- **Clusters can appear in pure noise.** Always check against a null dataset or a downstream metric.
- t-SNE has no out-of-sample transform (parametric variants aside), and it is for 2-D/3-D pictures, not for feature engineering in general.

Use it as a microscope for neighborhood structure: which points are together, and what do they have in common? Do not use it as a ruler.

## 11. UMAP: the modern default

UMAP (Uniform Manifold Approximation and Projection; McInnes, Healy, Melville, 2018) is built from a small amount of topology. The assumptions are that the data is uniformly distributed on a locally connected Riemannian manifold and that the metric is locally constant. From those it constructs a fuzzy topological representation of the data, and then a similar one for the embedding, and matches them.

### 11.1 The neighbor graph

1. Find the approximate k nearest neighbors of each point (NN-descent; `k = n_neighbors`, default 15).
2. For each point `i`, let `ρ_i` be the distance to its nearest neighbor and `σ_i` a bandwidth. Set membership strengths

```
w_{i→j} = exp( −(d(x_i, x_j) − ρ_i) / σ_i )
```

and choose `σ_i` so that `Σ_j w_{i→j} = log₂(k)`. The `ρ_i` term makes the graph locally adaptive: dense regions do not get all their weight from being dense.
3. Symmetrize the directed graph with the probabilistic t-conorm `w_ij = w_{i→j} + w_{j→i} − w_{i→j} w_{j→i}`. The result is a fuzzy graph: every edge has a strength in `[0,1]`.

### 11.2 Topology in UMAP

A fuzzy simplicial set is a graded family of fuzzy sets: vertices, edges, triangles, and so on. UMAP uses the 1-skeleton (edges only), so in practice it is a weighted graph. The low-dimensional representation is another fuzzy graph, with

```
q_ij = (1 + a ||y_i − y_j||^{2b})^{-1}
```

where `a` and `b` are fit from `min_dist` and `spread`. The two graphs are compared with the cross-entropy

```
CE = Σ_edges [ w log(w/q) + (1−w) log((1−w)/(1−q)) ]
```

The first term attracts edges (they should be close), the second repels non-edges (they should not be). Optimization is stochastic gradient descent with negative sampling: sample an edge, then a few random non-edges, and update. The default initialization is a spectral embedding (Laplacian eigenmaps of the graph), then the layout is refined.

### 11.3 `n_neighbors` parameter effects

Small (5–10): local structure dominates; small clusters stay tight but may fragment, and the picture becomes sensitive to noise. Large (30–100): more global structure survives; clusters may merge and local detail smooths out. It plays a role similar to perplexity in t-SNE, but it also directly sets the graph density, so it has a bigger effect on the result.

### 11.4 `min_dist` parameter effects

`min_dist` is the minimum spacing allowed in the embedding. Small (0.0–0.1): points pack tightly into clumps, good for cluster separation. Large (0.5–1.0): points spread evenly, which is better for continuous data and for seeing global arrangements. It does not change which points are neighbors; it changes how they are laid out.

### 11.5 Implementation

`umap-learn` exposes `UMAP(n_neighbors=15, min_dist=0.1, n_components=2, metric='euclidean', random_state=...)`, with `fit`, `transform` (approximate out-of-sample embedding), and `inverse_transform`. It can embed to more than 2 dimensions (10–50 is useful as a feature step), and it can be supervised or semi-supervised using labels. It is fast: on the UMAP documentation's benchmark of about 500k samples, UMAP ran in roughly 1 minute, openTSNE in about 5.5, and scikit-learn's t-SNE in about 2.5.

### 11.6 t-SNE versus UMAP

Both preserve local neighborhoods and both distort global distances. Differences:

- **Speed and scale:** UMAP is usually faster and scales to millions of points; t-SNE exact is `O(n²)`, Barnes–Hut `O(n log n)`, FIt-SNE roughly linear.
- **Objective:** t-SNE minimizes KL on symmetrized neighbor probabilities with a heavy-tailed map kernel; UMAP minimizes cross-entropy on a fuzzy graph with a learned `a, b` curve.
- **Output:** t-SNE is a visualization; UMAP can also produce features, embed new points, and run supervised.
- **Global structure:** UMAP claims an advantage, but Kobak and Linderman (2021) showed that much of the apparent advantage comes from initialization (UMAP used spectral init while the t-SNE implementations compared used random init). With the same informative initialization, t-SNE looks much more like UMAP. Böhm et al. (2022) found no consistent global-structure winner either. Treat the claim with suspicion.
- **Aesthetics:** t-SNE tends to make evenly spaced islands; UMAP tends to preserve more continuous filaments and a more global arrangement at high `n_neighbors`.

Neither is a distance-preserving embedding. Chari and Pachter (2023) make the blunt version of the point: reducing hundreds of dimensions to two inevitably distorts the data, and using those pictures for quantitative biology is often counter-productive. Use them to generate hypotheses, then test the hypotheses in the full space.

## 12. Parameter tuning

A short, practical list:

- **PCA:** whether to standardize; `k` from scree/cumulative/parallel analysis; whiten or not.
- **Kernel PCA:** kernel and width (`gamma`); `k`.
- **t-SNE:** perplexity (5–50, scale with `n`), PCA init, learning rate, 1000+ iterations, several seeds, metric (cosine for text embeddings after normalizing).
- **UMAP:** `n_neighbors` (5–50), `min_dist` (0–1), metric, `random_state`, `n_epochs` for large data.
- **Isomap/LLE/LE:** number of neighbors `k`; the graph is the model.
- **All of them:** scale features first; for pictures, first reduce to 50–100 dimensions with PCA (denoise and speed); and judge by what the reduction is *for*.

The last rule is the important one. If the reduction feeds a classifier, measure the classifier. If it makes a picture, measure how stable the picture is across seeds and how well it matches known labels. A beautiful embedding of random noise is still random noise.

## 13. Practical manifold workflow

1. Clean, then scale (standardize when units differ; otherwise leave the natural scale).
2. Look at the intrinsic dimension (Levina–Bickel) and the PCA scree. If a handful of components carry 90%, the linear world is enough.
3. For a picture: PCA to 50 dims, then t-SNE (perplexity scan, PCA init) or UMAP (`n_neighbors` scan), several seeds, color by known labels.
4. For features: PCA or UMAP(10–50) inside a cross-validated pipeline, compared with the raw features.
5. Stress-test: subsample 80%, rerun, and see which structures survive. Run on shuffled labels as a null.
6. Record the parameters (and the seed) next to the picture. An unlabeled embedding is not evidence.

## 14. Choosing a method: the decision framework

| What you have / need | First choice | Then consider |
|---|---|---|
| Many features, want a fast linear baseline | PCA | randomized SVD, incremental PCA |
| Need interpretable components | PCA, sparse PCA | NMF for non-negative data |
| Have labels, want separation | LDA | supervised UMAP, a classifier |
| Mixed sources, want the sources | ICA | NMF if non-negative |
| Non-negative data with "parts" | NMF | topic models |
| Huge, sparse, streaming | random projection | incremental PCA |
| Nonlinear, want a 2-D picture | UMAP (large), t-SNE (small/medium) | Isomap/LLE/LE for tiny clean sets |
| Nonlinear, want features | UMAP (10–50) | kernel PCA, autoencoders |
| Need to embed new points | PCA, UMAP | kernel PCA with an out-of-sample method |
| Need distances preserved | MDS, Isomap | UMAP with large `n_neighbors`; never t-SNE |

The order of the questions: **do you have labels?** (LDA) → **is the structure linear?** (PCA) → **do you need a picture or features?** (t-SNE/UMAP vs UMAP/kernel PCA). And in every case, compare with the no-reduction baseline.

## 15. Putting it all together

A small end-to-end pipeline in scikit-learn and umap-learn:

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
import umap

X = np.random.randn(500, 30); y = (X[:, 0] + X[:, 1] > 0).astype(int)
X = (X - X.mean(0)) / X.std(0)              # center + scale

pca = PCA(n_components=0.9).fit(X)         # keep 90% of the variance
Z = pca.transform(X)
print(pca.n_components_, pca.explained_variance_ratio_.sum())

pic = TSNE(perplexity=30, init="pca", random_state=0).fit_transform(Z[:, :50])
feat = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Z)

clf = make_pipeline(PCA(n_components=10), LogisticRegression()).fit(X, y)
print(clf.score(X, y), LogisticRegression().fit(X, y).score(X, y))
```

The last line is the habit worth keeping: the PCA variant is only interesting if it beats the plain one on held-out folds.

## References and further reading

Primary sources:

- Pearson, K. (1901). "On lines and planes of closest fit to systems of points in space." *Philosophical Magazine* 2(11), 559–572.
- Hotelling, H. (1933). "Analysis of a complex of statistical variables into principal components." *Journal of Educational Psychology* 24, 417–441.
- Eckart, C., Young, G. (1936). "The approximation of one matrix by another of lower rank." *Psychometrika* 1, 211–218.
- Fisher, R. A. (1936). "The use of multiple measurements in taxonomic problems." *Annals of Eugenics* 7, 179–188.
- Torgerson, W. S. (1952). "Multidimensional scaling: I. Theory and method." *Psychometrika* 17, 401–419.
- Kruskal, J. B. (1964). "Multidimensional scaling by optimizing goodness of fit to a nonmetric hypothesis." *Psychometrika* 29, 1–27.
- Kohonen, T. (1982). "Self-organized formation of topologically correct feature maps." *Biological Cybernetics* 43, 59–69.
- Johnson, W. B., Lindenstrauss, J. (1984). "Extensions of Lipschitz mappings into a Hilbert space." *Contemporary Mathematics* 26, 189–206.
- Hyvärinen, A., Oja, E. (2000). "Independent component analysis: algorithms and applications." *Neural Networks* 13(4–5), 411–430.
- Lee, D. D., Seung, H. S. (1999). "Learning the parts of objects by non-negative matrix factorization." *Nature* 401, 788–791.
- Schölkopf, B., Smola, A., Müller, K.-R. (1998). "Nonlinear component analysis as a kernel eigenvalue problem." *Neural Computation* 10(5), 1299–1319.
- Tenenbaum, J. B., de Silva, V., Langford, J. C. (2000). "A global geometric framework for nonlinear dimensionality reduction." *Science* 290, 2319–2323.
- Roweis, S. T., Saul, L. K. (2000). "Nonlinear dimensionality reduction by locally linear embedding." *Science* 290, 2323–2326.
- Belkin, M., Niyogi, P. (2003). "Laplacian eigenmaps for dimensionality reduction and data representation." *Neural Computation* 15(6), 1373–1396.
- Weinberger, K. Q., Saul, L. K. (2004). "Unsupervised learning of image manifolds by semidefinite programming." *CVPR*.
- Beyer, K., Goldstein, J., Ramakrishnan, R., Shao, U. (1999). "When is 'nearest neighbor' meaningful?" *ICDT*, 217–235.
- Hinton, G. E., Roweis, S. T. (2002). "Stochastic neighbor embedding." *NeurIPS*.
- van der Maaten, L., Hinton, G. (2008). "Visualizing data using t-SNE." *JMLR* 9, 2579–2605.
- van der Maaten, L. (2014). "Accelerating t-SNE using tree-based algorithms." *JMLR* 15, 3221–3245.
- Halko, N., Martinsson, P.-G., Tropp, J. A. (2011). "Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions." *SIAM Review* 53(2), 217–288.
- Candès, E. J., Li, X., Ma, Y., Wright, J. (2011). "Robust principal component analysis?" *JACM* 58(3), 11.
- Zou, H., Hastie, T., Tibshirani, R. (2006). "Sparse principal component analysis." *JCGS* 15(2), 265–286.
- Levina, E., Bickel, P. J. (2005). "Maximum likelihood estimation of intrinsic dimension." *NeurIPS*.
- McInnes, L., Healy, J., Melville, J. (2018). "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction." arXiv:1802.03426.
- Linderman, G. C., Rachh, M., Hoskins, J. G., Steinerberger, S., Kluger, Y. (2019). "Fast interpolation-based t-SNE for improved visualization of single-cell RNA-seq data." *Nature Methods* 16, 243–245.
- Kobak, D., Berens, P. (2019). "The art of using t-SNE for single-cell transcriptomics." *Nature Communications* 10, 5416.
- Kobak, D., Linderman, G. C. (2021). "Initialization is critical for preserving global data structure in both t-SNE and UMAP." *Nature Biotechnology* 39, 156–157.
- Wattenberg, M., Viégas, F., Johnson, I. (2016). "How to use t-SNE effectively." *Distill*. https://distill.pub/2016/misread-tsne/
- Chari, T., Pachter, L. (2023). "The specious art of single-cell genomics." *PLOS Computational Biology* 19(8), e1011288.

Textbooks and docs:

- Jolliffe, I. T., Cadima, J. (2016). "Principal component analysis: a review and recent developments." *Phil. Trans. R. Soc. A* 374, 20150202.
- Jolliffe, I. T. *Principal Component Analysis*, 2nd ed., Springer.
- Hyndman, R. J., Athanasopoulos, G. *Forecasting: Principles and Practice* (PCA in a forecasting context).
- scikit-learn user guide, "Decomposing signals in components" and "Manifold learning": https://scikit-learn.org/stable/modules/decomposition.html and https://scikit-learn.org/stable/modules/manifold.html
- UMAP documentation and benchmarks: https://umap-learn.readthedocs.io/
- openTSNE documentation: https://opentsne.readthedocs.io/

Related pages in this book:

- [047 — prereq: 03 Math › Linear Algebra](047-linear-algebra-prereq.html)
- [06/02 Dimensionality Reduction](../notes/dimensionality-reduction.html) (the starting-point long read)
- [06/01 Clustering](../notes/clustering.html) (the sibling unsupervised topic)
