# Dimensionality Reduction

*Compression · Visualization · Feature engineering*

## Idea
High dimensions break distances, speed and plots. Real data lives on a lower-dimensional surface, so we can compress it — with PCA for most jobs, UMAP or t-SNE for pictures, and special methods for special data.

## Picture
```mermaid
flowchart TD
    accTitle: Dimensionality Reduction
    accDescr: Flowchart: Too many features curse of dimensionality; Manifold hypothesis data lives on a low-D surface; PCA linear: rotate, keep top variance; t-SNE 2D pictures only; UMAP ...
  A["Too many features<br/>curse of dimensionality"] --> B["Manifold hypothesis<br/>data lives on a low-D surface"]
  B --> C["PCA<br/>linear: rotate, keep top variance"]
  B --> D["t-SNE<br/>2D pictures only"]
  B --> E["UMAP<br/>pictures and features"]
  B --> F["Special tools"]
  F --> G["LDA: uses labels"]
  F --> H["ICA: independent sources"]
  F --> I["NMF: non-negative parts"]
  F --> J["Random projection: fast"]
  C --> K["Judge by downstream metric<br/>vs no-reduction baseline"]
  E --> K
  G --> K
```

## A Confession and an Invitation

Every explanation starts reasonable — "PCA finds directions of maximum variance" — then drops into eigenvectors and covariance matrices with no motivation. Problem was not math. Nobody explained *why* these tools exist before dumping machinery, or showed tiny example where you watch thing work.

This chapter gives explanation I wanted back then. Start with real problem — too many features, not enough signal — then build each tool from scratch with examples small enough for head. Start with PCA, workhorse for 80% of cases, then move to t-SNE, UMAP, and specialized methods PCA cannot handle.

## The Curse of Dimensionality

Before learning reduction, feel *why* high dimensions hurt. Not abstract "it's computationally expensive" hurt. Real hurt. Hurt that changes how you think about data.

Start with two data points. In one dimension: 0 and 1. Distance = 1. Add second dimension — (0, 0) and (1, 1). Distance = √2 ≈ 1.41. Three dimensions: (0, 0, 0) and (1, 1, 1). Distance = √3 ≈ 1.73. In 100 dimensions, distance between corners of unit hypercube is √100 = 10.

Sounds harmless. Then intuition breaks. Generate thousand random points uniformly inside 100-dimensional unit hypercube and measure all pairwise distances. Average distance is large. More important: *spread* of distances is tiny relative to mean. Every point sits roughly same distance from every other point.

```python
import numpy as np
np.random.seed(42)
for d in [2, 10, 100, 1000]:
    points = np.random.rand(500, d)
    # Compute all pairwise distances
    diffs = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dists = np.sqrt((diffs ** 2).sum(axis=2))
    # Get upper triangle (unique pairs)
    idx = np.triu_indices(500, k=1)
    pair_dists = dists[idx]
    ratio = pair_dists.std() / pair_dists.mean()
    print(f"d={d:4d}  mean={pair_dists.mean():.2f}  "
          f"std={pair_dists.std():.3f}  std/mean={ratio:.4f}")
```

Run code. Watch std/mean shrink toward zero. In 1000 dimensions, farthest pair and nearest pair are almost same distance. This is **distance concentration**. Pattern clean: relative spread of distances scales roughly as 1/√d. More dimensions. Less discrimination.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two bar charts. Corner to corner distance of the unit cube grows as square root of d: 1, 1.41, 1.73 and 10 for d equal 1, 2, 3 and 100. Spread over mean of all pairwise distances shrinks: 0.47, 0.19, 0.06 and 0.02 for d equal 2, 10, 100 and 1000."><title>Two bar charts. Corner to corner distance of the unit cube grows as square root of d: 1, 1.41, 1.73 and 10 for d equal 1, 2, 3 and 100. Spread over mean of all pairwise distances shrinks: 0.47, 0.19, 0.06 and 0.02 for d equal 2, 10, 100 and 1000.</title><desc>Distances grow with d, but their spread shrinks, so in 1000-D every point is about equally far from every other.</desc>
<text class="h" x="20" y="24">Corner-to-corner distance = √d</text>
<text class="s m" x="20" y="52">d=1</text>
<rect class="bxa" x="84" y="41" width="34" height="14"/>
<text class="s" x="124" y="52">1</text>
<text class="s m" x="20" y="78">d=2</text>
<rect class="bxa" x="84" y="67" width="48.1" height="14"/>
<text class="s" x="138.1" y="78">1.41</text>
<text class="s m" x="20" y="104">d=3</text>
<rect class="bxa" x="84" y="93" width="58.9" height="14"/>
<text class="s" x="148.9" y="104">1.73</text>
<text class="s m" x="20" y="130">d=100</text>
<rect class="bxa" x="84" y="119" width="340" height="14"/>
<text class="s" x="430" y="130">10</text>
<text class="h" x="20" y="176">Spread / mean of all distances</text>
<text class="s m" x="20" y="194">500 random points (code above)</text>
<text class="s m" x="20" y="218">d=2</text>
<rect class="bxw" x="84" y="207" width="332.1" height="14"/>
<text class="s" x="422.1" y="218">0.47</text>
<text class="s m" x="20" y="242">d=10</text>
<rect class="bxw" x="84" y="231" width="133.6" height="14"/>
<text class="s" x="223.6" y="242">0.19</text>
<text class="s m" x="20" y="266">d=100</text>
<rect class="bxw" x="84" y="255" width="41.4" height="14"/>
<text class="s" x="131.4" y="266">0.06</text>
<text class="s m" x="20" y="290">d=1000</text>
<rect class="bxw" x="84" y="279" width="13" height="14"/>
<text class="s" x="103" y="290">0.02</text>
<text class="s wa" x="460" y="290" text-anchor="end">≈ 1/√d</text>
</svg>
<figcaption>Distances grow with d, but their spread shrinks, so in 1000-D every point is about equally far from every other.</figcaption>
</figure>

Now think about k-nearest neighbors. Algorithm finds k closest points, then votes. If every point is roughly equidistant, "nearest" neighbors are barely closer than far strangers. Vote turns random. K-NN does not slowly degrade in high dimensions. It effectively stops working.

Three things break as dimensions grow. **Speed** — distance calculations scale linearly with features, and tree-based indexes like KD-trees collapse toward brute-force search past about 20 dimensions. **Overfitting** — 200 samples with 500 features gives model huge room to memorize noise. Some spurious direction in 500-D space will separate classes by accident. **Visualization** — you cannot plot 500 axes. Barely fake 3.

Reason for dimensionality reduction: without it, large parts of machine learning stop working.

## The Manifold Hypothesis — Why Reduction Even Works

Question bugged me long time: if we throw away dimensions, do we throw away information? How compress 500 features to 50 and still keep useful model?

Answer is **manifold hypothesis**. Name sounds fancy. Idea simple. Real high-dimensional data usually does not fill whole space. It lies on or near lower-dimensional surface — **manifold** — inside high-dimensional space.

Picture Swiss roll. Take flat 2D sheet and curl it in 3D space. Data points live in 3D, but *real* structure — relationships between points — is 2D. Two points far apart in 3D — one outside roll, one inside — may be close when you unroll sheet. 2D surface is manifold.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A Swiss roll seen from the side as a spiral. Points A and B sit on neighbor layers, close in 3D. Unrolled into a flat strip, A and B are far apart along the sheet."><title>A Swiss roll seen from the side as a spiral. Points A and B sit on neighbor layers, close in 3D. Unrolled into a flat strip, A and B are far apart along the sheet.</title><desc>In 3D, A and B look like neighbors; on the unrolled sheet they are far apart. The sheet is the 2D manifold.</desc>
<defs><marker id="b0602b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0602b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="la" d="M135,150 L135.5,149.4 L135.9,148.7 L136.2,148 L136.6,147.2 L136.8,146.4 L137,145.5 L137.2,144.6 L137.3,143.7 L137.3,142.7 L137.2,141.8 L137.1,140.8 L136.9,139.8 L136.6,138.7 L136.2,137.7 L135.8,136.7 L135.3,135.7 L134.6,134.7 L133.9,133.8 L133.2,132.8 L132.3,131.9 L131.4,131.1 L130.4,130.3 L129.3,129.5 L128.2,128.9 L126.9,128.2 L125.7,127.7 L124.3,127.2 L122.9,126.8 L121.5,126.5 L120,126.3 L118.5,126.2 L116.9,126.2 L115.4,126.2 L113.8,126.4 L112.2,126.7 L110.5,127.1 L108.9,127.6 L107.3,128.2 L105.8,129 L104.2,129.8 L102.7,130.8 L101.2,131.8 L99.8,133 L98.4,134.3 L97.1,135.7 L95.9,137.2 L94.7,138.8 L93.7,140.4 L92.7,142.2 L91.8,144 L91.1,146 L90.4,147.9 L89.9,150 L89.5,152.1 L89.2,154.3 L89,156.5 L89,158.7 L89.1,161 L89.4,163.2 L89.8,165.5 L90.4,167.8 L91.1,170 L91.9,172.3 L92.9,174.5 L94.1,176.7 L95.4,178.8 L96.8,180.8 L98.4,182.8 L100.1,184.7 L101.9,186.5 L103.9,188.2 L106,189.9 L108.2,191.3 L110.6,192.7 L113,194 L115.5,195.1 L118.1,196 L120.8,196.8 L123.6,197.4 L126.4,197.9 L129.3,198.2 L132.2,198.3 L135.2,198.3 L138.1,198.1 L141.1,197.7 L144.1,197.1 L147,196.3 L150,195.3 L152.9,194.1 L155.7,192.8 L158.5,191.3 L161.2,189.6 L163.8,187.7 L166.3,185.6 L168.8,183.4 L171.1,181 L173.2,178.5 L175.2,175.8 L177.1,173 L178.8,170 L180.4,166.9 L181.7,163.7 L182.9,160.4 L183.9,157 L184.7,153.5 L185.3,150 L185.6,146.4 L185.8,142.8 L185.7,139.1 L185.4,135.4 L184.9,131.7 L184.2,128 L183.2,124.4 L182,120.7 L180.6,117.2 L178.9,113.7 L177,110.3 L175,106.9 L172.7,103.7 L170.2,100.6 L167.5,97.7 L164.6,94.9 L161.5,92.2 L158.2,89.7 L154.8,87.5 L151.2,85.4 L147.5,83.5 L143.6,81.8 L139.7,80.4 L135.6,79.1 L131.4,78.2 L127.2,77.4 L122.8,77 L118.5,76.7 L114.1,76.8 L109.7,77.1 L105.2,77.7 L100.8,78.5 L96.5,79.7 L92.1,81 L87.9,82.7 L83.7,84.6 L79.6,86.8 L75.7,89.2 L71.8,91.9 L68.1,94.8 L64.6,98 L61.3,101.3 L58.1,104.9 L55.1,108.7 L52.4,112.7 L49.9,116.9 L47.6,121.3 L45.6,125.8 L43.8,130.4 L42.3,135.1 L41.1,140 L40.2,145 L39.6,150"/>
<circle class="fa" cx="125" cy="77.2" r="6"/>
<circle class="fa" cx="125" cy="127.4" r="6"/>
<text class="s ac" x="135" y="71.2">A</text>
<text class="s ac" x="135" y="131.4">B</text>
<line class="lo dash" x1="125" y1="83.2" x2="125" y2="121.4"/>
<text class="s ok" x="125" y="262" text-anchor="middle">3D: A and B close</text>
<text class="h" x="20" y="24">Swiss roll (side view)</text>
<rect class="bxa" x="270" y="124" width="190" height="32" rx="2"/>
<circle class="fa" cx="408.2" cy="140" r="6"/>
<circle class="fa" cx="281.9" cy="140" r="6"/>
<text class="s ac" x="408.2" y="116" text-anchor="middle">A</text>
<text class="s ac" x="281.9" y="116" text-anchor="middle">B</text>
<line class="lw" x1="281.9" y1="166" x2="408.2" y2="166" marker-end="url(#b0602b1)" marker-start="url(#b0602b1)"/>
<text class="s wa" x="345" y="186" text-anchor="middle">far along the sheet</text>
<text class="s" x="365" y="82" text-anchor="middle">unrolled sheet (2D)</text>
<line class="ln" x1="222" y1="150" x2="262" y2="150" marker-end="url(#b0602b2)"/>
<text class="s m" x="365" y="262" text-anchor="middle">keep the sheet, drop</text>
<text class="s m" x="365" y="278" text-anchor="middle">the empty space</text>
</svg>
<figcaption>In 3D, A and B look like neighbors; on the unrolled sheet they are far apart. The sheet is the 2D manifold.</figcaption>
</figure>

This happens all time in real data. Face images live in millions of pixel dimensions, but real variation — pose, lighting, expression, identity — has maybe few hundred degrees of freedom. User behavior dataset may have 300 features, but users often vary along handful of axes: price-sensitive vs. brand-loyal, frequent-browser vs. targeted-buyer, impulse vs. deliberate.

Dimensionality reduction works because data was never truly high-dimensional. We are not crushing information. We are finding lower-dimensional surface where data lives and throwing away empty space around it. Think map projection: Earth's surface is 2D even though embedded in 3D. Good map preserves relationships that matter and drops dimension — altitude, for most uses — that does not.

Keep map projection analogy. Different dimensionality reduction methods are different map projections. Each sacrifices something. Right choice depends on what you need to preserve.

## PCA: Finding the Best Camera Angle

### The Photography Analogy

Imagine 3D sculpture. Need one catalog photo — one 2D image that keeps as much detail as possible. Walk around searching for angle that shows most. Front shows face and arms. Side hides arms behind torso. Directly above flattens everything into blob.

**PCA finds best camera angle.** It rotates coordinate system so first axis captures most variation, second axis captures most remaining variation perpendicular to first, and so on. Then it drops axes that show least — axes where sculpture looks same from every angle.

Key insight: PCA does not warp, stretch, or distort data. It rotates data. New axes — **principal components** — are ordered by how much spread they capture. First few show interesting directions. Rest is noise you can ignore.

### A Tiny Example: 4 Products, 3 Features

Make it concrete. Suppose you build product recommendation system for small online store. You have 4 products. For each, you measure 3 user-behavior features: average time on product page in seconds, wishlist adds, and purchases.

```python
import numpy as np

# 4 products × 3 features: [page_time, wishlists, purchases]
X = np.array([
    [120,  15,  45],   # Product A: popular, high engagement
    [100,  12,  40],   # Product B: somewhat popular
    [ 20,   2,   5],   # Product C: niche, low engagement
    [ 30,   4,   8],   # Product D: niche, slightly more visible
])

# Step 1: Center the data (subtract the mean of each feature)
X_centered = X - X.mean(axis=0)
print("Centered data:")
print(X_centered)
# [[ 52.5  6.75 20.5 ]
#  [ 32.5  3.75 15.5 ]
#  [-47.5 -6.25 -19.5 ]
#  [-37.5 -4.25 -16.5 ]]
```

Look at centered values. Products A and B are positive across all three features. Products C and D are negative across all three. Features move together — page time up, wishlists and purchases up too. PCA exploits this correlated movement.

If all three features tell roughly same story — "product popular" — you do not need three numbers per product. One number — "popularity score" — may capture most of it. First principal component becomes that score.

### The Covariance Matrix

To find direction of maximum spread, quantify how features vary together. **covariance matrix** does that.

```python
# Step 2: Compute the covariance matrix
n = X_centered.shape[0]
C = (1 / (n - 1)) * X_centered.T @ X_centered
print("Covariance matrix (3×3):")
print(np.round(C, 1))
# [[2491.7  310.8 1041.7]
#  [ 310.8   38.9  129.5]
#  [1041.7  129.5  437.7]]
```

**C = (1/(n−1)) XᵀX** has shape (features × features) — here, 3×3. Diagonal entries are feature variances. C[0,0] = 2491.7 is variance of page\_time; large because page\_time uses big numbers. Off-diagonal C[0,1] = 310.8 is covariance between page\_time and wishlists — positive, so they move together.

Each entry says how two features relate. Covariance matrix summarizes linear relationships in data. PCA looks for directions where variance concentrates.

### Eigendecomposition

First time I saw PCA described as "eigendecomposition of covariance matrix," I almost closed tab. Phrase sounded built to scare beginners.

Actual eigendecomposition: give it square matrix — our covariance matrix C. It returns **eigenvectors** — directions — and **eigenvalues** — one number per direction showing variance along that direction. Eigenvectors are perpendicular. Sort by eigenvalue. First direction captures most variance, second captures next, and so on.

```python
# Step 3: Eigendecompose the covariance matrix
eigenvalues, eigenvectors = np.linalg.eigh(C)

# Sort by eigenvalue descending (eigh returns ascending)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print("Eigenvalues:", np.round(eigenvalues, 1))
# [2966.2    2.0    0.0]

print("Explained variance ratios:")
ratios = eigenvalues / eigenvalues.sum()
print(np.round(ratios, 4))
# [0.9993  0.0007  0.0000]
print("\nFirst eigenvector (PC1 direction):")
print(np.round(eigenvectors[:, 0], 4))
# [-0.9165 -0.1143 -0.3834]
```

Look at eigenvalues. First one (2966.2) crushes other two (2.0 and 0.05). So 99.93% of variance in this 3-feature dataset lives along one direction. Data cloud is not sphere. Data cloud is cigar. We started with 3 features. Data screams: one dimension.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The four centered products plotted by page time and purchases lie almost on one line. PC1 runs along that line; PC2 is short and perpendicular."><title>The four centered products plotted by page time and purchases lie almost on one line. PC1 runs along that line; PC2 is short and perpendicular.</title><desc>The cloud is a cigar, not a ball: one direction, PC1, holds almost all the spread.</desc>
<defs><marker id="b0602d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0602d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="120" y1="150" x2="370" y2="150"/>
<line class="gr" x1="240" y1="30" x2="240" y2="270"/>
<text class="s m" x="370" y="168" text-anchor="end">page time</text>
<text class="s m" x="246" y="42">purchases</text>
<line class="la" x1="124.7" y1="198.2" x2="355.3" y2="101.8" marker-end="url(#b0602d1)" marker-start="url(#b0602d1)"/>
<text class="s ac" x="365.3" y="105.8">PC1</text>
<line class="lw" x1="248.5" y1="170.3" x2="231.5" y2="129.7" marker-end="url(#b0602d2)" marker-start="url(#b0602d2)"/>
<text class="s wa" x="223.5" y="131.7" text-anchor="end">PC2</text>
<circle class="fo" cx="345" cy="109" r="5.5"/>
<text class="s" x="355" y="127" text-anchor="middle">A</text>
<circle class="fo" cx="305" cy="119" r="5.5"/>
<text class="s" x="295" y="111" text-anchor="middle">B</text>
<circle class="fo" cx="145" cy="189" r="5.5"/>
<text class="s" x="155" y="207" text-anchor="middle">C</text>
<circle class="fo" cx="165" cy="183" r="5.5"/>
<text class="s" x="155" y="175" text-anchor="middle">D</text>
<text class="h" x="20" y="24">Centered data (wishlists hidden)</text>
<text class="s ac" x="20" y="266">PC1 holds over 99% of the variance.</text>
<text class="s m" x="20" y="284">PC2 and PC3 hold the rest.</text>
</svg>
<figcaption>The cloud is a cigar, not a ball: one direction, PC1, holds almost all the spread.</figcaption>
</figure>

First eigenvector [-0.92, -0.11, -0.38] gives cigar direction. It loads heavily on page\_time, with smaller contributions from wishlists and purchases. This is our "popularity score" direction.

Formal decomposition: **C = VΛVᵀ**. V holds eigenvectors as columns. Λ holds eigenvalues on diagonal. Equation done. Columns of V are principal component directions. Eigenvalues in Λ say how important each direction is.

```python
# Step 4: Project the data onto the first principal component
pc1 = X_centered @ eigenvectors[:, 0]  # 4 products → 4 scores
print("PC1 scores:", np.round(pc1, 1))
# [-56.7  -36.2   51.7   41.2]

# Products A and B get large negative scores (popular)
# Products C and D get large positive scores (niche)
# One number now captures most of the 3-feature story
```

That is PCA. Center data. Compute covariance matrix. Find eigenvectors. Project onto top k. Everything else is optimization, numerics, and practical advice.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="PCA in four steps with shapes: X of 4 products by 3 features is centered, giving a 4 by 3 matrix whose values are shown; covariance C is 3 by 3; eigh gives V 3 by 3 and sorted eigenvalues; projecting on the first eigenvector gives 4 scores, negative for A and B, positive for C and D."><title>PCA in four steps with shapes: X of 4 products by 3 features is centered, giving a 4 by 3 matrix whose values are shown; covariance C is 3 by 3; eigh gives V 3 by 3 and sorted eigenvalues; projecting on the first eigenvector gives 4 scores, negative for A and B, positive for C and D.</title><desc>Center, covariance, eigenvectors, project: the 4×3 table turns into one score per product.</desc>
<defs><marker id="b0602c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0602c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="16" width="220" height="54" rx="5"/>
<text class="s" x="130" y="38.8" text-anchor="middle">X: 4 products</text>
<text class="s mono m" x="130" y="54.8" text-anchor="middle">(4, 3)</text>
<rect class="bxa" x="20" y="92" width="220" height="54" rx="5"/>
<text class="s" x="130" y="114.8" text-anchor="middle">1 center: X − mean</text>
<text class="s mono m" x="130" y="130.8" text-anchor="middle">(4, 3)</text>
<rect class="bxa" x="20" y="168" width="220" height="54" rx="5"/>
<text class="s" x="130" y="190.8" text-anchor="middle">2 C = XᵀX / (n − 1)</text>
<text class="s mono m" x="130" y="206.8" text-anchor="middle">(3, 3)</text>
<rect class="bxa" x="20" y="244" width="220" height="54" rx="5"/>
<text class="s" x="130" y="266.8" text-anchor="middle">3 eigh(C), sort λ ↓</text>
<text class="s mono m" x="130" y="282.8" text-anchor="middle">V (3, 3), λ (3,)</text>
<rect class="bxo" x="20" y="320" width="220" height="54" rx="5"/>
<text class="s" x="130" y="342.8" text-anchor="middle">4 scores = X · v₁</text>
<text class="s mono m" x="130" y="358.8" text-anchor="middle">(4,)</text>
<line class="la" x1="130" y1="70" x2="130" y2="90" marker-end="url(#b0602c1)"/>
<line class="la" x1="130" y1="146" x2="130" y2="166" marker-end="url(#b0602c1)"/>
<line class="la" x1="130" y1="222" x2="130" y2="242" marker-end="url(#b0602c1)"/>
<line class="la" x1="130" y1="298" x2="130" y2="318" marker-end="url(#b0602c1)"/>
<text class="s m" x="270" y="62">centered X</text>
<text class="s m" x="328" y="84" text-anchor="middle">time</text>
<text class="s m" x="384" y="84" text-anchor="middle">wish</text>
<text class="s m" x="440" y="84" text-anchor="middle">buy</text>
<text class="s" x="290" y="108" text-anchor="end">A</text>
<rect class="bxa" x="300" y="92" width="56" height="22"/>
<text class="s mono" x="328" y="108" text-anchor="middle">52.5</text>
<rect class="bxa" x="356" y="92" width="56" height="22"/>
<text class="s mono" x="384" y="108" text-anchor="middle">6.75</text>
<rect class="bxa" x="412" y="92" width="56" height="22"/>
<text class="s mono" x="440" y="108" text-anchor="middle">20.5</text>
<text class="s" x="290" y="130" text-anchor="end">B</text>
<rect class="bxa" x="300" y="114" width="56" height="22"/>
<text class="s mono" x="328" y="130" text-anchor="middle">32.5</text>
<rect class="bxa" x="356" y="114" width="56" height="22"/>
<text class="s mono" x="384" y="130" text-anchor="middle">3.75</text>
<rect class="bxa" x="412" y="114" width="56" height="22"/>
<text class="s mono" x="440" y="130" text-anchor="middle">15.5</text>
<text class="s" x="290" y="152" text-anchor="end">C</text>
<rect class="bxw" x="300" y="136" width="56" height="22"/>
<text class="s mono" x="328" y="152" text-anchor="middle">-47.5</text>
<rect class="bxw" x="356" y="136" width="56" height="22"/>
<text class="s mono" x="384" y="152" text-anchor="middle">-6.25</text>
<rect class="bxw" x="412" y="136" width="56" height="22"/>
<text class="s mono" x="440" y="152" text-anchor="middle">-19.5</text>
<text class="s" x="290" y="174" text-anchor="end">D</text>
<rect class="bxw" x="300" y="158" width="56" height="22"/>
<text class="s mono" x="328" y="174" text-anchor="middle">-37.5</text>
<rect class="bxw" x="356" y="158" width="56" height="22"/>
<text class="s mono" x="384" y="174" text-anchor="middle">-4.25</text>
<rect class="bxw" x="412" y="158" width="56" height="22"/>
<text class="s mono" x="440" y="174" text-anchor="middle">-16.5</text>
<text class="s ac" x="270" y="202">A, B: all above mean</text>
<text class="s wa" x="270" y="220">C, D: all below mean</text>
<text class="s m" x="270" y="238">features move together</text>
<line class="ln" x1="244" y1="119" x2="264" y2="119" marker-end="url(#b0602c2)"/>
<text class="s" x="270" y="342">A, B: score &lt; 0</text>
<text class="s" x="270" y="360">C, D: score &gt; 0</text>
<text class="s ok" x="270" y="378">one number per product</text>
</svg>
<figcaption>Center, covariance, eigenvectors, project: the 4×3 table turns into one score per product.</figcaption>
</figure>

### SVD: What Actually Runs Under the Hood

In toy example with 3 features, we built Xᵀ X and eigendecomposed it. Fine for small problems. Now imagine gene expression data with 20,000 features. Xᵀ X becomes 20,000 × 20,000 — 400 million entries. Building it costs a lot. Decomposing it costs more. Worse, multiplying Xᵀ X can amplify floating-point error and hurt numerical stability.

In practice, nobody forms Xᵀ X. We apply **Singular Value Decomposition** directly to data matrix X:

```python
# X = U Σ Vᵀ
# U: (n × n) — left singular vectors (row space)
# Σ: (n × p) diagonal — singular values
# V: (p × p) — right singular vectors (= principal component directions!)

U, sigma, Vt = np.linalg.svd(X_centered, full_matrices=False)

print("Singular values:", np.round(sigma, 2))
# [94.33   2.45   0.37]

# The relationship: eigenvalue_i = sigma_i^2 / (n - 1)
print("Eigenvalues from SVD:", np.round(sigma**2 / (n - 1), 1))
# [2966.2    2.0    0.0]  — matches eigendecomposition exactly!

print("PC directions from SVD (rows of Vt):")
print(np.round(Vt[0], 4))
# Same direction as eigenvectors[:, 0], possibly sign-flipped
```

Right singular vectors — rows of Vᵀ — are principal component directions. Singular values σᵢ relate to eigenvalues by λᵢ = σᵢ² / (n − 1). Same answer. Better numerics. No covariance matrix build.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="SVD shapes for the 4 by 3 centered data: X equals U of shape 4 by 3 times diagonal Sigma 3 by 3 times V transpose 3 by 3. Rows of V transpose are the PC directions, and eigenvalue i equals sigma i squared over n minus 1. Building X transpose X for 20,000 features would need 400 million entries."><title>SVD shapes for the 4 by 3 centered data: X equals U of shape 4 by 3 times diagonal Sigma 3 by 3 times V transpose 3 by 3. Rows of V transpose are the PC directions, and eigenvalue i equals sigma i squared over n minus 1. Building X transpose X for 20,000 features would need 400 million entries.</title><desc>SVD works on X itself; the rows of Vᵀ are the PC directions and λᵢ = σᵢ² / (n − 1).</desc>
<defs><marker id="b0602e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="30" y="60" width="14" height="14"/>
<rect class="bxa" x="44" y="60" width="14" height="14"/>
<rect class="bxa" x="58" y="60" width="14" height="14"/>
<rect class="bxa" x="30" y="74" width="14" height="14"/>
<rect class="bxa" x="44" y="74" width="14" height="14"/>
<rect class="bxa" x="58" y="74" width="14" height="14"/>
<rect class="bxa" x="30" y="88" width="14" height="14"/>
<rect class="bxa" x="44" y="88" width="14" height="14"/>
<rect class="bxa" x="58" y="88" width="14" height="14"/>
<rect class="bxa" x="30" y="102" width="14" height="14"/>
<rect class="bxa" x="44" y="102" width="14" height="14"/>
<rect class="bxa" x="58" y="102" width="14" height="14"/>
<text class="l" x="92" y="94" text-anchor="middle">=</text>
<rect class="bx" x="120" y="60" width="14" height="14"/>
<rect class="bx" x="134" y="60" width="14" height="14"/>
<rect class="bx" x="148" y="60" width="14" height="14"/>
<rect class="bx" x="120" y="74" width="14" height="14"/>
<rect class="bx" x="134" y="74" width="14" height="14"/>
<rect class="bx" x="148" y="74" width="14" height="14"/>
<rect class="bx" x="120" y="88" width="14" height="14"/>
<rect class="bx" x="134" y="88" width="14" height="14"/>
<rect class="bx" x="148" y="88" width="14" height="14"/>
<rect class="bx" x="120" y="102" width="14" height="14"/>
<rect class="bx" x="134" y="102" width="14" height="14"/>
<rect class="bx" x="148" y="102" width="14" height="14"/>
<text class="l" x="184" y="94" text-anchor="middle">·</text>
<rect class="bxa" x="210" y="60" width="14" height="14"/>
<rect class="bxa" x="224" y="74" width="14" height="14"/>
<rect class="bxa" x="238" y="88" width="14" height="14"/>
<rect class="ln dash" x="210" y="60" width="42" height="42"/>
<text class="l" x="274" y="94" text-anchor="middle">·</text>
<rect class="bxo" x="300" y="60" width="14" height="14"/>
<rect class="bxo" x="314" y="60" width="14" height="14"/>
<rect class="bxo" x="328" y="60" width="14" height="14"/>
<rect class="bx" x="300" y="74" width="14" height="14"/>
<rect class="bx" x="314" y="74" width="14" height="14"/>
<rect class="bx" x="328" y="74" width="14" height="14"/>
<rect class="bx" x="300" y="88" width="14" height="14"/>
<rect class="bx" x="314" y="88" width="14" height="14"/>
<rect class="bx" x="328" y="88" width="14" height="14"/>
<text x="51" y="140" text-anchor="middle">X</text>
<text class="s mono m" x="51" y="158" text-anchor="middle">(4, 3)</text>
<text x="141" y="140" text-anchor="middle">U</text>
<text class="s mono m" x="141" y="158" text-anchor="middle">(4, 3)</text>
<text x="231" y="140" text-anchor="middle">Σ</text>
<text class="s m" x="231" y="158" text-anchor="middle">σ₁ ≥ σ₂ ≥ σ₃</text>
<text x="321" y="140" text-anchor="middle">Vᵀ</text>
<text class="s mono m" x="321" y="158" text-anchor="middle">(3, 3)</text>
<line class="lo" x1="348" y1="67" x2="378" y2="67" marker-end="url(#b0602e1)"/>
<text class="s ok" x="386" y="72">row 0: PC1</text>
<text class="h" x="20" y="24">full_matrices=False on 4 × 3 data</text>
<text class="s ac" x="20" y="196">λᵢ = σᵢ² / (n − 1)</text>
<line class="gr" x1="20" y1="214" x2="460" y2="214"/>
<text class="s wa" x="20" y="240">Skipped: XᵀX for 20,000 features</text>
<text class="s wa" x="20" y="258">= 20,000 × 20,000 = 400 million entries,</text>
<text class="s wa" x="20" y="276">and it can amplify float error.</text>
</svg>
<figcaption>SVD works on X itself; the rows of Vᵀ are the PC directions and λᵢ = σᵢ² / (n − 1).</figcaption>
</figure>

**Randomized SVD** goes further. If you need top 50 components out of 20,000 features, do not compute all 20,000. Randomized algorithms use random projections to approximate top-k singular vectors much faster. Scikit-learn does this automatically when you set `svd_solver='randomized'` or `'auto'` and n\_components is small relative to features.

Big limitation: eigendecomposition and SVD find **linear** directions. They can rotate data. They cannot bend data. Remember Swiss roll — 2D sheet curled in 3D. PCA would flatten by maximum variance, project spiral onto line, and mangle structure. PCA finds best camera angle for sculpture. PCA cannot unroll sculpture into flat photograph. Nonlinear methods handle that. Next section.

### How Many Components? The Scree Plot

Knowing PCA mechanics is one thing. Choosing how many components to keep is real question.

**explained variance ratio** for component k is its eigenvalue divided by sum of all eigenvalues. In product example, PC1 explained 99.93%. Lucky case. Data was almost one-dimensional. Real datasets are messier.

**scree plot** shows explained variance ratios from largest to smallest. Look for **elbow** — point where curve drops and each extra component gives diminishing returns. Past elbow: mostly noise.

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
print(f"Original shape: {X.shape}")  # (1797, 64) — 64 pixel features

# ALWAYS standardize before PCA
X_scaled = StandardScaler().fit_transform(X)

# Fit with all components to inspect the variance breakdown
pca_full = PCA().fit(X_scaled)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)

# How many components for 95% variance?
n_95 = np.argmax(cumvar >= 0.95) + 1
print(f"Components for 95% variance: {n_95}")  # ~28

# Now reduce for real
pca = PCA(n_components=n_95)
X_reduced = pca.fit_transform(X_scaled)
print(f"Reduced shape: {X_reduced.shape}")  # (1797, 28)

# Sanity check: reconstruction error
X_back = pca.inverse_transform(X_reduced)
mse = np.mean((X_scaled - X_back) ** 2)
print(f"Reconstruction MSE: {mse:.4f}")
```

Pragmatic rule: **keep enough components to reach 90–95% cumulative explained variance**. Then validate on real downstream task. If classification accuracy holds, compression worked. If not, raise threshold.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Sketch of a scree plot: bars of explained variance ratio fall fast and flatten after an elbow; the cumulative line rises and crosses the 95 percent line at the number of components to keep."><title>Sketch of a scree plot: bars of explained variance ratio fall fast and flatten after an elbow; the cumulative line rises and crosses the 95 percent line at the number of components to keep.</title><desc>Bars fall then flatten at the elbow; keep the first k where the cumulative line crosses 90 to 95%.</desc>
<line class="ln" x1="56" y1="240" x2="456" y2="240"/>
<line class="ln" x1="56" y1="240" x2="56" y2="34"/>
<text class="s m" x="62" y="38">variance</text>
<text class="s m" x="50" y="244" text-anchor="end">0</text>
<text class="s m" x="456" y="260" text-anchor="end">component (sorted)</text>
<rect class="bxa" x="62" y="180" width="22" height="60"/>
<rect class="bxa" x="86" y="206" width="22" height="34"/>
<rect class="bxa" x="110" y="218" width="22" height="22"/>
<rect class="bxa" x="134" y="224" width="22" height="16"/>
<rect class="bx" x="158" y="228" width="22" height="12"/>
<rect class="bx" x="182" y="230" width="22" height="10"/>
<rect class="bx" x="206" y="232" width="22" height="8"/>
<rect class="bx" x="230" y="233" width="22" height="7"/>
<rect class="bx" x="254" y="234" width="22" height="6"/>
<rect class="bx" x="278" y="235" width="22" height="5"/>
<rect class="bx" x="302" y="236" width="22" height="4"/>
<rect class="bx" x="326" y="236.4" width="22" height="3.6"/>
<rect class="bx" x="350" y="236.8" width="22" height="3.2"/>
<rect class="bx" x="374" y="237.2" width="22" height="2.8"/>
<rect class="bx" x="398" y="237.6" width="22" height="2.4"/>
<rect class="bx" x="422" y="238" width="22" height="2"/>
<path class="lo" d="M73,180 L97,146 L121,124 L145,108 L169,96 L193,86 L217,78 L241,71 L265,65 L289,60 L313,56 L337,52.4 L361,49.2 L385,46.4 L409,44 L433,42"/>
<circle class="fo" cx="73" cy="180" r="2.8"/>
<circle class="fo" cx="97" cy="146" r="2.8"/>
<circle class="fo" cx="121" cy="124" r="2.8"/>
<circle class="fo" cx="145" cy="108" r="2.8"/>
<circle class="fo" cx="169" cy="96" r="2.8"/>
<circle class="fo" cx="193" cy="86" r="2.8"/>
<circle class="fo" cx="217" cy="78" r="2.8"/>
<circle class="fo" cx="241" cy="71" r="2.8"/>
<circle class="fo" cx="265" cy="65" r="2.8"/>
<circle class="fo" cx="289" cy="60" r="2.8"/>
<circle class="fo" cx="313" cy="56" r="2.8"/>
<circle class="fo" cx="337" cy="52.4" r="2.8"/>
<circle class="fo" cx="361" cy="49.2" r="2.8"/>
<circle class="fo" cx="385" cy="46.4" r="2.8"/>
<circle class="fo" cx="409" cy="44" r="2.8"/>
<circle class="fo" cx="433" cy="42" r="2.8"/>
<line class="lw dash" x1="56" y1="50" x2="456" y2="50"/>
<text class="s wa" x="50" y="54" text-anchor="end">95%</text>
<line class="lw dash" x1="361" y1="50" x2="361" y2="240"/>
<text class="s wa" x="367" y="180">keep k</text>
<text class="s ok" x="246" y="150">cumulative</text>
<text class="s ac" x="160" y="120">elbow</text>
<line class="la" x1="156" y1="124" x2="146" y2="218"/>
</svg>
<figcaption>Bars fall then flatten at the elbow; keep the first k where the cumulative line crosses 90 to 95%.</figcaption>
</figure>

Confession: 90–95% rule is starting point, not gospel. Some datasets are fine at 80%. Others fail even at 99% because signal lives in low-variance components. Scree plot guides. Downstream metric decides.

### PCA in Production

Common PCA mistake: fit PCA on whole dataset, including test set, before cross-validation. That leaks information. Principal components use data statistics — means, variances, covariances. If those include test data, model already peeked.

**Standardize first!** PCA maximizes variance. If feature A ranges from 0 to 1,000,000 and feature B from 0 to 1, PCA will think A dominates — not because A is more informative, but because A has bigger numbers. Use StandardScaler before PCA. Every time. My first PCA reduced 50 features to one component that was 99.9% "revenue in dollars."

Fix: put PCA inside scikit-learn Pipeline, so it sees only training data in each fold:

```python
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# The right way: PCA inside the pipeline, after scaling
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=0.95)),  # float = auto-select for 95% variance
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])

scores = cross_val_score(pipe, X, y, cv=5, scoring='accuracy')
print(f"PCA pipeline accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

# Compare: no PCA
pipe_full = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])
scores_full = cross_val_score(pipe_full, X, y, cv=5, scoring='accuracy')
print(f"Full features accuracy: {scores_full.mean():.3f} ± {scores_full.std():.3f}")
```

Passing `n_components=0.95` as float tells PCA: keep however many components reach 95% explained variance. No manual tuning. Component count adapts to data in each training fold.

### PCA ≈ Linear Autoencoder

This connection clicked once, then changed how I think about learned representations.

Build neural network with one hidden layer, linear activations, and MSE loss. Input and output are same data — autoencoder reconstructs its own input. Hidden layer has k neurons, fewer than input dimension — bottleneck. Train it.

Network learns projection down to k dimensions and back up, minimizing reconstruction error. Subspace it finds is *exactly* PCA subspace. Same math. Encoder learns top-k eigenvectors. Decoder learns their transpose.

Add nonlinear activations and you get something stronger — nonlinear autoencoder that captures curves and folds PCA misses. But linear case *is* PCA. So PCA is baseline for learned compressions. Fancy autoencoder claim? Check whether it beats linear projection first.

## When PCA Fails: The Nonlinear World

Remember Swiss roll — 2D sheet curled into spiral in 3D? Watch PCA touch it.

```python
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA

X_swiss, color = make_swiss_roll(n_samples=1500, noise=0.5, random_state=42)
print(f"Swiss roll shape: {X_swiss.shape}")  # (1500, 3)

# PCA: project from 3D to 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_swiss)

# If you plot X_pca colored by 'color', you'll see the spiral
# has been flattened — points that were far apart on the sheet
# (but close in 3D because the sheet is rolled up) are now
# overlapping. PCA preserved the 3D distances, not the
# 2D-on-the-manifold distances.
print(f"Variance explained: {pca.explained_variance_ratio_.sum():.2%}")
# High! PCA thinks it did great. But the structure is mangled.
```

PCA finds two directions of maximum variance in 3D and projects onto them. Those are width and height of roll. Spiral structure — *actual* geometry of data — gets flattened and folded onto itself. Points far apart along sheet surface land on top of each other in PCA projection.

Back to map analogy: this is like making flat Earth map from one photo in space. You capture one hemisphere and lose other. Need real map projection — algorithm that knows Earth is curved and unfolds it well. Nonlinear methods do that.

**Kernel PCA** is one option — apply kernel trick to PCA, map data into higher-dimensional space where linear PCA captures nonlinear structure. It works, but you must choose kernel — RBF usually — it scales poorly on large datasets, and newer methods mostly replaced it in practice.

## t-SNE: The Visualization Microscope

Say this upfront: **t-SNE is visualization tool.** Not feature engineering method. Not preprocessing step. Not input generator for downstream model. It makes pretty 2D pictures of high-dimensional data. That job it does extremely well. Anything else is mistake.

I still misread t-SNE plots sometimes. Years later, I still stare at gap between clusters and think "those groups are very different." t-SNE does not support that conclusion. Old habits stick.

### How It Works

Core idea has three steps. Each one matters.

**Step 1 — Build probability distribution in high-D.** For each data point, t-SNE computes probability that it would pick every other point as neighbor. Gaussian kernel sits on each point: nearby points get high probability, distant points get near-zero. Kernel width adapts per point so each point has roughly same number of effective neighbors, controlled by perplexity. Result is probability distribution over point pairs that encodes local neighborhood structure.

**Step 2 — Build similar distribution in 2D, but with different kernel.** Place points randomly in 2D. Compute pairwise similarities again, but use **Student's t-distribution** with one degree of freedom — same as Cauchy — instead of Gaussian. This is key innovation. This gives name t-SNE.

**Step 3 — Make distributions match.** Use gradient descent to minimize KL divergence between high-D distribution and low-D distribution. Points shuffle in 2D until neighborhood structure matches as closely as possible. Things close in high-D end up close in 2D.

### The Crowding Problem and Why Heavy Tails Fix It

This insight made t-SNE work where earlier methods like original SNE failed. Took me while to internalize.

In 100 dimensions, one point can have dozens of roughly equidistant neighbors. Hypersphere surface area is enormous — room for everyone. In 2D, maybe 6 equidistant neighbors fit around point before collisions start. Trying to preserve all high-D neighborhoods with Gaussian in 2D creates traffic jam — everything smushes into center. This is **crowding problem**.

Student's t-distribution has **heavier tails** than Gaussian. Points moderately far apart in high-D get pushed much farther apart in 2D embedding. This creates breathing room — clusters separate, local neighborhoods survive, blob collapse stops. Heavy tails add extra lanes to highway.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two kernels plotted against distance, both 1 at distance 0. The Gaussian drops to almost 0 by distance 3. The Student t with one degree of freedom, 1 over 1 plus d squared, is still 0.1 at distance 3, about nine times higher than the Gaussian."><title>Two kernels plotted against distance, both 1 at distance 0. The Gaussian drops to almost 0 by distance 3. The Student t with one degree of freedom, 1 over 1 plus d squared, is still 0.1 at distance 3, about nine times higher than the Gaussian.</title><desc>The t kernel keeps weight far out, so moderately far points can sit much farther apart in 2D without a big penalty.</desc>
<line class="ln" x1="56" y1="230" x2="452" y2="230"/>
<line class="ln" x1="56" y1="230" x2="56" y2="40"/>
<text class="s m" x="56" y="248" text-anchor="middle">0</text>
<text class="s m" x="134" y="248" text-anchor="middle">1</text>
<text class="s m" x="212" y="248" text-anchor="middle">2</text>
<text class="s m" x="290" y="248" text-anchor="middle">3</text>
<text class="s m" x="368" y="248" text-anchor="middle">4</text>
<text class="s m" x="446" y="248" text-anchor="middle">5</text>
<text class="s m" x="446" y="268" text-anchor="end">distance d</text>
<text class="s m" x="50" y="54" text-anchor="end">1</text>
<path class="ln dash" d="M56,50 L59.3,50.2 L62.6,50.6 L65.8,51.4 L69.1,52.5 L72.4,53.9 L75.7,55.6 L78.9,57.6 L82.2,59.9 L85.5,62.4 L88.8,65.2 L92.1,68.2 L95.3,71.5 L98.6,74.9 L101.9,78.6 L105.2,82.4 L108.4,86.4 L111.7,90.5 L115,94.8 L118.3,99.1 L121.5,103.5 L124.8,108 L128.1,112.6 L131.4,117.2 L134.7,121.7 L137.9,126.3 L141.2,130.9 L144.5,135.4 L147.8,139.9 L151,144.3 L154.3,148.7 L157.6,152.9 L160.9,157.1 L164.2,161.2 L167.4,165.1 L170.7,169 L174,172.7 L177.3,176.2 L180.5,179.7 L183.8,183 L187.1,186.2 L190.4,189.2 L193.6,192.1 L196.9,194.8 L200.2,197.4 L203.5,199.9 L206.8,202.2 L210,204.4 L213.3,206.4 L216.6,208.4 L219.9,210.2 L223.1,211.9 L226.4,213.5 L229.7,214.9 L233,216.3 L236.3,217.5 L239.5,218.7 L242.8,219.8 L246.1,220.8 L249.4,221.7 L252.6,222.5 L255.9,223.3 L259.2,224 L262.5,224.6 L265.7,225.2 L269,225.7 L272.3,226.2 L275.6,226.6 L278.9,227 L282.1,227.3 L285.4,227.6 L288.7,227.9 L292,228.1 L295.2,228.4 L298.5,228.6 L301.8,228.7 L305.1,228.9 L308.4,229 L311.6,229.2 L314.9,229.3 L318.2,229.4 L321.5,229.5 L324.7,229.5 L328,229.6 L331.3,229.6 L334.6,229.7 L337.8,229.7 L341.1,229.8 L344.4,229.8 L347.7,229.8 L351,229.9 L354.2,229.9 L357.5,229.9 L360.8,229.9 L364.1,229.9 L367.3,229.9 L370.6,229.9 L373.9,230 L377.2,230 L380.5,230 L383.7,230 L387,230 L390.3,230 L393.6,230 L396.8,230 L400.1,230 L403.4,230 L406.7,230 L409.9,230 L413.2,230 L416.5,230 L419.8,230 L423.1,230 L426.3,230 L429.6,230 L432.9,230 L436.2,230 L439.4,230 L442.7,230 L446,230"/>
<path class="la" d="M56,50 L59.3,50.3 L62.6,51.3 L65.8,52.8 L69.1,54.9 L72.4,57.6 L75.7,60.8 L78.9,64.3 L82.2,68.3 L85.5,72.5 L88.8,77 L92.1,81.7 L95.3,86.5 L98.6,91.4 L101.9,96.3 L105.2,101.2 L108.4,106 L111.7,110.8 L115,115.5 L118.3,120.1 L121.5,124.5 L124.8,128.8 L128.1,132.9 L131.4,136.9 L134.7,140.8 L137.9,144.4 L141.2,147.9 L144.5,151.3 L147.8,154.5 L151,157.6 L154.3,160.5 L157.6,163.2 L160.9,165.9 L164.2,168.4 L167.4,170.8 L170.7,173.1 L174,175.3 L177.3,177.3 L180.5,179.3 L183.8,181.2 L187.1,182.9 L190.4,184.6 L193.6,186.2 L196.9,187.8 L200.2,189.3 L203.5,190.7 L206.8,192 L210,193.3 L213.3,194.5 L216.6,195.6 L219.9,196.7 L223.1,197.8 L226.4,198.8 L229.7,199.8 L233,200.7 L236.3,201.6 L239.5,202.5 L242.8,203.3 L246.1,204.1 L249.4,204.8 L252.6,205.5 L255.9,206.2 L259.2,206.9 L262.5,207.5 L265.7,208.1 L269,208.7 L272.3,209.3 L275.6,209.8 L278.9,210.4 L282.1,210.9 L285.4,211.3 L288.7,211.8 L292,212.3 L295.2,212.7 L298.5,213.1 L301.8,213.5 L305.1,213.9 L308.4,214.3 L311.6,214.7 L314.9,215 L318.2,215.4 L321.5,215.7 L324.7,216 L328,216.3 L331.3,216.6 L334.6,216.9 L337.8,217.2 L341.1,217.5 L344.4,217.7 L347.7,218 L351,218.2 L354.2,218.5 L357.5,218.7 L360.8,218.9 L364.1,219.2 L367.3,219.4 L370.6,219.6 L373.9,219.8 L377.2,220 L380.5,220.2 L383.7,220.4 L387,220.5 L390.3,220.7 L393.6,220.9 L396.8,221 L400.1,221.2 L403.4,221.4 L406.7,221.5 L409.9,221.7 L413.2,221.8 L416.5,222 L419.8,222.1 L423.1,222.2 L426.3,222.4 L429.6,222.5 L432.9,222.6 L436.2,222.7 L439.4,222.8 L442.7,223 L446,223.1"/>
<line class="ln dash" x1="270" y1="56" x2="300" y2="56"/>
<text class="s m" x="308" y="60">Gaussian e^(−d²/2)</text>
<line class="la" x1="270" y1="80" x2="300" y2="80"/>
<text class="s ac" x="308" y="84">t: 1 / (1 + d²)</text>
<line class="lw" x1="290" y1="230" x2="290" y2="212"/>
<text class="s wa" x="298" y="166">d = 3: 0.1 vs 0.011</text>
<text class="s wa" x="298" y="184">heavy tail, ≈ 9×</text>
</svg>
<figcaption>The t kernel keeps weight far out, so moderately far points can sit much farther apart in 2D without a big penalty.</figcaption>
</figure>

### Perplexity: The One Knob That Matters

**Perplexity** (typical range: 5–50) roughly controls how many effective neighbors each point considers. Think soft version of k in k-nearest neighbors. Low perplexity (5–10) means tight local focus — fine-grained structure shows up, but clusters may split into fake subclusters. High perplexity (30–50) means broader context — clusters get chunkier and relative positions stabilize, but internal structure can disappear.

**Golden rule for t-SNE interpretation.** Run perplexity 5, 30, and 50. If cluster appears in all three, it is probably real. If it appears only at low perplexity, it may be artifact from algorithm splitting continuous group.

### The Gotchas — Read This Before Interpreting Any t-SNE Plot

**Cluster sizes are meaningless.** Algorithm can inflate or squash clusters freely. Big blob on screen may be tighter in original space than tiny blob beside it.

**Distances between clusters are meaningless.** Two well-separated groups may be nearly identical in high-D. Gap between them tells you nothing reliable.

**Only cluster existence and membership are trustworthy.** "These points group together" — yes. Believe that. "This cluster is far from that one" — no. Do not believe that.

**Never use t-SNE output as features for model.** Embedding is optimized for visual aesthetics, not predictive power. Axes have no stable meaning. Different random seeds give different layouts. Training classifier on t-SNE coordinates is like training on random art.

**Run it multiple times.** Even with PCA initialization, which helps a lot, results can vary. If structure changes a lot across runs, be skeptical.

```python
from sklearn.manifold import TSNE
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate='auto',   # sklearn auto-tunes since v1.2
    init='pca',             # much more stable than random init
    random_state=42,
    n_iter=1000
)
X_2d = tsne.fit_transform(X)

# Visualization code (uncomment with matplotlib):
# import matplotlib.pyplot as plt
# plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='tab10', s=5, alpha=0.7)
# plt.title('t-SNE of Digits Dataset')
# plt.xticks([]); plt.yticks([])  # axes are meaningless — don't label them
# plt.show()
print(f"t-SNE output shape: {X_2d.shape}")  # (1797, 2)
```

Barnes-Hut approximation reduces t-SNE complexity from O(n²) to O(n log n), so it works up to about 100,000 points. Beyond that, runtime hurts. For larger datasets, use UMAP.

## UMAP: The Modern Default

UMAP (Uniform Manifold Approximation and Projection) arrived in 2018 and quickly became default first choice. Faster than t-SNE. Preserves more global structure. Big one: you can use output as features for downstream models.

### How It Works

UMAP theory involves fuzzy simplicial sets and Riemannian geometry. Paper gets heavy. Practical algorithm is much cleaner:

**Step 1 — Build weighted k-nearest-neighbor graph in high-D.** For each point, find `n_neighbors` closest points. Assign edge weights from distance: closer means stronger. Normalize each point's distances by its local scale, so dense and sparse regions get fair treatment.

**Step 2 — Build similar graph in low-D.** Initialize points in 2D or target dimension with spectral embedding. Compute edge weights in low-D space.

**Step 3 — Optimize low-D layout so graphs match.** Minimize **cross-entropy** between high-D and low-D edge-weight distributions with stochastic gradient descent.

That cross-entropy objective is key difference from t-SNE. KL divergence, t-SNE's loss, penalizes things that should be close but are not — attractive forces. Cross-entropy also penalizes things that should be far apart but are not — repulsive forces. That is why UMAP preserves global structure better: it pushes apart points that do not belong together, preserving large-scale cluster relationships, not only local neighborhoods.

### The Two Knobs

`n_neighbors` (default 15): number of neighbors that define local structure. Small values (5–15) emphasize fine local detail — more cluster detail, sometimes more noise. Large values (50–200) capture broader topology — big picture of cluster relationships, less internal detail. Most important parameter.

`min_dist` (default 0.1): how tightly points can pack in embedding. Set 0.0 for dense, well-separated clusters with clear boundaries. Set 0.5 or higher if you want continuous structure inside clusters instead of hard edges.

```python
# pip install umap-learn
import umap
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)

# 2D visualization
reducer = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    metric='euclidean',
    random_state=42
)
X_2d = reducer.fit_transform(X)
print(f"UMAP 2D shape: {X_2d.shape}")

# Feature engineering (higher-D) — this is what t-SNE CAN'T do
reducer_feat = umap.UMAP(n_components=10, random_state=42)
X_features = reducer_feat.fit_transform(X)
print(f"UMAP 10D feature shape: {X_features.shape}")
# Feed X_features into any classifier — these are usable features

# Supervised mode — uses labels to guide the embedding
reducer_sup = umap.UMAP(n_components=2, random_state=42)
X_sup = reducer_sup.fit_transform(X, y=y)
print(f"Supervised UMAP shape: {X_sup.shape}")
# Class boundaries become much sharper — great for exploration
```

Supervised mode matters. Pass labels to `fit_transform`, and UMAP adjusts neighbor graph to favor same-class connections. Result: cleaner class boundaries, more interpretable structure. Not cheating. Using available information to draw better map.

### t-SNE vs UMAP — When to Use Which

| **Criterion** | **t-SNE** | **UMAP** |
|---|---|---|
| Speed | O(n log n) with Barnes-Hut; slow beyond 100k points | O(n) effective; handles millions |
| Global structure | Inter-cluster distances meaningless | Better preserved (not perfect, but more reliable) |
| Use output as features | No. Never. | Yes — higher-D embeddings are stable and useful |
| Determinism | Varies across runs, even with same seed | More stable with fixed random\_state |
| Supervised mode | No | Yes — pass y to fit\_transform |
| Theoretical basis | Probability matching (KL divergence) | Topological (cross-entropy on fuzzy simplicial sets) |
| Best for | Publication-quality 2D plots; second opinion on clusters | Almost everything: visualization, feature engineering, exploration |

Honest answer: use UMAP by default. Use t-SNE for second opinion on visualization, or when reviewer asks. Run both with multiple parameter settings before making biological, business, or scientific claims from plots.

## LDA: Supervised Dimensionality Reduction

Everything so far is unsupervised — PCA, t-SNE, UMAP ignore class labels. **Linear Discriminant Analysis** flips goal: use labels to find directions that best *separate* classes. Different goal. Different math. Sometimes much better results.

### Fisher's Criterion

Imagine two point clouds in 2D — class A and class B. You must project them onto one line in 1D so classes separate cleanly. Which line?

PCA chooses direction of maximum overall variance. That direction may have total class overlap — big spread, but all within-class spread. LDA does better: find direction where class **means** are far apart — high **between-class scatter**, S\_B — and points inside each class stay tight — low **within-class scatter**, S\_W.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Two long thin class clouds lying side by side. PCA picks the long direction, where the two classes overlap when projected. LDA picks the short direction across them, where the projected classes are fully separated."><title>Two long thin class clouds lying side by side. PCA picks the long direction, where the two classes overlap when projected. LDA picks the short direction across them, where the projected classes are fully separated.</title><desc>PCA keeps the direction with most spread, where classes overlap; LDA keeps the direction that splits the class means.</desc>
<defs><marker id="b0602h1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0602h2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Project two classes onto one line</text>
<ellipse class="bxa" cx="190" cy="100" rx="120" ry="18"/>
<ellipse class="bxo" cx="220" cy="148" rx="120" ry="18"/>
<text class="s ac" x="46" y="104" text-anchor="middle">A</text>
<text class="s ok" x="358" y="152" text-anchor="middle">B</text>
<line class="lw" x1="60" y1="210" x2="350" y2="210" marker-end="url(#b0602h1)"/>
<text class="s wa" x="20" y="214">PCA</text>
<rect class="bxa" x="70" y="224" width="240" height="10" rx="2"/>
<rect class="bxo" x="100" y="240" width="240" height="10" rx="2"/>
<text class="s wa" x="205" y="272" text-anchor="middle">projections overlap</text>
<line class="lo" x1="400" y1="60" x2="400" y2="190" marker-end="url(#b0602h2)"/>
<text class="s ok" x="400" y="50" text-anchor="middle">LDA</text>
<rect class="bxa" x="412" y="82" width="10" height="36" rx="2"/>
<rect class="bxo" x="412" y="130" width="10" height="36" rx="2"/>
<text class="s ac" x="430" y="104">A</text>
<text class="s ok" x="430" y="152">B</text>
<text class="s" x="20" y="302">LDA maximizes wᵀS_B w / wᵀS_W w:</text>
<text class="s m" x="20" y="320">means far apart, each class tight.</text>
</svg>
<figcaption>PCA keeps the direction with most spread, where classes overlap; LDA keeps the direction that splits the class means.</figcaption>
</figure>

Formally, LDA finds vector w that maximizes wᵀS\_Bw / wᵀS\_Ww. This is generalized eigenvalue problem. It yields at most **C − 1** components, where C is number of classes. Binary classification? One component. Ten digit classes? At most nine. Hard ceiling. Also LDA's strength: extreme compression. Also limitation.

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)

# 10 digit classes → maximum 9 LDA components
lda = LinearDiscriminantAnalysis(n_components=9)
X_lda = lda.fit_transform(X, y)
print(f"LDA shape: {X_lda.shape}")  # (1797, 9)

# These 9 dimensions are OPTIMIZED for separating the 10 digit classes.
# Compare: PCA needed ~28 components for 95% variance.
# LDA often outperforms PCA for classification despite having far fewer dimensions.
```

LDA assumes each class follows Gaussian distribution with equal covariance matrices. When that is roughly true — more often than you expect — LDA works very well. Nine dimensions versus 28 from PCA, and those nine target class boundaries instead of general variance. When assumptions fail badly — curved decision boundaries, wildly different class shapes — LDA underperforms.

**Name collision warning.** LDA in dimensionality reduction means Linear Discriminant Analysis (Fisher, 1936). LDA in NLP means Latent Dirichlet Allocation (Blei, 2003). Different algorithms. Same acronym. In this chapter, LDA always means Fisher's method. In topic modeling talk, LDA means Blei's.

## ICA: The Cocktail Party Solver

PCA finds uncorrelated directions. ICA finds **statistically independent** sources. Difference matters. Uncorrelated means zero covariance — no *linear* relationship. Independent means knowing one signal tells you nothing about others — not even nonlinear relationships. Independence is much stronger.

### The Cocktail Party Problem

Three people talk at party. Three microphones sit around room. Each records different mix of three voices: `mic1 = 0.7·Alice + 0.2·Bob + 0.1·Carol`. You have mixed recordings. You do not know mixing weights. Can you recover original voices?

ICA says yes, under one key assumption: original sources must be **non-Gaussian**. Why? Central Limit Theorem. Mix independent signals, mixture moves toward Gaussian. So most non-Gaussian direction in mixed data corresponds to recovered source. ICA finds directions that maximize **non-Gaussianity**, measured by kurtosis or negentropy, and those directions recover original independent signals. **FastICA** does this efficiently with fixed-point iteration.

```python
from sklearn.decomposition import FastICA
import numpy as np

# Simulate the cocktail party: 3 sources, 3 mixtures
np.random.seed(42)
t = np.linspace(0, 1, 1000)
s1 = np.sin(2 * np.pi * 5 * t)            # sine wave
s2 = np.sign(np.sin(2 * np.pi * 3 * t))   # square wave
s3 = np.random.laplace(size=1000)          # noise burst (non-Gaussian!)
S = np.c_[s1, s2, s3]

A = np.array([[1, 0.5, 0.3],
              [0.5, 1, 0.7],
              [0.3, 0.7, 1]])  # unknown mixing matrix
X = S @ A.T  # observed mixtures

# ICA recovers the sources (up to sign and permutation)
ica = FastICA(n_components=3, random_state=42)
S_recovered = ica.fit_transform(X)
print(f"Recovered sources shape: {S_recovered.shape}")  # (1000, 3)
# Columns of S_recovered ≈ original sources, possibly reordered and sign-flipped
```

ICA is specialist tool. Use it for EEG/MEG signal processing — separating brain signals from eye blinks and muscle artifacts — audio source separation, or financial factor discovery. Do not use it for general dimensionality reduction. It needs number of sources to equal number of observations, and sources must be non-Gaussian. If not, choose something else.

## NMF: Parts-Based Decomposition

Problem with PCA: components can have negative values. Decompose face image with PCA and first eigenvector may load positive on nose and negative on eyes. What is "negative eye"? Nothing intuitive. PCA components are holistic — global patterns of variation. Individual entries are hard to interpret.

**Non-negative Matrix Factorization** (NMF) adds one constraint: everything stays non-negative. Original data, basis vectors, coefficients — all ≥ 0. Small change. Big effect on what algorithm learns.

Instead of holistic eigenfaces mixing positive and negative regions, NMF discovers **parts**. On face images, components become eyes, noses, mouths, jawlines — recognizable pieces that add together to build face. On text data, word-frequency matrices, components become topics — word groups that co-occur because they describe same subject.

```python
from sklearn.decomposition import NMF
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
# Digits pixel values are already non-negative (0-16 grayscale)

nmf = NMF(n_components=15, random_state=42, max_iter=500)
W = nmf.fit_transform(X)     # (1797, 15) — coefficients per sample
H = nmf.components_           # (15, 64) — the 15 basis "parts"

print(f"Coefficients shape: {W.shape}")
print(f"Components shape: {H.shape}")
print(f"Reconstruction error: {nmf.reconstruction_err_:.2f}")

# Each row of H is a 8×8 "part" image
# Unlike PCA eigenvectors, these parts are all non-negative —
# you can visualize them as actual image patches
```

NMF is right tool when data is naturally non-negative — pixel intensities, word counts, chemical concentrations, user-item ratings — and you want components that are *interpretable by construction*. Show NMF component to domain expert and they usually recognize it. Show PCA eigenvector and get blank stare.

Topic modeling connection is direct. Apply NMF to term-document matrix, TF-IDF, and components become topics. Each topic is word distribution, non-negative. Each document is topic mixture, also non-negative. Simple. Effective. Good way to find themes in text corpus.

## Random Projections: The Brute Force Shortcut

Every method so far learns from data — PCA learns covariance structure, t-SNE learns neighborhood probabilities, UMAP learns nearest-neighbor graph. Learning costs time and compute. What if you have neither?

**Johnson-Lindenstrauss lemma** says something wild: project n points from high-D to O(log n / ε²) dimensions with *random* matrix, and all pairwise distances stay within factor (1 ± ε). No learning. No data dependence. Generate random matrix. Multiply. Done.

```python
from sklearn.random_projection import GaussianRandomProjection
from sklearn.datasets import load_digits
import numpy as np

X, y = load_digits(return_X_y=True)

# Project from 64D to ~25D using a random matrix
rp = GaussianRandomProjection(n_components=25, random_state=42)
X_rp = rp.fit_transform(X)
print(f"Random projection shape: {X_rp.shape}")  # (1797, 25)

# Check distance preservation
from sklearn.metrics import pairwise_distances
D_orig = pairwise_distances(X[:100])
D_proj = pairwise_distances(X_rp[:100])
ratios = D_proj / (D_orig + 1e-10)
print(f"Distance ratio — mean: {ratios[ratios > 0].mean():.3f}, "
      f"std: {ratios[ratios > 0].std():.3f}")
# Ratios should be close to 1.0 — distances are approximately preserved
```

Random projection is fastest dimensionality reduction possible. O(n·d·k) — one matrix multiply. No iteration. No convergence. No hyperparameters beyond target dimension. It does not find *best* projection — PCA does better for same number of components — but with million samples, ten thousand features, and seconds to spare, random projection gets you most of way at fraction of cost.

I think of it as "good enough" option. When speed matters more than optimality, or you need quick baseline before fancier method, random projection helps.

## Choosing a Method — The Decision Framework

Want formula? None. Better: decision table that matches what works in practice, then blunt meta-advice.

| **Your Goal** | **First Choice** | **Second Choice** | **Avoid** |
|---|---|---|---|
| Feature compression before a model | PCA (95% variance) | LDA (if you have labels) | t-SNE |
| 2D visualization | UMAP | t-SNE (second opinion) | PCA to 2D (usually loses too much) |
| Features from nonlinear structure | UMAP (10–50D) | Autoencoder | t-SNE (non-reproducible, axes meaningless) |
| Signal separation (EEG, audio) | ICA | NMF (for non-negative data) | PCA (finds uncorrelated, not independent) |
| Speed on massive data | Random projection | Randomized PCA | Kernel PCA, Isomap (don't scale) |
| Interpretable components | NMF (non-negative data) | Sparse PCA | t-SNE / UMAP (opaque embeddings) |
| Supervised, classification preprocessing | LDA | Supervised UMAP | Unsupervised methods (ignoring labels you have) |
| Topic discovery in text | NMF on TF-IDF | LDA (Blei's, in NLP sense) | PCA (negative loadings on words make no sense) |

Meta-advice matters more than table: **evaluate by downstream performance**. Dimensionality reduction is preprocessing step, not final answer. Run PCA → train model → measure metric. Run UMAP → train model → measure metric. Method that wins on metric you care about wins. Mathematical elegance does not matter if task does not improve.

I usually try 2–3 methods and compare. No formula tells you in advance which one will win on your data. Table gives starting point. Downstream metric gives answer.

One more thing: sometimes dimensionality reduction makes things worse. If features are already clean, fairly low-dimensional, and informative, compression only loses signal. Always compare against "no reduction" baseline. If baseline wins, let it win. No prize for fancier pipeline.

## Putting It All Together

```python
"""
Full workflow: compare PCA, LDA, UMAP, and no-reduction head-to-head.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

X, y = load_digits(return_X_y=True)

# --- Baseline: all 64 features ---
pipe_full = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', GradientBoostingClassifier(n_estimators=100, random_state=42))
])
score_full = cross_val_score(pipe_full, X, y, cv=5).mean()

# --- PCA: keep 95% variance ---
pipe_pca = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=0.95)),
    ('clf', GradientBoostingClassifier(n_estimators=100, random_state=42))
])
score_pca = cross_val_score(pipe_pca, X, y, cv=5).mean()
# --- LDA: max 9 components for 10 classes ---
pipe_lda = Pipeline([
    ('scaler', StandardScaler()),
    ('lda', LinearDiscriminantAnalysis(n_components=9)),
    ('clf', GradientBoostingClassifier(n_estimators=100, random_state=42))
])
score_lda = cross_val_score(pipe_lda, X, y, cv=5).mean()

print(f"Full features (64D): {score_full:.3f}")
print(f"PCA (~28D):          {score_pca:.3f}")
print(f"LDA (9D):            {score_lda:.3f}")
# LDA often wins — 9 dimensions PURPOSE-BUILT to separate digits
# vs. 28 PCA dimensions that maximize variance (not separation)
```

## Recall
1. What is distance concentration, and why does it break k-NN?
2. What are the four steps of PCA from scratch?
3. Why does real PCA use SVD on X instead of building XᵀX, and how do singular values relate to eigenvalues?
4. Why must you standardize before PCA and keep PCA inside a Pipeline?
5. Why does t-SNE use a Student's t-distribution in 2D, and what in a t-SNE plot can you trust?
6. What makes UMAP keep more global structure than t-SNE?
7. How many components can LDA give, and why?
8. When do you pick ICA, NMF, or random projection?

<details><summary>Answers</summary>

1. In high dimensions the spread of pairwise distances becomes tiny relative to the mean (roughly 1/√d), so every point is about the same distance from every other. "Nearest" neighbors are barely closer than strangers, so the k-NN vote becomes random.
2. Center the data, compute the covariance matrix, eigendecompose it, and project onto the top k eigenvectors.
3. Building XᵀX is costly for many features and can amplify floating-point error. SVD on X gives the same directions (rows of Vᵀ) with better numerics; λᵢ = σᵢ² / (n − 1).
4. PCA maximizes variance, so big-number features dominate unless scaled. Fitting PCA on all data before cross-validation leaks test statistics; a Pipeline fits it only on each training fold.
5. Its heavy tails push moderately far points much farther apart in 2D, which fixes the crowding problem. Only cluster existence and membership are trustworthy — not cluster sizes or distances between clusters.
6. Its cross-entropy loss penalizes both close points that end up apart (attraction) and far points that end up close (repulsion); t-SNE's KL divergence mainly has the attractive part.
7. At most C − 1 components for C classes, because it maximizes between-class scatter over within-class scatter (a generalized eigenvalue problem).
8. ICA for separating independent non-Gaussian sources (EEG, audio). NMF for naturally non-negative data when you want interpretable parts or topics. Random projection when speed matters more than the best projection (Johnson-Lindenstrauss keeps distances within 1 ± ε).

</details>

## Related on BackpropBytes
- [138 — Truncated SVD — Extracting Signal from Sparse Chaos](../topics/138-truncated-svd-extracting-signal-from-sparse-chaos.html)
- [047 — prereq: 03 Math › Linear Algebra](../topics/047-linear-algebra-prereq.html)
- [Linear algebra at scale](../learn/28-linear-algebra-at-scale.html)
- [131 — When Matrices Get Too Big](../topics/131-when-matrices-get-too-big.html)
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)
