# Hierarchical, spectral & other clusterers

K-means answers one question: which k blobs? It needs k up front, it assumes convex cells, and it returns a single flat answer. The clusterers in this note answer different questions. Hierarchical clustering builds a whole tree of answers at once, so you can look at 2 groups, 5 groups, or 20 without rerunning anything. Spectral clustering changes the space first, so clusters that are not convex become easy. The rest (BIRCH, mean shift, affinity propagation, k-medoids) each fix a different weakness: scale, shape, k, or outliers.

## 1. The merge tree

Agglomerative ("bottom-up") clustering starts with n clusters, one per point, and repeatedly merges the two closest clusters until one cluster is left. That is n-1 merges, and the record of them is a binary tree called a **dendrogram**.

- leaves = the n points (or the individual samples)
- each internal node = one merge, at a height equal to the distance between the two clusters when they merged
- the root = all points

The merge order is greedy: at each step only the locally closest pair is taken. It never undoes a merge. This is what makes the algorithm simple, and also what makes early mistakes permanent - a bad merge low in the tree can never be split again.

Naive cost is O(n^3): at each of n rounds, scan all O(n^2) pairs. But after a merge you do not need to recompute distances from scratch. If the distance between a new cluster and every other cluster can be written as a formula over the old distances, one merge costs O(n) updates and the whole run costs O(n^2). The formula is the **Lance-Williams** recurrence (Lance & Williams, 1967). For most linkages (single, complete, average, weighted, Ward) a clever merge order called the **nearest-neighbor chain** gives O(n^2) time as well (Müllner, 2011). Memory is always O(n^2) because you keep the pairwise distance matrix.

The other direction is **divisive** ("top-down"): start with everything and split. DIANA (Kaufman & Rousseeuw) repeatedly splits the cluster with the largest diameter, using a heuristic based on the most dissimilar point. Splitting is harder than merging because the number of possible splits is exponential, so divisive methods are heuristic. **Bisecting k-means** is the practical version: recursively run 2-means and keep the split with the lowest within-cluster sum of squares. It is fast and scales well when k is large, which is why document-clustering pipelines use it.

## 2. Linkage criteria

"Distance between two clusters" is ambiguous once a cluster has more than one point. Each linkage picks a different pair of points to measure:

| linkage | distance between C_i, C_j | shape it likes | catch |
|---|---|---|---|
| single | min over pairs | long, chain-like | chaining |
| complete | max over pairs | compact, equal-size | breaks elongated groups |
| average (UPGMA) | mean over all pairs | middle ground | no strong guarantee |
| weighted (WPGMA) | mean of the two merge distances | middle ground | ignores cluster sizes |
| centroid | distance between centroids | round, can vary size | inversions |
| median | distance between medians | round | inversions |
| Ward | increase in WCSS | compact, k-means-like | needs Euclidean |

All of them fit one recurrence:

```
d(Ci∪Cj, Ck) = αi·d(Ci,Ck) + αj·d(Cj,Ck) + β·d(Ci,Cj) + γ·|d(Ci,Ck) − d(Cj,Ck)|
```

with a different (αi, αj, β, γ) per linkage. Single uses α=1/2, β=0, γ=−1/2, which is exactly the minimum. Complete uses γ=+1/2, the maximum. Average uses α = ni/(ni+nj), β=γ=0. Ward uses αi = (ni+nk)/(ni+nj+nk), αj = (nj+nk)/(ni+nj+nk), β = −nk/(ni+nj+nk), γ=0.

### Single linkage and chaining

Single linkage merges clusters whose *closest* points are close. One noisy point between two real groups is enough to glue them, and after that the merged cluster's nearest neighbor is even closer to something else - a chain reaction. That is the **chaining effect**: on a density gradient you get one long sausage instead of separate groups. It is also why single linkage is good at finding connected structures (river networks, filaments, contours) and bad at finding compact ones.

The useful identity: the single-linkage merge sequence is exactly the edges of the Euclidean **minimum spanning tree**, taken in increasing order (Kruskal's algorithm). So the dendrogram at height h is the connected components of the graph that keeps MST edges shorter than h. **SLINK** (Sibson, 1973) computes single linkage in O(n^2) time and O(n) space - no distance matrix stored. Complete linkage has the analogous **CLINK** algorithm (Defays, 1977), also O(n^2) time and O(n) space.

### Ward's variance

Ward's method (Ward, 1963) does not measure a distance between points. It measures how much a merge increases the total within-cluster sum of squares (WCSS, the same objective k-means minimizes):

```
ΔWCSS(A, B) = (|A|·|B| / (|A|+|B|)) · ||μA − μB||²
```

So Ward prefers merging clusters that are close *and* small, because the penalty grows with both distance and size. It tends to produce compact, roughly equal-sized clusters, and the cut tree looks a lot like a k-means solution without having to choose k first. The catch: the formula is only the WCSS increase when the distance is **squared Euclidean**. With non-Euclidean data (a correlation matrix, a Jaccard distance) Ward still runs, but its objective no longer means anything. In R's `hclust`, `ward.D` takes distances as they are (and does not implement the 1963 criterion correctly), while `ward.D2` squares them first and is the true Ward (Murtagh & Legendre, 2014).

### Centroid, median, and inversions

The centroid method measures the distance between cluster centroids; the median method uses the midpoint of the two merged centroids instead of the size-weighted mean. Both can produce **inversions**: a merge at a lower height than an earlier one. The dendrogram then crosses itself and can no longer be read as nested groups at increasing distance. This is a known defect, not a bug in your code - R's `hclust` documents it for `centroid` and `median`. Ward, average, complete and single are monotone.

## 3. Reading the dendrogram

- **Height** on the y-axis is the merge distance. A long vertical bar means a big jump - a real boundary. Short bars mean fine structure.
- **Cutting** the tree with a horizontal line gives a flat clustering: the number of vertical lines crossed is the number of clusters. Slide it up for fewer, bigger clusters.
- SciPy's `fcluster` supports several cut rules: `distance` (cut at height t), `maxclust` (cut to get at most t clusters), `inconsistent` (default; uses the inconsistency coefficient), `monocrit`, and `maxclust_monocrit`.
- The **cophenetic distance** between two points is the height at which they first end up in the same cluster. It turns the tree into a distance matrix, and the **cophenetic correlation coefficient** is the Pearson correlation between that matrix and the original distances - a single number for "how faithfully does this tree represent the data". `scipy.cluster.hierarchy.cophenet` returns both.
- The **inconsistency coefficient** of a merge compares its height to the mean and standard deviation of the heights in the d levels below it: `(h − mean) / std`. A large value marks a jump, so a cut there is natural.
- **Leaf order** is arbitrary in a dendrogram. Optimal leaf ordering reorders siblings to maximize the sum of adjacent similarities, which makes the tree much easier to read.
- Colors in SciPy's `dendrogram` are cut at `color_threshold`, by default `0.7 * max(Z[:, 2])`.

## 4. Spectral clustering

Spectral clustering treats the data as a graph and looks at its connectivity instead of its coordinates. The steps:

1. Build an affinity matrix W: an RBF kernel `W_ij = exp(−||xi − xj||² / 2σ²)`, a k-nearest-neighbor graph, or an ε-ball graph.
2. Form the degree matrix D (diagonal, `D_ii = Σ_j W_ij`) and a graph Laplacian.
3. Take the k smallest (or largest, depending on the version) eigenvectors.
4. Put each point's k eigenvector values in a row, then run k-means on those rows.

There are three Laplacians, and they correspond to three different cut objectives:

| Laplacian | definition | relaxed objective |
|---|---|---|
| unnormalized | L = D − W | ratio cut |
| symmetric normalized | L_sym = I − D^(−1/2) W D^(−1/2) | normalized cut (Ncut) |
| random walk | L_rw = I − D^(−1) W | Ncut, row-normalized form |

The key fact: L is positive semi-definite and has eigenvalue 0 with multiplicity equal to the number of connected components of the graph. Its smallest eigenvectors are the smoothest functions on the graph - nearly constant inside a well-connected component and different between components. That is why the embedding separates non-convex clusters: two concentric rings have almost no edges between them, so the two rings land in different regions of the eigenvector space even though they occupy the same x-y space.

Shi & Malik (2000) introduced the normalized cut criterion and the eigenvector solution that became the standard; Ng, Jordan & Weiss (2001) added the step of row-normalizing the eigenvector matrix to unit length before k-means, which is the version in most libraries. Von Luxburg (2007) is the tutorial that connects the graph-cut view, the random-walk view, and the perturbation theory.

Practical points:

- **Choosing k**: the **eigengap heuristic** - pick k where the difference between consecutive eigenvalues is largest. It works well when clusters are well separated and is a heuristic otherwise.
- **σ matters**: one global σ fails when clusters have different densities. Local scaling (Zelnik-Manor & Perona) uses a per-point σ from the distance to its 7th neighbor, which is what `SpectralClustering(affinity='nearest_neighbors')` approximates.
- **Cost**: dense W is O(n^2) memory and the eigendecomposition is O(n^3). Sparse W plus a partial eigendecomposition (LOBPCG or ARPACK) is much cheaper, and the Nyström approximation is used for large n. Above ~10^4 points, spectral clustering is usually the wrong tool - HDBSCAN or a hierarchical method is often better.
- **Which eigenvectors**: for L_sym use the k *smallest* eigenvalues, then row-normalize. For the random-walk Laplacian the same vectors are involved but the normalization differs. Mixing up the two is the most common bug.

## 5. Other clusterers worth knowing

- **BIRCH** (Zhang, Ramakrishnan & Livny, 1996): summarize each subcluster by a clustering feature `CF = (N, LS, SS)` - count, linear sum, squared sum. Insert points into a height-balanced CF-tree with branching factor B and threshold T in one pass over the data. Then cluster the leaf entries (often with k-means or hierarchical clustering). It is near-linear in n and handles large datasets, but it is order-dependent and assumes roughly spherical subclusters. scikit-learn's version is limited (one phase, centroids only).
- **Mean shift**: for each point, repeatedly move to the mean of the points in a window of radius (or kernel bandwidth) h until it climbs to a density mode, then assign points to the nearest mode. It finds arbitrary-shaped modes and needs no k, but it is O(n^2) per iteration naively, and the bandwidth controls everything. Not scalable to millions of points.
- **Affinity propagation** (Frey & Dueck, 2007): message passing between points - "responsibility" (how much point i wants k as its exemplar) and "availability" (how much k is available to i). It picks exemplars itself, so no k, but it runs in O(N^2 T) time and O(N^2) memory, and the preference parameter controls how many exemplars emerge. Good for small-to-medium problems such as choosing medoids for a set of documents.
- **k-medoids / PAM**: like k-means, but each cluster is represented by an actual data point (a medoid), which makes it robust to outliers and usable with any distance matrix. Classic PAM is O(k(n−k)^2) per iteration; CLARA and CLARANS sample to scale.
- **HDBSCAN**: a hierarchical density method - mutual reachability graph, minimum spanning tree, condensed tree, stability-based cluster selection. It is covered in its own topic; the point here is that it is a hierarchical algorithm under the hood, and that dendrogram logic (cut where stability is high) is exactly what it uses.

## 6. Choosing one

- k unknown and nested structure matters → hierarchical (Ward first, average for non-Euclidean, single for filaments).
- non-convex shapes, n ≤ ~10^4 → spectral.
- arbitrary shapes and varying density → HDBSCAN.
- huge n, one pass → BIRCH, or mini-batch k-means if blobs are fine.
- any distance matrix, outliers present → k-medoids / PAM.
- k small, no centroids needed, exemplars wanted → affinity propagation.

## Sources

- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *JASA*.
- Lance, G. N. & Williams, W. T. (1967). A general theory of classificatory sorting strategies. *The Computer Journal*.
- Sibson, R. (1973). SLINK: an optimally efficient algorithm for the single-link cluster method. *The Computer Journal*.
- Defays, D. (1977). An efficient algorithm for a complete link method. *The Computer Journal*.
- Zhang, T., Ramakrishnan, R. & Livny, M. (1996). BIRCH: an efficient data clustering method for very large databases. *SIGMOD*.
- Shi, J. & Malik, J. (2000). Normalized cuts and image segmentation. *IEEE TPAMI*.
- Ng, A., Jordan, M. & Weiss, Y. (2001). On spectral clustering: analysis and an algorithm. *NeurIPS*.
- Frey, B. & Dueck, D. (2007). Clustering by passing messages between data points. *Science*.
- Von Luxburg, U. (2007). A tutorial on spectral clustering. *Statistics and Computing*.
- Müllner, D. (2011). Modern hierarchical, agglomerative clustering algorithms. arXiv:1109.2378.
- Murtagh, F. & Legendre, P. (2014). Ward's hierarchical agglomerative clustering method: which algorithms implement Ward's criterion? *Journal of Classification*.
- SciPy docs: `scipy.cluster.hierarchy.linkage`, `fcluster`, `dendrogram`, `cophenet`.
- scikit-learn user guide: Clustering (hierarchical, spectral, BIRCH, mean shift, affinity propagation).
