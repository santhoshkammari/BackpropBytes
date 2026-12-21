# Evaluating clusters

**Part:** 04 Classical Machine Learning > Unsupervised & Representation Learning > Evaluating clusters
**Status:** done
**Started:** 2026-12-22
**Method:** primary papers and official docs -> note each claim -> cross-check against a second source -> keep only what both agree on

## What we are looking at

Clustering is the one major learning task with no test set. There is no `y_test` to compare
against, because the whole point of the exercise was that nobody labelled the data. As von
Luxburg puts it: "Model selection is a difficult problem in non-parametric clustering. The
obvious reason is that, as opposed to supervised classification, there is no ground truth
against which we could 'test' our clustering results." (von Luxburg, 2010,
[arXiv:1007.1075](https://arxiv.org/abs/1007.1075).)

Worse, "cluster" is not one thing. Kleinberg proved that no clustering function can satisfy
three innocuous-looking properties at once - scale invariance, richness (every partition is
possible for some input), and consistency (moving points closer within clusters and further
between them never worsens the result) - so every algorithm must give one of them up
(Kleinberg, 2002, [NIPS 15](https://www.cs.cornell.edu/home/kleinber/nips15.pdf)). If the
objective itself cannot be perfect, an evaluation score cannot be either.

So "evaluating clusters" is really a bundle of different questions, each with its own tools:

- **Is there structure at all?** (cluster tendency, null models)
- **Is this partition good geometry?** (internal indices)
- **Would I get it again?** (stability under resampling)
- **Does it match what I know?** (external indices against labels)
- **Does it help the thing I actually care about?** (downstream use, domain review)

The classical taxonomy in the literature is *internal*, *external* and *relative* validation
(Halkidi, Batistakis & Vazirgiannis, 2001,
[doi:10.1023/A:1012801612483](https://doi.org/10.1023/A:1012801612483)): internal uses only the
data and the partition, external compares to a reference partition, and relative compares
candidate partitions (for k, or across algorithms) to pick one.

## The single core idea

Every index is a proxy for the same sentence - *"points in a cluster are close to each other
and far from other clusters"* - and they disagree because each one weighs "close" and "far"
differently, and each assumes a different shape of cluster. That is why a single score can rank
a wrong clustering above a right one. The fix is not a better single score; it is to use several
indices with different biases, add stability, and check the result against the purpose.

Two corollaries matter more than any formula:

1. **A score you optimised is not evidence.** Sweeping k to maximise silhouette turns k into a
   parameter of the index, not a property of the data. The number is only evidence if it was
   computed on a partition you did not choose with that same number.
2. **Indices inherit the geometry of the algorithm that produced the partition.** Silhouette,
   Calinski-Harabasz and Davies-Bouldin all reward compact convex blobs, which is exactly what
   k-means produces - so they tend to prefer k-means, right or wrong
   (scikit-learn docs, [clustering](https://scikit-learn.org/stable/modules/clustering.html);
   Wikipedia, [Silhouette](https://en.wikipedia.org/wiki/Silhouette_(clustering))
   "specialized for ... convex-shaped" clusters).

## How do you know it worked?

A clustering result passes five gates, in this order. Stop at the first gate that says no.

<figure class="dg">
<svg viewBox="0 0 460 336" role="img" aria-label="Five gates of cluster evaluation in order: tendency, internal indices, stability, external indices, and real use. The external gate is optional and only applies when labels exist.">
<defs><marker id="e1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Five gates, in order</text>
<rect class="bxa" x="40" y="32" width="380" height="34" rx="6"/>
<text class="s" x="230" y="54" text-anchor="middle">1 Tendency: is there structure at all?</text>
<path class="ln" d="M230,66 V80" marker-end="url(#e1a)"/>
<rect class="bxa" x="40" y="86" width="380" height="34" rx="6"/>
<text class="s" x="230" y="108" text-anchor="middle">2 Internal: tight and separated for this k?</text>
<path class="ln" d="M230,120 V134" marker-end="url(#e1a)"/>
<rect class="bxa" x="40" y="140" width="380" height="34" rx="6"/>
<text class="s" x="230" y="162" text-anchor="middle">3 Stability: do the same clusters come back?</text>
<path class="ln" d="M230,174 V188" marker-end="url(#e1a)"/>
<rect class="bx dash" x="40" y="194" width="380" height="34" rx="6"/>
<text class="s m" x="230" y="216" text-anchor="middle">4 External: does it match known labels?</text>
<text class="s m" x="428" y="216" text-anchor="end">opt.</text>
<path class="ln" d="M230,228 V242" marker-end="url(#e1a)"/>
<rect class="bxo" x="40" y="248" width="380" height="34" rx="6"/>
<text class="s" x="230" y="270" text-anchor="middle">5 Use: does it help the downstream task?</text>
<text class="s m" x="20" y="306">Gates 1-3 and 5 need no labels. Gate 4 is a sanity check,</text>
<text class="s m" x="20" y="324">not a substitute: labels are not the same thing as clusters.</text>
</svg>
<figcaption>No labels: gates 1, 2, 3 and 5. With labels: add gate 4 to catch real mistakes.</figcaption>
</figure>

**Gate 1 - tendency.** Before scoring a partition, check that the data has structure to find.
The Hopkins statistic compares real nearest-neighbour distances to those of uniform random
points (values near 0.5 = no structure, near 1 = clustered; Wikipedia,
[Hopkins statistic](https://en.wikipedia.org/wiki/Hopkins_statistic)), and VAT draws a reordered
dissimilarity matrix whose dark blocks are candidate clusters; VAT costs O(n^2) and has fast
reimplementations (Avinash & Lachheb, 2025,
[Fast-VAT, arXiv:2507.15904](https://arxiv.org/abs/2507.15904); Luo & Papalexakis, 2025,
[ACTGNN, arXiv:2501.18112](https://arxiv.org/abs/2501.18112)). On uniform noise every
index still returns a number - that is the trap the tendency check exists to catch.

**Gate 2 - internal.** Run several indices that disagree in principle (silhouette,
Calinski-Harabasz, Davies-Bouldin, gap, DBCV) over the same candidate partitions. Look for a
k that most of them agree on, and for indices that keep climbing with no agreement.

**Gate 3 - stability.** Resample the data, re-cluster, and measure how well the clusters
recover. A partition that changes every run is not a finding, whatever its silhouette.

**Gate 4 - external.** If you have labels, compare with a chance-corrected index (ARI or AMI),
and sanity-check that the labels themselves look like clusters in the feature space.

**Gate 5 - use.** The only evaluation that cannot be gamed: does the clustering make the
downstream task (retrieval, segmentation, anomaly triage, a decision a human makes) better?

## Evaluation without ground truth

"No ground truth" does not mean "no answer". It means the answer must come from one of two
constructs instead of labels:

- **A null model.** Compare the observed structure with what the same index gives on data with
  no clusters. The gap statistic does exactly this ("The expected value is estimated by
  simulating null reference data of characteristics of the original data, but lacking any
  clusters in it", Wikipedia, [Determining the number of clusters](https://en.wikipedia.org/wiki/Determining_the_number_of_clusters_in_a_data_set)),
  and it can conclude that there is no good k at all - something an elbow can never say.
- **Resampling.** If the structure is real, it should survive a bootstrap sample, a random
  subset, a little jitter, or a random projection. If it evaporates, it was noise.

Two warnings from the theory. First, internal indices measure the geometry the algorithm was
optimising, so they are circular by construction: on two crescent moons DBSCAN can be right
while silhouette prefers a wrong k-means partition, because k-means makes tighter convex
blobs (this is the "metric bias trap" in the section's long read,
[Clustering](https://santhoshkammari.github.io/BackpropBytes/notes/clustering.html)). Second,
even stability is not a proof: von Luxburg's overview shows stability-based model selection
"can only lead to convincing results if the underlying distribution can be represented by
center-based clusters" (von Luxburg, 2010). For elongated or complicated shapes, k-means
cannot represent the data for any k, and stability inherits that failure.

## Internal evaluation metrics

All of them compress the same two quantities: **compactness** (how close points are inside a
cluster) and **separation** (how far clusters are from each other). They differ in how they
normalise, whether they take a worst case or an average, and whether they assume a centroid.

| Index | Direction | Range | Cost | Assumes |
|---|---|---|---|---|
| Silhouette | higher | [-1, 1] | O(n^2 d) | distance-based, convex-friendly |
| Calinski-Harabasz | higher | [0, inf) | O(n d k) | centroids, spherical |
| Davies-Bouldin | lower | [0, inf) | O(n d k + k^2 d) | centroids, spherical |
| Dunn | higher | [0, inf) | O(n^2) | distance-based, min/max |
| Gap statistic | larger gap | - | O(B n d k) | any k-means-like |
| DBCV | higher | [-1, 1] | O(n^2) approx | density, any shape |

### Silhouette score

Proposed by Rousseeuw (1987, [doi:10.1016/0377-0427(87)90125-7](https://doi.org/10.1016/0377-0427(87)90125-7)).
For point i in cluster C_i:

- `a(i)` = mean distance from i to the other points of its own cluster (cohesion);
- `b(i)` = minimum over other clusters of the mean distance from i to that cluster (separation
  to the nearest neighbour cluster);
- `s(i) = (b(i) - a(i)) / max(a(i), b(i))`, and `s(i) = 0` by convention for a singleton cluster,
  because `a(i)` is undefined there (Wikipedia, Silhouette).

The average over points is the silhouette score. `max(a, b)`, not the mean, is the denominator:
the score only cares about the *worse* of the two directions. Values near +1 mean the point is
much closer to its own cluster than to the next one, near 0 mean it sits on a boundary, and
negative means it would fit the neighbouring cluster better - a per-point diagnostic, not just
a number.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="One point i between its own cluster A and the nearest other cluster B. a is the mean distance to A, b the mean distance to B. With a equal to 1 and b equal to 4, s equals 0.75, which falls in the reasonable band of the minus one to plus one scale.">
<text class="h" x="20" y="22">Silhouette of one point i</text>
<circle class="fa" cx="70" cy="80" r="5"/>
<circle class="fa" cx="100" cy="64" r="5"/>
<circle class="fa" cx="92" cy="110" r="5"/>
<circle class="fa" cx="60" cy="112" r="5"/>
<circle class="fa" cx="120" cy="96" r="5"/>
<text class="s ac" x="88" y="152" text-anchor="middle">own cluster A</text>
<circle class="fm" cx="330" cy="76" r="5"/>
<circle class="fm" cx="360" cy="98" r="5"/>
<circle class="fm" cx="346" cy="124" r="5"/>
<circle class="fm" cx="380" cy="70" r="5"/>
<circle class="fm" cx="318" cy="112" r="5"/>
<text class="s m" x="350" y="146" text-anchor="middle">nearest other cluster B</text>
<rect class="bxa" x="142" y="88" width="12" height="12" rx="2"/>
<text class="s ac" x="148" y="118" text-anchor="middle">i</text>
<line class="la" x1="142" y1="94" x2="104" y2="98"/>
<line class="la" x1="142" y1="94" x2="94" y2="106"/>
<line class="la" x1="142" y1="94" x2="122" y2="98"/>
<text class="s ac" x="112" y="132" text-anchor="middle">a = 1</text>
<line class="ln dash" x1="154" y1="94" x2="316" y2="104"/>
<text class="s" x="240" y="88" text-anchor="middle">b = 4</text>
<text class="s" x="20" y="186">s = (b - a) / max(a, b) = (4 - 1) / 4 = 0.75</text>
<line class="ln" x1="40" y1="242" x2="440" y2="242"/>
<rect class="bxw" x="40" y="234" width="200" height="16"/>
<rect class="bx" x="240" y="234" width="50" height="16"/>
<rect class="bxa" x="290" y="234" width="60" height="16"/>
<rect class="bxo" x="350" y="234" width="90" height="16"/>
<text class="s m" x="40" y="268" text-anchor="middle">-1</text>
<text class="s m" x="240" y="268" text-anchor="middle">0</text>
<text class="s m" x="290" y="268" text-anchor="middle">.25</text>
<text class="s m" x="350" y="268" text-anchor="middle">.5</text>
<text class="s m" x="440" y="268" text-anchor="middle">1</text>
<text class="s wa" x="140" y="228" text-anchor="middle">no structure</text>
<text class="s" x="265" y="228" text-anchor="middle">weak</text>
<text class="s ac" x="320" y="228" text-anchor="middle">reasonable</text>
<text class="s ok" x="395" y="228" text-anchor="middle">strong</text>
<text class="s m" x="20" y="296">Below 0: the point is probably in the wrong cluster.</text>
<text class="s m" x="20" y="312">Bands: Kaufman and Rousseeuw (1990), via Wikipedia.</text>
</svg>
<figcaption>a and b are mean distances; the score is the relative improvement of the own cluster over the best alternative, on a fixed minus-one to plus-one scale.</figcaption>
</figure>

Reading the number: Kaufman & Rousseeuw (1990) roughly suggest 0.71-1.0 = strong structure,
0.51-0.70 = reasonable, 0.26-0.50 = weak (worth checking), and <= 0.25 = no substantial
structure - though the bands are rules of thumb, and high-dimensional distances make even a
correct clustering score low, because all distances become similar
(Wikipedia, Silhouette; see "High dimensions" below).

Cost: every point needs its mean distance to every cluster, so computing the full silhouette is
O(n^2) distances (O(n^2) memory if you materialise the matrix). For large n, score a random
subsample, or use the medoid variant, which replaces the mean distance by the distance to the
cluster medoid and costs O(n k) (Lenssen & Schubert, 2023,
[arXiv:2309.03751](https://arxiv.org/abs/2309.03751)).

Pitfalls: it is undefined for k = 1 (no b) and for k = n every cluster is a singleton, so
scikit-learn requires `2 <= n_labels <= n_samples - 1`; it inherits whatever metric you pass
(Euclidean by default, cosine for embeddings is usually better); and it is scale-dependent, so
standardise features first.

### Calinski-Harabasz index

The Variance Ratio Criterion (Caliński & Harabasz, 1974,
[doi:10.1080/03610927408827101](https://doi.org/10.1080/03610927408827101)) is an ANOVA F-ratio
for clusters:

```
CH = [ tr(B_k) / (k - 1) ] / [ tr(W_k) / (n - k) ]
```

where `W_k` is the within-cluster dispersion matrix and `B_k` the between-cluster one
(scikit-learn docs; Wikipedia, Calinski-Harabasz). The numerator grows when cluster centres are
far from the overall centre; the denominator shrinks when points hug their centroid. Higher is
better, with no upper bound - so the value is only meaningful when comparing partitions of the
same data with the same features.

The degrees of freedom are the point: without them the index would always grow with k. With
them, it behaves like an F statistic, and as k approaches n the denominator goes to zero, so it
blows up near k = n and is undefined for k = 1 or k = n. It is cheap - one pass over the points
per k - and Milligan & Cooper's comparison of procedures for choosing k found it the best
performer among the ones they tested (Milligan & Cooper, 1985,
[doi:10.1007/BF02294245](https://doi.org/10.1007/BF02294245); the fpc `cluster.stats` docs
summarise this as "optimal in Milligan and Cooper 1985"). Its bias is the centroid assumption:
it rewards spherical, equal-variance clumps.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Two clusters with centroids c1 and c2 and the overall mean c. Solid arrows from points to their centroid show within-cluster dispersion W. Dashed arrows from each centroid to the overall mean show between-cluster dispersion B.">
<text class="h" x="20" y="22">Same two numbers, every index</text>
<text class="s m" x="70" y="48" text-anchor="middle">cluster 1</text>
<text class="s m" x="350" y="48" text-anchor="middle">cluster 2</text>
<circle class="fa" cx="50" cy="90" r="5"/>
<circle class="fa" cx="80" cy="70" r="5"/>
<circle class="fa" cx="95" cy="105" r="5"/>
<circle class="fa" cx="60" cy="120" r="5"/>
<circle class="fa" cx="40" cy="110" r="5"/>
<rect class="bxa" x="64" y="92" width="10" height="10" rx="2"/>
<text class="s ac" x="69" y="136" text-anchor="middle">c1</text>
<circle class="fm" cx="330" cy="88" r="5"/>
<circle class="fm" cx="360" cy="70" r="5"/>
<circle class="fm" cx="375" cy="108" r="5"/>
<circle class="fm" cx="340" cy="120" r="5"/>
<circle class="fm" cx="320" cy="108" r="5"/>
<rect class="bxa" x="344" y="92" width="10" height="10" rx="2"/>
<text class="s ac" x="349" y="136" text-anchor="middle">c2</text>
<circle class="fo" cx="222" cy="96" r="5"/>
<text class="s ok" x="222" y="82" text-anchor="middle">c</text>
<line class="la" x1="69" y1="98" x2="88" y2="86"/>
<line class="la" x1="69" y1="98" x2="84" y2="108"/>
<line class="la" x1="69" y1="98" x2="55" y2="122"/>
<line class="la" x1="349" y1="98" x2="367" y2="86"/>
<line class="la" x1="349" y1="98" x2="344" y2="122"/>
<line class="la" x1="349" y1="98" x2="326" y2="110"/>
<line class="ln dash" x1="222" y1="96" x2="78" y2="96"/>
<line class="ln dash" x1="222" y1="96" x2="340" y2="96"/>
<text class="s ac" x="150" y="164" text-anchor="middle">W: inside (solid)</text>
<text class="s" x="290" y="164" text-anchor="middle">B: between (dashed)</text>
<text class="s" x="20" y="198">CH = [B / (k - 1)] / [W / (n - k)]   higher better</text>
<text class="s" x="20" y="220">DB = mean worst case (S_i + S_j) / M_ij   lower better</text>
<text class="s m" x="20" y="248">Both shrink W in the numerator or denominator,</text>
<text class="s m" x="20" y="266">so both reward tight, round, well-separated blobs.</text>
</svg>
<figcaption>Calinski-Harabasz is between over within, scaled by degrees of freedom; Davies-Bouldin is the average worst-case overlap of a cluster with its most similar neighbour.</figcaption>
</figure>

### Davies-Bouldin index

Davies & Bouldin (1979, [doi:10.1109/TPAMI.1979.4766909](https://doi.org/10.1109/TPAMI.1979.4766909))
define, for each cluster i, its scatter `S_i` (average distance of points to the centroid), and
for each pair the centroid distance `M_ij`. Then

```
R_ij = (S_i + S_j) / M_ij          # similarity of i and j
DB   = (1 / k) * sum_i max_{j != i} R_ij
```

Lower is better, zero is the floor (Wikipedia, Davies-Bouldin; scikit-learn docs). Taking the
maximum per cluster - the *worst* neighbour - is the interesting design choice: one badly
overlapping pair is enough to hurt, unlike silhouette which averages over points. It is fast
(centroid distances only), but it is even more centroid-bound than CH: it knows nothing except
means and spreads, so it cannot see a ring-shaped cluster as one cluster.

### Dunn index

Dunn (1974, [doi:10.1080/01969727408546059](https://doi.org/10.1080/01969727408546059)) takes
the ratio of the smallest inter-cluster distance to the largest intra-cluster diameter:

```
Dunn = min_{i != j} d(C_i, C_j) / max_l diam(C_l)
```

Higher is better, and the range is unbounded. It is the most conservative of the classics - one
noisy point can inflate a diameter and destroy the score - and it needs all pairwise distances,
so it is O(n^2) and only practical on modest data (Wikipedia, Dunn index).

### Gap statistic

Tibshirani, Walther & Hastie (2001,
[doi:10.1111/1467-9868.00293](https://doi.org/10.1111/1467-9868.00293)) compare the pooled
within-cluster dispersion `W_k` with its expectation under a null reference distribution:

```
Gap(k) = E*[log W_k] - log W_k
choose the smallest k with Gap(k) >= Gap(k+1) - s_{k+1}
s_k = sqrt(1 + 1/B) * sd(log W_k*)
```

The reference is usually uniform data over the bounding box of the data (optionally aligned
with its principal components), sampled B times and clustered the same way. The "smallest k
passing the inequality" rule is deliberately conservative: it prefers fewer clusters unless a
larger k is clearly better. It can also return k = 1 - "no clusters" - which no elbow can.

Caveats: the answer depends on the reference distribution being plausible (uniform is a strong
assumption), and the log is not sacred - Mohajer et al. show the inequality with `W_k` instead
of `log W_k` is satisfied whenever the log version is, but not vice versa, and the two can pick
different k on real data (Mohajer, Englmeier & Schmid, 2011,
[arXiv:1103.4767](https://arxiv.org/abs/1103.4767)).

### DBCV: an index for density-based clusters

Silhouette, CH and DB all assume a centroid. On arbitrary-shaped clusters (DBSCAN, HDBSCAN,
spectral) that assumption is the bug. Density-Based Clustering Validation (Moulavi, Jaskowiak,
Campello, Zimek & Sander, 2014,
[doi:10.1137/1.9781611973440.96](https://doi.org/10.1137/1.9781611973440.96)) scores a cluster
by comparing its internal density (the sparseness of its minimum spanning tree) with its
separation from other clusters (the sparsest edge between trees). The overall index is a
size-weighted average of per-cluster scores in [-1, 1], higher is better, and every cluster gets
its own score. The hdbscan implementation notes that its fast approximation is built on the
mutual-reachability MST and "may only be used to compare results across different choices of
hyper-parameters" rather than as an absolute measure
([hdbscan API](https://hdbscan.readthedocs.io/en/latest/api.html)).

### The elbow method, and why it is the weakest option

The elbow plots within-cluster SSE against k and looks for the bend. Schubert's short paper
makes the case against it: the plot "always looks similar, even on uniform data or when the
data contains a single normal distribution"; the axes have different units, so the angle is not
well-defined and changes with scaling; and the original proposal (Thorndike) already doubted it
(Schubert, 2023, [doi:10.1145/3606274.3606278](https://doi.org/10.1145/3606274.3606278),
[arXiv:2212.12189](https://arxiv.org/abs/2212.12189)). Later work formalises elbow detection
(angle, L-method, Kneedle), which removes some subjectivity but not the underlying assumption
that there is a bend to find (Herdiana et al., 2025,
[arXiv:2502.00851](https://arxiv.org/abs/2502.00851)).

The gap statistic is essentially the elbow's honest cousin: instead of eyeballing a bend, it
asks how far the curve is below what pure noise would produce.

### High dimensions and noise

- **Distance concentration.** In high dimensions, pairwise distances become similar - the
  relative contrast between nearest and farthest neighbours shrinks - so any index built on
  distances loses signal (Aggarwal, Hinneburg & Keim, 2001,
  [doi:10.1007/3-540-44503-X_27](https://doi.org/10.1007/3-540-44503-X_27); Wikipedia, Curse of
  dimensionality; Peng, Gui & Wu, 2024, [arXiv:2401.00422](https://arxiv.org/abs/2401.00422)).
  Practical fix: evaluate on a reduced space (PCA, or the embedding you actually use), and
  never compare indices across different dimensionalities.
- **Noise points.** DBSCAN/HDBSCAN label points -1. A -1 label is not a cluster: either drop
  noise before scoring (as the section's long read does:
  `mask = labels != -1`) or use an index that knows about noise (DBCV, or `cluster.stats(...,
  noisecluster = TRUE)` in R's fpc). Scoring noise as a cluster quietly inflates k and
  destroys silhouette.
- **Distance choice.** Scores are only as meaningful as the metric. For embeddings, cosine
  usually beats Euclidean; for mixed data, Gower. Whatever the metric, use the same one for
  clustering and evaluation.

## Stability-based selection

The idea: a real cluster comes back when you perturb the data; a noise cluster does not.
Resampling schemes used in the literature are subsampling without replacement, bootstrap,
adding noise or jitter, random projections in high dimensions, and model-based resampling
(von Luxburg, 2010, section 2). The stability-based method itself goes back to Ben-Hur,
Elisseeff & Guyon (2002,
[doi:10.1142/9789812799623_0002](https://doi.org/10.1142/9789812799623_0002)). For each run, cluster the resampled data, match each original
cluster to the most similar new cluster - Jaccard is the standard match for sets - and average
over runs.

Hennig's `clusterboot` implements exactly this for R's fpc, with bootstrap, subsetting,
jittering and noise replacement, and the following interpretation of the mean Jaccard
similarity ([clusterboot docs](https://rdrr.io/cran/fpc/man/clusterboot.html), following
Hennig 2007, [doi:10.1016/j.csda.2006.11.025](https://doi.org/10.1016/j.csda.2006.11.025)):

- **>= 0.85** highly stable cluster
- **>= 0.75** valid, stable cluster
- **0.6 - 0.75** a pattern in the data, but membership is doubtful
- **< 0.6** do not trust this cluster
- **<= 0.5** the cluster has dissolved (Hennig, 2008,
  [doi:10.1016/j.jmva.2007.07.002](https://doi.org/10.1016/j.jmva.2007.07.002))

<figure class="dg">
<svg viewBox="0 0 480 322" role="img" aria-label="Stability pipeline: the original data is resampled three ways (bootstrap, half subsample, jitter), each resample is clustered, each new cluster is matched to the original by Jaccard similarity, and the mean Jaccard decides whether the cluster is stable.">
<text class="h" x="20" y="22">Stability: does the cluster come back?</text>
<rect class="bx" x="20" y="40" width="120" height="32" rx="5"/>
<text class="s" x="80" y="60" text-anchor="middle">original data</text>
<rect class="bx" x="20" y="100" width="120" height="32" rx="5"/>
<text class="s" x="80" y="120" text-anchor="middle">bootstrap</text>
<rect class="bx" x="20" y="146" width="120" height="32" rx="5"/>
<text class="s" x="80" y="166" text-anchor="middle">half subsample</text>
<rect class="bx" x="20" y="192" width="120" height="32" rx="5"/>
<text class="s" x="80" y="212" text-anchor="middle">jitter / noise</text>
<line class="ln" d="M80,72 V96"/>
<line class="ln" d="M80,132 V142"/>
<line class="ln" d="M80,178 V188"/>
<rect class="bxa" x="200" y="100" width="120" height="80" rx="5"/>
<text class="s" x="260" y="130" text-anchor="middle">re-cluster</text>
<text class="s" x="260" y="150" text-anchor="middle">each resample</text>
<path class="ln" d="M140,116 H194" marker-end="url(#s2a)"/>
<path class="ln" d="M140,162 H194" marker-end="url(#s2a)"/>
<path class="ln" d="M140,208 H194" marker-end="url(#s2a)"/>
<defs><marker id="s2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M320,140 H368" marker-end="url(#s2a)"/>
<rect class="bxo" x="370" y="112" width="94" height="56" rx="5"/>
<text class="s" x="417" y="136" text-anchor="middle">match by</text>
<text class="s" x="417" y="154" text-anchor="middle">Jaccard</text>
<line class="ln" x1="30" y1="252" x2="450" y2="252"/>
<rect class="bxw" x="30" y="246" width="96" height="12"/>
<rect class="bx" x="126" y="246" width="60" height="12"/>
<rect class="bxa" x="186" y="246" width="60" height="12"/>
<rect class="bxo" x="246" y="246" width="80" height="12"/>
<text class="s m" x="30" y="276" text-anchor="middle">0</text>
<text class="s m" x="126" y="276" text-anchor="middle">0.5</text>
<text class="s m" x="186" y="276" text-anchor="middle">0.6</text>
<text class="s m" x="246" y="276" text-anchor="middle">0.75</text>
<text class="s m" x="326" y="276" text-anchor="middle">0.85</text>
<text class="s wa" x="70" y="300" text-anchor="middle">dissolved</text>
<text class="s" x="148" y="300" text-anchor="middle">untrusted</text>
<text class="s ac" x="224" y="300" text-anchor="middle">pattern</text>
<text class="s ok" x="290" y="300" text-anchor="middle">valid</text>
</svg>
<figcaption>Mean Jaccard over resamples: above 0.75 the cluster is stable, 0.6 to 0.75 is a pattern with doubtful membership, below 0.6 do not trust it.</figcaption>
</figure>

Two extensions matter in practice. **Clusterwise** scores tell you *which* clusters are real,
which is more useful than one global number when you suspect two of five clusters are noise.
**Consensus clustering** (Monti et al., 2003,
[doi:10.1023/A:1023949509487](https://doi.org/10.1023/A:1023949509487)) goes further: cluster
many resamples, build a co-association matrix (`P(i, j)` = fraction of runs where i and j share
a cluster), and cluster that matrix - the consensus partition is the one the data agrees with
itself about.

And a caveat from theory: stability is a *necessary* check, not a sufficient one. von Luxburg
(2010) shows it can work for k-means when the data really is center-based, but it "breaks down"
for elongated or complicated shapes, because the algorithm cannot represent them at any k. So
stability answers "would I get this again?", not "is this the truth?" - always pair it with an
index that fits the shape you expect, or with DBCV.

## External evaluation with labels

When a reference partition exists (benchmark labels, expert annotations, a known taxonomy),
the question becomes: how much does my partition agree with it? Label names are arbitrary, so
every usable index must be invariant to renaming clusters (a permutation of the labels).

Build the contingency table `n_ij` = number of points in true class i and cluster j. Everything
else is arithmetic on that table.

| Measure | Idea | Range | Chance-corrected |
|---|---|---|---|
| Rand index (RI) | fraction of pairs the two partitions agree on | [0, 1] | no |
| Adjusted Rand (ARI) | RI rescaled to 0 at chance | ~[-0.5, 1] | yes |
| Mutual information (MI) | information shared by the two labellings | [0, min(H)] | no |
| NMI | MI / a mean of the two entropies | [0, 1] | no |
| AMI | NMI with expected MI removed | <= 1 | yes |
| V-measure | harmonic mean of homogeneity and completeness | [0, 1] | no |
| Fowlkes-Mallows | geometric mean of pair precision and recall | [0, 1] | no |
| Purity | fraction of points in their cluster's majority class | [0, 1] | no |

**Rand index and ARI.** `RI = (a + b) / C(n, 2)` where a counts pairs together in both partitions
and b counts pairs apart in both (Wikipedia, Rand index). RI is ~1 for any two partitions with
many clusters, even random ones - most pairs are "apart in both". ARI fixes that:
`ARI = (RI - E[RI]) / (max RI - E[RI])`, so 0 is chance level, 1 is identical, and it can go
negative (scikit-learn documents the range as [-0.5, 1]). Hubert & Arabie (1985,
[doi:10.1007/BF01908075](https://doi.org/10.1007/BF01908075)) is the reference.

**MI, NMI, AMI.** `MI(U, V) = sum_ij p_ij log(p_ij / (p_i p_j))`. NMI divides by a generalised
mean of the entropies - arithmetic, geometric, max or min - and the choice changes the ranking
(Vinh, Epps & Bailey, 2010,
[JMLR 11:2837](https://jmlr.org/papers/v11/vinh10a.html)). MI and NMI grow with the number of
clusters, so Vinh et al. propose AMI, which subtracts the expected MI under a permutation model
and divides by the same normaliser minus that expectation. If you compare clusterings with
different k, use AMI, not NMI.

**Homogeneity, completeness, V-measure.** Homogeneity asks whether each cluster contains only
one class; completeness asks whether each class is in one cluster. Formally
`h = 1 - H(C|K)/H(C)` and `c = 1 - H(K|C)/H(K)`; V-measure is their harmonic mean
(Rosenberg & Hirschberg, 2007, [ACL D07-1043](https://aclanthology.org/D07-1043/)). They are
useful separately: a too-large k is usually homogeneous but incomplete, a too-small k the
reverse. scikit-learn notes that V-measure is exactly NMI with arithmetic averaging, and that
it is not adjusted for chance.

**Fowlkes-Mallows** is the geometric mean of pairwise precision and recall,
`TP / sqrt((TP + FP)(TP + FN))` (Fowlkes & Mallows, 1983,
[doi:10.1080/01621459.1983.10478008](https://doi.org/10.1080/01621459.1983.10478008)).

**Purity** is the intuitive one - each cluster takes its majority class - and the most
dangerous: it "doesn't penalize having many clusters", and a purity of 1 is always achievable by
making each point its own cluster (Wikipedia, Cluster analysis). Never use it to choose k.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A contingency table with true classes A and B as rows and clusters 1 and 2 as columns. Cell n11 counts points in both A and cluster 1. Row sums a1 and a2, column sums b1 and b2, and total n. ARI and NMI are functions of these counts only.">
<text class="h" x="20" y="22">External indices see only these counts</text>
<rect class="bx" x="150" y="40" width="90" height="34"/>
<rect class="bx" x="240" y="40" width="90" height="34"/>
<rect class="bx" x="330" y="40" width="70" height="34"/>
<text class="s m" x="195" y="62" text-anchor="middle">cluster 1</text>
<text class="s m" x="285" y="62" text-anchor="middle">cluster 2</text>
<text class="s m" x="365" y="62" text-anchor="middle">row sum</text>
<rect class="bx" x="70" y="74" width="80" height="34"/>
<text class="s m" x="110" y="96" text-anchor="middle">true A</text>
<rect class="bxa" x="150" y="74" width="90" height="34"/>
<rect class="bxa" x="240" y="74" width="90" height="34"/>
<rect class="bx" x="330" y="74" width="70" height="34"/>
<text class="s mono" x="195" y="96" text-anchor="middle">n11</text>
<text class="s mono" x="285" y="96" text-anchor="middle">n12</text>
<text class="s mono" x="365" y="96" text-anchor="middle">a1</text>
<rect class="bx" x="70" y="108" width="80" height="34"/>
<text class="s m" x="110" y="130" text-anchor="middle">true B</text>
<rect class="bxa" x="150" y="108" width="90" height="34"/>
<rect class="bxa" x="240" y="108" width="90" height="34"/>
<rect class="bx" x="330" y="108" width="70" height="34"/>
<text class="s mono" x="195" y="130" text-anchor="middle">n21</text>
<text class="s mono" x="285" y="130" text-anchor="middle">n22</text>
<text class="s mono" x="365" y="130" text-anchor="middle">a2</text>
<rect class="bx" x="70" y="142" width="80" height="34"/>
<text class="s m" x="110" y="164" text-anchor="middle">col sum</text>
<rect class="bx" x="150" y="142" width="90" height="34"/>
<rect class="bx" x="240" y="142" width="90" height="34"/>
<rect class="bxo" x="330" y="142" width="70" height="34"/>
<text class="s mono" x="195" y="164" text-anchor="middle">b1</text>
<text class="s mono" x="285" y="164" text-anchor="middle">b2</text>
<text class="s mono" x="365" y="164" text-anchor="middle">n</text>
<text class="s" x="20" y="210">ARI = (RI - E[RI]) / (max RI - E[RI])</text>
<text class="s" x="20" y="232">NMI = MI(U, V) / mean[H(U), H(V)]</text>
<text class="s m" x="20" y="256">Rename the clusters: the table just permutes its columns.</text>
</svg>
<figcaption>Every external index is a function of the contingency table, which is why they are all invariant to renaming clusters.</figcaption>
</figure>

**The ground-truth trap.** External indices are only as good as the labels. Two recent lines
of work matter here:

- **Class labels are not clusters.** Benchmarks assume the "cluster-label matching" (CLM)
  assumption - each class is one clearly separated cluster - which often fails, so external
  validation of a clustering benchmark can be meaningless even with a perfect index
  (Jeon et al., 2022, [arXiv:2209.10042](https://arxiv.org/abs/2209.10042)).
- **External indices have their own biases.** Some (Rand) are monotonically biased toward
  more clusters, others (Jaccard) toward fewer, purely from their functional form
  (Lei et al., 2016, [arXiv:1606.05596](https://arxiv.org/abs/1606.05596)).

A third option is variation of information, `VI = H(U|V) + H(V|U)`: it is a true metric
(triangle inequality), it needs no normalisation, and it is not chance-corrected
(Meilă, 2007, [doi:10.1016/j.jmva.2006.11.013](https://doi.org/10.1016/j.jmva.2006.11.013)).

So use external indices as a sanity check, not as the judge: if ARI is high and the internal
indices say the clusters are bad, one of your two notions of "cluster" is wrong, and that
disagreement is the finding.

## Putting it together

A practical recipe that fits on a card:

1. **Fix the representation first.** Scale features, choose the metric, and decide whether you
   evaluate in the original space or an embedding. Every index inherits this choice.
2. **Check tendency** (Hopkins, VAT, or the gap statistic) before trusting any k.
3. **Sweep candidates** (k, algorithms, parameters) and log *all* indices with their direction,
   never just the winner.
4. **Pick by consensus**, not by the maximum of one curve: k where silhouette peaks, CH peaks,
   DB bottoms, and gap picks.
5. **Stress-test with resampling**: clusterwise Jaccard; drop clusters below 0.6.
6. **If labels exist**, report ARI and AMI (never raw NMI across different k), plus V-measure
   split into homogeneity and completeness.
7. **Inspect**: a scatter of the clusters, the silhouette per cluster, and the worst points.
8. **Validate downstream**: the metric that matters is the task's, not the index's.

## Common traps

- Maximising one index over k and calling the argmax "the number of clusters".
- Comparing index values across different datasets, feature scalings or dimensionalities.
- Using NMI or purity to compare clusterings with different numbers of clusters.
- Feeding noise points (-1) to silhouette as if they were a cluster.
- Judging density-based clusters with centroid-based indices (or vice versa).
- Trusting a high external score when the labels do not form clusters.
- Reporting one run of a randomised algorithm: fix the seed, or report the spread over runs.
- Forgetting that a high score on the data you tuned on is not evidence about new data.

## Recall

1. Why is there no single "correct" clustering score?
2. What are a, b and s in the silhouette, and what does s < 0 tell you?
3. Which index can tell you "there is no good k", and how?
4. What does a clusterboot Jaccard of 0.55 mean?
5. Why can NMI mislead when comparing clusterings with different k, and what fixes it?
6. Why is purity a bad criterion for choosing k?
7. When do you reach for DBCV instead of silhouette?
8. Why does stability not prove that the clusters are real?

<details><summary>Answers</summary>

1. "Cluster" has no universal definition (Kleinberg's impossibility theorem), and every index measures one geometric aspect, so each can prefer a different partition.
2. a = mean distance to the own cluster, b = mean distance to the nearest other cluster, s = (b - a)/max(a, b). Negative means the point is closer to another cluster on average - it is probably misassigned.
3. The gap statistic: it compares the within-cluster dispersion to a null reference distribution and picks the smallest k that clears the noise floor, so k = 1 is allowed.
4. The cluster is below 0.6: it may be a pattern, but do not trust it - the membership is not reproducible.
5. NMI grows with the number of clusters even for random labellings; use AMI (expected MI removed) or ARI instead.
6. Purity always rises when you split more, and reaches 1 with one point per cluster.
7. When clusters are density-based or non-convex (DBSCAN/HDBSCAN/spectral), where centroid-based indices systematically misjudge them.
8. Resampling shows the answer is reproducible, not that it is true: on non-center-based data k-means cannot represent the truth at any k (von Luxburg 2010), so stability only checks self-consistency of the algorithm.

</details>

## References

Primary sources and official docs:

- Rousseeuw (1987), *Silhouettes: a graphical aid to the interpretation and validation of cluster analysis*, J. Comput. Appl. Math. 20:53-65. [doi:10.1016/0377-0427(87)90125-7](https://doi.org/10.1016/0377-0427(87)90125-7)
- Kleinberg (2002), *An Impossibility Theorem for Clustering*, NIPS 15. [PDF](https://www.cs.cornell.edu/home/kleinber/nips15.pdf)
- Halkidi, Batistakis & Vazirgiannis (2001), *On Clustering Validation Techniques*, J. Intell. Inf. Syst. 17:107-145. [doi:10.1023/A:1012801612483](https://doi.org/10.1023/A:1012801612483)
- von Luxburg (2010), *Clustering Stability: An Overview*, Found. Trends ML 2(3):235-274. [arXiv:1007.1075](https://arxiv.org/abs/1007.1075)
- Caliński & Harabasz (1974), *A Dendrite Method for Cluster Analysis*, Comm. Stat. 3:1-27. [doi:10.1080/03610927408827101](https://doi.org/10.1080/03610927408827101)
- Davies & Bouldin (1979), *A Cluster Separation Measure*, IEEE TPAMI 1(2):224-227. [doi:10.1109/TPAMI.1979.4766909](https://doi.org/10.1109/TPAMI.1979.4766909)
- Dunn (1974), *Well-Separated Clusters and Optimal Fuzzy Partitions*, J. Cybernetics 4(1):95-104. [doi:10.1080/01969727408546059](https://doi.org/10.1080/01969727408546059)
- Tibshirani, Walther & Hastie (2001), *Estimating the number of clusters in a data set via the gap statistic*, JRSS-B 63:411-423. [doi:10.1111/1467-9868.00293](https://doi.org/10.1111/1467-9868.00293)
- Mohajer, Englmeier & Schmid (2011), *A comparison of Gap statistic definitions with and without logarithm function*. [arXiv:1103.4767](https://arxiv.org/abs/1103.4767)
- Hennig (2007), *Cluster-wise assessment of cluster stability*, Comput. Stat. Data Anal. 52:258-271. [doi:10.1016/j.csda.2006.11.025](https://doi.org/10.1016/j.csda.2006.11.025)
- Hennig (2008), *Dissolution point and isolation robustness*, J. Multivariate Anal. 99:1154-1176. [doi:10.1016/j.jmva.2007.07.002](https://doi.org/10.1016/j.jmva.2007.07.002)
- Ben-Hur, Elisseeff & Guyon (2002), *A stability based method for discovering structure in clustered data*, Pacific Symposium on Biocomputing. [doi:10.1142/9789812799623_0002](https://doi.org/10.1142/9789812799623_0002)
- Ben-David, von Luxburg & Pál (2006), *A Sober Look at Clustering Stability*, COLT. [doi:10.1007/11776420_4](https://doi.org/10.1007/11776420_4)
- Monti, Tamayo, Mesirov & Golub (2003), *Consensus Clustering*, Machine Learning 52:91-118. [doi:10.1023/A:1023949509487](https://doi.org/10.1023/A:1023949509487)
- Hubert & Arabie (1985), *Comparing partitions*, J. Classification 2:193-218. [doi:10.1007/BF01908075](https://doi.org/10.1007/BF01908075)
- Vinh, Epps & Bailey (2010), *Information Theoretic Measures for Clusterings Comparison*, JMLR 11:2837-2854. [PDF](https://jmlr.org/papers/v11/vinh10a/vinh10a.pdf)
- Rosenberg & Hirschberg (2007), *V-Measure*, EMNLP-CoNLL. [PDF](https://aclanthology.org/D07-1043.pdf)
- Fowlkes & Mallows (1983), *A Method for Comparing Two Hierarchical Clusterings*, JASA 78:553-569. [doi:10.1080/01621459.1983.10478008](https://doi.org/10.1080/01621459.1983.10478008)
- Moulavi, Jaskowiak, Campello, Zimek & Sander (2014), *Density-Based Clustering Validation*, SIAM SDM. [doi:10.1137/1.9781611973440.96](https://doi.org/10.1137/1.9781611973440.96)
- Milligan & Cooper (1985), *An examination of procedures for determining the number of clusters in a data set*, Psychometrika 50:159-179. [doi:10.1007/BF02294245](https://doi.org/10.1007/BF02294245)
- Kaufman & Rousseeuw (1990), *Finding Groups in Data*, Wiley. [doi:10.1002/9780470316801](https://doi.org/10.1002/9780470316801)
- Meilă (2007), *Comparing clusterings - an information based distance*, J. Multivariate Anal. 98:873-895. [doi:10.1016/j.jmva.2006.11.013](https://doi.org/10.1016/j.jmva.2006.11.013)
- Aggarwal, Hinneburg & Keim (2001), *On the Surprising Behavior of Distance Metrics in High Dimensional Space*, ICDT. [doi:10.1007/3-540-44503-X_27](https://doi.org/10.1007/3-540-44503-X_27)
- Schubert (2023), *Stop using the elbow criterion for k-means*, SIGKDD Explorations 25(1). [doi:10.1145/3606274.3606278](https://doi.org/10.1145/3606274.3606278)
- Lenssen & Schubert (2023), *Medoid Silhouette clustering with automatic cluster number selection*. [arXiv:2309.03751](https://arxiv.org/abs/2309.03751)
- Lei, Bezdek, Romano, Vinh, Chan & Bailey (2016), *Ground Truth Bias in External Cluster Validity Indices*. [arXiv:1606.05596](https://arxiv.org/abs/1606.05596)
- Jeon et al. (2022), *Sanity Check for External Clustering Validation Benchmarks using Internal Validation*. [arXiv:2209.10042](https://arxiv.org/abs/2209.10042)
- Herdiana, Kamal, Triyani, Estri & Renny (2025), *A More Precise Elbow Method for Optimum K-means Clustering*. [arXiv:2502.00851](https://arxiv.org/abs/2502.00851)
- Peng, Gui & Wu (2024), *Interpreting the Curse of Dimensionality from Distance Concentration and Manifold Effect*. [arXiv:2401.00422](https://arxiv.org/abs/2401.00422)
- Avinash & Lachheb (2025), *Fast-VAT*. [arXiv:2507.15904](https://arxiv.org/abs/2507.15904)
- Luo & Papalexakis (2025), *ACTGNN: Assessment of Clustering Tendency with Synthetically-Trained Graph Neural Networks*. [arXiv:2501.18112](https://arxiv.org/abs/2501.18112)
- scikit-learn user guide, *2.3. Clustering* and *2.3.11. Clustering performance evaluation*. [scikit-learn.org](https://scikit-learn.org/stable/modules/clustering.html)
- R fpc package, `clusterboot` and `cluster.stats`. [rdrr.io/cran/fpc](https://rdrr.io/cran/fpc/man/clusterboot.html)
- hdbscan documentation, API (validity_index). [hdbscan.readthedocs.io](https://hdbscan.readthedocs.io/en/latest/api.html)
