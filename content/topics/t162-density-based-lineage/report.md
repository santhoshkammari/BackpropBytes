# 162 — Density-based lineage (DBSCAN → OPTICS → HDBSCAN)

**Part:** 04 Classical Machine Learning
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

K-Means and Gaussian mixtures define a cluster through a prototype: a center, or a component with a mean and covariance. Both prefer convex blobs and both need `k` up front. Density-based clustering replaces the prototype with the local density of the data: a cluster is a connected region of high density, separated from other high-density regions by low-density space. That single change buys arbitrary shapes, explicit noise, and no `k`.

The lineage is three papers and one idea, refined:

- **DBSCAN** (Ester, Kriegel, Sander, Xu, 1996) turns a density threshold into a flat clustering.
- **OPTICS** (Ankerst, Breunig, Kriegel, Sander, 1999) stops committing to one threshold: it orders the points so the whole density profile is visible at once.
- **HDBSCAN** (Campello, Moulavi, Sander, 2013) turns that profile into a hierarchy and selects the clusters that persist longest.

This report works through the definitions, the algorithms, the implementation details, parameter selection, and when each member of the family wins.

## Why density: what centroids cannot do

- **K-Means** minimizes the within-cluster sum of squares. The optimal partition is a set of Voronoi cells around the means, so every cluster is convex. Two interleaved moons or a ring around a blob are impossible to represent, no matter how long you run it.
- **Gaussian mixtures** are more flexible (each component has its own covariance) but still use a fixed number of ellipsoidal components, still need `k`, and still prefer blobs.
- **Single-linkage hierarchical clustering** can follow arbitrary shapes, but it chains through any thin bridge of points and still needs a cut height.
- **The density view** defines a cluster as a connected component of a level set `{x : f(x) ≥ λ}` of the unknown density `f`. As `λ` decreases, components appear, merge and grow: that merge history is the *cluster tree*. DBSCAN is one level of the tree; OPTICS orders the tree; HDBSCAN builds the tree and picks stable subtrees.

This is a non-parametric definition. There is no shape assumption, no `k`, and "noise" is a first-class label: points that never reach the density threshold.

## Density as the clustering criterion

The DBSCAN paper gives the vocabulary that the whole lineage reuses. Let `D` be the data, `eps` a radius, and `MinPts` a count.

- **eps-neighborhood:** `N_eps(p) = {q ∈ D : dist(p, q) ≤ eps}`. The point itself is included.
- **Core point:** `|N_eps(p)| ≥ MinPts`. The point sits in a dense region.
- **Border point:** not core, but inside the eps-neighborhood of some core point. On the edge of a crowd.
- **Noise point:** neither core nor border.
- **Directly density-reachable:** `q` is directly density-reachable from `p` if `p` is core and `q ∈ N_eps(p)`.
- **Density-reachable:** the transitive closure of direct reachability.
- **Density-connected:** `p` and `q` are density-connected if some point `o` exists from which both are density-reachable.
- **Cluster:** a non-empty subset `C` of `D` that is maximal with respect to density-connectedness. **Noise:** a point not in any cluster.

The key asymmetry: direct reachability is symmetric between two core points, but not from a core point to a border point. The border point is reachable from the core, not the other way around. Density-reachability inherits that asymmetry; density-connectedness is symmetric because both ends go through a common core `o`. That is why a cluster is defined by *connectedness*, not by reachability.

A useful lemma: if `p` is a core point, the set of points density-reachable from `p` is a cluster (with the border points being the ambiguous part). DBSCAN therefore only has to start from core points and expand.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One eps radius and three roles with minPts equal to five. The core point has five points inside its dashed circle, including four neighbors and a border point. The border point is inside the core's circle but has only four points in its own circle. The noise point is alone in its circle far away.">
<text class="h" x="20" y="22">One radius, three roles (minPts = 5)</text>
<circle class="ln dash" cx="120" cy="120" r="55"/>
<circle class="lw dash" cx="165" cy="140" r="55"/>
<circle class="gr dash" cx="330" cy="200" r="55"/>
<circle class="fa" cx="120" cy="120" r="5"/>
<circle class="fm" cx="90" cy="95" r="4"/>
<circle class="fm" cx="150" cy="95" r="4"/>
<circle class="fm" cx="85" cy="145" r="4"/>
<circle class="fm" cx="140" cy="160" r="4"/>
<circle class="fw" cx="165" cy="140" r="5"/>
<circle class="fm" cx="330" cy="200" r="4"/>
<text class="s m" x="20" y="235">core: at least minPts points in its eps</text>
<text class="s wa" x="20" y="255">border: inside a core's eps, too few of its own</text>
<text class="s m" x="20" y="275">noise: neither</text>
</svg>
<figcaption>Core is dense on its own; border borrows a core's density; noise has neither. The point itself counts toward minPts.</figcaption>
</figure>

## The DBSCAN algorithm

The original paper's query-based version, in modern notation:

```
DBSCAN(D, eps, MinPts):
    C = 0
    for each unvisited point P in D:
        mark P visited
        N = rangeQuery(P, eps)
        if |N| < MinPts:
            label P as noise          # may still become a border later
        else:
            C = C + 1
            expandCluster(P, N, C, eps, MinPts)

expandCluster(P, N, C, eps, MinPts):
    add P to cluster C
    for each Q in N:                  # N is the seed set, and it grows
        if Q is unvisited:
            mark Q visited
            N' = rangeQuery(Q, eps)
            if |N'| >= MinPts:
                N = N ∪ N'           # Q is core: its neighbors join the frontier
        if Q is not yet member of any cluster:
            add Q to cluster C       # core or border
```

What the pseudocode hides:

- **The seed set is a queue.** A point enters once, is processed once, and core points keep extending the frontier. Border points join but never extend.
- **Noise is provisional.** A point labelled noise can later be reached by a core point and relabelled as a border point. That is why the label is often stored as "unvisited / noise / cluster" rather than a single `-1`.
- **The result depends on order only at the border.** Core points and noise points get the same labels under any processing order. A border point that lies within eps of two clusters goes to whichever cluster reaches it first. DBSCAN\* (Campello et al., 2013) removes the ambiguity by treating border points as noise; HDBSCAN is built on DBSCAN\*.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A border point between two clusters. The left core and the right core are both within eps of the border point, so both can claim it. DBSCAN gives it to whichever seed set expands first. A noise point below is reached by nobody.">
<text class="h" x="20" y="22">A border point has two possible owners</text>
<circle class="bxa" cx="110" cy="120" r="26"/>
<circle class="bxa" cx="370" cy="120" r="26"/>
<circle class="bxw" cx="240" cy="120" r="16"/>
<text class="s mono ac" x="110" y="125" text-anchor="middle">core</text>
<text class="s mono ac" x="370" y="125" text-anchor="middle">core</text>
<text class="s mono wa" x="240" y="125" text-anchor="middle">?</text>
<path class="la" d="M136,120 H222" marker-end="url(#t162r2a)"/>
<path class="la" d="M344,120 H258" marker-end="url(#t162r2a)"/>
<defs><marker id="t162r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="fm" cx="240" cy="215" r="5"/>
<text class="s m" x="240" y="240" text-anchor="middle">noise: reached by nobody</text>
<text class="s m" x="240" y="170" text-anchor="middle">first claim wins</text>
</svg>
<figcaption>Both cores are within eps of the border point, so its label depends on visit order. Core and noise labels do not.</figcaption>
</figure>

## DBSCAN implementation notes

- **scikit-learn:** `DBSCAN(eps=0.5, min_samples=5, metric='euclidean', algorithm='auto')`. `min_samples` includes the point itself, matching the paper's `MinPts`. `algorithm` picks `ball_tree`, `kd_tree` or `brute`; `leaf_size` and `n_jobs` affect speed. `labels_` uses `-1` for noise; `core_sample_indices_` and `components_` expose the core points.
- **No `predict`.** DBSCAN is transductive: it labels the training points and nothing else. For a new point you must rerun it, assign to the nearest core point, or move to HDBSCAN's `approximate_predict`.
- **R:** `dbscan::dbscan(x, eps, minPts = 5, borderPoints = TRUE)`. Setting `borderPoints = FALSE` gives DBSCAN\*, the deterministic variant. The package also ships `kNNdistplot` for the eps heuristic.
- **ELKI:** the reference implementation for scalability, with `DBSCAN`, `GeneralizedDBSCAN`, parallel variants and spatial indexes. Its algorithm index is a good map of the whole family.
- **Complexity:** `n` range queries. Without an index each query is `O(n)`, so `O(n²)`. With a spatial index the average is `O(n log n)`, but the worst case stays `O(n²)` when the index degenerates (high dimension, skewed data).
- **Memory:** the original algorithm is `O(n)` beyond the data. scikit-learn bulk-computes all neighbourhood queries, which raises memory to `O(n·d)` where `d` is the average number of neighbours.

A minimal correct implementation, useful for checking your understanding of the seed set:

```python
def dbscan(X, eps, min_pts):
    nbrs = [[q for q in range(len(X)) if dist(X[p], X[q]) <= eps]
            for p in range(len(X))]
    labels = [None] * len(X)          # None = unvisited
    cluster = 0
    for p in range(len(X)):
        if labels[p] is not None:
            continue
        if len(nbrs[p]) < min_pts:
            labels[p] = -1           # noise for now
            continue
        labels[p] = cluster
        seeds = list(nbrs[p])
        while seeds:
            q = seeds.pop()
            if labels[q] == -1:      # was noise: border of this cluster
                labels[q] = cluster
            elif labels[q] is None:  # unvisited: assign and maybe expand
                labels[q] = cluster
                if len(nbrs[q]) >= min_pts:
                    seeds.extend(nbrs[q])
        cluster += 1
    return labels
```

## Parameter selection

### eps

- **k-distance plot.** For each point, take the distance to its `k`-th nearest neighbour, sort descending, and plot. The knee is a good `eps`. Because the point itself counts, `k = MinPts - 1`.
- **The original heuristic.** For 2-D data the paper used `MinPts = 4` and read `eps` off the 4-distance plot: the knee separates noise from the clusters.
- **Too small:** clusters fragment and most points become noise. **Too large:** everything merges into one cluster.
- **It is a radius in feature units.** Two features with different scales make `eps` mean different things per axis; standardize first unless the units are genuinely comparable.
- **The knee is a heuristic.** There may be no knee, several knees, or a smooth curve. Validate against domain knowledge or stability, not the plot alone.

### MinPts

- **Lower bound:** `MinPts ≥ dim + 1`. Below that, a core point is impossible in general position.
- **Common defaults:** `2·dim` is the rule of thumb from Sander et al.; the original paper used 4 for 2-D; many libraries default to 5.
- **Effect:** larger `MinPts` means fewer, more robust clusters and more noise. Smaller means more clusters and more sensitivity to noise. In HDBSCAN the same parameter doubles as the smoothing of the density estimate.
- **Duplicates:** repeated points are core at almost any `MinPts`, so ties and order effects become visible.

### Distance and dimension

- Choose the metric that matches the meaning of "near" (Euclidean, cosine, Manhattan). Tree-based indexes only support some metrics; for the rest use a precomputed distance matrix.
- **High dimensions kill density.** Distances concentrate: the ratio between nearest and farthest neighbour approaches 1, so an eps-ball contains either almost everything or almost nothing. Reduce dimension first (PCA, UMAP), weight features, or use a method that adapts to density (HDBSCAN) rather than a fixed radius.

## Strengths and weaknesses of DBSCAN

**Strengths**

- Finds arbitrary-shaped clusters and explicitly labels noise.
- No `k`, one pass, easy to explain and implement.
- Core-point and noise labels are deterministic.
- Works with any distance metric (given a precomputed matrix).

**Weaknesses**

- **One global `eps`.** It cannot see two clusters of very different densities at once: the radius that finds the sparse one merges the dense one, and the radius that separates the dense one calls the sparse one noise. This is the reason OPTICS and HDBSCAN exist.
- **Parameter sensitivity.** The result changes sharply with `eps`, and there is no principled, assumption-free way to choose it.
- **Border ambiguity.** Order-dependent labels for points on the edge.
- **Chaining.** A thin bridge of core points merges two clusters; the single-linkage effect is still there.
- **High dimensions.** Density is hard to estimate, and indexes stop helping.
- **No hierarchy, no membership scores.** Just a flat partition and a noise label.

## OPTICS: order the points, expose every eps at once

OPTICS (Ordering Points To Identify the Clustering Structure) starts from the observation that DBSCAN at one `eps` is one horizontal cut of an unknown density profile. Running DBSCAN for every `eps` would be wasteful and you would still have to choose. OPTICS instead produces an ordering that is consistent with all `eps` values simultaneously.

Two new quantities:

- **Core distance** `core(p)`: the smallest radius such that `p` has `MinPts` points within it (∞ if `p` never becomes core).
- **Reachability distance** `reach(q ← p) = max(core(p), dist(p, q))`. The distance is never smaller than the core distance of the point we expand from, so dense clusters produce small reachability values and sparse gaps produce large ones.

```
OPTICS(D, MinPts, max_eps = inf):
    for each unvisited point P:
        mark P visited
        output P with reachability inf
        if P is core:
            update a priority queue with reachability from P
    while the queue is not empty:
        Q = point with the smallest reachability
        output Q with that reachability
        if Q is core:
            for each unvisited neighbour R within max_eps:
                update R's key to min(old, reach(R <- Q))
```

The output is an ordering of the points plus a reachability value for each. Plot reachability against processing order and you get the **reachability plot**: valleys are clusters, peaks are boundaries between clusters or noise, and the depth of a valley says how dense that cluster is.

- **`eps` becomes optional.** In the original algorithm it is only the maximum radius considered; `max_eps = ∞` in scikit-learn means "consider everything". A finite `max_eps` speeds things up but can hide sparse clusters.
- **Extraction 1: `extractDBSCAN(eps)`.** Cut the plot at `eps`; contiguous runs below the line are clusters. This is essentially DBSCAN, and the ordering guarantees each cluster is contiguous.
- **Extraction 2: the ξ method.** Find steep upward and downward areas of the plot; a cluster is a valley between a steep down and a steep up, with `ξ` controlling how steep is steep. This is how OPTICS extracts clusters of different densities without an `eps`.
- **Complexity:** `O(n²)` naive, `O(n log n)` with a spatial index, `O(n)` memory beyond the data and index.

OPTICS is best used as a diagnostic: plot the reachability, see how many density levels exist, then decide whether a flat method (DBSCAN), a hierarchical one (HDBSCAN), or a ξ extraction is appropriate.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Reachability plot. The x axis is processing order, the y axis is reachability distance. Three valleys of different depth are separated by peaks. A low eps line cuts only the deepest valleys; a higher eps line includes the middle one.">
<text class="h" x="20" y="22">Reachability plot: valleys are clusters</text>
<path class="ln" d="M50,250 H450"/>
<path class="ln" d="M50,250 V60"/>
<text class="s m" x="250" y="278" text-anchor="middle">processing order →</text>
<text class="s m" x="28" y="160" text-anchor="middle" transform="rotate(-90 28 160)">reachability →</text>
<rect class="bxa" x="55" y="240" width="12" height="10"/>
<rect class="bxa" x="70" y="236" width="12" height="14"/>
<rect class="bxa" x="85" y="238" width="12" height="12"/>
<rect class="bxa" x="100" y="234" width="12" height="16"/>
<rect class="bxa" x="115" y="239" width="12" height="11"/>
<rect class="bxa" x="130" y="237" width="12" height="13"/>
<rect class="bxw" x="145" y="160" width="12" height="90"/>
<rect class="bxw" x="160" y="130" width="12" height="120"/>
<rect class="bxa" x="175" y="210" width="12" height="40"/>
<rect class="bxa" x="190" y="205" width="12" height="45"/>
<rect class="bxa" x="205" y="212" width="12" height="38"/>
<rect class="bxa" x="220" y="208" width="12" height="42"/>
<rect class="bxa" x="235" y="206" width="12" height="44"/>
<rect class="bxa" x="250" y="211" width="12" height="39"/>
<rect class="bxa" x="265" y="209" width="12" height="41"/>
<rect class="bxw" x="280" y="120" width="12" height="130"/>
<rect class="bxw" x="295" y="100" width="12" height="150"/>
<rect class="bxw" x="310" y="110" width="12" height="140"/>
<rect class="bxo" x="325" y="242" width="12" height="8"/>
<rect class="bxo" x="340" y="238" width="12" height="12"/>
<rect class="bxo" x="355" y="241" width="12" height="9"/>
<rect class="bxo" x="370" y="239" width="12" height="11"/>
<rect class="bxo" x="385" y="240" width="12" height="10"/>
<path class="lw dash" d="M50,230 H450"/>
<path class="ln dash" d="M50,200 H450"/>
<text class="s wa" x="455" y="226" text-anchor="end">eps small</text>
<text class="s m" x="455" y="196" text-anchor="end">eps large</text>
<text class="s m" x="90" y="70" text-anchor="middle">dense</text>
<text class="s m" x="235" y="80" text-anchor="middle">less dense</text>
<text class="s m" x="360" y="70" text-anchor="middle">dense again</text>
</svg>
<figcaption>A small eps finds only the deep valleys; a larger eps also finds the middle cluster. The plot holds every eps at once.</figcaption>
</figure>

## HDBSCAN: hierarchy plus stability

HDBSCAN\* (Hierarchical DBSCAN) is, in one sentence, **DBSCAN\* for every eps, followed by automatic extraction of the most stable clusters**. Campello, Moulavi and Sander presented it in 2013; the ACM TKDD version with visualization and outlier detection followed in 2015.

### How it works

1. **Core distance.** `d_core(p)` is the distance to the `k`-th nearest neighbour, `k = MinPts` (the point itself counts).
2. **Mutual reachability distance.** `d_mreach(a, b) = max(d_core(a), d_core(b), d(a, b))`. In sparse regions the core distances inflate the distance; in dense regions the plain distance dominates. Single linkage on this distance behaves like a density hierarchy.
3. **Minimum spanning tree.** Build the MST of the complete mutual-reachability graph (Prim, or Borůvka with space trees).
4. **Hierarchy.** Sort the MST edges by decreasing weight and cut them one at a time: this is exactly a single-linkage dendrogram over the mutual-reachability distance.
5. **Condense.** Walk the dendrogram with a `min_cluster_size`: a split only counts if both children are at least that size; otherwise the small child "falls out" as noise. Each point records `λ = 1/distance` at which it leaves its cluster.
6. **Select.** For each candidate cluster, `stability = Σ_points (λ_exit(point) − λ_birth(cluster))`. Excess of Mass (EOM) picks the set of clusters maximizing total stability (a cluster is kept if its own stability beats the sum of its selected descendants); `leaf` picks leaves instead. `cluster_selection_epsilon` merges everything below a distance, which mixes HDBSCAN with DBSCAN\* (the HDBSCAN(e) of Malzer and Baum, 2020).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Bar chart of mutual reachability for two pairs. For a far-apart pair the direct distance bar is the tallest, so it is the mutual reachability. For a sparse pair the core distance bar is tallest, so it wins. Mutual reachability is the maximum of the three bars.">
<text class="h" x="20" y="22">Mutual reachability = the tallest bar</text>
<text class="s m" x="130" y="46" text-anchor="middle">far apart: d wins</text>
<text class="s m" x="350" y="46" text-anchor="middle">sparse: core wins</text>
<rect class="bx" x="60" y="160" width="30" height="50"/>
<rect class="bx" x="100" y="145" width="30" height="65"/>
<rect class="bxw" x="140" y="100" width="30" height="110"/>
<rect class="bx" x="280" y="110" width="30" height="100"/>
<rect class="bx" x="320" y="125" width="30" height="85"/>
<rect class="bxw" x="360" y="170" width="30" height="40"/>
<path class="gr" d="M40,210 H440"/>
<text class="s mono m" x="75" y="230" text-anchor="middle">core a</text>
<text class="s mono m" x="115" y="230" text-anchor="middle">core b</text>
<text class="s mono m" x="155" y="230" text-anchor="middle">d(a,b)</text>
<text class="s mono m" x="295" y="230" text-anchor="middle">core a</text>
<text class="s mono m" x="335" y="230" text-anchor="middle">core b</text>
<text class="s mono m" x="375" y="230" text-anchor="middle">d(a,b)</text>
<text class="s mono" x="240" y="262" text-anchor="middle">mrd(a,b) = max(core a, core b, d(a,b))</text>
</svg>
<figcaption>Mutual reachability never shrinks below either core distance. In a sparse region the core term dominates even for close points.</figcaption>
</figure>

### What HDBSCAN changes

- **Scale invariance.** DBSCAN's result changes if you measure in meters instead of centimeters, because `eps` is a radius. HDBSCAN's does not: `min_cluster_size` is a count, and every threshold comes from the data's own distances. Multiply all distances by a constant and the hierarchy is the same.
- **Variable density.** A dense cluster and a sparse cluster can both survive, because each is evaluated at its own λ range.
- **Only one intuitive parameter.** `min_cluster_size` is "the smallest group I would call a cluster". `min_samples` (default: `min_cluster_size`) is the density smoothing; larger means more conservative, fewer clusters, more noise.
- **Richer output.** `labels_`, `probabilities_` (soft membership), `outlier_scores_` (GLOSH), `cluster_persistence_`, `condensed_tree_`, `single_linkage_tree_`, `minimum_spanning_tree_`.
- **Approximate prediction.** HDBSCAN is transductive: a new point could in principle split or merge clusters. `approximate_predict` freezes the existing clustering and assigns the new point to the cluster of its nearest core point if it is within that core distance, otherwise noise. It is approximate by design, not a bug.
- **Complexity.** `O(n²)` worst case; `O(n log n)` expected with kd-tree/ball-tree in low dimension. The MST is `O(n²)` time with Prim and `O(n)` memory.

### Strengths and weaknesses

**Strengths:** variable density, no `eps`, one intuitive parameter, a hierarchy instead of one partition, stability scores, soft memberships, outlier scores, scale invariance.

**Weaknesses:** `min_samples` still matters a lot; high dimensions still hurt; `O(n²)` worst case; it can return one giant cluster or all noise; stability selection can wobble on small data; prediction is approximate; the density model is over mutual reachability, not the raw density.

## The lineage in one table

| | DBSCAN (1996) | OPTICS (1999) | HDBSCAN (2013) |
| --- | --- | --- | --- |
| Main input | `eps`, `MinPts` | `MinPts`, `max_eps` optional | `min_cluster_size`, `min_samples` |
| Output | flat labels | ordering + reachability plot | flat labels + hierarchy + probabilities |
| Density model | one level set | all level sets, ordered | all level sets, condensed and selected |
| Varying density | no | yes, extraction-dependent | yes |
| Noise | yes | yes | yes |
| Parameter for radius | required | optional upper bound | none |
| Typical complexity | `O(n log n)` avg, `O(n²)` worst | same | same |
| Core idea | density-connected components | priority-queue ordering by reachability | MST + stability |

The mathematical thread is the same in all three: the level-set tree of the density. DBSCAN cuts it at one level. OPTICS linearizes it into an ordering. HDBSCAN builds it explicitly, prunes it by minimum cluster size, and keeps the most stable subtrees. HDBSCAN can even reproduce DBSCAN\* on demand: `hdbscan_clusterer.dbscan_clustering(cut_distance=eps)`.

## Practical code

```python
from sklearn.cluster import DBSCAN, OPTICS, HDBSCAN

X = scaler.fit_transform(features)          # density is metric-dependent

db = DBSCAN(eps=0.5, min_samples=5).fit(X)
op = OPTICS(min_samples=5, cluster_method="xi", xi=0.05).fit(X)
hb = HDBSCAN(min_cluster_size=15, min_samples=5).fit(X)

db.labels_, op.labels_, hb.labels_
hb.probabilities_, hb.outlier_scores_
op.reachability_[op.ordering_]              # the reachability plot
```

- Evaluate density clusters with a density-based index, not silhouette. Silhouette rewards compact convex blobs and will often prefer the wrong answer on moons. DBCV (Moulavi et al., 2014) is the density-aware choice; the hdbscan library exposes `relative_validity_`, a fast MST-based approximation of it.
- Compare DBSCAN and HDBSCAN on the same data: HDBSCAN is usually the better default, DBSCAN the better choice when a fixed radius has operational meaning (for example, "within 500 m").
- OPTICS is the exploratory tool: plot it first, then decide.

## Gotchas

- `min_samples` / `minPts` counts the point itself. R's `hdbscan` documents the core distance as the distance to the `MinPts - 1`-th neighbour for exactly this reason.
- R's `dbscan::hdbscan` uses one `minPts` for both minimum cluster size and density smoothing. Python separates `min_cluster_size` and `min_samples`.
- scikit-learn's DBSCAN uses `O(n·d)` memory because it bulk-queries neighbourhoods; the paper's algorithm is `O(n)`.
- `eps` is in feature units. Scale first.
- "Noise" means "did not reach the density threshold", not "statistical outlier". HDBSCAN's GLOSH score is the outlier notion.
- Duplicate points are core at almost any `MinPts`; ties and visit order become visible.
- OPTICS `max_eps` defaults to infinity, which can be slow. Set it to the largest radius you would ever consider.
- HDBSCAN `allow_single_cluster=False` by default: it refuses to return one cluster. Set it to `True` if the data really is one blob.
- `cluster_selection_epsilon` can merge clusters and make the result closer to DBSCAN\*.
- Determinism: DBSCAN core/noise labels are fixed, borders are not; HDBSCAN's tree is deterministic, but ties in the MST and in the selection can be broken arbitrarily.

## Open questions

- How exactly does the ξ extraction define "steep", and when does it disagree with HDBSCAN's stability?
- OPTICS orders by `max(core(source), d)`, HDBSCAN's hierarchy uses `max(core(a), core(b), d)`. How much does that difference matter in practice?
- Is DBCV reliable enough to compare DBSCAN, OPTICS and HDBSCAN, or does it just favour HDBSCAN-like cluster shapes?
- When does HDBSCAN's EOM keep a parent instead of its children, and when is `leaf` the better choice?

## Sources

Primary papers and documentation read for this report:

- Ester, Kriegel, Sander, Xu. *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise.* KDD-96. PDF: https://www.dbs.ifi.lmu.de/Publikationen/Papers/KDD-96.final.frame.pdf
- Ankerst, Breunig, Kriegel, Sander. *OPTICS: Ordering Points To Identify the Clustering Structure.* SIGMOD 1999. https://dl.acm.org/doi/10.1145/304181.304187
- Campello, Moulavi, Sander. *Density-Based Clustering Based on Hierarchical Density Estimates.* PAKDD 2013. https://link.springer.com/chapter/10.1007/978-3-642-37456-2_14
- Campello, Moulavi, Zimek, Sander. *Hierarchical Density Estimates for Data Clustering, Visualization, and Outlier Detection.* ACM TKDD 2015. https://dl.acm.org/doi/10.1145/2733381
- Schubert, Sander, Ester, Kriegel, Xu. *DBSCAN Revisited, Revisited: Why and How You Should (Still) Use DBSCAN.* ACM TODS 2017. https://dl.acm.org/doi/10.1145/3068335
- Kriegel, Kröger, Sander, Zimek. *Density-based Clustering.* WIREs Data Mining and Knowledge Discovery, 2011.
- Hahsler, Piekenbrock, Doran. *dbscan: Fast Density-Based Clustering with R.* Journal of Statistical Software, 2019.
- McInnes, Healy, Astels. *hdbscan: Hierarchical density based clustering.* JOSS 2017. https://joss.theoj.org/papers/10.21105/joss.00205 (library: https://github.com/scikit-learn-contrib/hdbscan)
- Malzer, Baum. *A Hybrid Approach to Hierarchical Density-based Cluster Selection.* 2020. https://arxiv.org/abs/1911.02282
- Schubert. *Stop using the elbow criterion for k-means and how to choose the number of clusters instead.* 2023. https://arxiv.org/abs/2212.12189
- hdbscan documentation: https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html, https://hdbscan.readthedocs.io/en/latest/parameter_selection.html, https://hdbscan.readthedocs.io/en/latest/prediction_tutorial.html, https://hdbscan.readthedocs.io/en/latest/soft_clustering_explanation.html, https://hdbscan.readthedocs.io/en/latest/outlier_detection.html, https://hdbscan.readthedocs.io/en/latest/how_to_use_epsilon.html
- scikit-learn user guide and examples: https://scikit-learn.org/stable/modules/clustering.html, https://scikit-learn.org/stable/auto_examples/cluster/plot_dbscan.html, https://scikit-learn.org/stable/auto_examples/cluster/plot_optics.html, https://scikit-learn.org/stable/auto_examples/cluster/plot_hdbscan.html
- R dbscan vignettes: https://cran.r-project.org/web/packages/dbscan/vignettes/dbscan.html, https://cran.r-project.org/web/packages/dbscan/vignettes/optics.html, https://cran.r-project.org/web/packages/dbscan/vignettes/hdbscan.html
- ELKI algorithm index: https://elki-project.github.io/algorithms/
- Wikipedia background: https://en.wikipedia.org/wiki/DBSCAN, https://en.wikipedia.org/wiki/OPTICS_algorithm, https://en.wikipedia.org/wiki/Cluster_analysis, https://en.wikipedia.org/wiki/Single-linkage_clustering, https://en.wikipedia.org/wiki/Curse_of_dimensionality, https://en.wikipedia.org/wiki/Density_estimation
