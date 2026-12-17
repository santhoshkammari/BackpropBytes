# Clustering

*Finding structure without labels*

## Idea
Clustering puts similar points in the same group when you have no labels. Each algorithm has its own idea of what a "group" is, so the right tool depends on your data.

## Picture
```mermaid
flowchart LR
  A["Unlabeled data"] --> B["Standardize features"]
  B --> C["K-Means<br/>stuff near a center"]
  B --> D["DBSCAN / HDBSCAN<br/>dense crowds"]
  B --> E["Hierarchical<br/>merge tree"]
  B --> F["Spectral<br/>connected subgraph"]
  B --> G["GMM<br/>soft Gaussian groups"]
  C --> H["Evaluate"]
  D --> H
  E --> H
  F --> H
  G --> H
  H --> I["Silhouette, ARI, NMI,<br/>stability check"]
```

## The Confession

Clustered customer dataset into five groups. Product team asked: "Why five? Why not four? Or seven?" No answer. API looked clean — `KMeans(n_clusters=5)`, scatter plot, done — so I never learned what happened underneath. This dive fixes that.

Clustering groups data points so points in same group stay more similar to each other than to points in other groups. No labels. No teacher. No "right answer" column. Data speaks for itself. Idea dates to 1950s — Stuart Lloyd developed first version of what we now call K-Means at Bell Labs in 1957, though it was not published until 1982. Since then, dozens of algorithms emerged, each with different opinion about what "group" means.

## What "Similar" Even Means

Every clustering algorithm needs answer to one deceptively simple question: how close are these two points? Most common answer: **Euclidean distance** — straight-line distance from a ruler. For two points in space with d features, take square root of sum of squared differences across every feature.

Concrete example. Build recommendation engine for small coffee shop. We have six customers and two features: espressos per week and pastries. Plot them on flat surface, espressos on one axis, pastries on other. Customer A orders 1 espresso and 1 pastry. Customer B orders 2 espressos and 1 pastry. Euclidean distance between them is 1 — neighbors. Customer F, with 8 espressos and 7 pastries, sits far from both.

Toy world. Six customers. Two dimensions. Everything visible on napkin sketch. We keep returning to this coffee shop as algorithms get more sophisticated.

Distance is fragile. If espressos use cups (0–10) and pastries use dollars (0–50), dollar axis dominates, algorithm "thinks" pastry differences matter five times more than coffee differences. So we almost always **standardize** features before clustering — subtract mean, divide by standard deviation. Every feature gets equal voice. Forget this, get garbage clusters. Most common clustering bug in production.

## K-Means from Scratch

Back to coffee shop. Six customers on napkin. We suspect two groups — "quick espresso" crowd and "settle in with pastries" crowd. Goal: let algorithm find them.

Entire algorithm, called **Lloyd's algorithm**. Pick two random points as starting centers — centroids. Then alternate two steps. First, assign each customer to nearest centroid. Customer A is closer to centroid 1, so goes there. Customer F is closer to centroid 2. Do this for all six customers. Second, move each centroid to average position of its assigned customers. If centroid 1 got customers A, B, and C, it slides to mean of their coordinates. Done. Assign, update, repeat.

```python
import numpy as np

customers = np.array([
    [1, 1], [2, 1], [2, 2],   # the espresso crowd
    [7, 7], [8, 7], [8, 8],   # the pastry-and-latte crowd
])

# Start with two random centroids
rng = np.random.RandomState(42)
centroids = customers[rng.choice(6, 2, replace=False)]

for iteration in range(10):
    # ASSIGN: each customer to nearest centroid
    distances = np.linalg.norm(
        customers[:, None] - centroids[None, :], axis=2
    )
    labels = distances.argmin(axis=1)

    # UPDATE: each centroid to mean of its customers
    new_centroids = np.array([
        customers[labels == j].mean(axis=0) for j in range(2)
    ])

    if np.allclose(centroids, new_centroids):
        print(f"Converged after {iteration + 1} iterations")
        break
    centroids = new_centroids

print(f"Final centroids: {centroids}")
print(f"Assignments: {labels}")
```

With six coffee-shop customers, this converges in two or three iterations. Centroids land in middle of each natural group. On napkin, you can see centers slide toward clumps, assignments stabilize, done.

Objective K-Means minimizes has name: **within-cluster sum of squares**, sometimes called **inertia**. For each point, measure squared distance to assigned centroid. Add everything. K-Means tries to shrink that number.

Why does algorithm converge? Assign step can only decrease inertia, or leave it unchanged, because each point moves to nearest centroid. Update step can only decrease inertia because arithmetic mean is unique point that minimizes squared distances to a set of points. Objective is bounded below by zero. It decreases monotonically. Only finitely many assignments exist, at most k^n where n is number of points. Decreasing sequence over finite set must terminate. Whole proof.

Catch: convergence means local minimum. Not global. Algorithm finds *a* good grouping, not necessarily *the* best grouping. Initial centroid placement matters a lot.

## Why Starting Position Matters — K-Means++

Imagine coffee shop grew. Thirty customers now, in three natural clumps. If all three initial centroids land in same clump, algorithm may converge with one cluster hogging 25 customers and two clusters splitting remaining 5. Technically converged. Practically useless.

Brute-force fix: run K-Means 10 times with different random seeds, keep run with lowest inertia. Sklearn does this by default with `n_init=10`. Works. Wasteful.

**K-Means++**, introduced by Arthur and Vassilvitskii in 2007, is smarter. Pick first centroid uniformly at random from data. For second centroid, compute each point's squared distance to first centroid, then pick next centroid with probability proportional to that squared distance. Far points get picked much more often. Repeat for each later centroid. This is **D² weighting**.

Intuition is physical. Imagine dropping pins on map. First lands somewhere. Next pin should land far from first. D² weighting gives distant points much higher chance. Third pin should land far from both existing pins. By time you place k pins, they spread across data like well-placed weather stations — each covering different region.

Mathematical guarantee: K-Means++ initialization produces solution that is O(log k) competitive with true optimum. In practice, it often lands so close to final answer that Lloyd's iterations barely move centroids. Sklearn uses K-Means++ by default. No change needed.

## How Many Groups? The k Question

Nobody tells you how many clusters exist. That number k is your job, and getting it wrong can mean difference between useful segmentation and expensive fiction. I use three approaches. Trust level differs.

**Silhouette score** comes first for me. For every point, it measures two things: how close that point is to others in its own cluster, call that a, and how close it is to nearest neighboring cluster, call that b. Score is (b − a) / max(a, b). Near +1 means point sits comfortably inside its cluster with clear daylight to next one. Near 0 means boundary. Negative means probably wrong cluster. Average across all points, sweep k from 2 to 10 or so, pick k with highest average silhouette.

**Elbow method** is classic. Plot inertia against k. As you add clusters, inertia drops — more centers means less total distance. Look for "elbow" where curve bends and returns start diminishing. Problem: real data almost never gives clean elbow. You end up squinting at gently curving line, trying to convince yourself bend is at 4 and not 5. I have seen three people point at three different elbows on same plot.

**Gap statistic** is more principled. It compares your inertia to what you would get from data with no structure at all — uniform random noise. k with largest gap between real and random wins. It requires generating reference datasets, so it runs slowly, but it is closest thing we have to statistically grounded answer.

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

# Our coffee shop grew — 200 customers, unknown number of groups
from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=200, centers=4,
                   cluster_std=0.9, random_state=42)

for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sil = silhouette_score(X, km.labels_)
    print(f"k={k}  inertia={km.inertia_:>8.0f}  silhouette={sil:.3f}")
    # Watch for the silhouette peak — that's your best k
```

## Where K-Means Breaks

K-Means carves feature space into **Voronoi cells** — regions where every point is closer to one centroid than to any other. These cells are always convex polygons with straight boundaries. That geometry bakes in three assumptions algorithm cannot escape.

First, it assumes clusters are roughly **spherical**. Picture two interlocking crescent moons — classic test shape. K-Means draws straight line through middle, splitting each crescent in half. It cannot follow curves because boundaries are flat planes. Second, it assumes clusters are roughly **equal-sized**. Put cluster with 10,000 points next to one with 50, and massive cluster's centroid barely notices small one and gradually absorbs it. Third, it requires you to **know k**. Guess wrong, and you split real clusters or merge distinct ones.

There is also outlier problem. Single extreme point drags centroid toward it like weight on fishing line, distorting entire cluster. K-Means has no concept of "this point doesn't belong anywhere." I spent a year applying K-Means to everything, getting puzzling results on non-blobby data, and blaming feature engineering. Algorithm did exactly what it was designed to do. I used wrong tool.

**Mini-Batch K-Means.** Standard K-Means reads every point every iteration. With million rows, that hurts. `MiniBatchKMeans` samples random batch per step — 10x faster, usually within 1–2% of full solution quality. If dataset has more than 100,000 rows, use it.

## DBSCAN — When Density Is the Answer

K-Means defines cluster as "stuff near a center." But what if no sensible center exists? Think of coffee shop customers again, except now they form two long, winding lines on napkin — one group snakes along espresso axis, another curves along pastry axis. No centroid can represent snake. We need different definition of "group."

**DBSCAN** says cluster is dense region separated from other dense regions by sparse space. It does not care about centers. It cares about crowds. You give it two numbers: **eps** (ε), neighborhood radius, and **min\_samples**, minimum number of neighbors within that radius for point to count as being in dense region.

Every point gets one of three roles. A **core point** has at least min\_samples neighbors within eps — thick of crowd. A **border point** falls within eps of core point but lacks enough neighbors to be core itself — edge of crowd, close enough to belong but not dense enough to anchor anything. A **noise point** is neither — alone in sparse territory, too far from any crowd. DBSCAN gives noise points label −1, meaning "I don't know where this belongs, and I'm not going to pretend."

Algorithm starts at arbitrary unvisited core point and expands. It looks at all neighbors within eps. Any neighbor that is itself core point gets its own neighborhood expanded too. This recursive expansion continues until no more core points are reachable — that whole connected web of dense points becomes one cluster. Then DBSCAN picks next unvisited core point and starts new cluster. Border points attach to whatever cluster their nearest core point belongs to.

That recursive chain of core-to-core connections is **density reachability**. Point q is directly density-reachable from core point p if q is within p's eps-neighborhood. Point q is density-reachable from p if chain of core points links them, each within eps of next. Two points are density-connected if some core point reaches both. A cluster, formally, is maximal set of density-connected points. This chain-linking is why DBSCAN finds **arbitrary shapes**. Two crescent moons? Dense arc of each crescent connects through core points, link by link, like chain of people holding hands. No centroid needed.

### Tuning the Two Knobs

**k-distance plot** is standard tool for finding eps. For each point, compute distance to its k-th nearest neighbor, where k equals your min\_samples. Sort those distances in descending order and plot them. You will see curve that drops gradually and then plunges — elbow where density shifts from sparse to dense. Set eps at that elbow.

For min\_samples, rule of thumb is start at 2 × number of features, with floor of 5. Higher values make DBSCAN more conservative — it demands thicker crowds before calling something cluster. Lower values make it more aggressive, potentially chaining isolated points together.

```python
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import make_moons
import numpy as np

X, _ = make_moons(n_samples=500, noise=0.06, random_state=42)
X = StandardScaler().fit_transform(X)

# k-distance plot to find eps
k = 5
nn = NearestNeighbors(n_neighbors=k).fit(X)
distances, _ = nn.kneighbors(X)
k_dist = np.sort(distances[:, -1])[::-1]
# The elbow in k_dist tells us eps is around 0.27

db = DBSCAN(eps=0.27, min_samples=5).fit(X)
n_clusters = len(set(db.labels_) - {-1})
n_noise = np.sum(db.labels_ == -1)
print(f"Clusters: {n_clusters}, Noise: {n_noise}")
```

### The Single-eps Trap

DBSCAN has one deep limitation: single eps for entire dataset. Think of setting one volume threshold for whole concert hall. If orchestra pit is packed shoulder-to-shoulder and balcony seats are scattered far apart, no single radius captures both. Set eps large enough for balcony, and orchestra pit merges into one giant mass. Set it tight enough for orchestra, and balcony shatters into noise.

Also worth knowing: high-dimensional data is hostile territory for DBSCAN. As dimensions increase, distances between points converge — nearest neighbor and farthest neighbor end up almost equally far away. Concept of "neighborhood" dissolves. Always reduce dimensions before running DBSCAN when you have more than about 15–20 features.

## HDBSCAN — The Modern Default

**HDBSCAN** fixes DBSCAN's single-eps problem by asking: what if we ran DBSCAN at every possible eps value at once?

Idea is built on **mutual reachability distance**. For two points a and b, take maximum of three quantities: core distance of a, core distance of b, and actual distance between a and b. This modified distance effectively "spreads out" sparse regions — if either point is isolated, mutual reachability distance inflates, preventing fragile single-point bridges from connecting unrelated clusters. Think: "I won't trust connection unless both endpoints already sit in reasonably dense areas."

HDBSCAN uses these distances to build hierarchy — tree that records how clusters merge as density threshold changes. Then it scores each cluster on **stability**: how long does cluster persist as we sweep through density levels? Cluster that appears at one density and vanishes at slightly different one is noise. Cluster that survives across wide range of densities is real structure.

Result: no eps to tune, automatic cluster count, graceful handling of varying densities, and confidence scores for every point. Points that HDBSCAN cannot confidently assign get label −1 — it truly says "I don't know" instead of forcing assignment. Back to concert hall analogy: HDBSCAN measures density at orchestra pit and balcony separately, recognizing both as real crowds at different scales.

```python
from hdbscan import HDBSCAN
import numpy as np

hdb = HDBSCAN(min_cluster_size=15, min_samples=5)
hdb_labels = hdb.fit_predict(X)

n_clusters = len(set(hdb_labels) - {-1})
n_noise = np.sum(hdb_labels == -1)
print(f"Clusters: {n_clusters}, Noise: {n_noise}")
print(f"Mean confidence: {hdb.probabilities_.mean():.3f}")
```

If you reach for DBSCAN today, reach for HDBSCAN instead. Only exception: eps has domain meaning you need to preserve — "all cell towers within 500 meters" or "all transactions within 10 seconds." In that case, interpretability of fixed radius matters more than adaptive density.

## Hierarchical Clustering — The Merge Tree

Every algorithm so far gives one answer: here are your clusters, take it or leave it. But what if you want to see data at 3 groups, 5 groups, and 12 groups, and understand which groups split into which? That is where hierarchical clustering earns its name.

**Agglomerative clustering** starts with every point as its own cluster — our six coffee-shop customers are six clusters of one. At each step, it merges two closest clusters. After first merge, we have five clusters. Then four. Then three. It keeps merging until everything collapses into one big cluster. Entire merge history gets recorded in tree structure called **dendrogram**.

Dendrogram is whole point. Its y-axis shows distance at which each merge happened. Short bars at bottom mean nearby points collapsed together early — fine structure. Tall bars near top mean algorithm had to reach far to connect two groups — real cluster boundaries. Draw horizontal line at any height, and number of vertical lines it crosses is your cluster count at that resolution. Slide line up, get fewer bigger clusters. Slide line down, get more smaller ones. It stores clustering at every resolution in one picture.

### Linkage — The Make-or-Break Decision

"Distance between two clusters" is not obvious when clusters have multiple points. Which points do you measure between? Answer is **linkage** method, and it changes everything about clusters you get.

**Single linkage** measures minimum distance between any pair of points, one from each cluster. It finds long, chain-like structures because single bridge point connecting two groups is enough to merge them. This **chaining effect** makes single linkage dangerous for most applications — one noisy point between two legitimate clusters can glue them together. But for geographic data where chains are real, like river systems or mountain ridges, it is right choice.

**Complete linkage** goes other direction — it measures maximum distance between any pair. This forces compact, spherical clusters because two groups will not merge until even their farthest members are close. It tends to produce roughly equal-sized clusters and breaks apart elongated structures.

**Average linkage** takes mean of all pairwise distances. Middle ground — no strong guarantees, but no dramatic failure modes either.

**Ward linkage** measures increase in total within-cluster sum of squares caused by merge. It produces same kind of compact, spherical clusters that K-Means does, but without requiring you to pick k first. Ward is default for reason, and it is where I start unless I have specific reason not to. Catch: it requires Euclidean distance.

```python
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=300, centers=4,
                   cluster_std=0.7, random_state=42)

Z = linkage(X, method='ward')

# Cut the dendrogram at different heights
for n_clust in [2, 3, 4, 5, 6]:
    labels = fcluster(Z, t=n_clust, criterion='maxclust')
    sil = silhouette_score(X, labels)
    print(f"{n_clust} clusters: silhouette = {sil:.3f}")
```

Cost of this flexibility: O(n²) memory and O(n² log n) time. You compute and store full pairwise distance matrix. Beyond about 20,000 points, this hurts. For larger datasets, **BIRCH** builds compact summary tree in single pass and then clusters summaries — way to get hierarchical-like analysis at scale.

## Spectral Clustering — Changing the Lens

Concentric rings. Spirals. Two interlocking crescents. Shapes where K-Means draws straight line through middle because it cannot think in curves. DBSCAN handles some of these, but spectral clustering takes different approach: instead of trying harder to cluster data as-is, it *transforms the data* into new representation where clusters are easy to find, then runs K-Means on that.

My intuition is still forming, but this is how I think about it.

Imagine 500 points arranged in two concentric circles. In original x-y space, no line, plane, or convex boundary separates them. But what if we build map that reflects *connectivity* rather than *position*? Points connected by short hops through dense neighborhoods sit near each other on this map, even if they are on opposite sides of circle in original space. Points in different rings, despite being geometrically close at some spots, sit far apart on this map because no short-hop paths run between rings.

That is what spectral clustering builds. It constructs **similarity graph** where each point is node and edge weights reflect how similar two points are — typically using Gaussian kernel: W\_ij = exp(−‖x\_i − x\_j‖² / 2σ²). Close points get heavy edges. Distant points get near-zero edges.

From this graph, it computes **graph Laplacian**, L = D − W, where D is diagonal matrix of node degrees, meaning how connected each node is. Key insight: smallest eigenvectors of this Laplacian encode smoothest ways to partition graph. If graph has k well-separated clusters, k smallest eigenvectors take roughly constant values within each cluster and different values between clusters. Stack these eigenvectors as columns, and each row becomes new representation of data point. In this new space, even wildly non-convex clusters become tidy, separable blobs that K-Means can handle. This is closely related to **normalized cut** problem — finding partition that minimizes edges cut between groups while keeping groups balanced in size.

```python
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.datasets import make_circles
from sklearn.metrics import adjusted_rand_score

X, y = make_circles(n_samples=500, factor=0.5,
                     noise=0.05, random_state=42)

km = KMeans(n_clusters=2, random_state=42).fit(X)
sc = SpectralClustering(n_clusters=2, affinity='rbf',
                         gamma=10, random_state=42)
sc_labels = sc.fit_predict(X)

print(f"K-Means ARI: {adjusted_rand_score(y, km.labels_):.3f}")
print(f"Spectral ARI: {adjusted_rand_score(y, sc_labels):.3f}")
```

Catch is computational. Building full similarity matrix takes O(n²) space. Computing eigendecompositions takes O(n³) time. Beyond about 10,000 points, it gets impractical. Nyström approximation and sparse affinity matrices help, but spectral clustering is fundamentally small-to-medium data tool. If dataset is large and non-convex, HDBSCAN is usually better path.

## Gaussian Mixture Models — Soft Assignments

Every clustering algorithm so far makes hard call: this point belongs to cluster A, period. But back at coffee shop, what about customer who orders moderate espresso *and* moderate pastries? They sit between two groups. K-Means picks one and throws away uncertainty. That always felt unsatisfying.

**Gaussian Mixture Models** keep uncertainty. Instead of saying "cluster A," GMM says "72% cluster A, 26% cluster B, 2% cluster C." Each cluster is modeled as Gaussian distribution — bell curve in multiple dimensions — with its own mean, covariance matrix, and mixing weight, meaning how many points belong to it overall. Data is assumed to be generated by mixture of these Gaussians, and fitting model means finding parameters that make observed data most likely.

Engine that fits GMM is **Expectation-Maximization**, and it has same heartbeat as K-Means: assign, then update. E-step computes **responsibilities** — for each point and each Gaussian component, probability that this component generated this point. This is Bayes' theorem in action: multiply component's prior weight by how likely point is under that component's Gaussian, then normalize so responsibilities sum to one. M-step re-estimates each component's mean, covariance, and weight using responsibilities as soft counts — responsibility-weighted average of all points instead of hard average of only assigned points.

Connection that made everything click: if you force covariances to be spherical and equal, and force responsibilities to be hard, 0 or 1 only, EM reduces exactly to Lloyd's algorithm. K-Means is degenerate special case of GMMs. It is version where you throw away uncertainty and flexibility for speed. That realization — exposing oversimplification I had used for years — made deep dive worth it by itself.

### Covariance Types — Match the Shape

Covariance matrix of each component controls cluster shape. **Spherical** gives circles — one variance parameter per component, like K-Means but with varying sizes. **Diagonal** gives axis-aligned ellipses — each feature gets its own variance, but no correlations between features. **Full** gives arbitrary ellipses tilted at any angle — maximum flexibility, but also maximum parameters to estimate. With d features, that is d(d+1)/2 parameters per component. **Tied** forces all components to share same covariance — same shape everywhere, different centers.

Start with `full` if you have enough data. If overfitting shows up — BIC starts increasing — step down to `diagonal` or `tied`.

### Choosing k with BIC

GMMs give something K-Means does not: **likelihood**. You can measure how probable data is under model. That opens door to information criteria. **Bayesian Information Criterion** balances fit against model complexity — it penalizes extra parameters so you do not keep adding components until likelihood stops improving. Lower BIC is better. Sweep k. Pick valley.

```python
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs
import numpy as np

X, y_true = make_blobs(n_samples=600, centers=3,
                        cluster_std=[1.0, 1.5, 0.5], random_state=42)

for k in range(1, 8):
    gm = GaussianMixture(n_components=k,
                          covariance_type='full',
                          random_state=42).fit(X)
    print(f"k={k}  BIC={gm.bic(X):>10.1f}")

# Fit the winner and extract soft assignments
gmm = GaussianMixture(n_components=3, covariance_type='full',
                       random_state=42).fit(X)
probs = gmm.predict_proba(X)
# probs[i] gives the probability distribution over clusters for point i
```

If you do not want to sweep k at all, **BayesianGaussianMixture** puts Dirichlet process prior on weights. Set generous upper bound — say 15 components — and it automatically prunes unused ones to near-zero weight. Model tells you how many clusters it needs.

**When GMMs beat K-Means.** Three situations: when you need soft assignments, anomaly detection thrives on this — "how unlikely is this point under model?"; when clusters have different shapes and sizes, full covariance handles ellipses that K-Means cannot; or when you want generative model you can sample new data from. Tradeoff: EM is slower, can hit local optima, so always run multiple initializations, and full covariance needs substantially more data per cluster to stay stable.

## How Do You Know It Worked?

Clustering has no accuracy score. No y\_test column to compare against. You are evaluating structure that may or may not exist in data. This is one of hardest problems in unsupervised learning, and it still trips me up sometimes.

### Internal Metrics — No Ground Truth

**Silhouette score** is most widely used. For each point, it compares how tightly point sits within its own cluster, mean intra-cluster distance a, to how far it is from nearest neighboring cluster, mean nearest-cluster distance b. Formula is (b − a) / max(a, b). Score near +1 means point is well placed. Near 0 means boundary. Negative means probably wrong cluster. Average across all points for overall score. Above 0.7 is strong structure, above 0.5 is reasonable, below 0.25 suggests you might be clustering noise.

**Davies-Bouldin Index** measures average worst-case overlap between each cluster and its most similar neighbor. Lower is better. Fast to compute, but biased toward convex shapes. **Calinski-Harabasz** is ratio of between-cluster variance to within-cluster variance — clustering F-statistic. Higher is better.

```python
from sklearn.metrics import (silhouette_score,
                              davies_bouldin_score,
                              calinski_harabasz_score)

labels = gmm.predict(X)  # from GMM example above
sil = silhouette_score(X, labels)
dbi = davies_bouldin_score(X, labels)
ch  = calinski_harabasz_score(X, labels)
print(f"Silhouette: {sil:.3f}  DB: {dbi:.3f}  CH: {ch:.0f}")
```

### External Metrics — When You Have Labels

Sometimes you do have ground truth — benchmark dataset, validation set, or known categories you are checking against.

**Adjusted Rand Index** counts all pairs of points in dataset. How many pairs are in same cluster and same true class? How many are in same cluster but different true classes? ARI adjusts for what you would expect by random chance. Range: −1 to 1. Zero means clustering is no better than random.

**Normalized Mutual Information** asks: how much does knowing cluster assignment reduce your uncertainty about true label? It is rooted in information theory. Range: 0, independent, to 1, perfect correspondence. One subtlety: NMI can overrate results when you have many small clusters, because more partitions make it easier to "match."

```python
from sklearn.metrics import (adjusted_rand_score,
                              normalized_mutual_info_score)

ari = adjusted_rand_score(y_true, labels)
nmi = normalized_mutual_info_score(y_true, labels)
print(f"ARI: {ari:.3f}  NMI: {nmi:.3f}")
```

**The metric bias trap.** This burned me. Silhouette favors compact, spherical clusters — kind K-Means produces. On dataset where DBSCAN correctly found two crescent moons, silhouette score rated K-Means higher because K-Means produced tighter, but wrong, convex blobs. Metric rewarded algorithm for matching its own assumptions, not for finding real structure. Internal metrics reflect algorithm geometry, not ground truth. Always visualize. Run multiple algorithms. Compare with external metrics when you have them.

### Stability — The Underrated Check

Run clustering on bootstrap samples or random subsets of data. Do same clusters keep appearing? If yes, they are real structure. If results reshuffle every time, your "clusters" are artifacts of noise. This is validation technique I trust most when metrics are ambiguous, and I wish I had learned it earlier.

## Picking the Right Tool

Most important insight: each algorithm defines "cluster" differently. K-Means says "stuff near a center." DBSCAN says "dense crowd." Spectral clustering says "tightly connected subgraph." GMMs say "Gaussian distribution." None are wrong. They are different lenses on same data, and right lens depends on what you are looking at.

| **Situation** | **First choice** | **Why** |
|---|---|---|
| Know k, expect blobs, need speed | **K-Means** | Fast, interpretable, well-understood |
| n > 100k, blob-shaped clusters | **MiniBatchKMeans** | 10x faster, negligible quality loss |
| Unknown k, noise and outliers | **HDBSCAN** | Auto k, varying density, honest uncertainty |
| Non-convex shapes, moderate data | **Spectral** | Captures connectivity, not geometry |
| Need soft probabilities | **GMM** | Soft assignments, elliptical clusters, generative model |
| Multi-resolution exploration | **Agglomerative** | Dendrogram gives every k at once |
| Interpretable density threshold | **DBSCAN** | eps has physical meaning |
| Very high-dimensional data | **K-Means after PCA/UMAP** | Reduce dimensions first, always |
| Anomaly scoring | **GMM** | Low-likelihood points = anomalies |

In practice, I run two or three algorithms on same data, compare visually and via metrics, and pick one that tells story domain experts believe. No single algorithm is universally best because "cluster" has no universal definition.

```python
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X)

algos = {
    'KMeans(4)': KMeans(n_clusters=4, n_init=10, random_state=42),
    'DBSCAN':    DBSCAN(eps=0.5, min_samples=5),
    'GMM(4)':    GaussianMixture(n_components=4, random_state=42),
}

for name, algo in algos.items():
    if hasattr(algo, 'fit_predict'):
        labels = algo.fit_predict(X_scaled)
    else:
        labels = algo.fit(X_scaled).predict(X_scaled)

    n_clusters = len(set(labels) - {-1})
    if n_clusters < 2:
        print(f"{name:15s}: {n_clusters} cluster(s), skipping")
        continue

    mask = labels != -1
    sil = silhouette_score(X_scaled[mask], labels[mask])
    print(f"{name:15s}: {n_clusters} clusters, silhouette={sil:.3f}")
```

## Recall
1. What are the two alternating steps of Lloyd's algorithm, and why must it converge?
2. How does K-Means++ pick the next centroid?
3. What three roles can a point have in DBSCAN, and what label does noise get?
4. Which problem of DBSCAN does HDBSCAN fix, and how?
5. What does single linkage do badly, and which linkage is the usual default?
6. How is K-Means a special case of a Gaussian Mixture Model?
7. Why can silhouette score rate a wrong clustering higher than a correct one?

<details><summary>Answers</summary>

1. Assign each point to its nearest centroid, then move each centroid to the mean of its points. Both steps can only lower (or keep) inertia, inertia is bounded below by zero, and only finitely many assignments exist, so it must stop — at a local minimum, not always the global one.
2. It picks the next centroid with probability proportional to each point's squared distance to the nearest existing centroid (D² weighting), so far points are picked much more often.
3. Core point (at least min_samples neighbors within eps), border point (within eps of a core point but not core itself), noise point (neither). Noise gets label −1.
4. DBSCAN uses one eps for the whole dataset, so it fails when densities differ. HDBSCAN uses mutual reachability distance, builds a hierarchy over all density levels, and keeps clusters that stay stable across a wide range of densities — no eps to tune.
5. Single linkage chains clusters together: one noisy bridge point can glue two real clusters. Ward linkage is the usual default; it gives compact clusters like K-Means but needs Euclidean distance.
6. If covariances are spherical and equal and responsibilities are forced to be hard (0 or 1), EM for a GMM reduces exactly to Lloyd's algorithm.
7. Silhouette favors compact, spherical clusters, so it can reward K-Means' tight but wrong convex blobs over DBSCAN's correct crescent moons. Internal metrics reflect algorithm geometry, not ground truth.

</details>

## Related on BackpropBytes
- [109 — Broadcasting in practice: pairwise distances, batch norm](../topics/109-broadcasting-in-practice-pairwise-distances-batch-norm.html)
- [090 — Slow distance calculation, vectorization vs loops: speed and memory](../topics/090-slow-distance-calculation-vectorization-vs-loops-speed-and-memory.html)
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)
- [047 — prereq: 03 Math › Linear Algebra](../topics/047-linear-algebra-prereq.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
