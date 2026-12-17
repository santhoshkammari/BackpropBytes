# 141 — Spatial Search — Finding Neighbors, and Knowing When to Stop

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Finding neighbors fast: scipy.spatial.cKDTree is the kd-tree for quick nearest-neighbor lookup. It builds a binary search structure over d-dimensional points and then finds the k nearest neighbors of any point, along with all points within a radius (`query_ball_point`) and all pairs of points between two trees (`query_ball_tree`) within a maximum distance. During construction, the axis and splitting point are chosen by the sliding midpoint rule, which ensures that the cells do not all become long and thin. There are two main spatial trees: KDTree recursively partitions d-dimensional data with hyperplanes (works for Euclidean distances), while BallTree relies on the triangle inequality and works with any metric (cosine, edit distance, etc.). SciPy's cKDTree is the C++ backend; sklearn's KDTree is pure Python; BallTree is available in both. The performance choice matters: benchmarks show cKDTree is fast for the k nearest neighbors but BallTree wins where the KDTree's assumptions don't hold, and the performance depends on the data set more than the algorithm. The tuning knobs: leaf_size (build/query tradeoff, 15–16 default) and k (number of neighbors). In practice: cKDTree for Euclidean nearest neighbor work, BallTree when you need a non-Euclidean metric.

## Deep reads

### Source 1: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html — SciPy cKDTree
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html
- "kd-tree for quick nearest-neighbor lookup. This class provides an index into a set of k-dimensional points which can be used to rapidly look up the nearest neighbors of any point."
- "Note ... During construction, the axis and splitting point are chosen by the 'sliding midpoint' rule, which ensures that the cells do not all become long and thin."
- "The tree can be queried for the r closest neighbors of any given point (optionally returning only those within some maximum distance of the point). It can also be queried, with a substantial gain in efficiency, for the r approximate closest neighbors."
- "Array or matrix analytical measure (distance)" — `query(x, k=1, eps=0.0, p=2.0, distance_upper_bound=np.inf, workers=1) — Query the kd-tree for nearest neighbors."
- "`query_ball_point(x, r[, p, eps]) — Find all points within distance r of point(s) x`."
- "`query_ball_tree(self, other, r[, p, eps]) — Find all pairs of points between self and other whose distance is at most r`."

### Source 2: https://scikit-learn.org/stable/modules/neighbors.html — NearestNeighbors: KDTree, BallTree, metrics
**URL:** https://scikit-learn.org/stable/modules/neighbors.html
- "A kd-tree, or k-dimensional tree is a data structure that can speed up nearest neighbor queries considerably. They work by recursively partitioning d-dimensional data using hyperplanes."
- "scipy.spatial provides both KDTree (native Python) and cKDTree (C++). Note that these are for computing Euclidean nearest neighbors."
- "If you want to do nearest neighbor queries using a metric other than Euclidean, you can use a ball tree. Scikit learn has an implementation in sklearn.neighbors.BallTree."
- "The list of built-in metrics you can use with BallTree are listed under sklearn.neighbors.DistanceMetric."
- "With this setup, a single distance calculation between a test point and the centroid is sufficient to determine a lower and upper bound on the distance to all points within the node. Because of the spherical geometry of the ball tree nodes, it can out-perform a KD-tree in high dimensions, though the actual performance is highly dependent on the structure of the training data."
- "The KDTree will work with the metric 'euclidean' (default), and the BallTree works with any scipy.spatial.distance metric."
- Example: `from sklearn.neighbors import KDTree... Tree = KDTree(X, leaf_size=30, metric='euclidean')... tree.query(X, k=2, return_distance=False)`."

### Source 3: https://jakevdp.github.io/blog/2013/04/29/benchmarking-nearest-neighbor-searches-in-python — Jake VanderPlas, benchmarking nearest neighbor searches
**URL:** https://jakevdp.github.io/blog/2013/04/29/benchmarking-nearest-neighbor-searches-in-python
- "In this post I want to highlight some of the features of the new ball tree and kd-tree code that's part of this pull request, compare it to what's available in the scipy.spatial.cKDTree implementation, and run a few benchmarks showing the performance of these methods on various data sets."
- "For spatial tree benchmarks, it's important to use various realistic data sets. In practice, data rarely looks like a uniform distribution, so running benchmarks on such a distribution will not lead to accurate expectations of the algorithm performance."
- "I recently submitted a scikit-learn pull request containing a brand new ball tree and kd-tree for fast nearest neighbor searches in python."
- "leaf_size: leaf_size not in kwargs: kwargs['leaf_size'] = 15; if 'k' not in kwargs: kwargs['k'] = 5" (build vs query tradeoff).

## The single fact
**Spatial search useskd-tree or ball-tree to make neighbor queries tractable: KDTree hyperplanes for Euclidean distance, BallTree any-metric via triangle inequality, cKDTree for cheap NumPy-scale queries, and leaf_size/k as the tuning knobs.**

## Source list
1. `scipy-ckdtree.md` — kd-tree for quick nearest-neighbor lookup, sliding midpoint, query semantics
2. `sklearn-neighbors.md` — KDTree (Euclidean) vs BallTree (any metric)
3. `vanderplas-benchmark.md` — cKDTree vs KDTree vs BallTree, leaf_size, k, data sets
