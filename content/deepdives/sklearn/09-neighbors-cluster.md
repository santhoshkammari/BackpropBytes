# 09. Neighbors and clustering

> Scope: `sklearn/neighbors/` and `sklearn/cluster/`. Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["X"] --> B{"supervised or not?"}
    B -->|"neighbors"| C["NeighborsBase._fit"]
    C --> D{"algorithm"}
    D -->|"kd_tree"| E["KDTree"]
    D -->|"ball_tree"| F["BallTree"]
    D -->|"brute"| G["pairwise distances"]
    E --> H["kneighbors / radius_neighbors"]
    F --> H
    G --> H
    H --> I["KNeighborsClassifier: vote"]
    H --> J["KNeighborsRegressor: mean"]
    B -->|"clustering"| K["KMeans / DBSCAN / Agglomerative / HDBSCAN / MeanShift / Spectral"]
    K --> L["labels_ and cluster centers / components"]
```

Both modules work from distances. Neighbors use distances to predict a label from
nearby points. Clustering uses distances to group points.

## What this part does

**`sklearn/neighbors/`**: `NearestNeighbors`, `KNeighborsClassifier`,
`KNeighborsRegressor`, `RadiusNeighbors*`, `KNeighborsTransformer`,
`LocalOutlierFactor`, `NearestCentroid`, `KernelDensity`. `_base.py` holds the shared
`NeighborsBase`, `KNeighborsMixin`, `RadiusNeighborsMixin`.

**`sklearn/cluster/`**: `KMeans`, `MiniBatchKMeans`, `BisectingKMeans`, `DBSCAN`,
`HDBSCAN`, `OPTICS`, `AgglomerativeClustering`, `FeatureAgglomeration`,
`MeanShift`, `SpectralClustering`, `SpectralBiclustering`, `Birch`,
`AffinityPropagation`.

**Inputs:** `X` (dense, sparse, or a precomputed distance matrix), `y` for the
supervised neighbors, `sample_weight` in some estimators.

**Outputs:** `labels_`, `cluster_centers_`, `core_sample_indices_`, or a prediction per row.

## File map

| Path | What it does |
|---|---|
| `neighbors/_base.py` | `NeighborsBase._fit`, `_check_algorithm_metric`, `KNeighborsMixin.kneighbors`, `RadiusNeighborsMixin.radius_neighbors`. |
| `neighbors/_classification.py` | `KNeighborsClassifier`, `RadiusNeighborsClassifier`. |
| `neighbors/_regression.py` | `KNeighborsRegressor`, `RadiusNeighborsRegressor`. |
| `neighbors/_unsupervised.py` | `NearestNeighbors`. |
| `neighbors/_lof.py` | `LocalOutlierFactor`. |
| `cluster/_kmeans.py` | `kmeans_plusplus`, `k_means`, `_kmeans_single_lloyd`, `_kmeans_single_elkan`, `KMeans`, `MiniBatchKMeans`. |
| `cluster/_dbscan.py` | `DBSCAN` and the `dbscan` function; `dbscan_inner` comes from Cython. |
| `cluster/_agglomerative.py` | `ward_tree`, `linkage_tree`, `_hc_cut`, `AgglomerativeClustering`. |
| `cluster/_hdbscan/` | `HDBSCAN`, mutual reachability, minimum spanning tree, condensed tree. |
| `cluster/_mean_shift.py` | `MeanShift`, `estimate_bandwidth`, `mean_shift`. |
| `cluster/_spectral.py` | `SpectralClustering`, `spectral_clustering`, `discretize`. |
| `cluster/_bisect_k_means.py` | `BisectingKMeans`. |

## How it works, step by step

### 1. Neighbors: choose an index, then query it

`NeighborsBase._fit`:
1. `validate_data(self, X)`; `_check_algorithm_metric` verifies the metric is valid for
   the chosen algorithm.
2. If `X` is already a `BallTree`/`KDTree`, reuse it.
3. `metric="precomputed"`: `_check_precomputed` makes it square.
4. Sparse input: only `brute` is possible, with a warning; it checks the metric against
   `VALID_METRICS_SPARSE["brute"]`.
5. `algorithm="auto"` picks:
   - `brute` if the metric is precomputed, `n_features > 15`, or `n_neighbors >= n_samples/2`;
   - `kd_tree` if the metric is in `VALID_METRICS["kd_tree"]` (Minkowski family);
   - `ball_tree` if the metric is in `VALID_METRICS["ball_tree"]` or is callable;
   - `brute` otherwise.
6. It builds `KDTree(X, leaf_size, metric=...)`, `BallTree(...)`, or leaves `_tree = None`
   for brute force. `_fit_method` records the choice.

`KNeighborsMixin.kneighbors(X, n_neighbors, return_distance)`:
- if the index is a tree: `tree.query(X, k=n_neighbors)`;
- if it is brute force: chunk the rows (`_pairwise_distances_reduction` with
  `ArgKmin`), keeping only the k smallest distances per row;
- it always returns sorted distances and indices, and `_y` is indexed with those
  indices for prediction.

`KNeighborsClassifier.predict` takes the neighbor labels, weights them
(`"uniform"` or `"distance"`: `1 / d`), and picks the class with the highest total.
`KNeighborsRegressor` averages the weighted targets. `weights="distance"` uses
`_get_weights`.

```mermaid
flowchart TD
    A["kneighbors(X, k)"] --> B{"_fit_method"}
    B -->|"kd_tree"| C["KDTree.query: prune by bounding boxes"]
    B -->|"ball_tree"| D["BallTree.query: prune by ball radius"]
    B -->|"brute"| E["chunked pairwise distances"]
    E --> F["ArgKmin: keep k smallest per row"]
    C --> G["distances, indices"]
    D --> G
    F --> G
    G --> H["_y[indices]"]
    H --> I{"weights"}
    I -->|"uniform"| J["majority vote or mean"]
    I -->|"distance"| K["weight by 1 / distance"]
    J --> L["predict"]
    K --> L
```

`LocalOutlierFactor` is neighbors plus a density ratio: reachability distance,
local reachability density, then the negative outlier factor.

### 2. KMeans: Lloyd's algorithm, and Elkan's shortcut

`KMeans.fit`:
1. Validate `X`, `sample_weight`; `n_threads` from `n_jobs`.
2. `_check_params`: `n_init` (`"auto"` → 1 for k-means++, 10 for random init),
   `init`, `max_iter`, `tol`, `algorithm` (`"lloyd"` or `"elkan"`).
3. For each of the `n_init` runs: init centers (`k-means++` or random rows), run
   `_kmeans_single_lloyd` or `_kmeans_single_elkan`, keep the run with the lowest inertia.
4. `_tol` converts `tol` to an absolute value: `tol * mean(var(X, axis=0))`.
5. Store `cluster_centers_`, `labels_`, `inertia_`, `n_iter_`.

`_kmeans_single_lloyd`:
```python
for i in range(max_iter):
    lloyd_iter(X, sample_weight, centers, centers_new, weight_in_clusters, labels, center_shift)
    centers, centers_new = centers_new, centers
    if array_equal(labels, labels_old): break        # strict convergence
    if sum(center_shift**2) <= tol: break             # tolerance
```
`lloyd_iter_chunked_dense` (Cython, OpenMP) assigns each row to its closest center and
accumulates the weighted sums. `centers_new = sums / weights`.

`_kmeans_single_elkan` keeps the triangle inequality bounds (`upper_bound`,
`lower_bound`) and the center distances, and skips most distance computations when
the bounds prove the assignment cannot change.

`kmeans_plusplus`: pick the first center at random, then pick each next center with
probability proportional to its squared distance to the nearest chosen center.
`MiniBatchKMeans` runs the same loop on small batches, with `_mini_batch_step` and
`n_reassign_ratio` handling drift.

### 3. DBSCAN: density reachability

`DBSCAN.fit`:
1. `neighbors_model = NearestNeighbors(radius=self.eps, ...)`, `fit(X)`.
2. `neighborhoods = radius_neighbors(X, return_distance=False)`: for every point, the
   indices within `eps`.
3. `n_neighbors` = count (or the sum of `sample_weight`) per point.
4. `core_samples = n_neighbors >= min_samples` (a `uint8` mask).
5. `dbscan_inner(core_samples, neighborhoods, labels)`: a Cython union-find style
   flood fill. Every core point starts a cluster; its neighbors are added, and core
   neighbors expand further. Border points join a cluster but do not expand. Points
   that never join stay `-1` (noise).
6. `core_sample_indices_`, `labels_`, `components_ = X[core]`.

### 4. Agglomerative clustering: merge bottom-up

`AgglomerativeClustering`:
- `linkage="ward"`: `ward_tree(X, connectivity)` on Euclidean distance.
- other linkages (`"complete"`, `"average"`, `"single"`): `linkage_tree`.
Both compute a distance matrix or use the sparse connectivity, then merge the closest
pair (`n_clusters=None` grows fully). The result is a `children` matrix and `distances`
of merges.
`_hc_cut(n_clusters, children, n_leaves)` cuts the tree at the requested number of
clusters, and `labels_` is the cut.
`connectivity` (a sparse graph) limits merges to neighbors in the graph.

### 5. HDBSCAN, MeanShift, Spectral

- `HDBSCAN`: builds the mutual reachability graph, computes its minimum spanning tree
  (`_hdbscan_brute` or `_hdbscan_prims`), converts it to a single-linkage tree
  (`remap_single_linkage_tree`), then condenses the tree by cluster size and extracts
  the most stable clusters.
- `MeanShift`: for each seed, iteratively moves to the weighted mean of its
  neighborhood (`_mean_shift_single_seed`) until the shift is small; similar modes are
  merged (`get_bin_seeds`).
- `SpectralClustering`: builds an affinity matrix, computes the Laplacian,
  `spectral_embedding` takes the smallest eigenvectors, and `discretize` (k-means or
  `cluster_qr`) turns them into labels.

## Key data structures

| Class / attribute | Main fields | Meaning |
|---|---|---|
| `NeighborsBase` | `n_neighbors`, `radius`, `algorithm`, `metric`, `leaf_size`, `_fit_X`, `_tree`, `_fit_method` | Shared neighbor index. |
| `KDTree` / `BallTree` | `data`, `idx_array`, `node_data`, `node_bounds` | Spatial index; query returns distance and index. |
| `KMeans` | `n_clusters`, `init`, `n_init`, `max_iter`, `cluster_centers_`, `labels_`, `inertia_`, `n_iter_` | Centroid model. |
| `DBSCAN` | `eps`, `min_samples`, `labels_`, `core_sample_indices_`, `components_` | Density model. |
| `AgglomerativeClustering` | `n_clusters`, `linkage`, `metric`, `connectivity`, `children_`, `distances_`, `labels_` | Merge tree. |
| `HDBSCAN` | `min_cluster_size`, `min_samples`, `labels_`, `probabilities_`, `centroids_`, `medoids_` | Hierarchical density model. |
| `SpectralClustering` | `n_clusters`, `affinity`, `n_neighbors`, `labels_`, `affinity_matrix_` | Graph-cut model. |

## Pseudocode

Simplified DBSCAN:

```python
def fit(X, eps, min_samples):
    nn = NearestNeighbors(radius=eps).fit(X)
    neighborhoods = nn.radius_neighbors(X, return_distance=False)
    core = array([len(n) >= min_samples for n in neighborhoods])
    labels = full(n_samples, -1)
    cluster = 0
    for i in range(n_samples):
        if labels[i] != -1 or not core[i]:
            continue
        stack = [i]
        labels[i] = cluster
        while stack:
            p = stack.pop()
            for q in neighborhoods[p]:
                if labels[q] == -1:
                    labels[q] = cluster
                    if core[q]:
                        stack.append(q)
        cluster += 1
    return labels
```

Simplified Lloyd:

```python
def _kmeans_single_lloyd(X, sw, centers, max_iter, tol):
    for _ in range(max_iter):
        labels, inertia = assign(X, centers)       # Cython, OpenMP chunks
        new_centers = weighted_mean(X, labels, sw)
        shift = ((new_centers - centers) ** 2).sum()
        centers = new_centers
        if shift <= tol:
            break
    return labels, inertia, centers
```

## Knobs

| Knob | Estimator | Effect |
|---|---|---|
| `n_neighbors` | neighbors | Size of the neighborhood; bigger = smoother. |
| `weights` | `KNeighbors*` | `"uniform"` or `"distance"`. |
| `algorithm`, `leaf_size` | neighbors | Index type and tree leaf size. |
| `metric`, `p` | neighbors, clustering | Distance definition (`"euclidean"`, `"manhattan"`, `"precomputed"`, callable). |
| `n_clusters`, `init`, `n_init`, `max_iter`, `tol` | KMeans | Initialization and stop rules. |
| `algorithm` | KMeans | `"lloyd"` or `"elkan"`. |
| `eps`, `min_samples` | DBSCAN | Neighborhood radius and core threshold. |
| `min_cluster_size` | HDBSCAN | Smallest allowed cluster. |
| `linkage`, `connectivity`, `distance_threshold` | Agglomerative | Merge rule and cut. |
| `bandwidth` | MeanShift | Kernel width (`estimate_bandwidth` helps). |
| `affinity`, `n_neighbors` | Spectral | Graph construction.

## How it connects

- **Estimator API (§01):** all are estimators with `_parameter_constraints` and tags such as `pairwise`.
- **Validation (§02):** `validate_data` and `check_array(accept_sparse="csr")`.
- **Preprocessing (§04):** scaling changes distances, so it changes every result here.
- **Metrics (§12):** `pairwise_distances` is the shared distance engine.
- **Pipelines (§03):** `KMeans` is often used as a feature builder (`KMeansTransformer` via `ClusterMixin.fit_predict`).
- **Decomposition (§10):** spectral clustering uses eigendecomposition; `MiniBatchKMeans` is also used by `MiniBatchDictionaryLearning`.

## Not confirmed

- `OPTICS` and `Birch` are in the folder but not described here. Their internals were not read.
