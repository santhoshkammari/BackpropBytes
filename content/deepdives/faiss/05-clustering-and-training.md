# 05. Clustering and training: k-means and its fast variants

> Scope: `faiss/Clustering.*`, `faiss/Emeans.*`, `faiss/SuperKMeans.*`, `faiss/impl/ClusteringHelpers.*`, `faiss/impl/ClusteringInitialization.*`, `faiss/impl/kmeans1d.*`, `faiss/impl/optimal_kmeans/`. Source: FAISS commit e280b7c.

## In one picture

```mermaid
flowchart TD
    X["training vectors n x d"] --> SUB["subsample to max_points_per_centroid * k"]
    SUB --> INIT["initialize centroids"]
    INIT --> R["random sample"]
    INIT --> KP["k-means++"]
    INIT --> MC2["AFK-MC2"]
    R --> ITER["iteration: assign, count, update"]
    KP --> ITER
    MC2 --> ITER
    ITER --> SPLIT["split empty and small clusters"]
    SPLIT --> POST["post-process: spherical, int centroids"]
    POST --> STOP{"converged or niter?"}
    STOP -->|"no"| ITER
    STOP -->|"yes"| C["centroids k x d"]
    C --> PQ["ProductQuantizer training"]
    C --> IVF["IVF coarse quantizer training"]
    C --> AQ["Residual and additive quantizer training"]
    ALT["Emeans: mini-batch with EMA"] --> C
    ALT2["SuperKMeans: GEMM on d_prime dims plus pruning"] --> C
```

Almost every learnable structure in FAISS is a k-means problem. PQ learns one small k-means per subspace. IVF learns a coarse quantizer over the whole space. Residual quantizers learn a k-means per residual level. So the clustering code is training infrastructure, not an index feature.

## What this part does

`Clustering` implements Lloyd's algorithm on top of an arbitrary `Index`: the index holds the centroids and assigns points. This indirection lets the same trainer run on CPU, on GPU (`GpuIndexFlat`), or on a quantized index.

The parameters (`ClusteringParameters`) control:

| Field | Default | Meaning |
|---|---|---|
| `niter` | 25 | Lloyd iterations. |
| `nredo` | 1 | Restarts; keep the run with the best objective. |
| `verbose` | false | Print per-iteration stats. |
| `spherical` | false | L2-normalize centroids after each update (inner-product clustering). |
| `int_centroids` | false | Round centroid coordinates to integers. |
| `update_index` | false | Re-train the assignment index after each iteration. |
| `frozen_centroids` | false | Use the given centroids and never move them. |
| `min_points_per_centroid` | 39 | Warn below this many points per centroid. |
| `max_points_per_centroid` | 256 | Subsample the training set to at most `k * this` rows. |
| `seed` | 1234 | RNG seed; negative means time-based. |
| `decode_block_size` | 32768 | Batch size when decoding encoded training data. |
| `check_input_data_for_NaNs` | true | Reject NaN/Inf inputs. |
| `use_faster_subsampling` | false | Faster splitmix64 sampling, may repeat a point. |
| `init_method` | `RANDOM` | `RANDOM`, `KMEANS_PLUS_PLUS` or `AFK_MC2`. |
| `afkmc2_chain_length` | 50 | Chain length for AFK-MC2. |
| `early_stop_threshold` | 0 | Stop when the objective stops improving enough. |
| `use_super_kmeans` | false | Let IVF training use `SuperKMeans`. |
| `use_emeans`, `emeans_nepochs` | false, 3 | Let IVF training use `Emeans` for a number of passes. |

The output is `centroids` (`k * d` floats) plus `iteration_stats`, a vector of `ClusteringIterationStats { obj, time, time_search, imbalance_factor, nsplit }`.

## File map

| Path | What it does |
|---|---|
| `Clustering.h` / `.cpp` | `ClusteringParameters`, `Clustering`, `Clustering1D`, `ProgressiveDimClustering*`, `kmeans_clustering()` convenience function. |
| `Emeans.h` / `.cpp` | Mini-batch k-means with EMA centroid updates, cost-based cluster revival, streaming `begin`/`accumulate`/`update`/`end_epoch`/`finalize`. |
| `SuperKMeans.h` / `.cpp` | Faster k-means for large k: rotated space, GEMM on `d_prime` dims, ADSampling pruning, chi-squared bound controller. |
| `impl/ClusteringHelpers.h` / `.cpp` | Seed resolution, subsampling, split of large clusters, centroid update helpers. |
| `impl/ClusteringInitialization.h` / `.cpp` | `ClusteringInitMethod` and `ClusteringInitialization::init_centroids()` for RANDOM, KMEANS_PLUS_PLUS, AFK_MC2. |
| `impl/kmeans1d.h` / `.cpp` | Exact 1D k-means by dynamic programming with the SMAWK algorithm. |
| `impl/optimal_kmeans/` | Exact k-means for small/compressed cases (`OptimalKMeans`, `OptimalKMeansCompressed`, `BlockCombiner`). |

## How it works, step by step

### 1. Preparing the training set

`Clustering::train(n, x, index, weights)` first checks the input for NaNs (if enabled) and resolves the seed (`get_actual_rng_seed`: negative seeds become a high-resolution clock value). Then it subsamples: if `n > k * max_points_per_centroid`, it picks `k * max_points_per_centroid` rows at random. This bounds training cost and is why FAISS can train on a small sample of a huge dataset. `use_faster_subsampling` chooses the faster splitmix64 sampler, which may pick duplicates.

If `n < k * min_points_per_centroid`, FAISS warns; fewer than one point per centroid throws.

### 2. Initialization

`ClusteringInitialization(d, k).init_centroids(n, x, centroids)` fills the starting centroids:

- **RANDOM**: pick k rows uniformly. O(k), the historical default.
- **KMEANS_PLUS_PLUS**: pick the first center at random, then each next center with probability proportional to the squared distance to the nearest chosen center. O(nkd), better quality.
- **AFK-MC2**: a Markov-chain Monte Carlo approximation of k-means++: O(nd) preprocessing plus O(m k² d) for the chain. Controlled by `afkmc2_chain_length`.

If the caller passes non-empty `centroids` to `train`, they are used as initialization instead (`frozen_centroids` keeps them fixed).

```mermaid
flowchart TD
    X["n training points"] --> C1["pick the first centroid at random"]
    C1 --> D2["squared distance of every point to the nearest chosen centroid"]
    D2 --> SAMP["sample the next centroid, probability proportional to that distance"]
    SAMP --> MORE{"k centroids chosen?"}
    MORE -->|"no"| D2
    MORE -->|"yes"| OUT["initial centroids k x d"]
    OUT --> LLOYD["Lloyd iterations take over"]
```

### 3. The Lloyd iteration

Each iteration:

1. Add the current centroids to the assignment index (unless `frozen_centroids`).
2. Search the index for each training point: one nearest centroid per point. The index returns distances and labels.
3. Compute the objective: sum of distances, plus the imbalance factor (a measure of how uneven the cluster sizes are).
4. Count points per centroid, sum the coordinates per centroid, and divide to get new centroids.
5. **Split** clusters that are empty or too small: the biggest cluster is split, its centroid is perturbed, and `nsplit` is incremented.
6. `post_process_centroids()`: optional L2 normalization (`spherical`) and integer rounding (`int_centroids`).
7. Record `ClusteringIterationStats` (objective, time, search time, imbalance, splits).
8. Stop if the objective stops improving (the `early_stop_threshold` rule) or after `niter`.

With `nredo > 1` the whole run repeats and the best objective wins.

### 4. Training on encoded or fp16 data

`train_encoded(nx, x_in, codec, index, weights)` runs the same loop when the training vectors are already codes: the codec decodes each block (`decode_block_size`) to floats before assignment. `train_ex(n, x, numeric_type, index, weights)` handles Float32 and Float16. For Float16 it keeps the data as half precision through the NaN check, subsampling, initialization and centroid updates, and passes fp16 blocks to `index.search_ex`, which either consumes them natively or widens them (section 02). Centroids stay fp32.

### 5. One-dimensional exact clustering

`Clustering1D::train_exact(n, x)` solves the 1D problem exactly. `kmeans1d(x, n, nclusters, centroids)` uses dynamic programming over sorted values with the SMAWK algorithm for row minima of a monotone matrix. It returns the imbalance factor. This is used by norm quantizers in additive quantization, where the norm is a single number.

### 6. Progressive-dimension clustering

`ProgressiveDimClustering` clusters in increasing dimension: 1, then more, up to `d`, each step warm-starting from the previous centroids. Optionally it applies PCA first (`apply_pca`). A `ProgressiveDimIndexFactory` creates the index for each dimension. Residual quantizer training uses it by default (`Train_progressive_dim`), because clustering a 768-dimensional residual directly is slow and prone to poor local minima.

### 7. E-means: mini-batch k-means with EMA updates

`Emeans` is a C++ port of the Python `NumpyEmeans` in `contrib/e_means`. It is a mini-batch algorithm:

- `nepochs` passes over the data (fractional allowed; `2.3` means rows `{n, 0.3 n, n}`).
- Each batch: assign its rows to the nearest centroids, then update centroids with an exponential moving average (EMA): `c = (1 - alpha) c + alpha * batch_mean`, with `alpha` decaying from `alpha0`.
- `batch_law` (`AUTO`, `THROUGHPUT`, `QUALITY`) picks the batch size; `batch_size` and `alpha0` can be set directly.
- `unused_threshold`: negative means cost-based revival (move cheap centroids to split the clusters with the longest axes), 0 disables revival, positive splits heavy clusters when a cluster's mass is below that fraction of the mean.
- `spherical` normalizes, `capture_assignments` stores the last pass's labels.

The streaming API (`begin`, `accumulate`, `update`, `end_epoch`, `finalize`) lets a caller feed data it does not hold in memory. The recipe (`EmeansRecipe`) holds the batch size, `alpha0`, epoch row counts and total steps.

The claim from the README is that e-means reaches a lower loss in about one tenth of the epochs. That is a benchmark claim from the project, not measured here.

### 8. SuperKMeans: big-k k-means for embeddings

`SuperKMeans` follows "A Super Fast K-means for Indexing Vector Embeddings" (Kuffo, Hepkema, Boncz). It targets the case that matters for IVF on modern embeddings: `k >= 1024`, `d >= 128`, dense float, L2 or spherical inner product.

The trick is pruning. In a randomly rotated space, the first iteration runs full GEMM over all `d` dimensions. Later iterations run GEMM only over the first `d_prime` dimensions, then use ADSampling (asymmetric distance sampling) to progressively check the remaining dimensions. A chi-squared bound decides when a candidate can be pruned. The controller adapts `d_prime` per iteration: if the pruning rate is above `pruning_target_high`, shrink `d_prime` (the bound is too loose); below `pruning_target_low`, grow it. `d_prime_min` floors it, because the bound is unvalidated below that.

Parameters: `d_prime_fraction` (0.125), `pdx_block_size` (64), `ad_epsilon_factor` (1), `pruning_target_low`/`high` (0.95/0.97), `d_prime_adjust` (0.2), `d_prime_min` (16), `x_batch` (4096), `y_batch` (1024), `omp_chunk` (8). Centroids are returned un-rotated.

### 9. Where training is called

- `ProductQuantizer::train` calls `Clustering` once per sub-space (section 04).
- `IndexIVF::train` trains the coarse quantizer (often a flat index) with `Clustering`, then trains the per-list codec on residuals.
- `ResidualQuantizer::train` uses `ProgressiveDimClustering` per level.
- `IndexHNSW` needs no training; graph indexes are built from data directly.
- `AdditiveQuantizer::train_norm` uses 1D clustering for the norm codebook.

## Key data structures

| Name | Header | Main fields |
|---|---|---|
| `ClusteringParameters` | `Clustering.h` | `niter`, `nredo`, `spherical`, `int_centroids`, `update_index`, `frozen_centroids`, `min_points_per_centroid`, `max_points_per_centroid`, `seed`, `decode_block_size`, `init_method`, `afkmc2_chain_length`, `early_stop_threshold`, `use_super_kmeans`, `use_emeans`, `emeans_nepochs`. |
| `Clustering` | `Clustering.h` | `d`, `k`, `centroids`, `iteration_stats`; `train`, `train_encoded`, `train_ex`. |
| `ClusteringIterationStats` | `Clustering.h` | `obj`, `time`, `time_search`, `imbalance_factor`, `nsplit`. |
| `ProgressiveDimClustering` | `Clustering.h` | Adds `progressive_dim_steps`, `apply_pca`; `train(n, x, factory)`. |
| `EmeansParameters` | `Emeans.h` | `nepochs`, `batch_law`, `batch_size`, `alpha0`, `unused_threshold`, `max_points_per_centroid`, `seed`, `spherical`, `capture_assignments`. |
| `EmeansRecipe` | `Emeans.h` | `batch_size`, `alpha0`, `epoch_rows`, `total_steps`. |
| `SuperKMeansParameters` | `SuperKMeans.h` | `d_prime_fraction`, `pdx_block_size`, `ad_epsilon_factor`, pruning targets, `x_batch`, `y_batch`, `omp_chunk`. |
| `ClusteringInitialization` | `ClusteringInitialization.h` | `d`, `k`, `method`, `seed`, `afkmc2_chain_length`. |

## Pseudocode

```text
# Clustering::train, simplified from Clustering.cpp
train(n, x, index, weights):
    check NaNs; seed = resolve(seed)
    if n > k * max_points_per_centroid: subsample x to k * max_points_per_centroid
    for redo in 0 .. nredo-1:
        if centroids empty: init_centroids(n, x, centroids)   # RANDOM, ++, MC2
        for it in 0 .. niter-1:
            if not frozen: index.reset(); index.add(k, centroids)
            index.search(n, x, 1, dis, assign)
            obj = sum(dis); imbalance = ...
            for each centroid j: count[j], sum[j] = accumulate points assigned to j
            centroids = sum[j] / max(count[j], 1)
            split clusters with count < threshold (perturb and retry)
            post_process_centroids()       # spherical, int rounding
            record stats; if converged: break
        keep the best run by obj

# Emeans batch update, simplified
update(batch):
    assign batch rows to centroids
    for each centroid j with m points in batch:
        mu = mean of those points
        centroids[j] = (1 - alpha) * centroids[j] + alpha * mu
    alpha = decay(alpha, step)

# kmeans++ init, simplified
init_centroids(n, x, centroids):
    centroids[0] = x[random]
    for j in 1 .. k-1:
        p[i] = min over chosen centers of ||x[i] - c||^2
        pick i with probability p[i] / sum(p)
        centroids[j] = x[i]
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `niter`, `nredo` | `ClusteringParameters` | Effort and restarts. |
| `max_points_per_centroid`, `min_points_per_centroid` | same | Subsampling and warnings. |
| `init_method`, `afkmc2_chain_length` | same | Initialization quality and cost. |
| `spherical`, `int_centroids`, `frozen_centroids` | same | Post-processing and fixed centroids. |
| `early_stop_threshold` | same | Earlier stopping. |
| `seed` | same | Reproducibility; negative = time-based. |
| `use_super_kmeans` | same | IVF training uses SuperKMeans. |
| `use_emeans`, `emeans_nepochs` | same | IVF training uses e-means. |
| `EmeansParameters::batch_law`, `batch_size`, `alpha0`, `unused_threshold` | `Emeans.h` | E-means speed and quality. |
| `SuperKMeansParameters::*` | `SuperKMeans.h` | Pruning and batching of the fast k-means. |

## How it connects

- **Downward:** clustering uses `Index` (02) for assignment, distance kernels and SIMD (01), and sub-sampling helpers.
- **Upward:** PQ (04), residual/additive quantizers (04), IVF coarse quantizers (07), and HNSW's optional quantizers all train with it.
- **Sideways:** the GPU layer (12) has `GpuClustering`, a CUDA version of the same Lloyd loop; the Python `contrib` layer (11) has the e-means reference implementation.

## Not confirmed

- The exact split heuristic (which cluster is chosen to split, and by how much its centroid moves) was read only at a high level in `Clustering.cpp`.
- The e-means speed claim ("one tenth of the epochs") comes from the project README; I did not benchmark it.
- The SuperKMeans chi-squared bound details are summarized from its header comments, not derived from the paper.
- `optimal_kmeans/` is listed but not read; it serves exact small-scale k-means cases.
