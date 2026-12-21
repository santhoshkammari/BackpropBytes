# 10. Decomposition and manifold learning

> Scope: `sklearn/decomposition/` and `sklearn/manifold/`. Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["X, n_features high"] --> B{"linear or not?"}
    B -->|"linear"| C["PCA / TruncatedSVD / NMF / FastICA / DictionaryLearning"]
    C --> C1["PCA: SVD of centered X"]
    C --> C2["NMF: W H >= 0, alternate updates"]
    C --> C3["FastICA: maximize non-Gaussianity"]
    B -->|"non-linear"| D["t-SNE / MDS / Isomap / SpectralEmbedding"]
    D --> D1["t-SNE: neighbor probabilities, KL descent"]
    D --> D2["Isomap: kNN graph, geodesic distances, MDS"]
    D --> D3["Spectral: Laplacian eigenvectors"]
    C1 --> E["X_new, n_components low"]
    C2 --> E
    C3 --> E
    D1 --> E
    D2 --> E
    D3 --> E
```

Decomposition finds a lower-dimensional description that keeps the important structure.
Manifold learning assumes the data lies on a curved surface inside the high-dimensional
space and tries to unroll it.

## What this part does

**`sklearn/decomposition/`** (linear, mostly matrix factorization):
`PCA`, `IncrementalPCA`, `KernelPCA`, `TruncatedSVD`, `NMF`, `MiniBatchNMF`,
`FastICA`, `DictionaryLearning`, `MiniBatchDictionaryLearning`, `SparseCoder`,
`SparsePCA`, `MiniBatchSparsePCA`, `FactorAnalysis`, `LatentDirichletAllocation`,
`PLSCanonical`, `CCA`.

**`sklearn/manifold/`** (non-linear embedding):
`TSNE`, `MDS`, `ClassicalMDS`, `Isomap`, `SpectralEmbedding`, `LocallyLinearEmbedding`.

**Inputs:** `X` (dense or sparse; non-negative for NMF and LDA), `n_components`.

**Outputs:** `transform(X)` (the low-dimensional coordinates), `inverse_transform`,
`components_`, `explained_variance_ratio_`, `reconstruction_err_`.

## File map

| Path | What it does |
|---|---|
| `decomposition/_pca.py` | `PCA` and its solver dispatch, `_infer_dimension` (Minka's MLE). |
| `decomposition/_base.py` | `_BasePCA`: `transform`, `inverse_transform`, `get_covariance`, `get_precision`. |
| `decomposition/_truncated_svd.py` | `TruncatedSVD`: SVD without centering, works on sparse data. |
| `decomposition/_nmf.py` | `NMF`, `MiniBatchNMF`, `_fit_coordinate_descent`, `_fit_multiplicative_update`, `_beta_divergence`. |
| `decomposition/_fastica.py` | `FastICA`, `fastica`, `_ica_par`, `_ica_def`, `_sym_decorrelation`. |
| `decomposition/_dict_learning.py` | `DictionaryLearning`, `sparse_encode`, `dict_learning_online`. |
| `decomposition/_kernel_pca.py` | `KernelPCA`. |
| `decomposition/_lda.py` | `LatentDirichletAllocation`. |
| `manifold/_t_sne.py` | `TSNE`, `_joint_probabilities`, `_kl_divergence`, `_gradient_descent`. |
| `manifold/_mds.py` | `MDS`, `smacof`, `_smacof_single`. |
| `manifold/_isomap.py` | `Isomap`. |
| `manifold/_spectral_embedding.py` | `SpectralEmbedding`, `spectral_embedding`. |
| `manifold/_classical_mds.py` | `ClassicalMDS`: eigendecomposition of the double-centered distance matrix. |
| `manifold/_locally_linear.py` | `LocallyLinearEmbedding`, `locally_linear_embedding`, `barycenter_weights`, `null_space`. |

## How it works, step by step

### 1. PCA: center, SVD, keep the top components

`PCA._fit` (`_pca.py`):
1. `validate_data(self, X, dtype=[float64, float32], accept_sparse=("csr", "csc"))`.
2. Sparse input is only allowed with `"arpack"` or `"covariance_eigh"`; `"auto"`
   becomes `"arpack"` for sparse.
3. Solver choice (`svd_solver="auto"`):
   - `"covariance_eigh"` when `n_features < 1000` and `n_samples > 10 * n_features`;
   - `"randomized"` when `X` is larger than 500×500 and `n_components < 0.8 * min(shape)`;
   - else `"full"`.
4. Every solver first computes `X_mean` and centers `X` (except for `TruncatedSVD`).
   - `"full"`: `scipy.linalg.svd(X, full_matrices=False)` → `U, S, Vt`.
   - `"covariance_eigh"`: `X.T @ X`, `scipy.linalg.eigh`, sorted descending → `Vt`
     and `explained_variance_`.
   - `"arpack"`: `scipy.sparse.linalg.svds` for `n_components + 1` values.
   - `"randomized"`: `utils.extmath.randomized_svd(X, n_components, n_oversamples,
     n_iter, power_iteration_normalizer)`.
5. `svd_flip(U, Vt)` fixes the sign so the largest absolute value in each component
   is positive. Without it, results would flip between BLAS builds.
6. `explained_variance_ = S² / (n_samples - 1)`, `explained_variance_ratio_` divides by
   the total variance. `n_components_` can be a number, a variance fraction, or
   `"mle"` (`_infer_dimension`).
7. `components_ = Vt[:n_components]`; `transform(X) = (X - mean_) @ components_.T`,
   optionally divided by `sqrt(explained_variance_)` when `whiten=True`.

### 2. TruncatedSVD and NMF

`TruncatedSVD` is the same SVD but without centering, so it accepts sparse input:
`X ≈ U S Vt`, `components_ = Vt`, `transform(X) = X @ Vt.T`. It is the classic
LSA (latent semantic analysis) step for text.

`NMF` factors `X ≈ W H` with `W, H >= 0`:
- `_initialize_nmf`: `init="random"`, `"nndsvd"`, `"nndsvda"`, `"nndsvdar"` or a matrix.
  NNDSVD starts from the SVD and sets the negative parts to a small value.
- `_fit_multiplicative_update`:
  `H *= (WᵀX) / (WᵀWH + reg)` and `W *= (XHᵀ) / (WHHᵀ + reg)`, for the Frobenius
  (`beta=2`), KL (`beta=1`) or Itakura–Saito (`beta=0`) divergence
  (`_beta_divergence`).
- `_fit_coordinate_descent`: solves each row of `W` (and column of `H`) as a
  non-negative least-squares problem with sub-problems, allowing L1/L2 regularization.
- `solver="cd"` is slower per iteration but converges in fewer iterations; `"mu"` is
  cheap per iteration. `reconstruction_err_` is the final divergence.

### 3. FastICA: find independent components

`fastica(X, n_components, algorithm="parallel"|"deflation", fun="logcosh"|"exp"|"cube")`:
1. Center `X`; optionally whiten: `K = X_white @ eigvecs / sqrt(eigvals)`.
2. Initialize `W` (the unmixing matrix) at random.
3. Repeat until `max_iter` or the tolerance is met:
   - `parallel` (`_ica_par`): update all rows of `W` together:
     `W_new = E[X g(WᵀX)] - E[g'(WᵀX)] W`, then `_sym_decorrelation(W_new)`
     (`W = W @ (WᵀW)^(-1/2)` via eigh, so the components stay orthogonal);
   - `deflation` (`_ica_def`): update one component at a time.
4. Non-linearity `g` is the derivative of `logcosh`, `exp` or `cube`.
5. `components_ = W @ K`; `transform(X) = X @ components_.T`.

### 4. t-SNE: probabilities in, KL divergence out

`TSNE.fit_transform`:
1. `validate_data`; `_check_params_vs_input` sets `perplexity`, `early_exaggeration`,
   `learning_rate`, `n_iter` (`max_iter`), `init`.
2. If `init="pca"` (or `"auto"` with `n_samples >= 10 * perplexity`), the first
   embedding is PCA of `X`.
3. Compute pairwise distances (exact or with `NearestNeighbors` when
   `method="barnes_hut"`).
4. `_joint_probabilities` (exact) or `_joint_probabilities_nn` (neighbors):
   - for each point, binary-search the Gaussian precision `beta` so the entropy
     matches `perplexity` (`_binary_search_perplexity`, Cython);
   - symmetrize: `P = (P + Pᵀ) / 2n`.
5. Initialize the embedding `Y` (random normal, scaled, or PCA).
6. `_gradient_descent(_kl_divergence, Y, ...)`:
   - compute the Student-t affinities `Q` and the KL divergence
     `KL(P || Q) = Σ p log(p/q)`;
   - gradient `4 Σ (p - q) q (y_i - y_j)`; exact, or approximated with the Barnes–Hut
     quad/octree (`_kl_divergence_bh`, angle parameter);
   - per-coordinate gains and momentum, with early exaggeration in the first phase;
   - stop when the gradient norm is small or there is no progress for
     `n_iter_without_progress`.
7. The embedding is stored in `embedding_`, with `kl_divergence_` and `n_iter_`.

```mermaid
flowchart TD
    A["X"] --> B["pairwise distances or NearestNeighbors graph"]
    B --> C["for each point: binary search beta for perplexity"]
    C --> D["P = symmetric joint probabilities"]
    D --> E["init Y: random or PCA"]
    E --> F["compute Q from Student-t kernel"]
    F --> G["KL(P || Q) and gradient"]
    G --> H["gains and momentum update of Y"]
    H --> I{"converged or max_iter?"}
    I -->|"no"| F
    I -->|"yes"| J["embedding_"]
```

### 5. MDS, Isomap, SpectralEmbedding

- `MDS`: `smacof` minimizes the stress `Σ (d_ij - ||y_i - y_j||)²` by majorization:
  each iteration computes distances in the embedding, updates `Y` by a Guttman
  transform, and checks `stress < tol`. `dissimilarity="precomputed"` takes a distance matrix.
- `Isomap`: kNN graph → shortest paths (`utils.graph_shortest_path`, Dijkstra) →
  classical MDS on the geodesic distances.
- `SpectralEmbedding`: builds a graph (kNN, radius, or precomputed affinity),
  computes the normalized Laplacian `L = D - A` (or `D^-1/2 L D^-1/2`),
  takes its smallest eigenvectors (`scipy.linalg.eigh` / `lobpcg`), and drops the
  first one.
- `LocallyLinearEmbedding`: for each point, solves the reconstruction weights from
  its neighbors (`solve` on local Gram matrices), then takes the bottom eigenvectors
  of `(I - W)ᵀ(I - W)`.

## Key data structures

| Class / attribute | Main fields | Meaning |
|---|---|---|
| `PCA` | `n_components`, `svd_solver`, `components_`, `explained_variance_`, `explained_variance_ratio_`, `singular_values_`, `mean_`, `noise_variance_`, `n_components_` | Linear projection. |
| `_BasePCA` | `transform`, `inverse_transform`, `get_covariance`, `get_precision` | Shared API. |
| `NMF` | `n_components`, `init`, `solver`, `beta_loss`, `components_`, `reconstruction_err_`, `n_iter_` | Non-negative factors `W`, `H`. |
| `FastICA` | `n_components`, `algorithm`, `fun`, `whiten`, `components_`, `mixing_`, `n_iter_` | Unmixing matrix. |
| `TSNE` | `perplexity`, `learning_rate`, `n_iter`, `init`, `metric`, `method`, `embedding_`, `kl_divergence_`, `n_iter_` | Embedding and its cost. |
| `MDS` | `n_components`, `metric`, `dissimilarity`, `embedding_`, `stress_`, `n_iter_` | Stress minimization. |
| `Isomap` | `n_neighbors`, `n_components`, `kernel`, `embedding_`, `reconstruction_error_` | Geodesic MDS. |
| `SpectralEmbedding` | `n_components`, `affinity`, `n_neighbors`, `embedding_` | Laplacian eigenvectors. |

## Pseudocode

Simplified PCA:

```python
def _fit(self, X):
    X = validate_data(self, X, dtype=[float64, float32])
    mean = X.mean(axis=0)
    Xc = X - mean
    if solver == "full":
        U, S, Vt = scipy.linalg.svd(Xc, full_matrices=False)
    elif solver == "covariance_eigh":
        eigvals, Vt = scipy.linalg.eigh(Xc.T @ Xc)
        order = eigvals.argsort()[::-1]
        S = sqrt(maximum(eigvals[order], 0))
        Vt = Vt[:, order].T
    elif solver == "randomized":
        U, S, Vt = randomized_svd(Xc, n_components, n_oversamples, n_iter)
    U, Vt = svd_flip(U, Vt)
    self.components_ = Vt[:n_components]
    self.explained_variance_ = (S[:n_components] ** 2) / (n_samples - 1)
    self.mean_ = mean
```

Simplified t-SNE:

```python
def fit_transform(self, X):
    X = validate_data(self, X)
    distances = pairwise_distances(X)
    P = joint_probabilities(distances, perplexity)      # binary search beta, symmetrize
    Y = pca_init(X) if init == "pca" else random_init(X, n_components)
    Y = gradient_descent(
        objective=lambda Y: kl_divergence(P, Y, degrees_of_freedom),
        p0=Y, max_iter=n_iter, learning_rate=learning_rate,
        momentum=0.8, n_iter_without_progress=300)
    return Y
```

## Knobs

| Knob | Estimator | Effect |
|---|---|---|
| `n_components` | all | Output dimension; `0 < f < 1` keeps a variance fraction in PCA. |
| `svd_solver`, `whiten`, `iterated_power`, `n_oversamples` | PCA | Exact, randomized or ARPACK; whitening. |
| `init`, `solver`, `beta_loss`, `alpha_W`, `alpha_H`, `l1_ratio` | NMF | Starting point, update rule, divergence and regularization. |
| `fun`, `algorithm`, `whiten`, `max_iter`, `tol` | FastICA | Non-linearity, parallel or deflation, whitening. |
| `perplexity`, `learning_rate`, `n_iter`, `early_exaggeration`, `method`, `angle`, `init` | TSNE | Neighborhood size and optimization. |
| `n_neighbors`, `n_components`, `metric` | Isomap, SpectralEmbedding, LLE | Graph shape and distance. |
| `metric`, `dissimilarity`, `n_init` | MDS | Whether input is distances and how many restarts. |

## How it connects

- **Estimator API (§01):** decomposers are transformers; `fit_transform` is often the real method.
- **Validation (§02):** sparse acceptance depends on the solver.
- **Preprocessing (§04):** PCA is often applied after `StandardScaler`; NMF needs non-negative input.
- **Neighbors and clustering (§09):** t-SNE and SpectralEmbedding use the neighbor graph; KMeans is the discretization step of spectral clustering.
- **Pipelines (§03):** PCA is a standard step before a classifier.
- **Model selection (§05):** `n_components` is usually tuned by downstream score.

## Not confirmed

- `IncrementalPCA`, `KernelPCA`, `FactorAnalysis`, `LatentDirichletAllocation` and `PLSCanonical` are listed in the folder but not described here; their code was not read in depth.
