# 15. The full scikit-learn source tree

> Source: scikit-learn commit 3426b1c. Counts are `.py` files and lines, measured with `find` and `wc`.

## How to read this tree

- Each line is one folder or file. The text after `#` says what it does, in a few words.
- `→ §05` means section 05 of this guide explains that part in depth.
- `[N py, L lines]` gives the number of Python files and their total lines in that folder (all levels below it).
- Cython files (`.pyx`, `.pyx.tp`) are counted separately; they hold the compiled inner loops.
- Read top to bottom: the package layout mirrors the user-facing API.

## Repository top level

The Python package `sklearn/` holds 677 `.py` files (about 542k lines), plus 66 Cython sources (51 `.pyx`, 15 `.pyx.tp`) and 23 `.pxd` headers.

```text
scikit-learn/  (repo root, commit 3426b1c)
├── sklearn/              # the Python package: estimators, algorithms, Cython kernels  [677 py, ~542k lines]
├── doc/                  # Sphinx docs: user guide, API reference, examples, themes
├── examples/             # runnable examples, one folder per topic (classification/, cluster/, ...)
├── benchmarks/           # performance benchmarks (asv_benchmarks/ is the airspeed velocity suite)
├── build_tools/          # CI, packaging and lint scripts
├── maint_tools/          # release and maintenance scripts
├── pyproject.toml        # build (meson-python), dependencies, lint and test config
├── meson.build           # top-level build definition
├── Makefile              # shortcuts for common developer tasks
├── README.rst, CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md, COPYING (BSD-3)
├── CITATION.cff          # how to cite the project
└── AGENTS.md             # notes for coding agents working in the repo (content, not runtime)
```

The native code is not a separate `csrc/` folder like in vLLM. Each subpackage keeps its Cython next to the Python that calls it: `tree/_tree.pyx`, `cluster/_k_means_lloyd.pyx`, `linear_model/_cd_fast.pyx`, `svm/_libsvm.pyx`, `metrics/_pairwise_distances_reduction/`.

## The sklearn/ package, folder by folder

| Folder | Size | What it does | Section |
|---|---|---|---|
| `utils/` | 103 py, 47,103 lines | Validation, tags, indexing, sparse helpers, parallel helpers, Array API, metadata routing. | §01, §02 |
| `linear_model/` | 40 py, 42,814 lines | Least squares, ridge, logistic, Lasso/ElasticNet, SGD, GLMs. | §06 |
| `metrics/` | 40 py, 38,730 lines | Classification, regression, ranking metrics; scorers; pairwise distances. | §12 |
| `ensemble/` | 37 py, 28,918 lines | Forests, gradient boosting, histogram boosting, AdaBoost, voting, stacking. | §08 |
| `model_selection/` | 15 py, 21,249 lines | Splitters, cross-validation, grid/random search, curves. | §05 |
| `preprocessing/` | 17 py, 19,687 lines | Scalers, encoders, polynomial features, discretization, labels. | §04 |
| `cluster/` | 30 py, 16,716 lines | KMeans, MiniBatch, DBSCAN, HDBSCAN, agglomerative, mean shift, spectral. | §09 |
| `decomposition/` | 23 py, 15,678 lines | PCA, TruncatedSVD, NMF, ICA, dictionary learning, LDA, factor analysis. | §10 |
| `datasets/` | 48 py, 14,318 lines | Toy loaders, OpenML/remote fetchers, synthetic generators. | §13 |
| `neighbors/` | 22 py, 10,702 lines | Neighbor search (brute, KDTree, BallTree), classifiers, regressors, LOF. | §09 |
| `tree/` | 13 py, 9,295 lines | Decision trees, Cython builder/splitter/criterion. | §07 |
| `inspection/` | 14 py, 7,761 lines | Permutation importance, partial dependence, displays. | §13 |
| `feature_selection/` | 17 py, 7,576 lines | SelectKBest, RFE, L1/from-model, mutual information. | §14 (brief) |
| `manifold/` | 14 py, 6,843 lines | t-SNE, MDS, Isomap, spectral embedding, LLE. | §10 |
| `feature_extraction/` | 11 py, 6,294 lines | Text vectorizers, dict vectorizer, hashing, image patches. | §13 |
| `gaussian_process/` | 9 py, 5,736 lines | GP regressor/classifier and kernels. | §14 |
| `callback/` | 19 py, 5,483 lines | Callback support (`callback_management_context`). | §01, §14 |
| `svm/` | 8 py, 5,400 lines | libsvm/liblinear bindings and classes. | §11 |
| `impute/` | 9 py, 5,394 lines | Simple, KNN and iterative imputers. | §04 |
| `compose/` | 6 py, 5,298 lines | ColumnTransformer, TransformedTargetRegressor. | §03 |
| `covariance/` | 11 py, 5,045 lines | Empirical, shrunk, robust and graphical-lasso covariance. | §14 |
| `mixture/` | 8 py, 4,682 lines | Gaussian mixtures, Bayesian Gaussian mixture. | §14 |
| `neural_network/` | 10 py, 4,349 lines | MLP classifier/regressor, Bernoulli RBM. | §14 |
| `_loss/` | 6 py, 3,871 lines | Loss classes (squared, binomial, multinomial, Tweedie) used by GLMs. | §06 |
| `semi_supervised/` | 6 py, 1,877 lines | Label propagation/spreading, self-training. | §14 |
| `cross_decomposition/` | 4 py, 1,777 lines | PLS, CCA. | §14 |
| `frozen/` | 4 py, 387 lines | `FrozenEstimator`. | §14 |
| `experimental/` | 8 py, 187 lines | Experimental feature switches. | §14 |
| `externals/` | 75 py, 15,706 lines | Vendored code (`array_api_compat`, `_packaging`, `_scipy`) that must not depend on the outside. | §02 |
| `tests/` | 28 py, 18,427 lines | Cross-cutting tests (common estimator checks, config, docs). | §01, §02 |
| `_build_utils/` | 3 py, 78 lines | Build helpers (version, templating). | — |
| `__check_build/` | 1 py, 54 lines | Friendly error if the compiled extensions are missing. | §07 |

## Top-level modules (sklearn/*.py)

18 files, 15,848 lines.

```text
sklearn/
├── base.py                    # BaseEstimator, mixins, clone, is_classifier, _fit_context  → §01
├── pipeline.py                # Pipeline, FeatureUnion, make_pipeline, make_union         → §03
├── _config.py                 # get_config, set_config, config_context                    → §13
├── exceptions.py              # NotFittedError, ConvergenceWarning, DataConversionWarning → §01
├── naive_bayes.py             # GaussianNB, MultinomialNB, BernoulliNB, ...               → §14
├── discriminant_analysis.py   # LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis → §14
├── calibration.py             # CalibratedClassifierCV, CalibrationDisplay                → §14
├── multiclass.py              # OneVsRestClassifier, OneVsOneClassifier, OutputCode        → §14
├── multioutput.py             # MultiOutput*, ClassifierChain, RegressorChain             → §14
├── dummy.py                   # DummyClassifier, DummyRegressor                          → §14
├── isotonic.py                # IsotonicRegression                                       → §14
├── kernel_approximation.py    # Nystroem, RBFSampler, PolynomialCountSketch               → §14
├── kernel_ridge.py            # KernelRidge                                             → §14
├── random_projection.py       # GaussianRandomProjection, SparseRandomProjection          → §14
├── _min_dependencies.py       # minimum NumPy/SciPy versions                              → §02
└── conftest.py, __init__.py, _distributor_init.py, meson.build  # packaging and test setup
```

## The compiled kernels

The Cython (and C/C++) files are where the time is spent:

| File | What it implements | Section |
|---|---|---|
| `tree/_tree.pyx`, `_splitter.pyx`, `_criterion.pyx`, `_partitioner.pyx` | Tree build, split search, impurity | §07 |
| `linear_model/_cd_fast.pyx` | Coordinate descent for Lasso/ElasticNet | §06 |
| `linear_model/_sgd_fast.pyx.tp` | SGD inner loop and loss classes | §06 |
| `cluster/_k_means_lloyd.pyx`, `_k_means_elkan.pyx`, `_k_means_common.pyx` | KMeans assignment and updates (OpenMP) | §09 |
| `cluster/_dbscan_inner.pyx` | DBSCAN flood fill | §09 |
| `ensemble/_hist_gradient_boosting/*.pyx` | Binning, histograms, splitter, predictor | §08 |
| `svm/_libsvm.pyx`, `_libsvm_sparse.pyx`, `_liblinear.pyx` | Bindings to the vendored C++ solvers | §11 |
| `metrics/_pairwise_distances_reduction/*.pyx` | Chunked ArgKmin / RadiusNeighbors | §12, §09 |
| `feature_extraction/_hashing_fast.pyx` | MurmurHash for `HashingVectorizer` | §13 |
| `preprocessing/_csr_polynomial_expansion.pyx`, `_target_encoder_fast.pyx` | Sparse polynomial expansion, target encoding | §04 |
| `utils/_fast_dict.pyx`, `_seq_dataset.pyx`, `_weight_vector.pyx`, `arrayfuncs.pyx`, `murmurhash.pyx`, `sparsefuncs_fast.pyx` | Shared fast containers and math | §02 |
| `_loss/_loss.pyx.tp` | Compiled loss and gradient code | §06 |
| `manifold/_barnes_hut_tsne.pyx` | Barnes–Hut approximation for t-SNE | §10 |
| `neighbors/_binary_tree.pxi`, `_kd_tree.pyx`, `_ball_tree.pyx` | KDTree and BallTree | §09 |
| `decomposition/_online_lda_fast.pyx` | LDA online update | §10 |
| `svm/src/libsvm/`, `svm/src/liblinear/` | Vendored C++ solver code | §11 |

## Where to start reading

1. `sklearn/base.py` (§01): the contract every other file assumes.
2. `sklearn/utils/validation.py` (§02): what data looks like inside the library.
3. `sklearn/pipeline.py` (§03): how estimators compose.
4. One algorithm end to end. The tree is the best choice (§07): `_classes.py` (Python) → `_tree.pyx` (builder) → `_splitter.pyx` → `_criterion.pyx`.
5. One meta-algorithm: `model_selection/_validation.py` (§05) plus `metrics/_scorer.py` (§12).
6. Then follow the section that matches the model you use.
