# 14. The rest of the estimator zoo

> Scope: `sklearn/naive_bayes.py`, `discriminant_analysis.py`, `neural_network/`, `mixture/`, `gaussian_process/`, `covariance/`, `semi_supervised/`, `calibration.py`, `multiclass.py`, `multioutput.py`, `dummy.py`, `isotonic.py`, `kernel_approximation.py`, `kernel_ridge.py`, `random_projection.py`, `cross_decomposition/`, `frozen/`, `experimental/`, `callback/`. Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["X, y"] --> B{"family"}
    B -->|"probabilistic classifier"| C["GaussianNB, MultinomialNB, LDA, QDA"]
    B -->|"neural network"| D["MLPClassifier / MLPRegressor"]
    B -->|"latent variable"| E["GaussianMixture, BayesianGaussianMixture"]
    B -->|"Bayesian function"| F["GaussianProcessRegressor / Classifier"]
    B -->|"covariance"| G["EmpiricalCovariance, LedoitWolf, MinCovDet, GraphicalLasso"]
    B -->|"meta / wrapper"| H["OneVsRest, OneVsOne, MultiOutput, CalibratedClassifierCV, FrozenEstimator"]
    C --> I["predict_proba"]
    D --> I
    E --> I
    F --> I
    G --> J["mahalanobis distance / precision"]
    H --> I
    I --> K["final prediction"]
```

This section covers the estimators that do not fit a single big theme: probabilistic
classifiers, small neural nets, latent-variable models, Gaussian processes, covariance
estimation, semi-supervised learning, probability calibration and meta-estimators.

## What this part does

- **Naive Bayes** (`naive_bayes.py`): `GaussianNB`, `MultinomialNB`, `ComplementNB`,
  `BernoulliNB`, `CategoricalNB`.
- **Discriminant analysis** (`discriminant_analysis.py`): `LinearDiscriminantAnalysis`,
  `QuadraticDiscriminantAnalysis`.
- **Neural networks** (`neural_network/`): `MLPClassifier`, `MLPRegressor`, `BernoulliRBM`.
- **Mixtures** (`mixture/`): `GaussianMixture`, `BayesianGaussianMixture`.
- **Gaussian processes** (`gaussian_process/`): `GaussianProcessRegressor`,
  `GaussianProcessClassifier`, and the kernel classes (`RBF`, `Matern`, `DotProduct`,
  `ConstantKernel`, `WhiteKernel`, `Sum`, `Product`, ...).
- **Covariance** (`covariance/`): `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf`,
  `OAS`, `MinCovDet`, `GraphicalLasso`, `GraphicalLassoCV`.
- **Semi-supervised** (`semi_supervised/`): `LabelPropagation`, `LabelSpreading`,
  `SelfTrainingClassifier`.
- **Meta-estimators**: `OneVsRestClassifier` / `OneVsOneClassifier` / `OutputCodeClassifier`
  (`multiclass.py`), `MultiOutputClassifier` / `MultiOutputRegressor` / `ClassifierChain`
  (`multioutput.py`), `CalibratedClassifierCV` (`calibration.py`), `FrozenEstimator`
  (`frozen/`).
- **Small tools**: `DummyClassifier` / `DummyRegressor`, `IsotonicRegression`,
  `KernelRidge`, `Nystroem`, `RBFSampler`, `PolynomialCountSketch`, `AdditiveChi2Sampler`,
  `GaussianRandomProjection`, `SparseRandomProjection`, `PLSRegression`, `CCA`.

**Inputs / outputs:** the usual `X, y`; the outputs are `predict`, `predict_proba`,
`transform`, `score_samples`, `sample`, `embedding_`, `labels_`.

## File map

| Path | What it does |
|---|---|
| `naive_bayes.py` | `_BaseNB`, `GaussianNB`, `_BaseDiscreteNB`, `MultinomialNB`, `ComplementNB`, `BernoulliNB`, `CategoricalNB`. |
| `discriminant_analysis.py` | `LinearDiscriminantAnalysis` (svd, lsqr, eigen solvers), `QuadraticDiscriminantAnalysis`. |
| `neural_network/_multilayer_perceptron.py` | `BaseMultilayerPerceptron`, `MLPClassifier`, `MLPRegressor`, `_fit`, `_backprop`, `_fit_stochastic`, `_fit_lbfgs`. |
| `neural_network/_base.py` | Activation functions and their derivatives (`logistic`, `tanh`, `relu`, `softmax`). |
| `mixture/_base.py` | `BaseMixture`: EM loop, `_e_step`, `_m_step`, convergence check. |
| `mixture/_gaussian_mixture.py` | `GaussianMixture`: log probabilities, M-step for weights, means, covariances. |
| `gaussian_process/_gpr.py`, `_gpc.py` | GP regression and Laplace-approximation classification. |
| `gaussian_process/kernels.py` | `Kernel` and every concrete kernel, hyperparameters, gradients. |
| `covariance/_empirical_covariance.py` | `EmpiricalCovariance`, `mahalanobis`, `log_likelihood`. |
| `covariance/_shrunk_covariance.py` | Shrinkage estimators, `LedoitWolf`, `OAS`. |
| `covariance/_robust_covariance.py` | `MinCovDet` (FAST-MCD). |
| `covariance/_graph_lasso.py` | `GraphicalLasso` (inverse covariance via L1). |
| `semi_supervised/_label_propagation.py` | Graph label spreading. |
| `semi_supervised/_self_training.py` | `SelfTrainingClassifier`. |
| `calibration.py` | `CalibratedClassifierCV`, `_SigmoidCalibration`, `_TemperatureScaling`. |
| `multiclass.py` | `OneVsRestClassifier`, `OneVsOneClassifier`, `OutputCodeClassifier`. |
| `multioutput.py` | `MultiOutputRegressor`, `MultiOutputClassifier`, `ClassifierChain`, `RegressorChain`. |
| `dummy.py` | `DummyClassifier` (`"prior"`, `"most_frequent"`, `"stratified"`, `"uniform"`), `DummyRegressor`. |
| `isotonic.py` | `IsotonicRegression` (pool adjacent violators). |
| `kernel_approximation.py` | `Nystroem`, `RBFSampler`, `PolynomialCountSketch`, `AdditiveChi2Sampler`. |
| `kernel_ridge.py` | `KernelRidge` (kernel + closed-form ridge). |
| `random_projection.py` | `GaussianRandomProjection`, `SparseRandomProjection`, `johnson_lindenstrauss_min_dim`. |
| `cross_decomposition/_pls.py` | `PLSRegression`, `PLSCanonical`, `CCA`, `PLSSVD`. |
| `frozen/_frozen.py` | `FrozenEstimator`: stops a fitted estimator from refitting in a pipeline. |
| `experimental/` | `enable_halving_search_cv` and other experimental switches. |
| `callback/` | Callback hooks (`callback_management_context`) used by `_fit_context` and estimators. |

## How it works, step by step

### 1. Naive Bayes: one likelihood per family

Every naive Bayes classifier computes
`joint_log_likelihood(c) = log P(c) + Σ_j log P(x_j | c)`, then predicts
`argmax_c`. The difference is only the likelihood model:
- `GaussianNB`: `θ_ = (mean, variance)` per class and feature; log density of the
  normal distribution.
- `MultinomialNB`: counts per class with Laplace/Lidstone smoothing
  `alpha`; `feature_log_prob_ = log((N_cj + alpha) / (N_c + alpha * n_features))`.
- `BernoulliNB`: binary features; it also penalizes features that are absent.
- `ComplementNB`: normalized by the complement class.
- `CategoricalNB`: one category distribution per feature.

`fit` computes `class_prior_` and the parameters; `_joint_log_likelihood` evaluates
them; `predict_proba` normalizes with `logsumexp`.

### 2. LDA and QDA

`LinearDiscriminantAnalysis`:
- `svd` solver: center each class, compute the within-class scatter by SVD, solve the
  generalized eigenproblem, keep `n_components` discriminants.
- `lsqr` and `eigen` solvers: explicit scatter matrices, `scipy.linalg.eigh`.
- `predict_proba` uses the Gaussian class densities with a shared covariance.

`QuadraticDiscriminantAnalysis` allows one covariance per class and uses a
Cholesky (`scipy.linalg` / regularized) solve for the quadratic form.

### 3. MLP: forward, backward and an optimizer

`MLPClassifier._fit`:
1. `_validate_input`, make `y` 2D, `layer_units = [n_features] + hidden + [n_outputs]`.
2. `_initialize(y, layer_units, dtype)`: `coefs_` and `intercepts_` with `sqrt(6 / fan_in)`-style random values; the last layer for classifiers uses the label-binarized target.
3. `solver="sgd"` or `"adam"` → `_fit_stochastic`:
   - shuffle batches (`batch_size`),
   - `_forward_pass_fast` stores the activations,
   - `_compute_loss_grad` and `_backprop` compute `coef_grads`, `intercept_grads`
     by the chain rule (deltas from the last layer backwards),
   - Adam keeps `m` and `v` moments with bias correction; SGD applies
     `learning_rate` and `momentum` (or Nesterov),
   - early stopping on `validation_fraction` with `n_iter_no_change`.
4. `solver="lbfgs"` → `_fit_lbfgs`: `scipy.optimize.minimize` on the flattened
   weights, with the gradient from the same backprop.
5. Store `n_iter_`, `loss_curve_`, `classes_`.

Activation: `identity`, `logistic`, `tanh`, `relu`; classifier output is `softmax`
(multiclass) or `logistic` (binary).

### 4. Gaussian mixture: EM

`BaseMixture.fit`:
1. `_check_parameters`; `_initialize(X, resp)` from `init_params`
   (`"kmeans"`, `"k-means++"`, `"random"`, `"random_from_data"`, `"mcd"`).
2. Loop until `tol` on the lower bound or `max_iter`:
   - `_e_step(X)`: `log_resp = _estimate_log_prob(X) + log(weights_) - logsumexp(...)`,
     and `lower_bound = mean(logsumexp(...))`;
   - `_m_step(X, log_resp)`: `weights_ = resp.sum(0) / n_samples`,
     `means_ = respᵀX / resp.sum(0)`, `covariances_` from the weighted outer products
     (`reg_covar` added to the diagonal).
3. `converged_`, `n_iter_`, `lower_bound_` are stored.

`GaussianMixture._estimate_log_prob` is the log normal density with a Cholesky solve
of the covariance. `BayesianGaussianMixture` adds Dirichlet/Wishart priors, so
`weights_` and covariances shrink and some components may go to zero.

```mermaid
flowchart TD
    A["_fit: validate X, y, build layers"] --> B["_initialize: random coefs_, intercepts_"]
    B --> C{"epoch < max_iter?"}
    C -->|"yes"| D["shuffle, cut into batches"]
    D --> E["_forward_pass_fast: activations per layer"]
    E --> F["_backprop: deltas from the last layer back"]
    F --> G["coef_grads, intercept_grads"]
    G --> H{"solver"}
    H -->|"adam"| I["m, v moments with bias correction"]
    H -->|"sgd"| J["learning rate + momentum"]
    I --> K["update coefs_ and intercepts_"]
    J --> K
    K --> L["early stopping check on validation loss"]
    L --> C
    C -->|"no"| M["loss_curve_, n_iter_"]
```

### 5. Gaussian processes

`GaussianProcessRegressor.fit`:
1. Validate `X, y`; normalize `y` if `normalize_y`.
2. `kernel_ = kernel.clone_with_theta(theta)`, `K = kernel_(X)` plus `alpha * I` noise.
3. `_constrained_optimization` (L-BFGS-B) maximizes the log marginal likelihood
   `log p(y|X) = -0.5 yᵀK⁻¹y - 0.5 log|K| - n/2 log 2π` over kernel hyperparameters
   (`kernel.bounds`, `n_restarts_optimizer`), using `kernel.gradient_x` or finite differences.
4. `alpha_ = cholesky_solve(K, y)`; `predict` returns
   `K_trans @ alpha_` with variance `K(X,X) - K_trans K⁻¹ K_transᵀ`.

`GaussianProcessClassifier` uses the Laplace approximation:
`f = K α`, `W = -∂²log p(y|f)/∂f²`, Newton iterations on `α`, with the posterior on
the latent function. Kernel arithmetic (`Sum`, `Product`, `Exponentiation`) is
composed as an operator tree, each node with its own `theta`.

### 6. Covariance and meta-estimators

- `EmpiricalCovariance.fit`: `location_ = mean`, `covariance_ = (X - mean)ᵀ(X - mean) / n`
  (with `assume_centered`). `mahalanobis` and `score` (log likelihood) use the precision.
- `LedoitWolf` and `OAS`: shrink the empirical covariance toward `μ I` with a
  data-driven coefficient. `MinCovDet` uses the FAST-MCD algorithm with `n_support_`
  subsets. `GraphicalLasso` solves the L1-penalized inverse covariance problem with
  coordinate descent.
- `OneVsRestClassifier.fit`: one binary estimator per class, on `y == k`;
  `predict` picks the highest `decision_function` (or the most likely from
  `predict_proba`). `OneVsOneClassifier` trains every pair.
- `MultiOutputRegressor` fits one estimator per output column.
- `CalibratedClassifierCV`: fits the base estimator on cross-validation folds, then
  fits an isotonic (`"isotonic"`) or sigmoid (`"sigmoid"`) calibrator on the out-of-fold
  scores (`_SigmoidCalibration` is a 1D logistic regression). `"temperature"` scaling
  divides the logits by a learned temperature.

## Key data structures

| Class / attribute | Main fields | Meaning |
|---|---|---|
| `_BaseNB` | `class_prior_`, `classes_`, `n_features_in_` | Shared NB state. |
| `GaussianNB` | `theta_`, `var_`, `epsilon_` | Class means and variances. |
| `LinearDiscriminantAnalysis` | `coef_`, `intercept_`, `covariance_`, `explained_variance_ratio_`, `scalings_`, `xbar_` | Discriminants. |
| `MLPClassifier` | `hidden_layer_sizes`, `activation`, `solver`, `alpha`, `batch_size`, `learning_rate_init`, `coefs_`, `intercepts_`, `loss_curve_`, `n_iter_` | Network weights. |
| `GaussianMixture` | `n_components`, `covariance_type`, `weights_`, `means_`, `covariances_`, `precisions_cholesky_`, `converged_`, `n_iter_`, `lower_bound_` | EM result. |
| `GaussianProcessRegressor` | `kernel_`, `alpha_`, `X_train_`, `y_train_`, `log_marginal_likelihood_value_` | GP posterior. |
| `EmpiricalCovariance` | `location_`, `covariance_`, `precision_` | Covariance estimate. |
| `CalibratedClassifierCV` | `estimator`, `method`, `cv`, `calibrated_classifiers_` | Base model + calibrators. |

## Pseudocode

Simplified MLP backprop:

```python
def _backprop(X, y, activations, deltas, coef_grads, intercept_grads):
    n_layers = len(coefs_)
    last = activations[-1]
    deltas[-1] = loss_derivative(last, y)           # softmax/sigmoid + log loss
    coef_grads[-1] = activations[-2].T @ deltas[-1]
    intercept_grads[-1] = deltas[-1].sum(axis=0)
    for l in range(n_layers - 2, -1, -1):
        delta = deltas[l + 1] @ coefs_[l + 1].T
        deltas[l] = delta * activation_derivative(activations[l + 1])
        coef_grads[l] = activations[l].T @ deltas[l]
        intercept_grads[l] = deltas[l].sum(axis=0)
```

Simplified EM for a mixture:

```python
def fit(X):
    resp = initialize(X)                      # kmeans or random responsibilities
    for it in range(max_iter):
        log_prob = estimate_log_prob(X)        # (n_samples, n_components)
        weighted = log_prob + log(weights)
        log_resp = weighted - logsumexp(weighted, axis=1)[:, None]
        lower_bound = logsumexp(weighted, axis=1).mean()
        resp = exp(log_resp)
        weights = resp.sum(0) / n_samples
        means = (resp.T @ X) / resp.sum(0)
        covariances = weighted_outer_products(X, means, resp)
        if abs(lower_bound - old_bound) < tol:
            break
    return weights, means, covariances
```

## Knobs

| Knob | Estimator | Effect |
|---|---|---|
| `alpha` | naive Bayes | Smoothing (additive) of counts. |
| `var_smoothing` | `GaussianNB` | Adds a fraction of the largest variance for stability. |
| `solver`, `shrinkage` | LDA | `"svd"`, `"lsqr"`, `"eigen"`; shrinkage of the covariance. |
| `hidden_layer_sizes`, `activation`, `solver`, `alpha`, `batch_size`, `learning_rate_init`, `max_iter`, `early_stopping` | MLP | Network shape and training. |
| `n_components`, `covariance_type`, `init_params`, `reg_covar`, `max_iter`, `tol` | mixtures | EM setup. |
| `kernel`, `alpha`, `normalize_y`, `n_restarts_optimizer`, `optimizer` | GP | Kernel and noise. |
| `assume_centered`, `store_precision` | covariance | Whether the mean is known. |
| `cv`, `method`, `ensemble` | `CalibratedClassifierCV` | Calibration folds and method. |
| `n_components`, `solver` | `PLSRegression`, `Nystroem` | Latent or approximated dimension. |
| `n_neighbors`, `gamma` | `LabelPropagation`, `LabelSpreading` | Graph kernel for semi-supervised. |

## How it connects

- **Estimator API (§01):** every class is a `BaseEstimator` with a mixin.
- **Validation (§02):** `validate_data` in each `fit`.
- **Linear models (§06):** LDA and QDA are generative cousins of linear regression; calibration reuses logistic regression.
- **Trees and ensembles (§08):** `CalibratedClassifierCV` often wraps a forest or SVM.
- **SVM (§11):** `OneVsRestClassifier` wraps `SVC`/`LinearSVC` for multi-label.
- **Metrics (§12):** calibration is measured with ROC AUC and log loss.
- **Pipelines (§03):** meta-estimators nest everywhere; `FrozenEstimator` keeps a fitted model frozen inside one.

## Not confirmed

- `experimental/` and `callback/` are listed, but their exact public API is not described here; only their role is stated.
