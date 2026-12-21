# 06. Linear models from source

> Scope: `sklearn/linear_model/_base.py`, `_ridge.py`, `_logistic.py`, `_coordinate_descent.py`, `_stochastic_gradient.py`, `_sag.py`, `_linear_loss.py`, `_cd_fast.pyx`, `_sgd_fast.pyx.tp`. Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["fit(X, y)"] --> B["validate_data: sparse? multi-output?"]
    B --> C["_preprocess_data: center X and y, rescale by sqrt(sample_weight)"]
    C --> D{"which estimator?"}
    D -->|"LinearRegression"| E["scipy.linalg.lstsq / lsqr / nnls"]
    D -->|"Ridge"| F["ridge_regression: cholesky, svd, cg, lsqr, sag, lbfgs"]
    D -->|"LogisticRegression"| G["_logistic_regression_path -> LinearModelLoss + scipy optimizer"]
    D -->|"Lasso / ElasticNet"| H["enet_coordinate_descent (Cython)"]
    D -->|"SGDClassifier / SGDRegressor"| I["_plain_sgd (Cython) with a loss class"]
    E --> J["coef_, intercept_"]
    F --> J
    G --> J
    H --> J
    I --> J
```

All linear models share one shape: a linear prediction `X @ coef_ + intercept_`, a loss,
and a penalty. They differ in the solver: a direct matrix factorization, an iterative
optimizer, coordinate descent, or stochastic gradient descent.

## What this part does

The linear model family covers regression and classification where the decision
function is linear:
- **least squares:** `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `Lars`, `LassoLars`,
  `OrthogonalMatchingPursuit`, `BayesianRidge`, `ARDRegression`, `HuberRegressor`,
  `PoissonRegressor`, `TweedieRegressor`, `QuantileRegressor`;
- **classification:** `LogisticRegression`, `LogisticRegressionCV`, `RidgeClassifier`,
  `SGDClassifier`, `PassiveAggressiveClassifier`, `Perceptron`;
- **online:** `SGDRegressor`, `SGDOneClassSVM`.

**Inputs:** dense or sparse `X`, `y` (1D or multi-output), `sample_weight`.

**Outputs:** `coef_`, `intercept_`, and for classifiers `classes_` and
`predict_proba` / `decision_function`.

## File map

| Path | What it does |
|---|---|
| `_base.py` | `LinearModel`, `LinearClassifierMixin`, `_preprocess_data`, `_rescale_data`, `LinearRegression`, `_pre_fit`. |
| `_ridge.py` | `ridge_regression` and its solvers, `Ridge`, `RidgeClassifier`, `_RidgeGCV`, `RidgeCV`, `RidgeClassifierCV`. |
| `_logistic.py` | `_logistic_regression_path`, `LogisticRegression`, `LogisticRegressionCV`. |
| `_linear_loss.py` | `LinearModelLoss`: loss, gradient, Hessian product for half-squared, binomial and multinomial losses. |
| `_coordinate_descent.py` | `enet_path`, `lasso_path`, `ElasticNet`, `Lasso`, `LassoCV`, `ElasticNetCV`, `_path_residuals`. |
| `_cd_fast.pyx` | The Cython coordinate-descent loops (dense, sparse, Gram, multi-task, multinomial). |
| `_stochastic_gradient.py` | `BaseSGD`, `SGDClassifier`, `SGDRegressor`, `SGDOneClassSVM`, `fit_binary`. |
| `_sgd_fast.pyx.tp` | The Cython SGD inner loop and the loss classes (`Hinge`, `SquaredHinge`, `ModifiedHuber`, ...). |
| `_sag.py` | `sag_solver`, `get_auto_step_size`: SAG/SAGA for `Ridge` and `LogisticRegression`. |
| `_glm/` | `_newton_solver.py`, `_distribution.py`: the GLM family (`PoissonRegressor`, `TweedieRegressor`). |

## How it works, step by step

### 1. `_preprocess_data`: the shared first step

Every linear estimator calls it (`_base.py`):
1. `check_array(X, accept_sparse=["csr","csc"])` and `check_array(y, ensure_2d=False)`.
2. If `fit_intercept=True`:
   - dense: `X_offset = weighted mean(X, axis=0)`, then `X -= X_offset` in place;
   - sparse: only the mean is stored; a sparse matrix cannot be centered without
     becoming dense, so the solver handles the intercept;
   - `y_offset = weighted mean(y)`, then `y -= y_offset`.
3. If `sample_weight` is given and `rescale_with_sw=True`, `_rescale_data` multiplies
   rows of X and y by `sqrt(sample_weight)`. Then the unweighted least-squares problem
   is the weighted one.
4. Returns `X, y, X_offset, y_offset, X_scale, sample_weight_sqrt`.

At the end, `_set_intercept(X_offset, y_offset)` turns the offsets into `intercept_`:

```python
intercept_ = y_offset - X_offset @ coef_
```

### 2. `LinearRegression`: direct least squares

After preprocessing:
- `positive=True`: `scipy.optimize.nnls` (non-negative least squares), one column at a
  time for multi-output.
- Sparse `X`: `scipy.sparse.linalg.lsqr` on a `LinearOperator` that applies centering
  on the fly (`matvec`, `rmatvec`).
- Dense: `scipy.linalg.lstsq(X, y, cond=tol)`. It also stores `rank_` and `singular_`.

There is no iteration and no learning rate: a least-squares problem has a closed form.

### 3. `Ridge`: the same problem with `alpha * ||w||²`

`ridge_regression(X, y, alpha, solver=...)` solves
`(XᵀX + alpha·I) w = Xᵀy` (primal) or its dual when `n_samples < n_features`.

| Solver | What it does in code |
|---|---|
| `"cholesky"` | `_solve_cholesky`: builds the Gram matrix and solves with `scipy.linalg.solve` (Cholesky). The dual is used for wide data. |
| `"svd"` | `_solve_svd`: SVD of X, then `w = V diag(s/(s²+alpha)) Uᵀ y`. Most stable. |
| `"lsqr"` | `scipy.sparse.linalg.lsqr` on the augmented system. Fast and iterative. |
| `"sparse_cg"` | `_solve_sparse_cg`: conjugate gradient, never forms `XᵀX`. |
| `"sag"`, `"saga"` | `_sag.py`: stochastic average gradient, good for big data with many rows. |
| `"lbfgs"` | `_solve_lbfgs`: only for `positive=True`. |
| `"auto"` | `resolve_solver`: picks cholesky for dense, lsqr/sparse_cg for sparse, sag for huge data. |

```mermaid
flowchart TD
    A["ridge_regression(X, y, alpha, solver)"] --> B{"solver"}
    B -->|"cholesky"| C{"n_samples >= n_features?"}
    C -->|"yes"| C1["primal: X.T X + alpha I"]
    C -->|"no"| C2["dual: X X.T + alpha I"]
    C1 --> D["_solve_cholesky"]
    C2 --> D2["_solve_cholesky_kernel"]
    B -->|"svd"| E["_solve_svd: V diag(s/(s^2+alpha)) U.T y"]
    B -->|"sparse_cg"| F["conjugate gradient, matrix-free"]
    B -->|"lsqr"| G["scipy lsqr on augmented system"]
    B -->|"sag / saga"| H["_sag.py stochastic average gradient"]
    B -->|"lbfgs"| I["_solve_lbfgs, only positive=True"]
    B -->|"auto"| J["resolve_solver by data shape and density"]
    D --> K["coef_"]
    D2 --> K
    E --> K
    F --> K
    G --> K
    H --> K
    I --> K
    J --> B
```

`_BaseRidge.fit` is short: preprocess, call `ridge_regression`, set the intercept.
`RidgeCV` uses `_RidgeGCV`, which computes the leave-one-out score for many alphas
almost for free from one matrix factorization (`eigenvals`, `eigenvectors` of the
centered Gram matrix). `RidgeClassifier` treats class labels as targets `-1/+1`
or one-vs-rest.

### 4. `LogisticRegression`: loss object plus optimizer

`LogisticRegression.fit`:
1. `validate_data`, encode `y` into `classes_` indices (`LabelEncoder`).
2. `_check_solver` rejects incompatible combinations (for example `l1` with `lbfgs`).
3. `_logistic_regression_path(X, y, alphas=..., ...)` runs one optimization per `C`.
4. Pick the final coefficients, set `coef_`, `intercept_`, `classes_`.

Inside `_logistic_regression_path`:
- `sw_sum = sum(sample_weight)`, `l2_reg_strength = 1 / (C * sw_sum)` (or `alpha / sw_sum`).
- `LinearModelLoss(loss=HalfBinomialLoss or HalfMultinomialLoss, ...)` gives
  `loss_gradient`, `gradient`, `gradient_hessian_product`.
- `solver="lbfgs"`: `scipy.optimize.minimize(loss.loss_gradient, w0, method="L-BFGS-B", jac=True,
  options={"maxiter": max_iter, "gtol": tol})`.
- `solver="newton-cg"`: `scipy.optimize.minimize(..., method="Newton-CG", jac=True,
  hess=loss.gradient_hessian_product)`.
- `solver="newton-cholesky"`: the scikit-learn Newton loop with the exact Hessian
  (`sung`/`solve` inside `_linear_loss.py`).
- `solver="liblinear"`: `_fit_liblinear` in `svm/_base.py` (§11).
- `solver="sag"`/`"saga"`: `sag_solver`.

The multinomial loss uses the softmax. The binary case is a special case of the same
`HalfBinomialLoss` with `sigmoid`, or `HalfMultinomialLoss` with two classes.

### 5. `Lasso` / `ElasticNet`: coordinate descent in Cython

`ElasticNet.fit`:
1. Validate, preprocess, optionally precompute the Gram matrix (`precompute`).
2. Call the path function (`enet_path`), which calls
   `_cd_fast.enet_coordinate_descent` for each `alpha` on the path.
3. Store `coef_`, `dual_gap_`, `n_iter_`.

The Cython loop `enet_coordinate_descent`:
1. Keeps a residual `R = y - Xw`.
2. For each feature `j` (cyclic or random order):
   - `tmp = w[j] + <X[:, j], R> / (norm2_j + l2)`;
   - `w[j] = soft_threshold(tmp, l1) / (norm2_j + l2)`;
   - update `R`.
3. Computes the dual gap `gap_enet` after each full pass.
4. Stops when `gap < tol * ||y||²`, or at `max_iter`.

The sparse variant (`enet_coordinate_descent_sparse`) never materializes columns; it
walks the CSR/CSC buffers. The Gram variant works on `XᵀX` when `n_features` is small.

### 6. `SGDClassifier` / `SGDRegressor`: one sample at a time

`_plain_sgd` in `_sgd_fast.pyx.tp`:
1. Shuffles indices each epoch.
2. For each sample: `p = X[i] @ w`, then `update = -eta * loss.dloss(p, y[i])`.
3. Applies the L2 or L1 penalty (with lazy scaling for L1), updates `w`.
4. Learning rate from `learning_rate`: `"constant"`, `"optimal"`,
   `"invscaling"` (`eta0 / t^power_t`), `"adaptive"`.
5. Stops after `max_iter`, or early stopping: tracks `best_loss_` on a validation
   split (`validation_fraction`), stops after `n_iter_no_change` epochs without
   improvement.

The loss is a Cython object: `Hinge`, `SquaredHinge`, `ModifiedHuber` for classification,
`EpsilonInsensitive` for regression, and the shared `CyHalfBinomialLoss` for log loss.

## Key data structures

| Class / attribute | Main fields | Meaning |
|---|---|---|
| `LinearModel` | `coef_`, `intercept_`, `n_features_in_` | The learned linear function. |
| `LinearClassifierMixin` | `classes_`, `decision_function`, `predict_proba` | Classification adapter. |
| `Ridge` | `alpha`, `solver`, `coef_`, `n_iter_` | Regularized least squares. |
| `LogisticRegression` | `C`, `penalty`, `solver`, `l1_ratio`, `multi_class`, `coef_`, `n_iter_` | Logistic model. |
| `LinearModelLoss` | `loss`, `fit_intercept`, `n_features`, `n_classes` | Loss + gradient + Hessian for the GLM optimizers. |
| `ElasticNet` | `alpha`, `l1_ratio`, `max_iter`, `tol`, `selection`, `dual_gap_` | L1/L2 path. |
| `BaseSGD` | `loss`, `penalty`, `alpha`, `eta0`, `power_t`, `learning_rate`, `average` | Online learner. |

## Pseudocode

Simplified coordinate descent (`_cd_fast.pyx`):

```python
def enet_coordinate_descent(X, y, w, alpha, l1_ratio, max_iter, tol):
    l1 = alpha * l1_ratio
    l2 = alpha * (1 - l1_ratio)
    R = y - X @ w
    norm2 = (X * X).sum(axis=0)
    for it in range(max_iter):
        for j in order:                       # cyclic or random
            tmp = w[j] + (X[:, j] @ R) / (norm2[j] + l2)
            w_new = soft_threshold(tmp, l1) / (norm2[j] + l2)
            R -= (w_new - w[j]) * X[:, j]
            w[j] = w_new
        gap = dual_gap_formulation(w, R, l1, l2)   # optimality certificate
        if gap < tol * (y @ y):
            break
    return w, gap, it + 1
```

Simplified logistic path:

```python
def _logistic_regression_path(X, y, Cs, solver, penalty):
    loss = LinearModelLoss(loss=HalfMultinomialLoss(n_classes), fit_intercept=True)
    w0 = zeros((n_features + 1, n_classes - 1))
    for C in Cs:
        l2 = 1.0 / (C * sw_sum)
        if solver == "lbfgs":
            res = optimize.minimize(loss.loss_gradient, w0, jac=True,
                                    method="L-BFGS-B", args=(X, y, sw, 0, l2))
        elif solver == "newton-cg":
            res = optimize.minimize(loss.loss, w0, jac=loss.gradient,
                                    hess=loss.gradient_hessian_product,
                                    method="Newton-CG", args=(X, y, sw, 0, l2))
        w0 = res.x                          # warm start for the next C
    return coefs, Cs, n_iter
```

## Knobs

| Knob | Estimator | Effect |
|---|---|---|
| `alpha` | `Ridge`, `Lasso`, `ElasticNet` | Penalty strength. |
| `l1_ratio` | `ElasticNet` | `0` = L2 only, `1` = L1 only. |
| `C` | `LogisticRegression` | Inverse penalty strength (`alpha ≈ 1/C`). |
| `penalty`, `solver`, `dual` | `LogisticRegression`, `Ridge` | Which objective and which numerical method. |
| `max_iter`, `tol` | all iterative models | Stop criteria. |
| `selection` | `Lasso`, `ElasticNet` | `"cyclic"` or `"random"` coordinate order. |
| `precompute` | `Lasso`, `ElasticNet` | Use the Gram matrix (faster when features are few). |
| `warm_start` | `Lasso`, `ElasticNet`, `LogisticRegression` | Reuse coefficients from a previous fit. |
| `learning_rate`, `eta0`, `power_t` | SGD estimators | Step-size schedule. |
| `average` | SGD estimators | Average the last weights. |
| `early_stopping`, `validation_fraction`, `n_iter_no_change` | SGD estimators | Stop when validation loss stops improving. |
| `positive` | `LinearRegression`, `Ridge`, `Lasso` | Force non-negative coefficients. |

## How it connects

- **Estimator API (§01):** all these classes are `BaseEstimator` + a mixin, with `_parameter_constraints` and tags.
- **Validation (§02):** `validate_data(..., y_numeric=True, multi_output=True)`.
- **Preprocessing (§04):** `StandardScaler` matters a lot for SAG/SGD and for penalties.
- **SVM (§11):** `liblinear` is shared with `LinearSVC`; the hinge loss is shared with SGD.
- **Metrics (§12):** `LogisticRegression.score` uses accuracy, `LinearRegression.score` uses R².
- **Model selection (§05):** `LogisticRegressionCV`, `LassoCV`, `RidgeCV` run their own internal cross-validation.

## Not confirmed

- `_glm/` is listed in the file map, but its solver code was only skimmed; the exact Newton iteration is not described here.
