# 11. Support vector machines from source

> Scope: `sklearn/svm/` (`_base.py`, `_classes.py`, `_libsvm.pyx`, `_libsvm_sparse.pyx`, `_liblinear.pyx`, `_bounds.py`, `src/libsvm/`, `src/liblinear/`). Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["SVC.fit(X, y)"] --> B["validate_data + _validate_targets"]
    B --> C["class_weight -> sample_weight per class"]
    C --> D{"kernel callable?"}
    D -->|"yes"| E["_compute_kernel(X): precomputed Gram matrix"]
    D -->|"no"| F["kernel string: linear, poly, rbf, sigmoid"]
    E --> G["libsvm.fit (Cython -> C++ solver)"]
    F --> G
    G --> H["support_, support_vectors_, dual_coef_, intercept_"]
    H --> I["_decision_function: K(X, SV) @ dual_coef_ + intercept_"]
    I --> J["predict / predict_proba / decision_function_shape"]
    K["LinearSVC"] --> L["_fit_liblinear: liblinear solver"]
```

A support vector machine finds the separating surface with the maximum margin.
The optimization is a convex quadratic program. scikit-learn does not implement the
solver in Python: it binds the well-known C++ libraries libsvm (for kernels) and
liblinear (for large linear problems), and wraps their output in the estimator API.

## What this part does

- **`SVC` / `NuSVC`**: kernel classification (one-vs-one internally).
- **`SVR` / `NuSVR`**: kernel regression (the epsilon-insensitive tube).
- **`OneClassSVM`**: novelty detection (separate the data from the origin).
- **`LinearSVC` / `LinearSVR`**: linear models solved by liblinear, with hinge or
  squared-hinge loss and L1/L2 penalties.

**Inputs:** `X` (dense or CSR), `y`, `sample_weight`, the kernel parameters
(`kernel`, `degree`, `gamma`, `coef0`) and `C`/`nu`.

**Outputs:** `support_` (indices), `support_vectors_`, `dual_coef_`, `intercept_`,
`n_support_`, `classes_`, `probA_`/`probB_` when `probability=True`, and for the
linear kernel `coef_`.

## File map

| Path | What it does |
|---|---|
| `svm/_base.py` | `BaseLibSVM` (shared fit/predict), `BaseSVC` (classification wrapper), `_one_vs_one_coef`, `_fit_liblinear`. |
| `svm/_classes.py` | The public classes: `SVC`, `NuSVC`, `SVR`, `NuSVR`, `OneClassSVM`, `LinearSVC`, `LinearSVR`. |
| `svm/_libsvm.pyx` | Cython binding for dense data: `fit`, `predict`, `decision_function`, `cross_validation`. |
| `svm/_libsvm_sparse.pyx` | The same for CSR sparse data. |
| `svm/_liblinear.pyx` | Binding for liblinear (linear SVC/SVR, logistic). |
| `svm/_libsvm.pxi` / `_liblinear.pxi` | C declarations and constants (`LIBSVM_KERNEL_TYPES`). |
| `svm/src/libsvm/` | Vendored libsvm C++ source (`svm.cpp`, `svm.h`). |
| `svm/src/liblinear/` | Vendored liblinear C++ source. |
| `svm/_bounds.py` | Helpers for the `nu` parameter bounds. |

## How it works, step by step

### 1. `BaseLibSVM.fit`

`fit` (`_base.py`):
1. `validate_data(self, X, y, dtype=float64, accept_sparse="csr")`.
2. `_validate_targets(y)`:
   - `SVC`: `column_or_1d`, `check_classification_targets`, `np.unique(..., return_inverse=True)`
     → `classes_` and integer labels; `class_weight_ = compute_class_weight(...)`.
   - `SVR`: `column_or_1d`, `_check_reg_targets` style validation.
3. `class_weight_` and `sample_weight` are combined into one weight vector.
4. `solver_type` from `_get_libsvm_solver_type` (`svm/_classes.py`):
   `C_SVC`, `NU_SVC`, `EPSILON_SVR`, `NU_SVR`, `ONE_CLASS`.
5. `random_seed = rng.randint(0, max_int)`.
6. Dense: `_dense_fit(X, y, sample_weight, solver_type, kernel, random_seed)`.
   Sparse: `_sparse_fit(...)`.
7. After the solver: `n_support_`, `support_vectors_`, `_gamma`, `shape_fit_`;
   `_sparse_fit` also densifies nothing: it stores `dual_coef_` as a sparse array.
8. With a linear kernel, `_get_coef()` builds `coef_` from the support vectors and
   `dual_coef_` (one row per class, or one-vs-one weights via `_one_vs_one_coef`).

### 2. `_dense_fit` → `libsvm.fit`

`libsvm.fit` (`_libsvm.pyx`) is a thin wrapper around `svm_train` from the vendored C++.
It copies the arrays into libsvm structures (`svm_problem`, `svm_parameter`), calls the
solver, and reads back:
- `support_` (the indices of the support vectors),
- `support_vectors_`,
- `_n_support` (count per class),
- `dual_coef_` (the Lagrange multipliers, with signs),
- `intercept_` (the bias terms),
- `_probA`, `_probB` (Platt scaling for probabilities, if requested),
- `fit_status_`, `_num_iter`.

The solver itself is the classic SMO (sequential minimal optimization) with
working-set selection and shrinking (`shrinking=True`). `cache_size` (MB) bounds the
kernel cache. `max_iter=-1` means no limit.

```mermaid
sequenceDiagram
    participant U as user
    participant M as BaseLibSVM
    participant C as _classes.py
    participant L as libsvm.fit
    participant S as svm_train (C++)
    U->>M: SVC(C=1, kernel="rbf").fit(X, y)
    M->>M: validate_data, _validate_targets
    M->>C: _get_libsvm_solver_type -> C_SVC
    M->>L: fit(X, y, kernel, C, gamma, ...)
    L->>S: svm_train(problem, parameter)
    S-->>L: svm_model (SV, sv_coef, rho, nSV)
    L-->>M: support_, support_vectors_, dual_coef_, intercept_
    M->>M: _get_coef for linear kernel
    M-->>U: fitted estimator
```

### 3. Kernels

For string kernels, libsvm computes the kernel internally:
`linear = X · X'`, `poly = (gamma·X·X' + coef0)^degree`,
`rbf = exp(-gamma ||x - x'||²)`, `sigmoid = tanh(gamma·X·X' + coef0)`.
`gamma="scale"` is `1 / (n_features * X.var())`, `"auto"` is `1 / n_features`.

If `kernel` is a Python callable, `_dense_fit` stores `X` in `__Xfit` and calls
`_compute_kernel(X)`, which evaluates the callable on all pairs. The kernel is then
`"precomputed"` and must be square.

### 4. Decision function and the one-vs-one layout

`_decision_function(X) = K(X, support_vectors_) @ dual_coef_.T + intercept_`.

For more than two classes libsvm trains one classifier per class pair
(one-vs-one): `n_classes * (n_classes - 1) / 2` of them. `dual_coef_` has shape
`(n_classes - 1, n_support)`. `decision_function_shape="ovr"` combines the pairwise
votes into a `(n_samples, n_classes)` score; `"ovo"` returns the raw pairwise scores.
`break_ties=True` uses the OvR argmax of the tie-broken probabilities.

`predict` uses `libsvm.predict` (a kernel evaluation plus the sign of the decision
values), and `predict_proba` uses the `probA_`/`probB_` Platt calibration.

### 5. Regression and one-class

`SVR` optimizes `0.5||w||² + C Σ max(0, |y - f(x)| - epsilon)`:
the epsilon-insensitive tube. Points inside the tube have zero loss. `nu` replaces
`epsilon` and `C` with a fraction-of-support parameter in `NuSVR` (`nu` in `(0, 1]`).

`OneClassSVM` solves `min 0.5||w||² - rho + 1/(nu n) Σ ξ_i` with `w·φ(x_i) >= rho - ξ_i`.
`decision_function` returns `w·φ(x) - rho`; negative values are outliers.

### 6. `LinearSVC` and `_fit_liblinear`

`LinearSVC.fit` calls `_fit_liblinear(X, y, C, ...)`:
1. Validate `X, y`; classes encoded.
2. `_get_liblinear_solver_type(multi_class, penalty, loss, dual)` picks the liblinear
   solver constant. For example, `squared_hinge` with `dual=True` uses the dual
   coordinate-descent solver; with `dual=False` the primal Newton solver.
3. `liblinear.train_wrap(X, y, solver_type, eps, bias, C, class_weight, ...)`.
4. Back: `coef_`, `intercept_`, `n_iter_`.
Multiclass is one-vs-rest by default.

## Key data structures

| Class / attribute | Main fields | Meaning |
|---|---|---|
| `BaseLibSVM` | `kernel`, `degree`, `gamma`, `coef0`, `C`, `nu`, `epsilon`, `tol`, `shrinking`, `cache_size`, `max_iter`, `support_`, `support_vectors_`, `dual_coef_`, `intercept_`, `n_support_`, `_gamma`, `fit_status_` | Shared SVM state. |
| `BaseSVC` | `classes_`, `class_weight_`, `decision_function_shape`, `break_ties`, `_probA`, `_probB` | Classification state. |
| `SVC` | adds `probability` | Public classifier. |
| `LinearSVC` | `penalty`, `loss`, `dual`, `C`, `multi_class`, `coef_`, `intercept_`, `n_iter_` | liblinear linear classifier. |
| libsvm `svm_model` (C side) | `SV`, `sv_coef`, `rho`, `nSV`, `label`, `probA`, `probB` | The solver's own model, wrapped into arrays.

## Pseudocode

Simplified `BaseLibSVM.fit`:

```python
def fit(self, X, y, sample_weight=None):
    X, y = validate_data(self, X, y, dtype=np.float64, accept_sparse="csr")
    y = self._validate_targets(y)             # classes_, class_weight_
    weight = combine(sample_weight, self.class_weight_)
    solver_type = self._get_libsvm_solver_type()
    gamma = "scale" if self.gamma == "scale" else "auto" if ... else self.gamma
    self._gamma = gamma
    if sparse.issparse(X):
        self._sparse_fit(X, y, weight, solver_type, self.kernel, seed)
    else:
        self._dense_fit(X, y, weight, solver_type, self.kernel, seed)
    return self

def _dense_fit(self, X, y, sample_weight, solver_type, kernel, seed):
    if callable(kernel):
        X = self._compute_kernel(X)           # square Gram matrix
    (self.support_, self.support_vectors_, self._n_support,
     self.dual_coef_, self.intercept_, self._probA, self._probB,
     self.fit_status_, self._num_iter) = libsvm.fit(
        X, y, svm_type=solver_type, kernel=kernel, C=self.C, nu=self.nu,
        gamma=self._gamma, degree=self.degree, coef0=self.coef0,
        tol=self.tol, sample_weight=sample_weight)
```

Simplified decision function:

```python
def _decision_function(self, X):
    K = self._compute_kernel(X)               # K(X, support_vectors_)
    return K @ self.dual_coef_.T + self.intercept_
```

## Knobs

| Knob | Estimator | Effect |
|---|---|---|
| `C` | SVC, SVR, LinearSVC | Penalty of the margin violations; smaller = wider margin, more regularization. |
| `kernel`, `degree`, `gamma`, `coef0` | kernel SVMs | Shape of the separating surface. |
| `nu` | NuSVC, NuSVR, OneClassSVM | Fraction of support vectors / margin errors. |
| `epsilon` | SVR | Width of the insensitive tube. |
| `probability` | SVC, NuSVC, SVR | Platt calibration, adds `predict_proba` (slower fit). |
| `shrinking` | libsvm SVMs | Use the shrinking heuristic. |
| `cache_size` | libsvm SVMs | Kernel cache in MB. |
| `tol`, `max_iter` | all | Numeric stop criteria. |
| `class_weight`, `sample_weight` | classifiers | Re-weight classes or rows. |
| `penalty`, `loss`, `dual`, `multi_class` | LinearSVC | liblinear formulation. |
| `decision_function_shape`, `break_ties` | SVC | OvR or OvO output, tie breaking. |

## How it connects

- **Estimator API (§01):** `BaseLibSVM` is an estimator; `BaseSVC` adds `ClassifierMixin`.
- **Validation (§02):** `validate_data(accept_sparse="csr")`; the sparse path needs CSR.
- **Preprocessing (§04):** SVMs need scaled features; `StandardScaler` is standard.
- **Linear models (§06):** `liblinear` is also used by `LogisticRegression(solver="liblinear")`; the hinge loss is shared with `SGDClassifier`.
- **Model selection (§05):** `C`, `gamma` and `kernel` are the classic grid search.
- **Metrics (§12):** `decision_function` feeds ROC/AUC.
- **Ensembles (§08):** `BaggingClassifier` and `VotingClassifier` often wrap `SVC`.

## Not confirmed

- The internal working-set selection of libsvm is in the vendored C++ (`svm.cpp`); this section describes its documented algorithm (SMO with shrinking), not a line-by-line reading.
