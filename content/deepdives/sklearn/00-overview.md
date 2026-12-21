# scikit-learn, the whole library: a deep dive from the code

> Source: scikit-learn `main` at commit 3426b1c (`3426b1c6a974eff135d8a36291f96203fad0a4db`, 20 Dec 2026), version `1.11.dev0`. Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We cloned the scikit-learn repo and measured every folder: 677 `.py` files and 51 `.pyx`/`.pyx.tp` files.
2. We cut the code into 14 subsystems, each one a clear question.
3. One writer took each subsystem. It read the code in depth and wrote one section.
4. A 15th writer built the full source tree, reusing the file maps of the sections.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each section keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What scikit-learn is, in one line

scikit-learn is a Python library of classical machine-learning algorithms. Every model is an object with the same small interface (`fit`, `predict`, `transform`, `score`), built from NumPy/SciPy arrays, with the hot loops written in Cython.

## The 6 big ideas

| Idea | What it means in plain words | Section |
|---|---|---|
| **One estimator protocol** | Every model is a plain Python object. Constructor arguments become attributes with the same name. `get_params`/`set_params` read and write them. Learning happens only in `fit`, and fitted state is stored in attributes ending with `_`. Pipelines, grid search and scoring all rely only on this contract. | §01 |
| **Validate at the boundary** | User data is arbitrary: lists, DataFrames, sparse matrices, nullable dtypes. `check_array` / `check_X_y` / `validate_data` turn it into a clean 2D numeric matrix (or sparse) exactly once, at the start of `fit` and `predict`, and save `n_features_in_` and `feature_names_in_`. | §02 |
| **Everything is composable** | `Pipeline`, `ColumnTransformer`, `FeatureUnion`, `GridSearchCV`, `OneVsRestClassifier`, `CalibratedClassifierCV` are estimators that hold estimators. They work because the child is just another object with `get_params` and `fit`. | §03, §05 |
| **Tags, not guesses** | A `Tags` dataclass says what an estimator accepts and produces: sparse, NaN, requires y, classifier, transformer, pairwise. Meta-estimators and common tests read tags instead of checking class names. | §01 |
| **Cython for the hot loops** | Trees, KMeans, coordinate descent, SGD, SVM bindings, histograms, text hashing and pairwise distances are compiled (`.pyx`). The Python layer validates, routes and orchestrates; the inner loop is typed and releases the GIL. | §07, §08, §09, §11 |
| **One scoring layer** | Metrics are pure functions `metric(y_true, y_pred)`. Scorers wrap them as `scorer(estimator, X, y)`, choosing `predict`, `predict_proba` or `decision_function`. Cross-validation and search only see scorers. | §12 |

```mermaid
flowchart TD
    U["User code: fit / predict / transform"] --> P["Estimator protocol: BaseEstimator + mixins + tags (§01)"]
    P --> V["Input validation: check_array, validate_data (§02)"]
    P --> M["Meta-estimators: Pipeline, ColumnTransformer, GridSearchCV (§03, §05)"]
    M --> L["Learning algorithms"]
    L --> L1["Linear models (§06)"]
    L --> L2["Trees (§07)"]
    L --> L3["Ensembles (§08)"]
    L --> L4["Neighbors and clustering (§09)"]
    L --> L5["Decomposition and manifold (§10)"]
    L --> L6["SVM (§11)"]
    L --> L7["Other estimators (§14)"]
    L1 --> K["Cython kernels: _cd_fast, _tree, _sgd_fast, _kmeans, _histogram, libsvm"]
    L2 --> K
    L3 --> K
    L4 --> K
    L6 --> K
    V --> A["NumPy / SciPy arrays"]
    K --> A
    L --> S["Scoring and metrics (§12)"]
    S --> M
    F["Feature extraction, datasets, inspection, config (§13)"] --> V
```

## Life of one `fit`

Take `Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)`:

1. **Parameter check.** `Pipeline.fit` is wrapped by `_fit_context`. It calls `_validate_params()` against `_parameter_constraints`. (§01)
2. **Metadata routing.** `process_routing` decides which step gets `sample_weight` or other metadata. (§03)
3. **Step 1.** `StandardScaler.fit_transform(X)`:
   - `validate_data` turns `X` into a float array, allows NaN, checks `n_features_in_`. (§02)
   - `_incremental_mean_and_var` computes `mean_`, `var_`; `scale_ = sqrt(var_)`, with zeros replaced by 1. (§04)
   - `transform` returns `(X - mean_) / scale_`.
4. **Step 2.** `LogisticRegression.fit(X_scaled, y)`:
   - encode `y` into `classes_` indices;
   - `_logistic_regression_path` builds a `LinearModelLoss` and runs L-BFGS (or Newton-CG, SAG, liblinear) over `w = [coef, intercept]`; (§06)
   - `coef_`, `intercept_`, `n_iter_` are stored.
5. **Pipeline bookkeeping.** The fitted step replaces the template in `steps`, `named_steps` now resolves, and the pipeline returns `self`.
6. **Later `predict(X_new)`.** The pipeline replays `transform` on every step except the last, then `LogisticRegression.predict`. Each step validates again with `reset=False`; a wrong feature count is an error, not a silent reshape.

```mermaid
sequenceDiagram
    participant U as user
    participant P as Pipeline
    participant S as StandardScaler
    participant L as LogisticRegression
    participant V as validate_data
    U->>P: fit(X, y)
    P->>S: fit_transform(X)
    S->>V: check X, allow NaN
    V-->>S: clean X
    S-->>P: (X - mean) / scale
    P->>L: fit(X_scaled, y)
    L->>V: check X and y
    L->>L: _logistic_regression_path (L-BFGS)
    L-->>P: coef_, intercept_, classes_
    P-->>U: self
    U->>P: predict(X_new)
    P->>S: transform(X_new)
    P->>L: predict(X_scaled_new)
    L-->>U: labels
```

## The main loop of a model, as pseudocode

Simplified: this is the shape shared by hundreds of estimators.

```python
class MyEstimator(Mixin, BaseEstimator):
    def __init__(self, param=1.0):        # only store, never compute
        self.param = param

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y):
        X, y = validate_data(self, X, y, accept_sparse="csr")
        self._solve(X, y)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self._predict(X)

    def _solve(self, X, y):
        self.coef_ = ...                  # the actual algorithm
        self.n_iter_ = ...

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        return tags
```

The protocol is the outer shell. The algorithm is `_solve`. Everything else in the library is a variation of this shape.

## Section map

| Section | Question it answers | Main folders |
|---|---|---|
| §01 Estimator object model | What is an estimator, and what does the base class provide? | `sklearn/base.py`, `utils/_tags.py` |
| §02 Data validation | How does arbitrary input become a clean array? | `utils/validation.py` |
| §03 Pipelines and composites | How do estimators hold other estimators? | `pipeline.py`, `compose/` |
| §04 Preprocessing | How are features scaled, encoded and imputed? | `preprocessing/`, `impute/` |
| §05 Model selection | How is generalization estimated and tuned? | `model_selection/` |
| §06 Linear models | How are least squares, logistic and L1 problems solved? | `linear_model/`, `_loss/` |
| §07 Decision trees | How does one tree choose its splits? | `tree/` |
| §08 Ensembles | How do bagging and boosting combine trees? | `ensemble/` |
| §09 Neighbors and clustering | How do distance-based methods work? | `neighbors/`, `cluster/` |
| §10 Decomposition and manifold | How is high-dimensional data embedded? | `decomposition/`, `manifold/` |
| §11 SVM | How are kernel machines solved and wrapped? | `svm/` |
| §12 Metrics and scoring | How is a prediction turned into a number? | `metrics/` |
| §13 Extraction, datasets, inspection, config | Where does data come from, and how is a model inspected? | `feature_extraction/`, `datasets/`, `inspection/`, `_config.py` |
| §14 The rest | What is in the remaining estimators? | many top-level modules |
| §15 Source tree | Where is every file? | whole repo |

## Facts older posts get wrong

- **"scikit-learn is just a wrapper around SciPy."** Partly true for `LinearRegression` (`scipy.linalg.lstsq`) and `SVM` (libsvm/liblinear). But trees, KMeans, coordinate descent, SGD, histograms, text hashing and pairwise distances are scikit-learn's own Cython code. (§06, §07, §09, §11)
- **"The decision tree is recursive Python."** No: `DepthFirstTreeBuilder.build` uses an explicit stack in `_tree.pyx`, and the split scan is Cython with `nogil`. (§07)
- **"`Pipeline.fit` calls `fit` then `transform` on each step."** It calls `fit_transform` when the step has it, through a joblib cache. (§03)
- **"`clone` copies the fitted model."** No: it builds a new unfitted estimator from the constructor params only. (§01)
- **"`GridSearchCV` fits the best model on all data for every candidate."** No: it fits each candidate per fold, then refits only the winner once, and only if `refit` is set. (§05)
- **"`StandardScaler` cannot handle missing values."** It can: it validates with `ensure_all_finite="allow-nan"` and counts non-NaN samples per feature. (§04)
- **"`OneHotEncoder` encodes rows."** It encodes each column separately, with `categories_` per column, and unknown categories are handled per column too. (§04)
- **"`SVC.predict_proba` is free."** It needs `probability=True`, which runs Platt calibration (an extra internal cross-validation) and stores `probA_`/`probB_`. (§11)
- **"KMeans runs once by default."** `n_init="auto"` means 10 runs with random init, but 1 run with k-means++. (§09)
- **"`cross_validate` chooses the splitter itself from `cv=None`."** It delegates to `check_cv`, which picks `StratifiedKFold` only for classifiers with binary or multiclass `y`. (§05)
- **"Metrics and scorers are the same thing."** Metrics are `(y_true, y_pred)` functions. Scorers are `(estimator, X, y)` objects that call an estimator method first, and can flip the sign. (§12)
- **"Naive Bayes needs no validation."** Every NB estimator still calls `validate_data`, and `GaussianNB` adds `var_smoothing` to avoid zero variance. (§14)

## Glossary

| Term | Meaning |
|---|---|
| **Estimator** | An object with `fit`, and usually `predict` or `transform`. |
| **Mixin** | A class that adds one behaviour to an estimator (`ClassifierMixin`, `TransformerMixin`). |
| **Tags** | Metadata about what an estimator accepts and produces (`Tags` dataclass). |
| **Meta-estimator** | An estimator that takes another estimator as a parameter (`Pipeline`, `GridSearchCV`). |
| **Fitted attribute** | An attribute learned by `fit`, named with a trailing `_`. |
| **Transformer** | An estimator with `transform` (and usually `fit_transform`). |
| **Sparse matrix** | A matrix that stores only non-zero entries (SciPy CSR/CSC). |
| **Cython** | Python-like code compiled to C, used for the inner loops (`.pyx`). |
| **CV** | Cross-validation: fit on k-1 folds, score on the held-out fold, repeat. |
| **Scorer** | A callable `scorer(estimator, X, y)` wrapping a metric. |
| **Sample weight** | A per-row weight in the loss. |
| **Gram matrix** | `XᵀX`, used by linear solvers and kernel methods. |
| **Dual problem** | The optimization form used when `n_samples < n_features`. |
