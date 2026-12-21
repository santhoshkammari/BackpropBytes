# 02. Data validation and helpers

> Scope: `sklearn/utils/validation.py`, `sklearn/utils/_array_api.py` (only its role in validation), `sklearn/utils/multiclass.py` (as used by `check_X_y` callers). Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["estimator.fit(X, y)"] --> B["validate_data(self, X, y, accept_sparse=..., ...)"]
    B --> C["_check_feature_names(self, X, reset=True)"]
    B --> D{"y is None?"}
    D -->|"yes"| E["check_array(X)"]
    D -->|"no"| F["check_X_y(X, y)"]
    F --> G["check_array(X)"]
    F --> H["_check_y(y)"]
    H --> H1["column_or_1d"]
    H --> H2["_assert_all_finite"]
    E --> I["_check_n_features(self, X, reset)"]
    G --> I
    I --> J["X, y ready for the algorithm"]
    A --> K["check_is_fitted(self) in predict"]
```

`validation.py` is the gate every estimator passes through before it touches data.
It turns any array-like object into a well-behaved NumPy array or sparse matrix,
or stops with a clear error. It also holds the small helpers that many modules share:
sample counting, random state, sample weights, feature names.

## What this part does

The module has three layers:

1. **Shape and type checks** for `X` and `y`: `check_array`, `check_X_y`, `_check_y`,
   `column_or_1d`, `_num_samples`, `_num_features`, `check_consistent_length`.
2. **Estimator bookkeeping**: `validate_data`, `_check_n_features`, `_check_feature_names`,
   `_check_feature_names_in`, `check_is_fitted`, `_is_fitted`.
3. **Small shared utilities**: `check_random_state`, `_check_sample_weight`, `check_scalar`,
   `indexable`, `check_memory`, `check_symmetric`, `_check_psd_eigenvalues`.

**Inputs:** anything the user passes: lists, tuples, DataFrames, Series, NumPy arrays,
SciPy sparse matrices, pandas nullable arrays, Python generators.

**Outputs:** a validated `X` (dense or sparse, 2D, numeric when required) and `y`
(1D, or 2D when `multi_output=True`), plus attributes on the estimator.

The module is careful by default. A wrong input gives an error that names the estimator
and the input (`input_name="X"`), not a random traceback deep inside an algorithm.

## File map

| Path | What it does |
|---|---|
| `sklearn/utils/validation.py` | All checks above (3064 lines). |
| `sklearn/utils/_array_api.py` | Dispatches the same operations to NumPy, CuPy, PyTorch or JAX arrays. |
| `sklearn/utils/multiclass.py` | `check_classification_targets`, `type_of_target`, used after `check_X_y` by classifiers. |
| `sklearn/utils/sparsefuncs.py` | Sparse helpers that `check_array` and estimators call (CSR row norms, in-place scaling). |
| `sklearn/utils/_indexing.py` | `_safe_indexing`, `_safe_assign`, used to slice rows and columns in cross-validation. |
| `sklearn/utils/class_weight.py` | `compute_class_weight`, `compute_sample_weight`, another family of input helpers. |

## How it works, step by step

### 1. `indexable` and shape discovery

`indexable(*iterables)` converts generators and other non-indexable objects into lists
(through `_make_indexable`). Most of scikit-learn needs to index rows, so this happens early.

`_num_samples(x)` handles arrays (`.shape[0]`), sparse matrices, DataFrames, sequences
(`len`) and scalars (which raise `TypeError`). `_num_features(X)` returns
`X.shape[1]` if 2D, `1` for 1D, or the length of a list of lists.
`check_consistent_length(*arrays)` raises when their sample counts differ.

### 2. `check_array`: the main gate

The order of work in `check_array` is:

1. Reject `None` and scalars (`ValueError`, `TypeError`).
2. If pandas: early-convert object, string and extension dtypes
   (`_pandas_dtype_needs_early_conversion`), then `np.asarray` or `sparse` conversion.
3. If sparse: `_ensure_sparse_format` checks the allowed formats
   (`accept_sparse`), converts to the first allowed one, checks 32-bit indices
   (`_check_large_sparse`) and, with `ensure_all_finite`, calls the sparse finite check.
4. Dense: ensure ndarray, promote to at least 1D, check complex data
   (`_ensure_no_complex_data`), then cast with `dtype` rules:
   `None` keeps it, `"numeric"` keeps numeric and casts object to float,
   a list of dtypes casts only if the current one is not in the list.
5. Check `ensure_2d`, `allow_nd` (else at most 2D), `ensure_min_samples`,
   `ensure_min_features`.
6. Check finiteness with `_assert_all_finite` or `assert_all_finite`,
   which supports `ensure_all_finite="allow-nan"`.
7. Check non-negativity for `ensure_non_negative=True`.

Pandas is only a transport format. After `check_array`, an estimator sees NumPy or SciPy.
Feature names are saved separately, in `feature_names_in_`.

```mermaid
flowchart TD
    I["input: list, DataFrame, ndarray, sparse"] --> N{"None or scalar?"}
    N -->|"yes"| ERR["ValueError / TypeError"]
    N -->|"no"| P{"pandas?"}
    P -->|"yes"| PC["early dtype conversion, asarray"]
    P -->|"no"| S{"sparse?"}
    PC --> S
    S -->|"yes"| SF["_ensure_sparse_format: format, 32-bit indices, finite"]
    S -->|"no"| D["ndarray, at least 1D, no complex"]
    D --> DT["cast to dtype policy"]
    SF --> SH["shape checks: 2D, min samples, min features"]
    DT --> SH
    SH --> FIN["finite check: True, False or allow-nan"]
    FIN --> O["validated X"]
```

### 3. `check_X_y` and `_check_y`

`check_X_y` calls `check_array` on `X`, then `_check_y` on `y`, then
`check_consistent_length(X, y)`.

`_check_y` has two paths:
- `multi_output=True`: `y` goes through `check_array` with `accept_sparse="csr"`,
  `ensure_2d=False`, `dtype=None`. This allows multilabel indicator matrices.
- default: `column_or_1d(y, warn=True)` (a `DataConversionWarning` if it was a
  column vector), then `_assert_all_finite` and `_ensure_no_complex_data`.
  With `y_numeric=True`, an object target is cast to float64.

Classification target semantics (continuous, binary, multiclass, multilabel) are not
checked here. `check_classification_targets` in `multiclass.py` does that, and classifiers
call it after `validate_data`.

### 4. `validate_data` ties it to the estimator

`validate_data(_estimator, X, y, reset=True, ...)` is the one call used inside `fit`:

1. `_check_feature_names(estimator, X, reset=reset)`:
   - on reset it stores `feature_names_in_` if `X` has string column names;
   - otherwise it checks that new names match the old ones.
2. Reads `get_tags(estimator)` and raises when `y` is required but `None`
   (`target_tags.required`).
3. Chooses `check_array(X)` / `_check_y(y)` / `check_X_y(X, y)` /
   two separate `check_array` calls when `validate_separately` is set.
4. `_check_n_features(estimator, X, reset)`:
   - on reset it stores `n_features_in_`;
   - otherwise it raises `ValueError` if the count changed.

`skip_check_array=True` is for meta-estimators that already validated the data and only
want the feature-name bookkeeping.

### 5. `check_is_fitted`

`check_is_fitted(estimator, attributes=None)` first returns without error when the
`requires_fit` tag is false (a stateless transformer). Otherwise `_is_fitted`:
- uses `__sklearn_is_fitted__` if the estimator defines it;
- else checks the given attributes;
- else looks for any attribute that ends with `_` and does not start with `__`.

It raises `NotFittedError`, a subclass of both `ValueError` and `AttributeError`,
so old code that caught either one still works.

### 6. The small helpers

| Helper | Behaviour |
|---|---|
| `check_random_state(seed)` | `None` → the global `np.random` singleton; int → `RandomState(seed)`; existing `RandomState`/`Generator` → itself; else `ValueError`. |
| `_check_sample_weight(weights, X, dtype, ensure_non_negative)` | `None` → ones of the right dtype and length; scalar → filled; array → shape and length checked. |
| `check_scalar(x, name, target_type, min_val, max_val)` | Checks one constructor value and returns it. |
| `check_memory(memory)` | `None` → `Memory` in a temp folder; str/Path → `Memory(location)`; existing `Memory` → itself. |
| `check_symmetric(array)` | Warns or raises if `A != A.T` beyond a tolerance. |
| `_check_psd_eigenvalues` | Clips tiny negative eigenvalues, warns on real ones. |

## Key data structures

There is no class in this module. The "structure" is the contract of `check_array`:

| Argument | Default | Meaning |
|---|---|---|
| `accept_sparse` | `False` | Allowed sparse formats, e.g. `"csr"` or `["csr", "csc"]`. |
| `dtype` | `"numeric"` | `None`, a dtype, a list of dtypes, or `"numeric"`. |
| `ensure_all_finite` | `True` | `True`, `False` or `"allow-nan"`. |
| `ensure_2d` | `True` | Require 2 dimensions. |
| `allow_nd` | `False` | Allow more than 2 dimensions (images). |
| `ensure_min_samples` / `ensure_min_features` | `1` / `1` | Minimum shape. |
| `estimator` / `input_name` | `None` / `""` | Used only to build error messages. |

## Pseudocode

Simplified `validate_data`, the call inside every `fit`:

```python
def validate_data(estimator, X, y, reset=True, **check_params):
    _check_feature_names(estimator, X, reset=reset)      # feature_names_in_
    if y is None and get_tags(estimator).target_tags.required:
        raise ValueError("This estimator requires y")

    if y is None:
        X = check_array(X, input_name="X", estimator=estimator, **check_params)
        out = X
    else:
        X, y = check_X_y(X, y, estimator=estimator, **check_params)
        out = (X, y)

    _check_n_features(estimator, X, reset=reset)          # n_features_in_
    return out


def check_X_y(X, y, multi_output=False, **kw):
    X = check_array(X, **kw)
    y = _check_y(y, multi_output=multi_output)
    check_consistent_length(X, y)
    return X, y


def _check_y(y, multi_output=False):
    if multi_output:
        return check_array(y, accept_sparse="csr", ensure_2d=False, dtype=None)
    y = column_or_1d(y, warn=True)
    _assert_all_finite(y)
    return y
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `accept_sparse` | per estimator, from tags | Which sparse formats are allowed. |
| `ensure_all_finite` | `check_array`; tag `allow_nan` | Reject NaN/inf, allow NaN, or allow anything. |
| `dtype` | `check_array` | Casting policy. |
| `assume_finite` | `set_config` | Skips the finite check globally (faster, unsafe). |
| `validate_separately` | `validate_data` | Validate X and y with different options. |
| `skip_check_array` | `validate_data` | Only do name and feature-count bookkeeping. |

## How it connects

- **Estimator API (§01):** `_fit_context` runs parameter validation; `validate_data` runs data validation.
- **Pipelines (§03):** pipeline steps each validate their own data; `ColumnTransformer`
  validates the column selectors.
- **Model selection (§05):** `_safe_split` slices `X, y` with the CV indices, then each
  estimator validates the slice again; `indexable` keeps that slicing cheap.
- **Every algorithm (§06 onward):** `check_array(..., accept_sparse="csr")` is the
  first line of most `fit` methods.
- **Metrics (§12):** `check_array` and `column_or_1d` are reused on `y_true`/`y_pred`.

## Not confirmed

- The exact minimum dependency behaviour of `_array_api.py` is not covered in this guide; only its role as a dispatch layer is stated.
