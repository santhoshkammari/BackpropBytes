# 04. Preprocessing and transformers

> Scope: `sklearn/preprocessing/`, `sklearn/impute/`. Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart LR
    A["X raw"] --> B{"what is wrong?"}
    B -->|"NaN"| C["SimpleImputer / KNNImputer / IterativeImputer"]
    B -->|"different scales"| D["StandardScaler / MinMaxScaler / RobustScaler"]
    B -->|"text categories"| E["OneHotEncoder / OrdinalEncoder"]
    B -->|"skewed"| F["PowerTransformer / QuantileTransformer"]
    B -->|"non-linear"| G["PolynomialFeatures / SplineTransformer / KBinsDiscretizer"]
    C --> H["X clean"]
    D --> H
    E --> H
    F --> H
    G --> H
    H --> I["next pipeline step"]
```

Every preprocessing class is a transformer: `fit` learns statistics from the training data,
`transform` applies them. The learned state always ends with `_`: `mean_`, `scale_`,
`categories_`, `statistics_`, `lambdas_`, `bin_edges_`.

The golden rule is in the code: `transform` calls `validate_data(self, X, reset=False)`.
It checks that the new data has the same number of features as the training data.
It never re-learns the statistics.

## What this part does

`sklearn/preprocessing/` turns raw feature values into a numeric matrix that a model can
use well:
- **scaling** (`_data.py`): `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`,
  `RobustScaler`, `Normalizer`, `Binarizer`, `KernelCenterer`,
  `QuantileTransformer`, `PowerTransformer`.
- **encoding** (`_encoders.py`): `OneHotEncoder`, `OrdinalEncoder`, plus
  target encoders in `_target_encoder.py`.
- **expansion** (`_polynomial.py`, `_discretization.py`): `PolynomialFeatures`,
  `SplineTransformer`, `KBinsDiscretizer`.
- **labels** (`_label.py`): `LabelEncoder`, `MultiLabelBinarizer`.

`sklearn/impute/` fills missing values: `SimpleImputer`, `MissingIndicator`,
`KNNImputer`, `IterativeImputer`.

**Inputs:** array-like `X`, sometimes `y` (target encoders) and `sample_weight`.

**Outputs:** a numeric array or sparse matrix, with `n_features_in_` and
`get_feature_names_out()`.

## File map

| Path | What it does |
|---|---|
| `sklearn/preprocessing/_data.py` | All scalers and distribution transforms (nearly 4000 lines). |
| `sklearn/preprocessing/_encoders.py` | `_BaseEncoder`, `OneHotEncoder`, `OrdinalEncoder`. |
| `sklearn/preprocessing/_polynomial.py` | `PolynomialFeatures`, `SplineTransformer`. |
| `sklearn/preprocessing/_discretization.py` | `KBinsDiscretizer`. |
| `sklearn/preprocessing/_label.py` | `LabelEncoder`, `LabelBinarizer`, `MultiLabelBinarizer`. |
| `sklearn/preprocessing/_target_encoder.py` | Smoothed target encoding with cross-fitting. |
| `sklearn/impute/_base.py` | `_BaseImputer`, `SimpleImputer`, `MissingIndicator`. |
| `sklearn/impute/_knn.py` | `KNNImputer` (uses the neighbor machinery of §09). |
| `sklearn/impute/_iterative.py` | `IterativeImputer` (round-robin regression). |

## How it works, step by step

### 1. Scaler: incremental mean and variance

`StandardScaler._partial_fit` is the core of `_data.py`.

1. `validate_data(..., accept_sparse=("csr", "csc"), ensure_all_finite="allow-nan")`.
   NaN is allowed here, because Scaler ignores missing values in its statistics.
2. `sample_weight` is normalized with `_check_sample_weight`.
3. First call: `n_samples_seen_ = zeros(n_features)`. Later calls: it may be a scalar,
   and it is expanded to one count per feature.
4. Sparse input: `with_mean=True` is refused (centering a sparse matrix would make it
   dense). It uses `mean_variance_axis` on the first pass and `incr_mean_variance_axis`
   on later passes.
5. Dense input: `_incremental_mean_and_var(X, mean_, var_, n_samples_seen_, sample_weight)`
   updates the running sums, the count per feature (NaN-aware) and the variance.
6. `scale_ = sqrt(var_)`, then `_handle_zeros_in_scale` replaces zeros with 1
   (constant features stay constant instead of dividing by zero).

`transform` computes `(X - mean_) / scale_`, in place when `copy=False`.
`inverse_transform` reverses it: `X * scale_ + mean_`.

The other scalers follow the same shape with different statistics:
- `MinMaxScaler`: `min_`, `max_`, then `(X - min_) / (max_ - min_) * range + feature_range[0]`.
- `MaxAbsScaler`: `max_abs_`, divide by it. Keeps sparsity.
- `RobustScaler`: `center_` = median, `scale_` = IQR (or a percentile range).
- `Normalizer`: no statistics, it scales each *row* to unit norm (`l1`, `l2`, `max`).
- `Binarizer`: threshold each value.
- `KernelCenterer`: centers a kernel matrix in feature space.

### 2. `PowerTransformer` and `QuantileTransformer`

`PowerTransformer._fit`:
1. Checks that the input is positive for Box-Cox (the check is `check_positive=True`).
2. For each column, finds the best `lambda_` by maximum likelihood:
   `_box_cox_optimize` or `_yeo_johnson_optimize` (a scalar optimizer around the
   log-likelihood).
3. Optional standardization with an inner `StandardScaler`.

`QuantileTransformer` fits the empirical distribution with `np.interp` control points
(`references_`, `quantiles_`), then maps values to a uniform or normal distribution.
`n_quantiles` caps the number of points for speed.

### 3. `OneHotEncoder`: categories first, indices second

`_BaseEncoder._fit`:
1. `validate_data(self, X=X, reset=True, skip_check_array=True)` and `_check_X`.
2. For each column, if `categories="auto"`, `categories_ = unique(Xi)`, else the given
   list (checked: sorted, no duplicates, NaN last).
3. With `max_categories` or `min_frequency`, it also computes counts and
   `_fit_infrequent_category_mapping`.
4. `_check_infrequent_enabled` sets `_infrequent_enabled`.

`_transform`:
1. Per column, `X_int[:, i] = _encode(Xi, uniques=categories_[i])`. Unknown values get `-1`.
2. `X_mask` is `False` for unknown values.
3. `handle_unknown` decides the response: `"error"` raises,
   `"ignore"` gives all zeros, `"infrequent_if_exist"` maps to the infrequent column,
   `"warn"` warns and continues.
4. Returns `(X_int, X_mask)`; the public `transform` turns them into a dense or
   sparse one-hot matrix with `_map_infrequent_categories` and `n_features` arithmetic.

The encoder stores the whole state in `categories_`, `_infrequent_indices` and
`drop_idx_` (when `drop="first"` or `drop="if_binary"`).

```mermaid
flowchart TD
    A["X column i"] --> B["_encode(Xi, categories_[i])"]
    B --> C{"value known?"}
    C -->|"yes"| D["index >= 0, mask True"]
    C -->|"no"| E["index = -1, mask False"]
    D --> F["_map_infrequent_categories"]
    E --> G{"handle_unknown"}
    G -->|"error"| H["ValueError"]
    G -->|"ignore"| I["all-zero row"]
    G -->|"infrequent_if_exist"| F
    F --> J["one-hot: cols = sum(categories - drop)"]
    I --> J
    J --> K["hstack over columns, sparse if density low"]
```

### 4. `SimpleImputer`

`fit`:
1. `_validate_input(X, in_fit=True)` calls `validate_data` with
   `ensure_all_finite="allow-nan"` and a dtype that can hold the missing marker.
2. `statistics_` is filled per column:
   - sparse: `_sparse_fit` walks `X.indptr`/`X.data`, removes masked values and counts
     implicit zeros;
   - dense: `_dense_fit` uses a masked array or `np.nan*` functions.
   - Strategies: `mean`, `median`, `most_frequent`, `constant`, or a callable.
   - Empty columns are dropped unless `keep_empty_features=True`.
3. `_fit_indicator(missing_mask)` fills `indicator_` when `add_indicator=True`.

`transform` replaces every missing value by its column's statistic. With
`add_indicator=True` it appends `MissingIndicator` columns.

`KNNImputer` is different: it finds neighbors with the machinery of §09 and averages
their known values. `IterativeImputer` fits one regressor per column in a round-robin,
each time using the other columns as input.

### 5. `PolynomialFeatures` and `KBinsDiscretizer`

`PolynomialFeatures.fit` generates the degree combinations (`combinations`), stores
`n_output_features_`, and `transform` evaluates them with `_calc_expanded_denses`
(or a sparse path with `interaction_only`).
`KBinsDiscretizer.fit` builds `bin_edges_` per column from `strategy`
(`"uniform"`, `"quantile"`, `"kmeans"`), then `transform` assigns each value to a bin
and optionally one-hot encodes it.

## Key data structures

| Estimator | Fitted attributes | Meaning |
|---|---|---|
| `StandardScaler` | `mean_`, `var_`, `scale_`, `n_samples_seen_` | Per-feature statistics; `n_samples_seen_` is an int or an array. |
| `MinMaxScaler` | `min_`, `max_`, `scale_`, `data_min_`, `data_max_`, `data_range_` | Range mapping to `feature_range`. |
| `OneHotEncoder` | `categories_`, `drop_idx_`, `_infrequent_indices`, `_default_to_infrequent_mappings` | Per-column category lists and mapping tables. |
| `SimpleImputer` | `statistics_`, `indicator_` | Fill value per column; optional missing mask. |
| `PowerTransformer` | `lambdas_`, `_scaler` | One lambda per column. |
| `KBinsDiscretizer` | `bin_edges_`, `n_bins_` | Edges per column. |
| `PolynomialFeatures` | `powers_`, `n_output_features_` | Exponents of each output column. |

## Pseudocode

Simplified `StandardScaler`:

```python
def _partial_fit(self, X, sample_weight):
    first = not hasattr(self, "n_samples_seen_")
    X = validate_data(self, X, accept_sparse=("csr", "csc"),
                      ensure_all_finite="allow-nan", reset=first)
    if first:
        self.n_samples_seen_ = zeros(X.shape[1])

    if sparse.issparse(X):
        assert not self.with_mean            # centering would densify
        self.mean_, self.var_, self.n_samples_seen_ = incr_mean_variance_axis(
            X, last_mean=self.mean_, last_var=self.var_,
            last_n=self.n_samples_seen_, weights=sample_weight)
    else:
        self.mean_, self.var_, self.n_samples_seen_ = _incremental_mean_and_var(
            X, self.mean_, self.var_, self.n_samples_seen_, sample_weight)

    if self.with_std:
        self.scale_ = _handle_zeros_in_scale(sqrt(self.var_))
    return self


def transform(self, X):
    X = validate_data(self, X, reset=False, copy=self.copy)
    return (X - self.mean_) / self.scale_
```

## Knobs

| Knob | Estimator | Effect |
|---|---|---|
| `with_mean`, `with_std` | `StandardScaler` | Center and/or scale. `with_mean=False` needed for sparse. |
| `feature_range` | `MinMaxScaler` | Output interval (default `(0, 1)`). |
| `quantile_range` | `RobustScaler` | Percentile range for the scale (default `(25.0, 75.0)`). |
| `method` | `PowerTransformer` | `"yeo-johnson"` (any values) or `"box-cox"` (positive only). |
| `n_quantiles`, `output_distribution` | `QuantileTransformer` | Resolution and output shape (`"uniform"`/`"normal"`). |
| `handle_unknown`, `min_frequency`, `max_categories`, `drop` | `OneHotEncoder` | Unknown categories, infrequent grouping, dummy columns. |
| `strategy`, `fill_value`, `missing_values`, `add_indicator` | `SimpleImputer` | How to fill, what counts as missing, extra mask columns. |
| `degree`, `interaction_only`, `include_bias` | `PolynomialFeatures` | Which products to build. |
| `n_bins`, `strategy`, `encode` | `KBinsDiscretizer` | Bin count, edges, output encoding. |
| `n_neighbors` | `KNNImputer` | Neighbors used for the average. |

## How it connects

- **Estimator API (§01):** every class follows the attribute and underscore rules, and `get_feature_names_out` comes from `OneToOneFeatureMixin` / `ClassNamePrefixFeaturesOutMixin`.
- **Validation (§02):** `validate_data(..., reset=False)` in `transform` is what prevents train/test skew.
- **Pipelines (§03):** these are the usual intermediate steps; `ColumnTransformer` sends different dtypes to different encoders.
- **Trees and ensembles (§07, §08):** do not need scaling; linear models and SVMs (§06, §11) do.
- **Neighbors (§09):** `Normalizer` and `StandardScaler` decide the distance, so they change neighbor results.
- **Imputation and density:** `IterativeImputer` reuses regressors from §06.

## Not confirmed

- `_target_encoder.py` exists at this commit, but its internal algorithm is only summarized here; it was not read line by line.
