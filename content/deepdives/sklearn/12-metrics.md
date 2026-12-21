# 12. Metrics and scoring

> Scope: `sklearn/metrics/` (`_classification.py`, `_regression.py`, `_ranking.py`, `_scorer.py`, `pairwise.py`, `cluster/`). Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["y_true, y_pred or y_score"] --> B["_check_targets / _check_reg_targets"]
    B --> C{"task"}
    C -->|"classification"| D["confusion_matrix, precision_recall_fscore_support, accuracy_score"]
    C -->|"probabilities / scores"| E["roc_auc_score, average_precision_score, log_loss, brier_score_loss"]
    C -->|"regression"| F["r2_score, mean_squared_error, mean_absolute_error"]
    C -->|"distance"| G["pairwise_distances -> euclidean_distances, cosine_distances"]
    D --> H["metric functions"]
    E --> H
    F --> H
    G --> H
    H --> I["make_scorer(metric) -> _Scorer"]
    I --> J["check_scoring(estimator, scoring) -> _MultimetricScorer"]
    J --> K["cross_validate / GridSearchCV"]
```

There are two layers here. The lower layer is a set of pure functions
`metric(y_true, y_pred) -> number`. The upper layer wraps them into *scorers*:
`scorer(estimator, X, y) -> number`. A scorer decides which estimator method to call
(`predict`, `predict_proba`, `decision_function`) before it applies the metric.

## What this part does

- **Classification metrics** (`_classification.py`): accuracy, confusion matrix,
  precision/recall/F-beta, ROC-related helpers, log loss, Brier score, Jaccard,
  Cohen's kappa, Matthews correlation, balanced accuracy, classification report,
  Hamming loss, hinge loss, class likelihood ratios.
- **Regression metrics** (`_regression.py`): R², MSE, RMSE, MAE, MAPE, MSLE,
  explained variance, median absolute error, max error, Tweedie/Poisson/Gamma
  deviance, D² scores.
- **Ranking metrics** (`_ranking.py`): ROC AUC, average precision, ROC curve,
  precision-recall curve, DET curve, DCG/NDCG, coverage error, label ranking loss,
  top-k accuracy.
- **Pairwise distances** (`pairwise.py` + `_pairwise_distances_reduction/`):
  `pairwise_distances`, `euclidean_distances`, `cosine_distances`,
  `haversine_distances`, `argkmin`-based neighbor search.
- **Cluster metrics** (`cluster/`): adjusted Rand index, silhouette, Davies–Bouldin,
  Calinski–Harabasz, mutual information.
- **Scoring** (`_scorer.py`): `get_scorer`, `make_scorer`, `check_scoring`,
  `get_scorer_names`, `_MultimetricScorer`, `_CurveScorer`.

**Inputs:** `y_true`, `y_pred` (labels), `y_score` (probabilities or decision values),
`sample_weight`, `labels`, `pos_label`, `average`.

**Outputs:** a float, an array per class, or a dict of named scores.

## File map

| Path | What it does |
|---|---|
| `metrics/_classification.py` | All label-based metrics (4000 lines). |
| `metrics/_regression.py` | All target-based metrics. |
| `metrics/_ranking.py` | Threshold-based metrics (ROC, PR, ranking). |
| `metrics/_scorer.py` | Scorer objects and the registry (`_SCORERS`). |
| `metrics/pairwise.py` | Distance and kernel functions between samples. |
| `metrics/_pairwise_distances_reduction/` | Cython `ArgKmin`, `RadiusNeighbors` engines used by neighbors and KMeans init. |
| `metrics/cluster/` | Clustering scores. |
| `metrics/_plot/` | Display classes (`ConfusionMatrixDisplay`, `RocCurveDisplay`, ...). |

## How it works, step by step

### 1. Shared target checking

`_check_targets(y_true, y_pred, sample_weight)`:
1. `type_of_target(y_true)` and `type_of_target(y_pred)` (from `utils/multiclass.py`).
2. For multilabel targets, both are turned into indicator matrices
   (`MultilabelBinarizer`-style conversion).
3. It raises when the two types are incompatible
   (`"Classification metrics can't handle a mix of ..."`).
4. It returns `(y_type, unique_labels, y_true, y_pred, sample_weight)`,
   with `unique_labels` from `np.unique` of both arrays.

`_check_reg_targets_with_floating_dtype` does the regression equivalent:
`check_array(y_true, y_pred)` with `multi_output=True`, consistent lengths, and the
`multioutput` policy (`"uniform_average"`, `"raw_values"`, `"variance_weighted"`).

### 2. Classification metrics

- `accuracy_score`: `sum(y_true == y_pred) / n`, or the weighted version.
- `confusion_matrix`: `_check_targets`, then labels are mapped to indices
  (`need_index_conversion` when the labels are not `0..n-1`), and the counts are
  built with a SciPy `coo_array` of `(true_index, pred_index)` pairs. Normalization
  is per row, per column, or global. Multilabel input is rejected: use
  `multilabel_confusion_matrix`.
- `precision_recall_fscore_support`: computes the per-class true/false positives and
  negatives, then `_prf_divide(tp, tp + fp, ...)` guards zero denominators with
  `zero_division`. `average` (`"binary"`, `"micro"`, `"macro"`, `"weighted"`,
  `"samples"`, `None`) reduces the per-class arrays.
- `classification_report` prints that table per class plus support.

### 3. Ranking metrics

`roc_auc_score`:
1. `y_score` is validated (`check_array`, consistent length) and the positive class
   is chosen (`pos_label`).
2. `_average_binary_score(partial(_binary_roc_auc_score), ...)` handles binary,
   multilabel, and multiclass (`multi_class="ovr"`: binarize each class;
   `"ovo"`: pairwise and average).
3. `_binary_roc_auc_score` computes `fpr, tpr, _ = roc_curve(y_true, y_score)`
   and `auc(fpr, tpr)` (the trapezoid rule, implemented in `auc` with
   `np.trapezoid`). With `max_fpr`, it returns the standardized partial AUC.

`average_precision_score` computes `precision, recall, _ = precision_recall_curve(...)`
and sums `(recall[i] - recall[i+1]) * precision[i]` (step-wise, not interpolated).

`roc_curve` calls `confusion_matrix_at_thresholds`, which sorts the scores and
builds cumulative TP/FP counts at each distinct threshold. It then optionally drops
intermediate points (`drop_intermediate`), adds a point at the origin, and returns
`fpr = fps / fps[-1]`, `tpr = tps / tps[-1]`.
`precision_recall_curve` builds on the same curve.

### 4. Regression metrics

`r2_score`:
```python
numerator   = sum(weight * (y_true - y_pred) ** 2, axis=0)     # residual SS
denominator = sum(weight * (y_true - mean(y_true)) ** 2, axis=0)  # total SS
r2 = 1 - numerator / denominator
```
Then the `multioutput` policy averages the per-column values (or returns them raw).
`mean_squared_error` is just `mean((y_true - y_pred)²)` with weights;
`root_mean_squared_error = sqrt(mse)`.

### 5. Pairwise distances

`pairwise_distances(X, Y, metric)`:
- `X is Y` and `metric="euclidean"` → `euclidean_distances`, which computes
  `sqrt(||x||² + ||y||² - 2 x·y)` and clips tiny negatives;
- supported shortcuts for `cosine`, `manhattan`, `haversine`, `nan_euclidean`;
- otherwise the generic path uses `DistanceMetric` (a Cython class) or SciPy's
  `cdist`/`pdist`, chunked by `pairwise_distances_chunked`.

Sparse matrices go through `_euclidean_distances` or the sparse-distance path.

### 6. The scorer layer

`make_scorer(score_func, response_method="predict", greater_is_better=True, **kwargs)`
returns `_Scorer(score_func, sign=±1, kwargs, response_method)`.

`_BaseScorer.__call__(estimator, X, y_true, **kwargs)`:
1. `_get_response_values(estimator, X, response_method)` calls the first available
   method among the response methods (for example `predict_proba`, then
   `decision_function`, then `predict`) and picks `pos_label` when available.
2. `score_func(y_true, y_pred, **kwargs)`.
3. Multiply by `sign`, so higher is always better (`neg_mean_squared_error` is
   `-mse`).

```mermaid
flowchart TD
    A["make_scorer(score_func, response_method)"] --> B["_Scorer(score_func, sign, kwargs)"]
    B --> C["scorer(estimator, X, y_true)"]
    C --> D{"response_method in order"}
    D -->|"predict_proba exists"| E["y_pred = estimator.predict_proba(X)"]
    D -->|"decision_function exists"| F["y_pred = estimator.decision_function(X)"]
    D -->|"predict"| G["y_pred = estimator.predict(X)"]
    E --> H["pick pos_label column if needed"]
    F --> H
    G --> H
    H --> I["score = score_func(y_true, y_pred, **kwargs)"]
    I --> J["return sign * score"]
```

`get_scorer("accuracy")` looks the name up in the registry `_SCORERS`
(built from `make_scorer` at import). `check_scoring(estimator, scoring)`:
- `None` → the estimator's own `score` method (or `_PassthroughScorer`),
- a string → `get_scorer`,
- a callable → itself,
- a list/dict → `_MultimetricScorer`.

`_CurveScorer` is the newer scorer that returns the full curve
(thresholds, values) for curve-based metrics, which is what enables threshold tuning.

## Key data structures

| Name | Main fields | Meaning |
|---|---|---|
| `_Scorer` | `_score_func`, `_sign`, `_kwargs`, `_response_method` | One metric wrapped as `scorer(estimator, X, y)`. |
| `_MultimetricScorer` | `_scorers: dict[str, _BaseScorer]` | A dict of named scorers, each called once per split. |
| `_PassthroughScorer` | `_estimator` | Forwards to `estimator.score`. |
| `_CurveScorer` | `_score_func`, `_sign`, `_kwargs`, `_thresholds`, `_response_method` | Returns curve data for threshold-based metrics. |
| `_SCORERS` registry | `dict[str, scorer]` | Every built-in name (`"accuracy"`, `"roc_auc"`, `"neg_mean_squared_error"`, ...). |

## Pseudocode

Simplified scorer call:

```python
class _Scorer:
    def __call__(self, estimator, X, y_true, **kwargs):
        y_pred = _get_response_values(estimator, X,
                                      response_method=self._response_method)
        score = self._score_func(y_true, y_pred, **self._kwargs, **kwargs)
        return self._sign * score              # -1 for losses, +1 for scores
```

Simplified ROC AUC:

```python
def roc_auc_score(y_true, y_score, average="macro", multi_class="raise"):
    y_true, y_score = check(...)
    if binary:
        fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label)
        return auc(fpr, tpr)                    # trapezoid area
    if multi_class == "ovr":
        per_class = [roc_auc_score(y_true == k, y_score[:, k])
                     for k in range(n_classes)]
        return {"macro": mean, "weighted": weighted_mean}[average](per_class)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `average` | classification, ranking | `"binary"`, `"micro"`, `"macro"`, `"weighted"`, `"samples"` or `None`. |
| `pos_label` | binary metrics | Which class is positive. |
| `labels` | classification | Which classes to include and in what order. |
| `sample_weight` | all metrics | Weighted sums. |
| `zero_division` | precision/recall/F | Value for `0/0` (`"warn"`, `0`, `1`). |
| `multioutput` | regression | `"uniform_average"`, `"raw_values"`, `"variance_weighted"`. |
| `max_fpr` | `roc_auc_score` | Partial AUC. |
| `multi_class` | `roc_auc_score`, `log_loss` | `"ovr"` or `"ovo"`. |
| `response_method` | `make_scorer` | Which estimator method to call. |
| `greater_is_better` | `make_scorer` | Sign flip for losses. |
| `scoring` | CV and search | Name, callable, list or dict of scorers. |

## How it connects

- **Model selection (§05):** `_fit_and_score` calls the scorer; `scoring=` accepts everything this section defines.
- **Estimator API (§01):** `ClassifierMixin.score` is accuracy, `RegressorMixin.score` is R².
- **Classifiers (§06, §07, §08, §11):** `predict_proba` and `decision_function` feed the ranking metrics.
- **Neighbors (§09):** `pairwise_distances` and the ArgKmin engine are the distance core.
- **Decomposition (§10):** explained variance is a metric in spirit.
- **Display:** `_plot/` classes turn these functions into images.

## Not confirmed

- The full `_pairwise_distances_reduction` Cython implementation was not read; only its role is described.
