# 01. The estimator object model

> Scope: `sklearn/base.py`, `sklearn/utils/_tags.py`, `sklearn/utils/metaestimators.py`, `sklearn/utils/_set_output.py`, `sklearn/_config.py`. Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["User: LogisticRegression(C=1.0)"] --> B["BaseEstimator.__init__ stores C as an attribute"]
    B --> C["fit(X, y)"]
    C --> D["_fit_context wrapper"]
    D --> E["_validate_params(): _parameter_constraints"]
    D --> F["validate_data(X, y)"]
    F --> G["check_X_y / check_array"]
    G --> H["Estimator._fit(X, y)"]
    H --> I["sets coef_, intercept_, classes_, n_features_in_"]
    I --> J["check_is_fitted on predict"]
    J --> K["predict / predict_proba / score"]
    K --> L["tags via get_tags(): classifier? sparse? requires y?"]
```

Every model in scikit-learn is an object with three habits: it is built from plain
constructor arguments, it learns from `fit`, and it answers with `predict` or `transform`.
The whole library depends on that one contract. A pipeline, a grid search and a scorer
all treat an estimator as a black box with the same small interface.

BaseEstimator does four jobs:
- It reads and writes parameters (`get_params`, `set_params`).
- It validates parameters before `fit`.
- It gives a text and HTML representation.
- It declares tags (what kind of estimator this is).

## What this part does

`BaseEstimator` is the root of almost every class in the library. It is in `sklearn/base.py`.
It does not implement learning. It implements the *protocol* around learning.

**Inputs:** constructor arguments from the user, data `X` and target `y`.

**Outputs:**
- A parameter dictionary, used by `clone`, `GridSearchCV`, `Pipeline.set_params`.
- Fitted attributes ending with an underscore (`coef_`, `classes_`, `n_features_in_`).
- Tags, used by checks, meta-estimators and the display layer.

The classes around it in `base.py` are mixins. A mixin is a small class that adds one
behaviour:
- `ClassifierMixin` adds `score` (accuracy) and classifier tags.
- `RegressorMixin` adds `score` (R²) and regressor tags.
- `TransformerMixin` adds `fit_transform`.
- `ClusterMixin` adds `fit_predict`.
- `DensityMixin`, `OutlierMixin`, `MetaEstimatorMixin`, `MultiOutputMixin` do the same for
  their kinds.

`LogisticRegression` is declared as
`class LogisticRegression(LinearClassifierMixin, SparseCoefMixin, BaseEstimator)`.
The order matters: mixins first, `BaseEstimator` last. `get_tags()` raises a clear error if
`BaseEstimator` is not in the MRO, because each mixin calls `super().__sklearn_tags__()`.

## File map

| Path | What it does |
|---|---|
| `sklearn/base.py` | `BaseEstimator`, all mixins, `clone`, `is_classifier`, `is_regressor`, `_fit_context`. |
| `sklearn/utils/_tags.py` | Dataclasses `InputTags`, `TargetTags`, `TransformerTags`, `ClassifierTags`, `RegressorTags`, `Tags`; `get_tags()`. |
| `sklearn/utils/metaestimators.py` | `_BaseComposition`, `available_if`, `_safe_split`: helpers for estimators that hold other estimators. |
| `sklearn/utils/_set_output.py` | `_SetOutputMixin`: the `set_output(transform="pandas")` support. |
| `sklearn/utils/validation.py` | `validate_data`, `check_array`, `check_X_y`, `check_is_fitted`. |
| `sklearn/_config.py` | Global and thread-local config: `get_config`, `set_config`, `config_context`. |
| `sklearn/exceptions.py` | `NotFittedError`, `ConvergenceWarning`, `DataConversionWarning`, `FitFailedWarning`, `UndefinedMetricWarning`. |

## How it works, step by step

### 1. Parameters live as attributes with the same names

`BaseEstimator._get_param_names()` inspects `__init__` with `inspect.signature`. It rejects
`*args` and `**kwargs`: "scikit-learn estimators should always specify their parameters in
the signature of their `__init__` (no varargs)". It returns the sorted names, without `self`.

`get_params(deep=True)` reads each name with `getattr(self, key)`. If a value is itself an
estimator or has `get_params`, it adds nested keys with a double underscore:
`"clf__C"`. `set_params(**params)` splits each key on `"__"`, walks into the nested object
and calls `setattr` on the last part. It raises `ValueError` for an unknown parameter.

`clone(estimator)` builds a new, unfitted copy. It calls `_clone_parametrized`:
1. `klass = estimator.__class__`
2. `new_object_params = estimator.get_params(deep=False)`
3. each value is cloned again (recursively)
4. `klass(**new_object_params)`
5. it copies `__sklearn_clone__` override if the class defines one.

Clone never copies fitted state. That is why a grid search can reuse the same template
estimator for every candidate.

```mermaid
sequenceDiagram
    participant G as GridSearchCV
    participant T as template estimator
    participant C as clone(template)
    participant F as fit(X_train, y_train)
    G->>T: get_params(deep=False)
    G->>C: construct with the same params
    G->>C: set_params(**candidate)
    G->>F: fit on one fold
    F-->>G: fitted clone, test score
    Note over C: fitted attributes stay in the clone, never in the template
```

### 2. Validation is a decorator around fit

Most `fit` methods are decorated with `@_fit_context(prefer_skip_nested_validation=...)`.
The wrapper in `base.py`:
1. reads `get_config()["skip_parameter_validation"]`;
2. skips validation if this is a repeated `partial_fit` on an already fitted estimator;
3. calls `estimator._validate_params()`;
4. enters `config_context(...)` and `callback_management_context(estimator)`;
5. calls the real `fit`.

`_validate_params()` reads the class attribute `_parameter_constraints`. That is a dict
`param_name -> list of constraint objects` such as `[Interval(Real, 0, None, closed="left")]`.
`validate_parameter_constraints` checks each value and raises `InvalidParameterError`.
The same dict is used by tests and by the HTML docs.

Data validation is separate. `validate_data(self, X, y, ...)` in `utils/validation.py`
calls `check_X_y` or `check_array`, then `_check_feature_names` and `_check_n_features`.
It stores `n_features_in_` and `feature_names_in_` on the estimator. `check_X_y` is
`check_array(X)` plus `_check_y(y)`: same number of rows, 1D or 2D target, numeric target
when `y_numeric=True`.

`check_array` is long and strict. It converts lists to arrays, rejects object arrays
unless `dtype=object` is allowed, rejects NaN/inf unless `ensure_all_finite=False`,
checks sparse formats, dense/sparse requirements, and the minimum sample count.
Its options are the tags of the estimator (`allow_nan`, `sparse`, ...).

### 3. Fitted state is an underscore convention

After `fit`, the estimator holds attributes that end with `_`. Before `fit` they do not
exist. `check_is_fitted(estimator)` looks for any such attribute (or `__sklearn_is_fitted__`),
and raises `NotFittedError` when there is none. `predict` usually starts with:

```python
check_is_fitted(self)
```

`_is_fitted` and `_estimator_has` in `utils/validation.py` implement the details.

### 4. Tags describe the estimator

Since 1.6 tags are dataclasses, not a dict (`utils/_tags.py`). `BaseEstimator.__sklearn_tags__`
returns a `Tags` object. Each mixin overrides it and calls `super()`:
- `ClassifierMixin` sets `estimator_type="classifier"`, `classifier_tags=ClassifierTags(...)`.
- `RegressorMixin` sets `estimator_type="regressor"`.
- `TransformerMixin` sets `transformer_tags=TransformerTags(...)`.

`get_tags(est)` is the safe accessor. It works for third-party estimators too: it calls
`est.__sklearn_tags__()` and turns a missing base into an explanatory `AttributeError`.

Tags drive:
- `is_classifier`, `is_regressor`, `is_clusterer`, `is_outlier_detector`;
- whether `cross_validate` uses `StratifiedKFold`;
- whether a meta-estimator can pass sparse data;
- which common tests run.

### 5. Composition and output configuration

`MetaEstimatorMixin` marks an estimator that holds another estimator. `_BaseComposition`
in `utils/metaestimators.py` gives it `_get_params`, `_set_params` and `_validate_names`
so `Pipeline` and `ColumnTransformer` can expose `step__param` keys.

`TransformerMixin` also inherits `_SetOutputMixin`. `set_output(transform="pandas")` wraps
`transform` and `fit_transform` so they return a DataFrame with feature names from
`get_feature_names_out`. The wrapper is built in `utils/_set_output.py`.

## Key data structures

| Class | Main fields | Meaning |
|---|---|---|
| `Tags` | `estimator_type`, `target_tags`, `transformer_tags`, `classifier_tags`, `regressor_tags`, `array_api_support`, `no_validation`, `requires_fit`, `input_tags` | One dataclass with every capability of an estimator. |
| `InputTags` | `one_d_array`, `two_d_array`, `three_d_array`, `sparse`, `categorical`, `string`, `dict`, `positive_only`, `allow_nan`, `pairwise` | What X may be. |
| `TargetTags` | `required`, `one_d_labels`, `two_d_labels`, `positive_only`, `multi_output`, `single_output` | What y may be. |
| `ClassifierTags` | `poor_score`, `multi_class`, `multi_label` | Classifier details. |
| `TransformerTags` | `preserves_dtype` | Which dtypes survive a transform. |

## Pseudocode

Simplified: the life of one estimator call.

```python
class BaseEstimator:
    @classmethod
    def _get_param_names(cls):
        params = inspect.signature(cls.__init__).parameters
        assert no VAR_POSITIONAL and no VAR_KEYWORD
        return sorted(p.name for p in params if p.name != "self")

    def get_params(self, deep=True):
        out = {}
        for key in self._get_param_names():
            value = getattr(self, key)
            if deep and hasattr(value, "get_params"):
                out.update((key + "__" + k, v) for k, v in value.get_params().items())
            out[key] = value
        return out

    def __sklearn_tags__(self):
        return Tags(estimator_type=None, target_tags=TargetTags(required=False))

class ClassifierMixin:
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        tags.classifier_tags = ClassifierTags(...)
        tags.target_tags.required = True
        return tags

def _fit_context(prefer_skip_nested_validation):
    def decorator(fit_method):
        def wrapper(estimator, *args, **kwargs):
            if not get_config()["skip_parameter_validation"]:
                estimator._validate_params()
            with config_context(skip_parameter_validation=prefer_skip_nested_validation):
                return fit_method(estimator, *args, **kwargs)
        return wrapper
    return decorator
```

## Knobs

| Setting | Where | Effect |
|---|---|---|
| `assume_finite` | `set_config` | Skips the finite check in `check_array` (faster, unsafe). |
| `array_api_dispatch` | `set_config` | Turns on the Array API path. |
| `transform_output` | `set_config` | `"pandas"` or `"polars"` for every `set_output` transformer. |
| `skip_parameter_validation` | `set_config` | Skips `_validate_params` inside `fit`. |
| `working_memory` | `set_config` / `check_memory` | Temp folder and memory limit for joblib chunks. |
| `_parameter_constraints` | class attribute | The only allowed values for each constructor argument. |

## How it connects

- **Pipelines (§03):** `Pipeline.get_params` walks `step__param` keys, which exist because
  every step implements `get_params`.
- **Model selection (§05):** `clone` makes each candidate independent; `is_classifier`
  chooses the CV splitter; `score` is the default scorer.
- **Validation (§02):** every estimator's `fit` funnels through `validate_data`.
- **Every algorithm section (§06 onward):** the algorithm only implements `_fit`, `predict`
  and `__sklearn_tags__`. The protocol around it is this section.
- **Display and docs:** `ReprHTMLMixin` and `_HTMLDocumentationLinkMixin` build the rich
  representation and the link to the user guide, from the class name and params.

## Not confirmed

- None.
