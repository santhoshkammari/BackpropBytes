# 03. Pipelines and composite estimators

> Scope: `sklearn/pipeline.py`, `sklearn/compose/_column_transformer.py`, `sklearn/compose/_target.py`. Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart LR
    A["X raw"] --> B["Pipeline"]
    B --> C["ColumnTransformer"]
    C --> C1["num: SimpleImputer -> StandardScaler"]
    C --> C2["cat: SimpleImputer -> OneHotEncoder"]
    C1 --> D["hstack"]
    C2 --> D
    D --> E["final estimator: LogisticRegression"]
    E --> F["predict / predict_proba"]
```

A pipeline is an estimator made of other estimators. `fit` runs each step in order:
transformers get `fit_transform`, the last step gets `fit`. `predict` and `transform`
replay the same steps, using the fitted transformers.

`ColumnTransformer` is the branch. It sends different columns to different
transformers, then joins the results. `FeatureUnion` is the simpler parallel form:
every transformer sees all of `X`, and the outputs are concatenated.

## What this part does

- **`Pipeline`** (`pipeline.py`) chains steps. It also exposes every nested parameter
  as `step__param`, so grid search can tune any step.
- **`FeatureUnion`** runs transformers in parallel on the same input.
- **`ColumnTransformer`** (`compose/_column_transformer.py`) runs transformers in
  parallel on different column subsets, including a `"remainder"` group.
- **`TransformedTargetRegressor`** (`compose/_target.py`) transforms `y` for the
  regressor and inverts it for predictions.

**Inputs:** `X`, `y`, a list of `(name, estimator)` pairs.

**Outputs:** the same kind of object as the final estimator: a prediction, a
probability, a transformed array, or a fitted composite with named sub-estimators
(`named_steps`, `named_transformers_`).

## File map

| Path | What it does |
|---|---|
| `sklearn/pipeline.py` | `Pipeline`, `FeatureUnion`, `make_pipeline`, `make_union`, `_name_estimators`, `_fit_transform_one`, `_transform_one`. |
| `sklearn/compose/_column_transformer.py` | `ColumnTransformer`, `make_column_transformer`, `make_column_selector`. |
| `sklearn/compose/_target.py` | `TransformedTargetRegressor`. |
| `sklearn/utils/metaestimators.py` | `_BaseComposition`, `available_if`, `_safe_split`: shared by all composites. |
| `sklearn/utils/_metadata_requests.py` | Metadata routing (`set_fit_request`, `process_routing`). |

## How it works, step by step

### 1. Construction and naming

`_name_estimators(estimators)` gives each estimator a lower-case class name. Duplicates
get a number: `logisticregression`, `logisticregression-1`. `make_pipeline(*steps)`
returns `Pipeline(_name_estimators(steps))`. `make_union` does the same for `FeatureUnion`.

`Pipeline.__init__` only stores `steps`, `memory`, `verbose`, `transform_input`.
Nothing is fitted. This matches the rule of §01: constructor arguments become attributes
with the same names, and no work happens in `__init__`.

### 2. Parameters across steps

`_BaseComposition._get_params` in `utils/metaestimators.py` adds, for every step,
all of its parameters with the prefix `name__`. `Pipeline.get_params(deep=True)` returns
both the top-level keys (`steps`, `memory`, ...) and nested ones (`clf__C`).
`set_params` splits each key on `__`, groups by step name and calls
`set_params` on each sub-estimator.

`Pipeline.__getitem__` accepts an index, a slice, or a step name, so
`pipe["clf"]` and `pipe[1:]` work.

### 3. `Pipeline._fit`: fitting all but the last step

`Pipeline.fit` validates parameters, processes metadata routing, then calls `_fit`,
which does the real work:

1. `self.steps = list(self.steps)` and `_validate_steps()`:
   all intermediates must be transformers (`fit` and `transform`), the last one must be
   an estimator (`fit`).
2. `memory = check_memory(self.memory)`. With caching on, `fit_transform` results of the
   steps are stored on disk and reused on later fits with the same input.
3. For each step (`_iter(with_final=False)`):
   - `"passthrough"` / `None`: skip the step, keep `X`;
   - else `clone(transformer)` when caching is enabled;
   - call `fit_transform_one_cached` = `memory.cache(_fit_transform_one_with_callbacks)`;
   - replace the step with the fitted transformer and set `X` to the output.
4. Return the final `X`.

`fit` then fits the last estimator on that `X`, stores the fitted steps, and returns
`self`.

`_fit_transform_one` is the small worker:

```python
if hasattr(transformer, "fit_transform"):
    res = transformer.fit_transform(X, y, **params)
else:
    res = transformer.fit(X, y, **params).transform(X)
return res if weight is None else res * weight, transformer
```

```mermaid
sequenceDiagram
    participant U as user
    participant P as Pipeline
    participant S1 as step 1 transformer
    participant S2 as step 2 transformer
    participant E as final estimator
    U->>P: fit(X, y)
    P->>P: _validate_steps, check_memory
    P->>S1: fit_transform(X, y)
    S1-->>P: X1, fitted step
    P->>S2: fit_transform(X1, y)
    S2-->>P: X2, fitted step
    P->>E: fit(X2, y)
    E-->>P: fitted final estimator
    P-->>U: self (steps now fitted)
    U->>P: predict(X_new)
    P->>S1: transform(X_new)
    P->>S2: transform(X1_new)
    P->>E: predict(X2_new)
    E-->>U: predictions
```

### 4. Predict, transform, score

`Pipeline.predict` calls `_final_estimator_has("predict")` (`available_if`), transforms
`X` through all but the last step, then calls the final `predict`. `predict_proba`,
`decision_function`, `predict_log_proba`, `score_samples` follow the same pattern.
`transform` requires every step, including the last, to be a transformer.
`score` delegates to the final estimator's `score`.

`classes_`, `n_features_in_`, `feature_names_in_` are properties that forward to the
first or last step, so a pipeline looks like a normal estimator from outside.

### 5. `ColumnTransformer`

Its constructor takes `transformers`: a list of `(name, transformer, columns)`,
where `columns` can be a list of ints or strings, a slice, a boolean mask, an array,
or a callable such as `make_column_selector`.

`fit_transform`:

1. `_validate_transformers` and `_validate_column_callables(X)` resolve callables
   with `X` and store the result in `_columns`.
2. `_validate_remainder(X)` decides what happens to columns not selected.
   `ColumnTransformer` in recent versions stores the remainder columns, and
   `remainder` can be `"drop"`, `"passthrough"` or an estimator.
3. `_call_func_on_transformers(X, y, _fit_transform_one, ...)`:
   - `_iter(...)` yields `(name, trans, columns, weight)`;
   - each job is `delayed(func)(transformer=clone(trans), X=safe_indexing(X, columns, axis=1), ...)`;
   - `Parallel(n_jobs=self.n_jobs)(jobs)` runs them, all columns of a transformer together.
4. `_validate_output` checks that each output has the same number of rows.
5. `_record_output_indices` remembers which output columns came from which transformer.
6. `_hstack(Xs, n_samples)`: sparse → `sparse.hstack(...).tocsr()`; pandas output →
   the container adapter stacks and renames columns; else `np.hstack`.

`transform` is the same path with `_transform_one` and the already fitted transformers.

### 6. `FeatureUnion`

`FeatureUnion.fit_transform` runs all transformers on the full `X`, with weights, in
parallel (`_parallel_func` with joblib). `_hstack` joins the results. `weight` lets one
branch count more.

## Key data structures

| Class / attribute | Main fields | Meaning |
|---|---|---|
| `Pipeline` | `steps`, `memory`, `verbose`, `transform_input` | `steps` holds `(name, estimator)` pairs; a `"passthrough"` string is allowed. |
| `Pipeline.named_steps` | property → dict | Name to step, for the fitted pipeline. |
| `ColumnTransformer` | `transformers`, `remainder`, `sparse_threshold`, `n_jobs`, `transformer_weights`, `verbose`, `verbose_feature_names_out` | Column routing plus stack options. |
| `ColumnTransformer.named_transformers_` | property → dict | Fitted transformers by name. |
| `ColumnTransformer._columns` | list | Resolved columns per transformer after `fit`. |
| `ColumnTransformer.output_indices_` | dict | Output column ranges per transformer. |
| `FeatureUnion` | `transformer_list`, `n_jobs`, `transformer_weights`, `verbose` | Parallel same-input transformers. |

## Pseudocode

Simplified `Pipeline.fit`:

```python
def fit(self, X, y=None, **params):
    self._validate_params()                  # via _fit_context
    routed = process_routing(self, "fit", **params) if metadata_routing else {}
    Xt = self._fit(X, y, routed_params=routed)      # every step but the last
    final = self._final_estimator
    final.fit(Xt, y, **routed[last_name]["fit"])
    self._update_fitted_steps()
    return self

def _fit(self, X, y, routed_params):
    memory = check_memory(self.memory)
    for idx, name, trans in self._iter(with_final=False):
        if trans in (None, "passthrough"):
            continue
        X, fitted = memory.cache(_fit_transform_one)(clone(trans), X, y,
                                                   params=routed_params[name])
        self.steps[idx] = (name, fitted)
    return X
```

## Knobs

| Knob | Class | Effect |
|---|---|---|
| `memory` | `Pipeline` | Folder for joblib caching of step outputs. |
| `verbose` | `Pipeline`, `ColumnTransformer` | Prints elapsed time per step. |
| `transform_input` | `Pipeline` | Validate metadata passed to `fit` through a sub-pipeline. |
| `remainder` | `ColumnTransformer` | `"drop"`, `"passthrough"` or an estimator for leftover columns. |
| `sparse_threshold` | `ColumnTransformer` | Density above which the stacked output stays sparse (`0.3` default). |
| `transformer_weights` | `FeatureUnion`, `ColumnTransformer` | Multiplies the output of a branch. |
| `verbose_feature_names_out` | `ColumnTransformer` | Prefix feature names with the transformer name. |
| `n_jobs` | `ColumnTransformer`, `FeatureUnion` | Parallel branches; `None` is 1, `-1` is all cores. |
| `transform_output` | global config | `"default"`, `"pandas"`, `"polars"` output container. |

## How it connects

- **Estimator API (§01):** composites are estimators too; the `step__param` scheme exists because every child implements `get_params`.
- **Validation (§02):** each child validates its own slice; the composite handles the row-count consistency.
- **Model selection (§05):** grid search tunes `clf__C`, `prep__num__imputer__strategy`, and whole steps can be swapped (`"classifier": [LogisticRegression(), SVC()]`).
- **Preprocessing (§04):** the usual pipeline steps.
- **Metadata routing (§01, §05):** `process_routing` sends `sample_weight` and other metadata to the steps that requested it.

## Not confirmed

- None.
