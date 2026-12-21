# 05. Model selection: splits, cross-validation and search

> Scope: `sklearn/model_selection/` (`_split.py`, `_validation.py`, `_search.py`). Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["X, y"] --> B["check_cv(cv, y, classifier)"]
    B --> C["KFold / StratifiedKFold / GroupKFold / TimeSeriesSplit"]
    C --> D["cv.split(X, y) -> train, test indices"]
    D --> E["_fit_and_score(clone(estimator), X[train], y[train])"]
    E --> F["score on X[test]"]
    F --> G["results: test_score, fit_time, score_time"]
    G --> H{"searching?"}
    H -->|"GridSearchCV"| I["ParameterGrid candidates"]
    H -->|"RandomizedSearchCV"| J["ParameterSampler candidates"]
    I --> E
    J --> E
    G --> K["refit best on all data"]
```

Model selection answers one question: *how would this model do on data it has
not seen?* The module gives three tools: splitters (which rows are held out),
cross-validation (fit and score on each split), and search (try many parameter
sets under the same cross-validation).

## What this part does

- **`_split.py`** holds the cross-validators: `KFold`, `StratifiedKFold`,
  `GroupKFold`, `StratifiedGroupKFold`, `TimeSeriesSplit`, `LeaveOneOut`,
  `LeaveOneGroupOut`, `ShuffleSplit`, `StratifiedShuffleSplit`, `PredefinedSplit`,
  `RepeatedKFold`, plus `check_cv` and `train_test_split`.
- **`_validation.py`** holds `cross_validate`, `cross_val_score`, `cross_val_predict`,
  `learning_curve`, `validation_curve`, `permutation_test_score` and the worker
  `_fit_and_score`.
- **`_search.py`** holds `GridSearchCV`, `RandomizedSearchCV`, `ParameterGrid`,
  `ParameterSampler` and the shared base `BaseSearchCV`.

**Inputs:** an estimator (unfitted), `X`, `y`, an optional `groups` array,
a `cv` choice and, for search, a parameter grid.

**Outputs:** score arrays per split, timing, optionally the fitted estimators
and the indices used, and for search a `best_params_`, `best_score_`, `best_estimator_`.

## File map

| Path | What it does |
|---|---|
| `sklearn/model_selection/_split.py` | Every splitter, `check_cv`, `train_test_split` (3049 lines). |
| `sklearn/model_selection/_validation.py` | The cross-validation loop and its variants. |
| `sklearn/model_selection/_search.py` | `BaseSearchCV`, `GridSearchCV`, `RandomizedSearchCV`, parameter iterators. |
| `sklearn/model_selection/_classification_threshold.py` | Threshold tuning for classifiers (a newer add-on). |

## How it works, step by step

### 1. Choosing a splitter

`check_cv(cv=5, y=None, classifier=False)`:
- `None` becomes 5;
- an integer becomes `StratifiedKFold` when `classifier` is true and `y` is binary or
  multiclass (`type_of_target`), else `KFold`;
- an object with `.split` is returned unchanged;
- an iterable of index pairs is wrapped in `_CVIterableWrapper`;
- a string raises `ValueError`.

`KFold._iter_test_indices` is short and exact:
1. `indices = np.arange(n_samples)`, shuffled if `shuffle=True`.
2. `fold_sizes`: base size `n // k`, and the first `n % k` folds get one extra sample.
3. Yield consecutive slices; the train indices are the complement.

`StratifiedKFold._make_test_folds`:
1. Converts `y` to NumPy and checks `type_of_target(y)` is binary or multiclass.
2. For each class, splits its sample indices into `n_splits` groups, keeping the
   relative order of the class, so it is invariant to label renaming.
3. Merges the per-class groups so each test fold has nearly the class proportions
   of the full data, with fold sizes that differ by at most one.

`GroupKFold` assigns whole groups to folds, so no group is in both train and test.
`TimeSeriesSplit` never trains on the future: test blocks come after train blocks.

### 2. `cross_validate`

1. `X, y = indexable(X, y)`.
2. `cv = check_cv(...)`; `scorer = check_scoring(estimator, scoring)` (see §12).
3. For each `(train, test)` in `cv.split(X, y, groups)`:
   - call `_fit_and_score(clone(estimator), X, y, train=train, test=test, ...)`;
4. Collect the dicts and `_aggregate_score_dicts` into arrays:
   `test_<metric>`, `train_<metric>`, `fit_time`, `score_time`,
   `n_test_samples`, and optionally `estimator` and `indices`.

```mermaid
sequenceDiagram
    participant U as user
    participant CV as cross_validate
    participant S as splitter
    participant W as _fit_and_score
    participant E as clone(estimator)
    U->>CV: cross_validate(estimator, X, y, cv=5)
    CV->>S: check_cv -> KFold or StratifiedKFold
    loop each (train, test)
        S-->>CV: train_idx, test_idx
        CV->>W: _fit_and_score(clone, X, y, train, test)
        W->>E: fit(X[train], y[train])
        W->>W: scorer(estimator, X[test], y[test])
        W-->>CV: test_score, fit_time, score_time
    end
    CV-->>U: dict of arrays per metric
```

`cross_val_score` is a thin wrapper that returns only the test score array.
`cross_val_predict` fits on train and predicts on test for every split, then
assembles the predictions in the original order. For classifiers it uses
`_enforce_prediction_order` to keep the decision values in the class order of the
whole data.

### 3. `_fit_and_score`

This is the unit of work. Simplified:
1. `X_train, X_test, y_train, y_test = _safe_split(...)` using the indices.
2. `estimator.set_params(**parameters)` if search gave parameters.
3. Start the clock, `estimator.fit(X_train, y_train, **fit_params)`.
4. `scorer(estimator, X_test, y_test)` for each scorer (dict for multimetric).
5. Optionally score the train set too (`return_train_score`).
6. Return a dict with `train_scores`, `test_scores`, counters and times.
7. If `fit` raises, `error_score` decides: `"raise"` re-raises, a number records it
   and issues `FitFailedWarning`.

### 4. `BaseSearchCV.fit`

1. `_get_scorers()` builds one scorer or a `_MultimetricScorer`.
2. `check_cv`, `get_n_splits`, `clone(self.estimator)` once.
3. Builds `evaluate_candidates`, an inner function closed over `results`:
   - `cv_splits = list(cv.split(X, y))` once per call;
   - `candidate_split_pairs = product(enumerate(candidates), enumerate(cv_splits))`;
   - `parallel(delayed(_fit_and_score)(clone(base_estimator), ...) for each pair)`;
   - store the results and call `callback_ctx` hooks.
4. The subclass supplies candidates in `_run_search(evaluate_candidates)`:
   - `GridSearchCV`: `evaluate_candidates(ParameterGrid(self.param_grid))`.
   - `RandomizedSearchCV`: `evaluate_candidates(ParameterSampler(self.param_distributions, self.n_iter, random_state=self.random_state))`.
5. After the loop: `_format_results` builds `cv_results_` (arrays per parameter
   and per metric, plus `rank_test_score`).
6. `_select_best_index(refit, refit_metric, results)` picks the best candidate
   (highest mean test score for the refit metric; the lowest rank breaks ties).
7. If `refit` is true, the best estimator is refitted on all of `X, y`.

`ParameterGrid` is a generator of dicts. `ParameterSampler` yields `n_iter` samples:
without replacement if every value is a list, with replacement when a value has an
`rvs` method (a SciPy distribution).

### 5. Curves and permutation tests

- `learning_curve` runs `cross_validate` for several train sizes.
  `_translate_train_sizes` maps fractions to counts, and `_incremental_fit_estimator`
  fits once per size using `partial_fit` when the estimator has it.
- `validation_curve` runs the same with one parameter varied.
- `permutation_test_score` repeats cross-validation with shuffled `y`
  (`_shuffle`) to get a null distribution, then computes a p-value.

## Key data structures

| Name | Main fields / output | Meaning |
|---|---|---|
| `BaseCrossValidator` | `split(X, y, groups)`, `get_n_splits(X, y, groups)` | The splitter protocol. |
| `_BaseKFold` | `n_splits`, `shuffle`, `random_state` | Common base of K-fold splitters. |
| `BaseSearchCV` | `estimator`, `param_grid`, `scoring`, `cv`, `refit`, `n_jobs`, `verbose`, `error_score`, `return_train_score` | Search configuration. |
| `cv_results_` | dict of arrays: `params`, `mean_test_score`, `std_test_score`, `rank_test_score`, `mean_fit_time`, `split<i>_test_score`, ... | Every candidate and split result. |
| `best_params_`, `best_score_`, `best_estimator_` | after `fit` when `refit` is set | The winner. |
| `ParameterGrid` | list of dicts | Cartesian product of the grid. |
| `ParameterSampler` | generator of dicts | Random candidates. |

## Pseudocode

Simplified `cross_validate`:

```python
def cross_validate(estimator, X, y, cv, scoring, n_jobs):
    X, y = indexable(X, y)
    cv = check_cv(cv, y, classifier=is_classifier(estimator))
    scorer = check_scoring(estimator, scoring)

    parallel = Parallel(n_jobs=n_jobs)
    out = parallel(
        delayed(_fit_and_score)(clone(estimator), X, y, scorer,
                                train=train, test=test)
        for train, test in cv.split(X, y))

    return _aggregate_score_dicts(out)   # dict of arrays
```

Simplified `_fit_and_score`:

```python
def _fit_and_score(estimator, X, y, scorer, train, test, parameters=None):
    X_train, X_test = _safe_split(estimator, X, train), _safe_split(estimator, X, test)
    y_train, y_test = _safe_split(estimator, y, train), _safe_split(estimator, y, test)

    if parameters is not None:
        estimator.set_params(**parameters)

    t0 = time()
    estimator.fit(X_train, y_train)
    fit_time = time() - t0

    t0 = time()
    test_scores = {name: s(estimator, X_test, y_test) for name, s in scorers.items()}
    score_time = time() - t0
    return dict(test_scores=test_scores, fit_time=fit_time, score_time=score_time)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `cv` | every CV function and search | int, splitter object or iterable of splits. |
| `shuffle`, `random_state` | `KFold`, `StratifiedKFold`, `ShuffleSplit` | Randomize the fold assignment. |
| `n_splits` | K-fold splitters | Number of folds. |
| `test_size`, `train_size`, `stratify` | `train_test_split` | Sizes and stratification for one split. |
| `gap`, `test_size` | `TimeSeriesSplit` | Space between train and test, and test block size. |
| `scoring` | CV functions, search | str, callable, list or dict (§12). |
| `n_jobs`, `pre_dispatch` | CV functions, search | joblib parallelism. |
| `error_score` | CV functions, search | `"raise"` or a number when a fit fails. |
| `refit` | `GridSearchCV`, `RandomizedSearchCV` | Refit the best candidate on all data; can be a metric name. |
| `return_train_score` | CV functions, search | Also score the train split (costly). |
| `n_iter` | `RandomizedSearchCV` | Number of sampled candidates. |

## How it connects

- **Estimator API (§01):** `clone` makes every fit independent; `is_classifier` chooses `StratifiedKFold`; `get_params`/`set_params` apply candidates.
- **Pipelines (§03):** a search over a pipeline tunes whole steps and nested parameters.
- **Metrics and scoring (§12):** `_fit_and_score` calls the scorer object, not a raw metric.
- **Every estimator:** this is how its hyperparameters are chosen and how its generalization is estimated.
- **Validation (§02):** `_safe_split` and `check_array` guard the folds.

## Not confirmed

- None.
