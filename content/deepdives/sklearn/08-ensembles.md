# 08. Ensembles: forests, boosting and stacking

> Scope: `sklearn/ensemble/` (`_forest.py`, `_gb.py`, `_hist_gradient_boosting/`, `_weight_boosting.py`, `_voting.py`, `_stacking.py`, `_bagging.py`, `_iforest.py`, `_isolation_forest.py`). Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["Training data"] --> B{"ensemble type"}
    B -->|"bagging"| C["many trees on bootstrap samples"]
    B -->|"boosting"| D["trees on the residual of the last model"]
    B -->|"stacking"| E["base models -> meta-model"]
    B -->|"voting"| F["average or majority of models"]
    C --> G["average / vote"]
    D --> H["sum of shrunken tree outputs"]
    E --> I["meta-learner"]
    F --> J["final prediction"]
    G --> J
    H --> J
    I --> J
```

An ensemble combines many weak models into one strong model. The three ideas in this
package are different:
- **Bagging** (random forest, extra trees, bagging): train many models independently
  on random subsets, then average. This lowers *variance*.
- **Boosting** (AdaBoost, GradientBoosting, HistGradientBoosting): train models
  one after another, each on the error of the previous ones. This lowers *bias*.
- **Stacking / voting**: combine different model families with a meta-learner or a vote.

## What this part does

| Family | Classes |
|---|---|
| Bagging of trees | `RandomForestClassifier/Regressor`, `ExtraTreesClassifier/Regressor`, `RandomTreesEmbedding` |
| Generic bagging | `BaggingClassifier/Regressor`, `IsolationForest`, `ExtraTrees` internals |
| Boosting | `GradientBoostingClassifier/Regressor`, `HistGradientBoostingClassifier/Regressor`, `AdaBoostClassifier/Regressor` |
| Combining heterogeneous models | `VotingClassifier/Regressor`, `StackingClassifier/Regressor` |

**Inputs:** `X`, `y`, `sample_weight`, plus the base estimator and its parameters.

**Outputs:** a fitted ensemble with `estimators_` (a list of fitted base models),
`feature_importances_`, and `predict` / `predict_proba` / `decision_function`.

## File map

| Path | What it does |
|---|---|
| `_forest.py` | `BaseForest`, `ForestClassifier`, `ForestRegressor`, `RandomForest*`, `ExtraTrees*`, `RandomTreesEmbedding`. |
| `_bagging.py` | `BaggingClassifier`, `BaggingRegressor`, `BaseBagging`. |
| `_gb.py` | `GradientBoostingClassifier`, `GradientBoostingRegressor`, `BaseGradientBoosting`, `_update_terminal_regions`. |
| `_hist_gradient_boosting/` | `gradient_boosting.py`, `grower.py`, `splitter.pyx`, `histogram.pyx`, `binning.pyx`, `predictor.py`, `common.pyx`. |
| `_weight_boosting.py` | `AdaBoostClassifier`, `AdaBoostRegressor`. |
| `_voting.py` | `VotingClassifier`, `VotingRegressor`. |
| `_stacking.py` | `StackingClassifier`, `StackingRegressor`, `_BaseStacking`. |
| `_iforest.py` / `_isolation_forest.py` | `IsolationForest` (the anomaly ensemble). |
| `_base.py` | `BaseEnsemble`: `estimators_`, `_make_estimator`, `n_features_in_`. |

## How it works, step by step

### 1. Random forest: bootstrap, parallel trees, average

`BaseForest.fit` (`_forest.py`):
1. Validate `X, y` with `_TreeInputValidationMixin`; encode classes in
   `_validate_y_class_weight`; `sample_weight` checked.
2. `self._make_estimator(append=False)` clones the tree template for each tree.
3. `_parallel_build_trees(tree, bootstrap, X, y, sample_weight, ...)` for every tree,
   through joblib `Parallel` with `prefer="threads"` (the tree build releases the GIL).
4. Each call: if `bootstrap`, draw `indices = _generate_sample_indices(random_state,
   n_samples, n_samples_bootstrap, sample_weight)`, turn them into counts with
   `np.bincount`, and pass those counts as the tree's `sample_weight`. This is a
   faster equivalent of physically copying rows.
5. `class_weight="balanced_subsample"` computes weights from the bootstrap sample.
6. `tree._fit_validated(X, y, sample_weight_tree, ...)` (the tree builder of §07).
7. Optional `oob_score`: `_set_oob_score_and_attributes` predicts each sample with
   the trees that did not see it (`_generate_unsampled_indices`) and scores that.

`ForestClassifier.predict_proba` calls `_accumulate_prediction(predict, X, out, lock)`:
every tree adds its probability array into one shared buffer, protected by a
`threading.Lock`, then divides by `n_estimators`. `predict` takes the argmax.
`ForestRegressor` averages the outputs the same way.

`ExtraTrees` use `splitter="random"` and, by default, no bootstrap: more randomness,
less variance, a bit more bias.

### 2. Gradient boosting: fit trees on the negative gradient

`BaseGradientBoosting.fit` (`_gb.py`):
1. Validate, encode `y`, check `sample_weight`.
2. `self._init_state()`: the initial raw prediction is a constant
   (`prior` for classification, mean for regression) from `loss.get_init_raw_predictions`.
3. For each stage in `range(n_estimators_)`:
   - `y = loss.negative_gradient(y_train, raw_predictions)` for every sample;
   - fit one regression tree on `(X, y)` with the current `sample_weight`;
   - `_update_terminal_regions(tree, X, y, residual, raw_predictions, sample_weight,
     learning_rate)`:
     - leaves get the optimal value for the loss (a Newton step
       `sum(gradient) / sum(hessian)`, or `median` for LAD),
     - `raw_prediction += learning_rate * tree.predict(X)`;
   - store `train_score_` and, with early stopping, `oob_improvement_` from the
     validation loss.
4. `estimators_` holds the trees; `predict` sums their outputs plus `init_`.

`subsample < 1` draws a random subset for each stage (stochastic gradient boosting).
`max_features` restricts the features each tree can use.

### 3. HistGradientBoosting: bin once, then histograms

This is the fast version (LightGBM-style):

1. **Binning** (`binning.pyx`): for each feature, find up to `max_bins` (255) quantile
   bins from a subsample, store `binning_thresholds`. `X_binned[i, j]` is a `uint8` bin
   index, with the last bin reserved for missing values.
2. **Grower** (`grower.py`): `TreeGrower.grow()` loops `while splittable_nodes:
   split_next()`. The best-first order is a heap of `TreeNode` objects, sorted by
   `__lt__` (negative gain).
3. `_initialize_root`: compute histograms for the root, get `sum_gradients`,
   `sum_hessians`, stop if too small.
4. `_compute_best_split_and_push(node)` calls `splitter.find_node_split(...)`:
   - build a histogram of gradients and hessians per bin (`HistogramBuilder`);
   - scan the bins once from left to right, keeping running sums;
   - gain = `G_left²/(H_left+λ) + G_right²/(H_right+λ) - G²/(H+λ)` with L2
     regularization `λ`;
   - keep the split only if `gain > min_gain_to_split`, both children have at least
     `min_samples_leaf` samples and `min_hessian_to_split`.
5. Splitting partitions the sample indices into left and right buffers
   (`split_indices`) and pushes the children.
6. `shrinkage` multiplies leaf values at the end (`_apply_shrinkage`), then
   `make_predictor` builds a `TreePredictor` with `nodes`, `binned_left_cat_bitsets`.

```mermaid
flowchart TD
    A["fit(X, y)"] --> B["bin X once: max_bins quantiles -> X_binned uint8"]
    B --> C["init raw prediction: mean or prior"]
    C --> D{"iteration < max_iter?"}
    D -->|"yes"| E["gradient = -dloss/draw_prediction"]
    E --> F["grow one tree on gradient"]
    F --> G["TreeNode heap, best split by gain"]
    G --> H["leaf value = -G / (H + lambda)"]
    H --> I["raw_prediction += learning_rate * predict(tree)"]
    I --> J["early stopping check on validation loss"]
    J --> D
    D -->|"no"| K["predictors_, _baseline_prediction"]
```

The big speed-up: a histogram costs `O(n_samples)` once per node, and the split scan is
`O(n_bins)`, not `O(n_samples log n_samples)` as in the exact tree of §07.

### 4. AdaBoost

`BaseWeightBoosting.fit`:
1. `sample_weight` starts as `1 / n_samples`.
2. For each estimator: fit on the weighted data, compute `estimator_error = Σ w·[wrong] / Σ w`.
3. `estimator_weight = learning_rate * log((1 - err) / err)` (plus a class-count term
   for multiclass).
4. `sample_weight *= exp(estimator_weight * wrong)` and renormalize.
5. `predict` sums the weighted votes of the estimators.

### 5. Voting and stacking

- `VotingClassifier`: fits every estimator, then `"hard"` voting uses the majority of
  labels, `"soft"` averages `predict_proba`. `weights` can scale each model's vote.
- `StackingClassifier`: generates out-of-fold predictions for each base estimator
  (`cross_val_predict` inside the fit), uses them as meta-features, then fits a final
  estimator on them. It refits each base estimator on all data for future predictions.
  `passthrough=True` adds the original features to the meta-features.

## Key data structures

| Class / attribute | Main fields | Meaning |
|---|---|---|
| `BaseEnsemble` | `estimator`, `n_estimators`, `estimators_` | Template and fitted list. |
| `BaseForest` | `bootstrap`, `oob_score`, `max_samples`, `n_jobs`, `estimators_` | Forest configuration. |
| `BaseGradientBoosting` | `learning_rate`, `n_estimators`, `subsample`, `criterion`, `loss`, `init_`, `train_score_` | Boosting state. |
| `BaseHistGradientBoosting` | `max_bins`, `max_iter`, `l2_regularization`, `early_stopping`, `_bin_mapper`, `_predictors` | Histogram booster state. |
| `TreeGrower` | `splittable_nodes`, `finalized_leaves`, `root`, `splitter`, `histogram_builder` | One tree being grown. |
| `TreeNode` | `depth`, `sample_indices`, `histograms`, `sum_gradients`, `sum_hessians`, `value`, `left`, `right` | A node in the priority queue. |
| `VotingClassifier` | `estimators`, `voting`, `weights`, `le_` | Vote combiner. |
| `StackingClassifier` | `estimators`, `final_estimator_`, `stack_method_`, `passthrough` | Meta-learner.

## Pseudocode

Simplified random forest:

```python
def fit(self, X, y):
    X, y = validate_tree_input(self, X, y)
    trees = [clone(self.estimator) for _ in range(self.n_estimators)]
    trees = Parallel(n_jobs=self.n_jobs, prefer="threads")(
        delayed(_parallel_build_trees)(tree, self.bootstrap, X, y, sw, ...)
        for tree in trees)
    self.estimators_ = trees
    return self

def _parallel_build_trees(tree, bootstrap, X, y, sw, ...):
    if bootstrap:
        idx = rng.randint(0, n_samples, n_samples)
        counts = np.bincount(idx, minlength=n_samples)
        tree._fit_validated(X, y, counts)
    else:
        tree._fit_validated(X, y, sw)
    return tree
```

Simplified histogram boosting:

```python
def grow(X_binned, gradients, hessians, max_leaf_nodes):
    root = TreeNode(sample_indices=arange(n_samples))
    splittable = [root]
    while splittable:
        node = heappop(splittable)                  # highest gain first
        hist = compute_histograms(X_binned, node.sample_indices, gradients, hessians)
        split = find_best_split(hist, l2_regularization, min_samples_leaf)
        if split.gain <= min_gain_to_split:
            finalize_leaf(node)
            continue
        left, right = partition(node.sample_indices, X_binned, split)
        node.left = TreeNode(left, value=...)
        node.right = TreeNode(right, value=...)
        heappush(splittable, node.left)
        heappush(splittable, node.right)
    return stack_nodes(root)
```

## Knobs

| Knob | Ensemble | Effect |
|---|---|---|
| `n_estimators` | all | Number of base models. |
| `max_depth`, `min_samples_leaf`, `max_features` | forests | Tree shape and randomness. |
| `bootstrap`, `max_samples` | forests | Row sampling. |
| `oob_score` | forests | Free validation from unused rows. |
| `learning_rate` | boosting | Shrinks each model's contribution. |
| `subsample` | GradientBoosting | Row fraction per stage. |
| `max_bins` | HistGradientBoosting | Histogram resolution (2 to 255). |
| `l2_regularization`, `min_gain_to_split`, `min_hessian_to_split` | HistGradientBoosting | Regularization of the split. |
| `early_stopping`, `validation_fraction`, `n_iter_no_change` | boosting | Stop when validation loss stops improving. |
| `voting`, `weights` | `VotingClassifier` | `"hard"`/`"soft"` and per-model weight. |
| `stack_method`, `passthrough`, `cv` | stacking | Meta-features and meta-learner input. |

## How it connects

- **Trees (§07):** every forest and boosting model is a tree builder plus a combination rule.
- **Estimator API (§01):** `BaseEnsemble` is a meta-estimator: `estimators_` are cloned through `_make_estimator`.
- **Model selection (§05):** `n_estimators`, `max_depth`, `learning_rate` are the main tuning targets.
- **Validation (§02):** tree input validation is shared through `_TreeInputValidationMixin`.
- **Metrics (§12):** `oob_score` and early stopping use the estimator's default scorer.
- **Inspection (§13):** `feature_importances_` and `permutation_importance` are the usual follow-ups.

## Not confirmed

- `_iforest.py` and `_isolation_forest.py` both appear in the folder; the exact relation between them was not traced, so only the public `IsolationForest` is named here.
