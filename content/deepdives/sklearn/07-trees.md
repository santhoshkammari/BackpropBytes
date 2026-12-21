# 07. Decision trees from source

> Scope: `sklearn/tree/` (`_classes.py`, `_tree.pyx`, `_splitter.pyx`, `_criterion.pyx`, `_partitioner.pyx`, `_export.py`). Source: scikit-learn commit 3426b1c.

## In one picture

```mermaid
flowchart TD
    A["DecisionTreeClassifier.fit"] --> B["validate_data: X, y"]
    B --> C["_fit_validated: encode classes, weights, min_samples_leaf"]
    C --> D["TreeBuilder.build(tree, X, y, sample_weight)"]
    D --> E["stack of nodes: start, end, depth"]
    E --> F["Splitter.node_reset(start, end)"]
    F --> G["Criterion.init: sums per class"]
    G --> H["Splitter.node_split: best feature and threshold"]
    H --> I{"any split?"}
    I -->|"yes"| J["add node to Tree, push left and right"]
    I -->|"no"| K["make leaf, store value and impurity"]
    J --> E
    K --> E
    E --> L["Tree arrays: children_left, children_right, feature, threshold, value"]
    L --> M["predict: walk from node 0 to a leaf"]
```

A decision tree asks one question at each node: *which feature and threshold cut the
data best?* The answer is chosen by maximizing impurity decrease. The tree is built
top-down, node by node, with a stack instead of recursion.

## What this part does

`sklearn/tree/` implements:
- `DecisionTreeClassifier` and `DecisionTreeRegressor` (`_classes.py`);
- `ExtraTreeClassifier` and `ExtraTreeRegressor` (random thresholds);
- the tree data structure (`Tree` in `_tree.pyx`);
- the builders (`DepthFirstTreeBuilder`, `BestFirstTreeBuilder`);
- the split search (`BestSplitter`, `RandomSplitter`, `BestSparseSplitter`, `RandomSparseSplitter`);
- the impurity criteria (`Gini`, `Entropy`, `MSE`, `MAE`, `Poisson`, `FriedmanMSE`);
- export to text, Graphviz and matplotlib (`_export.py`).

**Inputs:** `X` (dense or CSC sparse, float32 internally), `y` (1D or multi-output),
`sample_weight`, and the stopping hyperparameters.

**Outputs:** a fitted `Tree` object plus `classes_`, `n_classes_`, `feature_importances_`,
`tree_` and `apply`/`predict` methods.

## File map

| Path | What it does |
|---|---|
| `sklearn/tree/_classes.py` | `BaseDecisionTree`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `ExtraTree*` (2014 lines). |
| `sklearn/tree/_tree.pyx` | `Tree` (arrays), `TreeBuilder`, `DepthFirstTreeBuilder`, `BestFirstTreeBuilder`, pruning (`_cost_complexity_prune`), `predict`, `apply`, `decision_path` (2103 lines). |
| `sklearn/tree/_splitter.pyx` | `Splitter`, `node_split_best`, `node_split_random`, dense/sparse variants (920 lines). |
| `sklearn/tree/_criterion.pyx` | `Criterion`, `ClassificationCriterion`, `Entropy`, `Gini`, `RegressionCriterion`, `MSE`, `MAE`, `Poisson` (1656 lines). |
| `sklearn/tree/_partitioner.pyx` | Sorts samples per node: `DensePartitioner`, `SparsePartitioner`. |
| `sklearn/tree/_tree.pxd` | C structs: `Node`, `SplitRecord`, `ParentInfo`. |
| `sklearn/tree/_export.py` | `export_text`, `export_graphviz`, `plot_tree`. |
| `sklearn/tree/_reingold_tilford.py` | Layout for `plot_tree`. |

## How it works, step by step

### 1. `DecisionTreeClassifier.fit` → `_fit_validated`

`fit` validates and then calls `_fit_validated`. Its steps:
1. `random_state = check_random_state(self.random_state)`.
2. `n_samples, n_features_in_ = X.shape`; `y = np.atleast_1d(y)` and `y.reshape(-1, 1)`
   so every target is 2D; `n_outputs_ = y.shape[1]`.
3. Classification: for each output `np.unique(y[:, k], return_inverse=True)` →
   `classes_`, integer-encoded `y`, `n_classes_`.
   `class_weight` becomes `compute_sample_weight`.
4. `y` is made float64 and C-contiguous (the Cython code needs it).
5. `min_samples_leaf` and `min_samples_split` become counts when given as fractions;
   `min_samples_split = max(min_samples_split, 2 * min_samples_leaf)`.
6. `max_features` becomes a number from `"sqrt"`, `"log2"`, `None`, an int or a float.
7. `criterion` string → `Gini`, `Entropy`, ... object.
8. `splitter` string → `BestSplitter` or `RandomSplitter` (ExtraTrees use random).
9. `self.tree_ = Tree(...)` and `builder.build(self.tree_, X, y, sample_weight)`.

### 2. The builder: depth-first with an explicit stack

`DepthFirstTreeBuilder.build` (`_tree.pyx`):
1. `_check_input` makes `X` float32 and `y` float64.
2. `tree._resize(init_capacity)`, `splitter.init(...)`.
3. Push the root record `{start: 0, end: n_samples, depth: 0, parent: TREE_UNDEFINED}`.
4. While the stack is not empty:
   - pop a record;
   - `splitter.node_reset(start, end)` → criterion sees `y[start:end]`;
   - decide `is_leaf` from `depth >= max_depth`, `n_node_samples < min_samples_split`,
     `n_node_samples < 2 * min_samples_leaf`, or `weighted < 2 * min_weight_leaf`;
   - if not a leaf, `splitter.node_split(...)`: returns `-1` when nothing is found;
   - if a split exists: add one internal node and two children, push both ranges
     (left child `[start, pos)`, right `[pos, end)`), with impurity bounds for
     `min_impurity_decrease`;
   - else make the node a leaf and fill `value`.

`BestFirstTreeBuilder` uses a priority queue `_add_to_frontier` ordered by
`_compare_records` (highest impurity decrease first) for `max_leaf_nodes` growth.

### 3. The split search

`BestSplitter.node_split_best` (`_splitter.pyx`):
1. Get the samples of this node in `samples[start:end]`.
2. Draw features without replacement up to `max_features`, using a Fisher–Yates
   shuffle with `rand_int`. Constant features are recorded and skipped for all
   descendant nodes (`n_constant_features`).
3. `partitioner.sort_samples_and_feature_values(feature)` sorts the node samples by
   that feature (dense) or walks the sparse data structures.
4. Walk samples in sorted order. After each position where the value changes and
   `min_samples_leaf` holds on both sides, call `criterion.update(pos)` and read
   `criterion.children_impurity(&impurity_left, &impurity_right)`.
5. `proxy_impurity_improvement = impurity - (left_weight*left_impurity + right_weight*right_impurity)/total`
   decides the best split, with `min_impurity_decrease` and monotonic constraints.
6. Missing values: `missing_go_to_left` is decided by comparing the impurity of
   sending missing samples left or right.
7. `_init_split(&best_split, end)`: if nothing was found, `best_split.threshold = INFINITY`
   and the builder makes a leaf.

```mermaid
sequenceDiagram
    participant B as DepthFirstTreeBuilder
    participant S as Splitter
    participant C as Criterion
    participant T as Tree
    B->>S: node_reset(start, end)
    S->>C: init(y, sample_weight, start, end)
    C-->>S: weighted_n_node_samples
    B->>S: node_split()
    loop each drawn feature
        S->>S: sort samples by feature
        S->>C: reset()
        loop each candidate threshold
            S->>C: update(pos)
            C-->>S: impurity_left, impurity_right
            S->>S: proxy_impurity_improvement()
        end
    end
    S-->>B: SplitRecord or pos = -1
    B->>T: add node, children or leaf
    B->>B: push left and right
```

`RandomSplitter.node_split_random` is cheaper: it picks a random threshold between
the min and max of the drawn feature. That is what makes ExtraTrees more random.

### 4. Criteria

`Criterion` keeps running sums for the node and for the candidate left side:
- `ClassificationCriterion`: `weighted_n_left`, `weighted_n_right`,
  `sum_left[k]`, `sum_right[k]` per class, for every output.
- `Gini.update`: `impurity_left = 1 - Σ (sum_left/total_left)²`.
- `Entropy.update`: `-Σ p log p` for the non-zero classes (`_log` handles 0).
- `MSE`: sums of `y` and `y²`; `Poisson` uses `sum(y)` and `sum(y·yhat)` style terms.
- `MAE` sorts the values and uses precomputed absolute errors.

`proxy_impurity_improvement()` returns a cheaper expression with the same argmax,
so the split loop can avoid divisions while scanning.

### 5. The `Tree` arrays and prediction

`Tree` is a set of parallel arrays of length `node_count`:

| Field | Meaning |
|---|---|
| `children_left`, `children_right` | Child ids; `-1` (TREE_LEAF) for leaves. |
| `feature`, `threshold` | The split: left if `X[:, feature] <= threshold`. |
| `impurity`, `n_node_samples`, `weighted_n_node_samples` | Node statistics. |
| `value` | Prediction, shape `(node_count, n_outputs, max_n_classes)`; a leaf holds class counts or the mean. |
| `missing_go_to_left` | Which side receives NaN at this node. |
| `split_kind` / `bitset` fields | Categorical splits (bit sets or hashes). |

`Tree.predict` calls `_predict_dense` or `_predict_sparse_csr`: start at node 0,
while not a leaf go left or right by the test above, then copy `value[node]`.
`apply` returns the leaf id. `decision_path` returns the node path as a sparse matrix.

## Key data structures

| Struct / class | Main fields | Meaning |
|---|---|---|
| `Node` (C struct in `_tree.pxd`) | `left_child`, `right_child`, `feature`, `threshold`, `impurity`, `n_node_samples`, `weighted_n_node_samples`, `missing_go_to_left`, `value`, `n_classes`, `is_categorical`, `bitset_index`, ... | One node. `Tree` stores an array of them.
| `SplitRecord` | `feature`, `threshold`, `pos`, `impurity_left`, `impurity_right`, `proxy_impurity_improvement` | Candidate split.
| `ParentInfo` | `impurity`, `n_constant_features`, `lower_bound`, `upper_bound`, `missing_go_to_left` | What the parent passes down.
| `Tree` | `nodes`, `values`, `max_depth`, `n_features`, `n_outputs`, `n_classes` | The fitted model.
| `BaseDecisionTree` | `criterion`, `splitter`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `ccp_alpha`, `monotonic_cst` | Public hyperparameters.

## Pseudocode

Simplified depth-first build:

```python
def build(tree, X, y, sample_weight):
    splitter.init(X, y, sample_weight)
    stack = [Record(start=0, end=n_samples, depth=0, parent=UNDEFINED)]
    while stack:
        rec = stack.pop()
        splitter.node_reset(rec.start, rec.end)      # criterion.init
        n = rec.end - rec.start
        if (rec.depth >= max_depth or n < min_samples_split
                or n < 2 * min_samples_leaf):
            add_leaf(tree, rec)
            continue
        split = splitter.node_split()                # best feature/threshold
        if split.pos < 0:                            # no valid split
            add_leaf(tree, rec)
        else:
            node = add_split(tree, split)
            stack.push(left_record(rec, split, node))
            stack.push(right_record(rec, split, node))
```

Simplified dense split scan for one feature:

```python
def best_split_on_feature(feature):
    sort_samples_by(feature)
    criterion.reset()
    best = None
    for p in range(start, end - min_samples_leaf):
        criterion.update(p)                          # move one sample left
        if X[p, feature] == X[p + 1, feature]:
            continue                                 # not a real threshold
        if p - start + 1 < min_samples_leaf:
            continue
        score = criterion.proxy_impurity_improvement()
        if score > best.score:
            best = Split(feature, (X[p, feature] + X[p+1, feature]) / 2, p)
    return best
```

## Knobs

| Knob | Effect |
|---|---|
| `criterion` | `"gini"`, `"entropy"`, `"log_loss"` for classification; `"squared_error"`, `"friedman_mse"`, `"absolute_error"`, `"poisson"` for regression. |
| `splitter` | `"best"` (exact search) or `"random"` (ExtraTree). |
| `max_depth` | Hard depth limit (default `None`: unlimited). |
| `min_samples_split`, `min_samples_leaf` | int or fraction; stops small nodes. |
| `max_features` | int, float, `"sqrt"`, `"log2"`, `None`. |
| `max_leaf_nodes` | Switches to best-first growth. |
| `min_impurity_decrease` | Minimum impurity gain to accept a split. |
| `ccp_alpha` | Cost-complexity pruning after the build (`_cost_complexity_prune`). |
| `class_weight`, `sample_weight` | Re-weight the node statistics. |
| `monotonic_cst` | Forces the prediction to be monotone in chosen features. |
| `random_state` | Feature draws and random splitter. |

## How it connects

- **Estimator API (§01):** `BaseDecisionTree` is a `BaseEstimator` + `ClassifierMixin`/`RegressorMixin`.
- **Validation (§02):** `validate_data` accepts sparse CSC and `y` with `multi_output=True`.
- **Ensembles (§08):** `RandomForest` builds many trees on bootstrap samples; `GradientBoosting` fits trees on residuals. Both call `_fit_validated` to share validation.
- **Feature importance:** `feature_importances_` is the weighted impurity decrease per feature, normalized.
- **Inspection (§13):** `plot_tree` and `export_text` read the same `Tree` arrays.
- **Model selection (§05):** `max_depth`, `min_samples_leaf` and `ccp_alpha` are tuned there.

## Not confirmed

- The categorical split details (`bitset_index`, hash splits) are visible in the structs, but only their existence is reported here; their full algorithm was not traced.
