# Scikit-learn

*Deep Dive — The API That Won ML*

## Idea
Scikit-learn works because every estimator follows one contract: `fit`, `predict`, `transform`, and a trailing underscore for learned state. Pipelines and ColumnTransformer build on that contract and make leakage-free, deployable models.

## Picture
```mermaid
flowchart LR
  X["Raw DataFrame"] --> CT["ColumnTransformer"]
  CT --> NUM["Numeric track: impute, scale"]
  CT --> CAT["Categorical track: impute, one-hot"]
  NUM --> M["Model"]
  CAT --> M
  M --> P["Pipeline: one object"]
  P --> CV["cross_val_score: no leakage"]
  P --> GS["GridSearchCV: clone and set_params"]
  P --> J["joblib.dump: deploy one artifact"]
```

Used scikit-learn two solid years before I understood *why* it works this way. Called `fit()`, called `predict()`, got number, moved on. Library felt like black box pleasant to use. Why separate `fit` and `transform`? Why every learned attribute ends with underscore? Why `Pipeline` exists when manual chaining works? Never asked. Not knowing what sits under API started to hurt. Here dive.

Scikit-learn started in 2007 as Google Summer of Code project by David Cournapeau. In 2010, researchers at INRIA shaped it into modern form. Key paper—Buitinck, Louppe, and others, 2013—defined **estimator specification** that became de facto standard for machine learning in Python. Over 200 algorithms. Same three-verb contract.

## The Three Verbs

Imagine house-price predictor. Training data has three houses: 1,200 sq ft bungalow sold for $180k, 2,400 sq ft colonial for $360k, 3,600 sq ft mansion for $540k. Goal: predict price of new 1,800 sq ft house.

In scikit-learn, every algorithm speaks same three verbs. First verb: `fit`. Fitting means learning from data—computing parameters algorithm needs. For linear regression, find slope and intercept. For scaler, compute mean and standard deviation. For random forest, grow trees. Different algorithms. Different internals. Same word.

```python
from sklearn.linear_model import LinearRegression
import numpy as np

X_train = np.array([[1200], [2400], [3600]])
y_train = np.array([180000, 360000, 540000])

model = LinearRegression()
model.fit(X_train, y_train)
```

After `fit`, model learned something. It stored slope in `model.coef_` and intercept in `model.intercept_`. Next verb: `predict`.

```python
X_new = np.array([[1800]])
model.predict(X_new)   # array([270000.])
```

Third verb: `transform`. This belongs to **transformers**—objects that reshape data, not make predictions. `StandardScaler` is transformer. It learns mean and standard deviation during `fit`, then uses those numbers to center and scale data during `transform`.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train)             # learns mean=2400, std=980
X_scaled = scaler.transform(X_train)  # centers and scales
```

Whole contract. `fit` learns. `predict` predicts. `transform` transforms. Three verbs. 200+ algorithms. Zero exceptions. Design made scikit-learn default.

## The LEGO Principle

Think of scikit-learn estimators as LEGO bricks. Every brick has same connector system on top and bottom—studs and tubes. 2×4 brick, wheel, window frame, tiny flower—they all snap together same way. Connector system is API. Brick function is algorithm.

What this means in practice. Suppose house-price predictor struggles with linear regression and we want random forest instead. Watch how little changes:

```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
model.predict(X_new)
```

One line changed. Rest of evaluation code, pipeline, cross-validation—all works same. We swapped brain of system without rewiring anything. LEGO principle in action. Not accident. 2013 API design paper by Buitinck, Louppe, and colleagues made this explicit goal: any estimator should be replaceable by any other estimator serving same role.

Took this for granted long time. Tried different ML library lacking this consistency—realized how much cognitive load uniform API saves. Every algorithm in that library had its own method names and conventions. Felt like learning new language for each model. Scikit-learn consistency feels invisible when present and painful when missing.

## The Underscore Convention

This part looked like quirk for long time. Every attribute scikit-learn learns from data ends with trailing underscore. `coef_`. `intercept_`. `mean_`. `scale_`. `feature_importances_`. Things you set yourself—hyperparameters—have no underscore. `n_estimators`. `C`. `max_depth`.

Not style preference. Load-bearing architecture.

Scikit-learn has function called `clone()`. It takes fitted estimator and creates fresh, unfitted copy with same hyperparameters. How does it know hyperparameters vs learned state? Underscore. Everything without underscore gets copied. Everything with underscore gets dropped. That lets `GridSearchCV` try hundreds of hyperparameter combinations—it clones estimator for each combination, sets new hyperparameters via `set_params()`, and fits from scratch.

```python
from sklearn.base import clone

original = RandomForestRegressor(n_estimators=100)
original.fit(X_train, y_train)

fresh = clone(original)
# fresh.n_estimators → 100 (hyperparameter copied)
# fresh.feature_importances_ → doesn't exist (learned state dropped)
```

Companion pair makes this machinery work: `get_params()` and `set_params()`. Every estimator has them. `get_params()` returns dictionary of all hyperparameters. `set_params()` updates them. These methods drive grid search, randomized search, and pipeline parameter access. Not convenience methods—foundation.

```python
model = RandomForestRegressor(n_estimators=100, max_depth=5)
model.get_params()
# {'n_estimators': 100, 'max_depth': 5, 'random_state': None, ...}

model.set_params(n_estimators=200)
# now model.n_estimators == 200, no refitting needed
```

Convention looked cosmetic until I understood what depends on it. Now it looks like one of most elegant design decisions in library.

## Your First Pipeline

Back to house-price predictor. So far we used one feature—square footage. Real datasets have many features, and most need preparation before model can use them. Maybe square footage needs scaling. Maybe missing values need filling. Maybe we add polynomial features. Each step is transformer, and steps must run in sequence before prediction.

You could do this manually. Fit scaler on training data, transform it, then fit model on scaled data. At prediction time, transform new data with same scaler, then predict. Two objects to track. Two separate calls to coordinate. Forget to transform test data with same scaler—or worse, fit new scaler on test data—and results get contaminated.

`Pipeline` solves this by chaining transformers and final estimator into single object. Think assembly line. Raw materials go in, pass through sequence of stations, finished product comes out. Each station does one thing. Pipeline coordinates whole flow.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2)),
    ('model', LinearRegression())
])

pipe.fit(X_train, y_train)    # scaler fits → poly fits → model fits
pipe.predict(X_new)           # scaler transforms → poly transforms → model predicts
```

When you call `pipe.fit(X_train, y_train)`, pipeline calls `fit_transform` on each transformer in sequence, passing transformed output to next step. Final estimator gets `fit` only (no transform—it is predictor, not transformer). When you call `pipe.predict(X_new)`, each transformer calls `transform` (not fit—it uses what it already learned), and final estimator calls `predict`.

Important enough to say twice: pipeline ensures transformers are fitted on training data and applied to test data. It never re-fits on test data by accident. That single guarantee kills whole class of bugs.

Shorthand called `make_pipeline()` auto-generates step names so you do not need to invent them. Use it for quick prototypes. Use explicit `Pipeline` constructor when you need to reference steps by name later—which you will once hyperparameter tuning starts.

## ColumnTransformer — Parallel Assembly Lines

House-price dataset grew. Now we have square footage (numeric), number of bedrooms (numeric), neighborhood (categorical—"downtown", "suburbs", "rural"), and condition (categorical—"good", "fair", "poor"). Numeric columns need scaling. Categorical columns need encoding. One scaler over everything makes no sense—"downtown" cannot become z-score.

`ColumnTransformer` solves this. Think split assembly line into parallel tracks. Numeric features go down one track and get scaled. Categorical features go down another and get encoded. Outputs merge back together at end.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

num_pipe = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler()
)

cat_pipe = make_pipeline(
    SimpleImputer(strategy='most_frequent'),
    OneHotEncoder(handle_unknown='ignore')
)

preprocessor = ColumnTransformer([
    ('num', num_pipe, ['sqft', 'bedrooms']),
    ('cat', cat_pipe, ['neighborhood', 'condition'])
])
```

Each tuple in `ColumnTransformer` has three parts: name, transformer (or sub-pipeline), and columns it applies to. Name is arbitrary—pick something descriptive. Columns can be list of names (if using DataFrame) or list of integer indices.

Now wrap whole thing into final pipeline with model at end:

```python
from sklearn.ensemble import RandomForestRegressor

pipe = Pipeline([
    ('prep', preprocessor),
    ('model', RandomForestRegressor(n_estimators=100, random_state=42))
])

pipe.fit(X_train, y_train)
pipe.predict(X_test)
```

One object. Imputation, scaling, encoding, and prediction—all in single `fit` / `predict` call. LEGO bricks snapped together into something you can serialize with `joblib.dump(pipe, 'model.pkl')` and deploy as single artifact.

For datasets where columns change over time, use `make_column_selector`. Instead of hardcoding column names, select by dtype. `make_column_selector(dtype_include=np.number)` grabs all numeric columns, whatever they are called. This makes pipeline resilient to schema changes—a detail that matters once you move past notebooks.

## Building Your Own LEGO Brick

Sooner or later you need transformation scikit-learn does not provide. Maybe take log of square footage, compute price-per-bedroom feature, or clip outliers. You have two options.

Quick option: `FunctionTransformer`. It wraps any Python function into pipeline-compatible transformer:

```python
from sklearn.preprocessing import FunctionTransformer
import numpy as np

log_transformer = FunctionTransformer(np.log1p)
```

Now transformer. It has `fit` (does nothing—nothing to learn), `transform` (applies `np.log1p`), and plugs into any pipeline. For stateless transformations—where training data teaches nothing—this is enough.

Serious option: custom class. Use this when transformation needs to learn something during `fit`. Inherit from `BaseEstimator` and `TransformerMixin`, and you get `get_params`, `set_params`, and `fit_transform` for free.

```python
from sklearn.base import BaseEstimator, TransformerMixin

class OutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor        # hyperparameter — no underscore

    def fit(self, X, y=None):
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr   # learned — underscore
        self.upper_ = q3 + self.factor * iqr   # learned — underscore
        return self                             # always return self
    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)
```

Notice discipline. Hyperparameter `factor` is stored in `__init__` without underscore. Learned bounds `lower_` and `upper_` are set in `fit` with underscore. `fit` returns `self`. `transform` uses only attributes set during `fit`—it never peeks at training data directly. These are not guidelines. They are contract. Break any rule and `clone()`, `GridSearchCV`, and `Pipeline` silently misbehave.

I still occasionally get tripped up on when to use `FunctionTransformer` versus custom class. Rule I settled on: if transformation depends on training data statistics (mean, percentiles, vocabulary), write class. If it is pure mathematical function applied element-wise, use `FunctionTransformer`.

If you want to verify custom estimator works with full scikit-learn ecosystem, use `check_estimator()`. It runs battery of tests—does `fit` return `self`? Does `clone()` work? Does it handle sparse input?—and tells you exactly where contract broke.

## Cross-Validation and the Leakage Trap

Caused data leakage for months before pipelines clicked. I fit `StandardScaler` on whole dataset, transformed everything, then split into train and test. Test scores looked fantastic. Test scores lied.

Why. When you fit scaler on entire dataset, scaler computes mean and standard deviation using *all* data—including test set. Later, when you evaluate on that test set, model has already seen test set's statistical fingerprint baked into scaled features. Test set is no longer unseen data. Accuracy estimate becomes optimistic, sometimes dramatically.

Fix: fit transformers on training data only and apply them to test data. Easy to say. Easy to mess up by hand across multiple preprocessing steps. Pipelines make it automatic.

When you pass pipeline to `cross_val_score`, this happens inside each fold: pipeline gets cloned (fresh copy, same hyperparameters, no learned state), then `fit` runs on that fold's training split. Every transformer inside pipeline fits on only training-split data. Then `predict` runs on validation split—transformers `transform` using what they learned from training, and model predicts. No leakage. Automatic.

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='neg_mean_absolute_error')
print(f"MAE: {-scores.mean():.0f} ± {scores.std():.0f}")
```

Always pass pipeline—not bare model—to `cross_val_score`. Pass bare model and do preprocessing outside, and leakage comes back through back door.

Subtler leakage catches even experienced practitioners: feature selection. Select features on full dataset (say, top 10 by correlation with target) and then cross-validate, and feature selection already saw validation folds. Fix is same—put feature selection inside pipeline so it gets redone on each fold's training data.

For time-series data, standard `KFold` cross-validation is dangerous. It shuffles data, which means future observations can leak into training set. Use `TimeSeriesSplit` instead—it respects temporal order, always training on past and validating on future.

## Grid Search — What Happens Under the Hood

Now reason for earlier internals—`clone()`, `get_params()`, `set_params()`—becomes clear.

`GridSearchCV` takes estimator (or pipeline) and grid of hyperparameters to try. For each combination, it clones estimator, calls `set_params()` to inject new hyperparameters, then runs cross-validation. Combination with best average score wins. Winning parameters go to `best_params_` and refitted estimator goes to `best_estimator_`.

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'model__n_estimators': [50, 100, 200],
    'model__max_depth': [5, 10, None],
    'prep__num__simpleimputer__strategy': ['mean', 'median']
}

search = GridSearchCV(pipe, param_grid, cv=5, scoring='neg_mean_absolute_error')
search.fit(X_train, y_train)

search.best_params_      # the winning combination
search.best_estimator_   # the pipeline refitted on all training data with best params
```

Notice parameter naming: `model__n_estimators` means "go into step named 'model', then set its `n_estimators` parameter." Double underscore is path separator. For nested pipelines inside `ColumnTransformer`, path gets deeper: `prep__num__simpleimputer__strategy` navigates into preprocessor, then numeric sub-pipeline, then `SimpleImputer` step.

This path-based addressing runs entirely on `get_params(deep=True)`. Call it on pipeline and it returns every hyperparameter at every nesting level, fully qualified. That is what `GridSearchCV` iterates over.

`RandomizedSearchCV` works same way but samples hyperparameter combinations randomly instead of exhaustively. For large search spaces, it is almost always better—you get 90% of benefit in fraction of time. Pass distributions instead of lists and set `n_iter` to control how many combinations to try.

## Production Patterns

Few patterns that barely matter in notebooks but matter hard once pipeline serves real traffic.

**Serialize whole pipeline.** Never save model alone. Save `RandomForestRegressor` without preprocessing pipeline, and you must reconstruct exact same scaler, imputer, and encoder at serving time—and hope parameters match. Save entire pipeline with `joblib.dump(pipe, 'pipeline.pkl')`. Load it. Call `predict`. Done.

**Handle unseen categories.** In production, model will hit categorical values it never saw during training. If `OneHotEncoder` does not know what to do, it throws error and service crashes. Set `handle_unknown='ignore'` and unseen categories get encoded as all zeros—a graceful degradation that keeps pipeline running.

**Use DataFrame output for debugging.** Since scikit-learn 1.2, you can call `.set_output(transform='pandas')` on any transformer or pipeline. Instead of NumPy array with mysterious column indices, you get DataFrame with named columns. This makes it much easier to verify preprocessing does what you think it does. You can also set it globally with `sklearn.set_config(transform_output='pandas')`.

**Transform targets properly.** If you need to log-transform target variable (common in price prediction—our house-price scenario included), do not do it manually. Use `TransformedTargetRegressor`. It applies transformation during `fit`, trains model on transformed targets, and automatically inverts transformation during `predict`. Keeps leakage math clean.

```python
from sklearn.compose import TransformedTargetRegressor

model = TransformedTargetRegressor(
    regressor=pipe,
    func=np.log1p,
    inverse_func=np.expm1
)
model.fit(X_train, y_train)
model.predict(X_test)  # predictions in original dollar scale
```

**Validate your schema.** In production, data reaching pipeline may have different column orders, missing columns, or wrong types. Libraries like Pandera or Pydantic can enforce schema before pipeline sees data. This catches errors at API boundary instead of deep inside transformer where stack trace is unhelpful.

## Where Scikit-learn Ends

Scikit-learn is exceptional for tabular data that fits in memory. Most real-world business problems—churn prediction, credit scoring, demand forecasting, fraud detection—look exactly like this. If data lives in DataFrame with rows and columns, scikit-learn is likely right tool.

Not right tool when data is images, audio, video, or raw text. Scikit-learn has no concept of convolutional layers, attention mechanisms, or learned embeddings. For those, use PyTorch or TensorFlow.

Not right tool when dataset does not fit in RAM. Scikit-learn loads everything into memory. For datasets with hundreds of millions of rows, use frameworks that support out-of-core processing or distributed training. Some estimators offer `partial_fit()` for incremental learning—`SGDClassifier`, `MiniBatchKMeans`, few others—but support is patchy and API is different enough that you lose pipeline composability.

Not right tool when you need GPU acceleration. Everything runs on CPU. For training deep networks or doing inference at scale on GPUs, scikit-learn has nothing to offer.

Knowing where walls are matters as much as knowing what sits inside. Scikit-learn dominates its domain—tabular, in-memory, CPU-based ML—and steps aside gracefully when you need more.

We started with three houses and three verbs. We found trailing underscore is load-bearing architecture, not style choice. We built pipelines that act as assembly lines, split them into parallel tracks with `ColumnTransformer`, and created custom LEGO bricks that snap into same system. We saw how `clone()` and `set_params()` are hidden engine behind grid search, and how pipelines make data leakage structurally impossible.

Hope next time you see scikit-learn pipeline in codebase, you do not treat it like black box that happens to work. See machinery underneath—the contract, conventions, and design decisions that made one library default for whole field.

## Recall
1. What are the three verbs of the scikit-learn API?
2. Why do learned attributes end with an underscore, and which function depends on it?
3. What does a `Pipeline` do on `fit` and on `predict`?
4. What does the parameter name `model__n_estimators` mean in a grid search?

<details><summary>Answers</summary>

1. `fit` (learn from data), `predict` (make predictions), and `transform` (reshape data, for transformers).
2. The underscore marks learned state; no underscore marks hyperparameters. `clone()` copies everything without an underscore and drops everything with one, which is how `GridSearchCV` makes fresh unfitted copies.
3. On `fit`, it calls `fit_transform` on each transformer in order and `fit` on the final estimator. On `predict`, each transformer calls only `transform` (using what it learned) and the final estimator calls `predict`.
4. Go into the pipeline step named 'model' and set its `n_estimators` parameter; the double underscore is the path separator.

</details>

## Related on BackpropBytes
- [016 — The Contract — Why Interfaces Matter](../topics/016-the-contract-why-interfaces-matter.html)
- [065 — ML class design patterns](../topics/065-ml-class-design-patterns.html)
- [054 — Inheritance: When the Framework Says So](../topics/054-inheritance-when-the-framework-says-so.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
