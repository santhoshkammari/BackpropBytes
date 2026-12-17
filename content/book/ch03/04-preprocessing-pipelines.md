# Preprocessing Pipelines

## Idea
Put every preprocessing step and the model into one Pipeline object. Fit it once on training data, and it replays the same steps on test data and in production.

## Picture
```mermaid
flowchart LR
  A["Raw rows<br/>age, income, occupation"] --> B["ColumnTransformer"]
  B -->|"numeric"| C["Median imputer"]
  C --> D["StandardScaler"]
  B -->|"categorical"| E["Most-frequent imputer"]
  E --> F["OneHotEncoder"]
  D --> G["Concatenate"]
  F --> G
  G --> H["LogisticRegression"]
  H --> I["fit once on train"]
  I --> J["joblib file"]
  J --> K["predict in production"]
```

**TL;DR:** A preprocessing pipeline chains every transformation — scaling, encoding, imputation — into a single object that you fit once on training data and replay identically on test data and in production. Scikit-learn's `Pipeline` and `ColumnTransformer` eliminate the entire class of bugs where training and inference disagree on how data was prepared. This section builds pipelines from scratch, walks through how each piece works under the hood, and confronts the subtle leakage bugs that pipelines exist to prevent.

Shipped loan-approval model once. Model approved everyone. Reason: production scaler fresh, never fit on training data, so model saw raw features and treated them as standardized. Preprocessing pipelines stop this bug class.

Scikit-learn's `Pipeline` solves this gap. It bundles every preprocessing step and final model into one object. Call `.fit()` once on training data, whole chain — imputation, scaling, encoding, modeling — locks in. Later call `.predict()` on new data, every step replays with exact parameters learned during training. No mismatch. No gap.

## The Gap Problem

Start with concrete scenario. Building loan approval model. Dataset has three columns: `age` (numeric), `income` (numeric), and `occupation` (categorical). Even this tiny dataset needs at least three preprocessing steps: impute missing values, scale numbers, encode categories. Here is same workflow without pipeline.

```python
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import numpy as np

# Step 1: Impute
imputer = SimpleImputer(strategy="median")
X_train_imputed = imputer.fit_transform(X_train[["age", "income"]])

# Step 2: Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)

# Step 3: Encode
encoder = OneHotEncoder(handle_unknown="ignore")
X_train_encoded = encoder.fit_transform(X_train[["occupation"]])

# Step 4: Combine... somehow
# Step 5: Train model
# Step 6: Save scaler, imputer, encoder, model separately
# Step 7: In production, load all four, apply in correct order
# Step 8: Pray
```

Every gap between steps hides bugs. Fit scaler on test data by accident? Forgot imputer in production? Encoding categories shifted between training and serving? Bug not in one step. Bug lives in *spaces between* steps.

Factory floor picture. Four workers at separate tables. Someone must carry half-finished product between tables. That someone = you, writing fragile glue code. Pipeline = conveyor belt. It connects stations. Parts move automatically. Nothing drops between stations.

## Your First Pipeline — The Assembly Line

Here is loan approval preprocessing as pipeline. Start with numeric columns only.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])
```

Each list entry is tuple: name (your choice, for later reference) plus transformer or estimator object. One hard rule: every step except last must implement `.transform()`. Last step can be transformer too, but usually model — classifier or regressor — with `.fit()` and `.predict()`.

Now watch `.fit()` on this pipeline.

```python
pipe.fit(X_train, y_train)
```

That one line does three things. Fits imputer on training data and transforms. Fits scaler on imputed training data and transforms. Fits logistic regression on scaled, imputed data. Three fits. In order. Output from one feeds next. Conveyor belt runs.

Later call `.predict()` on new data, pipeline replays chain — but each step only transforms, using parameters learned during `.fit()`. Imputer fills same median values. Scaler subtracts same mean and divides by same standard deviation. Model predicts with same weights. No refit. No gap.

```python
pipe.predict(X_test)    # imputer.transform → scaler.transform → model.predict
pipe.score(X_test, y_test)
```

Whole idea. One object. One `.fit()`. One `.predict()`.

## What Happens Under the Hood

Understand machinery inside `Pipeline.fit()`. It exposes design choice that trips people up. Here is sklearn pseudocode.

```python
# Pseudocode for Pipeline.fit(X, y)
Xt = X
for name, step in all_steps_except_last:
    if hasattr(step, "fit_transform"):
        Xt = step.fit_transform(Xt, y)
    else:
        Xt = step.fit(Xt, y).transform(Xt)

last_step.fit(Xt, y)
```

Notice `fit_transform` check. If step has dedicated `.fit_transform()`, sklearn calls that instead of separate `.fit()` and `.transform()`. Reason: some transformers run faster this way. PCA, for example, computes SVD once during `fit_transform` instead of in `fit` and again in `transform`. Optimization, not semantic difference. Interviewers may probe this.

Other thing: `y` passes through every step. Most transformers ignore it; their `.fit()` accepts `y=None`. Some — like target encoders or feature selectors based on mutual information — use target variable during fitting. That is why it stays in chain.

Useful shorthand: `make_pipeline`. It builds pipeline without manual step names. Names come from class names.

```python
from sklearn.pipeline import make_pipeline

pipe = make_pipeline(SimpleImputer(strategy="median"),
                     StandardScaler(),
                     LogisticRegression())
```

Step names become `"simpleimputer"`, `"standardscaler"`, `"logisticregression"`. Fine for quick prototyping. For tuning or debugging later, explicit names worth extra keystrokes.

## ColumnTransformer — Routing Mixed Data

Loan approval pipeline so far handles only numeric columns. But `occupation` is categorical. Cannot scale string. Need different transformations for different columns. That is why `ColumnTransformer` exists.

Think sorting station on factory floor. Raw data arrives on conveyor belt. `ColumnTransformer` pulls numeric columns, sends them down one sub-belt (impute, then scale). Pulls categorical columns, sends them down another sub-belt (impute, then one-hot encode). End result: glue outputs back into one array, send onward.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

numeric_cols = ["age", "income"]
categorical_cols = ["occupation"]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_cols),
    ("cat", categorical_pipe, categorical_cols)
])

full_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression())
])

full_pipe.fit(X_train, y_train)
full_pipe.score(X_test, y_test)
```

Each tuple inside `ColumnTransformer` has three parts: name, transformer or sub-pipeline, and columns to route into it. Output columns concatenate in listed order.

This confused me first time: `remainder` parameter. Default is `remainder="drop"`. Any column not named explicitly gets dropped silently. If dataset has `loan_amount` and you forgot it, column disappears. No error. No warning. Gone.

```python
# If you want unmentioned columns to pass through untouched:
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_cols),
    ("cat", categorical_pipe, categorical_cols)
], remainder="passthrough")
```

This still bites me sometimes. If model accuracy drops after adding new feature, first check whether `ColumnTransformer` includes it. `remainder="passthrough"` is safe default for exploration. Switch to explicit column lists when you want strict production control.

One more thing. If you want pipeline output as pandas DataFrame, with column names intact, instead of numpy array, sklearn 1.2+ allows this.

```python
full_pipe.set_output(transform="pandas")
```

That one line makes every transformer in chain return DataFrames. Debugging gets much easier when intermediate outputs have column names instead of anonymous indices.

## Custom Transformers — When sklearn Isn't Enough

Sklearn built-in transformers cover common cases — scaling, encoding, imputation. Real data asks for more. Maybe log-transform skewed income. Maybe extract day-of-week from timestamp. Maybe compute ratio of two columns. No built-in transformer for these. Build your own.

Two ways. For quick stateless transformations — things that learn nothing from data — use `FunctionTransformer`.

```python
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import numpy as np

log_transformer = FunctionTransformer(np.log1p)

pipe = Pipeline([
    ("log", log_transformer),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])
```

`FunctionTransformer` wraps any callable into sklearn-compatible transformer. Wrapped function runs during `.transform()`. `.fit()` does nothing. Quick. Clean. No class definition.

But what if transformation must learn from training data? Say you clip outliers at 1st and 99th percentiles — percentiles computed from training data, then applied unchanged to test data. That is **stateful** transformation. `FunctionTransformer` cannot do that. Use custom class.

```python
from sklearn.base import BaseEstimator, TransformerMixin

class PercentileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower=1, upper=99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.lower_bound_ = np.percentile(X, self.lower, axis=0)
        self.upper_bound_ = np.percentile(X, self.upper, axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.lower_bound_, self.upper_bound_)
```

Few things to unpack. Inheriting from `BaseEstimator` gives `.get_params()` and `.set_params()` for free, so transformer works with `GridSearchCV` and pipeline cloning. Inheriting from `TransformerMixin` gives default `.fit_transform()` that calls `.fit()` then `.transform()`.

`__init__` must only assign parameters. No computation. No data access. This is contract with sklearn's parameter inspection system. Break it, `GridSearchCV` silently breaks in confusing ways.

Learned attributes get trailing underscore: `self.lower_bound_`, not `self.lower_bound`. Sklearn convention. It marks "learned from data during `.fit()`" versus "set by user in `__init__`." Sklearn uses this distinction internally.

Honest take: intuition here still forming. Rough rule: if you store something outside function and use it later, `FunctionTransformer` no longer enough. Write class.

If you made it this far, you can build real preprocessing pipelines. You know how to chain transformers, route column types through `ColumnTransformer`, and write custom transformers when built-ins fall short. Useful skill. You could stop here and still have solid toolkit for sklearn projects.

What we have not covered: why pipelines exist in first place — not for convenience, but defense against specific, nasty bug class. Also not covered: what happens when pipeline leaves laptop and must survive in production.

Short version: pipelines prevent data leakage during cross-validation, and serialize into one file that guarantees identical preprocessing at serving time. That is 80% summary.

But if not knowing *how* leakage happens, and *why* it is hard to catch, keeps nagging you — keep reading.

## The Leakage Trap

Here is line of code that looks innocent.

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)        # <-- the trap

X_train, X_test = train_test_split(X_scaled, test_size=0.2)
```

Scaler fit on *all* data, including test set. Mean and standard deviation now contain information from samples model will later be evaluated on. Test set is no longer independent. Accuracy estimate turns optimistic. You have **data leakage**.

This is one of most common machine-learning mistakes. Frighteningly easy. Code runs. No errors. Model trains. Accuracy looks great — maybe suspiciously great. Problem often appears months later, when production performance misses offline numbers.

Fix: put every preprocessing step *inside* pipeline, let cross-validation handle fitting.

```python
from sklearn.model_selection import cross_val_score

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])

scores = cross_val_score(pipe, X, y, cv=5)
```

Now, on each of five folds, scaler fits only on training portion of that fold. Validation portion gets scaled with training-fold statistics. No information crosses boundary. Factory picture again: conveyor belt runs inside sealed room for each fold. Validation set never touches assembly line.

This gets more dangerous with fancier preprocessing. Target encoding — replacing categories with target mean — leaks especially easily. If encoder sees test labels during fitting, it encodes test-set categories with their own outcomes. Circular. Pipeline enforces discipline: `.fit()` sees training data only. Full stop.

For time-series data, same discipline applies to split strategy. `KFold` shuffles randomly, so future data can leak into training folds. Use `TimeSeriesSplit` instead. It respects temporal order. Train on past. Evaluate on future.

## Tuning Across the Entire Chain

Here pipeline really flexes. You want to tune not only model hyperparameters, but preprocessor hyperparameters too. Should imputer use mean or median? Should one-hot encoder drop first category or keep all? Pipeline lets you search all of it in one go.

Trick: sklearn double-underscore naming convention. Each pipeline step has name. Reach nested parameters by chaining names with `__`.

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    "prep__num__imputer__strategy": ["mean", "median"],
    "prep__cat__encoder__drop": [None, "first"],
    "model__C": [0.1, 1.0, 10.0]
}

search = GridSearchCV(full_pipe, param_grid, cv=5, scoring="f1")
search.fit(X_train, y_train)
print(search.best_params_)
```

Trace one parameter name. `"prep__num__imputer__strategy"` means: in pipeline, find step `prep` (`ColumnTransformer`). Inside it, find sub-transformer `num` (numeric pipeline). Inside that, find step `imputer`. Set parameter `strategy`. Four levels deep, reached with one flat string. This is why explicit step names matter. You need them for parameter paths.

Because pipeline sits inside `GridSearchCV`, every candidate combination gets proper cross-validation. Scaler refits on each fold's training data. No leakage, even during tuning.

## Serialization and Production

Fitted pipeline contains everything: imputer's learned medians, scaler's learned means and standard deviations, encoder's learned categories, model's learned weights. All of it serializes into one file.

```python
import joblib

joblib.dump(full_pipe, "loan_approval_pipeline.joblib")
```

In production, load one file and call `.predict()`. Preprocessing at inference time is byte-for-byte identical to preprocessing during training. That is guarantee.

```python
loaded_pipe = joblib.load("loan_approval_pipeline.joblib")
predictions = loaded_pipe.predict(new_applications)
```

One file. One load. Zero chance of train-serve skew — at least on preprocessing side.

Back to factory analogy. Instead of shipping four separate machines (imputer, scaler, encoder, model) and hoping someone assembles them correctly, you ship whole assembly line as one sealed unit. Plug in. Feed raw materials. Finished product comes out.

Real-world limitation exists. `joblib` serializes Python objects, so production server needs same Python version, same sklearn version, and same custom transformer classes importable. Upgrade sklearn and internal representation of `StandardScaler` may change; saved pipeline may stop loading. For long-lived production systems, consider ONNX or strict dependency version locks.

## Beyond sklearn — Feature Stores

Sklearn pipelines solve offline problem well: training and batch inference with consistent preprocessing. They do not solve online problem. If model serves real-time predictions through API, you need features computed and served in milliseconds, and those features must match training exactly.

This is where **feature stores** like Feast and Tecton come in. Feature store is centralized system that computes, stores, versions, and serves features for training and inference. It handles things sklearn pipelines never will: point-in-time joins to prevent temporal leakage, real-time feature computation from streaming data, feature versioning across experiments, and shared registry so teams can discover and reuse features instead of rebuilding them.

Mental model: sklearn pipeline = recipe card in pocket. Feature store = full commercial kitchen where recipes are versioned, ingredients are prepped by specialists, and every dish is logged and traceable.

You do not need feature store for every project. For offline experiments, Kaggle competitions, or small-scale batch inference, serialized sklearn pipeline is enough. But once multiple models share features, real-time latency matters, or team members keep colliding in preprocessing code, feature stores become valuable.

## Recall
1. What is the 'gap problem' that pipelines solve?
2. What does `pipe.fit(X_train, y_train)` do internally?
3. What does `ColumnTransformer` do with columns you did not name?
4. When is `FunctionTransformer` not enough?
5. What are the rules for a custom transformer's `__init__` and learned attributes?
6. How do you tune a nested parameter in GridSearchCV?

<details><summary>Answers</summary>

1. With separate steps, bugs live in the spaces between them: a scaler fit on test data, a forgotten imputer in production, shifted encodings. A Pipeline bundles all steps and the model into one object.
2. For every step except the last it calls fit_transform (or fit then transform) and passes the output on; then it fits the last step on the transformed data.
3. By default (remainder="drop") it drops them silently. Use remainder="passthrough" to keep them.
4. When the transformation must learn from training data (stateful), like percentile clipping. Then write a class with BaseEstimator and TransformerMixin.
5. `__init__` only assigns parameters, with no computation or data access. Learned attributes get a trailing underscore, like `self.lower_bound_`.
6. Chain step names with double underscores, for example `prep__num__imputer__strategy`.

</details>

## Related on BackpropBytes
- [065 — ML class design patterns](../topics/065-ml-class-design-patterns.html)
- [049 — Class basics and `__init__`](../topics/049-class-basics-and-init.html)
- [188 — Point-in-time feature extraction](../topics/188-point-in-time-feature-extraction.html)
- [12 MLOps](../parts/12-mlops.html)
