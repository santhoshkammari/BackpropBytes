# Preprocessing Pipelines

## Idea
Put every preprocessing step and the model into one Pipeline object. Fit it once on training data, and it replays the same steps on test data and in production.

## Picture
```mermaid
flowchart LR
    accTitle: Preprocessing Pipelines
    accDescr: Flowchart: Raw rows age, income, occupation; ColumnTransformer; Median imputer; StandardScaler; Most-frequent imputer; OneHotEncoder; ...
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

<figure class="dg">
<svg viewBox="0 0 476 312" role="img" aria-label="Left: imputer, scaler, encoder and model are separate objects with four files, and you carry data between them, so the gaps hide bugs. Right: the same four steps sit inside one Pipeline object with one fit, one predict and one file."><title>Left: imputer, scaler, encoder and model are separate objects with four files, and you carry data between them, so the gaps hide bugs. Right: the same four steps sit inside one Pipeline object with one fit, one predict and one file.</title><desc>Loose steps leave gaps you fill with glue code; a Pipeline joins them into one object.</desc>
<defs><marker id="b0304a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0304b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0304c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Without pipeline</text>
<text class="h" x="256" y="22">With Pipeline</text>
<rect class="bx" x="20" y="40" width="110" height="32" rx="5"/><text class="s" x="75" y="60.2" text-anchor="middle">imputer</text>
<rect class="bxw" x="150" y="40" width="70" height="32" rx="4"/>
<text class="s wa" x="185" y="61" text-anchor="middle">file 1</text>
<path class="lw dash" d="M75,72 V96" marker-end="url(#b0304c)"/>
<rect class="bx" x="20" y="98" width="110" height="32" rx="5"/><text class="s" x="75" y="118.2" text-anchor="middle">scaler</text>
<rect class="bxw" x="150" y="98" width="70" height="32" rx="4"/>
<text class="s wa" x="185" y="119" text-anchor="middle">file 2</text>
<path class="lw dash" d="M75,130 V154" marker-end="url(#b0304c)"/>
<rect class="bx" x="20" y="156" width="110" height="32" rx="5"/><text class="s" x="75" y="176.2" text-anchor="middle">encoder</text>
<rect class="bxw" x="150" y="156" width="70" height="32" rx="4"/>
<text class="s wa" x="185" y="177" text-anchor="middle">file 3</text>
<path class="lw dash" d="M75,188 V212" marker-end="url(#b0304c)"/>
<rect class="bx" x="20" y="214" width="110" height="32" rx="5"/><text class="s" x="75" y="234.2" text-anchor="middle">model</text>
<rect class="bxw" x="150" y="214" width="70" height="32" rx="4"/>
<text class="s wa" x="185" y="235" text-anchor="middle">file 4</text>
<text class="s wa" x="20" y="282">you carry data between steps</text>
<text class="s wa" x="20" y="300">and ship 4 files: gaps = bugs</text>
<line class="gr" x1="238" y1="30" x2="238" y2="300"/>
<rect class="bxa" x="256" y="40" width="204" height="224" rx="8"/>
<text class="s ac" x="266" y="60">Pipeline</text>
<rect class="bx" x="276" y="72" width="164" height="30" rx="5"/><text class="s" x="358" y="91.2" text-anchor="middle">imputer</text>
<line class="la" x1="358" y1="102" x2="358" y2="118" marker-end="url(#b0304b)"/>
<rect class="bx" x="276" y="120" width="164" height="30" rx="5"/><text class="s" x="358" y="139.2" text-anchor="middle">scaler</text>
<line class="la" x1="358" y1="150" x2="358" y2="166" marker-end="url(#b0304b)"/>
<rect class="bx" x="276" y="168" width="164" height="30" rx="5"/><text class="s" x="358" y="187.2" text-anchor="middle">encoder</text>
<line class="la" x1="358" y1="198" x2="358" y2="214" marker-end="url(#b0304b)"/>
<rect class="bx" x="276" y="216" width="164" height="30" rx="5"/><text class="s" x="358" y="235.2" text-anchor="middle">model</text>
<text class="s ok" x="256" y="282">one fit, one predict</text>
<text class="s ok" x="256" y="300">one file</text>
</svg>
<figcaption>Loose steps leave gaps you fill with glue code; a Pipeline joins them into one object.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="During fit, the imputer, scaler and model each learn and save a median, a mean and std, and weights. During predict, the same steps only transform or predict, using those saved numbers."><title>During fit, the imputer, scaler and model each learn and save a median, a mean and std, and weights. During predict, the same steps only transform or predict, using those saved numbers.</title><desc>fit learns and stores each step's numbers once; predict reuses them unchanged.</desc>
<defs><marker id="b0304d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0304e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0304f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono h ac" x="20" y="22">pipe.fit(X_train, y_train)</text>
<rect class="bxa" x="20" y="36" width="132" height="40" rx="5"/><text class="s" x="86" y="52.2" text-anchor="middle">imputer</text><text class="s" x="86" y="68.2" text-anchor="middle">fit_transform</text>
<line class="la" x1="152" y1="56" x2="174" y2="56" marker-end="url(#b0304d)"/>
<rect class="bx" x="20" y="104" width="132" height="30" rx="5"/><text class="s m" x="86" y="123.2" text-anchor="middle">median</text>
<line class="ln" x1="86" y1="76" x2="86" y2="102" marker-end="url(#b0304f)"/>
<line class="ln" x1="86" y1="134" x2="86" y2="170" marker-end="url(#b0304f)"/>
<rect class="bxa" x="176" y="36" width="132" height="40" rx="5"/><text class="s" x="242" y="52.2" text-anchor="middle">scaler</text><text class="s" x="242" y="68.2" text-anchor="middle">fit_transform</text>
<line class="la" x1="308" y1="56" x2="330" y2="56" marker-end="url(#b0304d)"/>
<rect class="bx" x="176" y="104" width="132" height="30" rx="5"/><text class="s m" x="242" y="123.2" text-anchor="middle">mean, std</text>
<line class="ln" x1="242" y1="76" x2="242" y2="102" marker-end="url(#b0304f)"/>
<line class="ln" x1="242" y1="134" x2="242" y2="170" marker-end="url(#b0304f)"/>
<rect class="bxa" x="332" y="36" width="132" height="40" rx="5"/><text class="s" x="398" y="52.2" text-anchor="middle">model</text><text class="s" x="398" y="68.2" text-anchor="middle">fit</text>
<rect class="bx" x="332" y="104" width="132" height="30" rx="5"/><text class="s m" x="398" y="123.2" text-anchor="middle">weights</text>
<line class="ln" x1="398" y1="76" x2="398" y2="102" marker-end="url(#b0304f)"/>
<line class="ln" x1="398" y1="134" x2="398" y2="170" marker-end="url(#b0304f)"/>
<text class="s m" x="460" y="22" text-anchor="end">saved, then reused</text>
<rect class="bxo" x="20" y="172" width="132" height="40" rx="5"/><text class="s" x="86" y="188.2" text-anchor="middle">imputer</text><text class="s" x="86" y="204.2" text-anchor="middle">transform</text>
<line class="lo" x1="152" y1="192" x2="174" y2="192" marker-end="url(#b0304e)"/>
<rect class="bxo" x="176" y="172" width="132" height="40" rx="5"/><text class="s" x="242" y="188.2" text-anchor="middle">scaler</text><text class="s" x="242" y="204.2" text-anchor="middle">transform</text>
<line class="lo" x1="308" y1="192" x2="330" y2="192" marker-end="url(#b0304e)"/>
<rect class="bxo" x="332" y="172" width="132" height="40" rx="5"/><text class="s" x="398" y="188.2" text-anchor="middle">model</text><text class="s" x="398" y="204.2" text-anchor="middle">predict</text>
<text class="mono h ok" x="20" y="240">pipe.predict(X_test)</text>
</svg>
<figcaption>fit learns and stores each step's numbers once; predict reuses them unchanged.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 274" role="img" aria-label="Age and income go to the numeric branch, occupation goes to the categorical branch, and the outputs are joined into 2 plus k columns for the model. loan_amount is not named, so remainder drop removes it without a warning."><title>Age and income go to the numeric branch, occupation goes to the categorical branch, and the outputs are joined into 2 plus k columns for the model. loan_amount is not named, so remainder drop removes it without a warning.</title><desc>Named columns get their own branch and are joined; an unnamed column is dropped silently by default.</desc>
<defs><marker id="b0304g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0304h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0304i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">ColumnTransformer routes columns</text>
<rect class="bx" x="20" y="40" width="120" height="30" rx="5"/><text class="s" x="80" y="59.2" text-anchor="middle">age</text>
<rect class="bx" x="20" y="80" width="120" height="30" rx="5"/><text class="s" x="80" y="99.2" text-anchor="middle">income</text>
<rect class="bx" x="20" y="120" width="120" height="30" rx="5"/><text class="s" x="80" y="139.2" text-anchor="middle">occupation</text>
<rect class="bxw" x="20" y="160" width="120" height="30" rx="5"/><text class="s wa" x="80" y="179.2" text-anchor="middle">loan_amount</text>
<rect class="bxa" x="190" y="40" width="150" height="70" rx="5"/><text class="s" x="265" y="63.2" text-anchor="middle">num:</text><text class="s" x="265" y="79.2" text-anchor="middle">median imputer</text><text class="s" x="265" y="95.2" text-anchor="middle">→ scaler</text>
<rect class="bxa" x="190" y="122" width="150" height="46" rx="5"/><text class="s" x="265" y="141.2" text-anchor="middle">cat: most_frequent</text><text class="s" x="265" y="157.2" text-anchor="middle">→ one-hot</text>
<path class="la" d="M140,55 H160 V66 H188" marker-end="url(#b0304h)"/>
<path class="la" d="M140,95 H160 V84 H188" marker-end="url(#b0304h)"/>
<path class="la" d="M140,135 H188" marker-end="url(#b0304h)"/>
<path class="lw dash" d="M140,175 H170 V214" marker-end="url(#b0304i)"/>
<text class="s wa" x="180" y="212">remainder="drop":</text>
<text class="s wa" x="180" y="230">gone, no warning</text>
<rect class="bx" x="380" y="40" width="80" height="128" rx="5"/><text class="s" x="420" y="84.2" text-anchor="middle">concat</text><text class="s" x="420" y="100.2" text-anchor="middle"></text><text class="s" x="420" y="116.2" text-anchor="middle">2 + k</text><text class="s" x="420" y="132.2" text-anchor="middle">cols</text>
<line class="la" x1="340" y1="75" x2="378" y2="75" marker-end="url(#b0304h)"/>
<line class="la" x1="340" y1="145" x2="378" y2="145" marker-end="url(#b0304h)"/>
<line class="la" x1="420" y1="168" x2="420" y2="196" marker-end="url(#b0304h)"/>
<rect class="bxo" x="370" y="198" width="100" height="30" rx="5"/><text class="s" x="420" y="217.2" text-anchor="middle">model</text>
<text class="s m" x="20" y="262">k = number of occupation values</text>
</svg>
<figcaption>Named columns get their own branch and are joined; an unnamed column is dropped silently by default.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 476 252" role="img" aria-label="Left: FunctionTransformer with log1p learns nothing in fit and applies the same rule in transform. Right: PercentileClipper learns lower_bound_ and upper_bound_ from the training data in fit, then clips test data with them."><title>Left: FunctionTransformer with log1p learns nothing in fit and applies the same rule in transform. Right: PercentileClipper learns lower_bound_ and upper_bound_ from the training data in fit, then clips test data with them.</title><desc>If a step must remember numbers from training, it needs a class with fit; the learned numbers end in an underscore.</desc>
<defs><marker id="b0304j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0304k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono s ac" x="20" y="22">FunctionTransformer(np.log1p)</text>
<rect class="bx" x="20" y="34" width="200" height="30" rx="5"/><text class="s m" x="120" y="53.2" text-anchor="middle">fit: learns nothing</text>
<rect class="bxa" x="20" y="74" width="200" height="30" rx="5"/><text class="s" x="120" y="93.2" text-anchor="middle">transform: log1p(x)</text>
<text class="s ok" x="20" y="128">stateless: same rule</text>
<text class="s ok" x="20" y="146">for any data</text>
<text class="mono s ac" x="256" y="22">PercentileClipper</text>
<rect class="bxa" x="256" y="34" width="200" height="30" rx="5"/><text class="s" x="356" y="53.2" text-anchor="middle">fit(X_train)</text>
<line class="la" x1="356" y1="64" x2="356" y2="78" marker-end="url(#b0304k)"/>
<rect class="bx" x="256" y="80" width="200" height="44" rx="5"/><text class="s" x="356" y="98.2" text-anchor="middle">lower_bound_ = 1st pct</text><text class="s" x="356" y="114.2" text-anchor="middle">upper_bound_ = 99th</text>
<line class="la" x1="356" y1="124" x2="356" y2="138" marker-end="url(#b0304k)"/>
<rect class="bxa" x="256" y="140" width="200" height="30" rx="5"/><text class="s" x="356" y="159.2" text-anchor="middle">transform(X_test): clip</text>
<text class="s ok" x="256" y="194">stateful: bounds come</text>
<text class="s ok" x="256" y="212">from train only</text>
<text class="s m" x="256" y="240">trailing _ = learned</text>
<line class="gr" x1="238" y1="10" x2="238" y2="246"/>
</svg>
<figcaption>If a step must remember numbers from training, it needs a class with fit; the learned numbers end in an underscore.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 322" role="img" aria-label="Trap: the scaler is fit on all rows, so its mean and std include test rows. Fix: inside cross-validation, each fold fits the scaler on its train part only and only transforms the validation part."><title>Trap: the scaler is fit on all rows, so its mean and std include test rows. Fix: inside cross-validation, each fold fits the scaler on its train part only and only transforms the validation part.</title><desc>Fit on everything and the test rows shape the scaler; inside a pipeline each fold fits on its own train part.</desc>
<defs><marker id="b0304l" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0304m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Trap: fit on all X, then split</text>
<rect class="bx" x="20" y="36" width="352" height="30" rx="0"/>
<text class="s" x="196" y="56" text-anchor="middle">train 80%</text>
<rect class="bxw" x="372" y="36" width="88" height="30" rx="0"/>
<text class="s wa" x="416" y="56" text-anchor="middle">test 20%</text>
<path class="lw" d="M240,66 V86" marker-end="url(#b0304l)"/>
<path class="lw" d="M416,66 V80 H300 V86" marker-end="url(#b0304l)"/>
<rect class="bxw" x="180" y="88" width="140" height="30" rx="5"/><text class="s" x="250" y="107.2" text-anchor="middle">scaler mean, std</text>
<text class="s wa" x="330" y="108">holds test info</text>
<line class="gr" x1="20" y1="136" x2="460" y2="136"/>
<text class="h" x="20" y="160">Fix: cross_val_score(pipe, X, y, cv=5)</text>
<text class="s m" x="20" y="184">one fold:</text>
<rect class="bxo" x="20" y="194" width="352" height="30" rx="0"/>
<text class="s" x="196" y="214" text-anchor="middle">fold train part</text>
<rect class="bx" x="372" y="194" width="88" height="30" rx="0"/>
<text class="s" x="416" y="214" text-anchor="middle">val</text>
<path class="lo" d="M196,224 V254" marker-end="url(#b0304m)"/>
<rect class="bxo" x="126" y="256" width="140" height="30" rx="5"/><text class="s" x="196" y="275.2" text-anchor="middle">scaler.fit</text>
<path class="lo" d="M266,271 H416 V226" marker-end="url(#b0304m)"/>
<text class="s ok" x="290" y="264">transform only</text>
<text class="s m" x="20" y="312">repeated in each of 5 folds; val never fits</text>
</svg>
<figcaption>Fit on everything and the test rows shape the scaler; inside a pipeline each fold fits on its own train part.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 294" role="img" aria-label="Nested boxes: full_pipe holds prep, the ColumnTransformer, which holds num, a Pipeline, which holds imputer, which has the parameter strategy. The string prep__num__imputer__strategy walks down these names."><title>Nested boxes: full_pipe holds prep, the ColumnTransformer, which holds num, a Pipeline, which holds imputer, which has the parameter strategy. The string prep__num__imputer__strategy walks down these names.</title><desc>Each double underscore steps one box deeper, from the pipeline down to one parameter.</desc>
<text class="mono h ac" x="20" y="22">"prep__num__imputer__strategy"</text>
<rect class="bx" x="20" y="40" width="440" height="200" rx="6"/>
<text class="s" x="30" y="60">full_pipe: Pipeline</text>
<rect class="bxa" x="36" y="72" width="408" height="160" rx="6"/>
<text class="s" x="46" y="92">prep: ColumnTransformer</text>
<rect class="bxa" x="52" y="104" width="376" height="120" rx="6"/>
<text class="s" x="62" y="124">num: Pipeline</text>
<rect class="bxa" x="68" y="136" width="344" height="80" rx="6"/>
<text class="s" x="78" y="156">imputer: SimpleImputer</text>
<rect class="bxo" x="84" y="168" width="312" height="34" rx="5"/><text class="mono s" x="240" y="189.2" text-anchor="middle">strategy = "median"</text>
<text class="s m" x="20" y="262">each __ steps one level deeper by name</text>
<text class="mono s m" x="20" y="282">cat branch: prep__cat__encoder__drop</text>
</svg>
<figcaption>Each double underscore steps one box deeper, from the pipeline down to one parameter.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="One joblib file holds the imputer medians, scaler means and stds, encoder categories and model weights. Production loads it once and predicts with identical preprocessing, as long as versions match."><title>One joblib file holds the imputer medians, scaler means and stds, encoder categories and model weights. Production loads it once and predicts with identical preprocessing, as long as versions match.</title><desc>One saved file carries every learned number, so serving repeats training prep exactly.</desc>
<defs><marker id="b0304n" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono h ac" x="20" y="22">loan_approval_pipeline.joblib</text>
<rect class="bxa" x="20" y="34" width="250" height="180" rx="8"/>
<rect class="bx" x="32" y="46" width="226" height="32" rx="4"/>
<text class="s" x="42" y="67">imputer</text>
<text class="s m" x="248" y="67" text-anchor="end">medians</text>
<rect class="bx" x="32" y="86" width="226" height="32" rx="4"/>
<text class="s" x="42" y="107">scaler</text>
<text class="s m" x="248" y="107" text-anchor="end">means, stds</text>
<rect class="bx" x="32" y="126" width="226" height="32" rx="4"/>
<text class="s" x="42" y="147">encoder</text>
<text class="s m" x="248" y="147" text-anchor="end">categories</text>
<rect class="bx" x="32" y="166" width="226" height="32" rx="4"/>
<text class="s" x="42" y="187">model</text>
<text class="s m" x="248" y="187" text-anchor="end">weights</text>
<path class="la" d="M270,124 H300" marker-end="url(#b0304n)"/>
<rect class="bxo" x="302" y="100" width="158" height="48" rx="5"/><text class="s" x="381" y="120.2" text-anchor="middle">prod: load once</text><text class="s" x="381" y="136.2" text-anchor="middle">predict(new)</text>
<text class="s ok" x="302" y="180">same prep, byte</text>
<text class="s ok" x="302" y="198">for byte</text>
<text class="s wa" x="20" y="240">needs same Python, sklearn version</text>
<text class="s wa" x="20" y="258">and custom classes importable</text>
</svg>
<figcaption>One saved file carries every learned number, so serving repeats training prep exactly.</figcaption>
</figure>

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
