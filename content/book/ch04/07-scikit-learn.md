# Scikit-learn

*Deep Dive — The API That Won ML*

## Idea
Scikit-learn works because every estimator follows one contract: `fit`, `predict`, `transform`, and a trailing underscore for learned state. Pipelines and ColumnTransformer build on that contract and make leakage-free, deployable models.

## Picture
```mermaid
flowchart LR
    accTitle: Scikit-learn
    accDescr: Flowchart: Raw DataFrame; ColumnTransformer; Numeric track: impute, scale; Categorical track: impute, one-hot; Model; Pipeline: one object; ...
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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Price against square feet. Three training houses at 1200, 2400 and 3600 square feet sell for 180k, 360k and 540k dollars. fit finds the line with slope 150 dollars per square foot. predict reads the new 1800 square foot house off the line at 270k dollars."><title>Price against square feet. Three training houses at 1200, 2400 and 3600 square feet sell for 180k, 360k and 540k dollars. fit finds the line with slope 150 dollars per square foot. predict reads the new 1800 square foot house off the line at 270k dollars.</title><desc>fit learns the line through the three houses; predict reads the new 1,800 sq ft house off that line at $270k.</desc>
<defs><marker id="b0407a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,40 V210 H450"/>
<text class="s m" x="60" y="30" text-anchor="middle">price</text>
<text class="s m" x="450" y="244" text-anchor="end">sq ft</text>
<path class="la" d="M60,210 L440,50"/>
<path class="ln dash" d="M231,138 V210 M231,138 H60"/>
<circle class="fa" cx="174" cy="162" r="5"/><circle class="fa" cx="288" cy="114" r="5"/><circle class="fa" cx="402" cy="66" r="5"/>
<circle class="fo" cx="231" cy="138" r="7"/>
<text class="s m" x="54" y="166" text-anchor="end">180k</text>
<text class="s ok" x="54" y="142" text-anchor="end">270k</text>
<text class="s m" x="54" y="118" text-anchor="end">360k</text>
<text class="s m" x="54" y="70" text-anchor="end">540k</text>
<text class="s m" x="174" y="226" text-anchor="middle">1200</text>
<text class="s ok" x="231" y="226" text-anchor="middle">1800</text>
<text class="s m" x="288" y="226" text-anchor="middle">2400</text>
<text class="s m" x="402" y="226" text-anchor="middle">3600</text>
<text class="s ac" x="330" y="150">fit: coef_ = 150</text>
<text class="s ac" x="330" y="168">($ per sq ft)</text>
<text class="s ok" x="150" y="100" text-anchor="middle">predict(1800)</text>
<path class="lo" d="M168,106 L222,131" marker-end="url(#b0407a)"/>
<text class="s" x="20" y="262">Dots: training houses. Ringed dot: new house.</text>
</svg>
<figcaption>fit learns the line through the three houses; predict reads the new 1,800 sq ft house off that line at $270k.</figcaption>
</figure>

Third verb: `transform`. This belongs to **transformers**—objects that reshape data, not make predictions. `StandardScaler` is transformer. It learns mean and standard deviation during `fit`, then uses those numbers to center and scale data during `transform`.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train)             # learns mean=2400, std=980
X_scaled = scaler.transform(X_train)  # centers and scales
```

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="StandardScaler. fit reads 1200, 2400 and 3600 and stores mean 2400 and std about 980. transform maps each value with z equals x minus 2400 over 980, giving minus 1.22, 0 and 1.22."><title>StandardScaler. fit reads 1200, 2400 and 3600 and stores mean 2400 and std about 980. transform maps each value with z equals x minus 2400 over 980, giving minus 1.22, 0 and 1.22.</title><desc>fit only measures the data; transform then uses the stored mean and std to center and scale each value.</desc>
<defs><marker id="b0407b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">fit learns, transform applies</text>
<text class="s ac" x="20" y="44">fit stores: mean_ = 2400, scale_ ≈ 980</text>
<text class="s m" x="20" y="74">sq ft</text>
<path class="ln" d="M60,80 H440"/>
<circle class="fa" cx="160" cy="80" r="5"/><circle class="fa" cx="280" cy="80" r="5"/><circle class="fa" cx="400" cy="80" r="5"/>
<text class="s" x="160" y="68" text-anchor="middle">1200</text><text class="s" x="280" y="68" text-anchor="middle">2400</text><text class="s" x="400" y="68" text-anchor="middle">3600</text>
<path class="ln" d="M280,88 V96 H378 V88"/>
<text class="s m" x="329" y="112" text-anchor="middle">std 980</text>
<path class="la" d="M156,88 L121,171" marker-end="url(#b0407b)"/>
<path class="la" d="M276,88 L242,171" marker-end="url(#b0407b)"/>
<path class="la" d="M396,88 L364,171" marker-end="url(#b0407b)"/>
<text class="s m" x="20" y="184">z</text>
<path class="ln" d="M60,180 H440"/>
<circle class="fo" cx="118" cy="180" r="5"/><circle class="fo" cx="240" cy="180" r="5"/><circle class="fo" cx="362" cy="180" r="5"/>
<text class="s ok" x="118" y="200" text-anchor="middle">−1.22</text><text class="s ok" x="240" y="200" text-anchor="middle">0</text><text class="s ok" x="362" y="200" text-anchor="middle">1.22</text>
<text class="s" x="20" y="238">transform: z = (x − 2400) / 980</text>
</svg>
<figcaption>fit only measures the data; transform then uses the stored mean and std to center and scale each value.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="clone copies the fitted forest's hyperparameter n_estimators equals 100, which has no underscore, and drops the learned attributes feature_importances_ and estimators_, which end with an underscore."><title>clone copies the fitted forest's hyperparameter n_estimators equals 100, which has no underscore, and drops the learned attributes feature_importances_ and estimators_, which end with an underscore.</title><desc>clone keeps what you set and throws away what was learned, so every grid-search trial starts from a clean estimator.</desc>
<defs><marker id="b0407c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="24" text-anchor="middle">original (fitted)</text>
<text class="h" x="360" y="24" text-anchor="middle">fresh (unfitted)</text>
<rect class="bx" x="20" y="36" width="200" height="124" rx="5"/>
<rect class="bx" x="260" y="36" width="200" height="124" rx="5"/>
<text class="s m" x="30" y="56">hyperparameters</text>
<text class="s mono" x="30" y="78">n_estimators=100</text>
<text class="s m" x="30" y="108">learned state</text>
<text class="s mono" x="30" y="130">feature_importances_</text>
<text class="s mono" x="30" y="150">estimators_</text>
<path class="la" d="M222,90 H256" marker-end="url(#b0407c)"/>
<text class="s ac" x="239" y="82" text-anchor="middle">clone</text>
<text class="s m" x="270" y="56">hyperparameters</text>
<text class="s mono ok" x="270" y="78">n_estimators=100</text>
<text class="s m" x="270" y="108">learned state</text>
<text class="s mono m" x="270" y="130">feature_importances_</text>
<text class="s mono m" x="270" y="150">estimators_</text>
<path class="lw" d="M268,126 H416 M268,146 H351"/>
<text class="s ok" x="20" y="188">No underscore: copied. Trailing _: dropped.</text>
<text class="s m" x="20" y="210">GridSearchCV: clone, set_params(), then fit.</text>
</svg>
<figcaption>clone keeps what you set and throws away what was learned, so every grid-search trial starts from a clean estimator.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Pipeline fit runs fit_transform on scaler and poly, then fit on the model. Pipeline predict runs transform on scaler and poly using the learned state, then predict on the model."><title>Pipeline fit runs fit_transform on scaler and poly, then fit on the model. Pipeline predict runs transform on scaler and poly using the learned state, then predict on the model.</title><desc>On fit every transformer learns and passes data on; on predict they only apply what they learned, and the model predicts.</desc>
<defs><marker id="b0407d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0407e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0407f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">pipe.fit(X_train, y_train)</text>
<rect class="bxa" x="40" y="34" width="112" height="48" rx="5"/><text x="96" y="54" text-anchor="middle">scaler</text><text class="s" x="96" y="72" text-anchor="middle">fit_transform</text>
<rect class="bxa" x="170" y="34" width="112" height="48" rx="5"/><text x="226" y="54" text-anchor="middle">poly</text><text class="s" x="226" y="72" text-anchor="middle">fit_transform</text>
<rect class="bxa" x="300" y="34" width="112" height="48" rx="5"/><text x="356" y="54" text-anchor="middle">model</text><text class="s" x="356" y="72" text-anchor="middle">fit</text>
<path class="la" d="M152,58 H168" marker-end="url(#b0407d)"/>
<path class="la" d="M282,58 H298" marker-end="url(#b0407d)"/>
<path class="ln dash" d="M96,82 V148" marker-end="url(#b0407e)"/>
<path class="ln dash" d="M226,82 V148" marker-end="url(#b0407e)"/>
<path class="ln dash" d="M356,82 V148" marker-end="url(#b0407e)"/>
<text class="s m" x="104" y="120">learned state</text>
<rect class="bxo" x="40" y="150" width="112" height="48" rx="5"/><text x="96" y="170" text-anchor="middle">scaler</text><text class="s" x="96" y="188" text-anchor="middle">transform</text>
<rect class="bxo" x="170" y="150" width="112" height="48" rx="5"/><text x="226" y="170" text-anchor="middle">poly</text><text class="s" x="226" y="188" text-anchor="middle">transform</text>
<rect class="bxo" x="300" y="150" width="112" height="48" rx="5"/><text x="356" y="170" text-anchor="middle">model</text><text class="s" x="356" y="188" text-anchor="middle">predict</text>
<path class="lo" d="M152,174 H168" marker-end="url(#b0407f)"/>
<path class="lo" d="M282,174 H298" marker-end="url(#b0407f)"/>
<path class="lo" d="M412,174 H438" marker-end="url(#b0407f)"/>
<text x="452" y="179" text-anchor="middle">ŷ</text>
<text class="h" x="20" y="228">pipe.predict(X_new)</text>
<text class="s ok" x="20" y="250">No step refits on new data.</text>
</svg>
<figcaption>On fit every transformer learns and passes data on; on predict they only apply what they learned, and the model predicts.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="ColumnTransformer sends sqft and bedrooms down a numeric track (median impute, StandardScaler) and neighborhood and condition down a categorical track (most frequent impute, OneHotEncoder). The outputs join into 2 scaled columns plus 3 plus 3 one-hot columns, 8 in all, which feed the model."><title>ColumnTransformer sends sqft and bedrooms down a numeric track (median impute, StandardScaler) and neighborhood and condition down a categorical track (most frequent impute, OneHotEncoder). The outputs join into 2 scaled columns plus 3 plus 3 one-hot columns, 8 in all, which feed the model.</title><desc>Two parallel tracks clean their own columns, then the results are glued side by side into one 8-column matrix for the model.</desc>
<defs><marker id="b0407g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="40" y="22">input DataFrame: 4 columns</text>
<rect class="bxa" x="40" y="30" width="100" height="28"/><text class="s" x="90" y="49" text-anchor="middle">sqft</text>
<rect class="bxa" x="140" y="30" width="100" height="28"/><text class="s" x="190" y="49" text-anchor="middle">bedrooms</text>
<rect class="bx" x="250" y="30" width="110" height="28"/><text class="s" x="305" y="49" text-anchor="middle">neighborhood</text>
<rect class="bx" x="360" y="30" width="100" height="28"/><text class="s" x="410" y="49" text-anchor="middle">condition</text>
<path class="ln" d="M140,58 V88" marker-end="url(#b0407g)"/>
<path class="ln" d="M355,58 V88" marker-end="url(#b0407g)"/>
<rect class="bxa" x="40" y="90" width="200" height="30" rx="4"/><text class="s" x="140" y="110" text-anchor="middle">impute: median</text>
<rect class="bxa" x="40" y="136" width="200" height="30" rx="4"/><text class="s" x="140" y="156" text-anchor="middle">StandardScaler</text>
<rect class="bx" x="250" y="90" width="210" height="30" rx="4"/><text class="s" x="355" y="110" text-anchor="middle">impute: most_frequent</text>
<rect class="bx" x="250" y="136" width="210" height="30" rx="4"/><text class="s" x="355" y="156" text-anchor="middle">OneHotEncoder</text>
<path class="ln" d="M140,120 V134" marker-end="url(#b0407g)"/>
<path class="ln" d="M355,120 V134" marker-end="url(#b0407g)"/>
<path class="ln" d="M140,166 L148,194" marker-end="url(#b0407g)"/>
<path class="ln" d="M355,166 L285,194" marker-end="url(#b0407g)"/>
<rect class="bxa" x="120" y="196" width="30" height="28"/><text class="s" x="135" y="215" text-anchor="middle">z</text>
<rect class="bxa" x="150" y="196" width="30" height="28"/><text class="s" x="165" y="215" text-anchor="middle">z</text>
<rect class="bx" x="180" y="196" width="30" height="28"/><text class="s" x="195" y="215" text-anchor="middle">d</text>
<rect class="bx" x="210" y="196" width="30" height="28"/><text class="s" x="225" y="215" text-anchor="middle">s</text>
<rect class="bx" x="240" y="196" width="30" height="28"/><text class="s" x="255" y="215" text-anchor="middle">r</text>
<rect class="bx" x="270" y="196" width="30" height="28"/><text class="s" x="285" y="215" text-anchor="middle">g</text>
<rect class="bx" x="300" y="196" width="30" height="28"/><text class="s" x="315" y="215" text-anchor="middle">f</text>
<rect class="bx" x="330" y="196" width="30" height="28"/><text class="s" x="345" y="215" text-anchor="middle">p</text>
<text class="s ok" x="372" y="215">8 columns</text>
<path class="ln" d="M240,224 V258" marker-end="url(#b0407g)"/>
<rect class="bxo" x="140" y="260" width="200" height="30" rx="4"/><text class="s" x="240" y="280" text-anchor="middle">RandomForestRegressor</text>
<text class="s m" x="20" y="314">one-hot: d s r = neighborhood, g f p = condition</text>
</svg>
<figcaption>Two parallel tracks clean their own columns, then the results are glued side by side into one 8-column matrix for the model.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 254" role="img" aria-label="Leaky way: the scaler is fit on all rows, including the test rows, before the split. Pipeline in cross-validation: in each fold the fresh clone fits only on the training folds, then transforms and predicts on the validation fold."><title>Leaky way: the scaler is fit on all rows, including the test rows, before the split. Pipeline in cross-validation: in each fold the fresh clone fits only on the training folds, then transforms and predicts on the validation fold.</title><desc>Fitting the scaler before the split lets test rows shape the features; a pipeline inside CV fits only on each fold's training part.</desc>
<text class="h wa" x="20" y="22">Leaky: fit scaler, then split</text>
<text class="s wa" x="240" y="42" text-anchor="middle">mean and std from ALL rows</text>
<path class="lw" d="M40,58 V50 H440 V58"/>
<rect class="bx" x="40" y="60" width="80" height="28"/><text class="s" x="80" y="79" text-anchor="middle">train</text>
<rect class="bx" x="120" y="60" width="80" height="28"/><text class="s" x="160" y="79" text-anchor="middle">train</text>
<rect class="bx" x="200" y="60" width="80" height="28"/><text class="s" x="240" y="79" text-anchor="middle">train</text>
<rect class="bx" x="280" y="60" width="80" height="28"/><text class="s" x="320" y="79" text-anchor="middle">train</text>
<rect class="bxw" x="360" y="60" width="80" height="28"/><text class="s" x="400" y="79" text-anchor="middle">test</text>
<text class="s wa" x="40" y="108">test stats leak into training: scores lie</text>
<line class="gr" x1="20" y1="122" x2="460" y2="122"/>
<text class="h ok" x="20" y="146">Pipeline in cross_val_score</text>
<text class="s ok" x="120" y="164" text-anchor="middle">fit</text>
<text class="s ok" x="360" y="164" text-anchor="middle">fit</text>
<path class="lo" d="M40,178 V170 H200 V178 M280,178 V170 H440 V178"/>
<rect class="bx" x="40" y="180" width="80" height="28"/><text class="s" x="80" y="199" text-anchor="middle">train</text>
<rect class="bx" x="120" y="180" width="80" height="28"/><text class="s" x="160" y="199" text-anchor="middle">train</text>
<rect class="bxo" x="200" y="180" width="80" height="28"/><text class="s" x="240" y="199" text-anchor="middle">val</text>
<rect class="bx" x="280" y="180" width="80" height="28"/><text class="s" x="320" y="199" text-anchor="middle">train</text>
<rect class="bx" x="360" y="180" width="80" height="28"/><text class="s" x="400" y="199" text-anchor="middle">train</text>
<text class="s ok" x="240" y="226" text-anchor="middle">transform, predict</text>
<text class="s m" x="20" y="248">Repeated on a fresh clone for each of the 5 folds.</text>
</svg>
<figcaption>Fitting the scaler before the split lets test rows shape the features; a pipeline inside CV fits only on each fold's training part.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="GridSearchCV loop. For each of the 3 times 3 times 2 equals 18 combinations it clones the pipeline, calls set_params, runs 5-fold cross-validation and records the mean score. The best combination goes to best_params_, the pipeline is refit on all training data, and becomes best_estimator_."><title>GridSearchCV loop. For each of the 3 times 3 times 2 equals 18 combinations it clones the pipeline, calls set_params, runs 5-fold cross-validation and records the mean score. The best combination goes to best_params_, the pipeline is refit on all training data, and becomes best_estimator_.</title><desc>Grid search is a loop of clone, set_params and cross-validation; only the winning settings are refit on all the training data.</desc>
<defs><marker id="b0407h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0407i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0407j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">param_grid: 3 × 3 × 2 = 18 combos</text>
<rect class="bx dash" x="20" y="36" width="440" height="110" rx="8"/>
<text class="s m" x="30" y="54">for each combo:</text>
<rect class="bxa" x="30" y="66" width="92" height="36" rx="4"/><text class="s" x="76" y="89" text-anchor="middle">clone(pipe)</text>
<rect class="bxa" x="140" y="66" width="92" height="36" rx="4"/><text class="s" x="186" y="89" text-anchor="middle">set_params</text>
<rect class="bxa" x="250" y="66" width="92" height="36" rx="4"/><text class="s" x="296" y="89" text-anchor="middle">5-fold CV</text>
<rect class="bxa" x="360" y="66" width="92" height="36" rx="4"/><text class="s" x="406" y="89" text-anchor="middle">mean score</text>
<path class="la" d="M122,84 H138" marker-end="url(#b0407h)"/>
<path class="la" d="M232,84 H248" marker-end="url(#b0407h)"/>
<path class="la" d="M342,84 H358" marker-end="url(#b0407h)"/>
<path class="ln dash" d="M406,102 V120 H76 V104" marker-end="url(#b0407i)"/>
<text class="s m" x="241" y="132" text-anchor="middle">next combo, 18 times</text>
<path class="ln" d="M240,146 V160" marker-end="url(#b0407i)"/>
<rect class="bxo" x="150" y="162" width="180" height="30" rx="4"/><text class="s" x="240" y="182" text-anchor="middle">best_params_</text>
<path class="lo" d="M240,192 V206" marker-end="url(#b0407j)"/>
<rect class="bxo" x="150" y="208" width="180" height="30" rx="4"/><text class="s" x="240" y="228" text-anchor="middle">refit on all X_train</text>
<path class="lo" d="M240,238 V252" marker-end="url(#b0407j)"/>
<rect class="bxo" x="150" y="254" width="180" height="30" rx="4"/><text class="s" x="240" y="274" text-anchor="middle">best_estimator_</text>
<text class="s m" x="344" y="228">18 × 5 = 90 fits</text>
<text class="s m" x="344" y="246">+ 1 refit</text>
</svg>
<figcaption>Grid search is a loop of clone, set_params and cross-validation; only the winning settings are refit on all the training data.</figcaption>
</figure>

Notice parameter naming: `model__n_estimators` means "go into step named 'model', then set its `n_estimators` parameter." Double underscore is path separator. For nested pipelines inside `ColumnTransformer`, path gets deeper: `prep__num__simpleimputer__strategy` navigates into preprocessor, then numeric sub-pipeline, then `SimpleImputer` step.

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="The pipeline as a tree. prep holds num and cat; num holds simpleimputer and standardscaler; simpleimputer has the parameter strategy. The highlighted path prep, num, simpleimputer, strategy is written prep__num__simpleimputer__strategy. The path model, n_estimators is written model__n_estimators."><title>The pipeline as a tree. prep holds num and cat; num holds simpleimputer and standardscaler; simpleimputer has the parameter strategy. The highlighted path prep, num, simpleimputer, strategy is written prep__num__simpleimputer__strategy. The path model, n_estimators is written model__n_estimators.</title><desc>Each double underscore steps one level down the tree of steps until it reaches the parameter to set.</desc>
<path class="la" d="M32,45 V66 H50"/>
<path class="la" d="M62,77 V98 H80"/>
<path class="la" d="M92,109 V130 H110"/>
<path class="la" d="M122,141 V162 H140"/>
<path class="ln" d="M92,109 V194 H110"/>
<path class="ln" d="M62,77 V226 H80"/>
<path class="lo" d="M32,45 V258 H50"/>
<path class="lo" d="M62,269 V290 H80"/>
<rect class="bx" x="20" y="23" width="40.8" height="22" rx="4"/><text class="s mono" x="26" y="38">pipe</text>
<text class="s m" x="68.8" y="38">Pipeline</text>
<rect class="bxa" x="50" y="55" width="40.8" height="22" rx="4"/><text class="s mono" x="56" y="70">prep</text>
<text class="s m" x="98.8" y="70">ColumnTransformer</text>
<rect class="bxa" x="80" y="87" width="33.6" height="22" rx="4"/><text class="s mono" x="86" y="102">num</text>
<text class="s m" x="121.6" y="102">make_pipeline</text>
<rect class="bxa" x="110" y="119" width="105.6" height="22" rx="4"/><text class="s mono" x="116" y="134">simpleimputer</text>
<rect class="bxa" x="140" y="151" width="69.6" height="22" rx="4"/><text class="s mono" x="146" y="166">strategy</text>
<text class="s m" x="217.6" y="166">= 'median'</text>
<rect class="bx" x="110" y="183" width="112.8" height="22" rx="4"/><text class="s mono" x="116" y="198">standardscaler</text>
<rect class="bx" x="80" y="215" width="33.6" height="22" rx="4"/><text class="s mono" x="86" y="230">cat</text>
<rect class="bxo" x="50" y="247" width="48.0" height="22" rx="4"/><text class="s mono" x="56" y="262">model</text>
<text class="s m" x="106.0" y="262">RandomForestRegressor</text>
<rect class="bxo" x="80" y="279" width="98.4" height="22" rx="4"/><text class="s mono" x="86" y="294">n_estimators</text>
<text class="s m" x="186.4" y="294">= 100</text>
<line class="gr" x1="20" y1="314" x2="460" y2="314"/>
<text class="s mono ac" x="20" y="336">prep__num__simpleimputer__strategy</text>
<text class="s mono ok" x="20" y="358">model__n_estimators</text>
<text class="s m" x="460" y="358" text-anchor="end">__ = one level down</text>
</svg>
<figcaption>Each double underscore steps one level down the tree of steps until it reaches the parameter to set.</figcaption>
</figure>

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
