# The scikit-learn estimator API

scikit-learn ships hundreds of models, preprocessors, reducers and selectors, and they all speak one
interface. That interface is the reason a scaler, a random forest and a grid search can be plugged into
each other without anyone writing glue code. This note covers the verbs (`fit`, `predict`, `transform`),
the two kinds of state (constructor parameters vs learned attributes), the underscore convention, the
composition model ("LEGO"), and the duck typing that holds it all together.

Primary sources: the scikit-learn API design paper (Buitinck et al., 2013, `arXiv:1309.0238`), the
developer guide ("Developing scikit-learn estimators"), the glossary, and the library's own
`sklearn/base.py`.

## The three verbs

Every estimator is an object with methods. Three of them carry almost all of the meaning:

| Verb | Signature | In | Out | Meaning |
|---|---|---|---|---|
| `fit` | `fit(X, y=None)` | training data | `self` | learn from data, store what you learned |
| `predict` | `predict(X)` | new rows | `y` | apply what you learned to new rows |
| `transform` | `transform(X)` | rows | `X'` | change the representation of the same rows |

`X` is a 2-D array-like of shape `(n_samples, n_features)`; `y` is 1-D for most tasks (2-D for
multi-output). The exact container is flexible: NumPy arrays, SciPy sparse matrices, pandas
DataFrames, and Python lists of lists all work, because every estimator validates and converts at the
start of `fit` and `transform`.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three verbs on one object. fit takes X and y and returns the fitted estimator. predict takes new X and returns predictions. transform takes X and returns a new representation with the same number of rows.">
<defs><marker id="t120r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One object, three verbs</text>
<text class="s m" x="20" y="42">input</text>
<text class="s m" x="160" y="42">method</text>
<text class="s m" x="280" y="42">returns</text>
<rect class="bx" x="20" y="50" width="110" height="34" rx="5"/>
<text class="mono" x="75" y="72" text-anchor="middle">X, y</text>
<rect class="bxa" x="160" y="50" width="90" height="34" rx="5"/>
<text class="mono" x="205" y="72" text-anchor="middle">fit</text>
<path class="la" d="M130,67 H158" marker-end="url(#t120r1a)"/>
<path class="la" d="M250,67 H278" marker-end="url(#t120r1a)"/>
<rect class="bxo" x="280" y="50" width="160" height="34" rx="5"/>
<text class="mono" x="360" y="72" text-anchor="middle">self (fitted)</text>
<rect class="bx" x="20" y="108" width="110" height="34" rx="5"/>
<text class="mono" x="75" y="130" text-anchor="middle">X_new</text>
<rect class="bxa" x="160" y="108" width="90" height="34" rx="5"/>
<text class="mono" x="205" y="130" text-anchor="middle">predict</text>
<path class="la" d="M130,125 H158" marker-end="url(#t120r1a)"/>
<path class="la" d="M250,125 H278" marker-end="url(#t120r1a)"/>
<rect class="bxo" x="280" y="108" width="160" height="34" rx="5"/>
<text class="mono" x="360" y="130" text-anchor="middle">y_pred (m,)</text>
<rect class="bx" x="20" y="166" width="110" height="34" rx="5"/>
<text class="mono" x="75" y="188" text-anchor="middle">X</text>
<rect class="bxa" x="160" y="166" width="90" height="34" rx="5"/>
<text class="mono" x="205" y="188" text-anchor="middle">transform</text>
<path class="la" d="M130,183 H158" marker-end="url(#t120r1a)"/>
<path class="la" d="M250,183 H278" marker-end="url(#t120r1a)"/>
<rect class="bxo" x="280" y="166" width="160" height="34" rx="5"/>
<text class="mono" x="360" y="188" text-anchor="middle">X' (n, p')</text>
<text class="s m" x="20" y="226">fit learns and stores state on the object.</text>
<text class="s m" x="20" y="243">predict and transform only read that state.</text>
</svg>
<figcaption>fit changes the object; predict and transform leave it alone. transform keeps the row count and the row order.</figcaption>
</figure>

## Fit: the estimator learns

`fit` is where all learning happens. It reads the training data, estimates whatever the model needs
(coefficients, means, tree splits, vocabularies), and writes the results onto `self`. Its return value
is `self`, which is what makes chaining work:

```python
est.fit(X_train, y_train).predict(X_test)
```

Two rules matter:

- **All learning happens in `fit`.** Nothing is estimated in `__init__` and nothing is re-estimated in
  `predict`. This is what lets you build an object, clone it, and fit the same configuration on many
  datasets.
- **`y` is optional.** Unsupervised models and transformers ignore it or do not ask for it. Supervised
  models require it. A transformer's `fit(X, y)` may still accept `y` for models that use it
  (for example `SelectKBest`).

## Predict: inference on new data

`predict(X)` takes rows it has never seen and returns one output per row, in the same order. It must
not change the estimator. Classifiers add `predict_proba`, `decision_function` and `predict_log_proba`;
regressors may add `predict` only. Anything with a `predict` is a *predictor* in scikit-learn's
vocabulary.

Calling `predict` before `fit` raises `NotFittedError`, a subclass of `ValueError` and
`AttributeError`. That error is produced by `check_is_fitted`, which simply looks for attributes set
during `fit` (see the underscore convention below).

## Transform: changing the representation

`transform(X)` maps rows into a new space: scaled, one-hot encoded, PCA-rotated, vectorized, selected.
Two invariants make it composable:

- **The number of rows never changes.** `n_samples` in equals `n_samples` out. Only the number of
  columns may change. This is what allows a transformer's output to be fed to a model that expects
  the same rows as `y`.
- **Row order is preserved.** Row `i` out still corresponds to row `i` in, so the result can be joined
  back to the original frame or compared to the labels.

`fit_transform(X, y)` is the combined operation. It exists because many transformers can compute and
apply in one pass (vectorizers, for example), which is faster than `fit(X).transform(X)`. Use it on
training data only; on test data call `transform`.

Transformers with an `inverse_transform` can go back to the original space (scalers, PCA), when the
mapping is not lossy.

## Learned attributes and the underscore convention

scikit-learn separates the two kinds of state by name:

- **Constructor parameters** have no underscore: `C`, `n_estimators`, `alpha`. They are inputs and
  never change during `fit`.
- **Learned attributes** end with a single trailing underscore: `coef_`, `intercept_`, `mean_`,
  `classes_`, `components_`, `n_features_in_`. They exist only after `fit`.
- **Private helpers** start with an underscore: `_parameter_constraints`, `_estimator_type` (older
  versions). Not part of the public contract.

This is not cosmetic. `check_is_fitted(est)` decides whether an estimator has been fitted by scanning
for public attributes that end in `_`. `repr(est)` prints only constructor parameters, so a fitted and
an unfitted estimator have the same repr. An estimator can override the check by defining
`__sklearn_is_fitted__`.

Two learned attributes are now universal:

- `n_features_in_`: the number of columns seen during `fit` (SLEP010, since 0.24). It turns a silent
  shape mismatch at predict time into a clear error.
- `feature_names_in_`: the column names, present only when `X` had string column names
  (SLEP007, since 1.0).

## Constructor parameters

The developer guide is strict about `__init__`:

1. Every parameter is a keyword argument with a default.
2. Store it on `self` under **exactly the same name**, unchanged.
3. Do no validation, no conversion, no computation, no fitting there.

```python
class MyModel(BaseEstimator):
    def __init__(self, alpha=1.0):
        self.alpha = alpha          # store as given, nothing else

    def fit(self, X, y):
        self._check_params()        # validation belongs here
        ...
        return self
```

The reason is tooling. `BaseEstimator.get_params()` reads the `__init__` signature and returns each
argument from the attribute of the same name. `set_params(**params)` writes them back. `clone(est)`
does this:

```python
params = est.get_params(deep=False)
new = type(est)(**copy.deepcopy(params))
# then asserts every new param is the very same object (is) as the old one
```

That identity check is why a constructor must not copy or modify its arguments: if
`__init__` does `self.alpha = float(alpha)`, `clone` raises `RuntimeError` because the new object's
parameter is a different object. It is also why defaults should be immutable (never `[]` or `{}`).

`set_params` understands nesting: `pipe.set_params(logisticregression__C=0.1)` reaches into a
pipeline step. Both `get_params` and `set_params` return values, and `set_params` returns `self`.

Because parameters are plain attributes, `repr(est)` is a free, faithful reconstruction of the object,
and `GridSearchCV` can enumerate a parameter grid without knowing anything about the model.

## The LEGO principle

Estimators are bricks: small, independent, with a fixed stud shape (the three verbs). Everything else
is built by composition:

- **`Pipeline`**: chains transformers and a final estimator. `fit` fits each step in order, passing the
  transformed output along. `predict`/`transform` call each step's corresponding method in order.
  A pipeline *exposes only the methods of its last step*: `predict` exists only if the last step can
  predict.
- **`ColumnTransformer`**: sends different columns to different transformers and concatenates the
  results. Its `fit` fits each transformer on its own subset.
- **`FeatureUnion`**: runs transformers in parallel on the same input and concatenates outputs.
- **`TransformedTargetRegressor`**: transforms `y` around any regressor.
- **Ensembles and wrappers**: `VotingClassifier`, `StackingClassifier`, `OneVsRestClassifier`,
  `GridSearchCV`, `BaggingClassifier` all take estimators as arguments.
- **`make_pipeline`** names each step by the lowercased class name, which is where the nested
  `step__param` syntax comes from.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A pipeline with three steps. In fit, every step learns and passes transformed data on. In predict, every step reuses what it learned; only the last step predicts.">
<defs><marker id="t120r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same pipeline, two modes</text>
<text class="mono" x="8" y="72">X, y</text>
<rect class="bxa" x="70" y="50" width="100" height="44" rx="5"/>
<text class="mono" x="120" y="69" text-anchor="middle">scale</text>
<text class="s m" x="120" y="85" text-anchor="middle">fit_transform</text>
<rect class="bxa" x="190" y="50" width="100" height="44" rx="5"/>
<text class="mono" x="240" y="69" text-anchor="middle">pca</text>
<text class="s m" x="240" y="85" text-anchor="middle">fit_transform</text>
<rect class="bxa" x="310" y="50" width="100" height="44" rx="5"/>
<text class="mono" x="360" y="69" text-anchor="middle">clf</text>
<text class="s m" x="360" y="85" text-anchor="middle">fit</text>
<path class="la" d="M44,67 H68" marker-end="url(#t120r3a)"/>
<path class="la" d="M170,72 H188" marker-end="url(#t120r3a)"/>
<path class="la" d="M290,72 H308" marker-end="url(#t120r3a)"/>
<path class="la" d="M410,72 H424" marker-end="url(#t120r3a)"/>
<text class="s m" x="430" y="77">self</text>
<text class="mono" x="8" y="154">X_new</text>
<rect class="bxa" x="70" y="132" width="100" height="44" rx="5"/>
<text class="mono" x="120" y="151" text-anchor="middle">scale</text>
<text class="s m" x="120" y="167" text-anchor="middle">transform</text>
<rect class="bxa" x="190" y="132" width="100" height="44" rx="5"/>
<text class="mono" x="240" y="151" text-anchor="middle">pca</text>
<text class="s m" x="240" y="167" text-anchor="middle">transform</text>
<rect class="bxa" x="310" y="132" width="100" height="44" rx="5"/>
<text class="mono" x="360" y="151" text-anchor="middle">clf</text>
<text class="s m" x="360" y="167" text-anchor="middle">predict</text>
<path class="la" d="M50,149 H68" marker-end="url(#t120r3a)"/>
<path class="la" d="M170,154 H188" marker-end="url(#t120r3a)"/>
<path class="la" d="M290,154 H308" marker-end="url(#t120r3a)"/>
<path class="la" d="M410,154 H424" marker-end="url(#t120r3a)"/>
<text class="s ok" x="430" y="159">y_hat</text>
<text class="s m" x="20" y="205">fit: each step learns, then hands its output to the next.</text>
<text class="s m" x="20" y="223">predict: each step reuses its learned state; only clf predicts.</text>
</svg>
<figcaption>A pipeline is itself an estimator: it has fit and predict because its last step does.</figcaption>
</figure>

## Duck typing in scikit-learn

scikit-learn does not require a common base class. The API paper (§3.4) describes the design as
interface-based: code should care that an object *has* `fit`, `predict` or `transform`, not that it
*is* a `BaseEstimator`. In practice:

- Functions check for the methods they need (`hasattr(est, "predict")`) or for tags, rather than
  `isinstance(est, ClassifierMixin)`.
- `is_classifier(est)` is a tag query, roughly
  `get_tags(est).estimator_type == "classifier"`, not an inheritance test.
- `BaseEstimator`, `ClassifierMixin`, `RegressorMixin`, `TransformerMixin` are conveniences: they add
  `get_params`/`set_params`/`repr`, `score`, `fit_transform` and `set_output`. A plain class with the
  right methods works in a pipeline.
- `check_estimator(est)` runs the full contract test suite against your class: it is the practical
  definition of "is an estimator".

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Three different objects, a sklearn classifier, a plain custom estimator and a pipeline, all feed cross_val_score, because it only calls fit, predict, get_params and clone.">
<defs><marker id="t120r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The interface is the type</text>
<rect class="bx" x="16" y="44" width="150" height="32" rx="5"/>
<text class="s mono" x="91" y="64" text-anchor="middle">LogisticRegression</text>
<rect class="bx" x="16" y="88" width="150" height="32" rx="5"/>
<text class="s mono" x="91" y="108" text-anchor="middle">MyEstimator</text>
<rect class="bx" x="16" y="132" width="150" height="32" rx="5"/>
<text class="s mono" x="91" y="152" text-anchor="middle">Pipeline</text>
<path class="ln" d="M166,60 H210 V92 H246" marker-end="url(#t120r4a)"/>
<path class="ln" d="M166,104 H246" marker-end="url(#t120r4a)"/>
<path class="ln" d="M166,148 H210 V116 H246" marker-end="url(#t120r4a)"/>
<rect class="bxa" x="250" y="60" width="210" height="88" rx="5"/>
<text class="mono" x="260" y="86">cross_val_score(est)</text>
<text class="s m" x="260" y="108">calls fit, predict,</text>
<text class="s m" x="260" y="126">get_params, clone</text>
<rect class="bx" x="16" y="170" width="444" height="54" rx="5"/>
<text class="s" x="26" y="192">No base class is required: the object needs the methods.</text>
<text class="s m" x="26" y="212">BaseEstimator only adds get_params, set_params and a nice repr.</text>
</svg>
<figcaption>Duck typing: if it fits and predicts, it is an estimator, whatever it inherits from.</figcaption>
</figure>

## History

- 2007: scikit-learn starts as a Google Summer of Code project by David Cournapeau.
- 2010 (Feb 1): first public release, 0.1, later with INRIA involvement.
- 2011: JMLR paper, "Scikit-learn: Machine Learning in Python" (Pedregosa et al., JMLR 12).
- 2013: "API design for machine learning software: experiences from the scikit-learn project"
  (Buitinck et al., arXiv:1309.0238), the written statement of the design in this note.
- Since then: SLEPs (scikit-learn enhancement proposals) formalize changes such as `n_features_in_`,
  `feature_names_in_`, `set_output` and the public tags API.

## Gotchas

- **Leakage**: calling `fit_transform` on the full dataset before splitting lets the scaler see the
  test set. Fit transformers inside cross-validation (a `Pipeline` does this for you).
- **Refitting in predict**: never call `fit` inside `predict`; the estimator must reuse its state.
- **Reusing a fitted object**: `clone` before handing an estimator to a search, so learned state from
  an earlier run does not leak into the new one.
- **`fit` mutates in place**: it returns `self`, not a copy. `est2 = est.fit(...)` is the same object.
- **Mutable constructor defaults** break `clone`'s identity check.
- **Row order** matters: `transform` must preserve it, or your labels stop lining up.
- **`n_features_in_`** turns a silent column mismatch into a clear error; trust it.

## Sources

- Buitinck et al., "API design for machine learning software: experiences from the scikit-learn
  project", 2013. https://arxiv.org/abs/1309.0238
- Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR 12:2825-2830, 2011.
  https://jmlr.org/papers/v12/pedregosa11a.html
- scikit-learn developer guide, "Developing scikit-learn estimators".
  https://scikit-learn.org/stable/developers/develop.html
- scikit-learn glossary (estimator, predictor, transformer, parameters, attributes, duck typing).
  https://scikit-learn.org/stable/glossary.html
- scikit-learn user guide, "Pipelines and composite estimators".
  https://scikit-learn.org/stable/modules/compose.html
- `sklearn/base.py` (source of `clone`, `get_params`, `set_params`, `is_classifier`).
  https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/base.py
