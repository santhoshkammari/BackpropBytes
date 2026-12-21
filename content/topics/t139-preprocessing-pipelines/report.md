# 139 — Preprocessing Pipelines

**Part:** 04 Classical Machine Learning › Data Preparation & Feature Engineering
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A preprocessing pipeline is a composite estimator: a chain of transformers ending in a model, fitted as one object.
The chain is not a data-orchestration DAG (Airflow, Kubeflow); it is an estimator that lives in memory, inside
cross-validation, inside a grid search, and finally inside one serialized file.

The subject has three layers:

1. **The protocol** — `fit` / `transform` / `predict`, and the parameter introspection that makes `__` paths work.
2. **The mechanics** — what `Pipeline.fit`, `Pipeline.predict` and `ColumnTransformer` actually call, in what order, on which rows.
3. **The consequences** — no leakage across folds, one artifact at serving time, and the places where the abstraction stops
   (online features, custom state, version drift).

Primary sources: scikit-learn's user guide, API reference and source code; the scikit-learn API-design paper;
the leakage and technical-debt literature; and platform documentation from Spark, TFX, Feast, imbalanced-learn and friends.

## Deep reads

### Source 1: https://scikit-learn.org/stable/modules/compose.html — Pipelines and composite estimators
**URL:** https://scikit-learn.org/stable/modules/compose.html

The user guide states the contract in the first paragraph:

- "Pipelines require all steps except the last to be a transformer. The last step can be anything, a transformer, a
  predictor, or a clustering estimator which might have or not have a `predict(...)` method."
- The pipeline *exposes the methods of the last step*: if the last step has `predict`, the pipeline is a predictor; if it has
  `transform`, the pipeline is a transformer.

The guide gives three reasons for `Pipeline`, and the third is the one people forget:

- **Convenience and encapsulation** — "You only have to call fit and predict once on your data to fit a whole sequence of estimators."
- **Joint parameter selection** — "You can grid search over parameters of all estimators in the pipeline at once."
- **Safety** — "Pipelines help avoid leaking statistics from your test data into the trained model in cross-validation,
  by ensuring that the same samples are used to train the transformers and predictors."

And the one-line mental model:

- "Calling `fit` on the pipeline is the same as calling `fit` on each estimator in turn, `transform` the input and pass it on to the next step."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: four loose objects (imputer, scaler, encoder, model) each with its own file, and the user carries data between them. Right: the same four steps inside one Pipeline object with one fit, one predict and one file.">
<defs>
<marker id="t139a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker>
<marker id="t139b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="20" y="22">Four objects, four files</text>
<rect class="bx" x="20" y="38" width="112" height="30" rx="5"/><text class="s" x="76" y="57.2" text-anchor="middle">imputer</text>
<rect class="bxw" x="146" y="38" width="60" height="30" rx="4"/><text class="s wa" x="176" y="57.2" text-anchor="middle">file</text>
<path class="lw dash" d="M76,68 V86" marker-end="url(#t139a)"/>
<rect class="bx" x="20" y="88" width="112" height="30" rx="5"/><text class="s" x="76" y="107.2" text-anchor="middle">scaler</text>
<rect class="bxw" x="146" y="88" width="60" height="30" rx="4"/><text class="s wa" x="176" y="107.2" text-anchor="middle">file</text>
<path class="lw dash" d="M76,118 V136" marker-end="url(#t139a)"/>
<rect class="bx" x="20" y="138" width="112" height="30" rx="5"/><text class="s" x="76" y="157.2" text-anchor="middle">encoder</text>
<rect class="bxw" x="146" y="138" width="60" height="30" rx="4"/><text class="s wa" x="176" y="157.2" text-anchor="middle">file</text>
<path class="lw dash" d="M76,168 V186" marker-end="url(#t139a)"/>
<rect class="bx" x="20" y="188" width="112" height="30" rx="5"/><text class="s" x="76" y="207.2" text-anchor="middle">model</text>
<rect class="bxw" x="146" y="188" width="60" height="30" rx="4"/><text class="s wa" x="176" y="207.2" text-anchor="middle">file</text>
<text class="s wa" x="20" y="248">you glue the steps together</text>
<text class="s wa" x="20" y="266">and keep four artifacts in sync</text>
<text class="s m" x="20" y="288">a gap between steps is a silent bug</text>
<line class="gr" x1="236" y1="12" x2="236" y2="292"/>
<text class="h" x="258" y="22">One object, one file</text>
<rect class="bxa" x="258" y="38" width="202" height="206" rx="8"/>
<text class="s ac" x="270" y="56">Pipeline</text>
<rect class="bx" x="274" y="66" width="170" height="28" rx="5"/><text class="s" x="359" y="84.2" text-anchor="middle">imputer</text>
<path class="la" d="M359,94 V108" marker-end="url(#t139b)"/>
<rect class="bx" x="274" y="110" width="170" height="28" rx="5"/><text class="s" x="359" y="128.2" text-anchor="middle">scaler</text>
<path class="la" d="M359,138 V152" marker-end="url(#t139b)"/>
<rect class="bx" x="274" y="154" width="170" height="28" rx="5"/><text class="s" x="359" y="172.2" text-anchor="middle">encoder</text>
<path class="la" d="M359,182 V196" marker-end="url(#t139b)"/>
<rect class="bx" x="274" y="198" width="170" height="28" rx="5"/><text class="s" x="359" y="216.2" text-anchor="middle">model</text>
<text class="s ok" x="258" y="264">one fit · one predict · one artifact</text>
<text class="s m" x="258" y="288">the whole line moves together</text>
</svg>
<figcaption>Loose steps need glue and four files; a Pipeline is one estimator with one fit and one artifact.</figcaption>
</figure>

### Source 2: https://arxiv.org/abs/1309.0238 — API design for machine learning software (Buitinck et al.)
**URL:** https://arxiv.org/abs/1309.0238

The design paper explains why *every* preprocessing step is an estimator, even stateless ones:

- "For example, preprocessing routines (e.g., scaling of features) or feature extraction techniques (e.g., vectorization
  of text documents) also implement the estimator interface. Even stateless processing steps, that do not require the fit
  method to perform useful work, implement the estimator interface."

And it gives the recursive definition of pipeline fitting, which is exactly what the source code later implements:

- "Conceptually, fitting a pipeline to a training set amounts to the following recursive procedure: i) when only one step
  remains, call its `fit` method; ii) otherwise, fit the first step, use it to transform the training set and fit the rest
  of the pipeline with the transformed data."

The paper also frames parallel composition (`FeatureUnion`) and the point of uniformity:

- "Composition mechanisms can be used to combine typical machine learning workflows into a single object which is itself
  an estimator, and can be employed wherever usual estimators can be used."
- A `Pipeline` of N steps is legal when the first N−1 are transformers; "the last can be either a predictor, a transformer or both."

This uniformity is why a pipeline can be passed to `cross_val_score`, `GridSearchCV`, `CalibratedClassifierCV` or
`VotingClassifier` without any special case. It is just an estimator.

### Source 3: https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/pipeline.py — Pipeline source
**URL:** https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/pipeline.py

The implementation is smaller than the legend suggests. `Pipeline._fit` (the part that fits everything except the last
step) does this:

```python
# shallow copy of steps - this should really be steps_
self.steps = list(self.steps)
self._validate_steps()
memory = check_memory(self.memory)
...
for step_idx, name, transformer in self._iter(with_final=False, filter_passthrough=False):
    if transformer is None or transformer == "passthrough":
        continue
    ...
    X, fitted_transformer = fit_transform_one_cached(cloned_transformer, X, y, ...)
    self.steps[step_idx] = (name, fitted_transformer)
return X
```

Then `Pipeline.fit` calls `self._fit(...)` and finally `self._final_estimator.fit(Xt, y, ...)`.

The helper `_fit_transform_one` is the whole fit/predict asymmetry in six lines:

```python
if hasattr(transformer, "fit_transform"):
    res = transformer.fit_transform(X, y, ...)
else:
    res = transformer.fit(X, y, ...).transform(X, ...)
```

`Pipeline.transform` is even simpler — and note what is missing:

```python
check_is_fitted(self)
Xt = X
for _, name, transform in self._iter():
    Xt = transform.transform(Xt, ...)
return Xt
```

No `fit`. No re-learning. Every intermediate step only transforms, using state stored on itself during `fit`.
`predict` is the same loop followed by the final estimator's `predict`; the method only exists if the last step has it
(`available_if`). The pipeline is a *frozen* line after `fit`.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Top row: during fit, imputer, scaler and model each learn state (median, mean and scale, weights) stored on the objects. Bottom row: during predict the same steps only transform or predict, reusing that stored state.">
<defs>
<marker id="t139c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
<marker id="t139d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="mono h ac" x="20" y="22">pipe.fit(X_train, y_train)</text>
<rect class="bxa" x="20" y="36" width="130" height="38" rx="5"/><text class="s" x="85" y="52.2" text-anchor="middle">imputer</text><text class="s" x="85" y="67.2" text-anchor="middle">fit_transform</text>
<path class="la" d="M150,55 H174" marker-end="url(#t139c)"/>
<rect class="bxa" x="176" y="36" width="130" height="38" rx="5"/><text class="s" x="241" y="52.2" text-anchor="middle">scaler</text><text class="s" x="241" y="67.2" text-anchor="middle">fit_transform</text>
<path class="la" d="M306,55 H330" marker-end="url(#t139c)"/>
<rect class="bxa" x="332" y="36" width="128" height="38" rx="5"/><text class="s" x="396" y="52.2" text-anchor="middle">model</text><text class="s" x="396" y="67.2" text-anchor="middle">fit</text>
<path class="ln" d="M85,74 V92" marker-end="url(#t139c)"/>
<path class="ln" d="M241,74 V92" marker-end="url(#t139c)"/>
<path class="ln" d="M396,74 V92" marker-end="url(#t139c)"/>
<rect class="bx" x="20" y="94" width="130" height="28" rx="5"/><text class="s m" x="85" y="112.2" text-anchor="middle">median_</text>
<rect class="bx" x="176" y="94" width="130" height="28" rx="5"/><text class="s m" x="241" y="112.2" text-anchor="middle">mean_, scale_</text>
<rect class="bx" x="332" y="94" width="128" height="28" rx="5"/><text class="s m" x="396" y="112.2" text-anchor="middle">coef_</text>
<line class="gr" x1="20" y1="140" x2="460" y2="140"/>
<text class="mono h ok" x="20" y="162">pipe.predict(X_test)</text>
<rect class="bxo" x="20" y="176" width="130" height="38" rx="5"/><text class="s" x="85" y="192.2" text-anchor="middle">imputer</text><text class="s" x="85" y="207.2" text-anchor="middle">transform</text>
<path class="lo" d="M150,195 H174" marker-end="url(#t139d)"/>
<rect class="bxo" x="176" y="176" width="130" height="38" rx="5"/><text class="s" x="241" y="192.2" text-anchor="middle">scaler</text><text class="s" x="241" y="207.2" text-anchor="middle">transform</text>
<path class="lo" d="M306,195 H330" marker-end="url(#t139d)"/>
<rect class="bxo" x="332" y="176" width="128" height="38" rx="5"/><text class="s" x="396" y="192.2" text-anchor="middle">model</text><text class="s" x="396" y="207.2" text-anchor="middle">predict</text>
<text class="s ok" x="20" y="242">same numbers, read back from the fitted objects</text>
<text class="s m" x="20" y="262">nothing is learned at predict time</text>
</svg>
<figcaption>fit learns and stores each step's statistics; predict only replays them.</figcaption>
</figure>

One more detail hides in `FitTransform`. `Pipeline.fit_transform` (used when the pipeline itself sits inside another pipeline or a `ColumnTransformer`) gives the *last* step `fit_transform` when it has one, otherwise `fit` + `transform`. And `_fit_transform_one` prefers `fit_transform` for intermediate steps. This is a performance contract, not a semantic one: some transformers compute something once in `fit_transform` that would otherwise be computed twice. PCA is the canonical example:

- `PCA.fit_transform` calls `self._fit(X)` once, keeps the SVD factors `U, S`, and returns `U * S` (or the transformed data). A separate `fit` then `transform` repeats the work.

`make_pipeline` is just a naming shortcut: "their names will be set to the lowercase of their types automatically" (`StandardScaler` → `standardscaler`, `LogisticRegression` → `logisticregression`). Named steps are what `pipe["scaler"]`, `pipe.named_steps.scaler` and `pipe.set_params(scaler__with_mean=False)` use. Slicing returns a shallow sub-pipeline: `pipe[:2]` is a new Pipeline sharing the same estimator objects, which is how `pipe[:-1].get_feature_names_out()` inspects the preprocessing stage without the model.

### Source 4: https://scikit-learn.org/stable/developers/develop.html — Estimator API rules
**URL:** https://scikit-learn.org/stable/developers/develop.html

Every step in a pipeline is an estimator, so the rules apply to transformations too:

- The constructor assigns parameters and nothing else: "There should be no logic, not even input validation, and the parameters should not be changed."
- "All estimators should specify all the parameters that can be set at the class level in their `__init__` as explicit keyword arguments."
- Learned attributes end in an underscore: "attributes which you'd want to expose to your users as public attributes and have been estimated or learned from the data must always have a name ending with trailing underscore".
- `fit` returns `self`; `check_is_fitted` looks for those trailing-underscore attributes.

`BaseEstimator.get_params(deep=True)` explains the `__` syntax better than any tutorial. From `sklearn/base.py`:

```python
for key in self._get_param_names():
    value = getattr(self, key)
    if deep and hasattr(value, "get_params") and not isinstance(value, type):
        deep_items = value.get_params().items()
        out.update((key + "__" + k, val) for k, val in deep_items)
    out[key] = value
```

`_get_param_names` introspects the `__init__` signature (and rejects `*args`). So a pipeline's parameter dict is recursively the parameter dicts of its steps, glued with `__`. That is the entire mechanism behind `prep__num__imputer__strategy`. Nothing is registered by hand.

### Source 5: https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html and the source
**URL:** https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html

`ColumnTransformer` is the router for heterogeneous tables. Its constructor is a list of triples:

- `(name, transformer, columns)`, where `columns` can be "str, array-like of str, int, array-like of int, array-like of bool, slice or callable". A callable receives `X`; `make_column_selector` is the built-in callable for dtype/name selection.
- A transformer can be `"drop"` or `"passthrough"`.

The `remainder` parameter is the number-one silent bug:

- "By default, only the specified columns in `transformers` are transformed and combined in the output, and the non-specified columns are dropped. (default of `'drop'`)."
- `remainder='passthrough'` appends them unchanged; an estimator `remainder` transforms them.
- For DataFrames, "extra columns not seen during `fit` will be excluded from the output of `transform`."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="age and income are routed to a numeric branch (median imputer then scaler), occupation to a categorical branch (most-frequent imputer then one-hot). The branches concatenate to 2 plus k columns and feed the model. loan_amount is not named, so remainder drop silently removes it.">
<defs>
<marker id="t139e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
<marker id="t139f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="20" y="22">ColumnTransformer = a switchboard</text>
<rect class="bx" x="20" y="40" width="104" height="30" rx="5"/><text class="s" x="72" y="59.2" text-anchor="middle">age</text>
<rect class="bx" x="20" y="78" width="104" height="30" rx="5"/><text class="s" x="72" y="97.2" text-anchor="middle">income</text>
<rect class="bx" x="20" y="116" width="104" height="30" rx="5"/><text class="s" x="72" y="135.2" text-anchor="middle">occupation</text>
<rect class="bxw" x="20" y="154" width="104" height="30" rx="5"/><text class="s wa" x="72" y="173.2" text-anchor="middle">loan_amount</text>
<rect class="bxa" x="170" y="40" width="150" height="68" rx="5"/>
<text class="s" x="245" y="60.2" text-anchor="middle">numeric branch</text>
<text class="s" x="245" y="76.2" text-anchor="middle">median imputer</text>
<text class="s" x="245" y="92.2" text-anchor="middle">→ scaler</text>
<rect class="bxa" x="170" y="116" width="150" height="48" rx="5"/>
<text class="s" x="245" y="136.2" text-anchor="middle">categorical branch</text>
<text class="s" x="245" y="152.2" text-anchor="middle">imputer → one-hot</text>
<path class="la" d="M124,55 H146 V66 H168" marker-end="url(#t139e)"/>
<path class="la" d="M124,93 H146 V82 H168" marker-end="url(#t139e)"/>
<path class="la" d="M124,131 H168" marker-end="url(#t139e)"/>
<path class="lw dash" d="M124,169 H146 V220" marker-end="url(#t139f)"/>
<text class="s wa" x="154" y="218">dropped: not named</text>
<text class="s wa" x="154" y="234">and remainder=&quot;drop&quot;</text>
<rect class="bx" x="350" y="40" width="110" height="124" rx="5"/>
<text class="s" x="405" y="92.2" text-anchor="middle">concatenate</text>
<text class="s" x="405" y="110.2" text-anchor="middle">2 + k columns</text>
<text class="s m" x="405" y="128.2" text-anchor="middle">one block</text>
<path class="la" d="M320,74 H348" marker-end="url(#t139e)"/>
<path class="la" d="M320,140 H348" marker-end="url(#t139e)"/>
<path class="la" d="M405,164 V190" marker-end="url(#t139e)"/>
<rect class="bxo" x="350" y="192" width="110" height="32" rx="5"/><text class="s" x="405" y="212.2" text-anchor="middle">model</text>
<text class="s m" x="20" y="272">k = number of occupation values seen in fit</text>
<text class="s m" x="20" y="290">each branch runs in parallel (joblib)</text>
</svg>
<figcaption>Each named column group gets its own branch; branches run in parallel and concatenate, and unnamed columns are dropped by default.</figcaption>
</figure>

The source shows what "routing" means mechanically. `_call_func_on_transformers` iterates the triples, slices the input with `safe_indexing(X, columns, axis=1)`, and submits one job per branch to `Parallel(n_jobs=self.n_jobs)`. Then `_hstack` concatenates. So `ColumnTransformer` is a parallel pipeline followed by a horizontal stack; `FeatureUnion` is the same idea without column selection.

- `sparse_threshold=0.3`: if any branch returns sparse output and overall density is below the threshold, the concatenation stays sparse; otherwise it is densified.
- `transformer_weights`: multiply a branch's output by a number before stacking.
- `verbose_feature_names_out=True` (default) prefixes names as `<transformer>__<feature>`; `False` drops the prefix and *errors if names collide*.

Two DataFrame-specific behaviours matter in production:

1. `fit` on a DataFrame, `transform` on a DataFrame → columns are selected **by name**. Extra columns are ignored, and column order does not matter. A required column that is missing raises `ValueError: columns are missing: {...}`.
2. `fit` on an array → `transform` only checks `n_features_in_`; the routing is positional.

`ColumnTransformer.fit` internally calls `fit_transform` (not just `fit`) "to make sure to set `sparse_output_` ... to have consistent output type in predict". The fitted branches are stored in `transformers_`, and `output_indices_` records where each branch's columns landed in the concatenated output.

### Source 6: https://scikit-learn.org/stable/modules/preprocessing.html and https://scikit-learn.org/stable/modules/impute.html
**URLs:** https://scikit-learn.org/stable/modules/preprocessing.html · https://scikit-learn.org/stable/modules/impute.html

The individual steps are small, but each one has state and a failure mode.

**Imputation.** `SimpleImputer` replaces missing values with the mean, median, most frequent value or a constant, computed per column. The learned values live in `statistics_`. Two parameters earn their keep:

- `add_indicator=True` appends a binary `MissingIndicator` column per feature that had missing values at fit time. "If a feature has no missing values at fit/train time, the feature won't appear on the missing indicator even if there are missing values at transform/test time."
- `keep_empty_features=False` (default) means an all-missing column is dropped at transform. With `True`, it is kept and filled with 0 (or `fill_value`).

`KNNImputer` fills from the nearest neighbours; `IterativeImputer` models each feature with missing values as a function of the others and iterates. Both are estimators, so both fit inside a pipeline like anything else.

**Scaling.** `StandardScaler` computes `z = (x - u) / s` with `u = mean_`, `s = scale_ = sqrt(var_)`. `with_mean=False` is required for sparse input because centering destroys sparsity; `with_std=False` skips the division. `partial_fit` allows streaming updates. The state is per column, learned from the rows it saw in `fit`.

**Encoding.** `OneHotEncoder` learns `categories_` in `fit`. At `transform`:

- default `handle_unknown="error"` raises on unseen categories;
- `handle_unknown="ignore"` encodes them as all zeros;
- with `drop="first"` and `handle_unknown="ignore"`, an unknown category gets the same all-zero row as the dropped category — a real trap for interpretation;
- `min_frequency` / `max_categories` gather rare levels into an "infrequent" group, exposed as `infrequent_categories_`, with `handle_unknown="infrequent_if_exist"`;
- `sparse_output=True` is the default because one-hot matrices are mostly zeros.

`OrdinalEncoder` is the same idea without expansion, with `unknown_value` and `encoded_missing_value` for control.

`TargetEncoder` deserves its own warning. It replaces a category with a smoothed target mean. If you fit it on the same rows you encode, each row's own target leaks into its feature. scikit-learn's answer is internal cross-fitting: `fit_transform` splits into folds, encodes each fold with the other folds, then fits the final mapping on all data. The API doc says it plainly:

- "It is discouraged to use this method [`fit`] because it can introduce data leakage. Use `fit_transform` on training data instead."
- "`fit(X, y).transform(X)` does not equal `fit_transform(X, y)` because a cross fitting scheme is used in `fit_transform` for encoding."

**Function transformers.** `FunctionTransformer(np.log1p)` wraps any callable. It learns nothing: `fit` is a no-op. When the transformation needs to remember something from training data (percentile bounds, a vocabulary, a category list), a `FunctionTransformer` is the wrong tool; write a class with `BaseEstimator` and `TransformerMixin`.

### Source 7: https://scikit-learn.org/stable/common_pitfalls.html and https://arxiv.org/abs/2207.07048
**URLs:** https://scikit-learn.org/stable/common_pitfalls.html · https://arxiv.org/abs/2207.07048

scikit-learn defines leakage as:

- "Data leakage occurs when information that would not be available at prediction time is used when building the model. This results in overly optimistic performance estimates, for example from cross-validation, and thus poorer performance when the model is used on actually novel data."

Its checklist is blunt:

- "Always split the data into train and test subsets first, particularly before any preprocessing steps."
- "Never include test data when using the `fit` and `fit_transform` methods."
- "A pipeline is a great way to prevent data leakage as it ensures that the appropriate method is performed on the correct data subset."

The canonical trap:

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)   # sees the test rows
X_train, X_test = train_test_split(X_scaled, test_size=0.2)
```

The code runs. The score looks good. The test set is no longer independent, because its mean and variance shaped the scaler.

<figure class="dg">
<svg viewBox="0 0 480 322" role="img" aria-label="Top: the scaler is fit on all rows before splitting, so its mean and standard deviation include test rows. Bottom: with cross_val_score on a pipeline, each fold fits the scaler on its training part and only transforms the validation part.">
<defs>
<marker id="t139g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker>
<marker id="t139h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="20" y="22">Trap: preprocess, then split</text>
<rect class="bx" x="20" y="34" width="340" height="28"/>
<text class="s" x="190" y="52.2" text-anchor="middle">all rows</text>
<rect class="bxw" x="360" y="34" width="100" height="28"/>
<text class="s wa" x="410" y="52.2" text-anchor="middle">test rows</text>
<path class="lw" d="M240,62 V84" marker-end="url(#t139g)"/>
<path class="lw" d="M410,62 V74 H300 V84" marker-end="url(#t139g)"/>
<rect class="bxw" x="176" y="86" width="128" height="28" rx="5"/><text class="s" x="240" y="104.2" text-anchor="middle">mean, std</text>
<text class="s wa" x="316" y="104.2">contain test info</text>
<text class="s m" x="20" y="132">then the split, then the model</text>
<line class="gr" x1="20" y1="148" x2="460" y2="148"/>
<text class="h" x="20" y="172">Fix: cross_val_score(pipe, X, y, cv=5)</text>
<text class="s m" x="20" y="194">one fold:</text>
<rect class="bxo" x="20" y="204" width="340" height="28"/>
<text class="s" x="190" y="222.2" text-anchor="middle">fold train</text>
<rect class="bx" x="360" y="204" width="100" height="28"/>
<text class="s" x="410" y="222.2" text-anchor="middle">validation</text>
<path class="lo" d="M190,232 V258" marker-end="url(#t139h)"/>
<rect class="bxo" x="120" y="260" width="140" height="28" rx="5"/><text class="s" x="190" y="278.2" text-anchor="middle">scaler.fit</text>
<path class="lo" d="M260,274 H410 V234" marker-end="url(#t139h)"/>
<text class="s ok" x="290" y="266">transform only</text>
<text class="s m" x="20" y="312">repeated per fold; validation rows never fit the scaler</text>
</svg>
<figcaption>Fitting before the split lets test rows shape the scaler; a pipeline inside cross-validation refits on each fold's train part only.</figcaption>
</figure>

The academic version is Kapoor & Narayanan's survey of leakage in ML-based science:

- They find "17 fields where errors have been found, collectively affecting 329 papers" and give a taxonomy of 8 leakage types.
- Leakage type L1 is "lack of clean separation of training and test dataset" during *all* preprocessing, modeling and evaluation.
- L1.2 is "pre-processing on training and test set", explicitly including "imputation or over/under sampling".
- L1.3 is feature selection on the full dataset.
- L3.1 is temporal leakage (test data from before training data), L3.2 is non-independence (same patient, same group in both splits).

The lesson is not "sklearn pipelines prevent all leakage". They prevent the leakage that happens *through preprocessing state*. They do not prevent duplicates, group leakage, temporal leakage, or target leakage from a feature that is only known after the outcome. Those need split strategy (`GroupKFold`, `TimeSeriesSplit`), domain judgement, and a `TargetEncoder` that cross-fits.

### Source 8: https://scikit-learn.org/stable/modules/cross_validation.html and https://scikit-learn.org/stable/modules/grid_search.html
**URLs:** https://scikit-learn.org/stable/modules/cross_validation.html · https://scikit-learn.org/stable/modules/grid_search.html

Cross-validation is where the pipeline earns its keep, because `cross_val_score(pipe, X, y, cv=5)` clones the whole pipeline for each fold. Every scaler, imputer and encoder is refit on that fold's training rows and only transforms the validation rows.

Facts worth pinning:

- `KFold` does not shuffle by default, and `cv=5` (an int) means `StratifiedKFold` for classifiers and `KFold` otherwise, still without shuffling.
- `train_test_split` *does* shuffle, unlike the CV defaults.
- Shuffling is wrong when rows are ordered or dependent: "if samples correspond to news articles, and are ordered by their time of publication, then shuffling the data will likely lead to a model that is overfit and an inflated validation score".
- `TimeSeriesSplit` returns folds where the training set is always the past and the test set the future; successive training sets are supersets.
- `GroupKFold` keeps a whole group (a patient, a user) in one side of the split.
- `StratifiedKFold` preserves class proportions per fold.

Nested cross-validation separates two questions that a single CV loop conflates: *which hyperparameters are best* and *how well does the whole selection procedure generalize*. The inner loop selects; the outer loop estimates. Without nesting, the reported score is biased upward because the test folds influenced the choice.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Nested boxes: full_pipe contains prep, a ColumnTransformer, which contains num, a Pipeline, which contains imputer, whose parameter strategy is set to median. The flat string prep__num__imputer__strategy walks down those names, one double underscore per level.">
<text class="mono h ac" x="20" y="22">prep__num__imputer__strategy</text>
<rect class="bx" x="20" y="36" width="440" height="200" rx="6"/>
<text class="s" x="30" y="56">full_pipe: Pipeline</text>
<rect class="bxa" x="34" y="68" width="412" height="158" rx="6"/>
<text class="s" x="44" y="88">prep: ColumnTransformer</text>
<rect class="bxa" x="48" y="100" width="384" height="118" rx="6"/>
<text class="s" x="58" y="120">num: Pipeline</text>
<rect class="bxa" x="62" y="132" width="356" height="78" rx="6"/>
<text class="s" x="72" y="152">imputer: SimpleImputer</text>
<rect class="bxo" x="76" y="162" width="328" height="34" rx="5"/><text class="mono s" x="240" y="183.2" text-anchor="middle">strategy = &quot;median&quot;</text>
<text class="s m" x="20" y="258">each __ steps one level deeper by name</text>
<text class="mono s m" x="20" y="278">cat branch: prep__cat__encoder__drop</text>
</svg>
<figcaption>One flat string addresses a parameter four levels down because get_params recurses with double underscores.</figcaption>
</figure>

`GridSearchCV` on a pipeline is therefore a search over the entire assembly line, not just the model. From the grid-search guide:

- "`GridSearchCV` and `RandomizedSearchCV` allow searching over parameters of composite or nested estimators such as `Pipeline`, `ColumnTransformer`, ... using a dedicated `<estimator>__<parameter>` syntax."
- A grid entry can be a list of estimators, not just values: `"reduce_dim": [PCA(), NMF(), SelectKBest()]` swaps the whole step, and `"reduce_dim__n_components"` tunes inside whichever one is active.
- `refit=True` (default) retrains the best candidate on all data and exposes it as `best_estimator_`; `best_params_`, `best_score_` and `cv_results_` hold the rest.
- With multiple metrics, `refit` must name the metric to use for choosing the winner.

`RandomizedSearchCV` samples from distributions (`n_iter` candidates) and is the practical choice when the grid is huge. `HalvingGridSearchCV` starts many candidates on small budgets and keeps the best half, which is a different way to spend the same compute.

The `memory` argument of `Pipeline` is the performance lever during search. When set, each fitted transformer is cached (joblib `Memory`) and reused if the same transformer with the same data is fitted again in another candidate. Two consequences: caching clones the transformers, so inspect `named_steps` not the originals; and the last step is never cached.

### Source 9: https://scikit-learn.org/stable/model_persistence.html and https://docs.python.org/3/library/pickle.html
**URLs:** https://scikit-learn.org/stable/model_persistence.html · https://docs.python.org/3/library/pickle.html

A fitted pipeline serializes *all* of it: imputer statistics, scaler mean and scale, encoder categories, model coefficients. One `joblib.dump(pipe, "pipe.joblib")` and one `joblib.load` give serving the exact preprocessing that training used.

But there are three sharp edges:

1. **Pickle is code execution.** Python's own docs: "The pickle module is not secure. Only unpickle data you trust. It is possible to construct malicious pickle data which will execute arbitrary code during unpickling." scikit-learn's persistence guide agrees: joblib, pickle and cloudpickle "are all susceptible to arbitrary code execution upon loading the persisted file since they all use the pickle protocol under the hood."
2. **Versions matter.** "None of these methods support loading a model trained with a different version of scikit-learn, and possibly different versions of other dependencies such as numpy and scipy." Custom transformer classes must also be importable on the serving machine.
3. **There are alternatives.** `skops.io` loads the Python object without automatic arbitrary-code execution; ONNX exports a language-neutral graph for serving (supported models only).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Left: one joblib artifact holds imputer medians, scaler means and scales, encoder categories and model weights, and serving loads it once and predicts. Right: four separate artifacts where the scaler file is missing, so serving feeds raw features to a model trained on scaled ones.">
<defs>
<marker id="t139i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker>
<marker id="t139j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="20" y="22">One artifact</text>
<rect class="bxa" x="20" y="36" width="180" height="140" rx="7"/>
<text class="s" x="30" y="54">pipe.joblib</text>
<rect class="bx" x="30" y="62" width="160" height="24" rx="4"/><text class="s" x="38" y="79">imputer</text><text class="s m" x="184" y="79" text-anchor="end">median</text>
<rect class="bx" x="30" y="90" width="160" height="24" rx="4"/><text class="s" x="38" y="107">scaler</text><text class="s m" x="184" y="107" text-anchor="end">mean, scale</text>
<rect class="bx" x="30" y="118" width="160" height="24" rx="4"/><text class="s" x="38" y="135">encoder</text><text class="s m" x="184" y="135" text-anchor="end">categories</text>
<rect class="bx" x="30" y="146" width="160" height="24" rx="4"/><text class="s" x="38" y="163">model</text><text class="s m" x="184" y="163" text-anchor="end">weights</text>
<path class="lo" d="M200,106 H226" marker-end="url(#t139i)"/>
<rect class="bxo" x="228" y="84" width="120" height="44" rx="5"/><text class="s" x="288" y="102.2" text-anchor="middle">load once</text><text class="s" x="288" y="118.2" text-anchor="middle">predict(new)</text>
<text class="s ok" x="20" y="204">preprocessing is identical</text>
<text class="s ok" x="20" y="222">to training, byte for byte</text>
<text class="s wa" x="20" y="244">pin Python, sklearn, numpy</text>
<line class="gr" x1="360" y1="12" x2="360" y2="248"/>
<text class="h" x="380" y="22">Four artifacts</text>
<rect class="bx" x="380" y="36" width="74" height="24" rx="4"/><text class="s" x="417" y="53" text-anchor="middle">imputer</text>
<rect class="bxw" x="380" y="64" width="74" height="24" rx="4"/><text class="s wa" x="417" y="81" text-anchor="middle">scaler?</text>
<rect class="bx" x="380" y="92" width="74" height="24" rx="4"/><text class="s" x="417" y="109" text-anchor="middle">encoder</text>
<rect class="bx" x="380" y="120" width="74" height="24" rx="4"/><text class="s" x="417" y="137" text-anchor="middle">model</text>
<path class="lw dash" d="M417,64 V158" marker-end="url(#t139j)"/>
<text class="s wa" x="380" y="180">raw features into</text>
<text class="s wa" x="380" y="196">a scaled model</text>
<text class="s m" x="380" y="220">silent, no error</text>
</svg>
<figcaption>Serving from one artifact cannot forget a step; serving from loose files can silently skip one.</figcaption>
</figure>

### Source 10: https://docs.feast.dev/ and https://docs.feast.dev/getting-started/concepts/point-in-time-joins
**URLs:** https://docs.feast.dev/ · https://docs.feast.dev/getting-started/concepts/point-in-time-joins

A serialized sklearn pipeline solves the offline and batch-serving problem. It does not solve the online feature problem: features computed in a real-time request, from many sources, with history.

Feast's framing:

- A feature store is "an open-source feature store that helps teams operate production ML systems at scale by allowing them to define, manage, validate, and serve machine learning features both in batch and real-time environments."
- It provides an **offline store** (historical extraction for training), an **online store** (low-latency serving), a feature server, and a materialization engine that loads offline into online.
- One of its stated benefits: "Avoid Data leakage: Generate point-in-time correct feature sets to ensure no future data leaks into model training."

The point-in-time join is the equivalent of `fit` on training rows only, but for features:

- For each row in the entity dataframe (entity key + event timestamp), Feast scans backward in time from that timestamp up to the TTL and joins the most recent feature value.
- TTL is relative to each entity row's timestamp, not to "now".
- By default only the feature's event timestamp is constrained. If a source has `created_timestamp_column`, a backfilled or corrected value with a later created time can still be returned for an earlier event.
- `filter_by_created_timestamp=True` adds `created_timestamp <= entity_timestamp`, "useful to keep backfilled values from leaking into training data, and to reproduce what the online store would have served at each event time."

This is the same principle as a pipeline, one level up: the unit of state is a feature, and the boundary is time rather than a fold. Hopsworks describes the same architecture as three pipelines (feature, training, inference) glued by the feature store.

### Source 11: https://spark.apache.org/docs/latest/ml-pipeline.html and https://www.tensorflow.org/tfx/guide/transform
**URLs:** https://spark.apache.org/docs/latest/ml-pipeline.html · https://www.tensorflow.org/tfx/guide/transform

The pipeline abstraction is not scikit-learn-specific; the vocabulary repeats.

**Spark ML** defines:

- `DataFrame` as the dataset,
- `Transformer` as "an algorithm which can transform one DataFrame into another DataFrame",
- `Estimator` as "an algorithm which can be fit on a DataFrame to produce a Transformer",
- `Pipeline` as "a chain of multiple Transformers and Estimators",
- `Parameter` as the shared parameter API.

Spark's docs even say the lineage out loud: "the pipeline concept is mostly inspired by the scikit-learn project." Fitting a `Pipeline` produces a `PipelineModel`, which is itself a `Transformer`; `save`/`load` persists it like a sklearn artifact.

**TFX / TensorFlow Transform** moves the same idea into a graph that is shared by training and serving:

- "TensorFlow Transform builds transformations into the TensorFlow graph for your model so the same transformations are performed at training and inference time."
- "This approach helps avoid training/serving skew."
- A Transform component computes pre- and post-transform statistics over the training data, then emits a SavedModel used by Trainer.

**tf.data** is the input-side pipeline: `Dataset.from_tensor_slices` → `map` → `shuffle` → `batch` → `prefetch`. Each `map` function is applied per element; `batch` changes the shape. It is a lazy graph, not a fitted object, which is a useful contrast: not every pipeline learns state.

**torchvision** `transforms.Compose([...])` is function composition on images (and v2 transforms operate on batched tensors); **PyTorch** `Dataset` + `DataLoader` adds sampling, batching, `collate_fn` and worker processes; **Hugging Face datasets** `.map()` applies a function over shards with caching, and `.set_transform()` keeps it lazy.

**imbalanced-learn** extends the sklearn `Pipeline` with samplers. Its docs say: "The samplers are only applied during fit." That is the same fit/predict asymmetry as an imputer, and it matters: you oversample the training data, never the validation or serving data.

**pandas** `.pipe` is the stateless version: "Passes the object as the first argument to each function, so that `df.pipe(f).pipe(g)` is equivalent to `g(f(df))`."

**R** has the same pattern under different names: `recipes` (`recipe` → `prep` → `bake`), `caret` (`preProcess`), `mlr3pipelines` (`PipeOp` graphs with train/predict).

## The single fact

**A pipeline is one estimator: `fit` learns every step's statistics on training data only, and `predict` replays exactly those frozen statistics — so the same object prevents leakage inside cross-validation and train-serve skew outside it.**

## Source list

1. `scikit-learn-compose.md` — Pipelines, FeatureUnion, ColumnTransformer (user guide)
2. `scikit-learn-pipeline-api.md` — Pipeline API reference
3. `scikit-learn-pipeline-source.py` — Pipeline internals (`_fit`, `_fit_transform_one`, `transform`, `__getitem__`)
4. `scikit-learn-column-transformer-source.py` — ColumnTransformer routing, parallelism, hstack
5. `scikit-learn-base.py` — `BaseEstimator.get_params`, `TransformerMixin.fit_transform`
6. `scikit-learn-develop.md` — estimator API rules
7. `scikit-learn-common-pitfalls.md` — data leakage
8. `scikit-learn-preprocessing.md` / `scikit-learn-impute.md` — scaler, encoder, imputer semantics
9. `scikit-learn-cross-validation.md` / `scikit-learn-grid-search.md` — folds, shuffling, nested params
10. `scikit-learn-model-persistence.md` / `python-pickle.md` — serialization and its risks
11. `buttinck-2013-api-design.pdf` — composition as estimator design
12. `kapoor-narayanan-2022-leakage.pdf` — leakage taxonomy, 329 papers in 17 fields
13. `sculley-2015-technical-debt.pdf` / `sculley-2014-high-interest-credit-card.pdf` — glue code, pipeline jungles
14. `zinkevich-rules-of-ml.md` — training-serving skew
15. `feast-point-in-time-joins.md` / `feast-introduction.md` / `hopsworks-feature-store.md` — feature stores
16. `spark-ml-pipeline.md` / `tfx-transform.md` / `tf-data.md` / `torchvision-transforms.md` / `huggingface-datasets-process.md` / `imblearn-pipeline.md` / `pandas-pipe.md` — the pattern elsewhere
