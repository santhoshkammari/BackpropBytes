# 065 — ML class design patterns

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

ML class design is dominated by the scikit-learn estimator contract: a class that plays in `Pipeline`, `GridSearchCV`, and `cross_val_score` must follow rules so the introspection machinery works. `BaseEstimator` provides `get_params`/`set_params`/`clone`; the mixins — `TransformerMixin`, `ClassifierMixin`, `RegressorMixin` — provide `fit_transform`/`score`. The rules are functional: `__init__` is a dumb assigner (no validation, no derived computation) so `clone` builds an equivalent fresh instance; `fit` returns `self` for the chain-idiom and what `Pipeline` needs; learned state lives in trailing-underscore attributes. Beyond the sklearn contract, ML code uses two more structural patterns: inheritance for API compliance and specialization, composition for combining and wrapping components, and config-driven model registration with `@register_model` keys.

---

## Deep reads

### Source 1: Topolearn — writing custom estimators, the sklearn estimator contract
**URL:** https://topolearnapp.com/learn/scikit-learn/custom-estimators
**Author:** Topolearn (scikit-learn ecosystem)

- "Custom logic that breaks the contract fails subtly in cross-validation and grid search."
- "Inherit `BaseEstimator` (gives `get_params`, `set_params`, a repr and HTML display) and a mixin: `TransformerMixin` (adds `fit_transform`), `ClassifierMixin` or `RegressorMixin` (add `score` and tags). Mixins go before `BaseEstimator` in the bases."
- "`__init__` only stores its arguments, unchanged, as attributes with the same names. No validation, no defaults computed from data. `clone` and `set_params` rely on this."
- "`fit(X, y=None)` validates input, learns state into attributes ending in `_`, and returns `self`."
- "`transform` / `predict` check the estimator is fitted (`check_is_fitted(self)`) and use only the learned state."
- "`sklearn.utils.estimator_checks.check_estimator(MyEstimator())` runs the library's conformance test suite, and `parametrize_with_checks` turns it into pytest tests."
- Watch out: "Validating or transforming parameters in `__init__`, which breaks `clone` and `set_params`."

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="MyTransformer inherits from TransformerMixin, which gives fit_transform, and BaseEstimator, which gives get_params, set_params and repr. Its life: after __init__ it only holds scale = 2; after fit(X) it also holds mean_ and fit returns self; transform(X) checks it is fitted and uses mean_."><title>MyTransformer inherits from TransformerMixin, which gives fit_transform, and BaseEstimator, which gives get_params, set_params and repr. Its life: after __init__ it only holds scale = 2; after fit(X) it also holds mean_ and fit returns self; transform(X) checks it is fitted and uses mean_.</title><desc>The parents supply the shared methods; your class only stores params in __init__, learns trailing-underscore state in fit, and reads it in transform.</desc>
<defs><marker id="d092am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d092aam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="14" width="200" height="46" rx="5"/>
<text class="mono" x="120" y="33.2" text-anchor="middle">TransformerMixin</text>
<text class="s m" x="120" y="49.6" text-anchor="middle">gives fit_transform</text>
<rect class="bx" x="260" y="14" width="200" height="46" rx="5"/>
<text class="mono" x="360" y="33.2" text-anchor="middle">BaseEstimator</text>
<text class="s m" x="360" y="49.6" text-anchor="middle">get/set_params, repr</text>
<path class="ln" d="M120,60 L200,96" marker-end="url(#d092am)"/>
<path class="ln" d="M360,60 L280,96" marker-end="url(#d092am)"/>
<rect class="bxa" x="70" y="98" width="340" height="46" rx="5"/>
<text class="s mono" x="240" y="116.6" text-anchor="middle">class MyTransformer(</text>
<text class="s mono" x="240" y="132.6" text-anchor="middle">TransformerMixin, BaseEstimator)</text>
<text class="s m" x="240" y="162" text-anchor="middle">mixin first, BaseEstimator last</text>
<path class="gr" d="M20,176 H460"/>
<text class="s" x="84" y="198" text-anchor="middle">after __init__</text>
<rect class="bx" x="20" y="206" width="128" height="64" rx="5"/>
<text class="s mono" x="84" y="232" text-anchor="middle">scale = 2</text>
<path class="la" d="M148,238 H170" marker-end="url(#d092aam)"/>
<text class="s" x="236" y="198" text-anchor="middle">after fit(X)</text>
<rect class="bxo" x="172" y="206" width="128" height="64" rx="5"/>
<text class="s mono" x="236" y="232" text-anchor="middle">scale = 2</text>
<text class="s mono" x="236" y="252" text-anchor="middle">mean_ = ...</text>
<path class="la" d="M300,238 H322" marker-end="url(#d092aam)"/>
<text class="s" x="388" y="198" text-anchor="middle">transform(X)</text>
<rect class="bxa" x="324" y="206" width="128" height="64" rx="5"/>
<text class="s mono" x="388" y="232" text-anchor="middle">check_is_fitted</text>
<text class="s mono" x="388" y="252" text-anchor="middle">uses mean_</text>
<text class="s m" x="240" y="296" text-anchor="middle">fit(X) returns self, so you can chain:</text>
<text class="s mono ac" x="240" y="316" text-anchor="middle">MyTransformer().fit(X).transform(X)</text>
</svg>
<figcaption>The parents supply the shared methods; your class only stores params in __init__, learns trailing-underscore state in fit, and reads it in transform.</figcaption>
</figure>

### Source 2: apxml.com — OOP for custom ML components: inheritance and composition
**URL:** https://apxml.com/courses/advanced-python-programming-ml/chapter-6-custom-ml-estimators-transformers/composition-inheritance-ml-components
**Author:** apxml.com

- "Inheritance is primarily used for two purposes: 1. API Compliance... 2. Behavior Specialization."
- `BaseEstimator`: "default implementations for `get_params` and `set_params`, which are essential for model inspection, cloning, and hyperparameter tuning. Any parameter accepted by your `__init__` method should be an attribute with the exact same name."
- `TransformerMixin`: "inheriting from `TransformerMixin` automatically provides the `fit_transform` method."
- `ClassifierMixin`/`RegressorMixin`/`ClusterMixin`: "provides a default `score` method suitable for regression, classification, or clustering tasks."
- Composition: "Think of composition when your custom component needs to: 1. Combine Multiple Steps... 2. Wrap Existing Estimators/Transformers... 3. Manage Internal State or Resources." The `PreprocessingWrapper` composes `SimpleImputer` + `StandardScaler`, instantiating internals in `fit` so they reset when cloned.
- Decision rule: "Use Inheritance primarily for: Meeting the Scikit-learn API contract... Use Composition primarily for: Combining functionalities from multiple independent components, Wrapping existing components... Achieving greater flexibility and easier testing."

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="PreprocessingWrapper is a BaseEstimator and a TransformerMixin by inheritance, and has a SimpleImputer and a StandardScaler inside by composition, built in fit. Data X flows through the imputer, then the scaler."><title>PreprocessingWrapper is a BaseEstimator and a TransformerMixin by inheritance, and has a SimpleImputer and a StandardScaler inside by composition, built in fit. Data X flows through the imputer, then the scaler.</title><desc>Inheritance makes the wrapper fit the sklearn contract; composition puts real work inside it, rebuilt on every fit so a clone starts clean.</desc>
<defs><marker id="d092bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d092bam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="40" y="14" width="180" height="36" rx="5"/>
<text class="s mono" x="130" y="35.6" text-anchor="middle">BaseEstimator</text>
<rect class="bx" x="260" y="14" width="180" height="36" rx="5"/>
<text class="s mono" x="350" y="35.6" text-anchor="middle">TransformerMixin</text>
<path class="ln" d="M130,82 V52" marker-end="url(#d092bm)"/>
<path class="ln" d="M350,82 V52" marker-end="url(#d092bm)"/>
<text class="s m" x="140" y="72">is-a</text>
<text class="s m" x="360" y="72">is-a</text>
<rect class="bxa" x="20" y="84" width="440" height="136" rx="5"/>
<text class="mono ac" x="240" y="104" text-anchor="middle">PreprocessingWrapper</text>
<text class="s m" x="240" y="124" text-anchor="middle">has-a, built inside fit()</text>
<text class="mono" x="40" y="174">X</text>
<path class="la" d="M54,170 H74" marker-end="url(#d092bam)"/>
<rect class="bx" x="76" y="140" width="150" height="60" rx="5"/>
<text class="s mono" x="151" y="165.6" text-anchor="middle">SimpleImputer</text>
<text class="s m" x="151" y="181.6" text-anchor="middle">fills missing</text>
<path class="la" d="M226,170 H252" marker-end="url(#d092bam)"/>
<rect class="bx" x="254" y="140" width="160" height="60" rx="5"/>
<text class="s mono" x="334" y="165.6" text-anchor="middle">StandardScaler</text>
<text class="s m" x="334" y="181.6" text-anchor="middle">mean 0, std 1</text>
<path class="la" d="M414,170 H446" marker-end="url(#d092bam)"/>
<text class="s m" x="240" y="244" text-anchor="middle">clone() copies params; fit() builds fresh parts</text>
</svg>
<figcaption>Inheritance makes the wrapper fit the sklearn contract; composition puts real work inside it, rebuilt on every fit so a clone starts clean.</figcaption>
</figure>

### Source 3: KubeDojo — the minimal transformer, three rules, `clone`
**URL:** https://kube-dojo.github.io/ai-ml-engineering/machine-learning/module-1.1-scikit-learn-api-and-pipelines/
**Author:** KubeDojo

- The `WinsorizeTransformer` example follows all three developer-guide rules.
- Rule 1: "`__init__` is a dumb assigner. It only stores the arguments. No validation, no logging, no derived computation."
- Rule 2: "`fit` returns `self`. This is what enables the chaining idiom `MyTransformer().fit(X).transform(X)` and what `Pipeline` relies on internally."
- Rule 3: "Learned state lives in trailing-underscore attributes."
- "Every estimator inherits two reflective methods from `BaseEstimator`... `get_params()` returns a dict of all constructor arguments... `set_params()` accepts keyword arguments and updates them, returning `self` for chaining... nested parameters via dot notation: `pipeline__clf__C`."
- "`clone` produces a copy of an estimator with the same hyperparameters but no fitted state. Cross-validation and grid search call `clone` on every fold... `clone` works by reading `get_params` and re-instantiating, which is exactly why `__init__` cannot mutate its arguments."

<figure class="dg">
<svg viewBox="0 0 480 324" role="img" aria-label="clone takes a fitted estimator with C = 1.0 and coef_, calls get_params to get the dict with C 1.0, then calls type(est)(**params), which runs __init__ again and gives a fresh copy with C = 1.0 and no coef_. Cross-validation does this for every fold."><title>clone takes a fitted estimator with C = 1.0 and coef_, calls get_params to get the dict with C 1.0, then calls type(est)(**params), which runs __init__ again and gives a fresh copy with C = 1.0 and no coef_. Cross-validation does this for every fold.</title><desc>clone rebuilds the estimator from get_params alone, so learned state is dropped and __init__ must store params unchanged.</desc>
<defs><marker id="d092cam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d092com" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="14" width="200" height="46" rx="5"/>
<text class="s" x="120" y="32.6" text-anchor="middle">fitted estimator</text>
<text class="s mono" x="120" y="48.6" text-anchor="middle">C=1.0, coef_=[…]</text>
<path class="la" d="M220,37 H258" marker-end="url(#d092cam)"/>
<rect class="bxa" x="260" y="14" width="200" height="46" rx="5"/>
<text class="s mono" x="360" y="32.6" text-anchor="middle">get_params()</text>
<text class="s mono" x="360" y="48.6" text-anchor="middle">{'C': 1.0}</text>
<path class="la" d="M360,60 V92" marker-end="url(#d092cam)"/>
<rect class="bxa" x="260" y="94" width="200" height="46" rx="5"/>
<text class="s mono" x="360" y="112.6" text-anchor="middle">type(est)(**params)</text>
<text class="s m" x="360" y="128.6" text-anchor="middle">runs __init__ again</text>
<path class="la" d="M260,117 H222" marker-end="url(#d092cam)"/>
<rect class="bxo" x="20" y="94" width="200" height="46" rx="5"/>
<text class="s ok" x="120" y="112.6" text-anchor="middle">fresh copy</text>
<text class="s mono" x="120" y="128.6" text-anchor="middle">C=1.0, no coef_</text>
<path class="lo" d="M120,140 L85,176" marker-end="url(#d092com)"/>
<rect class="bx" x="20" y="178" width="130" height="34" rx="5"/>
<text class="s mono" x="85" y="198.6" text-anchor="middle">fold 1: fit</text>
<path class="lo" d="M120,140 L240,176" marker-end="url(#d092com)"/>
<rect class="bx" x="175" y="178" width="130" height="34" rx="5"/>
<text class="s mono" x="240" y="198.6" text-anchor="middle">fold 2: fit</text>
<path class="lo" d="M120,140 L395,176" marker-end="url(#d092com)"/>
<rect class="bx" x="330" y="178" width="130" height="34" rx="5"/>
<text class="s mono" x="395" y="198.6" text-anchor="middle">fold 3: fit</text>
<text class="s m" x="240" y="234" text-anchor="middle">cross-validation: one fresh clone per fold</text>
<rect class="bxw" x="20" y="250" width="440" height="58" rx="5"/>
<text class="s" x="240" y="266.6" text-anchor="middle">if __init__ validates or changes C,</text>
<text class="s" x="240" y="282.6" text-anchor="middle">the copy no longer matches its params:</text>
<text class="s wa" x="240" y="298.6" text-anchor="middle">clone and set_params break</text>
</svg>
<figcaption>clone rebuilds the estimator from get_params alone, so learned state is dropped and __init__ must store params unchanged.</figcaption>
</figure>

## The single fact

ML class design is a contract about introspection: `__init__` stores params unchanged (dumb assigner), `fit` returns `self`, learned state uses trailing `_`, and the mixin/`BaseEstimator` combination gives `get_params`, `set_params`, `clone`, `fit_transform`, and `score` for free. Everything exists so `Pipeline`, `GridSearchCV`, and `clone` can work without knowing anything about your class.

## Source list

1. `sklearn-estimator-contract.md` — the custom estimator contract: BaseEstimator, mixins, `fit` returns self, `check_estimator`
2. `apxml-ml-oop.md` — inheritance for API compliance, composition for combining steps, the decision rule
3. `kubedojo-ml-api.md` — the three authoring rules, `get_params`/`set_params`, `clone` and the no-side-effects rule