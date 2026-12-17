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

### Source 2: apxml.com — OOP for custom ML components: inheritance and composition
**URL:** https://apxml.com/courses/advanced-python-programming-ml/chapter-6-custom-ml-estimators-transformers/composition-inheritance-ml-components
**Author:** apxml.com

- "Inheritance is primarily used for two purposes: 1. API Compliance... 2. Behavior Specialization."
- `BaseEstimator`: "default implementations for `get_params` and `set_params`, which are essential for model inspection, cloning, and hyperparameter tuning. Any parameter accepted by your `__init__` method should be an attribute with the exact same name."
- `TransformerMixin`: "inheriting from `TransformerMixin` automatically provides the `fit_transform` method."
- `ClassifierMixin`/`RegressorMixin`/`ClusterMixin`: "provides a default `score` method suitable for regression, classification, or clustering tasks."
- Composition: "Think of composition when your custom component needs to: 1. Combine Multiple Steps... 2. Wrap Existing Estimators/Transformers... 3. Manage Internal State or Resources." The `PreprocessingWrapper` composes `SimpleImputer` + `StandardScaler`, instantiating internals in `fit` so they reset when cloned.
- Decision rule: "Use Inheritance primarily for: Meeting the Scikit-learn API contract... Use Composition primarily for: Combining functionalities from multiple independent components, Wrapping existing components... Achieving greater flexibility and easier testing."

### Source 3: KubeDojo — the minimal transformer, three rules, `clone`
**URL:** https://kube-dojo.github.io/ai-ml-engineering/machine-learning/module-1.1-scikit-learn-api-and-pipelines/
**Author:** KubeDojo

- The `WinsorizeTransformer` example follows all three developer-guide rules.
- Rule 1: "`__init__` is a dumb assigner. It only stores the arguments. No validation, no logging, no derived computation."
- Rule 2: "`fit` returns `self`. This is what enables the chaining idiom `MyTransformer().fit(X).transform(X)` and what `Pipeline` relies on internally."
- Rule 3: "Learned state lives in trailing-underscore attributes."
- "Every estimator inherits two reflective methods from `BaseEstimator`... `get_params()` returns a dict of all constructor arguments... `set_params()` accepts keyword arguments and updates them, returning `self` for chaining... nested parameters via dot notation: `pipeline__clf__C`."
- "`clone` produces a copy of an estimator with the same hyperparameters but no fitted state. Cross-validation and grid search call `clone` on every fold... `clone` works by reading `get_params` and re-instantiating, which is exactly why `__init__` cannot mutate its arguments."

## The single fact

ML class design is a contract about introspection: `__init__` stores params unchanged (dumb assigner), `fit` returns `self`, learned state uses trailing `_`, and the mixin/`BaseEstimator` combination gives `get_params`, `set_params`, `clone`, `fit_transform`, and `score` for free. Everything exists so `Pipeline`, `GridSearchCV`, and `clone` can work without knowing anything about your class.

## Source list

1. `sklearn-estimator-contract.md` — the custom estimator contract: BaseEstimator, mixins, `fit` returns self, `check_estimator`
2. `apxml-ml-oop.md` — inheritance for API compliance, composition for combining steps, the decision rule
3. `kubedojo-ml-api.md` — the three authoring rules, `get_params`/`set_params`, `clone` and the no-side-effects rule