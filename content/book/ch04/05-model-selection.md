# Model Selection

## Idea
No model wins every problem, so model selection is a process: start from a dumb baseline, add complexity only when it pays, tune hyperparameters smartly, validate honestly, and be able to explain the result.

## Picture
```mermaid
flowchart LR
  A["Dummy baseline"] --> B["Simple model: logistic regression"]
  B --> C["Complex models: RF, gradient boosting"]
  C --> D["Tune: random search or Optuna TPE"]
  D --> E["Honest validation: nested CV"]
  E --> F["Deployment constraints"]
  F --> G["Decide and document"]
  C -.-> H["Learning curves, AIC and BIC"]
  G -.-> I["Explain with SHAP"]
```

**TL;DR:** No single model wins every problem. Start with dumbest baseline. Add complexity only when data demands it. Grid search wastes compute budget — random search or Bayesian optimization (Optuna) finds better hyperparameters in fewer trials. AIC and BIC show when extra complexity earns keep. Learning curves diagnose underfitting vs overfitting. Nested cross-validation stops self-deception on performance. SHAP gives real explanation when someone asks "why did model say that?" Workflow: baseline → simple → complex → honest validation → deployment constraints → ship.

Jumping straight to fanciest model — neural nets, gradient boosting ensembles — before even checking histogram of target variable happens often. Costs plenty. Without baseline, score floats in space: no floor, no ceiling, no clue if model is good. Model selection not about most powerful algorithm. Model selection means understanding what data needs, then matching right tool to job.

**Model selection** means choosing algorithm, complexity level, and configuration for given problem. Sits at core of every ML workflow. Doing it right needs statistical reasoning, practical judgment, honest self-assessment. Field built strong tools for this — information-theoretic criteria like AIC and BIC, Bayesian search strategies, game-theory-based explanation methods.

## The Uncomfortable Truth

Before mechanics, face one hard fact. In 1997, David Wolpert and William Macready published theorem that broke comforting illusion. **No Free Lunch Theorem** proves, mathematically, that if you average over every possible dataset, no learning algorithm beats others. Algorithm that shines on some problems pays by doing worse on others.

Point feels like hearing no best restaurant exists. Question has no answer until you say what you want. Algorithm that crushes churn prediction may stumble on recommendation engine. Neural net that dominates image recognition may lose badly to logistic regression on tabular fraud dataset.

This fact frees you. Answer to "which model should I use?" always stays same: test on your data with honest evaluation. No universal answer exists. Real craft lives in model selection process.

Theorem has limit. We never see "every possible dataset." Real data has structure. Images have spatial correlations. Text has grammar. Tabular data has column relationships. Art means exploiting structure. Different algorithms exploit different structure. Reason we need process.

## A Toy Problem Worth Caring About

Need concrete problem. Imagine small real-estate startup building model. Goal: predict whether house sells within 30 days of listing. Dataset has 5,000 rows and 12 features: square footage, number of bedrooms, neighborhood crime rate, school rating, listing price, distance to downtown, lot size, year built, garage spaces, recent renovation (yes/no), previous days on market, and season listed.

Target is binary: sold within 30 days or not. About 35% of houses sell that fast. Problem not wildly imbalanced, but majority-class prediction ("not sold") already gives 65% accuracy. Keep that number. Soon matters a lot.

This toy problem follows whole section. Every concept gets tested on these 5,000 houses.

## Start With the Dumbest Thing That Could Work

Habit that separates time-wasters from shippers: **always start with baseline that requires zero intelligence.** For house-selling problem, dumbest predictor always says "not sold within 30 days" — majority class. It gets 65% right without looking at single feature.

```python
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
y_pred = baseline.predict(X_test)
print(f"Baseline accuracy: {accuracy_score(y_test, y_pred):.3f}")
# Baseline accuracy: 0.650
```

That 0.650 is floor. Spend week on feature engineering and complex model, get 0.660? Learned almost nothing. Get 0.850? Learned something real. Without baseline, you cannot tell which world you live in.

Teams skip this step often. Then spend weeks debugging pipeline that seems "performing well," only to find fancy model sits at baseline. Model learned nothing. Features told nothing. Thirty-second check would have exposed this on day one.

Baseline is sanity check. Also floor for judging complexity payoff. It sets denominator for asking how much each later model earns. Next question: when to reach for more.

## Earning Your Way to Complexity

After dummy baseline, try least complex real model you can think of. For house classification, that means logistic regression. Trains in under second. Gives coefficient for each feature — you can inspect numbers and see what model thinks matters. If listing price coefficient is large and negative, model says higher prices make quick sales less likely. Interpretable. Debuggable.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

simple_model = make_pipeline(StandardScaler(), LogisticRegression())
simple_model.fit(X_train, y_train)
y_pred = simple_model.predict(X_test)
print(f"Logistic Regression accuracy: {accuracy_score(y_test, y_pred):.3f}")
# Logistic Regression accuracy: 0.742
```

From 0.650 to 0.742. Real improvement. Model learns something. Next question: can we do better, and is extra cost worth it?

Random forest is natural next step. More complex. Harder to interpret. Captures non-linear relationships logistic regression misses. Then gradient boosting. Maybe neural net if data is large enough to justify it.

Think of model complexity like floors in building. Ground floor (baseline) is free. Each extra floor costs more, takes longer, and is harder to maintain. If most value sits on second floor (logistic regression), you do not need skyscraper. Pull toward fanciest tool is real. Resist it.

Rough guide. Saves wasted compute.

| **Dataset Size** | **Rows (rough)** | **Good Starting Models** | **Why** |
|---|---|---|---|
| **Small** | &lt; 1,000 | Logistic/Linear Regression, Naive Bayes, small decision trees | Few parameters — hard to memorize noise |
| **Medium** | 1K – 100K | Random Forest, Gradient Boosting (XGBoost, LightGBM) | Enough data to fit interactions without overfitting |
| **Large** | 100K+ | Deep learning, large gradient boosting ensembles | Enough data to justify millions of parameters |

Not law. Well-regularized neural net can work on 5K rows, and logistic regression can work on millions of rows if relationship is linear. But breaking this rule of thumb — like throwing transformer at 200 samples — usually ends badly. House dataset with 5,000 rows sits in gradient boosting sweet spot, but we earned that conclusion by trying simpler models first.

> **💡 The Feature-to-Sample Ratio**
>
> More features than samples? Even "simple" models can overfit. Common in genomics, NLP bag-of-words, wide survey data. Use aggressive regularization: Lasso, ElasticNet, or sparse SVMs. Rule of thumb: want at least 10–20 samples per feature for unregularized models. House dataset has 5,000 rows and 12 features — ratio about 400:1. Safe.

## The Knob-Turning Problem

Every model has knobs. Random forest has number of trees, max depth, minimum samples per leaf. Gradient boosting adds learning rate and subsample ratio. Neural net has layer sizes, dropout rate, optimizer choice, weight decay. These are **hyperparameters** — values you set *before* training starts, unlike parameters model learns from data during training.

Right hyperparameter values can change everything. Same algorithm can jump from mediocre to state-of-the-art from learning rate change alone. Wrong learning rate can make gradient boosting train for hours and spit out garbage. Right one can reach 95% of optimal performance in minutes.

How find good values? Three approaches, ordered by sophistication. Limitation of each one pushes you to next.

## Grid Search and Why It Wastes Your Time

First idea is intuitive: pick values for each hyperparameter, try every combination, keep best. If we tune gradient boosting on house dataset and try 4 values for n\_estimators, 3 for max\_depth, and 3 for learning\_rate, that gives 4 × 3 × 3 = 36 combinations. With 5-fold cross-validation, that means 180 model fits.

This is **grid search**. Thorough in one sense: it covers every grid intersection. Feels responsible — you tried every combination.

Grid search has obvious problem once you think about it. In most ML problems, one or two hyperparameters matter a lot and rest barely matter. For gradient boosting, learning rate usually dominates performance. Max depth matters some. Exact number of estimators past some threshold? Often matters little. Grid search does not know this. It spends equal budget on every axis, including useless ones.

Picture geometry. If you have 9-point grid over two dimensions and only horizontal axis matters, all 9 points give only 3 unique values on important axis. You spent 6 of 9 evaluations on duplicates along dimension that matters. Expensive redundancy.

## Random Search: The Lazy Genius

In 2012, Bergstra and Bengio published result that surprised many people: sampling hyperparameters at random from chosen distributions beats grid search in most practical cases. Paper showed 60 random trials works at least as well as grid search with 10 intervals per hyperparameter — often much better.

Reason is simple. If only learning rate matters much, and you run 60 random trials, you get 60 different learning rate values. Grid search with same budget may give only 4 or 5 unique learning rate values, because rest of budget gets burned on unimportant parameters. Random search does not waste trials on grid. It covers important dimensions more thoroughly by accident.

```python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from scipy.stats import uniform, randint

param_distributions = {
    "n_estimators": randint(50, 500),
    "max_depth": randint(2, 10),
    "learning_rate": uniform(0.001, 0.3),
    "subsample": uniform(0.6, 0.4),
    "min_samples_leaf": randint(1, 20), }

search = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_distributions,
    n_iter=100,        # 100 random combinations
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    random_state=42, )
search.fit(X_train, y_train)
print(f"Best AUC: {search.best_score_:.4f}")
print(f"Best params: {search.best_params_}")
```

For house dataset, 100 random trials takes few minutes and usually finds configurations that match or beat grid search with thousands of evaluations. Key detail: specify *distributions*, not lists. Use `uniform` for continuous parameters and `randint` for integers. For parameters where small values matter more, like learning rate, log-uniform is better — it samples more heavily from low end.

Random search has own limit. Each trial is independent. Trial 50 knows nothing about trials 1 through 49. If trial 12 found learning rates below 0.01 perform poorly, trial 50 may still waste time on 0.003. We are not learning from experiments. That should bother you. It does.

## Bayesian Optimization: Learning From Failures

What if each trial taught search where to go next? That is **Bayesian optimization**. After evaluating configuration, it updates probabilistic model — **surrogate model** — of objective function. Then it uses surrogate to pick next configuration, spending more time in promising regions and less time in regions that keep failing.

Most popular practical flavor is **TPE** — Tree-structured Parzen Estimators. It splits observed trials into two groups: good ones, usually top 20%, and bad ones. Then it fits density estimate for each group. Candidate configuration looks promising if it resembles good trials and not bad ones. Mathematically, it picks candidate that maximizes ratio l(x)/g(x), where l(x) is density of good trials and g(x) is density of bad ones.

TPE models P(x|y) instead of P(y|x). In plain words: it asks "given good outcome, what do parameters look like?" instead of "given these parameters, what outcome should we expect?" Feels backward at first. But this inversion helps TPE handle categorical parameters, conditional spaces, and high dimensions well. Traditional Gaussian Process Bayesian optimization works beautifully in low-dimensional continuous spaces, but struggles in messy mixed-type spaces common in real hyperparameter tuning.

Practical payoff: Bayesian optimization usually needs 2-5x fewer trials than random search to find equally good configurations. On house dataset, each gradient boosting cross-validation takes few seconds, so savings stay modest. On deep learning problem where each trial takes hour, cutting 200 trials to 50 saves days.

## Optuna: What Practitioners Actually Use

**Optuna** is tool most production ML teams reach for when they need hyperparameter optimization. It uses TPE by default, has clean Pythonic API, and supports feature that sets it apart from other tuning tools: **pruning**.

Pruning is early stopping for hyperparameter trials. As model trains, it reports intermediate performance, like validation loss after each epoch. Optuna's **MedianPruner** compares that value to median of all completed trials at same step. If current trial sits below median, Optuna kills it. No reason to wait 50 more epochs to confirm bad result.

```python
import optuna
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import GradientBoostingClassifier

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
    }
    model = GradientBoostingClassifier(**params, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    return scores.mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100, show_progress_bar=True)

print(f"Best AUC: {study.best_trial.value:.4f}")
print(f"Best params: {study.best_trial.params}")
```

After study finishes, Optuna gives something more valuable than best parameters: `plot_param_importances(study)`. This shows which hyperparameters actually mattered. If learning rate explains 80% of performance variance and subsample explains 2%, you know where to focus future effort — and which knobs to stop worrying about.

> **💡 Choosing a Search Strategy**
>
> - **3–4 hyperparameters, small search space:** Random search is enough — fast, no extra dependencies.
> - **5+ hyperparameters, large or conditional search space:** Optuna usually pulls ahead.
> - **Grid search:** Save it for final fine-tuning around known-good region, not exploration.
> - **Deep learning with expensive trials:** Optuna with pruning is mandatory — it can cut tuning time by 3-5x.

## Information Criteria: AIC and BIC

Cross-validation tells you how well model generalizes, but not whether added complexity is worth cost. Two models may have similar cross-validation scores, but one uses 3 parameters and other uses 30. Are extra 27 parameters earning keep, or memorizing noise?

**Information criteria** answer this with formula. **Akaike Information Criterion (AIC)** is AIC = 2k − 2 ln(L), where k is number of parameters and L is maximized likelihood. First term penalizes complexity. Second rewards goodness of fit. Lower AIC wins.

Use tiny example from house data. Suppose we fit two logistic regression models — one with all 12 features (k = 13 including intercept, log-likelihood = −1,420) and one with only 4 features (k = 5, log-likelihood = −1,445). Full model fits data better, meaning higher likelihood, but uses more parameters.

AIC for full model: 2(13) − 2(−1,420) = 26 + 2,840 = 2,866. AIC for reduced model: 2(5) − 2(−1,445) = 10 + 2,890 = 2,900. Full model wins by 34 points. Difference greater than 10 counts as strong evidence, so those extra 8 features earn keep here.

**Bayesian Information Criterion (BIC)** uses harsher penalty that grows with sample size: BIC = ln(n)·k − 2 ln(L). With n = 5,000, ln(5000) ≈ 8.5, so each parameter costs 8.5 instead of 2. BIC punishes complexity more aggressively, especially on large datasets. It usually prefers simpler models, which helps when goal is finding true underlying model, not squeezing out last bit of predictive accuracy.

Practical rule: use AIC when goal is prediction — you accept extra parameters if they help. Use BIC when goal is inference or understanding — you want simplest model that captures real signal. When they agree, confidence goes up. When they disagree, AIC says "extra complexity helps prediction" and BIC says "it may not reflect true structure." Both views matter.

Important limit: AIC and BIC assume models fit with maximum likelihood estimation. For tree-based models like random forests or gradient boosting, they do not apply directly. For those models, cross-validation stays primary tool.

## Learning Curves: Your Model's Diary

**Learning curve** is diagnostic tool worth learning early. It plots training score and validation score against number of training samples. Think X-ray for model health. Two minutes of plotting can save days of confused debugging.

How read it. If training and validation scores are both low and converge close together, model is **underfitting**. Too simple to capture patterns in data. More data will not help — you need more complex model or better features. Building analogy again: you are on floor that is too low, and more furniture changes nothing.

If training score is high but validation score is much lower — visible gap between curves — model is **overfitting**. It memorized training data but cannot generalize. Fix: more data if validation curve still climbs as you add samples, more regularization, or simpler model.

```python
from sklearn.model_selection import learning_curve
import numpy as np

train_sizes, train_scores, val_scores = learning_curve(
    GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42),
    X_train, y_train,
    cv=5,
    scoring="roc_auc",
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=-1, )

# Plot train_scores.mean(axis=1) and val_scores.mean(axis=1)
# against train_sizes to see the learning curve
```

For house dataset, if learning curve shows validation score still climbing at all 5,000 training samples, more data would help. If it plateaued, more data buys little — we need better features or different model. Check learning curves on every project. Takes two minutes. Saves many wrong turns.

## Nested Cross-Validation: The Honest Referee

Subtle trap catches many people. You use cross-validation to tune hyperparameters — inner loop — then report best cross-validation score as model performance. Sounds natural. Problem: you selected hyperparameters that won on those exact folds. You optimized for validation data. Reported performance is biased upward, sometimes by a lot.

**Nested cross-validation** fixes this with two loops. **Inner loop** handles hyperparameter tuning, using only training portion of each outer fold. **Outer loop** evaluates performance on held-out data that inner loop never saw and never influenced.

```python
from sklearn.model_selection import cross_val_score, GridSearchCV
inner_cv = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid={"max_depth": [3, 5, 7], "learning_rate": [0.01, 0.1]},
    cv=3,
    scoring="roc_auc", )

# Outer loop: evaluates the entire tuning process on truly held-out data
outer_scores = cross_val_score(inner_cv, X, y, cv=5, scoring="roc_auc")
print(f"Nested CV AUC: {outer_scores.mean():.4f} ± {outer_scores.std():.4f}")
```

Outer scores are honest estimate of how entire pipeline — including hyperparameter selection — will perform on new data. Inner CV score is always more optimistic. Gap between inner and outer shows how much performance is real versus selection bias. On small datasets, gap can reach 5 percentage points. Difference between "this model works" and "validation made broken model look good."

Limit: nested CV is expensive. With 5 outer folds and 3 inner folds, you fit 15x as many models. For quick iteration, regular cross-validation is fine. For final reported numbers — paper, manager, production justification — nested CV is honest answer.

## Explaining Yourself: SHAP

You picked gradient boosting for house dataset. It gets 0.87 AUC. Good. Then CEO asks: "Why did model predict house on Maple Street would sell slowly?" If answer is "model thinks so," trust is gone.

**SHAP** — SHapley Additive exPlanations — gives real answer. It comes from cooperative game theory idea called **Shapley values**, introduced by Lloyd Shapley in 1953. Core question: if group of players cooperated to produce outcome, how should credit be distributed fairly among them?

In our context, "players" are features and "outcome" is model prediction. For Maple Street house, SHAP might say: listing price pushed prediction toward "slow sale" by +0.15, school rating pushed toward "fast sale" by −0.08, distance to downtown pushed toward "slow sale" by +0.06, and so on. Sum of these contributions, plus baseline — average prediction — equals model prediction for that house.

Additivity property — baseline + sum of SHAP values = prediction — makes SHAP powerful. Not approximation. Exact decomposition. Every piece of prediction gets accounted for.

```python
import shap

model = GradientBoostingClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Global view: which features matter most across all houses?
shap.summary_plot(shap_values, X_test, feature_names=feature_names)

# Local view: why THIS prediction for the Maple Street house?
shap.force_plot(
    explainer.expected_value, shap_values[42],
    X_test.iloc[42], feature_names=feature_names
)
```

`summary_plot` is one of most information-dense visuals in ML explainability. Each row is feature. Each dot is data point. Horizontal position shows how much feature pushed prediction. Color shows feature value (red = high, blue = low). Patterns show up fast: high listing prices push toward slow sales, high school ratings push toward fast sales. One plot tells story of whole model.

Computing exact Shapley values is exponentially expensive — you would need model evaluation on every possible feature subset. SHAP makes this practical with clever approximations. **TreeSHAP** uses structure of tree-based models to compute exact values in polynomial time. **KernelSHAP** works on any model but uses slower sampling approach. For gradient boosting house model, TreeSHAP runs in seconds. For neural net, KernelSHAP may take minutes per prediction.

Lighter alternative when you do not need per-prediction explanations is **permutation importance**: shuffle one feature's values, measure performance drop. Big drop means important feature. It is model-agnostic and useful for quick sanity check. But it cannot tell you *why* specific house got its prediction — only SHAP does that.

## AutoML: Letting the Machine Choose

Reasonable question comes up: if model selection means trying algorithms and tuning hyperparameters, can we automate whole thing?

That is exactly what **AutoML** frameworks do. **Auto-sklearn** combines Bayesian optimization with meta-learning — memory of which algorithms worked on similar datasets before, then uses that to warm-start search. It also builds ensembles of top-performing models automatically. **FLAML** (from Microsoft) follows different philosophy: stay fast and lightweight, find good-enough model quickly instead of chasing last fraction of percent for hours.

Current rule of thumb: AutoML is excellent for building strong baseline quickly, exploring model types you might miss, and getting working model fast when team lacks deep ML expertise. Less useful when you must understand exactly why model was chosen, when constraints are unusual — custom loss functions, deployment size limits, latency requirements — or when data needs domain-specific preprocessing AutoML does not understand.

Biggest AutoML trap is black-box thinking. "Auto-sklearn picked stacking ensemble of 7 models" — fine, but do you know why? Can you explain it? Can you debug it when production fails? AutoML automates tedious parts. It does not replace understanding.

## When Simpler Models Win

Uncomfortable truth: simpler models win more often than state-of-the-art obsession suggests.

For tabular data — databases, CSV files, business analytics — gradient boosting (XGBoost, LightGBM, CatBoost) has dominated for years. Not controversial. Kaggle competitions, academic benchmarks, production systems — evidence is overwhelming. Deep learning on tabular data is active research area with promising results like TabNet and FT-Transformer, but practical rule stays same: gradient boosting first, neural nets only when you have specific reason like massive scale, multimodal inputs, or transfer learning from pretrained models.

Under few thousand rows, even gradient boosting can struggle. Linear models and small ensembles become best options. Logistic regression with good features will often beat neural net starving for data. Lesson worth relearning.

When latency matters — real-time bidding, high-frequency trading, edge devices — logistic regression that runs in microseconds beats 500-tree ensemble every time. Ensemble may be more accurate, but single matrix multiplication fits in L1 cache and forest of trees does not.

When regulator says "explain this decision," linear model can answer in one sentence: "Feature A contributed +0.3, Feature B contributed −0.2, baseline is 0.1, total is 0.2, above threshold of 0.15." Explaining neural net needs SHAP. Then you must explain SHAP to regulator. Then regulator must trust game-theory-based explanation of model they already distrust. Each extra layer adds skepticism.

When underlying relationship is approximately linear, nonlinear model adds variance without reducing bias. Like using rocket launcher to open jar. Check for nonlinearity before reaching for nonlinear models. Scatter plot takes 10 seconds and can save days.

> **💡 The Pragmatist's Rule**
>
> If simpler model lands within 1–2% of complex model's performance, ship simpler model. Debugging time, deployment complexity, and maintenance burden will cost far more than that 1–2% buys. Complexity has compound interest — it gets more expensive over time, not less.

## The Workflow That Actually Ships

Everything above comes together in sequence used on dozens of projects. Works in production, not only theory.

First, establish baseline. Fit `DummyClassifier` or `DummyRegressor`. Takes 30 seconds and gives floor. For house dataset, floor is 0.650 accuracy. If complex model cannot beat this, features are uninformative — fix data, not model.

Second, try simple models. Logistic regression, linear regression, single decision tree. They train in under second, stay interpretable, and are often surprisingly competitive. Our logistic regression got 0.742. That is first real benchmark.

Third, move to complex models. Random forest, gradient boosting, maybe SVM. Compare cross-validation scores against simple models. If improvement is marginal — say 0.5% AUC — think hard about whether complexity is worth it.

Fourth, validate honestly. Run nested cross-validation on top 2-3 candidates. Report mean and standard deviation. If two models sit within one standard deviation of each other, prefer simpler one. Use paired t-test or Wilcoxon signed-rank test if you need statistical confirmation that one is truly better.

Fifth, check deployment constraints. Must model predict in under 10ms? Fit in 500MB of RAM? Run on phone? Need human sign-off on every prediction? These constraints can eliminate best-performing model entirely. Better to learn now than after three months of productionizing.

Sixth, decide and document. Write down which models you tried, their scores, why you picked winner, and what tradeoffs you accepted. "Selected LightGBM (AUC 0.874 ± 0.012) over logistic regression (AUC 0.831 ± 0.015): 4-point improvement justified added complexity. LR remains fallback if interpretability requirements change." Future-you benefits.

> **⚠️ The Most Common Mistake**
>
> Skipping straight to complex models. Beginners jump to XGBoost or neural nets because tools feel exciting. Then they have no reference point for whether model is learning anything meaningful. Baseline takes 30 seconds and can save weeks of debugging fundamentally broken pipeline.

## Recall
1. Why must you always start with a baseline such as `DummyClassifier`?
2. Why does random search usually beat grid search with the same budget?
3. What is the difference between AIC and BIC, and when do you use each?
4. What property of SHAP values makes them an exact explanation of a prediction?

<details><summary>Answers</summary>

1. The baseline gives the floor. Without it a score floats in space, and you cannot tell if the fancy model learned anything (for the house data, the floor is 0.650 accuracy).
2. Usually only one or two hyperparameters matter much. Grid search wastes trials on duplicate values of the important axis, while random search tries a new value of every hyperparameter on each trial.
3. AIC = 2k − 2 ln(L); BIC = ln(n)·k − 2 ln(L), a harsher penalty that grows with sample size. Use AIC when the goal is prediction, BIC when the goal is inference or understanding.
4. Additivity: baseline (average prediction) plus the sum of SHAP values equals the model's prediction for that example.

</details>

## Related on BackpropBytes
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [04 Classical Machine Learning · Full syllabus](../syllabus/04-classical-machine-learning.html)
- [143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*](../topics/143-prereq-optimization-probability-statistics.html)
