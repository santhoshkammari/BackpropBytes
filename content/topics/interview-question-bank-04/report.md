# Interview question bank: Part 04 Classical Machine Learning

**Part:** 04 Classical Machine Learning
**Type:** interview practice · 72 questions with short model answers
**Tags:** *(concept)* · *(math)* · *(coding)* · *(system design)*

This is a practice bank for Part 04. Every question here was written for this page - they are the kind of thing asked in ML interviews, not a copy of any list. Each one has a short model answer (the 30-second version you would say out loud) and a link to the topic, plus the long read where one is published, that explains it in full.

The bank follows the part's own sections: foundations, generalization, honest evaluation, data preparation, model selection, linear/probabilistic/kernel models, trees and ensembles, time series and survival, unsupervised learning, then system design and coding. Most Part 04 topic pages are not written yet, so a topic link lands on that topic's row on the [part page](../parts/04-classical-machine-learning.html); long reads are linked directly.

How to practice: read a question, answer it out loud, then read the answer. If you missed something, follow the link - that is the study part.

## Foundations and the workflow

### Q01. When should you *not* use machine learning? *(concept)*

**Answer.** When there is no repeated decision to automate, no data that carries signal, or no way to measure whether the output is right. A rule or a dashboard is cheaper when the logic is known and stable; ML earns its place when the pattern is too complex to write down, the problem repeats at volume, and errors are observable so the model can be corrected. Also avoid it when a wrong prediction has consequences you cannot absorb or audit.

**Explained in:** [What ML is](../parts/04-classical-machine-learning.html#t118) · [ML Overview & Workflow](../notes/ml-overview-workflow.html)

### Q02. Supervised, unsupervised, self-supervised, reinforcement - what separates them? Give a Part 04 example of each. *(concept)*

**Answer.** The signal separates them. Supervised learning uses labelled pairs (predict churn from labelled customers). Unsupervised learning uses structure alone (k-means, PCA). Self-supervised learning manufactures labels from the data itself (masked words, two views of the same image). Reinforcement learning learns from rewards earned by acting. Part 04 is almost entirely the first three; RL is a fourth family covered elsewhere in the curriculum.

**Explained in:** [What ML is](../parts/04-classical-machine-learning.html#t118)

### Q03. Walk me through a new ML project from problem to production. What do you do first, and what do you never skip? *(concept)*

**Answer.** First: formulate the decision the model supports and the metric that scores it - before touching data. Then collect and sanity-check data, split it (train/validation/test, respecting time and groups), explore, build a pipeline, and fit a dumb baseline. Iterate with cross-validation and error analysis, compare against the baseline, then lock the test set for one final estimate. Ship with monitoring, a rollback plan and a retraining trigger. Never skip the baseline and the honest split: without them you cannot tell a real gain from a leak.

**Explained in:** [The end-to-end workflow](../parts/04-classical-machine-learning.html#t119) · [Baselines and earning complexity](../parts/04-classical-machine-learning.html#t142)

### Q04. How do you choose the metric for a project? Give a case where accuracy is the wrong choice. *(concept)*

**Answer.** Start from the cost of each error type, not from a favourite metric: who pays for a false positive, who pays for a miss? Pick a metric that reflects that trade-off (recall for screening, precision for alerting, cost-weighted or F-beta in between), make sure it can be computed in production, and pair it with guardrails (latency, fairness slices, calibration). Example: 1% fraud - a constant "not fraud" scores 99% accuracy while catching nothing, so PR-AUC or precision at the review budget is the honest metric.

**Explained in:** [Choosing metrics & honest uncertainty](../parts/04-classical-machine-learning.html#t131) · [Classification metrics](../parts/04-classical-machine-learning.html#t129)

### Q05. What does the scikit-learn estimator API promise, and why does a Pipeline matter? *(concept)*

**Answer.** Every estimator exposes `fit`, then `predict` and/or `transform`; learned state lives in attributes ending with `_`, configuration in constructor arguments, and `get_params`/`set_params` let tools clone and tune it. That uniformity is why cross-validation, grid search and pipelines can treat a scaler, a model and a whole ensemble the same way. A `Pipeline` chains preprocessing and the final estimator as one object, and - the important part - refits each step inside every CV fold, so imputers, scalers and encoders never see the validation rows. It also gives you one object to tune, serialize and deploy.

**Explained in:** [The scikit-learn estimator API](../parts/04-classical-machine-learning.html#t120) · [Preprocessing pipelines](../parts/04-classical-machine-learning.html#t139)

### Q06. What does "no free lunch" actually say, and why is it not an argument against ML? *(math)*

**Answer.** Averaged uniformly over all possible target functions, every learning algorithm has the same expected off-training error - no learner beats random guessing when every problem is equally likely. Real problems are not uniform: they have structure (smoothness, locality, repeated patterns), and a model's inductive bias is the bet it makes about that structure. The theorem says no single model wins everywhere; it does not say learning is impossible. It is the reason you compare several models and a baseline on your data instead of trusting a favourite algorithm.

**Explained in:** [Learning theory: what learning can promise](../parts/04-classical-machine-learning.html#t121)

### Q07. What is the curse of dimensionality, and why does it hurt kNN? *(concept)*

**Answer.** Volume grows exponentially with dimension, so a fixed fraction of the data covers a vanishing share of each axis; keeping the same local density would need exponentially more points. Distances concentrate - nearest and farthest neighbours become almost equidistant - so "nearest" stops being informative and a distance-based vote degrades. Irrelevant features make it worse, because each one adds noise to the distance. Remedies: feature selection or embedding, distance-weighted voting, tree or approximate-NN indexes, or a model with a stronger inductive bias.

**Explained in:** [Learning theory: what learning can promise](../parts/04-classical-machine-learning.html#t121) · [k-nearest neighbors](../parts/04-classical-machine-learning.html#t151)

## Generalization: bias, variance, regularization, optimization

### Q08. State the bias-variance decomposition for squared error. *(math)*

**Answer.** For `y = f(x) + noise` with noise variance `σ²`:

`E[(y − f̂(x))²] = σ² + (E[f̂(x)] − f(x))² + Var(f̂(x))`

That is irreducible noise + bias² + variance. Flexible models trade bias for variance; the best complexity minimizes the sum. The decomposition is exact for squared loss; for 0/1 loss the story is similar but the algebra is different.

**Explained in:** [Bias-variance tradeoff](../parts/04-classical-machine-learning.html#t122) · [Bias-Variance & Overfitting](../notes/bias-variance-overfitting.html)

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Error against model complexity: bias squared falls, variance rises, the noise floor is flat, and the total is a U-shaped curve whose minimum sits in the middle.">
<line class="ln" x1="50" y1="30" x2="50" y2="205"/>
<line class="ln" x1="50" y1="205" x2="455" y2="205"/>
<text class="s m" x="16" y="26">error</text>
<text class="s m" x="252" y="242" text-anchor="middle">model complexity →</text>
<path class="la" d="M55,45 C140,140 260,180 450,192"/>
<path class="lo" d="M55,195 C160,188 300,130 450,40"/>
<path class="gr dash" d="M55,185 H450"/>
<path class="lw" d="M55,178 C120,120 180,105 240,118 C300,132 350,90 400,60 C420,48 435,44 450,42"/>
<text class="s ac" x="300" y="165">bias²</text>
<text class="s ok" x="330" y="95">variance</text>
<text class="s wa" x="115" y="122">test error</text>
<text class="s m" x="330" y="200">noise floor</text>
</svg>
<figcaption>Total error is bias squared plus variance plus noise. More complexity pushes bias down and variance up, so the best model is usually neither the simplest nor the most flexible.</figcaption>
</figure>

### Q09. Learning curves: train error is low and CV error is high. What is wrong, and what do you try?

**Answer.** That is overfitting - the train-validation gap is the variance. Try more data, stronger regularization, a simpler model, dropping noisy features, early stopping, or a better CV scheme (the gap can also come from a leaky split). If train and CV are both high and close, it is underfitting: more capacity, better features, less regularization. If CV is far lower than train (rare), suspect leakage or a non-representative split.

**Explained in:** [Bias-variance tradeoff](../parts/04-classical-machine-learning.html#t122) · [Regularization toolkit](../parts/04-classical-machine-learning.html#t123)

### Q10. Ridge regression: closed form, why it helps, and the Bayesian view. *(math)*

**Answer.** `β̂ = (XᵀX + λI)⁻¹Xᵀy` (the intercept is normally not penalized). Adding `λI` stabilizes the inverse when features are collinear, and shrinks coefficients toward zero - bias up, variance down, often much lower test error. Bayesian view: it is the MAP estimate with a Gaussian prior `β ~ N(0, τ²I)` and Gaussian noise `σ²`, with `λ = σ²/τ²`. `λ = 0` is OLS, `λ → ∞` pushes every coefficient to zero; choose `λ` by cross-validation.

**Explained in:** [Regularized linear models (OLS → Ridge → Lasso → ElasticNet)](../parts/04-classical-machine-learning.html#t146) · [Linear Models](../notes/linear-models.html)

### Q11. Why does Lasso produce exact zeros while ridge does not? *(math)*

**Answer.** Look at the constrained form: minimize SSE subject to `||β||₁ ≤ t` (a diamond) or `||β||₂ ≤ t` (a ball). The SSE contours are ellipses, and the diamond has corners on the axes, so first contact is often exactly at a corner - some coordinates are exactly zero. The ball is smooth, so contact is generically at a non-zero point; ridge only shrinks. That is why L1 selects features - and why with correlated features it picks one group member arbitrarily, while ElasticNet keeps them together.

**Explained in:** [Regularized linear models (OLS → Ridge → Lasso → ElasticNet)](../parts/04-classical-machine-learning.html#t146) · [Feature selection](../parts/04-classical-machine-learning.html#t138)

### Q12. What is double descent, and does it break bias-variance?

**Answer.** Test error often shows the classic U, then a spike at the interpolation threshold (the capacity at which the model can just fit the training data perfectly), then falls again in the over-parameterized regime. It refines the trade-off rather than breaking it: what matters is effective capacity and the implicit regularization of the optimizer (SGD, early stopping, solution norm), not parameter count alone. Practically you still tune on held-out data; the lesson is that "bigger than the data" is not automatically worse.

**Explained in:** [Beyond the classical U-curve](../parts/04-classical-machine-learning.html#t124)

### Q13. Batch vs mini-batch vs SGD, and what does the learning rate control? *(concept)*

**Answer.** Full batch computes the exact gradient on all data - one expensive, low-noise step. SGD uses one example - cheap, noisy, many steps. Mini-batch is the middle and is what GPUs do well; noise helps exploration but hurts at convergence. The learning rate is the step size: too big oscillates or diverges, too small crawls or stalls in flat regions. Schedules (warmup, decay, cosine) trade exploration for stability, and gradient accumulation simulates a larger batch when memory is short.

**Explained in:** [Loss & gradient-based optimization](../parts/04-classical-machine-learning.html#t125) · [ML Optimization](../notes/ml-optimization.html)

### Q14. Momentum, RMSprop, Adam, AdamW: what problem does each solve? *(concept)*

**Answer.** Momentum averages gradients over time (heavy ball): it dampens zig-zag and speeds along consistent directions. RMSprop divides each parameter's step by the running RMS of its gradients, giving a per-parameter scale that tames ill-conditioned losses. Adam combines both plus bias correction for the early steps. AdamW decouples weight decay from the adaptive step, so the L2 penalty is not divided by the gradient scale - it is the default for most non-vision training. SGD with momentum can still generalize better in vision; nothing is universal.

**Explained in:** [Loss & gradient-based optimization](../parts/04-classical-machine-learning.html#t125)

## Honest evaluation: splits, cross-validation, leakage, metrics

### Q15. Train, validation, test: what job does each do? What is test-set peeking?

**Answer.** Train fits parameters; validation (or CV folds) compares models, tunes hyperparameters and thresholds; test is touched once at the end for an honest estimate. Peeking is using the test score to choose anything - a model, a feature, a threshold - which leaks the test set into your decisions and makes the final number optimistic. If you must tune and still estimate honestly, use nested CV or keep a final untouched holdout.

**Explained in:** [Splitting the data](../parts/04-classical-machine-learning.html#t126) · [Cross-Validation](../notes/cross-validation.html)

### Q16. Why cross-validate, how do you pick k, and what is nested CV? *(concept)*

**Answer.** One split gives a high-variance estimate; k-fold rotates the holdout so every row is tested once and averages k estimates. k = 5 or 10 is standard (more folds = less bias, more compute; leave-one-out is the extreme - low bias, high variance, n fits). Repeat with different shuffles when data is small or noisy. Nested CV: an inner loop tunes, an outer loop scores the tuned procedure on held-out folds - the only honest estimate when the same data does both jobs.

**Explained in:** [Cross-validation](../parts/04-classical-machine-learning.html#t127) · [Cross-Validation](../notes/cross-validation.html)

### Q17. When must you use a time-based or group-based split? *(concept)*

**Answer.** Time-based whenever rows are ordered and the future is the target: a random split trains on tomorrow to predict yesterday, which inflates scores and cannot happen in production. Use walk-forward validation with a gap at least as long as the forecast horizon. Group-based whenever rows share an entity - patient, customer, document, session - because near-duplicates of the same entity in train and test leak. Keep each group entirely on one side.

**Explained in:** [Splitting the data](../parts/04-classical-machine-learning.html#t126) · [Cross-validation](../parts/04-classical-machine-learning.html#t127)

### Q18. Give three concrete leakage examples and how to prevent each. *(concept)*

**Answer.** (1) Preprocessing before the split - a scaler, imputer or target encoder fitted on train+test: fit inside the Pipeline within each fold. (2) Target-derived features - a `mean_spend_per_churn` column, or target encoding computed on all rows: use out-of-fold encoding or drop post-outcome columns. (3) Rows that are not independent - duplicates, the same patient on both sides, a shuffled time series: de-duplicate, or use GroupKFold / TimeSeriesSplit. Detection: adversarial validation, a suspiciously high CV score, one feature that dominates importance.

**Explained in:** [Data leakage](../parts/04-classical-machine-learning.html#t128) · [Preprocessing pipelines](../parts/04-classical-machine-learning.html#t139)

### Q19. Why is accuracy a trap with imbalanced classes? Define precision, recall and F1, and when to use each.

**Answer.** With 1% positives, "always negative" is 99% accurate and useless. Precision = TP/(TP+FP): of the cases you flagged, how many are right - use it when false alarms cost (spam, alerting). Recall = TP/(TP+FN): of the real cases, how many you caught - use it when misses cost (screening, fraud investigation). F1 is their harmonic mean, a single balanced number for rare-positive ranking; it ignores true negatives, which is usually right under imbalance. Always report the threshold, and use MCC when you want one number that accounts for all four cells.

**Explained in:** [Classification metrics](../parts/04-classical-machine-learning.html#t129) · [Evaluation Metrics](../notes/evaluation-metrics.html)

<figure class="dg">
<svg viewBox="0 0 460 230" role="img" aria-label="A two by two confusion matrix: true positives and false negatives on the positive row, false positives and true negatives on the negative row.">
<rect class="bx" x="130" y="30" width="140" height="70"/>
<rect class="bxo" x="270" y="30" width="140" height="70"/>
<rect class="bxw" x="130" y="100" width="140" height="70"/>
<rect class="bx" x="270" y="100" width="140" height="70"/>
<text class="s m" x="200" y="20" text-anchor="middle">predicted +</text>
<text class="s m" x="340" y="20" text-anchor="middle">predicted −</text>
<text class="s m" x="120" y="70" text-anchor="end">actual +</text>
<text class="s m" x="120" y="140" text-anchor="end">actual −</text>
<text class="s" x="200" y="60" text-anchor="middle">TP</text>
<text class="s m" x="200" y="82" text-anchor="middle">hit</text>
<text class="s" x="340" y="60" text-anchor="middle">FN</text>
<text class="s m" x="340" y="82" text-anchor="middle">miss</text>
<text class="s" x="200" y="130" text-anchor="middle">FP</text>
<text class="s m" x="200" y="152" text-anchor="middle">false alarm</text>
<text class="s" x="340" y="130" text-anchor="middle">TN</text>
<text class="s m" x="340" y="152" text-anchor="middle">correct reject</text>
</svg>
<figcaption>Precision is TP over TP plus FP (the left column); recall is TP over TP plus FN (the top row). The threshold slides the line between the columns.</figcaption>
</figure>

### Q20. ROC-AUC vs PR-AUC: what does each measure, and when does ROC-AUC flatter you?

**Answer.** ROC-AUC is the probability that a random positive gets a higher score than a random negative - threshold-free ranking quality. PR-AUC summarizes precision-recall across thresholds and starts at the positive prevalence. When positives are rare, the false-positive rate stays tiny even with many false positives (it is divided by a huge negative count), so ROC-AUC can look great while precision at any useful recall is poor. For rare events use PR-AUC (and quote the prevalence baseline), or precision at a fixed recall or alert budget.

**Explained in:** [Classification metrics](../parts/04-classical-machine-learning.html#t129) · [Evaluation Metrics](../notes/evaluation-metrics.html)

### Q21. What does it mean for a probability to be calibrated? How do you check and fix it? *(concept)*

**Answer.** Among all cases where the model says 0.8, about 80% should be positive. Check with a reliability diagram, the expected calibration error `ECE = Σ (n_b/N)·|acc_b − conf_b|`, and the Brier score. Fix it with Platt scaling (a logistic fit on held-out scores) or isotonic regression (monotone, more data-hungry), or by avoiding training tricks that distort probabilities (resampling, uncalibrated class weights). Calibration matters whenever probabilities feed decisions - thresholds, expected cost, risk bands - and not when you only rank.

**Explained in:** [Classification metrics](../parts/04-classical-machine-learning.html#t129) · [Beyond the mean: specialized targets](../parts/04-classical-machine-learning.html#t149)

### Q22. MAE, RMSE, R²: what does each tell you, and what is wrong with MAPE?

**Answer.** MAE is the average absolute error in target units - robust to outliers, and its minimizer is the median. RMSE is the square root of mean squared error - same units, punishes large errors, minimizes toward the mean, sensitive to outliers. R² = 1 − SSE/SST is the share of variance explained; it is comparable across datasets but can be negative on test. MAPE = mean |e|/|y| explodes when y is near zero, is undefined at zero, and is asymmetric: its optimum is biased toward forecasts that are too low. Use sMAPE or MASE for forecasts instead.

**Explained in:** [Regression & ranking metrics](../parts/04-classical-machine-learning.html#t130) · [Evaluation Metrics](../notes/evaluation-metrics.html)

## Data preparation and feature engineering

### Q23. MCAR, MAR, MNAR - what are they, and how does each change what you do? *(concept)*

**Answer.** MCAR: missingness is independent of everything - dropping rows is unbiased (but wasteful). MAR: it depends on observed values (income missing more for younger people) - multiple imputation/MICE is valid. MNAR: it depends on the missing value itself (high earners skip the income field) - no standard imputation is correct, so do a sensitivity analysis. In practice: measure missingness per column and per row, keep informative indicators, impute inside the pipeline (median, most-frequent, KNN, iterative), and never fit the imputer on test data.

**Explained in:** [Missing data](../parts/04-classical-machine-learning.html#t133) · [Data Cleaning & Feature Engineering](../notes/data-cleaning-feature-engineering.html)

### Q24. Which models need feature scaling, and which do not? Standard, min-max or robust?

**Answer.** Distance- and gradient-based models need it: kNN, SVM, k-means, PCA, regularized linear/logistic regression, neural nets. Trees and naive Bayes do not - splits depend on order, and NB counts probabilities. Standard (zero mean, unit variance) for roughly Gaussian features and anything using regularization; min-max for bounded inputs (images, neural nets); robust (median/IQR) when outliers would wreck the mean and standard deviation. Fit on train only, then transform test.

**Explained in:** [Outliers, scaling & skew](../parts/04-classical-machine-learning.html#t134)

### Q25. How do you decide whether an outlier is an error, a rare truth, or signal?

**Answer.** Investigate before deleting: is it a unit mix-up, a typo, a sensor spike (error), a genuinely rare but valid case, or exactly what you are trying to detect (fraud, failure)? Errors: fix or drop. Rare truth: keep, or winsorize if it dominates the loss. Signal: keep and consider an anomaly model. Test the impact by running with and without; prefer robust transforms or models (log, trees, Huber) over automatic deletion from a boxplot rule.

**Explained in:** [Outliers, scaling & skew](../parts/04-classical-machine-learning.html#t134) · [Anomaly detection](../parts/04-classical-machine-learning.html#t168)

### Q26. One-hot, ordinal, target encoding - when each, and how does target encoding leak? *(concept)*

**Answer.** One-hot for low-cardinality nominal values (interpretable; sparse as cardinality grows); ordinal for genuinely ordered categories, or integer codes for trees; target encoding for high cardinality, where one-hot would explode. But computing a category's mean target on the same rows leaks the label - especially for rare categories - and makes CV look great. Fix it by computing it out-of-fold inside the pipeline, smoothing toward the global mean `(mean·n + prior·k)/(n + k)`, and keeping a holdout. Use embeddings when there is lots of data per category.

**Explained in:** [Categorical encoding](../parts/04-classical-machine-learning.html#t135) · [Preprocessing pipelines](../parts/04-classical-machine-learning.html#t139)

### Q27. Class imbalance: when do you resample, when do you reweight, and when do you do nothing? *(concept)*

**Answer.** First check whether it actually hurts: if the model ranks well and you only need a ranking or a threshold, do nothing but pick the right metric (PR-AUC, recall at a budget) and calibrate. Reweighting (`class_weight`) changes the loss without touching the data - the first move, cheap and it keeps every row. Resample (oversample, SMOTE, undersample) when the minority is tiny and the model ignores it, but only on training folds, and expect calibration damage; undersampling throws data away. For extreme ratios, the anomaly-detection framing is often better.

**Explained in:** [Class imbalance](../parts/04-classical-machine-learning.html#t140)

### Q28. Filter, wrapper, embedded feature selection: trade-offs, and when is each worth it? *(concept)*

**Answer.** Filters score features independently of a model (variance, correlation, chi², ANOVA, mutual information): fast and model-agnostic, but blind to interactions. Wrappers search subsets with a model (forward selection, RFE): they capture interactions, but cost many fits and overfit the selection unless done inside CV. Embedded methods select while training (L1/Lasso, tree importance): efficient and model-aware. Whichever you use, run it inside the CV fold - selecting on the full dataset and then cross-validating is optimistic.

**Explained in:** [Feature selection](../parts/04-classical-machine-learning.html#t138) · [Feature Selection & Data Splitting](../notes/feature-selection-data-splitting.html)

### Q29. How do you detect drift in production, and when do you retrain? *(concept)*

**Answer.** Monitor three layers: inputs (per-feature PSI, KS, chi-square, missingness), outputs (score distribution, positive rate, calibration), and outcomes once labels arrive (AUC, MAE, calibration by band). Distinguish covariate shift, label shift and concept drift - they call for different fixes. Retrain on a trigger (metric drop beyond a threshold on enough labels, PSI above about 0.2 on important features) or on a schedule, and shadow-evaluate the new model before promoting it. Most incidents are data-quality failures, so alert on schema too.

**Explained in:** [Labels, validation & drift](../parts/04-classical-machine-learning.html#t141)

## Model selection, tuning and tracking

### Q30. What baseline do you build first, and why? *(concept)*

**Answer.** The dumbest thing that works: the majority class or the mean (DummyClassifier/DummyRegressor), the current business rule, and a plain logistic or linear model. It sets the floor - a complex model that cannot beat it out of sample has not earned its complexity - and it is a bug detector: if your GBDT crushes the baseline by 30 points on the first try, suspect leakage or a broken split before celebrating.

**Explained in:** [Baselines and earning complexity](../parts/04-classical-machine-learning.html#t142) · [Model Selection](../notes/model-selection.html)

### Q31. Grid vs random vs Bayesian search: when is each worth it? *(concept)*

**Answer.** Grid is exhaustive and simple, but cost grows exponentially with the number of hyperparameters - use it for 2-3 important knobs. Random search covers the space better when only a few dimensions matter (Bergstra & Bengio) and parallelizes trivially. Bayesian optimization (a GP surrogate plus an acquisition function such as expected improvement, or TPE) is worth it when one fit is expensive and the budget is small; Hyperband/BOHB add early stopping of bad trials. Whatever you use, tune inside CV and distrust a big jump on the validation set.

**Explained in:** [Hyperparameter search lineage](../parts/04-classical-machine-learning.html#t143)

### Q32. AIC vs BIC: what are they for, and how do they differ? *(math)*

**Answer.** Both compare models fitted to the same data with a likelihood plus a complexity penalty: `AIC = 2k − 2 ln L̂` and `BIC = k ln n − 2 ln L̂`; lower is better. AIC targets predictive performance (asymptotically efficient); BIC's heavier penalty (`ln n > 2` once n > 8) makes it consistent - it picks the true model if it is in the candidate set. Use AIC for prediction, BIC for explanation or for choosing the number of components (e.g. a GMM). Neither replaces out-of-sample validation.

**Explained in:** [Baselines and earning complexity](../parts/04-classical-machine-learning.html#t142) · [EM & Gaussian mixtures](../parts/04-classical-machine-learning.html#t166)

### Q33. What makes an experiment reproducible? *(concept)*

**Answer.** Version everything that defines the run: code (git), data (snapshot or hash), environment (lockfile or container), configuration (hyperparameters, seeds) and the exact split. Seed all sources of randomness (`numpy`, `random`, `PYTHONHASHSEED`) and record them; log metrics and artifacts per run (MLflow, W&B); save the model, not just the number. Then a teammate can re-run one command and get the same score - without that, a "result" is an anecdote.

**Explained in:** [Experiment tracking & reproducibility](../parts/04-classical-machine-learning.html#t144)

## Linear, probabilistic, neighbor and kernel models

### Q34. Derive the normal equation. When do you use gradient descent instead? What are OLS's assumptions? *(math)*

**Answer.** Minimize `||Xβ − y||²`; the gradient `2Xᵀ(Xβ − y) = 0` gives `XᵀXβ = Xᵀy`, hence `β = (XᵀX)⁻¹Xᵀy` when full rank. The cost is about `O(nd² + d³)` - fine for moderate d, hopeless for large n or d. Use gradient descent/SGD when n or d is huge, the data does not fit in memory, or you need online updates. Assumptions: linear in parameters, independent errors with mean zero and constant variance, no perfect collinearity; normality is only needed for exact confidence intervals and tests.

**Explained in:** [Linear regression](../parts/04-classical-machine-learning.html#t145) · [Linear Models](../notes/linear-models.html)

### Q35. Multicollinearity: why does it hurt, how do you detect it, and what do you do? *(concept)*

**Answer.** Correlated predictors make `XᵀX` nearly singular: coefficients become unstable with huge standard errors and can flip sign, though predictions may stay fine. Detect it with the correlation matrix, `VIF = 1/(1 − R²_j)` (above 5-10 is a flag) or the condition number. Fix it by dropping or combining redundant features, PCA, or ridge (which shrinks the unstable directions). It is mainly a problem for interpretation and inference, less for pure prediction.

**Explained in:** [Linear regression](../parts/04-classical-machine-learning.html#t145) · [Regularized linear models (OLS → Ridge → Lasso → ElasticNet)](../parts/04-classical-machine-learning.html#t146)

### Q36. Logistic regression: why log loss rather than squared error? How do you read a coefficient? *(concept/math)*

**Answer.** The model is `p = σ(wᵀx)`; log loss is the negative Bernoulli likelihood - the proper scoring rule for probabilities - and it is convex in w, with gradient `Xᵀ(p − y)/n`. Squared error on probabilities is non-convex in w and barely punishes confident mistakes. `exp(w_j)` is the odds ratio: a one-unit increase in `x_j` multiplies the odds by that factor, holding the others fixed. There is no closed form; use IRLS/Newton or L-BFGS.

**Explained in:** [Logistic regression](../parts/04-classical-machine-learning.html#t147) · [Linear Models](../notes/linear-models.html)

### Q37. What is a GLM? Its three components, and why does Poisson regression use a log link? *(concept)*

**Answer.** Random component (an exponential-family distribution: Normal, Bernoulli, Poisson...), systematic component `η = Xβ`, and link `g(μ) = η`. Poisson counts are non-negative with variance equal to the mean, so the log link keeps μ > 0 and makes effects multiplicative (rate ratios); an offset `log(exposure)` turns counts into rates. Logistic is Bernoulli + logit; linear regression is Normal + identity. Deviance generalizes residual sum of squares, and a dispersion check catches overdispersion (negative binomial is the usual fix).

**Explained in:** [Generalized linear models](../parts/04-classical-machine-learning.html#t148)

### Q38. Naive Bayes: what is "naive", why does it still work for text, and why smoothing? *(concept)*

**Answer.** It assumes features are conditionally independent given the class: `P(y|x) ∝ P(y)·Π P(x_i|y)`. That is false for words, yet the ranking often survives because the model has enormous bias and tiny variance - it needs little data and is hard to overfit with many features. Compute in log space to avoid underflow. Laplace add-α smoothing stops an unseen word in a class from zeroing the whole product; it is a small bias fix that makes the estimator usable. It is a good baseline, usually badly calibrated.

**Explained in:** [Naive Bayes](../parts/04-classical-machine-learning.html#t150) · [Simple Classifiers](../notes/simple-classifiers.html)

### Q39. kNN: why scale, what does the curse of dimensionality do, and what are the costs? *(concept)*

**Answer.** Distances are dominated by large-range features, so scale first. In high dimensions distances concentrate (all neighbours nearly equidistant), so a local vote stops being local and you need exponentially many points; irrelevant features make it worse. Training is free (lazy) and a query is `O(nd)` brute force; KD-trees and ball trees help in low d, approximate NN in high d. Tune k by CV, use an odd k for binary problems, and distance weighting helps when neighbours differ a lot.

**Explained in:** [k-nearest neighbors](../parts/04-classical-machine-learning.html#t151) · [Simple Classifiers](../notes/simple-classifiers.html)

### Q40. SVM: what is the margin, what does C control, what does the kernel trick buy, and what does γ do? *(concept/math)*

**Answer.** With the boundary `wᵀx + b = 0`, the distance between the support hyperplanes is `2/||w||`; hard margin is `min ½||w||² s.t. y_i(wᵀx_i + b) ≥ 1`. Soft margin adds slacks and `C`: large C punishes violations (low bias, high variance), small C allows a wider street (more regularized). The dual uses the data only through dot products, so replacing them with `K(x,x')` works in an implicit feature space - the RBF kernel is infinite-dimensional. γ sets the RBF width: large γ means each point influences only its neighbourhood (overfit), small γ is smooth (underfit). Scale features; training is roughly O(n²)-O(n³), so not for huge n.

**Explained in:** [Support vector machines](../parts/04-classical-machine-learning.html#t152) · [Support Vector Machines](../notes/support-vector-machines.html)

## Trees and ensembles

### Q41. CART: how does it choose a split? Gini vs entropy. How is a regression tree different? *(concept/math)*

**Answer.** It greedily scans every feature and candidate threshold, picking the split that most decreases impurity, weighted by child size. Gini = `1 − Σ p_k²` is the default (cheap, no log); entropy = `−Σ p_k log p_k` gives information gain and slightly more balanced trees. For regression the criterion is weighted MSE (variance) in the children, and each leaf predicts its mean. It is greedy and axis-aligned: locally optimal, not globally, and a diagonal boundary needs many steps to approximate.

**Explained in:** [Decision trees](../parts/04-classical-machine-learning.html#t153) · [Decision Trees](../notes/decision-trees.html)

### Q42. Why does a single tree overfit, and how does pruning help?

**Answer.** It grows until leaves are pure, fitting noise; it is high-variance - resampling the data gives a different tree. Pre-pruning stops early (`max_depth`, `min_samples_leaf`) but may miss useful interactions; cost-complexity post-pruning grows fully, then minimizes `R_α(T) = R(T) + α|T|`, with α chosen by CV, cutting branches that do not pay for their complexity. In practice a pruned tree is a weak learner - which is why bagging and boosting exist.

**Explained in:** [Decision trees](../parts/04-classical-machine-learning.html#t153) · [Decision Trees](../notes/decision-trees.html)

### Q43. Bagging vs random forest: what extra randomness, why, and what is OOB?

**Answer.** Bagging trains on bootstrap samples and averages - variance falls, bias is unchanged. Random forest adds a random feature subset at each split, which decorrelates the trees: for tree errors with variance σ² and correlation ρ, `Var(average) = ρσ² + (1−ρ)σ²/B`, so decorrelation lowers the floor that more trees cannot fix. OOB: each bootstrap leaves out about `(1−1/n)^n → e⁻¹ ≈ 36.8%` of rows; predicting each row with the trees that never saw it gives a free validation score and permutation-style importance.

**Explained in:** [Bagging → random forest](../parts/04-classical-machine-learning.html#t154) · [Ensemble Methods](../notes/ensemble-methods.html)

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="Top row: bagging trains trees independently and averages them. Bottom row: boosting chains trees, each fitting the errors left by the previous ones, and sums them.">
<defs><marker id="bo1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="32">bagging</text>
<rect class="bx" x="90" y="14" width="56" height="26" rx="4"/><text class="s" x="118" y="32" text-anchor="middle">T1</text>
<rect class="bx" x="160" y="14" width="56" height="26" rx="4"/><text class="s" x="188" y="32" text-anchor="middle">T2</text>
<rect class="bx" x="230" y="14" width="56" height="26" rx="4"/><text class="s" x="258" y="32" text-anchor="middle">T3</text>
<path class="ln" d="M286,27 H320" marker-end="url(#bo1)"/>
<text class="s" x="328" y="32">average</text>
<text class="s m" x="16" y="92">boosting</text>
<rect class="bx" x="90" y="74" width="56" height="26" rx="4"/><text class="s" x="118" y="92" text-anchor="middle">T1</text>
<path class="ln" d="M146,87 H160" marker-end="url(#bo1)"/>
<rect class="bx" x="160" y="74" width="56" height="26" rx="4"/><text class="s" x="188" y="92" text-anchor="middle">T2</text>
<path class="ln" d="M216,87 H230" marker-end="url(#bo1)"/>
<rect class="bx" x="230" y="74" width="56" height="26" rx="4"/><text class="s" x="258" y="92" text-anchor="middle">T3</text>
<path class="ln" d="M286,87 H320" marker-end="url(#bo1)"/>
<text class="s" x="328" y="92">sum</text>
<text class="s m" x="16" y="136">bagging: trees never see each other, then vote.</text>
<text class="s m" x="16" y="158">boosting: T2 fits what T1 got wrong, T3 fits what T1 + T2 got wrong.</text>
</svg>
<figcaption>Bagging is parallel and averages away variance; boosting is sequential and keeps reducing bias, which is why a boosted forest can overfit if you keep adding trees.</figcaption>
</figure>

### Q44. AdaBoost vs gradient boosting: how do they differ? *(concept)*

**Answer.** AdaBoost reweights examples - misclassified ones get more weight - and adds weighted stumps with `α_t = ½ ln((1−ε_t)/ε_t)`; it is gradient boosting under exponential loss. Gradient boosting fits each new tree to the negative gradient (pseudo-residuals) of any differentiable loss and adds it with shrinkage ν, so it covers log loss, Huber, quantile, ranking and so on. Modern GBDTs add subsampling, depth limits and explicit regularization (λ on leaf values, γ per leaf).

**Explained in:** [Boosting lineage (AdaBoost → GBM → XGBoost → LightGBM → CatBoost → tabular FMs)](../parts/04-classical-machine-learning.html#t155) · [Ensemble Methods](../notes/ensemble-methods.html)

### Q45. XGBoost vs LightGBM vs CatBoost in one line each. *(concept)*

**Answer.** XGBoost: regularized second-order objective (`γT + ½λΣw²`) with exact or histogram split finding, sparsity-aware missing handling and a mature ecosystem. LightGBM: histogram binning, leaf-wise growth, GOSS (sample high-gradient rows) and EFB (bundle sparse features) - usually the fastest on big data, but watch overfitting from leaf-wise depth. CatBoost: ordered target statistics and ordered boosting for categorical features plus symmetric trees - strong defaults, less tuning, good with many categories. All three are gradient-boosted trees.

**Explained in:** [Boosting lineage (AdaBoost → GBM → XGBoost → LightGBM → CatBoost → tabular FMs)](../parts/04-classical-machine-learning.html#t155) · [Ensemble Methods](../notes/ensemble-methods.html)

### Q46. Feature importance: what is wrong with impurity importance, and when do you use permutation or SHAP?

**Answer.** Mean decrease in impurity is computed on training data, is biased toward continuous and high-cardinality features, and says nothing about out-of-sample effect - noise features can rank high. Permutation importance on held-out data measures the actual score drop when a feature is shuffled: model-agnostic, but expensive, and correlated features share the credit. SHAP gives per-prediction additive attributions with consistency properties - best for explaining individual decisions, still not causal.

**Explained in:** [Bagging → random forest](../parts/04-classical-machine-learning.html#t154) · [Stacking & ensembles in production](../parts/04-classical-machine-learning.html#t156)

### Q47. Stacking: how do you train it without leakage, and when is it worth it?

**Answer.** Use out-of-fold predictions from each base model as meta-features (never in-sample predictions), fit the meta-learner on those, and keep the base models trained on all data for final predictions - repeating the fold structure at the meta level avoids a second leak. It is worth it in competitions where 0.5-1% decides a prize; in production it triples complexity, latency and maintenance for a gain that often evaporates under drift. Default: don't.

**Explained in:** [Stacking & ensembles in production](../parts/04-classical-machine-learning.html#t156) · [Ensemble Methods](../notes/ensemble-methods.html)

## Time series and survival

### Q48. Why is random cross-validation wrong for time series, and what replaces it? *(concept)*

**Answer.** It trains on the future to predict the past - impossible in production - and assumes exchangeable rows, which a series is not. Use chronological evaluation instead: walk-forward or expanding-window validation (TimeSeriesSplit), or rolling-origin backtests with a gap at least as long as the horizon, so features at time t only use data up to t. Fit all preprocessing on the past window only, compare against naive baselines, and score the whole path rather than one lucky split.

**Explained in:** [Honest evaluation & production](../parts/04-classical-machine-learning.html#t159) · [The ML reframe](../parts/04-classical-machine-learning.html#t158) · [Time Series Forecasting](../notes/time-series-forecasting.html)

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Walk-forward validation with three folds: each training window ends before its validation window, and both windows move forward in time.">
<text class="s m" x="20" y="18">time →</text>
<text class="s m" x="20" y="52">fold 1</text>
<rect class="bxa" x="80" y="32" width="120" height="26" rx="4"/>
<rect class="bxo" x="208" y="32" width="50" height="26" rx="4"/>
<text class="s" x="140" y="50" text-anchor="middle">train</text>
<text class="s" x="233" y="50" text-anchor="middle">val</text>
<text class="s m" x="20" y="102">fold 2</text>
<rect class="bxa" x="80" y="82" width="180" height="26" rx="4"/>
<rect class="bxo" x="268" y="82" width="50" height="26" rx="4"/>
<text class="s" x="170" y="100" text-anchor="middle">train</text>
<text class="s" x="293" y="100" text-anchor="middle">val</text>
<text class="s m" x="20" y="152">fold 3</text>
<rect class="bxa" x="80" y="132" width="240" height="26" rx="4"/>
<rect class="bxo" x="328" y="132" width="50" height="26" rx="4"/>
<text class="s" x="200" y="150" text-anchor="middle">train</text>
<text class="s" x="353" y="150" text-anchor="middle">val</text>
<text class="s m" x="80" y="184">the training window only ever grows to the left of its validation window</text>
</svg>
<figcaption>Walk-forward validation: every validation block comes strictly after the data used to train on it, exactly like production.</figcaption>
</figure>

### Q49. Stationarity, ACF/PACF, ARIMA(p,d,q): what is each term? *(concept)*

**Answer.** Stationarity means constant mean, variance and autocovariance over time - many models assume it. ACF is correlation with lag k; PACF is the direct correlation at lag k after removing shorter lags. AR(p) regresses on p past values, MA(q) on q past errors, and I(d) differences d times to remove trend or nonstationarity. Guidelines: d from a stationarity test (ADF) or one differencing, p from the PACF cutoff, q from the ACF cutoff; seasonal terms for period-m cycles. Check the residual ACF - leftover structure means the model is missing something.

**Explained in:** [Classical statistical forecasting](../parts/04-classical-machine-learning.html#t157) · [Time Series Forecasting](../notes/time-series-forecasting.html)

### Q50. The ML reframe: how do you turn forecasting into supervised learning? What is the tree extrapolation trap? *(concept)*

**Answer.** Build a design matrix with lagged targets, rolling statistics, calendar features and exogenous variables; the label is `y_{t+h}`; keep the time order in CV. Choose recursive (one model, feed predictions back), direct (one model per horizon) or multi-output. The trap: trees predict a constant outside the training range, so they cannot extrapolate a trend - detrend first (model the difference, or add a linear/seasonal-naive component) or the forecast flattens at the last level.

**Explained in:** [The ML reframe](../parts/04-classical-machine-learning.html#t158) · [Time Series Forecasting](../notes/time-series-forecasting.html)

### Q51. How do you score a forecast? Baselines and MASE. *(math)*

**Answer.** Always beat naive (last value) and seasonal naive (same period last season) before anything else. Use MAE/RMSE per series, and scale-free metrics to compare across series: MASE divides the mean absolute forecast error by the in-sample MAE of the seasonal-naive forecast, so 1 means as good as naive and below 1 is better - and it stays defined when the series hits zero, unlike MAPE. Aggregate only comparable series, and check residual autocorrelation, not just the score.

**Explained in:** [Honest evaluation & production](../parts/04-classical-machine-learning.html#t159) · [Classical statistical forecasting](../parts/04-classical-machine-learning.html#t157)

### Q52. Survival analysis: what is censoring, what does Kaplan-Meier show, and how do you read a Cox hazard ratio? *(concept)*

**Answer.** Censoring: for some subjects you only know the event had not happened by the last follow-up - they are still at risk, not "no event forever". Kaplan-Meier is the non-parametric product-limit curve `Ŝ(t) = Π (1 − d_i/n_i)` over event times, and the log-rank test compares groups. Cox proportional hazards models `h(t|x) = h₀(t)·exp(βᵀx)` - semiparametric, with the baseline hazard left unspecified. `HR = exp(β_j)`: a one-unit increase multiplies the hazard by HR, so HR > 1 means the event comes faster. It assumes proportional hazards - check with Schoenfeld residuals.

**Explained in:** [Survival analysis](../parts/04-classical-machine-learning.html#t160)

## Unsupervised and representation learning

### Q53. k-means: what objective does Lloyd minimize, why does it converge, and why k-means++? *(concept/math)*

**Answer.** It minimizes inertia, `Σ_i ||x_i − μ_{c(i)}||²`. Alternating the assignment step (each point to its nearest centroid) and the update step (each centroid to its cluster mean) never increases the objective, and with finitely many partitions it converges - to a local optimum. Each iteration is `O(nkd)`; it assumes roughly spherical, similar-size clusters, and is sensitive to scaling, outliers and initialization. k-means++ samples initial centers with probability proportional to `D(x)²`, which lowers expected inertia and reduces the variance between runs.

**Explained in:** [Clustering foundations & k-means](../parts/04-classical-machine-learning.html#t161) · [Clustering](../notes/clustering.html)

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="The k-means loop: assign each point to its nearest centroid, move each centroid to the mean of its points, and repeat until the labels stop changing.">
<defs><marker id="km1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="16" y="50" width="130" height="56" rx="6"/>
<text class="s" x="81" y="74" text-anchor="middle">assign points</text>
<text class="s m" x="81" y="92" text-anchor="middle">to nearest centroid</text>
<rect class="bxa" x="180" y="50" width="130" height="56" rx="6"/>
<text class="s" x="245" y="74" text-anchor="middle">move centroids</text>
<text class="s m" x="245" y="92" text-anchor="middle">to the mean of members</text>
<rect class="bxo" x="344" y="50" width="120" height="56" rx="6"/>
<text class="s" x="404" y="74" text-anchor="middle">labels stable?</text>
<text class="s m" x="404" y="92" text-anchor="middle">then stop</text>
<path class="ln" d="M146,78 H180" marker-end="url(#km1)"/>
<path class="ln" d="M310,78 H344" marker-end="url(#km1)"/>
<path class="ln dash" d="M404,106 V150 H81 V106" marker-end="url(#km1)"/>
<text class="s m" x="240" y="166" text-anchor="middle">no - repeat</text>
</svg>
<figcaption>One Lloyd iteration: assign, update. Inertia can only fall, so the loop converges - the only question is which local optimum the initialization picked.</figcaption>
</figure>

### Q54. How do you choose k, and how do you evaluate clustering without labels? *(concept)*

**Answer.** Elbow on inertia (it always falls with k - look for the bend), silhouette (peak), the gap statistic, Calinski-Harabasz/Davies-Bouldin, and stability across seeds and subsamples. Without labels there is no ground truth, and internal metrics encode their own geometry assumptions (silhouette favours compact spherical clusters, so k-means wins by construction) - visualize, check stability, and validate with domain use. With labels: ARI, NMI, V-measure.

**Explained in:** [Evaluating clusters](../parts/04-classical-machine-learning.html#t164) · [Clustering](../notes/clustering.html)

### Q55. DBSCAN vs HDBSCAN: parameters, strengths, failures. *(concept)*

**Answer.** DBSCAN(ε, min_samples): core points have at least min_samples points (including themselves) within ε; clusters are density-connected components; the rest is noise. It finds arbitrary shapes, needs no k, and has a natural noise notion - but one global ε fails when density varies, and the parameters are hard to set in high dimensions. HDBSCAN builds a mutual-reachability graph over all ε and extracts the most stable clusters: only min_cluster_size/min_samples, varying density, soft membership and outlier scores. It is the modern default; both struggle in high dimension.

**Explained in:** [Density-based lineage (DBSCAN → OPTICS → HDBSCAN)](../parts/04-classical-machine-learning.html#t162) · [Clustering](../notes/clustering.html)

### Q56. Hierarchical clustering: what do linkage criteria mean, and why is Ward the default? *(concept)*

**Answer.** Agglomerative clustering repeatedly merges the closest pair according to a linkage: single (minimum pairwise distance - can chain long clusters), complete (maximum - compact but outlier-sensitive), average, and Ward (the merge that increases within-cluster variance least). Ward produces compact, roughly spherical clusters under Euclidean distance, hence the default. You get a dendrogram and can cut it at any height - no k needed - at the cost of `O(n²)` time and memory naive, so it is for tens of thousands of points, not millions.

**Explained in:** [Hierarchical, spectral & other clusterers](../parts/04-classical-machine-learning.html#t163) · [Clustering](../notes/clustering.html)

### Q57. GMM and EM: E step, M step, why k-means is a special case, and choosing k. *(math)*

**Answer.** `p(x) = Σ π_k N(x|μ_k, Σ_k)`. E step: responsibilities `r_ik = π_k N(x_i|μ_k,Σ_k) / Σ_j ...`. M step: `π_k = mean(r_k)`, `μ_k = Σ r x / Σ r`, `Σ_k` = the weighted covariance. Each step increases the likelihood (an ELBO argument proves it). k-means is the limit of equal spherical covariance with hard 0/1 responsibilities and uniform weights. Choose k by BIC (or AIC); watch the singularity trap - a component collapsing onto one point sends the likelihood to infinity, so regularize the covariances.

**Explained in:** [EM & Gaussian mixtures](../parts/04-classical-machine-learning.html#t166) · [EM Algorithm & Gaussian Mixtures](../notes/em-algorithm-gaussian-mixtures.html)

### Q58. PCA: what does it maximize, how is it computed, when must you standardize, and how many components? *(concept/math)*

**Answer.** It finds orthogonal directions of maximum variance - equivalently the best linear reconstruction in squared error. Compute it from the covariance eigendecomposition or the SVD of the centered matrix (`X = UΣVᵀ`: axes `V`, scores `UΣ`); the explained variance ratio is `λ_j/Σλ`. Always center; standardize when features have different units or scales, or the largest-variance feature dominates. Choose k by scree/elbow, 90-95% variance, or downstream CV. It is linear and unsupervised - it may throw away exactly the small-variance direction that separates classes, and outliers can own a component.

**Explained in:** [Dimensionality reduction (PCA → manifold learning → t-SNE → UMAP)](../parts/04-classical-machine-learning.html#t167) · [Dimensionality Reduction](../notes/dimensionality-reduction.html)

### Q59. t-SNE vs UMAP: what do they preserve, and what must you never do with them? *(concept)*

**Answer.** t-SNE matches neighbour probabilities (Gaussian in high dimension, heavy-tailed t in the low dimension, with perplexity setting the effective neighbourhood size) by minimizing KL - it preserves local structure. UMAP builds a fuzzy nearest-neighbour graph and optimizes a low-dimensional layout - faster, and typically preserves more global structure; `n_neighbors` and `min_dist` set locality and packing. Never read axis values, cluster sizes or distances between clusters, compare plots across runs, or feed the coordinates to a downstream model as features: these are visualization tools, not representations.

**Explained in:** [Dimensionality reduction (PCA → manifold learning → t-SNE → UMAP)](../parts/04-classical-machine-learning.html#t167) · [Dimensionality Reduction](../notes/dimensionality-reduction.html)

### Q60. Anomaly detection: one-class SVM vs isolation forest vs LOF - and how do you evaluate with few labels? *(concept)*

**Answer.** One-class SVM: a kernel boundary around normal data (`ν` bounds the outlier fraction; scale-sensitive). Isolation forest: anomalies get isolated in fewer random splits, scored `s = 2^(−E[h]/c(n))` - fast, no distance metric, good in high dimension. LOF: compares local density to the neighbours' (above 1 means outlier) - catches local anomalies but is roughly `O(n²)` and k-sensitive. With few labels: evaluate on a labelled sample with PR-AUC and precision at the alert budget, inspect the top-k manually, and never tune the threshold on the same labels you report.

**Explained in:** [Anomaly detection](../parts/04-classical-machine-learning.html#t168) · [Anomaly Detection](../notes/anomaly-detection.html)

### Q61. What makes a representation useful, and what is linear probing? *(concept)*

**Answer.** Compactness, disentanglement (separate factors), invariance to nuisance transformations, and linear separability of downstream concepts. Self-supervised learning builds a pretext task - masked prediction, or contrastive pairs (SimCLR: two augmented views as positive, others negative; BYOL/DINO do it without negatives) - and the encoder learns without labels. Linear probing evaluates it: freeze the encoder, fit a simple linear classifier on its features; a good probe means the concept is linearly readable, which separates representation quality from classifier capacity.

**Explained in:** [Self-supervised & representation learning](../parts/04-classical-machine-learning.html#t170) · [Unsupervised Learning (long read)](../notes/unsupervised-learning-nice-to-know-unsupervised-learning.html)

## System design

### Q62. Design a churn prediction system end to end. *(system design)*

**Answer.** Start from the decision: who gets a retention offer, what a churn label means (no activity for 60 days?), and the metric (precision at the offer budget or uplift, not just AUC). Features are point-in-time - only data before the churn window - from tenure, usage trend, support tickets, contract and billing; the label is "churned within the horizon", with still-active customers censored rather than negative. Baseline: logistic regression (interpretable, calibrated); then a GBDT, calibrated, with the threshold set by offer cost vs saved revenue. Validate with time-based CV and backtest on past campaigns. Serve nightly batch scores from a feature store (the same features as training), monitor drift and calibration with delayed labels, and evaluate the offers with an A/B test - an offer changes churn, so observed churn is not the model's score.

**Explained in:** [The end-to-end workflow](../parts/04-classical-machine-learning.html#t119) · [Labels, validation & drift](../parts/04-classical-machine-learning.html#t141) · [Classification metrics](../parts/04-classical-machine-learning.html#t129)

### Q63. Design fraud detection: extreme imbalance, latency, delayed feedback. *(system design)*

**Answer.** Real-time scoring in the payment path (under 100 ms) with rules for hard blocks and a model for the risk score; the costs differ wildly between a false decline (angry customer) and a miss (loss). Features: amount vs history, velocity, merchant category, device, geo, and point-in-time aggregates - no future information. Labels are delayed and partial (chargebacks arrive weeks later; most rows are just "no report yet"), so use a labelled sample, the rule engine's decisions as weak labels, and treat unknown as unknown. Model: GBDT or logistic on aggregates, calibrated, thresholded by expected cost; judge by PR-AUC and precision at the review capacity, not accuracy. Operate a human review queue whose decisions become new labels, monitor drift, and expect traffic to adapt adversarially.

**Explained in:** [Class imbalance](../parts/04-classical-machine-learning.html#t140) · [Classification metrics](../parts/04-classical-machine-learning.html#t129) · [Labels, validation & drift](../parts/04-classical-machine-learning.html#t141)

### Q64. Design demand forecasting for 10,000 SKUs. *(system design)*

**Answer.** Clarify horizon, granularity (SKU × store × week) and the decision it feeds (replenishment, staffing). Data: sales history, promotions, price, holidays, stockouts - a zero day may be "out of stock", not "no demand", so censor or impute. Baseline: seasonal naive per series, then a global LightGBM on lag/calendar/price features (global models win when many series are short) or ARIMA/ETS per series where history is long. Backtest with walk-forward and the real horizon gap; score with MASE/WAPE and the business cost (holding vs stockout). Production: nightly batch, hierarchical reconciliation from SKU to category, monitors for residuals and drift, a retrain cadence, and a human override for promotions.

**Explained in:** [Classical statistical forecasting](../parts/04-classical-machine-learning.html#t157) · [Honest evaluation & production](../parts/04-classical-machine-learning.html#t159) · [Time Series Forecasting](../notes/time-series-forecasting.html)

### Q65. Design a recommendation baseline (candidates + ranking) and how you evaluate it. *(system design)*

**Answer.** Two stages: candidate generation (popularity, item-item or ALS collaborative filtering, content similarity for cold start), then ranking (GBDT or logistic with user, item and context features). Offline, evaluate candidates with Recall@k and the ranker with NDCG@k/MAP on temporal splits - not random ones - and always include a popularity baseline. Then go online: A/B on clicks and retention with guardrails. Pitfalls: popularity bias, position bias, and the feedback loop (logs come from the old policy); interleaving or counterfactual evaluation helps before a full test. Precompute candidates, keep the latency budget, and fall back to popular when unsure.

**Explained in:** [Regression & ranking metrics](../parts/04-classical-machine-learning.html#t130) · [The end-to-end workflow](../parts/04-classical-machine-learning.html#t119)

### Q66. How do you A/B test a model launch? Guardrails and pitfalls. *(system design)*

**Answer.** Before the test: define the primary metric, guardrails (latency, error rate, revenue, fairness slices), the MDE and sample size from a pilot variance, and the unit of randomization (user, session, account). Run an SRM check, cover the full business cycle, and pre-register the analysis. Pitfalls: peeking and stopping early, many metrics without correction, novelty effects, interference between units, and optimizing a proxy that moves while the business does not. Shadow mode or interleaving first, then a ramped A/B with rollback criteria.

**Explained in:** [Choosing metrics & honest uncertainty](../parts/04-classical-machine-learning.html#t131) · [Baselines and earning complexity](../parts/04-classical-machine-learning.html#t142)

### Q67. Design monitoring for a deployed credit-risk model. *(system design)*

**Answer.** Watch inputs (schema, missingness, ranges, PSI/KS per feature), outputs (score distribution, approval rate, calibration), and outcomes once labels mature (AUC, calibration, default rate by score band, vintage analysis). Add fairness metrics per protected group, explanations for declined applicants, and an audit trail for regulators. Alert with thresholds and named owners; keep a champion-challenger process and a rollback plan; retrain on a trigger, not only on a schedule. Most incidents are pipeline or data failures - monitor the data contract first.

**Explained in:** [Labels, validation & drift](../parts/04-classical-machine-learning.html#t141) · [Beyond the mean: specialized targets](../parts/04-classical-machine-learning.html#t149)

## Coding

### Q68. Implement k-means in numpy, with k-means++ initialization. *(coding)*

```python
def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    centers = [X[rng.integers(len(X))]]
    for _ in range(k - 1):                       # k-means++: distant centers are likelier
        d2 = ((X[:, None] - np.array(centers)) ** 2).sum(-1).min(1)
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    C = np.array(centers)
    for _ in range(iters):
        labels = ((X[:, None] - C) ** 2).sum(-1).argmin(1)
        new = np.array([X[labels == j].mean(0) if (labels == j).any() else C[j] for j in range(k)])
        if np.allclose(new, C):
            break
        C = new
    inertia = ((X - C[labels]) ** 2).sum()
    return labels, C, inertia
```

**Answer.** One iteration is `O(nkd)`: the broadcast computes every point-center distance. Empty clusters keep their old center (or reseed from the farthest point). It stops when the centers stop moving - the objective is monotone, so it converges to a local optimum, and k-means++ is what makes restarts rarely necessary. Sanity check: on two well-separated blobs it recovers both, with inertia near the within-blob variance.

**Explained in:** [Clustering foundations & k-means](../parts/04-classical-machine-learning.html#t161)

### Q69. Implement logistic regression with gradient descent. *(coding)*

```python
def fit_logreg(X, y, lr=0.1, epochs=2000):
    X1 = np.c_[np.ones(len(X)), X]                 # intercept column
    w = np.zeros(X1.shape[1])
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-X1 @ w))
        w -= lr * X1.T @ (p - y) / len(y)          # gradient of mean log loss
    return w
```

**Answer.** The gradient of the mean log loss is `Xᵀ(p − y)/n` - the same shape as the linear-regression update with probabilities instead of predictions, which is why it looks familiar. Add L2 by adding `lr * lam * w / n` (skip the intercept), and print the loss each epoch to catch a learning rate that is too large. Predict with `p >= 0.5` or a cost-tuned threshold.

**Explained in:** [Logistic regression](../parts/04-classical-machine-learning.html#t147)

### Q70. Implement precision, recall, F1 and ROC-AUC from scratch. *(coding)*

```python
def prf(y, p, thr=0.5):
    yh = p >= thr
    tp = np.sum(yh & (y == 1)); fp = np.sum(yh & (y == 0)); fn = np.sum(~yh & (y == 1))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1

def roc_auc(y, p):
    pos, neg = p[y == 1], p[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * ties) / (len(pos) * len(neg))
```

**Answer.** ROC-AUC is the probability that a random positive outranks a random negative, so counting pairs is the definition - `O(n₊n₋)`. In production use the rank form, `(sum of ranks of positives − n₊(n₊+1)/2) / (n₊n₋)`, which is `O(n log n)`. Ties get half credit. Watch the edge cases: a missing class, or a threshold with zero predicted positives.

**Explained in:** [Classification metrics](../parts/04-classical-machine-learning.html#t129)

### Q71. Implement PCA with SVD and check the explained variance. *(coding)*

```python
def pca(X, k):
    Xc = X - X.mean(0)                            # center; scale too if units differ
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ratio = S**2 / (S**2).sum()                   # explained variance by component
    return Xc @ Vt[:k].T, ratio[:k], Vt[:k]
```

**Answer.** The rows of `Vt` are the principal axes (eigenvectors of `XᵀX`, proportional to the covariance), and `S²/(n−1)` are the eigenvalues, so `ratio` matches `np.linalg.eigvalsh(np.cov(X.T))` sorted descending. The scores are the projection. The signs of the axes are arbitrary - compare `abs(v)` when testing against another implementation, not `v`.

**Explained in:** [Dimensionality reduction (PCA → manifold learning → t-SNE → UMAP)](../parts/04-classical-machine-learning.html#t167)

### Q72. Implement out-of-fold target encoding. *(coding)*

```python
def oof_target_encode(tr, te, col, y, k=10, folds=5, seed=0):
    prior, rng = y.mean(), np.random.default_rng(seed)
    fold = rng.permutation(len(tr)) % folds
    enc = np.full(len(tr), prior)
    for f in range(folds):
        fit, val = fold != f, fold == f
        g = pd.DataFrame({"k": tr[col].to_numpy()[fit], "y": y.to_numpy()[fit]}).groupby("k")["y"]
        smooth = (g.mean() * g.count() + prior * k) / (g.count() + k)
        enc[val] = pd.Series(tr[col].to_numpy()[val]).map(smooth).fillna(prior).to_numpy()
    g = pd.DataFrame({"k": tr[col].to_numpy(), "y": y.to_numpy()}).groupby("k")["y"]
    smooth = (g.mean() * g.count() + prior * k) / (g.count() + k)
    return enc, pd.Series(te[col]).map(smooth).fillna(prior).to_numpy()
```

**Answer.** Each training row is encoded with statistics from folds that exclude it, so the label never leaks into its own feature; the test set uses the full training table. Smoothing, `(mean·n + prior·k)/(n + k)`, pulls rare levels toward the global mean. In real code wrap it as a transformer so it re-fits inside cross-validation - encoding once outside the CV loop is the classic leak.

**Explained in:** [Categorical encoding](../parts/04-classical-machine-learning.html#t135) · [Preprocessing pipelines](../parts/04-classical-machine-learning.html#t139)
