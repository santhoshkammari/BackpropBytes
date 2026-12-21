# 159 — Honest Evaluation & Production

**Part:** 04 Classical Machine Learning > Time Series & Survival
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A time series model that scores well has told you almost nothing yet. There are four separate ways to fool yourself, and each has its own fix:

1. **The split lies.** Random K-fold lets the model train on tomorrow and test on yesterday. The score goes up, the product gets worse.
2. **The metric lies.** MAPE rewards under-forecasting, MAE rewards the median, RMSE rewards the mean. If the metric is not the decision, the model optimises the wrong thing.
3. **The comparison lies.** Try fifty models, keep the best, and the winner is partly luck. Without a significance test (and a correction for the number of trials) the "improvement" may be noise.
4. **The deployment lies.** A pipeline that was honest in a notebook can leak in production: different feature code, revised data, delayed labels, drift, and a retraining policy nobody backtested.

The deep reads below collect the primary sources for each layer; the sections after them turn them into a checklist you can run on a real project.

<figure class="dg">
<svg viewBox="0 0 572 130" role="img" aria-label="Four gates between a backtest number and an honest claim: time-safe split, decision metric, significance, deployment match.">
<defs><marker id="p159a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">From a backtest number to an honest claim</text>
<rect class="bx" x="20" y="36" width="118" height="44" rx="5"/>
<text class="s" x="79" y="55" text-anchor="middle">time-safe split</text>
<text class="s m" x="79" y="70" text-anchor="middle">past → future</text>
<rect class="bx" x="158" y="36" width="118" height="44" rx="5"/>
<text class="s" x="217" y="55" text-anchor="middle">decision metric</text>
<text class="s m" x="217" y="70" text-anchor="middle">MASE · CRPS</text>
<rect class="bx" x="296" y="36" width="118" height="44" rx="5"/>
<text class="s" x="355" y="55" text-anchor="middle">significance</text>
<text class="s m" x="355" y="70" text-anchor="middle">DM · MCS · PBO</text>
<rect class="bx" x="434" y="36" width="118" height="44" rx="5"/>
<text class="s" x="493" y="55" text-anchor="middle">deployment</text>
<text class="s m" x="493" y="70" text-anchor="middle">same pipeline</text>
<line class="ln" x1="138" y1="58" x2="154" y2="58" marker-end="url(#p159a)"/>
<line class="ln" x1="276" y1="58" x2="292" y2="58" marker-end="url(#p159a)"/>
<line class="ln" x1="414" y1="58" x2="430" y2="58" marker-end="url(#p159a)"/>
<text class="s m" x="20" y="108">A number only survives all four gates. Anything less is a story about a number.</text>
</svg>
<figcaption>Four gates: the split, the metric, the comparison, the deployment. Each can be honest or not, independently.</figcaption>
</figure>

---

## Deep reads

### Source 1: Forecasting: Principles and Practice, §5.8–5.10
**URL:** https://otexts.com/fpp3/toolbox.html

- **Residuals are not forecast errors.** Residuals are computed on the training set with one-step-ahead fits; forecast errors are computed on the test set and can be multi-step. "The accuracy of forecasts can only be determined by considering how well a model performs on new data that were not used when fitting the model."
- **Test set size.** Typically about 20% of the sample, and "the test set should ideally be at least as large as the maximum forecast horizon required" — otherwise the last horizons you care about are never actually tested.
- **Scale-dependent measures.** `MAE = mean(|e_t|)` and `RMSE = sqrt(mean(e_t^2))`. MAE is minimised by the median forecast, RMSE by the mean. That difference matters whenever the error distribution is skewed.
- **Percentage measures.** MAPE is undefined or infinite at `y_t = 0`, explodes near zero, assumes a meaningful zero, and "puts a heavier penalty on negative errors than on positive errors" (i.e. it punishes over-forecasting more than under-forecasting). sMAPE is still unstable near zero and can be negative; Hyndman & Koehler (2006) recommend not using it at all.
- **Scaled measures.** MASE divides each error by the in-sample mean absolute error of the naive method (or seasonal naive, period `m`). A scaled error below 1 means "better than the naive forecast that saw the training data"; MASE is the mean of those. RMSSE is the squared version.
- **Distributional measures.** Quantile score (pinball loss, with a factor 2 in fpp3's definition), Winkler score for an interval, and CRPS, which averages the quantile score over all probabilities and is "a little like a weighted absolute error computed from the entire forecast distribution".
- **Skill scores.** `(benchmark - method) / benchmark`. In the fpp3 example, the drift method's CRPS skill against naive is `-0.266`: drift is 26.6% worse, not 26.6% better.
- **Time series cross-validation.** Each test set is one observation (or one block of `h`), and its training set contains only observations before it. The procedure is "evaluation on a rolling forecasting origin". Early observations are never test sets because a forecast from a tiny training set is meaningless.
- **Numbers from the book's example** (Google daily closing price, drift model): cross-validation RMSE `11.27` vs training RMSE `11.15`, MASE `1.02` vs `1.00`. The residual-based numbers flatter the model.
- **Horizon matters.** Plotting RMSE against `h` for `h = 1..8` shows the error growing with the horizon. A model chosen on one-step accuracy can lose at eight steps.

### Source 2: scikit-learn `TimeSeriesSplit`
**URL:** https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

- Signature: `TimeSeriesSplit(n_splits=5, *, max_train_size=None, test_size=None, gap=0)`.
- Successive training sets are supersets of earlier ones (an expanding window). `max_train_size` caps the window, turning it into a rolling window.
- `gap` excludes samples from the end of each training set before the test set. Use it when the label window overlaps the feature window (e.g. `gap = h` for an `h`-step target).
- `test_size` fixes the test block; otherwise it is `n_samples // (n_splits + 1)`.
- "In each split, test indices must be higher than before, and thus shuffling in cross validator is inappropriate."

```python
from sklearn.model_selection import TimeSeriesSplit

for train, test in TimeSeriesSplit(n_splits=5, gap=7, test_size=7).split(X):
    ...  # fit on X[train], score on X[test]
```

### Source 3: MASE, and when ordinary cross-validation is valid
**URLs:** https://doi.org/10.1016/j.ijforecast.2006.03.001 (Hyndman & Koehler, 2006) · https://doi.org/10.1016/j.ins.2011.12.028 (Bergmeir & Benítez, 2012) · https://doi.org/10.1016/j.csda.2017.11.003 (Bergmeir, Hyndman & Koo, 2018) · https://doi.org/10.1007/s10994-020-05910-7 (Cerqueira, Torgo & Mozetič, 2020)

- **MASE was proposed as the scale-free default.** Hyndman & Koehler compare scale-dependent, percentage, relative and scaled errors, and argue scaled errors (MASE) are the best compromise: no division by `y_t`, no unit dependence, and a naive benchmark baked in. The denominator is computed on the *training* data, so the score is comparable across series.
- **Its weak spots:** a flat or near-constant series makes the denominator near zero and the score explode; intermittent demand (many zeros) makes "naive one-step" a strange benchmark; and MAE-family scores reward predicting the median, which for lumpy demand is often zero.
- **Standard K-fold is not automatically wrong.** Bergmeir & Benítez (2012) show cross-validation can be used for time series predictor evaluation when the model's errors are uncorrelated; Bergmeir, Hyndman & Koo (2018) extend the argument to autoregressive models and show K-fold CV is then a valid alternative to a single out-of-sample window.
- **With dependent errors, block it.** Blocked CV keeps each test block's neighbours out of training (the block length should cover the error dependence), and the 2020 empirical study concludes: blocked CV is the most reliable estimator for stationary series, repeated holdout is preferable for non-stationary ones, and in-sample estimates are the least reliable of all.

### Source 4: Proper scoring, calibration, and significance
**URLs:** https://doi.org/10.1198/016214506000001437 (Gneiting & Raftery, 2007) · https://doi.org/10.1080/07350015.1995.10524599 (Diebold & Mariano, 1995) · https://arxiv.org/abs/2012.03854 (Petropoulos et al., 2022, §2.12)

- **Proper scoring rules.** A score is proper if it is optimised in expectation by the true distribution; strictly proper if the true distribution is the unique optimum. CRPS and the log score are strictly proper for continuous forecasts; the Brier score for binary ones. This is why "report your favourite metric" is not enough: a non-proper metric can reward a liar.
- **Point metrics are functionals.** MSE is minimised by the mean, MAE and MASE by the median, MAPE by the `(-1)`-median, pinball by the corresponding quantile. Choosing a metric is choosing which functional of the distribution you want.
- **Intervals.** The interval score (Winkler) is proper: length plus `2/α` times the distance outside the interval. It rewards sharp *and* calibrated intervals at once.
- **Calibration.** A probabilistic forecast is calibrated if the observation looks like a draw from it. The practical checks are PIT histograms, coverage vs nominal level, and reliability diagrams.
- **Diebold–Mariano.** For two forecasts, form the loss differential `d_t = L(e1_t) - L(e2_t)` and test `H0: E[d_t] = 0`. The statistic is `d̄ / sqrt(LRV/n)` with a long-run (HAC) variance, because `d_t` is autocorrelated for multi-step forecasts. Small-sample corrections and extensions for nested models exist.
- **Many models.** White's reality check, Hansen's superior predictive ability test and the model confidence set ask the question DM cannot: after trying many models, is *any* of them better than the benchmark? The MCS returns a set that contains the best model with a given confidence, instead of one lucky winner.
- **Benchmarking principles** (Petropoulos et al., §2.12.1): compare against many suitable benchmarks (naive, random walk, ARIMA, ETS, Holt-Winters, Theta), use a diverse set of metrics for point/interval/probabilistic forecasts, test whether differences are significant, justify the rolling-window length, publish code, and use appropriate benchmark datasets.
- **Competitions are the stress test.** M4 (100,000 series, 61 methods): per-series ML approaches did poorly against Theta, damped ETS and simple averages of ETS; the top two entries used cross-learning, and five of the top six were forecast combinations. M5 (hierarchical retail, WRMSSE) was won by LightGBM-style global models. The lesson is not "ML good" or "ML bad" — it is "global learning and combination good, per-series complexity without a benchmark bad".

### Source 5: The backtest is a selection machine
**URLs:** https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf (Bailey & López de Prado, 2014) · https://doi.org/10.2139/ssrn.2326253 (Bailey, Borwein, López de Prado & Zhu, 2017)

- **The maximum of many tries is large even when nothing works.** With `N` independent trials, the expected maximum Sharpe ratio grows with `N`. Reporting only the winner is reporting a maximum, not a mean.
- **Deflated Sharpe Ratio (DSR)** corrects for two inflations: selection under multiple testing, and non-normal returns (skew `γ3`, kurtosis `γ4`):

```text
DSR = Z[ (SR - SR0) * sqrt(T - 1) / sqrt(1 - γ3*SR + ((γ4 - 1)/4)*SR^2) ]
SR0 = sqrt(V[SR]) * ( (1 - γ) * Z^-1[1 - 1/N] + γ * Z^-1[1 - 1/(N*e)] )
```

  where `N` is the number of independent trials and `γ` is the Euler–Mascheroni constant. Read it as: "is the observed Sharpe beyond the expected maximum under the null of no skill?"
- **Probability of Backtest Overfitting (PBO)** takes a different route: split the backtest into blocks, repeatedly choose the best configuration on half and rank it on the other half (CSCV). PBO is the fraction of times the in-sample winner lands below the median out-of-sample. A high PBO says the selection procedure, not the strategy, produced the winner.
- **Minimum backtest length.** There is a shortest test window below which the winner is indistinguishable from noise; it grows with the number of configurations tried.
- **Practical rule:** count every configuration you tried (including the ones you abandoned), keep a final untouched window, and prefer a simple model that wins by a little over a complex one that wins by a lot only after 200 tries.

### Source 6: Leakage, the reproducibility crisis, and its taxonomy
**URL:** https://arxiv.org/abs/2207.07048 (Kapoor & Narayanan, 2023)

- Survey result: leakage has been found in **17 fields**, affecting **329 papers**, sometimes flipping the paper's conclusion. The paper proposes a taxonomy of **8 types** and model info sheets to report against them.
- **Family L1: no clean separation between train and test.** Includes `L1.1` no test set, `L1.2` pre-processing (imputation, scaling, over-sampling) on the full data, `L1.3` feature selection on the full data, `L1.4` duplicates across the split.
- **Family L2: illegitimate features.** The model uses information that will not be available at prediction time (a "target" column, a post-outcome variable, an ID that encodes the answer).
- **Family L3: the test set is not the distribution of interest.** `L3.1` temporal leakage (test data from before training data, or K-fold on time series), `L3.2` non-independence (same patient, same store, same machine in train and test), `L3.3` sampling bias.
- For time series, the most common versions in practice are `L1.2` (a scaler fit before the split), `L3.1` (a random split or a `shift(-1)` feature), and `L3.2` (several rows from the same entity).

### Source 7: Drift, debt, and what "production-ready" means
**URLs:** https://doi.org/10.1145/2523813 (Gama et al., 2014) · https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems (Sculley et al., 2015) · https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/ (Breck et al., 2017)

- **Drift types** (Gama et al.): *sudden/abrupt* (the process changes at once), *gradual* (a slow transition between concepts), *incremental* (many small changes), *recurring* (an old concept returns, e.g. seasonality or a returning regime). A detector should be judged separately on each.
- **Classic detectors:** DDM (monitor the error rate and its standard deviation), Page–Hinkley and CUSUM (cumulative deviation from a mean), ADWIN (an adaptive sliding window with explicit change detection and estimation). They monitor *error*, not just the inputs, which is the right signal when labels are delayed but available.
- **Hidden technical debt** (Sculley et al.): a real ML system is "at most 5% machine learning code and at least 95% glue code". They name pipeline jungles, configuration debt, undeclared consumers, unstable data dependencies, and feedback loops, and state the CACE principle: *Changing Anything Changes Everything*.
- **ML Test Score** (Breck et al.): 28 tests and monitoring needs in four areas: *Features and Data*, *Model Development*, *Infrastructure*, *Monitoring*. Half a point for running a test manually, a full point for automating it. The overall score is the **minimum** across the four areas, not the average, because a system is only as ready as its weakest area. Example tests: feature expectations captured in a schema, training and serving features compute the same values, the model is numerically stable, the model has not experienced a regression in prediction quality on served data.

### Source 8: The forecasting zoo in production
**URLs:** https://facebook.github.io/prophet/docs/diagnostics.html (Prophet diagnostics) · https://doi.org/10.1080/01621459.2018.1448825 (Wickramasuriya, Athanasopoulos & Hyndman, 2019) · https://doi.org/10.1016/j.ijforecast.2004.10.001 (Syntetos & Boylan, 2005)

- **Prophet ships rolling-origin CV.** `cross_validation(model, initial, period, horizon, cutoffs)` creates cutoffs, fits on data before each cutoff, and scores `horizon` steps after it; `performance_metrics` reports RMSE, MAE, MAPE, MDAPE, SMAPE and coverage by horizon; `plot_cross_validation_metric` shows how each metric degrades with horizon. It is the same walk-forward idea, packaged.
- **Hierarchical series must be coherent.** Forecasts for regions, products and totals should add up. Bottom-up is simple but ignores the better signal at the top; top-down ignores local detail. Hyndman et al. (2011) frame it as a regression and offer OLS/ML reconciliation; MinT minimises the trace of the reconciled error covariance, which is the version that is now standard.
- **Intermittent demand is a trap for MAE.** Croston forecasts demand size and inter-demand interval separately; SBA corrects its bias; TSB handles obsolescence. Because most periods are zero, a MAE-optimal forecast is often exactly zero. Evaluate at the aggregate level or with inventory metrics (fill rate, holding and stockout cost), not per-period MAE.
- **Combination is hard to beat.** The "forecast combination puzzle": equal weights often beat weights estimated from data, because the weights are estimated with error. Combine before you tune.

### Source 9: Conformal prediction for time series
**URLs:** https://arxiv.org/abs/2107.07511 (Angelopoulos & Bates, 2023) · https://arxiv.org/abs/2106.00170 (Gibbs & Candès, 2021) · https://arxiv.org/abs/2010.09107 (Xu & Xie, 2021) · https://arxiv.org/abs/2307.16895 (Angelopoulos, Candès & Tibshirani, 2023)

- **Split conformal** is the baseline: fit on one part, compute nonconformity scores on a calibration part, take the `(1-α)(1+1/n)` empirical quantile, and the interval is `ŷ ± q`. It gives marginal coverage `>= 1-α` under exchangeability.
- **Time series break exchangeability.** Adaptive Conformal Inference (ACI) updates the miscoverage level after every observation, `α_t = α_{t-1} + γ(α - err_t)`, which gives long-run coverage even under distribution shift, at the cost of wider intervals when the model is wrong.
- **EnbPI** uses an ensemble of models and their leave-one-out residuals, avoiding a separate calibration set; residuals are assumed exchangeable rather than the data.
- **Conformal PID** adds proportional and integral terms to the ACI update, improving reaction speed and steady-state coverage. In production the point is not the theorem but the feedback loop: measure coverage, adjust the interval, log both.

---

## Walk-forward validation

Walk-forward (rolling-origin, backtesting) is the only split that matches how a forecast is used: at each origin `T`, fit on `y_1..y_T` and score `y_{T+1}..y_{T+h}`. Repeat with the origin moving forward.

<figure class="dg">
<svg viewBox="0 0 560 210" role="img" aria-label="Four walk-forward folds. Each row trains on all earlier time points and tests on the next two; the training window grows from fold to fold.">
<defs><marker id="p159b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Walk-forward: the origin rolls, the test block follows it</text>
<text class="s m" x="20" y="40">time →</text>
<line class="gr" x1="90" y1="47" x2="540" y2="47"/>
<text class="s m" x="82" y="70" text-anchor="end">fold 1</text>
<rect class="bx" x="90" y="56" width="225" height="22" rx="3"/>
<rect class="bxa" x="315" y="56" width="90" height="22" rx="3"/>
<text class="s m" x="82" y="110" text-anchor="end">fold 2</text>
<rect class="bx" x="90" y="96" width="270" height="22" rx="3"/>
<rect class="bxa" x="360" y="96" width="90" height="22" rx="3"/>
<text class="s m" x="82" y="150" text-anchor="end">fold 3</text>
<rect class="bx" x="90" y="136" width="315" height="22" rx="3"/>
<rect class="bxa" x="405" y="136" width="90" height="22" rx="3"/>
<text class="s m" x="82" y="190" text-anchor="end">fold 4</text>
<rect class="bx" x="90" y="176" width="360" height="22" rx="3"/>
<rect class="bxa" x="450" y="176" width="90" height="22" rx="3"/>
</svg>
<figcaption>Expanding origin: every fold trains on the past and tests on the next block. A rolling origin keeps the training window a fixed length instead.</figcaption>
</figure>

**The geometry is a set of choices, and each one changes the score:**

- **Initial window.** Long enough to estimate seasonality (at least two full cycles) and any trend. fpp3's example starts with a handful of observations only to illustrate the mechanics; a real model needs more.
- **Step.** `step = h` gives non-overlapping test blocks (independent-ish); `step = 1` gives the maximum number of folds but heavily overlapping tests. Report which one you used.
- **Horizon.** Score every horizon you will deploy, not just `h = 1`. Aggregate per horizon first, then average, or you will hide the horizon where the model dies.
- **Gap.** If the label at `t + h` is built from `y_{t+1..t+h}`, the features at `t` must not include any of those values. `gap = h` (or purging the overlapping rows) enforces it.
- **Expanding vs rolling.** Expanding is better when the process is stable; rolling is better when it drifts. You can decide by backtesting both, but then you have added a choice to your trial count.

**Tuning belongs inside the loop.** If you pick hyperparameters on the same folds you use to report, the report is optimistic. Use nested walk-forward: an inner rolling origin on each training window for selection, an outer one for the final number. This is the time series version of nested CV, and it is the only clean way to answer "how well does my *procedure* do?".

**One fold set for all models.** Every model must see exactly the same origins, the same horizon, and the same preprocessing budget. Otherwise the comparison mixes model quality with data luck.

**Multi-step strategies change what you are evaluating.** Recursive (fit one-step, feed predictions back), direct (one model per horizon), DirRec (direct with the previous predictions as features), and multi-output (predict the whole vector at once). Ben Taieb et al. (2012, https://doi.org/10.1016/j.neucom.2011.11.027) compared them on the NN5 competition and found the multi-output strategy best on average, but no strategy won on every series. Whatever you train, evaluate the same strategy you will deploy.

**Code shape** (sklearn, expanding window with a gap):

```python
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

def mase(y, yhat, y_train):
    scale = np.mean(np.abs(np.diff(y_train)))
    return np.mean(np.abs(y - yhat)) / scale

scores = []
for tr, te in TimeSeriesSplit(n_splits=5, gap=h, test_size=h).split(X):
    model.fit(X.iloc[tr], y.iloc[tr])
    scores.append(mase(y.iloc[te], model.predict(X.iloc[te]), y.iloc[tr]))
print(f"MASE {np.mean(scores):.3f}")
```

For seasonal data, replace `np.diff(y_train)` with `y_train[m:] - y_train[:-m]`, and report the per-fold spread, not just the mean: a mean of 0.8 with folds `[0.4, 0.5, 0.6, 1.4, 1.1]` is not the same model as one with folds `[0.8, 0.8, 0.8, 0.8, 0.8]`.

## Temporal train-test splits

The split is the first place honesty is lost, and the fix is simple to state: **the test set must be strictly after the training set, and it must look like the future you will actually face.**

<figure class="dg">
<svg viewBox="0 0 540 190" role="img" aria-label="Top: random K-fold mixes past and future. Bottom: a time-ordered split keeps train, a gap and test in sequence, with an untouched final holdout.">
<text class="h" x="20" y="20">The split decides what "test" means</text>
<text class="s" x="20" y="45">Random K-fold (wrong for time)</text>
<rect class="bxa" x="20" y="55" width="60" height="24" rx="3"/>
<rect class="bx" x="84" y="55" width="60" height="24" rx="3"/>
<rect class="bxa" x="148" y="55" width="60" height="24" rx="3"/>
<rect class="bx" x="212" y="55" width="60" height="24" rx="3"/>
<rect class="bxa" x="276" y="55" width="60" height="24" rx="3"/>
<rect class="bx" x="340" y="55" width="60" height="24" rx="3"/>
<rect class="bxa" x="404" y="55" width="60" height="24" rx="3"/>
<text class="s m" x="474" y="71">test blocks</text>
<text class="s m" x="20" y="98">are scattered through time</text>
<text class="s" x="20" y="128">Time-ordered split (honest)</text>
<rect class="bx" x="20" y="138" width="220" height="24" rx="3"/>
<text class="s" x="130" y="154" text-anchor="middle">train</text>
<rect class="bxw" x="240" y="138" width="40" height="24" rx="3"/>
<text class="s" x="260" y="154" text-anchor="middle">gap</text>
<rect class="bxa" x="280" y="138" width="110" height="24" rx="3"/>
<text class="s" x="335" y="154" text-anchor="middle">validation</text>
<rect class="bxo" x="390" y="138" width="130" height="24" rx="3"/>
<text class="s" x="455" y="154" text-anchor="middle">final holdout</text>
</svg>
<figcaption>Random folds let the model interpolate across time. A time-ordered split (with a gap equal to the horizon) imitates deployment.</figcaption>
</figure>

**Sizing.** fpp3's default of about 20% is reasonable, but the binding constraint is the horizon: the test block must be at least as long as the largest `h` you will deploy. If you forecast 28 days ahead, a 7-day test is not a test of your product.

**Three sets, not two.** Use train / validation / test in time order. Validation is for model and hyperparameter selection, test is touched once. If you keep peeking at test, it is validation with extra steps.

**Panels and groups.** With many series (stores, sensors, users), split by time across all series, and keep every entity whole: never put the same store in both train and test at the same time. For a cold-start evaluation, hold out entire series as well — that is a different question ("new entity") from the usual one ("future of known entities").

**Seasonality.** Make both sides contain full seasonal cycles, or the model is tested on a season it never saw. A 2-week test on weekly data is half a cycle.

**Repeated holdout.** One split is one sample of the future. For non-stationary series, repeated holdouts (several origins) give a distribution; Cerqueira et al. (2020) found this more reliable than blocked CV there.

**The final holdout is sacred.** Keep the last window untouched until the very end, and use it once. Every look at it is a trial, and trials inflate the maximum (see the DSR/PBO notes).

## Leakage prevention

Leakage is when the model gets, at training time, information it will not have at prediction time. Time series is unusually exposed because "the future" is exactly the thing you are predicting.

<figure class="dg">
<svg viewBox="0 0 520 185" role="img" aria-label="At origin t=4 with a two-step label, a correct feature uses only t1 to t4, the label is t5 and t6, and a leaky feature also uses t5 and t6.">
<text class="h" x="20" y="20">A feature at t=4 may only see t ≤ 4</text>
<text class="s m" x="108" y="30" text-anchor="middle">t1</text>
<text class="s m" x="154" y="30" text-anchor="middle">t2</text>
<text class="s m" x="200" y="30" text-anchor="middle">t3</text>
<text class="s m" x="246" y="30" text-anchor="middle">t4</text>
<text class="s m" x="292" y="30" text-anchor="middle">t5</text>
<text class="s m" x="338" y="30" text-anchor="middle">t6</text>
<text class="s m" x="384" y="30" text-anchor="middle">t7</text>
<text class="s m" x="430" y="30" text-anchor="middle">t8</text>
<text class="s" x="98" y="59" text-anchor="end">feature</text>
<rect class="bxo" x="108" y="44" width="40" height="20" rx="3"/>
<rect class="bxo" x="154" y="44" width="40" height="20" rx="3"/>
<rect class="bxo" x="200" y="44" width="40" height="20" rx="3"/>
<rect class="bxo" x="246" y="44" width="40" height="20" rx="3"/>
<rect class="bx" x="292" y="44" width="40" height="20" rx="3"/>
<rect class="bx" x="338" y="44" width="40" height="20" rx="3"/>
<rect class="bx" x="384" y="44" width="40" height="20" rx="3"/>
<rect class="bx" x="430" y="44" width="40" height="20" rx="3"/>
<text class="s" x="98" y="99" text-anchor="end">label (h=2)</text>
<rect class="bx" x="108" y="84" width="40" height="20" rx="3"/>
<rect class="bx" x="154" y="84" width="40" height="20" rx="3"/>
<rect class="bx" x="200" y="84" width="40" height="20" rx="3"/>
<rect class="bx" x="246" y="84" width="40" height="20" rx="3"/>
<rect class="bxa" x="292" y="84" width="40" height="20" rx="3"/>
<rect class="bxa" x="338" y="84" width="40" height="20" rx="3"/>
<rect class="bx" x="384" y="84" width="40" height="20" rx="3"/>
<rect class="bx" x="430" y="84" width="40" height="20" rx="3"/>
<text class="s" x="98" y="139" text-anchor="end">leaky feature</text>
<rect class="bxw" x="108" y="124" width="40" height="20" rx="3"/>
<rect class="bxw" x="154" y="124" width="40" height="20" rx="3"/>
<rect class="bxw" x="200" y="124" width="40" height="20" rx="3"/>
<rect class="bxw" x="246" y="124" width="40" height="20" rx="3"/>
<rect class="bxw" x="292" y="124" width="40" height="20" rx="3"/>
<rect class="bxw" x="338" y="124" width="40" height="20" rx="3"/>
<rect class="bx" x="384" y="124" width="40" height="20" rx="3"/>
<rect class="bx" x="430" y="124" width="40" height="20" rx="3"/>
<text class="s m" x="20" y="168">green: available at t=4 · blue: the two labels · red: future values baked into the feature</text>
</svg>
<figcaption>The classic time-series leak: a rolling mean, a lag written as <code>shift(-1)</code>, or a target encoding that saw the label window.</figcaption>
</figure>

**The checklist, in the order leaks usually happen:**

| Where | The leak | The fix |
|---|---|---|
| Preprocessing | scaler / imputer / PCA / encoder fit on all rows | fit inside each training fold (a `Pipeline`) |
| Feature engineering | `shift(-1)`, `rolling(..., center=True)`, `bfill`, expanding mean that includes `y_t` | shift by at least `h`; every window ends at `t` |
| Target encoding | category means computed with the test rows' labels | compute on train only, or use out-of-fold encoding |
| Label window | predicting `y_{t+1..t+h}` with features that use any of those `h` values | gap/purge of `h` between train and test |
| Duplicates | the same row, or near-duplicates, in both sides | drop duplicates before splitting; group by entity |
| Entity | several rows from the same store/patient/machine | group split (`GroupKFold` by entity) |
| Temporal | random K-fold, or test before train | time-ordered split, no shuffle |
| Data vintage | using the final revised value in a backtest that would have seen the first release | point-in-time / as-of joins, bitemporal data |
| Universe | only the companies that survived to today | include delisted/failed entities |
| Selection | choosing the model, features or hyperparameters on the test set | nested validation, one final holdout |

**Point-in-time correctness is the production version of this.** A feature must be joined `as of` the prediction timestamp, using the value that was known then, not the value that exists now. Macro series get revised, prices get adjusted, churn flags get backfilled. A feature store earns its place by enforcing this join.

**A practical detector:** if a feature's importance is implausibly high, or the model's validation score is much better than the naive benchmark on a hard series, suspect leakage before celebrating. Ablation is cheap: remove the feature and see if the score collapses to the honest level.

## Backtesting discipline

A backtest is an experiment, and it needs a protocol written down before it runs. The protocol is what stops you from quietly changing the question after seeing the answer.

**1. Define the decision the forecast feeds.** Inventory reorder, staffing, cash, a trade. The metric should be the loss of that decision (or a proxy you can defend), not the metric that is convenient.

**2. Fix the origin/cutoff rule.** Daily retrain at midnight? Weekly retrain on Mondays? The backtest must retrain on the same cadence. A model that is refit on every test day is not the model you will deploy.

**3. Fix the benchmark set.** Naive, seasonal naive, drift, ETS, ARIMA, and a simple global ML model. Petropoulos et al. (§2.12.1) insist on many benchmarks for a reason: beating naive is the minimum, not the goal.

**4. Fix the metric set.** At least one point metric (MASE/RMSSE), one distributional metric (CRPS or pinball at the decision quantile), and one business metric. Report per horizon.

**5. Fix the aggregation.** Mean across series, median across series, weighted by revenue (as in M5's WRMSSE), and the worst decile. A model that improves the mean by sacrificing the worst 10% may be a bad trade.

**6. Fix the significance procedure.** Diebold–Mariano for a pair, model confidence set when there are many, and a correction for the number of configurations you tried (DSR / PBO / a held-out final window).

**7. Log every trial.** The single most effective anti-overfitting measure is a written list of everything tried, including failures. `N` in the DSR formula is that list's length.

**8. Re-run on a final untouched window.** Once.

<figure class="dg">
<svg viewBox="0 0 540 200" role="img" aria-label="Many configurations produce a best in-sample backtest; the null distribution of the maximum shows how large a winner appears by chance. Deflated Sharpe and PBO test the winner against that.">
<text class="h" x="20" y="20">The best backtest is a maximum, not a mean</text>
<defs><marker id="p159c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="55" width="130" height="70" rx="5"/>
<text class="s" x="85" y="80" text-anchor="middle">N configurations</text>
<text class="s m" x="85" y="98" text-anchor="middle">the more you try,</text>
<text class="s m" x="85" y="114" text-anchor="middle">the higher the max</text>
<line class="ln" x1="150" y1="90" x2="186" y2="90" marker-end="url(#p159c)"/>
<rect class="bxa" x="190" y="65" width="130" height="50" rx="5"/>
<text class="s" x="255" y="86" text-anchor="middle">best backtest</text>
<text class="s m" x="255" y="102" text-anchor="middle">Sharpe = 2.1</text>
<line class="ln" x1="320" y1="90" x2="356" y2="90" marker-end="url(#p159c)"/>
<line class="gr" x1="380" y1="150" x2="520" y2="150"/>
<path class="la" d="M380,150 C400,148 410,120 435,110 C460,100 480,145 520,149"/>
<line class="lw dash" x1="440" y1="40" x2="440" y2="150"/>
<text class="s m" x="443" y="52">expected max</text>
<text class="s m" x="443" y="66">under the null</text>
<circle class="fa" cx="478" cy="128" r="4"/>
<text class="s" x="478" y="170" text-anchor="middle">observed</text>
<text class="s m" x="20" y="190">DSR deflates by N and non-normality · PBO = P(best in-sample ranks below median out-of-sample)</text>
</svg>
<figcaption>With many trials, the winner's Sharpe is drawn from the maximum of noise. Deflated Sharpe and PBO ask whether it clears that bar.</figcaption>
</figure>

**Forecast value added (FVA).** For each step in the pipeline (model, override, adjustment), measure the improvement over the previous step's forecast. Most overrides do not add value; some subtract it. FVA turns "the forecasters adjusted it" into a number.

**Report the distribution, not just the average.** Per-series MASE as a histogram or box plot, the worst 10 series, and the error by horizon. Averages hide exactly the failures that hurt in production.

**Common backtest sins:** only one origin; only `h = 1`; refit on every day; test on the same period used to choose the model; comparing methods with different preprocessing; changing the metric after seeing results; ignoring the cost of the extra model (latency, maintenance); and reporting the best of many runs without the count.

## Production

Production is where the assumptions you never wrote down get tested. The system is not the model; it is the model plus the data it reads, the features it computes, the schedule that runs it, the monitoring that watches it, and the policy that retrains it.

<figure class="dg">
<svg viewBox="0 0 540 215" role="img" aria-label="A production loop: serve forecasts, log and monitor, detect drift or error, retrain and backtest, shadow or canary, promote or roll back, then serve again.">
<defs><marker id="p159d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">The loop, not the model</text>
<rect class="bx" x="20" y="45" width="150" height="44" rx="5"/>
<text class="s" x="95" y="71" text-anchor="middle">serve forecasts</text>
<rect class="bx" x="195" y="45" width="150" height="44" rx="5"/>
<text class="s" x="270" y="71" text-anchor="middle">log + monitor</text>
<rect class="bx" x="370" y="45" width="150" height="44" rx="5"/>
<text class="s" x="445" y="71" text-anchor="middle">detect drift / error</text>
<rect class="bx" x="370" y="130" width="150" height="44" rx="5"/>
<text class="s" x="445" y="156" text-anchor="middle">retrain + backtest</text>
<rect class="bx" x="195" y="130" width="150" height="44" rx="5"/>
<text class="s" x="270" y="156" text-anchor="middle">shadow / canary</text>
<rect class="bxa" x="20" y="130" width="150" height="44" rx="5"/>
<text class="s" x="95" y="156" text-anchor="middle">promote or roll back</text>
<line class="ln" x1="170" y1="67" x2="191" y2="67" marker-end="url(#p159d)"/>
<line class="ln" x1="345" y1="67" x2="366" y2="67" marker-end="url(#p159d)"/>
<line class="ln" x1="445" y1="89" x2="445" y2="126" marker-end="url(#p159d)"/>
<line class="ln" x1="370" y1="152" x2="349" y2="152" marker-end="url(#p159d)"/>
<line class="ln" x1="195" y1="152" x2="174" y2="152" marker-end="url(#p159d)"/>
<line class="ln dash" x1="95" y1="130" x2="95" y2="93" marker-end="url(#p159d)"/>
</svg>
<figcaption>Every arrow is something you must build and test: logging, detection, retraining, shadow evaluation, rollback.</figcaption>
</figure>

**What to monitor, in layers:**

1. **Data and inputs** — schema, ranges, null rate, duplicates, freshness, and per-feature drift (PSI, KS, chi-square). This catches broken joins and upstream changes before the model does.
2. **Features** — training-serving skew: the same feature must have the same definition in both paths. The ML Test Score's "Monitor 3" is exactly this. Unit-test offline vs online feature values on the same raw row.
3. **Predictions** — distribution of forecasts, share of zeros/negatives, interval width and coverage. Coverage below nominal is an early warning even without labels.
4. **Outcomes** (when labels arrive) — error by horizon, MASE vs naive, bias (mean error), per-slice error. Labels are delayed by the horizon plus the business process, so build a label-maturity curve and only score mature rows.
5. **Business** — fill rate, stockouts, cost, revenue. The model metric is a proxy; this is the target.
6. **System** — latency, failures, retry rate, staleness of the last successful run.

**Delayed labels are the central difficulty.** A 28-day forecast is only fully scored 28 days later, plus the time to observe the outcome. Until then you have proxies: prediction drift, interval coverage, residual autocorrelation, and agreement with a faster proxy series. Keep the proxy and the true label separate in the dashboard, and never let a proxy silently become the target.

**Detecting change.** Gama et al.'s taxonomy is the vocabulary: sudden, gradual, incremental, recurring. The classic detectors (DDM on error rate, Page–Hinkley/CUSUM on the error mean, ADWIN on a window) are all "monitor the error stream and raise a flag when the mean shifts". In practice: start with a simple threshold on a rolling error mean, add a detector only when you have enough labels to tune its false-alarm rate. Alert fatigue is a real failure mode; every alert needs an owner and an action.

**When to retrain.** Three policies, usually combined:
- **Scheduled** (daily/weekly/monthly): simple, predictable, and easy to backtest.
- **Triggered by drift/error**: retrain when the monitored statistic crosses a threshold. Faster reaction, more complexity, risk of chasing noise.
- **Triggered by business events**: a promo, a price change, a new store, a policy change.

Whatever the policy, **backtest the policy itself**: simulate "retrain every k days" vs "retrain on trigger" and compare the resulting error path, not just the error of the final model. A retraining policy can be worse than a fixed schedule if it reacts to noise.

**Promotion.** Never swap a model directly into service. Shadow mode (run the candidate on live traffic, log, compare), canary (a small share of traffic), champion–challenger (keep the incumbent, promote only on a pre-registered win), then a rollback plan. The rollback is part of the model, not an afterthought.

**Reproducibility.** A model is code + data snapshot + config + seed + environment. Version all of them. If you cannot rebuild last month's forecast, you cannot explain it.

**Coherence and aggregation.** If downstream decisions are made at multiple levels (region → country, SKU → category), reconcile before serving (MinT or at least bottom-up). An incoherent forecast set is a bug even when every individual forecast is good.

**Intermittent demand.** Evaluate with inventory-relevant metrics and at the aggregate level. MAE will happily prefer a forecast of zero for a slow-moving SKU, and the warehouse will not.

**Uncertainty in the loop.** Serve intervals, not just points, and monitor their coverage. If the model is misspecified, adaptive conformal (ACI/PID) gives a feedback mechanism that keeps long-run coverage, at the cost of interval width. Log `α_t` and the width; a collapsing width with falling coverage is the signature of a broken loop.

**Debt.** Sculley et al.'s list is a checklist: glue code, pipeline jungles, dead experimental codepaths, configuration debt, undeclared consumers, unstable data dependencies, feedback loops. The ML Test Score gives you a number for the same thing: run its 28 tests, score each area, and treat the minimum as your readiness level.

## The interview landmines

These are the questions where a candidate who only knows `model.fit` gives a confident wrong answer.

**"Why not a random train/test split?"**
Because rows are not exchangeable in time: a random split lets the model train on the future and test on the past, and neighbouring rows share information. Use a time-ordered split with the test block at least as long as the horizon.

**"How do you evaluate a multi-step forecast?"**
Walk-forward with the deployment horizon: for each origin, train on the past, forecast `h` steps, score each horizon, then aggregate. Report per-horizon error, because error grows with `h` and a model can win at 1 step and lose at 8.

**"Your CV says 0.9, production says 0.5. What happened?"**
Four suspects, in order: leakage in the CV (preprocessing on all data, future features, duplicate entities), distribution shift (production is a different period/population), a different metric or aggregation (CV on one series, production on all), or a broken serving path (training-serving skew). Check the feature parity first, then the split.

**"Which metric?"**
The one that matches the decision: MASE/RMSSE for scale-free point accuracy across series, CRPS or pinball at the decision quantile for probabilistic, WRMSSE/revenue-weighted for business, plus the actual cost. Never MAPE alone: it is undefined at zero and punishes over-forecasting.

**"Is model B really better than A?"**
Use a paired test on the loss differentials (Diebold–Mariano with HAC variance), on the same folds. If many models, use a model confidence set. And count the trials: if B was chosen from 50 candidates, the p-value must be deflated.

**"You tried 50 configurations and picked the best. What is your p-value?"**
Not the naive one. The winner is a maximum of 50 draws, so its expected Sharpe (or score) is inflated. Use the Deflated Sharpe Ratio, PBO, or a final untouched holdout. Report the number of trials with the result.

**"How do you spot leakage in a pipeline?"**
Trace every step that learns parameters (scaler, imputer, encoder, feature selector, target encoder) and check it is fit inside the fold. Check every feature's timestamp against the label window. Check duplicates and entity overlap. If a score is too good, ablate the suspicious feature.

**"How do you monitor without labels?"**
Input drift, prediction distribution, interval coverage, proxy outcomes, and agreement with a fast proxy series. When labels arrive, score only mature rows and compare with the proxy. Set alerts with owners, and tune thresholds on historical false-alarm rates.

**"When do you retrain?"**
Scheduled, triggered, or both, but backtest the policy: compare the error path of "retrain every k" vs "retrain on trigger". Promote through shadow/canary and keep a rollback.

**"Your hierarchy must add up. What do you do?"**
Reconcile: bottom-up as the baseline, MinT (or OLS) when you have a covariance estimate, and evaluate at every level, not just the bottom.

**"Intermittent demand: your MAE is great."**
Probably because the forecast is zero. Check the aggregate error, the fill rate and the inventory cost; consider Croston/SBA/TSB and a classification of the demand pattern first.

**"Are your 95% intervals really 95%?"**
Measure empirical coverage, PIT histogram and interval width on the test window. If coverage is off, recalibrate (conformal, or adaptive conformal under drift) and re-check.

## One-screen card

| Layer | The question | The default tool |
|---|---|---|
| Split | Is the test strictly after the train, and as long as the horizon? | walk-forward / rolling origin, `TimeSeriesSplit(gap=h)` |
| Leakage | Does every feature use only data available at `t`? | pipeline inside the fold, `shift(h)`, point-in-time joins |
| Metric | Does it measure the decision? | MASE/RMSSE + CRPS/pinball + business cost |
| Comparison | Is the winner beyond selection noise? | DM test, model confidence set, DSR/PBO, final holdout |
| Production | Does the live path match the backtest? | feature parity tests, drift/coverage monitors, shadow + canary |
| Policy | When do we retrain and how do we roll back? | backtest the retraining policy, champion–challenger |

## What is still missing

- **A hands-on notebook** applying the protocol to one public dataset (M5 or a UCI series) with the fold geometry, the DM test and a PBO calculation in code.
- **A worked leakage example**: a deliberately leaky pipeline and its honest counterpart, with the score gap.
- **Detector tuning**: DDM/ADWIN false-alarm rates on real error streams.
- **The full MinT derivation** (it is summarised here; the paper is the source).

## Related on BackpropBytes

- [Time Series Forecasting](../notes/time-series-forecasting.html) — the same-section long read: ARIMA, the ML reframe, walk-forward validation, Prophet, production.
- [Supervised Learning](../notes/supervised-learning-nice-to-know-supervised-learning.html) — the supervised-learning framing that the ML reframe builds on.
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html#time-series-survival) — the part and section this topic belongs to.
