# 158 — The ML reframe

**Part:** 04 Classical Machine Learning > Time Series & Survival
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section long reads → fetch primary sources (FPP3 ch. 5, 7, 10, 12; Taieb et al.; GBRT and tabular-tree papers; LightGBM docs; M4/M5 pages) → source notes → report

## The reframe in one line

A forecasting problem is a supervised learning problem with a time-dependent design matrix: row `t` is `(features known at t, target at t or t+h)`.

Formally, given a series `y_1 … y_T` and exogenous variables `x_t`:

1. Pick a horizon `h` and a feature map `φ_t` that depends only on `y_{≤t}` and `x_{≤t}`.
2. Build examples `(φ_t, y_{t+h})` for `t = w … T−h`.
3. Fit any regressor `f: φ → y`.
4. Forecast `ŷ_{T+h} = f(φ_T)`.

Nothing about step 3 is special to time: it can be a linear model, a random forest, a GBDT, or a neural net. The time lives entirely in `φ` and in how the data is split.

The reframe does **not** make the problem i.i.d. Two properties survive:

- **Rows overlap.** `φ_t` and `φ_{t+1}` share most of their lags, so the examples are dependent. The effective sample size is far below the row count, and standard errors from an i.i.d. view are too small.
- **The test set is the future.** Covariates drift and the relationship itself can drift (concept drift). A random K-fold split lets the model peek across time and is optimistic; walk-forward (rolling origin) validation is the honest split (FPP3 §5.10: https://otexts.com/fpp3/tscv.html). Topic 159 covers this in depth.

What the reframe buys you is the whole tabular toolkit: gradient boosted trees, random forests, splines, categorical handling, missing-value handling, monotone constraints, feature importance, and hyperparameter search (FPP3 §7.1: https://otexts.com/fpp3/regression.html).

Two ways to spend that toolkit:

- **Local model** — one model per series. Right when you have one long series and rich dynamics.
- **Global model** — one model across many series, with a series id as a categorical feature. More rows, shared patterns, and it works when each series is short (skforecast multi-series docs: https://skforecast.org/latest/user_guides/independent-multi-time-series-forecasting.html; M5, below).

The competition record mirrors the shift. M4 (2018) had 100,000 real series and explicitly pitted AI/ML entries against traditional statistical methods (https://mofc.unic.ac.cy/m4/); N-BEATS, a pure deep residual MLP, improved on the M4 winner by 3% (arXiv:1905.10437: https://arxiv.org/abs/1905.10437). M5 (2020) moved to Walmart retail: 42,840 hierarchical daily series, a 28-day horizon, covariates such as price, promotions and events, and four prediction intervals (50, 67, 95, 99%), with close to 6,000 participants (https://mofc.unic.ac.cy/m5-competition/). The reframe is what let those covariates enter as columns.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A series of values becomes a table. Each row holds lag 1, lag 2, day of week and the next value as target. The row for t plus 1 is buildable now; the row for t plus 2 needs a prediction first.">
<defs><marker id="p158d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="24" y="22">series y</text>
<rect class="bx" x="24" y="32" width="70" height="32" rx="5"/>
<text class="mono s" x="59" y="53" text-anchor="middle">y(t-2)</text>
<rect class="bx" x="102" y="32" width="70" height="32" rx="5"/>
<text class="mono s" x="137" y="53" text-anchor="middle">y(t-1)</text>
<rect class="bxa" x="180" y="32" width="70" height="32" rx="5"/>
<text class="mono s" x="215" y="53" text-anchor="middle">y(t)</text>
<rect class="bx" x="258" y="32" width="70" height="32" rx="5"/>
<text class="mono s" x="293" y="53" text-anchor="middle">y(t+1)</text>
<path class="ln" d="M240,64 V92" marker-end="url(#p158d1a)"/>
<text class="s m" x="250" y="84">one row per step</text>
<text class="s m" x="60" y="122" text-anchor="middle">row</text>
<text class="s m" x="170" y="122" text-anchor="middle">lag_1</text>
<text class="s m" x="270" y="122" text-anchor="middle">lag_2</text>
<text class="s m" x="356" y="122" text-anchor="middle">dow</text>
<text class="s m" x="428" y="122" text-anchor="middle">target</text>
<rect class="bx" x="24" y="130" width="432" height="28" rx="3"/>
<text class="mono s" x="60" y="149" text-anchor="middle">t</text>
<text class="mono s" x="170" y="149" text-anchor="middle">y(t-1)</text>
<text class="mono s" x="270" y="149" text-anchor="middle">y(t-2)</text>
<text class="mono s" x="356" y="149" text-anchor="middle">Tue</text>
<text class="mono s" x="428" y="149" text-anchor="middle">y(t)</text>
<rect class="bxa" x="24" y="162" width="432" height="28" rx="3"/>
<text class="mono s" x="60" y="181" text-anchor="middle">t+1</text>
<text class="mono s" x="170" y="181" text-anchor="middle">y(t)</text>
<text class="mono s" x="270" y="181" text-anchor="middle">y(t-1)</text>
<text class="mono s" x="356" y="181" text-anchor="middle">Wed</text>
<text class="mono s" x="428" y="181" text-anchor="middle">y(t+1)</text>
<rect class="bxw" x="24" y="194" width="432" height="28" rx="3"/>
<text class="mono s" x="60" y="213" text-anchor="middle">t+2</text>
<text class="mono s" x="170" y="213" text-anchor="middle">?</text>
<text class="mono s" x="270" y="213" text-anchor="middle">y(t)</text>
<text class="mono s" x="356" y="213" text-anchor="middle">Thu</text>
<text class="mono s" x="428" y="213" text-anchor="middle">y(t+2)</text>
<rect class="bxa" x="24" y="242" width="14" height="12"/>
<text class="s" x="44" y="253">buildable at origin t</text>
<rect class="bxw" x="220" y="242" width="14" height="12"/>
<text class="s" x="240" y="253">needs a prediction first</text>
<text class="s m" x="24" y="278">Same table, different target shift: h=1 predicts y(t+1), h=2 predicts y(t+2).</text>
</svg>
<figcaption>Shifting the series turns it into a design matrix; the target shift picks the horizon, and the last rows expose what is not known yet.</figcaption>
</figure>

## Feature engineering is the model

FPP3's regression chapter is effectively a catalogue of temporal predictors: trend, dummy variables, seasonal dummies, intervention variables, trading days, distributed lags, Easter, and Fourier terms (FPP3 §7.4: https://otexts.com/fpp3/useful-predictors.html). In an ML pipeline these are simply columns, plus interactions the model finds on its own.

A useful taxonomy for a row at origin `t`:

- **Past of the target** — lags, differences, rolling windows, expanding statistics.
- **Past of exogenous variables** — lagged price, lagged weather, lagged promotions.
- **Known future** — calendar, holidays, scheduled promotions, contractual events.
- **Unknown future** — price, weather, demand of related products. These need their own forecast or a scenario, or they cannot be features at horizon `h`.
- **Static** — store id, product category, region.

That last split is a design decision, not a detail: a feature you will not have at prediction time is leakage, however predictive it looks in training.

### Lag features and memory

`lag_k(t) = y_{t−k}`.

Each lag is a different memory: `k=1` is momentum, `k=7` the weekly cycle, `k=28` a monthly rhythm, `k=365` annual. Choose candidates from the ACF/PACF (FPP3 ch. 4: https://otexts.com/fpp3/features.html), from domain cycles, or from a lag plot; then let walk-forward validation prune.

```python
for k in (1, 7, 14, 28):
    df[f"lag_{k}"] = df.groupby("series_id")["y"].shift(k)
```

Lags are how the model remembers anything. Without them a row is only "today's calendar"; with them the target's history enters the design matrix. Costs: each lag loses `k` warm-up rows, correlated lags split importance, and long lag lists overfit. `shift` creates NaNs at the head; LightGBM handles missing values natively, or you drop the warm-up rows.

Lags of **differences** (`y_{t−1} − y_{t−2}`) are equally valid and often better on non-stationary series: after differencing, the model learns a change, not a level it has never seen (FPP3 §9.1: https://otexts.com/fpp3/stationarity.html).

### Rolling statistics

Lags give exact values; windows give behavior:

- rolling mean → recent level
- rolling std → volatility
- rolling min/max → recent extremes
- rolling median → robust level
- expanding mean → long-run level
- `ewm(halflife=7)` → recency-weighted level, the recursive, O(1)-memory version

The rule is the same for every window: it must end before the target.

```python
for w in (7, 14, 30):
    df[f"mean_{w}"] = df.groupby("series_id")["y"].transform(
        lambda s: s.shift(1).rolling(w).mean())
```

`.rolling(7)` at row `t` includes `y_t`. `.shift(1).rolling(7)` covers `t−7 … t−1`. For an `h`-step target the shift must be at least `h`: at origin `t`, a feature for row `t+h` may only use data up to `t`.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Timeline from t minus 7 to t plus 2. The target is t plus 2. A plain rolling 7 window on that row covers t minus 4 to t plus 2 and includes the target. Shift by 2 first, then the window covers t minus 6 to t and stops at the origin.">
<defs><marker id="p158d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="24" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="44" y="54" text-anchor="middle">t-7</text>
<rect class="bx" x="68" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="88" y="54" text-anchor="middle">t-6</text>
<rect class="bx" x="112" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="132" y="54" text-anchor="middle">t-5</text>
<rect class="bx" x="156" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="176" y="54" text-anchor="middle">t-4</text>
<rect class="bx" x="200" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="220" y="54" text-anchor="middle">t-3</text>
<rect class="bx" x="244" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="264" y="54" text-anchor="middle">t-2</text>
<rect class="bx" x="288" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="308" y="54" text-anchor="middle">t-1</text>
<rect class="bxa" x="332" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="352" y="54" text-anchor="middle">t</text>
<rect class="bx" x="376" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="396" y="54" text-anchor="middle">t+1</text>
<rect class="bxw" x="420" y="36" width="40" height="28" rx="4"/>
<text class="mono s" x="440" y="54" text-anchor="middle">t+2</text>
<text class="s wa" x="440" y="26" text-anchor="middle">target</text>
<line class="gr dash" x1="352" y1="70" x2="352" y2="190"/>
<text class="s m" x="352" y="206" text-anchor="middle">origin t</text>
<rect class="bxw" x="156" y="82" width="304" height="26" rx="4"/>
<text class="s" x="164" y="99">rolling(7): t-4 … t+2, leaks the target</text>
<rect class="bxo" x="68" y="124" width="304" height="26" rx="4"/>
<text class="s" x="76" y="141">shift(2).rolling(7): t-6 … t, known at the origin</text>
<path class="ln" d="M40,166 H460" marker-end="url(#p158d2a)"/>
<text class="s m" x="40" y="186">time</text>
<text class="s m" x="40" y="226">The window for row t+h must stop at t, so shift by h before rolling.</text>
</svg>
<figcaption>Same seven values, one row of difference: without the shift the window swallows the target, with it the window ends at the forecast origin.</figcaption>
</figure>

### Calendar and temporal features

Time itself carries signal, and it is usually the cheapest strong feature:

- **Categorical** — day of week, month, quarter, `is_weekend`, `is_holiday`, payday, school term.
- **Counters** — days since last promotion, days to Christmas, a trend index, age of the store.
- **Trading days** — the number of business days in a month varies; FPP3 §7.4 uses a trading-day predictor for exactly this.
- **Fourier terms** — smooth periodic features: `sin(2πkt/P)` and `cos(2πkt/P)` for `k = 1…K`. They make Dec 31 and Jan 1 neighbors on a circle, where month integers 12 and 1 are far apart. FPP3 §10.5 does harmonic regression this way (https://otexts.com/fpp3/dynamic.html). Too many harmonics overfit the seasonality; start with 3–5.

Calendar features are **known future**, which makes them safe for any horizon. Exogenous features such as price or weather are not: either lag them, forecast them, or feed scenarios.

### The golden rule

Every feature at row `t` must be computable at forecast origin `t`. Ask: "If this were production and I predicted now, would this number exist?"

The recurring leakage shapes:

- **Target leakage** — a rolling window that includes `y_t`, a centered window, a `max` over the whole series.
- **Split leakage** — scaling, imputing, target-encoding or feature selection fitted on all data before the split.
- **Future leakage** — using `y_{t+h}` in a feature, or joining a table "as of today" instead of "as of t".
- **Group leakage** — the same entity in train and test when the goal is generalization to new entities.

Kaufman et al. formalize leakage as a mismatch between the distribution a model sees in training and the one it meets in deployment; a feature unavailable at prediction time is exactly that mismatch, and it inflates evaluation while the production model quietly underperforms (Kaufman, Rosset, Perlich, *Leakage in data mining*, ACM TKDD 2012: https://doi.org/10.1145/2382577.2382579).

## Tree-based forecasting

Why trees dominate tabular time series ML:

- Rows are mixed-type (numeric lags, categorical day of week, booleans).
- Interactions such as `lag_7 × is_weekend` are found automatically.
- No scaling, invariant to monotone transforms.
- Native missing values (LightGBM).
- Monotone constraints when domain knowledge says "more yesterday means more today".
- Fast enough for hundreds of walk-forward refits.

Grinsztajn et al. show that on medium-sized tabular data, tree-based models still outperform deep learning (arXiv:2207.08815: https://arxiv.org/abs/2207.08815). Elsayed et al. take the same argument to forecasting: after turning series into windowed input, a GBRT beats eight state-of-the-art deep models across nine datasets (arXiv:2101.02118: https://arxiv.org/abs/2101.02118). That is the strongest argument for the reframe: the deep model is not the point, the *tabular representation* is.

Practical LightGBM knobs (https://lightgbm.readthedocs.io/en/latest/Parameters.html):

- `objective="regression_l1"` for MAE, `"regression"` for L2, `"quantile"` for intervals.
- `num_leaves` 31–255, `min_data_in_leaf` 20–100: the main capacity and smoothness controls.
- `learning_rate` 0.03–0.1 with early stopping on the walk-forward fold.
- `feature_fraction`, `bagging_fraction` for decorrelation.
- `categorical_feature` for day of week and series id.
- `monotone_constraints` to force a direction when the domain warrants it.
- `linear_tree=True` to fit linear functions in the leaves (see below); `linear_lambda` regularizes them.
- `path_smooth` smooths leaf values by the number of data points on the path.

### The tree extrapolation trap

A tree partitions the feature space; each leaf predicts a constant (for L2, the mean of the training targets in that leaf). Two consequences follow directly:

1. **Outside the training range, the prediction is the nearest leaf's constant.** A tree literally cannot continue a trend: beyond the last split the output is flat.
2. **Growing series break it twice.** The level is beyond anything seen, and the lag values at forecast time exceed the lags seen in training as soon as the series grows. Recursive forecasting then feeds those out-of-range values back in, so the flat plateau becomes the input of the next step.

The symptom is a forecast that looks plausible for a few steps and then goes flat or decays toward the last plateau, while the series keeps climbing.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Training points rise along a straight trend. The tree prediction follows them as a staircase and then stays flat after the last training x. The true trend keeps rising, so the gap grows with time.">
<text class="s m" x="44" y="28">value</text>
<text class="s m" x="274" y="28">last training x</text>
<line class="gr" x1="40" y1="220" x2="456" y2="220"/>
<line class="gr" x1="40" y1="220" x2="40" y2="40"/>
<line class="gr dash" x1="270" y1="40" x2="270" y2="220"/>
<path class="la dash" d="M60,204 L440,80"/>
<path class="lw" d="M60,201 H110 V188 H150 V175 H190 V162 H230 V149 H270 V136 H440"/>
<circle class="fm" cx="70" cy="201" r="4"/>
<circle class="fm" cx="110" cy="188" r="4"/>
<circle class="fm" cx="150" cy="175" r="4"/>
<circle class="fm" cx="190" cy="162" r="4"/>
<circle class="fm" cx="230" cy="149" r="4"/>
<circle class="fm" cx="270" cy="136" r="4"/>
<text class="s wa" x="360" y="126" text-anchor="middle">same leaf, constant</text>
<text class="s m" x="446" y="184" text-anchor="end">time</text>
<line class="la dash" x1="44" y1="250" x2="80" y2="250"/>
<text class="s" x="88" y="254">true trend</text>
<line class="lw" x1="250" y1="250" x2="286" y2="250"/>
<text class="s" x="294" y="254">tree prediction</text>
</svg>
<figcaption>A tree can interpolate between seen values but cannot continue a trend: past the last split every input lands in one leaf and the forecast is flat.</figcaption>
</figure>

Mitigations, in rough order of effectiveness:

- **Detrend first.** Fit a linear trend or a statistical model, boost trees on the residuals, add the trend back at prediction time (FPP3 §7.1 shows the trend predictor; the long read's LightGBM pattern does exactly this).
- **Difference the target.** Predict `Δy`, then integrate. The tree now models a change, which is closer to stationary.
- **Transform.** Log or Box-Cox tames multiplicative growth (FPP3 §5.6: https://otexts.com/fpp3/transformations.html).
- **Use linear leaves.** `linear_tree=True` in LightGBM fits a linear model in each leaf, so leaves extrapolate linearly; piecewise-linear trees accelerate GBDT convergence and improve accuracy over piecewise-constant ones (Shi, Li, Li, arXiv:1802.05640: https://arxiv.org/abs/1802.05640).
- **Hybrid.** Statistical model for trend and seasonality + tree for the remainder, or the reverse.
- **Clip at zero** for counts, and inspect long-horizon forecasts by eye.

Honest caveat: if the future genuinely lies outside the past's range, no model extrapolates reliably. The tree's flatness makes the failure visible; it does not fix it.

## Multi-step strategies

A one-step model predicts `y_{t+1}`. For `h` steps there are three standard strategies, and they differ in what they optimize, not just in cost.

### Recursive

Fit `f: φ_t → y_{t+1}`. To forecast `h` steps, append each prediction as if it were observed, recompute the lags and windows, and repeat.

- **Pros** — one model, any horizon, every lag is used, cheap to train.
- **Cons** — errors compound (variance grows with `h`), bias accumulates, the model sees its own outputs at prediction time (a distribution it never saw in training), and a tree's flat plateau feeds back into the next step. Prediction intervals require simulating paths, not just adding residual variance.
- Good for short horizons, stable series, and as a baseline.

### Direct

Fit one model per horizon: `f_h: φ_t → y_{t+h}` for `h = 1…H`.

- **Pros** — no feedback, each model optimizes exactly its horizon, training is parallelizable, and it is robust when `h` is long.
- **Cons** — `H×` the training cost, less data per model at large `h`, the horizons can disagree with each other (a non-monotone forecast path), and intermediate dynamics are ignored.

`skforecast.ForecasterDirect` is literally "one model per step" (https://skforecast.org/latest/user_guides/direct-multi-step-forecasting.html).

### MIMO (multiple-input multiple-output)

One model predicts the whole vector `(y_{t+1}, …, y_{t+h})` jointly, preserving cross-horizon dependence. It can be a multi-output linear model, a multi-output tree wrapper, or a neural head.

The empirical comparison matters: on 111 series from the NN5 competition, Taieb et al. found that **multiple-output strategies performed best**, that **deseasonalization uniformly improved accuracy**, and that input selection was more effective when combined with deseasonalization (Ben Taieb, Bontempi, Atiya, Sorjamaa, arXiv:1108.3259: https://arxiv.org/abs/1108.3259).

Practical hybrids are common: direct models per horizon that share the same feature set; recursive for the short part and direct for the long part; or recursive paths "rectified" by a direct model at the end.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Three strategies. Recursive uses one model whose output goes back in as a lag for the next step. Direct trains one model per horizon, all from the same origin. MIMO uses one model that outputs all horizons together.">
<defs><marker id="p158d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s h" x="24" y="20">recursive</text>
<text class="mono s" x="24" y="62">y(t)</text>
<rect class="bxa" x="100" y="42" width="72" height="34" rx="5"/>
<text class="s" x="136" y="63" text-anchor="middle">f</text>
<rect class="bx" x="220" y="42" width="58" height="34" rx="5"/>
<text class="mono s" x="249" y="63" text-anchor="middle">y1</text>
<rect class="bx" x="300" y="42" width="58" height="34" rx="5"/>
<text class="mono s" x="329" y="63" text-anchor="middle">y2</text>
<rect class="bx" x="380" y="42" width="58" height="34" rx="5"/>
<text class="mono s" x="409" y="63" text-anchor="middle">y3</text>
<path class="ln" d="M68,59 H96" marker-end="url(#p158d3a)"/>
<path class="ln" d="M172,59 H216" marker-end="url(#p158d3a)"/>
<path class="ln" d="M278,59 H296" marker-end="url(#p158d3a)"/>
<path class="ln" d="M358,59 H376" marker-end="url(#p158d3a)"/>
<path class="lw" d="M249,76 C249,108 136,108 136,80" marker-end="url(#p158d3a)"/>
<text class="s wa" x="196" y="114" text-anchor="middle">the output goes back in as a lag</text>
<text class="s h" x="24" y="140">direct</text>
<text class="mono s" x="24" y="170">y(t)</text>
<rect class="bxa" x="100" y="154" width="72" height="24" rx="4"/>
<text class="s" x="136" y="171" text-anchor="middle">f1</text>
<text class="mono s" x="200" y="171">y1</text>
<text class="mono s" x="24" y="196">y(t)</text>
<rect class="bxa" x="100" y="180" width="72" height="24" rx="4"/>
<text class="s" x="136" y="197" text-anchor="middle">f2</text>
<text class="mono s" x="200" y="197">y2</text>
<text class="mono s" x="24" y="222">y(t)</text>
<rect class="bxa" x="100" y="206" width="72" height="24" rx="4"/>
<text class="s" x="136" y="223" text-anchor="middle">f3</text>
<text class="mono s" x="200" y="223">y3</text>
<path class="ln" d="M60,166 H96" marker-end="url(#p158d3a)"/>
<path class="ln" d="M60,192 H96" marker-end="url(#p158d3a)"/>
<path class="ln" d="M60,218 H96" marker-end="url(#p158d3a)"/>
<text class="s m" x="300" y="200">one model per horizon,</text>
<text class="s m" x="300" y="216">all from the same origin</text>
<text class="s h" x="24" y="256">MIMO</text>
<text class="mono s" x="24" y="298">y(t)</text>
<rect class="bxa" x="100" y="280" width="80" height="34" rx="5"/>
<text class="s" x="140" y="301" text-anchor="middle">g</text>
<rect class="bx" x="240" y="280" width="196" height="34" rx="5"/>
<text class="mono s" x="338" y="301" text-anchor="middle">[ y1  y2  y3 ]</text>
<path class="ln" d="M68,297 H96" marker-end="url(#p158d3a)"/>
<path class="ln" d="M180,297 H236" marker-end="url(#p158d3a)"/>
<text class="s m" x="240" y="340">one model, all horizons together</text>
</svg>
<figcaption>Recursive spends one model and feeds it its own output; direct spends one model per horizon; MIMO predicts the whole horizon vector at once.</figcaption>
</figure>

Recommendation: always keep a recursive one-step baseline, add a direct model when `h` is long or the series is non-stationary, and try MIMO when the horizons are correlated. Compare with the same walk-forward folds.

## Feature importance over time

Feature importance is usually computed once, globally. For time series it should be a **time series itself**.

- **Global measures** — split gain (fast, biased toward high-cardinality features), permutation importance (breaks feature correlations when it shuffles), SHAP (additive, local, consistent; Lundberg and Lee, arXiv:1705.07874: https://arxiv.org/abs/1705.07874).
- **Slice by period** — compute importance per validation window or season. A model that leans on `lag_1` all year and on calendar features only in December is healthy; a model whose ranking flips after a regime change is drifting.
- **Watch distributions, not only error** — monitor the top-k features' drift (PSI, KS) alongside MAE. The error often moves only after the features have moved.

Two cautions. Correlated lags split credit arbitrarily, so group them ("all lags of `y`") before judging importance. And permutation importance with correlated features creates rows that never occur in reality; conditional SHAP or grouped permutation is safer.

## The full pattern: LightGBM start to finish

1. **Sort and regularize** by series and time; reindex to the full frequency so "yesterday" is really yesterday.
2. **Split by time first**, before any statistic is computed.
3. **Build features** — lags, shifted rolling windows, calendar/Fourier, known-future exogenous.
4. **Drop warm-up rows**; align each row with its target.
5. **Baselines** — seasonal naive, last value, linear trend. If the tree cannot beat them, stop.
6. **Train** with early stopping on a walk-forward fold, not on a random fold.
7. **Predict** recursively or directly; clip negatives; round counts.
8. **Score** with MAE/RMSE, MASE (scale-free; FPP3 §5.8: https://otexts.com/fpp3/accuracy.html), and RMSSE/WRMSSE when the series are hierarchical (M5 used WRMSSE).
9. **Inspect** residuals by horizon, by series, and by season; plot SHAP over time.
10. **Retrain and monitor** on a cadence; trigger on drift, not only on a calendar.

```python
df = df.sort_values(["series_id", "ds"])
g = df.groupby("series_id")["y"]
df["lag_1"], df["lag_7"] = g.shift(1), g.shift(7)
df["mean_7"] = g.shift(1).rolling(7).mean().reset_index(0, drop=True)
df["dow"] = df["ds"].dt.dayofweek
train = df[df["ds"] < cutoff].dropna()
model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05,
                         num_leaves=63, min_child_samples=40)
model.fit(train[FEATURES], train["y"])
```

The one-line version: **a time series is a table whose columns are built from the past, and every mistake in that construction (a window that sees the target, a tree that cannot extrapolate, a horizon fed its own output) shows up as a confident wrong forecast.**

## Sources

- FPP3: https://otexts.com/fpp3/ (regression ch. 7, useful predictors §7.4, accuracy §5.8, TSCV §5.10, dynamic regression ch. 10, Prophet ch. 12)
- Ben Taieb et al., *A review and comparison of strategies for multi-step ahead time series forecasting*, arXiv:1108.3259
- Elsayed et al., *Do we really need deep learning models for time series forecasting?*, arXiv:2101.02118
- Grinsztajn et al., *Why do tree-based models still outperform deep learning on typical tabular data?*, arXiv:2207.08815
- Shi, Li, Li, *Gradient Boosting With Piece-Wise Linear Regression Trees*, arXiv:1802.05640
- Lundberg and Lee, *A Unified Approach to Interpreting Model Predictions*, arXiv:1705.07874
- LightGBM parameters: https://lightgbm.readthedocs.io/en/latest/Parameters.html
- M4: https://mofc.unic.ac.cy/m4/ · M5: https://mofc.unic.ac.cy/m5-competition/ · M5 methods: https://github.com/Mcompetitions/M5-methods
- skforecast: https://skforecast.org/latest/ · mlforecast: https://nixtlaverse.nixtla.io/mlforecast/

## Relationship to the lane

Topic 157 builds the statistical forecasters (ARIMA, ETS, Prophet) and their baselines. Topic 158 keeps the same series but rewrites them as a supervised table, which is what makes GBDTs, global models, and feature importance possible. Topic 159 is the consequence: once the model is a supervised learner, the split and the backtest decide whether you believe it. Topic 160 changes the target from "a value at a date" to "time until an event".
