# Time Series Forecasting

*Stationarity · ARIMA · Walk-forward · Feature Engineering · Prophet*

## Idea
In a time series, order matters and the data has memory. You check autocorrelation and stationarity, model with ARIMA or turn the problem into supervised learning with past-only features, and always validate by walking forward in time.

## Picture
```mermaid
flowchart LR
  A["Daily sales series"] --> B["Plot, ACF and PACF"]
  B --> C["Stationary? ADF and KPSS"]
  C -->|"no"| D["Difference or log transform"]
  C -->|"yes"| E["Choose model"]
  D --> E
  E --> F["ARIMA or SARIMA"]
  E --> G["ML reframe: lag, rolling, calendar, Fourier features"]
  G --> H["LightGBM on detrended target"]
  F --> I["Walk-forward validation"]
  H --> I
  I --> J["Production: monitor drift, retrain"]
```

Time series forecasting felt like different physics next to standard regression and classification. ARIMA(1,1,2). Differencing for stationarity. Easy way to change subject. But once data has time axis, need different toolkit. Here dive.

Time series forecasting = predicting future values from past observations where order matters. Shows up everywhere — tomorrow's sales, next hour's server load, next quarter's revenue. Field started in 1970s with Box and Jenkins' ARIMA methodology. Recent years added gradient boosted trees, transformer architectures, and foundation models that forecast on unseen data.

## Why Time Series Is a Different Animal

Imagine small coffee shop. You track daily cup sales for year. Now want next week prediction. First few days:

```text
Day 1 (Mon):  142 cups
Day 2 (Tue):  137 cups
Day 3 (Wed):  145 cups
Day 4 (Thu):  139 cups
Day 5 (Fri):  168 cups
Day 6 (Sat):  210 cups
Day 7 (Sun):  195 cups
```

Most ML so far treats data points as **independent and identically distributed** — i.i.d. Each row = random draw from same underlying distribution, unrelated to other rows. Shuffle rows. Random train/test split. Nothing breaks.

Time series breaks that assumption at root: each observation depends on earlier ones. Monday's 142 cups says something about Tuesday. Friday's spike hints at Saturday. Last December's holiday rush predicts this December's. Data has memory. Ignore memory — shuffle rows, treat them like independent customer records — model looks brilliant in evaluation, fails on reality.

One fact — temporal dependence — changes everything. Validation. Feature engineering. Data splits. Scaling. Deployment. Reason time series feels like different discipline. Because it is.

## Autocorrelation — The Property That Changes Everything

Back at coffee shop. Plot sales. Busy days follow busy days. Slow days cluster with slow days. Not coincidence. Defining time series property. Has name.

**Autocorrelation** = correlation of signal with delayed version of itself. Compare daily cup sales with previous day. Monday high, Tuesday high too. Lag 1 autocorrelation. Compare each day with same day last week. Monday resembles last Monday. Lag 7 autocorrelation.

Measure it exactly. **Autocorrelation function** (ACF) gives correlation between series and itself at each lag. Plot shows which past time steps carry signal. Spike at lag 7 in daily data = weekly pattern. Spike at lag 365 = yearly seasonality. **Partial autocorrelation function** (PACF) does subtler job — correlation at lag k after removing shorter lags, helping isolate direct dependencies from inherited ones.

Truth: ACF vs PACF confused me for embarrassingly long time. Click point: ACF asks "how similar is today to 7 days ago?" PACF asks "how similar is today to 7 days ago, above what days 1 through 6 already told us?" PACF strips correlation chain. Shows unique lag contribution.

These two plots — ACF and PACF — = first diagnostic tool for any time series. They show memory depth, seasonality, and possible lag count. We'll use them again and again.

## Stationarity — Taming the Wandering Series

Coffee shop grows. Year one averages 150 cups/day. Year two, 200. Year three, 260. Mean drifts upward. Variance may grow too — best days get wilder as shop gets popular. Model trained on year-one data misses year three badly. Statistical ground shifts under feet.

**Stationary** series has statistical properties — mean, variance, autocorrelation structure — that stay stable over time. Take random chunks from series; they look like same distribution. Most classical forecasting models were built for stationary data. Feed rising trend, get forecasts mathematically valid but practically useless.

How know series is stationary? Plot first. Always. If you see trend, expanding variance, or drifting mean, series not stationary. Eyeballing helps only so much. Formal tests next.

**Augmented Dickey-Fuller (ADF) test** = workhorse. Null hypothesis: series has **unit root** — technical way to say non-stationary. p-value below 0.05: reject null, call series stationary. **KPSS test** flips logic: null says series IS stationary. Reject it, get non-stationarity. Use both together for clearest picture. ADF says stationary and KPSS agrees: solid ground. They disagree: likely trend-stationary series needing more investigation.

```python
from statsmodels.tsa.stattools import adfuller, kpss

# ADF: null = non-stationary. Small p → stationary.
adf_stat, adf_p, _, _, _, _ = adfuller(series)

# KPSS: null = stationary. Small p → NOT stationary.
kpss_stat, kpss_p, _, _ = kpss(series, regression="c")
# Both agree the series is stationary? Great. Proceed.
# They disagree? Investigate trend-stationarity.
```

If series isn't stationary, common fix = **differencing** — subtract each value from previous one: y'(t) = y(t) − y(t−1). Instead of raw cup count drifting upward, model *change* in cup count bouncing around stable zero. One round not enough? Difference again. Variance grows with level? Apply log transform first to stabilize it.

Subtle point tripped me early. Stationarity not binary concern. Even ML models that do not formally require it — like gradient boosted trees — often learn stabler patterns from stationary inputs. Features stay more consistent across time. Model wastes less capacity learning that "200 cups" meant one thing in year one and another in year three.

## ARIMA — Building Prediction from Three Ideas

With autocorrelation and stationarity in hand, build most famous classical forecasting model from ground up. ARIMA = **AutoRegressive Integrated Moving Average**. Name looks scary. Parts are familiar.

Back to coffee shop. After differencing, stationary series of daily changes might look like this: +5, −3, +8, −2, +6. Goal: predict tomorrow's change.

**AutoRegressive** part says: tomorrow's value = weighted sum of recent past values. Use two lags (p=2): ŷ(t) = φ₁·y(t−1) + φ₂·y(t−2). In coffee shop, maybe φ₁ = 0.6 and φ₂ = 0.2. Tomorrow's predicted change = 0.6 times today's change + 0.2 times yesterday's change. Model says recent momentum matters. Lag count (p) usually comes from PACF plot — significant spikes show direct dependencies.

Autoregression alone misses piece. What about mistakes? Predict +4 yesterday, actual +6, error = +2. Error may carry signal — maybe model undershoots on busy days. **Moving Average** part adds past forecast errors: ŷ(t) = θ₁·ε(t−1) + θ₂·ε(t−2), where ε = previous prediction errors. Self-correcting mechanism. Error lag count (q) comes from ACF plot of residuals.

**Integrated** part = differencing discussed earlier — ARIMA's "I". Parameter d says how many times series was differenced to reach stationarity. d=1 means differenced once. d=2 means differenced differences.

Put together, ARIMA(p, d, q) gives model with p autoregressive lags, d differencing steps, q moving average terms. Seasonal version, **SARIMA**, adds second parameter set (P, D, Q, m) for repeating patterns — like coffee shop's weekly cycle with m=7.

```python
# Let pmdarima figure out the best parameters
from pmdarima import auto_arima

model = auto_arima(
    series,
    seasonal=True, m=7,  # weekly seasonality
    stepwise=True,
    suppress_warnings=True
)
forecast = model.predict(n_periods=14)  # next two weeks
```

Direct point: `auto_arima` does huge favor. Manually picking p, d, q from ACF/PACF plots and information criterion comparisons teaches you things, but automated search gets answer faster and usually more reliably. One watch item: seasonal period. You must tell it m=7 for weekly data or m=12 for monthly data. It cannot infer that alone.

ARIMA not relic. On short, clean, univariate series — one variable, few hundred data points, no external features — it stays hard to beat. Baseline first. Fancy ML model must beat ARIMA or extra complexity earns nothing.

Limitation clear too. ARIMA is linear. Handles one variable. Accepts no external features like "is there a holiday this week" or "what's weather forecast." For that, need different approach.

## The ML Reframe — Turning Forecasting into Supervised Learning

Key insight for modern approach: **you can rewrite any forecasting problem as a supervised learning problem** by engineering right features. Do that, use any tabular model — LightGBM, random forests, even linear regression.

Think about coffee shop owner. She predicts tomorrow's cups by checking today's cups, last Monday's, holiday status, recent trend. She builds features from past, then predicts future.

We do same mechanically. Take historical time series. For each time step, create columns for what we know then: yesterday's sales, last week's sales, rolling average of past 7 days, day of week, month. Each row becomes standard tabular data point with features and target. Target = value to predict. Features come only from past.

Reframe is powerful because it unlocks full supervised-learning toolkit — gradient boosted trees, feature importance, hyperparameter tuning, all of it. Catch: features are everything. Mediocre model with great temporal features crushes brilliant model with mediocre features. In time series ML, feature engineering is ball game.

## Feature Engineering — Where Time Series ML Lives or Dies

Build coffee shop feature set from scratch, one category at time.

### Lag Features

Most fundamental temporal features. If predicting cups sold on day t, create columns for day t−1, day t−2, day t−7 (same day last week), day t−14, day t−28. Each lag captures different memory. Lag 1 = momentum. Lag 7 = weekly cycle. Lag 28 = monthly rhythm.

How many lags? Check ACF plot from earlier. Significant spike at lag 7? Include lag 7. Autocorrelation dies after lag 3? Probably no need for lag 30. Let data decide.

```python
for lag in [1, 2, 3, 7, 14, 28]:
    df[f"lag_{lag}"] = df["cups"].shift(lag)
```

### Rolling Statistics

Lags capture exact past values. Rolling statistics capture recent *behavior*. Rolling mean of past 7 days tells model "busy stretch." Rolling standard deviation says "sales volatile lately." Rolling min and max capture recent extremes.

Trap here still bites me sometimes. When computing rolling mean, make sure current day stays out — current day IS target. That `.shift(1)` is mandatory. Without it, answer leaks into features. Model looks magical in development, fails in production when current day's value is unavailable.

```python
for window in [7, 14, 30]:
    # shift(1) ensures we only use PAST values, not the current day
    df[f"roll_mean_{window}"] = df["cups"].shift(1).rolling(window).mean()
    df[f"roll_std_{window}"] = df["cups"].shift(1).rolling(window).std()
```

### Calendar Features

Time itself carries signal. Often strongest signal available. Coffee shop sells more on weekends. More in December. More around holidays. These patterns are easy to encode and often beat fancy tricks.

```python
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
```

### Fourier Features for Seasonality

Calendar features like "month = 12" treat December as category. Fine, but model does not know December sits near January, or that seasonal curve rises smoothly through fall. **Fourier features** fix that by encoding time as smooth, periodic sine and cosine waves.

Idea: take time index t and period P (say, 365.25 for yearly seasonality), then create feature pairs: sin(2πkt/P) and cos(2πkt/P) for k = 1, 2, …, K. With K=1, you get one big smooth wave per year. Higher K gives wigglier patterns that capture finer seasonal detail. Prophet uses this under hood for seasonality.

```python
import numpy as np

period = 365.25
df["day_of_year"] = df["date"].dt.dayofyear
for k in range(1, 4):  # 3 harmonics
    df[f"sin_year_{k}"] = np.sin(2 * np.pi * k * df["day_of_year"] / period)
    df[f"cos_year_{k}"] = np.cos(2 * np.pi * k * df["day_of_year"] / period)
```

Beauty of Fourier features: they place December 31 and January 1 next to each other in feature space, which raw month integers never do. Downside: too many harmonics overfit seasonality. Start with 3–5. Adjust.

### The Golden Rule

Every feature must be computed using **only information available at prediction time**. No centered rolling windows. No tomorrow features. No statistics from full dataset before split. At each time point, ask: "If this were production and prediction happened now, would this number exist?" If no, leakage. Worst kind. Offline metrics look great, production model quietly underperforms.

## Walk-Forward Validation — The Only Honest Evaluation

Features engineered. Model built. Now real question: how well does it actually work? This is where first instinct usually goes wrong.

Standard K-fold cross-validation randomly shuffles data into folds. Fold 3 might hold March, fold 1 June. Model in fold 1 trains on June to predict March — learns future to predict past. Metrics mean nothing. They do not measure forecasting. They measure memorization.

**Walk-forward validation** fixes this. It mirrors production exactly: train on past, predict next time window, slide forward.

For coffee shop with two years of data, pattern might look like this: train on months 1–12, test on month 13. Then train on months 1–13, test on month 14. Then months 1–14, test on 15. Keep going. At every step, model has seen no future data. Average test scores tells you what to expect in production.

This is **expanding window** validation because training set grows each fold. Alternative: **sliding window**, where training window stays fixed — train on most recent 12 months, always. Use sliding when older data has become irrelevant. Consumer behavior shifts. Markets evolve. Sometimes last year's data hurts more than helps.

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(df):
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    # train is always BEFORE test in time. Always.
```

For financial data, even walk-forward may not be paranoid enough. Marcos López de Prado introduced **purged cross-validation**, adding two more protections. First, **purging**: if features use rolling window of 10 days, last 10 training days overlap test set through features. Remove overlapping samples. Second, **embargo** gap: also avoid few observations right after test set, because information can leak backward through rolling calculations. This matters in finance with overlapping returns and rolling features. In most other domains, standard walk-forward is enough.

## The Tree Extrapolation Trap

Problem catches almost everyone first time they apply gradient boosted trees to time series. Important enough for own section.

Coffee shop keeps growing. Year one averages 150 cups/day. Year two, 200. Year three, 260. Train LightGBM on all three years, ask for year four predictions, and output... plateaus near 260. Model refuses 300 or 350, even though upward trend looks obvious to you.

Not bug. Fundamental decision-tree property. Tree partitions feature space into rectangular regions and assigns each region constant value — average of training targets in that region. **Piecewise constant** function. It can output only values seen during training. If maximum cup count in training was 280, no split pattern will predict 290. Model cannot extrapolate beyond training range.

Seen senior engineers lose days to this. Fix: split problem in two. Let simple model handle trend — linear regression works well. Remove trend from data (subtract linear fit). Then let LightGBM handle rest: seasonality, day-of-week effects, holiday spikes, complex nonlinear patterns. At prediction time, add trend back.

```python
# Separate trend from everything else
from sklearn.linear_model import LinearRegression
import numpy as np
train_size = int(len(df) * 0.8)
time_idx = np.arange(len(df)).reshape(-1, 1)
trend_model = LinearRegression().fit(time_idx[:train_size], df["cups"][:train_size])
df["trend"] = trend_model.predict(np.arange(len(df)).reshape(-1, 1))
df["detrended"] = df["cups"] - df["trend"]

# Now train LightGBM on the detrended residuals
# At prediction time: final_pred = trend_model.predict(future_idx) + lgbm.predict(features)
```

Another approach: instead of predicting raw cup count, predict *difference* from previous day. Differences bounce around zero regardless of overall level, so trees handle them naturally. Tradeoff: errors compound across multi-step horizons.

Community still not fully settled here. Some teams use hybrid models (linear trend + tree residuals). Others predict differences. A few use architectures like N-BEATS that handle trend natively. No general winner yet. Best choice likely depends on trend strength and stability.

## Prophet — What's Actually Inside

Facebook (now Meta) released Prophet in 2017. Popular fast because it made time series forecasting accessible to analysts who never heard of ARIMA. But most people treat it like black box. Open box.

Prophet is, at core, **generalized additive model**. It says time series decomposes into component sum: y(t) = g(t) + s(t) + h(t) + ε(t). Trend g(t) captures long-term growth. Seasonality s(t) captures repeating patterns. Holiday component h(t) captures specific dates like Christmas or Black Friday. ε(t) = noise no model can predict.

Trend component is **piecewise linear function** with automatically detected changepoints. Imagine line through coffee shop growth, but line can change slope at key moments — maybe second register opens, maybe competitor moves next door. Prophet places potential changepoints at evenly spaced intervals through first 80% of history, then uses regularization to decide which changepoints are real and which are noise. Result: trend line bends at meaningful moments without chasing every wiggle.

Seasonality component is built from **Fourier series** — same sine and cosine features from earlier. For yearly seasonality, Prophet fits sum of sine and cosine terms at different frequencies. More Fourier terms = more flexible seasonal curve. Default is ten terms for yearly seasonality, three for weekly. Clever part: it does not need to learn "Fridays are busier" as category fact. Fourier basis captures smooth weekly wave automatically.

Under hood, Prophet fits these parameters using Stan, probabilistic programming language. Default uses MAP (maximum a posteriori) estimation. Fast. Switch to MCMC sampling and you get full posterior distributions — uncertainty intervals with real probabilistic meaning.

Prophet shines on business time series with daily data, strong seasonality, holiday effects, missing values. Handles gaps gracefully. Gives interpretable components for stakeholders. Prophet struggles on high-frequency data (minute-level), multivariate problems (one series at time, no input features), and datasets where well-engineered LightGBM finds nonlinear patterns Prophet's additive structure cannot capture.

> **📍 Looking Ahead**
>
> Deep learning approaches to time series — including N-BEATS, Temporal Fusion Transformers, and foundation models like TimesFM — build on neural network architectures covered in Chapters 7–10. Finish those chapters first. Then background exists for why attention mechanisms and sequence models became competitive with classical forecasting methods.

## Production — Where Time Series Models Go to Die

Model that forecasts well in notebook can degrade silently in production. Time series production is uniquely nasty because world keeps changing and deployed model does not.

### Concept Drift

Coffee shop opens drive-through. Overnight, daily volume jumps 40% and weekday/weekend ratio shifts. Model trained on sit-in-only data now predicts world that no longer exists. This is **concept drift** — relationship between features and target changes over time. COVID was dramatic recent example: models trained on pre-2020 behavior became useless fast.

Fix: retrain regularly. Monitor prediction error over time. When error climbs — not if, when — retrain on recent data. Many production teams retrain daily or weekly by default, treating model like living system rather than one-time artifact.

### Horizon Degradation

Tomorrow's cup count is much easier than next month's. Accuracy degrades as forecast horizon extends, and degradation is non-linear. Model that's 95% accurate at 1-day ahead might fall to 70% at 7-day ahead and 50% at 30-day ahead. Always report performance per horizon, not one averaged number. Stakeholders need full truth: model predicts well — for how far out?

### The Leakage Hall of Shame

Time series leakage is nasty because it comes from many directions. Centered rolling features instead of backward-looking ones. Scaling full dataset before split — test-set mean and variance sneak into training. Using feature present in historical data but unavailable at prediction time, like "end-of-month total sales" when predicting mid-month. Fitting imputer on full dataset. Random train/test split instead of temporal split.

Every one of these mistakes produces same symptom: suspiciously good offline metrics and mysteriously bad production performance. Rule is tattoo-simple: fit everything on training data only. Scale on training data. Impute on training data. Compute statistics on training data. Test set and production data get transforms only, never fits.

## The Full Pattern — LightGBM from Start to Finish

Bring everything together into complete workflow. Pattern wins surprising number of forecasting competitions. First pattern I reach for on new time series problem.

```python
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

def create_features(df):
    df = df.copy()

    # Lag features: yesterday, last week, two weeks, four weeks
    for lag in [1, 7, 14, 28]:
        df[f"lag_{lag}"] = df["cups"].shift(lag)

    # Rolling statistics: backward-looking only (shift prevents leakage)
    for w in [7, 14, 30]:
        df[f"roll_mean_{w}"] = df["cups"].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = df["cups"].shift(1).rolling(w).std()

    # Calendar features
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)

    # Fourier features for yearly seasonality
    doy = df["date"].dt.dayofyear
    for k in range(1, 4):
        df[f"sin_{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        df[f"cos_{k}"] = np.cos(2 * np.pi * k * doy / 365.25)

    return df.dropna()

df = create_features(df)
features = [c for c in df.columns if c not in ["date", "cups"]]

# Walk-forward validation: always train on past, test on future
tscv = TimeSeriesSplit(n_splits=5)
scores = []
for train_idx, test_idx in tscv.split(df):
    tr, te = df.iloc[train_idx], df.iloc[test_idx]
    model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05,
                               num_leaves=31)
    model.fit(
        tr[features], tr["cups"],
        eval_set=[(te[features], te["cups"])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    preds = model.predict(te[features])
    scores.append(mean_absolute_error(te["cups"], preds))
print(f"Walk-forward MAE: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
```

Notice small details that make this correct instead of subtly broken. `.shift(1)` inside rolling calculations ensures we never peek at current day's value. `TimeSeriesSplit` ensures each fold trains strictly before it tests. Early stopping uses test fold for monitoring but does not leak — it watches performance on future window, exactly like held-out validation in production.

After training, call `model.feature_importances_`. Check what model actually used. If lag\_7 dominates, series has strong weekly seasonality. If rolling mean features rank high, recent momentum matters. If calendar features dominate, Prophet or simple seasonal decomposition might fit better. Important features tell you something about data.

## Recall
1. Why is random K-fold cross-validation wrong for time series?
2. What is the difference between the ACF and the PACF?
3. What do p, d and q mean in ARIMA(p, d, q)?
4. Why does a rolling-mean feature need `.shift(1)`?
5. Why does LightGBM plateau on a growing trend, and what is the fix?

<details><summary>Answers</summary>

1. It shuffles time, so the model trains on the future to predict the past. Metrics then measure memorization, not forecasting. Use walk-forward (expanding or sliding window) validation.
2. ACF asks how similar today is to k days ago. PACF asks the same after removing what the shorter lags already explain, so it shows each lag's direct contribution.
3. p = number of autoregressive lags, d = number of differencing steps, q = number of moving-average (past error) terms.
4. Without it the current day, which is the target, leaks into the feature. The model looks magical in development and fails in production.
5. Trees are piecewise constant and can only output values seen in training, so they cannot extrapolate. Fit the trend with a simple model such as linear regression, train LightGBM on the detrended values, and add the trend back at prediction time (or predict differences).

</details>

## Related on BackpropBytes
- [187 — Date and time features](../topics/187-date-and-time-features.html)
- [188 — Point-in-time feature extraction](../topics/188-point-in-time-feature-extraction.html)
- [183 — RANK and DENSE_RANK, LAG, LEAD, running aggregates](../topics/183-rank-and-dense-rank-lag-lead-running-aggregates.html)
- [102 — Stride tricks for windows](../topics/102-stride-tricks-for-windows.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
