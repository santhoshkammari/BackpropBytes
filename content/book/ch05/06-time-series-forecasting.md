# Time Series Forecasting

*Stationarity · ARIMA · Walk-forward · Feature Engineering · Prophet*

## Idea
In a time series, order matters and the data has memory. You check autocorrelation and stationarity, model with ARIMA or turn the problem into supervised learning with past-only features, and always validate by walking forward in time.

## Picture
```mermaid
flowchart LR
    accTitle: Time Series Forecasting
    accDescr: Flowchart: Daily sales series; Plot, ACF and PACF; Stationary? ADF and KPSS; Difference or log transform; Choose model; ARIMA or SARIMA; ...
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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Days t minus 7 to t in a row. ACF at lag 7 measures how similar today is to 7 days ago in total, including the chain of links through days t minus 6 to t minus 1. PACF at lag 7 keeps only the direct link, after removing what lags 1 to 6 already explain."><title>Days t minus 7 to t in a row. ACF at lag 7 measures how similar today is to 7 days ago in total, including the chain of links through days t minus 6 to t minus 1. PACF at lag 7 keeps only the direct link, after removing what lags 1 to 6 already explain.</title><desc>ACF at lag 7 counts every route from 7 days ago to today; PACF keeps only the direct route.</desc>
<defs><marker id="b0506ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0506bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0506bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="32">ACF</text>
<text class="s m" x="57" y="32">total link: direct + through the chain</text>
<path class="la" d="M62,64 H80" marker-end="url(#b0506ba)"/>
<path class="la" d="M118,64 H136" marker-end="url(#b0506ba)"/>
<path class="la" d="M174,64 H192" marker-end="url(#b0506ba)"/>
<path class="la" d="M230,64 H248" marker-end="url(#b0506ba)"/>
<path class="la" d="M286,64 H304" marker-end="url(#b0506ba)"/>
<path class="la" d="M342,64 H360" marker-end="url(#b0506ba)"/>
<path class="la" d="M398,64 H416" marker-end="url(#b0506ba)"/>
<path class="la" d="M44,82 C104,130 376,130 436,84" marker-end="url(#b0506ba)"/>
<rect class="bxa" x="26" y="48" width="36" height="32" rx="5"/>
<text class="s" x="44" y="68.2" text-anchor="middle">t−7</text>
<rect class="bx" x="82" y="48" width="36" height="32" rx="5"/>
<text class="s" x="100" y="68.2" text-anchor="middle">t−6</text>
<rect class="bx" x="138" y="48" width="36" height="32" rx="5"/>
<text class="s" x="156" y="68.2" text-anchor="middle">t−5</text>
<rect class="bx" x="194" y="48" width="36" height="32" rx="5"/>
<text class="s" x="212" y="68.2" text-anchor="middle">t−4</text>
<rect class="bx" x="250" y="48" width="36" height="32" rx="5"/>
<text class="s" x="268" y="68.2" text-anchor="middle">t−3</text>
<rect class="bx" x="306" y="48" width="36" height="32" rx="5"/>
<text class="s" x="324" y="68.2" text-anchor="middle">t−2</text>
<rect class="bx" x="362" y="48" width="36" height="32" rx="5"/>
<text class="s" x="380" y="68.2" text-anchor="middle">t−1</text>
<rect class="bxa" x="418" y="48" width="36" height="32" rx="5"/>
<text class="s" x="436" y="68.2" text-anchor="middle">t</text>
<text class="h" x="20" y="162">PACF</text>
<text class="s m" x="66" y="162">direct link only</text>
<path class="ln dash" d="M62,194 H80" marker-end="url(#b0506bn)"/>
<path class="ln dash" d="M118,194 H136" marker-end="url(#b0506bn)"/>
<path class="ln dash" d="M174,194 H192" marker-end="url(#b0506bn)"/>
<path class="ln dash" d="M230,194 H248" marker-end="url(#b0506bn)"/>
<path class="ln dash" d="M286,194 H304" marker-end="url(#b0506bn)"/>
<path class="ln dash" d="M342,194 H360" marker-end="url(#b0506bn)"/>
<path class="ln dash" d="M398,194 H416" marker-end="url(#b0506bn)"/>
<path class="lo" d="M44,212 C104,260 376,260 436,214" marker-end="url(#b0506bo)"/>
<rect class="bxa" x="26" y="178" width="36" height="32" rx="5"/>
<text class="s" x="44" y="198.2" text-anchor="middle">t−7</text>
<rect class="bx" x="82" y="178" width="36" height="32" rx="5"/>
<text class="s" x="100" y="198.2" text-anchor="middle">t−6</text>
<rect class="bx" x="138" y="178" width="36" height="32" rx="5"/>
<text class="s" x="156" y="198.2" text-anchor="middle">t−5</text>
<rect class="bx" x="194" y="178" width="36" height="32" rx="5"/>
<text class="s" x="212" y="198.2" text-anchor="middle">t−4</text>
<rect class="bx" x="250" y="178" width="36" height="32" rx="5"/>
<text class="s" x="268" y="198.2" text-anchor="middle">t−3</text>
<rect class="bx" x="306" y="178" width="36" height="32" rx="5"/>
<text class="s" x="324" y="198.2" text-anchor="middle">t−2</text>
<rect class="bx" x="362" y="178" width="36" height="32" rx="5"/>
<text class="s" x="380" y="198.2" text-anchor="middle">t−1</text>
<rect class="bxa" x="418" y="178" width="36" height="32" rx="5"/>
<text class="s" x="436" y="198.2" text-anchor="middle">t</text>
<text class="s m" x="240" y="282" text-anchor="middle">dashed: already explained by lags 1 to 6</text>
</svg>
<figcaption>ACF at lag 7 counts every route from 7 days ago to today; PACF keeps only the direct route.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="ARIMA pipeline: raw cups are differenced once, d equal 1, into daily changes plus 5, minus 3, plus 8, minus 2, plus 6. The AR part with phi 1 equal 0.6 and phi 2 equal 0.2 predicts 0.6 times 6 plus 0.2 times minus 2 equals 3.2. The MA part adds theta times past errors. The predicted change is added back to today."><title>ARIMA pipeline: raw cups are differenced once, d equal 1, into daily changes plus 5, minus 3, plus 8, minus 2, plus 6. The AR part with phi 1 equal 0.6 and phi 2 equal 0.2 predicts 0.6 times 6 plus 0.2 times minus 2 equals 3.2. The MA part adds theta times past errors. The predicted change is added back to today.</title><desc>Difference to get stable changes, predict the next change from past changes (AR) and past errors (MA), then undo the difference.</desc>
<defs><marker id="b0506da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="14" y="20" width="98" height="44" rx="5"/>
<text class="s" x="63" y="38.2" text-anchor="middle">raw cups</text>
<text class="s m" x="63" y="54.2" text-anchor="middle">trending</text>
<path class="la" d="M112,42 H128" marker-end="url(#b0506da)"/>
<rect class="bxa" x="132" y="20" width="98" height="44" rx="5"/>
<text class="s" x="181" y="38.2" text-anchor="middle">difference</text>
<text class="s m" x="181" y="54.2" text-anchor="middle">d = 1</text>
<path class="la" d="M230,42 H246" marker-end="url(#b0506da)"/>
<rect class="bxa" x="250" y="20" width="98" height="44" rx="5"/>
<text class="s" x="299" y="38.2" text-anchor="middle">AR + MA</text>
<text class="s m" x="299" y="54.2" text-anchor="middle">p and q</text>
<path class="la" d="M348,42 H364" marker-end="url(#b0506da)"/>
<rect class="bxo" x="368" y="20" width="98" height="44" rx="5"/>
<text class="s" x="417" y="38.2" text-anchor="middle">add back</text>
<text class="s m" x="417" y="54.2" text-anchor="middle">to today</text>
<line class="ln" x1="60" y1="203.8" x2="360" y2="203.8"/>
<rect class="bx" x="69" y="146.2" width="32" height="57.6" rx="0"/>
<text class="s" x="85" y="140.2" text-anchor="middle">+5</text>
<rect class="bx" x="119" y="203.8" width="32" height="34.7" rx="0"/>
<text class="s" x="135" y="254.5" text-anchor="middle">−3</text>
<rect class="bx" x="169" y="111.5" width="32" height="92.3" rx="0"/>
<text class="s" x="185" y="105.5" text-anchor="middle">+8</text>
<rect class="bx" x="219" y="203.8" width="32" height="23.1" rx="0"/>
<text class="s" x="235" y="242.9" text-anchor="middle">−2</text>
<rect class="bx" x="269" y="134.6" width="32" height="69.2" rx="0"/>
<text class="s" x="285" y="128.6" text-anchor="middle">+6</text>
<rect class="bxo" x="319" y="166.9" width="32" height="36.9" rx="0"/>
<text class="s ok" x="335" y="160.9" text-anchor="middle">+3.2</text>
<text class="s m" x="235" y="270" text-anchor="middle">yesterday</text>
<text class="s m" x="285" y="286" text-anchor="middle">today</text>
<text class="s ok" x="335" y="270" text-anchor="middle">tomorrow</text>
<text class="s" x="370" y="120">AR(2):</text>
<text class="s" x="370" y="140">0.6 × (+6)</text>
<text class="s" x="370" y="158">+ 0.2 × (−2)</text>
<text class="s ok" x="370" y="176">= +3.2</text>
<text class="s m" x="370" y="210">MA adds</text>
<text class="s m" x="370" y="226">θ × past</text>
<text class="s m" x="370" y="242">errors</text>
<text class="s" x="14" y="316">ARIMA(p, d, q): p AR lags, d differences, q MA terms</text>
</svg>
<figcaption>Difference to get stable changes, predict the next change from past changes (AR) and past errors (MA), then undo the difference.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The week of sales 142, 137, 145, 139, 168, 210, 195 becomes a table. Each row has lag 1 and lag 2 as features and that day as the target, for example day 5: lag 1 is 139, lag 2 is 145, target 168."><title>The week of sales 142, 137, 145, 139, 168, 210, 195 becomes a table. Each row has lag 1 and lag 2 as features and that day as the target, for example day 5: lag 1 is 139, lag 2 is 145, target 168.</title><desc>Shift the series to make lag columns; each day becomes one tabular row whose features come only from the past.</desc>
<text class="s m" x="20" y="22">series: cups per day</text>
<rect class="bx" x="20" y="30" width="56" height="40" rx="5"/>
<text class="s m" x="48" y="46.2" text-anchor="middle">day 1</text>
<text class="s" x="48" y="62.2" text-anchor="middle">142</text>
<rect class="bx" x="82" y="30" width="56" height="40" rx="5"/>
<text class="s m" x="110" y="46.2" text-anchor="middle">day 2</text>
<text class="s" x="110" y="62.2" text-anchor="middle">137</text>
<rect class="bxa" x="144" y="30" width="56" height="40" rx="5"/>
<text class="s m" x="172" y="46.2" text-anchor="middle">day 3</text>
<text class="s" x="172" y="62.2" text-anchor="middle">145</text>
<rect class="bxa" x="206" y="30" width="56" height="40" rx="5"/>
<text class="s m" x="234" y="46.2" text-anchor="middle">day 4</text>
<text class="s" x="234" y="62.2" text-anchor="middle">139</text>
<rect class="bxa" x="268" y="30" width="56" height="40" rx="5"/>
<text class="s m" x="296" y="46.2" text-anchor="middle">day 5</text>
<text class="s" x="296" y="62.2" text-anchor="middle">168</text>
<rect class="bx" x="330" y="30" width="56" height="40" rx="5"/>
<text class="s m" x="358" y="46.2" text-anchor="middle">day 6</text>
<text class="s" x="358" y="62.2" text-anchor="middle">210</text>
<rect class="bx" x="392" y="30" width="56" height="40" rx="5"/>
<text class="s m" x="420" y="46.2" text-anchor="middle">day 7</text>
<text class="s" x="420" y="62.2" text-anchor="middle">195</text>
<text class="s m" x="70" y="112" text-anchor="middle">day</text>
<text class="s m" x="190" y="112" text-anchor="middle">lag_1</text>
<text class="s m" x="300" y="112" text-anchor="middle">lag_2</text>
<text class="s m" x="410" y="112" text-anchor="middle">target</text>
<rect class="bx" x="20" y="122" width="440" height="28" rx="3"/>
<text class="s" x="70" y="141" text-anchor="middle">3</text>
<text class="s" x="190" y="141" text-anchor="middle">137</text>
<text class="s" x="300" y="141" text-anchor="middle">142</text>
<text class="s" x="410" y="141" text-anchor="middle">145</text>
<rect class="bx" x="20" y="154" width="440" height="28" rx="3"/>
<text class="s" x="70" y="173" text-anchor="middle">4</text>
<text class="s" x="190" y="173" text-anchor="middle">145</text>
<text class="s" x="300" y="173" text-anchor="middle">137</text>
<text class="s" x="410" y="173" text-anchor="middle">139</text>
<rect class="bxa" x="20" y="186" width="440" height="28" rx="3"/>
<text class="s" x="70" y="205" text-anchor="middle">5</text>
<text class="s" x="190" y="205" text-anchor="middle">139</text>
<text class="s" x="300" y="205" text-anchor="middle">145</text>
<text class="s ok" x="410" y="205" text-anchor="middle">168</text>
<rect class="bx" x="20" y="218" width="440" height="28" rx="3"/>
<text class="s" x="70" y="237" text-anchor="middle">6</text>
<text class="s" x="190" y="237" text-anchor="middle">168</text>
<text class="s" x="300" y="237" text-anchor="middle">139</text>
<text class="s" x="410" y="237" text-anchor="middle">210</text>
<rect class="bx" x="20" y="250" width="440" height="28" rx="3"/>
<text class="s" x="70" y="269" text-anchor="middle">7</text>
<text class="s" x="190" y="269" text-anchor="middle">210</text>
<text class="s" x="300" y="269" text-anchor="middle">168</text>
<text class="s" x="410" y="269" text-anchor="middle">195</text>
<text class="s m" x="20" y="308">Highlighted days 3, 4, 5 make row 5.</text>
</svg>
<figcaption>Shift the series to make lag columns; each day becomes one tabular row whose features come only from the past.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Days t minus 8 to t. Rolling 7 without shift covers t minus 6 to t and so includes the target day t: leakage. Shift 1 then rolling 7 covers t minus 7 to t minus 1: past only."><title>Days t minus 8 to t. Rolling 7 without shift covers t minus 6 to t and so includes the target day t: leakage. Shift 1 then rolling 7 covers t minus 7 to t minus 1: past only.</title><desc>Without .shift(1) the 7-day window includes the target day itself; with it, the window ends yesterday.</desc>
<rect class="bx" x="22" y="30" width="46" height="30" rx="5"/>
<text class="s" x="45" y="49.2" text-anchor="middle">t−8</text>
<rect class="bx" x="72" y="30" width="46" height="30" rx="5"/>
<text class="s" x="95" y="49.2" text-anchor="middle">t−7</text>
<rect class="bx" x="122" y="30" width="46" height="30" rx="5"/>
<text class="s" x="145" y="49.2" text-anchor="middle">t−6</text>
<rect class="bx" x="172" y="30" width="46" height="30" rx="5"/>
<text class="s" x="195" y="49.2" text-anchor="middle">t−5</text>
<rect class="bx" x="222" y="30" width="46" height="30" rx="5"/>
<text class="s" x="245" y="49.2" text-anchor="middle">t−4</text>
<rect class="bx" x="272" y="30" width="46" height="30" rx="5"/>
<text class="s" x="295" y="49.2" text-anchor="middle">t−3</text>
<rect class="bx" x="322" y="30" width="46" height="30" rx="5"/>
<text class="s" x="345" y="49.2" text-anchor="middle">t−2</text>
<rect class="bx" x="372" y="30" width="46" height="30" rx="5"/>
<text class="s" x="395" y="49.2" text-anchor="middle">t−1</text>
<rect class="bxw" x="422" y="30" width="46" height="30" rx="5"/>
<text class="s" x="445" y="49.2" text-anchor="middle">t</text>
<text class="s wa" x="445" y="76" text-anchor="middle">target</text>
<rect class="bxw" x="122" y="96" width="346" height="26" rx="4"/>
<text class="s" x="130" y="114">.rolling(7): t−6 … t, leaks target</text>
<rect class="bxo" x="72" y="150" width="346" height="26" rx="4"/>
<text class="s" x="80" y="168">.shift(1).rolling(7): t−7 … t−1</text>
<text class="s m" x="20" y="206">Same rule for every feature: only values known before day t.</text>
</svg>
<figcaption>Without .shift(1) the 7-day window includes the target day itself; with it, the window ends yesterday.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: day of year mapped around a circle with sine and cosine; December 31 and January 1 sit next to each other. Right: month as an integer on a line; December, 12, and January, 1, are 11 apart."><title>Left: day of year mapped around a circle with sine and cosine; December 31 and January 1 sit next to each other. Right: month as an integer on a line; December, 12, and January, 1, are 11 apart.</title><desc>sin and cos put the year on a circle, so Dec 31 and Jan 1 are neighbors; a month number puts them at opposite ends.</desc>
<circle class="ln" cx="120" cy="140" r="90"/>
<line class="gr" x1="16" y1="140" x2="224" y2="140"/>
<line class="gr" x1="120" y1="36" x2="120" y2="244"/>
<circle class="fo" cx="209.987" cy="138.452" r="5"/>
<text class="s ok" x="219.987" y="132.452">Jan 1</text>
<circle class="fo" cx="209.999" cy="140.387" r="5"/>
<text class="s ok" x="219.999" y="158.387">Dec 31</text>
<circle class="fm" cx="120.484" cy="50.0013" r="3.5"/>
<text class="s" x="120.484" y="40.0013" text-anchor="middle">Apr 1</text>
<circle class="fm" cx="30.0052" cy="139.032" r="3.5"/>
<text class="s" x="40.0052" y="143.032">Jul 1</text>
<circle class="fm" cx="120.097" cy="230" r="3.5"/>
<text class="s" x="120.097" y="250" text-anchor="middle">Oct 1</text>
<text class="s m" x="120" y="268" text-anchor="middle">(cos, sin) of 2π·day / 365.25</text>
<line class="ln" x1="290" y1="140" x2="466" y2="140"/>
<circle class="fw" cx="290" cy="140" r="5"/>
<circle class="fm" cx="306" cy="140" r="3.5"/>
<circle class="fm" cx="322" cy="140" r="3.5"/>
<circle class="fm" cx="338" cy="140" r="3.5"/>
<circle class="fm" cx="354" cy="140" r="3.5"/>
<circle class="fm" cx="370" cy="140" r="3.5"/>
<circle class="fm" cx="386" cy="140" r="3.5"/>
<circle class="fm" cx="402" cy="140" r="3.5"/>
<circle class="fm" cx="418" cy="140" r="3.5"/>
<circle class="fm" cx="434" cy="140" r="3.5"/>
<circle class="fm" cx="450" cy="140" r="3.5"/>
<circle class="fw" cx="466" cy="140" r="5"/>
<text class="s wa" x="290" y="162" text-anchor="middle">1</text>
<text class="s wa" x="466" y="162" text-anchor="middle">12</text>
<path class="lw dash" d="M290,128 C330,80 426,80 466,128"/>
<text class="s wa" x="378" y="88" text-anchor="middle">11 apart</text>
<text class="s m" x="378" y="186" text-anchor="middle">month as a number</text>
</svg>
<figcaption>sin and cos put the year on a circle, so Dec 31 and Jan 1 are neighbors; a month number puts them at opposite ends.</figcaption>
</figure>

### The Golden Rule

Every feature must be computed using **only information available at prediction time**. No centered rolling windows. No tomorrow features. No statistics from full dataset before split. At each time point, ask: "If this were production and prediction happened now, would this number exist?" If no, leakage. Worst kind. Offline metrics look great, production model quietly underperforms.

## Walk-Forward Validation — The Only Honest Evaluation

Features engineered. Model built. Now real question: how well does it actually work? This is where first instinct usually goes wrong.

Standard K-fold cross-validation randomly shuffles data into folds. Fold 3 might hold March, fold 1 June. Model in fold 1 trains on June to predict March — learns future to predict past. Metrics mean nothing. They do not measure forecasting. They measure memorization.

**Walk-forward validation** fixes this. It mirrors production exactly: train on past, predict next time window, slide forward.

For coffee shop with two years of data, pattern might look like this: train on months 1–12, test on month 13. Then train on months 1–13, test on month 14. Then months 1–14, test on 15. Keep going. At every step, model has seen no future data. Average test scores tells you what to expect in production.

This is **expanding window** validation because training set grows each fold. Alternative: **sliding window**, where training window stays fixed — train on most recent 12 months, always. Use sliding when older data has become irrelevant. Consumer behavior shifts. Markets evolve. Sometimes last year's data hurts more than helps.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Months 1 to 16 across. Expanding window: train on 1 to 12, test 13; train 1 to 13, test 14; train 1 to 14, test 15. Sliding window: train on the latest 12 months each time, 1 to 12, then 2 to 13, then 3 to 14. Test is always after train."><title>Months 1 to 16 across. Expanding window: train on 1 to 12, test 13; train 1 to 13, test 14; train 1 to 14, test 15. Sliding window: train on the latest 12 months each time, 1 to 12, then 2 to 13, then 3 to 14. Test is always after train.</title><desc>Each fold trains only on the past and tests on the next month; expanding keeps all history, sliding keeps the latest 12 months.</desc>
<text class="s m" x="64" y="22">month →</text>
<text class="s m" x="76" y="40" text-anchor="middle">1</text>
<text class="s m" x="340" y="40" text-anchor="middle">12</text>
<text class="s m" x="436" y="40" text-anchor="middle">16</text>
<text class="s" x="20" y="66">Expanding window</text>
<text class="s m" x="56" y="91" text-anchor="end">f1</text>
<rect class="bxa" x="65" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="89" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="113" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="137" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="161" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="185" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="209" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="233" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="257" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="281" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="305" y="76" width="22" height="20" rx="2"/>
<rect class="bxa" x="329" y="76" width="22" height="20" rx="2"/>
<rect class="bxo" x="353" y="76" width="22" height="20" rx="2"/>
<rect class="bx" x="377" y="76" width="22" height="20" rx="2"/>
<rect class="bx" x="401" y="76" width="22" height="20" rx="2"/>
<rect class="bx" x="425" y="76" width="22" height="20" rx="2"/>
<text class="s m" x="56" y="117" text-anchor="end">f2</text>
<rect class="bxa" x="65" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="89" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="113" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="137" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="161" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="185" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="209" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="233" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="257" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="281" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="305" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="329" y="102" width="22" height="20" rx="2"/>
<rect class="bxa" x="353" y="102" width="22" height="20" rx="2"/>
<rect class="bxo" x="377" y="102" width="22" height="20" rx="2"/>
<rect class="bx" x="401" y="102" width="22" height="20" rx="2"/>
<rect class="bx" x="425" y="102" width="22" height="20" rx="2"/>
<text class="s m" x="56" y="143" text-anchor="end">f3</text>
<rect class="bxa" x="65" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="89" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="113" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="137" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="161" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="185" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="209" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="233" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="257" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="281" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="305" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="329" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="353" y="128" width="22" height="20" rx="2"/>
<rect class="bxa" x="377" y="128" width="22" height="20" rx="2"/>
<rect class="bxo" x="401" y="128" width="22" height="20" rx="2"/>
<rect class="bx" x="425" y="128" width="22" height="20" rx="2"/>
<text class="s" x="20" y="172">Sliding window (12 months)</text>
<text class="s m" x="56" y="197" text-anchor="end">f1</text>
<rect class="bxa" x="65" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="89" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="113" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="137" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="161" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="185" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="209" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="233" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="257" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="281" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="305" y="182" width="22" height="20" rx="2"/>
<rect class="bxa" x="329" y="182" width="22" height="20" rx="2"/>
<rect class="bxo" x="353" y="182" width="22" height="20" rx="2"/>
<rect class="bx" x="377" y="182" width="22" height="20" rx="2"/>
<rect class="bx" x="401" y="182" width="22" height="20" rx="2"/>
<rect class="bx" x="425" y="182" width="22" height="20" rx="2"/>
<text class="s m" x="56" y="223" text-anchor="end">f2</text>
<rect class="bx" x="65" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="89" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="113" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="137" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="161" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="185" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="209" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="233" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="257" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="281" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="305" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="329" y="208" width="22" height="20" rx="2"/>
<rect class="bxa" x="353" y="208" width="22" height="20" rx="2"/>
<rect class="bxo" x="377" y="208" width="22" height="20" rx="2"/>
<rect class="bx" x="401" y="208" width="22" height="20" rx="2"/>
<rect class="bx" x="425" y="208" width="22" height="20" rx="2"/>
<text class="s m" x="56" y="249" text-anchor="end">f3</text>
<rect class="bx" x="65" y="234" width="22" height="20" rx="2"/>
<rect class="bx" x="89" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="113" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="137" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="161" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="185" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="209" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="233" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="257" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="281" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="305" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="329" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="353" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="377" y="234" width="22" height="20" rx="2"/>
<rect class="bxo" x="401" y="234" width="22" height="20" rx="2"/>
<rect class="bx" x="425" y="234" width="22" height="20" rx="2"/>
<rect class="bxa" x="64" y="268" width="20" height="14" rx="2"/>
<text class="s" x="90" y="280">train</text>
<rect class="bxo" x="150" y="268" width="20" height="14" rx="2"/>
<text class="s" x="176" y="280">test</text>
<text class="s m" x="230" y="280">never test before train</text>
</svg>
<figcaption>Each fold trains only on the past and tests on the next month; expanding keeps all history, sliding keeps the latest 12 months.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Daily cups over years 1 to 3 rise from about 150 to 200 to 260. In year 4 a tree model alone stays flat near the old top, while a linear trend plus a tree on the detrended values keeps rising."><title>Daily cups over years 1 to 3 rise from about 150 to 200 to 260. In year 4 a tree model alone stays flat near the old top, while a linear trend plus a tree on the detrended values keeps rising.</title><desc>Trees can only repeat values they saw, so the forecast flattens; fitting the trend first lets the forecast keep climbing.</desc>
<defs><marker id="b0506in" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M56,224 H446" marker-end="url(#b0506in)"/>
<path class="ln" d="M56,224 V24" marker-end="url(#b0506in)"/>
<text class="s m" x="52" y="18">cups / day</text>
<path class="ln" d="M56,207.8 L58.4,203.7 L60.8,193.6 L63.1,199.4 L65.5,196.1 L67.9,202.3 L70.2,210 L72.6,207 L75,211.4 L77.4,202.6 L79.8,200.7 L82.1,194.3 L84.5,186.2 L86.9,180.5 L89.2,190.9 L91.6,193.9 L94,193.3 L96.4,191.8 L98.8,195.1 L101.1,193 L103.5,180.1 L105.9,184.8 L108.2,171.1 L110.6,176.7 L113,180.6 L115.4,185.1 L117.8,187 L120.1,183.2 L122.5,189.7 L124.9,180.8 L127.2,174 L129.6,170.9 L132,164.7 L134.4,169.3 L136.8,171.6 L139.1,174 L141.5,172.6 L143.9,177.7 L146.2,178.1 L148.6,170.7 L151,166.1 L153.4,161.7 L155.8,151.7 L158.1,151.9 L160.5,159.4 L162.9,159.6 L165.2,164.4 L167.6,162.5 L170,163.2 L172.4,164.1 L174.8,149.9 L177.1,153.8 L179.5,146.1 L181.9,141.1 L184.2,150.4 L186.6,150.6 L189,160 L191.4,154.8 L193.8,152.7 L196.1,150.7 L198.5,141.1 L200.9,141.5 L203.2,132.8 L205.6,133 L208,135.3 L210.4,140.9 L212.8,140.6 L215.1,141.5 L217.5,146 L219.9,139.6 L222.2,140.5 L224.6,126.9 L227,123.3 L229.4,118.3 L231.8,122.5 L234.1,132.9 L236.5,135.9 L238.9,134.7 L241.2,141.3 L243.6,132 L246,129.2 L248.4,123.7 L250.7,120.2 L253.1,110.9 L255.5,120.5 L257.9,123.3 L260.2,125.7 L262.6,122.3 L265,130.6 L267.4,122.1 L269.8,114.7 L272.1,104.7 L274.5,101.2 L276.9,99.7 L279.2,108.7 L281.6,111.3 L284,116.1 L286.4,112.1 L288.8,110.2 L291.1,115.5 L293.5,109 L295.9,102.2 L298.2,98 L300.6,94.1 L303,95 L305.4,103 L307.8,110.2 L310.1,107.5 L312.5,107.1 L314.9,100.6 L317.2,89.9 L319.6,86.8 L322,84.7 L324.4,82.5 L326.8,84 L329.1,95.4 L331.5,89.7 L333.9,93.2 L336.2,91.1 L338.6,87.8 L341,86.4"/>
<rect class="bxw" x="341.0" y="34.0" width="95" height="190" rx="0"/>
<path class="lw" d="M341,107.1 L436,107.1"/>
<path class="lo" d="M341,85.2 L436,45"/>
<text class="s wa" x="431.2" y="125.1" text-anchor="end">tree: flat</text>
<text class="s ok" x="436" y="28" text-anchor="end">trend + tree</text>
<text class="s m" x="103.5" y="244" text-anchor="middle">yr 1</text>
<text class="s m" x="198.5" y="244" text-anchor="middle">yr 2</text>
<text class="s m" x="293.5" y="244" text-anchor="middle">yr 3</text>
<text class="s wa" x="388.5" y="244" text-anchor="middle">yr 4</text>
<text class="s m" x="50" y="191.5" text-anchor="end">150</text>
<line class="gr dash" x1="56" y1="187.5" x2="341" y2="187.5"/>
<text class="s m" x="50" y="154.9" text-anchor="end">200</text>
<line class="gr dash" x1="56" y1="150.9" x2="341" y2="150.9"/>
<text class="s m" x="50" y="111.1" text-anchor="end">260</text>
<line class="gr dash" x1="56" y1="107.1" x2="341" y2="107.1"/>
<text class="s" x="56" y="270">Yearly averages 150, 200, 260; forecast year 4.</text>
</svg>
<figcaption>Trees can only repeat values they saw, so the forecast flattens; fitting the trend first lets the forecast keep climbing.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Example accuracy by forecast horizon: 95 percent at 1 day ahead, 70 percent at 7 days, 50 percent at 30 days."><title>Example accuracy by forecast horizon: 95 percent at 1 day ahead, 70 percent at 7 days, 50 percent at 30 days.</title><desc>Accuracy falls as the horizon grows, and not in a straight line; report it per horizon.</desc>
<text class="s m" x="20" y="24">Example from the text: accuracy by horizon</text>
<text class="s" x="122" y="64" text-anchor="end">1 day ahead</text>
<rect class="bxo" x="130" y="44" width="285" height="30" rx="3"/>
<text class="s" x="423" y="64">95%</text>
<text class="s" x="122" y="110" text-anchor="end">7 days ahead</text>
<rect class="bxa" x="130" y="90" width="210" height="30" rx="3"/>
<text class="s" x="348" y="110">70%</text>
<text class="s" x="122" y="156" text-anchor="end">30 days ahead</text>
<rect class="bxw" x="130" y="136" width="150" height="30" rx="3"/>
<text class="s" x="288" y="156">50%</text>
<line class="ln" x1="130" y1="36" x2="130" y2="184"/>
<line class="gr dash" x1="430" y1="36" x2="430" y2="184"/>
<text class="s m" x="430" y="200" text-anchor="middle">100%</text>
<text class="s m" x="20" y="222">One averaged number would hide this drop.</text>
</svg>
<figcaption>Accuracy falls as the horizon grows, and not in a straight line; report it per horizon.</figcaption>
</figure>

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
