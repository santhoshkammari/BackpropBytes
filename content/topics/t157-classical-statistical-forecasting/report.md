# 157 — Classical statistical forecasting

**Part:** 04 Classical Machine Learning > Time Series & Survival
**Status:** done
**Started:** 2026-12-21
**Method:** Section long read → primary sources → cross-check each claim → notes with worked numbers and diagrams

Classical statistical forecasting means predicting a single series from its own past with an explicit statistical model: decomposition, exponential smoothing, and the Box-Jenkins ARIMA family. It is "classical" only in contrast to the machine-learning reframe (topic 158), which turns the same problem into supervised learning with lag features. The questions it asks are still the first questions to ask of any series: what is the memory, what is the trend, what is seasonal, what is left over, and is the process stable enough to model?

Sources used throughout: Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* 3e (https://otexts.com/fpp3/); Box, Jenkins, Reinsel & Ljung, *Time Series Analysis: Forecasting and Control* (Wiley); Hamilton, *Time Series Analysis* (Princeton, 1994); Shumway & Stoffer, *Time Series Analysis and Its Applications* (Springer); Chatfield, *The Analysis of Time Series* (Chapman & Hall); Brockwell & Davis, *Introduction to Time Series and Forecasting* (Springer).

## 1. Why time series is a different animal

Ordinary supervised learning assumes rows are exchangeable: each (x, y) pair is an independent draw from the same distribution, so shuffling the rows changes nothing. A time series breaks that assumption at the root. The observations y₁, …, y_T are one realisation of a dependent process, and the order carries information: Monday's sales say something about Tuesday's, this December says something about next December. Shuffle the rows and you destroy the only structure you had (Hyndman & Athanasopoulos, https://otexts.com/fpp3/; Wikipedia, *Time series*, https://en.wikipedia.org/wiki/Time_series).

Several practical differences follow from that one fact:

- **There is no random train/test split.** A shuffled K-fold split trains on the future and tests on the past. The honest scheme is a rolling origin (walk-forward) split: fit on everything up to T, forecast T+1…T+h, slide forward, repeat (Tashman 2000, https://doi.org/10.1016/S0169-2070(00)00065-0; Hyndman & Athanasopoulos, §5.4).
- **The target is also the input.** The design matrix is built from lagged copies of the same series, so the "features" are the target's own past.
- **One path, not many samples.** You get a single realisation per series; there is no population of independent experiments to average over. This is why the ergodic theorems of §7 matter: they are what let a time average stand in for an ensemble average.
- **The goal is conditional, not marginal.** The forecast is the distribution of y_{T+h} given the information up to T (written ℱ_T). Under squared-error loss the optimal point forecast is the conditional expectation E[y_{T+h} | ℱ_T] (Hamilton 1994; Hyndman & Athanasopoulos §1.7).
- **Errors are correlated across horizons.** A one-step error propagates: multi-step forecast variance grows with h, so prediction intervals widen and accuracy must be reported per horizon, not averaged into one number.
- **The distribution drifts.** Regimes change (COVID, a new competitor, a price change), so a model that was right last year can be silently wrong now. That is concept drift, and it is the default state, not an exception (Hyndman & Athanasopoulos §13).

A useful way to say what a time series can explain: Granger's predictive causality. X "Granger-causes" Y if the past of X improves the forecast of Y beyond Y's own past. It is explicitly predictive, not metaphysical causation, and it is the right mental model for why lagged information belongs in a forecasting model at all (Granger 1969; Wikipedia, *Granger causality*, https://en.wikipedia.org/wiki/Granger_causality).

The rest of this note follows the classical pipeline: describe, decompose, make stationary, difference, fit, check, forecast.

## 2. Time series fundamentals

A time series is a sequence of values indexed by time: y_t for t = 1…T. The index is usually regular (hourly, daily, monthly, quarterly), and the spacing defines the **frequency** or **seasonal period** m: 4 for quarterly, 12 for monthly, 7 for daily-with-weekly-pattern, 52.18 for weekly, 365.25 for daily-with-annual-pattern, 24 for hourly (Hyndman & Athanasopoulos §2.1). Irregular timestamps, missing periods and multiple series keyed by an entity are the normal messy cases.

The classical description of a series has three components:

- **Trend** T_t: long-term increase or decrease, not necessarily linear.
- **Seasonality** S_t: a pattern with a fixed, known period (day of week, month of year).
- **Cycle** C_t: rises and falls with no fixed period, usually at least two years long.
- **Remainder** R_t: everything else.

Trend and cycle are usually merged into a trend-cycle component. Seasonality is fixed-period; a cycle is not, and confusing the two is a classic mistake (Hyndman & Athanasopoulos §2.3).

The forecasting task adds a horizon h. The output is a point forecast (mean or median of the forecast distribution), an interval (80% and 95% are conventional), or the whole predictive distribution. Point forecasts without intervals hide how uncertain the future is; a forecast is a distribution, not a number (Hyndman & Athanasopoulos §5.5).

Five baseline methods come before any model, and should be beaten before a model is believed (Hyndman & Athanasopoulos §5.2):

| Method | Forecast for T+h | When it is optimal |
|---|---|---|
| Mean | average of all observations | stationary series with no pattern |
| Naive | y_T | random walk |
| Seasonal naive | y_{T+h−m(k+1)} (same season last year) | strongly seasonal series |
| Drift | y_T + h · average change | random walk with drift |
| SES | exponentially weighted average | no trend or season |

Exponential smoothing is the other classical pillar. Simple exponential smoothing (SES) updates a level ℓ_t = αy_t + (1−α)ℓ_{t−1} with 0 ≤ α ≤ 1; Holt adds a trend equation; Holt-Winters adds a seasonal equation; the damped variants stop a trend from running away. The ETS state-space framework gives these methods a likelihood, so they can be selected by information criteria and produce proper prediction intervals (Brown 1959; Holt 1957; Winters 1960; Hyndman, Koehler, Ord & Snyder 2008; https://otexts.com/fpp3/exponential-smoothing.html).

ARIMA is the other family: autoregressive (AR) terms on past values, moving-average (MA) terms on past errors, and d differences to remove integration. Both families are univariate, linear in their parameters, and both are baselines that modern ML models still have to beat.

Evaluation is part of the fundamentals. MAE and RMSE are scale-dependent; MAPE is scale-free but explodes near zero and assumes a meaningful zero (nonsense for temperature); MASE scales the error by the in-sample naive MAE and works across series (Hyndman & Koehler 2006, https://doi.org/10.1016/j.ijforecast.2006.03.001). Always compare on genuinely out-of-sample forecasts, never on residuals.

## 3. Autocorrelation — the property that changes everything

For a weakly stationary series (constant mean and variance, autocovariance depending only on lag), the autocovariance at lag k is γ_k = Cov(y_t, y_{t−k}) and the autocorrelation is

ρ_k = γ_k / γ_0,  with ρ_0 = 1 and |ρ_k| ≤ 1.

The sample version for y₁…y_T is

r_k = Σ_{t=k+1}^{T} (y_t − ȳ)(y_{t−k} − ȳ) / Σ_{t=1}^{T} (y_t − ȳ)².

That is exactly the Pearson correlation between the series and its k-lagged copy. Plot r_k against k and you have the **correlogram** or ACF plot (Hyndman & Athanasopoulos §2.8; statsmodels `acf`, https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.acf.html).

Under white noise, each r_k is approximately N(0, 1/T), so bars inside ±1.96/√T are not distinguishable from zero at 5%; about 5% of them will stick out by chance. That is why one spike is weak evidence and a group of them is strong evidence (Hyndman & Athanasopoulos §2.9). The ACF also has a signature for each pathology:

- trending series: r₁ near 1 and a slow, almost linear decay;
- seasonal series: spikes at m, 2m, 3m… (weekly pattern → lag 7, monthly → lag 12);
- MA(q): a sharp cutoff after q;
- white noise: all near zero.

The ACF is the *total* memory: y_{t−7} correlates with y_t both directly and through every path that goes through the days in between. That is exactly why the partial autocorrelation of §4 exists.

Three uses go beyond description. First, choose lag features and model orders. Second, decide whether differencing is needed: an ACF that decays very slowly is a symptom of non-stationarity (§7). Third, check residuals: if the model captured the dependence, the residuals should have no significant autocorrelation.

For a formal group test use the **portmanteau** tests. Box-Pierce is Q = T Σ_{k=1}^{h} r_k²; Ljung-Box improves its small-sample behaviour:

Q* = T(T+2) Σ_{k=1}^{h} r_k² / (T − k),  Q* ~ χ²_h under white noise.

When the test is applied to residuals of an ARIMA(p,d,q) model, use h − (p+q) degrees of freedom (Box & Pierce 1970, https://doi.org/10.1080/01621459.1970.10481180; Ljung & Box 1978, https://doi.org/10.1093/biomet/65.2.297; Hyndman & Athanasopoulos §5.4).

For regression residuals, the Durbin-Watson statistic is the classic autocorrelation check: d = Σ(e_t − e_{t−1})² / Σe_t² ≈ 2(1 − r₁), on a 0-4 scale, with d near 2 meaning no first-order autocorrelation (Durbin & Watson 1950, 1951).

```python
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox

r = acf(y, nlags=40, fft=False)          # r[0] = 1
lb = acorr_ljungbox(resid, lags=[10], return_df=True)   # p > .05: white noise
```

## 4. PACF and new information

The ACF at lag 7 is high even if day t depends only on day t−1, because the dependence travels along the chain t−1 → t−2 → … → t−7. The **partial autocorrelation** at lag k removes that chain: it is the correlation between y_t and y_{t−k} after projecting both on the intermediate lags 1…k−1 and keeping the residuals,

φ_{k,k} = corr(y_t − ŷ_t, y_{t−k} − ŷ_{t−k}),

where ŷ_t and ŷ_{t−k} are the best linear predictions from y_{t−1}…y_{t−k+1}. Equivalently, φ_{k,k} is the coefficient of the k-th lag in a fitted AR(k) model: it is the *new* information the k-th lag adds once shorter lags are known (Wikipedia, *Partial autocorrelation function*, https://en.wikipedia.org/wiki/Partial_autocorrelation_function; Hyndman & Athanasopoulos §9.4).

φ₁,₁ = ρ₁, because there is nothing to remove at lag 1. The whole sequence can be computed from the ACF with the Durbin-Levinson recursion, which is the same algorithm that solves the Yule-Walker equations in O(p²). The Yule-Walker equations for an AR(p) are

ρ_k = φ₁ρ_{k−1} + φ₂ρ_{k−2} + … + φ_pρ_{k−p},  k = 1…p,

and Levinson-Durbin solves them recursively (Durbin 1960, https://doi.org/10.2307/1401322; Box, Jenkins, Reinsel & Ljung, ch. 3).

The identification table is the payoff. It compares the two plots after differencing:

| Model | ACF | PACF |
|---|---|---|
| AR(p) | decays (tails off) | cuts off after lag p |
| MA(q) | cuts off after lag q | decays (tails off) |
| ARMA(p,q) | decays | decays |

So an ARIMA(p,d,0) candidate shows a PACF that dies after p; an ARIMA(0,d,q) shows an ACF that dies after q; if both are positive, the plots stop being decisive and you search with AICc (Hyndman & Athanasopoulos §9.4).

The same logic is useful outside ARIMA. In the ML reframe, the PACF tells you which lag features carry information beyond the shorter lags; the ACF tells you how far memory reaches. The difference between them is the difference between "correlated" and "correlated given what is in between".

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="ACF and PACF fingerprints for three models. AR(1): the ACF decays while the PACF cuts off after lag 1. MA(1): the ACF cuts off after lag 1 while the PACF decays with alternating signs. ARMA(1,1): both decay.">
<text class="h" x="20" y="22">ACF and PACF fingerprints</text>
<text class="s m" x="180" y="44" text-anchor="middle">ACF</text>
<text class="s m" x="370" y="44" text-anchor="middle">PACF</text>
<line class="gr" x1="100" y1="80" x2="252" y2="80"/>
<line class="gr" x1="290" y1="80" x2="442" y2="80"/>
<line class="gr" x1="100" y1="160" x2="252" y2="160"/>
<line class="gr" x1="290" y1="160" x2="442" y2="160"/>
<line class="gr" x1="100" y1="240" x2="252" y2="240"/>
<line class="gr" x1="290" y1="240" x2="442" y2="240"/>
<rect class="fa" x="104" y="46" width="12" height="34"/>
<rect class="fa" x="126" y="57" width="12" height="23"/>
<rect class="fa" x="148" y="64" width="12" height="16"/>
<rect class="fa" x="170" y="69" width="12" height="11"/>
<rect class="fa" x="192" y="73" width="12" height="7"/>
<rect class="fa" x="214" y="75" width="12" height="5"/>
<rect class="fa" x="236" y="77" width="12" height="3"/>
<rect class="fo" x="294" y="46" width="12" height="34"/>
<rect class="fm" x="316" y="80" width="12" height="1"/>
<rect class="fm" x="338" y="80" width="12" height="1"/>
<rect class="fm" x="360" y="80" width="12" height="1"/>
<rect class="fm" x="382" y="80" width="12" height="1"/>
<rect class="fm" x="404" y="80" width="12" height="1"/>
<rect class="fm" x="426" y="80" width="12" height="1"/>
<rect class="fa" x="104" y="134" width="12" height="26"/>
<rect class="fm" x="126" y="160" width="12" height="1"/>
<rect class="fm" x="148" y="160" width="12" height="1"/>
<rect class="fm" x="170" y="160" width="12" height="1"/>
<rect class="fm" x="192" y="160" width="12" height="1"/>
<rect class="fm" x="214" y="160" width="12" height="1"/>
<rect class="fm" x="236" y="160" width="12" height="1"/>
<rect class="fo" x="294" y="160" width="12" height="18"/>
<rect class="fo" x="316" y="151" width="12" height="9"/>
<rect class="fo" x="338" y="160" width="12" height="5"/>
<rect class="fo" x="360" y="157" width="12" height="3"/>
<rect class="fo" x="382" y="160" width="12" height="2"/>
<rect class="fo" x="404" y="159" width="12" height="1"/>
<rect class="fo" x="426" y="160" width="12" height="1"/>
<rect class="fa" x="104" y="210" width="12" height="30"/>
<rect class="fa" x="126" y="220" width="12" height="20"/>
<rect class="fa" x="148" y="227" width="12" height="13"/>
<rect class="fa" x="170" y="231" width="12" height="9"/>
<rect class="fa" x="192" y="234" width="12" height="6"/>
<rect class="fa" x="214" y="236" width="12" height="4"/>
<rect class="fa" x="236" y="238" width="12" height="2"/>
<rect class="fo" x="294" y="214" width="12" height="26"/>
<rect class="fo" x="316" y="225" width="12" height="15"/>
<rect class="fo" x="338" y="231" width="12" height="9"/>
<rect class="fo" x="360" y="235" width="12" height="5"/>
<rect class="fo" x="382" y="237" width="12" height="3"/>
<rect class="fo" x="404" y="238" width="12" height="2"/>
<rect class="fo" x="426" y="239" width="12" height="1"/>
<text class="s" x="20" y="66">AR(1)</text>
<text class="s" x="20" y="146">MA(1)</text>
<text class="s" x="20" y="226">ARMA(1,1)</text>
<text class="s m" x="180" y="104" text-anchor="middle">decays</text>
<text class="s m" x="370" y="104" text-anchor="middle">cuts after p</text>
<text class="s m" x="180" y="184" text-anchor="middle">cuts after q</text>
<text class="s m" x="370" y="184" text-anchor="middle">decays</text>
<text class="s m" x="180" y="264" text-anchor="middle">decays</text>
<text class="s m" x="370" y="264" text-anchor="middle">decays</text>
</svg>
<figcaption>AR cuts off in the PACF, MA cuts off in the ACF, ARMA decays in both.</figcaption>
</figure>

## 5. Trend, seasonality and residuals

Everything in classical forecasting is a statement about which of the three components you are modelling.

The **trend** is the slow-moving level. It can be linear, but usually is not: a piecewise linear trend with changepoints (Prophet's approach), a damped trend (ETS), or a differenced random walk are all different assumptions. Getting the trend wrong is the most expensive error in long-horizon forecasting because it compounds over h.

**Seasonality** repeats with a fixed period. It can be deterministic (same shape every year: Fourier terms, seasonal dummies, seasonal AR/MA) or evolving (the seasonal shape changes slowly: STL, X-13, TBATS). The long read's antidiabetic drug example shows both: a strong seasonal pattern whose amplitude grows with the level, which is why a log transform or a multiplicative model is appropriate.

**Residuals** are what is left. A good model leaves innovation residuals that are (Hyndman & Athanasopoulos §5.4):

1. uncorrelated (no information left; check ACF and Ljung-Box),
2. zero-mean (otherwise forecasts are biased; add the mean back),
3. ideally constant-variance and normal (for easy prediction intervals; not required for the forecast to be valid).

Residuals are not forecast errors. A residual is in-sample, from a one-step fit; a forecast error is out-of-sample and can be multi-step. In-sample fit is not evidence of forecast skill, which is why §2 insisted on a test set (Hyndman & Athanasopoulos §5.8).

The **additive** model is y_t = T_t + S_t + R_t. The **multiplicative** model is y_t = T_t × S_t × R_t, appropriate when the seasonal amplitude grows with the level. A log transform makes the multiplicative model additive, and the Box-Cox family generalises it:

w_t = log(y_t) if λ = 0, else (sign(y_t)|y_t|^λ − 1)/λ

with λ chosen to stabilise the variance (Box & Cox 1964, https://doi.org/10.1111/j.2517-6161.1964.tb00553.x; Hyndman & Athanasopoulos §3.1).

Two useful strength measures (Hyndman & Athanasopoulos §3.4): F_S = max(0, 1 − Var(R)/Var(S + R)) for seasonality and F_T = max(0, 1 − Var(R)/Var(T + R)) for trend. Values near 1 mean the component dominates the remainder; near 0 means it barely matters.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="An observed series is drawn as the sum of a smooth rising trend, a repeating seasonal wave and a noisy remainder. Additive decomposition adds the three; multiplicative decomposition multiplies them, and a log transform turns multiplication into addition.">
<text class="h" x="20" y="22">y = trend + season + remainder</text>
<polyline class="ln" points="60.0,95.7 71.1,82.3 82.3,80.8 93.4,85.0 104.6,94.7 115.7,96.0 126.9,87.1 138.0,79.2 149.1,66.5 160.3,65.5 171.4,69.1 182.6,77.6 193.7,88.7 204.9,75.8 216.0,67.0 227.1,57.1 238.3,61.6 249.4,66.4 260.6,71.5 271.7,74.7 282.9,68.7 294.0,60.3 305.1,48.7 316.3,49.9 327.4,51.4 338.6,59.7 349.7,68.5 360.9,56.9 372.0,51.7 383.1,40.0 394.3,43.7 405.4,49.1 416.6,56.3 427.7,60.4 438.9,54.7 450.0,46.5"/>
<text class="s m" x="20" y="70">observed</text>
<text class="s m" x="20" y="144">trend</text>
<polyline class="la" points="60.0,170.0 71.1,168.3 82.3,166.5 93.4,164.8 104.6,163.1 115.7,161.4 126.9,159.7 138.0,158.1 149.1,156.6 160.3,155.0 171.4,153.5 182.6,152.1 193.7,150.7 204.9,149.4 216.0,148.1 227.1,146.9 238.3,145.8 249.4,144.7 260.6,143.6 271.7,142.6 282.9,141.7 294.0,140.8 305.1,139.9 316.3,139.1 327.4,138.3 338.6,137.5 349.7,136.8 360.9,136.1 372.0,135.3 383.1,134.6 394.3,133.9 405.4,133.2 416.6,132.4 427.7,131.6 438.9,130.8 450.0,130.0"/>
<text class="s m" x="20" y="214">season</text>
<polyline class="la" points="60.0,225.0 71.1,213.0 82.3,210.0 93.4,218.3 104.6,231.7 115.7,240.0 126.9,237.0 138.0,225.0 149.1,213.0 160.3,210.0 171.4,218.3 182.6,231.7 193.7,240.0 204.9,237.0 216.0,225.0 227.1,213.0 238.3,210.0 249.4,218.3 260.6,231.7 271.7,240.0 282.9,237.0 294.0,225.0 305.1,213.0 316.3,210.0 327.4,218.3 338.6,231.7 349.7,240.0 360.9,237.0 372.0,225.0 383.1,213.0 394.3,210.0 405.4,218.3 416.6,231.7 427.7,240.0 438.9,237.0 450.0,225.0"/>
<text class="s m" x="20" y="284">remainder</text>
<polyline class="lw" points="60.0,296.4 71.1,292.0 82.3,296.2 93.4,296.7 104.6,300.3 115.7,296.2 126.9,288.5 138.0,292.5 149.1,288.9 160.3,293.5 171.4,292.6 182.6,293.9 193.7,304.6 204.9,290.0 216.0,292.0 227.1,292.0 238.3,304.7 249.4,305.0 260.6,300.1 271.7,297.6 282.9,293.2 294.0,295.2 305.1,291.9 316.3,298.6 327.4,293.1 338.6,292.6 349.7,298.7 360.9,285.0 372.0,291.7 383.1,288.0 394.3,298.5 405.4,299.2 416.6,296.9 427.7,295.5 438.9,291.3 450.0,293.5"/>
<text class="s m" x="20" y="326">additive: y = T + S + R  ·  multiplicative: y = T × S × R (take logs)</text>
</svg>
<figcaption>Decomposition splits the series into a slow trend, a repeating season and what is left; the remainder is what a model has not explained.</figcaption>
</figure>

## 6. Decomposition techniques

**Classical decomposition** (the 1920s method, still the reference point):

1. Estimate the trend-cycle with a centred moving average: a 2×m-MA when m is even (m = 12 for monthly), an m-MA when m is odd.
2. Detrend: y_t − T̂_t (additive) or y_t / T̂_t (multiplicative).
3. Average the detrended values by season to get the seasonal index; adjust them to sum to 0 (additive) or to m (multiplicative).
4. Remainder = y − T̂ − Ŝ (or y / (T̂ · Ŝ)).

A centred 2×4-MA has weights 1/8, 1/4, 1/4, 1/4, 1/8, symmetric and summing to one; that symmetry is what makes it a valid smoother with no phase shift (Hyndman & Athanasopoulos §3.3-3.4). The moving average is a low-pass filter: it keeps the slow trend and removes the seasonal and high-frequency variation.

The classical method's problems are known and were the reason better methods replaced it (Hyndman & Athanasopoulos §3.4):

- the trend is missing for the first and last m/2 points (exactly where you need it to forecast);
- it over-smooths sudden rises and falls;
- the seasonal component is fixed year after year;
- it is not robust to outliers.

**X-11** (US Census Bureau, developed with Statistics Canada) extends the classical idea with end-point estimates, a slowly varying seasonal component, trading-day and holiday adjustments, and outlier handling. **SEATS** (Seasonal Extraction in ARIMA Time Series, Bank of Spain) does the same job inside an ARIMA model. **X-13ARIMA-SEATS** is the modern combination used by statistical agencies (Dagum & Bianconcini 2016; Hyndman & Athanasopoulos §3.5).

**STL** (Seasonal and Trend decomposition using Loess; Cleveland, Cleveland, McRae & Terpenning, *Journal of Official Statistics* 6(1), 1990) replaces the moving average with loess smoothers and iterates between the seasonal and trend components. It handles any period, lets the seasonal shape change over time (controlled by the seasonal window), lets the trend be as flexible as you want (trend window), and has a robust option that down-weights outliers. It is additive only; for multiplicative use, take logs first. MSTL extends it to multiple seasonal periods (Hyndman & Athanasopoulos §3.6).

Decomposition is descriptive, not a forecasting model by itself. You can forecast each component with a different method (`decomposition_model` in fable) and add them back, or use the decomposition for seasonal adjustment and understanding. Prophet is a modern descendant: piecewise linear trend + Fourier seasonality + holiday effects, fitted as a generalised additive model (Taylor & Letham 2017, https://doi.org/10.7287/peerj.preprints.3190v1).

## 7. Stationarity — taming the wandering series

**Strict stationarity** means the joint distribution of (y_t, …, y_{t+k}) is the same for every shift in time. **Weak (wide-sense) stationarity** asks only for the first two moments: constant mean, finite constant variance, and autocovariance depending only on the lag (Hamilton 1994; Wikipedia, *Stationary process*, https://en.wikipedia.org/wiki/Stationary_process). Classical models are built for the weak version: white noise is stationary; AR(1) with |φ| < 1 is stationary; a random walk is not, because its variance grows with t.

Why it matters: ARMA likelihood theory, the standard errors of AR coefficients, and the t and F distributions all assume weak stationarity. On a non-stationary series, OLS can report a spectacular R² and t-statistics that mean nothing (the spurious regression of Granger & Newbold 1974, https://doi.org/10.1016/0304-4076(74)90034-7), the ACF decays too slowly to read, and the model's long-run forecast is driven by an unmodelled trend.

There are two very different kinds of non-stationarity, and they need different fixes:

- **Trend-stationary:** y_t = deterministic trend + stationary error. A shock is transitory: the series returns to its trend. Fix: detrend (regression on t, or remove a fitted trend).
- **Difference-stationary (unit root):** y_t = y_{t−1} + c + ε_t. A shock is permanent: it shifts the level forever. Fix: difference.

The distinction matters most for long horizons: with a trend-stationary series, forecasts converge back to the trend; with a unit root, forecast uncertainty grows without bound (Wikipedia, *Unit root*, https://en.wikipedia.org/wiki/Unit_root).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two series with the same rising trend and a shock at the same time. Above, the shock fades and the series returns to its trend: trend-stationary. Below, the shock permanently shifts the level: difference-stationary, a unit root.">
<text class="h" x="20" y="22">Two kinds of non-stationarity</text>
<text class="s" x="60" y="42">trend-stationary: a shock fades</text>
<line class="lw dash" x1="227.1" y1="40" x2="227.1" y2="110"/>
<text class="s wa" x="232" y="36">shock</text>
<polyline class="la" points="60.0,110.0 71.1,104.5 82.3,101.4 93.4,103.1 104.6,103.3 115.7,98.6 126.9,95.6 138.0,92.4 149.1,96.1 160.3,94.5 171.4,88.1 182.6,86.9 193.7,82.7 204.9,82.3 216.0,83.1 227.1,40.0 238.3,57.1 249.4,65.6 260.6,67.8 271.7,69.1 282.9,66.2 294.0,65.7 305.1,66.1 316.3,64.5 327.4,62.6 338.6,60.4 349.7,58.1 360.9,58.7 372.0,61.8 383.1,54.5 394.3,57.8 405.4,53.3 416.6,54.7 427.7,49.6 438.9,49.7 450.0,45.7"/>
<text class="s" x="60" y="170">unit root: a shock stays</text>
<line class="lw dash" x1="227.1" y1="160" x2="227.1" y2="230"/>
<text class="s wa" x="232" y="156">shock</text>
<polyline class="la" points="60.0,230.0 71.1,225.5 82.3,222.9 93.4,224.4 104.6,224.5 115.7,220.6 126.9,218.2 138.0,215.6 149.1,218.5 160.3,217.3 171.4,212.0 182.6,211.0 193.7,207.6 204.9,207.2 216.0,207.8 227.1,189.6 238.3,182.7 249.4,186.7 260.6,186.2 271.7,185.5 282.9,181.7 294.0,180.2 305.1,179.7 316.3,177.7 327.4,175.6 338.6,173.4 349.7,171.2 360.9,171.5 372.0,173.8 383.1,167.7 394.3,170.3 405.4,166.5 416.6,167.5 427.7,163.3 438.9,163.3 450.0,160.0"/>
<text class="s m" x="20" y="286">Detrend the first; difference the second.</text>
</svg>
<figcaption>The same shock either fades back to trend or permanently shifts the level; the second case is a unit root and calls for differencing.</figcaption>
</figure>

A **unit root** is exactly a root of the AR characteristic polynomial on the unit circle: for AR(1), y_t = φy_{t−1} + ε_t has a unit root when φ = 1. If d unit roots are present, d differences make the series stationary, and the series is integrated of order d, I(d) (Wikipedia, *Unit root*; Hamilton 1994).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The complex plane with the unit circle. An AR root outside the circle is stationary; a root on the circle is a unit root and needs differencing; a root inside the circle is explosive. MA roots use the same picture for invertibility.">
<text class="h" x="20" y="22">Roots of the AR polynomial</text>
<line class="ln" x1="60" y1="150" x2="440" y2="150"/>
<line class="ln" x1="250" y1="40" x2="250" y2="270"/>
<text class="s m" x="430" y="168">Re</text>
<text class="s m" x="262" y="48">Im</text>
<circle class="ln dash" cx="250" cy="150" r="100"/>
<text class="s m" x="250" y="272" text-anchor="middle">|z| = 1</text>
<circle class="fo" cx="371.2" cy="80" r="6"/>
<text class="s ok" x="371" y="100" text-anchor="middle">outside: stationary</text>
<circle class="fw" cx="250" cy="50" r="6"/>
<text class="s wa" x="262" y="40">on the circle: unit root</text>
<circle class="fa" cx="180" cy="190" r="6"/>
<text class="s ac" x="60" y="214">inside: explosive</text>
</svg>
<figcaption>For AR, roots outside the unit circle give a stationary process; a root on the circle is a unit root. MA roots follow the same rule for invertibility.</figcaption>
</figure>

**Unit root tests** formalise "is it stationary?" but each has a different null, so they answer different questions:

- **ADF** (Augmented Dickey-Fuller; Dickey & Fuller 1979, https://doi.org/10.2307/2286348): H₀ is a unit root, H₁ stationarity (or trend-stationarity). It estimates

  Δy_t = α + βt + γy_{t−1} + Σ_{i=1}^{p} δ_i Δy_{t−i} + ε_t

  and tests γ = 0 against γ < 0. The statistic is negative, and more negative means stronger rejection. Its null distribution is not Student-t; the critical values come from Dickey-Fuller tables (roughly −2.9 at 5% with a constant, and −3.4 to −3.5 at 5% with a constant and trend) (Wikipedia, *Augmented Dickey-Fuller test*, https://en.wikipedia.org/wiki/Augmented_Dickey%E2%80%93Fuller_test; statsmodels `adfuller`, https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html). The number of lags p can be chosen by AIC, BIC or by dropping insignificant lags.
- **PP** (Phillips-Perron 1988): same null as ADF, but applies a non-parametric correction to the t-statistic instead of adding lagged differences, robust to unspecified serial correlation and heteroskedasticity. It often performs worse than ADF in small samples (Phillips & Perron 1988, https://doi.org/10.1093/biomet/75.2.335).
- **KPSS** (Kwiatkowski, Phillips, Schmidt & Shin 1992, https://doi.org/10.1016/0304-4076(92)90104-Y): H₀ is that the series is level- or trend-stationary, H₁ a unit root. It is a Lagrange-multiplier test of whether the random-walk component in y_t = deterministic trend + random walk + stationary error has zero variance; small p-values reject stationarity. statsmodels: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html.
- **DF-GLS / ERS** (Elliott, Rothenberg & Stock 1996): GLS-detrend first, then ADF; better power against near-unit-root alternatives.

Because ADF's null is "unit root" and KPSS's null is "stationary", they are complements. Reading both gives four outcomes (Hyndman & Athanasopoulos §9.1; Wikipedia, *KPSS test*):

| ADF | KPSS | Reading |
|---|---|---|
| fails to reject (p large) | rejects (p small) | unit root: difference |
| rejects (p small) | fails to reject | stationary: proceed |
| rejects | rejects | trend-stationary or a structural break: detrend / investigate |
| fails to reject | fails to reject | not enough information: short or near-unit-root series |

Caveats: the tests have low power in short samples, a structural break looks like a unit root (Perron 1989), and the result depends on whether you include a constant or a trend. Use them as evidence, not as an oracle. With the order d fixed by stationarity, the remaining p, q are chosen by AICc, not by the tests (Hyndman & Athanasopoulos §9.4).

**Remedies** depend on the diagnosis: Box-Cox or log for variance; detrending for a deterministic trend; differencing for a unit root; or keep the level and model it with a state-space/ARIMA representation that includes d.

## 8. Differencing for drift removal

The lag operator is L y_t = y_{t−1}. First differencing is

∇y_t = (1 − L)y_t = y_t − y_{t−1},

and d times is ∇^d = (1 − L)^d; the seasonal difference is ∇_m y_t = (1 − L^m)y_t = y_t − y_{t−m}.

What it does, exactly:

- One difference removes a constant level: if y_t = a + bt + ε_t, Δy_t = b + Δε_t.
- Two differences remove a linear trend: if y_t = a + bt + ct² + ε_t, Δ²y_t = 2c + noise.
- In general, d differences remove a polynomial trend of degree d−1.
- A seasonal difference removes the periodic mean (each season's level), which is why it handles additive seasonality of period m.

A random walk with drift makes the point concrete: y_t = c + y_{t−1} + ε_t has Δy_t = c + ε_t, a stationary series with mean c. The level forecast is ŷ_{T+h} = y_T + h·c, and because errors accumulate, Var(y_{T+h} | y_T) = hσ²: the prediction interval widens as √h, unlike a stationary AR(1), whose forecast variance converges to a constant (Hyndman & Athanasopoulos §9.1).

Forecasting in differences means forecasting ∇^d y and then integrating back:

ŷ_{T+h} = y_T + Σ_{i=1}^{h} ∇̂y_{T+i}   (for d = 1).

That is what ARIMA does for you: the "I" is the d differences, the ARMA model is fitted on the differenced series, and forecasts are integrated back to the original scale.

How many differences? As few as possible, usually 0, 1 or 2, plus a seasonal D of 0 or 1. Hyndman & Athanasopoulos give two warnings: differencing more than necessary "will induce false dynamics or autocorrelations that do not really exist", and differences should stay interpretable (first difference = change, seasonal = year-over-year; other lags are hard to justify). When both are needed, do the seasonal difference first if the seasonality is strong, because it may be enough; the two commute anyway (§9.1).

The classic symptom of over-differencing is a strong negative autocorrelation at lag 1. For white noise with variance σ², Δy has variance 2σ² and lag-1 autocovariance −σ², so ρ₁ = −0.5 exactly. More generally Var(Δy) = 2σ²(1 − ρ₁): differencing a positively autocorrelated series adds less variance, a negatively correlated one adds more. If the differenced ACF is strongly negative at lag 1, you went one difference too far (Box, Jenkins, Reinsel & Ljung; Hyndman & Athanasopoulos §9.1).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top: a random walk with an upward drift in levels. Bottom: its first difference, which oscillates around a stable mean. Differencing turns a wandering level into a stationary series that ARMA models can fit.">
<defs><marker id="r157e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Differencing removes the drift</text>
<text class="s m" x="70" y="42">level y</text>
<polyline class="la" points="70.0,115.0 80.9,112.2 91.7,101.3 102.6,105.7 113.4,96.6 124.3,96.3 135.1,96.0 146.0,80.5 156.9,77.3 167.7,75.5 178.6,68.2 189.4,58.2 200.3,56.3 211.1,50.0 222.0,54.8 232.9,55.2 243.7,56.2 254.6,63.5 265.4,72.0 276.3,81.4 287.1,80.9 298.0,80.0 308.9,80.2 319.7,77.6 330.6,84.9 341.4,83.3 352.3,79.5 363.1,72.1 374.0,76.0 384.9,76.7 395.7,88.8 406.6,90.2 417.4,103.6 428.3,111.5 439.1,101.6 450.0,115.0"/>
<line class="gr dash" x1="70" y1="112" x2="450" y2="52"/>
<text class="s m" x="450" y="44" text-anchor="end">mean wanders</text>
<path class="ln" d="M240,150 V176" marker-end="url(#r157e)"/>
<text class="s m" x="252" y="168">∇ = 1 − L</text>
<text class="s m" x="70" y="206">first difference Δy</text>
<polyline class="la" points="70.0,214.2 81.2,198.7 92.4,228.0 103.5,202.2 114.7,219.0 125.9,219.0 137.1,190.0 148.2,213.4 159.4,216.1 170.6,205.7 181.8,200.4 192.9,215.9 204.1,207.6 215.3,228.5 226.5,220.4 237.6,221.4 248.8,233.3 260.0,235.7 271.2,237.3 282.4,218.7 293.5,217.8 304.7,219.8 315.9,214.5 327.1,233.4 338.2,216.5 349.4,212.3 360.6,205.4 371.8,226.8 382.9,220.8 394.1,242.5 405.3,222.2 416.5,244.9 427.6,234.5 438.8,200.7 450.0,245.0"/>
<line class="gr dash" x1="70" y1="222" x2="450" y2="222"/>
<text class="s m" x="450" y="268" text-anchor="end">stable mean: fit ARMA here</text>
<text class="s m" x="20" y="304">Too many differences? The ACF at lag 1 turns strongly negative (white noise: −0.5).</text>
</svg>
<figcaption>One difference turns a drifting random walk into a stable series; over-differencing shows up as negative lag-1 autocorrelation.</figcaption>
</figure>

## 9. Fitting, selecting and checking ARIMA models

An ARIMA(p,d,q) model is

φ(L)(1 − L)^d y_t = c + θ(L) ε_t,

with AR polynomial φ(L) = 1 − φ₁L − … − φ_pL^p and MA polynomial θ(L) = 1 + θ₁L + … + θ_qL^q. The series after differencing must satisfy the stationarity condition (AR roots outside the unit circle) and the MA part should be invertible (MA roots outside the unit circle), so the errors can be recovered and the model has a stable AR(∞) representation (Box, Jenkins, Reinsel & Ljung; Hyndman & Athanasopoulos §9.2-9.4).

Estimation is by maximum likelihood (or conditional sum of squares). Selection among candidate orders uses

AIC = −2 log L + 2k,  AICc = AIC + 2k(k+1)/(T − k − 1),  BIC = −2 log L + k log T,

where k counts the parameters. Lower is better; AICc is preferred in the small samples typical of forecasting (Akaike 1974, https://doi.org/10.1109/TAC.1974.1100705; Schwarz 1978, https://doi.org/10.1214/aos/1176344136; Hyndman & Athanasopoulos §9.6). The information criterion is not comparable across different d, because differencing changes the data the likelihood is computed on; fix d first.

The Hyndman-Khandakar algorithm automates the loop: unit root tests choose d and D; then a stepwise AICc search over p and q starts from a few models and moves to neighbours until no improvement is found. It is `auto.arima` in R's forecast package and `ARIMA()` in fable (Hyndman & Khandakar 2008, https://doi.org/10.18637/jss.v027.i03).

The Box-Jenkins loop is identification → estimation → diagnostic checking → forecasting, and the checking step sends you back (Box & Jenkins 1970; Wikipedia, *Box-Jenkins method*).

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="The Box-Jenkins loop: plot and read ACF and PACF, decompose, test with ADF and KPSS, difference, fit ARIMA or ETS, check residuals, and forecast with backtesting. If the residuals are not white noise, refit.">
<defs><marker id="r157a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The Box-Jenkins loop</text>
<rect class="bx" x="20" y="42" width="200" height="44" rx="5"/>
<text class="s" x="120" y="68" text-anchor="middle">1 plot, ACF, PACF</text>
<rect class="bx" x="260" y="42" width="200" height="44" rx="5"/>
<text class="s" x="360" y="68" text-anchor="middle">2 decompose T, S, R</text>
<rect class="bxa" x="260" y="118" width="200" height="44" rx="5"/>
<text class="s" x="360" y="144" text-anchor="middle">3 ADF + KPSS</text>
<rect class="bxa" x="20" y="118" width="200" height="44" rx="5"/>
<text class="s" x="120" y="144" text-anchor="middle">4 difference d, D</text>
<rect class="bx" x="20" y="194" width="200" height="44" rx="5"/>
<text class="s" x="120" y="220" text-anchor="middle">5 fit ARIMA / ETS</text>
<rect class="bxw" x="260" y="194" width="200" height="44" rx="5"/>
<text class="s" x="360" y="220" text-anchor="middle">6 residuals white?</text>
<rect class="bxo" x="140" y="274" width="200" height="44" rx="5"/>
<text class="s" x="240" y="300" text-anchor="middle">7 forecast, backtest</text>
<path class="ln" d="M220,64 H260" marker-end="url(#r157a)"/>
<path class="ln" d="M360,86 V118" marker-end="url(#r157a)"/>
<path class="ln" d="M260,140 H220" marker-end="url(#r157a)"/>
<path class="ln" d="M120,162 V194" marker-end="url(#r157a)"/>
<path class="ln" d="M220,216 H260" marker-end="url(#r157a)"/>
<path class="ln" d="M380,238 V250 H300 V274" marker-end="url(#r157a)"/>
<path class="ln dash" d="M340,238 V266 H180 V238" marker-end="url(#r157a)"/>
<text class="s m" x="255" y="260">not white: refit</text>
</svg>
<figcaption>Identify from plots, estimate, check the residuals, forecast; a residual check that fails sends you back to the model.</figcaption>
</figure>

```python
import numpy as np, pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

y = pd.read_csv("cups.csv", index_col="date", parse_dates=True)["cups"]
p_adf, p_kpss = adfuller(y)[1], kpss(y, regression="c")[1]
d = 1 if p_adf > 0.05 and p_kpss < 0.05 else 0      # both point to a unit root
dy = y.diff(d).dropna()
plot_acf(dy); plot_pacf(dy)                          # read p and q
fit = ARIMA(y, order=(1, d, 1)).fit()
print(fit.summary()); print(fit.forecast(14))
```

## 10. What classical forecasting is good at

- It is the right baseline. On short, clean, univariate series, ARIMA and ETS are hard to beat, and any complex model must beat them to earn its complexity (Hyndman & Athanasopoulos §9; M4 competition).
- It is interpretable: coefficients, ACF/PACF, decomposition and residual diagnostics all say why.
- It gives prediction intervals from a likelihood, not a heuristic.
- It is the foundation of seasonal adjustment and official statistics (X-13ARIMA-SEATS).
- Its limits are equally clear: linear, univariate, Gaussian-ish errors, fixed structure. Extensions exist (SARIMAX for exogenous variables, VAR for multivariate, state-space for time-varying parameters), but the ML reframe of topic 158 exists because these limits are real.
- The empirical record is mixed in a useful way. In the M4 competition (100,000 series, 61 methods) combinations and hybrids did best and pure ML did not dominate; in M5 (Walmart retail, with covariates and hierarchical structure) gradient-boosted trees built on rich features dominated (Makridakis, Spiliotis & Assimakopoulos 2020, https://doi.org/10.1016/j.ijforecast.2019.04.014; M5 accuracy competition, 2022, https://doi.org/10.1016/j.ijforecast.2021.11.013). The lesson is not "classical vs ML" but "the model must match the data's structure".

## The eight ideas in one line each

| Idea | One line |
|---|---|
| Why time series is different | Order matters and rows are dependent: no shuffling, no random split, one realisation. |
| Fundamentals | Index, frequency m, T/S/C/R components, horizon, point + interval, benchmarks, MASE. |
| Autocorrelation | Correlation with your own past; the ACF is the correlogram, with ±1.96/√T bands under white noise. |
| PACF and new information | Correlation at lag k after removing shorter lags; the AR(p) PACF cuts off at p. |
| Trend, seasonality, residuals | The three components; residuals should be uncorrelated, zero-mean white noise. |
| Decomposition | Classical moving averages, X-11/SEATS, STL (robust, evolving seasonality). |
| Stationarity | Constant moments; strict vs weak; trend-stationary vs unit root; ADF, PP, KPSS, DF-GLS. |
| Differencing | ∇^d removes polynomial drift of degree d−1; integrate forecasts back; never over-difference. |

## Sources

- Hyndman, R. J. & Athanasopoulos, G., *Forecasting: Principles and Practice*, 3rd ed., OTexts. https://otexts.com/fpp3/ (chapters 1-3, 5, 7-9, 13 read for this note)
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C. & Ljung, G. M., *Time Series Analysis: Forecasting and Control*, 5th ed., Wiley, 2015.
- Box, G. E. P. & Cox, D. R. (1964). An analysis of transformations. *JRSS B* 26(2), 211-252. https://doi.org/10.1111/j.2517-6161.1964.tb00553.x
- Box, G. E. P. & Pierce, D. A. (1970). Distribution of residual autocorrelations in ARIMA time series models. *JASA* 65(332), 1509-1526. https://doi.org/10.1080/01621459.1970.10481180
- Ljung, G. M. & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika* 65(2), 297-303. https://doi.org/10.1093/biomet/65.2.297
- Dickey, D. A. & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *JASA* 74(366), 427-431. https://doi.org/10.2307/2286348
- Dickey, D. A. & Fuller, W. A. (1981). Likelihood ratio statistics for autoregressive time series with a unit root. *Econometrica* 49(4), 1057-1072. https://doi.org/10.2307/1912517
- Kwiatkowski, D., Phillips, P. C. B., Schmidt, P. & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics* 54(1-3), 159-178. https://doi.org/10.1016/0304-4076(92)90104-Y
- Phillips, P. C. B. & Perron, P. (1988). Testing for a unit root in time series regression. *Biometrika* 75(2), 335-346. https://doi.org/10.1093/biomet/75.2.335
- Elliott, G., Rothenberg, T. J. & Stock, J. H. (1996). Efficient tests for an autoregressive unit root. *Econometrica* 64(4), 813-836. https://doi.org/10.2307/2171846
- Granger, C. W. J. & Newbold, P. (1974). Spurious regressions in econometrics. *Journal of Econometrics* 2(2), 111-120. https://doi.org/10.1016/0304-4076(74)90034-7
- Yule, G. U. (1927). On a method of investigating periodicities in disturbed series. *Phil. Trans. R. Soc. A* 226, 267-298. https://doi.org/10.1098/rsta.1927.0007
- Wold, H. (1938). *A Study in the Analysis of Stationary Time Series*. Almqvist & Wiksell.
- Durbin, J. (1960). The fitting of time-series models. *Revue de l'Institut International de Statistique* 28(3), 233-244. https://doi.org/10.2307/1401322
- Cleveland, R. B., Cleveland, W. S., McRae, J. E. & Terpenning, I. (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics* 6(1), 3-33.
- Dagum, E. B. & Bianconcini, S. (2016). *Seasonal Adjustment Methods and Real Time Trend-Cycle Estimation*. Springer.
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Trans. Automatic Control* 19(6), 716-723. https://doi.org/10.1109/TAC.1974.1100705
- Schwarz, G. (1978). Estimating the dimension of a model. *Annals of Statistics* 6(2), 461-464. https://doi.org/10.1214/aos/1176344136
- Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting* 22(4), 679-688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Hyndman, R. J. & Khandakar, Y. (2008). Automatic time series forecasting: the forecast package for R. *Journal of Statistical Software* 27(3). https://doi.org/10.18637/jss.v027.i03
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting* 16(4), 437-450. https://doi.org/10.1016/S0169-2070(00)00065-0
- Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *International Journal of Forecasting* 36(1), 54-74. https://doi.org/10.1016/j.ijforecast.2019.04.014
- Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022). M5 accuracy competition: results, findings, and conclusions. *International Journal of Forecasting* 38(4), 1346-1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
- Taylor, S. J. & Letham, B. (2017). Forecasting at scale. PeerJ Preprints. https://doi.org/10.7287/peerj.preprints.3190v1
