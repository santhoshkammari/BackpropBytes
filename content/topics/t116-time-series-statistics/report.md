# 116 Time series statistics

**Part:** 03 Mathematical Foundations
**Section:** Regression, Causality & Time Series
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

> A time series is one realization of a stochastic process. The whole toolkit is about modelling dependence in time, separating the predictable part (trend, season, mean reversion) from the innovation, and putting honest bands around a forecast.

The long read for this section is the runtime: `{y_t}` is a sequence of random variables, not iid rows. Everything below follows from that one fact.

- `B` (or `L`) is the backshift: `B y_t = y_{t-1}`, `B^m y_t = y_{t-m}`.
- `Δ` is the first difference: `Δ y_t = (1 - B) y_t = y_t - y_{t-1}`.
- `m` is the seasonal period (12 for monthly data with annual seasonality, 7 for daily data with a weekly pattern).
- `ε_t` is white noise: mean 0, constant variance `σ²`, uncorrelated over time.

---

## 1. Trend, seasonality and stationarity

### 1.1 The components

A time series is usually written as a combination of

- **trend-cycle** `T_t`: the slow, long-run movement (a trend plus aperiodic cycles);
- **season** `S_t`: a pattern that repeats with a fixed period `m`;
- **remainder** `R_t`: what is left, ideally noise.

Two decompositions:

```
additive:        y_t = T_t + S_t + R_t
multiplicative:  y_t = T_t × S_t × R_t
```

Use the additive form when the size of the seasonal swing (and of the noise) does not grow with the level. Use the multiplicative form when it does: a 10% December bump stays a 10% bump, not a fixed number of units. A log turns one into the other:

```
y_t = T_t × S_t × R_t      ⇔      log y_t = log T_t + log S_t + log R_t
```

so "take logs, then decompose additively" is the standard move for positive, growing series (FPP3, §3.2). A Box-Cox transformation `w_t = (sign(y_t)|y_t|^λ - 1)/λ` generalizes this; `λ = 0` is the log, `λ = 1` changes nothing (Box & Cox 1964; FPP3 §3.1).

### 1.2 Extracting the components

**Classical decomposition** (1920s, still the baseline):

1. Estimate `T_t` with a centred moving average: `m`-MA if `m` is odd, `2×m`-MA if `m` is even (the second pass makes an even-order average symmetric).
2. Detrend: `y_t - T_t` (or `y_t / T_t`).
3. Average the detrended values by season to get `S_t`; adjust so the seasonal values sum to 0 (or `m`).
4. `R_t = y_t - T_t - S_t`.

The `2×m` moving average has weights `1/(2m)` at the ends and `1/m` in the middle, so it averages every season equally and kills the seasonality. Classical decomposition is still taught because it shows the idea, but it has known defects: no trend estimate at the ends, over-smoothed turning points, a season that is forced to repeat exactly, and no robustness to outliers (FPP3 §3.4).

**STL** (Seasonal-Trend decomposition using Loess, Cleveland et al. 1990) fixes most of that. It alternates a LOESS smoother for the seasonal component (with a seasonal window that controls how fast the season may change) and a LOESS smoother for the trend (trend window), then subtracts. It handles any period, allows a slowly changing season, and has a robust mode that down-weights outliers. It is additive only, so log first for multiplicative data. `season(window="periodic")` freezes the season; a small trend window makes the trend more flexible (FPP3 §3.6).

**X-13ARIMA-SEATS** is what statistical agencies use. X-11 is the classical idea with many corrections (trading days, holidays, outliers, end-point estimates); SEATS extracts the components from an ARIMA model. X-13 runs either or both under one interface (FPP3 §3.5; Dagum & Bianconcini 2016).

**How much trend and season is there?** FPP3 §4.3 defines the strengths

```
F_T = max(0, 1 - Var(R_t) / Var(T_t + R_t))
F_S = max(0, 1 - Var(R_t) / Var(S_t + R_t))
```

both in [0, 1]. These feed the automatic choice of seasonal differences (`unitroot_nsdiffs`): no seasonal difference if `F_S < 0.64`, otherwise one.

### 1.3 Stationarity

A process is **strictly stationary** if the joint distribution of `(y_{t_1}, ..., y_{t_k})` is the same as that of `(y_{t_1+τ}, ..., y_{t_k+τ})` for every shift `τ`: the whole stochastic law is time-invariant.

That is too strong for most work. **Weak (wide-sense, covariance) stationarity** asks only for the first two moments:

```
E[y_t] = μ                          constant mean
Var(y_t) = γ_0 < ∞                  constant, finite variance
Cov(y_t, y_{t-k}) = γ_k              depends only on the lag k
```

Strict stationarity with finite second moments implies weak stationarity; the converse is false (Wikipedia, *Stationary process*; FPP3 §9.1). Most of the toolkit is about second moments, so "stationary" below means weak.

**Ergodicity** is the extra assumption needed to estimate those moments from one realization: time averages converge to ensemble averages. Without it, a process can be stationary yet impossible to learn from a single path (e.g. `y_t = Z` for a fixed random `Z`). The sample ACF is only meaningful under ergodicity.

**White noise** is the simplest stationary process: uncorrelated, constant mean and variance. Gaussian white noise is iid normal. Note that white noise is not the same as iid (uncorrelated does not imply independent), and not every white noise is strictly stationary (Wikipedia gives `z_t = cos(tω)` as a counterexample).

**The random walk** is the canonical non-stationary process:

```
y_t = y_{t-1} + ε_t        ⇒      y_t = y_0 + Σ_{i=1}^{t} ε_i
Var(y_t) = t σ²
```

The variance grows linearly with time: there is no finite `γ_0`. Its ACF is `ρ_k = √((t-k)/t) → 1` for fixed `k` as `t` grows, i.e. it decays extremely slowly. Its differences are white noise.

### 1.4 Two kinds of trend

This distinction drives the whole unit-root section.

```
trend-stationary:   y_t = a + b t + e_t          (deterministic trend)
difference-stationary / unit root:  y_t = y_{t-1} + e_t   (stochastic trend)
```

- In the trend-stationary model a shock is **transitory**: the series returns to its trend line.
- In the unit-root model a shock is **permanent**: it shifts the level forever.

Removing a linear trend works for the first and is wrong (leaves a stochastic trend) for the second. Differencing works for the second and over-differences the first (it removes the deterministic trend too, and induces a negative MA term). ACF plots of a random walk and a trend-stationary series both decay slowly; that is why formal tests exist.

**Mean reversion speed.** For an AR(1) with `0 < φ < 1`, `ρ_k = φ^k`, so the half-life solves `φ^h = 0.5`:

```
h = ln(0.5) / ln(φ)          φ = 0.9  →  h ≈ 6.6 steps
```

A `φ` close to 1 is a near-unit root: a long half-life, and very hard to distinguish from a true unit root in a finite sample.

### 1.5 Making a series stationary

| Problem | Tool |
|---|---|
| variance grows with the level | log or Box-Cox |
| linear trend | difference once (or detrend if trend-stationary) |
| seasonality | seasonal difference `(1 - B^m)` or seasonal dummies |
| changing level / random walk | difference once |
| structural break | model the break, or split the sample |

Rules that save trouble:

- **Do the fewest transformations that work.** Extra differences induce spurious MA structure and inflate forecast intervals (FPP3 §9.1: "applying more differences than required will induce false dynamics").
- If both first and seasonal differences are needed, **do the seasonal one first**: the seasonally differenced series is often already stationary.
- Differencing twice is rarely justified; `d ≤ 2` in every sane workflow.
- Difference only at lags you can interpret (1 and `m`). A lag-5 difference of monthly data is meaningless.
- Detrend instead of differencing only if you believe the trend is deterministic (or you have a reason to keep the low frequency).

### 1.6 Seasonality

Seasonality is periodic; a **cycle** is aperiodic. The two are often lumped into `T_t` in decompositions, but they behave differently: a cycle has no fixed period, so it is stationary (FPP3 §9.1), while a season is a fixed-period deterministic effect.

Ways to handle it:

- **seasonal dummies** or **Fourier terms** in a regression: `S_t = Σ_k a_k sin(2πkt/m) + b_k cos(2πkt/m)`;
- **seasonal difference** `(1 - B^m)y_t`: removes any season of period `m`, whatever its shape;
- **SARIMA** seasonal AR/MA terms: models the season parsimoniously;
- **STL / X-13**: decompose, model or subtract the season.

A seasonal unit root is a different beast from a seasonal deterministic pattern: the seasonal difference of a series whose season is fixed leaves a deterministic seasonal remainder (a "seasonal drift"). The HEGY test (Hylleberg et al. 1990) tests unit roots at each seasonal frequency separately.

### 1.7 Pitfalls

- Decomposition is descriptive, not a model. The remainder is not automatically white noise, and the season is not automatically meaningful.
- Endpoints: moving-average decompositions cannot estimate the trend at the ends, exactly where a forecast needs it.
- Don't seasonally adjust before testing for seasonality: adjustment can create a spurious unit root at the seasonal frequency (the classic "consume" result: if you seasonally adjust an I(1) series with a seasonal unit root, you can create a unit root at the zero frequency).
- Seasonal adjustment changes what you are forecasting. Forecast the raw series (or model the adjustment) if you need the raw target.

---

## 2. Autocorrelation and the PACF

### 2.1 Autocovariance and the ACF

For a stationary series with mean `μ`:

```
γ_k = Cov(y_t, y_{t-k}) = E[(y_t - μ)(y_{t-k} - μ)]       γ_0 = Var(y_t)
ρ_k = γ_k / γ_0          (ρ_0 = 1, |ρ_k| ≤ 1, ρ_k = ρ_{-k})
```

The sample version (biased, but the standard one):

```
r_k = Σ_{t=k+1}^{T} (y_t - ȳ)(y_{t-k} - ȳ) / Σ_{t=1}^{T} (y_t - ȳ)²
```

The ACF measures the *linear* association between a series and its lagged self, including everything indirect: if `y_t` and `y_{t-1}` are correlated and `y_{t-1}` and `y_{t-2}` are correlated, then `y_t` and `y_{t-2}` will be correlated even with no direct `t-2` effect.

Signatures worth memorizing:

- **AR(1):** `ρ_k = φ^k`, exponential decay (geometric, alternating sign if `φ < 0`).
- **AR(p):** a mixture of decaying exponentials and damped sine waves; tails off, never exactly cuts off.
- **MA(1):** `ρ_1 = θ/(1+θ²)` (at most 0.5 in absolute value), `ρ_k = 0` for `k ≥ 2`.
- **MA(q):** `ρ_k = 0` for `k > q`: it cuts off after `q`.
- **ARMA(p,q):** tails off from lag 1 (the MA part controls the first `q` lags).
- **Random walk / trend:** very slow, often almost linear decay.
- **Seasonal series:** spikes at `m, 2m, 3m, ...`.
- **Long memory (ARFIMA):** hyperbolic, very slow decay.

### 2.2 How uncertain is a sample ACF?

Under white noise, `Var(r_k) ≈ 1/T`, so the 95% band is `±1.96/√T` (FPP3 §2.8: for `T = 50`, `±0.28`). Under an MA(k-1) model, Bartlett's formula:

```
Var(r_k) ≈ (1/T) (1 + 2 Σ_{j=1}^{k-1} ρ_j²)
```

(statsmodels `acf` documentation; FPP3 §2.8). This is why the bands of an ACF plot can widen at long lags for a strongly autocorrelated series. These bands are diagnostic, not a test: with 20 lags, one spike outside the 95% band is expected by chance.

### 2.3 Partial autocorrelation (PACF)

`α_k` is the correlation between `y_t` and `y_{t-k}` **after removing the linear effect of the intermediate lags** 1, ..., `k-1`. It equals the coefficient `φ_{kk}` of the last lag in an AR(k) fit:

```
α_1 = ρ_1
α_k = φ_{kk}   from   y_t = φ_{k1} y_{t-1} + ... + φ_{kk} y_{t-k} + ε_t
```

Computed by solving the Yule-Walker equations recursively with the Durbin-Levinson algorithm (statsmodels `pacf` offers `ywm`, `yw`, `ols`, `ld`, `ldb`; all estimate the same object). The same `±1.96/√T` band applies.

Signatures:

- **AR(p):** PACF has significant spikes up to lag `p`, then cuts off to zero.
- **MA(q):** PACF tails off (dominated by the invertible AR(∞) representation).
- **ARMA:** both ACF and PACF tail off.

### 2.4 Reading them together

| Model | ACF | PACF |
|---|---|---|
| AR(p) | tails off | cuts off after p |
| MA(q) | cuts off after q | tails off |
| ARMA(p,q) | tails off | tails off |

A useful asymmetry: **ACF identifies MA order, PACF identifies AR order.** For seasonal data read the same table at the seasonal lags: a single spike at lag `m` in the ACF suggests a seasonal MA(1), a single spike at lag `m` in the PACF suggests a seasonal AR(1) (FPP3 §9.9).

### 2.5 Portmanteau tests

Instead of eyeballing one lag at a time, test the joint null that the first `h` autocorrelations are zero:

```
Box-Pierce:   Q* = T Σ_{k=1}^{h} r_k²                       ~ χ²_h
Ljung-Box:    Q  = T(T+2) Σ_{k=1}^{h} r_k²/(T-k)             ~ χ²_h
```

Ljung-Box is the better finite-sample version (Ljung & Box 1978; FPP3 §5.4; Wikipedia, *Ljung–Box test*). For residuals of an ARIMA(p,d,q) model, use `h - p - q` degrees of freedom. The null is "no autocorrelation up to lag h", the alternative is "some". Choosing `h` matters: too short misses seasonality, too long dilutes a single spike; `h = 2m` or `h = 10` are common defaults. Rejection says something is left; it does not say at which lag (look at the ACF).

### 2.6 Cross-correlation and Granger causality

The cross-correlation function `CCF_k = Corr(y_t, x_{t-k})` is the two-series analogue; it is asymmetric and needs a pre-whitening step to be interpretable (a trend in both series makes every lag look significant). Granger causality tests whether lagged `x` improves the forecast of `y` beyond lagged `y`: it is predictive causality, not physical causation.

### 2.7 Pitfalls

- Pre-whitening matters for the CCF; for a single ACF, a trend dominates everything.
- The `±1.96/√T` band assumes white noise; for MA(q) use Bartlett.
- Sample ACFs are biased downward at long lags (`T-k` effective observations).
- ACF of residuals from a model has different bands than ACF of raw data (the residuals are constrained).
- A significant PACF spike at lag `k` can also arise from a seasonal or MA structure; confirm by fitting.

---

## 3. The ARIMA family

### 3.1 AR, MA, ARMA

```
AR(p):     y_t = c + φ_1 y_{t-1} + ... + φ_p y_{t-p} + ε_t
MA(q):     y_t = c + ε_t + θ_1 ε_{t-1} + ... + θ_q ε_{t-q}
ARMA(p,q): φ(B) y_t = c + θ(B) ε_t
```

with `φ(B) = 1 - φ_1 B - ... - φ_p B^p` and `θ(B) = 1 + θ_1 B + ... + θ_q B^q`.

- **Stationarity of the AR part**: all roots of `φ(z) = 0` must lie outside the unit circle. For AR(1) that is `|φ_1| < 1`; for AR(2): `φ_2 ± φ_1 < 1` and `|φ_2| < 1` (FPP3 §9.3).
- **Invertibility of the MA part**: all roots of `θ(z) = 0` outside the unit circle; for MA(1), `|θ_1| < 1`.

Invertibility is not just mathematical tidiness: an MA with `|θ| > 1` weights distant observations more than recent ones when you write `ε_t = Σ (-θ)^j y_{t-j}`, which makes no sense for forecasting (FPP3 §9.4). Statistically, `θ` and `1/θ` have the same autocovariances, so the data can never distinguish them; invertibility picks the useful representative.

### 3.2 Wold decomposition

Every weakly stationary, purely non-deterministic process can be written as

```
y_t = Σ_{j=0}^{∞} ψ_j ε_{t-j} + v_t       ψ_0 = 1
```

an MA(∞) plus a deterministic component `v_t` (Wold 1938; Wikipedia, *Wold's decomposition*). ARMA models are the rational, finite-parameter approximations to that MA(∞): `ψ(B) = θ(B)/φ(B)`. So "ARMA" is not a different world from "stationary process"; it is a parsimonious parametrization of the same Wold representation.

### 3.3 ARIMA and SARIMA

If `y_t` is not stationary but `Δ^d y_t` is, apply the ARMA model to the difference:

```
φ(B)(1 - B)^d y_t = c + θ(B) ε_t           ARIMA(p, d, q)
```

- `d` is the number of differences (the "I", integrated).
- `y_t` is `I(d)` if `(1-B)^d y_t` is stationary and `(1-B)^{d-1} y_t` is not.
- Special cases: white noise = ARIMA(0,0,0) without constant; random walk = ARIMA(0,1,0); random walk with drift = ARIMA(0,1,0) with constant; AR(p) = ARIMA(p,0,0); MA(q) = ARIMA(0,0,q) (FPP3 Table 9.1).
- A constant `c` in a model with `d = 1` is a **drift**; in a model with `d = 0` it is the long-run mean. The long-run forecast behavior depends on both: with `d = 2` forecasts follow a straight line, with `d = 1` they converge to a line, with `d = 0` they converge to the mean (FPP3 §9.5).

**SARIMA** multiplies in the seasonal terms:

```
Φ(B^m) φ(B) (1 - B^m)^D (1 - B)^d y_t = c + Θ(B^m) θ(B) ε_t     ARIMA(p,d,q)(P,D,Q)_m
```

Example, `ARIMA(1,1,1)(1,1,1)_4`:

```
(1 - φ_1 B)(1 - Φ_1 B^4)(1 - B)(1 - B^4) y_t = (1 + θ_1 B)(1 + Θ_1 B^4) ε_t
```

The seasonal operators act on lags `m, 2m, ...`; the non-seasonal ones on lags `1, 2, ...`. Usually `D = 1` at most, and often `d = 1` with `D = 1` for strongly seasonal monthly data.

**ARFIMA** allows a fractional `d ∈ (-0.5, 0.5)`, which gives long-memory decay `ρ_k ~ k^{2d-1}` between the exponential decay of ARMA and the non-stationary case. Useful for realized volatility and hydrological series; not the default.

### 3.4 ARIMAX and regression with ARIMA errors

Two different models hide under the name "ARIMAX":

```
(a) ARIMA with covariates:   y_t = β x_t + η_t,   φ(B)(1-B)^d η_t = θ(B) ε_t
(b) dynamic regression:      φ(B)(1-B)^d (y_t - β x_t) = θ(B) ε_t
```

(a) and (b) are the same thing when the ARIMA structure is on the error term (FPP3 §10.3). The distinction matters for the interpretation of `β`: in a model with `d = 1` and an `x` that also trends, `β` estimates a long-run relationship, and standard errors must account for the serial correlation (HAC/Newey-West or the ARIMA likelihood). Never interpret `β` from a plain OLS on trending series with DW far from 2.

### 3.5 Box-Jenkins workflow

Box & Jenkins (1970) made the loop:

1. **Identify**: plot, transform, difference to stationarity, look at ACF/PACF.
2. **Estimate**: MLE (or conditional least squares).
3. **Diagnose**: residual ACF, Ljung-Box, normality, outliers. If not white noise, go back.
4. **Forecast**: point forecast plus interval.

FPP3's version (§9.7):

1. Plot the data; find unusual observations.
2. Box-Cox transform if the variance changes.
3. Difference until stationary.
4. Look at ACF/PACF to guess `p`/`q`.
5. Fit candidates; use AICc to search.
6. Check residual ACF and a portmanteau test; adjust.
7. Forecast.

The ACF/PACF step is only a guess: a mixed ARMA has no clean cutoff, and the sample plots are noisy. AICc search is the workhorse; the plots are for sanity.

### 3.6 Estimation

The Gaussian likelihood of an ARIMA model is computed with the Kalman filter on the state-space form (statsmodels `ARIMA`/`SARIMAX` does exactly this: `SARIMAX` with `seasonal_order=(P,D,Q,s)` and MLE by default). Conditional sum of squares is the fast approximation (fix early errors to zero) and is what many implementations start from. Different software gives slightly different estimates because of different optimizers, parameterizations (AR vs partial autocorrelations), and treatment of initial values (FPP3 §9.6).

Fitting `p` and `q` with `d` fixed is a smooth problem; fits with different `d` are not comparable by likelihood-based criteria, because the differenced data are different (FPP3 §9.6).

### 3.7 Order selection

```
AIC  = -2 ln L + 2k
AICc = AIC + 2k(k+1)/(n - k - 1)
BIC  = -2 ln L + k ln n
```

with `k` the number of estimated parameters (including the error variance). AIC targets one-step predictive accuracy, BIC is consistent for the true order (if it exists), AICc corrects AIC's small-sample tendency to overfit. AICc is the default in `forecast::auto.arima` and FPP3's `ARIMA()`.

`d` and `D` must be chosen another way: unit-root tests (KPSS), or knowledge of the series. Choosing `d` by minimizing AIC is a common mistake.

### 3.8 The Hyndman-Khandakar algorithm

`forecast::auto.arima` / fable `ARIMA()`:

1. `0 ≤ d ≤ 2` by repeated KPSS tests (`ndiffs`).
2. `D` by a seasonal-strength test (`nsdiffs`, `F_S < 0.64 → D = 0`).
3. Fit four starting models on the differenced data: ARIMA(0,d,0), (2,d,2), (1,d,0), (0,d,1), with a constant unless `d = 2`, plus (0,d,0) without constant if `d ≤ 1`.
4. Stepwise search around the best AICc: change `p`/`q` by ±1, add/remove the constant.
5. Stop when no neighbor improves AICc (FPP3 §9.7; Hyndman & Khandakar 2008).

It is a heuristic: the stepwise search can miss the global optimum (`stepwise=FALSE` searches more), and AICc can still pick a non-white-noise model.

### 3.9 ARIMA vs ETS

Both are families of linear models for a series; ETS is exponential smoothing in state-space form, ARIMA is a rational transfer function. Some models are equivalent (e.g. ETS(A,N,N) = ARIMA(0,1,1)), but the families differ: ETS has odd unit roots for damped trends and is naturally seasonal, ARIMA is more flexible in the autocorrelation shape. FPP3 §9.10 compares them: ETS tends to be better for short seasonal series, ARIMA for richer autocorrelation. Fit both, compare with AICc/MASE on a test set, and never assume one wins.

### 3.10 Pitfalls

- Over-differencing: a negative MA(1) near -1 after differencing is a warning that `d` is one too large.
- Ignoring the constant: it changes the long-run forecast level.
- Fitting on the full sample and reporting in-sample accuracy: that is not a forecast.
- `auto.arima` on a series with a structural break will fit a mess; handle the break.
- SARIMA with `m = 60` (hourly data) is hopeless; use MSTL/STS or a shorter period.
- Box-Cox transform then back-transform: the point forecast on the original scale needs a bias correction (`E[e^X] = e^{μ + σ²/2}` for log-normal), otherwise you forecast the median, not the mean.

---

## 4. Unit roots and Dickey-Fuller

### 4.1 What a unit root is

For the AR polynomial `φ(z)`, a unit root is `φ(1) = 0`, i.e. `Σ φ_i = 1`: the characteristic equation has a root at 1. For AR(1), `φ_1 = 1`: the random walk. Consequences:

- shocks do not decay (impulse response stays at 1 forever);
- variance grows with time;
- the series is `I(1)`: one difference makes it stationary;
- spurious regression: two independent `I(1)` series look related.

`y_t` can have a unit root plus a deterministic trend (`y_t = a + b t + y_{t-1} + ε_t`, a random walk with drift); the test regression must allow for the trend to tell them apart.

### 4.2 The Dickey-Fuller test

Start from AR(1), `y_t = ρ y_{t-1} + u_t`, and subtract `y_{t-1}`:

```
Δ y_t = δ y_{t-1} + u_t        δ = ρ - 1
H0: δ = 0 (ρ = 1, unit root)   H1: δ < 0 (stationary)
```

Three deterministic specifications (Dickey & Fuller 1979):

```
(1) Δ y_t = δ y_{t-1} + u_t
(2) Δ y_t = a_0 + δ y_{t-1} + u_t
(3) Δ y_t = a_0 + a_1 t + δ y_{t-1} + u_t
```

The test statistic is `τ = δ̂ / SE(δ̂)`. It is **left-tailed**: the more negative, the stronger the evidence against a unit root.

Under H0 the regression is a random walk on its lag, and the t-statistic does **not** follow a Student-t or normal distribution: the OLS estimator is a functional of Brownian motion. The distribution is skewed left with a long left tail, and its critical values depend on specification (1)/(2)/(3) and on sample size. Tables: Dickey & Fuller (1979); modern p-values: MacKinnon (1994, 2010), used by statsmodels. Asymptotically at 5%: about -2.86 with a constant and -3.41 with a constant plus trend (statsmodels 0.15 gives -3.44/-2.86/-2.57 and -3.97/-3.41/-3.13 at n = 1000 for 1/5/10%).

### 4.3 Augmented Dickey-Fuller

The DF test assumes the errors `u_t` are white noise. If the series has ARMA dynamics, the regression's errors are autocorrelated and the size is wrong. The ADF test adds lagged differences as regressors:

```
Δ y_t = a_0 + a_1 t + δ y_{t-1} + Σ_{i=1}^{p} δ_i Δ y_{t-i} + ε_t
```

The extra terms whiten the errors (Said & Dickey 1984). The null and the τ statistic are the same, with the same nonstandard distribution. The test is one-sided: only negative values reject.

### 4.4 Choosing the lag length

- Too few lags: size distortion from leftover autocorrelation.
- Too many: power loss.

Options: AIC/BIC (statsmodels default AIC), the t-statistic on the last lag (drop while insignificant), or the Schwert rule of thumb for `maxlag`: `12 (n/100)^{1/4}` (Schwert 1989; statsmodels and the Zivot-Andrews doc use it).

### 4.5 Variants

- **Phillips-Perron (PP)**: the DF regression without augmentation, but the t-statistic is non-parametrically corrected for autocorrelation and heteroskedasticity with a Newey-West long-run variance (Phillips & Perron 1988). Robust, no lag choice in the regression, but a bandwidth choice instead; finite-sample performance is often worse than ADF (Davidson & MacKinnon 2004, as reported by Wikipedia).
- **DF-GLS / ERS**: GLS-detrend the series, then run ADF on the detrended data (Elliott, Rothenberg & Stock 1996). Better power near the unit root; the point-optimal test.
- **Ng-Perron**: modified PP/DF-GLS statistics with better small-sample size.
- **Phillips-Ouliaris**: residual-based unit-root tests for cointegration (see §5).
- **Zivot-Andrews**: one endogenous structural break under the alternative; the break date is chosen to give the most favorable ADF statistic (Zivot & Andrews 1992).
- **HEGY**: seasonal unit roots at all seasonal frequencies (Hylleberg et al. 1990).

### 4.6 KPSS: the null the other way

The KPSS test (Kwiatkowski, Phillips, Schmidt & Shin 1992) starts from

```
y_t = ξ t + r_t + e_t        r_t = r_{t-1} + u_t,  u_t ~ (0, σ_u²)
```

where `r_t` is a random walk and `e_t` is stationary. The null is `σ_u² = 0`: stationarity around a level (`ξ = 0`, regression "c") or around a trend (regression "ct"). The LM statistic is

```
η = (1/T²) Σ_{t=1}^{T} S_t² / ŝ²        S_t = Σ_{i=1}^{t} ê_i
```

where `ŝ²` is a long-run variance estimate (Newey-West). Critical values (KPSS 1992, as implemented in statsmodels):

| | 10% | 5% | 2.5% | 1% |
|---|---|---|---|---|
| level ("c") | 0.347 | 0.463 | 0.574 | 0.739 |
| trend ("ct") | 0.119 | 0.146 | 0.176 | 0.216 |

Reject (large η, small p) means "not stationary". Because the null is stationarity, KPSS is the complement of ADF, not a substitute.

### 4.7 Putting them together

| ADF (H0 unit root) | KPSS (H0 stationary) | Reading |
|---|---|---|
| not rejected | rejected | unit root (difference it) |
| rejected | not rejected | stationary |
| not rejected | not rejected | not enough information (near unit root, short sample) |
| rejected | rejected | structural break or a series that is stationary around a changing level |

The choice of deterministic terms is not innocent: include a trend only if the alternative is trend-stationarity, and remember that the critical values change. Dolado, Jenkinson & Sosvilla-Rivero (1990) formalize a testing sequence.

**The big caveat: failure to reject is not evidence of a unit root.** ADF has low power against near-unit roots and against stationary series with breaks. The DF Wikipedia page calls this "near observation equivalence". Report the test, the specification, and the p-value; then look at the economics of the series and the ACF.

### 4.8 Structural breaks

Perron (1989) showed that a series that is stationary around a broken trend can look like a unit root. Solutions: Zivot-Andrews (one endogenous break, H0 still unit root), HEGY for seasonality, Gregory-Hansen for cointegration with a break, or model the break explicitly (dummy variables) in a regression with ARIMA errors. Testing for a break and then testing for a unit root in the same data double-uses the data; the Zivot-Andrews critical values already account for the estimated break.

### 4.9 Spurious regression

Yule (1926) noticed nonsense correlations between trending series; Granger & Newbold (1974) gave the modern statement: regress two independent `I(1)` series,

```
y_t = α + β x_t + u_t
```

and OLS gives a high `R²`, a large t-statistic, and highly autocorrelated residuals (`DW` far below 2). The t-statistic does not have a t distribution; it diverges with `n`. The usual warning sign is `R² > DW`. A simulation with two independent random walks of length 200 gives `R² = 0.735` and a t-statistic of 23.4 - "highly significant" nonsense.

Nelson & Plosser (1982) found that most US macroeconomic series behave like `I(1)`. Whether they are truly unit-root or just near-unit-root trend-stationary is still debated, but the practical lesson is the same: test before regressing.

### 4.10 Pitfalls

- No constant when the series has a nonzero mean: the random walk with drift is then absorbed into the unit root, and power collapses.
- Trend included when it is not there: power loss.
- Testing the wrong level: if the series is `I(2)` (prices under inflation), one ADF may not reject; test the difference too.
- Structural breaks: see above.
- Multiple testing: run ADF, KPSS, PP, and ZA, and you will find "stationarity" by chance. Pick a spec based on the series, not on the p-values.
- Seasonal unit roots: a standard ADF on monthly data can miss the seasonal ones; use HEGY or seasonal differences.

---

## 5. Cointegration

### 5.1 Definition

If `x_t` and `y_t` are both `I(1)`, they are **cointegrated** if there is a `β` such that

```
y_t - β x_t ~ I(0)
```

i.e. a stationary linear combination. The series can wander, but the spread between them cannot drift away forever: a long-run equilibrium pulls them back (Engle & Granger 1987; Wikipedia, *Cointegration*). With `k` series there can be `r` independent cointegrating vectors, `0 ≤ r < k`, `r` is the cointegration rank, and `β'X_t` is the equilibrium error.

Equivalently: `X_t` is `I(1)` with a spectral density that is singular at frequency zero, of rank `r`.

### 5.2 Why it is not just a high R²

Two independent random walks also give a high `R²`. The difference is what happens to the residual: in a spurious regression the residual is still `I(1)` (it wanders), in a cointegrated system it is `I(0)` (it mean-reverts). So the test is always **a unit-root test on the residual, with the right critical values**.

The critical values are not the ordinary ADF ones: the residual is estimated, not observed, and the OLS coefficient `β̂` is chosen to make it look stationary. For one regressor plus a constant the 5% critical value is about -3.34 (vs -2.86 for a plain ADF); for two regressors about -3.76 (MacKinnon 1994/2010, computed from the statsmodels tables). Using the ordinary ADF values rejects far too often.

### 5.3 Engle-Granger two-step

1. OLS of `y_t` on `x_t` (and a deterministic term): `ŷ = α̂ + β̂ x_t`; keep `û_t`.
2. ADF on `û_t` **without a constant**, H0: no cointegration (the residual has a unit root). Reject → evidence of cointegration.
3. If cointegrated, the second-stage error-correction regression:

```
Δ y_t = α + γ (y_{t-1} - β̂ x_{t-1}) + Σ δ_i Δ y_{t-i} + Σ θ_j Δ x_{t-j} + ε_t
```

with `γ < 0` (speed of adjustment; `γ = 0` means no error correction, i.e. no cointegration in this direction).

Properties:

- OLS `β̂` is **superconsistent**: it converges at rate `T` instead of `√T`, because the `I(0)` error dominates.
- But its finite-sample bias can be large when the error is highly persistent; and the test depends on which variable is on the left (the Engle-Granger test is not symmetric).
- Only one cointegrating relationship is allowed.
- The residual test has low power when the equilibrium error is persistent.

### 5.4 Johansen

Johansen (1988, 1991) tests the rank of `Π` in the VECM directly:

```
Δ X_t = Π X_{t-1} + Σ_{i=1}^{p-1} Γ_i Δ X_{t-i} + μ + Φ D_t + ε_t
Π = α β'
```

`X_t` is `k`-dimensional, `Π` is `k×k` of rank `r`; `β` are the cointegrating vectors, `α` the adjustment speeds. The rank is the number of cointegrating relations. Johansen's reduced-rank regression gives eigenvalues `λ_1 ≥ ... ≥ λ_k` of a generalized eigenvalue problem, and two statistics:

```
trace statistic:     LR_trace(r) = -T Σ_{i=r+1}^{k} ln(1 - λ_i)      H0: rank ≤ r
max-eigenvalue:      LR_max(r)   = -T ln(1 - λ_{r+1})                H0: rank = r vs r+1
```

Testing is sequential from `r = 0`: reject `rank ≤ 0`, then test `rank ≤ 1`, ... until the first non-rejection. Critical values are nonstandard (Osterwald-Lenum 1992). statsmodels (`coint_johansen`) with `det_order=0` (constant) gives, for `k = 2`, 95% trace values 15.49 (r = 0) and 3.84 (r ≤ 1); for `k = 3`, 29.80, 15.49, 3.84.

Advantages over Engle-Granger: multiple relations, no left-hand-side choice, a likelihood-ratio framework, and estimates of `α` (which tells which series adjust). Costs: it is an asymptotic test, sensitive to the lag order, the deterministic specification, and small samples. Deterministic terms are the biggest practical trap:

- no constant (`det_order=-1`): only if all series have zero mean;
- constant restricted to the cointegrating relation: the standard choice for trending data (`det_order=0` in statsmodels restricts the constant to the long-run relation);
- unrestricted constant: allows a linear trend in the levels;
- trend in the relation: rarely justified with short macro data.

### 5.5 ECM and Granger representation

Engle & Granger (1987): cointegration and error correction are two sides of one coin (Granger's representation theorem). If `X_t` is cointegrated, it has an ECM representation:

```
Δ X_t = α β' X_{t-1} + Σ Γ_i Δ X_{t-i} + ε_t
```

and if the ECM has `α β'` of rank `r`, the levels are cointegrated. `α` is the adjustment matrix: `α_ij` is how fast variable `i` responds to equilibrium error `j`. A row of zeros in `α` means that variable does not adjust (it is weakly exogenous for the long-run relation), which is a testable restriction and often an economically meaningful one (e.g. the price adjusts, the policy rate does not).

An ECM forecasts better than a differenced VAR in the presence of cointegration: it keeps the long-run information that pure differencing throws away.

### 5.6 Alternatives and extensions

- **ARDL bounds test** (Pesaran, Shin & Smith 2001): model `y_t` in levels with lagged levels and differences of all variables. The bounds are for the case where regressors are all `I(0)` or all `I(1)` (not `I(2)`), so it works when you are unsure of the order. Good for small samples; the F-test's null is no level relationship.
- **Phillips-Ouliaris**: residual-based tests with tabulated nonstandard distributions that depend on the deterministic terms and the number of variables.
- **Gregory-Hansen** (1996): cointegration with a structural break in the relation.
- **Structural VAR / VECM with identification**: for causal questions; the long-run restrictions come from `β`, the short-run from `Γ` and the covariance matrix.
- **Fractional cointegration**: the error is `I(d)` with `0 < d < 1` (slow adjustment).

### 5.7 Applications

- **Pairs trading**: the hedge ratio `β` is the cointegrating vector; the spread `y - βx` is the trading signal, entered at `z`-score extremes and exited at the mean. The mean-reversion half-life comes from an AR(1) fit on the spread.
- **Macro relationships**: consumption and income, short and long rates, prices and wages, money demand.
- **Energy / commodity markets**: crude grades, gas hubs.
- **Any `y` and `x` that should not drift apart forever**, e.g. a metric and its denominator.

Careful: cointegration is a statistical property of a sample, not proof of an economic mechanism. Two series can cointegrate through a common third factor, and a relationship can vanish after a regime change.

### 5.8 Pitfalls

- Testing residuals with ordinary ADF critical values (over-rejects).
- Assuming all series are `I(1)` without testing: `I(2)` series need `I(2)` methods, and a mix of `I(0)` and `I(1)` changes the null.
- Deterministic terms: a constant in the cointegrating relation vs a drift is the difference between "no trend" and "linear trend".
- Lag order in the VECM: too short leaves autocorrelation and the test over-rejects; too long loses power.
- Structural breaks: a break in the equilibrium looks like no cointegration (or vice versa).
- Multiple testing and data mining: try 20 pairs and one will look cointegrated.
- Out-of-sample: cointegration in-sample does not guarantee that the spread mean-reverts in the future.

---

## 6. Forecast error metrics and intervals

### 6.1 Errors vs residuals

```
residual:        e_t = y_t - ŷ_{t|t-1}        in-sample, one-step
forecast error:  e_{T+h} = y_{T+h} - ŷ_{T+h|T}   out-of-sample, h-step
```

They are not the same. A model can have tiny residuals and terrible forecasts (overfit, or a structural change after the training set). Accuracy must be measured on data not used to fit (a test set or rolling-origin cross-validation).

### 6.2 Point-forecast metrics

```
MAE  = mean(|e_j|)
MSE  = mean(e_j²)          RMSE = √MSE
MAPE = mean(100 |e_j / y_j|)
sMAPE = mean(200 |e_j| / (|y_j| + |ŷ_j|))
MASE = mean(|e_j|) / [1/(T-m) Σ_{t=m+1}^{T} |y_t - y_{t-m}|]
RMSSE = √( mean(e_j²) / [1/(T-m) Σ (y_t - y_{t-m})²] )
```

Properties and traps:

- **MAE** is in the units of the data and is minimized by the median forecast. **RMSE/MSE** is also in units (RMSE) and is minimized by the mean; it punishes large errors quadratically, which matters for skewed distributions.
- **MAPE** is unit-free but: infinite or undefined when `y_j = 0`; explosive near zero; asymmetric (an over-forecast is penalized without bound, an under-forecast is capped at 100% because forecasts are non-negative); and it assumes a meaningful zero (not for temperature). It is a bad metric for intermittent demand.
- **sMAPE** was meant to fix the asymmetry, but it is still unstable near zero, can be negative, and Hyndman & Koehler (2006) recommend against it.
- **MASE** divides by the mean absolute error of the in-sample naive (or seasonal naive) forecast: scale-free, defined at zero, symmetric, interpretable (`MASE < 1` = better than naive on the training set). It is the recommended default for comparing across series (Hyndman & Koehler 2006; FPP3 §5.8).
- **RMSSE** is the squared-error analogue.
- **Skill scores** compare to a benchmark: `1 - (metric / benchmark)`, so 0 is the benchmark and positive is better.

There is no universally best metric. Choose the loss that matches the decision: MAE for median-like costs, MSE when big misses hurt more, pinball loss for quantiles, MASE for cross-series comparison. Report several, and always report the baseline (naive / seasonal naive).

### 6.3 Distributional accuracy

A point metric ignores the uncertainty. For probabilistic forecasts:

- **Quantile (pinball) loss**: for probability `p` and quantile forecast `f_p`,

```
Q_{p,t} = 2(1-p)(f_p - y_t)   if y_t < f_p
Q_{p,t} = 2p (y_t - f_p)      if y_t ≥ f_p
```

The multiplier 2 is optional; `p = 0.5` gives the absolute error.

- **Winkler score** for an interval `[l, u]` at level `1 - α`:

```
W = (u - l)                      if l ≤ y ≤ u
W = (u - l) + (2/α)(l - y)        if y < l
W = (u - l) + (2/α)(y - u)        if y > u
```

Length plus a penalty for being outside; lower is better. It equals `(Q_{α/2} + Q_{1-α/2})/α`.

- **CRPS** (continuous ranked probability score): the quantile loss integrated over all `p`, i.e. a proper score for the whole distribution. Lower is better; it reduces to MAE for a point forecast.

- **Calibration and sharpness**: a probabilistic forecast should be both calibrated (PIT histogram uniform, nominal coverage achieved) and sharp (narrow). Coverage alone is gameable by huge intervals; sharpness alone by overconfident ones. Report both, plus the average interval width.

`M5`-style aggregation metrics (weighted RMSSE across a hierarchy) exist because a business cares about many series at once; they are just weighted averages of per-series scaled errors, with weights designed to stop the biggest series from dominating.

### 6.4 Prediction intervals

A prediction interval `[l, u]` covers with probability `1 - α`: `P(y_{T+h} ∈ [l, u]) = 1 - α`. For a normal forecast distribution:

```
ŷ_{T+h|T} ± z_{α/2} σ_h          80%: z = 1.28    95%: z = 1.96
```

For ARIMA, `σ_h² = σ² Σ_{j=0}^{h-1} ψ_j²`, where `ψ_j` are the MA(∞) coefficients of the fitted model:

- `h = 1`: `σ_1 = σ` for every ARIMA model (FPP3 §9.8).
- Random walk: `ψ_j = 1` → `σ_h = σ√h`. FPP3 Table 5.2: naive `σ√h`, mean `σ√(1 + 1/T)`, seasonal naive `σ√(k+1)` where `k = floor((h-1)/m)`, drift `σ√(h(1 + h/(T-1)))`.
- AR(1): `σ_h² = σ² (1 - φ^{2h})/(1 - φ²) → σ²/(1 - φ²)` as `h → ∞`. Verified numerically: `φ = 0.89`, `σ = 0.98` → sd converges to 2.16.
- For `d = 0` the interval converges to the process sd; for `d ≥ 1` it keeps growing (for `d = 2`, linearly in `h`). This is why differencing inflates intervals.

Why intervals are often too narrow (FPP3 §9.8): they only account for innovation variance. They ignore parameter uncertainty, model-selection uncertainty, non-normal residuals, and structural change. ARIMA intervals from a long series are usually optimistic.

Alternatives when the Gaussian assumption fails:

- **bootstrap** residuals: resample residual vectors (keeping cross-sectional dependence), simulate paths, take quantiles (FPP3 §5.5);
- **conformal prediction**: distribution-free coverage under exchangeability; for time series use blocked/rolling variants, which is not exchangeable, so the guarantee is approximate;
- **Bayesian / simulation**: posterior predictive from an MCMC or particle filter;
- **empirical quantiles** from a rolling backtest (honest, but needs many origins).

Transformations: if you modelled `log y`, the interval on the original scale is `exp(l ± zσ)`; the point forecast `exp(ŷ)` estimates the median, and `exp(ŷ + σ²/2)` the mean (log-normal bias correction). Quantiles are preserved under monotone transforms, so interval coverage is fine either way - the point forecast is what shifts.

### 6.5 Backtesting and comparing methods

- **Training / test split**: test set at least as long as the maximum horizon, typically 20%.
- **Rolling-origin (time series) cross-validation**: for each origin `t`, fit on `1..t`, forecast `h` steps, score; average. Never use random K-fold: it leaks the future.
- **Diebold-Mariano test** (Diebold & Mariano 1995): compare two forecast methods with loss differential `d_t = L(e1_t) - L(e2_t)`. H0: equal expected loss. `DM = d̄ / √(LRV/T)` with `LRV` the long-run variance (HAC/Newey-West), asymptotically N(0,1). The Harvey-Leybourne-Newbold (1997) version corrects the small-sample size. Rejection says the difference is significant; it does not say the winner is good.
- **Multi-step evaluation**: score each horizon separately; an `h = 1` winner can lose at `h = 12`.
- **Forecast combination**: averaging across models usually beats picking one (Bates & Granger 1969; FPP3 §13.4).
- **Reconciliation**: hierarchical forecasts should be coherent (children sum to parents). Base forecasts are reconciled by MinT (minimum trace, `W` weighting) or simple bottom-up/top-down. Evaluate with the same metric at every level.

### 6.6 Pitfalls

- Evaluating on training data, or tuning on the test set.
- Comparing methods on different test periods or different origins.
- Using MAPE on series with zeros or small values.
- Reporting only RMSE when the decision cares about the median.
- Ignoring the baseline: a complex model must beat naive/seasonal naive.
- Intervals with no coverage check: always compute empirical coverage from a backtest.
- Data leakage: using future values in the seasonal difference or in the scaling of a feature.

---

## 7. One-page cheat sheet

| Question | Look at |
|---|---|
| Is there trend / season? | time plot, STL, seasonal subseries plot |
| Is it stationary? | ACF decay, ADF + KPSS, differenced plot |
| How many differences? | KPSS (repeated), over-differencing check (MA near -1) |
| AR or MA order? | PACF cuts → AR(p); ACF cuts → MA(q) |
| Are residuals white noise? | residual ACF, Ljung-Box (df = h - p - q) |
| Is there a long-run relation? | cointegration test (EG / Johansen), ECM |
| Which forecast is better? | test-set MAE/MASE/CRPS, DM test, rolling origin |
| How uncertain? | prediction interval, empirical coverage, PIT |

---

## 8. Recall

1. Why does a random walk have a constant mean but no finite variance at any time?
2. For an AR(2), the ACF tails off. What does the PACF do?
3. ADF p = 0.62, KPSS p = 0.03. What is the conclusion and the next step?
4. Why does an Engle-Granger residual test need different critical values from an ordinary ADF?
5. Why can MAPE be above 100% for an under-forecast but never for an over-forecast?
6. For a random walk, what is the ratio of the 95% interval width at h = 4 to h = 1?

<details><summary>Answers</summary>

1. The mean is `y_0` (or a constant), but `Var(y_t) = tσ²` grows without bound; the process is not covariance-stationary.
2. It cuts off after lag 2 (assuming an AR(2) with no MA part).
3. Neither null is cleanly accepted: evidence of a unit root. Difference the series (d = 1), re-run both tests, and check for a structural break before believing it.
4. The residual is estimated by OLS, and the coefficient is chosen to make it as stationary as possible, which shifts the null distribution left: 5% is about -3.34 instead of -2.86 for one regressor plus a constant.
5. The percentage error is `100(y - ŷ)/y`. An over-forecast has `ŷ > y` and `|ŷ - y|/y` can grow without bound; an under-forecast has `ŷ ≥ 0`, so `|ŷ - y|/y ≤ 1`, i.e. at most 100%.
6. `σ√4 / σ√1 = 2`: twice as wide.

</details>

---

## 9. References

Primary sources used in this note:

- Hyndman, R.J. & Athanasopoulos, G. (2021-2025). *Forecasting: Principles and Practice*, 3rd ed. OTexts. https://otexts.com/fpp3/ - chapters 2, 3, 4, 5, 9, 11, 13.
- Box, G.E.P. & Jenkins, G.M. (1970). *Time Series Analysis: Forecasting and Control*. Holden-Day.
- Box, G.E.P. & Cox, D.R. (1964). An analysis of transformations. *JRSS B* 26(2), 211-252.
- Cleveland, R.B., Cleveland, W.S., McRae, J.E. & Terpenning, I.J. (1990). STL: a seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics* 6(1), 3-33.
- Dickey, D.A. & Fuller, W.A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *JASA* 74(366), 427-431.
- Said, S.E. & Dickey, D.A. (1984). Testing for unit roots in autoregressive-moving average models of unknown order. *Biometrika* 71(3), 599-607.
- Phillips, P.C.B. & Perron, P. (1988). Testing for a unit root in time series regression. *Biometrika* 75(2), 335-346.
- Kwiatkowski, D., Phillips, P.C.B., Schmidt, P. & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics* 54(1-3), 159-178.
- MacKinnon, J.G. (1994). Approximate asymptotic distribution functions for unit-root and cointegration tests. *JBES* 12(2), 167-176; MacKinnon, J.G. (2010). Critical values for cointegration tests. Queen's Economics Department WP 1227.
- Elliott, G., Rothenberg, T.J. & Stock, J.H. (1996). Efficient tests for an autoregressive unit root. *Econometrica* 64(4), 813-836.
- Zivot, E. & Andrews, D.W.K. (1992). Further evidence on the great crash, the oil-price shock, and the unit-root hypothesis. *JBES* 10(3), 251-270.
- Perron, P. (1989). The great crash, the oil price shock, and the unit root hypothesis. *Econometrica* 57(6), 1361-1401.
- Hylleberg, S., Engle, R.F., Granger, C.W.J. & Yoo, B.S. (1990). Seasonal integration and cointegration. *Journal of Econometrics* 44(1-2), 215-238.
- Engle, R.F. & Granger, C.W.J. (1987). Co-integration and error correction: representation, estimation, and testing. *Econometrica* 55(2), 251-276.
- Johansen, S. (1988). Statistical analysis of cointegration vectors. *Journal of Economic Dynamics and Control* 12(2-3), 231-254; Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. *Econometrica* 59(6), 1551-1580.
- Granger, C.W.J. & Newbold, P. (1974). Spurious regressions in econometrics. *Journal of Econometrics* 2(2), 111-120.
- Yule, G.U. (1926). Why do we sometimes get nonsense-correlations between time-series? *JRSS* 89(1), 1-63.
- Nelson, C.R. & Plosser, C.I. (1982). Trends and random walks in macroeconomic time series. *Journal of Monetary Economics* 10(2), 139-162.
- Pesaran, M.H., Shin, Y. & Smith, R.J. (2001). Bounds testing approaches to the analysis of level relationships. *Journal of Applied Econometrics* 16(3), 289-326.
- Gregory, A.W. & Hansen, B.E. (1996). Residual-based tests for cointegration in models with regime shifts. *Journal of Econometrics* 70(1), 99-126.
- Osterwald-Lenum, M. (1992). A note with quantiles of the asymptotic distribution of the maximum likelihood cointegration rank test statistics. *Oxford Bulletin of Economics and Statistics* 54(3), 461-472.
- Ljung, G.M. & Box, G.E.P. (1978). On a measure of lack of fit in time series models. *Biometrika* 65(2), 297-303.
- Hyndman, R.J. & Koehler, A.B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting* 22(4), 679-688.
- Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *JBES* 13(3), 253-263; Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting* 13(2), 281-291.
- Hyndman, R.J. & Khandakar, Y. (2008). Automatic time series forecasting: the forecast package for R. *Journal of Statistical Software* 27(3), 1-22.
- Gneiting, T. & Katzfuss, M. (2014). Probabilistic forecasting. *Annual Review of Statistics and Its Application* 1, 125-151.
- Hamilton, J.D. (2018). Why you should never use the Hodrick-Prescott filter. *Review of Economics and Statistics* 100(5), 831-843.
- Dagum, E.B. & Bianconcini, S. (2016). *Seasonal Adjustment Methods and Real Time Trend-Cycle Estimation*. Springer.

Reference implementations consulted: statsmodels `tsa.stattools` (`adfuller`, `kpss`, `acf`, `pacf`, `coint`, `zivot_andrews`), `tsa.arima.model.ARIMA`, `tsa.statespace.SARIMAX`, `tsa.vector_ar.vecm.coint_johansen`, `tsa.seasonal` (`STL`, `seasonal_decompose`); R `forecast` (`auto.arima`, `ndiffs`, `tsCV`, `accuracy`, `dm.test`), `tseries`, `urca`, `vars`.
