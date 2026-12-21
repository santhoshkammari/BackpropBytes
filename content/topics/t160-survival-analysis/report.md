# 160 — Survival analysis

**Part:** 04 Classical Machine Learning
**Status:** done
**Started:** 2026-12-22
**Method:** Read the primary papers and library docs → work small examples by hand → diagram the mechanics

## What we are looking at

Survival analysis is the statistics of **time to an event** when not every event is observed. A patient is still alive at the end of the study, a machine is still running, a customer has not churned yet: we know only that the event is *later* than the last contact. Throwing those subjects away or pretending the event happened at the last contact both bias the answer. Survival analysis uses the partial information correctly.

The same machinery answers: time to death or readmission, time to churn, time to a machine failure, time to next purchase, time to loan default, time to recidivism.

The target is not a number, it is a **pair**: a duration and an event indicator (plus the entry time in more complex designs). That is why ordinary regression does not fit.

## Why ordinary regression fails

Three naive approaches and what goes wrong:

- **Regress the observed time on x.** Censored times are shorter than the true times, so the fit is pulled down. The size of the bias depends on how much censoring there is.
- **Drop censored subjects.** They are exactly the ones who survived longer, so survival is underestimated and the hazard overestimated. Also wasteful.
- **Binary label "event by 12 months".** Loses *when* it happened, depends entirely on the horizon, and the subjects censored before 12 months have no label at all.

The good formulation keeps every subject in the **risk set** until their last observed time, and lets censoring remove them from later risk sets without pretending an event happened.

### Censoring and truncation are different things

Censoring hides the event time but keeps the subject in the study up to the censoring time:

- **Right-censored:** the usual case, know `T > C`. End of study, lost to follow-up, withdrawal.
- **Left-censored:** know `T ≤ L` (the event happened before the first test).
- **Interval-censored:** know `L < T ≤ R` (event happened between two visits).

**Truncation** (delayed entry) is different: the subject is only in the sample *because* they survived to enter. With left truncation at `L`, the risk set at time `t` is `{j: L_j < t ≤ T_j}`. Ignoring it makes early survival look too good.

Both methods assume **independent (non-informative) censoring**: `C ⟂ T | x`. If sicker people leave the study earlier, Kaplan–Meier is biased upward and needs inverse-probability weighting or a sensitivity analysis.

<figure class="dg">
<svg viewBox="0 0 520 290" role="img" aria-label="Four subjects on a time axis in months. A dotted marker at 18 shows right censoring: the event is later. A filled dot at 12 shows an observed event. A bracket from 0 to 6 shows left censoring: the event happened before entry. A bracket from 9 to 15 shows interval censoring: the event is somewhere between two visits.">
<text class="s m" x="90" y="18">time since entry, in months</text>
<text class="s" x="90" y="42">right-censored at 18: alive, the event is later</text>
<path class="ln" d="M90,56 H390"/>
<path class="lo" d="M390,44 V68"/>
<text class="s ok" x="400" y="60">censored</text>
<text class="s" x="90" y="92">event observed at 12</text>
<path class="ln" d="M90,106 H290"/>
<circle class="fa" cx="290" cy="106" r="5"/>
<text class="s ac" x="300" y="110">event</text>
<text class="s" x="90" y="142">left-censored at 6: the event already happened</text>
<path class="lw" d="M90,156 H190"/>
<path class="lw" d="M190,148 V164"/>
<text class="s wa" x="200" y="160">only know T ≤ 6</text>
<text class="s" x="90" y="192">interval-censored: the event is between visits</text>
<path class="lw" d="M240,206 H340"/>
<path class="lw" d="M240,198 V214"/>
<path class="lw" d="M340,198 V214"/>
<text class="s wa" x="350" y="210">only know 9 &lt; T ≤ 15</text>
<path class="gr" d="M90,240 H490"/>
<path class="gr" d="M90,236 V244"/>
<path class="gr" d="M190,236 V244"/>
<path class="gr" d="M290,236 V244"/>
<path class="gr" d="M390,236 V244"/>
<path class="gr" d="M490,236 V244"/>
<text class="s m" x="90" y="262" text-anchor="middle">0</text>
<text class="s m" x="190" y="262" text-anchor="middle">6</text>
<text class="s m" x="290" y="262" text-anchor="middle">12</text>
<text class="s m" x="390" y="262" text-anchor="middle">18</text>
<text class="s m" x="490" y="262" text-anchor="middle">24</text>
<text class="s m" x="20" y="282">dot = event · tick = censored · bracket = event somewhere inside</text>
</svg>
<figcaption>Censoring pins the event to one side of the observed time (or inside an interval), so the subject's information is used up to the last known time instead of being discarded.</figcaption>
</figure>

## The language: survival, hazard, cumulative hazard

For a non-negative event time `T`:

```
S(t) = P(T > t) = 1 - F(t)      survival function, starts at 1, never increases
f(t) = -dS/dt                  density
h(t) = f(t) / S(t)              hazard
H(t) = integral of h from 0 to t
S(t) = exp(-H(t))              and   f(t) = h(t) * S(t)
```

`h(t)` is **not a probability**: it is an instantaneous rate conditioned on survival so far, can exceed 1, and has units of 1/time. Example: `h(40) = 0.02 per year` means "among 40-year-olds, 2% per year at this instant", not "2% will die at 40".

Any one of `f`, `S`, `h`, `H` determines the other three. That is why a model can be written in whichever form is convenient.

In **discrete time** (months, cycles), with `d_j` events and `n_j` at risk in interval `j`:

```
h_j = d_j / n_j
S_j = product over k <= j of (1 - h_k)
```

That product is exactly the Kaplan–Meier estimator: KM is the discrete hazard estimator.

Useful summaries: median `= min{t: S(t) <= 0.5}`; mean `= integral of S(t) dt`, which is not estimable when the tail is censored, so people report **restricted mean survival time (RMST)** `integral_0^tau S`.

Shapes you meet: exponential (`h` constant), Weibull (`h = k/lambda * (t/lambda)^(k-1)`: increasing if `k>1`, decreasing if `k<1`), bathtub for human mortality, log-normal and log-logistic (non-monotone `h`).

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="The four functions are linked. The hazard h integrates to the cumulative hazard H. H turns into the survival S by exp of minus H. The density f equals h times S. So knowing any one gives all the others.">
<defs><marker id="r160a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="40" width="130" height="44" rx="6"/>
<text class="mono" x="85" y="67" text-anchor="middle">hazard h(t)</text>
<rect class="bx" x="195" y="40" width="130" height="44" rx="6"/>
<text class="mono" x="260" y="67" text-anchor="middle">H(t) = ∫ h du</text>
<rect class="bxo" x="370" y="40" width="130" height="44" rx="6"/>
<text class="mono" x="435" y="67" text-anchor="middle">S(t) = e^(−H)</text>
<path class="ln" d="M150,62 H190" marker-end="url(#r160a)"/>
<path class="ln" d="M325,62 H365" marker-end="url(#r160a)"/>
<text class="s m" x="170" y="84" text-anchor="middle">integrate</text>
<text class="s m" x="345" y="84" text-anchor="middle">exp(−)</text>
<rect class="bx" x="195" y="150" width="130" height="44" rx="6"/>
<text class="mono" x="260" y="177" text-anchor="middle">density f(t)</text>
<path class="ln" d="M85,84 V172 H190" marker-end="url(#r160a)"/>
<path class="ln" d="M435,84 V172 H330" marker-end="url(#r160a)"/>
<text class="s m" x="140" y="164" text-anchor="middle">× S</text>
<text class="s m" x="382" y="164" text-anchor="middle">× h</text>
<text class="mono" x="260" y="236" text-anchor="middle">h = f/S · S = exp(−H) · f = h·S</text>
<text class="s m" x="260" y="262" text-anchor="middle">know any one → all four</text>
<text class="s m" x="260" y="286" text-anchor="middle">median: S(t) = 0.5</text>
</svg>
<figcaption>Hazard, cumulative hazard, survival and density are four views of the same distribution: integrate, exponentiate, multiply.</figcaption>
</figure>

## Kaplan–Meier (the product-limit estimator)

Data: `(t_i, delta_i)` for `i = 1..n`. Sort the distinct event times `t_j`. Let `n_j` = number at risk just before `t_j` (observed time `>= t_j`), `d_j` = number of events at `t_j`.

```
S_hat(t) = product over t_j <= t of (1 - d_j / n_j)
```

- A censored subject contributes a factor `1 - 0/ n = 1`: censoring changes `n` for later times but never steps the curve.
- Convention: a subject censored at `t` is at risk *at* `t`, and leaves just after.
- The curve steps down only at event times, is flat in between, and stays flat after the last event if the tail is censored.
- If the last time is an event with `n = d`, the last factor is 0 and `S` reaches 0.
- It is the non-parametric maximum likelihood estimator under right censoring (Kaplan & Meier 1958).

### Worked example (n = 7)

Times in weeks: `2, 4, 6, 8, 10` are events; `12, 14` are censored (lost to follow-up and end of study).

| t | at risk n | events d | factor 1 − d/n | S(t) |
|---:|---:|---:|---|---:|
| 0 | 7 | 0 | 1 | 1.000 |
| 2 | 7 | 1 | 6/7 | 0.857 |
| 4 | 6 | 1 | 5/6 | 0.714 |
| 6 | 5 | 1 | 4/5 | 0.571 |
| 8 | 4 | 1 | 3/4 | 0.429 |
| 10 | 3 | 1 | 2/3 | 0.286 |
| 12 | 2 | 0 (censored) | 1 | 0.286 |
| 14 | 1 | 0 (censored) | 1 | 0.286 |

Median: `S(6) = 0.571 > 0.5` and `S(8) = 0.429 <= 0.5`, so median = 8 weeks. At `t = 10`, the two later subjects are still at risk (they have not been censored yet), which is why `n = 3` there.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="Kaplan-Meier curve for seven subjects: it steps down at 2, 4, 6, 8 and 10 weeks from 1 to 0.286, then stays flat after censoring at 12 and 14. The median is 8 weeks, where the curve first crosses 0.5. The risk table below shows 7, 6, 5, 4, 3, 2, 1 at risk.">
<text class="h" x="20" y="20">Kaplan–Meier, n = 7</text>
<path class="gr" d="M70,40 H470"/>
<path class="gr" d="M70,87.5 H470"/>
<path class="gr" d="M70,135 H470"/>
<path class="gr" d="M70,182.5 H470"/>
<path class="gr" d="M70,230 H470"/>
<text class="s m" x="60" y="44" text-anchor="end">1.0</text>
<text class="s m" x="60" y="91.5" text-anchor="end">0.75</text>
<text class="s m" x="60" y="139" text-anchor="end">0.5</text>
<text class="s m" x="60" y="186.5" text-anchor="end">0.25</text>
<text class="s m" x="60" y="234" text-anchor="end">0</text>
<path class="la dash" d="M70,135 H283.3"/>
<path class="la dash" d="M283.3,135 V230"/>
<text class="s ac" x="292" y="128">median = 8</text>
<path class="la" d="M70,40 H123.3 V67.1 H176.7 V94.3 H230 V121.4 H283.3 V148.6 H336.7 V175.7 H470"/>
<path class="lo" d="M390,168 V183"/>
<path class="lo" d="M443.3,168 V183"/>
<text class="s ok" x="390" y="200" text-anchor="middle">censored</text>
<path class="gr" d="M70,230 H470"/>
<text class="s m" x="70" y="250" text-anchor="middle">0</text>
<text class="s m" x="123.3" y="250" text-anchor="middle">2</text>
<text class="s m" x="176.7" y="250" text-anchor="middle">4</text>
<text class="s m" x="230" y="250" text-anchor="middle">6</text>
<text class="s m" x="283.3" y="250" text-anchor="middle">8</text>
<text class="s m" x="336.7" y="250" text-anchor="middle">10</text>
<text class="s m" x="390" y="250" text-anchor="middle">12</text>
<text class="s m" x="443.3" y="250" text-anchor="middle">14</text>
<text class="s m" x="20" y="282">at risk</text>
<text class="s mono" x="70" y="282" text-anchor="middle">7</text>
<text class="s mono" x="123.3" y="282" text-anchor="middle">7</text>
<text class="s mono" x="176.7" y="282" text-anchor="middle">6</text>
<text class="s mono" x="230" y="282" text-anchor="middle">5</text>
<text class="s mono" x="283.3" y="282" text-anchor="middle">4</text>
<text class="s mono" x="336.7" y="282" text-anchor="middle">3</text>
<text class="s mono" x="390" y="282" text-anchor="middle">2</text>
<text class="s mono" x="443.3" y="282" text-anchor="middle">1</text>
<text class="s m" x="20" y="310">events</text>
<text class="s mono" x="70" y="310" text-anchor="middle">0</text>
<text class="s mono" x="123.3" y="310" text-anchor="middle">1</text>
<text class="s mono" x="176.7" y="310" text-anchor="middle">1</text>
<text class="s mono" x="230" y="310" text-anchor="middle">1</text>
<text class="s mono" x="283.3" y="310" text-anchor="middle">1</text>
<text class="s mono" x="336.7" y="310" text-anchor="middle">1</text>
<text class="s mono" x="390" y="310" text-anchor="middle">c</text>
<text class="s mono" x="443.3" y="310" text-anchor="middle">c</text>
</svg>
<figcaption>Each event divides the curve by its risk set (1 − d/n); censoring only shrinks the risk set for later times, so the curve never drops at a censored time.</figcaption>
</figure>

### Uncertainty: Greenwood's formula

```
Var(S_hat(t)) = S_hat(t)^2 * sum over event times <= t of d_j / (n_j * (n_j - d_j))
```

For the example at `t = 10`: the sum is `1/42 + 1/30 + 1/20 + 1/12 + 1/6 = 5/14 ≈ 0.357`, `S^2 = 4/49`, so `Var ≈ 0.0292`, `SE ≈ 0.171`.

A plain Wald interval `S ± 1.96 SE` at `t = 10` is `(-0.05, 0.62)`: it crosses 0, which is impossible. The usual fix is the **log–log** (complementary log–log) interval:

```
CI = S^exp(±1.96 * se_loglog),   se_loglog = SE / (S * |log S|)
```

which gives about `(0.04, 0.61)`. The tail of a KM curve is wide; a flat-looking curve at the end can have a huge CI because few subjects are left.

### Comparing groups: the log-rank test

At each event time `j`, with `n_gj` at risk in group `g`, `d_j` total events and `d_gj` events in group `g`:

```
E_g = sum_j d_j * n_gj / n_j          expected events in group g under H0
O_g = sum_j d_gj                      observed
```

For two groups, `(O_1 - E_1)^2 / V` with

```
V = sum_j n_1j n_2j d_j (n_j - d_j) / (n_j^2 (n_j - 1))
```

is `chi^2` with 1 df under equal survival. More groups: the quadratic form `(O-E)' V^-1 (O-E)`, df `= groups - 1`. It is the score test of a Cox model with a group indicator, and each event time counts equally.

Variants: Gehan–Breslow weights by `n_j`, Peto–Peto, weighted log-rank (early or late differences), max-combo for crossing curves.

Limitations: no covariate adjustment (except stratification), needs independent censoring, tests a whole-curve null that may hide crossing, and has little power when events are few at the tail. And if competing risks exist, `1 - KM` is the wrong curve to compare.

## Cox proportional hazards

```
h(t|x) = h0(t) * exp(beta'x)
```

- `h0(t)` is unspecified: semi-parametric.
- `h(t|x1)/h(t|x2) = exp(beta'(x1 - x2))`: the **proportional hazards** assumption, constant over time.
- `S(t|x) = S0(t)^exp(beta'x)`.

### Partial likelihood: why the baseline cancels

Order the event times `t_(i)` and let `R_i` be the risk set at `t_(i)`. The partial likelihood is

```
PL(beta) = product over events i of exp(beta'x_i) / sum_{j in R_i} exp(beta'x_j)
```

Each factor asks: *given that an event happened at `t_i` and who was at risk, what is the chance it was subject i?* The baseline `h0(t_i)` appears in numerator and denominator and cancels. The product is not a full likelihood, but the estimator is consistent and asymptotically efficient (Cox 1972; Efron 1977).

Score and Hessian:

```
U(beta) = sum over events i [ x_i - weighted mean of x in R_i ]
H(beta) = - sum over events i [ weighted covariance of x in R_i ]
```

Solved by Newton–Raphson (IRLS). The information matrix is `-H`.

**Ties.** Breslow's approximation uses `[sum_{R} e^(eta_j)]^d` in the denominator for `d` tied events. Efron's is closer:

```
numerator: product over tied events of e^(eta_j)
denominator: product for r = 0..d-1 of [ sum_R e^(eta_j) - (r/d) * sum_D e^(eta_j) ]
```

With many ties (monthly data, small-time granularity) the choice matters; use Efron (R `coxph` default) or move to discrete-time models.

**Baseline hazard** after fitting (Breslow estimator):

```
H0_hat(t) = sum over event times <= t of d_i / sum_{j in R(t_i)} exp(beta'x_j)
S_hat(t|x) = exp(-H0_hat(t) * exp(beta'x))
```

<figure class="dg">
<svg viewBox="0 0 520 310" role="img" aria-label="Five subjects A to E on a time axis with covariate x. At the event time of B, t = 4, the risk set is B, C, D and E: A already had its event. The partial likelihood factor is exp(beta times x of B) over the sum of exp(beta x) for the four at risk, which is 1 over 2 plus 2 e to the beta.">
<text class="h" x="20" y="24">Partial likelihood at t = 4</text>
<text class="s m" x="60" y="48">event / censor</text>
<text class="s m" x="470" y="48" text-anchor="end">covariate</text>
<text class="s mono" x="30" y="79" text-anchor="end">A</text>
<path class="ln dash" d="M60,75 H144"/>
<circle class="fm" cx="144" cy="75" r="5"/>
<text class="s mono m" x="154" y="79">x=1</text>
<text class="s mono" x="30" y="119" text-anchor="end">B</text>
<path class="la" d="M60,115 H228"/>
<circle class="fa" cx="228" cy="115" r="5"/>
<text class="s mono" x="238" y="119">x=0</text>
<text class="s mono" x="30" y="159" text-anchor="end">C</text>
<path class="la" d="M60,155 H270"/>
<circle class="fa" cx="270" cy="155" r="5"/>
<text class="s mono" x="280" y="159">x=1</text>
<text class="s mono" x="30" y="199" text-anchor="end">D</text>
<path class="la" d="M60,195 H354"/>
<circle class="fa" cx="354" cy="195" r="5"/>
<text class="s mono" x="364" y="199">x=1</text>
<text class="s mono" x="30" y="239" text-anchor="end">E</text>
<path class="la" d="M60,235 H438"/>
<path class="lo" d="M438,227 V243"/>
<text class="s mono" x="448" y="239">x=0</text>
<path class="la dash" d="M228,55 V245"/>
<text class="s ac" x="228" y="68" text-anchor="middle">event</text>
<text class="s m" x="60" y="266">blue = still at risk at t = 4 · grey = event already happened</text>
<text class="mono" x="60" y="290">1 / (2 + 2e^β)</text>
<text class="s m" x="190" y="290">← e^0 over e^0 + e^β + e^β + e^0</text>
</svg>
<figcaption>The Cox likelihood only compares the subject who failed with those still at risk at that moment: the baseline hazard is the same for all of them and cancels.</figcaption>
</figure>

### Reading the coefficients

- `exp(beta_k)` is the hazard ratio for a one-unit increase in `x_k`, other covariates fixed.
- Binary covariate: the hazard ratio between the groups.
- Standardized: `exp(beta_k * SD_k)` per standard deviation, handy to compare covariates on different scales.
- `beta > 0` means higher hazard, shorter survival.
- Example: `beta = 0.69` gives `HR = e^0.69 ≈ 2`: at any time, the risk is twice as high, and `S_1(t) = S_0(t)^2`. At `S_0 = 0.5`, `S_1 = 0.25`; at `S_0 = 0.2`, `S_1 = 0.04`. The ratio is constant, the absolute gap is not.
- HR is **not** a risk ratio: it is conditional on survival to `t`, and it is non-collapsible (the marginal HR is not the conditional one, even without confounding).

### Checking proportional hazards

- **Schoenfeld residuals**: at each event, `r_i = x_i - weighted mean of x in R_i`. Under PH, their correlation with time is zero. `cox.zph` in R (Grambsch & Therneau 1994) tests it per variable and globally; Python: `lifelines` `check_assumptions`, scikit-survival has no built-in test.
- **Graphical check**: plot `log(-log(KM))` vs `log(t)` for each group of a categorical covariate; parallel lines mean PH holds. Or plot scaled Schoenfeld residuals with a smoother.
- **What to do when it fails**: stratify by that variable (separate baseline hazards, common coefficients), add a time interaction `beta(t) = beta + theta * g(t)`, use a piecewise/step coefficient, switch to AFT or a flexible parametric model (Royston–Parmar), or use a ML model that does not assume PH.
- Do not just report one HR when the curves cross.

### Extensions that matter in practice

- **Stratification:** `strata(group)` gives each group its own `h0` but a shared `beta`.
- **Time-varying covariates:** `x(t)` must be known at each time, using only the past (no future leakage). In R: `start, stop` data with `tvc`. In Python: lifelines `add_covariate_to_timeline`.
- **Penalized Cox:** elastic net for `p >> n` or collinear features (glmnet, `CoxnetSurvivalAnalysis`, `CoxPHFitter(penalizer=...)`).
- **Robust / cluster SE:** repeated events per subject.
- **Weighted Cox:** inverse probability weights for censoring or sampling.
- **Left truncation:** `start` time in the model; otherwise early survival is biased.

## Parametric and ML models

### Accelerated failure time (AFT)

```
log T = mu + beta'x + sigma W
```

`W` has a fixed distribution: extreme value → Weibull (exponential when `sigma = 1`), normal → log-normal, logistic → log-logistic. Equivalently

```
h(t|x) = h0(t * exp(-beta'x)) * exp(-beta'x)
```

so covariates *stretch* time instead of multiplying the hazard. `exp(beta)` is a factor on the time scale (accelerated if `> 1`, decelerated if `< 1`), not a hazard ratio. For a Weibull with shape `k`, `beta_PH = -k * beta_AFT`: the signs can differ, a classic source of confusion.

Fit by maximum likelihood with censoring:

```
L = product over subjects of f(t_i | x_i)^(delta_i) * S(t_i | x_i)^(1 - delta_i)
```

Parametric models give smooth curves, full likelihood, and extrapolation past follow-up (useful for cost or warranty questions), but the shape assumption is a real risk.

### Discrete-time models

Split each subject's follow-up into intervals (person-period data): one row per interval with `y = 1` if the event happened in that interval, else 0, plus interval dummies and covariates. Fit a logistic regression (or a neural net). This is a genuine survival model, handles ties naturally, allows time-varying covariates, and extends to competing risks with a multinomial model (Singer & Willett 1993; Allison 1982).

### Machine learning

- **Random survival forests** (Ishwaran et al. 2008): split by the log-rank statistic, cumulative hazard (Nelson–Aalen) in each terminal node, average the survival curves over trees; OOB C-index and integrated Brier score.
- **Boosting:** gradient boosting with the Cox partial likelihood as loss, or component-wise likelihood-based boosting. **XGBoost** supports AFT losses (normal, logistic, extreme) with interval censoring (Barnwal et al. 2022).
- **DeepSurv** (Katzman et al. 2018): a neural net `eta_theta(x)` replaces `beta'x` in the Cox partial likelihood. Non-linear and interaction-capable, but still PH.
- **DeepHit** (Lee et al. 2018): discrete-time softmax over time bins, joint log-likelihood plus a ranking loss, handles competing risks, no PH assumption.
- Others: Nnet-survival, Bayesian additive trees / Gaussian processes, transformer models on EHR sequences.

ML helps with non-linearity, interactions and unstructured inputs (images, text, high-dimensional EHR). It needs many events, and calibration is usually worse than a well-specified Cox model. On tabular data with a few dozen features, Cox is still a very strong baseline.

## Competing risks

A competing event precludes the event of interest (death before churn, relapse before transplant).

- **Cause-specific hazard** `lambda_k(t) = lim P(t <= T < t+dt, cause = k | T >= t)/dt`. Fit a Cox model for each cause (treat other causes as censored). This answers **etiology**: who is at higher risk of the cause.
- **Cumulative incidence function (CIF)** `F_k(t) = integral_0^t S(u) lambda_k(u) du` with `S(u) = exp(-sum_k Lambda_k(u))`. This is the absolute risk, what a patient or business cares about.
- `1 - KM` treating the competing event as censoring **overestimates** the CIF. Use the Aalen–Johansen estimator for the CIF.
- **Fine–Gray** subdistribution hazard keeps subjects with competing events in the risk set and models the CIF directly: good for **prediction/prognosis**, but its coefficients are not causal.
- Multi-state models generalise: transitions between states (healthy → ill → dead), Aalen–Johansen probabilities, transition-specific Cox models.

## Evaluation

- **Concordance (C-index):** over comparable pairs (i had an event at `t_i`, j has `t_j > t_i` or is censored after `t_i`), the fraction where the predicted risk is higher for the one who failed first. Harrell's C uses all comparable pairs and depends on the censoring distribution. Uno's C (2011) uses inverse-probability-of-censoring weights `1/G(t_i)^2`, so it is less dependent on how much censoring there happens to be.
- **Time-dependent AUC(t):** `P(risk_i > risk_j | T_i <= t < T_j)`.
- **Brier score at t:** mean squared error of the predicted survival probability against the event indicator, IPCW weighted:
  `BS(t) = mean of w_i(t) * (1{T_i > t} - S(t|x_i))^2`, with weights `1/G(t)` for still-at-risk and `1/G(T_i)` for events before `t`. Integrated Brier score over `[0, tau]` summarises the whole curve (Graf et al. 1999).
- **Calibration:** predicted vs observed (KM) survival in risk groups, calibration slope/intercept. Discrimination and calibration are different questions; a model can rank well and be wrong in absolute terms.
- **Splitting:** split by subject, stratify by event, use time-aware cross-validation. Never split rows of one subject across folds. Report events, follow-up, and the horizon `tau` used.

## Pitfalls that bite

- **Immortal time bias:** classifying subjects by something that happens after time zero (e.g. "treated" includes the time before treatment, during which death is impossible). Fix with a time-varying exposure, a landmark analysis, or a target-trial design.
- **Informative censoring** and dependent competing risks: the standard estimators are biased; use IPCW or sensitivity analyses.
- **Left truncation ignored:** KM looks better than it is at early times.
- **Time zero inconsistency:** time since diagnosis vs time since treatment start; everyone must start at the same clinical time point, with covariates measured before it.
- **Future leakage** in time-varying covariates or feature engineering.
- **Too few events:** the rule of thumb is about 10 events per variable (Peduzzi et al. 1995); Vittinghoff & McCulloch (2007) argue fewer can be OK; regularise when in doubt.
- **Many ties:** Breslow with heavy ties is inaccurate.
- **Competing risk treated as censoring:** wrong absolute risk.
- **Median not reached:** if S never drops below 0.5, report RMST or S(tau), not "median > 24".
- **HR over-interpretation:** it is not a risk ratio, it is conditional, and it is non-collapsible.
- **Reporting only a p-value:** give an effect size, CI, and the number of events.

## Code

```python
import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter

df = pd.DataFrame({"time": [2, 4, 6, 8, 10, 12, 14],
                   "event": [1, 1, 1, 1, 1, 0, 0],
                   "x":     [0, 1, 0, 1, 1, 0, 1]})
km = KaplanMeierFitter().fit(df.time, df.event)
print(km.median_survival_time_, km.survival_function_at_times([8]))
cph = CoxPHFitter(penalizer=0.1).fit(df, "time", "event")
print(cph.summary[["coef", "exp(coef)", "p"]])
cph.check_assumptions(df)   # Schoenfeld residuals + PH test
```

With scikit-survival the same data becomes an array of `(event, time)` structured records, used by `CoxPHSurvivalAnalysis`, `RandomSurvivalForest` and `sksurv.metrics` (`concordance_index_censored`, `integrated_brier_score`, `cumulative_dynamic_auc`).

## Recall

1. Why is dropping censored subjects biased?
2. What happens to the risk set at a censoring time, and what happens to the curve?
3. What does `exp(beta)` mean in a Cox model, and what assumption makes it time-constant?
4. Why is `1 - KM` wrong with competing risks?
5. When would you prefer an AFT model to Cox?

<details><summary>Answers</summary>

1. Censored subjects survived at least to their last contact, so dropping them removes the longer survivors: S is underestimated and h overestimated.
2. The subject leaves the risk set for later times, but the curve does not step: the factor is 1.
3. The hazard ratio for a one-unit increase in x; proportional hazards, h(t|x) = h0(t)exp(beta'x).
4. It treats the competing event as censoring, so it estimates the probability of no event of any kind, not the probability of the cause of interest; it overestimates the CIF. Use Aalen–Johansen or Fine–Gray.
5. When the hazard is not proportional over time, when you want a fully parametric likelihood for extrapolation, or when the time scale interpretation (accelerated/decelerated) fits the question better.

</details>

## Sources

- Kaplan, E. L. & Meier, P. (1958). Nonparametric estimation from incomplete observations. *JASA* 53(282), 457–481.
- Cox, D. R. (1972). Regression models and life-tables. *JRSS B* 34(2), 187–220.
- Greenwood, M. (1926). The errors of sampling of the survivorship tables. *Reports on Public Health and Medical Subjects* 33, Appendix 1. HMSO.
- Efron, B. (1977). The efficiency of Cox's likelihood function for censored data. *JASA* 72(359), 557–565.
- Breslow, N. E. (1974). Covariance analysis of censored survival data. *Biometrics* 30(1), 89–99.
- Andersen, P. K. & Gill, R. D. (1982). Cox's regression model for counting processes: a large sample study. *Annals of Statistics* 10(4), 1100–1120.
- Schoenfeld, D. (1982). Partial residuals for the proportional hazards regression model. *Biometrika* 69(1), 239–241.
- Grambsch, P. M. & Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika* 81(3), 515–526.
- Harrell, F. E. et al. (1982). Evaluating the yield of medical tests. *JAMA* 247(18), 2543–2546.
- Harrell, F. E., Lee, K. L. & Mark, D. B. (1996). Multivariable prognostic models. *Statistics in Medicine* 15(4), 361–387.
- Uno, H. et al. (2011). On the C-statistics for evaluating overall adequacy of risk prediction procedures with censored survival data. *JASA* 106, 1457–1470.
- Graf, E. et al. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine* 18(19), 2529–2545.
- Fine, J. P. & Gray, R. J. (1999). A proportional hazards model for the subdistribution of a competing risk. *JASA* 94(446), 496–509.
- Singer, J. D. & Willett, J. B. (1993). It's about time: using discrete-time survival analysis. *Journal of Educational Statistics* 18(2), 155–195.
- Allison, P. D. (1982). Discrete-time methods for the analysis of event histories. *Sociological Methodology* 13, 61–98.
- Royston, P. & Parmar, M. K. B. (2002). Flexible parametric proportional-hazards and proportional-odds models. *Statistics in Medicine* 21(15), 2175–2197.
- Ishwaran, H. et al. (2008). Random survival forests. *Annals of Applied Statistics* 2(3), 841–860.
- Katzman, J. L. et al. (2018). DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology* 18, 24.
- Lee, C., Zame, W., Yoon, J. & van der Schaar, M. (2018). DeepHit: a deep learning approach to survival analysis with competing risks. *AAAI*.
- Barnwal, A., Cho, H. & Hocking, T. (2022). Survival regression with accelerated failure time model in XGBoost. *JCGS* 31(4); arXiv:2202.00858.
- Suissa, S. (2008). Immortal time bias in pharmacoepidemiology. *American Journal of Epidemiology* 167(4), 492–498.
- Peduzzi, P. et al. (1995). Importance of events per independent variable in proportional hazards regression analysis II. *J Clin Epidemiol* 48(12), 1503–1510.
- Vittinghoff, E. & McCulloch, C. E. (2007). Relaxing the rule of ten events per variable. *American Journal of Epidemiology* 165(6), 710–718.
- Kalbfleisch, J. D. & Prentice, R. L. (2002). *The Statistical Analysis of Failure Time Data* (2nd ed.). Wiley.
- Therneau, T. M. & Grambsch, P. M. (2000). *Modeling Survival Data: Extending the Cox Model*. Springer.
- lifelines: https://lifelines.readthedocs.io
- scikit-survival: https://scikit-survival.readthedocs.io
- statsmodels PHReg: https://www.statsmodels.org/stable/generated/statsmodels.duration.hazard_regression.PHReg.html
- R survival package: https://cran.r-project.org/package=survival
