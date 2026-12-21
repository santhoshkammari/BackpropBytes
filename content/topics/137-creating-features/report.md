# 137 — Creating Features

**Part:** 04 Classical Machine Learning
**Section:** Data Preparation & Feature Engineering
**Status:** done
**Method:** Primary docs and papers (scikit-learn, pandas, Prophet, OpenFE, DFS, a NeurIPS tabular study, credit-risk notes) → formulas and defaults checked → diagrams for the mechanics

## What we are looking at

A model only sees the columns you hand it. Creating features is the step that turns raw fields into columns that make the model's job easier: a ratio instead of two amounts, an hour as a point on a circle, a customer's last 30 days instead of one row, yesterday's sales as a lag. In tabular ML this is where most of the gain lives. This section starts with where that gain comes from, then covers the workhorses (ratios and interactions, polynomials, datetime, cyclical encoding, aggregations, lags, domain constructs) and the leakage each one invites.

---

## Deep reads

### Source 1: scikit-learn user guide — Preprocessing data
**URL:** https://scikit-learn.org/stable/modules/preprocessing.html

- `PolynomialFeatures` expands `[x1, x2]` at degree 2 into `[1, x1, x2, x1², x1x2, x2²]`: every monomial up to the degree, including the bias column.
- `interaction_only=True` keeps only products of distinct features (no squares), `include_bias=False` drops the constant column.
- The guide also documents `SplineTransformer`, a piecewise-polynomial basis that is often a better nonlinear expansion than raw powers, and `KBinsDiscretizer`, which turns a continuous column into bins.
- All of these are transformers: they learn something on `fit` (degree, knots, bin edges) and must be fit on train only.

### Source 2: scikit-learn example — Time-related feature engineering
**URL:** https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html

- Bike-sharing demand depends on strong daily, weekly and yearly cycles; the example compares ways to give a model that time information.
- Strategies include ordinal time features, one-hot encoding, cyclical sin/cos features, splines and periodic splines.
- `SplineTransformer(extrapolation="periodic")` is the periodic variant: the basis wraps at the period instead of exploding outside the training range.
- The lesson generalizes: the raw timestamp is an identifier; the useful features are the components and the cycles inside it.

### Source 3: feature-engine — CyclicalFeatures
**URL:** https://feature-engine.trainindata.com/en/latest/user_guide/creation/CyclicalFeatures.html

- Cyclical encoding represents a periodic variable as `(x, y)` coordinates on a circle, so the lowest value sits right next to the highest.
- The formulas: `var_sin = sin(variable * 2π / max_value)` and `var_cos = cos(variable * 2π / max_value)`.
- Both columns are kept; the original columns are dropped only if `drop_original=True`.
- The idea comes from building-performance simulation, where hour-of-day and month-of-year are circle variables.

### Source 4: pandas — Group by: split-apply-combine
**URL:** https://pandas.pydata.org/docs/user_guide/groupby.html

- Group-by has three steps: split the rows by key, apply a function per group, combine the results.
- Aggregation reduces each group to a few numbers (`sum`, `mean`, `size`, `nunique`).
- Transformation returns a like-indexed object, so a per-group statistic can be joined back to every original row: `df.groupby("user")["amount"].transform("mean")`.
- The docs' own examples are feature-shaped: z-score within a group, fill missing values with the group mean.

### Source 5: pandas — DataFrame.rolling
**URL:** https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html

- `rolling(window)` makes a sliding window; `window` can be an integer count or a time offset such as `"7D"`.
- The window includes the current row by default (`closed="right"`), which is exactly what a forecast must not do.
- `center=True` puts half the window in the future: fine for smoothing a plotted line, leakage for a feature.
- `min_periods` decides how many observations a window needs before it produces a value; `.agg` applies several functions at once.

### Source 6: Taylor & Letham — Forecasting at Scale (Prophet)
**URL:** http://lethalletham.com/ForecastingAtScale.pdf

- Prophet is a decomposable model: `y(t) = g(t) + s(t) + h(t) + ε`, trend plus seasonality plus holidays.
- Seasonality is a Fourier series: `s(t) = Σ (a_n cos(2πnt/P) + b_n sin(2πnt/P))` for `n = 1..N`.
- `N` controls how fast the seasonal shape may change. Defaults are 10 for yearly, 3 for weekly and 4 for daily seasonality.
- More harmonics fit sharper seasonal shapes but overfit sooner; the paper treats `N` as an intuitive knob an analyst can tune.

### Source 7: Zhang et al. — OpenFE: Automated Feature Generation with Expert-level Performance
**URL:** https://proceedings.mlr.press/v202/zhang23ay.html

- Automated feature generation searches combinations and transforms of the input columns, then keeps what helps.
- OpenFE uses feature boosting to estimate a candidate's incremental gain and a two-stage coarse-to-fine pruning pass to control the cost.
- On ten benchmark datasets it beats the baseline generators by a large margin.
- In two Kaggle competitions, its generated features with a simple baseline model beat 99.3% and 99.6% of the teams.
- The paper also gives a theoretical view showing when feature generation is provably beneficial.

### Source 8: Kanter & Veeramachaneni — Deep Feature Synthesis (DFS)
**URL:** https://ieeexplore.ieee.org/abstract/document/7344858

- DFS builds features from multi-table relational data by stacking aggregation and transformation primitives across relationships.
- It is the algorithm behind Featuretools: define entities and relationships, and the engine writes the joins and aggregates.
- In a Kaggle competition it beat 615 of 906 teams, with features generated automatically.
- The deep part is depth: an aggregate of an aggregate of a transform, e.g. mean of last month's count per customer.

### Source 9: A Data-Centric Perspective on Evaluating ML Models for Tabular Data
**URL:** https://proceedings.neurips.cc/paper_files/paper/2024/file/ae00e5ce7142d02e30a8235ede1ec6fc-Paper-Datasets_and_Benchmarks_Track.pdf

- The study compares preprocessing pipelines, hyperparameter optimization (HPO), feature engineering and test-time adaptation on tabular benchmarks.
- After dataset-specific feature engineering, model rankings change considerably and the gaps between models shrink: the features, not the model, carry much of the difference.
- Recent models, tree-based and neural, still benefit significantly from manual feature engineering.
- Its conclusion: feature engineering is the most important factor for top performance.

### Source 10: Feature engineering for credit risk (Risk Hub)
**URL:** https://riskhub.org/credit-risk/course-content/credit-scorecard-models-development-and-validation/exploratory-data-analysis-and-feature-engineering/feature-engineering-for-credit-risk-5168

- Raw credit fields are amounts, limits, payment histories and dates; few are useful as they arrive.
- Ratios give an amount its meaning: utilization = balance / limit, debt-to-income, payment / balance.
- Payment and missed-payment features are counts and recencies, not just flags: how many, how bad, how long ago.
- The page also builds trends, volatility, bureau/search features, cash-flow features and combined features.
- A number alone says little; the comparison (per limit, per income, per month) is the feature.

### Source 11: This repo's long read — Data Cleaning & Feature Engineering
**URL:** content/book/ch03/02-data-cleaning-feature-engineering.md

- Cleaning decides what the model sees; feature engineering decides how it sees it. Both give more gain in tabular ML than the choice of model.
- The pipeline is missing values, outliers, scaling, skew fixes, encoding, then new features: ratios, dates, aggregates, bins.
- The split comes first and every learned transform is fit on train only, which is the guard against leakage.
- The text's framing matches this page: a feature is a modeling decision written as a column.

### Source 12: Kaggle Learn — Feature Engineering
**URL:** https://www.kaggle.com/learn/feature-engineering

- The course sequences the work: what feature engineering is, then mutual information to find features with potential, then creating features with pandas (transforms, group transforms, combining columns).
- Later lessons use clustering as a feature, PCA and target encoding.
- The tooling is the plain DataFrame API from Source 4 and 5, applied to real datasets.

---

## Where the real gains live

Most tabular gains come from the representation, not from a fancier model. The NeurIPS 2024 benchmark makes the point directly: after dataset-specific feature engineering, the ranking of models changes and their differences shrink, and even the newest models still gain from manual features. The OpenFE result is the same message from the competition side: generated features plus a simple model beat more than 99% of Kaggle teams.

Two consequences:

- Spend the effort on features before spending it on model search. A linear model with a good ratio can beat a boosted tree fed the two raw amounts.
- Every feature is a hypothesis made explicit: "default depends on debt relative to income", "sales depend on day of week". Write it as a column, then measure it (mutual information, permutation importance) and drop it if it does not pay.

The process that keeps this honest:

1. Fix the prediction time and unit: one row per what, at what moment, using only information available then.
2. Build features by family (below), keeping the raw columns that are still useful.
3. Validate with a split that matches deployment: random for iid rows, time-based for time-ordered ones, group-based when rows share an entity.
4. Prune. More columns means more overfitting, slower serving and more to maintain.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Raw columns split by type into numeric, datetime and entity-history features, then checked point in time before becoming the feature matrix.">
<defs><marker id="t137a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="20" width="180" height="36" rx="6"/>
<text class="mono" x="240" y="43" text-anchor="middle">raw table</text>
<path class="ln" d="M240,56 V76 H90 V96" marker-end="url(#t137a)"/>
<path class="ln" d="M240,56 V76 H240 V96" marker-end="url(#t137a)"/>
<path class="ln" d="M240,56 V76 H390 V96" marker-end="url(#t137a)"/>
<rect class="bx" x="20" y="96" width="140" height="56" rx="6"/>
<text class="h" x="90" y="118" text-anchor="middle">numeric</text>
<text class="s m" x="90" y="138" text-anchor="middle">ratios, interactions</text>
<rect class="bx" x="170" y="96" width="140" height="56" rx="6"/>
<text class="h" x="240" y="118" text-anchor="middle">datetime</text>
<text class="s m" x="240" y="138" text-anchor="middle">calendar, sin/cos</text>
<rect class="bx" x="320" y="96" width="140" height="56" rx="6"/>
<text class="h" x="390" y="118" text-anchor="middle">entity history</text>
<text class="s m" x="390" y="138" text-anchor="middle">aggregates, lags</text>
<path class="ln" d="M90,152 V176 H240 V196" marker-end="url(#t137a)"/>
<path class="ln" d="M240,152 V196" marker-end="url(#t137a)"/>
<path class="ln" d="M390,152 V176 H240 V196" marker-end="url(#t137a)"/>
<rect class="bxw" x="140" y="196" width="200" height="40" rx="6"/>
<text class="h" x="240" y="214" text-anchor="middle">point-in-time check</text>
<text class="s m" x="240" y="230" text-anchor="middle">only data known at label time</text>
<path class="ln" d="M240,236 V262" marker-end="url(#t137a)"/>
<rect class="bxo" x="150" y="262" width="180" height="34" rx="6"/>
<text class="mono" x="240" y="284" text-anchor="middle">feature matrix X, y</text>
</svg>
<figcaption>One raw table becomes features by type; the point-in-time check is the gate every feature must pass.</figcaption>
</figure>

## Ratios and interactions

A ratio divides out scale. `debt / income` means the same thing for a student and a millionaire, while `debt` alone mostly ranks people by size. Credit scoring runs on this (utilization, DTI, payment-to-balance), and it generalizes: `price / area`, `clicks / views`, `distance / time`, `revenue / employees`. Ratios are often more stationary than their parts and survive across populations where raw amounts do not.

Two cautions:

- **Small denominators.** `clicks / views` with 2 views is noise wearing a percentage. Floor the denominator (`denom.clip(lower=1)`) or smooth toward a prior: `(clicks + m·prior) / (views + m)`. The same "shrink small counts" idea as target encoding.
- **Leakage in the denominator.** A ratio is only as safe as both of its inputs at prediction time.

An interaction is a product (or any combination) of two columns, and it says "the effect of one depends on the other": `is_weekend × is_holiday`, `price × discount`, `tenure × plan`. Trees discover some interactions by splitting, but they need the data and the depth to do it; a linear model given the product gets it for free. The Friedman H-statistic measures how much of a model's prediction is explained by interaction between two features, which is how you decide whether to add one.

```python
df["utilization"] = df["balance"] / df["limit"].clip(lower=1)
df["price_x_rooms"] = df["price"] * df["rooms"]
```

The cost of both families: they multiply the noise of their parents and they correlate with both parents, so a linear model can become unstable (regularize, or drop the parents). A ratio of two noisy measurements is usually noisier than either.

## Polynomial features

A polynomial expansion gives a linear model curved and interacting terms:

```
[x1, x2]  --degree 2-->  [1, x1, x2, x1², x1x2, x2²]
```

The count is the number of monomials of degree at most d in n variables:

```
C(n + d, d)          with the bias column
C(n + d, d) - 1      without it
```

That is a small formula with a big tail:

| inputs n | degree d | columns (with bias) |
|---|---|---|
| 10 | 2 | 66 |
| 20 | 3 | 1,771 |
| 20 | 5 | 53,130 |
| 50 | 4 | 316,251 |

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="With 20 input columns, the number of polynomial terms grows from 21 at degree 1 to 53,130 at degree 5; the bars are on a log scale.">
<text class="h" x="20" y="24">n = 20 inputs, degree d</text>
<text class="s m" x="20" y="44">terms = C(n + d, d), bars on a log scale</text>
<text class="s mono" x="20" y="79">d=1</text>
<rect class="bxa" x="90" y="64" width="84" height="20"/>
<text class="s mono" x="182" y="79">21</text>
<text class="s mono" x="20" y="119">d=2</text>
<rect class="bxa" x="90" y="104" width="150" height="20"/>
<text class="s mono" x="248" y="119">231</text>
<text class="s mono" x="20" y="159">d=3</text>
<rect class="bxa" x="90" y="144" width="206" height="20"/>
<text class="s mono" x="304" y="159">1,771</text>
<text class="s mono" x="20" y="199">d=4</text>
<rect class="bxa" x="90" y="184" width="256" height="20"/>
<text class="s mono" x="354" y="199">10,626</text>
<text class="s mono" x="20" y="239">d=5</text>
<rect class="bxa" x="90" y="224" width="300" height="20"/>
<text class="s mono" x="398" y="239">53,130</text>
</svg>
<figcaption>Each extra degree multiplies the columns; at n=50 and degree 4 there would be 316,251.</figcaption>
</figure>

Why they help: a polynomial is a Taylor approximation, so a smooth nonlinear response can be captured by a linear model on the expanded basis. Why they hurt:

- **Collinearity and scale.** `x` and `x²` are correlated, and `x²` is on a different scale. Standardize after expanding and regularize (ridge) or use a spline basis instead.
- **Extrapolation.** A fitted polynomial explodes outside the observed range; trees do not.
- **Noise amplification.** High-degree terms fit noise; degree above 3 is rarely worth it in tabular work.

Alternatives in the same spirit: `SplineTransformer` (piecewise polynomials, stable, periodic option for cycles), bins (`KBinsDiscretizer`), and letting a GBDT find the shape. For a purely interaction term, `PolynomialFeatures(interaction_only=True)` gives products of distinct columns without the powers.

## Datetime decomposition

A timestamp is a compound object, and one column can become twenty:

- **Calendar (repeats):** year, month, day, weekday, hour, minute, week-of-year, quarter, day-of-year, is_weekend, is_holiday, is_month_end.
- **Elapsed (grows):** days since signup, days since last order, time since last ticket, account age, time between two events, days to the next renewal.
- **Derived:** is_business_hours, part-of-day bucket (night/morning/evening), fiscal quarter.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="One timestamp 2026-12-21 14:35 splits into calendar fields (year, month, day, weekday, hour, minute, day of year, weekend flag) and elapsed fields (days since signup, days since last order, days since last ticket).">
<rect class="bxa" x="140" y="16" width="200" height="34" rx="6"/>
<text class="mono" x="240" y="38" text-anchor="middle">2026-12-21 14:35</text>
<path class="ln" d="M240,50 V66"/>
<path class="ln" d="M68,66 H412"/>
<path class="ln" d="M68,66 V86"/>
<path class="ln" d="M184,66 V86"/>
<path class="ln" d="M296,66 V86"/>
<path class="ln" d="M412,66 V86"/>
<rect class="bx" x="20" y="86" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="105" text-anchor="middle">year 2026</text>
<rect class="bx" x="136" y="86" width="96" height="28" rx="4"/>
<text class="s mono" x="184" y="105" text-anchor="middle">month 12</text>
<rect class="bx" x="248" y="86" width="96" height="28" rx="4"/>
<text class="s mono" x="296" y="105" text-anchor="middle">day 21</text>
<rect class="bx" x="364" y="86" width="96" height="28" rx="4"/>
<text class="s mono" x="412" y="105" text-anchor="middle">weekday Mon</text>
<rect class="bx" x="20" y="126" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="145" text-anchor="middle">hour 14</text>
<rect class="bx" x="136" y="126" width="96" height="28" rx="4"/>
<text class="s mono" x="184" y="145" text-anchor="middle">minute 35</text>
<rect class="bx" x="248" y="126" width="96" height="28" rx="4"/>
<text class="s mono" x="296" y="145" text-anchor="middle">day 355/365</text>
<rect class="bx" x="364" y="126" width="96" height="28" rx="4"/>
<text class="s mono" x="412" y="145" text-anchor="middle">weekend no</text>
<text class="s m" x="20" y="184">elapsed, against a reference date</text>
<rect class="bxo" x="20" y="200" width="136" height="28" rx="4"/>
<text class="s mono" x="88" y="219" text-anchor="middle">days since signup</text>
<rect class="bxo" x="172" y="200" width="136" height="28" rx="4"/>
<text class="s mono" x="240" y="219" text-anchor="middle">days since order</text>
<rect class="bxo" x="324" y="200" width="136" height="28" rx="4"/>
<text class="s mono" x="392" y="219" text-anchor="middle">days since ticket</text>
<text class="s m" x="20" y="254">calendar fields repeat; elapsed fields grow with time.</text>
</svg>
<figcaption>One timestamp, two kinds of features: calendar parts that repeat, and elapsed durations that grow.</figcaption>
</figure>

Rules that save trouble:

- **Keep the cycle, drop the label.** A raw `year` lets a tree carve arbitrary ranges; `days since start` is a clean trend. Weekday as an integer is an order the model may believe; treat it as a category or a cycle.
- **One timezone.** Convert once (usually to the business's timezone), then derive. DST days are 23 or 25 hours long, so "hour of day" and "elapsed hours" are different features.
- **Business time.** Holidays, weekends, month ends and fiscal calendars matter in demand, finance and operations; a boolean `is_holiday` often beats the raw date.
- **Never derive from the future.** `days to next renewal` is only legal if the renewal date is known at prediction time.

## Cyclical encoding with trigonometry

Hour 23 and hour 0 are one hour apart, but as numbers they are 23 apart. Month 12 and month 1 have the same problem. One-hot fixes the false distance but loses the smooth neighbourhood and adds a column per level. The trigonometric encoding keeps both: map the value onto a circle.

```
θ = 2π · x / P
x_sin = sin(θ)      x_cos = cos(θ)
```

where `P` is the period (24 for hours, 12 for months, 7 for weekdays).

Why both columns: `sin` alone maps hour 3 and hour 21 to the same value, so a single column folds the circle in half. The pair `(sin, cos)` identifies the point, and `sin² + cos² = 1` keeps it on the unit circle. The pair is redundant by one dimension, which is fine: models handle correlated features better than they handle a broken geometry.

The distance between two encoded values is the chord:

```
chord = 2 · sin(Δθ / 2)
```

For hour 23 and hour 0, `Δθ = 15°`, so the chord is `2 sin 7.5° = 0.26`, not 23. That is the whole point: the encoding makes neighbours close.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Hour on a number line puts 0 and 23 far apart. On a circle, 0 and 23 are neighbours; the table shows sin and cos per hour and the chord distance 0.26.">
<text class="h" x="20" y="24">Raw hour is a line</text>
<path class="ln" d="M40,52 H440"/>
<path class="ln" d="M40,44 V60"/>
<path class="ln" d="M240,44 V60"/>
<path class="ln" d="M440,44 V60"/>
<text class="s mono" x="40" y="78" text-anchor="middle">0</text>
<text class="s mono" x="240" y="78" text-anchor="middle">12</text>
<text class="s mono" x="440" y="78" text-anchor="middle">23</text>
<text class="s m" x="240" y="100" text-anchor="middle">0 and 23 look 23 steps apart</text>
<text class="h" x="20" y="132">Encoded hour is a circle</text>
<circle class="ln" cx="150" cy="210" r="60"/>
<circle class="fa" cx="210" cy="210" r="4"/>
<circle class="fa" cx="150" cy="150" r="4"/>
<circle class="fa" cx="90" cy="210" r="4"/>
<circle class="fa" cx="150" cy="270" r="4"/>
<circle class="fa" cx="207.96" cy="225.53" r="4"/>
<path class="la" d="M210,210 L207.96,225.53"/>
<text class="s mono" x="220" y="206">0</text>
<text class="s mono" x="150" y="142" text-anchor="middle">6</text>
<text class="s mono" x="78" y="206">12</text>
<text class="s mono" x="150" y="290" text-anchor="middle">18</text>
<text class="s mono ac" x="216" y="246">23</text>
<text class="s mono" x="250" y="170">hour   sin    cos</text>
<text class="s mono" x="250" y="192">0      0.00   1.00</text>
<text class="s mono" x="250" y="214">6      1.00   0.00</text>
<text class="s mono" x="250" y="236">12     0.00  -1.00</text>
<text class="s mono" x="250" y="258">18    -1.00   0.00</text>
<text class="s mono" x="250" y="280">23    -0.26   0.97</text>
<text class="s m" x="250" y="304">0h to 23h: chord 0.26</text>
</svg>
<figcaption>Same hour, two geometries: on the line 0 and 23 are far, on the circle they touch. The sin/cos pair is the coordinate of that circle.</figcaption>
</figure>

When one harmonic is not enough (a seasonal shape with sharp peaks), add more: the general form is a Fourier series with `N` harmonics, exactly what Prophet does. For smooth periodic curves, a periodic spline is the other standard choice. Do not apply the trick to non-periodic variables, and keep the raw value around if the model or a human needs to read it back.

## Aggregation features

An aggregation summarizes an entity's history into a row-level column: for each user, store, device or card, compute count, sum, mean, min, max, std, median, nunique, first, last, then attach it to every row of that entity.

```python
g = df.groupby("user_id")["amount"]
df["user_n"] = g.transform("count")
df["user_mean"] = g.transform("mean")
df["amount_vs_user"] = df["amount"] - df["user_mean"]
```

`transform` returns a like-indexed series, so the join back is implicit. Aggregates are strongest when combined:

- **Deviation:** `amount / user_mean`, `amount - user_mean`, z-score within group: "is this row unusual for this entity?"
- **Rank:** `rank(pct=True)` within group: where the row sits in the history.
- **Recency:** days since the group's last event.
- **Time windows:** last 7/30/90 days instead of all time; a customer's lifetime mean hides a recent collapse. Feature stores define these once and reuse them.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three event rows for users u1 and u2 are grouped by user into count and mean, then joined back to every row.">
<text class="h" x="20" y="24">events</text>
<text class="s m" x="20" y="46">user   amount</text>
<rect class="bx" x="20" y="56" width="100" height="26"/>
<text class="s mono" x="70" y="74" text-anchor="middle">u1   40</text>
<rect class="bx" x="20" y="86" width="100" height="26"/>
<text class="s mono" x="70" y="104" text-anchor="middle">u1   60</text>
<rect class="bx" x="20" y="116" width="100" height="26"/>
<text class="s mono" x="70" y="134" text-anchor="middle">u2   10</text>
<path class="la" d="M128,100 H166" marker-end="url(#t137c)"/>
<defs><marker id="t137c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="176" y="24">group by user</text>
<rect class="bxa" x="176" y="56" width="128" height="56" rx="4"/>
<text class="s mono" x="186" y="78">u1  n=2</text>
<text class="s mono" x="186" y="100">    mean=50</text>
<rect class="bxa" x="176" y="120" width="128" height="26" rx="4"/>
<text class="s mono" x="186" y="138">u2  n=1 mean=10</text>
<path class="la" d="M312,100 H350" marker-end="url(#t137c)"/>
<text class="h" x="362" y="24">joined back</text>
<rect class="bxo" x="362" y="56" width="100" height="26"/>
<text class="s mono" x="412" y="74" text-anchor="middle">u1  n=2</text>
<rect class="bxo" x="362" y="86" width="100" height="26"/>
<text class="s mono" x="412" y="104" text-anchor="middle">u1  n=2</text>
<rect class="bxo" x="362" y="116" width="100" height="26"/>
<text class="s mono" x="412" y="134" text-anchor="middle">u2  n=1</text>
<text class="s m" x="20" y="180">The group summary is computed once and copied to every row.</text>
<text class="s m" x="20" y="202">Leakage: rows from the test set or the future must not</text>
<text class="s m" x="20" y="224">enter the summary. Compute it as of each row's time.</text>
</svg>
<figcaption>Split by entity, summarize, join back: one group statistic becomes a column on every row.</figcaption>
</figure>

Leakage is the main danger:

- **Test rows in the aggregate.** Computing `user_mean` on the full table before splitting puts test information into train features. Compute on train (or per fold), and give unseen groups a global fallback.
- **The future in the aggregate.** An all-time mean at row `t` includes events after `t`. Use trailing windows and as-of joins; this is exactly what feature stores mean by point-in-time correctness.
- **Target aggregates.** `mean(y)` per group is target encoding: it must be out-of-fold and smoothed, never computed with the row's own label.
- **Small groups.** A mean over 2 rows is noise. Smooth toward the global mean or add the count as a confidence feature.

## Lag features

For time-ordered data, the past is the feature: `y[t-1]`, `y[t-7]`, the rolling mean of the last 30 days, the expanding mean, an EWMA, the difference `y[t] - y[t-7]`, the percent change, and lags of exogenous columns (price yesterday, promo last week).

Choosing lags:

- Look at ACF and PACF: the ACF shows correlation with each lag, the PACF the part not explained by shorter lags. Peaks suggest which lags to include.
- Seasonal lags (7, 30, 365) usually matter more than lag 1 alone.
- Add the rolling statistics (mean, std, min, max) over 7/30/90 days, and the diff between short and long means: "recent level vs baseline".

The rule all of these share: a feature for row `t` may only use values from before `t`.

```python
# safe: shift first, then roll
s = df.groupby("store")["sales"]
df["sales_lag1"] = s.shift(1)
df["sales_ma7"] = s.transform(lambda x: x.shift(1).rolling(7).mean())
```

Two silent bugs:

- `rolling(7)` includes the current row. If the current row's target is inside the window, the model reads the answer. `shift(1)` before `rolling` fixes it, and `center=True` makes it worse.
- `groupby` then `shift` per group: without the group, one store's last value leaks into another store's first row.

Also match the forecast horizon: for a 7-day-ahead prediction, every feature must be at least 7 days old (or be genuinely known ahead, like a calendar or a booked promo). Validate with a time-based split, never a random one.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Eight time rows. Predicting t5 with rolling(3) includes t5 itself, a leak. Shifting first makes the window cover t2 to t4, which is safe.">
<text class="h" x="20" y="24">rolling(3) ending at the label row</text>
<text class="s mono" x="64" y="70" text-anchor="middle">t1</text>
<text class="s mono" x="112" y="70" text-anchor="middle">t2</text>
<text class="s mono" x="160" y="70" text-anchor="middle">t3</text>
<text class="s mono" x="208" y="70" text-anchor="middle">t4</text>
<text class="s mono" x="256" y="70" text-anchor="middle">t5</text>
<text class="s mono" x="304" y="70" text-anchor="middle">t6</text>
<text class="s mono" x="352" y="70" text-anchor="middle">t7</text>
<text class="s mono" x="400" y="70" text-anchor="middle">t8</text>
<rect class="bx" x="44" y="78" width="40" height="30"/>
<rect class="bx" x="92" y="78" width="40" height="30"/>
<rect class="bxw" x="140" y="78" width="40" height="30"/>
<rect class="bxw" x="188" y="78" width="40" height="30"/>
<rect class="bxw" x="236" y="78" width="40" height="30"/>
<rect class="bx" x="284" y="78" width="40" height="30"/>
<rect class="bx" x="332" y="78" width="40" height="30"/>
<rect class="bx" x="380" y="78" width="40" height="30"/>
<text class="s mono" x="256" y="98" text-anchor="middle">y</text>
<text class="s wa" x="20" y="128">window uses the label row itself</text>
<text class="h" x="20" y="158">shift(1) then rolling(3)</text>
<text class="s mono" x="64" y="192" text-anchor="middle">t1</text>
<text class="s mono" x="112" y="192" text-anchor="middle">t2</text>
<text class="s mono" x="160" y="192" text-anchor="middle">t3</text>
<text class="s mono" x="208" y="192" text-anchor="middle">t4</text>
<text class="s mono" x="256" y="192" text-anchor="middle">t5</text>
<text class="s mono" x="304" y="192" text-anchor="middle">t6</text>
<text class="s mono" x="352" y="192" text-anchor="middle">t7</text>
<text class="s mono" x="400" y="192" text-anchor="middle">t8</text>
<rect class="bx" x="44" y="200" width="40" height="30"/>
<rect class="bxo" x="92" y="200" width="40" height="30"/>
<rect class="bxo" x="140" y="200" width="40" height="30"/>
<rect class="bxo" x="188" y="200" width="40" height="30"/>
<rect class="bx" x="236" y="200" width="40" height="30"/>
<rect class="bx" x="284" y="200" width="40" height="30"/>
<rect class="bx" x="332" y="200" width="40" height="30"/>
<rect class="bx" x="380" y="200" width="40" height="30"/>
<text class="s mono" x="256" y="220" text-anchor="middle">y</text>
</svg>
<figcaption>Same window size, one row of difference: shifting first keeps the label row out of its own features.</figcaption>
</figure>

## Domain-specific features

The generic families above get you most of the way; the last jump comes from knowing what the numbers mean. Every domain has invariants and comparisons that a model would need many rows to discover, and writing them down is cheap.

| Domain | Features that carry signal |
|---|---|
| Credit risk | utilization = balance/limit, debt-to-income, missed payments and recency, balance trend and volatility |
| Churn / SaaS | days since last login, sessions per week, tenure, support tickets, usage trend, plan changes |
| Real estate | price per square foot, age at sale, total rooms, distance to center, school rating |
| Retail | RFM (recency, frequency, monetary), basket size, days since purchase, return rate |
| Sensors | RMS, peak frequency from the FFT, band energies, zero-crossing rate |
| Geospatial | haversine distance, bearing, distance to nearest X, cluster id |
| Text | length, word count, punctuation counts, readability, sentiment score, out-of-vocabulary rate |

Two principles behind the table:

- **Normalize by the natural unit.** Per square foot, per employee, per month, per session. The unit is domain knowledge, and it is what makes the number comparable across rows.
- **Encode the mechanism, not just the correlation.** "Days since last payment" is meaningful because payments are what customers do; a random combination that happens to correlate will not survive next quarter.

Domain features are also where automated generation (DFS, OpenFE) helps least and hurts least: the search can rediscover ratios, but it cannot know that a return is a reversal or that a renewal is annual. Give it the primitives and let it stack them.

## Validate and prune

Every feature is a bet; settle it with evidence:

- **Potential:** mutual information between the feature and the target, before fitting anything.
- **Marginal value:** permutation importance on a held-out set, or the drop in score when the feature is removed. Breiman's permutation importance measures exactly that: shuffle one column, see how much the metric falls.
- **Stability:** does the importance hold across folds and across time? A feature that is top-1 in one fold and noise in the rest is a coincidence.
- **Drift:** compare the feature distribution train vs test (and this month vs last). A feature that shifts under you is a silent accuracy loss.

The leakage checklist, one more time, because it is the failure that looks like success:

1. Would this value exist at prediction time? (Availability)
2. Was it computed only from rows before the label time? (Point-in-time)
3. Was any statistic fit on data outside train? (Full-table aggregates, target means)
4. Does the rolling window include the current row? (Shift first)
5. Is the validation split the same shape as deployment? (Time, group, iid)

## Gotchas

- Fit every learned transform on train only, inside a pipeline: scalers, polynomial degrees, spline knots, bin edges, target encoders, aggregates.
- `rolling` includes the current row, and `center=True` looks into the future. `shift(1)` first.
- Group aggregates computed on the full dataset leak test rows and the future. Compute per split or per fold, as of each row's timestamp.
- Target-based aggregates are target encoding: out-of-fold and smoothed, or they are the answer.
- Ratios with tiny denominators are noise; floor or smooth the denominator.
- Polynomials without scaling and regularization are numerically fragile and overfit fast; count the columns before you expand.
- Datetime: one timezone, DST-aware elapsed time, no features derived from future events.
- Cyclical encoding only for genuinely periodic variables, and keep both sin and cos.
- Lag features must respect the forecast horizon and the group boundary.
- More features is not better: prune with importance and stability, and keep serving cost in mind.

## Sources

- sklearn preprocessing: https://scikit-learn.org/stable/modules/preprocessing.html
- sklearn PolynomialFeatures: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html
- sklearn time-related feature engineering: https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html
- feature-engine CyclicalFeatures: https://feature-engine.trainindata.com/en/latest/user_guide/creation/CyclicalFeatures.html
- feature-engine WindowFeatures: https://feature-engine.trainindata.com/en/latest/user_guide/timeseries/forecasting/WindowFeatures.html
- pandas groupby: https://pandas.pydata.org/docs/user_guide/groupby.html
- pandas rolling: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html
- Prophet, Forecasting at Scale: http://lethalletham.com/ForecastingAtScale.pdf
- OpenFE: https://proceedings.mlr.press/v202/zhang23ay.html
- Deep Feature Synthesis: https://ieeexplore.ieee.org/abstract/document/7344858
- Data-Centric Tabular Evaluation (NeurIPS 2024): https://proceedings.neurips.cc/paper_files/paper/2024/file/ae00e5ce7142d02e30a8235ede1ec6fc-Paper-Datasets_and_Benchmarks_Track.pdf
- Credit-risk feature engineering: https://riskhub.org/credit-risk/course-content/credit-scorecard-models-development-and-validation/exploratory-data-analysis-and-feature-engineering/feature-engineering-for-credit-risk-5168
- Kaggle feature engineering course: https://www.kaggle.com/learn/feature-engineering
- Feature Engineering for Machine Learning (Zheng & Casari): https://www.oreilly.com/library/view/feature-engineering-for/9781491953235
- Interaction effects (Friedman H-statistic): https://feat.engineering/07-Detecting_Interaction_Effects.html
