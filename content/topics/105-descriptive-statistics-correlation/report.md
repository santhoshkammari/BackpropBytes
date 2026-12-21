# 105 — Descriptive Statistics & Correlation

**Part:** 03 Mathematical Foundations · Statistical Inference & Experimentation
**Status:** done
**Method:** primary sources → one section per idea → every number checked in code

## What we are looking at

Before any test, model or dashboard, you compress a dataset into a few numbers. This topic is that compression:
where the data sits (central tendency), how far it spreads (variance, SD, IQR, range), its shape (skewness,
kurtosis), where a value ranks (percentiles), which summaries survive bad points (robust statistics),
how to put different features on one scale (z-scores), how two variables move together (covariance,
correlation), and how to get uncertainty for all of it by resampling your own data (bootstrap, jackknife,
permutation, cross-validation).

The running example is a latency sample, in milliseconds:

```text
x = [12, 15, 11, 14, 13, 16, 12, 210]        n = 8
mean 37.875   median 13.5   SD 69.57   Q1 12   Q3 15.25   MAD 1.5
skewness 2.27   excess kurtosis 3.14
```

One slow request (210 ms) makes the mean three times the median. Every section below returns to that
one number and asks a different question about it.

---

## 1. Descriptive statistics and resampling

Descriptive statistics are **estimators of features of a distribution**, computed on a sample. The
population has a mean μ, a variance σ², a median m; the sample gives x̄, s², and so on. Two kinds:

- **Summaries of one variable** (location, scale, shape) and **summaries of a pair** (covariance, correlation).
- **Pictures**: histogram, box plot, scatter plot, ECDF. The picture is not decoration; Anscombe's quartet
  (section 8) shows four datasets with identical summaries and completely different pictures.

The second half of the name, **resampling**, is the modern way to attach uncertainty without a formula.
You have one sample; the population is unknown. If the sample is a stand-in for the population, drawing
new samples *from the sample* (with replacement) approximates drawing from the population. That single
idea gives the bootstrap, the jackknife, permutation tests and cross-validation (section 9).

Why it matters for ML: every metric you report (mean latency, p95 latency, loss variance across seeds,
accuracy ± CI) is one of these summaries, and the choice of summary is a modelling choice. The mean
minimizes squared error; the median minimizes absolute error (section 2). Reporting the mean of a
heavy-tailed latency distribution is reporting the wrong loss.

---

## 2. Central tendency: mean, median, mode ⭐

The **arithmetic mean** is

```text
x̄ = (1/n) Σ xᵢ
```

It is the constant c that minimizes the sum of squared deviations Σ(xᵢ − c)². Set the derivative to zero:
−2Σ(xᵢ − c) = 0 → c = x̄. That least-squares property is why the mean is what MSE training minimizes,
why the residual mean is zero in a regression with an intercept, and why one huge value moves it.

The **median** is the middle value in sorted order (for even n, the average of the two middle values).
It minimizes the sum of **absolute** deviations Σ|xᵢ − c|: the derivative is a count of points left minus
right of c, which is zero where half lie on each side (Wikipedia, Median; NIST 1.3.5.6). It ignores
how far the extremes are, only which side they are on.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Five points 1, 2, 4, 8 and 16 on a number line. The median line sits at 4, the mean line at 6.2, to the right of the median, because the value 16 is far to the right.">
<text class="h" x="20" y="24">mean vs median on 1, 2, 4, 8, 16</text>
<path class="ln" d="M40,120 L450,120"/>
<circle class="fa" cx="64.1" cy="120.0" r="5"/>
<text class="mono" x="64.1" y="108" text-anchor="middle">1</text>
<circle class="fa" cx="88.2" cy="120.0" r="5"/>
<text class="mono" x="88.2" y="108" text-anchor="middle">2</text>
<circle class="fa" cx="136.5" cy="120.0" r="5"/>
<text class="mono" x="136.5" y="108" text-anchor="middle">4</text>
<circle class="fa" cx="232.9" cy="120.0" r="5"/>
<text class="mono" x="232.9" y="108" text-anchor="middle">8</text>
<circle class="fa" cx="425.9" cy="120.0" r="5"/>
<text class="mono" x="425.9" y="108" text-anchor="middle">16</text>
<path class="lo dash" d="M136.47058823529412,45 L136.47058823529412,160"/>
<path class="la" d="M189.52941176470588,45 L189.52941176470588,160"/>
<text class="ok" x="136.5" y="180" text-anchor="end">median 4</text>
<text class="ac" x="189.5" y="180" text-anchor="start">mean 6.2</text>
<text class="m" x="20" y="200">the middle value is 4; the lone 16 pulls the mean right</text>
</svg>
<figcaption>Same five numbers, two centres: the median 4 ignores how far 16 is, the mean 6.2 does not.</figcaption>
</figure>

The **mode** is the most frequent value. It is the only location summary that works on categories
(the mode of {cat, dog, dog} is dog), it may not exist or not be unique, and for continuous data it is
usually read off a histogram or kernel density, so the bin width decides the answer. Report it for
discrete/categorical data, not for raw floats.

Variants that matter in practice:

- **Trimmed mean**: drop the k smallest and k largest, average the rest. 10% trimming keeps ~96% of the
  mean's efficiency at the normal distribution while gaining resistance to outliers.
- **Geometric mean** (ⁿ√∏xᵢ): the right average for multiplicative quantities (growth factors, ratios).
  Over returns 1.5 and 0.5, the geometric mean is √0.75 ≈ 0.87, while the arithmetic mean is 1.0.
- **Harmonic mean** (n / Σ1/xᵢ): the right average for rates. Averaging 60 km/h and 40 km/h over equal
  distances gives 2/(1/60 + 1/40) = 48 km/h. F1 = harmonic mean of precision and recall.

The trade-off is always the same: the mean uses every value and is efficient when the data is clean
(at the normal distribution the median has efficiency 2/π ≈ 64% of the mean for estimating the centre);
the median is resistant but throws away distance information. Which one is "the centre" depends on the
loss you care about:

<figure class="dg">
<svg viewBox="0 0 480 288" role="img" aria-label="Top: absolute loss against a centre c, a piecewise linear curve lowest at c = 4. Bottom: squared loss, a parabola lowest at c = 6.2. The median minimises absolute loss, the mean minimises squared loss.">
<text class="h" x="20" y="22">same data, two centres, two losses</text>
<text class="s" x="45" y="44">absolute loss  Σ|x − c|</text>
<path class="gr" d="M40,120 L460,120"/>
<polyline class="lo" points="45.0,69.6 56.9,81.0 68.8,92.5 80.7,99.4 92.6,106.2 104.6,108.5 116.5,110.8 128.4,113.1 140.3,115.4 152.2,113.1 164.1,110.8 176.0,108.5 187.9,106.2 199.9,104.0 211.8,101.7 223.7,99.4 235.6,97.1 247.5,90.2 259.4,83.3 271.3,76.5 283.2,69.6 295.1,62.7 307.1,55.8 319.0,49.0 330.9,42.1 342.8,35.2 354.7,28.3 366.6,21.5 378.5,14.6 390.4,7.7 402.4,0.8 414.3,-6.0 426.2,-12.9 438.1,-24.4 450.0,-35.8"/>
<path class="lo dash" d="M140.29411764705884,40 L140.29411764705884,126"/>
<circle class="fo" cx="140.3" cy="115.4" r="4"/>
<text class="ok" x="140.29411764705884" y="142" text-anchor="middle">c = 4 (median)</text>
<text class="s" x="45" y="176">squared loss  Σ(x − c)²</text>
<path class="gr" d="M40,252 L460,252"/>
<polyline class="la" points="45.0,227.3 56.9,229.5 68.8,231.4 80.7,233.2 92.6,234.8 104.6,236.3 116.5,237.5 128.4,238.6 140.3,239.5 152.2,240.2 164.1,240.7 176.0,241.1 187.9,241.2 199.9,241.2 211.8,241.0 223.7,240.6 235.6,240.1 247.5,239.3 259.4,238.4 271.3,237.3 283.2,236.0 295.1,234.5 307.1,232.9 319.0,231.1 330.9,229.1 342.8,226.9 354.7,224.5 366.6,221.9 378.5,219.2 390.4,216.3 402.4,213.2 414.3,209.9 426.2,206.5 438.1,202.8 450.0,199.0"/>
<path class="la dash" d="M192.7058823529412,172 L192.7058823529412,258"/>
<circle class="fa" cx="192.7" cy="241.2" r="4"/>
<text class="ac" x="192.7058823529412" y="274" text-anchor="middle">c = 6.2 (mean)</text>
</svg>
<figcaption>The mean is the point closest in squares, the median the point closest in absolute distance: the loss decides the centre.</figcaption>
</figure>

---

## 3. Spread: variance, standard deviation, IQR, range ⭐

Location alone is half a summary. The **sample variance** is

```text
s² = Σ(xᵢ − x̄)² / (n − 1)          σ² = E[(X − μ)²] = E[X²] − μ²
```

The n − 1 (Bessel's correction) makes s² unbiased: the deviations are measured from x̄, which is itself
fitted to the data, so they are systematically too small; dividing by n − 1 instead of n fixes the
expectation. The **standard deviation** s = √s² is in the same units as the data, the variance is in
squared units, which is why we compare variances but report SDs.

A gotcha that bites on real code: `np.std(x)` defaults to `ddof=0` (divide by n), `pandas.Series.std()`
defaults to `ddof=1` (divide by n − 1). For n = 8 the two differ by a factor √(8/7) ≈ 1.07; for n = 10⁶ it
is invisible. Same function name, different number.

Other scales:

- **Range** = max − min. In the same units, the most fragile summary there is: one point decides it.
- **IQR** = Q3 − Q1, the width of the middle 50%. Ignores the tails entirely.
- **MAD** = median(|xᵢ − median|), the median's own spread.
- **CV** = s / x̄, unitless, useful to compare variability across scales, meaningless when x̄ is near zero.

The **standard error** is a different animal: SE = s/√n is the standard deviation of the *mean*, not of
the data. It shrinks with sample size; s does not.

The one-outlier experiment makes the differences concrete. Start with [10, 11, 12, 13, 14] and replace
14 by 1000:

```text
            base      with 1000    ratio
mean        12        209.2        ×17.4
SD (n−1)    1.58      442.1        ×280
range       4         990          ×248
median      12        12           ×1
IQR         2         2            ×1
MAD         1         1            ×1
```

The mean moves by 17×, the SD by 280×, and the median, IQR and MAD do not move at all. Variance is a
squared loss, so it weights large deviations quadratically: a point 1000 away contributes 10⁶.

In ML: variance appears in initialization (Xavier/He keep activation variance constant across layers),
in BatchNorm (normalize by batch variance), in the bias-variance decomposition
E[(ŷ − y)²] = bias² + variance + noise, in gradient-noise estimates, and in every error bar over seeds.
The IQR and MAD appear in outlier filtering, learning-rate clipping, and benchmark reporting when the
metric is heavy-tailed.

---

## 4. Skewness and kurtosis ⭐

Skewness measures asymmetry, kurtosis measures tail weight (NIST 1.3.5.11).

```text
g1 = m3 / m2^(3/2),  mₖ = (1/n) Σ(xᵢ − x̄)ᵏ      (moment skewness)
g2 = m4 / m2² − 3                               (excess kurtosis)
```

With m₂ = s², g1 is the average cubed z-score: positive for a right tail (a few large values), negative
for a left tail, zero for a symmetric distribution. The exponential distribution has skewness exactly 2.
For n points, the moment skewness is bounded by |g1| ≤ (n − 2)/√(n − 1); the latency sample reaches
2.27 against a bound of 2.268 for n = 8, i.e. one outlier in eight values is nearly maximal skew.

Kurtosis: the normal distribution has m4/m2² = 3, so "excess" subtracts 3 and the normal is 0. Heavy
tails give positive excess (Laplace 3, exponential 6, Student-t 6/(ν − 4) for ν > 4); light tails give
negative (uniform 1.8 − 3 = −1.2, the minimum possible). It is not "peakedness": it is the fourth moment,
dominated by rare far points.

Two conventions that produce different numbers, both in SciPy: `bias=True` (the g formulas above) vs
`bias=False` (sample-adjusted versions), and `fisher=True` (excess) vs `fisher=False` (raw). pandas
`.skew()` uses the adjusted version, `.kurt()` returns excess. A reported kurtosis of 3 could mean
"normal, raw" or "very heavy tail, excess"; always say which.

In ML: loss distributions and gradient noise are heavy-tailed, which is why loss spikes happen and why
gradient clipping exists; skew in residuals signals a wrong loss (squared error on skewed targets);
the Jarque-Bera test is exactly n/6·(g1² + g2²/4) against χ²(2). Kurtosis of activations is also a
diagnostic for dead or exploding layers.

---

## 5. Percentiles and quantiles

The quantile function is the inverse of the CDF: Q(p) = inf{x : F(x) ≥ p}, so Q(0.5) is the median.
For a sample there is no unique inverse, only order statistics x₍₁₎ ≤ … ≤ x₍ₙ₎, so we interpolate.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Ten sorted values 2 to 29 on an axis. For p = 0.25, type 7 interpolates a quarter of the way from the third value 5 to the fourth 7, giving 5.5. Type 8 interpolates from the second value 3 to the third 5, giving 4.83.">
<text class="h" x="20" y="24">p = 0.25 on 10 sorted values</text>
<path class="ln" d="M30,150 L455,150"/>
<circle class="fa" cx="45.0" cy="150.0" r="4.5"/>
<text class="mono" x="45" y="138" text-anchor="middle">2</text>
<text class="m" x="45" y="170" text-anchor="middle">1</text>
<circle class="fa" cx="88.0" cy="150.0" r="4.5"/>
<text class="mono" x="88" y="138" text-anchor="middle">3</text>
<text class="m" x="88" y="170" text-anchor="middle">2</text>
<circle class="fa" cx="131.0" cy="150.0" r="4.5"/>
<text class="mono" x="131" y="138" text-anchor="middle">5</text>
<text class="m" x="131" y="170" text-anchor="middle">3</text>
<circle class="fa" cx="174.0" cy="150.0" r="4.5"/>
<text class="mono" x="174" y="138" text-anchor="middle">7</text>
<text class="m" x="174" y="170" text-anchor="middle">4</text>
<circle class="fa" cx="217.0" cy="150.0" r="4.5"/>
<text class="mono" x="217" y="138" text-anchor="middle">11</text>
<text class="m" x="217" y="170" text-anchor="middle">5</text>
<circle class="fa" cx="260.0" cy="150.0" r="4.5"/>
<text class="mono" x="260" y="138" text-anchor="middle">13</text>
<text class="m" x="260" y="170" text-anchor="middle">6</text>
<circle class="fa" cx="303.0" cy="150.0" r="4.5"/>
<text class="mono" x="303" y="138" text-anchor="middle">17</text>
<text class="m" x="303" y="170" text-anchor="middle">7</text>
<circle class="fa" cx="346.0" cy="150.0" r="4.5"/>
<text class="mono" x="346" y="138" text-anchor="middle">19</text>
<text class="m" x="346" y="170" text-anchor="middle">8</text>
<circle class="fa" cx="389.0" cy="150.0" r="4.5"/>
<text class="mono" x="389" y="138" text-anchor="middle">23</text>
<text class="m" x="389" y="170" text-anchor="middle">9</text>
<circle class="fa" cx="432.0" cy="150.0" r="4.5"/>
<text class="mono" x="432" y="138" text-anchor="middle">29</text>
<text class="m" x="432" y="170" text-anchor="middle">10</text>
<text class="m" x="20" y="188">index i</text>
<circle class="fo" cx="141.8" cy="150.0" r="6"/>
<path class="lo dash" d="M141.75,100 L141.75,143"/>
<text class="ok" x="141.75" y="90" text-anchor="middle">type 7: h = 3.25 → 5.5</text>
<circle class="fw" cx="127.4" cy="150.0" r="6"/>
<path class="lw dash" d="M127.41666666666666,200 L127.41666666666666,158"/>
<text class="wa" x="127.41666666666666" y="214" text-anchor="middle">type 8: h = 2.92 → 4.83</text>
<text class="m" x="20" y="236">h = (n − 1)p + 1 for type 7;  h = np + (p + 1)/3 for type 8</text>
</svg>
<figcaption>A percentile is an interpolation between order statistics. The nine definitions differ only in where they put h.</figcaption>
</figure>

Hyndman & Fan (1996) catalogued **nine** definitions, all of the form: compute h = np + c, take
x₍⌊h⌋₎ + (h − ⌊h⌋)(x₍⌊h⌋+1₎ − x₍⌊h⌋₎) with different c. R's default is type 7
(h = (n − 1)p + 1), NumPy's default `method='linear'` is the same type 7, Excel's legacy PERCENTILE and
PERCENTILE.INC are type 7, PERCENTILE.EXC is type 6. With the ten values above and p = 0.25:
h₇ = 3.25 → 5 + 0.25·(7 − 5) = 5.5, while type 8 gives h = 2.92 → 3 + 0.92·(5 − 3) ≈ 4.83. Same data,
same p, different answer. For n = 1000 the gap is tiny; for n = 8 it is not.

Related vocabulary: the **percentile rank** of a value is the fraction of the data at or below it (the
ECDF, different conventions again for ≤ vs <); a **quartile** is Q(0.25), Q(0.5), Q(0.75); a
**decile** is Q(k/10).

In ML: p50/p95/p99 latency (always report which definition and on what sample), benchmark score
percentiles, clipping thresholds (clip at the 1st/99th percentile of activations), quantile regression
(pinball loss), and calibration curves (bin by predicted percentile). The p99 of 100 requests is the
second largest value: one request decides it.

---

## 6. Robust statistics and outliers

A statistic's **breakdown point** is the smallest fraction of the data you must corrupt to make it
arbitrarily wrong. Mean: 0% (one point). SD: 0%. Range: 0%. Median: 50%. IQR: 25%. MAD: 50%. The
trade-off with the mean's efficiency is real: robustness is bought with information.

<figure class="dg">
<svg viewBox="0 0 480 274" role="img" aria-label="Table of six statistics for ten to fourteen, and the same data with fourteen replaced by one thousand. Mean goes from 12 to 209.2, standard deviation from 1.58 to 442.1, range from 4 to 990. Median stays 12, IQR stays 2, MAD stays 1.">
<text class="h" x="20" y="24">one value changes: 14 → 1000</text>
<text class="m" x="40" y="50">statistic</text>
<text class="m" x="230" y="50" text-anchor="end">base</text>
<text class="m" x="350" y="50" text-anchor="end">with 1000</text>
<text class="m" x="455" y="50" text-anchor="end">ratio</text>
<path class="gr" d="M20,58 L460,58"/>
<circle class="fw" cx="28.0" cy="78.0" r="4"/>
<text class="mono" x="40" y="82">mean</text>
<text class="mono" x="230" y="82" text-anchor="end">12</text>
<text class="mono" x="350" y="82" text-anchor="end">209.2</text>
<text class="mono wa" x="455" y="82" text-anchor="end">×17.4</text>
<circle class="fw" cx="28.0" cy="108.0" r="4"/>
<text class="mono" x="40" y="112">SD</text>
<text class="mono" x="230" y="112" text-anchor="end">1.58</text>
<text class="mono" x="350" y="112" text-anchor="end">442.1</text>
<text class="mono wa" x="455" y="112" text-anchor="end">×280</text>
<circle class="fw" cx="28.0" cy="138.0" r="4"/>
<text class="mono" x="40" y="142">range</text>
<text class="mono" x="230" y="142" text-anchor="end">4</text>
<text class="mono" x="350" y="142" text-anchor="end">990</text>
<text class="mono wa" x="455" y="142" text-anchor="end">×248</text>
<circle class="fo" cx="28.0" cy="168.0" r="4"/>
<text class="mono" x="40" y="172">median</text>
<text class="mono" x="230" y="172" text-anchor="end">12</text>
<text class="mono" x="350" y="172" text-anchor="end">12</text>
<text class="mono ok" x="455" y="172" text-anchor="end">×1</text>
<circle class="fo" cx="28.0" cy="198.0" r="4"/>
<text class="mono" x="40" y="202">IQR</text>
<text class="mono" x="230" y="202" text-anchor="end">2</text>
<text class="mono" x="350" y="202" text-anchor="end">2</text>
<text class="mono ok" x="455" y="202" text-anchor="end">×1</text>
<circle class="fo" cx="28.0" cy="228.0" r="4"/>
<text class="mono" x="40" y="232">MAD</text>
<text class="mono" x="230" y="232" text-anchor="end">1</text>
<text class="mono" x="350" y="232" text-anchor="end">1</text>
<text class="mono ok" x="455" y="232" text-anchor="end">×1</text>
<text class="m" x="20" y="262">median, IQR and MAD do not move at all</text>
</svg>
<figcaption>Replacing the largest value 14 by 1000 inflates the mean, SD and range, while the median, IQR and MAD are unchanged.</figcaption>
</figure>

**Outlier rules**, in increasing order of robustness:

- z-score: flag |x − x̄|/s > 3. Badly masked by the outlier itself (it inflates s and hides).
- Tukey's fences: outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR], "far out" at 3·IQR. These are exactly the box-plot
  whiskers.
- Modified z-score: 0.6745·(x − median)/MAD, flag |z| > 3.5 (Iglewicz & Hoaglin). The constant makes MAD a
  consistent σ estimate at the normal: MAD(normal) = 0.6745σ, so 1/0.6745 = 1.4826.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="A box from Q1 to Q3 with the median inside. Whiskers run from the box to the most extreme points inside the fences at Q1 minus 1.5 IQR and Q3 plus 1.5 IQR. One point beyond the upper fence is drawn alone as an outlier.">
<text class="h" x="20" y="24">box plot = five-number summary</text>
<path class="ln" d="M40,130 L460,130"/>
<rect class="bxa" x="200" y="105" width="80" height="50" rx="3"/>
<path class="lo" d="M240,105 L240,155"/>
<path class="ln" d="M100,130 L200,130"/>
<path class="ln" d="M280,130 L380,130"/>
<path class="ln" d="M100,118 L100,142"/>
<path class="ln" d="M380,118 L380,142"/>
<path class="ln dash" d="M80,70 L80,175"/>
<path class="ln dash" d="M400,70 L400,175"/>
<text class="m" x="80" y="62" text-anchor="middle">Q1 − 1.5 IQR</text>
<text class="m" x="400" y="62" text-anchor="middle">Q3 + 1.5 IQR</text>
<circle class="fw" cx="425.0" cy="130.0" r="5"/>
<text class="wa" x="425" y="152" text-anchor="middle">outlier</text>
<text class="ac" x="200" y="96" text-anchor="middle">Q1</text>
<text class="ok" x="240" y="96" text-anchor="middle">Q2</text>
<text class="ac" x="280" y="96" text-anchor="middle">Q3</text>
<text class="m" x="240" y="178" text-anchor="middle">IQR = Q3 − Q1 (middle 50%)</text>
<text class="m" x="140" y="152" text-anchor="middle">whisker</text>
</svg>
<figcaption>The box holds the middle half; whiskers stop at 1.5 × IQR; points past the fence are outliers.</figcaption>
</figure>

Robust estimation beyond summaries: Huber loss (quadratic near zero, linear in the tails), trimmed
least squares, RANSAC for fitting with outliers, robust PCA, and the median-of-means estimator (split
into √n groups, take the median of group means; breakdown 50% while keeping a √n rate).

In ML: label noise is an outlier problem, gradient clipping is robustness applied to the update,
loss trimming/outlier rejection stabilizes training, and anomaly detection is exactly "score with a
robust z and threshold". The caution: an outlier can also be the most important point (a fraud, a
failing request). Robustness is about not letting it decide *everything*, not about deleting it.

---

## 7. Standardization and z-scores

A z-score puts a value on a unitless scale:

```text
z = (x − μ) / σ        sample: z = (x − x̄) / s
```

It answers "how many standard deviations from the mean". The z-scored variable has mean 0 and SD 1,
and the transformation is affine, so it preserves shape: skewness and kurtosis are unchanged. It is not
normalization to [0, 1] and it does not make anything normal.

Facts worth keeping:

- Chebyshev: P(|Z| ≥ k) ≤ 1/k² for any distribution. At k = 2 at most 25% can lie beyond 2 SD.
- Normal: 68.3% within 1σ, 95.4% within 2σ, 99.7% within 3σ. This is why "|z| > 3" is a common flag.
- The robust version replaces the pair: z_rob = 0.6745(x − median)/MAD.
- z-scores are linear: z(ax + b) = sign(a)·z(x). They do not fix skew or heavy tails.
- For multivariate data, the z-score becomes the Mahalanobis distance:
  d² = (x − μ)ᵀ Σ⁻¹ (x − μ), which equals the squared z-score in one dimension and accounts for
  correlated features instead of measuring each axis separately.

In ML, standardization is a conditioning trick. Features on different scales make the loss surface
elongated, so gradient descent zig-zags and the effective learning rate differs per parameter.
Standardizing makes the Hessian closer to isotropic. It is required before PCA (otherwise the
largest-variance feature wins), KNN, SVM, k-means, and any L2-regularized model (the penalty is not
scale-invariant). Normalization layers inside a network are the same operation learned per batch or
per token: BatchNorm z-scores each feature across the batch, LayerNorm z-scores each token across
features.

The classic mistake is fitting the scaler on train + test. The mean and SD must come from the training
fold only, or the test statistics leak into the model.

---

## 8. Covariance and correlation recap

Covariance measures joint movement:

```text
cov(X, Y) = E[(X − μx)(Y − μy)] = E[XY] − μx μy
sample: s_xy = Σ(xᵢ − x̄)(yᵢ − ȳ) / (n − 1)
```

Its sign tells the direction, its magnitude is in the product of units (ms·MB), so it is not comparable
across pairs. Divide by the two SDs and the units cancel:

```text
r = cov(X, Y) / (σx σy) = cov(z_x, z_y)   ∈ [−1, 1]
```

The bound is Cauchy-Schwarz applied to the centered vectors. Geometrically r is the cosine of the angle
between the centered data vectors: r = 1 when y = a + bx with b > 0, 0 when orthogonal.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="Left: the eleven raw points of Anscombe's first dataset with axes in original units, and a dashed least squares line. Right: the same points after converting each axis to z-scores, centred at zero, with the least squares line through the origin. The covariance of the z-scores is the Pearson correlation 0.816.">
<text class="h" x="20" y="24">covariance keeps units; correlation does not</text>
<text class="h" x="20" y="54">raw</text>
<path class="ln" d="M45,185 L220,185"/>
<path class="ln" d="M45,55 L45,185"/>
<text class="m" x="225" y="189">x</text>
<text class="m" x="33" y="60">y</text>
<circle class="fa" cx="149.0" cy="111.4" r="3.5"/>
<circle class="fa" cx="116.0" cy="126.3" r="3.5"/>
<circle class="fa" cx="198.5" cy="117.3" r="3.5"/>
<circle class="fa" cx="132.5" cy="101.1" r="3.5"/>
<circle class="fa" cx="165.5" cy="107.5" r="3.5"/>
<circle class="fa" cx="215.0" cy="85.5" r="3.5"/>
<circle class="fa" cx="83.0" cy="122.5" r="3.5" />
<circle class="fa" cx="50.0" cy="162.9" r="3.5"/>
<circle class="fa" cx="182.0" cy="74.2" r="3.5"/>
<circle class="fa" cx="99.5" cy="156.1" r="3.5"/>
<circle class="fa" cx="66.5" cy="145.7" r="3.5"/>
<path class="la dash" d="M50,152.9 L215,82.9"/>
<text class="m" x="20" y="210">cov(x, y) has units x·y</text>
<text class="h" x="255" y="54">z-scores</text>
<path class="ln" d="M275,120 L460,120"/>
<path class="ln" d="M365,50 L365,190"/>
<text class="mono m" x="325" y="136" text-anchor="middle">-2</text>
<text class="mono m" x="365" y="136" text-anchor="middle">0</text>
<text class="mono m" x="405" y="136" text-anchor="middle">2</text>
<text class="m" x="372" y="44">z_y</text>
<text class="m" x="458" y="136" text-anchor="end">z_x</text>
<circle class="fa" cx="402.1" cy="140.3" r="3.5"/>
<circle class="fa" cx="362.8" cy="150.0" r="3.5"/>
<circle class="fa" cx="430.9" cy="143.6" r="3.5"/>
<circle class="fa" cx="377.8" cy="131.3" r="3.5"/>
<circle class="fa" cx="393.2" cy="136.0" r="3.5"/>
<circle class="fa" cx="441.9" cy="119.4" r="3.5"/>
<circle class="fa" cx="328.2" cy="147.1" r="3.5"/>
<circle class="fa" cx="295.3" cy="177.3" r="3.5"/>
<circle class="fa" cx="419.9" cy="111.3" r="3.5"/>
<circle class="fa" cx="345.8" cy="171.0" r="3.5"/>
<circle class="fa" cx="313.1" cy="163.4" r="3.5"/>
<path class="la dash" d="M285,168.7 L445,71.3"/>
<text class="ok" x="255" y="210">r = cov(z_x, z_y) = 0.816</text>
<text class="m" x="20" y="238">subtract the mean, divide by the standard deviation: the shape stays,</text>
<text class="m" x="20" y="255">the axes become unitless, and the covariance becomes the correlation</text>
</svg>
<figcaption>Standardizing both variables turns the covariance into the Pearson correlation: same picture, unitless axes.</figcaption>
</figure>

What Pearson r does **not** say:

- **Not causation.** Correlation is symmetric, causation is directed. A confounder drives both.
- **Not monotone dependence.** r measures linear fit only. y = x² over symmetric x has r = 0.
- **Not independence.** r = 0 means uncorrelated, not independent, except for jointly normal data.
  Zero covariance is not independence (see the long read "Nice to Know").
- **Sensitive to outliers and to range.** Restricting the range of either variable attenuates r;
  measurement noise attenuates it too (attenuation: r_obs ≈ r_true·√(reliability_x·reliability_y)).
- **Aggregation can reverse it.** Simpson's paradox: a positive correlation inside every group can be
  negative overall when the groups differ in both variables.

The family of alternatives:

- **Spearman ρ**: Pearson on ranks. Measures any monotone relation, robust to outliers, and equals
  1 − 6Σdᵢ²/(n(n² − 1)) when there are no ties.
- **Kendall τ**: (concordant − discordant) pairs / all pairs; for n points, n(n − 1)/2 pairs. More
  interpretable as a probability of agreement, better small-sample properties.
- **Distance correlation**: 0 if and only if independent, catches any dependence, costs O(n²).

In ML: the feature correlation matrix (a heatmap is a histogram of pairwise dependence), multicollinearity
(VIF = 1/(1 − R²ⱼ)), PCA as the eigen-decomposition of the covariance matrix, whitening (decorrelate and
scale), error analysis (does the error correlate with a subgroup?), and the caution that a model's
"importance" ranking from correlated features is unstable.

### Anscombe's quartet

Four datasets, eleven points each:

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Four scatter plots of eleven points each. They look completely different: a straight line, a curve, a line with one outlier, and a vertical cluster with one far point. Every one has Pearson r equal to 0.816.">
<text class="h" x="20" y="22">Anscombe's quartet: four datasets, one summary</text>
<text class="h" x="20" y="34">I</text>
<text class="mono" x="215" y="34" text-anchor="end">r = 0.816</text>
<path class="ln" d="M45,134 L215,134"/>
<path class="ln" d="M45,52 L45,134"/>
<circle class="fa" cx="115.0" cy="94.6" r="3"/>
<circle class="fa" cx="95.0" cy="103.2" r="3"/>
<circle class="fa" cx="145.0" cy="98.2" r="3"/>
<circle class="fa" cx="105.0" cy="88.6" r="3"/>
<circle class="fa" cx="125.0" cy="92.4" r="3"/>
<circle class="fa" cx="155.0" cy="79.6" r="3"/>
<circle class="fa" cx="75.0" cy="100.9" r="3"/>
<circle class="fa" cx="55.0" cy="124.2" r="3"/>
<circle class="fa" cx="135.0" cy="72.8" r="3"/>
<circle class="fa" cx="85.0" cy="119.8" r="3"/>
<circle class="fa" cx="65.0" cy="113.1" r="3"/>
<text class="h" x="250" y="34">II</text>
<text class="mono" x="445" y="34" text-anchor="end">r = 0.816</text>
<path class="ln" d="M275,134 L445,134"/>
<path class="ln" d="M275,52 L275,134"/>
<circle class="fa" cx="345.0" cy="86.0" r="3"/>
<circle class="fa" cx="325.0" cy="93.9" r="3"/>
<circle class="fa" cx="375.0" cy="89.2" r="3"/>
<circle class="fa" cx="335.0" cy="88.9" r="3"/>
<circle class="fa" cx="355.0" cy="85.1" r="3"/>
<circle class="fa" cx="385.0" cy="94.2" r="3"/>
<circle class="fa" cx="305.0" cy="109.6" r="3"/>
<circle class="fa" cx="285.0" cy="133.2" r="3"/>
<circle class="fa" cx="365.0" cy="86.1" r="3"/>
<circle class="fa" cx="315.0" cy="100.7" r="3"/>
<circle class="fa" cx="295.0" cy="120.4" r="3"/>
<text class="h" x="20" y="172">III</text>
<text class="mono" x="215" y="172" text-anchor="end">r = 0.816</text>
<path class="ln" d="M45,272 L215,272"/>
<path class="ln" d="M45,190 L45,272"/>
<circle class="fa" cx="115.0" cy="237.2" r="3"/>
<circle class="fa" cx="95.0" cy="242.6" r="3"/>
<circle class="fa" cx="145.0" cy="195.9" r="3"/>
<circle class="fa" cx="105.0" cy="239.9" r="3"/>
<circle class="fa" cx="125.0" cy="234.4" r="3"/>
<circle class="fa" cx="155.0" cy="226.4" r="3"/>
<circle class="fa" cx="75.0" cy="247.9" r="3"/>
<circle class="fa" cx="55.0" cy="253.3" r="3"/>
<circle class="fa" cx="135.0" cy="231.8" r="3"/>
<circle class="fa" cx="85.0" cy="245.3" r="3"/>
<circle class="fa" cx="65.0" cy="250.7" r="3"/>
<text class="h" x="250" y="172">IV</text>
<text class="mono" x="445" y="172" text-anchor="end">r = 0.816</text>
<path class="ln" d="M275,272 L445,272"/>
<path class="ln" d="M275,190 L275,272"/>
<circle class="fa" cx="325.0" cy="244.0" r="3"/>
<circle class="fa" cx="325.0" cy="250.4" r="3"/>
<circle class="fa" cx="325.0" cy="235.2" r="3"/>
<circle class="fa" cx="325.0" cy="226.4" r="3"/>
<circle class="fa" cx="325.0" cy="229.3" r="3"/>
<circle class="fa" cx="325.0" cy="240.4" r="3"/>
<circle class="fa" cx="325.0" cy="254.4" r="3"/>
<circle class="fa" cx="435.0" cy="197.8" r="3"/>
<circle class="fa" cx="325.0" cy="252.0" r="3"/>
<circle class="fa" cx="325.0" cy="233.7" r="3"/>
<circle class="fa" cx="325.0" cy="241.6" r="3"/>
</svg>
<figcaption>All four have n = 11, mean x = 9, mean y = 7.5 and r = 0.816. Only a picture separates them.</figcaption>
</figure>

Every summary is identical: mean x = 9, variance x = 11, mean y = 7.5, variance y = 4.125, r = 0.816,
least-squares line y = 3 + 0.5x, R² = 0.67. Yet I is linear, II is curved, III is linear with an outlier,
IV is a vertical stack with one point that creates the slope. The moral: a summary is a compression, and
you should always look at the decompressed picture. (Anscombe, 1973; the datasaurus dozen is the modern
extension with 13 datasets whose plots look like dinosaurs.)

---

## 9. Resampling

All of the above gives point estimates. Resampling gives their uncertainty and their null distribution,
using only the sample.

### Bootstrap (Efron, 1979)

Draw B samples of size n **with replacement** from the data, recompute the statistic on each, and use the
resulting distribution:

- **SE**: the SD of the B values.
- **Percentile CI**: the 2.5th and 97.5th percentiles of the B values.
- **Bias**: mean(θ*) − θ̂.

<figure class="dg">
<svg viewBox="0 0 480 275" role="img" aria-label="A sample of eight points is resampled with replacement many times. Each resample gives one value of the statistic, and the histogram of those values has the 2.5 and 97.5 percentiles marked as a 95 percent interval.">
<defs><marker id="r105e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">bootstrap: resample, recompute, take percentiles</text>
<rect class="bxa" x="20" y="60" width="100" height="130" rx="4"/>
<text class="s" x="70" y="50" text-anchor="middle">sample (n = 8)</text>
<circle class="fa" cx="40" cy="80" r="5"/>
<circle class="fa" cx="70" cy="78" r="5"/>
<circle class="fa" cx="95" cy="85" r="5"/>
<circle class="fa" cx="52" cy="105" r="5"/>
<circle class="fa" cx="82" cy="110" r="5"/>
<circle class="fa" cx="100" cy="125" r="5"/>
<circle class="fa" cx="45" cy="140" r="5"/>
<circle class="fa" cx="72" cy="150" r="5"/>
<path class="ln" d="M125,125 H163" marker-end="url(#r105e)"/>
<path class="ln" d="M285,125 H313" marker-end="url(#r105e)"/>
<text class="s" x="225" y="50" text-anchor="middle">resample with replacement, B times</text>
<rect class="bx" x="170" y="60" width="110" height="34" rx="4"/>
<circle class="fo" cx="181" cy="77" r="3.5"/>
<circle class="fa" cx="194" cy="77" r="3.5"/>
<circle class="fo" cx="207" cy="77" r="3.5"/>
<circle class="fa" cx="220" cy="77" r="3.5"/>
<circle class="fo" cx="233" cy="77" r="3.5"/>
<circle class="fo" cx="246" cy="77" r="3.5"/>
<circle class="fa" cx="259" cy="77" r="3.5"/>
<circle class="fo" cx="272" cy="77" r="3.5"/>
<rect class="bx" x="170" y="108" width="110" height="34" rx="4"/>
<circle class="fo" cx="181" cy="125" r="3.5"/>
<circle class="fo" cx="194" cy="125" r="3.5"/>
<circle class="fa" cx="207" cy="125" r="3.5"/>
<circle class="fo" cx="220" cy="125" r="3.5"/>
<circle class="fa" cx="233" cy="125" r="3.5"/>
<circle class="fo" cx="246" cy="125" r="3.5"/>
<circle class="fo" cx="259" cy="125" r="3.5"/>
<circle class="fa" cx="272" cy="125" r="3.5"/>
<rect class="bx" x="170" y="156" width="110" height="34" rx="4"/>
<circle class="fa" cx="181" cy="173" r="3.5"/>
<circle class="fo" cx="194" cy="173" r="3.5"/>
<circle class="fa" cx="207" cy="173" r="3.5"/>
<circle class="fa" cx="220" cy="173" r="3.5"/>
<circle class="fo" cx="233" cy="173" r="3.5"/>
<circle class="fa" cx="246" cy="173" r="3.5"/>
<circle class="fo" cx="259" cy="173" r="3.5"/>
<circle class="fo" cx="272" cy="173" r="3.5"/>
<text class="s" x="390" y="50" text-anchor="middle">B statistics</text>
<path class="ln" d="M320,190 L465,190"/>
<path class="ln" d="M320,190 L320,95"/>
<rect class="bxa" x="324" y="182" width="9" height="8" rx="1"/>
<rect class="bxa" x="335.5" y="176" width="9" height="14" rx="1"/>
<rect class="bxa" x="347" y="166" width="9" height="24" rx="1"/>
<rect class="bxa" x="358.5" y="154" width="9" height="36" rx="1"/>
<rect class="bxa" x="370" y="138" width="9" height="52" rx="1"/>
<rect class="bxa" x="381.5" y="126" width="9" height="64" rx="1"/>
<rect class="bxa" x="393" y="120" width="9" height="70" rx="1"/>
<rect class="bxa" x="404.5" y="126" width="9" height="64" rx="1"/>
<rect class="bxa" x="416" y="140" width="9" height="50" rx="1"/>
<rect class="bxa" x="427.5" y="154" width="9" height="36" rx="1"/>
<rect class="bxa" x="439" y="168" width="9" height="22" rx="1"/>
<rect class="bxa" x="450.5" y="178" width="9" height="12" rx="1"/>
<path class="lw dash" d="M340,110 L340,190"/>
<path class="lw dash" d="M440,110 L440,190"/>
<text class="wa" x="340" y="103" text-anchor="middle">2.5%</text>
<text class="wa" x="440" y="103" text-anchor="middle">97.5%</text>
<path class="lw" d="M340,200 H440"/>
<path class="lw" d="M340,200 V194 M440,200 V194"/>
<text class="wa" x="390" y="216" text-anchor="middle">95% interval</text>
<text class="m" x="20" y="245">each resample draws n values with replacement: about 63.2% of</text>
<text class="m" x="20" y="262">the original points appear at least once (1 − (1 − 1/n)^n → 1 − 1/e)</text>
</svg>
<figcaption>The bootstrap replaces the unknown sampling distribution with the distribution you get by resampling your own data.</figcaption>
</figure>

Each resample of size n contains about 63.2% of the distinct original points (the probability a given
point is never drawn is (1 − 1/n)ⁿ → e⁻¹). For the latency sample with B = 10,000 (seed 0): mean 37.9,
bootstrap SE 22.8, 95% percentile CI [12.4, 87.4]. The normal-approximation CI, 37.9 ± 1.96·24.6, is
[−10.3, 86.1], which includes negative latency. The bootstrap interval is asymmetric because the
distribution is, and it never goes below the smallest observed value. That is the whole argument for
resampling in one line.

Assumptions and failure modes: the sample must represent the population (i.i.d.), the statistic must be
smooth enough. The bootstrap is inconsistent for the maximum (and for extreme quantiles: resampling
cannot create values beyond the observed max), and needs blocks for dependent data (time series,
clustered samples). B = 1,000 is a rough minimum, 10,000 is cheap.

### Jackknife (Quenouille 1949, Tukey 1958)

Leave one point out at a time, n values θ₍ᵢ₎:

```text
SE² = (n − 1)/n · Σ(θ₍ᵢ₎ − θ̄₍·₎)²
bias estimate = (n − 1)(θ̄₍·₎ − θ̂)
```

It is exact for the mean (SE = s/√n falls out), cheap (n recomputations, not B), and fails for
non-smooth statistics: the jackknife of the median is not a valid SE, because removing one point can
leave the median unchanged. Bootstrap generalizes it.

### Permutation test

Under H₀ "the labels don't matter", the observed statistic should look like any random relabeling.
Shuffle the group labels, recompute (difference of means, r, AUC), repeat. The p-value is the fraction
of shuffles at least as extreme as the observed one (add 1 to both counts for the standard version).
It is exact under exchangeability, needs no distributional assumption, and is the natural test for
"is this correlation real?" when you distrust the normal approximation. For 8 vs 8 samples there are
C(16, 8) = 12,870 distinct splits, so it is exactly enumerable.

### Cross-validation

Resampling for generalization error instead of for a parameter: split the data, fit on the rest,
score on the held-out part. K-fold (K = 5 or 10), stratified (keep class proportions), grouped (keep
the same patient/file/entity in one fold), and for time series forward chaining (never train on the
future). Leave-one-out is nearly unbiased but high variance and n times more expensive; 5- and 10-fold
are the usual compromise. Every leak (scaling before the split, duplicates across folds, target
encoding on the full data) inflates the score, and this is the same leakage as in section 7.

---

## The single fact

Every summary statistic is a compressed answer to "what would I like to be wrong about?". The mean is
the answer for squared error, the median for absolute error, the mode for exact-match error, and the
correlation is the cosine of the centered vectors. Pick the loss, and the summary follows; pick the
summary, and you have implicitly picked the loss. Resampling then tells you how much the answer would
move if the sample had come out slightly differently, without pretending to know the distribution it
came from.

## Source list

- **NIST/SEMATECH e-Handbook of Statistical Methods**, §1.3.5: Measures of Location, Measures of Scale,
  Skewness and Kurtosis, Box Plots, Detection of Outliers, Correlation.
- **Hyndman & Fan (1996)**, "Sample Quantiles in Statistical Packages", *The American Statistician* 50(4);
  the nine definitions as documented in R's `quantile` reference page.
- **Wikipedia**: Mean, Median, Variance, Standard deviation, Interquartile range, Median absolute
  deviation, Skewness, Kurtosis, Quantile, Percentile, Box plot, Outlier, Standard score, Standard
  error, Coefficient of variation, Covariance, Pearson correlation coefficient, Spearman's rank
  correlation coefficient, Kendall rank correlation coefficient, Distance correlation, Anscombe's
  quartet, Simpson's paradox, Robust statistics, Mahalanobis distance, Order statistic, Bootstrapping,
  Jackknife resampling, Permutation test, Cross-validation.
- **NumPy docs**: `percentile`, `std`, `cov`, `corrcoef`. **SciPy docs**: `stats.describe`, `skew`,
  `kurtosis`, `iqr`, `bootstrap`, `pearsonr`, `spearmanr`, `kendalltau`. **pandas docs**: `describe`, `corr`.
- **Efron (1979)**, "Bootstrap Methods: Another Look at the Jackknife", *Annals of Statistics* 7(1);
  **Quenouille (1949)** on the jackknife; **Tukey (1977)** on the box plot and exploratory analysis;
  **Anscombe (1973)** on the quartet.
