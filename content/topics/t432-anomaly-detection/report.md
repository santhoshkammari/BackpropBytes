# 432 — Anomaly detection

**Part:** 11 Retrieval, Search & Generative Models > Applied Domains
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

Part 04 covers the core idea (learn normal, flag what does not fit) and the classic detectors. This note takes the applied angle: how anomalies are defined in real data, how time-series baselines and changepoints change the problem, how the ML detectors are scored and tuned, and what makes a detector survive in production.

## What is an anomaly?

An outlier is "an observation that appears to deviate markedly from other observations in the sample" (NIST/SEMATECH e-Handbook: https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm). That statistical definition is only the starting point. Whether a deviation matters depends on context, on what the data is supposed to do, and on the cost of the two possible mistakes.

Three shapes recur:

- **Point anomaly** — one value far from the rest (a sensor spike, a fraudulent card).
- **Contextual anomaly** — a value that is normal on its own but wrong for its context (30 °C is normal in summer, odd in winter; midnight traffic of 10k requests is odd if the daily peak is 2k).
- **Collective anomaly** — a run of values that is only odd as a group (a slow memory leak: every point is within range, the run is not).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Three kinds of anomaly: a point spike, a contextual value that is normal in size but wrong for its phase, and a collective run of slightly elevated values.">
<text class="h" x="20" y="22">Three kinds of anomaly</text>
<text class="h" x="20" y="58">Point</text>
<text class="s m" x="20" y="76">one value far off</text>
<path class="ln" d="M150,84 H450"/>
<path class="lw" d="M300,84 V54"/>
<circle class="fw" cx="300" cy="54" r="3.5"/>
<text class="s wa" x="310" y="58">spike</text>
<text class="h" x="20" y="118">Contextual</text>
<text class="s m" x="20" y="136">normal alone,</text>
<text class="s m" x="20" y="152">wrong for the time</text>
<path class="ln" d="M150,156 Q165,138 180,156 T210,156 T240,156 T270,156 T300,156 T330,156 T360,156 T390,156 T420,156 T450,156"/>
<circle class="fw" cx="330" cy="128" r="3.5"/>
<path class="gr dash" d="M330,132 V153"/>
<text class="s wa" x="340" y="126">wrong phase</text>
<text class="h" x="20" y="186">Collective</text>
<text class="s m" x="20" y="204">a run of odd</text>
<text class="s m" x="20" y="220">values together</text>
<path class="ln" d="M150,222 H450"/>
<path class="lw" d="M280,222 L290,202 L305,204 L320,200 L335,203 L350,201 L360,222"/>
</svg>
<figcaption>Point: one value. Contextual: a normal-looking value at the wrong time. Collective: a run that is only odd as a group.</figcaption>
</figure>

Two neighbouring ideas are worth separating from "anomaly":

- **Novelty** is a new but legitimate pattern seen at prediction time. scikit-learn draws the line sharply: outlier detection fits on data that may contain outliers and flags the training points (`fit_predict`); novelty detection fits on clean data and decides about new points (`predict` only after `novelty=True`) (scikit-learn: https://scikit-learn.org/stable/modules/outlier_detection.html).
- **Changepoint** is a persistent change in the process that generated the data. A changepoint is not necessarily an anomaly: a product launch that doubles traffic is a changepoint and a good thing. But an unhandled changepoint makes every later point look anomalous to a stale baseline, so changepoint detection is a companion, not a competitor.

**Labels decide the method.** With labels you have rare-event classification. With only normal data you have semi-supervised one-class learning. With nothing you have unsupervised ranking, and a score is all you get.

## The shape of a system

A detector is one box in a loop. The data has to be cleaned and aligned, features or windows have to be built, a score has to be turned into an alert by a threshold, and the human verdicts have to come back to the model and the baseline.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Pipeline: a raw stream is cleaned, windowed into features, scored by a model, turned into alerts by a threshold, and human feedback retrains the model.">
<defs><marker id="r432pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="100" y="24" width="280" height="34" rx="5"/>
<text class="s" x="240" y="45.2" text-anchor="middle">raw stream: sensors, logs, metrics</text>
<path class="ln" d="M240,58 V72" marker-end="url(#r432pa)"/>
<rect class="bx" x="100" y="72" width="280" height="34" rx="5"/>
<text class="s" x="240" y="93.2" text-anchor="middle">clean, impute, align to a time grid</text>
<path class="ln" d="M240,106 V120" marker-end="url(#r432pa)"/>
<rect class="bx" x="100" y="120" width="280" height="34" rx="5"/>
<text class="s" x="240" y="141.2" text-anchor="middle">windows and features (lags, rolling stats)</text>
<path class="ln" d="M240,154 V168" marker-end="url(#r432pa)"/>
<rect class="bxa" x="100" y="168" width="280" height="34" rx="5"/>
<text class="s" x="240" y="189.2" text-anchor="middle">score: baseline, ML model, or both</text>
<path class="ln" d="M240,202 V216" marker-end="url(#r432pa)"/>
<rect class="bxw" x="100" y="216" width="280" height="34" rx="5"/>
<text class="s" x="240" y="237.2" text-anchor="middle">threshold, dedupe, rank → alert</text>
<path class="ln" d="M240,250 V264" marker-end="url(#r432pa)"/>
<rect class="bx" x="100" y="264" width="280" height="34" rx="5"/>
<text class="s" x="240" y="285.2" text-anchor="middle">human verdicts and incident labels</text>
<path class="ln dash" d="M100,281 H50 V185 H100" marker-end="url(#r432pa)"/>
<text class="s m" x="50" y="178" text-anchor="middle">retrain</text>
</svg>
<figcaption>Every detector sits in this loop: the threshold makes alerts, and labels from people feed back into the model and the baseline.</figcaption>
</figure>

## The base-rate problem

Anomalies are rare, so accuracy is meaningless and even a "99% accurate" detector can be useless. Take 1,000 events with 10 true anomalies (1%). A detector with 90% recall finds 9 of them; with 99% specificity it also raises about 10 false alarms on the 990 normal events. Precision is 9/(9+10) ≈ 47%: half the alerts are noise.

The rule of thumb: precision collapses when the false-positive rate is comparable to the anomaly rate. At 0.1% anomalies you need a false-positive rate far below 0.1% for a usable alert stream, which is why thresholds, ranking, and alert budgets matter as much as the model.

## Statistical methods

These are the oldest detectors and still the right first baseline. Every one of them answers the same question with a different notion of "far".

**z-score.** z = (x − mean)/sd, flag |z| > 3. Simple and fast, but the mean and sd are themselves dragged by the outlier: one huge value inflates sd and can hide itself (**masking**), while a shifted mean can flag good points (**swamping**). It also assumes a roughly symmetric, unimodal distribution.

**Modified z-score.** Replace mean by median and sd by the median absolute deviation:

    MAD = median(|x − median(x)|)
    M   = 0.6745 (x − median(x)) / MAD

The constant 0.6745 makes M comparable to a z-score for normal data (MAD ≈ 0.6745σ). Iglewicz and Hoaglin recommend flagging |M| > 3.5 (NIST/SEMATECH: https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm). This is the single most useful cheap detector for a first pass, and the same formula on residuals is the backbone of the seasonal methods below.

**IQR fences.** The boxplot uses Q1 and Q3: inner fences at Q1 − 1.5 IQR and Q3 + 1.5 IQR, outer fences at 3.0 IQR, with points beyond the outer fence often called extreme outliers (NIST/SEMATECH: https://www.itl.nist.gov/div898/handbook/eda/section3/boxplot.htm). It assumes nothing about the mean and works for skewed data, which is why it is the default in exploratory plots.

**Grubbs' test.** For one outlier under approximate normality, G = max|Y_i − Ȳ|/s, compared with a critical value from the t distribution (Grubbs 1969; NIST/SEMATECH: https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h1.htm). It tests exactly one outlier, which is rarely the truth.

**Generalized ESD.** Rosner's extension removes the most extreme point, recomputes the statistic, and repeats up to r times; each R_i is compared with a λ_i that shrinks as points are removed, and the number of outliers is the last i where R_i > λ_i (Rosner 1983; NIST/SEMATECH: https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h3.htm). It needs only an upper bound r, not the exact count. This is the test behind Twitter's S-H-ESD.

All of these are **univariate and i.i.d.**. On a time series with seasonality the "outlier" test will mostly flag the seasonal peaks, which is the problem the next two sections fix.

## Time-series baselines

A time series violates the i.i.d. assumption on purpose: yesterday predicts today. The practical recipe is always the same: **build a forecast, then judge the residual**.

- **Naive:** ŷ_t = y_{t−1}. **Seasonal naive:** ŷ_t = y_{t−m} for period m. Both are embarrassing to beat and are the default sanity check.
- **Moving average:** the mean of the last k points. Smooth, lagging, and it breaks at every level shift.
- **EWMA (exponentially weighted):** z_t = λ y_t + (1−λ) z_{t−1}. Recent points count more; λ controls the memory. The same recursion is a control chart: with limits μ0 ± Lσ√(λ/(2−λ)) and typical λ = 0.2, L = 3 (NIST/SEMATECH: https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm).
- **Holt-Winters / ETS:** level + trend + season, additive or multiplicative, with a damped trend option (statsmodels `ExponentialSmoothing`: https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html).
- **Prophet:** y(t) = g(t) + s(t) + h(t) + ε_t, where the trend has changepoints and the seasonalities are Fourier series: s(t) = Σ (a_n cos(2πnt/P) + b_n sin(2πnt/P)). Defaults are 10 terms for the yearly cycle, 3 for weekly and 4 for daily; changepoints are placed in the first 90% of history (`changepoint_range=0.9`) and uncertainty comes from simulated trajectories with `interval_width=0.8` (Taylor and Letham, 2018; Prophet docs: https://meta.github.io/prophet/docs/). For detection you compare y to the interval: outside the band is anomalous.
- **SARIMA:** AR + differencing + MA + seasonal versions of all three. Good when the series is linear and stationary after differencing, painful to fit at scale.

**Control charts** are the industrial version of the same idea. Shewhart charts (individuals with 3σ limits) react to large shifts but are blind to small ones. CUSUM keeps the accumulated excess:

    S_hi = max(0, S_hi + x − μ0 − k)
    S_lo = max(0, S_lo + μ0 − k − x)

and alarms when either exceeds h. With k = δ/2 (half the shift you want to detect, in σ) and h = 4σ or 5σ, CUSUM beats Shewhart for shifts of 2σ or less; the in-control average run length is about 168 samples for h = 4σ and 465 for h = 5σ at k = 0.5 (Page 1954; NIST/SEMATECH: https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Top: a series with a small mean shift. Bottom: the upper CUSUM statistic accumulating after the shift and crossing the decision interval h, which raises the alarm.">
<text class="h" x="20" y="22">CUSUM catches a small shift</text>
<text class="s m" x="14" y="56">x</text>
<path class="ln" d="M70,58 L90,52 L110,62 L130,55 L150,60 L170,53 L190,61 L210,54 L230,59 L250,52 L270,58 L290,46 L310,52 L330,44 L350,50 L370,42 L390,48 L410,40 L430,46 L450,38"/>
<text class="s m" x="14" y="188">S</text>
<path class="gr" d="M70,220 H450"/>
<path class="gr dash" d="M70,150 H450"/>
<text class="s m" x="446" y="144" text-anchor="end">h</text>
<path class="lw" d="M70,220 L90,219 L110,220 L130,218 L150,219 L170,218 L190,219 L210,218 L230,219 L250,218 L270,219 L290,211 L310,202 L330,190 L350,178 L370,164 L390,148 L410,138 L430,130 L450,120"/>
<circle class="fw" cx="387" cy="150" r="3.5"/>
<text class="s wa" x="380" y="138" text-anchor="end">alarm</text>
<text class="s mono m" x="14" y="246">S = max(0, S + x − μ0 − k)</text>
</svg>
<figcaption>The raw series looks almost unchanged, but the CUSUM sum keeps the small excess and crosses h, so the shift is flagged.</figcaption>
</figure>

## Changepoint detection

Changepoint detection asks a different question: **where do the parameters of the process change?** A point anomaly is transient; a changepoint is persistent, and everything after it is drawn from a new regime. That distinction decides whether you reset the baseline or raise an incident.

**Offline (retrospective)** methods see the whole series:

- **Binary segmentation:** find the best single split, then recurse. Fast, greedy, can miss close pairs of changepoints.
- **Bottom-up / window-based:** merge or slide, other trade-offs between speed and accuracy.
- **Exact dynamic programming:** the optimal segmentation for a cost function plus a penalty per changepoint.
- **PELT** (pruning) makes the exact search linear in the expected case by discarding candidate changepoints that cannot be optimal. That is what makes exact segmentation practical on long series (Killick, Fearnhead and Eckley, 2012: https://arxiv.org/abs/1101.1438).

The `ruptures` library exposes this cleanly: a signal, a cost (`l2`, `l1`, `rbf`, `cosine`, `ar`…), an algorithm (`Pelt`, `Binseg`, `BottomUp`, `Window`, `Dynp`) and then `predict(n_bkps)` or `predict(pen)` (Truong, Oudre and Vayatis, 2020: https://centre-borelli.github.io/ruptures-docs/). The penalty is the real decision: it is the prior on how often regimes change.

**Online** methods decide as data arrives:

- **BOCPD** keeps a posterior over the *run length* (how long since the last changepoint), with a hazard rate 1/λ and a conjugate predictive model. It gives a probability, not just a flag, and can be truncated to stay cheap (Adams and MacKay, 2007: https://arxiv.org/abs/0710.3742).
- **ADWIN** keeps an adaptive window and cuts it when two sub-windows differ by more than a bound that depends on the confidence δ: if the difference survives, the older part is dropped. It needs no model of the data, only a bounded value (Bifet and Gavaldà, 2007; River: https://riverml.xyz/latest/api/drift/ADWIN/).

**Matrix profile** is a third route: for every subsequence, the distance to its nearest neighbor. Small distances are motifs (repeating patterns), large ones are discords (anomalies), and a segmentation variant finds regimes. `stumpy.stump(T, m)` computes it for a series T with window m; `stumpi` does it incrementally (Law, 2019: https://stumpy.readthedocs.io/en/latest/).

**Why changepoints belong in an anomaly system:** after a legitimate regime change, a fixed baseline generates a flood of false alarms. Detecting the changepoint lets you reset the baseline, and it also flags the case where the change itself is the incident.

## Seasonal decomposition

Most real time series are seasonal, and a seasonal peak is not an anomaly. Decomposition removes the season first.

**STL** (Seasonal-Trend decomposition using Loess) fits y = T + S + R by alternating a loess smoother over the whole series (trend) and loess smoothers over each cycle-subseries (seasonal), with a low-pass filter in between. The robust option runs an outer loop that downweights outliers so they do not leak into S and T (Cleveland et al., 1990). In statsmodels, `STL(endog, period=24, seasonal=7, robust=True)`: `period` must be the true cycle, and `seasonal` is the span of the seasonal smoother (odd, at least 7 by default) (statsmodels: https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html).

**Classical decomposition** (`seasonal_decompose`) is the naive moving-average version, and it needs at least two full cycles of data (statsmodels: https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.seasonal_decompose.html). Fine for a plot, weaker for detection. For several seasonalities at once (hour of day and day of week) statsmodels offers MSTL, which applies STL iteratively.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="STL splits a series into trend, seasonal and residual panels. The residual panel is flat with one spike above a dashed threshold, marked as the alarm.">
<text class="h" x="20" y="22">STL: y = trend + seasonal + residual</text>
<text class="s m" x="14" y="68">observed</text>
<path class="ln" d="M70,88 L90,80 L110,92 L130,78 L150,90 L170,76 L190,88 L210,72 L230,84 L250,68 L270,80 L290,62 L310,74 L330,56 L350,66 L370,50 L390,60 L410,42 L430,52 L450,36"/>
<text class="s m" x="14" y="132">trend</text>
<path class="ln" d="M70,146 C180,142 340,120 450,106"/>
<text class="s m" x="14" y="196">seasonal</text>
<path class="ln" d="M70,200 Q85,186 100,200 T130,200 T160,200 T190,200 T220,200 T250,200 T280,200 T310,200 T340,200 T370,200 T400,200 T430,200 T450,200"/>
<text class="s m" x="14" y="270">residual</text>
<path class="gr dash" d="M70,252 H450"/>
<path class="gr dash" d="M70,288 H450"/>
<path class="ln" d="M70,270 H450"/>
<path class="lw" d="M330,270 V240"/>
<circle class="fw" cx="330" cy="240" r="3.5"/>
<text class="s wa" x="340" y="242">alarm</text>
<text class="s m" x="446" y="304" text-anchor="end">± threshold</text>
</svg>
<figcaption>Trend and season are modelled, so the residual holds what is left: a spike there is an anomaly, a flat band is normal.</figcaption>
</figure>

**Scoring the residual.** The residual R is rarely normal: scale it with median and MAD (the modified z-score above) and threshold at 3.5, or fit a tail. This is exactly Twitter's S-H-ESD: STL decomposition, then generalized ESD on the residual using median and MAD, which detects both global and local anomalies; the R package caps detections at 10% of the series by default (`max_anoms = 0.1`), with `alpha = 0.05` and a `direction` option (Twitter AnomalyDetection: https://github.com/twitter/AnomalyDetection).

**Pitfalls.** Decomposition end-effects are large (the last points are the ones you care about), a wrong period silently shifts the phase, and multiplicative seasonality needs a log transform or a multiplicative model.

## ML-based detection

Once the data is multivariate, or the notion of "normal" is too complex for a formula, the model replaces the baseline. Three supervision levels:

- **Supervised** (labels exist): it is rare-event classification. Use class weights, PR curves, and a cost-based threshold. The model is only as good as the labels, and incident labels are usually noisy and delayed.
- **Semi-supervised** (only normal data): learn what normal looks like and score distance from it. One-class SVM, autoencoders, and density models live here.
- **Unsupervised**: score rarity or isolation without any labels. Isolation forest, LOF, kNN, clustering, histogram methods.

The standard cast, with the numbers that matter:

- **LOF** compares the local density around a point with the densities around its neighbors: lrd = 1/(average reachability distance), LOF = average(lrd of neighbors)/lrd(point). A score near 1 is normal, above 1 is an outlier, far above 1 is a strong outlier; scikit-learn defaults to `n_neighbors=20` (Breunig et al., 2000: https://doi.org/10.1145/342009.335388).
- **One-class SVM** fits a boundary in kernel space; ν is both an upper bound on the fraction of training outliers and a lower bound on the fraction of support vectors (Schölkopf et al., 2001). scikit-learn defaults to `nu=0.5`, an aggressive default you should think about, and RBF needs scaled features.
- **kNN distance**: the score is the distance to the k-th nearest neighbor; no training, no assumptions, bad in high dimensions.
- **Mahalanobis / EllipticEnvelope**: D² = (x − μ)ᵀ Σ⁻¹ (x − μ), which is χ²_p under a multivariate normal. `EllipticEnvelope` estimates μ and Σ robustly (fast MCD) so the outliers do not define the ellipse.
- **Clustering / histogram**: distance to the nearest centroid, or HBOS-style per-feature histograms. Cheap and surprisingly hard to beat.

**No free lunch.** ADBench tested 30 algorithms on 57 datasets with varying supervision, anomaly types, and noise, and found no single winner: the ranking depends on supervision level, on the type of anomaly, and on noise in the data (Han et al., 2022: https://arxiv.org/abs/2206.09426). That is the argument for starting simple and measuring. PyOD gives dozens of these detectors one API (`fit`, `decision_function`, `predict`), with `decision_scores_`, `labels_` and `threshold_` exposed (Zhao, Nasrullah and Li, 2019: https://pyod.readthedocs.io/en/latest/).

## Isolation forests

The idea is the name: anomalies are **few and different**, so random splits isolate them in fewer cuts than normal points. Build an ensemble of random binary trees; each tree splits on a random feature at a random value until a point is alone (or a depth limit is hit). The anomaly score comes from the average path length:

    s(x, n) = 2^(−E(h(x)) / c(n))
    c(n)    = 2H(n−1) − 2(n−1)/n

where h(x) is the path length to the leaf, E is the average over trees, H(i) ≈ ln(i) + 0.5772 (Euler's constant), and c(n) is the average path length of an unsuccessful search in a binary tree, i.e. the normalization for a sample of n points (Liu, Ting and Zhou, 2008: https://doi.org/10.1109/ICDM.2008.17).

The score reads directly: E(h) → 0 gives s → 1 (isolated immediately, anomaly), E(h) → c(n) gives s = 0.5 (average), and long paths push s toward 0 (clearly normal). scikit-learn's defaults are `n_estimators=100`, `max_samples='auto'` = min(256, n), depth ceil(log₂(max_samples)), and with `contamination='auto'` the cut sits at s = 0.5 (scikit-learn: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: a random isolation tree where an anomalous point is cut off after two splits while a normal point needs four. Right: the anomaly score curve, near one at short path length and half at the average, with the 0.5 cut marked.">
<text class="h" x="20" y="22">Isolation forest</text>
<text class="s m" x="20" y="44">random splits:</text>
<text class="s m" x="20" y="60">the anomaly is cut off early</text>
<path class="ln" d="M150,80 L90,120"/>
<path class="ln" d="M150,80 L210,120"/>
<path class="ln" d="M90,120 L55,160"/>
<path class="ln" d="M90,120 L125,160"/>
<path class="ln" d="M210,120 L175,160"/>
<path class="ln" d="M210,120 L245,160"/>
<path class="ln" d="M55,160 L38,200"/>
<path class="ln" d="M55,160 L72,200"/>
<path class="ln" d="M125,160 L110,200"/>
<path class="ln" d="M125,160 L140,200"/>
<path class="ln" d="M38,200 L28,240"/>
<path class="ln" d="M38,200 L48,240"/>
<circle class="fm" cx="150" cy="80" r="3"/>
<circle class="fm" cx="90" cy="120" r="3"/>
<circle class="fm" cx="210" cy="120" r="3"/>
<circle class="fm" cx="55" cy="160" r="3"/>
<circle class="fm" cx="125" cy="160" r="3"/>
<circle class="fm" cx="175" cy="160" r="3"/>
<circle class="fw" cx="245" cy="160" r="4"/>
<circle class="fm" cx="38" cy="200" r="3"/>
<circle class="fm" cx="72" cy="200" r="3"/>
<circle class="fm" cx="110" cy="200" r="3"/>
<circle class="fm" cx="140" cy="200" r="3"/>
<circle class="fm" cx="28" cy="240" r="3"/>
<circle class="fm" cx="48" cy="240" r="3"/>
<text class="s wa" x="252" y="156">anomaly</text>
<text class="s m" x="252" y="172">depth 2</text>
<text class="s m" x="28" y="260">normal</text>
<text class="s m" x="28" y="276">depth 4+</text>
<path class="ln" d="M320,250 H460"/>
<path class="ln" d="M320,250 V70"/>
<path class="la" d="M320,70 L324.4,85 L328.75,98.6 L333.1,111.2 L337.5,122.7 L346.25,143 L355,160 L372.5,186.4 L390,205 L425,227.5 L460,238.75"/>
<path class="gr dash" d="M320,160 H355"/>
<text class="s m" x="312" y="164" text-anchor="end">0.5</text>
<text class="s m" x="312" y="74" text-anchor="end">1</text>
<text class="s m" x="312" y="254" text-anchor="end">0</text>
<text class="s m" x="464" y="254">h</text>
<text class="s mono m" x="320" y="50">s = 2^(−h/c)</text>
</svg>
<figcaption>Left: the anomaly is alone after two splits; a normal point needs four or more. Right: short average path h gives a score near 1, the average path gives 0.5.</figcaption>
</figure>

**Strengths.** Near-linear time, no distance computations, no assumption about the shape of the normal region, and subsampling keeps each tree cheap and reduces masking (a cluster of anomalies cannot dominate a small sample). It is the sensible first multivariate baseline.

**Weaknesses.** The score is not calibrated across datasets, the contamination parameter decides how many alerts you get, and local anomalies inside a dense region can get long paths and be missed. It also degrades when many features are irrelevant, though random splits handle that better than distance-based methods.

## Autoencoders

An autoencoder learns to compress a window and rebuild it: encoder → latent z → decoder → x̂. Train it on normal data only, with a reconstruction loss. At run time the score is the reconstruction error, and an anomaly is a window the model cannot rebuild because it never saw anything like it.

- **Feed-forward / convolutional** on windowed features or spectrograms.
- **LSTM encoder-decoder**: the encoder reads the window, the decoder regenerates it; the score is the reconstruction error calibrated on normal validation data (Malhotra et al., 2016: https://arxiv.org/abs/1607.00148).
- **VAE**: maximize the ELBO, E_q[log p(x|z)] − KL(q(z|x) || p(z)), and score with the reconstruction term or an importance-weighted likelihood (Kingma and Welling, 2014: https://arxiv.org/abs/1312.6114).
- **Transformer / masked-window** models do the same job with attention.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A window goes through an encoder to a small latent vector and a decoder reconstructs it. The error per step stays low except one step that crosses the threshold and raises an alarm.">
<defs><marker id="r432ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Autoencoder: reconstruct, then look at the error</text>
<rect class="bx" x="20" y="40" width="86" height="30" rx="4"/>
<text class="s" x="63" y="59" text-anchor="middle">window</text>
<path class="ln" d="M106,55 H124" marker-end="url(#r432ea)"/>
<rect class="bxa" x="124" y="40" width="64" height="30" rx="4"/>
<text class="s" x="156" y="59" text-anchor="middle">encoder</text>
<path class="ln" d="M188,55 H206" marker-end="url(#r432ea)"/>
<rect class="bx" x="206" y="40" width="44" height="30" rx="4"/>
<text class="s mono" x="228" y="59" text-anchor="middle">z</text>
<path class="ln" d="M250,55 H268" marker-end="url(#r432ea)"/>
<rect class="bxa" x="268" y="40" width="64" height="30" rx="4"/>
<text class="s" x="300" y="59" text-anchor="middle">decoder</text>
<path class="ln" d="M332,55 H350" marker-end="url(#r432ea)"/>
<rect class="bx" x="350" y="40" width="110" height="30" rx="4"/>
<text class="s" x="405" y="59" text-anchor="middle">error per step</text>
<text class="s m" x="63" y="88" text-anchor="middle">8 steps</text>
<text class="s m" x="156" y="88" text-anchor="middle">64 → 16</text>
<text class="s m" x="228" y="88" text-anchor="middle">3</text>
<text class="s m" x="300" y="88" text-anchor="middle">16 → 64</text>
<text class="s m" x="405" y="88" text-anchor="middle">|x − x̂|</text>
<path class="gr" d="M50,190 H360"/>
<rect class="fa" x="60" y="180" width="20" height="10"/>
<rect class="fa" x="100" y="176" width="20" height="14"/>
<rect class="fa" x="140" y="182" width="20" height="8"/>
<rect class="fa" x="180" y="178" width="20" height="12"/>
<rect class="fw" x="220" y="110" width="20" height="80"/>
<rect class="fa" x="260" y="181" width="20" height="9"/>
<rect class="fa" x="300" y="179" width="20" height="11"/>
<rect class="fa" x="340" y="180" width="20" height="10"/>
<path class="gr dash" d="M50,140 H360"/>
<text class="s m" x="365" y="144">threshold</text>
<text class="s wa" x="250" y="120">alarm</text>
<text class="s m" x="14" y="166">error</text>
<text class="s m" x="200" y="212" text-anchor="middle">window position</text>
</svg>
<figcaption>Train on normal windows only: normal steps reconstruct well, an anomalous step does not, and its error crosses the threshold.</figcaption>
</figure>

**Practical details.** Score each point by the aggregation of the errors of every window that contains it (mean or max), smooth the error before thresholding, and set the threshold on held-out normal data or with extreme value theory. Hundman et al. do exactly this for spacecraft telemetry: LSTM prediction errors, EWMA smoothing, and a nonparametric dynamic threshold that searches for the cut maximizing true positives minus false positives (Hundman et al., 2018: https://arxiv.org/abs/1802.04431).

**Failure modes.** An autoencoder that is too powerful reconstructs anomalies too (score collapses); training windows that contain anomalies teach it the wrong normal; unscaled features let one channel dominate the error; and the score is only as good as the window length, which must cover the anomaly you care about.

## Scoring, thresholds and evaluation

A detector outputs a real number. Turning it into an alert is a decision:

- **Quantile / contamination:** flag the top q fraction, where q is the expected anomaly rate. Simple, and it forces you to state your belief about the rate.
- **Cost-based:** choose the threshold minimizing c_miss · misses + c_false · false alarms. This is the honest formulation when a missed incident costs far more than a wasted page.
- **Extreme value theory:** fit a generalized Pareto distribution to the tail above a high threshold and read off the (1 − q) quantile: this is SPOT, which also adapts the threshold online (and DSPOT removes a local mean for drifting streams) (Siffer et al., 2017: https://doi.org/10.1145/3097983.3098144).

**Metrics.** Precision, recall, F1, and PR-AUC. ROC-AUC is optimistic under heavy imbalance because the false-positive rate is divided by a huge number of true negatives; precision-recall is the honest curve. Add detection latency and the number of alerts per day, which is what an operator actually feels.

**The evaluation traps:**

- **Point-adjust inflation.** A common shortcut labels an entire anomaly segment as detected if any point in it is flagged. That hands out free precision and inflates F1. Score detections inside a labelled window instead, as NAB does: a hit counts only inside the anomaly window, earlier hits are worth more, and false positives are penalized, across application profiles (Lavin and Ahmad, 2015: https://arxiv.org/abs/1510.03336).
- **Leakage.** Fit the scaler, the decomposition, and the threshold on the training period only; never let the future into the past.
- **Threshold on training data.** The score distribution shifts; calibrate on a later, untouched slice.
- **Labels are few and biased.** Incidents get labelled because someone noticed them. Use the top-k review loop: rank, have a human label the top k, and feed those back.

## Drift, alerting and production

A detector is a model of normal, and normal moves. The failure mode is silent: the alert stream slowly fills with noise or empties out, and nobody notices until an incident is missed.

- **Monitor the score distribution**, not only the data. A drift detector on the scores (ADWIN, Page-Hinkley, KSWIN) tells you when the world moved.
- **Retrain or reset on a changepoint**, not on a calendar. Fixed schedules are a compromise; changepoints are the signal.
- **Deduplicate and group.** One incident produces hundreds of anomalous points: collapse consecutive points into an episode, group by entity and by time, and rank by severity. An alert stream with 1,000 entries a day is the same as no alert stream.
- **Keep a runbook per alert type**, and require every alert to be actionable; delete the ones that are not.
- **Close the loop.** Every human verdict is a label. Track precision of the alert stream over time; if it falls, the threshold or the model is stale.

## Choosing a method

| Situation | Start with |
|---|---|
| One series, roughly stationary, no labels | Modified z-score or IQR fences on the raw values |
| Strong seasonality | STL residual + modified z-score, or Prophet interval |
| Small persistent shifts | CUSUM or EWMA |
| Regime changes | PELT offline, BOCPD or ADWIN online |
| Multivariate tabular, no labels | Isolation forest baseline, then LOF or kNN |
| High-dimensional or sequential | Autoencoder or LSTM-ED, trained on normal windows |
| Labels exist | Supervised ranking model, PR-AUC, cost-based threshold |

The order is deliberate: a baseline first, because it tells you whether the fancy model earns its keep, and because it is the thing you will debug at 2 a.m.

## Pitfalls

- **Accuracy.** Never report it on imbalanced anomaly data. Base rates make 99% meaningless.
- **A stale baseline.** Non-stationarity turns normal change into a flood of false alarms; pair the detector with changepoint handling.
- **The threshold is the product.** A great score with a bad threshold is a bad detector.
- **Deep does not mean better.** ADBench found no universal winner; measure on your data.
- **Anomaly is a decision, not a number.** The score says "unusual"; the threshold, the cost, and the operator decide "matter".
- **Data quality first.** Missing points, duplicated timestamps, and unit changes look exactly like anomalies.
- **Evaluate on segments, not points.** Point-level scores hide whether you found the incident.

## Sources

- NIST/SEMATECH e-Handbook of Statistical Methods: outliers, Grubbs, ESD, boxplot, CUSUM, EWMA. https://www.itl.nist.gov/div898/handbook/
- scikit-learn, Outlier and novelty detection. https://scikit-learn.org/stable/modules/outlier_detection.html
- scikit-learn, IsolationForest API. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
- statsmodels, STL and seasonal_decompose. https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html
- Taylor and Letham, 2018, Forecasting at scale; Prophet docs. https://meta.github.io/prophet/docs/
- Cleveland et al., 1990, STL: A Seasonal-Trend Decomposition Procedure Based on Loess.
- Liu, Ting and Zhou, 2008, Isolation Forest. https://doi.org/10.1109/ICDM.2008.17
- Breunig et al., 2000, LOF. https://doi.org/10.1145/342009.335388
- Malhotra et al., 2016, LSTM-based Encoder-Decoder. https://arxiv.org/abs/1607.00148
- Adams and MacKay, 2007, Bayesian Online Changepoint Detection. https://arxiv.org/abs/0710.3742
- Killick, Fearnhead and Eckley, 2012, PELT. https://arxiv.org/abs/1101.1438
- Truong, Oudre and Vayatis, 2020, ruptures. https://centre-borelli.github.io/ruptures-docs/
- Lavin and Ahmad, 2015, Numenta Anomaly Benchmark. https://arxiv.org/abs/1510.03336
- Hundman et al., 2018, spacecraft anomalies with LSTMs. https://arxiv.org/abs/1802.04431
- Kingma and Welling, 2014, Auto-Encoding Variational Bayes. https://arxiv.org/abs/1312.6114
- Siffer et al., 2017, SPOT. https://doi.org/10.1145/3097983.3098144
- Han et al., 2022, ADBench. https://arxiv.org/abs/2206.09426
- Zhao, Nasrullah and Li, 2019, PyOD. https://pyod.readthedocs.io/en/latest/
- Law, 2019, STUMPY. https://stumpy.readthedocs.io/en/latest/
- River, ADWIN. https://riverml.xyz/latest/api/drift/ADWIN/
- Twitter, AnomalyDetection (S-H-ESD). https://github.com/twitter/AnomalyDetection
