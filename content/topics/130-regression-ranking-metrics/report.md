# Regression & Ranking Metrics

A regression model answers "how much?" with a number, and a ranking model answers "what first?" with an order. Both need a scorecard, and both are easy to grade with the wrong one. This note is the regression and ranking half of the metrics story: what each number measures, what it silently optimizes, and how to read residuals before trusting any of them.

## The Regression Scoreboard

Classification collapses to four counts; regression does not collapse at all. Every point has an error, and a metric is just a choice of how to turn a vector of errors into one number. That choice encodes an assumption about what a mistake costs.

Let `e_i = y_i - ŷ_i` be the residual for point `i` (positive = under-prediction). The common metrics are:

| Metric | Formula | Units | What a big value means | Optimal constant prediction |
|---|---|---|---|---|
| MAE | `(1/n) Σ |e_i|` | same as y | typical miss is big | median of y |
| MSE | `(1/n) Σ e_i²` | y² | some misses are huge | mean of y |
| RMSE | `√MSE` | same as y | big misses dominate | mean of y |
| R² | `1 - SS_res / SS_tot` | none | bad fit (can be negative) | mean of y |
| adj. R² | `1 - (1-R²)(n-1)/(n-p-1)` | none | bad fit, penalized for p features | mean of y |
| MAPE | `(100/n) Σ |e_i / y_i|` | percent | relative miss is big | weighted median (weights 1/|y|) |
| sMAPE | `(100/n) Σ 2|e_i| / (|y_i| + |ŷ_i|)` | percent | relative miss is big | not the median |
| MASE | `MAE / MAE_naive` | none | worse than naive | naive forecast |
| pinball(τ) | `Σ` asymmetric absolute loss | same as y | misses at the τ quantile are big | τ-quantile of y |
| Huber(δ) | squared near 0, linear far out | same as y | robust compromise | robust location |

Two facts sit under the whole table. First, each loss is minimized by a different functional of the conditional distribution: squared error by the mean, absolute error by the median, pinball by the quantile (Gneiting, 2011). Second, MAE, MSE and RMSE are scale-dependent: they carry the units of the target, so they cannot compare a model across datasets, and a 10-dollar miss means something different in a 20-dollar problem than in a 20,000-dollar one.

The task's running example is a bank predicting transaction amounts. With actuals `[300, 450, 200, 520, 380]` and predictions `[310, 430, 215, 490, 395]` the residuals are `[-10, 20, -15, 30, -15]`: MAE 18, RMSE 19.2, R² 0.971, MAPE 5.0%. The four numbers tell four different stories about the same five points, which is the entire reason to read more than one.

## Residuals and Error Analysis

No metric replaces looking at the residuals. A single number can hide structure that a five-second plot exposes, and the plot says *what to fix*, while the metric only says *whether it improved*.

The residual `e = y - ŷ` is the part the model did not explain. Plot it against:

- **Fitted value `ŷ`** - curvature means the model is missing a nonlinearity; a fan shape (residual spread growing with `ŷ`) means heteroscedasticity, so a raw MAE/RMSE is dominated by the high-value region.
- **Each feature** - leftover slope or a U-shape means the feature entered in the wrong form (interaction, spline, log).
- **Time or row order** - runs of same-sign residuals mean autocorrelation; random CV then leaks across time and overstates performance.
- **Segment** - residuals clustered by region, product or customer type mean the aggregate metric is hiding a bad subgroup.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Four residual plots. A random cloud is fine. A U-shaped curve means a missing nonlinear term. A fan opening to the right means unequal variance. One point far above the rest is an outlier to check for leverage.">
<text class="s" x="20" y="22">no pattern: fine</text>
<line class="ln" x1="35" y1="32" x2="35" y2="120"/>
<line class="ln" x1="35" y1="120" x2="210" y2="120"/>
<line class="gr dash" x1="35" y1="76" x2="210" y2="76"/>
<circle class="fm" cx="55" cy="70" r="3"/>
<circle class="fm" cx="75" cy="82" r="3"/>
<circle class="fm" cx="95" cy="66" r="3"/>
<circle class="fm" cx="115" cy="88" r="3"/>
<circle class="fm" cx="135" cy="74" r="3"/>
<circle class="fm" cx="155" cy="84" r="3"/>
<circle class="fm" cx="175" cy="68" r="3"/>
<circle class="fm" cx="195" cy="80" r="3"/>
<text class="s" x="260" y="22">curve: add a term</text>
<line class="ln" x1="275" y1="32" x2="275" y2="120"/>
<line class="ln" x1="275" y1="120" x2="450" y2="120"/>
<line class="gr dash" x1="275" y1="76" x2="450" y2="76"/>
<circle class="fa" cx="295" cy="55" r="3"/>
<circle class="fa" cx="315" cy="62" r="3"/>
<circle class="fa" cx="335" cy="72" r="3"/>
<circle class="fa" cx="355" cy="84" r="3"/>
<circle class="fa" cx="375" cy="88" r="3"/>
<circle class="fa" cx="395" cy="80" r="3"/>
<circle class="fa" cx="415" cy="64" r="3"/>
<circle class="fa" cx="435" cy="52" r="3"/>
<text class="s" x="20" y="162">fan: transform y</text>
<line class="ln" x1="35" y1="172" x2="35" y2="260"/>
<line class="ln" x1="35" y1="260" x2="210" y2="260"/>
<line class="gr dash" x1="35" y1="216" x2="210" y2="216"/>
<circle class="fa" cx="55" cy="212" r="3"/>
<circle class="fa" cx="75" cy="220" r="3"/>
<circle class="fa" cx="95" cy="208" r="3"/>
<circle class="fa" cx="115" cy="226" r="3"/>
<circle class="fa" cx="135" cy="200" r="3"/>
<circle class="fa" cx="155" cy="232" r="3"/>
<circle class="fa" cx="175" cy="194" r="3"/>
<circle class="fa" cx="195" cy="238" r="3"/>
<text class="s" x="260" y="162">outlier: check it</text>
<line class="ln" x1="275" y1="172" x2="275" y2="260"/>
<line class="ln" x1="275" y1="260" x2="450" y2="260"/>
<line class="gr dash" x1="275" y1="216" x2="450" y2="216"/>
<circle class="fm" cx="295" cy="222" r="3"/>
<circle class="fm" cx="315" cy="218" r="3"/>
<circle class="fm" cx="335" cy="224" r="3"/>
<circle class="fm" cx="355" cy="216" r="3"/>
<circle class="fm" cx="375" cy="220" r="3"/>
<circle class="fm" cx="395" cy="214" r="3"/>
<circle class="fm" cx="415" cy="218" r="3"/>
<circle class="fw" cx="435" cy="180" r="4"/>
</svg>
<figcaption>Residuals against fitted values: the shape tells you which fix to try, the metric only tells you if it worked.</figcaption>
</figure>

Three more diagnostics:

1. **Residual distribution.** For OLS with an intercept on training data, residuals sum to zero and the mean is zero by construction; on test data that is not guaranteed. A long tail says outliers or a misspecified likelihood. A QQ plot against the normal says whether a Gaussian-noise loss (MSE) matches the data.
2. **Scale.** If `|e|` grows with `y`, model the ratio or the log. On log scale, MAE is roughly a relative error, which is why log transforms and MAPE-style metrics often agree.
3. **Leverage and influence.** One point can own an RMSE. Recompute the metric without the top-5 residuals; if it moves a lot, the score is a story about five rows, not the model.

A useful habit: report the worst-decile residual magnitude next to the average. If MAE is 18 but the worst decile is 200, "on average" is not the sentence to take to a meeting.

## MAE: Absolute Error Distance

`MAE = (1/n) Σ |y_i - ŷ_i|` is the average length of the residual, in target units. A $10 miss counts twice a $5 miss, exactly and no more, so a single wild point cannot dominate. It is the regression analogue of Manhattan distance, and minimizing it is least-absolute-deviations regression.

Its optimal constant is the **median**, not the mean: for any distribution, `c = median(y)` minimizes `E|y - c|`. That is why MAE is robust: the median does not move when the top 1% of values explodes. The flip side is that MAE is indifferent between many small errors and one big one with the same total, which is wrong when a big miss is catastrophic rather than proportional. It is also not differentiable at zero, which matters for gradient-based training (subgradients still work, but optimization is less smooth).

Use MAE when the cost of a miss is roughly linear in its size: delivery time, forecast bias in units, anything where "off by 20" costs twice "off by 10".

## MSE and RMSE

`MSE = (1/n) Σ e_i²` and `RMSE = √MSE`. Squaring does two things: it makes the loss smooth and convex, and it weights a miss by its own size, so a 100 miss contributes 100× more than a 10 miss. The square root brings RMSE back to target units so it can be read as "typical miss, with big misses given extra weight".

For the five transactions: squared errors `100, 400, 225, 900, 225` sum to 1850, MSE is 370, RMSE is 19.2. The single 30 miss contributes 900 of the 1850, almost half the total, while it is only a third of the absolute-error total. That is the whole difference between MAE and RMSE in one line.

`RMSE ≥ MAE` always (Jensen's inequality; equality only when every `|e|` is equal), and the gap grows with the spread of the errors. A large RMSE/MAE ratio is a one-number outlier alarm.

MSE is also the maximum-likelihood loss under Gaussian noise, and it decomposes for an estimator as `MSE = bias² + variance`. For predictions on new data, add irreducible noise: `E[(y-ŷ)²] = noise + bias² + variance`. That decomposition is where the bias-variance discussion lives; the practical consequence here is that a model can win on MSE by trading a lot of bias for a little variance, and the decomposition tells you whether more data (variance) or a better model (bias) is the lever.

Use RMSE when big misses are disproportionately expensive - energy load, insurance risk, structural safety - or when the noise is plausibly Gaussian. Use MAE when it is not.

## R² and Adjusted R²

`R² = 1 - SS_res / SS_tot`, where `SS_res = Σ(y-ŷ)²` and `SS_tot = Σ(y-ȳ)²`. It asks a relative question: how much of the target's variance did the model remove, compared with always predicting the mean?

- `R² = 1`: perfect.
- `R² = 0`: exactly the mean baseline.
- `R² < 0`: worse than the mean baseline. This is normal on a test set and is a feature, not a bug: it is the only common metric that can say "your model is actively harmful".

For OLS with an intercept, R² equals the squared Pearson correlation between `y` and `ŷ` on the same data. It is unitless, which makes it the only metric in the table that compares across targets - and the reason people over-quote it. It is also, for a fixed test set, an affine function of MSE: ranking models by R² and by MSE is identical. It is not "accuracy": R² 0.97 can still mean a 200-dollar error where 200 dollars matters, and R² 0.2 can be profitable.

The famous gotcha: in-sample R² never decreases when you add a feature, even a random one. The model has more freedom and can fit a little noise. **Adjusted R²** charges for that freedom:

`adj R² = 1 - (1 - R²) · (n - 1) / (n - p - 1)`

with `p` predictors (not counting the intercept). It rises only if the new feature improves R² by more than chance would. Use it when comparing models with different feature counts, and still read it next to an out-of-sample error.

## MAPE and Scale-Dependent Metrics

`MAPE = (100/n) Σ |(y - ŷ)/y|` is the "executive metric": "we are off by 5% on average" needs no statistics degree. It is also the most dangerous number in the table.

- **It explodes near zero.** Actual 0.50, prediction 2.00, one point contributes 300%. With zeros it is undefined.
- **It is asymmetric.** Under-prediction is capped at 100% per point (you cannot miss low by more than the actual), over-prediction is unbounded. Minimizing MAPE therefore pushes predictions *down*: it rewards under-forecasting (Hyndman & Koehler, 2006; de Myttenaere et al., 2016).
- **It weights points by 1/|y|.** A 1-dollar error on a 5-dollar item counts 100× a 1-dollar error on a 500-dollar item, whether or not that matches the business.

Fixes that keep the percent intuition without the blow-up:

- **WMAPE / WAPE** = `Σ|e| / Σ|y|`, i.e. MAE weighted by the actuals. It is one aggregate percentage, defined even when individual points are near zero, and it is the standard in demand forecasting.
- **sMAPE** = `(100/n) Σ 2|e| / (|y| + |ŷ|)`. Bounded (0 to 200), symmetric-ish, but still non-monotone around zero and penalized differently for over- and under-prediction. Hyndman & Koehler recommend against it as a default.
- **MASE** = `MAE / MAE_naive`, where the naive forecast is (for non-seasonal data) the last value. It is scale-free, defined near zero, and comparable across series. The one caveat: it inherits the naive baseline's quality.

The general rule: if the business speaks percent, report a percent - but prefer WAPE or MASE over MAPE, and never compare MAPE across datasets with different zeros.

## Quantile and Huber Loss

MAE and MSE are two points on a spectrum: how hard do you punish the tail? Two losses let you name the point you want.

**Pinball (quantile) loss.** For quantile level τ in (0, 1):

```text
L_τ(y, q) = τ (y - q)      if y ≥ q
            (1 - τ)(q - y) if y < q
          = (τ - 1[y < q]) (y - q)
```

It is asymmetric absolute error: being above the prediction costs τ per unit, being below costs 1−τ. Its minimizer is the **τ-quantile** of the conditional distribution. τ = 0.5 is exactly MAE/2. τ = 0.9 predicts a value that should be exceeded only 10% of the time - the right thing for staffing, inventory and capacity, where under- and over-shooting have different prices. Quantile regression (Koenker & Bassett, 1978) fits a linear model under this loss; modern gradient boosting exposes it as `loss="quantile"`. Always check empirical coverage: about τ of the test points should fall below the prediction, otherwise the quantile is miscalibrated.

**Huber loss.** With residual `a = y - ŷ` and threshold δ:

```text
L_δ(a) = ½ a²              if |a| ≤ δ
         δ (|a| - ½ δ)     otherwise
```

It is quadratic near zero (smooth, mean-like, efficient under Gaussian noise) and linear in the tail (bounded influence, median-like, robust). The transition δ sets where "outlier" begins; because the loss is not scale-invariant, standardize residuals first or set δ from a robust estimate of their scale (classic robust statistics uses about 1.345σ for 95% efficiency under normality). Huber (1964) introduced it as an M-estimator of location; it is the default robust choice when you want most of MSE's efficiency without letting five points own the fit.

The loss you train on and the metric you report need not match. Training on Huber and reporting MAE and RMSE is honest; training on MSE and reporting only MAE is how outliers disappear from a report.

## Ranking Metrics - When Order Is Everything

Ranking shows up whenever a human sees a short list: search results, a fraud queue, recommendations, retrieval in a RAG pipeline. The labels are per item (relevant/not, or graded), the prediction is an order, and the cutoff `k` is how many items anyone will actually look at. Three metrics cover most needs.

**MRR - Mean Reciprocal Rank.** For each query, take the rank of the *first* relevant item and score `1/rank`; average over queries. First hit at position 1 = 1.0, at position 2 = 0.5, at position 10 = 0.1. It is the right metric when there is exactly one answer the user wants (navigational search, entity lookup, question answering). It is blind after the first hit: a perfect answer at rank 1 followed by nine frauds scores the same as rank 1 followed by nine irrelevant items.

**MAP - Mean Average Precision.** For each query with `R` relevant items, walk the list; at every relevant hit at position `k`, record precision `P@k` (relevant found so far / k); average those precisions, then average over queries. It uses every relevant item, rewards putting them all near the top, and punishes scattering them. It assumes binary relevance. Ties and unjudged documents change the score, so fix the label set and the tie-breaking rule before comparing systems.

**NDCG - Normalized Discounted Cumulative Gain.** The graded version (Järvelin & Kekäläinen, 2002):

```text
DCG@k  = Σ_{i=1..k} gain(rel_i) / log2(i + 1)
NDCG@k = DCG@k / IDCG@k
```

`gain` is either `rel` (linear, the scikit-learn default) or `2^rel - 1` (exponential, the common industry choice); the example below uses linear gain. `IDCG` is the DCG of the ideal ordering, so NDCG is 0 to 1 and comparable across queries with different numbers of relevant items. A result at position 1 is worth 1× its gain, at position 2 about 0.63×, at position 10 about 0.29×. NDCG@10 is the standard search-quality number; the cutoff must match how far down users actually look.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Bar chart of the NDCG discount by rank from 1 to 10. Rank 1 keeps the full gain, rank 2 about 0.63, rank 3 half, and rank 10 about 0.29.">
<text class="h" x="20" y="22">NDCG discount: 1 / log2(rank + 1)</text>
<line class="ln" x1="45" y1="40" x2="45" y2="200"/>
<line class="ln" x1="45" y1="200" x2="465" y2="200"/>
<rect class="bxa" x="60" y="40" width="28" height="160"/>
<rect class="bx" x="100" y="99.06" width="28" height="100.94"/>
<rect class="bx" x="140" y="120" width="28" height="80"/>
<rect class="bx" x="180" y="131.09" width="28" height="68.91"/>
<rect class="bx" x="220" y="138.11" width="28" height="61.89"/>
<rect class="bx" x="260" y="143.01" width="28" height="56.99"/>
<rect class="bx" x="300" y="146.72" width="28" height="53.28"/>
<rect class="bx" x="340" y="149.54" width="28" height="50.46"/>
<rect class="bx" x="380" y="151.82" width="28" height="48.18"/>
<rect class="bx" x="420" y="153.84" width="28" height="46.16"/>
<text class="s" x="74" y="34" text-anchor="middle">1.00</text>
<text class="s" x="114" y="93" text-anchor="middle">0.63</text>
<text class="s" x="154" y="114" text-anchor="middle">0.50</text>
<text class="s" x="434" y="148" text-anchor="middle">0.29</text>
<text class="s m" x="74" y="218" text-anchor="middle">1</text>
<text class="s m" x="114" y="218" text-anchor="middle">2</text>
<text class="s m" x="154" y="218" text-anchor="middle">3</text>
<text class="s m" x="194" y="218" text-anchor="middle">4</text>
<text class="s m" x="234" y="218" text-anchor="middle">5</text>
<text class="s m" x="274" y="218" text-anchor="middle">6</text>
<text class="s m" x="314" y="218" text-anchor="middle">7</text>
<text class="s m" x="354" y="218" text-anchor="middle">8</text>
<text class="s m" x="394" y="218" text-anchor="middle">9</text>
<text class="s m" x="434" y="218" text-anchor="middle">10</text>
<text class="s m" x="245" y="240" text-anchor="middle">rank</text>
<text class="s m" x="20" y="256">rank 10 keeps 29% of the gain; rank 2 keeps 63%</text>
</svg>
<figcaption>The discount is why NDCG rewards the right item at rank 1 far more than at rank 10.</figcaption>
</figure>

One example, one query, five results with grades `[3, 0, 2, 1, 0]`:

- MRR: first relevant at rank 2 → 0.5.
- AP: relevant hits at ranks 2, 3, 4 → precisions 1/2, 2/3, 3/4 → AP = 0.639.
- NDCG@5: DCG = 3 + 2/2 + 1/2.322 = 4.43; ideal order `[3,2,1,0,0]` gives IDCG = 3 + 2/1.585 + 1/2 = 4.76; NDCG = 0.930.

Same list, three questions: "did you find *the* answer?" (MRR), "did you find all answers, early?" (MAP), "did you put the best answers highest?" (NDCG).

Two practical warnings. Ranking metrics need complete judgments; unjudged relevant items count as misses and depress every system equally only if the incompleteness is random. And offline ranking metrics are proxies: a retrieval change that improves NDCG can still hurt the end-to-end answer, so keep an end-to-end check next to the ranking score.

## Choosing the Metric

Start from the cost of a mistake, then pick the number that matches it:

- Symmetric, typical miss: MAE.
- Big misses catastrophic or Gaussian noise: RMSE.
- Relative error and the target never near zero: WAPE (or MASE across series).
- Asymmetric cost or an interval is needed: pinball at the quantile you care about.
- Outliers you do not want to chase: Huber.
- A short ranked list is the product: MRR for one answer, MAP for binary relevance, NDCG for graded.
- Cross-target or "does it beat the mean": R², but pair it with a units-based error.

Then protect the choice: report a naive baseline (mean/median for regression, popularity for ranking), the metric on the worst segment as well as overall, and an uncertainty interval (bootstrap over rows or queries). One number with no baseline is not an evaluation; it is a press release.

## Sources

- Willmott, C. J. & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. *Climate Research* 30, 79-82. doi:10.3354/cr030079
- Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting* 22(4), 679-688. doi:10.1016/j.ijforecast.2006.03.001
- de Myttenaere, A., Golden, B., Le Grand, B. & Rossi, F. (2016). Mean absolute percentage error for regression models. *Neurocomputing* 192, 38-48. arXiv:1605.02541
- Chicco, D., Warrens, M. J. & Jurman, G. (2021). The coefficient of determination R-squared is more informative than SMAPE, MAE, MAPE, MSE and RMSE in regression analysis evaluation. *PeerJ Computer Science* 7:e623.
- Gneiting, T. (2011). Making and evaluating point forecasts. *JASA* 106(494), 746-762. arXiv:0912.0902
- Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102(477), 359-378.
- Koenker, R. & Bassett, G. (1978). Regression quantiles. *Econometrica* 46(1), 33-50.
- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics* 35(1), 73-101.
- Järvelin, K. & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems* 20(4), 422-446. doi:10.1145/582415.582418
- Manning, C. D., Raghavan, P. & Schütze, H. (2008). *Introduction to Information Retrieval*, ch. 8 (Evaluation in IR). Cambridge University Press.
- Wang, Y., Wang, L., Li, Y., He, D., Chen, W. & Liu, T.-Y. (2013). A theoretical analysis of normalized discounted cumulative gain (NDCG) ranking measures. *COLT 2013*.
- scikit-learn documentation, "Metrics and scoring: quantifying the quality of predictions" (regression metrics, pinball loss, D² scores).
