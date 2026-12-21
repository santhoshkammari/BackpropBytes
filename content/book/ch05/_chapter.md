# Chapter 5: Supervised Learning

This chapter covers the main supervised learning models: linear and logistic regression, k-NN and Naive Bayes, decision trees, tree ensembles, SVMs, and time series forecasting, plus special targets like counts, survival times and ordered classes.
After it, you can pick a sensible baseline, explain how each model learns and fails, and set up honest validation for tabular and time-ordered data.

```mermaid
flowchart LR
    accTitle: Chapter 5: Supervised Learning
    accDescr: Flowchart: 1. Linear Models; 2. Simple Classifiers; 3. Decision Trees; 4. Ensemble Methods; 5. Support Vector Machines; 6. Time Series Forecasting; ...
  S1["1. Linear Models"] --> S2["2. Simple Classifiers"]
  S2 --> S3["3. Decision Trees"]
  S3 --> S4["4. Ensemble Methods"]
  S4 --> S5["5. Support Vector Machines"]
  S5 --> S6["6. Time Series Forecasting"]
  S6 --> S7["7. Nice to Know"]
  S1 --- K1["Loss, normal equation, gradient descent<br/>Ridge, Lasso, logistic regression, GLMs"]
  S2 --- K2["k-NN distance and scaling<br/>Naive Bayes, Laplace smoothing"]
  S3 --- K3["Gini and entropy, greedy CART<br/>Pruning, high variance"]
  S4 --- K4["Bagging, Random Forest<br/>Gradient boosting: XGBoost, LightGBM, CatBoost"]
  S5 --- K5["Margin and support vectors<br/>Kernel trick, C and gamma"]
  S6 --- K6["Stationarity, ARIMA<br/>Lag features, walk-forward validation"]
  S7 --- K7["Survival, quantiles, calibration<br/>Multi-label, ordinal, online"]
```

<figure class="dg">
<svg viewBox="0 0 520 310" role="img" aria-label="Chapter 5 map: Linear models leads to SVMs, Time series and Nice to know. Decision trees leads to Ensembles, which leads to Time series. k-NN and Naive Bayes stands on its own."><title>Chapter 5 map: Linear models leads to SVMs, Time series and Nice to know. Decision trees leads to Ensembles, which leads to Time series. k-NN and Naive Bayes stands on its own.</title><desc>Numbers give the reading order; each arrow points from a section to a section that builds on it.</desc>
<defs><marker id="b0500a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="24" y="30" width="144" height="46" rx="5"/>
<text x="96" y="49.9" text-anchor="middle">1 Linear models</text>
<text class="s m" x="96" y="66.2" text-anchor="middle">OLS, Lasso, logit</text>
<rect class="bx" x="188" y="30" width="144" height="46" rx="5"/>
<text x="260" y="49.9" text-anchor="middle">2 k-NN, Bayes</text>
<text class="s m" x="260" y="66.2" text-anchor="middle">scaling, smoothing</text>
<rect class="bxa" x="352" y="30" width="144" height="46" rx="5"/>
<text x="424" y="49.9" text-anchor="middle">3 Trees</text>
<text class="s m" x="424" y="66.2" text-anchor="middle">Gini, CART</text>
<rect class="bx" x="24" y="140" width="144" height="46" rx="5"/>
<text x="96" y="159.9" text-anchor="middle">5 SVMs</text>
<text class="s m" x="96" y="176.2" text-anchor="middle">margin, kernels</text>
<rect class="bx" x="188" y="140" width="144" height="46" rx="5"/>
<text x="260" y="159.9" text-anchor="middle">6 Time series</text>
<text class="s m" x="260" y="176.2" text-anchor="middle">lags, walk-forward</text>
<rect class="bx" x="352" y="140" width="144" height="46" rx="5"/>
<text x="424" y="159.9" text-anchor="middle">4 Ensembles</text>
<text class="s m" x="424" y="176.2" text-anchor="middle">bagging, boosting</text>
<rect class="bx" x="24" y="250" width="144" height="46" rx="5"/>
<text x="96" y="269.9" text-anchor="middle">7 Nice to know</text>
<text class="s m" x="96" y="286.2" text-anchor="middle">GLMs, survival</text>
<path class="la" d="M96,76 V138" marker-end="url(#b0500a)"/>
<path class="la" d="M24,53 H12 V273 H22" marker-end="url(#b0500a)"/>
<path class="la" d="M150,76 L206,138" marker-end="url(#b0500a)"/>
<path class="la" d="M424,76 V138" marker-end="url(#b0500a)"/>
<path class="la" d="M352,163 H334" marker-end="url(#b0500a)"/>
</svg>
<figcaption>Numbers give the reading order; each arrow points from a section to a section that builds on it.</figcaption>
</figure>
