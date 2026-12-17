# Chapter 5: Supervised Learning

This chapter covers the main supervised learning models: linear and logistic regression, k-NN and Naive Bayes, decision trees, tree ensembles, SVMs, and time series forecasting, plus special targets like counts, survival times and ordered classes.
After it, you can pick a sensible baseline, explain how each model learns and fails, and set up honest validation for tabular and time-ordered data.

```mermaid
flowchart LR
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
