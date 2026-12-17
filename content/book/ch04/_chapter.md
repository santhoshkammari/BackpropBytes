# Chapter 4: ML Fundamentals & Core Concepts

This chapter covers what happens when a model learns: the kinds of ML, the end-to-end workflow, bias and variance, honest evaluation, model selection, optimization, and the scikit-learn API.
After it, you can frame an ML problem, pick and tune a model, measure it with the right metric, and spot overfitting and data leakage before they reach production.

```mermaid
flowchart LR
  S1["1. ML Overview and Workflow"] --> S2["2. Bias-Variance and Overfitting"]
  S2 --> S3["3. Cross-Validation"]
  S3 --> S4["4. Evaluation Metrics"]
  S4 --> S5["5. Model Selection"]
  S5 --> S6["6. ML Optimization"]
  S6 --> S7["7. Scikit-learn"]
  S7 --> S8["8. Nice to Know"]
  S1 -.- K1["Three families, inductive bias, data leakage"]
  S2 -.- K2["Bias, variance, noise; regularization; double descent"]
  S3 -.- K3["Stratified, time series, group, nested CV"]
  S4 -.- K4["Precision, recall, ROC and PR-AUC, calibration"]
  S5 -.- K5["Baselines, Optuna, AIC and BIC, SHAP"]
  S6 -.- K6["SGD, momentum, AdamW, schedules, clipping"]
  S7 -.- K7["fit, predict, transform; Pipeline; ColumnTransformer"]
  S8 -.- K8["Curse of dimensionality, PAC, conformal prediction"]
```
