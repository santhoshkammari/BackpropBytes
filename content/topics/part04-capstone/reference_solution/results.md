# Reference solution results

`bank-full.csv`: 45211 rows x 17 columns, 5289 subscriptions (11.7%), 0 duplicate rows, 0 missing cells.
Chronological split: train 27126, validation 9042, test 9043 rows.
Positive rate: train 5.0%, validation 11.8%, test 31.6%.

## Leakage ablation (logistic regression, time-ordered CV on train)

| features | cv_roc_auc | cv_std | cv_ap |
|---|---|---|---|
| without duration | 0.535 | 0.046 | 0.066 |
| with duration | 0.912 | 0.051 | 0.483 |

## Model zoo on the training rows: random CV vs time-ordered CV

| model | random_cv_auc | random_cv_std | time_cv_auc | time_cv_std | random_cv_ap | time_cv_ap |
|---|---|---|---|---|---|---|
| random forest | 0.626 | 0.017 | 0.523 | 0.009 | 0.111 | 0.063 |
| hist gradient boosting | 0.624 | 0.007 | 0.514 | 0.025 | 0.118 | 0.059 |
| logistic | 0.615 | 0.011 | 0.535 | 0.046 | 0.105 | 0.066 |
| logistic (balanced) | 0.615 | 0.012 | 0.514 | 0.038 | 0.104 | 0.060 |
| decision tree | 0.603 | 0.009 | 0.511 | 0.027 | 0.092 | 0.059 |
| naive bayes | 0.580 | 0.017 | 0.504 | 0.044 | 0.079 | 0.059 |
| kNN (k=25) | 0.567 | 0.010 | 0.508 | 0.004 | 0.068 | 0.058 |
| dummy (prior) | 0.500 | 0.000 | 0.500 | 0.000 | 0.050 | 0.055 |

## Validation rows (used to choose the model and the cut-off)

| model | roc_auc | ap | ap_lift | accuracy | brier |
|---|---|---|---|---|---|
| logistic (balanced) | 0.620 | 0.162 | 1.377 | 0.475 | 0.273 |
| logistic | 0.617 | 0.161 | 1.362 | 0.882 | 0.104 |
| random forest | 0.600 | 0.155 | 1.311 | 0.874 | 0.131 |
| naive bayes | 0.597 | 0.155 | 1.319 | 0.777 | 0.208 |
| hist gradient boosting | 0.580 | 0.146 | 1.241 | 0.882 | 0.107 |
| decision tree | 0.560 | 0.136 | 1.157 | 0.514 | 0.226 |
| kNN (k=25) | 0.535 | 0.130 | 1.101 | 0.882 | 0.109 |
| dummy (prior) | 0.500 | 0.118 | 1.000 | 0.882 | 0.109 |

## Boosting tuning on the validation rows

| learning_rate | leaves | val_roc_auc | val_ap |
|---|---|---|---|
| 0.030 | 31 | 0.589 | 0.153 |
| 0.060 | 31 | 0.580 | 0.146 |
| 0.030 | 15 | 0.576 | 0.150 |
| 0.060 | 15 | 0.574 | 0.145 |

## Final model on the untouched test rows (last 20%, later in time)

| model | roc_auc | ap | ap_lift | accuracy | brier | prevalence | prec_at_20 | recall_at_20 |
|---|---|---|---|---|---|---|---|---|
| logistic | 0.675 | 0.446 | 1.411 | 0.675 | 0.271 | 0.316 | 0.507 | 0.321 |
95% bootstrap interval, 500 resamples: ROC-AUC 0.664 to 0.686, AP 0.432 to 0.463

## Ranking at a call-centre capacity (test rows)

| capacity | calls | precision | lift |
|---|---|---|---|
| 5% | 452 | 0.412 | 1.303 |
| 10% | 904 | 0.454 | 1.436 |
| 20% | 1808 | 0.507 | 1.606 |
| 30% | 2712 | 0.494 | 1.564 |
| 50% | 4521 | 0.435 | 1.378 |

## Cut-off from expected value, chosen on validation, scored on test

| value_per_conversion | cost_per_call | threshold | calls | realised_profit |
|---|---|---|---|---|
| 20 | 5 | 0.250 | 634 | 2110 |
| 40 | 5 | 0.130 | 1005 | 13535 |
| 100 | 5 | 0.050 | 4053 | 162835 |
| 100 | 1 | 0.010 | 8364 | 268936 |

## Calibration on test (ten bins)

| bin | n | predicted | observed |
|---|---|---|---|
| 0.00-0.01 | 905 | 0.008 | 0.124 |
| 0.01-0.02 | 904 | 0.018 | 0.188 |
| 0.02-0.03 | 904 | 0.028 | 0.192 |
| 0.03-0.04 | 904 | 0.035 | 0.208 |
| 0.04-0.05 | 904 | 0.042 | 0.269 |
| 0.05-0.05 | 905 | 0.050 | 0.303 |
| 0.05-0.07 | 904 | 0.061 | 0.392 |
| 0.07-0.09 | 904 | 0.080 | 0.468 |
| 0.09-0.14 | 904 | 0.110 | 0.562 |
| 0.14-0.83 | 905 | 0.457 | 0.453 |

Expected calibration error: 0.228

## Permutation importance, summed back to source columns (validation sample)

| source | importance |
|---|---|
| days_since_contact | 0.054 |
| poutcome | 0.023 |
| previous | 0.009 |
| month | 0.007 |
| education | 0.004 |
| balance | 0.004 |
| day | 0.003 |
| housing | 0.003 |
| loan | 0.001 |
| contact | 0.000 |

## Unsupervised view: k-means segments in the test rows

| cluster | n | subscribed | age | balance | campaign |
|---|---|---|---|---|---|
| 0 | 2820 | 0.245 | 31.821 | 964.747 | 2.057 |
| 1 | 4427 | 0.366 | 41.611 | 1629.008 | 2.083 |
| 2 | 1601 | 0.302 | 56.774 | 1395.912 | 2.071 |
| 3 | 173 | 0.329 | 45.618 | 16376.202 | 1.983 |
| 4 | 22 | 0.136 | 41.000 | 840.727 | 11.364 |
