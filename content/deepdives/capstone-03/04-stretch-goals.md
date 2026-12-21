# Stretch goals

Optional, not scored in the 100 points. Each one takes the same data and pushes one part-03 idea to where it stops being a textbook exercise. Pick one, finish it, and add a section to the memo. Half-finished extras are worse than none: only leave in what passes its done-check.

| | Goal | Part-03 idea it stresses | Done-check |
|---|---|---|---|
| S1 | Causal effect of a treatment | Causality: graphs, confounding, propensity scores | Covariate balance improves (all standardized mean differences < 0.1) and three estimators agree in sign |
| S2 | Logistic regression by IRLS | GLMs, calculus, optimization | The analytic gradient matches central differences (< 1e-6) and IRLS converges in under 10 iterations |
| S3 | EM for the missing bedrooms | Estimation, likelihood, latent variables | Log-likelihood increases every iteration and the downstream coefficient moves by a stated amount |
| S4 | Spatial block bootstrap | Probability, dependence, inference | The block bootstrap SE is reported next to the iid one with a design effect |

## S1 · A causal question

Correlation is not causation, and the dataset is a good place to feel why. Define a treatment, for example *coastal* (`longitude < -121.5`) or *older than the median house age*, and an outcome, `median_house_value`.

1. Draw the assumed graph: treatment, outcome, and the observed confounders (income, population, location). Say which arrows you are assuming and which you cannot check.
2. Estimate the naive difference in means, a regression-adjusted effect (treatment coefficient with confounders in the model), and a propensity-score weighted effect (fit a logistic propensity model, weight by `1/e` and `1/(1-e)`).
3. Check balance before and after weighting: standardized mean difference for each covariate.
4. Bootstrap the ATE and report an interval.

**Done-check:** all post-weighting standardized differences are below 0.1, the three estimates point the same way, and the memo states one assumption that would flip the conclusion. Overlap matters too: report how many treated rows have propensity below 0.05.

## S2 · Logistic regression by IRLS

Turn the regression into a classifier: `y = 1` if the district is in the top half of house value. Write the logistic log-likelihood and its gradient and Hessian yourself, then fit by iteratively reweighted least squares (Newton's method):

```
beta <- beta + (X' W X)^-1 X' (y - p),   W = diag(p(1-p))
```

Report coefficients, standard errors from the final Hessian, deviance, and AIC. Compare with plain gradient ascent on the same log-likelihood, and with a hand-rolled confusion matrix at threshold 0.5.

**Done-check:** gradient check passes, IRLS converges quadratically (the last step's change is many orders smaller than the first), and the deviance equals `-2 * loglik` exactly. Bonus: separate perfectly by adding a feature that leaks the label, and explain the non-convergence.

## S3 · EM for the 207 missing bedrooms

`total_bedrooms` is missing in 207 rows. Median imputation is what the starter does; EM is what a statistician does.

1. Model the columns `(total_rooms, total_bedrooms, households, population)` as a multivariate Gaussian with missing entries.
2. E-step: for each row with a missing value, compute the conditional expectation and covariance given the observed entries.
3. M-step: recompute mean and covariance from the filled-in second moments.
4. Iterate until the log-likelihood stops growing. Then rerun the regression and compare the coefficient on average bedrooms with median imputation.

**Done-check:** the observed-data log-likelihood increases monotonically (print every iteration), the imputed bedrooms are plausible (positive, inside the observed range), and you state how much the downstream coefficient moves. If nothing moves, say that too: it is a real result.

## S4 · Spatial block bootstrap

Census districts are spatially correlated: neighbours look alike. The iid bootstrap treats each row as independent and underestimates the uncertainty of anything location-driven.

1. Take the iid bootstrap standard error of a coefficient from M3.
2. Build blocks (a coarse lat/long grid, or k-means with k around 50) and resample whole blocks with replacement.
3. Report the block bootstrap standard error, the design effect (ratio of variances), and what it implies for the number of independent observations.

**Done-check:** both SEs are reported with the design effect, and a sentence says whether the coefficient's significance survives the honest, larger interval. Try k = 20, 50, 100 to show how the answer depends on the block size, and say why that dependence is itself the finding.

## What earns the extra credit

Not the extra model: the honesty. A stretch goal counts when its done-check passes, its numbers are in `results.json`, and the memo says what it changed about the main conclusion (usually nothing, sometimes everything). If a stretch result contradicts the main decision, the memo leads with the contradiction.
