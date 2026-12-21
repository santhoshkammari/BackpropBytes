# Reference solution

The tested solution lives in [`content/projects/03-math-capstone/solution`](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/projects/03-math-capstone/solution). Every done-check in [Milestones](01-milestones.html) is an assert in `tests.py`, and `run.py` regenerates `results/results.json` and four figures from the raw CSV.

## Files

| File | What it does |
|---|---|
| `data.py` | Loads the CSV, builds the 8 features (`log1p` on rooms, bedrooms, population, occupancy), fills missing bedrooms with the median, splits 60/20/20 with one seed, standardizes with training moments |
| `structure.py` | Covariance, eigendecomposition, SVD, PCA scores, k for 90% variance, reconstruction error |
| `models.py` | OLS by normal equations and QR, analytic gradient + gradient check, gradient descent, ridge with penalized intercept, k-fold CV, the 44-column quadratic expansion |
| `probability.py` | Gaussian MLE, log-likelihood, differential entropy, Gaussian and histogram KL, Fisher information |
| `bayes.py` | Normal-Inverse-Gamma posterior, posterior draws, log marginal likelihood |
| `inference.py` | 5x2 paired holdout, paired tests, sign-flip permutation, bootstrap interval, Cohen's d, power and sample size, Benjamini-Hochberg |
| `run.py` | Runs every milestone and writes `results/results.json` + `m1_scree.png`, `m3_residuals.png`, `m4_coefficients.png`, `m5_paired.png` |
| `tests.py` | One test function per milestone; prints `PASS m0_split` ... `PASS m5_inference` |

Only `numpy`, `pandas`, `matplotlib` and `scipy` are used; the split, PCA, solvers, gradients, ridge, posterior and all tests are hand-written. Run it with any recent Python:

```bash
python download_data.py          # once; writes data/housing.csv (git-ignored)
python tests.py                  # six PASS lines
python run.py                    # prints results.json and writes the figures
```

## The numbers it produces

From `results/results.json` on the full 20,640 rows (60/20/20 split, seed 0):

| Milestone | Quantity | Value |
|---|---|---|
| M1 | Components for 90% variance | 6 of 8 |
| M1 | Reconstruction error at k=6 / full rank | 0.180 / ~1e-16 |
| M1 | `cond(X)` / `cond(X'X)` | 6.41 / 41.07 |
| M1 | Max eigenvalue gap to SVD | 2.2e-15 |
| M2 | Max difference normal equations vs QR | 1.6e-15 |
| M2 | Gradient check (max relative error) | 3.3e-9 |
| M2 | QR vs gradient descent | 8.4e-10 |
| M2 | CV lambda, baseline / expanded | 1.0 / 0.01 |
| M2 | Validation RMSE, baseline / expanded | 0.6663 / 0.6006 |
| M3 | `sigma2` MLE / unbiased | 0.46183 / 0.46217 |
| M3 | Log-likelihood, entropy | -12788.46, 1.033 nats |
| M3 | KL(train, test), Gaussian / histogram | 0.00106 / 0.00450 |
| M3 | SE median income: Fisher / CRLB / bootstrap | 0.00958 / 0.00958 / 0.01438 |
| M4 | Posterior mean vs OLS, median income | 0.82723 vs 0.82723 |
| M4 | 95% credible interval | [0.8080, 0.8456] |
| M4 | Predictive coverage on test | 94.6% |
| M4 | Log evidence, baseline / expanded | -12731.98 / -11312.04 |
| M5 | Mean paired MSE difference (base - expanded) | -0.0186 |
| M5 | Paired t / sign-flip p | 0.546 / 0.549 |
| M5 | Cohen's d, 95% bootstrap interval | -0.198, [-0.0751, 0.0349] |
| M5 | Power at observed effect / pairs for 80% | 0.091 / 200 |
| M5 | Test RMSE, baseline / expanded | 0.6918 / 0.6188 |
| M5 | Rejected coefficients, BH / Bonferroni | 8 / 8 |

## What the numbers say

Three stories disagree, and the memo has to hold all of them.

**The point estimates favour the expanded model.** Validation RMSE drops from 0.666 to 0.601, test RMSE from 0.692 to 0.619, and the log Bayes factor is about 1420 in its favour. The posterior predictive interval covers 94.6% of test rows, so the Gaussian story is at least calibrated.

**The paired design cannot see the difference.** Ten paired differences average -0.019 with a t of -0.63, p = 0.55, and an interval from -0.075 to +0.035 that contains zero. The sign-flip test agrees (p = 0.549). Power at this effect is 9%: the design would need about 200 pairs to reach 80%. A single split shows a 0.07 RMSE win; the paired design says that win is inside the noise of which rows happened to land where.

**The Bayes factor and the paired test answer different questions.** The Bayes factor measures evidence in the training rows under a prior; the paired test measures out-of-sample error differences. A model can be overwhelmingly better in-sample and still not provably better on new rows.

So the reference memo applies the rule it wrote down before opening the test set: deploy only if the interval for the MSE difference lies entirely above zero and both tests give p < 0.05. Neither holds, so the recommendation is **pilot, not deploy**, with the point estimate noted as promising and the sample size named. That is the intended outcome: the project is about making an honest decision, not about producing a winner.

## Deliberate choices

- **The target cap is kept.** 965 rows at 5.00001 are real expensive districts, just censored. Dropping them biases the model against expensive areas; treating them as censored is a stretch goal. The memo states the limitation either way.
- **`log1p` is fixed before any modelling.** It is justified by the feature ranges (average occupancy reaches into the thousands), not by validation performance.
- **The expanded design is the only alternative compared.** One expansion, one lambda grid, both chosen by CV inside training. The memo says so, which keeps the comparison out of garden-of-forking-paths territory.
- **The paired design is Dietterich's 5x2 idea in miniature.** Five random 50/50 splits, each used both ways, so each difference is measured on the same rows in both directions.

## Where a submission usually goes wrong

The reference solution is not the only valid one. It is one worked path with all the checks visible. If your numbers differ in the third digit they are still right; if your normal-equation and QR answers differ in the first digit, something is wrong with one of them. If your paired p-value is small while your test RMSE win is large, check that the differences are computed as `MSE_base - MSE_expanded` on the same test rows and that the split inside `repeated_holdout` is not reusing the outer test set.
