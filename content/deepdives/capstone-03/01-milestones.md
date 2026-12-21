# Milestones

Seven milestones, each with an artifact and a **done-check** you can assert in `tests.py`. A milestone is done when the check passes on real output, not when the code runs. Times assume you have read the part's topics.

| | Milestone | Artifact | Done-check (assert this) | Time |
|---|---|---|---|---|
| M0 | Data card and one split | `data.py`, `results/data_card.json` | Shapes are `(12384, 8)`, `(4128, 8)`, `(4128, 8)`; no row index appears twice; the scaler's mean on the training rows is 0; the cap count is 965 | 1 h |
| M1 | Structure | `structure.py`, scree + loadings | `max(abs(eigenvalues - s**2/(n-1))) < 1e-10`; full-rank reconstruction error `< 1e-12`; k for 90% variance reported | 2 h |
| M2 | Models | `models.py`, model comparison | `max(abs(w_normal - w_qr)) < 1e-8`; gradient check `< 1e-6`; gradient descent within `1e-6` of QR on the same loss | 3 h |
| M3 | Likelihood and information | `probability.py`, entropy report | `sigma2_mle == RSS/n`; `KL(p, p) == 0`; Fisher standard error equals the OLS one when both use the MLE variance | 2 h |
| M4 | Bayes | `bayes.py`, coverage table | 95% credible intervals cover 93–97% of held-out rows; posterior mean matches OLS under a weak prior; log evidence is finite for both models | 2 h |
| M5 | Inference and decision | `inference.py`, ten paired differences | Two tests agree in direction and within 0.02 in p; a 95% bootstrap interval is reported; power at the observed effect is stated | 2 h |
| M6 | Memo and reproduction | `memo.md`, `results.json` | A fresh copy runs `python run.py` and prints the same JSON; every memo number appears in it | 1 h |

## M0 · Data card and one split

Load the CSV, then write down, before modelling: row count, feature ranges, missing counts, how many target values sit at the cap, and the two censored columns. Decide and record what you do with capped rows and missing bedrooms. Then split 60/20/20 with one seed, and standardize with the **training** means and standard deviations only.

The classic leak is scaling or imputing before the split. Another is using validation rows to choose a transformation. The starter's `log1p` is fixed in advance for that reason.

## M1 · Structure

Standardize the training rows. Compute the covariance matrix, its eigendecomposition, and the SVD of the centred matrix; show they agree. Keep enough components for 90% of the variance and reconstruct the data from them.

Report:

- The scree plot and the cumulative variance curve, with the 90% line.
- The loadings of the first two components, in plain words ("the first component is income and the coast").
- The relative Frobenius reconstruction error at k = 90% and at full rank.
- `cond(X)` and `cond(X'X)`: why is the second roughly the square of the first?

**Done-check:** the eigenvalue gap to the SVD is at machine precision, the full-rank reconstruction is exact to `1e-12`, and the k you keep is justified by the curve, not by a round number.

## M2 · Models

Three routes to the same least-squares answer, then one regularized model:

1. Normal equations: solve `(X'X) w = X'y`.
2. QR: `X = QR`, then `R w = Q'y`.
3. Gradient descent on `MSE(w) = ||Xw - y||^2 / n`, with a hand-written gradient.

Check the analytic gradient against central differences: the largest relative error should be below `1e-6`. Compare the three solutions. On this standardized design they agree closely; say what would happen to the normal equations if the columns were nearly collinear.

Then ridge: `(X'X + lambda P) w = X'y`, with `P` the identity except for the intercept. Choose `lambda` by 5-fold cross-validation **inside the training rows**, on the same folds for every candidate. Repeat for the expanded design (8 columns become 44: squares and pairwise products). Evaluate both on validation.

**Done-check:** the three solvers agree, the gradient check passes, and lambda was never chosen on validation or test.

## M3 · Likelihood and information

For the least-squares fit:

- The Gaussian MLE of `sigma^2` divides the residual sum of squares by `n`; the unbiased estimate divides by `n - p`. Report both and the ratio.
- The log-likelihood, the differential entropy of the fitted Gaussian, and the KL divergence from the training target distribution to the validation one (a Gaussian fit and a histogram estimate; they should agree in size, not exactly).
- Fisher information `X'X / sigma^2`. Its inverse's diagonal gives the Cramér-Rao bound; compare it to the OLS standard errors and to a bootstrap standard error.

**Done-check:** the MLE formula holds exactly, `KL(p || p) = 0`, and the three standard errors are on the page with a sentence explaining any gap (the CRLB assumes homoskedastic Gaussian noise; the bootstrap does not).

## M4 · Bayes

Put a conjugate Normal-Inverse-Gamma prior on `(w, sigma^2)`:

```
w | sigma^2 ~ N(m0, sigma^2 V0)
sigma^2     ~ InvGamma(a0, b0)
```

Derive and implement the posterior. Report the posterior mean, the 95% credible interval for median income, and the posterior predictive interval on the validation rows. Also compute the log marginal likelihood for the baseline and expanded models, and the log Bayes factor between them.

**Done-check:** with a weak prior the posterior mean matches OLS; the credible interval matches the OLS confidence interval (different sentence, nearly the same number); predictive coverage on validation is between 93% and 97%. If the Bayes factor and the predictive comparison disagree, that is a finding: explain that a Bayes factor measures evidence in the training data, not out-of-sample error.

## M5 · Inference and decision

The question is not "which RMSE is smaller" but "is the difference bigger than split noise". Use a paired design: five 50/50 splits, each used both ways, giving ten paired differences in mean squared error (baseline minus expanded).

For the ten differences compute:

- The paired t-test, and a sign-flip permutation test (under the null each pair's sign is exchangeable). They should agree.
- Cohen's d, and a 95% bootstrap interval for the mean difference.
- The power of this design at the observed effect, and the number of pairs needed for 80% power.

Then the many-tests problem: test the 8 coefficients, and compare Benjamini-Hochberg with Bonferroni at 5%.

Write the decision rule **before** looking at the test set, for example: *deploy only if the 95% interval for the MSE difference lies entirely above zero and both tests give p < 0.05; otherwise pilot or stop.* Open the test set once, report its RMSE for both models, and apply the rule.

**Done-check:** ten paired numbers, two tests, one interval, one power statement, and a recommendation that follows from the rule even if you dislike the answer.

## M6 · Memo and reproduction

One page for a busy manager:

- The question, in one sentence.
- The answer, in one sentence, with the interval.
- Three numbers that carry the answer.
- What would change your mind.
- Four figures and one table.
- Limitations: capped target, one census year, correlation is not causation, the paired design is small.

**Done-check:** from a clean copy, `python download_data.py && python tests.py && python run.py` reproduces `results.json`; every number in the memo is in that file.

## Order and dependencies

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Dependencies: M0 feeds M1 and M2; M2 feeds M3 and M5; M3 feeds M4; M4 and M5 feed M6.">
<defs><marker id="p503c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">What must exist before what</text>
<rect class="bxa" x="180" y="40" width="120" height="34" rx="6"/><text x="240" y="62" text-anchor="middle">M0 split</text>
<rect class="bx" x="60" y="110" width="120" height="34" rx="6"/><text x="120" y="132" text-anchor="middle">M1 structure</text>
<rect class="bx" x="300" y="110" width="120" height="34" rx="6"/><text x="360" y="132" text-anchor="middle">M2 model</text>
<path class="ln" d="M220,74 L130,108" marker-end="url(#p503c)"/>
<path class="ln" d="M260,74 L350,108" marker-end="url(#p503c)"/>
<rect class="bx" x="180" y="180" width="120" height="34" rx="6"/><text x="240" y="202" text-anchor="middle">M3 likelihood</text>
<rect class="bx" x="360" y="180" width="110" height="34" rx="6"/><text x="415" y="202" text-anchor="middle">M5 decision</text>
<path class="ln" d="M340,144 L260,178" marker-end="url(#p503c)"/>
<path class="ln" d="M380,144 L410,178" marker-end="url(#p503c)"/>
<rect class="bx" x="180" y="248" width="120" height="34" rx="6"/><text x="240" y="270" text-anchor="middle">M4 Bayes</text>
<path class="ln" d="M240,214 V246" marker-end="url(#p503c)"/>
<path class="lo" d="M300,265 H440 V216" marker-end="url(#p503c)"/>
<text class="s m" x="20" y="292">M1 is independent of M2; the memo waits for both stories.</text>
</svg>
<figcaption>Structure and model can run in parallel; Bayes needs the likelihood; the decision needs the model; the memo needs everything.</figcaption>
</figure>
