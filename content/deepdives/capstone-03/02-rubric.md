# Rubric

100 points. Pass at 70, distinction at 90. Half the marks are for the numbers being right and reproducible; the other half are for the reasoning being honest.

| | Criterion | Points | Full marks | Partial credit |
|---|---|---:|---|---|
| M0 | Data discipline | 10 | Correct split, scaling fitted on train only, censoring and missingness documented | 5: split is right but a transform was chosen after seeing validation |
| M1 | Structure | 15 | Eigen and SVD agree to machine precision, k justified by the curve, reconstruction error reported, conditioning explained | 8: PCA runs but k is arbitrary or the reconstruction is not measured |
| M2 | Models | 20 | Three solvers agree, gradient check passes, lambda chosen inside training on shared folds, both models evaluated on validation | 10: only one solver, or lambda tuned on validation |
| M3 | Likelihood and information | 15 | MLE vs unbiased derived, entropy and KL computed, Fisher and bootstrap standard errors compared and explained | 8: numbers copied from a library with no comparison |
| M4 | Bayes | 15 | Correct NIG update, credible interval, predictive coverage in range, marginal likelihood for both models | 8: posterior plotted but never checked against OLS or coverage |
| M5 | Inference and decision | 20 | Paired design, two agreeing tests, effect size, interval, power, multiple-testing correction, rule applied | 10: one test on one split, no interval |
| M6 | Memo and reproduction | 5 | One page, every number traceable to `results.json`, limitations stated | 2: a notebook dump or unverifiable numbers |

## Red flags (a submission with any of these fails)

- **Leakage.** Scaling, imputing or choosing features before the split, or fitting anything on the test rows.
- **Test-set tuning.** Changing a feature, lambda or component count after opening the test set.
- **One-split significance.** Claiming a win from a lower RMSE on one split, with no paired design and no interval.
- **Garden of forking paths.** Trying many expansions or priors and reporting only the winner, without saying how many were tried.
- **Numbers with no path.** A result in the memo that does not appear in `results.json`, or a figure produced by hand.
- **Confusing intervals.** Saying "95% probability the true value is in this interval" about a confidence interval.
- **In-sample evidence.** Reporting training R² or training log-likelihood as if it settled the question.

## What a 90+ looks like

- The done-checks are asserts, and `python tests.py` prints one PASS per milestone.
- The memo states the decision rule, applies it, and reports a result that is inconvenient for the fancier model if that is what the evidence says.
- At least one place where two valid methods disagree (Fisher vs bootstrap standard error, Bayes factor vs predictive error, validation vs paired holdout) is named and explained rather than hidden.
- The capped target is handled on purpose, not by accident.

## Self-check before you submit

1. `python tests.py` passes from a clean checkout.
2. `python run.py` prints the same `results.json` twice in a row.
3. Every number in `memo.md` can be found with `grep` in `results.json`.
4. The test set was used exactly once, and you can say where.
5. You can draw the ten paired differences from memory. If not, the decision is not yours yet.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Rubric weights: M0 10, M1 15, M2 20, M3 15, M4 15, M5 20, M6 5 points.">
<text class="h" x="20" y="24">Where the 100 points sit</text>
<text class="s m" x="20" y="56">M0</text><rect class="bxa" x="60" y="44" width="150" height="16"/><text class="s" x="220" y="56">10</text>
<text class="s m" x="20" y="86">M1</text><rect class="bxa" x="60" y="74" width="225" height="16"/><text class="s" x="295" y="86">15</text>
<text class="s m" x="20" y="116">M2</text><rect class="bxa" x="60" y="104" width="300" height="16"/><text class="s" x="370" y="116">20</text>
<text class="s m" x="20" y="146">M3</text><rect class="bxa" x="60" y="134" width="225" height="16"/><text class="s" x="295" y="146">15</text>
<text class="s m" x="20" y="176">M4</text><rect class="bxa" x="60" y="164" width="225" height="16"/><text class="s" x="295" y="176">15</text>
<text class="s m" x="20" y="206">M5</text><rect class="bxa" x="60" y="194" width="300" height="16"/><text class="s" x="370" y="206">20</text>
<text class="s m" x="20" y="236">M6</text><rect class="bxa" x="60" y="224" width="75" height="16"/><text class="s" x="145" y="236">5</text>
<text class="s m" x="20" y="268">M2 and M5 carry the most weight: the fit and the decision.</text>
</svg>
<figcaption>The model and the decision are worth 40 of 100; a beautiful plot earns nothing on its own.</figcaption>
</figure>
