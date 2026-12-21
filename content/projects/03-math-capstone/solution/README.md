# Reference solution

Every done-check from the guide is an assert here, and `run.py` reproduces `results/results.json` and the four figures.

From the project root (`content/projects/03-math-capstone`):

```bash
python download_data.py
python solution/tests.py     # PASS m0_split ... PASS m5_inference
python solution/run.py       # writes solution/results/
```

| File | Milestone |
|---|---|
| `data.py` | M0: loader, split, standardization |
| `structure.py` | M1: covariance, eigen, SVD, PCA, k for 90% |
| `models.py` | M2: normal equations, QR, gradient check, GD, ridge, CV, expansion |
| `probability.py` | M3: MLE, log-likelihood, entropy, KL, Fisher |
| `bayes.py` | M4: NIG posterior, draws, log evidence |
| `inference.py` | M5: paired holdout, tests, bootstrap, power, BH |
| `run.py`, `tests.py` | M6: the numbers, the figures, the done-checks |

The short version of the result: the expanded model has a lower validation and test RMSE (0.601 vs 0.666, 0.619 vs 0.692) and a huge Bayes factor in its favour, but the ten paired holdout differences are inconclusive (mean -0.019, p = 0.55, 95% interval [-0.075, 0.035], power 9%). The decision rule says pilot, not deploy. The full discussion is in the guide's reference-solution page.

Needs only `numpy`, `pandas`, `matplotlib` and `scipy`.
