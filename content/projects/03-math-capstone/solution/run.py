"""Run every milestone on California Housing; write results/results.json and four figures.

Usage: python run.py [path/to/housing.csv]
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import bayes
import data
import inference
import models
import probability
import structure

OUT = pathlib.Path(__file__).resolve().parent / "results"


def main(path):
    OUT.mkdir(exist_ok=True)
    X, y = data.load(path)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data.split(X, y)

    Ztr = data.standardize(Xtr, Xtr)
    Zva = data.standardize(Xtr, Xva)
    Zte = data.standardize(Xtr, Xte)
    A, Ava, Ate = models.add_intercept(Ztr), models.add_intercept(Zva), models.add_intercept(Zte)
    rmse = lambda D, t, w: float(np.sqrt(models.mse(D, t, w)))
    out = {"n": len(y), "d": X.shape[1], "target_at_cap": int((y == y.max()).sum())}

    # ---------------- M1: structure ----------------
    scores, var, V = structure.pca(Ztr)
    k = structure.k_for(var)
    eig = np.sort(np.linalg.eigvalsh(np.cov(Ztr, rowvar=False)))[::-1]
    out["m1"] = {"k90": k,
                 "reconstruction_error_k90": float(structure.reconstruction_error(Ztr, scores, V, k)),
                 "max_eig_minus_svd2": float(np.abs(eig - var).max()),
                 "cond_X": float(np.linalg.cond(A)),
                 "cond_XtX": float(np.linalg.cond(A.T @ A))}
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(np.arange(1, len(var) + 1), np.cumsum(var) / var.sum(), "o-")
    ax.axhline(0.9, ls="--", c="grey")
    ax.axvline(k, ls=":", c="grey")
    ax.set(xlabel="components kept", ylabel="cumulative variance", title=f"M1: {k} components reach 90%")
    fig.tight_layout()
    fig.savefig(OUT / "m1_scree.png", dpi=120)

    # ---------------- M2: models ----------------
    w_ne, w_qr = models.ols_normal(A, ytr), models.ols_qr(A, ytr)
    grad_err = models.grad_check(lambda w: models.mse(A, ytr, w),
                                 lambda w: models.mse_grad(A, ytr, w), np.zeros(A.shape[1]))
    w_gd = models.gradient_descent(A, ytr)
    lams = np.logspace(-3, 3, 13)
    cv = models.cv_ridge(A, ytr, lams)
    lam = lams[cv.argmin()]
    Ae, Aeva = models.add_intercept(models.expand(Ztr)), models.add_intercept(models.expand(Zva))
    Aete = models.add_intercept(models.expand(Zte))
    lams_e = np.logspace(-2, 4, 13)
    cv_e = models.cv_ridge(Ae, ytr, lams_e)
    lam_e = lams_e[cv_e.argmin()]
    w_base, w_alt = models.ridge(A, ytr, lam), models.ridge(Ae, ytr, lam_e)
    out["m2"] = {"max_abs_normal_minus_qr": float(np.abs(w_ne - w_qr).max()),
                 "grad_check": float(grad_err),
                 "max_abs_qr_minus_gd": float(np.abs(w_qr - w_gd).max()),
                 "lambda": float(lam), "val_rmse_base": rmse(Ava, yva, w_base),
                 "lambda_expanded": float(lam_e), "val_rmse_expanded": rmse(Aeva, yva, w_alt)}

    # ---------------- M3: likelihood, information ----------------
    resid = ytr - A @ w_qr
    mu_r, var_mle = probability.gaussian_mle(resid)
    var_unb = resid @ resid / (len(ytr) - A.shape[1])
    se = probability.coef_se(A, resid)
    crlb = np.sqrt(np.diag(np.linalg.inv(probability.fisher_info(A, var_mle))))
    rng = np.random.default_rng(0)
    boots = np.array([models.ols_qr(A[i], ytr[i])
                      for i in (rng.integers(0, len(ytr), len(ytr)) for _ in range(200))])
    out["m3"] = {"sigma2_mle": float(var_mle), "sigma2_unbiased": float(var_unb),
                 "loglik": float(probability.gaussian_loglik(ytr, A @ w_qr, var_mle)),
                 "entropy_nats": float(probability.gaussian_entropy(var_mle)),
                 "kl_train_test_gaussian": float(probability.gaussian_kl(ytr.mean(), ytr.var(), yte.mean(), yte.var())),
                 "kl_train_test_hist": float(probability.hist_kl(ytr, yte)),
                 "se_fisher_medinc": float(se[1]), "crlb_medinc": float(crlb[1]),
                 "se_bootstrap_medinc": float(boots[:, 1].std(ddof=1))}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
    ax1.hist(resid, bins=50, density=True, alpha=0.6)
    grid = np.linspace(resid.min(), resid.max(), 200)
    ax1.plot(grid, stats.norm.pdf(grid, mu_r, np.sqrt(var_mle)), "r-")
    ax1.set(title="M3: residuals vs Gaussian MLE", xlabel="residual ($100k)")
    stats.probplot(resid, plot=ax2)
    ax2.set_title("M3: normal Q-Q")
    fig.tight_layout()
    fig.savefig(OUT / "m3_residuals.png", dpi=120)

    # ---------------- M4: Bayes ----------------
    p = A.shape[1]
    m0, V0, a0, b0 = np.zeros(p), np.eye(p) * 100, 1.0, 1.0
    m, V, a, b = bayes.nig(A, ytr, m0, V0, a0, b0)
    beta, sigma2 = bayes.draws(m, V, a, b, seed=0)
    ci = np.quantile(beta, [0.025, 0.975], axis=0)
    rng = np.random.default_rng(1)
    pred = Ate @ beta.T + np.sqrt(sigma2) * rng.standard_normal((len(Ate), len(sigma2)))
    lo, hi = np.quantile(pred, 0.025, axis=1), np.quantile(pred, 0.975, axis=1)
    p2 = Ae.shape[1]
    out["m4"] = {"posterior_mean_medinc": float(m[1]),
                 "credible95_medinc": [float(ci[0, 1]), float(ci[1, 1])],
                 "ols_medinc": float(w_qr[1]), "ols_se_medinc": float(se[1]),
                 "predictive_coverage": float(np.mean((yte >= lo) & (yte <= hi))),
                 "log_evidence_base": float(bayes.log_evidence(A, ytr, m0, V0, a0, b0)),
                 "log_evidence_expanded": float(bayes.log_evidence(Ae, ytr, np.zeros(p2), np.eye(p2) * 100, 1.0, 1.0))}
    fig, ax = plt.subplots(figsize=(6, 3.2))
    j = np.arange(1, p)
    ax.errorbar(j - 0.1, w_qr[1:], yerr=1.96 * se[1:], fmt="o", label="OLS 95% CI", capsize=3)
    ax.errorbar(j + 0.1, m[1:], yerr=[m[1:] - ci[0, 1:], ci[1, 1:] - m[1:]], fmt="s", label="Bayes 95% credible", capsize=3)
    ax.axhline(0, c="grey", lw=0.8)
    ax.set(xticks=j, xticklabels=data.FEATURES, ylabel="standardized coefficient", title="M4: OLS vs posterior")
    ax.tick_params(axis="x", rotation=40)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "m4_coefficients.png", dpi=120)

    # ---------------- M5: inference and decision ----------------
    fit_base = lambda xt, yt, xe: xe @ models.ridge(xt, yt, lam)
    fit_alt = lambda xt, yt, xe: (models.add_intercept(models.expand(xe[:, 1:]))
                                 @ models.ridge(models.add_intercept(models.expand(xt[:, 1:])), yt, lam_e))
    diffs = inference.repeated_holdout(A, ytr, fit_base, fit_alt, seed=1)
    t_stat, p_t = stats.ttest_1samp(diffs, 0)
    rng = np.random.default_rng(2)
    ci_diff = inference.bootstrap_ci(diffs, rng)
    tstat = w_qr / se
    pvals = 2 * stats.t.sf(np.abs(tstat[1:]), df=len(ytr) - p)
    out["m5"] = {"diff_mse_mean": float(diffs.mean()),
                 "t": float(t_stat), "p_t": float(p_t),
                 "p_signflip": inference.sign_flip_p(diffs, rng),
                 "cohens_d": inference.cohens_d(diffs),
                 "bootstrap95": [float(ci_diff[0]), float(ci_diff[1])],
                 "power_at_observed": inference.power(diffs.mean(), diffs.std(ddof=1), len(diffs)),
                 "pairs_for_80pct": inference.n_for_power(diffs.mean(), diffs.std(ddof=1)),
                 "test_rmse_base": rmse(Ate, yte, w_base),
                 "test_rmse_expanded": rmse(Aete, yte, w_alt),
                 "bh_rejected": int((inference.bh(pvals) <= 0.05).sum()),
                 "bonferroni_rejected": int((pvals <= 0.05 / len(pvals)).sum())}
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.plot(np.ones_like(diffs) * 0, diffs, "o", alpha=0.7)
    ax.axhline(0, c="k", lw=0.8)
    ax.axhline(diffs.mean(), c="r", ls="--", label="mean")
    ax.set(xticks=[], ylabel="MSE base - MSE expanded", title="M5: ten paired holdout differences")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "m5_paired.png", dpi=120)

    (OUT / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/housing.csv")
