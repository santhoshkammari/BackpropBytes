"""Every milestone's done-check as an assert. Run: python tests.py"""
import numpy as np

import bayes
import data
import inference
import models
import probability
import structure


def m0_split():
    X, y = np.arange(200.0).reshape(100, 2), np.arange(100.0)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data.split(X, y)
    assert (len(ytr), len(yva), len(yte)) == (60, 20, 20)
    assert not set(ytr) & set(yte)
    Z = data.standardize(Xtr, Xtr)
    assert np.allclose(Z.mean(0), 0) and np.allclose(Z.std(0), 1)


def m1_structure():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((500, 6)) @ rng.standard_normal((6, 6))
    Z -= Z.mean(0)
    scores, var, V = structure.pca(Z)
    assert np.allclose(np.sort(np.linalg.eigvalsh(np.cov(Z, rowvar=False)))[::-1], var)
    assert structure.reconstruction_error(Z, scores, V, 6) < 1e-12
    assert structure.k_for(var, 0.9) <= 6


def m2_models():
    rng = np.random.default_rng(0)
    X = models.add_intercept(rng.standard_normal((500, 4)))
    y = X @ rng.standard_normal(5) + rng.standard_normal(500)
    assert np.allclose(models.ols_normal(X, y), models.ols_qr(X, y), atol=1e-10)
    err = models.grad_check(lambda w: models.mse(X, y, w), lambda w: models.mse_grad(X, y, w), np.zeros(5))
    assert err < 1e-6, err
    assert models.cv_ridge(X, y, [0.0, 1.0]).shape == (2,)
    assert models.expand(np.zeros((3, 8))).shape == (3, 44)


def m3_probability():
    assert np.isclose(probability.gaussian_entropy(1.0), 0.5 * np.log(2 * np.pi * np.e))
    assert np.isclose(probability.gaussian_kl(0.0, 1.0, 0.0, 1.0), 0.0)
    assert probability.gaussian_kl(0.0, 1.0, 0.0, 2.0) > 0
    _, var = probability.gaussian_mle(np.r_[np.zeros(99), [10.0]])
    assert var > 0.9  # one outlier must move the MLE, not be clipped away


def m4_bayes():
    """Coverage of the 95% credible interval on data simulated from a known model."""
    rng = np.random.default_rng(0)
    beta_true, hits, sims = np.array([1.0, 0.5, -0.5]), np.zeros(3), 60
    for _ in range(sims):
        X = models.add_intercept(rng.standard_normal((200, 2)))
        y = X @ beta_true + rng.standard_normal(200)
        m, V, a, b = bayes.nig(X, y, np.zeros(3), np.eye(3) * 100, 1.0, 1.0)
        draws, _ = bayes.draws(m, V, a, b, size=1000, seed=1)
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        hits += (lo <= beta_true) & (beta_true <= hi)
    coverage = hits / sims
    assert np.all((coverage > 0.85) & (coverage < 1.0)), coverage


def m5_inference():
    rng = np.random.default_rng(0)
    rejections = 0
    for _ in range(200):
        diffs = rng.standard_normal(10)  # no real effect
        rejections += inference.sign_flip_p(diffs, rng, B=2000) < 0.05
    assert rejections / 200 < 0.1, rejections / 200
    q = inference.bh([0.001, 0.008, 0.039, 0.041, 0.600])
    assert (q <= 0.05).sum() == 2, q
    n = inference.n_for_power(0.2, 1.0)
    assert inference.power(0.2, 1.0, n) >= 0.8


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("m") and callable(test):
            test()
            print("PASS", name)
