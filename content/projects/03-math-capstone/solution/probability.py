"""M3: the likelihood view, information theory, and Fisher information."""
import numpy as np


def gaussian_mle(resid):
    """Mean and variance that maximize the likelihood (the variance divides by n)."""
    mu = resid.mean()
    return mu, np.mean((resid - mu) ** 2)


def gaussian_loglik(y, mu, var):
    return -0.5 * len(y) * (np.log(2 * np.pi * var) + np.mean((y - mu) ** 2) / var)


def gaussian_entropy(var):
    """Differential entropy of N(0, var), in nats."""
    return 0.5 * np.log(2 * np.pi * np.e * var)


def gaussian_kl(mu1, var1, mu2, var2):
    """KL( N(mu1, var1) || N(mu2, var2) )."""
    return np.log(np.sqrt(var2 / var1)) + (var1 + (mu1 - mu2) ** 2) / (2 * var2) - 0.5


def hist_kl(a, b, bins=30):
    """KL(a || b) from shared-bin histograms, one pseudo-count per bin so no log(0)."""
    edges = np.histogram_bin_edges(np.concatenate([a, b]), bins=bins)
    p = np.histogram(a, edges)[0] + 1
    q = np.histogram(b, edges)[0] + 1
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def fisher_info(X, var):
    """For y = X w + N(0, var): the information about w is X'X / var."""
    return X.T @ X / var


def coef_se(X, resid):
    """Standard errors of least squares: sqrt(diag((X'X)^-1) * RSS/(n-p))."""
    n, p = X.shape
    var = resid @ resid / (n - p)
    return np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * var)
