"""M4: the conjugate Normal-Inverse-Gamma posterior for the linear model."""
import numpy as np
from scipy.special import gammaln


def nig(X, y, m0, V0, a0, b0):
    """Prior beta|sigma^2 ~ N(m0, sigma^2 V0), sigma^2 ~ InvGamma(a0, b0) -> posterior."""
    V0_inv = np.linalg.inv(V0)
    V = np.linalg.inv(V0_inv + X.T @ X)
    m = V @ (V0_inv @ m0 + X.T @ y)
    a = a0 + len(y) / 2
    b = b0 + 0.5 * (y @ y + m0 @ V0_inv @ m0 - m @ np.linalg.solve(V, m))
    return m, V, a, b


def log_evidence(X, y, m0, V0, a0, b0):
    """log p(y) for the NIG model: the marginal likelihood used as a Bayes factor."""
    _, V, a, b = nig(X, y, m0, V0, a0, b0)
    return (0.5 * (np.linalg.slogdet(V0)[1] - np.linalg.slogdet(V)[1])
            + a0 * np.log(b0) - a * np.log(b) + gammaln(a) - gammaln(a0)
            - 0.5 * len(y) * np.log(2 * np.pi))


def draws(m, V, a, b, size=4000, seed=0):
    """Beta and sigma^2 from the posterior: sigma^2 ~ InvGamma, beta | sigma^2 ~ N."""
    rng = np.random.default_rng(seed)
    sigma2 = 2 * b / rng.chisquare(2 * a, size)
    beta = m + np.sqrt(sigma2)[:, None] * (rng.standard_normal((size, len(m))) @ np.linalg.cholesky(V).T)
    return beta, sigma2
