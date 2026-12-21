"""M1: the same structure three ways: covariance eigen, SVD, low-rank reconstruction."""
import numpy as np


def pca(Z):
    """Scores U*S, explained variances S^2/(n-1), principal directions V (d x d)."""
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    return U * S, S ** 2 / (len(Z) - 1), Vt.T


def reconstruction_error(Z, scores, V, k):
    """Relative Frobenius error of the best rank-k approximation (Eckart-Young)."""
    return np.linalg.norm(Z - scores[:, :k] @ V[:, :k].T) / np.linalg.norm(Z)


def k_for(variance, fraction=0.9):
    return int(np.searchsorted(np.cumsum(variance) / variance.sum(), fraction) + 1)
