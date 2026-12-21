"""M2: least squares three ways (normal equations, QR, gradient descent), then ridge."""
import numpy as np


def add_intercept(X):
    return np.column_stack([np.ones(len(X)), X])


def ols_normal(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


def ols_qr(X, y):
    Q, R = np.linalg.qr(X)
    return np.linalg.solve(R, Q.T @ y)


def mse(X, y, w):
    r = X @ w - y
    return r @ r / len(y)


def mse_grad(X, y, w):
    return 2 * X.T @ (X @ w - y) / len(y)


def grad_check(f, grad, w, eps=1e-6):
    """Largest relative error between the analytic and central-difference gradients."""
    numeric = np.zeros_like(w)
    for i in range(w.size):
        step = np.zeros_like(w)
        step[i] = eps
        numeric[i] = (f(w + step) - f(w - step)) / (2 * eps)
    analytic = grad(w)
    return np.max(np.abs(analytic - numeric) / np.maximum(np.abs(analytic) + np.abs(numeric), 1e-12))


def gradient_descent(X, y, lr=0.1, steps=2000):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w -= lr * mse_grad(X, y, w)
    return w


def ridge(X, y, lam):
    """Penalize every column but the intercept."""
    penalty = lam * np.eye(X.shape[1])
    penalty[0, 0] = 0
    return np.linalg.solve(X.T @ X + penalty, X.T @ y)


def folds(n, k=5, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    return [idx[i::k] for i in range(k)]


def cv_ridge(X, y, lams, k=5, seed=0):
    """Mean validation RMSE per lambda; every lambda sees the same folds."""
    parts = folds(len(y), k, seed)
    out = []
    for lam in lams:
        errs = []
        for i, te in enumerate(parts):
            tr = np.concatenate([p for j, p in enumerate(parts) if j != i])
            errs.append(np.sqrt(mse(X[te], y[te], ridge(X[tr], y[tr], lam))))
        out.append(np.mean(errs))
    return np.array(out)


def expand(X):
    """All squares and pairwise products: 8 columns become 8 + 8 + 28 = 44."""
    sq = X ** 2
    cross = [X[:, i] * X[:, j] for i in range(X.shape[1]) for j in range(i + 1, X.shape[1])]
    return np.column_stack([X, sq] + cross)
