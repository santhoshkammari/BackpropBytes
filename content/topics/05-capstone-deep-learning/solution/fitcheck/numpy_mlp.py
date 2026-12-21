"""A two-layer MLP in NumPy: stable cross-entropy, manual backprop, SGD.

This is the part of the capstone PyTorch does not hide for you: every gradient
is derived by hand, and `gradient_check` is the proof.
"""
import numpy as np


def he_init(fan_in, fan_out, rng):
    """He (Kaiming) normal init: std = sqrt(2 / fan_in)."""
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)).astype(np.float32)


def relu(z):
    return np.maximum(z, 0)


def log_softmax(logits):
    """log softmax, shifted by the row max so exp never overflows."""
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def cross_entropy(logits, y):
    """Mean negative log-likelihood of the true class, computed from logits."""
    return float(-log_softmax(logits)[np.arange(len(y)), y].mean())


class MLP:
    """784 -> hidden (ReLU) -> 10, trained with plain SGD."""

    def __init__(self, hidden=128, seed=0):
        rng = np.random.default_rng(seed)
        self.w1 = he_init(784, hidden, rng)
        self.b1 = np.zeros(hidden, np.float32)
        self.w2 = he_init(hidden, 10, rng)
        self.b2 = np.zeros(10, np.float32)

    def params(self):
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    def forward(self, x):
        """x: (n, 784) float32 -> logits (n, 10). Caches z1, a1 for backward."""
        z1 = x @ self.w1 + self.b1
        a1 = relu(z1)
        self._cache = (x, z1, a1)
        return a1 @ self.w2 + self.b2

    def loss_and_grads(self, x, y):
        """Cross-entropy loss and its gradient for every parameter."""
        n = len(x)
        logits = self.forward(x)
        loss = cross_entropy(logits, y)
        dlogits = np.exp(log_softmax(logits))
        dlogits[np.arange(n), y] -= 1
        dlogits /= n
        x0, z1, a1 = self._cache
        grads = {"w2": a1.T @ dlogits, "b2": dlogits.sum(axis=0)}
        dz1 = (dlogits @ self.w2.T) * (z1 > 0)
        grads["w1"] = x0.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        return loss, grads

    def step(self, grads, lr):
        for name, p in self.params().items():
            p -= lr * grads[name]

    def predict(self, x):
        return self.forward(x).argmax(axis=1)


def gradient_check(mlp, x, y, eps=1e-6, sample=20):
    """Worst relative error between analytic and finite-difference grads, per parameter.

    Runs in float64: in float32 the loss difference is buried in rounding noise.
    Only `sample` entries per parameter are checked - enough to catch a wrong sign
    or a missing transpose, fast enough to run on every commit.
    """
    x, saved = x.astype(np.float64), mlp.params()
    for k, p in saved.items():
        setattr(mlp, k, p.astype(np.float64))
    try:
        _, grads = mlp.loss_and_grads(x, y)
        out = {}
        for name, p in mlp.params().items():
            flat, g = p.reshape(-1), grads[name].reshape(-1)
            worst = 0.0
            for i in range(min(flat.size, sample)):
                old = flat[i]
                flat[i] = old + eps
                lp = mlp.loss_and_grads(x, y)[0]
                flat[i] = old - eps
                lm = mlp.loss_and_grads(x, y)[0]
                flat[i] = old
                num = (lp - lm) / (2 * eps)
                worst = max(worst, abs(num - g[i]) / max(abs(num), abs(g[i]), 1e-8))
            out[name] = worst
        return out
    finally:
        for k, p in saved.items():
            setattr(mlp, k, p)
