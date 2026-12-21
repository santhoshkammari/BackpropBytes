"""A two-layer MLP in NumPy: stable cross-entropy, manual backprop, SGD.

TODO(M1): fill in the five marked functions. Derive each gradient on paper
first, then let `gradient_check` tell you if you got it right.
"""
import numpy as np


def he_init(fan_in, fan_out, rng):
    """He (Kaiming) normal init: std = sqrt(2 / fan_in)."""
    # TODO(M1): return a (fan_in, fan_out) float32 array.
    raise NotImplementedError("M1: he_init")


def relu(z):
    return np.maximum(z, 0)


def log_softmax(logits):
    """log softmax, shifted by the row max so exp never overflows."""
    # TODO(M1): subtract the per-row max, then subtract log(sum(exp)).
    raise NotImplementedError("M1: log_softmax")


def cross_entropy(logits, y):
    """Mean negative log-likelihood of the true class, computed from logits."""
    # TODO(M1): use log_softmax, never softmax then log.
    raise NotImplementedError("M1: cross_entropy")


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
        # TODO(M1): forward, dlogits = softmax - onehot, average, then
        # backprop through w2/b2, the ReLU, and w1/b1. Return (loss, grads).
        raise NotImplementedError("M1: MLP.loss_and_grads")

    def step(self, grads, lr):
        for name, p in self.params().items():
            p -= lr * grads[name]

    def predict(self, x):
        return self.forward(x).argmax(axis=1)


def gradient_check(mlp, x, y, eps=1e-6, sample=20):
    """Worst relative error between analytic and finite-difference grads, per parameter."""
    # TODO(M1): convert params to float64, perturb `sample` entries per
    # parameter by +-eps, compare (L+ - L-) / 2eps with the analytic grad.
    raise NotImplementedError("M1: gradient_check")
