"""The from-scratch MLP: stable loss, correct gradients, it actually learns."""
import unittest

import numpy as np

from fitcheck.numpy_mlp import MLP, cross_entropy, gradient_check, log_softmax


class NumpyMLPTest(unittest.TestCase):
    def test_log_softmax_is_stable_and_normalized(self):
        logits = np.array([[1000.0, 999.0, 998.0], [0.0, 0.0, 0.0]], np.float32)
        out = log_softmax(logits)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(np.exp(out).sum(axis=1), 1.0, rtol=1e-6)

    def test_cross_entropy_uniform(self):
        # two classes, equal logits: the loss of a coin flip is log 2
        self.assertAlmostEqual(cross_entropy(np.zeros((4, 2)), np.zeros(4, int)), np.log(2), places=6)

    def test_cross_entropy_matches_manual(self):
        logits = np.array([[2.0, -1.0, 0.5]])
        p = np.exp(logits) / np.exp(logits).sum()
        self.assertAlmostEqual(cross_entropy(logits, np.array([1])), -np.log(p[0, 1]), places=6)

    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        mlp = MLP(hidden=32, seed=0)
        x = rng.standard_normal((8, 784)).astype(np.float32)
        y = rng.integers(0, 10, 8)
        worst = max(gradient_check(mlp, x, y).values())
        self.assertLess(worst, 1e-4, f"max relative error {worst}")

    def test_it_learns_separable_blobs(self):
        rng = np.random.default_rng(0)
        centers = rng.standard_normal((10, 784)).astype(np.float32) * 4
        y = rng.integers(0, 10, 400)
        x = centers[y] + rng.standard_normal((400, 784)).astype(np.float32)
        mlp = MLP(hidden=64, seed=0)
        for _ in range(100):
            _, grads = mlp.loss_and_grads(x, y)
            mlp.step(grads, 0.2)
        self.assertGreater(float((mlp.predict(x) == y).mean()), 0.9)

    def test_one_step_reduces_the_loss(self):
        rng = np.random.default_rng(1)
        mlp = MLP(hidden=16, seed=0)
        x, y = rng.standard_normal((32, 784)).astype(np.float32), rng.integers(0, 10, 32)
        before = mlp.loss_and_grads(x, y)[0]
        mlp.step(mlp.loss_and_grads(x, y)[1], 0.1)
        self.assertLess(mlp.loss_and_grads(x, y)[0], before)


if __name__ == "__main__":
    unittest.main()
