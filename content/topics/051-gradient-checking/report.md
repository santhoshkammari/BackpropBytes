# 051 — Gradient checking

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Gradient checking: the diagnostic that your analytic backprop gradient computes the right derivatives. Compare backprop against a centered finite difference, in double precision, at a few points after a short burn-in.

---

## Deep reads

### Source 1: CS231n — Gradient Checks (neural-networks-3)
**URL:** https://cs231n.github.io/neural-networks-3/ (section "Gradient Checks")

- **The canonical formula:** `grad_check = (f(x+h) - f(x-h)) / (2h)` — centered difference, which is O(h²) accurate.
- **Relative error, not absolute:** `|grad_num - grad_analytic| / (|grad_num| + |grad_analytic|)`.
- **Thresholds:** > 1e-2 → gradient is probably wrong. 1e-4–1e-2 → makes you uncomfortable. < 1e-4 → usually okay (for kinked objectives like ReLU). < 1e-7 → you should be happy.
- **Double precision:** the check lives in float64 even if the model trains in float32.
- **Kinks and ReLU:** remember ReLU at x=0 is non-differentiable — expect a small failure there, not a bug.
- **Burn-in:** do a few steps of training first so dropout/moments have stabilized.
- [checked]

### Source 2: CS231n — Optimization (optimization-1)
**URL:** https://cs231n.github.io/optimization-1/

- **The motivation:** "In practice we use the analytic gradient and then perform a gradient check." You never trust backprop without checking.
- [checked]

### Source 3: CS231n — Optimization (optimization-2)
**URL:** https://cs231n.github.io/optimization-2/

- **Staged computation, chain rule, backward flow** — the derivation that the check validates.
- [checked]

### Source 4: CS231n — RNN gradient flow
**URL:** https://cs231n.github.io/rnn/

- **RNN vanishing/exploding gradients:** gradient clipping, LSTM cell-state highway.
- **For RNNs, gradient checking is critical** because unrolled computation compounds errors.
- [checked]

### Source 5: CS231n — Formula & implementation
**URL:** synthesized from CS231n NN-3

- The formula (centered O(h²)), h≈1e-5 in float64, implementation loop, troubleshooting table.
- [checked]

### Source 6: Colah — Backprop
**URL:** https://colah.github.io/posts/2015-08-Backprop/

- **Backpropagation as reverse-mode autodiff:** forward vs. reverse mode, path factorization.
- **Why gradient checking works** — validates the reverse-mode chain by numerical forward-mode.
- [checked]

### Source 7: Nielsen — Neural Networks (Chap 2)
**URL:** http://neuralnetworksanddeeplearning.com/chap2.html

- **Four backprop equations (BP1–BP4):** the proof vs. "millions of forward passes" finite-difference approach.
- **Why finite differences are too slow:** gradient checking is cheap; numerical differentiation for every parameter is not.
- [checked]

### Source 8: TensorFlow — Autodiff
**URL:** https://www.tensorflow.org/guide/autodiff

- **GradientTape mechanics:** taped graph, error when no gradient registered.
- [checked]

### Source 9: PyTorch — Autograd
**URL:** https://pytorch.org/docs/stable/notes/autograd.html

- **Reverse-mode AD, grad_fn graph:** non-differentiable handling rules, version-count correctness check.
- [checked]

---

## The Gradient Check Formula

```python
def gradient_check(f, x, h=1e-5):
    xh = x.copy()
    xh[i] += h
    xh2[i] -= h
    grad_num = (f(xh) - f(xh2)) / (2*h)
    grad_ana = grad[f](x)[i]
    return |grad_num - grad_ana| / (|grad_num| + |grad_ana|)
```

## The Thresholds

| Relative error | Interpretation |
|---|---|
| > 1e-2 | Gradient is probably wrong |
| 1e-2–1e-4 | Uncomfortable, check |
| < 1e-4 | Usually okay (kinked) |
| < 1e-7 | Happy |

## The Pitfalls

1. **Esp too small** (~1e-7): roundoff dominates (float64 has 16 digits).
2. **Esp too large** (~1e-3): truncation dominates (second-order error).
3. **float32:** use `eps=1e-3`, expect ~1e-3 relative error.
4. **Kinks:** ReLU at x=0, sigmoid spike — expect mismatch.
5. **Single precision:** the check is always in float64.
6. **Gradient too small:** divide-by-zero in the relative error; fall back to absolute error.
7. **Small-scale training:** use 1 sample, not 1 batch — normalize.

## The Two Error Sources

1. **Roundoff error:** `f(x+h) - f(x-h)` loses digits when the function is flat.
2. **Truncation error:** `f(x+h) = f(x) + h f'(x) + h²/2 f''(x)`. Fixed by centered formula and some h.

## The Verify-Step

- Check **foward diff** first (the loss with perturbed weights).
- Check **backward diff** (the analytic gradient).
- Normalize the result by `|grad_num| + |grad_ana|`.
- Report the max over sampled dimensions.

---

<!-- Continue appending research findings as we go -->
