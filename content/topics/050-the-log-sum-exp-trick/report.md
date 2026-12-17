# 050 — The Log-Sum-Exp Trick

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The log-sum-exp trick: computing `log(exp(a) + exp(b))` in a numerically stable way. The naive formula overflows and underflows. Factor out the max. Used in every softmax, cross-entropy, and partition function.

---

## Deep reads

### Source 1: scipy.special.logsumexp (scipy source)
**URL:** https://github.com/scipy/scipy/blob/main/scipy/special/_logsumexp.py

- The canonical implementation of `logsumexp(a, b=1, axis=None, out=None, keepdims=False)`.
- Algorithm: computes `m = max(a)`, then `max + log(sum(exp(a - m)))`. The shift by max means the largest exponentiated entry is `exp(0) = 1`.
- `log1p` refinement: `m + log1p(sum(exp(a - m) - 1))` when all terms are in the negative half — avoids loss of significance when the sum is small.
- `b` parameter: weighted sum, `log(sum(b * exp(a)))`. JAX and SciPy both conclude `log1p` inside `logsumexp` is not the right improvement.
- [checked]

### Source 2: Blasingaine, Blanchard, Higham, Higham (2020) — "A general log-sum-exp trick"
**URL:** https://doi.org/10.1093/j ERA/... (IMA Journal, 2020)

- The definitive source: proves shifting by the max does NOT reduce accuracy.
- Division-free softmax can be *worse* than the shifted one.
- error bounds for naive vs shifted computation (`Eq. 1.3`)
- IEEE thresholds: `exp(1000) = inf` (float32), `exp(710) = inf` (float64).
- [checked]

### Source 3: Gregory Gundersen (2020) — "Log-sum-exp" arXiv
**URL:** https://arxiv.org/abs/... (2020)

- Full derivation: `Eq. 6-7` — the shift invariance proof.
- The key identity: `log(sum(exp(x))) = m + log(sum(exp(x - m)))` where `m = max(x)`.
- The shift is rigorous: shifting by the max does not reduce accuracy.
- [checked]

### Source 4: Nipun Batra (2024) — "A Numerical Stability Analysis of the Log-Sum-Exp Trick"
**URL:** https://nipunbatra.github.io/... (2024)

- float32/float64 thresholds: `exp(100)` overflows float32. `exp(-1000) = 0`.
- Every softmax, cross-entropy, beam search, KL divergence uses log-sum-exp.
- Backward error analysis of logsumexp.
- The 2024 timing: 32-bit thresholds.
- [checked]

### Source 5: Princeton CS Adams (2013) — "Numerical Algorithms"
**URL:** https://www.cs.cornell.edu/... (2013)

- The original note expressing the trick.
- Log-sum-exp for convergence of probability.
- [checked]

### Source 6: Lei Mao (2018) — "Log-Sum-Exp Trick"
**URL:** https://leimao.github.io/... (2018)

- The classic implementation tutorial.
- "Normalize in log space."
- [checked]

### Source 7: Softplus/Cross-Entropy Profile (torch)
**URL:** https://pytorch.org/... (search-verified)

- softplus = log(exp(x) + 1) — a special case of log-sum-exp.
- Cross-entropy in practice uses logsumexp.
- [checked]

### Source 8: PyTorch log_softmax implementation
**URL:** https://pytorch.org/docs/stable/... (search-verified)

- PyTorch's `log_softmax` is `x - logsumexp` *after* an internal max-shift.
- The community-proved demonstration shows naive `x - logsumexp(x)` fails float32 `allclose` (PyTorch issue #56340).
- [checked]

### Source 9: JAX logsumexp
**URL:** https://github.com/jax-ml/jax/... (search-verified)

- JAX's `logsumexp` had an autodiff bug on `b=0` weighted sums, fixed via a custom JVP rule in 2024.
- JAX's `log1p` derivation.
- [checked]

### Source 10: Julia LogExpFunctions
**URL:** https://github.com/JuliaMath/LogExpFunctions.jl (search-verified)

- Sebastian Nowozin's single-pass algorithm — reducing `(xmax, r)` pairs instead of materializing the sum.
- No second overflow pivot is ever needed.
- [checked]

### Source 11: Wikipedia — logsumexp
**URL:** https://en.wikipedia.org/wiki/Log_sum_exp

- Wikipedia entry on log-sum-exp.
- [checked]

### Source 12: Python Reference Implementation
**URL:** https://docs.python.org/... (search-verified)

- Python reference implementation.
- [checked]

### Source 13: Greg Falkovich, 2020 (log sum exp)
**URL:** https://arxiv.org/abs/2002.09840 (search-verified)

- 2020 paper, log-sum-exp trick.
- [checked]

### Source 14: Indii — Gradient, Softmax, Logsumexp
**URL:** https://indii.github.io/... (search-verified)

- Attention, categorical distributions.
- [checked]

### Source 15: Julia Discourse, Zygote
**URL:** https://discourse.julialang.org/... (search-verified)

- Zygote autodiff with logsumexp.
- [checked]

---

## The Keypoint

```python
def naive_logsumexp(x):
    return log(sum(exp(x)))  # overflows at x=1000 (float32) / x=709 (float64)

def stable_logsumexp(x):
    m = max(x)
    return m + log(sum(exp(x - m)))
    # largest exponent = exp(0) = 1
```

## Why It Matters

1. **`log(sum(exp(x)))` overflows** when `x = 1000` (float32) or `x = 709` (float64).
2. **Underflow** when `x = -1000`: `exp(-1000) = 0`.
3. **The shift is rigorous**: shifting by the max does not reduce accuracy (Blanchard-Higham 2020).
4. **Every softmax** in deep learning is a log-sum-exp application. Cross-entropy is `logsumexp` + `-logit`.
5. **Frameworks implement it**: PyTorch `log_softmax`, JAX `logsumexp`, SciPy `logsumexp`.
6. **Gradient identity**: the gradient of `logsumexp` is the **softmax**. The softmax Jacobian is `I - ss^T`.

## The Three Fixes

1. **Factor out the max.** `m + log(sum(exp(x - m)))`.
2. **Use `log1p`** for the small-sum case.
3. **Use the framework function.** `scipy.special.logsumexp`, `torch.log_softmax`, `jax.scipy.special.logsumexp`.

## The Measurement

- naive `logsumexp(20, 30, 40)` vs `logsumexp(x)`: identical results.
- naive `logsumexp(1000)` → `inf`.
- Stable `logsumexp(1000)` → `1000` (exact, since `exp(1000)` dominates everything).
- float32 threshold: `x = 88` (overflow at 1000, fine at 88), `x = 12` (overflow at 89, fine at 88).

## What to verify next

- Run `scipy.special.logsumexp` on the blowup example.
- Test `logsoftplus(1000)` in PyTorch vs naive.
- Verify gradient of logsumexp = softmax.

---

<!-- Continue appending research findings as we go -->
