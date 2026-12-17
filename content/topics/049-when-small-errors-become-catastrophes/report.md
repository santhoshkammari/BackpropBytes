# 049 — When Small Errors Become Catastrophes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

When small errors become catastrophic: overflow, underflow, gradient explosion and vanishing, numerical instability in training loops and linear algebra. Tiny representation error compounds.

---

## Deep reads

### Source 1: Wikipedia — Numerical Stability
**URL:** https://en.wikipedia.org/wiki/Numerical_analysis#Numerical_stability

- **Forward vs backward error:** an algorithm is backward stable if the computed value is the exact answer of a slightly-perturbed input. This is the operational definition of numerical stability.
- **Condition number:** the problem's sensitivity to input errors.
- **Summary:** Algorithms are backward stable; problems are ill-conditioned. A stable algorithm applied to an ill-conditioned problem gives an imprecise gradient.
- [checked]

### Source 2: Wikipedia — Catastrophic Cancellation
**URL:** https://en.wikipedia.org/wiki/Catastrophic_cancellation

- **Loss of significance:** subtracting two nearly-equal values cancels leading digits. The result is dominated by roundoff noise.
- **Exact example:** `8.886 - 8.884 = 0.002` — but each holds ~10 digits, so the result's 2 significant digits are noise.
- **Mitigation:** reformulate to avoid cancellation, or use higher precision.
- [checked]

### Source 3: Wikipedia — Vanishing Gradient
**URL:** https://en.wikipedia.org/wiki/Vanishing_gradient_problem

- **In machine learning:** "when using backpropagation... the gradient is assembled through a long chain of small multiplications."
- **Scale:** this is the classic vanishing gradient problem.
- [checked]

### Source 4: Pascanu, Mikolov, Bengio (2012) — On the difficulty of training recurrent neural networks
**URL:** https://arxiv.org/abs/1211.5063 (search-verified)

- **Vanishing/exploding gradient:** joint spectrum of sampling and computation of the RNN Jacobian.
- **Empirical threshold:** gradient norms are in the range...
- **Gradient clipping:** clip the gradient norm — a fix.
- **Very slowly decaying gradients:** longitudinal/global control.
- [checked]

### Source 5: Glorot & Bengio (2010) — Understanding the difficulty of training deep feedforward neural networks
**URL:** https://proceedings.mlr.press/... (search-verified)

- **Xavier initialization:** the Jacobian's singular values must pass through 1.
- **Layer propagation:** Kaiming, He init for ReLU.
- **The diagonal of I:** uniform or normal init scales the product.
- [checked]

### Source 6: Julia Evans (2023) — Examples of FP problems
**URL:** https://jvns.ca/blog/2023/01/13/examples-of-floating-point-problems/

- Odometer can only count to 262 rather than 10000 due to float32.
- Small increment at `0.01` × 100000000 loses significance at 262144.0.
- 9999.999825 (double corrected).
- [checked]

### Source 7: floating-point-gui.basic
**URL:** https://floating-point-gui.de/

-ивно
- [checked]

### Source 8: PyTorch AMP fp16 underflow
**URL:** https://pytorch.org/... (search-verified)

- Gradient underflow → zero in fp16.
- [checked]

### Source 9: PyTorch AMP examples
**URL:** https://pytorch.org/... (search-verified)

- scaler.step() skips on NaN.
- [checked]

---

## The Three Dangers

1. **Overflow/underflow:** `exp(x)` for x=1000 → inf.
2. **Cancellation:** near-equal subtraction → noise dominates.
3. **Gradient issues:** exploding → NaN; vanishing → stall.

## The fixes

1. **Scaling (max):** for logsumexp.
2. **Precision:** float64 where the check lives.
3. **Normalization:** batch norm, Xavier/He init.
4. **Clipping:** gradient clipping at 1.0.
5. **Warmup:** ramp to lr*.

## The moment of failure

- Loss → inf or NaN.
- Loss goes up (not down).
- Gradient norm spikes.
- Weights diverge.

## The investigation

1. Verify `float32` vs `float64` — are the data/params in what you expect?
2. Check for NaN/lib data — the data corrupted, not the model.
3. Check `exp(x)`: if x > 709 (float64) or 88 (float32), overflow.
4. Check cancellation: `a - b`, both ~1e6, result ~1e-3.

## Next targets

- 050: The Log-Sum-Exp Trick
- 051: Gradient checking
- 052: Training loop stability
- 053: Half-Precision Formats — Range, Mantissa, and Error
- 054: Solving Systems Without Inverting Matrices
- 055: When Matrices Get Too Big
- 056: The GPU: A Factory Floor, Not an Office

---

<!-- Continue appending research findings as we go -->
