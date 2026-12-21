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

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Curve f(x) = x cubed near x = 1 with a large step h = 0.3 so the lines can be seen. The true slope at 1 is 3. The forward difference from 1 to 1.3 gives 3.99, off by 0.99. The centered difference from 0.7 to 1.3 gives 3.09, off by 0.09, and its line runs almost parallel to the true tangent."><title>Curve f(x) = x cubed near x = 1 with a large step h = 0.3 so the lines can be seen. The true slope at 1 is 3. The forward difference from 1 to 1.3 gives 3.99, off by 0.99. The centered difference from 0.7 to 1.3 gives 3.09, off by 0.09, and its line runs almost parallel to the true tangent.</title><desc>Using one point on each side cancels the first error term, so the centered line has nearly the true slope while the forward line is well off.</desc>
<line class="ln" x1="40" y1="270" x2="290" y2="270"/><line class="ln" x1="40" y1="40" x2="40" y2="270"/>
<path class="ln" d="M40.0,261.9 L52.5,259.2 L65.0,256.0 L77.5,252.1 L90.0,247.7 L102.5,242.6 L115.0,236.7 L127.5,230.1 L140.0,222.6 L152.5,214.3 L165.0,205.0 L177.5,194.8 L190.0,183.5 L202.5,171.1 L215.0,157.7 L227.5,143.0 L240.0,127.2 L252.5,110.1 L265.0,91.6 L277.5,71.8 L290.0,50.6"/>
<path class="lo dash" d="M110.0,247.9 L270.0,123.1"/>
<path class="lw" d="M122.5,249.1 L270.0,96.1"/>
<path class="la" d="M70.0,263.8 L270.0,103.1"/>
<circle class="fa" cx="90" cy="247.7" r="4"/><circle class="fm" cx="165" cy="205" r="4"/><circle class="fa" cx="240" cy="127.2" r="4"/>
<line class="gr" x1="90" y1="252" x2="90" y2="270"/><line class="gr" x1="165" y1="209" x2="165" y2="270"/><line class="gr" x1="240" y1="131" x2="240" y2="270"/>
<text class="s m" x="90" y="288" text-anchor="middle">1−h</text><text class="s m" x="165" y="288" text-anchor="middle">1</text><text class="s m" x="240" y="288" text-anchor="middle">1+h</text>
<text class="s m" x="54" y="54">f(x) = x³</text>
<text class="s" x="300" y="56">at x = 1, h = 0.3</text>
<path class="lo dash" d="M300,90 H330"/><text class="s ok" x="338" y="94">true slope 3</text>
<path class="lw" d="M300,130 H330"/><text class="s wa" x="338" y="126">forward</text><text class="s mono wa" x="338" y="144">3.99, off 0.99</text>
<path class="la" d="M300,180 H330"/><text class="s ac" x="338" y="176">centered</text><text class="s mono ac" x="338" y="194">3.09, off 0.09</text>
<text class="s m" x="300" y="232">off ∝ h vs h²</text>
<text class="s m" x="300" y="250">(0.99 vs 0.09)</text>
</svg>
<figcaption>Using one point on each side cancels the first error term, so the centered line has nearly the true slope while the forward line is well off.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Cost compare for a model with N parameters. Numeric gradient: two forward passes per parameter, f(θ + h) and f(θ − h), so 2N forward passes. Backprop: one forward pass and one backward pass give all N gradients. So a gradient check compares only a few sampled parameters."><title>Cost compare for a model with N parameters. Numeric gradient: two forward passes per parameter, f(θ + h) and f(θ − h), so 2N forward passes. Backprop: one forward pass and one backward pass give all N gradients. So a gradient check compares only a few sampled parameters.</title><desc>Numeric gradients cost two passes per parameter, which is why they check backprop on a sample instead of replacing it.</desc>
<text class="h" x="20" y="22">Cost for N parameters</text>
<text class="s wa" x="20" y="54">numeric: 2 forward passes per parameter</text>
<rect class="bxw" x="20" y="66" width="18" height="22"/><rect class="bxw" x="42" y="66" width="18" height="22"/><rect class="bxw" x="64" y="66" width="18" height="22"/><rect class="bxw" x="86" y="66" width="18" height="22"/><rect class="bxw" x="108" y="66" width="18" height="22"/><rect class="bxw" x="130" y="66" width="18" height="22"/><rect class="bxw" x="152" y="66" width="18" height="22"/><rect class="bxw" x="174" y="66" width="18" height="22"/><rect class="bxw" x="196" y="66" width="18" height="22"/><rect class="bxw" x="218" y="66" width="18" height="22"/><rect class="bxw" x="240" y="66" width="18" height="22"/><rect class="bxw" x="262" y="66" width="18" height="22"/>
<text class="wa" x="290" y="83">…  2N passes</text>
<text class="s mono m" x="20" y="110">f(θ+h·eᵢ), f(θ−h·eᵢ) for every i</text>
<line class="gr" x1="20" y1="128" x2="460" y2="128"/>
<text class="s ok" x="20" y="154">backprop: all N gradients at once</text>
<rect class="bxo" x="20" y="166" width="80" height="22"/><text class="s" x="60" y="182" text-anchor="middle">forward</text>
<rect class="bxo" x="104" y="166" width="80" height="22"/><text class="s" x="144" y="182" text-anchor="middle">backward</text>
<text class="ok" x="200" y="183">2 passes</text>
<text class="s m" x="20" y="222">so the check compares only a few</text>
<text class="s m" x="20" y="240">sampled parameters</text>
</svg>
<figcaption>Numeric gradients cost two passes per parameter, which is why they check backprop on a sample instead of replacing it.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Log-log plot of gradient error against step h, measured for f = sin at x = 1 in float64. Moving right, h gets smaller. The forward difference error falls like h until about 1e-8. The centered error falls like h squared to a minimum near 1e-11 at h = 1e-5, then rises as roundoff takes over; at h = 1e-12 both are around 1e-5."><title>Log-log plot of gradient error against step h, measured for f = sin at x = 1 in float64. Moving right, h gets smaller. The forward difference error falls like h until about 1e-8. The centered error falls like h squared to a minimum near 1e-11 at h = 1e-5, then rises as roundoff takes over; at h = 1e-12 both are around 1e-5.</title><desc>Big steps suffer truncation error and tiny steps suffer roundoff; for centered differences in float64 the sweet spot sits near h = 1e-5.</desc>
<line class="gr" x1="70" y1="95" x2="450" y2="95"/><line class="gr" x1="70" y1="150" x2="450" y2="150"/><line class="gr" x1="70" y1="205" x2="450" y2="205"/>
<line class="ln" x1="70" y1="40" x2="70" y2="260"/><line class="ln" x1="70" y1="260" x2="450" y2="260"/>
<text class="s m" x="64" y="99" text-anchor="end">1e-3</text><text class="s m" x="64" y="154" text-anchor="end">1e-6</text><text class="s m" x="64" y="209" text-anchor="end">1e-9</text><text class="s m" x="64" y="264" text-anchor="end">1e-12</text>
<text class="s m" x="70" y="278" text-anchor="middle">1e-1</text><text class="s m" x="172" y="278" text-anchor="middle">1e-4</text><text class="s m" x="274" y="278" text-anchor="middle">1e-7</text><text class="s m" x="376" y="278" text-anchor="middle">1e-10</text>
<text class="s m" x="260" y="302" text-anchor="middle">step h (smaller →)</text>
<text class="s m" x="16" y="150" text-anchor="middle" transform="rotate(-90 16 150)">error (log)</text>
<path class="ln" d="M70,65.1 L104,83.6 L138,102.0 L172,120.3 L206,138.6 L240,156.9 L274,175.3 L308,196.4 L342,173.4 L376,172.5 L410,148.7 L444,119.9"/>
<path class="la" d="M70,95.9 L104,132.6 L138,169.2 L172,205.9 L206,240.7 L240,233.6 L274,218.0 L308,197.5 L342,196.4 L376,172.5 L410,148.7 L444,130.0"/>
<circle class="fo" cx="206" cy="240.7" r="5"/>
<text class="s ok" x="214" y="254">best h ≈ 1e-5</text>
<text class="s m" x="120" y="60">forward (∝ h)</text>
<text class="s ac" x="80" y="190">centered</text>
<text class="s ac" x="80" y="206">(∝ h²)</text>
<text class="s m" x="330" y="230">roundoff</text>
<text class="s m" x="330" y="246">grows as h → 0</text>
</svg>
<figcaption>Big steps suffer truncation error and tiny steps suffer roundoff; for centered differences in float64 the sweet spot sits near h = 1e-5.</figcaption>
</figure>

## The Verify-Step

- Check **foward diff** first (the loss with perturbed weights).
- Check **backward diff** (the analytic gradient).
- Normalize the result by `|grad_num| + |grad_ana|`.
- Report the max over sampled dimensions.

---

<!-- Continue appending research findings as we go -->
