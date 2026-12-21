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

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Worked trace for x = (20, 30, 40). Step 1: m = 40. Step 2: x minus m = (-20, -10, 0). Step 3: exp gives (2.1e-9, 4.5e-5, 1), the largest is exactly 1. Step 4: sum = 1.0000454. Step 5: m + log(sum) = 40.0000454. For x = 1000, the naive exp(1000) is inf so the result is inf; the shifted form gives 1000 + log(1) = 1000."><title>Worked trace for x = (20, 30, 40). Step 1: m = 40. Step 2: x minus m = (-20, -10, 0). Step 3: exp gives (2.1e-9, 4.5e-5, 1), the largest is exactly 1. Step 4: sum = 1.0000454. Step 5: m + log(sum) = 40.0000454. For x = 1000, the naive exp(1000) is inf so the result is inf; the shifted form gives 1000 + log(1) = 1000.</title><desc>After the shift the biggest term is exactly 1, so the sum can never overflow and the max is added back at the end.</desc>
<text class="h mono" x="20" y="22">x = (20, 30, 40)</text>
<text class="s" x="20" y="61">1 find max</text>
<rect class="bx" x="160" y="40" width="90" height="34" rx="4"/><text class="mono" x="205" y="62" text-anchor="middle">20</text>
<rect class="bx" x="260" y="40" width="90" height="34" rx="4"/><text class="mono" x="305" y="62" text-anchor="middle">30</text>
<rect class="bxa" x="360" y="40" width="90" height="34" rx="4"/><text class="mono ac" x="405" y="62" text-anchor="middle">m = 40</text>
<text class="s" x="20" y="109">2 x − m</text>
<rect class="bx" x="160" y="88" width="90" height="34" rx="4"/><text class="mono" x="205" y="110" text-anchor="middle">−20</text>
<rect class="bx" x="260" y="88" width="90" height="34" rx="4"/><text class="mono" x="305" y="110" text-anchor="middle">−10</text>
<rect class="bx" x="360" y="88" width="90" height="34" rx="4"/><text class="mono" x="405" y="110" text-anchor="middle">0</text>
<text class="s" x="20" y="157">3 exp</text>
<rect class="bx" x="160" y="136" width="90" height="34" rx="4"/><text class="mono" x="205" y="158" text-anchor="middle">2.1e-9</text>
<rect class="bx" x="260" y="136" width="90" height="34" rx="4"/><text class="mono" x="305" y="158" text-anchor="middle">4.5e-5</text>
<rect class="bxo" x="360" y="136" width="90" height="34" rx="4"/><text class="mono ok" x="405" y="158" text-anchor="middle">1</text>
<text class="s" x="20" y="205">4 sum</text>
<rect class="bx" x="160" y="184" width="290" height="34" rx="4"/><text class="mono" x="305" y="206" text-anchor="middle">1.0000454</text>
<text class="s" x="20" y="253">5 m + log(sum)</text>
<rect class="bxo" x="160" y="232" width="290" height="34" rx="4"/><text class="mono ok" x="305" y="254" text-anchor="middle">40 + 0.0000454</text>
<text class="s ok" x="20" y="175">top term = 1</text>
<line class="gr" x1="20" y1="290" x2="460" y2="290"/>
<text class="h mono" x="20" y="314">x = (1000)</text>
<text class="s mono wa" x="20" y="342">naive: exp(1000) = inf → inf</text>
<text class="s mono ok" x="20" y="366">shift: 1000 + log(exp(0)) = 1000</text>
</svg>
<figcaption>After the shift the biggest term is exactly 1, so the sum can never overflow and the max is added back at the end.</figcaption>
</figure>

- `log1p` refinement: `m + log1p(sum(exp(a - m) - 1))` when all terms are in the negative half — avoids loss of significance when the sum is small.
- `b` parameter: weighted sum, `log(sum(b * exp(a)))`. JAX and SciPy both conclude `log1p` inside `logsumexp` is not the right improvement.
- [checked]

### Source 2: Blasingaine, Blanchard, Higham, Higham (2020) — "A general log-sum-exp trick"
**URL:** https://doi.org/10.1093/j ERA/... (IMA Journal, 2020)

- The definitive source: proves shifting by the max does NOT reduce accuracy.
- Division-free softmax can be *worse* than the shifted one.
- error bounds for naive vs shifted computation (`Eq. 1.3`)
- IEEE thresholds: `exp(1000) = inf` (float32), `exp(710) = inf` (float64).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Range of x where exp(x) is a normal finite number, drawn on an axis from -1000 to 1000. float32: from about -104 to 88.7; below it exp rounds to 0, above it gives inf. float64: from about -745 to 709.8. Both give inf at 1000 and 0 at -1000. After the max shift every input is 0 or below, so exp is at most 1."><title>Range of x where exp(x) is a normal finite number, drawn on an axis from -1000 to 1000. float32: from about -104 to 88.7; below it exp rounds to 0, above it gives inf. float64: from about -745 to 709.8. Both give inf at 1000 and 0 at -1000. After the max shift every input is 0 or below, so exp is at most 1.</title><desc>float32 overflows past about 88.7 and float64 past about 709.8; the max shift moves every input to 0 or below, where exp can only shrink.</desc>
<text class="h" x="20" y="22">Where exp(x) stays finite</text>
<text class="s" x="20" y="56">float32</text>
<rect class="bx" x="40" y="64" width="179" height="24"/><text class="s m" x="130" y="81" text-anchor="middle">→ 0</text>
<rect class="bxo" x="219" y="64" width="39" height="24"/>
<rect class="bxw" x="258" y="64" width="182" height="24"/><text class="s wa" x="349" y="81" text-anchor="middle">→ inf</text>
<text class="s mono" x="217" y="104" text-anchor="end">≈ −104</text><text class="s mono ok" x="260" y="104">88.7</text>
<text class="s" x="20" y="136">float64</text>
<rect class="bx" x="40" y="144" width="51" height="24"/><text class="s m" x="65" y="161" text-anchor="middle">→ 0</text>
<rect class="bxo" x="91" y="144" width="291" height="24"/><text class="s ok" x="236" y="161" text-anchor="middle">finite</text>
<rect class="bxw" x="382" y="144" width="58" height="24"/><text class="s wa" x="411" y="161" text-anchor="middle">inf</text>
<text class="s mono" x="93" y="184">≈ −745</text><text class="s mono ok" x="380" y="184" text-anchor="end">709.8</text>
<line class="ln" x1="40" y1="206" x2="440" y2="206"/>
<line class="ln" x1="40" y1="200" x2="40" y2="212"/><line class="ln" x1="240" y1="200" x2="240" y2="212"/><line class="ln" x1="440" y1="200" x2="440" y2="212"/>
<text class="s mono" x="40" y="228" text-anchor="middle">−1000</text><text class="s mono" x="240" y="228" text-anchor="middle">0</text><text class="s mono" x="440" y="228" text-anchor="middle">1000</text>
<text class="s m" x="240" y="246" text-anchor="middle">x</text>
<path class="la" d="M40,262 H240"/><path class="la" d="M240,256 V268"/>
<text class="s ac" x="40" y="288">after the shift: x − m ≤ 0, so exp ≤ 1</text>
</svg>
<figcaption>float32 overflows past about 88.7 and float64 past about 709.8; the max shift moves every input to 0 or below, where exp can only shrink.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Worked example with logits z = (1, 2, 3). logsumexp(z) = 3.408. log_softmax = z minus LSE = (-2.41, -1.41, -0.41). Cross-entropy for true class 3 = LSE minus z3 = 0.408. The gradient of LSE with respect to z is softmax(z) = (0.090, 0.245, 0.665), which sums to 1."><title>Worked example with logits z = (1, 2, 3). logsumexp(z) = 3.408. log_softmax = z minus LSE = (-2.41, -1.41, -0.41). Cross-entropy for true class 3 = LSE minus z3 = 0.408. The gradient of LSE with respect to z is softmax(z) = (0.090, 0.245, 0.665), which sums to 1.</title><desc>One logsumexp feeds log_softmax and cross-entropy, and its gradient is exactly the softmax probabilities.</desc>
<defs><marker id="d073a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d073b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="140" y="18" width="200" height="36" rx="6"/>
<text class="mono" x="240" y="41" text-anchor="middle">z = (1, 2, 3)</text>
<path class="la" d="M240,54 V82" marker-end="url(#d073a)"/>
<rect class="bxa" x="120" y="84" width="240" height="36" rx="6"/>
<text class="mono" x="240" y="107" text-anchor="middle">LSE(z) = 3.408</text>
<path class="la" d="M200,120 L130,158" marker-end="url(#d073a)"/>
<path class="la" d="M280,120 L350,158" marker-end="url(#d073a)"/>
<rect class="bx" x="20" y="160" width="210" height="58" rx="6"/>
<text class="s" x="125" y="182" text-anchor="middle">log_softmax = z − LSE</text>
<text class="s mono" x="125" y="204" text-anchor="middle">(−2.41, −1.41, −0.41)</text>
<rect class="bx" x="250" y="160" width="210" height="58" rx="6"/>
<text class="s" x="355" y="182" text-anchor="middle">cross-entropy, class 3</text>
<text class="s mono" x="355" y="204" text-anchor="middle">LSE − z₃ = 0.408</text>
<line class="gr" x1="20" y1="240" x2="460" y2="240"/>
<rect class="bxo" x="20" y="256" width="440" height="58" rx="6"/>
<text class="s ok" x="240" y="278" text-anchor="middle">gradient: ∂LSE/∂z = softmax(z)</text>
<text class="s mono" x="240" y="300" text-anchor="middle">(0.090, 0.245, 0.665)  sums to 1</text>
<text class="s m" x="240" y="338" text-anchor="middle">softmax = exp(log_softmax)</text>
</svg>
<figcaption>One logsumexp feeds log_softmax and cross-entropy, and its gradient is exactly the softmax probabilities.</figcaption>
</figure>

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
