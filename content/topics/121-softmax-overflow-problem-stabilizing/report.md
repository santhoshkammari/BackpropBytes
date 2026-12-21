# 121 — Softmax overflow problem, stabilizing softmax and log-space probabilities

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The naive softmax pi_i = exp(x_i) / sum_j exp(x_j) collapses when logits are large: exp overflows to inf and the ratio becomes nan. The fix is the exp-normalize shift identity pi_i = exp(x_i - b) / sum_j exp(x_j - b) for any b, and choosing b = max_i x_i so the largest exponentiated value is exp(0) = 1 and overflow is impossible. Underflow is equally fatal — exp(-1000) = 0 in double, and the division by zero gives nan. The shifted sum is bounded between 1 and n, so it overflows and underflows simultaneously. In log-space, log p_i = x_i - logsumexp(x), where logsumexp(x) = b + log sum_j exp(x_j - b) with the same b = max choice. LSE is not only a stability trick; it is a smooth surrogate for max with m <= LSE(x) <= m + log n. The torch implementation: avoid inf/nan by normalizing first. exp-normalize computes probabilities; logsumexp computes log probabilities — each is the gradient of the other. The stable sigmoid is a two-term LSE, so sigmoid(x) = 1/(1+exp(-x)) or exp(x)/(exp(x)+1), choosing the form where the exponent is negative.

<figure class="dg">
<svg viewBox="0 0 480 288" role="img" aria-label="Softmax of 1, minus 10, 1000. Naive: exp gives 2.72, 4.5e-5 and inf, the sum is inf, the result is 0, 0, nan. Shifted by the max 1000: inputs minus 999, minus 1010, 0, exp gives 0, 0, 1, sum 1, result 0, 0, 1."><title>Softmax of 1, minus 10, 1000. Naive: exp gives 2.72, 4.5e-5 and inf, the sum is inf, the result is 0, 0, nan. Shifted by the max 1000: inputs minus 999, minus 1010, 0, exp gives 0, 0, 1, sum 1, result 0, 0, 1.</title><desc>Subtracting the max before exp keeps every term at most 1, so the sum is finite and the division works.</desc>
<defs><marker id="d129a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="172" y="24" text-anchor="middle">Naive</text>
<text class="h" x="380" y="24" text-anchor="middle">Shift by max (1000)</text>
<text class="s m" x="12" y="59">x</text>
<rect class="bx" x="75" y="40" width="195" height="30" rx="5"/><text class="s mono" x="172" y="59" text-anchor="middle">[1, −10, 1000]</text>
<rect class="bxa" x="285" y="40" width="190" height="30" rx="5"/><text class="s mono" x="380" y="59" text-anchor="middle">[−999, −1010, 0]</text>
<path class="ln" d="M172,70 V90" marker-end="url(#d129a)"/><path class="ln" d="M380,70 V90" marker-end="url(#d129a)"/>
<text class="s m" x="12" y="111">exp</text>
<rect class="bxw" x="75" y="92" width="195" height="30" rx="5"/><text class="s mono wa" x="172" y="111" text-anchor="middle">[2.72, 4.5e-5, inf]</text>
<rect class="bxa" x="285" y="92" width="190" height="30" rx="5"/><text class="s mono" x="380" y="111" text-anchor="middle">[0, 0, 1]</text>
<path class="ln" d="M172,122 V142" marker-end="url(#d129a)"/><path class="ln" d="M380,122 V142" marker-end="url(#d129a)"/>
<text class="s m" x="12" y="163">sum</text>
<rect class="bxw" x="75" y="144" width="195" height="30" rx="5"/><text class="s mono wa" x="172" y="163" text-anchor="middle">inf</text>
<rect class="bxa" x="285" y="144" width="190" height="30" rx="5"/><text class="s mono" x="380" y="163" text-anchor="middle">1</text>
<path class="ln" d="M172,174 V194" marker-end="url(#d129a)"/><path class="ln" d="M380,174 V194" marker-end="url(#d129a)"/>
<text class="s m" x="12" y="215">p</text>
<rect class="bxw" x="75" y="196" width="195" height="30" rx="5"/><text class="s mono wa" x="172" y="215" text-anchor="middle">[0, 0, nan]</text>
<rect class="bxo" x="285" y="196" width="190" height="30" rx="5"/><text class="s mono ok" x="380" y="215" text-anchor="middle">[0, 0, 1]</text>
<text class="s m" x="75" y="254">after the shift the largest term is exp(0) = 1</text>
<text class="s m" x="75" y="274">exp(−999) is 0 in float64: harmless, the sum stays ≥ 1</text>
</svg>
<figcaption>Subtracting the max before exp keeps every term at most 1, so the sum is finite and the division works.</figcaption>
</figure>

## Deep reads

### Source 1: raw.org — Introduction to the Log-Sum-Exp Trick (Robert Eisele)
**URL:** https://raw.org/book/machine-learning/log-sum-exp-trick
**Author:** Robert Eisele
- "Many models in machine learning and statistics multiply positive quantities like likelihood terms... In finite-precision arithmetic, these products can quickly overflow or underflow. The standard remedy is to work in log-space."
- "LSE(x) := log(sum_i e^{x_i}). For any finite shift a, e^{x_i} = e^a e^{x_i - a}. Hence LSE(x) = a + log(sum_i e^{x_i - a}). This identity is exact."
- "Choose m = max_i x_i. Then each shifted exponent satisfies x_i - m <= 0, so 0 < e^{x_i - m} <= 1, and at least one term is e^0 = 1."
- "The shifted sum is bounded: 1 <= sum_i e^{x_i - m} <= n. So it cannot overflow, and it cannot underflow to zero because one term is exactly 1."
- "With x = <1000, 999, 998>, e^{1000} overflows in double precision. With x = <-1000, -1001>, both exponentials underflow to zero: log(0+0) = -inf."
- "Softmax and Log-Softmax: p_i = e^{x_i}/sum_j e^{x_j}, log p_i = x_i - LSE(x). With m = max_j x_j, p_i = e^{x_i-m}/sum_j e^{x_j-m}."
- "Attention Normalization: In scaled dot-product attention, one query produces a score vector s over T keys. Directly computing e^{s_j} can overflow when logits are large, so we use the max-shift form."

<figure class="dg">
<svg viewBox="0 0 460 236" role="img" aria-label="Number line of z, the input to exp in float64. Below about minus 745 exp gives 0, above 709.8 it gives inf. Inputs 1000, 999, 998 overflow; minus 1000 and minus 1001 underflow. Subtracting the max moves the first group to 0, minus 1, minus 2 and the second to 0, minus 1."><title>Number line of z, the input to exp in float64. Below about minus 745 exp gives 0, above 709.8 it gives inf. Inputs 1000, 999, 998 overflow; minus 1000 and minus 1001 underflow. Subtracting the max moves the first group to 0, minus 1, minus 2 and the second to 0, minus 1.</title><desc>Shifting by the max moves every exponent into the safe band at or just below 0, whether the inputs were huge or very negative.</desc>
<defs><marker id="d129b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where exp(z) works in float64</text>
<g transform="translate(0,-30)">
<text class="s wa" x="20" y="84">−1000, −1001</text>
<text class="s wa" x="440" y="84" text-anchor="end">1000, 999, 998</text>
<text class="s wa" x="63" y="112" text-anchor="middle">exp → 0</text>
<text class="s ok" x="227" y="112" text-anchor="middle">finite</text>
<text class="s wa" x="394" y="112" text-anchor="middle">exp → inf</text>
<rect class="bxw" x="30" y="120" width="66" height="20"/><rect class="bxo" x="96" y="120" width="262" height="20"/><rect class="bxw" x="358" y="120" width="72" height="20"/>
<circle class="fw" cx="410" cy="130" r="5"/><circle class="fw" cx="50" cy="130" r="5"/><circle class="fo" cx="230" cy="130" r="5"/>
<text class="s m" x="96" y="158" text-anchor="middle">−745</text><text class="s m" x="358" y="158" text-anchor="middle">709.8</text>
<path class="la" d="M52,142 Q140,215 224,145" marker-end="url(#d129b)"/>
<path class="la" d="M408,142 Q320,215 236,145" marker-end="url(#d129b)"/>
<text class="s ac" x="100" y="204" text-anchor="middle">− max</text>
<text class="s ac" x="360" y="204" text-anchor="middle">− max</text>
<text class="s ok" x="230" y="226" text-anchor="middle">after: 0, −1, −2 and 0, −1</text>
<text class="s m" x="20" y="256">after the shift: every z ≤ 0, one z = 0, so 1 ≤ sum ≤ n</text>
</g>
</svg>
<figcaption>Shifting by the max moves every exponent into the safe band at or just below 0, whether the inputs were huge or very negative.</figcaption>
</figure>

### Source 2: gregorygundersen.com — The Log-Sum-Exp Trick (Gregory Gunderson)
**URL:** https://gregorygundersen.com/blog/2020/02/09/log-sum-exp
**Author:** Gregory Gunderson
- "Since each x_n is a log probability which may be very large, and either negative or positive, then exponentiating might result in under- or overflow respectively."
- "y = log(sum_n exp(x_n)) ... e^y = e^c sum_n exp(x_n - c) ... y = c + log sum_n exp(x_n - c)."
- "If we set c = max{x_1, ..., x_N}, we ensure that the largest positive exponentiated term is exp(0) = 1."
- ">>> x = np.array([1000, 1000, 1000]); np.exp(x) = array([inf, inf, inf]). Clearly, normalizing x as in (3) is impossible with its current values."
- ">>> x = np.array([-1000, -1000, -1000]); np.exp(x) = array([0., 0., 0.]). This trick still works: np.exp(x - logsumexp(x)) = array([0.33333333, 0.33333333, 0.33333333])."

### Source 3: timvieira.github.io — Exp-Normalize Trick (Tim Vieira)
**URL:** https://timvieira.github.io/blog/exp-normalize-trick
**Author:** Tim Vieira
- "The exp-normalize trick leverages the following identity to avoid numerical overflow. For any b in R: pi_i = exp(x_i - b) / sum_j exp(x_j - b)."
- "A reasonable choice is b = max_{i=1..n} x_i. With this choice, overflow due to exp is impossible — the largest number exponentiated after shifting is 0."
- "The naive implementation is terrible when there are large numbers! >>> x = np.array([1, -10, 1000]); np.exp(x)/np.exp(x).sum() → RuntimeWarning: overflow encountered in exp; RuntimeWarning: invalid value encountered in true_divide; Out: array([0., 0., nan])."
- "log pi_i = x_i - logsumexp(x), where logsumexp(x) = b + log sum_j exp(x_j - b)."
- "Exp-normalize is the gradient of log-sum-exp. So you probably need to know both tricks! If what you want to remain in log-space, that is, compute log(pi), you should use logsumexp."
- "Numerically stable sigmoid function: sigmoid(x) = 1/(1+exp(-x)) = exp(x)/(exp(x)+1) — each version covers an extreme case: x=infty and x=-infty, respectively."

<figure class="dg">
<svg viewBox="0 0 440 196" role="img" aria-label="Stable sigmoid: if x is at least 0 use 1 over 1 plus exp of minus x; otherwise use exp of x over 1 plus exp of x. Either way the exponent is at most 0."><title>Stable sigmoid: if x is at least 0 use 1 over 1 plus exp of minus x; otherwise use exp of x over 1 plus exp of x. Either way the exponent is at most 0.</title><desc>Each branch only ever calls exp on a number at most 0, so nothing overflows.</desc>
<defs><marker id="d129c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Stable sigmoid: pick the form by sign</text>
<rect class="bxa" x="170" y="36" width="100" height="30" rx="5"/><text class="s" x="220" y="56" text-anchor="middle">x ≥ 0 ?</text>
<path class="la" d="M190,66 L120,92" marker-end="url(#d129c)"/><text class="s ac" x="138" y="74">yes</text>
<path class="la" d="M250,66 L320,92" marker-end="url(#d129c)"/><text class="s ac" x="288" y="74">no</text>
<rect class="bxo" x="20" y="94" width="195" height="34" rx="5"/><text class="s mono" x="117" y="116" text-anchor="middle">1 / (1 + exp(−x))</text>
<rect class="bxo" x="225" y="94" width="195" height="34" rx="5"/><text class="s mono" x="322" y="116" text-anchor="middle">exp(x) / (1 + exp(x))</text>
<text class="s m" x="117" y="148" text-anchor="middle">−x ≤ 0: exp ≤ 1</text>
<text class="s m" x="322" y="148" text-anchor="middle">x &lt; 0: exp &lt; 1</text>
<text class="s wa" x="20" y="182">wrong form, x = 1000: inf / inf = nan</text>
</svg>
<figcaption>Each branch only ever calls exp on a number at most 0, so nothing overflows.</figcaption>
</figure>

## The single fact

**The max-shift identity**: b = max_i x_i bounds all exponentiated terms to (0, 1], so softmax/log-softmax never overflows to inf or underflows to zero, and gives a stable LSE at no extra cost.

## Source list

1. `raw-lse.md` — LSE definition and shifted form, softmax/log-softmax, LSE as max-plus-correction, attention normalization
2. `gunderson-lse.md` — LSE shift identity, max trick, logsumexp code, overflow/underflow examples
3. `vieira-expnorm.md` — shift-invariant exp-normalize, stable sigmoid, log vs probability space
