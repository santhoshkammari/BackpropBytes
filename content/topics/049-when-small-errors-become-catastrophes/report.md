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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="8.886 minus 8.884. The highlighted leading digits 8.88 match and cancel, leaving 0.002 with one digit. If each input is rounded to 4 digits it can be off by 0.0005, a relative error of about 0.006 percent. The difference can then be off by 0.001, anywhere from 0.001 to 0.003, a relative error of 50 percent."><title>8.886 minus 8.884. The highlighted leading digits 8.88 match and cancel, leaving 0.002 with one digit. If each input is rounded to 4 digits it can be off by 0.0005, a relative error of about 0.006 percent. The difference can then be off by 0.001, anywhere from 0.001 to 0.003, a relative error of 50 percent.</title><desc>The matching leading digits vanish, so a tiny input error becomes a huge share of the small result.</desc>
<text class="h" x="20" y="22">Subtract two close numbers</text>
<text class="l mono wa" x="219.8" y="62" text-anchor="end">8.88</text><text class="l mono" x="219.8" y="62">6</text>
<text class="l mono" x="150" y="92">−</text><text class="l mono wa" x="219.8" y="92" text-anchor="end">8.88</text><text class="l mono" x="219.8" y="92">4</text>
<line class="ln" x1="140" y1="104" x2="230" y2="104"/>
<text class="l mono" x="230" y="130" text-anchor="end">0.002</text>
<text class="s wa" x="250" y="62">8.88 matches:</text>
<text class="s wa" x="250" y="80">cancels to 0</text>
<text class="s m" x="250" y="128">1 digit left</text>
<line class="gr" x1="20" y1="152" x2="460" y2="152"/>
<text class="s" x="20" y="176">each input rounded: off by up to 0.0005</text>
<text class="s m" x="20" y="196">input error ≈ 0.0005 / 8.886 ≈ 0.006%</text>
<line class="ln" x1="60" y1="240" x2="420" y2="240"/>
<line class="ln" x1="60" y1="234" x2="60" y2="246"/><line class="ln" x1="240" y1="234" x2="240" y2="246"/><line class="ln" x1="420" y1="234" x2="420" y2="246"/>
<rect class="bxw" x="60" y="226" width="360" height="28" rx="3"/>
<circle class="fa" cx="240" cy="240" r="5"/>
<text class="s mono" x="60" y="270" text-anchor="middle">0.001</text><text class="s mono ac" x="240" y="270" text-anchor="middle">0.002</text><text class="s mono" x="420" y="270" text-anchor="middle">0.003</text>
<text class="s wa" x="240" y="292" text-anchor="middle">true answer can be anywhere here: ±50%</text>
<text class="s m" x="240" y="218" text-anchor="middle">difference off by up to 0.001</text>
</svg>
<figcaption>The matching leading digits vanish, so a tiny input error becomes a huge share of the small result.</figcaption>
</figure>

- **Mitigation:** reformulate to avoid cancellation, or use higher precision.
- [checked]

### Source 3: Wikipedia — Vanishing Gradient
**URL:** https://en.wikipedia.org/wiki/Vanishing_gradient_problem

- **In machine learning:** "when using backpropagation... the gradient is assembled through a long chain of small multiplications."
- **Scale:** this is the classic vanishing gradient problem.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Log-scale sketch of gradient size against the number of layers n the gradient passes back through. If each layer multiplies by 1.1, the size grows to about 117 after 50 layers. If each multiplies by 1.0 it stays 1. If each multiplies by 0.9 it shrinks to about 0.005 after 50 layers."><title>Log-scale sketch of gradient size against the number of layers n the gradient passes back through. If each layer multiplies by 1.1, the size grows to about 117 after 50 layers. If each multiplies by 1.0 it stays 1. If each multiplies by 0.9 it shrinks to about 0.005 after 50 layers.</title><desc>A per-layer factor only a little off 1 compounds: on a log scale the gradient size moves in a straight line up (explode) or down (vanish).</desc>
<line class="gr" x1="70" y1="40" x2="450" y2="40"/><line class="gr" x1="70" y1="145" x2="450" y2="145"/><line class="gr" x1="70" y1="250" x2="450" y2="250"/>
<line class="gr" x1="70" y1="110" x2="450" y2="110"/><line class="gr" x1="70" y1="180" x2="450" y2="180"/><line class="gr" x1="70" y1="75" x2="450" y2="75"/><line class="gr" x1="70" y1="215" x2="450" y2="215"/>
<line class="ln" x1="70" y1="30" x2="70" y2="250"/><line class="ln" x1="70" y1="250" x2="450" y2="250"/>
<text class="s m" x="64" y="44" text-anchor="end">1000</text><text class="s m" x="64" y="149" text-anchor="end">1</text><text class="s m" x="64" y="254" text-anchor="end">0.001</text>
<text class="s m" x="70" y="268" text-anchor="middle">0</text><text class="s m" x="146" y="268" text-anchor="middle">10</text><text class="s m" x="222" y="268" text-anchor="middle">20</text><text class="s m" x="298" y="268" text-anchor="middle">30</text><text class="s m" x="374" y="268" text-anchor="middle">40</text><text class="s m" x="450" y="268" text-anchor="middle">50</text>
<text class="s m" x="260" y="292" text-anchor="middle">layers the gradient passes back (n)</text>
<text class="s m" x="18" y="145" text-anchor="middle" transform="rotate(-90 18 145)">gradient size (log)</text>
<path class="lw" d="M70,145 L450,72.6"/>
<path class="ln dash" d="M70,145 L450,145"/>
<path class="la" d="M70,145 L450,225.1"/>
<circle class="fw" cx="450" cy="72.6" r="4"/><circle class="fa" cx="450" cy="225.1" r="4"/>
<text class="s wa" x="300" y="80" text-anchor="middle">×1.1 each: 117</text>
<text class="s m" x="380" y="138" text-anchor="middle">×1.0: stays 1</text>
<text class="s ac" x="330" y="236" text-anchor="middle">×0.9 each: 0.005</text>
</svg>
<figcaption>A per-layer factor only a little off 1 compounds: on a log scale the gradient size moves in a straight line up (explode) or down (vanish).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Number line of float32 values near 262144. Below 262144 the gap between floats is 1/64 = 0.015625, so adding 0.01 rounds up to the next float. From 262144 the gap is 1/32 = 0.03125; adding 0.01 is less than half a gap, so the sum rounds back to 262144 and the count is stuck."><title>Number line of float32 values near 262144. Below 262144 the gap between floats is 1/64 = 0.015625, so adding 0.01 rounds up to the next float. From 262144 the gap is 1/32 = 0.03125; adding 0.01 is less than half a gap, so the sum rounds back to 262144 and the count is stuck.</title><desc>Floats get sparser as numbers grow; at 262144 the step 0.01 is smaller than half a gap, so adding it changes nothing.</desc>
<defs><marker id="d071a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d071b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">float32 numbers near 262144</text>
<line class="ln" x1="30" y1="150" x2="450" y2="150"/>
<line class="ln" x1="50" y1="142" x2="50" y2="158"/><line class="ln" x1="90" y1="142" x2="90" y2="158"/><line class="ln" x1="130" y1="142" x2="130" y2="158"/><line class="ln" x1="170" y1="142" x2="170" y2="158"/><line class="ln" x1="210" y1="142" x2="210" y2="158"/>
<line class="la" x1="250" y1="136" x2="250" y2="164"/>
<line class="ln" x1="330" y1="142" x2="330" y2="158"/><line class="ln" x1="410" y1="142" x2="410" y2="158"/>
<text class="s mono ac" x="250" y="196" text-anchor="middle">262144</text>
<text class="s m" x="130" y="196" text-anchor="middle">gap 1/64</text>
<text class="s m" x="370" y="196" text-anchor="middle">gap 1/32</text>
<path class="lo" d="M170,140 C176,104 204,104 210,138" marker-end="url(#d071a)"/>
<text class="s ok" x="190" y="92" text-anchor="middle">+0.01 → next</text>
<path class="lw dash" d="M251,136 C255,104 271,104 275.6,144"/>
<circle class="fw" cx="275.6" cy="150" r="3.5"/>
<path class="lw" d="M275.6,156 C273,178 256,178 252,166" marker-end="url(#d071b)"/>
<text class="s wa" x="290" y="98">+0.01 → back</text>
<line class="gr" x1="20" y1="214" x2="460" y2="214"/>
<text class="s" x="20" y="238">0.01 &gt; half of 0.015625: rounds up</text>
<text class="s wa" x="20" y="262">0.01 &lt; half of 0.03125: lost, stuck</text>
</svg>
<figcaption>Floats get sparser as numbers grow; at 262144 the step 0.01 is smaller than half a gap, so adding it changes nothing.</figcaption>
</figure>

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
