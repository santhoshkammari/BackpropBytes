# 118 — When Small Errors Become Catastrophes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Catastrophic cancellation is when you subtract two quantities that agree in their leading digits: the subtraction cancels the leading digits that agree and leaves mostly the rounding errors, so the result can have no correct digits at all, and can be negative. On the mantissa level: a = 1.1011·2¹ and b = 1.1010·2¹, a − b = 0.0001???·2¹ → normalized 1.???·2⁻³. There is no data for the missing digits — the result accurate to a single significant digit. The scholarly case: the textbook variance formula E[x²] − (E[x])², where both terms are large when the variance is small relative to the mean squared — a strategy keeping a running variance of returns over the day sometimes reports a negative variance. The fix principle is to rearrange the computation so that the subtraction happens before the squaring, on quantities of the size of the answer — which is exactly why Welford's algorithm takes the deviation before squaring. Related failure modes: adding small numbers to large ones loses low-order bits; 0.1 + 0.2 ≠ 0.3 is the representation lie. The cancellation rule: only the cancellation of leading digits matters, so the answer is only as exact as the subtracted digits.

## Deep reads

### Source 1: Geodesic — catastrophic cancellation: subtracting nearly-equal quantities magnifies relative error
**URL:** https://geodesicpartners.co.uk/qd-numerical-stability
**Author:** Dylan (Geodesic, Quant Developer HFT course)
- "The textbook formula computes variance as E[x²] − (E[x])². Each term is computed with a small relative error."
- "When the variance is small compared with the mean squared (prices near 4000 moving by a few ticks, for example), the two terms are large and nearly equal. Subtracting them cancels the leading digits that agree and leaves mostly the rounding errors: the result can have no correct digits at all, and can be negative."
- "That is catastrophic cancellation: subtraction of nearly equal quantities magnifies their relative errors."
- "The fix is to rearrange the computation so that the subtraction happens before the squaring, on quantities of the size of the answer."

<figure class="dg">
<svg viewBox="0 0 460 336" role="img" aria-label="Prices 4000, 4001, 4002 have variance 0.667. The textbook formula subtracts 16,008,001 from 16,008,001.67; float32 has a gap of 1 there and returns 0. Subtracting the mean first gives deviations minus 1, 0, 1 and the right answer 0.667."><title>Prices 4000, 4001, 4002 have variance 0.667. The textbook formula subtracts 16,008,001 from 16,008,001.67; float32 has a gap of 1 there and returns 0. Subtracting the mean first gives deviations minus 1, 0, 1 and the right answer 0.667.</title><desc>Squaring first makes two huge, almost equal numbers whose difference falls below float32's gap; subtracting first keeps the numbers small.</desc>
<defs><marker id="d127b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="20">x = 4000, 4001, 4002 (true variance 0.667)</text>
<text class="h" x="20" y="48">Textbook: square, then subtract</text>
<rect class="bx" x="20" y="60" width="420" height="52" rx="5"/>
<text class="mono" x="30" y="81">E[x²]</text><text class="mono" x="97" y="81">= 16,008,001.67</text>
<text class="mono" x="30" y="101">(E[x])²</text><text class="mono" x="97" y="101">= 16,008,001</text>
<text class="s wa" x="290" y="91">8 digits agree</text>
<text class="s m" x="20" y="134">float32 gap near 16 million is 1, so .67 is lost</text>
<rect class="bxw" x="20" y="146" width="420" height="34" rx="5"/>
<text class="mono wa" x="230" y="168" text-anchor="middle">float32 result: 0.0 (true 0.667)</text>
<line class="gr" x1="20" y1="200" x2="440" y2="200"/>
<text class="h" x="20" y="228">Fix: subtract, then square</text>
<rect class="bxa" x="20" y="240" width="420" height="32" rx="5"/>
<text class="mono" x="230" y="261" text-anchor="middle">x − mean = −1, 0, +1</text>
<path class="lo" d="M230,272 V292" marker-end="url(#d127b)"/>
<rect class="bxo" x="20" y="294" width="420" height="32" rx="5"/>
<text class="mono ok" x="230" y="315" text-anchor="middle">mean of squares = 2/3 = 0.667</text>
</svg>
<figcaption>Squaring first makes two huge, almost equal numbers whose difference falls below float32's gap; subtracting first keeps the numbers small.</figcaption>
</figure>

### Source 2: Wikipedia — Algorithms for calculating variance: loss of significance in the textbook formula
**URL:** https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
**Author:** Wikipedia editors
- "The textbook formula computes variance as E[x²] − (E[x])². ... Subtracting them cancels the leading digits that agree and leaves mostly the rounding errors: the result can have no correct digits at all, and can be negative."
- "A numerically unstable algorithm ... the textbook approach is always the worst" (empirical comparison across 8 schemes).
- "These formulas suffer from numerical instability, as they repeatedly subtract a small number from a big number which scales with n."
- "For a particularly robust two-pass algorithm for computing the variance, one can first compute and subtract an estimate of the mean, and then use this algorithm on the residuals."

### Source 3: CS 357 UIUC — the subtraction example where leading bits cancel
**URL:** https://courses.grainger.illinois.edu/cs357/fa2019/references/ref-1-fp
**Author:** CS 357, University of Illinois
- "Floating point subtraction works much the same way that addition does. However, problems occur when you subtract two numbers of similar magnitude."
- "For example, in order to subtract b = (1.1010)₂ · 2¹ from a = (1.1011)₂ · 2¹ in a floating point system with only 4 bits in the fractional part, this would look like: a = 1.1011???, b = 1.1010???, a − b = 0.0001???. When we normalize the result, we get 1.???·2⁻³. There is no data to indicate what the missing digits should be. Although the floating point number will be stored with 4 digits in the fractional, it will only be accurate to a single significant digit."
- "This loss of significant digits is known as catastrophic cancellation."

<figure class="dg">
<svg viewBox="0 0 440 262" role="img" aria-label="a equals 1.1011 times 2 to the 1 and b equals 1.1010 times 2 to the 1. In a minus b the first four bits cancel, leaving 0.0001 times 2 to the 1. Normalized it is 1 point four unknown bits times 2 to the minus 3."><title>a equals 1.1011 times 2 to the 1 and b equals 1.1010 times 2 to the 1. In a minus b the first four bits cancel, leaving 0.0001 times 2 to the 1. Normalized it is 1 point four unknown bits times 2 to the minus 3.</title><desc>The equal leading bits cancel; after normalizing, only one bit carries real information and the rest of the fraction is unknown.</desc>
<defs><marker id="d127a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">4 fraction bits: a − b</text>
<text x="20" y="59">a</text>
<rect class="bx" x="120" y="40" width="26" height="28"/><text class="mono" x="133" y="59" text-anchor="middle">1</text><text class="mono" x="152" y="59" text-anchor="middle">.</text>
<rect class="bx" x="158" y="40" width="26" height="28"/><text class="mono" x="171" y="59" text-anchor="middle">1</text>
<rect class="bx" x="184" y="40" width="26" height="28"/><text class="mono" x="197" y="59" text-anchor="middle">0</text>
<rect class="bx" x="210" y="40" width="26" height="28"/><text class="mono" x="223" y="59" text-anchor="middle">1</text>
<rect class="bx" x="236" y="40" width="26" height="28"/><text class="mono" x="249" y="59" text-anchor="middle">1</text>
<rect class="bx dash" x="262" y="40" width="78" height="28"/><text class="mono m" x="301" y="59" text-anchor="middle">???</text>
<text x="350" y="59">× 2¹</text>
<text x="20" y="99">b</text>
<rect class="bx" x="120" y="80" width="26" height="28"/><text class="mono" x="133" y="99" text-anchor="middle">1</text><text class="mono" x="152" y="99" text-anchor="middle">.</text>
<rect class="bx" x="158" y="80" width="26" height="28"/><text class="mono" x="171" y="99" text-anchor="middle">1</text>
<rect class="bx" x="184" y="80" width="26" height="28"/><text class="mono" x="197" y="99" text-anchor="middle">0</text>
<rect class="bx" x="210" y="80" width="26" height="28"/><text class="mono" x="223" y="99" text-anchor="middle">1</text>
<rect class="bx" x="236" y="80" width="26" height="28"/><text class="mono" x="249" y="99" text-anchor="middle">0</text>
<rect class="bx dash" x="262" y="80" width="78" height="28"/><text class="mono m" x="301" y="99" text-anchor="middle">???</text>
<text x="350" y="99">× 2¹</text>
<path class="ln" d="M120,118 H340"/>
<text x="20" y="147">a − b</text>
<rect class="bxw" x="120" y="128" width="26" height="28"/><text class="mono wa" x="133" y="147" text-anchor="middle">0</text><text class="mono" x="152" y="147" text-anchor="middle">.</text>
<rect class="bxw" x="158" y="128" width="26" height="28"/><text class="mono wa" x="171" y="147" text-anchor="middle">0</text>
<rect class="bxw" x="184" y="128" width="26" height="28"/><text class="mono wa" x="197" y="147" text-anchor="middle">0</text>
<rect class="bxw" x="210" y="128" width="26" height="28"/><text class="mono wa" x="223" y="147" text-anchor="middle">0</text>
<rect class="bxa" x="236" y="128" width="26" height="28"/><text class="mono ac" x="249" y="147" text-anchor="middle">1</text>
<rect class="bx dash" x="262" y="128" width="78" height="28"/><text class="mono m" x="301" y="147" text-anchor="middle">???</text>
<text x="350" y="147">× 2¹</text>
<text class="s wa" x="160" y="176" text-anchor="middle">4 leading bits cancel</text>
<path class="ln" d="M249,158 V194" marker-end="url(#d127a)"/><text class="s m" x="258" y="182">renormalize</text>
<text x="20" y="219">result</text>
<rect class="bxa" x="236" y="200" width="26" height="28"/><text class="mono ac" x="249" y="219" text-anchor="middle">1</text><text class="mono" x="268" y="219" text-anchor="middle">.</text>
<rect class="bxw dash" x="274" y="200" width="104" height="28"/><text class="mono wa" x="326" y="219" text-anchor="middle">????</text>
<text x="386" y="219">× 2⁻³</text>
<text class="s m" x="20" y="252">only 1 bit is real data; ? = nothing to fill it with</text>
</svg>
<figcaption>The equal leading bits cancel; after normalizing, only one bit carries real information and the rest of the fraction is unknown.</figcaption>
</figure>

## The single fact

Cancellation: subtract two nearly-equal quantities and the leading digits cancel, the rounding errors dominate, and the result can be negative — the negative-variance textbook formula is the case study.

## Source list

1. `geodesic-cancellation.md` — catastrophic cancellation definition, the negative-variance example, the rearrangement fix
2. `wiki-variance.md` — loss of significance in text formula, empirical worst-case, the two-pass refinement
3. `cs357-sub.md` — the mantissa-level example where leading bits cancel and only one digit is accurate
