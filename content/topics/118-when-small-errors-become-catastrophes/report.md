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

## The single fact

Cancellation: subtract two nearly-equal quantities and the leading digits cancel, the rounding errors dominate, and the result can be negative — the negative-variance textbook formula is the case study.

## Source list

1. `geodesic-cancellation.md` — catastrophic cancellation definition, the negative-variance example, the rearrangement fix
2. `wiki-variance.md` — loss of significance in text formula, empirical worst-case, the two-pass refinement
3. `cs357-sub.md` — the mantissa-level example where leading bits cancel and only one digit is accurate
