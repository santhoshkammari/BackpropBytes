# 116 — Computers Lie About Numbers

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Computers lie about numbers because float representation is approximate. 0.1 in binary is the infinitely repeating 0.00011001100110011..., so it stores the closest representable value. IEEE-754 layout: single-precision is 1-bit sign, 8-bit exponent biased +127, 23-bit fraction, epsilon_m = 2^{-23}; double-precision is 1-bit sign, 11-bit exponent biased +1023, 52-bit fraction, epsilon_m = 2^{-52}. Two conventions of epsilon: the full gap (distance from 1 to the next representable number) and the half-gap bound (the maximum relative error for round-to-nearest). Rounding is round-to-nearest-even, which reduces bias. The precision table: float32 ≈ 7 digits of precision, float64 ≈ 16 digits of precision. The canonical lie: 0.1 + 0.2 = 0.30000000000000004, so `a + b === c` is false — not a bug, the representation. The bound: |x − fl(x)|/|x| ≤ ε_m. Conclusion: equality checks on floats are wrong; compare with a tolerance; the lie is a feature of the representation.

## Deep reads

### Source 1: CS 357 UIUC — IEEE-754 machinery, 0.1 repeating, machine epsilon
**URL:** https://courses.grainger.illinois.edu/cs357/fa2019/references/ref-1-fp
**Author:** CS 357, University of Illinois
- "Not all fractions can be represented in binary using a finite number of digits. For example, if you try the above technique on a number like 0.1, you will find that the remaining fraction begins to repeat: 2 · .1 = .2, 2 · .2 = .4, 2 · .4 = .8, 2 · .8 = 1.6, 2 · .6 = 1.2, ... the decimal 0.1 will be represented in binary as the infinitely repeating series (0.00011001100110011...)₂."
- IEEE-754 double: "1-bit sign, 11-bit exponent m, 52-bit fractional part f. The exponent is shifted by 1023. ... the largest possible exponent is 1023, and the smallest possible exponent is −1022."
- Machine epsilon: "ε_m = 2⁻²³ (single), ε_m = 2⁻⁵² (double). Note: There are many definitions of machine epsilon ... We will always use the values from the 'gap' definition above."
- Relative error: "∥x − fl(x)∥ / ∥x∥ ≤ ε_m."
- "Not all real numbers can be stored exactly as floating point numbers. These numbers are rounded to a nearby floating point number, resulting in roundoff-error. IEEE-754 doesn't specify exactly how to round floating point numbers, but there are several different options: round to the next nearest floating point number (preferred), round towards zero, round up, round down."

### Source 2: receiptroller — machine epsilon, ULPs, rounding, float32/float64
**URL:** https://receiptroller.co/en/technotes/p/machine-epsilon-rounding-ulps-explained
**Author:** Sho Shimoda
- "Machine epsilon (often written as ε or eps) is the smallest number you can add to 1.0 such that the result is distinguishable from 1.0 in floating-point arithmetic."
- "For float32: ε ≈ 1.1920929 × 10⁻⁷. For float64: ε ≈ 2.220446049250313 × 10⁻¹⁶. This means float32 has about 7 decimal digits of precision, and float64 has about 16."
- "Why does epsilon matter? Because it defines the limit of meaningful information you can expect from a computation. If an algorithm requires precision beyond ε, it will inevitably fail."
- "Rounding: Because most real numbers cannot be represented exactly, every floating-point operation typically requires a rounding step. IEEE 754 defines several rounding modes, but the default — the most common — is: Round to nearest, ties to even. Pick the representable number that is closest to the true result."
- "Consider checking whether 1 + 1e-8 == 1 in float32. 1e-8 is smaller than machine epsilon (≈ 1.19e-7). So float32 treats 1 + 1e-8 → 1. The difference disappears. Not 'becomes very small'—it becomes literally unrepresentable."

### Source 3: 0.1 + 0.2 ≠ 0.3 — the canonical lie in practice
**URL:** https://medium.com/@olivier.s/demystifying-floating-point-arithmetic-why-0-1-0-2-0-3-673b9c4bcf9a
**Author:** Olivier Soulet
- "Since binary is a base-2 numbering system, some decimal fractions cannot be represented precisely in binary, just as 1/3 cannot be represented precisely as a decimal fraction."
- "The repeating binary fraction for 0.2 implies that the binary representation is an approximation and not an exact representation."
- "var result = 0.1 + 0.2; console.log(result); → 0.30000000000000004 ... The result is not precisely equal to 0.3, but instead, it is a binary approximation. ... console.log(a + b === c); → false."
- "The fundamental point remains that the IEEE-754 binary floating-point used by float and double is really fast to calculate and useful for lots of things, but inherently imprecise for some values, and so you get that kind of issue. With float, you get true for 0.1 + 0.2 == 0.3, but you get false for 0.1 + 0.6 == 0.7."

## The single fact

Computers lie because 0.1 is the repeating binary 0.000110011..., and float32 keeps ≈ 7 digits while float64 keeps ≈ 16; 0.1 + 0.2 = 0.30000000000000004 is not a bug.

## Source list

1. `cs357-ieee754.md` — IEEE-754 layout, 0.1 repeating binary, epsilon as gap, relative-error bound, rounding modes
2. `receiptroller-eps.md` — epsilon as limit of meaningful info, float32/float64 precision, ULP, round-to-nearest-even
3. `0102-03.md` — the canonical lie: 0.1 + 0.2 ≠ 0.3 in JS, float vs double behaviour
