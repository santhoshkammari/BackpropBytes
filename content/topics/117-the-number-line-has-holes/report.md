# 117 — The Number Line Has Holes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The number line is not continuous: the representable numbers are spaced by ULPs that grow logarithmically with magnitude. The gap between 1 and the next representable number is epsilon_mach = β^(1-p); for binary double precision that is 2^{-52} ≈ 2.22×10^{-16}. Rounding to nearest bounds the relative error by half the gap — the critical convention distinction between the full-gap and the half-gap definitions. The gap is not constant: around 1.0 float32 next is +1.0000001, around 10,000,000 next is +8 — so relative precision is constant, absolute precision is not, and you cannot measure tiny changes in large values. Near zero ULPs are tiny, far from zero ULPs become huge. The edge cases: subnormals have fewer significant digits than normals, so rounding near zero is not exact; the underflow level (UFL) is the smallest normal number. IEEE-754 offers four rounding modes: round-to-nearest-even (the preferred default), round-toward-zero, round-up, round-down. The consequence: 1 + 1e-8 == 1 in float32 because the difference is invisible under the local ULP. Conclusion: the number line has holes everywhere, and the hole size varies with magnitude.

## Deep reads

### Source 1: MathWorld — machine epsilon as the gap between 1 and the next representable number
**URL:** https://mathworld.wolfram.com/MachineEpsilon.html
**Author:** Eric Weisstein, Wolfram MathWorld
- "Machine epsilon is the gap between 1 and the next larger representable floating-point number in a given format. For a format with base β and p significant base-β digits, including the leading digit, it is epsilon_mach = β^(1-p)."
- "For binary double precision, β=2 and p=53, giving epsilon_mach = 2^(-52), approximately 2.22×10^(-16)."
- "Machine epsilon measures the spacing of floating-point numbers near 1, not the smallest positive representable number."
- "With rounding to nearest, half this value bounds the relative rounding error for numbers in the normal range."
- "Some numerical-analysis references use 'machine epsilon' for this half-sized bound instead, so the convention must be checked when comparing formulas."

### Source 2: receiptroller — ULPs, logarithmic spacing, the growing gap
**URL:** https://receiptroller.co/en/technotes/p/machine-epsilon-rounding-ulps-explained
**Author:** Sho Shimoda
- "In floating-point arithmetic, not every number you write is a number the machine can store. Between any two representable values, there is a gap—sometimes tiny, sometimes enormous."
- "A ULP (Unit in the Last Place) is the distance between two adjacent representable floating-point numbers. For a given value x, 1 ULP(x) = spacing between x and the next representable number."
- "Floating-point numbers are logarithmically spaced—the larger the value, the more widely spaced the representable numbers. For example, around 1.0 (float32): 1.0000000, 1.0000001 (next representable number). Around 10,000,000: 10000000, 10000008 (next representable number)."
- "You cannot measure tiny changes in large values. Relative precision stays constant; absolute precision does not."
- "Near zero, ULPs are tiny. Far away from zero, ULPs become huge."
- "This is how gradient updates vanish. It's how optimizers stall."

### Source 3: CS 357 UIUC — not all reals store exactly, rounding modes, subnormals
**URL:** https://courses.grainger.illinois.edu/cs357/fa2019/references/ref-1-fp
**Author:** CS 357, University of Illinois
- "Not all real numbers can be stored exactly as floating point numbers. These numbers are rounded to a nearby floating point number, resulting in roundoff-error."
- "IEEE-754 doesn't specify exactly how to round floating point numbers, but there are several different options: round to the next nearest floating point number (preferred), round towards zero, round up, round down."
- "A normal number is defined as a floating-point number with a 1 at the start of the significand. Thus, the smallest normal number in double precision is 1.000... · 2^{-1022}. The smallest representable normal number is called the underflow level, or UFL."
- "These numbers are known as subnormal, and are stored with all zeros in the exponent. Technically, zero is also a subnormal number. It is important to note that subnormal numbers do not have as many significant digits as normal numbers."

## The single fact

The number line has holes: ULPs grow logarithmically, 1 ULP near 1.0 float32 is +1e-7 while near 10,000,000 it is +8.

## Source list

1. `mathworld-eps.md` — epsilon as the gap, β^(1-p), half-gap convention, beta=2, p=53
2. `receiptroller-ulps.md` — ULPs, logarithmic spacing, growing gap, the resolution at magnitude
3. `cs357-round.md` — roundoff error, rounding modes, subnormals with fewer digits, the UFL floor
