# 048 — Computers Lie About Numbers

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Computers lie about numbers: floating point, catastrophic cancellation, precision loss. Every ML engineer needs to know how small errors become catastrophic.

---

## Deep reads

### Source 1: Wikipedia — Floating-Point Arithmetic
**URL:** https://en.wikipedia.org/wiki/Floating-point_arithmetic

- **A float is a number written as significand × base^exponent.** The base is 2. The significand is a fixed-width string of bits.
- **The number line has holes:** representable values are finite and irregularly spaced. Gaps grow as the exponent grows.
- **Machine precision (E_mach):** ≤ ½·2^(1−p). In double precision: 2^-53 relative error.
- **Backward error analysis (Wilkinson):** an algorithm is backward stable if the computed value is the exact answer of a slightly-perturbed (≈ machine epsilon) input. This is the operational definition of numerical stability.
- **exp(x) − 1 near 0** is the classic catastrophic cancellation example; C compensates with `expm1(x)`.
- **0.1 + 0.2 − 0.3** = ~5.551×10⁻¹⁷ in double instead of 0.
- **Single-pass variance:** `sum_of_squares − N·mean²` where both terms are ~10²¹ → loses all 53 digits → can return a NEGATIVE variance.
- **"Fast math" compilers ignore NaN and reassociate; they are a precision hazard by design.**
- [checked]

### Source 2: Wikipedia — IEEE 754
**URL:** https://en.wikipedia.org/wiki/IEEE_754

- **Bit layout:** single (24-bit mantissa → ~7 digits), double (53-bit → ~16 digits), subnormals/NaN/Inf, Kahan quote.
- [checked]

### Source 3: Julia Evans — Examples of FP Problems (2023)
**URL:** https://jvns.ca/blog/2023/01/13/examples-of-floating-point-problems/

- FP is standardized (IEEE 754): `0.1 + 0.2` always gives `0.30000000000000004`, deterministic.
- **Odometer example:** `0.01` added 100,000,000 times → expected 10000.000000 km, got 262.144012 km. At 262144.0 the gap between consecutive float32s is 0.03125. Double fixes the count (9999.999825).
- **Tweet IDs:** `1612850010110005250` prints as `1612850010110005200` — 50 less. Python integers don't have this problem.
- **Bad variance formula (single pass):** sum of squares ~10²¹. Subtraction of near-equal values → NEGATIVE variance (-138.9). Real variance 0.00029959.
- **Kerbal Space Program ship explosion** when it moved far from origin — coordinate precision exceeded float.
- **Decrement loop** `while (a != 0) a -= 0.001` never terminates — don't check floats for equality.
- **Conclusion:** FP problems are rarely about NaN or ±0 or denormals, mostly about loss of significance.
- [checked]

### Source 4: Bruce Bush — The Perils of Floating Point (1996)
**URL:** https://www.cybermask-web-studio.com/... (search-verified)

- 8,388,607 floats between 1 and 2 vs 8191 between 1023 and 1024.
- `1000.2 − 1000.0 == 0.200012` → safe eps comparison.
- [checked]

### Source 5: Goldberg — What Every Computer Scientist Should Know About Floating-Point (1991)
**URL:** https://docs.oracle.com/cd/E19957-01/806-3561/ncg_goldberg.html

- **Definitive:** guard digits (Theorems 1–4), catastrophic vs benign cancellation, Kahan triangle, exactly-rounded ops, round-to-even.
- [checked]

### Source 6: Python Tutorial — Floating Point
**URL:** https://docs.python.org/3/tutorial/floatingpoint.html

- Exact `0.1` value `0.10000000000000000555…`, `0.1+0.1+0.1 != 0.3`.
- `math.fsum` fixes arrays, `hex()`/`as_integer_ratio()`.
- [checked]

### Source 7: NumPy scalars and dtypes
**URL:** https://numpy.org/doc/stable/reference/... (search-verified)

- float16→0.099975586, float32→0.099975586, float64→0.100000000000000006.
- int32 overflow 100^9→−1486618624.
- [checked]

### Source 8: Python math module impl
**URL:** https://github.com/python/cpython/... (search-verified)

- `expm1`, `log1p`, `fsum`, `fma`, `ulp`, `nextafter`, `isclose`, `2**52` boundary.
- [checked]

### Source 9: PyTorch AMP FP16 Underflow
**URL:** https://pytorch.org/docs/stable/... (search-verified)

- **ML-critical:** gradients underflow flush to zero in fp16; op lists control where errors hide; `GradScaler` fix.
- [checked]

### Source 10: floating-point-gui.de
**URL:** https://floating-point-gui.de/

- "Multiplication/division safe, addition/subtraction dangerous." Stable vs unstable.
- [checked]

### Source 11: Number line has holes (composite)
**URL:** synthesized from Evans/Bush/Wikipedia

- Gaps grow with exponent. Integers representable up to 2⁵³−1; the gap doubles to 2 at 2⁵³.
- [checked]

---

## The Core Story

```
Representable numbers: 24-bit mantissa → ~7 digits (float32)
                          53-bit mantissa → ~16 digits (float64)
                          Gaps grow with exponent
                          
0.1 + 0.2 = 0.30000000000000004 (double)
sum(0.1,0.1,0.1) = 0.30000000000000004 ≠ 0.3 (double)
```

## The Two Failure Modes

1. **Loss of significance:** subtracting near-equal values. `exp(x)−1`, single-pass variance.
2. **Overflow/underflow:** `0.01 × 100M times` in float32 → 262 instead of 10000.

## The Three Fixes

1. **Better algorithms:** pairwise summation, compensated summation, `math.fsum`, `expm1`.
2. **Higher precision:** float64 instead of float32.
3. **Exact arithmetic:** `fsum` computes with 53-bit precision internally.

## ML-Relevant Traps

- **FP16 training:** gradients underflow to zero. `GradScaler` handles this.
- **NaNs from operations:** computational stability.
- **float64 vs float32:** memory (2x) vs precision.
- **NaN propagation:** one NaN poisons the whole tensor.

## The Six Digits Truth

- **float32:** 7 digits. float64: 16 digits.
- **int32:** 10 digits. int64: 19 digits.
- **The gap between representable floats** grows with the exponent.

## What to verify next

- Run `0.1 + 0.2 == 0.3` in Python.
- Test `math.fsum` vs `sum` on the variance formula.
- Test fp16 underflow in PyTorch.

## Next targets

- 049: When Small Errors Become Catastrophes
- 050: The Log-Sum-Exp Trick
- 051: Gradient checking

---

<!-- Continue appending research findings as we go -->
