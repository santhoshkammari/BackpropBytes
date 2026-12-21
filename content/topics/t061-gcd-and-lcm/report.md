# 61 — GCD and LCM

**Part:** Data Structures & Algorithms (Coding Interviews) > Bit Manipulation & Math
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

The **greatest common divisor** of two integers a and b is the largest positive integer that divides both of them; the **least common multiple** is the smallest positive integer that both of them divide. For 12 and 18 that is gcd = 6 and lcm = 36, and the two answers are tied together by 6 · 36 = 216 = 12 · 18.

Both operations are old and everywhere. Euclid's algorithm for the gcd is in Book VII of the *Elements* (around 300 BC) and is usually called the oldest algorithm still in use. The lcm shows up whenever periodic things line up: two buses every 12 and 18 minutes meet again after 36, gears with 12 and 18 teeth realign after 36 teeth. In interviews the pair appears as a warm-up (LeetCode 1979), inside other patterns (rotate an array by k, normalize a slope, GCD of strings, water jug), and as the door to modular arithmetic, which is topic 62.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="12 is 2 squared times 3 and 18 is 2 times 3 squared. The gcd takes the smaller exponent of each prime: 2 to the 1 times 3 to the 1 equals 6. The lcm takes the larger: 2 squared times 3 squared equals 36.">
<text class="h" x="240" y="22" text-anchor="middle">gcd takes min, lcm takes max</text>
<text class="s m" x="180" y="52" text-anchor="middle">p = 2</text>
<text class="s m" x="280" y="52" text-anchor="middle">p = 3</text>
<text class="s" x="24" y="86">12</text>
<rect class="bx" x="162" y="68" width="36" height="26"/>
<text class="s mono" x="180" y="86" text-anchor="middle">2</text>
<rect class="bx" x="262" y="68" width="36" height="26"/>
<text class="s mono" x="280" y="86" text-anchor="middle">1</text>
<text class="s" x="24" y="122">18</text>
<rect class="bx" x="162" y="104" width="36" height="26"/>
<text class="s mono" x="180" y="122" text-anchor="middle">1</text>
<rect class="bx" x="262" y="104" width="36" height="26"/>
<text class="s mono" x="280" y="122" text-anchor="middle">2</text>
<path class="gr dash" d="M24,142 H456"/>
<text class="s ac" x="24" y="172">gcd</text>
<text class="s m" x="24" y="186">(min)</text>
<rect class="bxo" x="162" y="154" width="36" height="26"/>
<text class="s mono" x="180" y="172" text-anchor="middle">1</text>
<rect class="bxo" x="262" y="154" width="36" height="26"/>
<text class="s mono" x="280" y="172" text-anchor="middle">1</text>
<text class="s ok" x="320" y="172">= 2¹·3¹ = 6</text>
<text class="s ac" x="24" y="210">lcm</text>
<text class="s m" x="24" y="224">(max)</text>
<rect class="bxa" x="162" y="192" width="36" height="26"/>
<text class="s mono" x="180" y="210" text-anchor="middle">2</text>
<rect class="bxa" x="262" y="192" width="36" height="26"/>
<text class="s mono" x="280" y="210" text-anchor="middle">2</text>
<text class="s ac" x="320" y="210">= 2²·3² = 36</text>
<text class="s m" x="240" y="242" text-anchor="middle">6 · 36 = 216 = 12 · 18</text>
</svg>
<figcaption>Write both numbers as prime powers: the gcd keeps the smaller exponent of each prime and the lcm keeps the larger.</figcaption>
</figure>

## Deep reads

### Source 1: cp-algorithms — Euclidean algorithm for computing the GCD
**URL:** https://cp-algorithms.com/algebra/euclid-algorithm.html
- The whole algorithm is the identity `gcd(a, b) = gcd(b, a mod b)`, applied until `b = 0`; then `a` is the answer.
- The remainder is always smaller than the divisor, so the second argument strictly shrinks and the loop terminates.
- Running time is `O(log min(a, b))`, and the worst case is a pair of consecutive Fibonacci numbers.
- The same loop handles negative inputs once you work with absolute values (Python's `%` already returns a non-negative remainder for a positive modulus).

### Source 2: MathWorld — Lamé's Theorem
**URL:** https://mathworld.wolfram.com/LamesTheorem.html
- "For n>=1, let u and v be integers with u>v>0 such that the Euclidean algorithm applied to u and v requires exactly n division steps and such that u is as small as possible satisfying these conditions. Then u=F_(n+2) and v=F_(n+1), where F_k is a Fibonacci number."
- "The number of steps in the Euclidean algorithm never exceeds 5 times the number of digits in the smaller number."
- More precisely, for `0 < v < 10^d` the step count is at most `floor(d·ln10/lnφ + ln(3−φ)/lnφ)`, with φ the golden ratio.

### Source 3: MathWorld — Euclidean Algorithm
**URL:** https://mathworld.wolfram.com/EuclideanAlgorithm.html
- The recurrence for the step count is `T(m,n) = 1 + T(n, m mod n)` for `m ≥ n`, and `T(m,0) = 0`.
- "Heilbronn showed that the average number of steps is `12 ln2 / π² ln n = 0.843 ln n`" over all pairs `(n, b)` with `b < n`; so typical inputs are much faster than the Fibonacci worst case.
- Using least absolute remainders (the remainder closest to zero, possibly negative) gives the shortest run (Kronecker).
- The maximum step counts for n = 1, 2, 3, ... start 1, 2, 2, 3, 2, 3, 4, 3, 3, 4, 4, 5, ... (OEIS A034883).

### Source 4: NIST Dictionary of Algorithms and Data Structures — binary GCD
**URL:** http://www.nist.gov/dads/HTML/binaryGCD.html
- "Compute the greatest common divisor of two integers, u and v, expressed in binary. The run time complexity is `O((log₂ uv)²)` bit operations."
- The observations behind it: "If u and v are both even, gcd(u,v) = 2 gcd(u/2, v/2). If u is even and v is odd, gcd(u,v) = gcd(u/2, v). Otherwise both are odd, and gcd(u,v) = gcd(|u−v|/2, v)."
- Discovered by J. Stein in 1967 (some sources trace it to R. Silver and J. Tersian, 1962); it uses only shifts, subtraction and comparison, so it is fast where division is slow.

### Source 5: MathWorld — Greatest Common Divisor and Least Common Multiple
**URLs:** https://mathworld.wolfram.com/GreatestCommonDivisor.html · https://mathworld.wolfram.com/LeastCommonMultiple.html
- With `a = Π p_i^α_i` and `b = Π p_i^β_i`, the gcd is `Π p_i^min(α_i, β_i)` and the lcm is `Π p_i^max(α_i, β_i)` (missing primes count as exponent 0).
- Because `min + max = α + β` for every prime, `gcd(a,b) · lcm(a,b) = |a·b|`.
- gcd and lcm are commutative, associative and idempotent: `gcd(a, a) = |a|`, `lcm(a, a) = |a|`.

### Source 6: Euclid, Elements, Book VII, Proposition 2 (Perseus)
**URL:** http://data.perseus.org/citations/urn:cts:greekLit:tlg1799.tlg001.perseus-eng1:7.Prop
- "Given two numbers not prime to one another, to find their greatest common measure."
- The method is repeated subtraction: "the less of the numbers AB, CD being continually subtracted from the greater, some number will be left which will measure the one before it."
- Euclid also argues the result is the greatest: no number greater than CD measures CD, and the process preserves the common measures.

### Source 7: Mathematics LibreTexts — Greatest common divisor and least common multiple
**URL:** https://math.libretexts.org/Courses/Mount_Royal_University/Abstract_Algebra_I/Chapter_1:_Integers/1.2:_Greatest_common_divisor_and_least_common_multiple
- Definition: `d = gcd(a,b)` is positive, divides both a and b, and every common divisor c satisfies `c ≤ d`.
- "gcd(a,0) = |a|, a ≠ 0", and in this course `gcd(0,0)` is left undefined; implementations such as Python return 0 by convention.
- The lcm is the smallest positive common multiple; `lcm(a,0)` is 0 because 0 is a multiple of everything.

### Source 8: University of Waterloo ECE 150 — GCD and LCM programming challenge
**URL:** https://eceweb.uwaterloo.ca/~ece150/Programming_challenges/H/3
- "The standard algorithm is that `lcm(m, n) = mn / gcd(m,n)`; however, this has the disadvantage that if the gcd is very large, then the product `mn ≫ lcm(m, n)`, so this may cause an overflow."
- "It is therefore critical that the calculation is `m / gcd(m,n) · n`."

### Source 9: Python documentation and tracker
**URLs:** https://docs.python.org/3/library/math.html#math.gcd · https://docs.python.org/3/library/functions.html#pow · https://bugs.python.org/issue39648
- `math.gcd(*integers)` returns the largest positive integer dividing all arguments, or 0 if all are zero; `math.lcm(*integers)` returns the smallest positive multiple, or 0 if any argument is zero.
- Both accept any number of arguments since Python 3.9 (issue 39648); `math.gcd` has worked on arbitrarily large ints since 3.5.
- `pow(base, exp, mod)`: "If mod is present and exp is negative, base must be relatively prime to mod. In that case, `pow(inv_base, -exp, mod)` is returned, where `inv_base` is an inverse to base modulo mod." Example: `pow(38, -1, mod=97) == 23`, since `23 · 38 % 97 == 1`. Negative exponents were added in 3.8.
- `fractions.Fraction(12, 18)` reduces itself to `2/3` using the gcd.

### Source 10: Jules Jacobs — The product of gcd and lcm
**URL:** https://julesjacobs.com/notes/gcdlcm/gcdlcm.pdf
- "This is the standard identity for the product of gcd and lcm: gcd(a,b) · lcm(a,b) = ab."
- It does not extend to three numbers: for a = b = c = 2, gcd · lcm = 2 · 2 = 4 but the product is 8. What does hold is `gcd(a,b,c) · lcm(ab, ac, bc) = abc` (and the symmetric version with gcd(ab, ac, bc)).
- Reason: on the prime-exponent vector, gcd is pointwise min, lcm is pointwise max, and the product is pointwise sum.

## The Euclidean algorithm

The core identity is one line:

```
gcd(a, b) = gcd(b, a mod b)        (b ≠ 0)
```

Why: write `a = q·b + r`, so `r = a − q·b`. Any number that divides a and b also divides `a − q·b = r`, and any number that divides b and r also divides `q·b + r = a`. So the two pairs have exactly the same set of common divisors, hence the same greatest one. Then `gcd(a, 0) = |a|` ends the recursion, because every number divides 0.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="48 mod 18 is 12, 18 mod 12 is 6, 12 mod 6 is 0. The last non-zero remainder is the gcd, 6.">
<text class="h" x="20" y="22">Euclid on 48 and 18</text>
<defs><marker id="r61a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="60" y="40" width="180" height="32"/>
<text class="s mono" x="150" y="61" text-anchor="middle">a, b = 48, 18</text>
<path class="ln" d="M150,72 V92" marker-end="url(#r61a)"/>
<text class="s m" x="250" y="88">48 mod 18 = 12</text>
<rect class="bx" x="60" y="96" width="180" height="32"/>
<text class="s mono" x="150" y="117" text-anchor="middle">18, 12</text>
<path class="ln" d="M150,128 V148" marker-end="url(#r61a)"/>
<text class="s m" x="250" y="144">18 mod 12 = 6</text>
<rect class="bx" x="60" y="152" width="180" height="32"/>
<text class="s mono" x="150" y="173" text-anchor="middle">12, 6</text>
<path class="ln" d="M150,184 V204" marker-end="url(#r61a)"/>
<text class="s m" x="250" y="200">12 mod 6 = 0</text>
<rect class="bxo" x="60" y="208" width="180" height="32"/>
<text class="s mono ok" x="150" y="229" text-anchor="middle">6, 0 → gcd = 6</text>
<text class="s m" x="20" y="260">The last non-zero remainder is the answer.</text>
</svg>
<figcaption>Each step replaces (a, b) by (b, a mod b); the remainder shrinks fast, and the last non-zero one is the gcd.</figcaption>
</figure>

```python
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a
```

The **subtraction form** is the same identity without division: `gcd(a,b) = gcd(a−b, b)` for `a > b`. It is what Euclid describes, and it is fine when the numbers are close, but it degrades badly: `gcd(1, 10^9)` subtracts 1 a billion times. The remainder form jumps that in one step (`10^9 mod 1 = 0`), which is why every library uses `%`.

Edge cases worth writing down:
- `gcd(a, 0) = |a|`, including `gcd(0, 0) = 0` in Python (many math texts leave 0,0 undefined because "greatest" has no meaning among all integers).
- Signs: the gcd is defined positive; `gcd(−12, 18) = 6`. In C/C++ `%` can return a negative remainder, so take absolute values first or the loop can misbehave.
- `gcd(1, x) = 1` for every x, which is the early exit used when folding over an array.

## How fast it is

Every two steps the remainder at least halves, and the precise worst case is Fibonacci:

| pair | steps |
|---|---|
| (5, 3) | 3 |
| (8, 5) | 4 |
| (13, 8) | 5 |
| (21, 13) | 6 |
| (34, 21) | 7 |
| (55, 34) | 8 |

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Bars of step counts for consecutive Fibonacci pairs: (8,5) takes 4 steps, (13,8) 5, (21,13) 6, (34,21) 7, (55,34) 8. Each extra step needs the next Fibonacci number.">
<text class="h" x="20" y="22">Slowest inputs: Fibonacci neighbours</text>
<rect class="bxw" x="120" y="40" width="112" height="22"/>
<text class="s mono" x="112" y="56" text-anchor="end">(8, 5)</text>
<text class="s" x="240" y="56">4 steps</text>
<rect class="bxw" x="120" y="74" width="140" height="22"/>
<text class="s mono" x="112" y="90" text-anchor="end">(13, 8)</text>
<text class="s" x="268" y="90">5 steps</text>
<rect class="bxw" x="120" y="108" width="168" height="22"/>
<text class="s mono" x="112" y="124" text-anchor="end">(21, 13)</text>
<text class="s" x="296" y="124">6 steps</text>
<rect class="bxw" x="120" y="142" width="196" height="22"/>
<text class="s mono" x="112" y="158" text-anchor="end">(34, 21)</text>
<text class="s" x="324" y="158">7 steps</text>
<rect class="bxw" x="120" y="176" width="224" height="22"/>
<text class="s mono" x="112" y="192" text-anchor="end">(55, 34)</text>
<text class="s" x="352" y="192">8 steps</text>
<path class="ln" d="M120,210 H344"/>
<text class="s m" x="120" y="228">0</text>
<text class="s m" x="344" y="228" text-anchor="middle">8 steps</text>
<text class="s m" x="20" y="250">Each extra step needs the next Fibonacci number (×φ).</text>
</svg>
<figcaption>Fibonacci neighbours are the slowest input: every step shrinks the pair by about φ, so the step count grows like log of the smaller number.</figcaption>
</figure>

That gives the two standard bounds:
- **O(log min(a, b)) steps** (Lamé), and in practice at most about 5 steps per decimal digit.
- **Average about 0.843 ln n steps** (Heilbronn), so random inputs are far from the worst case.

Each step is one remainder of numbers no bigger than the inputs, so for machine ints the whole thing is effectively constant time. For big integers (Python's `int`, 1000 digits) the cost is the cost of the divisions: with schoolbook division the total is around O(n²) bit operations for n-bit inputs. CPython's `_PyLong_GCD` uses Lehmer's idea: it keeps the leading digits in machine words, runs the Euclid steps on those, and applies a batch of them to the full number at once, which cuts the number of full-size divisions.

## Binary GCD (Stein's algorithm)

When division is expensive (hardware without a divide instruction, or big numbers) the gcd can be computed with shifts and subtraction only:

```
while a and b:
    if a is even and b is even: a//=2; b//=2; shift += 1
    elif a is even:            a//=2
    elif b is even:            b//=2
    elif a > b:                a = (a-b)//2
    else:                      b = (b-a)//2
gcd = min(a, b) << shift
```

It follows from three facts: `gcd(2a, 2b) = 2·gcd(a, b)`, `gcd(2a, b) = gcd(a, b)` when b is odd, and for odd a, b, `gcd(a,b) = gcd((a−b)/2, b)` because `a−b` is even. NIST quotes `O((log₂ uv)²)` bit operations. In Python it is rarely worth writing yourself; `math.gcd` is faster, but it is a common low-level interview follow-up ("no `%` allowed").

## LCM: the formula and the traps

The definition is "smallest positive common multiple", but the formula is what you code:

```
lcm(a, b) = |a · b| / gcd(a, b)      = |a| / g * |b|      (g = gcd(a,b))
```

Two traps:
1. **Overflow.** `a * b` can overflow even when the lcm fits, e.g. 64-bit `a = b = 2^40`: the product is 2^80. Divide first: `a / g` is exact because g divides a.
2. **Zero.** `lcm(a, 0) = 0`; the formula gives 0 too (gcd(a,0) = |a|, so a·0/|a| = 0), but a loop that starts from 1 and skips zeros will not.

The identity `gcd · lcm = |ab|` is only for two numbers. For 2, 4, 8: gcd = 2, lcm = 8, product 16, but 2·4·8 = 64. The correct general statement is the min/max one: for each prime, gcd takes the min exponent and lcm the max, and the product of all numbers sums the exponents.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A 4 by 6 rectangle is exactly covered by 2 by 2 squares, so gcd is 2. Multiples of 4 are 4, 8, 12, 16, 20 and multiples of 6 are 6, 12, 18; the first shared one is 12, the lcm.">
<text class="h" x="20" y="22">gcd tiles, lcm shares</text>
<rect class="bx" x="40" y="56" width="96" height="64"/>
<path class="ln" d="M72,56 V120 M104,56 V120 M40,88 H136"/>
<text class="s m" x="40" y="46">4 × 6 rectangle</text>
<text class="s ok" x="40" y="140">2 × 2 squares: gcd = 2</text>
<path class="ln" d="M44,196 H300"/>
<path class="ln" d="M44,246 H300"/>
<text class="s m" x="18" y="201">×4</text>
<text class="s m" x="18" y="251">×6</text>
<path class="ln" d="M92,196 v6 M140,196 v6 M188,196 v6 M236,196 v6 M284,196 v6"/>
<path class="ln" d="M116,246 v6 M188,246 v6 M260,246 v6"/>
<text class="s mono" x="92" y="216" text-anchor="middle">4</text>
<text class="s mono" x="140" y="216" text-anchor="middle">8</text>
<text class="s mono ac" x="188" y="216" text-anchor="middle">12</text>
<text class="s mono" x="236" y="216" text-anchor="middle">16</text>
<text class="s mono" x="284" y="216" text-anchor="middle">20</text>
<text class="s mono" x="116" y="266" text-anchor="middle">6</text>
<text class="s mono ac" x="188" y="266" text-anchor="middle">12</text>
<text class="s mono" x="260" y="266" text-anchor="middle">18</text>
<circle class="fa" cx="188" cy="196" r="3"/>
<circle class="fa" cx="188" cy="246" r="3"/>
<text class="s ac" x="206" y="292">first shared multiple: lcm = 12</text>
</svg>
<figcaption>The biggest square that tiles a 4 × 6 rectangle is 2 × 2 (the gcd); the first multiple 4 and 6 share is 12 (the lcm).</figcaption>
</figure>

## Extended Euclid and Bézout

The quotients from Euclid are all you need to also write the gcd as a combination of the inputs:

```
g = s·a + t·b        (Bézout's identity)
```

Keeping `(r, s, t)` rows and applying the same `r_{i+1} = r_{i-1} − q_i·r_i` to s and t works. For 240 and 46:

| step | division | remainder |
|---|---|---|
| 1 | 240 = 5·46 + 10 | 10 |
| 2 | 46 = 4·10 + 6 | 6 |
| 3 | 10 = 1·6 + 4 | 4 |
| 4 | 6 = 1·4 + 2 | 2 |
| 5 | 4 = 2·2 + 0 | 0 → gcd = 2 |

Back-substituting:

```
2 = 6 − 4
  = 6 − (10 − 6)          = 2·6 − 10
  = 2·(46 − 4·10) − 10    = 2·46 − 9·10
  = 2·46 − 9·(240 − 5·46) = 47·46 − 9·240
```

So `2 = (−9)·240 + 47·46` (check: −2160 + 2162 = 2).

```python
def egcd(a, b):
    if b == 0:
        return a, 1, 0
    g, x, y = egcd(b, a % b)
    return g, y, x - (a // b) * y
```

The payoff is the **modular inverse**: if `gcd(a, m) = 1`, then `s·a + t·m = 1` means `s·a ≡ 1 (mod m)`, so s is a⁻¹ mod m. In Python, `pow(a, -1, m)` does it (and raises `ValueError` when they are not coprime). This is exactly the step RSA needs: with n = p·q and φ(n) = (p−1)(q−1), pick e coprime to φ and set d = e⁻¹ mod φ; then `(m^e)^d ≡ m (mod n)`.

## GCD and LCM of a list, and of fractions

gcd and lcm are associative, so folding works:

```python
from math import gcd, lcm
from functools import reduce

g = reduce(gcd, nums, 0)      # identity 0
L = reduce(lcm, nums, 1)      # identity 1
```

For the gcd you can stop as soon as the accumulator is 1 (it cannot go lower). For the lcm there is no early stop: it keeps growing, and overflow is the real risk. In Python ints are arbitrary precision, in C++ use `long long` and divide first, or `__int128` / a checked lcm.

For reduced fractions, `gcd(a/b, c/d) = gcd(a,c) / lcm(b,d)` and `lcm(a/b, c/d) = lcm(a,c) / gcd(b,d)`; `Fraction` handles the reduction for you.

## In code

```python
from math import gcd, lcm

gcd(48, 18)          # 6
lcm(4, 6)            # 12
gcd(12, 18, 24)       # 6   (many args, 3.9+)
pow(38, -1, 97)       # 23  modular inverse (3.8+)

# vectorized
import numpy as np
np.gcd([12, 18, 24], 6)   # array([6, 6, 6])
```

C++ has `std::gcd` and `std::lcm` in `<numeric>` (C++17); Java has `BigInteger.gcd` and no built-in lcm.

## Applications

- **Reduce a fraction / aspect ratio.** 1920×1080: gcd = 120, so 16:9. 12/18 → 2/3.
- **Periods line up.** Two events every a and b units coincide every lcm(a,b); gears with a and b teeth return to the same position after lcm teeth.
- **GCD of strings (LeetCode 1071).** If `s1 + s2 == s2 + s1`, the longest common building block has length `gcd(len(s1), len(s2))` and is `s1[:g]`; otherwise the answer is "".
- **Water jug (LeetCode 365).** Target t is measurable iff `t ≤ x + y` and `t % gcd(x, y) == 0`, because every jug amount is a multiple of the gcd (Bézout says every multiple is reachable).
- **Rotate an array (LeetCode 189).** The juggling algorithm has exactly `gcd(n, k)` cycles, each of length `n / gcd(n, k)`, so it moves each element once with O(1) extra space.
- **Diagonal of an m×n grid.** It crosses `m + n − gcd(m, n)` unit squares: m + n grid lines crossed, minus the gcd(m,n) lattice points where a horizontal and vertical crossing coincide.
- **Euclidean rhythms.** Spreading n onsets over m beats as evenly as possible is Bjorklund's algorithm, which has the same structure as Euclid's; when gcd(n,m) > 1 the pattern simply repeats.
- **Project Euler 5.** The smallest number divisible by 1..20 is lcm(1..20) = 232792560.
- **Coprimality and CRT.** The Chinese Remainder Theorem needs pairwise coprime moduli; RSA needs e coprime to φ(n).
- **Normalize a direction.** Slope/ratio `(dx, dy)` → divide both by gcd to get the primitive step (used in "max points on a line" and grid walks).

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="With n equal 6 and k equal 2 there are gcd(6,2) equal 2 cycles of length 3: 0 to 2 to 4 back to 0, and 1 to 3 to 5 back to 1.">
<text class="h" x="20" y="22">Rotate by 2: gcd(6, 2) = 2 cycles</text>
<defs><marker id="r61b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r61c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="60" y="52" width="54" height="30"/>
<text class="s mono" x="87" y="72" text-anchor="middle">0</text>
<rect class="bxa" x="150" y="52" width="54" height="30"/>
<text class="s mono" x="177" y="72" text-anchor="middle">2</text>
<rect class="bxa" x="240" y="52" width="54" height="30"/>
<text class="s mono" x="267" y="72" text-anchor="middle">4</text>
<path class="la" d="M114,67 H146" marker-end="url(#r61b)"/>
<path class="la" d="M204,67 H236" marker-end="url(#r61b)"/>
<path class="la" d="M267,52 V32 H87 V48" marker-end="url(#r61b)"/>
<text class="s m" x="60" y="104">0 → 2 → 4 → 0</text>
<rect class="bxw" x="60" y="132" width="54" height="30"/>
<text class="s mono" x="87" y="152" text-anchor="middle">1</text>
<rect class="bxw" x="150" y="132" width="54" height="30"/>
<text class="s mono" x="177" y="152" text-anchor="middle">3</text>
<rect class="bxw" x="240" y="132" width="54" height="30"/>
<text class="s mono" x="267" y="152" text-anchor="middle">5</text>
<path class="lw" d="M114,147 H146" marker-end="url(#r61c)"/>
<path class="lw" d="M204,147 H236" marker-end="url(#r61c)"/>
<path class="lw" d="M267,162 V182 H87 V166" marker-end="url(#r61c)"/>
<text class="s m" x="60" y="204">1 → 3 → 5 → 1</text>
</svg>
<figcaption>Every index belongs to one cycle, and a rotation visits exactly gcd(n, k) cycles, each of length n / gcd(n, k).</figcaption>
</figure>

## Interview angles

- **Warm-up:** gcd of min and max of an array (1979), gcd of an array, reduce a fraction (1447 simplified fractions).
- **Use the gcd as the invariant:** GCD of strings (1071), water jug (365), rotate array (189), reaching points (780, a reverse-Euclid walk), X of a kind in a deck (914).
- **Normalize by the gcd:** max points on a line (149), grid direction steps, aspect ratio.
- **Extended Euclid:** modular inverse, linear congruence `a·x ≡ b (mod m)` (solvable iff gcd(a,m) divides b), CRT.
- **Gotchas interviewers watch for:** `a*b` overflow before dividing; zero arguments; negative inputs; lcm of an empty list (identity 1); the gcd·lcm identity is two-number only.

## What is still missing

- A hands-on implementation of binary GCD and Lehmer GCD with a benchmark on big ints.
- The linear congruence solver and CRT in code (belongs with topic 62, modular arithmetic).
- Continued fractions, which come out of the same Euclid quotients (best rational approximations).

## Next targets

- Item 62: "Modular arithmetic" (fast exponentiation, `pow(a, -1, m)`, CRT).
