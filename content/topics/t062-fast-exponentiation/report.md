# 62 — Modular arithmetic: fast exponentiation

**Part:** Data Structures & Algorithms (Coding Interviews) > Bit Manipulation & Math
**Status:** done
**Started:** 2026-12-21
**Method:** Read primary sources → verify every number in a shell → notes → report

## What we are looking at

Modular arithmetic is arithmetic on remainders. Two integers are **congruent mod m**, written `a ≡ b (mod m)`, when `m` divides their difference `a − b`; they sit in the same residue class of `ℤ/mℤ` (Wikipedia: https://en.wikipedia.org/wiki/Modular_arithmetic). Addition, subtraction and multiplication respect congruence, so you may reduce after every operation: `(a·b) mod m = ((a mod m)·(b mod m)) mod m`. That one rule is why huge computations stay small.

**Fast exponentiation** (binary exponentiation, exponentiation by squaring) computes `a^n mod m` with O(log n) multiplications instead of n − 1. It is the standard tool behind RSA, Diffie–Hellman, Miller–Rabin primality testing, rolling hashes and matrix powers (cp-algorithms: https://cp-algorithms.com/algebra/binary-exp.html).

## The clock picture

A 12-hour clock is arithmetic mod 12: 10 + 4 = 2, because 14 wraps past 12. The same wrapping works for any modulus, and it repeats with period `m`.

<figure class="dg">
<svg viewBox="0 0 520 200" role="img" aria-label="Numbers 0 to 12 in a row, and below each its remainder mod 5: 0,1,2,3,4 repeating. 7 and 12 both point down to 2.">
<defs><marker id="t62a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">mod 5 keeps only the remainder</text>
<text class="s m" x="20" y="68">n</text>
<rect class="bx" x="60" y="48" width="34" height="30"/>
<text class="mono" x="77" y="68" text-anchor="middle">0</text>
<rect class="bx" x="94" y="48" width="34" height="30"/>
<text class="mono" x="111" y="68" text-anchor="middle">1</text>
<rect class="bx" x="128" y="48" width="34" height="30"/>
<text class="mono" x="145" y="68" text-anchor="middle">2</text>
<rect class="bx" x="162" y="48" width="34" height="30"/>
<text class="mono" x="179" y="68" text-anchor="middle">3</text>
<rect class="bx" x="196" y="48" width="34" height="30"/>
<text class="mono" x="213" y="68" text-anchor="middle">4</text>
<rect class="bx" x="230" y="48" width="34" height="30"/>
<text class="mono" x="247" y="68" text-anchor="middle">5</text>
<rect class="bx" x="264" y="48" width="34" height="30"/>
<text class="mono" x="281" y="68" text-anchor="middle">6</text>
<rect class="bxa" x="298" y="48" width="34" height="30"/>
<text class="mono ac" x="315" y="68" text-anchor="middle">7</text>
<rect class="bx" x="332" y="48" width="34" height="30"/>
<text class="mono" x="349" y="68" text-anchor="middle">8</text>
<rect class="bx" x="366" y="48" width="34" height="30"/>
<text class="mono" x="383" y="68" text-anchor="middle">9</text>
<rect class="bx" x="400" y="48" width="34" height="30"/>
<text class="mono" x="417" y="68" text-anchor="middle">10</text>
<rect class="bx" x="434" y="48" width="34" height="30"/>
<text class="mono" x="451" y="68" text-anchor="middle">11</text>
<rect class="bxa" x="468" y="48" width="34" height="30"/>
<text class="mono ac" x="485" y="68" text-anchor="middle">12</text>
<text class="s m" x="20" y="138">mod 5</text>
<rect class="bx" x="60" y="118" width="34" height="30"/>
<text class="mono" x="77" y="138" text-anchor="middle">0</text>
<rect class="bx" x="94" y="118" width="34" height="30"/>
<text class="mono" x="111" y="138" text-anchor="middle">1</text>
<rect class="bx" x="128" y="118" width="34" height="30"/>
<text class="mono" x="145" y="138" text-anchor="middle">2</text>
<rect class="bx" x="162" y="118" width="34" height="30"/>
<text class="mono" x="179" y="138" text-anchor="middle">3</text>
<rect class="bx" x="196" y="118" width="34" height="30"/>
<text class="mono" x="213" y="138" text-anchor="middle">4</text>
<rect class="bx" x="230" y="118" width="34" height="30"/>
<text class="mono" x="247" y="138" text-anchor="middle">0</text>
<rect class="bx" x="264" y="118" width="34" height="30"/>
<text class="mono" x="281" y="138" text-anchor="middle">1</text>
<rect class="bxa" x="298" y="118" width="34" height="30"/>
<text class="mono ac" x="315" y="138" text-anchor="middle">2</text>
<rect class="bx" x="332" y="118" width="34" height="30"/>
<text class="mono" x="349" y="138" text-anchor="middle">3</text>
<rect class="bx" x="366" y="118" width="34" height="30"/>
<text class="mono" x="383" y="138" text-anchor="middle">4</text>
<rect class="bx" x="400" y="118" width="34" height="30"/>
<text class="mono" x="417" y="138" text-anchor="middle">0</text>
<rect class="bx" x="434" y="118" width="34" height="30"/>
<text class="mono" x="451" y="138" text-anchor="middle">1</text>
<rect class="bxa" x="468" y="118" width="34" height="30"/>
<text class="mono ac" x="485" y="138" text-anchor="middle">2</text>
<path class="ln" d="M315,78 V118" marker-end="url(#t62a)"/>
<path class="ln" d="M485,78 V118" marker-end="url(#t62a)"/>
<text class="s mono m" x="20" y="184">7 = 1·5 + 2 and 12 = 2·5 + 2, so both leave 2</text>
</svg>
<figcaption>The remainder repeats every 5 steps: 7 and 12 are different numbers but the same residue.</figcaption>
</figure>

The **sign trap**: in math the residue is usually taken in `0 … m−1`, but languages differ. Python's `%` follows the divisor's sign (floor division), so `-7 % 3 == 2`; C, C++ and Java truncate toward zero, so `-7 % 3 == -1`. In modular code, normalize with `x % m` and, if it can be negative, `(x % m + m) % m`.

## Fast exponentiation

### The recursive idea

For `n ≥ 1`:

- `a^n = (a^(n/2))²` when n is even,
- `a^n = a · a^(n−1)` when n is odd.

Each step roughly halves n, so the recursion is O(log n) deep. Squaring the half-result reuses one computation instead of doing n − 1 multiplications.

### The loop (SICP exercise 1.16)

SICP §1.2.4 defines an iterative version in Exercise 1.16 (https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/full-text/book/book-Z-H-11.html): keep a state `(a, b, n)` with the invariant

```
a · b^n = a₀^n₀        (the answer never changes)
```

and transform it as:

- `n` even: `(a, b², n/2)`
- `n` odd:  `(a·b, b, n−1)`

When `n = 0` the invariant gives `a · b⁰ = a`, so `a` is the answer. The code version:

```
def power(a, n, m):
    r, base, e = 1 % m, a % m, n
    while e:
        if e & 1: r = r * base % m
        base = base * base % m
        e >>= 1
    return r
```

That is exactly the bit loop: `e & 1` reads the lowest bit, `e >>= 1` drops it, and squaring `base` bumps the power from `a^(2^k)` to `a^(2^(k+1))`.

### Why it is O(log n)

The exponent has `⌊log₂ n⌋ + 1` bits. The loop runs once per bit: at most `⌊log₂ n⌋ + 1` squarings and as many result multiplications as there are 1 bits (at most the same). So at most ~`2 log₂ n` modular multiplications, versus `n − 1` for the naive loop. `3^13` takes 4 squarings and 3 multiplies = 7, not 12.

<figure class="dg">
<svg viewBox="0 0 520 200" role="img" aria-label="13 in binary is 1101, with place values 8, 4, 2, 1. So 3 to the 13 equals 3 to the 8 times 3 to the 4 times 3 to the 1; the 3 squared term is skipped.">
<text class="h" x="20" y="22">13 = 1101₂ = 8 + 4 + 1</text>
<rect class="bxa" x="40" y="44" width="96" height="54" rx="6"/>
<text class="mono ac" x="88" y="70" text-anchor="middle">1</text>
<text class="s m" x="88" y="88" text-anchor="middle">place 8</text>
<rect class="bxa" x="155" y="44" width="96" height="54" rx="6"/>
<text class="mono ac" x="203" y="70" text-anchor="middle">1</text>
<text class="s m" x="203" y="88" text-anchor="middle">place 4</text>
<rect class="bx" x="270" y="44" width="96" height="54" rx="6"/>
<text class="mono m" x="318" y="70" text-anchor="middle">0</text>
<text class="s m" x="318" y="88" text-anchor="middle">place 2</text>
<rect class="bxa" x="385" y="44" width="96" height="54" rx="6"/>
<text class="mono ac" x="433" y="70" text-anchor="middle">1</text>
<text class="s m" x="433" y="88" text-anchor="middle">place 1</text>
<text class="mono" x="88" y="122" text-anchor="middle">3^8</text>
<text class="mono" x="203" y="122" text-anchor="middle">3^4</text>
<text class="mono m" x="318" y="122" text-anchor="middle">3^2</text>
<text class="mono" x="433" y="122" text-anchor="middle">3^1</text>
<text class="s ok" x="88" y="142" text-anchor="middle">use</text>
<text class="s ok" x="203" y="142" text-anchor="middle">use</text>
<text class="s m" x="318" y="142" text-anchor="middle">skip</text>
<text class="s ok" x="433" y="142" text-anchor="middle">use</text>
<text class="s mono" x="20" y="178">3^13 = 3^8 · 3^4 · 3^1 = 6561 · 81 · 3 = 1594323</text>
</svg>
<figcaption>Every 1 bit contributes one power: the exponent is just the sum of the set bit positions.</figcaption>
</figure>

### One trace, mod 100

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Trace of 3 to the 13 mod 100. Bits of 13 from the bottom: 1, 0, 1, 1. Result r starts at 1 and base a at 3. Each step squares a, and multiplies r by a when the bit is 1. After four steps r is 23.">
<text class="h" x="20" y="22">3^13 mod 100, one bit at a time</text>
<text class="s m" x="25" y="52">step</text>
<text class="s m" x="85" y="52">bit</text>
<text class="s m" x="135" y="52">n</text>
<text class="s m" x="210" y="52">r ← r·a</text>
<text class="s m" x="390" y="52">a ← a²</text>
<text class="s m" x="25" y="80">start</text>
<text class="s m" x="85" y="80">–</text>
<text class="mono" x="135" y="80">13</text>
<text class="mono" x="210" y="80">1</text>
<text class="mono" x="390" y="80">3</text>
<text class="s m" x="25" y="110">1</text>
<text class="mono ac" x="85" y="110">1</text>
<text class="mono" x="135" y="110">6</text>
<text class="mono" x="210" y="110">1·3 → 3</text>
<text class="mono" x="390" y="110">3² → 9</text>
<text class="s m" x="25" y="140">2</text>
<text class="mono m" x="85" y="140">0</text>
<text class="mono" x="135" y="140">3</text>
<text class="mono" x="210" y="140">3</text>
<text class="mono" x="390" y="140">9² → 81</text>
<text class="s m" x="25" y="170">3</text>
<text class="mono ac" x="85" y="170">1</text>
<text class="mono" x="135" y="170">1</text>
<text class="mono" x="210" y="170">3·81 → 43</text>
<text class="mono" x="390" y="170">81² → 61</text>
<text class="s m" x="25" y="200">4</text>
<text class="mono ac" x="85" y="200">1</text>
<text class="mono" x="135" y="200">0</text>
<text class="mono" x="210" y="200">43·61 → 23</text>
<text class="mono" x="390" y="200">61² → 21</text>
<text class="s mono ok" x="20" y="232">1594323 mod 100 = 23</text>
</svg>
<figcaption>Bits of 13 from the least significant: each squaring raises a to the next power of two, and a 1 bit folds it into r.</figcaption>
</figure>

## Reducing the exponent: Fermat and Euler

If `gcd(a, m) = 1`, Euler's theorem says `a^φ(m) ≡ 1 (mod m)`, so the exponent can be reduced mod `φ(m)`. For a prime `p` this is Fermat's little theorem: `a^(p−1) ≡ 1 (mod p)` whenever `p ∤ a`, hence `a^n ≡ a^(n mod (p−1)) (mod p)`.

<figure class="dg">
<svg viewBox="0 0 520 230" role="img" aria-label="100 equals 8 times 12 plus 4, where 12 is 13 minus 1. So 2 to the 100 is 2 to the 12 to the 8 times 2 to the 4, which is 1 to the 8 times 16, which is 3 mod 13.">
<defs><marker id="t62d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A prime modulus shrinks the exponent</text>
<rect class="bx" x="70" y="42" width="380" height="36" rx="6"/>
<text class="mono" x="260" y="65" text-anchor="middle">100 = 8·12 + 4    (12 = 13 − 1)</text>
<path class="ln" d="M260,78 V98" marker-end="url(#t62d)"/>
<rect class="bx" x="70" y="100" width="380" height="36" rx="6"/>
<text class="mono" x="260" y="123" text-anchor="middle">2^100 = (2^12)^8 · 2^4</text>
<path class="ln" d="M260,136 V156" marker-end="url(#t62d)"/>
<rect class="bxa" x="70" y="158" width="380" height="36" rx="6"/>
<text class="mono" x="260" y="181" text-anchor="middle">≡ 1^8 · 2^4 = 16 ≡ 3 (mod 13)</text>
<text class="s m" x="20" y="216">Fermat: 2^12 ≡ 1 (mod 13), because 13 is prime and does not divide 2</text>
</svg>
<figcaption>A prime modulus lets you drop whole blocks of p − 1 from the exponent before exponentiating.</figcaption>
</figure>

**The condition matters.** Reducing the exponent is only allowed when the base is coprime to the modulus. Counterexample: `2^10 mod 4`. Here `10 mod 3 = 1`, but `2^10 mod 4 = 0`, not `2^1 = 2` — because `gcd(2, 4) ≠ 1`. When the base shares a factor with `m`, use CRT (split by prime power) or just compute the power directly.

## The modular inverse

`a⁻¹ mod m` is the `x` with `a·x ≡ 1 (mod m)`. It exists exactly when `gcd(a, m) = 1` (a is a **unit**), and it is unique mod m. Three ways to get it:

- **Extended Euclid**: from `a·x + m·y = gcd(a, m) = 1`, take `x`.
- **Fermat** (m prime): `a⁻¹ ≡ a^(m−2)`.
- **Euler** (any m): `a⁻¹ ≡ a^(φ(m)−1)`.

Python 3.8+ has it built in: `pow(a, -1, m)` (https://docs.python.org/3/library/functions.html#pow). `pow(38, -1, 97) == 23` because `38·23 = 874 = 9·97 + 1`. `pow(4, -1, 8)` raises `ValueError` because `gcd(4, 8) = 2`.

It is the workhorse of modular combinatorics: `C(n, k) mod p = n! · (k!)⁻¹ · ((n−k)!)⁻¹`.

## Fast power is not only for numbers

The loop only needs an **associative** operation with an identity, so it works the same for:

- **Matrices** — Fibonacci by `[[1,1],[1,0]]^n`, whose top-left entry is `F(n+1)`: the 10th power gives 55.
- **Polynomials** and **permutations** (composition is associative).
- **A custom multiply** when `m` exceeds the machine word: implement `mulmod` with `__int128`, repeated doubling, or Montgomery form.

## Overflow and other traps

- **Intermediate products.** `a` and `b` are below `m`, so `a·b < m²`. With signed 64-bit (max ≈ 9.22·10¹⁸) this is safe only for `m` below about `3.04·10⁹` (`√(2⁶³)`). `10⁹+7` is fine: `(10⁹+6)² ≈ 1.0·10¹⁸`. For `m` near `2⁶³` use `__int128` or Python's big ints.
- **Never build the full power first.** `(a ** n) % m` creates a number with `n·log₂ a` bits; `pow(a, n, m)` never does.
- **`m = 1`.** Everything is 0: `pow(2, 10, 1) == 0`, and `pow(0, 0, 1) == 0`.
- **`0^0`.** Python's `pow(0, 0, 7) == 1` (the empty product), while `pow(2, 0, 1)` is 0 because the modulus wins.
- **Negative exponents** only make sense with a modulus and a unit base; Python computes `pow(a, -1, m)` (inverse), other languages usually don't.
- **Timing side channels.** A normal `pow` branch depends on the exponent bits; real cryptography uses constant-time exponentiation (e.g. Montgomery ladder). Not a concern in interviews, but a real one in crypto.
- **Modulus choice in hashing.** A prime modulus (or `2⁶¹−1`) spreads values better; a power of two keeps only the low bits.

## Where it shows up

<figure class="dg">
<svg viewBox="0 0 520 240" role="img" aria-label="The operation a to the n mod m at the centre, connected to RSA with m to the e mod n, Diffie-Hellman with g to the a mod p, Miller-Rabin with a to the d mod n, and a rolling hash h times B plus c mod m.">
<text class="h" x="20" y="22">One operation, many fields</text>
<rect class="bxa" x="195" y="95" width="130" height="44" rx="8"/>
<text class="mono" x="260" y="122" text-anchor="middle">a^n mod m</text>
<rect class="bx" x="25" y="38" width="150" height="44" rx="6"/>
<text class="s" x="100" y="56" text-anchor="middle">RSA</text>
<text class="s mono m" x="100" y="74" text-anchor="middle">m^e mod n</text>
<rect class="bx" x="345" y="38" width="150" height="44" rx="6"/>
<text class="s" x="420" y="56" text-anchor="middle">Diffie–Hellman</text>
<text class="s mono m" x="420" y="74" text-anchor="middle">g^a mod p</text>
<rect class="bx" x="25" y="160" width="150" height="44" rx="6"/>
<text class="s" x="100" y="178" text-anchor="middle">Miller–Rabin</text>
<text class="s mono m" x="100" y="196" text-anchor="middle">a^d mod n</text>
<rect class="bx" x="345" y="160" width="150" height="44" rx="6"/>
<text class="s" x="420" y="178" text-anchor="middle">rolling hash</text>
<text class="s mono m" x="420" y="196" text-anchor="middle">h·B + c mod m</text>
<path class="ln" d="M175,60 L226,95"/>
<path class="ln" d="M345,60 L294,95"/>
<path class="ln" d="M175,182 L226,139"/>
<path class="ln" d="M345,182 L294,139"/>
</svg>
<figcaption>The same square-and-multiply loop powers cryptography, primality tests, hashing and matrix recurrence.</figcaption>
</figure>

- **RSA** (Wikipedia: https://en.wikipedia.org/wiki/RSA_(cryptosystem)): `n = pq`, `e·d ≡ 1 (mod φ(n))`, encrypt `c = m^e mod n`, decrypt `m = c^d mod n`. A toy key `p=61, q=53, n=3233, e=17, d=2753` maps `65 → 2790 → 65` (verified).
- **Diffie–Hellman**: both sides compute `g^ab mod p` from public values, so the shared secret never travels.
- **Miller–Rabin**: write `n−1 = d·2^s` and check `a^d ≡ ±1` (or reach −1 by repeated squaring); a fast `pow` is what makes it practical.
- **Rolling hash / Rabin–Karp**: `h = (h·B + c) mod m` slides a window hash in O(1) per character.
- **Matrix power**: linear recurrences (Fibonacci, counting paths, DP transitions) in O(log n) matrix multiplications.
- **Competitive programming**: the constants `10⁹+7` (prime) and `998244353 = 119·2²³ + 1` (supports NTT) are used for exactly this reason.

## Code

```python
def power(a, n, m):                 # O(log n) multiplications
    r, a = 1 % m, a % m
    while n:
        if n & 1:
            r = r * a % m
        a = a * a % m
        n >>= 1
    return r

print(power(3, 13, 100))     # 23
print(pow(3, 13, 100))       # 23: the C built-in does the same, faster
print(pow(38, -1, 97))       # 23: modular inverse (Python 3.8+)
print(pow(2, 1000, 10**9 + 7))  # 688423210
```

## Recall

1. Why does binary exponentiation need only O(log n) multiplications?
2. When may you replace the exponent `n` by `n mod (p−1)`?
3. What is `pow(a, -1, m)`, and when does it fail?
4. Why is `(a ** n) % m` a bad idea?

<details><summary>Answers</summary>

1. Each loop step halves `n` (`n >>= 1`) and handles one bit: one squaring per bit, plus one multiply per set bit. That is at most about `2 log₂ n` multiplications instead of `n − 1`.
2. When `m = p` is prime and `p` does not divide `a`: Fermat gives `a^(p−1) ≡ 1`, so blocks of `p − 1` vanish. In general, when `gcd(a, m) = 1`, reduce mod `φ(m)` (Euler). It fails when base and modulus share a factor.
3. The inverse of `a` mod `m`: the `x` with `a·x ≡ 1`. It exists only when `gcd(a, m) = 1`; otherwise Python raises `ValueError`.
4. It first builds the full integer `a^n`, which has Θ(n) bits, then throws almost all of it away. `pow(a, n, m)` reduces after every multiplication, so the numbers never exceed `m²`.

</details>

## Key facts

- `a ≡ b (mod m)` means `m | (a−b)`; reduce after every `+`, `−`, `·` and the result never grows past `m²`.
- Binary exponentiation: `O(log n)` multiplications; `3^13` needs 7 (4 squarings, 3 multiplies), not 12.
- `pow(a, n, m)` is the fast, overflow-free built-in; `pow(a, -1, m)` gives the inverse since Python 3.8.
- Fermat: `a^(p−1) ≡ 1 (mod p)` for prime `p` and `p ∤ a`; Euler: `a^φ(m) ≡ 1` when `gcd(a, m) = 1`.
- In 64-bit arithmetic `(m−1)²` overflows when `m` is above about `3·10⁹`; `10⁹+7` is safe.
- Python's `%` follows the divisor's sign (`-7 % 3 == 2`); C and Java give `-1`.

## Sources

- cp-algorithms, Binary Exponentiation: https://cp-algorithms.com/algebra/binary-exp.html
- Wikipedia, Modular arithmetic: https://en.wikipedia.org/wiki/Modular_arithmetic
- Wikipedia, Modular exponentiation: https://en.wikipedia.org/wiki/Modular_exponentiation
- Wikipedia, Exponentiation by squaring: https://en.wikipedia.org/wiki/Exponentiation_by_squaring
- Wikipedia, Modular multiplicative inverse: https://en.wikipedia.org/wiki/Modular_multiplicative_inverse
- Python docs, `pow`: https://docs.python.org/3/library/functions.html#pow
- SICP §1.2.4 and Exercise 1.16: https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/6515/sicp.zip/full-text/book/book-Z-H-11.html
- Handbook of Applied Cryptography, ch. 14 (Efficient Implementation): https://cacr.uwaterloo.ca/hac/about/chap14.pdf
- Khan Academy, Fast modular exponentiation: https://www.khanacademy.org/computing/computer-science/cryptography/modarithmetic/a/fast-modular-exponentiation
