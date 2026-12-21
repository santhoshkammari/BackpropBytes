# 63 — Prime sieve

**Part:** Data Structures & Algorithms (Coding Interviews) > Bit Manipulation & Math
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What it asks

Given `n`, return all primes up to `n` (or just their count, `π(n)`). The direct answer tests each number by trial division, `O(√x)` per candidate and `O(n√n)` overall. A sieve does the opposite: it never tests a number, it crosses out multiples of primes it has already found, and whatever is never crossed out must be prime (Wikipedia, Sieve of Eratosthenes: https://en.wikipedia.org/wiki/Sieve_of_Eratosthenes; O'Neill, The Genuine Sieve of Eratosthenes: https://www.cs.hmc.edu/~oneill/papers/Sieve-JFP.pdf).

Just one number to test? A sieve is the wrong tool: trial division to `√n`, or Miller–Rabin (deterministic for 64-bit integers with the bases 2, 325, 9375, 28178, 450775, 9780504, 1795265022) (https://cp-algorithms.com/algebra/primality_tests.html).

Typical problem shapes:

- Count primes below `n` (LeetCode 204, `n ≤ 5·10^6`: https://leetcode.com/problems/count-primes/).
- Print all primes in a range `[m, n]` where `n` is large but `n - m` is small (SPOJ PRIME1: https://www.spoj.com/problems/PRIME1/) — a segmented sieve.
- Sum primes below two million (Project Euler 10: https://projecteuler.net/problem=10).

## The core idea: mark multiples, never divide

Write the numbers `2..n`. Take the first unmarked number `p` (it is prime: no smaller prime divides it), then cross out every multiple of `p`. Repeat. At the end the unmarked numbers are exactly the primes.

Worked example with `1..30` (the Wikipedia example):

- Cross multiples of 2: 4, 6, 8, …, 30.
- Cross multiples of 3: 6, 9, 12, …, 30 (some are already crossed).
- Cross multiples of 5: 10, 15, 20, 25, 30.
- The next survivor is 7, but `7² = 49 > 30`, so every multiple of 7 below 30 (14, 21, 28) is already crossed by 2 or 3. Stop.

Leftovers: 2, 3, 5, 7, 11, 13, 17, 19, 23, 29 — the 10 primes ≤ 30.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Numbers left when sieving 2 to 30: 29 at the start, 15 after 2, 11 after 3, 10 after 5 and still 10 after 7.">
<text class="h" x="20" y="22">Numbers left, sieving 2..30</text>
<text class="s m" x="80" y="59" text-anchor="end">start</text>
<rect class="bx" x="90" y="44" width="348" height="22"/>
<text class="s mono" x="446" y="59">29</text>
<text class="s m" x="80" y="93" text-anchor="end">after 2</text>
<rect class="bxa" x="90" y="78" width="180" height="22"/>
<text class="s mono" x="278" y="93">15</text>
<text class="s m" x="80" y="127" text-anchor="end">after 3</text>
<rect class="bxa" x="90" y="112" width="132" height="22"/>
<text class="s mono" x="230" y="127">11</text>
<text class="s m" x="80" y="161" text-anchor="end">after 5</text>
<rect class="bxa" x="90" y="146" width="120" height="22"/>
<text class="s mono" x="218" y="161">10</text>
<text class="s m" x="80" y="195" text-anchor="end">after 7</text>
<rect class="bxo" x="90" y="180" width="120" height="22"/>
<text class="s mono" x="218" y="195">10</text>
<text class="s m" x="20" y="222">7² = 49 &gt; 30: the last row removes nothing.</text>
</svg>
<figcaption>29 numbers go in; after 2, 3 and 5 only the 10 primes ≤ 30 remain. The 7 row removes nothing, because 7² = 49 &gt; 30.</figcaption>
</figure>

The key property, and what separates a sieve from trial division: the sieve generates composites directly from their factors and gets the primes "for free" in the gaps. The famous one-liner `primes = sieve [2..]; sieve (p:xs) = p : sieve [x | x <- xs, x mod p > 0]` is *not* the sieve; it is trial division by successive primes, and runs much slower (O'Neill, https://www.cs.hmc.edu/~oneill/papers/Sieve-JFP.pdf; Wikipedia agrees: https://en.wikipedia.org/wiki/Sieve_of_Eratosthenes).

## Correctness: why `p²` and why `√n`

Two elementary facts do all the work (cp-algorithms, https://cp-algorithms.com/algebra/sieve-of-eratosthenes.html):

1. **Every composite `x` has a prime factor `≤ √x`.** Write `x = a·b` with `a ≤ b`; then `a ≤ √x`, and `a` has a prime factor `p ≤ a`.
2. **When `p` is reached in increasing order, every multiple `k·p` with `k < p` is already crossed**, because `k` has a prime factor smaller than `p`.

Fact 1 says composites up to `n` are all hit by primes `≤ √n`, so the outer loop can stop at `√n`. Fact 2 says the inner loop can start at `p²` instead of `2p`. Neither changes the asymptotic bound, but both cut real work.

## Why `O(n log log n)`

Count the marking operations. For each prime `p ≤ √n` the inner loop runs about `n/p` times, so

```
work ≈ Σ_{p ≤ n} n/p = n · Σ_{p ≤ n} 1/p.
```

The sum of reciprocals of primes grows like `ln ln n` (Mertens' second theorem), so `work = O(n log log n)` (cp-algorithms derives it from the prime number theorem: the `k`-th prime is `≈ k ln k`, and `∫ dk/(k ln k) = ln ln k`).

Mertens' second theorem, exactly: `Σ_{p≤n} 1/p = ln ln n + M + o(1)` with the Meissel–Mertens constant `M = 0.2614972128…` (https://en.wikipedia.org/wiki/Mertens%27_theorems; https://en.wikipedia.org/wiki/Meissel%E2%80%93Mertens_constant; the sum diverges, https://en.wikipedia.org/wiki/Divergence_of_the_sum_of_the_reciprocals_of_the_primes).

Sanity check, measured with a Python sieve: at `n = 10^6` the p²-starting sieve performs 2,122,048 markings while `n ln ln n ≈ 2,625,792` (ratio 0.81). The gap is expected: the loop runs only over `p ≤ √n`, and `Σ_{p≤√n} 1/p ≈ ln ln n − ln 2 + M ≈ ln ln n − 0.43`, with the p² start saving a little more. The `log log n` factor is tiny in practice: `ln ln 10^6 = 2.63`, `ln ln 10^12 = 3.32`, `ln ln 10^100 = 5.44`. That is why the sieve feels almost linear.

One warning: this is **pseudo-polynomial**. `O(n log log n)` is in the *value* `n`, but the input is `log n` bits, so the algorithm is exponential in input size (Wikipedia, https://en.wikipedia.org/wiki/Sieve_of_Eratosthenes). For huge `x` you do not sieve; you use combinatorial prime counting instead (see below).

## Making it fast in practice

### Odd-only

All even numbers except 2 are composite. Store index `i ↔ 2i+1`: memory halves and the inner step becomes `2p` (only odd multiples), so the work roughly halves too (cp-algorithms, https://cp-algorithms.com/algebra/sieve-of-eratosthenes.html).

### Wheel factorization

Generalize "skip evens" to "skip multiples of 2, 3, 5, …". After removing multiples of 2, 3 and 5, only `φ(30) = 8` of every 30 numbers survive (26.7%); for 2·3·5·7 it is `φ(210) = 48` of 210 (22.9%); for 2·3·5·7·11, 480 of 2310 (20.8%) (https://en.wikipedia.org/wiki/Wheel_factorization; φ computed directly). `primesieve` uses mod-30 and mod-210 wheels.

### Bytes vs bits

cp-algorithms' benchmark: `vector<bool>` (1 bit/entry) is 1.4–1.7× faster than `vector<char>` for the plain sieve because the array fits in cache; in a *segmented* sieve `vector<char>` is about 3× faster because it avoids the bit manipulation. In Python the same trade-off appears differently: a `list[bool]` stores 8-byte pointers (plus two shared bool objects), while a `bytearray` stores one byte per flag.

### Slice assignment (Python)

`s[p*p::p] = bytearray(len(range(p*p, n+1, p)))` pushes the inner loop into C. On my run at `n = 10^6` this took 1.2 ms against 27.0 ms for the nested Python loop (22×), and 0.4 ms with the odd-only variant (67×). The cost is a temporary of about `n/p` bytes, so for `p = 2` you briefly need an extra `n/2` bytes.

### Segmented sieve

Sieve only needs primes `≤ √n` to process any block. Split `[2, n]` into blocks of size `S` chosen to fit L1/L2, sieve each with the base primes, discard the block. Memory drops from `O(n)` to `O(√n + S)` with the same `O(n log log n)` time (cp-algorithms; Wikipedia; Bays & Hudson 1977, https://doi.org/10.1007/BF01932283). The segmented sieve was first published by Singleton in 1969 according to the primesieve docs.

For a range `[L, R]` (SPOJ PRIME1 shape) the time is `O((R-L+1) log log R + √R log log √R)` (cp-algorithms, https://cp-algorithms.com/algebra/sieve-of-eratosthenes.html).

The production version is `primesieve`: segmented Eratosthenes plus wheel, `O(n log log n)` operations, `O(√n)` memory, a bucket sieve above `2^32` for cache efficiency, 8 bytes per sieving prime (about `π(√n)×8` bytes per thread) (https://github.com/kimwalisch/primesieve/blob/master/doc/ALGORITHMS.md; https://primesieve.org/). In Python, SymPy's `Sieve` is a dynamically growing Eratosthenes capped at `2^32−1` (https://docs.sympy.org/latest/modules/ntheory.html).

## Measured in Python

CPython 3.10.12, one core, 2026-12-21, `n = 10^6`. All variants returned the same 78,498 primes.

| variant | time |
|---|---:|
| plain nested loop | 27.0 ms |
| `bytearray` slice assignment | 1.2 ms |
| odd-only + slice | 0.4 ms |
| linear sieve (spf) | 74.6 ms |
| segmented (naive Python inner loop, block 65,536) | 58.7 ms |

Odd-only + slice: `n = 10^7` → 7 ms, `π = 664,579`; `n = 10^8` → 178 ms, `π = 5,761,455`. Sum of primes below 2,000,000: 142,913,828,922 (Project Euler 10 answer).

One machine, one run: read the ordering, not the exact numbers. The lesson holds: in Python the constant factor (C-level slicing) matters far more than the asymptotic difference between Eratosthenes and the linear sieve.

## The linear sieve (Euler's sieve)

Every composite `x` is generated exactly once as `x = i·p` with `p ≤ spf(i)`. The loop over primes breaks when `p == spf(i)`, so each `x` is written once and the total is `O(n)` (cp-algorithms, https://cp-algorithms.com/algebra/prime-sieve-linear.html).

```
spf[1] = 1
for i in 2..n:
    if spf[i] == 0: spf[i] = i; primes.append(i)
    for p in primes:
        if p > spf[i] or i*p > n: break
        spf[i*p] = p
```

Correctness: every `x` has exactly one representation `x = spf(x)·y` with `spf(y) ≥ spf(x)`; the outer loop reaches `y` and the inner loop reaches `p = spf(x)` (proof on cp-algorithms).

<figure class="dg">
<svg viewBox="0 0 480 155" role="img" aria-label="The smallest prime factor of 2 to 20. Primes have spf equal to themselves; composites point to a smaller prime, for example spf of 12 is 2.">
<text class="h" x="20" y="22">spf[x]: the smallest prime factor</text>
<text class="s mono m" x="16" y="54" text-anchor="middle">x</text>
<rect class="bx" x="32" y="36" width="22" height="26"/><text class="s mono" x="43" y="54" text-anchor="middle">2</text>
<rect class="bx" x="54" y="36" width="22" height="26"/><text class="s mono" x="65" y="54" text-anchor="middle">3</text>
<rect class="bx" x="76" y="36" width="22" height="26"/><text class="s mono" x="87" y="54" text-anchor="middle">4</text>
<rect class="bx" x="98" y="36" width="22" height="26"/><text class="s mono" x="109" y="54" text-anchor="middle">5</text>
<rect class="bx" x="120" y="36" width="22" height="26"/><text class="s mono" x="131" y="54" text-anchor="middle">6</text>
<rect class="bx" x="142" y="36" width="22" height="26"/><text class="s mono" x="153" y="54" text-anchor="middle">7</text>
<rect class="bx" x="164" y="36" width="22" height="26"/><text class="s mono" x="175" y="54" text-anchor="middle">8</text>
<rect class="bx" x="186" y="36" width="22" height="26"/><text class="s mono" x="197" y="54" text-anchor="middle">9</text>
<rect class="bx" x="208" y="36" width="22" height="26"/><text class="s mono" x="219" y="54" text-anchor="middle">10</text>
<rect class="bx" x="230" y="36" width="22" height="26"/><text class="s mono" x="241" y="54" text-anchor="middle">11</text>
<rect class="bx" x="252" y="36" width="22" height="26"/><text class="s mono" x="263" y="54" text-anchor="middle">12</text>
<rect class="bx" x="274" y="36" width="22" height="26"/><text class="s mono" x="285" y="54" text-anchor="middle">13</text>
<rect class="bx" x="296" y="36" width="22" height="26"/><text class="s mono" x="307" y="54" text-anchor="middle">14</text>
<rect class="bx" x="318" y="36" width="22" height="26"/><text class="s mono" x="329" y="54" text-anchor="middle">15</text>
<rect class="bx" x="340" y="36" width="22" height="26"/><text class="s mono" x="351" y="54" text-anchor="middle">16</text>
<rect class="bx" x="362" y="36" width="22" height="26"/><text class="s mono" x="373" y="54" text-anchor="middle">17</text>
<rect class="bx" x="384" y="36" width="22" height="26"/><text class="s mono" x="395" y="54" text-anchor="middle">18</text>
<rect class="bx" x="406" y="36" width="22" height="26"/><text class="s mono" x="417" y="54" text-anchor="middle">19</text>
<rect class="bx" x="428" y="36" width="22" height="26"/><text class="s mono" x="439" y="54" text-anchor="middle">20</text>
<text class="s mono m" x="16" y="86" text-anchor="middle">spf</text>
<rect class="bxo" x="32" y="68" width="22" height="26"/><text class="s mono" x="43" y="86" text-anchor="middle">2</text>
<rect class="bxo" x="54" y="68" width="22" height="26"/><text class="s mono" x="65" y="86" text-anchor="middle">3</text>
<rect class="bxa" x="76" y="68" width="22" height="26"/><text class="s mono" x="87" y="86" text-anchor="middle">2</text>
<rect class="bxo" x="98" y="68" width="22" height="26"/><text class="s mono" x="109" y="86" text-anchor="middle">5</text>
<rect class="bxa" x="120" y="68" width="22" height="26"/><text class="s mono" x="131" y="86" text-anchor="middle">2</text>
<rect class="bxo" x="142" y="68" width="22" height="26"/><text class="s mono" x="153" y="86" text-anchor="middle">7</text>
<rect class="bxa" x="164" y="68" width="22" height="26"/><text class="s mono" x="175" y="86" text-anchor="middle">2</text>
<rect class="bxa" x="186" y="68" width="22" height="26"/><text class="s mono" x="197" y="86" text-anchor="middle">3</text>
<rect class="bxa" x="208" y="68" width="22" height="26"/><text class="s mono" x="219" y="86" text-anchor="middle">2</text>
<rect class="bxo" x="230" y="68" width="22" height="26"/><text class="s mono" x="241" y="86" text-anchor="middle">11</text>
<rect class="bxa" x="252" y="68" width="22" height="26"/><text class="s mono" x="263" y="86" text-anchor="middle">2</text>
<rect class="bxo" x="274" y="68" width="22" height="26"/><text class="s mono" x="285" y="86" text-anchor="middle">13</text>
<rect class="bxa" x="296" y="68" width="22" height="26"/><text class="s mono" x="307" y="86" text-anchor="middle">2</text>
<rect class="bxa" x="318" y="68" width="22" height="26"/><text class="s mono" x="329" y="86" text-anchor="middle">3</text>
<rect class="bxa" x="340" y="68" width="22" height="26"/><text class="s mono" x="351" y="86" text-anchor="middle">2</text>
<rect class="bxo" x="362" y="68" width="22" height="26"/><text class="s mono" x="373" y="86" text-anchor="middle">17</text>
<rect class="bxa" x="384" y="68" width="22" height="26"/><text class="s mono" x="395" y="86" text-anchor="middle">2</text>
<rect class="bxo" x="406" y="68" width="22" height="26"/><text class="s mono" x="417" y="86" text-anchor="middle">19</text>
<rect class="bxa" x="428" y="68" width="22" height="26"/><text class="s mono" x="439" y="86" text-anchor="middle">2</text>
<text class="s mono" x="20" y="120">12 = 2 · 6 → 2 · 2 · 3</text>
<text class="s m" x="20" y="140">peel spf[x], then repeat on x / spf[x]</text>
</svg>
<figcaption>spf[x] is the smallest prime factor. Green cells are primes (spf = x); every composite points at a smaller prime, so you can peel factors until 1.</figcaption>
</figure>


What it buys: the smallest-prime-factor table. From `spf` you get factorization of any `x` in `O(log x)`, and with one pass you can also compute multiplicative functions: Euler's `φ`, number of divisors `τ`, sum of divisors `σ`, Möbius `μ` (cp-algorithms: https://cp-algorithms.com/algebra/phi-function.html, https://cp-algorithms.com/algebra/divisors.html).

What it costs: `n` words of memory. cp-algorithms: "an array of `n` numbers, while for the classic sieve it is enough to have `n` bits of memory (which is 32 times less)", useful "only until numbers of order `10^7`", and in practice about as fast as a typical Eratosthenes but much slower than a segmented one. My 74.6 ms vs 1.2 ms at `n = 10^6` agrees for Python.

History: it is a variant of Algorithm 3.3 in Pritchard's *Linear prime-number sieves: a family tree* (1987) per cp-algorithms; Wikipedia notes the same sieve appears in Euler's proof of the zeta product and was observed to be linear by Gries & Misra (1978) (https://doi.org/10.1145/359657.359660).

## The rest of the family

| sieve | time | memory | notes |
|---|---|---|---|
| Eratosthenes | `O(n log log n)` | `O(n)` bits, `O(√n)` segmented | simple, the practical default |
| Euler / linear | `O(n)` | `O(n)` words | gives `spf`, factorizations, multiplicative functions |
| Atkin | `O(N)` operations | `O(N)` bits (`O(√N/log N)` bits segmented) | primes only, complex, not faster in practice |
| Sundaram | `O(n log n)` | about `n/2` | removes `i+j+2ij`; odd primes are `2i+1` |
| Pritchard wheel | `O(N/log log N)` operations | `O(N)` words, `O(N/log log N)` bits variant | first sublinear sieve, not competitive |

Sources for the table: https://en.wikipedia.org/wiki/Sieve_of_Eratosthenes, https://cp-algorithms.com/algebra/sieve-of-eratosthenes.html, https://cp-algorithms.com/algebra/prime-sieve-linear.html, https://en.wikipedia.org/wiki/Sieve_of_Atkin, https://en.wikipedia.org/wiki/Sieve_of_Sundaram, https://en.wikipedia.org/wiki/Sieve_of_Pritchard.

**Atkin.** Three quadratic forms (`4x²+y²`, `3x²+y²`, `3x²−y²`) flip candidate entries, then multiples of prime squares are cleared. It is `O(N)` operations with `O(N)` bits, but Wikipedia is blunt: a maximally wheel-factorized Eratosthenes with 2/3/5/7/11/13/17/19 pre-culling is faster in practice, because Atkin's operations have a worse constant and the square-free culling has poor locality (https://en.wikipedia.org/wiki/Sieve_of_Atkin; Atkin & Bernstein, Math. Comp. 73 (2004), https://cr.yp.to/papers/primesieves.pdf). Bernstein's `primegen` (Atkin) generates the 50,847,534 primes ≤ 10^9 in 8 s on a Pentium II-350 (https://cr.yp.to/primegen.html).

**Sundaram.** Start from `1..n`, delete every `i+j+2ij` with `1 ≤ i ≤ j`, then `2i+1` for the survivors is exactly the odd primes. It is a restatement of Eratosthenes with worse constants; useful as a curiosity (https://en.wikipedia.org/wiki/Sieve_of_Sundaram).

**Pritchard.** Builds progressively larger wheels; `O(N/log log N)` operations on words of `O(log N)` size, `O(N)` words, and a variant with `O(N/log log N)` bits. It was the first sieve with sublinear running time, and its asymptotic bound has not been improved, but a segmented Eratosthenes is faster in practice because of its much smaller memory and cache-friendly access (https://en.wikipedia.org/wiki/Sieve_of_Pritchard; Pritchard 1981, https://doi.org/10.1145/358527.358540).

## Counting primes: `π(x)`

Sieve values, from OEIS A006880 (https://oeis.org/A006880; cross-checked with Wikipedia's prime-counting function page and with my own sieve up to `10^8`):

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 12 | 22 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| π(10^k) | 4 | 25 | 168 | 1,229 | 9,592 | 78,498 | 664,579 | 5,761,455 | 50,847,534 | 37,607,912,018 | 201,467,286,689,315,906,290 |

The prime number theorem, proved independently by Hadamard and de la Vallée Poussin in 1896, says `π(x) ~ x/ln x` (https://en.wikipedia.org/wiki/Prime_number_theorem; https://en.wikipedia.org/wiki/Prime-counting_function). At `10^22`, `x/ln x ≈ 1.97·10^20` against the true `2.01·10^20`: within 2%.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Log-log plot of the prime count from 10 to 10^9 against x over ln x. The two curves are almost straight and almost on top of each other.">
<text class="h" x="20" y="22">π(x) vs x / ln x, log-log</text>
<path class="gr" d="M50,40 V230 M150,40 V230 M250,40 V230 M350,40 V230 M450,40 V230"/>
<path class="gr" d="M50,40 H450 M50,87.5 H450 M50,135 H450 M50,182.5 H450"/>
<path class="ln" d="M50,230 H450 M50,230 V40"/>
<text class="s mono m" x="50" y="248" text-anchor="middle">10^1</text>
<text class="s mono m" x="150" y="248" text-anchor="middle">10^3</text>
<text class="s mono m" x="250" y="248" text-anchor="middle">10^5</text>
<text class="s mono m" x="350" y="248" text-anchor="middle">10^7</text>
<text class="s mono m" x="450" y="248" text-anchor="middle">10^9</text>
<text class="s mono m" x="44" y="234" text-anchor="end">10^0</text>
<text class="s mono m" x="44" y="186.5" text-anchor="end">10^2</text>
<text class="s mono m" x="44" y="139" text-anchor="end">10^4</text>
<text class="s mono m" x="44" y="91.5" text-anchor="end">10^6</text>
<text class="s mono m" x="44" y="44" text-anchor="end">10^8</text>
<polyline class="la" points="50,215.7 100,196.8 150,177.2 200,156.6 250,135.4 300,113.8 350,91.7 400,69.4 450,47.0"/>
<polyline class="lo dash" points="50,214.9 100,198.3 150,178.7 200,157.9 250,136.5 300,114.6 350,92.4 400,70.0 450,47.5"/>
<text class="ac" x="350" y="58">π(x)</text>
<text class="ok" x="350" y="76">x / ln x</text>
</svg>
<figcaption>On log-log axes both curves are almost straight and almost on top of each other: by 10^9, π(x) is about 5% above x/ln x.</figcaption>
</figure>


To *count* beyond a sieve, use `primecount`: combinatorial algorithms (Gourdon's algorithm by default), `π(x)` up to `x = 10^31`, benchmarked against the same OEIS values (https://github.com/kimwalisch/primecount).

## Beyond primes: the sieve as a smallest-factor table

Once you have `spf[]`, anything multiplicative is one pass away:

- factorization: peel `spf[x]` until 1, `O(log x)`.
- `φ(n)`: `φ(x·p) = φ(x)·p` if `p | x`, else `φ(x)·(p-1)`.
- `τ(n)` (divisor count) and `σ(n)`: keep an exponent counter next to each value.
- `μ(n)`: 0 if a square divides `n`, else `(-1)^(number of prime factors)`.

That is why the linear sieve is worth its memory when the task is "factorize many numbers" or "compute a multiplicative function up to n" rather than "list primes" (cp-algorithms phi/divisors pages).

## Pitfalls and edge cases

- **`n < 2`**: return nothing. Set `s[0] = s[1] = False` unconditionally, and loop only while `p² ≤ n` (`isqrt`, not `sqrt`).
- **Overflow**: in C++/Java, `p*p` overflows `int` for `p` near 46341; use `long long` (cp-algorithms).
- **Odd-only off-by-one**: 2 is not in the array. In my own run, forgetting to add it back gave `π(10^7) = 664,578` instead of `664,579`.
- **Python memory**: `[True]*n` is a list of n pointers (8 bytes each), not n bits; `bytearray` is 8× smaller.
- **Slice temporary**: `s[p*p::p] = bytearray(...)` allocates `~n/p` bytes; for `p=2` that is `n/2`.
- **Linear sieve is not automatically faster**: more memory traffic; measure (cp-algorithms says so, my run agrees).
- **Segmented first block**: mark 0 and 1, and start crossing at `max(p², ⌈L/p⌉·p)` so the base primes are not crossed out themselves (cp-algorithms).
- **LeetCode 204 counts primes strictly below `n`**, so sieve `n` and count from index 2 to `n-1`.

## Practice

- LeetCode 204, Count Primes (`n ≤ 5·10^6`): https://leetcode.com/problems/count-primes/
- SPOJ PRIME1, Prime Generator (segmented): https://www.spoj.com/problems/PRIME1/
- Project Euler 10, Summation of Primes: https://projecteuler.net/problem=10
- LeetCode Four Divisors, Closest Prime Numbers in Range (sieve-based, listed by cp-algorithms): https://leetcode.com/problems/four-divisors/, https://leetcode.com/problems/closest-prime-numbers-in-range/

## Sources

- https://en.wikipedia.org/wiki/Sieve_of_Eratosthenes
- https://cp-algorithms.com/algebra/sieve-of-eratosthenes.html
- https://cp-algorithms.com/algebra/prime-sieve-linear.html
- https://en.wikipedia.org/wiki/Sieve_of_Atkin
- https://cr.yp.to/papers/primesieves.pdf (Atkin & Bernstein, *Prime sieves using binary quadratic forms*)
- https://en.wikipedia.org/wiki/Sieve_of_Sundaram
- https://en.wikipedia.org/wiki/Sieve_of_Pritchard
- https://doi.org/10.1145/358527.358540 (Pritchard, *A Sublinear Additive Sieve*)
- https://en.wikipedia.org/wiki/Wheel_factorization
- https://en.wikipedia.org/wiki/Prime_number_theorem
- https://en.wikipedia.org/wiki/Prime-counting_function
- https://oeis.org/A006880
- https://en.wikipedia.org/wiki/Mertens%27_theorems
- https://en.wikipedia.org/wiki/Meissel%E2%80%93Mertens_constant
- https://en.wikipedia.org/wiki/Divergence_of_the_sum_of_the_reciprocals_of_the_primes
- https://github.com/kimwalisch/primesieve/blob/master/doc/ALGORITHMS.md
- https://primesieve.org/
- https://github.com/kimwalisch/primecount
- https://www.cs.hmc.edu/~oneill/papers/Sieve-JFP.pdf (O'Neill, *The Genuine Sieve of Eratosthenes*)
- https://research.cs.wisc.edu/techreports/1990/TR909.pdf (Sorenson, *An Introduction to Prime Number Sieves*)
- https://doi.org/10.1145/359657.359660 (Gries & Misra, *A linear sieve algorithm for finding prime numbers*)
- https://doi.org/10.1007/BF01932283 (Bays & Hudson, *The segmented sieve of Eratosthenes*)
- https://cp-algorithms.com/algebra/phi-function.html
- https://cp-algorithms.com/algebra/divisors.html
- https://cp-algorithms.com/algebra/primality_tests.html
- https://docs.sympy.org/latest/modules/ntheory.html
- https://leetcode.com/problems/count-primes/
- https://www.spoj.com/problems/PRIME1/
- https://projecteuler.net/problem=10
- https://cr.yp.to/primegen.html
