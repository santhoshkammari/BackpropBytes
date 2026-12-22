# Bit manipulation & math

Small tricks with exact costs. Every interview answer here should include the number: how many iterations, how many multiplications, how fast the numbers grow.

### 1. Why does `-5 >> 1` give `-3` in Python?

**Answer.** Python integers behave like infinite two's complement: a negative number has infinitely many leading 1 bits. Arithmetic right shift keeps the sign, so -5 (…11111011) becomes …11111101 = -3. That equals `-5 // 2` (floor division), not truncation toward zero (which would be -2). In C or Java the int is fixed-width, so the same shift gives -3 as well, but overflow wraps; in Python there is no overflow because ints are arbitrary precision.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)

### 2. What do `n & 1`, `n & (n-1)` and `n & -n` tell you?

**Answer.** `n & 1` is the parity: 1 means odd. `n & (n-1)` clears the lowest set bit, so it is 0 exactly when n is a power of two (and n > 0). `n & -n` isolates the lowest set bit: it is 4 for n = 12, and it is the key step of Fenwick trees. All three are O(1) on machine words.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Bit rows for 12, 11 and their AND. 12 is 1100, 11 is 1011, and the AND is 1000, which is 8. Subtracting one borrows through the trailing zeros, and the AND keeps only the bits above the lowest set bit of 12.">
<text class="h" x="24" y="24">n &amp; (n-1) clears the lowest set bit</text>
<text class="s m" x="162" y="44" text-anchor="middle">8</text>
<text class="s m" x="206" y="44" text-anchor="middle">4</text>
<text class="s m" x="250" y="44" text-anchor="middle">2</text>
<text class="s m" x="294" y="44" text-anchor="middle">1</text>
<text class="s" x="130" y="79" text-anchor="end">n = 12</text>
<rect class="bx" x="140" y="56" width="44" height="36"/><text class="s mono" x="162" y="79" text-anchor="middle">1</text>
<rect class="bxa" x="184" y="56" width="44" height="36"/><text class="s mono" x="206" y="79" text-anchor="middle">1</text>
<rect class="bx" x="228" y="56" width="44" height="36"/><text class="s mono" x="250" y="79" text-anchor="middle">0</text>
<rect class="bx" x="272" y="56" width="44" height="36"/><text class="s mono" x="294" y="79" text-anchor="middle">0</text>
<text class="s" x="130" y="123" text-anchor="end">n-1 = 11</text>
<rect class="bx" x="140" y="100" width="44" height="36"/><text class="s mono" x="162" y="123" text-anchor="middle">1</text>
<rect class="bxw" x="184" y="100" width="44" height="36"/><text class="s mono" x="206" y="123" text-anchor="middle">0</text>
<rect class="bxw" x="228" y="100" width="44" height="36"/><text class="s mono" x="250" y="123" text-anchor="middle">1</text>
<rect class="bxw" x="272" y="100" width="44" height="36"/><text class="s mono" x="294" y="123" text-anchor="middle">1</text>
<path class="gr" d="M140,144 H316"/>
<text class="s" x="130" y="175" text-anchor="end">AND = 8</text>
<rect class="bxo" x="140" y="152" width="44" height="36"/><text class="s mono" x="162" y="175" text-anchor="middle">1</text>
<rect class="bx" x="184" y="152" width="44" height="36"/><text class="s mono" x="206" y="175" text-anchor="middle">0</text>
<rect class="bx" x="228" y="152" width="44" height="36"/><text class="s mono" x="250" y="175" text-anchor="middle">0</text>
<rect class="bx" x="272" y="152" width="44" height="36"/><text class="s mono" x="294" y="175" text-anchor="middle">0</text>
<text class="s m" x="24" y="208">Subtracting 1 borrows through the trailing zeros:</text>
<text class="s m" x="24" y="226">the lowest 1 becomes 0 and every bit below it becomes 1.</text>
</svg>
<figcaption>The AND keeps only the bits above the lowest set bit of n, so each iteration removes exactly one set bit.</figcaption>
</figure>

### 3. Count set bits: why is Kernighan's loop O(number of 1s)?

**Answer.** Each `n &= n - 1` removes exactly one set bit, so the loop runs once per set bit, not once per bit position: O(popcount) versus O(word size) for shifting through every position. In Python, `n.bit_count()` does it in C, and `bin(n).count("1")` is the readable but slower version. For a 32-bit word the worst case is 32 iterations either way, but Kernighan wins on sparse numbers.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)

### 4. XOR: what are the standard tricks?

**Answer.** `x ^ x = 0`, `x ^ 0 = x`, and XOR is commutative, so XOR-ing everything cancels pairs: the single number in an array of duplicates is one pass, O(n). It also finds the missing number in `1..n` (XOR all values and all indices). Swapping with `a ^= b; b ^= a; a ^= b` works but is a party trick: it breaks if both names refer to the same variable. When two numbers appear once and everything else twice, XOR-ing all leaves their XOR; `xor & -xor` isolates a bit where they differ, which splits the array into two groups that each XOR to one answer.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)

### 5. Fast exponentiation: what is the recurrence and its cost?

**Answer.** `pow(a, b) = pow(a, b//2)² × (a if b odd else 1)`, so the exponent halves each step: O(log b) multiplications instead of O(b). Iteratively, square the base and multiply into the result whenever the current bit of b is 1. With a modulus at each step it stays cheap for huge exponents, which is exactly RSA: Python's `pow(a, b, m)` is this loop in C.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)

### 6. Euclid's GCD: why is it O(log min(a, b))?

**Answer.** Each step replaces (a, b) with (b, a mod b), and the remainder is smaller than b. If b ≤ a/2, the new pair's larger value is already at most a/2. If b > a/2, then a mod b = a - b < a/2, so after one more step the larger value is below a/2. Two steps at most halve the input, so O(log min(a, b)). The worst case is consecutive Fibonacci numbers, where every division has quotient 1: Lamé's theorem bounds the number of steps by the Fibonacci index.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)

### 7. Why is the sieve of Eratosthenes O(n log log n)?

**Answer.** For each prime p ≤ √n, cross out multiples starting at p², doing about n/p work. The total is n·Σ(1/p over primes p ≤ n) = n·(log log n + constant), because the sum of reciprocals of primes grows like log log n. The clever detail is starting at p²: every smaller multiple p·q with q < p was already crossed out by q. Memory is O(n) bits with a boolean array, and a segmented sieve reduces it further.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)

### 8. Integer overflow and floating point: what changes between C++ and Python?

**Answer.** In C++ a 32-bit int wraps at 2³¹; overflow is undefined for signed ints, so the safe fix is a wider type or an explicit check (`mid = lo + (hi - lo) / 2` also avoids overflow in binary search). Python ints are arbitrary precision, so they never overflow but get slower as they grow. Floats are IEEE 754 doubles in both: `0.1 + 0.2 != 0.3` because 0.1 has no exact binary representation, so compare with a tolerance or use `math.isclose`, and use `Decimal` for money.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)

### 9. Why is `(-7) % 3 == 2` in Python?

**Answer.** Python's `%` returns a result with the sign of the divisor, so it satisfies `a == (a // b) * b + a % b`: -7 = (-3)·3 + 2. C and Java truncate toward zero instead and give -1. That matters for wraps and hashing: `(-1) % m` is m-1 in Python (a valid index), not -1. `divmod` returns both parts consistently, and `pow(a, -1, m)` (Python 3.8+) is the modular inverse when gcd(a, m) = 1.

**Explained in:** [Bit manipulation & math](../parts/02-data-structures-algorithms-coding-interviews.html#bit-manipulation-math)
