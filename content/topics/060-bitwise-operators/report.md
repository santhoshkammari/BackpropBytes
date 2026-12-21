# 060 — Bitwise operators

**Part:** Data Structures & Algorithms (Coding Interviews) > Bit Manipulation & Math > Bitwise operators
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

An integer in a computer is a row of **bits** (binary digits), each 0 or 1. The bit at position i (counting from 0 on the right) is worth 2^i, so 52 = 32 + 16 + 4 = `110100`. Six operators act on those rows: `&` (and), `|` (or), `^` (xor), `~` (not), `<<` (shift left), `>>` (shift right).

This is the smallest toolkit in the whole curriculum and also one of the most reused:

- Interview warm-ups: single number, count bits, power of two, subsets.
- **Bitmask DP**: the state of "which items are used" is an integer, and `mask` operations are the transitions.
- ML internals: attention masks, packed low-bit weights, Bloom filters, binary hashing, bitset labels.

The whole topic rests on four identities (`^` cancels, `n & (n-1)` clears, `n & -n` isolates, `1 << i` selects) and on knowing exactly how the machine represents negative numbers.

## Reading a number as bits

Definitions used everywhere below:

- **LSB** (least significant bit): position 0, worth 1. **MSB**: the highest set position (the leftmost 1).
- **set bit**: a bit equal to 1; **clear bit**: 0.
- **popcount** / Hamming weight: the number of set bits.
- **mask**: an integer used to select bits, e.g. `1 << i` selects bit i.

Python prints bits with `bin(n)` (`bin(52)` = `'0b110100'`) or `format(n, '06b')` = `'110100'`. In C/C++ a 32-bit `int` holds exactly 32 bits; Python ints hold as many bits as needed (arbitrary precision) and behave as if they were two's complement with an infinite number of sign bits (Python docs: https://docs.python.org/3/library/stdtypes.html).

## The six operators

Per-bit truth table (the one thing to memorize):

| a | b | a & b | a \| b | a ^ b |
|---|---|-------|--------|-------|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 |
| 1 | 0 | 0 | 1 | 1 |
| 1 | 1 | 1 | 1 | 0 |

- `&` (and): 1 only where **both** are 1 -> intersection of sets.
- `|` (or): 1 where **either** is 1 -> union.
- `^` (xor): 1 where they **differ** -> symmetric difference.
- `~` (not): flips every bit.
- `<<` / `>>`: move bits left / right, filling with 0 (left) or the sign bit (right).

Shifts are multiplication and division by powers of two: the Python docs define `x << n` as `x * 2**n` and `x >> n` as `x // 2**n` (floor division). So `5 << 1 = 10`, `5 >> 1 = 2`, and `-5 >> 1 = -3` because floor(-2.5) = -3. A negative shift count raises `ValueError`.

### Negative numbers: two's complement

The machine stores `-x` as the bits of `x` flipped plus 1 (`-x = ~x + 1`, equivalently `~x = -x - 1`). The leftmost bit is then worth a negative power of two: in 4 bits `1010` = -8 + 2 = -6, not 10.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Four-bit view of two's complement. 5 is 0101. Flipping every bit gives 1010. Read as a signed 4-bit number, 1010 is minus 8 plus 2, which is minus 6. So tilde 5 equals minus 6, matching the rule tilde x equals minus x minus 1.">
<text class="h" x="20" y="22">Two's complement, 4-bit view</text>
<text class="s m" x="88" y="38" text-anchor="middle">8</text>
<text class="s m" x="128" y="38" text-anchor="middle">4</text>
<text class="s m" x="168" y="38" text-anchor="middle">2</text>
<text class="s m" x="208" y="38" text-anchor="middle">1</text>
<text class="s m" x="252" y="38">weights</text>
<text class="mono" x="60" y="63" text-anchor="end">5</text>
<rect class="bx" x="70" y="44" width="36" height="28"/><text class="mono" x="88" y="63" text-anchor="middle">0</text>
<rect class="bx" x="110" y="44" width="36" height="28"/><text class="mono" x="128" y="63" text-anchor="middle">1</text>
<rect class="bx" x="150" y="44" width="36" height="28"/><text class="mono" x="168" y="63" text-anchor="middle">0</text>
<rect class="bx" x="190" y="44" width="36" height="28"/><text class="mono" x="208" y="63" text-anchor="middle">1</text>
<text class="s mono" x="252" y="63">= 5</text>
<text class="mono" x="60" y="103" text-anchor="end">~5</text>
<rect class="bxa" x="70" y="84" width="36" height="28"/><text class="mono" x="88" y="103" text-anchor="middle">1</text>
<rect class="bxa" x="110" y="84" width="36" height="28"/><text class="mono" x="128" y="103" text-anchor="middle">0</text>
<rect class="bxa" x="150" y="84" width="36" height="28"/><text class="mono" x="168" y="103" text-anchor="middle">1</text>
<rect class="bxa" x="190" y="84" width="36" height="28"/><text class="mono" x="208" y="103" text-anchor="middle">0</text>
<text class="s mono ac" x="252" y="103">flip every bit</text>
<text class="mono" x="60" y="143" text-anchor="end">signed</text>
<rect class="bxo" x="70" y="124" width="36" height="28"/><text class="mono" x="88" y="143" text-anchor="middle">1</text>
<rect class="bxo" x="110" y="124" width="36" height="28"/><text class="mono" x="128" y="143" text-anchor="middle">0</text>
<rect class="bxo" x="150" y="124" width="36" height="28"/><text class="mono" x="168" y="143" text-anchor="middle">1</text>
<rect class="bxo" x="190" y="124" width="36" height="28"/><text class="mono" x="208" y="143" text-anchor="middle">0</text>
<text class="s mono ok" x="252" y="143">−8 + 2 = −6</text>
<text class="s" x="20" y="180">~x = −x − 1, so ~5 = −6. The leftmost bit is worth −8, not +8.</text>
<text class="s m" x="20" y="202">Python keeps the sign forever: the 8-bit view of ~5 is 1111 1010.</text>
<text class="s m" x="20" y="224">-x is stored as ~x + 1: flip, then add one.</text>
</svg>
<figcaption>Flipping all bits of 5 gives 1010, which as a signed 4-bit number is −6: hence ~x = −x − 1.</figcaption>
</figure>

Consequences worth memorizing (all verified in Python):

- `~5 == -6`, `~0 == -1`, `~(-1) == 0`.
- `-5 >> 1 == -3` (arithmetic shift = floor division), while `-5 << 1 == -10`.
- `6 & -6 == 2`: the lowbit survives even for a negative operand.
- Python's `(-1).bit_count() == 1` (it counts the absolute value), but a 32-bit C `popcount(-1u)` is 32.

### Precedence gotcha

Python's precedence puts `&` above `^` above `|`, and **all of them above comparisons** (Python docs: https://docs.python.org/3/reference/expressions.html). So `n & 1 == 0` means `(n & 1) == 0` in Python. In C, `==` binds tighter than `&`, so the same text means `n & (1 == 0)`, which is always 0. Always parenthesize `(n & 1) == 0` when porting.

## XOR: the cancellation operator

XOR is addition of bits mod 2. Its three properties do all the work:

- `x ^ x = 0` (a value cancels itself).
- `x ^ 0 = x` (0 is the identity).
- commutative and associative (order and grouping do not matter).

So XORing a list keeps exactly the values that appear an odd number of times.

### Single number (LeetCode 136)

Every value appears twice except one. XOR everything: the pairs vanish and the odd one remains.

```
def single_number(a):
    x = 0
    for v in a:
        x ^= v
    return x            # single_number([4, 1, 2, 1, 2]) == 4
```

O(n) time, O(1) space. A hash set also works but costs O(n) space; XOR is the whole point of the problem.

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="XOR of 4, 1, 2, 1, 2. The running values are 4, 5, 7, 6, 4. The two copies of 1 cancel each other, the two copies of 2 cancel each other, and the running value comes back to 4.">
<text class="h" x="20" y="22">Single number: 4 ^ 1 ^ 2 ^ 1 ^ 2</text>
<text class="s m" x="20" y="46">values</text>
<rect class="bxa" x="80" y="32" width="52" height="28"/><text class="mono" x="106" y="51" text-anchor="middle">4</text>
<rect class="bx" x="142" y="32" width="52" height="28"/><text class="mono" x="168" y="51" text-anchor="middle">1</text>
<rect class="bxo" x="204" y="32" width="52" height="28"/><text class="mono" x="230" y="51" text-anchor="middle">2</text>
<rect class="bx" x="266" y="32" width="52" height="28"/><text class="mono" x="292" y="51" text-anchor="middle">1</text>
<rect class="bxo" x="328" y="32" width="52" height="28"/><text class="mono" x="354" y="51" text-anchor="middle">2</text>
<text class="s m" x="20" y="86">running</text>
<text class="mono" x="106" y="91" text-anchor="middle">4</text>
<text class="mono" x="168" y="91" text-anchor="middle">5</text>
<text class="mono" x="230" y="91" text-anchor="middle">7</text>
<text class="mono" x="292" y="91" text-anchor="middle">6</text>
<text class="mono ok" x="354" y="91" text-anchor="middle">4</text>
<path class="gr" d="M182,104 H244"/>
<path class="gr" d="M244,104 H306"/>
<text class="s m" x="168" y="122" text-anchor="middle">1 ^ 1 = 0</text>
<text class="s m" x="292" y="122" text-anchor="middle">2 ^ 2 = 0</text>
<text class="s" x="20" y="162">0 ^ 4 = 4, then ^1 = 5, ^2 = 7, ^1 = 6, ^2 = 4.</text>
<text class="s ok" x="20" y="184">Only 4 has an odd count, so the running value returns to 4.</text>
<text class="s m" x="20" y="206">Order and grouping never matter: xor is commutative and associative.</text>
<text class="s m" x="20" y="228">Pairs cancel wherever they sit in the list.</text>
</svg>
<figcaption>Every pair cancels (x ^ x = 0), so the running XOR ends on the only value with an odd count.</figcaption>
</figure>

### Two singles (LeetCode 260)

Every value appears twice except two. XOR everything: the result is `a ^ b`, which is nonzero (a != b). Pick one set bit of `x = a ^ b` with `x & -x`; a and b differ in that bit, so splitting the list by that bit puts a in one group and b in the other. XOR each group.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Array 4, 1, 2, 1, 2, 3. XOR of everything is 4 xor 3 equals 7, which is 111. The lowest set bit is 1, so split on bit 0: even values 4, 2, 2 XOR to 4, odd values 1, 1, 3 XOR to 3.">
<text class="h" x="20" y="22">Two singles: split on one set bit</text>
<text class="s m" x="20" y="44">values</text>
<rect class="bx" x="80" y="32" width="40" height="26"/><text class="mono" x="100" y="50" text-anchor="middle">4</text>
<rect class="bx" x="126" y="32" width="40" height="26"/><text class="mono" x="146" y="50" text-anchor="middle">1</text>
<rect class="bx" x="172" y="32" width="40" height="26"/><text class="mono" x="192" y="50" text-anchor="middle">2</text>
<rect class="bx" x="218" y="32" width="40" height="26"/><text class="mono" x="238" y="50" text-anchor="middle">1</text>
<rect class="bx" x="264" y="32" width="40" height="26"/><text class="mono" x="284" y="50" text-anchor="middle">2</text>
<rect class="bx" x="310" y="32" width="40" height="26"/><text class="mono" x="330" y="50" text-anchor="middle">3</text>
<text class="s mono" x="20" y="88">x = 4 ^ 1 ^ 2 ^ 1 ^ 2 ^ 3 = 4 ^ 3 = 7 = 111</text>
<text class="s mono ac" x="20" y="110">lowbit = x &amp; −x = 7 &amp; −7 = 1  →  split on bit 0</text>
<rect class="bxa" x="30" y="128" width="200" height="76" rx="6"/>
<text class="s ac" x="42" y="150">bit 0 = 0: 4, 2, 2</text>
<text class="mono" x="42" y="172">xor = 4 ^ 2 ^ 2</text>
<text class="mono" x="42" y="194">    = 4</text>
<rect class="bxa" x="250" y="128" width="200" height="76" rx="6"/>
<text class="s ac" x="262" y="150">bit 0 = 1: 1, 1, 3</text>
<text class="mono" x="262" y="172">xor = 1 ^ 1 ^ 3</text>
<text class="mono" x="262" y="194">    = 3</text>
<text class="s ok" x="20" y="234">Each group has one unpaired value: the answers are 4 and 3.</text>
<text class="s m" x="20" y="256">a and b differ in the chosen bit, so they never land in the same group.</text>
</svg>
<figcaption>The set bit chosen from a ^ b separates the two answers; each side then reduces to Single Number.</figcaption>
</figure>

### Missing number (LeetCode 268)

`0..n` minus one value, given as an array of length n. XOR all indices `0..n` with all values: every present number cancels, leaving the missing one. Same O(n)/O(1) shape.

### Single number II (LeetCode 137)

Every value appears three times except one. XOR alone no longer works (three copies do not cancel). Two standard fixes:

```
def single_number_ii(a):
    ones = twos = 0
    for x in a:
        ones, twos = (ones ^ x) & ~twos, (twos ^ x) & ~ones
    return ones
```

`ones` and `twos` count each bit mod 3: after three copies of a value, both registers return to 0. The other fix counts each bit position mod 3 and rebuilds the answer; it is O(32n) but easy to explain in an interview.

### XOR swap (and why not to use it)

```
a ^= b; b ^= a; a ^= b     # after: a, b = b, a
```

It works because the middle line is `b = b ^ (a ^ b) = a`. But if `a` and `b` are the **same variable**, the first line zeroes it. In Python just write `a, b = b, a`; in C use a temporary. XOR swap is a classic trick, not production code.

XOR is also the parity of RAID-style parity disks and the mixing step in many hash functions (e.g. `h ^= h >> 16`).

## Counting set bits (popcount)

The number of 1s in the binary form, also called the Hamming weight (https://en.wikipedia.org/wiki/Hamming_weight).

**Naive:** shift right until 0, add `n & 1` each step. O(number of bits).

**Kernighan's trick:** `n & (n - 1)` clears the **lowest set bit** (subtracting 1 turns that 1 into 0 and all lower 0s into 1s; the AND keeps only the higher bits). Loop until 0 -> exactly one iteration per set bit:

```
def popcount(n):
    c = 0
    while n:
        n &= n - 1
        c += 1
    return c
```

**Python 3.10+:** `n.bit_count()` does it in C. The docs say it returns the number of ones in the binary representation of the **absolute value**, so `(-19).bit_count() == 3` (19 = `10011`) and `(-1).bit_count() == 1`. For nonnegative ints it is exactly popcount, and it is much faster than `bin(n).count("1")`.

**All values up to n (LeetCode 338, Counting Bits):** `bits[i] = bits[i >> 1] + (i & 1)`. Dropping the last bit divides by 2, so the answer for i is the answer for i//2 plus the dropped bit. O(n) time and output.

**Hardware and SWAR:** CPUs have a POPCNT instruction; the classic branch-free version masks 32 bits in five rounds (`x = x - ((x >> 1) & 0x55555555)` ...). Python's `bit_count` is the production answer; C compilers expose `__builtin_popcount` (cp-algorithms: https://cp-algorithms.com/algebra/bit-manipulation.html).

## Power-of-two checks and the lowbit

Two one-liners, both from the same AND trick:

- **Is n a power of two?** Powers of two have exactly one set bit: `n & (n - 1) == 0`. The catch: `0 & -1 == 0` too, so check `n > 0` first (LeetCode 231).

  ```
  def is_power_of_two(n):
      return n > 0 and n & (n - 1) == 0
  ```

- **Isolate the lowest set bit:** `n & -n`. Since `-n = ~n + 1`, the addition carries through the trailing zeros and reproduces exactly the lowbit. `52 & -52 == 4`, `6 & -6 == 2`.

The same two operations power the **Fenwick tree** (binary indexed tree): a node at index i covers the range of length `i & -i`, updates walk `i += i & -i`, and prefix queries walk `i -= i & -i` (cp-algorithms: https://cp-algorithms.com/data_structures/fenwick.html).

Powers of two are everywhere in systems and ML: rounding a tensor dimension or buffer size up (`(n + 7) // 8 * 8`), hash-table capacities, block sizes, and alignment. `n & (n - 1)` is also the "clear the last item" step in subset DP.

## Bit masks and subsets

A mask is an integer where bit i answers "is element i included?". With `items = [a, b, c]`, `101` is `{a, c}` and `000` is `{}`. The four operations:

- add i: `m |= 1 << i`
- test i: `m & (1 << i)` (nonzero = present)
- remove i: `m &= ~(1 << i)`
- toggle i: `m ^= 1 << i`

**All subsets of n items:** every integer from 0 to `2**n - 1` is one subset, so `for m in range(1 << n)` visits all of them. Bit i of m = take item i.

**All submasks of a mask m:** `s = m; while s: ...; s = (s - 1) & m`, then handle `s = 0`. Subtracting 1 borrows inside m and the AND snaps back to the next smaller subset. Over every mask of n bits the total number of (mask, submask) pairs is `Σ 2^popcount(m) = 3^n` (each bit is: outside m, in m but not s, in s), which is why subset DP is O(3^n) and not O(4^n) (cp-algorithms: https://cp-algorithms.com/algebra/all-submasks.html).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Submask chain for m equal to 1011: 1011, 1010, 1001, 1000, then 0011, 0010, 0001, 0000. The sets are a, b, d; a, b; a, d; a; b, d; b; d; empty.">
<text class="h" x="20" y="22">Submasks of m = 1011 (11)</text>
<text class="s m" x="30" y="42">m</text>
<text class="s m" x="250" y="42">m without the top bit</text>
<rect class="bxa" x="30" y="50" width="24" height="24"/><text class="mono" x="42" y="67" text-anchor="middle">1</text>
<rect class="bxa" x="54" y="50" width="24" height="24"/><text class="mono" x="66" y="67" text-anchor="middle">0</text>
<rect class="bxa" x="78" y="50" width="24" height="24"/><text class="mono" x="90" y="67" text-anchor="middle">1</text>
<rect class="bxa" x="102" y="50" width="24" height="24"/><text class="mono" x="114" y="67" text-anchor="middle">1</text>
<text class="s mono" x="136" y="67">{a,b,d}</text>
<rect class="bx" x="250" y="50" width="24" height="24"/><text class="mono" x="262" y="67" text-anchor="middle">0</text>
<rect class="bx" x="274" y="50" width="24" height="24"/><text class="mono" x="286" y="67" text-anchor="middle">0</text>
<rect class="bx" x="298" y="50" width="24" height="24"/><text class="mono" x="310" y="67" text-anchor="middle">1</text>
<rect class="bx" x="322" y="50" width="24" height="24"/><text class="mono" x="334" y="67" text-anchor="middle">1</text>
<text class="s mono" x="356" y="67">{b,d}</text>
<rect class="bx" x="30" y="86" width="24" height="24"/><text class="mono" x="42" y="103" text-anchor="middle">1</text>
<rect class="bx" x="54" y="86" width="24" height="24"/><text class="mono" x="66" y="103" text-anchor="middle">0</text>
<rect class="bx" x="78" y="86" width="24" height="24"/><text class="mono" x="90" y="103" text-anchor="middle">1</text>
<rect class="bx" x="102" y="86" width="24" height="24"/><text class="mono" x="114" y="103" text-anchor="middle">0</text>
<text class="s mono" x="136" y="103">{a,b}</text>
<rect class="bx" x="250" y="86" width="24" height="24"/><text class="mono" x="262" y="103" text-anchor="middle">0</text>
<rect class="bx" x="274" y="86" width="24" height="24"/><text class="mono" x="286" y="103" text-anchor="middle">0</text>
<rect class="bx" x="298" y="86" width="24" height="24"/><text class="mono" x="310" y="103" text-anchor="middle">1</text>
<rect class="bx" x="322" y="86" width="24" height="24"/><text class="mono" x="334" y="103" text-anchor="middle">0</text>
<text class="s mono" x="356" y="103">{b}</text>
<rect class="bx" x="30" y="122" width="24" height="24"/><text class="mono" x="42" y="139" text-anchor="middle">1</text>
<rect class="bx" x="54" y="122" width="24" height="24"/><text class="mono" x="66" y="139" text-anchor="middle">0</text>
<rect class="bx" x="78" y="122" width="24" height="24"/><text class="mono" x="90" y="139" text-anchor="middle">0</text>
<rect class="bx" x="102" y="122" width="24" height="24"/><text class="mono" x="114" y="139" text-anchor="middle">1</text>
<text class="s mono" x="136" y="139">{a,d}</text>
<rect class="bx" x="250" y="122" width="24" height="24"/><text class="mono" x="262" y="139" text-anchor="middle">0</text>
<rect class="bx" x="274" y="122" width="24" height="24"/><text class="mono" x="286" y="139" text-anchor="middle">0</text>
<rect class="bx" x="298" y="122" width="24" height="24"/><text class="mono" x="310" y="139" text-anchor="middle">0</text>
<rect class="bx" x="322" y="122" width="24" height="24"/><text class="mono" x="334" y="139" text-anchor="middle">1</text>
<text class="s mono" x="356" y="139">{d}</text>
<rect class="bx" x="30" y="158" width="24" height="24"/><text class="mono" x="42" y="175" text-anchor="middle">1</text>
<rect class="bx" x="54" y="158" width="24" height="24"/><text class="mono" x="66" y="175" text-anchor="middle">0</text>
<rect class="bx" x="78" y="158" width="24" height="24"/><text class="mono" x="90" y="175" text-anchor="middle">0</text>
<rect class="bx" x="102" y="158" width="24" height="24"/><text class="mono" x="114" y="175" text-anchor="middle">0</text>
<text class="s mono" x="136" y="175">{a}</text>
<rect class="bxo" x="250" y="158" width="24" height="24"/><text class="mono" x="262" y="175" text-anchor="middle">0</text>
<rect class="bxo" x="274" y="158" width="24" height="24"/><text class="mono" x="286" y="175" text-anchor="middle">0</text>
<rect class="bxo" x="298" y="158" width="24" height="24"/><text class="mono" x="310" y="175" text-anchor="middle">0</text>
<rect class="bxo" x="322" y="158" width="24" height="24"/><text class="mono" x="334" y="175" text-anchor="middle">0</text>
<text class="s mono ok" x="356" y="175">empty</text>
<text class="s mono ac" x="20" y="210">s = (s − 1) &amp; m</text>
<text class="s m" x="20" y="230">8 submasks; over all m of n bits: Σ 2^popcount(m) = 3^n (here 81).</text>
</svg>
<figcaption>Subtract one and AND with m: each step drops to the next submask, and the last one is 0.</figcaption>
</figure>

**Bitmask DP.** `dp[mask]` = best cost after using the elements in `mask`. Transitions add one unused element (`for i in range(n): if not mask >> i & 1: ... dp[mask | 1 << i]`), which is O(2^n * n) states-transitions. The assignment problem and Held-Karp TSP (O(2^n n^2)) are the canonical examples.

**Gray code.** `g = i ^ (i >> 1)` maps 0,1,2,... to an order where consecutive values differ in exactly one bit: 0, 1, 3, 2, 6, 7, 5, 4 (cp-algorithms: https://cp-algorithms.com/algebra/gray-code.html). Useful when flipping one element at a time is cheaper than rebuilding (subset enumeration with incremental updates, hypercube search, rotary encoders).

## In ML

- **Attention masks.** A mask is a bitset per query: `1` = keep, `0` = drop. Padding masks, causal masks and packed-sequence masks are all AND/OR combinations of such bitsets; sparse attention patterns are often stored as block bitmasks.
- **Bitset labels.** Multi-label targets (1000s of labels) pack into machine words; and/or/xor plus popcount give intersection, union and Hamming loss in a few instructions. NumPy exposes this as `np.bitwise_and` (operator `&`) on integer arrays, and `np.bitwise_count` on newer versions.
- **Bloom filters.** A bit array plus k hash functions: `add` sets k bits, `query` checks them. No false negatives, a tunable false-positive rate, and tiny memory - used for dedup, cache keys and set-membership prefiltering in retrieval pipelines.
- **Binary hashing / embeddings.** Hashing or learned binary codes turn a vector into bits; Hamming distance via XOR + popcount is then a cheap similarity for near-duplicate search and LSH.
- **Low-bit formats and packing.** Quantized weights and activations are bit fields: sign, exponent, mantissa (fp16/bf16/fp8/fp4), and 1-bit or ternary weights pack many values per word. See the numerics topics (27, 337) for the formats themselves.
- **Feature and subset search.** For d <= 25 features, `mask` enumerates every subset; bitmask DP handles interactions, and bitset intersection makes "support" counting fast.

## Pitfalls

- **Python vs C:** Python ints are arbitrary precision and sign-extended forever. In C, `int` is 32 bits: `1 << 31` overflows a signed int (undefined behavior; use `1u << 31` or `1LL`), and shifting a negative value right is implementation-defined.
- **`>>` on negatives floors** (`-5 >> 1 == -3`); it is not truncation toward zero.
- **`~x` is `-x - 1`**, not "x with the bits of a fixed width flipped".
- **`bit_count` on negatives** counts the absolute value in Python: `(-1).bit_count() == 1`, while 32-bit C popcount of `0xFFFFFFFF` is 32.
- **Precedence:** `&` binds tighter than `==` in Python, looser in C. Parenthesize.
- **`&` on bools** is non-short-circuit; `and` is. Use `all(...)`/`any(...)` when short-circuit matters.
- **Zero passes the power-of-two test**: `0 & -1 == 0`.
- **Masks are width-limited in C** (32 or 64 bits): n > 64 subsets do not fit in one word; Python has no such limit but big-int operations cost O(words).
- **XOR swap aliasing:** never when both names refer to the same object.

## Practice

- LeetCode 136 Single Number, 137 Single Number II, 260 Single Number III, 268 Missing Number.
- LeetCode 191 Number of 1 Bits, 338 Counting Bits, 190 Reverse Bits.
- LeetCode 231 Power of Two, 342 Power of Four.
- LeetCode 78 Subsets, 1863 Sum of All Subset XOR Totals, 89 Gray Code.
- LeetCode 371 Sum of Two Integers (add without `+`), 29 Divide Two Integers.

## Sources

- Python docs, built-in types (int bitwise operations, `bit_count`): https://docs.python.org/3/library/stdtypes.html
- Python docs, operator precedence: https://docs.python.org/3/reference/expressions.html
- cp-algorithms, bit manipulation: https://cp-algorithms.com/algebra/bit-manipulation.html
- cp-algorithms, all submasks: https://cp-algorithms.com/algebra/all-submasks.html
- cp-algorithms, Gray code: https://cp-algorithms.com/algebra/gray-code.html
- cp-algorithms, Fenwick tree: https://cp-algorithms.com/data_structures/fenwick.html
- Wikipedia, Hamming weight: https://en.wikipedia.org/wiki/Hamming_weight
- LeetCode problem editorials for 136, 137, 191, 231, 260, 268, 338.

## Related

- GCD and LCM (topic 61), Modular arithmetic (topic 62): fast exponentiation is repeated squaring, which reads the exponent's bits.
- Prime sieve: bitsets compress the sieve's marks.
