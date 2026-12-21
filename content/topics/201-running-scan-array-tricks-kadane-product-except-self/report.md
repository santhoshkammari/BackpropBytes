# 201 — Running-scan array tricks (Kadane, product except self)

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **running-scan** trick is a technique where you scan an array *once* (or twice) while maintaining a small running state — a single value or a couple of values — and that running state is enough to produce the answer. The two canonical tricks are **Kadane's algorithm** (maximum sum subarray) and **product of array except self**. Both turn an O(n²) (or worse) brute force into an O(n) scan, and both are instances of the broader **two-pointers / running-scan** family.

## Kadane: one running state, one scan

The **maximum sum subarray problem** finds a contiguous subarray with the largest sum. Kadane's algorithm solves it in **O(n) time and O(1) space** (the two running variables plus the array itself).

The core idea is the *loop invariant*: as you scan left to right, one variable `current_sum` holds **the maximum subarray sum that ends at the current position**, and a second variable `best_sum` holds **the maximum subarray sum seen anywhere so far**. In step *t*, `current_sum` is updated as:

```python
current_sum = max(x, current_sum + x)   # either start a new subarray at x, or extend the previous one
best_sum    = max(best_sum, current_sum) # keep the global best
```

That `max(x, current_sum + x)` line is the entire trick: the best subarray *ending at x* is either the subarray *ending at x−1* extended by x, or the singleton subarray `[x]`. You're "resetting" the running sum whenever carrying the previous sum would hurt. `best_sum` just tracks the largest `current_sum` ever seen.

The full code (Python, non-empty subarray required):
```python
def max_subarray(numbers):
    best_sum = float('-inf')
    current_sum = 0
    for x in numbers:
        current_sum = max(x, current_sum + x)
        best_sum = max(best_sum, current_sum)
    return best_sum
```

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Kadane on -2, 1, -3, 4, -1, 2, 1, -5, 4. current_sum per step: -2, 1, -2, 4, 3, 5, 6, 1, 5. best_sum ends at 6, from the run 4, -1, 2, 1. The sum resets at 1 and at 4."><title>Kadane on -2, 1, -3, 4, -1, 2, 1, -5, 4. current_sum per step: -2, 1, -2, 4, 3, 5, 6, 1, 5. best_sum ends at 6, from the run 4, -1, 2, 1. The sum resets at 1 and at 4.</title><desc>current_sum drops to x itself when the old sum is negative; best_sum keeps the highest bar, 6.</desc>
<text x="20" y="54">x</text>
<rect class="bx" x="74" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="96" y="54" text-anchor="middle">−2</text>
<rect class="bx" x="118" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="140" y="54" text-anchor="middle">1</text>
<text class="s ac" x="140" y="26" text-anchor="middle">reset</text>
<rect class="bx" x="162" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="184" y="54" text-anchor="middle">−3</text>
<rect class="bxo" x="206" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="228" y="54" text-anchor="middle">4</text>
<text class="s ac" x="228" y="26" text-anchor="middle">reset</text>
<rect class="bxo" x="250" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="272" y="54" text-anchor="middle">−1</text>
<rect class="bxo" x="294" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="316" y="54" text-anchor="middle">2</text>
<rect class="bxo" x="338" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="360" y="54" text-anchor="middle">1</text>
<rect class="bx" x="382" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="404" y="54" text-anchor="middle">−5</text>
<rect class="bx" x="426" y="34" width="44" height="30" rx="0"/>
<text class="mono" x="448" y="54" text-anchor="middle">4</text>
<path class="lo" d="M208,68 v6 H380 v-6"/>
<text class="s ok" x="294" y="90" text-anchor="middle">best run, sum 6</text>
<line class="gr" x1="70" y1="180" x2="470" y2="180"/>
<text class="s" x="20" y="185">cur</text>
<text class="s m" x="62" y="185" text-anchor="end">0</text>
<rect class="bxw" x="84" y="180" width="24" height="24" rx="0"/>
<text class="s wa" x="96" y="218" text-anchor="middle">−2</text>
<rect class="bxa" x="128" y="168" width="24" height="12" rx="0"/>
<text class="s ac" x="140" y="163" text-anchor="middle">1</text>
<rect class="bxw" x="172" y="180" width="24" height="24" rx="0"/>
<text class="s wa" x="184" y="218" text-anchor="middle">−2</text>
<rect class="bxa" x="216" y="132" width="24" height="48" rx="0"/>
<text class="s ac" x="228" y="127" text-anchor="middle">4</text>
<rect class="bxa" x="260" y="144" width="24" height="36" rx="0"/>
<text class="s ac" x="272" y="139" text-anchor="middle">3</text>
<rect class="bxa" x="304" y="120" width="24" height="60" rx="0"/>
<text class="s ac" x="316" y="115" text-anchor="middle">5</text>
<rect class="bxa" x="348" y="108" width="24" height="72" rx="0"/>
<text class="s ac" x="360" y="103" text-anchor="middle">6</text>
<rect class="bxa" x="392" y="168" width="24" height="12" rx="0"/>
<text class="s ac" x="404" y="163" text-anchor="middle">1</text>
<rect class="bxa" x="436" y="120" width="24" height="60" rx="0"/>
<text class="s ac" x="448" y="115" text-anchor="middle">5</text>
<text class="s" x="20" y="252">best</text>
<text class="mono" x="96" y="252" text-anchor="middle">−2</text>
<text class="mono" x="140" y="252" text-anchor="middle">1</text>
<text class="mono" x="184" y="252" text-anchor="middle">1</text>
<text class="mono" x="228" y="252" text-anchor="middle">4</text>
<text class="mono" x="272" y="252" text-anchor="middle">4</text>
<text class="mono" x="316" y="252" text-anchor="middle">5</text>
<text class="mono" x="360" y="252" text-anchor="middle">6</text>
<text class="mono" x="404" y="252" text-anchor="middle">6</text>
<rect class="bxo" x="430" y="236" width="36" height="24" rx="3"/>
<text class="mono ok" x="448" y="252" text-anchor="middle">6</text>
</svg>
<figcaption>current_sum drops to x itself when the old sum is negative; best_sum keeps the highest bar, 6.</figcaption>
</figure>

Edge cases: if there are no positive elements, the answer is the largest (least-negative) element; an empty input should raise an exception. There's a second, original variant that **allows the empty subarray**: initialize `best_sum = 0` (the empty subarray's sum) and change the update to `current_sum = max(0, current_sum + x)`.

This is a *trivial* example of dynamic programming: the optimal substructure is "the best subarray ending at position t is a simple function of the best subarray ending at position t−1," and the overlapping-subproblem property is what lets the scan work. It was proposed by Ulf Grenander (1977) as a model for image-pattern detection; Grenander got O(n²) via prefix sums, Michael Shamos improved to O(n log n) via divide-and-conquer, and Jay Kadane — who heard about it at a CMU seminar — "designed within a minute an O(n)-time algorithm, which is as fast as possible." David Gries independently got the same O(n) in 1982 (via Dijkstra's standard strategy), and Richard Bird derived it in 1989 by pure algebra on the brute-force formula. Applications: genomic sequence analysis (find the highest-scoring segment of a scored sequence), computer vision (find bright regions after threshold subtraction), and the 2-D max-subarray (O(n³), using Kadane as a subroutine).

## Product of array except self: two running products, two passes

**Product of array except self** asks: for each index `i`, return the product of *all* elements except `nums[i]` — with no division and O(n) time. The key decomposition: the answer for index `i` is the **product of everything to its left** times **the product of everything to its right**. A single scan can compute the left-products (a running product that accumulates forward), and a second scan computes the right-products (a running product that accumulates backward). Multiply them per index.

```python
def product_except_self(nums):
    n = len(nums)
    ans = [1] * n
    left = 1
    for i in range(n):           # left-to-right: ans[i] = product of nums[0..i-1]
        ans[i] = left
        left *= nums[i]
    right = 1
    for i in range(n - 1, -1, -1):  # right-to-left: ans[i] *= product of nums[i+1..n-1]
        ans[i] *= right
        right *= nums[i]
    return ans
```

<figure class="dg">
<svg viewBox="0 0 440 304" role="img" aria-label="Product except self on 1, 2, 3, 4. Left products 1, 1, 2, 6. Right products 24, 12, 4, 1. Answers 24, 12, 8, 6."><title>Product except self on 1, 2, 3, 4. Left products 1, 1, 2, 6. Right products 24, 12, 4, 1. Answers 24, 12, 8, 6.</title><desc>Pass 1 fills the product of everything to the left; pass 2 multiplies in everything to the right.</desc>
<defs><marker id="d200bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="20" y="57">nums</text>
<rect class="bx" x="100" y="36" width="70" height="32" rx="0"/>
<text class="mono" x="135" y="57" text-anchor="middle">1</text>
<rect class="bx" x="170" y="36" width="70" height="32" rx="0"/>
<text class="mono" x="205" y="57" text-anchor="middle">2</text>
<rect class="bx" x="240" y="36" width="70" height="32" rx="0"/>
<text class="mono" x="275" y="57" text-anchor="middle">3</text>
<rect class="bx" x="310" y="36" width="70" height="32" rx="0"/>
<text class="mono" x="345" y="57" text-anchor="middle">4</text>
<text x="20" y="121">left</text>
<rect class="bxa" x="100" y="100" width="70" height="32" rx="0"/>
<text class="mono" x="135" y="121" text-anchor="middle">1</text>
<rect class="bxa" x="170" y="100" width="70" height="32" rx="0"/>
<text class="mono" x="205" y="121" text-anchor="middle">1</text>
<rect class="bxa" x="240" y="100" width="70" height="32" rx="0"/>
<text class="mono" x="275" y="121" text-anchor="middle">2</text>
<rect class="bxa" x="310" y="100" width="70" height="32" rx="0"/>
<text class="mono" x="345" y="121" text-anchor="middle">6</text>
<text x="20" y="185">right</text>
<rect class="bxa" x="100" y="164" width="70" height="32" rx="0"/>
<text class="mono" x="135" y="185" text-anchor="middle">24</text>
<rect class="bxa" x="170" y="164" width="70" height="32" rx="0"/>
<text class="mono" x="205" y="185" text-anchor="middle">12</text>
<rect class="bxa" x="240" y="164" width="70" height="32" rx="0"/>
<text class="mono" x="275" y="185" text-anchor="middle">4</text>
<rect class="bxa" x="310" y="164" width="70" height="32" rx="0"/>
<text class="mono" x="345" y="185" text-anchor="middle">1</text>
<path class="la" d="M100,90 H376" marker-end="url(#d200bm)"/>
<text class="s ac" x="384" y="94">pass 1</text>
<path class="la" d="M380,154 H104" marker-end="url(#d200bm)"/>
<text class="s ac" x="384" y="158">pass 2</text>
<text x="20" y="253">answer</text>
<rect class="bxo" x="100" y="226" width="70" height="44" rx="0"/>
<text class="s m" x="135" y="242" text-anchor="middle">1×24</text>
<text class="mono ok" x="135" y="262" text-anchor="middle">24</text>
<rect class="bxo" x="170" y="226" width="70" height="44" rx="0"/>
<text class="s m" x="205" y="242" text-anchor="middle">1×12</text>
<text class="mono ok" x="205" y="262" text-anchor="middle">12</text>
<rect class="bxo" x="240" y="226" width="70" height="44" rx="0"/>
<text class="s m" x="275" y="242" text-anchor="middle">2×4</text>
<text class="mono ok" x="275" y="262" text-anchor="middle">8</text>
<rect class="bxo" x="310" y="226" width="70" height="44" rx="0"/>
<text class="s m" x="345" y="242" text-anchor="middle">6×1</text>
<text class="mono ok" x="345" y="262" text-anchor="middle">6</text>
<rect class="ln dash" x="242" y="28" width="56" height="248" rx="6"/>
<text class="s m" x="20" y="296">i = 2: before it 1×2 = 2, after it 4, so 2×4 = 8</text>
</svg>
<figcaption>Pass 1 fills the product of everything to the left; pass 2 multiplies in everything to the right.</figcaption>
</figure>

Two running variables (`left`, `right`) carry the two running products; each index ends up holding left-product × right-product = the product of everything except itself. O(n) time, O(n) space (the answer array; O(1) extra if you can write into an existing array). This is the same *running-scan* pattern as Kadane, but with two independent running states and two passes (because the "product except self" for index i depends on elements both before and after it, which a single left-to-right scan can't see).

## The umbrella: two-pointers / running-scan

Both tricks are instances of a general pattern. The **two-pointers technique** maintains one or two moving indices (or, equivalently, a running state) and advances them in one pass, replacing a naive O(n²) nested loop with a single O(n) scan. The canonical sorted two-sum:
```cpp
left = 0, right = n-1;
while (left < right) {
    s = arr[left] + arr[right];
    if (s == k) { /* found */ }
    else if (s < k) left++;   // need a bigger sum -> move the smaller pointer right
    else right--;             // need a smaller sum -> move the larger pointer left
}
```

<figure class="dg">
<svg viewBox="0 0 440 320" role="img" aria-label="Sorted two-sum on 1, 3, 4, 6, 8, 11 with k = 10. Sums 12, 9, 11, 9, then 10 found at 4 and 6."><title>Sorted two-sum on 1, 3, 4, 6, 8, 11 with k = 10. Sums 12, 9, 11, 9, then 10 found at 4 and 6.</title><desc>Each step moves one pointer inward, so the pair is found in one pass with no nested loop.</desc>
<text class="h" x="20" y="22">arr = [1, 3, 4, 6, 8, 11], k = 10</text>
<rect class="bxa" x="20" y="40" width="40" height="28" rx="0"/>
<text class="mono" x="40" y="59" text-anchor="middle">1</text>
<rect class="bx" x="60" y="40" width="40" height="28" rx="0"/>
<text class="mono" x="80" y="59" text-anchor="middle">3</text>
<rect class="bx" x="100" y="40" width="40" height="28" rx="0"/>
<text class="mono" x="120" y="59" text-anchor="middle">4</text>
<rect class="bx" x="140" y="40" width="40" height="28" rx="0"/>
<text class="mono" x="160" y="59" text-anchor="middle">6</text>
<rect class="bx" x="180" y="40" width="40" height="28" rx="0"/>
<text class="mono" x="200" y="59" text-anchor="middle">8</text>
<rect class="bxa" x="220" y="40" width="40" height="28" rx="0"/>
<text class="mono" x="240" y="59" text-anchor="middle">11</text>
<text class="s ac" x="40" y="82" text-anchor="middle">L</text>
<text class="s ac" x="240" y="82" text-anchor="middle">R</text>
<text class="s" x="280" y="59">12 &gt; 10: right−−</text>
<rect class="bxa" x="20" y="96" width="40" height="28" rx="0"/>
<text class="mono" x="40" y="115" text-anchor="middle">1</text>
<rect class="bx" x="60" y="96" width="40" height="28" rx="0"/>
<text class="mono" x="80" y="115" text-anchor="middle">3</text>
<rect class="bx" x="100" y="96" width="40" height="28" rx="0"/>
<text class="mono" x="120" y="115" text-anchor="middle">4</text>
<rect class="bx" x="140" y="96" width="40" height="28" rx="0"/>
<text class="mono" x="160" y="115" text-anchor="middle">6</text>
<rect class="bxa" x="180" y="96" width="40" height="28" rx="0"/>
<text class="mono" x="200" y="115" text-anchor="middle">8</text>
<rect class="bx" x="220" y="96" width="40" height="28" rx="0"/>
<text class="mono" x="240" y="115" text-anchor="middle">11</text>
<text class="s ac" x="40" y="138" text-anchor="middle">L</text>
<text class="s ac" x="200" y="138" text-anchor="middle">R</text>
<text class="s" x="280" y="115">9 &lt; 10: left++</text>
<rect class="bx" x="20" y="152" width="40" height="28" rx="0"/>
<text class="mono" x="40" y="171" text-anchor="middle">1</text>
<rect class="bxa" x="60" y="152" width="40" height="28" rx="0"/>
<text class="mono" x="80" y="171" text-anchor="middle">3</text>
<rect class="bx" x="100" y="152" width="40" height="28" rx="0"/>
<text class="mono" x="120" y="171" text-anchor="middle">4</text>
<rect class="bx" x="140" y="152" width="40" height="28" rx="0"/>
<text class="mono" x="160" y="171" text-anchor="middle">6</text>
<rect class="bxa" x="180" y="152" width="40" height="28" rx="0"/>
<text class="mono" x="200" y="171" text-anchor="middle">8</text>
<rect class="bx" x="220" y="152" width="40" height="28" rx="0"/>
<text class="mono" x="240" y="171" text-anchor="middle">11</text>
<text class="s ac" x="80" y="194" text-anchor="middle">L</text>
<text class="s ac" x="200" y="194" text-anchor="middle">R</text>
<text class="s" x="280" y="171">11 &gt; 10: right−−</text>
<rect class="bx" x="20" y="208" width="40" height="28" rx="0"/>
<text class="mono" x="40" y="227" text-anchor="middle">1</text>
<rect class="bxa" x="60" y="208" width="40" height="28" rx="0"/>
<text class="mono" x="80" y="227" text-anchor="middle">3</text>
<rect class="bx" x="100" y="208" width="40" height="28" rx="0"/>
<text class="mono" x="120" y="227" text-anchor="middle">4</text>
<rect class="bxa" x="140" y="208" width="40" height="28" rx="0"/>
<text class="mono" x="160" y="227" text-anchor="middle">6</text>
<rect class="bx" x="180" y="208" width="40" height="28" rx="0"/>
<text class="mono" x="200" y="227" text-anchor="middle">8</text>
<rect class="bx" x="220" y="208" width="40" height="28" rx="0"/>
<text class="mono" x="240" y="227" text-anchor="middle">11</text>
<text class="s ac" x="80" y="250" text-anchor="middle">L</text>
<text class="s ac" x="160" y="250" text-anchor="middle">R</text>
<text class="s" x="280" y="227">9 &lt; 10: left++</text>
<rect class="bx" x="20" y="264" width="40" height="28" rx="0"/>
<text class="mono" x="40" y="283" text-anchor="middle">1</text>
<rect class="bx" x="60" y="264" width="40" height="28" rx="0"/>
<text class="mono" x="80" y="283" text-anchor="middle">3</text>
<rect class="bxo" x="100" y="264" width="40" height="28" rx="0"/>
<text class="mono" x="120" y="283" text-anchor="middle">4</text>
<rect class="bxo" x="140" y="264" width="40" height="28" rx="0"/>
<text class="mono" x="160" y="283" text-anchor="middle">6</text>
<rect class="bx" x="180" y="264" width="40" height="28" rx="0"/>
<text class="mono" x="200" y="283" text-anchor="middle">8</text>
<rect class="bx" x="220" y="264" width="40" height="28" rx="0"/>
<text class="mono" x="240" y="283" text-anchor="middle">11</text>
<text class="s ac" x="120" y="306" text-anchor="middle">L</text>
<text class="s ac" x="160" y="306" text-anchor="middle">R</text>
<text class="s ok" x="280" y="283">10 = 10: found</text>
</svg>
<figcaption>Each step moves one pointer inward, so the pair is found in one pass with no nested loop.</figcaption>
</figure>

The recognition heuristic: "**If you see nested loops checking subarray sums or pairs, always think: Can this be solved with two pointers?**" The running-scan family then grows: two-pointers → sliding windows (two pointers + a frequency counter, for "at most K changes" string problems) → combined with binary search or DP for harder problems. Kadane is the *one-index, one-running-sum* member; product-except-self is the *two-pass, two-running-product* member; both are the running-scan idea in different guises.

## The single fact

**A running-scan trick scans an array once (or twice) while maintaining a small running state: Kadane keeps `current_sum` (best subarray ending here) and `best_sum` (best so far), updating `current_sum = max(x, current_sum + x)`, for O(n)/O(1) max-subarray; product-except-self uses two running products (`left`, `right`) in two passes to give each index the product of all other elements in O(n) without division. Both are instances of the two-pointers / running-scan pattern: maintain one or two moving indices (or running state) so a naive O(n²) pair/subarray loop becomes a single O(n) scan — the tell is "nested loops over pairs or subarrays → try two pointers."**

## What is still missing

- A worked step-through of Kadane on a specific array (e.g., [−2, 1, −3, 4, −1, 2, 1, −5, 4]) showing `current_sum`/`best_sum` at each step — the Wikipedia article includes a visualization; the lab exercise is to reproduce it. (Lab work.)
- The "why the two-pointer invariant holds" proof for the sorted two-sum (why moving the smaller pointer right never misses the pair) — a small invariant argument, lab work.
- The extension of product-except-self to the *division-allowed* case (one pass with the total product and division) and why it fails on zeros — a natural follow-up (lab work).
- The next item: 202 "Matrix traversal patterns".

## Next targets

- Item 202: "Matrix traversal patterns"
