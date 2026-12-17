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
