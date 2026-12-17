# 227 — Fixed-size sliding window

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Sliding Window > Fixed-size sliding window
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Fixed-size sliding window** is the sliding-window pattern where **the window size stays constant** and we slide it across an array or string one element at a time, **reusing the previous window's computation** instead of recomputing from scratch. "The sliding window technique is an algorithmic paradigm that involves maintaining a subset of elements (the 'window') that slides through an array or string ... The primary advantage of this technique is its ability to reduce the time complexity of algorithms from **O(n²) to O(n)** in many cases." (AlgoCademy: https://algocademy.com/blog/mastering-sliding-window-techniques.) A fixed-size window "remains constant throughout the iteration" and is "typically used when you're dealing with subarrays or substrings of a fixed length." (AlgoCademy.) This is the *first* half of the sliding-window lane (the next item is variable-size); the classic problem is **Maximum Sum of Subarray of Size K**.

## The single core idea

The whole item is one observation: **a window and the next window share `k - 1` of their `k` elements**, so to update the window's aggregate (sum, min, max, count) you only need to **remove the element leaving** and **add the element entering**. "Instead of re-computing everything from scratch for each window, you **reuse** information from the previous step to keep your solution efficient." (eXpl0it_32: https://expl0it32.medium.com/mastering-the-sliding-window-technique-fixed-size-explained-with-python-6c8d25f43e85.) For a sum: `current_sum += nums[entering] - nums[leaving]`. "Instead of summing k elements for each window (which would be O(n·k)), we do constant work per window, giving us O(n) time complexity." (Hello Interview: https://www.hellointerview.com/learn/code/sliding-window/maximum-sum-of-subarrays-of-size-k.)

## When to use it

"Use sliding window when: * You're asked to find something about **subarrays of fixed size** (like max/min/sum). * You're working with contiguous data. * You need better than O(n²) brute-force time." (eXpl0it_32.) And, from the family's key characteristics: the data is "ordered and iterable, like an array or string"; you "find or calculate something among all the contiguous subarrays or subsections of a specific size"; and the problem "can be solved by expanding or shrinking a 'window' of elements." (AlgoCademy.)

## Brute force vs. sliding window

**Brute force** recomputes the whole window each time — O(n·k):
```
def max_sum_brute(nums, k):
    n = len(nums)
    max_sum = float('-inf')
    for i in range(n - k + 1):
        current_sum = sum(nums[i:i+k])
        max_sum = max(max_sum, current_sum)
    return max_sum
```
"Time Complexity: **O(n × k)**. You recalculate the sum every time — wasteful!" (eXpl0it_32.)

**Sliding window** seeds the first window and slides, O(n)/O(1):
```
def max_sum_sliding_window(nums, k):
    n = len(nums)
    max_sum = current_sum = sum(nums[:k])
    for i in range(k, n):
        current_sum += nums[i] - nums[i - k]      # +entering, -leaving
        max_sum = max(max_sum, current_sum)
    return max_sum
```
"It allows us to reduce time complexity **from O(n×k) to O(n)** in many cases by **avoiding redundant work**." (eXpl0it_32.) Same in four languages (Python, JavaScript, Java) with the `left`/`right` pointer form (devgenius: https://blog.devgenius.io/window-sliding-technique-find-the-maximum-sum-subarray-of-a-fixed-size-k-4d153b640562):
```
left = 0; right = 0; current_sum = 0
for i in range(k): current_sum += arr[i]          # seed the window
while right < n:
    max_sum = max(max_sum, current_sum)
    current_sum = current_sum - arr[left] + arr[right]
    left += 1; right += 1
```

## The general template (and the start/end formulation)

The family's template is an **expand-then-contract** loop (AlgoCademy: https://algocademy.com/blog/mastering-sliding-window-techniques):
```
def sliding_window(arr):
    left = 0
    window_sum = 0
    result = 0
    for right in range(len(arr)):
        window_sum += arr[right]            # expand
        while condition:                    # contract
            window_sum -= arr[left]
            left += 1
        result = max(result, right - left + 1)
    return result
```
Hello Interview writes the fixed-k case in the **`start`/`end` formulation** — the most general shape of the template (iterate `end`; once `end - start + 1 == k`, record, then *always* evict and advance `start`). Note the seed `float('-inf')`, which is correct because the constraints allow negatives (`-10,000 <= nums[i]`):
```
def max_subarray_sum(nums, k):
    max_sum = float('-inf')
    state = 0
    start = 0
    for end in range(len(nums)):
        state += nums[end]
        if end - start + 1 == k:
            max_sum = max(max_sum, state)
        state -= nums[start]
        start += 1
    return max_sum
```
Constraints (Hello Interview): `1 <= nums.length <= 100,000`, `-10,000 <= nums[i] <= 10,000`, `1 <= k <= nums.length`. The `-inf` seed (not `0`) is the one detail that breaks under negatives — `0` would be wrong for an all-negative array.

## A worked example

AlgoCademy: `arr = [1, 4, 2, 10, 23, 3, 1, 0, 20]`, `k = 4` → output **39**. Trace: seed window `[1,4,2,10]` = 17. Slide: `+23 - 1 = 39` (window `[4,2,10,23]`) → max 39. `+3 - 4 = 38` (`[2,10,23,3]`) → max stays 39. `+1 - 2 = 37` (`[10,23,3,1]`). `+0 - 10 = 27` (`[23,3,1,0]`). `+20 - 23 = 24` (`[3,1,0,20]`). Max = **39**. (The trace follows from the two sources' array + the algorithm.) devgenius uses a second example, `arr = [1, 4, 2, 10, 2, 3, 1, 0, 20]`, `k = 4` (Java) — same shape.

## Fixed vs. variable (where this item sits)

"1. **Fixed-Size Window**: the size of the window remains constant ... subarrays or substrings of a fixed length. 2. **Variable-Size Window**: the size of the window can grow or shrink based on certain conditions." (AlgoCademy.) Fixed-size is the *simpler, first* case — the size is given (`k`), so you slide uniformly with a simple loop (no `while condition` contraction). Variable-size (the next item) keeps the size dynamic, which is where the template's `while condition` contraction lives.

## Pitfalls (AlgoCademy, five)

1. **Off-by-one errors** — window boundaries when updating indices.
2. **Forgetting to reset** — when contracting, properly reset/update all relevant variables.
3. **Inefficient window updates** — don't recompute the whole window sum/state each iteration; update incrementally.
4. **Overlooking variable-size windows** — don't assume fixed; adjust for variable size.
5. **Ignoring time complexity** — confirm the implementation stays O(n).
Plus the negative-seed detail (Hello Interview): seed the max to `-inf`, not `0`, because values can be negative.

## Complexity

**Time O(n), Space O(1).** "We only iterate through the array once" (devgenius: https://blog.devgenius.io/window-sliding-technique-find-the-maximum-sum-subarray-of-a-fixed-size-k-4d153b640562.). "From O(n×k) to O(n)" (eXpl0it_32). Space O(1) — only a running sum and a running max (eXpl0it_32: "Space Complexity: O(1)").

## Real-world applications (AlgoCademy)

Network protocols (sliding window for flow control); data analysis (time series, moving averages, rolling statistics); image processing (convolution, feature detection); financial analysis (moving averages, technical indicators); NLP (n-gram analysis, text segmentation). (https://algocademy.com/blog/mastering-sliding-window-techniques)

## Relationship to the lane

This is the *opener* of the Sliding Window lane. The prior items (220–226) were the **Two Pointers** half of the "Linear Patterns" umbrella (220–223 opposite-ends/converging on sorted/linear arrays; 224–226 fast/slow Floyd on linked lists). Sliding window is the *third* linear pattern, and fixed-size is its simplest form — a uniform slide where the window size is given, so the update is a constant-time "add entering / subtract leaving." The next item (228) is the **variable-size** sliding window, where the window grows/shrinks to meet a condition — the same template with the `while condition` contraction.

## The single fact

**A fixed-size sliding window slides a constant-size window across a contiguous array/string one element at a time, and because adjacent windows share all but the entering and leaving elements, any window aggregate (sum, min, max) updates in O(1) — `add entering, subtract leaving` — turning an O(n·k) recompute into a single O(n) pass with O(1) space.** The classic problem is Maximum Sum of Subarray of Size K: seed the first window, then slide `n-k` times, tracking the running max. The seed must handle negatives (`-inf`, not `0`). The template is expand (`+= entering`) then contract (`-= leaving`, advance the left pointer) — fixed-size slides uniformly (size given), variable-size (the next item) grows/shrinks on a condition. The five pitfalls are off-by-one boundaries, forgetting to reset, inefficient full-window recomputation, overlooking variable size, and losing the O(n) complexity. It is the fixed-size half of the sliding-window family and the on-ramp into variable-size windows.

## What is still missing
- A **per-window numeric table** for the maximum-sum trace (the 5-window sum list is derived above; a full step table is a lab exercise). (Lab work.)
- **Fixed-size non-sum aggregates** (max/min/first-negative in every window, LeetCode 239 Sliding Window Maximum) — named in eXpl0it_32's "What Next" but not solved here. (Next lane.)
- The next item: 228 onward (variable-size sliding window).

## Next targets
- Item 228 onward (continue the Sliding Window lane — variable-size).
