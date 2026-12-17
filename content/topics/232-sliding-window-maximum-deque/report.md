# 232 — Sliding window maximum with deque

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Sliding window
**Status:** done
**Started:** 2026-10-30
**Method:** Search → deep-read sources → source notes → report

## What the problem asks

Given an integer array `nums` and window width `k`, return the maximum value in each contiguous window, from left to right. Example: `nums=[1,3,-1,-3,5,3,6,7]`, `k=3` → `[3,3,5,5,6,7]` (AlgoMap: https://algomap.io/question-bank/sliding-window-maximum). A window is ready when its right endpoint `i` satisfies `i >= k-1` (NeetCode: https://neetcode.io/solutions/sliding-window-maximum).

## Baseline: scan each window

For each of `n-k+1` windows, scan its `k` elements and keep the maximum. This costs O(nk) time because adjacent windows rescan most of the same values (NeetCode: https://neetcode.io/solutions/sliding-window-maximum; AlgoMap: https://algomap.io/question-bank/sliding-window-maximum). The fix is to keep only candidates that could still become a maximum.

## Optimal method: monotonic deque of indices

Keep indices in a deque. Their values are in **decreasing order** from front to back. The front index names the current maximum. The deque stores indices rather than just values so the algorithm can tell exactly when a value leaves the window (NeetCode: https://neetcode.io/solutions/sliding-window-maximum; AlgoMap: https://algomap.io/question-bank/sliding-window-maximum).

For each right index `i`:

1. **Expire old indices:** pop from the front while `dq[0] < i-k+1`. Those indices are left of the current window (AlgoMap: https://algomap.io/question-bank/sliding-window-maximum).
2. **Remove dominated candidates:** while `dq` is non-empty and `nums[dq[-1]] < nums[i]`, pop from the back. The new value is larger and expires later, so the removed value cannot be the maximum in any future window that still contains the new value (AlgoMap: https://algomap.io/question-bank/sliding-window-maximum).
3. **Append `i`** to the back. Decreasing order now holds again (NeetCode: https://neetcode.io/solutions/sliding-window-maximum).
4. **Emit after the first full window:** if `i >= k-1`, append `nums[dq[0]]` (NeetCode: https://neetcode.io/solutions/sliding-window-maximum; AlgoMap: https://algomap.io/question-bank/sliding-window-maximum).

```python
from collections import deque

def max_sliding_window(nums: list[int], k: int) -> list[int]:
    result = []
    dq = deque()  # indices; values decrease from front to back
    for i, value in enumerate(nums):
        while dq and dq[0] < i - k + 1:
            dq.popleft()
        while dq and nums[dq[-1]] < value:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            result.append(nums[dq[0]])
    return result
```
This is the same index-based structure as AlgoMap’s Python implementation (https://algomap.io/question-bank/sliding-window-maximum). NeetCode’s version tracks `left` explicitly and expires the front when `left > q[0]` (https://neetcode.io/solutions/sliding-window-maximum).

## Why the deque is correct

The deque maintains two facts:

- **Front is the maximum candidate.** Values decrease toward the back, so the front has the largest value among surviving candidates (NeetCode: https://neetcode.io/solutions/sliding-window-maximum).
- **Every removed back index is dominated.** When a newer value is larger, the older smaller value expires earlier and cannot beat the newer value in a future window containing both. AlgoMap states that such smaller values “can never be maximum in this or any future window that includes” the new value (https://algomap.io/question-bank/sliding-window-maximum).

An index leaves once: it is appended once, then either popped from the back when dominated or popped from the front when expired. Thus all deque operations together cost O(n), not O(n) per window (AlgoMap: https://algomap.io/question-bank/sliding-window-maximum; NeetCode: https://neetcode.io/solutions/sliding-window-maximum).

## Worked trace

For `nums=[1,3,-1,-3,5,3,6,7]`, `k=3`, AlgoMap traces the deque (https://algomap.io/question-bank/sliding-window-maximum):

| Window | Deque indices after updates | Values | Maximum |
|---|---:|---:|---:|
| `[1,3,-1]` | `[1,2]` | `[3,-1]` | 3 |
| `[3,-1,-3]` | `[1,2,3]` | `[3,-1,-3]` | 3 |
| `[-1,-3,5]` | `[4]` | `[5]` | 5 |
| `[-3,5,3]` | `[4,5]` | `[5,3]` | 5 |
| `[5,3,6]` | `[6]` | `[6]` | 6 |
| `[3,6,7]` | `[7]` | `[7]` | 7 |

The output is `[3,3,5,5,6,7]` (AlgoMap: https://algomap.io/question-bank/sliding-window-maximum).

## Duplicates and ties

For an **index deque**, popping while `< current` retains equal-valued indices. Popping while `<= current` instead discards the older equal index; the newer equal value expires later, so it can safely replace the old one (NeetCode: https://neetcode.io/solutions/sliding-window-maximum). Either policy works if applied consistently.

For a **value-only deque**, duplicates need more care. NeetCode says to remove only strictly smaller values, then remove an outgoing front value only when it equals the departing array value; otherwise a duplicate still inside the window could be lost (https://neetcode.io/solutions/sliding-window-maximum). Storing indices avoids this ambiguity.

## Complexity and alternatives

The deque method takes **O(n)** time and **O(k)** auxiliary space because indices outside the current window are expired; the result has `n-k+1` values (AlgoMap: https://algomap.io/question-bank/sliding-window-maximum). NeetCode reports O(n) space for its full output-plus-deque implementation (https://neetcode.io/solutions/sliding-window-maximum).

The fetched AlgoMonster page for this problem teaches a **max-heap**, not a deque: it stores `(-value, index)`, lazily removes expired roots (`index <= i-k`), and reports O(n log n) time because the heap may retain stale entries below its root (https://algo.monster/liteproblems/239). This is a useful contrast, not the optimal solution for this topic. NeetCode also lists brute force, segment tree, heap, and dynamic programming before its deque approach (https://neetcode.io/solutions/sliding-window-maximum).

## Pitfalls

- **Wrong expiry boundary:** current window starts at `i-k+1`; expire when `dq[0] < i-k+1`. Emit the first answer only at `i >= k-1` (AlgoMap: https://algomap.io/question-bank/sliding-window-maximum; NeetCode: https://neetcode.io/solutions/sliding-window-maximum).
- **Wrong output size:** there are `n-k+1` windows, not `n` or `n-k` (NeetCode: https://neetcode.io/solutions/sliding-window-maximum).
- **Deque is not monotonic:** failing to remove smaller values from the back can leave a non-maximum at the front (NeetCode: https://neetcode.io/solutions/sliding-window-maximum).
- **Duplicates in a value-only deque:** without indices or counts, removing one copy can accidentally remove a value that still occurs in the window (NeetCode: https://neetcode.io/solutions/sliding-window-maximum).

## Relationship to the lane

Items 227–231 use sliding windows with sums, constraints, or character counts. Item 232 keeps the window size fixed but adds a **monotonic deque** so each step can return a maximum in O(1) amortized time; it is the lane’s deque-based range-maximum pattern (NeetCode: https://neetcode.io/solutions/sliding-window-maximum; AlgoMap: https://algomap.io/question-bank/sliding-window-maximum).
