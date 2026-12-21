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

<figure class="dg">
<svg viewBox="0 0 420 244" role="img" aria-label="Deque steps at i equal 4 with value 5 and k equal 3. Start: indexes 1, 2, 3 with values 3, -1, -3. Index 1 is left of the window start 2, so it is dropped from the front. Values -3 and -1 are smaller than 5, so they are dropped from the back. Index 4 is appended and the max is 5."><title>Deque steps at i equal 4 with value 5 and k equal 3. Start: indexes 1, 2, 3 with values 3, -1, -3. Index 1 is left of the window start 2, so it is dropped from the front. Values -3 and -1 are smaller than 5, so they are dropped from the back. Index 4 is appended and the max is 5.</title><desc>One update of the deque: old indexes leave the front, smaller values leave the back, then the new index joins and the front is the max.</desc>
<text class="h" x="20" y="22">i = 4: new value 5, k = 3</text>
<text class="s m" x="286" y="22">window 2..4</text>
<text class="s m" x="20" y="59">start</text>
<rect class="bx" x="110" y="36" width="56" height="36"/>
<text class="s m" x="138" y="50" text-anchor="middle">i=1</text>
<text class="mono" x="138" y="67" text-anchor="middle">3</text>
<rect class="bx" x="166" y="36" width="56" height="36"/>
<text class="s m" x="194" y="50" text-anchor="middle">i=2</text>
<text class="mono" x="194" y="67" text-anchor="middle">-1</text>
<rect class="bx" x="222" y="36" width="56" height="36"/>
<text class="s m" x="250" y="50" text-anchor="middle">i=3</text>
<text class="mono" x="250" y="67" text-anchor="middle">-3</text>
<text class="s" x="286" y="59">front is 3</text>
<text class="s m" x="20" y="111">expire</text>
<rect class="bx" x="110" y="88" width="56" height="36"/>
<text class="s m" x="138" y="102" text-anchor="middle">i=2</text>
<text class="mono" x="138" y="119" text-anchor="middle">-1</text>
<rect class="bx" x="166" y="88" width="56" height="36"/>
<text class="s m" x="194" y="102" text-anchor="middle">i=3</text>
<text class="mono" x="194" y="119" text-anchor="middle">-3</text>
<text class="s wa" x="286" y="111">1 &lt; 2: drop front</text>
<text class="s m" x="20" y="163">pop back</text>
<rect class="bx dash" x="110" y="140" width="56" height="36"/>
<text class="s m" x="138" y="163" text-anchor="middle">empty</text>
<text class="s wa" x="286" y="163">-3, -1 &lt; 5: drop</text>
<text class="s m" x="20" y="215">append</text>
<rect class="bxo" x="110" y="192" width="56" height="36"/>
<text class="s m" x="138" y="206" text-anchor="middle">i=4</text>
<text class="mono" x="138" y="223" text-anchor="middle">5</text>
<text class="s ok" x="286" y="215">max = 5</text>
</svg>
<figcaption>One update of the deque: old indexes leave the front, smaller values leave the back, then the new index joins and the front is the max.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 246" role="img" aria-label="For nums 1, 3, -1, -3, 5, 3, 6, 7 and k equal 3, each row is a window from i equal 2 to 7. Deque indexes are 1 2, then 1 2 3, then 4, then 4 5, then 6, then 7. The maxima are 3, 3, 5, 5, 6, 7."><title>For nums 1, 3, -1, -3, 5, 3, 6, 7 and k equal 3, each row is a window from i equal 2 to 7. Deque indexes are 1 2, then 1 2 3, then 4, then 4 5, then 6, then 7. The maxima are 3, 3, 5, 5, 6, 7.</title><desc>In each window only the highlighted candidates stay in the deque, and the front one gives the max: 3, 3, 5, 5, 6, 7.</desc>
<text class="s m" x="352" y="24" text-anchor="middle">deque</text>
<text class="s m" x="400" y="24" text-anchor="middle">max</text>
<text class="s m" x="66" y="24" text-anchor="middle">0</text>
<text class="s m" x="98" y="24" text-anchor="middle">1</text>
<text class="s m" x="130" y="24" text-anchor="middle">2</text>
<text class="s m" x="162" y="24" text-anchor="middle">3</text>
<text class="s m" x="194" y="24" text-anchor="middle">4</text>
<text class="s m" x="226" y="24" text-anchor="middle">5</text>
<text class="s m" x="258" y="24" text-anchor="middle">6</text>
<text class="s m" x="290" y="24" text-anchor="middle">7</text>
<text class="s m" x="14" y="51">i=2</text>
<rect class="bx" x="146" y="34" width="32" height="24"/>
<rect class="bx" x="178" y="34" width="32" height="24"/>
<rect class="bx" x="210" y="34" width="32" height="24"/>
<rect class="bx" x="242" y="34" width="32" height="24"/>
<rect class="bx" x="274" y="34" width="32" height="24"/>
<rect class="bxa" x="50" y="34" width="32" height="24"/>
<rect class="bxo" x="82" y="34" width="32" height="24"/>
<rect class="bxo" x="114" y="34" width="32" height="24"/>
<text class="mono s" x="66.0" y="50.0" text-anchor="middle">1</text>
<text class="mono s" x="98.0" y="50.0" text-anchor="middle">3</text>
<text class="mono s" x="130.0" y="50.0" text-anchor="middle">-1</text>
<text class="mono s" x="162.0" y="50.0" text-anchor="middle">-3</text>
<text class="mono s" x="194.0" y="50.0" text-anchor="middle">5</text>
<text class="mono s" x="226.0" y="50.0" text-anchor="middle">3</text>
<text class="mono s" x="258.0" y="50.0" text-anchor="middle">6</text>
<text class="mono s" x="290.0" y="50.0" text-anchor="middle">7</text>
<text class="mono s" x="352" y="51" text-anchor="middle">1 2</text>
<text class="ok" x="400" y="51" text-anchor="middle">3</text>
<text class="s m" x="14" y="81">i=3</text>
<rect class="bx" x="50" y="64" width="32" height="24"/>
<rect class="bx" x="178" y="64" width="32" height="24"/>
<rect class="bx" x="210" y="64" width="32" height="24"/>
<rect class="bx" x="242" y="64" width="32" height="24"/>
<rect class="bx" x="274" y="64" width="32" height="24"/>
<rect class="bxo" x="82" y="64" width="32" height="24"/>
<rect class="bxo" x="114" y="64" width="32" height="24"/>
<rect class="bxo" x="146" y="64" width="32" height="24"/>
<text class="mono s" x="66.0" y="80.0" text-anchor="middle">1</text>
<text class="mono s" x="98.0" y="80.0" text-anchor="middle">3</text>
<text class="mono s" x="130.0" y="80.0" text-anchor="middle">-1</text>
<text class="mono s" x="162.0" y="80.0" text-anchor="middle">-3</text>
<text class="mono s" x="194.0" y="80.0" text-anchor="middle">5</text>
<text class="mono s" x="226.0" y="80.0" text-anchor="middle">3</text>
<text class="mono s" x="258.0" y="80.0" text-anchor="middle">6</text>
<text class="mono s" x="290.0" y="80.0" text-anchor="middle">7</text>
<text class="mono s" x="352" y="81" text-anchor="middle">1 2 3</text>
<text class="ok" x="400" y="81" text-anchor="middle">3</text>
<text class="s m" x="14" y="111">i=4</text>
<rect class="bx" x="50" y="94" width="32" height="24"/>
<rect class="bx" x="82" y="94" width="32" height="24"/>
<rect class="bx" x="210" y="94" width="32" height="24"/>
<rect class="bx" x="242" y="94" width="32" height="24"/>
<rect class="bx" x="274" y="94" width="32" height="24"/>
<rect class="bxa" x="114" y="94" width="32" height="24"/>
<rect class="bxa" x="146" y="94" width="32" height="24"/>
<rect class="bxo" x="178" y="94" width="32" height="24"/>
<text class="mono s" x="66.0" y="110.0" text-anchor="middle">1</text>
<text class="mono s" x="98.0" y="110.0" text-anchor="middle">3</text>
<text class="mono s" x="130.0" y="110.0" text-anchor="middle">-1</text>
<text class="mono s" x="162.0" y="110.0" text-anchor="middle">-3</text>
<text class="mono s" x="194.0" y="110.0" text-anchor="middle">5</text>
<text class="mono s" x="226.0" y="110.0" text-anchor="middle">3</text>
<text class="mono s" x="258.0" y="110.0" text-anchor="middle">6</text>
<text class="mono s" x="290.0" y="110.0" text-anchor="middle">7</text>
<text class="mono s" x="352" y="111" text-anchor="middle">4</text>
<text class="ok" x="400" y="111" text-anchor="middle">5</text>
<text class="s m" x="14" y="141">i=5</text>
<rect class="bx" x="50" y="124" width="32" height="24"/>
<rect class="bx" x="82" y="124" width="32" height="24"/>
<rect class="bx" x="114" y="124" width="32" height="24"/>
<rect class="bx" x="242" y="124" width="32" height="24"/>
<rect class="bx" x="274" y="124" width="32" height="24"/>
<rect class="bxa" x="146" y="124" width="32" height="24"/>
<rect class="bxo" x="178" y="124" width="32" height="24"/>
<rect class="bxo" x="210" y="124" width="32" height="24"/>
<text class="mono s" x="66.0" y="140.0" text-anchor="middle">1</text>
<text class="mono s" x="98.0" y="140.0" text-anchor="middle">3</text>
<text class="mono s" x="130.0" y="140.0" text-anchor="middle">-1</text>
<text class="mono s" x="162.0" y="140.0" text-anchor="middle">-3</text>
<text class="mono s" x="194.0" y="140.0" text-anchor="middle">5</text>
<text class="mono s" x="226.0" y="140.0" text-anchor="middle">3</text>
<text class="mono s" x="258.0" y="140.0" text-anchor="middle">6</text>
<text class="mono s" x="290.0" y="140.0" text-anchor="middle">7</text>
<text class="mono s" x="352" y="141" text-anchor="middle">4 5</text>
<text class="ok" x="400" y="141" text-anchor="middle">5</text>
<text class="s m" x="14" y="171">i=6</text>
<rect class="bx" x="50" y="154" width="32" height="24"/>
<rect class="bx" x="82" y="154" width="32" height="24"/>
<rect class="bx" x="114" y="154" width="32" height="24"/>
<rect class="bx" x="146" y="154" width="32" height="24"/>
<rect class="bx" x="274" y="154" width="32" height="24"/>
<rect class="bxa" x="178" y="154" width="32" height="24"/>
<rect class="bxa" x="210" y="154" width="32" height="24"/>
<rect class="bxo" x="242" y="154" width="32" height="24"/>
<text class="mono s" x="66.0" y="170.0" text-anchor="middle">1</text>
<text class="mono s" x="98.0" y="170.0" text-anchor="middle">3</text>
<text class="mono s" x="130.0" y="170.0" text-anchor="middle">-1</text>
<text class="mono s" x="162.0" y="170.0" text-anchor="middle">-3</text>
<text class="mono s" x="194.0" y="170.0" text-anchor="middle">5</text>
<text class="mono s" x="226.0" y="170.0" text-anchor="middle">3</text>
<text class="mono s" x="258.0" y="170.0" text-anchor="middle">6</text>
<text class="mono s" x="290.0" y="170.0" text-anchor="middle">7</text>
<text class="mono s" x="352" y="171" text-anchor="middle">6</text>
<text class="ok" x="400" y="171" text-anchor="middle">6</text>
<text class="s m" x="14" y="201">i=7</text>
<rect class="bx" x="50" y="184" width="32" height="24"/>
<rect class="bx" x="82" y="184" width="32" height="24"/>
<rect class="bx" x="114" y="184" width="32" height="24"/>
<rect class="bx" x="146" y="184" width="32" height="24"/>
<rect class="bx" x="178" y="184" width="32" height="24"/>
<rect class="bxa" x="210" y="184" width="32" height="24"/>
<rect class="bxa" x="242" y="184" width="32" height="24"/>
<rect class="bxo" x="274" y="184" width="32" height="24"/>
<text class="mono s" x="66.0" y="200.0" text-anchor="middle">1</text>
<text class="mono s" x="98.0" y="200.0" text-anchor="middle">3</text>
<text class="mono s" x="130.0" y="200.0" text-anchor="middle">-1</text>
<text class="mono s" x="162.0" y="200.0" text-anchor="middle">-3</text>
<text class="mono s" x="194.0" y="200.0" text-anchor="middle">5</text>
<text class="mono s" x="226.0" y="200.0" text-anchor="middle">3</text>
<text class="mono s" x="258.0" y="200.0" text-anchor="middle">6</text>
<text class="mono s" x="290.0" y="200.0" text-anchor="middle">7</text>
<text class="mono s" x="352" y="201" text-anchor="middle">7</text>
<text class="ok" x="400" y="201" text-anchor="middle">7</text>
<rect class="bxo" x="50" y="224" width="12" height="12"/>
<text class="s" x="68" y="235">in deque</text>
<rect class="bxa" x="160" y="224" width="12" height="12"/>
<text class="s" x="178" y="235">in window only</text>
</svg>
<figcaption>In each window only the highlighted candidates stay in the deque, and the front one gives the max: 3, 3, 5, 5, 6, 7.</figcaption>
</figure>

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
