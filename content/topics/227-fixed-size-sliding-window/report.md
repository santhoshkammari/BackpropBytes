# 227 — Fixed-size sliding window

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Sliding Window > Fixed-size sliding window
**Status:** done
**Started:** 2026-10-30
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Fixed-size sliding window** is the sliding-window pattern where **the window size stays constant** and we slide it across an array or string one element at a time, **reusing the previous window's computation** instead of recomputing from scratch. "The sliding window technique is an algorithmic paradigm that involves maintaining a subset of elements (the 'window') that slides through an array or string ... The primary advantage of this technique is its ability to reduce the time complexity of algorithms from **O(n²) to O(n)** in many cases." (AlgoCademy: https://algocademy.com/blog/mastering-sliding-window-techniques.) A fixed-size window "remains constant throughout the iteration" and is "typically used when you're dealing with subarrays or substrings of a fixed length." (AlgoCademy.) This is the *first* half of the sliding-window lane (the next item is variable-size); the classic problem is **Maximum Sum of Subarray of Size K**.

## The single core idea

The whole item is one observation: **a window and the next window share `k - 1` of their `k` elements**, so to update the window's aggregate (sum, min, max, count) you only need to **remove the element leaving** and **add the element entering**. "Instead of re-computing everything from scratch for each window, you **reuse** information from the previous step to keep your solution efficient." (eXpl0it_32: https://expl0it32.medium.com/mastering-the-sliding-window-technique-fixed-size-explained-with-python-6c8d25f43e85.) For a sum: `current_sum += nums[entering] - nums[leaving]`. "Instead of summing k elements for each window (which would be O(n·k)), we do constant work per window, giving us O(n) time complexity." (Hello Interview: https://www.hellointerview.com/learn/code/sliding-window/maximum-sum-of-subarrays-of-size-k.)

<figure class="dg">
<svg viewBox="0 0 420 214" role="img" aria-label="Array 1, 4, 2, 10, 23, 3, 1, 0, 20 with k equal 4. The old window 1, 4, 2, 10 sums to 17. Sliding one step drops 1 and adds 23, so the new window 4, 2, 10, 23 sums to 39."><title>Array 1, 4, 2, 10, 23, 3, 1, 0, 20 with k equal 4. The old window 1, 4, 2, 10 sums to 17. Sliding one step drops 1 and adds 23, so the new window 4, 2, 10, 23 sums to 39.</title><desc>Two neighbour windows share k−1 cells, so the new sum is the old sum minus the cell that leaves plus the cell that enters.</desc>
<rect class="bx" x="230" y="70" width="40" height="36"/>
<rect class="bx" x="270" y="70" width="40" height="36"/>
<rect class="bx" x="310" y="70" width="40" height="36"/>
<rect class="bx" x="350" y="70" width="40" height="36"/>
<rect class="bxw" x="30" y="70" width="40" height="36"/>
<rect class="bxa" x="70" y="70" width="40" height="36"/>
<rect class="bxa" x="110" y="70" width="40" height="36"/>
<rect class="bxa" x="150" y="70" width="40" height="36"/>
<rect class="bxo" x="190" y="70" width="40" height="36"/>
<text class="mono" x="50.0" y="93.0" text-anchor="middle">1</text>
<text class="mono" x="90.0" y="93.0" text-anchor="middle">4</text>
<text class="mono" x="130.0" y="93.0" text-anchor="middle">2</text>
<text class="mono" x="170.0" y="93.0" text-anchor="middle">10</text>
<text class="mono" x="210.0" y="93.0" text-anchor="middle">23</text>
<text class="mono" x="250.0" y="93.0" text-anchor="middle">3</text>
<text class="mono" x="290.0" y="93.0" text-anchor="middle">1</text>
<text class="mono" x="330.0" y="93.0" text-anchor="middle">0</text>
<text class="mono" x="370.0" y="93.0" text-anchor="middle">20</text>
<path class="la" d="M32,64 V54 H188 V64"/>
<text class="s ac" x="110" y="46" text-anchor="middle">old window: 17</text>
<path class="lo" d="M72,112 V122 H228 V112"/>
<text class="s ok" x="150" y="140" text-anchor="middle">new window: 39</text>
<text class="s wa" x="50" y="126" text-anchor="middle">out</text>
<text class="s ok" x="210" y="62" text-anchor="middle">in</text>
<text x="210" y="180" text-anchor="middle">new sum = 17 − 1 + 23 = 39</text>
<text class="s m" x="210" y="202" text-anchor="middle">3 of 4 cells are shared: no need to add them again</text>
</svg>
<figcaption>Two neighbour windows share k−1 cells, so the new sum is the old sum minus the cell that leaves plus the cell that enters.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 420 240" role="img" aria-label="Six windows of size 4 slide over the array. Their sums are 17, 39, 38, 37, 27 and 24. The best is 39 for the window 4, 2, 10, 23."><title>Six windows of size 4 slide over the array. Their sums are 17, 39, 38, 37, 27 and 24. The best is 39 for the window 4, 2, 10, 23.</title><desc>Each row is one window position; each new sum is the old sum plus the entering value minus the leaving value.</desc>
<text class="s m" x="330" y="18" text-anchor="middle">sum</text>
<text class="s m" x="385" y="18" text-anchor="middle">change</text>
<rect class="bx" x="140" y="28" width="30" height="24"/>
<rect class="bx" x="170" y="28" width="30" height="24"/>
<rect class="bx" x="200" y="28" width="30" height="24"/>
<rect class="bx" x="230" y="28" width="30" height="24"/>
<rect class="bx" x="260" y="28" width="30" height="24"/>
<rect class="bxa" x="20" y="28" width="30" height="24"/>
<rect class="bxa" x="50" y="28" width="30" height="24"/>
<rect class="bxa" x="80" y="28" width="30" height="24"/>
<rect class="bxa" x="110" y="28" width="30" height="24"/>
<text class="mono s" x="35.0" y="44.0" text-anchor="middle">1</text>
<text class="mono s" x="65.0" y="44.0" text-anchor="middle">4</text>
<text class="mono s" x="95.0" y="44.0" text-anchor="middle">2</text>
<text class="mono s" x="125.0" y="44.0" text-anchor="middle">10</text>
<text class="mono s" x="155.0" y="44.0" text-anchor="middle">23</text>
<text class="mono s" x="185.0" y="44.0" text-anchor="middle">3</text>
<text class="mono s" x="215.0" y="44.0" text-anchor="middle">1</text>
<text class="mono s" x="245.0" y="44.0" text-anchor="middle">0</text>
<text class="mono s" x="275.0" y="44.0" text-anchor="middle">20</text>
<text x="330" y="45" text-anchor="middle">17</text>
<text class="s m" x="385" y="44" text-anchor="middle">seed</text>
<rect class="bx" x="20" y="58" width="30" height="24"/>
<rect class="bx" x="170" y="58" width="30" height="24"/>
<rect class="bx" x="200" y="58" width="30" height="24"/>
<rect class="bx" x="230" y="58" width="30" height="24"/>
<rect class="bx" x="260" y="58" width="30" height="24"/>
<rect class="bxo" x="50" y="58" width="30" height="24"/>
<rect class="bxo" x="80" y="58" width="30" height="24"/>
<rect class="bxo" x="110" y="58" width="30" height="24"/>
<rect class="bxo" x="140" y="58" width="30" height="24"/>
<text class="mono s" x="35.0" y="74.0" text-anchor="middle">1</text>
<text class="mono s" x="65.0" y="74.0" text-anchor="middle">4</text>
<text class="mono s" x="95.0" y="74.0" text-anchor="middle">2</text>
<text class="mono s" x="125.0" y="74.0" text-anchor="middle">10</text>
<text class="mono s" x="155.0" y="74.0" text-anchor="middle">23</text>
<text class="mono s" x="185.0" y="74.0" text-anchor="middle">3</text>
<text class="mono s" x="215.0" y="74.0" text-anchor="middle">1</text>
<text class="mono s" x="245.0" y="74.0" text-anchor="middle">0</text>
<text class="mono s" x="275.0" y="74.0" text-anchor="middle">20</text>
<text class="ok" x="330" y="75" text-anchor="middle">39</text>
<text class="s m" x="385" y="74" text-anchor="middle">+23−1</text>
<rect class="bx" x="20" y="88" width="30" height="24"/>
<rect class="bx" x="50" y="88" width="30" height="24"/>
<rect class="bx" x="200" y="88" width="30" height="24"/>
<rect class="bx" x="230" y="88" width="30" height="24"/>
<rect class="bx" x="260" y="88" width="30" height="24"/>
<rect class="bxa" x="80" y="88" width="30" height="24"/>
<rect class="bxa" x="110" y="88" width="30" height="24"/>
<rect class="bxa" x="140" y="88" width="30" height="24"/>
<rect class="bxa" x="170" y="88" width="30" height="24"/>
<text class="mono s" x="35.0" y="104.0" text-anchor="middle">1</text>
<text class="mono s" x="65.0" y="104.0" text-anchor="middle">4</text>
<text class="mono s" x="95.0" y="104.0" text-anchor="middle">2</text>
<text class="mono s" x="125.0" y="104.0" text-anchor="middle">10</text>
<text class="mono s" x="155.0" y="104.0" text-anchor="middle">23</text>
<text class="mono s" x="185.0" y="104.0" text-anchor="middle">3</text>
<text class="mono s" x="215.0" y="104.0" text-anchor="middle">1</text>
<text class="mono s" x="245.0" y="104.0" text-anchor="middle">0</text>
<text class="mono s" x="275.0" y="104.0" text-anchor="middle">20</text>
<text x="330" y="105" text-anchor="middle">38</text>
<text class="s m" x="385" y="104" text-anchor="middle">+3−4</text>
<rect class="bx" x="20" y="118" width="30" height="24"/>
<rect class="bx" x="50" y="118" width="30" height="24"/>
<rect class="bx" x="80" y="118" width="30" height="24"/>
<rect class="bx" x="230" y="118" width="30" height="24"/>
<rect class="bx" x="260" y="118" width="30" height="24"/>
<rect class="bxa" x="110" y="118" width="30" height="24"/>
<rect class="bxa" x="140" y="118" width="30" height="24"/>
<rect class="bxa" x="170" y="118" width="30" height="24"/>
<rect class="bxa" x="200" y="118" width="30" height="24"/>
<text class="mono s" x="35.0" y="134.0" text-anchor="middle">1</text>
<text class="mono s" x="65.0" y="134.0" text-anchor="middle">4</text>
<text class="mono s" x="95.0" y="134.0" text-anchor="middle">2</text>
<text class="mono s" x="125.0" y="134.0" text-anchor="middle">10</text>
<text class="mono s" x="155.0" y="134.0" text-anchor="middle">23</text>
<text class="mono s" x="185.0" y="134.0" text-anchor="middle">3</text>
<text class="mono s" x="215.0" y="134.0" text-anchor="middle">1</text>
<text class="mono s" x="245.0" y="134.0" text-anchor="middle">0</text>
<text class="mono s" x="275.0" y="134.0" text-anchor="middle">20</text>
<text x="330" y="135" text-anchor="middle">37</text>
<text class="s m" x="385" y="134" text-anchor="middle">+1−2</text>
<rect class="bx" x="20" y="148" width="30" height="24"/>
<rect class="bx" x="50" y="148" width="30" height="24"/>
<rect class="bx" x="80" y="148" width="30" height="24"/>
<rect class="bx" x="110" y="148" width="30" height="24"/>
<rect class="bx" x="260" y="148" width="30" height="24"/>
<rect class="bxa" x="140" y="148" width="30" height="24"/>
<rect class="bxa" x="170" y="148" width="30" height="24"/>
<rect class="bxa" x="200" y="148" width="30" height="24"/>
<rect class="bxa" x="230" y="148" width="30" height="24"/>
<text class="mono s" x="35.0" y="164.0" text-anchor="middle">1</text>
<text class="mono s" x="65.0" y="164.0" text-anchor="middle">4</text>
<text class="mono s" x="95.0" y="164.0" text-anchor="middle">2</text>
<text class="mono s" x="125.0" y="164.0" text-anchor="middle">10</text>
<text class="mono s" x="155.0" y="164.0" text-anchor="middle">23</text>
<text class="mono s" x="185.0" y="164.0" text-anchor="middle">3</text>
<text class="mono s" x="215.0" y="164.0" text-anchor="middle">1</text>
<text class="mono s" x="245.0" y="164.0" text-anchor="middle">0</text>
<text class="mono s" x="275.0" y="164.0" text-anchor="middle">20</text>
<text x="330" y="165" text-anchor="middle">27</text>
<text class="s m" x="385" y="164" text-anchor="middle">+0−10</text>
<rect class="bx" x="20" y="178" width="30" height="24"/>
<rect class="bx" x="50" y="178" width="30" height="24"/>
<rect class="bx" x="80" y="178" width="30" height="24"/>
<rect class="bx" x="110" y="178" width="30" height="24"/>
<rect class="bx" x="140" y="178" width="30" height="24"/>
<rect class="bxa" x="170" y="178" width="30" height="24"/>
<rect class="bxa" x="200" y="178" width="30" height="24"/>
<rect class="bxa" x="230" y="178" width="30" height="24"/>
<rect class="bxa" x="260" y="178" width="30" height="24"/>
<text class="mono s" x="35.0" y="194.0" text-anchor="middle">1</text>
<text class="mono s" x="65.0" y="194.0" text-anchor="middle">4</text>
<text class="mono s" x="95.0" y="194.0" text-anchor="middle">2</text>
<text class="mono s" x="125.0" y="194.0" text-anchor="middle">10</text>
<text class="mono s" x="155.0" y="194.0" text-anchor="middle">23</text>
<text class="mono s" x="185.0" y="194.0" text-anchor="middle">3</text>
<text class="mono s" x="215.0" y="194.0" text-anchor="middle">1</text>
<text class="mono s" x="245.0" y="194.0" text-anchor="middle">0</text>
<text class="mono s" x="275.0" y="194.0" text-anchor="middle">20</text>
<text x="330" y="195" text-anchor="middle">24</text>
<text class="s m" x="385" y="194" text-anchor="middle">+20−23</text>
<text class="s ok" x="210" y="228" text-anchor="middle">best = 39 (window 4, 2, 10, 23)</text>
</svg>
<figcaption>Each row is one window position; each new sum is the old sum plus the entering value minus the leaving value.</figcaption>
</figure>

## Fixed vs. variable (where this item sits)

"1. **Fixed-Size Window**: the size of the window remains constant ... subarrays or substrings of a fixed length. 2. **Variable-Size Window**: the size of the window can grow or shrink based on certain conditions." (AlgoCademy.) Fixed-size is the *simpler, first* case — the size is given (`k`), so you slide uniformly with a simple loop (no `while condition` contraction). Variable-size (the next item) keeps the size dynamic, which is where the template's `while condition` contraction lives.

<figure class="dg">
<svg viewBox="0 0 420 246" role="img" aria-label="Top: a fixed window of 4 cells where the left and right pointers both move one step each time, so the size stays 4. Bottom: a variable window where the right pointer moves every step and the left pointer moves only when the rule breaks, so the size changes."><title>Top: a fixed window of 4 cells where the left and right pointers both move one step each time, so the size stays 4. Bottom: a variable window where the right pointer moves every step and the left pointer moves only when the rule breaks, so the size changes.</title><desc>Fixed size moves both ends together; variable size moves the left end only when a condition says so.</desc>
<defs><marker id="d226b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Fixed size: k = 4</text>
<rect class="bx" x="20" y="38" width="32" height="32"/>
<rect class="bx" x="180" y="38" width="32" height="32"/>
<rect class="bx" x="212" y="38" width="32" height="32"/>
<rect class="bx" x="244" y="38" width="32" height="32"/>
<rect class="bxa" x="52" y="38" width="32" height="32"/>
<rect class="bxa" x="84" y="38" width="32" height="32"/>
<rect class="bxa" x="116" y="38" width="32" height="32"/>
<rect class="bxa" x="148" y="38" width="32" height="32"/>
<path class="la" d="M68,96 V74" marker-end="url(#d226b)"/>
<path class="la" d="M164,96 V74" marker-end="url(#d226b)"/>
<text class="ac" x="68" y="112" text-anchor="middle">L</text>
<text class="ac" x="164" y="112" text-anchor="middle">R</text>
<text class="s" x="292" y="50">L +1 each step</text>
<text class="s" x="292" y="68">R +1 each step</text>
<text class="s ok" x="292" y="88">size stays 4</text>
<text class="h" x="20" y="146">Variable size: next item</text>
<rect class="bx" x="20" y="160" width="32" height="32"/>
<rect class="bx" x="52" y="160" width="32" height="32"/>
<rect class="bx" x="84" y="160" width="32" height="32"/>
<rect class="bx" x="180" y="160" width="32" height="32"/>
<rect class="bx" x="212" y="160" width="32" height="32"/>
<rect class="bx" x="244" y="160" width="32" height="32"/>
<rect class="bxa" x="116" y="160" width="32" height="32"/>
<rect class="bxa" x="148" y="160" width="32" height="32"/>
<path class="la" d="M132,218 V196" marker-end="url(#d226b)"/>
<path class="la" d="M164,218 V196" marker-end="url(#d226b)"/>
<text class="ac" x="132" y="234" text-anchor="middle">L</text>
<text class="ac" x="164" y="234" text-anchor="middle">R</text>
<text class="s" x="292" y="170">R +1 each step</text>
<text class="s" x="292" y="188">L moves only if</text>
<text class="s" x="292" y="204">the rule breaks</text>
<text class="s ac" x="292" y="224">size changes</text>
</svg>
<figcaption>Fixed size moves both ends together; variable size moves the left end only when a condition says so.</figcaption>
</figure>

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
