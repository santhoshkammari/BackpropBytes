# t047 — Monotonic stack

**Part:** Data Structures & Algorithms (Coding Interviews) > Linear Patterns: Two Pointers, Sliding Window, Monotonic Stack > Monotonic stack
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What the pattern is

A **monotonic stack** is an ordinary stack with one extra rule: before pushing a value, pop from the top while the stack would stop being sorted. The result is a stack whose values are always increasing (bottom to top) or always decreasing. The rule is the whole algorithm:

```python
for x in a:
    while stack and stack[-1] breaks the order with x:
        stack.pop()          # the popped item is "resolved" by x
    stack.append(x)
```

The pattern answers **nearest greater / smaller element** questions: for each index, the closest index to its left or right whose value is bigger or smaller. Those questions are the skeleton of a large family of interview problems: next greater element, daily temperatures, stock span, largest rectangle in a histogram, trapping rain water, sum of subarray minimums, and more (GeeksforGeeks, *Introduction to Monotonic Stack*: https://www.geeksforgeeks.org/dsa/introduction-to-monotonic-stack-2/; USACO Guide, *Stacks*: https://usaco.guide/gold/stacks).

## The invariant: dominated elements are dropped

The stack never holds every element seen so far. It holds only the **candidates** that could still be an answer for something in the future. When a new value `x` arrives, any stack value `y <= x` (or `y >= x`, depending on the question) is **dominated**: `x` is both later and at least as extreme, so `y` can never win again. Popping it is safe.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Array 5, 3, 4. When 4 arrives it pops 3, because 4 is later and taller than 3, so 3 can never be the next greater element for anything after it. 5 stays because 5 is greater than 4.">
<text class="h" x="20" y="22">Why the pop is safe</text>
<text class="s m" x="60" y="44" text-anchor="middle">0</text>
<text class="s m" x="120" y="44" text-anchor="middle">1</text>
<text class="s m" x="180" y="44" text-anchor="middle">2</text>
<rect class="bx" x="35" y="52" width="50" height="32"/>
<text class="mono" x="60" y="73" text-anchor="middle">5</text>
<rect class="bxw dash" x="95" y="52" width="50" height="32"/>
<text class="mono" x="120" y="73" text-anchor="middle">3</text>
<rect class="bxa" x="155" y="52" width="50" height="32"/>
<text class="mono" x="180" y="73" text-anchor="middle">4</text>
<path class="lw" d="M180,92 H150" marker-end="url(#t47r1a)"/>
<defs><marker id="t47r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s wa" x="150" y="110" text-anchor="middle">pop</text>
<text class="s m" x="60" y="110" text-anchor="middle">kept</text>
<text class="s m" x="20" y="142">4 is later and taller than 3, so 3 is</text>
<text class="s m" x="20" y="160">dominated: no future index can prefer it.</text>
<text class="s m" x="20" y="188">5 stays: 5 &gt; 4, so 5 is still a candidate.</text>
<text class="s m" x="20" y="216">Stack after i = 2: [5, 4], decreasing.</text>
</svg>
<figcaption>Popping removes only elements that a later, more extreme value has made useless.</figcaption>
</figure>

This dominance argument is the standard "all nearest smaller values" algorithm: process values in order and keep a stack of values that are smaller than every later value already processed (Wikipedia, *All nearest smaller values*: https://en.wikipedia.org/wiki/All_nearest_smaller_values).

## Why it is O(n), not O(n²)

There is a `while` loop inside a `for` loop, which usually means quadratic. Here it does not, because of an accounting argument:

- each index is **pushed exactly once**;
- each index is **popped at most once**;
- so all `while` iterations together are at most `n`.

Total work is at most `2n` push/pop operations plus `n` outer steps, i.e. **O(n) time**. The space is **O(n)** in the worst case (a strictly monotonic input never pops, so the stack holds all `n` indices) (GeeksforGeeks, *Introduction to Monotonic Stack*: https://www.geeksforgeeks.org/dsa/introduction-to-monotonic-stack-2/; AlgoMonster, *Monotonic Stack/Deque Intro*: https://algo.monster/problems/mono_stack_intro).

<figure class="dg">
<svg viewBox="0 0 480 212" role="img" aria-label="Token accounting for array 3, 1, 6, 2, 5, 4 with six pushes and three pops. Three indexes are never popped. Six pushes plus three pops is nine steps, at most 2n equals twelve.">
<text class="h" x="20" y="22">One push, at most one pop, per index</text>
<text class="s m" x="46" y="74" text-anchor="end">push</text>
<rect class="bxo" x="60" y="56" width="34" height="26"/>
<rect class="bxo" x="104" y="56" width="34" height="26"/>
<rect class="bxo" x="148" y="56" width="34" height="26"/>
<rect class="bxo" x="192" y="56" width="34" height="26"/>
<rect class="bxo" x="236" y="56" width="34" height="26"/>
<rect class="bxo" x="280" y="56" width="34" height="26"/>
<text class="s mono" x="77" y="74" text-anchor="middle">3</text>
<text class="s mono" x="121" y="74" text-anchor="middle">1</text>
<text class="s mono" x="165" y="74" text-anchor="middle">6</text>
<text class="s mono" x="209" y="74" text-anchor="middle">2</text>
<text class="s mono" x="253" y="74" text-anchor="middle">5</text>
<text class="s mono" x="297" y="74" text-anchor="middle">4</text>
<text class="s m" x="46" y="122" text-anchor="end">pop</text>
<rect class="bxw" x="60" y="104" width="34" height="26"/>
<rect class="bxw" x="104" y="104" width="34" height="26"/>
<rect class="bx dash" x="148" y="104" width="34" height="26"/>
<rect class="bxw" x="192" y="104" width="34" height="26"/>
<rect class="bx dash" x="236" y="104" width="34" height="26"/>
<rect class="bx dash" x="280" y="104" width="34" height="26"/>
<text class="s m" x="328" y="74">6 pushes</text>
<text class="s m" x="328" y="122">3 pops</text>
<text class="s ok" x="20" y="164">total = 6 + 3 = 9 operations</text>
<text class="s m" x="20" y="184">worst case bound = 2n = 12</text>
<text class="s m" x="20" y="204">dashed = never popped; they stay on the stack</text>
</svg>
<figcaption>The nested loop is linear: work is counted per push and pop, not per outer step.</figcaption>
</figure>

## The four nearest-element variants

Two choices give four questions: **greater or smaller**, and **next (right) or previous (left)**. A left-to-right pass can answer all four; only the pop condition and where the answer is recorded change.

| Question | Pop while | Answer is | Stack (bottom → top) |
|---|---|---|---|
| next greater (right) | `a[top] < x` | `x`, when an index is popped | non-increasing |
| previous greater (left) | `a[top] <= x` | `a[top]` after pops | strictly decreasing |
| next smaller (right) | `a[top] > x` | `x`, when an index is popped | non-decreasing |
| previous smaller (left) | `a[top] >= x` | `a[top]` after pops | strictly increasing |

The table is the one given by Houman's notes (*Monotonic Stack*: https://www.hwendev.com/Data-Structures/Monotonic-Stack) and matches the GeeksforGeeks next-greater and previous-smaller walkthroughs (https://www.geeksforgeeks.org/dsa/next-greater-element/; https://www.geeksforgeeks.org/dsa/find-the-nearest-smaller-numbers-on-left-side-in-an-array/).

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Four questions on the same array 2, 1, 3. Next greater right gives 3, 3, -1. Previous greater left gives -1, 2, -1. Next smaller right gives 1, -1, -1. Previous smaller left gives -1, -1, 1.">
<text class="h" x="20" y="22">Same array [2, 1, 3], four questions</text>
<rect class="bxa" x="20" y="40" width="215" height="104"/>
<text class="s ac" x="32" y="60">next greater → right</text>
<text class="s mono m" x="32" y="82">[3, 3, -1]</text>
<text class="s m" x="32" y="104">pop while top &lt; x</text>
<text class="s m" x="32" y="126">record x when popped</text>
<rect class="bx" x="245" y="40" width="215" height="104"/>
<text class="s" x="257" y="60">previous greater ← left</text>
<text class="s mono m" x="257" y="82">[-1, 2, -1]</text>
<text class="s m" x="257" y="104">pop while top &lt;= x</text>
<text class="s m" x="257" y="126">record top after pops</text>
<rect class="bx" x="20" y="164" width="215" height="104"/>
<text class="s" x="32" y="184">next smaller → right</text>
<text class="s mono m" x="32" y="206">[1, -1, -1]</text>
<text class="s m" x="32" y="228">pop while top &gt; x</text>
<text class="s m" x="32" y="250">record x when popped</text>
<rect class="bx" x="245" y="164" width="215" height="104"/>
<text class="s" x="257" y="184">previous smaller ← left</text>
<text class="s mono m" x="257" y="206">[-1, -1, 1]</text>
<text class="s m" x="257" y="228">pop while top &gt;= x</text>
<text class="s m" x="257" y="250">record top after pops</text>
</svg>
<figcaption>One template, four answers: the comparison and the moment you record decide the question.</figcaption>
</figure>

## Next greater element

**Definition.** For each index `i`, the next greater element is the first index `j > i` with `a[j] > a[i]`, or `-1` if none exists (GeeksforGeeks, *Next Greater Element*: https://www.geeksforgeeks.org/dsa/next-greater-element/).

**Example.** `[1, 3, 2, 4]` → `[3, 4, 4, -1]`; `[6, 8, 0, 1, 3]` → `[8, -1, 1, 3, -1]` (GeeksforGeeks, same page).

**Left-to-right version.** Keep a decreasing stack of indices. When `x` is greater than the top, `x` is the top's next greater element, so pop and assign. Leftovers have no answer and stay `-1`.

```python
def next_greater(a):
    res, st = [-1] * len(a), []
    for i, x in enumerate(a):
        while st and a[st[-1]] < x:
            res[st.pop()] = x
        st.append(i)
    return res
```

**Right-to-left version.** The stack here holds values (or indices) that are possible answers to the left. Pop everything `<= x`, then the top is `x`'s answer. Both versions are O(n); the direction only changes where the answer is written (AlgoMonster, *Next Greater Element I*: https://algo.monster/liteproblems/496).

**Circular array (LeetCode 503).** Run the same right-to-left loop for `2n - 1` steps using `i % n`. Every element then sees one full lap to its right; each index is pushed twice and popped at most twice, so it is still O(n) (AlgoMonster, *Next Greater Element II*: https://algo.monster/liteproblems/503). `[1, 2, 1]` → `[2, -1, 2]`.

<figure class="dg">
<svg viewBox="0 0 480 216" role="img" aria-label="Circular array 1, 2, 1 drawn twice. Scanning right to left over 2n minus 1 equals 5 positions lets each element see one full lap to its right. The answer is 2, -1, 2.">
<text class="h" x="20" y="22">Circular: walk the array twice</text>
<text class="s m" x="63" y="42" text-anchor="middle">0</text>
<text class="s m" x="113" y="42" text-anchor="middle">1</text>
<text class="s m" x="163" y="42" text-anchor="middle">2</text>
<text class="s m" x="213" y="42" text-anchor="middle">0</text>
<text class="s m" x="263" y="42" text-anchor="middle">1</text>
<text class="s m" x="313" y="42" text-anchor="middle">2</text>
<rect class="bx" x="40" y="50" width="46" height="32"/>
<rect class="bx" x="90" y="50" width="46" height="32"/>
<rect class="bx" x="140" y="50" width="46" height="32"/>
<rect class="bx dash" x="190" y="50" width="46" height="32"/>
<rect class="bx dash" x="240" y="50" width="46" height="32"/>
<rect class="bx dash" x="290" y="50" width="46" height="32"/>
<text class="mono" x="63" y="71" text-anchor="middle">1</text>
<text class="mono" x="113" y="71" text-anchor="middle">2</text>
<text class="mono" x="163" y="71" text-anchor="middle">1</text>
<text class="mono m" x="213" y="71" text-anchor="middle">1</text>
<text class="mono m" x="263" y="71" text-anchor="middle">2</text>
<text class="mono m" x="313" y="71" text-anchor="middle">1</text>
<text class="s m" x="163" y="100" text-anchor="middle">one array</text>
<text class="s m" x="263" y="100" text-anchor="middle">same array again</text>
<path class="la" d="M330,124 H50" marker-end="url(#t47r4a)"/>
<defs><marker id="t47r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="190" y="142" text-anchor="middle">scan right to left, i = 2n − 1 … 0</text>
<text class="s m" x="20" y="172">answer [2, -1, 2]: the first 1 sees the</text>
<text class="s m" x="20" y="190">2 at the start of the next lap.</text>
<text class="s m" x="20" y="210">5 = 2n − 1 positions, still O(n).</text>
</svg>
<figcaption>Doubling the array once is enough: after a full lap nothing new can appear.</figcaption>
</figure>

**Daily temperatures (LeetCode 739)** is the same question with a distance as the answer: `[73, 74, 75, 71, 69, 72, 76, 73]` → `[1, 1, 4, 2, 1, 1, 0, 0]` (AlgoMonster, *Daily Temperatures*: https://algo.monster/liteproblems/739).

**Next Greater Element I (LeetCode 496)** precomputes the next greater for every value of `nums2`, stores it in a hash map, then answers each query from `nums1` in O(1). For `nums1 = [4, 1, 2]`, `nums2 = [1, 3, 4, 2]` the answer is `[-1, 3, -1]` (AlgoMonster: https://algo.monster/liteproblems/496; WalkCCC: https://walkccc.me/LeetCode/problems/496/).

## Largest rectangle in histogram

**Problem (LeetCode 84, CSES "Advertisement").** Each bar has width 1 and height `h[i]`; find the largest rectangle that fits under the skyline (LeetCode 84: https://leetcode.com/problems/largest-rectangle-in-histogram/; CSES 1142: https://cses.fi/problemset/task/1142/).

**Key insight.** Every rectangle has a shortest bar that limits its height. Fix that bar `i`: the widest rectangle of height `h[i]` extends until the first bar **shorter** than `h[i]` on each side. So

```
width(i) = next_smaller(i) - prev_smaller(i) - 1
area(i)  = h[i] * width(i)
answer   = max over i
```

That is just the nearest-smaller-element pattern run twice (GeeksforGeeks, *Largest Rectangular Area in a Histogram*: https://www.geeksforgeeks.org/dsa/largest-rectangular-area-in-a-histogram-using-stack/; AlgoMonster, *Largest Rectangle in Histogram*: https://algo.monster/liteproblems/84).

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Histogram 2, 1, 5, 6, 2, 3. For the bar of height 5 at index 2, the nearest shorter bars are at index 1 and index 4, so the width is 4 minus 1 minus 1 equals 2 and the area is 5 times 2 equals 10.">
<text class="h" x="20" y="22">Bar i = 2: the limiting height</text>
<path class="gr" d="M40,220 H460"/>
<rect class="bx" x="50" y="172" width="40" height="48"/>
<rect class="bx" x="90" y="196" width="40" height="24"/>
<rect class="bxa" x="130" y="100" width="40" height="120"/>
<rect class="bxa" x="170" y="76" width="40" height="144"/>
<rect class="bx" x="210" y="172" width="40" height="48"/>
<rect class="bx" x="250" y="148" width="40" height="72"/>
<rect class="lo" x="130" y="100" width="80" height="120" fill="none"/>
<text class="s mono m" x="70" y="166" text-anchor="middle">2</text>
<text class="s mono m" x="110" y="190" text-anchor="middle">1</text>
<text class="s mono" x="150" y="94" text-anchor="middle">5</text>
<text class="s mono" x="190" y="70" text-anchor="middle">6</text>
<text class="s mono m" x="230" y="166" text-anchor="middle">2</text>
<text class="s mono m" x="270" y="142" text-anchor="middle">3</text>
<text class="s m" x="70" y="238" text-anchor="middle">0</text>
<text class="s m" x="110" y="238" text-anchor="middle">1</text>
<text class="s m" x="150" y="238" text-anchor="middle">2</text>
<text class="s m" x="190" y="238" text-anchor="middle">3</text>
<text class="s m" x="230" y="238" text-anchor="middle">4</text>
<text class="s m" x="270" y="238" text-anchor="middle">5</text>
<path class="lw dash" d="M90,56 V226"/>
<path class="lw dash" d="M250,56 V226"/>
<text class="s wa" x="90" y="50" text-anchor="middle">left smaller</text>
<text class="s wa" x="250" y="50" text-anchor="middle">right smaller</text>
<path class="la" d="M130,256 H210" marker-start="url(#t47r3a)" marker-end="url(#t47r3a)"/>
<defs><marker id="t47r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono ac" x="170" y="276" text-anchor="middle">width = 4 − 1 − 1 = 2</text>
<text class="s ok" x="320" y="150">area = 5 × 2 = 10</text>
</svg>
<figcaption>The rectangle can only grow until a shorter bar blocks it on each side.</figcaption>
</figure>

**Two-stack version.** Compute `prev_smaller` and `next_smaller` arrays, then take the max area. Clear, O(n) time and O(n) space.

**One-stack version.** Sweep left to right with an increasing stack of indices. When the current bar is shorter than the top, the top's right boundary is now known (`i`), and its left boundary is the next stack item. Pop and compute:

```python
def largest_rectangle(h):
    st, best = [], 0
    for i in range(len(h) + 1):
        x = 0 if i == len(h) else h[i]      # sentinel 0 flushes the stack
        while st and h[st[-1]] > x:
            j = st.pop()
            left = st[-1] if st else -1
            best = max(best, h[j] * (i - left - 1))
        st.append(i)
    return best
```

The sentinel at `i == n` is what makes the last bars pop; without it, bars still on the stack never get their area computed (GeeksforGeeks: https://www.geeksforgeeks.org/dsa/largest-rectangular-area-in-a-histogram-using-stack/; WalkCCC, *84. Largest Rectangle in Histogram*: https://walkccc.me/LeetCode/problems/84/).

**Worked numbers.** `h = [2, 1, 5, 6, 2, 3]` → **10** (bars 2 and 3, height 5, width 2). CSES's example `[4, 1, 5, 3, 3, 2, 4, 1]` → **10**. GeeksforGeeks's `[60, 20, 50, 40, 10, 50, 60]` → **100** (bars 50 and 60). All three checked by running the code above.

**Equal heights.** With `>` (strict), equal bars stay on the stack; with `>=` they pop each other. Both are correct, but the boundary convention must match the pop rule: a run of equal bars always has one bar that spans the whole run, so the maximum area is unchanged (AlgoMonster, *Common Pitfalls*: https://algo.monster/liteproblems/84).

**Related problems.**

- *Maximal Rectangle (LeetCode 85)*: treat each matrix row as a histogram of consecutive 1s and run the histogram algorithm on every row → O(mn) (WalkCCC: https://walkccc.me/LeetCode/problems/85/).
- *Trapping Rain Water (LeetCode 42)*: the stack version keeps a decreasing stack of bars; when a taller bar arrives, pop a valley and add `(min(left, right) - h[valley]) * width` (GeeksforGeeks: https://www.geeksforgeeks.org/dsa/trapping-rain-water/).
- *Sum of Subarray Minimums (LeetCode 907)*: each `a[i]` is the minimum of `left[i] * right[i]` subarrays, with boundaries from previous-smaller and next-smaller-or-equal stacks; contribution `a[i] * left[i] * right[i]`. `[3, 1, 2, 4]` → 17 (CodeBricks: https://codebricks.io/blog/sum-of-subarray-minimums).
- *Stock Span (LeetCode 901)*: span = distance to the previous greater price; `[100, 80, 60, 70, 60, 75, 85]` → `[1, 1, 1, 2, 1, 4, 6]` (GeeksforGeeks, *Stock Span*: https://www.geeksforgeeks.org/dsa/the-stock-span-problem/).
- Others in the same family: *Remove K Digits (402)*, *Asteroid Collision (735)*, *Car Fleet (853)*, *Sliding Window Maximum (239, monotonic deque)* (GeeksforGeeks, *Introduction to Monotonic Stack*: https://www.geeksforgeeks.org/dsa/introduction-to-monotonic-stack-2/).

## Monotonic stack vs monotonic deque

A **monotonic deque** enforces the same order at the back, but also **expires** elements from the front when they leave a window. That extra front pointer is what sliding-window problems need: the window maximum keeps indices with decreasing values, the front is the current max, and old fronts are dropped when they fall out of the window (cp-algorithms, *Minimum Stack / Minimum Queue*: https://cp-algorithms.com/data_structures/stack_queue_modification.html; AlgoMonster, *Monotonic Stack/Deque Intro*: https://algo.monster/problems/mono_stack_intro).

Use a stack when the boundary is "nearest element" and a deque when the boundary is "inside this window".

## Common mistakes

1. **Storing values when you need positions.** Distances (daily temperatures), widths (histogram) and boundary indices need indices; keep indices and read `a[st[-1]]`.
2. **Mixing directions.** Scanning left to right, the top *after* popping is the previous greater/smaller; the *next* one is found when an element is popped. The right-to-left scan reverses this (AlgoMonster, *Next Greater Element I*, pitfall 1: https://algo.monster/liteproblems/496).
3. **Wrong comparison for duplicates.** `<` vs `<=` changes which equal element wins. It rarely changes the final maximum, but it must match the boundary formula (AlgoMonster, *Largest Rectangle in Histogram*, pitfall 1: https://algo.monster/liteproblems/84).
4. **Forgetting the flush.** In the histogram, bars left on the stack need a final sentinel (or an explicit drain loop).
5. **Off-by-one width.** `right - left - 1`, not `right - left`: the boundaries are the first *shorter* bars and are excluded (AlgoMonster, pitfall 3: https://algo.monster/liteproblems/84).
6. **Assuming the nested loop is quadratic.** Count pushes and pops, not outer iterations.

## Complexity summary

| Version | Time | Space |
|---|---|---|
| next/previous greater/smaller | O(n) | O(n) worst case |
| circular next greater (2n pass) | O(n) | O(n) |
| largest rectangle, two stacks | O(n) | O(n) |
| largest rectangle, one stack | O(n) | O(n) |
| maximal rectangle (m × n matrix) | O(mn) | O(n) |
| monotonic deque sliding window | O(n) | O(k) |

## Sources

- GeeksforGeeks, *Introduction to Monotonic Stack*: https://www.geeksforgeeks.org/dsa/introduction-to-monotonic-stack-2/
- GeeksforGeeks, *Next Greater Element in Array*: https://www.geeksforgeeks.org/dsa/next-greater-element/
- GeeksforGeeks, *Previous Smaller Element*: https://www.geeksforgeeks.org/dsa/find-the-nearest-smaller-numbers-on-left-side-in-an-array/
- GeeksforGeeks, *Largest Rectangular Area in a Histogram*: https://www.geeksforgeeks.org/dsa/largest-rectangular-area-in-a-histogram-using-stack/
- GeeksforGeeks, *Trapping Rain Water*: https://www.geeksforgeeks.org/dsa/trapping-rain-water/
- USACO Guide, *Stacks* (nearest smaller element): https://usaco.guide/gold/stacks
- Wikipedia, *All nearest smaller values*: https://en.wikipedia.org/wiki/All_nearest_smaller_values
- Wikipedia, *Stack (abstract data type)*: https://en.wikipedia.org/wiki/Stack_(abstract_data_type)
- cp-algorithms, *Minimum Stack / Minimum Queue*: https://cp-algorithms.com/data_structures/stack_queue_modification.html
- AlgoMonster, *Monotonic Stack/Deque Intro*: https://algo.monster/problems/mono_stack_intro
- AlgoMonster, *84. Largest Rectangle in Histogram*: https://algo.monster/liteproblems/84
- AlgoMonster, *496. Next Greater Element I*: https://algo.monster/liteproblems/496
- AlgoMonster, *503. Next Greater Element II*: https://algo.monster/liteproblems/503
- AlgoMonster, *739. Daily Temperatures*: https://algo.monster/liteproblems/739
- WalkCCC, *84. Largest Rectangle in Histogram*: https://walkccc.me/LeetCode/problems/84/
- WalkCCC, *496. Next Greater Element I*: https://walkccc.me/LeetCode/problems/496/
- WalkCCC, *85. Maximal Rectangle*: https://walkccc.me/LeetCode/problems/85/
- Houman's Digital Garden, *Monotonic Stack*: https://www.hwendev.com/Data-Structures/Monotonic-Stack
- CodeBricks, *Sum of Subarray Minimums*: https://codebricks.io/blog/sum-of-subarray-minimums
- CSES Problem Set, *Advertisement (1142)*: https://cses.fi/problemset/task/1142/
- GeeksforGeeks, *Stock Span*: https://www.geeksforgeeks.org/dsa/the-stock-span-problem/
- LeetCode, *84. Largest Rectangle in Histogram*: https://leetcode.com/problems/largest-rectangle-in-histogram/
