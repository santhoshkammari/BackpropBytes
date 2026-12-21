# 049 — Binary search

**Part:** Data Structures & Algorithms (Coding Interviews) > Sorting, Binary Search & Intervals > Binary search
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## The idea in one invariant

Binary search keeps a range that is guaranteed to contain the answer and throws away half of it with one comparison at the middle. It works because the data is *monotone*: sorted for an element search, or a predicate that is false for a while and then true forever. After `k` steps at most `n / 2^k` candidates remain, so the loop ends in O(log n) steps (Wikipedia: https://en.wikipedia.org/wiki/Binary_search).

- Time: O(log n) comparisons.
- Space: O(1) iteratively, O(log n) if written recursively.
- The comparison tree has `n + 1` leaves (n elements plus the n+1 gaps), so any comparison-based search needs at least `⌈log2(n + 1)⌉` comparisons in the worst case. Binary search meets that bound up to a constant, which is why it is asymptotically optimal for this problem (Wikipedia).

It also has a long, buggy history: John Mauchly first mentioned it in 1946 in the Moore School Lectures, and the details kept biting people for decades. Knuth: "Although the basic idea of binary search is comparatively straightforward, the details can be surprisingly tricky" (TAOCP Vol. 3, §6.2.1).

## The classic form: closed interval

```python
def search(a, target):
    lo, hi = 0, len(a) - 1        # the answer lives in [lo, hi]
    while lo <= hi:              # while the range is not empty
        mid = (lo + hi) // 2
        if a[mid] == target:
            return mid
        if a[mid] < target:
            lo = mid + 1         # mid is too small: drop it
        else:
            hi = mid - 1         # mid is too big: drop it
    return -1
```

Why each line is what it is:

- `hi = len(a) - 1` and `lo <= hi`: `hi` is *inclusive*, so the range is empty only when `lo > hi`. This form handles `n = 0` for free (`hi = -1`, the loop never runs).
- `mid` is always inside `[lo, hi]`, and both updates move past it by one, so the range strictly shrinks every iteration. That is the termination argument: no infinite loops.
- On equality the answer is returned. The other two branches keep the half that could still contain the target (AlgoMap: https://algomap.io/question-bank/binary-search; NeetCode: https://neetcode.io/solutions/binary-search).

Trace on `a = [-1, 0, 3, 5, 9, 12]`, target `9`:

| step | lo | hi | mid | a[mid] | decision |
|---|---|---|---|---|---|
| 1 | 0 | 5 | 2 | 3 | 3 < 9 → lo = 3 |
| 2 | 3 | 5 | 4 | 9 | equal → return 4 |

Six elements, two probes. The worst case for six is `⌈log2(6 + 1)⌉ = 3`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The candidate range halves after each comparison: 16, then 8, 4, 2, 1. The discarded half is dashed and the kept half is solid, so 16 candidates need at most 5 comparisons.">
<text class="h" x="20" y="22">Each comparison throws away half</text>
<rect class="bxa" x="40" y="40" width="384" height="30"/>
<text class="mono" x="232" y="60" text-anchor="middle">16 candidates</text>
<rect class="bx dash" x="40" y="78" width="192" height="30"/>
<rect class="bxa" x="232" y="78" width="192" height="30"/>
<text class="mono" x="328" y="98" text-anchor="middle">8</text>
<rect class="bx dash" x="232" y="116" width="96" height="30"/>
<rect class="bxa" x="328" y="116" width="96" height="30"/>
<text class="mono" x="376" y="136" text-anchor="middle">4</text>
<rect class="bx dash" x="328" y="154" width="48" height="30"/>
<rect class="bxa" x="376" y="154" width="48" height="30"/>
<text class="mono" x="400" y="174" text-anchor="middle">2</text>
<rect class="bx dash" x="376" y="192" width="24" height="30"/>
<rect class="bxa" x="400" y="192" width="24" height="30"/>
<text class="mono" x="412" y="212" text-anchor="middle">1</text>
<text class="s m" x="20" y="252">after k comparisons at most n / 2^k candidates remain</text>
<text class="s m" x="20" y="276">n = 16 → at most ⌈log2(16 + 1)⌉ = 5 comparisons</text>
</svg>
<figcaption>The dashed half is discarded at each step; the kept half shrinks 16 → 8 → 4 → 2 → 1, which is why the cost is logarithmic.</figcaption>
</figure>

## Lower bound and upper bound: the half-open form

The most reusable version does not search for an element, it searches for a *boundary*. Invariant: every index below `lo` is smaller than `x`, and every index from `hi` on is at least `x`. The loop ends with `lo == hi`, the first index where `a[i] >= x`.

```python
def lower_bound(a, x):
    lo, hi = 0, len(a)        # answer in [lo, hi]; hi may be len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1     # a[mid] can't be the answer
        else:
            hi = mid         # mid may be the answer: keep it
    return lo
```

This is exactly Python's `bisect_left` (https://docs.python.org/3/library/bisect.html). Flip the test to `a[mid] <= x` and you get `bisect_right`, the first index `> x`. Consequences:

- **Count of x** = `bisect_right(x) - bisect_left(x)`.
- **Insertion point**: both are valid places to insert `x`; left keeps `x` before its equals, right after them.
- **Search**: `i = lower_bound(a, x)`; `x` is present iff `i < len(a) and a[i] == x`. This is LeetCode 704 and 35 (search insert position) in one function.

The pure-Python fallback in CPython (`Lib/bisect.py`) is this same `lo < hi` loop over `a[mid] < x`; the imported `bisect` is the C accelerator `_bisect` (https://github.com/python/cpython/blob/main/Lib/bisect.py). `key=` (apply a function before comparing) exists since Python 3.10 (docs).

The same two functions exist everywhere:

- **C++**: `std::lower_bound`, `std::upper_bound`, `std::equal_range`, `std::binary_search`. The range only has to be *partitioned* with respect to `element < value`, not fully sorted (https://en.cppreference.com/w/cpp/algorithm/lower_bound).
- **Java**: `Arrays.binarySearch` returns the index, or `-(insertion point) - 1` when absent, so `~result` is the insertion point. With duplicates it does not promise which equal index you get (https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/util/Arrays.html).
- **NumPy**: `np.searchsorted(a, v, side="left")` is vectorized lower bound (right by default); `np.digitize` does the same for bins (https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html).
- **SciPy**: `scipy.optimize.bisect` is the continuous bisection method for a root of `f(x) = 0`, a different tool with the same halving idea (https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.bisect.html).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="lower_bound of 2 in the array 1, 2, 2, 2, 5. The boxes hold 1, 2, 2, 2, 5 at indexes 0 to 4. Three steps: mid 2 gives 2 which is at least 2 so hi becomes 2; mid 1 gives 2 so hi becomes 1; mid 0 gives 1 which is less than 2 so lo becomes 1. Then lo equals hi equals 1, the first index with value at least 2.">
<text class="h" x="20" y="22">lower_bound([1, 2, 2, 2, 5], 2)</text>
<text class="s m" x="68" y="46" text-anchor="middle">0</text>
<text class="s m" x="124" y="46" text-anchor="middle">1</text>
<text class="s m" x="180" y="46" text-anchor="middle">2</text>
<text class="s m" x="236" y="46" text-anchor="middle">3</text>
<text class="s m" x="292" y="46" text-anchor="middle">4</text>
<rect class="bx" x="40" y="52" width="56" height="32"/>
<text class="mono" x="68" y="73" text-anchor="middle">1</text>
<rect class="bxa" x="96" y="52" width="56" height="32"/>
<text class="mono" x="124" y="73" text-anchor="middle">2</text>
<rect class="bx" x="152" y="52" width="56" height="32"/>
<text class="mono" x="180" y="73" text-anchor="middle">2</text>
<rect class="bx" x="208" y="52" width="56" height="32"/>
<text class="mono" x="236" y="73" text-anchor="middle">2</text>
<rect class="bx" x="264" y="52" width="56" height="32"/>
<text class="mono" x="292" y="73" text-anchor="middle">5</text>
<defs><marker id="t49b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="lo" d="M124,86 V102" marker-end="url(#t49b)"/>
<text class="s ok" x="124" y="118" text-anchor="middle">answer 1</text>
<text class="mono s" x="20" y="146">lo=0 hi=5 mid=2 · a[2]=2 ≥ 2 → hi=2</text>
<text class="mono s" x="20" y="168">lo=0 hi=2 mid=1 · a[1]=2 ≥ 2 → hi=1</text>
<text class="mono s" x="20" y="190">lo=0 hi=1 mid=0 · a[0]=1 &lt; 2 → lo=1</text>
<text class="mono s" x="20" y="212">lo=1 hi=1 → stop</text>
<text class="s m" x="20" y="238">the returned index is the first a[i] ≥ 2, not any 2</text>
</svg>
<figcaption>The kept index can be the answer, so the left side moves by one but the right side lands exactly on mid; the two pointers meet at the boundary.</figcaption>
</figure>

## Off-by-one and boundary pitfalls

Binary search compiles and runs even when it is wrong, which is why the bugs are famous.

1. **Mid overflow.** `(lo + hi) // 2` overflows a fixed-width int when both are near the type's maximum. Use `lo + (hi - lo) // 2`. This exact bug lived in `java.util.Arrays.binarySearch` for about nine years until Joshua Bloch reported it in 2006 (Bloch, "Extra, Extra - Read All About It: Nearly All Binary Searches and Mergesorts are Broken": https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/). Python integers are arbitrary precision, so it cannot overflow here, but the habit matters in C, C++, Java, Go and Rust.
2. **Mixing invariants.** `while lo <= hi` (inclusive) and `while lo < hi` (half-open) need different updates. In the inclusive form both sides move by one. In the half-open form exactly one side keeps `mid`.
3. **`lo = mid` with `hi = lo + 1`.** If `mid == lo`, the range never shrinks: infinite loop. Always `lo = mid + 1` on the left, or prove the shrink.
4. **`hi = mid - 1` in the half-open form.** `hi` is exclusive, so `mid - 1` skips a candidate.
5. **Wrong return value.** The half-open form returns `lo == hi`; the inclusive form returns `mid` on a hit and a sentinel after the loop. Returning `lo - 1` from a half-open search is off by one for the first element.
6. **Missing target.** `lower_bound` may return `len(a)`. Check `i < len(a)` before `a[i] == x`.
7. **Empty input and negative values** need no special cases if the invariant is right: `hi = -1` or `hi = 0` makes the loop dead, and comparisons work on any ordered type.
8. **Non-monotone data.** Binary search does not crash on unsorted input; it silently returns a wrong answer. That is the worst failure mode, so assert sortedness in tests.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Two templates side by side. Top: while lo is at most hi, an inclusive range used to find one element, where both sides move past mid. Bottom: while lo is less than hi, a half-open range used to find a boundary, where the true side keeps mid.">
<text class="h" x="20" y="22">Two templates, never mixed</text>
<rect class="bx" x="20" y="34" width="440" height="108" rx="8"/>
<text class="h" x="36" y="58">while lo &lt;= hi · inclusive [lo, hi] · find an element</text>
<text class="mono s" x="36" y="82">if a[mid] &lt; x:   lo = mid + 1</text>
<text class="mono s" x="36" y="102">elif a[mid] &gt; x: hi = mid - 1</text>
<text class="mono s" x="36" y="122">else: return mid            # found</text>
<rect class="bx" x="20" y="158" width="440" height="108" rx="8"/>
<text class="h" x="36" y="182">while lo &lt; hi · half-open [lo, hi) · find a boundary</text>
<text class="mono s" x="36" y="206">if ok(mid):  hi = mid       # keep mid</text>
<text class="mono s" x="36" y="226">else:        lo = mid + 1   # drop mid</text>
<text class="mono s" x="36" y="246">return lo                  # lo == hi</text>
<text class="s m" x="20" y="292">the invariant decides the updates; copying one line into the other form is the classic bug</text>
</svg>
<figcaption>The inclusive form returns as soon as it finds the element; the half-open form converges on the boundary and must keep mid on the side that can still hold it.</figcaption>
</figure>

## Searching a 2D matrix

When every row is sorted and each row starts after the previous row ends, the matrix is a sorted array wrapped in rows: flatten index `i` to `(i // cols, i % cols)` and run one search in O(log(rows · cols)) (LeetCode 74; AlgoMap: https://algomap.io/question-bank/search-a-2d-matrix).

```python
def search_matrix(m, target):
    rows, cols = len(m), len(m[0])
    lo, hi = 0, rows * cols
    while lo < hi:
        mid = (lo + hi) // 2
        v = m[mid // cols][mid % cols]
        if v < target:
            lo = mid + 1
        elif v > target:
            hi = mid
        else:
            return True
    return False
```

If only rows and columns are each sorted (LeetCode 240), flattening is wrong. Start at the top-right corner: it is the largest value of its row and the smallest of its column, so one comparison eliminates a whole row or column. That gives O(rows + cols) (https://walkccc.me/LeetCode/problems/240/).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A 3 by 4 matrix with values 1, 3, 5, 7, 10, 11, 16, 20, 23, 30, 34, 60 and flat indexes 0 to 11 written in each cell. Flat index 5 maps to row 1 and column 1, which holds 11, because 5 divided by 4 is 1 and 5 modulo 4 is 1.">
<text class="h" x="20" y="22">Flatten the matrix</text>
<rect class="bx" x="60" y="44" width="240" height="108"/>
<path class="ln" d="M120,44 V152 M180,44 V152 M240,44 V152 M60,80 H300 M60,116 H300"/>
<text class="s m" x="66" y="58">0</text><text class="mono" x="90" y="70" text-anchor="middle">1</text>
<text class="s m" x="126" y="58">1</text><text class="mono" x="150" y="70" text-anchor="middle">3</text>
<text class="s m" x="186" y="58">2</text><text class="mono" x="210" y="70" text-anchor="middle">5</text>
<text class="s m" x="246" y="58">3</text><text class="mono" x="270" y="70" text-anchor="middle">7</text>
<text class="s m" x="66" y="94">4</text><text class="mono" x="90" y="106" text-anchor="middle">10</text>
<rect class="bxa" x="120" y="80" width="60" height="36"/>
<text class="s m" x="126" y="94">5</text><text class="mono" x="150" y="106" text-anchor="middle">11</text>
<text class="s m" x="186" y="94">6</text><text class="mono" x="210" y="106" text-anchor="middle">16</text>
<text class="s m" x="246" y="94">7</text><text class="mono" x="270" y="106" text-anchor="middle">20</text>
<text class="s m" x="66" y="130">8</text><text class="mono" x="90" y="142" text-anchor="middle">23</text>
<text class="s m" x="126" y="130">9</text><text class="mono" x="150" y="142" text-anchor="middle">30</text>
<text class="s m" x="186" y="130">10</text><text class="mono" x="210" y="142" text-anchor="middle">34</text>
<text class="s m" x="246" y="130">11</text><text class="mono" x="270" y="142" text-anchor="middle">60</text>
<text class="mono s" x="316" y="90">mid = 5</text>
<text class="mono s" x="316" y="112">row = 5 // 4 = 1</text>
<text class="mono s" x="316" y="134">col = 5 % 4 = 1</text>
<text class="s m" x="20" y="180">one index i covers the whole matrix:</text>
<text class="s m" x="20" y="202">i ↔ (i // cols, i % cols), so the search is O(log(rows · cols))</text>
</svg>
<figcaption>A row-major flattening turns the sorted matrix into one sorted array; only the index arithmetic changes.</figcaption>
</figure>

## Peak finding

A peak is an element larger than its neighbors (the ends have one neighbor). The array is not sorted, but the *slope* is monotone in a useful way: if `nums[mid] < nums[mid + 1]` the sequence is rising at mid, so some peak must exist to the right; otherwise a peak exists at mid or to the left. Repeat halving: O(log n) (MIT 6.006 Lecture 1: https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/mit6_006f11_lec01/).

```python
def peak(nums):
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < nums[mid + 1]:
            lo = mid + 1     # rising: a peak is to the right
        else:
            hi = mid         # falling: mid is a candidate
    return lo
```

The invariant is "a peak exists in `[lo, hi]`": it holds at the start (the global max is a peak) and each half keeps one. `mid + 1` is safe because `mid < hi` inside the loop. LeetCode 162 and 852 are this exact code.

The 2D version (LeetCode 1901): take the middle row, find its maximum column, compare with the cells above and below, and move the row range toward the larger neighbor. The maximum of a row is a peak in that row, so the same slope argument applies vertically. O(rows · log cols) or O(cols · log rows) depending on the orientation (https://walkccc.me/LeetCode/problems/1901/).

## Rotated sorted array

`[4, 5, 6, 7, 0, 1, 2]` is sorted and then rotated: two sorted runs, with the minimum at the seam. At any `mid`, *at least one* of the halves `[lo, mid]` and `[mid, hi]` is sorted. Check which one, then test whether the target lies inside its value range (AlgoMap: https://algomap.io/question-bank/search-in-rotated-sorted-array; https://walkccc.me/LeetCode/problems/33/).

```python
def search_rotated(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[lo] <= nums[mid]:              # left half sorted
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:                                  # right half sorted
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1
```

- `nums[lo] <= nums[mid]`, with `<=`, because when `lo == mid` the half is one element and counts as sorted.
- Each step still discards half, so O(log n).
- With duplicates (LeetCode 81) the test can be undecidable: `nums[lo] == nums[mid] == nums[hi]`. Shrink `lo += 1, hi -= 1` and accept O(n) worst case (https://walkccc.me/LeetCode/problems/81/).

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Searching 0 in the rotated array 4, 5, 6, 7, 0, 1, 2. First mid is index 3 with value 7. Since 4 is at most 7, the left half is sorted, and 0 is not between 4 and 7, so lo moves to 4. Next mid is index 5 with value 1. The right half 1, 2 is sorted and 0 is below 1, so hi moves to 5. Finally mid is index 4 with value 0 and the target is found.">
<text class="h" x="20" y="22">Search 0 in a rotated array</text>
<rect class="bx" x="40" y="44" width="50" height="32"/>
<text class="mono" x="65" y="65" text-anchor="middle">4</text>
<rect class="bx" x="90" y="44" width="50" height="32"/>
<text class="mono" x="115" y="65" text-anchor="middle">5</text>
<rect class="bx" x="140" y="44" width="50" height="32"/>
<text class="mono" x="165" y="65" text-anchor="middle">6</text>
<rect class="bxa" x="190" y="44" width="50" height="32"/>
<text class="mono" x="215" y="65" text-anchor="middle">7</text>
<rect class="bx" x="240" y="44" width="50" height="32"/>
<text class="mono" x="265" y="65" text-anchor="middle">0</text>
<rect class="bx" x="290" y="44" width="50" height="32"/>
<text class="mono" x="315" y="65" text-anchor="middle">1</text>
<rect class="bx" x="340" y="44" width="50" height="32"/>
<text class="mono" x="365" y="65" text-anchor="middle">2</text>
<text class="s m" x="65" y="90" text-anchor="middle">0</text>
<text class="s m" x="115" y="90" text-anchor="middle">1</text>
<text class="s m" x="165" y="90" text-anchor="middle">2</text>
<text class="s m" x="215" y="90" text-anchor="middle">3</text>
<text class="s m" x="265" y="90" text-anchor="middle">4</text>
<text class="s m" x="315" y="90" text-anchor="middle">5</text>
<text class="s m" x="365" y="90" text-anchor="middle">6</text>
<path class="la" d="M40,100 H240"/>
<text class="s ac" x="140" y="116" text-anchor="middle">sorted run 4..7</text>
<path class="ln" d="M240,100 H390"/>
<text class="s m" x="315" y="116" text-anchor="middle">sorted run 0..2</text>
<text class="mono s" x="20" y="142">mid=3 (7): nums[lo]=4 ≤ 7 → left half sorted</text>
<text class="mono s" x="20" y="160">0 ∉ [4, 7) → lo = 4</text>
<rect class="bx dash" x="40" y="186" width="200" height="32"/>
<rect class="bx" x="240" y="186" width="50" height="32"/>
<text class="mono" x="265" y="207" text-anchor="middle">0</text>
<rect class="bxa" x="290" y="186" width="50" height="32"/>
<text class="mono" x="315" y="207" text-anchor="middle">1</text>
<rect class="bx" x="340" y="186" width="50" height="32"/>
<text class="mono" x="365" y="207" text-anchor="middle">2</text>
<text class="mono s" x="20" y="242">mid=5 (1): right half 1..2 sorted; 0 &lt; 1 → hi = 5</text>
<text class="mono s ok" x="20" y="264">mid=4 (0): equal → return 4</text>
<text class="s m" x="20" y="286">one half is always sorted: test it first</text>
</svg>
<figcaption>The rotation seam splits the array into two sorted runs; each step identifies the sorted half and decides whether the target can be in it.</figcaption>
</figure>

## Find the minimum in a rotated array

The minimum sits at the seam, the only place where the order drops. Compare `nums[mid]` with `nums[hi]`:

```python
def find_min(nums):
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] > nums[hi]:
            lo = mid + 1     # min is strictly right of mid
        else:
            hi = mid         # min is mid or left
    return nums[lo]
```

- If the array is not rotated, `nums[mid] <= nums[hi]` always, `hi` keeps sliding to `mid`, and the answer is index 0.
- Compare against `nums[hi]`, not `nums[lo]`: `nums[hi]` is what tells you whether the descending step is to the right.
- With duplicates (LeetCode 154), `nums[mid] == nums[hi]` is ambiguous; `hi -= 1` is safe and gives O(n) worst case (https://walkccc.me/LeetCode/problems/154/).
- LeetCode 153: https://walkccc.me/LeetCode/problems/153/.

## Binary search on the answer

The most useful pattern in practice. The array is replaced by a *range of candidate answers*, and the comparison by a predicate `feasible(x)` that is monotone: false for small x, true from some threshold on (for a minimization). Then binary search finds the threshold. The array does not have to exist, which is why the range can be huge.

```python
def min_feasible(lo, hi, feasible):
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(mid):
            hi = mid         # mid works; a smaller one may too
        else:
            lo = mid + 1     # mid fails; everything below fails
    return lo
```

You must guarantee that `hi` is feasible (or handle the boundary after the loop), and that `feasible` is truly monotone. This is the same `lo < hi` template as lower_bound, with `ok()` as the comparison (USACO Guide: https://usaco.guide/silver/binary-search; cp-algorithms: https://cp-algorithms.com/num_methods/binary_search.html).

**Koko eating bananas (875).** Find the smallest speed `k` that finishes all piles within `h` hours. `hours(k) = Σ ⌈pile / k⌉` is non-increasing in k, so `hours(k) <= h` is monotone. Range: 1 to `max(piles)` (at max speed each pile takes one hour, which is always within h? not always, but the problem guarantees a solution; the check at `hi` is the boundary case to watch) (AlgoMap: https://algomap.io/question-bank/koko-eating-bananas; https://walkccc.me/LeetCode/problems/875/).

```python
def min_eating_speed(piles, h):
    def ok(k):
        return sum((p + k - 1) // k for p in piles) <= h
    lo, hi = 1, max(piles)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo
```

**Ship packages within D days (1011).** The capacity must be at least the heaviest package and at most the total weight, and "can ship with capacity c" is monotone. This one has a clear feasible `hi` (https://walkccc.me/LeetCode/problems/1011/).

```python
def ship_within_days(weights, days):
    def ok(cap):
        used, load = 1, 0
        for w in weights:
            if load + w > cap:
                used, load = used + 1, w
            else:
                load += w
        return used <= days
    lo, hi = max(weights), sum(weights)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo
```

**Split array largest sum (410)** uses the same predicate shape: minimize the largest part when splitting into k parts; `parts(cap) <= k` is monotone (https://walkccc.me/LeetCode/problems/410/).

Other members of the family: 1283 (smallest divisor), 2187 (minimum time to complete trips), 278 (first bad version: the predicate is given), 875, 1011, 410. Even the median of two sorted arrays (4) is a binary search over a partition index, O(log min(m, n)) (https://walkccc.me/LeetCode/problems/4/).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A step function over speed k from 1 to 11: feasible is false up to 3 and true from 4 on. The first true value, 4, is the answer. Binary search keeps the invariant that the answer lies between lo and hi.">
<text class="h" x="20" y="22">Binary search on the answer (Koko, piles 3 6 7 11, h = 8)</text>
<path class="ln" d="M60,190 H440"/>
<path class="lw" d="M60,190 H174"/>
<path class="lo" d="M174,190 V90 H440"/>
<text class="s m" x="52" y="194" text-anchor="end">false</text>
<text class="s m" x="52" y="94" text-anchor="end">true</text>
<text class="s m" x="60" y="210" text-anchor="middle">1</text>
<text class="s m" x="98" y="210" text-anchor="middle">2</text>
<text class="s m" x="136" y="210" text-anchor="middle">3</text>
<text class="s m" x="174" y="210" text-anchor="middle">4</text>
<text class="s m" x="212" y="210" text-anchor="middle">5</text>
<text class="s m" x="250" y="210" text-anchor="middle">6</text>
<text class="s m" x="288" y="210" text-anchor="middle">7</text>
<text class="s m" x="326" y="210" text-anchor="middle">8</text>
<text class="s m" x="364" y="210" text-anchor="middle">9</text>
<text class="s m" x="402" y="210" text-anchor="middle">10</text>
<text class="s m" x="440" y="210" text-anchor="middle">11</text>
<text class="s m" x="250" y="232" text-anchor="middle">speed k</text>
<defs><marker id="t49e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="lo dash" d="M174,84 V54" marker-end="url(#t49e)"/>
<text class="s ok" x="174" y="46" text-anchor="middle">first true = 4</text>
<text class="s m" x="20" y="254">ok(k) is false up to 3, true from 4: the predicate is monotone, so binary search can find the edge</text>
</svg>
<figcaption>The answer is the first value where the predicate flips; the search never needs the values in between, only the flip point.</figcaption>
</figure>

## Which template to use

- **One element in a sorted array**: inclusive `lo <= hi`, return mid.
- **First/last position, insertion point, count**: half-open `lo < hi` lower/upper bound.
- **Monotone predicate over a numeric range**: half-open `lo < hi` with `hi = mid`, return `lo`.
- **Huge answer space** (up to 10^18): binary search on the value, about 60 steps.
- **Continuous**: bisection on a function (`scipy.optimize.bisect`), or ternary search for a unimodal function.

Variants worth knowing: *exponential search* (find a bound by doubling, then binary search: O(log i) for an answer at position i), *interpolation search* (guess the position from the values: O(log log n) average on uniform data, O(n) worst case), and *fractional cascading* (search the same value in many sorted lists in O(log n + k)). All are covered by the Wikipedia article.

## Complexity

| structure | time | space |
|---|---|---|
| classic search | O(log n) | O(1) |
| lower/upper bound | O(log n) | O(1) |
| 2D matrix (flattened) | O(log(rows · cols)) | O(1) |
| peak finding | O(log n) | O(1) |
| rotated search | O(log n), O(n) with duplicates | O(1) |
| binary search on the answer | O(log(range) · cost of ok) | O(1) |

`n = 10^9` needs about 30 probes; `n = 10^18` about 60. The cost of `ok` is what often dominates, which is why the predicate is kept cheap.

## Problems

| problem | what it adds |
|---|---|
| 704 Binary Search | the classic loop |
| 35 Search Insert Position | lower bound |
| 34 First and Last Position | lower + upper bound |
| 74 Search a 2D Matrix | flattening |
| 240 Search a 2D Matrix II | staircase elimination |
| 162 Find Peak Element | slope search on unsorted data |
| 1901 Find a Peak Element II | 2D peak |
| 33 / 81 Search in Rotated Sorted Array | sorted half + duplicates |
| 153 / 154 Find Minimum in Rotated Sorted Array | compare with hi |
| 875 Koko Eating Bananas | binary search on the answer |
| 1011 Capacity To Ship Packages | predicate counting |
| 410 Split Array Largest Sum | same shape, different story |
| 4 Median of Two Sorted Arrays | search a partition |
| 278 First Bad Version | given monotone predicate |

## Sources

- Wikipedia, Binary search: https://en.wikipedia.org/wiki/Binary_search (history, comparison tree, variants)
- Python `bisect` docs: https://docs.python.org/3/library/bisect.html and CPython `Lib/bisect.py`: https://github.com/python/cpython/blob/main/Lib/bisect.py
- cppreference, `std::lower_bound`: https://en.cppreference.com/w/cpp/algorithm/lower_bound
- Oracle Java 21, `java.util.Arrays`: https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/util/Arrays.html
- Joshua Bloch, on the mid overflow: https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/
- cp-algorithms, Binary search: https://cp-algorithms.com/num_methods/binary_search.html
- USACO Guide, Binary Search: https://usaco.guide/silver/binary-search
- MIT 6.006 Lecture 1 (peak finding): https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/mit6_006f11_lec01/
- Khan Academy, Binary search: https://www.khanacademy.org/computing/computer-science/algorithms/binary-search/a/binary-search
- AlgoMap question bank: https://algomap.io/question-bank/binary-search, https://algomap.io/question-bank/search-a-2d-matrix, https://algomap.io/question-bank/find-peak-element, https://algomap.io/question-bank/search-in-rotated-sorted-array, https://algomap.io/question-bank/find-minimum-in-rotated-sorted-array, https://algomap.io/question-bank/koko-eating-bananas
- NeetCode solutions: https://neetcode.io/solutions/binary-search, https://neetcode.io/solutions/find-minimum-in-rotated-sorted-array
- walkccc LeetCode solutions: 34 https://walkccc.me/LeetCode/problems/34/, 74 https://walkccc.me/LeetCode/problems/74/, 162 https://walkccc.me/LeetCode/problems/162/, 33 https://walkccc.me/LeetCode/problems/33/, 153 https://walkccc.me/LeetCode/problems/153/, 875 https://walkccc.me/LeetCode/problems/875/, 410 https://walkccc.me/LeetCode/problems/410/, 4 https://walkccc.me/LeetCode/problems/4/, 240 https://walkccc.me/LeetCode/problems/240/, 1901 https://walkccc.me/LeetCode/problems/1901/, 81 https://walkccc.me/LeetCode/problems/81/, 154 https://walkccc.me/LeetCode/problems/154/
- NumPy `searchsorted`: https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html
- SciPy `optimize.bisect`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.bisect.html
- Topcoder, Binary Search: https://www.topcoder.com/thrive/articles/Binary%20Search
