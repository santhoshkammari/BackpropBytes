# Sorting, searching, intervals, trees & heaps

The half of the interview where the structure is chosen for you by a bound: n log n sorts, log n searches, ordered intervals, and the two logarithmic shapes trees and heaps.

### 1. Quicksort, mergesort or heapsort: how do you choose?

**Answer.** Quicksort has the best constants and cache behavior on average but O(n²) worst case and is not stable. Mergesort is stable and always O(n log n) but needs O(n) extra space. Heapsort is in-place and always O(n log n) but slower in practice because of cache misses, and it is not stable. Pick by the binding constraint: stability or linked lists → mergesort, hard worst-case bound with no scratch memory → heapsort, everything else → quicksort (randomized or median-of-three).

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 2. Why is Python's `sorted` stable, and what is its worst case?

**Answer.** CPython uses Timsort, a hybrid of merge sort and insertion sort that detects natural runs and merges them. Merging only takes from the right run when it is strictly smaller, so equal keys keep their input order: stable. The worst case is O(n log n) time and O(n) space for the merge buffer; on partly sorted data it is much closer to O(n).

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 3. When can you sort in linear time?

**Answer.** When the keys are small integers (or fixed-width) so you can index by value instead of comparing: counting sort counts occurrences and rebuilds in O(n + k), and radix sort does stable counting passes per digit in O(d(n + k)). Comparison sorts cannot beat Ω(n log n) on arbitrary inputs, because n! orderings need log₂(n!) ≈ n log n comparisons.

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 4. State the binary search invariant and the template you trust.

**Answer.** Keep `lo` and `hi` such that the answer is inside `[lo, hi]`. With `while lo < hi`, `mid = (lo + hi) // 2`, if `pred(mid)` is true then `hi = mid` (mid is a candidate or the answer is left), else `lo = mid + 1`. The loop ends with `lo == hi`, the first index where the predicate is true. `mid` rounds down, which is why the `lo = mid + 1` branch cannot loop forever.

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Nine boolean cells: four false then five true. Binary search keeps lo and hi around the boundary, tests mid, and on true moves hi to mid, on false moves lo past mid. It ends at the first true.">
<defs><marker id="ib04a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="24" y="26">Binary search: first true</text>
<g>
<rect class="bx" x="30" y="44" width="40" height="36"/><text class="s mono" x="50" y="67" text-anchor="middle">F</text>
<rect class="bx" x="74" y="44" width="40" height="36"/><text class="s mono" x="94" y="67" text-anchor="middle">F</text>
<rect class="bx" x="118" y="44" width="40" height="36"/><text class="s mono" x="138" y="67" text-anchor="middle">F</text>
<rect class="bx" x="162" y="44" width="40" height="36"/><text class="s mono" x="182" y="67" text-anchor="middle">F</text>
<rect class="bxa" x="206" y="44" width="40" height="36"/><text class="s mono" x="226" y="67" text-anchor="middle">T</text>
<rect class="bxo" x="250" y="44" width="40" height="36"/><text class="s mono" x="270" y="67" text-anchor="middle">T</text>
<rect class="bxo" x="294" y="44" width="40" height="36"/><text class="s mono" x="314" y="67" text-anchor="middle">T</text>
<rect class="bxo" x="338" y="44" width="40" height="36"/><text class="s mono" x="358" y="67" text-anchor="middle">T</text>
<rect class="bxo" x="382" y="44" width="40" height="36"/><text class="s mono" x="402" y="67" text-anchor="middle">T</text>
</g>
<text class="s m" x="30" y="100">lo</text>
<text class="s m" x="206" y="100">mid</text>
<text class="s m" x="382" y="100">hi</text>
<path class="ln dash" d="M50,104 V118 H402 V104" marker-end="url(#ib04a)"/>
<text class="s mono" x="30" y="140">while lo &lt; hi:</text>
<text class="s mono" x="30" y="158">    mid = (lo + hi) // 2</text>
<text class="s mono" x="30" y="176">    if P(mid): hi = mid      # T: answer is mid or left</text>
<text class="s mono" x="30" y="194">    else:      lo = mid + 1  # F: drop mid and left</text>
<text class="s m" x="30" y="220">P is monotone: false ... false true ... true. The loop stops at lo == hi.</text>
</svg>
<figcaption>The predicate flips once; binary search only ever moves the boundary inward, in log₂ n steps.</figcaption>
</figure>

### 5. `bisect_left` versus `bisect_right`: what is the difference?

**Answer.** `bisect_left(a, x)` returns the first index where `x` could be inserted, i.e. the leftmost position of existing equal values; `bisect_right` returns the position after all equal values. For distinct values they agree. Use `left` for lower bounds and "first ≥ x", `right` for upper bounds and "first > x"; the count of x in a sorted list is `right - left`.

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 6. Binary search on the answer: how do you know the check is monotone?

**Answer.** The check must satisfy "if k works, every k′ on one side also works", so the feasible set is a prefix or suffix. Prove it from the problem: faster eating speed never needs more hours; a larger capacity never needs more trips; a longer distance limit never needs more stops. Then binary search over the answer range with the `first true` template, costing O(log(range) · check). If you cannot prove monotonicity, the approach is invalid.

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 7. Search in a rotated sorted array: what do you compare?

**Answer.** At `mid`, one of the two halves `[lo, mid]` or `[mid, hi]` is still sorted. Compare `a[lo] <= a[mid]` to find which, then check whether the target lies inside that sorted half's value range: if yes search there, else search the other half. O(log n) time; the key is using values, not indices, to decide the side.

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 8. Median of two sorted arrays: what does the partition search?

**Answer.** Binary search how many elements `i` come from the shorter array into the left half; the rest is `j = (m + n + 1) // 2 - i` from the longer one. The partition is correct when `A[i-1] <= B[j]` and `B[j-1] <= A[i]` (using ±infinity at the edges). If `A[i-1] > B[j]`, take fewer from A; else take more. O(log min(m, n)) time and O(1) space, and the median is the max of the left half (or the average of the two middle values).

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 9. Merge intervals: what do you sort by, and what do you compare?

**Answer.** Sort by start. Walk the intervals keeping the current merged one: if the next start is ≤ the current end, extend the end to the max of the two ends; otherwise emit the current one and start a new one. Sorting dominates at O(n log n); the merge itself is O(n). The same skeleton solves insert-interval (merge the new one into the sorted list) and meeting rooms (sort starts and ends separately and sweep).

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 10. Minimum meeting rooms: why a sweep line works?

**Answer.** Sort the start times and the end times separately. Walk the starts with a pointer into the ends: when a start is before the earliest end, you need a new room; when a meeting ends, reuse that room. The maximum number of simultaneously busy rooms is the answer, O(n log n) for the sorts. With a heap of end times you get the same result by keeping the earliest free room on top.

**Explained in:** [Sorting, binary search & intervals](../parts/02-data-structures-algorithms-coding-interviews.html#sorting-binary-search-intervals)

### 11. Why is a BST's in-order traversal sorted, and what is its search cost?

**Answer.** In-order visits left subtree, node, right subtree, and the BST invariant says everything on the left is smaller and everything on the right is larger, so the visit order is increasing. Search, insert and delete cost O(h) where h is the height: O(log n) when balanced, O(n) in the worst case of a sorted insertion order. That worst case is why balanced trees (AVL, red-black) exist.

**Explained in:** [Trees, tries & heaps](../parts/02-data-structures-algorithms-coding-interviews.html#trees-tries-heaps)

### 12. When is a trie the right structure, and what does it cost?

**Answer.** When you need prefix queries over strings: autocomplete, spell check, word search on a board, or "does any word start with this prefix". Each node is a character edge; lookup and insert cost O(length of the word) regardless of how many words are stored. The price is space, since each node may hold a whole alphabet of children; a dict of children or a compressed radix tree keeps it manageable.

**Explained in:** [Trees, tries & heaps](../parts/02-data-structures-algorithms-coding-interviews.html#trees-tries-heaps)

### 13. Why is `heapify` O(n) when sorting is O(n log n)?

**Answer.** `heapify` sifts down only the internal nodes, and a node at height h costs at most h swaps. Summing over levels gives at most n·(1/2 + 2/4 + 3/8 + …) = O(n), because most nodes are near the leaves and cost almost nothing. Heapsort then does n extractions of O(log n) each, which is what makes it O(n log n); building the heap is the cheap part.

**Explained in:** [Trees, tries & heaps](../parts/02-data-structures-algorithms-coding-interviews.html#trees-tries-heaps)

### 14. K largest elements: why a min-heap of size k?

**Answer.** Keep a min-heap with the k largest seen so far. For each element, push it and pop the smallest if the heap exceeds k; the root is then the smallest of the survivors, i.e. the threshold for the k-th largest. Time O(n log k), space O(k), which beats sorting (O(n log n)) when k is small and, unlike quickselect, works on a stream. Quickselect is O(n) expected but needs the whole array.

**Explained in:** [Trees, tries & heaps](../parts/02-data-structures-algorithms-coding-interviews.html#trees-tries-heaps)

### 15. Merge k sorted lists: what goes in the heap?

**Answer.** One node per list: the current head. Pop the smallest head, append it to the result, and push its successor from the same list. The heap never holds more than k items, so each of the N nodes costs O(log k): O(N log k) time and O(k) space. Pushing every node at once also works but uses O(N) space and O(N log N) time.

**Explained in:** [Trees, tries & heaps](../parts/02-data-structures-algorithms-coding-interviews.html#trees-tries-heaps)

### 16. Running median from a stream: state the two invariants.

**Answer.** Keep a max-heap `low` with the smaller half and a min-heap `high` with the larger half. Invariants: every value in `low` ≤ every value in `high` (order), and `len(low)` is `len(high)` or one more (size). On insert, push into one heap, move its top to the other if the size or order breaks, then read the median from the tops. O(log n) per insert, O(1) per query.

**Explained in:** [Trees, tries & heaps](../parts/02-data-structures-algorithms-coding-interviews.html#trees-tries-heaps)
