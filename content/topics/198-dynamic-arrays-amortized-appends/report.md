# 198 — Dynamic arrays and amortized appends

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **dynamic array** is "a random access, variable-size list data structure that allows elements to be added or removed" — the structure behind Python's `list`, Java's `ArrayList`, C++'s `std::vector`. The single question this item answers is: *why is `append` O(1) when the occasional resize looks like it takes O(n)?* The answer is **amortized analysis**, and the proof is a **geometric series**.

### Two sizes, one structure

A dynamic array has two numbers that are easy to confuse:
- **logical size** (length) — "the number of elements used by the dynamic array contents"
- **physical size** (capacity) — "the size of the underlying array," i.e. "the maximum possible size without relocating data."

You append into the reserved space between logical size and capacity. When logical size hits capacity, the next append triggers a resize: allocate a bigger array, copy all existing elements, write the new one. The copy is O(n) for that one append. That is the whole problem.

### Why it is amortized O(1) anyway: geometric expansion

The fix is to **over-allocate**. Instead of growing by 1, the array grows by a constant factor (the *growth factor*, usually a ≈ 2 in textbooks). The key insight: **the capacities form a geometric progression.** After n appends, the total cost of all the resizes is the sum of a geometric series:

1 + 2 + 4 + 8 + … + 2^(log n) = 2·(2^(log n) − 1) ≈ 2n = O(n).

Add the O(1) cost of each of the n normal appends, and the total is still O(n), so the **average (amortized) cost per append is O(1)**. The Wikipedia article states it precisely: "As *n* elements are inserted, the capacities form a geometric progression. Expanding the array by any constant proportion *a* ensures that inserting *n* elements takes O(*n*) time overall, meaning that each insertion takes amortized constant time." The dynamic-array article adds the space side of the trade-off: for growth factor *a*, "the average time per insertion is about *a*/(*a*−1)" but "the number of wasted cells is bounded above by (*a*−1)*n*" — so a larger factor wastes more memory but the time is still amortized constant; textbooks use *a* = 2 for clean analysis.

The **naive counterexample** is important to keep in mind: "Naïve resizable arrays — also called 'the worst implementation' — keep the allocated size exactly big enough for all the data it contains, perhaps by calling realloc for each and every item added to the array. They don't waste any memory, but appending to the end of the array always takes Θ(*n*) time." So the amortized O(1) is *not* free — it is bought by wasting up to O(n) memory. That is the space-time trade-off you will name when you say "a dynamic array is O(1) amortized."

### Hysteresis: shrinking without thrashing

Growing is easy; shrinking is where the subtle bug hides. If the array shrinks by the same factor it grew by, a pattern of append/pop/append/pop will resize forever (grow, shrink, grow, shrink — O(n) work every time). The fix is **hysteresis**: shrink only when size drops below a threshold *strictly smaller than 1/a* of the capacity, creating a "stable band." The dynamic-array article: "the threshold must be strictly smaller than 1/*a* in order to provide hysteresis (provide a stable band to avoid repeatedly growing and shrinking) and support mixed sequences of insertions and removals with amortized constant cost."

### The real code: CPython's ~1.125 factor

The textbook says "double it," but real Python does not double. The CPython source (`Objects/listobject.c`, `py_list_resize`) over-allocates by the formula:

```
new_allocated = newsize + (newsize >> 3) + 6      # 1/8 of size, padded to multiple of 4
```

`newsize >> 3` is `newsize // 8`, so the growth factor is **~1.125**, not 2.0. The code comments literally spell out the growth pattern: **"0, 4, 8, 16, 24, 32, 40, 52, 64, 76, ..."** — a ~1.125× growth with alignment padding, not a pure doubling. And the *reason* is documented in a comment: "The over-allocation is mild, but is enough to give linear-time amortized behavior over a long sequence of appends()." The shrinking side implements hysteresis: "Do not overallocate if the new size is closer to overallocated size than to the old size" — so Python keeps the slack buffer rather than reallocating smaller, avoiding the grow/shrink thrash. The fast path (append into existing slack) is "a few instructions"; only the slow path (no slack) reallocates. This is the theory (geometric series) and the method (amortized analysis) made concrete.

## Deep reads

### Source 1: Wikipedia — "Dynamic array"
**URL:** https://en.wikipedia.org/wiki/Dynamic_array
- "a dynamic array... is a random access, variable-size list data structure that allows elements to be added or removed."
- "The number of elements used by the dynamic array contents is its *logical size* or *length*, while the size of the underlying array is called the dynamic array's *physical size* or *capacity*."
- "To avoid incurring the cost of resizing many times, dynamic arrays resize by a large amount, such as doubling in size."
- "As *n* elements are inserted, the capacities form a geometric progression... Expanding the array by any constant proportion *a* ensures that inserting *n* elements takes O(*n*) time overall, meaning that each insertion takes amortized constant time."
- "For growth factor *a*, the average time per insertion operation is about *a*/(*a*−1), while the number of wasted cells is bounded above by (*a*−1)*n*."
- Growth-factor table: Python PyListObject ≈ 1.125 (n + (n >> 3)); Java ArrayList = 1.5; Rust Vec = 2; Go slices = 1.25–2.
- "Naïve resizable arrays... keep the allocated size exactly big enough... appending to the end of the array always takes Θ(*n*) time."
- "In languages like Python or Java... the dynamic array generally will not store the actual data, but rather it will store references... the many advantages of the cache-friendliness of this data structure are lost."

### Source 2: Wikipedia — "Amortized analysis"
**URL:** https://en.wikipedia.org/wiki/Amortized_analysis
- "Aggregate analysis determines the upper bound T(*n*) on the total cost of a sequence of *n* operations, then calculates the amortized cost to be T(*n*) / *n*."
- "The accounting method... assigns to each operation an *amortized cost* which may differ from its actual cost... Because the credit is required to be non-negative, the amortized cost is an upper bound on the actual cost."
- "The potential method... where the saved credit is computed as a function (the 'potential') of the state of the data structure. The amortized cost is the immediate cost plus the change in potential."
- **Dynamic array example:** "the times for steps that scale the array add in a geometric series... the constant times for each remaining push also add to [n]. Therefore the average time per push operation is [O(1)]."
- "Dynamic arrays are a common example when teaching amortized analysis."

### Source 3: CPython Objects/listobject.c
**URL:** https://raw.githubusercontent.com/python/cpython/main/Objects/listobject.c
- Growth formula: `new_allocated = ((size_t)newsize + (newsize >> 3) + 6) & ~(size_t)3;`
- Comment: "The over-allocation is mild, but is enough to give linear-time amortized behavior over a long sequence of appends()."
- Comment: "The growth pattern is: 0, 4, 8, 16, 24, 32, 40, 52, 64, 76, ..."
- Hysteresis: "Do not overallocate if the new size is closer to overallocated size than to the old size."
- Fast path: "Always inlining list_resize() makes the fast path a few instructions."

## The single fact

**A dynamic array appends in amortized O(1) because it over-allocates by a constant factor (geometric expansion), so the total cost of all resizes over n appends is a geometric series summing to O(n); the price is up to O(n) wasted memory, and a hysteresis threshold (shrink only below <1/a of capacity) keeps grow/shrink from thrashing; Python specifically grows by ~1.125 (newsize + newsize//8 + 6), not 2, to cut the wasted-space cost.**

## What is still missing

- A hand-worked numeric example: start with capacity 4, append 32 elements, trace the capacities (4→8→16→32) and show the sum 4+8+16+32 = 62 ≈ 2·32 = O(n). (Lab work, not report text.)
- The potential-function derivation in full (potential = capacity − size) — CLRS §11.1 / §17.3; the two Wikipedia notes state the result but not the full potential math.
- The linked-list comparison (why you *don't* always pick a linked list — index access Θ(n) for linked list vs. Θ(1) for dynamic array, but mid-insertion Θ(n) vs. Θ(1)).
- The next item: 199 "Prefix sums and difference arrays".

## Next targets

- Item 199: "Prefix sums and difference arrays"
