# 53 — Heaps & priority queues

**Part:** 02 Data Structures & Algorithms (Coding Interviews) > Trees → Tries → Heaps > Heaps & priority queues
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What a heap is

A binary heap is a binary tree that keeps two promises at once (Wikipedia: https://en.wikipedia.org/wiki/Binary_heap):

1. **Shape:** it is a *complete* tree. Every level is full except the last, and the last level is filled from left to right.
2. **Order:** every parent relates to its children by a fixed rule. In a **min-heap** the parent is `<=` both children; in a **max-heap** it is `>=` both.

The order promise is local, so a heap is only *partially* ordered. The root is always the minimum (min-heap) or maximum (max-heap), but the second-smallest value could be either child of the root, and siblings have no relation to each other. This is exactly why a heap is weaker than a binary search tree: less structure to maintain, so updates are cheaper.

The height of a heap with `n` nodes is `floor(log2 n)`, because a complete binary tree of height `h` holds between `2^h` and `2^(h+1) - 1` nodes (Wikipedia: https://en.wikipedia.org/wiki/Binary_heap).

## The array is the tree

Because the shape is complete, no pointers are needed. Lay the levels out left to right in a list and the tree is implicit (Wikipedia: https://en.wikipedia.org/wiki/Binary_heap). With **0-based** indices:

| relation | index |
| --- | --- |
| left child of `i` | `2i + 1` |
| right child of `i` | `2i + 2` |
| parent of `i` | `(i - 1) // 2` |
| first leaf | `n // 2` |
| last internal node | `n // 2 - 1` |

Many textbooks (CLRS, Princeton) use **1-based** indices instead: children `2i` and `2i + 1`, parent `i // 2`. Mixing the two conventions is the classic off-by-one bug, so pick one and state it.

For `A = [1, 3, 2, 7, 4, 5]`: index 0 is the root `1`; its children are indices 1 (`3`) and 2 (`2`); index 1's children are 3 (`7`) and 4 (`4`); index 2's left child is 5 (`5`). Every parent is smaller than its children, so this is a valid min-heap. The list is *not* sorted: `3` sits before `2`.

## Sift-up and sift-down

All heap updates are one of two repair walks.

**Sift-up** (a.k.a. bubble-up, percolate-up; `_siftdown` in CPython, confusingly):
while the item is smaller than its parent, swap them. Only the path from one node to the root can be broken, so at most `height` swaps.

```
insert(x):  h.append(x); i = len(h)-1
            while i > 0 and h[i] < h[(i-1)//2]: swap; i = (i-1)//2
```

Appending at the end is the only position that keeps the tree complete, so insert costs `O(log n)` worst case (Wikipedia: https://en.wikipedia.org/wiki/Binary_heap). The average is `O(1)`: a new random value usually stops after a level or two, which is why building a heap by repeated insertion is `O(n)` on average even though its worst case is `O(n log n)`.

**Sift-down** (bubble-down, percolate-down; `_siftup` in CPython):
while the item is larger than its *smaller* child, swap with that child. Comparing against the smaller child is what keeps the parent `<=` both children afterward.

```
pop_min():  root = h[0]; last = h.pop()
            if h: h[0] = last; i = 0
                  while child := smaller child of i:
                      if h[i] <= h[child]: break
                      swap; i = child
            return root
```

`pop_min` is `O(log n)`, `peek` is `O(1)` (Wikipedia: https://en.wikipedia.org/wiki/Binary_heap). A max-heap replaces `<` with `>`.

CPython's `heappop` does something slightly cleverer (CPython: https://github.com/python/cpython/blob/main/Lib/heapq.py). It calls `_siftup`, which first bubbles the smaller child all the way up to a leaf, then sifts the moved item up from that leaf (`_siftdown`). The result is the same heap, but with fewer comparisons than a naive swap loop on average.

## Building a heap in O(n), not O(n log n)

The bottom-up build (`heapify`) sifts down every internal node from the last one to the root:

```
heapify(h):
    for i in reversed(range(len(h)//2)):
        sift_down(h, i)
```

Why is that linear? A node of height `h` costs at most `h` swaps, and there are at most `ceil(n / 2^(h+1))` nodes of height `h`. Summing:

```
sum over h of h * n / 2^(h+1)  =  n/2 * sum h/2^h  =  n/2 * 2  =  O(n)
```

The intuition: most nodes are near the bottom and barely move; only the root can travel the full height (Wikipedia: https://en.wikipedia.org/wiki/Binary_heap; Princeton Algorithms 4 §2.4: https://algs4.cs.princeton.edu/24pq/).

The exact worst-case comparison count for `heapify` is `2n - 2*s2(n) - e2(n)`, where `s2(n)` is the number of 1 bits in `n` and `e2(n)` is the exponent of 2 in `n`; the average over permutations is about `1.8814 n` (Wikipedia: https://en.wikipedia.org/wiki/Binary_heap). That is far below the `~n log n` of inserting one by one.

## The `heapq` API (Python)

`heapq` is a **min-heap over a plain list** (Python docs: https://docs.python.org/3/library/heapq.html):

| function | does | cost |
| --- | --- | --- |
| `heappush(h, x)` | append then sift up | `O(log n)` |
| `heappop(h)` | remove and return `h[0]`, then sift down | `O(log n)` |
| `heapify(h)` | bottom-up build, in place | `O(n)` |
| `heapreplace(h, x)` | pop the smallest, then push `x`; returns the popped one | `O(log n)` |
| `heappushpop(h, x)` | push `x`, then pop the smallest; returns the popped one | `O(log n)` |
| `merge(*its)` | lazy merge of sorted iterables | `O(N log k)` |
| `nlargest(k, it)` / `nsmallest(k, it)` | top-k values | `O(n log k)` |

`heapreplace` and `heappushpop` both keep the size fixed and leave the same multiset behind, but they are tuned for opposite cases (Python docs: https://docs.python.org/3/library/heapq.html):

- `heappushpop` is fast when `x` is **small**: if `x <= h[0]`, it returns `x` immediately and never touches the heap. On an empty heap it returns `x` and does **not** add it.
- `heapreplace` is the right call in a fixed-size top-k when `x` is **large**: it evicts the smallest. On an empty heap it raises `IndexError`.

Other details that matter in practice:

- `heapq` compares with `<` only. Wrap items to change the order: negate numbers, or use a class with a reversed `__lt__`.
- Tuples break ties on their next element. `(priority, task)` crashes when two priorities tie and tasks are not comparable; use `(priority, next(counter), task)` with `itertools.count()` (Python docs: https://docs.python.org/3/library/heapq.html).
- There is **no decrease-key**. The docs' recipe keeps a dict from task to entry and a `REMOVED` sentinel: to reprioritize, mark the old entry removed and push a new one; skip removed entries when popping.
- Iterating a heap yields heap order, not sorted order. Use `sorted(h)` or repeated `heappop`.
- `heappop` on an empty list raises `IndexError`; guard with `if h:`.

## Min-heap vs max-heap

A max-heap is the same code with the comparison flipped. In Python you have three options:

1. **Negate**: store `-x` (numbers only, and beware `-0`, floats, and overflow-free ints are fine).
2. **Reverse wrapper**: `( -priority, item )` or a tiny class with `__lt__` returning `self.key > other.key`.
3. **Python 3.14+**: `heapify_max`, `heappush_max`, `heappop_max`, `heappushpop_max`, `heapreplace_max` (Python docs: https://docs.python.org/3/library/heapq.html).

For the median problem you need a max-heap of the lower half and a min-heap of the upper half at the same time, so the wrapper or negation must be applied consistently.

## The priority queue ADT

A priority queue (PQ) stores items with priorities and always returns the highest-priority one. The core operations are `insert`, `find_min` (or max), `delete_min`, and optionally `decrease_key`, `merge`, `delete` (Wikipedia: https://en.wikipedia.org/wiki/Priority_queue).

| implementation | insert | find-min | delete-min |
| --- | --- | --- | --- |
| unsorted list | `O(1)` | `O(n)` | `O(n)` |
| sorted list | `O(n)` | `O(1)` | `O(1)` |
| binary heap | `O(log n)` | `O(1)` | `O(log n)` |
| balanced BST | `O(log n)` | `O(log n)` | `O(log n)` |
| Fibonacci heap | `O(1)` amortized | `O(1)` | `O(log n)` amortized |

The binary heap is the usual default because it balances all operations and is tiny to implement. PQs power Dijkstra and Prim (always expand the cheapest frontier node), Huffman coding (repeatedly merge the two least frequent symbols), A*, event simulation, and OS schedulers (Wikipedia: https://en.wikipedia.org/wiki/Priority_queue; https://en.wikipedia.org/wiki/Huffman_coding; https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm).

## Heapsort

Heapsort is the PQ idea turned into a sort (Wikipedia: https://en.wikipedia.org/wiki/Heapsort):

1. Build a max-heap in `O(n)`.
2. Repeat `n - 1` times: swap the root (the maximum) with the last element, shrink the heap by one, and sift the new root down.

The maximum lands at the end of the array each round, so the array fills from the right. Total `O(n log n)` worst and average, `O(1)` extra space, **not stable**.

Heapsort hits the comparison-sort lower bound `Ω(n log n)`, but it is usually slower than quicksort or Timsort in practice: sift-down jumps around the array, so it has poor cache locality. Its real job is as a worst-case fallback: introsort (used by C++ `std::sort`) switches to heapsort when quicksort's recursion gets too deep. Python's `sorted` is Timsort, which is stable and adaptive, so use it unless you need in-place `O(1)` memory.

## Top-K largest (or smallest)

Keep a **min-heap of size k** while scanning (NeetCode 347 pattern: https://neetcode.io/solutions/top-k-frequent-elements):

```
for x in values:
    if len(h) < k: heappush(h, x)
    elif x > h[0]: heapreplace(h, x)   # evict the smallest of the best k
```

At the end `h[0]` is the k-th largest and the heap holds the k largest, in `O(n log k)` time and `O(k)` space. For the k smallest, mirror it with a max-heap of size k. When `k` is a small constant this is essentially linear; when `k ≈ n` it degenerates to a sort, so choose accordingly.

Alternatives:

- Sort and slice: `O(n log n)`, simplest, best when `k` is large.
- Quickselect then sort the `k` chosen: `O(n)` average + `O(k log k)`.
- Bucket/counting: `O(n)` when priorities are bounded integers. The top-k frequent elements solution buckets items by frequency (NeetCode 347: https://neetcode.io/solutions/top-k-frequent-elements).

## K-th largest and selection

The k-th largest is the same scan with a k-sized min-heap: the root is the answer, `O(n log k)` time and `O(k)` space (NeetCode 215: https://neetcode.io/solutions/kth-largest-element-in-an-array).

Quickselect is the `O(n)` average alternative (Wikipedia: https://en.wikipedia.org/wiki/Quickselect): partition around a pivot, then recurse only into the side that contains rank `k`. It is the selection half of quicksort, so it inherits quicksort's weakness: a bad pivot on sorted input gives `O(n^2)` worst case. Shuffle first or use a random pivot; median-of-medians guarantees `O(n)` worst case but with large constants (Wikipedia: https://en.wikipedia.org/wiki/Selection_algorithm). Note that quickselect mutates the array, while the heap version does not.

## Merge K sorted streams / lists

Give each input a cursor and keep the **current head of each** in a heap (Wikipedia: https://en.wikipedia.org/wiki/K-way_merge_algorithm):

```
h = [(head_of(0), 0), ..., (head_of(k-1), k-1)]; heapify(h)
while h:
    value, i = heappop(h)
    yield value
    if next exists in stream i: heappush(h, (next_of(i), i))
```

Each of the `N` outputs costs `O(log k)`, so `O(N log k)` time; the heap holds `O(k)` items, which is what makes it work for huge or infinite streams. The naive alternative scans all `k` heads each step: `O(N k)`.

`heapq.merge(*iterables)` does exactly this lazily and supports `key` and `reverse` (Python docs: https://docs.python.org/3/library/heapq.html). Its entries are `(value, input_order, next)`, so equal values come out in input order: the merge is stable (CPython: https://github.com/python/cpython/blob/main/Lib/heapq.py).

For `k` sorted linked lists (NeetCode 23: https://neetcode.io/solutions/merge-k-sorted-lists) the heap variant pushes `(node.val, list_index, node)`. Pairwise divide-and-conquer merging is also `O(N log k)` and often faster: it does the same total work with better constants and no heap at all.

## Median from a data stream

Split the numbers into a lower half and an upper half (NeetCode 295: https://neetcode.io/solutions/find-median-from-data-stream):

- `low`: max-heap of the lower half.
- `high`: min-heap of the upper half.
- Invariant: every value in `low <=` every value in `high`, and `len(low)` is `len(high)` or `len(high) + 1`.

```
add(x):
    heappush_max(low, x)
    heappush(high, heappop_max(low))      # move low's max up
    if len(high) > len(low):
        heappush_max(low, heappop(high))  # move high's min back
median():
    return low[0] if len(low) > len(high) else (low[0] + high[0]) / 2
```

Every add is `O(log n)` and the median is `O(1)`. A sorted list with `bisect.insort` is simpler but pays `O(n)` per insert; a Fenwick tree over compressed values gives `O(log n)` for both add and query.

## Variants worth knowing

- **d-ary heap:** `d` children per node. Fewer levels (`log_d n`) but more comparisons per sift-down (`d` children). A 4-ary heap is often faster than binary in practice thanks to cache behavior (Wikipedia: https://en.wikipedia.org/wiki/D-ary_heap).
- **Fibonacci heap:** `O(1)` amortized insert and decrease-key, `O(log n)` amortized delete-min. Theoretically the best PQ for dense Dijkstra; in practice the constants are large and binary heaps usually win (Wikipedia: https://en.wikipedia.org/wiki/Fibonacci_heap).
- **Pairing heap:** simpler than Fibonacci, good practical amortized behavior.
- **Indexed heap:** keeps an index map so decrease-key and arbitrary delete work in `O(log n)`, at the cost of extra bookkeeping.
- **Min-max heap / double-ended PQ:** supports both min and max in one structure.

## Pitfalls checklist

- Mixing 0-based (`2i+1`) and 1-based (`2i`) child formulas.
- Calling `heappop` on a list that is not a heap (or on an empty one).
- Forgetting that `heapq` is min-only: top-k *largest* needs a min-heap of size k, not a max-heap.
- Using `heappush` + `heappop` where `heapreplace` / `heappushpop` fit.
- Comparing tuples with incomparable second elements.
- Mutating an element that is already inside the heap; the invariant silently breaks (use `heapify` again or immutable entries).
- Assuming iteration order is sorted order.
- Expecting `decrease_key`; it does not exist in `heapq`.
- Sift-down comparing against the *larger* child in a min-heap.

## Complexity summary

| operation | binary heap | notes |
| --- | --- | --- |
| peek | `O(1)` | `h[0]` |
| insert | `O(log n)` worst, `O(1)` average | append + sift-up |
| delete-min / max | `O(log n)` | swap with last + sift-down |
| build | `O(n)` | bottom-up heapify |
| delete arbitrary / decrease-key | `O(log n)` | needs an index map; not in `heapq` |
| heapsort | `O(n log n)` | in place, unstable |
| merge k streams | `O(N log k)` | `O(k)` heap |
| top-k / k-th largest | `O(n log k)` | `O(k)` heap; quickselect `O(n)` average |
| median stream | `O(log n)` add, `O(1)` query | two heaps |

## Sources

- Wikipedia, Binary heap: https://en.wikipedia.org/wiki/Binary_heap
- Wikipedia, Heapsort: https://en.wikipedia.org/wiki/Heapsort
- Wikipedia, Priority queue: https://en.wikipedia.org/wiki/Priority_queue
- Wikipedia, K-way merge algorithm: https://en.wikipedia.org/wiki/K-way_merge_algorithm
- Wikipedia, Selection algorithm: https://en.wikipedia.org/wiki/Selection_algorithm
- Wikipedia, Quickselect: https://en.wikipedia.org/wiki/Quickselect
- Wikipedia, D-ary heap: https://en.wikipedia.org/wiki/D-ary_heap
- Wikipedia, Fibonacci heap: https://en.wikipedia.org/wiki/Fibonacci_heap
- Wikipedia, Huffman coding: https://en.wikipedia.org/wiki/Huffman_coding
- Wikipedia, Dijkstra's algorithm: https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm
- Python docs, heapq: https://docs.python.org/3/library/heapq.html
- CPython, Lib/heapq.py: https://github.com/python/cpython/blob/main/Lib/heapq.py
- Princeton Algorithms 4, §2.4 Priority Queues: https://algs4.cs.princeton.edu/24pq/
- Real Python, The Python heapq Module: https://realpython.com/python-heapq-module/
- NeetCode solutions: 215 https://neetcode.io/solutions/kth-largest-element-in-an-array · 347 https://neetcode.io/solutions/top-k-frequent-elements · 23 https://neetcode.io/solutions/merge-k-sorted-lists · 295 https://neetcode.io/solutions/find-median-from-data-stream
