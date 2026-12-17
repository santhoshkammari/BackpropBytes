# 200 — Fenwick / segment tree: prefix sums that survive point updates (O(log n) query + update)

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Items 199 gave you **prefix sums** (O(1) range-sum query, O(n) point update) and **difference arrays** (O(1) range update, O(n) reconstruction). Neither survives *both* point updates *and* fast queries. The two structures that fix this are the **Fenwick tree** (binary indexed tree) and the **segment tree**. Both give **O(log n)** for both point update and range-sum query, at the cost of O(log n) instead of O(1) for the operation that was free before. This is the natural next step: you've learned the static tools; now you need the *dynamic* tools.

### The trade-off this item resolves

The Wikipedia Fenwick-tree article states the three-way trade-off precisely, and it is the whole motivation:

- A **naive array**: O(1) update, **O(n)** prefix-sum query.
- A **prefix-sum array**: O(1) prefix-sum query, **O(n)** update.
- A **Fenwick tree**: **O(log n)** for *all three* (search, update, prefix sum).

That's the middle ground you couldn't get from item 199: you sacrifice O(1) for O(log n) in exchange for the ability to change the array and keep the queries fast.

## The Fenwick tree

A **Fenwick tree** (binary indexed tree, BIT) "stores an array of values and can efficiently compute prefix sums of the values *and* update the values," and also supports a **rank query** ("finding the longest prefix whose sum is no more than a specified value"). It was proposed by Boris Ryabko in 1989 (modified 1992) and named after Peter Fenwick, who described it in 1994.

The structure is an **implicit tree** stored as a flat array: "each node in the tree stores the sum of the values from the index of its parent (exclusive) up to the index of the node (inclusive)." The magic is the **least-significant-set-bit (lsb)** arithmetic: for a one-based index, `lsb(i) = i & -i` (greatest power of two dividing i). Two trees are implied:

- **Query (interrogation) tree:** parent of `i` is `i − lsb(i)`. To get the prefix sum up to index i, start at `i` and climb: `sum += tree[i]; i -= lsb(i);` until i hits 0. That's a single O(log n) walk (the number of set bits, at most log n).
- **Update tree:** parent of `i` is `i + lsb(i)`. To add a delta to position i, start at `i` and climb: `tree[i] += delta; i += lsb(i);` until i exceeds n. Again O(log n).

A **range sum** [l, r] is just two prefix queries: `prefix(r) − prefix(l−1)`. The Fenwick tree also gives a third operation the prefix-sum array can't: the **rank query** — given a target sum, walk *down* a third "search tree" to find the index where the cumulative sum first reaches it.

## The segment tree

The **segment tree** is a binary tree over the array's segments (the array version, in the spirit of Jon Bentley's 1977 "Solutions to Klee's rectangle problems"): the **root is the whole array a[0…n−1]**; each internal node covers a segment and stores the *merged* value of its two children; the leaves are single elements. "Split the array into two halves... each of these two halves in turn are split in half... until all segments reach size 1... forming a binary tree."

- **Storage:** the nodes are 1 + 2 + 4 + … < 4n, so **O(n)** storage (a power-of-two array, or an explicit 4n array in the recursive implementation).
- **Height:** O(log n) — each level halves the segment.
- **Build:** **O(n)** — bottom-up: leaves get their elements, then each parent is the `merge` of its children (for sums, the merge is addition).
- **Query [l, r]:** O(log n) — walk the tree, and whenever a node's segment is fully inside [l, r] *add its stored value and stop*; when fully outside *skip*; otherwise *recurse into the children*. You visit O(log n) "canonical" nodes.
- **Point update a[i] = x:** O(log n) — set the leaf, then walk *up* recomputing each parent = merge(children).

The key design insight (CP-Algorithms) is that the segment tree is **two configurable pieces**: (1) the *value stored* at each node (sum, min, max, product, a pair, etc.) and (2) the *merge* operation that combines two children. Any **associative** merge works, which is why the same structure computes sums, min, max, min-and-count, GCD, etc. (The geometry Wikipedia article gives the interval version, with O(n log n) storage and O(log n + k) point-stabbing queries — the array version is O(n) storage and O(log n) queries.)

### Lazy propagation: range updates

The segment tree also does **range updates** in O(log n), via **lazy propagation**. For "add x to every element in a[l…r)": instead of touching O(r−l+1) leaves, you place the `+x` into only the O(log n) nodes whose segments are fully inside [l, r] (the "canonical cover"), and **mark them lazy**: "we store at each vertex... how much we should add to all numbers in the corresponding segment... If the query 'add 3 to the whole array' comes, then we place the number 3 in the root of the tree... we don't have to change all O(n) values, but only O(log n) many." When a later query or update descends through a lazy node, you first **push** its pending delta to its children (`t[2v] += lazy[v]; lazy[2v] += lazy[v];` etc.) and clear `lazy[v]`. This is how a segment tree gets O(log n) *range* update + *range* query — the same O(log n) guarantee as point updates, extended to whole intervals.

## Concrete code (Python)

The USACO "Point Update Range Sum" module gives both forms:

**Recursive (4n array):** build bottom-up (`build(2i)`, `build(2i+1)`, then `t[i] = t[2i] + t[2i+1]`); point update walks from the leaf index up, recomputing each ancestor; range query is the canonical O(log n) recursive walk (fully-inside → return the node; fully-outside → 0; else recurse + sum).

**Iterative (2n array, end-exclusive ranges) — better constant factor:**
```python
class SumSegmentTree:
    def __init__(self, len_):
        self.len = len_
        self.tree = [0] * (2 * len_)
    def set(self, ind, val):          # point update, O(log n)
        i = ind + self.len
        self.tree[i] = val
        while i > 1:
            i //= 2
            self.tree[i] = self.tree[2*i] + self.tree[2*i+1]
    def query(self, l, r):            # sum a[l..r), r exclusive, O(log n)
        l += self.len
        r += self.len
        res = 0
        while l < r:
            if l & 1: res += self.tree[l]; l += 1
            if r & 1: r -= 1; res += self.tree[r]
            l //= 2
            r //= 2
        return res
```
This is the classic iterative segment tree: leaves sit in the second half of a size-2n array; `query` peels off complete segments from the left (odd `l`) and the right (odd `r`) while climbing.

**Practical caveat (from USACO):** "This Python segment tree is too slow for CSES... due to heavy recursion and function-call overhead. Use an iterative version or a faster language." — for real contests in Python, prefer the iterative form.

## How it connects to everything before

- **Fenwick vs segment tree:** both give O(log n) point-update + range-sum. Fenwick is simpler (just lsb arithmetic, no tree construction, ~a dozen lines) and is the go-to for *prefix-sum-type* aggregates (sum, count, etc.). A segment tree is the more general *range query* machine: it handles any associative merge, *range* updates (via lazy propagation), and queries that don't decompose into prefix sums. Rule of thumb: prefix-sum-ish aggregate + point updates → Fenwick; arbitrary merge + range updates + complex queries → segment tree.
- **The lazy propagation bridge to item 201+:** lazy range-updates are the prerequisite for the "running-scan" and advanced array tricks, and the difference-array/Fenwick contrast (batched vs online) from item 199 is exactly why you reach for these when updates and queries are interleaved.

## The single fact

**Fenwick tree and segment tree both give O(log n) point update + range-sum query (the O(1)-vs-O(n) dilemma of prefix sums / difference arrays resolved): a Fenwick tree is an implicit binary tree over an array indexed by least-significant-set-bit (climb i −= lsb(i) to query, i += lsb(i) to update, rank query walks a third tree), and a segment tree is an explicit divide-and-conquer binary tree (root = whole array, internal nodes = merge of children, O(n) storage / O(log n) height / O(n) build / O(log n) query+update) that generalizes to any associative merge and, with lazy propagation, to O(log n) range updates.**

## What is still missing

- The Fenwick tree *in code* (Python BIT for point update + prefix query + rank query) — the USACO note references it but the Fenwick-tree note is theory; a short BIT snippet would complete the symmetry. (Lab work.)
- The full lazy-propagation code for assignment-on-segments (set a[l..r) = p) and the more complex merges (min-and-count) — CP-Algorithms covers them; not reproduced here.
- A worked comparison: Fenwick vs segment tree on the same problem (when each wins) — lab work.
- The next item: 201 "Running-scan array tricks (Kadane, product except self)".

## Next targets

- Item 201: "Running-scan array tricks (Kadane, product except self)"
