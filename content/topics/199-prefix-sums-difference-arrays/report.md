# 199 — Prefix sums and difference arrays

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Two techniques are inverses of each other, and together they answer the two most common array questions in a DSA interview: **range sum query** ("give me the sum of elements L..R quickly") and **range update** ("add v to every element in L..R quickly"). The first is **prefix sums**; the second is **difference arrays**. Understanding one gives you the other.

### Prefix sums: range sum query in O(1) after O(N)

A **prefix sum** (a.k.a. cumulative sum, inclusive scan, or simply *scan*) of a sequence x0, x1, x2, ... is a second sequence y0, y1, y2, ... where *y_i is the running sum of the input up to index i*: "y0 = x0; y1 = x0 + x1; y2 = x0 + x1 + x2; ...". The prefix sums of the natural numbers are the triangular numbers (1, 3, 6, 10, 15, 21, ...). In a sequential model it is trivial to build: "yi = y**i**−1 + *xi*."

The competitive-programming payoff is the **static range-sum query**. Given an array and Q queries, each "sum of arr[L..R]":
- Naive: iterate L..R each query → O(N) per query → O(Q·N) total.
- Prefix sums: build a prefix array where "prefix[k] = Σ_{i=1..k} arr[i]" (1-indexed) in O(N). Then any range sum is two lookups: **"Σ_{i=L..R} arr[i] = prefix[R] − prefix[L−1]."** "Since we are only querying two elements in the prefix sum array, we can calculate subarray sums in O(1) per query... after an O(N) preprocessing, each of the Q queries is O(1)." Overall: **O(N + Q).**

The Python shape (0-indexed, with a leading 0 so index-0 queries work) is:
```python
def psum(arr):
    psums = [0]
    for i in arr:
        psums.append(psums[-1] + i)   # psums[k] == sum(arr[0..k-1])
    return psums
# sum(arr[l..r]) == psums[r+1] - psums[l]   (0-indexed, inclusive)
# or: [0] + list(itertools.accumulate(arr))
```
Two things to remember: (1) you must keep a **leading 0** (or pass `initial=0` to `accumulate`) so that a query from index 0 is just `psums[r] - psums[0]`; (2) the trick is *static* — it assumes the array does not change.

Two deeper facts from the Wikipedia article complete the picture. First, a prefix sum **generalizes to any binary associative operator ⊕** — which is why the *scan* primitive (used in functional languages and parallel algorithms) is not just about addition; you can scan for max, min, xor, or even multiplication (prefix *products*). Second, "prefix summation or partial summation form linear operators... their inverses are finite difference operators" — that single sentence is the conceptual bridge to difference arrays.

### Difference arrays: range update in O(1) each, then one prefix sum

The **difference array** is the inverse tool. The Codeforces example: "Given Q ranges [L_i, R_i], find for each point x the number of ranges containing x." Naive is O(NQ). The trick: use a difference array so that "we can update an arbitrary range in O(1). It is only when we need to print our final answer that we perform an O(N) computation."

**The core rule:**
```
diff[L]  += v        # start the range
diff[R+1] -= v       # stop the range (so the +v doesn't leak past R)
```
You need `diff` of size **N + 2** because R can equal N (so R+1 = N+1 is a valid index). Then one final **prefix sum** over `diff` gives the final array in O(N): "When we added our update value to index L and subtracted it from index R + 1 and calculated prefix sums, for every range that we were supposed to increment by one, our update value got added to it. We subtracted the update value from index R + 1 of the difference array so that when we are summing it up, the update value we added at index L does not get added to elements outside the update range." It generalizes to any value v, not just +1:
```cpp
diff[l] += updateValue;
diff[r + 1] -= updateValue;
```
Total: **O(N + Q)** — O(1) per update, O(N) to materialize.

**The crucial restriction (and the bridge to item 200):** a difference array only works when all updates are **batched** and the answers are read *after* every update. As the comment thread puts it: a difference array is for "multiple range update queries where we only need to find the answer after performing all the queries. You can use a BIT [Fenwick tree] to take away this restriction with the trade-off... O(Q log N) instead of O(N+Q)." So: **static/batched updates → difference array (O(N+Q)); online queries interleaved with updates → Fenwick tree (O((N+Q) log N)).** That distinction is exactly the split item 200 ("Fenwick / segment tree") makes.

## The single fact

**Prefix sums and difference arrays are inverses: a prefix sum array lets you answer any static range-sum query in O(1) after O(N) build (sum[L..R] = prefix[R] − prefix[L−1]); a difference array lets you apply any number of range updates in O(1) each (diff[L]+=v; diff[R+1]−=v) and then recover the whole array with a single O(N) prefix sum. Prefix sums answer a range; a difference array *modifies* a range. Batched updates → difference array; online updates + queries → Fenwick tree (item 200).**

## What is still missing

- A 2-D generalization: the summed-area table (2-D prefix sum for rectangular subarray queries) and the 2-D difference array (mentioned in the Codeforces comments) — the image-convolution use case. (Lab / follow-up.)
- The dynamic 1-D case in full (point updates + range queries) — that is item 200 (Fenwick tree / segment tree).
- The parallel-scan (Blelloch) algorithms — the parallel-algorithm half of the prefix-sum article, beyond the DSA scope.
- The next item: 200 "Fenwick / segment tree".

## Next targets

- Item 200: "Fenwick / segment tree — prefix sums that survive point updates (O(log n) query + update)"
