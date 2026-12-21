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

<figure class="dg">
<svg viewBox="0 0 440 250" role="img" aria-label="arr = 2, 4, 1, 3, 5 gives psums = 0, 2, 6, 7, 10, 15. The sum of arr[1..3] is psums[4] minus psums[1], 10 minus 2 = 8."><title>arr = 2, 4, 1, 3, 5 gives psums = 0, 2, 6, 7, 10, 15. The sum of arr[1..3] is psums[4] minus psums[1], 10 minus 2 = 8.</title><desc>Each psums cell adds one more element; a range sum is the difference of two psums cells.</desc>
<defs><marker id="d198am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Build once, then each query is 2 lookups</text>
<text x="20" y="78">arr</text>
<text x="20" y="152">psums</text>
<text class="s m" x="135" y="50" text-anchor="middle">0</text>
<rect class="bx" x="110" y="56" width="50" height="34" rx="0"/>
<text class="mono" x="135" y="78" text-anchor="middle">2</text>
<path class="ln" d="M135,90 L158,127" marker-end="url(#d198am)"/>
<text class="s m" x="185" y="50" text-anchor="middle">1</text>
<rect class="bxa" x="160" y="56" width="50" height="34" rx="0"/>
<text class="mono" x="185" y="78" text-anchor="middle">4</text>
<path class="ln" d="M185,90 L208,127" marker-end="url(#d198am)"/>
<text class="s m" x="235" y="50" text-anchor="middle">2</text>
<rect class="bxa" x="210" y="56" width="50" height="34" rx="0"/>
<text class="mono" x="235" y="78" text-anchor="middle">1</text>
<path class="ln" d="M235,90 L258,127" marker-end="url(#d198am)"/>
<text class="s m" x="285" y="50" text-anchor="middle">3</text>
<rect class="bxa" x="260" y="56" width="50" height="34" rx="0"/>
<text class="mono" x="285" y="78" text-anchor="middle">3</text>
<path class="ln" d="M285,90 L308,127" marker-end="url(#d198am)"/>
<text class="s m" x="335" y="50" text-anchor="middle">4</text>
<rect class="bx" x="310" y="56" width="50" height="34" rx="0"/>
<text class="mono" x="335" y="78" text-anchor="middle">5</text>
<path class="ln" d="M335,90 L358,127" marker-end="url(#d198am)"/>
<rect class="bx" x="85" y="130" width="50" height="34" rx="0"/>
<text class="mono" x="110" y="152" text-anchor="middle">0</text>
<text class="s m" x="110" y="182" text-anchor="middle">0</text>
<rect class="bxa" x="135" y="130" width="50" height="34" rx="0"/>
<text class="mono" x="160" y="152" text-anchor="middle">2</text>
<text class="s m" x="160" y="182" text-anchor="middle">1</text>
<rect class="bx" x="185" y="130" width="50" height="34" rx="0"/>
<text class="mono" x="210" y="152" text-anchor="middle">6</text>
<text class="s m" x="210" y="182" text-anchor="middle">2</text>
<rect class="bx" x="235" y="130" width="50" height="34" rx="0"/>
<text class="mono" x="260" y="152" text-anchor="middle">7</text>
<text class="s m" x="260" y="182" text-anchor="middle">3</text>
<rect class="bxa" x="285" y="130" width="50" height="34" rx="0"/>
<text class="mono" x="310" y="152" text-anchor="middle">10</text>
<text class="s m" x="310" y="182" text-anchor="middle">4</text>
<rect class="bx" x="335" y="130" width="50" height="34" rx="0"/>
<text class="mono" x="360" y="152" text-anchor="middle">15</text>
<text class="s m" x="360" y="182" text-anchor="middle">5</text>
<text class="mono" x="20" y="214">sum(arr[1..3]) = psums[4] − psums[1]</text>
<text class="mono ok" x="20" y="238">= 10 − 2 = 8   (4 + 1 + 3)</text>
</svg>
<figcaption>Each psums cell adds one more element; a range sum is the difference of two psums cells.</figcaption>
</figure>

Two things to remember: (1) you must keep a **leading 0** (or pass `initial=0` to `accumulate`) so that a query from index 0 is just `psums[r] - psums[0]`; (2) the trick is *static* — it assumes the array does not change.

Two deeper facts from the Wikipedia article complete the picture. First, a prefix sum **generalizes to any binary associative operator ⊕** — which is why the *scan* primitive (used in functional languages and parallel algorithms) is not just about addition; you can scan for max, min, xor, or even multiplication (prefix *products*). Second, "prefix summation or partial summation form linear operators... their inverses are finite difference operators" — that single sentence is the conceptual bridge to difference arrays.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="x = 2, 4, 1, 3, 5. Adding up gives psums 0, 2, 6, 7, 10, 15. Subtracting neighbours of psums gives 2, 4, 1, 3, 5 again."><title>x = 2, 4, 1, 3, 5. Adding up gives psums 0, 2, 6, 7, 10, 15. Subtracting neighbours of psums gives 2, 4, 1, 3, 5 again.</title><desc>Prefix sum turns x into psums; differences of neighbours turn psums back into x.</desc>
<defs><marker id="d198bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d198bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Prefix sum and difference undo each other</text>
<text x="20" y="62">x</text>
<rect class="bxa" x="110" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="135" y="61" text-anchor="middle">2</text>
<rect class="bxa" x="160" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="185" y="61" text-anchor="middle">4</text>
<rect class="bxa" x="210" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="235" y="61" text-anchor="middle">1</text>
<rect class="bxa" x="260" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="285" y="61" text-anchor="middle">3</text>
<rect class="bxa" x="310" y="40" width="50" height="32" rx="0"/>
<text class="mono" x="335" y="61" text-anchor="middle">5</text>
<path class="la" d="M40,76 V108" marker-end="url(#d198bm)"/>
<text class="s ac" x="56" y="96">add up: psums[k+1] = psums[k] + x[k]</text>
<text x="20" y="134">psums</text>
<rect class="bx" x="85" y="112" width="50" height="32" rx="0"/>
<text class="mono" x="110" y="133" text-anchor="middle">0</text>
<rect class="bx" x="135" y="112" width="50" height="32" rx="0"/>
<text class="mono" x="160" y="133" text-anchor="middle">2</text>
<rect class="bx" x="185" y="112" width="50" height="32" rx="0"/>
<text class="mono" x="210" y="133" text-anchor="middle">6</text>
<rect class="bx" x="235" y="112" width="50" height="32" rx="0"/>
<text class="mono" x="260" y="133" text-anchor="middle">7</text>
<rect class="bx" x="285" y="112" width="50" height="32" rx="0"/>
<text class="mono" x="310" y="133" text-anchor="middle">10</text>
<rect class="bx" x="335" y="112" width="50" height="32" rx="0"/>
<text class="mono" x="360" y="133" text-anchor="middle">15</text>
<path class="lo" d="M40,148 V180" marker-end="url(#d198bn)"/>
<text class="s ok" x="56" y="168">subtract: psums[k+1] − psums[k]</text>
<text x="20" y="206">diff</text>
<rect class="bxo" x="110" y="184" width="50" height="32" rx="0"/>
<text class="s mono" x="135" y="205" text-anchor="middle">2−0</text>
<rect class="bxo" x="160" y="184" width="50" height="32" rx="0"/>
<text class="s mono" x="185" y="205" text-anchor="middle">6−2</text>
<rect class="bxo" x="210" y="184" width="50" height="32" rx="0"/>
<text class="s mono" x="235" y="205" text-anchor="middle">7−6</text>
<rect class="bxo" x="260" y="184" width="50" height="32" rx="0"/>
<text class="s mono" x="285" y="205" text-anchor="middle">10−7</text>
<rect class="bxo" x="310" y="184" width="50" height="32" rx="0"/>
<text class="s mono" x="335" y="205" text-anchor="middle">15−10</text>
<text class="ok" x="110" y="240">= 2, 4, 1, 3, 5: x comes back</text>
</svg>
<figcaption>Prefix sum turns x into psums; differences of neighbours turn psums back into x.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Array of size 5, 1-indexed. Update +3 on [2,4] sets diff[2] += 3 and diff[5] -= 3. Update +2 on [3,5] sets diff[3] += 2 and diff[6] -= 2. Prefix sum of diff gives 0, 3, 5, 5, 2."><title>Array of size 5, 1-indexed. Update +3 on [2,4] sets diff[2] += 3 and diff[5] -= 3. Update +2 on [3,5] sets diff[3] += 2 and diff[6] -= 2. Prefix sum of diff gives 0, 3, 5, 5, 2.</title><desc>Each update touches only two cells of diff; one prefix sum at the end spreads it over the whole range.</desc>
<defs><marker id="d198cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="10" y="24">index</text>
<text class="s m" x="154" y="24" text-anchor="middle">0</text>
<text class="s m" x="202" y="24" text-anchor="middle">1</text>
<text class="s m" x="250" y="24" text-anchor="middle">2</text>
<text class="s m" x="298" y="24" text-anchor="middle">3</text>
<text class="s m" x="346" y="24" text-anchor="middle">4</text>
<text class="s m" x="394" y="24" text-anchor="middle">5</text>
<text class="s m" x="442" y="24" text-anchor="middle">6</text>
<text class="s" x="10" y="61">+3 on [2,4]</text>
<rect class="gr" x="130" y="40" width="48" height="32" rx="0"/>
<text class="s m" x="154" y="61" text-anchor="middle">–</text>
<rect class="bx" x="178" y="40" width="48" height="32" rx="0"/>
<text class="mono" x="202" y="61" text-anchor="middle">0</text>
<rect class="bxa" x="226" y="40" width="48" height="32" rx="0"/>
<text class="mono" x="250" y="61" text-anchor="middle">3</text>
<rect class="bx" x="274" y="40" width="48" height="32" rx="0"/>
<text class="mono" x="298" y="61" text-anchor="middle">0</text>
<rect class="bx" x="322" y="40" width="48" height="32" rx="0"/>
<text class="mono" x="346" y="61" text-anchor="middle">0</text>
<rect class="bxw" x="370" y="40" width="48" height="32" rx="0"/>
<text class="mono" x="394" y="61" text-anchor="middle">−3</text>
<rect class="bx" x="418" y="40" width="48" height="32" rx="0"/>
<text class="mono" x="442" y="61" text-anchor="middle">0</text>
<text class="s" x="10" y="107">+2 on [3,5]</text>
<rect class="gr" x="130" y="86" width="48" height="32" rx="0"/>
<text class="s m" x="154" y="107" text-anchor="middle">–</text>
<rect class="bx" x="178" y="86" width="48" height="32" rx="0"/>
<text class="mono" x="202" y="107" text-anchor="middle">0</text>
<rect class="bxa" x="226" y="86" width="48" height="32" rx="0"/>
<text class="mono" x="250" y="107" text-anchor="middle">3</text>
<rect class="bxa" x="274" y="86" width="48" height="32" rx="0"/>
<text class="mono" x="298" y="107" text-anchor="middle">2</text>
<rect class="bx" x="322" y="86" width="48" height="32" rx="0"/>
<text class="mono" x="346" y="107" text-anchor="middle">0</text>
<rect class="bxw" x="370" y="86" width="48" height="32" rx="0"/>
<text class="mono" x="394" y="107" text-anchor="middle">−3</text>
<rect class="bxw" x="418" y="86" width="48" height="32" rx="0"/>
<text class="mono" x="442" y="107" text-anchor="middle">−2</text>
<path class="ln" d="M60,124 V146" marker-end="url(#d198cm)"/>
<text class="s" x="10" y="171">prefix sum</text>
<rect class="gr" x="130" y="150" width="48" height="32" rx="0"/>
<text class="s m" x="154" y="171" text-anchor="middle">–</text>
<rect class="bxo" x="178" y="150" width="48" height="32" rx="0"/>
<text class="mono" x="202" y="171" text-anchor="middle">0</text>
<rect class="bxo" x="226" y="150" width="48" height="32" rx="0"/>
<text class="mono" x="250" y="171" text-anchor="middle">3</text>
<rect class="bxo" x="274" y="150" width="48" height="32" rx="0"/>
<text class="mono" x="298" y="171" text-anchor="middle">5</text>
<rect class="bxo" x="322" y="150" width="48" height="32" rx="0"/>
<text class="mono" x="346" y="171" text-anchor="middle">5</text>
<rect class="bxo" x="370" y="150" width="48" height="32" rx="0"/>
<text class="mono" x="394" y="171" text-anchor="middle">2</text>
<rect class="bx" x="418" y="150" width="48" height="32" rx="0"/>
<text class="mono m" x="442" y="171" text-anchor="middle">0</text>
<text class="ok" x="10" y="212">a[1..5] = 0, 3, 5, 5, 2</text>
<text class="s m" x="10" y="236">R + 1 can be 6 = N + 1, so diff needs size N + 2</text>
</svg>
<figcaption>Each update touches only two cells of diff; one prefix sum at the end spreads it over the whole range.</figcaption>
</figure>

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
