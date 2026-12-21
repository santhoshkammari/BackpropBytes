# 048 — Sorting

**Part:** 02 Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Sorting turns an unordered collection into monotonic order. It is the preprocessing step behind binary search, two pointers, interval sweeps, greedy proofs, deduplication and joins. Two families do the work: **comparison sorts** (merge, quick, heap, insertion) share one information-theoretic floor, Ω(n log n) comparisons, while **integer sorts** (counting, radix, bucket) trade generality for linear time by using the key as an array index. Three properties decide which one to reach for: **stability** (equal keys keep their input order), **memory** (in-place versus O(n) auxiliary), and the **worst-case guarantee**. On top of that sit two interview skills that are really about sorting: writing a comparator that is a valid ordering, and spotting that an array is a permutation so it can be sorted by index ("cyclic sort") in O(n) time and O(1) space.

## The comparison floor: why n log n

A comparison sort can only learn about the input by asking "is a before b?". Model one execution as a binary decision tree: internal nodes are comparisons, leaves are the permutations the algorithm can output. With n distinct keys there are n! possible input orders, and a correct sort must be able to output every one, so the tree needs at least n! leaves. A binary tree with L leaves has height at least log₂ L, so the worst case needs at least log₂(n!) comparisons.

Stirling's approximation turns that into the familiar bound:

log₂ n! = n log₂ n − n log₂ e + O(log₂ n) = n log₂ n − 1.4427 n + O(log₂ n)

so any comparison sort is Ω(n log n) in the worst case. This is a bound on the **problem**, not on one algorithm: merge sort and heapsort meet it, quicksort meets it only on average. Counting and radix sort escape it because they never compare keys, they index an array by key, which is exactly why they need small or fixed-width integer keys.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Decision tree for sorting three elements a, b and c. The root compares a with b. The left branch compares b with c and reaches the order abc directly, or compares a with c to reach acb or cab. The right branch compares a with c and reaches bac directly, or compares b with c to reach bca or cba. Six possible orders need at least depth 3 because 2 to the 2 is only 4.">
<defs><marker id="d48a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Comparison decision tree, n = 3</text>
<rect class="bxa" x="200" y="36" width="80" height="26" rx="5"/>
<text class="s mono" x="240" y="53" text-anchor="middle">a vs b</text>
<rect class="bx" x="100" y="94" width="80" height="26" rx="5"/>
<text class="s mono" x="140" y="111" text-anchor="middle">b vs c</text>
<rect class="bx" x="300" y="94" width="80" height="26" rx="5"/>
<text class="s mono" x="340" y="111" text-anchor="middle">a vs c</text>
<rect class="bxo" x="48" y="152" width="64" height="26" rx="5"/>
<text class="s mono" x="80" y="169" text-anchor="middle">abc</text>
<rect class="bx" x="160" y="152" width="80" height="26" rx="5"/>
<text class="s mono" x="200" y="169" text-anchor="middle">a vs c</text>
<rect class="bxo" x="248" y="152" width="64" height="26" rx="5"/>
<text class="s mono" x="280" y="169" text-anchor="middle">bac</text>
<rect class="bx" x="360" y="152" width="80" height="26" rx="5"/>
<text class="s mono" x="400" y="169" text-anchor="middle">b vs c</text>
<rect class="bxo" x="128" y="210" width="64" height="26" rx="5"/>
<text class="s mono" x="160" y="227" text-anchor="middle">acb</text>
<rect class="bxo" x="208" y="210" width="64" height="26" rx="5"/>
<text class="s mono" x="240" y="227" text-anchor="middle">cab</text>
<rect class="bxo" x="328" y="210" width="64" height="26" rx="5"/>
<text class="s mono" x="360" y="227" text-anchor="middle">bca</text>
<rect class="bxo" x="408" y="210" width="64" height="26" rx="5"/>
<text class="s mono" x="440" y="227" text-anchor="middle">cba</text>
<path class="ln" d="M240,62 V78 H140 V94" marker-end="url(#d48a)"/>
<path class="ln" d="M240,62 V78 H340 V94" marker-end="url(#d48a)"/>
<path class="ln" d="M140,120 V136 H80 V152" marker-end="url(#d48a)"/>
<path class="ln" d="M140,120 V136 H200 V152" marker-end="url(#d48a)"/>
<path class="ln" d="M340,120 V136 H280 V152" marker-end="url(#d48a)"/>
<path class="ln" d="M340,120 V136 H400 V152" marker-end="url(#d48a)"/>
<path class="ln" d="M200,178 V194 H160 V210" marker-end="url(#d48a)"/>
<path class="ln" d="M200,178 V194 H240 V210" marker-end="url(#d48a)"/>
<path class="ln" d="M400,178 V194 H360 V210" marker-end="url(#d48a)"/>
<path class="ln" d="M400,178 V194 H440 V210" marker-end="url(#d48a)"/>
<text class="s m" x="20" y="264">6 orders, depth 3: 2² = 4 &lt; 6 ≤ 8 = 2³</text>
<text class="s m" x="20" y="284">in general: height ≥ log₂(n!) = Ω(n log n)</text>
</svg>
<figcaption>Each comparison has two outcomes, so depth h gives at most 2^h leaves. Six orders force h ≥ 3; n! orders force h ≥ log₂(n!) = Ω(n log n).</figcaption>
</figure>

## Merge sort

Split the array in half, sort each half, merge the two sorted runs. The merge is the whole trick: walk both runs with pointers `i` and `j`, always taking the smaller head. Taking the **left** head on ties (`<=`) is what makes the sort stable, because equal elements from the left run were earlier in the input.

The recurrence is T(n) = 2T(n/2) + Θ(n), which the master theorem solves to Θ(n log n): every level of the recursion does Θ(n) merging and there are Θ(log n) levels. Plain merge sort is Θ(n log n) in the best case too; the natural variant that detects existing runs is O(n) on already-sorted input. Space is O(n) for arrays (the auxiliary buffer), O(1) for linked lists where merging just rewires pointers. It is stable, which is why it backs Python's sort, Java's object sort and external sorting.

Merge is also where inversions get counted: when an element from the right run is taken, every remaining element in the left run is greater than it and forms an inversion. One merge pass therefore counts inversions in O(n log n) total.

```python
def merge_sort(a):
    if len(a) <= 1:
        return a
    mid = len(a) // 2
    left, right = merge_sort(a[:mid]), merge_sort(a[mid:])
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:            # <= keeps equal keys in input order
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:]
```

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Merging sorted runs L equal to 1, 4, 7 and R equal to 2, 3, 9. The heads 1 and 2 are compared and 1 is written to the output. Then 4 is compared with 2 and 2 is written. The output starts 1, 2, 3.">
<defs><marker id="d48b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Merge step: compare heads, write the smaller</text>
<text class="s mono m" x="76" y="62" text-anchor="end">L</text>
<rect class="bxa" x="90" y="44" width="34" height="26"/>
<text class="s mono" x="107" y="61" text-anchor="middle">1</text>
<rect class="bx" x="130" y="44" width="34" height="26"/>
<text class="s mono" x="147" y="61" text-anchor="middle">4</text>
<rect class="bx" x="170" y="44" width="34" height="26"/>
<text class="s mono" x="187" y="61" text-anchor="middle">7</text>
<text class="s ac" x="107" y="90" text-anchor="middle">i</text>
<text class="s mono m" x="76" y="122" text-anchor="end">R</text>
<rect class="bxa" x="90" y="104" width="34" height="26"/>
<text class="s mono" x="107" y="121" text-anchor="middle">2</text>
<rect class="bx" x="130" y="104" width="34" height="26"/>
<text class="s mono" x="147" y="121" text-anchor="middle">3</text>
<rect class="bx" x="170" y="104" width="34" height="26"/>
<text class="s mono" x="187" y="121" text-anchor="middle">9</text>
<text class="s ac" x="107" y="150" text-anchor="middle">j</text>
<path class="la" d="M124,57 H150 V117 H124"/>
<text class="s ac" x="158" y="92">min</text>
<path class="la" d="M150,87 H230 V160 H107 V170" marker-end="url(#d48b)"/>
<text class="s mono m" x="76" y="196" text-anchor="end">out</text>
<rect class="bxo" x="90" y="180" width="34" height="26"/>
<text class="s mono" x="107" y="197" text-anchor="middle">1</text>
<rect class="bxo" x="130" y="180" width="34" height="26"/>
<text class="s mono" x="147" y="197" text-anchor="middle">2</text>
<rect class="bxo" x="170" y="180" width="34" height="26"/>
<text class="s mono" x="187" y="197" text-anchor="middle">3</text>
<rect class="bx dash" x="210" y="180" width="34" height="26"/>
<rect class="bx dash" x="250" y="180" width="34" height="26"/>
<rect class="bx dash" x="290" y="180" width="34" height="26"/>
<text class="s ac" x="107" y="222" text-anchor="middle">k</text>
<text class="s m" x="250" y="61">1 ≤ 2 → take 1</text>
<text class="s m" x="250" y="121">4 &gt; 2 → take 2</text>
<text class="s m" x="250" y="141">4 &gt; 3 → take 3</text>
<text class="s m" x="20" y="240">taking from R means every remaining L element is an inversion</text>
</svg>
<figcaption>The merge loop is one comparison and one write per output slot: O(n) per merge, O(n log n) overall.</figcaption>
</figure>

## Quicksort

Choose a pivot, partition the array so smaller elements are left and larger are right, then recurse on both sides. Partitioning is O(n) and the pivot lands in its final position, so the total cost is the cost of the recursion tree. With a random pivot the expected depth is Θ(log n), giving Θ(n log n) expected comparisons (about 1.386 n log₂ n). With a bad pivot (always the minimum or maximum) the tree degenerates into a chain and the cost is Θ(n²).

Bad pivots are common, not exotic: always taking the first or last element is O(n²) on already-sorted input, and Lomuto's partition is O(n²) when all elements are equal. Hoare's partition is the classic and does about three times fewer swaps than Lomuto on average. The fix for duplicates is a **three-way partition** (Dutch national flag): `less | equal | greater`, which also makes all-equal input O(n). Randomized pivots make the expected bound hold for every input without assuming randomness in the data.

Quicksort is in-place with O(log n) stack if you recurse on the smaller side first (O(n) naive), and it is not stable. Introsort bolts on a guarantee: quicksort until the recursion depth exceeds 2 log₂ n, then heapsort, and insertion sort below 16 elements. That is `std::sort` in libstdc++ and libc++, and the reason it has an O(n log n) worst case despite being quicksort-based. Java's primitive sort is dual-pivot quicksort; Go uses pdqsort. Quickselect reuses the partition to find the k-th element in O(n) average, O(n²) worst (median-of-medians makes it O(n) worst).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Lomuto partition of 3, 7, 2, 8, 5, 1, 4 with pivot 4. After scanning, 3, 2, 1 are left of the pivot and 5, 7, 8 are right. The final swap puts 4 at index 3. Each row highlights the cells that were swapped.">
<text class="h" x="20" y="22">Lomuto partition, pivot = 4 (last)</text>
<text class="s mono m" x="42" y="72" text-anchor="end">start</text>
<rect class="bx" x="50" y="48" width="44" height="30"/>
<text class="s mono" x="72" y="68" text-anchor="middle">3</text>
<rect class="bx" x="94" y="48" width="44" height="30"/>
<text class="s mono" x="116" y="68" text-anchor="middle">7</text>
<rect class="bx" x="138" y="48" width="44" height="30"/>
<text class="s mono" x="160" y="68" text-anchor="middle">2</text>
<rect class="bx" x="182" y="48" width="44" height="30"/>
<text class="s mono" x="204" y="68" text-anchor="middle">8</text>
<rect class="bx" x="226" y="48" width="44" height="30"/>
<text class="s mono" x="248" y="68" text-anchor="middle">5</text>
<rect class="bx" x="270" y="48" width="44" height="30"/>
<text class="s mono" x="292" y="68" text-anchor="middle">1</text>
<rect class="bxa" x="314" y="48" width="44" height="30"/>
<text class="s mono" x="336" y="68" text-anchor="middle">4</text>
<text class="s mono m" x="42" y="122" text-anchor="end">j = 2</text>
<rect class="bx" x="50" y="98" width="44" height="30"/>
<text class="s mono" x="72" y="118" text-anchor="middle">3</text>
<rect class="bxw" x="94" y="98" width="44" height="30"/>
<text class="s mono" x="116" y="118" text-anchor="middle">2</text>
<rect class="bxw" x="138" y="98" width="44" height="30"/>
<text class="s mono" x="160" y="118" text-anchor="middle">7</text>
<rect class="bx" x="182" y="98" width="44" height="30"/>
<text class="s mono" x="204" y="118" text-anchor="middle">8</text>
<rect class="bx" x="226" y="98" width="44" height="30"/>
<text class="s mono" x="248" y="118" text-anchor="middle">5</text>
<rect class="bx" x="270" y="98" width="44" height="30"/>
<text class="s mono" x="292" y="118" text-anchor="middle">1</text>
<rect class="bxa" x="314" y="98" width="44" height="30"/>
<text class="s mono" x="336" y="118" text-anchor="middle">4</text>
<text class="s mono m" x="42" y="172" text-anchor="end">j = 5</text>
<rect class="bx" x="50" y="148" width="44" height="30"/>
<text class="s mono" x="72" y="168" text-anchor="middle">3</text>
<rect class="bx" x="94" y="148" width="44" height="30"/>
<text class="s mono" x="116" y="168" text-anchor="middle">2</text>
<rect class="bxw" x="138" y="148" width="44" height="30"/>
<text class="s mono" x="160" y="168" text-anchor="middle">1</text>
<rect class="bx" x="182" y="148" width="44" height="30"/>
<text class="s mono" x="204" y="168" text-anchor="middle">8</text>
<rect class="bx" x="226" y="148" width="44" height="30"/>
<text class="s mono" x="248" y="168" text-anchor="middle">5</text>
<rect class="bxw" x="270" y="148" width="44" height="30"/>
<text class="s mono" x="292" y="168" text-anchor="middle">7</text>
<rect class="bxa" x="314" y="148" width="44" height="30"/>
<text class="s mono" x="336" y="168" text-anchor="middle">4</text>
<text class="s mono m" x="42" y="222" text-anchor="end">final</text>
<rect class="bx" x="50" y="198" width="44" height="30"/>
<text class="s mono" x="72" y="218" text-anchor="middle">3</text>
<rect class="bx" x="94" y="198" width="44" height="30"/>
<text class="s mono" x="116" y="218" text-anchor="middle">2</text>
<rect class="bx" x="138" y="198" width="44" height="30"/>
<text class="s mono" x="160" y="218" text-anchor="middle">1</text>
<rect class="bxo" x="182" y="198" width="44" height="30"/>
<text class="s mono" x="204" y="218" text-anchor="middle">4</text>
<rect class="bx" x="226" y="198" width="44" height="30"/>
<text class="s mono" x="248" y="218" text-anchor="middle">5</text>
<rect class="bx" x="270" y="198" width="44" height="30"/>
<text class="s mono" x="292" y="218" text-anchor="middle">7</text>
<rect class="bxw" x="314" y="198" width="44" height="30"/>
<text class="s mono" x="336" y="218" text-anchor="middle">8</text>
<text class="s m" x="376" y="80">i = 0</text>
<text class="s m" x="376" y="130">i = 1</text>
<text class="s m" x="376" y="180">i = 2</text>
<text class="s ok" x="376" y="230">pivot home</text>
<text class="s m" x="20" y="242">one O(n) pass, then recurse on the left and right parts</text>
</svg>
<figcaption>Lomuto keeps a boundary i of elements ≤ pivot; each smaller element is swapped to the front, then the pivot is swapped into place.</figcaption>
</figure>

## Counting sort

Counting sort works only for integer keys in a known range [0, k). Count each key, prefix-sum the counts to get each key's ending position, then place items back to front. Placing **right to left** is what preserves the input order of equal keys, so it is a stable sort, which is exactly what radix sort needs. Time O(n + k), space O(n + k). It is not a comparison sort, so the Ω(n log n) lower bound does not apply. If k is much larger than n the count array wastes memory; negative keys need an offset.

```python
def counting_sort(a, k):
    count = [0] * k
    for x in a:
        count[x] += 1
    for i in range(1, k):
        count[i] += count[i - 1]          # count[i] = end position of key i
    out = [0] * len(a)
    for x in reversed(a):                 # right to left keeps it stable
        count[x] -= 1
        out[count[x]] = x
    return out
```

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Counting sort of 2, 0, 2, 1 with keys 0 to 2. Counts are 1, 1, 2. Prefix end positions are 1, 2, 4. Filling right to left gives the output 0, 1, 2, 2, and the two equal 2s keep their input order.">
<text class="h" x="20" y="22">Counting sort: a = [2, 0, 2, 1], k = 3</text>
<text class="s m" x="20" y="54">input</text>
<rect class="bx" x="90" y="38" width="36" height="26"/>
<text class="s mono" x="108" y="55" text-anchor="middle">2</text>
<rect class="bx" x="126" y="38" width="36" height="26"/>
<text class="s mono" x="144" y="55" text-anchor="middle">0</text>
<rect class="bx" x="162" y="38" width="36" height="26"/>
<text class="s mono" x="180" y="55" text-anchor="middle">2</text>
<rect class="bx" x="198" y="38" width="36" height="26"/>
<text class="s mono" x="216" y="55" text-anchor="middle">1</text>
<text class="s m" x="20" y="104">counts</text>
<rect class="bxa" x="90" y="88" width="36" height="26"/>
<text class="s mono" x="108" y="105" text-anchor="middle">1</text>
<rect class="bxa" x="126" y="88" width="36" height="26"/>
<text class="s mono" x="144" y="105" text-anchor="middle">1</text>
<rect class="bxa" x="162" y="88" width="36" height="26"/>
<text class="s mono" x="180" y="105" text-anchor="middle">2</text>
<text class="s m" x="107" y="128" text-anchor="middle">0</text>
<text class="s m" x="141" y="128" text-anchor="middle">1</text>
<text class="s m" x="175" y="128" text-anchor="middle">2</text>
<text class="s m" x="20" y="164">end pos</text>
<rect class="bx" x="90" y="148" width="36" height="26"/>
<text class="s mono" x="108" y="165" text-anchor="middle">1</text>
<rect class="bx" x="126" y="148" width="36" height="26"/>
<text class="s mono" x="144" y="165" text-anchor="middle">2</text>
<rect class="bx" x="162" y="148" width="36" height="26"/>
<text class="s mono" x="180" y="165" text-anchor="middle">4</text>
<text class="s m" x="20" y="224">output</text>
<rect class="bxo" x="90" y="208" width="36" height="26"/>
<text class="s mono" x="108" y="225" text-anchor="middle">0</text>
<text class="s m" x="108" y="250" text-anchor="middle">a[1]</text>
<rect class="bxo" x="126" y="208" width="36" height="26"/>
<text class="s mono" x="144" y="225" text-anchor="middle">1</text>
<text class="s m" x="144" y="250" text-anchor="middle">a[3]</text>
<rect class="bxo" x="162" y="208" width="36" height="26"/>
<text class="s mono" x="180" y="225" text-anchor="middle">2</text>
<text class="s m" x="180" y="250" text-anchor="middle">a[0]</text>
<rect class="bxo" x="198" y="208" width="36" height="26"/>
<text class="s mono" x="216" y="225" text-anchor="middle">2</text>
<text class="s m" x="216" y="250" text-anchor="middle">a[2]</text>
<text class="s m" x="260" y="54">count each key</text>
<text class="s m" x="260" y="104">1×0, 1×1, 2×2</text>
<text class="s m" x="260" y="164">running sum</text>
<text class="s m" x="260" y="224">fill right to left</text>
<text class="s ok" x="260" y="250">→ stable</text>
<text class="s m" x="20" y="282">the two 2s come out in the same order they went in</text>
</svg>
<figcaption>The prefix sums give each key's end slot; walking the input backwards fills slots from the end, so equal keys keep their order.</figcaption>
</figure>

## Radix sort

LSD radix sort runs a stable counting sort per digit, least significant first, base b. After d passes the array is sorted, because every pass preserves the order the previous passes established. Time O(d(n + b)), space O(n + b): for 32-bit integers with 8-bit digits that is 4 passes over 256 buckets, often faster than comparison sort when n is large. MSD radix is recursive and suits strings and variable-length keys, but it is not necessarily stable. Negative integers need a bias or a sign-bit flip before the passes.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Radix sort of 170, 45, 75, 90. Sorting by units gives 170, 90, 45, 75. Sorting by tens gives 45, 170, 75, 90. Sorting by hundreds gives 45, 75, 90, 170.">
<text class="h" x="20" y="22">Radix sort (LSD), one stable pass per digit</text>
<text class="s m" x="84" y="60" text-anchor="end">input</text>
<rect class="bx" x="100" y="44" width="56" height="26"/>
<text class="s mono" x="128" y="61" text-anchor="middle">170</text>
<rect class="bx" x="156" y="44" width="56" height="26"/>
<text class="s mono" x="184" y="61" text-anchor="middle">45</text>
<rect class="bx" x="212" y="44" width="56" height="26"/>
<text class="s mono" x="240" y="61" text-anchor="middle">75</text>
<rect class="bx" x="268" y="44" width="56" height="26"/>
<text class="s mono" x="296" y="61" text-anchor="middle">90</text>
<text class="s m" x="84" y="116" text-anchor="end">by units</text>
<rect class="bx" x="100" y="100" width="56" height="26"/>
<text class="s mono" x="128" y="117" text-anchor="middle">170</text>
<rect class="bx" x="156" y="100" width="56" height="26"/>
<text class="s mono" x="184" y="117" text-anchor="middle">90</text>
<rect class="bx" x="212" y="100" width="56" height="26"/>
<text class="s mono" x="240" y="117" text-anchor="middle">45</text>
<rect class="bx" x="268" y="100" width="56" height="26"/>
<text class="s mono" x="296" y="117" text-anchor="middle">75</text>
<text class="s m" x="128" y="140" text-anchor="middle">0</text>
<text class="s m" x="184" y="140" text-anchor="middle">0</text>
<text class="s m" x="240" y="140" text-anchor="middle">5</text>
<text class="s m" x="296" y="140" text-anchor="middle">5</text>
<text class="s m" x="84" y="172" text-anchor="end">by tens</text>
<rect class="bx" x="100" y="156" width="56" height="26"/>
<text class="s mono" x="128" y="173" text-anchor="middle">45</text>
<rect class="bx" x="156" y="156" width="56" height="26"/>
<text class="s mono" x="184" y="173" text-anchor="middle">170</text>
<rect class="bx" x="212" y="156" width="56" height="26"/>
<text class="s mono" x="240" y="173" text-anchor="middle">75</text>
<rect class="bx" x="268" y="156" width="56" height="26"/>
<text class="s mono" x="296" y="173" text-anchor="middle">90</text>
<text class="s m" x="128" y="196" text-anchor="middle">4</text>
<text class="s m" x="184" y="196" text-anchor="middle">7</text>
<text class="s m" x="240" y="196" text-anchor="middle">7</text>
<text class="s m" x="296" y="196" text-anchor="middle">9</text>
<text class="s m" x="84" y="228" text-anchor="end">by hundreds</text>
<rect class="bxo" x="100" y="212" width="56" height="26"/>
<text class="s mono" x="128" y="229" text-anchor="middle">45</text>
<rect class="bxo" x="156" y="212" width="56" height="26"/>
<text class="s mono" x="184" y="229" text-anchor="middle">75</text>
<rect class="bxo" x="212" y="212" width="56" height="26"/>
<text class="s mono" x="240" y="229" text-anchor="middle">90</text>
<rect class="bxo" x="268" y="212" width="56" height="26"/>
<text class="s mono" x="296" y="229" text-anchor="middle">170</text>
<text class="s m" x="20" y="262">each pass is a stable counting sort</text>
<text class="s m" x="20" y="280">4 passes of 8 bits sort any 32-bit int</text>
</svg>
<figcaption>Stability is the whole proof: a later pass may reorder digits, but never breaks the order of equal digit values from earlier passes.</figcaption>
</figure>

## Stability, memory and guarantees

| Algorithm | Best | Average | Worst | Space | Stable | In-place |
|---|---|---|---|---|---|---|
| Insertion sort | O(n) | O(n²) | O(n²) | O(1) | yes | yes |
| Selection sort | O(n²) | O(n²) | O(n²) | O(1) | no (swap version) | yes |
| Bubble sort | O(n) | O(n²) | O(n²) | O(1) | yes | yes |
| Merge sort | O(n log n) | O(n log n) | O(n log n) | O(n) | yes | no |
| Quicksort | O(n log n) | O(n log n) | O(n²) | O(log n) | no | yes |
| Heapsort | O(n log n) | O(n log n) | O(n log n) | O(1) | no | yes |
| Counting sort | O(n + k) | O(n + k) | O(n + k) | O(n + k) | yes | no |
| Radix sort (LSD) | O(d(n + b)) | O(d(n + b)) | O(d(n + b)) | O(n + b) | yes | no |
| Timsort / Powersort | O(n) | O(n log n) | O(n log n) | O(n) | yes | no |

The "best case" column is where adaptivity shows up: insertion sort, bubble sort with an early exit, natural merge sort and Timsort all get O(n) on already-sorted data. Quicksort's best case is O(n log n) for a balanced pivot, or O(n) with a three-way partition when all keys are equal. Heapsort's advantage is the worst-case guarantee with O(1) space; its disadvantage is cache-unfriendly access and instability.

Stability is not academic. To sort records by grade, then by age within grade, you can either build a tuple key `(grade, age)` or sort by age first and then by grade with a stable sort. The second trick is how multi-key sorts were done before tuple keys, and it is still how `ORDER BY a, b`-style pipelines are reasoned about. An unstable sort can silently scramble the earlier key.

## Custom comparators

Every comparison API speaks one of two dialects:

- **Key function** (one argument → a value compared with `<`): Python `key=`, `operator.itemgetter`, Java `Comparator.comparing`, Rust `sort_by_key`.
- **Comparator** (two arguments → a result): negative / zero / positive in Java, JavaScript, C, Python's `cmp_to_key`; or `true` meaning "a comes before b" in C++.

```python
# key: one call per element, tuple = lexicographic multi-key
people.sort(key=lambda p: (p.department, -p.salary, p.name))

# old-style comparator: negative / zero / positive
from functools import cmp_to_key
def by_length_then_alpha(a, b):
    return len(a) - len(b) or (a > b) - (a < b)
words = sorted(words, key=cmp_to_key(by_length_then_alpha))
```

```java
// Java: natural order via Comparable, external order via Comparator
list.sort(Comparator.comparing(Student::grade)
                    .thenComparing(Student::name)
                    .reversed());
```

The contract matters more than the syntax. A comparator must be a **strict weak ordering**:

1. Irreflexive: `comp(a, a)` is false.
2. Asymmetric: if `comp(a, b)` then not `comp(b, a)`.
3. Transitive: `comp(a, b)` and `comp(b, c)` implies `comp(a, c)`.
4. Equivalence is transitive: if `a ~ b` and `b ~ c` then `a ~ c`, where `a ~ b` means neither precedes the other.

Java's `Comparator` states the same thing in sign language: `signum(compare(x, y)) == -signum(compare(y, x))`, transitivity, and `compare(x, y) == 0` implies `signum(compare(x, z)) == signum(compare(y, z))`. Both Java and C++ recommend that the order be **consistent with equals**: `compare(a, b) == 0` exactly when `a.equals(b)`. If it is not, sorted sets and maps misbehave, because they use the comparator, not `equals`, to decide membership.

Broken comparators are a classic source of "impossible" bugs:

- Returning a boolean where an int is expected (Java/JS): `false` becomes 0, so "less" is never reported.
- `return a - b` overflowing in C++/Java for large ints (use `Integer.compare`).
- Rock-paper-scissors: `a < b`, `b < c`, `c < a`. Non-transitive, so the sort can loop, crash or produce garbage. In C++ it is undefined behavior; MSVC's debug STL throws "invalid comparator".
- `return 0` for every pair: the sort is allowed to leave the input in any order.
- In Python, comparing `None` with an int raises `TypeError` halfway through, leaving the list partially sorted.

## Cyclic sort

If the array holds values from a known range, the value itself is the address. For values 1..n, value x belongs at index x − 1. So keep swapping `a[i]` with `a[a[i] - 1]` until `a[i]` is home or its home already holds an equal value. Every swap puts at least one value in its final place, so at most n swaps happen: O(n) time, O(1) extra space.

```python
def cyclic_sort(a):                  # values are 1..n
    i = 0
    while i < len(a):
        home = a[i] - 1
        if a[i] != a[home]:
            a[i], a[home] = a[home], a[i]    # one value lands home
        else:
            i += 1                    # home is right, or a duplicate
    return a
```

After the pass, index i tells the story:

- `a[i] != i + 1` and `a[a[i] - 1] == a[i]`: `a[i]` is a duplicate.
- `a[i] != i + 1`: `i + 1` is missing.
- Collect every mismatch: all duplicates, or all disappeared numbers.
- First missing positive: values ≤ 0 or > n cannot be the answer, so treat them as junk; place the rest, scan for the first `a[i] != i + 1`, and return `i + 1` (or `n + 1` if none).

Missing number from 0..n is the same idea with a shifted index, or simpler with the sum `n(n+1)/2 - sum(a)` or XOR of indices and values. Do not confuse cyclic sort with **cycle sort**, the O(n²) write-minimizing algorithm: same word, different thing. The pattern is also called "index as hash" or "sort by index".

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Cyclic sort trace on 3, 1, 4, 2. Swapping index 0 with index 2 gives 4, 1, 3, 2. Swapping index 0 with index 3 gives 2, 1, 3, 4. Swapping index 0 with index 1 gives 1, 2, 3, 4. Only three swaps were needed.">
<text class="h" x="20" y="22">Cyclic sort: swap a[i] with a[a[i] − 1]</text>
<text class="s m" x="20" y="58">i = 0</text>
<rect class="bxw" x="70" y="40" width="50" height="28"/>
<text class="s mono" x="95" y="59" text-anchor="middle">3</text>
<rect class="bx" x="120" y="40" width="50" height="28"/>
<text class="s mono" x="145" y="59" text-anchor="middle">1</text>
<rect class="bxw" x="170" y="40" width="50" height="28"/>
<text class="s mono" x="195" y="59" text-anchor="middle">4</text>
<rect class="bx" x="220" y="40" width="50" height="28"/>
<text class="s mono" x="245" y="59" text-anchor="middle">2</text>
<text class="s mono m" x="95" y="84" text-anchor="middle">0</text>
<text class="s mono m" x="145" y="84" text-anchor="middle">1</text>
<text class="s mono m" x="195" y="84" text-anchor="middle">2</text>
<text class="s mono m" x="245" y="84" text-anchor="middle">3</text>
<text class="s m" x="300" y="58">3 belongs at 2</text>
<text class="s m" x="20" y="118">i = 0</text>
<rect class="bxw" x="70" y="100" width="50" height="28"/>
<text class="s mono" x="95" y="119" text-anchor="middle">4</text>
<rect class="bx" x="120" y="100" width="50" height="28"/>
<text class="s mono" x="145" y="119" text-anchor="middle">1</text>
<rect class="bx" x="170" y="100" width="50" height="28"/>
<text class="s mono" x="195" y="119" text-anchor="middle">3</text>
<rect class="bxw" x="220" y="100" width="50" height="28"/>
<text class="s mono" x="245" y="119" text-anchor="middle">2</text>
<text class="s m" x="300" y="118">4 belongs at 3</text>
<text class="s m" x="20" y="178">i = 0</text>
<rect class="bxw" x="70" y="160" width="50" height="28"/>
<text class="s mono" x="95" y="179" text-anchor="middle">2</text>
<rect class="bxw" x="120" y="160" width="50" height="28"/>
<text class="s mono" x="145" y="179" text-anchor="middle">1</text>
<rect class="bx" x="170" y="160" width="50" height="28"/>
<text class="s mono" x="195" y="179" text-anchor="middle">3</text>
<rect class="bx" x="220" y="160" width="50" height="28"/>
<text class="s mono" x="245" y="179" text-anchor="middle">4</text>
<text class="s m" x="300" y="178">2 belongs at 1</text>
<text class="s m" x="20" y="238">done</text>
<rect class="bxo" x="70" y="220" width="50" height="28"/>
<text class="s mono" x="95" y="239" text-anchor="middle">1</text>
<rect class="bxo" x="120" y="220" width="50" height="28"/>
<text class="s mono" x="145" y="239" text-anchor="middle">2</text>
<rect class="bxo" x="170" y="220" width="50" height="28"/>
<text class="s mono" x="195" y="239" text-anchor="middle">3</text>
<rect class="bxo" x="220" y="220" width="50" height="28"/>
<text class="s mono" x="245" y="239" text-anchor="middle">4</text>
<text class="s ok" x="300" y="238">a[i] = i + 1</text>
<text class="s m" x="20" y="266">3 swaps for n = 4: each swap fixes at least one value</text>
</svg>
<figcaption>Every swap sends one value to its home index, so the while loop does at most n swaps: O(n) time, O(1) space.</figcaption>
</figure>

## Python in practice

- `list.sort()` sorts in place and returns `None`; `sorted(iterable)` returns a new list. `a = a.sort()` is the classic bug.
- Both are guaranteed stable, and `reverse=True` keeps stability (equal keys keep their input order). Slicing after the sort (`sorted(a, reverse=True)`) does not.
- The `key` function is called exactly once per element; the sort compares the keys, not the elements. This is the decorate-sort-undecorate (Schwartzian) pattern done internally.
- CPython uses a natural merge sort: Timsort through 3.10 and Powersort from 3.11. Worst case O(n log n), best case O(n) on runs, up to n/2 pointers of temporary space in the worst case.
- Tuples are compared lexicographically, so multi-key sorting is just a tuple key. Put the most significant field first.
- For top-k, `heapq.nlargest(k, xs)` is O(n log k), better than sorting all n when k is small. For k-th element, quickselect is O(n) average.
- NumPy's `np.sort` defaults to quicksort (not stable); pass `kind='stable'` when ties matter. pandas `sort_values` also defaults to `kind='quicksort'`; use `kind='stable'` for a stable sort.

## Interview recipes

- **Sort first** when order unlocks two pointers (pair sum), intervals (merge, meeting rooms), greedy (activity selection), or deduplication.
- **Dutch flag**: sort 0/1/2 or partition around a pivot in one pass, O(n), O(1), not stable.
- **K-th largest**: quickselect average O(n), heap O(n log k), full sort O(n log n).
- **Merge intervals**: sort by start, then merge while `next.start <= current.end`.
- **Meeting rooms / non-overlapping intervals**: sort by end and greedily keep the earliest finish.
- **Largest number**: comparator `a + b` versus `b + a` (descending), then join.
- **Inversion count / reverse pairs**: merge sort and count while merging.
- **Frequency sort**: `Counter` then sort by `(-count, value)`.
- **Cyclic sort family**: missing number, first missing positive, find the duplicate, all duplicates, all disappeared, set mismatch.
- **Custom order**: map each value to its rank in the desired order, then sort by that rank.
- **Version strings**: split into int/token tuples, then sort.

## Pitfalls

- A comparator that is not a strict weak ordering is undefined behavior in C++ and can silently corrupt Java/JS sorts too.
- `a - b` overflows for large ints in fixed-width languages; use `Integer.compare` / `(a > b) - (a < b)`.
- Mixing types in Python 3 (`None` with `int`, `str` with `int`) raises `TypeError` mid-sort.
- Sorting a dict iterates its keys; use `d.items()` with a key for values.
- Counting/radix sort silently break on negative numbers unless you offset or flip the sign bit.
- Quicksort with a first/last pivot is O(n²) on sorted input; shuffle or use a median/random pivot.
- Recursive merge/quick sort can hit Python's recursion limit around 1000; for 10^5 elements use an iterative version or raise the limit deliberately.
- Stability is lost when you reverse the result by slicing, or when you use an unstable sort for the second key of a two-pass sort.

## Deep reads

### Source 1: Wikipedia — Merge sort
**URL:** https://en.wikipedia.org/wiki/Merge_sort

- "Most implementations of merge sort are stable", and the worst-case time is O(n log n) comparisons, with recurrence T(n) = 2T(n/2) + n.
- Invented by John von Neumann in 1945; a bottom-up description appeared in a 1948 Goldstine–von Neumann report.
- The common array implementation is not in-place and needs O(n) auxiliary memory; linked-list versions need O(1) auxiliary.
- Best case is Ω(n log n) typically, but Ω(n) for the natural variant that exploits existing runs.

### Source 2: Wikipedia — Quicksort
**URL:** https://en.wikipedia.org/wiki/Quicksort

- Worst case O(n²), best O(n log n) (O(n) with a three-way partition on equal keys), average O(n log n); auxiliary space O(log n) with Hoare's scheme, O(n) naive.
- "Most implementations of quicksort are not stable."
- Lomuto's scheme is "inferior to Hoare's scheme because it does three times more swaps on average and degrades to O(n²) runtime when all elements are equal."
- Always choosing the last element as pivot "results in poor performance O(n²) on already sorted arrays, or arrays of identical elements."
- Expected comparisons with a random pivot: 1.386 n log n.

### Source 3: Wikipedia — Counting sort
**URL:** https://en.wikipedia.org/wiki/Counting_sort

- Sorts objects by small positive integer keys; counts keys, prefix-sums the counts to get positions, then writes the output.
- "It is often used as a subroutine in radix sort."
- Not a comparison sort, "so the Ω(n log n) lower bound for comparison sorting will not apply."
- "Because of its application to radix sorting, counting sort must be a stable sort."
- Time and space O(n + k), where k is the key range.

### Source 4: Wikipedia — Radix sort
**URL:** https://en.wikipedia.org/wiki/Radix_sort

- A non-comparative sort that distributes elements into buckets by digit; LSD starts at the least significant digit, MSD at the most significant.
- "LSD sorts are generally stable sorts"; MSD sorts "are not necessarily stable."
- The first memory-efficient computer radix sort was Harold H. Seward's at MIT in 1954, using a counting pass to size buckets before allocating.
- Space O(d + n) for the recursive MSD formulation.

### Source 5: Wikipedia — Sorting algorithm
**URL:** https://en.wikipedia.org/wiki/Sorting_algorithm

- Output must be monotonic and a permutation of the input.
- "Stability: stable sorting algorithms maintain the relative order of records with equal keys."
- Comparison sorts need at least n log n − 1.4427 n + O(log n) comparisons in the worst case; non-comparison sorts such as counting sort can do better.
- In-place strictly means O(1) extra memory; O(log n) is often accepted as in-place in practice.

### Source 6: Wikipedia — Decision tree model
**URL:** https://en.wikipedia.org/wiki/Decision_tree_model

- Decision trees model algorithms whose only queries are comparisons with a small number of outcomes; worst-case time is the tree depth.
- "A decision tree argument is used to show that a comparison sort of n items must make n log(n) comparisons."
- For comparison sorts the query is a comparison of two items with two outcomes.

### Source 7: Wikipedia — Timsort
**URL:** https://en.wikipedia.org/wiki/Timsort

- Implemented by Tim Peters in 2002 for Python; finds existing ordered runs and merges them with a balanced merge policy.
- Stable, adaptive, O(n log n) worst case, O(n) best case on already-ordered data.
- Also used for object arrays in Java SE 7, Android, GNU Octave, V8 (historically) and Swift.
- Python switched to Powersort in 3.11, a drop-in replacement with a better merge policy.

### Source 8: Wikipedia — Powersort
**URL:** https://en.wikipedia.org/wiki/Powersort

- The default list sort in CPython since 3.11; also used by NumPy, PyPy, AssemblyScript, WebKit and V8.
- Builds on Timsort and replaces its merge-policy heuristic with one derived from nearly optimal binary search trees.
- "Like Timsort, Powersort is stable and comparison-based."

### Source 9: Tim Peters — CPython `Objects/listsort.txt`
**URL:** https://raw.githubusercontent.com/python/cpython/main/Objects/listsort.txt

- The primary design note for Timsort: "an adaptive, stable, natural mergesort."
- It identifies runs left to right and merges them "intelligently"; descending runs are reversed, short runs are extended with binary insertion sort.
- Galloping mode speeds up merges when one run wins many comparisons in a row.
- The temporary array can hold as many as N/2 pointers (2N extra bytes on 32-bit boxes).
- It can need fewer than lg(N!) comparisons on partially ordered arrays, as few as N−1.

### Source 10: Python documentation — Sorting HOWTO
**URL:** https://docs.python.org/3/howto/sorting.html

- "The key function is called exactly once for each input record", which is why key= is fast.
- Decorate-sort-undecorate: decorate with sort keys, sort, undecorate. Tuple comparison makes multi-key sorting trivial.
- "The reverse parameter still maintains sort stability (so that records with equal keys retain the original order)."
- Comparison functions (two arguments) are the other dialect; `cmp_to_key` adapts them.

### Source 11: Python documentation — `list.sort`
**URL:** https://docs.python.org/3/library/stdtypes.html

- Signature `sort(*, key=None, reverse=False)`; sorts in place "using only comparisons between items."
- "The sort() method is guaranteed to be stable."
- If a comparison raises, "the list will likely be left in a partially modified state."
- `functools.cmp_to_key()` converts a 2.x-style comparison function to a key function.

### Source 12: Python documentation — `functools.cmp_to_key`
**URL:** https://docs.python.org/3/library/functools.html

- "Transform an old-style comparison function to a key function."
- A comparison function "returns a negative number for less-than, zero for equality, or a positive number for greater-than."
- Used with `sorted`, `min`, `max`, `heapq.nlargest`, `heapq.nsmallest`, `itertools.groupby`.
- The wrapper is a class with `__lt__`, so it works anywhere a key works.

### Source 13: Java documentation — `Comparator`
**URL:** https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/util/Comparator.html

- "A comparison function, which imposes a total ordering on some collection of objects."
- `compare` returns "a negative integer, zero, or a positive integer" as the first argument is less than, equal to, or greater than the second.
- Implementors must ensure `signum(compare(x, y)) == -signum(compare(y, x))`, transitivity, and that `compare(x, y) == 0` implies `signum(compare(x, z)) == signum(compare(y, z))`.
- An order "consistent with equals" has `compare(e1, e2) == 0` exactly when `e1.equals(e2)`; otherwise sorted sets/maps behave strangely.
- `reversed()` and `thenComparing()` build new comparators from old ones.

### Source 14: Java documentation — `Comparable`
**URL:** https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/lang/Comparable.html

- `compareTo` defines the class's "natural ordering".
- It is strongly recommended that natural orderings be consistent with equals; sorted sets without a comparator misbehave otherwise.
- `e.compareTo(null)` should throw `NullPointerException` even though `e.equals(null)` is false.

### Source 15: Java documentation — `Arrays`
**URL:** https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/util/Arrays.html

- For object arrays, `sort` is stable: "the algorithm used by sort(Object[]) does not have to be a MergeSort, but it does have to be stable."
- Primitive overloads use Dual-Pivot Quicksort (Yaroslavskiy, Bentley, Bloch) as an implementation note.
- Implementation notes are not part of the specification; only the documented contract is.

### Source 16: cppreference — `Compare` named requirement
**URL:** https://en.cppreference.com/w/cpp/named_req/Compare

- `comp(a, b)` is true when a precedes b in the strict weak ordering.
- Required properties include `comp(a, a) == false`, asymmetry, transitivity, and transitivity of equivalence (`equiv(a, b)` is `!comp(a, b) && !comp(b, a)`).
- "comp induces a strict total ordering on the equivalence classes determined by equiv."

### Source 17: cppreference — `std::sort`
**URL:** https://en.cppreference.com/w/cpp/algorithm/sort

- O(N log N) comparisons on average and worst case.
- "The order of equivalent elements is not guaranteed to be preserved" (not stable).
- `comp` must satisfy Compare.

### Source 18: cppreference — `std::stable_sort`
**URL:** https://en.cppreference.com/w/cpp/algorithm/stable_sort

- "The order of equivalent elements is guaranteed to be preserved."
- O(N log² N) comparisons when no extra memory is available; O(N log N) with enough memory.

### Source 19: MDN — `Array.prototype.sort`
**URL:** https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array/sort

- Sorts in place and returns the same array.
- Default order converts elements to strings and compares UTF-16 code units, so `[10, 9, 1]` becomes `[1, 10, 9]`.
- `compareFn` returns negative (a first), positive (b first), or zero (equal); `undefined` elements go to the end.
- Modern engines use a stable sort (required since ES2019).

### Source 20: V8 blog — `Array.prototype.sort`
**URL:** https://v8.dev/blog/array-sort

- V8 made `Array.prototype.sort` stable in v7.0 / Chrome 70.
- The spec allows engines to skip work when user code cannot observe the order, but user comparators force real sorting.
- Holes and `undefined` are collected, sorted separately, and written back after the non-undefined values.

### Source 21: Princeton Algorithms 4e — Merge sort
**URL:** https://algs4.cs.princeton.edu/22mergesort/

- "Mergesort guarantees to sort an array of N items in time proportional to N log N, no matter what the input."
- The merge copies to an auxiliary array and merges back, which is the O(n) space cost.
- It is the canonical divide-and-conquer sorting algorithm.

### Source 22: Princeton Algorithms 4e — Quicksort
**URL** https://algs4.cs.princeton.edu/23quicksort/

- "It is in-place (uses only a small auxiliary stack), requires time proportional to N log N on the average, and has an extremely short inner loop."
- Partitioning leaves `a[j]` in its final place for some j.
- Shuffling before sorting defends against adversarial or sorted inputs.

### Source 23: Princeton Algorithms 4e — Elementary sorts
**URL:** https://algs4.cs.princeton.edu/21elementary/

- Selection sort uses ~n²/2 compares and n exchanges.
- Insertion sort uses ~n²/4 compares and ~n²/4 exchanges on random data of distinct keys; it is much better on partially sorted arrays.
- Both are O(n²) worst case; insertion is adaptive and stable, the usual selection-sort swap version is not.

### Source 24: Wikipedia — Dutch national flag problem
**URL:** https://en.wikipedia.org/wiki/Dutch_national_flag_problem

- Proposed by Edsger Dijkstra; three groups (red, white, blue) in one pass.
- It is the three-way partition used by quicksort variants that must handle repeated elements.
- The invariant: bottom group | middle group | unknown | top group.

### Source 25: Wikipedia — Permutation
**URL:** https://en.wikipedia.org/wiki/Permutation

- Every permutation decomposes into disjoint cycles, which are the orbits of the permutation.
- A cycle of k elements is a k-cycle; a fixed point is a 1-cycle.
- Cycle notation `(1 3 2)(4)` is the compact way to write it.
- Cycle decomposition is the mathematical basis of cyclic sort: each value points at its home index.

### Source 26: Wikipedia — Cycle sort
**URL:** https://en.wikipedia.org/wiki/Cycle_sort

- Factors the permutation into cycles and rotates each cycle into place.
- Minimizes the number of writes, which matters for flash/EEPROM.
- It is an in-place algorithm with O(n²) comparison cost; not to be confused with the O(n) cyclic-sort pattern.

### Source 27: Educative — Cyclic sort pattern
**URL:** https://www.educative.io/courses/grokking-coding-interview-patterns/cyclic-sort

- The problem: given n distinct integers in [1, n], sort them in place in O(n) time and O(1) extra space.
- Because the values are exactly a permutation, value x's correct index is x − 1.
- The swap loop ends when the value is home or a duplicate occupies the home.
- The pattern generalizes to missing/duplicate problems by scanning for index–value mismatches after the placement pass.

### Source 28: GeeksforGeeks — Radix sort
**URL:** https://www.geeksforgeeks.org/radix-sort/

- Non-comparison sort for integers or fixed-length strings; distributes into buckets digit by digit.
- "We use a stable algorithm like Counting Sort to sort the individual digits so that the overall algorithm remains stable."
- Number of passes equals the number of digits of the maximum value.

### Source 29: GeeksforGeeks — Counting sort
**URL:** https://www.geeksforgeeks.org/counting-sort/

- Efficient when the key range is small relative to n.
- Prefix sums of the count array give each element's position.
- If the range is much larger than n log n, a comparison sort such as merge sort is a better choice.

### Source 30: GeeksforGeeks — Missing number
**URL:** https://www.geeksforgeeks.org/find-the-missing-number/

- The array is a permutation of 1..n with one element missing.
- Sum formula: expected n(n+1)/2 minus the actual sum.
- XOR of all values and all indices gives the missing value without overflow.

### Source 31: GeeksforGeeks — First missing positive
**URL:** https://www.geeksforgeeks.org/find-the-smallest-positive-number-missing-from-an-unsorted-array/

- Find the smallest positive integer absent from the array.
- Values ≤ 0 can never be the answer; answer is in 1..n+1.
- Index placement (cyclic sort) gives O(n) time and O(1) space.

### Source 32: GeeksforGeeks — Find duplicates in O(n) time and O(1) space
**URL:** https://www.geeksforgeeks.org/find-duplicates-in-on-time-and-constant-extra-space/

- Hash map is the O(n) time, O(n) space baseline.
- Index marking (negate the value at `abs(x)-1`) or cyclic placement gets O(1) space.
- Both rely on the values being in a known range so the value can serve as an index.

### Source 33: Wikipedia — Introsort
**URL:** https://en.wikipedia.org/wiki/Introsort

- Musser, 1997: quicksort, switching to heapsort when recursion depth exceeds a logarithmic limit, and to insertion sort for small partitions.
- The usual depth limit is 2 log₂ n; the usual insertion threshold is 16.
- Gives quicksort's practical speed with heapsort's O(n log n) worst case; it is the basis of `std::sort`.

### Source 34: Wikipedia — Quickselect
**URL:** https://en.wikipedia.org/wiki/Quickselect

- Same partition as quicksort but only recurses into the side containing the k-th element.
- Average O(n), worst O(n²); median-of-medians pivots make it O(n) worst case.
- It is the standard in-memory selection algorithm when you do not need a full sort.

### Source 35: Wikipedia — External sorting
**URL:** https://en.wikipedia.org/wiki/External_sorting

- Needed when the data does not fit in RAM; disk or tape is the external memory.
- External merge sort: sort chunks that fit in memory, write runs, then k-way merge them.
- A k-way merge with a heap costs O(N log k) comparisons.

### Source 36: Baeldung — Quicksort vs Mergesort
**URL:** https://www.baeldung.com/cs/quicksort-vs-mergesort

- Quicksort is typically faster in practice: in-place, cache-friendly, low constant factors.
- Merge sort guarantees O(n log n) and is stable; quicksort is O(n²) worst case and unstable.
- Merge sort is preferred for linked lists and when stability or a worst-case guarantee matters.

### Source 37: NumPy documentation — `numpy.sort`
**URL:** https://numpy.org/doc/stable/reference/generated/numpy.sort.html

- `kind` is one of `quicksort` (default), `mergesort`, `heapsort`, `stable`.
- Only `mergesort`, `timsort` and `stable` are stable; quicksort and heapsort are not.
- `mergesort` and `stable` may use Timsort or radix sort depending on the data type.
- Work space: O(1) for quicksort/heapsort, about n/2 for the stable variants.

### Source 38: pandas documentation — `DataFrame.sort_values`
**URL:** https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sort_values.html

- `kind` defaults to `quicksort`; `mergesort`/`stable` are available when ties must keep their order.
- `na_position` controls where NaNs go (`last` by default).
- `by` takes one or more columns, and `ascending` can be a list per column.
