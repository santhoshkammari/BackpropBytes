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

<figure class="dg">
<svg viewBox="0 0 460 322" role="img" aria-label="Fenwick tree with n = 8. Each tree[i] covers positions from i minus lsb(i) plus 1 up to i. prefix(7) adds tree[7], tree[6] and tree[4], which cover 7, 5..6 and 1..4."><title>Fenwick tree with n = 8. Each tree[i] covers positions from i minus lsb(i) plus 1 up to i. prefix(7) adds tree[7], tree[6] and tree[4], which cover 7, 5..6 and 1..4.</title><desc>The three highlighted cells tile positions 1 to 7 exactly, so prefix(7) needs only three adds.</desc>
<text class="h" x="20" y="22">tree[i] covers (i − lsb(i), i]</text>
<text class="s m" x="20" y="48">position</text>
<text class="s m" x="159" y="48" text-anchor="middle">1</text>
<text class="s m" x="197" y="48" text-anchor="middle">2</text>
<text class="s m" x="235" y="48" text-anchor="middle">3</text>
<text class="s m" x="273" y="48" text-anchor="middle">4</text>
<text class="s m" x="311" y="48" text-anchor="middle">5</text>
<text class="s m" x="349" y="48" text-anchor="middle">6</text>
<text class="s m" x="387" y="48" text-anchor="middle">7</text>
<text class="s m" x="425" y="48" text-anchor="middle">8</text>
<text class="mono" x="20" y="75">t[1] 0001</text>
<rect class="bx" x="142" y="56" width="34" height="24" rx="3"/>
<text class="s" x="159" y="73" text-anchor="middle">1</text>
<text class="mono" x="20" y="105">t[2] 0010</text>
<rect class="bx" x="142" y="86" width="72" height="24" rx="3"/>
<text class="s" x="178" y="103" text-anchor="middle">1..2</text>
<text class="mono" x="20" y="135">t[3] 0011</text>
<rect class="bx" x="218" y="116" width="34" height="24" rx="3"/>
<text class="s" x="235" y="133" text-anchor="middle">3</text>
<text class="mono" x="20" y="165">t[4] 0100</text>
<rect class="bxa" x="142" y="146" width="148" height="24" rx="3"/>
<text class="s ac" x="216" y="163" text-anchor="middle">1..4</text>
<text class="mono" x="20" y="195">t[5] 0101</text>
<rect class="bx" x="294" y="176" width="34" height="24" rx="3"/>
<text class="s" x="311" y="193" text-anchor="middle">5</text>
<text class="mono" x="20" y="225">t[6] 0110</text>
<rect class="bxa" x="294" y="206" width="72" height="24" rx="3"/>
<text class="s ac" x="330" y="223" text-anchor="middle">5..6</text>
<text class="mono" x="20" y="255">t[7] 0111</text>
<rect class="bxa" x="370" y="236" width="34" height="24" rx="3"/>
<text class="s ac" x="387" y="253" text-anchor="middle">7</text>
<text class="mono" x="20" y="285">t[8] 1000</text>
<rect class="bx" x="142" y="266" width="300" height="24" rx="3"/>
<text class="s" x="292" y="283" text-anchor="middle">1..8</text>
<path class="la dash" d="M406,54 V294"/>
<text class="mono ac" x="20" y="314">prefix(7) = t[7] + t[6] + t[4]</text>
</svg>
<figcaption>The three highlighted cells tile positions 1 to 7 exactly, so prefix(7) needs only three adds.</figcaption>
</figure>

A **range sum** [l, r] is just two prefix queries: `prefix(r) − prefix(l−1)`. The Fenwick tree also gives a third operation the prefix-sum array can't: the **rank query** — given a target sum, walk *down* a third "search tree" to find the index where the cumulative sum first reaches it.

<figure class="dg">
<svg viewBox="0 0 470 278" role="img" aria-label="Query 7 walks 7, 6, 4, 0 by subtracting lsb. Update 3 walks 3, 4, 8, then 16 is past n = 8 and stops."><title>Query 7 walks 7, 6, 4, 0 by subtracting lsb. Update 3 walks 3, 4, 8, then 16 is past n = 8 and stops.</title><desc>Query drops the lowest set bit each step; update adds it, so both walks take at most about log n steps.</desc>
<defs><marker id="d199bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d199bn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">query(7): i −= lsb(i)</text>
<text class="h" x="250" y="24">update(3): i += lsb(i)</text>
<rect class="bxa" x="50" y="44" width="120" height="30" rx="5"/>
<text class="mono" x="110" y="64" text-anchor="middle">7 = 0111</text>
<rect class="bxo" x="290" y="44" width="120" height="30" rx="5"/>
<text class="mono" x="350" y="64" text-anchor="middle">3 = 0011</text>
<path class="la" d="M110,74 V98" marker-end="url(#d199bm)"/>
<text class="s ac" x="120" y="91">−1</text>
<path class="lo" d="M350,74 V98" marker-end="url(#d199bn)"/>
<text class="s ok" x="360" y="91">+1</text>
<rect class="bxa" x="50" y="100" width="120" height="30" rx="5"/>
<text class="mono" x="110" y="120" text-anchor="middle">6 = 0110</text>
<rect class="bxo" x="290" y="100" width="120" height="30" rx="5"/>
<text class="mono" x="350" y="120" text-anchor="middle">4 = 0100</text>
<path class="la" d="M110,130 V154" marker-end="url(#d199bm)"/>
<text class="s ac" x="120" y="147">−2</text>
<path class="lo" d="M350,130 V154" marker-end="url(#d199bn)"/>
<text class="s ok" x="360" y="147">+4</text>
<rect class="bxa" x="50" y="156" width="120" height="30" rx="5"/>
<text class="mono" x="110" y="176" text-anchor="middle">4 = 0100</text>
<rect class="bxo" x="290" y="156" width="120" height="30" rx="5"/>
<text class="mono" x="350" y="176" text-anchor="middle">8 = 1000</text>
<path class="la" d="M110,186 V210" marker-end="url(#d199bm)"/>
<text class="s ac" x="120" y="203">−4</text>
<path class="lo" d="M350,186 V210" marker-end="url(#d199bn)"/>
<text class="s ok" x="360" y="203">+8</text>
<rect class="bx" x="50" y="212" width="120" height="30" rx="5"/>
<text class="mono m" x="110" y="232" text-anchor="middle">0: stop</text>
<rect class="bx" x="290" y="212" width="120" height="30" rx="5"/>
<text class="mono m" x="350" y="232" text-anchor="middle">16 &gt; 8: stop</text>
<text class="s ac" x="20" y="266">adds t[7], t[6], t[4]</text>
<text class="s ok" x="250" y="266">changes t[3], t[4], t[8]</text>
</svg>
<figcaption>Query drops the lowest set bit each step; update adds it, so both walks take at most about log n steps.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 410" role="img" aria-label="Add 3 to a[0..6) on a tree over 8 elements. Only nodes [0,4) and [4,6) get a lazy +3; the six leaves are not touched. Later a query going into [0,4) pushes the +3 down to [0,2) and [2,4) and clears it."><title>Add 3 to a[0..6) on a tree over 8 elements. Only nodes [0,4) and [4,6) get a lazy +3; the six leaves are not touched. Later a query going into [0,4) pushes the +3 down to [0,2) and [2,4) and clears it.</title><desc>A range add stops at the few nodes that fully fit the range; their children get the +3 only when a later visit pushes it down.</desc>
<defs><marker id="d199dm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">add 3 to a[0..6)</text>
<path class="ln" d="M234,74 L126,96"/>
<path class="ln" d="M234,74 L342,96"/>
<path class="ln" d="M126,134 L72,156"/>
<path class="ln" d="M126,134 L180,156"/>
<path class="ln" d="M342,134 L288,156"/>
<path class="ln" d="M342,134 L396,156"/>
<path class="ln" d="M72,194 L45,216"/>
<path class="ln" d="M72,194 L99,216"/>
<path class="ln" d="M180,194 L153,216"/>
<path class="ln" d="M180,194 L207,216"/>
<path class="ln" d="M288,194 L261,216"/>
<path class="ln" d="M288,194 L315,216"/>
<path class="ln" d="M396,194 L369,216"/>
<path class="ln" d="M396,194 L423,216"/>
<rect class="bx" x="204" y="36" width="60" height="38" rx="4"/>
<text class="s" x="234" y="60" text-anchor="middle">[0,8)</text>
<rect class="bxa" x="96" y="96" width="60" height="38" rx="4"/>
<text class="s" x="126" y="112" text-anchor="middle">[0,4)</text>
<text class="s ac" x="126" y="128" text-anchor="middle">lazy +3</text>
<rect class="bx" x="312" y="96" width="60" height="38" rx="4"/>
<text class="s" x="342" y="120" text-anchor="middle">[4,8)</text>
<rect class="bx" x="42" y="156" width="60" height="38" rx="4"/>
<text class="s" x="72" y="180" text-anchor="middle">[0,2)</text>
<rect class="bx" x="150" y="156" width="60" height="38" rx="4"/>
<text class="s" x="180" y="180" text-anchor="middle">[2,4)</text>
<rect class="bxa" x="258" y="156" width="60" height="38" rx="4"/>
<text class="s" x="288" y="172" text-anchor="middle">[4,6)</text>
<text class="s ac" x="288" y="188" text-anchor="middle">lazy +3</text>
<rect class="bx" x="366" y="156" width="60" height="38" rx="4"/>
<text class="s" x="396" y="180" text-anchor="middle">[6,8)</text>
<rect class="bx" x="23" y="216" width="44" height="30" rx="4"/>
<text class="s m" x="45" y="236" text-anchor="middle">a0</text>
<rect class="bx" x="77" y="216" width="44" height="30" rx="4"/>
<text class="s m" x="99" y="236" text-anchor="middle">a1</text>
<rect class="bx" x="131" y="216" width="44" height="30" rx="4"/>
<text class="s m" x="153" y="236" text-anchor="middle">a2</text>
<rect class="bx" x="185" y="216" width="44" height="30" rx="4"/>
<text class="s m" x="207" y="236" text-anchor="middle">a3</text>
<rect class="bx" x="239" y="216" width="44" height="30" rx="4"/>
<text class="s m" x="261" y="236" text-anchor="middle">a4</text>
<rect class="bx" x="293" y="216" width="44" height="30" rx="4"/>
<text class="s m" x="315" y="236" text-anchor="middle">a5</text>
<rect class="bx" x="347" y="216" width="44" height="30" rx="4"/>
<text class="s m" x="369" y="236" text-anchor="middle">a6</text>
<rect class="bx" x="401" y="216" width="44" height="30" rx="4"/>
<text class="s m" x="423" y="236" text-anchor="middle">a7</text>
<path class="lw dash" d="M23,254 v6 H337 v-6"/>
<text class="s wa" x="180" y="276" text-anchor="middle">6 leaves not touched</text>
<line class="gr" x1="20" y1="290" x2="460" y2="290"/>
<text class="h" x="20" y="314">later, a query goes into [0,4): push</text>
<rect class="bx" x="190" y="326" width="100" height="34" rx="4"/>
<text class="s" x="240" y="348" text-anchor="middle">[0,4) lazy 0</text>
<rect class="bxa" x="60" y="368" width="100" height="34" rx="4"/>
<text class="s ac" x="110" y="390" text-anchor="middle">[0,2) +3</text>
<rect class="bxa" x="320" y="368" width="100" height="34" rx="4"/>
<text class="s ac" x="370" y="390" text-anchor="middle">[2,4) +3</text>
<path class="la" d="M190,350 L162,374" marker-end="url(#d199dm)"/>
<path class="la" d="M290,350 L318,374" marker-end="url(#d199dm)"/>
</svg>
<figcaption>A range add stops at the few nodes that fully fit the range; their children get the +3 only when a later visit pushes it down.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Iterative segment tree for a = 5, 3, 7, 9, 6, 4, 1, 2. Root t[1] = 37. Query sum of a[1..5] uses nodes t[9] = 3, t[5] = 16 and t[6] = 10, total 29. Below, the same tree as a flat array of size 16 with leaves in t[8..15]."><title>Iterative segment tree for a = 5, 3, 7, 9, 6, 4, 1, 2. Root t[1] = 37. Query sum of a[1..5] uses nodes t[9] = 3, t[5] = 16 and t[6] = 10, total 29. Below, the same tree as a flat array of size 16 with leaves in t[8..15].</title><desc>Node i has children 2i and 2i+1; the query adds just three whole nodes that exactly cover positions 1 to 5.</desc>
<path class="ln" d="M234,58 L126,80"/>
<path class="ln" d="M234,58 L342,80"/>
<path class="ln" d="M126,118 L72,140"/>
<path class="ln" d="M126,118 L180,140"/>
<path class="ln" d="M342,118 L288,140"/>
<path class="ln" d="M342,118 L396,140"/>
<path class="ln" d="M72,178 L45,200"/>
<path class="ln" d="M72,178 L99,200"/>
<path class="ln" d="M180,178 L153,200"/>
<path class="ln" d="M180,178 L207,200"/>
<path class="ln" d="M288,178 L261,200"/>
<path class="ln" d="M288,178 L315,200"/>
<path class="ln" d="M396,178 L369,200"/>
<path class="ln" d="M396,178 L423,200"/>
<rect class="bx" x="206" y="20" width="56" height="38" rx="4"/>
<text class="s m" x="234" y="35" text-anchor="middle">t[1]</text>
<text class="mono" x="234" y="52" text-anchor="middle">37</text>
<rect class="bx" x="98" y="80" width="56" height="38" rx="4"/>
<text class="s m" x="126" y="95" text-anchor="middle">t[2]</text>
<text class="mono" x="126" y="112" text-anchor="middle">24</text>
<rect class="bx" x="314" y="80" width="56" height="38" rx="4"/>
<text class="s m" x="342" y="95" text-anchor="middle">t[3]</text>
<text class="mono" x="342" y="112" text-anchor="middle">13</text>
<rect class="bx" x="44" y="140" width="56" height="38" rx="4"/>
<text class="s m" x="72" y="155" text-anchor="middle">t[4]</text>
<text class="mono" x="72" y="172" text-anchor="middle">8</text>
<rect class="bxa" x="152" y="140" width="56" height="38" rx="4"/>
<text class="s m" x="180" y="155" text-anchor="middle">t[5]</text>
<text class="mono ac" x="180" y="172" text-anchor="middle">16</text>
<rect class="bxa" x="260" y="140" width="56" height="38" rx="4"/>
<text class="s m" x="288" y="155" text-anchor="middle">t[6]</text>
<text class="mono ac" x="288" y="172" text-anchor="middle">10</text>
<rect class="bx" x="368" y="140" width="56" height="38" rx="4"/>
<text class="s m" x="396" y="155" text-anchor="middle">t[7]</text>
<text class="mono" x="396" y="172" text-anchor="middle">3</text>
<rect class="bx" x="20" y="200" width="50" height="38" rx="4"/>
<text class="s m" x="45" y="215" text-anchor="middle">t[8]</text>
<text class="mono" x="45" y="232" text-anchor="middle">5</text>
<rect class="bxa" x="74" y="200" width="50" height="38" rx="4"/>
<text class="s m" x="99" y="215" text-anchor="middle">t[9]</text>
<text class="mono ac" x="99" y="232" text-anchor="middle">3</text>
<rect class="bx" x="128" y="200" width="50" height="38" rx="4"/>
<text class="s m" x="153" y="215" text-anchor="middle">t[10]</text>
<text class="mono" x="153" y="232" text-anchor="middle">7</text>
<rect class="bx" x="182" y="200" width="50" height="38" rx="4"/>
<text class="s m" x="207" y="215" text-anchor="middle">t[11]</text>
<text class="mono" x="207" y="232" text-anchor="middle">9</text>
<rect class="bx" x="236" y="200" width="50" height="38" rx="4"/>
<text class="s m" x="261" y="215" text-anchor="middle">t[12]</text>
<text class="mono" x="261" y="232" text-anchor="middle">6</text>
<rect class="bx" x="290" y="200" width="50" height="38" rx="4"/>
<text class="s m" x="315" y="215" text-anchor="middle">t[13]</text>
<text class="mono" x="315" y="232" text-anchor="middle">4</text>
<rect class="bx" x="344" y="200" width="50" height="38" rx="4"/>
<text class="s m" x="369" y="215" text-anchor="middle">t[14]</text>
<text class="mono" x="369" y="232" text-anchor="middle">1</text>
<rect class="bx" x="398" y="200" width="50" height="38" rx="4"/>
<text class="s m" x="423" y="215" text-anchor="middle">t[15]</text>
<text class="mono" x="423" y="232" text-anchor="middle">2</text>
<path class="ln" d="M76,244 v6 H338 v-6"/>
<text class="s ac" x="207" y="268" text-anchor="middle">query(1, 6): a[1..5] = 3 + 16 + 10 = 29</text>
<text class="s m" x="30" y="298">flat array: index, value</text>
<text class="s m" x="37.5" y="316" text-anchor="middle">0</text>
<rect class="gr" x="24" y="322" width="27" height="26" rx="0"/>
<text class="s m" x="37.5" y="340" text-anchor="middle">–</text>
<text class="s m" x="64.5" y="316" text-anchor="middle">1</text>
<rect class="bx" x="51" y="322" width="27" height="26" rx="0"/>
<text class="s" x="64.5" y="340" text-anchor="middle">37</text>
<text class="s m" x="91.5" y="316" text-anchor="middle">2</text>
<rect class="bx" x="78" y="322" width="27" height="26" rx="0"/>
<text class="s" x="91.5" y="340" text-anchor="middle">24</text>
<text class="s m" x="118.5" y="316" text-anchor="middle">3</text>
<rect class="bx" x="105" y="322" width="27" height="26" rx="0"/>
<text class="s" x="118.5" y="340" text-anchor="middle">13</text>
<text class="s m" x="145.5" y="316" text-anchor="middle">4</text>
<rect class="bx" x="132" y="322" width="27" height="26" rx="0"/>
<text class="s" x="145.5" y="340" text-anchor="middle">8</text>
<text class="s m" x="172.5" y="316" text-anchor="middle">5</text>
<rect class="bxa" x="159" y="322" width="27" height="26" rx="0"/>
<text class="s" x="172.5" y="340" text-anchor="middle">16</text>
<text class="s m" x="199.5" y="316" text-anchor="middle">6</text>
<rect class="bxa" x="186" y="322" width="27" height="26" rx="0"/>
<text class="s" x="199.5" y="340" text-anchor="middle">10</text>
<text class="s m" x="226.5" y="316" text-anchor="middle">7</text>
<rect class="bx" x="213" y="322" width="27" height="26" rx="0"/>
<text class="s" x="226.5" y="340" text-anchor="middle">3</text>
<text class="s m" x="253.5" y="316" text-anchor="middle">8</text>
<rect class="bx" x="240" y="322" width="27" height="26" rx="0"/>
<text class="s" x="253.5" y="340" text-anchor="middle">5</text>
<text class="s m" x="280.5" y="316" text-anchor="middle">9</text>
<rect class="bxa" x="267" y="322" width="27" height="26" rx="0"/>
<text class="s" x="280.5" y="340" text-anchor="middle">3</text>
<text class="s m" x="307.5" y="316" text-anchor="middle">10</text>
<rect class="bx" x="294" y="322" width="27" height="26" rx="0"/>
<text class="s" x="307.5" y="340" text-anchor="middle">7</text>
<text class="s m" x="334.5" y="316" text-anchor="middle">11</text>
<rect class="bx" x="321" y="322" width="27" height="26" rx="0"/>
<text class="s" x="334.5" y="340" text-anchor="middle">9</text>
<text class="s m" x="361.5" y="316" text-anchor="middle">12</text>
<rect class="bx" x="348" y="322" width="27" height="26" rx="0"/>
<text class="s" x="361.5" y="340" text-anchor="middle">6</text>
<text class="s m" x="388.5" y="316" text-anchor="middle">13</text>
<rect class="bx" x="375" y="322" width="27" height="26" rx="0"/>
<text class="s" x="388.5" y="340" text-anchor="middle">4</text>
<text class="s m" x="415.5" y="316" text-anchor="middle">14</text>
<rect class="bx" x="402" y="322" width="27" height="26" rx="0"/>
<text class="s" x="415.5" y="340" text-anchor="middle">1</text>
<text class="s m" x="442.5" y="316" text-anchor="middle">15</text>
<rect class="bx" x="429" y="322" width="27" height="26" rx="0"/>
<text class="s" x="442.5" y="340" text-anchor="middle">2</text>
<path class="ln" d="M51,354 v6 H240 v-6"/>
<text class="s m" x="146" y="374" text-anchor="middle">inner nodes 1..7</text>
<path class="lo" d="M240,354 v6 H456 v-6"/>
<text class="s ok" x="348" y="374" text-anchor="middle">leaves 8..15</text>
</svg>
<figcaption>Node i has children 2i and 2i+1; the query adds just three whole nodes that exactly cover positions 1 to 5.</figcaption>
</figure>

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
