# Greedy

**Part:** Data Structures & Algorithms (Coding Interviews) > Recursion → Backtracking → Dynamic Programming → Greedy > Greedy
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A **greedy algorithm** builds a solution one step at a time, always taking the choice that looks best right now, and never undoing it. Wikipedia puts it exactly: it "makes the choice that is locally optimal, and subsequently does not reconsider past choices." That definition is a design rule, not a guarantee: the same rule is optimal for interval scheduling, optimal for Huffman codes, and wrong for coin change with denominations 1, 3, 4.

So the real subject of this note is the **safety proof**: what has to be true about a problem before the local choice can be trusted, how that proof is written (exchange argument, greedy stays ahead, charging, matroids), and where the property breaks so that dynamic programming must take over. The last four sections apply it to the four classic interview problems: interval scheduling, non-overlapping intervals, jump game, gas station, plus Huffman coding as the structure-building greedy.

## The greedy-choice property

Two properties together make a greedy algorithm provably optimal (CLRS Chapter 15/16, also in Klappenecker's notes and the Jyotiprakash chapter):

1. **Greedy-choice property.** Some optimal solution contains the first choice the greedy rule makes. Committing to that choice therefore never rules out every optimum.
2. **Optimal substructure.** After that choice, what remains is the same problem on a smaller input, and an optimal solution of the smaller input together with the choice is optimal for the whole.

The two give a proof by induction: the first choice is safe, and the rest is the same question again. Note that optimal substructure is shared with dynamic programming; the greedy-choice property is the extra ingredient. DP solves *all* subproblems and only then chooses; greedy chooses first and is left with *one* subproblem (CLRS; Jyotiprakash). That is the whole difference, and it is also the reason a wrong greedy is so tempting: it looks like DP without the table.

<figure class="dg">
<svg viewBox="0 0 460 280" role="img" aria-label="A small decision tree. Greedy follows one highlighted path from the root through choice A to subproblem A1. Dynamic programming keeps all four states at the bottom level.">
<defs><marker id="p59a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p59b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="195" y="30" width="70" height="30" rx="6"/>
<text class="s mono" x="230" y="49" text-anchor="middle">problem</text>
<path class="ln dash" d="M230,60 L320,100" marker-end="url(#p59a)"/>
<path class="la" d="M230,60 L140,100" marker-end="url(#p59b)"/>
<rect class="bx dash" x="285" y="100" width="70" height="30" rx="6"/>
<text class="s mono" x="320" y="119" text-anchor="middle">choice B</text>
<rect class="bxa" x="105" y="100" width="70" height="30" rx="6"/>
<text class="s mono" x="140" y="119" text-anchor="middle">choice A</text>
<path class="ln dash" d="M320,130 L280,170" marker-end="url(#p59a)"/>
<path class="ln dash" d="M320,130 L400,170" marker-end="url(#p59a)"/>
<path class="ln dash" d="M140,130 L200,170" marker-end="url(#p59a)"/>
<path class="la" d="M140,130 L80,170" marker-end="url(#p59b)"/>
<rect class="bx dash" x="45" y="170" width="70" height="30" rx="6"/>
<text class="s mono" x="80" y="189" text-anchor="middle">A1</text>
<rect class="bxa" x="165" y="170" width="70" height="30" rx="6"/>
<text class="s mono" x="200" y="189" text-anchor="middle">A2</text>
<rect class="bx dash" x="245" y="170" width="70" height="30" rx="6"/>
<text class="s mono" x="280" y="189" text-anchor="middle">B1</text>
<rect class="bx dash" x="365" y="170" width="70" height="30" rx="6"/>
<text class="s mono" x="400" y="189" text-anchor="middle">B2</text>
<text class="s" x="20" y="222">Greedy: take the best child, keep one subproblem.</text>
<text class="s" x="20" y="244">DP: keep every child, share overlapping states.</text>
<text class="s ok" x="20" y="266">Proof: show the best child appears in some optimum.</text>
</svg>
<figcaption>DP keeps the whole level; greedy keeps only the branch its rule prefers, so it must prove that branch is safe.</figcaption>
</figure>

### Why is the choice safe? Four proof patterns

- **Exchange argument.** Assume an optimal solution O that differs from greedy G at the first step. Swap O's choice there for G's. The swap stays feasible (G's choice is at least as good under the same constraints) and does not shrink O, so a new optimum containing G's choice exists. Repeat by induction. Wikipedia's Greedy algorithm article states the pattern in exactly these steps, and the Huffman and interval proofs below are instances.
- **Greedy stays ahead.** Prove by induction that greedy's r-th chosen item is at least as good as the optimum's r-th item (for interval scheduling: finishes no later). Then greedy cannot stop earlier than OPT.
- **Charging.** Charge every item of an optimal solution to a distinct item of the greedy solution; if each charge is justified, greedy has at least as many.
- **Matroid theory.** A single theorem that says when the *whole family* of greedy choices is safe, for every weighting at once.

### The matroid characterisation

A **matroid** is a pair (E, I) where I is a family of subsets of E that is *hereditary* (A in I and A' ⊆ A implies A' in I) and has the *exchange* (augmentation) property: if A and B are independent and |A| > |B|, some x in A \ B makes B ∪ {x} independent (Wikipedia, Matroid).

Edmonds (1971) proved that the greedy algorithm solves maximum-weight independent set optimally for *every* weight function exactly when the structure is a matroid. Wikipedia states the converse too: if a hereditary family has the property that greedy finds a maximum-weight set no matter the weights, the family must be a matroid's independent sets. Examples:

| Structure | Independent sets | Greedy becomes |
| --- | --- | --- |
| Graphic matroid | forests of a graph | Kruskal's MST |
| Uniform matroid | subsets of size ≤ k | take the k largest weights |
| Scheduling matroid | jobs that meet their deadlines | schedule the most valuable jobs |
| Linear matroid | linearly independent columns | basis selection |

This is why "greedy" is not one algorithm: Kruskal, Prim, Dijkstra and Huffman all look different, yet each local rule is certified by a structural theorem. Korte and Lovász later generalised matroids to **greedoids**, which allowed a proof for Prim's algorithm too (Wikipedia, Greedoid).

## When greedy fails: the DP boundary

Greedy fails when the local choice can block a better global one, i.e. when the greedy-choice property is false. Four canonical failures:

**1. Coin change.** Denominations {1, 3, 4}, amount 6. Greedy takes the largest coin first:

<figure class="dg">
<svg viewBox="0 0 460 230" role="img" aria-label="Two panels for amount 6 with coins 1, 3, 4. Greedy uses coins 4, 1, 1 for three coins. The optimal answer uses two coins, 3 and 3.">
<path class="gr" d="M230,28 V190"/>
<text class="h" x="115" y="36" text-anchor="middle">greedy: largest coin</text>
<circle class="bxw" cx="55" cy="100" r="22"/>
<text class="mono" x="55" y="105" text-anchor="middle">4</text>
<circle class="bxw" cx="110" cy="100" r="22"/>
<text class="mono" x="110" y="105" text-anchor="middle">1</text>
<circle class="bxw" cx="165" cy="100" r="22"/>
<text class="mono" x="165" y="105" text-anchor="middle">1</text>
<text class="s mono" x="110" y="150" text-anchor="middle">4 + 1 + 1 = 6</text>
<text class="s wa" x="110" y="172" text-anchor="middle">3 coins</text>
<text class="h" x="335" y="36" text-anchor="middle">optimal</text>
<circle class="bxo" cx="305" cy="100" r="22"/>
<text class="mono" x="305" y="105" text-anchor="middle">3</text>
<circle class="bxo" cx="365" cy="100" r="22"/>
<text class="mono" x="365" y="105" text-anchor="middle">3</text>
<text class="s mono" x="335" y="150" text-anchor="middle">3 + 3 = 6</text>
<text class="s ok" x="335" y="172" text-anchor="middle">2 coins</text>
<text class="s" x="20" y="214">Greedy is optimal only for canonical coin systems; {1, 3, 4} is not one.</text>
</svg>
<figcaption>Taking the 4 first leaves 2, which only 1s can pay; 3 + 3 never needs the largest coin.</figcaption>
</figure>

The general change-making problem is NP-hard, and DP solves it in O(amount × coins) pseudo-polynomial time (Wikipedia, Change-making problem; Pearson 2005). A coin system where greedy is always optimal is called **canonical**; Pearson gave a polynomial-time test for it. US coins (1, 5, 10, 25) are canonical, which is why the greedy habit works in daily life and then betrays you in an interview.

**2. 0/1 knapsack.** Capacity 50, items (weight, value) = (10, 60), (20, 100), (30, 120); value density 6, 5, 4. Greedy by density takes the first two = 160, but the best pair is the last two = 220. With fractions allowed (fractional knapsack) the same greedy is optimal: 60 + 100 + (2/3)·120 = 240. The fractional problem is a linear program and greedy solves it; the integral one is NP-hard and needs DP.

**3. Weighted interval scheduling.** Intervals [1,3] worth 3, [1,2] worth 1, [2,3] worth 1. Earliest finish picks the two unit intervals = 2; the single [1,3] is worth 3. The unweighted version is greedy, the weighted version is DP: sort by finish, let p(j) be the last interval compatible with j, then M[j] = max(M[j−1], w_j + M[p(j)]) (Wikipedia, Interval scheduling).

**4. Shortest vs longest path.** Dijkstra's greedy (settle the closest unsettled vertex) is optimal for shortest paths with non-negative weights, but the longest path problem is NP-hard (Wikipedia, Longest path problem). Same graph shape, opposite difficulty: the local rule has no safety proof in the second case.

**The decision rule.** Before writing greedy, try to prove it: state the greedy choice, try the exchange, look for a small counterexample. If the exchange fails and the state has several competing summaries, keep all of them in a table: that is DP. "Greedy is DP with one state kept" is a useful way to remember it.

## Interval scheduling

**Problem.** Given n intervals [s_i, f_i), choose the largest subset that are pairwise non-overlapping.

**Greedy rule.** Sort by finish time; scan and take an interval if its start is at least the finish of the last one taken. O(n log n) for the sort, O(n) for the scan.

**Wrong rules** (Wikipedia lists all three): earliest start (one long interval can block many short ones), shortest interval, and fewest conflicts. The diagram shows the first failure.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Timeline from 0 to 10 with six intervals: A 0 to 10, B 1 to 2, C 2 to 4, D 4 to 6, E 6 to 8, F 8 to 10. Earliest start picks A alone; earliest finish picks B, C, D, E, F.">
<text class="h" x="20" y="22">One timeline, six intervals</text>
<path class="gr" d="M50,44 V220"/><path class="gr" d="M88,44 V220"/><path class="gr" d="M126,44 V220"/><path class="gr" d="M164,44 V220"/><path class="gr" d="M202,44 V220"/><path class="gr" d="M240,44 V220"/><path class="gr" d="M278,44 V220"/><path class="gr" d="M316,44 V220"/><path class="gr" d="M354,44 V220"/><path class="gr" d="M392,44 V220"/><path class="gr" d="M430,44 V220"/>
<text class="s m" x="40" y="64" text-anchor="end">A</text>
<rect class="bxw" x="50" y="50" width="380" height="20" rx="3"/>
<text class="s mono" x="240" y="64" text-anchor="middle">0 to 10</text>
<text class="s m" x="40" y="96" text-anchor="end">B</text>
<rect class="bxo" x="88" y="82" width="38" height="20" rx="3"/>
<text class="s mono" x="107" y="96" text-anchor="middle">B</text>
<text class="s m" x="40" y="124" text-anchor="end">C</text>
<rect class="bxo" x="126" y="110" width="76" height="20" rx="3"/>
<text class="s mono" x="164" y="124" text-anchor="middle">C</text>
<text class="s m" x="40" y="152" text-anchor="end">D</text>
<rect class="bxo" x="202" y="138" width="76" height="20" rx="3"/>
<text class="s mono" x="240" y="152" text-anchor="middle">D</text>
<text class="s m" x="40" y="180" text-anchor="end">E</text>
<rect class="bxo" x="278" y="166" width="76" height="20" rx="3"/>
<text class="s mono" x="316" y="180" text-anchor="middle">E</text>
<text class="s m" x="40" y="208" text-anchor="end">F</text>
<rect class="bxo" x="354" y="194" width="76" height="20" rx="3"/>
<text class="s mono" x="392" y="208" text-anchor="middle">F</text>
<text class="s m" x="50" y="236" text-anchor="middle">0</text>
<text class="s m" x="126" y="236" text-anchor="middle">2</text>
<text class="s m" x="202" y="236" text-anchor="middle">4</text>
<text class="s m" x="278" y="236" text-anchor="middle">6</text>
<text class="s m" x="354" y="236" text-anchor="middle">8</text>
<text class="s m" x="430" y="236" text-anchor="middle">10</text>
<text class="s mono" x="20" y="256">A [0,10] · B [1,2] · C [2,4] · D [4,6] · E [6,8] · F [8,10]</text>
<text class="s wa" x="20" y="274">start first: A = 1 interval · finish first: B C D E F = 5</text>
</svg>
<figcaption>The long interval that starts first looks attractive but occupies the whole timeline; the earliest-finishing one always leaves the most room.</figcaption>
</figure>

**Why earliest finish is safe (exchange).** Let g be the interval with the earliest finish in the whole input, and let O be a maximum set with earliest-finishing member o. Since g finishes no later than o, and every other interval in O starts after o finishes, every other interval also starts after g finishes. So O' = (O − {o}) ∪ {g} is feasible and has the same size: an optimum containing g. Apply the same argument to the intervals starting after g finishes. That is the induction (UMD CMSC 451 Lecture 5; MerceMay; UIUC CS 374 handout).

**Greedy stays ahead version.** Sort both greedy G and optimum O by finish. Claim f(g_r) ≤ f(o_r) for all r. Base: g_1 has the earliest finish of all intervals. Step: o_r is available to greedy when it picks g_r (it starts after o_{r−1} ≥ g_{r−1} finishes), and greedy takes the earliest finish among available, so f(g_r) ≤ f(o_r). If greedy stopped with k < m, o_{k+1} would still have been available: contradiction.

**Weighted version.** Weighted interval scheduling is maximum-weight independent set in an interval graph, solvable by DP in O(n log n) (sort plus binary search for p(j)), or Θ(n) after that preprocessing (Wikipedia).

## Non-overlapping intervals

LeetCode 435: given intervals, return the minimum number to remove so the rest do not overlap. Touching endpoints count as non-overlapping ([1,2] and [2,3] are fine).

**Reduction.** Minimum removals = n − maximum number of non-overlapping intervals kept. So this is exactly interval scheduling, and the same earliest-finish greedy solves it.

```python
intervals.sort(key=lambda x: x[1])      # by end
kept, end = 0, float("-inf")
for s, e in intervals:
    if s >= end:                       # compatible with the last kept
        kept, end = kept + 1, e
return len(intervals) - kept            # removals
```

**Why it is optimal.** When an interval starts before the last kept end, it overlaps something already kept, and that kept interval ends no later than it does; dropping the new one can never be worse. Equivalently, keeping the earliest-ending interval is the greedy choice proved safe above. O(n log n) time, O(1) extra space after sorting.

**Common mistake.** Sorting by start. [1,10], [2,3], [3,4] shows why: the long first interval is kept, and two could have been.

## Jump game

LeetCode 55: nums[i] is the *maximum* jump from i. Can you reach the last index?

**Greedy.** Keep one number, reach, the farthest index reachable so far. For each i in order: if i > reach, return false (a gap); otherwise reach = max(reach, i + nums[i]). O(n) time, O(1) space.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two arrays. For 2,3,1,1,4 the running reach is 2,4,4,4,8 and every index is within it, so the answer is true. For 3,2,1,0,4 the reach stays 3, so index 4 is beyond it and the answer is false.">
<text class="h" x="20" y="20">Jump game: one number, reach</text>
<text class="s" x="30" y="46">nums = [2, 3, 1, 1, 4]</text>
<text class="s ok" x="330" y="46">true</text>
<rect class="bx" x="50" y="54" width="60" height="32" rx="4"/>
<text class="mono" x="80" y="75" text-anchor="middle">2</text>
<rect class="bx" x="120" y="54" width="60" height="32" rx="4"/>
<text class="mono" x="150" y="75" text-anchor="middle">3</text>
<rect class="bx" x="190" y="54" width="60" height="32" rx="4"/>
<text class="mono" x="220" y="75" text-anchor="middle">1</text>
<rect class="bx" x="260" y="54" width="60" height="32" rx="4"/>
<text class="mono" x="290" y="75" text-anchor="middle">1</text>
<rect class="bxo" x="330" y="54" width="60" height="32" rx="4"/>
<text class="mono" x="360" y="75" text-anchor="middle">4</text>
<text class="s mono" x="80" y="106" text-anchor="middle">2</text>
<text class="s mono" x="150" y="106" text-anchor="middle">4</text>
<text class="s mono" x="220" y="106" text-anchor="middle">4</text>
<text class="s mono" x="290" y="106" text-anchor="middle">4</text>
<text class="s mono" x="360" y="106" text-anchor="middle">8</text>
<text class="s m" x="30" y="130">reach after each i</text>
<text class="s" x="30" y="158">nums = [3, 2, 1, 0, 4]</text>
<text class="s wa" x="330" y="158">false</text>
<rect class="bx" x="50" y="166" width="60" height="32" rx="4"/>
<text class="mono" x="80" y="187" text-anchor="middle">3</text>
<rect class="bx" x="120" y="166" width="60" height="32" rx="4"/>
<text class="mono" x="150" y="187" text-anchor="middle">2</text>
<rect class="bx" x="190" y="166" width="60" height="32" rx="4"/>
<text class="mono" x="220" y="187" text-anchor="middle">1</text>
<rect class="bx" x="260" y="166" width="60" height="32" rx="4"/>
<text class="mono" x="290" y="187" text-anchor="middle">0</text>
<rect class="bxw" x="330" y="166" width="60" height="32" rx="4"/>
<text class="mono" x="360" y="187" text-anchor="middle">4</text>
<text class="s mono" x="80" y="218" text-anchor="middle">3</text>
<text class="s mono" x="150" y="218" text-anchor="middle">3</text>
<text class="s mono" x="220" y="218" text-anchor="middle">3</text>
<text class="s mono" x="290" y="218" text-anchor="middle">3</text>
<text class="s wa" x="360" y="218" text-anchor="middle">4 &gt; 3</text>
<text class="s" x="20" y="244">reach after i = farthest index reachable using positions 0..i</text>
<text class="s" x="20" y="262">if i &gt; reach: a gap, and no later index can help</text>
</svg>
<figcaption>Reach only grows: the second array stalls at 3, so index 4 is cut off; the first covers every index.</figcaption>
</figure>

**Why it is correct.** Because each value is a *maximum*, if index j is reachable then every index below j is reachable too (shorten the jump). The reachable set is always a prefix [0..reach], and a prefix is fully described by its right edge. The scan considers every reachable launch point once and takes the best extension, so reach is never underestimated; the gap test is exact (DSA Prep; BytePatterns; John Kavanagh; doocs LeetCode notes).

**The trap.** "Always take the biggest jump" is not this algorithm and is wrong: on [2,5,0,0,1], jumping 2 from index 0 lands on the 0 at index 2, while jumping 1 reaches the 5 at index 1 and then the end. The greedy state is the frontier, not the current jump.

**DP alternative.** Mark reachable indices from the right (dp[i] = can reach end from i), O(n²) worst case. The greedy is the same table compressed to its right edge.

**Jump Game II** (minimum jumps) is the same scan in levels, an implicit BFS: keep end = the end of the current jump level and farthest = the best reach inside it; when i reaches end, one jump is used and end becomes farthest. Still O(n), O(1).

## Gas station

LeetCode 134: gas[i] is fuel at station i, cost[i] is fuel to reach i+1, you start empty at one station, and if a tour exists the answer is unique. Return the start, or −1.

**Facts that make it one pass.**

1. If total = Σ(gas[i] − cost[i]) < 0, no start can work: the whole lap collects less than it spends, and the total does not depend on where you start.
2. If the tank running from candidate start goes negative at station i, then *no* station in [start..i] can work. Every k in that range was reached from start with a non-negative tank, so the balance from k to i is (start..i) minus a non-negative prefix: even more negative. So the next candidate is i+1.

The algorithm keeps total (never resets) and tank (resets to 0 after each failure), and returns the surviving start when total ≥ 0, else −1. O(n) time, O(1) space; the brute force simulation from every start is O(n²).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Gains 2, -1, -3, 3. Starting at 0 the tank is 2, then 1, then -2 at station 2, so stations 0, 1 and 2 are discarded and the start moves to 3. From 3 the tank across 3, 0, 1, 2 is 3, 5, 4, 1 and never negative.">
<text class="h" x="20" y="22">gain = gas − cost = [2, −1, −3, 3]</text>
<rect class="bx" x="50" y="44" width="70" height="34" rx="4"/>
<text class="s mono" x="85" y="66" text-anchor="middle">0: +2</text>
<rect class="bx" x="140" y="44" width="70" height="34" rx="4"/>
<text class="s mono" x="175" y="66" text-anchor="middle">1: −1</text>
<rect class="bx" x="230" y="44" width="70" height="34" rx="4"/>
<text class="s mono" x="265" y="66" text-anchor="middle">2: −3</text>
<rect class="bxo" x="320" y="44" width="70" height="34" rx="4"/>
<text class="s mono" x="355" y="66" text-anchor="middle">3: +3</text>
<text class="s mono" x="85" y="100" text-anchor="middle">2</text>
<text class="s mono" x="175" y="100" text-anchor="middle">1</text>
<text class="s mono wa" x="265" y="100" text-anchor="middle">−2</text>
<text class="s ok" x="355" y="100" text-anchor="middle">start = 3</text>
<path class="lw dash" d="M50,112 H300"/>
<text class="s wa" x="50" y="128">failed segment: starts 0, 1, 2 all fail, skip to 3</text>
<text class="s m" x="20" y="152">the wrap, in visit order from 3:</text>
<rect class="bxo" x="50" y="160" width="70" height="34" rx="4"/>
<text class="s mono" x="85" y="182" text-anchor="middle">3: +3</text>
<rect class="bxo" x="140" y="160" width="70" height="34" rx="4"/>
<text class="s mono" x="175" y="182" text-anchor="middle">0: +2</text>
<rect class="bxo" x="230" y="160" width="70" height="34" rx="4"/>
<text class="s mono" x="265" y="182" text-anchor="middle">1: −1</text>
<rect class="bxo" x="320" y="160" width="70" height="34" rx="4"/>
<text class="s mono" x="355" y="182" text-anchor="middle">2: −3</text>
<text class="s mono ok" x="85" y="216" text-anchor="middle">3</text>
<text class="s mono ok" x="175" y="216" text-anchor="middle">5</text>
<text class="s mono ok" x="265" y="216" text-anchor="middle">4</text>
<text class="s mono ok" x="355" y="216" text-anchor="middle">1</text>
<text class="s" x="20" y="242">total = 2 − 1 − 3 + 3 = 1 ≥ 0, so a start exists</text>
<text class="s" x="20" y="262">tank from 3 never dips below zero: 3, 5, 4, 1</text>
</svg>
<figcaption>A negative tank at station i proves the whole segment since the candidate start is hopeless, so the start jumps to i+1; the non-negative total covers the wrap.</figcaption>
</figure>

**The prefix-min view.** Define P[k] = gain[0] + ... + gain[k−1], P[0] = 0. If total ≥ 0, a valid start is any station index s where P[s] is a global minimum of P[0..n−1]: after s the tank is P[k] − P[s] ≥ 0, and after wrapping it is total + P[k] − P[s] ≥ 0. The reset-on-failure scan is computing the same minimum online (Aryan Pandey; DSA Handbook; solvelogs; CircleCoder).

**Why the unique answer.** If two starts worked, the segment between them would have net zero, and both would be valid; the problem guarantees the answer is unique, which is a property of the test data, not of the algorithm.

## Huffman coding intuition

**Problem.** Encode symbols with a binary prefix code (no codeword is a prefix of another) so that the expected length Σ f(c)·depth(c) is minimum. Prefix codes are exactly the leaves of a binary tree, with left = 0 and right = 1.

**Greedy.** While more than one node remains, merge the two nodes with the smallest frequencies into a parent whose frequency is their sum. With a min-heap: O(n log n); with two queues and sorted input: O(n) (Huffman 1952; Wikipedia).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Huffman tree for frequencies a 5, b 2, c 1, d 1. Merge c and d to 2, merge that with b to 4, merge that with a to 9. Codes are a 0, b 10, c 110, d 111, total cost 15 bits.">
<defs><marker id="p59c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="213" y="26" width="54" height="28" rx="5"/>
<text class="s mono" x="240" y="45" text-anchor="middle">9</text>
<path class="ln" d="M240,54 L123,96" marker-end="url(#p59c)"/>
<path class="ln" d="M240,54 L345,96" marker-end="url(#p59c)"/>
<text class="s m" x="172" y="82">0</text>
<text class="s m" x="300" y="82">1</text>
<rect class="bxo" x="96" y="96" width="54" height="28" rx="5"/>
<text class="s mono" x="123" y="115" text-anchor="middle">a 5</text>
<rect class="bxa" x="318" y="96" width="54" height="28" rx="5"/>
<text class="s mono" x="345" y="115" text-anchor="middle">4</text>
<path class="ln" d="M345,124 L267,166" marker-end="url(#p59c)"/>
<path class="ln" d="M345,124 L417,166" marker-end="url(#p59c)"/>
<text class="s m" x="296" y="152">0</text>
<text class="s m" x="390" y="152">1</text>
<rect class="bxo" x="240" y="166" width="54" height="28" rx="5"/>
<text class="s mono" x="267" y="185" text-anchor="middle">b 2</text>
<rect class="bxa" x="390" y="166" width="54" height="28" rx="5"/>
<text class="s mono" x="417" y="185" text-anchor="middle">2</text>
<path class="ln" d="M417,194 L357,236" marker-end="url(#p59c)"/>
<path class="ln" d="M417,194 L437,236" marker-end="url(#p59c)"/>
<text class="s m" x="374" y="222">0</text>
<text class="s m" x="437" y="222">1</text>
<rect class="bxo" x="330" y="236" width="54" height="28" rx="5"/>
<text class="s mono" x="357" y="255" text-anchor="middle">c 1</text>
<rect class="bxo" x="410" y="236" width="54" height="28" rx="5"/>
<text class="s mono" x="437" y="255" text-anchor="middle">d 1</text>
<text class="s mono ok" x="123" y="142" text-anchor="middle">code 0</text>
<text class="s mono ok" x="267" y="212" text-anchor="middle">code 10</text>
<text class="s mono ok" x="357" y="282" text-anchor="middle">110</text>
<text class="s mono ok" x="437" y="282" text-anchor="middle">111</text>
<text class="s" x="20" y="250">cost = 5·1 + 2·2</text>
<text class="s" x="20" y="268">+ 1·3 + 1·3 = 15 bits</text>
<text class="s m" x="20" y="288">fixed 2-bit code = 18 bits</text>
</svg>
<figcaption>The two rarest symbols become the deepest siblings; merging them repeats the same argument on a smaller alphabet.</figcaption>
</figure>

**Why merging the two smallest is safe (exchange).** Take an optimal tree. The deepest internal node has two leaf children (a full tree); swap the two least frequent symbols into those deepest leaves. Each swap cannot increase the cost: if f(x) ≤ f(a) and depth(x) ≤ depth(a), then

f(x)·depth(a) + f(a)·depth(x) ≤ f(x)·depth(x) + f(a)·depth(a).

So an optimal tree exists in which the two rarest are siblings at maximum depth. Merge them into one leaf of combined frequency: any tree for the smaller alphabet expands back to a tree for the original with cost increased by exactly f(x) + f(y), so optimality of the smaller tree implies optimality of the expansion. Induction gives Huffman's optimality (MIT 6.046J Lecture 19; MIT 6.02 Chapter 3; Stanford EE376A notes; Hong Kong UST Lecture 17).

**Intuition in one sentence.** The two symbols that cost the most to send are the ones that should share the longest path; after merging them, the same argument repeats on n − 1 symbols.

**Numbers.** For a:5, b:2, c:1, d:1, the tree gives a = 0, b = 10, c = 110, d = 111, cost 5 + 4 + 3 + 3 = 15 bits for 9 symbols = 1.667 bits/symbol. A fixed 2-bit code costs 18 = 2.0 bits/symbol. The entropy is H ≈ 1.658 bits/symbol, and every prefix code satisfies H ≤ L, while Huffman satisfies L < H + 1 (Cover & Thomas, Elements of Information Theory). Huffman is optimal among symbol-by-symbol prefix codes, not among all compressors; arithmetic coding can do better (Wikipedia).

## The pattern sheet

| Problem | Greedy rule | Optimal? | Why |
| --- | --- | --- | --- |
| Interval scheduling (max count) | earliest finish | yes | exchange / stays ahead |
| Weighted interval scheduling | earliest finish | no | DP: M[j] = max(M[j−1], w_j + M[p(j)]) |
| Non-overlapping intervals (min removals) | earliest finish | yes | n − max kept |
| Jump game | farthest reach | yes | reachable set is a prefix |
| Jump game II | BFS levels | yes | level frontier |
| Gas station | reset start after failure | yes | prefix sums |
| Huffman coding | merge two smallest | yes | exchange + induction |
| Coin change | largest coin | not in general | {1,3,4}, 6 |
| 0/1 knapsack | best value density | no | DP |
| Fractional knapsack | best value density | yes | exchange |
| Minimum spanning tree | cheapest edge that joins | yes | matroid (graphic) |
| Dijkstra shortest path | closest unsettled | yes (non-negative weights) | cut property |
| Set cover | set covering most uncovered | approximation | H(n) ≤ ln n + 1 |
| Activity with deadlines | most valuable job that fits | yes | matroid (scheduling) |

Set cover is worth knowing as the honest middle ground: greedy is not optimal, but it is never worse than H(n) = 1 + 1/2 + ... + 1/n ≤ ln n + 1 times the optimum, and that bound is tight (Wikipedia, Set cover problem).

## Sources

Primary and near-primary:
- Cormen, Leiserson, Rivest, Stein, *Introduction to Algorithms*, greedy chapter (15 in the 4th ed.): greedy-choice property, optimal substructure, exchange argument, matroids, Huffman. Summarised by [CLRS-Lean Chapter 16](https://tanktechnology.github.io/CLRS-Lean/CLRSLean/Chapter_16).
- J. Edmonds, "Matroids and the greedy algorithm", *Mathematical Programming* 1:127–136, 1971, doi:10.1007/BF01584082.
- D. A. Huffman, "A Method for the Construction of Minimum-Redundancy Codes", *Proceedings of the IRE* 40(9):1098–1101, 1952, doi:10.1109/JRPROC.1952.273898.
- D. Pearson, "A polynomial-time algorithm for the change-making problem", *Operations Research Letters*, 2005 (ScienceDirect S0167637704000823).
- T. Cover, J. Thomas, *Elements of Information Theory* (entropy bound H ≤ L < H + 1).
- J. Kleinberg, É. Tardos, *Algorithm Design*, Chapter 4 (Greedy Algorithms); J. Erickson, *Algorithms*, Chapter 4.

Secondary, used to cross-confirm:
- Wikipedia: [Greedy algorithm](https://en.wikipedia.org/wiki/Greedy_algorithm), [Matroid](https://en.wikipedia.org/wiki/Matroid), [Greedoid](https://en.wikipedia.org/wiki/Greedoid), [Interval scheduling](https://en.wikipedia.org/wiki/Interval_scheduling), [Huffman coding](https://en.wikipedia.org/wiki/Huffman_coding), [Change-making problem](https://en.wikipedia.org/wiki/Change-making_problem), [Knapsack problem](https://en.wikipedia.org/wiki/Knapsack_problem), [Longest path problem](https://en.wikipedia.org/wiki/Longest_path_problem), [Dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming), [Optimal substructure](https://en.wikipedia.org/wiki/Optimal_substructure), [Set cover problem](https://en.wikipedia.org/wiki/Set_cover_problem).
- [UMD CMSC 451 Lecture 5, greedy scheduling](https://www.cs.umd.edu/class/spring2025/cmsc451-0101/Lects/lect05-greedy-sched.pdf); [UIUC CS 374 greedy handout](https://courses.grainger.illinois.edu/cs374al1/sp2025/slides/21-greedy-handout.pdf); [MerceMay: earliest finish first](https://mercemay.com/articles/algorithms/greedy-and-approximation/earliest-finish-interval-scheduling).
- [MIT 6.046J Lecture 19 (Huffman)](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2012/388115265a456321c4a5d19dc9e05281_MIT6_046JS12_lec19.pdf); [MIT 6.02 Chapter 3](https://ocw.mit.edu/courses/6-02-introduction-to-eecs-ii-digital-communication-systems-fall-2012/95605227801c1ef2e1b6ddfd8da7a8a2_MIT6_02F12_chap03.pdf); [Stanford EE376A Lecture 7](https://web.stanford.edu/class/ee376a/files/2017-18/lecture_7.pdf).
- [walkccc LeetCode solutions](https://walkccc.me/LeetCode/problems/55/): [55](https://walkccc.me/LeetCode/problems/55/), [45](https://walkccc.me/LeetCode/problems/45/), [134](https://walkccc.me/LeetCode/problems/134/), [435](https://walkccc.me/LeetCode/problems/435/); [doocs LeetCode notes for 55](https://github.com/doocs/leetcode/blob/main/solution/0000-0099/0055.Jump%20Game/README_EN.md).
- [AlgoMonster 55](https://algo.monster/liteproblems/55), [134](https://algo.monster/liteproblems/134), [435](https://algo.monster/liteproblems/435).
- [DSA Handbook: jump games and gas station](https://dsa.handbook.academy/curriculum/greedy/jump-games-gas-station); [Aryan Pandey: gas station prefix proof](https://www.aryanpandey.com/notes/gas-station); [CircleCoder: gas station](https://circlecoder.com/gas-station); [solvelogs: gas station](https://solvelogs.com/problems/gas-station).
- [CP-Algorithms: optimal schedule with deadlines and durations](https://cp-algorithms.com/schedules/schedule-with-completion-duration.html).

## The single fact

**Greedy is a local choice that must be proved safe: the greedy-choice property (some optimum contains it) plus optimal substructure, proved by exchange, stays-ahead or a matroid theorem. When the property fails, the same subproblem structure is exactly what DP keeps in a table: coin change {1,3,4} for 6, 0/1 knapsack, weighted interval scheduling. The interview skill is deciding which side of that line a problem is on, then writing the O(n) or O(n log n) scan.**

## What is still missing

- A full formal account of the Rado–Edmonds theorem and its proof.
- Huffman with length limits (package-merge) and n-ary Huffman.
- Matroid intersection and its use for bipartite matching.
- A worked proof that the scheduling-with-deadlines problem is a matroid.
- The greedy approximation ratios beyond set cover (vertex cover, k-center).

## Next targets

- Topic 60: Bitwise operators.
