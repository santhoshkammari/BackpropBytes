# 058 — Dynamic Programming

**Part:** Data Structures & Algorithms (Coding Interviews)
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Dynamic programming is recursion that remembers.** You write the recursive definition first, then notice the same subproblems coming back, and store each answer the first time it is computed. Wikipedia calls DP "both a mathematical optimization method and an algorithmic paradigm", developed by Richard Bellman in the 1950s, and says "it refers to simplifying a complex problem by breaking it down into simpler subproblems in a recursive manner". The same article gives the two properties that must hold: **optimal substructure** ("the solution to a given optimization problem can be obtained by the combination of optimal solutions to its subproblems") and **overlapping subproblems** ("the space of subproblems must be small, that is, any recursive algorithm solving the problem should solve the same subproblems over and over, rather than generating new subproblems"). If the subproblems never repeat, caching buys nothing and the technique is divide and conquer (merge sort, quicksort) instead.

Fibonacci is the smallest example worth drawing: `fib(n) = fib(n-1) + fib(n-2)`, with `fib(0) = 0` and `fib(1) = 1`. The naive recursion is a tree whose branches recompute the same values: `fib(5)` makes 15 calls for only 6 distinct subproblems, and `fib(2)` alone is computed three times. With a memo table there are 9 calls: 6 values computed once and 3 repeats served from the table. The subproblem graph is not a tree, and that is exactly the point.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="The subproblem graph of fib(5). Six circles n = 0 to 5 in a row, joined by arcs: each n points to n minus 1 and n minus 2. Values 0, 1, 1, 2, 3, 5 sit under the circles as a memo table. There are 8 arcs and 6 values, while the naive call tree makes 15 calls.">
<defs><marker id="r58a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="20" text-anchor="middle">fib(5): the subproblem graph is not a tree</text>
<path class="ln" d="M410,118 Q384,92 358,118" marker-end="url(#r58a)"/>
<path class="ln" d="M338,118 Q312,92 286,118" marker-end="url(#r58a)"/>
<path class="ln" d="M266,118 Q240,92 214,118" marker-end="url(#r58a)"/>
<path class="ln" d="M194,118 Q168,92 142,118" marker-end="url(#r58a)"/>
<path class="ln" d="M122,118 Q96,92 70,118" marker-end="url(#r58a)"/>
<path class="ln" d="M410,116 Q342,52 284,114" marker-end="url(#r58a)"/>
<path class="ln" d="M338,116 Q270,66 212,114" marker-end="url(#r58a)"/>
<path class="ln" d="M266,116 Q198,52 140,114" marker-end="url(#r58a)"/>
<path class="ln" d="M194,116 Q126,66 68,114" marker-end="url(#r58a)"/>
<circle class="bxa" cx="60" cy="130" r="14"/>
<text class="s mono" x="60" y="135" text-anchor="middle">0</text>
<circle class="bxa" cx="132" cy="130" r="14"/>
<text class="s mono" x="132" y="135" text-anchor="middle">1</text>
<circle class="bxa" cx="204" cy="130" r="14"/>
<text class="s mono" x="204" y="135" text-anchor="middle">2</text>
<circle class="bxa" cx="276" cy="130" r="14"/>
<text class="s mono" x="276" y="135" text-anchor="middle">3</text>
<circle class="bxa" cx="348" cy="130" r="14"/>
<text class="s mono" x="348" y="135" text-anchor="middle">4</text>
<circle class="bxa" cx="420" cy="130" r="14"/>
<text class="s mono" x="420" y="135" text-anchor="middle">5</text>
<text class="s mono" x="60" y="172" text-anchor="middle">0</text>
<text class="s mono" x="132" y="172" text-anchor="middle">1</text>
<text class="s mono" x="204" y="172" text-anchor="middle">1</text>
<text class="s mono" x="276" y="172" text-anchor="middle">2</text>
<text class="s mono" x="348" y="172" text-anchor="middle">3</text>
<text class="s mono" x="420" y="172" text-anchor="middle">5</text>
<text class="s m" x="240" y="196" text-anchor="middle">one row of memory: memo[n] holds each answer once</text>
<text class="s m" x="240" y="216" text-anchor="middle">6 values and 8 dependencies; the naive tree makes 15 calls</text>
</svg>
<figcaption>Each node points to the two subproblems it needs, so the graph has shared children; a memo table turns each repeat into one lookup.</figcaption>
</figure>

**Memoization vs tabulation.** There are two ways to cash in the overlap. *Memoization* is top-down: keep the recursion, add a cache keyed by the state. *Tabulation* is bottom-up: define the table, find an order where every dependency is already filled, and loop. Wikipedia's memoization article: it "works by storing the results of expensive calls to pure functions, so that these results can be returned quickly when the same inputs occur again", it is "a type of caching, normally implemented using a hash table", and it is "a typical example of a space–time tradeoff, where the runtime of a program is reduced by increasing its memory usage". A function can only be memoized if it is referentially transparent: same arguments, same answer, no side effects.

The trade-off is real, not cosmetic. Top-down solves only the states the recursion actually reaches (good when the state space is sparse), keeps the problem's shape in the code, but pays a call per state and can hit the recursion limit. Bottom-up visits every state in the table, has no call overhead, and is the version that lets you throw away old layers: the Fibonacci table only ever needs the last two values, so `O(n)` space collapses to `O(1)`. Wikipedia's DP article makes the same point for Fibonacci: the top-down version "requires only O(n) time instead of exponential time (but requires O(n) space)", while the bottom-up loop "only takes constant (O(1)) space". Rule of thumb: write it top-down to get it correct, then flip it bottom-up to get it fast and small.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two panels. Left, top-down: boxes f(5), f(4), f(3) stacked with down arrows labelled call, then a memo box with an up arrow labelled return and store. Right, bottom-up: six cells dp[0] to dp[5] holding 0, 1, 1, 2, 3, 5 filled left to right by a loop.">
<defs><marker id="r58b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="125" y="24" text-anchor="middle">top-down: memoization</text>
<rect class="bx" x="45" y="42" width="160" height="32" rx="4"/>
<text class="s mono" x="125" y="62" text-anchor="middle">f(5)</text>
<rect class="bx" x="45" y="88" width="160" height="32" rx="4"/>
<text class="s mono" x="125" y="108" text-anchor="middle">f(4)</text>
<rect class="bx" x="45" y="134" width="160" height="32" rx="4"/>
<text class="s mono" x="125" y="154" text-anchor="middle">f(3)</text>
<path class="ln" d="M125,74 V88" marker-end="url(#r58b)"/>
<path class="ln" d="M125,120 V134" marker-end="url(#r58b)"/>
<text class="s m" x="135" y="84">call</text>
<text class="s m" x="135" y="130">call</text>
<path class="lo dash" d="M125,196 V166" marker-end="url(#r58b)"/>
<text class="s m" x="135" y="186">return and store</text>
<rect class="bxo" x="45" y="196" width="160" height="32" rx="4"/>
<text class="s mono" x="125" y="216" text-anchor="middle">memo[3] = 2</text>
<text class="h" x="355" y="24" text-anchor="middle">bottom-up: tabulation</text>
<rect class="bx" x="250" y="60" width="30" height="30"/>
<rect class="bx" x="282" y="60" width="30" height="30"/>
<rect class="bx" x="314" y="60" width="30" height="30"/>
<rect class="bx" x="346" y="60" width="30" height="30"/>
<rect class="bx" x="378" y="60" width="30" height="30"/>
<rect class="bx" x="410" y="60" width="30" height="30"/>
<text class="s mono" x="265" y="80" text-anchor="middle">0</text>
<text class="s mono" x="297" y="80" text-anchor="middle">1</text>
<text class="s mono" x="329" y="80" text-anchor="middle">1</text>
<text class="s mono" x="361" y="80" text-anchor="middle">2</text>
<text class="s mono" x="393" y="80" text-anchor="middle">3</text>
<text class="s mono" x="425" y="80" text-anchor="middle">5</text>
<text class="s m" x="265" y="52" text-anchor="middle">0</text>
<text class="s m" x="297" y="52" text-anchor="middle">1</text>
<text class="s m" x="329" y="52" text-anchor="middle">2</text>
<text class="s m" x="361" y="52" text-anchor="middle">3</text>
<text class="s m" x="393" y="52" text-anchor="middle">4</text>
<text class="s m" x="425" y="52" text-anchor="middle">5</text>
<path class="ln" d="M250,106 H440" marker-end="url(#r58b)"/>
<text class="s m" x="345" y="126" text-anchor="middle">for i in 0..n: fill dp[i]</text>
<text class="s m" x="345" y="152" text-anchor="middle">every cell once, in an order where</text>
<text class="s m" x="345" y="170" text-anchor="middle">dependencies are already done</text>
<text class="s m" x="240" y="240" text-anchor="middle">same values and same O(#states) work</text>
<text class="s m" x="240" y="260" text-anchor="middle">top-down follows the recursion; bottom-up follows the table</text>
</svg>
<figcaption>Top-down computes on demand and stores on the way back; bottom-up fills the table in dependency order, so old rows can be dropped.</figcaption>
</figure>

**State design is the actual skill.** The loop is the easy part. A state must keep exactly the information the transition needs, no more and no less. The recipe: (1) say the subproblem in words ("best answer using the first i items with capacity j", "best answer for a prefix ending at i"); (2) write the transition as a small choice; (3) pin the base cases; (4) choose an order (a topological order of the dependency graph); (5) say which cell is the answer; (6) if you need the path and not just the value, store the choice or walk the table back.

House robber is the clean 1-D example: `dp[i] = max(dp[i-1], dp[i-2] + a[i])`, with an empty prefix worth 0 and `dp[0] = a[0]`. The state is "best loot using the first i houses", and the transition is the only two options: skip house i (keep `dp[i-1]`) or take it (`dp[i-2] + a[i]`). For `[2, 7, 9, 3, 1]` the table is `2, 7, 11, 11, 12`, so the answer is 12 (houses 0, 2 and 4). Two predecessors means two rolling variables, so the array is optional.

<figure class="dg">
<svg viewBox="0 0 480 235" role="img" aria-label="House robber on 2, 7, 9, 3, 1. The a row holds the five house values. The dp row holds 2, 7, 11, 11, 12. Arrows into dp at index 4 come from dp at index 3 (skip, 11) and from dp at index 2 (take, 11 plus 1), giving 12.">
<defs><marker id="r58c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker>
<marker id="r58c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="20" text-anchor="middle">dp[i] = max(dp[i−1], dp[i−2] + a[i])</text>
<text class="s m" x="90" y="38" text-anchor="middle">i=0</text>
<text class="s m" x="158" y="38" text-anchor="middle">i=1</text>
<text class="s m" x="226" y="38" text-anchor="middle">i=2</text>
<text class="s m" x="294" y="38" text-anchor="middle">i=3</text>
<text class="s m" x="362" y="38" text-anchor="middle">i=4</text>
<text class="s m" x="40" y="66">a</text>
<rect class="bx" x="60" y="42" width="60" height="30"/>
<rect class="bx" x="128" y="42" width="60" height="30"/>
<rect class="bx" x="196" y="42" width="60" height="30"/>
<rect class="bx" x="264" y="42" width="60" height="30"/>
<rect class="bxw" x="332" y="42" width="60" height="30"/>
<text class="s mono" x="90" y="62" text-anchor="middle">2</text>
<text class="s mono" x="158" y="62" text-anchor="middle">7</text>
<text class="s mono" x="226" y="62" text-anchor="middle">9</text>
<text class="s mono" x="294" y="62" text-anchor="middle">3</text>
<text class="s mono" x="362" y="62" text-anchor="middle">1</text>
<text class="s m" x="40" y="160">dp</text>
<rect class="bxo" x="60" y="140" width="60" height="30"/>
<rect class="bxo" x="128" y="140" width="60" height="30"/>
<rect class="bxo" x="196" y="140" width="60" height="30"/>
<rect class="bxo" x="264" y="140" width="60" height="30"/>
<rect class="bxa" x="332" y="140" width="60" height="30"/>
<text class="s mono" x="90" y="160" text-anchor="middle">2</text>
<text class="s mono" x="158" y="160" text-anchor="middle">7</text>
<text class="s mono" x="226" y="160" text-anchor="middle">11</text>
<text class="s mono" x="294" y="160" text-anchor="middle">11</text>
<text class="s mono" x="362" y="160" text-anchor="middle">12</text>
<path class="lo" d="M294,138 Q327,108 356,138" marker-end="url(#r58c)"/>
<path class="la" d="M226,138 Q290,86 350,136" marker-end="url(#r58c2)"/>
<text class="s m" x="240" y="196" text-anchor="middle">at i = 4: max(skip 11, take 11 + 1) = 12</text>
<text class="s m" x="240" y="216" text-anchor="middle">green = skip dp[i−1], blue = take dp[i−2] + a[i]</text>
</svg>
<figcaption>Each cell has at most two parents, so the whole row can be kept in two variables; the state "best using the first i houses" is enough.</figcaption>
</figure>

A wrong state is worse than a wrong loop. Longest increasing subsequence with the state "best answer in the prefix" cannot be extended: you do not know whether the last chosen value is smaller than the next one. The state must be "longest increasing subsequence ending at i", then `dp[i] = 1 + max(dp[j])` over `j < i` with `a[j] < a[i]`, and the answer is the maximum over all i. Dropping the "ending at" information loses the only thing the transition needs. The same lesson scales: bitmask DP keeps a set (Held–Karp TSP has `2^n * n` states and `O(2^n n^2)` time), interval DP keeps a range `[i, j]`.

**1-D DP.** Climbing stairs is Fibonacci in disguise: `ways[i] = ways[i-1] + ways[i-2]`, `ways[0] = ways[1] = 1`, giving `1, 1, 2, 3, 5, 8` for n = 0..5. House robber is above. Both need only the last two cells, so both run in `O(1)` space. The pattern to recognize: one index, a transition from a fixed number of earlier indices.

**2-D grid DP.** Unique paths: `dp[i][j] = dp[i-1][j] + dp[i][j-1]`, with the first row and column set to 1. A 3 × 4 grid gives 10 (the picture), and 3 × 7 gives C(8, 2) = 28. Minimum path sum: `dp[i][j] = grid[i][j] + min(dp[i-1][j], dp[i][j-1])`; for `[[1,3,1],[1,5,1],[4,2,1]]` the table ends at 7. Fill row by row because each cell depends only on the cell above and the cell to the left; the order is a topological order of those dependencies.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A three by four grid of unique path counts: rows 1 1 1 1, 1 2 3 4, 1 3 6 10. Arrows enter the last cell from above (4) and from the left (6), giving 10.">
<defs><marker id="r58d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="22" text-anchor="middle">unique paths on a 3 × 4 grid</text>
<rect class="bx" x="100" y="50" width="56" height="44"/>
<rect class="bx" x="172" y="50" width="56" height="44"/>
<rect class="bx" x="244" y="50" width="56" height="44"/>
<rect class="bx" x="316" y="50" width="56" height="44"/>
<rect class="bx" x="100" y="110" width="56" height="44"/>
<rect class="bx" x="172" y="110" width="56" height="44"/>
<rect class="bx" x="244" y="110" width="56" height="44"/>
<rect class="bx" x="316" y="110" width="56" height="44"/>
<rect class="bx" x="100" y="170" width="56" height="44"/>
<rect class="bx" x="172" y="170" width="56" height="44"/>
<rect class="bx" x="244" y="170" width="56" height="44"/>
<rect class="bxa" x="316" y="170" width="56" height="44"/>
<text class="s mono" x="128" y="77" text-anchor="middle">1</text>
<text class="s mono" x="200" y="77" text-anchor="middle">1</text>
<text class="s mono" x="272" y="77" text-anchor="middle">1</text>
<text class="s mono" x="344" y="77" text-anchor="middle">1</text>
<text class="s mono" x="128" y="137" text-anchor="middle">1</text>
<text class="s mono" x="200" y="137" text-anchor="middle">2</text>
<text class="s mono" x="272" y="137" text-anchor="middle">3</text>
<text class="s mono" x="344" y="137" text-anchor="middle">4</text>
<text class="s mono" x="128" y="197" text-anchor="middle">1</text>
<text class="s mono" x="200" y="197" text-anchor="middle">3</text>
<text class="s mono" x="272" y="197" text-anchor="middle">6</text>
<text class="s mono" x="344" y="197" text-anchor="middle">10</text>
<path class="la" d="M344,156 V168" marker-end="url(#r58d)"/>
<path class="la" d="M302,192 H314" marker-end="url(#r58d)"/>
<text class="s ok" x="390" y="197">= 10 paths</text>
<text class="s m" x="128" y="42" text-anchor="middle">start</text>
<text class="s mono" x="240" y="245" text-anchor="middle">dp[i][j] = dp[i−1][j] + dp[i][j−1]</text>
<text class="s m" x="240" y="268" text-anchor="middle">first row and first column are all 1</text>
<text class="s m" x="240" y="290" text-anchor="middle">min path sum: same table, min of the two parents</text>
</svg>
<figcaption>Every cell adds the paths from above and from the left; the table is filled in the order the arrows already point.</figcaption>
</figure>

**0/1 knapsack.** `dp[i][j] = max(dp[i-1][j], dp[i-1][j-w[i]] + v[i])`: skip item i, or take it and solve the rest with less capacity. With items `(w, v) = (1,30), (2,40), (3,45), (4,100)` and `W = 6` the answer is 140 (items 2 and 4: weight 6, value 140). The 2-D table is `O(nW)` space; the 1-D version keeps one row and updates it in place, and the loop direction is the whole trick. cp-algorithms: the transition `f[j] = max(f[j], f[j-w[i]] + v[i])` "should be executed in the decreasing order of j (so that f[j-w_i] implicitly corresponds to f[i-1,j-w_i] and not f[i,j-w_i])", with the invariant that right before `(i, j)` is processed, `f[k]` is from layer i for `k > j` and from layer i−1 for `k < j`. Run the capacity loop forwards and `f[j-w]` has already been updated with item i, so item i can be taken again: that is the unbounded knapsack. With one item `(w=2, v=3)` and capacity 6, 0/1 gives 3 and unbounded gives 9.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two panels comparing loop direction. Left, 0/1 knapsack: while computing f at j = 4, the arrow for f at j = 2 comes from the old layer i minus 1, so f of 4 is max of 30 and 30 plus 40, which is 70. Right, unbounded: the arrow for f at 2 comes from the new layer i, so f of 4 is max of 30 and 40 plus 40, which is 80.">
<defs><marker id="r58e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="22" text-anchor="middle">Same transition, different loop direction</text>
<text class="h" x="125" y="48" text-anchor="middle">0/1: j downwards</text>
<text class="h" x="355" y="48" text-anchor="middle">unbounded: j upwards</text>
<text class="s m" x="65" y="56" text-anchor="middle">j=2</text>
<text class="s m" x="185" y="56" text-anchor="middle">j=4</text>
<text class="s m" x="315" y="56" text-anchor="middle">j=2</text>
<text class="s m" x="435" y="56" text-anchor="middle">j=4</text>
<text class="s m" x="30" y="79">i−1</text>
<text class="s m" x="30" y="137">i</text>
<rect class="bx" x="40" y="62" width="50" height="24"/>
<rect class="bx" x="160" y="62" width="50" height="24"/>
<text class="s mono" x="65" y="79" text-anchor="middle">30</text>
<text class="s mono" x="185" y="79" text-anchor="middle">30</text>
<rect class="bx" x="40" y="120" width="50" height="24"/>
<rect class="bxa" x="160" y="120" width="50" height="24"/>
<text class="s mono" x="65" y="137" text-anchor="middle">40</text>
<text class="s mono" x="185" y="137" text-anchor="middle">70</text>
<path class="la" d="M65,88 Q95,108 157,119" marker-end="url(#r58e)"/>
<text class="s m" x="163" y="104">reads old</text>
<rect class="bx" x="290" y="62" width="50" height="24"/>
<rect class="bx" x="410" y="62" width="50" height="24"/>
<text class="s mono" x="315" y="79" text-anchor="middle">30</text>
<text class="s mono" x="435" y="79" text-anchor="middle">30</text>
<rect class="bxo" x="290" y="120" width="50" height="24"/>
<rect class="bxa" x="410" y="120" width="50" height="24"/>
<text class="s mono" x="315" y="137" text-anchor="middle">40</text>
<text class="s mono" x="435" y="137" text-anchor="middle">80</text>
<path class="la" d="M315,118 Q345,96 407,118" marker-end="url(#r58e)"/>
<text class="s m" x="360" y="102">reads new</text>
<text class="s m" x="125" y="166" text-anchor="middle">f[4] = max(30, 30 + 40) = 70</text>
<text class="s m" x="355" y="166" text-anchor="middle">f[4] = max(30, 40 + 40) = 80</text>
<text class="s m" x="240" y="196" text-anchor="middle">0/1: f[j−w] is still layer i−1, so each item is used once</text>
<text class="s m" x="240" y="216" text-anchor="middle">unbounded: f[j−w] is already layer i, so item i may repeat</text>
<text class="s mono" x="240" y="240" text-anchor="middle">range(W, w−1, −1) vs range(w, W+1)</text>
</svg>
<figcaption>The same line of code solves both problems; going down keeps the old layer, going up reuses the new one.</figcaption>
</figure>

`O(nW)` is **pseudo-polynomial**, not polynomial: W is a number in the input, written with about log W bits, so the running time is exponential in the input length. 0/1 knapsack is NP-hard and no polynomial algorithm is known; the DP is fast only when capacities are small. That is also why "sum of weights" bounds in a problem statement are a hint that a knapsack-style DP is intended.

**Subset sum and partition.** Same table, boolean values: `dp[j] = dp[j] or dp[j-w]`, capacity loop backwards for 0/1. `[2, 3, 7, 8, 10]` can make 11 (3 + 8), and `[1, 5, 11, 5]` can be split 11 | 11. Partition Equal Subset Sum is just subset sum with target `sum/2`, and an odd total can be rejected immediately.

**Coin change and unbounded knapsack.** Unbounded means the capacity loop runs forwards. Two counting problems use the same line and differ only in loop nesting:
- Minimum coins: `dp[j] = min(dp[j], dp[j-coin] + 1)`; `[1, 3, 4]` for 6 gives 2 (3 + 3), while greedy takes 4 + 1 + 1 = 3.
- Number of ways: `dp[j] += dp[j-coin]`. Coins outer counts **combinations** (`[1,2,5]` for 5 gives 4), amounts outer counts **orderings** (the same input gives 9, because 2 + 2 + 1 is counted three times). The outer loop decides what counts as "the same way".
- 0/1 vs unbounded in one line: with item `(2, 3)` and capacity 6, backwards gives 3, forwards gives 9.

**Sequences and intervals.** Longest common subsequence: `dp[i][j] = dp[i-1][j-1] + 1` if `a[i] == b[j]`, else `max(dp[i-1][j], dp[i][j-1])`; "ABCBDAB" vs "BDCABA" gives 4. Edit distance (Wagner–Fischer) is the same table with replace, insert and delete: "kitten" to "sitting" is 3. Matrix chain `dp[i][j] = min over k (dp[i][k] + dp[k+1][j] + cost)` has `O(n^2)` states and `O(n)` work per state, so `O(n^3)`; it must be filled by increasing interval length because every split uses shorter intervals. Held–Karp (1962) solves TSP in `O(2^n n^2)`. Floyd–Warshall is DP over the set of allowed intermediate vertices (k is the outer loop); Bellman–Ford is DP over path length; shortest paths in a DAG are DP in topological order. This is where DP meets the graph section.

**Recognition.** Signals: "count the ways", "minimum/maximum cost", "is it possible", a choice at each step, and the same subproblem reappearing. Constraints hint at the table size: n ≤ 20 suggests `2^n` bitmask; n ≤ 500 suggests `O(n^3)` interval DP; a capacity or sum bound suggests `O(nW)`. Greedy vs DP: greedy commits to one choice and never reconsiders, DP keeps the best value for every state. Greedy is only correct when an exchange argument proves it (coins `[1, 5, 10, 25]` are fine; `[1, 3, 4]` for 6 is the classic counterexample). The usual bugs are a state that lost information, a loop in the wrong direction, a missing base case, and reading `dp[j-w]` from the wrong layer.

**Complexity.** `time = #states × work per state`. Fibonacci `O(n)` states × `O(1)` = `O(n)`; LCS `O(nm)` × `O(1)`; knapsack `O(nW)` × `O(1)`; matrix chain `O(n^2)` × `O(n)`; TSP `O(2^n n)` × `O(n)`. Space is the number of states, or the frontier width when the transitions only reach back k layers: knapsack keeps one row, LCS two, and edit distance two if you do not need the path.

**Reconstruction.** If you need the choice and not just the value, either store a `parent` (or `take`) array while filling, or recompute by comparing `dp[i][j]` with the candidate values and walking back. Storing costs one more table; recomputing costs time but no space. Knapsack walks back by checking `dp[i][j] == dp[i-1][j-w[i]] + v[i]`; LCS walks diagonally on a match and up/left otherwise.

## Deep reads

### Source 1: Wikipedia — Dynamic programming
**URL:** https://en.wikipedia.org/wiki/Dynamic_programming
- "Dynamic programming (DP) is both a mathematical optimization method and an algorithmic paradigm."
- "it refers to simplifying a complex problem by breaking it down into simpler subproblems in a recursive manner."
- "There are two key attributes that a problem must have in order for dynamic programming to be applicable: optimal substructure and overlapping subproblems."
- "Optimal substructure means that the solution to a given optimization problem can be obtained by the combination of optimal solutions to its subproblems."
- "Overlapping subproblems means that the space of subproblems must be small, that is, any recursive algorithm solving the problem should solve the same subproblems over and over, rather than generating new subproblems."
- For F43: "Even though the total number of subproblems is actually small (only 43 of them), we end up solving the same problems over and over if we adopt a naive recursive solution such as this."
- On Fibonacci: the memoized version "requires only O(n) time instead of exponential time (but requires O(n) space)"; the bottom-up loop "only takes constant (O(1)) space, in contrast to the top-down approach which requires O(n) space".

### Source 2: Wikipedia — Memoization
**URL:** https://en.wikipedia.org/wiki/Memoization
- "memoization ... is an optimization technique used primarily to speed up computer programs. It works by storing the results of expensive calls to pure functions, so that these results can be returned quickly when the same inputs occur again."
- "It is a type of caching, normally implemented using a hash table."
- "It is a typical example of a space–time tradeoff, where the runtime of a program is reduced by increasing its memory usage."
- "A function can only be memoized if it is referentially transparent."

### Source 3: cp-algorithms — Knapsack Problem
**URL:** https://cp-algorithms.com/dynamic_programming/knapsack.html
- 0/1 transition: `f_{i,j} = max(f_{i-1,j}, f_{i-1,j-w_i} + v_i)`.
- "that should be executed in the decreasing order of j (so that f_{j-w_i} implicitly corresponds to f_{i-1,j-w_i} and not f_{i,j-w_i})."
- "Right before the pair (i, j) is processed, f_k corresponds to f_{i,k} for k > j, but to f_{i-1,k} for k < j."
- Complete knapsack: "The rule is identical, but it must now be executed in the increasing order of j, which is the only difference between the two problems in this form."
- "Despite having the same transition rule, the code above is incorrect for 0-1 knapsack."

Also worth reading: CLRS chapter on dynamic programming (ch. 15 in the 3rd edition, ch. 14 in the 4th), Jeff Erickson's *Algorithms* chapter 3, Dasgupta–Papadimitriou–Vazirani chapter 6, Bellman's 1957 *Dynamic Programming* book, and the LeetCode problems 70 (stairs), 198 (robber), 62/64 (grids), 416 (partition), 322/518 (coins).

## The single fact

**Dynamic programming is recursion plus memory: when a problem has optimal substructure and overlapping subproblems, define a state that keeps exactly the information the transition needs, solve each distinct state once (memoized top-down or tabulated bottom-up), and the cost is the number of states times the work per state.**

## What is still missing

- Practice, not notes: the LeetCode list above, plus LIS, LCS, edit distance, matrix chain and TSP.
- DP optimizations: divide-and-conquer DP, Knuth's optimization, monotone queue (used in multiple knapsack).
- Advanced state shapes: digit DP, tree DP, profile/broken-profile DP, bitmask DP beyond TSP.
- Proving greedy vs DP on a new problem (exchange argument) belongs to item 59.
- Reconstruction practice: walking a table back to an actual chosen set, not just the value.

## Next targets

- Item 59: "Greedy"
