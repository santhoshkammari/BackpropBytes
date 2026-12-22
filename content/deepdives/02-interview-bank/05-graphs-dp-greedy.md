# Graphs, recursion, DP & greedy

The part where the same idea recurses: a graph is a recursion with a visited set, DP is recursion with a cache, and greedy is DP that proves it need not look back.

### 1. Adjacency list or adjacency matrix?

**Answer.** A list of neighbors costs O(V + E) space and iterates a vertex's neighbors in O(degree), which is what BFS, DFS and Dijkstra want. A matrix costs O(V²) space but answers "is there an edge u-v?" in O(1) and is natural for dense graphs or Floyd-Warshall. For sparse graphs (E ≈ V) the list wins; for dense ones (E ≈ V²) the matrix is fine. BFS/DFS are O(V + E) with a list and O(V²) with a matrix.

**Explained in:** [Graphs](../parts/02-data-structures-algorithms-coding-interviews.html#graphs)

### 2. BFS or DFS: which one do you pick?

**Answer.** BFS for shortest paths in unweighted graphs, level-by-level traversal, and "nearest" anything, because it visits vertices in order of distance. DFS for connected components, cycle detection, topological order, backtracking and anything where you want to go deep and undo. Both are O(V + E) with an adjacency list; only the queue versus stack differs.

**Explained in:** [Graphs](../parts/02-data-structures-algorithms-coding-interviews.html#graphs)

### 3. On a grid, when do you mark a cell visited?

**Answer.** When you enqueue it, not when you dequeue it. If you mark on pop, the same cell can be pushed by several neighbors and the queue blows up (and distances can be overwritten). Mark on push, store the distance in the queue entry (or a distance array), and check bounds and obstacles before pushing. Then the first time a cell is popped its distance is final, which is why BFS gives the shortest path.

**Explained in:** [Graphs](../parts/02-data-structures-algorithms-coding-interviews.html#graphs)

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A small graph with A at the top, B and C one edge away, D and E two edges away, and F three edges away. Labels on the right group the nodes by distance, showing that BFS finishes each layer before the next.">
<defs><marker id="ib05a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="24" y="26">BFS explores in layers</text>
<path class="ln" d="M80,60 V200"/>
<path class="ln" d="M80,60 L200,130"/>
<path class="ln" d="M80,130 V200"/>
<path class="ln" d="M200,130 L80,200"/>
<path class="ln" d="M200,130 V200"/>
<path class="ln" d="M80,200 L140,265"/>
<path class="ln" d="M200,200 L140,265"/>
<circle class="bxa" cx="80" cy="60" r="18"/><text class="s" x="80" y="65" text-anchor="middle">A</text>
<circle class="bx" cx="80" cy="130" r="18"/><text class="s" x="80" y="135" text-anchor="middle">B</text>
<circle class="bx" cx="200" cy="130" r="18"/><text class="s" x="200" y="135" text-anchor="middle">C</text>
<circle class="bx" cx="80" cy="200" r="18"/><text class="s" x="80" y="205" text-anchor="middle">D</text>
<circle class="bx" cx="200" cy="200" r="18"/><text class="s" x="200" y="205" text-anchor="middle">E</text>
<circle class="bxo" cx="140" cy="265" r="18"/><text class="s" x="140" y="270" text-anchor="middle">F</text>
<text class="s m" x="300" y="64">layer 0: start</text>
<text class="s m" x="300" y="134">layer 1: 1 edge</text>
<text class="s m" x="300" y="204">layer 2: 2 edges</text>
<text class="s m" x="300" y="269">layer 3: 3 edges</text>
<text class="s m" x="24" y="292">Queue: [A], then [B, C], then [D, E], then [F].</text>
</svg>
<figcaption>Every node is dequeued in order of its distance from A, so the first time you reach a node is the shortest unweighted path.</figcaption>
</figure>

### 4. Topological sort: Kahn's algorithm versus DFS post-order?

**Answer.** Kahn repeatedly takes a vertex with in-degree 0, appends it, and decrements its neighbors: if fewer than V vertices come out, there is a cycle. DFS pushes a vertex after all its descendants and reverses the finish order. Both are O(V + E). Kahn is easier to reason about for "detect a cycle" and gives a natural order for scheduling; DFS is shorter to write when you already have a DFS.

**Explained in:** [Graphs](../parts/02-data-structures-algorithms-coding-interviews.html#graphs)

### 5. Union-Find: what do path compression and union by rank buy?

**Answer.** Union by rank (or size) keeps the trees shallow when merging; path compression flattens every node on a find path to point at the root. Together they give amortized O(α(n)) per operation, effectively constant. It shines when edges arrive dynamically and you only need connectivity, e.g. Kruskal, "number of components", or detecting a cycle as you add an edge, where a repeated BFS would be O(V + E) each time.

**Explained in:** [Graphs](../parts/02-data-structures-algorithms-coding-interviews.html#graphs)

### 6. Dijkstra: why does it fail with negative edges, and what is its cost?

**Answer.** Dijkstra finalizes a vertex when it is popped, assuming no later path can be cheaper. With a negative edge, a longer-looking path can become cheaper after the fact, so the assumption breaks. With a binary heap: O((V + E) log V); with an array scan: O(V²); with a Fibonacci heap: O(E + V log V). It needs non-negative weights, and it is just BFS with a priority queue.

**Explained in:** [Graphs](../parts/02-data-structures-algorithms-coding-interviews.html#graphs)

### 7. When do you need Bellman-Ford instead?

**Answer.** With negative edge weights, or when you need to detect a negative cycle. Relax every edge V − 1 times: after k rounds you have the shortest paths using at most k edges. A V-th round that still improves something means a reachable negative cycle. Cost O(V·E), so only use it when Dijkstra's assumptions fail or V·E is acceptable.

**Explained in:** [Graphs](../parts/02-data-structures-algorithms-coding-interviews.html#graphs)

### 8. Write the backtracking template from memory.

**Answer.** `def bt(state): if done(state): record(); return; for choice in options(state): if valid(choice): apply(choice); bt(state); undo(choice)`. The `undo` is what makes it backtracking instead of plain recursion. Pruning (`if valid` and bounds) is what makes it pass instead of time out; the worst case is still exponential (2ⁿ subsets, n! permutations), so state the branching factor and depth.

**Explained in:** [Recursion → backtracking → DP → greedy](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy)

### 9. How do you know a problem is DP?

**Answer.** Two properties: optimal substructure (the best answer is built from best answers to subproblems) and overlapping subproblems (the same subproblem is asked again and again). If subproblems do not overlap, plain recursion or divide and conquer is fine; if they overlap, cache them. If a local choice is provably enough, it is greedy. The tell in interviews: "count the ways", "minimum/maximum cost", "is it possible", with a state describable by a few indices.

**Explained in:** [Recursion → backtracking → DP → greedy](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy)

### 10. Memoization or tabulation?

**Answer.** Memoization is recursion plus a cache: write the natural recurrence, only compute states that are needed, and pay O(depth) stack. Tabulation fills an array bottom-up: no recursion limit, often less memory (you can keep only the last row), but you must know the order and compute states that may be unused. They have the same asymptotic complexity; choose memo for speed of writing, tabulation for space and stack safety.

**Explained in:** [Recursion → backtracking → DP → greedy](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy)

### 11. House robber: what is the state and the transition?

**Answer.** `dp[i]` = the best total using the first i houses. Either skip house i: `dp[i-1]`, or rob it: `dp[i-2] + a[i-1]`. So `dp[i] = max(dp[i-1], dp[i-2] + a[i-1])` with `dp[0] = 0`, `dp[1] = a[0]`. Only two previous values are needed, so space drops to O(1). It is the 1D DP shape: one index, two choices.

**Explained in:** [Recursion → backtracking → DP → greedy](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy)

### 12. 0/1 knapsack versus unbounded: why does the loop order matter?

**Answer.** With `dp[w]` = best value at capacity w, the 0/1 transition is `dp[w] = max(dp[w], dp[w - wt] + val)` and w must run downward so `dp[w - wt]` is still from the previous item (each item used once). For unbounded items the same line with w running upward lets the current item be reused. That one direction change is the whole difference; forgetting it silently turns 0/1 into unbounded.

**Explained in:** [Recursion → backtracking → DP → greedy](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy)

### 13. Edit distance: what does `dp[i][j]` mean?

**Answer.** The minimum edits to turn the first i characters of word1 into the first j characters of word2. If the characters match, `dp[i][j] = dp[i-1][j-1]`; otherwise 1 + the min of delete (`dp[i-1][j]`), insert (`dp[i][j-1]`) and replace (`dp[i-1][j-1]`). Base cases: `dp[i][0] = i`, `dp[0][j] = j`. O(mn) time; O(min(m, n)) space with two rows.

**Explained in:** [Recursion → backtracking → DP → greedy](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy)

### 14. LIS in O(n log n): what is the `tails` array?

**Answer.** `tails[k]` is the smallest possible tail of any increasing subsequence of length k + 1 found so far; it stays sorted. For each x, binary search the first tail ≥ x and replace it (or append if x is larger than all). The length of `tails` is the LIS length, O(n log n). It gives the length, not the subsequence: reconstructing needs parent pointers stored per element.

**Explained in:** [Recursion → backtracking → DP → greedy](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy)

### 15. When is greedy correct, and how do you argue it?

**Answer.** When a locally best choice can be extended to a global optimum. The standard proof is an exchange argument: take an optimal solution, show you can swap its first choice for the greedy one without making it worse, and induct. Classic case: interval scheduling, sort by end time and always take the earliest-ending compatible interval, because it leaves the most room. If no exchange argument exists, the problem probably needs DP; coin change with arbitrary denominations is the classic greedy counterexample.

**Explained in:** [Recursion → backtracking → DP → greedy](../parts/02-data-structures-algorithms-coding-interviews.html#recursion-backtracking-dynamic-programming-greedy)
