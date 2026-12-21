# 055 — Ordering & Connectivity

**Part:** Data Structures & Algorithms (Coding Interviews) > Graphs > Ordering & connectivity
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

This is the middle of the Graphs section, between traversal (topic 54) and shortest paths (topic 56). The syllabus names four things:

- Topological sort, in both flavors: **Kahn's** (BFS, indegree) and **DFS** (reverse postorder).
- The **course-schedule** pattern: dependencies as a directed graph, cycle means impossible.
- **Union-Find** (disjoint set union, DSU): which elements are in the same set, under merges.
- **Minimum spanning tree**: **Kruskal** and **Prim**.

They look like four unrelated recipes, but they are two questions asked on two kinds of graph:

- **Ordering** asks: in what sequence can I process the vertices so that every dependency comes first? That only makes sense on a **directed** graph, and the answer exists exactly when the graph is acyclic.
- **Connectivity** asks: which vertices are in the same group? That is naturally an **undirected** question, answered by a DSU in near-constant time per operation. Add weights and ask for the cheapest way to keep every group connected, and you get an **MST**.

The link between the halves is that Kruskal's algorithm is literally "sort edges, then use a DSU", and a DSU also detects the undirected cycle that Kruskal must skip. Kahn's algorithm is a BFS whose queue is fed by indegrees, and the DFS flavor reuses the same traversal that finds cycles by coloring. So one mental model serves all of it: *keep a frontier, and maintain an invariant about what has been settled*.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two columns. The left column, ordering on directed graphs, holds topological sort with Kahn or DFS, then the course-schedule pattern. The right column, connectivity on undirected graphs, holds union-find, then Kruskal or Prim, then minimum spanning tree. A dashed line separates them.">
<defs><marker id="d550" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="26" text-anchor="middle">ordering (directed)</text>
<text class="h" x="360" y="26" text-anchor="middle">connectivity (undirected)</text>
<rect class="bxa" x="40" y="44" width="160" height="34" rx="6"/>
<text x="120" y="66" text-anchor="middle">topological sort</text>
<rect class="bx" x="40" y="106" width="160" height="34" rx="6"/>
<text x="120" y="128" text-anchor="middle">Kahn / DFS</text>
<rect class="bx" x="40" y="168" width="160" height="34" rx="6"/>
<text x="120" y="190" text-anchor="middle">course schedule</text>
<path class="ln" d="M120,78 V104" marker-end="url(#d550)"/>
<path class="ln" d="M120,140 V166" marker-end="url(#d550)"/>
<rect class="bxa" x="280" y="44" width="160" height="34" rx="6"/>
<text x="360" y="66" text-anchor="middle">union-find</text>
<rect class="bx" x="280" y="106" width="160" height="34" rx="6"/>
<text x="360" y="128" text-anchor="middle">Kruskal / Prim</text>
<rect class="bx" x="280" y="168" width="160" height="34" rx="6"/>
<text x="360" y="190" text-anchor="middle">minimum spanning tree</text>
<path class="ln" d="M360,78 V104" marker-end="url(#d550)"/>
<path class="ln" d="M360,140 V166" marker-end="url(#d550)"/>
<path class="gr dash" d="M240,40 V210"/>
<text class="s m" x="120" y="228" text-anchor="middle">one order that respects edges</text>
<text class="s m" x="360" y="228" text-anchor="middle">cheapest edges that keep it whole</text>
</svg>
<figcaption>The section splits into ordering on directed graphs and connectivity on undirected graphs; Kruskal sits where the two meet.</figcaption>
</figure>

## 1. Topological sort

### What it guarantees

A topological order of a directed graph is a permutation of its vertices such that for every edge $u \to v$, $u$ appears before $v$. Wikipedia puts it as: "for every directed edge (u,v) from vertex u to vertex v, u comes before v in the ordering".

- It exists **if and only if** the graph has no directed cycle, i.e. it is a DAG. A cycle $a \to b \to a$ would demand both $a$ before $b$ and $b$ before $a$.
- It is usually **not unique**. A DAG with $a \to b$ and $a \to c$ can put $b$ and $c$ in either order.
- It is exactly a **linear extension** of the partial order "u can reach v": the reachability relation of a DAG is a partial order, and a topological order is a total order that extends it.
- It can be computed in $O(V+E)$ time, which is optimal because you must read every edge.
- A topological order exists even if the DAG is disconnected, as long as every component is acyclic.

Where it shows up in real systems: build order in `make`, package install order, spreadsheet formula recalculation, linker symbol resolution, instruction scheduling, PERT project scheduling, and **autograd**. PyTorch's engine walks the computation graph in reverse topological order from the loss back to the leaves, accumulating gradients; a cycle there would be an infinite backward pass. The same order is a DP order: process vertices in topological order and every predecessor is already final.

### Kahn's algorithm

Kahn (1962), "Topological sorting of large networks", *Communications of the ACM* 5(11):558–562. The idea is to repeatedly remove a vertex with no incoming edges.

```
indeg[v] = number of incoming edges of v
queue = all v with indeg[v] == 0
order = []
while queue:
    u = queue.pop()
    order.append(u)
    for v in adj[u]:
        indeg[v] -= 1
        if indeg[v] == 0: queue.append(v)
if len(order) != V: there is a cycle
```

Why it is correct: when $u$ is emitted, its indegree is zero, meaning every predecessor has already been emitted and every edge into $u$ is gone. Removing $u$'s outgoing edges can only free successors. So every edge points forward in `order`.

Why the length check detects cycles: if a cycle remains, every vertex on it has at least one incoming edge from the cycle, so none ever reaches indegree 0. More precisely, if the output has fewer than $V$ vertices, the remaining subgraph has at least one edge and every remaining vertex has indegree at least 1; walking backwards forever must repeat a vertex, which is a cycle.

Complexity: each vertex enters and leaves the queue once, each edge is relaxed once, so $O(V+E)$ time and $O(V)$ extra space (plus the graph). In Python use `collections.deque`; `list.pop(0)` is $O(n)$ and turns the loop quadratic.

Variants worth knowing:

- **Queue, stack or set** all work and give different valid orders. Kahn's original formulation used a set $S$.
- **Min-heap** instead of a queue gives the lexicographically smallest topological order in $O((V+E)\log V)$. This is the tie-breaking used by the Coffman–Graham algorithm for layered graph drawing and parallel scheduling, and it is what "return the smallest order" problems want (e.g. Codeforces 510C, Alien Dictionary).
- **Process the queue level by level** (snapshot its size, emit one whole round). The number of rounds is the length of the longest path in the DAG. This is the "parallel courses / semesters" view, and reversing it (peel leaves) finds tree centers in Minimum Height Trees.
- **Incremental** Kahn: `graphlib.TopologicalSorter` in the Python standard library (3.9+) is exactly this. Nodes count their unprocessed predecessors, `get_ready()` returns the current zero set, `done()` decrements successors, and `prepare()` raises `CycleError` if a cycle exists. I read the CPython source on this machine: it keeps `npredecessors` per node and a `_ready_nodes` list, i.e. Kahn with an explicit frontier rather than an indegree array.

### DFS topological sort

Run a depth-first search and append each vertex to a list **after** all of its descendants are finished (postorder). Then reverse the list. Equivalently, topological order is vertices in **descending exit time**.

Why: when `dfs(u)` finishes, every vertex reachable from $u$ has already finished and is earlier in the postorder. So for every edge $u \to v$, $v$ precedes $u$ in postorder, hence $u$ precedes $v$ after reversing.

Cycle detection comes for free with three colors:

- **white** = not visited,
- **gray** = on the current recursion stack,
- **black** = finished.

A edge to a **gray** vertex is a back edge and proves a cycle. An edge to a black vertex is a cross or forward edge and is harmless. (For undirected graphs the parent edge must be skipped, and gray/black need not be distinguished; cp-algorithms notes a boolean visited array is enough there.)

cp-algorithms describes the same algorithm as "the list represents the reversed topological order" and notes that on a cyclic graph the result is still meaningful: if $u$ can reach $v$ but not vice versa, $u$ comes first. Kosaraju's SCC algorithm leans on exactly that.

Practical warnings:

- **Recursion depth.** Python's default recursion limit is 1000; a path graph with $10^5$ vertices blows up. Use an explicit stack or Kahn. Raising `sys.setrecursionlimit` helps on the main thread but not on threads with small stacks, and a real stack overflow can crash the interpreter.
- An **iterative postorder** can be done with two stacks (push $u$, pop into output, push children, then reverse), but that version loses cycle detection. For cycle detection iteratively, keep an explicit `(node, child_index)` stack plus the color array.
- Graph edges may be duplicated; each duplicate still counts as an edge for cycle detection but not for correctness of the order.

### Kahn vs DFS

| | Kahn | DFS |
| --- | --- | --- |
| Structure | BFS with indegree counts | recursion / explicit stack |
| Order produced | directly | reverse postorder |
| Cycle detection | `len(order) < n` | back edge to gray |
| Lexicographic order | easy with a heap | awkward |
| Level / parallel info | free (process by layers) | needs extra work |
| Other uses | scheduling, dependency resolution | SCC (Kosaraju, Tarjan), bridges, DP on DAG |
| Complexity | $O(V+E)$ | $O(V+E)$ |

Rule of thumb: **Kahn** when you need an order, a cycle verdict, or lexicographic tie-breaking without recursion; **DFS** when you are already traversing, want SCCs, or want to attach DP to the finish times.

### Uniqueness

A topological order is unique exactly when every consecutive pair in it is joined by an edge, i.e. the order is a Hamiltonian path. If two consecutive vertices are not adjacent, swapping them gives another valid order. This gives a linear-time uniqueness test on a DAG even though Hamilton path is NP-hard on general directed graphs. With Kahn, the test is "the frontier always has exactly one node". Sequence Reconstruction (LeetCode 444) is this test in disguise.

## 2. The course-schedule pattern

The canonical statement is LeetCode 207, Course Schedule: given `numCourses` and `prerequisites[i] = [a, b]` meaning "you must take course b first if you want to take course a", return whether you can finish all courses. LeetCode 210, Course Schedule II, asks for the order itself.

**Edge direction is the whole game.** `[a, b]` means $b$ before $a$, so add the edge $b \to a$ and `indeg[a] += 1`. Many wrong answers come from writing `adj[a].append(b)`. Note the subtlety: for the boolean version, reversing every edge preserves the cycle structure, so a reversed build can still pass 207. It fails 210, where the returned order would be wrong. Do it right once.

The template:

```python
from collections import deque

def find_order(n, prerequisites):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for a, b in prerequisites:      # b must come before a
        adj[b].append(a)
        indeg[a] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == n else []   # 207: bool(order)
```

Complexity $O(V+E)$ time, $O(V+E)$ space. With DFS, the same problem is "is there a cycle", tracked with a `visiting` set (gray) plus a `visited` set (black); NeetCode's DFS solution clears the prerequisite list of a finished course so it is never re-walked, which makes it linear rather than exponential.

Variants that reuse the pattern:

- **CSES 1679, Course Schedule**: $n$ courses, $m$ "a before b" requirements, print any order or `IMPOSSIBLE`. Same algorithm, 1-indexed.
- **Alien Dictionary (LeetCode 269)**: compare adjacent words, add an edge between the first differing characters, then topologically sort the alphabet. A cycle means the dictionary is inconsistent; a word being a prefix of an earlier word is also inconsistent.
- **Minimum Height Trees (LeetCode 310)**: repeatedly remove leaves (degree 1). The last one or two vertices are the centers; this is Kahn's peeling on an undirected tree.
- **Parallel Courses (LeetCode 1136)**: count Kahn levels (semesters); if all courses are not emitted, return -1.
- **Parallel Courses III (LeetCode 2050)**: process in topological order and keep `dist[v] = max(dist[v], dist[u] + time[u])`, i.e. longest path on a DAG.
- **Sequence Reconstruction (LeetCode 444)**: is the given sequence the *unique* topological order? Check the order is valid and the frontier never had more than one node.
- **Course Schedule IV (LeetCode 1462)**: asks for reachability between pairs, so it is transitive closure (Floyd–Warshall or topo plus bitsets), not just a cycle check.
- **Course Schedule III (LeetCode 630)**: a greedy deadline-scheduling problem with a max-heap. It has "course schedule" in the name but no graph at all. Recognize it by "duration and last day", not by prerequisites.
- **Graph Valid Tree (LeetCode 261)**: $n-1$ edges plus one connected component, checked with DSU or DFS.
- **Redundant Connection (LeetCode 684)**: add edges one by one; the first edge whose endpoints are already in the same DSU set is the answer.

Pitfalls, confirmed by both NeetCode and AlgoMonster's walkthroughs:

1. Reversing the edge direction.
2. Using one `visited` set in DFS: a node finished earlier is not on the current path, so it must not report a cycle.
3. Starting DFS from one vertex only; disconnected components hide cycles.
4. `list.pop(0)` instead of `deque.popleft()`.
5. Returning the partial order when a cycle exists.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Four courses: 0 points to 1, 1 points to 2, and 2 points back to 0, forming a cycle. Course 3 has no prerequisites. Kahn's queue starts with 3 only, emits one node, and stops, so one of four nodes is output and a cycle is reported.">
<defs><marker id="d55c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Course schedule: a cycle blocks everything</text>
<circle class="bxa" cx="100" cy="100" r="22"/>
<text class="mono" x="100" y="105" text-anchor="middle">0</text>
<circle class="bxa" cx="250" cy="70" r="22"/>
<text class="mono" x="250" y="75" text-anchor="middle">1</text>
<circle class="bxa" cx="250" cy="170" r="22"/>
<text class="mono" x="250" y="175" text-anchor="middle">2</text>
<circle class="bxo" cx="390" cy="120" r="22"/>
<text class="mono" x="390" y="125" text-anchor="middle">3</text>
<path class="ln" d="M120,92 L228,76" marker-end="url(#d55c)"/>
<path class="ln" d="M250,92 V148" marker-end="url(#d55c)"/>
<path class="ln" d="M230,160 L120,108" marker-end="url(#d55c)"/>
<text class="s m" x="100" y="138" text-anchor="middle">in 1</text>
<text class="s m" x="250" y="40" text-anchor="middle">in 1</text>
<text class="s m" x="250" y="208" text-anchor="middle">in 1</text>
<text class="s m" x="390" y="158" text-anchor="middle">in 0</text>
<text class="s mono" x="20" y="232">queue [3] → emit 3 → queue [] → 1 of 4 nodes: cycle 0→1→2→0</text>
</svg>
<figcaption>Only course 3 is free, so Kahn emits one node and stops; a cycle keeps every member's indegree above zero forever.</figcaption>
</figure>

## 3. Union-Find (disjoint set union)

### The problem and the interface

Maintain a partition of $\{0,\dots,n-1\}$ under two operations:

- `find(x)`: return the representative (leader) of $x$'s set. Same leader means same set.
- `union(a, b)`: merge the sets containing $a$ and $b$.
- `make_set(x)`: start a new singleton set.

This is the data structure for **incremental connectivity**: edges only get added, never removed. It cannot answer "what is the path from a to b", only "are they connected". That limitation is exactly why it is fast.

### Forest representation

Every set is a tree of parent pointers; the root points to itself and is the representative. `find` climbs to the root. `union` links one root under the other.

The naive version is bad: unioning $1$ with $2$, then $2$ with $3$, ..., always attaching the second root under the first, builds a chain of length $n$, so a single `find(1)` is $O(n)$.

### The two optimizations

**Path compression.** During `find(x)`, set every node on the path to point directly at the root. The sets do not change; only the tree shape does. A later find on any of those nodes is one hop.

```python
def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])   # recursive form
    return parent[x]
```

An iterative form avoids the recursion limit. **Path halving** is a neat one-pass variant: on each step, point $x$ at its grandparent and move to the grandparent.

```python
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]   # path halving
        x = parent[x]
    return x
```

**Union by size / rank.** Attach the smaller (or shallower) tree under the larger. The root of the larger tree stays the root. With size, `size[a] += size[b]` after `parent[b] = a`. With rank, the rank is an upper bound on height, incremented only when two equal-rank trees merge. This alone bounds height by $O(\log n)$.

```python
def union(a, b):
    a, b = find(a), find(b)
    if a == b:
        return False            # already connected: adding an edge would make a cycle
    if size[a] < size[b]:
        a, b = b, a
    parent[b] = a
    size[a] += size[b]
    return True
```

### Complexity and its history

For $m$ operations on $n$ elements:

| Implementation | Amortized cost |
| --- | --- |
| naive forest | $O(n)$ per find worst case |
| union by rank/size only | $O(\log n)$ per operation |
| path compression only | $O((m+n)\log n)$ (CLRS bound) |
| path compression + union by rank/size | $O(m\,\alpha(n))$, i.e. $O(\alpha(n))$ per operation |

$\alpha(n)$ is the inverse Ackermann function: it grows so slowly that it is at most 4 for every $n$ that can be written in the physical universe (cp-algorithms: $\alpha(n) \le 4$ for $n < 10^{600}$). So DSU operations are effectively constant time.

History:

- Galler and Fischer described disjoint-set forests in 1964 ("An improved equivalence algorithm", CACM 7(5):301–303).
- Hopcroft and Ullman proved the $O(\log^\ast n)$ bound in 1973.
- Tarjan proved the $O(m\,\alpha(n))$ bound in 1975 ("Efficiency of a good but not linear set union algorithm", JACM 22(2):215–225) and showed it tight for this class of algorithms.
- Tarjan and van Leeuwen analyzed path splitting, path halving and the other variants in 1984.
- Fredman and Saks proved in 1989 that $\Omega(\alpha(n))$ amortized is a lower bound for *any* disjoint-set structure in the cell-probe model, so the bound is optimal.

The intuition for why both optimizations together beat either alone: compression makes future finds on the same path cheap, but if unions are arbitrary the trees can keep growing tall elsewhere; union by rank keeps every tree shallow, and compression then makes each walk short. Neither alone handles both adversarial patterns.

### Where DSU earns its keep

- **Connected components** of an undirected graph: union every edge, then count distinct roots. LeetCode 547 (Number of Provinces), 323 (Number of Connected Components).
- **Undirected cycle detection**: an edge whose endpoints are already in one set closes a cycle. LeetCode 684 (Redundant Connection), and Kruskal's skip rule.
- **Kruskal's MST**: next section.
- **Merging records**: LeetCode 721 (Accounts Merge) unions emails (or ids) that appear in one account, then groups by root.
- **Image / grid components**: union each cell with its right and down neighbors; memory can be one row if processed row by row.
- **Most Stones Removed with Same Row or Column (LeetCode 947)**: union stones sharing a row or column; answer is stones minus components.
- **Graph Valid Tree (LeetCode 261)**: exactly $n-1$ successful unions and one component.
- **Parity DSU / online bipartiteness**: store the parity of the path to the root; an edge inside a component with equal parity creates an odd cycle.
- **Rollback DSU**: for offline dynamic connectivity (segment tree over time), union by size only, no path compression, and undo by restoring the old parent and size.
- **Clustering**: single-linkage agglomerative clustering is Kruskal on pairwise distances; cutting the $k-1$ largest MST edges leaves $k$ clusters.

Limits: it cannot split a set or delete an element efficiently (that is the "dynamic connectivity" problem), cannot report the actual path, and path compression is incompatible with rollback because it rewrites many pointers at once.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two trees before merging: root 1 with children 2 and 3, size 3, and root 4 with child 5, size 2. After union, root 4 hangs under root 1, and 5 stays under 4, giving one tree of size 5 and height at most 2.">
<defs><marker id="d55u" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">union by size: small tree hangs under big tree</text>
<rect class="bxa" x="100" y="42" width="44" height="28" rx="5"/>
<text class="mono" x="122" y="61" text-anchor="middle">1</text>
<rect class="bx" x="48" y="102" width="44" height="28" rx="5"/>
<text class="mono" x="70" y="121" text-anchor="middle">2</text>
<rect class="bx" x="148" y="102" width="44" height="28" rx="5"/>
<text class="mono" x="170" y="121" text-anchor="middle">3</text>
<path class="ln" d="M112,70 L80,100" marker-end="url(#d55u)"/>
<path class="ln" d="M132,70 L164,100" marker-end="url(#d55u)"/>
<text class="s m" x="122" y="146" text-anchor="middle">size 3</text>
<rect class="bxo" x="330" y="42" width="44" height="28" rx="5"/>
<text class="mono" x="352" y="61" text-anchor="middle">4</text>
<rect class="bx" x="330" y="102" width="44" height="28" rx="5"/>
<text class="mono" x="352" y="121" text-anchor="middle">5</text>
<path class="ln" d="M352,70 V100" marker-end="url(#d55u)"/>
<text class="s m" x="352" y="146" text-anchor="middle">size 2</text>
<rect class="bxa" x="218" y="176" width="44" height="28" rx="5"/>
<text class="mono" x="240" y="195" text-anchor="middle">1</text>
<rect class="bx" x="120" y="236" width="44" height="28" rx="5"/>
<text class="mono" x="142" y="255" text-anchor="middle">2</text>
<rect class="bx" x="190" y="236" width="44" height="28" rx="5"/>
<text class="mono" x="212" y="255" text-anchor="middle">3</text>
<rect class="bx" x="290" y="236" width="44" height="28" rx="5"/>
<text class="mono" x="312" y="255" text-anchor="middle">4</text>
<rect class="bx" x="290" y="276" width="44" height="24" rx="5"/>
<text class="mono" x="312" y="293" text-anchor="middle">5</text>
<path class="ln" d="M228,204 L156,234" marker-end="url(#d55u)"/>
<path class="ln" d="M236,204 L216,234" marker-end="url(#d55u)"/>
<path class="ln" d="M252,204 L302,234" marker-end="url(#d55u)"/>
<path class="ln" d="M312,264 V274" marker-end="url(#d55u)"/>
<text class="s ok" x="400" y="196">size 3 + 2 = 5</text>
</svg>
<figcaption>Union by size makes the bigger root the parent; the merged tree stays shallow, so finds stay cheap.</figcaption>
</figure>

## 4. Minimum spanning trees

### Definition and basic facts

Given a connected, undirected, edge-weighted graph, a spanning tree is a subset of edges that connects all vertices and has no cycle. A **minimum spanning tree** (MST) is a spanning tree of minimum total weight. For a disconnected graph the same greedy algorithms give a **minimum spanning forest**, one MST per component.

- Every spanning tree has exactly $V-1$ edges. So an MST has $V-1$ edges per connected component; fewer means the graph is disconnected.
- If all edge weights are distinct, the MST is unique. With ties there can be many MSTs, but all have the same total weight and even the same multiset of edge weights.
- An MST is a minimum bottleneck spanning tree: it minimizes the maximum edge weight over all spanning trees.
- Every MST minimizes the weight of the maximum edge on the path between any pair? No: the MST path is the minimax path, i.e. it minimizes the maximum edge on that path. That is why "path with minimum effort" can be solved with an MST.
- **Cut property**: for any cut $(S, V-S)$, if an edge $e$ crossing the cut is strictly lighter than every other crossing edge, then $e$ belongs to every MST. Proof: if an MST $T$ lacked $e$, adding $e$ makes a cycle that crosses the cut back through some other edge $e'$; replacing $e'$ with $e$ gives a lighter spanning tree, contradiction.
- **Cycle property**: for any cycle, the heaviest edge on it (if unique) is in no MST. Proof: if an MST contained it, removing it splits the tree, and the rest of the cycle reconnects the split with a lighter edge, again a contradiction.
- These two properties are the whole theory: every greedy MST algorithm is a way of choosing edges that are safe by one of them.

### Kruskal's algorithm (1956)

Sort all edges by weight. Walk them in increasing order and keep an edge if its endpoints are in different DSU sets; otherwise skip it (it would form a cycle). Stop when $V-1$ edges are kept.

```python
def kruskal(n, edges):          # edges: (w, u, v)
    dsu = DSU(n)
    total = used = 0
    for w, u, v in sorted(edges):
        if dsu.union(u, v):
            total += w
            used += 1
            if used == n - 1:
                break
    return total if used == n - 1 else None   # None: not connected
```

- Complexity: sorting is $O(E\log E)$ and dominates. The DSU pass is $O(E\,\alpha(V))$. With integer weights small enough for counting/radix sort, the sort is linear and the DSU term becomes the bottleneck.
- Correctness: the kept edge is the lightest edge crossing the cut between its two current components (any lighter edge would have been considered earlier and would have merged them), so it is safe by the cut property. Induction gives an MST.
- It naturally produces a forest; track `used` to detect a disconnected graph.
- Prefer Kruskal when the graph is sparse, when edges are already sorted or easy to sort, or when you want the forest without extra work.

### Prim's algorithm (Jarník 1930, Prim 1957, Dijkstra 1959)

Grow one tree from an arbitrary start vertex. At each step add the cheapest edge from the tree to a vertex outside it.

```python
import heapq

def prim(n, adj, start=0):
    seen = [False] * n
    heap = [(0, start)]
    total = used = 0
    while heap and used < n:
        w, u = heapq.heappop(heap)
        if seen[u]:
            continue
        seen[u] = True
        total += w
        used += 1
        for v, wt in adj[u]:
            if not seen[v]:
                heapq.heappush(heap, (wt, v))
    return total if used == n else None
```

- Correctness: the chosen edge is the lightest edge crossing the cut (tree, rest), so it is safe by the cut property.
- Complexity depends on the priority queue:
  - simple array scan of the best edge per vertex: $O(V^2)$, best for dense graphs;
  - binary heap + adjacency list: $O(E\log V)$ (lazy deletion version above pushes duplicates, still $O(E\log V)$);
  - Fibonacci heap with decrease-key: $O(E + V\log V)$.
- It is Dijkstra-shaped but not Dijkstra: the key is the weight of the edge to the tree, not the distance from the source. Confusing the two is a classic bug.
- It needs a connected graph (or a loop over components).
- Prefer Prim on dense graphs and complete graphs, especially the $O(V^2)$ array version: for the Euclidean MST on $n$ points you can avoid materializing $O(n^2)$ edges? You still scan all pairs, $O(n^2)$ time, but only $O(n)$ extra memory.

### Borůvka (1926)

The first MST algorithm, invented for electrical coverage of Moravia. Each component picks its cheapest outgoing edge, all picks are added, components are contracted, repeat. Each round halves the number of components, so $O(E\log V)$ with DSU. It is the friendliest to parallel and distributed implementations. Karger–Klein–Tarjan later gave a randomized linear-time algorithm, and Chazelle gave $O(E\,\alpha(E,V))$ deterministic with a soft heap.

### MST is not a shortest-path tree

This is the most common conceptual mix-up. MST minimizes the **sum over all edges**; a shortest-path tree minimizes **distance from one source**. They can differ.

Counterexample: triangle $A-B$ weight 2, $B-C$ weight 2, $A-C$ weight 3.

- MST: $AB + BC$, total 4.
- Shortest paths from $A$: $A \to C$ directly costs 3, so the shortest-path tree uses $AC$ (and $AB$), total 5.
- The MST path from $A$ to $C$ costs 4, not the shortest 3.

So use an MST when every vertex must be connected as cheaply as possible; use Dijkstra/BFS when distances from a source matter.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A graph split by a dashed cut into A, B on the left and C, D, E on the right. Edges inside the sides are light. Three edges cross the cut with weights 4, 6 and 2. The weight-2 edge B to D is drawn bold, because the lightest edge across any cut is safe for a minimum spanning tree.">
<defs><marker id="d55m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Cut property: the lightest crossing edge is safe</text>
<circle class="bx" cx="70" cy="80" r="17"/>
<text class="mono" x="70" y="85" text-anchor="middle">A</text>
<circle class="bx" cx="70" cy="190" r="17"/>
<text class="mono" x="70" y="195" text-anchor="middle">B</text>
<circle class="bx" cx="260" cy="70" r="17"/>
<text class="mono" x="260" y="75" text-anchor="middle">C</text>
<circle class="bx" cx="260" cy="170" r="17"/>
<text class="mono" x="260" y="175" text-anchor="middle">D</text>
<circle class="bx" cx="410" cy="120" r="17"/>
<text class="mono" x="410" y="125" text-anchor="middle">E</text>
<path class="gr" d="M70,97 V173" marker-end="url(#d55m)"/>
<path class="gr" d="M260,87 V153" marker-end="url(#d55m)"/>
<path class="gr" d="M277,170 L393,127" marker-end="url(#d55m)"/>
<path class="ln" d="M87,78 L243,72" marker-end="url(#d55m)"/>
<path class="ln" d="M82,96 L248,158" marker-end="url(#d55m)"/>
<path class="lo" d="M87,188 L243,174" marker-end="url(#d55m)"/>
<path class="gr dash" d="M165,40 C140,80 190,120 165,160 C140,200 190,220 170,244"/>
<text class="s m" x="165" y="32" text-anchor="middle">cut</text>
<text class="s" x="84" y="140">9</text>
<text class="s" x="274" y="124">3</text>
<text class="s" x="330" y="158">5</text>
<text class="s" x="165" y="62" text-anchor="middle">4</text>
<text class="s" x="110" y="120">6</text>
<text class="s ok" x="200" y="170" text-anchor="middle">2</text>
<text class="s ok" x="20" y="272">lightest edge across a cut is safe: some MST must use it</text>
</svg>
<figcaption>Any cut splits the vertices in two; the cheapest edge crossing it can be added without regret, which is what both Kruskal and Prim exploit.</figcaption>
</figure>

### Interview problems for MST

- **Min Cost to Connect All Points (LeetCode 1584)**: complete graph on points with Manhattan distance. Prim with an array is $O(n^2)$; Kruskal would build $O(n^2)$ edges.
- **Connecting Cities With Minimum Cost (LeetCode 1135)**: Kruskal, return -1 if not connected.
- **Optimize Water Distribution in a Village (LeetCode 1168)**: add a virtual node 0 connected to each house by the cost of digging a well, then run MST.
- **Find Critical and Pseudo-Critical Edges in MST (LeetCode 1489)**: for each edge, run Kruskal with it forced (does it appear in some MST?) and excluded (is the MST weight higher without it?). $O(E^2 \alpha(V))$ is fine for small inputs.
- **Path With Minimum Effort (LeetCode 1631)**: minimax path; binary search plus BFS, Dijkstra on max edge, or an MST where the answer is the largest edge on the MST path.
- **Swim in Rising Water (LeetCode 778)**: same minimax flavor.

## 5. Decision sheet

| The problem says... | Reach for | Cost |
| --- | --- | --- |
| prerequisites, build order, "can you finish", dependency cycle | topological sort (Kahn) | $O(V+E)$ |
| lexicographically smallest valid order | Kahn with a min-heap | $O((V+E)\log V)$ |
| order plus "all paths", SCC, DP on DAG | DFS postorder / colors | $O(V+E)$ |
| "are these connected", merge groups, count components, cycle in undirected graph | DSU | $O(\alpha(n))$ per op |
| cheapest network connecting everything, "minimum cost to connect" | MST: Kruskal (sparse) or Prim (dense) | $O(E\log E)$ / $O(E\log V)$ / $O(V^2)$ |
| shortest distance from a source | BFS (unweighted) or Dijkstra (non-negative) | $O(V+E)$ / $O(E\log V)$ |
| minimax "path where the worst edge is smallest" | MST bottleneck path, or Dijkstra on max, or binary search | $O(E\log E)$ |

Recognition cues: the words **before/after/depends on/prerequisite** mean ordering; **connected/group/merge/same set** mean DSU; **connect all/minimum cost/network** mean MST; **distance/shortest** mean neither MST nor topo.

## 6. Python in practice

- `graphlib.TopologicalSorter` (stdlib, 3.9+) is an incremental Kahn: `add(node, *predecessors)`, `prepare()`, `get_ready()`, `done()`, `static_order()`, and `CycleError` with the offending cycle in `args[1]`.
- `collections.deque` for the Kahn frontier; `heapq` for the lexicographic version and for Prim.
- `scipy.sparse.csgraph.minimum_spanning_tree` computes an MST with **Kruskal** (its documentation says so) on a sparse matrix, returning a sparse tree; it returns a forest for disconnected input.
- `networkx` ships all three MST algorithms (`kruskal_mst_edges`, `prim_mst_edges`, `boruvka_mst_edges`, plus `minimum_spanning_tree`) and `topological_sort` / `lexicographical_topological_sort`. I checked the installed source (networkx 3.4.2): `kruskal_mst_edges` uses `UnionFind`, and `topological_sort` yields from `topological_generations`.
- Speed tips: flatten `find` into a local loop with path halving, use `list` of ints for `parent` and `size`, avoid recursion on deep graphs, and remember that Python's sort is $O(E\log E)$ in C and usually cheaper than your DSU loop for moderate $E$.

## Sources

- Kahn, A. B. (1962). Topological sorting of large networks. *CACM* 5(11), 558–562. https://doi.org/10.1145/368996.369025
- Tarjan, R. E. (1976). Edge-disjoint spanning trees and depth-first search. *Acta Informatica* 6(2), 171–185. https://doi.org/10.1007/BF00268499
- Cormen, Leiserson, Rivest, Stein. *Introduction to Algorithms*, 2nd ed., section 22.4 (topological sort), chapter 23 (MST), chapter 21 (disjoint sets).
- Galler, B. A., and Fischer, M. J. (1964). An improved equivalence algorithm. *CACM* 7(5), 301–303. https://doi.org/10.1145/364099.364331
- Tarjan, R. E. (1975). Efficiency of a good but not linear set union algorithm. *JACM* 22(2), 215–225. https://doi.org/10.1145/321879.321884
- Tarjan, R. E., and van Leeuwen, J. (1984). Worst-case analysis of set union algorithms. *JACM* 31(2), 245–281. https://doi.org/10.1145/62.2160
- Fredman, M., and Saks, M. (1989). The cell probe complexity of dynamic data structures. *STOC '89*, 345–354. https://doi.org/10.1145/73007.73040
- Kruskal, J. B. (1956). On the shortest spanning subtree of a graph and the traveling salesman problem. *Proc. AMS* 7(1), 48–50. https://doi.org/10.1090/S0002-9939-1956-0078686-7
- Prim, R. C. (1957). Shortest connection networks and some generalizations. *Bell System Technical Journal* 36(6), 1389–1401. https://doi.org/10.1002/j.1538-7305.1957.tb01515.x
- Jarník, V. (1930). O jistém problému minimálním. *Práce Moravské Přírodovědecké Společnosti* 6(4), 57–63. https://hdl.handle.net/10338.dmlcz/500726
- Borůvka, O. (1926). O jistém problému minimálním. *Práce Moravské Přírodovědecké Společnosti* 3, 37–58.
- Wikipedia: Topological sorting, Disjoint-set data structure, Kruskal's algorithm, Prim's algorithm, Minimum spanning tree.
- cp-algorithms: Topological Sorting, Disjoint Set Union, MST Kruskal, MST Prim, Finding a cycle.
- LeetCode 207, 210, 269, 310, 444, 547, 684, 721, 1136, 1168, 1462, 1489, 1584, 1631, 2050; CSES 1679.
- Python docs, `graphlib`. https://docs.python.org/3/library/graphlib.html
- SciPy docs, `scipy.sparse.csgraph.minimum_spanning_tree`. https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.minimum_spanning_tree.html
- NeetCode and AlgoMonster walkthroughs of Course Schedule and Course Schedule II.
