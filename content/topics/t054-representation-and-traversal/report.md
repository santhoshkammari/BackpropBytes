# 054 — Representation & traversal

**Part:** Data Structures & Algorithms (Coding Interviews) > Graphs > Representation & traversal
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A graph is `G = (V, E)`: a set of vertices and a set of edges, each edge a pair of vertices (or an ordered pair, if the graph is directed). Almost every graph interview question is one of two things:

1. **How do I store it?** The representation decides whether an operation is `O(1)`, `O(deg v)` or `O(V)`.
2. **How do I walk it?** BFS and DFS visit every vertex and edge once, in `O(V + E)` with an adjacency list, and nearly every graph algorithm is a BFS or DFS with a small state machine bolted on.

The two traversals differ only in the container of the frontier: a **queue** for BFS, a **stack** (or the call stack) for DFS. Same loop, different order, and that order is the whole difference between "shortest path" and "connected components".

Primary sources used here: CLRS ch. 22 (*Introduction to Algorithms*, representations 22.1, BFS 22.2, DFS 22.3), the cp-algorithms graph pages (BFS, DFS, connected components, bipartite check, cycle finding, topological sort), and the Wikipedia articles on adjacency lists/matrices, BFS, DFS, bipartite graphs and flood fill.

## Vocabulary that pays rent

- **Undirected vs directed**: an undirected edge `{u, v}` is two arcs; a directed edge `u -> v` is one. Store undirected edges twice.
- **Degree** `deg(v)` = number of incident edges. In a directed graph, **in-degree** and **out-degree**.
- **Handshake lemma**: `sum(deg v) = 2E` for an undirected graph. Corollary: the number of odd-degree vertices is even. Quick sanity checks in an interview: a graph with 3 vertices of degree 3 is impossible; a tree with `V` vertices has `V - 1` edges.
- **Simple graph**: no self-loops, no parallel edges. Most interview inputs are simple; when they are not, parent-based cycle detection breaks (see below).
- **Sparse vs dense**: density `d = E / V^2`. Sparse means `E` is `O(V)` (social graph, grid); dense means `E` is close to `V^2` (similarity matrix, complete graph).
- **Weighted**: each edge carries a cost. BFS is for unweighted; Dijkstra/Bellman-Ford are the weighted successors (topic 56).
- **Connected components**: maximal sets of vertices mutually reachable in an undirected graph. For directed graphs there are **weakly** connected components (ignore direction) and **strongly** connected components (SCC, topic 55).
- **Implicit graph**: vertices and edges are not stored at all, only rules to generate neighbors. A grid, a maze, a word-ladder, a game state space.

## Representation: the three stores

CLRS 22.1 and Wikipedia's adjacency list/matrix articles frame it as a space-vs-query trade:

| Operation | Adjacency list | Adjacency matrix |
|---|---|---|
| Space | `O(V + E)` | `O(V^2)` |
| Iterate neighbors of `v` | `O(deg v)` | `O(V)` (scan a row) |
| Test edge `(u, v)` | `O(deg u)`; `O(1)` if each list is a hash set | `O(1)` |
| Add edge | `O(1)` | `O(1)` |
| Remove edge | `O(deg v)` | `O(1)` |
| Best for | sparse graphs, traversal, most interviews | dense graphs, tiny `V`, `O(1)` edge queries, matrix math |

**Adjacency list** (`adj[v]` = list of neighbors; for undirected graphs every edge appears twice, so `2E` entries):

```python
adj = [[] for _ in range(n)]
for u, v in edges:
    adj[u].append(v)
    adj[v].append(u)      # drop this line for directed graphs
```

Weighted variant stores `(neighbor, weight)` tuples. This is the default in interviews because every traversal is `O(V + E)` and most inputs are sparse.

**Adjacency matrix** (`A[u][v] = 1` or the weight; `A` is symmetric for undirected graphs):

```python
A = [[0] * n for _ in range(n)]
for u, v in edges:
    A[u][v] = A[v][u] = 1
```

It costs `V^2` memory even when the graph has 3 edges, but an edge query is a single index and the matrix fits numpy/linear algebra (spectral graph theory, matrix powers count walks: `(A^k)[i][j]` = number of walks of length `k` from `i` to `j`).

**Edge list** (`[(u, v, w), ...]`) is the input format and the right store for Kruskal / Bellman-Ford, where you process edges in bulk; it is the worst for traversal.

**Grids** are graphs in disguise and need no store at all:

```python
for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):   # 4-neighborhood
    nr, nc = r + dr, c + dc
```

The grid graph is bipartite by parity of `r + c`, and its edge count is at most `2mn`, so adjacency-list reasoning still gives `O(mn)`.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The same four-vertex graph stored two ways. The adjacency list has eight entries, two for each undirected edge, and uses space proportional to V plus E. The adjacency matrix is a four by four grid with eight ones, uses V squared cells, and answers an edge query in one lookup.">
<text class="h" x="20" y="20">Same graph, two stores</text>
<circle class="bx" cx="70" cy="52" r="14"/><text class="mono" x="70" y="57" text-anchor="middle">A</text>
<circle class="bx" cx="32" cy="122" r="14"/><text class="mono" x="32" y="127" text-anchor="middle">B</text>
<circle class="bx" cx="108" cy="122" r="14"/><text class="mono" x="108" y="127" text-anchor="middle">C</text>
<circle class="bx" cx="70" cy="192" r="14"/><text class="mono" x="70" y="197" text-anchor="middle">D</text>
<path class="ln" d="M61,65 L41,109"/>
<path class="ln" d="M79,65 L99,109"/>
<path class="ln" d="M41,135 L61,179"/>
<path class="ln" d="M99,135 L79,179"/>
<text class="s m" x="70" y="224" text-anchor="middle">graph</text>
<text class="h" x="168" y="44">adjacency list</text>
<text class="s mono" x="168" y="70">A: B C</text>
<text class="s mono" x="168" y="92">B: A D</text>
<text class="s mono" x="168" y="114">C: A D</text>
<text class="s mono" x="168" y="136">D: B C</text>
<text class="s m" x="168" y="168">2E entries</text>
<text class="s m" x="168" y="188">space O(V+E)</text>
<text class="s m" x="168" y="208">walk: O(deg v)</text>
<text class="h" x="330" y="44">adjacency matrix</text>
<text class="s mono" x="342" y="68" text-anchor="middle">A</text>
<text class="s mono" x="364" y="68" text-anchor="middle">B</text>
<text class="s mono" x="386" y="68" text-anchor="middle">C</text>
<text class="s mono" x="408" y="68" text-anchor="middle">D</text>
<text class="s mono" x="334" y="92" text-anchor="end">A</text>
<text class="s mono" x="334" y="114" text-anchor="end">B</text>
<text class="s mono" x="334" y="136" text-anchor="end">C</text>
<text class="s mono" x="334" y="158" text-anchor="end">D</text>
<rect class="bx" x="331" y="76" width="22" height="22"/><rect class="bxa" x="353" y="76" width="22" height="22"/><rect class="bxa" x="375" y="76" width="22" height="22"/><rect class="bx" x="397" y="76" width="22" height="22"/>
<rect class="bxa" x="331" y="98" width="22" height="22"/><rect class="bx" x="353" y="98" width="22" height="22"/><rect class="bx" x="375" y="98" width="22" height="22"/><rect class="bxa" x="397" y="98" width="22" height="22"/>
<rect class="bxa" x="331" y="120" width="22" height="22"/><rect class="bx" x="353" y="120" width="22" height="22"/><rect class="bx" x="375" y="120" width="22" height="22"/><rect class="bxa" x="397" y="120" width="22" height="22"/>
<rect class="bx" x="331" y="142" width="22" height="22"/><rect class="bxa" x="353" y="142" width="22" height="22"/><rect class="bxa" x="375" y="142" width="22" height="22"/><rect class="bx" x="397" y="142" width="22" height="22"/>
<text class="s m" x="330" y="188">V² cells, 8 ones</text>
<text class="s m" x="330" y="208">has edge: O(1)</text>
</svg>
<figcaption>The list pays for edges only and walks a vertex's neighbors; the matrix pays V² and answers "is there an edge?" in one lookup.</figcaption>
</figure>

## BFS: the shortest-path traversal

BFS (cp-algorithms "Breadth-first search", Wikipedia "Breadth-first search") keeps a queue and expands the frontier one layer at a time, like a fire spreading. Each pop processes a vertex at distance `d`; each unvisited neighbor is enqueued at `d + 1`. Mark a vertex **when you enqueue it**, never when you dequeue it:

```python
from collections import deque

def bfs(adj, s):
    dist, parent = {s: 0}, {s: None}
    q = deque([s])
    while q:
        v = q.popleft()
        for u in adj[v]:
            if u not in dist:          # mark on enqueue: each vertex enters once
                dist[u], parent[u] = dist[v] + 1, v
                q.append(u)
    return dist, parent
```

**Why the first visit is the shortest path.** BFS pops vertices in non-decreasing distance order, and the queue at any moment holds distances `d` or `d + 1`. Claim: when `u` is discovered from `v`, `dist[u] = delta(u)` (the true shortest distance). Induct on `delta`. A shortest path to `u` ends in some edge `w -> u` with `delta(w) = delta(u) - 1`; by induction `w` was discovered with the correct distance and is popped before any vertex of greater distance, so when its edge to `u` is examined, `u` is either undiscovered (gets `delta(u)`) or already discovered with `<= delta(u)` (it cannot be more: every assigned distance is the length of a real path). Both cases give `dist[u] = delta(u)`.

**Complexity.** Adjacency list: each vertex is enqueued once, each edge examined once (`O(V + E)`; twice for undirected). Adjacency matrix: every pop scans a full row, so `O(V^2)`. This is exactly why the representation matters.

**What BFS gives you for free**
- Shortest path in an unweighted graph, plus the path itself by walking `parent` backwards.
- Connected components (a series of BFS runs without resetting `seen`).
- Level order (process the queue in batches `for _ in range(len(q))`) for "minimum number of moves" problems: word ladder, rotting oranges, open the lock, 01 matrix.
- Multi-source BFS: push all sources with distance 0 (rotting oranges; nearest zero).
- Bipartite checking (below) and shortest cycle in a directed graph (BFS from each vertex).
- 0-1 BFS: weights 0/1 → push 0-weight relaxations to the front of a deque (topic 56).

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="BFS from A on a seven-vertex graph. Layer 0 is A, layer 1 is B and C, layer 2 is D, E and F, layer 3 is G. The queue empties in that order, and the accent path A to B to D to G is one shortest path to G, three edges long.">
<defs><marker id="p54ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">BFS from A: one layer per step</text>
<path class="ln" d="M240,40 L120,120"/><path class="ln" d="M240,40 L360,120"/>
<path class="la" d="M120,120 L50,210"/>
<path class="ln" d="M120,120 L240,210"/>
<path class="ln" d="M360,120 L240,210"/><path class="ln" d="M360,120 L420,210"/>
<path class="la" d="M50,210 L145,310"/>
<path class="ln" d="M240,210 L145,310"/>
<circle class="bxa" cx="240" cy="40" r="17"/><text class="mono" x="240" y="45" text-anchor="middle">A</text>
<circle class="bx" cx="120" cy="120" r="17"/><text class="mono" x="120" y="125" text-anchor="middle">B</text>
<circle class="bx" cx="360" cy="120" r="17"/><text class="mono" x="360" y="125" text-anchor="middle">C</text>
<circle class="bx" cx="50" cy="210" r="17"/><text class="mono" x="50" y="215" text-anchor="middle">D</text>
<circle class="bx" cx="240" cy="210" r="17"/><text class="mono" x="240" y="215" text-anchor="middle">E</text>
<circle class="bx" cx="420" cy="210" r="17"/><text class="mono" x="420" y="215" text-anchor="middle">F</text>
<circle class="bx" cx="145" cy="310" r="17"/><text class="mono" x="145" y="315" text-anchor="middle">G</text>
<text class="s ac" x="266" y="38">0</text><text class="s ac" x="146" y="118">1</text><text class="s ac" x="386" y="118">1</text>
<text class="s ac" x="76" y="208">2</text><text class="s ac" x="266" y="208">2</text><text class="s ac" x="446" y="208">2</text>
<text class="s ac" x="171" y="308">3</text>
<text class="s m" x="20" y="352">queue order (level by level):</text>
<rect class="bxa" x="20" y="364" width="30" height="24"/><text class="s mono" x="35" y="380" text-anchor="middle">A</text>
<rect class="bx" x="54" y="364" width="30" height="24"/><text class="s mono" x="69" y="380" text-anchor="middle">B</text>
<rect class="bx" x="88" y="364" width="30" height="24"/><text class="s mono" x="103" y="380" text-anchor="middle">C</text>
<rect class="bx" x="122" y="364" width="30" height="24"/><text class="s mono" x="137" y="380" text-anchor="middle">D</text>
<rect class="bx" x="156" y="364" width="30" height="24"/><text class="s mono" x="171" y="380" text-anchor="middle">E</text>
<rect class="bx" x="190" y="364" width="30" height="24"/><text class="s mono" x="205" y="380" text-anchor="middle">F</text>
<rect class="bx" x="224" y="364" width="30" height="24"/><text class="s mono" x="239" y="380" text-anchor="middle">G</text>
<text class="s ac" x="272" y="380">← shortest path: A B D G</text>
</svg>
<figcaption>The queue drains in distance order, so a vertex is first reached by a shortest path; the numbers are the distances BFS assigns.</figcaption>
</figure>

## DFS: the structure-revealing traversal

DFS (cp-algorithms "Depth First Search", Wikipedia "Depth-first search") goes as deep as possible, then backtracks. Recursive is the honest version; an explicit stack is the safe version.

```python
def dfs(adj, v, seen):
    seen[v] = True
    for u in adj[v]:
        if not seen[u]:
            dfs(adj, u, seen)
```

`O(V + E)` time, `O(V)` space for the stack in the worst case (a path graph recurses `V` deep).

**Entry/exit times and edge classes.** Give each vertex a `tin` on entry and `tout` on exit (cp-algorithms). `u` is an ancestor of `v` iff `tin[u] < tin[v]` and `tout[v] < tout[u]` (the parenthesis property). Every edge of a directed graph falls into one class:

- **Tree edge**: to an undiscovered vertex. These form the DFS forest.
- **Back edge**: to a vertex still on the stack (gray ancestor). **A back edge is a cycle.**
- **Forward edge**: to a finished descendant (not a tree edge).
- **Cross edge**: to a finished vertex in another subtree.

In an undirected graph only tree and back edges exist (the theorem cp-algorithms proves). That is why undirected cycle detection is just "visited neighbor that is not my parent".

**Applications** (all `O(V + E)`):
- Connected components, flood fill.
- Cycle detection; bipartite check.
- Topological sort = reverse postorder (finish time descending), valid only when the graph is acyclic; a back edge means there is no topological order.
- Bridges, articulation points, SCCs (topics 55-56 territory).
- Maze solving, path existence, backtracking enumeration (the recursion is the same idea as backtracking, topic 57).

**Iterative DFS is subtler than it looks.** A stack of vertices reproduces a valid preorder but visits children in reverse and cannot produce postorder. To reproduce recursive DFS exactly, push iterators (or `(v, index)` pairs) so you can resume a vertex after each child. For components/flood fill, the simple stack is fine.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="DFS from A on a triangle A, B, C with a tail to D. Tree edges are A to B, B to C and C to D; the edge C to A reaches a vertex still on the stack, so it is a back edge and closes the odd cycle A, B, C, A.">
<defs><marker id="p54da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p54db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">DFS from A: the back edge is the cycle</text>
<circle class="bx" cx="100" cy="60" r="17"/><text class="mono" x="100" y="65" text-anchor="middle">A</text>
<circle class="bx" cx="240" cy="60" r="17"/><text class="mono" x="240" y="65" text-anchor="middle">B</text>
<circle class="bx" cx="170" cy="160" r="17"/><text class="mono" x="170" y="165" text-anchor="middle">C</text>
<circle class="bx" cx="330" cy="190" r="17"/><text class="mono" x="330" y="195" text-anchor="middle">D</text>
<path class="la" d="M117,60 H223" marker-end="url(#p54da)"/>
<path class="la" d="M232,76 L183,146" marker-end="url(#p54da)"/>
<path class="la" d="M187,161 L313,185" marker-end="url(#p54da)"/>
<path class="lw dash" d="M158,145 Q112,110 104,78" marker-end="url(#p54db)"/>
<text class="s ac" x="170" y="52" text-anchor="middle">tree</text>
<text class="s ac" x="216" y="118">tree</text>
<text class="s ac" x="250" y="166">tree</text>
<text class="s wa" x="80" y="118" text-anchor="end">back</text>
<text class="s wa" x="20" y="200">C → A reaches a gray vertex</text>
<text class="s wa" x="20" y="220">→ cycle A-B-C-A (length 3, odd)</text>
<text class="s m" x="20" y="258">stack at C:</text>
<rect class="bxa" x="120" y="240" width="30" height="24"/><text class="s mono" x="135" y="256" text-anchor="middle">A</text>
<rect class="bxa" x="154" y="240" width="30" height="24"/><text class="s mono" x="169" y="256" text-anchor="middle">B</text>
<rect class="bxa" x="188" y="240" width="30" height="24"/><text class="s mono" x="203" y="256" text-anchor="middle">C</text>
<text class="s m" x="20" y="296">preorder A B C D</text>
<text class="s m" x="180" y="296">postorder D C B A</text>
<text class="s m" x="20" y="318">reverse postorder = A B C D (topological only if acyclic)</text>
</svg>
<figcaption>Tree edges build the DFS tree; an edge to a vertex still on the stack (gray) is a back edge, and it closes a cycle.</figcaption>
</figure>

## Connected components

The pattern (cp-algorithms "Finding Connected Components"): loop over all vertices; every unvisited vertex starts a new component; one DFS/BFS absorbs the whole component. `O(V + E)`.

```python
comp = [-1] * n
c = 0
for v in range(n):
    if comp[v] == -1:
        comp[v], stack = c, [v]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if comp[y] == -1:
                    comp[y] = c
                    stack.append(y)
        c += 1
```

Union-find is the alternative: union the endpoints of every edge, then count distinct roots (topic 55 compares them). The component count and the edge count are related: a forest has `E = V - C`; the **cyclomatic number** `E - V + C` counts independent cycles.

In a directed graph "reachable" is not symmetric. Weak components ignore direction; strong components (SCC) need Kosaraju or Tarjan (topic 55).

## Number of islands and flood fill

LeetCode 200 (Number of Islands) is the canonical version: a grid of `'1'` (land) and `'0'` (water); count connected groups of land, 4-neighborhood. It is exactly "count connected components of an implicit grid graph". LeetCode 733 (Flood Fill) is the same walk with colors.

```python
def num_islands(grid):
    m, n, count = len(grid), len(grid[0]), 0
    def sink(r, c):
        if 0 <= r < m and 0 <= c < n and grid[r][c] == "1":
            grid[r][c] = "0"                    # mark by mutating
            for dr, dc in ((1,0), (-1,0), (0,1), (0,-1)):
                sink(r + dr, c + dc)
    for r in range(m):
        for c in range(n):
            if grid[r][c] == "1":
                count += 1
                sink(r, c)
    return count
```

**Complexity.** `O(mn)` time: every cell is entered at most once after marking. Space is `O(mn)` worst case for the visited set or the queue, and `O(mn)` for the recursion stack (a snake-shaped island). Python's default recursion limit is 1000 (`sys.getrecursionlimit()`), so a 1000+ cell island raises `RecursionError`: use an explicit stack/queue, or `sys.setrecursionlimit` knowing the C stack risk.

**Variants, same skeleton**
- Max Area of Island: return the size instead of counting.
- Island Perimeter: per land cell count sides touching water or the border.
- Surrounded Regions / Closed Islands: flood from the border first; untouched land is enclosed.
- Shortest Bridge: flood-fill one island, then multi-source BFS to the other.
- Number of Distinct Islands: normalize each shape by its offset from the first cell and put it in a set.
- Flood Fill (paint): early-return when the old color equals the new color, or the recursion never stops.
- Union-find variant: union adjacent land, count distinct roots; `O(mn a(mn))`, no recursion limit.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A four by five grid with land in four separate groups: three cells top left, two cells top right, one cell in the middle, two cells bottom right. Flood filling each unvisited land cell gives count four and maximum area three.">
<text class="h" x="20" y="20">Count components on a grid</text>
<rect class="bxa" x="90" y="40" width="54" height="40"/><rect class="bxa" x="144" y="40" width="54" height="40"/>
<rect class="bxo" x="306" y="40" width="54" height="40"/>
<rect class="bxa" x="90" y="80" width="54" height="40"/>
<rect class="bxo" x="306" y="80" width="54" height="40"/>
<rect class="bxw" x="198" y="120" width="54" height="40"/>
<rect class="bxo" x="252" y="160" width="54" height="40"/><rect class="bxo" x="306" y="160" width="54" height="40"/>
<text class="s mono" x="117" y="65" text-anchor="middle">1</text><text class="s mono" x="171" y="65" text-anchor="middle">1</text>
<text class="s mono" x="117" y="105" text-anchor="middle">1</text>
<text class="s mono" x="333" y="65" text-anchor="middle">2</text><text class="s mono" x="333" y="105" text-anchor="middle">2</text>
<text class="s mono" x="225" y="145" text-anchor="middle">3</text>
<text class="s mono" x="279" y="185" text-anchor="middle">4</text><text class="s mono" x="333" y="185" text-anchor="middle">4</text>
<text class="s m" x="90" y="30">col 0</text><text class="s m" x="360" y="24">4 rows, 5 cols</text>
<text class="ok" x="90" y="228">count = 4 islands</text>
<text class="ok" x="90" y="248">max area = 3 (island 1)</text>
<text class="m" x="90" y="268">each land cell floods once: O(m·n)</text>
</svg>
<figcaption>Each unvisited land cell starts one flood fill; sinking it as you go means no cell is processed twice.</figcaption>
</figure>

## Bipartite checking

A graph is **bipartite** if `V` splits into two independent sets `U` and `V`, i.e. every edge crosses the cut. Equivalent: it is **2-colorable**, and equivalent: it has **no odd cycle** (Wikipedia "Bipartite graph", cp-algorithms "Bipartite check").

```python
def is_bipartite(adj):
    color = {}
    for s in adj:                       # every component
        if s in color:
            continue
        color[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            for u in adj[v]:
                if u not in color:
                    color[u] = color[v] ^ 1
                    q.append(u)
                elif color[u] == color[v]:
                    return False        # odd cycle
    return True
```

`O(V + E)` with a list, `O(V^2)` with a matrix. If the check fails, the conflicting edge plus the BFS-tree paths to the lowest common ancestor forms an odd cycle; the parity argument: same-colored endpoints means the tree path between them has even length, plus the edge gives odd.

Facts worth knowing: every tree is bipartite; a grid is bipartite (checkerboard `(r + c) % 2`); a self-loop or a triangle makes the graph non-bipartite; a bipartite graph's adjacency matrix has the block form `[[0, B], [B^T, 0]]`. Applications: job/worker matching (Hopcroft-Karp), scheduling conflicts, "can you split these items into two groups with no conflict".

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: a four-cycle colored with two colors, which works. Right: a triangle where the third vertex touches both colors, so the closing edge is a conflict. A graph is bipartite exactly when it has no odd cycle.">
<text class="h" x="20" y="20">2-coloring decides it</text>
<path class="ln" d="M80,50 H190"/><path class="ln" d="M190,50 V150"/><path class="ln" d="M190,150 H80"/><path class="ln" d="M80,150 V50"/>
<circle class="bxa" cx="80" cy="50" r="16"/><text class="mono" x="80" y="55" text-anchor="middle">A</text>
<circle class="bxo" cx="190" cy="50" r="16"/><text class="mono" x="190" y="55" text-anchor="middle">B</text>
<circle class="bxa" cx="190" cy="150" r="16"/><text class="mono" x="190" y="155" text-anchor="middle">C</text>
<circle class="bxo" cx="80" cy="150" r="16"/><text class="mono" x="80" y="155" text-anchor="middle">D</text>
<text class="s ok" x="135" y="196" text-anchor="middle">even cycle: OK</text>
<path class="ln" d="M340,50 H440"/><path class="ln" d="M440,50 L390,150"/><path class="lw dash" d="M390,150 L340,50"/>
<circle class="bxa" cx="340" cy="50" r="16"/><text class="mono" x="340" y="55" text-anchor="middle">P</text>
<circle class="bxo" cx="440" cy="50" r="16"/><text class="mono" x="440" y="55" text-anchor="middle">Q</text>
<circle class="bxa" cx="390" cy="150" r="16"/><text class="mono" x="390" y="155" text-anchor="middle">R</text>
<text class="s wa" x="390" y="196" text-anchor="middle">odd cycle: conflict P-R</text>
<text class="m" x="20" y="232">bipartite ⇔ 2-colorable ⇔ no odd cycle</text>
</svg>
<figcaption>Even cycles can alternate two colors; in an odd cycle the last edge joins two vertices of the same color.</figcaption>
</figure>

## Cycle detection

**Undirected graph, DFS with parent.** Skip the edge back to the parent; any other visited neighbor means a cycle (cp-algorithms "Finding a cycle").

```python
def has_cycle(adj, v, parent, seen):
    seen[v] = True
    for u in adj[v]:
        if u == parent:
            continue
        if seen[u] or has_cycle(adj, u, v, seen):
            return True
    return False
```

Pitfall: with **parallel edges** (two edges A-B) or a self-loop, "skip the parent vertex" hides the second edge and misses the cycle. Track the parent edge id instead, or handle parallel edges when building the graph.

**Undirected graph, union-find.** For each edge `(u, v)`: if `find(u) == find(v)` the endpoints are already connected, so this edge closes a cycle; otherwise union. `O(E a(V))`, streaming-friendly, and the cycle-count version of Kruskal. Equivalently, an undirected graph has a cycle iff `E > V - C`.

**Undirected graph, degree peeling.** Repeatedly remove vertices of degree 0 or 1 with a queue. What remains (the 2-core) contains all cycles. This is Kahn's algorithm on degree.

**Directed graph, three colors.** `0` = white (unseen), `1` = gray (on the stack), `2` = black (finished). An edge to a gray vertex is a back edge and closes a cycle; an edge to black is fine (cross edge, not a cycle).

```python
def dfs(v):
    color[v] = 1
    for u in adj[v]:
        if color[u] == 1: return True          # back edge -> cycle
        if color[u] == 0 and dfs(u): return True
    color[v] = 2
    return False
```

**Directed graph, Kahn's algorithm.** Compute in-degrees, push in-degree 0 vertices, pop and decrement neighbors. If the popped count is less than `V`, the rest lie on or feed into cycles. `O(V + E)`, and it doubles as topological sort. This is "Course Schedule" (LeetCode 207).

Pitfall: in a directed graph, `visited[u] == True` is **not** a cycle. `A -> B`, `A -> C`, `B -> D`, `C -> D` makes D visited twice with no cycle. Only "on the current stack" counts.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two directed graphs. Left: A to B, B to C, C to A, where C points back at a gray vertex on the stack, so there is a cycle. Right: A to B, A to C, B to D, C to D, where the second visit to D is a cross edge to a black vertex, so there is no cycle.">
<text class="h" x="20" y="20">Directed: gray means on the stack</text>
<circle class="bx" cx="60" cy="60" r="16"/><text class="mono" x="60" y="65" text-anchor="middle">A</text>
<circle class="bx" cx="160" cy="60" r="16"/><text class="mono" x="160" y="65" text-anchor="middle">B</text>
<circle class="bx" cx="110" cy="140" r="16"/><text class="mono" x="110" y="145" text-anchor="middle">C</text>
<path class="ln" d="M76,60 H144"/><path class="ln" d="M155,76 L118,126"/>
<path class="lw dash" d="M100,126 Q70,100 64,76"/>
<text class="s wa" x="110" y="176" text-anchor="middle">cycle: A-B-C-A</text>
<circle class="bx" cx="300" cy="60" r="16"/><text class="mono" x="300" y="65" text-anchor="middle">A</text>
<circle class="bx" cx="380" cy="40" r="16"/><text class="mono" x="380" y="45" text-anchor="middle">B</text>
<circle class="bx" cx="380" cy="120" r="16"/><text class="mono" x="380" y="125" text-anchor="middle">C</text>
<circle class="bx" cx="450" cy="80" r="16"/><text class="mono" x="450" y="85" text-anchor="middle">D</text>
<path class="ln" d="M313,52 L367,44"/><path class="ln" d="M313,68 L367,112"/>
<path class="ln" d="M396,46 L438,72"/><path class="ln" d="M396,114 L438,88"/>
<text class="s ok" x="380" y="160" text-anchor="middle">D seen twice, no cycle</text>
<text class="s m" x="20" y="208">undirected: visited ≠ parent → cycle</text>
<text class="s m" x="20" y="228">directed: only a gray target → cycle</text>
</svg>
<figcaption>The color of the target, not the fact that it was seen, decides: gray (on the stack) is a cycle, black (finished) is a cross edge.</figcaption>
</figure>

## The complexity sheet

| Task | Adjacency list | Adjacency matrix | Space |
|---|---|---|---|
| BFS / DFS full traversal | `O(V + E)` | `O(V^2)` | `O(V)` |
| Shortest unweighted path | `O(V + E)` | `O(V^2)` | `O(V)` |
| Connected components | `O(V + E)` | `O(V^2)` | `O(V)` |
| Bipartite check | `O(V + E)` | `O(V^2)` | `O(V)` |
| Cycle detection (DFS) | `O(V + E)` | `O(V^2)` | `O(V)` |
| Cycle detection (union-find) | `O(E a(V))` | — | `O(V)` |
| Islands on an `m x n` grid | `O(mn)` | — | `O(mn)` worst case |

## Recognition cues

- "shortest path", "fewest moves", "minimum steps", unweighted → **BFS**.
- "connected", "island", "region", "reachable", "groups" → **DFS/BFS components**.
- "two teams", "no conflict", "can you split" → **bipartite**.
- "prerequisites", "build order", "dependency" → **topological sort** (DFS postorder or Kahn).
- "can you finish all courses?" → **cycle in a directed graph**.
- Grid input → **implicit graph**; do not build an adjacency list, use the four offsets.
- "all paths", "generate combinations" → DFS/backtracking (topic 57).

## Interview checklist

1. Ask directed or undirected, weighted or not, connected or not, cyclic or not, `V` and `E` bounds.
2. Choose the representation out loud: list for sparse traversal, matrix for dense or `O(1)` edge queries, implicit for grids.
3. Write the traversal loop with marking on enqueue/push, and handle every component (outer loop).
4. State the complexity in terms of both `V` and `E`, then simplify for sparse input.
5. Test: empty graph, one vertex, self-loop, parallel edges, disconnected graph, a long path (recursion depth).

## Related

- Topic 55 (Ordering & connectivity): topological sort, SCCs, DSU.
- Topic 56 (Shortest paths): Dijkstra, Bellman-Ford, 0-1 BFS.
- Topic 38 (Recursion): the call stack that DFS uses.
- LeetCode practice: 200 (islands), 733 (flood fill), 695 (max area), 785 (bipartite), 207/210 (course schedule), 133 (clone graph), 417 (Pacific Atlantic).
