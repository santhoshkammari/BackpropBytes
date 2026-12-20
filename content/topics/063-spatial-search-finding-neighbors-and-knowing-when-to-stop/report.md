# 063 — Spatial Search — Finding Neighbors, and Knowing When to Stop

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Docs and papers → measure on real data → notes → report

## What we are looking at

Spatial search answers one question: given a cloud of points, which ones are close to this one? The naive answer costs one distance per stored point per query — a million points means a million distance computations for a single lookup. A spatial tree (kd-tree, ball tree) indexes the cloud so most of it can be skipped: it cuts space into cells, keeps a cheap summary of each cell, and opens a cell only when the summary says something inside could still be closer than the best answer so far. That same test is also the stopping rule: stop opening cells when their nearest possible point cannot beat the current answer. The catch is dimensionality — as dimensions grow the test gets weaker, until the tree checks everything and is slower than brute force. This note covers the two trees, the exact pruning rules, the `eps` knob that trades exactness for speed, and measured numbers for where each stops paying off.

## How it works inside

### Build: split, don't sort

A kd-tree is a binary tree over the points. Each internal node picks one axis and a split value, sends points with a smaller coordinate to the left child and the rest to the right, and stores its own point. Recursion stops at a leaf holding a bucket of points (SciPy's `cKDTree` default `leafsize=16`, scikit-learn's `leaf_size=40`). If the split is the median, the tree is balanced: depth is about log2 n. Wikipedia states the median rule plainly: "Points are inserted by selecting the median of the points being put into the subtree, with respect to their coordinates in the axis being used to create the splitting plane. ... This method leads to a balanced k-d tree."

SciPy does not use a plain median. It uses the sliding midpoint rule: cut at the midpoint of the cell along the chosen axis, and if that leaves one side empty, slide the cut to the nearest point. The docs explain why: "During construction, the axis and splitting point are chosen by the "sliding midpoint" rule, which ensures that the cells do not all become long and thin."

Cost: Friedman, Bentley and Finkel measured that "The computation required to organize the file is proportional to kN log N." for N records of k keys. You pay that build once and then query many times.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="Left: a square holding six points A to F, cut first by the vertical line x = 100, then each half cut by the horizontal line y = 120. Right: the matching binary tree. The root asks x less than 100, each child asks y less than 120, and the four leaves hold A B, C D, E and F.">
<defs><marker id="s63a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Cut the square, then cut each half</text>
<rect class="bx" x="20" y="40" width="160" height="160"/>
<path class="la" d="M100,40 V200"/>
<path class="ln dash" d="M20,120 H100"/>
<path class="ln dash" d="M100,120 H180"/>
<circle class="fa" cx="44" cy="78" r="4"/>
<text class="s" x="51" y="72">A</text>
<circle class="fa" cx="76" cy="102" r="4"/>
<text class="s" x="83" y="96">B</text>
<circle class="fa" cx="56" cy="162" r="4"/>
<text class="s" x="63" y="156">C</text>
<circle class="fa" cx="88" cy="184" r="4"/>
<text class="s" x="95" y="178">D</text>
<circle class="fa" cx="132" cy="74" r="4"/>
<text class="s" x="139" y="68">E</text>
<circle class="fa" cx="150" cy="164" r="4"/>
<text class="s" x="157" y="158">F</text>
<text class="s m" x="24" y="140">y = 120</text>
<text class="s m" x="100" y="216" text-anchor="middle">x = 100</text>
<rect class="bxa" x="300" y="36" width="110" height="30" rx="5"/>
<text x="355" y="55" text-anchor="middle">x &lt; 100 ?</text>
<rect class="bx" x="225" y="104" width="110" height="30" rx="5"/>
<text x="280" y="123" text-anchor="middle">y &lt; 120 ?</text>
<rect class="bx" x="385" y="104" width="110" height="30" rx="5"/>
<text x="440" y="123" text-anchor="middle">y &lt; 120 ?</text>
<path class="ln" d="M330,66 L295,102" marker-end="url(#s63a)"/>
<path class="ln" d="M380,66 L425,102" marker-end="url(#s63a)"/>
<text class="s m" x="296" y="88" text-anchor="end">yes</text>
<text class="s m" x="414" y="88">no</text>
<path class="ln" d="M255,134 L240,170" marker-end="url(#s63a)"/>
<path class="ln" d="M305,134 L290,170" marker-end="url(#s63a)"/>
<path class="ln" d="M415,134 L400,170" marker-end="url(#s63a)"/>
<path class="ln" d="M465,134 L448,170" marker-end="url(#s63a)"/>
<rect class="bxo" x="200" y="172" width="60" height="28" rx="5"/>
<text class="s" x="230" y="191" text-anchor="middle">A B</text>
<rect class="bxo" x="270" y="172" width="60" height="28" rx="5"/>
<text class="s" x="300" y="191" text-anchor="middle">C D</text>
<rect class="bxo" x="370" y="172" width="44" height="28" rx="5"/>
<text class="s" x="392" y="191" text-anchor="middle">E</text>
<rect class="bxo" x="434" y="172" width="44" height="28" rx="5"/>
<text class="s" x="456" y="191" text-anchor="middle">F</text>
<text class="s m" x="355" y="232" text-anchor="middle">each node: one point, one axis, one split value</text>
</svg>
<figcaption>Splitting space at the median builds a balanced tree; a query only has to open the cells its search ball actually touches.</figcaption>
</figure>

### Query: descend, then unwind

To find the nearest point:

1. Walk down from the root, following the side of each split that the query lies on, until a leaf.
2. Scan the leaf, keeping the best distance so far (for k neighbors, a heap of the k best and a bound equal to the k-th distance).
3. Unwind. At each ancestor, the sibling subtree is entirely on the far side of the split plane, so every point in it is at least `|q[axis] - split|` away. If that lower bound is already ≥ the best distance, skip the sibling. Otherwise search it.
4. The bound only shrinks, so a good early candidate prunes more — which is why the near child is searched first.

That is the whole "knowing when to stop": a subtree is dropped the moment its closest possible point cannot beat what you already have. In low dimensions most subtrees fail that test and the expected work is O(log n) per query; the worst case is O(n) when the bound never prunes. Friedman et al. put it as "The expected number of records examined in each search is independent of the file size" and "The expected computation to perform each search is proportional to log N."

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A cell split at x = 140. The query q sits at x = 84 with radius r = 41.2, the distance to the best point p found so far. Every point in the right half is at least 56 away from q, more than r, so the whole right half is skipped.">
<text class="h" x="20" y="22">The bound that stops the search</text>
<rect class="bx" x="20" y="36" width="120" height="180"/>
<rect class="bxw" x="140" y="36" width="80" height="180"/>
<path class="ln" d="M140,36 V216"/>
<circle class="la dash" cx="84" cy="126" r="41.2"/>
<circle class="fw" cx="84" cy="126" r="4.5"/>
<text class="s" x="84" y="114" text-anchor="middle">q</text>
<circle class="fa" cx="52" cy="100" r="4"/>
<text class="s" x="44" y="94" text-anchor="end">p</text>
<path class="la" d="M84,126 L52,100"/>
<text class="s ac" x="70" y="120">r</text>
<circle class="fm" cx="60" cy="170" r="3.5"/>
<circle class="fm" cx="118" cy="72" r="3.5"/>
<circle class="fm" cx="100" cy="192" r="3.5"/>
<circle class="fm" cx="170" cy="80" r="3.5"/>
<circle class="fm" cx="196" cy="140" r="3.5"/>
<circle class="fm" cx="166" cy="186" r="3.5"/>
<circle class="fm" cx="208" cy="200" r="3.5"/>
<text class="s wa" x="180" y="66" text-anchor="middle">skipped</text>
<text class="s" x="250" y="66">q: query point</text>
<text class="s" x="250" y="88">p: best point so far</text>
<text class="s ac" x="250" y="110">r = dist(q, p) = 41.2</text>
<text class="s" x="250" y="132">split line at x = 140</text>
<text class="s" x="250" y="154">|q − split| = 56</text>
<text class="s wa" x="250" y="176">56 &gt; 41.2 → skip the half</text>
<text class="s m" x="250" y="204">no point there can beat p</text>
</svg>
<figcaption>The distance from the query to the split plane is a lower bound on everything beyond it; once the best answer is closer than that, the whole half is dropped.</figcaption>
</figure>

### The ball tree: bound the subtree, not the space

A ball tree partitions the points into nested balls instead of axis-aligned cells. Every node is a centre c and a radius r that contains its points; children are balls inside the parent ball. A query measures one distance D = dist(q, c) and the triangle inequality gives a bound for every point x in the ball: D − r ≤ dist(q, x) ≤ D + r. If D − r is already ≥ the best distance, the whole ball is skipped. Wikipedia's pseudocode is exactly that line: `if distance(t, B.pivot) - B.radius ≥ distance(t, Q.first) then return Q unchanged`.

The ball tree costs more to build, but the bound adapts to the shape of the data and works for any metric that obeys the triangle inequality. scikit-learn: "This makes tree construction more costly than that of the KD tree, but results in a data structure which can be very efficient on highly structured data, even in very high dimensions." The price is that the bound needs one distance to the centre per node, so a shallow kd-tree often wins in low dimensions.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A ball tree node: a big ball with centre c and radius 85 containing two child balls. The query q is 232 from c, so every point in the big ball is at least 232 minus 85, that is 147, away. The best point found so far is 39 away, so the whole ball is skipped.">
<text class="h" x="20" y="22">One distance bounds a whole ball</text>
<circle class="bxa" cx="300" cy="120" r="85"/>
<circle class="bx" cx="270" cy="95" r="40"/>
<circle class="bx" cx="330" cy="150" r="40"/>
<circle class="fm" cx="262" cy="88" r="3.5"/>
<circle class="fm" cx="284" cy="108" r="3.5"/>
<circle class="fm" cx="320" cy="142" r="3.5"/>
<circle class="fm" cx="340" cy="162" r="3.5"/>
<circle class="fm" cx="258" cy="104" r="3.5"/>
<circle class="fm" cx="312" cy="158" r="3.5"/>
<circle class="fa" cx="300" cy="120" r="4"/>
<text class="s" x="292" y="112" text-anchor="end">c</text>
<path class="ln" d="M300,120 H385"/>
<text class="s" x="345" y="112" text-anchor="middle">r = 85</text>
<circle class="fw" cx="70" cy="150" r="5"/>
<text class="s" x="62" y="142" text-anchor="end">q</text>
<path class="ln" d="M76,149 L294,125"/>
<text class="s" x="170" y="168" text-anchor="middle">D = dist(q, c) = 232</text>
<circle class="la dash" cx="70" cy="150" r="39"/>
<circle class="fa" cx="70" cy="111" r="4"/>
<text class="s" x="78" y="107">p</text>
<path class="ln" d="M70,240 H430"/>
<path class="la" d="M70,234 V246"/>
<path class="lw" d="M217,234 V246"/>
<text class="s ac" x="109" y="228" text-anchor="middle">best = 39</text>
<text class="s wa" x="217" y="228" text-anchor="middle">D − r = 147</text>
<text class="s m" x="70" y="258" text-anchor="middle">0</text>
<text class="s m" x="400" y="258" text-anchor="middle">distance from q</text>
<text class="s wa" x="240" y="274" text-anchor="middle">39 &lt; 147 → skip the whole ball</text>
</svg>
<figcaption>The triangle inequality turns one distance to a ball's centre into a lower bound for every point inside it; a far ball is discarded in one step.</figcaption>
</figure>

### Range queries and pairs

Nearest-neighbor is one shape of query; the same tree answers the others:

- `query_ball_point(x, r)` returns every point within r of x. For a 2-D x it returns an object array of index lists (one list per query point), not a rectangular array.
- `query_pairs(r)` returns all pairs i < j of points in one tree within r; `query_ball_tree(other, r)` does the same between two trees.
- `count_neighbors(other, r)` counts the pairs without materializing them. For one tree against itself it counts ordered pairs including a point with itself, so `count = 2 * pairs + n`.

The cost of a range query is the traversal plus the output: if a radius holds a large fraction of the data, no index can help, because you must still list the points. Wikipedia gives the balanced kd-tree bound "O(n^(1−1/k) + m) time, where m is the number of the reported points, and k the dimension".

### When the tree stops winning

The pruning test compares the query ball with the cell. In high dimensions the ball around q grows until it overlaps everything: all points sit at almost the same distance, so no cell is clearly farther than the best point. This is the curse of dimensionality, and Beyer, Goldstein, Ramakrishnan and Shaft proved it is not an artifact: under broad conditions the nearest-neighbor distance converges to the farthest-neighbor distance as dimension grows, so "nearest" stops being meaningful.

Measured on this box (1000 uniform points, 100 queries, instrumented kd-tree counting the points it actually evaluates):

| dimension | 2 | 3 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| points checked | 1.5% | 2.7% | 8.1% | 77.9% | 100% | 100% |

At d = 20 every point is checked, and the tree still pays for traversal. Timings with `cKDTree` against a brute-force `cdist` (n = 10,000, 500 queries, k = 1) show the same crossover: 42.7× faster at d = 2, 24.0× at d = 5, 3.4× at d = 10, then 0.4× at d = 20, 0.5× at d = 50 and 0.7× at d = 100. SciPy's own warning matches: "For large dimensions (20 is already large) do not expect this to run significantly faster than brute force. High-dimensional nearest-neighbor queries are a substantial open problem in computer science."

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Bars of the share of the 1000 points the kd-tree checks per query, by dimension: 1.5 percent at 2 dimensions, 2.7 at 3, 8.1 at 5, 77.9 at 10, 100 at 20 and 100 at 50. From 20 dimensions the tree checks every point, so it is brute force with extra overhead.">
<text class="h" x="20" y="22">Pruning dies as dimensions grow</text>
<path class="ln" d="M60,220 H460"/>
<path class="ln dash" d="M60,70 H460"/>
<text class="s m" x="62" y="64">every point checked</text>
<text class="s m" x="52" y="224" text-anchor="end">0%</text>
<text class="s m" x="52" y="148" text-anchor="end">50%</text>
<text class="s m" x="52" y="74" text-anchor="end">100%</text>
<path class="gr" d="M56,145 H60"/>
<path class="gr" d="M56,70 H60"/>
<rect class="bxa" x="80" y="217.75" width="40" height="2.25"/>
<rect class="bxa" x="145" y="215.95" width="40" height="4.05"/>
<rect class="bxa" x="210" y="207.85" width="40" height="12.15"/>
<rect class="bxw" x="275" y="103.15" width="40" height="116.85"/>
<rect class="bxw" x="340" y="70" width="40" height="150"/>
<rect class="bxw" x="405" y="70" width="40" height="150"/>
<text class="s" x="100" y="210" text-anchor="middle">1.5%</text>
<text class="s" x="165" y="208" text-anchor="middle">2.7%</text>
<text class="s" x="230" y="200" text-anchor="middle">8.1%</text>
<text class="s" x="295" y="95" text-anchor="middle">78%</text>
<text class="s" x="360" y="62" text-anchor="middle">100%</text>
<text class="s" x="425" y="62" text-anchor="middle">100%</text>
<text class="s m" x="100" y="238" text-anchor="middle">2</text>
<text class="s m" x="165" y="238" text-anchor="middle">3</text>
<text class="s m" x="230" y="238" text-anchor="middle">5</text>
<text class="s m" x="295" y="238" text-anchor="middle">10</text>
<text class="s m" x="360" y="238" text-anchor="middle">20</text>
<text class="s m" x="425" y="238" text-anchor="middle">50</text>
<text class="s m" x="260" y="256" text-anchor="middle">dimension d</text>
<text class="s m" x="20" y="272">n = 1000 uniform points, 100 queries, points visited counted</text>
</svg>
<figcaption>Past ten dimensions the query ball overlaps nearly every cell, so the tree examines almost every point; at twenty it examines all of them.</figcaption>
</figure>

High dimensions are not hopeless, they just need a different structure. HNSW (Malkov and Yashunin) drops the tree and builds a hierarchical navigable graph, searching greedily layer by layer; it is approximate, but its cost grows far more slowly with dimension. For exact work, brute force in chunks (or a KD-tree restricted to the few dimensions that matter) is often the honest choice. Leaf size is the other knob: in d = 20 on this box, `leafsize=4` took 139 ms per query batch, 16 took 54 ms, 64 took 29 ms and 256 took 24 ms, because fewer internal nodes means less traversal and more cache-friendly scans. In d = 2 the same sweep is flat (0.19–0.30 ms), so tune it only where the tree is struggling.

### eps: stop earlier on purpose

`eps` loosens the pruning bound. For `query` the docs promise: "Return approximate nearest neighbors; the kth returned value is guaranteed to be no further than (1+eps) times the distance to the real kth nearest neighbor."

For `query_ball_point` and `query_pairs` the docs are more specific: "Branches of the tree are not explored if their nearest points are further than r / (1 + eps), and branches are added in bulk if their furthest points are nearer than r * (1 + eps)." So the result is a superset-and-subset sandwich: everything within r/(1+eps) is certainly returned, nothing beyond r(1+eps) is returned, and points in between may go either way. Measured at r = 0.05 with eps = 1: 21 points exactly inside r, 25 returned; 11 returned points lay outside r (max 0.0773 ≤ 0.1), and 7 points inside r were missed. `query_pairs` at the same radius exploded from 33,808 exact pairs to 108,559 approximate ones.

For nearest-neighbor queries the speedup is real: d = 20, eps = 0 took 54.4 ms, eps = 0.5 took 24.4 ms, eps = 1.0 took 9.5 ms, eps = 2.0 took 2.8 ms. Same nearest neighbor in 99.8% of queries at eps = 0.5, 95.4% at eps = 1.0 (worst distance ratio 1.185), 70.4% at eps = 2.0 (worst 1.309). The guarantee (1+eps) is respected with room to spare.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Three rings around q for eps = 1 and r = 40: inside 20 every point is certainly returned, outside 80 no point is returned, and between them the answer is uncertain. Points in the outer ring may be added and points in the middle ring may be missed.">
<text class="h" x="20" y="22">eps trades exactness for speed</text>
<circle class="ln dash" cx="110" cy="140" r="80"/>
<circle class="la dash" cx="110" cy="140" r="40"/>
<circle class="lo" cx="110" cy="140" r="20"/>
<circle class="fw" cx="110" cy="140" r="4.5"/>
<text class="s" x="110" y="156" text-anchor="middle">q</text>
<circle class="fa" cx="105" cy="132" r="3.5"/>
<circle class="fa" cx="118" cy="146" r="3.5"/>
<circle class="fa" cx="100" cy="148" r="3.5"/>
<circle class="fa" cx="120" cy="134" r="3.5"/>
<circle class="fa" cx="135" cy="155" r="3.5"/>
<circle class="fa" cx="90" cy="160" r="3.5"/>
<circle class="fm" cx="160" cy="90" r="3.5"/>
<circle class="fm" cx="70" cy="100" r="3.5"/>
<circle class="fm" cx="150" cy="190" r="3.5"/>
<circle class="fm" cx="60" cy="180" r="3.5"/>
<circle class="fm" cx="210" cy="70" r="3.5"/>
<circle class="fm" cx="30" cy="230" r="3.5"/>
<text class="s ac" x="110" y="92" text-anchor="middle">r = 40</text>
<text class="s mono" x="250" y="48">eps = 1, r = 40</text>
<rect class="bxo" x="250" y="64" width="10" height="10"/>
<text class="s" x="266" y="73">in: d ≤ r/(1+eps) = 20</text>
<rect class="bxa" x="250" y="90" width="10" height="10"/>
<text class="s" x="266" y="99">maybe: in between</text>
<rect class="bx" x="250" y="116" width="10" height="10"/>
<text class="s" x="266" y="125">out: d &gt; r(1+eps) = 80</text>
<text class="s m" x="250" y="160">measured at r = 0.05, eps = 1:</text>
<text class="s m" x="250" y="180">21 exact, 25 returned,</text>
<text class="s m" x="250" y="200">max returned 0.0773</text>
</svg>
<figcaption>With eps the search stops at an inflated radius: the inner disc is guaranteed, the outer ring is discarded, and only the shell in between is uncertain.</figcaption>
</figure>

## Deep reads

### Source 1: SciPy `cKDTree`
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html

- "kd-tree for quick nearest-neighbor lookup. This class provides an index into a set of k-dimensional points which can be used to rapidly look up the nearest neighbors of any point."
- "Each node specifies an axis and splits the set of points based on whether their coordinate along that axis is greater than or less than a particular value. During construction, the axis and splitting point are chosen by the "sliding midpoint" rule, which ensures that the cells do not all become long and thin."
- "The tree can be queried for the r closest neighbors of any given point (optionally returning only those within some maximum distance of the point). It can also be queried, with a substantial gain in efficiency, for the r approximate closest neighbors."
- "For large dimensions (20 is already large) do not expect this to run significantly faster than brute force. High-dimensional nearest-neighbor queries are a substantial open problem in computer science."
- Signature: `cKDTree(data, leafsize=16, compact_nodes=True, copy_data=False, balanced_tree=True, boxsize=None)`. `copy_data=False` means the tree can point into your array's memory.
- [checked]

### Source 2: SciPy `KDTree.query`
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.KDTree.query.html

- `query(x, k=1, eps=0.0, p=2.0, distance_upper_bound=inf, workers=1)`
- `eps`: "Return approximate nearest neighbors; the kth returned value is guaranteed to be no further than (1+eps) times the distance to the real kth nearest neighbor."
- `p`: "Which Minkowski p-norm to use. 1 is the sum-of-absolute-values distance ("Manhattan" distance). 2 is the usual Euclidean distance. infinity is the maximum-coordinate-difference distance."
- `k` can be a list of ranks, e.g. `k=[1, 3]` returns the 1st and 3rd nearest.
- [checked]

### Source 3: SciPy `query_ball_point` and `query_pairs`
**URLs:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_ball_point.html · https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_pairs.html

- "Find all points within distance r of point(s) x."
- `query_pairs`: "Find all pairs of points in self whose distance is at most r."
- `eps` (both): "Approximate search. Branches of the tree are not explored if their nearest points are further than r / (1 + eps), and branches are added in bulk if their furthest points are nearer than r * (1 + eps)."
- `output_type='set'` by default, `'ndarray'` for a matrix of pairs.
- [checked]

### Source 4: scikit-learn Nearest Neighbors guide
**URL:** https://scikit-learn.org/stable/modules/neighbors.html

- "Once constructed, the nearest neighbor of a query point can be determined with only O[log(N)] distance computations. Though the KD tree approach is very fast for low-dimensional (D < 20) neighbors searches, it becomes inefficient as D grows very large: this is one manifestation of the so-called "curse of dimensionality"."
- "A ball tree recursively divides the data into nodes defined by a centroid C and radius r, such that each point in the node lies within the hyper-sphere defined by r and C. The number of candidate points for a neighbor search is reduced through use of the triangle inequality..."
- "This makes tree construction more costly than that of the KD tree, but results in a data structure which can be very efficient on highly structured data, even in very high dimensions."
- [checked]

### Source 5: scikit-learn `KDTree` / `BallTree` API
**URLs:** https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KDTree.html · https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.BallTree.html

- Both take `leaf_size=40` by default (SciPy's `leafsize` is 16), and both return distances plus indices from `query`.
- `KDTree.valid_metrics` is the p-norm family: chebyshev, cityblock, euclidean, infinity, l1, l2, manhattan, minkowski, p.
- `BallTree.valid_metrics` is much wider: braycurtis, canberra, chebyshev, cityblock, dice, euclidean, hamming, haversine, infinity, jaccard, l1, l2, mahalanobis, manhattan, minkowski, p, pyfunc, rogerstanimoto, russellrao, seuclidean, sokalmichener, sokalsneath.
- In scikit-learn 1.8.0 there is no `cosine` in that list; `BallTree(P, metric="cosine")` raises "Unrecognized metric 'cosine'" (measured). Normalize the rows and use Euclidean instead.
- [checked]

### Source 6: Wikipedia, k-d tree
**URL:** https://en.wikipedia.org/wiki/K-d_tree

- "Points are inserted by selecting the median of the points being put into the subtree, with respect to their coordinates in the axis being used to create the splitting plane. (Note the assumption that we feed the entire set of n points into the algorithm up-front.) This method leads to a balanced k-d tree, in which each leaf node is approximately the same..."
- "Querying an axis-parallel range in a balanced k-d tree takes O(n^(1−1/k) + m) time, where m is the number of the reported points, and k the dimension of the k-d tree."
- "Finding 1 nearest neighbour in a balanced k-d tree with randomly distributed points takes O(log n) time on average."
- Worst-case search is O(n); build is O(n log n) in the best case and O(kn log n) worst case.
- [checked]

### Source 7: Wikipedia, ball tree
**URL:** https://en.wikipedia.org/wiki/Ball_tree

- "A ball tree partitions data points into a nested set of balls."
- Every node defines a D-dimensional ball containing a subset of the points to be searched.
- Search pseudocode contains the prune: `if distance(t, B.pivot) - B.radius ≥ distance(t, Q.first) then return Q unchanged`.
- [checked]

### Source 8: Friedman, Bentley and Finkel (1977), "An Algorithm for Finding Best Matches in Logarithmic Expected Time"
**URL:** https://dl.acm.org/doi/pdf/10.1145/355744.355745

- "An algorithm and data structure are presented for searching a file containing N records, each described by k real valued keys, for the m closest matches or nearest neighbors to a given query record."
- "The computation required to organize the file is proportional to kN log N."
- "The expected number of records examined in each search is independent of the file size."
- "The expected computation to perform each search is proportional to log N."
- [checked]

### Source 9: Beyer, Goldstein, Ramakrishnan and Shaft (1999), "When Is 'Nearest Neighbor' Meaningful?"
**URL:** https://link.springer.com/chapter/10.1007/3-540-49257-7_15

- "We explore the effect of dimensionality on the "nearest neighbor" problem."
- Under a broad set of conditions they show the nearest-neighbor distance converges to the farthest-neighbor distance as dimensionality grows, so the nearest neighbor is not meaningfully closer than any other point.
- [checked]

### Source 10: Jake VanderPlas, "Benchmarking Nearest Neighbor Searches in Python" (2013)
**URL:** https://jakevdp.github.io/blog/2013/04/29/benchmarking-nearest-neighbor-searches-in-python/

- "For spatial tree benchmarks, it's important to use various realistic data sets. In practice, data rarely looks like a uniform distribution, so running benchmarks on such a distribution will not lead to accurate expectations of the algorithm performance."
- Compares scipy's `cKDTree` with scikit-learn's `KDTree` and `BallTree` on several real data sets, and tunes `leaf_size` and `k`.
- The takeaway: the ranking of the trees depends on data and dimension more than on the algorithm name; uniform random data is close to the worst case for trees.
- [checked]

### Source 11: Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" (HNSW)
**URL:** https://arxiv.org/abs/1603.09320

- "We present a new approach for the approximate K-nearest neighbor search based on navigable small world graphs with controllable hierarchy (Hierarchical NSW, HNSW)."
- "The proposed solution is fully graph-based, without any need for additional search structures, which are typically used at the coarse search stage of the most proximity graph techniques."
- It incrementally builds a multi-layer graph and searches greedily from the top layer down; the alternative to trees when dimensions kill the pruning bound.
- [checked]

## Code that runs

### A worked example: exact neighbors, radius and pairs

```python
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

P = np.array([[2, 3], [5, 4], [9, 6], [4, 7], [8, 1], [7, 2], [6, 5]], float)
q = np.array([6.5, 3.0])
tree = cKDTree(P)
d, i = tree.query(q, k=3)
print(d.round(4), i)                          # [1.118  1.8028 2.0616] [5 1 6]
print(np.argsort(cdist(q[None], P)[0])[:3])   # [5 1 6]
print(sorted(tree.query_ball_point(q, 2.0)))  # [1, 5]
print(sorted(tree.query_pairs(2.5)))          # [(1, 6), (4, 5)]
```

### The engine in 40 lines: build, descend, prune

```python
import numpy as np

rng = np.random.default_rng(1)
P = rng.random((1000, 2))

def build(idx, axis):
    if len(idx) == 0:
        return None
    order = np.argsort(P[idx, axis])
    mid = len(idx) // 2
    node = {"i": idx[order[mid]], "axis": axis, "lo": None, "hi": None}
    node["lo"] = build(idx[order[:mid]], (axis + 1) % P.shape[1])
    node["hi"] = build(idx[order[mid + 1:]], (axis + 1) % P.shape[1])
    return node

root, seen = build(np.arange(len(P)), 0), 0

def nn(node, q, best, bd):
    global seen
    if node is None:
        return best, bd
    seen += 1
    d = np.sum((q - P[node["i"]]) ** 2)
    if d < bd:
        best, bd = node["i"], d
    diff = q[node["axis"]] - P[node["i"], node["axis"]]
    near, far = (node["lo"], node["hi"]) if diff < 0 else (node["hi"], node["lo"])
    best, bd = nn(near, q, best, bd)
    if diff * diff < bd:                  # the pruning test
        best, bd = nn(far, q, best, bd)
    return best, bd

total = 0
for q in rng.random((100, 2)):
    seen = 0
    i, _ = nn(root, q, None, np.inf)
    assert np.sum((P[i] - q) ** 2) == np.min(np.sum((P - q) ** 2, axis=1))
    total += seen
print(total / 100, "of", len(P), "points checked per query")   # 15.2 of 1000
```

### Where it stops paying: dimension sweep

```python
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

rng = np.random.default_rng(0)
for dim in (2, 5, 10, 20, 50, 100):
    P, Q = rng.random((10_000, dim)), rng.random((500, dim))
    tree = cKDTree(P)
    t0 = time.perf_counter(); tree.query(Q, k=1); t_tree = time.perf_counter() - t0
    t0 = time.perf_counter(); cdist(Q, P).argmin(1); t_brute = time.perf_counter() - t0
    print(f"d={dim:3d}  tree {t_tree*1e3:7.2f} ms  brute {t_brute*1e3:7.2f} ms  speedup {t_brute/t_tree:6.1f}x")
```

One run on this box (best of three in the full run; timings move a little between runs):

```text
d=  2  tree    0.29 ms  brute   12.51 ms  speedup   42.7x
d=  5  tree    0.52 ms  brute   12.39 ms  speedup   24.0x
d= 10  tree    4.61 ms  brute   15.63 ms  speedup    3.4x
d= 20  tree   53.82 ms  brute   24.01 ms  speedup    0.4x
d= 50  tree   99.29 ms  brute   52.17 ms  speedup    0.5x
d=100  tree  156.18 ms  brute  103.46 ms  speedup    0.7x
```

### eps: the same query with a looser bound

```python
import time
import numpy as np
from scipy.spatial import cKDTree

rng = np.random.default_rng(0)
P, Q = rng.random((10_000, 20)), rng.random((500, 20))
tree = cKDTree(P)
d0, i0 = tree.query(Q, k=1)
for eps in (0, 0.5, 1.0, 2.0):
    t0 = time.perf_counter(); d, i = tree.query(Q, k=1, eps=eps); dt = time.perf_counter() - t0
    print(f"eps={eps:3.1f}  {dt*1e3:7.2f} ms  same NN {(i == i0).mean()*100:5.1f}%  worst dist ratio {(d/d0).max():.3f}")
```

```text
eps=0.0    54.41 ms  same NN 100.0%  worst dist ratio 1.000
eps=0.5    24.39 ms  same NN  99.8%  worst dist ratio 1.046
eps=1.0     9.48 ms  same NN  95.4%  worst dist ratio 1.185
eps=2.0     2.80 ms  same NN  70.4%  worst dist ratio 1.309
```

### Radius, pairs and counts agree with each other

```python
import numpy as np
from scipy.spatial import cKDTree

rng = np.random.default_rng(2)
P = rng.random((2000, 2))
tree = cKDTree(P)
counts = np.array([len(x) for x in tree.query_ball_point(P[:200], r=0.05)])
print("mean neighbours at r=0.05:", counts.mean().round(2))   # 16.14
pairs = tree.query_pairs(0.02, output_type="ndarray")
print("pairs:", len(pairs))                     # 2349
print("count_neighbors:", tree.count_neighbors(tree, 0.02))   # 6698 = 2*2349 + 2000
```

### Periodic boxes and other metrics

```python
import numpy as np
from scipy.spatial import cKDTree

P = np.array([[0.0, 0.0], [9.0, 0.0], [5.0, 5.0]])
print(cKDTree(P).query([[9.5, 0.0]], k=2)[0])                # [[0.5 6.72681202]]
print(cKDTree(P, boxsize=10.0).query([[9.5, 0.0]], k=2)[0])  # [[0.5 0.5]]

P, Q = np.random.default_rng(4).random((500, 3)), np.random.default_rng(5).random((20, 3))
tree = cKDTree(P)
from scipy.spatial.distance import cdist
for p in (1, 2, np.inf):
    d, i = tree.query(Q, k=1, p=p)
    print(p, np.abs(d - cdist(Q, P, "minkowski", p=p).min(1)).max())   # 0.0 0.0 0.0
```

### Cosine is Euclidean on unit vectors

`BallTree` in scikit-learn 1.8.0 does not accept `metric="cosine"`; normalize and use the Euclidean tree. For unit vectors `cos(u, v) = ||u − v||² / 2`, so the neighbor order is identical.

```python
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

rng = np.random.default_rng(5)
P, Q = rng.random((500, 8)), rng.random((20, 8))
Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
d, i = cKDTree(Pn).query(Qn, k=3)
cos = cdist(Q, P, "cosine")
print(np.array_equal(i, np.argsort(cos, axis=1)[:, :3]))          # True
print(np.abs(cos[np.arange(20)[:, None], i] - d**2 / 2).max())    # 3.5e-16
```

## Pitfalls

- **Mutating the data after building corrupts the tree.** `copy_data=False` (the default) lets the tree point into your array. Measured: query `[[0.5, 0.5]]` returned `0.0261` at index 37 before, then `0.7071` at index 17 after zeroing the array. Copy if you will reuse the buffer.
- **NaN or inf is rejected at build time:** `ValueError: data must be finite, check for nan or inf values`.
- **`p` below 1 is rejected:** `ValueError: Only p-norms with 1<=p<=infinity permitted`. `cKDTree` only does Minkowski p-norms; use a ball tree for cosine, Jaccard, Haversine and friends.
- **Missing neighbors come back as `inf` with index `n`.** Ask for `k=8` from 5 points, or set `distance_upper_bound`, and the holes are filled with distance `inf` and index `n` (the point count) — filter them.
- **Duplicate points**: querying a training point that appears twice returns `d=[0, 0, 1.414]`, `i=[1, 0, 2]`; the order among equal distances is not the input order. Sort or pool ties yourself if it matters.
- **`query_ball_point` multi-point output is ragged**: an object array of lists, not a 2-D array. Use `return_length=True` for counts only.
- **Integer input is stored as float64** (`cKDTree(np.array([[0, 0], [1, 1]])).data.dtype` is `float64`), so an int array costs twice the memory.
- **`eps` inflates range output**: `query_pairs` went from 33,808 to 108,559 pairs at eps = 1. Use it to gather candidates, then filter with `cdist`.
- **Periodic data needs `boxsize`**, and data outside the box raises `ValueError: Some input data are greater than the size of the periodic box.` With `boxsize=10` the second neighbor of `(9.5, 0)` is at 0.5 instead of 6.73.
- **Don't build a tree for one query.** Build is O(n log n) and a single brute-force scan is O(n); a tree pays off over many queries or many radii. At d ≥ 20, plain `cdist` was faster than the tree in every measurement above.
- **Two libraries, two defaults**: `cKDTree(leafsize=16)` vs `sklearn` `KDTree(leaf_size=40)`, and different metric sets. Pin the version when numbers matter.

## The single fact

**A spatial tree is a pruning machine: at each cell it compares a cheap lower bound (distance to the split plane, or distance to the ball's centre minus its radius) with the best answer so far, and it stops when that bound can no longer improve; in low dimensions almost every cell is skipped, but by 10–20 dimensions the bound prunes almost nothing and the tree becomes brute force with overhead.**

## Source list

1. `scipy-ckdtree.md` — cKDTree API, sliding midpoint, high-dimensional warning
2. `scipy-kdtree-query.md` — query parameters, eps guarantee, p-norms
3. `scipy-ball-point-pairs.md` — radius and pair queries, eps branch rules
4. `sklearn-neighbors.md` — KD tree vs ball tree, triangle inequality, curse of dimensionality
5. `sklearn-trees-api.md` — leaf_size defaults and the valid metric lists
6. `wikipedia-kdtree.md` — median build, range and nearest-neighbor complexity
7. `wikipedia-balltree.md` — nested balls and the prune test
8. `friedman-1977.md` — kN log N build, log N expected search
9. `beyer-1999.md` — nearest distance approaches farthest distance in high dimensions
10. `vanderplas-2013.md` — benchmarks depend on the data set
11. `hnsw-2018.md` — graph-based approximate search for high dimensions
