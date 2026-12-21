# 141 — Spatial Search — Finding Neighbors, and Knowing When to Stop

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
Finding neighbors fast: scipy.spatial.cKDTree is the kd-tree for quick nearest-neighbor lookup. It builds a binary search structure over d-dimensional points and then finds the k nearest neighbors of any point, along with all points within a radius (`query_ball_point`) and all pairs of points between two trees (`query_ball_tree`) within a maximum distance. During construction, the axis and splitting point are chosen by the sliding midpoint rule, which ensures that the cells do not all become long and thin. There are two main spatial trees: KDTree recursively partitions d-dimensional data with hyperplanes (works for Euclidean distances), while BallTree relies on the triangle inequality and works with any metric (cosine, edit distance, etc.). SciPy's cKDTree is the C++ backend; sklearn's KDTree is pure Python; BallTree is available in both. The performance choice matters: benchmarks show cKDTree is fast for the k nearest neighbors but BallTree wins where the KDTree's assumptions don't hold, and the performance depends on the data set more than the algorithm. The tuning knobs: leaf_size (build/query tradeoff, 15–16 default) and k (number of neighbors). In practice: cKDTree for Euclidean nearest neighbor work, BallTree when you need a non-Euclidean metric.

<figure class="dg">
<svg viewBox="0 0 480 234" role="img" aria-label="Six points A to F in a square. The first cut is the line x = 5; each half is then cut at y = 5. The tree asks x less than 5, then y less than 5, and its four leaves hold B; A and C; D and F; and E."><title>Six points A to F in a square. The first cut is the line x = 5; each half is then cut at y = 5. The tree asks x less than 5, then y less than 5, and its four leaves hold B; A and C; D and F; and E.</title><desc>Each cut splits a cell with a line (a hyperplane); the cuts form a binary tree, and a query only visits the cells near it.</desc>
<defs><marker id="d140a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Cells cut at the middle</text>
<rect class="bx" x="20" y="40" width="160" height="160"/>
<path class="la" d="M100,40 V200"/>
<text class="s ac" x="100" y="216" text-anchor="middle">x = 5</text>
<path class="ln dash" d="M20,120 H100"/>
<path class="ln dash" d="M100,120 H180"/>
<text class="s" x="186" y="124">y = 5</text>
<circle class="fa" cx="36" cy="88" r="4"/>
<text class="s" x="43" y="82">A</text>
<circle class="fa" cx="68" cy="168" r="4"/>
<text class="s" x="75" y="162">B</text>
<circle class="fa" cx="84" cy="72" r="4"/>
<text class="s" x="91" y="66">C</text>
<circle class="fa" cx="116" cy="136" r="4"/>
<text class="s" x="123" y="130">D</text>
<circle class="fa" cx="148" cy="56" r="4"/>
<text class="s" x="155" y="50">E</text>
<circle class="fa" cx="164" cy="184" r="4"/>
<text class="s" x="171" y="178">F</text>
<rect class="bxa" x="302.6" y="38" width="74.80000000000001" height="28" rx="5"/>
<text x="340" y="57" text-anchor="middle">x &lt; 5 ?</text>
<rect class="bx" x="242.6" y="100" width="74.80000000000001" height="28" rx="5"/>
<text x="280" y="119" text-anchor="middle">y &lt; 5 ?</text>
<rect class="bx" x="372.6" y="100" width="74.80000000000001" height="28" rx="5"/>
<text x="410" y="119" text-anchor="middle">y &lt; 5 ?</text>
<path class="ln" d="M320,66 L290,98" marker-end="url(#d140a)"/>
<path class="ln" d="M360,66 L400,98" marker-end="url(#d140a)"/>
<text class="s m" x="296" y="84" text-anchor="end">yes</text>
<text class="s m" x="386" y="84">no</text>
<rect class="bxo" x="228.0" y="164" width="44" height="28" rx="5"/>
<text class="s" x="250" y="183" text-anchor="middle">B</text>
<path class="ln" d="M270,128 L250,162" marker-end="url(#d140a)"/>
<rect class="bxo" x="288.0" y="164" width="44" height="28" rx="5"/>
<text class="s" x="310" y="183" text-anchor="middle">A C</text>
<path class="ln" d="M290,128 L310,162" marker-end="url(#d140a)"/>
<rect class="bxo" x="358.0" y="164" width="44" height="28" rx="5"/>
<text class="s" x="380" y="183" text-anchor="middle">D F</text>
<path class="ln" d="M400,128 L380,162" marker-end="url(#d140a)"/>
<rect class="bxo" x="418.0" y="164" width="44" height="28" rx="5"/>
<text class="s" x="440" y="183" text-anchor="middle">E</text>
<path class="ln" d="M420,128 L440,162" marker-end="url(#d140a)"/>
<text class="s m" x="345" y="222" text-anchor="middle">leaves hold the points</text>
</svg>
<figcaption>Each cut splits a cell with a line (a hyperplane); the cuts form a binary tree, and a query only visits the cells near it.</figcaption>
</figure>

## Deep reads

### Source 1: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html — SciPy cKDTree
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html
- "kd-tree for quick nearest-neighbor lookup. This class provides an index into a set of k-dimensional points which can be used to rapidly look up the nearest neighbors of any point."
- "Note ... During construction, the axis and splitting point are chosen by the 'sliding midpoint' rule, which ensures that the cells do not all become long and thin."
- "The tree can be queried for the r closest neighbors of any given point (optionally returning only those within some maximum distance of the point). It can also be queried, with a substantial gain in efficiency, for the r approximate closest neighbors."
- "Array or matrix analytical measure (distance)" — `query(x, k=1, eps=0.0, p=2.0, distance_upper_bound=np.inf, workers=1) — Query the kd-tree for nearest neighbors."
- "`query_ball_point(x, r[, p, eps]) — Find all points within distance r of point(s) x`."
- "`query_ball_tree(self, other, r[, p, eps]) — Find all pairs of points between self and other whose distance is at most r`."

<figure class="dg">
<svg viewBox="0 0 480 218" role="img" aria-label="Three kd-tree queries. query with k = 3 returns the 3 nearest points to x. query_ball_point returns all points inside a circle of radius r around x. query_ball_tree joins every pair, one point from each of two trees, that is at most r apart."><title>Three kd-tree queries. query with k = 3 returns the 3 nearest points to x. query_ball_point returns all points inside a circle of radius r around x. query_ball_tree joins every pair, one point from each of two trees, that is at most r apart.</title><desc>The three kd-tree questions: the k nearest points, every point within r, and every close pair between two trees.</desc>
<rect class="bx" x="20" y="44" width="140" height="140" rx="6"/>
<text class="s mono" x="90" y="22" text-anchor="middle">query</text>
<text class="s mono m" x="90" y="38" text-anchor="middle">(x, k=3)</text>
<circle class="fm" cx="50" cy="84" r="4"/>
<circle class="fa" cx="75" cy="139" r="4"/>
<circle class="fa" cx="90" cy="104" r="4"/>
<circle class="fm" cx="120" cy="62" r="4"/>
<circle class="fm" cx="116" cy="160" r="4"/>
<circle class="fa" cx="138" cy="119" r="4"/>
<circle class="fm" cx="60" cy="164" r="4"/>
<circle class="fm" cx="145" cy="84" r="4"/>
<path class="la" d="M100,119 L90,104"/>
<path class="la" d="M100,119 L75,139"/>
<path class="la" d="M100,119 L138,119"/>
<circle class="fw" cx="100" cy="119" r="5"/>
<rect class="bx" x="170" y="44" width="140" height="140" rx="6"/>
<text class="s mono" x="240" y="22" text-anchor="middle">query_ball_point</text>
<text class="s mono m" x="240" y="38" text-anchor="middle">(x, r)</text>
<circle class="la dash" cx="250" cy="119" r="51"/>
<circle class="fm" cx="200" cy="84" r="4"/>
<circle class="fa" cx="225" cy="139" r="4"/>
<circle class="fa" cx="240" cy="104" r="4"/>
<circle class="fm" cx="270" cy="62" r="4"/>
<circle class="fa" cx="266" cy="160" r="4"/>
<circle class="fa" cx="288" cy="119" r="4"/>
<circle class="fm" cx="210" cy="164" r="4"/>
<circle class="fm" cx="295" cy="84" r="4"/>
<circle class="fw" cx="250" cy="119" r="5"/>
<path class="ln" d="M250,119 V170"/>
<text class="s" x="256" y="149">r</text>
<rect class="bx" x="320" y="44" width="140" height="140" rx="6"/>
<text class="s mono" x="390" y="22" text-anchor="middle">query_ball_tree</text>
<text class="s mono m" x="390" y="38" text-anchor="middle">(other, r)</text>
<path class="la" d="M350,84 L365,104"/>
<path class="la" d="M380,144 L386,168"/>
<path class="la" d="M420,94 L410,74"/>
<circle class="fa" cx="350" cy="84" r="4"/>
<circle class="fa" cx="380" cy="144" r="4"/>
<circle class="fa" cx="420" cy="94" r="4"/>
<circle class="fa" cx="435" cy="159" r="4"/>
<rect class="bxo" x="361" y="100" width="8" height="8"/>
<rect class="bxo" x="406" y="70" width="8" height="8"/>
<rect class="bxo" x="446" y="120" width="8" height="8"/>
<rect class="bxo" x="336" y="165" width="8" height="8"/>
<rect class="bxo" x="382" y="164" width="8" height="8"/>
<text class="s" x="90" y="206" text-anchor="middle">3 nearest</text>
<text class="s" x="240" y="206" text-anchor="middle">all within r</text>
<text class="s" x="390" y="206" text-anchor="middle">pairs within r</text>
</svg>
<figcaption>The three kd-tree questions: the k nearest points, every point within r, and every close pair between two trees.</figcaption>
</figure>

### Source 2: https://scikit-learn.org/stable/modules/neighbors.html — NearestNeighbors: KDTree, BallTree, metrics
**URL:** https://scikit-learn.org/stable/modules/neighbors.html
- "A kd-tree, or k-dimensional tree is a data structure that can speed up nearest neighbor queries considerably. They work by recursively partitioning d-dimensional data using hyperplanes."
- "scipy.spatial provides both KDTree (native Python) and cKDTree (C++). Note that these are for computing Euclidean nearest neighbors."
- "If you want to do nearest neighbor queries using a metric other than Euclidean, you can use a ball tree. Scikit learn has an implementation in sklearn.neighbors.BallTree."
- "The list of built-in metrics you can use with BallTree are listed under sklearn.neighbors.DistanceMetric."
- "With this setup, a single distance calculation between a test point and the centroid is sufficient to determine a lower and upper bound on the distance to all points within the node. Because of the spherical geometry of the ball tree nodes, it can out-perform a KD-tree in high dimensions, though the actual performance is highly dependent on the structure of the training data."
- "The KDTree will work with the metric 'euclidean' (default), and the BallTree works with any scipy.spatial.distance metric."
- Example: `from sklearn.neighbors import KDTree... Tree = KDTree(X, leaf_size=30, metric='euclidean')... tree.query(X, k=2, return_distance=False)`."

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="A query point q and a ball with centre c and radius r. One distance D from q to c gives, by the triangle inequality, D minus r as the lowest and D plus r as the highest distance from q to any point in the ball. If D minus r is larger than the best distance found so far, the whole ball is skipped."><title>A query point q and a ball with centre c and radius r. One distance D from q to c gives, by the triangle inequality, D minus r as the lowest and D plus r as the highest distance from q to any point in the ball. If D minus r is larger than the best distance found so far, the whole ball is skipped.</title><desc>By the triangle inequality one distance to the centre bounds the distance to every point inside, so a far ball is skipped in one step.</desc>
<text class="h" x="20" y="22">One distance bounds a whole ball</text>
<circle class="bxa" cx="300" cy="110" r="70"/>
<circle class="fm" cx="260" cy="80" r="3.5"/>
<circle class="fm" cx="280" cy="140" r="3.5"/>
<circle class="fm" cx="310" cy="60" r="3.5"/>
<circle class="fm" cx="330" cy="120" r="3.5"/>
<circle class="fm" cx="350" cy="90" r="3.5"/>
<circle class="fm" cx="250" cy="115" r="3.5"/>
<circle class="fm" cx="325" cy="155" r="3.5"/>
<circle class="fa" cx="300" cy="110" r="4"/>
<text class="s" x="308" y="102">c</text>
<circle class="fw" cx="60" cy="110" r="5"/>
<text class="s" x="60" y="98" text-anchor="middle">q</text>
<path class="ln" d="M66,110 H296"/>
<text class="s" x="140" y="102" text-anchor="middle">D = dist(q, c)</text>
<path class="ln" d="M300,110 L349.5,159.5"/>
<text class="s" x="330" y="138">r</text>
<path class="lo" d="M60,150 H230"/>
<text class="s ok" x="145.0" y="166" text-anchor="middle">D − r</text>
<path class="lw" d="M60,188 H370"/>
<text class="s wa" x="215.0" y="204" text-anchor="middle">D + r</text>
<path class="gr" d="M60,144 V194"/>
<path class="gr" d="M230,144 V156"/>
<path class="gr" d="M370,182 V194"/>
<text class="s" x="20" y="232">every point x in the ball: D − r ≤ dist(q, x) ≤ D + r</text>
<text class="s ac" x="20" y="254">if D − r &gt; best so far: skip the whole ball</text>
</svg>
<figcaption>By the triangle inequality one distance to the centre bounds the distance to every point inside, so a far ball is skipped in one step.</figcaption>
</figure>

### Source 3: https://jakevdp.github.io/blog/2013/04/29/benchmarking-nearest-neighbor-searches-in-python — Jake VanderPlas, benchmarking nearest neighbor searches
**URL:** https://jakevdp.github.io/blog/2013/04/29/benchmarking-nearest-neighbor-searches-in-python
- "In this post I want to highlight some of the features of the new ball tree and kd-tree code that's part of this pull request, compare it to what's available in the scipy.spatial.cKDTree implementation, and run a few benchmarks showing the performance of these methods on various data sets."
- "For spatial tree benchmarks, it's important to use various realistic data sets. In practice, data rarely looks like a uniform distribution, so running benchmarks on such a distribution will not lead to accurate expectations of the algorithm performance."
- "I recently submitted a scikit-learn pull request containing a brand new ball tree and kd-tree for fast nearest neighbor searches in python."
- "leaf_size: leaf_size not in kwargs: kwargs['leaf_size'] = 15; if 'k' not in kwargs: kwargs['k'] = 5" (build vs query tradeoff).

## The single fact
**Spatial search useskd-tree or ball-tree to make neighbor queries tractable: KDTree hyperplanes for Euclidean distance, BallTree any-metric via triangle inequality, cKDTree for cheap NumPy-scale queries, and leaf_size/k as the tuning knobs.**

## Source list
1. `scipy-ckdtree.md` — kd-tree for quick nearest-neighbor lookup, sliding midpoint, query semantics
2. `sklearn-neighbors.md` — KDTree (Euclidean) vs BallTree (any metric)
3. `vanderplas-benchmark.md` — cKDTree vs KDTree vs BallTree, leaf_size, k, data sets
