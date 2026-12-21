# 165 — Clustering at scale

**Part:** 04 Classical Machine Learning > Unsupervised & Representation Learning
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Clustering is the one classical ML task whose naive cost is quadratic in the number of
points: almost every algorithm needs to know how far every point is from every other point,
or from every center. At a million points that is about 5 × 10^11 pairs; at a billion it is
5 × 10^17, and neither time nor memory allows it. "Clustering at scale" is the collection of
tricks that keep the answer while dropping the all-pairs work.

Every algorithm in this topic takes one of four escape routes:

1. **Summarize** — replace points with sufficient statistics. BIRCH's Clustering Feature
   is `(N, LS, SS)`, and a tree of CFs is a compressed view of the data that fits in memory.
2. **Sample** — cluster a small, hopefully representative subset, then extend to the rest.
   CURE does this with a Chernoff-bound sample size; k-means|| does it to pick centers.
3. **Approximate** — replace exact neighbors with an approximate kNN graph or a vector
   index. HDBSCAN on a kNN graph, UMAP/BETULA and HNSW live here.
4. **Stream or distribute** — update a running model in mini-batches (mini-batch k-means,
   Spark streaming k-means) or split the sum over machines (Spark MLlib k-means).

The lineage in one line: BIRCH (1996) summarizes in one pass, CURE (1998) samples and keeps
shape, Sculley (2010) mini-batches k-means, k-means|| (2012) samples centers, HDBSCAN
(2013–2017) makes density clustering hierarchical and then approximate, Spark MLlib
distributes the easy parts, and ANN indexes (HNSW, Faiss, NN-Descent) make the neighbor
graph cheap enough for billions of points.

## Deep reads

### Source 1: BIRCH — Zhang, Ramakrishnan, Livny, *BIRCH: An Efficient Data Clustering Method for Very Large Databases* (SIGMOD 1996) · https://www.cs.sfu.ca/CourseCentral/459/han/papers/zhang96.pdf

**The problem it states.** Classical clustering methods assume the data fits in memory.
BIRCH assumes it does not: memory `M` is much smaller than the dataset, and I/O is the
thing to minimize. The paper's answer is a single scan that builds an in-memory summary,
clustering on that summary, and an optional refinement pass.

**Clustering Feature.** A CF is a triple `⟨N, LS, SS⟩`: the number of points, their linear
sum `Σ x`, and their square sum `Σ x²`. That is a sufficient statistic for the quantities
BIRCH needs: centroid `LS/N`, radius `√((SS − LS²/N)/N)`, and diameter. CFs are additive:

```
CF1 + CF2 = ⟨N1 + N2, LS1 + LS2, SS1 + SS2⟩
```

so merging two subclusters is just vector addition, `O(d)` work regardless of how many
points each one holds. This additivity is what makes the tree summarizable bottom-up.

**CF tree.** A balanced tree with three parameters: branching factor `B` (max children per
non-leaf node), threshold `T` (max diameter of a leaf entry's subcluster), and `L` (max
entries per leaf). Every node stores the CF of everything below it. Leaves are chained with
next pointers, so a full scan of the entries is sequential. The tree is a lossy compression
of the data, with `T` controlling the loss.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A CF tree. The root holds the CF of all points. Two internal nodes hold CFs of their children. Four leaf entries hold CF triples and are chained left to right by next pointers. B limits children per node, L limits entries per leaf, T limits the diameter of one entry.">
<defs><marker id="p165a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">CF tree</text>
<rect class="bxa" x="190" y="36" width="100" height="34" rx="6"/>
<text x="240" y="58" text-anchor="middle">root CF</text>
<path class="ln" d="M240,70 V88 H130 V106" marker-end="url(#p165a)"/>
<path class="ln" d="M240,70 V88 H350 V106" marker-end="url(#p165a)"/>
<rect class="bx" x="70" y="106" width="120" height="34" rx="6"/>
<text x="130" y="128" text-anchor="middle">CF node</text>
<rect class="bx" x="290" y="106" width="120" height="34" rx="6"/>
<text x="350" y="128" text-anchor="middle">CF node</text>
<path class="ln" d="M130,140 V160 H60 V190" marker-end="url(#p165a)"/>
<path class="ln" d="M130,140 V160 H180 V190" marker-end="url(#p165a)"/>
<path class="ln" d="M350,140 V160 H300 V190" marker-end="url(#p165a)"/>
<path class="ln" d="M350,140 V160 H420 V190" marker-end="url(#p165a)"/>
<rect class="bxo" x="10" y="190" width="100" height="48" rx="6"/>
<text x="60" y="210" text-anchor="middle">CF</text>
<text class="s mono" x="60" y="228" text-anchor="middle">(N, LS, SS)</text>
<rect class="bxo" x="130" y="190" width="100" height="48" rx="6"/>
<text x="180" y="210" text-anchor="middle">CF</text>
<text class="s mono" x="180" y="228" text-anchor="middle">(N, LS, SS)</text>
<rect class="bxo" x="250" y="190" width="100" height="48" rx="6"/>
<text x="300" y="210" text-anchor="middle">CF</text>
<text class="s mono" x="300" y="228" text-anchor="middle">(N, LS, SS)</text>
<rect class="bxo" x="370" y="190" width="100" height="48" rx="6"/>
<text x="420" y="210" text-anchor="middle">CF</text>
<text class="s mono" x="420" y="228" text-anchor="middle">(N, LS, SS)</text>
<path class="ln dash" d="M110,214 H130" marker-end="url(#p165a)"/>
<path class="ln dash" d="M230,214 H250" marker-end="url(#p165a)"/>
<path class="ln dash" d="M350,214 H370" marker-end="url(#p165a)"/>
<text class="s m" x="120" y="184" text-anchor="middle">next</text>
<text class="s m" x="240" y="184" text-anchor="middle">next</text>
<text class="s m" x="360" y="184" text-anchor="middle">next</text>
<text class="s" x="20" y="272">B = max children · L = max entries per leaf</text>
<text class="s m" x="20" y="294">T = max diameter of an entry · leaves are chained</text>
</svg>
<figcaption>The tree stores one CF per node; the CF at the top is the summary of the whole dataset.</figcaption>
</figure>

**Insertion = streaming update.** To insert `x`: descend from the root choosing the child
whose CF is closest (by centroid distance, with BIRCH's `D0`–`D4` heuristics); at the leaf
choose the closest entry; if absorbing `x` keeps that entry's diameter at most `T`, merge it
and update the CFs on the path; otherwise start a new entry. If the leaf is full, split it by
taking the two farthest entries as seeds and redistributing; the split can propagate upward
and grow the tree by a level. When memory `M` is exhausted, the tree is rebuilt with a larger
`T` and the leaf entries are reinserted. One point in, `O(depth)` CF updates out, and the tree
is always a valid summary of everything seen so far. This is the "streaming tree updates"
part of the topic: the structure never needs the old points again.

**Four phases.**

<figure class="dg">
<svg viewBox="0 0 380 330" role="img" aria-label="BIRCH's four phases. Phase 1 scans the data once and builds the CF tree. Phase 2 optionally rebuilds a smaller tree with a larger threshold. Phase 3 clusters the leaf entries agglomeratively. Phase 4 optionally reassigns points to centroids and labels outliers.">
<defs><marker id="p165b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">BIRCH phases</text>
<rect class="bxa" x="20" y="36" width="230" height="56" rx="6"/>
<text x="34" y="58">Phase 1 · scan the data once</text>
<text class="s m" x="34" y="78">build the CF tree in memory M</text>
<text class="s m" x="262" y="60">O(N) I/O</text>
<text class="s m" x="262" y="78">incremental</text>
<path class="ln" d="M135,92 V106" marker-end="url(#p165b)"/>
<rect class="bx" x="20" y="106" width="230" height="56" rx="6"/>
<text x="34" y="128">Phase 2 · optional</text>
<text class="s m" x="34" y="148">raise T, reinsert leaves</text>
<text class="s m" x="262" y="138">less memory</text>
<path class="ln" d="M135,162 V176" marker-end="url(#p165b)"/>
<rect class="bxa" x="20" y="176" width="230" height="56" rx="6"/>
<text x="34" y="198">Phase 3 · cluster the leaves</text>
<text class="s m" x="34" y="218">HAC over weighted CFs</text>
<text class="s m" x="262" y="208">N' entries</text>
<path class="ln" d="M135,232 V246" marker-end="url(#p165b)"/>
<rect class="bx" x="20" y="246" width="230" height="56" rx="6"/>
<text x="34" y="268">Phase 4 · optional</text>
<text class="s m" x="34" y="288">reassign points, label outliers</text>
<text class="s m" x="262" y="278">O(kN)</text>
<text class="s" x="20" y="322">2 and 4 are optional; 1 and 3 give clusters.</text>
</svg>
<figcaption>One pass builds the summary, cheap clustering runs on the summary, and an optional pass repairs the boundaries.</figcaption>
</figure>

**Cost.** The paper gives the cost of inserting all points as roughly
`O(d · N · B(1 + log_B M))`, and says the running time is linearly scalable. Phase 3 is
agglomerative on the leaf entries (quadratic in their number, which is why the tree must
compress), and phase 4 is `O(kN)` for `k` final clusters.

**Strengths.** One scan, bounded memory, incremental (new points can be inserted later),
outlier handling, and a data reduction that any downstream clusterer can use.

**Limits.** `T` is hard to choose and controls how much detail survives; the result depends
on insertion order; the diameter criterion favors compact, ball-like subclusters, so
elongated clusters are at risk; high-dimensional data degrades the notion of "close".
scikit-learn's own guidance is blunt: above about 20 features, prefer MiniBatchKMeans;
BIRCH is most useful when you want data reduction or many subclusters first
(https://scikit-learn.org/stable/modules/clustering.html).

### Source 2: CURE — Guha, Rastogi, Shim, *CURE: An Efficient Clustering Algorithm for Large Databases* (SIGMOD 1998) · https://i.cs.hku.hk/~nikos/courses/CSIS7101/papers/cure.PDF

**The problem it states.** Hierarchical agglomerative clustering is `O(n³)`-ish in time and
`O(n²)` in memory, and it also assumes the data fits in memory. CURE keeps the hierarchical
quality but attacks both costs with three moves: random sampling, partitioning, and
representative points.

**Representative points and shrinking.** A cluster is represented not by its centroid but
by `c` well-scattered points from it. Each representative is then shrunk a fraction `α`
toward the cluster mean:

```
p' = p + α · (mean − p)
```

`α = 1` makes every representative the centroid, which is centroid-based HAC. `α = 0`
keeps the extreme points, which behaves like single-link and is sensitive to outliers. A
small `α` keeps a cluster's non-spherical shape while pulling in outliers, because the
outlier is far from the mean and gets moved more.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Three clusters shown as rings of points. With alpha 0 the representative points stay on the ring. With alpha 0.5 they move halfway to the center. With alpha 1 they all coincide at the center.">
<defs><marker id="p165c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="85" y="24" text-anchor="middle">α = 0</text>
<text class="h" x="240" y="24" text-anchor="middle">α = 0.5</text>
<text class="h" x="395" y="24" text-anchor="middle">α = 1</text>
<text class="s m" x="85" y="44" text-anchor="middle">shape kept</text>
<text class="s m" x="240" y="44" text-anchor="middle">balanced</text>
<text class="s m" x="395" y="44" text-anchor="middle">centroid</text>
<circle class="gr" cx="85" cy="140" r="48"/>
<circle class="gr" cx="240" cy="140" r="48"/>
<circle class="gr" cx="395" cy="140" r="48"/>
<circle class="fm" cx="133" cy="140" r="2.5"/>
<circle class="fm" cx="119" cy="174" r="2.5"/>
<circle class="fm" cx="85" cy="188" r="2.5"/>
<circle class="fm" cx="51" cy="174" r="2.5"/>
<circle class="fm" cx="37" cy="140" r="2.5"/>
<circle class="fm" cx="51" cy="106" r="2.5"/>
<circle class="fm" cx="85" cy="92" r="2.5"/>
<circle class="fm" cx="119" cy="106" r="2.5"/>
<circle class="fm" cx="288" cy="140" r="2.5"/>
<circle class="fm" cx="274" cy="174" r="2.5"/>
<circle class="fm" cx="240" cy="188" r="2.5"/>
<circle class="fm" cx="206" cy="174" r="2.5"/>
<circle class="fm" cx="192" cy="140" r="2.5"/>
<circle class="fm" cx="206" cy="106" r="2.5"/>
<circle class="fm" cx="240" cy="92" r="2.5"/>
<circle class="fm" cx="274" cy="106" r="2.5"/>
<circle class="fm" cx="443" cy="140" r="2.5"/>
<circle class="fm" cx="429" cy="174" r="2.5"/>
<circle class="fm" cx="395" cy="188" r="2.5"/>
<circle class="fm" cx="361" cy="174" r="2.5"/>
<circle class="fm" cx="347" cy="140" r="2.5"/>
<circle class="fm" cx="361" cy="106" r="2.5"/>
<circle class="fm" cx="395" cy="92" r="2.5"/>
<circle class="fm" cx="429" cy="106" r="2.5"/>
<circle class="fa" cx="127" cy="116" r="5"/>
<circle class="fa" cx="61" cy="98" r="5"/>
<circle class="fa" cx="43" cy="164" r="5"/>
<circle class="fa" cx="109" cy="182" r="5"/>
<circle class="gr dash" cx="282" cy="116" r="4"/>
<circle class="gr dash" cx="216" cy="98" r="4"/>
<circle class="gr dash" cx="198" cy="164" r="4"/>
<circle class="gr dash" cx="264" cy="182" r="4"/>
<circle class="fa" cx="261" cy="128" r="5"/>
<circle class="fa" cx="228" cy="119" r="5"/>
<circle class="fa" cx="219" cy="152" r="5"/>
<circle class="fa" cx="252" cy="161" r="5"/>
<path class="ln dash" d="M282,116 L263,127" marker-end="url(#p165c)"/>
<path class="ln dash" d="M216,98 L227,118" marker-end="url(#p165c)"/>
<path class="ln dash" d="M198,164 L217,153" marker-end="url(#p165c)"/>
<path class="ln dash" d="M264,182 L254,162" marker-end="url(#p165c)"/>
<circle class="fa" cx="395" cy="140" r="6"/>
<circle class="fo" cx="85" cy="140" r="4"/>
<circle class="fo" cx="240" cy="140" r="4"/>
<circle class="fo" cx="395" cy="140" r="4"/>
<text class="s mono" x="240" y="238" text-anchor="middle">p ← p + α · (mean − p)</text>
</svg>
<figcaption>Representatives are scattered points pulled toward the mean; α decides how much shape survives.</figcaption>
</figure>

**Pipeline.** Draw a random sample of size `s`. Partition it into `p` pieces and cluster each
piece fully in memory. Merge the per-partition clusters, still using representatives, until
`γ` clusters remain. Then make one more pass over the full dataset and assign each point to
the cluster of its closest representative. The expensive hierarchical step only sees the
sample; the full data is touched once.

**Sample size has a guarantee.** Using Chernoff bounds, the paper derives the sample size
`s` such that, with probability `1 − δ`, the sample contains at least `f·|u|` points from an
arbitrary cluster `u`. That is the statistical reason sampling is not just a heuristic here.

**Complexity.** Worst case `O(n² log n)` time and linear space; for low dimensions (e.g.
two) the time reduces to `O(n²)`. With the sample and the partitions, the constants are
what make it practical.

**Limits.** A small cluster can be missed by the sample; `α` and `c` trade shape against
robustness; the final labeling needs a nearest-representative structure (a k-d tree in low
dimensions).

### Source 3: mini-batch k-means and k-means|| · Sculley, *Web-Scale K-Means Clustering* (WWW 2010) · https://www.eecs.tufts.edu/~dsculley/papers/fastkmeans.pdf · Bahmani et al., *Scalable K-Means++* (VLDB 2012) · https://theory.stanford.edu/~sergei/papers/vldb12-kmpar.pdf

**Why k-means is the scalable one.** Its per-iteration cost is a sum over points,
`O(k n s)` for `k` centers, `n` points and `s` non-zeros per point. A sum streams,
parallelizes and mini-batches. The two papers here fix the two expensive parts: the full
pass (Sculley) and the initialization (Bahmani et al.).

**Mini-batch k-means (Sculley).** Keep `k` centers and a count `v[c]` per center. Draw a
mini-batch of `b` points, assign each to its nearest center, then update per sample:

```
v[c] ← v[c] + 1
η    ← 1 / v[c]
c    ← (1 − η) · c + η · x
```

This is a running average: the first point assigned to a center moves it all the way, the
hundredth moves it by 1/100, the thousandth by 1/1000. The per-center learning rate is what
makes it converge faster than plain SGD. Cost per iteration is `O(k b s)` instead of
`O(k n s)`, so batch size controls the quality/cost knob.

<figure class="dg">
<svg viewBox="0 0 420 240" role="img" aria-label="Bar chart of the learning rate. When a centroid has seen 1 point eta is 1, after 10 points eta is 0.1, after 1000 points eta is 0.001. The step size shrinks as the count grows.">
<text class="h" x="20" y="22">η = 1 / v[c]</text>
<text class="s mono" x="20" y="46">c ← (1 − η)·c + η·x</text>
<rect class="gr" x="90" y="60" width="1" height="140"/>
<text class="s mono m" x="20" y="84">v = 1</text>
<rect class="bxa" x="90" y="66" width="260" height="20" rx="3"/>
<text class="s mono" x="356" y="81">1</text>
<text class="s mono m" x="20" y="134">v = 10</text>
<rect class="bxa" x="90" y="116" width="26" height="20" rx="3"/>
<text class="s mono" x="122" y="131">0.1</text>
<text class="s mono m" x="20" y="184">v = 1000</text>
<rect class="bxa" x="90" y="166" width="2" height="20" rx="1"/>
<text class="s mono" x="98" y="181">0.001</text>
<text class="s m" x="20" y="224">the step shrinks as the centroid's count grows</text>
</svg>
<figcaption>The update is a running average, so old points keep most of the weight and new points nudge.</figcaption>
</figure>

**Evidence from the paper.** On RCV1 (781,265 training documents, 23,149 test), with
`b = 1000`, mini-batch k-means reached near-optimal objective values several orders of
magnitude faster in CPU time than batch Lloyd, and significantly better solutions than
online SGD. For small `k` it produced near-best centers for nearly a million documents in a
fraction of a CPU second on one 2.4 GHz machine. The paper also adds an L1 projection step
to make the centers sparse, which matters for storage and network cost.

**k-means|| (Bahmani, Moseley, Vattani, Kumar, Vassilvitskii).** k-means++ is sequential:
each new center needs a full pass to compute `d²(x, C)` and a weighted draw. k-means||
parallelizes the same idea:

1. Start with one random center `C`.
2. Repeat `O(log ψ)` rounds (`ψ` is the initial potential): sample every point `x`
   independently with probability

   ```
   p_x = ℓ · d²(x, C) / φ_X(C),    φ_X(C) = Σ_x d²(x, C)
   ```

   with `ℓ = O(k)`, and add the sampled points to `C`.
3. `|C|` is now `O(k log ψ)` in expectation; recluster these points (weighted by how many
   original points are closest to each) with k-means++ to get exactly `k` centers.
4. Run Lloyd's from those centers.

Each round is linear in `n`, and the number of rounds is logarithmic in the initial
potential, about 5 in practice. The quality guarantee is the same style as k-means++'s, so
you get a good start without a sequential loop. Spark's `KMeans` uses this by default
(`initMode="k-means||"`).

### Source 4: HDBSCAN and density clustering at scale · Campello, Moulavi, Sander (2013) · McInnes, Healy, Astels, *hdbscan*, JOSS 2(11):205 (2017) · https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html · Jackson, Qiao, Xing, *Scaling HDBSCAN Clustering with kNN Graph Approximation* (MLSys 2019) · https://mlsys.org/Conferences/2019/doc/2018/105.pdf

**The O(n²) core.** DBSCAN with a spatial index averages about `O(n log n)` but is `O(n²)`
in the worst case, and it needs one global `ε`. OPTICS removes the global `ε` by ordering
points by reachability, but without an index it is still quadratic. HDBSCAN removes `ε`
entirely by considering every density level at once and picking the most stable clusters.

**The steps.**

1. **Core distance.** `d_c(x)` is the distance from `x` to its `min_samples`-th nearest
   neighbor (counting itself). A point in a dense region has a small core distance.
2. **Mutual reachability.** `d_m(a, b) = max(d_c(a), d_c(b), d(a, b))`. Dense points keep
   their distances; sparse points are pushed away to at least their core distance. This
   "lowers the sea level" so sparse regions spread out.
3. **MST.** Build a minimum spanning tree of the complete graph under `d_m`.
4. **Hierarchy.** Sort MST edges by weight and merge with union-find. Each edge creates a
   level `λ = 1 / weight`; the result is a dendrogram over all density levels.
5. **Condense.** Drop splits whose child has fewer than `min_cluster_size` points, and keep
   only clusters of at least that size.
6. **Extract.** For each cluster compute stability `Σ_{x ∈ C} (λ_x − λ_birth(C))`, where
   `λ_x` is the level where point `x` leaves the cluster. Choose the set of clusters with
   maximum total stability (excess of mass, EOM), or take leaf clusters.

<figure class="dg">
<svg viewBox="0 0 450 310" role="img" aria-label="The HDBSCAN pipeline: core distance, mutual reachability, minimum spanning tree, hierarchy, condense, extract. Only the spanning tree edges are needed, not the full distance matrix.">
<defs><marker id="p165d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">HDBSCAN, from points to clusters</text>
<rect class="bxa" x="15" y="40" width="170" height="54" rx="6"/>
<text x="30" y="62">core distance</text>
<text class="s m" x="30" y="82">d_c(x): k-th NN distance</text>
<rect class="bxa" x="265" y="40" width="170" height="54" rx="6"/>
<text x="280" y="62">mutual reachability</text>
<text class="s m" x="280" y="82">max(core, core, d)</text>
<rect class="bxa" x="265" y="130" width="170" height="54" rx="6"/>
<text x="280" y="152">MST</text>
<text class="s m" x="280" y="172">sort edges, union-find</text>
<rect class="bxa" x="15" y="130" width="170" height="54" rx="6"/>
<text x="30" y="152">hierarchy</text>
<text class="s m" x="30" y="172">λ = 1 / edge weight</text>
<rect class="bxa" x="15" y="220" width="170" height="54" rx="6"/>
<text x="30" y="242">condense</text>
<text class="s m" x="30" y="262">drop small splits</text>
<rect class="bxa" x="265" y="220" width="170" height="54" rx="6"/>
<text x="280" y="242">extract</text>
<text class="s m" x="280" y="262">max stability (EOM)</text>
<path class="ln" d="M185,67 H265" marker-end="url(#p165d)"/>
<path class="ln" d="M350,94 V130" marker-end="url(#p165d)"/>
<path class="ln" d="M265,157 H185" marker-end="url(#p165d)"/>
<path class="ln" d="M100,184 V220" marker-end="url(#p165d)"/>
<path class="ln" d="M185,247 H265" marker-end="url(#p165d)"/>
<text class="s" x="20" y="300">Only the MST edges are needed, not all n² distances.</text>
</svg>
<figcaption>The expensive object is the graph; everything after the MST is cheap sorting and tree bookkeeping.</figcaption>
</figure>

**Why it scales, and where it stops.** The bottleneck is computing distances for the MST:
an all-pairs MST is `O(n²)` time and memory. Dual-tree Borůvka with k-d trees evaluates only a small fraction of the pairs and is sub-quadratic on average in low dimensions, roughly `O(n log n)` behavior (McInnes et al.). The `hdbscan` implementation defaults to `approx_min_span_tree=True` because the exact tree is slower. In high dimensions the trees stop pruning and the quadratic core comes back. The kNN-graph shortcut (Jackson et al., MLSys 2019) builds an approximate kNN graph, derives core distances from it, and runs the MST on that sparse graph. That is the same trade as UMAP: accept approximate neighbors to get near-linear scaling. The paper reports scaling HDBSCAN to large datasets with this approximation, including distributed settings.

**Parameters.** `min_cluster_size` (what counts as a cluster), `min_samples` (conservatism of the density estimate; scikit-learn defaults it to `min_cluster_size`), `cluster_selection_epsilon`, and `cluster_selection_method` (`eom` by default). Unlike DBSCAN, clusters can have different densities.

### Source 5: Spark MLlib clustering · https://spark.apache.org/docs/latest/ml-clustering.html · https://spark.apache.org/docs/latest/mllib-clustering.html · https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.KMeans.html

**What is distributed, and why it is easy.** k-means is a sum: each partition assigns its points to the broadcast centers and returns `(count, sum)` per cluster; the driver adds the partial sums and updates centers. Per iteration the network cost is `O(k d)` per partition, not `O(n d)`. Iterative, synchronous, and only the centers need to move. That is why k-means was one of the first distributed ML algorithms.

**Defaults (verified in the PySpark API docs).** `KMeans` has `initMode="k-means||"`, `initSteps=2` (the number of k-means|| rounds), `tol=1e-4`, `maxIter=20`, `distanceMeasure="euclidean"`. `BisectingKMeans` is divisive: repeatedly split the cluster with the largest inertia (or the largest cluster) using k-means; it often runs faster than one flat k-means and produces a hierarchy. `GaussianMixture` and `PowerIterationClustering` (PIC) round out the DataFrame API.

**Streaming k-means.** The older `spark.mllib` API has streaming k-means with a decay parameter ("half-life"). It is a generalization of the mini-batch update,

```
c_t = (1 − α) · c_{t-1} + α · x_t
```

where `α` can be set so that old data is forgotten at a chosen rate. Use it when data arrives over time and the clusters should follow drift.

**What is missing.** MLlib has no native DBSCAN, OPTICS or HDBSCAN (the clustering docs list k-means, GMM, PIC, bisecting k-means and streaming k-means). Density clustering at Spark scale is done with approximations: partition space and run DBSCAN inside partitions, or use a kNN-graph HDBSCAN; the hard parts are boundary points and duplicates across partitions. When exact density clustering matters, people sample, or use one big-memory machine with a good index.

### Source 6: Approximate methods and shortcuts · HNSW (Malkov, Yashunin, IEEE TPAMI 2018) · Faiss (Johnson, Douze, Jégou, *Billion-scale similarity search with GPUs*, 2017) · NN-Descent (Dong, Moses, Li, 2011) · UMAP (McInnes et al., 2018) · BETULA (2023)

**Nearest-neighbor search is the inner loop.** Density clustering needs neighbors, UMAP needs a kNN graph, vector search needs neighbors, and exact NN in high dimensions is quadratic too. The escape is an approximate index with a recall knob.

- **HNSW** (https://arxiv.org/abs/1603.09320): a multi-layer navigable graph. Search starts at the top layer and greedily descends; each layer gives a good entry point for the next. For fixed recall, the search complexity scales logarithmically with `n`, and the structure is built incrementally. Memory is the graph itself.
- **Faiss** (https://github.com/facebookresearch/faiss): IVF (a coarse k-means quantizer) plus product quantization (compress vectors into short codes). The GPU implementation makes training and search fast; the billion-scale wiki page reports a 1B-vector index built in under 12 hours on 4 Maxwell Titan X GPUs (https://github.com/facebookresearch/faiss/wiki/Billion-scale-similarity-search).
- **NN-Descent** (https://www.cs.cmu.edu/~wcohen/postscript/nn-descent.pdf): build a kNN graph by local joins and iteratively improve each point's neighbors from its neighbors' neighbors. The empirical behavior is close to `O(n^1.14)` on some datasets, far better than all pairs.
- **UMAP / BETULA**: UMAP builds a fuzzy kNN graph (NN-Descent or trees), then optimizes a low-dimensional layout. BETULA replaces the search with a fixed-size hierarchical tree so memory stays bounded on large `n`.

**The clustering shortcuts that reuse these:**

- **Summarize then cluster** — BIRCH's leaf CFs, or k-means centroids, become the input to an expensive clusterer.
- **Sample then extend** — CURE's sample, k-means||'s weighted sample.
- **Approximate the graph** — HDBSCAN on a kNN graph, spectral clustering on a sparse affinity graph, UMAP's graph.
- **Quantize distances** — product quantization when assigning billions of points.
- **Stream** — mini-batch or decayed updates when data never ends.

## The single fact

At scale you never compute all pairs. Every method here is a bet about what can be thrown
away: CFs throw away individual points, samples throw away most of the data, kNN graphs
throw away exact distances, and mini-batches throw away the full pass. The bet is safe when
the discarded detail does not move the boundary between clusters, and it fails loudly when
it does: BIRCH's threshold merges two clusters, a sample misses a small one, a kNN graph
disconnects a thin one.

## Source list

- BIRCH: Zhang, Ramakrishnan, Livny, SIGMOD 1996 — https://www.cs.sfu.ca/CourseCentral/459/han/papers/zhang96.pdf
- CURE: Guha, Rastogi, Shim, SIGMOD 1998 — https://i.cs.hku.hk/~nikos/courses/CSIS7101/papers/cure.PDF
- Mini-batch k-means: Sculley, WWW 2010 — https://www.eecs.tufts.edu/~dsculley/papers/fastkmeans.pdf
- k-means||: Bahmani, Moseley, Vattani, Kumar, Vassilvitskii, VLDB 2012 — https://theory.stanford.edu/~sergei/papers/vldb12-kmpar.pdf
- HDBSCAN: Campello, Moulavi, Sander, PAKDD 2013; McInnes, Healy, Astels, JOSS 2017 — https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html
- HDBSCAN on kNN graphs: Jackson, Qiao, Xing, MLSys 2019 — https://mlsys.org/Conferences/2019/doc/2018/105.pdf
- Spark MLlib clustering: https://spark.apache.org/docs/latest/ml-clustering.html
- Spark KMeans API: https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.clustering.KMeans.html
- scikit-learn clustering guide: https://scikit-learn.org/stable/modules/clustering.html
- HNSW: Malkov, Yashunin, 2018 — https://arxiv.org/abs/1603.09320
- Faiss billion-scale: https://github.com/facebookresearch/faiss/wiki/Billion-scale-similarity-search
- NN-Descent: Dong, Moses, Li, 2011 — https://www.cs.cmu.edu/~wcohen/postscript/nn-descent.pdf
- UMAP: McInnes, Healy, Melville, 2018 — https://arxiv.org/abs/1802.03426
