# 161 — Clustering foundations & k-means

**Part:** 04 Classical Machine Learning
**Section:** Unsupervised & Representation Learning
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Clustering without labels, and the one algorithm every stack ships first: k-means. What "similar" means, the objective it minimizes, Lloyd's assign/update loop, what convergence does and does not promise, and why the starting centroids decide the answer. The same-section long read (`content/book/ch06/01-clustering.md`) walks the coffee-shop example; these notes go deeper on the history, the exact optimization facts, the complexity results, and the seeding theory.

---

## The Confession

I once shipped a customer segmentation with `KMeans(n_clusters=5)`. The product team asked why five, and I had nothing: not why five, not what the algorithm actually optimized, not whether another seed would have given a different answer. The API made it look finished. This note is the answer I should have had: k-means minimizes one number (within-cluster squared distance), the loop only guarantees a local minimum, and the initial centers are the single biggest lever on which local minimum you land in.

## What "Similar" Even Means

Every clustering algorithm starts with a distance. k-means uses Euclidean distance:

d(x, y) = √( Σᵢ (xᵢ − yᵢ)² )

For the six coffee-shop customers A(1,1), B(2,1), C(2,2), D(7,7), E(8,7), F(8,8): d(A,B) = 1, and d(B,F) = √(6² + 6²) ≈ 8.49. That is the whole notion of "similar" here: straight-line closeness in feature space.

Two consequences to keep in mind.

**Squared distance, not distance.** k-means minimizes the sum of *squared* distances. That choice is what makes the update step a mean instead of a median, and it is what makes the objective equal to a variance decomposition. It also makes the objective more sensitive to far-away points than to many nearby ones: a point at distance 10 contributes 100, ten points at distance 1 contribute 10.

**Units matter.** If espressos are counted in cups (0–10) and pastries in dollars (0–50), the pastry axis dominates every distance and the algorithm effectively clusters on pastries alone. Standardizing each feature, z = (x − μ) / σ, gives every feature equal voice. `scipy.cluster.vq.whiten` does exactly this. Forgetting it is the most common production bug in clustering.

The distance is a choice, not a law. Manhattan distance, cosine distance or an edit distance each define a different notion of "similar", and k-means specifically needs the squared Euclidean one for its update step to be exact. Other metrics call for other algorithms (k-medoids, DBSCAN, hierarchical clustering) — topics 162–164.

## K-Means from Scratch

The problem: given n points in d dimensions and a number k, split the points into k groups C₁ … C_k, each with a center c_j, to minimize

φ = Σⱼ Σ_{x ∈ Cⱼ} ‖x − cⱼ‖²

This is the **within-cluster sum of squares** (WCSS), also called **inertia** in scikit-learn and **distortion** in signal processing. It is the squared quantization error: replace every point by its center, and φ is the total squared mistake.

The coffee-shop data, with k = 2 and a good start at A(1,1) and F(8,8):

| step | centroids | assignment | inertia |
|---|---|---|---|
| start | (1,1) (8,8) | ABC / DEF | 6.0 |
| update | (1.67,1.33) (7.67,7.33) | ABC / DEF | 2.67 |

Two assignments, one update, done. Same data, a bad start at A(1,1) and B(2,1):

| step | centroids | assignment | inertia |
|---|---|---|---|
| start | (1,1) (2,1) | A / BCDEF | 219.0 |
| update | (1,1) (5.4,5.0) | ABC / DEF | 36.08 |
| update | (1.67,1.33) (7.67,7.33) | ABC / DEF | 2.67 |

Both runs end at the same split with φ = 2.67, which an exhaustive check over all 2-partitions confirms is the best for k = 2. The bad start does not end worse here, but it starts 219 and takes extra iterations; on harder data a bad start ends in a genuinely worse local minimum.

A compact reference implementation, and the numbers above come from it:

```python
import numpy as np

X = np.array([[1,1],[2,1],[2,2],[7,7],[8,7],[8,8]], float)
C = X[[0, 5]]                                  # two starting centroids
for _ in range(100):
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    lab = d.argmin(1)
    newC = np.array([X[lab == j].mean(0) for j in range(len(C))])
    if np.allclose(newC, C):
        break
    C = newC
inertia = ((X - C[lab]) ** 2).sum()
print(C, lab, inertia)                         # [[1.67 1.33] [7.67 7.33]] [0 0 0 1 1 1] 2.67
```

Two views of the same objective are worth carrying around:

- **Quantization.** k-means is vector quantization with a k-word codebook: each point is encoded as its nearest center and decoded as that center. φ is the squared reconstruction error. The Linde–Buzo–Gray algorithm in compression is Lloyd's algorithm plus a splitting trick to grow the codebook.
- **Variance.** Total variance splits exactly into between-cluster and within-cluster parts: Σ‖x − μ‖² = Σⱼ nⱼ‖cⱼ − μ‖² + φ. For a fixed k, minimizing φ is the same as maximizing the between-cluster term, which is what a "good segmentation" means informally.

## Lloyd's Algorithm

The assign/update alternation is older than the name:

- **Steinhaus (1956)** described the idea for dividing a set of points into groups.
- **Stuart Lloyd**, at Bell Labs in 1957, wrote it up for pulse-code modulation; the memo circulated for 25 years and was only published in 1982 as "Least squares quantization in PCM".
- **Forgy (1965)** used it independently in classification.
- **MacQueen (1967)** coined the name **k-means**.
- **Hartigan & Wong (1979)** gave the relocation variant (AS 136) that R still uses by default; instead of a full assignment pass, it tries moving individual points between clusters and keeps a move only if the objective drops.

The algorithm, exactly:

```
choose k starting centers c₁ … c_k
repeat
    # assignment
    for each point x:
        put x in C_j where j = argmin_l ‖x − c_l‖²
    # update
    for each cluster j:
        c_j = mean of C_j
until the assignment stops changing
```

That is it. Two steps, one loop.

Notice what kind of optimization this is: the objective φ(C, c) has two arguments, and each step exactly minimizes it over one argument while holding the other fixed. That is **block coordinate descent** on a bi-convex function (convex in the assignments, convex in the centers). It is also the hard-assignment limit of EM for a Gaussian mixture with equal isotropic covariances (Bishop, *PRML*, §9.1): the E step assigns each point to one component instead of giving responsibilities, and the M step recomputes means.

Edge cases that real implementations must handle:

- **Empty cluster.** If a center loses all its points, the mean is undefined. Common policies are to keep the old center, or to reseed it at the point farthest from its center. Duplicate starting centers make this happen immediately.
- **Ties.** A point exactly equidistant from two centers goes to one of them (scikit-learn takes the lowest index). Ties are measure-zero on continuous data and common on integers and one-hot data.
- **Stopping rule.** "Assignment unchanged" is the exact rule. Libraries also stop on a tolerance in center movement (`tol=1e-4` in scikit-learn) or an iteration cap (`max_iter=300`).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Lloyd's loop: assign each point to its nearest centroid, then move each centroid to the mean of its points, and repeat. Inertia only goes down, so the loop stops at a local minimum.">
<defs><marker id="m161a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="30" y="30" width="180" height="56" rx="6"/>
<text class="h" x="120" y="54" text-anchor="middle">Assign</text>
<text class="s" x="120" y="72" text-anchor="middle">point → nearest centroid</text>
<rect class="bxa" x="30" y="150" width="180" height="56" rx="6"/>
<text class="h" x="120" y="174" text-anchor="middle">Update</text>
<text class="s" x="120" y="192" text-anchor="middle">centroid → mean of its points</text>
<line class="la" x1="80" y1="86" x2="80" y2="148" marker-end="url(#m161a)"/>
<line class="la" x1="160" y1="150" x2="160" y2="88" marker-end="url(#m161a)"/>
<text class="s m" x="88" y="122">then</text>
<text class="s m" x="152" y="122" text-anchor="end">repeat</text>
<text class="s" x="250" y="52">inertia φ = Σ ‖x − c‖²</text>
<text class="s ok" x="250" y="80">assign: φ never rises</text>
<text class="s ok" x="250" y="100">update: φ never rises</text>
<text class="s wa" x="250" y="130">stops at a local minimum,</text>
<text class="s wa" x="250" y="148">not the global one</text>
<text class="s m" x="250" y="180">φ ≥ 0 and finitely many</text>
<text class="s m" x="250" y="198">partitions → it must stop</text>
</svg>
<figcaption>Assignment and update each only lower inertia, so the loop must stop; where it stops depends on the start.</figcaption>
</figure>

## The Assignment Step

With centers fixed, the best assignment is obvious: each point goes to its nearest center. Done independently for every point, it is also exactly optimal for φ.

Geometrically this carves the space into **Voronoi cells**: the region owned by center c_j is the set of points closer to c_j than to any other center. Each cell is an intersection of half-planes, one per rival center, so every cell is a convex polygon (and every cluster is the data points inside one).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Six customers with two centroids. The perpendicular bisector between the centroids splits the plane into two Voronoi cells: A, B, C join the lower-left centroid and D, E, F join the upper-right one.">
<line class="ln dash" x1="24" y1="48" x2="240" y2="264"/>
<circle class="fm" cx="64" cy="256" r="5"/>
<circle class="fm" cx="88" cy="256" r="5"/>
<circle class="fm" cx="88" cy="232" r="5"/>
<circle class="fm" cx="208" cy="112" r="5"/>
<circle class="fm" cx="232" cy="112" r="5"/>
<circle class="fm" cx="232" cy="88" r="5"/>
<rect class="bxa" x="76" y="244" width="9" height="9"/>
<rect class="bxo" x="220" y="100" width="9" height="9"/>
<text class="s" x="56" y="260" text-anchor="end">A</text>
<text class="s" x="94" y="264">B</text>
<text class="s" x="94" y="236">C</text>
<text class="s" x="202" y="108" text-anchor="end">D</text>
<text class="s" x="238" y="116">E</text>
<text class="s" x="238" y="84">F</text>
<text class="h" x="280" y="60">Assign = nearest centroid</text>
<text class="s" x="280" y="88">Each center owns the region</text>
<text class="s" x="280" y="106">closer to it than to any other:</text>
<text class="s" x="280" y="124">a Voronoi cell.</text>
<text class="s m" x="280" y="152">Cell edges are straight lines,</text>
<text class="s m" x="280" y="170">so clusters come out convex.</text>
<text class="s m" x="280" y="198">c₁ = (1.67, 1.33)</text>
<text class="s m" x="280" y="216">c₂ = (7.67, 7.33)</text>
</svg>
<figcaption>The perpendicular bisector between two centroids is the cluster boundary; every point joins the side it lies on.</figcaption>
</figure>

The cost is n·k·d operations per pass: for every point, every center, every dimension. That is the per-iteration cost of plain Lloyd.

Because the assignment is exact for fixed centers, speedups must avoid computing distances without changing the result:

- **Elkan (2003)** keeps an upper bound on each point's distance to its own center and lower bounds to every other center; the triangle inequality then rules out most centers without measuring them. Exact, but memory grows with n·k.
- **Hamerly (2010)** uses looser bounds with less memory, a better trade for large k.
- **Kanungo et al. (2002)** use a k-d tree over the points to skip whole regions, with O(n) per iteration for fixed dimension under certain conditions.
- **Mini-batch k-means (Sculley 2010)** gives up exactness: assign a random batch to the nearest centers and update centers from running averages. Much faster per iteration on web-scale data, slightly worse inertia.

## The Update Step and Centroid Calculation

With assignments fixed, each center is chosen independently. For cluster j with points x₁ … x_m, minimize

f(c) = Σᵢ ‖xᵢ − c‖²

Differentiate: ∇f(c) = 2 Σᵢ (c − xᵢ) = 2m(c − x̄), which is zero exactly at c = x̄, the arithmetic mean. The Hessian is 2m·I, positive definite, so the mean is the unique minimum. That is the whole reason k-means has "means" in its name: the mean is the point that minimizes squared distance to a set of points.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Three points at 1, 2 and 3 on a number line. The sum of squared errors is 5 at c=1, 2.75 at c=1.5, 2 at c=2 and rises again symmetrically; its minimum is at the mean, 2.">
<line class="ln" x1="80" y1="70" x2="400" y2="70"/>
<line class="ln" x1="100" y1="64" x2="100" y2="76"/>
<line class="ln" x1="220" y1="64" x2="220" y2="76"/>
<line class="ln" x1="340" y1="64" x2="340" y2="76"/>
<circle class="fa" cx="100" cy="70" r="6"/>
<circle class="fa" cx="220" cy="70" r="6"/>
<circle class="fa" cx="340" cy="70" r="6"/>
<text class="s" x="100" y="92" text-anchor="middle">1</text>
<text class="s" x="220" y="92" text-anchor="middle">2</text>
<text class="s" x="340" y="92" text-anchor="middle">3</text>
<line class="lo" x1="220" y1="34" x2="220" y2="60"/>
<text class="s ok" x="220" y="24" text-anchor="middle">mean = 2</text>
<text class="s mono" x="80" y="126">SSE(c) = (1−c)² + (2−c)² + (3−c)²</text>
<text class="s mono" x="80" y="146">d/dc = 2(c−1) + 2(c−2) + 2(c−3) = 0</text>
<text class="s mono" x="80" y="166">→ c = (1 + 2 + 3) / 3 = 2</text>
<line class="ln" x1="80" y1="240" x2="400" y2="240"/>
<polyline class="la" points="100,160 130,181 160,196 190,205 220,208 250,205 280,196 310,181 340,160"/>
<circle class="fa" cx="220" cy="208" r="3.5"/>
<text class="s m" x="230" y="222">min</text>
<text class="s m" x="72" y="160" text-anchor="end">SSE</text>
<text class="s m" x="72" y="244" text-anchor="end">0</text>
<text class="s m" x="100" y="260" text-anchor="middle">c = 1</text>
<text class="s m" x="220" y="260" text-anchor="middle">2</text>
<text class="s m" x="340" y="260" text-anchor="middle">3</text>
</svg>
<figcaption>Sum of squared errors as a function of the center: symmetric, convex, lowest exactly at the mean of the points.</figcaption>
</figure>

Practical notes:

- **Weighted points.** With weights wᵢ the minimizer is the weighted mean Σwᵢxᵢ / Σwᵢ. Mini-batch k-means relies on this: a center's position is a weighted average over the points seen so far.
- **Streaming identity.** For a cluster with m points and center c, Σ‖x − c‖² = Σ‖x‖² − m‖c‖². Handy when you accumulate sums incrementally.
- **The mean is not robust.** One outlier drags a center arbitrarily far. k-medoids instead requires the center to be a data point and minimizes absolute distances (PAM); more robust, more expensive.
- **Centers are not data points.** After one update the centers are generally new locations, which is why k-means output is a partition plus centroids, not a subset of the data.
- **Numerics.** Expanding ‖x − c‖² = ‖x‖² − 2x·c + ‖c‖² can cancel catastrophically when coordinates are large; direct differences (as in the snippet above) are safer, or center the data first.

## Convergence Properties

The standard proof, three lines:

1. The assignment step cannot increase φ: with centers fixed, each point moves to the center that minimizes its own squared distance.
2. The update step cannot increase φ: with assignments fixed, each center moves to the exact minimizer for its points.
3. φ ≥ 0, and there are only finitely many partitions of n points into k groups. A non-increasing sequence over a finite set must stabilize.

So Lloyd's algorithm always terminates, in finitely many iterations. It terminates at a **fixed point**: an assignment that is optimal for its centers and centers that are optimal for their assignment. That is a **local minimum** of φ, not the global one. Hartigan's criterion describes these fixed points: no single point can be moved to another cluster and improve φ.

What that guarantee is worth, exactly:

- **Per-iteration cost:** O(n·k·d), the distance computations.
- **Worst-case iterations:** exponential in the number of points, even for points in the plane. Arthur & Vassilvitskii (2006) gave the first super-polynomial lower bound (2^Ω(√n) with points in Ω(√n) dimensions); Vattani (2009) built a planar family that still needs exponentially many iterations. So the practical speed of Lloyd is an empirical fact, not a complexity-theoretic one.
- **Smoothed complexity:** Arthur, Manthey & Röglin (2009) showed the number of iterations is polynomial in n and 1/σ once the input is perturbed by Gaussian noise of standard deviation σ. That explains the gap between theory and practice.
- **Exact optimum is hard:** NP-hard for k = 2 in general dimension (Aloise et al. 2009) and for general k even in the plane (Mahajan et al. 2009). For fixed k and d there are exact algorithms in n^{O(dk)} time (Inaba, Katoh & Imai 1994), which is polynomial for fixed parameters but hopeless in practice.
- **Approximation:** Kanungo et al. (2002) gave a (9 + ε) approximation by local search; k-means++ gives O(log k) expected approximation; constant-factor approximations were later achieved (Choo et al. 2020). In practice, plain Lloyd with a good seed is usually much better than these bounds suggest.
- **Quality of local minima:** different starts can land in minima of very different quality. This is the next section.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Inertia over iterations for two starts on the six customers. A good start goes 6 to 2.67. A bad start goes 219 to 36.08 to 2.67. Both end at the best value here, but the bad start travels much further.">
<text class="h" x="20" y="24">Inertia after each assignment</text>
<line class="ln" x1="60" y1="240" x2="450" y2="240"/>
<line class="ln" x1="60" y1="240" x2="60" y2="50"/>
<line class="gr" x1="54" y1="158" x2="60" y2="158"/>
<line class="gr" x1="54" y1="76" x2="60" y2="76"/>
<text class="s m" x="48" y="244" text-anchor="end">0</text>
<text class="s m" x="48" y="162" text-anchor="end">100</text>
<text class="s m" x="48" y="80" text-anchor="end">200</text>
<text class="s m" x="52" y="44" text-anchor="end">inertia</text>
<text class="s m" x="450" y="258" text-anchor="end">iteration</text>
<polyline class="lo" points="90,235 160,238"/>
<circle class="fo" cx="90" cy="235" r="4"/>
<circle class="fo" cx="160" cy="238" r="4"/>
<polyline class="lw" points="90,61 160,210 230,238"/>
<circle class="fw" cx="90" cy="61" r="4"/>
<circle class="fw" cx="160" cy="210" r="4"/>
<circle class="fw" cx="230" cy="238" r="4"/>
<rect class="bxo" x="290" y="92" width="10" height="10"/>
<text class="s" x="306" y="101">good start</text>
<text class="s m" x="306" y="119">6.0 → 2.67</text>
<rect class="bxw" x="290" y="146" width="10" height="10"/>
<text class="s" x="306" y="155">bad start</text>
<text class="s m" x="306" y="173">219 → 36.08 → 2.67</text>
<text class="s ok" x="290" y="206">both end at 2.67 here</text>
</svg>
<figcaption>Two starts, same final split: the good start barely moves, the bad one falls from 219. On other data the bad start would stop at a worse local minimum.</figcaption>
</figure>

## Why Starting Position Matters — K-Means++

Random initialization picks k data points uniformly. Nothing stops all k from landing in one clump, and then the algorithm converges to a bad local minimum with a straight face. The usual fix is to run k-means several times and keep the lowest inertia; scikit-learn calls this `n_init`. The long read says `n_init=10` by default, which was true before scikit-learn 1.4; the current default is `n_init='auto'` (10 restarts with random init, 1 with k-means++).

**k-means++** (Arthur & Vassilvitskii, 2007) spends a little effort on the seed instead:

1. Choose the first center uniformly at random from the data.
2. For each point x, compute D(x) = distance to the nearest center chosen so far.
3. Choose the next center at random with probability proportional to D(x)².
4. Repeat until k centers are chosen.

The D² weighting makes far-away points much more likely to become the next center, so the seeds spread out. With distances 1, 2 and 4 from the current centers, the weights are 1, 4 and 16 and the probabilities 0.048, 0.19 and 0.76.

The guarantee: the expected inertia after seeding, then running Lloyd, satisfies

E[φ] ≤ 8 (ln k + 2) · φ_OPT

so k-means++ is O(log k)-competitive with the best possible clustering. The proof argues that a few seeding steps already capture a constant fraction of the optimal potential, and the remaining steps contribute a harmonic sum of order ln k.

The sampling is still random, and it can still be unlucky. A small verified counterexample: four points at the corners of a 4×2 rectangle, k = 2. If the first seed is a corner and the second lands on the corner across a short edge (distance 2, probability 4/40 = 0.1), the first assignment is top pair vs bottom pair; the centers become the midpoints of the long edges and no point wants to move. Inertia 16, while the left/right split reaches 4. Widen the rectangle to width w and the stuck inertia is w² against the best 4: the ratio grows without bound. k-means++ is a guarantee about expectation, not a promise about one run.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A 4 by 2 rectangle with four corner points, k=2. Left: seeding on one short edge gives the top versus bottom split with inertia 16. Right: diagonal seeding gives the left versus right split with inertia 4.">
<rect class="bx" x="40" y="70" width="144" height="72"/>
<rect class="bx" x="280" y="70" width="144" height="72"/>
<circle class="fa" cx="40" cy="70" r="5"/>
<circle class="fa" cx="184" cy="70" r="5"/>
<circle class="fo" cx="40" cy="142" r="5"/>
<circle class="fo" cx="184" cy="142" r="5"/>
<rect class="bxa" x="107" y="65" width="10" height="10"/>
<rect class="bxa" x="107" y="137" width="10" height="10"/>
<circle class="fa" cx="280" cy="70" r="5"/>
<circle class="fa" cx="280" cy="142" r="5"/>
<circle class="fo" cx="424" cy="70" r="5"/>
<circle class="fo" cx="424" cy="142" r="5"/>
<rect class="bxa" x="275" y="101" width="10" height="10"/>
<rect class="bxa" x="419" y="101" width="10" height="10"/>
<circle class="ln" cx="40" cy="70" r="9"/>
<circle class="ln" cx="40" cy="142" r="9"/>
<circle class="ln" cx="280" cy="70" r="9"/>
<circle class="ln" cx="424" cy="142" r="9"/>
<text class="s m" x="32" y="110" text-anchor="end">seeds</text>
<text class="s wa" x="112" y="176" text-anchor="middle">unlucky: φ = 16</text>
<text class="s ok" x="352" y="176" text-anchor="middle">best: φ = 4</text>
<text class="s m" x="112" y="196" text-anchor="middle">second seed on the same short edge</text>
<text class="s m" x="352" y="196" text-anchor="middle">diagonal seeds</text>
</svg>
<figcaption>Four corners of a 4×2 rectangle, k = 2: a second seed on the same short edge settles at 16, diagonal seeds reach 4.</figcaption>
</figure>

Improvements since 2007:

- **k-means‖** (Bahmani et al., 2012): sample O(k) candidates per round for a logarithmic number of rounds, then cluster the candidates. This removes the sequential dependency and is what makes k-means++ usable in Spark and MapReduce.
- **Greedy k-means++** (Bachem et al., 2016): sample several candidates at each step and keep the one that most reduces the potential. A few extra samples buy a large reduction in the final inertia, and it remains fast.
- **Better-than-k-means++ seeds:** constant-factor seeding schemes (Choo et al., 2020) need more local-search steps but break the O(log k) barrier.

What to actually do in code: use `init='k-means++'`, run several restarts (`n_init`) when the data is small enough, and check the spread of final inertia across runs. If different seeds give very different inertia, the clustering is unstable and k or the features are the problem, not the seed.

## What I'd Tell Someone

k-means is coordinate descent on one objective: within-cluster squared distance. Assignment is exact, update is exact, and the loop is guaranteed to stop at a local minimum. Everything interesting is about which local minimum: the objective is non-convex, the problem is NP-hard, and worst-case iteration counts are exponential even in the plane, yet the method is fast in practice and polynomial under smoothed analysis. The seed is the main lever, k-means++ is the standard seed, and no seed makes a single run optimal. Standardize features, pick k with an external criterion (topic 164), and never trust a single run's inertia.

## Open Questions

- How many clusters? The elbow is unreliable; silhouette and gap statistic are topic 164's job.
- When does k-means beat a Gaussian mixture (topic 166) or density-based clustering (162)? Spherical, similar-size clusters are k-means' home turf.
- Coresets and streaming: how small a weighted summary can preserve the optimum? (Topic 165.)
- Why do practical runs terminate so much sooner than the exponential worst case suggests? Smoothed analysis is the current best answer.

## Sources

1. Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137. doi:10.1109/TIT.1982.1056489 (written at Bell Labs, 1957).
2. MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.
3. Forgy, E. W. (1965). Cluster analysis of multivariate data: efficiency versus interpretability of classifications. *Biometrics*, 21(3), 768–769 (abstract).
4. Steinhaus, H. (1956). Sur la division des corps matériels en parties. *Bulletin de l'Académie Polonaise des Sciences*, IV(C1), 801–804.
5. Hartigan, J. A. & Wong, M. A. (1979). Algorithm AS 136: A K-Means Clustering Algorithm. *Applied Statistics*, 28(1), 100–108. doi:10.2307/2346830
6. Arthur, D. & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *SODA 2007*, 1027–1035. https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf
7. Arthur, D. & Vassilvitskii, S. (2006). How slow is the k-means method? *SoCG 2006*. doi:10.1145/1137856.1137880
8. Vattani, A. (2009). k-means requires exponentially many iterations even in the plane. *SoCG 2009*. doi:10.1145/1542362.1542419
9. Arthur, D., Manthey, B. & Röglin, H. (2009). k-Means has polynomial smoothed complexity. *FOCS 2009*. doi:10.1109/FOCS.2009.14
10. Aloise, D., Deshpande, A., Hansen, P. & Popat, P. (2009). NP-hardness of Euclidean sum-of-squares clustering. *Machine Learning*, 75, 245–248. doi:10.1007/s10994-009-5103-0
11. Mahajan, M., Nimbhorkar, P. & Varadarajan, K. (2009). The planar k-means problem is NP-hard. *WALCOM 2009*, LNCS 5431. doi:10.1007/978-3-642-00202-1_24
12. Inaba, M., Katoh, N. & Imai, H. (1994). Applications of weighted Voronoi diagrams and randomization to variance-based k-clustering. *SoCG 1994*. doi:10.1145/177424.178042
13. Kanungo, T., Mount, D. M., Netanyahu, N. S., Piatko, C. D., Silverman, R. & Wu, A. Y. (2004). A local search approximation algorithm for k-means clustering. *Computational Geometry*, 28(2–3), 89–112. doi:10.1016/j.comgeo.2004.03.003
14. Elkan, C. (2003). Using the triangle inequality to accelerate k-means. *Proceedings of the Ninth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2003)*, 147–156.
15. Hamerly, G. (2010). Making k-means even faster. *SIAM International Conference on Data Mining*, 130–140. doi:10.1137/1.9781611972801.12
16. Sculley, D. (2010). Web-scale k-means clustering. *WWW 2010*. doi:10.1145/1772690.1772862
17. Bahmani, B., Moseley, B., Vattani, A., Kumar, R. & Vassilvitskii, S. (2012). Scalable k-means++. *Proceedings of the VLDB Endowment*, 5(7), 622–633. doi:10.14778/2180912.2180915
18. Bachem, O., Lucic, M., Hassani, H. & Krause, A. (2016). Fast and provably good seedings for k-means. *NeurIPS 2016*.
19. Choo, D., Grunau, C., Portmann, J. & Rozhoň, V. (2020). k-means++: few more steps yield constant approximation. *ICML 2020*, PMLR 119. https://proceedings.mlr.press/v119/choo20a.html
20. Ding, C. & He, X. (2004). K-means clustering via principal component analysis. *ICML 2004*. doi:10.1145/1015330.1015408
21. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, §9.1. Springer.
22. scikit-learn. `sklearn.cluster.KMeans` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
23. R Core Team. `stats::kmeans` documentation. https://stat.ethz.ch/R-manual/R-devel/library/stats/html/kmeans.html
24. SciPy. `scipy.cluster.vq.kmeans2` and `whiten` documentation. https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.vq.kmeans2.html
