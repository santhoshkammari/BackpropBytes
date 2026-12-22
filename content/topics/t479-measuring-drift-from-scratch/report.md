# 479 — Measuring Drift from Scratch

**Part:** 12 MLOps
**Section:** Monitoring, Drift & Observability
**Status:** done
**Started:** 2026-12-22
**Method:** read the primary papers → derive the statistic → run the numbers → keep only what reproduces

## What we are looking at

You have a reference sample from training time and a new sample from production. Did the
distribution change? The naive answers all break somewhere:

- Compare means or variances: sees only the first two moments, blind to a change that keeps them.
- Bin each feature and compare histograms: the number of bins explodes with dimension, and bins are
  arbitrary.
- Test each feature separately and correct for multiple testing: loses power, and misses
  interactions.
- Fit a density and compare: density estimation in high dimension is hopeless.

**Maximum Mean Discrepancy (MMD)** answers the question with one number and a test. It needs no
density estimate, works for vectors, strings, graphs, images or embeddings, and it is zero exactly
when the two distributions are equal, provided the kernel is characteristic.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Samples P and Q are mapped by the feature map into an RKHS, where MMD is the distance between their mean embeddings.">
<defs><marker id="r479d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Samples map to means in a feature space</text>
<text class="s m" x="30" y="52">Sample P</text>
<circle class="fa" cx="45" cy="72" r="5"/>
<circle class="fa" cx="70" cy="88" r="5"/>
<circle class="fa" cx="52" cy="104" r="5"/>
<circle class="fa" cx="82" cy="66" r="5"/>
<text class="s m" x="30" y="152">Sample Q</text>
<circle class="fw" cx="45" cy="172" r="5"/>
<circle class="fw" cx="70" cy="188" r="5"/>
<circle class="fw" cx="52" cy="204" r="5"/>
<circle class="fw" cx="82" cy="166" r="5"/>
<path class="ln" d="M110,88 C150,88 160,110 190,112" marker-end="url(#r479d1a)"/>
<path class="ln" d="M110,186 C150,186 160,150 190,138" marker-end="url(#r479d1a)"/>
<text class="s m" x="112" y="80">φ(x)</text>
<rect class="bx" x="195" y="45" width="265" height="170" rx="8"/>
<text class="h" x="208" y="68">RKHS H</text>
<circle class="fm" cx="240" cy="180" r="3"/>
<path class="la" d="M240,180 L390,105" marker-end="url(#r479d1a)"/>
<text class="ac" x="300" y="132">µP</text>
<path class="lw" d="M240,180 L360,140" marker-end="url(#r479d1a)"/>
<text class="wa" x="300" y="172">µQ</text>
<path class="ln dash" d="M390,105 L360,140"/>
<text class="s" x="398" y="120">MMD</text>
<text class="s m" x="20" y="240">k(x,y) = ⟨φ(x), φ(y)⟩, so φ is never built.</text>
</svg>
<figcaption>Each sample becomes a mean point in the RKHS; MMD is the distance between the two means.</figcaption>
</figure>

## The idea: a distribution as a mean

In a Hilbert space with feature map φ and kernel k(x,y) = ⟨φ(x), φ(y)⟩, the **mean embedding** of a
distribution P is

```
µP = E_{x~P}[ φ(x) ]        (exists for bounded kernels)
```

and MMD is the distance between embeddings:

```
MMD(P, Q) = || µP − µQ ||_H
MMD²(P, Q) = || µP − µQ ||²_H
```

Two properties make this more than a cute analogy.

1. **It is an integral probability metric.** MMD is the largest difference in expectation over the
   unit ball F of the RKHS:

```
MMD(P, Q) = sup_{f ∈ F} ( E_P[f] − E_Q[f] ),   F = { f : ||f||_H ≤ 1 }
```

   The function that achieves it, the *witness*, is `f* = (µP − µQ) / MMD` when MMD > 0. So MMD is
   not only a number: it points at the function that best separates the two samples.

2. **It is zero only when the distributions match**, if k is *characteristic* (the map P → µP is
   injective). Gaussian RBF and Laplace kernels are characteristic; a polynomial kernel of finite
   degree is not, because it only sees moments up to that degree.

MMD also covers classic distances. With a distance-induced kernel built from a semimetric of
negative type, MMD equals the **energy distance**; in one dimension the energy distance is twice the
Cramér–von Mises distance (Sejdinovic et al. 2013). So MMD is a family, and some well-known
two-sample statistics are members of it.

## From the definition to something computable

Expand the square and use the kernel trick:

```
|| µP − µQ ||² = ⟨µP,µP⟩ + ⟨µQ,µQ⟩ − 2⟨µP,µQ⟩
              = E_{x,x'~P}[k(x,x')] − 2 E_{x~P,y~Q}[k(x,y)] + E_{y,y'~Q}[k(y,y')]
```

Every term is an expectation of a kernel value. No densities, no φ, no integral to approximate:
just averages of entries of a kernel matrix.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="The pooled kernel matrix is split into blocks Kxx, Kxy, Kyx and Kyy; MMD squared is the mean of Kxx minus twice the mean of Kxy plus the mean of Kyy.">
<text class="h" x="20" y="24">MMD² from three kernel blocks</text>
<rect class="bxa" x="30" y="40" width="100" height="100"/>
<rect class="bxw" x="130" y="40" width="100" height="100"/>
<rect class="bxw" x="30" y="140" width="100" height="100"/>
<rect class="bxo" x="130" y="140" width="100" height="100"/>
<text class="mono" x="80" y="95" text-anchor="middle">Kxx</text>
<text class="mono" x="180" y="95" text-anchor="middle">Kxy</text>
<text class="mono" x="80" y="195" text-anchor="middle">Kyx</text>
<text class="mono" x="180" y="195" text-anchor="middle">Kyy</text>
<text class="mono" x="262" y="72">MMD² =</text>
<text class="mono" x="262" y="104">mean(Kxx)</text>
<text class="mono" x="262" y="132">− 2·mean(Kxy)</text>
<text class="mono" x="262" y="160">+ mean(Kyy)</text>
<text class="s m" x="30" y="258">rows: pooled sample, n from P then m from Q</text>
</svg>
<figcaption>The pooled Gram matrix splits into within-P, within-Q and cross blocks; MMD² combines their means.</figcaption>
</figure>

## Estimators: biased and unbiased

Given `X = (x1..xn)` from P and `Y = (y1..ym)` from Q, the plug-in (V-statistic) estimator is

```
MMD²_b = 1/n²  ΣΣ k(xi,xj) + 1/m² ΣΣ k(yi,yj) − 2/(nm) ΣΣ k(xi,yj)
```

It is **biased upward** because it includes the diagonal terms k(xi,xi), which for a Gaussian kernel
are all 1. Removing the diagonals gives the **unbiased** U-statistic:

```
MMD²_u = 1/(n(n−1)) Σ_{i≠j} k(xi,xj)
       + 1/(m(m−1)) Σ_{i≠j} k(yi,yj)
       − 2/(nm)     Σ_{i,j} k(xi,yj)
```

The two behave differently in a way that matters in monitoring:

- `MMD²_b` is always ≥ 0, so it looks like a distance, but under the null it is not centred at 0.
- `MMD²_u` is centred at 0 under the null but **can be negative**. It is not a distance estimate;
  it is an unbiased estimate of a squared distance.

Run with seed 479, n = m = 200, Gaussian kernel with σ = median pairwise distance:

| case | σ | `MMD²_b` | `MMD²_u` | permutation p |
|---|---|---|---|---|
| P = N(0,1), Q = N(1,1) | 1.0422 | 0.18279 | 0.17883 | 0.0010 |
| null: one sample split in half | 1.0089 | 0.00373 | −0.00066 | 0.4496 |

Over 20 null splits, `MMD²_u` averaged −0.00125, ranged from −0.00707 to 0.01021, and was negative
in 13 of 20. **Never threshold the unbiased statistic at zero.**

## The null distribution is not normal

Under H0 (P = Q), the population MMD is 0, but the estimate is not. The linear term of the
U-statistic vanishes because the centred kernel has mean zero under P, so what remains is a
*degenerate* U-statistic. Its limit is a weighted sum of chi-squares:

```
n · MMD²_u  →  Σ_l λ_l (z_l² − 1),     z_l iid N(0,1)
```

where the λ_l are eigenvalues of the centred kernel operator under P. Consequences:

- The null is skewed and heavy-tailed, not Gaussian.
- The weights depend on the kernel and on the data, so there is no universal threshold.
- The mean is 0 but a large share of the mass can sit below 0, as the 20-split experiment shows.

Three ways to get a threshold:

1. **Permutation test (the default in practice).** Under H0 the labels P/Q are exchangeable, so
   pooling the samples and reshuffling labels gives samples from the null, exactly, for any n.
   ```
   p = (1 + #{ b : MMD²_b ≥ MMD²_obs }) / (B + 1)
   ```
   The `+1` avoids p = 0. With B = 100 the smallest p is about 0.0099; with B = 1000, 0.000999.
   Cost: one O((n+m)²) kernel matrix, then B cheap relabellings of its entries.
2. **Bootstrap / moment matching.** Fit a gamma (or other) distribution to the first moments of the
   null; cheaper, approximate.
3. **Spectral approximation.** Estimate the eigenvalues λ_l and sample the weighted chi-square
   directly. This is what "MMD with an asymptotic threshold" means in libraries.

For monitoring, the permutation test is attractive because it needs no distributional assumption
and handles small windows. It is also the reason an MMD detector reports a p-value and not just a
score.

## Kernels and bandwidth: the choice that decides everything

The Gaussian kernel is the usual default:

```
k(x,y) = exp( −||x − y||² / (2σ²) )
```

σ controls what "different" means. At both extremes MMD collapses:

- σ → 0: the kernel becomes the identity matrix, cross terms vanish, MMD² → 0.
- σ → ∞: the kernel becomes constant, all blocks equal, MMD² → 0.

So there is a peak in between. Measured on n = m = 1000, P = N(0,1), Q = N(1,1), median σ = 1.0625:

| σ multiplier | 0.1 | 0.25 | 0.5 | 1 | 2 | 4 | 10 |
|---|---|---|---|---|---|---|---|
| MMD²_b | 0.031890 | 0.074457 | 0.129163 | **0.167053** | 0.116626 | 0.044237 | 0.008139 |

The statistic changes by 20× across the sweep. **The bandwidth is part of the test statistic, not a
detail.**

The **median heuristic** sets σ to the median of pairwise distances in the pooled sample (excluding
zeros). It is cheap (the distances are needed anyway), scale-equivariant, and sits near the peak in
the experiment above. It is still a heuristic:

- Gretton et al. (2012) introduce it as a compromise between the two degenerate extremes and say
  the optimal choice is an open problem.
- Garreau et al. (2017) prove the median bandwidth is asymptotically normal and converges to a
  well-defined target, but also show it can be much too large when the two distributions are not
  well separated.
- Choosing σ on the same sample you test with invalidates the clean null distribution, because the
  kernel is then a function of the data. Use a held-out reference sample, or a multi-kernel
  (a sum of kernels over several bandwidths), or optimize σ on a separate split.

**Convention warning.** Write the kernel down before comparing numbers. In the `k(x,y) = f(δ(x,y)/ν)`
convention, Garreau's median heuristic is `ν = sqrt(median δ² / 2)`. If the Gaussian is written as
`exp(−δ²/(2σ²))`, that is `σ = ν = median δ / √2`, a factor √2 below the common
"σ = median distance" convention used by Gretton and by the numbers in this report.

## Cost, and how to scale it

The quadratic estimator needs an (n+m)² kernel matrix: time O(n²), memory O(n²). For n = 10⁴ that is
10⁸ entries (800 MB in float64); for n = 10⁶ it is 10¹² entries (8 TB). Monitoring windows are
usually small enough to afford it, but embeddings of a full day of traffic are not.

Ways out, in increasing order of cleverness:

- **Linear-time estimator** (Gretton 2012, Section 6): pair up the points, evaluate a per-pair MMD
  and average. O(n), asymptotically normal under both hypotheses, but noticeably less powerful.
- **Block / B-tests** (Zaremba et al.): average MMD over blocks of size b. b = 2 is the linear test,
  b = n the quadratic one; you dial power against cost.
- **Random Fourier features**: approximate the kernel with D random features
  `z(x) = sqrt(2/D) cos(ωᵀx + b)`, then MMD² ≈ ||mean z(X) − mean z(Y)||². Cost O(nD + D²) and a
  standard Euclidean test afterwards. For a Gaussian kernel, ω ~ N(0, I/σ²).
- **FastMMD**: an ensemble of circular discrepancies, computed with FFTs, O(n log n).
- **Interpretable features** (Jitkrittum et al. 2016): choose a few spatial or frequency locations
  that maximize a lower bound on test power; linear time and you can say *where* the distributions
  differ.

## MMD in a drift-monitoring stack

The standard recipe for multivariate drift:

1. **Represent** each raw record (text, image, tabular row) as a vector: raw features, PCA, an
   autoencoder, or the penultimate layer of the production model.
2. **Test** reference vs current window with MMD on that representation.
3. **Alarm** on the p-value and on the size of MMD², with persistence over windows.

What the sources say about that recipe:

- **Failing Loudly** (Rabanser et al. 2019) compare dimensionality-reduction methods (PCA,
  autoencoder, untrained autoencoder, classifier-based "black box shift detection") followed by
  univariate KS or multivariate MMD. Their MMD uses a squared-exponential kernel with σ set to the
  median distance over the aggregate sample, and a permutation p-value. Their main finding: the
  representation matters more than the two-sample test, and testing on the classifier's reduced
  representation is the strongest detector of shift.
- **Alibi Detect** ships `MMDDrift`: RBF kernel by default, σ from the median (TensorFlow/PyTorch
  backends) or mean (KeOps) pairwise distance of the reference data, a permutation test with
  `n_permutations = 100` and `p_val = 0.05`. It can preprocess with an untrained autoencoder or a
  classifier, exactly as Failing Loudly suggests.
- **Evidently** includes MMD among its embedding-drift methods and reports the practical downside:
  it is much slower than Euclidean or cosine distance, and its threshold is hard to interpret.

Pitfalls specific to monitoring:

- **p-value resolution.** 100 permutations cannot produce p below ~0.01. If you need 0.001, you
  need a thousand permutations, or an asymptotic threshold.
- **Significance is not importance.** With huge windows a harmless 1% shift is significant; with
  small windows a real shift is missed. Track the effect size (MMD² in kernel units, or an
  approximate scale-free version) next to the p-value.
- **Multiple windows and features.** Testing every feature, every hour, at α = 0.05 produces alarms
  by construction. Correct, or aggregate.
- **Dependence between windows.** Permutation is exact for exchangeable samples; consecutive production
  windows are autocorrelated. Block bootstrap or holdout calibration is safer.
- **Kernel on a rolling basis.** Recomputing σ per window makes the statistic jump for reasons that
  have nothing to do with drift. Fix σ on the reference, or use a multi-kernel.
- **MMD detects any difference**, including a change that does not hurt the model. Pair it with
  performance monitoring and with a slice view of which representation moved.

A defensible monitoring rule: fix the reference set and the representation; standardize with
reference statistics; use a multi-kernel or a reference-fixed median σ; compute MMD² and a
permutation p-value per window; alarm only when p is small **and** MMD² stays above a calibrated
quantile for k consecutive windows.

## Beyond two samples

The same object keeps showing up elsewhere:

- **GANs and generative models**: use MMD as the training loss or as a critic (MMD GAN,
  Demystifying MMD GANs). The bandwidth choice is again the main knob; the "Demystifying" paper
  shows how much of the reported GAN quality depends on it.
- **Domain adaptation**: minimize MMD between source and target representations (Deep Domain
  Confusion, DAN) so the features become domain-invariant.
- **Bayesian inference**: MMD-Bayes replaces the likelihood with an exponential of a negative MMD,
  giving a posterior robust to model misspecification.
- **Independence and change points**: HSIC is MMD between the joint and the product of marginals;
  MMD between consecutive windows detects change points.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Permutation test flow: compute the observed MMD squared on the pooled kernel matrix, then shuffle labels B times, then count how often a shuffled statistic is at least as large.">
<defs><marker id="r479d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Permutation test for a threshold</text>
<rect class="bxa" x="20" y="45" width="130" height="44" rx="6"/>
<text class="s" x="85" y="63" text-anchor="middle">pooled sample</text>
<text class="s" x="85" y="80" text-anchor="middle">n + m points</text>
<rect class="bxa" x="180" y="45" width="130" height="44" rx="6"/>
<text class="s" x="245" y="63" text-anchor="middle">kernel matrix K</text>
<text class="s" x="245" y="80" text-anchor="middle">(n + m)² entries</text>
<rect class="bxo" x="340" y="45" width="120" height="44" rx="6"/>
<text class="s" x="400" y="63" text-anchor="middle">observed</text>
<text class="s" x="400" y="80" text-anchor="middle">MMD² = 0.183</text>
<path class="ln" d="M150,67 H178" marker-end="url(#r479d3a)"/>
<path class="ln" d="M310,67 H338" marker-end="url(#r479d3a)"/>
<rect class="bx" x="180" y="125" width="130" height="44" rx="6"/>
<text class="s" x="245" y="143" text-anchor="middle">shuffle labels</text>
<text class="s" x="245" y="160" text-anchor="middle">× B times</text>
<rect class="bx" x="340" y="125" width="120" height="44" rx="6"/>
<text class="s" x="400" y="143" text-anchor="middle">null MMD²</text>
<text class="s" x="400" y="160" text-anchor="middle">B values</text>
<path class="ln dash" d="M245,125 V91" marker-end="url(#r479d3a)"/>
<path class="ln" d="M310,147 H338" marker-end="url(#r479d3a)"/>
<text class="mono" x="105" y="205">p = (1 + count(null ≥ observed)) / (B + 1)</text>
</svg>
<figcaption>Reshuffling labels simulates the null; the observed statistic is compared with that cloud.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Bar chart of MMD squared against bandwidth multiplier on a log-like scale: 0.032 at 0.1, 0.074 at 0.25, 0.129 at 0.5, 0.167 at 1, 0.117 at 2, 0.044 at 4 and 0.008 at 10.">
<text class="h" x="20" y="24">Bandwidth matters: MMD² vs σ</text>
<path class="ln" d="M28,60 V220 H470"/>
<text class="s m" x="28" y="50">MMD²</text>
<rect class="bxa" x="44" y="193" width="44" height="27"/>
<rect class="bxa" x="104" y="158" width="44" height="62"/>
<rect class="bxa" x="164" y="112" width="44" height="108"/>
<rect class="bxa" x="224" y="80" width="44" height="140"/>
<rect class="bxa" x="284" y="122" width="44" height="98"/>
<rect class="bxa" x="344" y="183" width="44" height="37"/>
<rect class="bxa" x="404" y="213" width="44" height="7"/>
<text class="s" x="66" y="238" text-anchor="middle">0.1</text>
<text class="s" x="126" y="238" text-anchor="middle">0.25</text>
<text class="s" x="186" y="238" text-anchor="middle">0.5</text>
<text class="s" x="246" y="238" text-anchor="middle">1</text>
<text class="s" x="306" y="238" text-anchor="middle">2</text>
<text class="s" x="366" y="238" text-anchor="middle">4</text>
<text class="s" x="426" y="238" text-anchor="middle">10</text>
<text class="s m" x="470" y="252" text-anchor="end">σ as a multiple of the median distance</text>
<text class="s" x="246" y="74" text-anchor="middle">0.167</text>
<path class="ln dash" d="M246,80 V220"/>
</svg>
<figcaption>The same data, seven bandwidths: the statistic peaks near the median heuristic and collapses at both ends.</figcaption>
</figure>

## Code from scratch

This is the core, verified against the table above (numpy only, seed 479):

```python
import numpy as np
rng = np.random.default_rng(479)
X, Y = rng.normal(0, 1, (200, 1)), rng.normal(1, 1, (200, 1))
Z = np.vstack([X, Y])
d = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
sigma = np.median(d[d > 0])                       # median heuristic
K = np.exp(-d**2 / (2 * sigma**2))
n = len(X)
Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
mmd2 = Kxx.mean() + Kyy.mean() - 2 * Kxy.mean()   # biased estimate
cnt = 0
for _ in range(1000):
    i = rng.permutation(len(Z)); a, b = i[:n], i[n:]
    s = K[np.ix_(a, a)].mean() + K[np.ix_(b, b)].mean() - 2 * K[np.ix_(a, b)].mean()
    cnt += s >= mmd2
print(sigma, mmd2, (1 + cnt) / 1001)              # 1.0422 0.18279 0.0010
```

Swap `mmd2` for the U-statistic (subtract the traces, divide by n(n−1)) to see it go negative under
the null.

## What I take away

- MMD is a distance between mean embeddings; with a characteristic kernel it is zero iff P = Q.
- The kernel trick makes it a sum of kernel averages: no density estimation.
- The biased estimator is nonnegative but biased; the unbiased one is centred but can be negative.
- The null is a weighted chi-square: skewed, kernel-dependent, often with mass below zero. Use a
  permutation test unless you have a good spectral approximation.
- σ is part of the statistic. Median heuristic is a reasonable default with no guarantee; fix it on
  the reference, or use several kernels.
- Quadratic cost is fine for monitoring windows, not for millions of rows; linear-time, RFF,
  FastMMD or interpretable features are the escape hatches.
- For drift, the representation matters more than the test. Pair MMD with an effect size, a fixed
  reference, and persistence over windows.

## Sources

- Gretton, Borgwardt, Rasch, Schölkopf, Smola (2012). *A Kernel Two-Sample Test.* JMLR 13:723–773.
  https://jmlr.csail.mit.edu/papers/volume13/gretton12a/gretton12a.pdf
- Gretton et al. (2006). *A Kernel Method for the Two-Sample-Problem.* arXiv:0805.2368
  https://arxiv.org/abs/0805.2368
- Muandet, Fukumizu, Sriperumbudur, Schölkopf (2017). *Kernel Mean Embedding of Distributions:
  A Review and Beyond.* arXiv:1605.09522 https://arxiv.org/abs/1605.09522
- Sejdinovic, Sriperumbudur, Gretton, Fukumizu (2013). *Equivalence of distance-based and
  RKHS-based statistics in hypothesis testing.* arXiv:1207.6076 https://arxiv.org/abs/1207.6076
- Garreau, Jitkrittum, Kanagawa (2017). *Large sample analysis of the median heuristic.*
  arXiv:1707.07269 https://arxiv.org/abs/1707.07269
- Sutherland, Tung, Strathmann, De, Ramdas (2016). *Generative Models and Model Criticism via
  Optimized Maximum Mean Discrepancy.* arXiv:1611.04488 https://arxiv.org/abs/1611.04488
- Jitkrittum, Szabó, Chwialkowski, Gretton (2016). *Interpretable Distribution Features with
  Maximum Testing Power.* arXiv:1605.06796 https://arxiv.org/abs/1605.06796
- Zhao, Meng (2015). *FastMMD: Ensemble of Circular Discrepancy for Efficient Two-Sample Test.*
  arXiv:1405.2664 https://arxiv.org/abs/1405.2664
- Ramdas, Reddi, Póczos, Singh, Wasserman (2014). *On the Decreasing Power of Kernel and Distance
  Based Nonparametric Hypothesis Tests in High Dimensions.* arXiv:1411.6314
  https://arxiv.org/abs/1411.6314
- Binkowski, Sutherland, Arbel, Gretton (2018). *Demystifying MMD GANs.* arXiv:1801.01401
  https://arxiv.org/abs/1801.01401
- Li, Chang, Cheng, Yang, Su (2017). *MMD GAN: Towards Deeper Understanding of Moment Matching
  Network.* arXiv:1705.08584 https://arxiv.org/abs/1705.08584
- Rabanser, Günnemann, Lipton (2019). *Failing Loudly: An Empirical Study of Methods for Detecting
  Dataset Shift.* arXiv:1810.11953 https://arxiv.org/abs/1810.11953
- Chérief-Abdellatif, Alquier (2019). *MMD-Bayes: Robust Bayesian Estimation via Maximum Mean
  Discrepancy.* arXiv:1909.13339 https://arxiv.org/abs/1909.13339
- Long, Cao, Wang, Jordan (2015). *Learning Transferable Features with Deep Adaptation Networks.*
  arXiv:1502.02791 https://arxiv.org/abs/1502.02791
- Tzeng, Hoffman, Zhang, Saenko, Darrell (2014). *Deep Domain Confusion: Maximizing for Domain
  Invariance.* arXiv:1412.3474 https://arxiv.org/abs/1412.3474
- Alibi Detect `MMDDrift` source and docs (SeldonIO/alibi-detect, `alibi_detect/cd/mmd.py`).
  https://github.com/SeldonIO/alibi-detect
- Evidently AI, data drift documentation and embedding-drift blog. https://www.evidentlyai.com
