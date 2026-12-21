# k-Nearest Neighbors

k-NN keeps every training example and answers each query by looking at the closest ones. It is the simplest non-parametric predictor, a strong tabular baseline, and the mental model behind vector search, recommendation and anomaly detection.

## Ask your neighbors

Given labelled data `(x_1, y_1), ..., (x_n, y_n)` and a query `x`:

1. Compute a distance `d(x, x_i)` to every stored point.
2. Keep the `k` points with the smallest distances.
3. For classification, vote their labels. For regression, average their `y` values.

With `k = 1` this is the nearest-neighbor rule: copy the label of the closest example. Its decision regions are the Voronoi cells of the training points, one territory per example. With `k > 1` the boundary is decided by a local vote instead of a single point, so it is smoother and less sensitive to one noisy label.

There is no parameter vector to learn. The "model" is the dataset itself, plus the choices you made around it: the distance, the scaling, `k`, and the weighting.

## The lazy learning paradigm

An **eager** learner does its work at fit time: it compresses the data into parameters (weights, splits, support vectors) and can then throw the data away. A **lazy** learner defers that work: it stores the instances and generalizes only when a query arrives. The name comes from the lazy-learning family described by Aha (1997): no explicit abstraction step, and the cost moves from training to prediction.

The trade is visible in the complexity:

- Fit: `O(1)` beyond copying the data (or `O(n log n)` if you build an index).
- Memory: `O(n d)`, because all points and labels stay around.
- Query: `O(n d)` with brute force, because every stored point needs a distance.
- Adding new data: free. Removing data: free. Retraining: not needed.

That makes k-NN attractive when the target is local and complex, `n` is modest, and the data keeps changing. It is a poor fit when you need fast repeated predictions, a small artifact, or an explanation in terms of a few learned coefficients. The line is blurry in practice: building a kd-tree or HNSW index is eager preprocessing, and a k-NN graph is the backbone of many "lazy" pipelines.

## Feature space and distance

Each example is a point in `d`-dimensional feature space. The distance function decides what "similar" means, so it is a modelling choice, not a detail. A proper metric is non-negative, zero only for identical points, symmetric, and obeys the triangle inequality.

Common choices:

- **Euclidean (L2):** `sqrt(sum (a_i - b_i)^2)`. The default for continuous features.
- **Manhattan (L1):** `sum |a_i - b_i|`. Less sensitive to a single large coordinate difference.
- **Minkowski (Lp):** `(sum |a_i - b_i|^p)^(1/p)`. `p = 1` is Manhattan, `p = 2` Euclidean, `p → ∞` Chebyshev (`max |a_i - b_i|`).
- **Cosine:** `1 - (a · b) / (||a|| ||b||)`. It ignores magnitude, which suits text embeddings. On unit vectors, squared Euclidean distance is `2 (1 - cos)`, so the two rank neighbours the same way.
- **Mahalanobis:** `sqrt((a - b)^T S^-1 (a - b))` with `S` the covariance. It removes correlation and scale between features.
- **Hamming:** the number of positions that differ. For categories, strings and bit vectors.
- **Jaccard:** `1 - |A ∩ B| / |A ∪ B|`. For sets and binary presence vectors.
- **Edit distance:** for sequences such as DNA or tokens.

Two gotchas. First, `p < 1` is not a metric (the triangle inequality fails), but fractional norms are sometimes used in high dimensions because they concentrate less. Second, with an Lp metric on unscaled features, a feature measured in the thousands silently outweighs a feature measured in the single digits.

## Feature scaling

Standardization maps each feature to mean 0 and standard deviation 1: `z = (x - mean) / std`. Min-max scaling maps it to `[0, 1]`. A robust scaler uses the median and interquartile range when outliers are present.

Two rules:

- Scale before any distance-based method: k-NN, k-means, SVM with RBF kernels, PCA, LOF.
- Fit the scaler on training data only, then apply it to validation and test data. Fitting on everything leaks information about the test set into the model, and the leak is easy to miss because it lives in the preprocessing step. A `Pipeline` keeps the fit inside each cross-validation fold.

Categorical features need encoding first, and the encoding should match the metric: one-hot with Euclidean or cosine, ordinal codes only when the order is real, Hamming or Jaccard for sets of tokens.

## Classification voting

Majority vote over the `k` labels is the standard rule. It estimates the local posterior: `P(y | x) ≈ (number of neighbors of class y) / k`. That fraction is also a usable confidence score, though it is coarse and saturates at 1.

Ties are real. An odd `k` avoids ties only when there are two classes; with many classes, a tie is still possible. Break it by summed distance, by class prior, or by a deterministic label order.

Class imbalance is the other failure mode: in a neighborhood that is genuinely mixed, the majority class wins almost every vote. Inverse-distance weights, class priors, thresholding, or resampling all push back.

## Choosing k

`k` is the bias-variance dial:

- `k = 1`: zero training error, jagged boundary, high variance. A single mislabeled point carves its own region.
- `k = n`: every prediction is the global majority class, maximum bias, zero variance.
- In between: less noise, more smoothing. The best value is usually found by cross-validation on a stratified split, often searching `{3, 5, 7, 11, 15, ...}`.

Rules of thumb are starting points, not answers: odd `k` for binary problems, `k ≈ sqrt(n)` as folklore, and larger `k` as `n` grows so the neighborhood still holds a meaningful fraction of the data.

What theory says:

- Let `R*` be the Bayes error. For `M` classes, the asymptotic 1-NN error `R` satisfies `R* ≤ R ≤ R* (2 - M R* / (M - 1))`. For two classes the upper bound is `2 R* (1 - R*)`, which is at most `2 R*`: 1-NN is never worse than twice Bayes asymptotically.
- k-NN is **universally consistent**, meaning its error converges to Bayes error for any distribution, when `k → ∞` and `k / n → 0` (Stone, 1977). The neighborhood must grow but stay local.
- For regression with smooth targets, the optimal `k` grows like `n^(4 / (d + 4))`. The exponent is a warning: more dimensions demand much larger `k`, and the neighborhood is no longer local.

## Weighted KNN

Uniform voting treats the nearest neighbor and the k-th neighbor as equally important. Weighting fixes that:

- **Inverse distance:** `w_i = 1 / d_i`. Simple and scale-free.
- **Dudani's linear weights:** `w_i = (d_k - d_i) / (d_k - d_1)`, giving the nearest weight 1 and the farthest weight 0.
- **Kernel weights:** `w_i = exp(-d_i^2 / (2 sigma^2))`, a Gaussian window.

Then classify by the largest summed weight per class, or regress with `sum w_i y_i / sum w_i`.

Zero distance needs a rule: in scikit-learn, `weights='distance'` gives every zero-distance neighbor weight 1 and all others weight 0, so exact duplicates decide the prediction.

Weighting helps near boundaries and with uneven density, but it adds a choice and it can overfit: one very close noisy point can dominate the vote.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Five neighbors on a distance line: two oranges at distance 0.5 and 0.8, three apples at 3, 4 and 5. Uniform voting picks apple 3 to 2. Inverse-distance weights give orange 3.25 against apple 0.78, so orange wins.">
<text class="h" x="20" y="22">Distance weights beat head count</text>
<circle class="fa" cx="300" cy="17" r="5"/>
<text class="s" x="310" y="21">apple</text>
<rect class="bxo" x="365" y="11" width="10" height="10"/>
<text class="s" x="380" y="21">orange</text>
<path class="ln" d="M50,64 H420"/>
<line class="gr" x1="50" y1="60" x2="50" y2="68"/>
<line class="gr" x1="120" y1="60" x2="120" y2="68"/>
<line class="gr" x1="190" y1="60" x2="190" y2="68"/>
<line class="gr" x1="260" y1="60" x2="260" y2="68"/>
<line class="gr" x1="330" y1="60" x2="330" y2="68"/>
<line class="gr" x1="400" y1="60" x2="400" y2="68"/>
<text class="s m" x="50" y="84" text-anchor="middle">0</text>
<text class="s m" x="120" y="84" text-anchor="middle">1</text>
<text class="s m" x="190" y="84" text-anchor="middle">2</text>
<text class="s m" x="260" y="84" text-anchor="middle">3</text>
<text class="s m" x="330" y="84" text-anchor="middle">4</text>
<text class="s m" x="400" y="84" text-anchor="middle">5</text>
<text class="s m" x="235" y="102" text-anchor="middle">distance to the query</text>
<rect class="bxo" x="79" y="58" width="12" height="12"/>
<rect class="bxo" x="100" y="58" width="12" height="12"/>
<circle class="fa" cx="260" cy="64" r="6"/>
<circle class="fa" cx="330" cy="64" r="6"/>
<circle class="fa" cx="400" cy="64" r="6"/>
<text class="s" x="20" y="133">uniform</text>
<rect class="bxa" x="100" y="118" width="90" height="20"/>
<text class="s" x="196" y="133">3</text>
<rect class="bxo" x="100" y="144" width="60" height="20"/>
<text class="s" x="166" y="159">2</text>
<text class="s" x="20" y="199">1 / d</text>
<rect class="bxa" x="100" y="184" width="23.5" height="20"/>
<text class="s" x="129" y="199">0.78</text>
<rect class="bxo" x="100" y="210" width="97.5" height="20"/>
<text class="s" x="203" y="225">3.25</text>
<text class="s m" x="20" y="250">same five neighbors, different weights</text>
</svg>
<figcaption>The three apples outnumber the two oranges, but the oranges sit much closer: inverse-distance weights flip the winner.</figcaption>
</figure>

## KNN regression and imputation

For regression, average the neighbors' targets (or take their median for robustness), with or without weights. Predictions are piecewise constant with uniform weights and piecewise smooth with distance weights; either way the function is discontinuous at cell boundaries.

The same machinery fills missing values: `KNNImputer` replaces a missing entry with the mean of that feature over the `k` nearest complete rows. It preserves local structure better than a global mean, at the cost of a distance computation per missing cell.

## The curse of dimensionality

The neighborhood argument assumes that nearby points are similar. As dimension grows, that assumption weakens fast.

- **Volume.** To capture a fraction `f` of uniformly distributed data, a cube needs edge length `f^(1/d)`. For `f = 0.1`: 10% of the axis in 1D, 32% in 2D, 79% in 10D. By ten features, a "local" neighborhood spans most of every axis.
- **Concentration.** For many distributions, the spread of distances shrinks relative to their size: `(D_max - D_min) / D_min → 0` as `d → ∞` (Beyer et al., 1999). Nearest and farthest neighbors become almost equally far, so the ranking that k-NN depends on carries little signal.
- **Norm choice.** Aggarwal, Hinneburg and Keim (2001) showed that fractional norms (`p < 1`) concentrate less and can behave better than L2 in high dimensions, even though they are not metrics.
- **Uninformative features.** Every irrelevant coordinate adds noise to every distance. Feature selection, PCA or UMAP before k-NN is often the difference between working and not.

Theory is asymptotic and distribution-free; practice is blunter. k-NN on raw features starts to struggle around 20 dimensions and is usually hopeless past 50. The usual fix is not a better neighbor search but a better representation.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A curve of relative contrast against dimension. At low dimension the nearest and farthest neighbors differ a lot; as dimension grows to 100 the curve falls toward zero and the two distances become alike.">
<text class="h" x="20" y="22">Nearest and farthest look alike in high d</text>
<path class="ln" d="M60,200 H420"/>
<path class="ln" d="M60,200 V40"/>
<text class="s m" x="60" y="218" text-anchor="middle">1</text>
<text class="s m" x="420" y="218" text-anchor="middle">100</text>
<text class="s m" x="240" y="236" text-anchor="middle">dimensions d</text>
<text class="s m" x="52" y="204" text-anchor="end">0</text>
<text class="s m" x="52" y="44" text-anchor="end">1</text>
<text class="s m" x="64" y="32">relative contrast</text>
<path class="la" d="M60,60 C110,100 150,145 200,162 C260,178 350,188 420,191"/>
<line class="gr dash" x1="91" y1="200" x2="91" y2="131"/>
<circle class="fa" cx="91" cy="131" r="4"/>
<text class="s m" x="91" y="218" text-anchor="middle">10</text>
<text class="s m" x="200" y="120">distances bunch up</text>
</svg>
<figcaption>As dimension grows, the gap between the nearest and the farthest neighbor shrinks relative to the distances themselves.</figcaption>
</figure>

## Making it fast

Brute force computes `n` distances of cost `d` each: `O(n d)` per query. That is fine for thousands of rows and hopeless for millions.

- **kd-tree** (Bentley, 1975): recursively split space with axis-aligned cuts. Query time averages `O(d log n)` when `d` is small, but bounding boxes stop pruning as dimension rises, and it degrades toward brute force.
- **Ball tree**: split with hyperspheres instead of boxes. Better in moderate dimension and usable with non-Euclidean metrics.
- **LSH**: hash points so that nearby points collide with high probability. Fast, probabilistic, tunable recall.
- **HNSW** (Malkov and Yashunin, 2020): a multilayer navigable small-world graph. Greedy descent finds neighbors in roughly logarithmic time with high recall, which is why it dominates vector databases.
- **FAISS** (Johnson, Douze and Jégou, 2019): GPU and quantized indexes, including IVF (coarse cells) plus product quantization (compressed residuals).

Approximate indexes trade recall for speed. Measure recall@k on your own data before trusting one.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A kd-tree with a root split on x1 at 160, then x2 splits at 140 and 100, then x1 at 220. A query follows one path down the tree; the boxes it does not need are pruned.">
<text class="h" x="20" y="22">kd-tree: one path down, the rest pruned</text>
<defs><marker id="r151kda" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="190" y="36" width="100" height="30" rx="5"/>
<text class="s mono" x="240" y="56" text-anchor="middle">x1 ≤ 160</text>
<rect class="bx dash" x="70" y="106" width="100" height="30" rx="5"/>
<text class="s mono" x="120" y="126" text-anchor="middle">x2 ≤ 140</text>
<rect class="bxa" x="310" y="106" width="100" height="30" rx="5"/>
<text class="s mono" x="360" y="126" text-anchor="middle">x2 ≤ 100</text>
<rect class="bx dash" x="20" y="176" width="80" height="26" rx="5"/>
<text class="s" x="60" y="194" text-anchor="middle">prune</text>
<rect class="bx dash" x="120" y="176" width="80" height="26" rx="5"/>
<text class="s" x="160" y="194" text-anchor="middle">prune</text>
<rect class="bxa" x="250" y="176" width="90" height="26" rx="5"/>
<text class="s mono" x="295" y="194" text-anchor="middle">x1 ≤ 220</text>
<rect class="bx dash" x="360" y="176" width="90" height="26" rx="5"/>
<text class="s" x="405" y="194" text-anchor="middle">prune</text>
<rect class="bxo" x="230" y="236" width="90" height="26" rx="5"/>
<text class="s" x="275" y="254" text-anchor="middle">query: visit</text>
<rect class="bx dash" x="330" y="236" width="90" height="26" rx="5"/>
<text class="s" x="375" y="254" text-anchor="middle">prune</text>
<path class="ln" d="M240,66 V86 H120 V106" marker-end="url(#r151kda)"/>
<path class="ln" d="M240,66 V86 H360 V106" marker-end="url(#r151kda)"/>
<path class="ln" d="M120,136 V156 H60 V176" marker-end="url(#r151kda)"/>
<path class="ln" d="M120,136 V156 H160 V176" marker-end="url(#r151kda)"/>
<path class="ln" d="M360,136 V156 H295 V176" marker-end="url(#r151kda)"/>
<path class="ln" d="M360,136 V156 H405 V176" marker-end="url(#r151kda)"/>
<path class="ln" d="M295,202 V218 H275 V236" marker-end="url(#r151kda)"/>
<path class="ln" d="M295,202 V218 H375 V236" marker-end="url(#r151kda)"/>
</svg>
<figcaption>A query descends one branch per level; sibling subtrees are skipped whenever their box cannot beat the current best distance.</figcaption>
</figure>

## When to use it

It wins when:

- `n` is small or medium and `d` is low.
- Features are numeric, scaled, and the boundary is nonlinear or unknown.
- You want a baseline in minutes, or the data changes constantly.
- You need multiclass predictions without extra machinery.
- You are already doing retrieval: embeddings plus ANN is k-NN at scale.

It loses when:

- `d` is large and the features are raw (text, pixels, wide sparse matrices).
- `n` is huge and predictions must be fast (unless an ANN index is acceptable).
- Classes are heavily imbalanced.
- Data types are mixed and no sensible metric exists.
- Labels are noisy and `k` is small.

Known appearances: recommender systems (user-item neighbors), image and document retrieval, anomaly detection (LOF is built on k-NN distances), missing-value imputation, clustering (k-NN graphs, DBSCAN neighborhoods), and the classic tabular baseline.

## References

- Fix, E. and Hodges, J. L. (1951). *Discriminatory Analysis: Nonparametric Discrimination: Consistency Properties.* USAF School of Aviation Medicine.
- Cover, T. M. and Hart, P. E. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory* 13(1), 21-27.
- Stone, C. J. (1977). Consistent nonparametric regression. *Annals of Statistics* 5(4), 595-645.
- Bentley, J. L. (1975). Multidimensional binary search trees used for associative searching. *Communications of the ACM* 18(9), 509-517.
- Dudani, S. A. (1976). The distance-weighted k-nearest-neighbor rule. *IEEE Transactions on Systems, Man, and Cybernetics* 6(4), 325-327.
- Aha, D. W., Kibler, D. and Albert, M. K. (1991). Instance-based learning algorithms. *Machine Learning* 6, 37-66.
- Aha, D. W. (1997). Lazy learning. *Artificial Intelligence* 97(1-2), 1-4.
- Beyer, K., Goldstein, J., Ramakrishnan, R. and Shaft, U. (1999). When is "nearest neighbor" meaningful? *ICDT*, 217-235.
- Aggarwal, C. C., Hinneburg, A. and Keim, D. A. (2001). On the surprising behavior of distance metrics in high dimensional space. *ICDT*, 420-434.
- Malkov, Y. A. and Yashunin, D. A. (2020). Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs. *IEEE TPAMI* 42(4), 824-836. https://arxiv.org/abs/1603.09320
- Johnson, J., Douze, M. and Jégou, H. (2019). Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*. https://arxiv.org/abs/1702.08734
- scikit-learn developers. *Nearest Neighbors* user guide. https://scikit-learn.org/stable/modules/neighbors.html
