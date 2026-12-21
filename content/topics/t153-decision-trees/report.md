# Decision trees

A decision tree is a flowchart that learns its questions from data. Each internal node tests one feature against one threshold, each branch is an answer, and each leaf returns a prediction. That is the whole model: a recursive partition of the feature space into axis-aligned boxes, with one constant prediction per box.

These notes go deeper than the short page. They cover where the idea came from, how CART actually searches for a split, how the impurity scores are defined and compared, and why a single tree is the raw material for every forest and boosted model.

## The Game of Twenty Questions

The childhood game is the right mental model. One player thinks of something; the other asks yes-or-no questions and narrows the possibilities. A good question halves the remaining candidates. A bad question barely removes any.

A decision tree is a stored strategy for that game:

- every internal node is one yes/no question about one feature (`color > 5?`, `texture = 1?`);
- every edge is the answer (`yes` / `no`);
- every leaf is a guess (a class label, or a number for regression).

With M possible answers, a perfectly balanced binary strategy needs about log₂ M questions. That is the information-theoretic floor, and it is why entropy shows up below. But a tree does not have to be balanced: it can be deep on one side and shallow on the other, depending on where the data actually is.

The game view also explains the central computational fact. Building the *best* tree is a hard combinatorial problem: Hyafil and Rivest proved in 1976 that constructing an optimal binary decision tree is NP-complete, even under fairly simple cost definitions ([Hyafil & Rivest, 1976](https://doi.org/10.1016/0020-0190(76)90095-8)). Real algorithms therefore play the game greedily, one good question at a time.

A short lineage, because the design choices still echo:

| Year | Method | Contribution |
|---|---|---|
| 1963 | AID (Morgan & Sonquist) | first regression tree: recursive binary splits, greedy sum-of-squares search ([JASA 58:415–434](https://doi.org/10.1080/01621459.1963.10500855)) |
| 1972 | THAID (Messenger & Mandell) | first classification tree, splits to maximize modal-category counts |
| 1980 | CHAID (Kass) | chi-square-based multiway splits for categorical targets ([JRSS C 29:119–127](https://doi.org/10.2307/2986296)) |
| 1984 | CART (Breiman, Friedman, Olshen, Stone) | binary splits, Gini, cost-complexity pruning, surrogates, a complete theory ([CRC](https://doi.org/10.1201/9781315139470)) |
| 1986 | ID3 (Quinlan) | information gain, multiway categorical splits ([Machine Learning 1:81–106](https://doi.org/10.1007/BF00116251)) |
| 1993 | C4.5 (Quinlan) | gain ratio, continuous thresholds, missing-value routing, pruning ([Morgan Kaufmann](https://doi.org/10.1016/C2009-0-27846-9)) |

Wei-Yin Loh's retrospective traces this line from AID to the modern era ([Loh, 2014](https://doi.org/10.1111/insr.12016)).

## A Tiny Fruit Stand

The running example is deliberately small: six fruits, three features, three classes.

| Fruit | Color (0–10) | Diameter (cm) | Texture (0 smooth, 1 bumpy) | Label |
|---|---:|---:|---:|---|
| 1 | 8 | 7.0 | 0 | Apple |
| 2 | 3 | 6.5 | 1 | Orange |
| 3 | 7 | 7.2 | 0 | Apple |
| 4 | 2 | 5.0 | 0 | Lemon |
| 5 | 4 | 6.8 | 1 | Orange |
| 6 | 1 | 4.5 | 0 | Lemon |

A hand-built tree:

```text
color > 5?
├── yes → Apple   (fruits 1, 3)
└── no  → texture = 1?
          ├── yes → Orange  (fruits 2, 5)
          └── no  → Lemon   (fruits 4, 6)
```

Three questions, six fruits, every leaf pure. The same tree can be read three ways:

1. **As rules:** `if color > 5 then Apple; elif texture = 1 then Orange; else Lemon`.
2. **As a partition:** the color–texture plane is cut into three rectangles (a vertical cut at color 5, then a horizontal cut on the left side only).
3. **As a lookup table:** each leaf stores the majority label of its training rows.

The interesting question is not "can a tree fit six fruits" (any tree can). It is "which question first, and which threshold?" That is what the next sections answer.

## The CART Algorithm — Greedy and Proud of It

CART (Classification And Regression Trees) is the algorithm behind scikit-learn's `DecisionTreeClassifier` and `DecisionTreeRegressor`. The 1984 book by Breiman, Friedman, Olshen and Stone is the reference; the modern scikit-learn guide describes the same procedure ([scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)).

CART has four defining choices:

1. **Binary splits only.** Every question divides a node into exactly two children, even for categorical features. Binary splits fragment data more slowly than multiway splits, and repeating a feature at different depths can recreate a multiway split when needed ([Steinberg, 2009](https://doi.org/10.1201/9781420089653-17)).
2. **Greedy top-down search.** At each node, evaluate all candidate splits and keep the one that minimizes weighted child impurity. Never revisit an ancestor's choice.
3. **Grow first, prune later.** Let the tree become too large, then cut it back with cost-complexity pruning.
4. **A reusable toolkit.** Surrogate splits for missing values, variable importance, and a pruning path all fall out of the same fit.

The core loop, in words:

```text
grow(D, depth):
    if stop(D, depth): return leaf(majority(D))     # or mean(D)
    (j, t) = argmin over features j and thresholds t of
             (n_L/n)·I(D_L) + (n_R/n)·I(D_R)
    D_L, D_R = split(D, j, t)
    return node(j, t, grow(D_L, depth+1), grow(D_R, depth+1))
```

"Greedy" means the algorithm only ever looks one level ahead. It does not ask whether a mediocre split now would enable a great split two levels down. That looks short-sighted, and it is, but it is also the only tractable option: the globally optimal tree is NP-hard ([Hyafil & Rivest, 1976](https://doi.org/10.1016/0020-0190(76)90095-8)). Every tree you train is a good approximation, not the optimum.

Greediness has a sharp consequence: the root split casts a long shadow. If two candidate roots score 0.334 and 0.331, a handful of changed samples can flip the winner. Different root, different child subsets, different everything below. Breiman later named this instability and showed it is exactly what makes ensembles work ([Breiman, 1996](https://doi.org/10.1214/aos/1032181158)).

Growth has to stop somewhere. The usual brakes:

- **Pre-pruning** (stop early): `max_depth`, `min_samples_split`, `min_samples_leaf`, `min_impurity_decrease`, `max_leaf_nodes`.
- **Post-pruning** (cut back): minimal cost-complexity pruning, `ccp_alpha` in scikit-learn.

Cost-complexity pruning scores a subtree T with

```text
R_α(T) = R(T) + α·|T|
```

where `R(T)` is the (weighted) impurity of the leaves, `|T|` is the number of leaves, and `α ≥ 0` is the price of one extra leaf. For each node, the *effective alpha* at which it is worth collapsing is

```text
α_eff(t) = (R(t) − R(T_t)) / (|T_t| − 1)
```

The weakest link (smallest α_eff) is pruned first, and the process repeats. `cost_complexity_pruning_path` returns the whole menu of alphas; cross-validation picks one. This is the post-pruning method described in CART chapter 3 and exposed as `ccp_alpha` in scikit-learn.

## Recursive binary splitting

The name for what the tree does to the data: split, then split each part, then split those parts. Each call gets a subset of rows and a depth. The feature space is carved into rectangles, and a new row is routed by comparisons until it lands in one.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="The CART recursion: a node with data D and depth d checks whether to stop. If yes it becomes a leaf holding the majority class or mean. If no it scans every feature and threshold, scores each candidate by weighted child impurity, keeps the best split, and recurses on both children.">
<defs><marker id="r153a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="14" width="180" height="38" rx="5"/>
<text x="240" y="38" text-anchor="middle">node: data D, depth d</text>
<path class="ln" d="M240,52 V76" marker-end="url(#r153a)"/>
<rect class="bxa" x="150" y="78" width="180" height="38" rx="5"/>
<text x="240" y="102" text-anchor="middle">stop? pure, small, deep</text>
<path class="ln" d="M150,97 L112,136" marker-end="url(#r153a)"/>
<text class="s m" x="128" y="120" text-anchor="end">yes</text>
<rect class="bxo" x="20" y="138" width="150" height="48" rx="5"/>
<text x="95" y="158" text-anchor="middle">leaf</text>
<text class="s m" x="95" y="174" text-anchor="middle">majority class or mean</text>
<path class="ln" d="M240,116 V138" marker-end="url(#r153a)"/>
<text class="s m" x="250" y="132">no</text>
<rect class="bx" x="120" y="140" width="240" height="38" rx="5"/>
<text x="240" y="164" text-anchor="middle">scan every feature j, threshold t</text>
<path class="ln" d="M240,178 V202" marker-end="url(#r153a)"/>
<rect class="bx" x="120" y="204" width="240" height="38" rx="5"/>
<text x="240" y="228" text-anchor="middle">score = weighted child impurity</text>
<path class="ln" d="M240,242 V266" marker-end="url(#r153a)"/>
<rect class="bxa" x="120" y="268" width="240" height="38" rx="5"/>
<text x="240" y="292" text-anchor="middle">keep best (j, t), split D</text>
<path class="ln" d="M180,306 L135,318" marker-end="url(#r153a)"/>
<path class="ln" d="M300,306 L345,318" marker-end="url(#r153a)"/>
<rect class="bx" x="60" y="320" width="150" height="32" rx="5"/>
<text x="135" y="340" text-anchor="middle">recurse left</text>
<rect class="bx" x="270" y="320" width="150" height="32" rx="5"/>
<text x="345" y="340" text-anchor="middle">recurse right</text>
</svg>
<figcaption>CART in one picture: stop or scan, score, keep the best, and repeat on both children.</figcaption>
</figure>

The details that matter in practice:

- **Leaves are constants.** Classification leaves store class proportions (and predict the majority or the argmax); regression leaves store the mean. That is why a tree is a piecewise-constant function.
- **Depth buys complexity exponentially.** At depth d there are at most 2^d nodes. Depth 5 is at most 32 leaves; depth 20 is over a million. `max_depth` is therefore the bluntest, strongest regularizer.
- **Classification and regression share the skeleton.** Only the impurity changes: Gini or entropy for classes, MSE (variance) for numbers. scikit-learn also offers MAE and Poisson deviance for regression.
- **Multi-output trees** average the impurity reduction over outputs.
- **Prediction is cheap:** one comparison per level, O(depth), independent of the number of features.

## Feature and threshold scanning

At a node with n rows and m features, CART has to answer: which `(j, t)` pair? The naive count is infinite because t is real, but almost all thresholds are equivalent.

For a numeric feature, sort its values. A threshold anywhere between two adjacent distinct values routes exactly the same rows, so there are only n−1 distinct splits. The convention is the midpoint:

```text
t_k = (x_(k) + x_(k+1)) / 2      for k = 1 … n−1
```

Testing `x ≤ x_(k)` instead of the midpoint gives the same partition and avoids floating-point edge cases. Many implementations (including scikit-learn's `splitter='best'`) describe the candidates as midpoints between sorted distinct values.

The scan is cheap if done right:

1. sort the feature once: O(n log n);
2. sweep the threshold left to right, moving one row from the right child to the left child and updating class counts incrementally: O(n) for all thresholds;
3. keep the threshold with the best score.

Doing it naively (recompute both children for every threshold) costs O(n²) per feature. The incremental sweep is the difference between a usable and an unusable tree. At a node the total cost is O(m·n log n); summing over nodes gives O(m·n² log n) in the worst case for a balanced tree, or O(m·n log n) with presorting/caching tricks ([scikit-learn: Complexity](https://scikit-learn.org/stable/modules/tree.html#complexity)).

Categorical features are messier:

- **Multiway (ID3/C4.5):** one branch per category. Simple, but fragments data and rewards high cardinality.
- **Binary subsets (CART):** every unordered partition of k categories, 2^(k−1)−1 candidates. For two classes, CART can order categories by the proportion of class 1 and scan only k−1 contiguous splits ([Hastie, Tibshirani & Friedman, 2009](https://hastie.su.domains/ElemStatLearn/)). For many classes the subset search is the expensive part, and the twoing criterion is a cheaper alternative.
- **Encoded (scikit-learn):** `DecisionTreeClassifier` needs numbers, so one-hot or ordinal encode first. One-hot with 50 categories makes 50 binary columns; ordinal encoding invents an order the tree will use.

Ties are common, because impurity only depends on the class counts on each side, not on the exact threshold. scikit-learn keeps the first candidate it sees and visits features in a random order (`random_state` makes that repeatable), so two runs can produce different but equally good trees.

Other split-finding strategies trade exactness for speed:

- `splitter='random'` samples one random threshold per feature (Extra Trees);
- histogram methods (LightGBM, XGBoost's `hist`) bucket values and scan bucket boundaries, which is much faster on large data;
- approximate splits and feature subsampling are standard in ensembles.

## Split quality metrics

Write the impurity of a node as I(node). A candidate split gives

```text
ΔI = I(parent) − (n_L/n)·I(left) − (n_R/n)·I(right)
```

The parent term is the same for every candidate, so maximizing gain is the same as minimizing the size-weighted child impurity. That weighted sum is the `G(Q_m, θ)` in scikit-learn's formulation.

What makes a good impurity function?

- I = 0 when the node is pure;
- I is maximal when the classes are uniform;
- I is concave, so mixing two piles never scores better than the average of the piles;
- I is symmetric in the class labels.

The three classic classification criteria:

| Criterion | Formula (K classes) | Max (binary) | Used by |
|---|---|---:|---|
| Misclassification error | 1 − max p_k | 0.5 | pruning only |
| Gini impurity | 1 − Σ p_k² | 0.5 | CART, default in scikit-learn |
| Entropy | −Σ p_k log₂ p_k | 1 bit | ID3, C4.5, `criterion='entropy'` |

The misclassification error is a poor split criterion: it is piecewise linear and flat in regions where the class mix changes but the majority does not. Many candidate splits tie at the same error, so it gives the search no gradient. It is fine for pruning, where you only compare finished subtrees.

Gini and entropy are both strictly concave, which is why they behave almost identically. The Gini impurity of a node has a clean probabilistic reading: draw two rows at random *with replacement*; the chance they have different labels is

```text
P(different) = 1 − Σ p_k²
```

For regression, the impurity is the variance around the node mean:

```text
I(node) = (1/n) Σ (y_i − ȳ)²
```

so minimizing weighted child MSE is exactly maximizing variance reduction. MAE (predicting the median) and Poisson deviance are robust alternatives.

## Measuring Mess: Gini Impurity

```text
Gini = 1 − Σ p_k² = Σ p_k(1 − p_k)
```

It is 0 for a pure node and (K−1)/K at the uniform mix. For two classes with p the share of one, it is the parabola 2p(1−p), peaking at 0.5 when p = 0.5.

Worked on the fruit stand:

```text
Root (2 A, 2 O, 2 L):  p = (1/3, 1/3, 1/3)
Gini = 1 − 3·(1/3)² = 1 − 1/3 = 0.667

Split color > 5:
  left  (A, A):        Gini = 1 − 1² = 0
  right (O, L, O, L):  Gini = 1 − 2·(1/2)² = 0.5
  weighted: (2/6)·0 + (4/6)·0.5 = 0.333

Gain = 0.667 − 0.333 = 0.334
```

The other candidate splits from the scan score: color 1.5 → 0.533, 2.5 → 0.333, 3.5 → 0.444, 5.5 → 0.333, 7.5 → 0.533, texture 0.5 → 0.333. Three candidates tie for best, which is typical on tiny data.

Two naming traps:

- **The Gini impurity is not the Gini coefficient.** The inequality coefficient (0 = equal incomes, 1 = one person owns everything) is a different statistic. The impurity 1 − Σp² is the complement of the Simpson diversity index, also called the Gini–Simpson index: both trace back to Gini's 1912 work on variability and mutability, but they answer different questions ([Gini, 1912](https://link.springer.com/article/10.1007/s10888-011-9188-x)).
- **"Gini index" means impurity in CART but inequality in economics.** Context decides.

Why CART chose Gini over entropy: it is faster (no logarithms), extends cleanly to unequal misclassification costs and priors, and tends to avoid "end-cut" splits that peel off one tiny, pure child ([Steinberg, 2009](https://doi.org/10.1201/9781420089653-17)).

## The Other Yardstick: Entropy and Information Gain

Entropy comes from Shannon's 1948 theory of communication ([Shannon, 1948](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)):

```text
H = −Σ p_k log₂ p_k        (bits)
```

It is 0 for a pure node and log₂K for a uniform K-class node. For two classes it peaks at 1 bit when p = 0.5. It is the average number of yes/no questions needed to identify a class drawn from the node.

Same fruit stand:

```text
Root (1/3, 1/3, 1/3):
H = −3·(1/3)·log₂(1/3) = log₂ 3 = 1.585 bits

Split color > 5:
  left  (A, A):        H = 0
  right (O, L, O, L):  H = 1
  weighted: (2/6)·0 + (4/6)·1 = 0.667

Information gain = 1.585 − 0.667 = 0.918 bits
```

That is the criterion ID3 maximizes ([Quinlan, 1986](https://doi.org/10.1007/BF00116251)). It has a known flaw: information gain rewards features with many values. An `id` column with one row per value gives every child a single row, so every child has entropy 0 and the gain is the entire parent entropy. The tree looks brilliant and learns nothing.

Quinlan's fix in C4.5 is the **gain ratio**:

```text
split info = −Σ (n_v/n) log₂(n_v/n)      (entropy of the branch sizes)
gain ratio = gain / split info
```

The denominator punishes scattering rows into many small branches. C4.5 only considers attributes with at least average gain, then picks the best ratio among those, because the ratio alone can over-reward a feature with one huge branch and one tiny one ([Quinlan, 1993](https://doi.org/10.1016/C2009-0-27846-9)).

Gini vs entropy, side by side:

- **Shape:** both are concave and symmetric, 0 at pure nodes, maximal at uniform ones. Entropy is the information-theoretic measure (bits needed to name the class); Gini is the chance two random draws disagree. They rank most splits the same way.
- **Scale:** entropy's binary max is 1, Gini's is 0.5. This changes the numbers, not usually the ranking.
- **Speed:** Gini needs no log; on large scans that matters.
- **Empirics:** formal and experimental comparisons find the two criteria usually select the same split, and the resulting trees are close in accuracy ([Raileanu & Stoffel, 2004](https://doi.org/10.1023/B:AMAI.0000018580.96245.c6)). The honest interview answer is: the choice rarely matters; tune pruning, depth and ensembles instead.

Both criteria share the same bias toward features with many distinct values, because more values mean more candidate thresholds. That is why permutation importance, not impurity importance, is the trustworthy way to rank features.

## What the tree cannot do

The limits follow directly from the model:

- **No extrapolation.** A regression leaf predicts a mean of training values, so it can never output a number outside the training range. A linear model can.
- **Axis-aligned staircase boundaries.** Each split is perpendicular to one axis. A diagonal boundary is approximated by zigzagging, and finer zigzags need more depth.
- **High variance.** Small data changes can rebuild the whole tree ([Breiman, 1996](https://doi.org/10.1214/aos/1032181158)).
- **Hard concepts.** XOR, parity and multiplexer functions need exponentially many splits for a single tree ([scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)).
- **Encoding and missing values.** scikit-learn needs numeric input, and missing-value support depends on the implementation. CART uses surrogate splits; XGBoost and LightGBM learn a default direction for missing values.

The variance problem is the setup for everything after this topic: average many trees (bagging, random forests) or fit each new tree to the previous ensemble's errors (boosting). Breiman's bagging paper made the argument ([Breiman, 1996](https://doi.org/10.1007/BF00058655)); random forests added feature subsampling ([Breiman, 2001](https://doi.org/10.1023/A:1010933404324)); Friedman's gradient boosting made the residual-fitting view general ([Friedman, 2001](https://doi.org/10.1214/aos/1013203451)). Every one of those models is a forest of exactly the trees described above.

## Sources

Primary references, in the order they appear:

1. Hyafil, L. & Rivest, R. L. (1976). *Constructing optimal binary decision trees is NP-complete.* Information Processing Letters 5(1), 15–17. [doi:10.1016/0020-0190(76)90095-8](https://doi.org/10.1016/0020-0190(76)90095-8)
2. Morgan, J. N. & Sonquist, J. A. (1963). *Problems in the analysis of survey data, and a proposal.* JASA 58, 415–434. [doi:10.1080/01621459.1963.10500855](https://doi.org/10.1080/01621459.1963.10500855)
3. Kass, G. V. (1980). *An exploratory technique for investigating large quantities of categorical data.* JRSS C 29(2), 119–127. [doi:10.2307/2986296](https://doi.org/10.2307/2986296)
4. Breiman, L., Friedman, J. H., Olshen, R. A. & Stone, C. J. (1984). *Classification and Regression Trees.* Chapman & Hall/CRC. [doi:10.1201/9781315139470](https://doi.org/10.1201/9781315139470)
5. Quinlan, J. R. (1986). *Induction of decision trees.* Machine Learning 1(1), 81–106. [doi:10.1007/BF00116251](https://doi.org/10.1007/BF00116251)
6. Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning.* Morgan Kaufmann. [doi:10.1016/C2009-0-27846-9](https://doi.org/10.1016/C2009-0-27846-9)
7. Shannon, C. E. (1948). *A mathematical theory of communication.* Bell System Technical Journal 27, 379–423 and 623–656. [doi:10.1002/j.1538-7305.1948.tb01338.x](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)
8. Gini, C. (1912). *Variabilità e Mutabilità.* Bologna. Extract and discussion: [Journal of Economic Inequality](https://link.springer.com/article/10.1007/s10888-011-9188-x)
9. Breiman, L. (1996). *Heuristics of instability and stabilization in model selection.* Annals of Statistics 24(6), 2350–2383. [doi:10.1214/aos/1032181158](https://doi.org/10.1214/aos/1032181158)
10. Breiman, L. (1996). *Bagging predictors.* Machine Learning 24, 123–140. [doi:10.1007/BF00058655](https://doi.org/10.1007/BF00058655)
11. Breiman, L. (2001). *Random forests.* Machine Learning 45, 5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
12. Friedman, J. H. (2001). *Greedy function approximation: a gradient boosting machine.* Annals of Statistics 29(5), 1189–1232. [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
13. Raileanu, L. E. & Stoffel, K. (2004). *Theoretical comparison between the Gini index and information gain criteria.* Annals of Mathematics and Artificial Intelligence 41, 77–93. [doi:10.1023/B:AMAI.0000018580.96245.c6](https://doi.org/10.1023/B:AMAI.0000018580.96245.c6)
14. Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. [Free PDF](https://hastie.su.domains/ElemStatLearn/)
15. Loh, W.-Y. (2014). *Fifty years of classification and regression trees.* International Statistical Review 82(3), 329–348. [doi:10.1111/insr.12016](https://doi.org/10.1111/insr.12016)
16. Steinberg, D. (2009). *CART: classification and regression trees.* In *The Top Ten Algorithms in Data Mining*, Chapman & Hall/CRC. [doi:10.1201/9781420089653-17](https://doi.org/10.1201/9781420089653-17)
17. scikit-learn developers. *Decision Trees* (user guide, 1.10). [scikit-learn.org](https://scikit-learn.org/stable/modules/tree.html)
