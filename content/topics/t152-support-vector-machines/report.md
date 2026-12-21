# 152 — Support vector machines

**Part:** 04 Classical Machine Learning > Linear, Probabilistic, Neighbor & Kernel Models > Support vector machines
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A support vector machine (SVM) is a binary classifier that picks, among all hyperplanes separating two classes, the one with the widest empty band around it. This dive is the hard-margin core: the line-drawing problem, the maximum-margin rule, the margin and its support vectors, why a wide margin is a safety argument, the geometry that turns "widest road" into a norm, and the convex program (primal and dual) that solves it. Soft margins and kernels are the next layer; the long read `content/book/ch05/05-support-vector-machines.md` in the same section covers them.

## Sources read

| # | Source | URL | What it gave |
|---|--------|-----|--------------|
| 1 | Cortes & Vapnik 1995, *Support-Vector Networks*, Machine Learning 20:273–297 | https://link.springer.com/content/pdf/10.1007/BF00994018.pdf | The primary paper: optimal hyperplane, support vectors, soft margin, SRM framing |
| 2 | Vapnik 1995, *The Nature of Statistical Learning Theory* | https://math-books.github.io/theory/ | Optimal hyperplane, Theorem 5.1 (VC bound from margin), canonical form |
| 3 | Burges 1998, *A Tutorial on Support Vector Machines for Pattern Recognition* | https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/svmtutorial.pdf | SRM, gap-tolerant classifiers, VC bound, worked dual |
| 4 | Platt 1998, *Fast Training of SVMs Using Sequential Minimal Optimization* | https://www.microsoft.com/en-us/research/publication/fast-training-of-support-vector-machines-using-sequential-minimal-optimization | SMO: two multipliers at a time, analytic subproblem, memory |
| 5 | Manning, Raghavan & Schütze, *Introduction to Information Retrieval*, ch. 15 | https://nlp.stanford.edu/IR-book/pdf/15svm.pdf | Functional vs geometric margin, canonical form, worked example |
| 6 | Vapnik & Chervonenkis 1964 (history via JMLR memorial) | https://www.jmlr.org/papers/volume16/gammerman15b/gammerman15b.pdf | Origin of the optimal separating hyperplane |
| 7 | Cover 1965, function-counting theorem (notes) | https://www.cns.nyu.edu/~eorhan/notes/covers-theorem.pdf | Linear separability improves with dimension |
| 8 | Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, ch. 12 | https://hastie.su.domains/ElemStatLearn/ | Maximal margin classifier, SVM as regularized hinge loss |
| 9 | scikit-learn, *Support Vector Machines* user guide | https://scikit-learn.org/stable/modules/svm.html | SVC, kernels, OvO default, Platt scaling, scaling advice |
| 10 | Stanford CS229 notes on SVMs | https://see.stanford.edu/materials/aimlcs229/cs229-notes3.pdf | Lagrangian/KKT walkthrough, why one outlier hurts the hard margin |
| 11 | CMU STAT 315 notes, *Support Vector Machines* | https://www.stat.cmu.edu/~larry/=sml/SVM.pdf | Convex optimization recap, primal/dual, support vectors |
| 12 | UW STAT 535 lecture V, *Support Vector Machines* | https://sites.stat.washington.edu/mmp/courses/535/fall23/handouts/l5good-svm.pdf | Margin VC bound, dual derivation, worked 1D example |

## The Line-Drawing Problem

Start with the smallest real version. Six emails, two features: how often the word *free* appears, and how many exclamation marks. Three are spam, three are legitimate, and they separate cleanly. Draw a line: spam on one side, legitimate on the other.

That line is a **hyperplane**:

```
H = { x : w·x + b = 0 }
```

In 2D it is a line, in 3D a plane, in d dimensions a (d−1)-dimensional flat set. `w` is the normal vector (it points perpendicular to H) and `b` is the offset.

The trouble is that a separating line is never unique. Tilt it, shift it, and it still separates. The perceptron (Rosenblatt 1958) stops at the first separator it meets, so its answer depends on initialization and example order. Unregularized logistic regression can make `‖w‖` as large as it likes without changing any training prediction. Zero training error is a weak criterion: it does not identify one classifier.

The SVM's move is to add a second criterion on top of zero training error: pick the separator that is as far as possible from both classes. That is an inductive bias, not a training-error fix. All candidates have the same training error (zero), so the choice must come from geometry.

History: the optimal separating hyperplane is due to Vapnik and Chervonenkis (1964), building on the generalized portrait of Vapnik and Lerner (1963). Boser, Guyon and Vapnik (1992) combined it with kernels, and Cortes and Vapnik (1995) added the soft margin and named the *support-vector network*.

## Maximum margin classifier

Notation: training data `(x_i, y_i)`, `x_i ∈ R^d`, labels `y_i ∈ {−1, +1}`; classifier `f(x) = w·x + b`; prediction `sign f(x)`.

The distance from a point `x` to H is (derived below):

```
|w·x + b| / ‖w‖
```

For a correctly classified point, `y_i(w·x_i + b) > 0`, so its distance is `y_i(w·x_i + b) / ‖w‖`. The **margin** of `(w, b)` on the data is the smallest such distance:

```
γ(w, b) = min_i  y_i(w·x_i + b) / ‖w‖
```

The **maximum margin classifier** solves

```
max_{w,b}  γ(w,b)    subject to    y_i(w·x_i + b) ≥ 0  for all i
```

The constraint says "separate", the objective says "stay far away".

This problem has a scale degeneracy: `(w, b)` and `(cw, cb)` (for `c > 0`) describe the same hyperplane and give the same `γ`. The maximizer is a ray, not a point. Fix the scale. When the data is separable, `min_i y_i(w·x_i + b) = ρ > 0`; divide `(w, b)` by `ρ`. Then the closest points satisfy `y_i(w·x_i + b) = 1`, and the margin is `1/‖w‖`:

```
max  1/‖w‖   ⇔   min  ‖w‖   ⇔   min  ½‖w‖²
s.t. y_i(w·x_i + b) ≥ 1
```

In ESL's vocabulary the separable version is the **maximal margin classifier**; "SVM" usually means the soft-margin or kernel extension of it.

## Margin and Support Vectors

After the scaling step we work with the **canonical hyperplane**: the pair `(w, b)` for which

```
min_i |w·x_i + b| = 1
```

Now the two parallel hyperplanes `w·x + b = +1` and `w·x + b = −1` bound the **margin** (the street, the road, the band):

```
{x : −1 ≤ w·x + b ≤ 1},   width 2/‖w‖,   half-width 1/‖w‖
```

The points that touch the street edges, `y_i(w·x_i + b) = 1`, are the **support vectors**. They pin the street: the constraints must keep them outside, and the objective pushes the edges outward until something blocks them. Every other point is strictly outside and could be deleted or moved (without crossing the street) with no change to the solution.

<figure class="dg">
<svg viewBox="0 0 480 285" role="img" aria-label="A separating hyperplane with two parallel margin lines at plus one and minus one. Squares lie above, circles below, and the nearest ones are ringed as support vectors. The road width between the margin lines is 2 over the length of w.">
<defs><marker id="r152b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="ln dash" x1="30" y1="80" x2="450" y2="80"/>
<line class="la" x1="30" y1="140" x2="450" y2="140"/>
<line class="ln dash" x1="30" y1="200" x2="450" y2="200"/>
<text class="s" x="36" y="74">w·x + b = +1</text>
<text class="s ac" x="36" y="134">w·x + b = 0</text>
<text class="s" x="36" y="194">w·x + b = −1</text>
<rect class="bxw" x="75" y="40" width="10" height="10" rx="1"/>
<rect class="bxw" x="135" y="48" width="10" height="10" rx="1"/>
<rect class="bxw" x="195" y="35" width="10" height="10" rx="1"/>
<rect class="bxw" x="255" y="47" width="10" height="10" rx="1"/>
<rect class="bxw" x="315" y="38" width="10" height="10" rx="1"/>
<circle class="fm" cx="85" cy="220" r="5"/>
<circle class="fm" cx="145" cy="228" r="5"/>
<circle class="fm" cx="205" cy="215" r="5"/>
<circle class="fm" cx="265" cy="225" r="5"/>
<circle class="fm" cx="325" cy="218" r="5"/>
<circle class="fm" cx="60" cy="80" r="5"/>
<circle class="lo" cx="60" cy="80" r="11"/>
<rect class="bxw" x="345" y="75" width="10" height="10" rx="1"/>
<circle class="lo" cx="350" cy="80" r="11"/>
<circle class="fm" cx="350" cy="200" r="5"/>
<circle class="lo" cx="350" cy="200" r="11"/>
<path class="ln" d="M445,80 V200 M440,80 H450 M440,200 H450"/>
<text class="s ok" x="436" y="144" text-anchor="end">2/‖w‖</text>
<line class="la" x1="400" y1="140" x2="400" y2="100" marker-end="url(#r152b)"/>
<text class="s ac" x="406" y="124">w</text>
<rect class="bxw" x="40" y="258" width="10" height="10" rx="1"/>
<text class="s" x="56" y="268">class +1</text>
<circle class="fm" cx="150" cy="263" r="5"/>
<text class="s" x="162" y="268">class −1</text>
<circle class="lo" cx="270" cy="263" r="9"/>
<text class="s" x="284" y="268">support vector</text>
</svg>
<figcaption>The street is bounded by w·x + b = ±1, so its width is 2/‖w‖; only the ringed edge points constrain it.</figcaption>
</figure>

One precision: in degenerate configurations a point can sit on the margin with `α_i = 0`. The robust definition of a support vector is therefore `α_i > 0` (from KKT), not "lies on the margin", even though the two coincide in the usual nondegenerate case.

## Margin as safety street

The metaphor: the decision boundary is the centre line of a road, and the margin is the empty shoulder on each side. A wider road is safer for a fast car between scattered obstacles.

The precise version is a perturbation argument. Suppose a point `x_i` is correctly classified with distance at least `γ`:

```
y_i f(x_i) ≥ γ‖w‖        (that is, y_i(w·x_i + b) ≥ γ‖w‖)
```

Take any `x'` with `‖x' − x_i‖ < γ`. For the positive class:

```
f(x') = f(x_i) + w·(x' − x_i)
      ≥ γ‖w‖ − ‖w‖·‖x' − x_i‖
      > 0
```

and symmetrically for the negative class. So no perturbation smaller than `γ` can flip the prediction. The margin is literally a radius of guaranteed correctness around each training point.

The capacity version: the VC dimension of hyperplanes with margin at least `γ` inside a ball of radius `R` is bounded by

```
h ≤ min( ⌈R²/γ²⌉ , d ) + 1
```

(Vapnik 1995, Theorem 5.1; Burges 1998, §7). When the margin is large compared with the data radius, `h` stops depending on the number of features. The matching generalization bound is roughly

```
error ≤ (fraction of points with margin < γ) + O( sqrt((R/γ)² / n) )
```

(Bartlett & Shawe-Taylor 1999; Mohri, Rostamizadeh & Talwalkar 2012). That is the theoretical case for the widest road: the margin, not the dimension, controls capacity.

Three caveats. (1) Only the ratio `R/γ` matters: rescaling all inputs rescales both. (2) In kernel space `R` is the radius of the feature-space image, which is why kernels still need `C` and `γ` tuned. (3) The bound explains the choice; it does not prove SVMs always win. RBF SVMs can have infinite VC dimension and still generalize, so the margin story is a useful argument, not a complete theory.

## Support vectors

The KKT conditions (derived below) give three facts:

```
α_i ≥ 0
α_i [ y_i(w·x_i + b) − 1 ] = 0        (complementary slackness)
w = Σ_i α_i y_i x_i
```

Consequences:

- `α_i > 0` implies `y_i(w·x_i + b) = 1`: the point is on the edge.
- `y_i(w·x_i + b) > 1` implies `α_i = 0`: the point is outside and does not enter `w`.
- `w = Σ_{i∈SV} α_i y_i x_i`, with `SV = { i : α_i > 0 }`.
- `b = y_k − w·x_k` for any `k ∈ SV` (average over several for numerical stability).
- prediction: `f(x) = sign( Σ_{i∈SV} α_i y_i (x_i·x) + b )`.

So the classifier's memory is the support vectors and their multipliers. Often `|SV| ≪ n`. Cortes and Vapnik also give a bound linking expected test error to the expected fraction of support vectors, which is why a sparse solution is not just cheap but reassuring.

In the soft-margin version there are two flavours: *free* support vectors on the edge (`0 < α_i < C`) and *bound* support vectors inside the street or misclassified (`α_i = C`). The hard margin has only the first kind, because no point may violate the street.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Points outside the street have alpha equal to zero and do not influence the boundary. Points on the street edges are ringed and have alpha greater than zero, so they enter the weight vector w as a sum of alpha times y times x.">
<line class="ln dash" x1="30" y1="90" x2="320" y2="90"/>
<line class="la" x1="30" y1="150" x2="320" y2="150"/>
<line class="ln dash" x1="30" y1="210" x2="320" y2="210"/>
<rect class="bxw" x="65" y="50" width="10" height="10" rx="1"/>
<rect class="bxw" x="125" y="60" width="10" height="10" rx="1"/>
<rect class="bxw" x="185" y="45" width="10" height="10" rx="1"/>
<rect class="bxw" x="245" y="85" width="10" height="10" rx="1"/>
<circle class="lo" cx="250" cy="90" r="11"/>
<circle class="fm" cx="285" cy="210" r="5"/>
<circle class="lo" cx="285" cy="210" r="11"/>
<circle class="fm" cx="75" cy="240" r="5"/>
<circle class="fm" cx="135" cy="250" r="5"/>
<circle class="fm" cx="195" cy="235" r="5"/>
<text class="s m" x="335" y="55">α = 0</text>
<text class="s m" x="335" y="72">outside the street</text>
<text class="s m" x="335" y="89">no influence</text>
<text class="s ac" x="335" y="140">α &gt; 0</text>
<text class="s m" x="335" y="157">on the edge</text>
<text class="s m" x="335" y="174">enters w</text>
<text class="s" x="335" y="215">w = Σ α_i y_i x_i</text>
<text class="s m" x="335" y="232">only support vectors</text>
<text class="s m" x="36" y="84">+1</text>
<text class="s m" x="36" y="144">0</text>
<text class="s m" x="36" y="204">−1</text>
</svg>
<figcaption>Complementary slackness: points outside the street get α = 0; only edge points with α &gt; 0 build w.</figcaption>
</figure>

## The Math Behind the Widest Road

**Distance lemma.** Let `H = {x : w·x + b = 0}` with `w ≠ 0`. Drop a perpendicular from `x` to `H`: the closest point has the form `x_p = x − t w` for some scalar `t`. Since `x_p ∈ H`:

```
0 = w·(x − t w) + b = w·x + b − t‖w‖²
t = (w·x + b) / ‖w‖²
‖x − x_p‖ = |t|·‖w‖ = |w·x + b| / ‖w‖
```

That is the whole formula. The signed distance is `(w·x + b)/‖w‖`; for a correctly classified point the sign matches `y_i`, so the signed distance is `y_i(w·x_i + b)/‖w‖`.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A point x above a hyperplane and its perpendicular projection x_p on the plane. The normal vector w points away from the plane. The distance is the length of the perpendicular, equal to the absolute score divided by the length of w.">
<defs><marker id="r152a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="ln" x1="30" y1="170" x2="450" y2="170"/>
<text class="s m" x="30" y="190">hyperplane  w·x + b = 0</text>
<circle class="fa" cx="300" cy="60" r="5"/>
<text class="s" x="308" y="55">x</text>
<circle class="fm" cx="300" cy="170" r="4"/>
<text class="s" x="308" y="186">x_p (projection)</text>
<line class="lw dash" x1="300" y1="60" x2="300" y2="170"/>
<path class="gr" d="M300,158 H312 V170"/>
<line class="la" x1="390" y1="170" x2="390" y2="120" marker-end="url(#r152a)"/>
<text class="s ac" x="396" y="145">w</text>
<text class="s" x="20" y="30">distance = ‖x − x_p‖ = |w·x + b| / ‖w‖</text>
</svg>
<figcaption>The shortest path to the hyperplane runs along w; its length is the absolute score divided by ‖w‖.</figcaption>
</figure>

**Functional vs geometric margin.** The *functional* margin is the raw score

```
ŷ_i = y_i(w·x_i + b)
```

and it is scale-dependent: multiplying `(w, b)` by 5 multiplies every `ŷ_i` by 5. The *geometric* margin divides it out:

```
γ_i = ŷ_i / ‖w‖
```

which is the actual distance and is invariant to positive rescaling.

**Canonical scaling.** If the data is separable then `ρ = min_i ŷ_i > 0`. Replace `(w, b)` by `(w/ρ, b/ρ)`: the hyperplane is unchanged, and now `min_i y_i(w·x_i + b) = 1`. This is the canonical hyperplane. The margin is `1/‖w‖` per side and `2/‖w‖` in total.

**The reduction.**

```
max 2/‖w‖   ⇔   min ‖w‖   ⇔   min ½‖w‖²
```

The first step flips a positive quantity; the second squares (monotone on non-negatives) and halves. The `½` is cosmetic: it cancels the factor 2 in `d(½‖w‖²)/dw = w`.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A three-step ladder: maximize 2 over the length of w, then minimize the length of w, then minimize half the squared length of w subject to every point satisfying y times w dot x plus b is at least one. Each step is an equivalent rewrite of the previous one.">
<defs><marker id="r152d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="60" y="14" width="360" height="36" rx="6"/>
<text class="s" x="240" y="37" text-anchor="middle">max  2 / ‖w‖</text>
<path class="ln" d="M240,50 V76" marker-end="url(#r152d)"/>
<text class="s m" x="250" y="68">larger margin = smaller ‖w‖</text>
<rect class="bx" x="60" y="80" width="360" height="36" rx="6"/>
<text class="s" x="240" y="103" text-anchor="middle">min  ‖w‖</text>
<path class="ln" d="M240,116 V142" marker-end="url(#r152d)"/>
<text class="s m" x="250" y="134">square and halve: same minimizer</text>
<rect class="bxo" x="60" y="146" width="360" height="36" rx="6"/>
<text class="s" x="240" y="169" text-anchor="middle">min  ½‖w‖²   s.t.  y_i(w·x_i + b) ≥ 1</text>
<text class="s m" x="240" y="204" text-anchor="middle">canonical scale: nearest points sit at ±1</text>
</svg>
<figcaption>Three equivalent problems: maximize the road, minimize the norm, minimize half the squared norm under the margin constraints.</figcaption>
</figure>

**Numbers.** `w = (3, 4)`, `b = −2`: `‖w‖ = 5`, so the road is `2/5 = 0.4` wide. In 1D with points `−1` and `+1`: `w = 1`, `b = 0`, road `2`.

The IR-book worked example: positive point `(2, 3)`, negative point `(1, 1)`. The optimal separator is

```
w = (2/5, 4/5),   b = −11/5,   ‖w‖ = 2√5/5,   margin = 2/‖w‖ = √5
```

Check: `w·(2,3) + b = 1` and `w·(1,1) + b = −1`. Both points are support vectors, and the margin is `√5 ≈ 2.236`.

## Hard-margin optimization

The **primal** problem:

```
min_{w,b}  ½‖w‖²
s.t.       y_i(w·x_i + b) ≥ 1,   i = 1 … n
```

Shape of the problem:

- The objective is a convex quadratic, the constraints are affine: a convex quadratic program (QP).
- It is strictly convex in `w`, so the optimal `w*` is unique; `b*` is unique when both classes are present.
- It is feasible exactly when the data is linearly separable. When separable it is *strictly* feasible (rescale), so Slater's condition holds and strong duality is exact.
- Any local optimum is global; there are no bad local minima.

**Lagrangian.** With multipliers `α_i ≥ 0`:

```
L(w, b, α) = ½‖w‖² − Σ_i α_i [ y_i(w·x_i + b) − 1 ]
```

Stationarity:

```
∂L/∂w = w − Σ_i α_i y_i x_i = 0    ⇒    w = Σ_i α_i y_i x_i
∂L/∂b = − Σ_i α_i y_i = 0          ⇒    Σ_i α_i y_i = 0
```

Substitute back:

```
L = ½‖w‖² − ‖w‖² + Σ_i α_i = Σ_i α_i − ½ Σ_i Σ_j α_i α_j y_i y_j (x_i·x_j)
```

**Dual** problem:

```
max_α   Σ_i α_i − ½ Σ_i Σ_j α_i α_j y_i y_j (x_i·x_j)
s.t.    α_i ≥ 0,    Σ_i α_i y_i = 0
```

Properties of the dual:

- It is a concave QP over a polyhedron (a cone intersected with one hyperplane).
- It has `n` variables instead of `d + 1`, which is the better side when there are many features and few points.
- The data appears only through dot products `x_i·x_j`. That single fact is what makes the kernel trick possible: replace each dot product by `K(x_i, x_j)` and the derivation is unchanged.
- Its optimum equals the primal optimum (strong duality), and KKT recovers the primal solution.

**KKT conditions** (necessary and sufficient here):

```
y_i(w·x_i + b) ≥ 1        primal feasibility
α_i ≥ 0                  dual feasibility
w = Σ α_i y_i x_i        stationarity
Σ α_i y_i = 0            stationarity
α_i [ y_i(w·x_i + b) − 1 ] = 0   complementary slackness
```

**Solving it.** A generic QP solver works but needs the `n × n` matrix and is slow for large `n`. SMO (Platt 1998) exploits the equality constraint: one multiplier cannot move alone, but two can, and the two-variable subproblem has a closed-form solution. SMO repeatedly picks a violating pair, solves the 2×2 QP analytically, and updates. It needs no numerical QP library and only `O(n)` memory plus a cache; its descendants power LIBSVM and scikit-learn. Training cost is superlinear: a general QP costs `O(n²)` memory and up to `O(n³)` time, and SMO scales somewhere between linear and quadratic on typical problems.

## Hard-margin SVM

The **hard-margin SVM** is the classifier that comes out:

```
f(x) = sign( w*·x + b* )
```

Recipe:

1. Scale the features (mandatory: dot products mix units).
2. Solve the dual QP for `α`.
3. `w* = Σ α_i y_i x_i`.
4. `b* = y_k − w*·x_k` for any support vector `k` (average over them).
5. Predict `sign( Σ α_i y_i (x_i·x) + b* )`.

A short scikit-learn version (a very large `C` is the usual practical stand-in for the hard margin, since `SVC` is always soft margin):

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

svm = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1e6))
svm.fit(X, y)
model = svm[-1]
print(model.coef_, model.intercept_)   # w, b
print(model.support_vectors_)         # the road-edge points
```

Where it breaks, and why the next topic exists:

- **It needs separability.** Overlapping classes make the primal infeasible; there is no hard-margin answer.
- **One outlier can dominate.** A single noisy point on the wrong side swings the boundary and can shrink the margin dramatically (CS229 notes).
- **Scale sensitivity.** Without standardization, one large-range feature owns the dot product.
- **Binary only.** Multiclass needs one-vs-one (scikit-learn's default for `SVC`) or one-vs-rest.
- **No probabilities.** Platt scaling is a post-hoc sigmoid fit on decision scores.

The standard fix is the **soft margin**: allow violations `ξ_i ≥ 0`, pay `C Σ ξ_i`, and constrain `y_i(w·x_i + b) ≥ 1 − ξ_i`. That is equivalent to hinge loss plus L2 regularization, with `C` acting as an inverse regularization strength. It is the subject of the long read in this section.

## Related on BackpropBytes

- [Support Vector Machines](../notes/support-vector-machines.html) (long read, same section)
- [047 — prereq: 03 Math › Linear Algebra](../topics/047-linear-algebra-prereq.html)
- [143 — prereq: 03 Math › Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
