# SciPy

*Supporting Tool*

## Idea
SciPy is a Python wrapper around old, well-tested FORTRAN and C libraries (LAPACK, BLAS, ARPACK). It gives algorithms for sparse data, SVD, optimization, statistics and search, and it also has clear limits: CPU only, one process, data in RAM.

## Picture
```mermaid
flowchart TD
  A["Python call"] --> B["SciPy translator"]
  B --> C["FORTRAN / C<br/>LAPACK, BLAS, ARPACK"]
  B --> D["scipy.sparse<br/>CSR, CSC, COO"]
  D --> E["Truncated SVD<br/>svds via ARPACK"]
  B --> F["scipy.optimize<br/>L-BFGS-B, curve_fit"]
  B --> G["scipy.stats<br/>t-test, KS drift test"]
  B --> H["scipy.spatial<br/>KDTree"]
  B --> I["signal, interpolate, integrate"]
  B --> J["Limits: CPU, one process, RAM"]
```

SciPy wraps battle-tested numerical code — LAPACK, BLAS, ARPACK — behind Python API. Know what sits underneath. Black box becomes transparent tool. Dive here.

SciPy — short for Scientific Python — started in early 2000s for one problem: battle-tested numerical code lived in FORTRAN libraries like LAPACK (linear algebra), BLAS (basic matrix operations), and ARPACK (eigenvalue problems), but calling them from Python hurt. SciPy became translator — Python wrapper around these FORTRAN veterans, giving access to algorithms refined over whole careers through one `import`. NumPy gives arrays. SciPy gives algorithms that run on them.

## Standing on FORTRAN Shoulders

Big surprise from SciPy source: huge chunk is not Python. Call `scipy.linalg.svd`, request becomes LAPACK's `dgesdd` — FORTRAN subroutine optimized for decades by numerical analysts living in floating-point edge cases. Call `scipy.sparse.linalg.eigsh` on giant sparse matrix, SciPy calls ARPACK underneath, another FORTRAN library built for iterative eigenvalue problems on matrices too large for direct decomposition.

SciPy acts like translator between Python and grizzled FORTRAN engineers. You say goal in Python. Translator converts terms. Engineers do heavy lifting in compiled, optimized code. Translator returns clean NumPy array. Reason SciPy feels fast: you write Python, hot loops run in compiled FORTRAN or C.

`numpy.linalg` vs `scipy.linalg` trips people. Both wrap LAPACK. SciPy exposes more knobs — choose LAPACK driver, handle generalized eigenvalue problems, control matrix balancing. Routine work: NumPy fine. Numerically tricky problems or any sparse matrices: use SciPy. No `numpy.sparse`.

This translator architecture confused me first. Expected pure Python. Then design philosophy clicked: do not rewrite what already works. Wrap it. Reason SciPy functions can work *really* well: code underneath predates Python.

FORTRAN routines bring hard constraint. Data must fit in RAM on one CPU. Keep that in mind. Comes back later.

## Sparse Matrices — When Your Data is Mostly Nothing

Build tiny movie recommendation engine. Four users. Five movies. Each user rated only few films. Rating matrix below — dash means "no rating."

```python
import numpy as np

#              Movie0  Movie1  Movie2  Movie3  Movie4
ratings = [  [  5,      0,      0,      0,      4   ],   # User 0
             [  0,      0,      3,      0,      0   ],   # User 1
             [  0,      4,      0,      0,      0   ],   # User 2
             [  0,      0,      0,      2,      0   ] ]  # User 3
```

Tiny matrix has 20 cells. Only 5 hold ratings. That is 75% zeros. Scale to production recommender — Netflix has about 200 million users and tens of thousands of titles. Matrix grows to trillions of cells. More than 99% are zeros because no human watches everything. Dense NumPy storage would burn terabytes on mostly empty data.

**Sparse matrices** solve this. Store only non-zero cells. SciPy's `scipy.sparse` gives several formats. Format choice matters more than many people think.

## Inside CSR — How Three Arrays Replace a Giant Matrix

Most common sparse format in ML: **CSR**, Compressed Sparse Row. Name looks intimidating. Internals are not. CSR stores matrix in three arrays. See them once. Whole thing clicks.

```python
from scipy.sparse import csr_matrix

dense = np.array([
    [5, 0, 0, 0, 4],
    [0, 0, 3, 0, 0],
    [0, 4, 0, 0, 0],
    [0, 0, 0, 2, 0]
])

sparse = csr_matrix(dense)

print(sparse.data)     # [5, 4, 3, 4, 2]  — the non-zero values, row by row
print(sparse.indices)  # [0, 4, 2, 1, 3]  — which column each value sits in
print(sparse.indptr)   # [0, 2, 3, 4, 5]  — where each row starts in the data array
```

Walk through it. `data` holds each non-zero value, scanned left-to-right, top-to-bottom: 5, 4, 3, 4, 2. `indices` records column for each value: value 5 sits in column 0, value 4 sits in column 4, and so on. `indptr` (index pointer) tells where each row starts inside `data`. Row 0 starts at position 0 and ends before position 2, so row 0 non-zero values are `data[0:2]` = [5, 4]. Row 1 starts at position 2 and ends before position 3, so its only non-zero value is `data[2:3]` = [3].

Whole trick. Three arrays. No stored zeros.

For 4×5 example, savings stay modest — 5 values plus overhead versus 20 cells. Scale up. TF-IDF matrix for 100,000 documents with 50,000-word vocabulary has 5 billion cells. At 8 bytes each, dense array costs 40 GB. If average document uses 200 unique words, only 20 million cells are non-zero — about 160 MB in CSR. Reduction: 250×. Reason `scikit-learn`'s `TfidfVectorizer` returns CSR by default.

Cousin format: **CSC** — Compressed Sparse Column. Same idea, organized by columns instead of rows. CSR is fast for row slicing (all ratings from user 0). CSC is fast for column slicing (everyone's rating for movie 3). In ML, samples are rows, so CSR is almost always right. Scikit-learn expects CSR and silently converts other formats.

Also **COO** (Coordinate format) — three flat arrays of equal length: row indices, column indices, values. Use COO for construction because appending new entries is easy. Do not use it for arithmetic. Production pattern: build in COO, convert to CSR, do math.

One correction: sparse matrices do not always save memory. If data is less than about 50% sparse, overhead from CSR's three arrays can cost more than dense array. Rule of thumb: sparse pays off above 90% sparsity and becomes essential above 99%. Most real ML data clears that bar — text, graphs, recommender matrices, one-hot encodings.

## Truncated SVD — Extracting Signal from Sparse Chaos

Back to recommendation engine. We have sparse user-movie matrix. Goal: predict which unrated movies each user may enjoy. Classic approach: decompose matrix into latent factors — hidden dimensions capturing patterns like "user prefers action movies" or "this movie is a slow-burn drama."

Tool here: **Singular Value Decomposition** — SVD. It breaks matrix into U, Σ, and Vᵀ. Full SVD on massive sparse matrix is too expensive. Key insight: we do not need all factors. Top 20 or 50 capture most signal. Rest is noise.

This is where `scipy.sparse.linalg.svds` helps. It computes **truncated SVD** — only top k singular values and matching vectors. Under hood it calls ARPACK, that FORTRAN eigenvalue library. ARPACK uses iterative method (implicitly restarted Arnoldi iteration, if you want interview flex) and never forms full decomposition. It works directly on sparse matrix, so it can handle millions of rows and columns as long as non-zero entries fit in memory.

```python
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import numpy as np

# Our tiny recommendation matrix
ratings = csr_matrix(np.array([
    [5, 0, 0, 0, 4],
    [0, 0, 3, 0, 0],
    [0, 4, 0, 0, 0],
    [0, 0, 0, 2, 0]
], dtype=float))

# Extract top 2 latent factors
U, sigma, Vt = svds(ratings, k=2)

# Reconstruct approximate ratings (including predictions for unrated movies)
predicted = U @ np.diag(sigma) @ Vt
print(np.round(predicted, 1))
```

Reconstructed matrix gets non-zero values where original had zeros — predictions. User 0 may get non-zero predicted score for Movie 1 even though they never rated it. Magnitude shows how strongly model expects they will like it.

Same technique powers **Latent Semantic Analysis** (LSA) in NLP — apply truncated SVD to term-document matrix and get lower-dimensional representation where semantically similar documents cluster together. Same math. Different domain. Scikit-learn's `TruncatedSVD` wraps this same SciPy machinery.

Key limitation: truncated SVD treats all zeros equally. In recommendation matrix, zero might mean "user hated it and quit" or "user never saw it." Not same thing. More advanced methods, like matrix factorization with regularization, handle that distinction. SciPy version builds intuition and works well as baseline.

## Optimization — Navigating a Landscape Blindfolded

Picture loss function as landscape — hills, valleys, ridges. Job: find lowest valley. Catch: blindfold on. You feel slope under feet (gradient) and how slope changes (curvature), but you cannot see full terrain. That is optimization.

`scipy.optimize.minimize` is SciPy's general-purpose tool for this. Give objective function, starting point, and method. It searches for minimum. Chosen method decides how search moves through landscape.

```python
from scipy.optimize import minimize
import numpy as np

# A simple 2D objective: the Rosenbrock function (a classic test)
def rosenbrock(x):
    return (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2

result = minimize(rosenbrock, x0=[0, 0], method='L-BFGS-B')
print(result.x)       # close to [1.0, 1.0] — the known minimum
print(result.fun)     # close to 0.0
print(result.nit)     # number of iterations it took
```

**L-BFGS-B** means "Limited-memory Broyden-Fletcher-Goldfarb-Shanno with Bounds." It is quasi-Newton method, so it approximates Hessian (second-derivative matrix) without computing it explicitly. Full BFGS stores n×n matrix for n parameters, which gets expensive fast. L-BFGS-B keeps only last 3 to 20 gradient updates and reconstructs Hessian approximation on fly. "B" means it can enforce parameter bounds — useful when parameter must stay positive.

Same algorithm powers scikit-learn's `LogisticRegression` when `solver='lbfgs'`. Not coincidence. For smooth, medium-dimensional optimization problems — common in classical ML — L-BFGS-B is often best speed/reliability trade-off.

Another production pattern: **probability calibration**. Many classifiers (SVMs, random forests, even neural nets) output scores, not true probabilities. Platt scaling fixes this by fitting sigmoid curve that maps raw scores to calibrated probabilities. `scipy.optimize.curve_fit` can fit it.

```python
from scipy.optimize import curve_fit
import numpy as np

def sigmoid(x, a, b):
    return 1 / (1 + np.exp(a * x + b))

# raw_scores: model outputs, true_labels: 0 or 1
# curve_fit learns a and b to map scores → probabilities
raw_scores = np.array([0.2, 0.5, 0.8, 1.2, 1.8, 2.5])
true_labels = np.array([0, 0, 0, 1, 1, 1])

params, _ = curve_fit(sigmoid, raw_scores, true_labels)
calibrated = sigmoid(raw_scores, *params)
```

Practical optimizer rule: start with L-BFGS-B. If it fails to converge, inspect gradients. If function is not smooth, switch to Nelder-Mead (gradient-free). If you have equality and inequality constraints, use `trust-constr` or `SLSQP`.

Important limitation: everything in `scipy.optimize` runs on CPU, one core, data in memory. For neural networks with millions of parameters on GPU, wrong tool — use PyTorch and Adam. SciPy optimization fits modest parameter counts (thousands, not millions) and smooth objectives.

## Statistical Testing — Is Your Model Improvement Real?

You retrained model. Accuracy moved from 82% to 84%. Manager asks: real gain or noise? This is where `scipy.stats` stops being academic and becomes load-bearing.

Workhorse for comparing two number groups: **t-test**. It asks: given variation in measurements, is difference between means larger than random chance would explain?

```python
from scipy import stats
import numpy as np

# 5-fold cross-validation scores, old model vs new model
old = np.array([0.81, 0.83, 0.82, 0.80, 0.84])
new = np.array([0.85, 0.84, 0.86, 0.83, 0.87])

t_stat, p_value = stats.ttest_rel(old, new)  # paired t-test (same folds)
print(f"p = {p_value:.4f}")
```

Notice use of `ttest_rel` (paired), not `ttest_ind` (independent). Folds are same for both models, so measurements are paired. Wrong test is one of most common ML evaluation mistakes. Interviewers notice.

Subtle point: small p-value says difference is *real*, not *meaningful*. With enough folds or enough data, even 0.1% improvement becomes statistically significant. P-value answers "is this noise?" Real deployment question is "is this worth shipping?" Different questions. Mixing them launches bad model updates.

In production ML, `scipy.stats` also handles **data drift detection**. Model trained on January data. Now it is July. Did input distribution shift? **Kolmogorov-Smirnov test** checks whether two samples come from same distribution and makes no normality assumption.

```python
from scipy.stats import ks_2samp

# Feature values from training data vs recent production data
training_feature = np.random.normal(0, 1, 5000)
production_feature = np.random.normal(0.3, 1.2, 5000)  # drifted!

stat, p_value = ks_2samp(training_feature, production_feature)
if p_value < 0.01:
    print("Drift detected — retrain or investigate")
```

This exact pattern shows up in production monitoring pipelines doing daily drift checks through Airflow. SciPy call is one line. Real engineering work sits around it — thresholds, false alarms, retraining triggers.

## Spatial Search — Finding Neighbors, and Knowing When to Stop

Back to recommendation engine. Truncated SVD gave each user short latent-factor vector. To find similar taste, measure distance between vectors. `scipy.spatial` gives tools.

```python
from scipy.spatial.distance import cosine, cdist

user_a = [0.8, 0.3, -0.1]  # latent factor representation
user_b = [0.7, 0.4, -0.2]

# Cosine distance (0 = identical direction, 1 = orthogonal)
dist = cosine(user_a, user_b)
similarity = 1 - dist
print(f"Similarity: {similarity:.4f}")
```

For nearest neighbors at scale, SciPy gives `KDTree`. It organizes points in tree structure, making search logarithmic instead of linear. Build tree once. Query many times.

```python
from scipy.spatial import KDTree

# 1000 users, each represented by 10 latent factors
user_vectors = np.random.randn(1000, 10)
tree = KDTree(user_vectors)

# Find 5 nearest neighbors for user 0
distances, indices = tree.query(user_vectors[0], k=5)
```

Works beautifully in low dimensions. Breakdown starts above about 20 dimensions — favorite interviewer probe. Reason: **curse of dimensionality**. In high-dimensional space, gap between nearest and farthest points shrinks, so tree cannot prune search effectively. It ends up checking nearly every point. No better than brute force.

For 10-dimensional latent factors from SVD, KDTree is fine. For 768-dimensional BERT embeddings, useless. Use FAISS (Facebook's approximate nearest neighbor library) or Annoy (Spotify's). They trade small accuracy loss for huge speed gains in high dimensions. Knowing this boundary — roughly 20 to 40 dimensions — marks practical experience.

## Signal Processing and the Rest of the Toolbox

SciPy has more modules than we covered. They deserve mention, but not all matter equally for ML.

`scipy.signal` matters most for audio ML and time-series work. Crown jewel: `fftconvolve`, which uses **convolution theorem**. Instead of sliding filter across signal in time domain (slow), it multiplies in frequency domain (fast). For signal length n and filter length m, naive convolution costs O(n·m). FFT convolution costs O(n·log n). On audio with millions of samples, difference is seconds versus hours.

```python
from scipy.signal import fftconvolve

# Apply a smoothing filter to a noisy signal
signal = np.random.randn(100000)  # noisy sensor data
kernel = np.ones(100) / 100       # moving average filter
smoothed = fftconvolve(signal, kernel, mode='same')
```

`scipy.interpolate` fills gaps in time series, useful when sensor data misses readings. Spline interpolation preserves smoothness, which matters when downstream model expects regularly spaced inputs. But large gaps are risky; method can hallucinate patterns. Small gaps in smooth signals: excellent. Large gaps: use ML-based imputation.

`scipy.integrate.quad` does numerical integration — computing area under curve. In ML, this appears when computing probabilities from custom density functions or manually computing AUC from probability density. Not daily tool. But when needed, writing your own numerical integrator is mistake because QUADPACK — another FORTRAN library underneath — already does it right.

## Where SciPy Stops

SciPy's FORTRAN heritage is biggest strength and clearest boundary. Everything runs on CPU, in one process, on data that fits in memory. Cases where you need something else:

**GPU computation:** Neural network training and large CUDA matrix operations need PyTorch, TensorFlow, or JAX. SciPy has no GPU support and never will. Design choice, not pending fix.

**High-dimensional nearest neighbors:** Above ~20 dimensions, `KDTree` collapses into brute force. Use FAISS, Annoy, or ScaNN.

**Distributed computation:** Matrices that do not fit on one machine need Dask, Spark, or Ray.

**Automatic differentiation:** SciPy optimizers need user-provided gradients or finite differences. For complex compute graphs with automatic gradients, use JAX or PyTorch.

Knowing these boundaries is not weakness. It is tool choice. Right tool drives screw.

## Recall
1. Which three arrays does CSR use, and what does each one hold?
2. When does a sparse matrix stop saving memory?
3. Why use `svds` (truncated SVD) and not a full SVD on a big sparse matrix?
4. What does L-BFGS-B keep in memory, and what does the "B" mean?
5. Why is `ttest_rel` the right test for comparing two models on the same CV folds?
6. Why does `KDTree` fail above about 20 dimensions?
7. Name the four cases where you need a tool other than SciPy.

<details><summary>Answers</summary>

1. `data` (the non-zero values, row by row), `indices` (the column of each value), `indptr` (where each row starts inside `data`).
2. If data is less than about 50% sparse, the overhead of the three arrays can cost more than a dense array. Sparse pays off above 90% sparsity and is essential above 99%.
3. Full SVD is too expensive. The top 20 or 50 factors capture most of the signal; `svds` computes only the top k with ARPACK and works directly on the sparse matrix.
4. Only the last 3 to 20 gradient updates, to rebuild a Hessian approximation on the fly. "B" means it can enforce parameter bounds.
5. The folds are the same for both models, so the measurements are paired. `ttest_ind` (independent) is the wrong test.
6. Curse of dimensionality: the gap between nearest and farthest points shrinks, so the tree cannot prune and checks nearly every point.
7. GPU computation, high-dimensional nearest neighbors, distributed computation, automatic differentiation.

</details>

## Related on BackpropBytes
- [SciPy](../learn/29-scipy.html)
- [060 — Sparse Matrices — When Your Data is Mostly Nothing](../topics/060-sparse-matrices-when-your-data-is-mostly-nothing.html)
- [137 — Inside CSR — How Three Arrays Replace a Giant Matrix](../topics/137-inside-csr-how-three-arrays-replace-a-giant-matrix.html)
- [138 — Truncated SVD — Extracting Signal from Sparse Chaos](../topics/138-truncated-svd-extracting-signal-from-sparse-chaos.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)
