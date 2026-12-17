# Mathematical Notation

## Idea

Math notation in ML papers is a short code. Each symbol maps to a code idea you already know. Learn the lookup table, and a formula like the attention formula reads like Python.

## Picture

```mermaid
flowchart LR
  A["Symbol on the page"] --> B["Object type<br/>scalar, vector, matrix, tensor"]
  A --> C["Greek letters<br/>θ α λ σ μ"]
  A --> D["Sub and superscripts<br/>index, sample, power, transpose"]
  A --> E["Operators<br/>Σ Π ∇ ‖·‖ argmin"]
  A --> F["Probability<br/>p(y|x), 𝔼, ~"]
  B --> G["Read shape and meaning"]
  C --> G
  D --> G
  E --> G
  F --> G
  G --> H["softmax(QKᵀ/√dₖ)V reads like code"]
```

**TL;DR:** Math notation = compressed language. Each symbol maps to code idea you know. About dozen notation families cover 95% of ML papers: Greek letters for parameters, subscripts for indexing, Σ/Π for loops, ∇ for gradients, ‖·‖ for norms, p(x|y) for conditional probabilities. We decode them by reading self-attention formula symbol by symbol. End state: `Attention(Q,K,V) = softmax(QKᵀ/√dₖ)V` reads like Python.

Greek letters showed up, I closed tab. Notation not hard — lookup table missing. Here lookup table.

Math notation in ML papers is compression scheme. Researchers built it over centuries to express complex ideas compactly, same way code uses functions and abstractions. Problem: nobody hands you decompression algorithm. Many engineers skipped math courses or forgot them. Notation not hard. Missing Rosetta Stone makes it feel hard.

## The Running Example: Decoding the Attention Formula

Formula ahead. From 2017 paper "Attention Is All You Need," paper that launched transformer revolution:

```text
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V
```

Right now, maybe looks like alphabet soup. Capital letters maybe matrices or sets. Superscript T maybe exponent or something else. Subscript k sits on d. Square root sits in strange spot. Function called softmax wraps part of expression, not all.

End state: point at every symbol in formula, say what it means, what shape it has, why it exists. Destination. Start walk.

## The Alphabet: Scalars, Vectors, Matrices, and Tensors

First convention in ML paper: symbol appearance signals object type. Internalize this first. It gives shape before first equation.

Lowercase italic letter like *x* or *n* usually means **scalar** — single number. Learning rate. Count. Index. One floating-point value.

Bold lowercase letter like **x** or **w** means **vector** — one-dimensional array. One dataset row. One neuron's weights. In code, `np.array([1.0, 2.0, 3.0])`.

Bold uppercase letter like **X** or **W** means **matrix** — two-dimensional array. Entire dataset might be **X**: each row sample, each column feature. Weight matrix between neural-network layers is often **W**.

Calligraphic or special uppercase letter like **𝒳** usually means **tensor** — three or more dimensions — or sometimes set or space. Context decides.

Not every paper follows this. Some use plain letters for everything and force context inference. Annoying. Convention still helps because most papers follow it.

Back to attention formula: `Q`, `K`, `V` are uppercase. They are matrices. Each has tokens in rows, features in columns. First puzzle piece solved.

## Greek Letters: The Ten That Cover 90% of ML

Greek letters look exotic, but reason is same as `i` for loop counters — convention. These cover most ML papers:

**θ (theta)** = "parameters." All learnable weights bundled together. `f_θ(x)` means function f with parameters θ on input x. That is neural network. Gradient descent updates θ.

**α (alpha)** almost always = **learning rate**. Step size in gradient descent. `θ ← θ - α∇L` says: subtract learning rate times loss gradient. One SGD line.

**λ (lambda)** = **regularization strength**. `λ‖w‖²` in loss means L2 regularization — punish large weights. λ sets tradeoff between small weights and fitting training data. Also appears as eigenvalue in linear algebra.

**σ (sigma)** has multiple jobs. Lowercase σ = **standard deviation** or **sigmoid function** `σ(x) = 1/(1 + e⁻ˣ)`. Uppercase Σ = summation. Bold uppercase **Σ** can mean covariance matrix. Same letter, three meanings. Context rules.

**μ (mu)** = **mean**. In Gaussian `𝒩(μ, σ²)`, μ is center, σ² is spread. In batch normalization, you compute μ and σ per mini-batch. Straightforward.

**∇ (nabla)** = **gradient operator**. `∇_θ L` means vector of partial derivatives of loss L with respect to each parameter in θ. It points toward steepest increase. Gradient descent goes opposite direction. More when calculus shows up.

**η (eta)** sometimes replaces α for learning rate. Papers vary. Same meaning. Different letter.

**ε (epsilon)** means very small number. It appears as numerical-stability constant in Adam denominator (`1e-8`) and as exploration parameter in ε-greedy reinforcement learning. Also appears anywhere you need to avoid division by zero.

**β (beta)** appears in Adam as momentum coefficients (β₁ and β₂), in regression as coefficients, and in β-VAE as weight on KL divergence term. Another overloaded letter.

**γ (gamma)** appears as discount factor in reinforcement learning, scale parameter in batch normalization, and in other specialized contexts.

I still look up whether ξ is "xi" or "psi." Fine. Need sight recognition, not pronunciation.

## Subscripts and Superscripts: The Triple Overload

Now notation turns hostile. Subscripts and superscripts carry multiple meanings. Papers rarely warn you.

**Subscripts for indexing.** `xᵢ` means i-th element of vector x. `Wᵢⱼ` means element in row i, column j of matrix W. Most common meaning. Maps directly to `x[i]` and `W[i][j]` in code.

**Superscripts for data samples.** Many ML papers use `x⁽ⁱ⁾` — superscript in parentheses — to mean i-th training example. So `x⁽³⁾` is third sample in dataset, and `x⁽³⁾₂` means second feature of third training example. Parentheses matter: this is index, not exponent.

**Superscripts for actual exponents.** `x²` means x squared. `σ²` means variance. No parentheses. Same position. Different meaning.

**Superscripts for transpose and inverse.** `Xᵀ` means transpose of matrix X. `W⁻¹` means inverse of matrix W. Neither is exponent, even though both live in same spot.

In attention formula, `Kᵀ` is K transposed — keys matrix flips so `QKᵀ` produces score matrix. `dₖ` uses subscript for key-vector dimensionality. k is label, not index. Another overload.

Same typographic slot means four different things. Big confusion source for engineers reading ML papers. Only fix: use context. Check attached symbol, notation section, shapes.

## Decorators: What Sits on Top of Variables

Symbols also wear small decorations that change meaning. Think adjectives on noun.

A **hat** (ŷ) means estimated or predicted. `ŷ = f_θ(x)` says this is model prediction, not true value. True value is plain `y`. Loss measures distance between `y` and `ŷ`. See this once, many loss functions become obvious.

A **bar** (x̄) means average or mean. `x̄ = (1/n)Σxᵢ`. See bar, think `np.mean()`.

A **tilde** (x̃) means modified, noisy, or approximate. In denoising autoencoders, noisy input is x̃. In some papers, it marks sample from distribution. Flag says: original changed.

A **star** (θ\*) means optimal. `θ* = argmin L(θ)` means parameters that minimize loss. See star, author means best value training searches for.

A **dot** (ẋ) means time derivative. Mostly shows up in physics-informed neural networks and differential equations, less in standard ML. Good to recognize.

## Summation and Product Notation

**Sigma notation** `Σ` is for-loop that adds. **Product notation** `Π` is for-loop that multiplies. Below symbol: loop variable and start. Above symbol: stop. Right side: loop body.

Trace concrete example. Mean Squared Error:

```text
MSE = (1/n) Σᵢ₌₁ⁿ (yᵢ - ŷᵢ)²
```

Read left to right: divide by n, loop from i=1 to i=n, compute squared difference between true value yᵢ and predicted value ŷᵢ, add all results. In Python:

```python
import numpy as np

y = np.array([3.0, 5.0, 2.5, 7.0])
y_hat = np.array([2.8, 5.2, 2.3, 6.8])

# The entire formula in one line
mse = np.mean((y - y_hat) ** 2)  # 0.04
```

Now products. Likelihood function for independent data points:

```text
P(data) = Πᵢ₌₁ⁿ P(xᵢ)
```

Multiply probability of each data point. Problem: multiply 1000 numbers smaller than 1, result gets so close to zero 64-bit float cannot represent it. Computer rounds to zero. That is **numerical underflow**. Fix: logarithms — `ln(a · b) = ln(a) + ln(b)` turns product into manageable sum of negative numbers. ML loss functions over probabilities use this trick.

Derivations reuse few bookkeeping rules. Pull constants out of sums: `Σ(c·xᵢ) = c·Σxᵢ`. Split sums: `Σ(xᵢ + yᵢ) = Σxᵢ + Σyᵢ`. Not magic. Math version of loop refactor. Recognize this, derivations stop looking like tricks.

## Functions, Mappings, and Optimization Notation

Math writes function as `f: A → B`: f maps elements of set A to elements of set B. A = **domain**, B = **codomain**, actual outputs = **range**. Every ML model is function. Classifier `f: ℝⁿ → {0, 1, ..., k}` takes n-dimensional feature vector, returns class label. Training = search for best function inside architecture's representable space.

**Composition** chains functions: `(g ∘ f)(x) = g(f(x))`. Apply f first, then g. Neural network is composition: `f₃(f₂(f₁(x)))`, where each fₖ is one layer. "Deep" means many compositions. Backpropagation uses chain rule through these compositions.

Now optimization operators. **argmin** and **argmax** matter a lot in ML. They confuse people because they return input, not output.

```text
θ* = argmin_θ L(θ)
```

This says: find value of θ that makes L(θ) as small as possible, call that value θ\*. `min` gives smallest value of L itself. `argmin` gives θ that achieves it. In Python terms, `min` returns value, `argmin` returns index. When paper says "we minimize cross-entropy loss," it means we seek argmin — parameters that produce minimum loss.

```python
import numpy as np

losses = np.array([0.9, 0.3, 0.7, 0.1, 0.5])

np.min(losses)      # 0.1  — the smallest loss value
np.argmin(losses)   # 3    — the INDEX that achieves it
```

In ML training, `argmin_θ L(θ)` is what optimizer does every step — nudging θ toward value that minimizes loss. Optimization field studies how to do this efficiently.

## Norms: Measuring Size with Double Bars

Double vertical bars around something — `‖w‖` — mean **norm**. Norm measures size or length of vector or matrix. Subscript says which norm.

**L1 norm** `‖w‖₁` is sum of absolute values: `|w₁| + |w₂| + ... + |wₙ|`. Think Manhattan distance. L1 regularization (`λ‖w‖₁` in loss) pushes weights toward exactly zero, creating **sparsity**. That is Lasso regression.

**L2 norm** `‖w‖₂` is Euclidean distance: `√(w₁² + w₂² + ... + wₙ²)`. Straight-line distance. L2 regularization (`λ‖w‖₂²` — note square) pushes weights toward small values but not exact zero. That is Ridge regression. "Weight decay" means L2 regularization.

**Frobenius norm** `‖A‖_F` is L2 norm for matrices — square all elements, sum them, take square root. Shows up when regularizing neural-network weight matrices.

```python
import numpy as np

w = np.array([3.0, -4.0, 0.0, 2.0])

l1 = np.sum(np.abs(w))           # 9.0 — sum of absolute values
l2 = np.sqrt(np.sum(w ** 2))     # 5.385 — Euclidean length
# np.linalg.norm(w, 1) and np.linalg.norm(w, 2) do the same
```

Back to attention formula: `√dₖ` is square root of key dimension. Reason for division: dot products in `QKᵀ` grow with vector dimension. Without scaling, softmax shoves probability mass onto largest value and gradients get tiny. `√dₖ` normalizes values so softmax behaves well.

## Probability Notation

Probability notation has its own dialect. ML uses it everywhere. Core symbols:

`P(A)` or `p(x)` is probability of event A or probability density at point x. Convention: uppercase P for discrete probabilities, lowercase p for continuous densities. Papers break this often.

`p(y|x)` is **conditional probability** — probability of y given x. Vertical bar `|` reads as "given." `p(y|x, θ)` means probability of output y given input x and model parameters θ. That is what model computes at inference time.

`X ~ 𝒩(μ, σ²)` reads: X is distributed as Normal (Gaussian) with mean μ and variance σ². Tilde `~` means "is distributed as." Curly 𝒩 is calligraphic font for "Normal." `torch.randn()` samples from `𝒩(0, 1)`.

`𝔼[X]` is **expectation** — average value of X over infinitely many samples. Fancy 𝔼 is blackboard-bold E. In practice, approximate it with sample mean: `𝔼[X] ≈ (1/n)Σxᵢ`. When loss is written as `𝔼[L(x, y)]`, meaning is average loss over data distribution, approximated by training-batch average.

`∝` means **"proportional to."** In Bayesian ML, `p(θ|data) ∝ p(data|θ)p(θ)` says posterior is proportional to likelihood times prior. `∝` hides normalizing constant that is often intractable. That drives variational inference and MCMC.

`p(y|x)` is not scary notation. It answers: what does model predict for this input? Classifier, regression model, language model — all compute some version of `p(y|x)`. Conditional probability = model output.

## Calculus Notation: Gradients and Derivatives

If you trained neural network, you used calculus. Framework hid it with autograd. Papers still show notation.

**Partial derivative** `∂L/∂w` reads: partial derivative of L with respect to w. It asks: nudge w by tiny amount, how much does L change? Symbol ∂ signals L depends on multiple variables, and we vary only one while holding others fixed.

**Gradient** `∇_θ L` is vector of all partial derivatives: `[∂L/∂θ₁, ∂L/∂θ₂, ..., ∂L/∂θₙ]`. It points where L increases fastest. Gradient descent goes opposite way: `θ ← θ - α∇_θ L`. Whole algorithm in one line.

**Jacobian** `J` extends gradient to vector-valued functions. If function takes vector of n inputs and produces vector of m outputs, Jacobian is m × n matrix of all partial derivatives. Each row is gradient of one output with respect to all inputs. Backpropagation is chain of Jacobian-vector products under hood.

**Hessian** `H` is matrix of second derivatives — it describes curvature of loss landscape. Gradient tells downhill direction. Hessian tells whether hill is steep or gentle, curved or flat. Second-order optimizers like L-BFGS use Hessian information, or approximations, to take smarter steps than vanilla gradient descent.

Jacobian layout conventions still trip people up. Different textbooks and papers arrange rows and columns differently. If shape makes no sense in derivation, check whether author uses transposed convention. Real source of bugs in manual implementations.

## Einstein Summation: The Modern Shorthand

Einstein summation came from physics. Modern deep learning uses it heavily. Rule: **any index that appears twice in one term is summed implicitly.** No Σ needed.

Consider matrix multiplication. Standard notation: `Cᵢₖ = Σⱼ AᵢⱼBⱼₖ`. Einstein notation: `Cᵢₖ = AᵢⱼBⱼₖ`. j appears in both A and B, so j is summed over. Repeated index disappears in result.

This gets powerful with NumPy and PyTorch `einsum`, which implements Einstein notation directly:

```python
import numpy as np

A = np.random.randn(3, 4)  # 3×4 matrix
B = np.random.randn(4, 5)  # 4×5 matrix

# Matrix multiplication: j is summed over
C = np.einsum('ij,jk->ik', A, B)  # 3×5 result

# Dot product: i is summed over
a = np.random.randn(4)
b = np.random.randn(4)
dot = np.einsum('i,i->', a, b)  # scalar

# Batched matrix multiply (attention scores!)
Q = np.random.randn(8, 10, 64)  # batch=8, tokens=10, d=64
K = np.random.randn(8, 10, 64)
scores = np.einsum('bqd,bkd->bqk', Q, K)  # 8×10×10
```

Last example is core of self-attention. `Q` and `K` share batch dimension `b` (kept in output) and feature dimension `d` (summed over — present in both inputs, absent in output). Result is score matrix for each batch, with one score for every query-key pair. That is `QKᵀ` from attention formula, written as one string.

Complex einsum patterns still make many people write shapes on paper. Fine. Goal is not speed. Goal is precision.

## Blackboard Bold and Calligraphic Fonts

ML papers use fancy fonts to separate types of mathematical objects. Pure convention. Fonts carry no math content. Recognizing them speeds reading.

**Blackboard bold** (hollow letters) is used for number sets and operators:

`ℝ` is real numbers. `ℝⁿ` is n-dimensional real space. When paper says `x ∈ ℝ⁷⁶⁸`, meaning is x is vector with 768 real-valued components — like BERT embedding. `ℤ` is integers. `ℕ` is natural numbers. `𝔼` is expectation. `ℙ` is probability.

**Calligraphic** (curly letters) is used for sets, spaces, distributions, and loss functions:

𝒟 is usually dataset or data distribution. 𝒩 is Normal distribution. `ℒ` is loss function (some papers use 𝒥 for objective instead). 𝒳 and 𝒴 are input and output spaces. `ℋ` is hypothesis class — set of all functions model architecture can represent.

When you see `𝒟 = {(x⁽ⁱ⁾, y⁽ⁱ⁾)}ᵢ₌₁ⁿ`, meaning is dataset 𝒟 with n input-output pairs. Many conventions collide there: calligraphic 𝒟, set-builder braces, parenthesized superscripts for sample indices, subscript-to-superscript range on index. Read that line, read most ML papers.

## Logarithms and Exponentials: The Numerical Trick

**Natural logarithm** `ln(x)` is inverse of exponential `eˣ`. Key ML trick: `ln(a · b) = ln(a) + ln(b)`. Products become sums.

Remember likelihood `P(data) = ΠᵢP(xᵢ)` that underflows to zero? Take log: `ln P(data) = Σᵢ ln P(xᵢ)`. Now you have sum of manageable negative numbers. This is **log-likelihood**. Maximizing it is same as maximizing likelihood because log is monotonically increasing. Then negate it — optimizers minimize, not maximize — and you get **negative log-likelihood**, which for classification is **cross-entropy loss**:

```text
L = -(1/n) Σᵢ [yᵢ ln(pᵢ) + (1-yᵢ) ln(1-pᵢ)]
```

Three names, same thing: minimize negative log-likelihood, minimize cross-entropy, maximize likelihood. Pattern behind most loss functions: write probabilistic model, take likelihood, apply log, negate, average.

```python
import numpy as np

y = np.array([1, 0, 1, 1])               # true labels
p = np.clip([0.9, 0.1, 0.8, 0.7], 1e-15, 1-1e-15)  # predictions (clipped!)

bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
loss = np.mean(bce)  # ~0.1976
```

`clip` is non-negotiable. `ln(0)` is negative infinity, and it produces NaN in gradients. If training loss shows `NaN` or `inf`, first check for zeros entering log.

**softmax** also lives here: `softmax(zᵢ) = eᶻⁱ / Σⱼ eᶻʲ`. It takes raw scores (logits) and converts them to probabilities that sum to 1. Exponential makes everything positive. Denominator normalizes. In attention formula, softmax turns raw attention scores `QKᵀ/√dₖ` into probability distribution over keys for each query.

## Putting It All Together: Reading the Attention Formula

Destination reached. Read starting formula symbol by symbol:

```text
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V
```

**Q, K, V** — uppercase letters, so matrices. Q is query matrix (shape: tokens × d\_model). K is key matrix. V is value matrix. Each row is one token representation.

**Kᵀ** — superscript T means transpose. Flip K so shape goes from (tokens × dₖ) to (dₖ × tokens). Then matrix multiplication works: (tokens × dₖ) · (dₖ × tokens) = (tokens × tokens).

**QKᵀ** — matrix multiplication of Q and transposed K. Result is (tokens × tokens) matrix where each entry is dot-product similarity between query token and key token. These are attention scores — which queries attend to which keys.

**dₖ** — lowercase d with subscript k. Scalar. Dimensionality of key vectors. Subscript is label, not index.

**√dₖ** — square root of that scalar. We divide by it so dot products do not grow too large and saturate softmax.

**softmax(…)** — function that converts scaled scores to probabilities. Each row of result sums to 1. Now each query has probability distribution over all keys.

**softmax(…) V** — matrix-multiply attention weights with V. This is weighted sum of value vectors. Each query output is blend of all value vectors, weighted by how much attention query pays to each key.

Done. One formula, twelve notation concepts. Now it reads like code.

#### The Pattern You'll See Everywhere

Almost every ML loss function follows same template: write probabilistic model, take likelihood (product with Π), apply logarithm (sum with Σ), negate it (because we minimize), average over dataset. Cross-entropy, KL divergence, variational lower bounds — all come from this recipe. See pattern, new loss functions stop looking scary.

Started with Greek letters killing browser tabs. Ended by reading one of modern AI's most important formulas symbol by symbol. Along way, we learned visual conventions for scalars, vectors, and matrices. We met ten Greek letters that cover most of ML. We untangled overloaded subscripts and superscripts. We decoded decorators, summation, products, norms, probability notation, calculus operators, Einstein summation, and fancy fonts papers use to separate mathematical objects.

Next time ML paper shows wall of notation, do not close tab. Slow down, identify each symbol, translate piece by piece — same way we translated attention formula. You have decompression algorithm now. Rest is practice.

## Recall

1. What does bold uppercase **W** usually mean, and what does lowercase italic *x* usually mean?
2. What is the difference between `x²`, `x⁽²⁾` and `Xᵀ`?
3. What does `argmin_θ L(θ)` return, compared with `min`?
4. Why do we take logs of a product of probabilities?
5. Why does the attention formula divide by `√dₖ`?

<details><summary>Answers</summary>

1. Bold uppercase is a matrix (two-dimensional array). Lowercase italic is a scalar (one number).
2. `x²` is an exponent (x squared). `x⁽²⁾` with parentheses is the second training sample, an index. `Xᵀ` is the transpose of matrix X.
3. `argmin` returns the θ that makes L smallest (the input, like an index). `min` returns the smallest value of L itself.
4. Multiplying many numbers smaller than 1 underflows to zero. `ln(a · b) = ln(a) + ln(b)` turns the product into a manageable sum (log-likelihood).
5. Dot products in `QKᵀ` grow with vector dimension. Without scaling, softmax pushes almost all mass onto the largest value and gradients get tiny.

</details>

## Related on BackpropBytes

- [einsum and tensor contractions](../learn/24-einsum-and-tensor-contractions.html)
- [045 — einsum — The Universal Tensor Language](../topics/045-einsum-the-universal-tensor-language.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
