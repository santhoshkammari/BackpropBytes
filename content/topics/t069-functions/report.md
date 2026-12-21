# 069 — Functions

**Part:** Mathematical Foundations
**Section:** Notation & Functions
**Status:** done
**Started:** 2026-12-21
**Method:** long read first (`content/book/ch02/01-mathematical-notation.md`) → primary sources per family → cross-confirm → notes

## What we are looking at

A function is a rule that assigns to each element of one set exactly one element of another. Almost everything in ML is such a rule: a layer is a function, a loss is a function, an embedding is a function, the whole model is a function, and training is `argmin` over a family of functions. The families below are the ones that recur in papers and code.

The long read in this section already states the core: `f: A → B`, A is the domain, B the codomain, the actual outputs the range, and a neural network is a composition `f₃(f₂(f₁(x)))` whose gradients come from the chain rule. This note expands that with the specific families, their shapes, and where each one shows up.

## The one definition

- A function is a **rule plus the sets it acts between**: `f: A → B`, `x ↦ f(x)`. The domain is the set of allowed inputs, the codomain the set outputs are declared to live in, and the range (image) the set that actually occurs. Range ⊆ codomain, often strictly: `f: ℝ → ℝ`, `f(x) = x²` has range `[0, ∞)`. [checked: OpenStax College Algebra, Ximera]
- **Every input gets exactly one output.** One input with two outputs is not a function. Different inputs may share an output (`x²` sends both 2 and −2 to 4); that only breaks the inverse, not the function.
- **Composition:** `(g ∘ f)(x) = g(f(x))`, apply f first. **Inverse:** `f⁻¹` exists on the codomain only if f is bijective (one-to-one and onto); otherwise you restrict the domain first (`x²` on `[0, ∞)` has inverse `√x`).
- **In ML:** a model is `f_θ: ℝⁿ → ℝᵏ`; the hypothesis class is the set of functions reachable by varying θ; the loss is a scalar function `L(θ)`; training is `θ* = argmin_θ L(θ)`. A classifier's last layer often outputs logits, and a fixed function (softmax or sigmoid) turns them into probabilities.
- **Function composition is the architecture.** "Deep" means many compositions, and the chain rule along the composition is backpropagation.

## Linear functions

- `y = m·x + b`: `m` is the slope (`Δy/Δx`, constant for a line) and `b` the `y`-intercept (`b = f(0)`). [checked: OpenStax Precalculus / philschatz]
- **Strictly, `y = mx + b` is affine, not linear.** A linear map must satisfy `f(x + y) = f(x) + f(y)` and `f(ax) = a f(x)`; `y = mx` does, `y = mx + b` does not unless `b = 0`. In ML "linear layer" almost always means affine: `Wx + b`. [checked: Math StackExchange, jeevanjyoti notes]
- Affine maps compose to affine maps: `W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)`. This is why a stack of `nn.Linear` without an activation is just one linear layer.
- The derivative is the slope, `f'(x) = m`; in many dimensions the derivative of `Wx + b` is the matrix `W`.
- **Least squares** fits slope and intercept by minimising `Σ(yᵢ − β₀ − β₁xᵢ)²`. Setting the gradient to zero gives the normal equations `XᵀXβ = Xᵀy`, so `β̂ = (XᵀX)⁻¹Xᵀy`. For one variable, `β̂₁ = Sxy/Sxx` and `β̂₀ = ȳ − β̂₁x̄`; the fitted line always passes through `(x̄, ȳ)`. [checked: Purdue STAT512 notes, Chung Stat 312 notes]
- In a neural net the affine map inside a layer is exactly this object; `b` shifts the whole function, `W` rotates and scales.

## Polynomial functions

- `p(x) = a₀ + a₁x + … + a_d xᵈ`, degree `d` = highest index with `a_d ≠ 0`. Degree 1 is a line, degree 2 a parabola.
- **Roots** are the `x` with `p(x) = 0` (zeros). The **fundamental theorem of algebra** says a degree-`d` polynomial has exactly `d` complex roots counted with multiplicity; a real polynomial has at most `d` real roots. [checked: OpenStax, standard algebra texts]
- For a quadratic `ax² + bx + c`, the discriminant `Δ = b² − 4ac` decides: `Δ > 0` two real roots, `Δ = 0` one repeated root at `−b/2a`, `Δ < 0` no real roots (two complex conjugates). Vertex at `(−b/2a, c − b²/4a)`.
- **Horner's method** evaluates in `d` multiplications and `d` additions (O(d)) instead of computing each power (O(d²)); it is also the synthetic-division algorithm for deflating a root.
- **Taylor series** turns any smooth function into a polynomial locally: `f(x) ≈ Σ f⁽ᵏ⁾(a)/k! · (x−a)ᵏ`. The first-order term is gradient descent's model, the second-order term `gᵀδ + ½δᵀHδ` is Newton's. [checked: Grosse CSC2541 notes, Princeton COS597 notes]
- **Polynomial regression** of degree `d` has `d + 1` parameters; low degree underfits (high bias), high degree can interpolate but oscillates between points (high variance, Runge's phenomenon). The bias–variance decomposition explains the U-shaped test error. [checked: D2L generalization chapter, SciPy lecture notes]

## Exponential and logarithmic functions

- `exp(x) = eˣ` is the unique function whose derivative equals itself and `e⁰ = 1`; `e ≈ 2.71828`. Range `(0, ∞)`, domain ℝ. [checked: Wikipedia exponential function, Whitman calculus §9.3]
- `ln x` is its inverse, defined for `x > 0`: `e^{ln x} = x`, `ln(eˣ) = x`. `ln 1 = 0`.
- **The homomorphism property:** `e^{x+y} = eˣ·eʸ` and `ln(xy) = ln x + ln y`. Exp turns addition into multiplication; log turns multiplication into addition. This is the whole reason logs appear in likelihoods: a product of 1000 probabilities underflows to zero, but the sum of 1000 log-probabilities is a manageable negative number. [checked: Wikipedia, Khan Academy / LibTexts]
- Derivatives: `(eˣ)' = eˣ`, `(ln x)' = 1/x`.
- **Numerical edges:** in float64, `exp` overflows above about x = 709 (`e^709 ≈ 8.2e307`, just under `1.8e308`) and underflows toward zero around −745. Use `log1p`/`expm1` for tiny arguments, and work in log space when you can. [checked: kindatechnical derivatives table; NumPy docs]
- **Softmax** is exp plus normalisation: `pᵢ = e^{zᵢ}/Σⱼ e^{zⱼ}`. Subtract the max first: `e^{zᵢ−m}/Σ e^{zⱼ−m}` is mathematically identical and never overflows, since every exponent is ≤ 0. `logsumexp(z) = m + log Σ e^{z−m}` is the log of the denominator.
- **Cross-entropy** is `−Σ yᵢ log pᵢ`; with one-hot `y` it is `−log p_correct`. **Perplexity** is `exp(cross-entropy)`, the "effective number of choices". Natural logs give nats, base-2 logs give bits. [checked: Ultralytics glossary, InterviewBit, Cross Validated]
- **Logit** is the inverse sigmoid: `logit(p) = ln(p/(1−p))`, the log-odds. Sigmoid and logit are the exp/log pair restricted to (0,1).
- In ML: log-loss, KL divergence, mutual information, log-domain attention masks (`−∞` becomes 0 after exp), learning-rate schedules, and log-scale plots all sit on this pair.

## Trigonometric functions

- `sin` and `cos` are the coordinates of a point on the unit circle: `(cos θ, sin θ)`. `sin²θ + cos²θ = 1`, both have period 2π, range `[−1, 1]`. Radians are required for the clean derivatives: `(sin θ)' = cos θ`, `(cos θ)' = −sin θ`, and the derivatives cycle with period 4. [checked: OpenStax Calculus §3.5, MIT 18.01 notes]
- They are an orthogonal basis for periodic functions (Fourier series): any reasonable periodic function is a sum of sines and cosines. [checked: MathWorld FourierSeries, Strang ILA §10.5]
- **Sinusoidal position encoding** (original Transformer): `PE(pos, 2i) = sin(pos/10000^{2i/d})`, `PE(pos, 2i+1) = cos(pos/10000^{2i/d})`. Different dimensions oscillate at different wavelengths, from 2π to 10000·2π. [checked: Vaswani et al. 2017; RoFormer §2.2 eq. 4]
- **RoPE (rotary position embedding)** rotates q and k instead of adding a vector. In 2D, `f_q(x_m, m) = (W_q x_m)·e^{imθ}` and `f_k(x_n, n) = (W_k x_n)·e^{inθ}`; in matrix form each pair of dimensions `(2i, 2i+1)` is rotated by `mθᵢ` with `θᵢ = 10000^{−2(i−1)/d}`. [checked: Su et al., RoFormer §3.2, eqs. 13–15]
- Because `R_m` is orthogonal, `q_mᵀk_n = (R_m q)ᵀ(R_n k) = qᵀ R_{n−m} k`: the score depends only on the **relative** position `n − m`, not on either absolute position. Rotations preserve lengths, so only the angle changes. [checked: RoFormer eq. 16; orthogonal matrix properties]
- The paper also proves a **long-term decay** property of the inner product with the 10000 base, matching the intuition that distant tokens interact less. Variants (NTK-aware, YaRN) keep the formula and change the base or scale positions to extend context.
- Other ML trig: cosine similarity (`cos θ = a·b/(|a||b|)`), spectral features, Fourier neural operators, and the `sin`/`cos` pair inside every rotation.

## Activation functions

- **Sigmoid** (logistic, expit): `σ(x) = 1/(1+e⁻ˣ)`, range `(0, 1)`, `σ(0) = 0.5`. Derivative `σ'(x) = σ(x)(1−σ(x))`, maximum 0.25 at 0. Saturates at both ends, so gradients vanish for large |x|. Used for binary outputs and as gates in LSTM/GRU. [checked: multiple sources, kindatechnical table]
- **Tanh:** `tanh x = (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ)`, range `(−1, 1)`, `tanh(0) = 0`, derivative `1 − tanh²x`, maximum 1 at 0. Zero-centered, so it trains better than sigmoid in hidden layers; still saturates. Identity: `tanh x = 2σ(2x) − 1`. [checked: machine-learning-note docs, Medium/neurohive]
- **ReLU:** `max(0, x)`, range `[0, ∞)`, derivative 1 for `x > 0` and 0 for `x < 0`. Not differentiable at 0: the subdifferential is `[0, 1]`; PyTorch and JAX return 0 there. Cheap, sparse, no saturation on the positive side; units stuck negative are "dead". [checked: PyTorch Forums, Raschka FAQ, Bertoin et al.]
- **Why nonlinearity:** with only affine layers, depth collapses to one affine map. A bounded, non-constant activation gives universal approximation (Cybenko 1989, Hornik 1991); ReLU nets are piecewise-linear universal approximators. Depth buys exponentially many linear regions in the input.
- **Modern lineage:** GELU `x·Φ(x)` (Hendrycks & Gimpel 2016), SiLU/Swish `x·σ(x)`, and SwiGLU `W_down(SiLU(W_gate x) ⊙ (W_up x))` (Shazeer 2020), the FFN of PaLM, LLaMA and most open LLMs. GELU and Swish are smooth, non-monotonic ReLU relatives. [checked: Hendrycks & Gimpel; Shazeer; Raschka FAQ]

## Vector-valued functions

- `f: ℝⁿ → ℝᵐ` returns a vector: `f(x) = (f₁(x), …, f_m(x))`, each `fᵢ` a scalar function. A scalar function is the case m = 1.
- **Jacobian:** `J ∈ ℝ^{m×n}`, `Jᵢⱼ = ∂fᵢ/∂xⱼ`. Row i is the gradient of output i; column j says how every output reacts to input j. It is the best linear approximation: `f(x + δ) ≈ f(x) + Jδ`. [checked: D2L matrix calculus, kindatechnical]
- **Chain rule for vectors:** `D(g ∘ f) = Dg · Df` (Jacobian product). Backprop computes vector–Jacobian products (VJPs) from the right, forward-mode computes Jacobian–vector products (JVPs) from the left.
- Examples: `f(x) = Wx + b` has `J = W`; an elementwise activation has a diagonal Jacobian; **softmax** `p = e^z/Σe^z` has `J = diag(p) − ppᵀ`, symmetric, singular, rank `K − 1` (rows and columns sum to 0 because probabilities sum to 1 and adding a constant to all logits changes nothing). [checked: D2L §22.4, allisone notes, mattpetersen]
- **Embeddings are functions too:** a table `E ∈ ℝ^{V×d}` maps token id → row, `f(id) = E[id]`, equivalently `Eᵀ·onehot(id)`. The Jacobian with respect to the table is a selector matrix: only that row gets gradient.
- **Attention as a function:** `Attention(Q, K, V) = softmax(QKᵀ/√d_k)·V`, a map from three matrices to one, built from the dot product, softmax and a weighted sum. [checked: Vaswani §3.2]
- **Loss is scalar-valued:** `L: ℝ^P → ℝ` (P parameters). Its "Jacobian" is the gradient, a `1 × P` row by convention; optimizers only need that row times a learning rate.
- **A transformer block, one function per line:** embedding lookup `ℝ^V → ℝ^{T×d}` → layer norm `ℝ^d → ℝ^d` → QKV affines → scaled dot-product attention → residual add → MLP with SwiGLU → residual add → final affine to logits `ℝ^d → ℝ^V` → softmax → cross-entropy (scalar).

## Numbers worth remembering

| Function | Formula | Domain | Range | Derivative | In ML |
|---|---|---|---|---|---|
| linear | `mx + b` | ℝ | ℝ | `m` | `Wx + b`, regression |
| quadratic | `ax² + bx + c` | ℝ | `[c − b²/4a, ∞)` if a > 0 | `2ax + b` | quadratic loss, Taylor |
| exp | `eˣ` | ℝ | (0, ∞) | `eˣ` | softmax, log-likelihood |
| log | `ln x` | (0, ∞) | ℝ | `1/x` | cross-entropy, KL |
| sin / cos | unit circle | ℝ | [−1, 1] | `cos / −sin` | positional encoding, RoPE |
| sigmoid | `1/(1+e⁻ˣ)` | ℝ | (0, 1) | `σ(1−σ)` ≤ 0.25 | gates, binary output |
| tanh | `(eˣ−e⁻ˣ)/(eˣ+e⁻ˣ)` | ℝ | (−1, 1) | `1−tanh²` ≤ 1 | RNN state, LSTM |
| ReLU | `max(0,x)` | ℝ | [0, ∞) | 1 or 0 | hidden layers |
| softmax | `e^{zᵢ}/Σe^{zⱼ}` | ℝᴷ | simplex | `diag(p) − ppᵀ` | attention, classifier |
| Jacobian | `∂fᵢ/∂xⱼ` | ℝⁿ | ℝ^{m×n} | — | backprop, vector outputs |

## Ties to the rest of the curriculum

- ↪ *next:* the activation lineage (topic 183, `05 Deep Learning › Activations & Initialization`) picks up sigmoid → tanh → ReLU → GELU/SiLU → SwiGLU in detail.
- Polynomials reappear in Taylor approximations and optimizer derivations (part 03, calculus); exp/log in information theory (part 03) and softmax (attention); trig in positional encodings and RoPE; Jacobians in backpropagation (part 03) and every layer's backward pass.

## Sources read

- Long read: `content/book/ch02/01-mathematical-notation.md` (functions, mappings, Jacobian, gradient sections).
- OpenStax, *College Algebra* / *Calculus Vol. 1*: quadratic functions, trig derivatives, functions and domain.
- D2L, *Matrix Calculus* §22.4 (softmax Jacobian) and *Generalization* (polynomial bias–variance).
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864 (RoPE derivation, eqs. 13–16, 35–37).
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 (sinusoidal PE, scaled dot-product attention).
- Hendrycks & Gimpel, *Gaussian Error Linear Units*, arXiv:1606.08415; Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202.
- Glorot, Bordes & Bengio, *Deep Sparse Rectifier Neural Networks*, AISTATS 2011; Nair & Hinton, *Rectified Linear Units Improve Restricted Boltzmann Machines*, ICML 2010.
- PyTorch docs, *Autograd mechanics* (gradients for non-differentiable functions) and `torch.nn.ReLU`; PyTorch Forums on ReLU′(0).
- Bertoin et al., *Numerical influence of ReLU′(0) on backpropagation*, arXiv:2106.12915.
- Grosse, *Taylor Approximations* (CSC2541), Princeton COS597 lecture notes (Hessian).
- Purdue STAT512 / Stat 312 / D2L regression notes (least squares, normal equations).
- MathWorld *Fourier Series*; Strang, *Introduction to Linear Algebra* §10.5.
- Wikipedia: *Exponential function*, *Orthogonal matrix*; Whitman calculus §9.3.
- Ultralytics *Perplexity* glossary, InterviewBit perplexity notes, Cross Validated *What is perplexity?*.
- kindatechnical, *Derivatives as Local Linear Approximation*; allisone matrix-calculus notes; mattpetersen *Softmax with cross-entropy*; Raschka FAQ *Why is ReLU not differentiable at 0?*
