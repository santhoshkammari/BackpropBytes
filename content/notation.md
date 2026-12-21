# Notation

Every page on BackpropBytes follows this guide, so the same symbol means the same thing everywhere. A page that must break a rule says so next to the formula.

## Idea

Math notation is a compression scheme, and a page only stays readable if its symbols decode the same way each time. These are the conventions for objects, shapes, indices, logs and units. When in doubt: write less, define the symbol once, and give the shape and the unit.

## Objects: scalar, vector, matrix, tensor

| Object | Written | Example | Shape |
|---|---|---|---|
| scalar | lowercase | x, n, α | () |
| vector | lowercase, subscript for a component | x, xᵢ, hₜ | (d,) |
| matrix | uppercase | W, X, A | (m, n) |
| tensor | uppercase with named axes | X | (B, T, C) |

- Case carries the type: lowercase for scalars and vectors, uppercase for matrices and higher tensors.
- Bold (**x**, **W**) and calligraphic (𝒳) letters are only for quoting a paper's typography. On this site plain letters are the convention.
- A vector is a column by default. vᵢ is its i-th component; vᵀ is the row vector, used only when the distinction matters.
- Greek letters are scalars unless stated: α learning rate, λ regularization strength, θ parameters, μ mean, σ standard deviation, ε a small constant.
- One letter has one meaning at a time. A page may reuse a letter in a clearly separate section only if it redefines it in bold at first use ("N = parameters here"); better is a new letter. It never changes meaning inside one section or example.

## Vectors

- v = (v₁, ..., v_d), or v ∈ ℝᵈ.
- Components: vᵢ, 1-based in math (see Indexing).
- Norm: ‖v‖ is Euclidean unless a subscript says otherwise: ‖v‖₂, ‖v‖₁.
- Dot product: v · w = vᵀw = Σᵢ vᵢwᵢ, a scalar.
- Elementwise product: v ⊙ w (Hadamard). Never write v · w for it.
- Hat: v̂ = v / ‖v‖ is a unit vector; ŷ is an estimate. The page says which once.

## Matrices

- W ∈ ℝ^(m × n) has m rows and n columns.
- Element W_ij is row i, column j. Row first, always.
- Transpose Wᵀ, inverse W⁻¹, identity I.
- Matrix product: A(m, k) B(k, n) → (m, n). The inner dimensions match.
- Ordinary product: AB or A · B. Elementwise product: A ⊙ B. Kronecker product: A ⊗ B.
- Prose uses ᵀ; code uses `.T`: `W.T`, `W @ x`, and `A * B` for elementwise.

## Shapes

- Written in parentheses, comma-separated, in axis order: `(B, T, C)`.
- Give the legend once per page, before the first shape: "B = batch, T = tokens, C = channels."
- Recommended axis names: B batch, T tokens or time, D or C features (d_model, d_k, d_v for a specific width), H heads, L layers, V vocabulary, S source length. A page may use N for tokens if it says "N = sequence length" once and never uses N for anything else.
- Matrix `(m, n)` = rows, columns. Vector `(d,)`. Scalar `()`.
- One symbol per axis: `(B, H, T, d_k)`, not `(B, 8, T, 64)`. If a size is fixed, put the number in the legend: H = 8, d_k = 64.
- Pipeline arrow: `x (B, T, C) → (B, T, D)`.
- Square brackets are indexing, never a shape: `[B, T, C]` is wrong for a shape.
- Prose may say "m × n matrix"; code and figures use `(m, n)`.
- Image tensors name their framework's order: PyTorch convolution is `(B, C, H, W)`, TensorFlow is `(B, H, W, C)`. Say which.

## Indexing

- Math is 1-based: x₁ is the first element, W_ij is row 1, column 1.
- Code is 0-based: `x[0]`, `W[0, 1]`. A page that shows both says which is which.
- Time steps: hₜ for step t. h₀ is the initial state, before step 1, and is the one allowed 0.
- Sample index is a parenthesized superscript: x⁽ⁱ⁾ is the i-th training example, 1-based. xᵢ is a component. The parentheses carry the difference.
- Slices: `x[i:j]` in code excludes j. In math, x_{i:j} or "from i to j" must say whether j is included.
- "First" means index 1 in math and index 0 in code. Prefer the word when the origin does not matter.
- Layer indices count from 1 in math (layer 1 is the first) and from 0 in code (`layers[0]`).
- Do not mix x₀ and x₁ in one example unless 0 is the initial state. A diagram with 0-based array positions (argmin, pointers) is labelled "0-based".

## Logs, exponents, units

- `log` with no base is the natural logarithm (base e). `ln` means the same; a page uses one of them, not both. In code, `np.log` and `torch.log` are this function.
- `log₂` is base 2. `log₁₀` is base 10, used only when named.
- The base sets the unit: log₂ gives bits, log gives nats, log₁₀ gives hartleys. Write the unit next to the number: 0.97 nats, 0.954 bits.
- Conversion: 1 nat = 1/ln 2 bits ≈ 1.4427 bits. 1 bit = ln 2 nats ≈ 0.6931 nats.
- Entropy in bits uses log₂. Cross-entropy and KL reported by ML libraries use log (nats), because `nn.CrossEntropyLoss` is a natural log. A page that switches says "from here on, nats".
- Never mix bases in one equation, one table, or one worked example.
- exp(x) = eˣ. σ(x) = 1/(1 + e⁻ˣ) is the logistic sigmoid, not the standard deviation σ; write `sigmoid(x)` when both appear.
- softmax(z)ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ).
- Log-sum-exp: log Σᵢ exp(zᵢ) = m + log Σᵢ exp(zᵢ − m), with m = max zᵢ. Natural log.

## Typography: prose vs code

The same quantity is written for a reader in prose and for a machine in code. The table is the allowed translation, and a page does not invent a third spelling.

| Prose | Code | Meaning |
|---|---|---|
| Aᵀ | `A.T` | transpose |
| ‖x‖ | `||x||` or `x.norm()` | norm |
| √x | `sqrt(x)` | square root |
| x × y, x · y | `x * y`, `x @ y` | multiply; matrix product |
| x ⊙ y | `x * y` (NumPy) | elementwise product |
| → | `->` | flows to, maps to |
| Σᵢ | `sum(...)`, `x.sum()` | sum over i |
| xᵢ, hₜ | `x[i]`, `h[t]` | component at an index |

- Single-letter subscripts in prose use the unicode form when it exists (xᵢ, hₜ, dₖ). Multi-letter names keep the underscore (d_model, src_len). Code always uses the underscore.
- Simple powers use unicode (x², eˣ). Compound exponents use a caret with braces: e^(aᵢ − m), 2^(2i/d).
- In big-O, O(N) or O(n) is the generic size; the sentence says what N counts (layers, tokens, parameters).

## Operators and symbols

- Σ sum, Π product, ∫ integral, ∇ gradient, ∂L/∂w partial derivative, 𝔼 expectation, P probability, ~ "distributed as", ∝ proportional to, ≈ approximately, ∈ element of, ⊂ subset, → maps to or flows to, ↦ maps a point, argmin / argmax, ‖·‖ norm, |·| absolute value or determinant (the page says which).
- 𝒩(μ, σ²) is the normal distribution with mean μ and variance σ². If a page writes 𝒩(μ, σ), it says "standard deviation" once.
- p(y | x) is conditional, p(x; θ) is a likelihood with parameters θ.
- A hat (ŷ, x̂) is an estimate or a unit vector; a tilde (x̃) is transformed or approximate; a star (x*) is an optimum. Each is defined once.
- L = ℓ(x, y) is a per-sample loss, L = Σᵢ ℓᵢ a batch total, and L = (1/n) Σᵢ ℓᵢ a batch mean. Say which one a formula is, and keep one convention per page.
- 𝔼[f(X)] is the expectation; (1/n) Σᵢ f(xᵢ) is its sample estimate. Do not write E for both without saying so.

## Checklist before publishing a page

1. Every shape has a legend, given once.
2. Every log quantity has a unit (bits or nats).
3. One base per equation, table, and example.
4. The index origin is stated wherever math and code meet.
5. No symbol changes meaning on the page.
6. Prose, figure, and code agree: same symbols, same numbers, same rounding.
