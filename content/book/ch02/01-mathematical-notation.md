# Mathematical Notation

## Idea

Math notation in ML papers is a short code. Each symbol maps to a code idea you already know. Learn the lookup table, and a formula like the attention formula reads like Python.

## Picture

```mermaid
flowchart LR
    accTitle: Mathematical Notation
    accDescr: Flowchart: Symbol on the page; Object type scalar, vector, matrix, tensor; Greek letters θ α λ σ μ; Sub and superscripts index, sample, power, transpose; Operators Σ Π ∇ ‖·‖ ...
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

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Four object types: a scalar is one number, a vector is a 1D list, a matrix is a 2D grid, a tensor has 3 or more axes. Each extra axis adds one index."><title>Four object types: a scalar is one number, a vector is a 1D list, a matrix is a 2D grid, a tensor has 3 or more axes. Each extra axis adds one index.</title><desc>Each object type adds one axis and one index; Q, K and V are uppercase, so they are matrices.</desc>
<text class="h" x="60" y="24" text-anchor="middle">scalar</text>
<text class="s m mono" x="60" y="44" text-anchor="middle">x</text>
<text class="h" x="180" y="24" text-anchor="middle">vector</text>
<text class="s m mono" x="180" y="44" text-anchor="middle">bold x</text>
<text class="h" x="300" y="24" text-anchor="middle">matrix</text>
<text class="s m mono" x="300" y="44" text-anchor="middle">bold X</text>
<text class="h" x="420" y="24" text-anchor="middle">tensor</text>
<text class="s m mono" x="420" y="44" text-anchor="middle">curly X</text>
<rect class="bxa" x="38" y="86" width="44" height="30" rx="3"/>
<text class="mono" x="60" y="105.9" text-anchor="middle">0.01</text>
<rect class="bxa" x="160" y="62" width="40" height="26" rx="0"/>
<text class="mono" x="180" y="79.9" text-anchor="middle">1.0</text>
<rect class="bxa" x="160" y="88" width="40" height="26" rx="0"/>
<text class="mono" x="180" y="105.9" text-anchor="middle">2.0</text>
<rect class="bxa" x="160" y="114" width="40" height="26" rx="0"/>
<text class="mono" x="180" y="131.9" text-anchor="middle">3.0</text>
<rect class="bxa" x="258" y="62" width="28" height="26"/>
<rect class="bxa" x="286" y="62" width="28" height="26"/>
<rect class="bxa" x="314" y="62" width="28" height="26"/>
<rect class="bx" x="258" y="88" width="28" height="26"/>
<rect class="bx" x="286" y="88" width="28" height="26"/>
<rect class="bx" x="314" y="88" width="28" height="26"/>
<rect class="bx" x="258" y="114" width="28" height="26"/>
<rect class="bx" x="286" y="114" width="28" height="26"/>
<rect class="bx" x="314" y="114" width="28" height="26"/>
<rect class="bx" x="408" y="62" width="60" height="60"/>
<rect class="bx" x="400" y="72" width="60" height="60"/>
<rect class="bxa" x="392" y="82" width="60" height="60"/>
<path class="gr" d="M412,82 H452 M412,102 H452 M412,122 H452 M412,82 V142 M432,82 V142"/>
<text class="s" x="60" y="166" text-anchor="middle">0 axes</text>
<text class="s ac mono" x="60" y="186" text-anchor="middle">x</text>
<text class="s" x="180" y="166" text-anchor="middle">1 axis</text>
<text class="s ac mono" x="180" y="186" text-anchor="middle">x[i]</text>
<text class="s" x="300" y="166" text-anchor="middle">2 axes</text>
<text class="s ac mono" x="300" y="186" text-anchor="middle">X[i][j]</text>
<text class="s" x="420" y="166" text-anchor="middle">3+ axes</text>
<text class="s ac mono" x="420" y="186" text-anchor="middle">X[b][i][j]</text>
<line class="gr" x1="20" y1="202" x2="460" y2="202"/>
<text class="s" x="20" y="222">Q, K, V are uppercase: matrices</text>
<text class="s m" x="20" y="240">tokens in rows, features in columns</text>
</svg>
<figcaption>Each object type adds one axis and one index; Q, K and V are uppercase, so they are matrices.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The superscript slot can mean sample index, power, transpose or inverse. The subscript slot can mean an index or a label."><title>The superscript slot can mean sample index, power, transpose or inverse. The subscript slot can mean an index or a label.</title><desc>One slot, many jobs: read the symbol it sits on and the context to know which job it does.</desc>
<defs><marker id="b0201b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same spot, different jobs</text>
<rect class="bxa" x="20" y="92" width="140" height="36" rx="5"/>
<text x="90" y="114.9" text-anchor="middle">superscript</text>
<rect class="bx" x="200" y="40" width="270" height="30" rx="4"/>
<text class="mono ac" x="214" y="60">x⁽³⁾</text>
<text x="270" y="60">3rd training sample</text>
<path class="ln" d="M160,110 C180,110 178,55 198,55" marker-end="url(#b0201b)"/>
<rect class="bx" x="200" y="76" width="270" height="30" rx="4"/>
<text class="mono ac" x="214" y="96">x²</text>
<text x="270" y="96">power: x squared</text>
<path class="ln" d="M160,110 C180,110 178,91 198,91" marker-end="url(#b0201b)"/>
<rect class="bx" x="200" y="112" width="270" height="30" rx="4"/>
<text class="mono ac" x="214" y="132">Xᵀ</text>
<text x="270" y="132">transpose of X</text>
<path class="ln" d="M160,110 C180,110 178,127 198,127" marker-end="url(#b0201b)"/>
<rect class="bx" x="200" y="148" width="270" height="30" rx="4"/>
<text class="mono ac" x="214" y="168">W⁻¹</text>
<text x="270" y="168">inverse of W</text>
<path class="ln" d="M160,110 C180,110 178,163 198,163" marker-end="url(#b0201b)"/>
<line class="gr" x1="20" y1="192" x2="460" y2="192"/>
<rect class="bxa" x="20" y="216" width="140" height="36" rx="5"/>
<text x="90" y="238.9" text-anchor="middle">subscript</text>
<rect class="bx" x="200" y="204" width="270" height="30" rx="4"/>
<text class="mono ac" x="214" y="224">xᵢ</text>
<text x="270" y="224">index: x[i]</text>
<path class="ln" d="M160,234 C180,234 178,219 198,219" marker-end="url(#b0201b)"/>
<rect class="bx" x="200" y="240" width="270" height="30" rx="4"/>
<text class="mono ac" x="214" y="260">dₖ</text>
<text x="270" y="260">label: key size</text>
<path class="ln" d="M160,234 C180,234 178,255 198,255" marker-end="url(#b0201b)"/>
<text class="s m" x="20" y="290">Parens on top: sample. No parens: power.</text>
</svg>
<figcaption>One slot, many jobs: read the symbol it sits on and the context to know which job it does.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="MSE worked out: four squared differences of 0.04 add to 0.16, then divide by n equals 4 to get 0.04."><title>MSE worked out: four squared differences of 0.04 add to 0.16, then divide by n equals 4 to get 0.04.</title><desc>Σ is a loop that adds the last column; dividing by n = 4 gives the mean, 0.04.</desc>
<defs><marker id="b0201ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0201c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="34" y="28" text-anchor="middle">i</text>
<text class="s mono" x="94" y="28" text-anchor="middle">y</text>
<text class="s mono" x="160" y="28" text-anchor="middle">ŷ</text>
<text class="s mono" x="236" y="28" text-anchor="middle">y − ŷ</text>
<text class="s mono" x="330" y="28" text-anchor="middle">(y − ŷ)²</text>
<text class="s m" x="34" y="61" text-anchor="middle">1</text>
<rect class="bx" x="70" y="40" width="48" height="28" rx="3"/>
<text class="mono" x="94" y="58.9" text-anchor="middle">3.0</text>
<rect class="bx" x="136" y="40" width="48" height="28" rx="3"/>
<text class="mono" x="160" y="58.9" text-anchor="middle">2.8</text>
<rect class="bx" x="206" y="40" width="60" height="28" rx="3"/>
<text class="mono" x="236" y="58.9" text-anchor="middle">0.2</text>
<rect class="bxa" x="296" y="40" width="68" height="28" rx="3"/>
<text class="mono" x="330" y="58.9" text-anchor="middle">0.04</text>
<text class="s m" x="34" y="93" text-anchor="middle">2</text>
<rect class="bx" x="70" y="72" width="48" height="28" rx="3"/>
<text class="mono" x="94" y="90.9" text-anchor="middle">5.0</text>
<rect class="bx" x="136" y="72" width="48" height="28" rx="3"/>
<text class="mono" x="160" y="90.9" text-anchor="middle">5.2</text>
<rect class="bx" x="206" y="72" width="60" height="28" rx="3"/>
<text class="mono" x="236" y="90.9" text-anchor="middle">−0.2</text>
<rect class="bxa" x="296" y="72" width="68" height="28" rx="3"/>
<text class="mono" x="330" y="90.9" text-anchor="middle">0.04</text>
<text class="s m" x="34" y="125" text-anchor="middle">3</text>
<rect class="bx" x="70" y="104" width="48" height="28" rx="3"/>
<text class="mono" x="94" y="122.9" text-anchor="middle">2.5</text>
<rect class="bx" x="136" y="104" width="48" height="28" rx="3"/>
<text class="mono" x="160" y="122.9" text-anchor="middle">2.3</text>
<rect class="bx" x="206" y="104" width="60" height="28" rx="3"/>
<text class="mono" x="236" y="122.9" text-anchor="middle">0.2</text>
<rect class="bxa" x="296" y="104" width="68" height="28" rx="3"/>
<text class="mono" x="330" y="122.9" text-anchor="middle">0.04</text>
<text class="s m" x="34" y="157" text-anchor="middle">4</text>
<rect class="bx" x="70" y="136" width="48" height="28" rx="3"/>
<text class="mono" x="94" y="154.9" text-anchor="middle">7.0</text>
<rect class="bx" x="136" y="136" width="48" height="28" rx="3"/>
<text class="mono" x="160" y="154.9" text-anchor="middle">6.8</text>
<rect class="bx" x="206" y="136" width="60" height="28" rx="3"/>
<text class="mono" x="236" y="154.9" text-anchor="middle">0.2</text>
<rect class="bxa" x="296" y="136" width="68" height="28" rx="3"/>
<text class="mono" x="330" y="154.9" text-anchor="middle">0.04</text>
<path class="la" d="M366,54 H376 V152 H366"/>
<path class="la" d="M376,103 H392" marker-end="url(#b0201ca)"/>
<rect class="bxa" x="394" y="86" width="78" height="34" rx="5"/>
<text class="mono" x="433" y="107.9" text-anchor="middle">Σ = 0.16</text>
<path class="ln" d="M433,120 V150" marker-end="url(#b0201c)"/>
<text class="s" x="440" y="142">÷ 4</text>
<rect class="bxo" x="394" y="152" width="78" height="34" rx="5"/>
<text class="mono" x="433" y="173.9" text-anchor="middle">0.04</text>
<text class="s ok" x="433" y="204" text-anchor="middle">MSE</text>
<text class="s mono" x="20" y="210">for i in 1..n:  add (yᵢ − ŷᵢ)²</text>
<text class="s m" x="20" y="236">then divide by n</text>
</svg>
<figcaption>Σ is a loop that adds the last column; dividing by n = 4 gives the mean, 0.04.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 440 284" role="img" aria-label="Bar chart of losses 0.9, 0.3, 0.7, 0.1, 0.5 at index 0 to 4. min is the smallest height, 0.1. argmin is its position, index 3."><title>Bar chart of losses 0.9, 0.3, 0.7, 0.1, 0.5 at index 0 to 4. min is the smallest height, 0.1. argmin is its position, index 3.</title><desc>min reads the height of the lowest bar (0.1); argmin reads where that bar stands (index 3).</desc>
<path class="ln" d="M60,40 V200 H410"/>
<text class="s m" x="20" y="30">loss</text>
<rect class="bx" x="78" y="56" width="40" height="144"/>
<text class="s" x="98" y="50" text-anchor="middle">0.9</text>
<text class="s m" x="98" y="218" text-anchor="middle">0</text>
<rect class="bx" x="146" y="152" width="40" height="48"/>
<text class="s" x="166" y="146" text-anchor="middle">0.3</text>
<text class="s m" x="166" y="218" text-anchor="middle">1</text>
<rect class="bx" x="214" y="88" width="40" height="112"/>
<text class="s" x="234" y="82" text-anchor="middle">0.7</text>
<text class="s m" x="234" y="218" text-anchor="middle">2</text>
<rect class="bxo" x="282" y="184" width="40" height="16"/>
<text class="s" x="302" y="178" text-anchor="middle">0.1</text>
<text class="s ok" x="302" y="218" text-anchor="middle">3</text>
<rect class="bx" x="350" y="120" width="40" height="80"/>
<text class="s" x="370" y="114" text-anchor="middle">0.5</text>
<text class="s m" x="370" y="218" text-anchor="middle">4</text>
<path class="lo dash" d="M60,184 H280"/>
<text class="s ok" x="54" y="188" text-anchor="end">0.1</text>
<text class="s m" x="230" y="236" text-anchor="middle">index</text>
<text class="s mono" x="20" y="258">min(losses)</text>
<text class="s mono" x="140" y="258">= 0.1</text>
<text class="s m" x="200" y="258">the value (height)</text>
<text class="s mono ok" x="20" y="276">argmin(losses)</text>
<text class="s mono ok" x="140" y="276">= 3</text>
<text class="s m" x="200" y="276">the index (position)</text>
</svg>
<figcaption>min reads the height of the lowest bar (0.1); argmin reads where that bar stands (index 3).</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="einsum bqd,bkd to bqk: b is in both inputs and the output so it is kept, d is in both inputs but not the output so it is summed, q and k become the result axes."><title>einsum bqd,bkd to bqk: b is in both inputs and the output so it is kept, d is in both inputs but not the output so it is summed, q and k become the result axes.</title><desc>Letters in both inputs but not the output (d) are summed away; letters in the output (b, q, k) stay.</desc>
<text class="s mono" x="20" y="22">einsum('bqd,bkd-&gt;bqk', Q, K)</text>
<text class="h" x="26" y="58" text-anchor="middle">Q</text>
<rect class="bxo" x="48" y="36" width="64" height="32" rx="4"/>
<text class="mono" x="80" y="56.9" text-anchor="middle">b 8</text>
<rect class="bxa" x="118" y="36" width="64" height="32" rx="4"/>
<text class="mono" x="150" y="56.9" text-anchor="middle">q 10</text>
<rect class="bxw" x="188" y="36" width="64" height="32" rx="4"/>
<text class="mono" x="220" y="56.9" text-anchor="middle">d 64</text>
<text class="s mono m" x="262" y="57">(8, 10, 64)</text>
<text class="h" x="26" y="102" text-anchor="middle">K</text>
<rect class="bxo" x="48" y="80" width="64" height="32" rx="4"/>
<text class="mono" x="80" y="100.9" text-anchor="middle">b 8</text>
<rect class="bxa" x="118" y="80" width="64" height="32" rx="4"/>
<text class="mono" x="150" y="100.9" text-anchor="middle">k 10</text>
<rect class="bxw" x="188" y="80" width="64" height="32" rx="4"/>
<text class="mono" x="220" y="100.9" text-anchor="middle">d 64</text>
<text class="s mono m" x="262" y="101">(8, 10, 64)</text>
<line class="gr" x1="48" y1="130" x2="250" y2="130"/>
<text class="h" x="26" y="166" text-anchor="middle">S</text>
<rect class="bxo" x="48" y="144" width="64" height="32" rx="4"/>
<text class="mono" x="80" y="164.9" text-anchor="middle">b 8</text>
<rect class="bxa" x="118" y="144" width="64" height="32" rx="4"/>
<text class="mono" x="150" y="164.9" text-anchor="middle">q 10</text>
<rect class="bxa" x="188" y="144" width="64" height="32" rx="4"/>
<text class="mono" x="220" y="164.9" text-anchor="middle">k 10</text>
<text class="s mono m" x="262" y="165">(8, 10, 10)</text>
<rect class="bx" x="412" y="40" width="60" height="60"/>
<rect class="bx" x="404" y="48" width="60" height="60"/>
<rect class="bxa" x="396" y="56" width="60" height="60"/>
<path class="gr" d="M396,71 H456 M396,86 H456 M396,101 H456 M411,56 V116 M426,56 V116 M441,56 V116"/>
<text class="s" x="430" y="136" text-anchor="middle">S: 8 grids</text>
<text class="s m" x="430" y="152" text-anchor="middle">10 × 10</text>
<line class="gr" x1="20" y1="192" x2="460" y2="192"/>
<rect class="bxo" x="20" y="206" width="14" height="14" rx="2"/>
<text class="s" x="44" y="218">b: in inputs and output: kept</text>
<rect class="bxw" x="20" y="228" width="14" height="14" rx="2"/>
<text class="s" x="44" y="240">d: in both inputs only: summed</text>
<rect class="bxa" x="20" y="250" width="14" height="14" rx="2"/>
<text class="s" x="44" y="262">q, k: one input each: result axes</text>
</svg>
<figcaption>Letters in both inputs but not the output (d) are summed away; letters in the output (b, q, k) stay.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 470 300" role="img" aria-label="Recipe: likelihood is a product that underflows; take log to get a sum; negate because optimizers minimize; average to get cross-entropy."><title>Recipe: likelihood is a product that underflows; take log to get a sum; negate because optimizers minimize; average to get cross-entropy.</title><desc>Product, then log, then negate, then average: the steps that turn a likelihood into the cross-entropy loss.</desc>
<defs><marker id="b0201f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0201fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="104" height="40" rx="5"/>
<text class="s" x="72" y="44.2" text-anchor="middle">likelihood</text>
<path class="ln" d="M124,40 H146" marker-end="url(#b0201f)"/>
<rect class="bxw" x="148" y="20" width="176" height="40" rx="5"/>
<text class="mono" x="236" y="44.9" text-anchor="middle">Πᵢ p(xᵢ)</text>
<text class="s wa" x="336" y="37">0.1¹⁰⁰⁰ → 0.0</text>
<text class="s wa" x="336" y="53">underflow</text>
<path class="la" d="M236,60 V84" marker-end="url(#b0201fa)"/>
<rect class="bx" x="20" y="86" width="104" height="40" rx="5"/>
<text class="s" x="72" y="110.2" text-anchor="middle">take log</text>
<path class="ln" d="M124,106 H146" marker-end="url(#b0201f)"/>
<rect class="bx" x="148" y="86" width="176" height="40" rx="5"/>
<text class="mono" x="236" y="110.9" text-anchor="middle">Σᵢ ln p(xᵢ)</text>
<text class="s m" x="336" y="103">product → sum</text>
<text class="s m" x="336" y="119">= −2302.6, safe</text>
<path class="la" d="M236,126 V150" marker-end="url(#b0201fa)"/>
<rect class="bx" x="20" y="152" width="104" height="40" rx="5"/>
<text class="s" x="72" y="176.2" text-anchor="middle">negate</text>
<path class="ln" d="M124,172 H146" marker-end="url(#b0201f)"/>
<rect class="bx" x="148" y="152" width="176" height="40" rx="5"/>
<text class="mono" x="236" y="176.9" text-anchor="middle">−Σᵢ ln p(xᵢ)</text>
<text class="s m" x="336" y="169">we minimize,</text>
<text class="s m" x="336" y="185">not maximize</text>
<path class="la" d="M236,192 V216" marker-end="url(#b0201fa)"/>
<rect class="bx" x="20" y="218" width="104" height="40" rx="5"/>
<text class="s" x="72" y="242.2" text-anchor="middle">average</text>
<path class="ln" d="M124,238 H146" marker-end="url(#b0201f)"/>
<rect class="bxo" x="148" y="218" width="176" height="40" rx="5"/>
<text class="mono" x="236" y="242.9" text-anchor="middle">−(1/n) Σᵢ ln p(xᵢ)</text>
<text class="s ok" x="336" y="235">cross-entropy</text>
<text class="s ok" x="336" y="251">(NLL)</text>
<text class="s m" x="20" y="288">1000 values of 0.1: same data, two ways.</text>
</svg>
<figcaption>Product, then log, then negate, then average: the steps that turn a likelihood into the cross-entropy loss.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 440" role="img" aria-label="Attention data flow: Q (n by dk) times K transpose (dk by n) gives an n by n score matrix, scaled by root dk, softmax per row, then times V (n by dv) gives the n by dv output."><title>Attention data flow: Q (n by dk) times K transpose (dk by n) gives an n by n score matrix, scaled by root dk, softmax per row, then times V (n by dv) gives the n by dv output.</title><desc>Follow the shapes: two n × dₖ matrices make an n × n score grid, and multiplying by V brings it back to one row per token.</desc>
<defs><marker id="b0201ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">n = number of tokens</text>
<rect class="bxa" x="50" y="36" width="100" height="46" rx="5"/>
<text class="mono" x="100" y="54.9" text-anchor="middle">Q</text>
<text class="mono" x="100" y="72.9" text-anchor="middle">n × dₖ</text>
<rect class="bxa" x="190" y="36" width="100" height="46" rx="5"/>
<text class="mono" x="240" y="54.9" text-anchor="middle">Kᵀ</text>
<text class="mono" x="240" y="72.9" text-anchor="middle">dₖ × n</text>
<path class="la" d="M100,82 C100,96 150,96 150,108" marker-end="url(#b0201ga)"/>
<path class="la" d="M240,82 C240,96 190,96 190,108" marker-end="url(#b0201ga)"/>
<rect class="bx" x="90" y="110" width="160" height="46" rx="5"/>
<text class="mono" x="170" y="128.9" text-anchor="middle">QKᵀ scores</text>
<text class="mono" x="170" y="146.9" text-anchor="middle">n × n</text>
<text class="s m" x="262" y="128">query · key for</text>
<text class="s m" x="262" y="144">every token pair</text>
<path class="la" d="M170,156 V178" marker-end="url(#b0201ga)"/>
<rect class="bx" x="90" y="180" width="160" height="36" rx="5"/>
<text class="mono" x="170" y="202.9" text-anchor="middle">÷ √dₖ</text>
<text class="s m" x="262" y="203">keeps scores small</text>
<path class="la" d="M170,216 V238" marker-end="url(#b0201ga)"/>
<rect class="bx" x="90" y="240" width="160" height="46" rx="5"/>
<text class="mono" x="170" y="258.9" text-anchor="middle">softmax by row</text>
<text class="mono" x="170" y="276.9" text-anchor="middle">n × n</text>
<text class="s m" x="262" y="258">each row sums to 1:</text>
<text class="s m" x="262" y="274">weights over keys</text>
<path class="la" d="M170,286 V308" marker-end="url(#b0201ga)"/>
<rect class="bx" x="90" y="310" width="160" height="36" rx="5"/>
<text class="mono" x="170" y="332.9" text-anchor="middle">weights × V</text>
<rect class="bxa" x="340" y="306" width="110" height="46" rx="5"/>
<text class="mono" x="395" y="324.9" text-anchor="middle">V</text>
<text class="mono" x="395" y="342.9" text-anchor="middle">n × dᵥ</text>
<path class="la" d="M340,328 H252" marker-end="url(#b0201ga)"/>
<path class="la" d="M170,346 V368" marker-end="url(#b0201ga)"/>
<rect class="bxo" x="90" y="370" width="160" height="46" rx="5"/>
<text class="mono" x="170" y="388.9" text-anchor="middle">output</text>
<text class="mono" x="170" y="406.9" text-anchor="middle">n × dᵥ</text>
<text class="s m" x="262" y="390">one blended value</text>
<text class="s m" x="262" y="406">row per token</text>
</svg>
<figcaption>Follow the shapes: two n × dₖ matrices make an n × n score grid, and multiplying by V brings it back to one row per token.</figcaption>
</figure>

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
