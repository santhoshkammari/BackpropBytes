# 174 — Stacking Layers: The Multilayer Perceptron (report)

**Part:** 05 Deep Learning
**Section:** From Neuron to Multilayer Perceptron
**Status:** research notes
**Notes:** 29 sources in the list at the end

## 0. What this is

The multilayer perceptron (MLP) is the first architecture whose features are learned, not handed to it. One neuron draws one line; a stack of neurons with nonlinearities between them can draw a piecewise-linear boundary of almost any shape, and each layer can rewrite the data into coordinates where the next layer's job is easier. This note covers the stack equation and its shapes, what hidden layers buy geometrically and representationally, how width and depth differ, what "capacity" means once networks can memorize, how MLPs actually do on tabular data, and the practical loop of hyperparameter selection and debugging.

## 1. Core mechanism (one sentence)

An MLP is a composition of affine maps and elementwise nonlinearities, `h⁽ˡ⁾ = φ(W⁽ˡ⁾h⁽ˡ⁻¹⁾ + b⁽ˡ⁾)`, and the nonlinearity is what stops the affine maps from collapsing into one matrix; training fits every layer jointly by backpropagating the gradient of a loss through that composition.

## 2. Topics in short

### 2.1 The stack: notation, shapes, parameter count

- A layer with `n_in` inputs and `n_out` outputs is `h = φ(Wx + b)` with `W` of shape `(n_out, n_in)` and `b` of shape `(n_out,)`. Row `j` of `W` plus `b_j` is one neuron, and every neuron in a layer reads the same input vector in parallel. (d2l-mlp, sklearn-mlp)
- Parameter count for one dense layer: `n_out × (n_in + 1)`. The `+1` is the bias. A 784→256→10 MLP on Fashion-MNIST has `785×256 + 257×10 = 203,530` parameters, 26 times softmax regression's `7,850`. (d2l-mlp)
- The output layer is just another layer with a task-specific link: identity for regression, sigmoid for binary, softmax for multiclass. Everything before it is "hidden" because we never supervise those values directly.
- Terms: *depth* = number of layers (or of hidden layers, depending on the author), *width* = units per layer, *capacity* = roughly how rich a function family the architecture can express. Be explicit about which convention you mean; papers differ.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A 3-input, 4-hidden, 2-output MLP. The first dense layer has 4 by 3 weights plus 4 biases, 16 parameters; the hidden ReLU has 4 units; the second dense layer has 2 by 4 weights plus 2 biases, 10 parameters; softmax turns the 2 logits into probabilities. 26 parameters in total.">
<defs><marker id="r174a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Shapes through a 2-layer MLP</text>
<rect class="bx" x="60" y="36" width="180" height="34" rx="5"/>
<text class="mono" x="150" y="58" text-anchor="middle">x  (3,)</text>
<path class="ln" d="M150,70 V96" marker-end="url(#r174a)"/>
<rect class="bxa" x="60" y="98" width="180" height="44" rx="5"/>
<text x="150" y="117" text-anchor="middle">Linear + bias</text>
<text class="s mono" x="150" y="134" text-anchor="middle">z = W₁x + b₁</text>
<text class="s mono ac" x="256" y="116">W₁ (4×3), b₁ (4)</text>
<text class="s mono ac" x="256" y="134">(3+1)·4 = 16 params</text>
<path class="ln" d="M150,142 V168" marker-end="url(#r174a)"/>
<rect class="bxo" x="60" y="170" width="180" height="34" rx="5"/>
<text class="mono" x="150" y="192" text-anchor="middle">h = ReLU(z)  (4,)</text>
<text class="s m" x="256" y="192">one bend per unit</text>
<path class="ln" d="M150,204 V230" marker-end="url(#r174a)"/>
<rect class="bxa" x="60" y="232" width="180" height="44" rx="5"/>
<text x="150" y="251" text-anchor="middle">Linear + bias</text>
<text class="s mono" x="150" y="268" text-anchor="middle">o = W₂h + b₂</text>
<text class="s mono ac" x="256" y="250">W₂ (2×4), b₂ (2)</text>
<text class="s mono ac" x="256" y="268">(4+1)·2 = 10 params</text>
<path class="ln" d="M150,276 V298" marker-end="url(#r174a)"/>
<rect class="bxo" x="60" y="300" width="180" height="34" rx="5"/>
<text class="mono" x="150" y="322" text-anchor="middle">p = softmax(o)  (2,)</text>
<text class="s mono ok" x="256" y="322">26 params total</text>
</svg>
<figcaption>Each dense layer is a matrix plus a bias, and the parameter count is n_out × (n_in + 1): 16 + 10 = 26 here.</figcaption>
</figure>

### 2.2 Hidden layers for curved decisions

- A single neuron computes `w·x + b` and thresholds it: one half-space, one straight cut. A hidden layer of `m` units computes `m` cuts at once. The output layer then combines those `m` responses, so the final boundary is a composition of hinges: piecewise linear, with a corner wherever a hidden unit switches on or off. (d2l-mlp)
- The canonical example is XOR. The four points `(0,0),(0,1),(1,0),(1,1)` with labels `0,1,1,0` are not linearly separable: the positives sit on opposite corners. With `h = ReLU(Wx + b)`, `W = [[1,1],[1,1]]`, `b = (0,−1)` and output weights `(1,−2)`, the network computes XOR exactly: `h₁ = ReLU(x₁+x₂)` counts how many inputs are on, `h₂ = ReLU(x₁+x₂−1)` fires only when both are on, and `o = h₁ − 2h₂`. (d2l-mlp)
- Without the nonlinearity there is no point to any of this: `W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)`, a single affine map. Two layers, ten layers, a hundred layers: all one matrix. If a hidden layer is narrower than `min(n_in, n_out)` it can only *restrict* the rank of that matrix. (d2l-mlp)
- A useful complexity measure for piecewise-linear networks is the number of linear regions (the pieces of input space on which the network is affine). A shallow ReLU network with `m` units has at most `O(mⁿ⁰)` regions, polynomial in `m`, where `n₀` is the input dimension. A deep ReLU network with `L` hidden layers of width `n ≥ n₀` can compute functions with `Ω((n/n₀)^{n₀(L−1)} n^{n₀})` regions: exponential in depth. That is the formal version of "each layer folds the space again". (montufar-2014)

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A triangle wave re-folded by each layer. One layer gives 2 linear pieces, two layers give 4, three layers give 8. Each layer doubles the number of pieces, so a shallow network would need one unit per piece.">
<text class="h" x="20" y="22">Each layer folds the line again</text>
<text class="s mono m" x="20" y="74">L = 1</text>
<path class="la" d="M60,70 L230,30 L400,70"/>
<text class="s mono" x="410" y="54">2 pieces</text>
<text class="s mono m" x="20" y="154">L = 2</text>
<path class="la" d="M60,150 L145,110 L230,150 L315,110 L400,150"/>
<text class="s mono" x="410" y="134">4 pieces</text>
<text class="s mono m" x="20" y="234">L = 3</text>
<path class="la" d="M60,230 L102.5,190 L145,230 L187.5,190 L230,230 L272.5,190 L315,230 L357.5,190 L400,230"/>
<text class="s mono" x="410" y="214">8 pieces</text>
<text class="s m" x="60" y="266">each layer re-applies the same fold: pieces double, 2^L</text>
<text class="s m" x="60" y="284">a shallow net needs one unit per piece to match it</text>
</svg>
<figcaption>Composing a triangle wave with itself doubles the number of linear pieces per layer: the picture behind depth separations (Telgarsky 2016).</figcaption>
</figure>

### 2.3 Hidden layers as feature extractors

- Read the stack as: the first `L−1` layers compute a representation `h`, and the last layer is a linear predictor on top of it. The representation is learned end-to-end because the gradient of the final loss reaches every layer. (d2l-mlp)
- What the representation contains can be measured with *probes*: freeze the network, train an independent linear classifier on each layer's features, and see how decodable the label is. Alain & Bengio found linear separability increases monotonically along depth in trained Inception v3 and ResNet-50. Probe accuracy is a measure of decodability, not proof that the network *uses* that information. (alain-bengio-2016)
- In vision, visualization shows a hierarchy: layer 2 responds to corners and edge conjunctions, layer 3 to textures, layer 4 to class-specific parts, layer 5 to whole objects. The same story shows up in transfer experiments: early layers transfer almost perfectly between tasks, later layers become task-specific, and transferability falls with depth and with task distance. Splitting a network in the middle also breaks fragile co-adaptation between neighboring layers. (zeiler-fergus-2014, yosinski-2014)
- The "feature extractor" framing is descriptive, not a guarantee. Without nonlinearity the extracted features are just a linear projection of the input (a rotation and scaling, PCA-like at best). The bends are what make the features new. And learned features are not automatically human concepts; interpretability needs its own evidence. (d2l-mlp, alain-bengio-2016)

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Schematic line chart over five layers. Linear probe accuracy rises from about 25 percent at layer 1 to about 90 percent at layer 5, while transferability to a new task falls from about 90 percent to about 25 percent. The crossing illustrates general features early and task-specific features late.">
<line class="gr" x1="60" y1="220" x2="450" y2="220"/>
<line class="gr" x1="60" y1="220" x2="60" y2="60"/>
<text class="s m" x="60" y="240" text-anchor="middle">1</text>
<text class="s m" x="157" y="240" text-anchor="middle">2</text>
<text class="s m" x="255" y="240" text-anchor="middle">3</text>
<text class="s m" x="352" y="240" text-anchor="middle">4</text>
<text class="s m" x="450" y="240" text-anchor="middle">5</text>
<text class="s m" x="255" y="262" text-anchor="middle">layer</text>
<text class="s m" x="52" y="64" text-anchor="end">100%</text>
<text class="s m" x="52" y="140" text-anchor="end">50%</text>
<text class="s m" x="52" y="224" text-anchor="end">0%</text>
<path class="lo" d="M60,180 L157,164 L255,140 L352,100 L450,76"/>
<path class="la" d="M60,76 L157,100 L255,140 L352,180 L450,196"/>
<circle class="fo" cx="60" cy="180" r="3"/><circle class="fo" cx="157" cy="164" r="3"/><circle class="fo" cx="255" cy="140" r="3"/><circle class="fo" cx="352" cy="100" r="3"/><circle class="fo" cx="450" cy="76" r="3"/>
<circle class="fa" cx="60" cy="76" r="3"/><circle class="fa" cx="157" cy="100" r="3"/><circle class="fa" cx="255" cy="140" r="3"/><circle class="fa" cx="352" cy="180" r="3"/><circle class="fa" cx="450" cy="196" r="3"/>
<text class="s ok" x="70" y="258">linear probe on layer k</text>
<text class="s ac" x="270" y="258">transfer from layer k</text>
</svg>
<figcaption>Schematic of two consistent findings: deeper features are easier to decode linearly, yet less transferable, because they become task-specific.</figcaption>
</figure>

### 2.4 Width and depth tradeoffs

- The same parameter budget buys different things. Width adds parallel features inside a layer; depth adds composition between layers. For a piecewise-linear net, depth is the axis that multiplies linear regions: the deep lower bound above grows exponentially in `L`, while the shallow bound grows polynomially in `m`. (montufar-2014)
- Depth separations make this precise. Telgarsky constructs networks with `Θ(k³)` layers and `Θ(1)` nodes per layer that cannot be approximated by nets with `O(k)` layers unless those have `Ω(2^k)` nodes. The proof covers ReLU, max, indicator and other semi-algebraic gates. (telgarsky-2016)
- Depth is not free. Very deep plain MLPs are hard to optimize: gradients shrink or explode through the product of Jacobians, which motivates careful initialization, normalization and residual connections. Width is easier to optimize and parallelizes better on hardware, which is part of why very wide models train reliably. (he-2015, ioffe-szegedy-2015)
- Empirically, the axes interact. In EfficientNet's scaling study, increasing any one of depth, width or input resolution improves accuracy with diminishing returns, and balancing all three with a compound coefficient beat scaling any single axis. That result is from image models, but the lesson (tune the balance, not one knob) carries over. (tan-le-2019)
- A practical default for an MLP: start with 2–3 hidden layers of a few hundred units, get the training pipeline right, then grow depth while the model underfits and width while it still underfits but deeper stops helping. Every step is judged on validation error, not on the size of the network.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two networks side by side. Left, a wide network 4 to 12 to 2 with one nonlinear layer and 86 parameters. Right, a deep network 4 to 4 to 4 to 4 to 2 with three nonlinear layers and 70 parameters. The deep one composes more with fewer weights.">
<defs><marker id="r174b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="112" y="24" text-anchor="middle">wide</text>
<text class="h" x="352" y="24" text-anchor="middle">deep</text>
<rect class="bx" x="40" y="70" width="34" height="100" rx="4"/>
<text class="mono" x="57" y="125" text-anchor="middle">4</text>
<rect class="bxa" x="100" y="50" width="34" height="140" rx="4"/>
<text class="mono" x="117" y="125" text-anchor="middle">12</text>
<rect class="bxo" x="160" y="90" width="34" height="60" rx="4"/>
<text class="mono" x="177" y="125" text-anchor="middle">2</text>
<path class="ln" d="M74,120 H98" marker-end="url(#r174b)"/>
<path class="ln" d="M134,120 H158" marker-end="url(#r174b)"/>
<text class="s mono m" x="112" y="226" text-anchor="middle">86 params · 1 nonlinear layer</text>
<rect class="bx" x="250" y="100" width="30" height="40" rx="4"/>
<text class="mono" x="265" y="125" text-anchor="middle">4</text>
<rect class="bxa" x="295" y="100" width="30" height="40" rx="4"/>
<text class="mono" x="310" y="125" text-anchor="middle">4</text>
<rect class="bxa" x="340" y="100" width="30" height="40" rx="4"/>
<text class="mono" x="355" y="125" text-anchor="middle">4</text>
<rect class="bxa" x="385" y="100" width="30" height="40" rx="4"/>
<text class="mono" x="400" y="125" text-anchor="middle">4</text>
<rect class="bxo" x="430" y="110" width="30" height="20" rx="4"/>
<text class="mono" x="445" y="125" text-anchor="middle">2</text>
<path class="ln" d="M280,120 H293" marker-end="url(#r174b)"/>
<path class="ln" d="M325,120 H338" marker-end="url(#r174b)"/>
<path class="ln" d="M370,120 H383" marker-end="url(#r174b)"/>
<path class="ln" d="M415,120 H428" marker-end="url(#r174b)"/>
<text class="s mono m" x="360" y="226" text-anchor="middle">70 params · 3 nonlinear layers</text>
<text class="s m" x="20" y="262">Same input and output; the deep stack composes more with fewer weights.</text>
<text class="s m" x="20" y="282">More composition also means a longer gradient path to optimize.</text>
</svg>
<figcaption>Width adds units inside a layer; depth adds layers of composition. Here 4→4→4→4→2 (70 params) has three nonlinearities against 4→12→2 (86 params) with one.</figcaption>
</figure>

### 2.5 Capacity and memorization

- Parameter count is a crude proxy for capacity. The *effective* capacity also depends on the optimizer, learning rate, number of steps, initialization and explicit regularization, which is why the same architecture can underfit or memorize depending on how it is trained.
- Zhang et al. showed that standard networks trained with SGD easily fit random labels and even completely unstructured random pixels, reaching zero training error. They prove that a depth-2 network has perfect finite-sample expressivity once the number of parameters exceeds the number of data points. Consequence: zero training error says nothing about generalization, and classical complexity measures cannot explain why the same net generalizes on real labels. (zhang-2017)
- Networks are not neutral memorizers: they learn simple patterns first and only memorize noise later in training. That ordering is why early stopping and data quality matter more than raw parameter count. (arpit-2017)
- The test-error curve is not a simple U. Belkin et al. and Nakkiran et al. documented double descent: error falls, peaks near the interpolation threshold (where the model can just fit the training set), then falls again in the overparameterized regime. The peak appears model-wise, epoch-wise and sample-wise, and label noise amplifies it. "Bigger is always worse" and "bigger is always better" are both wrong; the peak is what matters. (belkin-2019, nakkiran-2020)
- Overparameterization also helps optimization: dense networks contain sparse "winning ticket" subnetworks (often 10–20% of the weights) that train to comparable accuracy from their original initialization. The extra parameters raise the chance that a trainable subnetwork exists. (frankle-carbin-2019)
- Practical reading: use a held-out set, watch both curves, regularize (weight decay, dropout, early stopping, augmentation), and do not shrink the model just because its training loss reaches zero.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Error against model capacity. Train error falls monotonically to zero at the interpolation threshold. Test error first falls, rises to a peak at the interpolation threshold, then falls again in the over-parameterized regime, below its first minimum. A dashed line marks parameters roughly equal to samples.">
<line class="gr" x1="60" y1="240" x2="450" y2="240"/>
<line class="gr" x1="60" y1="240" x2="60" y2="40"/>
<text class="s m" x="60" y="258" text-anchor="middle">small</text>
<text class="s m" x="450" y="258" text-anchor="middle">large</text>
<text class="s m" x="255" y="278" text-anchor="middle">capacity (parameters, or epochs)</text>
<text class="s m" x="24" y="142" text-anchor="middle" transform="rotate(-90 24 142)">error</text>
<path class="ln dash" d="M250,40 V240"/>
<text class="s m" x="256" y="56">params ≈ n</text>
<path class="la" d="M60,150 L140,110 L250,190 L450,85"/>
<path class="lo" d="M60,210 L250,238 L450,238"/>
<text class="s ac" x="300" y="76">test</text>
<text class="s ok" x="330" y="258">train</text>
<text class="s m" x="70" y="96">classical U</text>
<text class="s m" x="256" y="212">interpolation peak</text>
<text class="s m" x="320" y="120">modern regime</text>
</svg>
<figcaption>Double descent: the test error peaks where the model can just fit the data, then improves again as capacity grows. Training error hits zero at the peak and stays there.</figcaption>
</figure>

### 2.6 MLP on tabular data

- Preprocessing matters more than architecture here. Standardize or rank-transform numeric features, handle missing values explicitly, and encode categoricals (one-hot for low cardinality, learned embeddings for high). An MLP is sensitive to feature scale in a way trees are not. (aml4td-ch18, gorishniy-2021)
- The honest baseline on tabular data is a tree ensemble, not a neural net. On 45 datasets at about 10k training examples, Grinsztajn et al. found trees (random forest, GBT, XGBoost) outperformed a broad set of deep models, even after tuning. They attribute the gap to three properties of tabular data: uninformative features (which hurt nets more), the target function being irregular rather than smoothly compositional, and the data not being rotation-invariant (so linear combinations of features misrepresent it). The gap narrowed at 50k examples. (grinsztajn-2022)
- Tuning changes the picture. Gorishniy et al. retuned every model under one protocol and found the plain MLP and a ResNet-style MLP competitive, with an FT-Transformer best on most tasks; their conclusion is "no universally superior solution". Their tuned MLP is just `Dropout(ReLU(Linear(x)))` blocks plus a linear output. (gorishniy-2021)
- XGBoost often beats deep models on tabular tasks and needs far less tuning; an ensemble of the two does best. On the TabReD benchmark, which uses realistic time-based splits and feature-rich industrial data, simple MLPs with embeddings and GBDTs come out on top while more elaborate deep models do not. (shwartz-ziv-2022, tabred-2025)
- Choose the MLP when: the data is large, features are dense and continuous, interactions are smooth, you want shared embeddings across many categorical fields, multi-task heads, online updates or a differentiable layer inside a bigger system. Choose trees when: the data is medium-sized, features are heterogeneous and noisy, you need a strong result with little tuning, or you need interpretability. Try both, and consider a blend.

### 2.7 Hyperparameter selection

- Tune in order of impact: learning rate first, then architecture (layers, width, activation), then regularization (dropout, weight decay, label smoothing), then batch size and schedule. The learning rate is the one knob that can make a correct model look broken.
- Search on a log scale for anything multiplicative (learning rate, weight decay, dropout is usually linear). CS231n's typical starting range is `lr = 10 ** uniform(-6, 1)`; Bengio's advice is to search on a log scale first and to expand the range whenever the best value sits on the border.
- Random search beats grid search when only a few hyperparameters matter, which is the usual case: with the same budget, random search explores more distinct values of the important ones. (bergstra-bengio-2012)
- Stage the search coarse to fine: a wide range for a few epochs to find the working region, then a narrow range for longer. Abort a trial when the loss exceeds a few times its initial value. Keep one validation set unless the dataset is small, and remember that selecting the best of many configurations on one validation set is itself a learning problem that can overfit the validation set. (bengio-2012, cs231n-nn3, google-tuning-playbook)
- Modern tooling: Bayesian optimization (Optuna's TPE was used with 100 trials in Gorishniy et al.), or successive halving / ASHA when trials are expensive. Always report mean and spread over several seeds; a 1% difference from one seed is noise.

### 2.8 Debugging and iteration

- Work in order, and do not advance until the current step passes. Most "it doesn't learn" problems are found in the first four steps.
  1. **Data.** Look at many examples, the exact tensor that enters the model, the labels next to the inputs, duplicates, class balance, NaNs. Karpathy calls this "become one with the data" and it catches more bugs than any optimizer trick. (karpathy-recipe)
  2. **Loss at initialization.** With balanced `C` classes and small initial weights, softmax cross-entropy should start near `ln C`. Turn regularization off first, confirm the loss is sane, then turn it on and confirm it rises. (karpathy-recipe, cs231n-nn3)
  3. **Input-independent baseline.** Zero (or shuffle) the inputs. If the score does not get clearly worse, the model is not reading the input, or labels leak through another path.
  4. **Overfit one tiny batch.** Take 2–20 examples, turn off regularization, and raise capacity until the loss is nearly zero. If it cannot memorize them, the bug is in the model, loss, labels or optimizer wiring, not in the hyperparameters. (karpathy-recipe)
  5. **Gradient check / data-flow check.** Compare analytic and numerical gradients on a small net. For a per-example loss, backprop from example `i` and confirm gradients are zero on all other inputs; this catches batch-mixing from a wrong `view` or `transpose`.
  6. **Learning-rate sweep.** With a working pipeline, try `1e-1 … 1e-5` for a hundred steps each and find the range where loss falls. Too low looks flat; too high diverges or goes to NaN.
  7. **Then regularize, then tune, then ensemble.** One change at a time, with a baseline kept for comparison.
- Read curves before guessing: train high and val high = underfit (more capacity, train longer, better features); train low and val high = overfit (more data, augmentation, dropout, weight decay, early stopping); both low but val noisy = variance, try seeds or more validation data; loss NaN = learning rate, initialization, or bad values in the data. (goodfellow-2016, karpathy-recipe)
- Watch for silent bugs, which are the expensive kind: labels shuffled separately from features, a missing `zero_grad()`, a transpose where a view was needed, dropout or batch norm left in train mode at eval, leakage across train/val, a metric that disagrees with the loss, and class imbalance hiding behind accuracy.

<figure class="dg">
<svg viewBox="0 0 480 430" role="img" aria-label="A six-step debugging ladder. First look at the data, then check the loss at initialization is about log C, then zero the inputs and confirm the score gets worse, then overfit a tiny batch, then sweep the learning rate, and only then add capacity, regularize and tune. Each step must pass before the next.">
<defs><marker id="r174c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="60" y="20" width="330" height="46" rx="6"/>
<text x="76" y="40">1 · Look at the data</text>
<text class="s m" x="76" y="57">labels match inputs, no duplicates, check balance, NaNs</text>
<path class="ln" d="M225,66 V88" marker-end="url(#r174c)"/>
<rect class="bx" x="60" y="90" width="330" height="46" rx="6"/>
<text x="76" y="110">2 · Check the loss at init</text>
<text class="s m" x="76" y="127">about ln C for C balanced classes; regularization off</text>
<path class="ln" d="M225,136 V158" marker-end="url(#r174c)"/>
<rect class="bx" x="60" y="160" width="330" height="46" rx="6"/>
<text x="76" y="180">3 · Zero the inputs</text>
<text class="s m" x="76" y="197">the score must get clearly worse, else it ignores inputs</text>
<path class="ln" d="M225,206 V228" marker-end="url(#r174c)"/>
<rect class="bxa" x="60" y="230" width="330" height="46" rx="6"/>
<text x="76" y="250">4 · Overfit 2–20 examples</text>
<text class="s m" x="76" y="267">loss → 0; if not, it is a bug, not a tuning problem</text>
<path class="ln" d="M225,276 V298" marker-end="url(#r174c)"/>
<rect class="bxa" x="60" y="300" width="330" height="46" rx="6"/>
<text x="76" y="320">5 · Sweep the learning rate</text>
<text class="s m" x="76" y="337">1e-1 … 1e-5: find the range where the loss falls</text>
<path class="ln" d="M225,346 V368" marker-end="url(#r174c)"/>
<rect class="bxo" x="60" y="370" width="330" height="46" rx="6"/>
<text x="76" y="390">6 · Capacity → regularization → tuning</text>
<text class="s m" x="76" y="407">one change at a time, keep a baseline, then ensemble</text>
</svg>
<figcaption>The ladder: data, loss at init, input baseline, tiny-batch overfit, learning rate, then capacity and regularization. Later steps are worthless until the earlier ones pass.</figcaption>
</figure>

## 3. What is solid, what is folklore, what is contested

**Solid (multiple independent sources or a proof):**
- Without nonlinearity, stacked dense layers collapse to one affine map. (d2l-mlp, sklearn-mlp)
- A one-hidden-layer ReLU net can compute XOR exactly; a linear model cannot. (d2l-mlp)
- Depth gives exponential linear-region growth under stated width assumptions; shallow nets are polynomial. (montufar-2014)
- There are functions shallow nets need exponentially many nodes to approximate. (telgarsky-2016)
- Standard nets can fit random labels; zero train error does not imply generalization. (zhang-2017)
- Double descent is real on standard benchmarks; the peak sits near interpolation. (belkin-2019, nakkiran-2020)
- On medium-sized tabular data, trees are still stronger than untuned deep models; tuning makes MLPs competitive. (grinsztajn-2022, gorishniy-2021, tabred-2025)
- Random search is more efficient than grid search. (bergstra-bengio-2012)

**Folklore or shorthand (useful, but not literally true):**
- "Hidden layers learn features like edges, then faces." True in vision convnets with visualization evidence (zeiler-fergus-2014); it is a metaphor elsewhere, and probes show decodability, not semantics.
- "More parameters cause overfitting." Contradicted by the overparameterized regime (double descent, lottery tickets). Capacity matters, but so do data, optimization and inductive bias.
- "The universal approximation theorem explains why nets work." It is an existence result about representation. It says nothing about whether gradient descent finds those weights, how much data is needed, or whether the result generalizes. (cybenko-1989, d2l-mlp)

**Contested or still open:**
- Why batch normalization helps. The original paper blamed internal covariate shift (and reported 14x fewer training steps); Santurkar et al. found ICS reduction is not the explanation and argue BN smooths the optimization landscape instead. (ioffe-szegedy-2015, santurkar-2018)
- Whether depth always beats width in practice. The theory is about worst-case expressivity; on a given small tabular task, a wider shallow MLP can win because it optimizes more easily. (tan-le-2019, gorishniy-2021)
- What exactly makes a trained network generalize. Margins, implicit bias of SGD, architecture priors and data properties all have evidence, and none closes the question. (zhang-2017)

## 4. Open ends / what I did not verify

- No experiments were run for this note. Every number comes from a paper or a course note, on that paper's benchmark, not re-measured here.
- The linear-region bounds are worst-case bounds over all weight settings; a trained network may use only a small part of what it can express.
- The probe/transfer diagram is a schematic of two findings on two different model families, not a single measured plot.
- Tabular results move with the benchmark protocol (random split vs time split, small vs large data). Treat any single ranking as provisional.
- I did not cover convolutional or transformer inductive biases beyond where they were needed for the feature-hierarchy point.

## 5. Sources list (full)

1. d2l-mlp.md https://d2l.ai/chapter_multilayer-perceptrons/mlp.html
2. sklearn-mlp.md https://scikit-learn.org/stable/modules/neural_networks_supervised.html
3. cybenko-1989.md https://link.springer.com/article/10.1007/BF02551274
4. montufar-2014.md https://papers.nips.cc/paper_files/paper/2014/file/fa6f2a469cc4d61a92d96e74617c3d2a-Paper.pdf
5. telgarsky-2016.md https://arxiv.org/abs/1602.04485
6. zhang-2017.md https://arxiv.org/abs/1611.03530
7. arpit-2017.md https://proceedings.mlr.press/v70/arpit17a/arpit17a.pdf
8. belkin-2019.md https://www.pnas.org/doi/full/10.1073/pnas.1903070116
9. nakkiran-2020.md https://arxiv.org/abs/1912.02292
10. frankle-carbin-2019.md https://arxiv.org/abs/1803.03635
11. grinsztajn-2022.md https://arxiv.org/abs/2207.08815
12. gorishniy-2021.md https://arxiv.org/abs/2106.11959
13. shwartz-ziv-2022.md https://arxiv.org/abs/2106.03253
14. tabred-2025.md https://arxiv.org/abs/2406.19380
15. aml4td-ch18.md https://aml4td.org/chapters/cls-neural-nets.html
16. alain-bengio-2016.md https://arxiv.org/abs/1610.01644
17. zeiler-fergus-2014.md https://arxiv.org/abs/1311.2901
18. yosinski-2014.md https://proceedings.neurips.cc/paper_files/paper/2014/file/532a2f85b6977104bc93f8580abbb330-Paper.pdf
19. he-2015.md https://arxiv.org/abs/1502.01852
20. ioffe-szegedy-2015.md https://arxiv.org/abs/1502.03167
21. santurkar-2018.md https://arxiv.org/abs/1805.11604
22. srivastava-2014.md https://jmlr.org/papers/v15/srivastava14a.html
23. goodfellow-2016.md https://www.deeplearningbook.org/contents/regularization.html
24. bengio-2012.md https://arxiv.org/abs/1206.5533
25. bergstra-bengio-2012.md https://jmlr.org/papers/v13/bergstra12a.html
26. cs231n-nn3.md https://cs231n.github.io/neural-networks-3/
27. karpathy-recipe.md https://karpathy.github.io/2019/04/25/recipe/
28. google-tuning-playbook.md https://github.com/google-research/tuning_playbook
29. tan-le-2019.md https://arxiv.org/abs/1905.11946
