# 171 — The Artificial Neuron

**Part:** 05 Deep Learning · **Status:** done · **Started:** 2026-12-21 · **Method:** Read the primary papers and the standard references → cross-check each claim → point notes → grow report

## What we are looking at

The smallest unit of a neural network: a function that takes a vector of inputs, multiplies each by a weight, adds the results and a bias, then passes the total through an activation function. Two ideas hide in that sentence. First, the weighted sum is a *threshold* when the activation is a step: fire if `w·x ≥ θ`, and the bias is just `−θ`. Second, one such unit can only draw one straight boundary, so it decides AND, OR and NOT but not XOR. Moving beyond one neuron means adding a nonlinearity and a hidden layer, which bends the input space until a straight boundary is enough. This leaf covers those two moves, the shapes of the computation, and the history that produced them.

## 1. The weighted sum and the threshold

### Source 1: Wikipedia — Artificial neuron
**URL:** https://en.wikipedia.org/wiki/Artificial_neuron

- Definition: "Usually, each input is separately weighted, and the sum is often added to a term known as a *bias* (loosely corresponding to the threshold potential), before being passed through a nonlinear function known as an activation function."
- The unit's names: "An artificial neuron may be referred to as a semi-linear unit, Nv neuron, binary neuron, linear threshold function, or McCulloch–Pitts (MCP) neuron, depending on the structure used."
- The formal output, with the bias folded in as an input `x₀ = +1` and weight `wₖ₀ = bₖ`: `y_k = φ(Σ_j w_kj x_j)`.
- On the threshold function: "The threshold function has inspired building logic gates referred to as threshold logic; applicable to building logic circuits resembling brain processing."
- A static unit: "It has no learning process as such. Its activation function weights are calculated, and its threshold value is predetermined."

The bias-as-threshold identity is the first thing worth pinning down. A unit that fires when the weighted sum reaches `θ` computes the same thing as a unit that adds `b = −θ` and fires when the total is at least zero:

`w·x ≥ θ  ⇔  w·x − θ ≥ 0  ⇔  w·x + b ≥ 0,  b = −θ`.

So "threshold" and "bias" are not two mechanisms. They are one mechanism written two ways. The bias is a weight on a constant input of 1, which is why libraries store it as an extra column of the weight matrix.

<figure class="dg">
<svg viewBox="0 0 510 180" role="img" aria-label="Three inputs x1, x2 and x3 each enter a weighted sum box that computes z equals the sum of weight times input; the sum then adds a bias b and passes through an activation function to produce output y.">
<defs><marker id="t171a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="18" y="54">x₁</text>
<text class="mono" x="18" y="94">x₂</text>
<text class="mono" x="18" y="134">x₃</text>
<path class="ln" d="M46,50 H118" marker-end="url(#t171a)"/>
<path class="ln" d="M46,90 H118" marker-end="url(#t171a)"/>
<path class="ln" d="M46,130 H118" marker-end="url(#t171a)"/>
<rect class="bxa" x="120" y="30" width="140" height="120" rx="6"/>
<text class="mono" x="190" y="80" text-anchor="middle">z = Σ wⱼxⱼ</text>
<text class="s m" x="190" y="102" text-anchor="middle">weighted sum</text>
<path class="ln" d="M260,90 H298" marker-end="url(#t171a)"/>
<rect class="bx" x="300" y="58" width="58" height="64" rx="6"/>
<text class="mono" x="329" y="86" text-anchor="middle">+ b</text>
<text class="s m" x="329" y="106" text-anchor="middle">bias</text>
<path class="ln" d="M358,90 H388" marker-end="url(#t171a)"/>
<rect class="bxo" x="390" y="48" width="80" height="84" rx="6"/>
<text class="mono" x="430" y="86" text-anchor="middle">φ(z)</text>
<text class="s m" x="430" y="106" text-anchor="middle">activation</text>
<path class="ln" d="M470,90 H492" marker-end="url(#t171a)"/>
<text class="mono" x="496" y="78">y</text>
</svg>
<figcaption>A neuron: weight each input, sum, add the bias, then bend the total with an activation.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 470 180" role="img" aria-label="A number line of the weighted sum w dot x with a cut at theta: values left of theta are silent with output 0, values right of theta fire with output 1. The bias b equals minus theta, so the condition is z = w dot x + b at least 0, which is the same as w dot x at least theta.">
<defs><marker id="t171b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M40,90 H430" marker-end="url(#t171b)"/>
<text class="s m" x="40" y="74">w·x</text>
<path class="la" d="M270,60 V120"/>
<text class="mono ac" x="270" y="138" text-anchor="middle">θ</text>
<path class="ln dash" d="M40,90 H270"/>
<text class="s m" x="155" y="118" text-anchor="middle">silent (0)</text>
<path class="lo" d="M270,90 H430"/>
<text class="s ok" x="350" y="118" text-anchor="middle">fires (1)</text>
<text class="mono" x="235" y="164" text-anchor="middle">z = w·x + b ≥ 0  ⇔  w·x ≥ θ,  b = −θ</text>
</svg>
<figcaption>The threshold is a cut on the weighted sum; the bias is the same cut written as −θ.</figcaption>
</figure>

### Source 2: McCulloch & Pitts (1943) and Rosenblatt (1958)

- McCulloch and Pitts, "A Logical Calculus of the Ideas Immanent in Nervous Activity", *Bulletin of Mathematical Biophysics* 5:115–133, DOI https://doi.org/10.1007/BF02478259. The paper models a neuron as a binary threshold device: inputs are excitatory or inhibitory, and the unit fires when enough excitation arrives and no inhibition blocks it. The Wikipedia summary (Source 1) puts the consequence plainly: "any Boolean function could be implemented by networks of such devices, what is easily seen from the fact that one can implement the AND and OR functions, and use them in the disjunctive or the conjunctive normal form." The 1943 paper is a scanned image PDF with no text layer, so this is cited from its metadata and the secondary summary rather than quoted.
- Frank Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain", *Psychological Review* 65(6):386–408, 1958, DOI https://doi.org/10.1037/h0042519. Rosenblatt kept the threshold unit but made the weights *learnable* from examples. The perceptron convergence theorem, proved by Rosenblatt and later by Novikoff (1963), guarantees that the update rule stops making mistakes when the data is linearly separable. Wikipedia's Perceptron article states it as: "If the training set *is* linearly separable, then the perceptron is guaranteed to converge after making finitely many mistakes."

Put the two papers together and the shape of the story appears. McCulloch–Pitts gave the unit a fixed threshold and showed it can compute logic. Rosenblatt gave it adjustable weights and a learning rule. The unit itself did not change much; what changed is who sets the numbers.

### Source 3: Wikipedia — ADALINE

**URL:** https://en.wikipedia.org/wiki/ADALINE

- ADALINE (ADAptive LInear NEuron), Widrow and Hoff, 1960, is the same linear unit with a different learning rule: the delta rule minimizes squared error and updates weights even when the output is wrong by a small amount.
- Source 1 records the naming detail: "The representation of the threshold values as a bias term was introduced by Bernard Widrow in 1960 – see ADALINE." Before that, the threshold was written as a separate comparison rather than as one more weight.

## 2. One neuron makes one decision: threshold logic

A step-activated neuron with weights `w` and threshold `θ` outputs 1 exactly when `w·x ≥ θ`. That is the definition of a linearly separable Boolean function. In two dimensions the condition is a half-plane; in `n` dimensions it is a half-space cut by the hyperplane `w·x = θ`.

What can a single unit compute?

- **AND** (`x₁ ∧ x₂`): `w = (1, 1)`, `θ = 2`. Only `(1,1)` reaches 2.
- **OR** (`x₁ ∨ x₂`): `w = (1, 1)`, `θ = 1`.
- **NOT** (`¬x₁`): `w = (−1)`, `θ = 0` (an inhibitory weight).

<figure class="dg">
<svg viewBox="0 0 470 250" role="img" aria-label="Left panel: the four inputs of AND plotted as points, where the single output 1 at (1,1) is separated from the three 0 outputs by one straight line. Right panel: the four inputs of XOR, where the two 1 outputs sit diagonally opposite each other, so no single straight line can separate them from the two 0 outputs.">
<defs><marker id="t171c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="110" y="24" text-anchor="middle">AND</text>
<text class="h" x="350" y="24" text-anchor="middle">XOR</text>
<path class="ln" d="M50,200 H200" marker-end="url(#t171c)"/>
<path class="ln" d="M50,200 V70" marker-end="url(#t171c)"/>
<text class="s m" x="204" y="204">x₁</text>
<text class="s m" x="42" y="66" text-anchor="end">x₂</text>
<rect class="bx" x="44" y="194" width="12" height="12"/>
<rect class="bx" x="44" y="124" width="12" height="12"/>
<rect class="bx" x="114" y="194" width="12" height="12"/>
<circle class="fa" cx="120" cy="130" r="6"/>
<path class="la" d="M50,95 L155,200"/>
<text class="ok" x="105" y="218" text-anchor="middle">one line works</text>
<path class="ln" d="M290,200 H440" marker-end="url(#t171c)"/>
<path class="ln" d="M290,200 V70" marker-end="url(#t171c)"/>
<text class="s m" x="444" y="204">x₁</text>
<text class="s m" x="282" y="66" text-anchor="end">x₂</text>
<rect class="bx" x="284" y="194" width="12" height="12"/>
<circle class="fa" cx="290" cy="130" r="6"/>
<circle class="fa" cx="360" cy="200" r="6"/>
<rect class="bx" x="354" y="124" width="12" height="12"/>
<path class="lw dash" d="M300,190 L430,130"/>
<text class="wa" x="400" y="104">no line</text>
<text class="wa" x="400" y="124">works</text>
<circle class="fa" cx="60" cy="238" r="5"/>
<text class="s m" x="72" y="242">output 1</text>
<rect class="bx" x="150" y="232" width="11" height="11"/>
<text class="s m" x="168" y="242">output 0</text>
</svg>
<figcaption>AND is separable by one line; XOR is not, because its two 1s lie on a diagonal.</figcaption>
</figure>

**XOR is the wall.** `x₁ ⊕ x₂` outputs 1 at `(0,1)` and `(1,0)`, and 0 at `(0,0)` and `(1,1)`. Any line that puts the two 1s on one side must also put one of the 0s there, because the two classes alternate around the square. Source 1 states the same: a threshold unit "can be used to represent linearly separable boolean functions (for example, AND, OR, NOR) but not, for example, XOR."

This is not a curiosity about a toy gate. It is the exact statement that one neuron is a linear classifier, and linear classifiers cannot represent interactions between inputs. The count makes the gap concrete: of the 16 Boolean functions of two inputs, 14 are linearly separable; of the 256 functions of three inputs, only 104 are; of the 65,536 functions of four inputs, only 1,882. (These counts come from enumerating every threshold function over a range of integer weights; XOR is one of the 2 missing two-input cases.)

<figure class="dg">
<svg viewBox="0 0 480 140" role="img" aria-label="A bar sketch of how many Boolean functions a single threshold unit can represent: 14 of 16 with two inputs, 104 of 256 with three, and 1882 of 65536 with four. The share collapses as inputs grow.">
<text class="h" x="20" y="22">Linearly separable Boolean functions</text>
<text class="s m" x="20" y="46">inputs</text>
<text class="s m" x="250" y="46">share of all functions</text>
<text class="mono" x="20" y="76">2</text>
<rect class="bxo" x="80" y="62" width="132" height="18"/>
<rect class="bx" x="212" y="62" width="19" height="18"/>
<text class="s mono" x="250" y="76">14 / 16</text>
<text class="mono" x="20" y="106">3</text>
<rect class="bxo" x="80" y="92" width="61" height="18"/>
<rect class="bx" x="141" y="92" width="90" height="18"/>
<text class="s mono" x="250" y="106">104 / 256</text>
<text class="mono" x="20" y="136">4</text>
<rect class="bxo" x="80" y="122" width="4" height="18"/>
<rect class="bx" x="84" y="122" width="147" height="18"/>
<text class="s mono" x="250" y="136">1882 / 65536</text>
</svg>
<figcaption>Green is what one unit can do; the rest needs more than one boundary. The share falls fast with the number of inputs.</figcaption>
</figure>

## 3. Moving beyond one neuron

### The collapse: why stacking without a bend does nothing

### Source 4: Goodfellow, Bengio & Courville — Deep Learning, chapter 6
**URL:** https://www.deeplearningbook.org/contents/mlp.html

- On linear models: "Linear models also have the obvious defect that the model capacity is limited to linear functions, so the model cannot understand the interaction between any two input variables."
- On stacking: "if f(1) were linear, then the feedforward network as a whole would remain a linear function of its input."
- On the XOR example: "In this space, all the examples lie along a line with slope 1. As we move along this line, the output needs to begin at 0, then rise to 1, then drop back down to 0. A linear model cannot implement such a function."

The algebra is one line. Two affine layers, `h = W₁x + b₁` and `y = W₂h + b₂`, compose to `y = (W₂W₁)x + (W₂b₁ + b₂)`, which is again one affine map. Any number of linear layers collapses the same way. Depth buys nothing until a nonlinearity sits between the layers.

<figure class="dg">
<svg viewBox="0 0 480 215" role="img" aria-label="A two-layer stack with no activation between the layers: x goes into W1 x plus b1, the result goes into W2 h plus b2, and the whole stack equals the single affine map (W2 W1) x plus (W2 b1 plus b2).">
<defs><marker id="t171d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="15" y="30" width="60" height="40" rx="5"/>
<text class="mono" x="45" y="55" text-anchor="middle">x</text>
<path class="ln" d="M75,50 H110" marker-end="url(#t171d)"/>
<rect class="bxa" x="112" y="30" width="100" height="40" rx="5"/>
<text class="mono" x="162" y="55" text-anchor="middle">W₁x + b₁</text>
<path class="ln" d="M212,50 H247" marker-end="url(#t171d)"/>
<rect class="bxa" x="249" y="30" width="100" height="40" rx="5"/>
<text class="mono" x="299" y="55" text-anchor="middle">W₂h + b₂</text>
<path class="ln" d="M349,50 H384" marker-end="url(#t171d)"/>
<rect class="bx" x="386" y="30" width="60" height="40" rx="5"/>
<text class="mono" x="416" y="55" text-anchor="middle">y</text>
<text class="s m" x="162" y="92" text-anchor="middle">h = W₁x + b₁</text>
<text class="s m" x="299" y="92" text-anchor="middle">y = W₂h + b₂</text>
<text class="l" x="240" y="130" text-anchor="middle">=</text>
<rect class="bxo" x="90" y="145" width="300" height="44" rx="5"/>
<text class="mono" x="240" y="172" text-anchor="middle">y = (W₂W₁)x + (W₂b₁ + b₂)</text>
<text class="s wa" x="240" y="206" text-anchor="middle">still one affine map: the depth did nothing</text>
</svg>
<figcaption>Without a nonlinearity, two layers are one matrix multiplied out.</figcaption>
</figure>

### The fix: a hidden layer with a bend

Add a nonlinear activation `g` and the composition stops collapsing: `h = g(W₁x + c)`, `y = w·h + b`. The hidden layer now *changes the representation*, not just the coordinates. The canonical example is XOR with two hidden units.

The Deep Learning book gives a clean solution (equations 6.4–6.6):

- `W = [[1, 1], [1, 1]]`, `c = [0, −1]`
- `w = [1, −2]`, `b = 0`
- `h = max(0, Wx + c)`, `y = w·h`

Walking the four inputs through it:

| x | Wx + c | h = ReLU(...) | y = h₁ − 2h₂ |
|---|---|---|---|
| (0,0) | (0,−1) | (0,0) | 0 |
| (0,1) | (1,0) | (1,0) | 1 |
| (1,0) | (1,0) | (1,0) | 1 |
| (1,1) | (2,1) | (2,1) | 0 |

The two inputs that must output 1, `(0,1)` and `(1,0)`, collapse to the *same* point `(1,0)` in hidden space. There, one line separates them from the two 0s. This is the whole trick of representation learning: make the classes linearly separable by changing the space, then use a linear output layer.

<figure class="dg">
<svg viewBox="0 0 470 270" role="img" aria-label="The hidden layer maps the four XOR inputs into a new space: 00 goes to (0,0), 01 and 10 both go to (1,0), and 11 goes to (2,1). In that space the two output-1 points at (1,0) are separated from the two output-0 points by the line h1 = 2 h2 + 0.5.">
<defs><marker id="t171e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M70,200 H400" marker-end="url(#t171e)"/>
<path class="ln" d="M70,200 V50" marker-end="url(#t171e)"/>
<text class="mono" x="404" y="204">h₁</text>
<text class="mono" x="62" y="46" text-anchor="end">h₂</text>
<path class="gr" d="M70,130 H400"/>
<path class="gr" d="M70,60 H400"/>
<path class="gr" d="M160,200 V50"/>
<path class="gr" d="M250,200 V50"/>
<path class="gr" d="M340,200 V50"/>
<text class="s m" x="70" y="218" text-anchor="middle">0</text>
<text class="s m" x="160" y="218" text-anchor="middle">1</text>
<text class="s m" x="250" y="218" text-anchor="middle">2</text>
<text class="s m" x="340" y="218" text-anchor="middle">3</text>
<text class="s m" x="58" y="204" text-anchor="end">0</text>
<text class="s m" x="58" y="134" text-anchor="end">1</text>
<text class="s m" x="58" y="64" text-anchor="end">2</text>
<rect class="bx" x="64" y="194" width="12" height="12"/>
<text class="s m" x="84" y="205">00</text>
<circle class="fa" cx="160" cy="200" r="6"/>
<text class="s m" x="174" y="192">01, 10</text>
<rect class="bx" x="244" y="124" width="12" height="12"/>
<text class="s m" x="262" y="136">11</text>
<path class="lo" d="M115,200 L331,116"/>
<text class="ok" x="360" y="100">output 1</text>
<text class="ok" x="360" y="118">side</text>
<text class="s m" x="70" y="242">hidden layer h = ReLU(Wx + c)</text>
<text class="s m" x="70" y="260">W = [[1,1],[1,1]], c = [0,−1]</text>
</svg>
<figcaption>The hidden layer moves the inputs until one line suffices; 01 and 10 land on the same point.</figcaption>
</figure>

A subtlety worth keeping: the nonlinearity is what makes the representation change. A second linear layer after the first could only re-draw the same kind of boundary. The bend is the degree of freedom that creates new features.

### How far does this go? Universal approximation

### Source 5: Cybenko (1989)
**URL:** https://doi.org/10.1007/BF02551274 (full text: https://hal.science/hal-03753170)

- Definition from the paper: "We say that u is sigmoidal if u(t) → 1 as t → +∞ and u(t) → 0 as t → −∞."
- Theorem 1: "Let u be any continuous discriminatory function. Then finite sums of the form G(x) = Σ a_j u(y_jᵀx + θ_j) are dense in C(I_n)."
- The paper's own summary: "the main result of this paper demonstrates that networks with only one internal layer and an arbitrary continuous sigmoidal nonlinearity enjoy the same kind of universality."
- A detail that is often forgotten: "in neural network applications, continuous sigmoidal activation functions are typically taken to be monotonically increasing, but no monotonicity is required in our results."

In plain words: one hidden layer of sigmoidal units, with enough units, can approximate any continuous function on a compact input set as closely as you like. It is an existence result, not a recipe: it says nothing about how many units you need or whether gradient descent will find them.

### Source 6: Hornik (1991), Leshno (1993), Pinkus (1999)

- Hornik, "Approximation capabilities of multilayer feedforward networks", *Neural Networks* 4(2):251–257, DOI https://doi.org/10.1016/0893-6080(91)90009-T. The architecture, not one particular activation, is what gives universality.
- Leshno, Lin, Pinkus & Schocken, "Multilayer feedforward networks with a nonpolynomial activation function can approximate any function", *Neural Networks* 6(6):861–867, DOI https://doi.org/10.1016/S0893-6080(05)80131-5.
- Pinkus, "Approximation theory of the MLP model in neural networks", *Acta Numerica* 8:143–195, DOI https://doi.org/10.1017/S0962492900002919.

Wikipedia's summary of these results (https://en.wikipedia.org/wiki/Universal_approximation_theorem): "Hornik also showed in 1991 that it is not the specific choice of the activation function but rather the multilayer feed-forward architecture itself that gives neural networks the potential of being universal approximators. Moshe Leshno et al. in 1993 and later Allan Pinkus in 1999 showed that the universal approximation property is equivalent to having a nonpolynomial activation function."

So the sigmoid is not magic. A polynomial activation fails; a nonpolynomial one (sigmoid, tanh, ReLU) can be universal. And the theorem is about *existence*: a wide enough network exists, not that training finds it or that it generalizes.

## 4. The activation decides what trains

The shape of φ controls both what the network can represent and how the gradient flows.

- **Step** (Heaviside): the original McCulloch–Pitts nonlinearity. Output 0 or 1, derivative 0 almost everywhere, so it cannot be trained by gradient descent.
- **Sigmoid** `σ(z) = 1/(1+e^{−z})`: smooth, bounded, derivative `σ(z)(1−σ(z))` at most 0.25. Early networks used it, but its derivative shrinks toward 0 for large `|z|`; stacking many sigmoid layers multiplies those small factors and the gradient vanishes. The Deep Learning book notes: "Functions that saturate (become very flat) undermine this objective because they make the gradient become very small."
- **Tanh**: zero-centred version of the same S-curve, derivative at most 1; still saturates.
- **ReLU** `max(0, z)`: derivative 1 for positive `z`, 0 for negative. It does not saturate on the positive side, and it is cheap. Nair & Hinton (2010) proposed it; Glorot, Bordes & Bengio (2011) showed it enabled better training of deeper networks than sigmoid/tanh. Its weakness is the dying unit: a unit stuck on the negative side gets zero gradient forever.

Initialization is the other half of trainability. If the weights start too large, saturated activations kill the gradient; too small and the signal shrinks layer by layer. Glorot & Bengio (2010), "Understanding the difficulty of training deep feedforward neural networks" (https://proceedings.mlr.press/v9/glorot10a.html), analysed variance propagation and proposed keeping it constant across layers (Xavier init). For ReLU, the same argument gives He initialization, with a factor of 2 because half the units are zero.

## 5. A short history

| Year | What happened | Where |
|---|---|---|
| 1943 | McCulloch & Pitts model the neuron as a binary threshold unit and show logic can be computed by networks of them | https://doi.org/10.1007/BF02478259 |
| 1949 | Hebb proposes that co-active neurons strengthen their connection ("neurons that fire together, wire together") | https://en.wikipedia.org/wiki/Hebbian_theory |
| 1958 | Rosenblatt's perceptron learns the weights; convergence theorem for separable data | https://doi.org/10.1037/h0042519 |
| 1960 | Widrow & Hoff's ADALINE; the threshold is written as a bias weight | https://en.wikipedia.org/wiki/ADALINE |
| 1969 | Minsky & Papert's *Perceptrons* proves the limits (XOR, connectedness) of the restricted perceptron | https://en.wikipedia.org/wiki/Perceptrons_(book) |
| 1986 | Rumelhart, Hinton & Williams popularize backpropagation for multilayer networks | https://doi.org/10.1038/323533a0 |
| 1989 | Cybenko, Hornik et al.: one hidden layer is a universal approximator | https://doi.org/10.1007/BF02551274 |
| 1993–1999 | Leshno et al., Pinkus: universality is equivalent to a nonpolynomial activation | https://doi.org/10.1017/S0962492900002919 |
| 2010–2011 | Nair & Hinton propose ReLU; Glorot et al. show it trains deeper nets; Xavier init | https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf |
| 2012+ | ReLU + GPU + data becomes the default deep-learning recipe | |

The Minsky–Papert episode is usually told as "they killed the perceptron". The book's actual proof was about perceptrons with restricted hidden layers, and XOR was the clearest example. Multilayer networks could already solve XOR (the Deep Learning book gives the two-unit construction above); what was missing was an efficient way to train them, which backpropagation supplied in 1986. The folklore and the theorem are not the same.

## The single fact

**A neuron computes `φ(w·x + b)`; the weighted sum plus a step is a threshold `w·x ≥ θ` with `b = −θ`, so one unit is exactly a linear classifier (AND, OR, NOT yes; XOR no), and the move beyond one neuron is adding a nonlinearity and a hidden layer, which changes the representation until the classes are separable — provably universal for any nonpolynomial activation, though the theorem promises existence, not trainability.**

## What is still missing

- The perceptron learning rule's proof in full (Novikoff's margin argument) belongs in 172.
- XOR as a historical controversy deserves its own leaf (173) with the Minsky–Papert details.
- Depth vs width: the approximation theorems say one hidden layer suffices, but in practice deep networks need far fewer units. That trade-off is 174/175 material.
- Why ReLU beats sigmoid in optimization is treated here only at the level of saturation; the full vanishing-gradient analysis belongs with 176.
- Biological realism: rate coding, spikes, and what the McCulloch–Pitts model leaves out.

## Next targets

- 172: The Perceptron — a neuron that learns (the update rule, convergence, margin).
- 173: The XOR Wall (why one line fails, the Minsky–Papert affair).
- 174: Stacking Layers — the multilayer perceptron (shapes, depth, width).
- 175: The Universal Approximation Theorem (Cybenko, Hornik, Leshno, Pinkus in more detail).
