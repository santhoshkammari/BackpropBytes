# Neural Network Basics

*Neurons · Perceptrons · Activations · Initialization*

## Idea

A neuron = weighted sum + bias, then a nonlinear bend (activation). Stack neurons in layers, put nonlinearity between them, start weights at the right scale — network learns shapes one straight line cannot (like XOR).

## Picture

```mermaid
flowchart LR
    accTitle: Neural Network Basics
    accDescr: Flowchart: Inputs x; z = w·x + b; Hidden activation: ReLU or GELU; Hidden layer: new representation; Output activation: sigmoid or softmax; Prediction; ...
  X["Inputs x"] -->|"times weights, plus bias"| Z["z = w·x + b"]
  Z --> A["Hidden activation: ReLU or GELU"]
  A --> H["Hidden layer: new representation"]
  H --> OA["Output activation: sigmoid or softmax"]
  OA --> P["Prediction"]
  S["One neuron = one line"] -.->|"fails on XOR"| F["Hidden layer folds space"]
  F -.-> H
  I["He or Xavier init"] -.->|"right starting scale"| Z
  N["No nonlinearity"] -.->|"layers collapse to one matrix"| Z
```

From single neuron that barely tells AND from OR, to deep networks that bend space and compose abstractions — built from scratch, one piece at a time.

Most practitioners stack layers in PyTorch, watch loss go down. Fewer can explain *why* stacking layers works — why two layers solve problems one layer provably cannot. Gap matters moment something breaks. Here's that dive.

Neural networks = function approximators built from simple computational units. Concept traces to McCulloch-Pitts (1943), became trainable with Rosenblatt's Perceptron (1958), nearly died after XOR crisis (1969), resurrected by backpropagation (1986). Same building blocks power everything from spam filters to GPT. History matters because *failures* reveal more about how these work than successes do.

## The Artificial Neuron

Running example for this section: tiny spam detector. Inputs = two numbers: word count of email, whether email contains link (1 yes, 0 no). Output = single number — how "spammy" email looks.

Artificial neuron = smallest machine that takes those numbers, produces verdict. Does three things. First: multiplies each input by a **weight** — how much neuron cares about that input. Second: adds a **bias** — constant that shifts decision boundary up or down. Third: passes result through nonlinear **activation function**, squashing output into useful range.

That's the entire unit. Every neural network ever built = made of these.

```python
import numpy as np

def neuron(x, w, b):
    z = np.dot(w, x) + b
    return 1.0 / (1.0 + np.exp(-z))  # sigmoid activation

x = np.array([150, 1])    # 150-word email with a link
w = np.array([0.01, 0.9]) # cares a lot about links, a little about length
b = -1.0

print(neuron(x, w, b))    # 0.80 — looks fairly spammy
```

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Spam neuron: 150 times 0.01 gives 1.5, 1 times 0.9 gives 0.9, plus bias minus 1.0 gives z = 1.4, then sigmoid squashes z into a score between 0 and 1."><title>Spam neuron: 150 times 0.01 gives 1.5, 1 times 0.9 gives 0.9, plus bias minus 1.0 gives z = 1.4, then sigmoid squashes z into a score between 0 and 1.</title><desc>Each input is scaled by its weight, the bias is added, and the sigmoid turns z into a score.</desc>
<defs><marker id="b0701a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0701a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="30" width="120" height="44" rx="5"/>
<text x="70" y="47.4" text-anchor="middle">x₁ = 150</text>
<text class="s m" x="70" y="64.9" text-anchor="middle">words</text>
<rect class="bx" x="10" y="140" width="120" height="44" rx="5"/>
<text x="70" y="157.4" text-anchor="middle">x₂ = 1</text>
<text class="s m" x="70" y="174.9" text-anchor="middle">has link</text>
<rect class="bx" x="225" y="10" width="100" height="32" rx="5"/>
<text x="275" y="29.9" text-anchor="middle">b = −1.0</text>
<rect class="bxa" x="200" y="70" width="150" height="74" rx="5"/>
<text x="275" y="93.9" text-anchor="middle">z = w·x + b</text>
<text class="s" x="275" y="111.4" text-anchor="middle">1.5+0.9−1.0</text>
<text class="s ac" x="275" y="128.4" text-anchor="middle">= 1.4</text>
<rect class="bx" x="380" y="82" width="90" height="50" rx="5"/>
<text x="425" y="102.4" text-anchor="middle">sigmoid</text>
<text class="s m" x="425" y="119.9" text-anchor="middle">σ(z)</text>
<rect class="bxo" x="370" y="162" width="100" height="48" rx="5"/>
<text x="420" y="181.4" text-anchor="middle">score</text>
<text class="s" x="420" y="198.9" text-anchor="middle">in (0, 1)</text>
<path class="la" d="M130,52 L198,90" marker-end="url(#b0701a1)"/>
<path class="la" d="M130,162 L198,124" marker-end="url(#b0701a1)"/>
<path class="ln" d="M275,42 V68" marker-end="url(#b0701a2)"/>
<path class="la" d="M350,107 H378" marker-end="url(#b0701a1)"/>
<path class="la" d="M425,132 V160" marker-end="url(#b0701a1)"/>
<text class="s ac" x="136" y="50">×0.01 → 1.5</text>
<text class="s ac" x="136" y="182">×0.9 → 0.9</text>
<text class="s m" x="10" y="222">weights and bias are what it learns</text>
</svg>
<figcaption>Each input is scaled by its weight, the bias is added, and the sigmoid turns z into a score.</figcaption>
</figure>

Weight on link feature = 0.9 — neuron heavily suspicious of links. Weight on word count = 0.01 — cares little. Bias −1.0 means neuron starts skeptical; inputs must overcome negative baseline before output climbs above 0.5. Change weights and bias → completely different detector. Weights = what neuron *learns*. Activation function = what makes learning interesting.

First reaction: "dot product and squashing function, what's the big deal?" Big deal isn't one neuron. It's what happens when you stack them.

## The Perceptron — A Neuron That Learns

Spam neuron above had hand-picked weights. Fine for two features. Absurd for two thousand. In 1958, Frank Rosenblatt added one critical ingredient: a **learning rule**. Result = **Perceptron** — single neuron that adjusts own weights based on mistakes.

Idea is embarrassingly simple. Show perceptron an email. Classifies correctly → do nothing. Gets it wrong → nudge weights toward correct answer. Nudge size controlled by **learning rate**.

```python
if prediction != true_label:
    w = w + learning_rate * true_label * x
    b = b + learning_rate * true_label
```

Perceptron says "not spam" but email is spam (+1) → update adds input features to weights — "pay more attention to whatever this email looked like." Says "spam" but email is legitimate (−1) → update subtracts — "pay less attention to these features."

Rosenblatt proved something remarkable: **if data is linearly separable, perceptron guaranteed to converge to perfect classifier in finite steps.** That's the **Perceptron Convergence Theorem**. Not a heuristic — mathematical guarantee. Here it learns AND gate:

```python
import numpy as np

X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([-1, -1, -1, 1])   # AND: only (1,1) is positive

w, b, lr = np.zeros(2), 0.0, 0.1

for epoch in range(20):
    errors = 0
    for xi, yi in zip(X, y):
        pred = 1 if np.dot(w, xi) + b >= 0 else -1
        if pred != yi:
            w += lr * yi * xi
            b += lr * yi
            errors += 1
    if errors == 0:
        break

print(f"Converged in {epoch+1} epochs, weights: {w}, bias: {b:.1f}")
```

Geometrically, perceptron learned a **line** (2D) or **hyperplane** (higher dimensions) separating two classes. One side = +1, other = −1. For AND, line passes between (1,1) and other three points. Works for any linearly separable problem — AND, OR, NAND, two-feature spam detector.

But there's a catch. Devastating one.

## The XOR Wall

Plot XOR on 2D grid. (0,0)→0. (0,1)→1. (1,0)→1. (1,1)→0. Positives sit on opposite corners. Try drawing single straight line separating them.

Can't. No line works. XOR is *not linearly separable*.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Left: AND points, only (1,1) is positive, and one straight line cuts it off. Right: XOR points, positives on opposite corners, and every straight line leaves a point on the wrong side."><title>Left: AND points, only (1,1) is positive, and one straight line cuts it off. Right: XOR points, positives on opposite corners, and every straight line leaves a point on the wrong side.</title><desc>AND can be split by one line; XOR cannot, because its positives sit on opposite corners.</desc>
<text class="h" x="20" y="26">AND: one line works</text>
<line class="gr" x1="60" y1="190" x2="220" y2="190"/>
<line class="gr" x1="70" y1="198" x2="70" y2="48"/>
<text class="s m" x="70" y="212" text-anchor="middle">0</text>
<text class="s m" x="190" y="212" text-anchor="middle">1</text>
<text class="s m" x="60" y="74" text-anchor="end">1</text>
<text class="s m" x="220" y="212" text-anchor="middle">x₁</text>
<text class="s m" x="60" y="52" text-anchor="end">x₂</text>
<path class="lo" d="M112.0,52.0 L208.0,148.0"/>
<circle class="bx" cx="70" cy="190" r="9"/>
<circle class="bx" cx="70" cy="70" r="9"/>
<circle class="bx" cx="190" cy="190" r="9"/>
<circle class="fa" cx="190" cy="70" r="9"/>
<text class="h" x="260" y="26">XOR: no line works</text>
<line class="gr" x1="300" y1="190" x2="460" y2="190"/>
<line class="gr" x1="310" y1="198" x2="310" y2="48"/>
<text class="s m" x="310" y="212" text-anchor="middle">0</text>
<text class="s m" x="430" y="212" text-anchor="middle">1</text>
<text class="s m" x="300" y="74" text-anchor="end">1</text>
<text class="s m" x="460" y="212" text-anchor="middle">x₁</text>
<text class="s m" x="300" y="52" text-anchor="end">x₂</text>
<path class="lw dash" d="M352.0,52.0 L448.0,148.0"/>
<path class="lw dash" d="M295.6,115.6 L384.4,204.4"/>
<circle class="bx" cx="310" cy="190" r="9"/>
<circle class="fa" cx="310" cy="70" r="9"/>
<circle class="fa" cx="430" cy="190" r="9"/>
<circle class="bx" cx="430" cy="70" r="9"/>
<circle class="fa" cx="26" cy="236" r="6"/>
<text class="s" x="38" y="240">output 1</text>
<circle class="bx" cx="126" cy="236" r="6"/>
<text class="s" x="138" y="240">output 0</text>
<text class="s wa" x="260" y="240">each line: a point wrong</text>
</svg>
<figcaption>AND can be split by one line; XOR cannot, because its positives sit on opposite corners.</figcaption>
</figure>

In 1969, Minsky and Papert published *Perceptrons* — proved this limitation with mathematical rigor. Reaction was severe: funding dried up, labs pivoted to symbolic AI, neural networks entered **first AI winter**. For roughly a decade, field considered dead end.

XOR confused me for years. Not the math — the *response*. Fix is obvious in hindsight: use more than one layer. Single neuron draws one line. Two neurons in hidden layer draw two lines. Third neuron on top combines those boundaries, carves out XOR pattern. Hidden layer *transforms* input space — folding it like origami until tangled classes become separable.

Think: sheet of paper with two blue dots and two red dots on opposite corners. Can't separate colors with one straight cut. But fold paper in half → both blue dots on one side, both red on other. One cut does it. That fold = what hidden layer does to input space.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Input space has XOR positives on opposite corners. After a hidden layer with h1 = ReLU(x1 + x2) and h2 = ReLU(x1 + x2 - 1), both positives land on the same point (1, 0), and one line splits them from (0,0) and (2,1)."><title>Input space has XOR positives on opposite corners. After a hidden layer with h1 = ReLU(x1 + x2) and h2 = ReLU(x1 + x2 - 1), both positives land on the same point (1, 0), and one line splits them from (0,0) and (2,1).</title><desc>The hidden layer moves points so that the two positives meet; then one straight line is enough.</desc>
<defs><marker id="b0701c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">input space</text>
<text class="h" x="270" y="24">hidden space</text>
<line class="gr" x1="40" y1="170" x2="185" y2="170"/>
<line class="gr" x1="50" y1="178" x2="50" y2="50"/>
<circle class="bx" cx="50" cy="170" r="9"/>
<text class="s m" x="50" y="192" text-anchor="middle">(0,0)</text>
<circle class="fa" cx="160" cy="170" r="9"/>
<text class="s m" x="160" y="192" text-anchor="middle">(1,0)</text>
<circle class="fa" cx="50" cy="70" r="9"/>
<text class="s m" x="50" y="56" text-anchor="middle">(0,1)</text>
<circle class="bx" cx="160" cy="70" r="9"/>
<text class="s m" x="160" y="56" text-anchor="middle">(1,1)</text>
<path class="la" d="M195,120 H264" marker-end="url(#b0701c1)"/>
<text class="s ac" x="230" y="108" text-anchor="middle">hidden</text>
<text class="s ac" x="230" y="140" text-anchor="middle">layer</text>
<line class="gr" x1="280" y1="170" x2="465" y2="170"/>
<line class="gr" x1="290" y1="178" x2="290" y2="50"/>
<path class="lo" d="M312.5,180.0 L462.5,80.0"/>
<circle class="bx" cx="290" cy="170" r="9"/>
<text class="s m" x="290" y="192" text-anchor="middle">(0,0)</text>
<circle class="fa" cx="365" cy="170" r="9"/>
<text class="s m" x="369" y="192" text-anchor="middle">(0,1),(1,0)</text>
<circle class="bx" cx="440" cy="70" r="9"/>
<text class="s m" x="440" y="56" text-anchor="middle">(1,1)</text>
<text class="s mono" x="20" y="222">h₁ = ReLU(x₁ + x₂)</text>
<text class="s mono" x="20" y="242">h₂ = ReLU(x₁ + x₂ − 1)</text>
<text class="s m" x="20" y="262">(one choice of weights)</text>
<text class="s" x="290" y="222">the two 1s merge:</text>
<text class="s ok" x="290" y="242">one line now works</text>
</svg>
<figcaption>The hidden layer moves points so that the two positives meet; then one straight line is enough.</figcaption>
</figure>

Problem wasn't imagining stacked layers. Problem was nobody knew how to *train* them. Perceptron learning rule works for one layer, breaks for two. Took until 1986 — Rumelhart, Hinton, Williams published **backpropagation** — for training deep networks to become practical.

## Stacking Layers — The Multilayer Perceptron

**Multilayer Perceptron** (MLP) = stacked layers of neurons, every neuron connected to every neuron in next layer. First layer takes raw inputs. Last layer produces output. Everything between = **hidden layer** — hidden because we never directly observe its outputs; they're intermediate representations network invents on its own.

Back to spam detector. One neuron + two features → one line through "word count vs. has-link" space. Hidden layer of four neurons → four lines. Each hidden neuron detects different pattern — one fires for short emails with links, another for long emails without links, third for specific word-count range. Output neuron combines four signals into final spam score. Hidden layer created new **representation** of email — richer than raw features, tailored to task.

```python
import numpy as np

def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

# 2 inputs → 4 hidden → 1 output
W1 = np.random.randn(4, 2) * 0.5
b1 = np.zeros(4)
W2 = np.random.randn(1, 4) * 0.5
b2 = np.zeros(1)

x = np.array([150, 1])            # our email
h = relu(W1 @ x + b1)             # hidden layer: 4 intermediate features
out = sigmoid(W2 @ h + b2)        # output layer: spam probability
print(f"Spam score: {out[0]:.3f}")
```

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="A 2 to 4 to 1 network. Input x has shape (2,), W1 is (4, 2), hidden h has shape (4,), W2 is (1, 4), output has shape (1,)."><title>A 2 to 4 to 1 network. Input x has shape (2,), W1 is (4, 2), hidden h has shape (4,), W2 is (1, 4), output has shape (1,).</title><desc>Every input feeds every hidden neuron, and every hidden neuron feeds the output; the shapes chain as (2,) to (4,) to (1,).</desc>
<path class="ln" d="M60,120 L240,75"/>
<path class="ln" d="M60,120 L240,125"/>
<path class="ln" d="M60,120 L240,175"/>
<path class="ln" d="M60,120 L240,225"/>
<path class="ln" d="M60,190 L240,75"/>
<path class="ln" d="M60,190 L240,125"/>
<path class="ln" d="M60,190 L240,175"/>
<path class="ln" d="M60,190 L240,225"/>
<path class="ln" d="M240,75 L410,150"/>
<path class="ln" d="M240,125 L410,150"/>
<path class="ln" d="M240,175 L410,150"/>
<path class="ln" d="M240,225 L410,150"/>
<circle class="bx" cx="60" cy="120" r="20"/>
<text class="s" x="60" y="125" text-anchor="middle">150</text>
<circle class="bx" cx="60" cy="190" r="20"/>
<text class="s" x="60" y="195" text-anchor="middle">1</text>
<circle class="bxa" cx="240" cy="75" r="18"/>
<text class="s" x="240" y="80" text-anchor="middle">h₁</text>
<circle class="bxa" cx="240" cy="125" r="18"/>
<text class="s" x="240" y="130" text-anchor="middle">h₂</text>
<circle class="bxa" cx="240" cy="175" r="18"/>
<text class="s" x="240" y="180" text-anchor="middle">h₃</text>
<circle class="bxa" cx="240" cy="225" r="18"/>
<text class="s" x="240" y="230" text-anchor="middle">h₄</text>
<circle class="bxo" cx="410" cy="150" r="22"/>
<text x="410" y="155" text-anchor="middle">p</text>
<text class="h" x="60" y="24" text-anchor="middle">input</text>
<text class="h" x="240" y="24" text-anchor="middle">hidden: ReLU</text>
<text class="h" x="410" y="24" text-anchor="middle">out: sigmoid</text>
<text class="s mono" x="60" y="262" text-anchor="middle">x (2,)</text>
<text class="s mono" x="240" y="262" text-anchor="middle">h (4,)</text>
<text class="s mono" x="410" y="262" text-anchor="middle">out (1,)</text>
<text class="s mono ac" x="150" y="286" text-anchor="middle">W1 (4,2) + b1</text>
<text class="s mono ac" x="330" y="286" text-anchor="middle">W2 (1,4) + b2</text>
</svg>
<figcaption>Every input feeds every hidden neuron, and every hidden neuron feeds the output; the shapes chain as (2,) to (4,) to (1,).</figcaption>
</figure>

Each layer applies linear transformation (matrix multiply + bias) followed by nonlinear activation. Linear part rotates and scales space. Nonlinear part *bends* it. Stack enough bend-and-rotate operations → warp input space into nearly any shape, separating classes no single line could touch.

That's depth in "deep learning." Single neuron = one weighted sum. Deep network composes hundreds, each building on representations from layer before. First layer of image network detects edges. Second combines edges into textures. Third composes textures into parts. Fourth recognizes object. Each layer = assembly line station. Origami analogy works here too — each layer is another fold, enough folds → remarkably complex shapes.

Doesn't tell complete story though. Haven't discussed *which* activation function to use and why it matters, how to initialize weights so training doesn't collapse, or the remarkable theorem saying these networks approximate any function — and why that theorem is less helpful than it sounds.

Short version: ReLU for hidden layers, sigmoid or softmax for outputs, He initialization for ReLU networks. 80% of the way there.

But if discomfort of not knowing what's underneath nags, read on.

## Why Nonlinearity Is Everything

Experiment revealing why activation functions aren't optional decoration. Two linear layers: y = W₂(W₁x). Expand: y = (W₂W₁)x = Wx. Two layers collapse into one matrix multiply. Stack hundred linear layers → still single matrix multiply. Proof is one line of algebra, implication devastating: **without nonlinear activation between layers, depth is illusion.**

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Top: two linear layers with nothing between them equal one matrix W = W2 W1. Bottom: with ReLU between them the layers cannot merge."><title>Top: two linear layers with nothing between them equal one matrix W = W2 W1. Bottom: with ReLU between them the layers cannot merge.</title><desc>Without a nonlinearity two layers are one matrix; a ReLU between them stops the merge.</desc>
<defs><marker id="b0701e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0701e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="24">No activation: layers merge</text>
<rect class="bx" x="10" y="40" width="44" height="40" rx="5"/>
<text x="32" y="63.9" text-anchor="middle">x</text>
<rect class="bx" x="80" y="40" width="60" height="40" rx="5"/>
<text x="110" y="63.9" text-anchor="middle">W₁</text>
<rect class="bx" x="166" y="40" width="60" height="40" rx="5"/>
<text x="196" y="63.9" text-anchor="middle">W₂</text>
<rect class="bx" x="252" y="40" width="44" height="40" rx="5"/>
<text x="274" y="63.9" text-anchor="middle">y</text>
<path class="ln" d="M54,60 H78" marker-end="url(#b0701e1)"/>
<path class="ln" d="M140,60 H164" marker-end="url(#b0701e1)"/>
<path class="ln" d="M226,60 H250" marker-end="url(#b0701e1)"/>
<text class="l" x="318" y="66" text-anchor="middle">=</text>
<rect class="bxw" x="340" y="40" width="130" height="40" rx="5"/>
<text x="405" y="63.9" text-anchor="middle">W = W₂W₁</text>
<text class="s mono" x="10" y="104">y = W₂(W₁x) = (W₂W₁)x</text>
<text class="s wa" x="330" y="104">depth is wasted</text>
<line class="gr" x1="10" y1="122" x2="470" y2="122"/>
<text class="h" x="10" y="148">With ReLU between: no merge</text>
<rect class="bx" x="10" y="162" width="44" height="40" rx="5"/>
<text x="32" y="185.9" text-anchor="middle">x</text>
<rect class="bx" x="80" y="162" width="60" height="40" rx="5"/>
<text x="110" y="185.9" text-anchor="middle">W₁</text>
<rect class="bxa" x="166" y="162" width="64" height="40" rx="5"/>
<text x="198" y="185.9" text-anchor="middle">ReLU</text>
<rect class="bx" x="256" y="162" width="60" height="40" rx="5"/>
<text x="286" y="185.9" text-anchor="middle">W₂</text>
<rect class="bxo" x="342" y="162" width="44" height="40" rx="5"/>
<text x="364" y="185.9" text-anchor="middle">y</text>
<path class="la" d="M54,182 H78" marker-end="url(#b0701e2)"/>
<path class="la" d="M140,182 H164" marker-end="url(#b0701e2)"/>
<path class="la" d="M230,182 H254" marker-end="url(#b0701e2)"/>
<path class="la" d="M316,182 H340" marker-end="url(#b0701e2)"/>
<text class="s ok" x="10" y="224">each bend adds a shape one matrix cannot make</text>
</svg>
<figcaption>Without a nonlinearity two layers are one matrix; a ReLU between them stops the merge.</figcaption>
</figure>

50-layer network would compute same family of functions as single layer. All that depth, all those parameters → expensive way to do linear regression.

Activation functions break this collapse. Inserting nonlinear function after each linear transformation makes each layer's output something next layer *cannot* replicate with matrix multiply alone. Each layer carves new nonlinear boundary in representation space, composition of these boundaries — like successive origami folds — approximates arbitrarily complex functions. Activation function turns stack of matrix multiplies into universal computing machine.

## ReLU and the Dying Neuron Problem

For years, everyone used sigmoid. Networks deeper than two-three layers wouldn't train — gradients evaporated to nothing by early layers. Field was stuck. Then came **Rectified Linear Unit**:

```text
ReLU(x) = max(0, x)
```

That's it. Positive input → pass through unchanged. Negative → output zero. Looks too simple to matter, but three properties made it activation function that unlocked deep learning.

First: gradient for positive inputs = exactly 1. Not 0.25 (sigmoid's max), not decaying toward zero — flat, constant 1. Gradients flow through ReLU layers like water through open pipe, no matter how deep. Killed vanishing gradient problem for feedforward networks.

Second: **sparse activation**. For any input, ~half neurons in layer output zero. Sounds wasteful, but it's implicit regularization. Network forced to distribute computation across different neurons for different inputs → more interpretable representations, less overfitting.

Third: computational cost. ReLU = comparison and branch. No exponentials, no divisions. On GPU processing millions of activations per forward pass, this adds up.

```python
import torch
import torch.nn.functional as F

x = torch.linspace(-3, 3, 7)
print(F.relu(x))
# tensor([0., 0., 0., 0., 1., 2., 3.])  — negative inputs silenced
```

ReLU has failure mode. If neuron's weights drift where pre-activation is negative for every training example — happens with bad initialization or aggressive learning rate — output permanently zero. Gradient also zero. Weights never update. Neuron is **dead**. Contributes nothing for rest of training, never coming back.

**Dying ReLU problem** — not rare. With poor initialization, 20–40% neurons can die in first few epochs. Watch training runs where loss plateaus suspiciously early, check hidden activations → third of neurons flatlined at zero.

**Leaky ReLU** = standard insurance. For negative inputs, outputs small fraction (typically 0.01x) instead of zero. Dead neurons recover because nonzero gradient exists. **PReLU** makes slope learnable, **ELU** uses smooth exponential for negatives, but Leaky ReLU α=0.01 is pragmatic default.

```python
print(F.leaky_relu(x, negative_slope=0.01))
# tensor([-0.0300, -0.0200, -0.0100, 0.0000, 1.0000, 2.0000, 3.0000])
# negative side: tiny but nonzero — a lifeline for dead neurons
```

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="ReLU and Leaky ReLU plotted from x = -3 to 3. Below x = 0, ReLU is flat with gradient 0, so a neuron stuck there is dead. Leaky ReLU has slope 0.01 there, so it can recover. Above 0 both have gradient 1."><title>ReLU and Leaky ReLU plotted from x = -3 to 3. Below x = 0, ReLU is flat with gradient 0, so a neuron stuck there is dead. Leaky ReLU has slope 0.01 there, so it can recover. Above 0 both have gradient 1.</title><desc>Below zero ReLU has gradient 0 (dead); Leaky ReLU keeps a small gradient of 0.01 (can recover).</desc>
<text class="h" x="20" y="24">ReLU</text>
<line class="gr" x1="20" y1="125" x2="210" y2="125"/>
<line class="gr" x1="115" y1="138" x2="115" y2="42"/>
<text class="s m" x="25" y="141" text-anchor="middle">−3</text>
<text class="s m" x="205" y="141" text-anchor="middle">3</text>
<text class="s m" x="109" y="54" text-anchor="end">3</text>
<path class="la" d="M25.0,125.0 L115.0,125.0 L205.0,50.0"/>
<circle class="fa" cx="25" cy="125" r="3"/>
<circle class="fa" cx="55" cy="125" r="3"/>
<circle class="fa" cx="85" cy="125" r="3"/>
<circle class="fa" cx="115" cy="125" r="3"/>
<circle class="fa" cx="145" cy="100" r="3"/>
<circle class="fa" cx="175" cy="75" r="3"/>
<circle class="fa" cx="205" cy="50" r="3"/>
<rect class="bxw" x="25" y="152" width="88" height="40" rx="5"/>
<text class="s" x="69" y="166.9" text-anchor="middle">x &lt; 0</text>
<text class="s" x="69" y="183.9" text-anchor="middle">grad 0</text>
<text class="s wa" x="25" y="214">stuck below 0: dead</text>
<rect class="bxa" x="117" y="152" width="88" height="40" rx="5"/>
<text class="s" x="161" y="166.9" text-anchor="middle">x &gt; 0</text>
<text class="s" x="161" y="183.9" text-anchor="middle">grad 1</text>
<text class="h" x="260" y="24">Leaky ReLU, α = 0.01</text>
<line class="gr" x1="260" y1="125" x2="450" y2="125"/>
<line class="gr" x1="355" y1="138" x2="355" y2="42"/>
<text class="s m" x="265" y="141" text-anchor="middle">−3</text>
<text class="s m" x="445" y="141" text-anchor="middle">3</text>
<text class="s m" x="349" y="54" text-anchor="end">3</text>
<path class="la" d="M265.0,125.8 L355.0,125.0 L445.0,50.0"/>
<circle class="fa" cx="265" cy="125.75" r="3"/>
<circle class="fa" cx="295" cy="125.5" r="3"/>
<circle class="fa" cx="325" cy="125.25" r="3"/>
<circle class="fa" cx="355" cy="125" r="3"/>
<circle class="fa" cx="385" cy="100" r="3"/>
<circle class="fa" cx="415" cy="75" r="3"/>
<circle class="fa" cx="445" cy="50" r="3"/>
<rect class="bxo" x="265" y="152" width="88" height="40" rx="5"/>
<text class="s" x="309" y="166.9" text-anchor="middle">x &lt; 0</text>
<text class="s" x="309" y="183.9" text-anchor="middle">grad 0.01</text>
<text class="s ok" x="265" y="214">small slope: can recover</text>
<rect class="bxa" x="357" y="152" width="88" height="40" rx="5"/>
<text class="s" x="401" y="166.9" text-anchor="middle">x &gt; 0</text>
<text class="s" x="401" y="183.9" text-anchor="middle">grad 1</text>
</svg>
<figcaption>Below zero ReLU has gradient 0 (dead); Leaky ReLU keeps a small gradient of 0.01 (can recover).</figcaption>
</figure>

ReLU's limitation — hard cutoff at zero — motivated next generation of activation functions.

## The Smooth Gates — GELU and Swish

ReLU makes binary decision at zero: pass or block. No in-between. For ConvNets this works brilliantly. But transformers — processing subtle, distributed patterns across long sequences — benefit from softer decision boundary.

**Gaussian Error Linear Unit** (GELU) handles this with probabilistic twist:

```text
GELU(x) = x · Φ(x)
```

Φ(x) = **CDF of standard normal distribution** — probability random sample from bell curve falls below x. Large positive values pass through nearly unchanged (Φ(x) ≈ 1). Large negatives get zeroed (Φ(x) ≈ 0). Key: small negative values get small, nonzero output weighted by probability of being positive. GELU doesn't slam gate shut at zero. Eases it closed, smoothly.

Key intuition: each input gated by how likely it is to be "on" under Gaussian distribution. Every neuron asks "how confident am I that this signal matters?" and scales accordingly. Smooth gating plays well with high-dimensional loss landscapes transformers navigate, and with layer normalization keeping activations roughly Gaussian.

```python
x = torch.linspace(-3, 3, 7)
print(F.gelu(x))
# tensor([-0.0036, -0.0454, -0.1587, 0.0000, 0.8413, 1.9546, 2.9964])
# small negatives produce small negative outputs — the smooth gate in action
```

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="GELU and ReLU from x = -3 to 3. GELU follows x for large x, dips slightly below zero for small negatives, lowest marked point GELU(-1) = -0.159, and fades to 0 for large negatives."><title>GELU and ReLU from x = -3 to 3. GELU follows x for large x, dips slightly below zero for small negatives, lowest marked point GELU(-1) = -0.159, and fades to 0 for large negatives.</title><desc>GELU eases the gate shut: near zero it bends smoothly and lets small negatives through a little.</desc>
<defs><marker id="b0701g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="50" y1="190" x2="430" y2="190"/>
<line class="gr" x1="240" y1="222" x2="240" y2="32"/>
<path class="ln dash" d="M60.0,190.0 L240.0,190.0 L420.0,40.0"/>
<path class="la" d="M60.0,190.2 L63.0,190.2 L66.0,190.3 L69.0,190.3 L72.0,190.4 L75.0,190.4 L78.0,190.5 L81.0,190.5 L84.0,190.6 L87.0,190.7 L90.0,190.8 L93.0,190.9 L96.0,191.0 L99.0,191.1 L102.0,191.2 L105.0,191.4 L108.0,191.5 L111.0,191.7 L114.0,191.9 L117.0,192.1 L120.0,192.3 L123.0,192.5 L126.0,192.7 L129.0,193.0 L132.0,193.2 L135.0,193.5 L138.0,193.8 L141.0,194.1 L144.0,194.4 L147.0,194.7 L150.0,195.0 L153.0,195.3 L156.0,195.7 L159.0,196.0 L162.0,196.3 L165.0,196.6 L168.0,196.9 L171.0,197.2 L174.0,197.5 L177.0,197.7 L180.0,197.9 L183.0,198.1 L186.0,198.3 L189.0,198.4 L192.0,198.5 L195.0,198.5 L198.0,198.5 L201.0,198.4 L204.0,198.2 L207.0,198.0 L210.0,197.7 L213.0,197.3 L216.0,196.9 L219.0,196.4 L222.0,195.7 L225.0,195.0 L228.0,194.2 L231.0,193.3 L234.0,192.3 L237.0,191.2 L240.0,190.0 L243.0,188.7 L246.0,187.3 L249.0,185.8 L252.0,184.2 L255.0,182.5 L258.0,180.7 L261.0,178.9 L264.0,176.9 L267.0,174.8 L270.0,172.7 L273.0,170.5 L276.0,168.2 L279.0,165.9 L282.0,163.5 L285.0,161.0 L288.0,158.5 L291.0,155.9 L294.0,153.3 L297.0,150.6 L300.0,147.9 L303.0,145.2 L306.0,142.5 L309.0,139.7 L312.0,136.9 L315.0,134.1 L318.0,131.3 L321.0,128.5 L324.0,125.7 L327.0,122.8 L330.0,120.0 L333.0,117.2 L336.0,114.4 L339.0,111.6 L342.0,108.8 L345.0,106.0 L348.0,103.2 L351.0,100.5 L354.0,97.7 L357.0,95.0 L360.0,92.3 L363.0,89.6 L366.0,86.9 L369.0,84.2 L372.0,81.5 L375.0,78.9 L378.0,76.2 L381.0,73.6 L384.0,71.0 L387.0,68.4 L390.0,65.8 L393.0,63.2 L396.0,60.6 L399.0,58.0 L402.0,55.5 L405.0,52.9 L408.0,50.4 L411.0,47.8 L414.0,45.3 L417.0,42.7 L420.0,40.2"/>
<circle class="fa" cx="60" cy="190.202" r="3.5"/>
<circle class="fa" cx="120" cy="192.275" r="3.5"/>
<circle class="fa" cx="180" cy="197.933" r="3.5"/>
<circle class="fa" cx="240" cy="190" r="3.5"/>
<circle class="fa" cx="300" cy="147.933" r="3.5"/>
<circle class="fa" cx="360" cy="92.275" r="3.5"/>
<circle class="fa" cx="420" cy="40.2025" r="3.5"/>
<text class="s m" x="60" y="208" text-anchor="middle">−3</text>
<text class="s m" x="420" y="208" text-anchor="middle">3</text>
<text class="s m" x="300" y="208" text-anchor="middle">1</text>
<text class="s m" x="232" y="44" text-anchor="end">3</text>
<path class="la" d="M56,50 H84"/>
<text x="92" y="55">GELU = x·Φ(x)</text>
<path class="ln dash" d="M56,76 H84"/>
<text x="92" y="81">ReLU</text>
<text class="s" x="56" y="116">big x: GELU ≈ x</text>
<text class="s" x="56" y="136">negative x: small</text>
<text class="s" x="56" y="154">leak, then fades</text>
<text class="s ac" x="180" y="236" text-anchor="middle">GELU(−1) = −0.159</text>
<path class="ln" d="M180,223 V203.93276269657287" marker-end="url(#b0701g1)"/>
</svg>
<figcaption>GELU eases the gate shut: near zero it bends smoothly and lets small negatives through a little.</figcaption>
</figure>

GELU = default in BERT, GPT, Vision Transformers. Frameworks provide efficient approximation: `nn.GELU()`. Use for transformer architectures.

**SiLU** (also called **Swish**) takes simpler path: `SiLU(x) = x · σ(x)`. Input gates itself through own sigmoid. Shape strikingly similar to GELU — two functions differ by <0.1 across most of range. Discovered via automated architecture search at Google Brain (2017), shows up in EfficientNet and some diffusion model backbones.

Practical difference between GELU and SiLU? Negligible in most experiments. Use whichever your architecture's reference implementation specifies. From scratch: GELU has more empirical backing for transformers, SiLU for ConvNets. In most cases, difference doesn't matter.

## Sigmoid, Tanh, and Softmax — The Output Activations

Some activation functions don't belong in hidden layers anymore, but far from dead. Found permanent homes in output layers and specific architectures.

**Sigmoid**, σ(x) = 1/(1+e⁻ˣ), squashes any real number into (0, 1). For hidden layers = disaster. Max gradient is 0.25 (at x=0), drops to near-zero for |x| > 4. Chain five sigmoid layers → gradient = 0.25⁵ ≈ 0.001. That's **vanishing gradient problem**, why deep sigmoid networks from 1990s barely trained. Also: sigmoid outputs always positive (never zero-centered), forces weight gradients to zig-zag during optimization.

But sigmoid has one perfect job: **output layer of binary classifier**. Need number between 0 and 1 interpretable as probability — sigmoid delivers exactly that. Paired with binary cross-entropy, gradients simplify to (predicted − actual). Where sigmoid lives now, not going anywhere.

**Tanh** squashes inputs to (−1, 1). Rescaled sigmoid — tanh(x) = 2σ(2x) − 1 — but zero-centered output eliminates zig-zag gradient problem, max derivative = 1.0 instead of 0.25. Still saturates at extremes, shares sigmoid's vanishing gradient for deep stacking. Found inside **LSTM and GRU gates** where bounded (−1, 1) outputs are deliberate design choice. For new architectures, tanh in hidden layers mostly historical.

**Softmax** different from others — not per-neuron activation. Operates across entire vector of raw scores (**logits**), converts into probability distribution:

```text
softmax(zᵢ) = eᶻⁱ / Σⱼ eᶻʲ
```

Every output lands in (0, 1), sums to exactly 1. Standard final activation for **multi-class classification** — if spam detector had three categories (spam, promotional, legitimate), final layer = three neurons feeding softmax, output = probability distribution over categories.

Useful trick: divide logits by **temperature** T before softmax. Low T (<1) sharpens distribution toward highest logit. High T (>1) flattens toward uniform. Shows up in LLM text generation (controlling "creativity"), knowledge distillation (soft targets at T=20), calibrating overconfident models.

```python
logits = torch.tensor([2.0, 1.0, 0.1])

print(F.softmax(logits / 0.5, dim=0))  # sharp:  [0.836, 0.113, 0.051]
print(F.softmax(logits / 1.0, dim=0))  # normal: [0.659, 0.242, 0.099]
print(F.softmax(logits / 2.0, dim=0))  # flat:   [0.457, 0.278, 0.265]
```

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="Softmax of logits 2.0, 1.0, 0.1 at three temperatures. T = 0.5 gives 0.836, 0.113, 0.051. T = 1 gives 0.659, 0.242, 0.099. T = 2 gives 0.457, 0.278, 0.265."><title>Softmax of logits 2.0, 1.0, 0.1 at three temperatures. T = 0.5 gives 0.836, 0.113, 0.051. T = 1 gives 0.659, 0.242, 0.099. T = 2 gives 0.457, 0.278, 0.265.</title><desc>Low temperature sharpens the distribution toward the top logit; high temperature flattens it.</desc>
<text class="h" x="20" y="22">softmax(logits / T)</text>
<text class="s m" x="220" y="22">logits 2.0, 1.0, 0.1</text>
<line class="gr" x1="20" y1="200" x2="460" y2="200"/>
<rect class="bxa" x="34" y="74.6" width="34" height="125.4" rx="2"/>
<text class="s" x="51" y="68.6" text-anchor="middle">0.836</text>
<text class="s m" x="51" y="216" text-anchor="middle">2.0</text>
<rect class="bx" x="76" y="183.05" width="34" height="16.95" rx="2"/>
<text class="s" x="93" y="177.05" text-anchor="middle">0.113</text>
<text class="s m" x="93" y="216" text-anchor="middle">1.0</text>
<rect class="bx" x="118" y="192.35" width="34" height="7.65" rx="2"/>
<text class="s" x="135" y="186.35" text-anchor="middle">0.051</text>
<text class="s m" x="135" y="216" text-anchor="middle">0.1</text>
<text x="93" y="240" text-anchor="middle">T = 0.5</text>
<text class="s m" x="93" y="258" text-anchor="middle">sharp</text>
<rect class="bxa" x="184" y="101.15" width="34" height="98.85" rx="2"/>
<text class="s" x="201" y="95.15" text-anchor="middle">0.659</text>
<text class="s m" x="201" y="216" text-anchor="middle">2.0</text>
<rect class="bx" x="226" y="163.7" width="34" height="36.3" rx="2"/>
<text class="s" x="243" y="157.7" text-anchor="middle">0.242</text>
<text class="s m" x="243" y="216" text-anchor="middle">1.0</text>
<rect class="bx" x="268" y="185.15" width="34" height="14.85" rx="2"/>
<text class="s" x="285" y="179.15" text-anchor="middle">0.099</text>
<text class="s m" x="285" y="216" text-anchor="middle">0.1</text>
<text x="243" y="240" text-anchor="middle">T = 1</text>
<text class="s m" x="243" y="258" text-anchor="middle">normal</text>
<rect class="bxa" x="334" y="131.45" width="34" height="68.55" rx="2"/>
<text class="s" x="351" y="125.45" text-anchor="middle">0.457</text>
<text class="s m" x="351" y="216" text-anchor="middle">2.0</text>
<rect class="bx" x="376" y="158.3" width="34" height="41.7" rx="2"/>
<text class="s" x="393" y="152.3" text-anchor="middle">0.278</text>
<text class="s m" x="393" y="216" text-anchor="middle">1.0</text>
<rect class="bx" x="418" y="160.25" width="34" height="39.75" rx="2"/>
<text class="s" x="435" y="154.25" text-anchor="middle">0.265</text>
<text class="s m" x="435" y="216" text-anchor="middle">0.1</text>
<text x="393" y="240" text-anchor="middle">T = 2</text>
<text class="s m" x="393" y="258" text-anchor="middle">flat</text>
</svg>
<figcaption>Low temperature sharpens the distribution toward the top logit; high temperature flattens it.</figcaption>
</figure>

## Weight Initialization — Xavier and He

Question that confuses many: why does way you *start* weights matter so much? Network learns right weights through training anyway, right?

Wrong. Starting point determines whether training even gets off the ground.

Initialize all weights to same value → every neuron computes same thing. Same gradients. Update identically. Stay identical forever. Paid for 256 neurons, getting expressive power of one. This = **symmetry breaking problem**, why we initialize randomly.

But random isn't enough. Too large → activations explode, outputs saturate, gradients become enormous or NaN. Too small → signal shrinks to nothing through layers (vanishing activation). Both make training impossible or painfully slow. Need random initialization at right *scale*.

**Xavier initialization** (Glorot, 2010) — designed for sigmoid/tanh. Idea: keep variance of activations roughly constant across layers. Layer with n\_in inputs and n\_out outputs → draw weights with variance 2/(n\_in + n\_out). Signals neither amplify nor shrink forward, gradients neither explode nor vanish backward.

**He initialization** (Kaiming, 2015) — adapted for ReLU. ReLU zeros out ~half its inputs, surviving activations need twice the magnitude to maintain variance. Fix: variance 2/n\_in — twice Xavier's scale. This one change made training networks with dozens or hundreds of ReLU layers practical.

```python
import torch.nn as nn

# Xavier — use with sigmoid/tanh
layer_xavier = nn.Linear(256, 128)
nn.init.xavier_normal_(layer_xavier.weight)

# He — use with ReLU
layer_he = nn.Linear(256, 128)
nn.init.kaiming_normal_(layer_he.weight, nonlinearity='relu')
```

Rule is simple: **He initialization for ReLU networks, Xavier for sigmoid/tanh**. PyTorch default = Kaiming uniform, reasonable for ReLU. Using GELU in transformer → convention is Xavier (most transformer codebases handle this). Mixing these when porting architectures causes subtle bugs — training doesn't fail, it's mysteriously slower. Worst kind of bug.

## The Universal Approximation Theorem

Now the theorem that sounds too good to be true.

**Universal Approximation Theorem** (Cybenko 1989; Hornik 1991): neural network with single hidden layer and sufficient neurons can approximate any continuous function on bounded domain to any desired accuracy. Any function. One hidden layer. Enough neurons + right weights.

First reaction: "why need deep networks? One fat hidden layer should suffice." In theory, yes. In practice, "sufficient neurons" can mean astronomically large number. Functions that 10-layer network represents with few thousand parameters would require single-layer network with millions or billions of neurons. Theorem = existence proof, not construction guide — tells you solution *exists*, says nothing about finding weights, training time, or neuron count needed.

Where depth becomes necessity, not luxury. Deep networks compose features hierarchically — first layer detects edges, second combines into textures, third composes into parts. Compositional structure mirrors hierarchical structure of real-world data, achieves same expressive power with exponentially fewer parameters than wide, shallow network.

Key insight: no one fully knows *why* depth provides such dramatic efficiency gains. Theoretical results show certain functions require exponentially many neurons shallow but only polynomially many deep. Empirical evidence from every successful deep learning system confirms it. But full picture of why depth + compositionality works so well on real-world problems — still active research. Honest answer: it works, we know some reasons why, still figuring out rest.

## Recall

1. What three things does an artificial neuron do with its inputs?
2. Why can a single perceptron not learn XOR, and what fixes it?
3. What happens if you stack many linear layers with no activation between them?
4. What is a dead ReLU neuron, and what is the standard insurance against it?
5. Which weight initialization goes with ReLU, and which with sigmoid/tanh? Give the variances.
6. What does the Universal Approximation Theorem promise, and what does it not tell you?

<details><summary>Answers</summary>

1. Multiplies each input by a weight, adds a bias, passes the result through a nonlinear activation function.
2. XOR is not linearly separable: positives sit on opposite corners, so no single line separates them. A hidden layer fixes it — two hidden neurons draw two lines, a third neuron combines them (the hidden layer folds input space).
3. They collapse into one matrix multiply: y = W₂(W₁x) = (W₂W₁)x = Wx. Without nonlinearity, depth is an illusion — a 50-layer net computes the same family of functions as one layer.
4. A neuron whose pre-activation is negative for every training example: output zero, gradient zero, weights never update. Leaky ReLU (small slope, typically 0.01x, for negative inputs) gives a nonzero gradient so it can recover.
5. He (Kaiming) for ReLU: variance 2/n_in. Xavier (Glorot) for sigmoid/tanh: variance 2/(n_in + n_out).
6. One hidden layer with enough neurons can approximate any continuous function on a bounded domain. It is an existence proof: it says nothing about finding the weights, training time, or how many neurons (possibly astronomically many).

</details>

## Related on BackpropBytes

- [05 Deep Learning](../parts/05-deep-learning.html)
- [05 Deep Learning · Full syllabus](../syllabus/05-deep-learning.html)
- [047 — prereq: 03 Math › Linear Algebra](../topics/047-linear-algebra-prereq.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
