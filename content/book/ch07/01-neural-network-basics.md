# Neural Network Basics

*Neurons · Perceptrons · Activations · Initialization*

## Idea

A neuron = weighted sum + bias, then a nonlinear bend (activation). Stack neurons in layers, put nonlinearity between them, start weights at the right scale — network learns shapes one straight line cannot (like XOR).

## Picture

```mermaid
flowchart LR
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

print(neuron(x, w, b))    # 0.73 — looks fairly spammy
```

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

In 1969, Minsky and Papert published *Perceptrons* — proved this limitation with mathematical rigor. Reaction was severe: funding dried up, labs pivoted to symbolic AI, neural networks entered **first AI winter**. For roughly a decade, field considered dead end.

XOR confused me for years. Not the math — the *response*. Fix is obvious in hindsight: use more than one layer. Single neuron draws one line. Two neurons in hidden layer draw two lines. Third neuron on top combines those boundaries, carves out XOR pattern. Hidden layer *transforms* input space — folding it like origami until tangled classes become separable.

Think: sheet of paper with two blue dots and two red dots on opposite corners. Can't separate colors with one straight cut. But fold paper in half → both blue dots on one side, both red on other. One cut does it. That fold = what hidden layer does to input space.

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

Each layer applies linear transformation (matrix multiply + bias) followed by nonlinear activation. Linear part rotates and scales space. Nonlinear part *bends* it. Stack enough bend-and-rotate operations → warp input space into nearly any shape, separating classes no single line could touch.

That's depth in "deep learning." Single neuron = one weighted sum. Deep network composes hundreds, each building on representations from layer before. First layer of image network detects edges. Second combines edges into textures. Third composes textures into parts. Fourth recognizes object. Each layer = assembly line station. Origami analogy works here too — each layer is another fold, enough folds → remarkably complex shapes.

Doesn't tell complete story though. Haven't discussed *which* activation function to use and why it matters, how to initialize weights so training doesn't collapse, or the remarkable theorem saying these networks approximate any function — and why that theorem is less helpful than it sounds.

Short version: ReLU for hidden layers, sigmoid or softmax for outputs, He initialization for ReLU networks. 80% of the way there.

But if discomfort of not knowing what's underneath nags, read on.

## Why Nonlinearity Is Everything

Experiment revealing why activation functions aren't optional decoration. Two linear layers: y = W₂(W₁x). Expand: y = (W₂W₁)x = Wx. Two layers collapse into one matrix multiply. Stack hundred linear layers → still single matrix multiply. Proof is one line of algebra, implication devastating: **without nonlinear activation between layers, depth is illusion.**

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
