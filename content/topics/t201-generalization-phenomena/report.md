# 201 — Generalization phenomena

**Part:** 05 Deep Learning > Making Training Work — Regularization, Debugging, Monitoring, Tuning
**Status:** done
**Method:** read the primary paper of each phenomenon, write down the claim, the number and the mechanism, then cross-check every number in a second source before it went in.

## What we are looking at

Generalization is the gap between what a model does on data it saw and data it did not. For decades the story was the bias-variance trade-off: more capacity lowers bias and raises variance, so test error is a U-curve and the best model sits at the bottom. Modern practice broke the right half of that story. Networks far larger than their training set interpolate it exactly and still generalize.

Each phenomenon below is one piece that replaced the simple story:

- **Double descent** shows the U-curve is only the left half of the real curve.
- **Lottery tickets** show overparameterization buys *trainability*, not just raw capacity.
- **Grokking** shows test accuracy can arrive long after training accuracy is perfect.
- **Loss landscape** geometry shows which minima generalize and why "flat" needs care.
- **NTK** shows that infinite width has a clean theory, and what that theory cannot see.
- **Hopfield networks** show associative memory is the ancestor of attention.
- **NAS** shows architecture itself is a searchable object.

## 1. Prereq: the bias-variance trade-off

For a model f learned from a random training set, the expected squared error at a point decomposes as

```
E[(y - f(x))²] = noise² + bias(f(x))² + variance(f(x))
```

- **Bias** is how wrong the average model is. **Variance** is how much the model moves when the training set changes. **Noise** is irreducible.
- The classical picture: small capacity → high bias, low variance; large capacity → low bias, high variance. The sum is U-shaped, so pick the capacity at the bottom.
- Assumptions baked in: a fixed capacity knob, enough data to estimate variance, and a model class whose complexity grows in one direction. The phenomena below are cases where one of those assumptions fails.

The site's classical treatment is topic 122 (04 Classical ML › Generalization: Bias-Variance, Regularization & Optimization).

## 2. Double descent

### The claim

Test error is **not** monotone in capacity. As capacity grows, error falls, then **rises to a peak at the interpolation threshold** (where the model can just fit the training set exactly), then falls again. Belkin, Hsu, Ma and Mandal published it as the "double-descent" risk curve in *Reconciling modern machine-learning practice and the classical bias-variance trade-off* (PNAS 116(32):15849–15854, 2019; arXiv:1812.11118, first posted Dec 2018).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Test error against model capacity. It falls along a classical U-curve, spikes at the interpolation threshold where parameters roughly equal samples, then falls a second time as capacity keeps growing.">
<line class="gr" x1="50" y1="260" x2="455" y2="260"/>
<line class="gr" x1="50" y1="30" x2="50" y2="260"/>
<text class="s m" x="20" y="150" transform="rotate(-90 20 150)" text-anchor="middle">test error</text>
<text class="s m" x="450" y="286" text-anchor="end">model capacity (parameters) →</text>
<path class="la" d="M70,105 C85,160 110,205 150,215 C185,223 210,205 228,170 C238,148 244,105 256,82 C268,60 282,85 298,122 C322,175 370,200 440,205"/>
<line class="ln dash" x1="256" y1="82" x2="256" y2="260"/>
<circle class="fa" cx="150" cy="215" r="3.5"/>
<circle class="fa" cx="256" cy="82" r="3.5"/>
<text class="s" x="62" y="98">classical</text>
<text class="s" x="62" y="114">U-curve</text>
<text class="s" x="305" y="66">modern</text>
<text class="s" x="305" y="82">regime</text>
<text class="s ac" x="264" y="224">interpolation</text>
<text class="s ac" x="264" y="240">threshold</text>
<text class="s m" x="150" y="245" text-anchor="middle">classical optimum</text>
<text class="s m" x="370" y="158" text-anchor="middle">second descent</text>
</svg>
<figcaption>The classical U-curve is the left half. At the interpolation threshold the model fits every point, noise included, and variance peaks; past it, the extra degrees of freedom let the optimizer pick a smaller-norm solution and error falls again.</figcaption>
</figure>

### Deep reads

- **Belkin et al. 2019 (PNAS; arXiv:1812.11118).** They demonstrate the curve for random features, two-layer networks, decision trees and k-nearest neighbours, on MNIST and other datasets, and posit a mechanism: at the threshold the learned predictor is forced to interpolate, so it must fit noise directions too; beyond it there is a large set of interpolating solutions, and the minimum-norm one has smaller norm and lower variance. They also show the peak's location tracks the number of parameters relative to the number of samples.
- **Nakkiran, Kaplun, Bansal, Yang, Barak and Sutskever, *Deep Double Descent: Where Bigger Models and More Data Hurt*** (ICLR 2020; arXiv:1912.02292). They generalize the curve to deep nets (CNNs, ResNets, Transformers) and to three axes: **model-wise** (vary size), **epoch-wise** (vary training time), **sample-wise** (vary dataset size). They define **effective model complexity (EMC)** as the training-set size and number of SGD steps at which the model just reaches near-zero training error, and conjecture that test error is a function of EMC. The uncomfortable result: in some regimes *more training data hurts* test error, because adding data moves the peak to the right, onto the model you already have. They are also honest about limits: with optimal early stopping most of these effects vanish, though they still report one model-wise case (ResNet18 on noiseless CIFAR-100).
- **Hastie, Montanari, Rosset and Tibshirani, *Surprises in High-Dimensional Ridgeless Least Squares Interpolation*** (arXiv:1903.08560). Theory for minimum-ℓ2-norm least squares in high dimensions. The risk has a peak when the number of features matches the number of samples, and in the overparameterized region it can decrease again. When the feature model is misspecified and the signal-to-noise ratio is high, the best risk can sit on the overparameterized side, which is a clean explanation of why "just stop at the U minimum" is wrong.
- **d'Ascoli et al., *Triple Descent and the Two Kinds of Overfitting*** (arXiv:2006.03509). Two peaks with different causes: one when samples equal *input dimension*, another when samples equal *parameters*. Conflating them was a source of confusion in the early double-descent literature.
- **Adlam and Pennington, *Understanding Double Descent Requires a Fine-Grained Bias-Variance Decomposition*** (arXiv:2011.03321). The total variance hides several independent sources (initialization, label noise, optimization); splitting them shows the peak is not one effect.

### Practically

- The interpolation threshold is a bad place to be: enough capacity to memorize, not enough freedom to smooth.
- Regularization (weight decay, early stopping, data augmentation, label smoothing) shifts and lowers the peak; it does not remove the phenomenon.
- Model size alone is not the knob. EMC is: parameters, epochs and data interact.

## 3. The Lottery Ticket Hypothesis

### The claim

> A randomly-initialized, dense neural network contains a subnetwork that is initialized such that, when trained in isolation, it can match the test accuracy of the original network after at most the same number of training iterations.

Frankle and Carbin, *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks* (ICLR 2019 best paper; arXiv:1803.03635).

The procedure that finds them is **iterative magnitude pruning (IMP)**: train, prune the smallest-magnitude weights (e.g. 20% per round), **reset the surviving weights to their original initialization**, retrain, repeat. At 90%+ sparsity the resulting "winning ticket" often matches or beats the dense model.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The iterative magnitude pruning loop: a dense network and its initialization are trained, the smallest weights pruned, the rest rewound to the initialization and retrained. Repeating gives a winning ticket that is over 90 percent sparse with the same test accuracy. Re-initializing from a different seed breaks it.">
<defs><marker id="t201da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="130" height="44" rx="5"/>
<text class="s" x="85" y="40" text-anchor="middle">dense net</text>
<text class="s m" x="85" y="56" text-anchor="middle">+ its init</text>
<rect class="bx" x="180" y="20" width="130" height="44" rx="5"/>
<text class="s" x="245" y="47" text-anchor="middle">train</text>
<rect class="bx" x="340" y="20" width="120" height="44" rx="5"/>
<text class="s" x="400" y="40" text-anchor="middle">prune smallest</text>
<text class="s" x="400" y="56" text-anchor="middle">20%</text>
<rect class="bx" x="340" y="100" width="120" height="44" rx="5"/>
<text class="s" x="400" y="120" text-anchor="middle">rewind to</text>
<text class="s" x="400" y="136" text-anchor="middle">original init</text>
<rect class="bx" x="180" y="100" width="130" height="44" rx="5"/>
<text class="s" x="245" y="127" text-anchor="middle">retrain</text>
<rect class="bxo" x="20" y="100" width="130" height="44" rx="5"/>
<text class="s" x="85" y="120" text-anchor="middle">winning ticket</text>
<text class="s m" x="85" y="136" text-anchor="middle">~90% sparse</text>
<path class="ln" d="M150,42 H180" marker-end="url(#t201da)"/>
<path class="ln" d="M310,42 H340" marker-end="url(#t201da)"/>
<path class="ln" d="M400,64 V100" marker-end="url(#t201da)"/>
<path class="ln" d="M340,122 H310" marker-end="url(#t201da)"/>
<path class="ln" d="M180,122 H150" marker-end="url(#t201da)"/>
<text class="s m" x="245" y="170" text-anchor="middle">repeat the loop: prune → rewind → retrain</text>
<rect class="bxw" x="20" y="180" width="440" height="46" rx="5"/>
<text class="s" x="240" y="200" text-anchor="middle">start from a different random seed and the ticket no longer trains:</text>
<text class="s" x="240" y="216" text-anchor="middle">the mask alone is not enough, the initialization is part of the prize</text>
<text class="s m" x="240" y="256" text-anchor="middle">at 90%+ sparsity a winning ticket can match the dense model</text>
</svg>
<figcaption>The loop keeps a mask and the original initialization. What makes a ticket "winning" is the pair, not the sparse shape alone.</figcaption>
</figure>

### Deep reads

- **Frankle and Carbin 2019 (arXiv:1803.03635).** The rewind is the whole point: retraining the same sparse mask from a fresh initialization fails, while retraining from the original one works. They report this on MNIST and CIFAR-10 with small conv nets.
- **Frankle, Dziugaite, Roy and Carbin, *Linear Mode Connectivity and the Lottery Ticket Hypothesis*** (ICML 2020; arXiv:1912.05671). Later in training, solutions from different SGD noise are in one linearly connected basin. Tickets only reach full accuracy once they are stable to SGD noise; that is why **late rewinding** (to iteration k instead of init) rescues larger networks.
- **Zhou, Lan, Liu and Wang, *Deconstructing Lottery Tickets: Zeros, Signs, and the Supermask*** (NeurIPS 2019; arXiv:1905.01067). The **sign** of a weight matters more than its magnitude; pruning "positive weights only" or clamping to the mask's sign produces surprisingly strong subnetworks ("supermask"). The story is not just about tiny weights.
- **Ramanujan, Wortsman, Kembhavi, Farhadi and Rastegari, *What's Hidden in a Randomly Weighted Neural Network?*** (CVPR 2020; arXiv:1911.13299). A randomly weighted Wide ResNet-50 contains a subnetwork that is smaller than, but matches, a trained ResNet-34 on ImageNet **without ever training the weights**. If a random net contains a good subnetwork, overparameterization is partly a search space for masks.
- **Liu, Sun, Zhou, Huang and Darrell, *Rethinking the Value of Network Pruning*** (ICLR 2019; arXiv:1810.05270). For structured pruning, retraining the pruned architecture from random init is comparable or better than fine-tuning the pruned weights. This is the direct tension with the lottery ticket claim, and the resolution is scope: the LTH result is about unstructured sparsity with the inherited initialization at high sparsity.
- **Frankle et al., *Pruning Neural Networks at Initialization: Why are We Missing the Mark?*** (arXiv:2009.08576). SNIP, GraSP, SynFlow and magnitude pruning at init all stay below plain magnitude pruning *after* training. Finding the mask early is hard; training is what reveals it.

### What it says about overparameterization

A dense net is not one model; it is an enormous population of subnetworks, and SGD finds one of the few that are trainable. Overparameterization raises the odds that a good ticket exists and makes optimization easier. It is not that every parameter is doing work.

## 4. Grokking

### The claim

On small algorithmic datasets, a network can reach 100% train accuracy and stay at chance test accuracy for thousands of steps, then **suddenly generalize**. Power, Burda, Edwards, Misra, Babuschkin and Misra named it *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets* (arXiv:2201.02177, Jan 2022). Smaller datasets need more optimization steps to grok, which is the opposite of the usual "more data, better generalization" instinct.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Train and test accuracy over training steps. Train accuracy hits 100 percent early. Test accuracy stays near chance for a long stretch, then jumps to 100 percent. The region between is memorization, the jump is grokking.">
<line class="gr" x1="50" y1="230" x2="455" y2="230"/>
<line class="gr" x1="50" y1="40" x2="50" y2="230"/>
<line class="gr" x1="50" y1="40" x2="455" y2="40" opacity="0.4"/>
<line class="gr" x1="50" y1="135" x2="455" y2="135" opacity="0.4"/>
<text class="s m" x="42" y="44" text-anchor="end">100%</text>
<text class="s m" x="42" y="139" text-anchor="end">50%</text>
<text class="s m" x="42" y="234" text-anchor="end">0%</text>
<text class="s m" x="60" y="255">training steps →</text>
<path class="lo" d="M60,222 C100,110 130,52 180,44 L440,42"/>
<path class="la dash" d="M60,218 C160,214 250,208 310,196 C340,188 345,115 365,65 C380,45 410,42 440,41"/>
<line class="ln dash" x1="365" y1="42" x2="365" y2="230"/>
<text class="s ok" x="250" y="32">train accuracy</text>
<text class="s ac" x="190" y="190">test accuracy</text>
<text class="s ac" x="372" y="120">grok</text>
<text class="s m" x="180" y="276" text-anchor="middle">memorize: train perfect, test at chance</text>
<text class="s m" x="400" y="292" text-anchor="middle">generalize</text>
</svg>
<figcaption>Train accuracy saturates early. Test accuracy sits at chance through a long plateau and then jumps. More training, not more capacity, closes the gap.</figcaption>
</figure>

### Deep reads

- **Power et al. 2022 (arXiv:2201.02177).** Tasks are small algorithmic datasets (modular arithmetic, permutations, group composition). They observe the delayed generalization across them, and study it as a function of dataset size: smaller data means longer optimization before generalization. This is a controlled playground for memorization versus generalization.
- **Nanda, Chan, Lieberum, Smith and Steinhardt, *Progress Measures for Grokking via Mechanistic Interpretability*** (ICLR 2023; arXiv:2301.05217). They fully reverse-engineer a one-layer transformer trained on modular addition. The learned algorithm uses discrete Fourier transforms and trigonometric identities: numbers become rotations on a circle, and addition becomes angle addition. Crucially, the "sudden" jump is not sudden inside: continuous progress measures (restricted loss, excluded loss, the growth of the Fourier circuit) rise smoothly while test loss is flat. They split training into **memorization**, **circuit formation** and **cleanup**.
- **Liu, Kitouni, Nolte, Michaud, Wang and Williams, *Towards Understanding Grokking: An Effective Theory of Representation Learning*** (NeurIPS 2022; arXiv:2205.10343). Four phases across data fraction and weight decay: **comprehension**, **grokking**, **memorization**, **confusion**. Representation learning happens only in a "Goldilocks" zone; too little data or too much regularization prevents it, too much data hides it.
- **Zhu, Fu, Dherin and Muiños, *Omnigrok: Grokking Beyond Algorithmic Data*** (arXiv:2210.01117). The **LU mechanism**: training loss against weight norm looks like an "L" (falling), test loss looks like a "U". Grokking is the gap between where training dynamics sit and where the test minimum is; weight decay pulls the solution toward the U's minimum. They reproduce grokking on MNIST and other non-algorithmic data, which makes it a general training-dynamics phenomenon rather than a quirk of modular arithmetic.
- **Varma, Shah, Kenton, Kramár and Kumar, *Explaining Grokking Through Circuit Efficiency*** (arXiv:2309.02390). A task admits a generalizing circuit and a memorizing one. The generalizing circuit is slower to learn but more **efficient**: it produces larger logits per unit of parameter norm. The memorizing circuit's efficiency worsens as data grows, which predicts a critical dataset size where the generalizing solution wins.
- **Thilak, Dragon, Ocko, Power, Schlam and others, *The Slingshot Mechanism*** (arXiv:2206.04817). Adaptive optimizers (Adam) produce periodic loss spikes; grokking correlates with these slingshots. This ties grokking to optimizer dynamics, not only to data.
- **Grokking as the transition from lazy to rich training dynamics** (arXiv:2310.06110). In a two-layer polynomial regression setting grokking appears with no regularization, and the transition matches moving from kernel-like (lazy) to feature-learning (rich) dynamics. That connects this section to the NTK section below.

### Practically

- Do not stop at train loss zero. Watch test loss and test accuracy for a long time, especially on small datasets.
- Weight decay, data size and optimizer choice move the grokking point. They do not create the phenomenon.
- The jump is discontinuous in the metric, not necessarily in the mechanism; inside the network, progress is continuous.

## 5. The loss landscape

### The claim

Training finds a minimum, but not all minima are equal. Sharp minima sit in narrow pits: a small weight change makes the loss explode. Flat minima sit in wide valleys: the same change barely moves the loss. Classical intuition says flat minima generalize better, because a solution that is robust to perturbation is more likely to survive a distribution shift.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two loss curves. On the left a sharp narrow pit: the same small weight perturbation gives a large loss increase. On the right a wide shallow valley: the same perturbation gives almost no loss change.">
<defs><marker id="t201sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="20" y1="220" x2="225" y2="220"/>
<line class="gr" x1="255" y1="220" x2="460" y2="220"/>
<text class="h" x="120" y="28" text-anchor="middle">Sharp minimum</text>
<text class="h" x="355" y="28" text-anchor="middle">Flat minimum</text>
<path class="lw" d="M30,60 C70,70 95,195 120,212 C145,195 170,70 215,60"/>
<path class="lo" d="M265,60 C305,100 325,195 355,205 C385,195 405,100 445,60"/>
<line class="ln dash" x1="108" y1="165" x2="108" y2="220"/>
<line class="ln dash" x1="132" y1="165" x2="132" y2="220"/>
<line class="ln dash" x1="343" y1="165" x2="343" y2="220"/>
<line class="ln dash" x1="367" y1="165" x2="367" y2="220"/>
<line class="ln" x1="108" y1="240" x2="132" y2="240" marker-start="url(#t201sa)" marker-end="url(#t201sa)"/>
<line class="ln" x1="343" y1="240" x2="367" y2="240" marker-start="url(#t201sa)" marker-end="url(#t201sa)"/>
<text class="s m" x="120" y="258" text-anchor="middle">same δ</text>
<text class="s m" x="355" y="258" text-anchor="middle">same δ</text>
<text class="s wa" x="120" y="282" text-anchor="middle">loss jumps</text>
<text class="s ok" x="355" y="282" text-anchor="middle">loss barely moves</text>
</svg>
<figcaption>Same perturbation, different loss change. But flatness is only meaningful after fixing how the network is parameterized (see Dinh et al.).</figcaption>
</figure>

### Deep reads

- **Li, Xu, Taylor, Studer and Goldstein, *Visualizing the Loss Landscape of Neural Nets*** (NeurIPS 2018; arXiv:1712.09913). Random 2D slices of the loss, with **filter normalization** so that rescaling a layer does not fake curvature. Findings: ResNets with skip connections have smooth, almost convex-looking landscapes; networks without skip connections are chaotic; deeper is worse; wider is smoother. Batch size, learning rate and optimizer change the sharpness of the minimum found.
- **Keskar, Nocedal, Tang, Mudigere, Nair and Smelyanskiy, *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima*** (ICLR 2017; arXiv:1609.04836). Large-batch training converges to **sharp** minimizers with worse test accuracy; small-batch SGD, thanks to gradient noise, finds flatter ones. They measure sharpness as the worst loss in a small box around the solution. This links batch size, noise and generalization in one picture.
- **Dinh, Pascanu, Bengio and Bengio, *Sharp Minima Can Generalize For Deep Nets*** (ICML 2017; arXiv:1703.04933). Sharpness is **not invariant to reparameterization**: rescale one layer's weights up and the next layer's down, and the same function becomes arbitrarily sharp or flat. So "flat minima generalize" is not a statement about the function unless you fix the parameterization and normalization.
- **Jiang, Neyshabur, Mobahi, Krishnan and Bengio, *Fantastic Generalization Measures and Where to Find Them*** (ICLR 2020; arXiv:1912.02178). They train over 10,000 CNNs while varying hyperparameters and test more than 40 complexity measures. Sharpness-based (PAC-Bayes) measures are among the best, but no measure is reliably predictive across all the settings. A sober result: the simple story "flatness explains generalization" does not survive a large-scale test.
- **Dauphin, Pascanu, Gulcehre, Cho, Ganguli and Bengio, *Identifying and Attacking the Saddle Point Problem*** (NeurIPS 2014; arXiv:1406.2572). In high dimensions, local minima are rare; **saddle points** dominate. The difficulty of optimization is escaping saddles, not finding the global minimum.
- **Garipov, Izmailov, Podoprikhin, Vetrov and Wilson, *Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs*** (NeurIPS 2018; arXiv:1802.10026). Different optima are connected by simple curves along which accuracy stays high. This is **mode connectivity**, and it explains why averaging weights (SWA, FGE) works.
- **Li, Farkhoor, Liu and Yosinski, *Measuring the Intrinsic Dimension of Objective Landscapes*** (ICLR 2018; arXiv:1804.08838). Train inside a random subspace of increasing dimension. Networks that have millions of parameters can be trained in a subspace of a few hundred dimensions with little loss, so the *intrinsic* dimension is orders of magnitude smaller than the parameter count.
- **Neyshabur, Bhojanapalli, McAllester and Srebro, *Exploring Generalization in Deep Learning*** (NeurIPS 2017; arXiv:1706.08947). Norm-based control, sharpness and robustness; the importance of scale normalization; the connection between sharpness and PAC-Bayes.

### Practically

- Sharpness-aware minimization (SAM) and weight averaging (SWA) explicitly prefer flat regions and give small but real accuracy gains.
- Do not treat flatness as a number you can compare across architectures without fixing normalization.
- The intrinsic-dimension result is the reassuring one: you rarely need to move in all directions at once.

## 6. Neural Tangent Kernel (NTK)

### The claim

In the infinite-width limit, a network trained by gradient descent behaves exactly like kernel regression with a fixed kernel, the **neural tangent kernel**. Jacot, Gabriel and Hongler, *Neural Tangent Kernel: Convergence and Generalization in Neural Networks* (NeurIPS 2018; arXiv:1806.07572).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two panels. Left, lazy training: the loss curve is a line and the point only slides along the tangent at the initialization, so the function keeps its shape. Right, rich training: the point moves far along the curve and the function changes shape.">
<line class="gr" x1="30" y1="230" x2="220" y2="230"/>
<line class="gr" x1="30" y1="40" x2="30" y2="230"/>
<line class="gr" x1="260" y1="230" x2="450" y2="230"/>
<line class="gr" x1="260" y1="40" x2="260" y2="230"/>
<path class="la" d="M40,200 C90,100 150,90 210,150"/>
<line class="ln" x1="55" y1="170" x2="175" y2="80"/>
<circle class="fa" cx="115" cy="125" r="4"/>
<path class="ln dash" x1="115" y1="125" x2="165" y2="90" marker-end="url(#t201na)"/>
<path class="la" d="M270,200 C320,100 380,90 440,150"/>
<circle class="fa" cx="345" cy="120" r="4"/>
<path class="la" d="M345,120 C375,105 390,105 425,140" marker-end="url(#t201na)"/>
<text class="h" x="125" y="26" text-anchor="middle">Lazy (NTK)</text>
<text class="h" x="355" y="26" text-anchor="middle">Rich</text>
<text class="s m" x="125" y="258" text-anchor="middle">width → ∞: slide on the tangent at θ₀</text>
<text class="s m" x="355" y="258" text-anchor="middle">finite width: features move, f changes shape</text>
<text class="s m" x="125" y="274" text-anchor="middle">kernel stays constant</text>
<text class="s m" x="355" y="274" text-anchor="middle">kernel evolves with training</text>
<defs><marker id="t201na" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Infinite width linearizes the model around initialization; the kernel never changes. Finite width leaves the tangent and learns features.</figcaption>
</figure>

### Deep reads

- **Jacot et al. 2018 (arXiv:1806.07572).** For a fully connected network with a Lipschitz nonlinearity, as width goes to infinity the NTK converges to a deterministic limiting kernel and **stays constant during training**. The network function follows kernel gradient descent for a convex functional cost. Training in function space is then convex even though training in parameter space is not.
- **Lee, Xiao, Schoenholz, Bahri, Novak, Sohl-Dickstein and Pennington, *Wide Neural Networks of Any Depth Evolve as Linear Models Under Gradient Descent*** (NeurIPS 2019; arXiv:1902.06720). In the infinite-width limit the network is exactly the first-order Taylor expansion around its initialization, and its test predictions are the Gaussian-process posterior with the NTK as covariance. This holds for any depth.
- **Chizat, Oyallon and Bach, *On Lazy Training in Differentiable Programming*** (NeurIPS 2019; arXiv:1812.07956). "Lazy" behavior is not specific to neural nets: it is a consequence of a scaling choice that makes the model effectively linear around init. Any differentiable model can be pushed into the lazy regime by scaling its output. The criterion is that the change in the model's output is small compared with its linear term. This is why "NTK" is really a *regime*, not a property of architectures.
- **Arora, Du, Hu, Li, Salakhutdinov and Wang, *On Exact Computation with an Infinitely Wide Neural Net*** (NeurIPS 2019; arXiv:1904.11955). They compute the convolutional NTK exactly and show that an infinitely wide CNN is a strong kernel baseline, comparable to a classic CNN on CIFAR-10. A useful sanity check: much of the performance of a deep net can be reproduced by a kernel with the right inductive bias.
- **Grokking as lazy-to-rich transition** (arXiv:2310.06110) ties the two sections: phenomena that the NTK regime cannot explain, such as grokking and feature learning, are exactly where finite width matters.

### What NTK explains and what it does not

Explains: convergence of overparameterized training, why very wide networks are easy to optimize, the link to Gaussian processes and kernels, and the presence of double descent in kernel regression. Does not explain: feature learning, the advantage of depth beyond the kernel, grokking, or why finite networks beat their NTK. The honest summary is that the NTK is the exactly solvable limit, and real networks live outside it.

## 7. Hopfield networks: from 1982 associative memory to 2017 attention

### The claim

A Hopfield network is a fully connected recurrent net with symmetric weights. Store patterns ξ^μ in the weights by a Hebbian outer product, then update neurons asynchronously:

```
w_ij = (1/N) Σ_μ ξ_i^μ ξ_j^μ
s_i ← sign(Σ_j w_ij s_j)
E = -1/2 Σ_ij w_ij s_i s_j
```

Each update lowers E, so the network converges to local minima, and those minima are the stored patterns: content-addressable memory. Hopfield, *Neural networks and physical systems with emergent collective computational abilities* (PNAS 79(8):2554–2558, 1982).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Stored patterns form a matrix X. A query vector goes into a softmax over X transpose times the query, producing weights over the three patterns, and the weighted sum of X gives the retrieved pattern. The same formula is transformer attention.">
<defs><marker id="t201ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s h" x="20" y="22">stored patterns X (3 × 4)</text>
<rect class="fa" x="20" y="34" width="20" height="20"/><rect class="bx" x="40" y="34" width="20" height="20"/><rect class="fa" x="60" y="34" width="20" height="20"/><rect class="fa" x="80" y="34" width="20" height="20"/>
<rect class="bx" x="20" y="54" width="20" height="20"/><rect class="fa" x="40" y="54" width="20" height="20"/><rect class="bx" x="60" y="54" width="20" height="20"/><rect class="fa" x="80" y="54" width="20" height="20"/>
<rect class="fa" x="20" y="74" width="20" height="20"/><rect class="fa" x="40" y="74" width="20" height="20"/><rect class="bx" x="60" y="74" width="20" height="20"/><rect class="bx" x="80" y="74" width="20" height="20"/>
<text class="s h" x="20" y="150">query ξ</text>
<rect class="fa" x="20" y="162" width="20" height="20"/><rect class="bx" x="40" y="162" width="20" height="20"/><rect class="bx" x="60" y="162" width="20" height="20"/><rect class="fa" x="80" y="162" width="20" height="20"/>
<rect class="bxa" x="150" y="110" width="170" height="46" rx="5"/>
<text class="s" x="235" y="130" text-anchor="middle">softmax(β Xᵀ ξ)</text>
<text class="s m" x="235" y="146" text-anchor="middle">one update, no iteration</text>
<path class="ln" d="M100,60 C125,60 130,110 150,122" marker-end="url(#t201ha)"/>
<path class="ln" d="M100,172 C125,172 130,145 150,140" marker-end="url(#t201ha)"/>
<text class="s" x="235" y="190" text-anchor="middle">weights over patterns: 0.2 0.5 0.3</text>
<rect class="bx" x="150" y="210" width="170" height="46" rx="5"/>
<text class="s" x="235" y="230" text-anchor="middle">ξ_new = X · weights</text>
<text class="s m" x="235" y="246" text-anchor="middle">weighted average of stored patterns</text>
<path class="ln" d="M320,233 H365" marker-end="url(#t201ha)"/>
<text class="s h" x="365" y="278">retrieved</text>
<rect class="fa" x="365" y="288" width="20" height="20"/><rect class="bx" x="385" y="288" width="20" height="20"/><rect class="fa" x="405" y="288" width="20" height="20"/><rect class="fa" x="425" y="288" width="20" height="20"/>
<rect class="bxo" x="330" y="110" width="130" height="60" rx="5"/>
<text class="s" x="395" y="132" text-anchor="middle">same formula as</text>
<text class="s" x="395" y="148" text-anchor="middle">attention:</text>
<text class="s mono" x="395" y="164" text-anchor="middle">softmax(QKᵀ/√d)V</text>
<path class="ln dash" d="M320,150 H330" marker-end="url(#t201ha)"/>
</svg>
<figcaption>The Hopfield update is a softmax over pattern similarities followed by a weighted sum of patterns, which is exactly the shape of scaled dot-product attention.</figcaption>
</figure>

### Deep reads

- **Hopfield 1982 (PNAS 79(8):2554–2558).** The energy function, the convergence proof for asynchronous updates, and the idea that memory is a dynamical attractor. The paper is the bridge from spin glasses to neural computation.
- **Amit, Gutfreund and Sompolinsky, *Storing Infinite Numbers of Patterns in a Spin-Glass Model of Neural Networks*** (Physical Review Letters 55:1530, 1985). With p = αN stored patterns, retrieval survives up to α_c ≳ 0.14 (the usual quoted value is 0.138), with retrieval states stable at low temperature and ground states below α ≈ 0.05. Above that, the network is a spin glass: many spurious metastable states, poor retrieval. This is the clean capacity limit of the classical model.
- **Krotov and Hopfield, *Dense Associative Memory for Pattern Recognition*** (NeurIPS 2016; arXiv:1606.01164). Replace the quadratic interaction with a sharper polynomial one. Capacity grows with the interaction degree instead of staying linear in N. The memory becomes "dense": many patterns per neuron.
- **Demircigil, Heurteau, Perrinet and Senn, *On a Model of Associative Memory with Huge Storage Capacity*** (2017; arXiv:1702.01929). In the limit of the exponential interaction, storage capacity is exponential in the number of neurons while basins stay almost as large as the classical model's.
- **Ramsauer et al., *Hopfield Networks Is All You Need*** (ICLR 2021; arXiv:2008.02217). Continuous states, energy

```
E(ξ) = -logsumexp(β Xᵀ ξ) + 1/2 ξᵀξ + const
ξ_new = X softmax(β Xᵀ ξ)
```

  This has **exponential capacity in the dimension of the associative space**, retrieval in **one** update, and exponentially small retrieval error. The update is the attention mechanism of Transformers, with β = 1/√d. Three kinds of fixed points: a global average of all patterns, metastable averages over subsets, and single-pattern states. Analysing trained transformer heads with this lens: early layers average globally, later layers settle into partial averages. The connection to **Vaswani et al., *Attention Is All You Need*** (2017; arXiv:1706.03762) is direct: scaled dot-product attention is the retrieval rule.

### Why this pairing matters

Hopfield memory was the first well-understood associative memory; attention is the same update with learned keys and values, made differentiable and stacked. The old capacity limit (0.14N) is what the modern continuous version escapes, exponentially.

## 8. Neural Architecture Search (NAS)

### The claim

Instead of hand-designing a network, define a search space and search it. The three dimensions of a NAS method (Elsken, Metzen and Hutter, *Neural Architecture Search: A Survey*, JMLR 2019; arXiv:1808.05377) are the **search space**, the **search strategy**, and the **performance estimation strategy**.

### Deep reads

- **Zoph and Le, *Neural Architecture Search with Reinforcement Learning*** (ICLR 2017; arXiv:1611.01578). An RNN controller emits architectures (layer types, filter sizes, skip connections); it is trained with REINFORCE using validation accuracy as reward. On CIFAR-10 the found model reaches 3.65% test error, better than the hand-designed state of the art at the time and 1.05× faster. This is the paper that made NAS a field, and also the paper that made its compute cost famous.
- **Pham, Guan, Zoph, Le and Dean, *Efficient Neural Architecture Search via Parameter Sharing*** (ICML 2018; arXiv:1802.03268). A controller selects subgraphs of one large computational graph, and all child models share weights. The paper reports 1000× cheaper than standard NAS and 55.8 perplexity on Penn Treebank.
- **Liu, Simonyan and Yang, *DARTS: Differentiable Architecture Search*** (ICLR 2019; arXiv:1806.09055). Relax the discrete choice of operations to a softmax mixture; optimize weights on the training loss and architecture parameters on the validation loss (bilevel). Orders of magnitude faster than RL or evolution, at the cost of a search space restricted to cells.
- **Real, Aggarwal, Huang and Le, *Regularized Evolution for Image Classifier Architecture Search*** (ICML 2019; arXiv:1802.01548). Tournament selection with an age property (younger genotypes preferred) evolves AmoebaNet-A, the first evolved classifier to surpass hand designs at matched size.
- **Ying, Klein, Christiansen, Real, Murphy and Hutter, *NAS-Bench-101*** (ICML 2019; arXiv:1902.09635). 423k unique architectures trained multiple times on CIFAR-10, released as a table. Reproducibility problem solved: you can compare search strategies without spending the compute. **Dong and Yang, *NAS-Bench-201*** (ICLR 2020; arXiv:2001.00326) extends this to a fixed cell space on several datasets with uniform training settings.
- **Cai, Gan, Wang, Zhang and Han, *Once-for-All: Train One Network and Specialize it for Efficient Deployment*** (ICLR 2020; arXiv:1908.09791). Train one supernet with elastic depth, width, kernel size and resolution, then specialize to a deployment constraint without retraining. It decouples training from search, which is the modern way to make NAS affordable.
- **Tan and Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*** (ICML 2019; arXiv:1905.11946). A NAS-found baseline plus compound scaling: depth α^φ, width β^φ, resolution γ^φ with αβ²γ² ≈ 2. EfficientNet-B7 reaches 84.3% top-1. The lesson is that architecture and scaling are one design problem.

### The gotchas

- **Cost**: early NAS ran thousands of GPU-days per architecture. Weight sharing cut this by orders of magnitude but introduced ranking bias: subnetworks trained together are not independent models.
- **Search-space bias**: NAS finds what the space allows. Cell-based spaces dominate because they are cheap, not because cells are the right abstraction.
- **Reproducibility**: benchmarks (NAS-Bench) exist because the original papers' numbers were not comparable.

## 9. What ties them together

1. **Capacity is not generalization.** Zhang et al., *Understanding Deep Learning Requires Rethinking Generalization* (ICLR 2017; arXiv:1611.03530): state-of-the-art CNNs fit random labels and random pixels perfectly, and regularization does not stop them, only slows them. Any explanation based purely on the hypothesis class is therefore incomplete.
2. **What matters is the solution the optimizer finds.** Implicit bias of SGD, architecture and initialization explains a lot of the gap (Neyshabur et al. 2017; Wilson et al., *The Marginal Value of Adaptive Gradient Methods*, NeurIPS 2017; arXiv:1705.08292).
3. **The curve has more than one basin.** Double descent, benign overfitting and mode connectivity all say the same thing: the classical picture is a slice through a richer geometry.
4. **Train loss lies.** Grokking is the extreme case: the model is perfect on train and useless on test for a long time, then becomes useful.
5. **Memorization is not the enemy.** It is one solution among several. The question is which one wins, when, and why.

## Sources

Primary papers read for this note (arXiv IDs unless a journal is given):

- Belkin, Hsu, Ma, Mandal. Reconciling modern machine-learning practice and the classical bias-variance trade-off. PNAS 116(32):15849–15854, 2019. https://arxiv.org/abs/1812.11118
- Nakkiran, Kaplun, Bansal, Yang, Barak, Sutskever. Deep Double Descent. ICLR 2020. https://arxiv.org/abs/1912.02292
- Hastie, Montanari, Rosset, Tibshirani. Surprises in High-Dimensional Ridgeless Least Squares Interpolation. https://arxiv.org/abs/1903.08560
- d'Ascoli et al. Triple Descent and the Two Kinds of Overfitting. https://arxiv.org/abs/2006.03509
- Adlam, Pennington. Understanding Double Descent Requires a Fine-Grained Bias-Variance Decomposition. https://arxiv.org/abs/2011.03321
- Zhang, Bengio, Hardt, Recht, Vinyals. Understanding Deep Learning Requires Rethinking Generalization. ICLR 2017. https://arxiv.org/abs/1611.03530
- Frankle, Carbin. The Lottery Ticket Hypothesis. ICLR 2019. https://arxiv.org/abs/1803.03635
- Frankle, Dziugaite, Roy, Carbin. Linear Mode Connectivity and the Lottery Ticket Hypothesis. ICML 2020. https://arxiv.org/abs/1912.05671
- Zhou, Lan, Liu, Wang. Deconstructing Lottery Tickets. NeurIPS 2019. https://arxiv.org/abs/1905.01067
- Ramanujan, Wortsman, Kembhavi, Farhadi, Rastegari. What's Hidden in a Randomly Weighted Neural Network? CVPR 2020. https://arxiv.org/abs/1911.13299
- Liu, Sun, Zhou, Huang, Darrell. Rethinking the Value of Network Pruning. ICLR 2019. https://arxiv.org/abs/1810.05270
- Frankle et al. Pruning Neural Networks at Initialization: Why are We Missing the Mark? https://arxiv.org/abs/2009.08576
- Power, Burda, Edwards, Misra, Babuschkin, Misra. Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets. https://arxiv.org/abs/2201.02177
- Nanda, Chan, Lieberum, Smith, Steinhardt. Progress Measures for Grokking via Mechanistic Interpretability. ICLR 2023. https://arxiv.org/abs/2301.05217
- Liu, Kitouni, Nolte, Michaud, Wang, Williams. Towards Understanding Grokking. NeurIPS 2022. https://arxiv.org/abs/2205.10343
- Zhu, Fu, Dherin, Muiños. Omnigrok: Grokking Beyond Algorithmic Data. https://arxiv.org/abs/2210.01117
- Varma, Shah, Kenton, Kramár, Kumar. Explaining Grokking Through Circuit Efficiency. https://arxiv.org/abs/2309.02390
- Thilak et al. The Slingshot Mechanism. https://arxiv.org/abs/2206.04817
- Grokking as the Transition from Lazy to Rich Training Dynamics. https://arxiv.org/abs/2310.06110
- Li, Xu, Taylor, Studer, Goldstein. Visualizing the Loss Landscape of Neural Nets. NeurIPS 2018. https://arxiv.org/abs/1712.09913
- Keskar, Nocedal, Tang, Mudigere, Nair, Smelyanskiy. On Large-Batch Training for Deep Learning. ICLR 2017. https://arxiv.org/abs/1609.04836
- Dinh, Pascanu, Bengio, Bengio. Sharp Minima Can Generalize For Deep Nets. ICML 2017. https://arxiv.org/abs/1703.04933
- Jiang, Neyshabur, Mobahi, Krishnan, Bengio. Fantastic Generalization Measures and Where to Find Them. ICLR 2020. https://arxiv.org/abs/1912.02178
- Dauphin, Pascanu, Gulcehre, Cho, Ganguli, Bengio. Identifying and Attacking the Saddle Point Problem. NeurIPS 2014. https://arxiv.org/abs/1406.2572
- Garipov, Izmailov, Podoprikhin, Vetrov, Wilson. Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs. NeurIPS 2018. https://arxiv.org/abs/1802.10026
- Li, Farkhoor, Liu, Yosinski. Measuring the Intrinsic Dimension of Objective Landscapes. ICLR 2018. https://arxiv.org/abs/1804.08838
- Neyshabur, Bhojanapalli, McAllester, Srebro. Exploring Generalization in Deep Learning. NeurIPS 2017. https://arxiv.org/abs/1706.08947
- Jacot, Gabriel, Hongler. Neural Tangent Kernel. NeurIPS 2018. https://arxiv.org/abs/1806.07572
- Lee et al. Wide Neural Networks of Any Depth Evolve as Linear Models Under Gradient Descent. NeurIPS 2019. https://arxiv.org/abs/1902.06720
- Chizat, Oyallon, Bach. On Lazy Training in Differentiable Programming. NeurIPS 2019. https://arxiv.org/abs/1812.07956
- Arora, Du, Hu, Li, Salakhutdinov, Wang. On Exact Computation with an Infinitely Wide Neural Net. NeurIPS 2019. https://arxiv.org/abs/1904.11955
- Hopfield. Neural networks and physical systems with emergent collective computational abilities. PNAS 79(8):2554–2558, 1982. https://doi.org/10.1073/pnas.79.8.2554
- Amit, Gutfreund, Sompolinsky. Storing Infinite Numbers of Patterns in a Spin-Glass Model of Neural Networks. PRL 55:1530, 1985. https://doi.org/10.1103/PhysRevLett.55.1530
- Krotov, Hopfield. Dense Associative Memory for Pattern Recognition. NeurIPS 2016. https://arxiv.org/abs/1606.01164
- Demircigil, Heurteau, Perrinet, Senn. On a Model of Associative Memory with Huge Storage Capacity. https://arxiv.org/abs/1702.01929
- Ramsauer et al. Hopfield Networks Is All You Need. ICLR 2021. https://arxiv.org/abs/2008.02217
- Vaswani et al. Attention Is All You Need. NeurIPS 2017. https://arxiv.org/abs/1706.03762
- Zoph, Le. Neural Architecture Search with Reinforcement Learning. ICLR 2017. https://arxiv.org/abs/1611.01578
- Pham, Guan, Zoph, Le, Dean. Efficient Neural Architecture Search via Parameter Sharing. ICML 2018. https://arxiv.org/abs/1802.03268
- Liu, Simonyan, Yang. DARTS: Differentiable Architecture Search. ICLR 2019. https://arxiv.org/abs/1806.09055
- Real, Aggarwal, Huang, Le. Regularized Evolution for Image Classifier Architecture Search. ICML 2019. https://arxiv.org/abs/1802.01548
- Elsken, Metzen, Hutter. Neural Architecture Search: A Survey. JMLR 2019. https://arxiv.org/abs/1808.05377
- Ying et al. NAS-Bench-101. ICML 2019. https://arxiv.org/abs/1902.09635
- Dong, Yang. NAS-Bench-201. ICLR 2020. https://arxiv.org/abs/2001.00326
- Cai, Gan, Wang, Zhang, Han. Once-for-All. ICLR 2020. https://arxiv.org/abs/1908.09791
- Tan, Le. EfficientNet. ICML 2019. https://arxiv.org/abs/1905.11946
- Wilson, Roelofs, Stern, Srebro, Recht. The Marginal Value of Adaptive Gradient Methods. NeurIPS 2017. https://arxiv.org/abs/1705.08292
