# 125 — Loss & gradient-based optimization

**Part:** 04 Classical Machine Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

This is the engine room of ML. A model is a function f(x; θ), a loss L turns its errors into one number per example, and training means finding θ that makes the average loss small. The Part 03 prerequisite (Derivatives, Gradients & Optimization) gives the calculus: the derivative is the slope in one variable, the gradient ∇L(θ) stacks one partial derivative per parameter and points uphill, and backpropagation computes it for the whole network in one backward pass. This topic is the ML-side view of the same object: which loss to use, what the search looks like, and the four knobs that decide whether it works — learning rate, batch size, update rule, momentum.

The loss is the definition of "wrong". For regression, mean squared error L = (1/n) Σ (ŷ − y)² punishes large errors quadratically; for classification, cross-entropy L = −log p_y punishes the probability given to the correct class. Both are averages over examples, and that average structure is exactly what makes mini-batches possible: the gradient of an average is the average of gradients. Backpropagation is not gradient descent; it only computes the gradient. The optimizer is a separate algorithm that decides what to do with it.

The landscape is foggy: at a point θ we can evaluate L and ∇L but we cannot see the whole surface. Convexity would make local information enough; neural nets are not convex, and in high dimensions most critical points are saddle points, not local minima (Dauphin et al.). The practical algorithm is therefore a noisy local walk, and the design questions are: how far to step, how noisy a gradient to use, and how much memory of past steps to keep.

The learning rate α is the one number that decides between crawling, converging and diverging. On a quadratic, the error in each eigen-direction multiplies by (1 − αλ) per step, so convergence needs 0 < αλ < 2 in every direction. An ill-conditioned problem (κ = λmax/λmin large) forces a small α for stability, and then progress along the flat direction crawls. That single tension is why momentum, adaptive rates and schedules exist.

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="Three runs on L of w equals w squared, starting at w = 5. With step size 0.01 the values crawl: 5, 4.90, 4.80, 4.71. With 0.3 they settle fast: 5, 2.00, 0.80, 0.32, 0.13. With 1.1 they overshoot and grow: 5, -6.00, 7.20, -8.64.">
<defs><marker id="d125a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One landscape, three step sizes</text>
<text class="s m" x="20" y="42">L(w) = w², start w = 5, update w ← w − α·2w</text>
<text class="s mono" x="20" y="76">α = 0.01</text>
<rect class="bx" x="100" y="56" width="54" height="30"/><text class="mono" x="127" y="76" text-anchor="middle">5</text>
<path class="ln" d="M154,71 H170" marker-end="url(#d125a)"/>
<rect class="bx" x="172" y="56" width="54" height="30"/><text class="mono" x="199" y="76" text-anchor="middle">4.90</text>
<path class="ln" d="M226,71 H242" marker-end="url(#d125a)"/>
<rect class="bx" x="244" y="56" width="54" height="30"/><text class="mono" x="271" y="76" text-anchor="middle">4.80</text>
<path class="ln" d="M298,71 H314" marker-end="url(#d125a)"/>
<rect class="bx" x="316" y="56" width="54" height="30"/><text class="mono" x="343" y="76" text-anchor="middle">4.71</text>
<text class="s m" x="100" y="102">too small: closes 2% of the gap per step</text>
<text class="s mono" x="20" y="146">α = 0.30</text>
<rect class="bx" x="100" y="126" width="54" height="30"/><text class="mono" x="127" y="146" text-anchor="middle">5</text>
<path class="ln" d="M154,141 H170" marker-end="url(#d125a)"/>
<rect class="bx" x="172" y="126" width="54" height="30"/><text class="mono" x="199" y="146" text-anchor="middle">2.00</text>
<path class="ln" d="M226,141 H242" marker-end="url(#d125a)"/>
<rect class="bx" x="244" y="126" width="54" height="30"/><text class="mono" x="271" y="146" text-anchor="middle">0.80</text>
<path class="ln" d="M298,141 H314" marker-end="url(#d125a)"/>
<rect class="bx" x="316" y="126" width="54" height="30"/><text class="mono" x="343" y="146" text-anchor="middle">0.32</text>
<path class="ln" d="M370,141 H386" marker-end="url(#d125a)"/>
<rect class="bx" x="388" y="126" width="54" height="30"/><text class="mono" x="415" y="146" text-anchor="middle">0.13</text>
<text class="s m" x="100" y="172">about right: closes 60% of the gap per step</text>
<text class="s mono" x="20" y="216">α = 1.10</text>
<rect class="bx" x="100" y="196" width="54" height="30"/><text class="mono" x="127" y="216" text-anchor="middle">5</text>
<path class="ln" d="M154,211 H170" marker-end="url(#d125a)"/>
<rect class="bxw" x="172" y="196" width="54" height="30"/><text class="mono wa" x="199" y="216" text-anchor="middle">-6.00</text>
<path class="lw" d="M226,211 H242" marker-end="url(#d125a)"/>
<rect class="bxw" x="244" y="196" width="54" height="30"/><text class="mono wa" x="271" y="216" text-anchor="middle">7.20</text>
<path class="lw" d="M298,211 H314" marker-end="url(#d125a)"/>
<rect class="bxw" x="316" y="196" width="54" height="30"/><text class="mono wa" x="343" y="216" text-anchor="middle">-8.64</text>
<text class="s m" x="100" y="242">too big: the error flips sign and grows 1.2× per step</text>
<text class="s m" x="20" y="272">converges iff 0 &lt; αλ &lt; 2; here λ = 2, so 0 &lt; α &lt; 1</text>
<text class="s m" x="20" y="292">the steepest direction caps α; the flattest one makes it slow</text>
</svg>
<figcaption>The same start and the same quadratic, three step sizes: too small crawls, about right settles, too large overshoots and diverges.</figcaption>
</figure>

The batch size decides how much data one gradient uses: B = N is exact and slow per step, B = 1 is cheap and noisy, and the mini-batch in between is what everyone uses. The estimate is unbiased and its variance is σ²/B, so 4× the batch halves the noise. Compute grows linearly while noise falls as 1/√B, which is the whole large-batch tradeoff. With N examples, a batch of B gives N/B steps per epoch.

The update rule is where the variants live. Plain gradient descent is θ ← θ − α∇L. Momentum remembers a velocity v ← βv + g, θ ← θ − αv: a heavy ball that averages gradients over about 1/(1 − β) steps (β = 0.9 is roughly the last 10), cancels the back-and-forth across a narrow valley, and accumulates speed along the valley floor. Adam and AdamW add per-parameter scaling on top of the same two ideas (later in the tree: 07 Deep Learning › Optimizers).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Contours of a long narrow valley. Plain gradient descent zigzags across the valley, bouncing up and down while creeping right. Momentum follows a smooth path along the floor. The formula is v = beta v + g and w = w minus alpha v; beta 0.9 averages the last ten gradients.">
<defs><marker id="d125b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Momentum: the heavy ball</text>
<ellipse class="gr" cx="260" cy="150" rx="160" ry="60"/>
<ellipse class="gr" cx="260" cy="150" rx="105" ry="40"/>
<ellipse class="gr" cx="260" cy="150" rx="50" ry="19"/>
<circle class="fo" cx="260" cy="150" r="4"/>
<path class="lw" d="M102,150 L118,174 L132,126 L148,176 L164,124 L180,172 L196,130 L204,163"/>
<path class="lo" d="M102,150 C130,142 160,152 190,150 C215,149 230,150 246,150" marker-end="url(#d125b)"/>
<circle class="fo" cx="190" cy="150" r="5"/>
<text class="s wa" x="150" y="206" text-anchor="middle">plain GD: bounces</text>
<text class="s ok" x="180" y="112" text-anchor="middle">momentum: glides</text>
<text class="s mono" x="20" y="236">v ← βv + g;  w ← w − αv</text>
<text class="s m" x="20" y="256">β = 0.9 averages the last ~10 gradients</text>
</svg>
<figcaption>Same steps, same valley: across it the steps alternate sign and cancel in the average, along it they agree and add up, so momentum glides where plain GD bounces.</figcaption>
</figure>

## Deep reads

### Source 1: Goodfellow, Bengio & Courville — Deep Learning, ch. 8 "Optimization for Training Deep Models"
**URL:** https://www.deeplearningbook.org/contents/optimization.html
**Author:** Ian Goodfellow, Yoshua Bengio, Aaron Courville (MIT Press, 2016)
- "This chapter focuses on one particular case of optimization: finding the parameters θ of a neural network that significantly reduce a cost function J(θ), which typically includes a performance measure evaluated on the entire training set as well as additional regularization terms."
- "Typically, the cost function can be written as an average over the training set, such as J(θ) = E(x,y)∼p̂data L(f(x; θ), y)."
- "Most of the properties of the objective function J used by most of our optimization algorithms are also expectations over the training set."
- "Computing this expectation exactly is very expensive because it requires evaluating the model on every example in the entire dataset. In practice, we can compute these expectations by randomly sampling a small number of examples from the dataset, then taking the average over only those examples."
- "The denominator of √n shows that there are less than linear returns to using more examples to estimate the gradient. Compare two hypothetical estimates of the gradient, one based on 100 examples and another based on 10,000 examples. The latter requires 100 times more computation than the former but reduces the standard error of the mean only by a factor of 10."
- "Most optimization algorithms converge much faster (in terms of total computation, not in terms of number of updates) if they are allowed to rapidly compute approximate estimates of the gradient rather than slowly computing the exact gradient."
- "Larger batches provide a more accurate estimate of the gradient, but with less than linear returns."
- "Small batches can offer a regularizing effect (Wilson and Martinez, 2003), perhaps due to the noise they add to the learning process. Generalization error is often best for a batch size of 1."
- "It is also crucial that the minibatches be selected randomly." … "Failing to ever shuffle the examples in any way can seriously reduce the effectiveness of the algorithm."

Note: this is the canonical treatment of why mini-batches exist at all. The estimate's error falls as 1/√B while its cost rises as B, so past some size more data per step stops paying; the same chapter also gives the practical reasons for a floor on batch size (multicore underuse, memory, GPU-friendly power-of-two shapes).

### Source 2: Stanford CS231n notes — "Optimization: Stochastic Gradient Descent"
**URL:** https://cs231n.github.io/optimization-1/
**Author:** Fei-Fei Li, Andrej Karpathy, Justin Johnson
- "In the previous section we introduced two key components in context of the image classification task: a parameterized score function mapping the raw image pixels to class scores (e.g. a linear function), and a loss function that measured the quality of a particular set of parameters based on how well the induced scores agreed with the ground truth labels in the training data."

Note: the notes then define the gradient as the vector of partial derivatives and present the descent loop w ← w − step_size · ∇w. They compute the gradient two ways: numerically (finite differences, slow and approximate, but a good correctness check) and analytically (exact, fast). That split is the reason automatic differentiation exists: backprop gives the analytic gradient at numerical-check speed of implementation, and the numerical gradient survives as the unit test.

### Source 3: Gabriel Goh — "Why Momentum Really Works" (Distill, 2017)
**URL:** https://distill.pub/2017/momentum/
**Author:** Gabriel Goh
- "We often think of Momentum as a means of dampening oscillations and speeding up the iterations, leading to faster convergence. But it has other interesting behavior. It allows a larger range of step-sizes to be used, and creates its own oscillations. What is going on?"
- "Here's a popular story about momentum: gradient descent is a man walking down a hill. He follows the steepest path downwards; his progress is slow, but steady. Momentum is a heavy ball rolling down the same hill."

Note: the article makes this exact with a quadratic. For one eigen-direction with curvature λ, plain GD multiplies the error by (1 − αλ) per step, so it converges iff 0 < αλ < 2. Momentum follows a second-order recurrence, e(t+1) = (1 + β − αλ) e(t) − β e(t−1), converges iff 0 < αλ < 2 + 2β, and at its optimum (α = 4/(√λmin + √λmax)², β = ((√κ − 1)/(√κ + 1))²) converges at rate (√κ − 1)/(√κ + 1), versus (κ − 1)/(κ + 1) for plain GD. For κ = 100 that is 0.980 versus 0.818 per step: 345 steps versus 34 to cut the error 1000×. Momentum turns a linear dependence on the condition number into a square-root one.

### Source 4: Leslie N. Smith — "Cyclical Learning Rates for Training Neural Networks"
**URL:** https://arxiv.org/abs/1506.01186
**Author:** Leslie N. Smith (2015)
- "It is known that the learning rate is the most important hyper-parameter to tune for training deep neural networks."
- "This paper describes a new method for setting the learning rate, named cyclical learning rates, which practically eliminates the need to experimentally find the best values and schedule for the global learning rates."

Note: the paper's practical gift is the LR range test: run a short training while raising the learning rate from tiny to large and watch the loss; the best rates live just before the loss starts to climb. That is the cheapest way to set α on a new problem.

### Source 5: PyTorch docs — `torch.optim.SGD` and `torch.nn.CrossEntropyLoss`
**URL:** https://docs.pytorch.org/docs/2.16/generated/torch.optim.SGD.html · https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html
**Author:** PyTorch
- SGD: "Implements stochastic gradient descent (optionally with momentum)."
- CrossEntropyLoss: "This criterion computes the cross entropy loss between input logits and target." … "The input is expected to contain the unnormalized logits for each class (which do not need to be positive or sum to 1, in general)."

The SGD update as the docs write it (γ = lr, μ = momentum, τ = dampening, λ = weight decay):

```
g_t ← ∇θ f_t(θ_{t−1})
if λ ≠ 0: g_t ← g_t + λ θ_{t−1}
if μ ≠ 0:
    if t > 1: b_t ← μ b_{t−1} + (1 − τ) g_t
    else:     b_t ← g_t
    if nesterov: g_t ← g_t + μ b_t
    else:        g_t ← b_t
θ_t ← θ_{t−1} − γ g_t
```

Note: the buffer b holds gradients, not steps, so the learning rate multiplies at the end. Many texts (Sutskever et al. 2013) write v ← μv + αg, θ ← θ − v, with the step size folded into v. With a constant α the two are the same sequence; when a schedule changes α mid-run, the buffer's units matter. Also note CrossEntropyLoss takes logits, not probabilities: it does log_softmax + negative log-likelihood in one numerically stable op, and its gradient with respect to the logits is just p − y.

### Source 6: Keskar et al. — "On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima"
**URL:** https://arxiv.org/abs/1609.04836
**Author:** Nitish Shirish Keskar, Dheevatsa Mudigere, Jorge Nocedal, Mikhail Smelyanskiy, Ping Tak Peter Tang (ICLR 2017)
- "It has been observed in practice that when using a larger batch there is a degradation in the quality of the model, as measured by its ability to generalize."
- "large-batch methods tend to converge to sharp minimizers of the training and testing functions - and as is well known, sharp minima lead to poorer generalization."
- "In contrast, small-batch methods consistently converge to flat minimizers, and our experiments support a commonly held view that this is due to the inherent noise in the gradient estimation."

Note: the sharp-minima story is the classic argument against huge batches. It is a tendency, not a law; the next three sources are the honest counterweights.

### Source 7: Goyal et al. — "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour"
**URL:** https://arxiv.org/abs/1706.02677
**Author:** Priya Goyal, Piotr Dollár, Ross Girshick, Pieter Noordhuis, Lukasz Wesolowski, Aapo Kyrola, Andrew Tulloch, Yangqing Jia, Kaiming He (2017)
- "we empirically show that on the ImageNet dataset large minibatches cause optimization difficulties, but when these are addressed the trained networks exhibit good generalization."
- "we show no loss of accuracy when training with large minibatch sizes up to 8192 images."
- "we adopt a hyper-parameter-free linear scaling rule for adjusting learning rates as a function of minibatch size and develop a new warmup scheme that overcomes optimization challenges early in training."
- "our Caffe2-based system trains ResNet-50 with a minibatch size of 8192 on 256 GPUs in one hour, while matching small minibatch accuracy."

Note: the linear scaling rule is α ∝ B: if the batch is k times bigger, the gradient estimate is k times less noisy, so take a k times bigger step to keep the same progress per unit of data. It fails at the very start of training (large steps from a random point), which is what warmup fixes.

### Source 8: Shallue et al. — "Measuring the Effects of Data Parallelism on Neural Network Training"
**URL:** https://arxiv.org/abs/1811.03600
**Author:** Christopher J. Shallue, Jaehoon Lee, Joseph Antognini, Jascha Sohl-Dickstein, Roy Frostig, George E. Dahl (JMLR 2019)
- "we aim to experimentally characterize the effects of increasing the batch size on training time, as measured by the number of steps necessary to reach a goal out-of-sample error."
- "we show that disagreements in the literature on how batch size affects model quality can largely be explained by differences in metaparameter tuning and compute budgets at different batch sizes."
- "We find no evidence that larger batch sizes degrade out-of-sample performance."

Note: their curve of steps-to-target versus batch size is flat-ish, then keeps falling, then flattens again: the second flat region is the critical batch size, beyond which a bigger batch buys almost no fewer steps. So the batch-size question splits in two: optimization speed (saturates) and generalization (no evidence of harm, when tuned).

### Source 9: Masters & Luschi — "Revisiting Small Batch Training for Deep Neural Networks"
**URL:** https://arxiv.org/abs/1804.07612
**Author:** Dominic Masters, Carlo Luschi (2018)
- "We adopt a learning rate that corresponds to a constant average weight update per gradient calculation (i.e., per unit cost of computation), and point out that this results in a variance of the weight updates that increases linearly with the mini-batch size m."
- "increasing the mini-batch size progressively reduces the range of learning rates that provide stable convergence and acceptable test performance."
- "The best performance has been consistently obtained for mini-batch sizes between m = 2 and m = 32, which contrasts with recent work advocating the use of mini-batch sizes in the thousands."

Note: at constant cost, bigger batches give less noise per unit of compute, and noise is part of why SGD generalizes. This is the strongest "small is fine" data point.

### Source 10: Dauphin et al. — "Identifying and Attacking the Saddle Point Problem in High-Dimensional Non-Convex Optimization"
**URL:** https://arxiv.org/abs/1406.2572
**Author:** Yann Dauphin, Razvan Pascanu, Caglar Gulcehre, Kyunghyun Cho, Surya Ganguli, Yoshua Bengio (NeurIPS 2014)
- "it is often thought that a main source of difficulty for these local methods to find the global minimum is the proliferation of local minima with much higher error than the global minimum."
- "we argue, based on results from statistical physics, random matrix theory, neural network theory, and empirical evidence, that a deeper and more profound difficulty originates from the proliferation of saddle points, not local minima, especially in high dimensional problems of practical interest."
- "Such saddle points are surrounded by high error plateaus that can dramatically slow down learning, and give the illusory impression of the existence of a local minimum."

Note: at a saddle the gradient is small, so a first-order method slows to a crawl exactly where it needs to escape; some directions curve up, others down. Noise (SGD) and momentum push through, and the paper's saddle-free Newton rescales the Hessian by the absolute value of its eigenvalues so the down-curving directions do not flip the step.

## The single fact

**The gradient is a local slope, not a map.** Every method in this topic is the same loop, θ ← θ − α · (an estimate of ∇L), and the variants differ only in three choices: how many examples the estimate averages (batch), how large α is (learning rate), and how much of the past is folded into the step (momentum). Everything else — Adam, schedules, clipping — is a refinement of one of those three.

## Source list

1. Goodfellow, Bengio, Courville — Deep Learning, ch. 8. https://www.deeplearningbook.org/contents/optimization.html
2. CS231n notes — Optimization: SGD. https://cs231n.github.io/optimization-1/
3. Goh, "Why Momentum Really Works", Distill, 2017. https://distill.pub/2017/momentum/
4. Smith, "Cyclical Learning Rates for Training Neural Networks". https://arxiv.org/abs/1506.01186
5. PyTorch — torch.optim.SGD, torch.nn.CrossEntropyLoss. https://docs.pytorch.org/docs/2.16/generated/torch.optim.SGD.html · https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html
6. Keskar, Mudigere, Nocedal, Smelyanskiy, Tang — "On Large-Batch Training for Deep Learning". https://arxiv.org/abs/1609.04836
7. Goyal et al. — "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour". https://arxiv.org/abs/1706.02677
8. Shallue et al. — "Measuring the Effects of Data Parallelism on Neural Network Training". https://arxiv.org/abs/1811.03600
9. Masters & Luschi — "Revisiting Small Batch Training for Deep Neural Networks". https://arxiv.org/abs/1804.07612
10. Dauphin et al. — "Identifying and Attacking the Saddle Point Problem". https://arxiv.org/abs/1406.2572
11. Prereq: 03 Mathematical Foundations › Decompositions & Calculus (Derivatives, Gradients, Optimizers, Autodiff).
