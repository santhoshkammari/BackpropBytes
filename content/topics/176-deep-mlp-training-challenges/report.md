# 176 — Deep MLP training challenges

**Part:** Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The section long read builds an MLP that works on paper: a neuron is a weighted sum plus a nonlinearity, hidden layers bend space, and He/Xavier initialization picks the starting scale. This deep dive asks what breaks when the stack gets deep, and how the field moved from there to modern networks.

The object to keep in view is the backward pass. For `h_l = f(W_l h_{l-1} + b_l)`, the loss gradient is

`g_0 = J_1ᵀ J_2ᵀ … J_Lᵀ g_L`, where `J_l = ∂h_l/∂h_{l-1} = diag(f'(z_l)) W_l`.

The norm of `g_0` is a product of one factor per layer. If the typical factor is below 1, the signal dies with depth; above 1, it explodes. Even when the product is well scaled, the direction can become noise or the optimization can be badly conditioned. The second half of the topic is the fix list that became modern practice.

## Deep reads

### Source 1: Hochreiter 1991; Bengio, Simard & Frasconi 1994; Pascanu, Mikolov & Bengio 2013
**URLs:** http://ml.jku.at/publications/older/3804.pdf · https://ieeexplore.ieee.org/document/279181 · https://arxiv.org/abs/1211.5063
- Hochreiter's 1991 diploma thesis at TU München, "Untersuchungen zu dynamischen neuronalen Netzen", is the first systematic analysis of the vanishing-gradient problem in deep/recurrent nets. Schmidhuber later called it "Hochreiter's fundamental deep learning problem"; LSTM was built to answer it.
- Bengio, Simard & Frasconi (1994, IEEE TNN 5(2):157–166) turn the observation into an argument for recurrent nets: gradient-based learning faces an increasingly difficult problem as the duration of the dependencies to be captured grows. The gradient is a product of Jacobians; if the spectral radius is below 1 it vanishes, above 1 it explodes. They also stress that magnitude is not the only issue: the gradient can be uninformative about the direction to move even when it does not vanish.
- Pascanu, Mikolov & Bengio (2013, "On the difficulty of training recurrent neural networks") analyze the Jacobian product and the cliff-shaped loss surface near exploding regions, and introduce global-norm gradient clipping: if `‖g‖ > t`, replace `g` with `t·g/‖g‖`. Clipping bounds the step without changing its direction.

### Source 2: Glorot & Bengio 2010
**URL:** https://proceedings.mlr.press/v9/glorot10a.html
- The paper that made initialization a first-class issue. They monitor activations and gradients across layers during training and argue training is more difficult when the singular values of the per-layer Jacobian are far from 1.
- Sigmoid is unsuited to deep nets with random init because its mean is 0.5, not 0: the top hidden layer is driven into saturation. Saturated units can escape by themselves, but slowly, which explains the plateaus people see.
- tanh behaves better (zero mean), and softsign better still in their experiments.
- Normalized initialization: `W ~ U[−√(6/(n_in+n_out)), √(6/(n_in+n_out))]`, i.e. `Var(w) = 2/(n_in+n_out)` — the average of the forward requirement (`1/n_in`) and the backward requirement (`1/n_out`), so one factor serves both directions.
- Evidence (Table 1, 5 hidden layers, Shapeset-3×2 test error): sigmoid 82.61%, tanh 27.15%, tanh + normalized init 15.60%, softsign 16.27%, softsign + normalized init 16.06%. The same table shows much smaller gains on MNIST/CIFAR-10/ImageNet: init matters most when the task is hard and the net is deep.

### Source 3: He, Zhang, Ren & Sun 2015
**URL:** https://arxiv.org/abs/1502.01852
- For ReLU, half the units are zero, so `Var[y_l] = ½ n_l Var[w_l] Var[y_{l-1}]`: the correct condition is `½ n_l Var[w_l] = 1`, i.e. `Var[w] = 2/n_l` (fan-in only), std `√(2/n_l)`. Xavier's `2/(n_in+n_out)` is too small when `n_out` is large.
- In the paper's notation the forward signal stays constant if every layer satisfies `n_l Var[w_l] = 1`; the backward signal adds another factor ½ per layer, so a sufficient condition is `½ n_l Var[w_l] = 1` for all layers (Eqn 14). There is no ReLU on the input, but one layer's factor ½ does not change the exponential behavior, so they use the same rule for the first layer.
- Experiment: a 30-layer rectified model converges with He init, while Xavier "completely stalls" with all-diminishing gradients. At 22 layers both converge, with nearly the same accuracy (Xavier 33.90/13.44 vs He 33.82/13.34 top-1/top-5).
- Yet depth still hurt: the 30-layer model reached 38.56/16.59 top-1/top-5, clearly worse than the 14-layer model's 33.82/13.34. The authors blame saturation/degradation with depth, not the init. This is the clue ResNet picks up.
- PReLU-net: 5.71% top-5 single model, 4.94% multi-model, vs human-level 5.1%.

### Source 4: Ioffe & Szegedy 2015 (BatchNorm); Santurkar, Tsipras, Ilyas & Madry 2018
**URLs:** https://arxiv.org/abs/1502.03167 · https://arxiv.org/abs/1805.11604
- BatchNorm normalizes each feature over the mini-batch: `x̂ = (x − μ_B)/√(σ_B² + ε)`, then learns `y = γx̂ + β`. At test time it uses running estimates.
- Why it matters: much higher learning rates, less careful initialization, and a regularizing side effect (sometimes removing the need for dropout). Same accuracy with 14× fewer training steps; ensemble 4.9% top-5 validation error (4.8% test).
- The original explanation: it reduces "internal covariate shift" (the distribution of each layer's inputs changes as earlier layers train).
- The later rebuttal: Santurkar et al. (2018) show the gain is better explained by a smoother optimization landscape (better Lipschitzness of the loss and its gradients) than by reduced covariate shift; BatchNorm helps even when covariate shift is deliberately injected. Practical upshot: normalization is an optimization tool, not just a statistics fix.

### Source 5: He, Zhang, Ren & Sun 2016 (ResNet)
**URL:** https://arxiv.org/abs/1512.03385
- The degradation problem: with more layers, training accuracy saturates and then degrades. It is not overfitting: the deeper net has higher *training* error. A deeper model can always represent the shallower one by making the added layers identity, so the optimizer is failing, not the model class.
- Residual block: instead of fitting `H(x)`, fit `F(x) = H(x) − x` and compute `y = F(x) + x`. If identity is optimal, the weights of `F` can go to zero; pushing a residual to zero is easier than learning identity from scratch.
- The gradient argument: `∂E/∂x_l = ∂E/∂x_L · (1 + ∂/∂x_l Σ_{i=l}^{L−1} F(x_i))`. The additive 1 is a direct identity path for the gradient; a small residual branch cannot kill it.
- The paper is careful: degradation is "unlikely to be caused by vanishing gradients", because the plain nets are trained with BatchNorm and the backward gradients have healthy norms. The problem is optimization/conditioning, not signal magnitude. The vanishing-gradient story and the degradation story are related but not the same.
- Numbers: ImageNet plain-34 28.54/10.02 vs ResNet-34 (option A) 25.03/7.76 top-1/top-5; ResNet-50 22.85/6.71; ResNet-152 single model 4.49% top-5, 6-model ensemble 3.57%, 1st place ILSVRC 2015. On CIFAR-10 the 110-layer plain net's error is above 60% and is not even plotted, while ResNet-110 reaches 6.43%.

<figure class="dg">
<svg viewBox="0 0 420 180" role="img" aria-label="A residual block: x goes through F, the result is added to x, giving y. The identity path from x to the add is the extra route the gradient can take.">
<defs><marker id="p176r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono m" x="120" y="22">identity path</text>
<text class="mono" x="20" y="75">x</text>
<path class="ln" d="M34,70 H68" marker-end="url(#p176r1)"/>
<rect class="bxa" x="72" y="52" width="80" height="36" rx="5"/>
<text class="s mono" x="112" y="75" text-anchor="middle">F(x)</text>
<path class="ln" d="M152,70 H190" marker-end="url(#p176r1)"/>
<circle class="bxa" cx="204" cy="70" r="12"/>
<text class="mono" x="204" y="75" text-anchor="middle">+</text>
<path class="ln" d="M216,70 H250" marker-end="url(#p176r1)"/>
<text class="mono" x="258" y="75">y</text>
<path class="la" d="M42,70 V34 H204 V56" marker-end="url(#p176r1)"/>
<text class="s mono" x="20" y="120">forward:  y = F(x) + x</text>
<text class="s mono" x="20" y="145">backward: ∂E/∂x = ∂E/∂y · (1 + ∂F/∂x)</text>
</svg>
<figcaption>The shortcut adds a “1” to the backward factor, so the gradient keeps a direct route even when the learned branch is small.</figcaption>
</figure>


### Source 6: Balduzzi et al. 2017; Saxe et al. 2013; Pennington et al. 2018; Poole et al. 2016 / Schoenholz et al. 2017
**URLs:** https://proceedings.mlr.press/v70/balduzzi17b.html · https://arxiv.org/abs/1312.6120 · http://proceedings.mlr.press/v84/pennington18a.html · https://arxiv.org/abs/1606.05340 · https://arxiv.org/abs/1611.01232
- Shattered gradients (Balduzzi et al. 2017): in plain feedforward nets the correlation between gradients decays exponentially with depth, so gradients resemble white noise; skip connections make the decay sublinear. Initialization fixes the *scale* of the gradient but not its *structure*.
- Dynamical isometry (Saxe et al. 2013; Pennington et al. 2018): the right goal is not just unit variance but the whole singular-value spectrum of the input-output Jacobian concentrated near 1. Pennington et al. derive how the spectrum depends on nonlinearity, weight/bias distributions and depth, and find universal limiting spectra still concentrated around 1 as depth goes to infinity. Tight concentration speeds learning by orders of magnitude.
- Mean-field signal propagation (Poole et al. 2016; Schoenholz et al. 2017): treat a random deep net as a dynamical system on the correlation between two inputs. It has an order-to-chaos transition; at the critical point (the "edge of chaos") the correlation length diverges and information survives very deep stacks. Away from it, depth is exponentially destructive. Depth needs critical initialization to be trainable at all.

### Source 7: Dauphin et al. 2014; dying ReLU
**URLs:** https://papers.nips.cc/paper_files/paper/2014/file/04192426585542c54b96ba14445be996-Paper.pdf · https://arxiv.org/abs/1812.05981
- Saddle points, not local minima, are the main obstacle in high dimensions: their number grows exponentially with dimension, and SGD noise helps escape them. Gradient descent can crawl near a saddle where the Hessian has mixed signs; Dauphin et al. propose a saddle-free Newton step.
- Dying ReLU: for a ReLU unit, `f'(z) = 0` when `z < 0`. If a unit's pre-activation is negative for every input, it gets zero gradient forever and stops learning. Large learning rates or a big negative bias push units into that state. Fixes: smaller learning rates, better init, or leaky/PReLU/GELU-style activations.

### Source 8: The empirical stack that took over
**URLs:** https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf · https://jmlr.org/papers/v15/srivastava14a.html · https://arxiv.org/abs/1412.6980 · https://arxiv.org/abs/1706.03762 · https://arxiv.org/abs/1607.06450 · https://arxiv.org/abs/1910.07467 · https://arxiv.org/abs/2002.04745 · https://arxiv.org/abs/1901.09321 · https://arxiv.org/abs/1511.06422
- AlexNet (2012): ReLU reached a 25% CIFAR-10 training error about six times faster than tanh; dropout in the fully connected layers; two GTX 580 GPUs; 60M parameters; 15.3% top-5 test error (7-model ensemble) vs 26.2% for the runner-up. The moment the deep stack became practical.
- Dropout (Srivastava et al. 2014): randomly zero units with probability 0.5 during training, scale at test time; it prevents co-adaptation and approximates an ensemble of subnetworks.
- Adam (Kingma & Ba 2015): a per-parameter step size from running first and second moments, with bias correction: `m_t = β₁m_{t−1} + (1−β₁)g_t`, `v_t = β₂v_{t−1} + (1−β₂)g_t²`, `θ ← θ − lr·m̂_t/(√v̂_t + ε)`. Defaults `lr=1e-3, β₁=0.9, β₂=0.999, ε=1e-8`. It made deep nets much less sensitive to gradient scale.
- Warmup (Vaswani et al. 2017): `lr = d_model^{−0.5} · min(step^{−0.5}, step · warmup^{−1.5})`. Early on, second-moment estimates are noisy and gradients can be huge; a few thousand warmup steps avoid blowing up the weights.
- Normalization moved inward: LayerNorm (Ba, Kiros & Hinton 2016) normalizes across features for each example, so it is batch-size independent and identical at train and test time. RMSNorm (Zhang & Sennrich 2019) drops mean subtraction and bias, normalizing by the root mean square. Pre-LN (Xiong et al. 2020) puts the norm inside the residual branch (`x + f(norm(x))`) instead of after the add; the gradient norm at init then does not shrink with depth, so deep transformers train without warmup, while Post-LN needs it.
- Initialization without normalization: LSUV (Mishkin & Matas 2016) starts from orthonormal weights and rescales each layer's output to unit variance using a forward pass on a batch. Fixup (Zhang, Dauphin & Ma 2019) trains ResNets without normalization by scaling down residual branches, zero-initializing their last layer, and a bias scheme, matching BatchNorm accuracy.
- Refinements: cosine decay, label smoothing, mixup, data augmentation (He et al. 2019, "Bag of Tricks").

## The pattern

Every failure here is a statement about the spectrum of the per-layer Jacobian, and every fix pushes that spectrum toward 1:

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two columns: what breaks on the left, what fixes it on the right. Saturating activation is fixed by ReLU or GELU; wrong weight scale by Xavier or He init; shifting layer inputs by BatchNorm or LayerNorm; a long backward path by residual connections; huge or noisy steps by clipping, warmup or Adam; overfitting at capacity by dropout or augmentation.">
<defs><marker id="p176f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">what breaks</text>
<text class="h" x="280" y="24">what fixes it</text>
<rect class="bxw" x="20" y="40" width="200" height="26" rx="4"/>
<text class="s mono" x="30" y="58">saturating activation</text>
<rect class="bxo" x="280" y="40" width="190" height="26" rx="4"/>
<text class="s mono" x="290" y="58">ReLU / GELU</text>
<path class="ln" d="M220,53 H272" marker-end="url(#p176f1)"/>
<rect class="bxw" x="20" y="76" width="200" height="26" rx="4"/>
<text class="s mono" x="30" y="94">wrong weight scale</text>
<rect class="bxo" x="280" y="76" width="190" height="26" rx="4"/>
<text class="s mono" x="290" y="94">Xavier / He init</text>
<path class="ln" d="M220,89 H272" marker-end="url(#p176f1)"/>
<rect class="bxw" x="20" y="112" width="200" height="26" rx="4"/>
<text class="s mono" x="30" y="130">shifting layer inputs</text>
<rect class="bxo" x="280" y="112" width="190" height="26" rx="4"/>
<text class="s mono" x="290" y="130">BatchNorm / LayerNorm</text>
<path class="ln" d="M220,125 H272" marker-end="url(#p176f1)"/>
<rect class="bxw" x="20" y="148" width="200" height="26" rx="4"/>
<text class="s mono" x="30" y="166">long backward path</text>
<rect class="bxo" x="280" y="148" width="190" height="26" rx="4"/>
<text class="s mono" x="290" y="166">residual connections</text>
<path class="ln" d="M220,161 H272" marker-end="url(#p176f1)"/>
<rect class="bxw" x="20" y="184" width="200" height="26" rx="4"/>
<text class="s mono" x="30" y="202">huge or noisy steps</text>
<rect class="bxo" x="280" y="184" width="190" height="26" rx="4"/>
<text class="s mono" x="290" y="202">clipping / warmup / Adam</text>
<path class="ln" d="M220,197 H272" marker-end="url(#p176f1)"/>
<rect class="bxw" x="20" y="220" width="200" height="26" rx="4"/>
<text class="s mono" x="30" y="238">overfitting at capacity</text>
<rect class="bxo" x="280" y="220" width="190" height="26" rx="4"/>
<text class="s mono" x="290" y="238">dropout / augmentation</text>
<path class="ln" d="M220,233 H272" marker-end="url(#p176f1)"/>
</svg>
<figcaption>Each failure mode has a matching fix, and most fixes act on the same quantity: the scale of the per-layer Jacobian.</figcaption>
</figure>

- **Scale the weights.** Xavier (`2/(fan_in+fan_out)`) for symmetric activations, He (`2/fan_in`) for ReLU. Keeps forward and backward variance constant with depth.
- **Change the activation.** sigmoid → tanh → ReLU/GELU. A derivative that is 0.25 at best and near 0 in the tails is the worst factor to multiply 50 times; ReLU's derivative is exactly 0 or 1 and does not saturate on the positive side.
- **Normalize.** BatchNorm/LayerNorm/RMSNorm divide by the current standard deviation, so a layer cannot drift into saturation no matter what the previous one did. A per-layer servo on the scale.
- **Add identity paths.** Residuals make the Jacobian `I + ∂F`, so its eigenvalues cannot all be pushed to zero; the gradient has a direct route home regardless of the residual branch.
- **Optimize carefully.** Adam rescales per parameter, clipping caps the global norm, warmup avoids huge early steps. These handle an ill-conditioned landscape or a too-big step, not the signal scale itself.
- **Regularize.** Dropout, augmentation and label smoothing trade a little training fit for generalization once the net is deep enough to overfit.

The chronology is the story: 1991–1994 diagnose the product; 2010 fix the init; 2012 ReLU + dropout + GPU make it work; 2015 He init, BatchNorm and ResNet make depth the default; 2015–2020 adaptive optimizers, LayerNorm/Pre-LN and warmup make transformers train; 2017–2019 the theory (shattering, isometry, edge of chaos) explains why the fixes work. The MLP never went away: the feed-forward block inside every transformer is still two linear layers and a nonlinearity, and every lesson here applies to it unchanged.

## What is still missing

- Exact spectral theory for trained (non-random) weights; mean-field results are at initialization.
- Why ResNet's degradation appears even with BatchNorm and healthy gradient norms; the conditioning explanation is still partly open.
- BatchNorm's train/test discrepancy and small-batch behavior (→ GroupNorm, LayerNorm).
- The optimizer/schedule zoo (Lion, Adafactor, μP) and how much of the trick stack is redundant.
- Depth vs width at a fixed parameter budget; the empirical answer keeps changing.

## Next targets

- Reproduce the 0.25^L curve and the He vs Xavier 30-layer experiment in a tiny PyTorch script.
- Read the μP (Tensor Programs) line: why the optimal learning rate depends on width.
- Follow the residual stream into transformers: Pre-LN, RMSNorm, and why warmup disappeared there.

---

<!-- Continue appending research findings as we go -->
