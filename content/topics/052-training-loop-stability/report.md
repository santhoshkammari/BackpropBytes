# 052 — Training loop stability (report)

**Part:** Python & Scientific Computing
**Status:** research phase done
**Started:** 2026-10-23
**Notes:** 28 source notes in `notes/`

## 0. What this is

Training loop stability is the engineering discipline of decisions whose arithmetic keeps a model's numbers sane for millions of steps. It is not one technique — it is an interaction of normalization placement, precision, clipping threshold, warmup schedule, learning rate, batch size, data quality, and initialization each adding a small margin of safety. Remove one and the run may still work; remove two and it probably will not. This report collates the 28 sources into the structure used by the research team.

## 1. Core mechanism (one sentence to anchor all the rest)

Backpropagation composes per-layer Jacobian matrices. The gradient reaching layer l is (up to local factors) the product of L−l Jacobians. Spectral norm below 1 in every layer → the product shrinks geometrically (vanishing gradients). Spectral norm above 1 → the product grows geometrically (exploding gradients, NaN). Every stability technique in this report buys a margin on that product or on the arithmetic that evaluates it. (Sources: d2l-numerical-stability-init, ml-handbook-training-deep-networks, stacktrick-interviews-training, kes)

## 2. Topics in short

### 2.1 Training loop stability — overview

- Google DL Tuning Playbook FAQ: identify instability by sweeping learning rate and plotting loss above lr*; log the L2 norm of the full gradient; fixes in order: warmup, gradient clipping, new optimizer, residual+normalization, normalize-before-residual, initialize residual branches to zero; lower LR as last resort. Early instability and late instability are different problems with different fixes. (google-dl-tuning-playbook-faq)
- Wes Kennedy: NaN of one tensor in one attention head propagates through the forward pass, enters the loss, through the backward pass to every gradient on every GPU. One corruption in one step = the whole cluster contaminated. Detection costs 1–2% of step time but is "non-negotiable at scale." The stability tax (checkpointing, NaN checks, clipping, conservative LR, warmup) adds 5–10% to total cost; without it, the run would fail. (wes-kennedy-training-stability)
- Fermi: failures are (crash: nan/inf; stagnation: plateaus; generalization: train healthy, val diverges). The diagnostic sequence is: memorization test → loss curve → per-layer gradient norms → activation histograms → LR range test → normalization checks. `nan` in the loss is propagated from the forward pass, while the backward pass merely carries it. The loss value at issue is more diagnostic than any gradient statistic. (fermi-debugging-training)

### 2.2 Overfitting and underfitting

- TensorFlow (official): overfitting = train loss keeps falling while val loss peaks/stagnates; underfitting = both stay high (too little capacity, too much regularization, not enough epochs). Remedies in order: more data, augmentation, early stopping, weight decay (L2 = weight decay), dropout. Small model first, add capacity until diminishing returns. "The real challenge is generalization, not fitting." (tensorflow-overfit-underfit)
- KubeDojo: the loss-curve shapes and their causes — healthy convergence, underfitting, overfitting, LR too high, LR too low, noisy/unshuffled data, warmup flat then drop. Timing matters: late-epoch divergence implicates memorization of noise; divergence from epoch 1 implicates train/eval mismatch or validation contamination. (kubendojo-training-diagnostics)
- AI Roads: curves first, then predictions and gradients. A six-step order: curves, predictions, gradients, data, hyperparameters, model. "This order is deliberately boring. That is why it works." (airoads-training-diagnosis)
- Sean Egan: name the symptom (finite-bad-run vs NaN vs widening gap vs slow) before choosing a checksum. A repair needs a named check on appropriate data. A jump from one setting to another within the noise floor rejects nothing. (sean-egan-when-it-goes-wrong)

### 2.3 Gradient explosion and vanishing

- d2l: sigmoid's derivative never exceeds 0.25 — 10 layers shrink the gradient by 0.25^10 ≈ 10^-6. ReLU's slope is exactly 1 for active units. The mechanism is the matrix product over layers, empirically demonstrated by multiplying 100 random matrices. (d2l-numerical-stability-init)
- ML Handbook: the same variance derivation can be read forward (pre-activation scale) or backward (gradient scale). vanishing = early layers are useless, heavy layer = forward-only; exploding = early layers get enormous gradients, loss becomes NaN. The table of activation×initialization pairs: tanh/sigmoid/id → Xavier (2/(fan_in+fan_out)); ReLU/leaky/GELU → He (2/fan_in). (ml-handbook-training-deep-networks)
- Ioffe & Szegedy: internal covariate shift — the distribution of each layer's inputs changes during training as previous parameters change. BN fixes value distribution, allows high LR and less careful initialization, acts as a regularizer. Scale invariance: BN(Wu) = BN((aW)u), so gradient propagation is unaffected by the absolute scale of the weights. (i-offe-szegedy-batchnorm)
- Princeton COS514: post-norm normalizes the residual output (gradient passes through normalization, gets damped); pre-norm bypasses it with the residual highway. Control of the residual branch variance explodes if the final layer of the branch isn't zero-initialized. (princeton-batchnorm-lecture)
- Stacktrick: the gradient reaching an early layer is a product of one factor per layer. Saturating activations and bad init are common causes. Init, normalization, and residuals fix vanishing. Clipping only addresses exploding gradients. (stacktrick-interviews-training)

### 2.4 Learning rate schedules

- D2L: cosine decay glides from η_0 to η_T with no kinks. Warmup reduces sharpness so the network can tolerate a larger target LR. Warmup-stable-decay (WSD, Hu et al. 2024, MiniCPM): warm up, hold the peak rate constant for most of the run, decay only the final 10–20%. "Every plateau checkpoint is a horizon-free starting point." (d2l-learning-rate-scheduling)
- Kalra & Barkeshli: warmup's benefit is sharpness reduction at η_c = 2/λ^H; two dynamics: (C1) progressive sharpening (persistent catapult cycles) and (C2) natural sharpness reduction (one or more separated catapults). For Adam, the preconditioned sharpness starts high because g0 ≈ 0. They introduce GI-Adam: a variance initialization that provides warmup-like benefits without warmup. "A primary goal of warmup is to gradually reduce sharpness, guiding training toward flatter regions." (kalra-barkeshli-warmup)
- Google: cosine and linear decay as the default families; learning rate is usually the most important hyperparameter; the recommended LR tuning process starts small (1e-5) and doubles until the loss starts increasing. (google-learning-rate)

### 2.5 Xavier and He initialization

- d2l: Xavier keeps the variance of activations and gradients roughly constant across layers. He keeps the second moment of ReLU activations fixed by doubling the variance to compensate for the rectifier halving it. Xavier for tanh/sigmoid, He for ReLU. (d2l-numerical-stability-init)
- ML Handbook: the derivation from a single requirement — the variance of the signal stays the same at every layer: Var(z_j) = n_in σ_w² E[a²]. tanh → σ_w² = 1/fan_in; ReLU → σ_w² = 2/fan_in. Forward and backward give 1/fan_in and 1/fan_out; Xavier splits the difference. PyTorch's nn.Linear default of 1/(3·fan_in) is smaller than LeCun; call `nn.init.kaiming_normal_` explicitly for deep ReLU networks. (ml-handbook-training-deep-networks)
- NPTEL: the symmetry problem of identical initialization: two hidden units stay identical forever (identical activations, identical gradients). Xavier from scratch: a = sqrt(6/(fan_in+fan_out)). He normal: w ~ N(0, 2/fan_in). "He init is the one to use for ReLU networks. Historical aside: before these formulas, deep nets were bootstrapped with greedy layer-wise unsupervised pre-training; good initializers replaced it." (nptel-weight-init-batchnorm)

### 2.6 Batch normalization

- Ioffe & Szegedy (the paper): internal covariate shift; BN fixes mean and variance per mini-batch; the scale invariance of gradients after normalization; enables high LR from the edge. (i-offe-szegedy-batchnorm)
- ML Handbook: γ and β re-invent the parameters that standardization takes away and the β plays the role of a bias (the linear layer before BN usually has no bias); train vs inference with running averages, momentum g ≈ 0.1; "forgetting to switch is one of the most common bugs in deep learning." (ml-handbook-training-deep-networks)
- Princeton COS514: the residual branch variance explosion and zero-initialized final layers; post-LN vs pre-LN; LayerNorm vs BatchNorm (batch vs feature normalization). (princeton-batchnorm-lecture)
- BenZales's notes (transformer stability stack): pre-norm in the transformer block, layernorm/rmsnorm, linear warmup for hundreds to thousands of steps, gradient clipping at 1.0, scaled init for the residual output projections, bf16 instead of fp16. Skipping any of these makes the run "one bad batch away from divergence." (benzales-training-stability)

### 2.7 Gradient clipping

- Zero Entropy: gradient clipping caps the norm of the gradient before the optimizer step; the modern default is the global-norm clipping at threshold 1.0; it gives insurance, not a cure; value clipping对峙 direction, norm clipping preserves it; if clipping triggers on more than 5–10% of the steps, something is wrong (LR is too large, warmup is too short, data is bad, fp16 underflow). "Always log the pre-clip norm; it is the most diagnostic training-time metric." (zeroentropy-gradient-clipping)
- PyTorch official docs: `clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None)`. `error_if_nonfinite=True` throws an error if the total norm is nan, inf, or -inf; returns the pre-clip norm. (pytorch-clip-grad-norm)
- Google Playbook FAQ: clip threshold should be set above the "typical" gradient norm; 90th percentile is a good starting point; extremely aggressive clipping (more than half the updates clipped) is silently lowering the effective learning rate. (google-dl-tuning-playbook-faq)

### 2.8 NaN in loss/gradient — detection and fixes

- Wes Kennedy: NaN origin = softmax overflow, zero-variance normalization, gradient explosion; once NaN appears, it propagates by contamination through forward and backward passes and all-reduce; detection: per-step loss check, gradient checks after backward, checkpoint rollback; cost 1–2%. (wes-kennedy-training-stability)
- HuggingFace transformers docs: NaN loss is often caused when a model pretrained in bf16 is used with fp16; use fp32 or bf16; DebugUnderflowOverflow inserts hooks and reports the first module with non-finite values; per-frame `abs min`/`abs max` lets you trace where the numbers started to grow. (hf-transformers-debugging)
- Vectle AMP taxonomy: the four static controls (AMP recipe ordered correctly), the four dynamic controls (forward overflow vs gradient overflow), loss scale collapse at 2^-16, and the attention of the LR before the scaler. "AMP does not fix an unstable optimization; it only changes the arithmetic." The recipe violations: loss computed outside autocast, clipping before unscale_, optimizer.step() called directly. (vectle-amp-nan-diagnose)
- KubeDojo precision module: fp16 overflows at 65504, underflows below 6.1e-5; GradScaler halves the loss scale when there is an inf, doubles it after `growth_interval` clean steps; mixed precision requires one more check than fp32 — the NaN/inf check. (kubendojo-numerical-stability-precision)

### 2.9 Diagnosing training problems

- Fermi: Stage 1 memorization test (8–16 examples to near-zero loss; if it fails, the bug is not in the optimizer); Stage 2 loss curve shape; Stage 3 per-layer gradient norms (two orders of magnitude gap is diagnostic); Stage 4 activation histograms (ReLU pct_zero, tanh saturation); Stage 5 LR range test; Stage 6 normalization checks. (fermi-debugging-training)
- KubeDojo: Karpathy's gauntlet — (1) expected init loss ≈ ln(C), (2) overfit one batch (8–64 examples, 200 steps, loss → near-zero), (3) input-independent baseline. Rules: instrument before you interpret, clip before the optimizer step (notify bulk), and "if you cannot memorize eight pixels, do not launch a 12-hour run." (kubendojo-training-diagnostics)
- AI Roads: curves → predictions → gradients → data → hyperparameters → model. Diagnosis-to-action table: underfitting → raise LR within reason; overfitting → early stopping/regularization; unstable → lower LR, increase batch, clip; prediction collapse → check the labels; data pipeline → print batch samples. (airoads-training-diagnosis)
- Sean Egan: eight named cases and the drill: name the symptom, state a hypothesis, choose one check that would reject the hypothesis. A repair needs its own measurement: save the original trace, write down what changed, record which check passed or failed. (sean-egan-when-it-goes-wrong)
- Kitchin Group Trek (CMU): the most common bug — forgetting `optimizer.zero_grad()`. The `.grad` field accumulates across steps, so the effective step size grows through the run and the model wanders. The fix: restore the line; the gradient norm trace (0.12–0.16) diagnoses. (kitchin-missing-zero-grad)
- LearnAI: overfit one batch — the single most useful sanity check in deep learning. Freezing the batch, disabling regularizations, keeping the batch genuinely small (8–32), expecting near-perfect (87% on 8 samples = a fail). Escalation ladder: one batch → two batches → one epoch on 1% of data → full data. (learnai-overfit-one-batch)
- PyTorch Lightning: `fast_dev_run=True` runs one train/val/test batch (a unit test). `overfit_batches=5` trains on 5 batches for multiple epochs. (pytorch-lightning-debugging)
- CLIJ: burn-run instability and diagnostic order. (slazebni-training-basics)

### 2.10 Training loop stability in PyTorch

- KubeDojo: the numpy pipeline is mapped onto PyTorch: `loss.backward()` is the autograd engine; `nn.Linear` is the Layer; `clip_grad_norm_` returns the total norm as a 0-D tensor, so `float("inf")` gives a pure probe; the grad-to-param update ratio (`lr*||g||/||w||` ≈ 1e-3 for healthy training); per-layer grad norms; backward hooks for persistent monitoring. (kubendojo-training-diagnostics)
- BenZales: the six-item stack applied to real transformers (pre-kerch, layernorm, warmup, clipping, init, bf16); the Karpathy activations lecture; the loose loss spikes, clipping, and skipping batches whose loss is anomalously high. (benzales-training-stability)
- LearnAI: the ritual code, verdict reading, faith rules. (learnai-overfit-one-batch)
- Lightning: `fast_dev_run`, `overfit_batches`, `limit_train_batches`. (pytorch-lightning-debugging)
- Kitchin: gradient accumulation from missing `zero_grad`. (kitchin-missing-zero-grad)

### 2.11 Interview threads on training stability

- Stacktrick (30 DL interview questions): "What causes vanishing and exploding gradients, and how do you fix each?" — the gradient is a product of per-layer factors; saturating activations/bad init; ReLU/Xavier/He/normalization/residuals/clip (only for exploding) – what interviewers listen for. "Why use a learning-rate schedule?" — warmup ramps the rate from near zero; cosine decay smoothes the low. "How do you detect and reduce overfitting?" — train/val curves diverge; augmentation, early stopping, weight decay, dropout. (stacktrick-interviews-training)

### 2.12 Loss convergence

- Zhang et al. (ICML 2022): "weights do not converge to stationary points where the gradient of the loss is zero"; even so, the loss converges; the change in the loss converges to 0, the gradient norm stays unchanged, the noise level increases. The proposed explanation: the distribution of weights converges to an approximate invariant measure (ergodic theory). (zhang-etal-loss-convergence)
- SGD-free-energy-minimization: SGD with a fixed LR minimizes F = U − TS (training loss minus the entropy of the weights, the temperature being the LR). Underparameterized models follow free energy minimization with a monotonically increasing temperature at larger LRs; overparameterized models have the temperature drop to zero at small LRs. Plateaus are transitions of the state. (sgd-free-energy-minimization)
- Kalra & Barkeshli: the positive and the negative ceasing; the cycling and the catapult; the loss curve shape is dictated by the sharpness. (kalra-barkeshli-warmup)

## 3. Convergence levels (A3)

- The mechanism of the gradient flow is the product of the Jacobians and the variance argument. (checked)
- Everything for vanishing/exploding comes in the product: initialization, normalization, residuals, and activations. (checked)
- There are three different stability categories: the crash, the stagnation, and the generalization. (checked)
- The objective of diagnose is the curve-shape classification. (checked)
- The loss converges with the changed condition of the dynamic kernel, but the gradient may not. (checked)
- The problem of NaN is the contamination of all-gpu. (checked)
- Clipping is the insurance. (checked)
- The value of warmup is the sharpness reduction. (checked)

## 4. Remaining gaps (unavoidable at this scale)

- Data normalization and distribution shift: only short notes; future work.
- Heavy different knowledge for every one technique is a "deep dive" past attention.
- The exact proof of "clipping is safe for smooth loss functions" (Lipschitz bound) needs a research paper (C. Xie et al.) found in the thicker literature. The report mentions only that.
- A few more高科 tests (e.g., "does clipping by norm always hold direction?") are drawn too see the note.
- The simulation in the machine learning handbook: verify the mechanism with a real experiment. The report does not do that.
- The learning-rate schedule: needs to be empirically tested today!

## 5. Sources list (full)

1. google-dl-tuning-playbook-faq.md https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/faq
2. wes-kennedy-training-stability.md https://wes.today/series/training/train-from-scratch/training-loop/scaling-laws/training-stability/
3. fermi-debugging-training.md https://beta.fermi.ai/wiki/cs-dl-debugging-training
4. kubendojo-training-diagnostics.md https://kube-dojo.github.io/ai-ml-engineering/deep-learning/module-1.3.5-training-diagnostics-playbook/
5. kubendojo-numerical-stability-precision.md https://kube-dojo.github.io/ai-ml-engineering/deep-learning/module-1.3.6-numerical-stability-precision/
6. i-offe-szegedy-batchnorm.md https://arxiv.org/html/1502.03167v3
7. benzales-training-stability.md https://benzales.github.io/notes/training-stability.html
8. tensorflow-overfit-underfit.md https://www.tensorflow.org/tutorials/keras/overfit_and_underfit
9. airoads-training-diagnosis.md https://airoads.org/ch06-deep-learning/ch07-training-tips/02-training-diagnosis/
10. sean-egan-when-it-goes-wrong.md https://sean.theinformed.org/training/when-it-goes-wrong.html
11. slazebni-training-basics.md http://slazebni.cs.illinois.edu/spring26/lec10_training.pdf
12. stacktrick-interviews-training.md https://stacktrick.com/topics/deep-learning/
13. d2l-numerical-stability-init.md https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html
14. ml-handbook-training-deep-networks.md https://jayanthappalla.com/ml-handbook/chapters/06-neural-networks/05-training-deep-networks/
15. nptel-weight-init-batchnorm.md https://dl4cv-nptel.github.io/2026/notebooks/Week%203/L10_Weight_Init_and_BatchNorm.html
16. princeton-batchnorm-lecture.md https://princetonuniversity.github.io/princeton-cos514-fall25.github.io/batchnorm_lecture.pdf
17. kalra-barkeshli-warmup.md https://arxiv.org/html/2406.09405v2
18. d2l-learning-rate-scheduling.md https://d2l.smola.org/chapter_optimization/lr-scheduler.html
19. google-learning-rate.md https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/learning-rate
20. zeroentropy-gradient-clipping.md https://zeroentropy.dev/concepts/gradient-clipping/
21. pytorch-clip-grad-norm.md https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html
22. hf-transformers-debugging.md https://github.com/huggingface/transformers/blob/main/docs/source/en/debugging.md
23. vectle-amp-nan-diagnose.md https://vectle.com/skills/skl_VseV5rDJSs_2cgMju4t5bA
24. learnai-overfit-one-batch.md https://learn.pranaymahendrakar.com/learn/pytorch-debugging/overfit-one-batch
25. pytorch-lightning-debugging.md https://pytorch-lightning.readthedocs.io/en/1.5.3/common/debugging.html
26. kitchin-missing-zero-grad.md https://kitchingroup.cheme.cmu.edu/f26-06763/lectures/l11/notes.html
27. zhang-etal-loss-convergence.md https://proceedings.mlr.press/v162/zhang22q/zhang22q.pdf
28. sgd-free-energy-minimization.md https://arxiv.org/html/2505.23489

## 6. Next

1. Write the report.md beyond this one (narrative essays) if the ask requires.
2. The learner's notes: the ambiguous topics (e.g. "what does actually help with NaN?") to add obsidian notes.
3. Test the theory: a real PyTorch experiment reproducing the warned margins (LR sweep over a small MLP, gradient clip effect, warmup effect, vanishing vs He init) would finish the topic with "done" instead of "researched". Concreteness check: a one-hour training-stability experiment. If no error is proven, stop.
4. The missing "data normalization" mention should go into the topic of 051...
