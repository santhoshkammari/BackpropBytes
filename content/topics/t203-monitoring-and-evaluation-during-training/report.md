# 203 — Monitoring & evaluation during training

**Part:** 05 Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Read primary sources → point the claims → grow the report

## 0. What this is

Two different jobs, often conflated:

- **Monitoring** answers *is the run healthy?* Loss is finite, gradients are sane, activations stay in range, step time is normal.
- **Evaluation** answers *is the model good?* A held-out metric, a task metric, calibration, and the gap between train and validation.

A run can be healthy and bad (it trains cleanly and learns nothing useful), or unhealthy and good (a loss spike, then recovery). Monitoring catches the first kind of failure early; evaluation catches the second. Neither replaces the other.

The reason to instrument anything beyond the loss is latency: the loss is a scalar averaged over a batch and only moves after many steps. Activations and gradients change first. A monitoring signal is an early warning when it moves before the loss does.

## 1. The shape of the problem

Training is a chain: data → forward pass → loss → backward pass → optimizer update → parameters. Each link produces something cheap to observe:

| Level | What you observe | What it catches | Cost |
|---|---|---|---|
| Step scalars | loss, lr, grad norm, clip fraction, loss scale, step time | divergence, clipping, stalls, throughput drops | one number per step |
| Tensor stats | per-layer activation mean/std/saturation, weight norms, per-layer grad norms | vanishing/exploding signal, dead units, bad init | sample a batch, not every tensor |
| Periodic eval | validation loss, task metrics, calibration, fixed sample predictions | overfitting, metric regressions, bad checkpoints | a full pass over held-out data |
| Decision | checkpoint selection, comparison across runs | which run or checkpoint to keep | bookkeeping |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four monitoring levels stacked from most frequent and cheapest at the top to least frequent and most expensive at the bottom: step scalars, sampled tensor statistics, periodic evaluation, and checkpoint decisions.">
<defs><marker id="m203la" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="110" y="20" width="350" height="50" rx="6"/>
<text class="h" x="285" y="41" text-anchor="middle">Step scalars</text>
<text class="s m" x="285" y="59" text-anchor="middle">loss · lr · grad norm · clip fraction</text>
<path class="ln" d="M285,70 V90" marker-end="url(#m203la)"/>
<rect class="bx" x="110" y="92" width="350" height="50" rx="6"/>
<text class="h" x="285" y="113" text-anchor="middle">Tensor statistics (sampled)</text>
<text class="s m" x="285" y="131" text-anchor="middle">activation mean/std/saturation · weight norms</text>
<path class="ln" d="M285,142 V162" marker-end="url(#m203la)"/>
<rect class="bx" x="110" y="164" width="350" height="50" rx="6"/>
<text class="h" x="285" y="185" text-anchor="middle">Periodic evaluation</text>
<text class="s m" x="285" y="203" text-anchor="middle">val loss · task metrics · fixed samples</text>
<path class="ln" d="M285,214 V234" marker-end="url(#m203la)"/>
<rect class="bxo" x="110" y="236" width="350" height="50" rx="6"/>
<text class="h" x="285" y="257" text-anchor="middle">Checkpoint and decide</text>
<text class="s m" x="285" y="275" text-anchor="middle">keep the N best · compare runs</text>
<text class="s m" x="102" y="49" text-anchor="end">every step</text>
<text class="s m" x="102" y="121" text-anchor="end">every N steps</text>
<text class="s m" x="102" y="193" text-anchor="end">every eval</text>
<text class="s m" x="102" y="265" text-anchor="end">at the end</text>
</svg>
<figcaption>The monitoring ladder: the higher a signal sits, the more often it runs and the less it costs; the lower it sits, the more it tells you and the rarer it is.</figcaption>
</figure>

## 2. Training Monitoring: Your Early Warning System

Karpathy's recipe is the classic debugging order, and most of it is monitoring:

- **Become one with the data.** Inspect exactly what goes into the network: tensors, labels, augmentations, and the distribution of inputs. Most "model bugs" are data bugs.
- **Set up a dumb baseline end-to-end**, then verify the loss at initialization. For a softmax classifier over `n` classes with balanced labels, the expected loss is `-log(1/n) = log(n)`; on CIFAR-10 that is 2.302. A loss far from that at step 0 means an initialization or label bug, not a training problem.
- **Overfit one batch.** Take a small subset and drive the loss to near zero. If the model cannot memorize a handful of examples, it will not learn the dataset; the problem is capacity, optimization or a bug, not generalization.
- **Visualize prediction dynamics on a fixed test batch.** Watch how predictions for the same inputs evolve across training. A model that improves the loss but leaves the predictions frozen is suspicious.
- **Add significant digits to the eval.** Evaluate on the whole validation set, not the smoothed training batch loss. Batch losses are noisy and hide small changes; a full eval is the honest signal.

Goodfellow, Bengio and Courville frame the same loop as a diagnosis problem: monitor training error and held-out error, and use their relationship to decide whether to add capacity, add data, change regularization, or fix optimization. The gap between the two curves is the diagnostic: both high is underfitting, train low with test high is overfitting, both falling slowly is an optimization problem.

For NaN specifically, PyTorch's `torch.autograd.set_detect_anomaly(True)` prints the forward traceback of the operation whose backward produced the NaN and raises there. It is a debugging tool only: it slows execution, so turn it on for a failing step, not for a production run.

## 3. Activation Histograms

A histogram per layer shows the full distribution of activations, not just a mean. TensorBoard's stated feature list is exactly this: "Viewing histograms of weights, biases, or other tensors as they change over time." W&B logs the same objects per step: a dictionary of metrics, media or custom objects, kept locally and synced to the server.

What the shape tells you:

- **Location.** A mean drifting away from zero shifts every downstream pre-activation. Glorot and Bengio's original observation is that the logistic sigmoid's nonzero mean pushes the top hidden layer into saturation.
- **Scale.** Standard deviation collapsing toward zero means the signal is vanishing; growing without bound means it is exploding. This is the forward-pass mirror of the gradient problem.
- **Shape.** A bell that becomes bimodal, a heavy tail, or a spike at the activation's lower bound are all structural changes. For ReLU, a spike at zero is a growing population of inactive units (section 9).
- **Bounds.** tanh and sigmoid saturate at ±1; every value at the bound has derivative near zero. For ReLU there is no upper bound, so the interesting statistic is the zero fraction.

Why the scale should stay near 1: variance propagation. He et al. derive that for ReLU, `Var[y_l] = (1/2) n_l Var[w_l] Var[y_{l-1}]`, so `Var[w_l] = 2/n_l` keeps the variance across layers. LSUV takes the empirical route: initialize each layer with orthonormal weights, then run a batch through the net and rescale each layer's output variance to 1. Dynamical isometry states the ideal in the language of the Jacobian: all singular values around 1 layer by layer is the condition for deep trainability.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Three activation histograms. Collapsed has one tall central bar and almost nothing else. Healthy is a smooth bell. Exploded has mass piling up at the far edges with a heavy right tail.">
<line class="gr" x1="25" y1="180" x2="155" y2="180"/>
<line class="gr" x1="175" y1="180" x2="305" y2="180"/>
<line class="gr" x1="325" y1="180" x2="455" y2="180"/>
<rect class="fm" x="36" y="178" width="10" height="2"/>
<rect class="fm" x="50" y="176" width="10" height="4"/>
<rect class="fm" x="64" y="172" width="10" height="8"/>
<rect class="fm" x="78" y="150" width="10" height="30"/>
<rect class="fm" x="92" y="55" width="10" height="125"/>
<rect class="fm" x="106" y="150" width="10" height="30"/>
<rect class="fm" x="120" y="172" width="10" height="8"/>
<rect class="fm" x="134" y="178" width="10" height="2"/>
<rect class="fa" x="186" y="174" width="10" height="6"/>
<rect class="fa" x="200" y="164" width="10" height="16"/>
<rect class="fa" x="214" y="140" width="10" height="40"/>
<rect class="fa" x="228" y="98" width="10" height="82"/>
<rect class="fa" x="242" y="62" width="10" height="118"/>
<rect class="fa" x="256" y="98" width="10" height="82"/>
<rect class="fa" x="270" y="140" width="10" height="40"/>
<rect class="fa" x="284" y="164" width="10" height="16"/>
<rect class="fw" x="336" y="120" width="10" height="60"/>
<rect class="fw" x="350" y="150" width="10" height="30"/>
<rect class="fw" x="364" y="162" width="10" height="18"/>
<rect class="fw" x="378" y="166" width="10" height="14"/>
<rect class="fw" x="392" y="158" width="10" height="22"/>
<rect class="fw" x="406" y="130" width="10" height="50"/>
<rect class="fw" x="420" y="90" width="10" height="90"/>
<rect class="fw" x="434" y="60" width="10" height="120"/>
<text class="s m" x="90" y="200" text-anchor="middle">collapsed</text>
<text class="s m" x="90" y="216" text-anchor="middle">std → 0</text>
<text class="s m" x="240" y="200" text-anchor="middle">healthy</text>
<text class="s m" x="240" y="216" text-anchor="middle">stable across steps</text>
<text class="s m" x="390" y="200" text-anchor="middle">exploded</text>
<text class="s m" x="390" y="216" text-anchor="middle">heavy tails</text>
<text class="s m" x="240" y="32" text-anchor="middle">count per bin</text>
</svg>
<figcaption>Read a histogram as a distribution, not a single number: the failure modes are a spike (dead or collapsed), a stable bell, and mass running off to the edges.</figcaption>
</figure>

## 4. Monitoring Practices

What to log, in rough order of value per byte:

- **Every step:** loss (raw and smoothed), learning rate, global gradient norm before clipping, clip fraction (how often clipping fired), loss scale and skipped steps if using mixed precision, tokens or samples per second.
- **Every N steps:** per-layer activation mean/std/min/max and saturation or zero fraction, per-layer gradient norm, weight norm, update norm.
- **Every eval:** validation loss and every task metric, plus predictions on a fixed sample so you can see them change.
- **Every run:** config, code commit, seed, data version. A metric without these is not reproducible and barely counts as an experiment.

Practical rules:

- Sample tensors; do not reduce every activation of every layer every step. Log scalars continuously, histograms and per-layer detail on a schedule.
- Namespace keys by layer and type (`blocks.3.attn.qkv/act_std`, `blocks.3.mlp/grad_norm`) so plots group and compare.
- Aggregate with percentiles, not only mean and std. One outlier channel can dominate a mean and hide the rest of the distribution.
- Alert on a small number of conditions: non-finite loss, gradient norm above a multiple of its running median, activation saturation above a threshold, validation loss worse for several consecutive evals.
- Keep a dashboard for the live run and a row per experiment in a spreadsheet. The Tuning Playbook's columns are a good minimum: study name, config link, notes, number of trials, best validation performance, and the reproduction command. Its verdict: "Untracked experiments might as well not exist."

Experiment tracking is monitoring across runs, not just within one. The same table that tells you a run is healthy tells you later which of twenty runs was best and how to reproduce it.

## 5. Validation Frequency

The Tuning Playbook's two rules are short and correct:

- **Evaluate at regular step intervals, not regular time intervals.** Time-based evals make curves hard to compare: a preempted or slower run gets fewer points exactly where the curve is steep.
- **Use an evaluation batch at least as large as the training batch.** Evaluation keeps no activations for backward, so per-example memory is lower and a larger batch is cheap.

How often: often enough that the best checkpoint cannot hide between two evals, rare enough that evaluation is not a large fraction of the run. Tie the cadence to the learning-rate schedule: several evaluations per phase (warmup, plateau, decay) give the schedule something to be judged against.

Two more decisions:

- **Keep the N best checkpoints and choose retrospectively.** The best checkpoint is often not the last one, especially when validation performance fluctuates around a value. The Tuning Playbook calls this *retrospective optimal checkpoint selection* and notes that prospective early stopping is usually unnecessary if the budget is fixed.
- **Do not react to one eval.** Validation curves are noisy; a single bad point is not divergence. Look at the trend across several evals, and remember seed-to-seed variance before believing a small improvement.

If you do early-stop, treat it as regularization (it limits how long the model can fit the training set) and restore the best weights, not the last ones. The validation set is for decisions; the test set is touched once, at the end.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A noisy validation loss curve over training steps. Evaluation ticks mark the cadence. The lowest point is at an earlier checkpoint than the end of the run, so the best checkpoint is not the last checkpoint.">
<line class="ln" x1="60" y1="210" x2="460" y2="210"/>
<line class="ln" x1="60" y1="40" x2="60" y2="210"/>
<line class="gr dash" x1="60" y1="62" x2="460" y2="62"/>
<path class="la" d="M90,95 L140,120 L190,82 L240,105 L290,70 L340,92 L390,62 L440,80"/>
<line class="ln" x1="90" y1="210" x2="90" y2="216"/><line class="ln" x1="140" y1="210" x2="140" y2="216"/><line class="ln" x1="190" y1="210" x2="190" y2="216"/><line class="ln" x1="240" y1="210" x2="240" y2="216"/><line class="ln" x1="290" y1="210" x2="290" y2="216"/><line class="ln" x1="340" y1="210" x2="340" y2="216"/><line class="ln" x1="390" y1="210" x2="390" y2="216"/><line class="ln" x1="440" y1="210" x2="440" y2="216"/>
<circle class="fa" cx="390" cy="62" r="5"/>
<circle class="fm" cx="440" cy="80" r="5"/>
<text class="s m" x="38" y="128" text-anchor="middle" transform="rotate(-90 38 128)">validation loss</text>
<text class="s m" x="260" y="232" text-anchor="middle">steps (eval every k steps)</text>
<text class="s ok" x="384" y="50" text-anchor="end">best</text>
<text class="s m" x="448" y="72" text-anchor="start">last</text>
</svg>
<figcaption>Eval ticks set the resolution of the curve. The minimum sits at an earlier point than the end, which is why the N best checkpoints are kept and the choice is made after the run.</figcaption>
</figure>

## 6. Metrics Selection

Start from the application goal, not from the loss. Goodfellow et al. make this the first step of the practical methodology: choose the error metric from what the system is for, because the loss you optimize and the number you care about are rarely the same.

The classic trap is accuracy under imbalance. With a 0.0001% positive rate, a model that always predicts "negative" is 99.9999% accurate and useless. Use precision and recall, their curve, or a composite:

- **Precision** = TP / (TP + FP): of the things flagged, how many were right.
- **Recall** = TP / (TP + FN): of the real positives, how many were found.
- **F1** = harmonic mean of the two, when you need one number.
- **PR curve**: precision against recall over all thresholds. Saito and Rehmsmeier show it is more informative than the ROC curve on imbalanced data, because the ROC's false-positive rate is computed against the enormous negative class and looks good even when the positive class is handled badly.
- **Coverage**: for a fixed precision, how much of the data can the system answer. Useful when the model may abstain.

Probabilities add a second question: are they honest? A network can be accurate and badly calibrated, with confidence far above its accuracy. Guo et al. summarize calibration with the Expected Calibration Error, `ECE = Σ_m (|B_m|/n) |acc(B_m) − conf(B_m)|`, and show that temperature scaling, a single parameter dividing the logits, is surprisingly effective at fixing it. Calibration matters whenever a downstream decision uses the probability, not just the argmax.

Always plot the train and validation versions of the same metric together: the pair diagnoses underfitting (both high), overfitting (train low, val high), and a leak or bug (val below train). Pick one primary metric for model selection and keep the rest as diagnostics. And compute every metric on a fixed, versioned evaluation set: a metric that moves because the test set moved is worse than no metric.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Confusion matrix for 10000 examples with 100 positives: 40 true positives, 60 false negatives, 10 false positives and 9890 true negatives. Accuracy is 99.3 percent, precision 80 percent, recall 40 percent.">
<text class="s m" x="195" y="52" text-anchor="middle">predicted +</text>
<text class="s m" x="295" y="52" text-anchor="middle">predicted −</text>
<text class="s m" x="138" y="100" text-anchor="end">actual +</text>
<text class="s m" x="138" y="160" text-anchor="end">actual −</text>
<rect class="bxo" x="150" y="70" width="90" height="50" rx="4"/>
<text class="l" x="195" y="92" text-anchor="middle">40</text>
<text class="s m" x="195" y="110" text-anchor="middle">TP</text>
<rect class="bx" x="250" y="70" width="90" height="50" rx="4"/>
<text class="l" x="295" y="92" text-anchor="middle">60</text>
<text class="s m" x="295" y="110" text-anchor="middle">FN</text>
<rect class="bxw" x="150" y="130" width="90" height="50" rx="4"/>
<text class="l" x="195" y="152" text-anchor="middle">10</text>
<text class="s m" x="195" y="170" text-anchor="middle">FP</text>
<rect class="bx" x="250" y="130" width="90" height="50" rx="4"/>
<text class="l" x="295" y="152" text-anchor="middle">9890</text>
<text class="s m" x="295" y="170" text-anchor="middle">TN</text>
<text class="s" x="240" y="206" text-anchor="middle">accuracy = 99.3%</text>
<text class="s ac" x="240" y="224" text-anchor="middle">precision = 80% · recall = 40%</text>
</svg>
<figcaption>99.3% accuracy hides that the model finds only 40% of the positives. The confusion matrix, not the accuracy, is the thing to read.</figcaption>
</figure>

## 7. Gradient Norm Monitoring

The global gradient norm is the cheapest scalar that sees the whole backward pass. PyTorch's `clip_grad_norm_` computes "the norm over the norms of the individual gradients of all parameters, as if the norms of the individual gradients were concatenated into a single vector", modifies the gradients in place, and returns the total norm. With `error_if_nonfinite=True` it raises on NaN or Inf instead of silently propagating them.

What to watch:

- **Explosion.** A norm that jumps by orders of magnitude precedes the loss spike. Clipping rescales the gradient to `max_norm` when it exceeds it, which behaves like adapting the learning rate to the gradient magnitude (Pascanu, Mikolov and Bengio introduced this for RNNs). A common threshold heuristic is a multiple of the average norm observed over many updates.
- **Why clipping helps beyond avoiding NaN.** Zhang et al. show that local smoothness varies during training and correlates with the gradient norm; clipping is an adaptive step size that uses that signal. It is a trust region in the direction of the update.
- **Vanishing.** A norm falling steadily toward zero means the signal is disappearing. In Adam-family optimizers there is a second trap: the update is `g / (sqrt(v) + ε)`, so when the gradient RMS approaches ε, updates shrink even though the normalized direction is fine. Wortsman et al. report gradient RMS shrinking toward AdamW's `ε = 1e-8` in large Transformer runs, and lowering ε to `1e-15` improved loss.
- **Per-layer structure.** A global norm hides which layer moved. Log per-layer norms to distinguish uniform growth from one bad block.
- **Placement matters.** Xiong et al. show Post-LN Transformers have much larger expected gradients near the output at initialization, which is exactly what learning-rate warmup is for; Pre-LN keeps the residual path clean and is more stable.
- **Signal versus noise.** McCandlish et al. define the gradient noise scale `B_simple = tr(Σ) / |G|²` (noise covariance over squared full-batch gradient). It estimates the batch size beyond which more parallelism buys little, and it grows as the loss falls: the same batch becomes noisier as the gradients shrink. That is the principled version of "is my batch size big enough".

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two aligned plots over training steps. Top: gradient norm stays low, then spikes above the clipping threshold. Bottom: the loss stays flat through the start of the spike and only rises afterwards.">
<line class="ln" x1="70" y1="130" x2="450" y2="130"/>
<line class="ln" x1="70" y1="30" x2="70" y2="130"/>
<line class="gr dash" x1="70" y1="80" x2="450" y2="80"/>
<text class="s m" x="72" y="74">clip threshold</text>
<path class="lw" d="M80,118 L130,116 L180,120 L230,112 L280,118 L310,95 L330,48 L350,42 L370,88 L400,116 L440,118"/>
<line class="ln dash" x1="330" y1="30" x2="330" y2="270"/>
<text class="s wa" x="336" y="26">norm spikes here</text>
<line class="ln" x1="70" y1="270" x2="450" y2="270"/>
<line class="ln" x1="70" y1="180" x2="70" y2="270"/>
<path class="la" d="M80,258 L130,257 L180,256 L230,255 L280,256 L310,254 L330,255 L350,252 L370,240 L400,200 L440,196"/>
<text class="s wa" x="440" y="242" text-anchor="end">loss follows</text>
<text class="s m" x="42" y="80" text-anchor="middle" transform="rotate(-90 42 80)">grad norm</text>
<text class="s m" x="42" y="225" text-anchor="middle" transform="rotate(-90 42 225)">loss</text>
<text class="s m" x="260" y="292" text-anchor="middle">step</text>
</svg>
<figcaption>The gradient norm is an early-warning channel: it can jump while the loss is still flat, and the loss only moves after the bad update has landed.</figcaption>
</figure>

## 8. Activation Statistics

Histograms are for looking; statistics are for alerting. Log a small vector per layer:

- **mean** and **std** of the activations over a batch;
- **min, max, p1, p99** to see tails without storing the distribution;
- **zero fraction** (ReLU) and **saturation fraction** (fraction at the activation's bound for tanh/sigmoid);
- **weight norm** and **update norm** for the same layer, so you can separate "activations moved because weights moved" from "activations moved because inputs moved".

The pathologies these catch:

- **Saturation.** Glorot and Bengio's point about sigmoid: the mean pushes the top layer to the flat part of the curve, where the derivative is near zero. A saturation fraction near 1 is a layer that cannot learn.
- **Drift.** A layer whose mean wanders while its std stays constant is changing its operating point; the next layer sees a moving input distribution. This is the phenomenon BatchNorm was introduced to fix (Ioffe and Szegedy). LayerNorm fixes it per example instead of per batch (Ba, Kiros and Hinton), which is why it is the default in sequence models where batch statistics are awkward.
- **Train/eval mismatch.** BatchNorm normalizes with batch statistics in training but with running averages at inference. If the running averages are stale or not synchronized across devices, validation looks worse than training for no modeling reason. Bjorck et al. show BatchNorm's real benefit is not only "reducing covariate shift": it makes the optimization landscape smoother and permits larger learning rates, and without it large gradient updates diverge.
- **Outliers.** A few channels with enormous magnitude dominate the variance and can make the rest of the layer effectively dead. Track max/mean, not just std.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Layer index against activation standard deviation on a log scale. Healthy stays flat at 1. Vanishing decays with depth. Exploding grows with depth.">
<line class="gr" x1="60" y1="60" x2="450" y2="60"/>
<line class="gr" x1="60" y1="125" x2="450" y2="125"/>
<line class="gr" x1="60" y1="190" x2="450" y2="190"/>
<line class="ln" x1="60" y1="40" x2="60" y2="210"/>
<line class="ln" x1="60" y1="210" x2="450" y2="210"/>
<text class="s m" x="52" y="64" text-anchor="end">1e3</text>
<text class="s m" x="52" y="129" text-anchor="end">1</text>
<text class="s m" x="52" y="194" text-anchor="end">1e-3</text>
<path class="lo" d="M70,125 L440,125"/>
<path class="la" d="M70,120 L440,188"/>
<path class="lw" d="M70,130 L440,58"/>
<text class="s ok" x="438" y="117" text-anchor="end">healthy</text>
<text class="s ac" x="438" y="202" text-anchor="end">vanishing</text>
<text class="s wa" x="438" y="48" text-anchor="end">exploding</text>
<text class="s m" x="18" y="125" text-anchor="middle" transform="rotate(-90 18 125)">activation std (log)</text>
<text class="s m" x="255" y="226" text-anchor="middle">layer</text>
</svg>
<figcaption>A layerwise profile turns a hundred histograms into three lines. Flat is healthy; a slope means the signal is being multiplied by a factor away from 1 at every layer.</figcaption>
</figure>

## 9. Dead Neurons

A ReLU unit is dead when its pre-activation is negative for every input: output 0, derivative 0, gradient 0, so its weights never change and it stays dead. One dead unit is harmless; a layer that is mostly dead has lost its capacity.

This is not only an initialization accident. Lu et al. prove that with symmetric initialization, a deep ReLU network dies with probability going to 1 as depth grows. Width is the counterweight: in their numerical examples at depth 10, a width-3 network was dead about 60% of the time, width 5 more than 10%, and width 10 under 1%. The practical reading: very deep and narrow ReLU stacks are a bad bet, and the zero fraction should be monitored from step 0.

Detection:

- Per-unit zero fraction over a batch, tracked over steps. A unit at 1.0 forever is dead; a layer at 0.9 is in trouble.
- The ReLU histogram spike at zero, compared across layers and across time.
- Gradient norm per layer: dead units contribute zero, so a layer whose grad norm collapses while others are fine is a suspect.

Fixes, in order of least invasive:

- Better initialization for the activation (He et al. for ReLU, which keeps the forward variance at 1 by construction).
- A leaky activation: Leaky ReLU or PReLU (He et al.) gives a small negative slope, ELU (Clevert, Unterthiner and Hochreiter) saturates smoothly on the negative side instead of clipping to zero. Both keep a gradient for negative pre-activations.
- Lower learning rate, normalization, or a smaller negative bias: a large update can push a whole layer's pre-activations negative in one step, and they never come back.

## 10. Putting it together

A workable order for a new training run:

1. Verify the data and the loss at initialization (expected `log(n_classes)` for balanced softmax).
2. Overfit one batch; only then trust the pipeline on the full set.
3. Log step scalars from the first step: loss, lr, grad norm, clip fraction.
4. Add per-layer activation and gradient statistics at a sampled cadence; look at the histograms once, then alert on the scalars.
5. Evaluate on a fixed held-out set at step intervals with a batch at least as large as training; keep the N best checkpoints.
6. Choose the metric from the application, not the loss; keep accuracy only as a secondary number under imbalance, and check calibration if probabilities are used.
7. Compare runs in one table with config, seed, data version and reproduction command.

The one-sentence version: monitor the tensors so you see the failure before the loss does, and evaluate on held-out data so you know the run was worth saving.

## Source list

1. Karpathy, A. *A Recipe for Training Neural Networks* (2019). https://karpathy.github.io/2019/04/25/recipe/
2. Google Research. *Deep Learning Tuning Playbook*. https://github.com/google-research/tuning_playbook
3. Goodfellow, I., Bengio, Y., Courville, A. *Deep Learning*, ch. 11, Practical Methodology. https://www.deeplearningbook.org/contents/guidelines.html
4. Glorot, X., Bengio, Y. *Understanding the difficulty of training deep feedforward neural networks* (AISTATS 2010). https://proceedings.mlr.press/v9/glorot10a.html
5. He, K., Zhang, X., Ren, S., Sun, J. *Delving Deep into Rectifiers* (2015). https://arxiv.org/abs/1502.01852
6. Mishkin, D., Matas, J. *All you need is a good init* (LSUV) (2015). https://arxiv.org/abs/1511.06422
7. Xiao, L., Bahri, Y., Sohl-Dickstein, J., Schoenholz, S., Pennington, J. *Dynamical Isometry and a Mean Field Theory of CNNs* (2018). https://arxiv.org/abs/1806.05393
8. Ioffe, S., Szegedy, C. *Batch Normalization* (2015). https://arxiv.org/abs/1502.03167
9. Ba, J. L., Kiros, J. R., Hinton, G. E. *Layer Normalization* (2016). https://arxiv.org/abs/1607.06450
10. Bjorck, N., Gomes, C., Selman, B., Weinberger, K. *Understanding Batch Normalization* (2018). https://arxiv.org/abs/1806.02375
11. Lu, L., Shin, Y., Su, Y., Karniadakis, G. E. *Dying ReLU and Initialization: Theory and Numerical Examples* (2019). https://arxiv.org/abs/1903.06733
12. Clevert, D.-A., Unterthiner, T., Hochreiter, S. *Fast and Accurate Deep Network Learning by Exponential Linear Units* (2015). https://arxiv.org/abs/1511.07289
13. Pascanu, R., Mikolov, T., Bengio, Y. *On the difficulty of training Recurrent Neural Networks* (2013). https://arxiv.org/abs/1211.5063
14. Zhang, J., He, T., Sra, S., Jadbabaie, A. *Why Gradient Clipping Accelerates Training* (2019). https://arxiv.org/abs/1905.11881
15. McCandlish, S., Kaplan, J., Amodei, D., OpenAI Dota Team. *An Empirical Model of Large-Batch Training* (2018). https://arxiv.org/abs/1812.06162
16. Wortsman, M. et al. *Small-scale proxies for large-scale Transformer training instabilities* (2023). https://arxiv.org/abs/2309.14322
17. Xiong, R. et al. *On Layer Normalization in the Transformer Architecture* (2020). https://arxiv.org/abs/2002.04745
18. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. *On Calibration of Modern Neural Networks* (2017). https://arxiv.org/abs/1706.04599
19. Saito, T., Rehmsmeier, M. *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* (PLOS ONE 2015). https://doi.org/10.1371/journal.pone.0118432
20. TensorFlow. *TensorBoard: TensorFlow's visualization toolkit*. https://www.tensorflow.org/tensorboard
21. PyTorch. *Automatic differentiation package — torch.autograd* (`set_detect_anomaly`). https://docs.pytorch.org/docs/stable/autograd.html
22. PyTorch. *torch.nn.utils.clip_grad_norm_*. https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html
23. Weights & Biases. *Log data with wandb.log*. https://docs.wandb.ai/guides/track/log/
