# Capstone 05: FitCheck - train, tune, compress and ship a clothing classifier

**Part:** 05 Deep Learning  
**Type:** Capstone project · **Time:** 10 to 14 days · **Stack:** Python 3.10+, NumPy, PyTorch<br>
**Uses most of the part:** the MLP, losses, activations and initialization, backpropagation and normalization, the PyTorch training loop, optimizers and schedules, regularization and tuning, mixed precision and memory, checkpoints, transfer, LoRA and distillation.

## The brief

Threadline is a second-hand fashion marketplace. Every listing arrives with a photo, and a human tags it as a T-shirt, a trouser, a bag. At 40,000 photos a day that is a team of people doing the same ten-way decision forever, and the phone app wants a first guess before the upload even finishes.

You have two weeks to replace the tagger with a model - and the company is cheap in a very specific way: the final model has to run on the phone, so accuracy alone is not the deliverable. You will build the classifier, prove the gradients, tune it, measure it, compress it, and hand over a number for every claim.

The dataset is **Fashion-MNIST**: the same 28x28 grayscale, ten classes, 60,000 train and 10,000 test images as MNIST, but the classes are clothing instead of digits. It is small enough to train on a laptop and honest enough that a naive model gets about 10%.

<figure class="dg">
<svg viewBox="0 0 520 360" role="img" aria-label="A pipeline: the Fashion-MNIST idx files feed a NumPy MLP and a PyTorch CNN; the MLP is checked by gradient checking, the CNN is tuned; both lead to one training loop with mixed precision, accumulation and checkpoints, and finally to a compressed student on a phone.">
<defs><marker id="c05a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">what you build</text>
<rect class="bxa" x="16" y="34" width="488" height="40" rx="6"/>
<text x="260" y="59" text-anchor="middle">Fashion-MNIST: 60k train / 10k test, 28x28</text>
<path class="ln" d="M260,74 V84 H132 V94" marker-end="url(#c05a)"/>
<path class="ln" d="M260,74 V84 H388 V94" marker-end="url(#c05a)"/>
<rect class="bx" x="16" y="94" width="232" height="50" rx="6"/>
<text x="132" y="116" text-anchor="middle">NumPy MLP (M1)</text>
<text class="s m" x="132" y="134" text-anchor="middle">forward and backprop by hand</text>
<rect class="bx" x="272" y="94" width="232" height="50" rx="6"/>
<text x="388" y="116" text-anchor="middle">PyTorch CNN (M2)</text>
<text class="s m" x="388" y="134" text-anchor="middle">the training loop</text>
<path class="ln" d="M132,144 V164" marker-end="url(#c05a)"/>
<path class="ln" d="M388,144 V164" marker-end="url(#c05a)"/>
<rect class="bxo" x="16" y="164" width="232" height="50" rx="6"/>
<text x="132" y="186" text-anchor="middle">gradient check</text>
<text class="s m" x="132" y="204" text-anchor="middle">analytic vs finite difference</text>
<rect class="bx" x="272" y="164" width="232" height="50" rx="6"/>
<text x="388" y="186" text-anchor="middle">tune (M3, M4)</text>
<text class="s m" x="388" y="204" text-anchor="middle">optimizer, schedule, regularization</text>
<path class="ln" d="M132,214 V224 H260 V234" marker-end="url(#c05a)"/>
<path class="ln" d="M388,214 V224 H260" marker-end="url(#c05a)"/>
<rect class="bx" x="16" y="234" width="488" height="48" rx="6"/>
<text x="260" y="255" text-anchor="middle">one training loop, many flags (M5, M6)</text>
<text class="s m" x="260" y="272" text-anchor="middle">AMP · accumulation · checkpoint · resume · LoRA · distill</text>
<path class="ln" d="M260,282 V302" marker-end="url(#c05a)"/>
<rect class="bxa" x="16" y="302" width="488" height="40" rx="6"/>
<text x="260" y="327" text-anchor="middle">a student model small enough for the phone</text>
</svg>
<figcaption>Every milestone is a piece of this pipeline: two models for the same problem, one from scratch to prove you understand it, one in PyTorch to do the real work - then tuning, compression and a deployable student.</figcaption>
</figure>

## What you deliver

1. The `fitcheck` package, passing the test suite in `tests/`.
2. A results sheet from `run_experiments.py` (or your own driver): every ablation with its numbers.
3. A design note, two pages: what you tried, what won, what you rejected, and the one bug that cost you the most time.
4. Optional stretch work (see the end), which does not count toward the 100 points.

## The dataset

Fashion-MNIST, from Zalando Research, MIT licensed:

- 70,000 images, 28x28 grayscale, uint8, 10 balanced classes (7,000 each): T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.
- 60,000 train, 10,000 test. No official validation set - hold out 10,000 from train (the loader does).
- Measured on the train split: mean pixel 0.286, std 0.353. Normalize with those, not with 0.5.

Download the four idx files once and keep them out of git:

```bash
mkdir -p /tmp/fmdata/FashionMNIST/raw && cd /tmp/fmdata/FashionMNIST/raw
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -O http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/$f
done
md5sum *.gz   # compare with the checksums in zalandoresearch/fashion-mnist
```

Source and benchmarks: [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist). `fitcheck/data.py` reads the idx files directly - no torchvision, no internet at training time.

## The starter repo

Everything lives in `content/topics/05-capstone-deep-learning/`:

```
starter/fitcheck/    the skeleton: signatures, docstrings, TODO(M0..M6)
tests/               the spec: 20 unittest tests (read them first)
solution/            the reference implementation - do not read it until you ship
```

Links: [starter](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/05-capstone-deep-learning/starter) · [tests](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/05-capstone-deep-learning/tests) · [reference solution](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/05-capstone-deep-learning/solution)

Run, from the capstone folder:

```bash
PYTHONPATH=starter  python3 -m unittest discover -s tests -v   # your code: fails at first
PYTHONPATH=solution python3 -m unittest discover -s tests -v   # the reference: green
cd solution && python3 run_experiments.py --root /tmp/fmdata --quick   # smoke, one epoch
```

The tests build their own tiny synthetic dataset, so they run without the download. Only the training CLI needs the real files.

## Milestones

Seven milestones over about two weeks. Do them in order: the later ones reuse the model and the loop from the earlier ones.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="An 11.5-day plan: M0 read half a day, M1 the NumPy MLP two days, M2 the PyTorch loop one and a half, M3 tuning two, M4 debugging two, M5 scale one and a half, M6 lifecycle two, with two days of buffer before day 14.">
<path class="gr" d="M110,210 H500"/>
<path class="gr" d="M110,210 V216 M166,210 V216 M222,210 V216 M277,210 V216 M333,210 V216 M389,210 V216 M444,210 V216 M500,210 V216"/>
<text class="s m" x="110" y="232" text-anchor="middle">0</text>
<text class="s m" x="166" y="232" text-anchor="middle">2</text>
<text class="s m" x="222" y="232" text-anchor="middle">4</text>
<text class="s m" x="277" y="232" text-anchor="middle">6</text>
<text class="s m" x="333" y="232" text-anchor="middle">8</text>
<text class="s m" x="389" y="232" text-anchor="middle">10</text>
<text class="s m" x="444" y="232" text-anchor="middle">12</text>
<text class="s m" x="500" y="232" text-anchor="middle">14 days</text>
<text class="s" x="16" y="49">M0 read</text>
<text class="s" x="16" y="71">M1 MLP</text>
<text class="s" x="16" y="93">M2 loop</text>
<text class="s" x="16" y="115">M3 tune</text>
<text class="s" x="16" y="137">M4 fix</text>
<text class="s" x="16" y="159">M5 scale</text>
<text class="s" x="16" y="181">M6 ship</text>
<rect class="bxa" x="110" y="36" width="14" height="16" rx="3"/>
<rect class="bxa" x="124" y="58" width="56" height="16" rx="3"/>
<rect class="bxa" x="180" y="80" width="42" height="16" rx="3"/>
<rect class="bxa" x="222" y="102" width="56" height="16" rx="3"/>
<rect class="bxa" x="277" y="124" width="56" height="16" rx="3"/>
<rect class="bxa" x="333" y="146" width="42" height="16" rx="3"/>
<rect class="bxo" x="375" y="168" width="56" height="16" rx="3"/>
<text class="s" x="436" y="181">buffer</text>
</svg>
<figcaption>Eleven and a half days of work, two days of buffer. The buffer is not optional: M4 always finds something.</figcaption>
</figure>

### M0 - Read, baseline, budget (half a day)

Read the tests end to end. Train the dumbest thing that could work: a single neuron (logistic regression) on flattened, normalized pixels, in NumPy. Write `NOTES.md`: the baseline accuracy, the target, and for each milestone the command that proves it done.

**Topics:** neurons, the perceptron, cross-entropy.
**Acceptance:** `NOTES.md` committed with the baseline number (a single neuron reaches about 0.84 after five epochs of plain SGD).

### M1 - The MLP you can prove (2 days)

Fill in `numpy_mlp.py`: He init, log-sum-exp cross-entropy, manual backprop, gradient check. Train it with plain SGD and a decaying learning rate.

**Topics:** MLP, losses, activations and initialization, backpropagation.
**Acceptance:** `python3 -m unittest tests.test_numpy_mlp` green, gradient check under `1e-4` relative error, and 5 epochs reach at least 0.85 validation accuracy.

### M2 - The PyTorch loop (1.5 days)

Finish `train()` in `train.py`: per-epoch loop, autocast-ready forward, loss, backward, optimizer step, validation, history. Load Fashion-MNIST through the given loaders and train `SmallCNN`.

**Topics:** tensors, `Dataset`/`DataLoader`, `nn.Module`, the train/eval loop, `state_dict`.
**Acceptance:** `tests.test_train` green (one epoch runs, checkpoint round-trips), and `python3 -m fitcheck.train --epochs 3` prints a validation accuracy of at least 0.91.

### M3 - Optimization (2 days)

Implement `make_scheduler` (constant, cosine with warmup, 1cycle). Run the grid: three optimizers x three schedules, three epochs each, same seed. Keep the table. Pick a winner and say why in one paragraph - the curve matters more than the final number.

**Topics:** SGD and momentum, Adam and AdamW, weight decay, warmup, cosine and 1cycle.
**Acceptance:** the 9-cell validation-accuracy table in `NOTES.md`, plus the lr curve for each schedule printed or plotted.

<figure class="dg">
<svg viewBox="0 0 520 260" role="img" aria-label="A sketch of validation loss over three epochs for three schedules: a constant learning rate stays high, cosine with warmup falls the lowest, and 1cycle falls fast then flattens slightly above cosine.">
<path class="ln" d="M16,18 H50"/>
<text class="s" x="56" y="22">constant</text>
<path class="la" d="M120,18 H154"/>
<text class="s" x="160" y="22">cosine</text>
<path class="lo" d="M224,18 H258"/>
<text class="s" x="264" y="22">1cycle</text>
<path class="gr" d="M56,40 V220 H500"/>
<text class="s m" x="16" y="40">loss</text>
<text class="s m" x="56" y="244">epochs</text>
<text class="s m" x="204" y="238" text-anchor="middle">1</text>
<text class="s m" x="352" y="238" text-anchor="middle">2</text>
<text class="s m" x="500" y="238" text-anchor="middle">3</text>
<path class="ln" d="M56,80 L80,100 L104,92 L128,112 L152,104 L176,124 L200,116 L224,136 L248,128 L272,148 L296,140 L320,156 L344,148 L368,164 L392,156 L416,168 L440,160 L464,172 L488,164"/>
<path class="la" d="M56,80 C120,110 160,150 220,175 S330,200 390,206 S460,210 488,210"/>
<path class="lo" d="M56,80 C100,120 130,155 170,178 S250,196 300,200 S380,202 420,200 S470,204 488,205"/>
</svg>
<figcaption>A sketch, not a measurement: with a constant rate the loss keeps bouncing at a high level; cosine and 1cycle both settle lower, and 1cycle gets there sooner. Your own curves will differ in shape - the point is that you look at them.</figcaption>
</figure>

### M4 - Make it work (2 days)

Overfit one batch to 100% (if you cannot, the bug is in the model or the loop, not the data). Then fix generalization: augmentation, dropout, weight decay, label smoothing, early stopping. Keep a run log per epoch and do an error analysis on the confusion matrix.

**Topics:** regularization, overfitting, monitoring, learning curves, hyperparameter tuning, error analysis.
**Acceptance:** one batch reaches 100% train accuracy; the final config reaches at least 0.92 test accuracy; `NOTES.md` names the three worst confusions and one hypothesis for each.

### M5 - Scale (1.5 days)

Turn on `bf16` and then `fp16` AMP, measure seconds per epoch and peak GPU memory for each. Accumulate gradients to reach an effective batch of 1024, and show that 4 micro-batches of 256 match one batch of 1024 (within `1e-3` on the loss). Measure what a bigger batch costs.

**Topics:** memory, mixed precision, `GradScaler`, gradient accumulation, throughput.
**Acceptance:** a table amp off/bf16/fp16 with time and peak memory, and the accumulation equivalence check.

### M6 - Lifecycle (2 days)

Checkpoint and resume exactly: interrupt after epoch 1, continue, and show the weights are bit-identical to an uninterrupted run. Fine-tune the CNN on 5,000 images twice - all weights versus LoRA adapters - and compare accuracy and trainable parameters. Distill the CNN into the small MLP with soft targets and temperature, and compare with training the same student on labels only.

**Topics:** checkpointing, transfer learning, PEFT/LoRA, distillation.
**Acceptance:** resume max parameter difference `0.0`; LoRA under 5% trainable parameters with validation accuracy within a point of full fine-tuning; a distillation table with several temperatures and a verdict - a real gain, none, or worse - and one sentence on why.

## Rubric

100 points. "Full" means the code or the note shows the thing - not that a number happened to be good.

| Criterion | Points | Full marks looks like |
|---|---:|---|
| Correctness | 20 | All 20 tests pass. Your own edge cases too: one-class batch, empty val loader, resume from the last step. |
| Backprop from scratch | 15 | `loss_and_grads` derived by hand, gradient check under `1e-4`, and a note explaining why the check must run in float64. |
| Training loop craft | 10 | The loop is one function with flags; no copy-pasted loops between experiments; history is logged, not printed and lost. |
| Optimization evidence | 15 | The 3x3 optimizer/schedule table, the lr curves, and a decision with a reason. |
| Debugging and tuning | 10 | Overfit-one-batch first, a run log per epoch, a confusion matrix, and one hypothesis tested per change. |
| Scale measurements | 10 | AMP on/off with time and peak memory, accumulation equivalence, and a sentence on what bf16 buys and costs. |
| Lifecycle | 10 | Bit-identical resume, LoRA parameter counts, distillation delta over labels only. |
| Design note | 10 | Rejected alternatives, the bug that cost the most, and numbers from your own runs - not from this page. |
| **Total** | **100** | |

A partial score is normal: 60 to 75 is a working model with a thin note, 85+ means you could defend every line in an interview.

## Reference solution

The full implementation is in [solution/](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/topics/05-capstone-deep-learning/solution), with its own README and `results.json`.

**The two models** (one shared RTX 6000 Ada, full data, single seed):

| Model | Trainable params | Val | Test | Time |
|---|---:|---:|---:|---:|
| NumPy MLP, 5 epochs, SGD | 101,770 | 87.3% | 86.3% | 0.7 s |
| SmallCNN, 6 epochs, AdamW + cosine | 468,010 | 93.7% | 92.9% | 5.8 s |

**Optimizer and schedule** (3 epochs each, validation / test):

| | SGD + momentum | Adam | AdamW |
|---|---:|---:|---:|
| val | 92.3% | 92.9% | 92.9% |
| test | 91.0% | 91.6% | 92.0% |

| | constant | cosine + warmup | 1cycle |
|---|---:|---:|---:|
| val | 90.5% | 92.9% | 92.7% |
| test | 89.7% | 92.0% | 91.6% |

**Mixed precision** (2 epochs, same model):

| | seconds | peak GPU memory |
|---|---:|---:|
| fp32 | 4.1 | 216 MB |
| bf16 | 4.4 | 127 MB |
| fp16 | 3.6 | 127 MB |

**Compression** (adapt the trained CNN to 5,000 images, one epoch):

| Method | Trainable params | Share | Val accuracy |
|---|---:|---:|---:|
| Full fine-tune | 468,010 | 100% | 93.35% |
| LoRA rank 4 | 13,608 | 2.83% | 93.69% |

Distillation into the 203,530-parameter MLP, 3 epochs: labels only **86.26%**; soft targets at T=1, alpha=0.5 **86.51%**; T=2 **86.41%**; T=4 **85.96%**; T=4, alpha=0.7 **85.81%**.

**Resume:** maximum parameter difference between interrupted and uninterrupted training: **0.0**.

What the numbers say, in one seed and one paragraph: the CNN beats the hand-written MLP by 6.6 points; Adam and AdamW beat SGD by about 0.7; cosine beats a constant rate by 2.4; fp16 is the fastest and both half precisions cut peak memory by 41%; LoRA matches full fine-tuning with 2.8% of the parameters. Distillation is the honest miss: the best soft-target run is 0.25 points over labels only, which one run cannot tell apart from noise - the teacher is 6.6 points stronger, the dataset is easy, and three epochs is short, so the soft labels had little to add. Differences under a point here are noise, not conclusions.

The most useful thing in the solution is a bug. The first gradient check "failed" with a relative error around 0.5 - the size you get from a genuinely wrong derivative. The derivatives were right: the check was comparing a float32 loss difference of order `1e-4` against float32 rounding of order `1e-7`, so the finite difference was mostly noise. Casting the parameters to float64 for the check dropped the error to `2e-7`. Lesson: when a numeric check disagrees with your math, first ask what precision the check runs in.

Module map, for comparing with your own design:

| Module | Your design might be | Reference |
|---|---|---|
| `data.py` | torchvision dataset | idx reader, no torch |
| `numpy_mlp.py` | autograd | manual forward/backward |
| `model.py` | a bigger CNN | 2 conv blocks, BatchNorm, dropout |
| `train.py` | one loop per experiment | one loop, flags on `Config` |
| `compress.py` | full fine-tune only | LoRA wrappers + distillation loss |

Different choices are fine. A torchvision loader and a bigger CNN are good answers too - the rubric is about what you measured and can explain, not about matching this tree.

## Stretch goals

Not part of the 100 points. Pick one after the core is green and the note is written.

- **Quantize the student.** int8 post-training quantization, then compare accuracy, size and latency.
- **Augmentation sweep.** Random crop, flip and MixUp; measure each, one at a time.
- **Grad-CAM.** Show where the CNN looks for its worst confusion - the shirt/coat pair is the classic.
- **Export.** ONNX or TorchScript the student and measure inference latency per image.
- **A demo.** A tiny Gradio app: upload a photo, get the top-3 classes with probabilities.
- **Self-supervised pretraining.** Train on the train images without labels (rotation prediction or a small autoencoder), then fine-tune and compare with training from scratch.

## Self-check before you submit

- [ ] `PYTHONPATH=starter python3 -m unittest discover -s tests` is green.
- [ ] Gradient check under `1e-4`, and it runs in float64.
- [ ] One batch overfits to 100% before you tune anything.
- [ ] Every experiment is one call with different flags, not a copied loop.
- [ ] AMP numbers include peak memory, not only time.
- [ ] Resume is bit-identical (`max diff == 0.0`), not "close".
- [ ] LoRA reports trainable / total parameters, not only accuracy.
- [ ] The design note has the rejected alternatives, not only the chosen ones.
- [ ] `results.json` is committed with the code.

## Where to go back to

The part overview lists every topic in order: [05 Deep Learning](../parts/05-deep-learning.html). The [full syllabus](../syllabus/05-deep-learning.html) has all 379 topics with what each one covers - use it as the index when a milestone feels unfamiliar.
