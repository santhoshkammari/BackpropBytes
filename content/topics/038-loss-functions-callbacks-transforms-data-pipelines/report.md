# 038 — Loss functions, callbacks, transforms, data pipelines

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The ML training loop is normally written by hand; the single idea that makes it live is a **higher-order function**: the loop takes `loss_func` and a list of `callbacks` as *arguments* and calls them at every event. Variants of this design appear in every library — fastai's `Runner`, PyTorch's raw loop, Hugging Face's `Trainer`, PyTorch Lightning's `Callback` system. Streams of `Transform`s applied to batches is the same pattern applied to data.

---

## Deep reads

### Source 1: PyTorch tutorial training loop and callbacks
**URL:** https://dzlab.github.io/dl/2019/03/16/pytorch-training-loop/

- Bare loop: `train(train_dl, model, epochs, optimizer, loss_func)` — `out = model(xb)`, `loss = loss_func(out, yb)`, `loss.backward()`, `optimizer.step()`, `optimizer.zero_grad()`.
- Adding every requirement (regularization, hyperparameter schedules, metrics) by rewriting the loop is messy — the answer is **Callbacks**: "registering a handler that will be invoked on a specific condition."
- The `Callback` interface exposes lifecycle events: `on_train_begin/end`, `on_epoch_begin/end`, `on_batch_begin/end`, `on_loss_begin/end`, `on_step_begin/end`.
- A handler can return flags to skip steps or stop training.
- Typical use: logging losses/metrics after each epoch. Advanced use: each hyperparameter tweak written in its own callback.

<figure class="dg">
<svg viewBox="0 0 480 432" role="img" aria-label="Nested training loop with callback events: on_train_begin and on_train_end wrap the whole run, on_epoch_begin and on_epoch_end wrap each epoch, and inside each batch on_batch_begin, then model forward, on_loss_begin and on_loss_end around loss_func, backward, on_step_begin and on_step_end around optimizer.step, zero_grad, and on_batch_end."><title>Nested training loop with callback events: on_train_begin and on_train_end wrap the whole run, on_epoch_begin and on_epoch_end wrap each epoch, and inside each batch on_batch_begin, then model forward, on_loss_begin and on_loss_end around loss_func, backward, on_step_begin and on_step_end around optimizer.step, zero_grad, and on_batch_end.</title><desc>The loop owns the order of steps; each callback event is a fixed hook point where your handler runs.</desc>
<defs><marker id="d051am0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="20" y="24">train(train_dl, model, epochs, optimizer, loss_func)</text>
<rect class="bx" x="20" y="40" width="440" height="382" rx="6"/>
<rect class="bx" x="40" y="72" width="400" height="318" rx="6"/>
<rect class="bxa" x="60" y="104" width="360" height="254" rx="6"/>
<text class="s ac" x="32" y="60">on_train_begin</text>
<text class="s m" x="452" y="60" text-anchor="end">train(...)</text>
<text class="s ac" x="52" y="92">on_epoch_begin</text>
<text class="s m" x="432" y="92" text-anchor="end">each epoch</text>
<text class="s ac" x="72" y="124">on_batch_begin</text>
<text class="s mono" x="92" y="146">out = model(xb)</text>
<text class="s ac" x="72" y="168">on_loss_begin</text>
<text class="s mono" x="92" y="190">loss = loss_func(out, yb)</text>
<text class="s ac" x="72" y="212">on_loss_end</text>
<text class="s mono" x="92" y="234">loss.backward()</text>
<text class="s ac" x="72" y="256">on_step_begin</text>
<text class="s mono" x="92" y="278">optimizer.step()</text>
<text class="s ac" x="72" y="300">on_step_end</text>
<text class="s mono" x="92" y="322">optimizer.zero_grad()</text>
<text class="s ac" x="72" y="344">on_batch_end</text>
<text class="s m" x="412" y="124" text-anchor="end">each batch</text>
<path class="ln dash" d="M400,344 V138" marker-end="url(#d051am0)"/>
<text class="s ac" x="52" y="378">on_epoch_end</text>
<text class="s ac" x="32" y="410">on_train_end</text>
</svg>
<figcaption>The loop owns the order of steps; each callback event is a fixed hook point where your handler runs.</figcaption>
</figure>

### Source 2: fastai's `Runner` — the loop as higher-order function
**URL:** https://github.com/fastai/course-v3/blob/master/nbs/dl2/04_callbacks.ipynb (course notebook "Callbacks", fastai `dl2`)

- `Learner` holds `model, opt, loss_func, data`; `fit(epochs, learn)` calls `loss_func(pred, yb)` inside the loop.
- `Runner(cbs=[], cb_funcs=[])` lifts the loop: `one_batch(xb, yb)` calls `self.loss_func(pred, yb)` and triggers `self('after_loss')`, `self('after_backward')`, `self('after_step')` via the `Runner.__call__` event dispatch.
- `avg_stats = AvgStatsCallback([accuracy])` — metrics are also callback objects.
- `functools.partial(AvgStatsCallback, accuracy)` used to parameterize a callback — the 035 pattern applied to callbacks.
- Data pipelines: a `TfmdDL` creates a `Pipeline` from a list of `Transform`s; each `Transform` is a function called per item/batch, and `decode` reverses the chain. Callbacks hook `before_batch`/`after_batch` with full access to the batch — a callback can replace `xb` and `yb`.

```mermaid
sequenceDiagram
    accTitle: Source 2: fastai's Runner — the loop as higher-order function
    accDescr: Sequence: loss_func(pred, yb); loss; self('after_loss'); loss.backward(); self('after_backward'); ...
    participant R as Runner.one_batch
    participant L as loss_func
    participant C as cbs (callbacks)
    R->>L: loss_func(pred, yb)
    L-->>R: loss
    R->>C: self('after_loss')
    R->>R: loss.backward()
    R->>C: self('after_backward')
    R->>R: opt.step()
    R->>C: self('after_step')
    Note over R,C: Runner.__call__ runs the hook on each callback
```

### Source 3: Hugging Face `TrainerCallback` — the industrial event system
**URL:** https://huggingface.co/docs/transformers/en/trainer_callbacks

- `TrainerCallback` hooks events: `on_train_begin`, `on_epoch_begin`, `on_step_begin`, `on_substep_end`, `on_pre_optimizer_step`, `on_optimizer_step`, `on_step_end`, `on_evaluate`, `on_save`, `on_log`, `on_train_end`, `on_predict`.
- Contract: callbacks **cannot** modify the loop itself (like the forward pass) — to change what `Trainer` computes, subclass its methods.
- The `control` object (`TrainerControl`) is the only thing a callback can change: `should_training_stop`, `should_epoch_stop`, `should_save`, `should_evaluate`, `should_log`.
- Registering: `Trainer(callbacks=[EpochLoggerCallback(...)], ...)` or `trainer.add_callback(MyCallback)`. Stacking multiple callbacks.

<figure class="dg">
<svg viewBox="0 0 480 376" role="img" aria-label="Hugging Face Trainer calls a callback at on_step_end with args, state and control. The callback reads state but cannot change the forward pass; it can only set flags on control, such as should_training_stop, which the Trainer checks and then stops."><title>Hugging Face Trainer calls a callback at on_step_end with args, state and control. The callback reads state but cannot change the forward pass; it can only set flags on control, such as should_training_stop, which the Trainer checks and then stops.</title><desc>A Hugging Face callback only reads state and flips control flags; the Trainer decides what to do with them.</desc>
<defs><marker id="d051cm0" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d051cm1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d051cm2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="110" y="24" text-anchor="middle">Trainer</text>
<text class="h" x="370" y="24" text-anchor="middle">TrainerCallback</text>
<rect class="bx" x="20" y="40" width="180" height="34" rx="5"/>
<text class="s" x="110" y="61.2" text-anchor="middle">forward + loss</text>
<text class="s wa" x="212" y="62">callbacks cannot change this</text>
<path class="ln" d="M110,74 V100" marker-end="url(#d051cm0)"/>
<rect class="bx" x="20" y="102" width="180" height="34" rx="5"/>
<text class="s" x="110" y="123.2" text-anchor="middle">optimizer step</text>
<path class="ln" d="M110,136 V162" marker-end="url(#d051cm0)"/>
<rect class="bxa" x="20" y="164" width="180" height="44" rx="5"/>
<text class="s mono" x="110" y="182.2" text-anchor="middle">event:</text>
<text class="s mono" x="110" y="198.2" text-anchor="middle">on_step_end</text>
<path class="la" d="M200,186 H276" marker-end="url(#d051cm1)"/>
<text class="s m" x="240" y="180" text-anchor="middle">calls</text>
<rect class="bxa" x="280" y="164" width="180" height="44" rx="5"/>
<text class="s mono" x="370" y="182.2" text-anchor="middle">on_step_end(args,</text>
<text class="s mono" x="370" y="198.2" text-anchor="middle">state, control)</text>
<text class="s m" x="362" y="230" text-anchor="end">state: read only</text>
<path class="ln dash" d="M370,208 V244" marker-end="url(#d051cm0)"/>
<rect class="bxo" x="280" y="246" width="180" height="60" rx="5"/>
<text class="s mono" x="370" y="264.2" text-anchor="middle">sets control:</text>
<text class="s mono" x="370" y="280.2" text-anchor="middle">should_training_stop</text>
<text class="s mono" x="370" y="296.2" text-anchor="middle">= True</text>
<path class="lo" d="M280,276 H204" marker-end="url(#d051cm2)"/>
<text class="s ok" x="240" y="270" text-anchor="middle">control</text>
<path class="ln" d="M110,208 V244" marker-end="url(#d051cm0)"/>
<rect class="bxo" x="20" y="246" width="180" height="60" rx="5"/>
<text class="s" x="110" y="264.2" text-anchor="middle">checks control:</text>
<text class="s" x="110" y="280.2" text-anchor="middle">stop, save,</text>
<text class="s" x="110" y="296.2" text-anchor="middle">evaluate, log</text>
<path class="lo" d="M110,306 V330" marker-end="url(#d051cm2)"/>
<rect class="bxo" x="20" y="332" width="180" height="32" rx="5"/>
<text class="s" x="110" y="352.2" text-anchor="middle">training stops</text>
</svg>
<figcaption>A Hugging Face callback only reads state and flips control flags; the Trainer decides what to do with them.</figcaption>
</figure>

## The single fact

Every ML framework implements the same shape: **the loop is a function; `loss_func`, `optimizer`, `callbacks`, and `transform` pipelines are arguments**. fastai proves it by making the callback itself the unit of extension (state, metrics, device, stopping), Hugging Face proves it by bounding callbacks to read-only state inspection plus `TrainerControl` radio buttons, and the bare PyTorch loop proves it with `loss_func` as a parameter.

## Source list

1. `pytorch-training-loop-callbacks.md` — PyTorch tutorial, `train(dl, model, epochs, optimizer, loss_func)` + callback event design, `Callback` interface
2. `fastai-training-loop-runners.md` — fastai `Runner`, `Callback` with full `Learner` access, `avg_stats=AvgStatsCallback`, `functools.partial` for callbacks, `Pipeline`/`Transform` and `decode`
3. `hf-trainer-callbacks.md` — Hugging Face `TrainerCallback`, event diagram, `TrainerControl` radio buttons, stackable callbacks
