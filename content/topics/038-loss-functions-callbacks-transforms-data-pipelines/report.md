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

### Source 2: fastai's `Runner` — the loop as higher-order function
**URL:** https://github.com/fastai/course-v3/blob/master/nbs/dl2/04_callbacks.ipynb (course notebook "Callbacks", fastai `dl2`)

- `Learner` holds `model, opt, loss_func, data`; `fit(epochs, learn)` calls `loss_func(pred, yb)` inside the loop.
- `Runner(cbs=[], cb_funcs=[])` lifts the loop: `one_batch(xb, yb)` calls `self.loss_func(pred, yb)` and triggers `self('after_loss')`, `self('after_backward')`, `self('after_step')` via the `Runner.__call__` event dispatch.
- `avg_stats = AvgStatsCallback([accuracy])` — metrics are also callback objects.
- `functools.partial(AvgStatsCallback, accuracy)` used to parameterize a callback — the 035 pattern applied to callbacks.
- Data pipelines: a `TfmdDL` creates a `Pipeline` from a list of `Transform`s; each `Transform` is a function called per item/batch, and `decode` reverses the chain. Callbacks hook `before_batch`/`after_batch` with full access to the batch — a callback can replace `xb` and `yb`.

### Source 3: Hugging Face `TrainerCallback` — the industrial event system
**URL:** https://huggingface.co/docs/transformers/en/trainer_callbacks

- `TrainerCallback` hooks events: `on_train_begin`, `on_epoch_begin`, `on_step_begin`, `on_substep_end`, `on_pre_optimizer_step`, `on_optimizer_step`, `on_step_end`, `on_evaluate`, `on_save`, `on_log`, `on_train_end`, `on_predict`.
- Contract: callbacks **cannot** modify the loop itself (like the forward pass) — to change what `Trainer` computes, subclass its methods.
- The `control` object (`TrainerControl`) is the only thing a callback can change: `should_training_stop`, `should_epoch_stop`, `should_save`, `should_evaluate`, `should_log`.
- Registering: `Trainer(callbacks=[EpochLoggerCallback(...)], ...)` or `trainer.add_callback(MyCallback)`. Stacking multiple callbacks.

## The single fact

Every ML framework implements the same shape: **the loop is a function; `loss_func`, `optimizer`, `callbacks`, and `transform` pipelines are arguments**. fastai proves it by making the callback itself the unit of extension (state, metrics, device, stopping), Hugging Face proves it by bounding callbacks to read-only state inspection plus `TrainerControl` radio buttons, and the bare PyTorch loop proves it with `loss_func` as a parameter.

## Source list

1. `pytorch-training-loop-callbacks.md` — PyTorch tutorial, `train(dl, model, epochs, optimizer, loss_func)` + callback event design, `Callback` interface
2. `fastai-training-loop-runners.md` — fastai `Runner`, `Callback` with full `Learner` access, `avg_stats=AvgStatsCallback`, `functools.partial` for callbacks, `Pipeline`/`Transform` and `decode`
3. `hf-trainer-callbacks.md` — Hugging Face `TrainerCallback`, event diagram, `TrainerControl` radio buttons, stackable callbacks
