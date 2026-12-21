# 12. Training: Trainer, TrainingArguments and optimization

> Scope: `src/transformers/trainer.py`, `training_args.py`, `training_args_seq2seq.py`, `trainer_utils.py`, `trainer_pt_utils.py`, `trainer_callback.py`, `trainer_optimizer.py`, `trainer_seq2seq.py`, `trainer_jit_checkpoint.py`, `hyperparameter_search.py`, `optimization.py`, and every file in `loss/`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    CLI["HfArgumentParser"] --> TA["TrainingArguments"]
    TA --> TR["Trainer.__init__"]
    TR --> ACC["accelerate.Accelerator"]
    TR --> CB["CallbackHandler"]
    TR --> TL["train()"]
    TL --> ITL["_inner_training_loop"]
    ITL --> PFT["_prepare_for_training"]
    PFT --> OPT["create_optimizer"]
    PFT --> SCH["create_scheduler"]
    ITL --> RE["_run_epoch"]
    RE --> TS["training_step"]
    TS --> CL["compute_loss"]
    CL --> LF["model.loss_function"]
    TS --> AB["accelerator.backward"]
    RE --> MSLE["_maybe_log_save_evaluate"]
    MSLE --> EV["evaluate"]
    MSLE --> SC["_save_checkpoint"]
    EV --> EL["evaluation_loop"]
    EL --> PS["prediction_step"]
```

This section follows one training run from start to finish. `TrainingArguments` holds the settings. `Trainer.__init__` builds the model wrapper, the callbacks and the training state. `train()` runs `_inner_training_loop`, which prepares the optimizer and scheduler, then runs `_run_epoch`, which runs `training_step` for each small batch. At each optimizer step the loop logs, evaluates and saves through `_maybe_log_save_evaluate`. Evaluation reuses the same object through `evaluation_loop` and `prediction_step`.

## What this part does

Training is how a model changes its weights. The `Trainer` class is the engine that does it. It exists so that a user does not have to write the loop, the checkpoint logic and the distributed glue for every model.

What goes in:

- a model (`PreTrainedModel` or any `torch.nn.Module`),
- a `TrainingArguments` object,
- a train dataset, and maybe an eval dataset,
- a data collator,
- optional callables: `compute_loss_func`, `compute_metrics`, `preprocess_logits_for_metrics`,
- optional `optimizers` tuple, or `optimizer_cls_and_kwargs`.

What comes out:

- `TrainOutput(global_step, training_loss, metrics)`,
- checkpoint folders in `output_dir`,
- `eval_*` metrics from `evaluate()`,
- `PredictionOutput` from `predict()`.

The real entry points are `Trainer` and `Seq2SeqTrainer`, configured by `TrainingArguments` and `Seq2SeqTrainingArguments`. Hyperparameter search enters through `Trainer.hyperparameter_search()`. Learning-rate schedules come from `get_scheduler()` in `optimization.py`.

## File map

| path | what it does |
| --- | --- |
| `trainer.py` | `Trainer`: init, training loop, evaluation, checkpointing, logging, hub push, hyperparameter search. |
| `training_args.py` | `TrainingArguments`, `OptimizerNames`, `ParallelMode`: every setting of a run, plus device setup. |
| `training_args_seq2seq.py` | `Seq2SeqTrainingArguments`: adds generation fields for seq2seq evaluation. |
| `trainer_utils.py` | Small helpers and enums: output tuples, strategies, seeding, speed metrics, checkpoint rotation, `SchedulerType`, `find_executable_batch_size`. |
| `trainer_pt_utils.py` | Tensor and sampler helpers: `EvalLoopContainer`, `DistributedSamplerWithLoop`, `AcceleratorConfig`, `LabelSmoother`, `nested_concat`, `distributed_concat`. |
| `trainer_callback.py` | `TrainerState`, `TrainerControl`, `TrainerCallback`, `CallbackHandler`, and the default callbacks. |
| `trainer_optimizer.py` | `OptimizerContext`, one handler per optimizer family, and the `_OPTIMIZER_HANDLERS` dispatch table. |
| `trainer_seq2seq.py` | `Seq2SeqTrainer`: generation during evaluation and prediction. |
| `trainer_jit_checkpoint.py` | `CheckpointManager` and `JITCheckpointCallback`: save a checkpoint on SIGTERM. |
| `hyperparameter_search.py` | Backend classes and `ALL_HYPERPARAMETER_SEARCH_BACKENDS`. |
| `optimization.py` | `get_scheduler`, `TYPE_TO_SCHEDULER_FUNCTION`, the schedule functions, `Adafactor`, `GreedyLR`. |
| `loss/__init__.py` | Marks the package. It exports nothing. |
| `loss/loss_utils.py` | `LOSS_MAPPING` and the shared losses (`ForCausalLMLoss`, `ForMaskedLMLoss`, ...). |
| `loss/loss_ctc.py` | `ForCTCLoss`. |
| `loss/loss_deformable_detr.py` | `DeformableDetrHungarianMatcher`, `DeformableDetrImageLoss`, and the DETR losses. |
| `loss/loss_deimv2.py` | `Deimv2Loss`, `Deimv2ForObjectDetectionLoss`. |
| `loss/loss_d_fine.py` | `DFineLoss`, `DFineForObjectDetectionLoss`, and box helpers. |
| `loss/loss_for_object_detection.py` | `ImageLoss`, `HungarianMatcher`, IoU and focal-loss helpers, `ForObjectDetectionLoss`, `ForSegmentationLoss`. |
| `loss/loss_grounding_dino.py` | `GroundingDinoForObjectDetectionLoss`. |
| `loss/loss_jev.py` | `JevForDecisionLoss`. |
| `loss/loss_lsd.py` | `PocketTTSForConditionalGenerationLoss`. |
| `loss/loss_lw_detr.py` | `LwDetrImageLoss`, `LwDetrForObjectDetectionLoss`. |
| `loss/loss_rf_detr.py` | `RfDetrForSegmentationLoss`. |
| `loss/loss_rnnt.py` | `ParakeetForRNNTLoss`. |
| `loss/loss_rt_detr.py` | `RTDetrLoss`, `RTDetrForObjectDetectionLoss`. |
| `loss/loss_tdt.py` | `ParakeetForTDTLoss`. |
| `loss/loss_weathernext2.py` | `WeatherNext2ForWeatherForecastingLoss`. |
| `hf_argparser.py` | `HfArgumentParser`: turns dataclasses into CLI flags. Covered in §01. |
| `integrations/integration_utils.py` | `run_hp_search_optuna`, `run_hp_search_ray`, `run_hp_search_wandb`, and reporting callbacks. |
| `integrations/deepspeed.py` | `HfTrainerDeepSpeedConfig`, `deepspeed_init`, `propagate_args_to_deepspeed`. |
| `distributed/fsdp.py` | FSDP helpers the Trainer imports: `is_fsdp_managed_module`, `get_fsdp_ckpt_kwargs`, `update_fsdp_plugin_peft`. |

## How it works, step by step

### TrainingArguments: one dataclass for the whole run

`TrainingArguments` is a dataclass at `training_args.py:180`. Almost every choice of a run is a field. The fields fall into groups:

- **Output and checkpoints:** `output_dir`, `save_strategy`, `save_steps`, `save_total_limit`, `save_only_model`, `save_on_each_node`, `load_best_model_at_end`, `metric_for_best_model`, `greater_is_better`, `enable_jit_checkpoint`, `ignore_data_skip`, `restore_callback_states_from_checkpoint`.
- **Batch size and accumulation:** `per_device_train_batch_size` (default 8), `per_device_eval_batch_size`, `gradient_accumulation_steps` (default 1), `average_tokens_across_devices` (default `True`), `auto_find_batch_size`, `dataloader_drop_last`, `dataloader_num_workers`, `dataloader_pin_memory`.
- **Epochs and steps:** `num_train_epochs` (default 3.0) and `max_steps` (default -1). A positive `max_steps` overrides the epoch count.
- **Optimization:** `learning_rate` (default 5e-5), `optim`, `optim_args`, `optim_target_modules`, `weight_decay`, `adam_beta1`, `adam_beta2`, `adam_epsilon`, `max_grad_norm` (default 1.0), `lr_scheduler_type`, `lr_scheduler_kwargs`, `warmup_steps`.
- **Precision:** `fp16`, `bf16`, `fp16_full_eval`, `bf16_full_eval`, `tf32`.
- **Memory and speed:** `activation_checkpointing`, `activation_checkpointing_kwargs`, `torch_compile`, `torch_compile_backend`, `torch_compile_mode`, `torch_empty_cache_steps`, `use_liger_kernel`, `neftune_noise_alpha`, `use_cache`.
- **Logging:** `logging_strategy`, `logging_steps` (default 500), `logging_first_step`, `logging_nan_inf_filter`, `report_to`, `run_name`, `disable_tqdm`, `log_level`.
- **Evaluation:** `eval_strategy`, `eval_steps`, `eval_delay`, `eval_on_start`, `prediction_loss_only`, `eval_accumulation_steps`, `batch_eval_metrics`, `include_for_metrics`, `eval_use_gather_object`, `eval_do_concat_batches`.
- **Hub:** `push_to_hub`, `hub_token`, `hub_private_repo`, `hub_model_id`, `hub_strategy`, `hub_always_push`, `hub_revision`.
- **Distributed:** `deepspeed`, `fsdp`, `fsdp_config`, `ddp_find_unused_parameters`, `ddp_bucket_cap_mb`, `ddp_broadcast_buffers`, `ddp_static_graph`, `ddp_backend`, `ddp_timeout`, `parallelism_config`, `accelerator_config`, `use_cpu`, `local_rank`.
- **Mode and reproducibility:** `do_train`, `do_eval`, `do_predict`, `resume_from_checkpoint`, `seed` (default 42), `data_seed`, `full_determinism`.

Each group is read in a different place. `Trainer.__init__` and `_validate_args` read most fields. `DefaultFlowCallback` reads the logging, evaluation and saving strategies. `TrainerState.compute_steps` turns ratio values into absolute steps. `create_optimizer` reads the optimizer fields. `create_scheduler` reads the scheduler fields. `_setup_devices` reads the distributed fields. `_save_checkpoint` reads the saving fields.

`__post_init__` runs twelve numbered stages:

1. Defaults and normalization: `output_dir` falls back to `trainer_output`, JSON-string dict fields are parsed, `gradient_checkpointing*` aliases are resolved into `activation_checkpointing*`, paths expand `~`, and `disable_tqdm` gets a default.
2. Enum conversion: strategies, `lr_scheduler_type`, `optim` and `debug` become enum values.
3. Auto-derived values: `do_eval` turns on when an eval strategy is set. `eval_steps` falls back to `logging_steps`. `metric_for_best_model` defaults to `"loss"` when it is needed. `report_to` is expanded.
4. Validation by `_validate_args`.
5. Mixed precision: read from `ACCELERATE_MIXED_PRECISION`, then overridden by `fp16` or `bf16`.
6. Torch compile defaults: a backend or mode turns compile on, and `inductor` is the default backend.
7. `accelerator_config` is built or checked.
8. Device setup: reading `self.device` calls `_setup_devices`.
9. TF32: `enable_tf32` from `utils/import_utils.py` is called when requested or when compile is on.
10. Hardware overrides: CPU turns off pin memory. MPS sets the multiprocessing context to `fork`.
11. FSDP: `_process_fsdp_args` stores plain arguments in `fsdp_plugin_args`.
12. DeepSpeed last: `HfTrainerDeepSpeedConfig` reads the JSON config and builds `deepspeed_plugin`.

`_validate_args` rejects bad combinations. Examples: both `fp16` and `bf16`, a non-multiple `save_steps` when `load_best_model_at_end` is on, `reduce_lr_on_plateau` without evaluation, negative `warmup_steps`, or a prefetch factor with zero workers.

### Parsing the CLI with HfArgumentParser

`HfArgumentParser` in `hf_argparser.py` subclasses `argparse.ArgumentParser`. It reads the fields and type hints of one or more dataclasses and adds a flag for each field. A field named `per_device_train_batch_size` becomes `--per_device_train_batch_size`, and the hyphen form `--per-device-train-batch-size` also works. Boolean fields use `nargs="?"` with `const=True`, so `--fp16` alone means true, and a `--no_fp16` flag is added too. Enum fields get their choices from the enum. `parse_args_into_dataclasses()` returns one dataclass instance per type. It can also read a `.args` file next to the script. `parse_dict`, `parse_json_file` and `parse_yaml_file` do the same from other sources. Section §01 explains the parser in depth.

### How TrainingArguments talks to accelerate

`TrainingArguments._setup_devices` builds an accelerate `PartialState`. That object finds the process rank, the world size, the device and the backend. It respects environment variables such as `ACCELERATE_USE_CPU` and `ACCELERATE_USE_DEEPSPEED`. The `TrainingArguments` properties then read from it:

- `world_size`, `process_index`, `local_process_index`, `parallel_mode`,
- `should_log`, `should_save`, `get_process_log_level`,
- `main_process_first`, a context manager that lets rank 0 run first.

`Trainer.create_accelerator_and_postprocess` then creates the `Accelerator`. One detail matters: the Trainer does **not** let accelerate do gradient accumulation. It forces `grad_acc_kwargs["num_steps"] = 1` and sets the sync flag itself with `accelerator.gradient_state._set_sync_gradients(do_sync_step)`. Accelerate still owns mixed precision, DDP/FSDP/DeepSpeed wrapping, dataloader sharding, autocast and the gradient scaler.

### Trainer.__init__: eleven stages

The `__init__` comment lists its own eleven stages:

1. **Args and seed.** If `args` is `None`, it builds `TrainingArguments(output_dir="tmp_trainer")`. It calls `set_seed`, or `enable_full_determinism` when `full_determinism` is set.
2. **Accelerator and logging.** It calls `create_accelerator_and_postprocess`, starts `TrainerMemoryTracker`, sets the log level, and forces `args._setup_devices`.
3. **Model resolution.** `model` or `model_init` must be given, not both. A bare model class from `MODEL_MAPPING_NAMES` is rejected because it has no task head. `validate_quantization_for_training` checks the quantization backend.
4. **Distributed strategy.** `is_model_parallel` comes from `hf_device_map`. `is_distributed_loading_by_transformers` comes from the model attribute of the same name. FSDP and DeepSpeed together is an error. `place_model_on_device` is decided here.
5. **Device placement.** `_move_model_to_device` runs unless the model is bitsandbytes-quantized.
6. **Model introspection.** The Trainer records `model_accepts_loss_kwargs`, `label_names`, `can_return_loss`, `_loss_shifts_labels` and the `LabelSmoother`.
7. **Store init arguments.** The default collator is `DataCollatorWithPadding` for tokenizers and feature extractors, else `default_data_collator`. The optimizer tuple, callables and datasets are stored. `_validate_args` runs.
8. **Callbacks.** `DEFAULT_CALLBACKS` plus reporting callbacks are added. `enable_jit_checkpoint` adds `JITCheckpointCallback`. The `CallbackHandler` is built, then the progress bar or `PrinterCallback` is added.
9. **Hub and output.** `init_hf_repo` runs when `push_to_hub` is set, and `output_dir` is created on the saving process.
10. **Training state.** It creates `TrainerControl`, `TrainerState`, `_train_batch_size`, `_created_lr_scheduler`, `hp_name`, `hp_search_backend` and other flags.
11. **Finalize.** It sets `model.config.use_cache`, handles XLA FSDPv2 mesh setup, and stops the memory tracker.

One check in stage 10 is worth noting: a model sharded at load time cannot be resumed, because its optimizer state cannot be checkpointed. The code raises unless `save_only_model=True` or `save_strategy="no"`.

### From train() to _inner_training_loop

`Trainer.train()` is a setup function around the loop:

- It starts the memory tracker and sets `is_in_train = True`.
- It re-creates the model from `model_init` if needed.
- It applies the Liger kernel, activation checkpointing, special-token alignment and NEFTune.
- It calls `_hp_search_setup(trial)` for hyperparameter search.
- It resolves `resume_from_checkpoint`. `True` means `get_last_checkpoint(output_dir)`. It loads model weights before `accelerator.prepare()` unless DeepSpeed, FSDP or SageMaker model parallel will load them later. It reads `trainer_state.json`.
- It wraps `_inner_training_loop` with `find_executable_batch_size`. With `auto_find_batch_size`, accelerate retries the loop with a smaller batch after an out-of-memory error. Without it, the loop runs once.

`_inner_training_loop` does the real work:

1. It frees accelerator memory and updates the batch size if needed.
2. It builds the train dataloader with `get_train_dataloader`.
3. `set_initial_training_values` computes `num_update_steps_per_epoch = ceil(len(dataloader) / gradient_accumulation_steps)`, `steps_in_epoch = len(dataloader)`, and `max_steps`. If `max_steps` is negative, it uses `ceil(num_train_epochs * num_update_steps_per_epoch)`.
4. `_init_training_state` creates `TrainerState` and restores it from the checkpoint if one exists. It sets `epochs_trained = global_step // num_update_steps_per_epoch` and `steps_trained_in_current_epoch = (global_step % num_update_steps_per_epoch) * gradient_accumulation_steps`.
5. `_prepare_for_training` calls `create_optimizer`, wraps the model with `_wrap_model`, calls `accelerator.prepare`, calls `create_scheduler(num_training_steps=max_steps)`, and loads optimizer, scheduler and scaler states from the checkpoint.
6. It logs the run header, calls `on_train_begin`, and optionally evaluates at step 0 with `eval_on_start`.
7. It loops over epochs and calls `_run_epoch`. It breaks when `control.should_training_stop` is true.
8. `_finalize_training` returns a `TrainOutput`.

### One epoch: _run_epoch

```mermaid
flowchart TD
    A["train()"] --> B["find_executable_batch_size"]
    B --> C["_inner_training_loop"]
    C --> D["set_initial_training_values"]
    D --> E["_init_training_state"]
    E --> F["_prepare_for_training"]
    F --> G["for each epoch"]
    G --> H["_run_epoch"]
    H --> I["get_batch_samples"]
    I --> J["for each micro-batch"]
    J --> K["training_step"]
    K --> L{"do_sync_step"}
    L -- no --> M["on_substep_end"]
    L -- yes --> N["_clip_grad_norm"]
    N --> O["optimizer.step"]
    O --> P["lr_scheduler.step"]
    P --> Q["global_step += 1"]
    Q --> R["_maybe_log_save_evaluate"]
    R --> S{"should stop"}
    S -- no --> J
    S -- yes --> T["_finalize_training"]
    M --> J
```

`_run_epoch` has two nested loops. The outer loop counts **optimizer update steps**. The inner loop counts **micro-batches**.

Before the loops, it fast-forwards the dataloader if the run resumed in the middle of an epoch (`get_resumed_dataloader`), and it calls `set_epoch` on the sampler. It also computes `remainder = steps_in_epoch % gradient_accumulation_steps`, so the last window knows how many batches it has.

For each update step:

- `get_batch_samples(epoch_iterator, num_batches, device)` pulls up to `gradient_accumulation_steps` batches into a list.
- `self.current_gradient_accumulation_steps = len(batch_samples)` records the real window size. The last window can be smaller.
- For each micro-batch, `do_sync_step` is true on the last micro-batch of the window, on the last batch of the epoch, or when the prefetched window is short. The loop then calls `accelerator.gradient_state._set_sync_gradients(do_sync_step)`.
- `on_step_begin` fires at the start of a window.
- When gradients must not sync yet, the call runs under `accelerator.no_sync(model)`.
- `training_step` runs forward, loss and backward.
- On a sync step, the loop clips the gradient norm with `_clip_grad_norm`, calls `on_pre_optimizer_step`, runs `optimizer.step()`, calls `on_optimizer_step`, reads the learning rate, and steps the scheduler. The scheduler step is delayed for `ReduceLROnPlateau` and `GreedyLR`, because they need metrics. It is also skipped when `accelerator.optimizer_step_was_skipped` is true. Then it zeroes the gradients, increments `state.global_step`, updates `state.epoch`, calls `on_step_end`, and calls `_maybe_log_save_evaluate`.
- On a non-sync step, it calls `on_substep_end`.
- The loop breaks if `control.should_epoch_stop` or `control.should_training_stop` is set.

After the loops, it calls `on_epoch_end` and `_maybe_log_save_evaluate` once more.

The early-stop paths are:

- `DefaultFlowCallback` sets `should_training_stop` when `global_step >= max_steps`.
- `EarlyStoppingCallback` sets it when the metric does not improve for `early_stopping_patience` evaluations.
- `JITCheckpointCallback` sets it after a SIGTERM request.
- An empty epoch iterator sets it directly, because no step was seen.

### One micro-batch: training_step and compute_loss

`training_step` is the unit of forward and backward work:

1. It prepares context-parallel inputs with `_prepare_context_parallel_inputs`.
2. It calls `model.train()` and `optimizer.train()` if the optimizer has that method.
3. It moves the inputs to the device with `_prepare_inputs`.
4. It calls `compute_loss` inside `compute_loss_context_manager`.
5. It clears the device cache every `torch_empty_cache_steps` steps.
6. For LOMO and ADALOMO it passes the current learning rate.
7. It scales the loss for gradient accumulation (see the next part).
8. It calls `accelerator.backward(loss, **kwargs)`.

`compute_loss` does this:

- It pops `labels` from the inputs when a `LabelSmoother` or a `compute_loss_func` will handle the loss.
- If `model_accepts_loss_kwargs`, it passes `num_items_in_batch` to the model.
- It calls `model(**inputs)`.
- If `compute_loss_func` is set, it uses that function.
- Else, if labels were popped, it uses `self.label_smoother`. For causal LMs in `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES` it passes `shift_labels=True`.
- Else it takes `outputs["loss"]` or `outputs[0]`.
- With `average_tokens_across_devices`, it rescales the loss by the number of data-parallel processes.

The model itself gets the loss from `PreTrainedModel.loss_function`, which is `LOSS_MAPPING[loss_type]` (see the loss part below).

### Scaling the loss for gradient accumulation

A plain mean loss would be wrong with gradient accumulation, because each micro-batch would get equal weight even when the last one is smaller. The Trainer fixes this in two ways.

First, it counts the real items. `_get_num_items_in_batch` sums `labels.ne(-100).sum()` over the window. For causal LMs it counts `labels[..., 1:]`, because the loss shifts labels and position 0 is never a target. The flag `_loss_shifts_labels` decides this. It is true when the model's loss is `ForCausalLMLoss` and the model is not encoder-decoder. If the collator already provides `shift_labels`, the Trainer uses it. With `average_tokens_across_devices` it all-gathers the count. It also divides by the tensor, context and sequence parallel sizes.

Second, `fixed_cross_entropy` in `loss/loss_utils.py` uses `reduction="sum"` when `num_items_in_batch` is given, then divides by that count. The result is a true token mean over the whole accumulation window.

In `training_step`, `loss_is_scaled_for_ga` decides whether to divide again. If the loss was already normalized by `num_items_in_batch` or by a custom `compute_loss_func`, it is not divided. Otherwise it is divided by `current_gradient_accumulation_steps`. DeepSpeed gets `scale_wrt_gas=False`.

### Callbacks and the control object

`TrainerCallback` in `trainer_callback.py` defines one method per event:

`on_init_end`, `on_train_begin`, `on_train_end`, `on_epoch_begin`, `on_epoch_end`, `on_step_begin`, `on_pre_optimizer_step`, `on_optimizer_step`, `on_substep_end`, `on_step_end`, `on_evaluate`, `on_predict`, `on_save`, `on_log`, `on_prediction_step`, `on_push_begin`.

`CallbackHandler.call_event` calls the same method on every callback and passes `args`, `state`, `control`, the model, the processing class, the optimizer, the scheduler and the dataloaders. A callback may return a new `TrainerControl`. If it returns `None`, the old one is kept.

`TrainerControl` has five flags: `should_training_stop`, `should_epoch_stop`, `should_save`, `should_evaluate`, `should_log`. The loop checks them, so a callback can stop training without raising an exception.

The default callbacks are `DefaultFlowCallback`, `ProgressCallback` (or `NotebookProgressCallback` in a notebook), and `PrinterCallback` when the progress bar is off. A user can add `EarlyStoppingCallback`, and `enable_jit_checkpoint` adds `JITCheckpointCallback`. `DefaultFlowCallback.on_step_end` sets the log, eval and save flags from the strategies. It also stops at `max_steps` and forces a final evaluation and save.

### Evaluation and prediction

```mermaid
flowchart TD
    E1["evaluate()"] --> E2["get_eval_dataloader"]
    E2 --> E3["evaluation_loop"]
    E3 --> E4["prediction_step"]
    E4 --> E5["compute_loss"]
    E4 --> E6["model forward, no grad"]
    E5 --> E7["gather_function"]
    E6 --> E7
    E7 --> E8["EvalLoopContainer"]
    E8 --> E9["to_cpu_and_numpy"]
    E9 --> E10["compute_metrics"]
    E10 --> E11["denumpify_detensorize"]
    E11 --> E12["prefix eval_ keys"]
    E12 --> E13["speed_metrics"]
    E13 --> E14["log and on_evaluate"]
```

`evaluate()` builds the eval dataloader and calls `evaluation_loop(description="Evaluation")`. If the model has several eval datasets in a dict, it evaluates each one and prefixes the metric names with the dataset name.

`evaluation_loop`:

- wraps the model for inference,
- casts to fp16 or bf16 when `fp16_full_eval` or `bf16_full_eval` is set and training is not running,
- calls `model.eval()`,
- loops over batches with `prediction_step`,
- gathers losses, logits, labels and optional inputs with `gather_function` (`accelerator.gather_for_metrics`),
- stores them in `EvalLoopContainer`,
- optionally moves them to CPU and numpy every `eval_accumulation_steps`,
- calls `preprocess_logits_for_metrics` before gathering when set,
- calls `compute_metrics(EvalPrediction(...))` at the end,
- cleans numpy types with `denumpify_detensorize`,
- adds the mean loss as `<prefix>_loss`,
- prefixes every key with the metric prefix,
- returns `EvalLoopOutput`.

`prediction_step` runs one batch under `torch.no_grad()`. When labels exist, it calls `compute_loss` and takes the loss and the remaining outputs as logits. When no labels exist, it calls the model directly. It returns `(loss, logits, labels)`.

`predict()` does the same with prefix `"test"` and returns `PredictionOutput`. `evaluate()` also adds `speed_metrics`, such as `eval_runtime`, `eval_samples_per_second` and `eval_steps_per_second`, and logs the result.

Two flags change the memory profile. `batch_eval_metrics=True` calls `compute_metrics` per batch and keeps no full predictions. `eval_accumulation_steps` moves stored tensors to CPU in chunks.

### Seq2SeqTrainer

`Seq2SeqTrainer` in `trainer_seq2seq.py` subclasses `Trainer`. It changes three things:

- `evaluate()` and `predict()` accept generation keyword arguments. With `predict_with_generate=True`, they pass them down.
- `prediction_step()` calls `model.generate(...)` instead of the normal forward pass when generation is on. It uses `generation_max_length`, `generation_num_beams` and the model generation config. It pads tensors to the same length with `_pad_tensors_to_max_len`.
- The constructor can replace `model.generation_config` from `Seq2SeqTrainingArguments.generation_config`, using `load_generation_config`.

`Seq2SeqTrainingArguments` adds `sortish_sampler`, `predict_with_generate`, `generation_max_length`, `generation_num_beams` and `generation_config`. Generation itself is covered in §09 and §10.

### Optimizers and learning-rate schedulers

`OptimizerNames` is an `ExplicitEnum` in `training_args.py:113`. It lists every accepted optimizer string, such as `adamw_torch`, `adamw_torch_fused`, `adafactor`, `sgd`, `adagrad`, `rmsprop`, `lomo`, `adalomo`, `galore_adamw`, `apollo_adamw`, `schedule_free_adamw`, `stable_adamw`, `grokadamw` and the bitsandbytes 8-bit variants.

The default is `adamw_torch_fused` when PyTorch is 2.8 or newer, and `adamw_torch` otherwise.

There is no `TrainerOptimizer` class at this commit. The logic lives in `trainer_optimizer.py` as handler functions. `Trainer.get_optimizer_cls_and_kwargs` builds an `OptimizerContext` (args, model, optimizer kwargs, Adam kwargs, parsed `optim_args`) and looks up `args.optim` in `_OPTIMIZER_HANDLERS`. Each handler returns `(optimizer_class_or_factory, kwargs)`.

`Trainer.create_optimizer` does the rest:

- It splits parameters into decay and no-decay groups. `get_decay_parameter_names` removes biases and every kind of norm layer.
- It splits groups again by device mesh when parameters are `DTensor`s on different meshes.
- It uses `optimizer_cls_and_kwargs` if the user passed them.
- It handles optimizer factories (such as Muon or Dion), layer-wise dummy optimizers, and bitsandbytes embedding overrides.

`create_scheduler` calls `get_scheduler` with `args.lr_scheduler_type`, the warmup steps and the total steps. `warmup_steps` below 1 is a ratio: `get_warmup_steps` returns `ceil(num_training_steps * warmup_steps)`.

`optimization.py` maps each `SchedulerType` to a function in `TYPE_TO_SCHEDULER_FUNCTION`: `linear`, `cosine`, `cosine_with_restarts`, `polynomial`, `constant`, `constant_with_warmup`, `inverse_sqrt`, `reduce_lr_on_plateau`, `cosine_with_min_lr`, `cosine_warmup_with_min_lr`, `warmup_stable_decay` and `greedy`. The file also defines the `Adafactor` optimizer, `AdafactorSchedule` and `GreedyLR`.

### Precision, compile and memory

`TrainingArguments` turns `fp16` or `bf16` into `mixed_precision`. `Accelerator` receives it in `_build_accelerator_args`. Because accelerate owns autocast, `Trainer.autocast_smart_context_manager` returns `contextlib.nullcontext()`. `compute_loss_context_manager` therefore enters nothing. The fp16 gradient scaler is `self.accelerator.scaler`. `_save_scaler` and `_load_scaler` write and read `scaler.pt`.

TF32 is set by `enable_tf32` in `utils/import_utils.py`. It uses the `torch.backends.fp32_precision` API on PyTorch 2.9 and newer, and the older `allow_tf32` flags before that.

`torch_compile` is passed to accelerate as a `TorchDynamoPlugin` with the chosen backend and mode. `torch_compile_backend` defaults to `inductor`, or `hpu_backend` or `neuron` on those devices.

Other memory knobs are read in the loop or the model: `activation_checkpointing` (calls `activation_checkpointing_enable`), `torch_empty_cache_steps` (clears the cache), `auto_find_batch_size` (retries after OOM), `save_only_model`, and `use_liger_kernel`.

### Checkpointing and resuming

The checkpoint file names are constants at the top of `trainer.py`:

- `training_args.bin` (`TRAINING_ARGS_NAME`),
- `trainer_state.json` (`TRAINER_STATE_NAME`),
- `optimizer.pt` (`OPTIMIZER_NAME`), `optimizer.bin` (`OPTIMIZER_NAME_BIN`),
- `scheduler.pt` (`SCHEDULER_NAME`),
- `scaler.pt` (`SCALER_NAME`),
- `pytorch_model_fsdp` (`FSDP_MODEL_NAME`).

Checkpoint folders are named `checkpoint-<global_step>` (`PREFIX_CHECKPOINT_DIR`).

`_save_checkpoint(model, trial)`:

1. Builds the folder name and calls `save_model`, which calls `save_pretrained` for the model, saves the processing class and writes `training_args.bin`.
2. Records the best checkpoint folder if it exists.
3. Saves optimizer and scheduler, scaler, and RNG state (one file per process when distributed).
4. Saves the callback states and `TrainerState` to `trainer_state.json`.
5. Pushes to the hub if `push_to_hub`.
6. Rotates old checkpoints with `rotate_checkpoints` and `save_total_limit`. The best checkpoint is kept.

Resuming reverses this. `_load_from_checkpoint` loads weights, config and adapters. `_load_optimizer_and_scheduler` loads the optimizer and scheduler files. `_load_scaler`, `_load_rng_state` and `_load_callback_state` restore the rest. `TrainerState` holds `global_step`, `max_steps`, `epoch`, `log_history`, `best_metric`, `best_model_checkpoint`, `train_batch_size` and the stateful callbacks. One `step` means one optimizer update, so with accumulation it covers several micro-batches.

`load_best_model_at_end` makes the Trainer remember the best checkpoint and reload it at the end through `_load_best_model`.

### Just-in-time checkpointing

`trainer_jit_checkpoint.py` saves a checkpoint when the orchestrator is about to kill the job:

- `CheckpointManager.setup_signal_handler` installs a SIGTERM handler.
- The handler starts a `threading.Timer(kill_wait)` (default 3 seconds). After that delay it sets `is_checkpoint_requested = True`.
- `JITCheckpointCallback` checks the flag at `on_pre_optimizer_step`, `on_step_begin`, `on_step_end` and `on_epoch_end`. It sets `control.should_training_stop = True` and calls `execute_jit_checkpoint`.
- `execute_jit_checkpoint` writes a sentinel file `checkpoint-is-incomplete.txt` inside the checkpoint folder, calls `trainer._save_checkpoint`, and removes the sentinel on success.
- `on_train_end` restores the original SIGTERM handler.

The sentinel marks the checkpoint as incomplete while it is written. This file only writes and removes it, and I found no code that reads it on resume.

### Distributed training: what Trainer leaves to accelerate

The `Trainer` is a thin layer over accelerate for distribution. `TrainingArguments._setup_devices` creates `PartialState`. `Trainer` creates `Accelerator` with the DeepSpeed plugin, the FSDP plugin, the dataloader configuration and the dynamo plugin. Then `accelerator.prepare` wraps the model in DDP, FSDP or DeepSpeed, shards the dataloaders, and prepares the optimizer. The loop calls `accelerator.no_sync`, `accelerator.backward`, `accelerator.gather_for_metrics` and `accelerator.gradient_state`.

The `distributed/` package is a different layer. It holds Transformers' own sharding and checkpoint code: `DistributedConfig`, tensor, pipeline and expert parallel helpers, and `consolidate_distributed_checkpoint`. `trainer.py` imports only three FSDP helpers from `distributed/fsdp.py`. The rest runs at model load and save time, and §14 covers it.

### Hyperparameter search

`Trainer.hyperparameter_search` requires `model_init`, because it must rebuild the model for each trial. It resolves the backend, then dispatches:

- `default_hp_search_backend()` picks the first installed backend.
- `ALL_HYPERPARAMETER_SEARCH_BACKENDS` maps `HPSearchBackend` to `OptunaBackend`, `RayTuneBackend` or `WandbBackend`. Each one wraps a runner from `integrations/integration_utils.py`.
- The backend class provides `default_hp_space` and `run`.
- `hp_space`, `compute_objective` and `hp_name` are stored on the Trainer.
- Each trial goes through `_hp_search_setup`, which sets fields on `TrainingArguments`, then runs `train()` in a per-trial output folder.
- The result is a `BestRun` (or a list for multi-objective search).

### The loss package

`loss/loss_utils.py` defines `LOSS_MAPPING`, a dict from a loss-type string to a loss function. `PreTrainedModel.__init__` derives the loss type from the class name, matched against the mapping keys with a regex, and `PreTrainedModel.loss_function` returns `LOSS_MAPPING[loss_type]`. An unknown type falls back to `ForCausalLMLoss` with a warning. §02 covers the model side.

The shared losses in `loss_utils.py` are `fixed_cross_entropy`, `ForCausalLMLoss`, `ForMaskedLMLoss`, `ForSequenceClassificationLoss`, `ForQuestionAnsweringLoss`, `ForTokenClassification` and `ForSemanticSegmentationLoss`.

The mapping, by model family:

- `ForCTC` → `loss_ctc.ForCTCLoss` → `Wav2Vec2ForCTC`, `HubertForCTC`, and other CTC heads.
- `ForObjectDetection`, `ForSegmentation` → `loss_for_object_detection.py` → the base DETR-style losses.
- `DeformableDetrForObjectDetection`, `ConditionalDetrForObjectDetection`, `DabDetrForObjectDetection` → `loss_deformable_detr.py`.
- `GroundingDinoForObjectDetection`, `MMGroundingDinoForObjectDetection` → `loss_grounding_dino.py`.
- `RTDetrForObjectDetection`, `RTDetrV2ForObjectDetection` → `loss_rt_detr.py`.
- `DFineForObjectDetection` → `loss_d_fine.py`.
- `Deimv2ForObjectDetection` → `loss_deimv2.py`.
- `LwDetrForObjectDetection`, `RfDetrForObjectDetection` → `loss_lw_detr.py`.
- `RfDetrForInstanceSegmentation` → `loss_rf_detr.py`.
- `PocketTTSForConditionalGeneration`, `GradiumPhononTTSForConditionalGeneration` → `loss_lsd.py`.
- `ParakeetForRNNT` → `loss_rnnt.py`, `ParakeetForTDT` → `loss_tdt.py`.
- `WeatherNext2ForWeatherForecasting` → `loss_weathernext2.py`.
- `JevForDecision` → `loss_jev.py`.
- `ForCausalLM`, `ForConditionalGeneration` → `ForCausalLMLoss`. Most decoder-only language models land here, and so do encoder-decoder models via `ForConditionalGeneration`. `CsmForConditionalGeneration` is listed explicitly.
- `ForMaskedLM` → `ForMaskedLMLoss` → `DiaForConditionalGeneration`, `T5GemmaForConditionalGeneration`, `T5Gemma2ForConditionalGeneration` (they set `loss_type = "ForMaskedLM"` explicitly).
- `ForSequenceClassification`, `ForImageClassification`, `ForVideoClassification`, `ForAudioClassification` → the same classification loss.

## Key data structures

### Main classes

| name | where | main fields | meaning |
| --- | --- | --- | --- |
| `TrainingArguments` | `training_args.py` | `output_dir`, `per_device_train_batch_size`, `gradient_accumulation_steps`, `learning_rate`, `num_train_epochs`, `max_steps`, `optim`, `lr_scheduler_type`, `fp16`, `bf16`, `save_strategy`, `eval_strategy`, `logging_strategy`, `deepspeed`, `fsdp` | Every setting of a run. |
| `Trainer` | `trainer.py` | `model`, `args`, `optimizer`, `lr_scheduler`, `accelerator`, `state`, `control`, `callback_handler`, `train_dataset`, `eval_dataset`, `data_collator`, `processing_class` | The training engine. |
| `TrainerState` | `trainer_callback.py` | `epoch`, `global_step`, `max_steps`, `logging_steps`, `eval_steps`, `save_steps`, `log_history`, `best_metric`, `best_model_checkpoint`, `is_hyper_param_search` | Saved progress, written to `trainer_state.json`. |
| `TrainerControl` | `trainer_callback.py` | `should_training_stop`, `should_epoch_stop`, `should_save`, `should_evaluate`, `should_log` | Flags that steer the loop. |
| `TrainerCallback` | `trainer_callback.py` | one method per event | Hook into the loop. |
| `CallbackHandler` | `trainer_callback.py` | `callbacks`, `model`, `processing_class`, `optimizer`, `lr_scheduler`, `train_dataloader`, `eval_dataloader` | Calls every callback for an event. |
| `OptimizerContext` | `trainer_optimizer.py` | `args`, `model`, `optimizer_kwargs`, `adam_kwargs`, `optim_args` | Input to each optimizer handler. |
| `AcceleratorConfig` | `trainer_pt_utils.py` | `split_batches`, `dispatch_batches`, `even_batches`, `use_seedable_sampler`, `gradient_accumulation_kwargs`, `non_blocking`, `use_configured_state` | The subset of accelerate settings that `TrainingArguments` exposes. |
| `EvalLoopContainer` | `trainer_pt_utils.py` | `do_nested_concat`, `padding_index`, `tensors`, `arrays` | Collects eval tensors and moves them to CPU. |

### Outputs and small helpers

| name | where | fields | meaning |
| --- | --- | --- | --- |
| `EvalPrediction` | `trainer_utils.py` | `predictions`, `label_ids`, `inputs`, `losses` | Input to `compute_metrics`. |
| `EvalLoopOutput` | `trainer_utils.py` | `predictions`, `label_ids`, `metrics`, `num_samples` | Return of `evaluation_loop`. |
| `PredictionOutput` | `trainer_utils.py` | `predictions`, `label_ids`, `metrics` | Return of `predict`. |
| `TrainOutput` | `trainer_utils.py` | `global_step`, `training_loss`, `metrics` | Return of `train`. |
| `BestRun` | `trainer_utils.py` | `run_id`, `objective`, `hyperparameters` | Return of hyperparameter search. |
| `SchedulerType` | `trainer_utils.py` | `LINEAR`, `COSINE`, `COSINE_WITH_RESTARTS`, `POLYNOMIAL`, `CONSTANT`, `CONSTANT_WITH_WARMUP`, `INVERSE_SQRT`, `REDUCE_ON_PLATEAU`, `COSINE_WITH_MIN_LR`, `COSINE_WARMUP_WITH_MIN_LR`, `WARMUP_STABLE_DECAY`, `GREEDY` | Learning-rate schedule names. |
| `IntervalStrategy` | `trainer_utils.py` | `NO`, `STEPS`, `EPOCH` | Logging and evaluation strategy. |
| `SaveStrategy` | `trainer_utils.py` | `NO`, `STEPS`, `EPOCH`, `BEST` | Checkpoint strategy. |
| `HubStrategy` | `trainer_utils.py` | `END`, `EVERY_SAVE`, `CHECKPOINT`, `ALL_CHECKPOINTS` | When to push to the hub. |
| `HPSearchBackend` | `trainer_utils.py` | `OPTUNA`, `RAY`, `WANDB` | Hyperparameter search backend. |

## Pseudocode

Simplified. The real code is in `trainer.py`.

```python
# Trainer._run_epoch, simplified
def _run_epoch(...):
    step = -1
    remainder = steps_in_epoch % gradient_accumulation_steps or gradient_accumulation_steps

    for update_step in range(num_update_steps_per_epoch):
        num_batches = remainder if update_step == last_update_step else gradient_accumulation_steps
        batch_samples, num_items = get_batch_samples(epoch_iterator, num_batches, device)
        current_gradient_accumulation_steps = len(batch_samples)

        for i, inputs in enumerate(batch_samples):
            step += 1
            do_sync_step = (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == steps_in_epoch
            accelerator.gradient_state._set_sync_gradients(do_sync_step)

            sync_ctx = nullcontext if do_sync_step else partial(accelerator.no_sync, model=model)
            with sync_ctx():
                tr_loss_step = training_step(model, inputs, num_items)

            tr_loss += tr_loss_step

            if do_sync_step:
                grad_norm = clip_grad_norm(model) if max_grad_norm > 0 else None
                optimizer.step()
                learning_rate = get_learning_rate()
                if not accelerator.optimizer_step_was_skipped:
                    if not isinstance(lr_scheduler, (ReduceLROnPlateau, GreedyLR)):
                        lr_scheduler.step()
                model.zero_grad()
                state.global_step += 1
                state.epoch = epoch + (step + 1) / steps_in_epoch
                maybe_log_save_evaluate(tr_loss, grad_norm, model, ...)
            else:
                callback_handler.on_substep_end(...)

            if control.should_epoch_stop or control.should_training_stop:
                break
```

```python
# Loss scaling, simplified
def _get_num_items_in_batch(batch_samples, device):
    labels = [b["shift_labels"] if "shift_labels" in b
              else b["labels"][..., 1:] if loss_shifts_labels
              else b["labels"]
              for b in batch_samples]
    n = sum(l.ne(-100).sum() for l in labels)
    if average_tokens_across_devices and world_size > 1:
        n = accelerator.gather(n.to(device)).sum()
    return n / (tp_size * cp_size * sp_size)

def fixed_cross_entropy(logits, labels, num_items_in_batch=None):
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = cross_entropy(logits, labels, ignore_index=-100, reduction=reduction)
    return loss / num_items_in_batch if reduction == "sum" else loss

def training_step(model, inputs, num_items):
    with compute_loss_context_manager():
        loss = compute_loss(model, inputs, num_items_in_batch=num_items)
    if not loss_is_scaled_for_ga:
        loss = loss / current_gradient_accumulation_steps
    accelerator.backward(loss)
    return loss.detach()
```

```python
# Evaluation, simplified
def evaluate(eval_dataset=None):
    metrics = {}
    for name, dataset in eval_datasets.items():
        metrics.update(evaluate(dataset, metric_key_prefix=f"eval_{name}"))

    dataloader = get_eval_dataloader(eval_dataset)
    out = evaluation_loop(dataloader, description="Evaluation")

    out.metrics.update(speed_metrics("eval", start_time,
                                    num_samples=out.num_samples,
                                    num_steps=ceil(out.num_samples / total_batch_size)))
    log(out.metrics)
    control = callback_handler.on_evaluate(args, state, control, out.metrics)
    return out.metrics
```

## Knobs

| knob | default | where read | effect |
| --- | --- | --- | --- |
| `output_dir` | `trainer_output` | `TrainingArguments.__post_init__`, `_save`, `_save_checkpoint` | Where checkpoints and logs go. |
| `per_device_train_batch_size` | 8 | `train_batch_size`, `_get_dataloader` | Micro-batch size per device. |
| `gradient_accumulation_steps` | 1 | `_run_epoch`, `set_initial_training_values` | Micro-batches per optimizer step. |
| `num_train_epochs` | 3.0 | `set_initial_training_values` | Number of passes over the data. |
| `max_steps` | -1 | `set_initial_training_values` | Overrides the epoch count when positive. |
| `learning_rate` | 5e-5 | `create_optimizer` | Initial learning rate. |
| `optim` | `adamw_torch_fused` or `adamw_torch` | `get_optimizer_cls_and_kwargs` | Optimizer handler. |
| `optim_args` | `None` | `_parse_optim_args` | Extra optimizer arguments, as `k=v,k=v`. |
| `lr_scheduler_type` | `linear` | `create_scheduler`, `get_scheduler` | Learning-rate schedule. |
| `warmup_steps` | 0 | `get_warmup_steps` | Warmup steps, or a ratio when below 1. |
| `weight_decay` | 0.0 | `create_optimizer` | Decay for non-bias, non-norm parameters. |
| `max_grad_norm` | 1.0 | `_run_epoch`, `_clip_grad_norm` | Gradient clipping. 0 disables it. |
| `fp16`, `bf16` | `False` | `__post_init__`, `_build_accelerator_args` | Mixed precision. Only one may be true. |
| `tf32` | `None` | `__post_init__` | TF32 matmul mode. |
| `logging_strategy`, `logging_steps` | `steps`, 500 | `DefaultFlowCallback` | When to log. |
| `eval_strategy`, `eval_steps`, `eval_delay` | `no`, `None`, 0 | `DefaultFlowCallback` | When to evaluate. |
| `save_strategy`, `save_steps`, `save_total_limit` | `steps`, 500, `None` | `DefaultFlowCallback`, `_save_checkpoint` | When to save and how many to keep. |
| `load_best_model_at_end` | `False` | `_validate_args`, `_load_best_model` | Reload the best checkpoint at the end. |
| `metric_for_best_model` | `None` | `_determine_best_metric` | Metric used to pick the best model. |
| `push_to_hub`, `hub_strategy` | `False`, `every_save` | `init_hf_repo`, `_push_from_checkpoint` | Upload checkpoints. |
| `deepspeed`, `fsdp`, `fsdp_config` | `None` | `__post_init__`, `create_accelerator_and_postprocess` | Distributed backends. |
| `torch_compile` | `False` | `_build_accelerator_args` | Compile the model through accelerate. |
| `activation_checkpointing` | `False` | `train` | Trade compute for memory. |
| `auto_find_batch_size` | `False` | `find_executable_batch_size` | Retry with a smaller batch after OOM. |
| `average_tokens_across_devices` | `True` | `_get_num_items_in_batch` | All-reduce the token count for an exact loss. |
| `enable_jit_checkpoint` | `False` | `Trainer.__init__` | Add `JITCheckpointCallback`. |
| `use_liger_kernel` | `False` | `train` | Replace some model layers with Liger kernels. |
| `seed`, `full_determinism` | 42, `False` | `Trainer.__init__` | Reproducibility. |

Environment variables read by this subsystem:

- `ACCELERATE_MIXED_PRECISION` in `TrainingArguments.__post_init__`.
- `ACCELERATE_USE_DEEPSPEED` in `__post_init__` and `_setup_devices`.
- `ACCELERATE_USE_CPU` and `ACCELERATE_TORCH_DEVICE` in `_setup_devices`.
- `ACCELERATE_DYNAMO_BACKEND` and `ACCELERATE_DYNAMO_MODE` when accelerate is older than 1.2.0.

## How it connects

- **§01 Entrypoints and configuration.** `TrainingArguments` and `Seq2SeqTrainingArguments` are dataclasses parsed by `hf_argparser.HfArgumentParser`. The lazy import table in `__init__.py` exposes all the classes here.
- **§02 PreTrainedModel and the modeling core.** `Trainer` calls `model(**inputs)`, reads `accepts_loss_kwargs`, `loss_type`, `loss_function`, `can_return_loss` and `save_pretrained`. `LOSS_MAPPING` lives in `loss/` but is consumed by `modeling_utils.py`.
- **§04 Auto classes.** `Trainer` uses `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES` and `MODEL_MAPPING_NAMES`.
- **§05 Attention and masks.** `use_cache` is set on the config from `TrainingArguments`; attention implementations affect memory during training.
- **§07 Tokenizers and §08 Processors.** `processing_class`, `DataCollatorWithPadding` and `save_pretrained` of the tokenizer or processor.
- **§09 Generation and §10 Decoding.** `Seq2SeqTrainer.prediction_step` calls `model.generate`.
- **§11 KV caches.** `use_cache` and the cache outputs that `prediction_step` ignores through `keys_to_ignore_at_inference`.
- **§13 Quantization and integrations.** `validate_quantization_for_training`, bitsandbytes, DeepSpeed and FSDP integration helpers.
- **§14 Pipelines, CLI, distributed, exporters.** The `distributed/` package, integration code, and the launcher side.
- **§15 Source tree.** Where every file here sits in the repository.

## Not confirmed

- A `TrainerOptimizer` class is sometimes assumed to exist. No such class exists at commit 810061e. The code is `OptimizerContext` plus handler functions in `trainer_optimizer.py`. The name is a label, not a real symbol.
- The `TrainingArguments` docstring lists `"adamw_hf"` as a common optimizer, but `OptimizerNames` has no `ADAMW_HF` member. The docstring looks stale.
- I did not run training on real hardware. Claims about memory, speed and OOM retries come from reading the code.
- The exact internal behavior of `accelerate.Accelerator.prepare`, `no_sync`, autocast and `find_executable_batch_size` lives in the accelerate package, not in this clone.
- The model-family list for `LOSS_MAPPING` comes from class-name searches in `models/*/modeling_*.py`. I checked the named classes, but not every one of the many model files.
- Hyperparameter search needs optuna, ray or wandb installed. I read the code but did not run a search.
- JIT checkpointing on a real SIGTERM was read, not executed. The `checkpoint-is-incomplete.txt` sentinel is written and removed, but nothing in this package reads it, so the resume side is unconfirmed.
- The `Adafactor` docstring says it is a drop-in replacement for the fairseq implementation. I did not compare the two.
