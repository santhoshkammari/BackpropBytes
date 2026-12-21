# 01. Entry points and the training loop

> Scope: `pretrain_gpt.py`, `pretrain_vlm.py`, `pretrain_hybrid.py`, `train_rl.py`, `megatron/training/training.py`, `megatron/training/initialize.py`, `megatron/training/global_vars.py`, `megatron/training/state.py`, `megatron/training/arguments.py`, `megatron/training/config/`, `megatron/training/datasets/providers.py`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    A["python pretrain_gpt.py"] --> B["parse_and_validate_args()"]
    B --> C["gpt_config_from_args() and pretrain_cfg_container_from_args()"]
    C --> D["set_run_config(full_config)"]
    D --> E["pretrain(cfg, dataset_provider, forward_step, loss_func)"]
    E --> F["initialize_megatron()"]
    F --> G["_initialize_distributed(): torch.distributed + parallel_state"]
    G --> H["setup_model_and_optimizer()"]
    H --> I["build_train_valid_test_datasets()"]
    I --> J["train()"]
    J --> K["for each iteration: train_step()"]
    K --> L["forward_backward_func(): schedule"]
    L --> M["forward_step(): model(batch)"]
    K --> N["optimizer.step() and opt_param_scheduler.step()"]
    K --> O["save_checkpoint_and_time()"]
    J --> P["evaluate_and_print_results()"]
```

The entry script is thin. It parses arguments, builds one typed config object, and calls `pretrain()`.
`pretrain()` in `megatron/training/training.py` is the whole program: it initializes the distributed state, builds the model, optimizer and data, then calls `train()`.
`train()` is a loop. Each pass calls `train_step()`, which runs one forward and backward over all micro-batches, then one optimizer step.
The schedule that runs the micro-batches comes from `megatron/core/pipeline_parallel`.

## What this part does

This part turns a command line into a running training job.

**Inputs:**
- A Python entry script (`pretrain_gpt.py`, `pretrain_hybrid.py`, `pretrain_vlm.py`, `train_rl.py`).
- Command-line flags, or a YAML file, or both. `parse_and_validate_args()` reads them.
- A GPU cluster, already launched by `torchrun` or a scheduler. Environment variables (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, `MASTER_PORT`) describe the job.

**Outputs:**
- Process groups for every parallelism axis (section 02).
- A model, an optimizer, and a learning-rate scheduler.
- Train, validation and test data iterators.
- Checkpoints, logs and a final exit code.

The important design fact: the training script is an *example*. `megatron/core` is the library. The script decides the model shape with a builder function (`gpt_builder` in `gpt_builders.py`), the library provides the training engine.

## File map

| Path | What it is |
| - | - |
| `pretrain_gpt.py` | GPT pretraining and SFT entry. Defines `forward_step`, `get_batch`, the dataset provider, and the `__main__` block. |
| `pretrain_hybrid.py` | Entry for hybrid models (transformer layers mixed with state-space layers). |
| `pretrain_vlm.py` | Entry for vision-language models. Uses `forward_steps/vlm_step.py`. |
| `train_rl.py` | Entry for reinforcement-learning runs. |
| `gpt_builders.py` | `gpt_builder()`: builds the GPT model config and the `GPTModel` from the run config. |
| `megatron/training/training.py` | `pretrain()`, `train()`, `train_step()`, `evaluate()`, `setup_model_and_optimizer()`, `save_checkpoint_and_time()`. |
| `megatron/training/initialize.py` | `initialize_megatron()`, `_initialize_distributed()`, seed setup, TP communicator setup, C++ helper build. |
| `megatron/training/arguments.py` | `parse_and_validate_args()` and the argparse definition of every flag. |
| `megatron/training/global_vars.py` | Process-wide singletons: args, tokenizer, timers, and the run config. |
| `megatron/training/state.py` | `TrainState`: iteration, samples consumed, FLOPs, and other counters saved in checkpoints. |
| `megatron/training/config/` | Typed dataclasses for the run: `PretrainConfigContainer`, `TrainingConfig`, `DataConfig`, `CheckpointConfig`, `SchedulerConfig`, and more. |
| `megatron/training/forward_steps/llm_step.py` | `forward_step` for a language model: get a batch, call the model, return the loss function. |
| `megatron/training/datasets/providers.py` | `build_gpt_datasets()`: builds the three datasets on the ranks that need them. |

## How it works, step by step

### 1. From flags to one typed config

`pretrain_gpt.py` calls `parse_and_validate_args()` (`megatron/training/arguments.py`). This function defines the argparse flags, applies defaults, and validates combinations (for example, that pipeline size divides the world size).

Then it calls three helpers from `megatron/training/argument_utils.py`:

- `gpt_config_from_args(args, vocab_size_from_tokenizer=True)` builds the transformer model config (`TransformerConfig`).
- `gpt_data_config_from_args(args)` builds the data config.
- `pretrain_cfg_container_from_args(args, model_cfg, data_cfg=...)` wraps everything in a `PretrainConfigContainer`.

The container is stored once with `set_run_config(full_config)` (`megatron/training/global_vars.py`). Every later stage reads it with `get_run_config()`. This is the modern path: settings are moving from the huge `args` namespace into typed dataclasses in `megatron/training/config/`. The code says it plainly: "Temporary args/config duplication during the training-loop refactor: migrated settings use config; remaining settings still use legacy args."

### 2. pretrain(): the whole program

`pretrain()` (`training.py`, line 1407) follows this order:

1. `initialize_megatron(...)`.
2. Build the model, optimizer and learning-rate scheduler: `setup_model_and_optimizer()`.
3. Load a checkpoint if one is configured (autoresume).
4. Build the datasets with the provider function.
5. Print the number of parameters and the FLOPs estimate.
6. Call `train()`.

`initialize_megatron()` (`initialize.py`, line 76) does the following, in order:

| Step | Code | Effect |
| - | - | - |
| 1 | `cfg.finalize()` | Fill defaults and validate the typed config. |
| 2 | `initialize_runtime_services(...)` | Set up logging, tokenizer and other process services. |
| 3 | `setup_logging()` | Log level and format. |
| 4 | `initialize_rerun_state_machine(...)` | The machine that can rerun a step when a NaN or an overflow appears. |
| 5 | `enable_batch_invariant_mode(...)` | Optional bitwise-reproducible kernels. |
| 6 | `tuning.install(...)` | Triton autotune policy before any kernel runs. |
| 7 | `_initialize_distributed(...)` | `torch.distributed.init_process_group`, then build every process group. |
| 8 | `_set_random_seed(...)` | One seed per parallelism group, tracked by the CUDA RNG tracker. |
| 9 | `_init_autoresume()` | Find the latest checkpoint. |
| 10 | `_compile_dependencies()` | Build the C++ dataset helpers if needed. |
| 11 | `_initialize_tp_communicators(...)` | Optional TP communication overlap with Transformer Engine user buffers. |

### 3. The data provider

`train_valid_test_datasets_provider()` in `pretrain_gpt.py` is a thin wrapper around `build_gpt_datasets()` (`training/datasets/providers.py`). It is shared with the hybrid and VLM entries. The provider returns `(train, valid, test)` datasets. Only some ranks build them: `is_dataset_built_on_rank` decides, so that the data is not built on every pipeline rank.

### 4. train_step(): one iteration

`train_step()` (`training.py`, line 3237) is the heart of one iteration:

1. Zero the gradient buffers: `model_chunk.zero_grad_buffer()` and `optimizer.zero_grad()`.
2. If sequence packing is on, `wrap_data_iterator()` turns the iterator into one that yields packed batches, and records the real token counts for FLOPs.
3. Run `forward_backward_func(...)`. That is the pipeline schedule (section 04). It calls the `forward_step_func` for each micro-batch, in the order the schedule decides.
4. Run `optimizer.step()`. This returns `update_successful`, `grad_norm` and `num_zeros_in_grad`.
5. Optionally clip query and key weights (`clip_qk`) for the MuonClip optimizer.
6. Reduce `grad_norm` and the zero count across the model-parallel group, so every rank logs the same number.
7. If the step was not skipped, `opt_param_scheduler.step(increment=...)`. The increment can be in samples, not only iterations.
8. Reduce and average the losses over micro-batches on the last pipeline stage.

The schedule is chosen by `_get_forward_backward_func()` (line 4719): `get_forward_backward_func(pp_size=..., vp_size=...)` for a single model, or a cross-grid schedule for a multi-module collection.

### 5. train(): the outer loop

`train()` (line 4749) prepares the loop:

- Sets `config.no_sync_func` and `config.grad_sync_func` for DDP overlap (section 05).
- Sets `config.finalize_model_grads_func = finalize_model_grads`.
- Wraps `forward_backward_func` with `FullCudaGraphWrapper` when `cuda_graph_impl == "full_iteration"` (section 13).
- Wraps it with `PagedStashRunner` when a MoE expert-rank capacity factor is set (section 09).

Each loop pass then does:

1. `update_num_microbatches(...)`: the number of micro-batches can change with the global batch size schedule.
2. CUDA graph capture at the warmup boundary (once).
3. `next_train_iterator(iteration, iterator)`: a hook that can replace the data iterator, used by RL rollout.
4. `train_step(...)`.
5. On eval intervals: `evaluate_and_print_results(...)`.
6. On save intervals or a failure: `save_checkpoint_and_time(...)`.
7. Logging: `training_log(...)` writes loss, grad norm, learning rate, throughput, and memory.

The loop exits on `train_iters`, on a signal (`dist_signal_handler`), or when the rerun state machine asks to stop.

## Key data structures

| Name | Where | Main fields |
| - | - | - |
| `PretrainConfigContainer` | `training/config/container.py` | `model`, `train`, `data`, `optimizer`, `checkpoint`, `scheduler`, `dist`, `rng`, `profiling`, `validation`, `logger`, `rl`, `inference`, `distillation`. |
| `TrainingConfig` | `training/config/training_config.py` | `micro_batch_size`, `global_batch_size`, `train_iters`, `train_samples`, `seq_length`, `eval_interval`, `eval_iters`, `manual_gc`, ... |
| `CheckpointConfig` | `training/config/training_config.py` | `save`, `load`, `save_interval`, `async_save`, `use_persistent_ckpt_worker`, `ckpt_format`, ... |
| `SchedulerConfig` | `training/config/training_config.py` | `lr`, `min_lr`, `lr_decay_style`, `lr_warmup_fraction`, `weight_decay`, `lr_decay_iters`, ... |
| `TrainState` | `training/state.py` | `iteration`, `consumed_train_samples`, `skipped_train_samples`, `num_floating_point_operations_so_far`. |
| `RerunStateMachine` | `core/rerun_state_machine.py` | `current_iteration`, `rerun_mode`, `should_run_forward_backward()`. |

## Pseudocode

Simplified from `pretrain_gpt.py` and `train_step()`:

```python
# pretrain_gpt.py, __main__
args = parse_and_validate_args(args_defaults={"tokenizer_type": "GPT2BPETokenizer"})
full_config = pretrain_cfg_container_from_args(
    args, gpt_config_from_args(args), data_cfg=gpt_data_config_from_args(args))
set_run_config(full_config)
pretrain(full_config, dataset_provider, ModelType.encoder_or_decoder,
         partial(forward_step, loss_func=build_loss_func(full_config)))

# training/training.py, train_step()
for model_chunk in model:
    model_chunk.zero_grad_buffer()
optimizer.zero_grad()
losses = forward_backward_func(          # pipeline schedule
    forward_step_func=forward_step_func,
    data_iterator=data_iterator,
    model=model,
    num_microbatches=get_num_microbatches(),
    forward_only=forward_only,
    pg_collection=pg_collection)
update_ok, grad_norm, num_zeros = optimizer.step()
if update_ok:
    opt_param_scheduler.step(increment=samples_seen)
else:
    skipped_iter = 1                      # e.g. fp16 overflow
grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm, group=mp_group)
loss = average_over_microbatches(losses)
```

## Knobs

| Knob | Where it is read | Meaning |
| - | - | - |
| `--train-iters`, `--train-samples` | `TrainingConfig` | How many steps or samples to train. |
| `--micro-batch-size`, `--global-batch-size` | `TrainingConfig` | Batch sizes; micro-batches per step = global / (micro × data-parallel size). |
| `--seq-length` | `TransformerConfig.max_seq_length_per_sample` | Sequence length per sample. |
| `--lr`, `--min-lr`, `--lr-decay-style`, `--lr-warmup-fraction` | `SchedulerConfig` | Learning-rate schedule. |
| `--save`, `--load`, `--save-interval` | `CheckpointConfig` | Checkpoint directory and period. |
| `--eval-interval`, `--eval-iters` | `TrainingConfig` | Validation period and size. |
| `--tensor-model-parallel-size`, `--pipeline-model-parallel-size`, `--context-parallel-size`, `--expert-model-parallel-size` | `TransformerConfig` | Parallelism degrees (section 02). |
| `--num-layers`, `--hidden-size`, `--num-attention-heads`, `--ffn-hidden-size` | `TransformerConfig` | Model shape. |
| `--cuda-graph-impl`, `--cuda-graph-warmup-steps` | `TransformerConfig` | CUDA graph capture (section 13). |
| `--async-save` | `CheckpointConfig` | Save without blocking the loop (section 12). |

## How it connects

- **Gets from §02:** the process groups. The loop's `pg_collection` decides the schedule and the reductions.
- **Gives to §04:** `forward_backward_func`, built from `get_forward_backward_func()`.
- **Gets from §05:** DDP and FSDP hook functions (`no_sync_func`, `grad_sync_func`, `param_sync_func`).
- **Gets from §10:** the optimizer and the `opt_param_scheduler`.
- **Gets from §11:** the train/valid/test iterators.
- **Gets from §12:** `save_checkpoint_and_time()`, autoresume, and the exit code.

## Not confirmed

- I did not trace every branch of `pretrain()` (it is about 1300 lines). The order above is confirmed from the top of the function and the loop; the exact position of some optional hooks (fault injection, straggler detection) is only sampled.
