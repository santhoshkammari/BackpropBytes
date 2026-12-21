# 04. SFT: supervised fine-tuning

> Scope: `trl/trainer/sft_trainer.py`, `trl/trainer/sft_config.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    IN["model, SFTConfig, train_dataset, processing_class, peft_config, quantization_config"] --> INIT["SFTTrainer.__init__"]
    INIT --> M["load the model: create_model_from_path() or a given model"]
    INIT --> T["tokenizer or processor, eos token, chat template"]
    INIT --> P["PEFT adapter, padding-free decision, collator"]
    INIT --> D["_prepare_dataset(): tokenize, mask, truncate, pack"]
    D --> S["super().__init__(): transformers.Trainer"]
    S --> F["add_fused_lm_head(): log_probs, entropy, is_top1"]
    F --> LOOP["training loop"]
    LOOP --> TS["training_step(): optional activation offloading"]
    TS --> CL["compute_loss(): fused forward, per-token loss, metrics"]
    CL --> LOG["log(): entropy, mean_token_accuracy, num_tokens, aux_loss"]
```

SFT is the simplest trainer on paper: train the model to predict the next token on a dataset of good text. In TRL it is also the one that handles the most input shapes: plain text, conversations, prompt-completion pairs, images, packed sequences and padding-free batches.

## What this part does

`SFTTrainer` takes any dataset of demonstrations and fine-tunes a causal language model on it.

Inputs:
- a model (an object, or a path/id string),
- `SFTConfig` (a `_BaseConfig` with SFT fields),
- a train dataset and an optional eval dataset,
- a tokenizer or VLM processor,
- optional PEFT and quantization configs.

Outputs:
- a trained model and its checkpoints, each with a model card,
- metrics per step: `loss`, `entropy`, `mean_token_accuracy`, `num_tokens`, and `aux_loss` for MoE models.

The trainer decides, from the dataset shape, what "the loss" means: the full sequence, the completion only, or the assistant turns only.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/trainer/sft_config.py` | 357 | `SFTConfig`: model, data and training fields, plus deprecated ones. |
| `trl/trainer/sft_trainer.py` (collators) | 93-580 | `DataCollatorForLanguageModeling`, `DataCollatorForVisionLanguageModeling`. |
| `trl/trainer/sft_trainer.py` (`SFTTrainer`) | 580-1881 | The trainer: `__init__`, `_prepare_dataset`, `evaluate`, `compute_loss`, `prediction_step`, `training_step`, `log`, `_save_checkpoint`. |

## How it works, step by step

### 1. The config

`SFTConfig` adds these fields to `_BaseConfig`:

| Group | Fields |
| - | - |
| Model | `model_init_kwargs`, `trust_remote_code`, `router_aux_loss_coef`, `chat_template_path` |
| Data | `dataset_text_field="text"`, `dataset_kwargs`, `dataset_num_proc`, `eos_token`, `max_length=1024`, `truncation_mode="keep_start"`, `shuffle_dataset`, `packing`, `packing_strategy="bfd"`, `padding_free`, `pad_to_multiple_of="auto"`, `eval_packing` |
| Training | `learning_rate=2e-5`, `completion_only_loss`, `assistant_only_loss=False`, `loss_type="nll"`, `activation_offloading=False` |
| Deprecated | `pad_token` |

`__post_init__` resolves `pad_to_multiple_of`: a string other than `"auto"` becomes an int or None; `"auto"` becomes 128 on Neuron, and stays `"auto"` for cuDNN SDPA on Hopper/Blackwell GPUs (where the trainer later resolves it), else None. It also warns about and rewrites the deprecated `loss_type="chunked_nll"`, `pad_token`, `truncation_mode="keep_end"` and `packing_strategy="bfd-requeue"` (renamed `bfd_split`).

### 2. `__init__`: everything is checked before the base class runs

`SFTTrainer.__init__` runs a long sequence of decisions. The order matters:

1. **Args.** If `args` is None it builds `SFTConfig("<model>-SFT")`. If it is a plain `TrainingArguments`, it converts it through `to_dict()` (and keeps `hub_token`).
2. **Dataset type.** It must be a `Dataset` or an `IterableDataset`. For a streaming dataset, `accelerator_config.dispatch_batches` is forced to False.
3. **Model.** `set_seed(args.seed)` runs first, because PEFT initializes adapter weights randomly and must get the same seed. A string model is loaded with `create_model_from_path`, with `quantization_config` merged in, `device_map=None` for multi-GPU/DeepSpeed, and `trust_remote_code` defaulted from the config.
4. **Processing class.** If none was given, use `AutoProcessor` when `model_accepts_images(model)`, else `AutoTokenizer`.
5. **EOS.** `args.eos_token` must exist in the vocabulary. It is set on the tokenizer, the model config, and appended to the generation config's list.
6. **Chat template.** A `.jinja`/`.j2` path is read as text. Any other path goes through `clone_chat_template`, and for a VLM the processor gets the tokenizer's template too.
7. **Vision detection.** If the first example has an `image`/`images` key, the dataset is visual. Then it rejects incompatible options: packing, padding-free, `keep_end` truncation, assistant-only loss before Transformers 5.18, and FlashAttention for models that need bidirectional attention over image tokens. It also sets `ddp_find_unused_parameters=True` when the vision tower may get no gradient.
8. **PEFT.** It builds the adapter with `get_peft_model`. It handles added chat-template tokens (`trainable_token_indices`, `modules_to_save=['lm_head']`), a ZeRO-3 dtype mismatch (`autocast_adapter_dtype=False`), and known Transformers 5 + PEFT MoE gaps (peft < 0.19 for routed experts, peft 0.19-0.21 for dense/shared experts).
9. **Gradient checkpointing.** With PEFT + ZeRO-3 on DeepSpeed < 0.19.3, `use_reentrant` is forced to True. Reentrant checkpointing enables input gradients.
10. **QLoRA bf16.** Adapter weights are cast to bf16 (except the DoRA magnitude vector).
11. **Collator.** `padding_free` is turned on automatically for BFD packing on models with recurrent/convolutional layers, because their varlen kernels take one row. A custom collator is rejected in padding-free or BFD mode. The default collator is the VLM one for image datasets, the LM one otherwise. Padding token: `args.pad_token` or `tokenizer.pad_token` or `eos`.
12. **Assistant-only loss.** If on, it swaps in a training template with `{% generation %}` markers (`get_training_chat_template(..., require_prefix_preservation=False)`) and warns when the template leaves the end-of-turn token out of the mask. It also adds the end-of-turn token to the generation config's stop tokens.
13. **completion_only_loss.** Unset means True for prompt-completion datasets, False otherwise.
14. **Dataset preparation.** `_prepare_dataset` runs for train and eval, unless `skip_prepare_dataset` is set or the dataset is visual.
15. **Loss checks.** `dft` with `compute_loss_func` is an error. `compute_loss_func` and label smoothing are deprecated because they need the full logits. A PEFT adapter on `lm_head` is rejected, since the fused head reads `lm_head.weight` directly.
16. **Selective activation checkpointing.** `gradient_checkpointing_kwargs={'selective': True}` is a TRL-only key. It requires non-reentrant checkpointing and calls `enable_selective_activation_checkpointing(model)` before `super().__init__()`.
17. **`super().__init__()`** (the Transformers `Trainer`).
18. **After the base class.** It rejects `nn.DataParallel` (several GPUs in one process without a launcher), disables Liger's fused cross-entropy (it would replace the forward the fused head patches), calls `add_fused_lm_head(..., outputs=("log_probs", "entropy", "is_top1"))`, rejects packing with context parallelism, sets `return_position_ids` for sequence parallelism, rejects unsupported losses with DeepSpeed sequence parallelism, sets up activation offloading, and resolves the MoE auxiliary loss.

### 3. Dataset preparation

`_prepare_dataset(dataset, processing_class, args, packing, formatting_func, dataset_name)` maps functions over the dataset under `global_then_local_main_first()` (the global main writes the cache first, then each node's local main).

- A dataset with a custom `with_transform` is rejected: `map()` would bake a random or stateful transform into the cache.
- Already tokenized (has `input_ids`) → skip to labels.
- `formatting_func` → adds a `text` column.
- ShareGPT format (`from`/`value`) → `maybe_convert_to_chatml`.
- Non-conversational text → append the EOS token to `text` or `completion`.
- **Tokenize** with `tokenize_fn`:
  - prompt-completion: tokenize the prompt (with generation prompt) and the prompt+completion, cut the completion at `common_prefix_length`, build a `completion_mask` (`0` for the prompt, `1` for the completion), and warn once if the prompt is not a prefix.
  - language modeling: conversational → template with `return_assistant_tokens_mask=assistant_only_loss`; text → `tokenizer(text)`.
  - with assistant-only loss, an example with no assistant token raises.
- **Labels**: masks (`completion_mask` when completion-only, `assistant_masks` always) become `-100` where any mask is 0. A dataset that already has `labels` keeps them.
- **Truncate** to `max_length` (unless packing), then filter out examples whose labels are all `-100`.
- **Pack** with `pack_dataset(dataset.select_columns(["input_ids", "labels"]), max_length, strategy)` after an optional shuffle. Packing adds `seq_lengths`.

### 4. The collators

`DataCollatorForLanguageModeling`:
- pads `input_ids` and `labels` (`-100` padding), right side, optionally to a multiple;
- in normal mode it returns an `attention_mask`;
- in padding-free or packed mode it returns `position_ids` (restarted at each packed sequence), `cu_seq_lens_q/k`, `max_length_q/k` and `seq_idx`, and sets labels at position 0 of every sequence (the padding) to `-100`. The cumulative lengths are padded with empty sequences to a multiple of 16, so a compiled model sees fewer shapes.

`DataCollatorForVisionLanguageModeling` does the image work on the fly (pixel values, `image_grid_thw`, ...) because converting images up front is too disk-heavy. It has a language-modeling path and a prompt-completion path.

```mermaid
flowchart LR
    B["batch of tokenized rows"] --> M{"padding_free or packed?"}
    M -->|"no"| P["right pad input_ids and labels, build attention_mask"]
    M -->|"yes"| PF["concatenate the rows, no padding"]
    PF --> POS["position_ids restart at each sequence"]
    PF --> CU["cu_seq_lens_q/k, max_length_q/k, seq_idx"]
    P --> T["model forward"]
    POS --> T
    CU --> T
    T --> L["fused_lm_head: log_probs, entropy, is_top1, label_mask"]
```

### 5. The loss

`compute_loss` never builds full logits in the normal path:

```python
outputs = model(**inputs, fused_lm_head=True)     # log_probs, entropy, is_top1, label_mask
per_token_loss = -outputs.log_probs               # 0 on ignored positions
if loss_type == "dft":
    per_token_loss = per_token_loss * outputs.log_probs.exp().detach()   # Dynamic Fine-Tuning
num_tokens = outputs.label_mask.sum() if num_items_in_batch is None else num_items_in_batch
loss = per_token_loss.sum() / num_tokens.clamp(min=1)
```

Details:
- `use_cache=False` is set, because the KV cache conflicts with gradient checkpointing.
- For MoE models with an auxiliary loss, `output_router_logits=True` is passed and `router_aux_loss_coef * aux_loss` is added, divided by the accumulation steps when `num_items_in_batch` is set.
- `average_tokens_across_devices` multiplies the loss by `num_processes / tp_size`, matching `Trainer`'s token averaging.
- If `compute_loss_func` or label smoothing is used, the loss comes from a full-logits forward and the fused forward runs under `no_grad` only for metrics.
- With DeepSpeed sequence parallelism, the model's own loss is used, because `Trainer` reduces it across ranks.
- Metrics: entropy and top-1 accuracy are gathered across processes and divided by the valid token count; token counts come from `attention_mask` or `position_ids`; tensor-parallel ranks are divided out.

`prediction_step` calls `compute_loss` with `return_outputs=False` when only the loss is needed, because asking for outputs costs an extra forward pass.

`training_step` only wraps the parent in the activation-offloading context. `log()` averages the collected metrics and clears them. `_save_checkpoint` writes the model card before each checkpoint.

## Key data structures

| Structure | File | Main fields / methods |
| - | - | - |
| `SFTConfig` | `sft_config.py` | See the table above; `_VALID_DICT_FIELDS` adds `model_init_kwargs`, `dataset_kwargs`. |
| `DataCollatorForLanguageModeling` | `sft_trainer.py` | `pad_token_id`, `padding_free`, `return_position_ids`, `pad_to_multiple_of`, `return_tensors`; `torch_call()`, `get_position_ids_from_packed_seq_lengths()` |
| `DataCollatorForVisionLanguageModeling` | `sft_trainer.py` | `processor`, `max_length`, `completion_only_loss`, `assistant_only_loss`, `chat_template`; `_collate_language_modeling()`, `_collate_prompt_completion()` |
| `SFTTrainer` | `sft_trainer.py` | `_tokenizer`, `_is_vlm`, `_is_vision_dataset`, `padding_free`, `completion_only_loss`, `chat_template`, `_metrics`, `_total_train_tokens`, `router_aux_loss_coef`, `aux_loss_enabled` |

## Pseudocode

Dataset preparation, simplified from `_prepare_dataset`:

```python
with global_then_local_main_first():
    if formatting_func and not processed:
        dataset = dataset.map(lambda ex: {"text": formatting_func(ex)})
    if not processed:
        if from_value_format(dataset[0]): dataset = dataset.map(maybe_convert_to_chatml)
        if not conversational(dataset[0]): dataset = dataset.map(add_eos)
        dataset = dataset.map(tokenize_fn)      # input_ids + masks
    if "labels" not in columns:
        dataset = dataset.map(build_labels, remove_columns=mask_columns)
    if max_length and not packing:
        dataset = dataset.map(truncate).filter(has_any_label)
    if packing:
        dataset = pack_dataset(dataset.select_columns(["input_ids", "labels"]), max_length, strategy)
```

The loss, simplified:

```python
def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    inputs["use_cache"] = False
    outputs = model(**inputs, fused_lm_head=True)
    per_token = -outputs.log_probs
    if self.args.loss_type == "dft":
        per_token = per_token * outputs.log_probs.exp().detach()
    n = outputs.label_mask.sum() if num_items_in_batch is None else num_items_in_batch
    loss = per_token.sum() / n.clamp(min=1)
    if self.aux_loss_enabled:
        loss = loss + self.router_aux_loss_coef * outputs.aux_loss / accum_steps
    self._metrics[mode]["entropy"].append(...)
    return (loss, outputs) if return_outputs else loss
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `max_length` | `_prepare_dataset`, packing | Truncation length; packed row length. |
| `truncation_mode` | `_prepare_dataset` | `keep_start` only ( `keep_end` deprecated). |
| `packing`, `packing_strategy`, `eval_packing` | `_prepare_dataset` | Pack short rows into `max_length` rows. |
| `padding_free` | collator choice | Flatten the batch into one row for varlen attention. |
| `pad_to_multiple_of` | collator | Bounds compiled shapes (cuDNN SDPA, Neuron). |
| `completion_only_loss` | `_prepare_dataset`, labels | Train only on the completion. |
| `assistant_only_loss` | chat template + masks | Train only on assistant turns. |
| `loss_type` | `compute_loss` | `nll` or `dft`. |
| `activation_offloading` | `training_step` | Offload activations to CPU. |
| `router_aux_loss_coef` | `compute_loss` | MoE load-balancing weight (model default when unset). |
| `chat_template_path` | `__init__` | Clone or read a chat template. |
| `dataset_kwargs = {"skip_prepare_dataset": True}` | `__init__` | Expect a ready dataset with `labels`. |

## How it connects

- **From §01:** the `sft` script parses `SFTConfig`, `ModelConfig`, `ScriptArguments`, `DatasetMixtureConfig`, loads the dataset and builds `SFTTrainer`.
- **From §02:** `_BaseConfig`, `_BaseTrainer`, `pad`, `add_fused_lm_head`, `create_model_from_path`, `get_peft_config`, `global_then_local_main_first`.
- **From §03:** chat templates, `pack_dataset`, `common_prefix_length`, `maybe_convert_to_chatml`.
- **To §15:** the fused LM head and the log-probability kernels are the compute core; the collator's `cu_seq_lens` feeds the varlen attention kernels.
- **To §12:** distillation trainers reuse the SFT data path and collators.

## Not confirmed

- (not confirmed) The exact Transformers API that `outputs.label_mask` and `outputs.is_top1` come from. They are read from the fused head output, whose class is `FusedCausalLMOutput` in `trainer/utils.py`.
- (not confirmed) The full VLM collator behavior for every processor type. Only its two entry paths were read.
- The list of model architectures with non-standard layers (`layer_types`) that force padding-free BFD packing comes from the transformers config; not every architecture was tested here.
