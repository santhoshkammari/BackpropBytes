# Megatron-LM, the whole system: a deep dive from the code

> Source: Megatron-LM `main` at commit abadb1d (`abadb1de0568a5195919db278d3a5b237bce5fd3`, 21 Dec 2026). Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We shallow-cloned the Megatron-LM repo, pinned one commit, and measured every folder.
2. We cut the code into 15 subsystems, each a clear question, and wrote one section per subsystem.
3. Each section was written from the code at that commit, with a file map, the real call path, data structures, pseudocode and knobs.
4. A 16th section builds the full source tree from the same clone.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each keeps its own diagrams, tables and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What Megatron-LM is, in one line

Megatron-LM is NVIDIA's training library for large language models: it splits one model across thousands of GPUs, trains it fast, saves it in a portable format, and now also runs it for inference and post-training.

At this commit the `megatron/` package is 1311 Python files and 495,639 lines; the whole repo is 2885 files and 1,130,599 lines, most of it tests. It is not a small reference implementation. It is the production stack behind many NVIDIA-trained models, and `torchtitan` is PyTorch's smaller reference stack that solves the same problem in a different style (compared in §02).

## The 6 big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **One model, many specs** | A transformer layer is not one fixed class. A *spec* chooses each piece at run time: attention type, MLP type, norm, residual connection, MoE or dense. The same code builds GPT, MLA, sparse attention, hybrid Mamba and multimodal models. | §07, §08, §09 |
| **A rank grid, then explicit groups** | Every GPU is a coordinate on axes `tp`, `cp`, `ep`, `dp`, `pp` (plus `gtp_remat`). Megatron creates one NCCL process group per communication pattern it needs, up front, and passes a typed `ProcessGroupCollection` to the model, DDP and optimizer. | §02 |
| **Five ways to split a model** | Tensor parallel splits a layer's weights, pipeline parallel splits its layers, data parallel replicates it, context parallel splits a sequence, expert parallel splits MoE experts. They compose in one job. | §03, §04, §05, §06, §09 |
| **Custom DDP and optimizer** | Megatron does not use `torch.nn.parallel.DistributedDataParallel`. It keeps parameters and gradients in flat buffers, overlaps the reduction with backward, and can shard optimizer state across data-parallel ranks. | §05, §10 |
| **Checkpoints are global descriptions** | Each tensor is saved as a slice of a global `ShardedTensor`, not as "rank 7's file". The same checkpoint loads into a different TP/PP/EP layout, and the same resharding code moves weights from trainer to inference engine. | §12 |
| **Memory is a policy** | Activations can be kept, recomputed, or offloaded to CPU. CUDA graphs can capture a layer, a set of modules, or a whole iteration. These are config choices, not forks of the code. | §13 |

## The whole system in one picture

```mermaid
flowchart TD
    E["pretrain_gpt.py / train_rl.py"] --> A["arguments -> typed config"]
    A --> P["pretrain(): initialize"]
    P --> PS["parallel_state: rank grid + process groups"]
    P --> M["model: spec -> GPTModel / hybrid"]
    P --> O["optimizer + scheduler"]
    P --> D["data provider: datasets"]
    D --> DL["DataLoader + samplers"]
    M --> S["pipeline schedule: forward_backward_func"]
    DL --> S
    S --> F["forward_step: model(batch)"]
    F --> L["loss"]
    L --> B["backward: grads into flat buffers"]
    B --> GR["reduce-scatter / all-reduce over DP"]
    GR --> OS["optimizer.step + scheduler.step"]
    OS --> CK{"save interval?"}
    CK -->|"yes"| SV["save_checkpoint"]
    CK -->|"no"| S
    OS --> M
    M --> INF["inference engine (same model code)"]
    INF --> RL["RL rollouts (train_rl.py)"]
    RL --> M
```

**How to read it.** The left side is startup: flags become a config, the config builds the process groups, the model, the optimizer and the data. The middle is the steady state: the schedule drives micro-batches through the pipeline, the loss and backward fill the gradient buffers, and the optimizer updates the weights. The right side is everything after pretraining: the same model code runs inference, and RL feeds rollouts back into the training loop.

## The parallelism axes

| Axis | What it splits | Group size flag | Section |
| - | - | - | - |
| TP (tensor) | One layer's weight matrices | `--tensor-model-parallel-size` | §03 |
| PP (pipeline) | Layers into stages, and micro-batches into a schedule | `--pipeline-model-parallel-size` | §04 |
| DP (data) | The batch across model replicas | `--data-parallel-size` (derived) | §05 |
| CP (context) | One sequence's tokens | `--context-parallel-size` | §06 |
| EP (expert) | MoE experts | `--expert-model-parallel-size` | §09 |
| GTP (generalized TP) | Weights along `out_features`, re-materialized per GEMM | `--gtp-weight-remat-size` | §03 |

The axes multiply to the world size (times `gtp_remat`). The default rank order is `tp-cp-ep-dp-pp`, because the leftmost axis gets the smallest stride and should be the most local.

## The life of one training step

```mermaid
sequenceDiagram
    participant DP as Data provider
    participant SC as Pipeline schedule
    participant ST as Stage 0 (layers 0..k)
    participant SN as Stage N (last layers)
    participant OP as Optimizer
    participant CK as Checkpoint
    DP->>SC: next micro-batch
    SC->>ST: forward micro-batch 0
    ST->>SN: activation over PP send/recv
    SN->>SN: final norm, LM head, loss
    SC->>SN: backward
    SN->>ST: gradient over PP send/recv
    ST->>ST: backward through its layers
    SC->>OP: all micro-batches done
    OP->>OP: clip, update, zero grads
    OP->>CK: save if interval
```

In 1F1B (one forward, one backward), the schedule fills the pipeline during warmup, then alternates one forward and one backward per stage in steady state, and drains during cooldown. Interleaved (virtual pipeline) mode divides each stage into several model chunks, so a stage can work on more micro-batches at once and the bubble shrinks.

## One iteration, as pseudocode

Simplified from `train_step()` in `megatron/training/training.py` (§01):

```python
def train_step(forward_backward_func, data_iterator, model, optimizer,
               opt_param_scheduler, pg_collection):
    for chunk in model:
        chunk.zero_grad_buffer()
    optimizer.zero_grad()

    # The schedule calls forward_step(micro-batch) in its own order, and
    # runs backward as soon as the pipeline allows it.
    losses = forward_backward_func(
        forward_step_func=forward_step_func,
        data_iterator=data_iterator,
        model=model,
        num_microbatches=get_num_microbatches(),
        forward_only=False,
        pg_collection=pg_collection,
    )

    update_ok, grad_norm, num_zeros = optimizer.step()   # clip + Adam/Muon + zero
    if update_ok:
        opt_param_scheduler.step(increment=samples_seen)  # lr, wd
    else:
        skipped_iter = 1                                # e.g. fp16 overflow
    grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm, mp_group)
    return average_over_microbatches(losses), grad_norm, num_zeros
```

Inside `forward_step`, the model runs on one micro-batch and the loss function returns the loss. The schedule, not the model, decides when forward and backward happen.

## Where each part lives

| § | Section | The question it answers | Main code |
| - | - | - | - |
| 01 | Entry points and the training loop | How does `python pretrain_gpt.py` become a training run? | `pretrain_gpt.py`, `megatron/training/` |
| 02 | Parallel state | Who am I, and which groups am I in? | `core/parallel_state.py`, `core/process_groups_config.py` |
| 03 | Tensor parallelism | How is one layer split across GPUs? | `core/tensor_parallel/` |
| 04 | Pipeline parallelism | How do stages and micro-batches overlap? | `core/pipeline_parallel/` |
| 05 | Data parallelism | How are gradients averaged, and how far can state be sharded? | `core/distributed/` |
| 06 | Context parallelism | How is one long sequence split, packed and ring-attended? | `core/context_parallel/`, `packed_seq_params.py` |
| 07 | The transformer core | How do tokens become logits? | `core/transformer/`, `core/models/gpt/` |
| 08 | Attention variants | GQA, sliding window, MLA, DSA, CSA, GDN: what changes? | `multi_latent_attention.py`, `experimental_attention_variant/` |
| 09 | Mixture of Experts | How do tokens reach experts on other GPUs? | `core/transformer/moe/` |
| 10 | Optimizer, precision, schedules | How are weights updated, in which precision? | `core/optimizer/`, `fp8_utils.py`, `fp4_utils.py` |
| 11 | Data pipeline and tokenizer | How does a token file become the right batch at step n? | `core/datasets/`, `training/datasets/`, `core/tokenizers/` |
| 12 | Checkpointing and resharding | How is a run saved and moved to another layout? | `core/dist_checkpointing/`, `core/resharding/`, `training/checkpointing.py` |
| 13 | Memory and CUDA graphs | Recompute, offload or keep? Capture what? | `core/activation_policy/`, `core/transformer/cuda_graphs.py`, `core/full_cuda_graph.py` |
| 14 | Inference and generation | How does the same model serve tokens? | `core/inference/` |
| 15 | Post-training and the HF bridge | How do HF, RL, distillation and LoRA connect? | `bridge/`, `rl/`, `training/distillation/`, `post_training/` |
| 16 | The full source tree | Where is everything? | the whole repo |

## How the parts connect

```mermaid
flowchart LR
    S01["01 Entry points"] --> S02["02 Parallel state"]
    S02 --> S03["03 Tensor parallel"]
    S02 --> S04["04 Pipeline parallel"]
    S02 --> S05["05 Data parallel"]
    S02 --> S06["06 Context parallel"]
    S03 --> S07["07 Transformer core"]
    S04 --> S07
    S05 --> S07
    S06 --> S07
    S07 --> S08["08 Attention variants"]
    S07 --> S09["09 Mixture of Experts"]
    S05 --> S10["10 Optimizer and precision"]
    S07 --> S12["12 Checkpointing and resharding"]
    S10 --> S12
    S11["11 Data pipeline"] --> S01
    S07 --> S13["13 Memory and CUDA graphs"]
    S07 --> S14["14 Inference"]
    S12 --> S14
    S14 --> S15["15 Post-training and bridge"]
    S12 --> S15
```

- §02 is the hub: every later section receives its process groups.
- §07 sits between the parallelism (§03-§06) and the model variants (§08-§09).
- §12 and §14 meet in RL: the trainer saves or refits weights into the inference engine (§15).
- §11 feeds §01: the training loop only asks the data provider for the next batch.

## Megatron-LM and torchtitan

Both train giant transformers on many GPUs. They differ in style:

| Question | Megatron-LM (this guide) | torchtitan (compared in §02) |
| - | - | - |
| Parallel state | `RankGenerator` over `tp-cp-ep-dp-pp`, explicit NCCL groups in `ProcessGroupCollection` | PyTorch `DeviceMesh` axes (`dp_replicate`, `dp_shard`, `tp`, `cp`, `pp`, `ep`, ...) in a `ParallelismContext` |
| Model definition | Specs and mixins assembled at run time | Plain PyTorch modules, a smaller set |
| Scale focus | Thousands of GPUs, all five parallel axes, MoE, FP8/FP4 | Reference implementation, readable end to end |
| What to read it for | The production tricks: schedules, buffers, kernels, checkpointing | The clean baseline: what each idea looks like without the machinery |

Neither is "the real one". Megatron is where the hardware-specific performance work lives; torchtitan is where the same concepts are easiest to read.

## Facts at this commit that older blog posts get wrong

These came out of the code reading. Each one is explained in its section.

- **"Megatron is `pretrain_gpt.py` plus a model file."** The entry script is thin: it parses flags, builds a typed config and calls `pretrain()`. The program is `megatron/training/training.py`, and the package is 1311 Python files. §01, §16
- **"The parallel axes are TP, PP and DP."** There are also CP, EP and GTP (`gtp_remat`), and the rank order is `tp-cp-ep-dp-pp` by default. §02, §03
- **"Megatron uses `torch.nn.parallel.DistributedDataParallel`."** It has its own DDP with flat parameter and gradient buffers, bucketed asynchronous reduction, and a distributed optimizer that shards state. §05, §10
- **"A checkpoint is each rank's `state_dict`."** It is a set of global `ShardedTensor` descriptions plus local data, validated to tile each global tensor. That is what allows loading into a different layout. §12
- **"Activation recompute lives in `megatron/core/recompute.py`."** The code moved to `megatron/core/activation_policy/` (`recompute/`, `offload/`); the old path is a 9-line alias. §13
- **"A transformer layer is a fixed class."** It is assembled from mixins, and per-layer configs (`attention_layer_config`, `mla_layer_config`, `moe_layer_config`) allow different layers in one model, including hybrid attention/Mamba stacks. §07, §08
- **"MoE means top-k softmax routing."** The router supports sigmoid or softmax scores, grouped top-k, aux-loss-free bias, Sinkhorn, quantile balancing and hash routing. The dispatcher can be all-to-all, all-gather, or a flex backend such as DeepEP, DeepEP v2, HybridEP or NCCL-EP. §09
- **"For inference you export to vLLM."** Megatron has its own MCore-native inference stack: paged KV cache, prefix caching, in-flight batching, CUDA graphs, speculative decoding, prefill/decode disaggregation and an OpenAI-compatible server. It is complementary to vLLM, SGLang and TensorRT-LLM, not a wrapper around them. §14
- **"Hugging Face conversion is an external script."** The bridge is in-tree: `megatron/bridge/` is 394 Python files covering dozens of model families, with import and export in both directions. §15
- **"RL post-training is a separate framework."** `train_rl.py` reuses the pretraining loop and swaps the data source for rollouts; the algorithm is GRPO, and a durable rollout bank survives restarts. §15

## Words used in this guide

| Word | Meaning |
| - | - |
| Rank | One process, usually one GPU, identified by a global index. |
| World size | The total number of ranks in the job. |
| Process group | A named set of ranks that can run a collective (all-reduce, send/recv, all-to-all). |
| TP / PP / DP / CP / EP | Tensor, pipeline, data, context and expert parallel: five ways to split work across ranks. |
| GTP | Generalized tensor parallel: weights are sharded and re-materialized per GEMM. |
| Stage | One pipeline-parallel piece of the model, holding a contiguous set of layers. |
| Micro-batch | One small batch that the pipeline schedule moves as a unit. |
| Global batch | Micro-batch × gradient accumulation × data-parallel size. |
| 1F1B | The pipeline schedule: warmup forwards, then one forward and one backward alternating, then cooldown. |
| MoE | Mixture of Experts: a router sends each token to a few of many small MLPs. |
| Expert | One MLP inside an MoE layer. EP decides which rank owns it. |
| Dispatcher | The code that sends tokens to their experts' ranks and brings results back. |
| Sharded checkpoint | A checkpoint whose tensors are described as slices of global tensors. |
| Resharding | Loading those slices into a different parallel layout. |
| Activation recompute | Drop activations in forward and recompute them in backward to save memory. |
| CUDA graph | A recorded set of GPU kernel launches replayed with one CPU call. |
| MTP | Multi-token prediction: extra heads that predict several future tokens. |
| GRPO | Group relative policy optimization: RL where a group's mean reward is the baseline. |
| Spec | An object that says which class fills each slot of a layer or model. |
