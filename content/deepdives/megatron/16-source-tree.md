# 16. The full Megatron-LM source tree

> Source: Megatron-LM commit abadb1d (2026-12-21). Counts are `.py` files and lines, measured with `find` and `wc` in the clone.

## How to read this tree

- Each line is one folder or file. The text after `#` says what it does, in a few words.
- `→ §05` means section 05 of this guide explains that part in depth.
- `[N py, L lines]` gives the number of Python files and their total lines in that folder, all levels below it.
- Huge folders show a count and a few sample names, not every file.
- Read top to bottom: the training path goes `pretrain_gpt.py` → `training/` → `core/` → the model and its parallelism.

## Repository top level

The whole repo holds 2885 `.py` files and 1,130,599 lines. The `megatron/` package alone is 1311 files and 495,639 lines; the rest is mostly tests and examples.

```text
Megatron-LM/  (repo root, commit abadb1d)
├── megatron/                 # the Python package: everything that runs  [1311 py, 495,639 lines]
├── tests/                    # unit, functional and performance tests  [1326 py, 571,627 lines]
├── examples/                 # runnable recipes per model and feature  [150 py, 36,330 lines]
├── tools/                    # data prep, checkpoint surgery, servers, CI helpers  [51 py, 15,150 lines]
├── docs/                     # user guide, API guide, design notes (map only, can be stale)
├── fern/                     # docs site config for the published documentation
├── docker/                   # container recipes
├── experimental/             # code that is not ready for the main path
├── skills/                   # in-repo notes for coding agents (content, not runtime)
├── pretrain_gpt.py           # GPT pretraining entry point  → §01
├── pretrain_vlm.py           # vision-language pretraining entry  → §01
├── pretrain_hybrid.py        # hybrid (Mamba/attention) pretraining entry  → §01
├── train_rl.py               # RL post-training entry  → §15
├── gpt_builders.py           # builds a GPT model from args  → §01, §07
├── hybrid_builders.py        # builds a hybrid model from args  → §01, §07
├── model_provider.py         # the model_provider() hook the training loop calls  → §01
├── setup.py, pyproject.toml   # packaging and dependencies
├── README.md, CONTRIBUTING.md, SECURITY.md, LICENSE
└── AGENTS.md, style-guide.md  # contributor and agent notes (content, not runtime)
```

<figure class="dg">
<svg viewBox="0 0 480 176" role="img" aria-label="Bar chart of Python lines: tests about 572 thousand, megatron package about 496 thousand, examples about 36 thousand, tools about 15 thousand.">
<text class="h" x="20" y="24">Python lines by top folder (2885 files, 1,130,599 lines)</text>
<text class="mono s" x="20" y="60">tests/</text>
<rect class="bxa" x="120" y="46" width="300" height="18"/><text class="s" x="426" y="60">571,627</text>
<text class="mono s" x="20" y="86">megatron/</text>
<rect class="bxa" x="120" y="72" width="260" height="18"/><text class="s" x="386" y="86">495,639</text>
<text class="mono s" x="20" y="112">examples/</text>
<rect class="bx" x="120" y="98" width="19" height="18"/><text class="s" x="145" y="112">36,330</text>
<text class="mono s" x="20" y="138">tools/</text>
<rect class="bx" x="120" y="124" width="8" height="18"/><text class="s" x="134" y="138">15,150</text>
<text class="s m" x="20" y="164">Bar length is line count. Tests are bigger than the code they test.</text>
</svg>
<figcaption>Most lines are tests and the core package. Examples and tools are small but they are the fastest way to see a feature used.</figcaption>
</figure>

## megatron/ (the package)

```text
megatron/
├── core/                     # the library: models, parallelism, kernels, checkpointing  [763 py, 327,534 lines]  → §02-§14
├── training/                 # the training loop, args, state, logging, data  [87 py, 44,441 lines]  → §01, §11
├── bridge/                   # HF <-> Megatron conversion for many architectures  [394 py, 105,331 lines]  → §15
├── rl/                       # rollout agents, GRPO support, inference interfaces  [32 py, 9,867 lines]  → §15
├── inference/                # integrations around the core inference stack  [13 py, 2,262 lines]  → §14
├── post_training/            # ModelOpt, distillation, speculative draft hooks  [10 py, 1,325 lines]  → §15
├── elastification/           # FlexTron: elastic width/depth memory profiles  [11 py, 4,824 lines]
├── rank_log_setup.py         # per-rank log file setup
└── __init__.py
```

## megatron/core/ (the library)

```text
megatron/core/
├── parallel_state.py         # RankGenerator, initialize_model_parallel, the groups  → §02
├── process_groups_config.py  # ProcessGroupCollection: the group handles passed around  → §02
├── hyper_comm_grid.py        # multi-dimensional communication grid helpers  → §02
├── tensor_parallel/          # TP layers and mappings  [16 py, 9,140 lines]  → §03
│   ├── layers.py             #   ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding
│   ├── mappings.py           #   copy_to_tensor_parallel_region, gather_from_...
│   ├── data.py               #   TP-aware parameter/RNG handling
│   └── cuda_... (kernels)
├── pipeline_parallel/        # schedules and p2p  [9 py, 6,222 lines]  → §04
│   ├── schedules.py          #   1F1B, interleaved, zero-bubble, overlap schedules
│   ├── p2p_communication.py  #   send/recv of activations between stages
│   ├── combined_1f1b.py      #   1F1B combined with FSDP
│   └── multimodule_communicator.py, bridge_communicator.py
├── distributed/              # DP and FSDP  [56 py, 23,574 lines]  → §05
│   ├── distributed_data_parallel.py  # DDP with the grad buffer
│   ├── param_and_grad_buffer.py      # flat buffers, bucketing, overlapped all-reduce
│   ├── finalize_model_grads.py       # the grad finalize path
│   ├── reduce_scatter_with_fp32_accumulation.py
│   └── fsdp/                        #   Megatron adapter over PyTorch FSDP2
├── context_parallel/         # CP groups, layouts, sequence roll, modules  [6 py, 1,641 lines]  → §06
├── context_parallel_layout/  # the CP layout token (25 lines)
├── transformer/             # the model building blocks  [119 py, 86,033 lines]  → §07-§09
│   ├── transformer_config.py  #  the big config dataclass (every knob)
│   ├── transformer_block.py   #  the stack of layers
│   ├── transformer_layer.py   #  one layer, assembled from mixins
│   ├── transformer_layer_mixins.py
│   ├── attention.py           #  SelfAttention: QKV, RoPE, core attention, output
│   ├── dot_product_attention.py
│   ├── multi_latent_attention.py  # MLA  → §08
│   ├── experimental_attention_variant/  # DSA, CSA, absorbed MLA  → §08
│   ├── moe/                   #  router, experts, dispatcher, a2a  → §09
│   ├── mla_layer_config.py, attention_layer_config.py, moe/moe_layer_config.py  # per-layer configs  → §07
│   ├── cuda_graphs.py, cuda_graph_config.py  #  CUDA graph capture in the layer  → §13
│   ├── multi_token_prediction.py
│   ├── residual_connection.py, wide_residual.py, hyper_connection.py
│   ├── pipeline_parallel_layer_layout.py  #  how layers are split across PP stages  → §04
│   ├── custom_layers/, heterogeneous/, peft/
│   └── enums.py, spec_utils.py, utils.py
├── models/                  # concrete model families  [87 py, 28,446 lines]
│   ├── gpt/gpt_model.py      #  GPTModel: embedding, block, output  → §07
│   ├── gpt/gpt_layer_specs.py, moe_module_specs.py, heterogeneous/
│   ├── hybrid/               #  Mamba/attention hybrids  → §07
│   ├── mamba/, multimodal/, vision/, audio/, bert/, T5/, mimo/
│   ├── huggingface/          #  HF-facing model wrappers  → §15
│   └── backends.py
├── ssm/                     # Mamba and Gated Delta Net state-space layers  [61 py, 22,022 lines]  → §07
│   ├── mamba_layer.py, mamba_mixer.py, mamba_block.py, mamba_context_parallel.py
│   ├── gated_delta_net/, gated_delta_product.py, gdn_kernel_backend.py
│   ├── context_parallel/, ops/
│   └── ssm_inference.py
├── optimizer/               # optimizers and their tricks  [19 py, 15,532 lines]  → §10
│   ├── optimizer.py         #   the optimizer config and builder
│   ├── distrib_optimizer.py #   ZeRO-style sharded optimizer
│   ├── muon.py, layer_sharded_muon.py, emerging_optimizers.py
│   ├── clip_grads.py, grad_scaler.py, qk_clip.py, param_layout.py, rounding.py
│   ├── optimizer_cuda_graph.py
│   └── cpu_offloading/      #   hybrid optimizer with CPU offload
├── fp8_utils.py, fp4_utils.py  # low-precision helpers  → §10
├── quantization/            # quantization config and hooks  → §10
├── fusions/                 # fused kernels (cross entropy, SwiGLU, RoPE, MoE)  [29 py, 13,853 lines]  → §08, §09
├── ops/                     # custom torch ops  [24 py, 2,898 lines]
├── extensions/             # optional backends: TE, Apex, FlashAttention, TransformerEngine  [6 py, 5,693 lines]
├── activations.py
├── activation_policy/       # recompute and offload policy  [8 py, 3,170 lines]  → §13
│   ├── recompute/           #   recompute, checkpointing, residual recompute
│   └── offload/             #   fine-grained activation offload, pinned buffers
├── recompute.py             # 9-line alias to activation_policy/recompute  → §13
├── full_cuda_graph.py       # whole-step CUDA graph (training)  → §13
├── jit.py, enums.py, packed_seq_params.py, utils.py
├── transformer_engine.py (extension), config.py, model_parallel_config.py
├── datasets/                # GPT/BERT/T5/blended datasets, indexed data  [18 py, 7,216 lines]  → §11
│   ├── indexed_dataset.py   #   the binary .bin/.idx format (with helpers.cpp)
│   ├── gpt_dataset.py, blended_dataset.py, blended_megatron_dataset_builder.py
│   ├── data_schedule.py, data_schedule_utils.py
│   └── readme.md, object_storage_utils.py (MSC remote storage)
├── tokenizers/              # GPT2/SentencePiece/HF/TikToken tokenizers  [28 py, 5,046 lines]  → §11
├── dist_checkpointing/      # sharded checkpoint format, mappings, strategies  [20 py, 6,947 lines]  → §12
├── resharding/              # planner and refit for moving weights between layouts  [32 py, 7,997 lines]  → §12
├── inference/               # native inference stack  [148 py, 60,117 lines]  → §14
│   ├── engines/            #   dynamic and static engines
│   ├── contexts/           #   KV cache, block allocator, attention metadata
│   ├── text_generation_controllers/, text_generation_server/
│   ├── sampling/, apis/, disaggregation/, data_parallel_inference_coordinator/
│   ├── model_inference_wrappers/, moe/, quantization/
│   ├── shards.py, shards_spec.py, config.py, inference_request.py
│   └── README.md
├── export/                  # export Megatron weights to other formats  [17 py, 1,918 lines]  → §15
├── post_training/           # core-side post-training helpers  [11 py, 1,140 lines]  → §15
├── tuning/                  # batch size / config search helpers  [7 py, 1,502 lines]
├── allocator/, nccl_allocator.py  # memory allocator hooks  → §13
├── telemetry/               # metrics and tracing  [4 py, 324 lines]
├── rerun_state_machine.py   # deterministic rerun and fault injection
├── fault_injector.py, safe_globals.py, energy_monitor.py
├── num_microbatches_calculator.py, optimizer_param_scheduler.py, parameter_names.py
├── MSC_Integration.md, msc_utils.py  # Multi-Storage Client (S3, Lustre, ...)
└── README.md, QuickStart.md, requirements.txt
```

## megatron/training/ (the training loop)

```text
megatron/training/
├── training.py              # pretrain(): the main loop  → §01
├── arguments.py             # every CLI flag  → §01
├── initialize.py            # build model/optimizer/scheduler/state  → §01
├── global_vars.py           # global handles: args, timers, tokenizer, writers
├── state.py                 # GlobalState: iteration, consumed samples, rng  → §12
├── checkpointing.py         # save/load checkpoints  → §12
├── checkpoint_manager.py    # periodic + async checkpoint orchestration  → §12
├── api.py                   # programmatic training API
├── losses.py                # loss functions
├── forward_steps/           # llm_step.py, vlm_step.py: one forward step
├── config/                  # dataclass configs: training, dataset, optimizer, comm overlap, resilience, RL  [14 py, 7,097 lines]
├── datasets/                # SFT, FIM, varlen, samplers, providers  [8 py, 1,806 lines]  → §11
├── models/                  # model builder registry: gpt, bert, t5, hybrid, llava, distillation  [12 py, 2,333 lines]  → §01
├── distillation/            # cached teacher logits, KD loss, logits saver  [4 py, 3,900 lines]  → §15
├── peft/                    # LoRA config and model transform  [4 py, 613 lines]  → §15
├── tensor_metrics/          # router and optimizer metrics  [6 py, 3,685 lines]
├── utils/                   # checkpoint utils, logging, cuda graph utils  [6 py, 1,386 lines]
├── logging/                 # packed sequence stats
├── ckpt/                    # GLU checkpoint conversion
├── ft_integration.py        # fault tolerance integration
├── inprocess_restart.py     # restart without leaving the job
├── dist_signal_handler.py   # SIGTERM handling for preemption
├── rerun_state_machine hooks, kernel_warmup.py, determinism.py
├── activation_logging.py, dgrad_logging.py, async_utils.py
├── yaml_arguments.py        # YAML config layer over the flags
├── one_logger_utils.py, log_handler.py, gpu_sniff_test.py, theoretical_memory_usage.py
└── vocab_utils.py
```

## Post-training, bridge, RL, inference and experimental

```text
megatron/
├── bridge/                  # HF <-> Megatron  → §15
│   ├── conversion/          #   AutoBridge, MegatronModelBridge, mapping registry, quant/fp8/peft bridges
│   ├── hf_pretrained/       #   CausalLM, masked LM, token classification wrappers
│   ├── models/              #   one package per family: llama, qwen, deepseek, gemma, glm, kimi, nemotron, gpt_oss, ...
│   ├── data/                #   HF dataset handling
│   ├── decorators/, utils/
│   └── __init__.py
├── rl/                      # RL post-training  → §15
│   ├── agent/               #   agent API and built-ins: HF dataset, pass@k eval, remote, reward-only, multi-task
│   ├── inference/           #   InferenceInterface: Megatron engine, disaggregated, chat
│   ├── server/              #   agent and inference servers
│   ├── types/rollout.py     #   Rollout, TokenRollout, RolloutGroup
│   ├── rollout_bank.py      #   restart-safe rollout storage
│   ├── training_setup.py, rl_utils.py, callbacks.py, logging.py
│   ├── sequence_packing_utils.py, rollout_granularity.py, rl_profiling.py
│   └── README.md
├── post_training/           # ModelOpt integration  → §15
│   ├── arguments.py, model_config.py, model_hooks.py, loss_func.py
│   ├── checkpointing.py, generate.py, optimizer.py, utils.py
│   └── non_loss_data_func.py
├── inference/               # integrations around core inference  → §14
│   ├── integrations/        #   adapters for serving stacks
│   └── utils.py
└── elastification/          # FlexTron elastic training
    ├── pretrain_hybrid_flex.py, flextron_config.py, flextron_elasticity_hooks.py
    ├── flextron_utils.py, memory_config.py, memory_profiles.yaml
    ├── arguments.py, loss_func.py
    └── router/
```

## tools/, examples/, tests/, docs/

```text
tools/                       # 51 py, 15,150 lines
├── preprocess_data.py       # build the indexed dataset  → §11
├── preprocess_data_fast.py, preprocess_data_nmt.py, preprocess_mmdata.py
├── merge_datasets.py, build_sequences_per_dataset.py
├── checkpoint/              # checkpoint inspection and surgery  → §12
├── run_text_generation_server.py, run_dynamic_text_generation_server.py  # serving  → §14
├── run_inference_performance_test.py, text_generation_cli.py  → §14
├── moe_routing/             # MoE routing analysis  → §09
├── bert_embedding/, common_pile_dataset/
├── check_api_backwards_compatibility.py, check_process_group_usage.py, linter.py
├── autoformat.sh, copyright.sh, check_copyright.py
├── report_theoretical_memory.py  # memory estimate  → §13
├── prepare_cache.py, wait_daemon.sh, bisect.sh
└── trigger_internal_ci.py, upgrade_dependencies.sh

examples/                    # 150 py, 36,330 lines
├── gpt3/, llama/, mixtral/, mamba/, gptoss/, multimodal/, mimo/, t5/, bert/
├── megatron_fsdp/           # FSDP configs  → §05
├── bridge/                 # HF conversion examples  → §15
├── post_training/          # distillation and quantized post-training  → §15
├── rl/                     # RL environments and runs  → §15
├── inference/              # inference server examples  → §14
├── quantization/, export/, academic_paper_scripts/
├── custom_layer/           # how to add your own layer
└── run_simple_mcore_train_loop.py  # minimal core-only training loop

tests/                       # 1326 py, 571,627 lines
├── unit_tests/             # one folder per subsystem (models, transformer, distributed, ...)
├── functional_tests/       # end-to-end runs on small models
├── performance_tests/      # timing and throughput
└── test_utils/             # helpers and fixtures

docs/                        # user guide, API guide, design notes, get-started, models
fern/, docker/, experimental/, skills/   # docs site, containers, not-ready code, agent notes
```

## Where to start reading

1. `pretrain_gpt.py` → `training/training.py` (`pretrain`) → `§01`.
2. `parallel_state.py` and `process_groups_config.py` → `§02`. Every later section uses their groups.
3. `transformer/transformer_block.py` and `models/gpt/gpt_model.py` → `§07`, then attention `§08` and MoE `§09`.
4. The training loop's optimizer and checkpoint steps → `§10`, `§12`.
5. For inference or RL, jump to `core/inference/` (`§14`) and `rl/` + `bridge/` (`§15`).
