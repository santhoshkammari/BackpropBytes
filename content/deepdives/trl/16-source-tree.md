# 16. The full TRL source tree

> Source: TRL commit f7f69ad (version 1.21.0.dev0). Counts are `.py` files and lines, measured with `find` and `wc`.

## How to read this tree

- Each line is one folder or file. The text after `#` says what it does, in a few words.
- `→ §07` means section 07 of this guide explains that part in depth.
- `[N py, L lines]` gives the number of Python files and their total lines in that folder, all levels below it.
- Small folders are listed file by file. Big ones (the 215 chat templates) show a count and the first names.
- Read top to bottom for the package layout, or jump to the folder you care about. The reading-order diagram below suggests a route.

## Where the lines are

<figure class="dg"><svg viewBox="0 0 520 330" role="img" aria-label="Bar chart of Python lines per area of the TRL package">
<line class="gr" x1="148" y1="30" x2="148" y2="312"/>
<text class="h" x="0" y="16">Python lines per area (trl/ = 67,613)</text>
<text class="s mono" x="140" y="45" text-anchor="end">trainer</text>
<rect class="bx" x="148" y="34" width="300" height="14"/>
<text class="s m mono" x="453" y="45">27,235</text>
<text class="s mono" x="140" y="74" text-anchor="end">experimental</text>
<rect class="bx" x="148" y="63" width="267" height="14"/>
<text class="s m mono" x="420" y="74">24,266</text>
<text class="s mono" x="140" y="103" text-anchor="end">kernels</text>
<rect class="bx" x="148" y="92" width="56" height="14"/>
<text class="s m mono" x="209" y="103">5,096</text>
<text class="s mono" x="140" y="132" text-anchor="end">top-level files</text>
<rect class="bx" x="148" y="121" width="42" height="14"/>
<text class="s m mono" x="195" y="132">3,797</text>
<text class="s mono" x="140" y="161" text-anchor="end">scripts</text>
<rect class="bx" x="148" y="150" width="25" height="14"/>
<text class="s m mono" x="178" y="161">2,306</text>
<text class="s mono" x="140" y="190" text-anchor="end">generation</text>
<rect class="bx" x="148" y="179" width="25" height="14"/>
<text class="s m mono" x="178" y="190">2,295</text>
<text class="s mono" x="140" y="219" text-anchor="end">models</text>
<rect class="bx" x="148" y="208" width="15" height="14"/>
<text class="s m mono" x="168" y="219">1,329</text>
<text class="s mono" x="140" y="248" text-anchor="end">rewards</text>
<rect class="bx" x="148" y="237" width="7" height="14"/>
<text class="s m mono" x="160" y="248">609</text>
<text class="s mono" x="140" y="277" text-anchor="end">cli</text>
<rect class="bx" x="148" y="266" width="5" height="14"/>
<text class="s m mono" x="158" y="277">441</text>
<text class="s mono" x="140" y="306" text-anchor="end">extras</text>
<rect class="bx" x="148" y="295" width="3" height="14"/>
<text class="s m mono" x="156" y="306">239</text>
</svg>
<figcaption>Python lines per area of `trl/` at commit f7f69ad. The trainer and experimental folders hold about three quarters of the code.</figcaption></figure>

## Reading order

```mermaid
flowchart LR
    subgraph BASE["foundation"]
        A["01 entrypoints"]
        B["02 trainer core"]
        C["03 data"]
    end
    subgraph SUP["supervised and preference"]
        D["04 SFT"]
        E["05 DPO"]
        F["06 KTO"]
    end
    subgraph RL["online RL"]
        G["07 GRPO"]
        H["08 RLOO"]
        I["09 reward"]
        J["10 generation"]
        K["11 async GRPO"]
    end
    subgraph DIST["distillation"]
        L["12 distillation"]
        M["13 self-distillation"]
    end
    subgraph LOW["the rest"]
        N["14 experimental"]
        O["15 kernels and models"]
        P["16 source tree"]
    end
    A --> B --> C --> D
    D --> E --> F
    F --> G --> H --> I --> J --> K
    K --> L --> M
    M --> N --> O --> P
```

The package itself is layered the same way: the CLI and scripts build a config, the trainers import the data utilities, the generation, kernel, model and reward helpers, and the experimental trainers extend the stable ones.

```mermaid
flowchart TD
    CLI["cli: the trl command"] --> SCRIPTS["scripts: argument parsing, dataset loading"]
    SCRIPTS --> TRAINER["trainer: trainers and configs"]
    EXP["experimental: extra trainers"] --> TRAINER
    TRAINER --> DATA["data_utils and chat_template_utils"]
    TRAINER --> GEN["generation: vLLM client and weight transfer"]
    TRAINER --> KERN["kernels: chunked logprob, tree attention"]
    TRAINER --> MODELS["models: offloading, checkpointing, distributed"]
    TRAINER --> REW["rewards: reward functions"]
```

## Repository top level

The Python package `trl/` holds 129 `.py` files and 67,613 lines.

```text
trl/  (repo root, commit f7f69ad)
├── trl/                     # the Python package                     [129 py, 67,613 lines]
│   ├── __init__.py          # public API, built lazily               [134]  → §02
│   ├── _compat.py           # compatibility shims for transformers   [35]
│   ├── _lazy_module.py      # _LazyModule: import a name on first use [79]
│   ├── data_utils.py        # datasets, chat templates, packing      [1,019] → §03
│   ├── chat_template_utils.py # find, clone, adapt chat templates    [2,322] → §03
│   ├── distributed.py       # gather, broadcast, local tensor helpers [91]
│   ├── import_utils.py      # is_*_available: optional dependencies  [117]
│   ├── py.typed             # marks the package as typed
│   ├── trainer/             # every stable trainer and config        [22 py, 27,235 lines] → §02
│   ├── experimental/        # trainers outside the stable API        [53 py, 24,266 lines] → §14
│   ├── scripts/             # CLI scripts and argument parsing        [12 py, 2,306 lines] → §01
│   ├── generation/          # vLLM clients and weight transfer        [5 py, 2,295 lines]  → §10
│   ├── kernels/             # Triton and autograd kernels             [11 py, 5,096 lines] → §15
│   ├── models/              # memory and distributed helpers          [4 py, 1,329 lines]  → §15
│   ├── rewards/             # reward functions                        [4 py, 609 lines]   → §09
│   ├── cli/                 # the `trl` command                       [9 py, 441 lines]   → §01
│   ├── extras/              # profiling                               [2 py, 239 lines]   → §15
│   ├── chat_templates/      # 215 .jinja chat templates + README.md
│   ├── templates/           # 3 model-card markdown files
│   └── accelerate_configs/  # 7 accelerate YAML configs (single_gpu, multi_gpu, fsdp1/2, zero1/2/3)
├── docs/                    # documentation sources
├── tests/                   # test suite
└── setup.py, pyproject.toml  # packaging
```

The package root is deliberately thin: `__init__.py` only declares the lazy import structure, and `_LazyModule` imports a trainer or a utility the first time someone asks for it. Importing `trl` therefore does not load torch or every trainer.

## trl/trainer

Every stable trainer, its config, and the shared machinery they all use. This is the biggest folder in the package.

```text
trainer/  [22 py, 27,235 lines]
├── __init__.py                 # exports every trainer and config        [89]
├── base_trainer.py             # _BaseTrainer: shared loop, save, logging [238]  → §02
├── base_config.py              # _BaseConfig: common config fields        [124]  → §02
├── model_config.py             # ModelConfig: model names and precision   [188]  → §02
├── callbacks.py                # merge-model, hub push, logging callbacks [777]  → §02
├── utils.py                    # padding, log-probs, generation helpers   [2,140] → §02
├── sft_trainer.py              # SFTTrainer                              [1,881] → §04
├── sft_config.py               # SFTConfig                               [357]  → §04
├── dpo_trainer.py              # DPOTrainer                              [1,895] → §05
├── dpo_config.py               # DPOConfig                               [402]  → §05
├── kto_trainer.py              # KTOTrainer                              [1,823] → §06
├── kto_config.py               # KTOConfig                               [278]  → §06
├── grpo_trainer.py             # GRPOTrainer                             [3,837] → §07
├── grpo_config.py              # GRPOConfig                              [1,244] → §07
├── rloo_trainer.py             # RLOOTrainer                             [2,207] → §08
├── rloo_config.py              # RLOOConfig                              [721]  → §08
├── reward_trainer.py           # RewardTrainer (outcome reward model)    [905]  → §09
├── reward_config.py            # RewardConfig                            [208]  → §09
├── distillation_trainer.py     # DistillationTrainer (GKD)               [2,568] → §12
├── distillation_config.py      # DistillationConfig                      [463]  → §12
├── async_grpo_trainer.py       # AsyncGRPOTrainer                        [4,422] → §11
└── async_grpo_config.py        # AsyncGRPOConfig                         [468]  → §11
```

The shape repeats: each trainer has a config file next to it, and the config subclasses `_BaseConfig` (which subclasses `transformers.TrainingArguments`). The two async/online giants (`grpo_trainer.py`, `async_grpo_trainer.py`) are together 8,259 lines, almost a third of the folder.

## trl/experimental

Trainers that are not (yet) part of the stable API. Each folder is a self-contained package with an `__init__.py`, a config and a trainer.

```text
experimental/  [53 py, 24,266 lines]
├── __init__.py                 # lazy exports of the experimental trainers [36]
├── merge_model_callback.py     # MergeModelCallback for DPO/SFT         [359]  → §02
├── utils.py                    # shared helpers for experimental code   [1,119] → §14
├── gold/                       # cross-tokenizer distillation           [3 py, 4,360] → §14
├── async_distillation/         # distillation while generating         [6 py, 3,919] → §12
├── sdpo/                       # self-distillation policy optimization [5 py, 2,648] → §13
├── iw_opd/                     # importance-weighted on-policy distill [3 py, 2,315] → §13
├── sdft/                       # self-distillation fine-tuning         [5 py, 1,996] → §13
├── online_dpo/                 # generate, score, then DPO             [3 py, 1,831] → §14
├── cpo/                        # contrastive preference optimization   [3 py, 1,303] → §14
├── orpo/                       # odds-ratio preference optimization    [3 py, 1,225] → §14
├── openreward/                 # OpenReward environment adapter        [3 py, 783]   → §11
├── server_distillation/        # teacher served over HTTP             [3 py, 669]   → §12
├── gkd/                        # generalized knowledge distillation   [3 py, 579]   → §12
├── async_grpo/                 # async GRPO environment harness       [2 py, 540]   → §11
├── bema_for_ref_model/         # EMA of the reference model           [3 py, 269]   → §14
├── gmpo/                       # geometric-mean policy optimization   [3 py, 219]   → §14
├── distillation/               # thin wrapper around GKD             [1 py, 48]    → §12
└── kto/                        # thin wrapper around KTO             [1 py, 48]    → §06
```

The folder is almost as big as `trainer/` because GOLD alone is 4,360 lines and the self-distillation family (SDPO, IW-OPD, SDFT) is 6,959 lines together.

## trl/scripts

The importable half of the command line: argument parsing, dataset loading, and one module per training recipe.

```text
scripts/  [12 py, 2,306 lines]
├── _hf_argparser.py            # HfArgumentParser subclass              [456]  → §01
├── utils.py                    # TrlParser, ScriptArguments, dataset mixture [490] → §01
├── vllm_serve.py               # start a vLLM server                    [310]  → §10
├── grpo.py                     # GRPO recipe                           [182]  → §07
├── rloo.py                     # RLOO recipe                           [182]  → §08
├── distillation.py             # distillation recipe                   [139]  → §12
├── dpo.py                      # DPO recipe                            [114]  → §05
├── reward.py                   # reward-model recipe                   [108]  → §09
├── kto.py                      # KTO recipe                            [106]  → §06
├── sft.py                      # SFT recipe                            [106]  → §04
├── env.py                      # environment recipe                    [84]   → §11
└── __init__.py                 # re-exports the parser and arguments    [29]
```

Each recipe is small on purpose: parse arguments, load the dataset, build the trainer, call `train()`. Everything heavy lives in the trainer.

## trl/generation

The bridge to vLLM: sampling, and moving weights from the training process to the inference server.

```text
generation/  [5 py, 2,295 lines]
├── vllm_client.py              # VLLMClient: HTTP calls to the server   [977]  → §10
├── vllm_generation.py          # VLLMGeneration: sync/async sampling    [909]  → §10
├── weight_transfer.py          # send updated weights to vLLM          [204]  → §10
├── async_vllm_client.py        # AsyncVLLMClient                       [180]  → §11
└── __init__.py                 # lazy exports                          [25]
```

## trl/kernels

The low-level math: fused log-probabilities, distillation divergence, and tree attention.

```text
kernels/  [11 py, 5,096 lines]
├── tree_gated_delta_rule.py    # TreeConv1d, TreeGatedDeltaRule         [2,118] → §15
├── chunked_divergence.py       # ChunkedDivergenceFunction             [909]   → §15
├── chunked_logprob.py          # ChunkedLogProbFunction                [772]   → §15
├── tree_mamba2.py              # TreeSSD, TreeMamba2Mixer              [490]   → §15
├── logprob_entropy.py          # selective_log_softmax_and_entropy      [276]   → §15
├── sparse_attention.py         # SparseAttention (Triton)               [187]   → §15
├── tree_indexed_attention.py   # TreePaths, indexed attention          [163]   → §15
├── tree_flex_attention.py      # block mask for FlexAttention          [83]    → §15
├── tree_paths.py               # tree_path_sources, tree_reach         [47]    → §15
├── __init__.py                 # exports, gated on Triton availability  [26]
└── utils.py                    # device and dtype helpers              [25]
```

## trl/models

Memory and distributed helpers. These decide whether a run fits on the GPU.

```text
models/  [4 py, 1,329 lines]
├── activation_offloading.py    # move saved activations to CPU memory  [752]  → §15
├── utils.py                    # prepare_deepspeed, prepare_fsdp, unwrap_model_for_generation [422] → §15
├── selective_activation_checkpointing.py # save attention, recompute the rest [121] → §15
└── __init__.py                 # lazy exports                         [34]
```

## trl/rewards

Reward functions that the online trainers call.

```text
rewards/  [4 py, 609 lines]
├── accuracy_rewards.py         # correctness-style rewards             [386]  → §09
├── other_rewards.py            # length, repetition and other rewards  [138]  → §09
├── format_rewards.py           # format and structure rewards          [50]   → §09
└── __init__.py                 # exports                               [35]
```

## trl/cli

The `trl` command: a thin launcher in front of the scripts.

```text
cli/  [9 py, 441 lines]
├── main.py                     # argument dispatch                     [51]   → §01
├── accelerate_launcher.py      # run a script through accelerate        [47]   → §01
├── accelerate_config.py        # pick an accelerate YAML                [47]   → §01
├── __init__.py                 # exports                               [18]
└── commands/                   # one module per command                [5 py, 278 lines]
    ├── training.py             # `trl sft`, `trl dpo`, ...              [108]  → §01
    ├── base.py                 # shared command base                    [62]   → §01
    ├── vllm_serve.py           # `trl vllm-serve`                       [39]   → §10
    ├── env.py                  # `trl env`                              [33]   → §11
    └── __init__.py             # command registry                       [36]
```

## trl/extras

```text
extras/  [2 py, 239 lines]
├── profiling.py                # ProfilingContext, profiling decorator  [226] → §15
└── __init__.py                 # lazy exports                          [13]
```

## Templates and configs

These files carry no Python but they are part of the package and shipped with it.

| Folder | Files | What it is |
| - | - | - |
| `chat_templates/` | 215 `.jinja` + `README.md` | Chat templates for model families (cohere, deepseek, qwen, ...), each with a training variant. `get_training_chat_template` picks one. |
| `templates/` | `completions_dataset_card.md`, `lm_model_card.md`, `rm_model_card.md` | Model cards that the trainers fill in when pushing to the Hub. |
| `accelerate_configs/` | `single_gpu.yaml`, `multi_gpu.yaml`, `fsdp1.yaml`, `fsdp2.yaml`, `zero1.yaml`, `zero2.yaml`, `zero3.yaml` | Launch configs used by `trl --config` / the CLI. |

## Where to start reading

- **The core loop:** `trainer/base_trainer.py`, then `trainer/sft_trainer.py`. SFT is the simplest trainer and it shows every shared step (§02, §04).
- **The preference loss:** `trainer/dpo_trainer.py`; compare it with `experimental/orpo/orpo_trainer.py` to see what the reference model does (§05, §14).
- **The RL loop:** `trainer/grpo_trainer.py`, then `trainer/async_grpo_trainer.py`. Read `generation/vllm_generation.py` beside them (§07, §10, §11).
- **The math:** `kernels/chunked_logprob.py`. It is the fused LM head that every trainer can switch on (§15).
- **The data path:** `data_utils.py` and `chat_template_utils.py` before any trainer that takes conversational data (§03).

A useful rule for this repo: the trainer files are long but repetitive. Find `compute_loss` (or `_compute_loss`) first, read it top to bottom, and ignore the logging and distributed branches on the first pass.
