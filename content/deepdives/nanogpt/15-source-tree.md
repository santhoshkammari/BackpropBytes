# 15. The full source tree

> Source: nanoGPT commit 3adf61e (15 Python files, 1220 lines) and nanochat commit 92d63d4 (36 Python files, 7775 lines). Counts are Python files and lines measured with find and wc.

## How to read this tree

- Each line is one folder or file. The text after `#` says what it does, in a few words.
- `→ §NN` means section NN of this guide explains that part in depth.
- `[N py, L lines]` gives the number of Python files and their total lines for that folder, all levels below it.
- Non-Python files (markdown, configs, notebooks, assets) are listed without counts when they matter for the reading path.
- nanoGPT is first, nanochat second. The two trees share a shape: a model file, a train script, a sample script.

## nanoGPT, top level

`nanoGPT/` holds 15 `.py` files and 1220 lines in total.

```text
nanoGPT/  (repo root, commit 3adf61e)
├── model.py                  # the whole GPT: LayerNorm, attention, MLP, Block, GPTConfig, GPT  [330 lines]  → §04 §05 §06
├── train.py                  # config defaults, data loader, optimizer, DDP, the training loop  [336]  → §01 §03 §07 §08 §09
├── sample.py                 # load a checkpoint or GPT-2, encode a prompt, generate text  [89]  → §11
├── bench.py                  # a stripped training step for timing, MFU and the profiler  [117]  → §13
├── configurator.py           # the config system: argv and config files override module globals  [47]  → §01
├── config/                   # plain Python files with overrides, one per run  [7 files, 119]  → §01
│   ├── train_gpt2.py         # GPT-2 124M on 8xA100: batch 12, block 1024, 5x8 accumulation
│   ├── train_shakespeare_char.py # tiny debug run: 6 layers, 384 width, 256 context, dropout 0.2
│   ├── finetune_shakespeare.py   # start from gpt2-xl, constant LR 3e-5, 20 iterations
│   ├── eval_gpt2.py         # evaluate the 124M checkpoint (eval_only, 500 iterations)
│   ├── eval_gpt2_medium.py  # 350M
│   ├── eval_gpt2_large.py   # 774M
│   └── eval_gpt2_xl.py      # 1558M
├── data/                     # one folder per dataset  [3 prepare scripts, 182 lines]  → §02 §03
│   ├── shakespeare_char/     # prepare.py: character vocab, meta.pkl, uint16 bins  [68]
│   ├── shakespeare/          # prepare.py: GPT-2 BPE over Tiny Shakespeare  [33]
│   └── openwebtext/          # prepare.py: 9B tokens of GPT-2 BPE in a uint16 memmap  [81]
├── README.md                 # install, quick start, reproducing GPT-2, finetuning, sampling, troubleshooting
├── scaling_laws.ipynb        # notebook: loss versus model size
├── transformer_sizing.ipynb  # notebook: parameter and FLOPs arithmetic
├── assets/                   # nanogpt.jpg, gpt2_124M_loss.png
└── LICENSE                   # MIT
```

nanoGPT has no package directory. Every file is at the top level, imported by name (`from model import GPTConfig, GPT`).

## nanochat, top level

`nanochat/` (the repo) holds 36 `.py` files and 7775 lines.

```text
nanochat/  (repo root, commit 92d63d4)
├── nanochat/                 # the library  [14 py, 3414 lines]
│   ├── gpt.py                # GPTConfig, Linear, norm, attention, MLP, Block, GPT  [555]  → §04 §05 §06 §07
│   ├── optim.py              # MuonAdamW, fused AdamW and Muon kernels, sharded comm  [459]  → §07
│   ├── engine.py             # KVCache, Engine, RowState, sampler, calculator tool  [352]  → §12
│   ├── common.py             # compute init, dtype detection, logging, GPU peak tables  [328]  → §01 §13
│   ├── tokenizer.py          # RustBPETokenizer, special tokens, conversation rendering  [279]  → §02
│   ├── fp8.py                # Float8Linear, quantize, scaled matmul autograd  [266]  → §13
│   ├── core_eval.py          # CORE prompt rendering and per-example scoring  [262]  → §10
│   ├── flash_attention.py    # FA3 loader and SDPA fallback for training and KV cache  [195]  → §05
│   ├── checkpoint_manager.py # save/load model, metadata, optimizer shards  [193]  → §09
│   ├── dataloader.py         # BOS-aligned best-fit packing for pretraining  [166]  → §03
│   ├── dataset.py            # ClimbMix parquet listing and download  [160]  → §02
│   ├── execution.py          # run generated Python for HumanEval  [134]  → §14
│   ├── loss_eval.py          # bits per byte  [65]  → §10
│   └── __init__.py           # empty
├── scripts/                  # the runnable stages  [9 py, 2592 lines]  → §01 §08 §10 §14
│   ├── base_train.py         # pretraining: args, scaling laws, optimizer, loop  [604]
│   ├── chat_sft.py           # supervised fine-tuning into a chat model  [499]
│   ├── chat_rl.py            # GRPO-like RL on GSM8K  [326]
│   ├── chat_eval.py          # chat-task scores with the engine  [240]
│   ├── base_eval.py          # CORE, bpb and samples for a base model  [243]
│   ├── infer_bench.py        # inference throughput and memory  [246]
│   ├── tok_eval.py           # tokenizer compression and round trip  [243]
│   ├── chat_cli.py           # interactive chat  [100]
│   └── tok_train.py          # train the tokenizer, write token_bytes.pt  [91]
├── tasks/                    # datasets with prompts, answers and scorers  [6 py, 581 lines]  → §14
│   ├── common.py             # Task, TaskMixture, TaskSequence, render_mc, load_hub_dataset  [222]
│   ├── gsm8k.py              # math, python tool spans, reward  [116]
│   ├── humaneval.py          # code, executed for the score  [97]
│   ├── mmlu.py               # 4-way multiple choice  [54]
│   ├── arc.py                # ARC-Easy and ARC-Challenge  [47]
│   └── smoltalk.py           # general chat  [45]
├── tests/                    # pytest suites  [6 py, 1060 lines]
│   ├── test_attention_fallback.py # SDPA path matches FA3 semantics  [372]
│   ├── test_engine.py        # prefill, forced tokens, tool use  [267]
│   ├── test_tokenizer.py     # specials, render, mask  [136]
│   ├── test_optim.py         # sharded versus single-rank updates  [114]
│   ├── test_tasks.py         # task slicing and mixture  [88]
│   └── test_execution.py     # code execution sandbox  [83]
├── dev/                      # notes and one-off tools  [1 py, 128 lines]
│   ├── repackage_data_reference.py # how the parquet corpus was made
│   ├── LOG.md               # experiment log (a map, can be stale)
│   ├── LEADERBOARD.md       # the GPT-2 speedrun table (a map, can be stale)
│   ├── scaling_analysis.ipynb
│   └── estimate_gpt3_core.ipynb
├── runs/                     # shell recipes: speedrun.sh, miniseries.sh, runcpu.sh, scaling_laws.sh
├── pyproject.toml            # deps: torch 2.9.1, tiktoken, rustbpe, pyarrow, wandb, filelock; cpu/gpu extras
├── uv.lock                   # locked dependency versions
├── README.md                 # what it is, setup, the speedrun, the leaderboard
└── LICENSE                   # MIT
```

## Reading order for the two trees

| If you want to understand... | Read |
| - | - |
| The smallest complete GPT | nanoGPT `model.py`, then `train.py` |
| How a config system can be 33 lines | `configurator.py` |
| How text becomes uint16 bins | `data/*/prepare.py` |
| A modern GPT block | nanochat `gpt.py` (attention, MLP, scalars) |
| A modern optimizer | nanochat `optim.py` |
| Fast inference with a KV cache | nanochat `engine.py`, `flash_attention.py` |
| The full LLM pipeline | `runs/speedrun.sh`, then `scripts/` in order: tok_train, base_train, base_eval, chat_sft, chat_rl, chat_eval |

## What is not here

- No C++ or CUDA source. Both repos are pure Python on top of PyTorch kernels.
- No FSDP. nanoGPT uses DDP, nanochat shards the optimizer instead (§09).
- No serving stack (HTTP, batching scheduler). The engine is an in-process generator (§12).
- No data files in git. They are downloaded or prepared by scripts.
