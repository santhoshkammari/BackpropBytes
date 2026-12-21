# 01. Entry points and configuration

> Scope: `train.py` head, `sample.py` head, `bench.py` head, `configurator.py`, `config/*.py` in nanoGPT; `scripts/*.py` argparse blocks and `nanochat/common.py` startup helpers in nanochat. Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["Shell command"] --> B["python train.py config/file.py --key=value"]
    B --> C["train.py runs top to bottom"]
    C --> D["Module globals hold defaults"]
    D --> E["exec of configurator.py"]
    E --> F{"Argument has = ?"}
    F -->|No| G["Treat as config file: exec it"]
    F -->|Yes| H["Parse --key=value"]
    H --> I["literal_eval value"]
    I --> J["Assert type matches global"]
    J --> K["Write back into globals"]
    G --> K
    K --> L["Rest of train.py reads plain variables"]
```

The main idea: nanoGPT has no config library. A Python file is the config, and the command line is a set of overrides on the module's global variables.

The order of the overrides is the order on the command line. This second picture shows one concrete command, `python train.py config/train_gpt2.py --batch_size=8`, from the shell to the first line of the training loop:

```mermaid
sequenceDiagram
    participant U as User
    participant P as train.py
    participant C as configurator.py
    participant F as config/train_gpt2.py
    U->>P: python train.py config/train_gpt2.py --batch_size=8
    P->>P: set default globals (batch_size = 12)
    P->>P: config_keys = scalar globals
    P->>C: exec(configurator.py)
    C->>C: read sys.argv[1:]
    C->>F: exec(config file)
    F-->>P: batch_size = 12, block_size = 1024, ...
    C->>C: split --batch_size=8
    C->>C: literal_eval("8") = 8
    C->>C: assert type(8) == type(12)
    C-->>P: globals()["batch_size"] = 8
    P->>P: config = {k: globals()[k] for k in config_keys}
    P->>P: DDP setup, then the training loop
```

## What this part does

Every script in nanoGPT (`train.py`, `sample.py`, `bench.py`) starts with the same three moves:

1. It sets a block of plain module-level variables. These are the defaults.
2. It runs `configurator.py` inside its own namespace with `exec`.
3. The rest of the script uses those variables as if they were typed by hand.

Input: a shell command line, plus an optional `.py` config file. Output: a fully filled set of globals, and (in `train.py`) a `config` dict that is later saved into the checkpoint.

nanochat does the same job with a different tool: a normal `argparse.ArgumentParser` in each script, and shared startup helpers in `nanochat/common.py`. There is no config file mechanism. A run is a single long command, and the shell recipes in `runs/` are the closest thing to a config file.

## File map

| Path | What it is |
| - | - |
| `train.py` | Training entry point. Lines 34-78 are defaults plus the configurator call. |
| `sample.py` | Sampling entry point. Same pattern, smaller set of globals. |
| `bench.py` | Benchmark entry point. Same pattern again. |
| `configurator.py` | The whole config system: 33 lines. It is `exec`ed, not imported. |
| `config/train_shakespeare_char.py` | A tiny debug run: 6 layers, 6 heads, 384 width, 256 context. |
| `config/train_gpt2.py` | The GPT-2 124M run: batch 12, block 1024, 5x8 grad accumulation. |
| `config/finetune_shakespeare.py` | Fine-tune from `gpt2-xl` with a constant small LR. |
| `config/eval_gpt2*.py` | Evaluation-only configs for the four OpenAI checkpoints. |
| `scripts/*.py` (nanochat) | Each script defines its own `argparse` arguments near the top. |
| `nanochat/common.py` | `autodetect_device_type()`, `compute_init()`, `get_dist_info()`, `is_ddp_requested()`. |
| `runs/*.sh` (nanochat) | The real recipes: a sequence of `python -m scripts...` calls with all flags. |

## How it works, step by step

### 1. Defaults are ordinary variables

In `train.py`:

```python
out_dir = 'out'
eval_interval = 2000
batch_size = 12
block_size = 1024
n_layer = 12
...
compile = True
```

Then one line builds the list of things that can be logged later:

```python
config_keys = [k for k, v in globals().items()
               if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read())
config = {k: globals()[k] for k in config_keys}
```

`config_keys` is taken *before* the override. So `config` has the same keys as the defaults, but the values are read after the override. The checkpoint then stores exactly the values that were used.

The filter matters. Only scalars are kept: ints, floats, bools and strings. Things like the imported `torch` module, the `numpy` module or a function are skipped. A list default (there are none in `train.py`) would also be skipped, because a list is not one of those four types. This is why `config` is small and safe to serialize into a checkpoint with `torch.save`.

`config` is used in three places: the wandb log line, the checkpoint dict, and the resume path that rebuilds the model with the saved `GPTConfig`.

### 2. The configurator reads `sys.argv`

`configurator.py` loops over every argument after the script name:

- An argument without `=` is a config file. The file is opened, its text is printed, and it is `exec`ed in the caller's namespace. Because it runs in the same namespace, a line like `batch_size = 32` simply overwrites the global. `assert not arg.startswith('--')` catches the common mistake of writing `--config` instead of a path.
- An argument with `=` must start with `--`. The key is the text after `--`, the value is the text after `=`. `literal_eval` turns `"32"` into the int 32, `"True"` into a bool, and `"0.1"` into a float. If that fails, the raw string is used.
- The type of the new value must equal the type of the old global: `assert type(attempt) == type(globals()[key])`. So `--batch_size=32` works but `--batch_size=32.0` fails.
- An unknown key raises `ValueError("Unknown config key: ...")`.

The order matters. Arguments are applied left to right, so `python train.py config/train_gpt2.py --batch_size=8` starts from the file and then overrides the batch size.

Two subtle points in the code:

- `key, val = arg.split('=')` splits on every `=`. A value that itself contains `=` (for example a string path) raises `ValueError: too many values to unpack`, not a friendly message. In practice values are numbers and booleans.
- `literal_eval` is the `ast` version, not `eval`. It only accepts Python literals, so it cannot run code. A typo like `--batch_size=12x` raises `ValueError`, falls through to the string `"12x"`, and then fails the type assert with a clear mismatch (str against int).

The config file is executed, not parsed. That means a config file is arbitrary Python: it can compute values, import, loop, or read environment variables. `config/train_gpt2.py` simply assigns. `config/finetune_shakespeare.py` assigns a long list of overrides including `init_from = 'gpt2-xl'` and `max_iters = 20`.

### 3. Why it is done this way

The docstring says it plainly: the author dislikes writing `config.batch_size` everywhere. A global variable is the shortest possible name. The cost is that config values are invisible to a reader until they read `configurator.py`, and that a typo in a key only fails at run time.

There is a second cost: because the config is executed in the module namespace, a config file can silently shadow anything, including imported names. Nothing stops a config file from writing `torch = None`. The system trusts the person writing the config.

### 4. nanochat: argparse instead

nanochat does not use the configurator. `scripts/base_train.py` builds a parser with `argparse.ArgumentParser` and adds each flag with a default, for example:

```python
parser.add_argument("--depth", type=int, default=20)
parser.add_argument("--aspect-ratio", type=int, default=64)
parser.add_argument("--total-batch-size", type=int, default=-1)
parser.add_argument("--fp8", action="store_true")
args = parser.parse_args()
user_config = vars(args).copy()
```

A few conventions matter:

- `-1` usually means "auto". `total_batch_size=-1` lets the scaling-law code pick the batch size (`base_train.py`). `num_iterations=-1` means "derive it from tokens".
- `--run=dummy` turns off wandb. `DummyWandb` has the same `log()` and `finish()` methods so the loop needs no `if`.
- Saved checkpoints store `user_config`, so a later script can inherit values from the pretrained run (`chat_sft.py` does this).
- `argparse` gives free `--help`, type conversion with clear errors, and a hard failure on unknown flags. That is the main gain over the configurator.
- A flag with `default=None` means "not set, inherit or auto". `base_train.py` uses this for `--device-batch-size` and `--total-batch-size`, then fills them from the scaling law.

`chat_sft.py` shows the inheritance pattern. It loads the base checkpoint, reads `meta["user_config"]`, and copies model-shape fields (`max_seq_len`, `device_batch_size`, `total_batch_size`) and optimizer fields unless the user passed an explicit flag. So the SFT run starts from the pretraining run's settings and only the SFT-specific ones differ.

### 5. Startup on both sides

nanoGPT (`train.py`):

- `ddp = int(os.environ.get('RANK', -1)) != -1` decides the mode. `torchrun` sets `RANK`, so its presence means multi-process.
- It reads `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, sets `cuda:<local_rank>`, and picks `master_process = ddp_rank == 0`.
- `seed_offset = ddp_rank` gives every process a different seed.
- `gradient_accumulation_steps //= ddp_world_size` keeps the global batch fixed when processes are added.
- `tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size` is the global batch in tokens, logged every iteration.

nanochat (`nanochat/common.py`):

- `autodetect_device_type()` returns `cuda`, then `mps`, then `cpu`. A `--device-type` flag can override it.
- `compute_init(device_type)` seeds RNGs with 42, sets tf32 matmul precision on CUDA, and initializes NCCL only when `torchrun` env vars exist and the device is CUDA.
- `get_dist_info()` returns `(ddp, rank, local_rank, world_size)`, with `(False, 0, 0, 1)` outside torchrun.
- `is_ddp_requested()` only checks that `RANK`, `LOCAL_RANK` and `WORLD_SIZE` exist. It answers "should we init?" before init. `is_ddp_initialized()` is the cleanup-time check.
- `compute_cleanup()` destroys the process group only if it was initialized.

The seeding comment is worth repeating: the global seed covers only `nn.Module` weight initialization. Everything else in nanochat uses explicit `torch.Generator` objects, so a global seed change does not silently change the data order.

`get_base_dir()` is the third startup helper. It returns `$NANOCHAT_BASE_DIR` if set, else `~/.cache/nanochat`, and creates it. Tokenizer files, the dataset, and checkpoints all live under it, which is why the same code works on a laptop and on a GPU box.

### 6. The three nanoGPT entry points, compared

All three scripts use the configurator, but they define different globals, so they accept different overrides.

| Default | `train.py` | `sample.py` | `bench.py` |
| - | - | - | - |
| `init_from` | `'scratch'` | `'resume'` | none |
| `batch_size`, `block_size` | 12, 1024 | none (uses `max_new_tokens`) | 12, 1024 |
| `compile` | `True` | `False` | `True` |
| `device`, `dtype` | yes | yes | yes |
| Extra | optimizer, schedule, DDP | `start`, `num_samples`, `temperature`, `top_k`, `seed` | `real_data`, `profile` |

Because `--key=value` is checked against `globals()`, passing a `sample.py` flag to `train.py` raises "Unknown config key". The three scripts share a style but not a schema.

`sample.py` defaults to `init_from='resume'` because its normal job is to load a checkpoint you just trained. It also accepts `gpt2-xl` and other OpenAI names, in which case it calls `GPT.from_pretrained` and ignores `out_dir`. `bench.py` defaults to real OpenWebText data, but `real_data=False` switches to random tensors so the measurement does not depend on disk speed.

### 7. Resume: the config and the model shape must agree

In `train.py`, `init_from='resume'` does more than load weights:

1. It loads `ckpt.pt` and reads `checkpoint['model_args']`.
2. It forces `n_layer`, `n_head`, `n_embd`, `block_size`, `bias` and `vocab_size` from the checkpoint, overriding whatever the command line said. The comment says why: otherwise the state dict would not fit.
3. It strips the `_orig_mod.` prefix that `torch.compile` adds to every key.
4. It restores `iter_num` and `best_val_loss`, and the optimizer state after the optimizer is built.

So on resume, the model-shape flags are silently ignored. Only the "soft" flags (`dropout`, learning rate, batch size) still take effect. This is a deliberate split: shape is identity, schedule is policy.

`init_from='gpt2-xl'` is the other path. It downloads OpenAI weights and builds a model from them. The `config/eval_gpt2*.py` files combine that with `eval_only=True`.

nanochat does the same job with metadata. `checkpoint_manager.py` saves the model, the optimizer shards and a `meta` dict (step, val loss, `user_config`). A later script calls `load_model` and gets the model and the metadata back. `chat_sft.py` then reads `meta["user_config"]` and inherits the pretraining values, as described above.

### 8. What fails, and how

| Mistake | Where it fails | Message |
| - | - | - |
| `--learningrate=1e-3` | `configurator.py` | `ValueError: Unknown config key: learningrate` |
| `--batch_size=32.0` | `configurator.py` | `AssertionError` from the type assert |
| `--config=config/x.py` | `configurator.py` | `AssertionError` in the config-file branch |
| a config file that does not exist | `configurator.py` | `FileNotFoundError` from `open` |
| an unknown argparse flag | nanochat scripts | argparse prints usage and exits 2 |
| a bad `--depth` value | `base_train.py` | argparse type error, exit 2 |

The configurator errors are plain Python asserts, so they carry no custom message. The nanochat errors are argparse's, which name the flag and the expected type. This is the practical difference between the two systems: nanoGPT is shorter, nanochat is friendlier.

### 9. The recipe files

`runs/*.sh` are shell scripts, not Python configs. They are how a real nanochat run is launched, so they are the practical config layer.

| Script | What it does |
| - | - |
| `speedrun.sh` | The full pipeline on 8xH100: download data, train tokenizer, pretrain d24, evaluate, SFT, chat eval. |
| `miniseries.sh` | A smaller set of runs, for a smaller machine. |
| `runcpu.sh` | A tiny CPU run, for testing the code path. |
| `scaling_laws.sh` | Several small models, to fit the scaling law. |

`speedrun.sh` sets three environment variables before any Python runs:

- `OMP_NUM_THREADS=1`, to stop CPU thread oversubscription next to the GPU work.
- `NANOCHAT_BASE_DIR`, which every script reads through `get_base_dir()`.
- `WANDB_RUN`, which becomes `--run` on each script (`dummy` means no wandb).

It also creates a `uv` virtual environment and activates it, so `python` is the project's Python, not the system one.

The launch lines look like this:

```bash
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- --depth=24 --target-param-data-ratio=8 --device-batch-size=16 --fp8 --run=$WANDB_RUN
```

The `--` is for `torchrun`, not for the script. `torchrun` takes its own options (`--nproc_per_node`, `--standalone`), then the module to run, then passes the rest to the module. Its own parser consumes the `--` separator. So `scripts.base_train` receives `--depth=24 ...` and argparse parses it normally.

This is the whole config story in one line: environment variables for paths and logging, shell variables for the recipe, argparse flags for the model and optimizer.

## Key data structures

| Thing | Fields / meaning |
| - | - |
| `train.py` globals | I/O (`out_dir`, `eval_interval`, `eval_iters`), wandb, data (`dataset`, `batch_size`, `block_size`), model (`n_layer`, `n_head`, `n_embd`, `dropout`, `bias`), optimizer (`learning_rate`, `max_iters`, `weight_decay`, `beta1`, `beta2`, `grad_clip`), schedule (`decay_lr`, `warmup_iters`, `lr_decay_iters`, `min_lr`), DDP (`backend`), system (`device`, `dtype`, `compile`). |
| `config` dict | A copy of every scalar global. Saved in the checkpoint under `'config'`. |
| `args` (nanochat) | The parsed argparse Namespace. `vars(args)` is stored as `user_config`. |
| `ddp, ddp_rank, ddp_local_rank, ddp_world_size, device` (nanochat) | The five values returned by `compute_init`. |
| `DummyWandb` | A stand-in with `log()` and `finish()`, so the loop has no wandb branch. |

## Pseudocode

Simplified `configurator.py`:

```python
for arg in sys.argv[1:]:
    if "=" not in arg:                 # a config file
        assert not arg.startswith("--")
        exec(open(arg).read())        # runs in the caller's globals
    else:
        assert arg.startswith("--")
        key, val = arg.split("=")
        key = key[2:]                 # drop the leading --
        if key in globals():
            try:
                val = literal_eval(val)
            except (SyntaxError, ValueError):
                pass
            assert type(val) == type(globals()[key])
            globals()[key] = val
        else:
            raise ValueError("Unknown config key: " + key)
```

Simplified nanochat startup:

```python
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, rank, local_rank, world_size, device = compute_init(device_type)
master = (rank == 0)
dummy_wandb = (args.run == "dummy") or not master
wandb_run = DummyWandb() if dummy_wandb else wandb.init(project="nanochat", name=args.run)
```

Simplified `compute_init`:

```python
def compute_init(device_type):
    assert device_type in ["cuda", "mps", "cpu"]
    torch.manual_seed(42)
    if device_type == "cuda":
        torch.cuda.manual_seed(42)
        torch.set_float32_matmul_precision("high")   # tf32
    requested, rank, local_rank, world = get_dist_info()
    if requested and device_type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
        dist.barrier()
    else:
        device = torch.device(device_type)
    return requested, rank, local_rank, world, device
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `config/*.py` argument | `train.py`, `sample.py`, `bench.py` | Loads a whole set of overrides. |
| `--key=value` | `configurator.py` | One override. Type must match the default. |
| `out_dir` | `train.py` | Where `ckpt.pt` is written. |
| `init_from` | `train.py`, `sample.py` | `scratch`, `resume`, or a `gpt2*` name. |
| `compile` | `train.py`, `bench.py`, `sample.py` | Turns on `torch.compile`. |
| `device`, `dtype` | `train.py` | `cpu`, `cuda`, `cuda:0`, `mps`; `float32`, `bfloat16`, `float16`. |
| `--depth`, `--aspect-ratio`, `--head-dim` | `base_train.py` | Model size: width is rounded to a multiple of `head_dim`. |
| `--target-param-data-ratio` | `base_train.py` | Tokens per parameter, default 12 (Chinchilla is 20). |
| `--device-batch-size`, `--total-batch-size` | `base_train.py` | Micro batch and global batch in tokens. |
| `--device-type` | all nanochat scripts | `cuda`, `cpu`, `mps`, or empty for auto. |
| `--run` | all nanochat scripts | wandb run name, or `dummy`. |
| `NANOCHAT_BASE_DIR` | `common.get_base_dir()` | Where data, tokenizer and checkpoints live. |
| `NANOCHAT_DTYPE` | `common._detect_compute_dtype()` | Forces `bfloat16`, `float16` or `float32`. |

## How it connects

- Everything downstream (§02-§14) reads these values. There is no second config layer.
- `config` / `user_config` travels into the checkpoint, so resume and fine-tuning can rebuild the exact model (§09).
- `device`, `dtype` and `ddp` shape the training loop and the precision path (§08, §13).
- `compile` decides whether the model is wrapped before DDP (§08, §13).
- The data flags (`block_size`, `batch_size`, `dataset`) select the loader described in §02 and §03.
- The model flags feed `GPTConfig` in §06.
- The `runs/*.sh` recipes chain every script in this guide in order: tokenizer, pretraining, evaluation, SFT, RL, chat.

## Not confirmed

None.
