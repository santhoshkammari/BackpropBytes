# 01. Entry points, CLI and training scripts

> Scope: `trl/__init__.py`, `trl/_lazy_module.py`, `trl/import_utils.py`, `trl/_compat.py`, `trl/cli/`, `trl/scripts/`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    A["user types: trl sft --config cfg.yaml"] --> B["trl.cli.main.main()"]
    B --> C["get_commands() in cli/commands/__init__.py"]
    C --> D["TrainingCommand('sft').run()"]
    D --> E["import trl.scripts.sft"]
    E --> F["sft.make_parser(prog='trl sft')"]
    F --> G["TrlParser.parse_args_and_config()"]
    G --> H["SFTConfig + ModelConfig + ScriptArguments + DatasetMixtureConfig"]
    H --> I["sft.main(script_args, training_args, model_args, dataset_args)"]
    I --> J["get_dataset() or datasets.load_dataset()"]
    I --> K["SFTTrainer(...)"]
    K --> L["trainer.train()"]
    D --> M{"args torchrun does not know?"}
    M -->|"yes"| N["accelerate launch (deprecated)"]
    M -->|"no, 1 GPU, no launch args"| O["python trl/scripts/sft.py ..."]
    M -->|"no"| P["torchrun main() with --nproc_per_node"]
```

The `trl` command is a thin launcher. It finds the right script file, parses its dataclass arguments, and starts one or more processes.
The script file then builds a trainer and calls `train()`.
The Python API skips the CLI: `from trl import SFTTrainer` goes through a lazy package facade that imports only the module you ask for.

## What this part does

This part is the front door of the library. It answers three questions:

1. **How does `import trl` stay fast?** `trl/__init__.py` does not import the trainers. It installs a `_LazyModule` that imports a submodule only when a name from it is first used.
2. **How does the `trl` command work?** `trl/cli/main.py` builds an `argparse` parser with one subcommand per training script, plus `env` and `vllm-serve`. Each subcommand delegates to `trl/scripts/<name>.py`.
3. **How do scripts get their configuration?** Every script exposes `make_parser()` and `main(...)`. `TrlParser` turns dataclasses (`SFTConfig`, `ModelConfig`, `ScriptArguments`, `DatasetMixtureConfig`) into command-line options, reads a YAML config file, sets environment variables from it, and returns one object per dataclass.

Input: command-line tokens, an optional YAML config file, a dataset name or dataset mixture.
Output: a configured trainer process (one process, `torchrun` workers, or `accelerate launch` workers).

## File map

| Path | What it is |
| - | - |
| `trl/__init__.py` | Package facade. Declares `_import_structure` (submodule → public names) and replaces the module with `_LazyModule`. |
| `trl/_lazy_module.py` | `_LazyModule`, a `ModuleType` subclass that imports submodules on first attribute access and caches them. |
| `trl/import_utils.py` | `_is_package_available()`, one `is_*_available()` per optional dependency, `is_vllm_available(min_version)` with a supported range, `TRLExperimentalWarning`, `suppress_experimental_warning()`. |
| `trl/_compat.py` | Temporary patches for dependency versions. Today: `_patch_vllm_logging()` sets `VLLM_LOGGING_LEVEL=ERROR` when vLLM is installed. |
| `trl/cli/main.py` | `main(argv)`: builds the parser, finds the subcommand, runs it. |
| `trl/cli/commands/base.py` | `Command` (abstract) and `CommandContext` (holds `argv`, offers `argv_after(token)`). |
| `trl/cli/commands/__init__.py` | `get_commands()`: the list of all subcommands. |
| `trl/cli/commands/training.py` | `TrainingCommand`: launches `trl/scripts/<name>.py` with `python`, `torchrun` or `accelerate launch`. |
| `trl/cli/commands/env.py` | `EnvCommand`: prints environment information. |
| `trl/cli/commands/vllm_serve.py` | `VllmServeCommand`: parses vLLM serve options and forwards unknown ones to `vllm serve`. |
| `trl/cli/accelerate_config.py` | `resolve_accelerate_config_argument()`: `--accelerate_config name` → `--config_file <yaml in trl/accelerate_configs>`. |
| `trl/cli/accelerate_launcher.py` | `launch_training_script()`: builds accelerate arguments and calls `accelerate.commands.launch.launch_command`. |
| `trl/scripts/_hf_argparser.py` | A local copy of Transformers' `HfArgumentParser` (dataclass → argparse). Copied to avoid an upstream latency issue. |
| `trl/scripts/utils.py` | `ScriptArguments`, `DatasetConfig`, `DatasetMixtureConfig`, `get_dataset()`, `TrlParser`, `init_zero_verbose()`, `get_git_commit_hash()`. |
| `trl/scripts/sft.py`, `dpo.py`, `grpo.py`, `rloo.py`, `kto.py`, `reward.py`, `distillation.py` | One training script each: `main()` plus `make_parser()`. |
| `trl/scripts/env.py` | `print_env()`: versions of torch, transformers, accelerate, PEFT, vLLM, DeepSpeed, Liger, devices. |
| `trl/scripts/vllm_serve.py` | The `vllm-serve` script: `ScriptArguments` for the server, `make_parser()`, `main()` that starts vLLM. |

## How it works, step by step

### 1. The package facade is lazy

`trl/__init__.py` builds a dict `_import_structure`. Each key is a submodule and each value is the list of public names in it. For example `"trainer": ["SFTConfig", "SFTTrainer", "DPOConfig", ...]`.

At import time the file does not import those modules. It replaces itself with `_LazyModule`:

```python
sys.modules[__name__] = _LazyModule(__name__, globals()["__file__"], _import_structure, ...)
```

`_LazyModule.__getattr__(name)` does the work (`trl/_lazy_module.py`):
- if `name` is a submodule key, import that submodule;
- else if `name` is a class in `_class_to_module`, import its submodule and get the attribute;
- then `setattr(self, name, value)`, so the next access is a normal attribute lookup.

`__dir__` and `__all__` are filled from the structure so IDEs still autocomplete.

Why it matters: `import trl` pulls in almost nothing. A user who only needs `DPOTrainer` does not pay for the GRPO, kernels or generation imports.

### 2. Optional dependencies

`trl/import_utils.py` checks packages without importing them, using `importlib.util.find_spec`. Version checks are separate:
- `is_liger_kernel_available(min_version="0.8.2")` compares versions with `packaging.version.Version`.
- `is_vllm_available(min_version=None)` warns if vLLM is outside `0.23.0 <= version < 0.36.0`, using `Version(...).base_version` so local tags like `0.24.0+cu129` compare correctly.

`_compat.py` runs `_patch_vllm_logging()` at import: if vLLM is installed, it sets `VLLM_LOGGING_LEVEL` to `ERROR` unless the user set it.

### 3. The `trl` command

`pyproject.toml` declares the console script:

```toml
[project.scripts]
trl = "trl.cli:main"
```

`main()` in `trl/cli/main.py`:
1. `get_commands()` returns nine commands: seven `TrainingCommand`s (`distillation`, `dpo`, `grpo`, `kto`, `reward`, `rloo`, `sft`), `EnvCommand`, `VllmServeCommand`.
2. `_build_parser()` calls `command.register(subparsers)` for each. The training commands register with `add_help=False`, because help is handled by the training script's own parser.
3. `parser.parse_known_args(argv)` finds the subcommand name. Unknown tokens stay in `argv` and are passed later.
4. `command.run(args, CommandContext(argv=argv))`.

`CommandContext.argv_after(token)` returns the tokens after the subcommand name. This is how each command gets "its" arguments.

### 4. `TrainingCommand.run`: who launches the process

This is the most interesting function of the layer (`trl/cli/commands/training.py`).

1. It imports `trl.scripts.<name>` and calls `module.make_parser(prog="trl <name>")`.
2. `parser.parse_args_and_config(all_args, return_remaining_strings=True, separate_remaining_strings=True)` parses the dataclasses and returns two separate leftover lists: strings left over from the YAML config, and strings left over from the command line.
3. Tokens the script does not know are launch arguments (`--nproc_per_node`, `--deepspeed`, ...). The script's own tokens stay with the script.
4. It asks torchrun's parser (`torch.distributed.run.get_args_parser()`) what it understands. If something is unknown to torchrun, or if there are no launch args and an `accelerate config` default file exists, it falls back to `accelerate launch` and warns that this is deprecated (to be removed in v2.0.0).
5. Otherwise:
   - no launch args and one GPU → `subprocess.run([sys.executable, script, ...])`, a plain Python run with no rendezvous;
   - else → add `--nproc_per_node <device count>` if missing and call torchrun's `main([...])`.

So one command covers three ways to start: plain Python, torchrun, accelerate.

### 5. `TrlParser`: dataclasses become argparse

`trl/scripts/_hf_argparser.py` is a copy of Transformers' `HfArgumentParser`. Main rules in `_parse_dataclass_field`:
- field name `foo_bar` gets both `--foo_bar` and `--foo-bar`;
- `bool` fields get `nargs="?"`, `const=True`, a `string_to_bool` converter, and a complement `--no_foo` when the default is `True`;
- `list[X]` fields get `nargs="+"` and `type=X`;
- `Literal[...]` and `Enum` fields get `choices`;
- `X | None` fields strip the `None` and, for non-`str` inner types, accept `'none'`/`'null'` as `None`.

`TrlParser` (`trl/scripts/utils.py`) adds the YAML config file:
- `--config path.yaml` is removed from the args;
- `env:` keys become environment variables;
- every other key becomes a parser default (`set_defaults_with_config` walks subparsers too);
- remaining config keys are reported back as unknown strings.

`parse_args_into_dataclasses()` then instantiates one dataclass per registered type, plus a namespace for extra arguments.

```mermaid
sequenceDiagram
    participant U as user
    participant T as TrlParser
    participant H as HfArgumentParser
    participant D as dataclasses
    U->>T: parse_args_and_config(args)
    T->>T: pop --config, read the YAML
    T->>T: env keys become environment variables
    T->>H: set_defaults_with_config(config)
    H-->>T: unknown keys
    T->>H: parse_args_into_dataclasses(args)
    H->>D: build each registered dataclass
    D-->>U: script args, training args, model args, dataset args
    T-->>U: remaining strings
```

### 6. Scripts: the same shape everywhere

Every training script has two functions:

```python
def make_parser(subparsers=None, prog=None):
    dataclass_types = (ScriptArguments, <Model>Config, ModelConfig, DatasetMixtureConfig)
    return TrlParser(dataclass_types, prog=prog) if subparsers is None else subparsers.add_parser(...)

def main(script_args, training_args, model_args, dataset_args):
    ...
    trainer = <Model>Trainer(model=model_args.model_name_or_path, args=training_args, train_dataset=..., ...)
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub: trainer.push_to_hub(...)
```

`main()` also:
- builds `model_init_kwargs` from `ModelConfig` (`revision`, `attn_implementation`, `dtype`) and `training_args.trust_remote_code`, then merges `training_args.model_init_kwargs` over them;
- loads the dataset: `get_dataset(dataset_args)` for a mixture, else `datasets.load_dataset(script_args.dataset_name, ...)`;
- passes `get_quantization_config(model_args)` and `get_peft_config(model_args)` to the trainer.

The GRPO script adds `GRPOScriptArguments` with `reward_funcs`. They are resolved from a registry (`accuracy_reward`, `reasoning_accuracy_reward`, `think_format_reward`, `get_soft_overlong_punishment`) or imported from a dotted path.

Each script file starts with a PEP 723 block:

```python
# /// script
# dependencies = ["trl", "peft", "trackio", "kernels"]
# ///
```

This lets tools like `uv run` install the dependencies of a single file.

### 7. Dataset mixtures

`DatasetMixtureConfig` holds a list of `DatasetConfig` (same fields as `datasets.load_dataset`: `path`, `name`, `data_dir`, `data_files`, `split`, `columns`, plus `fraction`) and two options: `streaming` and `test_split_size`.

`get_dataset()`:
1. loads each dataset and selects `columns` if given;
2. if any `fraction` is set, all must be set. Fractions are normalized to sum to 1. The mixture size is the largest `total` such that no dataset is oversampled: `total = min(len(ds) / weight)`. Each dataset keeps `round(weight * total)` rows;
3. concatenates, optionally `train_test_split(test_size=test_split_size)`, and returns a `DatasetDict` with a `train` key.

### 8. `env` and `vllm-serve`

`EnvCommand` calls `print_env()` from `trl/scripts/env.py`. It prints platform, Python, TRL (with git hash from `get_git_commit_hash`), torch, transformers, accelerate, datasets, hub, bitsandbytes, DeepSpeed, Liger, PEFT, vLLM, devices and the accelerate default config.

`VllmServeCommand` parses `trl/scripts/vllm_serve.py` arguments (`model`, `revision`, `tensor_parallel_size`, `data_parallel_size`, `host`, `port`, `gpu_memory_utilization`, `dtype`, `max_model_len`, `enable_prefix_caching`, `enforce_eager`, `vllm_model_impl`, `kv_cache_dtype`, `trust_remote_code`, `log_level`, `distributed_executor_backend`, `speculative_config`) and passes every unknown argument to `vllm serve`.

## Key data structures

| Class | File | Main fields / methods |
| - | - | - |
| `_LazyModule` | `trl/_lazy_module.py` | `_modules`, `_class_to_module`, `_objects`, `__getattr__()`, `_get_module()` |
| `CommandContext` | `trl/cli/commands/base.py` | `argv`; `argv_after(token)` |
| `Command` | `trl/cli/commands/base.py` | `name`, `help_text`; `register(subparsers)`, `run(args, context)` |
| `TrainingCommand` | `trl/cli/commands/training.py` | wraps one script name; decides python / torchrun / accelerate |
| `HfArgumentParser` | `trl/scripts/_hf_argparser.py` | `dataclass_types`; `parse_args_into_dataclasses()`, `parse_dict()`, `parse_yaml_file()`, `parse_json_file()` |
| `TrlParser` | `trl/scripts/utils.py` | adds `parse_args_and_config()`, `set_defaults_with_config()` |
| `ScriptArguments` | `trl/scripts/utils.py` | `dataset_name`, `dataset_config`, `dataset_train_split`, `dataset_test_split`, `dataset_streaming`, `ignore_bias_buffers` |
| `DatasetConfig` | `trl/scripts/utils.py` | `path`, `name`, `data_dir`, `data_files`, `split`, `columns`, `fraction` |
| `DatasetMixtureConfig` | `trl/scripts/utils.py` | `datasets`, `streaming`, `test_split_size` |

## Pseudocode

Lazy import, simplified from `trl/_lazy_module.py`:

```python
class _LazyModule(ModuleType):
    def __getattr__(self, name):
        if name in self._objects:          # e.g. __version__
            return self._objects[name]
        if name in self._modules:          # e.g. "trainer"
            value = importlib.import_module("." + name, self.__name__)
        else:                             # e.g. "SFTTrainer"
            module = self._class_to_module[name]
            value = getattr(importlib.import_module("." + module, self.__name__), name)
        setattr(self, name, value)         # cache it
        return value
```

Launch decision, simplified from `TrainingCommand.run`:

```python
parser = trl_scripts_sft.make_parser(prog="trl sft")
*_, config_left, cli_left = parser.parse_args_and_config(all_args, return_remaining_strings=True,
                                                         separate_remaining_strings=True)
launch_args = config_left + cli_left
script_args = all_args minus cli_left
_, unknown = torchrun_parser().parse_known_args(launch_args + [script])
if unknown or (not launch_args and accelerate_default_config_exists):
    accelerate_launch(script, launch_args, script_args)      # deprecated path
elif not launch_args and gpu_count == 1:
    subprocess.run([sys.executable, script, *script_args])
else:
    torchrun_main(["--nproc_per_node", str(gpu_count), *launch_args, script, *script_args])
```

Config file, simplified from `TrlParser.parse_args_and_config`:

```python
if "--config" in args:
    path = args.pop(args.index("--config") + 1); args.remove("--config")
    config = yaml.safe_load(open(path))
    for key, value in config.pop("env", {}).items():
        os.environ[key] = str(value)
    unknown = self.set_defaults_with_config(**config)   # sets parser defaults
output = self.parse_args_into_dataclasses(args)          # dataclass instances
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `--config cfg.yaml` | `TrlParser.parse_args_and_config` | YAML defaults; command line wins over it. |
| `env:` in the YAML | same | Environment variables set before parsing. |
| `--accelerate_config NAME` | `trl/cli/accelerate_config.py` | Use `trl/accelerate_configs/NAME.yaml` (or a path) with accelerate. |
| `--nproc_per_node N` | torchrun parser | Number of worker processes. Defaults to the GPU count. |
| `--deepspeed FILE`, `--fsdp ...` | torchrun / accelerate | Distributed strategies, passed to the launcher. |
| `datasets:` list in YAML | `DatasetMixtureConfig` | Several datasets instead of `--dataset_name`. |
| `streaming`, `test_split_size`, `fraction` | `DatasetMixtureConfig` / `DatasetConfig` | Streaming mode, train/test split, mixture shares. |
| `VLLM_LOGGING_LEVEL` | `trl/_compat.py` | vLLM log level; default `ERROR`. |

## How it connects

- **To the trainers (§02–§08):** the scripts build the config objects (`SFTConfig`, `DPOConfig`, `GRPOConfig`, ...) and the trainer, then call `train()`. The CLI never touches a trainer directly.
- **To the data layer (§03):** `ScriptArguments`/`DatasetMixtureConfig` decide which dataset is loaded and how splits are named.
- **To generation (§10):** `vllm-serve` starts the vLLM server that GRPO and other online trainers talk to.
- **To the package user:** the lazy facade is the public API surface. Everything a user imports comes through `_import_structure`.

## Not confirmed

- The exact upstream Transformers commit of the copied `HfArgumentParser` is named in the file header (`3a275d3`), but the copy may drift. (not confirmed) whether it is still identical to that commit.
- `torch.accelerator.device_count()` is used to pick `nproc_per_node`. Its behavior on mixed accelerator setups was not tested here.
- The `# /// script` blocks are plain comments to Python. (not confirmed) which external runner the project uses for them.
