# 03. Loading a checkpoint: from_pretrained to weights

> Scope: weight loading in `src/transformers/modeling_utils.py` (`from_pretrained`, `_get_resolved_checkpoint_files`, `_get_dtype`, `LoadStateDictConfig`, `_load_pretrained_model`, `_finalize_model_loading`), plus `src/transformers/core_model_loading.py`, `src/transformers/conversion_mapping.py`, `src/transformers/fusion_mapping.py`, `src/transformers/safetensors_conversion.py`, `src/transformers/modeling_gguf_pytorch_utils.py` and `src/transformers/utils/loading_report.py`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    A["from_pretrained"] --> B["resolve revision, load config"]
    B --> C["get_hf_quantizer"]
    C --> D["_get_resolved_checkpoint_files"]
    D --> E["_get_dtype"]
    E --> F["get_init_context"]
    F --> G["cls(config) on meta device"]
    G --> H["hf_quantizer.preprocess_model"]
    H --> I["get_model_conversion_mapping"]
    I --> J["_get_device_map"]
    J --> K["_load_pretrained_model"]
    K --> L["merged_state_dict of lazy slices"]
    L --> M["convert_and_load_state_dict_in_model"]
    M --> N["_finalize_model_loading"]
    N --> O["tie, init missing, log report"]
    O --> P["eval, kernels, dispatch"]
```

You will understand how a checkpoint file becomes live parameters. The section follows the real call path from `from_pretrained` down to the code that installs one tensor. It explains the conversion classes that reshape, merge and split tensors, how unmatched keys are reported, and where a quantizer plugs in.

## What this part does

Loading is the bridge between a saved checkpoint and a usable model. The input is a model id or local folder, plus optional config, dtype, device map and quantization config. The output is a `PreTrainedModel` whose parameters hold the checkpoint values, on the right devices, with tied weights tied.

The work is not a plain `load_state_dict`. A checkpoint rarely matches the model layout: experts may be stored one per expert, Q/K/V may be fused, a vision tower may sit under another prefix, and a quantized checkpoint may store packed blocks and scales. So the loader has three jobs:

1. Build the skeleton on the `meta` device, so no real memory is used yet.
2. Match each checkpoint key to a parameter and apply the needed tensor operations.
3. Install the tensors, tie weights, initialize what is missing, and report what did not match.

The entry point is `PreTrainedModel.from_pretrained` (`src/transformers/modeling_utils.py:3974`). It prepares everything and calls `cls._load_pretrained_model` (`modeling_utils.py:4557`). That method reads the files and calls `convert_and_load_state_dict_in_model` (`core_model_loading.py:1810`). The last step is `cls._finalize_model_loading` (`modeling_utils.py:4677`).

## File map

| path | what it does |
|---|---|
| `src/transformers/modeling_utils.py` | `from_pretrained` orchestration, checkpoint discovery, dtype choice, `LoadStateDictConfig`, `_load_pretrained_model`, `_finalize_model_loading`. |
| `src/transformers/core_model_loading.py` | The conversion engine: `WeightTransform`, `WeightRenaming`, `WeightConverter`, all `ConversionOps`, materialization, key matching, the loading loop, reverse mapping for saving. |
| `src/transformers/conversion_mapping.py` | Registry of per-architecture conversion lists (`_build_checkpoint_conversion_mapping`) and the lookup that returns them for a model. |
| `src/transformers/fusion_mapping.py` | Module fusion specs. At this commit it fuses eligible Conv3d patch embeddings into flat Linear layers, with the weight transforms to load them. |
| `src/transformers/safetensors_conversion.py` | On-the-fly conversion of a `.bin` checkpoint to safetensors through a Hub bot PR. |
| `src/transformers/modeling_gguf_pytorch_utils.py` | Reads a GGUF file: metadata to config, tensor name map, per-architecture tensor processors, dequantization. |
| `src/transformers/utils/loading_report.py` | `LoadStateDictInfo` and the terminal report for missing, unexpected, mismatched and conversion-error keys. |
| `src/transformers/initialization.py` | `no_init_weights`, `no_tie_weights`, `meta_device_safe_creation_ops`, used by `get_init_context`. |
| `src/transformers/integrations/accelerate.py` | `check_and_set_device_map`, `_get_device_map`, `accelerate_disk_offload`, `get_device`, `offload_weight`. |
| `src/transformers/distributed/sharding_utils.py` | `DtensorShardOperation`, the shard-on-read helper used when parameters are DTensors. |
| `src/transformers/quantizers/base.py` | `HfQuantizer` hooks the loader calls: `preprocess_model`, `param_needs_quantization`, `get_quantize_ops`, `get_new_dtype`, `update_weight_conversions`. |

## How it works, step by step

### Step 1: from_pretrained cleans its arguments

`from_pretrained` starts by popping what it handles itself out of `kwargs` (`modeling_utils.py:4220-4249`): `state_dict`, `dtype`, `torch_dtype` (kept for backward compatibility), `device_map`, `max_memory`, `offload_folder`, `offload_buffers`, `quantization_config`, `subfolder`, `variant`, `gguf_file`, `distributed_config`, `tp_plan`, `tp_size`, `key_mapping` and others.

A short list of old arguments is dropped silently (`modeling_utils.py:4252`):

```python
for name in ["mirror", "_fast_init", "low_cpu_mem_usage", "from_tf", "from_flax", "offload_state_dict"]:
    _ = kwargs.pop(name, None)
```

`low_cpu_mem_usage` is one of them: it now does nothing, because the model is always built on `meta` (Step 7). `dtype` defaults to `"auto"`. In offline mode, `local_files_only` is forced to `True` (`modeling_utils.py:4261`).

### Step 2: resolve the revision once

`resolve_revision` (`src/transformers/utils/hub.py:239`) resolves the revision at the start. After that, config, weights, generation config and adapters all read the same commit. A mutable branch name cannot change under the loader between two downloads.

If the path points at an adapter, `maybe_load_adapters` redirects to the base model, and the revision is resolved again for it (`modeling_utils.py:4330-4345`).

### Step 3: load the config

If `config` is not already a `PreTrainedConfig`, `cls.config_class.from_pretrained` runs with `return_unused_kwargs=True` (`modeling_utils.py:4353-4370`). Keyword arguments the config does not use fall through to the model constructor. A passed config object is deep-copied, because `from_pretrained` never mutates the caller's config (`modeling_utils.py:4372`). Attention and experts implementation choices are set before instantiation (`modeling_utils.py:4380-4384`).

### Step 4: pick the quantizer

`get_hf_quantizer` (`src/transformers/quantizers/auto.py:338`) looks at the `quantization_config` argument and at `config.quantization_config`, including the text sub-config. A config with a quantization block means a pre-quantized checkpoint. If `AutoHfQuantizer` does not support the method, the flag is cleared and the model loads as a normal checkpoint.

When a quantizer exists, it validates its environment, may rewrite the device map, and may set the attention implementation (`auto.py:372-383`). GGUF gets a `GgufConfig` automatically when `gguf_file` is passed.

### Step 5: find the checkpoint files

`_get_resolved_checkpoint_files` (`modeling_utils.py:536`) returns `(checkpoint_files, sharded_metadata)`. For a local directory it tries, in order: `model.safetensors`, `model.safetensors.index.json`, `pytorch_model.bin`, `pytorch_model.bin.index.json` (`modeling_utils.py:594-623`). The `.bin` branches are skipped when `use_safetensors=True`.

For a Hub id, it calls `cached_file` for the safetensors name, then for the index. If both miss and safetensors was requested, it may call `auto_conversion` (`safetensors_conversion.py:87`) and load from the created PR (`modeling_utils.py:689-699`). If a `.bin` file was found and no safetensors file exists, a background thread converts the repo for next time (`modeling_utils.py:718-731`).

When the file is an index, `get_checkpoint_shard_files` (`utils/hub.py:950`) locates every shard and returns metadata with the original `weight_map` and `dtype`. GGUF files take their own branch (`modeling_utils.py:769-789`). Distributed checkpoints are detected by `get_distributed_checkpoint_dir` (`distributed/checkpoint.py:243`) and take the DCP path that §14 covers.

### Step 6: settle the dtype

`_get_dtype` (`modeling_utils.py:813`) turns `dtype="auto"` into a real `torch.dtype`:

1. `config.dtype`, if present.
2. Else the `dtype` recorded in sharded metadata.
3. Else the first floating dtype of the state dict, or of the first checkpoint file loaded with `map_location="meta"`.
4. For GGUF, `None`, because the file's own type decides.

A dict of per-sub-config dtypes is accepted but deprecated: a warning says only its main entry is used. The quantizer can override the result in `update_dtype`. The final dtype is written back on the config and all sub-configs (`modeling_utils.py:889-892`).

### Step 7: build the empty model on the meta device

`get_init_context` (`modeling_utils.py:3821`) returns a list of context managers:

```python
init_contexts = [local_torch_dtype(dtype, cls.__name__), init.no_tie_weights(), apply_patches()]
...
init_contexts.extend([torch.device("meta"), init.meta_device_safe_creation_ops()])
```

Three things matter here:

- `local_torch_dtype` sets `torch.set_default_dtype(dtype)` around `cls(config)`, so every created parameter has the target dtype.
- `torch.device("meta")` means parameters have a shape and a dtype but no storage. This is the default, not an option.
- `no_tie_weights` (`initialization.py:290`) disables tying during `post_init`. Without it, tying would remove keys from the state dict, and the loader needs all keys to match the checkpoint.

`meta_device_safe_creation_ops` patches `torch.linspace` to default to CPU, so remote code that calls `.item()` during `__init__` does not crash on meta tensors. DeepSpeed ZeRO-3 changes the picture: with ZeRO-3 and no quantization, the model is not built on meta (`modeling_utils.py:3836-3851`).

`apply_patches` (`monkey_patching.py:234`) installs registered module replacements. If `config.fusion_config` is set, the fusion patch mapping is applied in the same context (`modeling_utils.py:3831-3832`). Then `model = cls(config, *model_args, **model_kwargs)` runs (`modeling_utils.py:4460`), and `patch_output_recorders(model)` wraps forward outputs for the decision module.

### Step 8: quantizer preprocessing, still on meta

Inside the same init context, `hf_quantizer.preprocess_model` runs (`modeling_utils.py:4463-4469`). It marks the model as quantized, sets the method, and replaces modules in place while they are still empty (`quantizers/base.py:186`). It also updates the parallel plan with the quantizer's serialized names. The full lifecycle is §13; here it matters that this happens before any weight is read.

### Step 9: dtype plan and conversion mapping

`model._get_dtype_plan(dtype)` (`modeling_utils.py:3860`) returns a `{module_pattern: torch.dtype}` map from `_keep_in_fp32_modules` and `_keep_in_fp32_modules_strict`.

`get_model_conversion_mapping(model, key_mapping, hf_quantizer)` (`conversion_mapping.py:3152`) returns the ordered list of transforms for this model. The details are below. The quantizer may rewrite this list through `update_weight_conversions`.

### Step 10: device map

`_get_device_map` (`integrations/accelerate.py:340`) handles `device_map` values `"auto"`, `"balanced"`, `"balanced_low_0"` and `"sequential"`. It computes memory budgets with `get_balanced_memory` or `get_max_memory`, lets the quantizer adjust them, and calls `infer_auto_device_map`. The result maps module prefixes to devices, including `"disk"`.

### Step 11: read the checkpoint into a lazy state dict

`_load_pretrained_model` (`modeling_utils.py:4557`) first prepares disk offload when the device map contains `"disk"`. `accelerate_disk_offload` (`integrations/accelerate.py:461`) builds an offload index. For safetensors it can point at the original bytes. For converted weights it writes new files during loading. Then `caching_allocator_warmup` warms the CUDA allocator (`modeling_utils.py:4591-4594`).

For safetensors, the state dict is not loaded. It is a dict of slice objects:

```python
file_pointer = safe_open(file, framework="pt", device=device, backend=backend)
for k in file_pointer.keys():
    merged_state_dict[k] = file_pointer.get_slice(k)  # don't materialize yet
```

(`modeling_utils.py:4647-4650`). File pointers stay open until loading ends. The backend is `mmap` on CPU, and `pread` on MPS and Windows. On an `hf-mount` FUSE filesystem, or with `disable_mmap=True`, the file is read into memory and parsed with `safetensors.torch.load` instead (`modeling_utils.py:4630-4632`).

For `.bin` checkpoints, `load_state_dict` returns real tensors through `torch.load`. A user-supplied `state_dict` is used directly. The result goes to `convert_and_load_state_dict_in_model`.

### Step 12: the loading loop, key by key

`convert_and_load_state_dict_in_model` (`core_model_loading.py:1810`) is the heart. Inputs are the model, the state dict, the `LoadStateDictConfig` and an optional offload index. Outputs are a `LoadStateDictInfo` and an updated offload index.

```mermaid
flowchart LR
    A["checkpoint key and tensor"] --> B["rename_source_key"]
    B --> C["all WeightRenaming in order"]
    C --> D["at most one WeightConverter"]
    D --> E["param_name_to_load"]
    E --> F["materialize_tensors"]
    F --> G["ConversionOps chain"]
    G --> H["expand to full names"]
    H --> I["quantization_operation"]
    I --> J["set_param_for_module"]
    J --> K["update LoadStateDictInfo"]
```

The setup:

- `meta_model_state_dict = model.state_dict()`: all model keys, still on meta.
- `loading_info = LoadStateDictInfo(missing_keys=set(meta_model_state_dict), ...)`: every key starts as missing.
- The state dict is sorted with `dot_natural_key` (`core_model_loading.py:1557`), so `layers.2` comes before `layers.11`.
- Transforms are split into `renamings` and `converters`. `pattern_to_converter` maps every source pattern of every converter to that converter.

For each checkpoint entry `(original_key, tensor)`:

1. `rename_source_key(original_key, renamings, converters, base_model_prefix, meta_model_state_dict)` (`core_model_loading.py:1725`) applies all renamings in order, then at most one converter. If no converter matches, the key may still need a `base_model_prefix` added or removed, decided by a lookup in the meta state dict.
2. If the renamed key is not in the model but the original key is, the rename is retried with no transforms, only the prefix logic (`core_model_loading.py:1952-1956`).
3. If the renamed key is in the model, a `deepcopy` of the converter template is stored under it with `setdefault`. All checkpoint tensors that feed the same first target share one converter instance. Without a converter match, a plain `WeightRenaming(original_key, renamed_key)` is created.
4. Dtype is chosen: the base dtype, a dtype-plan entry if a glob matches, or the parameter's own dtype when it differs and the parameter is not quantized on the fly. For pre-quantized models, `hf_quantizer.get_new_dtype` can return `None` so a load op decides.
5. If the parameter needs on-the-fly quantization, `mapping.quantization_operation = hf_quantizer.get_quantize_ops()` is attached (`core_model_loading.py:1977-1978`).
6. The device comes from `get_device(device_map, renamed_key, valid_torch_device=True)`. A DTensor parameter gets a `DtensorShardOperation`. A converter marked `force_cpu` is forced to CPU.
7. `spawn_materialize` (`core_model_loading.py:1529`) schedules the copy, or the sharded copy, on the thread pool, and the future is recorded with `mapping.add_tensor(...)`.
8. If the renamed key is not in the model and a converter matched, every target pattern of that converter is added as unexpected. Otherwise the renamed key itself is added.

Then each converter is processed in insertion order:

```python
realized_value = mapping.convert(first_param_name, model=model, config=model.config,
                                 hf_quantizer=hf_quantizer, loading_info=loading_info)
for target_name, param in realized_value.items():
    ...
    set_param_for_module(model, target_name, param, loading_info, hf_quantizer)
del realized_value
```

`SkipParameters`, raised by `log_conversion_errors`, skips only that converter's parameters. The error text is stored in `loading_info.conversion_errors`.

At the end, the transforms that matched something (`was_used()`) are stored on `model._weight_conversions` (`core_model_loading.py:2079-2080`). Saving uses them in reverse.

### The matching engine: source and target patterns

A `WeightTransform` (`core_model_loading.py:990`) holds `source_patterns` (checkpoint-side names) and `target_patterns` (model-side names). Patterns are regex fragments, not full key names. They usually match a middle part of a key, such as `self_attn.q_proj`.

`WeightTransform.__init__` compiles all source patterns into one alternation regex, `compiled_sources` (`core_model_loading.py:1066-1077`):

- Patterns are sorted longest first, because the regex engine keeps the first branch that matches.
- `*.` becomes `.*\.`.
- If a pattern ends in a letter or digit, `(?!\w)` is appended, so `weight` matches `q_proj.weight` but not `q_proj.weight_scale_inv`.

`_scoped_match` (`core_model_loading.py:1097`) does the matching. With a `scope_prefix`, the key must start with `scope_prefix.` or `base_model_prefix.scope_prefix.`. That prefix is stripped before matching and re-attached after renaming. This is how one mapping applies to a sub-module, such as a vision tower inside a bigger model, without touching sibling keys.

`rename_source_key` (`core_model_loading.py:1128`) returns `(renamed_key, matched_source_pattern)`. The matched branch says which source pattern fired. The replacement is `target_patterns[0]`, with `\1` expanded from the regex capture when one is used.

`WeightTransform.__setattr__` refuses to reassign either pattern list after construction (`core_model_loading.py:1082`). The patterns are linked to the compiled regex, so changing one alone would break the other.

### WeightTransform, WeightRenaming and WeightConverter

There are three transform kinds:

- `WeightTransform` is the base. It only matches and renames keys.
- `WeightRenaming` (`core_model_loading.py:1220`) is a pure rename, with at most one source and one target. It may still run a `quantization_operation` if a quantizer attached one.
- `WeightConverter` (`core_model_loading.py:1433`) is a rename plus a list of `ConversionOps`. It is the only kind that changes tensor values, shapes or counts.

`WeightConverter.__init__` rejects an empty operation list, and rejects many-to-many converters unless an operation declares `supports_many_to_many = True` (`core_model_loading.py:1447-1451`).

`WeightConverter.convert` (`core_model_loading.py:1460`) does four things:

1. `materialize_tensors()` waits on the futures and returns a fresh dict.
2. Each op runs in order, wrapped in `log_conversion_errors`.
3. Result keys are target-pattern shaped. They are expanded to full parameter names: the code finds a produced key inside the full layer name, splits around it, and re-attaches the prefix and suffix to every key (`core_model_loading.py:1485-1497`).
4. If a quantization operation was attached, it runs last.

So a converter collects source tensors, runs the op chain, and returns tensors under target names.

`WeightRenaming` has specialized subclasses:

- `PrefixChange` (`core_model_loading.py:1357`) adds or removes a dotted prefix, and builds the lookbehind regex itself.
- `GroupWeightRename` (`core_model_loading.py:1260`) applies N paired renames lazily. The first source is a guard: if a checkpoint is already converted, the guard is absent and the dependent renames do not run twice.

### The conversion operations

Every operation subclasses `ConversionOps` (`core_model_loading.py:81`). It implements `convert(input_dict, source_patterns, target_patterns, **kwargs) -> dict[str, list[Tensor]]` and a `reverse_op` property. The reverse op is what lets the library save back in the original checkpoint layout.

The core catalogue:

| operation | one line |
|---|---|
| `_IdentityOp` | Pass-through reverse op for dequantization, where the weight is already in target form. |
| `Chunk` | Split one tensor along `dim` into equal chunks, one per target; the count can come from a config attribute. |
| `Split` | Split one tensor along `dim` into pieces sized like each target parameter in the model. |
| `Concatenate` | Concatenate the collected tensors along `dim` into one target tensor. |
| `Interleave` | Deinterleave or interleave a dimension by reshape and transpose. |
| `MergeModulelist` | Stack a list of per-module tensors along `dim`, for example one tensor per expert. |
| `SplitModulelist` | Inverse of `MergeModulelist`: chunk a stacked tensor and squeeze the split dimension. |
| `Transpose` | Swap two dimensions; optionally skip the swap when the shape already matches the model parameter. |
| `Conv3dToLinear` | Flatten a Conv3d patch-embedding kernel into a 2D Linear weight. |
| `LinearToConv3d` | Reshape a 2D Linear weight back into a Conv3d kernel. |
| `FuseWeightNorm` | Fold `weight_g` and `weight_v` into `weight_g * weight_v / norm(weight_v)`. |
| `UnfuseWeightNorm` | Split a weight into weight-norm magnitude and direction. |
| `PermuteForRope` | Reorder head dimensions between complex RoPE and split sin/cos layout; can target a sub-config and selected layers. |
| `VisionFuseAndPermuteForRope` | Deprecated rope permutation plus concatenation for a vision backbone. |
| `VisionUnfuseAndPermuteForRope` | Deprecated inverse of the above. |
| `ErnieFuseAndSplitTextVisionExperts` | Many-to-many: split a module list per key and fuse per original module, for text and vision experts. |
| `ErnieSplitAndDecoupleTextVisionExperts` | The inverse many-to-many expert operation. |
| `Inkling2LoopDequantizeExperts` | Dequantize NVFP4 or MXFP8 expert weights to the model dtype. |
| `Inkling2LoopMergeMessageQueries` | Merge or split loop-layer message queries into one tensor. |
| `Inkling2UnpadVocab` | Drop padded vocabulary rows, or pad them back with zeros. |

There is no operation named `Permute`. The plain dimension swap is `Transpose`, and the RoPE permutation is `PermuteForRope`.

Quantization and integration modules define more operations outside the core file. Examples are `Mxfp4Dequantize` (`integrations/mxfp4.py`), `Fp8Quantize` (`integrations/finegrained_fp8.py`), `TorchAoDeserialize` (`integrations/torchao.py`), `Bnb4bitQuantize` (`integrations/bitsandbytes.py`), `CompressedTensorsDequantize` (`integrations/compressed_tensors.py`) and the GGUF `Dequantize` (`integrations/gguf/gguf_conversion_mapping.py`). §13 covers those.

### conversion_mapping.py: from architecture to converter list

`_build_checkpoint_conversion_mapping` (`conversion_mapping.py:174`) returns `{identifier: list[WeightTransform]}`. Identifiers are `model_type` strings such as `"mixtral"`, or class names such as `"LlavaModel"`.

The mixtral entry (`conversion_mapping.py:1533`) renames `.block_sparse_moe.` to `.mlp.` and merges expert weights:

```python
WeightConverter(
    source_patterns=[".experts.*.w1.weight", ".experts.*.w3.weight"],
    target_patterns=".experts.gate_up_proj",
    operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
)
```

`MergeModulelist` stacks the per-expert tensors of each source, and `Concatenate` joins the gate and up results. The qwen2-style MoE entry (`conversion_mapping.py:1560`) does the same for `gate_proj` and `up_proj`.

The mapping is lazy and cached. `get_checkpoint_conversion_mapping(model_type)` (`conversion_mapping.py:3097`) fills `_checkpoint_conversion_mapping_cache` on first use and returns a deep copy, so callers cannot mutate the cache. `_MODEL_TO_CONVERSION_PATTERN` (`conversion_mapping.py:50`) aliases families to a shared pattern, and the build copies the base list for each alias (`conversion_mapping.py:3086-3089`). `register_checkpoint_conversion_mapping` (`conversion_mapping.py:3107`) adds or replaces an entry, and records it in `USER_REGISTERED_MAPPINGS`.

Lookup is in `get_model_conversion_mapping` (`conversion_mapping.py:3152`):

1. A user `key_mapping` becomes `WeightRenaming` entries first.
2. For every `PreTrainedModel` submodule, including the root, look up the class name first, then `model_type`.
3. Custom-code submodules are skipped unless the user registered them.
4. A mapping is skipped if an ancestor module already claimed the same class or `model_type`.
5. For non-root modules, each transform gets `scope_prefix` set to the module path and `base_model_prefix` set to the model prefix.
6. Fusion transforms from `get_fusion_weight_transforms(model)` are appended, and a conflict raises `ValueError`.
7. The `"legacy"` list is appended last (`conversion_mapping.py:3257-3258`). It renames `LayerNorm.gamma/beta`, `weight_g/weight_v` and a duplicated `model.model` prefix.
8. The quantizer may rewrite the final list (`conversion_mapping.py:3260-3261`).

The order matters. During loading, all renamings apply in order, then at most one converter. During saving, it is reversed: converters first, then renamings (`core_model_loading.py:1763-1769`).

`extract_weight_conversions_for_model` (`conversion_mapping.py:3132`) is a simpler lookup by class name, then `model_type`. It has no caller in the library at this commit.

### fusion_mapping.py: changing the module itself

Fusion is different from conversion. Conversion changes weights for an unchanged module tree. Fusion changes the module tree at initialization.

`ModuleFusionSpec` (`fusion_mapping.py:42`) defines a family: which modules are eligible (`is_fusable`), how to recognize an already fused module (`is_fused`), how to build the replacement class (`make_fused_class`), and which weight transforms map the checkpoint to the new layout (`make_transforms`).

`_FUSION_REGISTRY` (`fusion_mapping.py:190`) holds one family at this commit: `"patch_embeddings"` with `PatchEmbeddingsFusionSpec` (`fusion_mapping.py:98`). It fuses a `Conv3d` patch embedding whose stride equals its kernel size, with no padding, no dilation and no groups, into a flattened `nn.Linear`. `_FusedPatchEmbeddingMixin` (`fusion_mapping.py:73`) keeps the original class, creates `linear_proj`, deletes `proj`, and implements `forward` as reshape, linear, reshape.

Discovery runs on a temporary meta model: `_discover_fusable_modules` (`fusion_mapping.py:142`) instantiates `cls(config)` under `torch.device("meta")`, scans `named_modules()`, filters by regex and `is_fusable`, and caches the class-to-class patch map per `(fusion_name, cls)`. `get_fusion_patch_mapping` (`fusion_mapping.py:210`) returns the mapping that `apply_patches` consumes. `get_fusion_weight_transforms` (`fusion_mapping.py:225`) returns `Conv3dToLinear` plus a bias rename, so the checkpoint still loads into the fused module.

The loader needs this because the checkpoint stores a Conv3d kernel while the model now has a Linear weight. Without the transform, the key would match but the shape would not. A common q/k/v fusion example is not a `ModuleFusionSpec` here. It is a `WeightConverter` with `Concatenate` in `conversion_mapping.py`, as in the mixtral and qwen2 MoE entries.

### The loading plan: what is in memory, and when

The design keeps peak memory close to the final model size.

- The skeleton is on meta, so it costs nothing.
- For safetensors, the state dict holds lazy slices. Bytes are read only when `_materialize_copy` indexes a slice with `tensor[...]` (`core_model_loading.py:1521-1526`).
- Materialization runs on a `ThreadPoolExecutor` with `GLOBAL_WORKERS = min(4, os.cpu_count() or 4)` (`core_model_loading.py:1518`). The comment says more threads make I/O slower. Without a pool, `spawn_materialize` returns a deferred callable, so reads happen only when the converter asks.
- The pool is disabled when `HF_DEACTIVATE_ASYNC_LOAD` is true, when the device map contains `"disk"`, or when the model is quantized on the fly (`core_model_loading.py:1928-1935`). Disk offload needs strict memory control, and on-the-fly quantization must not let the reader outrun the quantizer.
- Operations free inputs as soon as they are consumed. `Concatenate` and `MergeModulelist` call `input_dict.pop(...)` before stacking (`core_model_loading.py:214`, `283`).
- `force_cpu=True` converts very large parameters on CPU and moves the result afterwards (`core_model_loading.py:2005-2010`, `2049-2050`).
- Parameters mapped to `"disk"` go to the offload folder. `offload_and_maybe_resave_param` reuses the original file when only a rename was applied, and resaves otherwise (`core_model_loading.py:1678`).

The order is deterministic: sorted keys, converters in insertion order, ops in declared order.

### Installing one parameter

`set_param_for_module` (`core_model_loading.py:1628`) turns a loaded tensor into a model attribute:

- `_extra_state` keys go through `set_extra_state`.
- If the module has no such attribute, the key is unexpected.
- A plain tensor is wrapped in `nn.Parameter`, with `requires_grad` copied from the reference and only for floating types.
- The key is discarded from `missing_keys`.
- If the shape differs from the model parameter, except for parameters the quantizer still needs to quantize, a `(name, ckpt_shape, model_shape)` tuple goes to `mismatched_keys`.
- For DTensor references, the local tensor is wrapped back with `_dtensor_from_local_like`.
- `param._is_hf_initialized = True` is set before `setattr`. This flag stops `initialize_weights` from overwriting the loaded value.

### Missing, unexpected and mismatched keys

At the start, every model key is missing. During loading, keys are discarded from that set as they are installed. Checkpoint keys that match nothing become unexpected. Shape differences become mismatched.

Pipeline parallelism adds one bucket. `_add_unmatched_checkpoint_key` (`core_model_loading.py:1784`) asks the pipeline stage whether another rank owns the key. If yes, it goes to `skipped_pp_keys`, not `unexpected_keys`.

`_adjust_missing_and_unexpected_keys` (`modeling_utils.py:5013`) removes keys covered by `_keys_to_ignore_on_load_missing` and `_keys_to_ignore_on_load_unexpected`. It also adds patterns for old `rotary_emb.inv_freq` and old persistent `position_ids` buffers.

The user sees the terminal report from `log_state_dict_report` (`loading_report.py:273`). `LoadStateDictInfo.create_loading_report` (`loading_report.py:196`) builds a table with one row per key group, colored by status:

- `UNEXPECTED` in orange: fine when loading a different task or architecture.
- `MISSING` in red: these parameters were newly initialized.
- `MISMATCH` in yellow, with both shapes.
- `CONVERSION` in purple, with the traceback text.
- `OWNED` and `SKIPPED` for pipeline ranks.

`update_key_name` (`loading_report.py:43`) compresses keys, so `layers.0.x` and `layers.1.x` become `layers.{0, 1}.x`. If nothing is wrong, no report is printed. After the report, the function raises for conversion errors, and raises for mismatched keys unless `ignore_mismatched_sizes=True`.

With `output_loading_info=True`, `from_pretrained` returns `loading_info.to_dict()` next to the model (`modeling_utils.py:4552`). The dict has `missing_keys`, `unexpected_keys`, `mismatched_keys` and `error_msgs`, but not `conversion_errors`.

### Tied weights

Tying means two parameters share one storage, for example `lm_head.weight` and `model.embed_tokens.weight`.

During loading, tying happens late, in `_finalize_model_loading` (`modeling_utils.py:4677`), in this order:

1. `mark_tied_weights_as_initialized` marks every tied parameter with `_is_hf_initialized`. Tied embeddings are huge, so initializing them would be wasted work (`modeling_utils.py:5047`).
2. `_move_missing_keys_from_meta_to_device` gives real storage to missing and mismatched parameters, skipping tied keys (`modeling_utils.py:4930`).
3. `_initialize_missing_keys` calls `initialize_weights`. Modules with the flag are skipped (`modeling_utils.py:4977`).
4. `tie_weights(missing_keys=..., recompute_mapping=False)` performs the tying (`modeling_utils.py:2548`).
5. `_adjust_missing_and_unexpected_keys` cleans the report.
6. The report is logged in a `finally` block, so it prints even if a step raises.

Tying is symmetric during loading because a checkpoint may store only one of the two names. If the mapping says "tie target to source" but the source is missing and the target exists, the code swaps them and ties the one that exists (`modeling_utils.py:2596-2598`). If both exist with different values, it warns and does not tie, because the config is then wrong. If both are missing, the code looks at later tied pairs for a present backup. If none is found, it warns and leaves the key missing.

### Where the quantizer plugs in

The V5 loader has no per-key `check_quantized_param` / `create_quantized_param` hooks. Quantization is expressed as more `ConversionOps` attached to the same converters. The call sites in the loading path are:

| hook | where it is called |
|---|---|
| `update_attn_implementation` | `from_pretrained`, through `get_hf_quantizer` (`quantizers/auto.py:383`). |
| `validate_environment`, `update_device_map` | `get_hf_quantizer` (`auto.py:378-382`), and after an auto device map is computed (`integrations/accelerate.py:375-376`). |
| `update_dtype` | `_get_dtype` (`modeling_utils.py:885-886`). |
| `read_header` | `from_pretrained`, for GGUF, before the dtype is settled (`modeling_utils.py:4422-4424`). |
| `preprocess_model` | `from_pretrained`, after instantiation and before loading (`modeling_utils.py:4463-4469`). |
| `get_state_dict` | `from_pretrained`, for GGUF (`modeling_utils.py:4471-4472`). |
| `update_weight_conversions` | `get_model_conversion_mapping` (`conversion_mapping.py:3260-3261`). |
| `param_needs_quantization` | `convert_and_load_state_dict_in_model` (`core_model_loading.py:1972-1976`) and the shape check in `set_param_for_module` (`core_model_loading.py:1663`). |
| `get_quantize_ops` | Attached as `mapping.quantization_operation` (`core_model_loading.py:1977-1978`), then run inside `WeightConverter.convert` or `WeightRenaming.convert`. |
| `get_new_dtype` | `convert_and_load_state_dict_in_model` for pre-quantized checkpoints (`core_model_loading.py:1988-1989`). |
| `postprocess_model` | `from_pretrained`, after loading (`modeling_utils.py:4536-4540`). |

Two details matter. `has_on_the_fly_quantization` disables the read thread pool (`core_model_loading.py:1927`). And `param_element_size` is used when computing module sizes for the device map, so a quantized parameter is budgeted at its packed size (`integrations/accelerate.py:179-181`).

### safetensors_conversion.py: upgrading old .bin checkpoints

`.bin` checkpoints can carry arbitrary pickle code, and they cannot be memory-mapped per tensor. This module converts a repo to safetensors once, through a Hub PR, so later loads are safer and faster.

`auto_conversion` (`safetensors_conversion.py:87`) creates an `HfApi` client, calls `get_conversion_pr_reference`, then resolves the safetensors file or index at that PR revision. `get_conversion_pr_reference` (`safetensors_conversion.py:59`) looks for an open PR titled ``Adding `safetensors` variant of this model``. `previous_pr` (`safetensors_conversion.py:12`) accepts it only if the PR's parent commit is the current main commit, and, for public repos, only if the author is `SFconvertbot`. This avoids loading weights from a stranger's PR.

If no valid PR exists, `spawn_conversion` (`safetensors_conversion.py:23`) posts the model id, the private flag and the token to the Gradio API of `https://safetensors-convert.hf.space`, and follows the server-sent events until the status is `complete`. Then the PR is looked up again. If it is still absent, an `OSError` explains that the repo has neither `pytorch_model.bin` nor `model.safetensors`, and suggests `use_safetensors=False` when a variant was requested.

In `from_pretrained`, errors are ignored when conversion is only a background improvement (`ignore_errors_during_conversion=True`), and raised when safetensors was explicitly requested.

### GGUF: weights from a GGUF file

GGUF is a single-file format from `llama.cpp`, with metadata plus quantized tensors. `load_gguf_checkpoint` (`modeling_gguf_pytorch_utils.py:572`) reads it with `gguf.GGUFReader`.

The metadata pass maps GGUF keys to config and tokenizer keys through `GGUF_TO_TRANSFORMERS_MAPPING` (`modeling_gguf_pytorch_utils.py:39`), built from `GGUF_CONFIG_MAPPING` and `GGUF_TOKENIZER_MAPPING`. Architecture names are normalized, for example `qwen2moe` to `qwen2_moe` and `minimax-m2` to `minimax_m2` (`modeling_gguf_pytorch_utils.py:629-636`). Special cases fill derived config fields: StableLM reads `qkv_bias` from tensor names, Gemma3 becomes `gemma3_text`, and GPT-OSS rebuilds `rope_scaling` from metadata.

When tensors are requested, the GGUF-to-HF name map is built by `get_gguf_hf_weights_map` (`modeling_gguf_pytorch_utils.py:482`). It walks the HF model state dict, asks the `gguf` tensor name map for each GGUF name, and recurses into child modules to handle models converted from a base-model class. Per-architecture `TensorProcessor` subclasses (`TENSOR_PROCESSORS`, `modeling_gguf_pytorch_utils.py:456`) fix layout differences:

- `LlamaTensorProcessor` reverses the RoPE permutation on Q and K.
- `Qwen2MoeTensorProcessor` and `MiniMaxM2TensorProcessor` merge gate and up expert tensors into `gate_up_proj`.
- `GptOssTensorProcessor` splits stacked expert tensors and interleaves combined gate/up tensors.
- `MambaTensorProcessor` adds a dimension and applies `log(-x)` to `ssm_a`.

Each tensor is dequantized with `gguf.dequantize`, processed, mapped to its HF name, and cast to `torch_dtype`. The result is a normal dict of tensors, which then goes through the same `convert_and_load_state_dict_in_model` path.

In V5 this legacy path is used only for architectures the new GGUF loader does not support. `GgufHfQuantizer.get_state_dict` (`quantizers/quantizer_gguf.py:125-135`) calls `load_gguf_state_dict` for supported architectures and falls back to `load_gguf_checkpoint` otherwise. §13 covers the newer packed path.

### After loading: finalize and return

Back in `from_pretrained` (`modeling_utils.py:4512-4554`):

- `_finalize_model_loading` ties weights, initializes what is missing, and logs the report.
- `model.eval()` turns off dropout, and `set_use_kernels` applies Hub kernels if enabled.
- The generation config and custom `generate` are loaded for generative models.
- `accelerate_dispatch` installs hooks with `dispatch_model` when the device map spans several devices or contains `"disk"` (`integrations/accelerate.py:401`).
- `hf_quantizer.postprocess_model` runs, usually a no-op, for example to drop the quant config after dequantization.
- Adapters are loaded if one was found, then the model is returned, or `(model, loading_info)` with `output_loading_info=True`.

## Key data structures

`WeightTransform` (`core_model_loading.py:990`, `__slots__`):

| field | type | meaning |
|---|---|---|
| `source_patterns` | `list[str]` | Checkpoint-side regex fragments, normalized to a list at assignment. |
| `target_patterns` | `list[str]` | Model-side regex fragments. |
| `compiled_sources` | `re.Pattern` | One alternation regex with a named group per source pattern. |
| `collected_tensors` | `dict[str, list[Future]]` | Per source pattern, the scheduled tensors. |
| `layer_targets` | `dict[str, set[str]]` | Target key to its source keys. Recorded by `add_tensor`, not read anywhere at this commit. |
| `quantization_operation` | `ConversionOps or None` | Attached by the loader when the parameter needs quantization. |
| `distributed_operation` | `Any` | Declared and set to `None`. Nothing assigns it at this commit. |
| `scope_prefix`, `base_model_prefix` | `str or None` | Restrict matching to a sub-module path. |
| `_original_source_patterns`, `_original_target_patterns` | `list[str]` | Kept for `reverse_transform`. |
| `_was_used` | `bool` | True once any key matched. |

`WeightConverter` (`core_model_loading.py:1433`) adds:

| field | type | meaning |
|---|---|---|
| `operations` | `list[ConversionOps]` | The op chain, applied in order. |
| `force_cpu` | `bool` | Convert on CPU, then move the result. |

`LoadStateDictInfo` (`loading_report.py:156`):

| field | type | meaning |
|---|---|---|
| `missing_keys` | `set[str]` | Model keys not found in the checkpoint. |
| `unexpected_keys` | `set[str]` | Checkpoint keys not used by the model. |
| `skipped_pp_keys` | `set[str]` | Keys owned by another pipeline stage. |
| `mismatched_keys` | `set[tuple[str, tuple, tuple]]` | Name, checkpoint shape, model shape. |
| `error_msgs` | `list[str]` | Errors that must be raised. |
| `conversion_errors` | `dict[str, str]` | Tracebacks from failed conversions. |

`LoadStateDictConfig` (`modeling_utils.py:171`) bundles what `_load_pretrained_model` needs: `device_map`, `dtype`, `dtype_plan`, `hf_quantizer`, `weight_mapping`, `sharded_metadata`, `disk_offload_folder`, `offload_buffers`, `device_mesh`, `weights_only`, `use_safetensors`, `download_kwargs`, `disable_mmap`. Its `is_quantized` property is simply `hf_quantizer is not None`.

## Pseudocode

Simplified. The real code is in `core_model_loading.py:1810-2082`.

```python
def convert_and_load_state_dict_in_model(model, state_dict, load_config, disk_offload_index=None):
    meta_state = model.state_dict()          # every key, still on meta
    info = LoadStateDictInfo(missing_keys=set(meta_state), unexpected_keys=set(),
                             mismatched_keys=set(), conversion_errors={}, error_msgs=[])
    renamings = [t for t in load_config.weight_mapping if isinstance(t, WeightRenaming)]
    converters = [t for t in load_config.weight_mapping if isinstance(t, WeightConverter)]
    pattern_to_converter = {p: c for c in converters for p in c.source_patterns}

    thread_pool = None if offloading_or_online_quant(load_config) else ThreadPoolExecutor(GLOBAL_WORKERS)
    to_load = {}                             # first target key -> converter instance

    for key, tensor in sorted(state_dict.items(), key=lambda kv: dot_natural_key(kv[0])):
        new_key, matched = rename_source_key(key, renamings, converters,
                                             model.base_model_prefix, meta_state)
        if new_key not in meta_state and key in meta_state:
            new_key, matched = rename_source_key(key, [], [],
                                                 base_model_prefix=model.base_model_prefix,
                                                 meta_state_dict=meta_state)
        if new_key not in meta_state:
            record_unexpected(new_key, matched, info, model, pattern_to_converter)
            continue

        converter = to_load.setdefault(new_key, deepcopy(pattern_to_converter[matched])
                                       if matched else WeightRenaming(key, new_key))
        if needs_quantization(model, new_key):
            converter.quantization_operation = hf_quantizer.get_quantize_ops()
        dtype = pick_dtype(load_config, new_key, meta_state[new_key], tensor)
        device = get_device(load_config.device_map, new_key, valid_torch_device=True)
        shard = DtensorShardOperation(meta_state[new_key]) if is_dtensor(meta_state[new_key]) else None
        future = spawn_materialize(thread_pool, tensor, device, dtype, sharding_op=shard)
        converter.add_tensor(new_key, key, matched or key, future)

    try:
        for first_target, converter in to_load.items():
            try:
                realized = converter.convert(first_target, model=model, config=model.config,
                                             hf_quantizer=load_config.hf_quantizer, loading_info=info)
                for target, param in realized.items():
                    if offloaded(target):
                        disk_offload_index = offload_and_maybe_resave_param(
                            target, param, info, load_config.disk_offload_folder,
                            disk_offload_index, converter)
                    else:
                        set_param_for_module(model, target, param, info, load_config.hf_quantizer)
            except SkipParameters:
                continue
    finally:
        if thread_pool:
            thread_pool.shutdown(wait=False, cancel_futures=True)

    model._weight_conversions = [t for t in load_config.weight_mapping if t.was_used()]
    return info, disk_offload_index
```

Simplified converter chain, from `WeightConverter.convert` (`core_model_loading.py:1460`):

```python
class WeightConverter(WeightTransform):
    def convert(self, layer_name, model=None, config=None, hf_quantizer=None, loading_info=None):
        tensors = self.materialize_tensors()   # wait for futures, drop the internal dict
        for op in self.operations:            # e.g. [MergeModulelist(dim=0), Concatenate(dim=1)]
            tensors = op.convert(tensors,
                                 source_patterns=self.source_patterns,
                                 target_patterns=self.target_patterns,
                                 full_layer_name=layer_name,
                                 model=model, config=config)
        # produced keys are relative: expand them to full parameter names
        prefix, _, suffix = layer_name.partition(first_produced_key_inside_layer_name)
        tensors = {prefix + k + suffix: v for k, v in tensors.items()}
        if hf_quantizer and self.quantization_operation:
            tensors = self.quantization_operation.convert(tensors, self.source_patterns,
                                                          self.target_patterns, full_layer_name=layer_name)
        return tensors
```

## Knobs

| knob | where it is read | effect |
|---|---|---|
| `dtype` / `torch_dtype` | `from_pretrained` (`modeling_utils.py:4226`), `_get_dtype` (813) | Target dtype; `"auto"` reads config, index metadata or the first weight. |
| `device_map` | `check_and_set_device_map` (`integrations/accelerate.py:98`), `_get_device_map` (340) | Places modules on devices, or `"disk"`. |
| `max_memory` | `_get_device_map` (`integrations/accelerate.py:354-373`) | Memory budget per device for `device_map="auto"`. |
| `offload_folder`, `offload_buffers` | `_load_pretrained_model` (`modeling_utils.py:4581-4589`), `offload_and_maybe_resave_param` | Where disk-offloaded weights are written. |
| `use_safetensors` | `_get_resolved_checkpoint_files` (`modeling_utils.py:594-624`) | Prefer safetensors or force `.bin`. |
| `variant` | `_get_resolved_checkpoint_files` (`modeling_utils.py:595`) | Load `model.<variant>.safetensors`. |
| `subfolder` | `_get_resolved_checkpoint_files` (`modeling_utils.py:558`) | Look inside a subfolder of the repo. |
| `weights_only` | `load_state_dict` (`modeling_utils.py:319`), `_load_pretrained_model` | Restrict `torch.load` to safe types. |
| `disable_mmap` | `load_state_dict` (`modeling_utils.py:333-334`), `_load_pretrained_model` (4630) | Read safetensors fully instead of mmap. Auto-enabled on `hf-mount`. |
| `fusion_config` / `config.fusion_config` | `from_pretrained` (`modeling_utils.py:4433-4435`), `get_init_context` (3831) | Enables module fusion before instantiation. |
| `key_mapping` | `get_model_conversion_mapping` (`conversion_mapping.py:3175`) | Extra user renames, applied first. |
| `ignore_mismatched_sizes` | `log_state_dict_report` (`loading_report.py:315`) | Downgrade shape mismatches from error to report. |
| `output_loading_info` | `from_pretrained` (`modeling_utils.py:4552`) | Return the loading info dict with the model. |
| `gguf_file` | `from_pretrained` (`modeling_utils.py:4239`, `4422`) | Load weights from a GGUF file. |
| `quantization_config` | `get_hf_quantizer` (`quantizers/auto.py:338`) | Selects and configures the quantizer. |
| `config.transformers_weights` | `_get_resolved_checkpoint_files` (`modeling_utils.py:559`, `4405`) | Explicit checkpoint filename from the config. |
| `save_original_format` | `save_pretrained` (`modeling_utils.py:3338`, `3549`) | On save, revert conversions to the checkpoint layout. |
| `HF_DEACTIVATE_ASYNC_LOAD` | `convert_and_load_state_dict_in_model` (`core_model_loading.py:1929`) | Disables the read thread pool. |
| `DISABLE_SAFETENSORS_CONVERSION` | `_get_resolved_checkpoint_files` (`modeling_utils.py:667`) | Blocks the automatic safetensors conversion PR. |
| `USE_HUB_KERNELS` | `_kernels_enabled` (`integrations/hub_kernels.py:66-67`) | Global switch for Hub kernels, read in `from_pretrained` (4437). |
| Offline mode | `from_pretrained` (`modeling_utils.py:4261`), conversion guard (665) | Forces local files and stops conversion. |

## How it connects

- It gets the config object and lazy-import entry points from §01.
- It relies on §02 for the module tree, `_init_weights`, `tie_weights`, `all_tied_weights_keys`, `base_model_prefix` and `_keys_to_ignore_on_load_*`.
- §04 calls it: `AutoModel.from_pretrained` resolves a class, then calls this `from_pretrained`.
- It feeds §05: attention implementation is set on the config before instantiation, and kernel replacements are applied in the init context.
- §06 is the worked example. Qwen3 and Qwen3-MoE exercise tied embeddings, MoE expert merging and safetensors shards.
- §13 owns the quantizer lifecycle. Here we only show where each hook is called.
- §14 owns tensor parallelism, pipeline parallelism and distributed checkpointing. Here we only show `DtensorShardOperation` sharding on read and the pipeline `skipped_pp_keys` bucket.
- The save path mirrors it: `save_pretrained` calls `revert_weight_conversion` (`core_model_loading.py:2085`), which reverses each used transform with its `reverse_op` and writes the original checkpoint layout.

## Not confirmed

- `WeightTransform.distributed_operation` is declared and set to `None`, but nothing in the tree assigns it at commit 810061e.
- `WeightTransform.layer_targets` is filled by `add_tensor`, but no code reads it at this commit.
- `extract_weight_conversions_for_model` has no caller in the library at this commit.
- One may look for `check_quantized_param`, `create_quantized_param`, `update_missing_keys` and `HfQuantizer.integrate`. These methods do not exist at commit 810061e. Only comments in `quantizer_hqq.py` and `quantizer_quanto.py` still name `create_quantized_param`. The V5 loader replaced them with `param_needs_quantization`, `get_quantize_ops`, `get_new_dtype` and `update_weight_conversions` (not confirmed: whether every quantizer is migrated).
- A common q/k/v fusion example for `fusion_mapping.py` does not match this commit. `_FUSION_REGISTRY` holds only `patch_embeddings`. QKV fusion is written as `WeightConverter` plus `Concatenate` in `conversion_mapping.py`.
- There is no `Permute` conversion op. The dimension swap is `Transpose`, and the RoPE permutation is `PermuteForRope`.
- Peak-memory behavior is derived from code structure (lazy slices, popped inputs, one converter at a time). The code contains no memory measurement, so exact numbers are not confirmed.
