# 07. Models and weight loading

> Scope: `python/sglang/srt/models/` (296 model modules: `llama.py`, `qwen*.py`, `deepseek*.py`, `mixtral.py`, ...), `python/sglang/srt/models/registry.py`, `python/sglang/srt/model_loader/` (`loader.py`, `weight_utils.py`, `post_load.py`, `expert_pack*`), `python/sglang/srt/layers/linear.py`, `python/sglang/srt/layers/quantization/`. Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["HF config: architectures list"] --> B["ModelRegistry.resolve_model_cls"]
  B --> C["Model class from models/llama.py, models/qwen.py, ..."]
  D["LoadConfig: load format, dtype, quant"] --> E["get_model_loader"]
  E --> F["BaseModelLoader subclass"]
  F --> G["_prepare_weights: safetensors shards, GGUF, sharded state, presharded, remote"]
  G --> H["weight iterator: name, tensor"]
  H --> I["model.load_weights: weight_loader per layer"]
  I --> J["Linear layers: ColumnParallel, RowParallel, QKV, Merged"]
  I --> K["Quant methods: fp8, AWQ, GPTQ, modelopt, compressed-tensors"]
  J --> L["post_load_weights: process_weights_after_loading"]
  K --> L
  L --> M["Model ready for KV pools and CUDA graphs"]
```

The model layer has two halves: a registry that maps an architecture name from the Hugging Face config to a Python class, and a loader that streams checkpoint tensors into that class with the right sharding for tensor, pipeline and expert parallelism.

## What this part does

- **In:** a model path or repo id, a Hugging Face config, a load format, dtype and quantization settings, and a parallel layout (TP/PP/EP).
- **Out:** an `nn.Module` whose weights are sharded correctly for this rank, with quantized modules already processed for inference.
- **Why it exists:** checkpoints are written in one layout and served in another. A single 70B checkpoint may be split across 8 GPUs by tensor parallel, 2 by pipeline parallel, and its experts across 8 ranks. The loader does that mapping once at startup, and the model classes define the forward that consumes it.

## File map

| Path | One line |
| - | - |
| `models/registry.py` | `_ModelRegistry`: architecture name → class; `import_model_classes` scans a package for modules with an `EntryClass`. |
| `models/*.py` | One module per model family, each exporting `EntryClass` (one class or a list). 296 files. |
| `model_loader/loader.py` | `BaseModelLoader` and its subclasses (4,712 lines). |
| `model_loader/__init__.py` | `get_model(model_config, load_config, device_config)`. |
| `model_loader/weight_utils.py` | Finding and iterating safetensors/bin shards, index files, download. |
| `model_loader/post_load.py` | Post-load fixups. |
| `model_loader/checkpoint_quantization.py`, `expert_pack*` | Quantization at load, expert packing. |
| `layers/linear.py` | `ReplicatedLinear`, `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear`, `RowParallelLinear`, and their `weight_loader`s. |
| `layers/quantization/` | Quant methods and kernels: `fp8.py`, `awq/`, `gptq/`, `compressed_tensors/`, `modelopt_quant.py`, `blockwise_int8.py`, `bitsandbytes.py`, `gguf.py`, `mxfp4_*`, `marlin_utils*`, and more. |

## How it works, step by step

### 1. The model registry

`models/registry.py` keeps a dict from architecture name to class. The mechanism is a package scan: `import_model_classes("sglang.srt.models")` imports every module in the package and looks for a module-level `EntryClass`. A module can export one class or a list (LLaMA exports a list, line 935, for its variants). The class `__name__` is the architecture key.

`ModelRegistry.resolve_model_cls(architectures)` takes the HF config's `architectures` list and returns the first supported class. There is a fast path: if the first architecture is already registered, it returns without importing the default package. `SGLANG_EXTERNAL_MODEL_PACKAGE` lets a deployment register its own models, and `SGLANG_DISABLED_MODEL_ARCHS` skips modules at import time.

### 2. The loader family

`get_model_loader(load_config, model_config)` (`loader.py`, line 4555) picks a loader from the load format and the model's quantization:

| Loader | When |
| - | - |
| `DefaultModelLoader` | Normal Hugging Face safetensors/bin checkpoints. |
| `LayeredModelLoader` | Load layer by layer to cut peak memory. |
| `QuantizedRLModelLoader` | Quantized checkpoints with rebinding. |
| `DummyModelLoader` | Random weights for tests. |
| `ShardedStateLoader` | `--load-format sharded_state`, one file per rank. |
| `PreshardedModelLoader` | `--load-format presharded`, dumps and reuses per-rank shards with checksum verification. |
| `BitsAndBytesModelLoader` | 4/8-bit bitsandbytes. |
| `GGUFModelLoader` | GGUF files. |
| `RemoteInstanceModelLoader` | Weights from another running instance (NCCL or transfer engine). |
| `RemoteModelLoader` | Weights over a remote KV or filesystem. |
| `IncModelLoader` | Intel Neural Compressor / AutoRound int8. |
| `ModelOptModelLoader` | NVIDIA ModelOpt fp8/fp4/mixed, with calibration or export. |
| `RunaiModelStreamerLoader` | Streaming from object storage. |

`get_model` (`model_loader/__init__.py`) resolves shared-expert layout, picks the loader, and calls `loader.load_model`.

### 3. Preparing weights

`DefaultModelLoader._prepare_weights` (line 607) finds the checkpoint: the path or a ModelScope/Hugging Face download, the weight files (`*.safetensors`, `*.bin`, or a GGUF file), the index JSON, and the revision. `_select_safetensors_files` picks shards. `_get_weights_iterator` (line 750) yields `(name, tensor)` pairs, optionally on a background thread, optionally streaming.

SGLang supports "already quantized" checkpoints (`_is_already_quantized`) and online quantization. `_get_quantization_config` / `built_quant_config` build the quant config that the model's linear layers will use.

### 4. Building the model

`construct_model` (line 1160) calls `_initialize_model` (line 349): resolve the class from the registry, build it under a device/dtype context, and attach quant methods. `load_weights_and_postprocess` (line 1213) then streams weights through `model.load_weights(weights)` and runs `postprocess_weights`.

### 5. Linear layers and sharding

`layers/linear.py` is where a checkpoint tensor is cut for this rank:

- `ReplicatedLinear`: every rank holds the full weight.
- `ColumnParallelLinear`: the output dim is split across TP ranks; each rank holds a slice of the columns.
- `MergedColumnParallelLinear`: several checkpoint tensors are concatenated into one fused weight (e.g. gate and up projections), then column-sharded.
- `QKVParallelLinear`: the fused Q, K, V weight, handling grouped-query attention where the KV head count differs from the Q head count.
- `RowParallelLinear`: the input dim is split; each rank computes a partial sum and the results are all-reduced.

Each class implements `weight_loader(param, loaded_weight)`, which knows the shard offsets, the shard id for merged tensors, and how to handle quantized scale tensors (`weight_loader_v2` for the newer parameter classes, `_load_fused_module_from_checkpoint`, `_load_qkv_block_scale`). A `QKVParallelLinear` on a GQA model must map 8 Q heads and 2 KV heads correctly when the checkpoint stores them fused.

### 6. Quantization

`layers/quantization/` holds one method per scheme: `fp8.py` (block and per-tensor FP8 with its own kernels), `awq/`, `gptq/`, `compressed_tensors/`, `modelopt_quant.py`, `blockwise_int8.py`, `bitsandbytes.py`, `gguf.py`, `mxfp4_flashinfer_cutlass_moe.py`, Marlin utilities for mixed formats, and KV-cache quantization (`kv_cache.py`, `kvfp4_tensor.py`, `fp4_kv_cache_quant_method.py`). A quant method typically:

1. declares its parameter classes and scales on the module,
2. implements `create_weights`,
3. implements `process_weights_after_loading` to repack into the kernel's layout,
4. implements `apply` for the forward.

The method is chosen from the checkpoint config (`quantization_config` in the HF config) or forced by `--quantization`.

### 7. Post-load

After all tensors are in, `post_load_weights` and the model's own `process_weights_after_loading` hooks run: repacking, fusing, scale computation, and any layout change the kernels need. Then the memory pools are sized (§04), attention backends are built (§06), and CUDA graphs capture the forward (§05).

### 8. Runtime weight updates

The same linear structure supports live updates: `weight_updater.py` in `model_runner_components/`, `update_weights_from_disk` / `update_weights_from_tensor` in the HTTP API, and the remote instance loaders. LoRA adapters are loaded and unloaded through `LoRAManager` without touching the base weights (§12).

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `_ModelRegistry` | `models/registry.py` | `models: dict[str, type[nn.Module]]`, registration package names. |
| `LoadConfig` | `configs/load_config.py` | `load_format`, dtype, modelopt config, download dir, quantization. |
| `BaseModelLoader` | `model_loader/loader.py` | `load_config`; `load_model(model_config, device_config)`. |
| `LinearBase` | `layers/linear.py` | `input_size`, `output_size`, `tp_size`, `tp_rank`, quant method, parameters. |
| `ColumnParallelLinear` / `RowParallelLinear` / `QKVParallelLinear` / `MergedColumnParallelLinear` | `layers/linear.py` | Parallel layout plus `weight_loader`. |
| Quant method | `layers/quantization/*` | Parameter classes, scales, `create_weights`, `process_weights_after_loading`, `apply`. |

## Pseudocode

Loading, simplified:

```python
def get_model(model_config, load_config, device_config):
    loader = get_model_loader(load_config, model_config)

    model_cls, arch = ModelRegistry.resolve_model_cls(hf_config.architectures)
    model = model_cls(config=hf_config, quant_config=loader.model_quant_config(model_config))

    weights = loader._get_weights_iterator(model_config)   # (name, tensor) stream
    model.load_weights(weights)                            # per-layer weight_loader
    loader.postprocess_weights(model, target_device)       # repack, fuse, quantize
    return model.eval()
```

A tensor-parallel column load, simplified:

```python
def weight_loader(self, param, loaded_weight):
    shard_size = param.data.size(output_dim) // tp_size
    start = shard_size * tp_rank
    param.data.copy_(loaded_weight.narrow(output_dim, start, shard_size))
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--model-path` | `_prepare_weights` | Checkpoint location. |
| `--load-format` (`auto`, `safetensors`, `pt`, `dummy`, `sharded_state`, `presharded`, `gguf`, `bitsandbytes`, `remote`, ...) | `get_model_loader` | Which loader. |
| `--dtype` (`auto`, `float16`, `bfloat16`, `float32`) | `_initialize_model` | Model dtype. |
| `--quantization` | quant method selection | Force a scheme instead of reading the checkpoint. |
| `--tp-size`, `--pp-size`, `--ep-size` | `layers/linear.py`, model classes | Sharding layout. |
| `--revision` | `_prepare_weights` | Checkpoint revision. |
| `--download-dir` | `_prepare_weights` | Where to cache downloads. |
| `--model-loader-extra-config` | `_validate_default_loader_extra_config` | Per-loader options (prefetch, streaming). |
| `--enable-multithread-loading` | weight iterator | Background loading thread. |
| `--dist-load-addr` / remote instance flags | `RemoteInstanceModelLoader` | Load weights from another instance. |

## How it connects

- **← From §01:** the engine calls `get_model` during scheduler startup.
- **← From §05:** `ModelRunner.load_model` builds the model and gives it to the graph runners.
- **← From §04:** the KV cache layout must match the model's attention type; the configurator reads the model config.
- **← From §06:** attention layers are `RadixAttention` modules chosen by the model class.
- **→ To §08:** the logits processor and sampler sit after the model's output.
- **→ To §11:** TP/PP/EP sharding of weights follows the parallel config.
- **→ To §12:** the multimodal encoder and LoRA adapters attach to the loaded model.

## Not confirmed

- The exact set of supported quantization schemes changes often; the list above is what the directory contains, not a compatibility matrix.
- `presharded` checksum and dump details are only summarized.
- I did not verify every model module's `EntryClass` export; the registry mechanism is confirmed for LLaMA and the package scan.
- The download/cache path logic for ModelScope and Hugging Face is only outlined.
