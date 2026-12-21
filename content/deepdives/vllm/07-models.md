# 07. Models, layers and weight loading

> Scope: `vllm/model_executor/models/` (registry, interfaces, utils, one decoder model, the Transformers backend), `vllm/models/` (new hardware-isolated model folders), `vllm/model_executor/model_loader/`, `vllm/model_executor/layers/` (linear, embedding, norm, rotary, activation, logits, fused MoE, mamba, pooler), `vllm/model_executor/custom_op.py`, `parameter.py`, `utils.py`, `offloader/`, `warmup/`, `vllm/transformers_utils/` (config loading), `vllm/model_inspection.py`. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    accTitle: In one picture
    accDescr: Flowchart: Model name, e.g. Qwen/Qwen3-8B; transformers_utils/config.py get_config(); hf_config.architectures, e.g. Qwen3ForCausalLM; ModelRegistry.resolve_model_cls(); Native ...
    A["Model name, e.g. Qwen/Qwen3-8B"] --> B["transformers_utils/config.py get_config()"]
    B --> C["hf_config.architectures, e.g. Qwen3ForCausalLM"]
    C --> D["ModelRegistry.resolve_model_cls()"]
    D --> E1["Native class in model_executor/models/"]
    D --> E2["Hardware-isolated class in vllm/models/"]
    D --> E3["Transformers backend class"]
    E1 --> F["model_loader get_model_loader() by load_format"]
    E2 --> F
    E3 --> F
    F --> G["BaseModelLoader.load_model()"]
    G --> H["initialize_model(): build nn.Module on GPU, empty params"]
    H --> I["Layers: QKVParallelLinear, RowParallelLinear, VocabParallelEmbedding, RMSNorm, FusedMoE"]
    G --> J["DefaultModelLoader.load_weights()"]
    J --> K["safetensors_weights_iterator yields name, tensor"]
    K --> L["model.load_weights() with AutoWeightsLoader and WeightsMapper"]
    L --> M["param.weight_loader narrows this TP rank slice and copies"]
    G --> N["process_weights_after_loading(): quant repack, hooks"]
    N --> O["Ready nn.Module, eval mode, sharded weights"]
```

In plain words: vLLM reads the Hugging Face (HF) config. The `architectures` field gives a class name. The registry maps the name to a Python class. A model loader builds that class directly on the GPU with empty parameters. Each parameter knows how to load its own slice for this GPU. Then the loader streams the checkpoint tensors through the model's `load_weights()`. At the end, quantization methods repack the weights into kernel format.

## What this part does

This part turns a model name into a ready `torch.nn.Module` (a PyTorch model object). The module lives on the GPU. Its weights are already split for tensor parallelism (TP). TP means one layer's matrix is cut into pieces, and each GPU holds one piece.

What goes in:

- A `VllmConfig` (the full engine config). It holds `model_config` (with the HF config), `load_config`, `parallel_config`, `quant_config`, `cache_config` and more.
- The process group state for TP and pipeline parallelism (PP). PP means different GPUs hold different layers.

What comes out:

- An `nn.Module` that follows the `VllmModel` protocol. It has `embed_input_ids()`, `forward(input_ids, positions, ...)`, and for text models `compute_logits()`.
- Attention layers inside the model register themselves by name. The KV cache code uses these names later.

This part also gives the building blocks for model code. These are the parallel linear layers, the parallel embedding, normalization, rotary position embedding (RoPE), activation functions, the logits processor, the fused mixture-of-experts (MoE) layer, Mamba-style state layers and poolers.

## File map

| Path | What it does |
|---|---|
| `vllm/model_executor/models/registry.py` | Maps architecture names to classes. Holds `_VLLM_MODELS`, `_TRANSFORMERS_SUPPORTED_MODELS`, `ModelRegistry`, lazy import and the model-info cache. |
| `vllm/model_executor/models/interfaces_base.py` | `VllmModel`, `VllmModelForTextGeneration`, `VllmModelForPooling` protocols and checks. |
| `vllm/model_executor/models/interfaces.py` | Feature protocols: `SupportsPP`, `SupportsLoRA`, `SupportsQuant`, `SupportsMultiModal`, `MixtureOfExperts`, `IsHybrid`, `SupportsEagle3`, `LocalArgmaxMixin` and more. |
| `vllm/model_executor/models/utils.py` | `WeightsMapper`, `AutoWeightsLoader`, `make_layers`, `PPMissingLayer`, `maybe_prefix`, `extract_layer_index`, `init_vllm_registered_model`. |
| `vllm/model_executor/models/qwen3.py` | Native Qwen3 dense decoder. Used below as the end-to-end example. |
| `vllm/model_executor/models/llama.py` | Native Llama code. It is still used as a base and inner model (see the note on Llama below). |
| `vllm/model_executor/models/qwen3_moe.py` | A MoE example that uses `FusedMoEFactory`. |
| `vllm/model_executor/models/adapters.py` | `as_embedding_model()`, `as_seq_cls_model()`: turn a generative class into a pooling class. |
| `vllm/model_executor/models/config.py` | `VerifyAndUpdateConfig` classes and `MODELS_CONFIG_MAP`: per-model config fixes. |
| `vllm/model_executor/models/transformers/` | Transformers backend: wraps a HF `PreTrainedModel` and swaps in vLLM layers (`base.py`, `causal.py`, `moe.py`, `multimodal.py`, `pooling.py`, `utils.py`, `fusers/`). |
| `vllm/models/<name>/` | New layout. One folder per model, with `nvidia/`, `amd/`, `xpu/`, `cpu/`, `common/` sub-folders. `__init__.py` picks the code for the current platform. |
| `vllm/models/common/ops/` | Fused ops shared by the new-layout models, e.g. `fused_qk_rmsnorm.py`, `fused_allreduce_rms_norm.py`, `gemm_rs_ar.py`, `sequence_parallel.py`. |
| `vllm/model_executor/model_loader/__init__.py` | `_LOAD_FORMAT_TO_MODEL_LOADER`, `get_model_loader()`, `get_model()`, `register_model_loader()`. |
| `vllm/model_executor/model_loader/base_loader.py` | `BaseModelLoader.load_model()`: the shared create, load, post-process flow. |
| `vllm/model_executor/model_loader/default_loader.py` | `DefaultModelLoader`: finds and downloads files, picks the iterator, calls `model.load_weights()`, checks that all weights loaded. |
| `vllm/model_executor/model_loader/weight_utils.py` | Download helpers and iterators: `safetensors_weights_iterator`, `multi_thread_safetensors_weights_iterator`, `fastsafetensors_weights_iterator`, `instanttensor_weights_iterator`, `pt_weights_iterator`, `np_cache_weights_iterator`. Also `default_weight_loader`, `finalize_model_weights`. |
| `vllm/model_executor/model_loader/utils.py` | `initialize_model()`, `get_model_architecture()`, `process_weights_after_loading()`, `device_loading_context()`. |
| `vllm/model_executor/model_loader/sharded_state_loader.py` | `ShardedStateLoader`: each rank reads its own pre-sharded file. |
| `vllm/model_executor/model_loader/tensorizer_loader.py`, `tensorizer.py` | `TensorizerLoader`: CoreWeave tensorizer format. |
| `vllm/model_executor/model_loader/runai_streamer_loader.py` | `RunaiModelStreamerLoader`: stream safetensors from local disk, S3, GCS or Azure. |
| `vllm/model_executor/model_loader/dummy_loader.py` | `DummyModelLoader`: random weights, for tests and profiling. |
| `vllm/model_executor/model_loader/ipc_weight_cache_loader.py`, `model_share_loader.py`, `modelexpress_loader.py` | Loaders that get already processed weights from a local daemon, a live peer engine, or ModelExpress. |
| `vllm/model_executor/model_loader/ep_weight_filter.py` | Skip expert tensors that another expert-parallel (EP) rank owns, before reading them. |
| `vllm/model_executor/model_loader/weight_tying.py`, `weight_checksum.py`, `checkpoint_weight_patch.py`, `reload/` | Re-tie embeddings, weight digests, sparse/dense weight patches, and in-place weight reload. |
| `vllm/model_executor/layers/linear.py` | `ReplicatedLinear`, `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear`, `RowParallelLinear`, `UnquantizedLinearMethod`. |
| `vllm/model_executor/layers/vocab_parallel_embedding.py` | `VocabParallelEmbedding`, `ParallelLMHead`, vocab padding and shard indices. |
| `vllm/model_executor/layers/layernorm.py` | `RMSNorm`, `GemmaRMSNorm`, `LayerNorm`, `RMSNormGated`. |
| `vllm/model_executor/layers/rotary_embedding/` | `get_rope()` factory and RoPE variants (Llama3, YaRN, MRoPE, LongRoPE, and more). |
| `vllm/model_executor/layers/activation.py` | `SiluAndMul`, `GeluAndMul`, `GELU` and other activations, all `CustomOp`s. |
| `vllm/model_executor/layers/logits_processor.py` | `LogitsProcessor`: lm_head matmul, TP gather, soft cap, scale. |
| `vllm/model_executor/layers/fused_moe/` | MoE: `FusedMoEFactory`, routers, `RoutedExperts`, `MoERunner`, modular kernel, prepare/finalize, expert kernels. |
| `vllm/model_executor/layers/mamba/` | `MambaBase`, `MambaMixer2`, short conv, gated delta net (GDN), linear attention. |
| `vllm/model_executor/layers/pooler/` | `Pooler` and sequence-wise / token-wise poolers for embedding and classify models. |
| `vllm/model_executor/custom_op.py` | `CustomOp` (per-platform `forward_*` dispatch) and `PluggableLayer` (whole-class out-of-tree swap). |
| `vllm/model_executor/parameter.py` | `BasevLLMParameter` and subclasses that know how to load column, row, merged and QKV slices. |
| `vllm/model_executor/utils.py` | `set_weight_attrs`, `copy_weight_`, `replace_parameter` and other parameter helpers. |
| `vllm/model_executor/offloader/` | CPU weight offload: `UVAOffloader`, `PrefetchOffloader`, `NoopOffloader`. |
| `vllm/model_executor/warmup/` | Warm up and autotune JIT kernels before serving (`kernel_warmup.py`, `jit_warmup.py`, per-backend helpers). |
| `vllm/transformers_utils/config.py` | `get_config()`, `HFConfigParser`, `MistralConfigParser`, `_CONFIG_REGISTRY`, RoPE patches. |
| `vllm/transformers_utils/configs/` | vLLM's own config classes for models that HF does not ship (for example `kimi_k3.py`, `step5.py`). |
| `vllm/model_inspection.py` | Prints the module tree and the backend each layer picked. |

## How it works, step by step

### 1. From model name to HF config

`ModelConfig` (in `vllm/config/model.py`) calls `get_config()` in `vllm/transformers_utils/config.py`.

1. With `config_format="auto"`, `get_config()` checks the repo. It picks `mistral` when `params.json` and a Mistral repo are found. It picks `hf` when `config.json` is found.
2. `get_config_parser(config_format)` returns a parser. `HFConfigParser.parse()` reads the raw dict with `PreTrainedConfig.get_config_dict()`.
3. The parser looks at `model_type`. If vLLM has its own config class for that type in `_CONFIG_REGISTRY`, it uses that class. Otherwise it calls `AutoConfig.from_pretrained()`. Remote code runs only when `trust_remote_code` is on.
4. Back in `get_config()`: if `architectures` is empty, vLLM fills it from `MODEL_MAPPING_NAMES[model_type]`.
5. It reads `quantization_config` from the config, or from `hf_quant_config.json` (older ModelOpt).
6. It applies `hf_overrides` (dict or function). Then `patch_rope_parameters()` fixes RoPE fields on the main config, the text config and all sub-configs.

The result is a `PreTrainedConfig`. Its `architectures[0]`, for example `"Qwen3ForCausalLM"`, is the key for the registry.

### 2. From architecture name to Python class (the registry)

`vllm/model_executor/models/registry.py` holds several dicts:

- `_TEXT_GENERATION_MODELS`, `_EMBEDDING_MODELS`, `_LATE_INTERACTION_MODELS`, `_REWARD_MODELS`, `_TOKEN_CLASSIFICATION_MODELS`, `_SEQUENCE_CLASSIFICATION_MODELS`, `_MULTIMODAL_MODELS`, `_SPECULATIVE_DECODING_MODELS`.
- `_TRANSFORMERS_SUPPORTED_MODELS`: architectures that vLLM runs through the Transformers backend on purpose.
- `_TRANSFORMERS_BACKEND_MODELS`: the backend classes themselves, such as `TransformersForCausalLM`.

All of them merge into `_VLLM_MODELS`. Each value is `(module, class_name)`. A short module name like `"qwen3"` means `vllm.model_executor.models.qwen3`. A full name that starts with `"vllm."`, like `"vllm.models.qwen3_5"`, is used as is. `_resolve_module_name()` does this.

`ModelRegistry` is a `_ModelRegistry` filled with `_LazyRegisteredModel` objects. "Lazy" means vLLM does not import the model file until it needs the class. This keeps start-up fast and avoids touching CUDA in the main process.

There are two main calls:

- `ModelRegistry.inspect_model_cls(architectures, model_config)` returns a `_ModelInfo`. This is a frozen dataclass of flags, such as `supports_pp`, `is_hybrid`, `supports_multimodal`, `is_pooling_model`. To fill it, `_LazyRegisteredModel.inspect_model_cls()` first tries a JSON cache in `$VLLM_CACHE_ROOT/modelinfos`. The cache key is a hash of the model file (or the whole package when the entry is an `__init__.py`). On a miss, it imports the class in a subprocess (`_run_in_subprocess`). This keeps CUDA out of the main process.
- `ModelRegistry.resolve_model_cls(architectures, model_config)` returns `(model_cls, arch)`. It imports the module with `importlib` and gets the class.

The resolve order in `resolve_model_cls()` is:

1. If `model_impl == "transformers"`: try `_try_resolve_transformers()` first.
2. If `model_impl == "terratorch"`: use `"Terratorch"`.
3. If no listed architecture is registered, `model_impl == "auto"` and `convert_type == "none"`: fall back to the Transformers backend.
4. Else, for each architecture, normalize the name (`_normalize_arch()` can map, for example, a `...ForSequenceClassification` name to its base `...ForCausalLM`) and try to load it.
5. Last fallback to the Transformers backend, then `_raise_for_unsupported()`. That error names a removed version (`_PREVIOUSLY_SUPPORTED_MODELS`) or a plugin URL (`_OOT_SUPPORTED_MODELS`) when it knows one.

<figure class="dg">
<svg viewBox="0 0 480 402" role="img" aria-label="Decision path of resolve_model_cls: model_impl transformers goes to the Transformers backend; terratorch goes to Terratorch; if no listed architecture is registered and impl is auto, fall back to Transformers; else normalize each architecture and import the native class; last fall back to Transformers or raise."><title>Decision path of resolve_model_cls: model_impl transformers goes to the Transformers backend; terratorch goes to Terratorch; if no listed architecture is registered and impl is auto, fall back to Transformers; else normalize each architecture and import the native class; last fall back to Transformers or raise.</title><desc>The registry tries the Transformers backend only when asked or when no native class fits, and raises a helpful error last.</desc>
<defs><marker id="vl07a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">resolve_model_cls(): which class runs</text>
<rect class="bx" x="20" y="40" width="260" height="32" rx="5"/><text class="s" x="150" y="60" text-anchor="middle">model_impl == "transformers"?</text>
<path class="ln" d="M280,56 H308" marker-end="url(#vl07a)"/><text class="s m" x="294" y="50" text-anchor="middle">yes</text>
<rect class="bxa" x="310" y="40" width="156" height="32" rx="5"/><text class="s" x="388" y="60" text-anchor="middle">Transformers backend</text>
<path class="ln" d="M150,72 V94" marker-end="url(#vl07a)"/><text class="s m" x="158" y="88">no</text>
<rect class="bx" x="20" y="96" width="260" height="32" rx="5"/><text class="s" x="150" y="116" text-anchor="middle">model_impl == "terratorch"?</text>
<path class="ln" d="M280,112 H308" marker-end="url(#vl07a)"/><text class="s m" x="294" y="106" text-anchor="middle">yes</text>
<rect class="bx" x="310" y="96" width="156" height="32" rx="5"/><text class="s" x="388" y="116" text-anchor="middle">Terratorch</text>
<path class="ln" d="M150,128 V150" marker-end="url(#vl07a)"/><text class="s m" x="158" y="144">no</text>
<rect class="bx" x="20" y="152" width="260" height="48" rx="5"/><text class="s" x="150" y="171" text-anchor="middle">no listed arch registered,</text><text class="s" x="150" y="189" text-anchor="middle">impl "auto", convert "none"?</text>
<path class="ln" d="M280,176 H308" marker-end="url(#vl07a)"/><text class="s m" x="294" y="170" text-anchor="middle">yes</text>
<rect class="bxa" x="310" y="160" width="156" height="32" rx="5"/><text class="s" x="388" y="180" text-anchor="middle">Transformers backend</text>
<path class="ln" d="M150,200 V222" marker-end="url(#vl07a)"/><text class="s m" x="158" y="216">no</text>
<rect class="bxa" x="20" y="224" width="260" height="48" rx="5"/><text class="s" x="150" y="243" text-anchor="middle">for each arch: _normalize_arch()</text><text class="s" x="150" y="261" text-anchor="middle">and import the class</text>
<path class="lo" d="M280,248 H308" marker-end="url(#vl07a)"/><text class="s ok" x="294" y="242" text-anchor="middle">ok</text>
<rect class="bxo" x="310" y="232" width="156" height="32" rx="5"/><text class="s" x="388" y="252" text-anchor="middle">native vLLM class</text>
<path class="ln" d="M150,272 V294" marker-end="url(#vl07a)"/><text class="s m" x="158" y="288">none</text>
<rect class="bxw" x="20" y="296" width="260" height="48" rx="5"/><text class="s" x="150" y="315" text-anchor="middle">last: Transformers backend,</text><text class="s" x="150" y="333" text-anchor="middle">else _raise_for_unsupported()</text>
<text class="s m" x="20" y="374">At this commit LlamaForCausalLM and Qwen2ForCausalLM</text>
<text class="s m" x="20" y="392">are listed to run as TransformersForCausalLM.</text>
</svg>
<figcaption>The registry tries the Transformers backend only when asked or when no native class fits, and raises a helpful error last.</figcaption>
</figure>

`model_loader/utils.py` → `_get_model_architecture()` calls `resolve_model_cls()`. Then `convert_model_cls()` wraps the class with `as_embedding_model()` or `as_seq_cls_model()` when `convert_type` is `"embed"` or `"classify"`. `get_model_architecture()` caches the result by a hash of the model name and key config fields.

**Important fact at this commit:** `LlamaForCausalLM` and `Qwen2ForCausalLM` are in `_TRANSFORMERS_SUPPORTED_MODELS`. They map to `TransformersForCausalLM`. So a top-level Llama or Qwen2 checkpoint runs through the Transformers backend. The native `LlamaForCausalLM` in `llama.py` still exists. Other models subclass it, and `init_vllm_registered_model()` in `models/utils.py` uses it when Llama is an inner language model of a composite (for example multimodal) model. The same function rewrites an inner Qwen2 to the native `Qwen3ForCausalLM` with `use_qwen2_attention()`. For this reason, this section walks `qwen3.py` as the native example.

### 3. Out-of-tree (OOT) model registration

A plugin can add a model without changing vLLM. The plugin exposes an entry point in the group `vllm.general_plugins` (`DEFAULT_PLUGINS_GROUP` in `vllm/plugins/__init__.py`). `load_general_plugins()` runs it. The plugin calls:

```python
from vllm import ModelRegistry
ModelRegistry.register_model("MyModelForCausalLM", "my_pkg.my_model:MyModelForCausalLM")
```

`_ModelRegistry.register_model()` accepts a class or a `"module:Class"` string. A string becomes a `_LazyRegisteredModel`. A class becomes a `_RegisteredModel` (already imported). A new entry for an existing name overwrites it, with a debug log. The subprocess used for inspection also calls `load_general_plugins()` in `_run()`, so the plugin model is visible there too.

Layers can be swapped too. `CustomOp.register_oot()` and `PluggableLayer.register_oot()` in `custom_op.py` put a replacement class in `op_registry_oot`. When model code creates the in-tree class, `__new__()` returns the OOT class instead. Load formats can be added with `register_model_loader("my_format")` in `model_loader/__init__.py`.

### 4. The new `vllm/models/` folder

`vllm/models/` is a newer layout for some models. `docs/contributing/labels.md` says: "Newer models live in `vllm/models/<model>/` rather than `vllm/model_executor/models/`." At this commit there are 24 model folders plus `common/`. Examples: `qwen3_5`, `deepseek_v4`, `deepseek_v41`, `kimi_k3`, `nemotron_h`, `mistral`, `minimax_m3`, `step5`.

How it differs from `model_executor/models/`:

| Point | `model_executor/models/` | `vllm/models/<name>/` |
|---|---|---|
| Layout | One flat file per model, e.g. `qwen3.py`. | One package per model, with `nvidia/`, `amd/`, `xpu/`, `cpu/`, `common/` sub-folders. |
| Hardware | One code path. Per-platform choice happens inside `CustomOp`s and kernels. | "Hardware-isolated": `__init__.py` imports a different `model.py` per platform with `current_platform.is_cuda()`, `is_rocm()`, `is_xpu()`. |
| Execution style | Usually `@support_torch_compile` on the inner model. | For example the `qwen3_5/__init__.py` docstring says NVIDIA and ROCm use "eager + breakable CUDA-graph modelling code with explicit fused kernels". Other platforms import the old `model_executor/models/qwen3_5.py` path. Some other packages still use `support_torch_compile` (for example `nemotron_h/common/model.py`). |
| Extras | Shared layers only. | Model-specific fused ops (`nvidia/ops/`, `models/common/ops/`), and some opt-in "specialized decode" or "mono" decode layers with their own `README.md`. |
| Registry | `("qwen3", "Qwen3ForCausalLM")` | `("vllm.models.qwen3_5", "Qwen3_5ForCausalLM")` |

The weight loading, interfaces and shared layers are the same. A class in `vllm/models/` still has `__init__(vllm_config, prefix)`, `forward()`, `load_weights()`, and it still uses `QKVParallelLinear`, `VocabParallelEmbedding` and so on. The registry hashes the whole package for the model-info cache (`_LazyRegisteredModel._get_modelinfo_module_hash()`), because the `__init__.py` re-exports classes from sub-modules.

### 5. The model contract (interfaces)

`interfaces_base.py` → `VllmModel` is a `Protocol` (a structural type check). A vLLM model must have:

- `__init__(self, vllm_config, prefix="")`. `_check_vllm_model_init()` checks the `vllm_config` keyword.
- `embed_input_ids(input_ids)`.
- `forward(input_ids, positions, ...)`. Inputs are flat: one token dimension, no batch or sequence dimension.
- Optional `is_unused_checkpoint_weight(name)`. The loader uses it to skip whole safetensors shards.

`VllmModelForTextGeneration` adds `compute_logits(hidden_states)`. It returns `None` on TP ranks that do not get the gathered logits.

`interfaces.py` adds feature flags as protocols or mixins. The registry reads them into `_ModelInfo`. Key ones:

| Interface | Meaning |
|---|---|
| `SupportsPP` | Has `make_empty_intermediate_tensors`. `forward()` takes and returns `IntermediateTensors` between PP stages. |
| `SupportsLoRA` | Has `packed_modules_mapping` and `embedding_modules` for LoRA. |
| `SupportsQuant` | Its `__new__()` finds the `QuantizationConfig` in the args, sets `self.quant_config`, and pushes `hf_to_vllm_mapper` and `packed_modules_mapping` into the quant config. |
| `SupportsMultiModal` | Accepts image, audio or video embeddings. |
| `MixtureOfExperts` | Exposes expert counts and EPLB hooks. |
| `HasInnerState`, `IsAttentionFree`, `IsHybrid` | Mamba-like state, no attention, or mixed attention and state layers. |
| `SupportsEagle`, `SupportsEagle3`, `EagleModelMixin` | Speculative decoding hooks (aux hidden states). |
| `LocalArgmaxMixin` | `get_top_tokens()` that does a vocab-parallel argmax with less communication. |

### 6. Building the module on the GPU

The model runner calls `get_model_loader(load_config).load_model(vllm_config, model_config)`. For example `vllm/v1/worker/gpu/model_runner.py` does this inside a memory profiler.

`get_model_loader()` reads `load_config.load_format` and picks a class from `_LOAD_FORMAT_TO_MODEL_LOADER`:

| `load_format` | Loader |
|---|---|
| `auto`, `hf`, `safetensors`, `fastsafetensors`, `instanttensor`, `mistral`, `npcache`, `pt` | `DefaultModelLoader` |
| `dummy` | `DummyModelLoader` |
| `sharded_state`, `runai_streamer_sharded` | `ShardedStateLoader` |
| `tensorizer` | `TensorizerLoader` |
| `runai_streamer` | `RunaiModelStreamerLoader` |
| `ipc_cache` | `IpcWeightCacheLoader` |
| `model_share` | `ModelShareLoader` |
| `modelexpress` | `ModelExpressModelLoader` |

There is no `bitsandbytes` or `gguf` load format and no loader file for them at this commit. A grep for these names in `model_loader/` finds nothing.

`BaseModelLoader.load_model()` in `base_loader.py` does the shared work:

1. Pick `target_device` (the device config, or `load_config.device`).
2. Enter `set_default_torch_dtype(model_config.dtype)` and `with target_device:`. Inside these contexts, every `torch.empty()` in layer constructors makes a GPU tensor of the model dtype. No CPU copy of the full model is made.
3. `create_model()` → `initialize_model()` in `model_loader/utils.py`:
   - gets the class with `get_model_architecture()`,
   - wraps it with `as_expert_substitution_model()`,
   - calls `configure_quant_config()`,
   - checks that `__init__` takes `vllm_config` and `prefix`,
   - inside `set_current_vllm_config(...)`, calls `model_class(vllm_config=vllm_config, prefix=prefix)`,
   - then `build_target_embed_for_drafter()`, `maybe_offload_embeddings()` and `record_metadata_for_reloading()`.
4. `self.load_weights(model, model_config)`. Each loader implements this.
5. `gc.collect()` and `torch.accelerator.empty_cache()`.
6. If an online quantization method uses the meta device, `finalize_layerwise_processing()`.
7. `process_weights_after_loading(model, model_config, target_device)`.
8. `model.eval()` and `bind_model_loader(model, self)`. The bound loader is used later for `reload_model()` after sleep mode.

If `VLLM_LOG_MODEL_INSPECTION=1`, `log_model_inspection()` prints the tree from `vllm/model_inspection.py` → `format_model_inspection()`. That function groups same layers, for example `(0-27): 28 x Qwen3DecoderLayer`.

### 7. Walk-through: `Qwen3ForCausalLM` end to end

File: `vllm/model_executor/models/qwen3.py`. Registry entry: `"Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM")`.

**Class tree.**

- `Qwen3ForCausalLM(LocalArgmaxMixin, nn.Module, SupportsLoRA, SupportsPP, SupportsEagle, SupportsEagle3, SupportsQuant)`
  - `self.model = Qwen3Model(...)` with prefix `"model"`
    - `embed_tokens = VocabParallelEmbedding(vocab_size, hidden_size)` on the first PP rank (or on the last when embeddings are tied). Otherwise `PPMissingLayer()`.
    - `layers` from `make_layers(num_hidden_layers, layer_fn, prefix="model.layers")`.
    - `norm = RMSNorm(hidden_size)` on the last PP rank.
  - `lm_head = ParallelLMHead(vocab_size, hidden_size)` on the last PP rank. If `tie_word_embeddings`, `lm_head.tie_weights(model.embed_tokens)` shares one parameter.
  - `logits_processor = LogitsProcessor(vocab_size)`.

**Prefixes.** Every vLLM layer gets a `prefix` argument. It is the full dotted name in the state dict, for example `model.layers.3.self_attn.qkv_proj`. The attention layer uses it as its unique name for the KV cache. The quantization config uses it to decide if a layer is quantized. `maybe_prefix(prefix, "model")` joins names and handles an empty prefix.

**Pipeline split.** `make_layers()` in `models/utils.py` calls `get_pp_indices()` to get `[start_layer, end_layer)` for this PP rank. Layers outside this range become `PPMissingLayer()` (an `nn.Identity` that holds no weights). The real layers go through `get_offloader().wrap_modules(...)`, so CPU offload can wrap them.

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Example with 28 layers and pipeline parallel size 2. Rank 0 builds embed_tokens and layers 0 to 13; layers 14 to 27 are PPMissingLayer. Rank 1 builds layers 14 to 27, norm and lm_head; its embed_tokens and layers 0 to 13 are PPMissingLayer. Rank 0 sends hidden states and residual to rank 1."><title>Example with 28 layers and pipeline parallel size 2. Rank 0 builds embed_tokens and layers 0 to 13; layers 14 to 27 are PPMissingLayer. Rank 1 builds layers 14 to 27, norm and lm_head; its embed_tokens and layers 0 to 13 are PPMissingLayer. Rank 0 sends hidden states and residual to rank 1.</title><desc>make_layers() builds only this rank's layers; the rest become empty PPMissingLayer placeholders.</desc>
<defs><marker id="vl07b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Example: 28 layers, PP = 2</text>
<text class="h" x="120" y="48" text-anchor="middle">PP rank 0</text><text class="h" x="360" y="48" text-anchor="middle">PP rank 1</text>
<rect class="bx" x="20" y="60" width="200" height="34" rx="5"/><text x="120" y="82" text-anchor="middle">embed_tokens</text>
<rect class="ln dash" x="260" y="60" width="200" height="34" rx="5"/><text class="m" x="360" y="82" text-anchor="middle">PPMissingLayer</text>
<rect class="bxa" x="20" y="104" width="200" height="46" rx="5"/><text x="120" y="123" text-anchor="middle">layers 0–13</text><text class="s" x="120" y="141" text-anchor="middle">14 real decoder layers</text>
<rect class="ln dash" x="260" y="104" width="200" height="46" rx="5"/><text class="m" x="360" y="123" text-anchor="middle">PPMissingLayer</text><text class="s m" x="360" y="141" text-anchor="middle">no weights</text>
<rect class="ln dash" x="20" y="160" width="200" height="46" rx="5"/><text class="m" x="120" y="179" text-anchor="middle">PPMissingLayer</text><text class="s m" x="120" y="197" text-anchor="middle">no weights</text>
<rect class="bxa" x="260" y="160" width="200" height="46" rx="5"/><text x="360" y="179" text-anchor="middle">layers 14–27</text><text class="s" x="360" y="197" text-anchor="middle">14 real decoder layers</text>
<rect class="ln dash" x="20" y="216" width="200" height="34" rx="5"/><text class="m" x="120" y="238" text-anchor="middle">not on this rank</text>
<rect class="bx" x="260" y="216" width="200" height="34" rx="5"/><text x="360" y="238" text-anchor="middle">norm (RMSNorm)</text>
<rect class="ln dash" x="20" y="260" width="200" height="34" rx="5"/><text class="m" x="120" y="282" text-anchor="middle">not on this rank</text>
<rect class="bx" x="260" y="260" width="200" height="34" rx="5"/><text x="360" y="282" text-anchor="middle">lm_head</text>
<path class="la" d="M220,127 H240 V183 H256" marker-end="url(#vl07b)"/>
<text class="s" x="20" y="320">Highlighted arrow: rank 0 sends hidden_states</text>
<text class="s" x="20" y="338">and residual as IntermediateTensors.</text>
</svg>
<figcaption>make_layers() builds only this rank's layers; the rest become empty PPMissingLayer placeholders.</figcaption>
</figure>

**Decoder layer.** `Qwen3DecoderLayer` holds:

- `self_attn = Qwen3Attention(...)` with `qkv_proj` (`QKVParallelLinear`), optional `q_norm` and `k_norm` (`RMSNorm` per head), `rotary_emb` (from `get_rope()`), `attn` (`Attention` from `vllm/model_executor/layers/attention`), and `o_proj` (`RowParallelLinear`).
- `mlp = Qwen3MLP(...)` with `gate_up_proj` (`MergedColumnParallelLinear` with `output_sizes=[intermediate_size]*2`), `act_fn = SiluAndMul()`, and `down_proj` (`RowParallelLinear`).
- `input_layernorm` and `post_attention_layernorm` (`RMSNorm`).

**Head math per TP rank.** In `Qwen3Attention.__init__()`:

- `num_heads = total_num_heads // tp_size`.
- If `total_num_kv_heads >= tp_size`, KV heads are split: `num_kv_heads = total_num_kv_heads // tp_size`.
- Else KV heads are copied: each rank keeps 1 KV head, and `tp_size // total_num_kv_heads` ranks share the same head.
- `q_size = num_heads * head_dim`, `kv_size = num_kv_heads * head_dim`.

**Forward.** `Qwen3Model.forward()`:

1. First PP rank: `hidden_states = embed_tokens(input_ids)` (or `inputs_embeds`), `residual = None`. Other ranks: read `hidden_states` and `residual` from `intermediate_tensors`.
2. For each local layer: `hidden_states, residual = layer(positions, hidden_states, residual)`.
3. Not last PP rank: return `IntermediateTensors({"hidden_states", "residual", ...})`.
4. Last rank: `hidden_states, _ = norm(hidden_states, residual)` and return it.

`Qwen3ForCausalLM.compute_logits()` then calls `logits_processor(lm_head, hidden_states)`.

`Qwen3Model` has `@support_torch_compile(dynamic_arg_dims=...)` from `vllm/compilation/decorators.py`. The token dimension is marked dynamic. The compile section of this guide covers this decorator.

**Residual trick.** `RMSNorm.forward(x, residual)` with a residual does a fused add and norm: `residual = x + residual`, then `out = norm(residual)`, and returns both. So each layer passes the un-normed sum forward as `residual`. This saves one memory pass per norm.

### 8. How tensor-parallel linear layers split weights

All linear classes are in `vllm/model_executor/layers/linear.py`. They extend `LinearBase`, which is a `PluggableLayer`. `LinearBase.__init__()` picks `self.quant_method`: `UnquantizedLinearMethod()` with no quant config, or `resolve_quant_method(quant_config, self, prefix)`. The quant method's `create_weights()` makes the parameters. So the same layer works for BF16, FP8, AWQ, GPTQ and others.

Math: a linear layer computes `Y = X A + b`. In PyTorch, `weight` has shape `[out, in]`.

| Class | Weight split | Input | Output | Communication |
|---|---|---|---|---|
| `ReplicatedLinear` | None. Full weight on every rank. | Full | Full | None |
| `ColumnParallelLinear` | Output dim. Rank r holds rows `r*out/tp ... (r+1)*out/tp` of `weight`. | Full (same on all ranks) | Slice of output features | None by default. All-gather if `gather_output=True`. |
| `MergedColumnParallelLinear` | Like column, but several matrices are stacked (for example gate and up). Each sub-matrix is split on its own. | Full | Per-rank slice of each sub-output, stacked | None |
| `QKVParallelLinear` | Like merged, with 3 parts q, k, v. Split by heads. KV heads can be copied when there are fewer KV heads than ranks. | Full | Local q, k, v heads | None |
| `RowParallelLinear` | Input dim. Rank r holds columns `r*in/tp ... (r+1)*in/tp` of `weight`. | Slice of input features (`input_is_parallel=True`) | Partial sum, full width | All-reduce if `reduce_results=True` and `tp_size > 1` |

**When does the all-reduce happen?** Only at the end of a `RowParallelLinear.forward()`:

```python
if self.reduce_results and self.tp_size > 1:
    output = tensor_model_parallel_all_reduce(output_parallel)
```

The bias is added only on rank 0 (`bias_ = None if self.tp_rank > 0 ...`), so it is not added `tp` times.

The column-then-row pairing needs no talk in the middle. The column layer gives each rank a slice of features. Element-wise ops (RoPE, attention per head, SiLU and multiply) work on that slice. The row layer takes that slice as its input slice. So a standard decoder layer does exactly two all-reduces: after `o_proj` and after `down_proj`. The embedding does one more all-reduce at the start, and the LM head does one gather at the end.

<figure class="dg">
<svg viewBox="0 0 480 346" role="img" aria-label="Tensor parallel size 2. ColumnParallelLinear cuts the weight by rows, the output dimension: each rank gets the full input and makes its own slice of the output, with no communication. RowParallelLinear cuts the weight by columns, the input dimension: each rank takes a slice of the input and makes a partial sum of the full output, then all-reduce adds them."><title>Tensor parallel size 2. ColumnParallelLinear cuts the weight by rows, the output dimension: each rank gets the full input and makes its own slice of the output, with no communication. RowParallelLinear cuts the weight by columns, the input dimension: each rank takes a slice of the input and makes a partial sum of the full output, then all-reduce adds them.</title><desc>A column layer splits the output and needs no talk; the row layer after it splits the input and ends with one all-reduce.</desc>
<text class="h" x="20" y="22">TP = 2: where weight [out, in] is cut</text>
<line class="gr" x1="240" y1="36" x2="240" y2="296"/>
<text class="h" x="125" y="52" text-anchor="middle">ColumnParallelLinear</text>
<rect class="bxa" x="65" y="66" width="120" height="60"/><text class="s" x="125" y="100" text-anchor="middle">rank 0</text>
<rect class="bxo" x="65" y="126" width="120" height="60"/><text class="s" x="125" y="160" text-anchor="middle">rank 1</text>
<text class="s m" x="58" y="130" text-anchor="end">out</text><text class="s m" x="125" y="204" text-anchor="middle">in</text>
<text class="s" x="20" y="228">cut rows (out dim)</text>
<text class="s mono" x="20" y="248">x [T, in] full</text>
<text class="s mono" x="20" y="266">y [T, out/2] slice</text>
<text class="s ok" x="20" y="286">no communication</text>
<text class="h" x="360" y="52" text-anchor="middle">RowParallelLinear</text>
<rect class="bxa" x="300" y="66" width="60" height="120"/><text class="s" x="330" y="130" text-anchor="middle">rank 0</text>
<rect class="bxo" x="360" y="66" width="60" height="120"/><text class="s" x="390" y="130" text-anchor="middle">rank 1</text>
<text class="s m" x="293" y="130" text-anchor="end">out</text><text class="s m" x="360" y="204" text-anchor="middle">in</text>
<text class="s" x="256" y="228">cut columns (in dim)</text>
<text class="s mono" x="256" y="248">x [T, in/2] slice</text>
<text class="s mono" x="256" y="266">y [T, out] partial</text>
<text class="s wa" x="256" y="286">then all-reduce (sum)</text>
<text class="s" x="20" y="318">Column then Row: the slice flows on, so a pair</text>
<text class="s" x="20" y="336">needs one all-reduce (after o_proj, down_proj).</text>
</svg>
<figcaption>A column layer splits the output and needs no talk; the row layer after it splits the input and ends with one all-reduce.</figcaption>
</figure>

Some models set `reduce_results=False` on a row layer (for example the shared expert in `qwen3_moe.py`). They then do one all-reduce later, after adding two outputs. Some new-layout models fuse the all-reduce with the next RMSNorm (`vllm/models/common/ops/fused_allreduce_rms_norm.py`).

Other variants in the same file: `DCPGroupColumnParallelLinear` (shard per decode-context-parallel group), `StackedColumnParallelLinear` (base for merged and QKV; it tracks which shards were loaded), `MinimaxM3QKVParallelLinearWithIndexer` and `KimiK3MergedQKVGateLinear` (model-specific stacks).

`disable_tp=True` on any parallel layer makes it act as replicated (`tp_rank=0`, `tp_size=1`).

The forward goes through `apply_flattened()`. It flattens a 3-D input to 2-D when it can do so without a copy, because kernels expect 2-D. The Transformers backend sends 3-D tensors.

`UnquantizedLinearMethod.apply()` calls a GEMM picked by `dispatch_unquantized_gemm(kernel_config.linear_backend)`. With `VLLM_BATCH_INVARIANT` on CUDA or XPU it uses `linear_batch_invariant()`. After loading, its `process_weights_after_loading()` may enable a skinny GEMM (CUDA), pad the weight (ROCm), or pack for CPU.

### 9. How a parameter loads its own slice

Each parameter carries a `weight_loader` function. There are two styles.

**v1 style (plain `nn.Parameter` with attributes).** `set_weight_attrs(param, {"output_dim": 0, "weight_loader": ...})` in `vllm/model_executor/utils.py` sets attributes. `ColumnParallelLinear.weight_loader()` reads `output_dim`, computes `start_idx = tp_rank * shard_size`, does `loaded_weight.narrow(output_dim, start_idx, shard_size)`, and copies with `copy_weight_()`. `RowParallelLinear.weight_loader()` does the same on `input_dim`.

**v2 style (`BasevLLMParameter` subclasses).** File `vllm/model_executor/parameter.py`. The parameter object has methods:

| Class | Knows | Key method |
|---|---|---|
| `BasevLLMParameter` | `weight_loader`, `tp_rank`, `tp_size` | base `load_*` methods |
| `_ColumnvLLMParameter` | `output_dim` | `load_column_parallel_weight()`, `load_merged_column_weight()`, `load_qkv_weight()` |
| `RowvLLMParameter` | `input_dim` | `load_row_parallel_weight()` |
| `ModelWeightParameter` | both dims | all of the above |
| `PackedvLLMParameter`, `PackedColumnParameter` | `packed_dim`, `packed_factor` (for int4 packing) | adjust offsets for packing |
| `PerTensorScaleParameter`, `ChannelQuantScaleParameter`, `GroupQuantScaleParameter`, `BlockQuantScaleParameter` | scale layouts | per-shard scale loading |

A layer uses `weight_loader_v2` when its quant method's class name is in `WEIGHT_LOADER_V2_SUPPORTED` (for example `UnquantizedLinearMethod`, `Fp8LinearMethod`, `CompressedTensorsLinearMethod`). `LinearBase.update_param_tp_status()` sets each parameter's `tp_rank` and `tp_size` to the layer's values. It runs again after post-processing, because quant methods can swap in new parameters.

**QKV with copied KV heads.** In `QKVParallelLinear.weight_loader()`, for shard `"q"` the source rank is `tp_rank`. For `"k"` and `"v"`, it is `tp_rank // num_kv_head_replicas`. So with 8 ranks and 2 KV heads, ranks 0 to 3 load KV head 0, and ranks 4 to 7 load KV head 1.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="With 8 tensor-parallel ranks and 2 KV heads, every rank loads its own q slice, ranks 0 to 3 all load KV head 0 and ranks 4 to 7 all load KV head 1, because the source head is tp_rank divided by 4."><title>With 8 tensor-parallel ranks and 2 KV heads, every rank loads its own q slice, ranks 0 to 3 all load KV head 0 and ranks 4 to 7 all load KV head 1, because the source head is tp_rank divided by 4.</title><desc>Every rank has its own q heads, but KV heads are copied: four ranks hold the same KV head.</desc>
<text class="h" x="20" y="22">Copied KV heads: TP = 8, 2 KV heads</text>
<text class="s m" x="54" y="56" text-anchor="end">rank</text><text class="s" x="54" y="85" text-anchor="end">q</text><text class="s" x="54" y="125" text-anchor="end">k, v</text>
<text class="s m" x="85" y="56" text-anchor="middle">0</text><rect class="bxa" x="60" y="66" width="50" height="28"/><text class="s" x="85" y="85" text-anchor="middle">q0</text><rect class="bxo" x="60" y="106" width="50" height="28"/><text class="s" x="85" y="125" text-anchor="middle">h0</text>
<text class="s m" x="135" y="56" text-anchor="middle">1</text><rect class="bxa" x="110" y="66" width="50" height="28"/><text class="s" x="135" y="85" text-anchor="middle">q1</text><rect class="bxo" x="110" y="106" width="50" height="28"/><text class="s" x="135" y="125" text-anchor="middle">h0</text>
<text class="s m" x="185" y="56" text-anchor="middle">2</text><rect class="bxa" x="160" y="66" width="50" height="28"/><text class="s" x="185" y="85" text-anchor="middle">q2</text><rect class="bxo" x="160" y="106" width="50" height="28"/><text class="s" x="185" y="125" text-anchor="middle">h0</text>
<text class="s m" x="235" y="56" text-anchor="middle">3</text><rect class="bxa" x="210" y="66" width="50" height="28"/><text class="s" x="235" y="85" text-anchor="middle">q3</text><rect class="bxo" x="210" y="106" width="50" height="28"/><text class="s" x="235" y="125" text-anchor="middle">h0</text>
<text class="s m" x="285" y="56" text-anchor="middle">4</text><rect class="bxa" x="260" y="66" width="50" height="28"/><text class="s" x="285" y="85" text-anchor="middle">q4</text><rect class="bx" x="260" y="106" width="50" height="28"/><text class="s" x="285" y="125" text-anchor="middle">h1</text>
<text class="s m" x="335" y="56" text-anchor="middle">5</text><rect class="bxa" x="310" y="66" width="50" height="28"/><text class="s" x="335" y="85" text-anchor="middle">q5</text><rect class="bx" x="310" y="106" width="50" height="28"/><text class="s" x="335" y="125" text-anchor="middle">h1</text>
<text class="s m" x="385" y="56" text-anchor="middle">6</text><rect class="bxa" x="360" y="66" width="50" height="28"/><text class="s" x="385" y="85" text-anchor="middle">q6</text><rect class="bx" x="360" y="106" width="50" height="28"/><text class="s" x="385" y="125" text-anchor="middle">h1</text>
<text class="s m" x="435" y="56" text-anchor="middle">7</text><rect class="bxa" x="410" y="66" width="50" height="28"/><text class="s" x="435" y="85" text-anchor="middle">q7</text><rect class="bx" x="410" y="106" width="50" height="28"/><text class="s" x="435" y="125" text-anchor="middle">h1</text>
<path class="ln" d="M62,142 V150 H258 V142"/><text class="s" x="160" y="168" text-anchor="middle">ranks 0–3: KV head 0</text>
<path class="ln" d="M262,142 V150 H458 V142"/><text class="s" x="360" y="168" text-anchor="middle">ranks 4–7: KV head 1</text>
<text class="s mono" x="20" y="198">q source rank    = tp_rank</text>
<text class="s mono" x="20" y="216">k, v source head = tp_rank // 4</text>
<text class="s m" x="20" y="236">4 = num_kv_head_replicas = 8 // 2</text>
</svg>
<figcaption>Every rank has its own q heads, but KV heads are copied: four ranks hold the same KV head.</figcaption>
</figure>

**Vocab embedding.** `VocabParallelEmbedding` pads the vocab to a multiple of 64 (`DEFAULT_VOCAB_PADDING_SIZE`) and splits it across ranks. `weight_loader()` narrows rows `[org_vocab_start_index, org_vocab_end_index)` and fills padded rows with zero. In `forward()`, each rank masks token ids that are not in its range (`get_masked_input_and_mask()`, or the fused `ops.vocab_parallel_embedding`). It looks up the rest, zeroes masked rows, and all-reduces. Every token has exactly one owner rank, so the sum is the right embedding.

<figure class="dg">
<svg viewBox="0 0 480 356" role="img" aria-label="Vocab-parallel embedding with 2 ranks and a padded vocab of 128. For ids 5 and 70, rank 0 looks up row 5 and writes zeros for id 70; rank 1 writes zeros for id 5 and looks up its local row 6 for id 70. The all-reduce sum gives both embeddings."><title>Vocab-parallel embedding with 2 ranks and a padded vocab of 128. For ids 5 and 70, rank 0 looks up row 5 and writes zeros for id 70; rank 1 writes zeros for id 5 and looks up its local row 6 for id 70. The all-reduce sum gives both embeddings.</title><desc>Each rank looks up only the ids it owns and writes zeros for the rest; one all-reduce adds the pieces.</desc>
<defs><marker id="vl07f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl07g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Vocab-parallel embedding, TP = 2</text>
<text class="s m" x="20" y="42">example: vocab padded to 128 (a multiple of 64)</text>
<rect class="bx" x="170" y="54" width="140" height="30" rx="5"/><text class="mono" x="240" y="74" text-anchor="middle">ids = [5, 70]</text>
<path class="ln" d="M240,84 V94 H125 V106" marker-end="url(#vl07f)"/><path class="ln" d="M240,84 V94 H355 V106" marker-end="url(#vl07f)"/>
<rect class="bx" x="20" y="108" width="210" height="110" rx="6"/><text class="s" x="125" y="128" text-anchor="middle">rank 0: ids 0–63</text>
<rect class="bxa" x="40" y="140" width="80" height="34"/><text class="mono" x="80" y="162" text-anchor="middle">E[5]</text>
<rect class="bx" x="130" y="140" width="80" height="34"/><text class="mono m" x="170" y="162" text-anchor="middle">0</text>
<text class="s m" x="80" y="196" text-anchor="middle">id 5</text><text class="s m" x="170" y="196" text-anchor="middle">70: masked</text>
<rect class="bx" x="250" y="108" width="210" height="110" rx="6"/><text class="s" x="355" y="128" text-anchor="middle">rank 1: ids 64–127</text>
<rect class="bx" x="270" y="140" width="80" height="34"/><text class="mono m" x="310" y="162" text-anchor="middle">0</text>
<rect class="bxa" x="360" y="140" width="80" height="34"/><text class="mono" x="400" y="162" text-anchor="middle">E[70]</text>
<text class="s m" x="310" y="196" text-anchor="middle">5: masked</text><text class="s m" x="400" y="196" text-anchor="middle">local row 6</text>
<path class="la" d="M125,218 V230 H240 V244" marker-end="url(#vl07g)"/><path class="la" d="M355,218 V230 H240"/>
<rect class="bxa" x="150" y="246" width="180" height="30" rx="5"/><text class="s" x="240" y="266" text-anchor="middle">all-reduce (sum)</text>
<path class="lo" d="M240,276 V290" marker-end="url(#vl07f)"/>
<rect class="bxo" x="130" y="292" width="220" height="30" rx="5"/><text class="mono" x="240" y="312" text-anchor="middle">[E[5], E[70]]</text>
<text class="s m" x="20" y="346">Each id has exactly one owner, so the sum is right.</text>
</svg>
<figcaption>Each rank looks up only the ids it owns and writes zeros for the rest; one all-reduce adds the pieces.</figcaption>
</figure>

**LM head.** `ParallelLMHead` subclasses `VocabParallelEmbedding`. Its `forward()` raises an error on purpose. `LogitsProcessor._get_logits()` calls `lm_head.quant_method.apply(lm_head, hidden_states)` to get `[tokens, vocab/tp]` logits. Then `_gather_logits()` uses `tensor_model_parallel_gather()` (to rank 0) or all-gather on platforms that need it (`current_platform.use_all_gather()`). It cuts padding with `logits[..., :org_vocab_size]`. Then it applies `soft_cap` (tanh cap, used by Gemma 2) and `scale`. `head_dtype` can force an FP32 head.

### 10. How `load_weights` maps HF names to vLLM params

HF checkpoints store `q_proj`, `k_proj`, `v_proj`, `gate_proj` and `up_proj` as separate tensors. vLLM stores them stacked in `qkv_proj` and `gate_up_proj`, so one GEMM does the work of three (or two).

At this commit, the mapping is declarative. `Qwen3Model.hf_to_vllm_mapper` is:

```python
WeightsMapper(orig_to_new_stacked={
    ".q_proj": (".qkv_proj", "q"),
    ".k_proj": (".qkv_proj", "k"),
    ".v_proj": (".qkv_proj", "v"),
    ".gate_proj": (".gate_up_proj", 0),
    ".up_proj": (".gate_up_proj", 1),
})
```

<figure class="dg">
<svg viewBox="0 0 480 334" role="img" aria-label="WeightsMapper maps checkpoint tensors q_proj, k_proj and v_proj into the q, k and v slots of qkv_proj.weight, and gate_proj and up_proj into slots 0 and 1 of gate_up_proj.weight. Each tensor carries its shard_id."><title>WeightsMapper maps checkpoint tensors q_proj, k_proj and v_proj into the q, k and v slots of qkv_proj.weight, and gate_proj and up_proj into slots 0 and 1 of gate_up_proj.weight. Each tensor carries its shard_id.</title><desc>Separate HF tensors land in slots of one stacked vLLM parameter, chosen by the shard_id the mapper puts on each tensor.</desc>
<defs><marker id="vl07d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Checkpoint names to stacked params</text>
<text class="s m" x="20" y="44">HF checkpoint</text><text class="s m mono" x="300" y="44">qkv_proj.weight</text>
<rect class="bx" x="20" y="54" width="150" height="28" rx="4"/><text class="s mono" x="95" y="73" text-anchor="middle">q_proj.weight</text>
<rect class="bx" x="20" y="90" width="150" height="28" rx="4"/><text class="s mono" x="95" y="109" text-anchor="middle">k_proj.weight</text>
<rect class="bx" x="20" y="126" width="150" height="28" rx="4"/><text class="s mono" x="95" y="145" text-anchor="middle">v_proj.weight</text>
<rect class="bxa" x="300" y="50" width="150" height="50"/><text class="s mono" x="375" y="79" text-anchor="middle">shard "q"</text>
<rect class="bxa" x="300" y="100" width="150" height="25"/><text class="s mono" x="375" y="117" text-anchor="middle">shard "k"</text>
<rect class="bxa" x="300" y="125" width="150" height="25"/><text class="s mono" x="375" y="142" text-anchor="middle">shard "v"</text>
<path class="la" d="M170,68 L296,75" marker-end="url(#vl07d)"/>
<path class="la" d="M170,104 L296,112" marker-end="url(#vl07d)"/>
<path class="la" d="M170,140 L296,137" marker-end="url(#vl07d)"/>
<text class="s m" x="234" y="174" text-anchor="middle">WeightsMapper</text>
<text class="s m mono" x="300" y="184">gate_up_proj.weight</text>
<rect class="bx" x="20" y="190" width="150" height="28" rx="4"/><text class="s mono" x="95" y="209" text-anchor="middle">gate_proj.weight</text>
<rect class="bx" x="20" y="226" width="150" height="28" rx="4"/><text class="s mono" x="95" y="245" text-anchor="middle">up_proj.weight</text>
<rect class="bxo" x="300" y="190" width="150" height="32"/><text class="s mono" x="375" y="211" text-anchor="middle">shard 0</text>
<rect class="bxo" x="300" y="222" width="150" height="32"/><text class="s mono" x="375" y="243" text-anchor="middle">shard 1</text>
<path class="la" d="M170,204 L296,206" marker-end="url(#vl07d)"/>
<path class="la" d="M170,240 L296,238" marker-end="url(#vl07d)"/>
<text class="s" x="20" y="282">tensor.shard_id is set; the layer's weight_loader</text>
<text class="s" x="20" y="300">copies it into that slot, this rank's part only.</text>
<text class="s ok" x="20" y="322">One GEMM does the work of three (or two).</text>
</svg>
<figcaption>Separate HF tensors land in slots of one stacked vLLM parameter, chosen by the shard_id the mapper puts on each tensor.</figcaption>
</figure>

The flow:

1. `DefaultModelLoader.load_weights()` calls `model.load_weights(self.get_all_weights(model_config, model))`. The argument is a lazy generator of `(name, tensor)`.
2. `Qwen3ForCausalLM.load_weights()` makes `AutoWeightsLoader(self)` and calls `loader.load_weights(weights)`.
3. `AutoWeightsLoader.load_weights()` (in `models/utils.py`):
   - adds `.bias` to ignored suffixes (GPTQ can store unused biases),
   - merges mappers from the quant config (`get_cache_scale_mapper()`, `get_checkpoint_weight_mapper()`) and `REMOVE_UNUSED_ROTARY_EMBEDS_MAPPER` (drops `rotary_emb.inv_freq` and similar),
   - applies the mapper and filters tied aliases (for example the second name of a tied `lm_head.weight`),
   - calls `_load_module("", self.module, weights)`.
4. `_load_module()` groups names by the first dotted part with `itertools.groupby`. For each child, it recurses into the sub-module, or loads a direct parameter. If a child module (not the root) has its own `load_weights()`, it hands that child's group to it.
5. `Qwen3Model` has its own `load_weights()`. It runs a new `AutoWeightsLoader` with `mapper=self.hf_to_vllm_mapper`. `WeightsMapper._map_name_with_shard()` applies renames, regex, substring, prefix and suffix rules, and then the stacked rules last. For `layers.0.self_attn.k_proj.weight`, it returns `("layers.0.self_attn.qkv_proj.weight", "k")`. `WeightsMapper.apply()` writes the shard id onto the tensor object as `tensor.shard_id = "k"`. If one checkpoint tensor feeds several shards, it yields one `detach()` alias per shard.
6. `QKVParallelLinear` and `MergedColumnParallelLinear` have their own `load_weights()`. It reads `getattr(loaded_weight, "shard_id", None)`, checks it with `validate_shard_id()`, and calls `param.weight_loader(param, loaded_weight, shard_id)`. The loader narrows the destination slot (for example the `k` rows) and the source slice for this rank, and copies.
7. Plain layers (`RowParallelLinear`, `RMSNorm`) have no `load_weights()`. `AutoWeightsLoader._load_param()` calls `param.weight_loader` if present, else `default_weight_loader()` (a shape check and a copy).
8. Each loader yields the vLLM names it loaded. `DefaultModelLoader.track_weights_loading()` compares them with `model.named_parameters()`. It also asks each `StackedColumnParallelLinear` for `pop_missing_shards()`. If anything is missing on an unquantized model, it raises `"Following weights were not initialized from checkpoint"`.

Older models still write a manual loop with a `stacked_params_mapping` list. `WeightsMapper.orig_to_new_stacked` plus layer-level `load_weights()` is the newer form used by `qwen3.py`, `llama.py` and `qwen3_moe.py`.

MoE experts use a separate path. `qwen3_moe.py` notes that `.experts.gate_up_proj must be handled by MoERunner.load_weights for EP`. `MoERunner.load_weights()` forwards to `RoutedExperts.load_weights()`, which maps per-expert names (`experts.N.gate_proj` and so on) to the fused `w13` and `w2` tensors. It skips experts that are not local to this EP rank. `fused_moe_make_expert_params_mapping()` still exists for models that write their own loop.

### 11. The default safetensors path

`DefaultModelLoader._prepare_weights()`:

- Tries ModelScope if enabled, else Hugging Face.
- With `load_format="auto"`, it uses `mistral` when `consolidated*.safetensors` files exist, else `hf`.
- `hf` means patterns `*.safetensors` and `*.bin`. `safetensors`, `fastsafetensors` and `instanttensor` mean only `*.safetensors`. `pt` means `*.pt`.
- Calls `download_weights_from_hf()` for remote repos. It can also find shards in sub-folders through the index file.

`_get_weights_iterator()` then picks:

| Case | Iterator |
|---|---|
| `npcache` | `np_cache_weights_iterator` (converts `.bin` to numpy once) |
| `fastsafetensors` | `fastsafetensors_weights_iterator` |
| `instanttensor` | `instanttensor_weights_iterator` |
| safetensors + `enable_multithread_load` | `multi_thread_safetensors_weights_iterator` |
| safetensors (default) | `safetensors_weights_iterator` |
| `.bin` / `.pt` | `pt_weights_iterator` or `multi_thread_pt_weights_iterator` |

`safetensors_weights_iterator()` sorts files in natural order. It checks the file system type. On NFS, Lustre or WekaFS, when the checkpoint fits in 90% of free RAM, it prefetches files into the page cache. Then it opens each file with `safe_open(st_file, framework="pt")` and yields `f.get_tensor(name)`. These are CPU tensors backed by memory-mapped files. `safetensors_load_strategy="eager"` reads the whole file instead. `"torchao"` rebuilds torchao tensor subclasses.

Every rank reads the checkpoint names. Each rank copies only its slice to the GPU, because `narrow()` makes a view and `copy_weight_()` copies just that view. Under expert parallelism, `ep_weight_filter.should_skip_weight()` drops other ranks' experts before reading them. Experts are about 85 to 90 percent of MoE bytes, per the module docstring.

`get_all_weights()` also reads `model.secondary_weights` (extra `DefaultModelLoader.Source` objects with their own prefix). It uses `model.is_unused_checkpoint_weight` to drop whole shards that hold only unused weights.

### 12. Other loaders, in short

- `ShardedStateLoader`: reads files named like `model-rank-{rank}-part-{part}.safetensors` or `model-pp-{pp_rank}-tp-{tp_rank}-part-{part}.safetensors`. Each tensor goes straight into `model.state_dict()[key]`. No name mapping and no slicing. You must first save the model in this format.
- `TensorizerLoader`: CoreWeave tensorizer files, with optional encryption. Config in `tensorizer.py` (`TensorizerConfig`).
- `RunaiModelStreamerLoader`: streams safetensors from local disk, S3, GCS or Azure Blob, then goes through `model.load_weights()`.
- `DummyModelLoader`: fills parameters with random values (`initialize_single_dummy_weight()`). `RMSNorm` marks `dummy_weight_value=1.0`, so norms stay neutral.
- `IpcWeightCacheLoader`, `ModelShareLoader`, `ModelExpressModelLoader`: get weights that are already in post-processed format. They run under `weights_already_processed()` in `model_executor/utils.py`. Each quant method must then declare `supports_pre_processed_weights`.
- `reload/`: in-place weight reload for RL and sleep mode (`VLLM_RELOAD_MODE` = `auto`, `layerwise` or `direct`). `checkpoint_weight_patch.py` applies dense or sparse weight updates through the same `load_weights()` path.

### 13. After loading: `process_weights_after_loading`

`model_loader/utils.py` → `process_weights_after_loading()`:

1. `maybe_retie_word_embeddings()` (in `weight_tying.py`): if a checkpoint stored an `lm_head` that equals the embedding, tie them again and free memory.
2. For each module with a `QuantizeMethodBase`: call `quant_method.process_weights_after_loading(module)`. This is where FP8, Marlin, AWQ and other formats repack, transpose or quantize weights. `device_loading_context()` moves CPU-offloaded parameters to the GPU for this step and back after.
3. Call `module.update_param_tp_status()` again.
4. `finalize_model_weights()` (in `weight_utils.py`): run each module's own `process_weights_after_loading()` hook, children first. For example, attention layers set up their state here.

### 14. Custom ops and pluggable layers

`vllm/model_executor/custom_op.py` has two base classes.

**`CustomOp`** is for small compute ops with many hardware versions. Examples: `RMSNorm` (`"rms_norm"`), `SiluAndMul` (`"silu_and_mul"`), `RotaryEmbeddingBase` (`"rotary_embedding"`), `GELU`. A subclass implements `forward_native()` (pure PyTorch) and some of `forward_cuda()`, `forward_hip()`, `forward_xpu()`, `forward_cpu()`, `forward_tpu()`, `forward_oot()`. Defaults: HIP calls CUDA; XPU, CPU, TPU and OOT call native.

`CustomOp.__init__()` calls `dispatch_forward()` once. It checks `enabled()`:

- `CompilationConfig.custom_ops` holds exactly one of `"all"` or `"none"`, plus `"+name"` or `"-name"` items.
- The docstring says: by default all custom ops are on without Inductor, and off with Inductor. When an op is off, Inductor makes a fused Triton kernel from `forward_native()`.
- If the op is off, `forward` is `forward_native` (maybe wrapped in `torch.compile` by `maybe_compile()` when `compile_native=True`). If on, `forward` is the platform method.

**`PluggableLayer`** is for bigger stateful layers that build sub-modules. Examples: `LinearBase` subclasses, `VocabParallelEmbedding`, `ParallelLMHead`, `LogitsProcessor`, `RoutedExperts`. It has no per-platform dispatch. It only lets an OOT plugin replace the whole class in `__new__()`.

Both register by name in `op_registry`. Both can be replaced through `op_registry_oot`.

`RMSNorm.forward_native()` calls `ir.ops.rms_norm(...)` or `ir.ops.fused_add_rms_norm.maybe_inplace(...)`. These are ops of the vLLM IR (`vllm/ir/`). The IR picks an implementation by priority. Other sections cover the IR.

### 15. Rotary embedding and activation

`rotary_embedding/__init__.py` → `get_rope(head_size, max_position, is_neox_style, rope_parameters, dtype, mrope_positions_factor)`:

- reads `rope_theta`, `rope_type` and `partial_rotary_factor` (or `rope_dim`) from `rope_parameters`,
- caches instances in `_ROPE_DICT` by all arguments, so layers share one cos/sin table,
- picks a class by `rope_type`: `default` (or `MRotaryEmbedding` when `mrope_section` is set, or `FourierRotaryEmbedding` when `use_fope`), `llama3`, `linear`, `ntk`, `dynamic`, `yarn`, `deepseek_yarn`, `longrope`, `proportional` (Gemma 4), `bailing_mrope`, and others.

`RotaryEmbeddingBase` builds `cos_sin_cache` once as a non-persistent buffer. `forward(positions, q, k)` indexes the cache by `positions` and rotates q and k in place or out of place.

`activation.py`: `SiluAndMul.forward_native(x)` splits the last dim in half, `d = x.shape[-1] // 2`, and returns `silu(x[..., :d]) * x[..., d:]`. This matches the stacked `gate_up_proj` output. The CUDA path uses a fused kernel. There are many variants: `MulAndSilu`, `SiluAndMulWithClamp`, `SituAndMul`, `FatreluAndMul`, `GeluAndMulSparse`, `GELU`.

### 16. Fused MoE (overview)

MoE means each token goes to `top_k` of `E` expert MLPs. A router (gate) picks the experts.

`FusedMoEFactory(...)` in `fused_moe/layer.py` is a function, not a class. It builds and returns a `MoERunner`:

1. `make_parallel_config()` → `FusedMoEParallelConfig` (TP, DP, EP, sequence parallel).
2. `determine_expert_counts()`: global, logical and fused-shared expert counts.
3. Optional `EplbLayerState` for the expert-parallel load balancer (EPLB), and an `ExpertMapManager` for the mapping from global to local and physical expert ids.
4. `create_fused_moe_router(...)` from `router/router_factory.py`. Router kinds live in `router/`: `fused_topk_router.py` (softmax top-k), `grouped_topk_router.py` (DeepSeek-style groups), `fused_topk_bias_router.py`, `custom_routing_router.py`, and more.
5. `FusedMoEConfig(...)`: sizes, dtypes, backend (`kernel_config.moe_backend`), activation.
6. `RoutedExperts(...)` (`routed_experts.py`): owns the expert weights `w13` (gate and up, stacked) and `w2` (down). It loads them and calls the quant method.
7. `MoERunner(...)` (`runner/moe_runner.py`): runs the full forward.

`MoERunner._forward_impl()`:

1. Start shared experts on a side stream if possible (`maybe_forward_async`).
2. Run the gate if the runner holds it: `router_logits = gate(hidden_states)`.
3. `_maybe_dispatch()`: send tokens to expert ranks under DP and EP.
4. `_apply_quant_method()`: route (top-k ids and weights) and run the expert kernel.
5. `_maybe_combine()`: bring results back and add the shared-expert output.

**Modular kernel.** `modular_kernel.py` splits the expert work into parts (see `docs/design/fused_moe_modular_kernel.md`):

- `FusedMoEPrepareAndFinalizeModular`: `prepare()` quantizes inputs and does the all-to-all dispatch. `finalize()` does the all-to-all combine. Implementations live in `prepare_finalize/` (for example `no_dp_ep.py`, `deepep_ht.py`, `deepep_ll.py`, `naive_dp_ep.py`, `mori.py`, `nixl_ep.py`).
- `FusedMoEExpertsModular`: `apply()` does permute, GEMM with `w1`, activation and multiply, quantize, GEMM with `w2`, unpermute, and maybe top-k weighting. Implementations live in `experts/` (Triton, CUTLASS, DeepGEMM, AITER, CPU, and more).
- `TopKWeightAndReduce`: who applies the top-k weights and sums them, the experts part or the finalize part.
- `FusedMoEKernel` ties them together. There are also "monolithic" variants (`FusedMoEExpertsMonolithic`, `FusedMoEPrepareAndFinalizeMonolithic`) for kernels that do routing and experts in one call.

The activation format can be "standard" (contiguous `[M, K]` plus top-k ids) or "batched" (`[num_experts, max_tokens, K]`). `oracle/` picks a kernel per quant type (`fp8.py`, `nvfp4.py`, `mxfp4.py`, `unquantized.py`, ...).

### 17. Mamba and poolers (short)

`layers/mamba/`: `MambaBase` (`abstract.py`) is the base for layers with an in-place state instead of a KV cache. A subclass gives `get_state_shape()`, `get_state_dtype()`, `mamba_type()` and `get_kv_cache_spec()`. Implementations: `MambaMixer2` (Mamba-2), `short_conv.py`, `gdn/` (gated delta net for Qwen, Kimi, OLMo), `linear/` (linear attention, Bailing). The hybrid KV cache manager uses the specs.

`layers/pooler/`: `Pooler` (`abstract.py`) has `get_supported_tasks()`, `get_pooling_updates()` and `forward()`. `seqwise/` makes one vector per sequence (CLS, last token, mean). `tokwise/` makes one vector per token. `special.py` has `DispatchPooler` (choose a sub-pooler by task) and `BgeM3Pooler`. `adapters.as_embedding_model()` adds a pooler to a generative model class.

### 18. The Transformers backend fallback

Code: `vllm/model_executor/models/transformers/`. Classes like `TransformersForCausalLM` mix `CausalMixin` with `Base` (`base.py`). `ModelConfig._get_transformers_backend_cls()` builds the class name: `"Transformers"` + `"MultiModal"` if the config is nested + `"MoE"` if the model is MoE + `"ForCausalLM"`, `"EmbeddingModel"`, `"ForSequenceClassification"` or `"ForTranscription"`.

`_ModelRegistry._try_resolve_transformers()` decides if the fallback can work. The class must be a `PreTrainedModel`. It must say `is_backend_compatible()` or `_can_set_attn_implementation()`. With remote code, vLLM loads the class from `auto_map` first.

`Base.__init__()` steps:

1. Build the HF model on the `meta` device (no memory) with `init_on_device_without_buffers("meta")`.
2. `_create_hf_to_vllm_mapper()`: build the name mapper for loading.
3. `pipeline_parallel()`: remove layers that are not on this PP rank.
4. `replace_modules()` → `recursive_replace()`. Using the HF model's `base_model_tp_plan` (`_tp_plan()`), it swaps:
   - `nn.Linear` → `ColumnParallelLinear` (style `colwise`), `RowParallelLinear` (`rowwise`) or `ReplicatedLinear` (`replace_linear_class()` in `transformers/utils.py`),
   - gated MLPs → fused `MergedColumnParallelLinear` plus `...AndMul`,
   - separate q, k, v → fused `QKVParallelLinear` plus split,
   - vocab `nn.Embedding` → `VocabParallelEmbedding`,
   - RMSNorm (found from its dataflow) → vLLM `RMSNorm` or `GemmaRMSNorm`; `nn.LayerNorm` → vLLM `LayerNorm`.
5. `_create_attention_instances()`: create one vLLM `Attention` (or `MLAAttention`) per layer, so the KV cache knows the layers.
6. `init_parameters()` for anything left on meta, and `keep_in_fp32()`.

At run time, HF attention calls go to `vllm_attention_forward()` in `transformers/__init__.py`. It is registered as attention implementation `"vllm"` in `ALL_ATTENTION_FUNCTIONS`. It reshapes q, k and v and calls the vLLM `Attention.forward()`. So paged attention and the KV cache work with an HF model. If the model has no TP plan and TP is greater than 1, a warning says the backend will shard "the best it can".

### 19. Offload and warmup

`offloader/`: `create_offloader(offload_config)` in `base.py` picks `PrefetchOffloader` (when `offload_group_size > 0`), `UVAOffloader` (when `cpu_offload_gb > 0`) or `NoopOffloader`. `make_layers()` calls `get_offloader().wrap_modules(...)`. UVA keeps weights in pinned CPU memory and gives the GPU a zero-copy view. Prefetch keeps groups of layers on the CPU and copies them to static GPU buffers on a side stream before use. This works with CUDA graphs.

`warmup/`: `kernel_warmup(worker)` in `kernel_warmup.py` runs after the model loads (called from `vllm/v1/worker/gpu_worker.py`). It compiles JIT kernels and runs FlashInfer and AITER autotuning, so no JIT compile happens during serving. `jit_warmup.py` has `JitWarmupRegistry` and `VllmJitKernel`, which record the kernel keys picked during model construction. The model runner enters `self.jit_warmup_registry.activate()` around `load_model()` for this reason.

### 20. Diagrams of the main paths

The first diagram is the load call path. The second is one decoder layer under TP.

```mermaid
sequenceDiagram
    accTitle: 20. Diagrams of the main paths
    accDescr: Sequence: load_model(vllm_config, model_config); initialize_model(); get_model_architecture() via ModelRegistry; __init__(vllm_config, prefix) on GPU, empty params; ...
    participant R as GPU model runner
    participant L as DefaultModelLoader
    participant U as model_loader/utils.py
    participant M as Qwen3ForCausalLM
    participant A as AutoWeightsLoader
    participant P as QKVParallelLinear
    R->>L: load_model(vllm_config, model_config)
    L->>U: initialize_model()
    U->>U: get_model_architecture() via ModelRegistry
    U->>M: __init__(vllm_config, prefix) on GPU, empty params
    L->>L: get_all_weights(): safetensors iterator
    L->>M: load_weights(weights)
    M->>A: AutoWeightsLoader(self).load_weights()
    A->>A: Qwen3Model mapper: q_proj to qkv_proj with shard_id q
    A->>P: load_weights(): shard_id from tensor
    P->>P: weight_loader: narrow slot and rank slice, copy
    A-->>L: set of loaded names
    L->>L: track_weights_loading(): all params loaded?
    L->>U: process_weights_after_loading()
    U-->>R: ready nn.Module in eval mode
```

```mermaid
flowchart LR
    accTitle: 20. Diagrams of the main paths
    accDescr: Flowchart: hidden x, full H, same on all ranks; RMSNorm with residual add; QKVParallelLinear, column split, no comm; q k norm and RoPE on local heads; Attention on local heads and ...
    X["hidden x, full H, same on all ranks"] --> N1["RMSNorm with residual add"]
    N1 --> QKV["QKVParallelLinear, column split, no comm"]
    QKV --> RO["q k norm and RoPE on local heads"]
    RO --> AT["Attention on local heads and local KV cache"]
    AT --> O["o_proj RowParallelLinear, partial sum"]
    O --> AR1["all-reduce 1"]
    AR1 --> N2["RMSNorm with residual add"]
    N2 --> GU["gate_up_proj MergedColumnParallelLinear, no comm"]
    GU --> SM["SiluAndMul on local slice"]
    SM --> D["down_proj RowParallelLinear, partial sum"]
    D --> AR2["all-reduce 2"]
    AR2 --> Y["next layer"]
```

## Key data structures

**`_ModelInfo`** (`registry.py`, frozen dataclass)

| Field | Meaning |
|---|---|
| `architecture` | Class name |
| `is_text_generation_model`, `is_pooling_model` | Model kind |
| `supports_pp`, `supports_lora`, `supports_multimodal` | Feature flags |
| `has_inner_state`, `is_attention_free`, `is_hybrid` | State layer flags |
| `attn_type`, `default_seq_pooling_type`, `score_type` | Pooling and attention defaults |
| `supports_transcription`, `supports_kv_cache_grouping`, `speculator_config_class` | Other features |

**`_LazyRegisteredModel`**: `module_name`, `class_name`. Methods `load_model_cls()` and `inspect_model_cls()` (cached, subprocess on miss).

**`WeightsMapper`** (`models/utils.py`, dataclass, applied in this order)

| Field | Use |
|---|---|
| `weights_transforms` | Functions over the raw `(name, tensor)` stream |
| `orig_to_new_renaming` | Rename objects |
| `orig_to_new_regex` | Regex to new name (or `None` to drop) |
| `orig_to_new_substr`, `orig_to_new_prefix`, `orig_to_new_suffix` | String rules (or `None` to drop) |
| `orig_to_new_stacked` | `substr -> (new_substr, shard_id)`; runs last; sets `tensor.shard_id` |

**`AutoWeightsLoader`**: `module`, `ignore_unexpected_prefixes`, `ignore_unexpected_suffixes`, `aliased_params` (tied embedding names to skip).

**Linear layer fields** (`linear.py`)

| Field | Meaning |
|---|---|
| `input_size`, `output_size` | Full sizes |
| `input_size_per_partition`, `output_size_per_partition` | This rank's sizes |
| `output_partition_sizes` | List of per-rank sub-output sizes (merged and QKV) |
| `tp_rank`, `tp_size` | Shard position |
| `quant_method` | `LinearMethodBase` that makes and applies weights |
| `gather_output` (column), `input_is_parallel` and `reduce_results` (row) | Communication switches |
| `skip_bias_add`, `return_bias` | Return the bias instead of adding it |
| `num_heads`, `num_kv_heads`, `num_kv_head_replicas` (QKV) | Per-rank head counts |
| `shard_ids` (stacked) | `("q","k","v")` or `(0, 1, ...)` |

**`VocabParallelEmbeddingShardIndices`**: `org_vocab_start_index`, `org_vocab_end_index`, `added_vocab_start_index`, `added_vocab_end_index`, padded sizes. It describes which token ids this rank owns.

**`DefaultModelLoader.Source`**: `model_or_path`, `revision`, `subfolder`, `prefix`, `fall_back_to_pt`, `allow_patterns_overrides`, `is_unused_weight`.

**`LoadConfig`** (`vllm/config/load.py`): `load_format`, `download_dir`, `safetensors_load_strategy`, `safetensors_prefetch_num_threads`, `safetensors_prefetch_block_size`, `model_loader_extra_config`, `device`, `ignore_patterns`, `use_tqdm_on_load`, `release_weight_page_cache`, `pt_load_map_location`, `shuffle_safetensors_files`.

**`FusedMoEConfig`** (`fused_moe/config.py`): `num_experts`, `experts_per_token`, `hidden_dim`, `intermediate_size`, `num_local_experts`, `moe_parallel_config`, `in_dtype`, `moe_backend`, `activation`, `max_num_tokens`, and more.

## Pseudocode

**A. Decoder layer forward with TP (simplified, one rank).**

```python
# Simplified from qwen3.py + linear.py. tp = TP world size, r = this rank.
def decoder_layer(positions, x, residual):
    # x: [T, H] full hidden size on every rank (after the last all-reduce)
    if residual is None:
        residual, x = x, rms_norm(x)
    else:
        x, residual = fused_add_rms_norm(x, residual)   # residual = x + residual

    # --- attention ---
    qkv = x @ W_qkv[r].T          # ColumnParallel: [T, (nh/tp + 2*nkv/tp) * D], no comm
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q, k = q_norm(q), k_norm(k)   # per-head RMSNorm (Qwen3 only)
    q, k = rope(positions, q, k)  # local heads only
    o = paged_attention(q, k, v)  # local heads, writes local KV cache
    part = o @ W_o[r].T           # RowParallel: [T, H] partial sum
    if r == 0: part += b_o        # bias once (if any)
    x = all_reduce(part)          # ALL-REDUCE #1

    # --- MLP ---
    x, residual = fused_add_rms_norm(x, residual)
    gu = x @ W_gate_up[r].T       # MergedColumnParallel: [T, 2 * I/tp], no comm
    h = silu(gu[:, :I_tp]) * gu[:, I_tp:]   # SiluAndMul on local slice
    part = h @ W_down[r].T        # RowParallel: [T, H] partial sum
    x = all_reduce(part)          # ALL-REDUCE #2
    return x, residual
```

**B. Registry resolve (simplified).**

```python
def resolve_model_cls(archs, model_config):
    if model_config.model_impl == "transformers":
        return load(try_resolve_transformers(archs[0]))
    if all(a not in registry for a in archs) and model_config.model_impl == "auto":
        if (cls := try_resolve_transformers(archs[0])):   # e.g. TransformersForCausalLM
            return load(cls)
    for a in archs:
        if (cls := load(normalize(a))):    # importlib.import_module(mod); getattr(cls_name)
            return cls, a
    raise_for_unsupported(archs)           # removed-version or plugin URL hint
```

**C. Loader flow (simplified).**

```python
def load_model(vllm_config):
    loader = LOADERS[vllm_config.load_config.load_format](load_config)
    with set_default_torch_dtype(model_config.dtype), torch.device("cuda"):
        cls = registry.resolve_model_cls(hf_config.architectures, model_config)
        model = cls(vllm_config=vllm_config, prefix="")   # empty GPU params, TP-sized
    weights = (                                         # lazy, CPU mmap tensors
        (name, f.get_tensor(name))
        for file in sorted(safetensors_files)
        for f in [safe_open(file, "pt")] for name in f.keys()
    )
    loaded = model.load_weights(weights)                 # names -> params -> narrow -> copy
    check_all_params_loaded(model, loaded)
    for m in model.modules():
        if has_quant_method(m):
            m.quant_method.process_weights_after_loading(m)   # repack for kernels
    run_module_hooks_children_first(model)
    return model.eval()
```

**D. Stacked name mapping and QKV weight loader (simplified).**

```python
STACKED = {".q_proj": (".qkv_proj", "q"), ".k_proj": (".qkv_proj", "k"),
           ".v_proj": (".qkv_proj", "v")}

def map_names(weights):
    for name, t in weights:
        for old, (new, shard) in STACKED.items():
            if old in name:
                name = name.replace(old, new, 1)
                t.shard_id = shard          # carried on the tensor object
        yield name, t

def qkv_weight_loader(param, w, shard_id, layer):
    D, nh, nkv = layer.head_size, layer.num_heads, layer.num_kv_heads
    offset, size = {"q": (0, nh * D),
                    "k": (nh * D, nkv * D),
                    "v": ((nh + nkv) * D, nkv * D)}[shard_id]
    src_rank = layer.tp_rank if shard_id == "q" else layer.tp_rank // layer.num_kv_head_replicas
    dst = param.data.narrow(0, offset, size)          # slot inside stacked param
    src = w.narrow(0, src_rank * size, size)          # this rank's heads from full HF tensor
    dst.copy_(src)
```

**E. Vocab-parallel embedding (simplified).**

```python
def vocab_parallel_embedding(ids, W_local, start, end):
    mask = (ids < start) | (ids >= end)        # tokens owned by other ranks
    local_ids = torch.where(mask, 0, ids - start)
    out = W_local[local_ids]
    out[mask] = 0
    return all_reduce(out)                     # exactly one rank adds a non-zero row
```

**F. CustomOp dispatch (simplified).**

```python
class CustomOp(nn.Module):
    def __init__(self):
        super().__init__()
        if not self.enabled():                 # from CompilationConfig.custom_ops
            self._fwd = self.forward_native    # Inductor can fuse it
        elif is_rocm():  self._fwd = self.forward_hip
        elif is_cpu():   self._fwd = self.forward_cpu
        elif is_xpu():   self._fwd = self.forward_xpu
        else:            self._fwd = self.forward_cuda
    def forward(self, *a, **kw):
        return self._fwd(*a, **kw)
```

## Knobs

| Knob | Where read | Effect |
|---|---|---|
| `--load-format` (`LoadConfig.load_format`) | `model_loader/__init__.py` `get_model_loader_cls()` | Picks the loader class. |
| `--download-dir`, `--ignore-patterns` | `DefaultModelLoader._prepare_weights()` → `download_weights_from_hf()` | Download location and skipped files (default skips `original/**/*`). |
| `--safetensors-load-strategy` (`lazy`, `eager`, `prefetch`, `torchao`) | `weight_utils.safetensors_weights_iterator()` | How safetensors files are read. Default auto-prefetches on network file systems. |
| `safetensors_prefetch_num_threads`, `safetensors_prefetch_block_size`, `shuffle_safetensors_files` | `LoadConfig` → `safetensors_weights_iterator()` | Prefetch tuning and file order. |
| `--model-loader-extra-config` keys `enable_multithread_load`, `num_threads`, `enable_weights_track` | `DefaultModelLoader.__init__()` | Multithread load; strict check of loaded names. |
| `LoadConfig.device` | `BaseModelLoader.load_model()` | Device to build and load on. |
| `pt_load_map_location` | `pt_weights_iterator()` | `map_location` for `.pt` and `.bin`. |
| `release_weight_page_cache` | `DefaultModelLoader._get_weights_iterator()` | Drop file page cache after load. |
| `--model-impl` (`auto`, `vllm`, `transformers`, `terratorch`) | `ModelRegistry.resolve_model_cls()` | Native or Transformers backend. |
| `--trust-remote-code` | `HFConfigParser.parse()`, `_try_resolve_transformers()` | Allow HF remote config and model code. |
| `--hf-overrides` | `get_config()` | Change HF config fields, including `architectures`. `head_dtype` here sets the LM head dtype. |
| `--convert` (`convert_type`), `--runner` | `convert_model_cls()`, `_get_transformers_backend_cls()` | Wrap as embedding or classify model. |
| `--tensor-parallel-size`, `--pipeline-parallel-size` | `get_tensor_model_parallel_world_size()` in layers; `make_layers()` | Weight split and layer split. |
| `CompilationConfig.custom_ops` | `CustomOp.enabled()` | Turn custom ops on or off (`all`, `none`, `+name`, `-name`). |
| `KernelConfig.linear_backend` | `UnquantizedLinearMethod.__init__()` | GEMM implementation for unquantized linears. |
| `KernelConfig.moe_backend` | `FusedMoEFactory()` → `FusedMoEConfig` | MoE kernel choice. |
| `OffloadConfig.offload_backend`, `cpu_offload_gb`, `offload_group_size` | `offloader/base.py` `create_offloader()` | CPU weight offload mode. |
| `VLLM_LOG_MODEL_INSPECTION` | `base_loader.log_model_inspection()` | Print the module tree after build. |
| `VLLM_RELOAD_MODE` | `model_loader/reload/direct.py` | In-place reload mode. |
| `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY` | `device_loading_context()`, offloader | Do not pin CPU memory for offloaded weights. |
| `VLLM_BATCH_INVARIANT` | `UnquantizedLinearMethod.apply()`, `RMSNorm.forward_cuda()` | Batch-invariant kernels. |
| `VLLM_CACHE_ROOT` | `_LazyRegisteredModel._get_cache_dir()` | Where the model-info cache lives (`modelinfos/`). |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | `vllm/envs.py` | Breakable CUDA graphs. The new-layout model docs mention this execution style. |

## How it connects

- **Receives from config (section on configuration).** `VllmConfig` with `ModelConfig` (HF config from `transformers_utils/config.py`), `LoadConfig`, `ParallelConfig`, `CacheConfig`, `CompilationConfig`, quant config.
- **Receives from distributed setup.** TP and PP groups (`get_tp_group()`, `get_pp_group()`) must exist before layers are built. Layers read `get_tensor_model_parallel_rank()` and `world_size()` in their constructors. They call `tensor_model_parallel_all_reduce()` and `tensor_model_parallel_gather()` from `vllm/distributed/communication_op.py` in `forward()`.
- **Called by the worker / model runner.** `vllm/v1/worker/gpu/model_runner.py` calls `get_model_loader(...).load_model(...)` inside `jit_warmup_registry.activate()`. After load it may wrap the model for LoRA and set Eagle3 aux layers. `gpu_worker.py` calls `kernel_warmup()`.
- **Gives to attention and the KV cache.** Each `Attention` layer, named by its `prefix`, registers itself. The KV cache manager reads these layers (and `MambaBase.get_kv_cache_spec()`) to size and bind the cache.
- **Gives to compilation.** `@support_torch_compile` on the inner model and `CustomOp` dispatch decide what `torch.compile` and CUDA graphs see.
- **Gives to quantization.** Each linear and MoE layer asks the quant config for a method by `prefix`. The quant method creates params, loads them, and repacks them in `process_weights_after_loading()`.
- **Gives to sampling.** `compute_logits()` returns full-vocab logits on the driver rank. `LocalArgmaxMixin.get_top_tokens()` gives a cheaper argmax path for draft models.
- **Gives to LoRA.** `packed_modules_mapping` and `embedding_modules` on the model class tell LoRA how stacked layers map to HF names.
- **Plugins.** `vllm.general_plugins` entry points can call `ModelRegistry.register_model()`, `CustomOp.register_oot()`, `PluggableLayer.register_oot()` and `register_model_loader()`.

## Not confirmed

- The scope asked for bitsandbytes and GGUF loaders. They do not exist in `vllm/model_executor/model_loader/` at commit ee7be14. No `gguf` or `bitsandbytes` entry is in `_LOAD_FORMAT_TO_MODEL_LOADER`. I did not search the git history for when they were removed (not confirmed).
- `docs/design/huggingface_integration.md` names a `qwen2.py` class. That file does not exist at this commit, and `Qwen2ForCausalLM` maps to the Transformers backend. The doc is stale.
- With `--model-impl vllm`, a `LlamaForCausalLM` checkpoint still resolves through the registry entry that points to `TransformersForCausalLM`. I read `resolve_model_cls()` and found no special case for this. I did not run it (not confirmed).
- The exact default for `CompilationConfig.custom_ops` (when it holds `"all"` vs `"none"`) is set in `vllm/config/compilation.py` post-init code. I took the rule from its docstring only (not confirmed).
- The internals of `vllm/models/*/specialized_decode/` and `*/mono/` decode layers, and of each `prepare_finalize/` and `experts/` MoE backend, were only skimmed from file names and READMEs.
- `support_torch_compile`, the `Attention` layer and the vLLM IR (`vllm/ir/`) are named here but described in other sections.
