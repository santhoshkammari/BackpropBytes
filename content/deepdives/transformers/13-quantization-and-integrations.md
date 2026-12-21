# 13. Quantization and hardware integrations

> Scope: `src/transformers/quantizers/` (30 files), `src/transformers/integrations/` (47 modules plus the `gguf/`, `mistral/` and `heterogeneity/` sub-packages), `src/transformers/utils/quantization_config.py`, `src/transformers/utils/kernel_config.py`, `src/transformers/utils/peft_utils.py`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    A["from_pretrained(quantization_config=...)"] --> B["get_hf_quantizer() in quantizers/auto.py"]
    B --> C["AutoHfQuantizer.from_config()"]
    C --> D["HfQuantizer subclass, e.g. Bnb4BitHfQuantizer"]
    D --> E["validate_environment() then update_device_map()"]
    E --> F["update_dtype() while the dtype is resolved"]
    F --> G["preprocess_model() on the meta-device skeleton"]
    G --> H["weight loading: get_quantize_ops() or get_load_operations()"]
    H --> I["postprocess_model() sets config and flags"]
    I --> J["finished model, optional dequantize()"]
    K["integrations/*.py"] --> D
    K --> H
    L["utils/quantization_config.py"] --> B
    M["utils/kernel_config.py"] --> N["hub_kernels.kernelize()"]
```

- A checkpoint or a user config names a quantization method. `AutoHfQuantizer` turns that name into one `HfQuantizer` subclass.
- The quantizer is a hook object. `from_pretrained` calls it at fixed points: before weights, during weights, after weights.
- Two mechanisms put quantized weights in the model. One replaces modules. The other supplies per-tensor load operations.
- `integrations/` holds the external-library adapters: kernels for attention and MoE, quantized linear layers, PEFT, DeepSpeed, FSDP, GGUF and others.
- The config classes in `utils/quantization_config.py` are what gets written to `config.json` and read back.

## What this part does

Quantization stores weights, and sometimes activations, in fewer bits. A 4-bit weight needs half a byte per value instead of two bytes. The model gets smaller and the matrix multiplies get faster, if the hardware has a kernel for the format.

This subsystem answers three questions:

1. **What does the checkpoint contain?** A model repo may hold packed 4-bit weights with scales, FP8 blocks, GGUF blocks, or plain BF16 weights that the user wants to quantize while loading.
2. **Which modules must change?** A quantized checkpoint often needs a different `nn.Linear` class, an extra scale buffer, or a whole fused expert module.
3. **How does each tensor reach its final parameter?** Some tensors are copied. Some are unpacked. Some are quantized on the fly from a floating-point weight.

The inputs are the `quantization_config` object (from the user or from `config.json`), the checkpoint files, the `device_map`, and the requested `dtype`. The output is a model with `model.is_quantized`, `model.quantization_method` and `model.hf_quantizer` set, plus a `config.quantization_config` that can be saved again.

The real entry points are:

- `PreTrainedModel.from_pretrained` in `modeling_utils.py`.
- `get_hf_quantizer` in `quantizers/auto.py` (line 338).
- `AutoHfQuantizer` and `AutoQuantizationConfig` in `quantizers/auto.py` (lines 195 and 154).
- `HfQuantizer` in `quantizers/base.py` (line 74).
- `QuantizationConfigMixin` in `utils/quantization_config.py` (line 96).
- `KernelConfig` in `utils/kernel_config.py` (line 100).

"Hardware integrations" means the `integrations/` package. It is not one subsystem. It is a shelf of adapters. Some adapters are attention kernels, some are quantized layers, some are distributed-training hooks, and some are tokenizer or export helpers.

## File map

| path | what it does |
| --- | --- |
| `quantizers/base.py` | `HfQuantizer` ABC, `get_keys_to_not_convert`, `_assign_is_quantized`, `MODULES_TO_PATCH_FOR_QUANTIZATION`. |
| `quantizers/auto.py` | `AutoHfQuantizer`, `AutoQuantizationConfig`, `AUTO_QUANTIZER_MAPPING`, `AUTO_QUANTIZATION_CONFIG_MAPPING`, `get_hf_quantizer`, the two registration decorators. |
| `quantizers/quantizers_utils.py` | `get_module_from_name`, `should_convert_module` (skip-list matching), `on_device` context manager. |
| `quantizers/quantizer_aqlm.py` | AQLM codebook quantizer. Prequantized only (`requires_calibration = True`). |
| `quantizers/quantizer_auto_round.py` | AutoRound sign-rounding quantizer. Needs a calibration run. |
| `quantizers/quantizer_awq.py` | AWQ activation-aware 4-bit. Prequantized, runs on gptqmodel kernels. |
| `quantizers/quantizer_bitnet.py` | BitNet ternary (1.58-bit) quantizer, with quantization-aware training hooks. |
| `quantizers/quantizer_bnb_4bit.py` | bitsandbytes NF4/FP4 quantizer. |
| `quantizers/quantizer_bnb_8bit.py` | bitsandbytes `LLM.int8()` quantizer. |
| `quantizers/quantizer_compressed_tensors.py` | compressed-tensors wrapper, with an optional FP8 kernel path. |
| `quantizers/quantizer_eetq.py` | EETQ 8-bit quantizer. |
| `quantizers/quantizer_fbgemm_fp8.py` | FP8 W8A8 with FBGEMM kernels. |
| `quantizers/quantizer_finegrained_fp8.py` | Block-wise FP8 weights. Also serves MXFP8. |
| `quantizers/quantizer_fouroversix.py` | FP4 with 4/6 scale selection. |
| `quantizers/quantizer_fp_quant.py` | FP-Quant simulated low-precision forward and backward. |
| `quantizers/quantizer_gemma.py` | Prequantized Gemma checkpoints with packed INT2/INT4/INT8 layers. |
| `quantizers/quantizer_gguf.py` | GGUF loader that keeps weights in GGML blocks. |
| `quantizers/quantizer_gptq.py` | GPTQ through `optimum` and `gptqmodel`. Can quantize on the fly. |
| `quantizers/quantizer_higgs.py` | HIGGS lookup-table quantization through FLUTE. |
| `quantizers/quantizer_hqq.py` | HQQ half-quadratic quantization. |
| `quantizers/quantizer_metal.py` | Affine quantization with Apple Metal kernels on MPS. |
| `quantizers/quantizer_mxfp4.py` | MXFP4 microscaling FP4. |
| `quantizers/quantizer_nvfp4.py` | NVFP4 on Blackwell. On-the-fly only. |
| `quantizers/quantizer_quanto.py` | `optimum-quanto` quantizer. |
| `quantizers/quantizer_quark.py` | AMD Quark quantizer. |
| `quantizers/quantizer_sinq.py` | SINQ and activation-aware A-SINQ. |
| `quantizers/quantizer_spqr.py` | SpQR sparse-quantized representation. |
| `quantizers/quantizer_torchao.py` | torchao configuration objects and tensor subclasses. |
| `quantizers/quantizer_vptq.py` | VPTQ vector post-training quantization. |
| `integrations/__init__.py` | The lazy import table for the whole package. |
| `integrations/accelerate.py` | Device-map helpers (`get_balanced_memory`, `infer_auto_device_map`), `accelerate_dispatch`, disk offload. |
| `integrations/deepspeed.py` | `HfDeepSpeedConfig`, `HfTrainerDeepSpeedConfig`, ZeRO-3 detection. |
| `integrations/fsdp.py` | Re-exports from `distributed/fsdp.py`. |
| `integrations/tensor_parallel.py` | Compatibility shim for `distributed/tensor_parallel.py`. |
| `integrations/tpu.py` | TPU dataloader, XLA FSDP wrap, TPU checkpoint save. |
| `integrations/sdpa_attention.py` | SDPA attention forward and GQA packing helpers. |
| `integrations/flash_attention.py` | FlashAttention forward, dtype fix-ups, head padding. |
| `integrations/flex_attention.py` | FlexAttention wrapper, block masks, compiled attention. |
| `integrations/eager_paged.py`, `integrations/sdpa_paged.py`, `integrations/flash_paged.py` | Paged-cache attention variants. |
| `integrations/msa_attention.py` | Sparse MSA attention kernel loader and forward. |
| `integrations/npu_flash_attention.py` | Ascend NPU flash attention wrapper. |
| `integrations/latent_attention.py` | Helpers for MLA and DSA input preparation. |
| `integrations/aqlm.py` | `replace_with_aqlm_linear`. |
| `integrations/awq.py` | `replace_with_awq_linear`, `replace_quantization_scales`. |
| `integrations/bitnet.py` | `BitLinear`, weight packing and unpacking. |
| `integrations/bitsandbytes.py` | `replace_with_bnb_linear`, `Bnb4bitQuantize`, `Bnb4bitDeserialize`, dequantize helpers. |
| `integrations/compressed_tensors.py` | compressed-tensors dequantize op and `CompressedTensorsFP8Linear`. |
| `integrations/eetq.py` | `EetqLinear` and its CUDA autograd function. |
| `integrations/fbgemm_fp8.py` | `FbgemmFp8Linear`, expert variant, per-row scaling. |
| `integrations/finegrained_fp8.py` | `FP8Linear`, `FP8Embedding`, kernel loading and dequantization. |
| `integrations/fouroversix.py` | `FourOverSixQuantize`, config adaptation. |
| `integrations/fp_quant.py` | `FpQuantQuantize`, `FpQuantDeserialize`. |
| `integrations/gemma_quant.py` | Packed INT2/4/8 `QuantizedLinear` and `QuantizedEmbedding`, SRQ. |
| `integrations/higgs.py` | `HiggsLinear`, grid building, quantize and dequantize. |
| `integrations/hqq.py` | `prepare_for_hqq_linear`, module tagging for HQQ. |
| `integrations/metal_quantization.py` | Metal kernel loading, `MetalLinear`, affine quantization. |
| `integrations/mxfp4.py` | MXFP4 quantize/dequantize/deserialize ops, GPT-OSS expert module, swizzling. |
| `integrations/nvfp4.py` | `NVFP4Linear`, `NVFP4Quantize`, kernel loading. |
| `integrations/quanto.py` | `QuantoQuantize`, `replace_with_quanto_layers`. |
| `integrations/sinq.py` | `SinqQuantize`, `SinqDeserialize`, linear replacement. |
| `integrations/spqr.py` | `replace_with_spqr_linear`. |
| `integrations/vptq.py` | `replace_with_vptq_linear`. |
| `integrations/torchao.py` | `TorchAoQuantize`, `TorchAoDeserialize`. |
| `integrations/moe.py` | Expert forward dispatch: batched, grouped, SonicMoE, DeepGEMM. |
| `integrations/deepgemm.py` | DeepGEMM fused grouped GEMM kernel from the Hub. |
| `integrations/sonicmoe.py` | SonicMoE CuteDSL kernel loader and forward. |
| `integrations/ggml.py` | GGUF metadata to config mapping (`GGUF_CONFIG_MAPPING`). |
| `integrations/gguf/` | GGUF reader, dequantization, conversion mapping, tokenizer mapping, kernels. |
| `integrations/mistral/` | Native Mistral format: tekken tokenizer detection and conversion. |
| `integrations/heterogeneity/` | `HeterogeneousConfigMixin` for per-layer config overrides. |
| `integrations/peft.py` | `PeftAdapterMixin`, `maybe_load_adapters`. |
| `integrations/executorch.py` | Export wrappers for ExecuTorch with static and hybrid caches. |
| `integrations/hub_kernels.py` | Kernel discovery, `kernelize`, fusion registration, kernel mapping. |
| `integrations/liger.py` | `apply_liger_kernel` patches Triton kernels into a model. |
| `integrations/neftune.py` | NEFTune embedding-noise hooks. |
| `integrations/integration_utils.py` | Training callbacks and hyperparameter search for third-party trackers. |
| `integrations/tiktoken.py` | Convert a tiktoken encoding into a fast tokenizer vocabulary. |

## How it works, step by step

### The `HfQuantizer` contract

`HfQuantizer` is an abstract class (`quantizers/base.py:74`). It is a hook object, not a model wrapper. Its docstring says it is used only by `PreTrainedModel.from_pretrained`.

Each instance holds two things. `self.quantization_config` is the config object. `self.pre_quantized` says whether the checkpoint weights are already quantized (`quantizers/base.py:89-91`).

The class has a few flags:

- `requires_calibration` (class attribute, default `False`, `quantizers/base.py:87`): the method needs data to choose scales. If it is true and `pre_quantized=False`, the constructor raises (`quantizers/base.py:93-98`).
- `serialized_names` (class attribute, default `{}`, `quantizers/base.py:325`): maps one logical parameter name to every tensor name that the checkpoint may store for it. For bitsandbytes 4-bit, `"weight"` maps to `weight`, `weight.absmax`, `weight.quant_map` and the nested quantization tensors (`quantizers/quantizer_bnb_4bit.py:159-169`).
- `quantized_element_size` (property, `quantizers/base.py:124-127`): bytes per element while quantized. It is `None` by default. `Bnb4BitHfQuantizer` returns `0.5`, `FineGrainedFP8HfQuantizer` returns `1`, and `QuantoHfQuantizer` maps the weight type to 1, 0.5 or 0.25.
- `is_qat_trainable` (`quantizers/base.py:284-287`): can the loaded model do quantization-aware training? Default `False`.
- `is_compileable` (`quantizers/base.py:289-292`): can the model be compiled with `torch.compile`? Default `False`.
- `is_trainable` and `is_serializable`: abstract. Every subclass must answer them.

Subclasses override hooks. The important ones are `update_dtype`, `update_device_map`, `adjust_max_memory`, `validate_environment`, `param_needs_quantization`, `get_new_dtype`, `preprocess_model` / `_process_model_before_weight_loading`, `postprocess_model` / `_process_model_after_weight_loading`, `get_quantize_ops`, `get_load_operations` and `update_weight_conversions`.

One naming caveat. Older versions of this API had `requires_parameters_quantization`, `check_quantized_param`, `create_quantized_param`, `update_missing_keys`, `adjust_target_dtype` and `integrate`. Those names are not in this commit's `quantizers/base.py`. Only a few comments still mention `create_quantized_param` (`quantizers/quantizer_hqq.py:62`, `quantizers/quantizer_quanto.py:75`, `integrations/hqq.py:58`). The current equivalents are `param_needs_quantization()` plus `get_quantize_ops()`, and `postprocess_model()` for the old `integrate`. I list this in "Not confirmed".

### The lifecycle inside `from_pretrained`

The calls are in `modeling_utils.py`. The order matters.

1. **Read the argument.** `quantization_config = kwargs.pop("quantization_config", None)` (`modeling_utils.py:4232`).
2. **Build the quantizer.** `get_hf_quantizer(config, quantization_config, device_map, weights_only, user_agent, gguf_file=gguf_file)` (`modeling_utils.py:4386-4388`). Inside `quantizers/auto.py:338`:
   - A `gguf_file` argument creates or fills a `GgufConfig`.
   - `pre_quantized` is true when `config.quantization_config`, or the text sub-config's, exists and `supports_quant_method` accepts it (`quantizers/auto.py:350-355`).
   - `merge_quantization_configs` reconciles the checkpoint config with the user config (`quantizers/auto.py:359-361`).
   - `AutoHfQuantizer.from_config(config.quantization_config, pre_quantized=...)` builds the subclass (`quantizers/auto.py:365-368`).
   - `validate_environment(device_map=..., weights_only=...)`, `update_device_map(device_map)` and `update_attn_implementation(config)` run (`quantizers/auto.py:378-383`).
   - Telemetry gets the method name in `user_agent["quant"]` unless the config dequantizes (`quantizers/auto.py:386-388`).
3. **Resolve checkpoint files.** A distributed checkpoint (DCP) is rejected when a quantizer is present: "Quantization is not supported when loading a distributed checkpoint" (`distributed/checkpoint.py:264-265`).
4. **GGUF header.** `hf_quantizer.read_header(checkpoint_files[0])` runs before the dtype is settled (`modeling_utils.py:4422-4424`).
5. **Settle the dtype.** `_get_dtype(..., hf_quantizer)` ends with `main_dtype = hf_quantizer.update_dtype(main_dtype)` (`modeling_utils.py:885-886`). GGUF keeps the file's own dtype here. AWQ may cast BF16 to FP16.
6. **Prepare kernels.** If `use_kernels` and a `kernel_config` are given, `register_kernel_replacements_and_fusions` runs (`modeling_utils.py:4448-4454`).
7. **Instantiate the model.** `get_init_context(dtype, is_quantized, ...)` puts the model on the meta device (`modeling_utils.py:4456`, `3852-3856`).
8. **Preprocess.** `hf_quantizer.preprocess_model(model=model, dtype=dtype, device_map=device_map, checkpoint_files=checkpoint_files)` (`modeling_utils.py:4463-4469`). This is the first hook that can change modules.
9. **GGUF state dict.** `hf_quantizer.get_state_dict(checkpoint_files[0], model)` (`modeling_utils.py:4471-4472`).
10. **Conversion mapping.** `get_model_conversion_mapping(model, key_mapping, hf_quantizer)` calls `hf_quantizer.update_weight_conversions(weight_conversions, model)` at the end (`conversion_mapping.py:3260-3261`).
11. **Device map.** `_get_device_map(model, device_map, max_memory, hf_quantizer)` (`modeling_utils.py:4485-4486`, `integrations/accelerate.py:340-378`). It calls `adjust_max_memory`, then `infer_auto_device_map(..., hf_quantizer=...)`, then `validate_environment(device_map=device_map)`.
12. **Load the weights.** `_load_pretrained_model` (`modeling_utils.py:4512-4514`). In `core_model_loading.py` the quantizer decides per tensor:
    - `param_needs_quantization(model, renamed_key)` and `get_quantize_ops()` for on-the-fly quantization (`core_model_loading.py:1971-1978`).
    - `get_new_dtype(mapping, tensor, _dtype, original_key)` for pre-quantized tensors (`core_model_loading.py:1988-1989`).
    - A shape mismatch is allowed for a quantized param (`core_model_loading.py:1659-1665`).
13. **Dispatch.** `accelerate_dispatch(model, hf_quantizer, device_map, ...)` when the map uses several devices or disk (`modeling_utils.py:4532-4534`).
14. **Postprocess.** `model.hf_quantizer = hf_quantizer`, then `hf_quantizer.postprocess_model(model)` (`modeling_utils.py:4536-4540`).
15. **Adapters.** `model.load_adapter(...)` runs after that (`modeling_utils.py:4542-4550`).

```mermaid
sequenceDiagram
    participant U as "from_pretrained"
    participant A as "get_hf_quantizer"
    participant Q as "HfQuantizer"
    participant L as "core_model_loading"
    U->>A: "config, quantization_config, device_map"
    A->>Q: "from_config() builds the subclass"
    A->>Q: "validate_environment(), update_device_map()"
    A->>Q: "update_attn_implementation()"
    U->>Q: "update_dtype()"
    U->>Q: "preprocess_model()"
    U->>Q: "update_weight_conversions()"
    U->>Q: "adjust_max_memory(), validate_environment()"
    L->>Q: "param_needs_quantization(), get_quantize_ops()"
    L->>Q: "get_new_dtype() for pre-quantized tensors"
    U->>Q: "postprocess_model()"
    U->>Q: "dequantize() only if asked"
```

Two extra hooks are easy to miss. `param_element_size` is used during the caching allocator warm-up (`modeling_utils.py:5240`). HQQ and Quark skip that warm-up (`modeling_utils.py:4567-4594`). `get_state_dict_and_metadata` is used on save (`modeling_utils.py:3442`). TorchAO uses it to flatten tensor subclasses into a safetensors-compatible dict (`quantizers/quantizer_torchao.py:76-82`).

### `preprocess_model` and `postprocess_model`

`preprocess_model` does four things (`quantizers/base.py:186-204`):

```python
setattr(model, "is_quantized", True)
setattr(model, "quantization_method", self.quantization_config.quant_method)
if self.pre_quantized:
    self._convert_model_for_quantization(model)
self._process_model_before_weight_loading(model, **kwargs)
self.update_parallel_plan(model, model.tp_plan)
self.update_parallel_plan(model, model.ep_plan)
```

`_convert_model_for_quantization` walks `named_modules()` and swaps classes listed in `MODULES_TO_PATCH_FOR_QUANTIZATION` (`quantizers/base.py:305-316`). The table has two entries (`quantizers/base.py:427-439`): `MiniCPM5MoeExperts` for AWQ, and `Llama4TextExperts` for compressed-tensors and bitsandbytes. The replacement modules (`SequentialLlama4TextExperts`, `SequentialMiniCPM5MoeExperts`) expose one linear per expert, so a per-expert checkpoint layout can load.

Each subclass's `_process_model_before_weight_loading` then replaces linears. bitsandbytes calls `replace_with_bnb_linear` (`quantizers/quantizer_bnb_4bit.py:113-135`). AWQ calls `replace_with_awq_linear` and `replace_quantization_scales` (`quantizers/quantizer_awq.py:64-78`). HQQ only tags modules with a quant config (`quantizers/quantizer_hqq.py:65-72`), because the real conversion happens later per parameter.

`postprocess_model` (`quantizers/base.py:209-227`) stores the config on `model.config.quantization_config`. If the config has `dequantize=True` and the model was pre-quantized, it removes every quantization marker (`remove_quantization_config`, `quantizers/base.py:229-241`). Otherwise `_assign_is_quantized` sets `config._is_quantized = True` on every `PreTrainedModel` submodule (`quantizers/base.py:66-71`). Then it calls the subclass hook, for example `setattr(model, "is_loaded_in_4bit", True)` (`quantizers/quantizer_bnb_4bit.py:137-139`).

### Auto dispatch: from a string to a class

`quantizers/auto.py` holds three layers.

**The config layer.** `AutoQuantizationConfig.from_dict` reads `quant_method` from a dict (`quantizers/auto.py:160-179`). If the dict has `load_in_8bit` or `load_in_4bit`, it rewrites the method as `bitsandbytes_8bit` or `bitsandbytes_4bit`. This is backward compatibility for old `config.json` files. It then looks the name up in `AUTO_QUANTIZATION_CONFIG_MAPPING` and calls `target_cls.from_dict(...)`.

`AutoQuantizationConfig.from_pretrained` calls `AutoConfig.from_pretrained`, requires a `quantization_config` attribute, builds the config, and applies user kwargs with `quantization_config.update(**kwargs)` (`quantizers/auto.py:181-192`).

**The quantizer layer.** `AutoHfQuantizer.from_config` accepts a config object or a dict (`quantizers/auto.py:201-228`). It reads `quant_method`. For bitsandbytes it appends `_8bit` or `_4bit`, because one config class covers both. It then looks up `AUTO_QUANTIZER_MAPPING` and calls `target_cls(quantization_config, **kwargs)`.

`AutoHfQuantizer.from_pretrained` is the two steps together (`quantizers/auto.py:230-233`).

**The registration layer.** `register_quantization_config(method)` and `register_quantizer(name)` add entries to the two dicts. They check the base class and reject duplicates (`quantizers/auto.py:306-335`). This is the extension point for out-of-tree quantizers.

The mapping has 27 entries in each dict at this commit, covering 26 quantizer classes. `"fp8"` and `"mxfp8"` share `FineGrainedFP8HfQuantizer`, while `"bitsandbytes_4bit"` and `"bitsandbytes_8bit"` are two separate classes.

`merge_quantization_configs` (`quantizers/auto.py:235-283`) decides what wins when both the checkpoint and the user give a config:

- A different config class is an error.
- For `LOADING_ATTRIBUTES_CONFIG_TYPES` (GPTQ, AWQ, AutoRound, FBGEMM FP8, compressed-tensors, MXFP4, Metal, fine-grained FP8; `quantizers/auto.py:140-149`) the loading-only fields from the user replace the checkpoint's, through `get_loading_attributes()`.
- The checkpoint config is otherwise kept, with a warning.

`supports_quant_method` (`quantizers/auto.py:285-303`) returns false for an unknown method and only logs a warning. Then `get_hf_quantizer` treats the checkpoint as not pre-quantized, so no quantizer is built and the model loads as a normal dense model.

### Two ways to build a quantized weight

**Path one: replace the module.** `preprocess_model` swaps `nn.Linear` for a quantized class such as `bnb.nn.Linear4bit`, `FP8Linear`, `HqqLinear`, `MetalLinear` or `EetqLinear`. The checkpoint tensors then load into that module's parameters and buffers. This path suits pre-quantized checkpoints, because the file already stores the scale buffers the module expects.

**Path two: per-parameter operations.** When the model is quantized on the fly, the checkpoint holds a float weight. The loader asks `param_needs_quantization(model, name)` for each tensor. If it returns true, the loader attaches `hf_quantizer.get_quantize_ops()` to that tensor's `WeightConverter` (`core_model_loading.py:1971-1978`). A `ConversionOps` object then transforms the collected tensors into the final parameter. `Bnb4bitQuantize` wraps the value in `bnb.nn.Params4bit` (`integrations/bitsandbytes.py`). The default `get_quantize_ops` raises `NotImplementedError` (`quantizers/base.py:318-321`), so a quantizer that cannot quantize on the fly fails loudly.

For pre-quantized checkpoints, `serialized_names` and `get_load_operations()` describe the file layout. `get_weight_conversions` builds one `WeightConverter` per logical parameter (`quantizers/base.py:335-343`). A `"deserialize"` operation rebuilds a parameter from several tensors. A `"dequantize"` operation also runs before the model's own converters, for example before an expert merge (`quantizers/base.py:327-333`). `update_weight_conversions` then rewrites the model's converters so they also collect the companion tensors such as `weight_scale_inv` (`quantizers/base.py:345-382`).

`get_new_dtype` (`quantizers/base.py:134-148`) decides the cast dtype at materialization time. If the tensor is floating point and no load operation owns it, it returns the module's dtype. If a deserializer or dequantizer will handle it, it returns `None`, so nobody casts the bytes first. The comment in `core_model_loading.py:1985-1987` gives the reason: casting would zero int8 storage or round FP8 twice.

### The quantizer catalog

Grouped by what decides the numbers.

**Group A: round-to-nearest, weight-only, library kernel.** The scale comes from the tensor itself, and an external library supplies the matmul.

- **bitsandbytes 4-bit** (`Bnb4BitHfQuantizer`): NF4 or FP4 weights with double quantization. `quantized_element_size` is 0.5. It is both loadable and quantizable on the fly.
- **bitsandbytes 8-bit** (`Bnb8BitHfQuantizer`): `LLM.int8()` with outlier columns kept in 16-bit. Size 1 byte.
- **HQQ** (`HqqHfQuantizer`): half-quadratic quantization. Modules are tagged with a quant config first, then converted per parameter.
- **Quanto** (`QuantoHfQuantizer`): `optimum-quanto`, INT8/FP8/INT4/INT2 weights. Not serializable.
- **EETQ** (`EetqHfQuantizer`): INT8 weight-only with a CUDA kernel.
- **TorchAO** (`TorchAoHfQuantizer`): any `torchao` config object, including `FqnToConfig` per-module rules. Trainable only for 8-bit configs.
- **HIGGS** (`HiggsHfQuantizer`): lookup-table quantization through FLUTE, with a Hadamard rotation.
- **SINQ** (`SinqHfQuantizer`): the SINQ method from the `sinq` package, with `method="asinq"` for the activation-aware variant.
- **Metal** (`MetalHfQuantizer`): affine quantization for Apple Silicon through Metal kernels.
- **Gemma** (`GemmaQuantizer`): pre-quantized Gemma checkpoints with packed INT2/4/8 layers and optional SRQ.

**Group B: optimization or calibration based.** These choose scales by looking at data or at the Hessian.

- **GPTQ** (`GptqHfQuantizer`): GPTQ through `optimum`'s `GPTQQuantizer` and `gptqmodel`. It can calibrate and quantize a float checkpoint on the fly.
- **AWQ** (`AwqQuantizer`): activation-aware scaling. Prequantized only, because `requires_calibration = True`.
- **AutoRound** (`AutoRoundQuantizer`): sign-rounding search. Calibration required.
- **AQLM** (`AqlmHfQuantizer`): AQLM codebooks (`in_group_size`, `out_group_size`, `num_codebooks`, `nbits_per_codebook`).
- **VPTQ** (`VptqHfQuantizer`): vector quantization with per-layer centroid configs (`VptqLayerConfig`).
- **SpQR** (`SpQRHfQuantizer`): SpQR with its `bits`, `beta1`, `beta2` and `shapes` config. Prequantized only.
- **Quark** (`QuarkHfQuantizer`): AMD Quark. On-the-fly is not supported.
- **compressed-tensors** (`CompressedTensorsHfQuantizer`): any scheme the compressed-tensors package describes, including KV-cache schemes.
- **BitNet** (`BitNetHfQuantizer`): ternary weights. Trainable only with `linear_class="autobitlinear"` and `quantization_mode="online"`.

**Group C: low-precision float and block formats.** The format itself is the point.

- **Fine-grained FP8** (`FineGrainedFP8HfQuantizer`): FP8 weights with block scales, default `(128, 128)`. The same class serves `mxfp8`, where the E8M0 scale byte is unpacked in `Fp8Dequantize._dequantize_one`.
- **FBGEMM FP8** (`FbgemmFp8HfQuantizer`): FP8 W8A8 with FBGEMM kernels and an activation scale upper bound (`activation_scale_ub`).
- **MXFP4** (`Mxfp4HfQuantizer`): microscaling FP4. The values come from the E2M1 grid `FP4_VALUES`, and scales are shared exponents (E8M0 bytes, biased by 127).
- **NVFP4** (`NVFP4HfQuantizer`): NVIDIA FP4 with per-block scales. It needs Blackwell (sm100+) and one CUDA device, and it cannot load a pre-quantized checkpoint yet.
- **FourOverSix** (`FourOverSixHfQuantizer`): FP4 from the FourOverSix project, with configurable weight and activation scale rules and an optional master-weight copy.
- **FP-Quant** (`FPQuantHfQuantizer`): simulates low-precision forward and backward passes.

**Group D: file format.**

- **GGUF** (`GgufHfQuantizer`): reads GGML block formats from a `.gguf` file, keeps them packed, and runs them through GGML kernels. It can dequantize the whole model as a fallback.

Nine quantizers set `requires_calibration = True`: AQLM, AWQ, AutoRound, BitNet, compressed-tensors, Gemma, Quark, SpQR and VPTQ. All others inherit `False`. That flag is the code's own line between "can quantize a float checkpoint while loading" and "needs a quantized checkpoint or a calibration run".

### Quantization config classes and `config.json`

`QuantizationConfigMixin` (`utils/quantization_config.py:96`) is a dataclass with one required field, `quant_method`. It provides `from_dict`, `to_dict`, `to_diff_dict`, `to_json_string`, `to_json_file`, `update`, `__iter__` and `__repr__`. `from_dict` builds the object and then applies extra kwargs that match existing attributes. `update` does the same and returns the unused keys.

`QuantizationMethod` (`utils/quantization_config.py:43-69`) is a `str` enum. Its values are the strings used in `config.json`: `bitsandbytes`, `gptq`, `awq`, `aqlm`, `vptq`, `quanto`, `eetq`, `higgs`, `hqq`, `compressed-tensors`, `fbgemm_fp8`, `torchao`, `gguf`, `bitnet`, `spqr`, `fp8`, `quark`, `fp_quant`, `auto-round`, `mxfp4`, `nvfp4`, `mxfp8`, `metal`, `fouroversix`, `sinq`, `gemma`.

The main subclasses are:

| class | main fields |
| --- | --- |
| `BitsAndBytesConfig` | `load_in_4bit`, `load_in_8bit`, `llm_int8_threshold`, `llm_int8_skip_modules`, `llm_int8_enable_fp32_cpu_offload`, `bnb_4bit_compute_dtype`, `bnb_4bit_quant_type`, `bnb_4bit_use_double_quant`, `bnb_4bit_quant_storage` |
| `GPTQConfig` | `bits`, `group_size`, `damp_percent`, `desc_act`, `sym`, `true_sequential`, `format`, `backend`, `dataset`, `tokenizer`, `model_seqlen`, `modules_in_block_to_quantize` |
| `AwqConfig` (extends `GPTQConfig`) | `zero_point`, `backend` (`AwqBackend`), `modules_to_not_convert`, `version` alias for `format` |
| `HqqConfig` | `quant_config`, `skip_modules`, `axis`, `dynamic_config` |
| `QuantoConfig` | `weights`, `activations`, `modules_to_not_convert` |
| `EetqConfig` | `weights` (only `int8`), `modules_to_not_convert` |
| `CompressedTensorsConfig` | `quantization_config` (the package's own object), `dequantize`, `use_optimized_inference` |
| `FineGrainedFP8Config` | `activation_scheme`, `weight_block_size`, `dequantize`, `modules_to_convert`, `scale_fmt`, `expert_dtype` |
| `Mxfp4Config` | `modules_to_not_convert`, `dequantize` |
| `MetalConfig` | `bits`, `group_size`, `modules_to_not_convert`, `dequantize` |
| `TorchAoConfig` | `quant_type`, `modules_to_not_convert`, `include_input_output_embeddings`, `untie_embedding_weights` |
| `GgufConfig` | `gguf_file`, `dequantize` |
| `NVFP4Config`, `SpQRConfig`, `AqlmConfig`, `VptqConfig`, `HiggsConfig`, `FPQuantConfig`, `BitNetQuantConfig`, `QuarkConfig`, `SinqConfig`, `GemmaQuantizationConfig`, `FourOverSixConfig`, `AutoRoundConfig`, `FbgemmFp8Config` | method-specific fields |

`config.json` gets the dict from `to_dict()`. `PreTrainedConfig.to_dict` writes it under the `quantization_config` key, using `to_dict()` when the value is an object (`configuration_utils.py:1315-1319`). For bitsandbytes, the dict contains the two load flags, the compute dtype as a string, and the storage dtype as a string (`utils/quantization_config.py:571-582`). For compressed-tensors it is the nested package config (`utils/quantization_config.py:1217-1230`).

When a model loads, `AutoConfig` reads that key, and `get_hf_quantizer` turns it back into an object. So a quantized checkpoint is self-describing. The user does not pass a config.

### Choosing quantization as a user

At this commit there are four practical routes.

1. **Load a pre-quantized checkpoint.** Pass nothing. `config.json` holds the `quantization_config`, and `get_hf_quantizer` sets `pre_quantized=True` (`quantizers/auto.py:350-355`).
2. **Quantize while loading.** Pass a config object:
   ```python
   from transformers import BitsAndBytesConfig
   model = AutoModelForCausalLM.from_pretrained(
       path, quantization_config=BitsAndBytesConfig(load_in_4bit=True)
   )
   ```
   `pre_quantized` is then false, and the per-parameter path runs.
3. **Override loading-only fields of a checkpoint config.** For example, `GPTQConfig(bits=4, backend="marlin")`, or `CompressedTensorsConfig(dequantize=True)`. Only fields returned by `get_loading_attributes()` are copied (`quantizers/auto.py:268-276`).
4. **GGUF.** `from_pretrained(path, gguf_file="model.gguf")`. `get_hf_quantizer` builds a `GgufConfig` (`quantizers/auto.py:339-348`).

Related flags:

- `dtype`: the quantizer can change it in `update_dtype`. GPTQ and EETQ only log a suggestion. AWQ casts BF16 to FP16 on CUDA or XPU (`quantizers/quantizer_awq.py:54-62`).
- `device_map`: the quantizer can set or reject it in `update_device_map` and `validate_environment`. bitsandbytes defaults to the current accelerator (`quantizers/quantizer_bnb_4bit.py:94-111`). NVFP4 requires one CUDA device. HQQ and Quanto reject CPU or disk entries.
- `max_memory`: `adjust_max_memory` shrinks it by 10 percent for bitsandbytes, Quanto and TorchAO, because quantization needs temporary buffers.
- `attn_implementation`: `update_attn_implementation` may set a default. GGUF remembers whether the user asked, and may set `ggml-org/ggml-attn` after loading (`quantizers/quantizer_gguf.py:91-94`, `158-166`).
- `dequantize=True` in the config: weights are unpacked at load time, and the quantization markers are removed afterwards (`quantizers/base.py:222-225`).

The legacy top-level `load_in_4bit=True` / `load_in_8bit=True` arguments are no longer read by `from_pretrained` at this commit. Only dict keys inside a serialized quantization config are read (`quantizers/auto.py:164-166`, `288-290`).

### Integrations by purpose

**Accelerators and distributed training.** `integrations/accelerate.py` reimplements device-map sizing with quantization-aware helpers and holds `accelerate_dispatch` and disk offload. `integrations/deepspeed.py` holds `HfDeepSpeedConfig` and ZeRO-3 state. `integrations/fsdp.py` is a re-export of `distributed/fsdp.py`. `integrations/tensor_parallel.py` is a shim over `distributed/tensor_parallel.py`. `integrations/tpu.py` holds TPU dataloader and XLA FSDP helpers.

**Attention kernels.** `integrations/sdpa_attention.py`, `integrations/flash_attention.py` and `integrations/flex_attention.py` are the real forward functions behind the `sdpa`, `flash_attention_2` and `flex_attention` backends. `integrations/eager_paged.py`, `integrations/sdpa_paged.py` and `integrations/flash_paged.py` handle the paged KV cache. `integrations/msa_attention.py` is a sparse attention kernel for SM100. `integrations/npu_flash_attention.py` wraps Ascend NPU fusion attention. `integrations/latent_attention.py` prepares MLA and DSA inputs. Section 05 owns the dispatch and the masks; this section only owns the adapter files.

**Quantization libraries.** One adapter per format: `integrations/aqlm.py`, `integrations/awq.py`, `integrations/bitnet.py`, `integrations/bitsandbytes.py`, `integrations/compressed_tensors.py`, `integrations/eetq.py`, `integrations/fbgemm_fp8.py`, `integrations/finegrained_fp8.py`, `integrations/fouroversix.py`, `integrations/fp_quant.py`, `integrations/gemma_quant.py`, `integrations/higgs.py`, `integrations/hqq.py`, `integrations/metal_quantization.py`, `integrations/mxfp4.py`, `integrations/nvfp4.py`, `integrations/quanto.py`, `integrations/sinq.py`, `integrations/spqr.py`, `integrations/vptq.py`, `integrations/torchao.py`. Each provides the quantized module class and the conversion operations its quantizer names.

**MoE kernels.** `integrations/moe.py` chooses an expert forward from the requested `experts_implementation`: `batched_mm_experts_forward`, `grouped_mm_experts_forward`, SonicMoE or DeepGEMM. `integrations/deepgemm.py` and `integrations/sonicmoe.py` load their kernels from the Hub.

**Formats and tokenizers.** `integrations/ggml.py` maps GGUF metadata to config fields. `integrations/gguf/` reads the file, dequantizes blocks, maps tensor names, maps the tokenizer and runs kernels. `integrations/mistral/` detects and converts the tekken tokenizer. `integrations/tiktoken.py` converts a tiktoken encoding to a fast tokenizer vocabulary.

**PEFT.** `integrations/peft.py` holds `PeftAdapterMixin` and `maybe_load_adapters`.

**Export and training helpers.** `integrations/executorch.py` wraps models for ExecuTorch export with static or hybrid caches. `integrations/neftune.py` adds embedding noise. `integrations/liger.py` patches Liger Triton kernels. `integrations/integration_utils.py` holds the Trainer callbacks for TensorBoard, W&B, Trackio, MLflow, Comet, Neptune, ClearML, DagsHub, DVCLive, SwanLab, AzureML, CodeCarbon, Flyte and Kubeflow, plus Optuna, Ray Tune and W&B hyperparameter search.

**Heterogeneity.** `integrations/heterogeneity/configuration_utils.py` provides `HeterogeneousConfigMixin`. It lets one config hold per-layer overrides, for example different attention types or quantization per layer.

### Kernels: `KernelConfig` and `hub_kernels`

`KernelConfig` (`utils/kernel_config.py:100`) is a small `PushToHubMixin`. Its fields are `kernel_mapping` (layer name to kernel repo), `registered_layer_names`, `use_local_kernel` and `inherit_mapping`.

It has three jobs:

- `sanitize_kernel_mapping(model)` checks every entry. Each layer name must be registered in the model. Each device must be in `KERNELS_SUPPORTED_DEVICE_TYPES` (`cuda`, `rocm`, `xpu`, `npu`, `neuron`, `tpu`, `mps`). Each repo must look like `org/repo:layer_name` or `/abs/path:layer_name`.
- `create_compatible_mapping(device, mode)` turns the simple mapping into the nested `{layer: {device: {Mode: LayerRepository}}}` form that the `kernels` library expects (`utils/kernel_config.py:270-353`).
- `store_registered_layer_names(model)` collects the `kernel_layer_name` attributes that `use_kernel_forward_from_hub` put on modules.

`integrations/hub_kernels.py` consumes it. `kernelize` (`integrations/hub_kernels.py:554-583`) resolves the device and mode, builds the mapping, and calls the kernels library's kernelizer with fallbacks. `register_kernel_replacements_and_fusions` (`integrations/hub_kernels.py:737`) runs earlier, at model build time, so layers can be swapped before weights load. Everything is gated by `USE_HUB_KERNELS`, which defaults to true (`integrations/hub_kernels.py:66-67`).

### PEFT helpers

`utils/peft_utils.py` is small. It defines the adapter file names (`adapter_config.json`, `adapter_model.bin`, `adapter_model.safetensors`), `find_adapter_config_file` and `check_peft_version`.

`find_adapter_config_file` checks a local directory or downloads the file from the Hub with `cached_file`, and returns `None` when the model is not an adapter. `from_pretrained` uses it to decide whether a path is a full model or an adapter. `check_peft_version(min_version)` raises when PEFT is missing or too old. `integrations/peft.py` and the adapter loading path in `from_pretrained` (`modeling_utils.py:4542-4550`) read it. Section 12 covers PEFT training.

## Key data structures

| `HfQuantizer` member | type | meaning |
| --- | --- | --- |
| `quantization_config` | `QuantizationConfigMixin` | The method's config object. |
| `pre_quantized` | `bool` | True when the checkpoint weights are already quantized. |
| `requires_calibration` | `bool` (class) | The method needs data to choose scales. |
| `serialized_names` | `dict[str, list[str]]` (class) | Logical param name to checkpoint tensor names. |
| `quantized_element_size` | `float \| None` (property) | Bytes per element while quantized. |
| `is_trainable` | `bool` (abstract property) | Can the loaded model be trained? |
| `is_serializable` | `bool` (abstract method) | Can the loaded model be saved? |
| `is_qat_trainable` | `bool` (property) | Can it do quantization-aware training? |
| `is_compileable` | `bool` (property) | Can it be `torch.compile`d? |

| `KernelConfig` member | type | meaning |
| --- | --- | --- |
| `kernel_mapping` | `dict[str, Any]` | Layer name to kernel repo, per device and mode. |
| `registered_layer_names` | `dict[str, str]` | Module path to registered kernel layer name. |
| `use_local_kernel` | `bool` | Treat repo names as local paths. |
| `inherit_mapping` | `bool` | Merge with the kernels library's own mapping. |

| method | quantizer class | notes |
| --- | --- | --- |
| `bitsandbytes_4bit` | `Bnb4BitHfQuantizer` | 0.5 byte per element, serializable, trainable. |
| `bitsandbytes_8bit` | `Bnb8BitHfQuantizer` | 1 byte per element, serializable, trainable. |
| `gptq` | `GptqHfQuantizer` | Uses optimum plus gptqmodel. |
| `awq` | `AwqQuantizer` | Needs a prequantized checkpoint. |
| `hqq` | `HqqHfQuantizer` | Module tagging, then per-param conversion. |
| `compressed-tensors` | `CompressedTensorsHfQuantizer` | Optional FP8 kernel path. |
| `fp8` / `mxfp8` | `FineGrainedFP8HfQuantizer` | One class, two mapping names. |
| `gguf` | `GgufHfQuantizer` | Keeps GGML blocks, not serializable. |
| `nvfp4` | `NVFP4HfQuantizer` | On-the-fly only, not serializable. |
| `quanto` | `QuantoHfQuantizer` | Not serializable. |
| `quark` | `QuarkHfQuantizer` | Not serializable. |

## Pseudocode

Simplified. The names match the real code, but the control flow is flattened.

```python
# Simplified: get_hf_quantizer, auto.py:338-389
def get_hf_quantizer(config, user_config, device_map, weights_only, user_agent, gguf_file=None):
    if gguf_file is not None:
        user_config = user_config or GgufConfig(gguf_file=gguf_file)

    saved = config.quantization_config or config.get_text_config(decoder=True).quantization_config
    pre_quantized = saved is not None and AutoHfQuantizer.supports_quant_method(saved)

    if pre_quantized or user_config is not None:
        if pre_quantized:
            config.quantization_config = merge_quantization_configs(saved, user_config)
        else:
            config.quantization_config = user_config
        quantizer = AutoHfQuantizer.from_config(config.quantization_config, pre_quantized=pre_quantized)
    else:
        quantizer = None

    if quantizer is not None:
        quantizer.validate_environment(device_map=device_map, weights_only=weights_only)
        device_map = quantizer.update_device_map(device_map)
        config = quantizer.update_attn_implementation(config)
    return quantizer, config, device_map
```

```python
# Simplified: the loading hooks, modeling_utils.py and core_model_loading.py
quantizer, config, device_map = get_hf_quantizer(config, quantization_config, device_map, ...)
dtype = _get_dtype(...)
dtype = quantizer.update_dtype(dtype)                        # modeling_utils.py:886

with meta_device_context():
    model = cls(config)
    if quantizer is not None:
        quantizer.preprocess_model(model, dtype=dtype, device_map=device_map,
                                   checkpoint_files=checkpoint_files)
        # inside: mark quantized, patch special modules, replace linears, update tp/ep plans

weight_conversions = get_model_conversion_mapping(model, key_mapping, quantizer)
# inside: quantizer.update_weight_conversions -> serialized names + load operations

for original_key, tensor in checkpoint.items():
    renamed_key = rename(original_key)
    if quantizer is not None and not quantizer.pre_quantized \
            and quantizer.param_needs_quantization(model, renamed_key):
        converter.quantization_operation = quantizer.get_quantize_ops()
    if quantizer is not None and quantizer.pre_quantized:
        dtype_for_tensor = quantizer.get_new_dtype(converter, tensor, dtype, original_key)
    apply(converter, tensor, dtype_for_tensor)

model.hf_quantizer = quantizer
quantizer.postprocess_model(model)   # config, flags, dequantize if requested
```

## Knobs

| knob | where it is read | effect |
| --- | --- | --- |
| `quantization_config=` | `modeling_utils.py:4232` | The user config object. |
| `gguf_file=` | `quantizers/auto.py:339-348` | Creates or fills a `GgufConfig`. |
| `quantization_config` in `config.json` | `quantizers/auto.py:350-353`, `configuration_utils.py:1315-1319` | Makes the checkpoint pre-quantized. |
| `dtype` | `modeling_utils.py:885-886` | Quantizer may keep, warn or change it. |
| `device_map`, `max_memory` | `integrations/accelerate.py:340-378` | Quantizer may alter or reject them. |
| `dequantize` | `quantizers/base.py:222-225`, many configs | Load dense weights and drop the quant config. |
| `use_optimized_inference` | `quantizers/quantizer_compressed_tensors.py:77-89` | Use FP8 kernels when the hardware supports them. |
| `use_kernels`, `kernel_config`, `kernels_mode` | `modeling_utils.py:4437-4454` | Hub kernel replacement and fusions. |
| `USE_HUB_KERNELS` env var | `integrations/hub_kernels.py:66-67`, `is_env_variable_true` | Disable all hub kernels when false. |
| `modules_to_not_convert`, `_keep_in_fp32_modules` | `quantizers/base.py:262-282` | Layers kept in full precision. |
| `attn_implementation` | `quantizers/auto.py:383`, `quantizers/quantizer_gguf.py:91-94` | Quantizer may set a default backend. |
| `load_in_4bit` / `load_in_8bit` dict keys | `quantizers/auto.py:164-166`, `288-290` | Legacy dispatch to the bitsandbytes quantizers. |

## How it connects

- **With section 03 (loading a checkpoint).** Section 03 owns `from_pretrained`, checkpoint resolution, `core_model_loading.py` and the conversion machinery. This section owns the hook object that section 03 calls. The boundary is the `HfQuantizer` interface: `param_needs_quantization`, `get_quantize_ops`, `get_new_dtype`, `serialized_names` and `update_weight_conversions`. When the quantizer is `None`, section 03's path is unchanged.
- **With section 05 (attention).** Section 05 owns `ALL_ATTENTION_FUNCTIONS`, the masks and the backend selection. This section owns the adapter modules that section 05 dispatches to (`integrations/sdpa_attention.py`, `integrations/flash_attention.py`, `integrations/flex_attention.py`, the paged variants, MSA and NPU wrappers), plus `update_attn_implementation`, which lets a quantizer pick a backend before the model is built.
- **With section 02 (modeling core).** The quantizer patches modules that the core instantiates, and `_assign_is_quantized` writes `config._is_quantized`, which flash attention reads (`integrations/flash_attention.py`, `get_target_dtype`).
- **With section 04 (Auto classes).** `AutoQuantizationConfig.from_pretrained` uses `AutoConfig`. The quantization configs are also exported from `transformers`.
- **With section 11 (KV caches).** compressed-tensors can carry a `kv_cache_scheme`, and the paged attention adapters read the paged cache objects.
- **With section 12 (training).** `is_trainable`, `is_qat_trainable`, PEFT adapters, `integrations/neftune.py`, `integrations/liger.py` and the tracking callbacks in `integrations/integration_utils.py` belong to training workflows.
- **With section 14 (pipelines, CLI, distributed, exporters).** `integrations/executorch.py`, `integrations/tpu.py`, `integrations/deepspeed.py`, `integrations/fsdp.py` and `integrations/tensor_parallel.py` are consumed by the distributed and export paths there.
- **With section 01 (lazy imports).** Every name in `integrations/__init__.py` is loaded through `_LazyModule`, so importing `transformers` does not import DeepSpeed, bitsandbytes or the kernels.

## Not confirmed

- Older versions had `requires_parameters_quantization`, `check_quantized_param`, `create_quantized_param`, `update_missing_keys`, `adjust_target_dtype` and `integrate` as `HfQuantizer` methods. They do not exist in `quantizers/base.py` at commit 810061e; only comments mention `create_quantized_param`. Their jobs are now done by `param_needs_quantization`, `get_quantize_ops`, `get_new_dtype`, `update_weight_conversions` and `postprocess_model`.
- Whether `from_pretrained(..., load_in_4bit=True)` still works as a top-level argument. No code in `src/transformers` reads that key outside a serialized quantization config dict, but I did not run it to see the error.
- `HfQuantizer.is_serializable` is declared as an abstract method (`quantizers/base.py:298-299`), but some subclasses define it as a property (for example `NVFP4HfQuantizer`, `quantizers/quantizer_nvfp4.py:109-111`). Whether both forms are safe at call sites was not tested.
- I did not read every one of the 60 integration files line by line. The file-map lines for the ones I only inspected at their top level (for example `integrations/tpu.py`, `integrations/executorch.py`, `integrations/bitnet.py`, `integrations/gemma_quant.py`) come from their module docstrings and top-level definitions, not from a full read.
- Exact kernel availability per device (which GPU generation runs which quantization kernel) is decided at runtime in each `validate_environment`, often by compute capability. I report the checks I read, but I did not verify them on hardware.
