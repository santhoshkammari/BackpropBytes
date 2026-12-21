# 08. Quantization and low-level kernels

> Scope: `vllm/model_executor/layers/quantization/` (all methods, `utils/`, `online/`, `kv_cache.py`), the quantized MoE path in `vllm/model_executor/layers/fused_moe/` (`fused_moe_method_base.py`, `oracle/`), `vllm/model_executor/kernels/` (linear kernel registry), `vllm/kernels/`, `vllm/_custom_ops.py`, and the quantization folders of `csrc/` (`quantization/`, `cutlass_extensions/`, `moe/`, `rocm/`). Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    accTitle: In one picture
    accDescr: Flowchart: config.json quantization_config; ModelConfig._verify_quantization(); get_quantization_config(name) registry; get_quant_config() builds QuantizationConfig; ...
    A["config.json quantization_config"] --> B["ModelConfig._verify_quantization()"]
    B --> C["get_quantization_config(name) registry"]
    C --> D["get_quant_config() builds QuantizationConfig"]
    D --> E["VllmConfig.quant_config"]
    E --> F["LinearBase.__init__ calls resolve_quant_method()"]
    E --> G["RoutedExperts calls resolve_quant_method()"]
    E --> H["Attention _init_kv_cache_quant()"]
    F --> I["LinearMethodBase: Fp8LinearMethod, AutoGPTQLinearMethod, ..."]
    G --> J["FusedMoEMethodBase: Fp8MoEMethod, AutoGPTQMoEMethod, ..."]
    H --> K["BaseKVCacheMethod: k_scale, v_scale"]
    I --> L["init_fp8_linear_kernel() or choose_mp_linear_kernel()"]
    L --> M["LinearKernel: Cutlass, Marlin, Machete, FlashInfer, DeepGEMM, Triton, Torch"]
    J --> N["select_fp8_moe_backend() oracle"]
    N --> O["FusedMoEKernel with experts class"]
    M --> P["vllm/_custom_ops.py wrappers"]
    O --> P
    K --> Q["reshape_and_cache_flash with k_scale"]
    P --> R["torch.ops._C kernels from csrc"]
    Q --> R
```

Quantization in vLLM has three layers of code.
The top layer is a **config** (`QuantizationConfig`) that reads the checkpoint's `quantization_config`.
The middle layer is a **method** (`QuantizeMethodBase`) per model layer. It creates weights, repacks them after loading, and runs them.
The bottom layer is a **kernel** (`LinearKernel` or a MoE experts class). vLLM picks the kernel at load time from a priority list, filtered by GPU capability.
The kernels call C++/CUDA ops through `vllm/_custom_ops.py`, which wraps `torch.ops._C.*` built from `csrc/`.

## What this part does

Quantization stores weights (and sometimes activations and the KV cache) in fewer bits.
Examples: FP8 (8-bit float), INT4 (4-bit integer), NVFP4 and MXFP4 (4-bit floats with block scales).
Fewer bits means less GPU memory and less memory traffic. Tensor-core math on FP8 or FP4 is also faster.

A **scale** is a float that maps the small numbers back to real values: `real ≈ quantized * scale`.
A scale can cover the whole tensor (**per-tensor**), one output row (**per-channel**), one token (**per-token**), or a block such as 128x128 (**block-wise**) or a group of 32/64/128 input values (**group-wise**).

<figure class="dg">
<svg viewBox="0 0 480 358" role="img" aria-label="Four scale layouts on a small matrix: per-tensor has one scale for all values; per-channel or per-token has one scale per row; block-wise has one scale per 128 by 128 tile; group-wise has one scale per group of 32, 64 or 128 input values in a row."><title>Four scale layouts on a small matrix: per-tensor has one scale for all values; per-channel or per-token has one scale per row; block-wise has one scale per 128 by 128 tile; group-wise has one scale per group of 32, 64 or 128 input values in a row.</title><desc>Rows are output channels (weights) or tokens (activations); columns are input values. Finer scales track the numbers better but cost more scale storage.</desc>
<text class="h" x="20" y="22">Which values share one scale</text>
<text class="s m" x="20" y="42">real ≈ quantized × scale; same shade = one scale</text>
<rect class="bxa" x="70" y="60" width="16" height="16"/>
<rect class="bxa" x="86" y="60" width="16" height="16"/>
<rect class="bxa" x="102" y="60" width="16" height="16"/>
<rect class="bxa" x="118" y="60" width="16" height="16"/>
<rect class="bxa" x="134" y="60" width="16" height="16"/>
<rect class="bxa" x="150" y="60" width="16" height="16"/>
<rect class="bxa" x="70" y="76" width="16" height="16"/>
<rect class="bxa" x="86" y="76" width="16" height="16"/>
<rect class="bxa" x="102" y="76" width="16" height="16"/>
<rect class="bxa" x="118" y="76" width="16" height="16"/>
<rect class="bxa" x="134" y="76" width="16" height="16"/>
<rect class="bxa" x="150" y="76" width="16" height="16"/>
<rect class="bxa" x="70" y="92" width="16" height="16"/>
<rect class="bxa" x="86" y="92" width="16" height="16"/>
<rect class="bxa" x="102" y="92" width="16" height="16"/>
<rect class="bxa" x="118" y="92" width="16" height="16"/>
<rect class="bxa" x="134" y="92" width="16" height="16"/>
<rect class="bxa" x="150" y="92" width="16" height="16"/>
<rect class="bxa" x="70" y="108" width="16" height="16"/>
<rect class="bxa" x="86" y="108" width="16" height="16"/>
<rect class="bxa" x="102" y="108" width="16" height="16"/>
<rect class="bxa" x="118" y="108" width="16" height="16"/>
<rect class="bxa" x="134" y="108" width="16" height="16"/>
<rect class="bxa" x="150" y="108" width="16" height="16"/>
<rect class="bxa" x="70" y="124" width="16" height="16"/>
<rect class="bxa" x="86" y="124" width="16" height="16"/>
<rect class="bxa" x="102" y="124" width="16" height="16"/>
<rect class="bxa" x="118" y="124" width="16" height="16"/>
<rect class="bxa" x="134" y="124" width="16" height="16"/>
<rect class="bxa" x="150" y="124" width="16" height="16"/>
<rect class="bxa" x="70" y="140" width="16" height="16"/>
<rect class="bxa" x="86" y="140" width="16" height="16"/>
<rect class="bxa" x="102" y="140" width="16" height="16"/>
<rect class="bxa" x="118" y="140" width="16" height="16"/>
<rect class="bxa" x="134" y="140" width="16" height="16"/>
<rect class="bxa" x="150" y="140" width="16" height="16"/>
<text class="s" x="118" y="174" text-anchor="middle">per-tensor</text><text class="s m" x="118" y="190" text-anchor="middle">1 scale for all</text>
<rect class="bxa" x="300" y="60" width="16" height="16"/>
<rect class="bxa" x="316" y="60" width="16" height="16"/>
<rect class="bxa" x="332" y="60" width="16" height="16"/>
<rect class="bxa" x="348" y="60" width="16" height="16"/>
<rect class="bxa" x="364" y="60" width="16" height="16"/>
<rect class="bxa" x="380" y="60" width="16" height="16"/>
<rect class="bxo" x="300" y="76" width="16" height="16"/>
<rect class="bxo" x="316" y="76" width="16" height="16"/>
<rect class="bxo" x="332" y="76" width="16" height="16"/>
<rect class="bxo" x="348" y="76" width="16" height="16"/>
<rect class="bxo" x="364" y="76" width="16" height="16"/>
<rect class="bxo" x="380" y="76" width="16" height="16"/>
<rect class="bxa" x="300" y="92" width="16" height="16"/>
<rect class="bxa" x="316" y="92" width="16" height="16"/>
<rect class="bxa" x="332" y="92" width="16" height="16"/>
<rect class="bxa" x="348" y="92" width="16" height="16"/>
<rect class="bxa" x="364" y="92" width="16" height="16"/>
<rect class="bxa" x="380" y="92" width="16" height="16"/>
<rect class="bxo" x="300" y="108" width="16" height="16"/>
<rect class="bxo" x="316" y="108" width="16" height="16"/>
<rect class="bxo" x="332" y="108" width="16" height="16"/>
<rect class="bxo" x="348" y="108" width="16" height="16"/>
<rect class="bxo" x="364" y="108" width="16" height="16"/>
<rect class="bxo" x="380" y="108" width="16" height="16"/>
<rect class="bxa" x="300" y="124" width="16" height="16"/>
<rect class="bxa" x="316" y="124" width="16" height="16"/>
<rect class="bxa" x="332" y="124" width="16" height="16"/>
<rect class="bxa" x="348" y="124" width="16" height="16"/>
<rect class="bxa" x="364" y="124" width="16" height="16"/>
<rect class="bxa" x="380" y="124" width="16" height="16"/>
<rect class="bxo" x="300" y="140" width="16" height="16"/>
<rect class="bxo" x="316" y="140" width="16" height="16"/>
<rect class="bxo" x="332" y="140" width="16" height="16"/>
<rect class="bxo" x="348" y="140" width="16" height="16"/>
<rect class="bxo" x="364" y="140" width="16" height="16"/>
<rect class="bxo" x="380" y="140" width="16" height="16"/>
<text class="s" x="348" y="174" text-anchor="middle">per-channel / per-token</text><text class="s m" x="348" y="190" text-anchor="middle">1 scale per row</text>
<rect class="bxa" x="70" y="216" width="16" height="16"/>
<rect class="bxa" x="86" y="216" width="16" height="16"/>
<rect class="bxa" x="102" y="216" width="16" height="16"/>
<rect class="bxo" x="118" y="216" width="16" height="16"/>
<rect class="bxo" x="134" y="216" width="16" height="16"/>
<rect class="bxo" x="150" y="216" width="16" height="16"/>
<rect class="bxa" x="70" y="232" width="16" height="16"/>
<rect class="bxa" x="86" y="232" width="16" height="16"/>
<rect class="bxa" x="102" y="232" width="16" height="16"/>
<rect class="bxo" x="118" y="232" width="16" height="16"/>
<rect class="bxo" x="134" y="232" width="16" height="16"/>
<rect class="bxo" x="150" y="232" width="16" height="16"/>
<rect class="bxa" x="70" y="248" width="16" height="16"/>
<rect class="bxa" x="86" y="248" width="16" height="16"/>
<rect class="bxa" x="102" y="248" width="16" height="16"/>
<rect class="bxo" x="118" y="248" width="16" height="16"/>
<rect class="bxo" x="134" y="248" width="16" height="16"/>
<rect class="bxo" x="150" y="248" width="16" height="16"/>
<rect class="bxo" x="70" y="264" width="16" height="16"/>
<rect class="bxo" x="86" y="264" width="16" height="16"/>
<rect class="bxo" x="102" y="264" width="16" height="16"/>
<rect class="bxa" x="118" y="264" width="16" height="16"/>
<rect class="bxa" x="134" y="264" width="16" height="16"/>
<rect class="bxa" x="150" y="264" width="16" height="16"/>
<rect class="bxo" x="70" y="280" width="16" height="16"/>
<rect class="bxo" x="86" y="280" width="16" height="16"/>
<rect class="bxo" x="102" y="280" width="16" height="16"/>
<rect class="bxa" x="118" y="280" width="16" height="16"/>
<rect class="bxa" x="134" y="280" width="16" height="16"/>
<rect class="bxa" x="150" y="280" width="16" height="16"/>
<rect class="bxo" x="70" y="296" width="16" height="16"/>
<rect class="bxo" x="86" y="296" width="16" height="16"/>
<rect class="bxo" x="102" y="296" width="16" height="16"/>
<rect class="bxa" x="118" y="296" width="16" height="16"/>
<rect class="bxa" x="134" y="296" width="16" height="16"/>
<rect class="bxa" x="150" y="296" width="16" height="16"/>
<text class="s" x="118" y="330" text-anchor="middle">block-wise</text><text class="s m" x="118" y="346" text-anchor="middle">1 per 128×128 tile</text>
<rect class="bxa" x="300" y="216" width="16" height="16"/>
<rect class="bxa" x="316" y="216" width="16" height="16"/>
<rect class="bxa" x="332" y="216" width="16" height="16"/>
<rect class="bxo" x="348" y="216" width="16" height="16"/>
<rect class="bxo" x="364" y="216" width="16" height="16"/>
<rect class="bxo" x="380" y="216" width="16" height="16"/>
<rect class="bxo" x="300" y="232" width="16" height="16"/>
<rect class="bxo" x="316" y="232" width="16" height="16"/>
<rect class="bxo" x="332" y="232" width="16" height="16"/>
<rect class="bxa" x="348" y="232" width="16" height="16"/>
<rect class="bxa" x="364" y="232" width="16" height="16"/>
<rect class="bxa" x="380" y="232" width="16" height="16"/>
<rect class="bxa" x="300" y="248" width="16" height="16"/>
<rect class="bxa" x="316" y="248" width="16" height="16"/>
<rect class="bxa" x="332" y="248" width="16" height="16"/>
<rect class="bxo" x="348" y="248" width="16" height="16"/>
<rect class="bxo" x="364" y="248" width="16" height="16"/>
<rect class="bxo" x="380" y="248" width="16" height="16"/>
<rect class="bxo" x="300" y="264" width="16" height="16"/>
<rect class="bxo" x="316" y="264" width="16" height="16"/>
<rect class="bxo" x="332" y="264" width="16" height="16"/>
<rect class="bxa" x="348" y="264" width="16" height="16"/>
<rect class="bxa" x="364" y="264" width="16" height="16"/>
<rect class="bxa" x="380" y="264" width="16" height="16"/>
<rect class="bxa" x="300" y="280" width="16" height="16"/>
<rect class="bxa" x="316" y="280" width="16" height="16"/>
<rect class="bxa" x="332" y="280" width="16" height="16"/>
<rect class="bxo" x="348" y="280" width="16" height="16"/>
<rect class="bxo" x="364" y="280" width="16" height="16"/>
<rect class="bxo" x="380" y="280" width="16" height="16"/>
<rect class="bxo" x="300" y="296" width="16" height="16"/>
<rect class="bxo" x="316" y="296" width="16" height="16"/>
<rect class="bxo" x="332" y="296" width="16" height="16"/>
<rect class="bxa" x="348" y="296" width="16" height="16"/>
<rect class="bxa" x="364" y="296" width="16" height="16"/>
<rect class="bxa" x="380" y="296" width="16" height="16"/>
<text class="s" x="348" y="330" text-anchor="middle">group-wise</text><text class="s m" x="348" y="346" text-anchor="middle">1 per 32/64/128 inputs</text>
</svg>
<figcaption>Rows are output channels (weights) or tokens (activations); columns are input values. Finer scales track the numbers better but cost more scale storage.</figcaption>
</figure>

What goes in:
- The model's Hugging Face config, which may hold a `quantization_config` dict (or a `compression_config` for compressed-tensors).
- Optional user flags: `--quantization`, `--quantization-config`, `--kv-cache-dtype`, `--linear-backend`, `--moe-backend`.
- The quantized tensors from the safetensors files (`weight`, `weight_scale`, `qweight`, `scales`, `qzeros`, `k_scale`, and so on).

What comes out:
- Every `LinearBase`, `RoutedExperts` and `Attention` layer gets a `quant_method` object.
- After loading, the weights are in the exact memory layout the chosen kernel wants (transposed, padded, repacked, or shuffled).
- At run time, `layer.forward()` calls `quant_method.apply()`, which calls the kernel.

vLLM also supports **online quantization**. Here the checkpoint is BF16/FP16 and vLLM quantizes the weights while it loads them (`--quantization fp8_per_tensor` and similar shorthands).

## File map

### Python: `vllm/model_executor/layers/quantization/`

| Path | What it does |
|---|---|
| `__init__.py` | `QuantizationMethods` literal, `get_quantization_config()` name-to-class registry, `register_quantization_config()` for plugins. |
| `base_config.py` | `QuantizeMethodBase`, `QuantizationConfig`, and `resolve_quant_method()` (picks checkpoint or online method per layer). |
| `fp8.py` | `Fp8Config`, `Fp8LinearMethod`, `Fp8MoEMethod`, `Fp8KVCacheMethod`. Pre-quantized FP8 checkpoints (per-tensor or 128x128 block). |
| `auto_gptq.py` | `AutoGPTQConfig` handles `gptq`, `gptq_marlin`, `auto_gptq`. `AutoGPTQLinearMethod`, `AutoGPTQMoEMethod`. INT4/INT8 weight-only. |
| `auto_awq.py` | `AutoAWQConfig` handles `awq`, `awq_marlin`, `auto_awq`. Marlin path (`AutoAWQMarlinLinearMethod`) and Triton/CUDA fallback (`AutoAWQLinearMethod`). |
| `awq_triton.py` | Triton kernels `awq_dequantize_triton()` and `awq_gemm_triton()`. |
| `compressed_tensors/` | `CompressedTensorsConfig` (llm-compressor format). `schemes/` has one class per scheme (W8A8 FP8, W8A8 INT8, WNA16, W4A4 NVFP4, MXFP4, MXFP8, W4A8, ...). `compressed_tensors_moe/` has MoE methods. `transform/` has Hadamard-style transforms. |
| `modelopt.py` | NVIDIA ModelOpt configs: `ModelOptFp8Config`, `ModelOptNvFp4Config`, `ModelOptMxFp8Config`, `ModelOptInt8Config`, `ModelOptMixedPrecisionConfig`, plus `ModelOptLinearMethod` and MoE methods. |
| `modelopt_block_quant.py` | ModelOpt block codecs with BF16 activations, run through the b12x API. |
| `mxfp4.py` | `Mxfp4Config`, `GptOssMxfp4Config` (GPT-OSS), `Mxfp4MoEMethod`, `PackedMxfp4MoEMethod`. MXFP4 MoE weights. |
| `moe_wna16.py` | `MoeWNA16Config`/`MoeWNA16Method`: W4A16/W8A16 MoE fallback with the `moe_wna16` CUDA kernel. |
| `experts_int8.py` | `ExpertsInt8Config`: legacy online INT8 for MoE experts only. |
| `fbgemm_fp8.py` | `FBGEMMFp8Config` (deprecated; listed in `DEPRECATED_QUANTIZATION_METHODS`). |
| `w4afp8.py` | `W4AFP8Config(Fp8Config)`: INT4 routed experts with FP8 activations, FP8 block elsewhere. |
| `humming.py` | `HummingConfig`, `HummingLinearMethod`, `HummingMoEMethod`: integration of the external `humming-kernels` package (listed in `requirements/cuda.txt`). |
| `torchao.py` | `TorchAOConfig`, `TorchAOLinearMethod`: torchao-quantized checkpoints. |
| `inc/` | `INCConfig` (Intel Neural Compressor / AutoRound) and its `schemes/` (FP8, MXFP4, MXFP8, WNA16, W4A8). |
| `quark/` | `QuarkConfig` (AMD Quark): `QuarkLinearMethod`, `QuarkKVCacheMethod`, `quark_moe.py`, `schemes/`. |
| `turboquant/` | `TurboQuantConfig`: KV-cache quantization with Hadamard rotation plus Lloyd-Max scalar quantization. |
| `online/` | Online quantization: `OnlineQuantizationConfig` (`base.py`), FP8 (`fp8.py`), INT4, INT8, MXFP4, MXFP8, NVFP4, LUT-B, lm_head, requantization helpers. |
| `kv_cache.py` | `KVCacheScaleParameter` and `BaseKVCacheMethod`: load and post-process q/k/v/prob scales for attention. |
| `input_quant_fp8.py` | `QuantFP8` CustomOp: quantizes activations to FP8 (per-tensor, per-token, per-group). |
| `input_hadamard.py` | `InputHadamardLinearMethod`: rotates the layer input by a block Hadamard matrix before the wrapped method. |
| `dequant_linear.py` | `DequantLinearMethod`: FP8 checkpoint weight that runs in BF16. |
| `utils/` | Helpers. `quant_utils.py` (`GroupShape`, `ScaleDesc`, `QuantKey`, `is_layer_skipped`), `fp8_utils.py`, `w8a8_utils.py`, `marlin_utils*.py`, `machete_utils.py`, `gptq_utils.py`, `nvfp4_utils.py`, `mxfp4_utils.py`, `mxfp8_utils.py`, `flashinfer_*`, `humming/`, and `configs/` (tuned Triton block-FP8 GEMM configs per GPU and shape). |

Note: at commit ee7be14 there is **no** `bitsandbytes` or `gguf` quantization method in this folder and none in `QuantizationMethods`. There is also no separate `gptq.py`, `gptq_marlin.py`, `awq.py` or `awq_marlin.py`: those names map to `AutoGPTQConfig` and `AutoAWQConfig`.

### Python: kernel selection and wrappers

| Path | What it does |
|---|---|
| `vllm/model_executor/kernels/linear/__init__.py` | Kernel priority lists per platform (`_POSSIBLE_FP8_KERNELS`, `_POSSIBLE_FP8_BLOCK_KERNELS`, `_POSSIBLE_KERNELS`, `_POSSIBLE_NVFP4_KERNELS`, ...), `--linear-backend` map, and selectors `init_fp8_linear_kernel()`, `init_int8_linear_kernel()`, `choose_mp_linear_kernel()`, `init_nvfp4_linear_kernel()`, `init_mxfp4_linear_kernel()`, `init_mxfp8_linear_kernel()`. |
| `vllm/model_executor/kernels/linear/base.py` | `LinearKernel` (abstract: `is_supported`, `can_implement`, `process_weights_after_loading`, `apply_weights`), `MMLinearKernel`, `Params`, `FP8Params`. |
| `vllm/model_executor/kernels/linear/fp8/` | FP8 kernels: `cutlass.py`, `flashinfer.py`, `deep_gemm.py`, `marlin.py`, `pytorch.py` (`torch._scaled_mm`), `triton.py`, `aiter.py`, `rocm.py`, `b12x.py`, `humming.py`, `xpu.py`, `cpu.py`, `block_base.py`. |
| `vllm/model_executor/kernels/linear/mixed_precision/` | Weight-only and mixed-input kernels (`MPLinearKernel`): `marlin.py`, `machete.py`, `cutlass.py` (W4A8), `conch.py`, `triton_w4a16.py`, `humming.py`, ROCm RDNA and AITER kernels, CPU, XPU, zentorch. |
| `vllm/model_executor/kernels/linear/int8/`, `nvfp4/`, `mxfp4/`, `mxfp6/`, `mxfp8/` | One subfolder per format, one file per backend. |
| `vllm/model_executor/kernels/linear/cute_dsl/` | CuTe-DSL skinny GEMMs, low-latency BF16 GEMMs, `gemm_rs_ar.py` (GEMM fused with reduce-scatter/all-reduce). |
| `vllm/model_executor/kernels/linear/requantization_source.py` | Placeholder kernels for a checkpoint method that only feeds an online requantization. |
| `vllm/model_executor/kernels/attention/dsa/` | DeepSeek sparse attention indexer kernels (not quantization; listed for completeness). |
| `vllm/model_executor/kernels/mhc/` | Hyper-connection pre/post kernels for several backends (not quantization). |
| `vllm/kernels/` | Implementations for `vllm.ir` ops: `vllm_c.py` (RMSNorm, fused add RMSNorm, RoPE via `torch.ops._C`), `aiter_ops.py` (ROCm AITER), `oink_ops.py`, `triton/` (activation, `qkv_padded_fp8_quant.py`, ...), `helion/` (Helion kernels incl. `per_token_group_fp8_quant`, `dynamic_per_token_scaled_fp8_quant`). |
| `vllm/_custom_ops.py` | 3722-line file of Python wrappers around `torch.ops._C`, `torch.ops._C_cache_ops`, and others. Adds `register_fake` shapes for `torch.compile`. |
| `vllm/scalar_type.py` | `ScalarType` and `scalar_types` (`uint4b8`, `uint8b128`, `uint4`, `float4_e2m1f`, ...): the weight types passed to Marlin and Machete. |
| `vllm/model_executor/parameter.py` | Parameter classes that know how to shard on load: `ModelWeightParameter`, `PackedvLLMParameter`, `PerTensorScaleParameter`, `ChannelQuantScaleParameter`, `GroupQuantScaleParameter`, `BlockQuantScaleParameter`. |

### Python: quantized MoE path

| Path | What it does |
|---|---|
| `fused_moe/fused_moe_method_base.py` | `FusedMoEMethodBase(QuantizeMethodBase)`: `create_weights`, `get_fused_moe_quant_config`, `apply`, `apply_monolithic`. |
| `fused_moe/config.py` | `FusedMoEQuantConfig` (four `FusedMoEQuantDesc`: a1, a2, w1, w2). |
| `fused_moe/oracle/` | Backend choosers per format: `fp8.py`, `int8.py`, `int_wna16.py`, `mxfp4.py`, `mxfp8.py`, `nvfp4.py`, `w4a8.py`, `w4a8_int8.py`, `unquantized.py`, shared `base.py` (`MoEKernelOracle`, `make_moe_kernel`). |
| `fused_moe/experts/` | Experts classes per backend: `triton_moe.py`, `cutlass_moe.py`, `deep_gemm_moe.py`, `marlin_moe.py`, `trtllm_fp8_moe.py`, `flashinfer_cutlass_moe.py`, `rocm_aiter_moe.py`, emulation classes, and more. |

### C++/CUDA: `csrc/`

| Path | What it does |
|---|---|
| `csrc/torch_bindings.cpp` | Registers `_C` ops (`STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)`) and `_C_cache_ops`. Schemas for `cutlass_scaled_mm`, `marlin_gemm`, `gptq_marlin_repack`, `machete_mm`, `static_scaled_fp8_quant`, `reshape_and_cache_flash`, ... |
| `csrc/quantization/w8a8/cutlass/` | CUTLASS W8A8 scaled GEMM. `scaled_mm_entry.cu` dispatches by SM version. `scaled_mm_c2x*.cu` (SM75/80/89, CUTLASS 2.x). `c3x/` (SM90/100/120, CUTLASS 3.x incl. blockwise FP8 and INT8 azp). `moe/` grouped GEMM for MoE. |
| `csrc/quantization/w8a8/fp8/` | `common.cu`: static/dynamic/per-token FP8 quant kernels. `nvidia/quant_utils.cuh`, `amd/quant_utils.cuh`: `scaled_convert` used by the KV cache. |
| `csrc/quantization/w8a8/int8/` | `scaled_quant.cu`: INT8 activation quant. |
| `csrc/quantization/marlin/` | Marlin mixed-input GEMM (`marlin.cu`, `marlin_template.h`, `dequant.h`), `gptq_marlin_repack.cu`, `awq_marlin_repack.cu`, `generate_kernels.py`. |
| `csrc/quantization/machete/` | Machete: CUTLASS-based mixed-input GEMM for Hopper, plus prepack kernels. |
| `csrc/quantization/cutlass_w4a8/` | W4A8 (INT4 weight, FP8 activation) dense and grouped GEMM. |
| `csrc/quantization/fp4/` | NVFP4 quant and scaled-mm (SM100, SM120), NVFP4/MXFP4 MoE kernels and expert quant. |
| `csrc/quantization/awq/` | AWQ dequant and GEMM CUDA kernels. |
| `csrc/quantization/gptq/` | `shuffle.cu` (`gptq_shuffle`) only. |
| `csrc/quantization/fused_kernels/` | RMSNorm + dynamic per-token quant, SiLU-mul + block quant. |
| `csrc/quantization/hadamard/hadacore/` | Hadamard transform kernel. |
| `csrc/cutlass_extensions/` | vLLM additions to CUTLASS: custom epilogues (`epilogue/scaled_mm_epilogues_c2x.hpp`, `..._c3x.hpp`, broadcast-load epilogues), custom numeric types and conversions, collective builder. |
| `csrc/moe/` | MoE routing (topk softmax, grouped topk), `moe_align_sum_kernels.cu`, permute/unpermute, `moe_wna16.cu`, `marlin_moe_wna16/` (Marlin MoE), `lut_b_moe_sm107.cu`. |
| `csrc/rocm/` | ROCm skinny GEMMs (incl. INT4/INT8 variants), RDNA3 quantized GEMM and MoE kernels. |
| `csrc/cpu/` | CPU kernels incl. `fp8_quant.cpp`, `cpu_wna16.cpp`, `cpu_fused_moe_int8.cpp`, `dynamic_4bit_int_moe_cpu.cpp`. |
| `csrc/cache_kernels.cu` | KV cache writes. Uses `fp8::scaled_convert` to quantize K and V with `k_scale`/`v_scale`. |
| `csrc/core/scalar_type.hpp` | C++ side of `ScalarType`. |

## How it works, step by step

### 1. Detecting the checkpoint's quantization method

The entry point is `ModelConfig._verify_quantization()` in `vllm/config/model.py`.

1. It reads `quant_cfg = self.model_arch_config.quantization_config`. This is the checkpoint's `quantization_config` dict.
2. It reads `quant_cfg["quant_method"]`, for example `"fp8"`, `"gptq"`, `"awq"`, `"compressed-tensors"`, `"modelopt"`, `"mxfp4"`.
3. It loops over all known method names. It asks each class `override_quantization_method(quant_cfg, user_quant, hf_config)`.
   - Non-override methods come first. A fixed `overrides` list comes last, in order of preference: `auto_gptq`, `gptq`, `gptq_marlin`, `auto_awq`, `awq`, `awq_marlin`, `inc`, `moe_wna16`, `modelopt`, `modelopt_fp4`, ... `humming`.
   - Example: `AutoGPTQConfig.override_quantization_method()` returns `"auto_gptq"` when `quant_method == "gptq"` and the user asked for nothing or for `gptq`/`gptq_marlin`/`auto_gptq`/`marlin`.
   - Example: `ModelOptNvFp4Config.override_quantization_method()` returns `"modelopt_fp4"` when the ModelOpt `quant_algo` contains `NVFP4` or `FP4`.
4. The first non-`None` answer wins and sets `self.quantization`.
5. If the user gave `--quantization` and it does not match the checkpoint, it raises an error.
6. If the checkpoint is not quantized but the user gave `--quantization-config`, it becomes `"online"`.
7. Finally `current_platform.verify_quantization()` checks the platform's `supported_quantization` list. Deprecated methods (`fbgemm_fp8`) need `--allow-deprecated-quantization`.

Next, `VllmConfig.__post_init__()` calls `VllmConfig._get_quantization_config()` in `vllm/config/vllm.py`. It:
- calls `get_quant_config(model_config, load_config)` in `vllm/model_executor/model_loader/weight_utils.py`;
- checks `capability >= quant_config.get_min_capability()` (for example 75 for FP8, 60 for GPTQ) and raises if the GPU is too old;
- checks the model dtype is in `get_supported_act_dtypes()`;
- calls `quant_config.maybe_update_config()`.

`get_quant_config()` does the real build:
- It gets the class with `get_quantization_config(model_config.quantization)` (the registry dict in `quantization/__init__.py`).
- It looks for the dict in `hf_config.quantization_config`, then in `hf_config.text_config.quantization_config`, then in `hf_config.compression_config`.
- For compressed-tensors, it adds `total_num_heads` and `total_num_kv_heads` to the dict, for TP-aware attention-scale loading.
- It calls `quant_cls.from_config(dict)`.
- If no dict exists in `config.json`, it searches the model folder for the file names from `get_config_filenames()` (for example `quantize_config.json` for GPTQ, `hf_quant_config.json` for ModelOpt).
- If the user also gave `--quantization-config`, `maybe_compose_online_quantization()` attaches an `OnlineQuantizationConfig` to the checkpoint config as `online_quantization_config`.

### 2. The registry

`get_quantization_config(name)` in `quantization/__init__.py` imports all config classes lazily and returns from `method_to_config`. Main entries:

| Name(s) | Class |
|---|---|
| `fp8` | `Fp8Config` |
| `gptq`, `gptq_marlin`, `auto_gptq` | `AutoGPTQConfig` |
| `awq`, `awq_marlin`, `auto_awq` | `AutoAWQConfig` |
| `compressed-tensors` | `CompressedTensorsConfig` |
| `modelopt`, `modelopt_fp4`, `modelopt_mxfp8`, `modelopt_int8`, `modelopt_mixed`, `mxfp8` | ModelOpt configs |
| `mxfp4`, `gpt_oss_mxfp4` | `Mxfp4Config`, `GptOssMxfp4Config` |
| `w4afp8` | `W4AFP8Config` |
| `fbgemm_fp8` | `FBGEMMFp8Config` (deprecated) |
| `experts_int8`, `moe_wna16` | `ExpertsInt8Config`, `MoeWNA16Config` |
| `quark`, `inc`, `torchao`, `humming` | `QuarkConfig`, `INCConfig`, `TorchAOConfig`, `HummingConfig` |
| `deepseek_v4_fp8`, `inkling2` | Model-specific configs that live in `vllm/models/` |
| `online` and shorthands (`fp8_per_tensor`, `fp8_per_block`, `fp8_per_channel`, `int8_per_channel_weight_only`, `nvfp4_per_token`, `nvfp4_weight_only`, `lut_b_moe`, `mxfp4_hadamard32`) | `OnlineQuantizationConfig` |

`register_quantization_config("my_quant")` is a decorator. It lets an out-of-tree plugin add a new `QuantizationConfig` subclass. The custom entry is merged last into `method_to_config`.

The shorthand table `_ONLINE_SHORTHANDS` lives in `vllm/config/quantization.py`. Each shorthand maps to a `QuantizationConfigArgs` with `QuantSpec(weight=<QuantKey>)` for `linear` and/or `moe`.

### 3. How a method plugs into a layer

The three abstract hooks live in `QuantizeMethodBase` (`base_config.py`):
- `create_weights(layer, ...)`: register empty `nn.Parameter`s on the layer, with the checkpoint's shapes and dtypes.
- `process_weights_after_loading(layer)`: after all tensors are copied in, convert them to the kernel's layout.
- `apply(layer, x, bias)`: run the forward math.

`LinearMethodBase` (`vllm/model_executor/layers/linear.py`) fixes the `create_weights` signature: `input_size_per_partition`, `output_partition_sizes` (a list, for fused layers such as QKV or gate-up), `input_size`, `output_size`, `params_dtype`.

The call path for a linear layer:

1. `LinearBase.__init__()` stores `quant_config`. If it is `None`, the method is `UnquantizedLinearMethod()`. Else it calls `resolve_quant_method(quant_config, self, prefix)`.
2. `resolve_quant_method()` (`base_config.py`) calls `quant_config.get_quant_method(layer, prefix)`. If an online config is attached and targets this layer, it returns the online method instead. If the checkpoint is already quantized, the online method gets the checkpoint method as a **requantization source** (it dequantizes, then quantizes again).
3. Each subclass (`ReplicatedLinear`, `ColumnParallelLinear`, `QKVParallelLinear`, `RowParallelLinear`, ...) then calls `self.quant_method.create_weights(self, ..., weight_loader=self.weight_loader)`.
4. The model loader copies tensors from safetensors into the parameters. The parameter classes in `vllm/model_executor/parameter.py` know their `input_dim`, `output_dim`, `packed_dim`, and how to shard for tensor parallel (TP).
5. `process_weights_after_loading()` in `vllm/model_executor/model_loader/utils.py` walks all modules. For each `quant_method` it moves params to the GPU if needed (`device_loading_context`), then calls `quant_method.process_weights_after_loading(module)`. Then it calls `module.update_param_tp_status()` because new parameters may have been created.
6. At run time, `ReplicatedLinear.forward()` (and the others) calls `apply_flattened(partial(self.quant_method.apply, self, bias=bias), x)`. `apply_flattened` turns `[batch, seq, hidden]` into 2D first.

`get_quant_method()` also decides which layers are **skipped**. For example `Fp8Config.get_quant_method()` returns `UnquantizedLinearMethod()` when `is_layer_skipped(prefix, ignored_layers, fused_mapping=packed_modules_mapping)` is true. `packed_modules_mapping` lets a fused vLLM layer (`qkv_proj`) match checkpoint names (`q_proj`, `k_proj`, `v_proj`).

For `Attention` layers, `get_quant_method()` returns a `BaseKVCacheMethod` subclass (for example `Fp8KVCacheMethod`). For `RoutedExperts` it returns a `FusedMoEMethodBase` subclass.

### 4. FP8 linear: weights, repacking, kernel choice

The main path for one FP8 linear layer, from load to forward:

```mermaid
flowchart TD
    accTitle: 4. FP8 linear: weights, repacking, kernel choice
    accDescr: Flowchart: Fp8Config.get_quant_method() returns Fp8LinearMethod; Fp8LinearMethod.create_weights(); register weight fp8 N x K, weight_scale per shard, input_scale if static; ...
    A["Fp8Config.get_quant_method() returns Fp8LinearMethod"] --> B["Fp8LinearMethod.create_weights()"]
    B --> C["register weight fp8 N x K, weight_scale per shard, input_scale if static"]
    B --> D["init_fp8_linear_kernel() picks kernel by platform and capability"]
    C --> E["model loader copies safetensors into parameters"]
    E --> F["process_weights_after_loading()"]
    F --> G["requantize_with_max_scale() gives one scale"]
    G --> H["transpose weight to K x N"]
    H --> I["kernel.process_weights_after_loading() pads to 16"]
    I --> J["forward: Fp8LinearMethod.apply()"]
    J --> K["QuantFP8 quantizes x to fp8 plus x_scale"]
    K --> L["apply_scaled_mm()"]
    L --> M["ops.cutlass_scaled_mm or torch._scaled_mm"]
    M --> N["csrc scaled_mm_entry.cu picks sm90, sm100 or sm120 code"]
    N --> O["bf16 output = x_scale * w_scale * (x_q @ w_q)"]
```

**Config.** `Fp8Config.from_config()` reads `quant_method`, `activation_scheme` (`"static"` or `"dynamic"`), `ignored_layers` (or `modules_to_not_convert`), `weight_block_size` (for example `[128, 128]`), `store_dtype`, `scale_fmt`. If the checkpoint is not FP8-serialized, `__init__` raises and tells the user to use `--quantization fp8_per_tensor`.

**Quant keys.** `Fp8LinearMethod.__init__()` builds two `QuantKey`s (from `utils/quant_utils.py`):
- Per-tensor checkpoint: weight key `kFp8StaticTensorSym`.
  - Static activations: `kFp8StaticTensorSym` (one fixed `input_scale` from the checkpoint).
  - Dynamic activations with CUTLASS available (or XPU): `kFp8DynamicTokenSym` (one scale per token, computed at run time).
  - Otherwise: `kFp8DynamicTensorSym`.
- Block checkpoint: weight key with `GroupShape(128, 128)`, activation key with `GroupShape(1, 128)` (one scale per token per 128 input values).

**create_weights.** `Fp8LinearMethod.create_weights()`:
- registers `weight` with `create_fp8_weight_parameter()`: shape `[N_out_per_partition, K_in_per_partition]`, dtype `torch.float8_e4m3fn`, `input_dim=1`, `output_dim=0`;
- per-tensor: registers `weight_scale` as a `PerTensorScaleParameter` with one float32 scale **per logical shard** (`len(output_partition_sizes)`; QKV has 3);
- block: registers `weight_scale_inv` as a `BlockQuantScaleParameter` of shape `[ceil(N/128), ceil(K/128)]` (the name matches DeepSeek-V3 checkpoints);
- static activations: registers `input_scale`, filled with `float32.min` so "not loaded" is easy to see;
- calls `init_fp8_linear_kernel(...)` and stores the kernel as `self.fp8_linear`.

**process_weights_after_loading (per-tensor).**
1. `process_fp8_weight_tensor_strategy()` (`utils/fp8_utils.py`):
   - On ROCm MI300 (FNUZ FP8), `normalize_e4m3fn_to_e4m3fnuz()` converts the bits and doubles the scales.
   - `requantize_with_max_scale()` (`utils/w8a8_utils.py`) handles fused layers. A QKV layer has 3 shard scales, but the GEMM wants one. It takes `max_w_scale = weight_scale.max()`. For each shard it dequantizes with its own scale and quantizes again with `max_w_scale` via `ops.scaled_fp8_quant()`.
   - It pads if needed and returns the weight **transposed** to `[K, N]`.
2. For static activations, `input_scale = input_scale.max()`.
3. `replace_parameter()` swaps in the new tensors.
4. `self.fp8_linear.process_weights_after_loading(layer)` lets the kernel do its own work. `CutlassFp8LinearKernel` pads K and N to multiples of 16.

The transpose is a layout trick. The checkpoint row-major `[N, K]` tensor, viewed with `.t()`, is a column-major `[K, N]` matrix. CUTLASS wants B column-major.

<figure class="dg">
<svg viewBox="0 0 480 384" role="img" aria-label="A QKV FP8 weight has three shard scales s_q, s_k and s_v. requantize_with_max_scale takes the max scale, dequantizes each shard with its own scale and quantizes again with the max, so the GEMM gets one scale. Then the N by K row-major weight is viewed as K by N column-major with no copy."><title>A QKV FP8 weight has three shard scales s_q, s_k and s_v. requantize_with_max_scale takes the max scale, dequantizes each shard with its own scale and quantizes again with the max, so the GEMM gets one scale. Then the N by K row-major weight is viewed as K by N column-major with no copy.</title><desc>Three shard scales become one by requantizing with the largest; the transpose is only a new view of the same bytes.</desc>
<defs><marker id="vl08c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">requantize_with_max_scale (QKV)</text>
<text class="s m" x="20" y="42">per-tensor FP8: one scale per shard on disk</text>
<rect class="bxa" x="20" y="56" width="110" height="50"/><text x="75" y="86" text-anchor="middle">q</text>
<rect class="bxo" x="20" y="106" width="110" height="30"/><text x="75" y="126" text-anchor="middle">k</text>
<rect class="bx" x="20" y="136" width="110" height="30"/><text x="75" y="156" text-anchor="middle">v</text>
<text class="s mono" x="138" y="86">s_q</text><text class="s mono" x="138" y="126">s_k</text><text class="s mono" x="138" y="156">s_v</text>
<path class="ln" d="M170,111 H204" marker-end="url(#vl08c)"/>
<rect class="bxa" x="206" y="72" width="126" height="78" rx="5"/><text class="s" x="269" y="94" text-anchor="middle">per shard i:</text><text class="s mono" x="269" y="114" text-anchor="middle">w × s_i</text><text class="s mono" x="269" y="134" text-anchor="middle">÷ s_max</text>
<path class="ln" d="M332,111 H352" marker-end="url(#vl08c)"/>
<rect class="bxo" x="356" y="56" width="104" height="50"/><text x="408" y="86" text-anchor="middle">q</text>
<rect class="bxo" x="356" y="106" width="104" height="30"/><text x="408" y="126" text-anchor="middle">k</text>
<rect class="bxo" x="356" y="136" width="104" height="30"/><text x="408" y="156" text-anchor="middle">v</text>
<text class="s mono" x="240" y="188" text-anchor="middle">s_max = max(s_q, s_k, s_v)</text>
<text class="s ok" x="408" y="188" text-anchor="middle">one scale</text>
<line class="gr" x1="20" y1="204" x2="460" y2="204"/>
<rect class="bx" x="50" y="240" width="110" height="70"/>
<path class="gr" d="M50,254 H160 M50,268 H160 M50,282 H160 M50,296 H160"/>
<path class="ln" d="M168,275 H272" marker-end="url(#vl08c)"/><text class="s mono" x="220" y="267" text-anchor="middle">w.t()</text>
<rect class="bxa" x="280" y="222" width="70" height="106"/>
<path class="gr" d="M294,222 V328 M308,222 V328 M322,222 V328 M336,222 V328"/>
<text class="s mono" x="105" y="330" text-anchor="middle">[N, K] row-major</text>
<text class="s mono" x="315" y="346" text-anchor="middle">[K, N] col-major</text>
<text class="s" x="364" y="252">same bytes,</text><text class="s" x="364" y="268">no copy;</text><text class="s" x="364" y="284">CUTLASS wants</text><text class="s" x="364" y="300">B col-major</text>
<text class="s m" x="20" y="374">The CUTLASS kernel then pads K and N to multiples of 16.</text>
</svg>
<figcaption>Three shard scales become one by requantizing with the largest; the transpose is only a new view of the same bytes.</figcaption>
</figure>

**Kernel choice.** `init_fp8_linear_kernel()` in `vllm/model_executor/kernels/linear/__init__.py`:
1. Builds an `Fp8LinearLayerConfig(weight_quant_key, activation_quant_key, weight_shape, input_dtype, out_dtype)`.
2. If the activation scale is per-group (block FP8), it uses `_POSSIBLE_FP8_BLOCK_KERNELS`. Else `_POSSIBLE_FP8_KERNELS`.
3. `choose_scaled_mm_linear_kernel()` takes the list for `current_platform._enum` (CUDA, ROCM, CPU, XPU).
4. `_resolve_backend_kernels()` moves Humming before Marlin on SM90 (`prioritize_humming()`), then filters by `--linear-backend` if set.
5. It walks the list in order. For each kernel it checks `VLLM_DISABLED_KERNELS`, then `kernel.is_supported(compute_capability)`, then `kernel.can_implement(config)`, then the activation fallback check. The first kernel that passes wins.
6. If none passes, it raises with all the failure reasons.

The selection loop, drawn as a flow:

```mermaid
flowchart TD
    accTitle: 4. FP8 linear: weights, repacking, kernel choice
    accDescr: Flowchart: init_fp8_linear_kernel(config); activation scale per group?; _POSSIBLE_FP8_BLOCK_KERNELS; _POSSIBLE_FP8_KERNELS; take list for current_platform; prioritize_humming() ...
    S["init_fp8_linear_kernel(config)"] --> T{"activation scale per group?"}
    T -->|"yes"| U["_POSSIBLE_FP8_BLOCK_KERNELS"]
    T -->|"no"| V["_POSSIBLE_FP8_KERNELS"]
    U --> W["take list for current_platform"]
    V --> W
    W --> X["prioritize_humming() and --linear-backend filter"]
    X --> Y["next kernel in priority order"]
    Y --> Z{"in VLLM_DISABLED_KERNELS?"}
    Z -->|"yes"| Y
    Z -->|"no"| AA{"is_supported(capability)?"}
    AA -->|"no"| Y
    AA -->|"yes"| AB{"can_implement(config)?"}
    AB -->|"no"| Y
    AB -->|"yes"| AC{"activation fallback allowed?"}
    AC -->|"no"| Y
    AC -->|"yes"| AD["instantiate kernel, store as self.fp8_linear"]
    Y -->|"list empty"| AE["raise ValueError with all reasons"]
```

The CUDA order for non-block FP8 is:
`FlashInferFp8LinearKernel` → `CutlassFp8LinearKernel` → `B12xTensorFp8LinearKernel` → `PerTensorTorchFp8LinearKernel` → `ChannelWiseTorchFp8LinearKernel` → `MarlinFp8LinearKernel` → `HummingFp8LinearKernel`.

How the GPU decides:
- `FlashInferFp8LinearKernel.is_supported()` needs FlashInfer and compute capability ≥ 100 (Blackwell). Its `can_implement()` needs per-tensor activation **and** per-tensor weight scales. So on Blackwell, a static-activation per-tensor checkpoint uses FlashInfer.
- With dynamic activations, the activation key is per-token. FlashInfer cannot implement it, so `CutlassFp8LinearKernel` wins.
- `CutlassFp8LinearKernel.is_supported()` calls `cutlass_fp8_supported()` → `ops.cutlass_scaled_mm_supports_fp8(capability)`. In C++ (`scaled_mm_entry.cu`), this is true if a CUTLASS 3.x kernel was compiled for this SM (SM90/100/120), or on SM89 with CUDA ≥ 12.4.
- On older GPUs (Ampere SM80, Turing SM75) there is no FP8 tensor core. The torch kernels also fail (`current_platform.supports_fp8()`). Then `MarlinFp8LinearKernel` runs. It is weight-only: FP8 weights, FP16/BF16 activations. `Fp8LinearMethod` sets `self.use_marlin` in this case.

The block FP8 order on CUDA is:
`FlashInferFp8DeepGemmDynamicBlockLinearKernel` → `DeepGemmFp8BlockLinearKernel` → `FlashInferTrtllmFp8BlockLinearKernel` → `CutlassFp8BlockLinearKernel` → `B12xFp8BlockLinearKernel` → `MarlinFp8LinearKernel` → `HummingFp8LinearKernel` → `TritonFp8BlockLinearKernel` → `BlockWiseTorchFp8LinearKernel`.
DeepGEMM needs `is_deep_gemm_supported()` (Hopper or Blackwell) and BF16 output.

**apply.** `Fp8LinearMethod.apply()` calls `self.fp8_linear.apply_weights(layer, x, bias)`. In `Fp8LinearKernel.apply_weights()` (`kernels/linear/fp8/base.py`):
1. If `x` is already a `QuantizedActivation` (a fused upstream op quantized it), use its data and scale.
2. Else flatten `x` to 2D and call `self.quant_fp8(x_2d, input_scale, input_scale_ub)`. `QuantFP8` is a `CustomOp`. Its `forward_cuda()` calls `ops.scaled_fp8_quant()`, which calls `torch.ops._C.static_scaled_fp8_quant`, `dynamic_scaled_fp8_quant`, or `dynamic_per_token_scaled_fp8_quant` (in `csrc/quantization/w8a8/fp8/common.cu`).
3. Call `apply_scaled_mm(A=x_q, B=w, As=x_scale, Bs=w_scale, bias=...)`.
   - CUTLASS: `ops.cutlass_scaled_mm()` → `torch.ops._C.cutlass_scaled_mm`. It computes `(scale_a * A) @ (scale_b * B)` in one fused kernel. The scales are applied in the epilogue (the last stage of the GEMM).
   - Torch: `torch._scaled_mm(A, B, scale_a, scale_b, out_dtype, bias)`.

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="FP8 linear forward with dynamic per-token scales: x of shape M by K in bf16 goes through QuantFP8, giving x_q in fp8 and x_scale of shape M by 1. With the transposed fp8 weight K by N and its scale, cutlass_scaled_mm multiplies with FP32 accumulate and applies both scales in the epilogue, giving y of shape M by N in bf16."><title>FP8 linear forward with dynamic per-token scales: x of shape M by K in bf16 goes through QuantFP8, giving x_q in fp8 and x_scale of shape M by 1. With the transposed fp8 weight K by N and its scale, cutlass_scaled_mm multiplies with FP32 accumulate and applies both scales in the epilogue, giving y of shape M by N in bf16.</title><desc>Activations are quantized per token at run time; the GEMM runs on FP8 inputs and applies both scales in its last stage.</desc>
<defs><marker id="vl08a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl08b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">FP8 linear forward (dynamic per-token)</text>
<rect class="bx" x="40" y="38" width="180" height="32" rx="5"/><text class="s mono" x="130" y="59" text-anchor="middle">x [M, K] bf16</text>
<path class="ln" d="M130,70 V88" marker-end="url(#vl08a)"/>
<rect class="bxa" x="40" y="90" width="180" height="32" rx="5"/><text class="mono" x="130" y="111" text-anchor="middle">QuantFP8</text>
<text class="s m" x="232" y="104">x_scale = row amax / 448</text><text class="s m" x="232" y="120">(448 = FP8 E4M3 max)</text>
<path class="ln" d="M95,122 V154" marker-end="url(#vl08a)"/><path class="ln" d="M200,122 V136 H240 V154" marker-end="url(#vl08a)"/>
<text class="s m" x="390" y="148" text-anchor="middle">loaded, transposed</text>
<rect class="bxa" x="20" y="156" width="150" height="44" rx="5"/><text class="s mono" x="95" y="183" text-anchor="middle">x_q [M, K] fp8</text>
<rect class="bx" x="180" y="156" width="120" height="44" rx="5"/><text class="s mono" x="240" y="183" text-anchor="middle">x_scale [M, 1]</text>
<rect class="bxa" x="320" y="156" width="140" height="44" rx="5"/><text class="s mono" x="390" y="175" text-anchor="middle">w_q [K, N] fp8</text><text class="s mono" x="390" y="192" text-anchor="middle">w_scale: 1</text>
<path class="la" d="M95,200 V222" marker-end="url(#vl08b)"/><path class="ln" d="M240,200 V222" marker-end="url(#vl08a)"/><path class="la" d="M390,200 V222" marker-end="url(#vl08b)"/>
<rect class="bxa" x="20" y="224" width="440" height="66" rx="6"/>
<text class="mono" x="240" y="245" text-anchor="middle">cutlass_scaled_mm</text>
<text class="s" x="240" y="264" text-anchor="middle">acc = x_q @ w_q  (FP32 accumulate)</text>
<text class="s" x="240" y="281" text-anchor="middle">epilogue: y = acc × x_scale × w_scale</text>
<path class="lo" d="M240,290 V310" marker-end="url(#vl08a)"/>
<rect class="bxo" x="150" y="312" width="180" height="32" rx="5"/><text class="s mono" x="240" y="333" text-anchor="middle">y [M, N] bf16</text>
<text class="s m" x="20" y="364">torch._scaled_mm does the same math.</text>
</svg>
<figcaption>Activations are quantized per token at run time; the GEMM runs on FP8 inputs and applies both scales in its last stage.</figcaption>
</figure>

Inside C++, `cutlass_scaled_mm()` in `csrc/quantization/w8a8/cutlass/scaled_mm_entry.cu` picks the code path by `get_sm_version_num()`:
- ≥ 120 → `cutlass_scaled_mm_sm120`
- 100–119 → `cutlass_scaled_mm_sm100`
- 90–99 → `cutlass_scaled_mm_sm90`
- 89 → `cutlass_scaled_mm_sm89`
- ≥ 80 → `cutlass_scaled_mm_sm80` (INT8 only)
- ≥ 75 → `cutlass_scaled_mm_sm75` (INT8 only)

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="cutlass_scaled_mm picks its code path by SM version: sm75 and sm80 do INT8 only; sm89, sm90, sm100 and sm120 do FP8. For FP8 linears, GPUs below SM89 use the weight-only MarlinFp8 kernel, newer GPUs use the CUTLASS FP8 kernel, and on SM 100 and up a static per-tensor checkpoint uses FlashInfer first."><title>cutlass_scaled_mm picks its code path by SM version: sm75 and sm80 do INT8 only; sm89, sm90, sm100 and sm120 do FP8. For FP8 linears, GPUs below SM89 use the weight-only MarlinFp8 kernel, newer GPUs use the CUTLASS FP8 kernel, and on SM 100 and up a static per-tensor checkpoint uses FlashInfer first.</title><desc>No FP8 tensor cores before SM89, so older GPUs run FP8 weights through weight-only Marlin.</desc>
<text class="h" x="12" y="22">cutlass_scaled_mm: path by SM version</text>
<rect class="bx" x="12" y="40" width="76" height="44"/><text class="s mono" x="50" y="58" text-anchor="middle">sm75</text><text class="s m" x="50" y="76" text-anchor="middle">INT8 only</text>
<rect class="bx" x="88" y="40" width="76" height="44"/><text class="s mono" x="126" y="58" text-anchor="middle">sm80</text><text class="s m" x="126" y="76" text-anchor="middle">INT8 only</text>
<rect class="bxa" x="164" y="40" width="76" height="44"/><text class="s mono" x="202" y="58" text-anchor="middle">sm89</text><text class="s m" x="202" y="76" text-anchor="middle">FP8</text>
<rect class="bxa" x="240" y="40" width="76" height="44"/><text class="s mono" x="278" y="58" text-anchor="middle">sm90</text><text class="s m" x="278" y="76" text-anchor="middle">FP8</text>
<rect class="bxa" x="316" y="40" width="76" height="44"/><text class="s mono" x="354" y="58" text-anchor="middle">sm100</text><text class="s m" x="354" y="76" text-anchor="middle">FP8</text>
<rect class="bxa" x="392" y="40" width="76" height="44"/><text class="s mono" x="430" y="58" text-anchor="middle">sm120</text><text class="s m" x="430" y="76" text-anchor="middle">FP8</text>
<path class="ln" d="M12,100 H468"/>
<path class="ln" d="M12,94 V106 M88,94 V106 M164,94 V106 M240,94 V106 M316,94 V106 M392,94 V106"/>
<text class="s" x="12" y="122" text-anchor="middle">75</text><text class="s" x="88" y="122" text-anchor="middle">80</text><text class="s" x="164" y="122" text-anchor="middle">89</text><text class="s" x="240" y="122" text-anchor="middle">90</text><text class="s" x="316" y="122" text-anchor="middle">100</text><text class="s" x="392" y="122" text-anchor="middle">120</text>
<text class="s m" x="50" y="140" text-anchor="middle">Turing</text><text class="s m" x="126" y="140" text-anchor="middle">Ampere</text><text class="s m" x="278" y="140" text-anchor="middle">Hopper</text><text class="s m" x="354" y="140" text-anchor="middle">Blackwell</text>
<text class="s m" x="12" y="166">FP8 linear kernel used:</text>
<rect class="bxw" x="12" y="176" width="152" height="40" rx="4"/><text class="s mono" x="88" y="193" text-anchor="middle">MarlinFp8</text><text class="s" x="88" y="209" text-anchor="middle">weight-only</text>
<rect class="bxa" x="164" y="176" width="304" height="40" rx="4"/><text class="s mono" x="316" y="193" text-anchor="middle">CutlassFp8LinearKernel</text><text class="s" x="316" y="209" text-anchor="middle">SM89 needs CUDA ≥ 12.4</text>
<text class="s m" x="308" y="250" text-anchor="end">static per-tensor, SM ≥ 100:</text>
<rect class="bxo" x="316" y="226" width="152" height="40" rx="4"/><text class="s mono" x="392" y="243" text-anchor="middle">FlashInfer</text><text class="s" x="392" y="259" text-anchor="middle">tried first</text>
</svg>
<figcaption>No FP8 tensor cores before SM89, so older GPUs run FP8 weights through weight-only Marlin.</figcaption>
</figure>

In Python, `ops.cutlass_scaled_mm()` falls back to `triton_scaled_mm()` on ROCm, or when B's dims are not multiples of 16.

### 5. Weight-only INT4 (GPTQ / AWQ): storage and repacking

**Storage format.** `AutoGPTQLinearMethod.create_weights()` (`auto_gptq.py`) registers:
- `qweight`: `PackedvLLMParameter`, int32, shape `[K / pack_factor, N]`. With 4 bits, `pack_factor = 32 // 4 = 8`. Eight 4-bit values along K sit in one int32, lowest bits first.
- `scales`: `[K / group_size, N]` in FP16/BF16. One scale per group of `group_size` input rows per output column.
- `qzeros`: `[K / group_size, N / pack_factor]` int32 (packed zero points).
- If `group_size == -1`, there is one group (per-channel).

The weight type is a `ScalarType`. GPTQ symmetric 4-bit is `scalar_types.uint4b8`: an unsigned 4-bit value with bias 8. The real integer is `q - 8`. 8-bit is `uint8b128`. AWQ uses `uint4` with real zero points.

<figure class="dg">
<svg viewBox="0 0 480 390" role="img" aria-label="GPTQ packs eight 4-bit values along K into one int32, k0 in the lowest bits. So a K by N weight becomes qweight of shape K/8 by N, with scales K/G by N and packed zero points K/G by N/8. The real value is q minus 8, times the scale."><title>GPTQ packs eight 4-bit values along K into one int32, k0 in the lowest bits. So a K by N weight becomes qweight of shape K/8 by N, with scales K/G by N and packed zero points K/G by N/8. The real value is q minus 8, times the scale.</title><desc>Eight rows of K fold into one int32 row, so qweight has K/8 rows; scales and zero points cover groups of rows.</desc>
<defs><marker id="vl08d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">GPTQ 4-bit: 8 values in one int32</text>
<text class="s m" x="47" y="60" text-anchor="middle">0–3</text><rect class="bxa" x="20" y="68" width="55" height="34"/><text x="47" y="90" text-anchor="middle">k0</text>
<text class="s m" x="102" y="60" text-anchor="middle">4–7</text><rect class="bxa" x="75" y="68" width="55" height="34"/><text x="102" y="90" text-anchor="middle">k1</text>
<text class="s m" x="157" y="60" text-anchor="middle">8–11</text><rect class="bxa" x="130" y="68" width="55" height="34"/><text x="157" y="90" text-anchor="middle">k2</text>
<text class="s m" x="212" y="60" text-anchor="middle">12–15</text><rect class="bxa" x="185" y="68" width="55" height="34"/><text x="212" y="90" text-anchor="middle">k3</text>
<text class="s m" x="267" y="60" text-anchor="middle">16–19</text><rect class="bxa" x="240" y="68" width="55" height="34"/><text x="267" y="90" text-anchor="middle">k4</text>
<text class="s m" x="322" y="60" text-anchor="middle">20–23</text><rect class="bxa" x="295" y="68" width="55" height="34"/><text x="322" y="90" text-anchor="middle">k5</text>
<text class="s m" x="377" y="60" text-anchor="middle">24–27</text><rect class="bxa" x="350" y="68" width="55" height="34"/><text x="377" y="90" text-anchor="middle">k6</text>
<text class="s m" x="432" y="60" text-anchor="middle">28–31</text><rect class="bxa" x="405" y="68" width="55" height="34"/><text x="432" y="90" text-anchor="middle">k7</text>
<text class="s m" x="20" y="124">bit positions on top; the lowest bits hold k0</text>
<text class="s m" x="20" y="162">weight [K, N], K = 16 shown</text>
<rect class="bxa" x="40" y="172" width="80" height="10"/>
<rect class="bxa" x="40" y="182" width="80" height="10"/>
<rect class="bxa" x="40" y="192" width="80" height="10"/>
<rect class="bxa" x="40" y="202" width="80" height="10"/>
<rect class="bxa" x="40" y="212" width="80" height="10"/>
<rect class="bxa" x="40" y="222" width="80" height="10"/>
<rect class="bxa" x="40" y="232" width="80" height="10"/>
<rect class="bxa" x="40" y="242" width="80" height="10"/>
<rect class="bxo" x="40" y="252" width="80" height="10"/>
<rect class="bxo" x="40" y="262" width="80" height="10"/>
<rect class="bxo" x="40" y="272" width="80" height="10"/>
<rect class="bxo" x="40" y="282" width="80" height="10"/>
<rect class="bxo" x="40" y="292" width="80" height="10"/>
<rect class="bxo" x="40" y="302" width="80" height="10"/>
<rect class="bxo" x="40" y="312" width="80" height="10"/>
<rect class="bxo" x="40" y="322" width="80" height="10"/>
<text class="s m" x="32" y="216" text-anchor="end">0–7</text><text class="s m" x="32" y="296" text-anchor="end">8–15</text>
<path class="ln" d="M124,212 L196,236" marker-end="url(#vl08d)"/><path class="ln" d="M124,292 L196,264" marker-end="url(#vl08d)"/>
<text class="s mono" x="200" y="214">qweight [K/8, N]</text>
<rect class="bxa" x="200" y="226" width="80" height="24"/><rect class="bxo" x="200" y="250" width="80" height="24"/>
<text class="s m" x="240" y="292" text-anchor="middle">int32</text>
<text class="s mono" x="336" y="214">scales [K/G, N]</text><text class="s m" x="336" y="230">fp16, 1 per group</text>
<text class="s mono" x="336" y="262">qzeros [K/G, N/8]</text><text class="s m" x="336" y="278">int32, packed</text>
<text class="s m" x="336" y="304">G = group_size</text>
<text class="s mono" x="20" y="360">real = (q − 8) × scale   (uint4b8)</text>
<text class="s m" x="20" y="380">e.g. q = 11 gives (11 − 8) × s = 3s</text>
</svg>
<figcaption>Eight rows of K fold into one int32 row, so qweight has K/8 rows; scales and zero points cover groups of rows.</figcaption>
</figure>

**Kernel choice.** In `create_weights`, the method builds an `MPLinearLayerConfig(full_weight_shape, partition_weight_shape, weight_type, act_type, group_size, zero_points)` and calls `choose_mp_linear_kernel(config)`. The CUDA list `_POSSIBLE_KERNELS[CUDA]` is:
`CutlassW4A8LinearKernel` → `MacheteLinearKernel` → `MarlinLinearKernel` → `ConchLinearKernel` → `HummingLinearKernel` → `TritonW4A16LinearKernel`.

- `CutlassW4A8LinearKernel` needs SM90 and FP8 activations. It does not apply to FP16/BF16 GPTQ.
- `MacheteLinearKernel` needs exactly SM90 (Hopper), types `uint4b8`/`uint8b128` (or `uint4`/`uint8` with zero points), group size -1, 64 or 128.
- `MarlinLinearKernel` needs CUDA, capability ≥ 75, 16-bit activations, and group size in `MARLIN_SUPPORTED_GROUP_SIZES = [-1, 32, 64, 128]`.
- On SM90, `prioritize_humming()` moves Humming in front of Marlin.
- So: on an A100 (SM80), a GPTQ 4-bit layer runs Marlin. On an H100 (SM90), Machete is tried first.

`AutoGPTQLinearMethod.__init__()` also calls `verify_marlin_supported()`, unless `VLLM_BATCH_INVARIANT` is on.

**Repacking.** `AutoGPTQLinearMethod.process_weights_after_loading()` deletes unused zero points and calls `self.kernel.process_weights_after_loading(layer)`. For Marlin (`mixed_precision/marlin.py`):
- `qweight` → `marlin_pad_qweight()` then `ops.gptq_marlin_repack()` (`csrc/quantization/marlin/gptq_marlin_repack.cu`). This reorders the 4-bit values into Marlin's tile layout, so that one load gives a tensor-core fragment (exact tile shape not confirmed).
- `scales` → `marlin_pad_scales()` then `marlin_permute_scales()`.
- zero points (AWQ case) → `unpack_cols()`, pad, `marlin_zero_points()`.
- Marlin needs a `w_zp` tensor even when empty, so it registers `marlin_make_empty(device)`.
- `bias` → `marlin_permute_bias()`.

**apply.** `MarlinLinearKernel.apply_weights()` → `apply_gptq_marlin_linear()` (`utils/marlin_utils.py`) → `torch.ops.vllm.marlin_gemm` (registered by `direct_register_custom_op("marlin_gemm", ...)`) → `torch.ops._C.marlin_gemm`. The Marlin kernel loads 4-bit weights from global memory, dequantizes them **in registers**, and feeds FP16/BF16 tensor cores. It never writes a full-precision weight to memory. `should_use_atomic_add_reduce()` decides how split-K partial sums are combined.

**AWQ variants.** `AutoAWQConfig.get_quant_method()` uses `AutoAWQMarlinLinearMethod` when `check_marlin_supported()` passes and batch-invariant mode is off. Otherwise it uses `AutoAWQLinearMethod`. The latter's `apply()` is the plain path:
- if there are ≥ 256 tokens (or batch-invariant mode): `ops.awq_dequantize()` to a full FP16 weight, then `torch.matmul`;
- else: `ops.awq_gemm()` (fused dequant GEMM).
With `VLLM_USE_TRITON_AWQ`, both calls go to `awq_triton.py`.

**Batch-invariant GPTQ.** With `VLLM_BATCH_INVARIANT=1`, `AutoGPTQLinearMethod.apply()` calls `gptq_linear_batch_invariant()` (`vllm/model_executor/determinism/batch_invariant.py`). It runs `dequantize_gptq_weight()` and then a batch-invariant matmul. This is the clearest "dequant then matmul" code in the tree.

### 6. compressed-tensors, ModelOpt and the other formats

`CompressedTensorsConfig.get_quant_method()` (`compressed_tensors/compressed_tensors.py`):
- For `LinearBase`, it calls `self.get_scheme(layer, prefix)`. `_get_scheme_from_parts()` reads the weight/input/output `QuantizationArgs` and returns a scheme object, for example `CompressedTensorsW4A4Fp4`, `CompressedTensorsW4A4Mxfp4`, `CompressedTensorsW8A8Mxfp8`, `CompressedTensorsW4A8Fp8`, `CompressedTensorsWNA8O8Int`, `CompressedTensorsWNA8Int`, and the W8A8 FP8/INT8 and WNA16 schemes in `schemes/`.
- It stores the scheme on the layer (`layer.scheme = quant_scheme`) and returns `CompressedTensorsLinearMethod`. That method forwards `create_weights`, `process_weights_after_loading` and `apply` to `layer.scheme`.
- If a transform config exists, it wraps the method in `CompressedTensorsLinearTransformMethod`.
- For `Attention`/`MLAAttention` it returns `CompressedTensorsKVCacheMethod`. For `RoutedExperts` it calls `CompressedTensorsMoEMethod.get_moe_method()`.
- The schemes reuse the same kernel selectors (`init_fp8_linear_kernel`, `init_int8_linear_kernel`, `choose_mp_linear_kernel`, `init_nvfp4_linear_kernel`, ...). So kernel choice is shared across formats.

`ModelOptQuantConfigBase.get_quant_method()` (`modelopt.py`) handles excluded modules, then returns `build_linear_method(self, self.quant_method, prefix)` for linear layers and `self.FusedMoEMethodCls(...)` for experts. `ModelOptLinearMethod` is a generic method that holds a weight scheme and an activation scheme from a `QuantSpec` pair.

NVFP4 means 4-bit E2M1 values with one FP8 scale per 16 values plus a global FP32 scale (`kNvfp4Static` uses `GroupShape(1, 16)` and a `scale2`). MXFP4/MXFP8 use one E8M0 (power-of-two) scale per 32 values (`GroupShape(1, 32)`). Their linear kernels come from `init_nvfp4_linear_kernel()`, `init_mxfp4_linear_kernel()`, `init_mxfp8_linear_kernel()`. On CUDA, NVFP4 tries FlashInfer CuteDSL, FlashInfer CUTLASS, FlashInfer b12x, then `CutlassNvFp4LinearKernel`. The CUTLASS NVFP4 GEMM in `csrc/quantization/fp4/nvfp4_scaled_mm_entry.cu` needs SM100–119 or SM120–129. When no native kernel fits, `Emulation*` kernels dequantize and run in BF16.

<figure class="dg">
<svg viewBox="0 0 480 342" role="img" aria-label="NVFP4 stores 16 four-bit E2M1 values with one FP8 scale, plus one FP32 global scale per tensor, about 4.5 bits per value. MXFP4 stores 32 four-bit values with one E8M0 power-of-two scale, about 4.25 bits per value."><title>NVFP4 stores 16 four-bit E2M1 values with one FP8 scale, plus one FP32 global scale per tensor, about 4.5 bits per value. MXFP4 stores 32 four-bit values with one E8M0 power-of-two scale, about 4.25 bits per value.</title><desc>NVFP4 uses smaller blocks with an FP8 scale and a global FP32 scale; MXFP4 uses bigger blocks with a power-of-two scale.</desc>
<text class="h" x="20" y="22">4-bit floats with block scales</text>
<text class="h" x="20" y="50">NVFP4</text><text class="s m" x="90" y="50">E2M1 values, FP8 scale per 16</text>
<rect class="bxa" x="20" y="60" width="18" height="30"/>
<rect class="bxa" x="38" y="60" width="18" height="30"/>
<rect class="bxa" x="56" y="60" width="18" height="30"/>
<rect class="bxa" x="74" y="60" width="18" height="30"/>
<rect class="bxa" x="92" y="60" width="18" height="30"/>
<rect class="bxa" x="110" y="60" width="18" height="30"/>
<rect class="bxa" x="128" y="60" width="18" height="30"/>
<rect class="bxa" x="146" y="60" width="18" height="30"/>
<rect class="bxa" x="164" y="60" width="18" height="30"/>
<rect class="bxa" x="182" y="60" width="18" height="30"/>
<rect class="bxa" x="200" y="60" width="18" height="30"/>
<rect class="bxa" x="218" y="60" width="18" height="30"/>
<rect class="bxa" x="236" y="60" width="18" height="30"/>
<rect class="bxa" x="254" y="60" width="18" height="30"/>
<rect class="bxa" x="272" y="60" width="18" height="30"/>
<rect class="bxa" x="290" y="60" width="18" height="30"/>
<rect class="bxo" x="312" y="60" width="56" height="30"/><text class="s" x="340" y="80" text-anchor="middle">FP8</text>
<rect class="bx" x="380" y="60" width="80" height="30"/><text class="s" x="420" y="80" text-anchor="middle">s2: FP32</text>
<path class="ln" d="M22,96 V102 H306 V96"/><text class="s" x="164" y="118" text-anchor="middle">16 × 4-bit</text>
<text class="s" x="340" y="118" text-anchor="middle">8-bit</text><text class="s m" x="420" y="118" text-anchor="middle">1 per tensor</text>
<text class="s mono" x="20" y="144">value = e2m1 × s_block × s2</text>
<text class="s ok" x="20" y="162">≈ 4.5 bits per value</text>
<text class="h" x="20" y="198">MXFP4</text><text class="s m" x="90" y="198">E2M1 values, E8M0 scale per 32</text>
<rect class="bxa" x="20" y="208" width="9" height="30"/>
<rect class="bxa" x="29" y="208" width="9" height="30"/>
<rect class="bxa" x="38" y="208" width="9" height="30"/>
<rect class="bxa" x="47" y="208" width="9" height="30"/>
<rect class="bxa" x="56" y="208" width="9" height="30"/>
<rect class="bxa" x="65" y="208" width="9" height="30"/>
<rect class="bxa" x="74" y="208" width="9" height="30"/>
<rect class="bxa" x="83" y="208" width="9" height="30"/>
<rect class="bxa" x="92" y="208" width="9" height="30"/>
<rect class="bxa" x="101" y="208" width="9" height="30"/>
<rect class="bxa" x="110" y="208" width="9" height="30"/>
<rect class="bxa" x="119" y="208" width="9" height="30"/>
<rect class="bxa" x="128" y="208" width="9" height="30"/>
<rect class="bxa" x="137" y="208" width="9" height="30"/>
<rect class="bxa" x="146" y="208" width="9" height="30"/>
<rect class="bxa" x="155" y="208" width="9" height="30"/>
<rect class="bxa" x="164" y="208" width="9" height="30"/>
<rect class="bxa" x="173" y="208" width="9" height="30"/>
<rect class="bxa" x="182" y="208" width="9" height="30"/>
<rect class="bxa" x="191" y="208" width="9" height="30"/>
<rect class="bxa" x="200" y="208" width="9" height="30"/>
<rect class="bxa" x="209" y="208" width="9" height="30"/>
<rect class="bxa" x="218" y="208" width="9" height="30"/>
<rect class="bxa" x="227" y="208" width="9" height="30"/>
<rect class="bxa" x="236" y="208" width="9" height="30"/>
<rect class="bxa" x="245" y="208" width="9" height="30"/>
<rect class="bxa" x="254" y="208" width="9" height="30"/>
<rect class="bxa" x="263" y="208" width="9" height="30"/>
<rect class="bxa" x="272" y="208" width="9" height="30"/>
<rect class="bxa" x="281" y="208" width="9" height="30"/>
<rect class="bxa" x="290" y="208" width="9" height="30"/>
<rect class="bxa" x="299" y="208" width="9" height="30"/>
<rect class="bxo" x="312" y="208" width="56" height="30"/><text class="s" x="340" y="228" text-anchor="middle">E8M0</text>
<path class="ln" d="M22,244 V250 H306 V244"/><text class="s" x="164" y="266" text-anchor="middle">32 × 4-bit</text>
<text class="s" x="340" y="266" text-anchor="middle">8-bit</text>
<text class="s mono" x="20" y="292">value = e2m1 × 2^e</text>
<text class="s ok" x="20" y="310">≈ 4.25 bits per value</text>
<text class="s m mono" x="20" y="334">GroupShape(1, 16) vs GroupShape(1, 32)</text>
</svg>
<figcaption>NVFP4 uses smaller blocks with an FP8 scale and a global FP32 scale; MXFP4 uses bigger blocks with a power-of-two scale.</figcaption>
</figure>

### 7. KV-cache quantization

The KV cache dtype comes from `--kv-cache-dtype` (`CacheConfig.cache_dtype`). Values include `auto`, `fp8`, `fp8_e4m3`, `fp8_e5m2`, `nvfp4`, `int8_per_token_head`, `fp8_per_token_head`, TurboQuant variants and more (`CacheDType` in `vllm/config/cache.py`). In `Attention.__init__()` (`vllm/model_executor/layers/attention/attention.py`), if the dtype is `auto`, `quant_config.get_kv_cache_dtype(prefix)` may choose one from the checkpoint. `--kv-cache-dtype-skip-layers` can keep some layers unquantized.

Scale setup is in `_init_kv_cache_quant(layer, quant_config, prefix)`:
1. `set_default_quant_scales(layer, register_buffer=True)` registers buffers `_k_scale`, `_v_scale`, `_q_scale`, `_prob_scale`, all 1.0. It also sets host copies (`_k_scale_float`, `_k_scale_cpu`, ...). Some backends (FlashInfer, AITER) need host scales.
2. `resolve_quant_method()` gets the attention method, for example `Fp8KVCacheMethod`.
3. If it is a real method, it calls `quant_method.create_weights(layer)`. `BaseKVCacheMethod.create_weights()` adds `q_scale`, `k_scale`, `v_scale`, `prob_scale` as `KVCacheScaleParameter` with value -1.0. The value -1.0 means "not in checkpoint".
4. FP8 checkpoints with `fp8_e5m2` KV are rejected (the scales are for E4M3).

Checkpoint names vary. `QuantizationConfig.get_cache_scale_mapper()` rewrites names such as `.kv_scale`, `.self_attn.k_proj.k_scale`, `.k_proj.output_scale` (compressed-tensors, in `Fp8Config.get_cache_scale_mapper()`) into `.attn.k_scale`. `AutoWeightsLoader` applies this mapper automatically.

After loading, `BaseKVCacheMethod.process_weights_after_loading()` (`kv_cache.py`):
- Per-token-head dtypes: set scales to 1.0 and return. The kernel computes scales per (token, head) at cache-write time.
- Quantized KV, both scales > 0: use them. On FNUZ FP8 (MI300), multiply by 2.
- Both scales < 0 (not in checkpoint): use 1.0, and warn for E4M3.
- Only one loaded (old fused `kv_scale`): use the max for both.
- Only per-tensor scales are allowed. Else `ValueError`.
- If `q_scale` is missing, `_q_scale` becomes `k_scale` (it matters for FP8 attention backends).
- The final values go into `_k_scale`, `_v_scale`, `_q_scale`, `_prob_scale` and their host copies.

At run time:
- If the backend accepts a quantized query, `Attention.forward()` runs `self.query_quant` (a `QuantFP8`, static) with `_q_scale`.
- The backend writes K and V into the paged cache. `FlashAttentionImpl` in `vllm/v1/attention/backends/flash_attn.py` calls `reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping, self.kv_cache_dtype, layer._k_scale, layer._v_scale)`.
- In `csrc/cache_kernels.cu`, each element goes through `fp8::scaled_convert<cache_t, scalar_t, kv_dt>(src, scale)`. The comment in `csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh` states the rule: quantize as `HP / scale`, dequantize as `FP8 * scale`.

### 8. The quantized MoE path

`RoutedExperts` (`fused_moe/routed_experts.py`) calls `resolve_quant_method(quant_config, self, prefix)`. Then it calls `self.quant_method.create_weights(layer=self, ...)` and later `self.quant_method.apply(...)`.

`FusedMoEMethodBase` (`fused_moe/fused_moe_method_base.py`) has the MoE hooks:
- `create_weights(layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, ...)`
- `get_fused_moe_quant_config(layer)` → `FusedMoEQuantConfig`
- `apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)` for modular kernels
- `apply_monolithic(layer, x, router_logits, ...)` for kernels that do routing inside.

The FP8 example, `Fp8MoEMethod` in `fp8.py`:
1. `__init__()` builds weight and activation `QuantKey`s and calls `select_fp8_moe_backend(moe_config, weight_key, activation_key)` (`fused_moe/oracle/fp8.py`). It stores `self.fp8_backend` and `self.experts_cls`.
2. `create_weights()` registers `w13_weight` `[E, 2*I, H]` (gate and up fused) and `w2_weight` `[E, H, I]` in FP8. Per-tensor scales are `[E, 2]` for w13 and `[E]` for w2. Block scales are `[E, ceil(2I/128), ceil(H/128)]` and `[E, ceil(H/128), ceil(I/128)]`, named `*_weight_scale_inv`. Static activations add `w13_input_scale` and `w2_input_scale` `[E]`.
3. `process_weights_after_loading()`:
   - FNUZ conversion on MI300.
   - Static input scales: one max scale (`process_fp8_input_tensor_strategy_moe()`).
   - Per-tensor: w1 and w3 have separate scales on disk, so `process_fp8_weight_tensor_strategy_moe()` requantizes w13 to one scale per expert.
   - `_setup_kernel()` → `convert_to_fp8_moe_kernel_format()` shuffles weights into the chosen backend's layout, then `_init_moe_kernel()` builds the kernel with `make_fp8_moe_kernel()`.
4. `apply()` calls `self.moe_kernel.apply(x, w13_weight, w2_weight, topk_weights, topk_ids, ...)`.

`select_fp8_moe_backend()` works like the linear selector:
- Start from `_get_priority_backends()`: AITER, FLASHINFER_TRTLLM, FLASHINFER_CUTLASS, DEEPGEMM, VLLM_CUTLASS, TRITON, MARLIN, HUMMING, batched variants, XPU, CPU, HPC.
- Reorder by platform. Hopper block FP8 moves TRITON to the front for TP and FLASHINFER_CUTLASS for expert parallel (EP). Blackwell with DeepEP v2 moves FLASHINFER_TRTLLM to the front.
- Honour `--moe-backend` if not `auto`. Honour `VLLM_USE_DEEP_GEMM` / `VLLM_MOE_USE_DEEP_GEMM` and the ROCm AITER env vars.
- Try each backend with `oracle.try_backend(backend)`. The first experts class that supports the config wins.
- On CUDA/ROCm, if nothing fits, raise `NotImplementedError`.

Other formats have their own oracles in `fused_moe/oracle/` (`int_wna16.py` for GPTQ/AWQ MoE, `nvfp4.py`, `mxfp4.py`, `mxfp8.py`, `int8.py`, `w4a8.py`). GPTQ MoE uses `select_wna16_moe_backend()`. If Marlin MoE cannot take a layer, `AutoGPTQConfig.get_quant_method()` falls back to `MoeWNA16Config`, which uses the `moe_wna16` CUDA kernel in `csrc/moe/moe_wna16.cu`.

### 9. Online quantization

`OnlineQuantizationConfig` (`online/base.py`) quantizes a BF16/FP16 checkpoint during loading. `OnlineLinearBase` (`online/fp8.py`) sets `uses_meta_device = True`. Its `create_weights()` makes the `weight` parameter on the **meta** device, so no full-precision copy sits on the GPU. Weights are materialized and quantized layer by layer.

`Fp8PerTensorOnlineLinearMethod.process_weights_after_loading()`:
1. `weight = self.get_weight_for_quantization(layer)` (or the dequantized checkpoint weight if requantizing).
2. `amax = weight_amax(weight)`. With TP, `amax_for_tp_weight_quant()` makes the scale the same across ranks.
3. `weight_scale = _fp8_scale(amax)` (amax divided by the FP8 max value).
4. `qweight, _ = ops.scaled_fp8_quant(weight, scale=weight_scale)`.
5. Store `qweight.t()` and `weight_scale`. Then the same FP8 kernels run as for a pre-quantized checkpoint.

### 10. `vllm/_custom_ops.py` and `vllm/kernels/`

`vllm/_custom_ops.py` starts with `current_platform.import_kernels()`, which imports `vllm._C` (the compiled extension). Each function is a thin typed wrapper. Some add logic:
- `cutlass_scaled_mm()` reshapes to 2D, checks dtypes, and falls back to Triton on ROCm or misaligned shapes.
- `scaled_fp8_quant()` allocates the output and picks static, dynamic per-tensor, or dynamic per-token CUDA ops.
- `gptq_marlin_repack()`, `awq_marlin_repack()`, `marlin_gemm()`, `machete_mm()`, `scaled_fp4_quant()`, `cutlass_scaled_fp4_mm()`, `scaled_int8_quant()`, `reshape_and_cache_flash()`, `convert_fp8()`, `awq_dequantize()`, `awq_gemm()`, `gptq_shuffle()`.
- Many ops have a `@register_fake("_C::...")` function. It returns an empty tensor of the right shape, so `torch.compile` can trace the graph without running the kernel.

`vllm/kernels/` is different. It provides **implementations** for ops in `vllm.ir` (`vllm/ir/`). Each file registers an implementation with `@ir.ops.<op>.register_impl("<provider>", supports_args=..., supported=...)`. Examples: `vllm_c.py` registers `rms_norm`, `fused_add_rms_norm`, `rotary_embedding` backed by `torch.ops._C`; `aiter_ops.py` registers ROCm AITER versions; `triton/` and `helion/` hold Triton and Helion kernels (several are FP8 quant ops). This folder is mostly not about GEMMs.

## Key data structures

### `QuantizationConfig` (base_config.py)

| Member | Meaning |
|---|---|
| `get_name()` | Method name, e.g. `"fp8"`. |
| `get_supported_act_dtypes()` | Allowed model dtypes (checked in `VllmConfig._get_quantization_config()`). |
| `get_min_capability()` | Minimum GPU capability, e.g. 75 (FP8), 60 (GPTQ). |
| `get_config_filenames()` | Extra JSON file names to search, e.g. `quantize_config.json`. |
| `from_config(dict)` | Build from the checkpoint dict. |
| `override_quantization_method(...)` | Claim a checkpoint format during detection. |
| `get_quant_method(layer, prefix)` | Return the per-layer method or `None`. |
| `packed_modules_mapping` | Fused vLLM layer name → checkpoint shard names. Set by the model. |
| `online_quantization_config` | Optional `OnlineQuantizationConfig` stacked on top. |
| `get_cache_scale_mapper()` | Checkpoint KV-scale names → vLLM names. |
| `get_kv_cache_dtype(prefix)` | Checkpoint-chosen KV dtype per layer. |
| `apply_vllm_mapper(mapper)` | Rename ignore lists from HF names to vLLM names. |

### `QuantizeMethodBase` (base_config.py)

| Member | Meaning |
|---|---|
| `create_weights()` | Register parameters on the layer. |
| `process_weights_after_loading()` | Convert loaded tensors to kernel layout. |
| `apply()` | Forward math. |
| `embedding()` | Optional quantized embedding lookup. |
| `dequantize_weight()` | Optional. Return full-precision weight for online requantization. |
| `requires_device_loading` | Move params to GPU before post-processing (default True). |
| `uses_meta_device` | Weights created on meta device (online quant). |
| `supports_pre_processed_weights` | Can skip transforms when weights come already processed (weight-cache IPC loader). |

### `QuantKey`, `ScaleDesc`, `GroupShape` (utils/quant_utils.py)

| Class | Fields | Example |
|---|---|---|
| `GroupShape` | `row`, `col` (-1 = full extent) | `PER_TENSOR=(-1,-1)`, `PER_TOKEN=(1,-1)`, `PER_CHANNEL=(-1,1)`, block `(128,128)` |
| `ScaleDesc` | `dtype`, `static`, `group_shape` | `kStaticTensorScale = ScaleDesc(float32, True, PER_TENSOR)` |
| `QuantKey` | `dtype`, `scale`, `scale2`, `symmetric` | `kFp8StaticTensorSym`, `kFp8DynamicTokenSym`, `kFp8Static128BlockSym`, `kNvfp4Static`, `kMxfp4Static`, `kInt4Static` |

### Kernel configs

| Class | File | Fields |
|---|---|---|
| `Fp8LinearLayerConfig` | `kernels/linear/fp8/base.py` | `weight_quant_key`, `activation_quant_key`, `weight_shape`, `input_dtype`, `out_dtype`, `activation_scale_ue8m0` |
| `MPLinearLayerConfig` | `kernels/linear/mixed_precision/MPLinearKernel.py` | `full_weight_shape` (in, out), `partition_weight_shape`, `weight_type` (`ScalarType`), `act_type`, `group_size`, `zero_points`, `out_type` |
| `LinearKernel` | `kernels/linear/base.py` | `is_supported(cc)`, `can_implement(config)`, `process_weights_after_loading(layer)`, `apply_weights(layer, x, bias)`, `input_quant_key()` |
| `Fp8LinearKernel` | `kernels/linear/fp8/base.py` | `quant_fp8` (a `QuantFP8`), `layer_param_names`, abstract `apply_scaled_mm()` |

### Parameters on a quantized linear layer

| Method | Parameter | Shape | dtype |
|---|---|---|---|
| `Fp8LinearMethod` (tensor) | `weight` | `[N, K]` on disk, `[K, N]` view after processing | `float8_e4m3fn` |
| | `weight_scale` | `[num_shards]` then scalar | float32 |
| | `input_scale` (static) | `[num_shards]` then scalar | float32 |
| `Fp8LinearMethod` (block) | `weight_scale_inv` | `[ceil(N/128), ceil(K/128)]` | float32 (or e8m0) |
| `AutoGPTQLinearMethod` | `qweight` | `[K/8, N]` (4-bit) | int32 |
| | `scales` | `[K/group, N]` | fp16/bf16 |
| | `qzeros` | `[K/group, N/8]` | int32 |
| `BaseKVCacheMethod` | `k_scale`, `v_scale`, `q_scale`, `prob_scale` | scalar | float32 (-1.0 = missing) |

### `FusedMoEQuantConfig` (fused_moe/config.py)

| Field | Meaning |
|---|---|
| `_a1`, `_a2` | Quant descriptors for the input to GEMM1 and GEMM2 (activations). |
| `_w1`, `_w2` | Quant descriptors (scales, zero points, bias) for w13 and w2. |
| `is_scale_swizzled`, `is_scale_transposed` | Scale layout flags for some kernels. |

## Pseudocode

### A. Detection and layer binding (simplified)

```python
# simplified from ModelConfig._verify_quantization + get_quant_config
def detect_quant(hf_config, user_quant):
    cfg = hf_config.quantization_config            # dict or None
    if cfg is None:
        return user_quant                           # maybe online
    name = cfg["quant_method"]
    for m in non_override_methods + OVERRIDES:      # overrides checked last, in order
        o = get_quantization_config(m).override_quantization_method(cfg, user_quant, hf_config)
        if o is not None:
            name = o; break
    if user_quant and user_quant != name:
        raise ValueError("mismatch")
    return name

def build_quant_config(name, cfg):
    cls = get_quantization_config(name)             # registry dict
    qc = cls.from_config(cfg)
    if gpu_capability() < qc.get_min_capability():
        raise ValueError("GPU too old")
    return qc

# simplified from LinearBase.__init__ / ColumnParallelLinear.__init__
class LinearBase(nn.Module):
    def __init__(self, ..., quant_config, prefix):
        self.quant_method = (UnquantizedLinearMethod() if quant_config is None
                             else resolve_quant_method(quant_config, self, prefix))
        self.quant_method.create_weights(self, in_per_part, out_part_sizes,
                                         in_size, out_size, dtype,
                                         weight_loader=self.weight_loader)
    def forward(self, x):
        return self.quant_method.apply(self, x, bias=self.bias)
```

### B. FP8 linear with per-tensor scales (simplified)

```python
# simplified from Fp8LinearMethod + CutlassFp8LinearKernel + QuantFP8
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max   # 448.0

def create_weights(layer, K, out_sizes):          # out_sizes e.g. [q, k, v]
    N = sum(out_sizes)
    layer.weight = torch.empty(N, K, dtype=torch.float8_e4m3fn)
    layer.weight_scale = torch.empty(len(out_sizes))       # one per shard
    layer.input_scale = None                               # dynamic activations

def process_weights_after_loading(layer, out_sizes):
    w, s = layer.weight, layer.weight_scale
    s_max = s.max()
    start = 0
    for i, n in enumerate(out_sizes):              # requantize_with_max_scale
        w_hp = w[start:start+n].float() * s[i]
        w[start:start+n] = (w_hp / s_max).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        start += n
    layer.weight = w.t()                           # [K, N], column-major view
    layer.weight_scale = s_max                     # scalar

def apply(layer, x):                               # x: [M, K] bf16
    # dynamic per-token activation scale (kFp8DynamicTokenSym)
    x_scale = (x.abs().amax(dim=-1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
    x_q = (x / x_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    # one fused kernel: torch.ops._C.cutlass_scaled_mm or torch._scaled_mm
    acc = x_q.float() @ layer.weight.float()       # tensor cores, FP32 accumulate
    y = acc * x_scale * layer.weight_scale         # epilogue applies both scales
    return y.to(torch.bfloat16)
```

### C. Weight-only INT4 linear, dequant then matmul (simplified)

```python
# simplified from dequantize_gptq_weight + gptq_linear_batch_invariant
# qweight: [K // 8, N] int32, 8 x 4-bit values per int32, lowest bits first
# scales:  [K // G, N] fp16 ; GPTQ symmetric uint4b8 => real value = q - 8
def dequant_int4(qweight, scales, group_size, zero_bias=8, bits=4):
    pack = 32 // bits
    K = qweight.shape[0] * pack
    N = qweight.shape[1]
    shifts = torch.arange(pack, device=qweight.device) * bits          # [8]
    q = (qweight.unsqueeze(1) >> shifts.view(1, -1, 1)) & ((1 << bits) - 1)
    w = q.to(scales.dtype) - zero_bias                                   # [K/8, 8, N]
    G = K if group_size == -1 else group_size
    w = w.view(K // G, G, N) * scales.unsqueeze(1)                       # per group
    return w.view(K, N)

def int4_linear(x, qweight, scales, group_size, bias=None):              # x: [M, K]
    w = dequant_int4(qweight, scales, group_size)                        # [K, N]
    y = x @ w.to(x.dtype)
    return y if bias is None else y + bias
# Marlin does the same math, but dequantizes tiles in registers
# and never writes the full [K, N] weight to memory.
```

### D. Kernel selection (simplified)

```python
# simplified from choose_scaled_mm_linear_kernel / choose_mp_linear_kernel
def choose_kernel(config, possible_kernels):
    kernels = possible_kernels[current_platform._enum]   # priority order
    kernels = prioritize_humming(kernels)                # SM90: Humming before Marlin
    if linear_backend != "auto":
        kernels = [k for k in kernels if k in BACKEND_MAP[linear_backend]] or kernels
    cc = major * 10 + minor                              # e.g. 90 for H100
    reasons = []
    for k in kernels:
        if k.__name__ in VLLM_DISABLED_KERNELS: continue
        ok, why = k.is_supported(cc)                     # GPU capability, libs
        if not ok: reasons.append(why); continue
        ok, why = k.can_implement(config)                # shapes, scale layout
        if not ok: reasons.append(why); continue
        return k
    raise ValueError(reasons)
```

### E. FP8 KV cache write and read (simplified)

```python
# simplified from BaseKVCacheMethod + reshape_and_cache_flash + scaled_convert
def finalize_kv_scales(layer):
    k = layer.k_scale if layer.k_scale > 0 else 1.0     # -1.0 means "not loaded"
    v = layer.v_scale if layer.v_scale > 0 else 1.0
    layer._k_scale.fill_(k); layer._v_scale.fill_(v)

def write_cache(key, value, k_cache, v_cache, slot_mapping, k_scale, v_scale):
    for t, slot in enumerate(slot_mapping):
        k_cache[slot] = (key[t] / k_scale).to(torch.float8_e4m3fn)
        v_cache[slot] = (value[t] / v_scale).to(torch.float8_e4m3fn)

def read_cache(k_cache, slot, k_scale):
    return k_cache[slot].to(torch.bfloat16) * k_scale   # done inside attention kernel
```

### F. Fused MoE with FP8 per-tensor weights (simplified)

```python
# simplified from Fp8MoEMethod + modular kernel; one token, top-k experts
def fp8_moe(x, topk_ids, topk_w, w13, w13_s, w2, w2_s):
    out = torch.zeros_like(x)
    for e, gate_w in zip(topk_ids, topk_w):
        h = fp8_linear(x, w13[e], w13_s[e])          # [2I]  gate and up fused
        g, u = h.chunk(2)
        a = torch.nn.functional.silu(g) * u          # [I]
        out += gate_w * fp8_linear(a, w2[e], w2_s[e])
    return out
# real backends group tokens by expert (moe_align_block_size) and run
# one grouped GEMM per weight (Triton, CUTLASS, DeepGEMM, FlashInfer, Marlin).
```

## Knobs

| Knob | Where read | Effect |
|---|---|---|
| `--quantization` / `-q` | `ModelConfig.quantization`, `_verify_quantization()` | Force or confirm a method. Shorthands enable online quant. |
| `--quantization-config` | `ModelConfig.quantization_config`, `resolve_quantization_config()` in `vllm/config/quantization.py` | Per-layer-kind `QuantSpec` for online quant (`linear`, `moe`, `lm_head`, `targets`, `ignore`). |
| `--allow-deprecated-quantization` | `_verify_quantization()` | Allow `fbgemm_fp8`. |
| `--kv-cache-dtype` | `CacheConfig.cache_dtype`, `Attention.__init__()` | KV cache dtype (`fp8`, `fp8_e5m2`, `nvfp4`, ...). |
| `--kv-cache-dtype-skip-layers` | `CacheConfig.kv_cache_dtype_skip_layers`, `Attention.__init__()` | Keep listed layers (or `sliding_window`) at `auto`. |
| `--linear-backend` | `KernelConfig.linear_backend`, `_get_linear_backend()` | Filter linear kernels (`cutlass`, `marlin`, `machete`, `flashinfer_cutlass`, `deep_gemm`, `triton`, `torch`, ...). |
| `linear_backend_per_quant` | `KernelConfig.linear_backend_per_quant` | Per-scheme override (keys like `fp8_w8a8`, `fp8_block_w8a8`, `int8_w8a8`, `mixed_precision`). |
| `--moe-backend` | `KernelConfig.moe_backend`, `select_fp8_moe_backend()` | Force a MoE backend. |
| `VLLM_DISABLED_KERNELS` | `vllm/envs.py`, `_first_usable_kernel()`, `is_supported_and_can_implement_kernel()`, `choose_mp_linear_kernel()` | Comma list of kernel class names to skip. |
| `VLLM_BATCH_INVARIANT` | `Fp8LinearMethod.apply()`, `AutoGPTQLinearMethod`, `AutoAWQConfig`, kernel selectors | Deterministic paths (dequant + batch-invariant matmul, Triton). |
| `VLLM_STRICT_QUANT_SCHEME` | `check_activation_quant_fallback()` in `utils/quant_utils.py` (called from `_check_activation_fallback()`), and some MoE methods | Forbid kernels that silently drop activation quantization (else only a warning). |
| `VLLM_USE_DEEP_GEMM`, `VLLM_MOE_USE_DEEP_GEMM` | `select_fp8_moe_backend()`, `is_deep_gemm_supported()` | Enable or disable DeepGEMM. |
| `VLLM_FP8_MOE_REQUANT` | `Fp8Config.get_quant_method()` | `mxfp4`: on ROCm, requantize block-FP8 experts to MXFP4. |
| `VLLM_USE_TRITON_AWQ` | `ops.awq_dequantize()`, `ops.awq_gemm()` | Use Triton AWQ kernels. |
| `VLLM_MARLIN_USE_ATOMIC_ADD` | `should_use_atomic_add_reduce()` in `utils/marlin_utils.py` | Allow atomic-add split-K reduction in Marlin (only when N < 2048 and K >= 2048; not for BF16 below SM90). |
| `VLLM_ROCM_USE_AITER`, `VLLM_ROCM_USE_AITER_MOE` | `select_fp8_moe_backend()`, `QuantFP8` | ROCm AITER kernels. |

## How it connects

- **From configuration (section on config/engine args):** `ModelConfig._verify_quantization()` and `VllmConfig._get_quantization_config()` produce `vllm_config.quant_config`. Models read it as `vllm_config.quant_config` (for example in `vllm/model_executor/models/llama.py`) and pass it to every layer.
- **From the model layers (linear, attention, MoE sections):** `LinearBase`, `RoutedExperts`, `Attention`, `MLAAttention`, `VocabParallelEmbedding`/`ParallelLMHead` all call `resolve_quant_method()`. The method owns their parameters.
- **From the model loader:** the loader fills the parameters through `weight_loader` and the parameter classes, applies `get_cache_scale_mapper()` and `get_checkpoint_weight_mapper()` (in `AutoWeightsLoader`, `vllm/model_executor/models/utils.py`), and calls `process_weights_after_loading()` once per module.
- **To the attention backends (KV cache section):** `layer._k_scale`, `_v_scale`, `_q_scale`, and `kv_cache_dtype`. Backends pass them to `reshape_and_cache_flash` and to their attention kernels.
- **To the fused MoE system:** `FusedMoEMethodBase` subclasses build `FusedMoEQuantConfig` and a `FusedMoEKernel` (prepare/finalize plus experts). Expert-parallel all-to-all may carry FP8 activations and scales.
- **To torch.compile / fusion passes:** `QuantFP8` is a `CustomOp`, and kernels expose `input_quant_key()`. Compilation passes can fuse RMSNorm or SiLU-mul with FP8 quant (`csrc/quantization/fused_kernels/`), and hand a `QuantizedActivation` to the GEMM.
- **To C++/CUDA:** `vllm/_custom_ops.py` calls `torch.ops._C.*` ops that `csrc/torch_bindings.cpp` registers. Platform plugins can replace kernels by registering their own kernels or quant configs.

## Not confirmed

- The exact memory tile layout that `gptq_marlin_repack` produces was not traced in the CUDA source line by line (not confirmed).
- What the external `humming-kernels` package does internally was not read; only its integration points in vLLM were confirmed (not confirmed).
- The `Conch` kernel's backing library (`conch` is imported lazily in `mixed_precision/conch.py`) was not inspected (not confirmed).
- The description of `vllm/model_executor/kernels/mhc/` as "hyper-connection" kernels is inferred from function names (`mhc_pre`, `mhc_post`, `hc_head_fused_cpu`) (not confirmed).
- Machete being picked over Marlin on H100 for GPTQ assumes Machete's remaining `can_implement()` checks pass for the layer shape; only the capability, type and group-size checks were read (not confirmed for all shapes).
