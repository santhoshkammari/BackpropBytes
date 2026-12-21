# 12. Quantization: types, the quantizer and imatrix

> Scope: `tools/quantize/`, `tools/imatrix/`, `src/llama-quant.{cpp,h}`, `ggml/src/ggml-quants.{c,h}`, block layouts in `ggml/src/ggml-common.h`, `gguf-py/gguf/quants.py`. Source: llama.cpp commit 6a72ead.

## In one picture

Quantization turns a model of 16-bit weights into a smaller file of blocked integers. Each block of weights stores one or a few floating-point scales, plus packed integer codes. At run time the backend reads a block, decodes it, and computes a dot product against the activations. llama.cpp has three tools and one library behind this:

- `llama-quantize` (`tools/quantize/`) reads a GGUF file and writes a quantized GGUF file.
- `llama-imatrix` (`tools/imatrix/`) runs a calibration text through the model and measures which input channels matter. The result helps the quantizer keep precision where it matters.
- `ggml-quants.c` holds the block formats, the reference encoders and decoders, and the weighted encoders used with an importance matrix.
- `src/llama-quant.cpp` is the driver. It decides one target type per tensor, then quantizes tensor by tensor.

```mermaid
flowchart LR
    A["F16 or F32 GGUF model"] --> B["llama-quantize"]
    C["calibration text"] --> D["llama-imatrix"]
    D --> E["imatrix.gguf"]
    E --> B
    F["tensor type overrides"] --> B
    G["target bpw or size"] --> B
    B --> H["llama_model_quantize_impl"]
    H --> I["target type per tensor"]
    I --> J["ggml_quantize_chunk"]
    J --> K["row quantizers in ggml-quants.c"]
    K --> L["quantized GGUF"]
    L --> M["backend supports_op at load time"]
```

## What this part does

A quantized weight is a compromise. The model needs every weight to compute a matrix product, but a weight only needs enough precision to keep the output close to the original. Quantization exploits that: it groups weights into blocks, picks a scale for each block, and stores small integer codes.

The code defines two levels of grouping:

- **Legacy blocks** of 32 elements (or 64, 128) with one scale. Examples: `Q4_0`, `Q5_1`, `MXFP4`, `Q1_0`.
- **Super-blocks** of 256 elements, called `QK_K` (`ggml/src/ggml-common.h`, `#define QK_K 256`). A super-block holds several sub-blocks, each with its own small scale. The K-quants and the I-quants use this level.

The quantizer has two jobs:

1. **Choose a type per tensor.** A file type (`ftype`) gives a default type, for example `Q4_K_M`. The code then adjusts individual tensors, because some tensors are more sensitive than others.
2. **Encode each tensor.** It dequantizes the source tensor to F32, calls `ggml_quantize_chunk()`, and writes the blocks. If an importance matrix is given, it passes per-column weights into the encoder.

## File map

| Path | Size at this commit | Role |
|---|---|---|
| `tools/quantize/main.cpp` | 121 B | Entry point. Calls `llama_quantize()`. |
| `tools/quantize/quantize.cpp` | 45 KB, 1061 lines | CLI. Parses flags, loads the imatrix, fills `llama_model_quantize_params`, calls `llama_model_quantize()`. |
| `tools/quantize/README.md` | 17 KB | User guide: options, examples, measured bits/weight and speed. |
| `tools/quantize/tests.sh` | 1.6 KB | Smoke test: download a model, split it, requantize with `--keep-split`, load it. |
| `src/llama-quant.cpp` | 189 KB, 4084 lines | The quantizer driver. Tensor policy, mixture rules, target-bpw auction, main loop. |
| `src/llama-quant.h` | 13 B | Only `#pragma once`. |
| `ggml/src/ggml-quants.c` | 238 KB, 5875 lines | Block formats, reference encoders, decoders, imatrix-weighted encoders, lattice search. |
| `ggml/src/ggml-quants.h` | 10.5 KB | Prototypes for the above. |
| `ggml/src/ggml-common.h` | 136 KB, 1947 lines | `block_*` structs, `QK*` constants, codebook tables (`kvalues_iq4nl`, `kvalues_fp4`). |
| `ggml/src/ggml.c` | (whole file) | `type_traits[]` (block size, type size), `ggml_quantize_chunk()`, `ggml_quantize_init()`, `ggml_quantize_requires_imatrix()`. |
| `ggml/src/ggml-cpu/quants.c` and `ggml/src/ggml-cpu/arch/*/quants.c` | | Generic and per-architecture `vec_dot` kernels. |
| `tools/imatrix/imatrix.cpp` | 106 KB, 2679 lines | Collects importance, saves and loads imatrix GGUF files, prints statistics, runs the delta-KL probe. |
| `tools/imatrix/README.md` | 11 KB | Usage and the definition of every statistic. |
| `common/imatrix-loader.{h,cpp}` | | Shared GGUF imatrix reader and the `imatrix.*` key names. |
| `gguf-py/gguf/quants.py` | 73 KB, 1545 lines | Python mirror of the block formats, re-exported by the `gguf` package that the conversion scripts import. |
| `include/llama.h` | | `llama_model_quantize_params` (line 460). |

## How it works, step by step

### 1. A block is a scale plus small integers

The simplest format is `Q4_0`. Its block is defined in `ggml/src/ggml-common.h`:

```c
#define QK4_0 32
typedef struct {
    ggml_half d;           // delta
    uint8_t qs[QK4_0 / 2]; // nibbles / quants
} block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0 / 2, ...);
```

So one block is 32 weights in 18 bytes: one FP16 scale `d` and 16 bytes of 4-bit codes. That is `8 * 18 / 32 = 4.5` bits per weight.

`dequantize_row_q4_0()` in `ggml/src/ggml-quants.c` shows the decode:

```c
const float d = GGML_FP16_TO_FP32(x[i].d);
for (int j = 0; j < qk/2; ++j) {
    const int x0 = (x[i].qs[j] & 0x0F) - 8;
    const int x1 = (x[i].qs[j] >>   4) - 8;
    y[i*qk + j + 0   ] = x0*d;
    y[i*qk + j + qk/2] = x1*d;
}
```

The 4-bit code is unsigned, so the decoder subtracts 8 to get the range `[-8, 7]`. The low nibble holds element `j`, the high nibble holds element `j + 16`.

`Q4_1` adds a minimum: `x = q*d + m`. `Q5_0` and `Q5_1` add a fifth bit in `qh`. `Q8_0` stores one signed byte per weight with no offset.

The K-quants keep the same idea but with two levels. `QK_K` is 256, and the super-block stores a scale for each sub-block, quantized to 6 or 4 bits, plus one FP16 super-scale. `block_q4_K` for example:

```c
typedef struct {
    union { struct { ggml_half d; ggml_half dmin; } ; ggml_half2 dm; };
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qs[QK_K/2];           // 4-bit quants
} block_q4_K;
```

The 12 scale bytes hold 8 scales and 8 minimums of 6 bits each. `get_scale_min_k4()` unpacks them. Because the scales are themselves quantized, a K-quant is cheaper than storing 8 FP16 scales.

The I-quants use a different trick. Instead of an integer grid, they store an index into a small codebook of 8-value lattice points. `iq2xs_init_impl()` in `ggml-quants.c` builds these tables at start-up (for example `kgrid_2bit_256[256]`, a `uint16_t` list of packed points). Each point is 8 int8 values, read back as `const int8_t * pg = (const int8_t *)(kgrid_q2xs + j)`. A 16-bit index per 8 weights gives about 2 bits per weight. Sign and scale bits are packed around the index.

The ternary types store base-3 digits. `quantize_row_tq1_0_ref()` maps each weight to `-1, 0, 1` (stored as `0, 1, 2`), packs 5 trits in one byte (`3^5 = 243 < 256`), and multiplies by one scale per 256 weights.

This table lists every block format defined in `ggml-common.h`, with size from `GGML_QUANT_SIZES` (`gguf-py/gguf/constants.py`) and the struct comments:

| Type | Family | Block | Bytes | bpw | Main fields |
|---|---|---|---|---|---|
| `Q1_0` | binary | 128 | 18 | 1.125 | `d`, 1-bit `qs[16]` |
| `Q2_0` | small | 64 | 18 | 2.25 | `d`, 2-bit `qs[16]` |
| `Q4_0` | legacy | 32 | 18 | 4.5 | `d`, nibbles |
| `Q4_1` | legacy | 32 | 20 | 5.0 | `d`, `m`, nibbles |
| `Q5_0` | legacy | 32 | 22 | 5.5 | `d`, `qh[4]`, nibbles |
| `Q5_1` | legacy | 32 | 24 | 6.0 | `d`, `m`, `qh[4]`, nibbles |
| `Q8_0` | legacy | 32 | 34 | 8.5 | `d`, `int8 qs[32]` |
| `Q8_1` | activation | 32 | 36 | 9.0 | `d`, `s`, `int8 qs[32]` |
| `MXFP4` | float4 | 32 | 17 | 4.25 | E8M0 `e`, E2M1 nibbles |
| `NVFP4` | float4 | 64 | 36 | 4.5 | 4 UE4M3 scales, E2M1 nibbles |
| `F8_E4M3` | float8 | 1 | 1 | 8 | one FP8 value |
| `Q2_K` | K | 256 | 84 | 2.625 | `d`, `dmin`, 16 4-bit scales and mins, 2-bit quants |
| `Q3_K` | K | 256 | 110 | 3.4375 | `d`, 16 6-bit scales in 12 B, `hmask`, 2-bit low bits |
| `Q4_K` | K | 256 | 144 | 4.5 | `d`, `dmin`, 12 B scales, 4-bit quants |
| `Q5_K` | K | 256 | 176 | 5.5 | `d`, `dmin`, 12 B scales, `qh`, 4-bit quants |
| `Q6_K` | K | 256 | 210 | 6.5625 | `d`, 16 int8 scales, 4-bit low, 2-bit high |
| `Q8_K` | dot only | 256 | 292 | 9.125 | `float d`, `int8 qs[256]`, `int16 bsums[16]` |
| `IQ1_S` | I | 256 | 50 | 1.5625 | `d`, grid `qs`, high bits `qh` |
| `IQ1_M` | I | 256 | 56 | 1.75 | grid low and high, 3-bit scales |
| `IQ2_XXS` | I | 256 | 66 | 2.0625 | `d`, 16-bit grid indices |
| `IQ2_XS` | I | 256 | 74 | 2.3125 | `d`, grid indices, 4-bit scales |
| `IQ2_S` | I | 256 | 82 | 2.5625 | `d`, grid, `qh`, scales |
| `IQ3_XXS` | I | 256 | 98 | 3.0625 | `d`, grid indices |
| `IQ3_S` | I | 256 | 110 | 3.4375 | `d`, grid, `qh`, signs, scales |
| `IQ4_NL` | I, non-linear | 32 | 18 | 4.5 | `d`, nibbles into `kvalues_iq4nl` |
| `IQ4_XS` | I, non-linear | 256 | 136 | 4.25 | `d`, `scales_h`, `scales_l`, nibbles |
| `TQ1_0` | ternary | 256 | 54 | 1.6875 | `d`, 5 trits per byte, 4-per-byte tail |
| `TQ2_0` | ternary | 256 | 66 | 2.0625 | `d`, 2-bit trits |
| `PTQ1_0` | ternary | 128 | 28 | 1.75 | same trits as `TQ1_0`, scale per 128 |

Every `block_*` has a `static_assert` on its size, so the compiler checks the layout against the formula.

### 2. Dequantization and the dot product

Dequantization is only used for inspection and for the quantizer input. Inference does not materialize the weights. Instead it fuses decode and multiply in one kernel, called `vec_dot`.

For a super-block, `dequantize_row_q4_K()` loops over 64 weights at a time:

```c
for (int j = 0; j < QK_K; j += 64) {
    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
    const float d1 = d * sc; const float m1 = min * m;
    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
    const float d2 = d * sc; const float m2 = min * m;
    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l]  >> 4) - m2;
    q += 32; is += 2;
}
```

So a `Q4_K` value is `d * sub_scale * q - dmin * sub_min`. The `-` is not a typo: `q4_K` stores a negative minimum.

The dot product never needs that expansion. `ggml_vec_dot_q4_0_q8_0_generic()` in `ggml/src/ggml-cpu/quants.c` keeps integer sums and applies the two scales once:

```c
for (int j = 0; j < qk/2; ++j) {
    const int v0 = (x[ib].qs[j] & 0x0F) - 8;
    const int v1 = (x[ib].qs[j] >>   4) - 8;
    sumi0 += (v0 * y[ib].qs[j]);
    sumi1 += (v1 * y[ib].qs[j + qk/2]);
}
int sumi = sumi0 + sumi1;
sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
```

The activation side `y` is `Q8_0`: one scale plus 32 int8 values. The product of the two block scales is applied to the integer dot product at the end.

`Q4_K` needs one extra term because of the minimum. `ggml_vec_dot_q4_K_q8_K_generic()` unpacks the 6-bit scales and mins, accumulates `scale * q8[l] * q4[l]` in `aux32`, then does:

```c
const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
sumf -= dmin * sumi;
```

`sumi` is `sum(y[i].bsums[j] * mins[j/2])`. The `bsums` field of `block_q8_K` holds the sum of each 16 activation values. That lets the kernel subtract the minimum without decoding the weights again.

The activation type is fixed per weight type. In `ggml/src/ggml-cpu/ggml-cpu.c`, `type_traits_cpu[]` gives `.vec_dot_type`: `Q8_0` for `Q4_0` and `Q5_*`, `Q8_1` for `Q4_1` and `Q5_1`, and `Q8_K` for the K-quants and I-quants. `ggml_backend_cpu_device_supports_op()` checks that the second operand is F32, BF16, or that exact type.

The per-architecture files (`ggml-cpu/arch/x86/quants.c`, `arch/arm/quants.c`, and so on) provide vectorized versions of the same functions, with names like `ggml_vec_dot_q4_0_q8_0`.

### 3. The quantizer walks the model

The CLI is thin. `tools/quantize/main.cpp` calls `llama_quantize()` in `tools/quantize/quantize.cpp`. That function parses options into `llama_model_quantize_params` (`include/llama.h` line 460) and calls `llama_model_quantize(fname_inp, fname_out, &params)`. `llama_model_quantize()` wraps `llama_model_quantize_impl()` in a try/catch and returns 1 on error.

`llama_model_quantize_impl()` in `src/llama-quant.cpp` does the work:

1. Load the input model with `llama_model_loader` and create a `llama_model`. It reads the hyperparameters and stats, and builds a `quantize_state_impl qs`.
2. Load the imatrix, activations and statistics arrays into maps (see section 4).
3. Copy the GGUF metadata to the output context, set `general.quantization_version = GGML_QNT_VERSION` and `general.file_type = ftype`, and drop split metadata.
4. Build the tensor list. `remap_layer()` applies `--prune-layers` and renumbers the remaining blocks. It also finds layers that share an earlier KV cache (`tensor_name_match_unused_kv`).
5. **Preliminary pass.** For each tensor, compute `allows_quantization` and `target_type`, and check the imatrix requirement.
6. **Main pass.** For each tensor, dequantize, quantize, write, pad to `GGUF_DEFAULT_ALIGNMENT`, and update the GGUF tensor metadata.

The first gate is `tensor_allows_quantization()`. It rejects:

- 1-D tensors (`ggml_n_dims(tensor) < 2`), so norms and biases stay as they are.
- Names that do not end in `weight`.
- `_norm.weight`, `ffn_gate_inp.weight`, routing tables, and many architecture-specific small tensors (conv kernels, gates, indexer projections).
- `output.weight` unless `--leave-output-tensor` was not given (`params->quantize_output_tensor`).
- With `--only-copy` (the `COPY` ftype), everything.

The default type comes from `llama_ftype_get_default_type(ftype)`, a switch over the file types. For example `Q4_K_M` and `Q4_K_S` both return `GGML_TYPE_Q4_K`, `Q6_K` returns `GGML_TYPE_Q6_K`, and `MXFP4_MOE` returns `GGML_TYPE_MXFP4`.

Then `llama_tensor_get_type()` makes the per-tensor decision, in this order:

```cpp
// simplified from llama_tensor_get_type() in src/llama-quant.cpp
if (target_bpw != -1 || target_size != -1) return tensor->type;  // decided later
if (!tensor_allows_quantization(params, arch, tensor)) return tensor->type;
if (token_embedding_type set && category == TOKEN_EMBD) return token_embedding_type;
if (output_tensor_type set && category == OUTPUT) return output_tensor_type;

ggml_type new_type = default_type;
if (ggml_is_quantized(default_type)) {
    ggml_type manual = tensor_type_override_for(qs, tensor->name); // --tensor-type regex
    if (manual != GGML_TYPE_COUNT) new_type = manual;
    if (manual == GGML_TYPE_COUNT && !params->pure)
        new_type = llama_tensor_get_type_impl(qs, new_type, tensor, ftype, category);
    new_type = tensor_type_fallback(qs, tensor, new_type); // shape check
}
return new_type;
```

```mermaid
flowchart TD
    A["tensor"] --> B{"target bpw or size?"}
    B -->|"yes"| C["keep type, decide later in auction"]
    B -->|"no"| D{"allows quantization?"}
    D -->|"no"| E["keep source type"]
    D -->|"yes"| F{"token embd or output pin?"}
    F -->|"yes"| G["pinned type"]
    F -->|"no"| H["ftype default type"]
    H --> I{"tensor-type regex?"}
    I -->|"match"| J["regex type"]
    I -->|"no match"| K{"pure?"}
    K -->|"yes"| L["default type"]
    K -->|"no"| M["mixture rules: attn_v, ffn_down, output, special cases"]
    M --> N{"block size divides row?"}
    L --> N
    J --> N
    G --> N
    N -->|"yes"| O["use type"]
    N -->|"no"| P["fallback type, count it"]
```

`llama_tensor_get_type_impl()` is the policy. It first assigns a broad `tensor_category` with `tensor_get_category()`: `TOKEN_EMBD`, `ATTENTION_Q/K/V/QKV/KV_B/OUTPUT/GATE`, `FFN_UP/GATE/DOWN/LATENT`, `OUTPUT`, `OTHER`. Then it applies rules based on the ftype and the tensor:

- **Attention V and similar tensors** get more bits, because they are more sensitive (`category_is_attn_v()`). For `Q2_K` it picks `Q4_K` when GQA heads ≥ 4, else `Q3_K`. For `Q4_K_M`/`Q5_K_M` it picks `Q6_K` on the layers selected by `use_more_bits()`.
- **`use_more_bits(i_layer, n_layers)`** returns true for the first 1/8 of layers, the last 1/8, and every third layer in between: `i_layer < n/8 || i_layer >= 7*n/8 || (i_layer - n/8) % 3 == 2`.
- **FFN down** gets similar treatment. For `Q2_K` it goes up to `Q3_K`, and for `Q4_K_M` to `Q6_K` on the `use_more_bits()` layers. There is an explicit safeguard for `Q4_0`/`Q5_0` with an imatrix: the first 1/8 of `ffn_down` tensors go to `Q4_1`/`Q5_1`.
- **The output tensor** is raised to `Q6_K` by default (`Q5_K` or `Q8_0` in some cases). For tied embeddings, `token_embd.weight` follows the output type.
- **Special cases.** For a 70B model (`LLM_TYPE_70B`), `attn_v` is 8x smaller than `attn_q` because 8 heads share it, so `Q3_K`/`Q4_K` is raised to `Q5_K`. For 8-expert MoE models, `attn_v` and `attn_k` go to `Q8_0` (`// bumping this to Q8_0 trades just ~128MB`).
- **Very low-bit ftypes** (`IQ2_*`, `IQ1_*`) override `attn_v`, `ffn_down`, `attn_output` and `attn_k` with higher types, and require an imatrix.

The result is a mixture. `Q4_K_M` is not all `Q4_K`: most tensors are `Q4_K`, some `ffn_down` and `attn_v` are `Q6_K`, and the output is `Q6_K`. That is why the `_S`/`_M`/`_L` variants differ in size and perplexity.

Finally, `tensor_type_fallback()` checks shape. A type with block size 256 needs `ne[0] % 256 == 0`. If not, `fallback_type_for()` picks a smaller type (for example `Q4_K` → `Q5_0`, `Q6_K` → `Q8_0`, `IQ4_XS` → `IQ4_NL`), and F16 if nothing fits. Each fallback prints a warning and increments `qs.n_fallback`.

The main loop then encodes each tensor. `llama_tensor_quantize_impl()` splits the tensor into slabs of rows (bounded by `max_buf_size`, default 8 GiB via `LLAMA_QUANT_MAX_BUF_SIZE`), calls `ggml_quantize_chunk()` per slab, and validates the result with `ggml_validate_row_data()`. A failed validation throws.

### 4. The imatrix

The importance matrix answers one question: for each input channel of each weight matrix, how large are the activations that reach it? A large average activation means that a quantization error in that column hurts more.

`tools/imatrix/imatrix.cpp` collects it during normal evaluation. `main()` sets `params.cb_eval = ik_collect_imatrix`, and that forwards to the global `IMatrixCollector g_collector`. The callback protocol has two calls per tensor: first `ask = true` to decide interest, then `ask = false` to collect.

```mermaid
flowchart LR
    A["calibration text"] --> B["llama_decode"]
    B --> C["cb_eval: ik_collect_imatrix"]
    C --> D["IMatrixCollector::collect_imatrix"]
    D --> E{"ask?"}
    E -->|"yes"| F{"MUL_MAT or MUL_MAT_ID and blk.* ?"}
    F -->|"yes"| G["return true"]
    F -->|"no"| H["return false"]
    E -->|"no"| I["add x*x, x and count per channel"]
    I --> J{"output-frequency reached?"}
    J -->|"yes"| K["save_imatrix to GGUF"]
    J -->|"no"| L["next tensor"]
```

`IMatrixCollector::collect_imatrix()` accepts:

- `GGML_OP_MUL_MAT` when the second operand is F32 and has at least 16 rows, and the weight name starts with `blk.` (or is `output.weight`/`token_embd.weight` with `--process-output`).
- `GGML_OP_MUL_MAT_ID`, the MoE path, where each expert is collected separately by following the `ids` tensor.

For each tensor it keeps a `Stats` record:

```cpp
struct Stats {
    std::vector<float>   activations; // sum of x
    std::vector<float>   values;      // sum of x*x
    std::vector<int64_t> counts;      // rows seen, one per matrix or expert
};
```

For every row of the activation matrix it adds `x[j]*x[j]` to `values[mat_id*ne0 + j]`, adds `x[j]` to `activations`, and increments `counts`. A weight matrix that is used as `[ne0, ne1]` thus gets one importance value per column `ne0`, which is exactly `tensor->ne[0]`.

Saving happens in `save_imatrix()` every `--output-frequency` chunks. The output is a GGUF file with one tensor per entry:

| GGUF object | Content |
|---|---|
| `<name>.in_sum2` | F32, the sum of squared activations, shape `[ne0, n_mat]` |
| `<name>.counts` | F32, rows seen per matrix or expert |
| `<name>.in_sum` | F32, the sum of activations (optional, newer files) |
| `<name>.stats` | F32[12], the per-tensor statistics in `stats_schema` order |

The file also stores `imatrix.datasets`, `imatrix.chunk_count`, `imatrix.chunk_size`, `imatrix.stats_schema`, and, after `--dkl-probe`, the `imatrix.probe.*` arrays (`common/imatrix-loader.h`). The schema written by `save_imatrix()` is `sum_sq, mean, elements, std_deviation, skewness, kurtosis, gain, h_norm, l2_dist, cossim, pearson, covariance`.

On the quantizer side, `load_imatrix()` in `tools/quantize/quantize.cpp` divides each sum by its count: `values[j*ne0+i] = sums[j*ne0+i] / count`. So the imatrix that reaches the encoders holds **average squared activation per input channel**. Legacy `.dat` files have one count for the whole tensor.

`--include-weights` and `--exclude-weights` filter the maps by substring before they are passed to `llama_model_quantize()`. The two cannot be mixed; `quantize.cpp` rejects that combination with `usage()`.

Inside `ggml-quants.c`, the weights change the scale search. For `Q4_0`, `quantize_row_q4_0_impl()` builds:

```c
float sigma2 = sum_x2/n_per_row;
...
for (int j = 0; j < QK4_0; ++j) weight[j] = qw[j] * sqrtf(sigma2 + xb[j]*xb[j]);
float d = make_qx_quants(QK4_0, 8, xb, L, 1, weight);
```

`make_qx_quants()` then chooses the scale that minimizes the weighted error, and tries 18 nearby scales (`for (int is = -9; is <= 9; ++is)`). Without an imatrix the weight is just `x^2` or 1. The K-quants call `make_qkx3_quants()`/`make_qkx2_quants()` with the same kind of weight, and the I-quants pass the weights into the lattice search. `IQ1_S` calls `iq1_find_best_neighbour2(..., weight + 8*k, ...)` directly. `IQ2_XXS` first takes the square root of the weights (`waux[i] = sqrtf(weight[i])`) and then calls `iq2_find_best_neighbour_cached(..., xval + 8*k, waux + 8*k, ...)`.

Some types need an imatrix. `tensor_requires_imatrix()` requires it for `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_M`, `IQ1_S`, and for `Q2_K` in a `Q2_K_S` file. `ggml_quantize_requires_imatrix()` in `ggml.c` asserts it for `IQ2_XXS`, `IQ2_XS` and `IQ1_S`. If the file is missing the data, the quantizer prints `The result will be garbage, so bailing out` and throws.

### 5. Mixed quantization

A mixture is the default. These options pin individual tensors:

| Option | Field | Where it acts |
|---|---|---|
| `--tensor-type <regex>=<type>` | `tt_overrides` | `tensor_type_override_for()`. First matching pattern wins, in command-line order. |
| `--tensor-type-file <file>` | `tt_overrides` | Same, read from a file (`parse_tensor_type_file()`). |
| `--token-embedding-type <type>` | `token_embedding_type` | `llama_tensor_get_type()` for `TOKEN_EMBD`. |
| `--output-tensor-type <type>` | `output_tensor_type` | `llama_tensor_get_type()` for `OUTPUT`, and for tied embeddings. |
| `--leave-output-tensor` | `quantize_output_tensor = false` | `tensor_allows_quantization()`. |
| `--pure` | `pure` | Skips the mixture rules; all quantizable tensors take the ftype default. |
| `--prune-layers 20,21` | `prune_layers` | `remap_layer()` drops and renumbers blocks, and `remap_imatrix()` follows. |
| `--keep-split` | `keep_split` | Writes the same number of shards as the input. |
| `--override-kv key=type:value` | `kv_overrides` | Rewrites metadata in the output, for example `general.name` or `model.rope.freq_base`. |

The precedence is visible in the code. `--token-embedding-type` and `--output-tensor-type` are checked before the default type. A `--tensor-type` regex is checked after them and overrides the mixture logic, but not those two flags, except that an explicit `--tensor-type` for `per_layer_token_embd.weight` wins over `--token-embedding-type` (the `named` check). A `--tensor-type` rule also bypasses the `--pure` shortcut because it is applied before it. With `--target-bpw`, all pinned tensors keep their type and their bytes count against the budget.

### 6. Target bpw and target size: the auction

`--target-bpw` and `--target-size` ask a different question: instead of "what type for this tensor", it is "which mix of types fits this budget with the least total error". Both need an imatrix, because the per-tensor error model uses its statistics. `llama_model_quantize_impl()` throws `--target-bpw/--target-size require an imatrix but none was provided` otherwise.

The work is in `target_bpw_type()` (lines 949-3318 of `src/llama-quant.cpp`), the longest function in the section. Its outline:

1. **Candidate pool.** A fixed list of 21 types: all the IQ types, `Q2_K` to `Q8_0`, `F16`, `BF16`, and the legacy 4/5-bit types (`static constexpr ggml_type quant_types[]`).
2. **Compatibility.** `make_compatible()` and `is_compatible()` drop types whose block size does not divide the row length. `--target-exclude` removes more.
3. **Sampling and scoring.** For each tensor it samples rows and evaluates every candidate with `compute_quant_error()`. The error metrics are MSE and weighted cosine error (WCE), plus a per-tensor `CNIF` factor and a condition-number factor `kappa`. These are defined around lines 1518-1800 with comments naming them: "Expected Output Error MSE", "Centered-Normalized Importance Factor", "HMT Randomized SVD condition number estimator".
4. **Probe scaling.** If the imatrix has `--dkl-probe` rows, a probed tensor's error is rescaled so that its score at the probe type equals the measured degrade-one delta-KL.
5. **Boosts.** `ffn_down` gets 6x, `output.weight` 3x, `attn_v` 1.25x, tied `token_embd` 2.5x (scaled down if the embedding is more than 10% of the model). Below `boost_taper = 2.2` bpw the boost becomes an error multiplier instead, because "boost starves other tensors below 2.2 bpw".
6. **Optimization.** `lagrangian_relaxation(mu)` minimizes `error + mu * bytes` per tensor. `run_auction()` binary-searches `mu` until the total size meets the budget, then makes greedy upgrades (and some downward swaps) with leftover budget.

Progress is checkpointed. `save_state()` writes a file with the header magic `BPW-V2` (or `DKL-V1` for probed runs) and `load_state()` resumes it. The model id is a DJB2 hash of the metadata, imatrix data and pruned layers, so a changed input invalidates the state. `--state-file` with no name uses `<model name>-<hash>.bpw_state`. Ctrl-C sets `interrupt_signal` in `quantize.cpp`, and the abort callback lets the current run save and return.

`--target-scoring` chooses between `estimated` (weights plus imatrix statistics) and `measured` (probe rows). `auto`, the default, uses `measured` if probe rows exist, else `estimated`.

### 7. Backend support

A quantized file is only usable if the backend can run the tensor type. Each backend answers through `supports_op`:

- **CPU.** `ggml_backend_cpu_device_supports_op()` in `ggml/src/ggml-cpu/ggml-cpu.cpp` accepts a `MUL_MAT` when the activation operand is F32, BF16, or the `vec_dot_type` of the weight type (`Q8_0`, `Q8_1` or `Q8_K`). So a weight type is supported if `type_traits_cpu[]` has a `vec_dot` for it.
- **CUDA.** `ggml_backend_cuda_device_supports_op()` in `ggml/src/ggml-cuda/ggml-cuda.cu` has an explicit switch for `MUL_MAT`/`MUL_MAT_ID` on `a->type`: F32, F16, BF16, `Q1_0`, `Q2_0`, `TQ1_0`, `TQ2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `MXFP4`, `NVFP4`, `F8_E4M3`, `Q2_K`..`Q8_K`, and `IQ1_M`..`IQ4_XS`.
- **Metal.** `ggml_metal_device_supports_op()` in `ggml/src/ggml-metal/ggml-metal-device.m` requires an F32 result and `has_simdgroup_reduction` for matmul. `ggml_metal_supports_mul_mat_op()` rejects `PTQ1_0` explicitly.
- **Vulkan.** `ggml_backend_vk_device_supports_op()` in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.

The check happens at load time. `llama_model_loader` builds a test op for each tensor (`weight_buft_supported()`), asks each candidate buffer type's device, and picks the first that accepts it (`select_weight_buft()`). If none does, loading fails with `failed to find a compatible buffer type for tensor <name>` (`src/llama-model-loader.cpp`). The quantizer itself does not check backend support, so `llama-quantize` can produce a file that some backends cannot load.

### 8. The measured trade-off

The repository contains its own numbers. The short help strings in `QUANT_OPTIONS` (`tools/quantize/quantize.cpp`) give perplexity deltas on Llama-3-8B:

| Type | Repo description |
|---|---|
| `Q4_0` | 4.34G, +0.4685 ppl |
| `Q4_1` | 4.78G, +0.4511 ppl |
| `Q5_0` | 5.21G, +0.1316 ppl |
| `Q5_1` | 5.65G, +0.1062 ppl |
| `Q2_K` | 2.96G, +3.5199 ppl |
| `Q2_K_S` | 2.96G, +3.1836 ppl |
| `Q3_K_S` | 3.41G, +1.6321 ppl |
| `Q3_K_M` | 3.74G, +0.6569 ppl |
| `Q3_K_L` | 4.03G, +0.5562 ppl |
| `Q4_K_S` | 4.37G, +0.2689 ppl |
| `Q4_K_M` | 4.58G, +0.1754 ppl |
| `Q5_K_S` | 5.21G, +0.1049 ppl |
| `Q5_K_M` | 5.33G, +0.0569 ppl |
| `Q6_K` | 6.14G, +0.0217 ppl |
| `Q8_0` | 7.96G, +0.0026 ppl |
| `F16` | 14.00G, +0.0020 ppl @ Mistral-7B |
| `BF16` | 14.00G, -0.0050 ppl @ Mistral-7B |

The README adds a Llama-3.1-8B table with measured bits/weight and file size, for example `IQ1_S` 2.0042 bpw / 1.87 GiB, `Q2_K` 3.1593 / 2.95, `Q4_K_M` 4.8944 / 4.58, `Q8_0` 8.5008 / 7.95, `F16` 16.0005 / 14.96. It also gives the disk requirement: 8B 32.1 GB → 4.9 GB at `Q4_K_M`, 70B 280.9 → 43.1, 405B 1625.1 → 249.1.

Two code comments record quality measurements for specific architectures. In `llama_tensor_get_type_impl()`, for `raon1_mini`, keeping the MLA latent projections at source precision is described as "quantizing them costs +5.8% mean KL in Q8_0 for 44 MB". For 8-expert models, raising `attn_v` to `Q8_0` "trades just ~128MB".

The `PTQ1_0` section of the README adds the ternary trade-off: `TQ1_0` is 1.6875 bpw and `PTQ1_0` is 1.75 bpw. Weights that are already ternary with an fp16-representable scale per group of 128 round-trip losslessly. Quantizing arbitrary weights to ternary generally loses accuracy, so it says to measure quality before deployment.

## Key data structures

| Structure | File | Fields that matter |
|---|---|---|
| `block_q4_0` | `ggml-common.h` | `d` (FP16), `qs[16]` nibbles |
| `block_q2_K` | `ggml-common.h` | `scales[16]`, `qs[64]`, `d`, `dmin` |
| `block_q4_K` | `ggml-common.h` | `d`, `dmin`, `scales[12]`, `qs[128]` |
| `block_q6_K` | `ggml-common.h` | `ql[128]`, `qh[64]`, `int8 scales[16]`, `d` |
| `block_iq2_xxs` | `ggml-common.h` | `d`, `uint16 qs[32]` (grid indices) |
| `block_iq4_nl` | `ggml-common.h` | `d`, `qs[16]` nibbles into `kvalues_iq4nl` |
| `block_tq1_0` | `ggml-common.h` | `qs[48]` base-3, `qh[4]`, `d` |
| `block_mxfp4` | `ggml-common.h` | E8M0 `e`, 16 bytes of E2M1 |
| `ggml_type_traits` | `ggml.h`, table in `ggml.c` | `type_name`, `blck_size`, `type_size`, `is_quantized`, `to_float`, `from_float_ref` |
| `quantize_state_impl` | `llama-quant.cpp` | model, params, layer counters, `has_imatrix`, compiled regex patterns, ignored types |
| `tensor_metadata` | `llama-quant.cpp` | `name`, `target_type`, `category`, `remapped_imatrix_name`, `allows_quantization`, `requires_imatrix` |
| `type_scores` / `type_choice` | `llama-quant.cpp` | per candidate: `type`, `bpw`, `bytes`, `error`, `mse`, `wce`; per tensor: candidates, chosen index, boost |
| `Stats` | `imatrix.cpp` | activation sums, squared sums, counts |
| `llama_model_quantize_params` | `llama.h` | all CLI options as fields |

## Pseudocode

Simplified encoder loop, from `llama_tensor_quantize_impl()` and the main loop of `llama_model_quantize_impl()`:

```cpp
// simplified
for (tensor : tensors) {
    if (cur_type == target_type) { copy the tensor; continue; }

    imatrix = nullptr;
    if (values_data) {
        entry = values_data.find(remapped_name);
        if (entry && entry.size == tensor->ne[0]*tensor->ne[2]*tensor->ne[3]) imatrix = entry.data;
        else if (requires_imatrix) throw "Missing importance matrix";
    }

    for (slab of rows, at most max_buf_size bytes) {
        src = load_range(slab);
        f32 = (type == F32) ? src : dequantize(src);      // llama_tensor_dequantize_impl

        // llama_tensor_quantize_impl: chunks never cross an expert
        for (chunk of rows) {
            qw = imatrix ? imatrix + (row_global / nrows_per_expert) * n_per_row : nullptr;
            n  = ggml_quantize_chunk(target_type, f32, dst, 0, nrows, n_per_row, qw);
            if (!ggml_validate_row_data(target_type, dst, n)) throw "validation failed";
        }
        fout.write(dst);
    }
    pad to alignment; set tensor type in GGUF metadata;
}
```

Simplified weighted scale search, from `quantize_row_q4_0_impl()` and `make_qx_quants()`:

```cpp
// simplified
sigma2 = sum(x[j]*x[j]) / n_per_row;
for (block b) {
    if (imatrix) for (j) w[j] = imatrix[b*32 + j] * sqrt(sigma2 + x[j]*x[j]);
    else         for (j) w[j] = x[j]*x[j];

    max = x[argmax(|x|)];
    iscale = -8 / max;
    for (is = -9..9) {                       // try nearby scales
        d = -(8 + 0.1*is) / max;
        for (j) { l[j] = clamp(round(d*x[j]), -8, 7); sumlx += w[j]*x[j]*l[j]; suml2 += w[j]*l[j]*l[j]; }
        if (sumlx*sumlx > best*suml2) { best = sumlx*suml2; scale = sumlx/suml2; keep l[]; }
    }
    store fp16(scale); pack l[] as nibbles;
}
```

Simplified imatrix collection, from `IMatrixCollector::collect_imatrix()`:

```cpp
// simplified
bool collect(t, ask):
    if ask:                                     // should we look at this op?
        if t->op == MUL_MAT_ID: return true      // MoE, all experts
        if t->op != MUL_MAT: return false
        if t->src[1]->ne[1] < 16 or t->src[1]->type != F32: return false
        return name starts with "blk." or (process_output and name is output/token_embd)

    e = stats[name];
    for row in t->src[1] rows:
        expert = (MUL_MAT_ID) ? ids[row] : 0;
        e.counts[expert] += 1;
        for j: e.values[expert*ne0 + j]      += x[j]*x[j];
               e.activations[expert*ne0 + j] += x[j];
    maybe save_imatrix();                        // every n_out_freq chunks
```

## Knobs

`llama-quantize model-in.gguf [model-out.gguf] type [nthreads]`:

| Flag | Effect |
|---|---|
| `--allow-requantize` | Quantize tensors that are already quantized (warning: quality loss). |
| `--leave-output-tensor` | Keep `output.weight` unquantized. |
| `--pure` | One type for all quantizable tensors; no mixture rules. |
| `--imatrix <file>` | Use importance weights. GGUF or legacy `.dat`. |
| `--include-weights` / `--exclude-weights` | Restrict the imatrix to some tensors (cannot mix). |
| `--output-tensor-type` / `--token-embedding-type` | Pin those two tensors. |
| `--tensor-type <regex>=<type>` / `--tensor-type-file` | Regex pins, repeatable. |
| `--keep-split` | Keep the input shard count. |
| `--dry-run` | Print sizes and types, write nothing. |
| `--max-buffer-size <MiB>` | Cap the rows held in memory per tensor (default 8192 MiB). |
| `--prune-layers <ids>` | Drop layers and renumber. |
| `--override-kv <key>=<type>:<value>` | Metadata override. |
| `--target-bpw <float>` / `--target-size <size>` | Automatic type selection under a budget; needs an imatrix. |
| `--target-exclude <types>` | Remove types from the automatic pool. |
| `--target-scoring auto\|estimated\|measured` | Error model for the automatic selection. |
| `--state-file [name]` | Save/resume the automatic selection. |

`llama-imatrix -m model.gguf -f calibration.txt [-o imatrix.gguf]`:

| Flag | Effect |
|---|---|
| `-f`, `--file` | Calibration text. |
| `-o`, `--output-file` | Output, default `imatrix.gguf`. |
| `--output-format gguf\|dat` | New or legacy format. |
| `-ofreq`, `--output-frequency` | Save every N chunks (default 10). |
| `--save-frequency` | Extra snapshot copies (default 0). |
| `--process-output` | Also collect `output.weight` and tied `token_embd`. |
| `--in-file` | Load and combine existing imatrix files. |
| `--chunk`, `--chunks` | Skip the first N chunks, or limit how many to process. |
| `--no-ppl` | Skip perplexity. |
| `--show-statistics` | Print a summary and exit. |
| `--dkl-probe`, `--probe-chunks N` | Degrade-one delta-KL probe rows. |
| `-ngl`, `--n-gpu-layers` | Offload to the GPU for speed. |
| `--nextn`, `-md`, `--model-draft` | Include MTP/NextN layers. |
| `--parse-special` | Tokenize special tokens. |

File types are chosen by name (`Q4_K_M`, `IQ2_XS`, ...) or by integer ftype. `try_parse_ftype()` maps names through `QUANT_OPTIONS`, and `COPY` sets `only_copy`.

## How it connects

- **ggml core (section 05).** `ggml_quantize_chunk()` in `ggml.c` is a switch that dispatches to the `quantize_*` functions. `type_traits[]` gives block and type sizes. `ggml_row_size(type, n)` is `n / blck_size * type_size`, so every row length must be a multiple of the block size.
- **The CPU backend.** `type_traits_cpu[]` in `ggml-cpu.c` maps each type to its `vec_dot` and `vec_dot_type`. The K-quants need `Q8_K` activations with `bsums`. This is why a `Q4_K` model uses `Q8_K` for the activation side of its matmuls.
- **The CUDA and Metal backends.** Each has its own dequantize and dot kernels and its own `supports_op` list. A type missing there is not offloaded, or the model fails to load (section 7).
- **The GGUF layer (section 13).** `gguf-py/gguf/quants.py` repeats every block layout in NumPy (`class Q4_K(__Quant, qtype=...)`, `GGML_QUANT_SIZES` in `constants.py`). `convert_hf_to_gguf.py` imports the `gguf` package, which re-exports it (`from .quants import *`), and `gguf-py/tests/test_quants.py` compares it with the C implementation. `BYTESWAP_FIELDS` lists the multi-byte fields of each block so big-endian hosts can byteswap them.
- **Model loading.** `llama_model_loader` reads the tensor type from the GGUF metadata and asks the backends whether they accept the op for that type (`weight_buft_supported()`, `select_weight_buft()`).
- **The imatrix bridge.** `tools/imatrix` uses the public API plus `llama-ext.h` (`llama_quant_init`, `llama_quant_compute_types`) to reuse the quantizer's own type-selection code when it scores the delta-KL probes.

## Not confirmed

- The detailed dequantize code for `Q2_K`, `Q3_K`, `Q5_K` and `Q6_K` was not read line by line. Their layout is taken from the struct comments in `ggml-common.h` and the Python mirror, not from each C function.
- The bit-level layout of sign and scale fields inside the I-quant blocks was not fully traced. Only the codebook construction (`iq2xs_init_impl`, `iq3xs_init_impl`) and the block struct fields were confirmed.
- The scoring internals of `target_bpw_type()` (CNIF, the HMT SVD condition-number estimate, the exact MSE/WCE formulas) were skimmed. Function names and comment text are cited, but the math was not verified line by line.
- The Metal and Vulkan supported-type lists were only spot-checked, not enumerated completely. The CUDA and CPU paths were read in more detail.
- The speed and perplexity numbers in this section come from the repository's README and help strings. They were not re-measured here.
