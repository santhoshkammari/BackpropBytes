# 13. Speed and precision: compile, MFU, FP8

> Scope: `bench.py`, `GPT.estimate_mfu` (nanoGPT); `nanochat/fp8.py`, `_detect_compute_dtype` and the peak tables in `nanochat/common.py`, `estimate_flops`, `estimate_decode_flops`, `estimate_prefill_flops`, `kv_bytes_per_token`, `kv_read_bytes` in `nanochat/gpt.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["What limits the run?"] --> B{"Compute or memory?"}
    B -->|"Training, big batch"| C["Matmul FLOPs: use tensor cores"]
    C --> D["Pick dtype: fp32, bf16, fp16 or fp8"]
    D --> E["torch.compile fuses the small ops"]
    E --> F["Measure MFU = achieved FLOPs over peak"]
    B -->|"Decode, one token"| G["Memory bandwidth: read weights and KV"]
    G --> H["Measure MBU = achieved bytes over peak bandwidth"]
    H --> I["Shrink KV with GQA, sliding window, cache dtype"]
    F --> J["Decide: more GPUs, bigger batch or faster kernel"]
    I --> J
```

```mermaid
sequenceDiagram
    participant F as Float8Linear forward
    participant Q as quantize
    participant MM as _scaled_mm
    participant A as Autograd
    F->>Q: x to e4m3 plus scale
    F->>Q: weight to e4m3 plus scale
    F->>MM: x8, w8.t(), scales, fast accum
    MM-->>F: y in activation dtype
    F->>A: save x8, w8, scales
    A->>Q: incoming grad to e5m2
    A->>MM: grad x weight (col-major)
    A->>MM: grad.t() x input (col-major)
    MM-->>A: dx, dw
    A-->>F: gradients in original dtype
```

## What this part does

This part is about how fast the same math runs, and how to measure it honestly.

- Input: a model, a batch, a device.
- Output: tokens per second, FLOPs per second, and the ratio to the hardware peak (MFU). Plus the precision choices that change those numbers.

## File map

| Path | What it is |
| - | - |
| `bench.py` | A stripped training step, with an optional PyTorch profiler. |
| `model.py` `estimate_mfu` | Analytical FLOPs per token, divided by measured time and peak. |
| `train.py` `dtype`, `ctx`, `scaler` | Mixed-precision setup. |
| `nanochat/common.py` `_detect_compute_dtype` | Chooses the compute dtype once at import. |
| `nanochat/common.py` `get_peak_flops`, `get_peak_bandwidth` | Hardware peak tables. |
| `nanochat/gpt.py` `Linear` | Weight casting instead of autocast. |
| `nanochat/gpt.py` `estimate_flops` and friends | Per-token FLOPs, prefill, decode, KV bytes. |
| `nanochat/fp8.py` | Minimal FP8 training. |

## How it works, step by step

### 1. nanoGPT: mixed precision

```python
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
```

- bf16 has the same exponent range as fp32, so it needs no loss scaling.
- fp16 has a narrow range, so `GradScaler` multiplies the loss before backward and divides the gradients back before the step.
- autocast decides per operation which ops run in the low-precision dtype; matmuls and convolutions do, softmax and norms usually stay in fp32.
- `allow_tf32` on matmul and cudnn lets fp32 matmuls use the faster tf32 on Ampere.

### 2. nanoGPT: MFU

```python
N = self.get_num_params()
L, H, Q, T = n_layer, n_head, n_embd // n_head, block_size
flops_per_token = 6 * N + 12 * L * H * Q * T
flops_per_fwdbwd = flops_per_token * T
flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
mfu = (flops_per_iter / dt) / 312e12
```

- `6N`: each parameter costs 2 FLOPs (multiply and add) in the forward pass, and 2x that in the backward pass, so 6 per parameter per token.
- `12 L H Q T`: the attention score and value matmuls, which scale with context length, not with parameter count.
- 312e12 is the A100 bf16 peak. On another GPU the ratio is still useful as a relative number, but not as a true utilization.

`bench.py` measures `dt` around a few steps after a burn-in, so the first slow step (compilation, cache warm-up) is excluded.

### 3. nanoGPT: compile and the profiler

`torch.compile(model)` traces the model and generates fused kernels. The README notes the effect: about 250 ms to 135 ms per iteration on their setup.

`bench.py --profile=True` runs `torch.profiler.profile` with a `wait, warmup, active` schedule and writes a TensorBoard trace to `./bench_log`. That answers *where* time goes, while MFU answers *how much*.

### 4. nanochat: dtype without autocast

`_detect_compute_dtype()`:

- `NANOCHAT_DTYPE` env var wins.
- CUDA with capability >= (8, 0): bf16.
- Older CUDA: fp32, because fp16 would need a GradScaler, which the comment says is not implemented here.
- No CUDA: fp32.

Master weights stay fp32. Instead of autocast, the custom `Linear` casts its weight to the input dtype in the forward pass:

```python
def forward(self, x):
    return F.linear(x, self.weight.to(dtype=x.dtype))
```

The activations are already bf16 (the embedding is cast at init), so the matmul runs in bf16 while the optimizer still updates fp32 weights.

### 5. nanochat: FP8 training

`fp8.py` implements what torchao does, in about 150 lines, using PyTorch built-ins.

Quantize a tensor:

```python
amax = x.float().abs().max()
scale = fp8_max / amax.double().clamp(min=1e-12)     # float64 for compile/eager consistency
x_fp8 = (x.float() * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)   # clamp = saturate
inv_scale = scale.reciprocal()
```

Two FP8 formats are used: `e4m3fn` (more mantissa, range ±448) for inputs and weights, `e5m2` (more exponent, range ±57344) for gradients, which can be large.

`_Float8Matmul` is an `autograd.Function` marked `@torch._dynamo.allow_in_graph`, so `torch.compile` treats it as one opaque node:

- Forward: quantize input and weight, call `torch._scaled_mm(input_fp8, weight_fp8.t(), scale_a=..., scale_b=..., out_dtype=..., use_fast_accum=True)`.
- Backward: two more `_scaled_mm` calls, for `grad_input` and `grad_weight`, with `use_fast_accum=False` for accuracy.

Layout matters: `_scaled_mm` wants the first operand row-major and the second column-major. `weight.t()` of a contiguous `(N, K)` weight is already column-major; `_to_col_major` handles the other cases.

`Float8Linear` keeps the original weight and bias and does only the matmul in FP8. `convert_to_float8_training` walks the module tree post-order and swaps eligible `nn.Linear`s. `base_train.py` filters to layers whose dimensions are divisible by 16 and at least 128. During evaluation it temporarily swaps them back to `Linear` in bf16, so the metric is not affected by FP8 rounding.

### 6. nanochat: FLOPs and memory models

`estimate_flops()` returns forward+backward FLOPs per token:

- `6 * num_matmul_params()`, where matmul params are exactly the weights of `Linear` modules. Embeddings are lookups, not matmuls, so they are excluded.
- Plus `12 * h * q * effective_seq_len` per layer, where the effective length is capped by the sliding window. Layers with a short window cost less.

It also has forward-only estimates:

- `estimate_decode_flops(context_len)`: `2 * matmul_params + 4*h*q*min(context, window)` per layer. Decode is one token, so it is mostly a weight read.
- `estimate_prefill_flops(num_tokens)`: the triangular ramp-up to the window, then flat.
- `kv_bytes_per_token()`: `n_layer * 2 * n_kv_head * head_dim * itemsize`. This is why GQA and smaller dtypes matter for long context.
- `kv_read_bytes(context_len)`: the bytes actually read per decode step, with sliding-window layers reading only their window.

MFU in the training loop is `100 * flops_per_sec / (peak_flops * world_size)`, with `peak_flops` from the table (A100 312e12, H100 989e12, ...). Unknown GPUs return `inf`, so MFU prints as 0% instead of a wrong number.

### 7. The dtype decision, as a table

`_detect_compute_dtype()` is short but decides a lot:

| Condition | Result | Why |
| - | - | - |
| `NANOCHAT_DTYPE` set | That dtype | Explicit override wins. |
| CUDA and capability >= (8, 0) | bf16 | Ampere and newer support it well. |
| CUDA, older | fp32 | The comment says fp16 would need a GradScaler that is "not yet implemented". |
| No CUDA | fp32 | CPU/MPS do not run bf16 well. |

The chosen dtype and a human-readable reason are stored in `COMPUTE_DTYPE` and `COMPUTE_DTYPE_REASON`, printed at startup so every log says what precision the numbers came from.

Two consequences run through the code:

- The KV cache is allocated in `COMPUTE_DTYPE`, so the dtype changes both speed and memory.
- FA3 is used only when the dtype is bf16, because the kernels support bf16 and fp8 only (§05).

Master weights are still fp32. The `Linear` class casts its weight to the input dtype for the matmul, and the optimizer updates the fp32 copy. So the precision choice changes the matmul, not the update.

### 8. MFU and MBU, with an example

Both are ratios of achieved to peak:

```text
MFU = achieved FLOPs/s / peak FLOPs/s
MBU = achieved bytes/s / peak bandwidth
```

Take a decode step: one token, batch 1, a 12-layer model with 6 KV heads of dim 128, bf16. The FLOPs are `2 * matmul_params` (each weight is read once and multiplied once), and the bytes are the weights plus the KV read. The arithmetic intensity is FLOPs per byte, and if it is far below the GPU's `peak_flops / peak_bandwidth` ratio, the step is memory bound and MBU is the honest number.

That is why the code distinguishes `estimate_decode_flops` (forward only, one token) from `estimate_flops` (forward plus backward, per token). Comparing a decode step to the training peak would understate it.

The peak tables are matched by device name. If nothing matches, `get_peak_flops` returns `inf`, so MFU prints as 0% instead of a wrong positive number. A wrong-but-plausible number is worse than a visibly broken one.

### 9. What FP8 does and does not speed up

It speeds up the linear matmuls, which are most of the FLOPs in training. It does not touch:

- attention (still bf16 through FA3),
- normalization and elementwise ops (fused by `torch.compile`, not by FP8),
- the optimizer (fp32 state),
- evaluation, which temporarily converts FP8 layers back to bf16 `Linear`.

So the expected gain is bounded by the share of time in linears. On a model where attention dominates (long context, small width), FP8 helps less. The code offers no automatic measurement of that share; `bench.py`/`infer_bench.py` are how you would measure it.

The accuracy side is handled by the scale factors: one per tensor for `e4m3fn` inputs and weights, and `e5m2` for gradients with a wider exponent range. `use_fast_accum=True` in the forward allows lower-precision accumulation for speed; the backward uses `False` because gradient accuracy matters more.

## Key data structures

| Thing | Meaning |
| - | - |
| `COMPUTE_DTYPE` | Global torch dtype: bf16, fp16 or fp32. |
| `COMPUTE_DTYPE_REASON` | Human-readable string explaining the choice, printed at startup. |
| `_PEAK_FLOPS_TABLE` | `(patterns, flops)` pairs, first match wins. |
| `_PEAK_BANDWIDTH_TABLE` | The same for bytes per second. |
| `polar_express_coeffs` | Five triples of polynomial coefficients (§07). |

## Pseudocode

Simplified FP8 linear:

```python
def forward(ctx, x, w):
    x8, xs = quantize(x, e4m3)
    w8, ws = quantize(w, e4m3)
    ctx.save_for_backward(x8, xs, w8, ws)
    return _scaled_mm(x8, w8.t(), scale_a=xs, scale_b=ws, out_dtype=x.dtype)

def backward(ctx, g):
    x8, xs, w8, ws = ctx.saved_tensors
    g8, gs = quantize(g, e5m2)
    dx = _scaled_mm(g8, col_major(w8), scale_a=gs, scale_b=ws, out_dtype=g.dtype)
    dw = _scaled_mm(g8.t().contiguous(), col_major(x8), scale_a=gs, scale_b=xs, out_dtype=g.dtype)
    return dx, dw
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `dtype` | nanoGPT | `float32`, `bfloat16`, `float16`. |
| `compile` | nanoGPT | `torch.compile`. |
| `batch_size`, `block_size` | `bench.py` | Shape of the measured step. |
| `profile` | `bench.py` | Profiler instead of timing. |
| `--fp8` | nanochat | Convert eligible linears to FP8. |
| `--fp8-recipe` | nanochat | Only `tensorwise` is implemented; `rowwise` is accepted by the CLI but raises in `fp8.py`. |
| `NANOCHAT_DTYPE` | nanochat | Force bf16, fp16 or fp32. |

## How it connects

- Applies to every model and loop (§04-§08).
- Uses the optimizer kernels from §07.
- The KV memory estimates describe the engine's cache (§12).
- The training loop logs the MFU computed here (§08).

## Not confirmed

- The dtype auto-detection comment in `common.py` says fp16 training is not used because it "requires GradScaler (not yet implemented)". But `base_train.py` and `chat_sft.py` do create `torch.amp.GradScaler()` when `COMPUTE_DTYPE == torch.float16`, i.e. when fp16 is forced with `NANOCHAT_DTYPE`. The comment and the code disagree.
- `--fp8-recipe rowwise` is listed in the CLI choices, but `Float8LinearConfig.from_recipe_name` raises for anything except `tensorwise`. The CLI help and the implementation disagree; the implementation is what runs.
