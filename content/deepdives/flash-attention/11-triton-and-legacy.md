# 11. Triton and the legacy Python

> Scope: `flash_attn/flash_attn_triton.py`, `flash_attn/flash_attn_triton_og.py`, `flash_attn/ops/triton/*.py`, `flash_attn/losses/cross_entropy.py`, and the legacy Python utilities `flash_attn/utils/*.py`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    subgraph ATT["Attention in Triton"]
        OG["flash_attn_triton_og.py<br/>the original tutorial port"]
        TR["flash_attn_triton.py<br/>forward + backward + autograd"]
        TR --> F["_fwd_kernel"]
        TR --> BP["_bwd_preprocess_do_o_dot"]
        TR --> BK["_bwd_kernel_one_col_block"]
        TR --> BS["_bwd_store_dk_dv"]
        TR --> WR["FlashAttnFunc, FlashAttnQKVPackedFunc, FlashAttnKVPackedFunc"]
    end
    subgraph OPS["flash_attn/ops/triton"]
        LN["layer_norm.py<br/>layer_norm, rms_norm, LayerNormLinear"]
        LI["linear.py<br/>linear + activation, dgrad"]
        CE["cross_entropy.py"]
        RO["rotary.py"]
        KA["k_activations.py"]
        ML["mlp.py"]
    end
    subgraph UTIL["Legacy utilities"]
        GEN["utils/generation.py"]
        TST["utils/testing.py"]
        BEN["utils/benchmark.py"]
        DIS["utils/distributed.py"]
        PRE["utils/pretrained.py"]
        TOR["utils/torch.py"]
        LIB["utils/library.py"]
    end
```

The Triton code is the portable, readable ancestor: it is where the algorithm is easiest to see, and where the fused non-attention ops (norm, rotary, cross entropy, linear) still live.

## What this part does

- **Attention in Triton.** Two implementations: the original port of OpenAI's fused-attention tutorial (`flash_attn_triton_og.py`, 365 lines) and a much more complete experimental one (`flash_attn_triton.py`, 1,160 lines) with causal and non-causal attention, self- and cross-attention, arbitrary sequence lengths and head dims, bias, LSE output, a backward pass, and autograd wrappers.
- **Fused ops in Triton.** Layer norm and RMS norm (with a fused linear variant), linear plus activation and its input gradient, cross entropy, rotary, activation functions, and a fused dense-sqrelu-dense MLP. These are used by the models and training code, not by the attention kernels.
- **Legacy utilities.** Generation with a KV cache, test helpers, benchmark helpers, distributed helpers, pretrained-weight loading, torch helper decorators, and the Triton op registration shim.

## File map

| Path | Lines | What it does |
|---|---|---|
| `flash_attn/flash_attn_triton.py` | 1,160 | `_fwd_kernel`, `_bwd_preprocess_do_o_dot`, `_bwd_kernel_one_col_block`, `_bwd_kernel`, `_bwd_store_dk_dv`, `_flash_attn_forward`, `_flash_attn_backward`, three autograd functions |
| `flash_attn/flash_attn_triton_og.py` | 365 | The tutorial port: `_fwd_kernel`, `_bwd_preprocess`, `_bwd_kernel`, `_attention` |
| `flash_attn/ops/triton/layer_norm.py` | 1,252 | `_layer_norm_fwd_1pass_kernel`, `_layer_norm_bwd_kernel`, `layer_norm_fn`, `rms_norm_fn`, `RMSNorm`, `LayerNormLinearFn` |
| `flash_attn/ops/triton/linear.py` | 594 | `kernel_fwd`, `kernel_bwd`, `triton_linear_act`, `triton_dgrad_act` |
| `flash_attn/ops/triton/cross_entropy.py` | 334 | `cross_entropy_fwd_kernel`, `cross_entropy_bwd_kernel`, `CrossEntropyLoss`, `cross_entropy_loss` |
| `flash_attn/ops/triton/rotary.py` | 185 | `rotary_kernel`, `apply_rotary` |
| `flash_attn/ops/triton/k_activations.py` | 162 | `Activation` enum and Triton `tanh`, `relu`, `squared_relu`, `leaky_relu`, `gelu`, `gelu_approx` plus gradients |
| `flash_attn/ops/triton/mlp.py` | 149 | `FusedDenseSqreluDenseFunc`, `FusedDenseSqreluDense` |
| `flash_attn/ops/triton/__init__.py` | 1 | Empty namespace. |
| `flash_attn/losses/cross_entropy.py` | 85 | The `torch.nn` wrapper around the Triton cross entropy. |
| `flash_attn/utils/generation.py` | 740 | `GenerationMixin` with a KV cache, `decode`, sampling helpers. |
| `flash_attn/utils/testing.py` | 360 | Reference attention, assertions and test helpers. |
| `flash_attn/utils/benchmark.py` | 268 | Timing helpers, `flash_attn_benchmark`. |
| `flash_attn/utils/distributed.py` | 146 | Sequence-parallel helpers. |
| `flash_attn/utils/pretrained.py` | 79 | Load pretrained weights. |
| `flash_attn/utils/torch.py` | 21 | `custom_fwd`, `custom_bwd`. |
| `flash_attn/utils/library.py` | 66 | `triton_op` registration. |

## How it works, step by step

### 1. The original Triton port

`flash_attn_triton_og.py` starts with a provenance comment: downloaded from OpenAI's Triton tutorial on 2022-10-23, with a few dtype casts fixed for bf16. It has one forward kernel, one preprocess, one backward kernel, and one `_attention` autograd function. It is short enough to read in one sitting, which is why it is useful: the online softmax, the causal bounds, and the rescale of the output are all visible.

### 2. The complete Triton attention

`flash_attn_triton.py` opens with its own caveat list, and the caveats are worth quoting because they are an honest status report:

- It was tested with `triton==2.0.0.dev20221202`.
- The forward "should be quite robust", but the author is "not 100% sure that the backward pass doesn't have race conditions (due to the Triton compiler)".
- It was only tested on A100.
- For head dims other than 64 and 128, the test `test_flash_attn_triton_race_condition` in `tests/test_flash_attn.py` is the way to check.

The changes from the tutorial version are listed in the same docstring: causal and non-causal, self- and cross-attention, arbitrary seqlens, all head dims up to 128, attention bias, LSE only instead of `(m, l)`, reduced register spilling for d=128, and an optional backward parallel over `seqlen_k` for small `batch * nheads`.

The kernels:

- `_fwd_kernel` is decorated with `@triton.heuristics` for `EVEN_M`, `EVEN_N` and `EVEN_HEADDIM`, so the bounds checks vanish when the shapes divide evenly.
- `_bwd_preprocess_do_o_dot` computes `D = rowsum(dO * O)`.
- `_bwd_kernel_one_col_block` is the main backward for one KV block, and `_bwd_store_dk_dv` writes its gradients.
- `_bwd_kernel` is the grid wrapper, autotuned with `@triton.autotune` and an `init_to_zero` hook.

The three autograd functions (`FlashAttnFunc`, `FlashAttnQKVPackedFunc`, `FlashAttnKVPackedFunc`) mirror the CUDA front end's three entry shapes.

### 3. The fused ops

`ops/triton/` is a separate product from the attention kernels: a set of fused training ops written in Triton.

- **Layer norm** (`layer_norm.py`) is the largest at 1,252 lines. It does dropout + residual + layer_norm or rms_norm in one forward kernel, keeps weight and bias gradients in registers for the backward, and exposes `layer_norm_fn`, `rms_norm_fn`, `RMSNorm` and `LayerNormLinearFn`. Its header explains the register choice: it is faster for hidden dims up to 8k and much slower after that because of register spilling, and the models it was written for have hidden dims up to 8k (Llama 70B).
- **Linear** (`linear.py`) is adapted from the kernl project and the Triton matmul tutorial. It fuses a matmul with an activation (`triton_linear_act`) and has the input gradient (`triton_dgrad_act`).
- **Cross entropy** (`cross_entropy.py`) is a fused forward and backward with label smoothing (`HAS_SMOOTHING` heuristic) and `torch.distributed` all-gather/reduce-scatter compatibility shims.
- **Rotary** (`rotary.py`) is the fused rotary application.
- **Activations** (`k_activations.py`) are Triton versions of `tanh`, `relu`, `squared_relu`, `leaky_relu`, `gelu` and `gelu_approx`, with gradients, chosen through an `Activation` enum.
- **MLP** (`mlp.py`) fuses dense → squared relu → dense.

`flash_attn/losses/cross_entropy.py` is the thin `torch.nn` wrapper over the Triton cross entropy.

### 4. The legacy utilities

`utils/generation.py` is the biggest, 740 lines: a `GenerationMixin` with a KV-cache-aware `decode`, sampling helpers and the plumbing to use FlashAttention during generation. `utils/testing.py` has the reference implementations and assertions that the tests use. `utils/benchmark.py` times calls. `utils/distributed.py` holds sequence-parallel helpers (`all_gather`, `reduce_scatter`). `utils/pretrained.py` loads published weights. `utils/torch.py` and `utils/library.py` are two tiny shims: `custom_fwd`/`custom_bwd` decorators and `triton_op` registration.

### 5. Where this sits in the tree

The Triton code is not on any production path of the current kernels. It is:

- The readable reference for the algorithm.
- The home of the fused non-attention ops used by training code.
- Still what the FA3 front end falls back to for AMD, via `FLASH_ATTENTION_TRITON_AMD_ENABLE`.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `FlashAttnFunc`, `FlashAttnQKVPackedFunc`, `FlashAttnKVPackedFunc` | `flash_attn_triton.py` | Autograd forward/backward for the three input shapes |
| `_attention` | `flash_attn_triton_og.py` | The tutorial autograd function |
| `Activation` | `k_activations.py` | Enum of activation names |
| `RMSNorm` | `layer_norm.py` | `torch.nn.Module` wrapper |
| `GenerationMixin` | `utils/generation.py` | KV cache, decode, sampling |

## Pseudocode

Simplified from the Triton forward:

```python
@triton.jit
def _fwd_kernel(Q, K, V, Out, Lse, TMP, softmax_scale, strides..., BLOCK_M, BLOCK_N, ...):
    m_block = program_id(0); head = program_id(1); batch = program_id(2)
    q = load(Q[m_block, head, batch])                    # (BLOCK_M, D)
    m_i = full([BLOCK_M], -inf)
    l_i = zeros([BLOCK_M])
    acc = zeros([BLOCK_M, D])
    for start_n in range(lo, hi, BLOCK_N):               # causal bounds
        k = load(K[start_n, head, batch])
        qk = dot(q, trans(k)) * softmax_scale
        qk = where(causal_mask(qk), qk, -inf)
        m_new = max(m_i, max(qk, axis=1))
        p = exp2((qk - m_new[:, None]) * log2e)
        alpha = exp2((m_i - m_new) * log2e)
        l_i = l_i * alpha + sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = load(V[start_n, head, batch])
        acc += dot(p.to(v.dtype), v)
        m_i = m_new
    acc /= l_i[:, None]
    store(Out[m_block, head, batch], acc)
    store(Lse[head, batch, m_block], m_i + log(l_i))
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `BLOCK_M`, `BLOCK_N`, `num_warps`, `num_stages` | Triton autotune/heuristics | Tile sizes and pipelining. |
| `EVEN_M`, `EVEN_N`, `EVEN_HEADDIM` | `@triton.heuristics` | Drop bounds checks. |
| `HAS_SMOOTHING` | cross entropy heuristic | Label smoothing. |
| `bias`, `causal`, `softmax_scale` | `_flash_attn_forward` | The forward's policy arguments. |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | FA3 front end | Use this path on AMD. |

## How it connects

- **From §01**: the Triton attention has its own autograd entry points, and the FA3 front end falls back here for AMD.
- **From §04**: the online softmax and causal bounds are the same math, written in Triton.
- **From §09**: the Triton kernel and the FA2 CUDA kernel compute the same thing; the Triton one is shorter and the CUDA one is faster.
- **From §13**: the fused norm, rotary, cross-entropy and MLP ops are used by the training and model code.

## Not confirmed

- The Triton kernels were not run; the race-condition caveat is the author's, not ours.
- Which of these modules a given install uses depends on optional dependencies (Triton, `flash_attn_2_cuda`); we did not build the package.
- The utilities' exact callers are spread across the model and test code; the file map gives their roles, not an exhaustive call graph.
