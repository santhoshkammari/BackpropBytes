# 13. Above the kernel: ops, layers, modules and models

> Scope: `flash_attn/ops/`, `flash_attn/layers/`, `flash_attn/modules/`, `flash_attn/models/`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    subgraph OPS["ops: fused primitives"]
        FD["fused_dense.py<br/>FusedDense, ColumnParallelLinear, RowParallelLinear"]
        LN["layer_norm.py / rms_norm.py"]
        AC["activations.py"]
    end
    subgraph LAYERS["layers: small building blocks"]
        RO["rotary.py<br/>RotaryEmbedding, apply_rotary_emb"]
        PE["patch_embed.py"]
    end
    subgraph MODULES["modules: transformer parts"]
        MHA["mha.py<br/>MHA, SelfAttention, CrossAttention, ParallelMHA"]
        BLK["block.py<br/>Block, ParallelBlock"]
        MLP["mlp.py<br/>Mlp, GatedMlp, Parallel*"]
        EMB["embedding.py<br/>GPT2Embeddings, BertEmbeddings, VocabParallel"]
    end
    subgraph MODELS["models: example networks"]
        GPT["gpt.py"]
        BERT["bert.py"]
        VIT["vit.py"]
        ARCH["llama, falcon, bigcode, baichuan, btlm, gptj, gpt_neox, opt"]
    end
    OPS --> LAYERS
    LAYERS --> MODULES
    MODULES --> MODELS
    MHA --> API["the attention front ends of §01"]
```

The package is stacked like a small framework: fused primitive, layer, transformer module, example model. Attention is one module in the stack, not the whole stack.

## What this part does

The kernel directories are about how attention runs fast. These directories are about using it:

- **`ops/`**: fused CUDA and Triton primitives: dense linear layers with tensor parallel, layer norm and RMS norm, activation functions.
- **`layers/`**: rotary embeddings and patch embedding.
- **`modules/`**: the transformer parts: an attention module (self, cross, flash, parallel), a residual block, MLPs, embeddings.
- **`models/`**: complete example networks (GPT, BERT, ViT) and checkpoint remapping for many published architectures (LLaMA, Falcon, BigCode, Baichuan, BTLM, GPT-J, GPT-NeoX, OPT).

The models are demonstrations and test beds for the kernels, not a supported model zoo.

## File map

| Path | Lines | What it does |
|---|---|---|
| `modules/mha.py` | 993 | `FlashSelfAttention`, `FlashCrossAttention`, `SelfAttention`, `CrossAttention`, `_update_kv_cache`, `MHA`, `ParallelMHA`, `get_alibi_slopes` |
| `modules/block.py` | 397 | `Block`, `ParallelBlock`: pre-norm residual block with drop path |
| `modules/mlp.py` | 191 | `Mlp`, `ParallelMLP`, `GatedMlp`, `ParallelGatedMlp` |
| `modules/embedding.py` | 216 | `GPT2Embeddings`, `BertEmbeddings`, `VocabParallelEmbedding`, `ColumnParallelEmbedding`, `ParallelGPT2Embeddings` |
| `layers/rotary.py` | 482 | `RotaryEmbedding`, `apply_rotary_emb_torch`, `rotate_half` |
| `layers/patch_embed.py` | 67 | ViT patch embedding |
| `ops/fused_dense.py` | 688 | `FusedDenseFunc`, `ColumnParallelLinear`, `RowParallelLinear` |
| `ops/layer_norm.py` | 800 | CUDA layer norm with dropout and residual |
| `ops/rms_norm.py` | 174 | RMS norm |
| `ops/activations.py` | 135 | Fused activation forward and backward |
| `models/gpt.py` | 1,080 | `GPTModel`, `GPTLMHeadModel`, `create_*` factories, tensor-parallel state dict sharding and merging, HF/Megatron remap |
| `models/bert.py` | 764 | `BertModel`, `BertForPreTraining`, `BertEncoder`, `BertPooler`, prediction heads, remap |
| `models/vit.py` | 373 | `VisionTransformer`, patch embedding, `vit_base_patch16_224` |
| `models/llama.py` | 422 | `remap_state_dict_meta_llama`, `remap_state_dict_hf_llama`, `config_from_*_checkpoint`, `llama_config_to_gpt2_config` |
| `models/{baichuan,bigcode,btlm,falcon,gptj,gpt_neox,opt}.py` | 102-233 each | Config and state-dict mapping per architecture |

## How it works, step by step

### 1. ops: the fused primitives

`fused_dense.py` is a fused linear layer that wraps a compiled `fused_dense_lib` extension (inspired by Apex, as its header says) so that matmul, bias, activation, and optionally residual and tensor-parallel communication run as one kernel. It defines `FusedDenseFunc` and the tensor-parallel `ColumnParallelLinear` and `RowParallelLinear`. The forward optionally all-gathers the input first, for sequence-parallel tensor parallelism.

`layer_norm.py` and `rms_norm.py` are fused norm implementations with dropout and residual. `activations.py` provides the fused activation forward and backward (`gelu_bwd`, `relu_bwd`, `sqrelu_bwd`, `sqrelu_fwd`).

These modules import the compiled extensions at module load and fall back to Triton or PyTorch when unavailable. That is why a plain `pip install` can work without every optional extension: the imports are wrapped in `try/except ImportError`, and the fallback is chosen at import time.

### 2. layers: rotary and patch embedding

`rotary.py` has `RotaryEmbedding`, a `torch.nn.Module` that caches cosine and sine tables and applies rotary embeddings to Q and K, plus the pure-Torch `apply_rotary_emb_torch` and `rotate_half` helpers. It supports interleaved and non-interleaved layouts and dispatches to the Triton `apply_rotary` when it can. `patch_embed.py` is the ViT patch projection.

### 3. modules: the attention module

`mha.py` is the center of this section. It defines:

| Class | Role |
|---|---|
| `FlashSelfAttention` | Self-attention through the FlashAttention kernels, with causal, window, ALiBi, softcap and dropout options. |
| `FlashCrossAttention` | The same for Q from one sequence and K/V from another. |
| `SelfAttention` | The plain PyTorch attention with the same options, used as a reference or fallback. |
| `CrossAttention` | The plain PyTorch cross-attention. |
| `MHA` | The full multi-head attention: QKV projection, optional rotary embedding, the attention core, the output projection, dropout. |
| `ParallelMHA` | The tensor-parallel version of `MHA`. |

`MHA` decides at construction whether it can use the flash path (`_use_flash_attn`), applies ALiBi slopes (`get_alibi_slopes`), builds the rotary embedding, and holds the KV cache. `_update_kv_cache(kv, inference_params, layer_idx)` is the cache update used during generation. The class docstrings explain the layout assumptions and the supported feature combinations.

### 4. modules: the block, the MLP, the embeddings

`Block` is the standard pre-norm transformer layer: residual, norm, mixer (attention), norm, MLP, with dropout on both residuals and optional drop-path (stochastic depth). `ParallelBlock` is the tensor-parallel version. `Mlp`, `GatedMlp` (the gated variant used by LLaMA-style models) and their parallel versions are the feed-forward parts. `embedding.py` holds GPT-2 and BERT embeddings and the vocab-parallel and column-parallel embedding variants.

### 5. models: GPT as the reference

`models/gpt.py` is the most complete example:

- Factory functions `create_mixer_cls`, `create_mlp_cls` and `create_block` turn a config into the right module classes.
- `GPTPreTrainedModel` and `GPTModel` assemble embeddings, blocks and a final norm.
- `GPTLMHeadModel` adds the language-model head and inherits `GenerationMixin` from §11.
- `shard_state_dict_tp` and `combine_state_dicts_tp` split and merge weights for tensor parallelism.
- `remap_state_dict_hf_gpt2` and `remap_state_dict_megatron` convert foreign checkpoints.
- `_init_weights` initializes.

`models/bert.py` and `models/vit.py` follow the same pattern for an encoder and a vision transformer. `models/llama.py` and friends exist mostly for the remapping functions: they convert a HuggingFace or Meta checkpoint into this GPT-2-config-shaped state dict, so a LLaMA checkpoint can load into `GPTModel`. `llama_config_to_gpt2_config` is the bridge between the two config vocabularies.

### 6. Why this layer exists at all

The attention kernels only need Q, K and V. But to test them, benchmark them, and show them working, the repo needs a model around them. This stack is that model: small enough to read, complete enough to train and generate, and flexible enough to load real checkpoints. The `FusedDense` and norm ops are also useful in their own right, which is why they ship as part of the package.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `MHA` | `mha.py` | Head counts, head dim, QKV and output projections, rotary, causal/window, ALiBi slopes, KV cache, dropout |
| `FlashSelfAttention` / `FlashCrossAttention` | `mha.py` | Causal, window, ALiBi, softcap, dropout |
| `Block` | `block.py` | Norms, mixer, MLP, residual dropout, drop path, pre-norm flag |
| `RotaryEmbedding` | `layers/rotary.py` | Cos/sin caches, interleaved flag, rotary fraction |
| `FusedDenseFunc` | `ops/fused_dense.py` | Weight, bias, residual return, process group, sequence-parallel flag |
| `GPTModel`, `GPTLMHeadModel` | `models/gpt.py` | Embeddings, blocks, norm, head |
| `BertModel`, `VisionTransformer` | `models/bert.py`, `models/vit.py` | Encoder stacks |

## Pseudocode

Simplified from `MHA.forward`:

```python
def forward(self, x, inference_params=None, **kwargs):
    qkv = self.Wqkv(x)                          # or three separate projections
    if self.rotary_emb is not None:
        qkv = self.rotary_emb(qkv, seqlen_offset=inference_params.seqlen_offset, ...)
    q, k, v = split_qkv(qkv)
    if inference_params is not None:
        k, v = _update_kv_cache((k, v), inference_params, self.layer_idx)
    if self._use_flash_attn:
        out = flash_attn_func(q, k, v, causal=self.causal, window_size=self.window_size, ...)
    else:
        out = self.attn(q, k, v, ...)            # plain PyTorch path
    return self.out_proj(out)
```

Simplified from `Block.forward`:

```python
def forward(self, hidden_states, residual=None, mixer_kwargs=None):
    hidden_states, residual = self.norm1(hidden_states, residual)   # fused dropout + residual + norm if available
    hidden_states = self.mixer(hidden_states, **mixer_kwargs)
    hidden_states = self.drop_path1(self.dropout1(hidden_states))
    hidden_states, residual = self.norm2(hidden_states, residual)
    hidden_states = self.mlp(hidden_states)
    hidden_states = self.drop_path2(self.dropout2(hidden_states))
    return hidden_states, residual
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `causal`, `window_size` | `MHA`, `FlashSelfAttention` | Attention mask. |
| `alibi`, `alibi_slopes` | `MHA` | ALiBi bias. |
| `rotary_emb_dim`, `rotary_emb_interleaved` | `MHA`, `RotaryEmbedding` | Rotary shape and layout. |
| `fused_dropout_add_ln` | `Block` | Use the fused norm path. |
| `prenorm` | `Block` | Pre- or post-norm. |
| `drop_path1/2` | `Block` | Stochastic depth. |
| `sequence_parallel` | `ColumnParallelLinear`, `RowParallelLinear` | All-gather inside the linear. |
| `process_group` | `MHA`, `ParallelMHA`, fused dense | Tensor parallelism. |
| `checkpointing` | models | Gradient checkpointing. |

## How it connects

- **From §01**: `MHA` and the attention modules call the front ends (`flash_attn_func`, `flash_attn_with_kvcache`, …) that this guide's kernel sections start from.
- **From §11**: the Triton fused ops (norm, rotary, cross entropy, linear, MLP) are the fallback and training counterparts of `ops/`.
- **From §12**: block sparsity is a public API feature, so a module could pass the metadata through, though the example models do not use it.
- **To §14**: this is the top of the source tree; §14 maps everything.

## Not confirmed

- The example models were not run or trained. Their role as demonstrations comes from the code structure and the README.
- Several ops import compiled extensions that may not be present in every install; the fallbacks depend on the build.
- The remapping functions were not checked against real checkpoints.
