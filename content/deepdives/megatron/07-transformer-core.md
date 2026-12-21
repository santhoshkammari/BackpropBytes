# 07. The transformer core: block, layer, attention, MLP

> Scope: `megatron/core/transformer/` (`transformer_block.py`, `transformer_layer.py`, `attention.py`, `dot_product_attention.py`, `mlp.py`, `module.py`, `spec_utils.py`, `transformer_config.py`, `qkv_layout.py`, `transformer_layer_mixins.py`, `residual_connection.py`, `multi_token_prediction.py`), `megatron/core/models/gpt/gpt_model.py`, `gpt_layer_specs.py`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    T["tokens [s, b]"] --> E["LanguageModelEmbedding: word + position"]
    E --> D["TransformerBlock: N layers on this PP stage"]
    D --> L["TransformerLayer"]
    L --> A["SelfAttention: linear_qkv, core_attention, linear_proj"]
    A --> R1["residual + bias dropout add"]
    R1 --> N2["pre_mlp_layernorm"]
    N2 --> M["MLP: linear_fc1, activation, linear_fc2"]
    M --> R2["residual + bias dropout add"]
    R2 -->|"next layer"| L
    D --> FL["final_layernorm"]
    FL --> O["output layer: LM head + loss"]
    D --> MTP["optional MultiTokenPredictionBlock"]
```

The transformer core is the stack between "tokens" and "logits". It is built from small pieces that the config and the *spec* choose at run time. A spec says which class fills each slot (attention, MLP, norms, residual connection). That is why one codebase can build GPT, MoE, MLA, hybrid Mamba, and multimodal models.

## What this part does

**Inputs:** token ids `[s, b]`, position ids, an attention mask (or packed `PackedSeqParams`), and optional context for cross attention.

**Outputs:** hidden states `[s, b, h]` for this pipeline stage, and on the last stage the logits and the loss.

The block owns the layer loop and the pipeline-stage bookkeeping (which global layer numbers this stage has). The layer owns the order of operations inside one transformer layer. Attention owns the QKV projections and calls the attention backend. The MLP owns the feed-forward network.

## File map

| Path | What it is |
| - | - |
| `transformer_block.py` (887 lines) | `TransformerBlock`, `TransformerBlockSubmodules`, `_get_block_submodules()`, `get_num_layers_to_build()`. |
| `transformer_layer.py` (2294 lines) | `TransformerLayer`, `TransformerLayerSubmodules`, mixin-based forward (`_forward_attention`, `_forward_mlp`), layer offsets. |
| `transformer_layer_mixins.py` | Mixins for TE CUDA graphs and hyper-connections. |
| `attention.py` (2571 lines) | `Attention` base, `SelfAttention`, `CrossAttention`, QKV handling, RoPE application, CP group resolution, backend dispatch. |
| `dot_product_attention.py` (290 lines) | `DotProductAttention`: the pure-PyTorch/Megatron core attention (softmax path), used when TE is not used. |
| `mlp.py` | `MLP`: `linear_fc1`, activation, `linear_fc2`, with GLU variants and TP. |
| `module.py` | `MegatronModule`, `GraphableMegatronModule`: base classes with `sharded_state_dict`, `set_input_tensor`, FLOP estimation. |
| `spec_utils.py` | `ModuleSpec`, `build_module()`, `import_module()`. |
| `transformer_config.py` (6082 lines) | `TransformerConfig` and `MLATransformerConfig`: every model knob and its validation. |
| `qkv_layout.py` | Helpers for the memory order of Q, K, V. |
| `residual_connection.py` | Residual variants (plain, wide residual, streamwise). |
| `multi_token_prediction.py` | MTP heads: predict several future tokens per position. |
| `models/gpt/gpt_model.py` | `GPTModel`: embedding + block + output layer + MTP + loss. |
| `models/gpt/gpt_layer_specs.py` | The specs: `get_gpt_layer_with_transformer_engine_spec()`, `get_gpt_layer_local_spec()`, `get_gpt_decoder_block_spec()`. |

## How it works, step by step

### 1. GPTModel: the outer shell

`GPTModel` (`gpt_model.py:92`) is a `LanguageModule`. Its constructor builds:
- `LanguageModelEmbedding`: token embedding (vocab-parallel) plus position embedding, or RoPE applied later.
- `TransformerBlock` (`self.decoder`): the stack of layers on this pipeline stage.
- An output layer: `TELMHeadColumnParallelLinear` (column parallel) with the vocab split over TP.
- Optional `MultiTokenPredictionBlock`.

`forward()` preprocesses the input (embeddings, position ids, attention mask), runs the decoder, and post-processes (final norm, LM head, cross entropy with `labels` if given).

### 2. TransformerBlock: the layer loop

`TransformerBlock` (`transformer_block.py:265`) is built from a `TransformerBlockSubmodules` or a `ModuleSpec`. The constructor:

1. Calls `get_num_layers_to_build(config, vp_stage)` to know how many layers this pipeline stage owns. The split can be even or custom (`--pipeline-model-parallel-layout`, `--encoder-first-pipeline-num-layers`, ...).
2. Computes the layer offset with `get_transformer_layer_offset()`.
3. Builds each layer with `_get_layer(layer_number)`, which clones the spec and passes the right global layer number.

`forward()` (line 520) runs the layers in order. Before them it: unwraps the input, uses `self.input_tensor` if this is not the first stage, makes the tensor viewless, expands it for hyper-connections, sets up the RNG fork for sequence parallel, and enters the FP8 context if the recipe is delayed. After the layers it applies `final_layernorm` if this stage has the last layer.

### 3. TransformerLayer: assembled from mixins

`TransformerLayerSubmodules` (`transformer_layer.py:281`) is a dataclass with one slot per piece:

```python
input_layernorm, self_attention, self_attn_bda, pre_mlp_layernorm,
mlp, mlp_bda, sharded_state_dict_keys_map, ...
```

`_TransformerLayer` (`transformer_layer.py:360`) inherits from `GraphableMegatronModule`, `BaseTransformerLayer` and `TwoStageAttentionLayer`. Its `forward()` (line 1277) is short:

```python
hidden_states, context = self._forward_attention(hidden_states, *args, **kwargs)
output = self._forward_mlp(hidden_states, inference_context, ...)
return output, context
```

`_forward_attention()` runs the input layernorm, the self-attention (or cross-attention), and the residual add (`self_attn_bda` = bias dropout add). `_forward_mlp()` runs the pre-MLP layernorm, the MLP, and the second residual add.

The layernorm can be checkpointed (`CheckpointWithoutOutput`), offloaded, or fused, depending on the config. This is the "residual stream recompute" and fine-grained activation offload machinery (section 13).

### 4. Attention: projections and backend

`Attention` (`attention.py:335`) is abstract. It computes:
- `query_projection_size = kv_channels * num_attention_heads`
- `kv_projection_size = kv_channels * num_query_groups`
- Per-TP-rank head counts. Special case: when `num_query_groups < TP size`, each rank produces one KV head and `num_attention_heads / num_query_groups` query heads (line 425).

`SelfAttention` builds three submodules from its spec:
- `linear_qkv`: one fused projection to Q, K, V. It is column parallel, so heads are split over TP.
- `core_attention`: the attention kernel (`DotProductAttention`, `TEDotProductAttention`, `MLASelfAttention`, or a DSA variant).
- `linear_proj`: row parallel, back to the hidden size.

The QKV tensor is reshaped with `qkv_layout.py` helpers into `[s, b, heads, head_dim]`. RoPE is applied to Q and K before core attention. Then `core_attention` runs and `linear_proj` projects the result.

`DotProductAttention` (`dot_product_attention.py:29`) is the fallback path. It computes `Q @ K^T * scale`, applies the mask and softmax (`FusedScaleMaskSoftmax`), optionally with a sliding window, then `@ V`. It asserts `context_parallel_size == 1` at line 60, because only the Transformer Engine backend supports ring attention (section 06).

The backend choice is a spec decision: `get_gpt_layer_with_transformer_engine_spec()` uses TE modules, `get_gpt_layer_local_spec()` uses the Megatron-only ones.

### 5. MLP

`MLP` (`mlp.py`) has two linears:
- `linear_fc1`: column parallel, often fused with the activation (SwiGLU, GeGLU, squared ReLU, quick GeLU).
- `linear_fc2`: row parallel, back to hidden size.

The activation function is chosen by `config.activation_func` and `config.gated_linear_unit`. The h-to-4h expansion ratio is `ffn_hidden_size`.

### 6. Specs: choosing the pieces

`ModuleSpec` (`spec_utils.py:10`) holds `module` (a class or `(path, name)`), `params`, `submodules`, `metainfo`, and an optional `build_hook`. Calling it runs `build_module()`, which imports the class, resolves the submodules recursively, and constructs the object.

Example from `gpt_layer_specs.py:333`:

```python
ModuleSpec(module=TransformerLayer,
           submodules=get_gpt_layer_with_transformer_engine_submodules(...))
```

A local MLA spec (`:394`) instead fills `self_attention=ModuleSpec(module=MLASelfAttention, submodules=MLASelfAttentionSubmodules(...))`.

Because every piece is a slot, you can replace one without touching the others: a different attention, a different MLP, a different norm.

### 7. TransformerConfig

`TransformerConfig` (`transformer_config.py`) is a dataclass that extends `ModelParallelConfig`. It holds the architecture (`num_layers`, `hidden_size`, `num_attention_heads`, `ffn_hidden_size`), the parallelism degrees, precision flags, MoE settings, attention settings, and validation in `__post_init__`. `MLATransformerConfig` adds MLA-specific fields (`kv_lora_rank`, `qk_head_dim`, ...).

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `GPTModel` | `models/gpt/gpt_model.py:92` | `embedding`, `decoder` (TransformerBlock), `output_layer`, `mtp`, `pre_process`, `post_process`. |
| `TransformerBlock` | `transformer_block.py:265` | `layers` (ModuleList), `num_layers_per_pipeline_rank`, `pre_process`, `post_process`, `vp_stage`, `final_layernorm`, `te_cuda_graph_manager`. |
| `TransformerLayerSubmodules` | `transformer_layer.py:281` | `input_layernorm`, `self_attention`, `self_attn_bda`, `pre_mlp_layernorm`, `mlp`, `mlp_bda`, ... |
| `Attention` | `attention.py:335` | `config`, `layer_number`, `hidden_size_per_attention_head`, `query_projection_size`, `kv_projection_size`, `num_attention_heads_per_partition`, `num_query_groups_per_partition`, `linear_qkv`, `core_attention`, `linear_proj`. |
| `DotProductAttention` | `dot_product_attention.py:29` | `hidden_size_per_partition`, `num_attention_heads_per_partition`, `num_query_groups_per_partition`, `softmax_scale`, `softcap`, `scale_mask_softmax`. |
| `ModuleSpec` | `spec_utils.py:10` | `module`, `params`, `submodules`, `metainfo`, `build_hook`. |

## Pseudocode

Simplified forward of one layer and the block:

```python
# TransformerBlock.forward
h = input_tensor if not pre_process else hidden_states
for layer in self.layers:                 # this pipeline stage's layers
    h, _ = layer(h, attention_mask=..., packed_seq_params=..., ...)
if self.has_final_layernorm_in_this_stage():
    h = self.final_layernorm(h)

# TransformerLayer.forward
residual = hidden_states
x = input_layernorm(hidden_states)
qkv, _ = linear_qkv(x)                     # column parallel: heads split over TP
q, k, v = split_qkv(qkv, qkv_layout)        # [s, b, heads_per_tp, head_dim]
q, k = apply_rope(q, k, rotary_pos_emb)
attn_out = core_attention(q, k, v, attn_mask=..., packed_seq_params=...)
attn_out, _ = linear_proj(attn_out)         # row parallel: all-reduce over TP
h = self_attn_bda(attn_out, residual)       # dropout + residual add
residual = h
x = pre_mlp_layernorm(h)
x, _ = linear_fc1(x)                       # column parallel
x = activation(x)
x, _ = linear_fc2(x)                       # row parallel
h = mlp_bda(x, residual)
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--num-layers`, `--hidden-size`, `--num-attention-heads`, `--num-query-groups`, `--kv-channels`, `--ffn-hidden-size` | `TransformerConfig` | Model shape. |
| `--normalization` | `TransformerConfig.normalization` | LayerNorm or RMSNorm. |
| `--activation-func`, `--gated-linear-unit`, `--swiglu` | `TransformerConfig` | MLP activation. |
| `--position-embedding-type`, `--rotary-percent`, `--rotary-interleaved`, `--yarn-*` | `TransformerConfig` | Position encoding. |
| `--attention-backend` | `TransformerConfig.attention_backend` | Which attention kernel to prefer. |
| `--spec` (in code) / `--transformer-impl` | `gpt_builder` / `gpt_layer_specs` | `local` or `transformer_engine` modules. |
| `--qk-layernorm`, `--qk-l2-norm` | `TransformerConfig` | Normalize Q and K before attention. |
| `--window-size`, `--window-attn-skip-freq` | `TransformerConfig` | Sliding-window attention. |
| `--mtp-num-layers` | `TransformerConfig.mtp_num_layers` | Multi-token prediction heads. |

## How it connects

- **Gets from §02:** `tp`, `cp`, `hcp` groups (through `pg_collection`).
- **Gets from §03:** column/row parallel linears and sequence-parallel mappings.
- **Gets from §06:** `PackedSeqParams`, the CP layout views and the runtime CP group.
- **Gives to §04:** the model is what the pipeline schedule calls through `forward_step`.
- **Gives to §08:** MLA and the experimental attention variants extend `Attention`.
- **Gives to §09:** MoE replaces the MLP slot with `MoELayer`.
- **Gives to §13:** the layer is where recompute, offload and CUDA graph hooks attach.
- **Gives to §12:** every module implements `sharded_state_dict()` for the checkpoint.

## Not confirmed

- The layer has many optional paths (MoE, hyper-connections, wide residual, two-stage attention, MTP). I followed the main forward path; some combinations may order the residual adds differently.
- `TransformerConfig` has thousands of lines of validation. I read the fields used above, not all of it.
