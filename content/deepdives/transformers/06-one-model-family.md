# 06. One model family end to end: Qwen3 and Qwen3-MoE

> Scope: `src/transformers/models/qwen3/` (`configuration_qwen3.py`, `modeling_qwen3.py`, `modular_qwen3.py`, `__init__.py`) and `src/transformers/models/qwen3_moe/` (`configuration_qwen3_moe.py`, `modeling_qwen3_moe.py`, `modular_qwen3_moe.py`, `__init__.py`), plus `utils/modular_model_converter.py` and `docs/source/en/modular_transformers.md` as a map. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    MOD_D["modular_qwen3.py"] --> CONV["utils/modular_model_converter.py"]
    MOD_M["modular_qwen3_moe.py"] --> CONV
    CONV --> MODEL_D["modeling_qwen3.py"]
    CONV --> MODEL_M["modeling_qwen3_moe.py"]
    CONFIG_D["Qwen3Config"] --> MODEL_D
    CONFIG_M["Qwen3MoeConfig"] --> MODEL_M
    MODEL_D --> BASE_D["Qwen3Model"]
    MODEL_D --> LM_D["Qwen3ForCausalLM"]
    MODEL_M --> BASE_M["Qwen3MoeModel"]
    MODEL_M --> LM_M["Qwen3MoeForCausalLM"]
    BASE_D --> LAYER_D["Qwen3DecoderLayer"]
    LAYER_D --> ATT_D["Qwen3Attention"]
    LAYER_D --> MLP_D["Qwen3MLP"]
    BASE_M --> LAYER_M["Qwen3MoeDecoderLayer"]
    LAYER_M --> MOE["Qwen3MoeSparseMoeBlock"]
    MOE --> ROUTER["Qwen3MoeTopKRouter"]
    MOE --> EXPERTS["Qwen3MoeExperts"]
    INIT["models/__init__.py"] --> AUTO["AutoModelForCausalLM"]
    LM_D --> AUTO
    LM_M --> AUTO
```

- Qwen3 is a decoder-only language model. It turns token ids into hidden states, then into logits.
- Qwen3-MoE is the same family with a sparse feed-forward network. A router sends each token to a few experts.
- Both folders are written in modular style. `modular_*.py` is the source; `modeling_*.py` is generated from it.
- Both folders are exposed by `models/__init__.py` and by the Auto classes.
- This section follows the generated code first, then the generator that made it.

## What this part does

This part covers one model family from top to bottom. The family has two members in the repo: the dense Qwen3 model and the sparse Qwen3-MoE model. Both are text-only causal language models. They read a sequence of token ids and predict the next token at every position.

What goes in:

- `input_ids` `[batch, seq]` or `inputs_embeds` `[batch, seq, hidden]`. Exactly one is required; `Qwen3Model.forward` raises `ValueError` otherwise.
- An optional `attention_mask` `[batch, seq]`: 1 keeps a token, 0 hides it.
- An optional `position_ids`, an optional `cache`, and optional `labels` for the loss.

What comes out:

- From the base model: `BaseModelOutputWithPast` or `MoeModelOutputWithPast`. Both hold `last_hidden_state` `[batch, seq, hidden]` and an optional `cache`.
- From the LM head: `CausalLMOutputWithPast` or `MoeCausalLMOutputWithPast`. These add `logits` `[batch, seq, vocab]`, an optional `loss`, and for MoE `aux_loss` and `router_logits`.

The real entry points are `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM` in the two modeling files. Most users reach them through `AutoModelForCausalLM.from_pretrained(...)`, and then call `model.generate(...)`. The generation loop itself is not in this family. It comes from `GenerationMixin`, and §09 covers it.

The family shows two styles at once. Qwen3 is a dense transformer built from Llama and Qwen2 pieces. Qwen3-MoE keeps the attention and replaces the MLP with a router and experts. Both use modular transformers: a short file defines the model, and a generator writes the long one.

## File map

| path | what it does |
|---|---|
| `src/transformers/models/qwen3/configuration_qwen3.py` | Defines `Qwen3Config` with all dense fields, defaults, `__post_init__` and the tensor/pipeline parallel plans. |
| `src/transformers/models/qwen3/modular_qwen3.py` | Source of truth for the dense model. It imports parent classes and defines only the differences. |
| `src/transformers/models/qwen3/modeling_qwen3.py` | Generated file with `Qwen3RMSNorm`, `Qwen3MLP`, `Qwen3RotaryEmbedding`, `Qwen3Attention`, `Qwen3DecoderLayer`, `Qwen3PreTrainedModel`, `Qwen3Model`, `Qwen3ForCausalLM` and the task heads. |
| `src/transformers/models/qwen3/__init__.py` | Lazy package entry. It exports the names from the configuration and modeling modules. |
| `src/transformers/models/qwen3_moe/configuration_qwen3_moe.py` | Defines `Qwen3MoeConfig`: dense fields plus the MoE fields and the expert-parallel plan. |
| `src/transformers/models/qwen3_moe/modular_qwen3_moe.py` | Source of truth for the MoE model. It reuses Qwen2-MoE, Mixtral, Llama and Qwen3 classes. |
| `src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` | Generated file with the MoE attention, router, experts, sparse block, decoder layer, model, auxiliary loss and causal LM head. |
| `src/transformers/models/qwen3_moe/__init__.py` | Lazy package entry for the MoE folder. |
| `utils/modular_model_converter.py` | The generator. It reads a `modular_*.py` file and writes standalone modeling files. |
| `utils/check_modular_conversion.py` | CI check. It regenerates the files and fails if they differ from the checked-in ones. |
| `docs/source/en/modular_transformers.md` | The written guide to the modular workflow. |
| `src/transformers/models/__init__.py` | Imports every model folder, including `from .qwen3 import *` and `from .qwen3_moe import *`. |
| `src/transformers/models/auto/auto_mappings.py` | Generated mapping from `model_type` to config class: `qwen3` to `Qwen3Config`, `qwen3_moe` to `Qwen3MoeConfig`. |
| `src/transformers/models/auto/modeling_auto.py` | Maps `qwen3` and `qwen3_moe` to their model, causal LM, classification and QA classes. |
| `src/transformers/models/auto/tokenization_auto.py` | Maps both model types to `Qwen2Tokenizer`. |
| `docs/source/en/model_doc/qwen3.md` | The documentation page for the dense family, generated with `[[autodoc]]` blocks. |
| `docs/source/en/model_doc/qwen3_moe.md` | The documentation page for the MoE family. |

## How it works, step by step

### The per-model folder and the lazy package

Every model folder in `src/transformers/models/` follows the same pattern. At minimum it has an `__init__.py`, a configuration file, and a modeling file. If the model uses modular transformers, it also has a `modular_<name>.py`. Extra files appear when the model needs them: `tokenization_<name>.py`, `processing_<name>.py`, `image_processing_<name>.py`, `video_processing_<name>.py`. The Qwen3 folders have no tokenizer file. `tokenization_auto.py` maps them to `Qwen2Tokenizer` instead.

Each file has one job:

- `configuration_<name>.py` holds one `@strict` dataclass that inherits `PreTrainedConfig`. It declares `model_type`, the fields with defaults, an optional `__post_init__`, and the parallel plans.
- `modeling_<name>.py` holds the PyTorch modules and the `__all__` list. In this family it is generated.
- `modular_<name>.py` holds the short hand-written source. It imports classes from other model folders and defines only the new or changed parts.
- `__init__.py` is a lazy package. `TYPE_CHECKING` imports the submodules; at runtime it becomes `_LazyModule(__name__, _file, define_import_structure(_file), module_spec=__spec__)`, so a class loads on first use.

`src/transformers/models/__init__.py` follows the same pattern one level up. Inside `TYPE_CHECKING` it has `from .qwen3 import *` and `from .qwen3_moe import *`. At runtime it builds one `_LazyModule` for the whole models package with `define_import_structure(__file__)`. The file header says it is auto-generated by `python utils/check_inits.py --fix_and_overwrite`. Nothing in it is written by hand.

The rule for a folder's public surface is simple: whatever appears in a submodule's `__all__` becomes importable from the folder, and then from `transformers`. For Qwen3 the modeling `__all__` lists `Qwen3ForCausalLM`, `Qwen3ForQuestionAnswering`, `Qwen3PreTrainedModel`, `Qwen3Model`, `Qwen3ForSequenceClassification` and `Qwen3ForTokenClassification`.

### Qwen3Config: what each field controls

`Qwen3Config` is decorated with `@auto_docstring(checkpoint="Qwen/Qwen3-8B")` and `@strict`. The `@strict` decorator comes from `huggingface_hub.dataclasses` and rejects unknown keyword arguments at creation time. The fields are class-level annotations with defaults, so the class behaves like a dataclass.

The defaults describe a large dense model: 151936 tokens, 4096 wide, 32 layers, 32 heads, head_dim 128, and a 22016-wide MLP.

The most interesting logic is in `__post_init__`:

```python
self.sliding_window = self.sliding_window if self.use_sliding_window else None
if self.num_key_value_heads is None:
    self.num_key_value_heads = self.num_attention_heads
if self.layer_types is None:
    self.layer_types = [
        "sliding_attention"
        if self.sliding_window is not None and i >= self.max_window_layers
        else "full_attention"
        for i in range(self.num_hidden_layers)
    ]
super().__post_init__(**kwargs)
```

With the default `use_sliding_window=False`, `sliding_window=4096` is discarded and every layer is `"full_attention"`. If it is True, `max_window_layers=28` means layers 0 to 27 use full attention and layers 28 to 31 use sliding-window attention: the sliding layers are the last ones. `super().__post_init__` then runs the base logic: dtype, `attn_implementation` and RoPE standardization (§01).

RoPE parameters are not plain fields. `rope_parameters` defaults to `None`, and `Qwen3RotaryEmbedding` reads `config.rope_parameters["rope_type"]` and `["rope_theta"]`. The base class fills these from `RotaryEmbeddingConfigMixin` in `modeling_rope_utils.py`: `convert_rope_params_to_dict` inserts `rope_theta` from `default_theta` (10000.0), and `standardize_rope_params` inserts `rope_type="default"`. A checkpoint may instead carry a dict with `rope_type="yarn"`, `"llama3"`, `"longrope"` or another registered type. Then `Qwen3RotaryEmbedding.__init__` looks the init function up in `ROPE_INIT_FUNCTIONS`.

`base_model_tp_plan` shards q, k, v and gate/up `"colwise"`, o_proj and down_proj `"rowwise"`, and replicates q_norm/k_norm with a gradient all-reduce. `base_model_pp_plan` maps `embed_tokens`, `layers` and `norm` to pipeline stages. §02 and §14 cover execution.

### The modular source and the generator

For Qwen3 the source of truth is `modular_qwen3.py`, not `modeling_qwen3.py`. The first six lines of `modeling_qwen3.py` are a warning that says the file was automatically generated from the modular file and must not be edited by hand. `modular_qwen3.py` is 158 lines. `modeling_qwen3.py` is 518 lines. For the MoE pair the numbers are 195 and 688. The same rule holds: edit the modular file.

`configuration_qwen3.py` is different. It has no auto-generated header and no modular counterpart. The config is written by hand and used by the modular file.

The generator is `utils/modular_model_converter.py`. It works on syntax trees with `libcst`, so it keeps comments and formatting, and it runs `ruff` on the result. The flow is:

1. `convert_modular_file(modular_file)` reads the file and parses it with `cst.parse_module`.
2. `ModularFileMapper(module, model_name, source_library).visit(...)` walks it. `visit_ImportFrom` records every class imported from another modeling file, loads that source with `get_module_source_and_tree_from_name`, and stores it in `model_specific_modules`.
3. In `leave_Module`, each imported modeling file is renamed with `ReplaceNameTransformer`: `Llama` and `Qwen2` become `Qwen3`, and so do the lowercase forms. `merge_model_specific_imports` then connects the modular definitions to the renamed code.
4. `create_modules()` handles each class. `get_class_node_and_dependencies` finds the single model-specific base class, then `replace_class_node` builds the merged class.
5. `replace_class_node` starts from the parent's methods and class attributes. A method redefined in modular replaces the parent's version. New methods are appended. Docstrings and decorators are merged by priority. Calls to `super()` are replaced by the parent code with `ReplaceSuperCallTransformer`.
6. Dependencies of the merged class are pulled in recursively with `find_all_dependencies`, and imports are written per output file with `get_needed_imports`.
7. `save_modeling_files` writes `modeling_qwen3.py` and runs `run_ruff`.

One inherited example: `modular_qwen3.py` has `class Qwen3RMSNorm(LlamaRMSNorm): pass`. The generated `Qwen3RMSNorm` is a complete class with `__init__`, `forward` and `extra_repr`, copied from `LlamaRMSNorm` and renamed. `Qwen3MLP(GemmaMLP)` and `Qwen3RotaryEmbedding(LlamaRotaryEmbedding)` work the same way.

One overridden example: `Qwen3Attention(LlamaAttention)` defines its own `__init__` and `forward`. Its `__init__` sets `self.layer_type` first, calls `super().__init__(config, layer_idx)`, then adds `self.q_norm`, `self.k_norm` and `self.sliding_window`. In the generated class, the `super()` call is gone: the file contains the full projection setup from `LlamaAttention.__init__` followed by the three new lines. Its `forward` is a full override, close to Llama's but with the q/k RMSNorm and the `sliding_window` argument.

The converter also emits classes the modular file never names. `Qwen3Model` and `Qwen3PreTrainedModel` appear in `modeling_qwen3.py` because `Qwen2ForCausalLM` depends on `Qwen2Model` and `Qwen2PreTrainedModel`, and every dependency is renamed and written out.

The CI check is `utils/check_modular_conversion.py`. It calls the same `convert_modular_file` and compares the result with the checked-in file using `difflib`. It fails on any difference, and `--fix_and_overwrite` rewrites the file. `docs/source/en/modular_transformers.md` is the user-facing explanation of the whole workflow.

### Qwen3Attention: a Llama attention with q/k norm

`Qwen3Attention` sits in `modeling_qwen3.py`. It is a multi-head self-attention with rotary position embeddings and a per-head RMSNorm on queries and keys.

Its `__init__` sets:

- `head_dim`: `config.head_dim` if present, else `hidden_size // num_attention_heads`. For dense defaults this is 128.
- `num_key_value_groups`: `num_attention_heads // num_key_value_heads`. For dense defaults this is 1.
- `scaling`: `head_dim ** -0.5`.
- `attention_dropout`: from config, default 0.0.
- Four projections, all without bias by default (`attention_bias=False`):
  - `q_proj`: `Linear(hidden_size, num_attention_heads * head_dim)`
  - `k_proj`: `Linear(hidden_size, num_key_value_heads * head_dim)`
  - `v_proj`: `Linear(hidden_size, num_key_value_heads * head_dim)`
  - `o_proj`: `Linear(num_attention_heads * head_dim, hidden_size)`
- `q_norm` and `k_norm`: `Qwen3RMSNorm(head_dim, eps=rms_norm_eps)`. The comment in the code notes that the norm is applied only on the head dimension. Its weight has `head_dim` entries, not `hidden_size`.

`forward` takes `hidden_states [B, S, H]`, `position_embeddings` (a `cos`/`sin` pair), `attention_mask`, `cache` and extra kwargs. It does:

1. `input_shape = hidden_states.shape[:-1]` → `[B, S]`.
2. `hidden_shape = (*input_shape, -1, head_dim)` → `[B, S, -1, head_dim]`.
3. `query_states = q_norm(q_proj(x).view(hidden_shape)).transpose(1, 2)` → `[B, heads, S, head_dim]`.
4. `key_states` and `value_states` the same way, with `kv_heads` instead of `heads` → `[B, kv_heads, S, head_dim]`.
5. `apply_rotary_pos_emb(q, k, cos, sin)`. `cos` and `sin` have shape `[1, S, head_dim]` and are unsqueezed on dimension 1, so they broadcast over batch and heads.
6. If a cache is given, `cache.update(k, v, layer_idx)` appends the new keys and values and returns the full ones, `[B, kv_heads, S_total, head_dim]`.
7. `ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation, eager_attention_forward)` picks the attention function. The default fallback is the local `eager_attention_forward`.
8. The interface is called with `dropout=0.0` in eval or `attention_dropout` in training, `scaling`, `sliding_window` and the extra kwargs. It returns `attn_output` and `attn_weights`.
9. `attn_output.reshape(*input_shape, -1)` goes back to `[B, S, heads * head_dim]`, and `o_proj` returns `[B, S, H]`.

The eager implementation shows the math: `repeat_kv` expands K/V to `heads`, then `attn_weights = Q @ K^T * scaling`, plus the additive mask, softmax in float32, dropout, and `@ V`. The mask is already additive: 0 for allowed positions, a very negative value for blocked ones. §05 covers masks and backends.

With dense defaults all four projections map 4096 to 4096, because `num_key_value_heads` equals `num_attention_heads`. With fewer KV heads, K/V are smaller and `repeat_kv` expands them in the eager path.

### Qwen3MLP and Qwen3DecoderLayer: the pre-norm block

`Qwen3MLP` is a gated feed-forward network. It has `gate_proj: Linear(H, I)`, `up_proj: Linear(H, I)` and `down_proj: Linear(I, H)`, all without bias. `act_fn` is `ACT2FN[config.hidden_act]`, which is SiLU by default. Its forward is:

```python
down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

This is the SwiGLU pattern: the gate branch is activated and multiplied element-wise with the up branch. With defaults, `H=4096` and `I=22016`.

`Qwen3DecoderLayer` inherits `GradientCheckpointingLayer` from `modeling_layers.py`. It holds `self_attn`, `mlp`, `input_layernorm` and `post_attention_layernorm`. Both norms are `Qwen3RMSNorm(hidden_size, eps=rms_norm_eps)`.

Its forward is a pre-norm residual block:

```python
residual = hidden_states
hidden_states = self.input_layernorm(hidden_states)
hidden_states, _ = self.self_attn(hidden_states, attention_mask=..., cache=..., ...)
hidden_states = residual + hidden_states

residual = hidden_states
hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = self.mlp(hidden_states)
hidden_states = residual + hidden_states
```

So the norm runs before each sub-layer, and the residual carries the unnormalized input around it. There is no dropout between blocks. Only the attention dropout inside `Qwen3Attention` remains, and it is 0 in eval. `GradientCheckpointingLayer` wraps the forward for gradient checkpointing.

### Qwen3Model: embeddings, masks, cache and the layer loop

`Qwen3Model` is the base model without a task head. Its constructor builds:

- `embed_tokens`: `nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)`.
- `layers`: a `ModuleList` of `num_hidden_layers` decoder layers.
- `norm`: a final `Qwen3RMSNorm(hidden_size, eps=rms_norm_eps)`.
- `rotary_emb`: one `Qwen3RotaryEmbedding` for the whole model.
- `has_sliding_layers`: `"sliding_attention" in config.layer_types`.

The forward is decorated with `merge_with_config_defaults`, `capture_outputs`, `auto_docstring` and `deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")`. The steps are:

1. Check that exactly one of `input_ids` and `inputs_embeds` is given.
2. `inputs_embeds = self.embed_tokens(input_ids)` when needed.
3. If `use_cache` is true and no cache was passed, create `DynamicCache(config=self.config)`.
4. Build `position_ids` if absent: `arange(seq_len) + past_seen_tokens`, then `unsqueeze(0)` → `[1, S]`. `past_seen_tokens` is `cache.get_seq_length()`.
5. Build the masks. If `attention_mask` is already a dict, use it as is (generation may prepare it). Otherwise build `causal_mask_mapping = {"full_attention": create_causal_mask(...)}`, and add `"sliding_attention": create_sliding_window_causal_mask(...)` when `has_sliding_layers`.
6. Compute `position_embeddings = self.rotary_emb(hidden_states, position_ids)` once.
7. For each layer `i`, call the layer with `attention_mask=causal_mask_mapping[config.layer_types[i]]`.
8. Apply the final `norm`.
9. Return `BaseModelOutputWithPast(last_hidden_state=..., cache=cache if use_cache else None)`.

`create_causal_mask` is in `masking_utils.py` (§05), `DynamicCache` in `cache_utils.py` (§11), and `capture_outputs` fills `hidden_states` and `attentions` on demand (§02).

The main path looks like this:

```mermaid
flowchart LR
    IN["input_ids or inputs_embeds"] --> EMB["Qwen3Model.embed_tokens"]
    EMB --> PREP["position_ids, masks, rotary_emb"]
    PREP --> LAYER["Qwen3DecoderLayer"]
    LAYER --> LN1["input_layernorm"]
    LN1 --> ATT["Qwen3Attention"]
    ATT --> QKV["q, k, v projections"]
    QKV --> QKN["q_norm and k_norm"]
    QKN --> ROPE["apply_rotary_pos_emb"]
    ROPE --> CACHE["cache.update"]
    CACHE --> IFACE["ALL_ATTENTION_FUNCTIONS interface"]
    IFACE --> OPROJ["o_proj"]
    OPROJ --> RES1["residual add"]
    RES1 --> LN2["post_attention_layernorm"]
    LN2 --> MLP["Qwen3MLP"]
    MLP --> RES2["residual add"]
    RES2 --> NEXT{"more layers?"}
    NEXT -->|"yes"| LAYER
    NEXT -->|"no"| NORM["final RMSNorm"]
    NORM --> HEAD["lm_head"]
    HEAD --> OUT["logits or loss"]
```

### Qwen3ForCausalLM: the head and the loss

`Qwen3ForCausalLM` wraps `Qwen3Model` and adds `lm_head = nn.Linear(hidden_size, vocab_size, bias=False)`. It also declares `_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}`, `_tp_plan`, `_pp_plan` and `_fsdp_plan`.

Its forward is decorated with `can_return_tuple`, so with `return_dict=False` the output becomes a plain tuple. It does:

1. `outputs = self.model(...)`.
2. `hidden_states = outputs.last_hidden_state`.
3. `hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)`. An integer keeps the last N positions; 0 keeps all. Generation can pass 1, since only the last position is needed.
4. `logits = self.lm_head(hidden_states)` → `[B, S_kept, vocab]`.
5. If `labels` are given, `loss = self.loss_function(logits=logits, labels=labels, vocab_size=config.vocab_size, **kwargs)`.
6. Return `CausalLMOutputWithPast(loss, logits, cache, hidden_states, attentions)`.

`self.loss_function` is a property on `PreTrainedModel` in `modeling_utils.py`. It reads `self.loss_type`, looks it up in `LOSS_MAPPING`, and falls back to `ForCausalLM` with a warning. `ForCausalLM` maps to `ForCausalLMLoss` in `src/transformers/loss/loss_utils.py`, which does:

```python
logits = logits.float()
labels = nn.functional.pad(labels, (0, 1), value=ignore_index)  # ignore_index = -100
shift_labels = labels[..., 1:].contiguous()
logits = logits.view(-1, vocab_size)
shift_labels = shift_labels.view(-1)
loss = fixed_cross_entropy(logits, shift_labels, num_items_in_batch, ignore_index)
```

The shift is the point: position `t` predicts token `t+1`. The right pad keeps the length, and the last label is dropped. `-100` targets are ignored. `fixed_cross_entropy` uses a mean, or a sum divided by `num_items_in_batch` when the Trainer passes it (§12).

### Outputs and the meaning of use_cache

The output classes come from `modeling_outputs.py`. They are dataclasses built on `ModelOutput`:

| class | fields | returned by |
|---|---|---|
| `BaseModelOutputWithPast` | `last_hidden_state`, `cache`, `hidden_states`, `attentions` | `Qwen3Model` |
| `CausalLMOutputWithPast` | `loss`, `logits`, `cache`, `hidden_states`, `attentions` | `Qwen3ForCausalLM` |
| `MoeModelOutputWithPast` | the base fields plus `router_logits` | `Qwen3MoeModel` |
| `MoeCausalLMOutputWithPast` | the LM fields plus `aux_loss` and `router_logits` | `Qwen3MoeForCausalLM` |

`cache` is the new name for `past_key_values`. The `deprecate_kwarg` decorator accepts the old name and warns.

`use_cache` changes four things:

- It creates a `DynamicCache` when none is passed.
- Its length feeds `position_ids` and the mask creation, so the new tokens get the right positions.
- In attention, `cache.update` appends the new K/V and returns the full tensors. Without a cache, each step would recompute the whole prefix.
- It decides whether the cache is returned. `Qwen3Model` returns `cache if use_cache else None`. `Qwen3MoeModel`, which comes from `MixtralModel`, returns `cache` unconditionally, though the cache is only created when `use_cache` is true.

`merge_with_config_defaults` fills `use_cache` from `config.use_cache` (default True) when the caller does not pass it. It also warns and turns the cache off under gradient checkpointing, since the cache would be written twice during recomputation.

### Class attributes: no_split, compile, tied weights, init

`Qwen3PreTrainedModel` and `Qwen3MoePreTrainedModel` set the flags that the base `PreTrainedModel` reads:

- `base_model_prefix = "model"`. The QA head overrides it to `"transformer"` for backward compatibility.
- `supports_gradient_checkpointing = True`.
- `_no_split_modules = ["Qwen3DecoderLayer"]` and `["Qwen3MoeDecoderLayer"]`. These are the module classes that must stay on one device when a model is sharded across devices.
- `_supports_flash_attn`, `_supports_sdpa`, `_supports_flex_attn` and `_supports_attention_backend` are all True. So `attn_implementation` can select eager, SDPA, flash attention or flex attention (§05).
- `_can_compile_fullgraph = True`. This declares that the model can be compiled as one graph by `torch.compile`.
- `_can_record_outputs` maps output names to the modules whose outputs are captured: `hidden_states` to the decoder layer, `attentions` to the attention, and for MoE `router_logits` to `Qwen3MoeTopKRouter` with index 0.

Tied embeddings: `tie_word_embeddings` defaults to False. `_tied_weights_keys` still names the pair `lm_head.weight` / `model.embed_tokens.weight`, so tying can be turned on. The FSDP plan keeps `lm_head` as a full weight.

Weight init: the dense pre-trained class defines no `_init_weights`, so the generic `PreTrainedModel._init_weights` initializes `nn.Linear` and `nn.Embedding` with a normal distribution of std `initializer_range` (0.02). The MoE class adds one for its custom parameter holders:

```python
if isinstance(module, Qwen3MoeExperts):
    init.normal_(module.gate_up_proj, mean=0.0, std=std)
    init.normal_(module.down_proj, mean=0.0, std=std)
elif isinstance(module, Qwen3MoeTopKRouter):
    init.normal_(module.weight, mean=0.0, std=std)
```

The generic rule skips them because they are raw `nn.Parameter` tensors, not `nn.Linear` layers.

### Qwen3-MoE: a router, 128 experts and a load-balancing loss

`Qwen3MoeConfig` adds these fields to the dense set:

- `num_experts=128`, with `attribute_map = {"num_experts": "num_local_experts"}`. The public name is stored as `num_local_experts`, for Mixtral-style checkpoints. `PreTrainedConfig.__getattribute__` and `__setattr__` translate.
- `num_experts_per_tok=8`, `moe_intermediate_size=768` and `decoder_sparse_step=1`: the top-k, the expert width, and how often a MoE layer appears.
- `mlp_only_layers=None` becomes `[]`. Those layer indices always use a dense MLP.
- `norm_topk_prob=False`: whether to renormalize the top-k weights.
- `output_router_logits=False` and `router_aux_loss_coef=0.001`: return the router logits, and weight the auxiliary loss.

Its shape defaults are different from the dense model: `hidden_size=2048`, `num_hidden_layers=24`, `num_attention_heads=32`, `num_key_value_heads=4`, and no `head_dim` field, so `head_dim` falls back to `2048 // 32 = 64`. The example checkpoint in the docstring is `Qwen/Qwen3-MoE-15B-A2B`, and the config docstring also mentions `Qwen/Qwen3-30B-A3B-Base`.

Attention is shared with the dense model: `class Qwen3MoeAttention(Qwen3Attention)`, which the modular file calls the main difference from Qwen2-MoE. Its `__init__` calls the dense init, deletes `self.layer_type` (no per-layer types here), and sets `self.sliding_window = getattr(config, "sliding_window", None)`. The generated class is standalone but keeps the Qwen3 q_norm and k_norm.

The decoder layer chooses its feed-forward per layer:

```python
if (layer_idx not in config.mlp_only_layers) and (
    config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
):
    self.mlp = Qwen3MoeSparseMoeBlock(config)
else:
    self.mlp = Qwen3MoeMLP(config, intermediate_size=config.intermediate_size)
```

With the defaults every layer is sparse. The rest of the layer is the same pre-norm residual block as the dense one.

The router is `Qwen3MoeTopKRouter`. It holds `weight` of shape `[num_experts, hidden_dim]`. Its forward:

1. Reshape the input to `[tokens, H]`.
2. `router_logits = F.linear(hidden_states, self.weight)` → `[tokens, num_experts]`.
3. `router_probs = softmax(router_logits, dtype=float32, dim=-1)`.
4. `router_top_value, router_indices = torch.topk(router_probs, top_k, dim=-1)` → `[tokens, 8]`.
5. If `norm_topk_prob`, divide by the sum over the top-k. Otherwise the weights are the raw softmax values, which sum to less than 1.
6. Cast the weights back to the logits dtype. Return `(router_logits, router_scores, router_indices)`.

The experts are `Qwen3MoeExperts`. The experts are stored in two big parameter tensors: `gate_up_proj` of shape `[E, 2 * I, H]` and `down_proj` of shape `[E, H, I]`. With defaults that is `[128, 1536, 2048]` and `[128, 2048, 768]`. The first holds the gate and up matrices of every expert, concatenated. The second holds every down matrix. The class is decorated with `@use_experts_implementation`, so `config._experts_implementation` can dispatch the forward to another backend, such as a grouped GEMM, instead of the eager loop.

The eager forward is a loop over experts that were selected at least once:

1. `expert_mask = one_hot(top_k_index, num_classes=num_experts + 1).permute(2, 1, 0)` → `[E+1, k, tokens]`.
2. `expert_hit` is the list of experts with a non-zero count.
3. For each expert, `top_k_pos, token_idx = torch.where(expert_mask[expert_idx])`.
4. Gather those tokens, run `linear(x, gate_up_proj[e])`, and `chunk(2, dim=-1)` into gate and up.
5. `act(gate) * up`, then `linear(..., down_proj[e])`.
6. Multiply by the routing weight of that token and that top-k position.
7. `index_add_` the result into the output.

So a token's final vector is the weighted sum of its selected experts. Only 8 of 128 experts run per token, and each expert reads only the tokens that chose it. With defaults the expert weights hold about 604 million parameters per layer (403M in `gate_up_proj`, 201M in `down_proj`), and a token touches one sixteenth of them.

`Qwen3MoeSparseMoeBlock` glues the two together: flatten to `[B*S, H]`, run the gate, run the experts, reshape back to `[B, S, H]`. Unlike `Qwen2MoeSparseMoeBlock`, it has no shared expert and no shared-expert gate.

The routing picture:

```mermaid
flowchart TD
    X["hidden_states B S H"] --> FLAT["view to tokens N H"]
    FLAT --> GATE["Qwen3MoeTopKRouter"]
    GATE --> LOGITS["router_logits N E"]
    LOGITS --> SOFT["softmax in float32"]
    SOFT --> TOPK["topk with k experts per token"]
    TOPK --> NORMQ{"norm_topk_prob"}
    NORMQ -->|"true"| RENORM["divide by top-k sum"]
    NORMQ -->|"false"| RAW["keep softmax values"]
    RENORM --> SEL["weights and expert indices"]
    RAW --> SEL
    SEL --> EXP["Qwen3MoeExperts"]
    EXP --> MASK["one hot expert mask"]
    MASK --> GATHER["gather tokens of one expert"]
    GATHER --> GU["gate_up_proj then chunk"]
    GU --> ACT["activation gate times up"]
    ACT --> DOWN["down_proj"]
    DOWN --> SCALE["multiply by routing weight"]
    SCALE --> ADD["index_add_ into output"]
    ADD -->|"next expert"| GATHER
    ADD --> BACK["reshape to B S H"]
```

`Qwen3MoeModel` comes from `MixtralModel`. It builds the embedding, the 24 decoder layers, a final RMSNorm and one rotary embedding. Its forward differs in two ways: it picks one mask function for all layers (`create_causal_mask` if `config.sliding_window is None`, else the sliding-window one), and it returns `MoeModelOutputWithPast`, which adds `router_logits` when captured.

`Qwen3MoeForCausalLM` comes from `MixtralForCausalLM` and overrides the forward. It calls the model, slices, projects with `lm_head`, computes the causal loss, then adds the load-balancing loss:

```python
aux_loss = load_balancing_loss_func(
    outputs.router_logits, self.num_experts, self.num_experts_per_tok, attention_mask
)
if labels is not None:
    loss += self.router_aux_loss_coef * aux_loss.to(loss.device)
```

`load_balancing_loss_func` is defined in the MoE modeling file, copied from Mixtral. For every layer it takes the router logits `[tokens, E]`, computes the softmax, and takes the top-k indices. It counts how many tokens chose each expert (`tokens_per_expert`) and sums each expert's routing probabilities (`router_prob_per_expert`). Both are averaged over the number of rows. Then:

```
loss = num_experts * sum(tokens_per_expert * router_prob_per_expert)
```

This is the Switch Transformer auxiliary loss. It is smallest when tokens are spread evenly over experts. Padding tokens are left out of both sums when `attention_mask` is given; the test `test_load_balancing_loss` checks that.

The dense MLP has one set of weights for every token. The MoE block has 128 expert copies and applies 8 to each token, chosen by the router, and it adds a training loss. Its config carries `base_model_ep_plan` for expert parallelism: `grouped_gemm` for the expert projections and `ep_dispatch_experts` for the experts module.

### Auto mappings and what a new family must add

The Auto classes connect a `model_type` string to Python classes. `auto_mappings.py` is generated from each config's `model_type`, so it contains `("qwen3", "Qwen3Config")` and `("qwen3_moe", "Qwen3MoeConfig")`. `modeling_auto.py` maps `("qwen3", "Qwen3Model")` and `("qwen3_moe", "Qwen3MoeModel")` for the base model, `("qwen3", "Qwen3ForCausalLM")` and `("qwen3_moe", "Qwen3MoeForCausalLM")` for the LM head, and entries for sequence classification, token classification and question answering. `tokenization_auto.py` maps both to `Qwen2Tokenizer`. §04 explains how the Auto classes resolve these entries.

So a new family must add:

1. A folder `src/transformers/models/<name>/` with an `__init__.py` that exports through `__all__`.
2. A config class with a unique `model_type`, in `configuration_<name>.py`.
3. A `modular_<name>.py` (or a hand-written `modeling_<name>.py`), then the generated modeling file.
4. Regenerated `models/__init__.py` and auto mappings, with `python utils/check_inits.py --fix_and_overwrite` and `python utils/check_auto.py --fix_and_overwrite`.
5. Tests in `tests/models/<name>/`.
6. A doc page in `docs/source/en/model_doc/` and an entry in its table of contents.
7. A checkpoint conversion mapping in `conversion_mapping.py` if the checkpoint weight names differ from the new model. §03 covers that file.

## Key data structures

The dense config fields that matter:

| field | type | default | where the model reads it |
|---|---|---|---|
| `vocab_size` | int | 151936 | `embed_tokens`, `lm_head`, loss |
| `hidden_size` | int | 4096 | every projection and norm |
| `intermediate_size` | int | 22016 | `Qwen3MLP` |
| `num_hidden_layers` | int | 32 | `layers` list, loop bound, `layer_types` |
| `num_attention_heads` | int | 32 | `q_proj`, `o_proj`, `num_key_value_groups` |
| `num_key_value_heads` | int | 32 | `k_proj`, `v_proj`, `num_key_value_groups` |
| `head_dim` | int | 128 | q/k/v reshape, `q_norm`, `k_norm`, `scaling` |
| `hidden_act` | str | `"silu"` | `ACT2FN` in `Qwen3MLP` |
| `max_position_embeddings` | int | 32768 | RoPE buffers and scaling |
| `rms_norm_eps` | float | 1e-6 | every `Qwen3RMSNorm` |
| `rope_parameters` | dict or None | None | `Qwen3RotaryEmbedding` |
| `attention_bias` | bool | False | q/k/v/o `Linear` bias |
| `attention_dropout` | float | 0.0 | dropout in the attention interface |
| `use_sliding_window` | bool | False | `__post_init__` |
| `sliding_window` | int or None | 4096 | per-layer attention and mask (None when unused) |
| `max_window_layers` | int | 28 | `__post_init__` builds `layer_types` |
| `layer_types` | list of str or None | None | attention `layer_type`, mask choice per layer |
| `use_cache` | bool | True | `merge_with_config_defaults` |
| `tie_word_embeddings` | bool | False | `post_init` weight tying |
| `pad_token_id`, `bos_token_id`, `eos_token_id` | int or None | None | embedding padding, masks, generation |

The fields that `Qwen3MoeConfig` adds or changes:

| field | type | default | where the model reads it |
|---|---|---|---|
| `num_experts` (stored as `num_local_experts`) | int | 128 | experts, decoder layer, LM head, aux loss |
| `num_experts_per_tok` | int | 8 | router `top_k`, aux loss |
| `moe_intermediate_size` | int | 768 | expert weight shapes |
| `intermediate_size` | int | 6144 | dense fallback `Qwen3MoeMLP` |
| `decoder_sparse_step` | int | 1 | which layers are sparse |
| `mlp_only_layers` | list of int or None | None (becomes `[]`) | layers forced to dense |
| `norm_topk_prob` | bool | False | router weight normalization |
| `output_router_logits` | bool | False | capture of router logits |
| `router_aux_loss_coef` | float | 0.001 | scale of the auxiliary loss |
| `hidden_size` | int | 2048 | as in dense |
| `num_hidden_layers` | int | 24 | as in dense |
| `num_attention_heads` | int | 32 | as in dense |
| `num_key_value_heads` | int | 4 | as in dense, here GQA |
| `attribute_map` | dict | `{"num_experts": "num_local_experts"}` | attribute aliasing |

The main classes:

| class | file | main fields | role |
|---|---|---|---|
| `Qwen3Config` | `configuration_qwen3.py` | fields above | dense configuration |
| `Qwen3MLP` | `modeling_qwen3.py` | `gate_proj`, `up_proj`, `down_proj`, `act_fn` | SwiGLU feed-forward |
| `Qwen3RotaryEmbedding` | `modeling_qwen3.py` | `inv_freq`, `original_inv_freq`, `attention_scaling` | RoPE cos/sin |
| `Qwen3Attention` | `modeling_qwen3.py` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`, `head_dim`, `scaling`, `num_key_value_groups` | self-attention |
| `Qwen3DecoderLayer` | `modeling_qwen3.py` | `self_attn`, `mlp`, `input_layernorm`, `post_attention_layernorm` | one pre-norm block |
| `Qwen3Model` | `modeling_qwen3.py` | `embed_tokens`, `layers`, `norm`, `rotary_emb`, `has_sliding_layers` | base model |
| `Qwen3ForCausalLM` | `modeling_qwen3.py` | `model`, `lm_head`, `vocab_size` | causal LM head |
| `Qwen3MoeConfig` | `configuration_qwen3_moe.py` | dense fields plus MoE fields | MoE configuration |
| `Qwen3MoeAttention` | `modeling_qwen3_moe.py` | as `Qwen3Attention`, plus `sliding_window` | self-attention |
| `Qwen3MoeMLP` | `modeling_qwen3_moe.py` | `gate_proj`, `up_proj`, `down_proj` | dense fallback |
| `Qwen3MoeTopKRouter` | `modeling_qwen3_moe.py` | `weight`, `top_k`, `num_experts`, `norm_topk_prob` | expert selection |
| `Qwen3MoeExperts` | `modeling_qwen3_moe.py` | `gate_up_proj`, `down_proj`, `act_fn` | expert weights |
| `Qwen3MoeSparseMoeBlock` | `modeling_qwen3_moe.py` | `experts`, `gate` | sparse feed-forward |
| `Qwen3MoeDecoderLayer` | `modeling_qwen3_moe.py` | `self_attn`, `mlp`, two norms | one MoE block |
| `Qwen3MoeModel` | `modeling_qwen3_moe.py` | embedding, layers, norm, rotary | base model |
| `Qwen3MoeForCausalLM` | `modeling_qwen3_moe.py` | `model`, `lm_head`, `num_experts`, `num_experts_per_tok`, `router_aux_loss_coef` | MoE causal LM head |

## Pseudocode

Simplified dense forward path. It is not the real code, only the shape of it.

```python
# Simplified from Qwen3Model, Qwen3DecoderLayer and Qwen3Attention
def model_forward(input_ids, attention_mask=None, cache=None, use_cache=None):
    x = embed_tokens(input_ids)                    # [B, S, H]
    if use_cache and cache is None:
        cache = DynamicCache(config)

    past = cache.get_seq_length() if cache is not None else 0
    position_ids = arange(S) + past                # [S]
    position_ids = position_ids.unsqueeze(0)       # [1, S]

    masks = {"full_attention": create_causal_mask(config, x, attention_mask, cache, position_ids)}
    if has_sliding_layers:
        masks["sliding_attention"] = create_sliding_window_causal_mask(
            config, x, attention_mask, cache, position_ids
        )

    cos, sin = rotary_emb(x, position_ids)         # [1, S, head_dim] each
    for i, layer in enumerate(layers):
        x = layer(x, attention_mask=masks[layer_types[i]],
                  position_embeddings=(cos, sin), position_ids=position_ids,
                  cache=cache, use_cache=use_cache)
    return BaseModelOutputWithPast(last_hidden_state=norm(x),
                                   cache=cache if use_cache else None)

# Attention: q/k norm, RoPE, cache, interface
def attn_forward(x, position_embeddings, attention_mask, cache):
    B, S, _ = x.shape
    q = q_norm(q_proj(x).view(B, S, heads, head_dim)).transpose(1, 2)      # [B, heads, S, d]
    k = k_norm(k_proj(x).view(B, S, kv_heads, head_dim)).transpose(1, 2)   # [B, kv, S, d]
    v = v_proj(x).view(B, S, kv_heads, head_dim).transpose(1, 2)           # [B, kv, S, d]

    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)     # broadcast over B and heads
    if cache is not None:
        k, v = cache.update(k, v, layer_idx)         # [B, kv, S_total, d]

    fn = ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation,
                                              eager_attention_forward)
    out, weights = fn(self, q, k, v, attention_mask, scaling=head_dim ** -0.5,
                      sliding_window=sliding_window, dropout=attention_dropout)
    return o_proj(out.reshape(B, S, -1)), weights
```

Simplified MoE routing and expert mixing:

```python
# Simplified from Qwen3MoeSparseMoeBlock, Qwen3MoeTopKRouter and Qwen3MoeExperts
def sparse_block_forward(x):                     # [B, S, H]
    tokens = x.view(-1, H)                        # [N, H]
    _, weights, indices = gate(tokens)
    out = experts(tokens, indices, weights)
    return out.view(B, S, H)

def gate(tokens):
    logits = F.linear(tokens, weight)             # [N, E]
    probs = softmax(logits, dim=-1, dtype=float32)
    top_v, top_i = topk(probs, k=top_k, dim=-1)   # [N, k]
    if norm_topk_prob:
        top_v = top_v / top_v.sum(dim=-1, keepdim=True)
    return logits, top_v.to(logits.dtype), top_i

def experts(tokens, indices, weights):
    out = zeros_like(tokens)
    mask = one_hot(indices, num_classes=E + 1).permute(2, 1, 0)   # [E+1, k, N]
    for e in (mask.sum(dim=(-1, -2)) > 0).nonzero():
        if e == E:
            continue
        k_pos, tok = where(mask[e])
        h = tokens[tok]                                          # [n_e, H]
        gate, up = linear(h, gate_up_proj[e]).chunk(2, dim=-1)    # [n_e, I] each
        h = linear(act(gate) * up, down_proj[e])                  # [n_e, H]
        out.index_add_(0, tok, h * weights[tok, k_pos, None])
    return out
```

## Knobs

| knob | default | what it changes | read at |
|---|---|---|---|
| `head_dim` | 128 (dense), derived 64 (MoE) | per-head width | reshape, norms, scaling |
| `intermediate_size` | 22016 (dense), 6144 (MoE) | MLP width | `Qwen3MLP`, dense fallback |
| `rope_parameters` | None | RoPE type and theta | `Qwen3RotaryEmbedding` |
| `attention_bias` | False | bias in q/k/v/o | four `Linear` layers |
| `attention_dropout` | 0.0 | dropout on attention weights | attention interface |
| `use_sliding_window` | False | turns sliding attention on | `__post_init__` |
| `sliding_window` | 4096 | window size when on | attention, mask |
| `max_window_layers` | 28 | first layers that stay full | `__post_init__` |
| `layer_types` | None (built) | per-layer mask and window | model loop, attention |
| `use_cache` | True | KV cache on/off | `merge_with_config_defaults`, model |
| `tie_word_embeddings` | False | share input and output embedding | `post_init` |
| `attn_implementation` | eager or backend default | attention backend | `ALL_ATTENTION_FUNCTIONS.get_interface` |
| `num_experts` | 128 | expert count | experts, router, aux loss |
| `num_experts_per_tok` | 8 | top-k | router, aux loss |
| `moe_intermediate_size` | 768 | expert width | expert parameters |
| `decoder_sparse_step` | 1 | MoE layer frequency | decoder layer |
| `mlp_only_layers` | [] | layers forced dense | decoder layer |
| `norm_topk_prob` | False | renormalize top-k weights | router |
| `output_router_logits` | False | return router logits | `capture_outputs` |
| `router_aux_loss_coef` | 0.001 | auxiliary loss weight | `Qwen3MoeForCausalLM` |
| `experts_implementation` | None | expert backend | `@use_experts_implementation` |
| `logits_to_keep` | 0 (all) | slices hidden states before `lm_head` | both LM heads |
| `labels` | None | turns on the loss | both LM heads |
| `use_kernels` | False | swaps in Hub kernels when available | `@use_kernel_forward_from_hub`, `@use_kernelized_func` |

No environment variable is read by the Qwen3 or Qwen3-MoE code itself. The knobs arrive as constructor arguments, config fields or `from_pretrained` flags.

## How it connects

What this family gets from other subsystems:

- From §01: `PreTrainedConfig`, the lazy `_LazyModule` package pattern, `auto_docstring`, `@strict`, and the RoPE standardization.
- From §02: `PreTrainedModel`, `post_init`, the `loss_function` property, `_can_record_outputs` and `capture_outputs`, and `GradientCheckpointingLayer`.
- From §03: `from_pretrained`, checkpoint loading, and `conversion_mapping.py` when weight names differ.
- From §04: `AutoConfig`, `AutoModelForCausalLM` and the other Auto classes.
- From §05: `ALL_ATTENTION_FUNCTIONS`, `eager_attention_forward` conventions, `create_causal_mask` and `create_sliding_window_causal_mask`.
- From §07: `Qwen2Tokenizer`, since the family has no tokenizer of its own.
- From §09 and §10: `GenerationMixin` and `generate()`.
- From §11: `DynamicCache` and the `Cache` interface used by `cache.update`.
- From §12: the Trainer, `labels`, and `num_items_in_batch` for the loss.
- From §13: quantization, device placement, and the Hub kernels behind the decorators.

What it gives back:

- Two reference implementations of a modern decoder. Many other models import these classes in their modular files, for example `qwen3_next`, `qwen3_vl`, `qwen3_5`, `lfm2_moe`, `ernie4_5_moe` and `mellum`.
- A worked example of modular transformers that other model folders copy.
- The base for the wider Qwen3 family, such as the VL, Omni and Next variants, each in its own folder.

## Not confirmed

- Why `Qwen3MoeExperts.forward` builds its one-hot mask with `num_experts + 1` classes and then skips index `num_experts`. The code does this, but the extra bucket's purpose is not documented.
- The exact runtime value of `rope_parameters` after `Qwen3Config.__post_init__`. I derived it from `convert_rope_params_to_dict` and `standardize_rope_params` in `modeling_rope_utils.py`, but I could not execute it: this environment has Python 3.10, and this commit requires Python 3.11.
- Whether the default `Qwen3Config` and `Qwen3MoeConfig` values exactly match any released checkpoint. The docstrings name `Qwen/Qwen3-8B`, `Qwen/Qwen3-MoE-15B-A2B` and `Qwen/Qwen3-30B-A3B-Base`, but I did not compare with their `config.json` files.
- The real checkpoint weight names and contents. I only read the code and the conversion mapping.
- Why Qwen3-MoE uses one mask function for all layers while dense Qwen3 keeps per-layer `layer_types`. The code shows the difference, not the design reason.
- Any speed gain from `_can_compile_fullgraph` or the Hub kernels. I did not benchmark them.
