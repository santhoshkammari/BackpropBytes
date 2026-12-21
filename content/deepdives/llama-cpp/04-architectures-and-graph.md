# 04. Model architectures and graph building

> Scope: `src/models/` (198 files), `src/llama-arch.{cpp,h}`, `src/llama-model.{h,cpp}`, `src/llama-graph.{cpp,h}`, `src/llama-hparams.{cpp,h}`, `src/llama-cparams.*`. Source: llama.cpp commit 6a72ead.

## In one picture

llama.cpp runs many model families with one engine. It reads the architecture name from the GGUF file. It maps that name to a C++ class in `src/models/`. The class reads the hyperparameters and the weight tensors. Later, the class builds a ggml computation graph for each batch of tokens.

The graph is not executed in this code. `llm_graph_context` only adds nodes to a `ggml_cgraph`. `llama_context` passes that graph to `ggml_backend_sched`, and the scheduler runs it on the CPU and GPU backends.

```mermaid
flowchart LR
    GGUF["GGUF metadata and tensors"] --> ARCH["llama-arch tables: arch, kv and tensor names"]
    ARCH --> FACTORY["llama_model_create and llama_model_mapping"]
    FACTORY --> MODEL["per-architecture class, for example llama_model_llama"]
    MODEL --> HPARAMS["llama_hparams"]
    MODEL --> LAYERS["llama_layer weights"]
    HPARAMS --> GRAPH["llm_graph_context subclass"]
    LAYERS --> GRAPH
    CPARAMS["llama_cparams from the context"] --> GRAPH
    GRAPH --> RESULT["llm_graph_result: one ggml cgraph"]
    RESULT --> SCHED["ggml_backend_sched"]
    SCHED --> COMPUTE["backend compute"]
```

The rest of this section explains each box in the diagram, from left to right.

## What this part does

This part joins three concerns.

- **Model description.** `llama_hparams` holds the shape of the model: layers, heads, embedding size, experts, rope settings. `llama_layer` holds the pointers to the weight tensors of one layer. `llama_model` owns them.
- **Model identity.** `llm_arch` is an enum with one value per supported architecture. `LLM_ARCH_NAMES` maps each value to the GGUF name, such as `"llama"`. `llama_model_mapping` maps each value to a concrete C++ class.
- **Graph construction.** `llm_graph_context` is the base class of every per-architecture graph builder. It has helpers for the common pieces: embeddings, positions, normalization, QKV, rope, attention, feed-forward, MoE, recurrent state. Each architecture writes only its own layer order.

A model file is read once, at load time. A graph is built many times, once per microbatch (`ubatch`). The weights stay in `llama_model`. The graph only records operations on them.

## File map

`src/models/` contains 198 files: 197 `.cpp` files plus `models.h`. The `.cpp` files hold 54,004 lines in total. Each `.cpp` file usually defines one architecture class. The smallest are a few lines, the largest is `qwen4exp.cpp` with 1,870 lines.

| File | Lines | Role |
| --- | ---: | --- |
| `src/llama-arch.h` | 1,078 | Enums `llm_arch`, `llm_kv`, `llm_tensor`, `llm_type`. Helpers `LLM_KV`, `LLM_TN_IMPL`, architecture predicates. |
| `src/llama-arch.cpp` | 1,726 | Name tables and lookups: `LLM_ARCH_NAMES`, `LLM_KV_NAMES`, `LLM_TENSOR_NAMES`, `LLM_TENSOR_INFOS`, `llm_arch_from_string`, `llm_arch_name`, `llm_arch_is_recurrent`, `llm_arch_is_hybrid`. |
| `src/llama-model.h` | 1,230 | `llama_layer`, `llama_model`, `llama_model_base`, `llama_model_params`. |
| `src/llama-model.cpp` | 4,008 | Factory `llama_model_mapping`, `load_hparams`, `load_tensors`, `create_tensor`, `create_memory`, `build_graph`, rope type switch. |
| `src/models/models.h` | 3,803 | Declares 189 `llama_model_*` classes and their nested graph classes. |
| `src/models/*.cpp` | 54,004 | Per-architecture `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph`, and the graph constructor. |
| `src/llama-graph.h` | 1,645 | `llm_graph_params`, `llm_graph_result`, `llm_graph_context`, and 30 `llm_graph_input_*` classes. |
| `src/llama-graph.cpp` | 4,993 | The shared graph helpers, 62 `llm_graph_context::build_*` functions and 8 `build_attn` overloads. |
| `src/llama-hparams.h` | 620 | `llama_hparams` and its inline limits. |
| `src/llama-hparams.cpp` | 381 | Derived sizes and per-layer getters. |
| `src/llama-cparams.h` | 81 | `llama_cparams`: the runtime context settings. |
| `src/llama-cparams.cpp` | 5 | Small helper code for the context parameters. |

## How it works, step by step

### 1. Registration: from GGUF name to architecture enum

The GGUF file stores the architecture name in the key `general.architecture`. The `llama_model_loader` constructor reads it with `get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false)`. It then builds its key helper: `llm_kv = LLM_KV(llm_arch_from_string(arch_name))` (`llama-model-loader.cpp`).

`llm_arch_from_string` is a small loop in `llama-arch.cpp`. It walks `LLM_ARCH_NAMES` and returns the enum value whose string matches. If no entry matches, it returns `LLM_ARCH_UNKNOWN`.

`LLM_ARCH_NAMES` has 192 entries: 191 real architectures plus `LLM_ARCH_UNKNOWN`, whose name is `"(unknown)"`. An entry looks like this:

```cpp
{ LLM_ARCH_LLAMA, "llama" },
```

The enum value is the internal id. The string is the public GGUF name. Most code compares enum values, not strings.

The same pattern covers two more name spaces:

- `LLM_KV_NAMES` has 323 entries. Each entry is a metadata key template, for example a template with a `%s` slot for the architecture name. `LLM_KV::operator()` fills the slot from `LLM_ARCH_NAMES.at(arch)` and appends an optional suffix (`llama-arch.cpp`).
- `LLM_TENSOR_NAMES` has 432 entries. Each entry is a tensor name template with `%d` slots for the layer id and the expert id. `LLM_TN_IMPL::str()` formats it and appends an optional suffix.

`LLM_TENSOR_INFOS` maps a tensor id to an `llm_tensor_info` record: the layer role and the ggml operation that usually consumes it. `llm_tensor_info_for` returns that record. `create_tensor` and `llama_model_loader` read its `.op` field to test whether a backend buffer type supports the tensor (`llama-model.cpp`, `llama-model-loader.cpp`). The table does not set the graph shape.

### 2. Registration: from architecture enum to model class

`llama_model_create(llm_arch arch, const llama_model_params & params)` calls `llama_model_mapping(arch, params)` (`llama-model.cpp`). `llama_model_mapping` is one large `switch`. It has 190 `case` labels and 189 `return new llama_model_*` statements. Two labels share one class: `LLM_ARCH_KOLIBRI1` and `LLM_ARCH_BIENENELFE1` both return `llama_model_bienenelfe1`, because `kolibri1` is the old GGUF name.

The `default` branch throws `unsupported model architecture: '<name>'`. One real architecture is in this position today: `LLM_ARCH_GPTJ` is in `LLM_ARCH_NAMES` but has no `case` in the mapping. The rope switch in `llama_model_rope_type` is the only other place in `llama-model.cpp` that mentions it.

`llama_model_create(llama_model_loader & ml, ...)` wraps the mapping. It reads `ml.get_arch()`, throws `unknown model architecture` for `LLM_ARCH_UNKNOWN`, and then calls the enum overload.

There are 189 `llama_model_*` structs in `models.h`, one per `return new` statement. Most architectures therefore have their own class. Some classes are reused, and some classes inherit from another class.

### 3. The class hierarchy in `llama-model.h`

There are three levels.

**`llama_model`** (`llama-model.h`) is the data owner. Important members:

| Member | Meaning |
| --- | --- |
| `type`, `arch`, `name` | Model family id, architecture enum, display name. |
| `llama_hparams hparams` | All shape parameters. |
| `llama_vocab vocab` | Tokenizer and token metadata. |
| `llama_prec_policy prec_policy` | Per-tensor activation precision. |
| `std::vector<llama_layer> layers` | One entry per layer, including NextN layers. |
| `tok_embd`, `output_norm`, `output`, ... | Model-level tensors. |
| `gguf_kv`, `gguf_kv_arr` | Kept GGUF metadata. |
| `devices`, `get_mappings()` | Placement and file mappings. |

It declares the virtual load steps (`load_hparams`, `load_vocab`, `load_stats`, `load_tensors`), `build_graph`, and rope helpers such as `get_rope_params`.

**`llama_model_base : llama_model`** (`llama-model.h`) adds the loading machinery. It holds a `llama_model_loader * ml`, an `LLM_TN tn` (tensor-name helper bound to the architecture), and copies of the `TENSOR_*` flags. It implements:

- `create_tensor`, which asks the loader for one tensor by name and shape.
- `create_tensor_qkv`, which tries a fused QKV tensor first and falls back to separate Q, K and V tensors.
- `create_tensor_gate_up_exps`, which does the same for merged expert tensors.
- `load_swa_pattern`, `nextn_flags`, `load_hparams_hadamard`.
- The shared `load_hparams` and `load_tensors`.

It leaves three pure virtual functions to each architecture: `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph`.

**Per-architecture classes** live in `models.h`. For example:

```cpp
struct llama_model_llama : public llama_model_base {
    llama_model_llama(const llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool embed>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};
```

The nested `graph` class is where the layer loop lives. The template parameter `embed` selects an embedding variant of the same graph. `llama_model_llama_embed : llama_model_llama` reuses both loaders and the graph template, and overrides only `build_arch_graph`.

`llama_layer` is the per-layer weight bundle. It has no logic. It holds raw `ggml_tensor *` members with `nullptr` defaults, grouped by role: norms, attention projections (`wq`, `wk`, `wv`, `wo`, `wqkv`, `wkv_a_mqa`, `wkv_b`, ...), feed-forward weights, expert weights, and SSM or recurrent weights. A model fills only the fields that its architecture uses. The graph reads only those fields.

### 4. Hyperparameters: what `llama_hparams` holds and how GGUF fills it

`llama_hparams` (`llama-hparams.h`) is a plain struct. It uses the `_impl` suffix for members that have a getter with the same name. Example: `n_embd_head_k_full` is a member, and `n_embd_head_k(il)` is a getter.

The main groups are:

| Group | Examples | Notes |
| --- | --- | --- |
| General shape | `n_ctx_train`, `n_embd`, `n_layer_all`, `n_layer_nextn` | Read from `llama.*` keys. |
| Attention | `n_head_arr`, `n_head_kv_arr`, `n_embd_head_k_full`, `n_embd_head_k_swa`, `n_rot_full`, `n_rot_swa` | Arrays have one value per layer. |
| Experts | `n_expert`, `n_expert_used_arr`, `n_expert_groups`, `n_group_used` | MoE routing shape. |
| Per-layer switches | `is_swa_impl`, `is_recr_impl`, `is_indexer_full_impl`, `kv_source_impl` | Bit-like flags stored as `uint32_t`. |
| Rope | `rope_freq_base_train`, `rope_scaling_type_train`, `rope_sections`, `rope_type` | `rope_type` is set after the arch hparams load. |
| Norms and scales | `f_norm_eps`, `f_norm_rms_eps`, `f_attention_scale`, `f_attn_logit_softcapping` | Small floats with per-model meaning. |

The per-layer arrays are sized `LLAMA_MAX_LAYERS`, which is 512. `LLAMA_MAX_EXPERTS` is 1,024. These are hard compile-time limits, not dynamic sizes. The header ends with:

```cpp
static_assert(std::is_trivially_copyable<llama_hparams>::value, "llama_hparams must be trivially copyable");
```

Getters hide the arrays. `n_head_kv(il)` reads one entry. `n_embd_k_gqa(il)` returns `n_embd_head_k(il) * n_head_kv(il)` (`llama-hparams.cpp`). `is_swa(il)` and `is_recr(il)` read the flags and abort when `il` is out of range. `n_layer()` returns the effective number of decoder layers and excludes NextN layers (`llama-hparams.cpp`).

`llama_model_base::load_hparams` (`llama-model.cpp`) does the reading. The order matters:

1. Copy all non-array GGUF metadata into `gguf_kv` as strings.
2. Read general keys: `LLM_KV_CONTEXT_LENGTH`, `LLM_KV_EMBEDDING_LENGTH`, `LLM_KV_BLOCK_COUNT`, `LLM_KV_EXPERT_COUNT`.
3. Initialize the per-layer arrays (`std::fill`, `std::iota`), for example `kv_source_impl` to `0, 1, 2, ...` and `is_recr_impl` from `llm_arch_is_recurrent`.
4. Read array keys with `get_key_or_arr`: feed-forward length, head count, head count KV.
5. Read rope keys and validate them.
6. Read classifier and decision labels.
7. Call the virtual `load_arch_hparams(ml)` for architecture-specific keys.
8. Set `hparams.rope_type = llama_model_rope_type(this)`.

The loader's `get_key` is type-safe. `llama_model_loader::get_key(enum llm_kv kid, T & result, bool required)` converts the enum to a string and looks it up in the GGUF metadata (`llama-model-loader.cpp`). A missing required key throws. Optional keys are read with `required = false`.

### 5. Loading tensors

`llama_model::load_tensors` (`llama-model.cpp`) creates the tensor objects. It sets `this->ml = &ml` first so `create_tensor` can work. It resizes `layers` to `n_layer_all`. Then it calls the virtual `load_arch_tensors(ml)`.

Each architecture writes a flat list of `create_tensor` calls. A Llama layer, for example, does:

```cpp
layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);
layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
```

The `tn` helper builds the full tensor name, such as `blk.0.attn_q.weight`. `create_tensor` then finds the tensor in the GGUF index and creates a matching ggml tensor on the right device. The third argument is a flag mask:

| Flag | Meaning |
| --- | --- |
| `TENSOR_NOT_REQUIRED` | The tensor may be absent. Return `nullptr` if it is. |
| `TENSOR_DUPLICATED` | Point to an existing tensor instead of reading a new copy. |
| `TENSOR_SKIP` | Do not create this tensor. |
| `TENSOR_SKIP_IF_VIRTUAL` | Skip only when the weight is virtual. |
| `TENSOR_ALLOW_RESHAPE` | Permit a shape change. |
| `TENSOR_READ_LAZY` | Read rows on demand instead of the whole tensor. |
| `TENSOR_NO_SCALE` | The weight has no dequantization scale. |

These flags are static constants in `llama_model_loader` (`llama-model-loader.h`) and are copied into `llama_model_base`.

After `load_arch_tensors`, the shared code adds common per-layer tensors. It creates KV-cache scales (`k_cache_s`, `v_cache_s`) only for layers where `hparams.has_kv(i)` is true. Then the optional hook `post_arch_tensors(ml)` runs. The base implementation does nothing (`llama-model.h`). `llama_model_inkling2_loop` overrides it (`models.h`).

### 6. Context and graph: who builds, who executes

`llama_context` (`llama-context.cpp`) is the runtime owner. It holds:

- A copy of `llama_cparams`, which holds `n_ctx`, `n_batch`, `n_ubatch`, `n_seq_max`, `flash_attn`, KV cache types, rope scaling, pooling type, and similar runtime choices.
- The KV cache or recurrent state object, created by `llama_model::create_memory` (`llama-model.cpp`).
- The compute scheduler `ggml_backend_sched_t sched`.
- A reusable `llm_graph_result` object, which owns the compute metadata context, the `ggml_cgraph`, and handles to the output tensors.

The model does not know the context size. The graph receives it through `llm_graph_params`, which holds `const llama_model *`, a copy of `llama_cparams`, a copy of the `llama_ubatch`, the graph type, the scheduler, the memory context, LoRA and control-vector pointers, and the `llm_graph_result *`.

`llm_graph_result` (`llama-graph.h`) is the bridge between building and execution. It owns:

| Member | Meaning |
| --- | --- |
| `ctx_compute` | The ggml context for graph nodes. |
| `gf` | The `ggml_cgraph`. |
| `t_inp_tokens`, `t_inp_embd` | Input tensors. |
| `t_logits`, `t_embd`, `t_embd_pooled`, `t_embd_span` | Output tensors. |
| `t_layer_inp` | Per-layer input tensors. |
| `inputs` | The `llm_graph_input_i` objects, one per input group. |
| `fused_nodes` | Nodes marked as fused operations. |
| `params` | The parameters of the last build, used by `can_reuse`. |

`llm_graph_input_i` is the small interface for input groups. Each input class (`llm_graph_input_attn_kv`, `llm_graph_input_rs`, `llm_graph_input_mem_hybrid`, ...) creates its placeholder tensors during graph building, and fills them from the ubatch later in `set_input`. The graph object stores the input objects in `res->inputs`, so they stay alive as long as the graph.

### 7. The main path: one ubatch becomes one graph

`llama_context::process_ubatch` (`llama-context.cpp`) is the entry point:

1. It applies the memory context with `mctx->apply()`.
2. It builds `llm_graph_params` with `graph_params(res, ubatch, mctx, gtype)`.
3. It asks `res->can_reuse(gparams)`. If the topology is unchanged and the scheduler can reuse its buffers, it keeps the old graph.
4. Otherwise it calls `model.build_graph(gparams)` and then `ggml_backend_sched_alloc_graph(sched, gf)`.
5. It calls `res->set_inputs(&ubatch)` to fill the input tensors.
6. The caller then runs `ggml_backend_sched_graph_compute_async`.

```mermaid
flowchart TD
    A["llama_context::process_ubatch"] --> B["llama_context::graph_params"]
    B --> C{"llm_graph_result::can_reuse"}
    C -->|"yes"| D["keep the previous graph"]
    C -->|"no"| E["llama_model::build_graph"]
    E --> F["build_arch_graph"]
    F --> G["graph constructor: llm_graph_context"]
    G --> H["build_inp_embd, build_inp_pos, build_attn_inp_kv"]
    H --> I["layer loop: build_norm, build_qkv, build_rope, build_attn, build_ffn"]
    I --> J["build_pooling, build_logits, build_sampling"]
    J --> K["llm_graph_result::set_outputs"]
    K --> L["ggml_backend_sched_alloc_graph"]
    L --> M["llm_graph_result::set_inputs"]
    M --> N["ggml_backend_sched_graph_compute_async"]
```

`can_reuse` is a strict comparison. `llm_graph_params::allow_reuse` (`llama-graph.h`) compares the ubatch shape, the number of outputs, the samplers, the model pointer, the graph type and several pointers. Different token values do not matter, because tokens are input data, not graph shape. A different sequence count does matter, because it changes the number of attention streams.

`llama_model::build_graph` (`llama-model.cpp`) is small and fixed:

```cpp
ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);
    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);
    llm->build_logits();
    llm->build_sampling();
    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);
    llm->build_layer_inp_dev();
    llm->build_h_nextn_dev();
    llm->res->set_outputs(params);
    return llm->res->get_gf();
}
```

The architecture supplies only `build_arch_graph`. The common tail is added by the base model. `build_logits` expands the LM head only when `res->t_logits` is set, and it skips it for pooled embeddings (`llama-graph.cpp`).

### 8. Inside `llm_graph_context`: the shared building blocks

The constructor (`llama-graph.cpp`) copies references and scalar values from the params into `const` members. Examples: `hparams`, `cparams`, `ubatch`, `n_layer`, `n_head`, `n_head_kv`, `n_embd_head_k`, `n_expert`. It takes `ctx0` and `gf` from the `llm_graph_result`, and it registers the params with `res->set_params(params)`.

Every helper follows the same pattern: create ggml nodes in `ctx0`, append them to `gf` when needed, call `cb(tensor, "name", il)` for optional debugging, and return the result tensor. The `cb` callback is `llm_graph_context::cb`, which calls `params.cb` when it is set.

The most used helpers are:

| Helper | Function |
| --- | --- |
| `build_inp_embd` | Creates the token and embedding input tensors and the embedding path (token lookup, raw embeddings, or mixed). |
| `build_inp_pos` | Creates the positions input tensor. |
| `build_inp_out_ids` | Creates the index tensor that keeps only output rows. |
| `build_norm` | Applies `LLM_NORM`, `LLM_NORM_RMS` or `LLM_NORM_GROUP`, then an optional weight and bias. |
| `build_qkv` | Computes Q, K and V from either a fused `wqkv` or separate `wq`/`wk`/`wv`, with optional bias and reshape. |
| `build_rope` | Applies rope with the parameters of the layer. |
| `build_attn_mha` | The core attention math, with flash attention or plain matmul. |
| `build_attn` | Overloads that bind an input class to `build_attn_mha`. |
| `build_ffn` | Dense feed-forward, with optional gate, up and down projections. |
| `build_moe_ffn` | Expert routing and expert feed-forward. |
| `build_rs` | Recurrent-state read and write. |
| `build_lora_mm` | Matrix multiply with optional LoRA and weight scale. |

`build_ffn` shows the normal structure. It applies `up` (or keeps `cur` when `up` is null), adds `up_b`, then applies the gate in one of two ways. `LLM_FFN_SEQ` feeds the up result into the gate. `LLM_FFN_PAR` computes the gate from the original input, so the two projections run in parallel. It then applies the activation (`LLM_FFN_SILU`, `LLM_FFN_GELU`, `LLM_FFN_RELU`, ...), multiplies the branches, and applies `down`.

`build_moe_ffn` is longer. It computes router logits from `gate_inp`, applies the gating function (softmax, sigmoid, sqrt-softplus, ...), selects the top `n_expert_used` experts, and runs the expert matrices with `build_lora_mm_id`. Optional parameters handle router-weight normalization (`norm_w`), a weight scale, precomputed probabilities or selected experts, and post-expert normalization (`post_exp_norm`).

### 9. A concrete walk: Llama, from file to graph

This walk follows `LLM_ARCH_LLAMA` through the whole subsystem.

1. **Name.** The GGUF key `general.architecture` is `"llama"`. `llm_arch_from_string` finds `{ LLM_ARCH_LLAMA, "llama" }` in `LLM_ARCH_NAMES`.
2. **Factory.** `llama_model_create` calls `llama_model_mapping`. The case `LLM_ARCH_LLAMA` returns `new llama_model_llama(params)`.
3. **Common hparams.** `llama_model_base::load_hparams` reads `n_embd`, `n_layer_all`, head counts, rope keys and so on.
4. **Arch hparams.** `llama_model_llama::load_arch_hparams` (`models/llama.cpp`) reads the vocabulary size, reads `LLM_KV_ATTENTION_LAYERNORM_RMS_EPS` into `hparams.f_norm_rms_eps`, and sets `type` (for example `LLM_TYPE_7B`) from the layer count. For 80 layers it uses the head counts to choose between `LLM_TYPE_65B` and `LLM_TYPE_70B`.
5. **Tensors.** `llama_model_llama::load_arch_tensors` creates `tok_embd`, `output_norm`, `output` (optional, duplicated from `tok_embd` when absent), and per layer: `attn_norm`, QKV (fused or separate), `wo`, `wo_b`, `ffn_norm`, rope factors, and dense or MoE feed-forward weights.
6. **Graph entry.** `llama_model_llama::build_arch_graph` returns `std::make_unique<graph<false>>(params)`. The embedding variant `llama_model_llama_embed` uses `graph<true>`.
7. **Graph constructor.** `llama_model_llama::graph<embed>::graph` (`models/llama.cpp`) starts with `build_inp_embd(model.tok_embd)`, `build_inp_pos()` and either `build_attn_inp_kv()` or `build_attn_inp_no_cache()`.
8. **Layer loop.** For each layer `il`:
   - Save `inpSA = inpL`.
   - `build_norm(inpL, attn_norm, NULL, LLM_NORM_RMS, il)`.
   - `build_qkv(...)`, then `build_rope(Qcur, inp_pos, il)` and `build_rope(Kcur, inp_pos, il)`.
   - Optional QK norm when `hparams.use_kq_norm` is true.
   - `build_attn(inp_attn, wo, wo_b, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il)`.
   - On the last layer, narrow `cur` and `inpSA` to the output rows.
   - Add the residual: `ffn_inp = cur + inpSA`.
   - `build_norm(ffn_inp, ffn_norm, ...)`, then `build_ffn` or `build_moe_ffn`.
   - Add the second residual, apply `build_cvec`, and set `inpL = cur`.
9. **Output.** `build_norm(cur, output_norm, NULL, LLM_NORM_RMS, -1)` writes `res->t_embd`. For the non-embedding graph, `build_lora_mm(model.output, cur)` writes `res->t_logits`.
10. **Return.** `llama_model::build_graph` adds pooling, logits, sampling and dense output, calls `set_outputs`, and returns `gf`.

The Qwen architecture (`models/qwen.cpp`) follows the same path with two differences. It loads one fused `wqkv` tensor instead of separate Q, K and V tensors. Its graph therefore enters the fused branch of `build_qkv`. Its `build_attn` call passes `wo` and `NULL` for the output bias, and uses `1.0f/sqrtf(n_embd_head)` as the scale directly.

### 10. Attention variants and how they change the graph

Attention is the part that differs most between architectures. `llama_hparams` and the graph helpers keep the differences in data, not in duplicated code.

**GQA and MQA.** The model stores `n_head` query heads and `n_head_kv` key/value heads. `n_head_kv` can be smaller than `n_head` (grouped-query attention) or equal to 1 (multi-query attention). `build_qkv` reshapes K and V to `n_head_kv` heads. `n_embd_k_gqa(il)` and `n_embd_v_gqa(il)` give the KV sizes, and the KV cache uses them. The graph does not repeat K or V. The ggml matmul and flash-attention ops broadcast the smaller KV head count. The exact broadcast rule is inside ggml (not confirmed here).

**Sliding-window attention (SWA).** `hparams.swa_type` is one of `LLAMA_SWA_TYPE_STANDARD`, `CHUNKED`, `SYMMETRIC` or `NONE`. `hparams.is_swa(il)` tells if a layer uses SWA. `llama_hparams::is_masked_swa` (`llama-hparams.h`) computes the mask rule from the positions. The graph inputs carry a separate SWA mask, and models with SWA call `build_attn_inp_kv_iswa()`, whose input class holds two sets of KV indices (`self_k_idxs` and `self_k_idxs_swa` in `llm_graph_input_attn_kv_iswa`). `llama_model::create_memory` then creates a `llama_kv_cache_iswa` instead of a plain KV cache (`create_memory_attn` in `llama-model.cpp`).

**RoPE variants.** `llama_model_rope_type` (`llama-model.cpp`) maps the architecture to `LLAMA_ROPE_TYPE_NONE`, `NORM`, `NEOX`, `MROPE` or `IMROPE`. `get_rope_params` copies the per-layer rope settings into a `llama_rope_params`: rotary dimensions, frequency base and scale, YaRN factors, and optional per-layer factor tensors. `build_rope_impl` (`llama-graph.cpp`) chooses `ggml_rope_multi` for M-RoPE and `ggml_rope_ext` otherwise. A layer with `n_rot == 0` returns unchanged.

**MLA (multi-head latent attention).** DeepSeek-style models compress K and V into a low-rank latent. `llama_hparams` has `n_embd_head_k_mla` and `n_embd_head_v_mla`, and `is_mla()` reports whether the model uses MLA. `models/deepseek2.cpp` loads `wkv_a_mqa` (down-projection plus rope part) and `wkv_b`/`wv_b` (up-projections). In the graph, it computes the compressed KV, splits out the rope part, and passes a `v_mla` tensor to `build_attn`. Inside `build_attn_mha`, after attention, `build_lora_mm(v_mla, kqv)` decompresses the value from MQA back to MHA (`llama-graph.cpp`).

**Hybrid recurrent attention.** Some models mix full attention layers with linear-attention or state-space layers. `hparams.is_recr(il)` marks the recurrent layers. `llm_arch_is_hybrid` and `llm_arch_is_recurrent` in `llama-arch.cpp` classify the architecture. `llama_model::create_memory` creates a `llama_memory_hybrid` instead of a plain KV cache. `qwen3next.cpp` is an example: its graph calls `build_inp_mem_hybrid()`, chooses `build_layer_attn_linear` when `is_recr(il)` is true, and otherwise uses the normal `build_attn`. Recurrent layers read and write their state with `build_rs`.

```mermaid
flowchart TD
    A["layer calls build_attn"] --> B{"input class"}
    B -->|"no cache"| C["llm_graph_input_attn_no_cache"]
    B -->|"kv cache"| D["llm_graph_input_attn_kv"]
    B -->|"kv cache with SWA"| E["llm_graph_input_attn_kv_iswa"]
    B -->|"hybrid"| F["llm_graph_input_mem_hybrid"]
    D --> G["build_attn_mha"]
    E --> G
    F --> H{"hparams.is_recr"}
    H -->|"yes"| I["recurrent path: build_rs"]
    H -->|"no"| G
    G --> J{"cparams.flash_attn"}
    J -->|"yes"| K["ggml_flash_attn_ext"]
    J -->|"no"| L["ggml_mul_mat_ext and softmax"]
    G --> M{"v_mla set"}
    M -->|"yes"| N["extra value projection after attention"]
```

The last decision is inside `build_attn_mha`. Flash attention is used only when `cparams.flash_attn` is true and no dense bias is needed, unless the bias is indexed. The plain path builds `kq = ggml_mul_mat_ext(k, q)`, applies the mask and softmax, and computes `kqv = ggml_mul_mat_ext(v, kq)`. Both paths then permute and reshape the result to the output layout.

## Key data structures

### `llm_graph_params`

| Field | Meaning |
| --- | --- |
| `model` | The model being evaluated. |
| `cparams` | Copy of the runtime context settings. |
| `ubatch` | Copy of the batch, on purpose. |
| `gtype` | Graph type: default, encoder, decoder, MTP, ... |
| `sched`, `backend_cpu` | Execution targets. |
| `cvec`, `loras` | Optional adapters. |
| `mctx` | Memory context for KV or recurrent state. |
| `cross` | Optional cross-attention state. |
| `moe_cache` | Optional MoE cache. |
| `layer_inp_dev`, `h_nextn_dev` | Device buffers for layer inputs and NextN hidden states. |
| `w_scales` | Per-weight scale table. |
| `n_outputs` | Number of output rows. |
| `cb` | Debug or annotation callback. |
| `res` | The result object to fill. |

### `llm_graph_context` (selected members)

| Member | Meaning |
| --- | --- |
| `model`, `hparams`, `cparams`, `ubatch` | References to the inputs. |
| `n_embd`, `n_layer`, `n_head`, `n_head_kv` | Short scalars, copied once. |
| `n_embd_head_k`, `n_embd_k_gqa`, `n_embd_head_v`, `n_embd_v_gqa` | Attention sizes. |
| `n_expert`, `n_expert_used` | MoE sizes. |
| `freq_base`, `freq_scale`, `ext_factor`, `attn_factor`, `beta_fast`, `beta_slow` | Rope scalars. |
| `sched`, `backend_cpu` | Execution targets. |
| `cvec`, `loras`, `mctx`, `cross`, `moe_cache` | Optional inputs. |
| `res` | The graph result. |
| `ctx0`, `gf` | The ggml context and the graph under construction. |

### `llama_layer` (selected groups)

| Group | Members |
| --- | --- |
| Norms | `attn_norm`, `attn_norm_b`, `attn_q_norm`, `attn_k_norm`, `ffn_norm`, `ssm_norm` |
| Attention projections | `wq`, `wk`, `wv`, `wo`, `wqkv`, `wq_a`, `wq_b`, `wkv_a_mqa`, `wkv_b`, `wv_b` |
| Attention biases | `wq_b`, `wk_b`, `wv_b`, `wo_b`, `wqkv_b` |
| Cache scales | `k_cache_s`, `v_cache_s` |
| Dense FFN | `ffn_gate`, `ffn_up`, `ffn_down` and their `_b` biases |
| MoE FFN | `ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, `ffn_gate_shexp` |
| SSM / recurrent | `ssm_a`, `ssm_beta_alpha`, `ssm_conv1d`, `ssm_dt`, state tensors |

Some names serve two roles. For example, `wq_b`, `wk_b` and `wv_b` are bias vectors in some architectures and second-stage MLA projections in others.

## Pseudocode

The following blocks are simplified C++. They keep the order and the names of the real code, but drop error handling and many fields.

### Registration and factory

```cpp
// simplified
llm_arch llm_arch_from_string(const std::string & name) {
    for (const auto & [arch, str] : LLM_ARCH_NAMES) {
        if (str == name) {
            return arch;
        }
    }
    return LLM_ARCH_UNKNOWN;
}

llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_LLAMA:      return new llama_model_llama(params);
        case LLM_ARCH_QWEN:       return new llama_model_qwen(params);
        case LLM_ARCH_KOLIBRI1:   // fall through
        case LLM_ARCH_BIENENELFE1: return new llama_model_bienenelfe1(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }
}
```

### Load order

```cpp
// simplified from llama.cpp: llama_model_load
llama_model_loader ml(metadata, ..., params);
std::unique_ptr<llama_model> model(llama_model_create(ml, params));

model->load_hparams(ml);  // common keys, then load_arch_hparams
model->load_vocab(ml);
model->load_stats(ml);

if (!model->load_tensors(ml)) {  // load_arch_tensors, then post_arch_tensors
    return {-1, nullptr};
}
```

### Build or reuse one graph

```cpp
// simplified from llama_context::process_ubatch
llm_graph_result * res = get_gf_res_prev();
llm_graph_params gparams = graph_params(res, ubatch, mctx, gtype);

if (!graph_reuse_disable && res->can_reuse(gparams)) {
    n_reused++;
} else {
    res->reset();
    gf = model.build_graph(gparams);
    ggml_backend_sched_alloc_graph(sched.get(), gf);
}

res->set_inputs(&ubatch);
// caller: ggml_backend_sched_graph_compute_async(sched.get(), gf)
```

### The Llama layer loop

```cpp
// simplified from llama_model_llama::graph<embed>::graph
ggml_tensor * inpL = build_inp_embd(model.tok_embd);
ggml_tensor * inp_pos = build_inp_pos();
auto * inp_attn = build_attn_inp_kv();

for (int il = 0; il < n_layer; ++il) {
    ggml_tensor * inpSA = inpL;

    ggml_tensor * cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);

    auto [Q, K, V] = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);
    Q = build_rope(Q, inp_pos, il);
    K = build_rope(K, inp_pos, il);

    cur = build_attn(inp_attn, model.layers[il].wo, model.layers[il].wo_b,
                     Q, K, V, nullptr, nullptr, nullptr, kq_scale, il);

    ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
    cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
    cur = build_ffn(cur, model.layers[il].ffn_up,   model.layers[il].ffn_up_b,
                         model.layers[il].ffn_gate, model.layers[il].ffn_gate_b,
                         model.layers[il].ffn_down, model.layers[il].ffn_down_b,
                         NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    inpL = ggml_add(ctx0, cur, ffn_inp);
}

res->t_embd = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
res->t_logits = build_lora_mm(model.output, res->t_embd);
```

### Attention dispatch

```cpp
// simplified from llm_graph_context::build_attn_mha
ggml_tensor * build_attn_mha(q, k, v, kq_mask, ..., v_mla, kq_scale, il) {
    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    if (cparams.flash_attn && no_dense_bias) {
        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, ...);
        if (v_mla) {
            cur = build_lora_mm(v_mla, cur);
        }
    } else {
        ggml_tensor * kq = ggml_mul_mat_ext(ctx0, k, q, k_scale, nullptr);
        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, ...);
        ggml_tensor * kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);
        if (v_mla) {
            kqv = build_lora_mm(v_mla, kqv);
        }
        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
    }

    ggml_build_forward_expand(gf, cur);
    return cur;
}
```

## Knobs

These settings change the behavior of this subsystem.

| Knob | Where | Effect |
| --- | --- | --- |
| `general.architecture` | GGUF | Selects the architecture and therefore the model class. |
| `llama_model_kv_override` | `llama_model_params.kv_overrides` | Forces a metadata value during load. Applied in `llama_model_loader::get_key`. |
| `vocab_only` | `llama_model_params` | Loads only the vocabulary, no weights. |
| `no_alloc` | `llama_model_params` | Creates tensor metadata without backing memory. |
| `load_mtp` | `llama_model_params` | Loads NextN/MTP layers. |
| `n_gpu_layers`, `split_mode`, `main_gpu`, `tensor_split` | `llama_model_params` | Placement of the weights. |
| `lazy_mode` | `llama_model_params` | Controls on-demand tensor reads. |
| `n_ctx`, `n_batch`, `n_ubatch` | `llama_context_params` | Shape of the runtime batches. |
| `flash_attn` | `llama_context_params` | Chooses the flash-attention path in `build_attn_mha`. |
| `type_k`, `type_v` | `llama_context_params` | KV cache element types. |
| `swa_full` | `llama_context_params` | Makes the SWA cache full-size instead of sliding. |
| `offload_kqv` | `llama_context_params` | Offloads the KQV operations, including the KV cache, to the GPU. |
| `embeddings`, `pooling_type` | `llama_context_params` | Switches the output from logits to pooled embeddings. |
| `yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_fast`, `yarn_beta_slow` | `llama_context_params` | Rope scaling at runtime. |
| `LLAMA_GRAPH_RESULT_DEBUG` | Environment | Turns on graph result debug output. |

The GGUF metadata is the main source of model behavior. The context parameters are the main source of runtime behavior. The model class reads the first. The graph params carry the second.

## How it connects

- **Before this part:** the GGUF reader and `llama_model_loader` parse the file, index the tensors, and read `general.architecture`.
- **This part:** `llama-arch` names things, `llama-model` creates the right class and loads hparams and tensors, `llama-graph` builds the computation graph.
- **After this part:** `llama_context` allocates the graph on the scheduler and runs it. `llama_memory` (KV cache or recurrent state) supplies the past keys and values through `mctx`. The ggml backend executes the nodes.
- **Other consumers:** the tables in `llama-arch` are the single registry for architecture names, metadata keys and tensor names, so a new architecture is registered in one place.

The boundary is clean: `src/models/` describes *what* to compute, `llama-graph.cpp` provides *how* the common pieces are computed, and `llama-context.cpp` decides *when* and *where* the graph runs.

## Not confirmed

- The exact ggml broadcasting rule for GQA/MQA KV heads. The llama.cpp graph passes K and V with `n_head_kv` heads and does not repeat them. The rule is inside ggml and was not traced here.
- Why `llama_hparams` must be trivially copyable. Only the `static_assert` in `llama-hparams.h` is visible; its rationale is not stated in the code.
- The behavior of all 189 architectures. Only `llama`, `qwen`, `deepseek2` and `qwen3next` were read in detail. Other classes follow the same base interface, but their individual hparams and graph code were not checked.
- The number of nested `graph` classes in `models.h`. The file declares 189 model structs, but the graph structs were not counted.
- The number of entries in `LLM_TENSOR_INFOS`. The table exists and `llm_tensor_info_for` reads it, but it was not counted.
- The exact runtime effect of `TENSOR_READ_LAZY`. The flag and its comment exist in `llama-model-loader.h`, but the read path was not traced.
- The brief for this section names `llm_build_context`. No class with that name exists at commit 6a72ead. The class is `llm_graph_context`, and the older `llm_build_*` helpers are now `llm_build_*_base` classes (`llm_build_lfm_base`, `llm_build_rwkv6_base`, `llm_build_rwkv7_base`, `llm_build_delta_net_base`, `llm_build_mamba_base`).
