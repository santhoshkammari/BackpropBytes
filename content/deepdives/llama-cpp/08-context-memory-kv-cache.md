# 08. Context, memory modules and the KV cache

> Scope: `src/llama-context.{cpp,h}`, `src/llama-kv-cache*.{cpp,h}`, `src/llama-memory*.{cpp,h}`, `src/llama-kv-cells.h`, `src/llama-batch.{cpp,h}`, `src/llama-cparams.*`, `src/llama-graph.*` (mask parts). Source: llama.cpp commit 6a72ead.

## In one picture

The context is the runtime object. It owns the compute scheduler, the output buffers and one memory module. The memory module owns the past-token state. For attention models this state is the KV cache: a fixed array of cells, one per token position, that holds the K and V vectors. A batch goes in, the memory module splits it into small batches (ubatches) and finds cells for each token, the graph reads K/V through those cells, and the logits come back out.

```mermaid
flowchart TD
  A["llama_context"] --> B["llama_memory_i"]
  B --> C["llama_kv_cache - attention cells"]
  B --> D["llama_memory_recurrent - RS state"]
  B --> E["llama_memory_hybrid"]
  B --> F["llama_memory_hybrid_iswa"]
  B --> G["llama_memory_hybrid_idx"]
  C --> H["llama_kv_cache_iswa - base and SWA"]
  C --> I["llama_kv_cache_dsa - MLA and indexer"]
  E --> C
  E --> D
  F --> H
  F --> D
  G --> C
  G --> D
  B --> J["llama_memory_context_i"]
  J --> K["next"]
  J --> L["apply"]
  J --> M["get_ubatch"]
  J --> N["get_status"]
```

A `llama_context` also holds the batch allocator, the graph results that can be reused, and the sampling state. The figure below shows the main decode path, which the rest of this section explains step by step.

```mermaid
sequenceDiagram
  participant U as User
  participant C as llama_context
  participant A as llama_batch_allocr
  participant M as llama_memory_i
  participant X as memory context
  participant G as llm_graph
  participant S as ggml_backend_sched
  U->>C: llama_decode(batch)
  C->>A: init(batch_ext)
  C->>C: memory_update(false)
  C->>M: init_batch(balloc, n_ubatch, embd_all)
  M-->>C: mctx with ubatches and slots
  loop each ubatch
    C->>X: get_ubatch()
    C->>X: apply()
    C->>G: build_graph(gparams)
    G->>X: get_k, get_v, set_input_attn_mask
    C->>S: graph_compute
    C->>C: extract logits and embeddings
    C->>X: next()
  end
  C-->>U: return 0
```

## What this part does

This part is the runtime layer between the model weights and the user API. It has four jobs.

1. **Context setup.** `llama_context` turns `llama_context_params` into `llama_cparams`: context size, batch sizes, sequence count, RoPE settings, attention type and memory types. It also creates the backends and the compute scheduler.
2. **Memory management.** The `llama_memory_i` interface owns the cache of past tokens. It decides where each new token goes, which cells can be reused, how positions shift, and how state is saved. Different model families need different memory, so the interface has several implementations.
3. **Batch handling.** `llama_batch` is the user input. `llama_batch_allocr` checks it and splits it into `llama_ubatch` pieces that fit in the memory and in the compute buffer.
4. **Mask and graph input.** The attention mask says which query token may read which KV cell. The cache fills this mask from its cells. The graph then reads K and V through the cell views.

Terms used in this section:

- **Cell**: one row of the KV cache. It holds the K and V vectors of one token position, plus bookkeeping.
- **Stream**: one independent KV buffer. With `kv_unified` there is one stream. Otherwise there is one stream per sequence.
- **Sequence** (`seq_id`): a logical conversation or slot. One cell can belong to several sequences at once.
- **Ubatch**: one physical batch that the graph computes in one call.
- **SWA**: sliding window attention. A token sees only the last `n_swa` positions.
- **Recurrent state (RS)**: the fixed-size state of a recurrent layer, for example a Mamba or Gated Delta Net layer.

## File map

| File | Lines | Role |
| --- | ---: | --- |
| `src/llama-context.h` | 550 | `llama_context` class, `llama_memory_buffer` for device state copies |
| `src/llama-context.cpp` | 5663 | Constructor, `decode`, `encode`, graph reserve, state save/load, public API |
| `src/llama-cparams.h` | 81 | `llama_cparams`, `LLAMA_MAX_SEQ = 256` |
| `src/llama-cparams.cpp` | 5 | Empty include unit |
| `src/llama-memory.h` | 161 | `llama_memory_i`, `llama_memory_context_i`, `llama_memory_status`, `llama_memory_bufs` |
| `src/llama-memory.cpp` | 153 | Status helpers, buffer allocation, tensor enumeration |
| `src/llama-kv-cache.h` | 511 | `llama_kv_cache`, `llama_kv_cache_context`, `slot_info` |
| `src/llama-kv-cache.cpp` | 3301 | Cell search, insertion, shift, mask, K/V views, state |
| `src/llama-kv-cells.h` | 735 | `llama_kv_cells`, `llama_kv_cell_ext`, `llama_kv_rows_slice` |
| `src/llama-kv-cache-iswa.h/.cpp` | 155 / 355 | Base cache plus SWA cache |
| `src/llama-kv-cache-dsa.h/.cpp` | 139 / 280 | MLA K cache plus lightning-indexer K cache |
| `src/llama-kv-cache-dsa-iswa.h/.cpp` | 134 / 335 | DSA with SWA |
| `src/llama-kv-cache-msa.h/.cpp` | 151 / 395 | Multi-stream attention cache variant |
| `src/llama-kv-cache-dsv4.h/.cpp` | 443 / 2473 | DeepSeek V4 cache variant |
| `src/llama-memory-recurrent.h/.cpp` | 225 / 1550 | Recurrent-state cache |
| `src/llama-memory-hybrid.h/.cpp` | 141 / 286 | Attention cache plus recurrent cache |
| `src/llama-memory-hybrid-iswa.h/.cpp` | 141 / 287 | Hybrid with SWA |
| `src/llama-memory-hybrid-idx.h/.cpp` | 257 / 1077 | Hybrid with indexer layers |
| `src/llama-batch.h` | 325 | `llama_ubatch`, `llama_batch_ext`, `llama_batch_allocr` |
| `src/llama-batch.cpp` | 1812 | Batch validation, splits, ubatch creation |
| `src/llama-graph.h` | 1645 | `llm_attn_mask`, `llm_graph_params`, graph inputs |
| `src/llama-graph.cpp` | 4993 | Mask tensor creation and filling, graph inputs |

## How it works, step by step

### 1. Creating a `llama_context` from a model and params

The constructor is `llama_context::llama_context(const llama_model & model, llama_context_params params)` at `src/llama-context.cpp:171`. It keeps a reference to the model (`model` member, `llama-context.h:360`) and copies the params into `llama_cparams cparams` (`llama-context.h:362`, fields in `llama-cparams.h:10`).

The size rules are the heart of the setup:

- `n_seq_max` is at least 1 and at most `LLAMA_MAX_SEQ`, which is 256 (`llama-context.cpp:189-192`, `llama-cparams.h:8`).
- `n_ctx` is `params.n_ctx`, or `hparams.n_ctx_train` when it is 0. It is then rounded up to a multiple of 256 (`llama-context.cpp:235` and `:447`).
- If `kv_unified` is true, `n_ctx_seq = n_ctx`. If not, each sequence gets `n_ctx_seq = n_ctx / n_seq_max`, also padded to 256. The code then sets `n_ctx = n_ctx_seq * n_seq_max`, so the total is exact (`llama-context.cpp:449-463`).
- `n_batch` is the logical maximum. With causal attention it is capped by `n_ctx` (`llama-context.cpp:368`).
- `n_ubatch` is the physical maximum, capped by `n_batch` (`llama-context.cpp:370`).
- `n_outputs_max` is `n_batch` when unset, or always for encoder models, and `n_outputs_max_per_seq` is capped by `n_outputs_max` (`llama-context.cpp:372-374`).

Default values come from `llama_context_default_params()` at `llama-context.cpp:4863`: `n_ctx = 512`, `n_batch = 2048`, `n_ubatch = 512`, `n_seq_max = 1`, `type_k = type_v = F16`, `offload_kqv = true`, `swa_full = true`, `kv_unified = false`.

The constructor also creates one backend per model device, plus ACCEL backends and one CPU backend (`llama-context.cpp:499-554`). It reserves the output buffer (`:558-568`), creates the memory module, and then calls `sched_reserve()` (`:654`).

The memory module is created in one line (`llama-context.cpp:581`):

```cpp
memory.reset(model.create_memory(params_mem, cparams));
```

`params_mem` holds `type_k`, `type_v`, `swa_full`, `ctx_type`, the memory of `ctx_other` (for caches shared between contexts) and `no_alloc` (`llama-context.cpp:570-579`, struct `llama_memory_params` in `llama-memory.h:18`).

`sched_reserve()` (`llama-context.cpp:991`) reserves worst-case graphs. It takes `n_tokens = min(n_ctx, n_ubatch)` and `n_seqs = n_seq_max` (`:1007-1008`), gets a full-memory context with `memory->init_full()` (`:1035`), resolves auto flash attention (`:1047`), and reserves a prompt-processing graph and a token-generation graph. If auto flash attention resolves to disabled, it destroys and recreates the memory with a transposed V layout (`:1049-1060`).

What the context owns (members, `llama-context.h:356-532`):

| Member | Type | Purpose |
| --- | --- | --- |
| `model` | `const llama_model &` | Weights and hyperparameters, not owned |
| `cparams` | `llama_cparams` | Resolved runtime settings |
| `memory` | `llama_memory_ptr` | The KV cache or other memory module |
| `moe_cache` | `llama_moe_cache_ptr` | Optional expert cache |
| `logits`, `embd`, `embd_nextn` | `buffer_view<float>` | Views into the output buffer |
| `embd_layer_inp` | `std::vector<buffer_view<float>>` | Per-layer input embeddings |
| `sampling` | `sampling_info` | Samplers and sampled tensors |
| `balloc` | `std::unique_ptr<llama_batch_allocr>` | Reused batch allocator |
| `sched` | `ggml_backend_sched_ptr` | Compute scheduler |
| `backends`, `backend_cpu` | vectors and pointer | Backend instances |
| `ctx_parent`, `ctx_children` | context pointers | Shared-scheduler family |
| `gf_res_prev`, `gf_res_reserve` | `llm_graph_result_ptr` | Graph results for reuse and reserve |
| `mem_storage` | `std::map<seq_id, llama_memory_buffers>` | Device copies of per-sequence state |

The destructor (`llama-context.cpp:679`) synchronizes pending copies, frees the MoE cache, asserts that no child context still uses the shared compute buffers, and removes itself from the parent's child list.

### 2. The memory-module design

`llama_memory_i` (`src/llama-memory.h:104`) is the abstract memory. Its methods are:

| Method | Meaning |
| --- | --- |
| `init_batch(balloc, n_ubatch, embd_all)` | Split the batch and verify that it fits. Returns a context |
| `init_full()` | A context that simulates a full cache, for reserving compute buffers |
| `init_update(lctx, optimize)` | Prepare pending shifts and copies |
| `get_can_shift()` | Whether positions can be shifted |
| `clear(data)` | Drop the metadata, and optionally the data |
| `seq_rm`, `seq_cp`, `seq_keep`, `seq_add`, `seq_div` | Edit sequences |
| `seq_pos_min`, `seq_pos_max` | Position bounds of a sequence |
| `memory_breakdown()` | Bytes per buffer type |
| `state_write`, `state_read` | Serialize the memory |

`llama_memory_context_i` (`llama-memory.h:82`) is the per-batch handle. It has only four methods: `next()`, `apply()`, `get_ubatch()` and `get_status()`. The comment at `llama-memory.h:81` states the rule: `apply()` is the only method that may change memory.

The implementations are chosen per architecture in `llama_model::create_memory` (`src/llama-model.cpp:3099`):

| Model shape | Memory class | Code |
| --- | --- | --- |
| Recurrent | `llama_memory_recurrent` | `llama-model.cpp:3101` |
| Attention only | `llama_kv_cache` or `llama_kv_cache_iswa` | `:3117`, `:3207`, `:3227` |
| Hybrid | `llama_memory_hybrid` | `:3166` |
| Hybrid with SWA | `llama_memory_hybrid_iswa` | `:3122` |
| Hybrid with indexer layers | `llama_memory_hybrid_idx` | `:3144` |
| MLA plus lightning indexer | `llama_kv_cache_dsa` | `llama-kv-cache-dsa.h:15` |

`llama_kv_cache_iswa` (`llama-kv-cache-iswa.h:14`) holds two `llama_kv_cache` objects: one for non-SWA layers and one for SWA layers. It filters layers with `hparams.is_swa(il)` (`llama-kv-cache-iswa.cpp:53-67`). `llama_memory_hybrid` (`llama-memory-hybrid.h:19`) holds one attention cache and one recurrent cache, and forwards each operation to both (`llama-memory-hybrid.cpp:141-191`).

The design is pluggable for three reasons visible in the code:

- The layer mix depends on the architecture: dense attention, SWA, recurrent, or sparse indexer layers.
- The state shape differs: K/V rows for attention, fixed `r`/`s` tensors for recurrent layers.
- The graph does not need to know the type. It receives a `llama_memory_context_i` and asks for K/V views and masks through it (`llm_graph_params::mctx`, `llama-graph.h:904`).

### 3. KV cell layout and position tracking

`llama_kv_cells` (`src/llama-kv-cells.h:76`) is the metadata of one stream of cells. Each cell index is a row of the K and V tensors. The members are private (`llama-kv-cells.h:651-694`):

| Field | Type | Meaning |
| --- | --- | --- |
| `has_shift` | `bool` | Some cell has a pending position shift |
| `used` | `std::set<uint32_t>` | Indices of non-empty cells |
| `pos` | `std::vector<llama_pos>` | Position of each cell, -1 if empty |
| `ext` | `std::vector<llama_kv_cell_ext>` | Extra data: `x`, `y` (M-RoPE), `tok` |
| `shift` | `std::vector<llama_pos>` | Accumulated shift per cell |
| `seq` | `std::vector<seq_set_t>` | Bitset of sequences that own each cell |
| `seq_pos` | `std::set<std::pair<pos, cell>>[LLAMA_MAX_SEQ]` | Cells of each sequence, ordered by position |
| `seq_bits` | `std::vector<uint64_t>[LLAMA_MAX_SEQ]` | Transposed bitset, one bit per cell |

`seq_set_t` is `std::bitset<LLAMA_MAX_SEQ>` (`llama-kv-cells.h:78`), so one cell can belong to up to 256 sequences at the same time.

The `used` set and `pos` vector do most of the work. `pos_set` marks a cell used (`llama-kv-cells.h:588`). `rm` clears it (`:273`). `seq_rm` removes one sequence from a cell and empties the cell when no sequence is left (`:289`). `seq_keep` keeps only one sequence in a cell (`:333`).

`seq_pos[s]` is a set of `(position, cell)` pairs. It gives min and max positions in `O(log n)` (`seq_pos_min` at `:531`, `seq_pos_max` at `:544`). A position can appear more than once for one sequence, so the cell index is part of the key (comment at `:685-689`).

Shifts are queued, not applied at once. `pos_add` adds `d` to a cell position and to its shift, and sets `has_shift` (`:606`). `pos_div` divides the position and records the difference in shift (`:635`). The KV cache later builds one RoPE graph that applies all shifts, then calls `reset_shift()` (`llama-kv-cache.cpp:891-930`). `set_input_k_shift` copies the shift of every cell into a graph input tensor (`llama-kv-cache.cpp:1681`).

Each `llama_kv_cache` has one `llama_kv_cells` per stream: `v_cells` is `llama_kv_cells_vec` (`llama-kv-cache.h:344`), resized to `n_stream` at construction (`llama-kv-cache.cpp:142-145`). `seq_to_stream` maps sequence ids to streams (`:147-155`).

### 4. `llama_batch`: tokens, embeddings, positions, sequence ids, logits

The public struct is `llama_batch` in `include/llama.h`: arrays of `token`, `embd`, `pos`, `n_seq_id`, `seq_id` and `logits`. Internally the code uses `llama_batch_ext` (`src/llama-batch.h:123`), which stores a vector of entries. Each entry has a token id, optional embedding, optional state embedding, position array for M-RoPE, a set of sequence ids, an output flag, a span and an attention scope (`llama-batch.h:137-150`).

`llama_batch_compat` converts the old `llama_batch` into `llama_batch_ext` (`llama-batch.h:315`, used by `llama_context::decode` at `llama-context.cpp:5538`).

`llama_batch_allocr::init` (`src/llama-batch.cpp:89`) does the validation and builds flat arrays:

- It classifies entries as token-only, embedding-only, both, or rows of a device buffer (`:119-187`).
- It builds the token array, the embedding array, the position array (section-major for M-RoPE, `:247-259`), the `n_seq_id`/`seq_id` arrays (`:265-295`) and the output flags (`:301-317`).
- It records the sequence sets (`seq_set`) and unique sequence ids (`seq_id_unq`, `seq_idx`) (`:404-427`).
- It checks position continuity against the memory module: for normal batches the first position must be `seq_pos_max + 1` (`:536-555`). For M-RoPE it only requires a forward jump (`:497-529`).
- It rejects partial sequence sub-sets and decreasing positions (`:578-627`).

The ubatch struct `llama_ubatch` (`llama-batch.h:18`) is flat:

| Field | Meaning |
| --- | --- |
| `n_tokens`, `n_seq_tokens`, `n_seqs` | Total tokens, tokens per sequence set, sequence sets |
| `n_seqs_unq` | Unique sequence ids |
| `n_pos` | Position sections per token |
| `token`, `embd`, `pos` | Input arrays |
| `n_seq_id`, `seq_id` | Sequence membership per token |
| `seq_id_unq`, `seq_idx` | Unique ids and their index |
| `output` | Logits flags |
| `type` | Mixed batch: 0 token, 1 embedding |
| `span`, `span_type`, `attn_scope` | Pooling spans and attention scopes |
| `data` | `shared_ptr<data_t>` that owns the arrays |

Splitting is done by three functions: `split_simple` (`llama-batch.cpp:732`), which takes the next unused tokens in order; `split_equal` (`:766`), which makes sequence sets of equal length; and `split_seq` (`:937`), which keeps one sequence set per ubatch. The memory module chooses:

- `llama_kv_cache::init_batch` uses `split_simple` with one stream, `split_seq` when all tokens are outputs, and `split_equal` otherwise (`llama-kv-cache.cpp:747`).
- `llama_memory_hybrid::init_batch` uses `split_equal`, sequentially only when the KV cache is not unified, with `n_keep_tail = n_rs_seq + 1` when rollback is enabled, so the trailing tokens of a sequence stay together for recurrent rollback (`llama-memory-hybrid.cpp:85-92`).

`ubatch_add` (`llama-batch.cpp:1017`) copies the selected entries into a `data_t`, so the ubatch does not depend on the caller's arrays.

### 5. Building the causal mask

For a cached decoder the mask tensor is created by `build_attn_inp_kq_mask` (`src/llama-graph.cpp:33`):

- Shape `[n_kv, n_tokens/n_stream, 1, n_stream]` (`:46`). One row per query token, one column per KV cell.
- Type F16 when flash attention is on, else F32 (`:44`). Flash attention requires F16.

`n_kv` is not the full cache size. `llama_kv_cache::get_n_kv` returns `min(cells.size(), max(256, pad(used_max_p1, 256)))` (`llama-kv-cache.cpp:1316-1330`). The padding keeps the graph shape stable across batches, so the graph can be reused.

The mask is filled by `llama_kv_cache::set_input_attn_mask` (`llama-kv-cache.cpp:1922`), which calls the template `set_input_attn_mask_impl` (`:1716`). The template is specialized at compile time on causal, SWA, 2D positions and Alibi. For each stream, each query token `i` and each mask column:

1. Map the column to a cell: `j = rows ? rows[c] : c` (`:1820`).
2. Drop the column if the cell is empty (`:1822`).
3. Drop it if the cell does not belong to the query's sequence: `cells.seq_has(j, seq_id)` (`:1827`).
4. In causal mode, drop it if the cell position is greater than the query position: `p0 > p1` (`:1844`).
5. For M-RoPE, if positions are equal, compare the 2D position `(x, y)` and drop when the cell is "greater" (`:1849-1857`).
6. Apply SWA: drop if `llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)` (`:1861-1866`).
7. Write 0 to keep, `-INFINITY` to drop, or `-abs(p0 - p1)` for Alibi (`:1869-1877`).

There is an optimization for long sequences. For tokens of the same sequence, the mask changes only near positions present in the batch. The code copies the previous row and updates only the tracked columns (`llama-kv-cache.cpp:1777-1801`).

Two variants exist:

- **K/V rows** (`attn_mask.rows`): used when `fused_kv_rows` is on and the cache is unified. The rows tensor lists the cells of each sequence slice, filled by `llama_kv_cells::get_seq_cells` (`llama-kv-cells.h:459`, called at `llama-kv-cache.cpp:1934`). The mask is then compact `[n_kv_rows, ...]` and flash attention reads it through `ggml_flash_attn_ext_rows`.
- **No cache** (encoder or embedding context): `llm_graph_input_attn_no_cache::set_input` (`llama-graph.cpp:678`) compares every query/key pair inside the ubatch: same sequence, same attention scope, causal check, SWA check (`:693-719`).

Multiple sequences are handled by the per-stream loop and by `seq_has`. In a unified cache one stream holds cells of all sequences, so the sequence check is what separates them. Without a unified cache there is one stream per sequence and the mask has one plane per stream.

### 6. From batch to graph to output: `llama_decode`

The public call is `llama_decode` (`llama-context.cpp:5556`), which calls `llama_context::decode(const llama_batch &)` (`:5538`), which converts to `llama_batch_ext` and calls `decode(const llama_batch_ext &)` (`:2472`).

The method `llama_context::decode` at `llama-context.cpp:2472` runs these steps:

1. If the context has no memory, forward to `encode` (`:2473-2476`).
2. Check that the batch is not empty (`:2478`).
3. Check embedding width, embd rows and state rows against what this context supports (`:2483-2499`).
4. Set `output_all = cparams.embeddings` and `embd_all = output_all || !cparams.causal_attn` (`:2507-2509`). A non-causal model needs the whole sequence in one ubatch.
5. Check the per-sequence output limit when backend samplers are used (`:2516-2540`).
6. Call `balloc->init(batch_inp, vocab, output_all)` (`:2547`).
7. Reject batches larger than `n_batch` (`:2564`), non-causal batches larger than `n_ubatch` (`:2583`), and span batches that would be split (`:2577`).
8. Call `memory_update(false)` to apply pending shifts and copies (`:2610`).
9. Call `memory->init_batch(*balloc, cparams.n_ubatch, embd_all)` (`:2615`). If it fails with `FAILED_PREPARE`, retry once after `memory_update(true)`, which can optimize the cache (`:2630-2645`). If it still fails, return 1.
10. Reserve the output buffer (`:2658`).
11. For each ubatch in the memory context: get the ubatch, count its outputs, call `process_ubatch`, extract logits and embeddings asynchronously, and call `mctx->next()` (`:2705-2894`).

`process_ubatch` (`llama-context.cpp:2122`) does the per-ubatch work:

1. `mctx->apply()` writes the ubatch into the memory cells (`:2123`).
2. Build `llm_graph_params` from the ubatch and the memory context (`:2134`, `graph_params` at `:3437`).
3. Reuse the previous graph if `res->can_reuse(gparams)` is true (`:2137`), else reset the scheduler and call `model.build_graph(gparams)` (`:2151`).
4. Allocate the graph on the scheduler (`:2165`).
5. `res->set_inputs(&ubatch)` fills all input tensors, including the mask (`:2187`).
6. `graph_compute` runs the graph (`:2192`).

After the loop, the code maps output rows back to batch indices and, if the order differs, sorts them with a selection sort and records lazy swaps (`llama-context.cpp:2923-2968`, applied in `output_reorder` at `:3179`).

`llama_encode` is simpler (`llama-context.cpp:2204`). It does not touch the memory module at all (`process_ubatch(..., nullptr, ...)` at `:2296`). It forces `cparams.causal_attn = false` for the graph (`:2293`) and restores it after. It requires the whole input in one ubatch (`:2251-2255`). The graph type is `LLM_GRAPH_TYPE_ENCODER` (`:2296`).

### 7. KV memory: sizing, placement, no defrag at this commit, freeing

**Sizing.** The attention cache is created with `kv_size = cparams.n_ctx_seq` (`llama-model.cpp:3129`, `:3150`, `:3172`, `:3216`, `:3236`). For each layer with KV (`hparams.has_kv(il)`) and passing the filter, the constructor allocates (`llama-kv-cache.cpp:233-234`):

```cpp
k = ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream);
v = ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream);
```

So one cell costs `n_embd_k_gqa + n_embd_v_gqa` values per layer per stream. Bytes are reported by `size_k_bytes`/`size_v_bytes` (`:2249`, `:2259`) and logged at `:287-291`. Buffers are allocated by `llama_memory_bufs::emplace` (`llama-memory.cpp:89`), which also clears them to avoid NaN in padding.

`n_ctx` sets the number of cells. `n_batch` limits how many tokens one decode call can contain. `n_ubatch` limits one graph call and also sizes the SWA cache: `size_swa = pad(min(size_base, n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256)` (`llama-kv-cache-iswa.cpp:73`). With `swa_full` the SWA cache is made as large as the base cache (`:76-81`).

Flash attention changes the layout. `v_trans` is `!cparams.flash_attn` (`llama-model.cpp:3127` and similar). With flash attention, V is stored non-transposed. A quantized V cache requires flash attention, and the constructor throws otherwise (`llama-context.cpp:656-660`).

**Placement.** `llama_kv_cache::find_slot` (`llama-kv-cache.cpp:935`) walks each stream from `v_heads[stream]` in a ring. A cell can be used if it is empty, or if it is occupied by one sequence and SWA would mask it anyway, or if it is shared by several sequences and SWA masks it for all of them (`:1081-1114`). `prepare` (`:785`) finds slots for all ubatches, saves the old cell state, applies each ubatch, and restores everything at the end if any ubatch failed. `apply_ubatch` (`:1150`) writes positions, extra data and sequence ids into the cells and moves the head after the last used cell (`:1236-1241`).

**Defrag.** There is no defragmentation pass at commit 6a72ead. The only trace is a commented-out `mv()` helper in `llama-kv-cells.h:151` and a stale comment. Space is reclaimed by `seq_rm` and `seq_keep`, which free cells and move the head back when they free an early slot (`llama-kv-cache.cpp:461-463`, `:607-610`).

**Shifts and copies.** `seq_add` shifts positions and queues a RoPE graph pass. `seq_cp` inside one stream only adds the destination sequence to the cells (`:506-534`). Across streams it queues a buffer copy (`:551-577`), applied in `update()` (`:861-889`).

**Freeing.** The cache's buffers live in `llama_memory_bufs ctxs_bufs` (`llama-kv-cache.h:333`) and are released with the memory object. `clear(data)` resets the cell metadata and optionally zeroes the buffers (`llama-kv-cache.cpp:424-435`).

### 8. State save and restore

All state paths go through the memory module.

**Full-context state.** The public functions are `llama_state_get_size`, `llama_state_get_data` and `llama_state_set_data`, implemented by `llama_context::state_get_size` (`llama-context.cpp:4250`), `state_get_data` (`:4260`) and `state_set_data` (`:4270`). They use three IO classes: `llama_io_write_dummy` to count bytes, `llama_io_write_host` to write, and `llama_io_read_host` to read (`:3711-3881`).

`state_write_data` (`:4489`) writes the model architecture name and then calls `memory->state_write(io)`. `state_read_data` (`:4509`) reads the name, rejects a mismatch, and calls `memory->state_read(io)`.

**Sequence state.** `state_seq_get_size`, `state_seq_get_data` and `state_seq_set_data` (`:4283`, `:4296`, `:4315`) add a magic value and a sequence id, then call `memory->state_write(io, seq_id, flags)` or `memory->state_read(...)` (`:4535`, `:4543`). Flags come from `llama.h`: `LLAMA_STATE_SEQ_FLAGS_SWA_ONLY` (1, also named `PARTIAL_ONLY`) and `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` (2) (`include/llama.h:937-947`). On-device saves use `llama_io_write_device` and the `mem_storage` map of the context (`llama-context.h:527`, used at `llama-context.cpp:4299`).

**Inside the KV cache.** `llama_kv_cache::state_write` (`llama-kv-cache.cpp:2388`) writes `n_stream`, then for each stream counts the cells to keep (all cells, or the cells of one sequence skipping SWA-masked ones) and groups them into contiguous ranges (`:2414-2453`). It writes the count, then `state_write_meta` (position, number of sequences, extra data, sequence ids, `:2545`) and `state_write_data` (the K/V tensor slices, `:2578`).

`state_read` (`:2467`) calls `state_read_sinfo` (`:2471`): check the stream count, clear the cache if the whole context is restored (`:2503-2507`), read each stream with `state_read_meta` (`:2679`) and `state_read_data` (`:2857`). If a stream fails, `state_clear` (`:3027`) removes it and the function throws (`:2534-2537`).

**Compatibility.** `llama_state_seq_compat_id` (`llama-context.cpp:3669`) hashes the state version, model architecture, context type, `n_rs_seq`, causal flag, RoPE parameters and the memory layout. Two states with different hashes should not be exchanged.

**Files.** `state_save_file`/`state_load_file` (`:4398`, `:4355`) use the session magic and version. `state_seq_save_file`/`state_seq_load_file` (`:4469`, `:4415`) use `LLAMA_STATE_SEQ_MAGIC`.

## Key data structures

**`llama_context` (`llama-context.h:45`).** The central runtime object. The memory-relevant members are listed in the table in step 1.

**`llama_kv_cache` (`llama-kv-cache.h:20`).**

| Member | Type | Meaning |
| --- | --- | --- |
| `n_seq_max`, `n_stream` | `uint32_t` | Sequence limit and stream count |
| `n_swa`, `swa_type` | `uint32_t`, enum | Sliding window size and type |
| `v_heads` | `std::vector<uint32_t>` | Ring search start per stream |
| `v_cells` | `llama_kv_cells_vec &` | Cell metadata per stream |
| `seq_to_stream` | `std::vector<uint32_t>` | Sequence to stream map |
| `layers` | `std::vector<kv_layer>` | K/V tensors per cached layer |
| `map_layer_ids` | `unordered_map` | Model layer to cache layer |
| `sc_info` | `stream_copy_info` | Pending cross-stream copies |
| `ctxs_bufs` | `llama_memory_bufs` | Tensor contexts and backend buffers |

`kv_layer` (`llama-kv-cache.h:281`) holds `il`, `k`, `v`, optional `k_scale`/`v_scale`, per-stream views `k_stream`/`v_stream`, and optional rotation matrices `k_rot`/`v_rot`.

**`slot_info` (`llama-kv-cache.h:34`).** The placement result: `s0`/`s1` stream range, `strm[s]` stream ids, and `idxs[s][i]` cell index for each token of stream `s`. `is_contiguous()` checks whether a stream's cells are consecutive (`:77`).

**`llama_kv_cells` (`llama-kv-cells.h:76`).** The per-stream cell metadata, described in step 3.

**`llama_ubatch` (`llama-batch.h:18`).** The physical batch, described in step 4.

**`llama_memory_params` (`llama-memory.h:18`).** Input to memory creation: `type_k`, `type_v`, `swa_full`, `ctx_type`, `mem_other`, `no_alloc`.

## Pseudocode

The blocks below are simplified versions of the real code. Names follow the source.

**Decode loop** (simplified from `llama_context::decode`, `llama-context.cpp:2472-2894`):

```cpp
int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!memory) return encode(batch_inp);
    if (batch_inp.tokens.empty()) return -1;

    const bool output_all = cparams.embeddings;
    const bool embd_all   = output_all || !cparams.causal_attn;

    if (!balloc->init(batch_inp, model.vocab, output_all)) return -1;
    if (balloc->get_n_tokens() > cparams.n_batch) return -1;

    memory_update(false);              // pending shifts and stream copies

    llama_memory_context_ptr mctx;
    bool did_optimize = false;
    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (mctx->get_status() == LLAMA_MEMORY_STATUS_FAILED_PREPARE && !did_optimize) {
            did_optimize = true;
            if (memory_update(true)) continue;   // optimize once, then retry
        }
        break;
    }
    if (mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) return 1;

    output_reserve(balloc->get_n_outputs());

    do {
        const llama_ubatch & ubatch = mctx->get_ubatch();
        n_outputs = count_outputs(ubatch);

        ggml_status status;
        const llm_graph_result * res = process_ubatch(ubatch, graph_type, mctx.get(), status);
        if (!res) return error_code(status);

        extract_logits_and_embeddings(res);   // async copies
    } while (mctx->next());

    reorder_outputs();                       // outputs in user batch order
    return 0;
}
```

**Slot search** (simplified from `llama_kv_cache::find_slot`, `llama-kv-cache.cpp:935-1148`):

```cpp
slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {
    for each sequence s of the ubatch:
        stream    = seq_to_stream[seq_id]
        cells     = v_cells[stream]
        head_cur  = v_heads[stream]
        if (head_cur > cells.get_used() + 2*n_tokens) head_cur = 0;

        n_tested = 0;
        while (true) {
            if (head_cur + n_test > cells.size()) { head_cur = 0; continue; }
            for (i = 0; i < n_test; ++i) {
                idx = head_cur++;
                n_tested++;
                can_use = cells.is_empty(idx);
                if (!can_use) can_use = swa_masks_cell(cells, idx);   // SWA can overwrite
                if (can_use) res.idxs[s].push_back(idx);
                else if (cont) break;
            }
            if (res.idxs[s].size() == n_tokens) break;
            if (cont) res.idxs[s].clear();
            if (n_tested >= cells.size()) return {};   // no slot
        }
    return res;
}
```

**Mask fill** (simplified from `set_input_attn_mask_impl`, `llama-kv-cache.cpp:1716-1881`):

```cpp
for (s = 0; s < n_stream; ++s)
  for (ii = 0; ii < n_tps; ++ii) {
    i      = s*n_tps + ii;
    seq_id = ubatch->seq_id[i][0];
    cells  = v_cells[seq_to_stream[seq_id]];
    p1     = ubatch->pos[i];

    for (jj = 0; jj < n_kv; ++jj) {
        c = jj;
        j = rows ? rows[c] : c;              // mask column -> cell
        if (j < 0 || cells.is_empty(j))       { mask[i][c] = -INF; continue; }
        if (!cells.seq_has(j, seq_id))        { mask[i][c] = -INF; continue; }
        p0 = cells.pos_get(j);
        if (causal && p0 > p1)                { mask[i][c] = -INF; continue; }
        if (is_2d && p0 == p1 && ext.is_2d_gt(p1_x, p1_y)) { mask[i][c] = -INF; continue; }
        if (swa && is_masked_swa(n_swa, swa_type, p0, p1)) { mask[i][c] = -INF; continue; }
        mask[i][c] = alibi ? -abs(p0 - p1) : 0;
    }
  }
```

**State write and read** (simplified from `llama_kv_cache::state_write`/`state_read`, `llama-kv-cache.cpp:2388`, `:2471`):

```cpp
void llama_kv_cache::state_write(io, seq_id, flags) {
    if (other) return;                                  // mirrored cache
    if ((flags & PARTIAL_ONLY) && swa_type == NONE) return;
    io.write(&n_stream);
    for (s = 0; s < n_stream; ++s) {
        ranges = contiguous_ranges_of_cells(cells, seq_id);   // skips SWA-masked
        io.write(&cell_count);
        if (!cell_count) continue;
        state_write_meta(io, ranges, seq_id);            // pos, n_seq_id, ext, seq ids
        state_write_data(io, ranges);                    // K/V tensor slices
    }
}

void llama_kv_cache::state_read_sinfo(io, seq_id, flags, sinfos_out, sinfos_in) {
    if (other) return;
    read n_stream_cur; if (n_stream_cur != n_stream) throw;
    if (seq_id == -1) clear(true);
    for (s = 0; s < n_stream; ++s) {
        read cell_count;
        strm = seq_id == -1 ? s : seq_to_stream[seq_id];
        ok = state_read_meta(io, strm, cell_count, sinfo, seq_id);
        try { ok = ok && state_read_data(io, strm, cell_count, sinfo); } catch (...) { ok = false; }
        if (!ok) { state_clear(seq_id, strm, sinfo); throw std::runtime_error("failed to restore kv cache"); }
    }
}
```

## Knobs

`llama_context_params` (`include/llama.h:378`), with the common CLI names from `common/arg.cpp`:

| Field | CLI | Default | Effect |
| --- | --- | --- | --- |
| `n_ctx` | `-c`, `--ctx-size` | 512 (0 means model) | Total context, padded to 256 |
| `n_batch` | `-b`, `--batch-size` | 2048 | Max tokens per `llama_decode`, capped by `n_ctx` when causal |
| `n_ubatch` | `-ub`, `--ubatch-size` | 512 | Max tokens per graph call, sizes the SWA cache |
| `n_seq_max` | `-np`, `--parallel` (server maps slots) | 1 | Max sequences, max 256 |
| `kv_unified` | `-kvu`, `--kv-unified` | false | One stream for all sequences |
| `type_k`, `type_v` | `-ctk`, `-ctv`, `--cache-type-k/v` | F16 | KV cache data types; quantized V needs FA |
| `flash_attn_type` | `-fa`, `--flash-attn` | AUTO | Enables FA, F16 mask, non-transposed V |
| `swa_full` | `--swa-full` | true | Full-size SWA cache |
| `offload_kqv` | `-nkvo`, `--no-kv-offload` | true | Offload KV and attention ops |
| `n_outputs_max`, `n_outputs_max_per_seq` | none | `n_batch`, 1 | Output limits |
| `n_rs_seq` | not in common CLI | 0 | Recurrent-state snapshots for rollback |
| `n_threads`, `n_threads_batch` | `-t`, `-tb` | hardware | CPU threads |
| `ctx_type` | internal | DEFAULT | DEFAULT or MTP graph type |

Environment variables read in this part:

- `LLAMA_KV_CACHE_DEBUG` (`llama-kv-cache.cpp:372`): dumps cell maps.
- `LLAMA_BATCH_DEBUG` (`llama-batch.cpp:77`): dumps batch information.
- `LLAMA_KV_ROWS_DISABLE` (`llama-context.cpp:412`): disables K/V row lists.
- `LLAMA_ATTN_ROT_DISABLE` (`llama-kv-cache.cpp:303`): disables the Hadamard rotation of quantized KV.

## How it connects

The memory module sits between the model and the graph:

- **From the model**: `llama_model::create_memory` picks the memory type from `arch`, `hparams` and layer filters (`llama-model.cpp:3099`). `hparams` also supplies layer counts, head sizes, SWA type and recurrent flags.
- **From the context**: `llama_context::decode` drives the memory context (`init_batch`, `apply`, `next`), and `memory_update` handles pending shifts and copies (`llama-context.cpp:1277`).
- **To the graph**: `llm_graph_params::mctx` (`llama-graph.h:904`) lets the graph builder call `get_k`, `get_v`, `cpy_k`, `cpy_v`, `set_input_attn_mask`, `build_input_k_idxs` and the other memory methods (`llama-graph.h:1384-1470` region, `llama-kv-cache.h:195-275`).
- **To the scheduler**: the graph is allocated and computed by `ggml_backend_sched` (`llama-context.cpp:2165`, `:2192`).
- **To the user**: logits and embeddings are copied out of the graph into `logits`/`embd` views (`llama-context.cpp:2774-2849`) and returned by `llama_get_logits_ith` and friends.
- **To storage**: `llama_state_*` and `llama_memory_seq_*` expose the cache outside the context (`llama-context.cpp:5342-5429`).

## Not confirmed

- I read the headers and the main paths of `llama_kv_cache_msa`, `llama_kv_cache_dsv4`, `llama_kv_cache_dsa`, `llama_memory_hybrid_idx` and `llama_memory_hybrid_iswa`, but not their full implementations. Their internal details are summarized only at the level of what the headers state.
- The lightning-indexer rotation details in `llama_kv_cache_dsa` (`is_indexer`, `get_rope_params_indexer`) are not traced end to end.
- The cross-attention mask path (`llm_attn_mask cross_attn_mask`, `llama-graph.h:732`) is only noted, not followed.
- Exact compute buffer sizes depend on the backend and on `sched_reserve` probing. I report the mechanism, not measured numbers.
- `n_rs_seq` is not exposed by `common/arg.cpp` at this commit; other frontends may set it.
