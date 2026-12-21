# 04. KV cache management — PagedAttention blocks and prefix caching

> Scope: `vllm/v1/core/kv_cache_manager.py`, `block_pool.py`, `kv_cache_utils.py`, `kv_cache_coordinator.py`, `single_type_kv_cache_manager.py`, `kv_cache_config_builder.py`, `kv_cache_planning.py`, `kv_cache_metrics.py`; `vllm/v1/kv_cache_interface.py`, `vllm/v1/kv_cache_layout.py`, `vllm/v1/token_buffer.py`; `vllm/config/cache.py`. Also the edges: `vllm/v1/engine/core.py` (startup sizing), `vllm/v1/worker/gpu_worker.py` (memory profiling), `vllm/v1/worker/utils.py` (allocation), `vllm/v1/worker/gpu/block_table.py` (block table and slot mapping). Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    accTitle: In one picture
    accDescr: Flowchart: Scheduler.schedule(); KVCacheManager; KVCacheCoordinator (NoPrefixCache / Unitary / Hybrid); FullAttentionManager (group 0); SlidingWindowManager (group 1); ...
    SCH["Scheduler.schedule()"] --> KVM["KVCacheManager"]
    KVM --> COORD["KVCacheCoordinator (NoPrefixCache / Unitary / Hybrid)"]
    COORD --> STM1["FullAttentionManager (group 0)"]
    COORD --> STM2["SlidingWindowManager (group 1)"]
    COORD --> STM3["MambaManager (group 2)"]
    STM1 --> POOL["BlockPool"]
    STM2 --> POOL
    STM3 --> POOL
    POOL --> BLK["KVCacheBlock list: block_id, ref_cnt, block_hash"]
    POOL --> FQ["FreeKVCacheBlockQueue (doubly linked, LRU)"]
    POOL --> HMAP["BlockHashToBlockMap (hash to block_id)"]
    REQ["Request.block_hashes (chained hashes)"] --> KVM
    KVM --> OUT["KVCacheBlocks to block_ids per group"]
    OUT --> SO["SchedulerOutput"]
    SO --> BT["Worker BlockTables + slot_mapping"]
    BT --> GPU["GPU KV tensor: per layer view B, H, N, C"]
```

The GPU KV memory is one big byte buffer. It is cut into fixed-size **blocks**. A block holds the K and V of `block_size` tokens for the layers of one group.
The scheduler side (`KVCacheManager`) never touches GPU memory. It only hands out integer **block IDs**.
The worker turns block IDs into byte addresses with a **block table** and a **slot mapping**.
Prefix caching gives each full block a **hash** that depends on all tokens before it. A new request with the same prefix finds the old blocks by hash and shares them.

## What this part does

A transformer must keep the keys (K) and values (V) of all past tokens. This store is the **KV cache**. It is the largest user of GPU memory during serving.

If each request reserved one contiguous array for its maximum length, most memory would stay empty. vLLM uses **paging** instead, like an operating system. Memory is cut into equal pages (blocks). A request gets blocks one by one, as it grows. Its blocks do not need to be next to each other. A per-request list of block IDs, the **block table**, says where each part lives. This idea is **PagedAttention**.

Blocks can also be **shared**. Two requests with the same first 1000 tokens can point at the same blocks. This is **automatic prefix caching (APC)**. A shared block has a **reference count** (`ref_cnt`). It is free only when the count drops to 0. Even then, a free block keeps its content and hash. A later request can still "hit" it, until the pool needs the block for something new. That is **eviction**, in LRU order.

What goes in:
- At startup: the free GPU memory after a profiling run, and each layer's KV cache needs (`KVCacheLayerConfig`).
- At each scheduler step: a request, how many new tokens to compute, and its block hashes.

What comes out:
- At startup: a `KVCacheConfig` (number of blocks, groups, tensor placement).
- At each step: `KVCacheBlocks`, which the scheduler converts to block IDs per group. Or `None` if memory is short (the scheduler then preempts or waits).

## File map

| Path | What it does |
|---|---|
| `vllm/v1/core/kv_cache_manager.py` | `KVCacheManager`: the scheduler's single entry point (`get_computed_blocks`, `allocate_slots`, `free`, `cache_blocks`). Also `KVCacheBlocks`, the result type. |
| `vllm/v1/core/kv_cache_coordinator.py` | Coordinates several KV cache groups. Three variants: `KVCacheCoordinatorNoPrefixCache`, `UnitaryKVCacheCoordinator`, `HybridKVCacheCoordinator`. Owns the one `BlockPool`. |
| `vllm/v1/core/single_type_kv_cache_manager.py` | One manager per group with type-specific rules: `FullAttentionManager`, `SlidingWindowManager`, `ChunkedLocalAttentionManager`, `MambaManager`, `CrossAttentionManager`, `RSWAManager`, `SinkFullAttentionManager`, `CircularBufferManager`, HiSparse managers and others. |
| `vllm/v1/core/block_pool.py` | `BlockPool`: all `KVCacheBlock` objects, the free queue, the hash map, alloc/free/touch/evict, KV cache events. `BlockHashToBlockMap`. |
| `vllm/v1/core/kv_cache_utils.py` | `KVCacheBlock`, `FreeKVCacheBlockQueue`, block hashing (`hash_block_tokens`, `get_request_block_hasher`, extra keys), `NONE_HASH`, block-size resolution, capacity math. |
| `vllm/v1/core/kv_cache_planning.py` | Startup planning: group layers (`get_kv_cache_groups`), unify page sizes, compute bytes per block, `plan_kv_cache` (number of blocks), place tensors (`get_kv_cache_config_from_groups`). |
| `vllm/v1/core/kv_cache_config_builder.py` | `KVCacheConfigBuilder` interface. A platform can replace grouping and placement. |
| `vllm/v1/core/kv_cache_metrics.py` | `KVCacheMetricsCollector`: samples blocks and records lifetime, idle time and reuse gaps at eviction. |
| `vllm/v1/kv_cache_interface.py` | Data types: `KVCacheSpec`, `AttentionSpec`, `MLAAttentionSpec`, `MambaSpec`, `ManagerConfig`, `KVCacheLayerConfig`, `KVCacheGroup`, `KVCacheTensor`, `KVCacheConfig`. Shape and stride math (`compute_layer_kv_cache_shape_bytes`, `compute_layout_strides`, `create_kv_cache_views`). |
| `vllm/v1/kv_cache_layout.py` | `KVCacheLayout` enum: the physical order of the logical axes `[L, B, H, N, C]`. |
| `vllm/v1/token_buffer.py` | `TokenBuffer` (int32 array of token IDs) and `token_slice()`, used to read a block's tokens for hashing without making Python ints. |
| `vllm/config/cache.py` | `CacheConfig`: `block_size`, `gpu_memory_utilization`, `enable_prefix_caching`, hash algorithm, `prefix_match_unit`, and more. |
| `vllm/v1/engine/core.py` | `EngineCore._initialize_kv_caches()`: profiles memory, calls `plan_kv_cache`, resolves block sizes. Creates the request block hasher. |
| `vllm/v1/worker/gpu_worker.py` | `Worker.determine_available_memory()`: profile run that measures memory left for KV cache. |
| `vllm/v1/worker/utils.py` | `allocate_kv_cache()`: allocates the int8 buffer and creates per-layer views. |
| `vllm/v1/worker/gpu/block_table.py` | `BlockTables`: GPU block table per group and the Triton slot-mapping kernel. |

## How it works, step by step

### 1. What a block is

A **block** is a fixed number of token positions: `block_size` tokens. The default is `CacheConfig.DEFAULT_BLOCK_SIZE = 64` in `vllm/config/cache.py`. A platform can change it. `Platform` code in `vllm/platforms/interface.py` picks a size that all attention backends support, unless the user set `--block-size`. The examples below use 16 to keep numbers small.

One block ID covers the same token range in **every layer of one group**. If a group has 32 layers, block ID 7 means "32 small pages, one per layer, each holding 16 tokens". So a block is "`block_size` tokens, per layer, for all layers of the group".

Block ID 0 is special. `BlockPool.__init__()` pops the first block from the free queue and marks it `is_null = True`. This **null block** is a placeholder. Sliding-window and Mamba managers put it in block tables where a block was dropped. Its `ref_cnt` is never kept. `free_blocks()` skips it.

### 2. Physical layout of the KV tensor

`vllm/v1/kv_cache_interface.py` describes one layer's cache as a logical 4D view `[B, H, N, C]`:
- `B` = number of blocks.
- `H` = number of KV heads (`AttentionSpec.num_heads`, which is `num_kv_heads` or `num_head_slots`).
- `N` = number of stored states per block. For normal attention, one state per token, so `N = block_size`.
- `C` = bytes per (head, token) cell. For attention: `(head_size + head_size_v) * dtype_size` (see `AttentionSpec.state_content_size_bytes`). So **K and V of one token and one head sit side by side** in the last axis.

`compute_layer_kv_cache_shape_bytes()` returns this shape in bytes. The page size of one layer is `H * N * C` bytes (`KVCacheSpec.page_size_bytes`, maybe padded by `page_size_padded`).

Across layers, the logical shape is `[L, B, H, N, C]`. The memory order is chosen by `KVCacheLayout` in `vllm/v1/kv_cache_layout.py`. Each enum value is a stride permutation:

| Layout | Memory order | Note |
|---|---|---|
| `LBNHC` | `[L, B, N, H, C]` | First in `_DEFAULT_LAYOUT_PREFERENCE` (`vllm/v1/attention/backends/utils.py`). Legacy name `NHD`. |
| `LBHNC` | `[L, B, H, N, C]` | Legacy name `HND`. |
| `LHBNC` | `[L, H, B, N, C]` | |
| `BLHNC`, `BLNHC`, `BHLNC` | block outermost | All layers of one block are next to each other. |

`resolve_kv_cache_layout()` (in `vllm/v1/attention/backends/utils.py`) runs once in the engine core. It picks a layout that all workers' backends support. `VLLM_KV_CACHE_LAYOUT` can force one.

The worker allocates **one flat int8 buffer** (`_allocate_kv_cache_buffer()` in `vllm/v1/worker/utils.py`, `torch.zeros(size, dtype=torch.int8)`). Then `create_kv_cache_views()` uses `torch.as_strided` to make one `[B, H, N, C]` view per layer. Each `KVCacheTensor` gives the formula: layer `l`, block `b` starts at `offset + l * layer_stride + b * block_stride` bytes.

The FlashAttention backend then splits the view. In `vllm/v1/attention/backends/flash_attn.py`: `key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)`. So K is `[B, N, H, head_size]` and V is `[B, N, H, head_size_v]`.

<figure class="dg">
<svg viewBox="0 0 480 362" role="img" aria-label="One flat int8 buffer is split by layer, each layer by block. One block page of one layer is a grid of 8 KV heads by 16 tokens. Each cell holds K then V of one head and one token, 256 bytes each."><title>One flat int8 buffer is split by layer, each layer by block. One block page of one layer is a grid of 8 KV heads by 16 tokens. Each cell holds K then V of one head and one token, 256 bytes each.</title><desc>Each layer gets a [B, H, N, C] view into the same flat buffer; inside a cell, K and V of one token and one head sit side by side.</desc>
<defs><marker id="vl04a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One flat buffer, one view per layer</text>
<text class="s m" x="20" y="44">int8 buffer, layer-outer layout</text>
<rect class="bxa" x="20" y="52" width="110" height="28"/><text class="s" x="75" y="71" text-anchor="middle">layer 0</text>
<rect class="bx" x="130" y="52" width="110" height="28"/><text class="s" x="185" y="71" text-anchor="middle">layer 1</text>
<rect class="bx" x="240" y="52" width="110" height="28"/><text class="s" x="295" y="71" text-anchor="middle">…</text>
<rect class="bx" x="350" y="52" width="110" height="28"/><text class="s" x="405" y="71" text-anchor="middle">layer 31</text>
<path class="ln dash" d="M20,80 L20,108 M130,80 L460,108"/>
<rect class="bx" x="20" y="110" width="88" height="28"/><text class="s m" x="64" y="129" text-anchor="middle">blk 0</text>
<rect class="bxa" x="108" y="110" width="88" height="28"/><text class="s" x="152" y="129" text-anchor="middle">blk 1</text>
<rect class="bx" x="196" y="110" width="88" height="28"/><text class="s" x="240" y="129" text-anchor="middle">blk 2</text>
<rect class="bx" x="284" y="110" width="88" height="28"/><text class="s" x="328" y="129" text-anchor="middle">blk 3</text>
<rect class="bx" x="372" y="110" width="88" height="28"/><text class="s" x="416" y="129" text-anchor="middle">…</text>
<path class="ln dash" d="M108,138 L100,174 M196,138 L388,174"/>
<rect class="bx" x="100" y="176" width="288" height="112"/>
<line class="gr" x1="118" y1="176" x2="118" y2="288"/>
<line class="gr" x1="136" y1="176" x2="136" y2="288"/>
<line class="gr" x1="154" y1="176" x2="154" y2="288"/>
<line class="gr" x1="172" y1="176" x2="172" y2="288"/>
<line class="gr" x1="190" y1="176" x2="190" y2="288"/>
<line class="gr" x1="208" y1="176" x2="208" y2="288"/>
<line class="gr" x1="226" y1="176" x2="226" y2="288"/>
<line class="gr" x1="244" y1="176" x2="244" y2="288"/>
<line class="gr" x1="262" y1="176" x2="262" y2="288"/>
<line class="gr" x1="280" y1="176" x2="280" y2="288"/>
<line class="gr" x1="298" y1="176" x2="298" y2="288"/>
<line class="gr" x1="316" y1="176" x2="316" y2="288"/>
<line class="gr" x1="334" y1="176" x2="334" y2="288"/>
<line class="gr" x1="352" y1="176" x2="352" y2="288"/>
<line class="gr" x1="370" y1="176" x2="370" y2="288"/>
<line class="gr" x1="100" y1="190" x2="388" y2="190"/>
<line class="gr" x1="100" y1="204" x2="388" y2="204"/>
<line class="gr" x1="100" y1="218" x2="388" y2="218"/>
<line class="gr" x1="100" y1="232" x2="388" y2="232"/>
<line class="gr" x1="100" y1="246" x2="388" y2="246"/>
<line class="gr" x1="100" y1="260" x2="388" y2="260"/>
<line class="gr" x1="100" y1="274" x2="388" y2="274"/>
<rect class="bxa" x="100" y="176" width="18" height="14"/>
<text class="s" x="20" y="226">8 KV</text><text class="s" x="20" y="242">heads</text>
<text class="s" x="244" y="304" text-anchor="middle">16 tokens (N = block_size)</text>
<text class="s m" x="430" y="184" text-anchor="middle">1 cell</text>
<path class="ln" d="M118,183 C200,150 360,150 398,198" marker-end="url(#vl04a)"/>
<rect class="bxa" x="400" y="192" width="60" height="30"/><text class="s" x="430" y="212" text-anchor="middle">K 256B</text>
<rect class="bxo" x="400" y="222" width="60" height="30"/><text class="s" x="430" y="242" text-anchor="middle">V 256B</text>
<text class="s mono" x="20" y="330">start = offset + l·layer_stride + b·block_stride</text>
<text class="s" x="20" y="352">page = 8 × 16 × 512 B = 64 KiB per layer</text>
</svg>
<figcaption>Each layer gets a [B, H, N, C] view into the same flat buffer; inside a cell, K and V of one token and one head sit side by side.</figcaption>
</figure>

A manager block can be cut into smaller **kernel blocks** when a kernel needs a smaller block. `create_kv_cache_views()` divides `block_stride` by the ratio, and `group_kernel_blocks()` views it back. This only works when blocks are contiguous pages (it raises an error otherwise).

### 3. Layers, specs, managers and groups

Each attention layer reports what it needs. For example `Attention.get_kv_cache_config()` in `vllm/model_executor/layers/attention/attention.py` returns:
- `FullAttentionManager.layer_config(AttentionSpec(...))` for normal layers, or
- `SlidingWindowManager.layer_config(spec, sliding_window=...)` for sliding-window layers.

Mamba layers return `MambaManager.layer_config(...)` (`vllm/model_executor/layers/mamba/abstract.py`).

A `KVCacheLayerConfig` has two parts:
- `spec: KVCacheSpec` — the **memory format** (block size, heads, dtype, page size).
- `manager_config: ManagerConfig` — the **allocation policy**: the `SingleTypeKVCacheManager` subclass and its frozen `Params` (for example `sliding_window`).

At this commit, the attention type is **not** a spec subclass. There is no `FullAttentionSpec` or `SlidingWindowSpec` class. The type lives in `manager_config.manager_cls`. Spec classes are `AttentionSpec`, `MLAAttentionSpec`, `HiddenStateCacheSpec`, `MambaSpec`, `ComponentSpec`, `MultiComponentSpec` and HiSparse page specs.

A **KV cache group** (`KVCacheGroup`) is a set of layers that share **one block table**. They must share the manager config, block size and DCP sharding (`can_share_block_table()` in `kv_cache_planning.py`). For a plain Llama model, all layers form one group. For a hybrid model, there are several groups.

### 4. Startup: grouping layers

`EngineCore._initialize_kv_caches()` in `vllm/v1/engine/core.py` runs this order:

1. `model_executor.get_kv_cache_layer_configs()` — collect each worker's layer configs.
2. `resolve_kv_cache_layout(...)` — pick the memory layout.
3. `get_global_kv_cache_groups()` (`kv_cache_planning.py`) — merge all workers' layers and group them.
4. `model_executor.determine_available_memory()` — profile.
5. `plan_kv_cache(...)` — compute `num_blocks` and place tensors.
6. `resolve_kv_cache_block_sizes()` and `resolve_cache_hit_alignment_tokens()` — set `hash_block_size`.
7. `model_executor.initialize_from_config(worker_configs)` — workers allocate memory.

Grouping is done by `get_kv_cache_groups()`:
- If `--disable-hybrid-kv-cache-manager` is set, `unify_hybrid_kv_cache_specs()` turns local-attention layers into full attention.
- If all layers can share a block table, there is **one group**.
- With a block-outermost layout and mixed page sizes, `_get_packed_kv_cache_groups()` packs groups.
- Otherwise `unify_kv_cache_spec_page_size()` makes every layer's page the same size. It grows `block_size` of the smaller layers, or pads the page (always pads for `MambaSpec`). Then `_get_kv_cache_groups_uniform_page_size()` splits layers into groups with the same layer count.

Example from the docstring of `_get_kv_cache_groups_uniform_page_size()`: 10 full-attention layers and 20 sliding-window layers. Buckets are `(full x10)` and `(sw x20)`. The group size is 10 (the minimum). So there are 3 groups: one full group and two sliding-window groups of 10 layers each. Layers are dealt with `layers[i::num_groups]`, so pipeline stages stay balanced. Missing layers are filled with padding (a warning shows the wasted percent).

### 5. Startup: how many blocks fit

**Measure free memory.** `Worker.determine_available_memory()` in `vllm/v1/worker/gpu_worker.py`:
- `requested_memory = ceil(total_memory * gpu_memory_utilization)` (`request_memory()` in `vllm/v1/worker/utils.py`; default utilization 0.92 without the extensible KV cache).
- Run `model_runner.profile_run()` with dummy inputs inside `memory_profiling(...)`. This measures weights, peak activations and other non-KV memory.
- Optionally estimate CUDA graph memory (`profile_cudagraph_memory()`).
- `available_kv_cache_memory_bytes = requested_memory - non_kv_cache_memory - cudagraph_memory_estimate`.
- If `kv_cache_memory_bytes` is set, it is used directly and utilization is ignored.

**Bytes per block.** `_pool_bytes_per_block_from_builder()` asks the builder to place exactly one block and reads the size of the single device buffer. With the default builder this is `_get_kv_cache_bytes_per_block()`:
- Layer-outer layouts: the max over groups of the sum of each layer's (aligned) page size.
- Block-outer layouts: the max group page size, rounded up to the stride alignment.

Important: **groups overlay the same memory**. `get_kv_cache_config_from_groups()` starts every group at byte 0 of the same buffer. A block ID belongs to exactly one group at a time, so overlap is safe. That is why bytes per block is the **max** over groups, not the sum. All groups draw block IDs from one shared `BlockPool`.

**Block count.** In `plan_kv_cache()`:
- `stage_memory` is the minimum available memory over the workers of each pipeline stage.
- `num_gpu_blocks_override` replaces it with `override * bytes_per_block`.
- `_fit_and_check_kv_cache_memory()` checks that at least one `max_model_len` request fits (minus the null block). If the user set `max_model_len = -1`, it first auto-fits `max_model_len` to the memory.
- `num_blocks = min(memory // block_bytes)` over stages. Every worker uses the same count, because one scheduler controls them all.

Then `update_kv_cache_capacity()` logs "KV cache size: N tokens" and "Maximum concurrency". `get_max_concurrency_for_kv_cache_config()` computes `num_blocks / sum(blocks per request at max_model_len over all groups)`.

### 6. Block hashing for prefix caching

**Hash function.** `EngineCore.__init__` reads `cache_config.prefix_caching_hash_algo` (default `"sha256"`) via `get_hash_fn_by_name()` in `vllm/utils/hashing.py`. `sha256` pickles the input and hashes it. `sha256_cbor` uses canonical CBOR. `xxhash` and `xxhash_cbor` are faster but not cryptographic.

**The seed.** `init_none_hash()` sets the global `NONE_HASH`. It is the "parent" of the first block. For sha256 the seed is the fixed string `"vllm-none-hash"`, so separate processes compute the same hashes and can share caches. For xxhash the seed is random per process (unless `PYTHONHASHSEED` is set), to stop an attacker from building collisions offline.

**One block hash.** `hash_block_tokens()` in `kv_cache_utils.py`:

```
block_hash = hash_fn((parent_block_hash or NONE_HASH, tuple(block_token_ids), extra_keys))
```

Because each hash includes the parent hash, block `i`'s hash fingerprints **all tokens from 0 to the end of block i**. Two blocks with the same tokens but different earlier text get different hashes.

<figure class="dg">
<svg viewBox="0 0 480 362" role="img" aria-label="Block hash chain for a 70-token prompt. NONE_HASH is the parent of H0. Each hash H0 to H3 takes the parent hash and 16 tokens. Tokens 64 to 69 form a partial block with no hash."><title>Block hash chain for a 70-token prompt. NONE_HASH is the parent of H0. Each hash H0 to H3 takes the parent hash and 16 tokens. Tokens 64 to 69 form a partial block with no hash.</title><desc>Each hash takes its parent hash as input, so block i's hash stands for every token from 0 to the end of block i.</desc>
<defs><marker id="vl04b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl04c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Chained block hashes (70 tokens)</text>
<text class="s mono" x="20" y="46">H = hash(parent, 16 tokens, extra_keys)</text>
<rect class="bx" x="320" y="58" width="140" height="28" rx="4"/><text class="s mono" x="390" y="77" text-anchor="middle">NONE_HASH</text>
<path class="la" d="M390,86 V98" marker-end="url(#vl04c)"/>
<text class="s m" x="20" y="120">block 0</text>
<rect class="bx" x="150" y="100" width="120" height="30"/><text class="s mono" x="210" y="120" text-anchor="middle">t0..t15</text>
<path class="ln" d="M270,115 H318" marker-end="url(#vl04b)"/>
<rect class="bxa" x="320" y="100" width="140" height="30" rx="4"/><text class="mono" x="390" y="120" text-anchor="middle">H0</text>
<path class="la" d="M390,130 V146" marker-end="url(#vl04c)"/>
<text class="s m" x="20" y="168">block 1</text>
<rect class="bx" x="150" y="148" width="120" height="30"/><text class="s mono" x="210" y="168" text-anchor="middle">t16..t31</text>
<path class="ln" d="M270,163 H318" marker-end="url(#vl04b)"/>
<rect class="bxa" x="320" y="148" width="140" height="30" rx="4"/><text class="mono" x="390" y="168" text-anchor="middle">H1</text>
<path class="la" d="M390,178 V194" marker-end="url(#vl04c)"/>
<text class="s m" x="20" y="216">block 2</text>
<rect class="bx" x="150" y="196" width="120" height="30"/><text class="s mono" x="210" y="216" text-anchor="middle">t32..t47</text>
<path class="ln" d="M270,211 H318" marker-end="url(#vl04b)"/>
<rect class="bxa" x="320" y="196" width="140" height="30" rx="4"/><text class="mono" x="390" y="216" text-anchor="middle">H2</text>
<path class="la" d="M390,226 V242" marker-end="url(#vl04c)"/>
<text class="s m" x="20" y="264">block 3</text>
<rect class="bx" x="150" y="244" width="120" height="30"/><text class="s mono" x="210" y="264" text-anchor="middle">t48..t63</text>
<path class="ln" d="M270,259 H318" marker-end="url(#vl04b)"/>
<rect class="bxa" x="320" y="244" width="140" height="30" rx="4"/><text class="mono" x="390" y="264" text-anchor="middle">H3</text>
<text class="s m" x="20" y="312">block 4</text>
<rect class="bx dash" x="150" y="292" width="120" height="30"/><text class="s mono" x="210" y="312" text-anchor="middle">t64..t69</text>
<text class="s wa" x="320" y="312">no hash: partial</text>
<text class="s m" x="20" y="350">Change one token in block 1: H1, H2, H3 all change.</text>
</svg>
<figcaption>Each hash takes its parent hash as input, so block i's hash stands for every token from 0 to the end of block i.</figcaption>
</figure>

**Extra keys.** `generate_block_hash_extra_keys()` adds what else makes the KV different:
- LoRA: `("lora", lora_name, lora_path)` on every block (`_gen_lora_extra_hash_keys`). The path is included, so re-pointing a LoRA name at another adapter does not reuse old KV.
- Multimodal: `("mm", mm_feature.identifier, offset - start_token_idx)` for each image/audio item that overlaps the block (`_gen_mm_extra_hash_keys`). The offset keeps keys distinct when the same item sits at a different position.
- Cache salt: `("cache_salt", request.cache_salt)` only on the **first** block (`start_token_idx == 0`). Because of chaining, the salt then changes every later hash too. This isolates tenants.
- Prompt embeddings: `("prompt_embeds", sha256(block embeddings))`.

If there are no extra keys, the value is `None`.

**When hashes are computed.** `get_request_block_hasher()` returns a closure. `Request.update_block_hashes()` (`vllm/v1/request.py`) calls it at creation and each time tokens are appended. It hashes only **full** blocks of `hash_block_size` tokens. It continues from `len(request.block_hashes)`. It reads tokens with `token_slice(request._all_token_ids, start, end)` from `vllm/v1/token_buffer.py`, which avoids making Python ints. The frontend can also send precomputed prompt hashes; `frontend_block_hashes()` accepts them only if the count matches.

With `num_hash_lookahead_tokens = L > 0` (some drafters), each hash also covers the next `L` tokens, so a block's hash appears only after those tokens exist.

**Hash plus group.** Each group has its own block table. So the map key is `BlockHashWithGroupId = block_hash + group_id.to_bytes(4, "big")` (`make_block_hash_with_group_id()`). Bytes, not tuples, for speed.

### 7. The data structures in the pool

**`KVCacheBlock`** (`kv_cache_utils.py`, a `slots=True` dataclass) is the metadata of one block. It holds no tensor data. Fields are in the table under "Key data structures".

**`FreeKVCacheBlockQueue`** is a hand-made doubly linked list. It uses the `prev_free_block` / `next_free_block` fields inside the blocks, plus a fake head and fake tail. It does not allocate Python objects. Why not `collections.deque`? Because `remove(block)` from the middle must be O(1). A prefix hit "touches" a free cached block and must pull it out of the queue at any position.

At start, the queue is in block ID order. The **front** is evicted first. The queue has three zones:

1. Front: **uncached** free blocks. `BlockPool.free_blocks()` puts blocks with no hash here with `prepend_n()` (LIFO reuse, for GPU locality).
2. Middle: **deprioritized** cached blocks, inserted with `insert_before_cached()` (used by `deprioritize_blocks()`, for example old Mamba states).
3. Back: **cached** blocks in LRU order, added with `append_n()`. `_cached_head` marks where this zone starts.

**`BlockHashToBlockMap`** maps `BlockHashWithGroupId` to a block ID. Duplicates are allowed: if two blocks end up with the same hash, the extra IDs go to `_dup_ids`. vLLM does not merge duplicates, because block tables must be **append-only** (a block ID already given to a worker must not change).

**`BlockPool`** holds `blocks` (list of all `KVCacheBlock`), `free_block_queue`, `cached_block_hash_to_block`, `cached_block_hashes_by_block` (secondary hashes for partial entries), `null_block`, the KV event queue and the metrics collector.

### 8. Allocation: `get_new_blocks()`

`BlockPool.get_new_blocks(n)`:
1. Raise if fewer than `n` free blocks.
2. `free_block_queue.popleft_n(n)` takes `n` blocks from the front.
3. For each block that still has a hash, `_maybe_evict_cached_block()` removes all its hash keys from the map and emits `BlockRemoved` events. This is **eviction**: the old content is now lost to the cache.
4. Set `ref_cnt = 1`.
5. Sort the blocks by `block_id`, so KV transfer tools can merge neighbour ranges.

### 9. Prefix hit: `touch()`

`BlockPool.touch(blocks)`: for each non-null block, if `ref_cnt == 0`, remove it from the free queue. Then `ref_cnt += 1`. After this, the block cannot be evicted.

### 10. Free: `free_blocks()`

`BlockPool.free_blocks(ordered_blocks)`: for each block, `ref_cnt -= 1`. When it reaches 0:
- no hash (or caching off) → `prepend_n` to the front (reuse first);
- has a hash → `append_n` to the back (keep for future hits).

`SingleTypeKVCacheManager.free()` calls it with `reversed(blocks)`. So the **last** block of a request enters the LRU tail first, and the **first** block enters last. The first block is the most likely to be shared (it is the shortest prefix), so it is evicted last.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Life of a block. get_new_blocks pops from the queue front and drops any old hash. Freed blocks with ref_cnt 0 go to the front if they have no hash, or to the LRU tail if hashed. A prefix hit touches a cached free block and removes it from the queue."><title>Life of a block. get_new_blocks pops from the queue front and drops any old hash. Freed blocks with ref_cnt 0 go to the front if they have no hash, or to the LRU tail if hashed. A prefix hit touches a cached free block and removes it from the queue.</title><desc>A free block keeps its hash in the queue, so a later prefix hit can take it back until it reaches the front and is reused.</desc>
<defs><marker id="vl04d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl04e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="vl04f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Life of a block in the BlockPool</text>
<rect class="bxa" x="140" y="56" width="200" height="50" rx="6"/>
<text class="s" x="240" y="76" text-anchor="middle">in use: ref_cnt ≥ 1</text>
<text class="s m" x="240" y="96" text-anchor="middle">touch +1, free −1</text>
<path class="la" d="M40,228 V82 H138" marker-end="url(#vl04e)"/>
<text class="s ac" x="48" y="124">pop front</text>
<text class="s wa" x="48" y="142">drop old hash</text>
<path class="ln" d="M160,108 V226" marker-end="url(#vl04d)"/>
<text class="s" x="154" y="184" text-anchor="end">ref 0, no hash</text>
<text class="s mono" x="154" y="202" text-anchor="end">prepend_n</text>
<path class="lo" d="M320,108 V226" marker-end="url(#vl04f)"/>
<text class="s" x="328" y="190">ref 0, hashed</text>
<text class="s mono" x="328" y="208">append_n</text>
<path class="la" d="M430,228 V82 H342" marker-end="url(#vl04e)"/>
<text class="s ac" x="422" y="124" text-anchor="end">prefix hit:</text>
<text class="s ac mono" x="422" y="142" text-anchor="end">touch()</text>
<rect class="bx" x="20" y="230" width="180" height="36"/><text class="s" x="110" y="253" text-anchor="middle">uncached</text>
<rect class="bx dash" x="200" y="230" width="90" height="36"/><text class="s m" x="245" y="253" text-anchor="middle">deprio.</text>
<rect class="bxo" x="290" y="230" width="170" height="36"/><text class="s" x="375" y="253" text-anchor="middle">cached, LRU</text>
<text class="s m" x="20" y="288">front: reused, evicted first</text>
<text class="s m" x="460" y="288" text-anchor="end">back: evicted last</text>
<text class="s m" x="20" y="316">FreeKVCacheBlockQueue: O(1) remove from the middle.</text>
</svg>
<figcaption>A free block keeps its hash in the queue, so a later prefix hit can take it back until it reaches the front and is reused.</figcaption>
</figure>

The scheduler may defer frees: `Scheduler._free_request_blocks()` uses `pop_blocks_for_free()` when an in-flight GPU step may still write the blocks, and frees them later in `_drain_deferred_frees()`.

### 11. The coordinator

`get_kv_cache_coordinator()` picks:
- `KVCacheCoordinatorNoPrefixCache` if caching is off (any number of groups, never hits).
- `UnitaryKVCacheCoordinator` for exactly one group. It asserts `hash_block_size == block_size`.
- `HybridKVCacheCoordinator` for several groups.

The base `KVCacheCoordinator.__init__` creates the single `BlockPool` and one `SingleTypeKVCacheManager` per group (`create_single_type_manager()`). All other operations loop over the managers: `get_num_blocks_to_allocate`, `allocate_new_computed_blocks`, `allocate_new_blocks`, `cache_blocks`, `free`, `remove_skipped_blocks`.

`allocate_new_computed_blocks()` uses **two phases**. First it touches the cache hits of **all** groups. Then it allocates blocks for external (connector) tokens. This stops one group's allocation from evicting another group's not-yet-touched hits (issue #33775 in the code comment).

### 12. `get_computed_blocks()`: find the cache hit

`KVCacheManager.get_computed_blocks(request)`:
1. If caching is off or the request skips cache reads (`prefix_cache_hit_limit == 0`, for example prompt logprobs or `skip_reading_prefix_cache`), return empty.
2. `max_cache_hit_length = request.get_max_cache_hit_length()`. This is `num_tokens - 1` at most. The **last token is always recomputed**, because the model must produce logits for it.
3. `coordinator.find_longest_cache_hit(request.block_hashes, max_cache_hit_length, num_tokens)`.
4. Return `(KVCacheBlocks, num_computed_tokens, shared_prefix_boundary)`.

This call takes **no** references. Touching happens later in `allocate_slots`. `get_num_cached_tokens()` is a pure probe with the same rule.

**Full attention** (`FullAttentionManager.find_longest_cache_hit()`): scan hashes from the left. For each of the first `max_length // block_size` hashes, call `block_pool.get_cached_block(hash, group_ids)`. Stop at the first miss. A miss at block `i` means every later block also misses, because hashes are chained. In fine-grained mode (hybrid with Mamba, `alignment_tokens < block_size`), a phase 2 also probes boundaries inside the next block.

**Sliding window** (`SlidingWindowManager.find_longest_cache_hit()`): scan from the **right**. A hit needs only the last `cdiv(sliding_window - 1 + extra_retained_tokens, block_size)` contiguous blocks. Earlier positions are filled with the null block. Example from the base-class docstring: block size 4, window 8 gives `[NULL, NULL, Block7, Block8]`.

**Mamba** (`MambaManager.find_longest_cache_hit()`): scan from the right and stop at the **first** cached state. Mamba keeps one recurrent state, not per-token KV. Earlier slots are null blocks.

**Hybrid** (`HybridKVCacheCoordinator.find_longest_cache_hit()`): a **fixed-point loop**. Start with `hit_length = max_cache_hit_length`. Ask each group type for the longest hit not longer than the current length. Each answer can only shrink it. If any group shrank it, run all groups again. Stop when nothing changes. Full attention is sorted first, because its left-to-right scan gives a tight bound fast, and it is searched only once (it is "downward-closed": any shorter prefix of a hit is also a hit). With exactly one full group plus one other group (`is_simple_hybrid`), one pass is enough. At the end, full-attention block lists are cut to `cdiv(hit_length, block_size)`. The difference between the longest single-group hit and the final hit is returned as `num_uncached_common_prefix_tokens`, used for the `shared_prefix_boundary`.

### 13. `allocate_slots()`: get room for new tokens

`KVCacheManager.allocate_slots(request, num_new_tokens, num_new_computed_tokens, new_computed_blocks, num_lookahead_tokens, num_external_computed_tokens, ...)`. The docstring has this layout:

```
| < comp > | < new_comp > | < ext_comp > | < new > | < lookahead > |
                                         |   < to be computed >    |
           |              < to be allocated >                      |
```

- `comp` = `request.num_computed_tokens` (already done).
- `new_comp` = tokens just found in the local prefix cache.
- `ext_comp` = tokens a KV connector will load.
- `new` = tokens to compute now (may include draft tokens).
- `lookahead` = extra slots for speculative decoding.

Steps:
1. If there is a hit on a block that was cached in this same step and is not yet written on the GPU (`has_unmaterialized_hit`), return `None`. This only matters for partial hits that need a copy before the forward pass.
2. Compute the watermark. For `WAITING` or `PREEMPTED` requests, keep `watermark * num_blocks` blocks free (`--watermark`, default 0).
3. Optionally check that the **full** sequence fits (`full_sequence_must_fit`).
4. `coordinator.remove_skipped_blocks(...)`: free blocks that fell outside the attention window (sliding window, chunked local). They are replaced with the null block. This runs first, so fewer cached blocks are evicted.
5. `coordinator.get_num_blocks_to_allocate(...)`: count new blocks. The base rule is `cdiv(num_tokens, block_size) - blocks already held`. It also counts cache-hit blocks that sit in the free queue (`ref_cnt == 0`), because touching them removes them from the free count.
6. If `required > free - reserved_blocks`, return `None` (unless a reclaim hook frees space).
7. `coordinator.allocate_new_computed_blocks(...)`: touch the hits and add them to `req_to_blocks`.
8. `coordinator.allocate_new_blocks(...)`: pop new blocks from the pool.
9. If `delay_cache_blocks` (async P/D load), return now.
10. `coordinator.cache_blocks(request, min(total_computed + num_new_tokens, request.num_tokens))`. Capping at `request.num_tokens` means unverified draft tokens are never cached.
11. Return the new blocks as `KVCacheBlocks`.

Note: blocks are cached (hash registered) at **scheduling time**, before the forward pass writes them. A later request in the same step can hit them. This is safe for full blocks because the attention layer writes KV (`reshape_and_cache`) before it reads (comment in `has_unmaterialized_hit`). `BlockPool._unmaterialized_block_ids` tracks such blocks until `new_step_starts()`.

### 14. `cache_blocks()`: register full blocks

`SingleTypeKVCacheManager.cache_blocks()`:
- `num_full_blocks = min(num_tokens, len(block_hashes) * hash_block_size) // block_size`.
- Skip blocks before `num_cached_block[request_id]` (already cached).
- Build an optional `block_mask` with `reachable_block_mask()` (sliding window and Mamba keep only blocks that can serve a hit).
- Call `BlockPool.cache_full_blocks()`. For each new full, non-null block, it sets `block.block_hash` and `block_hash_num_tokens`, and inserts it in `BlockHashToBlockMap`. With KV events on, it queues a `BlockStored` event.

Partial last blocks are never cached by the default path. They are only full-block hits. (Fine-grained Mamba hybrids add partial entries with `cache_partial_block()`.)

### 15. Partial hits and copy-on-write

In fine-grained hybrid mode, a hit can end **inside** a full-attention block. That block is shared and cannot be written. `add_local_computed_blocks()` records it in `_partial_hit_reqs`. Then `allocate_new_blocks()` takes one extra block and calls `_apply_cow()`. The request's table now points at the private copy. The pair `(source, copy)` goes to `_pending_cow_copies`, and the worker copies the bytes before the forward pass (`KVCacheManager.take_kv_cache_block_copies()`).

### 16. Hybrid models in practice

Each group has its own manager and rules:

| Manager | Policy | Frees blocks early? | Hit search |
|---|---|---|---|
| `FullAttentionManager` | all past tokens | no | left to right |
| `SlidingWindowManager` | last `sliding_window` tokens | yes: `get_num_skipped_tokens(n) = max(0, n - (sliding_window - 1 + extra_retained_tokens))` | right to left, needs a window of contiguous blocks |
| `ChunkedLocalAttentionManager` | attention within fixed chunks | yes | own rule |
| `MambaManager` | one recurrent state | keeps only needed states | right to left, last match |
| `CrossAttentionManager` | encoder tokens, static | no | no prefix caching |

Example from `docs/design/hybrid_kv_cache_manager.md`, confirmed by the code formula: block size 16, window 32, request length 112. Full group: `cdiv(112, 16) = 7` blocks. Each sliding-window group: skipped tokens `112 - 31 = 81`, so `81 // 16 = 5` blocks become null, 2 real blocks stay. Total 7 + 2 + 2 = 11 blocks.

<figure class="dg">
<svg viewBox="0 0 480 278" role="img" aria-label="Hybrid example with 112 tokens and block size 16. The full-attention group holds 7 real blocks. Each of two sliding-window groups holds 5 null blocks and 2 real blocks. Total 11 blocks."><title>Hybrid example with 112 tokens and block size 16. The full-attention group holds 7 real blocks. Each of two sliding-window groups holds 5 null blocks and 2 real blocks. Total 11 blocks.</title><desc>Sliding-window groups swap blocks outside the window for the null block, so they hold only 2 real blocks each.</desc>
<text class="h" x="20" y="24">Hybrid: 112 tokens, block 16, window 32</text>
<text class="s" x="20" y="73">full</text><text class="s" x="20" y="119">SW 1</text><text class="s" x="20" y="165">SW 2</text>
<rect class="bxa" x="90" y="52" width="52" height="32"/><text class="s" x="116" y="73" text-anchor="middle">0</text><rect class="bxa" x="142" y="52" width="52" height="32"/><text class="s" x="168" y="73" text-anchor="middle">1</text><rect class="bxa" x="194" y="52" width="52" height="32"/><text class="s" x="220" y="73" text-anchor="middle">2</text><rect class="bxa" x="246" y="52" width="52" height="32"/><text class="s" x="272" y="73" text-anchor="middle">3</text><rect class="bxa" x="298" y="52" width="52" height="32"/><text class="s" x="324" y="73" text-anchor="middle">4</text><rect class="bxa" x="350" y="52" width="52" height="32"/><text class="s" x="376" y="73" text-anchor="middle">5</text><rect class="bxa" x="402" y="52" width="52" height="32"/><text class="s" x="428" y="73" text-anchor="middle">6</text><rect class="bx dash" x="90" y="98" width="52" height="32"/><text class="s m" x="116" y="119" text-anchor="middle">null</text><rect class="bx dash" x="142" y="98" width="52" height="32"/><text class="s m" x="168" y="119" text-anchor="middle">null</text><rect class="bx dash" x="194" y="98" width="52" height="32"/><text class="s m" x="220" y="119" text-anchor="middle">null</text><rect class="bx dash" x="246" y="98" width="52" height="32"/><text class="s m" x="272" y="119" text-anchor="middle">null</text><rect class="bx dash" x="298" y="98" width="52" height="32"/><text class="s m" x="324" y="119" text-anchor="middle">null</text><rect class="bxo" x="350" y="98" width="52" height="32"/><text class="s" x="376" y="119" text-anchor="middle">5</text><rect class="bxo" x="402" y="98" width="52" height="32"/><text class="s" x="428" y="119" text-anchor="middle">6</text><rect class="bx dash" x="90" y="144" width="52" height="32"/><text class="s m" x="116" y="165" text-anchor="middle">null</text><rect class="bx dash" x="142" y="144" width="52" height="32"/><text class="s m" x="168" y="165" text-anchor="middle">null</text><rect class="bx dash" x="194" y="144" width="52" height="32"/><text class="s m" x="220" y="165" text-anchor="middle">null</text><rect class="bx dash" x="246" y="144" width="52" height="32"/><text class="s m" x="272" y="165" text-anchor="middle">null</text><rect class="bx dash" x="298" y="144" width="52" height="32"/><text class="s m" x="324" y="165" text-anchor="middle">null</text><rect class="bxo" x="350" y="144" width="52" height="32"/><text class="s" x="376" y="165" text-anchor="middle">5</text><rect class="bxo" x="402" y="144" width="52" height="32"/><text class="s" x="428" y="165" text-anchor="middle">6</text>
<text class="s m" x="90" y="194" text-anchor="middle">0</text><text class="s m" x="142" y="194" text-anchor="middle">16</text><text class="s m" x="194" y="194" text-anchor="middle">32</text><text class="s m" x="246" y="194" text-anchor="middle">48</text><text class="s m" x="298" y="194" text-anchor="middle">64</text><text class="s m" x="350" y="194" text-anchor="middle">80</text><text class="s m" x="402" y="194" text-anchor="middle">96</text><text class="s m" x="454" y="194" text-anchor="middle">112</text>
<text class="s m" x="270" y="212" text-anchor="middle">token position</text>
<text class="s" x="20" y="236">full: cdiv(112, 16) = 7 blocks</text>
<text class="s" x="20" y="254">SW: 112 − 31 = 81 skipped, 81 // 16 = 5 null</text>
<text class="s ok" x="20" y="272">total = 7 + 2 + 2 = 11 blocks</text>
</svg>
<figcaption>Sliding-window groups swap blocks outside the window for the null block, so they hold only 2 real blocks each.</figcaption>
</figure>

For Mamba, a state's page size comes from the state shapes, not from tokens. So `unify_kv_cache_spec_page_size()` pads the Mamba page, or the attention block size is raised to match (see `resolve_mamba_block_size()` and `Platform` "Phase 2" alignment). `resolve_kv_cache_block_sizes()` then sets the **scheduler block size** to the LCM of group block sizes and the **hash block size** to the GCD of prefix-cacheable group block sizes (or `--prefix-match-unit`). `BlockHashListWithBlockSize` lets a group with a larger block use the fine hashes directly: the hash at the last fine boundary inside a big block already covers its whole prefix.

### 17. The block table on the worker

The scheduler sends block IDs, not blocks:
- New request: `NewRequestData.block_ids: tuple[list[int], ...]` (one list per group), in `vllm/v1/core/sched/output.py`.
- Running request: `CachedRequestData.new_block_ids` (only the newly added IDs; tables are append-only).

`KVCacheBlocks.get_block_ids()` converts blocks to IDs per group.

On the worker, `BlockTables` (`vllm/v1/worker/gpu/block_table.py`) keeps one int32 tensor `[max_num_reqs, max_num_blocks]` per group. `append_block_ids()` stages writes. `apply_staged_writes()` applies them (one fused kernel for many groups).

`_compute_slot_mappings_kernel` (Triton) turns each token position into a **slot**:

```
block_index  = position // block_size
block_offset = position %  block_size
slot         = block_table[req, block_index] * block_size + block_offset
```

Padding tokens get `PAD_ID`. The attention backend writes new K/V into these slots and reads past K/V through the block table.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Slot mapping for request A with block table 1, 2, 3, 4, 5. Token 20 is in logical block 1 at offset 4, which maps to physical block 2 and slot 36. Token 69 maps to block 5 and slot 85."><title>Slot mapping for request A with block table 1, 2, 3, 4, 5. Token 20 is in logical block 1 at offset 4, which maps to physical block 2 and slot 36. Token 69 maps to block 5 and slot 85.</title><desc>The block table turns a logical block index into a physical block id; the slot is that id times 16 plus the offset.</desc>
<defs><marker id="vl04g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Slot mapping (request A, block 16)</text>
<text class="s m" x="20" y="52">token position → logical block index</text>
<rect class="bx" x="20" y="60" width="80" height="30"/><text class="s" x="60" y="80" text-anchor="middle">0</text>
<rect class="bx" x="100" y="60" width="80" height="30"/><text class="s" x="148" y="80" text-anchor="middle">1</text>
<rect class="bx" x="180" y="60" width="80" height="30"/><text class="s" x="220" y="80" text-anchor="middle">2</text>
<rect class="bx" x="260" y="60" width="80" height="30"/><text class="s" x="300" y="80" text-anchor="middle">3</text>
<rect class="bx" x="340" y="60" width="30" height="30"/><text class="s" x="352" y="80" text-anchor="middle">4</text>
<path class="la" d="M120,60 V90 M365,60 V90"/>
<text class="s m" x="20" y="106">0</text><text class="s m" x="100" y="106">16</text><text class="s m" x="180" y="106">32</text><text class="s m" x="260" y="106">48</text><text class="s m" x="340" y="106">64</text>
<path class="la" d="M120,92 L136,128" marker-end="url(#vl04g)"/>
<path class="la" d="M365,92 L357,128" marker-end="url(#vl04g)"/>
<text class="s m" x="380" y="80">70 tokens</text>
<rect class="bxa" x="20" y="130" width="80" height="30"/><text class="s" x="60" y="150" text-anchor="middle">1</text>
<rect class="bxa" x="100" y="130" width="80" height="30"/><text class="s" x="140" y="150" text-anchor="middle">2</text>
<rect class="bxa" x="180" y="130" width="80" height="30"/><text class="s" x="220" y="150" text-anchor="middle">3</text>
<rect class="bxa" x="260" y="130" width="80" height="30"/><text class="s" x="300" y="150" text-anchor="middle">4</text>
<rect class="bxa" x="340" y="130" width="30" height="30"/><text class="s" x="355" y="150" text-anchor="middle">5</text>
<text class="s m" x="380" y="150">table row</text>
<text class="s mono" x="20" y="190">token 20: index 1, offset 4</text>
<text class="s mono ac" x="20" y="210">slot = 2 × 16 + 4 = 36</text>
<text class="s mono" x="20" y="236">token 69: index 4, offset 5 → 5 × 16 + 5 = 85</text>
</svg>
<figcaption>The block table turns a logical block index into a physical block id; the slot is that id times 16 plus the offset.</figcaption>
</figure>

### 18. Worked numeric example (block_size 16, 70-token prompt)

Setup: one full-attention group. `block_size = hash_block_size = 16`. Prefix caching on. The model is Llama-3-8B-like: 32 layers, 8 KV heads, head size 128, bf16.

**Memory per block.** One layer page: `H * N * C = 8 * 16 * (128 + 128) * 2 = 65,536` bytes (64 KiB). One block ID across 32 layers: `32 * 64 KiB = 2 MiB`. If profiling leaves 20 GiB, `num_blocks = 20 GiB / 2 MiB = 10,240`. Block 0 is the null block, so 10,239 are usable. That is 163,824 token slots.

**Hashes of request A.** 70 tokens give `70 // 16 = 4` full blocks:
- `H0 = hash((NONE_HASH, (t0..t15), None))`
- `H1 = hash((H0, (t16..t31), None))`
- `H2 = hash((H1, (t32..t47), None))`
- `H3 = hash((H2, (t48..t63), None))`

Tokens 64–69 (6 tokens) are a partial block. They get no hash.

**Request A, empty cache.**
- `get_computed_blocks`: `max_cache_hit_length = 69`. Probe `69 // 16 = 4` hashes. All miss. Hit = 0.
- `allocate_slots(num_new_tokens=70)`: need `cdiv(70, 16) = 5` blocks. A fresh pool pops IDs `[1, 2, 3, 4, 5]`. Each has `ref_cnt = 1`.
- `cache_blocks(70)`: `num_full_blocks = min(70, 4 * 16) // 16 = 4`. Blocks 1–4 get hashes H0–H3 with `block_hash_num_tokens` 16, 32, 48, 64. Block 5 stays unhashed.
- Block table row: `[1, 2, 3, 4, 5]`.
- Slot mapping: token 20 → index 1 → block 2 → slot `2*16 + 4 = 36`. Token 69 → index 4 → block 5 → slot `5*16 + 5 = 85`.
- Memory used: 5 blocks = 10 MiB.

**Decode of A.** After prefill, A samples token 70, so `num_tokens = 71`. Decode for position 70 needs `cdiv(71, 16) = 5` blocks. No new block. Positions 70–79 fill block 5. When `num_tokens` reaches 80, the hasher adds `H4` for tokens 64–79. In the step that computes position 79, `cache_blocks(80)` sees 5 hashes and caches block 5 under H4. The step for position 80 needs `cdiv(81, 16) = 6` blocks, so one new block (say ID 6) is popped.

**Request B, same 70-token prompt, while A runs.** Hashes H0–H3 are identical.
- `get_computed_blocks`: probe 4 hashes. All hit blocks 1–4. `num_computed_tokens = 64`.
- `allocate_slots(num_new_tokens=6, num_new_computed_tokens=64)`: need 5 blocks, 4 are hits, so 1 new block. The hits have `ref_cnt = 1` (held by A), so they are not counted as evictable.
- `touch([1, 2, 3, 4])` → `ref_cnt = 2`. New block, say ID 7.
- B's table: `[1, 2, 3, 4, 7]`. The forward pass computes only positions 64–69 (6 of 70 tokens).

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Request A's table is 1, 2, 3, 4, 5 and request B's table is 1, 2, 3, 4, 7. Blocks 1 to 4 are shared and have ref_cnt 2. Blocks 5 and 7 have ref_cnt 1."><title>Request A's table is 1, 2, 3, 4, 5 and request B's table is 1, 2, 3, 4, 7. Blocks 1 to 4 are shared and have ref_cnt 2. Blocks 5 and 7 have ref_cnt 1.</title><desc>Both block tables point at the same four hashed blocks, so each of those blocks has ref_cnt 2; only the last block is private.</desc>
<defs><marker id="vl04h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">A and B share prefix blocks</text>
<text class="s" x="20" y="70">A table</text>
<rect class="bx" x="120" y="50" width="44" height="30"/><text x="142" y="70" text-anchor="middle">1</text>
<rect class="bx" x="170" y="50" width="44" height="30"/><text x="192" y="70" text-anchor="middle">2</text>
<rect class="bx" x="220" y="50" width="44" height="30"/><text x="242" y="70" text-anchor="middle">3</text>
<rect class="bx" x="270" y="50" width="44" height="30"/><text x="292" y="70" text-anchor="middle">4</text>
<rect class="bx" x="330" y="50" width="44" height="30"/><text x="352" y="70" text-anchor="middle">5</text>
<path class="ln" d="M142,80 V112" marker-end="url(#vl04h)"/><path class="ln" d="M192,80 V112" marker-end="url(#vl04h)"/><path class="ln" d="M242,80 V112" marker-end="url(#vl04h)"/><path class="ln" d="M292,80 V112" marker-end="url(#vl04h)"/><path class="ln" d="M352,80 V112" marker-end="url(#vl04h)"/>
<text class="s" x="20" y="142">pool</text>
<rect class="bxo" x="120" y="114" width="44" height="46"/><text x="142" y="132" text-anchor="middle">1</text><text class="s" x="142" y="152" text-anchor="middle">ref 2</text>
<rect class="bxo" x="170" y="114" width="44" height="46"/><text x="192" y="132" text-anchor="middle">2</text><text class="s" x="192" y="152" text-anchor="middle">ref 2</text>
<rect class="bxo" x="220" y="114" width="44" height="46"/><text x="242" y="132" text-anchor="middle">3</text><text class="s" x="242" y="152" text-anchor="middle">ref 2</text>
<rect class="bxo" x="270" y="114" width="44" height="46"/><text x="292" y="132" text-anchor="middle">4</text><text class="s" x="292" y="152" text-anchor="middle">ref 2</text>
<rect class="bx" x="330" y="114" width="44" height="46"/><text x="352" y="132" text-anchor="middle">5</text><text class="s" x="352" y="152" text-anchor="middle">ref 1</text>
<rect class="bx" x="390" y="114" width="44" height="46"/><text x="412" y="132" text-anchor="middle">7</text><text class="s" x="412" y="152" text-anchor="middle">ref 1</text>
<path class="ln" d="M142,196 V162" marker-end="url(#vl04h)"/><path class="ln" d="M192,196 V162" marker-end="url(#vl04h)"/><path class="ln" d="M242,196 V162" marker-end="url(#vl04h)"/><path class="ln" d="M292,196 V162" marker-end="url(#vl04h)"/><path class="ln" d="M412,196 V162" marker-end="url(#vl04h)"/>
<text class="s" x="20" y="216">B table</text>
<rect class="bx" x="120" y="196" width="44" height="30"/><text x="142" y="216" text-anchor="middle">1</text>
<rect class="bx" x="170" y="196" width="44" height="30"/><text x="192" y="216" text-anchor="middle">2</text>
<rect class="bx" x="220" y="196" width="44" height="30"/><text x="242" y="216" text-anchor="middle">3</text>
<rect class="bx" x="270" y="196" width="44" height="30"/><text x="292" y="216" text-anchor="middle">4</text>
<rect class="bx" x="390" y="196" width="44" height="30"/><text x="412" y="216" text-anchor="middle">7</text>
<text class="s ok" x="20" y="252">B computes only tokens 64–69 (6 of 70).</text>
<text class="s m" x="20" y="272">A finishes: blocks 1–4 drop to ref 1, stay in use.</text>
</svg>
<figcaption>Both block tables point at the same four hashed blocks, so each of those blocks has ref_cnt 2; only the last block is private.</figcaption>
</figure>

**A finishes** with blocks `[1, 2, 3, 4, 5, 6]`. Free in reverse: 6, 5, 4, 3, 2, 1.
- Block 6: unhashed, `ref_cnt 0` → front of the free queue.
- Block 5: hashed (H4), `ref_cnt 0` → LRU tail.
- Blocks 4..1: `ref_cnt 2 → 1`. B still uses them. They stay out of the queue.

**B finishes** with `[1, 2, 3, 4, 7]`. Reverse: 7 → front. 4, 3, 2, 1 → tail, in that order. The tail now ends `..., 5, 4, 3, 2, 1`. Block 1 (H0, the shortest and most shared prefix) is evicted last.

**Edge case: 64-token prompt, fully cached.** `max_cache_hit_length = 63`, so only `63 // 16 = 3` blocks can hit (48 tokens). The whole 4th block (16 tokens) is recomputed to get the last token's logits. The request allocates one **new** block for it. When it is cached, the map holds two blocks under H3. `BlockHashToBlockMap` keeps both (`_dup_ids`), because block IDs already sent to workers must not change.

**Effect of `cache_salt`.** If B had `cache_salt="tenantB"`, its first extra key would be `("cache_salt", "tenantB")`. H0 would differ, and by chaining all later hashes too. B would get zero hits.

```mermaid
sequenceDiagram
    accTitle: 18. Worked numeric example (blocksize 16, 70-token prompt)
    accDescr: Sequence: get_computed_blocks(B); find_longest_cache_hit(H0..H3, 69); scan left to right; get_cached_block(H0..H3, group 0); blocks 1,2,3,4; ...
    participant S as Scheduler
    participant M as KVCacheManager
    participant C as Coordinator
    participant G as FullAttentionManager
    participant P as BlockPool
    participant W as Worker BlockTables
    S->>M: get_computed_blocks(B)
    M->>C: find_longest_cache_hit(H0..H3, 69)
    C->>G: scan left to right
    G->>P: get_cached_block(H0..H3, group 0)
    P-->>G: blocks 1,2,3,4
    G-->>M: hit 64 tokens
    M-->>S: KVCacheBlocks, 64
    S->>M: allocate_slots(B, 6, 64, hits)
    M->>C: remove_skipped_blocks, get_num_blocks_to_allocate = 1
    M->>C: allocate_new_computed_blocks
    C->>P: touch(1,2,3,4): ref_cnt 2
    M->>C: allocate_new_blocks
    C->>P: get_new_blocks(1): pop front, evict hash if any
    P-->>C: block 7
    M->>C: cache_blocks(B, 70)
    M-->>S: new blocks [7]
    S->>W: NewRequestData block_ids = [1,2,3,4,7]
    W->>W: slot = block_id * 16 + pos mod 16
```

```mermaid
flowchart LR
    accTitle: 18. Worked numeric example (blocksize 16, 70-token prompt)
    accDescr: Flowchart: FreeKVCacheBlockQueue (front is evicted first); fake head; uncached block 7; uncached block 6; deprioritized cached; cached block 5 H4; ...
    subgraph FQ["FreeKVCacheBlockQueue (front is evicted first)"]
        H["fake head"] --> U1["uncached block 7"] --> U2["uncached block 6"] --> D1["deprioritized cached"] --> C1["cached block 5 H4"] --> C2["cached 4 H3"] --> C3["cached 3 H2"] --> C4["cached 2 H1"] --> C5["cached 1 H0"] --> T["fake tail"]
    end
    NEW["get_new_blocks: popleft_n"] -.-> U1
    HIT["touch on prefix hit: remove from middle"] -.-> C3
    FREEU["free_blocks, no hash: prepend_n"] -.-> U1
    FREEC["free_blocks, with hash: append_n"] -.-> C5
```

## Key data structures

**`KVCacheBlock`** — `vllm/v1/core/kv_cache_utils.py`

| Field | Type | Meaning |
|---|---|---|
| `block_id` | `int` | Index 0 .. num_gpu_blocks-1. Same ID in every layer of the group. |
| `ref_cnt` | `int` | Number of requests using the block. 0 means it is in the free queue. |
| `pool` | weakref to `BlockPool` | Owning pool (deferred frees can mix pools). |
| `block_hash` | `BlockHashWithGroupId` or `None` | Set only when the block is full and cached. |
| `block_hash_num_tokens` | `int` or `None` | Prefix length the hash covers. |
| `prev_free_block`, `next_free_block` | `KVCacheBlock` or `None` | Links for the free queue. Only `FreeKVCacheBlockQueue` touches them. |
| `is_null` | `bool` | True only for the null block (ID 0). |

**`BlockPool`** — `vllm/v1/core/block_pool.py`

| Field | Meaning |
|---|---|
| `blocks` | All `KVCacheBlock` objects. |
| `free_block_queue` | `FreeKVCacheBlockQueue`, eviction order. |
| `cached_block_hash_to_block` | `BlockHashToBlockMap`: hash key to block ID (duplicates allowed). |
| `cached_block_hashes_by_block` | Extra (partial) hash keys per block ID. |
| `null_block` | The placeholder block. |
| `hash_block_size` | Tokens per hash. |
| `_unmaterialized_block_ids` | Blocks cached this step, not yet written on device. |
| `kv_event_queue` | `BlockStored`, `BlockRemoved`, `AllBlocksCleared` events. |

**`KVCacheBlocks`** — `vllm/v1/core/kv_cache_manager.py`

| Field | Meaning |
|---|---|
| `blocks: tuple[Sequence[KVCacheBlock], ...]` | `blocks[i][j]` = group `i`, block `j`. Hides pool internals from the scheduler. |

**`SingleTypeKVCacheManager`** — per-group state

| Field | Meaning |
|---|---|
| `req_to_blocks` | request ID → list of blocks (the logical block table). |
| `num_cached_block` | request ID → number of blocks already registered as cached. Present only for running requests. |
| `block_size` | Group block size times DCP world size (if sharded). |
| `kv_cache_group_id` | Index of the group. |
| `_partial_hit_reqs`, `_pending_cow_copies` | Copy-on-write bookkeeping. |
| `new_block_ids` | New IDs the worker must zero (when zeroing is needed). |

**`KVCacheSpec` / `AttentionSpec`** — `vllm/v1/kv_cache_interface.py`

| Field | Meaning |
|---|---|
| `block_size` | Tokens per block. |
| `num_kv_heads`, `head_size`, `head_size_v`, `dtype` | Attention shape. |
| `kv_quant_mode` | Quantized KV format. |
| `tokens_per_state` | Tokens per stored state (1 for attention). |
| `page_size_padded` | Padded page size, if any. |
| `dcp_sharded` | Whether decode context parallel shards tokens. |
| `page_size_bytes` (property) | `H * N * C`, or the padded size. |

**`KVCacheGroup`**

| Field | Meaning |
|---|---|
| `kv_cache_specs` | layer name → spec. |
| `manager_config` | `ManagerConfig(manager_cls, params)`. |
| `block_size`, `dcp_sharded`, `host_resident`, `role` | Shared properties. |
| `prefix_cacheable` (property) | Whether this group takes part in prefix caching. |

**`KVCacheTensor`**: `size`, `layers`, `layer_stride`, `block_stride`, `offset`, `host_resident`. Layer `l`, block `b` begins at `offset + l*layer_stride + b*block_stride`.

**`KVCacheConfig`**: `num_blocks`, `kv_cache_tensors` (empty on the scheduler), `kv_cache_groups`, `kv_cache_layout`, `hash_block_size`, `cache_hit_alignment_tokens`, `prefix_cache_retention_interval`, `pipeline_stages`, `needs_kv_cache_zeroing`, and HiSparse fields.

## Pseudocode

Simplified. Real code has many more branches (DCP, spec decode, connectors, Mamba).

**Block hashing chain** (simplified from `get_request_block_hasher` / `hash_block_tokens`):

```python
def update_block_hashes(req, hash_fn, B):           # B = hash_block_size
    start = len(req.block_hashes) * B
    parent = req.block_hashes[-1] if req.block_hashes else NONE_HASH
    while start + B <= req.num_tokens:                # only full blocks
        toks = tuple(req.all_token_ids[start:start + B])
        extra = []
        if req.lora_request:
            extra.append(("lora", req.lora_request.lora_name, req.lora_request.lora_path))
        extra += mm_keys_overlapping(req, start, start + B)   # ("mm", id, offset)
        if start == 0 and req.cache_salt:
            extra.append(("cache_salt", req.cache_salt))
        h = hash_fn((parent, toks, tuple(extra) or None))     # sha256(pickle(...))
        req.block_hashes.append(h)
        parent, start = h, start + B
```

**Free queue with O(1) middle remove** (simplified `FreeKVCacheBlockQueue`):

```python
class FreeQueue:
    def __init__(self, blocks):
        self.head, self.tail = Block(-1), Block(-1)
        link_chain([self.head, *blocks, self.tail])
        self.n = len(blocks)
    def popleft(self):                     # evict / reuse candidate
        b = self.head.next; unlink(b); self.n -= 1; return b
    def remove(self, b):                   # prefix hit on a free cached block
        b.prev.next, b.next.prev = b.next, b.prev
        b.prev = b.next = None; self.n -= 1
    def prepend_n(self, bs): insert_after(self.head, bs); self.n += len(bs)
    def append_n(self, bs):  insert_before(self.tail, bs); self.n += len(bs)
```

**Block pool alloc / touch / free** (simplified `BlockPool`):

```python
def get_new_blocks(pool, n):
    bs = pool.free_queue.popleft_n(n)
    for b in bs:
        if b.block_hash is not None:            # evict from prefix cache
            pool.hash_map.pop(b.block_hash, b.block_id)
            b.block_hash = None
        b.ref_cnt = 1
    return sorted(bs, key=lambda b: b.block_id)

def touch(pool, bs):
    for b in bs:
        if b.is_null: continue
        if b.ref_cnt == 0: pool.free_queue.remove(b)
        b.ref_cnt += 1

def free_blocks(pool, bs_in_evict_order):         # caller passes reversed(req_blocks)
    first, last = [], []
    for b in bs_in_evict_order:
        if b.is_null: continue
        b.ref_cnt -= 1
        if b.ref_cnt == 0:
            (first if b.block_hash is None else last).append(b)
    pool.free_queue.prepend_n(first)              # uncached: reuse first
    pool.free_queue.append_n(last)                # cached: LRU tail
```

**Full-attention hit + allocation** (simplified `KVCacheManager` with one group):

```python
def get_computed_blocks(mgr, req):
    max_len = req.num_tokens - 1                  # always recompute last token
    hit = []
    for h in req.block_hashes[: max_len // mgr.block_size]:
        b = mgr.pool.hash_map.get(h + group_id_bytes(0))
        if b is None: break                       # chained: later blocks miss too
        hit.append(b)
    return hit, len(hit) * mgr.block_size

def allocate_slots(mgr, req, num_new, hit_blocks, num_hit):
    total = req.num_computed_tokens + num_hit + num_new
    held = mgr.req_to_blocks[req.id]
    need = cdiv(total, mgr.block_size) - len(held) - len(hit_blocks)
    evictable_hits = sum(b.ref_cnt == 0 for b in hit_blocks)
    if need + evictable_hits > mgr.pool.num_free():
        return None                               # scheduler preempts / waits
    mgr.pool.touch(hit_blocks); held += hit_blocks
    new = mgr.pool.get_new_blocks(max(need, 0)); held += new
    cache_full_blocks(mgr, req, min(total, req.num_tokens))
    return new
```

**Number of GPU blocks** (simplified `determine_available_memory` + `plan_kv_cache`):

```python
requested = ceil(total_gpu_mem * gpu_memory_utilization)       # default 0.92
profile_run()                                                   # dummy forward
avail = requested - non_kv_memory - cudagraph_estimate
page = lambda s: s.num_kv_heads * s.block_size * (s.head_size + s.head_size_v) * dtype_size(s)
bytes_per_block = max(sum(page(s) for s in g.specs) for g in groups)  # groups overlay
num_blocks = min(avail_per_stage) // bytes_per_block
if num_gpu_blocks_override: num_blocks = num_gpu_blocks_override
```

**Hybrid fixed point** (simplified `HybridKVCacheCoordinator.find_longest_cache_hit`):

```python
def hybrid_hit(groups, hashes, max_len):
    hit = max_len
    while True:
        cur = hit
        for g in groups:                          # full attention first
            blocks[g], cur = g.find_longest_cache_hit(hashes, cur)
        if cur >= hit: break                       # nobody shrank it
        hit = cur
    for g in full_attention_groups:
        blocks[g] = blocks[g][: cdiv(hit, g.block_size)]
    return blocks, hit
```

## Knobs

| Knob | Where defined / read | Effect |
|---|---|---|
| `--block-size` (`CacheConfig.block_size`) | `vllm/config/cache.py`; default `DEFAULT_BLOCK_SIZE = 64`, may be changed by `Platform` backend preference (`vllm/platforms/interface.py`) | Tokens per block. |
| `--gpu-memory-utilization` / `--device-memory-utilization` | `CacheConfig.gpu_memory_utilization`; read in `request_memory()` (`vllm/v1/worker/utils.py`) | Fraction of GPU memory vLLM may use. Default 0.92, or 1.0 with the extensible KV cache. |
| `--kv-cache-memory-bytes` | `CacheConfig.kv_cache_memory_bytes`; read in `Worker.determine_available_memory()` | Fixed KV cache size. Ignores utilization. |
| `--num-gpu-blocks-override` | `CacheConfig.num_gpu_blocks_override`; read in `plan_kv_cache()` | Force the block count (for tests of preemption). |
| `--enable-prefix-caching` / `--no-enable-prefix-caching` | `CacheConfig.enable_prefix_caching` (default `True`); used for `KVCacheManager(enable_caching=...)` in the scheduler | Turns APC on or off. |
| `--prefix-caching-hash-algo` | `CacheConfig.prefix_caching_hash_algo` (default `"sha256"`); read in `EngineCore.__init__` | `sha256`, `sha256_cbor`, `xxhash`, `xxhash_cbor`. |
| `--prefix-match-unit` | `CacheConfig.prefix_match_unit`; read in `resolve_kv_cache_block_sizes()` | Hash granularity (`hash_block_size`) for hybrid models. |
| `--prefix-cache-retention-interval` | `CacheConfig.prefix_cache_retention_interval` (default 0); validated in `_validate_prefix_cache_retention_interval()` | Which sliding-window/Mamba checkpoints stay cached. |
| `--kv-cache-dtype` | `CacheConfig.cache_dtype` | KV element type (fp8, nvfp4, ...). Changes `C` and page size. |
| `--disable-hybrid-kv-cache-manager` | `SchedulerConfig.disable_hybrid_kv_cache_manager`; read in `get_kv_cache_groups()` | Treat local-attention layers as full attention (one group). |
| `--watermark` | `SchedulerConfig.watermark` (default 0.0); read in `KVCacheManager.__init__` | Keep a fraction of blocks free when admitting waiting requests. |
| `--enable-extensible-kv-cache` | `CacheConfig.enable_extensible_kv_cache` | Size KV cache from memory measured after warmup, using virtual memory. |
| `--mamba-block-size`, `--enable-mamba-shared-prefix-checkpoint` | `CacheConfig` | Mamba state block size and shared-prefix checkpoints. |
| `cache_salt` (request field) | `generate_block_hash_extra_keys()` | Isolates prefix cache per tenant. |
| `VLLM_KV_CACHE_LAYOUT` | `vllm/envs.py`; read in `resolve_kv_cache_layout()` | Force a physical layout (`LBNHC`, `LBHNC`, ..., legacy `NHD`/`HND`). |
| `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES` | `vllm/envs.py` (default on); read in `maybe_convert_block_hash()` | KV events publish 64-bit int hashes instead of bytes. |
| `PYTHONHASHSEED` | `resolve_none_hash_seed()` | Overrides the `NONE_HASH` seed. |
| `kv_cache_metrics`, `kv_cache_metrics_sample` | `vllm/config/observability.py` (sample default 0.01) | Turn on `KVCacheMetricsCollector` sampling. |

## How it connects

- **From the Scheduler** (`vllm/v1/core/sched/scheduler.py`): builds `KVCacheManager` in `Scheduler.__init__`. For waiting requests it calls `get_computed_blocks()` (or `get_computed_blocks_for_connector()`), then `allocate_slots()`. For running requests it calls `allocate_slots()` each step. When `allocate_slots()` returns `None`, the scheduler preempts or stops admitting. On finish or preempt it calls `free()` or `pop_blocks_for_free()` plus deferred `free_blocks()`.
- **From the Request** (`vllm/v1/request.py`): `Request.block_hashes` is filled by the hasher made in `EngineCore.__init__`. `get_max_cache_hit_length()` and `prefix_cache_hit_limit` bound the hit.
- **From EngineCore startup** (`vllm/v1/engine/core.py`): `_initialize_kv_caches()` gives the `KVCacheConfig` and `hash_block_size` to the scheduler and per-worker configs to workers.
- **From workers** (`vllm/v1/worker/gpu_worker.py`): layer configs and available memory.
- **To workers**: `SchedulerOutput` carries block IDs per group (`NewRequestData.block_ids`, `CachedRequestData.new_block_ids`), new block IDs to zero (`new_block_ids_to_zero`), and copy-on-write pairs. `BlockTables` builds the block table and slot mapping. Attention backends (section on attention) read and write the paged KV through them.
- **To KV connectors / offloading**: `BlockPool.take_events()` gives `BlockStored` / `BlockRemoved` / `AllBlocksCleared` events (`vllm/distributed/kv_events.py`). `allocate_slots(num_external_computed_tokens=..., delay_cache_blocks=...)` supports remote loads. `evict_blocks()` lets a connector drop bad blocks.
- **To metrics**: `KVCacheManager.usage` (`BlockPool.get_usage()`, excludes the null block), `make_prefix_cache_stats()`, and eviction events from `KVCacheMetricsCollector.drain_events()`.
- **RLHF / benchmarks**: `reset_prefix_cache()` clears all hashes, but only if no block is in use.

## Not confirmed

- How the worker expands one manager block ID into several kernel block IDs when the kernel block size is smaller than the manager block size. `create_kv_cache_views()` and `group_kernel_blocks()` show the memory side; I did not trace the block-table side in `vllm/v1/worker/gpu/model_runner.py`. (not confirmed)
- The exact default block size per backend after `Platform` resolution. The config default is 64; the final value depends on attention backend support. (not confirmed for each backend)
- Stale doc notes, checked against code:
  - `docs/design/prefix_caching.md` says freed blocks go to the queue tail in reverse order. In code, only **hashed** blocks go to the tail; unhashed blocks go to the **front** (`BlockPool.free_blocks()`), and a middle "deprioritized" zone exists.
  - `docs/design/prefix_caching.md` says extra keys include "LoRA IDs". Code uses `("lora", lora_name, lora_path)`.
  - `docs/design/hybrid_kv_cache_manager.md` (and the docstring of `_get_kv_cache_groups_uniform_page_size()`, point 6) say hit search supports only "full attention + one other type". The code in `HybridKVCacheCoordinator.find_longest_cache_hit()` runs a general fixed-point loop over any number of groups; the one-pass path is only a shortcut for the two-group case.
  - `docs/design/paged_attention.md` itself states it is historical and no longer matches the code.
- Many special managers (`HiSparseHostManager`, `HiSparseHotManager`, `HiSparseDeviceManager`, `CircularBufferManager`, `DFlashSlidingWindowManager`, `SparseSlidingWindowManager`, `RSWAManager`) are listed but not explained in depth here.
