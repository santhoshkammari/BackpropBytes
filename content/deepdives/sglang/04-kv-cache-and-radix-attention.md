# 04. KV cache and RadixAttention

> Scope: `python/sglang/srt/mem_cache/` (70+ modules: `radix_cache.py`, `base_prefix_cache.py`, `memory_pool.py`, `memory_pool_host.py`, `allocator/`, `unified_cache/`, `hybrid_cache/`, `storage/`, `evict_policy.py`, `kv_cache_configurator.py`, `kv_cache_builder.py`), `python/sglang/srt/layers/radix_attention.py`. Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["Scheduler: PrefillAdder / retract_decode"] --> B["allocation.py: per-batch allocation policy"]
  B --> C["hybrid_cache: layer_id to pool router"]
  C --> D["allocator: need_size to KV slot indices"]
  D --> E["pool on device, L1: MHA, MLA, DSA, SWA, Mamba"]
  E -->|"HiCache backup"| F["pool_host, L2: pinned host memory"]
  F -->|"storage backend"| G["L3: file, NIXL, Mooncake, HF3FS, LMCache"]
  H["RadixCache tree: token prefix to node"] --> D
  H --> I["evict_policy: LRU, LFU, FIFO, Priority, TLRU"]
  J["Req: kv row and lock refs"] --> H
  E --> K["Attention kernels: RadixAttention reads page tables"]
```

Two structures share one job. The **allocator and pools** answer "which KV slots exist and which are free". The **radix tree** answers "which token prefixes are worth keeping". The scheduler only ever sees them together: a prefix match returns KV indices, and a finished request inserts its tokens back into the tree.

## What this part does

- **In:** per-step requests for KV slots (prefill rows, decode rows, speculative rows), token sequences to match and insert, evictions when memory runs out, and host/disk traffic when HiCache is on.
- **Out:** KV indices per request row, prefix-cache hit lengths, freed and protected memory accounting, and KV cache events for observability.
- **Why it exists:** the KV cache is the scarce resource. Every scheduling decision in §03 is really a memory decision. SGLang splits the concern so the scheduler can ask simple questions ("match this prefix", "evict N tokens", "is there room for one more decode token") while the memory layer handles pages, pools, tiers and per-model layouts.

## File map

| Path | One line |
| - | - |
| `mem_cache/radix_cache.py` | `RadixKey`, `TreeNode`, `RadixCache`: match, insert, evict, lock refs. 935 lines. |
| `mem_cache/base_prefix_cache.py` | `BasePrefixCache` interface and every parameter/result type: `MatchPrefixParams`, `MatchResult`, `InsertParams`, `EvictParams`, `IncLockRefResult`, `DecLockRefParams`, `TreeLock`. |
| `mem_cache/unified_radix_cache.py` | `UnifiedRadixCache`: Full/SWA/Mamba components over one tree core, with host and storage integration. |
| `mem_cache/unified_cache/` | `unified_tree_core.py` (`UnifiedTreeNode`, `UnifiedLRUList`, `JointLRU`, `UnifiedTreeCore`), component model, cache actions, linker. |
| `mem_cache/memory_pool.py` | `ReqToTokenPool`, `MambaPool`, `KVCache`, `MHATokenToKVPool`, `MLATokenToKVPool`, `DSATokenToKVPool`, `HybridLinearKVPool`, `HybridReqToTokenPool`, and quantized variants. 7,404 lines. |
| `mem_cache/allocator/` | `base.py` (`BaseTokenToKVPoolAllocator`), `token.py`, `paged.py`, `swa.py`, `mamba.py`, `hisparse.py`, `page_interleave.py`. |
| `mem_cache/memory_pool_host.py`, `pool_host/` | Host-side KV mirrors and H2D/D2H transfer. |
| `mem_cache/hybrid_cache/` | `HybridCacheController`, `HybridPoolAssembler`, host pool config, linker staging. |
| `mem_cache/storage/` | L3 backends: `file`, `fast_file`, `nixl`, `mooncake_store`, `hf3fs`, `lmcache`, `mmap`, `shm`, `eic`, `flexkv`, and more. |
| `mem_cache/evict_policy.py` | Eviction strategies: LRU, LFU, FIFO, MRU, FILO, Priority, TLRU. |
| `mem_cache/kv_cache_configurator.py` | Sizes the pools from model config and free memory, builds them. |
| `mem_cache/kv_cache_builder.py`, `cache_init_params.py` | Construction plumbing and the parameter object shared by every cache. |
| `layers/radix_attention.py` | `RadixAttention(nn.Module)`: the attention module that reads the request's KV row and page table during a forward. |

## How it works, step by step

### 1. The stack, from the scheduler down

The memory layer is deliberately layered (the `mem_cache/README.md` in the repo states the layout):

1. **`allocation.py`** decides per batch how much to allocate and turns a batch into `out_cache_loc` (the KV slots for this forward).
2. **`hybrid_cache/`** routes a layer id to the right pool when a model has several (full attention, sliding window, Mamba state).
3. **`allocator/`** hands out slot ids. This is where `need_size → indices` happens, with a free list or a paged free list.
4. **`pool/`** holds the actual tensors on device: `(layer_id, indices) → K/V`.
5. **`pool_host/`** mirrors device pages to pinned host memory and moves them back.
6. **`storage/`** is L3: a hash → bytes interface implemented by file, NIXL, Mooncake, HF3FS, LMCache and others.

The **radix cache** sits beside that stack, not inside it. It does not own bytes; it owns the decision of which token prefixes map to which pool values, and it calls the allocator to free values when it evicts a node.

### 2. Pools

`memory_pool.py` defines one pool class per KV family:

- `ReqToTokenPool` (line 497): one row per request, mapping token positions to KV slot ids. This is the table the attention kernel reads.
- `MambaPool` (line 643): recurrent state slots (conv state plus SSM state) for hybrid Mamba models.
- `KVCache` (line 2271): the abstract base with the layer-wise views.
- `MHATokenToKVPool` (line 2641): standard multi-head K/V, with `KVWriteLoc` / `KvBufferDesc` describing where a write goes.
- `MLATokenToKVPool` (line 5316): one compressed latent per token for MLA models (DeepSeek style).
- `DSATokenToKVPool` (line 6092): DeepSeek sparse attention, with the indexer key pool.
- `HybridLinearKVPool` (line 4675): mixes full-attention KV and linear/recurrent state.
- Quantized variants: `MHATokenToKVPoolFP4`, `MHATokenToKVPoolMXFP8`, `MLATokenToKVPoolFP4`, and sparse pools such as `MiniMaxSparseKVPool`, `UnlimitedOCRV2KVPool`.
- `HybridReqToTokenPool` (line 1697): a request table that spans several sub-pools.

`kv_cache_configurator.py` sizes them. It reads the model config, computes per-token KV bytes for each layer family, asks how much device memory is free (`pre_model_load_memory`), multiplies by `--mem-fraction-static`, and derives `max_total_tokens`. This number is what every scheduler budget in §03 ultimately spends.

### 3. Allocators

`BaseTokenToKVPoolAllocator` (`allocator/base.py`, line 35) is the interface: `alloc`, `alloc_decode`, `free`, `available_size`, `page_size`, plus flags such as `supports_fused_decode_write`, `pools_share_memory`, `hands_out_virtual_ids`, and an optional `state` slot allocator.

- `TokenToKVPoolAllocator`: a plain free list over token slots.
- `PagedTokenToKVPoolAllocator`: pages of `page_size` tokens, so attention can use a page table and memory can be shared at page granularity.
- `SWATokenToKVPoolAllocator`: separate full and sliding-window budgets; a sliding window frees tokens older than the window.
- `MambaSlotAllocator`: state slots for Mamba layers.
- `HiSparseTokenToKVPoolAllocator`: sparse attention with a hot set.
- `PageInterleavePoolAllocator`: interleaved pages across ranks for sharded layouts.

### 4. The radix tree

`RadixKey` (`radix_cache.py`, line 70) is the matching unit. It wraps token ids and a **namespace**:

- `extra_key`: separates LoRA adapters or deliberately disjoint contexts. Two identical token sequences with different `extra_key` never share a node.
- `cache_salt`: an engine-level namespace used for matching and storage.
- `is_bigram`: an O(1) view that treats token pairs as units for EAGLE speculative decoding.
- `limit`: a cap without copying the token array.
- `media_identity`: boundaries of images or audio in the prompt, so a match cannot cross into different media.

`page_aligned(page_size)` rounds a key down to whole pages. `match()` / `match_at()` do the actual comparison with an **exponential (galloping) search**: it compares doubling slices in C, then binary-searches the window where they diverge, so a long shared prefix costs `O(log n)` Python-level comparisons rather than `O(n)`.

`RadixCache` (line 374) is a tree of `TreeNode`s. Each node holds `key` (a token segment), `value` (the KV slot indices for that segment), `children` (keyed by the first page of the child), `parent`, `lock_ref`, `priority`, `hit_count`, `last_access_time`, `creation_time`, and `hash_value` for KV events.

**match_prefix** (line 463): page-align the key, walk children, and at each child compute the common prefix. If the match ends inside a child, `_split_node` (line 780) splits it into two nodes and returns the exact boundary. The result is a `MatchResult` with `device_prefix_len`, `last_device_node`, `best_match_node`, and (when HiCache is on) host-hit lengths and cache actions.

**insert** (line 527): page-align, then `_insert_helper` (line 808) walks the same path, splits on partial overlap, increments hit counts, and appends a new leaf for the remaining tokens. Newly inserted KV becomes evictable; the request's locked nodes stay protected.

**Locking**: `inc_lock_ref` (line 685) walks to the root and, for every node that was unlocked, moves its length from `evictable_size` to `protected_size` and increments `lock_ref`. `dec_lock_ref` (line 700) reverses it. A request holds a lock from prefix match until it finishes; eviction can only take leaves with `lock_ref == 0`.

**evict** (line 655): build a heap of evictable leaves keyed by the eviction strategy, pop until enough tokens are freed, free each node's KV segment through the allocator, delete the leaf, and push its parent if it just became an evictable leaf. `evictable_leaves` is maintained incrementally by `_update_leaf_status`.

### 5. Eviction policies

`evict_policy.py` defines `EvictionStrategy.get_priority(node)`:

| Strategy | Priority | Evicted first |
| - | - | - |
| `lru` (default) | `last_access_time` | Least recently used |
| `lfu` | `(hit_count, last_access_time)` | Least frequently used |
| `fifo` | `creation_time` | Oldest |
| `mru` | `-last_access_time` | Most recently used |
| `filo` | `-creation_time` | Newest |
| `priority` | `(priority, last_access_time)` | Lowest request priority |
| `tlru` | Tail-optimized LRU | Tokens beyond the TTFT budget first |

`TLRUStrategy` implements Tail-Optimized LRU (Zhang et al., arXiv:2510.15152): a conversation that needs only `L + Q̂` tokens cached reports the excess as infinitely old, so the existing heap drains it first, then falls back to recency. It is configured with a threshold and a next-prompt estimate, both in tokens.

### 6. HiCache: L1 → L2 → L3

When HiCache is enabled, `UnifiedRadixCache` coordinates three tiers:

- **L1** is device KV (the pools above).
- **L2** is a host pool (`memory_pool_host.py`, `pool_host/`): pinned CPU memory holding copies of device pages, with asynchronous H2D/D2H copies.
- **L3** is storage (`storage/`): `HiCacheStorage` implementations for file, fast file, mmap, shared memory, NIXL, Mooncake, HF3FS, LMCache, EIC, FlexKV and more.

`HybridCacheController` (`hybrid_cache/hybrid_cache_controller.py`, line 366) runs the transfer threads. Write policies decide when a device page is backed up (`write_through`, `write_through_selective`, `write_back`, and their variants), and prefetch policies decide when a host or storage hit is loaded back before a request runs. The scheduler starts a storage prefetch when a request arrives (`_prefetch_kvcache` in §03), so the load overlaps with queue wait.

### 7. The unified tree

Modern SGLang is converging on `UnifiedRadixCache` (`unified_radix_cache.py`, line 283) over `UnifiedTreeCore` (`unified_cache/unified_tree_core.py`, line 482). A model's cache is modeled as components: **Full** KV, **SWA** (window), **Mamba** state, and others. Each component has its own pool and its own validity rules, and `MatchResult` carries per-component results (`host_hit_length`, `swa_branching_seqlen`, `mamba_host_hit_length`, `full_kv_hit_length`, `window_host_hit_lengths`). The tree core keeps one structure with a joint LRU list (`JointLRU`, `UnifiedLRUList`) so eviction can respect all components at once instead of running separate trees that disagree.

### 8. RadixAttention in the forward

`layers/radix_attention.py` (line 81) is the `nn.Module` that attention layers use. It does not search the tree. By forward time, the scheduler has already given the batch its `out_cache_loc` and `req_to_token` rows. `RadixAttention` holds the layer id, head counts, sliding-window size, scaling, quantization config and attention type, and calls the selected attention backend (§06) with those tables. The name is historical: the tree decides *what* KV a request maps to; the attention module just reads it.

### 9. KV events

`KVCacheEventRecorder` (inside `RadixCache`) emits store/remove/all-cleared events with block hashes when `--enable-kv-cache-events` is set. That is what external KV routers and offloading systems subscribe to.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `RadixKey` | `radix_cache.py` | `token_ids`, `extra_key`, `cache_salt`, `is_bigram`, `limit`, `media_identity`. |
| `TreeNode` | `radix_cache.py` | `key`, `value` (KV indices), `children`, `parent`, `lock_ref`, `priority`, `hit_count`, `last_access_time`, `creation_time`, `hash_value`. |
| `MatchResult` | `base_prefix_cache.py` | `device_prefix_len`, `last_device_node`, `last_host_node`, `best_match_node`, `host_hit_length`, `swa_branching_seqlen`, `mamba_host_hit_length`, `full_kv_hit_length`, `cache_actions`. |
| `CacheInitParams` | `cache_init_params.py` | Page size, pools, allocator, eviction policy and config, EAGLE flag, KP-cache events, metrics. |
| `ReqToTokenPool` | `memory_pool.py` | Per-request row of token→KV slot ids; request count; page table when paged. |
| `KVCache` subclasses | `memory_pool.py` | Per-layer K/V tensors, dtype, head shape, page size, quant scale buffers. |
| `BaseTokenToKVPoolAllocator` | `allocator/base.py` | Free list or page free list, `page_size`, `available_size`, optional `state`, `storage`, `request_allocators`. |
| `EvictionStrategy` | `evict_policy.py` | `get_priority(node)`. |

## Pseudocode

Prefix match with locking, simplified:

```python
def match_prefix(key):
    key = key.page_aligned(page_size)
    node, value = root, []
    while len(key) > 0 and key.child_key(page_size) in node.children:
        child = node.children[key.child_key(page_size)]
        n = child.key.match(key, page_size)
        if n < len(child.key):
            child = split_node(child.key, child, n)   # exact boundary
            value.append(child.value)
            node = child
            break
        value.append(child.value)
        node = child
        key = key[n:]
    inc_lock_ref(node)                               # protect from eviction
    return MatchResult(device_prefix_len=sum(map(len, value)), last_device_node=node)
```

Eviction, simplified:

```python
def evict(num_tokens):
    heap = [(strategy.get_priority(n), n) for n in evictable_leaves]
    heapq.heapify(heap)
    freed = 0
    while freed < num_tokens and heap:
        _, node = heapq.heappop(heap)
        allocator.free_segment(node.value)
        freed += len(node.value)
        delete_leaf(node)
        if node.parent is leaf and node.parent.lock_ref == 0:
            heapq.heappush(heap, (strategy.get_priority(node.parent), node.parent))
    return freed
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--page-size` | `RadixCache`, allocators | Granularity of matching, allocation and sharing. |
| `--disable-radix-cache` | `RadixCache(disable=True)` | No prefix reuse; a plain free list. |
| `--eviction-policy` (`lru`, `lfu`, `fifo`, `mru`, `filo`, `priority`, `tlru`) | `evict_policy.get_eviction_strategy` | Which node leaves first. |
| `--mem-fraction-static` | `kv_cache_configurator` | Share of free GPU memory given to the KV pool. |
| `--max-total-tokens` | memory pools | Explicit pool size instead of the computed one. |
| `--enable-hierarchy-cache` / `--hicache-*` | `UnifiedRadixCache`, `HybridCacheController` | Enable L2/L3, size the host pool, choose write and prefetch policy, pick the storage backend. |
| `--hicache-storage-backend` | `storage/backend_factory.py` | `file`, `nixl`, `mooncake`, `hf3fs`, `lmcache`, ... |
| `--enable-kv-cache-events` | `KVCacheEventRecorder` | Emit block store/remove events. |
| `--enable-unified-memory` | `mem_cache/kv/` | One byte arena for KV, SWA and recurrent state. |
| `--kv-cache-dtype` | `kv_cache_dtype.py` | `auto`, `fp8_e5m2`, `fp8_e4m3`, ... |

## How it connects

- **← From §03:** every admission, decode step and retraction calls this layer: match, lock, allocate, free, evict.
- **← From §05:** the model runner allocates KV for its forward and reads the request table.
- **← From §06:** attention backends consume the page tables and KV buffers produced here.
- **→ To §07:** the KV layout must match the model's attention type (MHA, MLA, DSA, linear attention).
- **→ To §10:** PD disaggregation moves KV pages between prefill and decode pools through the same allocator and storage abstractions.
- **→ To §11:** sharding layouts (`page_interleave`) and DP attention each rank's pool.
- **→ To §14:** pool size, hit rate, evictions and host/storage traffic become Prometheus metrics.

## Not confirmed

- Exact write-policy and prefetch-policy defaults for HiCache: I read the controller's interface and the policy names, not every default value.
- I did not trace every one of the storage backends; the table lists what exists, not how each one behaves.
- The unified tree's component validators are still moving quickly at this commit; the description above is the model in the README plus the code I read, and details may shift.
- The TLRU paper's mapping to the implementation follows the docstring; I did not re-derive it from the paper.
