# 06. Context parallelism and packed sequences

> Scope: `megatron/core/context_parallel/` (`layout.py`, `module.py`, `utils.py`, `groups.py`, `sequence_roll.py`), `megatron/core/packed_seq_params.py`, `megatron/core/datasets/data_schedule.py`, and the CP helpers in `megatron/core/utils.py`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    B["one long sequence: 4096 tokens"] --> S["split into 2 x CP chunks"]
    S --> Z["zigzag assignment: rank r gets chunk r and chunk 2CP-1-r"]
    Z --> L["each CP rank: local Q, K, V chunk"]
    L --> A["attention: local Q against every K/V chunk"]
    A --> R["ring: K/V rotate to the next CP rank until all chunks seen"]
    R --> O["local attention output"]
    O --> X["packed THD input: several documents in one stream"]
    X --> C["cu_seqlens, cu_seqlens_padded, seq_idx"]
    C --> P["PackedSeqParams"]
```

Context parallelism (CP) splits the **sequence** of one sample across several GPUs. Tensor parallelism splits weights, pipeline parallelism splits layers, data parallelism splits samples; CP splits the tokens of one sample.

That creates two problems:
1. **Attention needs the whole sequence.** Each rank has only part of the keys and values, so ranks must exchange them. The usual solution is ring attention: each rank computes attention for its query chunk against its own K/V, then sends K/V to the next rank and receives the next chunk, until every chunk has visited every rank.
2. **Causal attention is unbalanced.** Early tokens attend to few predecessors, late tokens to many. A naive contiguous split gives one rank much more work. The **zigzag** layout fixes this by pairing the first chunk with the last, the second with the second-to-last, and so on.

Packed sequences add a third dimension: several documents share one token stream, to avoid padding. `cu_seqlens` marks where each document starts.

## What this part does

**Inputs:** a batch of tokens (dense `[batch, seq]` or packed `[1, total_tokens]`), position ids, labels, loss mask, and the CP process group.

**Outputs:** the slice of that batch that this CP rank owns, plus the metadata (`PackedSeqParams`) that attention kernels need to compute the right thing.

## File map

| Path | What it is |
| - | - |
| `utils.py` (408 lines) | `ContextParallelBatch`, `get_batches_on_this_cp_rank()`: partition the batch over CP ranks. |
| `layout.py` (710 lines) | `CPLayout = Literal["contiguous", "zigzag"]`, `THDCPLayoutPlan`, all-to-all-v plans to convert between layouts. |
| `module.py` (295 lines) | Module boundary: `prepare_module_cp_input()`, `finalize_packed_seq_params()`, `CPLayoutViews`, `CPPartitionModeConverter`. |
| `groups.py` | Hierarchical and dynamic CP group helpers. |
| `sequence_roll.py` | Rolling a tensor along the sequence across CP ranks (used by MTP and some models). |
| `packed_seq_params.py` (126 lines) | `PackedSeqParams` dataclass and group resolution. |
| `datasets/data_schedule.py` (926 lines) | The sequence-packing scheduler: builds packed micro-batches from samples, chooses dynamic CP groups. |

## How it works, step by step

### 1. Partitioning the batch

`get_batches_on_this_cp_rank()` (`utils.py`) slices the sequence dim of `tokens`, `labels`, `loss_mask`, `position_ids` and similar tensors. Metadata (`cu_seqlens`, `cu_seqlens_padded`, `max_seqlen`) stays unchanged, because each rank must still know the full document boundaries.

Two balancing modes exist (both documented in `utils.py`):
- **Per sequence** (`_get_batch_on_this_cp_rank_per_sequence_balancing`): split the whole sequence into `2 * CP` equal chunks. For CP=2, the 4 chunks go as `(chunk_0, chunk_3)` to GPU 0 and `(chunk_1, chunk_2)` to GPU 1.
- **Per document** (`_get_batch_on_this_cp_rank_per_document_balancing`): do the same inside each document of a packed batch, using Transformer Engine's `thd_get_partitioned_indices()`. Each document length must be divisible by `2 * CP`.

### 2. Packed sequences: THD

The "THD" layout is `[total_tokens, heads, head_dim]`: one flat token stream for a whole pack of documents. `PackedSeqParams` (`packed_seq_params.py:14`) carries:

| Field | Meaning |
| - | - |
| `qkv_format` | `"thd"` or `"sbhd"`. |
| `cu_seqlens_q`, `cu_seqlens_kv` | Cumulative real lengths: `[0, 5, 7, 11]` means documents of 5, 2 and 4 tokens. |
| `cu_seqlens_q_padded`, `cu_seqlens_kv_padded` | The same, with padding included. |
| `max_seqlen_q`, `max_seqlen_kv` | Longest document. |
| `local_cp_size`, `cp_group`, `tp_cp_group` | Runtime CP topology for this micro-batch. |
| `seq_idx` | Per-token document index, `[0,0,0,0,0,1,1,2,2,2,2]` for the example above. Built in `__post_init__` with `repeat_interleave`. |
| `tokens_per_sample` | Tokens per document, used to recover sample boundaries. |
| `cp_partition_mode` | `"zigzag"` or `"contiguous"`: the physical order. |
| `cp_layout_views` | Precomputed metadata for both layouts. |

`seq_idx` exists so that Mamba/SSM mixers and CUDA-graph capture can tell which document a token belongs to.

### 3. Layout conversion

The data loader can produce a batch in **contiguous** order, while attention wants **zigzag** (or the reverse). `layout.py` builds a `THDCPLayoutPlan`: an all-to-all-v plan with send indices, receive positions, and split sizes for both directions. `CPLayoutViews` (`module.py:55`) holds the `PackedSeqParams` for both layouts, and `CPLayoutViews.get(layout)` returns the right one without copying or synchronizing.

The conversion is an all-to-all-v over the CP × TP group. `_segments_per_rank()` decides how many atomic sequence segments each rank owns: two for CP-only, one for even TP with sequence parallelism. The docstring explains the zigzag segment math: rank `r` takes a segment from the front half and one from the back half.

### 4. Ring attention in the attention layer

`Attention` resolves the runtime CP group with `resolve_cp_group(self.pg_collection.cp, packed_seq_params)` (`attention.py:1541`). It passes `cp_group=runtime_cp_group` to the attention backend (`attention.py:1698`). The backend (Transformer Engine's `DotProductAttention`, or a FlashAttention variant) does the ring exchange of K/V and the online softmax accumulation. Megatron chooses the communication type per layer with `--cp-comm-type`: `p2p`, `a2a`, `allgather` or `a2a+p2p`.

### 5. Dynamic CP

With `--dynamic-context-parallel`, the CP group size is chosen **per packed micro-batch**, between `--min-dynamic-context-parallel-size` and the configured CP size. A batch with few tokens can use a smaller group, so more ranks are free for data parallelism. The groups are pre-created as a family (`create_dynamic_dp_cp_groups()`), and `PackedSeqParams.local_cp_size` / `cp_group` select the one for this micro-batch (`resolve_cp_group()` validates that they match).

### 6. The packing scheduler

`data_schedule.py` turns a stream of samples into packed micro-batches. It reads global sequence lengths, aligns samples, pads the packed batch before slicing for CP, and routes samples to ranks. With `--sequence-packing-scheduler default_dynamic_cp` it also chooses the dynamic CP group. The scheduler is what makes variable-length training efficient: no padding to a fixed `max_seqlen`, only document boundaries.

### 7. Two layouts: contiguous and zigzag

CP has two ways to assign sequence chunks to ranks:

- **Contiguous:** rank 0 gets tokens 0 to n/CP, rank 1 the next block, and so on. Simple, but causal attention makes it unbalanced: rank 0 attends to few tokens, the last rank to almost all.
- **Zigzag:** the sequence is cut into 2×CP chunks and rank `r` gets chunk `r` and chunk `2×CP−1−r`. Each rank now gets one early and one late chunk, so the work is balanced.

Both layouts exist in the code and the batch carries both. `get_batches_on_this_cp_rank()` (`context_parallel/utils.py:247`) returns a `ContextParallelBatch` with:

| Field | Meaning |
| - | - |
| `boundary_layout` | The layout used at the module boundary (default accessor). |
| `batches_by_layout` | The sliced batch for each layout (`contiguous`, `zigzag`). |
| `packed_seq_params_by_layout` | `PackedSeqParams` for each layout. |
| `thd_plan` | `THDCPLayoutPlan`: how to convert between the two for packed THD data. |
| `source_token_indices` | CP-rank-major indices into the unsharded packed input; `-1` is padding. |

`_get_batch_on_this_cp_rank_contiguous()` (`:93`) and `_get_batch_on_this_cp_rank_padded_zigzag()` (`:144`) do the slicing. `convert_cp_layout()` (`layout.py:648`) and `convert_cp_partition_mode()` (`:674`) convert one to the other when a module needs a different layout from its neighbour. `contiguous_to_zigzag()` (`:598`) and `zigzag_to_contiguous()` (`:623`) are the two directions. The THD conversion is a redistribution plan: `_build_layout_redistribution_plan()` (`:189`) computes send indices, receive positions and split sizes, and `_redistribute_thd_layout()` (`:547`) executes them.

Not every module wants the same layout. Attention kernels usually consume zigzag, while some MoE or Mamba paths want contiguous. `CPLayoutViews` (`module.py:55`) attaches both views to the parameters, and `prepare_module_cp_input()` (`:133`) picks the right one per module.

### 8. Packed sequences and PackedSeqParams

Instead of padding every document to the longest one, several documents are concatenated into one token stream (THD layout: total, heads, dim). The boundaries are cumulative lengths:

| Field | Meaning |
| - | - |
| `cu_seqlens_q`, `cu_seqlens_kv` | Start offset of every document, with a trailing total. |
| `cu_seqlens_q_padded`, `cu_seqlens_kv_padded` | Same, but each document rounded to the CP chunk size. |
| `max_seqlen_q`, `max_seqlen_kv` | Longest document, for kernel grid sizes. |
| `seq_idx` | Document index of every token. `__post_init__` builds it from the cumulative lengths with `repeat_interleave`. |
| `tokens_per_sample`, `total_tokens`, `pad_between_seqs` | Bookkeeping for slicing and stats. |
| `local_cp_size`, `cp_group`, `tp_cp_group` | The runtime CP group for this micro-batch, and its TP×CP partner. |
| `qkv_format` | `thd` for packed, `sbhd`/`bshd` for dense. |
| `cp_partition_mode` | Which layout the tokens are in (`zigzag` or `contiguous`). |
| `cp_layout_views` | The acyclic route/metadata views of the other layout. |

`PackedSeqParams` is a dataclass, and `__post_init__` precomputes `seq_idx` (with a clamped diff because padded cumulative lengths can go backwards after CP slicing). MCore-only fields are filtered out before the object is passed to Transformer Engine kernels.

Packing changes the attention math: a token may attend only inside its own document. Kernels use `cu_seqlens` to enforce that, which is why the attention backend must support varlen (`dot_product_attention.py`, §07).

### 9. Dynamic CP, from the group family up

Dynamic CP lets the CP degree change per micro-batch:

1. At startup, `create_dynamic_dp_cp_groups()` (`parallel_state.py:520`) builds every valid DP×CP subgroup. `get_valid_dynamic_context_parallel_group_sizes(total_size)` (`context_parallel/groups.py`) returns the divisors of the DP×CP domain.
2. The packing scheduler (`DpBalancedScheduler`, `data_schedule.py:155`) packs samples in their original order up to `max_seqlen_per_dp_cp_rank × cp_size` tokens. `DefaultDynamicCPScheduler` (`:440`) also picks the CP group: a batch with few tokens uses a smaller group and frees the other ranks for data parallelism.
3. The chosen group is written into `PackedSeqParams.local_cp_size` and `cp_group`. `resolve_cp_group()` (`packed_seq_params.py:94`) asserts that they agree.
4. `PackingSchedulerEnum` selects the scheduler (`--sequence-packing-scheduler`), and `wrap_data_iterator()` (`data_schedule.py:503`) installs it in the training loop.
5. `get_batch_on_this_rank_for_sequence_packing()` (`:623`) returns the packed batch for this rank.

The lower bound is `--min-dynamic-context-parallel-size`. The scheduler can also pad the packed batch before the CP slice, because the zigzag split needs equal chunks.

### 10. Exchanging boundary tokens

For causal attention, a rank that owns a late chunk needs the keys and values of earlier chunks. Two mechanisms cover this:

- **Ring attention** (§4): K/V chunks rotate around the CP group until each query chunk has seen all of them.
- **Boundary exchange** (`sequence_roll.py`): `exchange_neighbor_tokens(tokens, group, directions, wrap)` (`:28`) sends tokens to the neighbour ranks, and `roll_contiguous(tensor, dims, cp_group, packed_seq_params)` (`:95`) rolls a tensor along the sequence dimension by the right amount. For packed sequences, `_continuation_mask()` (`:8`) keeps document boundaries intact, so a token from document 2 is never treated as a predecessor of document 3. `_RollLeft` (`:59`) is the autograd function that reverses the roll in the backward.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `PackedSeqParams` | `packed_seq_params.py:14` | `qkv_format`, `cu_seqlens_q/kv`, `cu_seqlens_*_padded`, `max_seqlen_q/kv`, `local_cp_size`, `cp_group`, `tp_cp_group`, `total_tokens`, `seq_idx`, `tokens_per_sample`, `cp_partition_mode`, `cp_layout_views`. |
| `ContextParallelBatch` | `context_parallel/utils.py` | `boundary_layout`, `batches_by_layout`, `packed_seq_params_by_layout`, `thd_plan`, `source_token_indices`; `get_batch()`, `get_packed_seq_params()`, `prepare_module_layouts()`. |
| `THDCPLayoutPlan` | `context_parallel/layout.py` | `contiguous_local_token_count`, `zigzag_local_token_count`, `forward_send_indices`, `forward_receive_positions`, `forward_input_split_sizes`, `forward_output_split_sizes`, `reverse_send_indices`, `reverse_receive_indices`. |
| `CPLayoutViews` | `context_parallel/module.py:55` | `contiguous`, `zigzag`, `plan`; `get(layout)`. |

## Pseudocode

Simplified from the zigzag partition and the packed conversion:

```python
# semantic: split seq into 2*CP chunks, rank r gets chunk r and chunk 2*CP-1-r
def zigzag_chunks(seq_len, cp_size, cp_rank):
    n = 2 * cp_size
    chunk = seq_len // n
    return [(cp_rank * chunk, (cp_rank + 1) * chunk),
            ((n - 1 - cp_rank) * chunk, (n - cp_rank) * chunk)]

# batch partition on this CP rank
for key in ["tokens", "labels", "loss_mask", "position_ids"]:
    batch[key] = batch[key].index_select(seq_dim, index_of_this_rank)

# packed metadata is not sliced
packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_q_padded=cu_pad,
                         max_seqlen_q=max_len, local_cp_size=cp_size,
                         cp_group=runtime_cp_group, tokens_per_sample=tokens_per_doc)

# attention
q, k, v = qkv_views(hidden_states)          # local shards only
out = attention_backend(q, k, v, causal=True, cp_group=runtime_cp_group,
                        cu_seqlens=packed.cu_seqlens_q)   # ring inside
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--context-parallel-size` | `TransformerConfig.context_parallel_size` | Number of sequence shards. |
| `--cp-comm-type` | `TransformerConfig.cp_comm_type` | `p2p`, `a2a`, `allgather`, `a2a+p2p`, per layer. |
| `--hierarchical-context-parallel-sizes` | `TransformerConfig.hierarchical_context_parallel_sizes` | Nested CP groups (for example intra-node then inter-node). |
| `--dynamic-context-parallel`, `--min-dynamic-context-parallel-size` | `TransformerConfig.dynamic_context_parallel`, `min_dynamic_context_parallel_size` | Per-micro-batch CP size. |
| `--sequence-packing-scheduler` | `TransformerConfig.sequence_packing_scheduler` | `dp_balanced` or `default_dynamic_cp`. |
| `--pad-packed-seq-alignment` | `TransformerConfig.pad_packed_seq_alignment` | Pad THD inputs to a CP-local multiple or `max`. |
| `--max-seqlen-per-dp-cp-rank` | `TransformerConfig.max_seqlen_per_dp_cp_rank` | Capacity per rank for dynamic CP. |

## How it connects

- **Gets from §02:** the `cp`, `tp_cp`, `hcp` and dynamic CP groups.
- **Gets from §11:** the packed batches produced by the data pipeline.
- **Gives to §07:** `PackedSeqParams` and the CP group are passed into every attention call.
- **Gives to §04:** the pipeline schedule passes packed batches through `forward_step`.
- **Gives to §05:** CP ranks are part of the DP reduction domain, because they hold weight replicas.

## Not confirmed

- The ring-attention exchange itself is inside the external attention backend (Transformer Engine or FlashAttention). This guide describes Megatron's side: the group, the layout and the metadata.
- I did not run a CP job. The balancing description is taken from the docstrings and the index math in `utils.py`.
