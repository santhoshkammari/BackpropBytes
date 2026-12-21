# 02. Parallel state: process groups and the rank layout

> Scope: `megatron/core/parallel_state.py`, `megatron/core/process_groups_config.py`, `megatron/core/enums.py`, `megatron/core/hyper_comm_grid.py`. Source: Megatron-LM commit abadb1d. For the torchtitan comparison: torchtitan commit 78e711b.

## In one picture

```mermaid
flowchart TD
    W["world of N ranks"] --> F["factor the world: TP x PP x CP x DP x GTP_remat"]
    F --> RG["RankGenerator(order='tp-cp-ep-dp-pp')"]
    RG --> M["mask: which axes belong to the group"]
    M --> G["generate_masked_orthogonal_rank_groups()"]
    G --> PG["torch.distributed.new_group() for each list"]
    PG --> C["ProcessGroupCollection: tp, pp, dp, cp, ep, ..."]
    C --> MD["model layers, DDP, optimizer, checkpoint"]
```

A global rank is just an index. Megatron turns it into coordinates on several axes. Each axis (tensor, pipeline, data, context, expert) is one "orthogonal" dimension of a grid.
A process group is the list of ranks that share every coordinate except the ones in the group. For example, the tensor-parallel group has all TP ranks for one fixed (PP, DP, CP) position.
`parallel_state.py` builds every group once at startup and stores it in module globals. `ProcessGroupCollection` is the typed bundle that carries them to the model, the DDP wrapper and the optimizer.

## What this part does

**Inputs:** the parallelism sizes from the command line (`--tensor-model-parallel-size`, `--pipeline-model-parallel-size`, `--context-parallel-size`, `--expert-model-parallel-size`, `--gtp-weight-remat-size`), the world size, and the global rank of this process.

**Outputs:** `torch.distributed.ProcessGroup` objects for every communication pattern the training needs, plus `get_*()` functions that return them.

Why not one group for everything? Because each collective must span exactly the ranks that must exchange data:
- TP: exchange inside a matmul (all-reduce after a row-parallel linear).
- PP: send activations and gradients between stages.
- DP: all-reduce or reduce-scatter weight gradients between model replicas.
- CP: ring attention over sequence chunks.
- EP: all-to-all of tokens between experts.

Putting every GPU in every collective would be correct but far too slow. Groups make each collective as small as possible.

## File map

| Path | What it is |
| - | - |
| `parallel_state.py` | Rank generator, group creation, all `get_*` accessors, teardown. 3376 lines. |
| `process_groups_config.py` | `ProcessGroupCollection` (1139 lines): one typed field per group. `MultiModuleProcessGroupCollection` for models with several grids (for example MIMO vision + language). |
| `enums.py` | Small enums such as `ModelType` and parallelism-related names. |
| `hyper_comm_grid.py` | Optional communication grid for overlapping groups, built on top of the basic groups. |
| `context_parallel/groups.py` | CP-specific group helpers (hierarchical CP, dynamic CP). |

## How it works, step by step

### 1. Factor the world

`initialize_model_parallel()` (`parallel_state.py` line 749) first computes

```
model_size = TP * PP * CP * GTP_remat
data_parallel_size = world_size // model_size
```

It raises `RuntimeError` if the world size is not divisible. Then it builds a `RankGenerator` with axes `tp`, `pp`, `dp`, `cp`, `ep`, `gtp_remat`. The default order is `"tp-cp-ep-dp-pp"`. The order string matters for locality: the leftmost axis has the smallest stride, so those ranks are the closest in the machine. The code injects `gtp_remat` after `cp` (dense) or after `ep` (expert) for NCCL locality.

A second, *expert* rank generator is built with `tp=expert_tensor_parallel_size`, `ep=expert_model_parallel_size`, `cp=1` and `dp=expert_data_parallel_size`. So the expert grid and the dense grid can have different shapes. Both generators must agree on the pipeline groups (there is an assert for it).

### 2. Ranks from a mask

`RankGenerator.get_ranks("tp-dp")` calls `generate_masked_orthogonal_rank_groups(world_size, ordered_size, mask)` (line 338).

The algorithm treats the global rank as a mixed-radix number:

```
global_rank = sum(rank[axis] * stride[axis])
stride = [1, size0, size0*size1, ...]  # in the order string
```

For a requested group, it keeps the masked axes free and fixes the unmasked ones. It loops over every group index, decomposes it into the unmasked coordinates, and for each rank inside the group decomposes the local index into masked coordinates. The sum of both gives the global rank. The docstring has a worked example: 8 GPUs, order `tp-pp-dp`, sizes `2-2-2`, `dp` groups are `[[0,4],[1,5],[2,6],[3,7]]`.

### 3. Create the groups

`create_group()` (line 301) is a thin wrapper around `torch.distributed.new_group()`. It takes a rank list, a backend (`nccl` by default, `gloo` for the CPU mirrors), a timeout, NCCL options, and a description for logs. It also records the group for teardown.

`initialize_model_parallel()` then creates the groups in a careful order. For example, the `dp_cp` group is created first when SHARP is enabled, because NCCL allows `NCCL_COLLNET_ENABLE` on only the first communicator. Each group is stored in a module global when the current rank is a member, and the full rank list is stored next to it.

### 4. What groups exist

The names are the fields of `ProcessGroupCollection` (`process_groups_config.py` line 130).

| Field | Group contains | Used by |
| - | - | - |
| `tp` | All TP ranks with fixed PP/DP/CP | Tensor-parallel layers |
| `pp` | All pipeline stages | Send/recv, schedule |
| `mp` | TP × PP | Grad-norm reduction, some broadcasts |
| `embd` | First and last pipeline stage (default) | Tied embeddings |
| `pos_embd` | First pipeline stage | Position embeddings |
| `cp` | Context-parallel ranks | Ring attention |
| `tp_cp` | TP × CP | Attention with both shards |
| `hcp` | Hierarchical CP groups | Hierarchical CP |
| `ep` | Expert-parallel ranks | MoE all-to-all |
| `expt_tp` | Expert tensor-parallel ranks | Expert MLPs |
| `tp_ep` | TP × EP | MoE + TP communication |
| `tp_ep_pp` | TP × EP × PP | Expert grid collective |
| `dp` | Data-parallel ranks, including CP and GTP | Gradient reduction |
| `dp_cp` | Dense weight replicas (DP × CP) | Optimizer, DDP |
| `dp_gtp_remat` | Independent sequences, excluding context partitions | Data loader sharding |
| `dp_cp_gtp_remat` | Full data-distribution group | Loss and metric reduction |
| `expt_dp` | Expert data-parallel ranks | Expert gradient reduction |
| `intra_dp_cp` | One distributed-optimizer instance | Distributed optimizer |
| `inter_dist_opt` | Across distributed-optimizer instances | Weight gather |

There are also separate `gloo` mirrors for CPU-side coordination, and `_ag` variants for all-gather overlap.

### 5. Accessors and defaults

Every group has a getter, for example `get_tensor_model_parallel_group()`, `get_data_parallel_group(with_context_parallel=False)`, `get_expert_model_parallel_group()`. The getters read the module globals and assert that initialization happened, unless `check_initialized=False` is passed.

`get_data_parallel_group()` has a `with_context_parallel` flag. It returns `dp_cp` when true and `dp` when false. This is why the docstring says CP "piggybacks" on DP: CP ranks hold replicas of the weights, so their gradients must be reduced together with DP.

### 6. Teardown and restart

`destroy_model_parallel()` (line 3164) clears the globals and destroys the groups, in stages registered by `register_model_parallel_teardown()`. In-process restart (section 12) needs this: the process stays alive but the distributed state is rebuilt.

### 7. The rank math, worked by hand

`generate_masked_orthogonal_rank_groups()` (`parallel_state.py:338`) is pure arithmetic on a mixed-radix index. For `parallel_size = [tp, pp, dp] = [2, 2, 2]` and `order = "tp-pp-dp"`, a global rank is:

```text
global_rank = tp_rank + pp_rank * tp_size + dp_rank * tp_size * pp_size
            = tp_rank + pp_rank * 2      + dp_rank * 4
```

The strides are the prefix products `[1, 2, 4]`.

- To get the **DP group**, mask = `[False, False, True]`. The masked shape is `[2]` (the DP size), the unmasked shape is `[2, 2]` (TP and PP). There are `8 / 2 = 4` groups. Group index `g` decomposes into `(tp_rank, pp_rank)`; rank `r` inside the group is the DP rank. Group 0 is `[0, 4]`, group 1 is `[1, 5]`, group 2 is `[2, 6]`, group 3 is `[3, 7]`. The docstring gives exactly this example.
- To get the **TP group**, mask = `[True, False, False]`. The masked shape is `[2]`, the unmasked shape is `[2, 2]` (PP and DP), and each group is a pair that differs in the lowest bit: `[0, 1]`, `[2, 3]`, `[4, 5]`, `[6, 7]`.
- To get the **TP-DP group** (`tp-dp`, used for some reductions), mask = `[True, False, True]`. The group size is 4 and the ranks are `[0, 1, 4, 5]`, `[2, 3, 6, 7]`.

The code does not special-case each group. It computes `masked_shape`, `unmasked_shape`, `masked_stride`, `unmasked_stride`, then for each group index and each rank inside the group it decomposes the index and takes the inner product with the strides (`decompose()` and `inner_product()` at lines 398-443).

### 8. Two grids: model and expert

`RankGenerator` asserts `ep == 1 or cp == 1` (line 573): the expert-parallel grid and the context-parallel grid are not mixed in one generator. `initialize_model_parallel()` therefore builds a **model** rank generator (TP, CP, DP, PP, GTP) and an **expert** rank generator (TP, EP, expt-TP, DP, PP, expert GTP) with the same world but different axes. The expert groups come from the second one: `expt_dp`, `tp_ep`, `ep`, `expt_tp`.

This is why the same rank can be in a 2-way TP group for the dense layers and a 4-way EP group for the MoE layers. The two grids are orthogonal decompositions of the same world, not nested groups.

GTP (`gtp_remat`) is injected into the order string by `_inject_gtp_remat_axis()` (line 674), after `cp` for the dense grid and after `ep` for the expert grid, so its ranks stay close in the NCCL topology. The name means weight *rematerialization*: each weight is sharded and all-gathered before its GEMM, on forward and backward (§03). It is not activation recompute.

### 9. How each group is created

Every group comes from `create_group()` (`parallel_state.py:301`), a thin wrapper over `torch.distributed.new_group(ranks, timeout, backend, pg_options, use_local_synchronization, group_desc)`:

- `ranks`: the list computed by the rank generator. All ranks in the job call `new_group` with the same lists, in the same order, because `new_group` is collective even for non-members.
- `timeout`: `--distributed-timeout-minutes` (30 by default), raised for slow groups.
- `pg_options`: NCCL options from `get_nccl_options(pg_name, nccl_comm_cfgs)` (line 237), read from an NCCL config file (`--nccl-communicator-config-path`). This sets things like the number of channels or SHARP for a named group.
- `use_local_synchronization`: avoids a global barrier per group on very large jobs.
- `group_desc`: a name for the group, used by newer torch versions in logs.

`create_group()` appends every group it creates to `_global_process_group_list`, so `destroy_model_parallel()` can destroy them all later. The default group is stored as `None` in that list.

Three refinements sit on top:

- **Hierarchical groups** (`create_hierarchical_groups()`, line 447): for a group of 16 ranks and sizes `[2, 2, 4]`, it creates 8 level-1 subgroups, 8 level-2 and 4 level-3, so a collective can be split by NVLink domain first. `--hierarchical-context-parallel-sizes` uses this for CP.
- **Dynamic CP groups** (`create_dynamic_dp_cp_groups()`, line 520): builds a family of DP×CP subgroups of several sizes, so a batch can pick a CP degree at run time. `get_dynamic_data_context_parallel_group_map()` returns them by size.
- **SHARP and high-priority streams**: `use_sharp` and `high_priority_stream_groups` change the NCCL options of selected groups (SHARP is NVIDIA's in-network reduction).

The Gloo groups (`create_gloo_process_groups=True`) exist for CPU-side work such as checkpoint metadata exchange, which does not need the GPU.

## Key data structures

| Name | File | Main fields / methods |
| - | - | - |
| `RankGenerator` | `parallel_state.py:559` | `tp, ep, dp, pp, cp, gtp_remat, world_size, order, ordered_size`; `get_ranks(token)`, `get_mask()`, `get_gtp_ranks()`. |
| `ProcessGroupCollection` | `process_groups_config.py:130` | `tp, pp, mp, embd, pos_embd, cp, dynamic_cp, tp_cp, hcp, ep, expt_tp, tp_ep, tp_ep_pp, dp, dp_gtp_remat, dp_cp, dp_cp_gtp_remat, gtp_remat, expt_dp, intra_dp_cp, inter_dist_opt, ...` |
| `MultiModuleProcessGroupCollection` | `process_groups_config.py:1006` | Several collections, one per module (for example a vision encoder and a language model), with `get_language_model_collection()`. |
| Global rank lists | `parallel_state.py` | `_TENSOR_MODEL_PARALLEL_GLOBAL_RANKS`, `_DATA_PARALLEL_GLOBAL_RANKS`, `_PIPELINE_MODEL_PARALLEL_GLOBAL_RANKS`, ... |

## Pseudocode

Simplified from `RankGenerator` and `generate_masked_orthogonal_rank_groups()`:

```python
# A rank is a mixed-radix index over the axes in `order`.
order = ["tp", "cp", "ep", "dp", "pp"]
size  = {"tp": 2, "cp": 1, "ep": 1, "dp": 2, "pp": 2}
stride = [1]
for axis in order:
    stride.append(stride[-1] * size[axis])

def ranks_for(token):                     # token = "dp" or "tp-dp", ...
    mask = [axis in token.split("-") for axis in order]
    kept = [s for s, m in zip([size[a] for a in order], mask) if m]
    fixed = [s for s, m in zip([size[a] for a in order], mask) if not m]
    group_size = product(kept)
    groups = []
    for g in range(world_size // group_size):
        fixed_idx = decompose(g, fixed)      # unmasked coordinates
        group = []
        for r in range(group_size):
            kept_idx = decompose(r, kept)    # masked coordinates
            group.append(dot(kept_idx, masked_stride) + dot(fixed_idx, unmasked_stride))
        groups.append(group)
    return groups

for ranks in ranks_for("dp"):
    pg = torch.distributed.new_group(ranks, backend="nccl", timeout=timeout)
    if rank in ranks:
        _DATA_PARALLEL_GROUP = pg
        _DATA_PARALLEL_GLOBAL_RANKS = ranks
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--tensor-model-parallel-size` | `TransformerConfig.tensor_model_parallel_size` | Split each tensor across this many ranks. |
| `--pipeline-model-parallel-size` | `TransformerConfig.pipeline_model_parallel_size` | Split layers into stages. |
| `--virtual-pipeline-model-parallel-size` | `TransformerConfig.virtual_pipeline_model_parallel_size` | Interleaved stages per rank. |
| `--context-parallel-size` | `TransformerConfig.context_parallel_size` | Split the sequence. |
| `--expert-model-parallel-size` | `TransformerConfig.expert_model_parallel_size` | Split MoE experts. |
| `--expert-tensor-parallel-size` | `TransformerConfig.expert_tensor_parallel_size` | TP degree on the expert grid. |
| `--gtp-weight-remat-size` | `TransformerConfig.gtp_weight_remat_size` | Generalized TP weight sharding. |
| `--use-sharp` | `initialize_model_parallel(use_sharp=...)` | Use NCCL SHARP on the DP group. |
| `--nccl-communicator-config-path` | `_load_nccl_comm_cfgs()` | Per-group NCCL settings (JSON). |
| `--distributed-timeout-minutes` | `initialize_model_parallel(distributed_timeout_minutes=...)` | Timeout of every group. |

## How it connects

- **Gives to §03, §04, §05, §06, §09:** the `tp`, `pp`, `dp`, `cp` and `ep` groups.
- **Gives to §01:** `pg_collection`, which chooses the pipeline schedule and the reductions.
- **Gives to §10:** the optimizer shards its state over `intra_dp_cp` and gathers over `inter_dist_opt`.
- **Gives to §12:** the checkpoint sharded state dict is defined over the same groups.
- **Gets from §01:** `_initialize_distributed()`, which calls `torch.distributed.init_process_group` first.

### The same job in torchtitan

torchtitan is PyTorch's reference training stack. Its parallel state is built on PyTorch's own `DeviceMesh` instead of hand-made groups (`torchtitan/distributed/parallelism_context.py`, commit 78e711b). Axis names are an enum `MeshAxisName`: `dp`, `dp_replicate`, `dp_shard`, `tp`, `cp`, `pp`, `ep`, `edp_shard`, `dp_shard_cp`. A `ParallelismContext` dataclass holds the sizes and the meshes. `unfold_dp_axis()` expands the logical `dp` axis into `dp_replicate` and `dp_shard`, which is the HSDP split. Megatron keeps the same ideas but creates each group explicitly, so it can control NCCL options and ordering per group.

## Not confirmed

- The exact set of groups created changes often (GTP, dynamic CP, hierarchical CP, distributed-optimizer instances). I confirmed the fields listed in `ProcessGroupCollection`, but not that every one is created in every configuration.
- The claim that the `dp_cp` group is created first when SHARP is on comes from a comment in the code; I did not run a SHARP job.
