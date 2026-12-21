# 11. Parallelism and EPLB

> Scope: `python/sglang/srt/distributed/` (`parallel_state.py`, `communication_op.py`, `device_communicators/`, `bootstrap.py`), `python/sglang/srt/eplb/` (`eplb_manager.py`, `expert_location.py`, `expert_location_updater.py`, `expert_distribution.py`, `eplb_algorithms/`, `lplb_solver.py`), `python/sglang/srt/elastic_ep/`. Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["8 GPUs, one world"] --> B["TP group: tensor parallel"]
  A --> C["PP group: pipeline stages"]
  A --> D["Attention DP groups: one per replica"]
  A --> E["Attention CP / DCP groups: context split"]
  A --> F["MoE EP group: experts sharded"]
  A --> G["MoE DP group: replicas of experts"]
  B --> H["GroupCoordinator: collectives per group"]
  C --> H
  D --> H
  E --> H
  F --> H
  G --> H
  F --> I["Expert distribution recorder: tokens per expert"]
  I --> J["EPLB algorithm: deepseek, deepseek_vec, elasticity-aware"]
  J --> K["ExpertLocationMetadata: physical to logical maps"]
  K --> L["ExpertLocationUpdater: P2P weight moves"]
  M["Elastic EP state machine"] --> K
  N["LPLB: LP per batch"] --> I
```

SGLang does not run on one parallelism axis. A single deployment can combine tensor, pipeline, expert, attention-data and context parallelism, and the MoE experts can be re-sharded while the server runs. This section is about the group geometry and the expert rebalancing machinery.

## What this part does

- **In:** a world size, the model's layer structure, and flags such as `--tp-size`, `--pp-size`, `--ep-size`, `--dp-size`, `--enable-dp-attention`, `--enable-eplb`.
- **Out:** process groups for every axis, correct collectives inside layers, an expert placement map shared by all ranks, and the ability to move experts between ranks without a restart.
- **Why it exists:** a model larger than one GPU must be split, and each split has a different communication pattern. Attention splits heads; MoE splits experts; pipeline splits layers. They do not have to use the same width, and the code is built to let them differ.

## File map

| Path | One line |
| - | - |
| `distributed/parallel_state.py` | `GroupCoordinator`, `init_distributed_environment`, `initialize_model_parallel` (3,800+ lines), every `get_*_group()` and `get_*_parallel_world_size()`. |
| `distributed/communication_op.py` | `tensor_model_parallel_all_reduce`, `all_gather`, `reduce_scatter`, and friends. |
| `distributed/device_communicators/` | NCCL, custom allreduce, PyNccl, MSCCL++, XPU communicators. |
| `distributed/bootstrap.py`, `bootstrap_rocm.py` | TCP store and rendezvous setup. |
| `distributed/pp_sync_window.py` | Pipeline-parallel sync window used by grammars and other CPU-side barriers. |
| `distributed/gated_launch.py` | Launch ordering for collectives. |
| `eplb/expert_location.py` | `ExpertLocationMetadata`: physical vs logical experts, `p2l` and `l2p` maps, dispatch maps, formatting helpers. |
| `eplb/expert_distribution.py` | `ExpertDistributionRecorder`: per-forward token counts per expert, utilization rate, dump. |
| `eplb/eplb_manager.py` | `EPLBManager`: the rebalance loop. |
| `eplb/expert_location_updater.py` | `ExpertLocationUpdater`: moves expert weights between ranks with P2P sends and buffer copies. |
| `eplb/eplb_algorithms/` | `deepseek.py` (DeepSeek's balanced packing), `deepseek_vec.py`, `elasticity_aware.py`. |
| `eplb/lplb_solver.py`, `lplb_backend.py` | Linear-programming load balancing per batch. |
| `eplb/eplb_simulator/` | Offline evaluation of a placement. |
| `elastic_ep/elastic_ep.py`, `topology.py`, `scale_down_*.py`, `expert_map_repair.py`, `expert_backup_*.py` | Runtime scale up/down, rank fault recovery, expert map repair. |

## How it works, step by step

### 1. The parallel axes

`initialize_model_parallel` (`parallel_state.py`, line 2853) reads the widths from the runtime context and builds groups. Its docstring is the clearest specification:

| Width | Meaning |
| - | - |
| `tp_size` | GPUs used for tensor parallelism (the full TP group). |
| `moe_ep_size` | GPUs used for expert parallelism. |
| `pp_size` | Pipeline stages. |
| `attn_dp_size` | Attention data parallelism: independent attention replicas. |
| `attn_cp_size` | Attention context parallelism: split a sequence's context. |
| `moe_dp_size` | MoE data parallelism. |
| `attn_dcp_size` | Decode context parallelism: split KV across GPUs inside a TP group during decode (HIP/CUDA/NPU/XPU). |
| `shared_experts_tp_size` | Optional TP width for shared experts. |

The docstring's 8-GPU example is worth keeping in mind:

- 2 TP and 4 PP: TP groups `[g0,g1] [g2,g3] [g4,g5] [g6,g7]`, PP groups `[g0,g2,g4,g6] [g1,g3,g5,g7]`.
- 2 attention CP and 4 attention TP (so `tp_size=8`): one TP group of all 8, four CP groups `[g0,g4] [g1,g5] [g2,g6] [g3,g7]`, two attention TP groups `[g0..g3] [g4..g7]`, two MoE EP groups `[g0..g3] [g4..g7]`, four MoE DP groups `[g0,g4] [g1,g5] [g2,g6] [g3,g7]`.

The arithmetic is `attn_tp_size = tp_size // attn_cp_size // attn_dp_size`. A rank can be in many groups at once, one per axis.

### 2. `GroupCoordinator`

`GroupCoordinator` (line 398) wraps PyTorch process groups. One object per axis holds:

- `rank`, `ranks`, `world_size`, `local_rank`, `rank_in_group`;
- `cpu_group` and `device_group`;
- flags for the available communication implementations: `use_pynccl`, `use_mscclpp`, `use_custom_allreduce`, `use_torch_symm_mem_all_reduce`, `use_message_queue_broadcaster`;
- the communicator objects themselves (`pynccl_comm`, `ca_comm`, `torch_symm_mem_comm`, `mq_broadcaster`).

Its methods route a collective to the best implementation for the message size and whether it runs inside a CUDA graph. This is why layer code calls `get_tp_group().all_reduce(x)` rather than `torch.distributed.all_reduce(x)`: the coordinator can pick custom allreduce for small tensors, NCCL for large ones, and a graph-safe path during capture.

The accessors are explicit: `get_tp_group`, `get_attn_tp_group`, `get_shared_experts_tp_group`, `get_attn_cp_group`, `get_dcp_group`, `get_moe_dp_group`, `get_moe_ep_group`, `get_moe_tp_group`, `get_self_pp_group`, `get_pp_group`.

### 3. DP attention

With `--enable-dp-attention`, each attention-DP rank owns its own requests for the attention part, but MoE and MLP layers need all tokens, so the ranks gather into a full batch, run the experts, and scatter back. The scheduler adapter `dp_attn.py` (§03) prepares this:

- `maybe_prepare_mlp_sync_batch(ret, need_sync)`: pad the batch so all ranks have the same token count (`DpPaddingMode`), and set `global_dp_buffer_len` / `global_num_tokens_cpu`.
- `maybe_convert_decode_to_extend(ret)`: a heterogeneous DP step (some ranks prefill, some decode) is converted to one extend batch so the graph is replayable.
- `is_extend_in_batch`: whether the global batch contains an extend, decided identically on all ranks to avoid deadlock.

The attention backend then runs only on the local rows while the MoE all-to-all spans ranks.

### 4. Expert parallelism and DeepEP

MoE experts are sharded over the MoE EP group. Each rank holds a subset of experts, and a token's top-k experts may live anywhere, so dispatch is an all-to-all. SGLang uses DeepEP (a high-performance expert dispatch library) with normal and low-latency paths, and the expert distribution recorder hooks both (`on_deepep_dispatch_normal`, `on_deepep_dispatch_low_latency`). On DP attention, each EP rank counts its local tokens and all-reduces so every rank has identical global counts.

### 5. EPLB: why and how

Expert parallelism is balanced only if tokens spread evenly across experts. In practice a few experts get most tokens (hot experts), and their ranks become the bottleneck while other ranks idle. **EPLB** (expert-parallel load balancing) fixes this by moving experts between ranks at run time.

The pieces:

1. **Measure.** `ExpertDistributionRecorder` (`expert_distribution.py`) counts, per forward, how many tokens each expert received. It keeps single-pass gatherers per layer, an accumulator (`_DetailAccumulator`, `_StatAccumulator`) with a sliding window, and a utilization-rate metric. `dump_record()` returns `logical_count` and `average_utilization_rate_over_window`.
2. **Decide.** `EPLBManager.rebalance` (`eplb_manager.py`, line 102) checks whether the window's imbalance is worth a move (`_check_rebalance_needed`), then runs an algorithm from `eplb_algorithms/`:
   - `deepseek.py`: DeepSeek's `balanced_packing` / `_greedy_packing`, copied from the official EPLB repo. It packs weighted experts into ranks so each rank holds the same number and total weight is balanced.
   - `deepseek_vec.py`: a vectorized variant.
   - `elasticity_aware.py`: accounts for ranks that may join or leave.
   `LPLBSolver` (`lplb_solver.py`) is a different approach: per batch, solve a small linear program that assigns tokens to physical experts optimally, so no weights move.
3. **Describe.** `ExpertLocationMetadata` (`expert_location.py`, line 85) is the map: `physical_to_logical_map` (p2l: which logical expert each physical slot holds), `logical_to_physical_map` (l2p), per-layer and per-rank. It is initialized trivially (`init_trivial`), by a mapping (`init_by_mapping`), or by EPLB (`init_by_eplb`), and updated in place (`update`, `adopt_scaled_in_place`). It also computes dispatch maps (`compute_logical_to_rank_dispatch_physical_map`) that prefer local or same-node experts when several copies exist.
4. **Move.** `ExpertLocationUpdater` (`expert_location_updater.py`, line 44) transfers the actual weight tensors: it computes P2P ops (`_create_isend_ops`, `_create_p2p_recv_and_buffer2weight_copy`), executes them (`_execute_p2p_ops`), and copies from buffers into the destination weights (`_execute_buffer2weight_copies`). It works in chunks of layers to bound memory, and a canary check (`_update_expert_weights_with_canary`) verifies a sample before trusting the move.
5. **Repeat.** `_entrypoint` yields for `eplb_rebalance_num_iterations` forwards, then rebalances again.

All ranks must agree on the layout. If a chunk installs on some ranks and fails on others, the code raises `ExpertLayoutDivergence`, because a divergent map would silently corrupt routing.

### 6. Elastic EP

`elastic_ep/` makes the EP world resizable at run time:

- `ElasticEPState` / `ElasticEPStateManager` (`elastic_ep.py`) hold the scale state machine: phases such as `joining`, `configuring_data_plane`, `syncing_new_world`, `serving_expanded`, `serving_shrunk`, `warming_up`, `failed`, plus `request_scale(n)`, `begin_scale`, `commit_scale`, `settle_warmup`, `get_effective_ep_size`, `get_data_plane_ep_size`.
- `topology.py` checks that a joining cohort has the same attention topology (`validate_scale_cohort_topology`, `physical_ep_size_to_dp_size`) and maintains `ScaleCohort`s.
- `scale_down_driver.py` / `scale_down_finalizer.py` / `scale_down_state.py` drain and retire ranks safely: barriers via the store, departure announcements, process-group cleanup.
- `expert_map_repair.py` and `expert_backup_client.py` / `expert_backup_manager.py` restore expert weights after a rank fault or a scale.

The scheduler has an admission gate for the reconfiguration window (§03): while the expert map is stale (`FLIP_MASK -> RECONFIG`), it runs no batches.

### 7. Rank fault recovery

If an EP rank dies, the remaining ranks run `maybe_recover_ep_ranks`, rebuild the world group, rejoin the faulted ranks if they come back (`try_recover_ranks`, `try_recover_faulted_ranks`), and rebalance experts (`maybe_rebalance_after_rank_fault`). `ElasticEPState.is_active_equal_last` and the active-bit mask record which global ranks are serving.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `GroupCoordinator` | `parallel_state.py` | Group ranks, CPU/device process groups, communicator objects and flags. |
| `ExpertLocationMetadata` | `expert_location.py` | `physical_to_logical_map[layer, physical]`, `logical_to_physical_map`, `logical_to_rank_dispatch_physical_map`, per-rank/global sizes. |
| `ExpertDistributionMetrics` | `expert_distribution.py` | Per-expert token counts, utilization rate, heatmap. |
| `ElasticEPState` | `elastic_ep.py` | Active rank mask, effective/pending EP size, scale phase, last error, cohort data. |
| `ScaleCohort` | `topology.py` | Joining ranks, attention topology, rank offset. |
| `LPLBSolver` | `lplb_solver.py` | LP matrices and per-batch `log2phy_prob`. |

## Pseudocode

The EPLB loop, simplified:

```python
def eplb_entrypoint():
    while True:
        for _ in range(rebalance_num_iterations):
            yield                                  # one forward pass
        rebalance()

def rebalance():
    if scale_pending():
        return
    record = recorder.dump_record()                # logical_count per expert
    if not is_imbalanced(record.utilization_rate):
        return
    new_p2l = algorithm(record.logical_count, num_gpus, num_physical)   # balanced packing
    metadata = compute_metadata(new_p2l)            # p2l, l2p, dispatch maps
    for chunk in chunks_of_layers:
        updater.update(metadata, chunk)             # P2P move weights
        metadata.update(chunk)                     # install
```

A parallel group collective, simplified:

```python
class GroupCoordinator:
    def all_reduce(self, x):
        if self.use_custom_allreduce and x.numel() <= ca_threshold:
            return self.ca_comm.all_reduce(x)
        if self.use_pynccl and is_in_cuda_graph():
            return self.pynccl_comm.all_reduce(x)
        return torch.distributed.all_reduce(x, group=self.device_group)
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--tp-size` | `initialize_model_parallel` | Tensor parallel width. |
| `--pp-size` | `initialize_model_parallel` | Pipeline stages. |
| `--ep-size` | `initialize_model_parallel` | Expert parallel width. |
| `--dp-size` / `--enable-dp-attention` | `initialize_model_parallel`, `dp_attn.py` | Attention data parallelism. |
| `--enable-dp-lm-head` | DP adapter | LM head distributed over DP ranks. |
| `--attn-cp-size` | `initialize_model_parallel` | Context parallelism. |
| `--enable-eplb` | `EPLBManager` | Turn on expert rebalancing. |
| `--eplb-rebalance-num-iterations`, `--eplb-rebalance-layers-per-chunk` | `EPLBManager` | How often and how much per rebalance. |
| `--eplb-algorithm` | `eplb_algorithms/` | `deepseek`, `deepseek-vec`, `elasticity-aware`. |
| `--enable-lplb` | `LPLBSolver` | Per-batch LP dispatch instead of weight moves. |
| `--enable-elastic-ep` | `ElasticEPStateManager` | Runtime scale up/down. |
| `--moe-a2a-backend` (`deepep`, ...) | MoE dispatch | All-to-all backend. |
| `--enable-symm-mem`, `--disable-custom-all-reduce` | `GroupCoordinator` | Which collective implementations are allowed. |

## How it connects

- **← From §01:** the parallel sizes come from `ServerArgs` and the process launch count.
- **← From §03:** DP attention adapters and the elastic-EP admission gate are scheduling decisions.
- **← From §04:** each rank owns its shard of the KV pool.
- **← From §05:** DP padding and PP proxy tensors are part of the forward.
- **← From §07:** weight sharding follows the parallel layout.
- **← From §09:** draft parallel layouts can differ from the target's.
- **← From §10:** PD roles must agree on the TP/DP layout in `KVArgs`.
- **→ To §14:** expert placement, scale state and communication time are observable.

## Not confirmed

- The exact group-construction order in `initialize_model_parallel` is long; I confirmed the axes and the example from its docstring, not every subgroup.
- EPLB rebalance defaults (iterations, layers per chunk, algorithm) depend on the model and flags.
- Elastic scale-down state machine phases are summarized from the state manager, not traced end to end.
- LPLB is only outlined: I read its docstring and solver interface, not the full LP formulation.

