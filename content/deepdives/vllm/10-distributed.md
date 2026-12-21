# 10. Distributed inference, disaggregated prefill and KV offload

> Scope: `vllm/distributed/` (parallel_state.py, communication_op.py, device_communicators/, kv_transfer/, ec_transfer/, eplb/, elastic_ep/, pp_transport/, weight_transfer/, kv_events.py, small files), `vllm/config/parallel.py`, `vllm/v1/engine/coordinator.py`, `vllm/v1/worker/dp_utils.py`, `vllm/v1/kv_offload/`, `vllm/v1/simple_kv_offload/`, `vllm/v1/hisparse/` (short). Design docs used as a map: `docs/design/dbo.md`, `docs/design/nixl_kv_push_connector.md`, `docs/design/nixl_kv_cache_lease.md`, `docs/design/hisparse.md`. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    accTitle: In one picture
    accDescr: Flowchart: ParallelConfig (config/parallel.py); init_distributed_environment(); World group (all ranks); initialize_model_parallel(); _TP group; _PP group; ...
    CFG["ParallelConfig (config/parallel.py)"] --> INIT["init_distributed_environment()"]
    INIT --> WORLD["World group (all ranks)"]
    WORLD --> IMP["initialize_model_parallel()"]
    IMP --> TP["_TP group"]
    IMP --> PP["_PP group"]
    IMP --> DP["_DP group"]
    IMP --> EP["_EP group"]
    IMP --> DCP["_DCP and _PCP groups"]
    TP --> GC["GroupCoordinator"]
    PP --> GC
    DP --> GC
    EP --> GC
    GC --> DEVC["CudaCommunicator (device_communicators)"]
    DEVC --> AR["all-reduce backends: custom AR, symm mem, FlashInfer, pynccl"]
    DEVC --> A2A["All2AllManager: AgRs, DeepEP, MoRI, NIXL EP, FlashInfer"]
    PP --> PPT["PPTransport: NcclTransport or CopyEngineTransport"]
    EP --> EPLB["EplbState (eplb/)"]
    SCHED["Scheduler"] --> KVC["KVConnectorBase_V1 scheduler side"]
    KVC --> KVW["KVConnectorBase_V1 worker side"]
    KVW --> NIXL["NixlConnector, Mooncake, LMCache, ..."]
    KVW --> OFF["OffloadingConnector and SimpleCPUOffloadConnector"]
    OFF --> CPU["CPU or disk KV tier (v1/kv_offload)"]
```

vLLM runs one model on many GPUs. Each GPU runs one worker process, called a *rank*.
`parallel_state.py` cuts the ranks into *process groups*: TP, PP, DP, EP, DCP and PCP.
Each group has a `GroupCoordinator`, which owns the collective operations for that group.
A second, separate path moves the KV cache between engines (disaggregated prefill) or between GPU and CPU/disk (KV offload).
This path is the *KV connector* API.

## What this part does

This part has three jobs.

1. **Split one model over many GPUs.**
   - Input: `ParallelConfig` (sizes for TP, PP, DP, EP, DCP, PCP) and the world size.
   - Output: process groups, and fast collective operations (all-reduce, all-gather, reduce-scatter, all-to-all, send/recv) for model layers to call.
2. **Move KV cache between engines.**
   - Input: `KVTransferConfig` (`--kv-transfer-config`), and `kv_transfer_params` on each request.
   - Output: KV blocks that arrive in the GPU block pool of another engine. The decode engine does not have to compute the prompt again.
3. **Move KV cache to a slower, larger tier.**
   - Input: `--kv-offloading-size` (or an explicit offloading connector).
   - Output: KV blocks that are copied to CPU memory (or disk, or a remote store). Later requests load them back instead of recomputing them.

The part also holds helpers that are close to these jobs: expert-parallel load balancing (EPLB), elastic EP (add or remove DP ranks at run time), encoder-cache transfer (EC connectors), weight transfer from a trainer (RL use), and KV cache events for routers.

## File map

| Path | What it does |
| --- | --- |
| `distributed/parallel_state.py` | `GroupCoordinator`; global groups `_WORLD`, `_TP`, `_PP`, `_DP`, `_EP`, `_EPLB`, `_DCP`, `_PCP`, `_ETP`, `_ENGRAM_DP`; `init_distributed_environment()`, `initialize_model_parallel()`; torch custom ops `all_reduce`, `all_gather`, `reduce_scatter`. |
| `distributed/communication_op.py` | Thin helpers: `tensor_model_parallel_all_reduce()`, `..._all_gather()`, `..._reduce_scatter()`, `..._gather()`, `broadcast_tensor_dict()`. All go to `get_tp_group()`. |
| `distributed/utils.py` | `get_pp_indices()` (layer split for PP), `split_tensor_along_last_dim()`, `StatelessProcessGroup`, `stateless_init_torch_distributed_process_group()`, TCP store helpers. |
| `distributed/stateless_coordinator.py` | `StatelessGroupCoordinator`: a `GroupCoordinator` that does not use the global torch process group. Used by elastic EP. |
| `distributed/device_communicators/` | Device-level backends for collectives. See the table in "Device communicators". |
| `distributed/pp_transport/__init__.py` | `PPTransport` ABC, `NcclTransport`, `PPBroadcast`, `NcclBroadcast`, `create_pp_transport()`. |
| `distributed/pp_transport/copy_engine.py`, `rocm_sdma.py` | `CopyEngineTransport`: PP send/recv with GPU copy engines and flags in GPU memory (no SMs, no CPU wait). SDMA variant for ROCm. |
| `distributed/kv_transfer/kv_connector/v1/base.py` | `KVConnectorBase_V1`: the connector API (scheduler-side and worker-side hooks). |
| `distributed/kv_transfer/kv_connector/factory.py` | `KVConnectorFactory`: name to class registry, `create_connector()`. |
| `distributed/kv_transfer/kv_connector/utils.py` | `KVOutputAggregator`: joins `KVConnectorOutput` from all workers. |
| `distributed/kv_transfer/kv_transfer_state.py` | Global worker-side connector: `ensure_kv_transfer_initialized()`, `get_kv_transfer_group()`. |
| `distributed/kv_transfer/kv_connector/v1/*` | Concrete connectors (NIXL, Mooncake, LMCache, offloading, ...). See the connector table. |
| `distributed/kv_transfer/kv_checksum/` | Optional KV checksums for transferred blocks (`enable_kv_checksum`). |
| `distributed/ec_transfer/` | Encoder-cache (EC) connectors for multimodal encoder outputs: `ECConnectorBase`, `ECConnectorFactory`, CPU, tiering and Mooncake EC connectors, EC events. |
| `distributed/eplb/` | Expert-parallel load balancer: `EplbState`, policies (`DefaultEplbPolicy`, `Lpt2dEplbPolicy`), weight move (`rebalance_execute.py`), communicators, async worker. |
| `distributed/elastic_ep/` | Elastic EP: scale DP/EP up or down while serving (`ElasticEPScalingState`, `ElasticEPScalingExecutor`). |
| `distributed/weight_transfer/` | Weight sync from a trainer into running workers. Engines: `nccl`, `ipc`, `sparse_nccl`, `sparse_disk`, `sharded_rdt`, `sharded_nixl`, `nccl_m2n`, `modelexpress`, `connex`, `inproc`. |
| `distributed/kv_events.py` | KV cache events (`BlockStored`, `BlockRemoved`, `AllBlocksCleared`), `KVEventAggregator`, `ZmqEventPublisher`. |
| `distributed/aux_output_connector/` | Scheduler/worker control plane for auxiliary per-request outputs (for example routed experts). |
| `distributed/engram_pool/` | Read-only tables split by rows over a peer group of GPUs (NVLink or RDMA fetch). Used by some model families. |
| `distributed/mooncake_store.py`, `nixl_utils.py`, `localization.py` | Shared Mooncake store config; NIXL helpers; per-device locality-domain streams and pools. |
| `config/parallel.py` | `ParallelConfig` and `EPLBConfig`: all sizes and switches. Computes `world_size`. |
| `v1/engine/coordinator.py` | `DPCoordinator` process: collects DP engine load, keeps the "request wave" state, sends `START_DP_WAVE`. |
| `v1/worker/dp_utils.py` | `coordinate_batch_across_dp()`: one small all-reduce per step to agree on padding, micro-batching and CUDA graph mode across DP ranks. |
| `v1/kv_offload/` | Native offload core: `OffloadingSpec`, `OffloadingManager`, `OffloadingWorker`; `cpu/` primary tier; `tiering/` secondary tiers (fs, obj, p2p, kvcr); `fs/` direct GPU-to-file path. |
| `v1/simple_kv_offload/` | `SimpleCPUOffloadConnector` internals: `SimpleCPUOffloadScheduler`, `SimpleCPUOffloadWorker`, DMA copy and disk backends. |
| `v1/hisparse/` | HiSparse: host-backed sparse KV for sparse-attention models; GPU holds a "hot" subset. Uses `HiSparseConnector`. |

## How it works, step by step

### 1. From world size to ranks

`ParallelConfig.__post_init__()` in `config/parallel.py` computes:

```
world_size = pipeline_parallel_size * tensor_parallel_size * prefill_context_parallel_size
```

DP is not in `world_size`. One engine core (one scheduler) owns `world_size` GPUs.
With DP > 1 there are `data_parallel_size` engine cores.
The property `world_size_across_dp` is `world_size * data_parallel_size`.
DCP is also not in `world_size`. DCP reuses the TP ranks (see 1.3).

Each worker calls `init_worker_distributed_environment()` in `v1/worker/gpu_worker.py`. It does three things in order:

1. `set_custom_all_reduce(not parallel_config.disable_custom_all_reduce)`.
2. `init_distributed_environment()` in `parallel_state.py`. This calls `torch.distributed.init_process_group` and builds `_WORLD`.
   With DP > 1 (and not elastic EP), it shifts the rank: `rank = data_parallel_rank * world_size + rank`, and it sets the world size to `world_size_across_dp`. So all DP engines join one big torch world.
3. `ensure_model_parallel_initialized()` → `initialize_model_parallel()`.

### 1.1 How groups are cut from one tensor of ranks

`initialize_model_parallel()` puts all ranks in a 5-D tensor. The order is fixed:

```
ExternalDP x DP x PP x PCP x TP      (TP changes fastest)
all_ranks = torch.arange(world_size).reshape(-1, dp, pp, pcp, tp)
```

To get the groups of one dimension, the code moves that dimension to the last place, reshapes to 2-D, and unbinds the rows. Each row is one group.

| Group | Code (simplified) | Members |
| --- | --- | --- |
| `_TP` | `all_ranks.view(-1, tp)` | Neighbor ranks. Same DP, PP, PCP index. |
| `_PCP` | `all_ranks.transpose(3, 4).reshape(-1, pcp)` | Same TP, PP, DP index. |
| `_DCP` | `reshape(-1, dcp)` (after `transpose(-1, -2)` if `dcp > 1`) | A subset of TP (or TP x PCP) ranks. |
| `_PP` | `all_ranks.transpose(2, 4).reshape(-1, pp)` | Same TP slot in each stage. |
| `_DP` | `all_ranks.transpose(1, 4).reshape(-1, dp)` | Same TP/PP slot in each DP engine. |
| `_EP` | `all_ranks.transpose(1, 2).reshape(-1, dp * pcp * tp)` | All DP x PCP x TP ranks of one PP stage. Only built for MoE models. |
| `_EPLB` | same ranks as `_EP` | Separate group so EPLB weight moves do not deadlock with MoE collectives. Built only when `enable_eplb` and `eplb_config.rebalance`. |

TP ranks are neighbors. The docstring says the caller should keep neighbor ranks on the same node. Then TP traffic stays on NVLink.

The groups are built by `init_model_parallel_group()`, which makes a `GroupCoordinator`. Only `_TP` and `_DCP` get a shared-memory `MessageQueue` broadcaster (`use_message_queue_broadcaster=True`). Only `_EP` asks for an all-to-all manager (`use_all2all=parallel_config.use_all2all`).

<figure class="dg">
<svg viewBox="0 0 500 380" role="img" aria-label="Eight ranks for tp 2, pp 2, dp 2. Each DP engine holds a 2 by 2 grid: TP pairs side by side, PP stages top to bottom. Rank equals dp times 4 plus pp times 2 plus tp. The lists below give the TP, PP, DP and EP groups."><title>Eight ranks for tp 2, pp 2, dp 2. Each DP engine holds a 2 by 2 grid: TP pairs side by side, PP stages top to bottom. Rank equals dp times 4 plus pp times 2 plus tp. The lists below give the TP, PP, DP and EP groups.</title><desc>The page's tp=2, pp=2 example with dp=2 added: one reshape of the rank list gives every group. TP pairs are neighbours, PP arrows carry hidden states down a stage, the dashed arc is one DP group.</desc>
<defs><marker id="vl10aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">tp=2, pp=2, dp=2 → 8 ranks</text>
<text class="s m" x="228" y="44" text-anchor="middle">DP group [0, 4]</text>
<rect class="bx" x="20" y="72" width="210" height="140" rx="8"/>
<text class="s m" x="30" y="117">pp0</text>
<rect class="bxa" x="70" y="92" width="66" height="40" rx="5"/><text x="103" y="117" text-anchor="middle">rank 0</text>
<rect class="bxa" x="152" y="92" width="66" height="40" rx="5"/><text x="185" y="117" text-anchor="middle">rank 1</text>
<path class="la" d="M136,112 H152"/>
<text class="s m" x="30" y="185">pp1</text>
<rect class="bxa" x="70" y="160" width="66" height="40" rx="5"/><text x="103" y="185" text-anchor="middle">rank 2</text>
<rect class="bxa" x="152" y="160" width="66" height="40" rx="5"/><text x="185" y="185" text-anchor="middle">rank 3</text>
<path class="la" d="M136,180 H152"/>
<path class="ln" d="M103,132 V158" marker-end="url(#vl10aa)"/>
<text class="s m" x="103" y="228" text-anchor="middle">tp0</text>
<path class="ln" d="M185,132 V158" marker-end="url(#vl10aa)"/>
<text class="s m" x="185" y="228" text-anchor="middle">tp1</text>
<text class="s" x="125" y="250" text-anchor="middle">DP engine 0</text>
<rect class="bx" x="270" y="72" width="210" height="140" rx="8"/>
<text class="s m" x="280" y="117">pp0</text>
<rect class="bxa" x="320" y="92" width="66" height="40" rx="5"/><text x="353" y="117" text-anchor="middle">rank 4</text>
<rect class="bxa" x="402" y="92" width="66" height="40" rx="5"/><text x="435" y="117" text-anchor="middle">rank 5</text>
<path class="la" d="M386,112 H402"/>
<text class="s m" x="280" y="185">pp1</text>
<rect class="bxa" x="320" y="160" width="66" height="40" rx="5"/><text x="353" y="185" text-anchor="middle">rank 6</text>
<rect class="bxa" x="402" y="160" width="66" height="40" rx="5"/><text x="435" y="185" text-anchor="middle">rank 7</text>
<path class="la" d="M386,180 H402"/>
<path class="ln" d="M353,132 V158" marker-end="url(#vl10aa)"/>
<text class="s m" x="353" y="228" text-anchor="middle">tp0</text>
<path class="ln" d="M435,132 V158" marker-end="url(#vl10aa)"/>
<text class="s m" x="435" y="228" text-anchor="middle">tp1</text>
<text class="s" x="375" y="250" text-anchor="middle">DP engine 1</text>
<path class="ln dash" d="M103,92 C103,56 353,56 353,92"/>
<text class="s mono" x="20" y="282">TP rows: [0,1] [2,3] [4,5] [6,7]</text>
<text class="s mono" x="20" y="302">PP columns: [0,2] [1,3] [4,6] [5,7]</text>
<text class="s mono" x="20" y="322">DP: [0,4] [1,5] [2,6] [3,7]</text>
<text class="s mono" x="20" y="342">EP (MoE): [0,1,4,5] [2,3,6,7]</text>
<text class="s mono ac" x="20" y="368">rank = dp·4 + pp·2 + tp (TP changes fastest)</text>
</svg>
<figcaption>The page's tp=2, pp=2 example with dp=2 added: one reshape of the rank list gives every group. TP pairs are neighbours, PP arrows carry hidden states down a stage, the dashed arc is one DP group.</figcaption>
</figure>

### 1.2 Example: TP=2 x PP=2 on 4 GPUs

With `tp=2`, `pp=2`, `dp=1`, `pcp=1`: `all_ranks[0, 0, pp, 0, tp] = pp * 2 + tp`.

- TP groups: `[0, 1]` and `[2, 3]`.
- PP groups: `[0, 2]` and `[1, 3]`.
- If the model is MoE, the EP group (dp*pcp*tp = 2): `[0, 1]` and `[2, 3]`.

```mermaid
flowchart LR
    accTitle: 1.2 Example: TP=2 x PP=2 on 4 GPUs
    accDescr: Flowchart: PP stage 0: layers 0 to L/2-1; GPU 0: TP rank 0, PP rank 0; GPU 1: TP rank 1, PP rank 0; PP stage 1: layers L/2 to L-1; GPU 2: TP rank 0, PP rank 1; GPU 3: TP rank 1, ...
    subgraph S0["PP stage 0: layers 0 to L/2-1"]
        G0["GPU 0: TP rank 0, PP rank 0"]
        G1["GPU 1: TP rank 1, PP rank 0"]
        G0 <-->|"all-reduce (TP group 0,1)"| G1
    end
    subgraph S1["PP stage 1: layers L/2 to L-1"]
        G2["GPU 2: TP rank 0, PP rank 1"]
        G3["GPU 3: TP rank 1, PP rank 1"]
        G2 <-->|"all-reduce (TP group 2,3)"| G3
    end
    G0 -->|"IntermediateTensors (PP group 0,2)"| G2
    G1 -->|"IntermediateTensors (PP group 1,3)"| G3
    G2 -->|"sampled tokens broadcast"| G0
    G3 -->|"sampled tokens broadcast"| G1
```

Each stage holds half of the layers. Inside a stage, the two GPUs hold half of each weight matrix.
Hidden states go from GPU 0 to GPU 2 and from GPU 1 to GPU 3, at the same time.

### 1.3 `GroupCoordinator`

`GroupCoordinator.__init__()` (`parallel_state.py`) gets `group_ranks` (a list of rank lists). For each list it creates two torch groups:

- `device_group`: NCCL (or the platform backend). For tensors on the GPU.
- `cpu_group`: Gloo. For control messages and Python objects.

Every rank must call `new_group` for every list, also for lists that do not contain it. That is a torch rule. The coordinator keeps only the group that contains its rank, and sets `ranks`, `world_size` and `rank_in_group`.
With `VLLM_DISTRIBUTED_USE_SPLIT_GROUP=1` it uses `_create_subgroups_split_group()` instead of `new_group`.

Then, if `world_size > 1`, it builds the device communicator:

```
device_comm_cls = resolve_obj_by_qualname(current_platform.get_device_communicator_cls())
self.device_communicator = device_comm_cls(cpu_group=..., device=..., device_group=..., unique_name=..., use_all2all=...)
```

On CUDA this class is `CudaCommunicator`.

Main methods:

| Method | What it does |
| --- | --- |
| `all_reduce(x)` | Returns `x` if `world_size == 1`. Else calls `torch.ops.vllm.all_reduce` (when the platform wants custom-op collectives) or `_all_reduce_out_place()`. Always out of place, so `torch.compile` can trace it. |
| `all_gather`, `all_gatherv`, `reduce_scatter`, `reduce_scatterv`, `gather`, `broadcast` | Same pattern, go to the device communicator. |
| `broadcast_object`, `send_object`, `recv_object` | Pickled objects over `cpu_group`. |
| `send_tensor_dict` / `isend_tensor_dict`, `recv_tensor_dict` / `irecv_tensor_dict` | Send a dict of tensors to the next rank. Metadata goes over the CPU group. Tensors go over the device group. Option: each TP rank sends only `1/tp` of each tensor and the receiver does an all-gather in its TP group. |
| `dispatch_router_logits`, `dispatch`, `combine` | MoE all-to-all, forwarded to `device_communicator.all2all_manager`. |
| `graph_capture()` | Context manager that lets custom all-reduce register CUDA graph buffers. |

The custom op path needs a string key. `_register_group()` stores each coordinator in a weak dict `_groups` under `unique_name` (for example `tp:0`). The custom op `all_reduce(tensor, group_name)` looks up the coordinator by that name. The `*_fake` functions give the output shape for tracing.

For the TP group only, `_all_reduce_out_place()` wraps the call with `dbo_switch_to_comm_sync("all-reduce-overlap")` and `dbo_yield_and_switch_from_comm_to_compute(...)`. This lets Dual Batch Overlap (DBO) run the all-reduce of one micro-batch while the other micro-batch computes.

### 2. Tensor parallel (TP)

TP splits each weight matrix over the TP ranks. The model code uses two layer types from `model_executor/layers/linear.py`:

- `ColumnParallelLinear`: splits the weight by output columns. Each rank computes `Y_i = X @ W_i`. No communication is needed, unless `gather_output=True` (then `tensor_model_parallel_all_gather`). `QKVParallelLinear` and `MergedColumnParallelLinear` are column-parallel too.
- `RowParallelLinear`: splits the weight by input rows. The input is already split (`input_is_parallel`). Each rank computes a partial sum `Y_i = X_i @ W_i`. Then `tensor_model_parallel_all_reduce(output_parallel)` sums the parts. Only rank 0 adds the bias, so the bias is added once.

So one transformer MLP is: column-parallel up-projection → activation (local) → row-parallel down-projection → one all-reduce. Attention is the same: column-parallel QKV (each rank owns `num_heads / tp` heads) → local attention → row-parallel output projection → one all-reduce. `VocabParallelEmbedding` splits the vocabulary and also ends with an all-reduce.

<figure class="dg">
<svg viewBox="0 0 500 420" role="img" aria-label="Tensor-parallel MLP on 2 ranks. Both ranks get x of shape T by H. Each computes h with its column half of W_up, shape T by I over 2, applies silu locally, multiplies by its row half of W_down to get a partial T by H sum. Rank 0 adds the bias. One all-reduce sums the partials into y on every rank."><title>Tensor-parallel MLP on 2 ranks. Both ranks get x of shape T by H. Each computes h with its column half of W_up, shape T by I over 2, applies silu locally, multiplies by its row half of W_down to get a partial T by H sum. Rank 0 adds the bias. One all-reduce sums the partials into y on every rank.</title><desc>The column-parallel up-projection needs no talk; the row-parallel down-projection leaves partial sums that one all-reduce adds up.</desc>
<defs><marker id="vl10ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl10bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="12" width="160" height="30" rx="5"/><text class="mono" x="250" y="32" text-anchor="middle">x  [T, H]</text>
<text class="s m" x="340" y="32">copy on each rank</text>
<path class="ln" d="M220,42 L132,76" marker-end="url(#vl10ba)"/><path class="ln" d="M280,42 L368,76" marker-end="url(#vl10ba)"/>
<text class="h" x="30" y="70">rank 0</text>
<rect class="bxa" x="30" y="78" width="200" height="32" rx="5"/><text class="mono s" x="130" y="99" text-anchor="middle">h = x @ W_up[:, part]</text>
<text class="s m" x="130" y="128" text-anchor="middle">h: [T, I/2], no comm</text>
<path class="ln" d="M130,134 V146" marker-end="url(#vl10ba)"/>
<rect class="bx" x="30" y="148" width="200" height="32" rx="5"/><text class="s" x="130" y="169" text-anchor="middle">silu(h), local</text>
<path class="ln" d="M130,180 V196" marker-end="url(#vl10ba)"/>
<rect class="bxa" x="30" y="198" width="200" height="32" rx="5"/><text class="mono s" x="130" y="219" text-anchor="middle">y₀ = h @ W_down[part, :]</text>
<text class="s m" x="130" y="248" text-anchor="middle">y₀: [T, H], partial sum</text>
<text class="s ac" x="130" y="266" text-anchor="middle">+ bias (rank 0 only)</text>
<text class="h" x="270" y="70">rank 1</text>
<rect class="bxa" x="270" y="78" width="200" height="32" rx="5"/><text class="mono s" x="370" y="99" text-anchor="middle">h = x @ W_up[:, part]</text>
<text class="s m" x="370" y="128" text-anchor="middle">h: [T, I/2], no comm</text>
<path class="ln" d="M370,134 V146" marker-end="url(#vl10ba)"/>
<rect class="bx" x="270" y="148" width="200" height="32" rx="5"/><text class="s" x="370" y="169" text-anchor="middle">silu(h), local</text>
<path class="ln" d="M370,180 V196" marker-end="url(#vl10ba)"/>
<rect class="bxa" x="270" y="198" width="200" height="32" rx="5"/><text class="mono s" x="370" y="219" text-anchor="middle">y₁ = h @ W_down[part, :]</text>
<text class="s m" x="370" y="248" text-anchor="middle">y₁: [T, H], partial sum</text>
<text class="s m" x="370" y="266" text-anchor="middle">no bias</text>
<path class="lw" d="M130,274 L218,298" marker-end="url(#vl10bb)"/><path class="lw" d="M370,274 L282,298" marker-end="url(#vl10bb)"/>
<rect class="bxw" x="140" y="300" width="220" height="34" rx="5"/><text x="250" y="322" text-anchor="middle">all-reduce: y₀ + y₁</text>
<path class="ln" d="M250,334 V354" marker-end="url(#vl10ba)"/>
<rect class="bxo" x="140" y="356" width="220" height="34" rx="5"/><text x="250" y="378" text-anchor="middle">y [T, H] on each rank</text>
<text class="s m" x="250" y="410" text-anchor="middle">TP = 2, I = MLP width; one all-reduce per MLP</text>
</svg>
<figcaption>The column-parallel up-projection needs no talk; the row-parallel down-projection leaves partial sums that one all-reduce adds up.</figcaption>
</figure>

#### The all-reduce backend choice

`CudaCommunicator.all_reduce()` (`device_communicators/cuda_communicator.py`) tries backends in this order. The first one that accepts the tensor wins:

1. NCCL symmetric memory (`should_nccl_symm_mem_allreduce`) → `torch.ops.vllm.all_reduce_symmetric_with_copy`.
2. `QuickAllReduce` (ROCm, quantized all-reduce: FP, INT8, INT6, INT4, INT3 regimes).
3. FlashInfer PCIe IPC all-reduce (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`).
4. FlashInfer all-reduce (`VLLM_ALLREDUCE_USE_FLASHINFER`, off under `VLLM_BATCH_INVARIANT`).
5. AITER custom all-reduce (ROCm).
6. vLLM `CustomAllreduce` (`custom_all_reduce.py` + `csrc/custom_all_reduce.cuh`).
7. Batch-invariant all-reduce on ROCm (when `VLLM_BATCH_INVARIANT`).
8. `SymmMemCommunicator` (torch symmetric memory, `VLLM_ALLREDUCE_USE_SYMM_MEM`, default on).
9. `PyNcclCommunicator.all_reduce()`.
10. Fallback: `torch.distributed.all_reduce` on the device group.

Only a group whose name is exactly `tp` may use custom all-reduce, symmetric memory, FlashInfer or AITER. Other groups go straight to pynccl.

`CustomAllreduce` works only inside one node. It supports world sizes `[2, 4, 6, 8, 16]` and inputs below `max_size` (default `8192 * 1024` bytes). Each GPU maps the buffers of its peers with CUDA IPC. A kernel (`cross_device_reduce_1stage` or `cross_device_reduce_2stage`) reads the peers' data directly over NVLink/P2P and sums it. For 2 GPUs, or a fully connected NVLink topology, any size below `max_size` qualifies. For large tensors NCCL is faster, so they fall through to pynccl.

### 3. Pipeline parallel (PP)

PP splits the layers. `get_pp_indices(num_hidden_layers, pp_rank, pp_size)` in `distributed/utils.py` returns `(start_layer, end_layer)`.
The default split is even. Extra layers go to all stages except the last (the last stage also holds the final norm and LM head). If the extra count is small, it goes to the middle stages only. `VLLM_PP_LAYER_PARTITION="a,b,c"` overrides the split.

`make_layers()` in `model_executor/models/utils.py` builds a `ModuleList` of length `num_hidden_layers`. Layers outside `[start, end)` are `PPMissingLayer()` placeholders, so weight names stay the same.

The step on a PP rank (`Worker.execute_model()` in `v1/worker/gpu_worker.py`):

1. `self._pp_transport.wait_sends()`: wait until the last step's sends no longer read their buffers.
2. If not the first stage: `intermediate_tensors = self._pp_transport.recv(get_pp_group())`.
3. Run the model runner. A non-last stage returns `IntermediateTensors` (a dict, usually `hidden_states` and `residual`).
4. If not the last stage: `self._pp_transport.send(output.tensors, get_pp_group())`, and return `None`.

`create_pp_transport()` picks the transport:

- `VLLM_PP_TRANSPORT=nccl` → `NcclTransport`. It calls `pp_group.isend_tensor_dict(..., all_gather_group=get_tp_group())`. Each TP rank sends a `1/tp` slice and the next stage all-gathers it. Sequence-parallel tensors are not sliced; they go whole between matching TP ranks.
- `auto` (default) → `CopyEngineTransport` if every PP GPU is an NVLink peer. On ROCm `auto` stays on NCCL. If copy engines are not usable, it falls back to NCCL.

`CopyEngineTransport` (`pp_transport/copy_engine.py`) uses a shared receive buffer per rank and two GPU flags, `full` and `empty`. The sender waits for `empty >= N-1`, copies with the GPU copy engine into the receiver's buffer, then writes `full = N`. The receiver waits for `full >= N`, copies into its persistent tensors, then writes `empty = N`. The waits are GPU stream memory operations, so no SM and no CPU thread waits.

<figure class="dg">
<svg viewBox="0 0 500 360" role="img" aria-label="CopyEngineTransport for step N. The sender waits for empty at least N minus 1, copies into the receiver buffer with the copy engine, and writes full equals N. The receiver waits for full at least N, copies into its persistent tensors, and writes empty equals N, which lets the sender start step N plus 1."><title>CopyEngineTransport for step N. The sender waits for empty at least N minus 1, copies into the receiver buffer with the copy engine, and writes full equals N. The receiver waits for full at least N, copies into its persistent tensors, and writes empty equals N, which lets the sender start step N plus 1.</title><desc>Two counters in GPU memory hand the buffer back and forth: full says data is in, empty says the buffer is free again.</desc>
<defs><marker id="vl10ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl10cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="108" y="26" text-anchor="middle">sender, stage i</text>
<text class="s m" x="250" y="26" text-anchor="middle">GPU flags</text>
<text class="h" x="392" y="26" text-anchor="middle">receiver, stage i+1</text>
<rect class="bx" x="16" y="44" width="184" height="30" rx="5"/><text class="s" x="108" y="64" text-anchor="middle">wait empty ≥ N−1</text>
<path class="ln" d="M108,74 V100" marker-end="url(#vl10ca)"/>
<rect class="bxa" x="16" y="102" width="184" height="30" rx="5"/><text class="s" x="108" y="122" text-anchor="middle">CE copy → recv buffer</text>
<path class="ln" d="M108,132 V158" marker-end="url(#vl10ca)"/>
<rect class="bxa" x="16" y="160" width="184" height="30" rx="5"/><text class="s" x="108" y="180" text-anchor="middle">write full = N</text>
<path class="lo" d="M200,175 H210" marker-end="url(#vl10cb)"/>
<rect class="bxo" x="212" y="160" width="76" height="30" rx="5"/><text class="s" x="250" y="180" text-anchor="middle">full = N</text>
<path class="lo" d="M288,175 H386" marker-end="url(#vl10cb)"/>
<text class="s m" x="337" y="167" text-anchor="middle">wakes</text>
<rect class="bx" x="300" y="44" width="184" height="30" rx="5"/><text class="s" x="392" y="64" text-anchor="middle">wait full ≥ N</text>
<path class="ln dash" d="M392,74 V206" marker-end="url(#vl10ca)"/>
<rect class="bxa" x="300" y="208" width="184" height="30" rx="5"/><text class="s" x="392" y="228" text-anchor="middle">copy → persistent</text>
<path class="ln" d="M392,238 V264" marker-end="url(#vl10ca)"/>
<rect class="bxa" x="300" y="266" width="184" height="30" rx="5"/><text class="s" x="392" y="286" text-anchor="middle">write empty = N</text>
<path class="lo" d="M300,281 H290" marker-end="url(#vl10cb)"/>
<rect class="bxo" x="212" y="266" width="76" height="30" rx="5"/><text class="s" x="250" y="286" text-anchor="middle">empty = N</text>
<path class="lo" d="M212,281 H202" marker-end="url(#vl10cb)"/>
<rect class="bx" x="16" y="266" width="184" height="30" rx="5"/><text class="s" x="108" y="286" text-anchor="middle">N+1: wait empty ≥ N</text>
<path class="ln dash" d="M108,190 V264"/>
<text class="s m" x="116" y="232">other work</text>
<text class="s" x="16" y="326">all waits are GPU stream memory ops:</text>
<text class="s ok" x="16" y="346">no SM spins, no CPU thread waits</text>
</svg>
<figcaption>Two counters in GPU memory hand the buffer back and forth: full says data is in, empty says the buffer is free again.</figcaption>
</figure>

The last stage samples tokens. It sends per-step results back to earlier stages with `PPBroadcast` (`NcclBroadcast` over `_PP_BROADCAST`, or the copy-engine broadcast).

### 4. Data parallel (DP)

DP runs `data_parallel_size` full copies of the engine. Each copy has its own `EngineCore` process (`DPEngineCoreProc` in `v1/engine/core.py`), own scheduler and own KV cache. A copy can itself use TP and PP.

For a dense model, DP copies are almost independent. For an MoE model, the experts are shared over all DP ranks with EP (section 5). Then all DP ranks must run the MoE layers together, step by step. This is "DP attention + EP experts": attention runs per DP rank on its own requests; the MoE layer exchanges tokens over the EP group.

Three pieces keep the DP ranks in step:

**4.1 Front-end load balance.** `DPLBAsyncMPClient.get_core_engine_for_request()` (`v1/engine/core_client.py`) picks the engine with the lowest score. The score is `max(client_count * inflight, waiting + running)`, plus a penalty for waiting requests when KV usage is above 50%.

**4.2 `DPCoordinator` process** (`v1/engine/coordinator.py`). It:
- collects queue lengths from each engine and publishes them to the front-ends,
- tracks the "request wave" number. A wave ends when all engines become idle together,
- sends `START_DP_WAVE` to wake paused engines when one engine gets a new request.

**4.3 Lock-step loop.** `DPEngineCoreProc.run_busy_loop()`:
- If this rank has no work but other ranks do (`engines_running`), it runs `execute_dummy_batch()`. The dummy batch makes this rank join the MoE collectives. Without it the other ranks hang.
- `_has_global_unfinished_reqs()` runs `ParallelConfig.sync_dp_state()` (a small all-reduce on the DP group) on step 1 and then every `dp_sync_interval` steps (default 16). When no rank has work, the wave ends and rank 0 sends `wave_complete`.
- The engine-level DP group comes from `ParallelConfig.stateless_init_dp_group()`. It uses Gloo, because the engine process may not own a GPU.

**4.4 Per-step batch agreement.** `coordinate_batch_across_dp()` (`v1/worker/dp_utils.py`) runs inside the model runner before each forward. `_run_ar()` fills a `[4, dp_size]` int32 tensor (only this rank's column is non-zero) and all-reduces it on the DP group:

| Row | Content | Post-process |
| --- | --- | --- |
| 0 | unpadded token count | min, for the empty-micro-batch check |
| 1 | padded token count | max, if DP padding is on |
| 2 | 1 if this rank wants micro-batching (DBO) | all ranks must say 1 |
| 3 | CUDA graph mode (0 none, 1 piecewise, 2 full) | min over ranks |

If the synced CUDA graph mode is not `NONE`, or micro-batching is on, every rank pads to the largest token count. Then all ranks run the same graph shape, and the all-to-all buffers have equal sizes. With `disable_nccl_for_dp_synchronization`, the all-reduce runs on the CPU (Gloo) group to avoid a GPU sync.

<figure class="dg">
<svg viewBox="0 0 500 326" role="img" aria-label="Worked example of coordinate_batch_across_dp with 3 DP ranks. After the SUM all-reduce the 4 by 3 tensor holds every rank's column. Row 0 min is 3, row 1 max is 16, row 2 is all 1 so micro-batching is on, row 3 min is 1, piecewise. So every rank pads to 16 tokens."><title>Worked example of coordinate_batch_across_dp with 3 DP ranks. After the SUM all-reduce the 4 by 3 tensor holds every rank's column. Row 0 min is 3, row 1 max is 16, row 2 is all 1 so micro-batching is on, row 3 min is 1, piecewise. So every rank pads to 16 tokens.</title><desc>One tiny all-reduce per step lets all DP ranks agree on token count, micro-batching and graph mode before the forward.</desc>
<text class="s" x="16" y="24">each rank: [4, dp_size] zeros, fills its own column</text>
<text class="s ac" x="16" y="44">all-reduce SUM on DP group = gather of columns</text>
<rect class="bx" x="16" y="66" width="314" height="150"/>
<text class="s m" x="180" y="86" text-anchor="middle">rank 0</text>
<text class="s m" x="240" y="86" text-anchor="middle">rank 1</text>
<text class="s m" x="300" y="86" text-anchor="middle">rank 2</text>
<text class="s m" x="420" y="86" text-anchor="middle">result</text>
<line class="gr" x1="16" y1="96" x2="330" y2="96"/>
<text class="s" x="22" y="116">0 unpadded</text>
<text class="mono" x="180" y="116" text-anchor="middle">5</text>
<text class="mono" x="240" y="116" text-anchor="middle">12</text>
<text class="mono" x="300" y="116" text-anchor="middle">3</text>
<path class="ln" d="M334,111 H346"/>
<rect class="bxo" x="350" y="99" width="140" height="24" rx="4"/><text class="s" x="420" y="116" text-anchor="middle">min = 3</text>
<line class="gr" x1="16" y1="126" x2="330" y2="126"/>
<text class="s" x="22" y="146">1 padded</text>
<text class="mono" x="180" y="146" text-anchor="middle">8</text>
<text class="mono" x="240" y="146" text-anchor="middle">16</text>
<text class="mono" x="300" y="146" text-anchor="middle">8</text>
<path class="ln" d="M334,141 H346"/>
<rect class="bxo" x="350" y="129" width="140" height="24" rx="4"/><text class="s" x="420" y="146" text-anchor="middle">max = 16</text>
<line class="gr" x1="16" y1="156" x2="330" y2="156"/>
<text class="s" x="22" y="176">2 ubatch?</text>
<text class="mono" x="180" y="176" text-anchor="middle">1</text>
<text class="mono" x="240" y="176" text-anchor="middle">1</text>
<text class="mono" x="300" y="176" text-anchor="middle">1</text>
<path class="ln" d="M334,171 H346"/>
<rect class="bxo" x="350" y="159" width="140" height="24" rx="4"/><text class="s" x="420" y="176" text-anchor="middle">all 1 → on</text>
<line class="gr" x1="16" y1="186" x2="330" y2="186"/>
<text class="s" x="22" y="206">3 graph mode</text>
<text class="mono" x="180" y="206" text-anchor="middle">2</text>
<text class="mono" x="240" y="206" text-anchor="middle">2</text>
<text class="mono" x="300" y="206" text-anchor="middle">1</text>
<path class="ln" d="M334,201 H346"/>
<rect class="bxo" x="350" y="189" width="140" height="24" rx="4"/><text class="s" x="420" y="206" text-anchor="middle">min = 1</text>
<path class="gr" d="M150,66 V216 M210,66 V216 M270,66 V216"/>
<rect class="bxo" x="16" y="236" width="474" height="34" rx="5"/><text x="253" y="258" text-anchor="middle">pad: every rank runs 16 tokens, PIECEWISE</text>
<text class="s m" x="16" y="296">graph mode: 0 none, 1 piecewise, 2 full</text>
<text class="s m" x="16" y="314">graph or micro-batching on ⇒ pad to the max</text>
</svg>
<figcaption>One tiny all-reduce per step lets all DP ranks agree on token count, micro-batching and graph mode before the forward.</figcaption>
</figure>

### 5. Expert parallel (EP)

With `--enable-expert-parallel`, each MoE expert lives whole on one rank. `FusedMoEParallelConfig.make()` (`model_executor/layers/fused_moe/config.py`) first flattens TP across DP and PCP: `tp_size = tp * dp * pcp`. With EP on, it sets `ep_size = tp_size`, `ep_rank = tp_rank`, and `tp_size = 1` for the experts. Example from its docstring: TP=2, DP=2, EP on → 4 EP ranks, and each GPU owns 1/4 of the experts.

An MoE layer with EP does:

1. Router computes `topk_ids` and `topk_weights` for each token.
2. **Dispatch**: send each token's hidden state to the ranks that own its chosen experts.
3. Each rank runs its local experts.
4. **Combine**: send expert outputs back to the token's home rank, weighted by `topk_weights`, and sum.

`GroupCoordinator.dispatch()` / `combine()` forward to `all2all_manager`. The manager is chosen in `CudaCommunicator.__init__()` from `parallel_config.all2all_backend`:

| `all2all_backend` | Manager class | How |
| --- | --- | --- |
| `allgather_reducescatter` (also `naive`) | `AgRsAll2AllManager` | Dispatch = `all_gatherv` of tokens over the DP (or EP/PCP) group; every rank sees every token. Combine = `reduce_scatterv`. Simple; most traffic. |
| `deepep_high_throughput` | `DeepEPHTAll2AllManager` | DeepEP normal kernels (prefill-heavy). |
| `deepep_low_latency` | `DeepEPLLAll2AllManager` | DeepEP low-latency kernels (decode-heavy; batched format). |
| `deepep_v2` | `DeepEPV2All2AllManager` | DeepEP v2 `ElasticBuffer`. |
| `mori` (and deprecated `mori_*`) | `MoriEPv2All2AllManager` or `MoriAll2AllManager` | AMD MoRI EP. |
| `moonep` | `MoonEPAll2AllManager` | MoonEP, plans dynamic redundant experts. |
| `mooncake_ep` | `MooncakeEPAll2AllManager` (`mooncake_ep.py`) | Mooncake EP, elastic buffers. |
| `nixl_ep` | `NixlEPAll2AllManager` | NIXL EP kernels; can mask dead peers. |
| `flashinfer_nvlink_one_sided` / `flashinfer_nvlink_two_sided` | `FlashInferNVLinkOneSidedManager` / `FlashInferNVLinkTwoSidedManager` | FlashInfer NVLink kernels (MNNVL). |
| `passthrough` | `PassThroughAll2AllManager` | The MoE kernel does its own dispatch/combine. |

`auto` resolves in `_resolve_all2all_backend()` (`config/parallel.py`): `flashinfer_nvlink_one_sided` on supported Blackwell systems and dtypes, else `allgather_reducescatter`.

<figure class="dg">
<svg viewBox="0 0 500 340" role="img" aria-label="MoE with the all-gather and reduce-scatter manager on 2 ranks. Rank 0 owns tokens t0 and t1 and experts E0 and E1; rank 1 owns t2, t3 and E2, E3. all_gatherv gives every rank all four tokens. Each rank runs only its own experts on the tokens routed to them. reduce_scatterv sums the rows and sends each token back to its home rank."><title>MoE with the all-gather and reduce-scatter manager on 2 ranks. Rank 0 owns tokens t0 and t1 and experts E0 and E1; rank 1 owns t2, t3 and E2, E3. all_gatherv gives every rank all four tokens. Each rank runs only its own experts on the tokens routed to them. reduce_scatterv sums the rows and sends each token back to its home rank.</title><desc>With the all-gather / reduce-scatter manager, dispatch copies all tokens to all ranks, and combine sums each token's expert output back to its home rank.</desc>
<defs><marker id="vl10ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="130" y="26" text-anchor="middle">rank 0 (E0, E1)</text><text class="h" x="370" y="26" text-anchor="middle">rank 1 (E2, E3)</text>
<rect class="bx" x="36" y="40" width="44" height="32" rx="4"/><text class="mono s" x="58" y="61" text-anchor="middle">t0</text>
<rect class="bx" x="84" y="40" width="44" height="32" rx="4"/><text class="mono s" x="106" y="61" text-anchor="middle">t1</text>
<rect class="bx" x="372" y="40" width="44" height="32" rx="4"/><text class="mono s" x="394" y="61" text-anchor="middle">t2</text>
<rect class="bx" x="420" y="40" width="44" height="32" rx="4"/><text class="mono s" x="442" y="61" text-anchor="middle">t3</text>
<rect class="bx" x="36" y="110" width="44" height="32" rx="4"/><text class="mono s" x="58" y="131" text-anchor="middle">t0</text>
<rect class="bx" x="84" y="110" width="44" height="32" rx="4"/><text class="mono s" x="106" y="131" text-anchor="middle">t1</text>
<rect class="bx" x="132" y="110" width="44" height="32" rx="4"/><text class="mono s" x="154" y="131" text-anchor="middle">t2</text>
<rect class="bx" x="180" y="110" width="44" height="32" rx="4"/><text class="mono s" x="202" y="131" text-anchor="middle">t3</text>
<rect class="bx" x="276" y="110" width="44" height="32" rx="4"/><text class="mono s" x="298" y="131" text-anchor="middle">t0</text>
<rect class="bx" x="324" y="110" width="44" height="32" rx="4"/><text class="mono s" x="346" y="131" text-anchor="middle">t1</text>
<rect class="bx" x="372" y="110" width="44" height="32" rx="4"/><text class="mono s" x="394" y="131" text-anchor="middle">t2</text>
<rect class="bx" x="420" y="110" width="44" height="32" rx="4"/><text class="mono s" x="442" y="131" text-anchor="middle">t3</text>
<rect class="bx" x="36" y="180" width="44" height="32" rx="4"/><text class="mono s m" x="58" y="201" text-anchor="middle">0</text>
<rect class="bxa" x="84" y="180" width="44" height="32" rx="4"/><text class="mono s" x="106" y="201" text-anchor="middle">E0</text>
<rect class="bxa" x="132" y="180" width="44" height="32" rx="4"/><text class="mono s" x="154" y="201" text-anchor="middle">E1</text>
<rect class="bx" x="180" y="180" width="44" height="32" rx="4"/><text class="mono s m" x="202" y="201" text-anchor="middle">0</text>
<rect class="bxa" x="276" y="180" width="44" height="32" rx="4"/><text class="mono s" x="298" y="201" text-anchor="middle">E2</text>
<rect class="bx" x="324" y="180" width="44" height="32" rx="4"/><text class="mono s m" x="346" y="201" text-anchor="middle">0</text>
<rect class="bx" x="372" y="180" width="44" height="32" rx="4"/><text class="mono s m" x="394" y="201" text-anchor="middle">0</text>
<rect class="bxa" x="420" y="180" width="44" height="32" rx="4"/><text class="mono s" x="442" y="201" text-anchor="middle">E3</text>
<rect class="bxo" x="36" y="250" width="44" height="32" rx="4"/><text class="mono s" x="58" y="271" text-anchor="middle">y0</text>
<rect class="bxo" x="84" y="250" width="44" height="32" rx="4"/><text class="mono s" x="106" y="271" text-anchor="middle">y1</text>
<rect class="bxo" x="372" y="250" width="44" height="32" rx="4"/><text class="mono s" x="394" y="271" text-anchor="middle">y2</text>
<rect class="bxo" x="420" y="250" width="44" height="32" rx="4"/><text class="mono s" x="442" y="271" text-anchor="middle">y3</text>
<path class="ln" d="M130,74 V108" marker-end="url(#vl10ea)"/>
<path class="ln" d="M130,144 V178" marker-end="url(#vl10ea)"/>
<path class="ln" d="M130,214 V248" marker-end="url(#vl10ea)"/>
<path class="ln" d="M370,74 V108" marker-end="url(#vl10ea)"/>
<path class="ln" d="M370,144 V178" marker-end="url(#vl10ea)"/>
<path class="ln" d="M370,214 V248" marker-end="url(#vl10ea)"/>
<text class="s ac" x="250" y="96" text-anchor="middle">all_gatherv: dispatch</text>
<text class="s" x="250" y="166" text-anchor="middle">run local experts only</text>
<text class="s ac" x="250" y="236" text-anchor="middle">reduce_scatterv: combine</text>
<text class="s m" x="36" y="308">routing, top-1 here: t0→E2 t1→E0 t2→E1 t3→E3</text>
<text class="s wa" x="36" y="328">every rank sees every token: most traffic</text>
</svg>
<figcaption>With the all-gather / reduce-scatter manager, dispatch copies all tokens to all ranks, and combine sums each token's expert output back to its home rank.</figcaption>
</figure>

`ParallelConfig.use_all2all` is true when `data_parallel_size > 1`, or sequence-parallel MoE is used, or EP with PCP > 1. The `_EP` group is only built when the model is MoE.

**Dual Batch Overlap (DBO)** (`--enable-dbo`, `docs/design/dbo.md`). The batch is split into two micro-batches (`UBatchRunner` in `v1/worker/gpu/ubatch_utils.py`). Two CPU threads (`UBatchContext` in `v1/worker/ubatching.py`) take turns at `dbo_yield` points. While one micro-batch waits on dispatch/combine, the other computes. The `all-reduce-overlap` schedule does the same for TP all-reduces. DP ranks agree on DBO with row 2 of the DP all-reduce above.

### 6. Expert-parallel load balancing (EPLB)

Some experts get many more tokens than others. Then one EP rank is slow, and all ranks wait for it. EPLB (`distributed/eplb/`) fixes this with *redundant experts*.

Words (from `eplb_state.py`):
- **Logical expert**: an expert of the model (for example 256 in DeepSeek-R1).
- **Physical expert**: one copy of a logical expert on one GPU. With 32 redundant experts there are 256 + 32 = 288 physical experts. With 32 EP ranks, each GPU holds 9.

Flow:
1. The router maps each token's logical expert to one physical replica with `eplb_map_to_physical_and_record()` (`fused_moe/router/base_router.py`). The same Triton kernel adds 1 to `expert_load_view` for that physical expert.
2. `EplbState.step()` collects loads into a sliding window (`window_size`, default 1000). It runs after each model-runner step: the `step_eplb_after` decorator in `v1/worker/gpu/eplb_utils.py` calls `EPLBController.step()`, which calls `EplbState.step()`. Dummy batches pass `is_dummy=True`, so their loads do not count.
3. Every `step_interval` steps (default 3000), `EplbState.rearrange()` all-reduces the load over EP, runs a policy, and gets a new `physical_to_logical_map`.
   - `DefaultEplbPolicy` (`policy/default.py`): adapted from DeepSeek EPLB.
   - `Lpt2dEplbPolicy` (`policy/lpt_2d.py`): two objectives (decode load and prefill load), incremental moves.
4. `rebalance_execute.py` moves expert weights between ranks (`transfer_layer()`, `rearrange_expert_weights_inplace()`). `migration_scheduler.py` groups moves into rank-pair-disjoint batches to avoid link contention. The communicator is chosen by `create_eplb_communicator()`: torch NCCL, pynccl, Gloo staged, XCCL, NIXL READ, or symmetric memory.
5. With `use_async=True` (default), `async_worker.py` moves weights in a background thread, layer by layer.

`initial_placement.py` can load a fixed placement plan from an `.npz` file (`eplb_config.initial_placement`). With `rebalance=False`, EPLB keeps that static placement and never moves weights.

### 7. Context parallel (DCP and PCP), short

- **DCP** (decode context parallel, `--decode-context-parallel-size`): the KV cache of one request is split along tokens over DCP ranks. DCP reuses TP ranks, so `tp % dcp == 0` is checked in `config/parallel.py`. Each rank computes attention on its KV slice. The partial outputs are merged with their log-sum-exp values by `cp_lse_ag_out_rs()` / `cp_lse_ag_out_ar()` in `v1/attention/ops/dcp.py`.
- **PCP** (prefill context parallel, `--prefill-context-parallel-size`): splits prefill tokens over extra ranks. PCP is part of `world_size`. With PCP, DCP must be 1, PCP, or TP x PCP.

The attention section of this guide covers the kernels. Here, only the groups matter: `_DCP` and `_PCP` from section 1.1.

### 8. Disaggregated prefill (P/D)

Prefill is compute-heavy. Decode is memory-bound. Disaggregation runs them on different engines: a **prefill instance (P)** and a **decode instance (D)**. P computes the prompt KV cache. The KV cache is moved to D. D generates the output tokens.

#### 8.1 The KV connector API

`KVConnectorBase_V1` (`distributed/kv_transfer/kv_connector/v1/base.py`) has two roles (`KVConnectorRole.SCHEDULER` and `KVConnectorRole.WORKER`). `KVConnectorFactory.create_connector()` makes one scheduler-side instance in the engine core and one worker-side instance in each worker (`ensure_kv_transfer_initialized()`).

Scheduler-side hooks (called from `v1/core/sched/scheduler.py`):

| Hook | When | Returns / effect |
| --- | --- | --- |
| `on_new_request(request)` | Request added. | Bookkeeping. |
| `get_num_new_matched_tokens(request, num_computed_tokens)` | While the scheduler tries to admit a waiting request. | `(num_external_tokens, load_async)`. `None` means "ask me again later". |
| `update_state_after_alloc(request, blocks, num_external_tokens)` | After `KVCacheManager` allocates GPU blocks. | Connector records which local blocks to fill. |
| `build_connector_meta(scheduler_output)` | End of `schedule()`. | A `KVConnectorMetadata` object; it travels to the workers inside `SchedulerOutput.kv_connector_metadata`. |
| `update_connector_output(kv_connector_output)` | After the step's output returns. | Updates state from the workers. |
| `request_finished(request, block_ids)` | Once, before blocks are freed. | `(delay_free, kv_transfer_params)`. `delay_free=True` keeps the blocks until the worker reports `finished_sending`. The params go back to the client. |
| `take_events()` | Each step. | KV cache events. |

If `load_async` is true, the scheduler sets `request.status = RequestStatus.WAITING_FOR_REMOTE_KVS` and skips the request until the load ends.

Worker-side hooks (called from `ActiveKVConnector` in `v1/worker/gpu/kv_connector.py` and from attention layers):

| Hook | When |
| --- | --- |
| `register_kv_caches(kv_caches)` | Once, after the KV cache tensors exist. NIXL registers the memory for RDMA here. |
| `bind_connector_metadata(meta)` | `pre_forward()`, each step. |
| `start_load_kv(forward_context, **kwargs)` | Before forward for sync loads; after forward for async loads. |
| `wait_for_layer_load(layer_name)` | Inside each attention layer (`@maybe_transfer_kv_layer` in `model_executor/layers/attention/kv_transfer_utils.py`), before it reads KV. |
| `save_kv_layer(layer_name, kv_cache, attn_metadata)` | Inside each attention layer, after it writes KV. Layer-wise connectors start sending here. |
| `wait_for_save()` | `post_forward()`. |
| `get_transfer_results(finished_req_ids)` | `post_forward()`. Returns finished sends, finished receives, failures. |
| `build_connector_worker_meta()` | `post_forward()`. Extra data for the scheduler side. |

<figure class="dg">
<svg viewBox="0 0 500 486" role="img" aria-label="Worker-side KV connector hooks in one step. pre_forward binds metadata and starts sync loads. In the forward, each attention layer waits for its layer load, runs attention and calls save_kv_layer. After the forward, async loads start, then wait_for_save and get_transfer_results build the KVConnectorOutput. A background transfer lane moves the bytes."><title>Worker-side KV connector hooks in one step. pre_forward binds metadata and starts sync loads. In the forward, each attention layer waits for its layer load, runs attention and calls save_kv_layer. After the forward, async loads start, then wait_for_save and get_transfer_results build the KVConnectorOutput. A background transfer lane moves the bytes.</title><desc>The connector hooks wrap the forward pass; inside it, each attention layer waits for its own KV layer and hands its new KV to the sender.</desc>
<defs><marker id="vl10fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl10fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="130" y="40" width="210" height="30" rx="5"/><text class="mono s" x="235" y="60" text-anchor="middle">bind_connector_metadata()</text>
<path class="ln" d="M235,70 V82" marker-end="url(#vl10fa)"/>
<rect class="bxa" x="130" y="84" width="210" height="30" rx="5"/><text class="mono s" x="235" y="104" text-anchor="middle">start_load_kv()  sync</text>
<path class="ln" d="M235,114 V138" marker-end="url(#vl10fa)"/>
<rect class="bxa" x="130" y="140" width="210" height="30" rx="5"/><text class="mono s" x="235" y="160" text-anchor="middle">wait_for_layer_load(L)</text>
<path class="ln" d="M235,170 V182" marker-end="url(#vl10fa)"/>
<rect class="bx" x="130" y="184" width="210" height="30" rx="5"/><text class="mono s" x="235" y="204" text-anchor="middle">attention(L)</text>
<path class="ln" d="M235,214 V226" marker-end="url(#vl10fa)"/>
<rect class="bxa" x="130" y="228" width="210" height="30" rx="5"/><text class="mono s" x="235" y="248" text-anchor="middle">save_kv_layer(L)</text>
<path class="ln" d="M235,258 V282" marker-end="url(#vl10fa)"/>
<rect class="bxa" x="130" y="284" width="210" height="30" rx="5"/><text class="mono s" x="235" y="304" text-anchor="middle">start_load_kv()  async</text>
<path class="ln" d="M235,314 V326" marker-end="url(#vl10fa)"/>
<rect class="bx" x="130" y="328" width="210" height="30" rx="5"/><text class="mono s" x="235" y="348" text-anchor="middle">wait_for_save()</text>
<path class="ln" d="M235,358 V370" marker-end="url(#vl10fa)"/>
<rect class="bx" x="130" y="372" width="210" height="30" rx="5"/><text class="mono s" x="235" y="392" text-anchor="middle">get_transfer_results()</text>
<path class="ln" d="M235,402 V414" marker-end="url(#vl10fa)"/>
<rect class="bxo" x="130" y="416" width="210" height="30" rx="5"/><text class="mono s" x="235" y="436" text-anchor="middle">KVConnectorOutput</text>
<path class="ln dash" d="M130,243 H118 V155 H128" marker-end="url(#vl10fa)"/>
<text class="s m" x="16" y="80">pre_forward</text>
<text class="s m" x="16" y="176">forward:</text><text class="s m" x="16" y="194">each attn</text><text class="s m" x="16" y="212">layer</text>
<text class="s m" x="16" y="366">post_forward</text>
<rect class="bx dash" x="362" y="84" width="128" height="334" rx="6"/>
<text class="s m" x="426" y="106" text-anchor="middle">transfer</text><text class="s m" x="426" y="122" text-anchor="middle">in background</text>
<path class="la" d="M340,99 H360" marker-end="url(#vl10fb)"/>
<path class="la" d="M362,155 H342" marker-end="url(#vl10fb)"/><text class="s" x="370" y="159">layer L ready</text>
<path class="la" d="M340,243 H360" marker-end="url(#vl10fb)"/><text class="s" x="370" y="247">send layer L</text>
<path class="la" d="M340,299 H360" marker-end="url(#vl10fb)"/><text class="s" x="370" y="303">async loads</text>
<path class="la" d="M362,387 H342" marker-end="url(#vl10fb)"/><text class="s" x="370" y="391">done lists</text>
<path class="ln" d="M235,446 V458" marker-end="url(#vl10fa)"/>
<text class="s ac" x="235" y="476" text-anchor="middle">KVOutputAggregator joins all workers</text>
</svg>
<figcaption>The connector hooks wrap the forward pass; inside it, each attention layer waits for its own KV layer and hands its new KV to the sender.</figcaption>
</figure>

`post_forward()` wraps the results in a `KVConnectorOutput`. Each worker returns one. `KVOutputAggregator.aggregate()` (`kv_connector/utils.py`) combines them. A request counts as finished sending or receiving only when all `world_size` workers (or `get_finished_count()`) report it. Then `Scheduler._update_from_kv_xfer_finished()`:
- `finished_recving`: moves the request to `finished_recving_kv_req_ids`; next `schedule()` makes it runnable again.
- `finished_sending`: frees the request's blocks (`_free_blocks()`).

#### 8.2 The NIXL pull flow, end to end

`NixlConnector` is an alias for `NixlPullConnector` (`nixl/connector.py`). NIXL is NVIDIA's transfer library (RDMA, NVLink, UCX). A proxy (example: `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`) sends each request first to P, then to D.

```mermaid
sequenceDiagram
    accTitle: 8.2 The NIXL pull flow, end to end
    accDescr: Sequence: completion request; same prompt, max_tokens=1, do_remote_decode=True; SchedulerOutput (normal prefill); forward pass writes KV into P GPU blocks; request_finished() ...
    participant C as Client
    participant X as Proxy
    participant PS as P Scheduler
    participant PW as P Worker
    participant DS as D Scheduler
    participant DW as D Worker
    C->>X: completion request
    X->>PS: same prompt, max_tokens=1, do_remote_decode=True
    PS->>PW: SchedulerOutput (normal prefill)
    PW->>PW: forward pass writes KV into P GPU blocks
    PS->>PS: request_finished() returns delay_free=True and kv_transfer_params
    Note over PS: blocks stay pinned under a lease (default 30 s)
    PS-->>X: 1 token + kv_transfer_params (remote_block_ids, remote_engine_id, host, port)
    X->>DS: original request + kv_transfer_params (do_remote_prefill=True)
    DS->>DS: get_num_new_matched_tokens() returns (prompt tokens, async=True)
    DS->>DS: allocate blocks, update_state_after_alloc(), status WAITING_FOR_REMOTE_KVS
    DS->>DW: build_connector_meta() with reqs_to_recv
    DW->>PW: handshake on side channel (once per remote engine), get NixlAgentMetadata
    DW->>PW: NIXL READ of remote blocks into local blocks
    DW->>PW: notification remote_request_id:consumers
    PW->>PS: get_transfer_results() finished_sending
    PS->>PS: free P blocks
    DW->>DS: get_transfer_results() finished_recving
    DS->>DW: schedule request, decode continues
    DW-->>C: output tokens through D and proxy
```

Step details from the code (`nixl/pull_scheduler.py`, `nixl/pull_worker.py`, `nixl/base_worker.py`):

1. **P side, admit.** The request has `do_remote_decode=True`. The proxy set `max_tokens=1`. `NixlBaseScheduler._truncate_request_for_prefill()` can drop a few trailing prompt tokens (for Mamba or multi-token prediction); then it also sets `max_tokens = 1`.
2. **P side, finish.** `NixlPullScheduler.request_finished()` sees `is_p_node`. If the request stopped normally and has blocks, it sets `delay_free_blocks = True`. It stores an expiry time in `_reqs_need_send` (lease `kv_lease_duration`, default 30 s). It returns `kv_transfer_params`: `do_remote_prefill=True`, `remote_block_ids`, `remote_engine_id`, `remote_request_id`, `remote_host`, `remote_port`, `tp_size`, `dcp_size`, `pp_size`, `remote_num_tokens`, lease data.
3. **D side, admit.** `get_num_new_matched_tokens()` sees `do_remote_prefill`. It returns `(prompt tokens − local hits, True)`. The `True` means "load async".
4. **D side, allocate.** `update_state_after_alloc()` puts `(request, local_block_ids, ...)` in `_reqs_need_recv`, and sets `do_remote_prefill = False` so only one transfer happens.
5. **D side, metadata.** `build_connector_meta()` makes `NixlConnectorMetadata.reqs_to_recv` (a dict of `ReqMeta` with `RemoteMeta`).
6. **D worker, read.** `start_load_kv()` sends lease heartbeats first. Then `_read_blocks_for_req()` makes sure a handshake exists (`_nixl_handshake()` / `_background_nixl_handshake()`, over the side channel at `VLLM_NIXL_SIDE_CHANNEL_HOST:PORT`). The handshake returns `NixlAgentMetadata` (base addresses, block lengths, layout, block size). Then `_read_blocks()` posts `nixl_wrapper.make_prepped_xfer("READ", ...)` and `nixl_wrapper.transfer(handle)`. It is non-blocking. If P and D have different TP sizes, `_tp_byte_ranges()` maps byte ranges between ranks.
7. **Completion.** When the READ finishes, D sends a notification `"{remote_request_id}:{expected_consumers}"`. P counts notifications. When all consumers report, P reports `finished_sending` and frees blocks. D reports `finished_recving`.
8. **Lease.** While a request waits on D, D sends heartbeats. Each extends the lease by `kv_lease_duration * 2 // 3` (`kv_lease_extension()` in `nixl/utils.py`). If D dies, P frees the blocks when the lease ends (`_reap_expired_send_leases()`).

`NixlPushConnector` reverses the direction: D sends its block registration to P, and P writes with `NIXL WRITE` (see `docs/design/nixl_kv_push_connector.md`). Mooncake has the same pair: `MooncakeConnector` (push) and `MooncakePullConnector` (pull).

#### 8.3 Connector types

Registered in `kv_connector/factory.py`:

| Name | File | Kind |
| --- | --- | --- |
| `NixlConnector` / `NixlPullConnector` | `v1/nixl/` | P/D, D reads from P with NIXL READ. |
| `NixlPushConnector` | `v1/nixl/` | P/D, P writes into D with NIXL WRITE. |
| `MooncakeConnector` | `v1/mooncake/mooncake_connector.py` | P/D push with Mooncake transfer engine. |
| `MooncakePullConnector` | `v1/mooncake/mooncake_pull_connector.py` | P/D pull with Mooncake. |
| `MooncakeStoreConnector` | `v1/mooncake_store/` | Shared KV pool (Mooncake distributed store); P and D read and write it independently. |
| `MoRIIOConnector` | `v1/moriio/` | P/D with AMD MoRI-IO. |
| `LMCacheConnectorV1` | `lmcache_connector.py` | LMCache (CPU, disk, remote cache; also P/D). |
| `LMCacheMPConnector` | `lmcache_mp_connector.py` | LMCache multi-process server mode. Default for `--kv-offloading-backend lmcache`. |
| `OffloadingConnector` | `offloading_connector.py`, `v1/offloading/` | Native offload to CPU / tiers (`v1/kv_offload`). |
| `SimpleCPUOffloadConnector` | `simple_cpu_offload_connector.py` | Minimal CPU (or disk) offload with a CPU `BlockPool` LRU. |
| `FlexKVConnectorV1` | `flexkv_connector.py` | FlexKV multi-level store (CPU, SSD, remote). |
| `HF3FSKVConnector` | `v1/hf3fs/` | KV in the 3FS file system. |
| `UMBPStoreConnector` | `v1/umbp/` | UMBP shared store. |
| `HiSparseConnector` | `v1/hisparse/connector.py` | Host-backed sparse KV (section 10). |
| `MultiConnector` | `multi_connector.py` | Wraps several connectors. Load from the first that has tokens; save to all. |
| `ExampleConnector` | `example_connector.py` | Shared-storage demo: each layer's KV saved to `safetensors` files under `shared_storage_path` (default `/tmp`). |
| `ExampleHiddenStatesConnector` | `example_hidden_states_connector.py` | Debug: writes hidden states to disk for `extract_hidden_states`. |
| `DecodeBenchConnector` / `PrefillBenchConnector` | `decode_bench_connector.py`, `prefill_bench_connector.py` | Benchmarks: fill KV with dummy values to emulate P/D. |

There is no connector named `P2pNcclConnector` or `SharedStorageConnector` at this commit. The shared-storage role is `ExampleConnector`. A peer-to-peer CPU tier exists inside the offload tiering code (`v1/kv_offload/tiering/p2p/`).

`kv_role` is `kv_producer`, `kv_consumer` or `kv_both` (`config/kv_transfer.py`). The scheduler uses it, for example `is_kv_consumer` changes how it orders loads.

### 9. KV offload to CPU (and further)

KV offload keeps evicted or finished KV blocks in a larger, slower memory. A later request with the same prefix loads them back. It uses the same connector API as P/D.

**Enable.** `--kv-offloading-size <GiB>` (`CacheConfig.kv_offloading_size`). `VllmConfig._post_init_kv_transfer_config()` then sets:
- backend `native` → `kv_connector = "OffloadingConnector"` (or `"SimpleCPUOffloadConnector"` when `VLLM_USE_SIMPLE_KV_OFFLOAD=1`), with `cpu_bytes_to_use = size * 2**30`;
- backend `lmcache` → `kv_connector = "LMCacheMPConnector"`;
- in all cases `kv_role = "kv_both"`.

The size is the total over all TP ranks.

#### 9.1 Native offload layers (`v1/kv_offload/`)

```mermaid
flowchart TD
    accTitle: 9.1 Native offload layers (v1/kvoffload/)
    accDescr: Flowchart: Scheduler and KVCacheManager; OffloadingConnectorScheduler; OffloadingSpec (CPUOffloadingSpec, TieringOffloadingSpec, FSOffloadingSpec); OffloadingManager: lookup, ...
    S["Scheduler and KVCacheManager"] --> OCS["OffloadingConnectorScheduler"]
    OCS --> SPEC["OffloadingSpec (CPUOffloadingSpec, TieringOffloadingSpec, FSOffloadingSpec)"]
    SPEC --> MGR["OffloadingManager: lookup, commit_hits, prepare_load, prepare_store"]
    MGR --> CPUM["CPUOffloadingManager: chunk pool, refcounts"]
    CPUM --> POL["CachePolicy: lru or arc"]
    MGR --> TIER["TieringOffloadingManager: secondary tiers fs, obj, p2p, kvcr"]
    OCS -->|"OffloadingConnectorMetadata"| OCW["OffloadingConnectorWorker"]
    OCW --> WRK["OffloadingWorker: submit_store, submit_load"]
    WRK --> CPUW["CPUOffloadingWorker: GPU to pinned CPU copies"]
    CPUW --> GPU["GPU KV cache blocks"]
```

- `OffloadingSpecFactory` (`factory.py`) registers `CPUOffloadingSpec`, `TieringOffloadingSpec` and `FSOffloadingSpec`. A spec makes one manager (scheduler side) and one worker (worker side).
- `OffloadingManager` (`base.py`) is a key index. It never touches bytes. Main calls: `lookup(key)` → `HIT`, `MISS`, `HIT_PENDING` or `RETRY`; `commit_hits(keys)`; `prepare_load(keys)` → `LoadStoreSpec`; `prepare_store(keys, trigger=...)`; `on_step_end()`.
- `CPUOffloadingManager` (`cpu/manager.py`) owns the CPU chunk pool and refcounts. Eviction goes to a `CachePolicy`: `LRUCachePolicy` (`lru`, default) or `ARCCachePolicy` (`arc`), chosen by the `eviction_policy` extra config.
- `OffloadingWorker` (`base.py`) moves bytes for one medium: `submit_store(job_id, device_ptrs, dst_spec)`, `submit_load(...)`, `get_finished()`. `CPUOffloadingWorker` (`cpu/worker.py`) plans copies (`CopyPlanner`) and runs them with a copy engine (`cpu/engines/torch.py`: torch streams; platform copy functions in `cpu/platforms/`).
- Store triggers (`StoreTrigger` in `base.py`): `ON_COMPUTE` (store complete chunks as they are computed), `ON_HANDOFF` (a state block is about to be reused), `ON_PREEMPTION` (the request is preempted). Code is in `offloading/store_triggers/`.

One request (from `v1/kv_offload/ARCHITECTURE.md`, checked against the code):
1. `get_num_new_matched_tokens()` → `OffloadingConnectorScheduler` looks up chunk keys (based on block hashes) and returns a hit length.
2. `update_state_after_alloc()` → `manager.prepare_load()`; the destination GPU block ids go into a load spec.
3. `build_connector_meta()` packs load and store jobs.
4. Worker: `start_load_kv()` submits loads. Stores are queued by `prepare_store_kv()` and submitted by `start_kv_transfers()` at the start of the next step, so they read finished KV.
5. Completions come back in the worker metadata and `update_connector_output()` → `manager.on_step_end()`.

`fs/` (`FSOffloadingSpec`) writes GPU memory straight to files (GDS on CUDA, hipFile on ROCm), with no CPU staging. `tiering/` adds secondary tiers below the CPU tier; data goes GPU ↔ CPU ↔ tier.

#### 9.2 `SimpleCPUOffloadConnector` (`v1/simple_kv_offload/`)

A smaller design. `SimpleCPUOffloadScheduler` (`manager.py`) builds a CPU `KVCacheConfig` from the GPU one (`_derive_cpu_config()`) and a second `KVCacheCoordinator` with its own `BlockPool` for CPU blocks. So the CPU tier reuses vLLM's normal prefix-cache logic.

- `get_num_new_matched_tokens()` calls `cpu_coordinator.find_longest_cache_hit()` on the request's remaining block hashes. It pins the hit blocks with `cpu_block_pool.touch()` and returns `(hit_length, True)`. It always leaves the last token to compute.
- Stores can be *eager* (store blocks as they finish) or *lazy* (`lazy_offload`: store only when the GPU pool is near full; target free blocks from `_estimate_lazy_target_blocks()`).
- `SimpleCPUOffloadWorker` copies with `DmaCopyBackend` (`copy_backend.py`: `cuMemcpyBatchAsync` in a background thread) or `DiskBackend` (`disk_backend.py`: pinned staging buffers, separate store and load threads).
- Store completion counts must arrive from all `world_size` workers before a store is final (`_expected_worker_count`).

### 10. HiSparse (short)

HiSparse (`v1/hisparse/`, `docs/design/hisparse.md`, status experimental) is for sparse-attention models (for example DSA models). The full KV lives in a host (CPU) pool. The GPU keeps a hot subset. `HiSparseCoordinator` (scheduler side) owns host blocks and residency. `HiSparseConnector` (a KV connector) carries transfer commands (`HiSparseTransferCommand`, `HiSparsePageTransfer`) to the worker. `HiSparseRuntime` keeps host and hot views and GPU replacement state. `hisparse_config.auto_total_host_mem_gib` makes vLLM build a `MultiConnector` with `HiSparseConnector` plus an `OffloadingConnector` for the indexer cache (`VllmConfig._build_hisparse_kv_transfer_config()`).

### 11. Other helpers (short)

- **Elastic EP** (`elastic_ep/`, `--enable-elastic-ep`). `AsyncLLM.scale_elastic_ep()` sends `reinitialize_distributed` to engines. `ElasticEPScalingState` runs scale-up or scale-down states. `ElasticEPScalingExecutor` builds standby groups (`StatelessGroupCoordinator`), moves non-expert weights to new ranks, re-maps experts, and switches groups. DP and EP groups are stateless here, so they can be rebuilt without restarting torch distributed.
- **EC transfer** (`ec_transfer/`). The same two-role idea as KV connectors, for multimodal encoder outputs. Hooks: `check_caches_exist()`, `update_state_after_alloc()`, `request_finished()`, `start_load_ec()`, `wait_for_save()`, `get_finished()`. Registered: `ECExampleConnector`, `ECCPUConnector`, `ECTieringConnector`, `ECMooncakeConnector`. This enables encoder/prefill/decode (E/P/D) split.
- **Weight transfer** (`weight_transfer/`). `WeightTransferEngine` receives new weights from a trainer while serving (RL loops). Engines are registered in `WeightTransferEngineFactory`.
- **KV events** (`kv_events.py`). The scheduler emits `BlockStored` / `BlockRemoved` / `AllBlocksCleared`. `ZmqEventPublisher` publishes `KVEventBatch` on ZMQ, with a replay buffer, one publisher per DP rank. A router can use these events for cache-aware routing. `KVEventAggregator` keeps only events that all workers emitted.
- **Shared-memory broadcast** (`device_communicators/shm_broadcast.py`). `MessageQueue` is a shared-memory ring buffer (one writer, many readers; ZMQ for remote readers). The multiprocess executor uses it to broadcast `SchedulerOutput` to all workers (`rpc_broadcast_mq` in `v1/executor/multiproc_executor.py`).

### Device communicators

| File | Class | Role |
| --- | --- | --- |
| `base_device_communicator.py` | `DeviceCommunicatorBase`, `All2AllManagerBase`, `FTOnlyCommunicator` | Default implementations over torch.distributed; all-to-all manager base. |
| `cuda_communicator.py` | `CudaCommunicator` | Picks all-reduce and all2all backends (order in section 2). |
| `pynccl.py`, `pynccl_wrapper.py` | `PyNcclCommunicator` | NCCL called through ctypes; works inside CUDA graphs. |
| `pynccl_allocator.py` | `nccl_symm_mem_context` | NCCL symmetric-memory buffers and registration. |
| `custom_all_reduce.py` | `CustomAllreduce` | One-node IPC all-reduce (2, 4, 6, 8, 16 GPUs); also custom all-gather and reduce-scatter. |
| `symm_mem.py`, `all_reduce_utils.py` | `SymmMemCommunicator` | torch symmetric-memory all-reduce (multimem on Hopper/Blackwell); size limits per device and world size. |
| `quick_all_reduce.py` | `QuickAllReduce` | ROCm quantized all-reduce. |
| `aiter_custom_all_reduce.py` | `AiterCustomAllreduce` | ROCm AITER all-reduce (also fused with RMSNorm). |
| `flashinfer_all_reduce.py`, `flashinfer_pcie_ipc_all_reduce.py` | `FlashInferAllReduce`, `FlashInferPcieIpcAllReduce` | FlashInfer all-reduce (NVLink/MNNVL; PCIe IPC). |
| `all2all.py`, `mooncake_ep.py` | `AgRsAll2AllManager`, `DeepEP*`, `Mori*`, `NixlEPAll2AllManager`, `FlashInferNVLink*`, `MoonEPAll2AllManager`, `MooncakeEPAll2AllManager` | MoE dispatch and combine. |
| `nvlink_fabric.py`, `mnnvl_compat.py` | `SymmetricMemoryTopology`, `CustomCommunicator` | Detect cross-node NVLink fabric; adapter for FlashInfer MNNVL. |
| `cuda_wrapper.py` | `CudaRTLibrary` | ctypes wrapper of cudart (IPC handles). |
| `cpu_communicator.py`, `shm_cpu_all_reduce.py` | `CpuCommunicator`, `ShmCpuAllReduce` | CPU backend; shared-memory all-reduce for small CPU tensors. |
| `xpu_communicator.py` | `XpuCommunicator` | Intel XPU backend. |
| `shm_broadcast.py`, `shm_object_storage.py`, `shm_tensor_arena.py` | `MessageQueue`, `SingleWriterShmObjectStorage`, `ShmTensorArena` | Shared-memory messaging, object store, zero-copy tensor arena. |

## Key data structures

**`ParallelConfig`** (`config/parallel.py`), main fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `tensor_parallel_size` | 1 | TP size. |
| `pipeline_parallel_size` | 1 | PP size. |
| `data_parallel_size` | 1 | Number of engine copies. |
| `data_parallel_size_local`, `data_parallel_rank`, `data_parallel_master_ip`, `data_parallel_rpc_port`, `data_parallel_master_port` | — | Placement and ports for DP. |
| `data_parallel_backend` | `"mp"` | How DP engines launch (`mp` or Ray). |
| `data_parallel_external_lb`, `data_parallel_hybrid_lb` | False | Load balance outside vLLM, or per node. |
| `dp_sync_interval` | 16 | Steps between DP "unfinished work" all-reduces. |
| `enable_expert_parallel` | False | Experts split by EP instead of TP. |
| `all2all_backend` | `"auto"` | MoE all-to-all backend. |
| `expert_placement_strategy` | `"linear"` | `linear` or `round_robin`. |
| `enable_eplb`, `eplb_config` | False, `EPLBConfig()` | Load balancer. |
| `decode_context_parallel_size`, `prefill_context_parallel_size` | 1 | DCP / PCP. |
| `disable_custom_all_reduce` | False | Turn off `CustomAllreduce`. |
| `enable_dbo`, `dbo_decode_token_threshold`, `dbo_prefill_token_threshold`, `dbo_schedule` | False, 32, 512, None | Dual Batch Overlap. |
| `disable_nccl_for_dp_synchronization` | None | DP padding sync on CPU. |
| `enable_elastic_ep` | False | Elastic EP. |
| `nnodes`, `node_rank`, `master_addr`, `master_port` | 1, 0, 127.0.0.1, 29501 | Multi-node without Ray. |
| `world_size` | computed | `pp * tp * pcp`. |

**`EPLBConfig`**: `window_size` (1000), `step_interval` (3000), `num_redundant_experts`, `use_async` (True), `policy`, `communicator`, `initial_placement`, `rebalance` (True), `log_balancedness`.

**`GroupCoordinator`**: `rank`, `ranks`, `world_size`, `rank_in_group`, `local_rank`, `cpu_group`, `device_group`, `device_communicator`, `mq_broadcaster`, `unique_name`.

**`IntermediateTensors`** (`vllm/sequence.py`): `tensors: dict[str, torch.Tensor]`, the data passed between PP stages.

**`KVConnectorOutput`** (`v1/outputs.py`): `finished_sending`, `finished_recving`, `kv_connector_stats`, `kv_cache_events`, `kv_connector_worker_meta`, `invalid_block_ids`, `failed_recving`, `expected_finished_count`, `kv_checksums`.

**`KVTransferConfig`** (`config/kv_transfer.py`): `kv_connector`, `engine_id`, `kv_buffer_device`, `kv_role`, `kv_port`, `kv_connector_extra_config`, `kv_connector_module_path`, `kv_load_failure_policy` (`"fail"` or `"recompute"`), `enable_kv_checksum`.

**NIXL metadata** (`nixl/metadata.py`):

| Class | Main fields |
| --- | --- |
| `NixlConnectorMetadata` | `reqs_to_recv`, `reqs_to_save`, `reqs_to_send` (expiry times), `scheduler_clock`, `reqs_in_batch`, `reqs_not_processed`, `heartbeat_by_engine`, push-mode fields. |
| `ReqMeta` | `local_block_ids`, `local_physical_block_ids`, `tp_size`, `dcp_size`, `local_num_computed_blocks`, `remote`. |
| `RemoteMeta` | `block_ids`, `host`, `port`, `engine_id`, `request_id`, `blocks_expiry_time`, `num_tokens`, `registration_generation`. |
| `NixlAgentMetadata` | `engine_id`, `agent_metadata`, `kv_caches_base_addr`, `device_id`, `num_blocks`, `block_lens`, `block_strides`, `kv_cache_layout`, `block_size`, `attn_backend_name`, `physical_blocks_per_group`. |

**`EplbModelState`** (`eplb/eplb_state.py`): `physical_to_logical_map`, `logical_to_physical_map`, `logical_replica_count`, `expert_load_pass`, `expert_load_window`, `expert_buffer`, `communicator`.

## Pseudocode

**Building groups (simplified from `initialize_model_parallel()`).**

```python
# Simplified. Order: ExternalDP x DP x PP x PCP x TP (TP fastest).
def build_groups(world_size, dp, pp, pcp, tp, is_moe):
    r = torch.arange(world_size).reshape(-1, dp, pp, pcp, tp)
    rows = lambda t, n: [g.tolist() for g in t.reshape(-1, n).unbind(0)]
    groups = {
        "tp":  rows(r, tp),
        "pcp": rows(r.transpose(3, 4), pcp),
        "pp":  rows(r.transpose(2, 4), pp),
        "dp":  rows(r.transpose(1, 4), dp),
    }
    if is_moe:
        groups["ep"] = rows(r.transpose(1, 2), dp * pcp * tp)
    return groups

# tp=2, pp=2 -> tp: [[0,1],[2,3]]  pp: [[0,2],[1,3]]
```

**TP MLP (simplified from `ColumnParallelLinear` / `RowParallelLinear`).**

```python
# Simplified. Each rank holds W_up[:, shard] and W_down[shard, :].
def tp_mlp(x, W_up_shard, W_down_shard, tp_rank, bias_down):
    h = x @ W_up_shard                 # column parallel: no communication
    h = torch.nn.functional.silu(h)    # local
    y_part = h @ W_down_shard          # row parallel: partial sum
    if tp_rank == 0:
        y_part = y_part + bias_down    # add bias once
    return get_tp_group().all_reduce(y_part)   # sum over TP ranks
```

**PP step (simplified from `Worker.execute_model()`).**

```python
# Simplified.
def pp_step(scheduler_output):
    transport.wait_sends()
    inter = None
    if not pp_group.is_first_rank:
        inter = transport.recv(pp_group)              # hidden_states, residual
    out = model_runner.execute_model(scheduler_output, inter)
    if pp_group.is_last_rank:
        return out                                    # sampled tokens
    transport.send(out.tensors, pp_group)             # to next stage
    return None
```

**DP batch agreement (simplified from `dp_utils._run_ar()` and `_synchronize_dp_ranks()`).**

```python
# Simplified.
def coordinate(n_unpadded, n_padded, want_ubatch, graph_mode, dp_rank, dp_size):
    t = torch.zeros(4, dp_size, dtype=torch.int32)
    t[0, dp_rank] = n_unpadded
    t[1, dp_rank] = n_padded
    t[2, dp_rank] = int(want_ubatch)
    t[3, dp_rank] = graph_mode
    dist.all_reduce(t, group=dp_group)                # SUM = gather of columns
    graph_mode = int(t[3].min())
    ubatch = bool((t[2] == 1).all())                  # plus empty-ubatch check
    pad = graph_mode != 0 or ubatch
    tokens = [int(t[1].max())] * dp_size if pad else t[1].tolist()
    return ubatch, tokens, graph_mode
```

**EP with all-gather / reduce-scatter (simplified from `AgRsAll2AllManager`).**

```python
# Simplified. Every rank sees every token, computes only its local experts.
def moe_ep_agrs(x, topk_ids, topk_w, sizes, local_experts):
    X, ids, w = dp_group.all_gatherv([x, topk_ids, topk_w], dim=0, sizes=sizes)
    y = torch.zeros_like(X)
    for e in local_experts:
        tok, k = (ids == e).nonzero(as_tuple=True)
        y[tok] += w[tok, k, None] * expert[e](X[tok])
    return dp_group.reduce_scatterv(y, dim=0, sizes=sizes)   # sum and split back
```

**KV connector in one scheduler step (simplified from `Scheduler` + `NixlPullScheduler`).**

```python
# Simplified.
def admit(req):
    n_ext, is_async = connector.get_num_new_matched_tokens(req, req.num_computed_tokens)
    blocks = kv_cache_manager.allocate_slots(req, n_ext)
    connector.update_state_after_alloc(req, blocks, n_ext)
    if is_async:
        req.status = WAITING_FOR_REMOTE_KVS        # skip until finished_recving

def end_of_schedule(sched_out):
    sched_out.kv_connector_metadata = connector.build_connector_meta(sched_out)

def on_finish(req):
    delay_free, params = connector.request_finished(req, req.block_ids)
    if not delay_free:
        free_blocks(req)                            # else wait for finished_sending
    return params                                   # P: remote_block_ids, host, port
```

**Worker side (simplified from `ActiveKVConnector` + `maybe_transfer_kv_layer`).**

```python
# Simplified.
def step(sched_out):
    conn.bind_connector_metadata(sched_out.kv_connector_metadata)
    if sched_out.has_sync_kv_loads:
        conn.start_load_kv(ctx)
    for layer in attention_layers:                 # inside forward
        conn.wait_for_layer_load(layer.name)
        layer.forward(...)
        conn.save_kv_layer(layer.name, layer.kv_cache, attn_metadata)
    if not sched_out.has_sync_kv_loads:
        conn.start_load_kv(ctx)                    # async loads after forward
    conn.wait_for_save()
    res = conn.get_transfer_results(finished_req_ids)
    return KVConnectorOutput(finished_sending=res.finished_sending,
                             finished_recving=res.finished_recving)
```

## Knobs

| Knob | Where read | Effect |
| --- | --- | --- |
| `--tensor-parallel-size` / `-tp` | `ParallelConfig.tensor_parallel_size` | TP size. |
| `--pipeline-parallel-size` / `-pp` | `ParallelConfig.pipeline_parallel_size` | PP size. |
| `--data-parallel-size` / `-dp`, `--data-parallel-address`, ... | `ParallelConfig.data_parallel_*` | DP engines and placement. |
| `--enable-expert-parallel` / `-ep` | `ParallelConfig.enable_expert_parallel` | EP for MoE. |
| `--all2all-backend` | `ParallelConfig.all2all_backend` | All-to-all manager. |
| `--enable-eplb`, `--eplb-config` | `ParallelConfig.enable_eplb`, `eplb_config` | EPLB. |
| `--decode-context-parallel-size`, `--prefill-context-parallel-size` | `ParallelConfig` | DCP / PCP. |
| `--disable-custom-all-reduce` | `set_custom_all_reduce()` in `gpu_worker.py` | Off for `CustomAllreduce`. |
| `--enable-dbo` (+ thresholds) | `ParallelConfig.enable_dbo` | Dual Batch Overlap. |
| `--enable-elastic-ep` | `ParallelConfig.enable_elastic_ep` | Elastic EP; stateless DP/EP groups. |
| `--distributed-executor-backend` | `ParallelConfig.distributed_executor_backend` | `mp`, `ray`, `external_launcher`, ... |
| `--kv-transfer-config` | `KVTransferConfig` | Connector name, role, extra config. |
| `--kv-offloading-size`, `--kv-offloading-backend` | `CacheConfig`, applied in `VllmConfig._post_init_kv_transfer_config()` | CPU offload. |
| `VLLM_PP_LAYER_PARTITION` | `get_pp_indices()` | Custom layer counts per stage. |
| `VLLM_PP_TRANSPORT` (`auto`, `nccl`, `copy_engine`) | `create_pp_transport()` | PP transport. |
| `VLLM_DISTRIBUTED_USE_SPLIT_GROUP` | `GroupCoordinator.__init__()` | Use `split_group` to make groups. |
| `VLLM_ALLREDUCE_USE_SYMM_MEM` (default 1) | `CudaCommunicator` | torch symmetric-memory all-reduce. |
| `VLLM_ALLREDUCE_USE_FLASHINFER`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` | `CudaCommunicator` | FlashInfer all-reduce paths. |
| `VLLM_BATCH_INVARIANT` | `CudaCommunicator` | Disables all-reduces without a fixed reduction order. |
| `VLLM_MORI_EP_V2` | `resolve_mori_all2all` | MoRI EPv2 vs EPv1. |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` / `_PORT` (default `localhost` / 5600) | NIXL handshake | Side channel for handshakes. |
| `kv_connector_extra_config.kv_lease_duration` (default 30) | `nixl/base_scheduler.py`, `nixl/base_worker.py` | P-side lease of pinned blocks. |
| `kv_connector_extra_config.transfer_mode` (`pull`/`push`) | `NixlConnector` | Pull or push for the alias name. |
| `kv_connector_extra_config.cpu_bytes_to_use`, `eviction_policy` (`lru`/`arc`) | `CPUOffloadingSpec` | CPU tier size and eviction. |
| `VLLM_USE_SIMPLE_KV_OFFLOAD` | `VllmConfig._post_init_kv_transfer_config()` | Use `SimpleCPUOffloadConnector`. |

## How it connects

- **Engine / executor (section on engine core).** The executor starts one worker per rank. It broadcasts each `SchedulerOutput` with the shared-memory `MessageQueue`. `DPEngineCoreProc` and `DPCoordinator` drive DP waves and dummy batches.
- **Worker and model runner.** `init_worker_distributed_environment()` builds the groups. The model runner calls `coordinate_batch_across_dp()` for DP padding and DBO, the PP transport for stage hand-off, `EPLBController.step()` for EPLB, and `ActiveKVConnector.pre_forward()` / `post_forward()` for KV transfers.
- **Model layers.** `ColumnParallelLinear`, `RowParallelLinear`, `VocabParallelEmbedding` call TP collectives. `FusedMoE` calls `get_ep_group().dispatch()` / `combine()` and the EPLB router map. Attention layers call `wait_for_layer_load()` and `save_kv_layer()` via `@maybe_transfer_kv_layer`. DCP attention calls the DCP group.
- **Scheduler and KV cache manager.** The scheduler asks the connector for external hits, allocates blocks, parks requests in `WAITING_FOR_REMOTE_KVS`, and frees blocks late when `request_finished()` asks for it. It receives `KVConnectorOutput` through `KVOutputAggregator`. Offload connectors also read the GPU `BlockPool` (`bind_gpu_block_pool()`).
- **Front-end / router.** P/D needs an outside proxy that sends the request to P, then copies `kv_transfer_params` into the request to D. KV events (`ZmqEventPublisher`) feed cache-aware routers.

## Not confirmed

- The exact replica-selection formula inside `eplb_map_and_record()` (which physical replica a token picks). I confirmed that the kernel receives the token index and the replica count, but did not read the helper body (not confirmed).
- The internal algorithm of `cross_device_reduce_1stage` vs `cross_device_reduce_2stage` and the size rule that picks between them in `csrc/custom_all_reduce.cuh`; I only confirmed both kernels exist (not confirmed).
- Details of the push-mode NIXL flow and of the Mooncake, LMCache, MoRI-IO, FlexKV, HF3FS and UMBP connectors beyond their class docstrings and registrations (not confirmed in depth).
- Internals of the `tiering/` secondary tiers (fs, obj, p2p, kvcr) and `fs/` GDS path beyond their roles in `ARCHITECTURE.md` and class names (not confirmed in depth).
- Elastic EP state-machine order of steps; only class and method names were checked (not confirmed in depth).
