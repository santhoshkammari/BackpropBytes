# 09. Mixture of Experts and expert parallelism

> Scope: `megatron/core/transformer/moe/` (`moe_layer.py`, `router.py`, `token_dispatcher.py`, `experts.py`, `shared_experts.py`, `fused_a2a.py`, `moe_utils.py`, `paged_stash.py`, `moe_layer_mixins.py`, `virtual_expert_load_balancer.py`, `router_replay.py`, `README.md`), plus the MoE fields of `transformer_config.py`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    X["hidden states [s, b, h]"] --> R["TopKRouter: gating linear -> logits"]
    R --> S["score function: sigmoid or softmax"]
    S --> K["top-k select (optionally grouped, with expert bias)"]
    K --> B["optional load-balance step: aux loss, sinkhorn, quantile balancing, hash"]
    B --> P["probs + routing_map"]
    P --> D["token dispatcher"]
    D --> A2A["alltoall: A2A over EP, AG/RS over TP"]
    D --> AG["allgather: AG over TP*EP"]
    D --> FX["flex: DeepEP, DeepEP v2, HybridEP, NCCL-EP"]
    A2A --> E["local experts: TEGroupedMLP or SequentialMLP"]
    AG --> E
    FX --> E
    R --> SE["shared experts (MLP on every token)"]
    E --> C["combine: reverse of dispatch"]
    C --> O["output hidden states"]
    SE --> O
```

Mixture of Experts replaces one dense MLP with `E` smaller MLPs ("experts") and a small **router** that sends each token to its top-k experts. Expert parallelism (EP) puts different experts on different GPUs, so the layer must **dispatch** tokens to the ranks that own their experts and **combine** the results back. Routing, communication and expert compute are the three things this subsystem owns.

## What this part does

**Inputs:** hidden states `[s, b, h]`, an optional padding mask, optional `input_ids` (for hash routing), `PackedSeqParams`, and the EP / expert-TP process groups.

**Outputs:** the MoE layer output `[s, b, h]`, plus auxiliary losses attached to the autograd graph (load-balancing loss, z-loss, indexer losses).

The layer is a drop-in replacement for the MLP slot in `TransformerLayerSubmodules` (section 07). It runs:

1. **Route** – a linear gate produces logits; a score function and top-k turn them into `probs` and a `routing_map`.
2. **Dispatch** – permute tokens by destination and exchange them over the EP (and TP) groups.
3. **Expert compute** – each rank runs its local experts on the tokens it received.
4. **Combine** – the reverse exchange plus an unpermute, weighted by `probs`.

## File map

| Path | What it is |
| - | - |
| `moe_layer.py` (1022 lines) | `BaseMoELayer`, `MoELayer`, `MoESubmodules`; the route/dispatch/compute/combine sequence, latent projections, inference dispatcher switch. |
| `router.py` (1801 lines) | `Router` (abstract), `TopKRouter`, `InferenceTopKRouter`; gating, score functions, top-k, aux losses, sinkhorn, quantile balancing, expert bias, hash routing. |
| `token_dispatcher.py` (2593 lines) | `MoETokenDispatcher` + `MoEAllGatherTokenDispatcher`, `MoEAlltoAllTokenDispatcher`, `MoEFlexTokenDispatcher`; `_HybridEPManager`, `_DeepepManager`, `_DeepepV2Manager`, `_NCCLEPManager`. |
| `experts.py` (2203 lines) | `TEGroupedMLP` (grouped GEMM over local experts), `InferenceGroupedMLP`, `SequentialMLP` (one MLP per expert), `GroupedMLPSubmodules`. |
| `shared_experts.py` (708 lines) | `SharedExpertMLP` (an `MLP` that runs on every token), `SharedExpertState`, overlap state machine. |
| `fused_a2a.py` (1098 lines) | DeepEP / DeepEP v2 communication buffers (`HAVE_DEEP_EP`, `HAVE_DEEP_EP_V2`), from the DeepSeek DeepEP project. |
| `moe_utils.py` (1927 lines) | Permute/unpermute, top-k helpers, aux-loss functions, token counting, capacity/drop helpers. |
| `paged_stash.py` (1495 lines) | `PagedStashBuffer`, `PagedTensor`, `PagedStashManager`: page-granular CUDA/host staging of dispatch tensors, Triton copy kernels. |
| `moe_layer_mixins.py` (340 lines) | `TEPartialCaptureMoEMixin`, `TEMoECudaGraphPartialCaptureSignal`, `TEMoECudaGraphTensorStore`: partial CUDA-graph capture inside the MoE layer. |
| `virtual_expert_load_balancer.py` (973 lines) | MoonEP: virtual experts over HybridEP to smooth load. |
| `router_replay.py` (436 lines) | Save and replay routing decisions (deterministic recompute, RL). |
| `router_trace.py`, `router_diagnostics.py`, `moe_logging.py` | Observability: traces, per-layer diagnostics, metric tracker. |
| `upcycling_utils.py` | Turn a dense checkpoint into an MoE one (upcycling). |
| `README.md` | The MoE feature matrix and best-practice guide; the best prose in the repo on how to use this. |

## How it works, step by step

### 1. The layer and its local experts

`BaseMoELayer.__init__` (`moe_layer.py:198`) resolves the EP topology:

```python
ep_size = utils.get_pg_size(self.ep_group)
ep_rank = utils.get_pg_rank(self.ep_group)
assert self.config.num_moe_experts % ep_size == 0
self.num_local_experts = self.config.num_moe_experts // ep_size
local_expert_indices_offset = ep_rank * self.num_local_experts
self.local_expert_indices = [local_expert_indices_offset + i
                             for i in range(self.num_local_experts)]
```

So with 256 experts and EP=8, each rank owns 32 experts. EP is one axis of the rank grid from section 02 (`tp-cp-ep-dp-pp`). Two more groups matter: `expt_tp` (expert tensor parallel, the TP degree applied *inside* an expert) and `tp_ep` (TP × EP, the domain of the allgather dispatcher).

`MoELayer` (`:265`) builds, in order: the router (`submodules.router`), optional latent projections (`fc1_latent_proj`, `fc2_latent_proj` when `moe_latent_size` is set), the token dispatcher (`allgather`, `alltoall` or `flex`), the routed experts (`submodules.experts`), and the shared experts (`submodules.shared_experts`).

### 2. Routing

`TopKRouter.forward()` (`router.py:1497`) does:

1. **Gating:** `logits = self.gating(input)` – one linear `h -> num_experts` (`:130`). Optionally input jitter is added first.
2. **Z-loss** (`apply_z_loss`, `:1004`): `logsumexp(logits)^2 * coeff`, to keep logits small.
3. **Routing** (`:1287`):
   - `logits.view(-1, num_experts)`.
   - Score function: sigmoid or softmax (`moe_router_score_function`).
   - Top-k selection: `topk_routing_with_score_function()` (`moe_utils.py`), optionally grouped (`moe_router_num_groups`, `moe_router_group_topk`), optionally with an `expert_bias` added to the scores before selection (aux-loss-free balancing), optionally fused in a TE kernel (`moe_router_fusion`).
   - Optional token dropping by `moe_expert_capacity_factor` and `moe_token_drop_policy` (`probs` or `position`).
   - Optional auxiliary losses: `switch_load_balancing_loss_func()` for the classic aux loss, plus sequence-level and global-batch variants; each is scaled by `moe_aux_loss_coeff` and attached to `probs` so it joins the main loss.
   - Expert bias update (`_apply_expert_bias`) from the observed token counts.

Other routing modes in the same class:

| Mode | `moe_router_load_balancing_type` | Idea |
| - | - | - |
| Aux loss | `aux_loss` | Add `E * sum(f_i * p_i)` to the loss, the Switch Transformer formula. |
| Sinkhorn | `sinkhorn` | Differentiable doubly-stochastic normalization of the logits (`:425`); no aux loss allowed. |
| Quantile balancing | `quantile_balancing` | Adjust a per-expert bias so each expert's token count matches a target quantile; replaces the aux loss. |
| Hash routing | `moe_num_hash_layers > 0` | The first N layers route by a fixed token-id lookup table `tid2eid` instead of a learned gate. |
| Expert bias | `moe_router_enable_expert_bias` | Aux-loss-free: nudge `expert_bias` up/down from load, add it only at selection time. |
| Replay | `moe_enable_routing_replay` | Record or force `topk_idx` (`router_replay.py`). |

### 3. Token dispatchers

A dispatcher implements six steps (`token_dispatcher.py:73`): `dispatch_preprocess`, `token_dispatch`, `dispatch_postprocess`, `combine_preprocess`, `token_combine`, `combine_postprocess`. The split lets the layer overlap local work with communication.

**AllGather** (`MoEAllGatherTokenDispatcher`, `:249`):
- Dispatch: all-gather `routing_map`, `probs` and tokens over `TP × EP`; every rank then sees every token.
- Postprocess: keep only the columns of the local experts, permute tokens by expert.
- Combine: unpermute, then reduce-scatter over `TP × EP`.
- Cost: memory grows with `TP × EP`; communication is one all-gather + one reduce-scatter. Simple and good for small EP.

**AlltoAll** (`MoEAlltoAllTokenDispatcher`, `:391`):
- Preprocess: compute how many tokens go to each rank and build the permutation.
- Dispatch: all-to-all over EP (each rank sends tokens to their owners); then all-gather over TP inside the rank.
- Experts: sort chunks by local expert, run grouped GEMM.
- Combine: reduce-scatter over TP, all-to-all over EP, unpermute.
- Cost: traffic scales with the tokens you actually send, not with `EP` copies of the whole batch.

**Flex** (`MoEFlexTokenDispatcher`, `:2246`) wraps a communication backend:
- `deepep` / `deepepv2`: DeepSeek's DeepEP kernels (`fused_a2a.py`), with the buffer allocated once per group.
- `hybridep`: Hybrid EP, supports MNNVL.
- `ncclep`: NCCL Expert Parallelism through TransformerEngine's `transformer_engine.pytorch.ep` API (default since v0.15).
- MoonEP (`moe_virtual_expert_load_balance`) adds virtual experts on top of HybridEP.

When `moe_token_dispatcher_type` is unset, MoE models default to `flex` and dense models keep `alltoall` (`transformer_config.py:2725`).

### 4. Expert compute

`TEGroupedMLP` (`experts.py:289`) is the fast path. It holds two `GroupedLinear`s from Transformer Engine:
- `linear_fc1`: `[num_local_experts, h, ffn]` weights in one tensor.
- `linear_fc2`: `[num_local_experts, ffn, h]`.

Forward (`:1262`) receives `(permuted_tokens, tokens_per_expert, permuted_probs)`:
- One grouped GEMM computes fc1 for all local experts at once, with each expert's slice of rows.
- The activation runs (SwiGLU / squared ReLU / ...), applying `permuted_probs` either on the input (`moe_apply_probs_on_input`) or after the activation.
- A second grouped GEMM computes fc2.
- Optional fused fp8/mxfp8/nvfp4 paths via `use_transformer_engine_op_fuser` (`_fused_forward`, `:905`).

`SequentialMLP` (`:2041`) is the simple reference: a `ModuleList` of per-expert MLPs run in a Python loop. It is used when grouped GEMM is unavailable or `moe_grouped_gemm` is off.

`backward_dw()` (`:1402` and `moe_layer.py:929`) computes weight gradients separately, which is what lets the schedule delay or overlap wgrad.

### 5. Shared experts

`SharedExpertMLP` (`shared_experts.py:111`) is a normal `MLP` that runs on **every** token – the DeepSeek-style "shared expert" that captures common patterns so the routed experts can specialize. It can overlap with dispatch communication (`moe_shared_expert_overlap`): a small state machine (`SharedExpertState`) and a side CUDA stream let its fc1/activation/fc2 interleave with the all-to-all. The layer adds its output back after the routed combine.

### 6. The forward in the layer

`MoELayer.forward()` (`moe_layer.py:779`):

```python
probs, routing_map = self.route(hidden_states, ...)      # router
hidden_states, probs = self.preprocess(hidden_states, probs, routing_map, ...)
shared = self.shared_experts_compute(hidden_states)      # optional, overlapped
output, mlp_bias = self.routed_experts_compute(*self.dispatch(hidden_states, probs))
output = self.combine(output)
output = self.postprocess(output, shared)
```

`fwd_execution_map = ["route", "expert_compute", "postprocess"]` (`:509`) lets a partial CUDA graph capture stop after any step; the mixin raises `TEMoECudaGraphPartialCaptureSignal` to early-return from capture (`moe_layer_mixins.py`). If `moe_layer_recompute` is set, the whole `custom_forward` is wrapped in `precision_aware_checkpoint`.

### 7. Memory and overlap machinery

- **Paged stash** (`paged_stash.py`): during the expert phase, dispatched activations can be parked in a paged buffer (CUDA, spilling to pinned host) instead of staying resident. `PagedStashBuffer` is `[num_pages, page_size, hidden]` with free lists, and Triton copy/pop kernels move pages. It is what makes very large EP runs fit.
- **Batch-level overlap** (`--overlap-moe-expert-parallel-comm`): dispatch of microbatch `n+1` overlaps with expert compute of microbatch `n`.
- **Delayed wgrad** (`--overlap-dispatch-backward-with-experts-wgrad`): `_RegisterDelayedWgradForExperts` and `_RecordExpertDgradCompletion` (`moe_layer.py:961`) put expert wgrad on another stream.
- **Inference path:** when `InferenceMode.is_active()`, the layer swaps to an inference dispatcher (`NCCLAllGatherDispatcher` or `NVLSAllGatherVDispatcher`) and `InferenceGroupedMLP` (`experts.py:1439`), which can use FlashInfer, vLLM or torch grouped GEMM.

### 8. Inside the router: four names

`TopKRouter` (`router.py:184`) keeps four different tensors, and the docstring is explicit about them:

| Name | What it is |
| - | - |
| `logits` | Raw output of the gating linear, `[tokens, num_experts]`. |
| `scores` | `logits` after the score function (`softmax`, `sigmoid` or `sqrtsoftplus`), used to select and to compute the aux loss. |
| `probs` | The top-k weights used to combine the experts' outputs (renormalized if configured). |
| `routing_map` | Boolean map `[tokens, num_experts]`: which experts each token goes to. |

The selection is top-k on `scores`, optionally **group-limited**: `moe_router_num_groups` splits the experts into groups and `moe_router_group_topk` keeps only the top groups before the top-k experts are chosen. That is Node-Limited Routing in DeepSeek terms: a token cannot fan out to every node.

An optional `expert_bias` is added to the scores before top-k (`_apply_expert_bias`, `:1092`), and the bias is updated from the token counts. This is the "aux-loss-free" balancing: shift the scores instead of adding a loss term. `moe_router_enable_expert_bias` turns it on; the bias is kept in fp32 (`_maintain_float32_expert_bias`, `:401`).

**Hash routing** (`_initialize_hash_routing`, `:380`; `_hash_routing`, `:1131`) is a different mode: a precomputed `tid2eid` table maps token ids to experts, so the first `moe_num_hash_layers` layers route by lookup, not by a learned score. `sqrtsoftplus` is the score function used with it.

### 9. Load balancing, method by method

`moe_router_load_balancing_type` selects one or a list of methods:

| Method | Idea | Where |
| - | - | - |
| `aux_loss` | Add the classic load-balance loss to the training loss. | `_apply_aux_loss()`, `:663` |
| `seq_aux_loss` | The same loss, averaged per sequence instead of per batch. | `_apply_seq_aux_loss()`, `:718` |
| `global_aux_loss` | Accumulate the token counts across all DP ranks before computing the loss. | `_apply_global_aux_loss()`, `:793` |
| `sinkhorn` | Balance the routing matrix by iterated row and column normalization, no extra loss. | `sinkhorn_load_balancing()`, `:425` |
| `quantile_balancing` | Fit a per-expert bias from token-count quantiles, so the load is equalized. | `quantile_balancing()`, `:458` |
| expert bias (any type) | Shift logits by a running bias. | `_apply_expert_bias()`, `:1092` |
| hash routing | Route by token id. | `_hash_routing()`, `:1131` |

Quantile balancing is special: it must be the only type (`transformer_config.py:3467`), it requires `sigmoid`, it forbids `expert_bias`, and it turns off aux loss (`router.py:282`). It keeps a histogram per expert (`qb_histogram`) and estimates a bias (`qb_beta`) from it. The estimation can be local or over the global batch (`qb_estimation_scope`).

Multiple types can be combined as a list, for example `["aux_loss", "sinkhorn"]`, except where the config forbids it.

### 10. Capacity and token dropping

With `moe_expert_capacity_factor` set, each expert accepts at most `capacity = factor × tokens / experts` tokens. Tokens over the limit are dropped and their output is the residual (or zero). `moe_token_drop_policy` chooses who is dropped: `probs` (lowest probability first) or `position` (last in the batch first).

Capacity is only compatible with `aux_loss`, `seq_aux_loss`, `global_aux_loss` or `none` (`transformer_config.py:3546`), because the other balancers assume no dropping. Padding to the capacity (`moe_pad_expert_input_to_capacity`) makes every expert's batch the same shape, which is better for grouped GEMM and CUDA graphs. The trade is dropped tokens versus a fixed shape.

### 11. The dispatcher zoo

A dispatcher moves tokens from their home rank to the ranks that own their experts, then moves the outputs back. `MoETokenDispatcher` (`token_dispatcher.py:73`) is the base class, and the concrete paths are:

| Class | Mechanism | When |
| - | - | - |
| `MoEAllGatherTokenDispatcher` | All-gather every token to every rank, compute local experts, then reduce. | Small EP, inference. |
| `MoEAlltoAllTokenDispatcher` | All-to-all of tokens with each expert-parallel rank. | The default training path. |
| `MoEFlexTokenDispatcher` | Pluggable backends through managers. | Large-scale EP. |

The flex dispatcher (`token_dispatcher.py:2246`) delegates to a manager:

- `_HybridEPManager` (`:1057`): hybrid EP, mixing all-to-all and all-gather.
- `_VirtualExpertHybridEPManager` (`:1370`): adds virtual experts, which decouple the number of experts from the number of ranks (`VirtualExpertLoadBalancer`).
- `_DeepepManager` (`:1456`) and `_DeepepV2Manager` (`:1715`): DeepEP kernels.
- `_NCCLEPManager` (`:1825`): NCCL-based EP with symmetric memory.

Which one runs is chosen by the `moe_token_dispatcher_type` and the flex backend flags. The dispatchers are also where the shared experts are run, optionally overlapped.

### 12. Expert MLPs: grouped or sequential

Once tokens arrive, the local experts compute them:

- `TEGroupedMLP` (`experts.py:289`) is the fast path: one grouped GEMM over all local experts at once (`linear_fc1`, `linear_fc2`), then the activation. The grouped GEMM kernels come from Transformer Engine, or from the inference variants.
- `SequentialMLP` (`experts.py:2041`) loops over experts and runs a normal MLP for each. It is flexible but slow; `_warn_sequential_mlp_deprecated()` says it is not the preferred path.
- `InferenceGroupedMLP` (`:1439`) is the inference version, with FlashInfer, vLLM or torch grouped GEMM.

`GroupedMLPSubmodules` (`:228`) names the linear interfaces, so quantized or fused implementations can replace the default ones.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `MoESubmodules` | `moe_layer.py:183` | `experts`, `shared_experts`, `router`. |
| `BaseMoELayer` | `moe_layer.py:191` | `ep_group`, `num_local_experts`, `local_expert_indices`, `use_shared_expert`, `shared_expert_overlap`. |
| `MoELayer` | `moe_layer.py:265` | `router`, `experts`, `shared_experts`, `token_dispatcher`, `fc1_latent_proj`/`fc2_latent_proj`, `fwd_execution_map`. |
| `TopKRouter` | `router.py:184` | `topk`, `routing_type`, `score_function`, `expert_bias`, `tid2eid`, `router_replay`, `qb_beta`/`qb_histogram` (quantile balancing). |
| `MoETokenDispatcher` | `token_dispatcher.py:73` | `ep_group`, `tp_group`, `tp_ep_group`, `tp_size`, `ep_size`, `shared_experts`. |
| `MoEAlltoAllTokenDispatcher` | `token_dispatcher.py:391` | `local_expert_indices`, `num_local_experts`, capacity metadata, DtoH sync stream. |
| `TEGroupedMLP` | `experts.py:289` | `linear_fc1`, `linear_fc2`, `activation_func`, `num_local_experts`, `quantization_padding`. |
| `SharedExpertMLP` | `shared_experts.py:111` | `linear_fc1`, `linear_fc2`, `shared_expert_gate`, `stream`, overlap state. |
| `PagedStashManager` | `paged_stash.py:516` | Singleton: stash list, pack/unpack streams, per-layer schedule. |

## Pseudocode

The whole layer, simplified:

```python
# 1. route
logits = gate(x)                                  # [tokens, E]
logits = z_loss(logits)
scores = sigmoid_or_softmax(logits)
probs, topk_idx = topk(scores + expert_bias, k)    # routing_map: [tokens, E] bool
probs = probs * aux_loss_scale(probs, topk_idx)    # attach aux loss to graph
if capacity_factor: probs, topk_idx = drop_or_pad(probs, topk_idx)

# 2. dispatch (alltoall variant)
send_counts = bincount(topk_idx // local_experts, per rank)
x_perm, p_perm = permute(x, probs, topk_idx)
recv = all_to_all(x_perm, ep_group)                # tokens for my experts
recv = all_gather(recv, tp_group)                  # TP inside the rank

# 3. experts (grouped GEMM)
h = grouped_gemm(recv, w_fc1, tokens_per_expert)
h = activation(h) * p_perm
out = grouped_gemm(h, w_fc2, tokens_per_expert)

# 4. combine
out = reduce_scatter(out, tp_group)
back = all_to_all(out, ep_group)
y = unpermute(back, inverse_idx)                   # weighted by probs
y = y + shared_expert(x)                           # every token
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--num-experts` | `TransformerConfig.num_moe_experts` | Total routed experts. |
| `--expert-model-parallel-size` | parallel state | EP degree; must divide the expert count. |
| `--expert-tensor-parallel-size` | parallel state | TP inside an expert (`expt_tp`). |
| `--moe-ffn-hidden-size` | `TransformerConfig` | Expert intermediate size (defaults to `ffn_hidden_size`). |
| `--moe-router-topk` | `moe_router_topk` | Experts per token (2 by default). |
| `--moe-router-score-function` | `moe_router_score_function` | `sigmoid` or `softmax`. |
| `--moe-router-load-balancing-type` | `moe_router_load_balancing_type` | `aux_loss`, `sinkhorn`, `quantile_balancing`, or a list. |
| `--moe-aux-loss-coeff` | `moe_aux_loss_coeff` | Weight of the load-balancing loss. |
| `--moe-router-enable-expert-bias` | `moe_router_enable_expert_bias` | Aux-loss-free balancing. |
| `--moe-expert-capacity-factor`, `--moe-token-drop-policy` | `TransformerConfig` | Token dropping (None = dropless). |
| `--moe-token-dispatcher-type` | `moe_token_dispatcher_type` | `allgather`, `alltoall`, `flex`. |
| `--moe-flex-dispatcher-backend` | `moe_flex_dispatcher_backend` | `deepep`, `deepepv2`, `hybridep`, `ncclep`. |
| `--moe-shared-expert-intermediate-size` | `moe_shared_expert_intermediate_size` | Enables shared experts. |
| `--moe-shared-expert-overlap` | `moe_shared_expert_overlap` | Run shared experts on a side stream. |
| `--moe-latent-size` | `moe_latent_size` | Compress experts to a latent width. |
| `--moe-permute-fusion`, `--moe-router-fusion` | `TransformerConfig` | Fused kernels. |
| `--moe-grouped-gemm` | `TransformerConfig` | Use grouped GEMM (else `SequentialMLP`). |
| `--moe-paged-stash` | `moe_paged_stash` | Paged activation staging. |

## How it connects

- **Gets from §02:** the `ep`, `expt_tp` and `tp_ep` groups of `ProcessGroupCollection`.
- **Gets from §03:** TP inside the expert (column/row parallel grouped linears) and sequence-parallel gathers.
- **Gets from §05:** DP is the axis next to EP; the distributed optimizer shards expert weights too, and FSDP can combine with EP.
- **Gets from §06:** packed sequences and CP for long-context MoE; `PackedSeqParams` flows into the router and dispatcher.
- **Gets from §07:** the MLP slot and the `ModuleSpec` mechanism that selects `MoELayer` for MoE layers.
- **Gets from §08:** sparse attention indexers and the aux-loss machinery share `moe_utils` helpers.
- **Gives to §10:** routed expert weights are the bulk of the optimizer state; grouped GEMM wgrad is where fp8 pays off.
- **Gives to §12:** expert weights are sharded over EP in the checkpoint; resharding changes EP.
- **Gives to §13:** paged stash and delayed wgrad are memory/overlap tricks in the same family as offload.
- **Gives to §14:** the inference dispatcher and `InferenceGroupedMLP` serve MoE decoding.

## Not confirmed

- I did not run any MoE model. The flow above is read from the code and the README.
- The exact permutation algorithm and its fused kernels in `moe_utils.py` (`permute`, `unpermute`) have several variants (with/without probs, batch-invariant, fused). I described the interface, not every kernel.
- The `flex` backends depend on optional packages (DeepEP, HybridEP, TransformerEngine EP). I read their call sites, not their internals.
- The tensor shapes inside `TEGroupedMLP._fused_forward` vary by TE version and fp8 recipe; I did not trace each one.
