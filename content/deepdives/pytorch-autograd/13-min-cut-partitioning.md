# 13. Min-cut activation checkpointing

> Scope: `torch/_functorch/partitioners.py` (`min_cut_rematerialization_partition`, `solve_min_cut`, `choose_saved_values_set`, `classify_nodes`, `_extract_fwd_bwd_modules`, `OpTypes`), plus `torch/utils/checkpoint.py` for the user-facing tags. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    J["joint FX graph: forward + backward"] --> CL["classify_nodes: required fw, required bw, tangents closure"]
    CL --> NI["NodeInfo"]
    NI --> G["networkx DiGraph: X_in -> X_out with capacities"]
    G --> W["capacity = activation size x distance bias"]
    G --> INF["infinite edges: bans and requirements"]
    INF --> B1["source -> X_in: cannot recompute"]
    INF --> B2["X_in -> sink: must compute in backward"]
    INF --> B3["X_out -> sink: must be available for backward"]
    INF --> B4["X_out -> Y_in: data dependency"]
    G --> MC["minimum_cut(source, sink)"]
    MC --> SV["saved_values = nodes whose X_in -> X_out edge is cut"]
    SV --> CHK{"memory budget?"}
    CHK -->|"1"| FIN["runtime-optimal saved set"]
    CHK -->|"0"| ALL["recompute everything safe"]
    CHK -->|"between"| TRY["retry with more aggressive bans, pick by activation size"]
    FIN --> EX["_extract_fwd_bwd_modules"]
    ALL --> EX
    TRY --> EX
    EX --> FW["forward module: outputs = saved values + user outputs + mutations"]
    EX --> BW["backward module: inputs = saved values + tangents"]
```

The partitioner chooses which forward values to keep in memory and which to recompute in the backward. It formulates the choice as a minimum cut on a graph whose edge capacities are activation sizes.

## What this part does

The joint graph from section 12 contains both the forward and the backward. Something must decide which nodes belong to the forward module that runs first and which to the backward module that runs later. There are two extremes:

- **Save everything.** The forward keeps every intermediate, the backward reads them. Memory heavy, compute light.
- **Recompute everything.** The forward keeps only its inputs, the backward reruns the forward. Memory light, compute heavy.

The real answer is in between, and different for every model. The min-cut partitioner picks it automatically by minimizing saved memory subject to the constraint that every backward need is satisfiable.

This is the same idea as `torch.utils.checkpoint`, but chosen per tensor by a global optimization instead of per block by hand.

## File map

| Path | One line |
| - | - |
| `torch/_functorch/partitioners.py` | The whole partitioner: classification, graph construction, min cut, extraction |
| `torch/utils/checkpoint.py` | User-facing `checkpoint`, `CheckpointPolicy`, `create_selective_checkpoint_contexts` |
| `torch/_functorch/config.py` | `aggressive_recomputation`, `recompute_views`, `ban_recompute_*` toggles |
| `torch/_aot_autograd/graph_compile.py` | `_get_partition_fn`, `_categorize_saved_tensors_for_backward`, the calls around the partitioner |
| `torch/_aot_autograd/schemas.py` | `ViewAndMutationMeta` fields the partitioner's output must match |

## How it works, step by step

### 1. Classify nodes

`classify_nodes(joint_module, static_lifetime_input_indices, num_fwd_outputs)` produces a `NodeInfo` with:

- **`inputs`**: the primal placeholders plus forward RNG seed/offset placeholders.
- **`required_bw_nodes`**: tangent placeholders, anything tagged must-be-in-backward, and everything reachable from them through users. This is the set that the backward will need.
- **`tangents_closure`**: a snapshot of `required_bw_nodes` before the backward outputs are added. The distinction matters for the graph: a node in the closure must be *computed* in the backward, while a node only in `required_bw_nodes` must merely be *available* for it.
- **`required_fw_nodes`**: nodes in the forward-only subgraph extracted from inputs to forward outputs.
- **`unclaimed_nodes`**: neither forward nor backward, free to place either way.
- **`static_lifetime_input_nodes`**: the primals that correspond to parameters, which are free to save because they already live for the whole step.
- **`fw_order`**: topological index in the forward, used by the distance heuristics.

`_extract_graph_with_inputs_outputs` does the subgraph extraction: given a set of inputs and outputs, copy the reachable nodes into a new graph. It is also what builds the final forward and backward modules.

### 2. Build the flow graph

Every FX node `X` becomes two graph vertices, `X_in` and `X_out`:

- The edge `X_in -> X_out` represents "compute X". Its **capacity is the memory saved if X is not kept**, that is, the size of X's output.
- The edge `X_out -> Y_in` for each user Y represents the data dependency. Its capacity is **infinite**: if X is computed, its value flows to Y for free.

Add a virtual `source` and `sink`. A cut separates the graph into a source side and a sink side. By convention:

- nodes on the **source side** are recomputed in the backward;
- nodes on the **sink side** are saved by the forward.

A node whose `X_in -> X_out` edge crosses the cut is saved. Its capacity is the memory cost of saving it, so the minimum cut minimizes saved memory.

### 3. Encode the constraints as infinite edges

The semantics of the cut are enforced by infinite-capacity edges:

| Edge | Meaning |
| - | - |
| `source -> X_in` | X must not be recomputed (it must end up on the sink side) |
| `X_in -> sink` | X must be computed in the backward (it must end up on the source side) |
| `X_out -> sink` | X must be available for the backward |
| `X_out -> Y_in` | Y depends on X |

A node with both `source -> X_in` and `X_in -> sink` would force an infinite cut, which is exactly how the code detects an impossible request. `_find_infinite_capacity_path` walks those edges to produce a readable error listing which node is stuck between "cannot save" and "cannot recompute".

### 4. Decide what may be recomputed

`should_ban_recomputation(node)` returns a reason string when a node must be saved. The rules, in order:

- `CheckpointPolicy.MUST_SAVE` from `torch.utils.checkpoint` wins over everything.
- Views are allowed when `config.recompute_views` is on, because recomputing a view is free.
- `lift_fresh` / `lift_fresh_copy` are allowed.
- If `ban_if_not_in_allowlist`: the op must be in `OpTypes.recomputable_ops` (the default allowlist from `get_default_op_list()`).
- Otherwise: random ops, compute-intensive ops and non-builtin ops are banned.
- If the node is materialized in the backward (some user is not fusible and not forward), recomputing is not free, so it is banned.
- Nodes too far from the backward (`dist_from_bw > config.max_dist_from_bw`, default 1000) are banned.
- Reduction-like ops whose output is much smaller than their inputs are banned, because saving the small output is cheaper than recomputing.

Then `ban_recomputation_if_allowed` adds the `source -> X_in` edge, unless the node is a view, is in `dont_ban`, or is tagged `MUST_RECOMPUTE` / `PREFER_RECOMPUTE`.

Two structural heuristics add more bans:

- **`ban_if_used_far_apart`**: if a value is used both near and far downstream (with an unfusible op in between), recomputing the far use is unlikely to fuse with the near use, so ban it.
- **`ban_if_long_fusible_chains`**: a chain of more than 100 fusible pointwise ops from one start is suspicious, so the far end is banned. These are heuristics tuned on models like cait, mixer and poolformer, and the comments admit they are not fully understood.

`aggressive_recomputation` turns most of these off, which yields a smaller memory footprint at the cost of more recompute.

### 5. Weigh the nodes

`get_node_weight` returns the capacity for the compute edge:

- Input mutations replayed after the forward get infinite weight, because the value cannot be saved: it no longer exists after the mutation.
- Parameters get weight 0 when `config.treat_parameters_as_free_to_save`, because they already live across the step.
- Views get infinite weight when `recompute_views`, for the same reason as above.
- The size is `_size_of(node)` (product of shape times dtype bytes, with symbolic shapes estimated), multiplied by `1.1 ** max(min(dist_from_bw, 100), 1)`. The bias prefers saving nodes close to the backward and recomputing nodes far from it, since the recomputed value is used sooner that way.
- Nodes that are "materialized" (some user is not fusible) get double weight.

### 6. Solve

`solve_min_cut` calls `networkx.minimum_cut(nx_graph, "source", "sink")`. The returned partition is split into reachable and non-reachable sets; every edge from reachable to non-reachable is in the cutset. Each cut edge `X_in -> X_out` becomes a saved value. The result is sorted by node index so it is deterministic.

`minimum_cut` raises `NetworkXUnbounded` when an infinite path exists. The code catches it, dumps the FX graph and the edge list to structured trace, writes a local file, renders an SVG through `visualize_min_cut_graph`, and raises a long error explaining that a value is needed by the backward but can neither be saved nor recomputed. It says it is a PyTorch bug and asks for an issue.

A tiny example with made-up sizes shows how the cut decides. The forward chain is `a -> b -> c`, and the backward needs `c`:

```mermaid
flowchart LR
    SRC(("source")) -->|"inf"| A_in["a_in"]
    A_in -->|"6 MB"| A_out["a_out"]
    A_out -->|"inf"| B_in["b_in"]
    B_in -->|"4 MB"| B_out["b_out"]
    B_out -->|"inf"| C_in["c_in"]
    C_in -->|"9 MB"| C_out["c_out"]
    C_in -->|"inf: must be computed in backward"| SNK(("sink"))
    C_out -->|"inf: must be available for backward"| SNK
```

The three possible cuts save `c` (9 MB), save `b` and recompute `c` (4 MB), or save `a` and recompute both (6 MB). The minimum is `b`: recomputing one cheap op beats keeping the expensive tensor.

### 7. Memory budget

`choose_saved_values_set(joint_graph, node_info, memory_budget)` implements a knob between 0 and 1:

- **0**: return the inputs plus reads of forward-mutated inputs, that is, recompute everything that is safe.
- **1**: return the runtime-optimal min-cut solution.
- **between**: first solve with the normal heuristics, then with `ban_if_used_far_apart`, `ban_if_long_fusible_chains` and `ban_if_materialized_backward` off, then with `ban_if_not_in_allowlist` off. Each solution has a measured activation size. The code picks the most aggressive solution whose activation-size ratio is still under the budget. If the budget is generous, it keeps the cheap solution.

The ratio is normalized between the size of the inputs (the floor) and the size of the runtime-optimal saved set (the ceiling).

### 8. Extract the two modules

`_extract_fwd_bwd_modules(joint_module, saved_values, saved_sym_nodes, saved_opaque_nodes, num_fwd_outputs=..., static_lifetime_input_nodes=...)`:

- The **backward module** takes the saved values, saved symbolic integers, opaque objects, tangent inputs, backward RNG seed/offset and backward-state inputs, and produces the backward outputs.
- The **forward module** produces the user forward outputs plus every value the backward needs, in the order the backward expects.

The extraction reuses `_extract_graph_with_inputs_outputs`, which enforces `must_be_in_forward` / `must_be_in_backward` placement. Special nodes are handled: tuple producers and `getitem` results are regrouped (`_is_tuple_producer`, `_leaf_results`), control-dependency hops are rebuilt (`_rebuild_control_deps_for_extract`), and collectives are kept.

### 9. RNG, collectives and effects

Random ops are special: recomputing them in the backward would draw different numbers. `functionalize_rng_ops` rewrites random ops so the forward computes and saves the RNG offsets, and the backward reuses them. `apply_graphsafe_rng_functionalization` handles the newer graphsafe RNG states. `force_save_collectives` prevents recomputing distributed collectives, and `force_save_effectful_ops` does the same for effectful ops. `force_save_bw_mutation_src` and `force_save_fw_mutated_input_readers` protect values whose source tensor is mutated later.

### 10. Selective checkpointing from the user side

`torch.utils.checkpoint.checkpoint(fn, *args, context_fn=...)` is the manual version. `create_selective_checkpoint_contexts(policy_fn)` returns a context that tags ops during the forward: `CheckpointPolicy.MUST_SAVE`, `MUST_RECOMPUTE`, `PREFER_RECOMPUTE`, `PREFER_SAVE`. The tags land in `node.meta["recompute"]` and are read directly by the partitioner. This is how a user can say "always save the attention softmax, always recompute the MLP".

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `NodeInfo` | `partitioners.py` | `inputs`, `_required_fw_nodes`, `required_bw_nodes`, `tangents_closure`, `unclaimed_nodes`, `fw_order`, `static_lifetime_input_nodes` | Classification of every joint-graph node |
| `MinCutOptions` | `partitioners.py` | five ban booleans | Heuristic switches for one solve |
| `OpTypes` | `partitioners.py` | `fusible_ops`, `compute_intensive_ops`, `random_ops`, `view_ops`, `recomputable_ops` | Category sets used by the bans |
| `nx.DiGraph` | networkx | `X_in`, `X_out`, `source`, `sink`, capacities and `reason` | The flow network |
| `CheckpointPolicy` | `torch/utils/checkpoint.py` | `MUST_SAVE`, `MUST_RECOMPUTE`, `PREFER_RECOMPUTE`, `PREFER_SAVE` | User annotations |

## Pseudocode

```python
# simplified from min_cut_rematerialization_partition and solve_min_cut

def min_cut_partition(joint_gm, num_fwd_outputs, memory_budget=1.0):
    node_info = classify_nodes(joint_gm, static_indices, num_fwd_outputs)
    saved = choose_saved_values_set(joint_gm.graph, node_info, memory_budget)
    return _extract_fwd_bwd_modules(joint_gm, saved, ..., num_fwd_outputs=num_fwd_outputs)


def solve_min_cut(graph, node_info, opts):
    g = nx.DiGraph()
    for x in graph.nodes:
        if x in node_info.required_bw_nodes:
            if x not in node_info.tangents_closure:
                g.add_edge(x + "_out", "sink", capacity=inf)   # must be available
            else:
                g.add_edge(x + "_in", "sink", capacity=inf)    # must be computed in bw
                continue
        if must_recompute(x):
            g.add_edge(x + "_in", "sink", capacity=inf)
            continue
        reason = should_ban_recomputation(x)
        if reason:
            g.add_edge("source", x + "_in", capacity=inf)     # cannot recompute
        weight = activation_size(x) * (1.1 ** max(min(dist_from_bw(x), 100), 1))
        g.add_edge(x + "_in", x + "_out", capacity=weight)   # cost of saving x
        for user in x.users:
            g.add_edge(x + "_out", user + "_in", capacity=inf)  # data dependency
    cut_value, (reachable, non_reachable) = nx.minimum_cut(g, "source", "sink")
    saved = [x for x in graph.nodes
             if (x + "_in", x + "_out") in cut_edges(reachable, non_reachable)]
    return saved
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `partition_fn=min_cut_rematerialization_partition` | `aot_function`, `torch.compile` | Enable min-cut instead of `default_partition` |
| `aggressive_recomputation` | `torch._functorch.config` | Drops most bans; less memory, more compute |
| `recompute_views` | config | Views are always recomputed |
| `ban_recompute_used_far_apart` | config | Toggle the distance heuristic |
| `ban_recompute_long_fusible_chains` | config | Toggle the chain heuristic |
| `ban_recompute_materialized_backward` | config | Toggle the materialization heuristic |
| `ban_recompute_not_in_allowlist` | config | Require ops to be in the allowlist |
| `ban_recompute_reductions` | config | Toggle the reduction heuristic |
| `max_dist_from_bw` | config | Distance beyond which recompute is banned |
| `treat_parameters_as_free_to_save` | config | Parameters cost 0 to save |
| `AOT_PARTITIONER_DEBUG` | env/config | Dump the graph and the ignored ops |
| `memory_budget` | `choose_saved_values_set` (internal) | 0 = max recompute, 1 = runtime optimal |
| `checkpoint(..., context_fn=...)` | `torch.utils.checkpoint` | Tag ops as MUST_SAVE / MUST_RECOMPUTE |

## How it connects

- Section 12 produces the joint graph this partitioner consumes and consumes the `(fw_module, bw_module)` it returns.
- Section 05 is the eager autograd engine, which does no such optimization: it saves what the graph says and recomputes nothing. This is the main behavioral difference between eager and compiled.
- Section 14 compiles the two modules, and Inductor's fusion decisions are what the `is_fusible` heuristic approximates.
- `torch.utils.checkpoint` is the user-facing version of the same trade-off, and its tags are read here.

## Not confirmed

- I did not run the partitioner on a real model; the algorithm is read from the code.
- The exact weights and heuristics are best understood as tuned magic numbers; the source comments themselves say some are not fully understood.
- I did not verify how `memory_budget` is set by callers, only what `choose_saved_values_set` does with it.
- The RNG functionalization details (`functionalize_rng_ops` vs `apply_graphsafe_rng_functionalization`) were skimmed, not fully traced.
- `torch/utils/checkpoint.py` was not in the sparse checkout. The `CheckpointPolicy` tags are described from how `partitioners.py` reads them, not from the user-facing module.
