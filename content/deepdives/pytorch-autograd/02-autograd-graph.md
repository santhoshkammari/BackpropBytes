# 02. The autograd graph: Node, Edge, Function

> Scope: `torch/csrc/autograd/node.h`, `edge.h`, `function.h`, `function.cpp`, `graph_task.h`, `functions/basic_ops.h`, `functions/basic_ops.cpp`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart LR
    X["x (leaf)"] -->|"Edge(AccumulateGrad, 0)"| AG["AccumulateGrad"]
    X --> MUL["MulBackward0"]
    Y["y (leaf)"] --> MUL
    MUL -->|"Edge(MulBackward0, 0)"| ADD["AddBackward0"]
    Z["z"] --> ADD
    ADD --> L["loss"]
    L -->|"backward seed"| GR["GraphRoot"]
    GR --> ADD
    ADD --> MUL
    MUL --> AG
    AG --> GX["x.grad"]
```

Read the arrows as "the gradient flows from the output side to the input side". A `Node` is a backward function. An `Edge` is one input slot of a node. `x` appears twice: once as a leaf that accumulates, and once as an input of the multiply that produced `y`-dependent output.

## What this part does

This part defines the vocabulary of the whole autograd system:

- `Node`: a vertex. It is a function that maps input gradients to output gradients.
- `Edge`: a directed connection to one input of a node.
- `Function`: a `Node` subclass with the extra interface used by the engine, hooks and compilation.
- `GraphTask`: one execution of a backward pass.
- `GraphRoot`: the synthetic node that injects the user's gradient seed.

The forward pass builds this graph as a side effect. Every differentiable operation creates a node and wires its `next_edges` to the gradient edges of its inputs. The backward pass walks the graph in reverse.

The important design idea is that the graph is not a separate object. It is a set of `Node` objects linked by `intrusive_ptr` from each node to its `next_edges`. A tensor holds one `intrusive_ptr` to the node that produced it. When the tensor dies, the node can die, and the graph is freed from the output side.

## File map

| Path | One line |
| - | - |
| `torch/csrc/autograd/node.h` | `Node`: edges, input metadata, sequence number, topological number, hooks, virtual API |
| `torch/csrc/autograd/edge.h` | `Edge` struct and `std::hash<Edge>` |
| `torch/csrc/autograd/function.h` | `Function` base, `collect_next_edges`, `create_gradient_edge` |
| `torch/csrc/autograd/function.cpp` | `Node` destructor, `release_resources`, `assign_parent`, `metadata`, `forward_op_name` |
| `torch/csrc/autograd/graph_task.h` | `GraphTask`, `ExecInfo`, `GraphTaskGuard` |
| `torch/csrc/autograd/functions/basic_ops.h` | `GraphRoot`, `Error`, `NotImplemented`, `DelayedError`, `UndefinedGrad`, `Identity` |
| `torch/csrc/autograd/functions/basic_ops.cpp` | Their `apply` implementations |
| `torch/csrc/autograd/input_metadata.h` | Shape, dtype, device and stream of one gradient input |
| `torch/csrc/autograd/input_buffer.h` | Per-input accumulation buffer used by the engine |

## How it works, step by step

### Node is a vertex with input slots

A `Node` is an intrusive pointer target, so its lifetime is managed by `intrusive_ptr`. It cannot be copied or moved. Every node has:

- `sequence_nr_`: the order in which the node was created in its thread.
- `next_edges_`: one `Edge` per output of the forward operation. In backward, these are the nodes that will consume this node's output gradients.
- `input_metadata_`: one entry per input gradient. It records shape, dtype, device, whether the input is a nested tensor or a tensor subclass, and the stream.
- `topological_nr_`: the length of the longest path from this node to a leaf.
- `thread_id_`: the thread that created the node.
- `post_hooks_`, `pre_hooks_`, `tensor_pre_hooks_`, `retains_grad_hooks_`: hook lists.

`operator()(variable_list&& inputs)` is the call entry. It wraps `apply()` in a `RecordFunction` when profiler step callbacks exist. It passes the sequence number and the forward thread id, so a profiler can match a backward event to its forward event.

`apply()` is pure virtual. A subclass implements the actual gradient formula.

### Edges and the "next edge" convention

```cpp
struct Edge {
  c10::intrusive_ptr<Node> function;
  uint32_t input_nr;
};
```

`input_nr` is the index of the input slot on `function` that this edge feeds. This is why a node can have several inputs of different shapes, and why `InputMetadata` is stored per input.

The doc comment in `node.h` gives the key rule: when two or more edges from different sources point at the same input of a node, the values are implicitly summed before the node runs. The engine implements this with `InputBuffer`.

`Node::num_outputs()` is `next_edges_.size()`, and `Node::num_inputs()` is `input_metadata_.size()`. Note the inversion: the outputs of a forward function are the inputs of its backward node.

The `input_nr` field is what makes fan-in work:

```mermaid
flowchart LR
    A["a: produced by AddBackward0"] -->|"Edge(AddBackward0, 0)"| S0["input slot 0"]
    B["b: produced by MulBackward0"] -->|"Edge(MulBackward0, 0)"| S0
    C["c: produced by SinBackward0"] -->|"Edge(SinBackward0, 0)"| S1["input slot 1"]
    S0 --> N["NextNode<br/>(2 inputs, 1 output)"]
    S1 --> N
    N -->|"Edge(NextNode, 0)"| D["d"]
```

Slot 0 receives two edges. Before `NextNode::apply` runs, the engine's `InputBuffer` sums the two gradients. Slot 1 receives one edge and is passed through. This is the "implicitly summed" rule in the `node.h` comment, made concrete.

### Building edges from tensors

`function.h` provides:

```cpp
template <typename... Variables>
edge_list collect_next_edges(Variables&&... variables);
```

It walks each variable and calls `impl::gradient_edge(variable)`. Undefined variables get an invalid `Edge`. This is what generated backward code calls at the start of every forward wrapper.

`create_gradient_edge(variable, function)` is the other half. It adds input metadata for the variable to the node, then calls `set_gradient_edge` with `Edge(function, input_nr)`. After this call, the variable's `grad_fn` is the new node.

### Sequence numbers

`at::sequence_number::get_and_increment()` is thread-local. Nodes created one after another in one thread get increasing numbers. The engine's `ReadyQueue` uses the number as a priority: when two tasks are otherwise equal, the task with the higher sequence number runs first. This approximates running the backward pass in the reverse of forward order, which keeps peak memory lower.

`AccumulateGrad` is special. Its sequence number is `UINT64_MAX`, so leaf accumulation is prioritized.

### Topological numbers

`topological_nr_` is the length of the longest path from a node to any leaf. When a node is created with `next_edges`, it sets its number to `max(child.topological_nr + 1)`. The invariant: if there is a path `X -> Y`, then `topo(X) > topo(Y)`. The converse is false, but the number is still useful: if `topo(X) <= topo(Y)`, there is certainly no path from X to Y.

The engine uses this to prune the graph discovery in `compute_dependencies`. With `outputs` (the `inputs=` argument of `backward` or the `inputs` of `grad`), only nodes with `topological_nr >= min_topo_nr` are visited.

The comment warns about a subtle rule: once a node has a parent, its topological number must not change. `topological_nr()` sets `has_parent_ = true`, and `update_topological_nr` asserts `!has_parent_`.

### Hooks on a node

The hook surface is large:

| Hook | Registered by | Runs |
| - | - | - |
| Node pre-hook | `grad_fn.register_prehook` | Before `apply`, with input gradients |
| Node post-hook | `grad_fn.register_hook` | After `apply`, with input and output gradients |
| Tensor pre-hook | `tensor.register_hook` | Before the node that consumes the tensor |
| Retains-grad hook | `tensor.retain_grad()` | Stores the non-leaf gradient in `.grad` |
| Post-accumulate-grad hook | `tensor.register_post_accumulate_grad_hook` | After `.grad` is updated on a leaf |

The engine orders them. The "Hooks ordering" note in `engine.cpp` says tensor pre-hooks run first, then node pre-hooks, then `apply`, then node post-hooks, then the post-accumulate hook on `AccumulateGrad`.

### GraphTask: one backward execution

`GraphTask` is created by `Engine::execute` and shared by every worker thread that participates. Its fields:

| Field | Meaning |
| - | - |
| `outstanding_tasks_` | Atomic count of queued/running node tasks |
| `has_error_` | Set when a node throws; workers stop |
| `keep_graph_` | If false, free saved variables after each node |
| `not_ready_` | Map from node to `InputBuffer` for partially received gradients |
| `dependencies_` | Map from node to the number of inputs still missing |
| `nodes_in_graph_` | Set filled during discovery |
| `graph_roots_` | Root nodes of this task |
| `exec_info_` | Per-node pruning info from `init_to_execute` |
| `captured_vars_` | Gradients captured for `torch.autograd.grad` |
| `thread_locals_` | Saved grad mode and other TLS state |
| `cpu_ready_queue_` | The queue owned by the calling thread |
| `future_result_` | Future completed when the whole task ends |
| `reentrant_depth_` | Nesting depth for reentrant backward |
| `owner_` | Device of the thread that created the task |

`ExecInfo` has a `needed_` flag and optional `captures_`. A capture says "when the gradient for input `i` of this node arrives, copy it to output `j` of the result". `torch.autograd.grad` uses captures to return gradients without accumulating them into `.grad`.

### GraphRoot and other utility nodes

`GraphRoot` is a `Node` with no real backward math:

```cpp
struct GraphRoot : public Node {
  GraphRoot(edge_list functions, variable_list inputs)
      : Node(std::move(functions)), outputs(std::move(inputs)) {}
  variable_list apply(variable_list&&) override { return outputs; }
  variable_list outputs;
};
```

The engine seeds the backward pass by running `GraphRoot`. Its `next_edges` are the gradient edges of the outputs passed to `backward`. Its `apply` returns the seed gradients. If there is exactly one root and compiled autograd is off, the engine skips the dummy node and queues the root directly.

The other utility nodes are:

- `Error`: always throws with a message. Used for ops whose backward is not implemented.
- `NotImplemented`: an `Error` with a standard message.
- `DelayedError`: identity in forward, error in backward. Used by `once_differentiable`.
- `UndefinedGrad`: clones inputs and returns undefined gradients in backward.
- `UndefinedGradBackward`: returns an empty gradient list.
- `Identity`: returns the input gradients unchanged.

### The graph is rebuilt every iteration

A common mistake is to think that PyTorch builds one static graph and reuses it. It does not. The docs state that the graph is recreated from scratch at every iteration. This is what makes arbitrary Python control flow work: what you run is what you differentiate. The cost is that Python overhead is paid on every forward and every backward, which is one reason `torch.compile` exists (section 14).

## Key data structures

| Class | Header | Fields | Role |
| - | - | - | - |
| `Node` | `node.h` | `sequence_nr_`, `next_edges_`, `input_metadata_`, `topological_nr_`, hooks | Vertex of the graph |
| `Edge` | `edge.h` | `function`, `input_nr` | Input slot pointer |
| `Function` | `function.h` | Inherits `Node`; post/pre hooks API | Base for generated and manual backward functions |
| `GraphRoot` | `basic_ops.h` | `outputs` | Seed injector |
| `GraphTask` | `graph_task.h` | dependencies, not_ready, exec_info, captures, queues | One backward run |
| `InputMetadata` | `input_metadata.h` | options, shape, stream, flags | Shape/dtype of one gradient input |
| `InputBuffer` | `input_buffer.h` | `buffer`, ready events/streams | Sums gradients per input slot |

## Pseudocode

```python
# simplified from node.h and engine.cpp

class Node:
    def __init__(self, next_edges):
        self.sequence_nr = next_sequence_number()
        self.next_edges = next_edges
        self.input_metadata = []
        self.topological_nr = 0
        for e in next_edges:
            if e.function is not None:
                self.topological_nr = max(self.topological_nr,
                                          e.function.topological_nr + 1)

    def __call__(self, inputs):
        return self.apply(inputs)   # with profiler guard in the real code

    def add_input_metadata(self, tensor):
        self.input_metadata.append(InputMetadata(tensor))
        return len(self.input_metadata) - 1

# in a generated forward wrapper
next_edges = [gradient_edge(x) for x in [self, other]]
grad_fn = MulBackward0(next_edges)
out = mul_forward(self, other)
set_gradient_edge(out, Edge(grad_fn, 0))
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `retain_graph=True` | `backward` API | Sets `GraphTask.keep_graph_`; saved tensors are not freed |
| `inputs=` | `backward` API | Fills `exec_info`; prunes nodes below `min_topo_nr` |
| `torch.autograd.set_multithreading_enabled` | `grad_mode.py` | Engine may use several device threads |
| `grad_fn.register_hook` | Python | Adds a post-hook to one node |
| `tensor.register_hook` | Python | Adds a tensor pre-hook |
| `torch.autograd.graph.node_creation_hook` | Python | Runs a callback when each node is created |

## How it connects

- Section 01 defines `Edge` producers (`gradient_edge`) and consumers (`set_gradient_edge`).
- Section 03 creates nodes for every native op.
- Section 05 executes the graph using `GraphTask`.
- Section 06 implements the `AccumulateGrad` sink.
- Section 07 maps `Node` to Python objects and custom `Function` classes.
- Section 08 exposes `Node.register_hook` to users.
- Section 12 and 14 consume the same `Node` objects through `make_fx` and compiled autograd.

## Not confirmed

- The precise priority rule when a shutdown task, an empty task and a normal task are all in the queue is readable in `ReadyQueue::CompareNodeTaskTime`, but I did not test it.
- The exact set of generated backward class names changes with every release; the names used here (`MulBackward0`, `AddBackward0`) are standard examples, not a promise.
