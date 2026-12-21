# 05. The engine

> Scope: `torch/csrc/autograd/engine.h`, `engine.cpp`, `graph_task.h`, `input_buffer.h`, `input_buffer.cpp`, `python_engine.cpp`, `dist_engine.cpp` (reference only). Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    B["loss.backward()"] --> EX["Engine::execute"]
    EX --> VAL["validate_outputs"]
    EX --> GT["GraphTask"]
    EX --> CD["compute_dependencies (DFS)"]
    EX --> ITE["init_to_execute (prune)"]
    EX --> Q["ReadyQueue.push(root)"]
    Q --> TM["thread_main (owner + device threads)"]
    TM --> POP["ReadyQueue.pop (priority)"]
    POP --> EF["evaluate_function"]
    EF --> CF["call_function: pre-hooks, Node.apply, post-hooks"]
    CF --> REL["release_variables if keep_graph false"]
    EF --> DIST["for each next_edge: decrement dependency"]
    DIST --> IB["InputBuffer.add (sum gradients)"]
    IB --> READY{"all inputs ready?"}
    READY -->|yes| Q
    READY -->|no| NR["not_ready_ map"]
    EF --> DONE{"outstanding_tasks == 0?"}
    DONE -->|yes| FUT["mark complete, post processing, future_result_"]
    FUT --> RET["return gradients"]
```

The engine is a small work-queue scheduler. Nodes become runnable when their input count reaches zero. Each runnable node is wrapped in a `NodeTask` with an `InputBuffer` that holds and sums its incoming gradients.

## What this part does

Section 03 recorded a graph. This part executes it.

The input is a set of root edges and seed gradients: what the user passed to `backward()` or `grad()`. The output is a list of gradients, either accumulated into leaf `.grad` fields or captured and returned.

The engine must:

- discover which nodes are reachable and count their dependencies;
- prune the graph when only some outputs are requested;
- schedule nodes on one worker thread per device, with a priority order that approximates reverse forward order;
- sum multiple gradient contributions that arrive at the same input slot;
- respect CUDA streams and devices;
- handle reentrant backward calls, where a backward runs inside a backward;
- propagate the first exception and stop cleanly;
- signal completion through a `Future`.

The implementation is `torch::autograd::Engine`, a process-wide singleton. `PythonEngine` overrides a few virtual methods when Python is present, mostly to call saved-variable hooks and node-creation hooks.

## File map

| Path | One line |
| - | - |
| `torch/csrc/autograd/engine.h` | `Engine`, `NodeTask`, `ReadyQueue`, `GraphTask` forward declaration, `MAX_DEPTH` |
| `torch/csrc/autograd/engine.cpp` | The full scheduler: execute, dependency discovery, worker loop, node evaluation |
| `torch/csrc/autograd/graph_task.h` | `GraphTask` and `ExecInfo`: state of one backward run |
| `torch/csrc/autograd/graph_task.cpp` | `init_to_execute`, completion, post processing, exception setting |
| `torch/csrc/autograd/input_buffer.h` | `InputBuffer`: per-slot gradient storage and stream bookkeeping |
| `torch/csrc/autograd/input_buffer.cpp` | `add`, `accumulate`, in-place accumulation optimization, stream sync |
| `torch/csrc/autograd/input_metadata.h` | Shape, dtype, device and stream of one gradient |
| `torch/csrc/autograd/python_engine.cpp` | `PythonEngine`: hooks and exception translation |
| `torch/csrc/autograd/python_engine.h` | Its declaration |
| `torch/csrc/autograd/dist_engine.cpp` | `DistEngine`: runs the engine for distributed autograd |

## How it works, step by step

### Threads and queues

The engine keeps a `ReadyQueue` per device plus one for the CPU. A `ReadyQueue` is a mutex, a condition variable and a `std::priority_queue<NodeTask>`.

The comparator `CompareNodeTaskTime` orders tasks:

1. Shutdown tasks first.
2. Tasks with no function (empty tasks) next.
3. Lower reentrant depth before higher.
4. For equal depth, higher `sequence_nr` first.

The sequence number comes from the thread-local counter in section 02. Higher means created later in the forward pass, so it runs earlier in backward. That is close to reverse order of the forward pass, which tends to free memory sooner.

There is one worker thread per device queue. The thread that calls `backward()` becomes the CPU worker for the duration of that graph task. `worker_device` is a thread-local integer: `NO_DEVICE` (-2) outside a backward, `CPU_DEVICE` (-1) while driving one, or a device index.

### Engine::execute

`Engine::execute` is the entry point. Its signature:

```cpp
variable_list Engine::execute(
    const edge_list& root_edges,
    const variable_list& inputs,
    bool keep_graph,
    bool create_graph,
    bool accumulate_grad,
    const edge_list& outputs,
    bool disallow_implicit_grad_accumulation);
```

Its steps:

1. `validate_outputs` checks the seed gradients against the root edges: shape, dtype, device, and that they are not undefined where a gradient is required.
2. If `accumulate_grad && create_graph`, warn once about the reference cycle between a parameter and its gradient.
3. Load `the_compiled_autograd`. If compiled autograd is active, hand the graph to it and return (section 14).
4. `init_local_ready_queue()` creates or reuses a thread-local `ReadyQueue`.
5. Build the `GraphTask` with `keep_graph`, `grad_mode = create_graph`, `reentrant_depth`, the CPU queue and the root nodes.
6. If there is exactly one root and compiled autograd is off, skip the dummy `GraphRoot` node. Otherwise create a `GraphRoot` that owns the seed gradients.
7. `compute_min_topological_nr(outputs)` and `compute_dependencies(...)`.
8. If `outputs` is not empty, `init_to_execute(...)` builds `exec_info_`.
9. `execute_with_graph_task(...)`.
10. Wait on `future_result_`, replay collected warnings, return the gradients.

The `create_graph` flag is passed to the `GraphTask` as `grad_mode`. During backward, the worker sets that grad mode, so backward ops themselves can be recorded. This is what makes higher-order gradients (double backward) work.

### compute_dependencies

The graph is walked with an explicit stack:

```cpp
std::vector<Node*> queue{root};
while (!queue.empty()) {
  auto fn = queue.back();
  queue.pop_back();
  if (fn->topological_nr() < min_topo_nr) continue;
  for (const auto& edge : fn->next_edges()) {
    if (auto next_ptr = edge.function.get()) {
      dependencies[next_ptr] += 1;
      const bool was_inserted = task.nodes_in_graph_.insert(next_ptr).second;
      if (was_inserted) queue.push_back(next_ptr);
    }
  }
}
```

`dependencies_[node]` is the number of incoming edges that will deliver a gradient. A node runs when the count reaches zero.

`min_topo_nr` pruning uses the topological number from section 02. A node below the minimum cannot contribute to the requested outputs, so it is skipped.

### init_to_execute

When `outputs` is not empty, only the paths that lead to those outputs are needed. `GraphTask::init_to_execute` walks the graph from the root and marks `ExecInfo::needed_` for nodes on a needed path.

It also fills captures. A capture says: when input `i` of this node receives a gradient, copy it to output `j` of the result. `torch.autograd.grad` uses this to return gradients without accumulating them into `.grad`. `ExecInfo::should_execute()` is `needed_ || captures_`.

### execute_with_graph_task and thread_main

`execute_with_graph_task`:

- starts the device thread pool on first use;
- locks the graph task mutex;
- pushes the root `NodeTask`;
- if the caller is not already inside a backward, sets `worker_device = CPU_DEVICE`, records `owner_`, unlocks and calls `thread_main(graph_task)` on the caller's thread;
- if the caller is already inside a backward (reentrant), it pushes the task and either runs `thread_main` itself (depth below the limit) or hands the task to a new thread from the pool (`add_thread_pool_task`).

`thread_main` is the worker loop:

```cpp
while (graph_task == nullptr || !graph_task->future_result_->completed()) {
  NodeTask task = local_ready_queue->pop();
  if (task.isShutdownTask_) break;
  auto local_graph_task = task.base_.lock();
  if (!local_graph_task) continue;
  set_device(worker_device);
  if (task.fn_ && !local_graph_task->has_error_) {
    at::ThreadLocalStateGuard tls_guard(local_graph_task->thread_locals_);
    GraphTaskGuard guard(local_graph_task);
    NodeGuard ndguard(task.fn_);
    evaluate_function(local_graph_task, task.fn_.get(), task.inputs_, ...);
  }
  --local_graph_task->outstanding_tasks_;
  if (local_graph_task->completed()) {
    local_graph_task->mark_as_completed_and_run_post_processing();
    // wake the owner queue
  }
}
```

Two guards deserve a note. `ThreadLocalStateGuard` restores the autograd TLS flags that were captured when the `GraphTask` was created, so grad mode inside backward matches `create_graph` regardless of what the forward thread did later. `GraphTaskGuard` sets `current_graph_task`, which hooks and reentrant calls read.

The worker loop and one node, in time order:

```mermaid
sequenceDiagram
    participant Q as ReadyQueue
    participant T as worker thread
    participant IB as InputBuffer
    participant F as Node
    participant NX as next nodes
    T->>Q: pop() NodeTask
    Q-->>T: fn + inputs
    T->>F: evaluate_function
    F->>F: stream guard, wait for producer events
    F->>F: tensor pre-hooks, node pre-hooks
    F->>F: will_release_variables()
    F->>F: apply(inputs)
    F->>F: post-hooks, output validation
    F->>F: release_variables() if !keep_graph
    loop each output i
        F->>NX: next_edge(i)
        NX->>IB: add(pos, grad)
        IB->>IB: sum if slot already filled
        IB-->>NX: buffer complete?
        NX->>Q: push NodeTask when dependencies hit 0
    end
    T->>Q: outstanding_tasks -= 1
    Q-->>T: shutdown task when done
```

### evaluate_function

This is where one node actually runs. The steps in order:

1. **Stream guard.** Take the node's stream, or the consumer stream cached by `InputBuffer::add`, and set it for the duration.
2. **Wait for inputs.** For each accelerator input, if the producer stream differs from the consumer stream, make the consumer wait on the recorded event.
3. **Pruning and captures.** If `exec_info_` is not empty, read this node's `ExecInfo`. If it is not needed, still run tensor pre-hooks (once), then return. For each capture, copy the input gradient into `captured_vars_`.
4. **`call_function`.** This runs tensor pre-hooks, node pre-hooks, `will_release_variables`, `apply`, output validation, and node post-hooks.
5. **Release.** If `keep_graph_` is false, call `release_variables()` (section 04).
6. **Anomaly check.** In anomaly mode with `check_nan`, scan every output for NaN and throw if one is found.
7. **Distribute outputs.** For each output `i`, take `next = fn.next_edge(i)`. If it is valid, decrement `dependencies_[next.function]`. When it reaches zero, the node is ready. Add the output to that node's `InputBuffer` (create it if needed) and push a `NodeTask` when ready.

The distribute step is under `graph_task->mutex_`. The buffer map `not_ready_` holds partially filled buffers.

### InputBuffer: summing gradients

A node with several consumers receives several gradients at the same input slot. `InputBuffer::add(pos, var, producer_stream, consumer_stream, fn)` handles them:

- Undefined gradients are dropped.
- If the slot is empty, the gradient is moved in. No addition is needed.
- If the slot is filled, `accumulate` sums the old and new values.

`accumulate` has a fast path. When grad mode is off, the buffer holds the last reference to both tensors, the tensor is dense and non-overlapping, and it is not a tensor subclass, it writes in place: `old_var.add_(var)`. Otherwise it computes `old_var + var`. The in-place path avoids an allocation per addition, which matters because gradient summation is one of the most frequent operations in backward.

The class also tracks ready events and streams per slot, so that a consumer on another stream waits for its inputs. Section "Streaming backwards" in `engine.cpp` explains the rules: backward ops run on the forward stream, and `InputBuffer` is where that synchronization is enforced.

### Reentrant backward

A backward can start inside a backward. Example: checkpointing, where the forward is recomputed during backward, or a custom `Function` that calls `torch.autograd.grad` in its `backward`.

The problem: the calling thread is a worker of the outer graph task. If it blocks waiting for the inner task, the outer queue may have no worker left, and both deadlock.

The solution in `Note [Reentrant backwards]`:

- The current thread runs the inner `thread_main` itself, up to a depth limit.
- `MAX_DEPTH` is 60. It comes from TSAN's limit of about 65 held locks per thread, and every custom C++ `Node` holds a mutex.
- Past the limit, the task is handed to a new thread from the pool.
- Reentrant tasks have a higher `reentrant_depth_`, and the queue runs lower depths first.

### Errors, completion and post processing

A node that throws is caught in `thread_main`. `GraphTask::set_exception` stores the exception on the future and sets `has_error_`, which makes other workers skip remaining tasks. `Engine::execute` rethrows when it waits on the future.

Completion uses `outstanding_tasks_`, an atomic counter incremented on every push and decremented after every task. When it reaches zero, `mark_as_completed_and_run_post_processing` runs:

- final callbacks (including Python-side callbacks from `queue_callback`);
- stream synchronization between the caller's current streams and the leaf streams;
- `future_result_->markCompleted(...)` with the captured gradients or the accumulated result.

`GraphTask::completed()` checks both `outstanding_tasks_ == 0` and `!has_error_` in the usual case.

### PythonEngine

`PythonEngine` overrides:

- `execute`, to assert that the GIL is not held and to convert `python_error` back into a Python exception;
- `get_default_saved_variable_hooks()`, returning the current `saved_tensors_hooks` pair (section 04);
- `get_node_creation_hooks()`, returning the registered `node_creation_hook` callbacks.

The GIL assertion matters. The engine runs user C++ and ATen kernels without the GIL, and Python hooks acquire it only when they need it.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `Engine` | `engine.h` | `device_ready_queues_`, `max_recursion_depth_`, `worker_device`, `current_graph_task` | The scheduler singleton |
| `ReadyQueue` | `engine.h` | `heap_`, `mutex_`, `not_empty_` | Priority queue per device |
| `NodeTask` | `engine.h` | `base_` (weak GraphTask), `fn_`, `inputs_`, `isShutdownTask_` | One runnable node |
| `GraphTask` | `graph_task.h` | `outstanding_tasks_`, `has_error_`, `keep_graph_`, `not_ready_`, `dependencies_`, `exec_info_`, `captured_vars_`, `thread_locals_`, `future_result_`, `reentrant_depth_`, `owner_` | One backward run |
| `ExecInfo` | `graph_task.h` | `needed_`, `captures_` | Per-node pruning and capture |
| `Capture` | `graph_task.h` | `input_idx_`, `output_idx_`, hooks | Copy one gradient to the result |
| `InputBuffer` | `input_buffer.h` | `buffer`, `ready_events`, `ready_streams`, `opt_accum_streams` | Sums gradients per input slot |
| `InputMetadata` | `input_metadata.h` | options, shape, stream, flags | Shape and dtype of one gradient |

## Pseudocode

```python
# simplified from engine.cpp

def execute(root_edges, inputs, keep_graph, create_graph, accumulate_grad, outputs):
    validate_outputs(root_edges, inputs)
    queue = local_ready_queue()
    task = GraphTask(keep_graph, create_graph, depth(), queue, roots)
    root = root_edges[0].function if len(root_edges) == 1 else GraphRoot(root_edges, inputs)
    compute_dependencies(root, task, min_topo_nr(outputs))
    if outputs:
        task.init_to_execute(root, outputs, accumulate_grad)
    execute_with_graph_task(task, root, InputBuffer(inputs))
    task.future_result.wait()
    return task.future_result.value()

def compute_dependencies(root, task, min_topo_nr):
    stack = [root]
    while stack:
        fn = stack.pop()
        if fn.topological_nr < min_topo_nr:
            continue
        for edge in fn.next_edges:
            if edge.function:
                task.dependencies[edge.function] += 1
                if task.nodes_in_graph.insert(edge.function):
                    stack.append(edge.function)

def evaluate_function(task, node, inputs, cpu_queue):
    with stream_guard(node.stream):
        wait_for_ready_events(inputs)
        info = task.exec_info.get(node)
        if info and not info.needed:
            return
        for capture in info.captures if info else []:
            task.captured_vars[capture.output_idx] = inputs.buffer[capture.input_idx]
        outputs = call_function(task, node, inputs)
        if not task.keep_graph:
            node.release_variables()
        with task.mutex:
            for i, out in enumerate(outputs):
                nxt = node.next_edge(i)
                if not nxt.is_valid():
                    continue
                task.dependencies[nxt.function] -= 1
                ready = task.dependencies[nxt.function] == 0
                buf = task.not_ready.pop(nxt.function, None) or InputBuffer(nxt.function.num_inputs)
                buf.add(nxt.input_nr, out, node.stream, nxt.function.stream, nxt.function)
                if ready:
                    queue_for(nxt.function.device).push(NodeTask(task, nxt.function, buf))
                else:
                    task.not_ready[nxt.function] = buf
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `retain_graph=True` | `backward` / `grad` | Sets `GraphTask.keep_graph_`; saved variables stay |
| `inputs=` | `backward` | Non-empty `exec_info_`; prunes to needed paths |
| `create_graph=True` | `backward` / `grad` | Grad mode during backward; records the backward ops |
| `torch.autograd.set_multithreading_enabled(bool)` | `grad_mode.py` | Allows or forbids extra device threads |
| `torch.autograd.set_detect_anomaly(bool)` | `anomaly_mode.h` | Adds forward backtraces and NaN checks |
| `disallow_implicit_grad_accumulation=True` | `backward` | Raises instead of summing two gradients into one slot |
| `TORCH_AUTOGRAD_SHUTDOWN_WAIT_LIMIT` | `engine.cpp` | Seconds to wait for workers at shutdown |
| `max_recursion_depth_` | `Engine` field, 60 by default | Depth before a reentrant backward uses a new thread |

## How it connects

- Section 02 defines `Node`, `Edge`, `GraphRoot` and `GraphTask`'s dependencies on them.
- Section 03 records the nodes that this engine runs.
- Section 04 supplies `release_variables` and the version checks.
- Section 06 is the leaf node that the engine reaches at the end of every path.
- Section 07 wraps the engine for Python and custom `Function`s.
- Section 08 exposes hooks, anomaly mode and the profiler integration.
- Section 13 and 14 reuse the same engine, either with saved nodes or with a compiled backward.
- `DistEngine` in `dist_engine.cpp` runs one graph task per worker in distributed autograd.

## Not confirmed

- I did not run the engine; the priority order and reentrant behavior are read from the code and its notes.
- The exact thread-pool size logic is in `Engine::start_device_threads`, which I read only partially.
- The claim about `ThreadLocalStateGuard` restoring grad mode relies on the comment in `thread_main`; I did not trace every field of `ThreadLocalState`.
- Stream semantics on CUDA are described from the notes in `engine.cpp`; I could not test them on this CPU-only machine.
