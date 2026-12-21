# 06. Tasks and the runner: who runs, and where

> Scope: `libs/langgraph/langgraph/pregel/_algo.py` (task preparation), `_runner.py`, `_executor.py`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    subgraph PREP["prepare_next_tasks (one step)"]
        S["Send packets in __pregel_tasks"] --> PUSH["PUSH tasks"]
        T["trigger_to_nodes + updated channels"] --> PULL["PULL tasks (nodes)"]
        PUSH --> PS["prepare_single_task"]
        PULL --> PS
        PS --> PET["PregelExecutableTask<br/>id, input, proc, writes, config, triggers, writers"]
    end
    PET --> RUN["PregelRunner.tick (thread pool / asyncio)"]
    RUN -->|"task done"| COMMIT["commit(): put_writes(task.id, task.writes)"]
    RUN -->|"task failed"| ERR{"GraphBubbleUp?"}
    ERR -->|"interrupt / drain"| PANIC["_panic_or_proceed<br/>re-raise combined at the end"]
    ERR -->|"real error"| HANDLER{"node error handler?"}
    HANDLER -->|"yes"| HT["schedule handler task"]
    HANDLER -->|"no"| PANIC
    COMMIT --> DONE["loop.after_tick()"]
```

## What this part does

Two jobs live here:

1. **Decide what runs next.** `prepare_next_tasks` turns the checkpoint plus the pending write log into a set of `PregelExecutableTask`s: `Send` packets become PUSH tasks, and nodes whose trigger channels changed become PULL tasks.
2. **Run them.** `PregelRunner.tick` submits them concurrently, yields to the caller whenever there is stream output, commits each task's writes as it finishes, routes failures, and either re-raises or continues.

## File map

| Path | Lines | What it does |
|---|---|---|
| `pregel/_algo.py` | 1475 | `prepare_next_tasks`, `prepare_single_task`, `prepare_push_task_send`, `prepare_push_task_functional`, `prepare_node_error_handler_task`, `_triggers`, `_scratchpad`, `_proc_input`, task-id hashing (`_xxhash_str`, `_uuid5_str`), `apply_writes`, `should_interrupt`. |
| `pregel/_runner.py` | 973 | `PregelRunner.tick` / `atick`, `commit`, `FuturesDict`, `_panic_or_proceed`, `_should_stop_others`, `_call` / `_acall` (the `Call` primitive used by `@task`). |
| `pregel/_executor.py` | 233 | `BackgroundExecutor`: a thread pool whose `submit` can be called from inside its own workers (re-entrant). `AsyncBackgroundExecutor` is the asyncio version. |
| `pregel/_task_status.py` | 129 | `read_task_statuses`: per-task status derived from the pending write log (used by `get_state`). |

## How it works, step by step

### prepare_next_tasks

Inputs: `checkpoint`, `pending_writes`, `processes` (nodes), `channels`, `managed`, `config`, `step`, `stop`, and flags.

1. `checkpoint_id_bytes = unhexlify(checkpoint["id"])`, `null_version = checkpoint_null_version(checkpoint)`.
2. **PUSH**: the `__pregel_tasks` channel (a `Topic` of `Send`) is read from the checkpoint; each `Send` packet is a `(PUSH, packet)` task path. A `Call` packet (from `@task` inside a node) becomes a functional PUSH task. These are prepared first.
3. **PULL**: choose candidates.
   - With `updated_channels` and `trigger_to_nodes`, candidates are exactly the nodes triggered by channels updated last step, sorted for determinism.
   - Otherwise every node is a candidate (nothing has run yet, or the optimization is off).
4. `prepare_single_task((PULL, name), ...)` returns `None` when the node is not triggered, so unselected candidates cost little.
5. Tasks are collected into a dict keyed by id: duplicates (a PUSH and a PULL producing the same id) collapse.

### prepare_single_task

For a PULL task `(PULL, name)`:

1. `proc = processes[name]`. If `_triggers(channels, channel_versions, versions_seen[name], null_version, proc)` is false, return `None`.
2. `triggers = tuple(sorted(proc.triggers))`.
3. Build the task namespace `f"{parent_ns}{NS_SEP}{name}"` and the **task id**: `task_id_func(checkpoint_id_bytes, checkpoint_ns, str(step), name, PULL, *triggers)` where `task_id_func` is `xxhash.xxh3_128_hexdigest` for checkpoint v>1 and `uuid5` for v1. Deterministic ids are what let a resumed run recognise a task whose writes are already stored.
4. `task_checkpoint_ns = f"{checkpoint_ns}{NS_END}{task_id}"` and `scratchpad = _scratchpad(...)`: it carries `step`, `stop`, atomic counters (`call_counter`, `interrupt_counter`, `subgraph_counter`), the resume map and `get_null_resume`.
5. `val = _proc_input(proc, managed, channels, for_execution, input_cache, scratchpad)`: read the node's input channels into a value (single channel value or a dict).
6. For execution, build the config for the task: metadata (`langgraph_step`, `langgraph_node`, `langgraph_triggers`, `langgraph_path`, `langgraph_checkpoint_ns`), callbacks (a child run manager `graph:step:<n>`), and configurable keys:
   - `CONFIG_KEY_TASK_ID`
   - `CONFIG_KEY_SEND = writes.extend` (the node's writer)
   - `CONFIG_KEY_READ = partial(local_read, scratchpad, channels, managed, PregelTaskWrites(...))`
   - `CONFIG_KEY_SCRATCHPAD`
   - `CONFIG_KEY_RUNTIME` (with `execution_info`: checkpoint id, namespace, task id, thread id, run id)
   - `CONFIG_KEY_CHECKPOINT_NS`, `CONFIG_KEY_CHECKPOINT_MAP`, `CONFIG_KEY_CHECKPOINTER`
7. If a cache policy applies, compute the `CacheKey` from the input and the node identifier.
8. Return `PregelExecutableTask(name, input, node, writes, config, triggers, retry_policy, cache_key, id, path, writers, subgraphs, timeout)`.

### PUSH tasks

- `prepare_push_task_send`: a `Send(node, arg)` runs `node` with `arg` instead of the state read from channels; its input is `arg`, its triggers are `(PUSH,)`.
- `prepare_push_task_functional`: a `Call` from `@task` gets its own task with the function and arguments, and the result is written as `(RETURN, value)`.

### The runner

`PregelRunner` holds weak references to the loop's `submit` and `put_writes`, the node error-handler map, and a `schedule_error_handler` callback.

`tick(tasks)` is a **generator**. Each `yield` hands control back to `stream()` so it can flush stream parts:

1. Fast path: zero tasks → return.
2. Fast path: one task, no timeout, no waiter → run it inline (`run_with_retry`), commit, handle exceptions.
3. Otherwise create a `FuturesDict` (futures → tasks, with a done callback), add the stream waiter future if streaming, submit each task to the executor with `run_with_retry`, then wait for `FIRST_COMPLETED` in a loop, yielding after each batch.
4. On a real failure, `_should_stop_others` cancels the remaining tasks.
5. `_panic_or_proceed` at the end: cancel in-flight tasks, collect `GraphInterrupt`s and raise them combined (`GraphInterrupt(tuple(...))`), raise `GraphDrained` if a drain was seen, otherwise re-raise the first real exception.

`atick` is the same with `asyncio` and `arun_with_retry`.

### commit

When a task's future completes, `commit(task, exception)` records the outcome in the write log:

- success: append `(NO_WRITES, None)` if the only writes were control writes, then `put_writes(task.id, task.writes)`;
- `GraphInterrupt`: write `(INTERRUPT, args)` plus any `RESUME` writes;
- other exception: append `(ERROR, exc)`, plus `(ERROR_SOURCE_NODE, name)` if an error handler will handle it, then `put_writes`;
- `GraphBubbleUp` (drain): nothing is written here; it is raised at the end.

## Key data structures

```text
PregelTask
  id, name, path

PregelExecutableTask
  name        : str
  input       : Any
  proc        : Runnable
  writes      : deque[tuple[str, Any]]        # filled by CONFIG_KEY_SEND
  config      : RunnableConfig
  triggers    : tuple[str, ...]
  retry_policy: Sequence[RetryPolicy]
  cache_key   : CacheKey | None
  id          : str
  path        : tuple[str | int | tuple, ...]
  writers     : Sequence[Runnable]
  subgraphs   : Sequence[PregelProtocol]
  timeout     : TimeoutPolicy | None

PregelScratchpad
  step, stop
  call_counter, interrupt_counter, subgraph_counter : LazyAtomicCounter
  get_null_resume(consume), resume : list[Any]
```

## Pseudocode

```python
def prepare_next_tasks(checkpoint, pending_writes, processes, channels, managed, config, step, stop, *):
    tasks = []
    for packet in checkpoint["channel_values"].get(TASKS, ()):
        tasks.append(prepare_single_task((PUSH, packet), None, ...))
    candidates = triggered_nodes(updated_channels, trigger_to_nodes) or processes.keys()
    for name in sorted(candidates):
        if task := prepare_single_task((PULL, name), None, ...):
            tasks.append(task)
    return {t.id: t for t in tasks}


def tick(tasks):
    yield                                     # let the caller flush
    for task in tasks:
        fut = submit(run_with_retry, task)
        futures[fut] = task                   # done callback -> commit
    while futures:
        done, inflight = wait(futures, FIRST_COMPLETED)
        if failed(done):
            break
        yield                                 # stream parts for finished tasks
    panic_or_proceed(futures)                 # cancels the rest, re-raises
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `retry_policy` | node / graph | Per-task retry on failure (§07). |
| `cache_policy` | node / graph | Cache key and TTL for a task's writes (§07). |
| `timeout` | node / `step_timeout` | Per-attempt or per-step timeout; async only for steps. |
| `error_handler` | node | Route this node's exceptions to a handler task instead of failing. |
| `max_concurrency` | config | Caps how many tasks the executor runs at once. |
| `trigger_to_nodes` | `Pregel(...)` | Enables the candidate-narrowing optimization. |

## How it connects

- §05: `tick()` calls `prepare_next_tasks`; `after_tick()` consumes the writes the runner committed.
- §04: `PregelNode` fields (`triggers`, `channels`, `writers`, `bound`) are what a task is built from.
- §07: retry, cache and timeout wrapping happens around each task in the runner.
- §09: interrupts are raised inside tasks and collected by `_panic_or_proceed`; their writes are saved by `commit`.
- §11: `@task` calls become `Call` PUSH tasks.

## Not confirmed

- Thread-pool sizing and re-entrancy of `BackgroundExecutor` were read, not stress-tested.
- The exact ordering guarantees between tasks in one step are only "concurrent"; this guide does not claim more.
