# 05. The execution loop: supersteps, tick and after_tick

> Scope: `libs/langgraph/langgraph/pregel/_loop.py`, `_algo.py`, `_executor.py`, `_utils.py`, and the `stream()` driver in `main.py`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
sequenceDiagram
    participant Caller
    participant PL as PregelLoop
    participant Runner as PregelRunner
    participant Saver as Checkpointer
    Caller->>PL: __enter__(): load checkpoint, channels, input checkpoint
    loop while loop.tick()
        PL->>PL: prepare_next_tasks(checkpoint, pending writes)
        PL->>Runner: tick(tasks without writes)
        Runner-->>PL: put_writes(task_id, writes)
        PL->>PL: after_tick(): apply_writes(channels)
        PL->>Saver: _put_checkpoint({source: loop})
    end
    PL-->>Caller: status done / out_of_steps / draining
```

## What this part does

This is the engine. It runs a graph in **supersteps**, the Bulk Synchronous Parallel model LangGraph inherits from Google's Pregel: in each step, tasks read a fixed snapshot of channels, run concurrently, and their writes are applied only at the boundary between steps. Channels are immutable for the duration of a step.

`PregelLoop` is the bookkeeper of one run. `PregelRunner` executes the tasks. `Pregel.stream()` drives both in a `while` loop.

## File map

| Path | Lines | What it does |
|---|---|---|
| `pregel/_loop.py` | 2272 | `PregelLoop` (shared), `SyncPregelLoop`, `AsyncPregelLoop`: checkpoint loading, task preparation, write application, checkpoint saving, interrupts, drain. |
| `pregel/_algo.py` | 1475 | `prepare_next_tasks`, `prepare_single_task`, `apply_writes`, `PregelTask` / `PregelExecutableTask`, `PregelScratchpad`, `should_interrupt`, task-id hashing. |
| `pregel/_executor.py` | 233 | `BackgroundExecutor` (thread pool that can be re-entered) and `AsyncBackgroundExecutor` (asyncio equivalent). |
| `pregel/_utils.py` | 221 | Version helpers: `get_new_channel_versions`, `increment`, `prefix`, `gather_with_cancel`, `validate_timeout_supported`, `find_subgraph_pregel`. |
| `pregel/_io.py` | 174 | `map_input`, `map_output_values`, `map_output_updates`, `read_channels`, `SingleChannelOutput`. |

## How it works, step by step

### Entering the loop

`SyncPregelLoop.__enter__` sets up one run:

1. Resolve the config (`ensure_config`), pick the checkpointer, store, cache, thread id.
2. Load the latest checkpoint for `(thread_id, checkpoint_ns)` from the saver, or an addressed one when `CONFIG_KEY_CHECKPOINT_ID` is set. `None` means a fresh run: an `empty_checkpoint()` is used.
3. Build channels from the checkpoint (`channels_from_checkpoint`), which also replays `DeltaChannel` history (§08).
4. Set `step = checkpoint["metadata"]["step"] + 1`, `stop = step + recursion_limit + 1`.
5. Load the pending writes for that checkpoint (the write log of a run that stopped).
6. `_first(input_keys, updated_channels)` maps the caller's input into channel writes:
   - a dict is mapped through `map_input` to input channels,
   - `Command` is unwrapped (`goto`, `update`, `resume`),
   - `input=None` with a checkpoint means resume,
   - it computes `is_resuming` (re-run interrupted tasks) and `is_replaying` (re-run tasks whose writes were lost),
   - it saves the input checkpoint (`source: "input"`).

### tick(): prepare the step

`tick()` returns `False` when the run is over. Otherwise:

1. `_prepare_tasks_and_emit_checkpoint()` calls `prepare_next_tasks(...)` (§06) with the current checkpoint, pending writes, channels, step and stop. This fills `self.tasks`.
2. If there are no tasks, `status = "done"` and the loop ends.
3. If the step limit is passed, `status = "out_of_steps"` and the loop ends (the caller raises `GraphRecursionError`).
4. If pending writes from a previous run exist, they are reapplied to tasks that already succeeded, and error handlers are resumed if applicable.
5. `interrupt_before` is checked with `should_interrupt`. A hit raises `GraphInterrupt`.
6. A pending drain request sets `status = "draining"` and stops.
7. Debug/`tasks` events are emitted.

### Running the step

Back in `Pregel.stream`:

```python
while loop.tick():
    for task in loop.match_cached_writes():
        loop.put_writes(task.id, task.writes, cached=True)
    for _ in runner.tick([t for t in loop.tasks.values() if not t.writes], ...):
        yield from _output(...)          # stream parts as they arrive
    loop.after_tick()
    if durability_ == "sync":
        loop._put_checkpoint_fut.result()
```

`runner.tick` runs the tasks concurrently and calls `loop.put_writes` as each finishes (§06).

### put_writes(): the write log

`put_writes(task_id, writes)` appends `(task_id, channel, value)` to `checkpoint_pending_writes` and, unless durability is `"exit"`, persists them with the saver's `put_writes(checkpoint_config, task_id, writes, task_path=...)`. Writes to untracked channels are stripped. This log is what makes a crashed run resumable: a task whose writes are all there is not run again.

### after_tick(): apply and save

`after_tick()` closes the superstep:

1. `apply_writes(checkpoint, channels, tasks, get_next_version, trigger_to_nodes)` updates channels (§03): it records `versions_seen`, consumes read channels, groups writes by channel, calls `update`, notifies untouched channels, and calls `finish()` when nothing can trigger another step. It returns the set of updated channels.
2. If an output channel changed, emit a `values` part.
3. Clear the pending writes and reset `is_replaying`.
4. `_put_checkpoint({"source": "loop"})` builds the next checkpoint from the live channels (`create_checkpoint`, §08) and calls the saver's `put`, asynchronously when durability is `"async"` (the default).
5. `interrupt_after` is checked. A hit prepares the checkpoint and raises `GraphInterrupt`.
6. `CONFIG_KEY_RESUMING` is popped from the config.

### Leaving

`__exit__` → `_suppress_interrupt`:

- With `durability == "exit"` (and a top graph, or a nested one that errored or keeps its own checkpoints), it saves the final checkpoint and pending writes.
- A `GraphInterrupt` in the top graph is **suppressed**: the exception is swallowed so the caller sees a normal end of stream, and the interrupt values are emitted as an `__interrupt__` output part. In a subgraph it propagates to the parent.
- Other exceptions propagate.

### Status

`loop.status` is one of `done`, `out_of_steps`, `draining`, `interrupt_before`, `interrupt_after`. `stream()` maps `out_of_steps` to `GraphRecursionError`, `draining` to `GraphDrained`, and returns `loop.output` otherwise.

## Key data structures

```text
PregelLoop
  input, config, checkpointer, store, cache, nodes, specs, managed
  output_keys, input_keys, stream_keys
  interrupt_before / interrupt_after : All | Sequence[str]
  durability        : "sync" | "async" | "exit"
  trigger_to_nodes  : Mapping[str, Sequence[str]]
  retry_policy, cache_policy
  step, stop        : int
  checkpoint        : Checkpoint
  checkpoint_id, checkpoint_ns, checkpoint_config, checkpoint_metadata
  channels          : dict[str, BaseChannel]
  tasks             : dict[str, PregelExecutableTask]
  updated_channels  : set[str] | None
  checkpoint_pending_writes : list[tuple[str, str, Any]]
  status            : str | None
  is_nested, is_resuming, is_replaying

PregelExecutableTask
  name, input, proc, writes, config, triggers, id, path, writers, ...
```

## Pseudocode

```python
# the entire runtime, compressed
def stream(self, input, config, stream_mode, durability, ...):
    config = ensure_config(self.config, config)
    stream = SyncQueue()
    with SyncPregelLoop(
        input, stream=StreamProtocol(stream.put, stream_modes), config=config,
        checkpointer=checkpointer, nodes=self.nodes, specs=self.channels,
        output_keys=output_keys, input_keys=self.input_channels,
        interrupt_before=..., interrupt_after=..., durability=durability,
        trigger_to_nodes=self.trigger_to_nodes,
    ) as loop:
        runner = PregelRunner(submit=loop.submit, put_writes=loop.put_writes, ...)
        while loop.tick():
            for task in loop.match_cached_writes():
                loop.put_writes(task.id, task.writes, cached=True)
            for _ in runner.tick([t for t in loop.tasks.values() if not t.writes]):
                yield from output_parts(stream)
            loop.after_tick()
            if durability == "sync":
                loop._put_checkpoint_fut.result()
        yield from output_parts(stream)

    if loop.status == "out_of_steps":
        raise GraphRecursionError(...)
    elif loop.status == "draining":
        raise GraphDrained(...)
    return loop.output
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `recursion_limit` | config | Max supersteps; `stop = step + recursion_limit + 1`. |
| `durability` | `stream(...)` | `"sync"` (save before next step), `"async"` (default, save in background), `"exit"` (save only at the end). |
| `interrupt_before`, `interrupt_after` | `stream(...)` / `compile(...)` | Pause points, by node name or `"*"`. |
| `step_timeout` | `Pregel(...)` | Timeout per superstep; `ainvoke`/`astream` only. |
| `subgraphs` | `stream(...)` | Stream nested namespaces. |
| `control` | `stream(...)` | `RunControl` for cooperative drain. |
| `checkpoint_during` | `stream(...)` | Deprecated alias for `durability`. |

## How it connects

- §03: `apply_writes` is the channel update cycle.
- §04: the loop is built from the `Pregel` object's `nodes`, `channels` and `trigger_to_nodes`.
- §06: `runner.tick` executes what `tick` prepared, and `put_writes` records it.
- §07: retry, cache and timeout policies are attached to each task.
- §08: `__enter__` loads a checkpoint; `after_tick` saves one.
- §09: `GraphInterrupt` from a task or a breakpoint ends the loop and is suppressed at the top.
- §10: every `_emit` call is a stream part on the queue.

## Not confirmed

- Exact drain semantics (cooperative shutdown via `RunControl`) are documented from the code paths in `tick` and `_suppress_interrupt`, not from a live drain.
- `_executor.py`'s re-entrant thread pool behaviour was read but not stress-tested.
