# 09. Interrupts and resuming: pausing inside a node

> Scope: `libs/langgraph/langgraph/types.py` (`interrupt`, `Command`, `Interrupt`), `errors.py` (`GraphInterrupt`), `pregel/_loop.py` (`_first`, `_suppress_interrupt`, `_pending_interrupts`), `pregel/_task_status.py`, `_io.py` (`map_command`). Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
sequenceDiagram
    participant Node
    participant PL
    participant Saver
    participant Client
    Node->>Node: interrupt("age?")
    Node-->>PL: raise GraphInterrupt((Interrupt(id=..., value="age?"),))
    PL->>Saver: put_writes(task, [("__interrupt__", (...))])
    PL->>Saver: checkpoint
    PL-->>Client: __interrupt__ stream part, run ends normally
    Client->>PL: invoke(Command(resume="42"), same thread_id)
    PL->>PL: _first(): map_command -> ("__resume__", "42") on the task
    PL->>Node: re-run the node from its start
    Node->>Node: interrupt("age?") returns "42"
    Node-->>PL: normal writes, run continues
```

## What this part does

An interrupt stops a node in the middle of its work, saves the graph, and lets a human (or another process) answer before the node runs again. It is built on three things:

- `interrupt(value)` raises a special exception the first time it is called in a task.
- The exception is caught by the runner, and the interrupt payload is stored as a write.
- A later `Command(resume=...)` puts the answer into the write log, and the node is **re-executed from its start**; this time `interrupt()` returns the answer instead of raising.

Because the node restarts, everything before the `interrupt()` call runs again. That is the contract to design around (keep side effects after the interrupt, or make them idempotent).

## File map

| Path | Lines | What it does |
|---|---|---|
| `types.py` | 1171 | `interrupt()`, `Interrupt`, `Command`, `Send`, `_interrupt_id`. |
| `errors.py` | 301 | `GraphInterrupt`, `GraphBubbleUp`, `GraphDrained`, `is_invalid_resume`, `UnknownInterruptError`. |
| `pregel/_loop.py` | 2272 | Resume-map validation, `_pending_interrupts`, interrupt checkpoints, suppression at the top graph. |
| `pregel/_task_status.py` | 129 | `read_task_statuses`: which tasks are finished, interrupted, or pending from the write log. |
| `pregel/_io.py` | 174 | `map_command`: `Command` → `(task_id, channel, value)` writes. |
| `pregel/_runner.py` | 973 | `commit`: persists `__interrupt__` and `__resume__` writes; `_panic_or_proceed`: combines interrupts. |

## How it works, step by step

### Raising

Inside a task, `interrupt(value, *, response_schema=None)`:

1. Takes `idx = scratchpad.interrupt_counter()`: the 0-based position of this call within the task.
2. If `scratchpad.resume` already has a value at `idx`, it validates it against the response schema (if any), writes `[(RESUME, resume[: idx + 1])]`, and returns it.
3. Else if `scratchpad.get_null_resume(True)` returns something (the `Command(resume=value)` case), it appends it, writes `[(RESUME, resume)]`, and returns it.
4. Else it raises `GraphInterrupt((Interrupt(value=value, id=_interrupt_id(ns, len(resume)), response_schema=...),))`.

The interrupt id is `xxh3_128_hexdigest(ns + "|" + answered)` (the bare `ns` hash when `answered == 0`), so it is stable for a given task and call order, and different for the second interrupt in the same task.

### Catching and saving

`_panic_or_proceed` collects every `GraphInterrupt` from the step and raises them combined: `GraphInterrupt(tuple(i for exc in interrupts for i in exc.args[0]))`. Before that, `PregelRunner.commit` saved, for each interrupted task, `[(INTERRUPT, args)]` plus any `RESUME` writes the node produced before interrupting.

The loop then:

- `tick()`/`after_tick()` finish the superstep as usual, so a checkpoint is written;
- `_suppress_interrupt` (in `__exit__`) swallows the exception at the top graph: the run ends normally, `loop.output` is the final state, and the interrupt is streamed as an `__interrupt__` part (in `updates` and `values` modes).

In a subgraph, the exception is not suppressed: it bubbles to the parent node, which can catch it only as `GraphBubbleUp` (not by catching `Exception`).

### Resuming

The client calls the graph again on the same `thread_id` with `Command(resume=X)` (or `invoke(None, config)` to just continue past static breakpoints).

`PregelLoop._first` sees a `Command` and:

1. `map_command(cmd)` yields `(NULL_TASK_ID, RESUME, X)` (plus `__pregel_tasks` for `goto`, and channel writes for `update`).
2. If `resume` is a dict whose keys all look like interrupt ids, it becomes the **resume map** (`CONFIG_KEY_RESUME_MAP`). With strict resume on, unknown or already-consumed ids raise `UnknownInterruptError`.
3. A bare value only works when exactly one interrupt is pending; otherwise `RuntimeError` asks for the id map.
4. The writes are grouped by task id and saved with `put_writes`. A `RESUME` for the null task is applied to the channels directly.

On the next `prepare_next_tasks`, the interrupted task is scheduled again with the same task id. Its scratchpad is built with `get_null_resume` reading the saved `RESUME` writes, so `interrupt()` returns the answer on re-execution.

### Static breakpoints

`interrupt_before` / `interrupt_after` (on `compile()` or `stream()`) raise an *empty* `GraphInterrupt()` when `should_interrupt` matches a finished task. No payload is stored; the run just stops at the boundary and resumes with `invoke(None, config)`.

### Task status

`read_task_statuses(pending_writes)` folds the write log into per-task status:

- a task with output writes (anything not a control channel) is **finished**;
- `INTERRUPT` makes it **interrupted**, and the most recent `INTERRUPT` is the pending question;
- `RESUME` alone never marks a task finished.

`get_state()` uses this to report `next`, `tasks` and `interrupts` for a thread.

## Key data structures

```text
Interrupt
  value           : Any
  id              : str
  response_schema : dict | type | None

Command
  graph  : str | None            None = this graph, "__parent__" = parent
  update : Any | None
  resume : dict[str, Any] | Any | None
  goto   : Send | Sequence[Send | str] | str

PregelScratchpad
  interrupt_counter : () -> int
  resume            : list[Any]
  get_null_resume(consume) -> Any

reserved write channels
  __interrupt__  the question(s)
  __resume__     the answer(s)
```

## Pseudocode

```python
def interrupt(value, *, response_schema=None):
    idx = scratchpad.interrupt_counter()
    if idx < len(scratchpad.resume):                 # already answered this task
        v = validate(scratchpad.resume[idx])
        send([(RESUME, scratchpad.resume[: idx + 1])])
        return v
    v = scratchpad.get_null_resume(consume=True)     # Command(resume=...)
    if v is not None:
        scratchpad.resume.append(v)
        send([(RESUME, scratchpad.resume)])
        return validate(v)
    raise GraphInterrupt((Interrupt(value, id=interrupt_id(ns, len(scratchpad.resume)),
                                    response_schema=response_schema),))


# resuming
def _first(input):
    if isinstance(input, Command):
        if isinstance(input.resume, dict) and all(is_hex_id(k) for k in input.resume):
            config[CONF][CONFIG_KEY_RESUME_MAP] = input.resume
        writes = defaultdict(list)
        for tid, channel, value in map_command(input):
            writes[tid].append((channel, value))
        for tid, ws in writes.items():
            put_writes(tid, ws)
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `resume=` | `Command(...)` | A value, or a map `{interrupt_id: value}` when several interrupts are pending. |
| `response_schema` | `interrupt(...)` | JSON Schema dict (surfaced only) or a Pydantic/TypedDict/dataclass (validated on resume). |
| `id` | saved interrupt | Stable per task and call order; the key of a resume map. |
| `interrupt_before`, `interrupt_after` | `compile()` / `stream()` | Static breakpoints, no payload. |
| `checkpointer` | `compile()` | Required: an interrupt without persistence cannot resume. |
| `CONFIG_KEY_STRICT_RESUME` | config | Turns ambiguous/unknown resume ids into `UnknownInterruptError`. |

## How it connects

- §08: the interrupt write and the checkpoint are what make a later resume possible.
- §05: `_suppress_interrupt` turns the exception into a normal end of run at the top graph.
- §06: the runner combines interrupts and commits their writes.
- §02: a node's `interrupt_before` / `interrupt_after` are validated at compile time.
- §11: `@entrypoint` bodies can call `interrupt()` too; the resume value comes back from the same scratchpad.

## Not confirmed

- `errors.py` was read for the exception classes, not for every message it can raise.
- Strict resume (`CONFIG_KEY_STRICT_RESUME`) is set by callers outside this repo; only the loop's handling was read.

