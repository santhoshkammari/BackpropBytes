# 01. The public surface: packages, types and errors

> Scope: `libs/langgraph/langgraph/types.py`, `constants.py`, `errors.py`, `warnings.py`, `typing.py`, `version.py`, `config.py`, `callbacks.py`, `runtime.py`, `managed/`, `utils/`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    subgraph PKG["one git repo, eight packages"]
        LG["libs/langgraph<br/>core runtime"]
        CK["libs/checkpoint<br/>saver base + InMemorySaver"]
        SQ["libs/checkpoint-sqlite"]
        PG["libs/checkpoint-postgres"]
        PB["libs/prebuilt<br/>agents and ToolNode"]
        CLI["libs/cli<br/>langgraph dev/build/deploy"]
        SDK["libs/sdk-py<br/>HTTP client"]
    end
    LG --> CK
    SQ --> CK
    PG --> CK
    PB --> LG
    CLI --> LG
    SDK -.->|"talks to a server"| CLI
```

The user-facing names all live in one module: `langgraph/types.py`. Everything else in this guide imports from it. The other three small modules (`constants.py`, `errors.py`, `warnings.py`) hold the vocabulary the rest of the code shares.

## What this part does

This section covers the vocabulary layer. It is the part of LangGraph that a user touches first and that every other subsystem imports.

- `types.py` defines the values that cross the API boundary: graph input (`Command`, `Send`), graph output (`StateSnapshot`, `PregelTask`), the pause value (`Interrupt`), the stream shapes (`StreamPart` and its variants), and the policy objects (`RetryPolicy`, `CachePolicy`, `TimeoutPolicy`, `TracePolicy`).
- `constants.py` defines `START` and `END`, the two virtual nodes every graph has, plus `TAG_HIDDEN` and `TAG_NOSTREAM`.
- `errors.py` defines the exception tree. The most important class is `GraphBubbleUp`: it marks exceptions that travel through nodes but are not node failures.
- `warnings.py` defines the versioned deprecation warnings (`LangGraphDeprecatedSinceV05` ... `V13`).
- `config.py` has `get_config()`, `get_store()` and `get_stream_writer()`: the three functions a node calls to reach its run.
- `runtime.py` holds `Runtime`, the object injected into nodes that ask for it.
- `managed/` holds the two managed values: `RemainingSteps` and `IsLastStep`.

What goes in: Python values from the user. What comes out: typed objects the runtime can read without guessing.

## File map

| Path | What it does |
|---|---|
| `langgraph/types.py` | 1171 lines of API types: `Command`, `Send`, `Interrupt`, `PregelTask`, `PregelExecutableTask`, `StateSnapshot`, `RetryPolicy`, `CachePolicy`, `TimeoutPolicy`, `TracePolicy`, `Overwrite`, `Durability`, `StreamMode`, the `*StreamPart` TypedDicts, `interrupt()`, `ensure_valid_checkpointer()`. |
| `langgraph/constants.py` | `START`, `END`, `TAG_HIDDEN`, `TAG_NOSTREAM`. Also a `__getattr__` that warns when old code imports private constants from here. |
| `langgraph/errors.py` | `GraphBubbleUp`, `GraphInterrupt`, `GraphDrained`, `ParentCommand`, `GraphRecursionError`, `InvalidUpdateError`, `EmptyInputError`, `UnknownInterruptError`, `NodeError`, `NodeTimeoutError`, `NodeCancelledError`, `ErrorCode`. |
| `langgraph/warnings.py` | `LangGraphDeprecationWarning` and one subclass per release that deprecated something. Each carries `since` and `expected_removal`. |
| `langgraph/typing.py` | `StateT`, `ContextT`, `InputT`, `OutputT`, `NodeInputT`: the TypeVars used in signatures. |
| `langgraph/version.py` | `__version__`, read from installed package metadata. |
| `langgraph/config.py` | `get_config`, `get_store`, `get_stream_writer`. |
| `langgraph/runtime.py` | `Runtime`: `context`, `store`, `stream_writer`, `heartbeat`, `previous`, `execution_info`, `server_info`, `control`. Also `ExecutionInfo`, `ServerInfo`, `RunControl`. |
| `langgraph/managed/base.py` | `ManagedValue` (a class with a static `get(scratchpad)`), `ManagedValueSpec`, `ManagedValueMapping`, `is_managed_value`. |
| `langgraph/managed/is_last_step.py` | `IsLastStep`, `RemainingSteps`. |
| `langgraph/callbacks.py` | `GraphCallbackHandler` with `on_interrupt` / `on_resume`, and the sync/async graph callback managers. |

## How it works, step by step

### The packages

The repository is a monorepo. Each folder under `libs/` is its own installable package with its own `pyproject.toml`:

- `langgraph` (version 1.3.5 at this commit) is the engine: graph API, Pregel loop, streaming, functional API.
- `checkpoint` (4.4.1) holds `BaseCheckpointSaver`, the in-memory saver, the serializers and the store base.
- `checkpoint-sqlite` (3.2.0) and `checkpoint-postgres` (3.3.0) are database savers.
- `prebuilt` (1.2.0) holds `create_react_agent` and `ToolNode`.
- `cli`, `sdk-py` and `sdk-js` are the developer tools and the HTTP clients.

`langgraph` depends on `langchain-core` for `Runnable`, messages and config handling.

### The types that carry a run

`types.py` is the shared vocabulary. The important ones, with their real fields:

| Type | Fields | Who makes it |
|---|---|---|
| `Send(node, arg)` | `node`, `arg` | A node or a conditional edge returns it to push a task. |
| `Command(goto, update, resume, graph)` | `goto`, `update`, `resume`, `graph` | A node returns it to route, update state and/or resume in one value. |
| `Interrupt(value, id, response_schema)` | `value`, `id`, `response_schema` | `interrupt()` raises it inside a node; the runtime surfaces it. |
| `PregelTask(id, name, path, error, interrupts, state)` | those six | `prepare_next_tasks` for inspection. |
| `PregelExecutableTask` | `name`, `input`, `proc`, `writes`, `config`, `triggers`, `retry_policy`, `cache_key`, `id`, `path`, `writers`, `subgraphs`, `timeout` | `prepare_single_task` when `for_execution=True`. |
| `StateSnapshot(values, next, config, metadata, created_at, parent_config, tasks, interrupts)` | those eight | `Pregel.get_state()`. |
| `Overwrite(value)` | `value` | A node returns it to bypass a reducer. |

`Command._update_as_tuples()` turns the `update` field into `(channel, value)` pairs. `map_command` in `pregel/_io.py` turns a `Command` into pending writes:

```text
Command(goto=...)  -> (NULL_TASK_ID, "__pregel_tasks", Send)  or  (NULL_TASK_ID, "branch:to:<node>", START)
Command(resume=..) -> (NULL_TASK_ID, "__resume__", value)
Command(update=..) -> (NULL_TASK_ID, <channel>, value) for each pair
```

### The exception tree

`GraphBubbleUp` is the base for exceptions that must not be treated as node failures:

- `GraphInterrupt` carries a tuple of `Interrupt` objects. The runner saves them to the checkpoint and re-raises.
- `ParentCommand` carries a `Command` addressed to the parent graph. A subgraph raises it, and the parent handles it.
- `GraphDrained` means a cooperative shutdown was requested.

`GraphRecursionError` is a `RecursionError`. `InvalidUpdateError` is for bad channel writes. `UnknownInterruptError` is raised in strict-resume mode and has `reason` one of `"not_pending"`, `"empty_map"`, `"ambiguous"`.

The rule in the runner is simple: `except GraphBubbleUp: raise` before `except Exception`. So an interrupt is never retried, and never routed to an error handler.

### Accessors and injection

`get_config()` returns the current `RunnableConfig` from a context variable (`var_child_runnable_config` from `langchain-core`). `get_store()` reads `config["configurable"]["__pregel_runtime"].store`. `get_stream_writer()` returns `runtime.stream_writer`.

Nodes can also ask for values by parameter name. The base runnable (`_internal/_runnable.py`) inspects the signature and injects `config`, `store`, `writer` and `runtime`. `Runtime` bundles `context` (the immutable run context), `store`, `stream_writer`, `heartbeat`, `previous` (functional API only) and `execution_info` (checkpoint id, namespace, task id, thread id, run id).

### Managed values

A managed value is state that is computed, not stored. `ManagedValue.get(scratchpad)` receives the task scratchpad. `RemainingSteps` returns `scratchpad.stop - scratchpad.step`. `IsLastStep` returns true when one step remains. `StateGraph._add_schema` rejects managed values in input and output schemas (`allow_managed=False`), because they only exist during a step.

## Key data structures

```text
Checkpoint (in langgraph.checkpoint.base)
  v                 schema version
  ts                timestamp string
  id                uuid6 string
  channel_values    channel name -> serializable value
  channel_versions  channel name -> int/str version
  versions_seen     node name -> {channel: version it has read}
  updated_channels  list of channels changed in this checkpoint (optional)
  pending_sends     legacy, migrated into the TASKS channel

CheckpointTuple
  config, checkpoint, metadata, parent_config, pending_writes
```

`Runtime` is a dataclass: `context`, `store`, `stream_writer`, `heartbeat`, `previous`, `execution_info`, `server_info`, `control`. `merge()` combines a parent runtime with a child one; `override()` replaces fields.

## Pseudocode

```python
# simplified: what interrupt() does inside a node
def interrupt(value, *, response_schema=None):
    conf = get_config()["configurable"]
    scratchpad = conf[CONFIG_KEY_SCRATCHPAD]
    idx = scratchpad.interrupt_counter()      # 0, 1, 2 ... within this task
    if idx < len(scratchpad.resume):          # already answered
        return scratchpad.resume[idx]
    if (v := scratchpad.get_null_resume(True)) is not None:
        scratchpad.resume.append(v)
        conf[CONFIG_KEY_SEND]([(RESUME, scratchpad.resume)])
        return v
    raise GraphInterrupt((Interrupt(value=value, id=..., response_schema=...),))
```

```python
# simplified: how the runner classifies an exception
try:
    task.proc.invoke(task.input, config)
except ParentCommand:      # bubble to parent graph
    raise
except GraphBubbleUp:      # interrupt or drain: never retried
    raise
except Exception as exc:   # maybe retry, maybe route to error handler
    ...
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `recursion_limit` | `config["recursion_limit"]` | Number of supersteps before `GraphRecursionError`. Read in `Pregel._defaults` and `PregelLoop.__enter__`. |
| `stream_mode` | `Pregel.stream(stream_mode=...)` | One of `values`, `updates`, `messages`, `custom`, `checkpoints`, `tasks`, `debug`, `tools`. |
| `durability` | `Pregel.stream(durability=...)` | `"sync"`, `"async"` or `"exit"`. Also `configurable["__pregel_durability"]`. |
| `RetryPolicy(max_attempts, initial_interval, backoff_factor, max_interval, jitter, retry_on)` | `types.py` | Per-node retry behaviour. Defaults: 3 attempts, 0.5 s, factor 2, max 128 s, jitter on. |
| `TimeoutPolicy(run_timeout, idle_timeout, refresh_on)` | `types.py` | Per-attempt timeout. Async nodes only. |
| `CachePolicy(key_func, ttl)` | `types.py` | Node result cache. Default key is a pickle hash of the input. |
| `response_schema` | `interrupt(..., response_schema=...)` | A JSON Schema dict (not validated) or a Pydantic/TypedDict/dataclass (validated on resume). |

## How it connects

Everything in this guide imports `types.py`: the graph builder for `Command` and `Send`, the loop for `PregelExecutableTask`, the checkpoint code for `Checkpoint`, the runner for `GraphInterrupt`. The SDK mirrors these shapes in `langgraph_sdk/schema.py` so the same JSON travels over HTTP. `RemoteGraph` (section 13) converts between the two.

## Not confirmed

- The `sdk-js` package has no Python files, so this guide does not describe it.
- `langgraph/utils/` holds only tiny modules (`config.py`, `runnable.py`, `__init__.py`); they are re-export shims, not described further.
