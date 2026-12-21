# 11. The functional API: `@entrypoint` and `@task`

> Scope: `libs/langgraph/langgraph/func/__init__.py`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    subgraph USER["your code"]
        EP["@entrypoint<br/>def workflow(x, previous=None)"]
        T1["@task<br/>def call_model(x)"]
        T2["@task<br/>def call_tool(x)"]
    end
    EP -->|"f(x)"| F1["future = call_model(x)"]
    F1 --> R1["future.result()"]
    R1 --> F2["future = call_tool(r)"]
    F2 --> FIN["return value<br/>(or entrypoint.final(value, save))"]
    subgraph COMPILED["what the decorator builds"]
        G["Pregel with one node"]
        CH["channels: __start__ (EphemeralValue)<br/>__end__ (LastValue)<br/>__previous__ (LastValue)"]
        G --- CH
    end
    EP -.->|"entrypoint(...)"| COMPILED
    T1 -.->|"call() via CONFIG_KEY_CALL"| PUSH["PUSH task in the same run"]
    T2 -.-> PUSH
```

## What this part does

The functional API is the same Pregel engine without an explicit graph. You write ordinary Python functions; `@entrypoint` compiles one function into a one-node `Pregel`, and `@task` turns a function call into a schedulable future. Loops, branches and parallelism are just Python control flow.

It is a thin layer: `func/__init__.py` is 620 lines, and almost all of the runtime is §05–§09.

## File map

| Path | Lines | What it does |
|---|---|---|
| `func/__init__.py` | 620 | `task` / `_TaskFunction`, `entrypoint` / `entrypoint.final`. |

## How it works, step by step

### `@task`

`task(func, *, name, retry_policy, cache_policy, timeout)` returns a `_TaskFunction`, which wraps the function and forwards retry, cache and timeout policies.

Calling a `_TaskFunction` does not run the function. It calls `_call_with_options(...)`, which:

1. reads `CONFIG_KEY_CALL` from the current config (the runner injects `_call` / `_acall` there),
2. passes `(args, kwargs)` and the policies,
3. returns a `SyncAsyncFuture[T]`: a `concurrent.futures.Future` you can also `await`.

The runner schedules the call as a PUSH task in the current superstep (§06, §07). If the same task id is already running or has already run, its future is reused or resolved from the saved `RETURN` / `ERROR` writes. That is why a task is not re-executed after a resume: its writes are in the checkpoint.

`clear_cache(cache)` clears the cache namespace of that task's function.

### `@entrypoint`

`entrypoint(checkpointer, store, cache, context_schema, cache_policy, retry_policy, timeout)` is a class. Applying it to a function (`__call__`) returns a `Pregel`:

```python
graph = Pregel(
    nodes={
        func.__name__: PregelNode(
            bound=get_runnable_for_entrypoint(func),
            triggers=[START],
            channels=START,
            timeout=...,
            writers=[ChannelWrite([
                ChannelWriteEntry(END, mapper=_pluck_return_value),
                ChannelWriteEntry(PREVIOUS, mapper=_pluck_save_value),
            ])],
        )
    },
    channels={
        START: EphemeralValue(input_type),
        END: LastValue(output_type, END),
        PREVIOUS: LastValue(save_type, PREVIOUS),
    },
    input_channels=START,
    output_channels=END,
    stream_channels=END,
    stream_mode="updates",
    stream_eager=True,
    checkpointer=..., store=..., cache=..., retry_policy=..., context_schema=...,
)
```

The function must take exactly one positional parameter (the input; use a dict for several values). Three parameters are injected by name:

- `config`: the `RunnableConfig`,
- `previous`: the saved value of the last run on the same thread (needs a checkpointer),
- `runtime`: the `Runtime` (context, store, stream writer).

### `entrypoint.final`

A run returns the `END` channel and saves `PREVIOUS`. By default both are the function's return value. `return entrypoint.final(value=..., save=...)` decouples them: `value` is returned to the caller, `save` becomes `previous` on the next run of the same thread. The type annotation `entrypoint.final[R, S]` tells the decorator the two types (used for schemas and strict msgpack).

### Generators

Generator and async-generator functions are rejected: `NotImplementedError("Generators are not supported in the Functional API.")`. Use the `StreamWriter` from `runtime` to emit custom stream data instead.

### Strict msgpack

If `STRICT_MSGPACK_ENABLED`, the decorator builds a serializer allowlist from the input, output, save and context types plus the graph's channels, and applies it to the checkpointer (§08).

## Key data structures

```text
_TaskFunction[P, T]
  func         : Callable
  retry_policy : Sequence[RetryPolicy]
  cache_policy : CachePolicy | None
  timeout      : TimeoutPolicy | None
  __call__(*args, **kwargs) -> SyncAsyncFuture[T]

entrypoint.final[R, S]
  value : R     what the caller gets
  save  : S     what the next run sees as `previous`

entrypoint (the decorator object)
  checkpointer, store, cache, cache_policy, retry_policy, timeout, context_schema
```

## Pseudocode

```python
@task
def call_model(x):
    return model(x)          # -> _call_with_options(...) -> future


@entrypoint(checkpointer=InMemorySaver())
def workflow(topic, previous=None):
    a = call_model(topic)          # schedules a PUSH task
    b = summarize(a.result())      # another task, waits for a
    return entrypoint.final(value=b, save={"last": topic})


# what entrypoint(...)(workflow) is:
Pregel(
    nodes={"workflow": PregelNode(
        bound=<workflow as runnable>,
        triggers=[START], channels=START,
        writers=[ChannelWrite([ChannelWriteEntry(END, mapper=return_value),
                               ChannelWriteEntry(PREVIOUS, mapper=save_value)])],
    )},
    channels={START: EphemeralValue(input_type),
              END: LastValue(output_type, END),
              PREVIOUS: LastValue(save_type, PREVIOUS)},
    input_channels=START, output_channels=END, stream_channels=END,
    checkpointer=checkpointer,
)
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `checkpointer` | `@entrypoint(...)` | Enables `previous`, interrupts and durable runs. |
| `store` | `@entrypoint(...)` | Long-term memory reachable as `runtime.store`. |
| `cache` / `cache_policy` | `@entrypoint(...)` | Cache for the entrypoint and its tasks. |
| `context_schema` | `@entrypoint(...)` | Type of the run context. |
| `retry_policy`, `timeout` | `@entrypoint(...)`, `@task(...)` | Same policies as nodes (§07). |
| `name` | `@task(...)` | Task name (also used in the cache namespace). |

## How it connects

- §04: an entrypoint is a `Pregel` built directly, with one `PregelNode`.
- §06: `@task` calls are PUSH tasks scheduled through `CONFIG_KEY_CALL`.
- §07: retry/cache/timeout policies come from the decorators.
- §09: `interrupt()` works inside an entrypoint body; `Command(resume=...)` re-runs it.
- §08: `previous` is the `__previous__` channel loaded from the last checkpoint.

## Not confirmed

- The decorator's overloads and deprecated kwargs (`config_schema`, `retry`) were read, but only the current names are documented here.
- Generator support is explicitly rejected; this guide does not claim anything about future support.

