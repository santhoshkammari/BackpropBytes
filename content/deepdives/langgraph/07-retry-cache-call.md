# 07. Retry, timeout, cache and the `Call` primitive

> Scope: `libs/langgraph/langgraph/pregel/_retry.py`, `_call.py`, `types.py` (`RetryPolicy`, `TimeoutPolicy`, `CachePolicy`, `CacheKey`), `libs/checkpoint/langgraph/cache/base`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    T["PregelExecutableTask"] --> R{"run_with_retry"}
    R -->|"attempt"| TO["timeout scope<br/>run_timeout / idle_timeout"]
    TO --> N["node runs<br/>(task.proc.invoke)"]
    N -->|"ok"| C["commit writes"]
    N -->|"exception"| RP{"matching RetryPolicy?"}
    RP -->|"yes, attempts left"| B["sleep<br/>interval * backoff^n (+ jitter)"]
    B --> R
    RP -->|"no / exhausted"| F["fail the task"]
    T --> CA{"cache_key?"}
    CA -->|"hit in BaseCache"| H["skip the node,<br/>reuse cached writes"]
    CA -->|"miss"| R
    C -->|"cacheable writes"| S["cache.set(key, writes, ttl)"]
```

## What this part does

Three policies wrap every task, plus one primitive that lets a node start another task:

- **Retry** (`RetryPolicy`): which exceptions are retried, how many times, how long to wait.
- **Timeout** (`TimeoutPolicy`): a hard wall-clock cap and an idle cap per attempt.
- **Cache** (`CachePolicy`): skip a node whose input was seen before, and reuse its writes.
- **Call** (`_call.py`): what `@task` and `get_runnable_for_task` compile to, so a running node can schedule a child task.

## File map

| Path | Lines | What it does |
|---|---|---|
| `pregel/_retry.py` | 861 | `run_with_retry`, `arun_with_retry`, `_should_retry_on`, timeout scopes (`_TimedAttemptScope`), progress observers, `_reset_interrupt_counter`. |
| `pregel/_call.py` | 298 | `identifier` (stable node id for cache namespaces), `get_runnable_for_task`, `get_runnable_for_entrypoint`, `SyncAsyncFuture`, `call`. |
| `types.py` | 1171 | `RetryPolicy`, `TimeoutPolicy`, `CachePolicy`, `CacheKey`. |
| `_internal/_retry.py` | 29 | `default_retry_on`: the default retry predicate. |
| `libs/checkpoint/langgraph/cache/base/__init__.py` | 48 | `BaseCache` (`get`/`set`/`clear`, sync and async). |
| `libs/checkpoint/langgraph/cache/memory/__init__.py` | 73 | `InMemoryCache`. |

## How it works, step by step

### RetryPolicy

```text
RetryPolicy(NamedTuple)
  initial_interval : float = 0.5     seconds before the first retry
  backoff_factor   : float = 2.0
  max_interval     : float = 128.0
  max_attempts     : int   = 3       including the first try
  jitter           : bool  = True    add uniform(0, 1) to the interval
  retry_on         : type | Sequence[type] | Callable[[Exception], bool] = default_retry_on
```

`default_retry_on` retries connection errors and 5xx HTTP responses, never retries `ValueError`, `TypeError`, `RuntimeError`, `OSError` and other programmer errors, and retries everything else by default.

A node can carry a sequence of policies; the first whose `retry_on` matches the exception wins. On a retry, `run_with_retry` clears `task.writes` (so a half-run attempt leaves nothing), sleeps `min(max_interval, initial * backoff**(attempts-1))` plus jitter, sets `CONFIG_KEY_RESUMING` so subgraphs resume rather than restart, and resets the interrupt counter.

`GraphBubbleUp` exceptions (`GraphInterrupt`, `GraphDrained`) are never retried. A `ParentCommand` is special: if it targets this graph, the command is applied through the task's writers and the task ends; otherwise it propagates.

### TimeoutPolicy

```text
TimeoutPolicy
  run_timeout  : float | timedelta | None   hard cap per attempt, never refreshed
  idle_timeout : float | timedelta | None   max time without progress
  refresh_on   : "auto" | "heartbeat"       what counts as progress for idle_timeout
```

Timeouts need asyncio cancellation, so they are validated at compile time for sync nodes (`validate_timeout_supported`) and raise `NodeTimeoutError` in async runs. A `_TimedAttemptScope` wraps the attempt's config: it guards `send`, stream, `call` and the stream writer so they refresh the idle timer, and it dispatches `start` / `progress` / `finish` events to an internal observer (`CONFIG_KEY_TIMED_ATTEMPT_OBSERVER`), which `langgraph-server` consumes.

### CachePolicy

```text
CachePolicy
  key_func : Callable[[input], str | bytes] = default_cache_key  (pickle hash)
  ttl      : int | None = None
```

At task preparation, `prepare_single_task` computes:

```text
CacheKey(ns=(CACHE_NS_WRITES, identifier(proc) or "__dynamic__", node_name),
         key=xxh3_128_hexdigest(key_func(input)),
         ttl=policy.ttl)
```

`identifier()` in `_call.py` is the stable module/qualname id of a runnable, so cache namespaces survive restarts and renames of the process but not of the code.

Before a step runs, `loop.match_cached_writes()` looks up every task's `CacheKey` in the `BaseCache`, and for hits appends the cached writes to the task, which then skips execution. After a task commits, `SyncPregelLoop.put_writes` stores `(writes, ttl)` for cacheable outcomes. Errors and interrupts are not cached (`_cacheable`), because a cache hit skips the node without raising.

`Pregel.clear_cache(nodes=None)` clears the whole cache or just the namespaces of the named nodes.

### The Call primitive

`@task` is compiled by `get_runnable_for_task`:

```text
RunnableSequence(
   RunnableCallable(func, run_in_executor(func), explode_args=True, trace=False, recurse=False),
   ChannelWrite([ChannelWriteEntry(RETURN)]),
)
```

`explode_args=True` means a tuple `(args, kwargs)` is unpacked into the call. The `ChannelWrite` stores the return value under the reserved `RETURN` channel, which is what makes the value visible to the caller.

`call(func, *args, retry_policy=..., cache_policy=..., timeout=...)` reads `CONFIG_KEY_CALL` from the current config (injected by the runner as `_call` / `_acall`) and returns a `SyncAsyncFuture`: a `concurrent.futures.Future` that is also awaitable. Calling it from inside a node schedules a PUSH task in the same superstep tree instead of blocking:

- if an identical task is already running (same id), its future is reused;
- if it already ran (writes present), the future is resolved from the stored `RETURN` / `ERROR` writes;
- otherwise the task is submitted to the executor.

`get_runnable_for_entrypoint` is the same idea for `@entrypoint`, without the `RETURN` write and without `explode_args`.

## Key data structures

```text
RetryPolicy   (NamedTuple)  initial_interval, backoff_factor, max_interval, max_attempts, jitter, retry_on
TimeoutPolicy (dataclass)   run_timeout, idle_timeout, refresh_on
CachePolicy   (dataclass)   key_func, ttl
CacheKey      (NamedTuple)  ns: tuple[str, ...], key: str, ttl: int | None

BaseCache[ValueT]
  get(keys) -> dict[FullKey, ValueT]
  set(pairs: Mapping[FullKey, tuple[ValueT, int | None]])
  clear(namespaces)
  (+ async variants, serde)
```

## Pseudocode

```python
def run_with_retry(task, retry_policy, configurable=None):
    policy = task.retry_policy or retry_policy
    attempts = 0
    while True:
        try:
            task.writes.clear()
            return task.proc.invoke(task.input, config)
        except GraphBubbleUp:
            raise                                  # interrupts, drain
        except Exception as exc:
            matching = next((p for p in policy if should_retry(p, exc)), None)
            if not matching:
                raise
            attempts += 1
            if attempts >= matching.max_attempts:
                raise
            sleep(min(matching.max_interval,
                      matching.initial_interval * matching.backoff_factor ** (attempts - 1))
                  + (random.uniform(0, 1) if matching.jitter else 0))
            config = patch(config, {CONFIG_KEY_RESUMING: True})
            config = reset_interrupt_counter(config)


# in Pregel.stream, before running a step
for task in loop.match_cached_writes():
    loop.put_writes(task.id, task.writes, cached=True)
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `retry_policy` | `add_node`, `set_node_defaults`, `Pregel(...)` | One policy or a sequence; first match wins. |
| `retry_on` | `RetryPolicy` | Exception class, tuple of classes, or predicate. |
| `max_attempts`, `initial_interval`, `backoff_factor`, `max_interval`, `jitter` | `RetryPolicy` | Backoff shape. |
| `timeout` | `add_node`, `set_node_defaults` | `float`, `timedelta` or `TimeoutPolicy`. |
| `cache_policy` | `add_node`, `set_node_defaults`, `Pregel(...)` | Enables caching for the node. |
| `key_func`, `ttl` | `CachePolicy` | Cache key and expiry. |
| `cache` | `compile(cache=...)` | The `BaseCache` instance (e.g. `InMemoryCache`). |
| `max_concurrency` | config | Executor parallelism. |

## How it connects

- §04: `RetryPolicy`, `TimeoutPolicy` and `CachePolicy` are stored on `PregelNode` and copied onto each task.
- §06: the runner calls `run_with_retry` for every task; the write log receives the result.
- §05: `match_cached_writes` runs before `runner.tick`; `put_writes` fills the cache after.
- §11: `@task` / `@entrypoint` compile through `_call.py`; `call()` schedules PUSH tasks.
- §08: cached writes are ordinary writes, so they are checkpointed like any other.

## Not confirmed

- The timed-attempt observer contract is consumed by `langgraph-server`, which is not in this repo; only the client side was read.
- Cache eviction is the `BaseCache` implementation's job; `InMemoryCache` was read but TTL expiry was not exercised.

