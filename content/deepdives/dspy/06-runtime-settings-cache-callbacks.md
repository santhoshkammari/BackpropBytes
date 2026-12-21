# 06. Runtime state: settings, callbacks, usage tracking and the cache

> Scope: `dspy/dsp/utils/settings.py`, `dspy/utils/callback.py`, `dspy/utils/callback_context.py`, `dspy/utils/usage_tracker.py`, `dspy/clients/cache.py`, `dspy/clients/disk_serialization.py`, `dspy/utils/asyncify.py`. Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    CFG["dspy.configure(...)"] --> GLOBAL["main_thread_config (global)"]
    CTX["dspy.context(...)"] --> LOCAL["thread_local_overrides (contextvar)"]
    GLOBAL --> READ["settings.lm, settings.adapter, ..."]
    LOCAL --> READ
    READ --> MOD["Module / Predict / Adapter / LM"]
    MOD --> CB["with_callbacks wrapper"]
    CB --> REG["registered callbacks"]
    CB --> GC["global callbacks"]
    CB --> IC["instance callbacks"]
    MOD --> UT["track_usage()"]
    UT --> TR["UsageTracker"]
    MOD --> CACHE["dspy.cache: memory LRU + disk"]
```

Four pieces of ambient state surround every DSPy call: settings, callbacks, usage tracking and the response cache. None of them are passed as arguments; all are read from context.

## What this part does

- **Settings** hold the default LM, adapter, callbacks, stream, trace, thread counts and flags. They have one global layer and one per-thread/async-task override layer.
- **Callbacks** are hooks that observe calls (module, LM, adapter format/parse, tool, interpreter, optimizer compile, evaluation, embedding) without changing results.
- **Usage tracking** sums token usage for a block of work and attaches it to the returned prediction.
- **The cache** stores LM responses on disk and in memory, keyed by the request.

## File map

| Path | What it holds |
| - | - |
| `dspy/dsp/utils/settings.py` | `DEFAULT_CONFIG`, `Settings`, `settings` singleton, `thread_local_overrides`. |
| `dspy/utils/callback.py` | `BaseCallback` (all `on_*` hooks), `with_callbacks`, `_get_active_callbacks`, callback dispatch by instance type, `register_callback` / `unregister_callback`. |
| `dspy/utils/callback_context.py` | `ACTIVE_CALL_ID` contextvar and `_bind_active_call_id`. |
| `dspy/utils/usage_tracker.py` | `UsageTracker`, `track_usage()`. |
| `dspy/clients/cache.py` | `Cache`, `request_cache` decorator. |
| `dspy/clients/disk_serialization.py` | Restricted unpickler for disk cache entries. |
| `dspy/utils/asyncify.py` | Run async code from sync code while keeping contextvars. |

## How it works, step by step

### 1. Two layers of settings

`DEFAULT_CONFIG` is a `dotdict` with every known key:

| Key | Default | Meaning |
| - | - | - |
| `lm` | `None` | Default language model. |
| `adapter` | `None` | Default adapter (falls back to `XMLAdapter`). |
| `rm` | `None` | Retrieval model. |
| `trace` | `[]` | Predictor call trace. |
| `callbacks` | `[]` | Global callback list. |
| `async_max_workers` | `8` | Async tool worker limit. |
| `send_stream` | `None` | Stream channel for streaming. |
| `disable_history` | `False` | Turn off LM history. |
| `track_usage` | `False` | Track token usage per module call. |
| `usage_tracker` | `None` | Active tracker inside a tracked block. |
| `caller_predict` | `None` | Predictor owning the current stream. |
| `caller_modules` | `None` | Modules on the current call stack. |
| `stream_listeners` | `[]` | Registered stream listeners. |
| `provide_traceback` | `False` | Include tracebacks in errors. |
| `num_threads` | `8` | Parallel worker count. |
| `max_errors` | `10` | Error limit for parallel runs. |
| `allow_tool_async_sync_conversion` | `False` | Allow async tools in sync mode. |
| `max_history_size` | `10000` | History entries per module. |
| `max_trace_size` | `10000` | Trace entries kept. |
| `warn_on_type_mismatch` | `True` | Input type warnings. |
| `interpreter_factory` | `None` | Default code interpreter for code-executing modules. |

`Settings.__getattr__` checks `thread_local_overrides` first, then `main_thread_config`. `dspy.configure(**kwargs)` writes to `main_thread_config`. `dspy.context(**kwargs)` sets a contextvar for the duration of a `with` block and resets it after.

`configure` is restricted: only the thread that first called it may call it again. In async code, only the first task may call it; other tasks must use `context`. This avoids races on global state.

Because overrides are contextvars, they follow into threads and tasks that copy the context. `ParallelExecutor` explicitly copies them into its workers.

### 2. Callbacks

`BaseCallback` has a start/end pair for each kind of object:

- `on_module_start/end`
- `on_lm_start/end`
- `on_adapter_format_start/end`, `on_adapter_parse_start/end`
- `on_tool_start/end`
- `on_interpreter_execute/tool_call/startup/shutdown_start/end`
- `on_compile_start/end` (optimizers)
- `on_evaluate_start/end`
- `on_embedding_start/end`

`with_callbacks(fn)` wraps a method:

1. Collect callbacks: registered process-wide, then global from settings, then instance-level.
2. Bind the arguments with `inspect.getcallargs`.
3. Run start handlers in order.
4. Set `ACTIVE_CALL_ID` to a fresh uuid hex.
5. Run the function.
6. Restore the parent call id and run end handlers in reverse order.

Callback exceptions are logged and swallowed, so a broken logger cannot break a program.

Dispatch is by instance type: a `BaseLM` gets LM hooks, an `Adapter` gets format/parse hooks, a `Tool` gets tool hooks, a `Teleprompter` gets compile hooks, and everything else is treated as a module.

`register_callback` adds a callback to a process-wide tuple that `configure` cannot replace. This is for tracing infrastructure.

### 3. Usage tracking

`track_usage()` is a context manager that creates a `UsageTracker`, stores it in `settings.context(usage_tracker=...)`, and yields it. `UsageTracker.add_usage(lm_name, usage_entry)` appends one entry per LM call under the model name. `get_total_tokens()` sums prompt and completion tokens across models.

`Module.__call__` opens `track_usage()` only if `settings.track_usage` is on and no tracker is already active. Nested modules then share the outer tracker. When the call ends, `Module._set_lm_usage(tokens, output)` attaches the total to the returned `Prediction` (or to the first `Prediction` of a returned tuple).

### 4. The cache

`dspy.cache` is a `Cache` with two tiers:

1. **Memory**: `cachetools.LRUCache`, up to `memory_max_entries` (default 1,000,000).
2. **Disk**: `diskcache.FanoutCache` with 16 shards, a 10 second timeout and a byte size limit (`DSPY_CACHE_LIMIT`, 30 GB default).

`cache_key(request, ignored)` transforms non-JSON values (pydantic classes become JSON schemas, callables become their source text), drops ignored keys, sorts keys, and hashes with sha256.

`get` checks memory, then disk, promoting disk hits into memory. `put` writes both. A cached response is deep-copied, its `usage` is cleared, and `cache_hit` is set, because no model was called.

Disk entries are unpickled with a restricted unpickler by default (`restrict_pickle=True`), which only allows known-safe types. `configure_cache(restrict_pickle=False)` or extra `safe_types` changes that.

### 5. Async bridge

`dspy/utils/asyncify.py` runs a coroutine from synchronous code on a worker thread with its own event loop, while copying the current `contextvars`, so settings and call ids stay visible inside async tools.

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `Settings` | `settings.py` | Singleton. No instance state besides `_instance`; reads overrides and global config. |
| `dotdict` | `dsp/utils/utils.py` | Dict with attribute access; used for config and overrides. |
| `BaseCallback` | `callback.py` | Stateless base class; all hooks default to `pass`. |
| `UsageTracker` | `usage_tracker.py` | `usage_data: defaultdict[str, list[dict]]`. |
| `Cache` | `cache.py` | `enable_disk_cache`, `enable_memory_cache`, `disk_cache_dir`, `memory_cache`, `disk_cache`, `_lock`. |

## Pseudocode

```python
# simplified from Settings.__getattr__ and with_callbacks
class Settings:
    def __getattr__(self, name):
        overrides = thread_local_overrides.get()
        if name in overrides:
            return overrides[name]
        return main_thread_config[name]

    @contextmanager
    def context(self, **kwargs):
        token = thread_local_overrides.set({**main_thread_config, **thread_local_overrides.get(), **kwargs})
        try:
            yield
        finally:
            thread_local_overrides.reset(token)

def with_callbacks(fn):
    def wrapper(instance, *args, **kwargs):
        callbacks = [*registered, *settings.callbacks, *instance.callbacks]
        if not callbacks:
            return fn(instance, *args, **kwargs)
        call_id = uuid4().hex
        for cb in callbacks: start_handler(cb, instance, fn)(call_id, instance, bind(fn, instance, args, kwargs))
        parent, ACTIVE_CALL_ID = ACTIVE_CALL_ID.get(), call_id
        ACTIVE_CALL_ID.set(call_id)
        try:
            return fn(instance, *args, **kwargs)
        finally:
            ACTIVE_CALL_ID.set(parent)
            for cb in reversed(callbacks): end_handler(cb, instance, fn)(call_id, result, exception)
    return wrapper
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `lm`, `adapter`, `callbacks`, `track_usage`, `num_threads`, `max_errors` | `dspy.configure` / `dspy.context` | Main runtime defaults and overrides. |
| `send_stream`, `stream_listeners` | configure / streaming API | Streaming channel and listeners. |
| `disable_history`, `max_history_size` | configure | LM history behavior. |
| `max_trace_size` | configure | Trace length. |
| `warn_on_type_mismatch` | configure | Input type warnings. |
| `interpreter_factory` | configure | Default sandbox interpreter. |
| `DSPY_CACHE_DIR`, `DSPY_CACHE_LIMIT` | environment | Disk cache location and size. |
| `dspy.configure_cache(...)` | Python | Replace the global cache (memory/disk on or off, limits, pickle safety). |
| `register_callback(cb)` | Python | Process-wide callback that configure cannot remove. |

## How it connects

- **Everywhere**: modules, predictors, adapters and LMs read settings directly.
- **To the LM layer** (section 05): `send_stream`, `caller_predict`, `usage_tracker`, `max_history_size` and `disable_history` are consumed in `execution.py`.
- **To evaluation** (section 11): `Evaluate` fires `on_evaluate_*` callbacks.
- **To optimizers** (sections 08 and 09): `Teleprompter.compile` fires `on_compile_*` callbacks, and optimizers read `num_threads` and `max_errors`.
- **To streaming** (section 13): `send_stream` and `stream_listeners` are the transport.

## Not confirmed

- None.
