# 13. Sandboxed execution, streaming and concurrency

> Scope: `dspy/primitives/` interpreter files (`code_interpreter.py`, `interpreter_pool.py`, `local_interpreter.py`, `local_interpreter_worker.py`, `python_interpreter.py`, `sandbox_guest.py`, `sandbox_bundle.py`, `sandbox_serializable.py`), `dspy/streaming/` (`streamify.py`, `streaming_listener.py`, `messages.py`) and `dspy/utils/` (`parallelizer.py`, `asyncify.py`, `syncify.py`, `unbatchify.py`). Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    CODE["program that runs code: Flex, RLM"] --> FAC["interpreter_factory"]
    FAC --> POOL["InterpreterPool(size)"]
    POOL --> LOCAL["LocalInterpreter: subprocess"]
    POOL --> SBX["PythonInterpreter: Deno + Pyodide"]
    LOCAL --> WK["local_interpreter_worker: persistent namespace"]
    SBX --> GUEST["sandbox_guest: HostLM, HostTool, HostTrace"]
    GUEST --> RPC["JSON-RPC lines over stdout"]
    RPC --> HOST["host process: tools, LM calls, callbacks"]

    PROG["program"] --> STREAMIFY["streamify"]
    STREAMIFY --> SET["settings.context(send_stream, callbacks, stream_listeners)"]
    SET --> CHAN["anyio memory channel"]
    CHAN --> LIS["StreamListener per field"]
    LIS --> OUT["StreamResponse chunks + Prediction"]
    PROG --> PAR["ParallelExecutor / asyncify / unbatchify"]
```

Three separate concerns share this corner of the codebase: where generated code runs, how outputs are streamed while a program runs, and how work is spread across threads.

## What this part does

- **Interpreter abstraction** (`code_interpreter.py`): `CodeInterpreter` is the protocol (`start`, `execute`, `shutdown`, `tools`, `execution_instructions`), with `FinalOutput` for `SUBMIT(...)` results and `resolve_interpreter_factory` for accepting a class, an instance or a pool.
- **LocalInterpreter**: runs code in a persistent local subprocess. It isolates memory and stdout, but it is explicitly *not* a security sandbox: the worker keeps the user's files, environment, credentials and network.
- **PythonInterpreter**: runs code in Deno with Pyodide (WebAssembly Python), talking JSON-RPC over stdout. That is the real sandbox boundary.
- **sandbox_guest**: the code that runs *inside* the sandbox and proxies LM calls, tools, adapters and traces back to the host.
- **InterpreterPool**: pre-starts interpreters so a call does not pay the startup cost.
- **streamify / StreamListener**: turns a program's run into an async generator of status messages, field chunks and the final prediction.
- **ParallelExecutor, asyncify, syncify, unbatchify**: threads and async bridging.

## File map

| Path | What it holds |
| - | - |
| `primitives/code_interpreter.py` | `CodeInterpreter` base, `CodeInterpreterError`, `CodeExecutionError`, `FinalOutput`, `resolve_interpreter_factory`. |
| `primitives/local_interpreter.py` | `LocalInterpreter`: host side of the subprocess protocol, tool invocation, timeout handling. |
| `primitives/local_interpreter_worker.py` | The child process: executes code in a persistent namespace, handles `SUBMIT` and tool calls. |
| `primitives/python_interpreter.py` | `PythonInterpreter`: Deno/Pyodide process, JSON-RPC, file mounting, tool registration, variable injection. |
| `primitives/sandbox_guest.py` | Guest-side shims (`HostLM`, `HostAdapter`, `HostTool`, `HostInterpreter`, `HostTrace`), wire codec, `install`/`bind`, `run_forward`. |
| `primitives/sandbox_bundle.py` | Builds and caches the Pyodide stdlib, wheel bundle and snapshot. |
| `primitives/sandbox_serializable.py` | `SandboxSerializable`: classes that define how they cross the sandbox boundary. |
| `primitives/interpreter_pool.py` | `InterpreterPool`: background pre-starting, refill, shutdown finalizer. |
| `streaming/streamify.py` | `streamify`, `apply_sync_streaming`, `streaming_response`. |
| `streaming/streaming_listener.py` | `StreamListener` (per-adapter chunk parsing), `find_predictor_for_stream_listeners`. |
| `streaming/messages.py` | `StatusMessage`, `StatusMessageProvider`, `StatusStreamingCallback`, `_StreamSignature`. |
| `utils/parallelizer.py` | `ParallelExecutor`. |
| `utils/asyncify.py` | `asyncify`, `get_limiter`. |
| `utils/syncify.py` | `syncify`, `run_async`. |
| `utils/unbatchify.py` | `Unbatchify`: single-item interface over a batched function. |

## How it works, step by step

### 1. The interpreter contract

`CodeInterpreter` defines:

| Member | Meaning |
| - | - |
| `tools` | Host functions exposed to executed code by name. |
| `start()` | Initialize and allocate resources. |
| `execute(code, variables=None)` | Run code, return a value or a `FinalOutput`. |
| `shutdown()` | Release resources and end the session. |
| `execution_instructions` | Text injected into the prompt so the model knows what the runtime offers. |

`resolve_interpreter_factory` accepts a `CodeInterpreter` subclass, an instance, a callable factory, or an `InterpreterPool`. `_validate_interpreter` checks that whatever comes out has the required methods.

### 2. LocalInterpreter: subprocess, not sandbox

`LocalInterpreter(tools, output_fields, execution_timeout=...)` spawns `local_interpreter_worker` and talks to it over pipes:

- `start()` launches the worker once; `execute(code, variables)` sends a request and waits for the reply.
- State persists between calls: imports, functions and variables live in the worker's namespace for the whole session.
- Host tools are exposed as global functions. A tool call from the worker comes back to the host, runs there, and its JSON result returns to the worker. `invoke_tool` is the host entry point.
- `SUBMIT(**fields)` raises a special path that ends the execution with `FinalOutput`, validated against `output_fields`.
- An `execution_timeout` kills the worker and its session state. A host callable cannot be forcibly stopped, so a timed-out call may finish in a detached thread; its result is discarded.
- Tool names must be non-reserved identifiers (`SUBMIT` and `__builtins__` are refused).

The docstring is blunt about the limit: this separates generated code from DSPy's memory, stdout and lifecycle, but the worker retains the host user's authority.

### 3. PythonInterpreter: the real sandbox

`PythonInterpreter` starts a Deno process that loads Pyodide and a runner script (`runner.js`):

- Communication is JSON-RPC, one JSON object per stdout line. Requests have ids; notifications (tool calls) arrive out of band and are handled in `_handle_out_of_band_message`.
- `start()` prepares the Deno directory, mounts files, loads the Pyodide bundle and does a health check.
- `execute(code, variables)` injects variables as Python assignments at the top of the code, serializing values to literals. Very large variables are written to the virtual filesystem instead of the source.
- Registered tools are described with their parameters (`_extract_parameters`) and called back on the host when the guest asks.
- `provide_dspy()` makes `import dspy` work inside the sandbox using the host's DSPy and the Pyodide build.
- One thread owns one interpreter (`_check_thread_ownership`); a protocol or process failure is terminal and ends the session.

### 4. The guest side

`sandbox_guest.py` is what runs inside Pyodide. It provides:

- **`Wire`**: an encoder/decoder for values crossing the boundary. It handles primitives, enums, objects (by class if the other side has it, otherwise by field name), tools, codecs, refs.
- **`HostLM`**: an `LM`-shaped object whose `__call__` sends the request to the host and returns the reply. `copy` keeps local option overrides.
- **`HostAdapter`**: an adapter whose calls are proxied to the host.
- **`HostTool`**: a tool whose function stays on the host.
- **`HostInterpreter`**: the sandbox-side view of the interpreter (start, execute, shutdown).
- **`HostTrace`**: a trace list that forwards appends to the host.
- **`install()` / `bind()`**: install the shims, then bind the host's objects for one call.
- **`run_forward(...)`**: the entry point the host calls to execute a module's `forward` inside the sandbox.

`sandbox_serializable.py` lets a class define its own crossing format (`SandboxSerializable`), so the codec stays generic.

`sandbox_bundle.py` caches the expensive setup: the Pyodide stdlib, the wheel bundle (DSPy and its dependencies) and a snapshot. It is keyed by content and pruned by last use, so repeated sandbox starts are fast.

### 5. InterpreterPool

`InterpreterPool(factory=PythonInterpreter, size=1)`:

- On construction it starts `size` interpreters in daemon threads.
- Each call pops one ready interpreter and immediately starts a replacement.
- If none is ready, it returns a fresh, unstarted interpreter from the factory.
- Idle interpreters are shut down by `close()`, at garbage collection (via `weakref.finalize`) and at exit.
- Copies of a program share the pool; pickling a program saves just `(factory, size)` and rebuilds the pool on load.
- An idle `PythonInterpreter` with DSPy loaded costs roughly 400 MB, so size is a memory decision.

### 6. Streaming

`streamify(program, status_message_provider=None, stream_listeners=None, include_final_prediction_in_output_stream=True, is_async_program=False, async_streaming=True)` returns a callable that produces an async generator.

How it works:

1. If listeners were given, `find_predictor_for_stream_listeners` maps each listener to the predictor it watches.
2. The program is made async (`acall`, or `asyncify` around a sync program).
3. A `StatusStreamingCallback` is appended to the callbacks.
4. Each call creates an anyio memory stream and runs the program in a task group with `settings.context(send_stream=stream, callbacks=..., stream_listeners=...)`.
5. Values arriving on the channel are dispatched:
   - `_StreamSignature` → attach the signature to the right listeners; finalize a previous stream if the listener is reusable.
   - LM stream chunk (`EngineChunk`) → with no listeners, yield it directly; otherwise give it to each listener, which yields a `StreamResponse` only when its target field's text is complete enough.
   - `StatusMessage` → yield.
   - `Prediction` → finalize all listeners, flush remaining tokens, yield the prediction (subject to `include_final_prediction_in_output_stream`), then stop.
   - Anything else → pass through.
6. `apply_sync_streaming` converts the async generator to a sync one with a producer thread and a queue. `streaming_response` converts it to OpenAI-compatible `data: {...}` SSE chunks, ending with `data: [DONE]`.

`StreamListener(signature_field_name, predict=None, predict_name=None, allow_reuse=False)` parses chunks for one field. It knows the start and end markers of each adapter:

| Adapter | Start | End |
| - | - | - |
| `ChatAdapter` | `[[ ## field ## ]]` | the next `[[ ## ... ## ]]` |
| `JSONAdapter` | `"field":` | a comma or closing brace |
| `XMLAdapter` | `<field>` | `</field>` |

It buffers until it can tell whether a partial token could be the end marker, so a token split like `</fi` + `eld>` is not emitted early. It also records `cache_hit` and `stream_start`, which `streamify` uses to decide whether to yield the final prediction.

### 7. Concurrency utilities

- **`ParallelExecutor(num_threads, max_errors, timeout, straggler_limit, compare_results)`**: a thread pool with a progress bar. Exceptions are caught per item and counted; when the count reaches `max_errors` the remaining jobs are cancelled. Results keep input order, with `None` for failures. A straggler (a task still running past `timeout` when few tasks remain) is resubmitted once. Settings and callback context are propagated into each thread. `num_threads=1` takes a sequential path with the same semantics.
- **`asyncify(program)`**: wraps a sync callable into an async one using `anyio.to_thread.run_sync` with a `CapacityLimiter` sized by `settings.async_max_workers`. It copies the current thread-local settings overrides into the worker thread.
- **`syncify(program)`**: the reverse for modules that implement `aforward`; either patches `forward` in place or returns a wrapper module. `run_async` handles an already-running loop (Jupyter) with `nest_asyncio`.
- **`Unbatchify(batch_fn, max_batch_size, max_wait_time)`**: gives a single-item interface over a batched function. Calls queue up in a worker thread, which waits up to `max_wait_time` or `max_batch_size` items, runs `batch_fn` once, and resolves each caller's future.

```mermaid
sequenceDiagram
    participant U as user
    participant S as streamify
    participant P as program
    participant L as StreamListener
    U->>S: __call__(**inputs)
    S->>P: run in task group with send_stream
    P-->>S: _StreamSignature(field)
    S->>L: set_signature
    P-->>S: EngineChunk(text)
    S->>L: receive(chunk)
    L-->>U: StreamResponse (complete text piece)
    P-->>S: Prediction
    S->>L: finalize
    S-->>U: Prediction
```

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `CodeInterpreter` | `code_interpreter.py` | `tools`, `start`, `execute`, `shutdown`, `execution_instructions`. |
| `FinalOutput` | `code_interpreter.py` | The submitted outputs; compared by value. |
| `LocalInterpreter` | `local_interpreter.py` | `tools`, `output_fields`, `execution_timeout`, process, response queue. |
| `PythonInterpreter` | `python_interpreter.py` | Deno process, request ids, mounted files, registered tools. |
| `HostLM`, `HostAdapter`, `HostTool`, `HostTrace` | `sandbox_guest.py` | Guest-side proxies that forward to the host. |
| `InterpreterPool` | `interpreter_pool.py` | `_factory`, `_size`, `_ready` queue, `_starting`, finalizer. |
| `StreamListener` | `streaming_listener.py` | Target field, adapter identifiers, buffers, `stream_start`, `stream_end`, `cache_hit`. |
| `StatusMessage` | `messages.py` | A status update yielded by the stream. |
| `ParallelExecutor` | `parallelizer.py` | Threads, error budget, timeout, straggler limit, failed indices. |

## Pseudocode

```python
# simplified from streamify._stream_program
async def _stream_program(args, kwargs):
    send, receive = anyio.create_memory_object_stream(16)
    async with anyio.create_task_group() as tg, send, receive:
        tg.start_soon(generator, args, kwargs, send)   # runs program under settings.context
        async for value in receive:
            if isinstance(value, _StreamSignature):
                for l in listeners_for(value.predict_id): l._set_signature(value.signature)
            elif _is_lm_stream_chunk(value):
                for l in listeners_for(value.predict_id):
                    if out := l.receive(value): yield out
            elif isinstance(value, StatusMessage):
                yield value
            elif isinstance(value, Prediction):
                for l in stream_listeners:
                    if out := l.finalize(): yield out
                yield value
                return

# simplified from InterpreterPool.__call__
def __call__(self):
    try:
        interpreter = self._ready.get_nowait()
    except queue.Empty:
        interpreter = None
    self._refill()                       # start a replacement in the background
    return interpreter or self._factory()
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `interpreter_factory` | `Flex`, `RLM` | Class, instance, callable or `InterpreterPool`. |
| `size` | `InterpreterPool` | Pre-started interpreters (about 400 MB each). |
| `execution_timeout` | `LocalInterpreter` | Per-execution limit; a timeout kills the session. |
| `tools`, `output_fields` | interpreters | Host functions exposed to code; typed `SUBMIT` fields. |
| `max_iters` | code-running modules | Code-execution rounds before stopping. |
| `stream_listeners` | `streamify` | Fields to stream as they are produced. |
| `status_message_provider` | `streamify` | Custom status text. |
| `include_final_prediction_in_output_stream` | `streamify` | Yield the final `Prediction` when listeners captured text. |
| `async_streaming` | `streamify` | Async generator or sync generator. |
| `num_threads` | `ParallelExecutor` / settings | Worker threads. |
| `max_errors` | `ParallelExecutor` / settings | Error budget before cancelling. |
| `timeout`, `straggler_limit` | `ParallelExecutor` | Straggler resubmission. |
| `async_max_workers` | settings | Capacity limiter for `asyncify`. |
| `max_batch_size`, `max_wait_time` | `Unbatchify` | How long and how many items a batch collects. |

## How it connects

- **To modules** (section 02): `Flex` and `RLM` are modules that call an interpreter in their `forward`; streaming wraps any module.
- **To the predict path** (section 03): `HostLM` and `HostAdapter` in the sandbox are the same `LM` and adapter interfaces, just proxied.
- **To adapters** (section 04): streaming listeners parse the wire format of each adapter.
- **To LM clients** (section 05): stream chunks are `EngineChunk`s from the streaming engine; `HostLM` forwards calls to the host LM.
- **To settings and callbacks** (section 06): `streamify` uses `settings.context`; `ParallelExecutor` and `asyncify` copy settings into worker threads; status messages are callbacks.
- **To evaluation** (section 11): `Evaluate` runs on `ParallelExecutor`.
- **To tools** (section 12): tools registered in an interpreter are the same `Tool` objects the sandbox calls back.

## Not confirmed

- None.
