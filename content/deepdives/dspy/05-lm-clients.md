# 05. LM clients: requests, engines, execution and caching

> Scope: `dspy/clients/` (`base_lm.py`, `lm.py`, `execution.py`, `requests.py`, `engines/`, `backend_selection.py`, `cache.py`, `capabilities.py`, `errors.py`, `call_result.py`, `costs.py`, `embedding.py`, `lm_local.py`, `provider.py`, `lm15_boundary.py`) and `dspy/lm15.py`. Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    AD["Adapter"] --> REQ["build_request: Prompt + options -> lm15 Request"]
    REQ --> BL["BaseLM.__call__"]
    BL --> PREP["execution.prepare"]
    PREP --> EXEC["execution.execute"]
    EXEC --> CACHE{"cache hit?"}
    CACHE -- yes --> FIN["execution.finalize"]
    CACHE -- no --> SEL["backend_selection.select_backend"]
    SEL --> NAT["LM15Engine (native lm15)"]
    SEL --> LIT["LiteLLMEngine (compat)"]
    SEL --> CUS["Custom Engine"]
    NAT --> RESP["Response"]
    LIT --> RESP
    CUS --> RESP
    RESP --> RETRY["retry on transient errors"]
    RETRY --> STORE["store in cache"]
    STORE --> FIN
    FIN --> OUT["Response or outputs"]
```

The LM layer is a stack: adapters build a canonical `Request`, `BaseLM` runs it, `execution.py` owns everything around one attempt (cache, retries, usage, history), and an *engine* does the single HTTP attempt.

## What this part does

`dspy.LM` is the object you pass to `dspy.configure(lm=...)`. In DSPy 3.5 it no longer speaks OpenAI-style `messages`; it speaks the `lm15` request/response types that are vendored under `dspy/_vendor/lm15/` and re-exported by `dspy/lm15.py`.

The layer's job:

- **Normalize** a prompt and generation options into one `Request`.
- **Route** the request to a backend: the native lm15 engine, the LiteLLM compatibility engine, or a custom engine.
- **Own the policy**: response caching, retries with backoff, multiple candidates, usage accounting, history, callbacks, streaming.
- **Translate errors** from provider SDK vocabulary into DSPy's public error classes.

Engines stay dumb on purpose. The engine contract says it: one request in, one response out, no cache, no retries, no callbacks.

## File map

| Path | What it holds |
| - | - |
| `dspy/clients/base_lm.py` | `BaseLM`: `__call__`, `acall`, capability properties, `dump_state`/`load_state`, history. |
| `dspy/clients/lm.py` | `LM(BaseLM)`: model string, engine selection, provider/finetuning options. |
| `dspy/clients/execution.py` | `prepare`, `execute`, `aexecute`, `finalize`, `PreparedCall`, retry and pricing logic. |
| `dspy/clients/requests.py` | `build_request`: Prompt + OpenAI-style options -> lm15 `Request`. |
| `dspy/clients/backend_selection.py` | `select_backend`, `resolve`, `compatibility_model`, `CLIENT_KEYS`, `NATIVE_CLIENT_KEYS`. |
| `dspy/clients/engines/` | `base.py` (Engine protocol), `lm15_engine.py` (native), `litellm_engine.py` (compat), `dummy_engine.py`, `streaming.py`, `stream_guard.py`, `lifecycle.py`, `litellm_errors.py`. |
| `dspy/clients/cache.py` | `Cache`: memory LRU plus diskcache `FanoutCache`. |
| `dspy/clients/capabilities.py` | `Capabilities` and adapter-facing hints: function calling, reasoning, response schema. |
| `dspy/clients/errors.py` | `ERROR_MAPPING` from lm15 errors to DSPy public errors. |
| `dspy/clients/call_result.py` | `CallResult`: responses, outputs, usage, cost, cache hit. |
| `dspy/clients/costs.py` | `estimate_cost` from model pricing metadata. |
| `dspy/clients/lm15_boundary.py` | Conversion helpers between lm15 objects and DSPy views (history messages, request snapshots). |
| `dspy/clients/embedding.py` | `Embedder`: hosted OpenAI-compatible embeddings or a custom callable, with caching. |
| `dspy/clients/lm_local.py` | `LocalProvider`: launch and finetune local models with SGLang. |
| `dspy/clients/provider.py` | `Provider`, `TrainingJob`, `ReinforceJob` base classes. |
| `dspy/lm15.py` | Re-exports the vendored lm15 types and adds `register_provider`, `ModelSupport`, pricing types. |

## How it works, step by step

### 1. The request/response vocabulary

`dspy.lm15` re-exports objects from the vendored `lm15` package: `Request`, `Response`, `Message`, `Config`, `StreamEvent`, error classes, and provider definitions. A `Request` carries:

- `model`
- `system` (instruction text or content parts)
- `messages` (user, assistant, tool turns)
- `config` (sampling options, `seed`, `cache`, `logprobs`, `extensions`)

A `Response` carries output text, tool calls, reasoning parts, usage, finish reason and logprobs.

`build_request(lm, prompt, options)` in `requests.py` is the single converter. It splits options into three groups:

- **Execution controls** (`cache`, `rollout_id`, `n`) stay with DSPy and never enter the request.
- **Client settings** (`api_key`, `api_base`, `timeout`, ...) stay with the engine.
- **Everything else** becomes `Config`, with provider-specific keys placed in `Config.extensions` when lm15 has no field for them.

### 2. The engine contract

`engines/base.py` defines it in a `Protocol`:

```python
class Engine(Protocol):
    def complete(self, request: Request) -> Response: ...
```

Optional parts: `stream(request) -> Iterator[StreamEvent]`, and async versions `acomplete` / `stream` for `AsyncEngine`. `validate_engines` checks that a custom object actually implements them.

Three engines ship:

| Engine | File | Role |
| - | - | - |
| `LM15Engine` | `lm15_engine.py` | Native. Uses the vendored lm15 provider HTTP clients (OpenAI, Anthropic, Gemini, ...). |
| `LiteLLMEngine` | `litellm_engine.py` | Compatibility. Sends through LiteLLM for providers or options the native engine cannot map. |
| `DummyEngine` | `dummy_engine.py` | Test engine with scripted responses. |

### 3. Backend selection

`select_backend(lm, options, request)` in `backend_selection.py` decides which engine handles this call. It does no I/O:

1. Merge client settings from `lm.kwargs` and the call options.
2. Unless the engine is forced to `litellm`, try to resolve the model string with `resolve(lm)` (an offline route lookup through the lm15 registry).
3. If a declared provider or model string is unknown, fall back to compatibility. With `engine="lm15"` it raises instead.
4. If `model_type` is `"auto"`, choose `"responses"` for OpenAI-style Responses providers, else `"chat"`.
5. If the request carries provider options the native engine cannot map, switch to LiteLLM, unless the engine is forced.
6. If the only client settings are the native ones (`api_key`, `api_base`, `base_url`, `timeout`), keep the native engine; otherwise fall back.

The result is a `BackendSelection(native, resolution, clients, model_type)`.

### 4. Execution: prepare, execute, finalize

`BaseLM.__call__` is three lines:

```python
call = prepare(self, prompt, options, cache=cache, rollout_id=rollout_id)
return finalize(self, call, execute(self, call))
```

**`prepare`** validates the inputs, separates options, snapshots the request, and returns a `PreparedCall(request, prompt, options, cache, rollout_id, n, asynchronous)`. `PreparedCall.key(lm)` builds the cache key: the serialized request, model type, rollout id, client settings, and `n` when it is not 1.

**`execute`**:

1. Reads the cache. A hit returns immediately.
2. Selects the engine.
3. For each candidate (index 0 to n-1; seeded requests increment the seed per candidate):
   - For each retry attempt (0 to `num_retries`):
     - Call the engine, either `complete()` or `stream()` when streaming is active.
     - On success, break.
     - On error, retry only if it is retryable and attempts remain. Sleep `retry_after` if the error carries one, else `min(2 ** attempt, 60)` seconds.
   - Estimate cost after the call, outside the retry region.
4. Combine candidate results and store them in the cache.

Retries stop once any stream chunk was emitted (`state.retry_blocked`), because the user already saw output.

**`finalize`** adds usage to the active tracker (skipped on cache hits), appends a history entry (prompt, messages, options, request, response, outputs, usage, cost, timestamp, model), and returns either the output list (string prompts) or the `Response` (request prompts).

### 5. Caching

`Cache` has two levels:

1. In-memory `cachetools.LRUCache`.
2. On-disk `diskcache.FanoutCache` under `DSPY_CACHE_DIR` (default from `dspy.utils.caching.default_cache_dir()`), size limit `DSPY_CACHE_LIMIT` (30 GB by default).

Keys are JSON-serialized dicts hashed with sha256. Values are stored with a format marker and loaded with restricted unpickling by default. The key deliberately ignores `api_key`, `api_base` and `base_url` (`IGNORED_CACHE_KEYS`), so the same logical call hits the same entry across endpoints and machines.

`dspy.configure_cache(...)` replaces the global cache. `dspy.cache` is that global.

### 6. Errors and capabilities

`errors.py` defines `ERROR_MAPPING`, ordered from specific lm15 exceptions to DSPy public ones: `ContextLengthError -> ContextWindowExceededError`, `AuthError -> LMAuthError`, `RateLimitError -> LMRateLimitError`, and so on. Unknown subclasses inherit the nearest known parent; an unknown root error fails closed (no retry). `error_boundary(model, provider)` is the context manager that applies the mapping.

`capabilities.py` answers what the selected backend can do: function calling, reasoning, response schema, supported parameter names, tool-result media types. Adapters query this through `BaseLM` properties (`supports_function_calling`, `supports_reasoning`, `supports_response_schema`, `supported_params`). Unknown is treated as false.

### 7. Streaming

When `settings.send_stream` is set and the engine implements `stream`, `execution.py`:

- Creates a `StreamAccumulator` for the request.
- Pushes every event into it.
- On the `end` event, assembles the final `Response`.
- Passes chunks through `ListenerBridge` and sends them to the stream with `anyio.from_thread.run`.

`stream_guard.py` checks that a stream ends correctly and never turns an error event into a response.

### 8. Other pieces

- **`costs.py`** looks up pricing metadata for the provider and model and fills `CallResult.cost` and `cost_details`. Pricing is advisory: a failure there never fails the call.
- **`embedding.py`** has `Embedder`, which supports OpenAI-compatible embedding endpoints or a user callable, batches inputs, and uses DSPy's cache.
- **`lm_local.py`** has `LocalProvider`, which can launch a local SGLang server and finetune it.
- **`provider.py`** defines the `Provider`, `TrainingJob` and `ReinforceJob` interfaces used by finetuning (section 10).
- **`lm15.py`** also holds `register_provider(...)`, which lets you declare a custom provider for the native router.

```mermaid
sequenceDiagram
    participant P as Predict
    participant A as Adapter
    participant L as BaseLM
    participant E as execution
    participant G as Engine
    P->>A: adapter(lm, kwargs, signature, demos, inputs)
    A->>A: format + build_request
    A->>L: lm(request, **options)
    L->>E: prepare
    E->>E: cache lookup
    E->>G: complete(request)
    G-->>E: Response or lm15 error
    E->>E: retry if transient, price, store
    E-->>L: CallResult
    L-->>A: Response
    A-->>P: parsed dicts
```

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `BaseLM` | `base_lm.py` | `model`, `model_type`, `cache`, `callbacks`, `num_retries`, `kwargs`, `history`, engine specs. |
| `LM` | `lm.py` | Adds provider and finetuning options; `engine="auto"` by default. |
| `PreparedCall` | `execution.py` | `request`, `prompt`, `options`, `cache`, `rollout_id`, `n`, `asynchronous`. |
| `BackendSelection` | `backend_selection.py` | `native`, `resolution`, `clients`, `model_type`. |
| `Capabilities` | `capabilities.py` | `function_calling`, `reasoning`, `response_schema`, `params`, `tool_result_media`. |
| `CallResult` | `call_result.py` | `responses`, `outputs`, `usage`, `cost`, `cost_details`, `cache_hit`. |
| `Cache` | `cache.py` | Memory LRU plus disk cache, with serialization rules. |

## Pseudocode

```python
# simplified from BaseLM.__call__ and execution.execute
def __call__(self, prompt=None, *, cache=None, rollout_id=None, **options):
    call = prepare(self, prompt, options, cache=cache, rollout_id=rollout_id)
    return finalize(self, call, execute(self, call))

def execute(lm, call):
    if (hit := cache_get(call.key(lm))) is not None:
        return hit
    engine, provider = select_engine(lm, call)
    results = []
    for candidate in call.candidates():            # n requests
        for attempt in range(lm.num_retries + 1):
            try:
                response = engine.complete(candidate.request)
                results.append(to_call_result(response))
                break
            except Exception as exc:
                if attempt == lm.num_retries or not is_retryable(exc):
                    raise
                sleep(retry_after(exc) or min(2 ** attempt, 60))
        price(results[-1])
    result = results[0] if len(results) == 1 else combine(results)
    cache_put(call.key(lm), result)
    return result
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `model="provider/model"` | `dspy.LM(...)` | lm15 model string, or a registered provider. |
| `model_type` | `dspy.LM(...)` | `"auto"`, `"chat"`, `"responses"`, `"text"`. |
| `engine` | `dspy.LM(...)` | `"auto"`, `"lm15"`, `"litellm"`, or a custom engine object. |
| `cache=True` / `cache=False` | LM or per call | Use the response cache. |
| `num_retries` | `dspy.LM(...)` | Retry attempts for transient errors (default 3). |
| `rollout_id` | per call | Distinguish otherwise identical cached requests. |
| `temperature`, `max_tokens`, `top_p`, ... | LM or per call | Generation defaults, merged into `Config`. |
| `api_key`, `api_base`, `base_url`, `timeout` | LM or per call | Client settings, owned by engines. |
| `DSPY_CACHE_DIR`, `DSPY_CACHE_LIMIT` | environment | Cache location and size. |
| `dspy.configure_cache(...)` | Python | Replace the global cache. |
| `register_provider(...)` | `dspy.lm15` | Declare a custom provider for the native router. |

## How it connects

- **From adapters** (section 04): the adapter builds the `Request` and calls the LM once per candidate.
- **To settings** (section 06): `settings.send_stream`, `caller_predict`, `usage_tracker`, `max_history_size` and `disable_history` are read inside execution.
- **To tools** (section 12): native function calling becomes `Config.tools`; tool calls come back on the `Response`.
- **To finetuning** (section 10): `BootstrapFinetune` and `GRPO` use `Provider`, `TrainingJob` and `ReinforceJob`.
- **To caching and callbacks**: `BaseLM.__call__` is wrapped by `with_callbacks`, so LM callbacks see every raw request and response.

## Not confirmed

- None.
