# 03. The Predict call path: from a module call to parsed fields

> Scope: `dspy/predict/predict.py`, `dspy/predict/parameter.py`, `dspy/adapters/base.py` (`Adapter.__call__`, `format`, `_call_preprocess`, `_call_postprocess`, `_candidate_calls`), `dspy/adapters/utils.py` (`_get_adapter`). Source: DSPy commit 7137cc4.

## In one picture

```mermaid
sequenceDiagram
    participant U as User code
    participant M as Module.__call__
    participant P as Predict.forward
    participant A as Adapter.__call__
    participant L as BaseLM
    U->>M: predictor(question="...")
    M->>M: callbacks, caller_modules, usage tracking
    M->>P: forward(question="...")
    P->>P: _forward_preprocess
    P->>A: adapter(lm, lm_kwargs, signature, demos, inputs)
    A->>A: _call_preprocess, format, build_request
    A->>L: lm(request, **options) per candidate
    L-->>A: Response objects
    A->>A: _call_postprocess, parse
    A-->>P: list of dicts
    P->>P: _forward_postprocess: Prediction + trace
    P-->>U: Prediction
```

This is the hot path of every DSPy program. Everything else in the library either prepares this call (signatures, adapters, clients) or runs it many times (optimizers, evaluation).

## What this part does

`Predict` is the smallest useful DSPy module: one signature, one language model call, one `Prediction`.

- **Input:** keyword arguments that match the signature's input fields, plus optional control arguments `lm`, `demos`, `config`, `signature`.
- **Output:** a `Prediction` whose fields are the parsed output fields, plus completions and usage.

The class is both a `Module` (it can hold sub-modules and is callable) and a `Parameter` (optimizers can tune it). `ChainOfThought`, `ReAct` and most other modules are built on top of `Predict` or on the adapter layer directly.

## File map

| Path | What it holds |
| - | - |
| `dspy/predict/predict.py` | `Predict`: `__init__`, `reset`, `_forward_preprocess`, `forward`, `aforward`, `_forward_postprocess`, `_stream_context`, `dump_state`, `load_state`, `update_config`, type-check helpers. |
| `dspy/predict/parameter.py` | `Parameter`, the marker base class. |
| `dspy/adapters/base.py` | `Prompt`, `user_message`, `Adapter` with `__call__`, `acall`, `format`, `_call_preprocess`, `_call_postprocess`, `_candidate_calls`. |
| `dspy/adapters/utils.py` | `_get_adapter()`: the configured adapter or the default. |
| `dspy/adapters/decision.py` | `resolve_adapter()`: wraps the adapter when decision output types are present. |
| `dspy/clients/requests.py` | `build_request()`: turns a `Prompt` plus options into an lm15 `Request` (section 05). |

## How it works, step by step

### 1. Construction

```python
Predict(signature="question -> answer", temperature=0.2)
```

`__init__` calls `Module.__init__`, stores a random hex `stage` id, converts the signature with `ensure_signature`, sets `fields = {}` (used by decision outputs), stores `config = {"temperature": 0.2}`, then `reset()`:

- `self.lm = None` (falls back to `settings.lm` at call time)
- `self.traces = []`, `self.train = []`, `self.demos = []`

The signature is stored as a class, not an instance.

### 2. Calling

`Predict.__call__` rejects positional arguments with a message that lists the valid input names, then calls `Module.__call__` (section 02). That wrapper runs callbacks, pushes `self` onto `settings.caller_modules`, opens a usage tracker if `settings.track_usage` is set, and calls `forward`.

### 3. `_forward_preprocess`: resolve everything

`forward(**kwargs)` first calls `_forward_preprocess(kwargs)`. This pops four privileged keys and returns `(adapter, lm, config, signature, demos)`:

| Key | Meaning |
| - | - |
| `signature` | Override the predictor's signature for this one call. |
| `demos` | Override few-shot demonstrations. |
| `config` | Merged over `self.config`: LM generation options. |
| `lm` | Override the language model. |

Then it:

1. Picks `lm = kwargs.pop("lm", self.lm) or settings.lm`. Raises if it is `None` or a string, with an example of the correct `dspy.LM(...)` form.
2. Reads `temperature` and `n` from config or LM defaults. If `temperature` is unset or ≤ 0.15 and `n > 1`, sets `temperature = 0.7`, so multiple candidates differ.
3. Moves a `prediction` keyword argument into the LM config when it is the OpenAI predicted-outputs format.
4. Warns about input keys that are not in the signature, and about missing required input fields. Optional fields with defaults are filled in.
5. Warns on type mismatches when `settings.warn_on_type_mismatch` is on. `_check_type` is a stdlib replacement for `typeguard`.
6. Resolves the adapter: `resolve_adapter(lm, _get_adapter(), signature, self.fields, self.signature)`. `_get_adapter()` returns `settings.adapter` or `XMLAdapter(use_native_function_calling=True)`. `resolve_adapter` wraps it in `DecisionAdapter` when the signature has decision output types.

### 4. Adapter execution

`forward` calls `adapter(lm, lm_kwargs=config, signature=signature, demos=demos, inputs=kwargs)` inside `_stream_context()`. That context sets `settings.caller_predict` only when streaming is active and this predictor has listeners.

`Adapter.__call__` (in `adapters/base.py`) is the pipeline:

1. **`_call_preprocess`** decides what the model handles natively:
   - If native function calling is off, it drops `tools`, `tool_choice`, `parallel_tool_calls` from the options.
   - If it is on and the signature has a tool-call output field, it converts `dspy.Tool` inputs with `as_function_tool()`, sets `lm_kwargs["tools"]`, and removes the tool fields from the signature.
   - Native response types (citations, reasoning) adapt the signature and options.
   - Reasoning fallback fields are remapped.
   - It returns the *processed* signature; the original is kept for parsing.
2. **`format`** renders a `Prompt(system=..., messages=(...))`. `ChatAdapter` and `XMLAdapter` build the system text from field descriptions, field structure and task instructions, turn demos into user/assistant message pairs, insert history, and add the current user message.
3. **`build_request(lm, prompt, lm_kwargs)`** produces an lm15 `Request`. `_place_tool_result_media` moves media parts that the backend cannot carry inside tool results into a user message.
4. If streaming is on, it sends a `_StreamSignature` event with `id(settings.caller_predict)` and the signature.
5. **`_candidate_calls`** yields one `(request, options)` per candidate. With `n > 1`, a seeded request gets `seed + index`, and each candidate gets a distinct `rollout_id` tuple for cache identity.
6. For each candidate it calls `lm(candidate, **options)` (section 05).
7. **`_call_postprocess`** parses each `Response`:
   - Takes the text with `response_text(response)`.
   - If text is present and there are no tool calls, calls `self.parse(processed_signature, text)`.
   - On `AdapterParseError`, it attaches the original signature and remaps reasoning fallback names before re-raising.
   - Tool calls are decoded into `ToolCalls.from_dict_list`.
   - Reasoning fallback fields are moved back to their original names, defaults applied, missing output fields set to `None`.
   - Native response types are parsed from the raw response.
   - `logprobs` are copied when present.

It returns a list of dicts, one per candidate.

### 5. `_forward_postprocess`: wrap and trace

```python
pred = Prediction.from_completions(completions, signature=signature)
```

`completions` is the list of dicts, so `Prediction` keeps every candidate and exposes the first one as attributes. Then, if `settings.trace` is not `None` and `settings.max_trace_size > 0`, it appends `(self, inputs, pred)` to the trace. When the trace is full it pops the oldest entry first. The `_trace=False` input key skips recording. Optimizers and `Refine` read this trace.

```mermaid
flowchart TD
    K["kwargs"] --> POP["pop signature, demos, config, lm"]
    POP --> LM{"lm or settings.lm?"}
    LM -- none --> ERR["ValueError: no LM configured"]
    LM -- found --> N["temperature / n adjustment"]
    N --> VAL["warn: extra, missing, type mismatch"]
    VAL --> RES["resolve_adapter"]
    RES --> FMT["adapter.format -> Prompt"]
    FMT --> REQ["build_request -> Request"]
    REQ --> CAND["_candidate_calls: n requests"]
    CAND --> CALL["lm(request) per candidate"]
    CALL --> PARSE["_call_postprocess: parse each Response"]
    PARSE --> PRED["Prediction.from_completions"]
    PRED --> TRACE["append to settings.trace"]
```

### 6. Streaming context

`_stream_context()`:

- No `settings.send_stream` → a null context.
- Stream listeners exist but none belong to this predictor → disable streaming for this call with `settings.context(send_stream=None)`.
- Otherwise → `settings.context(caller_predict=self)`.

This stops one predictor from consuming another predictor's stream.

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `Predict` | `predict/predict.py` | `signature`, `fields`, `config`, `lm`, `demos`, `traces`, `train`, `stage`. |
| `Parameter` | `predict/parameter.py` | Empty marker class. |
| `Prompt` | `adapters/base.py` | Frozen dataclass: `messages: tuple[Message, ...]`, `system: str or tuple or None`. |
| `Adapter` | `adapters/base.py` | `callbacks`, `use_native_function_calling`, `parallel_tool_calls`, `native_response_types`. |

## Pseudocode

```python
# simplified from Predict.forward and Adapter.__call__
def forward(self, **kwargs):
    adapter, lm, config, signature, demos = self._forward_preprocess(kwargs)
    with self._stream_context():
        completions = adapter(lm, lm_kwargs=config, signature=signature, demos=demos, inputs=kwargs)
    return self._forward_postprocess(completions, signature, kwargs)

def _forward_preprocess(self, kwargs):
    signature = ensure_signature(kwargs.pop("signature", self.signature))
    demos = kwargs.pop("demos", self.demos)
    config = {**self.config, **kwargs.pop("config", {})}
    lm = kwargs.pop("lm", self.lm) or settings.lm
    if lm is None: raise ValueError("No LM is loaded ...")
    adapter = resolve_adapter(lm, _get_adapter(), signature, self.fields, self.signature)
    return adapter, lm, config, signature, demos

def __call__(self, lm, lm_kwargs, signature, demos, inputs):
    processed = self._call_preprocess(lm, lm_kwargs, signature, inputs)
    prompt = self.format(processed, demos, inputs)
    request = build_request(lm, prompt, lm_kwargs)
    responses = [lm(candidate, **options) for candidate, options in _candidate_calls(lm, lm_kwargs, request)]
    return self._call_postprocess(processed, signature, responses)
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `**config` on `Predict(...)` | `predict.py` | Default LM options for this predictor (`temperature`, `max_tokens`, `n`, ...). |
| `config={...}` | call | Per-call override, merged over `self.config`. |
| `lm=`, `demos=`, `signature=` | call | Per-call overrides. |
| `n` / `num_generations` | config or `LM(...)` | Number of candidates. With low temperature it is raised to 0.7. |
| `settings.adapter` | settings | Adapter to use. Default: `XMLAdapter(use_native_function_calling=True)`. |
| `settings.warn_on_type_mismatch` | settings | Enable input type warnings. |
| `settings.trace`, `settings.max_trace_size` | settings | Record `(predictor, inputs, prediction)` entries. |
| `_trace=False` | input kwargs | Skip trace recording for this call. |
| `cache`, `rollout_id` | config | Execution controls passed to the LM, not to the request (section 05). |

## How it connects

- **From `Module`** (section 02): `Predict` inherits `__call__`, `save`, `load`, `batch` and the parameter tree.
- **From `Signature`** (section 01): `ensure_signature` accepts a string or class; `_forward_preprocess` reads `input_fields`; the adapter reads all fields.
- **To adapters** (section 04): the adapter owns formatting and parsing; `Predict` only orchestrates.
- **To LM clients** (section 05): `lm(request, **options)` is the only call into the model layer.
- **To settings and callbacks** (section 06): `caller_modules`, `track_usage`, `trace`, `send_stream`, `caller_predict` all come from settings.
- **To optimizers** (sections 08 and 09): they read `predictor.demos`, `predictor.signature`, `predictor.traces` and write them back.

## Not confirmed

- The `stage` attribute is set to a random hex string in `Predict.__init__`, but no other code in this commit reads it. Its purpose is not confirmed from code.
