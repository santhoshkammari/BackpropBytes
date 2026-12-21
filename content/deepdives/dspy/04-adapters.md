# 04. Adapters: turning signatures into prompts and responses into fields

> Scope: `dspy/adapters/` (`base.py`, `chat_adapter.py`, `json_adapter.py`, `xml_adapter.py`, `baml_adapter.py`, `two_step_adapter.py`, `decision.py`, `decision_state.py`, `utils.py`, `types/`). Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    A["Adapter (base.py)"] --> C["ChatAdapter: [[ ## field ## ]] markers"]
    C --> J["JSONAdapter: response_format schema"]
    C --> X["XMLAdapter: XML tags (default)"]
    C --> B["BAMLAdapter: schema in comments"]
    A --> T["TwoStepAdapter (deprecated)"]
    D["DecisionAdapter"] -.wraps.-> C
    A --> TY["types/: Image, Tool, History, Reasoning, ..."]
    A --> P["Prompt(system, messages)"]
    P --> R["build_request -> lm15 Request"]
```

An adapter sits between a `Signature` and a language model. It writes the prompt and reads the answer. DSPy ships a small family of adapters, all built on one base class.

## What this part does

The adapter answers four questions for every call:

1. **What text do I send?** A system message (field descriptions, field structure, task instructions) and a list of user/assistant messages (demos, history, current inputs).
2. **What extra options do I set?** For example a JSON schema as `response_format`, or native tool definitions.
3. **How do I read the reply?** Parse the raw text into the signature's output fields, with their Python types.
4. **What do I do when parsing fails?** Raise a typed `AdapterParseError`, or fall back to another adapter.

Input: a signature, demos, input values, an LM object, and LM options. Output: a `Prompt` for the request, then a list of parsed dicts, one per candidate.

## File map

| Path | What it holds |
| - | - |
| `adapters/base.py` | `Prompt`, `user_message`, `prompt_to_openai_messages`, `Adapter` (`__call__`, `acall`, `format`, `_call_preprocess`, `_call_postprocess`, `format_demos`, `format_conversation_history`, `parse`, `_candidate_calls`). |
| `adapters/chat_adapter.py` | `ChatAdapter`, `FieldInfoWithName`. Marker-based format, JSON fallback. |
| `adapters/json_adapter.py` | `JSONAdapter`, `_get_structured_outputs_response_format`. |
| `adapters/xml_adapter.py` | `XMLAdapter`, `_XMLParser`, `_XMLPrefixParser`, `_XMLScalarParser`, `_literal_fields`. The default adapter. |
| `adapters/baml_adapter.py` | `BAMLAdapter`: renders a simplified type schema in comments. |
| `adapters/two_step_adapter.py` | `TwoStepAdapter`: a second LM extracts fields. Deprecated in 3.5. |
| `adapters/decision.py` | `DecisionAdapter`, `resolve_adapter`, `record_evidence`. |
| `adapters/decision_state.py` | `DecisionState`: per-field decision criteria and types. |
| `adapters/utils.py` | `_get_adapter`, `format_field_value`, `parse_value`, `translate_field_type`, `serialize_for_json`, `get_field_description_string`. |
| `adapters/types/` | Custom field types: `Image`, `Audio`, `File`, `Tool`, `ToolCalls`, `ToolCallResults`, `History`, `Reasoning`, `Code`, `Citations`, `BoundingBox`, `Type`. |

## How it works, step by step

### 1. The base contract

`Adapter.__init__` stores `callbacks`, `use_native_function_calling`, `parallel_tool_calls` and `native_response_types` (default `[Citations, Reasoning]`).

`__init_subclass__` wraps every subclass's `format` and `parse` with `@with_callbacks`. That is how callbacks see the rendered prompt and the parsed output without the adapter code knowing about them.

`Adapter.format` is a template method:

1. Remap reasoning fallback names in demos and `History` inputs.
2. If the signature has a `History` input field, delete it from the signature used for formatting, and build conversation messages from it.
3. Compute the system message. If the template key is cacheable, it uses an `lru_cache`d helper; otherwise it calls `format_system_message` directly.
4. Add demo messages with `format_demos`.
5. Add the current input as a user message, with a `main_request=True` suffix reminder of the output format.
6. Return `Prompt(system=..., messages=(...))`.

Subclasses implement `format_field_description`, `format_field_structure`, `format_task_description`, `format_user_message_content` and `format_assistant_message_content`. `parse` is abstract too.

### 2. ChatAdapter: field markers

`ChatAdapter` uses text markers:

```
[[ ## question ## ]]
What is 2+2?

[[ ## answer ## ]]
...
[[ ## completed ## ]]
```

- `format_field_description` lists input and output fields with their descriptions.
- `format_field_structure` shows the marker layout and ends with a `completed` marker.
- `parse` splits the completion by lines that match `[[ ## name ## ]]`. Each section becomes one field, converted by `parse_value` to its annotated type. If a field is missing or conversion fails, it raises `AdapterParseError`.
- Its `__call__` wraps the base call in `adapter_fallback_scope()`. On `AdapterParseError`, if no stream output has been sent, the adapter is not already a `JSONAdapter`, and `use_json_adapter_fallback` is true, it retries once with a `JSONAdapter`.

### 3. JSONAdapter: structured outputs

`JSONAdapter` subclasses `ChatAdapter`. In `_call_preprocess` it calls `_prepare_response_format`:

- If the LM does not support `response_format`, nothing changes.
- It sets `response_format = {"type": "json_object"}` when an output field is an open-ended `dict`, when tool calls need JSON without native function calling, or when the LM has no structured-output support.
- Otherwise it builds a pydantic model from the output fields (`_get_structured_outputs_response_format`) and uses its JSON schema. The helper forces every property into `required` and sets `additionalProperties: false`, as OpenAI Structured Outputs demands.

`parse` runs `json_repair.loads` on the completion. If that is not a dict, it searches for the first `{...}` block with a recursive regex and tries again. Then each field is cast with `parse_value`.

### 4. XMLAdapter: the default

`XMLAdapter` (also a `ChatAdapter` subclass) uses tags:

```
<question>
What is 2+2?
</question>

<answer>
4
</answer>
```

Its promises:

- Field text need not be valid XML. Code, HTML and prose pass through without escaping.
- Scalar output fields are parsed by a fast regex path (`_literal_fields`) when they are complete and ordered.
- Complex annotations (`list`, `dict`, pydantic models, TypedDict) get a real nested XML shape, generated from the JSON schema (`_xml_schema`) and read back by a schema-directed parser (`_XMLParser`, `_XMLScalarParser`, `_elements_to_value`).
- A leading thought block (`_XMLPrefixParser`) is accepted before the fields.
- A fenced code block around the XML is tolerated.

On any parse problem it raises `AdapterParseError` with the raw response attached.

### 5. BAMLAdapter and TwoStepAdapter

`BAMLAdapter` renders the output type as a BAML-style schema in comments, aiming for better structured outputs from smaller models.

`TwoStepAdapter` is deprecated since 3.5. It asks a first LM to reason in prose, then a second LM (the extraction LM, often a small model) to read the answer into the output fields. Its own docstring says to prefer `JSONAdapter` or `XMLAdapter`.

### 6. Decision outputs

`resolve_adapter` checks whether the signature has `Noul`, `Choice` or `Score` output fields. If the LM declares `supports_decision_requests` or such fields exist, it wraps the chosen adapter in `DecisionAdapter`. That adapter renders the questions and criteria and decodes the evidence with confidence values. `DecisionState` holds the per-field criteria. `record_evidence()` collects `(predictor, field, evidence)` entries for the whole call tree.

### 7. Custom types

`dspy/adapters/types/` holds field annotations that are more than scalars. Each is a `Type` subclass with hooks:

- `format()`: how to write the value into a prompt.
- `parse_lm_response()`: how to read it from a raw response.
- `adapt_to_native_lm_feature()`: how to hand it to a native LM feature (image parts, citations, reasoning).

Examples: `Image` and `Audio` become content parts; `Tool` and `ToolCalls` connect to function calling; `History` becomes conversation turns; `Reasoning` maps to the model's reasoning output.

```mermaid
flowchart LR
    SIG["Signature fields"] --> FMT["adapter.format"]
    DEMOS["demos"] --> FMT
    IN["inputs"] --> FMT
    FMT --> PROMPT["Prompt(system, messages)"]
    PROMPT --> REQ["build_request"]
    REQ --> LM["LM call"]
    LM --> RESP["Response text"]
    RESP --> PARSE["adapter.parse"]
    PARSE --> DICT["dict of output fields"]
    DICT --> PRED["Prediction"]
    PARSE -- error --> ERR["AdapterParseError"]
    ERR -. JSONAdapter retry .-> LM
```

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `Prompt` | `base.py` | `messages: tuple[Message, ...]`, `system: str or tuple or None`. |
| `Adapter` | `base.py` | `callbacks`, `use_native_function_calling`, `parallel_tool_calls`, `native_response_types`. |
| `FieldInfoWithName` | `chat_adapter.py` | NamedTuple: `name`, `info` (a pydantic `FieldInfo`). |
| `_XMLParser` | `xml_adapter.py` | Schema-directed XML traversal state: `parent`, `schema`, `definitions`, `boundary`, `single`, `text`. |
| `DecisionState` | `decision_state.py` | Per-field decision type, criteria, question text. |

## Pseudocode

```python
# simplified from Adapter.__call__ and ChatAdapter.parse
def __call__(self, lm, lm_kwargs, signature, demos, inputs):
    processed = self._call_preprocess(lm, lm_kwargs, signature, inputs)  # native tools, reasoning
    prompt = self.format(processed, demos, inputs)                        # Prompt(system, messages)
    request = build_request(lm, prompt, lm_kwargs)
    responses = [lm(req, **opts) for req, opts in _candidate_calls(lm, lm_kwargs, request)]
    return self._call_postprocess(processed, signature, responses)

def parse(self, signature, completion):
    sections = split_on_markers(completion, r"\[\[ ## (\w+) ## \]\]")
    fields = {}
    for name, text in sections:
        if name in signature.output_fields:
            fields[name] = parse_value(text, signature.output_fields[name].annotation)
    if fields.keys() != signature.output_fields.keys():
        raise AdapterParseError(...)
    return fields
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `settings.adapter` | `dspy.configure(adapter=...)` | Adapter instance. Default `XMLAdapter(use_native_function_calling=True)`. |
| `use_native_function_calling` | adapter constructor | Let the LM handle tools natively. |
| `native_response_types` | adapter constructor | Output types filled from native response features. |
| `parallel_tool_calls` | adapter constructor | Ask the provider for parallel tool calls. |
| `use_json_adapter_fallback` | `ChatAdapter` | Retry with JSON on a parse error (default true). |

## How it connects

- **From `Predict`** (section 03): `Predict.forward` calls the adapter as a function.
- **From signatures** (section 01): the adapter reads `input_fields`, `output_fields`, `instructions` and field metadata.
- **To LM clients** (section 05): the adapter builds an lm15 `Request` and calls the `BaseLM`.
- **To tooling** (section 12): `Tool` and `ToolCalls` fields drive native function calling.
- **To streaming** (section 13): adapters emit `_StreamSignature` events when a stream is active.

## Not confirmed

- None.
