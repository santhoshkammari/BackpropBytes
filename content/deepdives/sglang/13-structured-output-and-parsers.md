# 13. Structured output and reasoning parsers

> Scope: `python/sglang/srt/function_call/` (50+ detector modules, `function_call_parser.py`, `base_format_detector.py`, `core_types.py`), `python/sglang/srt/parser/` (`reasoning_parser.py`, `template_manager.py`, `harmony_parser.py`, `answer_frame.py`, `response_template.py`, `chat_parsing/`, ...). Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["Chat request: messages, tools, response_format"] --> B["TemplateManager: render the chat template"]
  B --> C["Prompt token ids"]
  C --> D["Scheduler and model"]
  D --> E["Raw output text"]
  E --> F["ReasoningParser: split think content from answer content"]
  F --> G["FunctionCallParser: detect tool calls"]
  G --> H["ToolCallItem list or plain content"]
  H --> I["OpenAI response: content, reasoning_content, tool_calls"]
  J["Tool schemas plus tool_choice"] --> K["get_structure_constraint: structural tag"]
  K --> L["Grammar mask in sampling: constrain the answer or the tool call"]
  L --> D
  M["Detector map: model_type to detector class"] --> F
  N["ToolCallParserEnum: name to detector class"] --> G
```

The output side of a chat request is a pipeline of text transformations. A model emits one string that mixes reasoning, answer text and tool calls in a model-specific syntax. The parsers split it into the fields an OpenAI client expects, and the same schema information can be turned around into a grammar that constrains generation in the first place.

## What this part does

- **In:** a rendered prompt (from a chat template), the model's raw output text (streamed or complete), the tool schemas, `tool_choice`, `response_format`, and parser names.
- **Out:** structured fields: `content`, `reasoning_content`, `tool_calls` (name plus JSON arguments), and finish reasons; and, when constrained, a structural tag passed to the grammar backend.
- **Why it exists:** every model family invents its own markers for thinking and tool calls. Clients want one OpenAI shape. Detectors per family, behind two common interfaces, keep that mapping in one place and let it stream incrementally.

## File map

| Path | One line |
| - | - |
| `function_call/base_format_detector.py` | `BaseFormatDetector` ABC: `detect_and_parse`, `parse_streaming_increment`, `parse_streaming_segments`, `structure_info`, `get_structural_tag`, `finish`, `has_tool_call`. |
| `function_call/function_call_parser.py` | `FunctionCallParser`: the `ToolCallParserEnum` map, streaming and non-streaming entry points, structural-tag construction, answer-or-tools branch. |
| `function_call/core_types.py` | `ToolCallItem`, `StreamingParseResult`, `Tool`, `ToolChoice`. |
| `function_call/*_detector.py` | One detector per model syntax: `hermes`, `qwen25`, `qwen3_coder`, `llama32`, `mistral`, `deepseekv3/31/32/v4/v41`, `kimi*`, `glm*`, `gpt_oss`, `minimax*`, `pythonic`, and many more. |
| `function_call/parser_names.py` | The accepted `--tool-call-parser` names. |
| `parser/reasoning_parser.py` | `ReasoningParser`, `BaseReasoningFormatDetector`, `StreamingParseResult`, and the `DetectorMap` of reasoning formats. 3,000+ lines. |
| `parser/reasoning_parser_names.py` | The accepted `--reasoning-parser` names. |
| `parser/template_manager.py` | `TemplateManager`: load and detect chat/completion templates (Jinja, Python, JSON), suggest parsers. |
| `parser/python_chat_template.py`, `jinja_template_utils.py` | Template engines and helpers. |
| `parser/harmony_parser.py` | The Harmony channel format (gpt-oss style): `Event`, `Token`, `CanonicalStrategy`, `TextStrategy`. |
| `parser/answer_frame.py` | `AnswerFrame` and per-model frames (Inkling, Muse): the native message framing around constrained output. |
| `parser/response_template.py` | Response-template formats. |
| `parser/chat_parsing/` | Chat-template-based parsing helpers. |

## How it works, step by step

### 1. Rendering the prompt

`TemplateManager` (`template_manager.py`, line 64) loads the chat template: from `--chat-template` (a name, a Jinja file, a Python class or a JSON description), from the tokenizer, or guessed from the model path. It runs template detection (`_run_template_detection`) to learn properties such as whether the template reorders tool results, whether reasoning is forced, and which reasoning/tool parsers it suggests (`suggested_reasoning_parser`, `suggested_tool_call_parser`). The rendered string is then tokenized by the tokenizer manager (§02).

### 2. The reasoning parser

A model's "thinking" output is wrapped in markers (`<think>...</think>`, channel tags, or special tokens). `BaseReasoningFormatDetector` (`reasoning_parser.py`, line 74) holds a per-format marker table and two entry points:

- `detect_and_parse(text)` (line 198): non-streaming; returns a `StreamingParseResult` with `normal_text` (the answer) and `reasoning_text` (the thinking).
- `parse_streaming_increment(new_text)` (line 250): streaming; consumes one chunk and returns what is safe to emit now.

Streaming is the hard part. The parser must hold back a suffix that could still be the beginning of a marker (`_ends_with_partial_token`, line 358), so it never emits `...<thi` as answer text when `<think>` is still arriving. It also tracks whether a `<think>` was implicitly opened by the template (`get_self_opened_think_start_token_ids`), whether the answer block is already open (`ends_in_open_answer_block`), and what to do at `finish()` (line 382) when the stream ends mid-thinking.

`ReasoningParser` (line 2780) picks the detector from `DetectorMap` by `model_type`:

| Name | Detector |
| - | - |
| `deepseek-r1` | `DeepSeekR1Detector` |
| `qwen3`, `qwen3-thinking` | `Qwen3Detector` |
| `qwen4` | `Qwen4ReasoningDetector` |
| `glm45` | `Glm45Detector` |
| `kimi`, `kimi_k2`, `kimi_k3` | Kimi detectors |
| `gpt-oss` | `GptOssDetector` |
| `hunyuan`, `mistral`, `gemma4`, `inkling`, `cohere_command4`, ... | Their own detectors |

It also applies request-level overrides: `force_reasoning` for models that always think, continuation of an assistant message, and `force_nonempty_content` when a template asks for it.

### 3. The function-call parser

`BaseFormatDetector` (`base_format_detector.py`, line 37) is the tool-call analogue. Each detector knows its model's syntax and implements:

- `detect_and_parse(text, tools)` (line 112): find tool-call blocks in a complete output and turn them into `ToolCallItem`s.
- `parse_streaming_increment(new_text, tools)` (line 133) / `parse_streaming_segments` (line 354): same for a stream, holding back partial trigger tokens (`_ends_with_partial_token`, line 120).
- `structure_info()` (line 434): the begin/end/trigger tokens for each tool, used to build structural tags.
- `get_structural_tag(...)` (line 451) and `get_auto_tool_call_structural_tag(...)` (line 503): the grammar form of the tool-call format.
- `get_answer_structural_tag(...)` (line 538): constrain the answer instead of the tool call.
- `supports_structural_tag()`, `parses_required_natively()`, `get_required_tool_parser(tool_choice)`.

`FunctionCallParser` (`function_call_parser.py`, line 172) holds `ToolCallParserEnum`, the name → detector map (about 50 entries: `hermes`, `qwen`, `qwen3_coder`, `llama3`, `mistral`, `deepseekv3`, `deepseekv4`, `kimi_k2`, `kimi_k3`, `glm`, `glm47`, `gpt-oss`, `pythonic`, `minimax-m2`, `minimax-m3`, `hunyuan`, `gemma4`, ...). Its constructor resolves the detector, applies tool-choice overrides, and its methods handle the non-streaming (`parse_non_stream`, line 365) and streaming (`parse_stream_segments` line 410, `parse_stream_chunk` line 459, `parse_stream_end` line 480) paths.

`ToolCallItem` carries the tool index, name, and arguments as a JSON string. `_get_tool_indices` maps tool names to their position in the request's list.

### 4. Constrained generation: the same schemas, turned around

When a request has `tools` and the server is configured to constrain, `get_structure_constraint` (`function_call_parser.py`, line 602) builds a `ToolCallConstraint` from the `tool_choice`:

- `auto` with strict tools or a strict level: constrain to *either* free text or a valid tool call;
- `required`: force at least one tool call;
- a named `ToolChoice`: constrain to that tool's schema;
- `parallel_tool_calls`: allow several calls in sequence.

The constraint is a **structural tag**: for each tool, a begin trigger token, a JSON schema for the arguments, and an end token (`get_legacy_structural_tag`, line 524). The XGrammar backend (§08) compiles it into a grammar, and the grammar mask makes invalid tool calls impossible rather than merely unlikely.

`uses_full_assistant_constraint` is a special case (GLM4.7-MoE): the constraint covers the whole assistant turn, not just the tool call.

`AnswerFrame` (`answer_frame.py`, line 27) handles models that wrap the constrained answer in native message framing: `framing_token_ids()`, `ends_in_open_answer_block(input_ids)` for continuations, `structural_tag()`, `owns_turn(tag)`. Inkling and Muse have their own frames.

### 5. Answer-or-tools branching

Some models can either answer in text or call a tool, and the parser must decide from the first tokens. `FunctionCallParser` keeps `_answer_branch_state` (`undecided`, `answer`, `tools`) and `_answer_branch_buf`. `_starts_as_json_answer` (line 292) inspects the opening characters, and `_emit_answer_chunk` (line 333) routes text once the branch is known. This prevents a JSON answer from being mistaken for a tool call.

### 6. Harmony and other formats

`harmony_parser.py` parses the Harmony format used by gpt-oss: channels such as analysis, commentary and final, with tokens and events. `CanonicalStrategy` and `TextStrategy` are two parsers for the same format, and `HarmonyParser.parse(chunk)` yields `Event`s. `response_template.py` handles templates where the output follows a fixed response schema.

### 7. Streaming assembly

The full chain for one streamed chunk:

1. The detokenizer produces text (§02).
2. `ReasoningParser.parse_stream_chunk` splits thinking from answer, holding partial markers.
3. `FunctionCallParser.parse_stream_chunk` scans the answer for tool-call starts, holds partial triggers, and emits `ToolCallItem`s when a call completes.
4. The serving layer (`serving_chat.py`) builds the SSE delta: `content`, `reasoning_content`, `tool_calls`, and at the end the finish reason.

Both parsers are stateful across chunks, so one instance per request is kept for the life of the stream.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `StreamingParseResult` | `function_call/core_types.py`, `parser/reasoning_parser.py` | `normal_text`, `calls` / `reasoning_text`. |
| `ToolCallItem` | `function_call/core_types.py` | `tool_index`, `name`, `parameters` (JSON string). |
| `Tool`, `ToolChoice` | `function_call/core_types.py` | Name, description, JSON schema, strict flag; forced or auto choice. |
| `BaseFormatDetector` | `base_format_detector.py` | Trigger/bot/eot tokens, tool indices, stream buffer, structural-tag support. |
| `BaseReasoningFormatDetector` | `reasoning_parser.py` | Think start/end markers, `stream_reasoning`, `force_reasoning`, stream buffer, answer frame. |
| `ReasoningParser` / `FunctionCallParser` | respective modules | `DetectorMap` / `ToolCallParserEnum`, the chosen detector, request state. |
| `AnswerFrame` | `answer_frame.py` | Framing token ids, structural tag, turn ownership. |
| `TemplateManager` | `template_manager.py` | Chat/completion template, detection results, suggested parsers. |

## Pseudocode

A chat request end to end, simplified:

```python
def serve_chat(request):
    prompt = template_manager.render(request.messages, request.tools, request.chat_template_kwargs)
    constraint = None
    if request.tools:
        constraint = function_call_parser.get_structure_constraint(
            request.tool_choice, request.parallel_tool_calls)
    outputs = engine.generate(prompt, sampling_params(request, structural_tag=constraint))

    reasoning = ReasoningParser(model_type, stream_reasoning=True)
    tools = FunctionCallParser(request.tools, request.tool_call_parser)

    for chunk in outputs:
        answer, thinking = reasoning.parse_stream_chunk(chunk.text)
        normal, calls = tools.parse_stream_chunk(answer)
        yield delta(content=normal, reasoning_content=thinking, tool_calls=calls)
    yield delta(finish_reason=...)
```

A streaming detector, simplified:

```python
def parse_streaming_increment(self, new_text, tools):
    self.buffer += new_text
    start = self.buffer.find(self.tool_call_start_token)
    if start == -1:
        # hold back a suffix that could be a partial start token
        safe = len(self.buffer) - self._ends_with_partial_token(self.buffer, self.tool_call_start_token)
        normal, self.buffer = self.buffer[:safe], self.buffer[safe:]
        return StreamingParseResult(normal_text=normal)

    normal = self.buffer[:start]
    call = self._parse_block(self.buffer[start:], tools)   # complete call only
    self.buffer = ""
    return StreamingParseResult(normal_text=normal, calls=[call])
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--tool-call-parser <name>` | `FunctionCallParser.ToolCallParserEnum` | Which tool-call detector. |
| `--reasoning-parser <name>` | `ReasoningParser.DetectorMap` | Which reasoning detector. |
| `--chat-template` | `TemplateManager` | Template file, name or JSON. |
| `--completion-template` | `TemplateManager.load_completion_template` | For `/v1/completions`. |
| `--apply-chat-template` | serving layer | Render the template server-side. |
| `tool_choice` (`auto`, `required`, `none`, named) | `get_structure_constraint` | Whether and how tool calls are constrained. |
| `parallel_tool_calls` | `get_structure_constraint` | Allow multiple calls. |
| `response_format` (`text`, `json_object`, `json_schema`) | serving layer, grammar | Constrain the answer. |
| `tool.function.strict` | structural tag | Constrain arguments to the schema exactly. |
| `SGLANG_TOOL_STRICT_LEVEL` | `FunctionCallParser` | Global strictness. |
| `chat_template_kwargs` (`force_nonempty_content`, `enable_thinking`, ...) | parsers | Per-request template behaviour. |

## How it connects

- **← From §02:** the tokenizer manager owns the template and the tokenizer that both parsers need.
- **← From §08:** structural tags become grammars, and grammars mask the sampler.
- **← From §12:** added tokens from LoRA adapters change the vocabulary; multimodal placeholders appear in the prompt.
- **→ To §14:** parser names are `ServerArgs` fields, auto-resolved from the model config.

## Not confirmed

- There are dozens of detectors; I verified the base interfaces and a representative set of names, not every detector's syntax.
- The exact structural-tag schema dialect (`LegacyStructuralTagResponseFormat` versus the newer format) depends on the grammar backend; the code notes a TODO for migrating.
- Template detection heuristics are long; I summarized the properties they discover.
- The Harmony parser has two strategies whose differences I only outlined.
