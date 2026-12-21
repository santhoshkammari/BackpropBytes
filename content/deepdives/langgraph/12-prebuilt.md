# 12. Prebuilt agents: `create_react_agent` and `ToolNode`

> Scope: `libs/prebuilt/langgraph/prebuilt/chat_agent_executor.py`, `tool_node.py`, `tool_validator.py`, `interrupt.py`, `_tool_call_transformer.py`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    START(["input"]) --> A["agent<br/>prompt + model<br/>(binds tools)"]
    A --> SC{"should_continue"}
    SC -->|"tool calls"| T["tools<br/>ToolNode"]
    SC -->|"no tool calls"| R{"response_format?"}
    R -->|"yes"| SR["generate_structured_response"]
    R -->|"no"| E(["END"])
    SR --> E
    T -->|"v1: one edge back"| A
    T -->|"v2: Send per tool call"| A
    A -.->|"pre_model_hook"| PH["pre_model_hook"]
    PH -.-> A
    A -.->|"post_model_hook"| PO["post_model_hook"]
    PO -.->|"router"| T
```

## What this part does

The prebuilt package is the batteries-included ReAct agent: a model node, a tool node, and a conditional edge between them, compiled to a `CompiledStateGraph`. Everything is ordinary graph machinery from §02–§09; the value is in the conventions (state schema, message handling, tool execution, error handling).

`create_react_agent` is deprecated in favour of `langchain.agents.create_agent`, but it is still what `langgraph.prebuilt` exports at this commit.

## File map

| Path | Lines | What it does |
|---|---|---|
| `prebuilt/chat_agent_executor.py` | 1016 | `AgentState`, `create_react_agent` (the graph factory), `create_tool_calling_executor` alias. |
| `prebuilt/tool_node.py` | 2102 | `ToolNode`, `ToolCallRequest`, `ToolRuntime`, `InjectedState`, `tools_condition`. |
| `prebuilt/tool_validator.py` | 221 | `ValidationNode`: validates tool calls against their schemas before running them. |
| `prebuilt/interrupt.py` | 105 | Helpers for interrupt payloads used by tool confirmation flows. |
| `prebuilt/_tool_call_transformer.py` | 165 | Streaming transformer for tool call deltas. |
| `prebuilt/_tool_call_stream.py` | 117 | Stream helpers for tool calls. |

## How it works, step by step

### State

```text
AgentState
  messages         : Annotated[list[AnyMessage], add_messages]
  remaining_steps  : Annotated[int, RemainingSteps]
```

`remaining_steps` is a managed value: `stop - step`. When it is low, the agent returns a final AI message ("Sorry, need more steps to process this request.") instead of raising a recursion error. `AgentStatePydantic` is the BaseModel variant; `AgentStateWithStructuredResponse` adds `structured_response`.

### create_react_agent

Signature highlights: `model` (string, chat model, or a sync/async callable `(state, runtime) -> model`), `tools` (list or a `ToolNode`), `prompt`, `response_format`, `pre_model_hook`, `post_model_hook`, `state_schema`, `context_schema`, `checkpointer`, `store`, `interrupt_before` / `interrupt_after`, `debug`, `version` (`"v1"` or `"v2"`), `name`.

It builds:

1. **`agent` node**: a `RunnableCallable(call_model, acall_model)`.
   - It resolves the model (static, or dynamic per state/runtime), applies the prompt, invokes it, stamps `response.name = name`, and returns `{"messages": [response]}`.
   - `_validate_chat_history` rejects a history that does not end in a user/tool message or contains an AI message with unanswered tool calls.
2. **`tools` node**: a `ToolNode` over the tools (dicts in the list are passed to `bind_tools` as builtin tools instead).
3. **`should_continue`**: if the last AI message has no tool calls, go to `post_model_hook`, `generate_structured_response` or `END`; otherwise `"tools"` (v1) or one `Send("tools", ToolCallWithContext(tool_call=..., state=...))` per call (v2). v2 distributes tool calls across parallel tool-node instances.
4. **Optional nodes**: `pre_model_hook` (before the model; can return `llm_input_messages` to steer the model without touching state), `post_model_hook` (after the model; has its own router), `generate_structured_response` (a separate model call with the response schema).
5. **Edges**: `tools → agent` (or `tools → END` when a tool has `return_direct=True`, via `route_tool_responses`), plus the conditional edges above.
6. `workflow.compile(checkpointer=..., store=..., interrupt_before=..., interrupt_after=..., debug=..., name=...)`.

### ToolNode

`ToolNode(tools, *, name="tools", tags=None, handle_tool_errors=..., messages_key="messages", wrap_tool_call=None, awrap_tool_call=None)` is a `RunnableCallable` over `_func` / `_afunc`.

Accepted inputs:

- a state dict (or BaseModel) with a `messages` key,
- a list of messages whose last `AIMessage` has `tool_calls`,
- a list of raw tool-call dicts (`{"name", "args", "id", "type"}`).

Flow of `_func`:

1. `_parse_input` extracts the tool calls and the input shape (`"dict"`, `"list"` or `"tool_calls"`).
2. `_configs_for_tool_calls` gives each call its own config (a child run per call).
3. For each call it builds a `ToolRuntime` (state, `tool_call_id`, config, context, store, stream writer, available tools, execution info, server info) and extracts the state.
4. Calls run in parallel: a thread pool (`executor.map`) for sync, `asyncio.gather` for async.
5. `_run_one` validates the call (`_validate_tool_call`), injects arguments (`_inject_tool_args`: `InjectedState`, store, runtime, `ToolRuntime`, config, stream writer), invokes the tool, normalizes the response (string → `ToolMessage`, `Command` passed through, list of messages allowed), and applies error handling.
6. `_combine_tool_outputs` returns `{"messages": [...]}` for dict input, a list for list input, or a mixed list of `Command`s and message dicts. Parent `Command(goto=[Send...])` outputs are merged into one parent command.

Error handling (`handle_tool_errors`): `True` catches everything, a string is the message, an exception class or tuple catches only those, a callable maps the exception to text, `False` propagates. The default catches tool *invocation* errors (bad arguments from the model) and lets execution errors propagate. `ToolInvocationError` is the wrapper for the former.

`wrap_tool_call` / `awrap_tool_call` intercept each call with `(request: ToolCallRequest, execute)`: retries, caching, argument rewriting, or returning a `Command` instead.

`tools_condition(state, messages_key="messages")` is the classic router: `"tools"` if the last message has non-empty `tool_calls`, else `"__end__"`.

## Key data structures

```text
AgentState
  messages        : list[AnyMessage]   (add_messages reducer)
  remaining_steps : int               (managed value)

ToolCallRequest
  tool_call : ToolCall
  tool      : BaseTool
  state     : dict | BaseModel
  runtime   : ToolRuntime
  override(...)  -> a modified copy

ToolRuntime
  state, tool_call_id, config, context, store, stream_writer,
  tools, execution_info, server_info
```

## Pseudocode

```python
def create_react_agent(model, tools, *, prompt=None, response_format=None, version="v2", ...):
    workflow = StateGraph(AgentState, context_schema=context_schema)
    workflow.add_node("agent", RunnableCallable(call_model, acall_model))
    workflow.add_node("tools", ToolNode(tools))
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue,
                                   ["tools", "generate_structured_response", END])
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=checkpointer, store=store, name=name)


def _func(self, input, config, runtime):
    tool_calls, input_type = self._parse_input(input)
    runtimes = [ToolRuntime(state=self._extract_state(input, cfg), tool_call_id=c["id"], ...)
                for c, cfg in zip(tool_calls, _configs_for_tool_calls(config, tool_calls))]
    with get_executor_for_config(config) as pool:
        outputs = list(pool.map(self._run_one, tool_calls, [input_type] * len(tool_calls), runtimes))
    return self._combine_tool_outputs(outputs, input_type)
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `model` | `create_react_agent` | String id, chat model, or callable for dynamic selection. |
| `tools` | `create_react_agent` / `ToolNode` | Tools; dicts are bound as builtin tools. |
| `prompt` | `create_react_agent` | `str`, `SystemMessage`, callable or `Runnable` applied before the model. |
| `response_format` | `create_react_agent` | Adds the structured-response node; schema or `(prompt, schema)`. |
| `pre_model_hook`, `post_model_hook` | `create_react_agent` | Extra nodes around the model; post hook only in v2. |
| `version` | `create_react_agent` | `"v1"` one tool node, `"v2"` one `Send` per tool call. |
| `handle_tool_errors` | `ToolNode` | Error policy for tool calls. |
| `wrap_tool_call` / `awrap_tool_call` | `ToolNode` | Per-call interceptor. |
| `messages_key` | `ToolNode`, `tools_condition` | State key holding the messages. |
| `interrupt_before` / `interrupt_after` | `create_react_agent` | Breakpoints on `"agent"` / `"tools"`. |

## How it connects

- §02: the agent is a plain `StateGraph` with two nodes and conditional edges.
- §03: `messages` uses the `add_messages` reducer; `remaining_steps` is a managed value.
- §06: v2 tool calls are `Send` PUSH tasks.
- §09: `interrupt` works inside tools (confirmation flows).
- §10: `ToolNode` and `_tool_call_transformer` emit tool-call stream events.

## Not confirmed

- `ToolNode` is 2102 lines; this guide covers its main path, not every edge case (returned `Command` validation, unregistered tool interceptors, structured output coercion).
- `create_react_agent` is deprecated in favour of `langchain.agents.create_agent`; the migration mapping is not documented here.

