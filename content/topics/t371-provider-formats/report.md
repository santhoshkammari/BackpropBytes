# 371 — Provider formats

**Part:** 10 Agents > Tool Use — Function Calling & Protocols > Provider formats
**Status:** done
**Method:** Read the primary API references and guides (OpenAI, Anthropic), compare the same round trip across all three formats, write the report.

## The one idea

Tool calling is the same loop at every provider: the model emits a structured request to run a function, your code runs it, and you send the result back so the model can continue. What differs is the **envelope**: where the tool definition lives, where the call is written, how the arguments are encoded, and where the result goes on the next request.

The three formats this page covers are:

1. **OpenAI tool format** in Chat Completions (`/v1/chat/completions`).
2. **OpenAI Responses API** (`/v1/responses`), released March 2025, which replaced the Assistants API (sunset August 26, 2026).
3. **Anthropic tool format** in Messages (`/v1/messages`).

All three describe tools with JSON Schema. That shared part is why an adapter can translate between them; the differences are all in the wrapping (OpenAI: https://developers.openai.com/api/docs/guides/function-calling; Anthropic: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview).

## OpenAI tool format (Chat Completions)

### Defining a tool

In Chat Completions the tool definition is **externally tagged**: a `tools` entry carries `type: "function"` and puts everything else inside a nested `function` object.

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {"type": "string"}
      },
      "required": ["city"],
      "additionalProperties": false
    }
  }
}
```

`parameters` is a JSON Schema object. `tool_choice` controls selection: `"none"`, `"auto"` (the default when tools are present), `"required"`, or a forced tool `{"type": "function", "function": {"name": "get_weather"}}` (https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create). `parallel_tool_calls: false` caps the turn at one call.

The older `functions` and `function_call` fields still exist but are documented as deprecated in favour of `tools` and `tool_choice` (https://github.com/openai/openai-python/blob/main/src/openai/types/chat/completion_create_params.py).

### The call and the result

The model does not run anything. It returns a message whose `tool_calls` array holds one entry per requested call, and the response's `finish_reason` becomes `"tool_calls"`:

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {
      "id": "call_A",
      "type": "function",
      "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
    }
  ]
}
```

Note that `arguments` is a **JSON string**, not an object. OpenAI's own reference warns that the model does not always generate valid JSON and may hallucinate parameters, so the application must validate before running the function (https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

To answer, append the assistant message unchanged, then one `tool` message per call:

```json
{"role": "tool", "tool_call_id": "call_A", "content": "18 C, clear"}
```

Messages with `role: "tool"` must answer a preceding `tool_calls` entry, and each call gets its own message. Then you call the API again with the same `tools`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Chat Completions message list grows downward: user message, assistant message with tool_calls id call_A, tool message with tool_call_id call_A, then a final assistant message. Request 1 sends the user message, response 1 returns the tool call, request 2 sends all four messages, response 2 returns the answer.">
<text class="h" x="20" y="22">Chat Completions: one growing messages array</text>
<rect class="bx" x="120" y="40" width="250" height="34" rx="5"/>
<text class="s mono" x="130" y="62">user: "weather in Paris?"</text>
<rect class="bxa" x="120" y="86" width="250" height="46" rx="5"/>
<text class="s mono" x="130" y="104">assistant.tool_calls[0]</text>
<text class="s mono" x="130" y="122">id call_A · args "{city:'Paris'}"</text>
<rect class="bxo" x="120" y="144" width="250" height="46" rx="5"/>
<text class="s mono" x="130" y="162">role: tool</text>
<text class="s mono" x="130" y="180">tool_call_id call_A · "18 C"</text>
<rect class="bx" x="120" y="202" width="250" height="34" rx="5"/>
<text class="s mono" x="130" y="224">assistant: "It is 18 C in Paris."</text>
<path class="la" d="M92,57 H112" marker-end="url(#p371ca)"/>
<text class="s ac" x="82" y="61" text-anchor="end">req 1</text>
<path class="lo" d="M392,109 H412 V57 H378" marker-end="url(#p371co)"/>
<text class="s ok" x="416" y="86">resp 1</text>
<path class="la" d="M92,167 H112" marker-end="url(#p371ca)"/>
<text class="s ac" x="82" y="171" text-anchor="end">req 2</text>
<path class="lo" d="M392,219 H412 V167 H378" marker-end="url(#p371co)"/>
<text class="s ok" x="416" y="196">resp 2</text>
<text class="s m" x="20" y="262">You own the history: resend the whole array every turn.</text>
<text class="s m" x="20" y="282">finish_reason "tool_calls" means run the calls and come back.</text>
<defs><marker id="p371ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p371co" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The tool call and the tool result are two ordinary messages in the same list, linked by <code>tool_call_id</code>.</figcaption>
</figure>

### Strict mode

`strict: true` on a function (in Chat Completions it sits inside `function`) switches argument generation to Structured Outputs. The schema must then set `additionalProperties: false` on every object and list every property in `required`; optional values are expressed as `["string", "null"]` with `null` in the enum. Chat Completions is non-strict by default (https://developers.openai.com/api/docs/guides/function-calling).

## OpenAI Responses API (2025)

### Items, not messages

The Responses API replaced Chat Completions' single `messages` array with typed **items**. A message is one item type, next to `reasoning`, `function_call`, `function_call_output`, `web_search_call`, `mcp_call` and others. The request has `input` (a string or a list of items) and the reply has `output` (https://developers.openai.com/api/docs/guides/migrate-to-responses).

### Defining a tool

Tool definitions are **internally tagged**: the type and the function fields sit at the same level, with no nested `function` object.

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get the current weather for a city.",
  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false},
  "strict": true
}
```

OpenAI calls this the difference between externally tagged (Chat Completions) and internally tagged (Responses) definitions (https://developers.openai.com/api/docs/guides/migrate-to-responses). Omitting `strict` lets the service try strict mode and fall back to best effort; `strict: false` keeps it non-strict.

### The call and the result

The model's output item is a `function_call`:

```json
{"type": "function_call", "id": "fc_123", "call_id": "call_A", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
```

Two ids matter: `id` names the item (`fc_...`), while `call_id` is the id the model generated for this call (`call_...`). You answer with an input item that references `call_id`, not `id`:

```json
{"type": "function_call_output", "call_id": "call_A", "output": "18 C, clear"}
```

That split is the whole design: input items and output items are the same vocabulary, so you append `response.output` to your input list and add the outputs. `arguments` is still a JSON string and `output` is still usually a string (it can also be image or file content).

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Responses API item flow. Input items go in: user message, then function_call_output with call_id call_A. Output items come back: reasoning, message, function_call with call_id call_A, web_search_call, and mcp_call. The function_call and its output are paired by call_id. Built-in tool calls run on OpenAI's servers and already carry their results.">
<text class="h" x="20" y="22">Responses: input items in, output items out</text>
<text class="s m" x="20" y="48">input</text>
<rect class="bx" x="90" y="34" width="160" height="30" rx="5"/>
<text class="s mono" x="98" y="54">user message</text>
<rect class="bxo" x="90" y="72" width="160" height="30" rx="5"/>
<text class="s mono" x="98" y="92">function_call_output</text>
<text class="s mono ok" x="285" y="120" text-anchor="middle">call_A</text>
<rect class="bxa" x="320" y="34" width="140" height="30" rx="5"/>
<text class="s mono" x="328" y="54">reasoning</text>
<rect class="bxa" x="320" y="72" width="140" height="30" rx="5"/>
<text class="s mono" x="328" y="92">message</text>
<rect class="bxa" x="320" y="110" width="140" height="30" rx="5"/>
<text class="s mono" x="328" y="130">function_call</text>
<text class="s mono ac" x="310" y="130" text-anchor="end">call_A</text>
<rect class="bxa" x="320" y="148" width="140" height="30" rx="5"/>
<text class="s mono" x="328" y="168">web_search_call</text>
<rect class="bxa" x="320" y="186" width="140" height="30" rx="5"/>
<text class="s mono" x="328" y="206">mcp_call</text>
<text class="s m" x="390" y="48" text-anchor="end">output</text>
<path class="la" d="M250,87 H312" marker-end="url(#p371ra)"/>
<path class="lo" d="M312,125 H258 V105 H250" marker-end="url(#p371ro)"/>
<text class="s m" x="20" y="244">Server-side tools (web search, file search, code interpreter,</text>
<text class="s m" x="20" y="262">computer use, image generation, MCP) run inside the same response:</text>
<text class="s m" x="20" y="280">their call items already carry results. Function calls come back to you.</text>
<text class="s m" x="20" y="310">Pair calls and outputs by call_id; keep reasoning items too.</text>
<defs><marker id="p371ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p371ro" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>One item stream holds model text, reasoning, your function calls and hosted tool calls. The <code>call_id</code> is the thread between a call and its output.</figcaption>
</figure>

### Built-in tools and MCP

The Responses `tools` array accepts more than functions. The documented built-ins include `web_search`, `file_search`, `code_interpreter`, `computer` use, `image_generation`, `tool_search` and `programmatic_tool_calling`; each is a small object such as `{"type": "web_search"}` or `{"type": "file_search", "vector_store_ids": [...]}` (https://developers.openai.com/api/docs/guides/tools).

Remote MCP servers are one more tool type:

```json
{"type": "mcp", "server_label": "docs", "server_url": "https://example.com/mcp", "allowed_tools": ["search"]}
```

The runtime lists the server's tools into an `mcp_list_tools` output item and writes each call as an `mcp_call` item carrying arguments, output and server label. Approval can be required, in which case an approval request item comes back before the call runs (https://developers.openai.com/api/docs/guides/tools-connectors-mcp). MCP is an open protocol for exposing tools and context to models, so the same server can feed different providers (https://modelcontextprotocol.io/docs/concepts/tools).

### State: the big break from Chat Completions

Chat Completions is stateless: you resend the transcript. Responses stores responses by default (30 days, subject to data-retention settings) and can chain them with `previous_response_id`, or use the Conversations API for a durable conversation object. Passing prior output items yourself is still supported. For reasoning models, reasoning items returned with tool calls must be passed back with the tool outputs, or the reasoning state is lost (https://developers.openai.com/api/docs/guides/function-calling; https://developers.openai.com/api/docs/guides/migrate-to-responses).

### Replacing the Assistants API

The Responses API launched in March 2025 as the unified primitive for agentic work (https://developers.openai.com/docs/deprecations). The Assistants API had bundled an assistant, threads, runs and run steps around hosted tools. OpenAI announced its deprecation on August 26, 2025 and shut it down exactly one year later, on **August 26, 2026**; the migration maps Assistant to request configuration, Thread to Conversation, Run to Response and Run step to Item (https://developers.openai.com/api/docs/assistants/migration; https://developers.openai.com/docs/deprecations). Chat Completions remains supported, but OpenAI recommends Responses for new work.

## Anthropic tool format

### Defining a tool

Anthropic's `tools` entries are flat, and the schema field is called `input_schema`:

```json
{
  "name": "get_weather",
  "description": "Get the current weather for a city.",
  "input_schema": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"]
  }
}
```

The Messages API reference says `input_schema` is a JSON Schema (draft 2020-12) for the `input` the model will produce (https://platform.claude.com/docs/en/api/messages). Optional extras include `input_examples` and `strict`.

### The call

Claude's response is a list of content blocks, not a single message with a side field. A tool call is a `tool_use` block mixed with text blocks:

```json
{
  "stop_reason": "tool_use",
  "content": [
    {"type": "text", "text": "I'll check the weather."},
    {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Paris"}}
  ]
}
```

`input` is a **JSON object**, already parsed, and `stop_reason: "tool_use"` is the signal that Claude is waiting on you (https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls).

### The result

You append the assistant message unchanged, then a **user** message holding one `tool_result` block per call:

```json
{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "18 C, clear"}]}
```

Formatting rules are strict and are a common source of 400 errors:

- The `tool_result` blocks must immediately follow the assistant message that made the call; no message in between.
- `tool_use_id` must match the `id` of the `tool_use` block.
- In that user message, `tool_result` blocks come first; any text comes after them.
- Return one result per call, even if the tool failed, and set `is_error: true` on failures.
- Keep sending the same `tools` array on the follow-up request (https://platform.claude.com/docs/en/agents-and-tools/tool-use/implement-tool-use).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Anthropic block order. First user message asks a question. Assistant content has a text block and two tool_use blocks with ids toolu_1 and toolu_2, stop_reason tool_use. The next user message starts with two tool_result blocks matching those ids, then optional text. The assistant then replies end_turn.">
<text class="h" x="20" y="22">Anthropic: blocks inside messages</text>
<rect class="bx" x="60" y="40" width="360" height="30" rx="5"/>
<text class="s mono" x="70" y="60">user: "weather in Paris and Rome?"</text>
<text class="s m" x="60" y="90">assistant</text>
<rect class="bxa" x="60" y="98" width="170" height="28" rx="5"/>
<text class="s mono" x="70" y="117">text block</text>
<rect class="bxa" x="240" y="98" width="180" height="28" rx="5"/>
<text class="s mono" x="250" y="117">tool_use id toolu_1</text>
<rect class="bxa" x="240" y="134" width="180" height="28" rx="5"/>
<text class="s mono" x="250" y="153">tool_use id toolu_2</text>
<text class="s wa" x="60" y="180">stop_reason = "tool_use"</text>
<text class="s m" x="60" y="208">user (next turn)</text>
<rect class="bxo" x="60" y="216" width="180" height="28" rx="5"/>
<text class="s mono" x="70" y="235">tool_result toolu_1</text>
<rect class="bxo" x="248" y="216" width="172" height="28" rx="5"/>
<text class="s mono" x="258" y="235">tool_result toolu_2</text>
<rect class="bx" x="60" y="252" width="360" height="28" rx="5"/>
<text class="s mono" x="70" y="271">optional text comes after all results</text>
<path class="ln dash" d="M60,120 H228" />
<text class="s m" x="432" y="271">then end_turn</text>
</svg>
<figcaption>Results live in a user message, must come first, and must match each <code>tool_use</code> id. The assistant turn can hold several calls.</figcaption>
</figure>

### Tool choice and parallel calls

`tool_choice` has four types: `{"type": "auto"}` (default when tools exist), `{"type": "any"}` (must call some tool), `{"type": "tool", "name": "get_weather"}` (must call that one), and `{"type": "none"}`. Adding `"disable_parallel_tool_use": true` caps the turn at one call with `auto`, or exactly one with `any`/`tool` (https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use).

Parallel use is on by default. Multiple `tool_use` blocks in one assistant turn are unordered: you may run them concurrently, and the results may come back in any order as long as each `tool_use_id` matches. Claude issues dependent calls in separate turns instead.

### Server tools and MCP

Anthropic also runs some tools itself. Those produce `server_tool_use` blocks with a `srvtoolu_` id and a paired result block in the same turn; you do not send a `tool_result` for them. If a server-side loop hits its iteration limit the turn ends with `stop_reason: "pause_turn"`, and you resend the conversation to continue. Built-ins include web search, web fetch, code execution and tool search (https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools).

The MCP connector is a tool type too: you pass `mcp_servers` (URL, auth token) plus an `mcp_toolset` in `tools`. Calls come back as `mcp_tool_use` and `mcp_tool_result` blocks, and the server's tool list can appear as an `mcp_tool_listing` block (https://platform.claude.com/docs/en/agents-and-tools/mcp-connector).

## Side by side

| Concern | OpenAI Chat Completions | OpenAI Responses | Anthropic Messages |
|---|---|---|---|
| Request field | `messages` + `tools` | `input` + `tools` | `messages` + `tools` |
| Tool definition | `{type, function: {name, description, parameters}}` | `{type, name, description, parameters, strict}` | `{name, description, input_schema}` |
| Schema field | `function.parameters` | `parameters` | `input_schema` |
| Where the call lives | assistant message `tool_calls[]` | `output[]` item `function_call` | assistant `content[]` block `tool_use` |
| Call id | `tool_calls[].id` | `call_id` (item also has `id`) | `tool_use.id` (`toolu_...`) |
| Arguments | JSON **string** | JSON **string** | JSON **object** |
| Where the result lives | message `{role: "tool"}` | input item `function_call_output` | user message `tool_result` block |
| Result id field | `tool_call_id` | `call_id` | `tool_use_id` |
| Turn signal | `finish_reason: "tool_calls"` | output item present | `stop_reason: "tool_use"` |
| Parallel by default | yes (`parallel_tool_calls`) | yes (`parallel_tool_calls`) | yes (`disable_parallel_tool_use`) |
| Hosted tools | limited (web search on some models) | web search, file search, code interpreter, computer use, image gen, MCP | web search, web fetch, code execution, MCP |
| State | you resend history | server can store, `previous_response_id` | you resend history |

## What an adapter has to normalize

Most cross-provider code (gateways, agent frameworks, MCP clients) keeps one internal shape and translates at the edge. The fields that need care:

1. **Tool spec.** Keep `name`, `description` and one JSON Schema. Emit `function.parameters` (Chat), `parameters` (Responses) or `input_schema` (Anthropic).
2. **Arguments.** Anthropic gives an object; OpenAI gives a string. Parse on the way in, serialize on the way out, and validate against the schema before executing anything.
3. **Call identity.** One internal id; map to `tool_calls[].id`, `call_id`, or `tool_use.id`. Responses' item `id` is not the id to answer with.
4. **Result placement.** Chat wants a `tool` message per call, Responses wants one `function_call_output` item per call, Anthropic wants all `tool_result` blocks in the next user message, first in the content array.
5. **Errors.** Anthropic has `is_error`; OpenAI carries errors as ordinary output strings, so the adapter should encode them explicitly (for example `{"error": "..."}`) instead of pretending the call succeeded.
6. **Tool choice.** `auto`/`required`/forced/none map to `auto`/`any`/`tool`/`none`; the names differ, the meaning nearly matches.
7. **Streaming.** OpenAI streams argument fragments (JSON string deltas) while Anthropic streams `input_json_delta` fragments; both need buffering before parsing.
8. **Hosted tools.** Built-ins and MCP are provider-specific tool types. MCP is the closest thing to a portable layer, but each API still exposes it differently (OpenAI's `type: "mcp"` versus Anthropic's `mcp_servers` + `mcp_toolset`).

## Gotchas

- **`arguments` is not trustworthy JSON.** Validate and handle parse errors before dispatch (OpenAI says so explicitly in its reference).
- **Every call needs an answer.** If you drop a `tool_use` or `tool_calls` entry, the next request is malformed. Return an error result instead of silently skipping.
- **Keep the assistant turn intact.** Anthropic requires the assistant content with `tool_use` blocks to be sent back unchanged before the `tool_result` message.
- **Order matters for Anthropic, not for execution.** Results can be in any order, but the user message holding them must directly follow the assistant turn and put results before text.
- **Reasoning items are part of the state.** In Responses, dropping reasoning items between a tool call and its output loses reasoning state (and can hurt quality).
- **Strict mode has schema rules.** `additionalProperties: false` and every property required; express optionality with `null`.
- **Don't confuse the ids.** `function_call.id` (`fc_...`) identifies the item; `function_call.call_id` (`call_...`) identifies the call to answer.
- **Statefulness changes your storage.** With Responses you can keep a response id instead of the transcript, but retention then belongs to the provider; with Chat and Anthropic you keep the history.

## Sources

- OpenAI function calling guide: https://developers.openai.com/api/docs/guides/function-calling
- OpenAI Chat Completions create reference: https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
- OpenAI Responses create reference: https://developers.openai.com/api/reference/resources/responses/methods/create
- OpenAI, Migrate to the Responses API: https://developers.openai.com/api/docs/guides/migrate-to-responses
- OpenAI, Why we built the Responses API: https://developers.openai.com/blog/responses-api
- OpenAI, Tools guide: https://developers.openai.com/api/docs/guides/tools
- OpenAI, Connectors and MCP servers: https://developers.openai.com/api/docs/guides/tools-connectors-mcp
- OpenAI, Deprecations: https://developers.openai.com/docs/deprecations
- OpenAI, Assistants migration guide: https://developers.openai.com/api/docs/assistants/migration
- OpenAI, New tools and features in the Responses API (May 21, 2025): https://openai.com/index/new-tools-and-features-in-the-responses-api/
- Anthropic, Tool use overview: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
- Anthropic, Define tools: https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
- Anthropic, Handle tool calls: https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
- Anthropic, How tool use works: https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works
- Anthropic, Parallel tool use: https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use
- Anthropic, Server tools: https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools
- Anthropic, MCP connector: https://platform.claude.com/docs/en/agents-and-tools/mcp-connector
- Anthropic, Messages API reference: https://platform.claude.com/docs/en/api/messages
- Model Context Protocol, Tools: https://modelcontextprotocol.io/docs/concepts/tools
