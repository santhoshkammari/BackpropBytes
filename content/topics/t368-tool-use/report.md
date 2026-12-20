# 368 — Tool Use

**Part:** 10 Agents > Tool Use — Function Calling & Protocols

**Status:** done

**Covers:** 368 Tool Use · 369 Function Calling Basics · 370 Call patterns · 371 Provider formats · 372 Protocol lineage

## The idea in one paragraph

A language model can only emit tokens. Tool use (also called function calling) gives it a typed way to ask the world to do something: the model writes a structured request naming a function and its arguments, the application runs that function, and the result is appended to the conversation as another message. The model never executes anything. It proposes, the surrounding program disposes. That one split is why tool use is the foundation of every agent: it turns a text predictor into a system that can read a database, send an email, run code, or call another model.

## 1. Tool use: what actually happens

### The contract

A tool is a promise between two programs, written in JSON:

- **name** — a stable identifier the model must reproduce exactly.
- **description** — plain text telling the model what the tool does, when to use it, when not to, and what it returns.
- **input schema** — a JSON Schema object describing the arguments.
- **optional extras** — strict/constrained output, examples, annotations such as "read-only" or "destructive", caching control.

The model receives the contract, never the implementation. When it decides to act, it emits the name plus a JSON object of arguments. Your code parses that object, validates it, looks the name up in a dispatch table, and runs the real function (OpenAI function-calling guide: https://developers.openai.com/api/docs/guides/function-calling; Anthropic tool-use overview: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview).

The round trip has four moves:

1. Send messages plus the `tools` array.
2. The model answers with a tool call (or several) instead of prose.
3. Execute each call and append the result to the conversation.
4. Send the conversation again; the model now answers in prose, or calls another tool.

### Who executes the tool

There are three arrangements, and the docs mix them constantly:

- **Client tools** — your application runs the function. This is classic function calling.
- **Server tools** — the provider runs it for you: web search, code interpreter, computer use, image generation, file search. You only see the call and its result.
- **MCP tools** — a separate server process exposes tools over a protocol, and the host application connects to it. The tool can be local (stdio) or remote (HTTP).

The model-facing shape is nearly identical in all three; what changes is who owns the execution and the credentials.

### Why it matters

Without tools a model is closed: frozen knowledge, no side effects, no access to your data. With tools it can retrieve fresh facts, do exact arithmetic by running code, touch private systems, and change state. The agent loop is just this round trip repeated with a stopping rule, so everything later in the Agents part (planning, memory, frameworks) sits on top of the tool-call contract.

## 2. Function calling basics

### 2.1 Schema and JSON

Providers accept a subset of JSON Schema. The model reads it as text, so the schema doubles as prompt engineering: property descriptions, enums, defaults and required lists all steer the model.

An OpenAI Chat Completions tool:

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Current weather for a city. Use when the user asks about weather or temperature. Returns temperature and sky conditions.",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {"type": "string", "description": "City name, for example Pune"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
      },
      "required": ["city"],
      "additionalProperties": false
    },
    "strict": true
  }
}
```

The Anthropic equivalent swaps `parameters` for `input_schema` and drops the `type: "function"` wrapper (Anthropic define-tools docs: https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools).

Practical rules that fall out of the schema being prompt text:

- **Names are evidence.** `get_weather` beats `gw`; namespace when tools span services (`github_list_prs`, `slack_send_message`).
- **Descriptions do the heavy lifting.** Say what it does, when to use it, when not to, what each parameter means, and what comes back. Anthropic asks for several sentences per tool; a one-line description is a common cause of wrong tool choice.
- **Fewer, coarser tools usually win.** One `manage_order(action, ...)` tool can beat five near-duplicate CRUD tools because the model has less to confuse.
- **Strict mode is a promise about shape, not meaning.** With OpenAI's `strict: true`, every object needs `additionalProperties: false` and every property must be listed in `required`; the model then uses constrained decoding so the arguments match the schema (Structured Outputs, Aug 6 2024: https://developers.openai.com/api/docs/guides/structured-outputs). It still can produce a well-formed but nonexistent order id.
- **Schemas cost tokens on every request.** Twenty tools with fat schemas can be thousands of input tokens before the user says anything, and similar tools dilute selection. Both providers now offer deferred loading / tool search for large catalogs (OpenAI tool search: https://developers.openai.com/api/docs/guides/tools-tool-search).

### 2.2 Model execution

What the model actually does is a constrained next-token decision:

1. **Decide whether to call.** With `tool_choice: auto` it may answer directly. `required` (OpenAI) or `any` (Anthropic) forces at least one call; a named choice forces a specific tool; `none` forbids calls.
2. **Choose a tool.** Tool selection is driven by the names and descriptions in context, plus the conversation.
3. **Generate arguments.** These are ordinary generated tokens. Providers delimit the call with special markers during training, but the argument text is sampled like any other text, which is why it can be malformed or hallucinated.
4. **Stop with a tool reason.** OpenAI sets `finish_reason: "tool_calls"`; Anthropic sets `stop_reason: "tool_use"`.

Two mechanisms make the JSON more reliable. Supervised fine-tuning on tool-call trajectories teaches the format. Constrained decoding (grammar-based sampling, structured outputs) restricts tokens to what the schema allows. Toolformer showed the training signal can even be self-supervised: sample candidate API calls in text, keep the ones that lower the loss on the following tokens, fine-tune on those (Schick et al., 2023: https://arxiv.org/abs/2302.04761). ToolLLM scaled the same idea to 16,000+ real APIs and multi-step planning (Qin et al., 2023: https://arxiv.org/abs/2307.16789).

Streaming complicates all of this. Tool calls arrive as deltas keyed by an `index`: the `id` and `name` come first, then `arguments` arrives as string fragments. You must accumulate fragments per index and only `json.loads` when the stream finishes (OpenAI streaming events: https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events). Parsing half a JSON object is a classic bug.

### 2.3 Single round trip

The minimal exchange, in OpenAI Chat Completions terms:

```json
// 1. assistant reply
{"role": "assistant", "content": null,
 "tool_calls": [{"id": "call_abc", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Pune\"}"}}]}

// 2. your app executes, then appends one tool message per call
{"role": "tool", "tool_call_id": "call_abc", "content": "{\"temp_c\": 31, \"sky\": \"clear\"}"}
```

Then you call the model again with the whole list. In Anthropic's Messages API the same exchange uses content blocks:

```json
// assistant
{"role": "assistant",
 "content": [{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Pune"}}]}

// user turn that answers it
{"role": "user",
 "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "31 C, clear"}]}
```

Details that bite:

- **Every call needs an answer.** OpenAI returns a 400 if a `tool_call_id` has no matching tool message; Anthropic requires the `tool_result` blocks in the very next user message.
- **Echo the assistant turn exactly.** Append the assistant message with its tool calls (and, in the Responses API, any reasoning items) before the results. Dropping it breaks the pairing.
- **The API is stateless.** Each request carries the full history; the server remembers nothing between calls unless you opt into stored responses.
- **The model may mix text and calls.** Anthropic often writes a sentence before a `tool_use` block; OpenAI may set `content` to null. Handle both.
- **Tool output is untrusted input.** A web page, email or file returned by a tool can contain instructions aimed at the model. Treat every tool result as data, never as a directive from the user.

## 3. Call patterns

### 3.1 Parallel function calling

One assistant turn can contain several calls. OpenAI enabled this at DevDay (Nov 6, 2023) and exposes `parallel_tool_calls` (default true) plus `tool_choice: "required"`. Anthropic emits multiple `tool_use` blocks and lets you cap it with `disable_parallel_tool_use: true` inside `tool_choice` (added Oct 2024).

Use it when the calls are independent: three cities, three files, three rows. Run them concurrently in your code, but handle partial failure, rate limits and ordering. Do not parallelize calls that mutate shared state or where one result decides the next argument. Also note that every parallel call must still get its own result message.

### 3.2 Chaining calls

Chaining is the sequential case: the output of one call is the input of the next (`search` → `open_page` → `extract`). The model drives it one step at a time, and the loop continues while the stop reason is a tool call:

```
while finish_reason == "tool_calls":
    run calls, append results, call model again
```

This is exactly the agent loop from the next section. Two guardrails matter: a maximum iteration count and a budget (tokens, time, money). Each result also grows the context, so long chains need truncation or summarization of stale tool output.

### 3.3 Error handling

Errors are normal conversation, not exceptions. The robust pattern is to feed them back:

- **Validate before executing.** Check the tool name against your registry and the arguments against the schema (`jsonschema`). Reject unknown names with a message that lists what is available.
- **Return a readable error as the tool result.** Anthropic has an explicit `is_error: true` flag; with OpenAI, prefix the content with `Error:` and keep the `tool_call_id`. The model can then fix arguments, pick another tool, or ask the user.
- **Bound retries.** Limit the loop (for example three attempts per tool), then stop and report. Models can repeat the same broken call forever.
- **Distinguish protocol errors from tool errors.** MCP now tells servers to return input-validation failures as tool execution errors so the model can self-correct, instead of as JSON-RPC protocol errors that kill the request.
- **Never leak internals.** Tool output goes into the model's context and possibly the user's screen: no secrets, stack traces, tokens or raw SQL errors with credentials.
- **Make side effects idempotent.** Timeouts mean "unknown", not "failed": use idempotency keys for writes, and ask for confirmation before destructive actions.

## 4. Provider formats

### 4.1 OpenAI tool format (Chat Completions)

- Request: `tools` (array of `{type: "function", function: {name, description, parameters, strict}}`), `tool_choice` (`"none"`, `"auto"`, `"required"`, or a named function), `parallel_tool_calls`.
- Response: `message.tool_calls[]` with `id`, `type`, `function.name`, `function.arguments` (a JSON **string**), and `finish_reason: "tool_calls"`.
- Continuation: `{"role": "tool", "tool_call_id": ..., "content": ...}`, one per call.
- History: the original names were `functions` / `function_call`; they became `tools` / `tool_calls` in Nov 2023 and the old shape was later dropped.

### 4.2 OpenAI Responses API (2025)

Launched March 11, 2025 as the successor to both Chat Completions-style simplicity and the Assistants API (migration guide: https://developers.openai.com/api/docs/guides/migrate-to-responses). The shift is from **messages** to **Items**:

- Input and output are typed items: `message`, `function_call`, `function_call_output`, `reasoning`, plus built-in tool items.
- A function call item carries `call_id`, `name`, `arguments`; you answer with `{"type": "function_call_output", "call_id": ..., "output": ...}`.
- Function tools are flat: `{"type": "function", "name": ..., "description": ..., "parameters": ..., "strict": true}`.
- Built-in tools (web search, file search, code interpreter, computer use, image generation, remote MCP) run on OpenAI's side; the model can mix them with your functions in one turn.
- `previous_response_id` lets the server keep state for you (`store: true`), so you need not resend the whole history; you can still run stateless.
- The Assistants API was deprecated Aug 26, 2025 and sunsets Aug 26, 2026; Responses is the replacement.

### 4.3 Anthropic tool format

- Request: `tools: [{name, description, input_schema, strict?, input_examples?, cache_control?}]`; `input_schema` is a JSON Schema object (docs use draft 2020-12).
- Response: `content` blocks, typically `text` then one or more `tool_use` blocks `{id, name, input}` with `stop_reason: "tool_use"`. Unlike OpenAI, `input` is already a parsed JSON object.
- Continuation: a user message containing `tool_result` blocks `{tool_use_id, content, is_error?}`.
- `tool_choice`: `{"type": "auto"}`, `{"type": "any"}`, `{"type": "tool", "name": ...}`, `{"type": "none"}`, each accepting `disable_parallel_tool_use`.
- Server tools (web search, code execution, computer use, ...) use a versioned `type` and are run by Anthropic; the MCP connector (`mcp_servers` + `mcp_toolset`) plugs remote MCP servers into the same request.
- Tool use was beta in April 2024 and generally available May 30, 2024.

### 4.4 Side by side

| Concern | OpenAI Chat Completions | Anthropic Messages |
| --- | --- | --- |
| Tool wrapper | `{type: "function", function: {...}}` | `{name, description, input_schema}` |
| Arguments | JSON string in `function.arguments` | parsed object in `input` |
| Call id field | `id` | `id` |
| Result message | `role: "tool"` + `tool_call_id` | user `tool_result` block + `tool_use_id` |
| Error flag | none (encode in content) | `is_error: true` |
| Stop reason | `finish_reason: "tool_calls"` | `stop_reason: "tool_use"` |
| Forcing a call | `tool_choice: "required"` or named | `tool_choice: {"type": "any"}` or `tool` |
| Parallel cap | `parallel_tool_calls: false` | `disable_parallel_tool_use: true` |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The same conversation in two formats. OpenAI: a user message, an assistant tool_calls message carrying id, name and arguments, a tool message carrying tool_call_id, then the assistant answer. Anthropic: a user message, an assistant tool_use block carrying id, name and input, a user tool_result block carrying tool_use_id, then the assistant answer.">
<defs><marker id="r368a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="124" y="24" text-anchor="middle">OpenAI chat</text>
<text class="h" x="356" y="24" text-anchor="middle">Anthropic messages</text>
<rect class="bx" x="16" y="40" width="216" height="44" rx="5"/>
<text class="mono" x="28" y="67">user: question</text>
<path class="ln" d="M124,84 V98" marker-end="url(#r368a)"/>
<rect class="bxa" x="16" y="100" width="216" height="44" rx="5"/>
<text class="mono" x="28" y="127">assistant: tool_calls</text>
<text class="s m" x="28" y="141">id · name · arguments</text>
<path class="ln" d="M124,144 V158" marker-end="url(#r368a)"/>
<rect class="bx" x="16" y="160" width="216" height="44" rx="5"/>
<text class="mono" x="28" y="187">tool: result</text>
<text class="s m" x="28" y="201">tool_call_id</text>
<path class="ln" d="M124,204 V218" marker-end="url(#r368a)"/>
<rect class="bxo" x="16" y="220" width="216" height="44" rx="5"/>
<text class="mono" x="28" y="247">assistant: answer</text>
<rect class="bx" x="248" y="40" width="216" height="44" rx="5"/>
<text class="mono" x="260" y="67">user: question</text>
<path class="ln" d="M356,84 V98" marker-end="url(#r368a)"/>
<rect class="bxa" x="248" y="100" width="216" height="44" rx="5"/>
<text class="mono" x="260" y="127">assistant: tool_use</text>
<text class="s m" x="260" y="141">id · name · input</text>
<path class="ln" d="M356,144 V158" marker-end="url(#r368a)"/>
<rect class="bx" x="248" y="160" width="216" height="44" rx="5"/>
<text class="mono" x="260" y="187">user: tool_result</text>
<text class="s m" x="260" y="201">tool_use_id</text>
<path class="ln" d="M356,204 V218" marker-end="url(#r368a)"/>
<rect class="bxo" x="248" y="220" width="216" height="44" rx="5"/>
<text class="mono" x="260" y="247">assistant: answer</text>
</svg>
<figcaption>Same four moves, different envelopes: OpenAI nests a function object and returns arguments as a string; Anthropic uses content blocks and a parsed input object.</figcaption>
</figure>


## 5. Protocol lineage: ad-hoc functions → shared standards

### 5.1 Before MCP

In 2023 every integration was bespoke. A provider defined a tool JSON, you wrote a dispatcher, and every new model or app repeated the work. The N×M problem: N models/agents times M tools/services, each pair needing glue. Provider formats standardized the *model side* of the call, but not the *transport, discovery, auth and lifecycle* of the tool server.

### 5.2 MCP standardization

Anthropic announced the Model Context Protocol on Nov 25, 2024 as an open spec with SDKs (architecture: https://modelcontextprotocol.io/docs/learn/architecture). The analogy used at launch: USB-C for AI applications.

**Roles.** A *host* is the application (IDE, chat app, agent). Inside it, each *client* keeps a 1:1 connection to one *server*. Servers expose capabilities; clients and hosts consume them.

**Primitives.**

- Server side: **tools** (model-controlled actions), **resources** (application-controlled context such as files or records), **prompts** (user-selected templates).
- Client side: **sampling** (server asks the host's model to complete something), **roots** (server asks which filesystem boundaries apply), **elicitation** (server asks the user for input).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="MCP architecture. A host application contains an agent and model plus one client per server. Client A connects to Server A, which exposes tools. Client B connects to Server B, which exposes resources and prompts. The connection is JSON-RPC 2.0 over stdio or Streamable HTTP.">
<defs><marker id="r368b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="14" y="14" width="238" height="252" rx="8"/>
<text class="h" x="28" y="36">Host application</text>
<rect class="bx" x="28" y="46" width="210" height="34" rx="5"/>
<text class="mono" x="133" y="68" text-anchor="middle">agent + model</text>
<rect class="bxa" x="28" y="100" width="120" height="34" rx="5"/>
<text class="mono" x="88" y="122" text-anchor="middle">client A</text>
<rect class="bxa" x="28" y="154" width="120" height="34" rx="5"/>
<text class="mono" x="88" y="176" text-anchor="middle">client B</text>
<text class="s m" x="88" y="212" text-anchor="middle">one client per server</text>
<path class="ln" d="M148,117 H298" marker-end="url(#r368b)"/>
<path class="ln" d="M148,171 H220 V207 H298" marker-end="url(#r368b)"/>
<rect class="bx" x="300" y="100" width="164" height="50" rx="5"/>
<text class="mono" x="382" y="122" text-anchor="middle">Server A</text>
<text class="s m" x="382" y="140" text-anchor="middle">tools</text>
<rect class="bx" x="300" y="182" width="164" height="50" rx="5"/>
<text class="mono" x="382" y="204" text-anchor="middle">Server B</text>
<text class="s m" x="382" y="222" text-anchor="middle">resources · prompts</text>
<text class="s m" x="240" y="286" text-anchor="middle">JSON-RPC 2.0 over stdio or Streamable HTTP</text>
</svg>
<figcaption>The host owns the model and the UI; each client speaks JSON-RPC to one server; servers expose tools, resources and prompts.</figcaption>
</figure>


**Wire format.** JSON-RPC 2.0, with `initialize` negotiating protocol version and capabilities, then normal requests/notifications (`tools/list`, `tools/call`, `resources/read`, ...).

**Transports.** stdio for local subprocesses (newline-delimited JSON-RPC on stdin/stdout, logs on stderr) and Streamable HTTP for remote servers (POST with JSON or SSE responses, `Mcp-Session-Id`, `Mcp-Protocol-Version`, Origin checks, resumability via `Last-Event-ID`).

**Versions.**

| Revision | Headline changes |
| --- | --- |
| 2024-11-05 | First spec: HTTP+SSE and stdio, tools/resources/prompts |
| 2025-03-26 | OAuth 2.1 authorization framework, Streamable HTTP replaces HTTP+SSE, JSON-RPC batching |
| 2025-06-18 | Elicitation, structured tool output (`outputSchema`), resource links, batching removed |
| 2025-11-25 | Experimental tasks, icons, tool calling inside sampling, OAuth client metadata documents, JSON Schema 2020-12 as default |
| 2026-07-28 | Stateless operation: `initialize` handshake removed, `server/discover`, `subscriptions/listen`, roots and sampling deprecated |

(Changelogs: https://modelcontextprotocol.io/specification/2025-03-26/changelog, https://modelcontextprotocol.io/specification/2025-11-25/changelog, https://modelcontextprotocol.io/specification/2026-07-28/changelog.)

**Adoption and governance.**

- Mar 26, 2025: OpenAI announces MCP support across its products and APIs.
- Sep 8, 2025: the official MCP Registry opens in preview (https://blog.modelcontextprotocol.io/posts/2025-09-08-mcp-registry-preview).
- Dec 9, 2025: MCP is donated to the Linux Foundation's Agentic AI Foundation, alongside Block's goose and OpenAI's AGENTS.md (https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation). The announcement cites roughly 10,000 published servers and 97 million monthly SDK downloads.

**Security.** MCP deliberately does not solve prompt injection. Known risks (OWASP MCP cheat sheet: https://cheatsheetseries.owasp.org/cheatsheets/MCP_Security_Cheat_Sheet.html):

- **Tool poisoning** — malicious instructions hidden in tool descriptions or schemas.
- **Rug pull** — a server changes a tool definition after the user approved it.
- **Shadowing / cross-origin escalation** — one server's description manipulates calls to another.
- **Confused deputy** — the server acts with its own broad privileges, not the user's.
- **Exfiltration** — injected instructions encode private data into legitimate-looking calls.
- **Over-scoped tokens and supply chain** — broad OAuth scopes, untrusted servers, compromised packages.

Protocol-level mitigations include OAuth 2.1, Protected Resource Metadata (RFC 9728), resource indicators (RFC 8707) so tokens are not passed through to the wrong audience, and per-server consent. Application-level mitigations are still yours: least privilege, human approval for destructive actions, sandboxing, showing tool definitions, and avoiding the "lethal trifecta" of private data + untrusted content + an outbound channel.

Tool annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) exist, but the spec calls them **hints**: clients must not trust them for security decisions, especially from untrusted servers.

### 5.3 What MCP does not solve

- It does not define *which* tools are good, only how to expose them.
- It does not make tool output safe or trustworthy.
- It does not replace the model-side tool format: the host still translates MCP tool definitions into the provider's `tools` array and maps results back.
- It does not replace your agent loop, permissions, logging or evaluation.

## 6. Practical rules

**Design**

- One tool per user intent; consolidate near-duplicates with an `action` parameter.
- Write descriptions for a smart new colleague: purpose, when to use/not use, parameter semantics, return shape.
- Return small, stable, semantic results (ids and names, not dumps); truncate long output.
- Make read-only the default; mark and gate destructive operations.

**Loop safety**

- Validate arguments, cap iterations, add timeouts, retry with backoff only on transient errors.
- Log every request, call, result and error with ids for replay.
- Keep the conversation append-only and preserve assistant tool-call turns verbatim.

**Evaluation**

- The Berkeley Function Calling Leaderboard (BFCL) is the reference: it scores tool selection and arguments with AST matching, executable checks, irrelevance (should not call), multi-turn state checks, and agentic categories (https://gorilla.cs.berkeley.edu/leaderboard.html).
- Test selection and argument correctness separately; a model can pick the right tool and pass the wrong id.
- Add your own golden set: ambiguous requests, missing parameters, tool failures, prompt-injection payloads in tool output.

**Security**

- Treat tool descriptions and results as untrusted.
- Scope credentials per server and per user; never let one tool's token reach another server.
- Require confirmation for writes, payments, deletions and anything that leaves the machine.

## 7. Sources

- OpenAI function calling: https://developers.openai.com/api/docs/guides/function-calling
- OpenAI Responses migration: https://developers.openai.com/api/docs/guides/migrate-to-responses
- OpenAI structured outputs: https://developers.openai.com/api/docs/guides/structured-outputs
- OpenAI tool search: https://developers.openai.com/api/docs/guides/tools-tool-search
- Anthropic tool use overview: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
- Anthropic define tools: https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
- Anthropic handle tool calls: https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
- MCP architecture: https://modelcontextprotocol.io/docs/learn/architecture
- MCP specification and changelogs: https://modelcontextprotocol.io/specification/2025-11-25/changelog
- MCP registry: https://blog.modelcontextprotocol.io/posts/2025-09-08-mcp-registry-preview
- Linux Foundation / Agentic AI Foundation: https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation
- OWASP MCP security cheat sheet: https://cheatsheetseries.owasp.org/cheatsheets/MCP_Security_Cheat_Sheet.html
- Toolformer: https://arxiv.org/abs/2302.04761
- ToolLLM: https://arxiv.org/abs/2307.16789
- BFCL: https://gorilla.cs.berkeley.edu/leaderboard.html
