# 369 — Function Calling Basics

**Part:** 10 Agents
**Section:** Tool Use — Function Calling & Protocols
**Status:** done
**Started:** 2026-12-20
**Method:** Read the seed long read, then primary docs and papers → point notes → report

## What we are looking at

Function calling is the contract that lets a language model ask the host program to run a function. The model does not run anything. It emits a structured message (a tool name plus arguments), the host parses, validates and executes it, and sends the result back as another message. Everything else (schemas, provider formats, protocols) is machinery around that split.

The syllabus names three pieces:

- **Schema and JSON** — how a function is described to the model.
- **Model execution** — how the model produces the call.
- **Single round trip** — the full message exchange for one call.

## The core split: model proposes, host disposes

A tool is not the function. The function is code on your machine. What you give the model is a *description* of that code: a name, a sentence saying what it does, and a schema saying what arguments it takes. The model answers with data that fits the description. Your program decides whether to act on it.

That is why every provider's flow looks the same even though the field names differ:

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The model emits a tool call as text. The host parses it, runs the function, and sends the result back to the model as a message.">
<defs><marker id="f369a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The model proposes, the host disposes</text>
<rect class="bxa" x="150" y="40" width="180" height="44" rx="6"/>
<text x="240" y="67" text-anchor="middle">Model (LLM)</text>
<rect class="bx" x="150" y="116" width="180" height="44" rx="6"/>
<text class="s mono" x="240" y="143" text-anchor="middle">tool_call: name + JSON args</text>
<rect class="bx" x="150" y="192" width="180" height="44" rx="6"/>
<text x="240" y="219" text-anchor="middle">Your code</text>
<rect class="bx" x="356" y="192" width="104" height="44" rx="6"/>
<text class="s mono" x="408" y="219" text-anchor="middle">function()</text>
<path class="ln" d="M240,84 V112" marker-end="url(#f369a)"/>
<text class="s m" x="248" y="104">emits</text>
<path class="ln" d="M240,160 V188" marker-end="url(#f369a)"/>
<text class="s m" x="248" y="180">you parse</text>
<path class="ln" d="M330,206 H352" marker-end="url(#f369a)"/>
<text class="s m" x="341" y="200" text-anchor="middle">call</text>
<path class="la" d="M356,224 H334" marker-end="url(#f369a)"/>
<text class="s m" x="341" y="242" text-anchor="middle">return</text>
<path class="ln" d="M150,214 H120 V62 H146" marker-end="url(#f369a)"/>
<text class="s m" x="112" y="130" text-anchor="end">tool result</text>
<text class="s m" x="112" y="148" text-anchor="end">message</text>
</svg>
<figcaption>The model only writes the call. Your code owns the function, so it validates the arguments, runs them, and feeds the result back.</figcaption>
</figure>

Two consequences shape everything else:

- **The call is data, so it can be wrong.** A name can be hallucinated, arguments can be malformed or stale, a value can parse and still be wrong. The host has to check.
- **The model only learns the outcome through the next message.** A tool result is just context. If you do not append it, the model cannot know what happened.

## Schema and JSON

A tool definition has three useful parts: the **name**, the **description** (the model reads it to decide *when* to call), and the **parameter schema** (the model reads it to decide *what* to pass). All three major APIs take JSON Schema for the parameters:

- **OpenAI**: `tools: [{type: "function", function: {name, description, parameters}}]`.
- **Anthropic**: `tools: [{name, description, input_schema}]`.
- **Gemini**: `functionDeclarations: [{name, description, parameters}]` (an OpenAPI-style subset).

JSON Schema is a validation vocabulary, not a type system in the programming-language sense. The keywords that matter most for tools:

- `type` — `object`, `string`, `number`, `integer`, `boolean`, `array`, `null`.
- `properties` — the allowed keys and their schemas.
- `required` — which keys must be present.
- `enum` / `const` — the exact allowed values.
- `$ref` / `$defs` — reuse one subschema in several places.
- `additionalProperties` — whether keys not in `properties` are allowed.

The defaults are permissive, and this is the usual first surprise: **a property is optional unless it is listed in `required`, and extra properties are allowed unless `additionalProperties` is `false`.** A schema with `properties` but no `required` therefore permits `{}`. OpenAI's strict mode removes the ambiguity: the schema must set `additionalProperties: false` and must list every property in `required` (optional fields are expressed as a union with `null`).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A tool definition holds a name, a description and a JSON Schema. The model fills the schema and emits an arguments object.">
<defs><marker id="f369b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A tool is a contract, not code</text>
<rect class="bx" x="20" y="40" width="250" height="190" rx="6"/>
<text class="s mono" x="36" y="66">name: get_weather</text>
<text class="s mono" x="36" y="88">description: "Weather"</text>
<text class="s mono" x="36" y="110">parameters:</text>
<text class="s mono" x="36" y="132">  type: object</text>
<text class="s mono" x="36" y="154">  properties:</text>
<text class="s mono" x="36" y="176">    city: {type: string}</text>
<text class="s mono" x="36" y="198">  required: [city]</text>
<text class="s mono" x="36" y="220">  additionalProperties: false</text>
<rect class="bxo" x="310" y="90" width="150" height="90" rx="6"/>
<text class="s m" x="385" y="114" text-anchor="middle">arguments</text>
<text class="s mono" x="385" y="142" text-anchor="middle">{"city": "Pune"}</text>
<text class="s m" x="385" y="164" text-anchor="middle">a JSON instance</text>
<path class="ln" d="M270,135 H306" marker-end="url(#f369b)"/>
<text class="s m" x="288" y="127" text-anchor="middle">fills</text>
<text class="s m" x="20" y="258">properties are optional unless in required</text>
<text class="s m" x="20" y="278">extra keys allowed unless additionalProperties: false</text>
</svg>
<figcaption>The schema is the contract; the arguments are one instance that must satisfy it. Validation belongs on the host, before anything runs.</figcaption>
</figure>

Two practical notes:

- **The schema is prompt, and you pay for it.** It is serialized into the model's context on every request and billed as input tokens. In a measured agent trace (2026), tool schemas plus the provider's tool-use preamble were 69.1% of baseline input tokens, and the preamble alone was 1602 tokens per request. Fewer, tighter tools save money and context.
- **The description is part of the API.** "Get the weather" and "Get the current weather for one city; do not use for forecasts" produce different tool choices. Descriptions are how you steer selection; the schema only steers the arguments.

## Model execution

The model is a next-token predictor. A tool call is a sequence of tokens in a format the model was trained to produce: typically a special token opens a call, then the name, then the arguments as JSON, then a closing token. The chat template is what wraps your `tools` array and messages in exactly the tokens the model saw during training, which is why the same model can behave differently under two serving stacks.

**This can be learned, not only prompted.** Toolformer (2023) showed a language model can teach itself to use APIs: sample candidate calls, execute them, keep the calls whose result lowers the loss on the following text, and fine-tune on the kept ones. The model learns *when* to call, *which* tool, and *what arguments*. ReAct showed the complementary prompting pattern: interleave reasoning traces and actions in one generation. Gorilla attacked the selection side: with thousands of overlapping APIs, retrieve the relevant API docs and fine-tune the model to call them correctly.

**Decoding can be constrained.** Three levels are often confused:

1. **Plain sampling** — the model may emit malformed JSON.
2. **JSON mode** — the output is valid JSON, but it need not match your schema.
3. **Schema-constrained decoding** (structured outputs, strict mode) — only tokens that keep the output valid against *your* schema are allowed.

The machinery for (3) comes from grammar-guided decoding. Outlines (2023) compiles a regular expression or grammar into a finite-state machine over the vocabulary and builds an index so the set of allowed next tokens is found in O(1) on average. XGrammar (2024) makes the same idea fast for general context-free grammars by caching the token mask per grammar state, so the cost of checking is near zero compared with the model forward pass.

The guarantee is narrow: **the output parses and matches the declared types and enums. It does not make the values true.** `{"city": "Pune"}` is valid whether the user meant Pune or Paris. A date in a free-form string can still be impossible. Semantic checks stay in your code.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="At the prefix open brace quote city colon quote, the model scores every next token. The grammar keeps only tokens that keep the JSON valid: Pune, Paris and a closing quote. It masks 42, a closing brace and null.">
<text class="h" x="20" y="22">Grammar-constrained decoding</text>
<text class="s mono m" x="20" y="52">prefix: {"city": "</text>
<rect class="fo" x="40" y="80" width="44" height="90"/>
<rect class="fw" x="108" y="100" width="44" height="70"/>
<rect class="fw" x="176" y="110" width="44" height="60"/>
<rect class="fo" x="244" y="120" width="44" height="50"/>
<rect class="fw" x="312" y="130" width="44" height="40"/>
<rect class="fo" x="380" y="140" width="44" height="30"/>
<path class="gr" d="M30,170 H450"/>
<text class="s mono" x="62" y="190" text-anchor="middle">Pune</text>
<text class="s mono" x="130" y="190" text-anchor="middle">42</text>
<text class="s mono" x="198" y="190" text-anchor="middle">}</text>
<text class="s mono" x="266" y="190" text-anchor="middle">Paris</text>
<text class="s mono" x="334" y="190" text-anchor="middle">null</text>
<text class="s mono" x="402" y="190" text-anchor="middle">"</text>
<text class="s ok" x="62" y="212" text-anchor="middle">kept</text>
<text class="s wa" x="130" y="212" text-anchor="middle">masked</text>
<text class="s wa" x="198" y="212" text-anchor="middle">masked</text>
<text class="s ok" x="266" y="212" text-anchor="middle">kept</text>
<text class="s wa" x="334" y="212" text-anchor="middle">masked</text>
<text class="s ok" x="402" y="212" text-anchor="middle">kept</text>
<text class="s m" x="20" y="248">The grammar masks every token that would break the JSON.</text>
<text class="s m" x="20" y="270">Syntax is guaranteed. Values are not.</text>
</svg>
<figcaption>Constrained decoding samples from the same model, just with illegal continuations removed. It cannot choose the right city for you.</figcaption>
</figure>

**Tool choice and parallelism** are host-side controls on top of this:

- **OpenAI**: `tool_choice` = `auto`, `required`, `none`, or a named function; `parallel_tool_calls: false` forces zero or one call.
- **Anthropic**: `tool_choice` = `auto`, `any`, `tool`; `disable_parallel_tool_use` sits inside `tool_choice`.
- **Gemini**: `function_calling_config` with mode `AUTO`, `ANY` (optionally restricted by `allowed_function_names`) or `NONE`.

Parallel calls matter because one response can contain several calls that your host may run concurrently, and each must get its own result message.

## Single round trip

"Single round trip" means one complete call cycle: one request, one model response carrying a call, one execution, one request carrying the result, one final response. Multi-step agents simply repeat it.

**OpenAI Chat Completions, step by step:**

1. Send `messages` plus `tools`.
2. The response comes back with `finish_reason: "tool_calls"` and an assistant message holding `tool_calls[]`. Each entry is `{id, type: "function", function: {name, arguments}}`. **`arguments` is a JSON string**, not an object.
3. Your code parses that string, validates it against the schema, checks permissions, and runs the function.
4. Append the assistant message *exactly as received* (it contains the calls), then one `{role: "tool", tool_call_id, content}` message per call.
5. Send the whole history again. The model either answers or calls another tool.

**Anthropic Messages** is the same loop with different shapes: the assistant content contains `tool_use` blocks `{id, name, input}`, `input` is already an object, and `stop_reason` is `"tool_use"`. You append that assistant message, then a **user** message with `tool_result` blocks `{tool_use_id, content}` (plus `is_error: true` when the tool failed) before sending again.

**Gemini** returns `functionCall` parts with `name`, `args` and an `id`; you answer with `functionResponse` parts.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Request one holds the system prompt plus tools and the user message. Response one holds the assistant tool call. Request two resends the first two blocks, appends the assistant call and the tool results. Response two is the final answer.">
<text class="h" x="20" y="22">One round trip, four messages</text>
<text class="s m" x="20" y="48">1 request</text>
<rect class="bx" x="20" y="56" width="150" height="32" rx="4"/>
<text class="s mono" x="95" y="77" text-anchor="middle">system + tools</text>
<rect class="bxa" x="178" y="56" width="80" height="32" rx="4"/>
<text class="s mono" x="218" y="77" text-anchor="middle">user</text>
<text class="s m" x="20" y="112">2 response</text>
<rect class="bxo" x="20" y="120" width="250" height="32" rx="4"/>
<text class="s mono" x="145" y="141" text-anchor="middle">assistant: tool_calls</text>
<text class="s m" x="20" y="180">3 request again (resent + results)</text>
<rect class="bx" x="20" y="188" width="100" height="32" rx="4"/>
<text class="s mono" x="70" y="209" text-anchor="middle">system</text>
<rect class="bx" x="128" y="188" width="54" height="32" rx="4"/>
<text class="s mono" x="155" y="209" text-anchor="middle">user</text>
<rect class="bxo" x="190" y="188" width="108" height="32" rx="4"/>
<text class="s mono" x="244" y="209" text-anchor="middle">assistant</text>
<rect class="bxa" x="306" y="188" width="154" height="32" rx="4"/>
<text class="s mono" x="383" y="209" text-anchor="middle">tool result</text>
<path class="gr dash" d="M182,184 V224"/>
<text class="s m" x="20" y="248">4 response</text>
<rect class="bxo" x="20" y="256" width="250" height="32" rx="4"/>
<text class="s mono" x="145" y="277" text-anchor="middle">assistant: final answer</text>
<text class="s m" x="20" y="312">dashed line = what is new in request 3</text>
</svg>
<figcaption>The API keeps no memory between calls: the second request carries the first request, the model's call, and the tool output.</figcaption>
</figure>

**Stateless by default.** Chat Completions stores nothing between requests; the "conversation" lives in your code and you re-upload it every time. That is why step 4 is "append the assistant message exactly": the model needs to see its own call next to the result, and the API needs the ids to match. The Responses API adds `previous_response_id`, which lets the provider keep the earlier turns instead of you resending them.

The three providers agree on the concepts and differ only in spelling:

<figure class="dg">
<svg viewBox="0 0 520 270" role="img" aria-label="A comparison table. Declaring a tool: OpenAI tools dot function dot parameters, Anthropic tools dot input_schema, Gemini functionDeclarations dot parameters. The call: OpenAI tool_calls dot function dot arguments as a string, Anthropic tool_use dot input as an object, Gemini functionCall dot args. The result: OpenAI role tool with tool_call_id, Anthropic tool_result with tool_use_id, Gemini functionResponse. Matching: call id, tool use id, id.">
<text class="h" x="16" y="24">Same three concepts, three spellings</text>
<rect class="bxa" x="80" y="40" width="146" height="30" rx="4"/>
<text x="153" y="60" text-anchor="middle">OpenAI</text>
<rect class="bxa" x="226" y="40" width="146" height="30" rx="4"/>
<text x="299" y="60" text-anchor="middle">Anthropic</text>
<rect class="bxa" x="372" y="40" width="146" height="30" rx="4"/>
<text x="445" y="60" text-anchor="middle">Gemini</text>
<text class="s m" x="12" y="94">declare</text>
<rect class="bx" x="80" y="70" width="146" height="40"/>
<text class="s mono" x="153" y="87" text-anchor="middle">tools[].function</text>
<text class="s mono" x="153" y="102" text-anchor="middle">parameters</text>
<rect class="bx" x="226" y="70" width="146" height="40"/>
<text class="s mono" x="299" y="87" text-anchor="middle">tools[]</text>
<text class="s mono" x="299" y="102" text-anchor="middle">input_schema</text>
<rect class="bx" x="372" y="70" width="146" height="40"/>
<text class="s mono" x="445" y="87" text-anchor="middle">functionDeclarations</text>
<text class="s mono" x="445" y="102" text-anchor="middle">parameters</text>
<text class="s m" x="12" y="134">call</text>
<rect class="bx" x="80" y="112" width="146" height="40"/>
<text class="s mono" x="153" y="129" text-anchor="middle">tool_calls[]</text>
<text class="s mono" x="153" y="144" text-anchor="middle">function.arguments</text>
<rect class="bx" x="226" y="112" width="146" height="40"/>
<text class="s mono" x="299" y="129" text-anchor="middle">content[]</text>
<text class="s mono" x="299" y="144" text-anchor="middle">tool_use.input</text>
<rect class="bx" x="372" y="112" width="146" height="40"/>
<text class="s mono" x="445" y="129" text-anchor="middle">parts[]</text>
<text class="s mono" x="445" y="144" text-anchor="middle">functionCall.args</text>
<text class="s m" x="12" y="174">result</text>
<rect class="bx" x="80" y="152" width="146" height="40"/>
<text class="s mono" x="153" y="169" text-anchor="middle">role: "tool"</text>
<text class="s mono" x="153" y="184" text-anchor="middle">tool_call_id</text>
<rect class="bx" x="226" y="152" width="146" height="40"/>
<text class="s mono" x="299" y="169" text-anchor="middle">tool_result</text>
<text class="s mono" x="299" y="184" text-anchor="middle">tool_use_id</text>
<rect class="bx" x="372" y="152" width="146" height="40"/>
<text class="s mono" x="445" y="169" text-anchor="middle">functionResponse</text>
<text class="s mono" x="445" y="184" text-anchor="middle">same id</text>
<text class="s m" x="12" y="214">match by</text>
<rect class="bx" x="80" y="192" width="146" height="40"/>
<text class="s mono" x="153" y="217" text-anchor="middle">call id</text>
<rect class="bx" x="226" y="192" width="146" height="40"/>
<text class="s mono" x="299" y="217" text-anchor="middle">tool_use id</text>
<rect class="bx" x="372" y="192" width="146" height="40"/>
<text class="s mono" x="445" y="217" text-anchor="middle">id</text>
<text class="s m" x="16" y="258">arguments: a JSON string in OpenAI, an object in Anthropic and Gemini</text>
</svg>
<figcaption>The concepts are identical everywhere: declare, call, return a result, match by id. Only the field names and the argument type change.</figcaption>
</figure>

## Failure modes

Because the call is generated text, every layer can fail. The useful taxonomy (ToolScan, 2024, groups errors into seven types) collapses to:

- **Format errors** — `arguments` is not valid JSON, or is truncated by a length limit.
- **Schema errors** — a required key is missing, a type is wrong, an extra key appears.
- **Wrong tool** — a plausible but nonexistent name, or the right name for the wrong job.
- **Wrong arguments** — valid against the schema and still wrong: stale ids, made-up values, the wrong unit, the wrong city.
- **Redundant or repeated calls** — calling the same tool with the same arguments again, or retrying an invalid call unchanged.
- **Ignoring the result** — the model answers as if the tool had not run, or contradicts what it returned.

Two system-level failures deserve their own line:

**Retry loops.** If a call fails to parse and the error is fed back, the model may repeat the identical invalid call. The fix is host-side: validate first, report the exact validation error, bound the retries, and never execute a call you could not parse.

**Tool output is untrusted content.** A web page, an email, a file, or a database row returned by a tool can contain instructions. The model cannot reliably tell data from instructions, so a malicious tool result can steer the next call. Simon Willison's **lethal trifecta** names the dangerous combination: access to private data, exposure to untrusted content, and a way to send data out. Any two are manageable; all three is an attack path.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A triangle of three capabilities: private data, untrusted content and exfiltration, with a tool-using agent in the middle. All three together let an injected instruction steal data.">
<text class="h" x="20" y="22">The lethal trifecta</text>
<path class="ln" d="M215,94 L130,216"/>
<path class="ln" d="M265,94 L350,216"/>
<path class="ln" d="M190,242 H290"/>
<rect class="bxw" x="165" y="50" width="150" height="44" rx="6"/>
<text x="240" y="77" text-anchor="middle">private data</text>
<rect class="bxw" x="30" y="220" width="160" height="44" rx="6"/>
<text x="110" y="247" text-anchor="middle">untrusted content</text>
<rect class="bxw" x="290" y="220" width="160" height="44" rx="6"/>
<text x="370" y="247" text-anchor="middle">exfiltration</text>
<rect class="bxa" x="165" y="150" width="150" height="44" rx="6"/>
<text class="s" x="240" y="177" text-anchor="middle">agent with tools</text>
<text class="s m" x="240" y="300" text-anchor="middle">any two are fine; all three is an attack path</text>
</svg>
<figcaption>A tool result is the classic untrusted channel. If the agent can also read private data and send things out, an injected instruction can steal it.</figcaption>
</figure>

**Reliability is measurable, and the numbers are sobering.** The Berkeley Function Calling Leaderboard (BFCL) scores single-turn, parallel, multi-turn and live tool calls. τ-bench goes further: a simulated user talks to an agent that must follow a domain policy with real API tools, and success is checked against the final database state. Its own abstract reports that state-of-the-art function-calling agents like gpt-4o succeed on **<50%** of tasks, and are inconsistent: **pass^8 < 25%** in retail, where pass^k is the chance that *all k* independent tries of the same task succeed.

## Protocol lineage: from per-provider formats to MCP

Every provider invented its own JSON shape first. The Model Context Protocol (MCP), introduced by Anthropic in November 2024, standardizes the *connection* instead of the call: an MCP server exposes tools, resources and prompts over JSON-RPC 2.0, and any client (an agent, an IDE, a chat app) can use it.

For tools, two methods carry the whole contract:

- `tools/list` returns each tool's `name`, `description` and `inputSchema` (JSON Schema).
- `tools/call` takes a name plus arguments and returns a `content` array (text, images, resources), optionally `structuredContent` for machine-readable output, and `isError` for a tool that failed.

The spec deliberately separates **protocol errors** (bad JSON-RPC, unknown method, invalid params) from **tool execution errors** (`isError: true`, reported to the model so it can react) from **tool-level annotations**. OpenAI adopted MCP in March 2025, and the protocol was donated to the Linux Foundation's Agentic AI Foundation in December 2025.

The layering is now clear: JSON-RPC moves the messages, MCP defines discovery and invocation, JSON Schema describes the arguments, and the model call itself stays provider-specific.

## The single fact

**Function calling is a split, not a capability: the model emits a name plus JSON arguments as text, and the host owns everything real — parsing, validating, permission, execution, and sending the result back as another message.** The schema is the contract between them (JSON Schema, permissive by default: properties optional unless `required`, extra keys allowed unless `additionalProperties: false`), the model's output is only an instance of that contract, and constrained decoding can guarantee the instance is syntactically valid but never that it is semantically right. One round trip is request → assistant call → host execution → request with the tool result → final answer, and on a stateless API you resend the entire history each time, matching results to calls by id. The failure surface follows directly: malformed or wrong calls need host-side validation and bounded retries, and tool output must be treated as untrusted content because it can carry injected instructions into the next model call.

## Sources

- OpenAI, *Function calling and other API updates* (June 13, 2023): https://openai.com/index/function-calling-and-other-api-updates/
- OpenAI, *Function calling* guide: https://platform.openai.com/docs/guides/function-calling
- OpenAI, *Structured model outputs* (strict mode): https://developers.openai.com/api/docs/guides/structured-outputs
- Anthropic, *Define tools*: https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
- Anthropic, *Handle tool calls*: https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
- Google, *Function calling with the Gemini API*: https://ai.google.dev/gemini-api/docs/function-calling
- JSON Schema, *Object* keywords: https://json-schema.org/understanding-json-schema/reference/object
- JSON Schema, *Enumeration*: https://json-schema.org/understanding-json-schema/reference/enum
- Schick et al., *Toolformer: Language Models Can Teach Themselves to Use Tools* (2023): https://arxiv.org/abs/2302.04761
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022): https://arxiv.org/abs/2210.03629
- Patil et al., *Gorilla: Large Language Model Connected with Massive APIs* (2023): https://arxiv.org/abs/2305.15334
- Willard and Louf, *Efficient Guided Generation for Large Language Models* (Outlines, 2023): https://arxiv.org/abs/2307.09702
- Dong et al., *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models* (2024): https://arxiv.org/abs/2411.15100
- Berkeley Function Calling Leaderboard: https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html
- Yao et al., *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains* (2024): https://arxiv.org/abs/2406.12045
- ToolScan, *A Benchmark for Characterizing Errors in Tool-Use LLMs* (2024): https://arxiv.org/abs/2411.13547
- Model Context Protocol, *Tools* specification: https://modelcontextprotocol.io/specification/latest/server/tools
- Anthropic, *Introducing the Model Context Protocol* (November 2024): https://www.anthropic.com/news/model-context-protocol
- JSON-RPC 2.0 specification: https://www.jsonrpc.org/specification
- Simon Willison, *The lethal trifecta for AI agents* (June 16, 2025): https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
- *Where the Tokens Go: A Measured Anatomy of LLM Agent Trajectory Costs* (2026): https://aclanthology.org/2026.realm-1.24.pdf
