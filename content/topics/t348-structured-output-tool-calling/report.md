# 348 — Structured output and tool calling lineage

**Part:** 09 Large Language Models > Building With LLMs — Prompting, Structured Output, Context & RAG > Structured output and tool calling lineage
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## What this topic is

A language model's native output is a stream of tokens, and any token in the vocabulary is legal at any step. Most programs need something narrower: a JSON object with named fields, a SQL query, a function name plus arguments, a regex match. This topic follows the lineage of ways people closed that gap:

1. ask nicely in the prompt, with JSON, XML or YAML as the target format;
2. JSON mode: constrain the sampler to the JSON language;
3. schema-enforced output: constrain it to one JSON Schema (or Pydantic model);
4. grammar engines: constrain it to any regular expression, CFG or GBNF grammar;
5. tool calling: a protocol where the schema is a function signature and the model's output is an action.

Each step moves work from the model's learned behaviour into the decoder, the schema, or the application protocol. Each step also has costs, and the last one is where structured output stops being a formatting trick and becomes an interface.

## The lineage at a glance

<figure class="dg">
<svg viewBox="0 0 460 330" role="img" aria-label="Five stages of the lineage. Prompt-only 2022 to 2023: the model learns the format from instructions and examples. JSON mode November 2023: the decoder only allows JSON. Structured outputs August 2024: the decoder follows a JSON Schema. Grammar engines 2021 to 2025: regex, CFG and GBNF constrain any formal language. Tool calling June 2023 onward: the schema is a function signature and the output is an action.">
<text class="h" x="20" y="24">Five stages, each one removes a failure</text>
<rect class="bxw" x="20" y="42" width="86" height="46" rx="5"/>
<text class="s" x="63" y="61" text-anchor="middle">1 prompt</text>
<text class="s m" x="63" y="78" text-anchor="middle">2022–23</text>
<text class="s" x="118" y="61">ask for JSON / XML / YAML in words</text>
<text class="s m" x="118" y="77">fails: chatter, fences, bad fields</text>
<rect class="bxa" x="20" y="104" width="86" height="46" rx="5"/>
<text class="s" x="63" y="123" text-anchor="middle">2 JSON mode</text>
<text class="s m" x="63" y="140" text-anchor="middle">Nov 2023</text>
<text class="s" x="118" y="123">decoder allows only valid JSON</text>
<text class="s m" x="118" y="139">still fixes: fields, types, values</text>
<rect class="bxa" x="20" y="166" width="86" height="46" rx="5"/>
<text class="s" x="63" y="185" text-anchor="middle">3 schema</text>
<text class="s m" x="63" y="202" text-anchor="middle">Aug 2024</text>
<text class="s" x="118" y="185">decoder follows one JSON Schema</text>
<text class="s m" x="118" y="201">still fixes: semantics, retries</text>
<rect class="bxo" x="20" y="228" width="86" height="46" rx="5"/>
<text class="s" x="63" y="247" text-anchor="middle">4 grammar</text>
<text class="s m" x="63" y="264" text-anchor="middle">2021–25</text>
<text class="s" x="118" y="247">regex, CFG, GBNF, Earley parser</text>
<text class="s m" x="118" y="263">still fixes: the model's own odds</text>
<rect class="bxo" x="20" y="290" width="86" height="34" rx="5"/>
<text class="s" x="63" y="311" text-anchor="middle">5 tools</text>
<text class="s" x="118" y="305">schema = function; output = action</text>
<text class="s m" x="118" y="321">2023 onward</text>
</svg>
<figcaption>Each stage keeps the guarantees of the one before it and adds one more: format, then structure, then grammar, then action.</figcaption>
</figure>

The stages are not eras that replaced each other. All five are in use today, often in the same application: an XML-tagged prompt, a JSON-Schema response, a grammar-backed tool argument, and a tool-result loop.

## Stage 1: prompt-only formats (JSON, XML, YAML)

The oldest method is to describe the shape in the prompt and hope the model complies. It works often enough to be the default in prototypes and fails often enough to break parsers: the model adds "Here is the JSON:", wraps it in markdown fences, invents a field, or writes `"create ticket"` where the code expects `"create_ticket"` (OpenAI's own docs still warn that JSON mode alone does not remove the need to handle malformed cases: https://developers.openai.com/api/docs/guides/structured-outputs).

Three formats dominate the prompt-only era, each with a different trade-off.

**JSON** is the default because almost every language has a parser and every API speaks it. It is also verbose: braces, quotes and repeated keys cost tokens, and a single missing comma invalidates the whole document. JSON Schema (https://json-schema.org/) later gave it a standard way to describe the shape, which is what makes stages 3 and 5 possible.

**XML** is what Anthropic recommends for structuring the *prompt*, not only the output: tags such as `<document>`, `<instructions>` and `<example>` separate parts of a long input, and the model is trained to attend to them (https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices). XML tolerates a missing closing tag more gracefully in practice because a parser can often recover, but it is even more token-hungry than JSON.

**YAML** is the cheapest to write and often the cheapest to generate, since it drops braces and quotes and uses indentation. The catch is that indentation is significant and error-prone, and YAML's type rules are surprising (`yes` is a boolean, `1.0` is a float, `Norway` used to be a country code). It is a good format for model-readable intermediate notes, a risky one for machine-consumed records.

How much does the format matter for accuracy? "Let Me Speak Freely?" (Tam et al., 2024, https://arxiv.org/abs/2408.02442) tested JSON, XML and YAML-style restrictions against free-form output on reasoning, NER, classification, sentiment and summarization. The headline result: strict format restrictions often *hurt* reasoning accuracy, can help some classification tasks, and no format wins everywhere. A later practical finding in the same paper is that YAML-style output tends to use fewer tokens than JSON. So the format is a real hyperparameter, not a cosmetic choice.

The lineage lesson is that prompting alone leaves the guarantee at "usually". Everything after this stage exists to move "usually" to "always" for the syntactic part.

## Stage 2: JSON mode

JSON mode turns "please output JSON" into a decoder constraint. OpenAI introduced it in November 2023 with `response_format={"type": "json_object"}` (now `text.format` in the Responses API), and it guarantees that the completion is parseable JSON (https://developers.openai.com/api/docs/guides/structured-outputs).

Two details from the docs matter more than the marketing:

- **You must still ask for JSON in the prompt.** If the word JSON never appears in the context, the model may emit an endless stream of whitespace until it hits the token limit. The API does not validate that your request makes sense.
- **The guarantee has edge cases.** The docs say output is valid JSON "except for some edge cases that you should detect and handle", and a generation cut off by `finish_reason: length` can be truncated mid-object. JSON mode constrains the grammar; it does not promise the document is complete.

JSON mode is usually implemented as constrained decoding against the JSON grammar: at each step, tokens that would make the prefix invalid JSON get probability zero. That is the same machinery as stage 4, with a fixed grammar instead of a user-supplied one. What it does not constrain is the schema: any keys, any nesting, any types are legal JSON, so the model can still return `{"error": "..."}` when you wanted a ticket.

## Stage 3: schema-enforced output

Schema-enforced output (OpenAI calls it Structured Outputs; Gemini calls it structured output; Anthropic exposes it for tool inputs and JSON outputs) takes the next step: the constraint is the user's schema, not just the JSON grammar.

The interface is JSON Schema plus a "strict" flag. In OpenAI's API:

```json
{
  "text": {
    "format": {
      "type": "json_schema",
      "strict": true,
      "schema": { "...": "..." }
    }
  }
}
```

The supported subset is deliberately small (https://developers.openai.com/api/docs/guides/structured-outputs): `string`, `number`, `boolean`, `integer`, `object`, `array`, `enum`, `anyOf`, and a few companions such as `$defs` and `$ref`. Two rules surprise people:

- **`additionalProperties: false` is required** on every object, so the model cannot invent extra keys.
- **Every property must be in `required`.** To express an optional field, make it nullable (`["string", "null"]`) instead of leaving it out.

Recursive schemas are supported. The API compiles the schema to a context-free grammar once, caches the compiled artifact per schema, and reuses it; the docs warn that the first request with a complex new schema can add up to a minute of latency. Refusals are surfaced as a separate `refusal` field, so a safety refusal is distinguishable from a malformed answer.

Anthropic's version is split by surface: `strict: true` on a tool guarantees that the tool input matches its `input_schema` (https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use), and JSON outputs use an output format with a schema. The docs note that the schema is cached as a grammar artifact for up to 24 hours, which is the same design as OpenAI's per-schema cache. Gemini takes `responseMimeType: "application/json"` plus a schema, and its SDKs accept Pydantic or Zod directly (https://ai.google.dev/gemini-api/docs/structured-output).

### Pydantic and Instructor

Writing raw JSON Schema by hand is tedious and error-prone, so the Python ecosystem put a typed layer on top.

- **Pydantic** models are Python classes with type annotations, and `model_json_schema()` emits a JSON Schema (Draft 2020-12 by default: https://docs.pydantic.dev/latest/concepts/json_schema/). `Literal[...]` becomes `enum`, `str | None` becomes a nullable type, nested models become `$defs`.
- **Instructor** (https://python.useinstructor.com/) wraps a model client and a Pydantic class: it sends the schema, parses the reply into the class, catches validation errors, feeds them back to the model, and retries up to `max_retries`. It works in several modes (native tools, JSON, markdown JSON, plain text) so the same code can target providers with different capabilities.

The typed layer is where "schema" becomes a programming interface: the model's return value is now a typed object in your language, and a validation failure is an exception you can handle rather than a parsing bug you discover in production.

## Stage 4: constrained decoding engines

Under the API, all of the above is one idea: at each decoding step, compute the set of tokens that keep the output inside a formal language, set the logits of every other token to negative infinity, then sample as usual. The differences between engines are entirely in how fast and how generally they can compute that mask.

The lineage here starts before LLMs. **PICARD** (Scholak et al., 2021, https://arxiv.org/abs/2109.05093) incrementally parsed the output of a seq2seq model for text-to-SQL, rejecting tokens that broke the SQL grammar. Geng et al. (2023, https://arxiv.org/abs/2305.13971) generalised grammar-constrained decoding to structured NLP tasks without fine-tuning. In parallel, the "prompting is programming" line — LMQL (Beurer-Kellner et al., 2022, https://arxiv.org/abs/2212.06094) and Microsoft's Guidance (2023) — treated generation as a program with typed holes.

The LLM-era engines differ mainly in data structure:

- **Outlines** (Willard & Louf, 2023, https://arxiv.org/abs/2307.09702) builds a finite-state machine for the target language and *indexes the vocabulary against FSM states*. Instead of testing all 50k+ tokens at every step, it precomputes which tokens are valid for each state, making mask construction O(1) on average. For context-free grammars it uses a pushdown automaton.
- **llama.cpp GBNF** is the hand-written grammar format that made constrained decoding available to local models: rules like `root ::= object`, character classes, repetition, alternation, and a `json` example grammar (https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md). It is simple to write and parser-based under the hood.
- **XGrammar** (Dong et al., 2024, https://arxiv.org/abs/2411.15100) splits the vocabulary into *context-independent* tokens, which can be pre-checked once per grammar state, and *context-dependent* ones, which are checked with a pushdown automaton. It also caches masks adaptively. The paper reports up to 100× speedup over prior engines with near-zero end-to-end overhead, and it is a default backend in vLLM.
- **llguidance** (Microsoft, https://github.com/guidance-ai/llguidance) uses a regex lexer plus an Earley parser, a token trie, and a "slicer" that walks only the parts of the trie that can still match. Its authors report roughly 50µs per mask on average and about 2ms startup (https://guidance-ai.github.io/llguidance/llg-go-brrr). It shipped in OpenAI's API for JSON Schema in May 2025 and is integrated in vLLM, SGLang, llama.cpp and Chromium.
- **SGLang** (Zheng et al., 2023, https://arxiv.org/abs/2312.07104) contributed compressed FSMs (merging equivalent states) and jump-forward decoding, which emits deterministic runs of tokens in one step instead of sampling them one by one. vLLM exposes all of this through a `structured_outputs` parameter with JSON, regex, choice, grammar and JSON-object options (https://docs.vllm.ai/en/latest/features/structured_outputs.html).

The speed problem is worth stating plainly, because it explains the whole engineering race. Naively, each token step costs a pass over the entire vocabulary against the current parser state, and the vocabulary is 32k–256k tokens. At 100 tokens/s that is millions of checks per second. The engines above win by precomputing, indexing, caching and slicing, so the mask is cheap enough to be always on.

### The cost nobody advertises: distribution distortion

Constrained decoding does not sample from the model's distribution conditioned on the grammar. It samples from the model's distribution *with invalid tokens renormalised away at each step*. Those are not the same distribution: greedy masking can push the model into low-probability continuations that happen to be grammatical, and the result can be a valid but implausible document.

Grammar-Aligned Decoding (Park et al., 2024, https://arxiv.org/abs/2405.21047) makes this precise and proposes adaptive sampling with approximation (ASAp) to sample from the grammar-conditioned distribution instead. JSONSchemaBench (Geng et al., 2025, https://arxiv.org/abs/2501.10868) measures the practical side: coverage of real schemas, mask-generation efficiency, and output quality across engines. Both are reminders that "it always parses" and "it is always right" are different claims.

## Stage 5: tool calling

Tool calling is the point where structured output stops being about formatting and becomes a protocol. The schema is no longer a document shape; it is a function signature, and the model's structured output is an instruction to the application to run code.

The idea has a research lineage:

- **ReAct** (Yao et al., 2022, https://arxiv.org/abs/2210.03629) interleaves Thought, Action and Observation, so the model can fetch information it does not have instead of hallucinating it.
- **Toolformer** (Schick et al., 2023, https://arxiv.org/abs/2302.04761) showed a model can learn *when* and *how* to call APIs self-supervised, by keeping calls that reduce the loss on the following text.
- **Gorilla** (Patil et al., 2023, https://arxiv.org/abs/2305.15334) focused on API calls with massive, changing API sets, and introduced APIBench plus AST-based evaluation of the generated call.
- **ToolLLM / ToolBench** (Qin et al., 2023, https://arxiv.org/abs/2307.16789) scaled the idea to 16,000+ real-world APIs and trained for multi-step tool use with a depth-first search decision tree.

The product lineage starts with **OpenAI function calling in June 2023**: a `tools` array, each tool with a name, description and JSON Schema `parameters`; the model replies with `tool_calls`, where `arguments` is a JSON *string* that the application must parse; the application runs the function and sends the result back as a tool message (https://developers.openai.com/api/docs/guides/function-calling). Anthropic's tool use is the same loop with different wire types: `tool_use` content blocks whose `input` is already a JSON object, and `tool_result` blocks carrying the output (https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview). Parallel tool calls, strict tool schemas, and streamed arguments came after.

Two protocol facts matter for anyone building on this:

- **The tool schema is a prompt as much as a constraint.** The name and description decide *when* the model calls the tool; the JSON Schema decides only *whether the arguments are well-formed*. A vague description produces the right JSON for the wrong function.
- **The application owns execution.** The model never runs anything. It emits a call; your code decides whether to run it, with what permissions, and what to send back. That is why tool calling and agent security are the same subject.

The newest layer is standardisation. **MCP** (Model Context Protocol), introduced by Anthropic in late 2024, is an open JSON-RPC protocol for exposing tools, resources and prompts to any model client (https://modelcontextprotocol.io/). Instead of every application inventing its own tool registry, an MCP server advertises tools with JSON Schemas and the client forwards them to the model. Evaluation moved too: the Berkeley Function Calling Leaderboard (BFCL) scores AST-level correctness of calls, then multi-turn and agentic scenarios (https://gorilla.cs.berkeley.edu/leaderboard.html).

## Where the two lineages meet

The neat summary is that tool calling *is* structured output applied to a function signature:

| Layer | Document output | Tool output |
|---|---|---|
| Format | JSON | JSON arguments |
| Schema | your JSON Schema | the tool's `parameters` schema |
| Decoding | strict/grammar-constrained | strict tool use |
| Consumer | your parser | your function dispatcher |
| Feedback | retry on validation error | tool result message |

The difference is the loop. A structured-output call is one shot: generate, parse, validate. A tool call is a turn in a conversation: generate, execute, feed the result back, generate again. That loop is what makes agents possible, and it is also why the schema discipline matters more, not less: a malformed argument is not a bad string, it is a bad side effect.

## Choosing a level

| Need | Cheapest sufficient tool |
|---|---|
| Human-readable notes | prompt-only YAML or Markdown |
| Parseable blob, shape checked later | JSON mode + your own validator |
| Typed object in code | Pydantic/Instructor over a strict schema |
| SQL, regex, code, custom DSL | grammar engine (GBNF, XGrammar, llguidance) |
| Model must act on the world | tool calling with strict schemas |

The failure mode of each level is different: prompt-only fails on syntax, JSON mode fails on schema, strict schema fails on semantics, grammar fails on distribution, and tool calling fails on permissions and side effects. Pick the level whose failure you can handle.

## Corrections to the book chapter

The chapter "Prompt Engineering" (ch12/03) presents three levels: prompt-based, API-level JSON mode, and schema-enforced structured output. That is the right ladder as far as it goes, but the deeper picture in this topic adds three things:

1. **JSON mode is already constrained decoding.** The chapter says level 2 "uses constrained decoding"; the same is true of level 3 and of grammar engines. The levels differ in the *language* being constrained (JSON, one schema, an arbitrary grammar), not in the mechanism.
2. **Tool calling is a separate axis, not level 3.5.** The chapter's level 3 merges "schema-enforced output" and "function calling". They share a schema mechanism but differ in the loop and in who executes the result.
3. **Guaranteed syntax is not guaranteed accuracy.** "Let Me Speak Freely?" shows strict formats can hurt reasoning, and GAD shows constrained decoding changes the distribution. The chapter's "model becomes a function with a typed return value" is true for the type, not for the semantics.

## Gotchas

- JSON mode without the word JSON in the prompt can loop on whitespace.
- A truncated response (`finish_reason: length`) is invalid JSON even in JSON mode.
- Strict schemas require `additionalProperties: false` and every property in `required`; use nullable fields for optional data.
- The first request with a new complex schema can be slow; the compiled grammar is cached afterwards.
- Enum values and field descriptions are part of the prompt; they steer the model as much as they constrain it.
- Constrained decoding can make a wrong answer look confident and well-formed. Validate business rules, not only the schema.
- Tool arguments arrive as a JSON string in OpenAI's API and as an object in Anthropic's; code that assumes one shape breaks on the other.
- A tool result is untrusted text. Prompt injection through tool output is the main security hole in the loop.
- Grammar engines differ in which JSON Schema features they support; a schema that works on one backend may be rejected by another.

## Sources

- OpenAI, Structured Outputs guide: https://developers.openai.com/api/docs/guides/structured-outputs
- OpenAI, Function calling guide: https://developers.openai.com/api/docs/guides/function-calling
- Anthropic, prompt engineering (XML tags): https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
- Anthropic, tool use overview: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
- Anthropic, strict tool use: https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use
- Google, Gemini structured output: https://ai.google.dev/gemini-api/docs/structured-output
- JSON Schema: https://json-schema.org/ and the 2020-12 reference: https://json-schema.org/understanding-json-schema/reference
- Pydantic JSON Schema: https://docs.pydantic.dev/latest/concepts/json_schema/
- Instructor: https://python.useinstructor.com/
- vLLM structured outputs: https://docs.vllm.ai/en/latest/features/structured_outputs.html
- llama.cpp GBNF: https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md
- llguidance: https://github.com/guidance-ai/llguidance and https://guidance-ai.github.io/llguidance/llg-go-brrr
- Outlines: https://arxiv.org/abs/2307.09702
- XGrammar: https://arxiv.org/abs/2411.15100
- SGLang: https://arxiv.org/abs/2312.07104
- PICARD: https://arxiv.org/abs/2109.05093
- Grammar-constrained decoding: https://arxiv.org/abs/2305.13971
- Grammar-Aligned Decoding: https://arxiv.org/abs/2405.21047
- JSONSchemaBench: https://arxiv.org/abs/2501.10868
- Let Me Speak Freely?: https://arxiv.org/abs/2408.02442
- LMQL: https://arxiv.org/abs/2212.06094
- ReAct: https://arxiv.org/abs/2210.03629
- Toolformer: https://arxiv.org/abs/2302.04761
- Gorilla: https://arxiv.org/abs/2305.15334
- ToolLLM: https://arxiv.org/abs/2307.16789
- MCP: https://modelcontextprotocol.io/
- BFCL: https://gorilla.cs.berkeley.edu/leaderboard.html
