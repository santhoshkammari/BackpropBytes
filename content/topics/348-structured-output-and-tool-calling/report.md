# 348 — Structured output and tool calling lineage

**Part:** 09 Large Language Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Getting machine-readable text out of a model is a ladder, not a single trick. First you ask nicely in the prompt, then you force valid JSON, then you hand over a schema, and finally you delete every token that would leave the grammar. That last rung is constrained decoding, and every serving stack now ships one: XGrammar, Outlines, llguidance, GBNF in llama.cpp. Tool calling is the same machinery with one schema per function, wrapped in a protocol where the model emits a call, the app runs it, and the result comes back as another message. This note follows the lineage and records what each rung actually guarantees.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The constrained decoding loop: the grammar automaton gives a mask of token ids that keep the output valid, invalid logits are set to minus infinity, softmax samples a token, and the token advances the automaton state before the next mask.">
<defs><marker id="s348d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one constrained decoding step</text>
<rect class="bx" x="110" y="40" width="260" height="34" rx="6"/><text class="s" x="240" y="61" text-anchor="middle">prompt + generated tokens</text>
<path class="ln" d="M240,74 V94" marker-end="url(#s348d1a)"/>
<rect class="bxa" x="110" y="96" width="260" height="34" rx="6"/><text class="s" x="240" y="117" text-anchor="middle">grammar → automaton state</text>
<text class="s m" x="380" y="117">compiled once</text>
<path class="ln" d="M240,130 V150" marker-end="url(#s348d1a)"/>
<rect class="bxa" x="110" y="152" width="260" height="34" rx="6"/><text class="s" x="240" y="173" text-anchor="middle">mask = ids that stay valid</text>
<text class="s m" x="380" y="173">per step</text>
<path class="ln" d="M240,186 V206" marker-end="url(#s348d1a)"/>
<rect class="bx" x="110" y="208" width="260" height="34" rx="6"/><text class="s" x="240" y="229" text-anchor="middle">logits[invalid] = −inf, softmax</text>
<path class="ln" d="M240,242 V262" marker-end="url(#s348d1a)"/>
<rect class="bxo" x="110" y="264" width="260" height="34" rx="6"/><text class="s" x="240" y="285" text-anchor="middle">sample, append, advance state</text>
<path class="ln dash" d="M110,281 H60 V169 H110" marker-end="url(#s348d1a)"/>
<text class="s m" x="20" y="310">the model never sees an illegal token</text>
</svg>
<figcaption>Constrained decoding is a loop: the grammar supplies a mask, the mask edits the logits, the sample advances the grammar, and the next mask depends on that state.</figcaption>
</figure>

## Deep reads

### Source 1: Geng et al. — Grammar-Constrained Decoding for Structured NLP Tasks (EMNLP 2023)
**URL:** https://arxiv.org/abs/2305.13971
**Author:** Saibo Geng, Martin Josifoski, Maxime Peyrard, Robert West

- Reframes a structured task as generation constrained by a grammar instead of a task-specific head or finetuning: the grammar encodes the label set, the entity inventory, or the parse structure.
- The grammar can be input-dependent: for entity disambiguation the allowed entity names come from the document being processed.
- At each step the decoder only considers tokens that leave the prefix a valid prefix of some string in the grammar. This is exactly the mask-then-sample loop every later engine implements.
- Reports GCD as a strong zero-shot baseline that narrows the gap to task-specific models on information extraction, entity disambiguation and constituency parsing.
- Lesson: the grammar is a program over the output. Validity of the string becomes the engine's job; correctness of the program stays yours.

### Source 2: how the mask is applied — logits processors and the sampler
**URL:** https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py ; https://docs.vllm.ai/en/latest/features/structured_outputs.html
**Author:** Hugging Face, vLLM

- A logits processor is a callable `(scores, input_ids) -> scores`; generation applies a list of them in order before warping and sampling.
- Grammar masking is one such processor: for each row, set `scores[id] = -inf` for every id that cannot extend the prefix, and leave the rest untouched.
- Softmax then puts all mass on legal ids. Relative odds among them are unchanged, so the model's preference still decides which valid token wins.
- This is conditioning, `p(y | y is a valid prefix)`, not post-hoc validation. No invalid string is ever generated, so syntax needs no retry.
- The mask is over token ids while the grammar is over characters. A token can span many grammar steps, so validity is a property of the whole token string (diagram below).
- vLLM applies the grammar bitmask before the sampler's penalties, temperature, min-p, top-k and top-p (our vLLM deep dive, `content/deepdives/vllm/09-sampling.md`), so those transforms only ever see legal tokens.
- vLLM has a `restore_when_all_masked` path: if the grammar allows only the stop token, its logit is restored so the request can end instead of deadlocking.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A generated prefix open-brace quote a quote walks the JSON grammar through states q0 to q4. From the current state q4, the token colon is valid and moves to q5, the token colon-space-1 is valid and moves to q6, and the token quote has no path so it is masked.">
<text class="h" x="20" y="22">grammar over characters, model over tokens</text>
<rect class="bx" x="20" y="58" width="40" height="34"/><text class="mono" x="40" y="81" text-anchor="middle">{</text>
<rect class="bx" x="60" y="58" width="40" height="34"/><text class="mono" x="80" y="81" text-anchor="middle">"</text>
<rect class="bx" x="100" y="58" width="40" height="34"/><text class="mono" x="120" y="81" text-anchor="middle">a</text>
<rect class="bx" x="140" y="58" width="40" height="34"/><text class="mono" x="160" y="81" text-anchor="middle">"</text>
<text class="s m" x="20" y="108" text-anchor="middle">q0</text>
<text class="s m" x="60" y="108" text-anchor="middle">q1</text>
<text class="s m" x="100" y="108" text-anchor="middle">q2</text>
<text class="s m" x="140" y="108" text-anchor="middle">q3</text>
<text class="s ac" x="180" y="108" text-anchor="middle">q4</text>
<text class="s ac" x="180" y="126" text-anchor="middle">now</text>
<text class="s m" x="200" y="81">prefix already generated</text>
<rect class="bxo" x="20" y="146" width="90" height="30" rx="4"/><text class="mono" x="65" y="167" text-anchor="middle">:</text>
<text class="s" x="130" y="167">q4 → q5   valid</text>
<rect class="bxo" x="20" y="190" width="90" height="30" rx="4"/><text class="mono" x="65" y="211" text-anchor="middle">: 1</text>
<text class="s" x="130" y="211">q4 → q6   valid, 3 characters</text>
<rect class="bxw" x="20" y="234" width="90" height="30" rx="4"/><text class="mono" x="65" y="255" text-anchor="middle">"</text>
<text class="s" x="130" y="255">no path from q4   masked</text>
</svg>
<figcaption>A token is checked as a whole string: it is legal when every one of its characters has a transition from the current state, and one token can advance the grammar by several states.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Six candidate tokens after an opening brace: the three property names have logits 2.1, 1.7 and 1.2 and keep positive probability 0.48, 0.32 and 0.20 after masking. The tokens open bracket, open brace and true have logits 0.9, 0.5 and minus 0.3, are set to minus infinity by the mask, and get probability zero.">
<text class="h" x="20" y="22">mask, then renormalize</text>
<text class="mono" x="58" y="48" text-anchor="middle">"name"</text>
<text class="mono" x="128" y="48" text-anchor="middle">"age"</text>
<text class="mono" x="198" y="48" text-anchor="middle">"id"</text>
<text class="mono" x="268" y="48" text-anchor="middle">[</text>
<text class="mono" x="338" y="48" text-anchor="middle">{</text>
<text class="mono" x="408" y="48" text-anchor="middle">true</text>
<text class="s m mono" x="58" y="70" text-anchor="middle">2.1</text>
<text class="s m mono" x="128" y="70" text-anchor="middle">1.7</text>
<text class="s m mono" x="198" y="70" text-anchor="middle">1.2</text>
<text class="s m mono" x="268" y="70" text-anchor="middle">0.9</text>
<text class="s m mono" x="338" y="70" text-anchor="middle">0.5</text>
<text class="s m mono" x="408" y="70" text-anchor="middle">−0.3</text>
<rect class="bxa" x="38" y="127" width="40" height="63"/>
<rect class="bxa" x="108" y="139" width="40" height="51"/>
<rect class="bxa" x="178" y="154" width="40" height="36"/>
<rect class="bx dash" x="248" y="187" width="40" height="3"/>
<rect class="bx dash" x="318" y="187" width="40" height="3"/>
<rect class="bx dash" x="388" y="187" width="40" height="3"/>
<text class="s wa" x="268" y="178" text-anchor="middle">−∞</text>
<text class="s wa" x="338" y="178" text-anchor="middle">−∞</text>
<text class="s wa" x="408" y="178" text-anchor="middle">−∞</text>
<path class="gr" d="M20,190 H460"/>
<text class="s ok mono" x="58" y="220" text-anchor="middle">0.48</text>
<text class="s ok mono" x="128" y="220" text-anchor="middle">0.32</text>
<text class="s ok mono" x="198" y="220" text-anchor="middle">0.20</text>
<text class="s m mono" x="268" y="220" text-anchor="middle">0</text>
<text class="s m mono" x="338" y="220" text-anchor="middle">0</text>
<text class="s m mono" x="408" y="220" text-anchor="middle">0</text>
<text class="s m" x="20" y="248">softmax over the survivors only:</text>
<text class="s m" x="20" y="266">the mask deletes, it never reorders.</text>
</svg>
<figcaption>Invalid tokens are pushed to −∞ and get zero probability. The remaining three are renormalized and keep their relative odds, so the model still chooses among them.</figcaption>
</figure>

### Source 3: XGrammar — pushing mask work off the critical path
**URL:** https://arxiv.org/abs/2411.15100 ; https://xgrammar.mlc.ai/docs/latest/
**Author:** Yixin Dong et al. (CMU, MLC-AI)

- Compiles a grammar (JSON Schema, EBNF/BNF, regex) into an automaton and produces, at every step, the set of token ids that keep the prefix valid.
- The cost is real: the mask has one entry per vocabulary item (128k–256k) and the check runs per token, per step, per request.
- Core split: context-independent tokens can be accepted without consulting the parser stack (their check is precomputed), while context-dependent tokens must be checked against the current stack at runtime. Most tokens fall on the cheap side.
- Keeps a persistent parser stack across steps instead of reparsing the prefix.
- Adaptive token-mask cache: masks for states seen before are reused, with a bounded cache.
- Overlaps grammar work with the GPU forward pass, so mask time hides under model time.
- Supports speculative decoding with `max_rollback_tokens`: when draft tokens are rejected, the parser rolls back at most that many tokens.
- The paper reports up to 100× faster grammar execution than prior engines and near-zero end-to-end overhead.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="XGrammar splits the vocabulary into context-independent tokens that are prechecked and context-dependent tokens checked live against a persistent parser stack. A timeline shows the CPU mask work overlapping the GPU forward pass.">
<defs><marker id="s348d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">XGrammar: split the vocabulary</text>
<rect class="bx" x="20" y="38" width="200" height="32" rx="6"/><text class="s" x="120" y="58" text-anchor="middle">vocabulary, ~128k tokens</text>
<path class="ln" d="M80,70 V88" marker-end="url(#s348d3a)"/>
<path class="ln" d="M160,70 V88" marker-end="url(#s348d3a)"/>
<rect class="bxo" x="20" y="90" width="100" height="64" rx="6"/><text class="s" x="70" y="112" text-anchor="middle">context-</text><text class="s" x="70" y="128" text-anchor="middle">independent</text><text class="s m" x="70" y="146" text-anchor="middle">prechecked</text>
<rect class="bxa" x="128" y="90" width="92" height="64" rx="6"/><text class="s" x="174" y="112" text-anchor="middle">context-</text><text class="s" x="174" y="128" text-anchor="middle">dependent</text><text class="s m" x="174" y="146" text-anchor="middle">checked live</text>
<text class="s" x="250" y="58">parser stack</text>
<rect class="bx" x="250" y="70" width="90" height="26" rx="4"/><text class="s mono" x="295" y="88" text-anchor="middle">{</text>
<rect class="bx" x="250" y="96" width="90" height="26" rx="4"/><text class="s mono" x="295" y="114" text-anchor="middle">[</text>
<rect class="bx" x="250" y="122" width="90" height="26" rx="4"/><text class="s mono" x="295" y="140" text-anchor="middle">"str</text>
<text class="s m" x="250" y="168">persistent across steps:</text>
<text class="s m" x="250" y="184">no reparse of the prefix</text>
<text class="s m" x="250" y="206">rollback for speculative</text>
<text class="s m" x="250" y="222">decoding: max_rollback_tokens</text>
<text class="s" x="20" y="252">one decode step</text>
<rect class="bx" x="20" y="262" width="360" height="24" rx="4"/><text class="s" x="200" y="279" text-anchor="middle">GPU: forward pass, logits</text>
<rect class="bxa" x="60" y="294" width="70" height="20" rx="4"/><text class="s" x="95" y="308" text-anchor="middle">mask</text>
<rect class="bxa" x="180" y="294" width="70" height="20" rx="4"/><text class="s" x="215" y="308" text-anchor="middle">mask</text>
<rect class="bxa" x="300" y="294" width="70" height="20" rx="4"/><text class="s" x="335" y="308" text-anchor="middle">mask</text>
<text class="s m" x="390" y="279">overlap</text>
</svg>
<figcaption>The expensive check is narrowed to the few tokens whose validity depends on the stack, and that work runs while the GPU is busy with the forward pass.</figcaption>
</figure>

### Source 4: Outlines — generation as FSM transitions, indexed by token
**URL:** https://arxiv.org/abs/2307.09702 ; https://github.com/dottxt-ai/outlines-core
**Author:** Brandon T. Willard, Rémi Louf

- Reformulates generation as transitions between states of a finite-state machine and builds an index over the model's vocabulary.
- For a regex or JSON Schema (compiled to a regex), the index maps token ids to the FSM transition they would cause, so a step is a lookup instead of a per-token string walk.
- `outlines-core` (Rust) does the two pieces explicitly: JSON Schema → regex, then an `Index` from a `Vocabulary` and that regex.
- Masks can be precomputed per FSM state. Sampling gets very cheap, at the cost of startup time and memory proportional to states × vocabulary.
- A good fit for regex-shaped output and serving stacks that want a stable precompiled index; CFG support is narrower than the JSON/regex path.
- The v1 library separates model integrations from the core, so the same index serves Transformers, vLLM, and API-backed models where the provider supports it.

### Source 5: llguidance — Earley parser plus regex-derivative lexer
**URL:** https://github.com/guidance-ai/llguidance
**Author:** Guidance AI (Microsoft)

- Two layers: a parser (Earley for CFGs, with fast paths for JSON Schema) and a lexer that decides which tokens are compatible with what the parser expects.
- The lexer uses regex derivatives over a trie of the vocabulary: a token is a whole string and the derivative consumes all of its characters at once.
- Supports JSON Schema, regex, Lark and generic CFGs; it is vLLM's `guidance` backend and powers the Guidance library.
- The README reports about 50 µs per token on a 128k vocabulary on average, a typical JSON-schema mask around 1.5 ms without optimization, and under 50 µs with its "slicer" optimization.
- Written in Rust with Python bindings, with a focus on interactive grammars whose structure can change mid-generation.

### Source 6: llama.cpp GBNF — the grammar format that made this mainstream locally
**URL:** https://github.com/ggerganov/llama.cpp/blob/master/grammars/README.md
**Author:** llama.cpp contributors

- GBNF is BNF plus regex-like sugar: `* + ? {m,n}`, character classes `[a-z]`, alternation, grouping, and references to other rules. `root` is the start rule.
- Terminals are Unicode code points, not bytes.
- Whitespace is significant: a JSON grammar must spell out where spaces and newlines may appear, which is why hand-written GBNF is verbose.
- The server exposes both `grammar` (raw GBNF) and `json_schema` (converted to GBNF). The converter is the weak link.
- Known conversion gaps: `additionalProperties` is treated as false by the converter (stricter than JSON Schema's default true); `uniqueItems`, `contains`, `not`, `if/then/else`, `prefixItems` and nested `$ref` have been reported unsupported or buggy at various times; `pattern` must be anchored.
- Lesson: "supports JSON Schema" means "supports the subset the converter implements". Check your schema, not the feature name.

### Source 7: how serving stacks expose it (vLLM, SGLang)
**URL:** https://docs.vllm.ai/en/latest/features/structured_outputs.html ; https://docs.sglang.ai/advanced_features/structured_outputs.html
**Author:** vLLM and SGLang docs

- vLLM: `structured_outputs` with `json`, `regex`, `choice`, `grammar` or `structural_tag`; backends are `xgrammar` and `guidance` (llguidance). The old `guided_*` fields were removed in v0.12.0.
- SGLang: `json_schema`, `regex` or `ebnf`, one per request; backends are XGrammar (default), Outlines and llguidance.
- Backend choice is a performance and coverage trade-off, not a semantics trade-off: all of them mask tokens during sampling.
- Grammar compilation happens per request and is cached; a large schema can add latency to the first call.
- The stop token is part of the grammar: the engine must allow the end of the request exactly where the grammar accepts.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Sampler order in vLLM: the grammar bitmask comes first, then penalties, temperature, min-p, top-k and top-p, then sampling. Because the mask is first, every later transform only sees legal tokens.">
<defs><marker id="s348d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">sampler order: grammar first</text>
<rect class="bxa" x="110" y="38" width="260" height="30" rx="6"/><text class="s" x="240" y="58" text-anchor="middle">1. grammar bitmask</text>
<text class="s m" x="380" y="58">invalid → −inf</text>
<path class="ln" d="M240,68 V86" marker-end="url(#s348d5a)"/>
<rect class="bx" x="110" y="88" width="260" height="30" rx="6"/><text class="s" x="240" y="108" text-anchor="middle">2. repetition, presence penalties</text>
<path class="ln" d="M240,118 V136" marker-end="url(#s348d5a)"/>
<rect class="bx" x="110" y="138" width="260" height="30" rx="6"/><text class="s" x="240" y="158" text-anchor="middle">3. temperature</text>
<path class="ln" d="M240,168 V186" marker-end="url(#s348d5a)"/>
<rect class="bx" x="110" y="188" width="260" height="30" rx="6"/><text class="s" x="240" y="208" text-anchor="middle">4. min-p</text>
<path class="ln" d="M240,218 V236" marker-end="url(#s348d5a)"/>
<rect class="bx" x="110" y="238" width="260" height="30" rx="6"/><text class="s" x="240" y="258" text-anchor="middle">5. top-k, then top-p</text>
<path class="ln" d="M240,268 V286" marker-end="url(#s348d5a)"/>
<rect class="bxo" x="110" y="288" width="260" height="30" rx="6"/><text class="s" x="240" y="308" text-anchor="middle">6. sample</text>
</svg>
<figcaption>Masking first means penalties, temperature and top-p operate on the legal distribution only; a token removed by the grammar can never come back through top-p.</figcaption>
</figure>

### Source 8: the API layer — JSON mode, Structured Outputs, tool use
**URL:** https://openai.com/index/introducing-structured-outputs-in-the-api/ ; https://platform.openai.com/docs/guides/structured-outputs ; https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview ; https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use
**Author:** OpenAI, Anthropic

- JSON mode only guarantees valid JSON, not a particular schema. OpenAI's own announcement says it improves reliability but does not guarantee conformance to a schema.
- Structured Outputs (Aug 6, 2024) with `strict: true` guarantees the output matches the supplied JSON Schema through constrained decoding. The first request with a new schema pays a compile cost; later requests reuse the cached grammar.
- The supported JSON Schema is a subset, and strict mode expects the schema to be closed (`additionalProperties: false`) with every property listed in `required`.
- The guarantee is on completed, non-refusal output: a refusal is a separate field, and `max_tokens` truncation can still cut the JSON. The docs tell you to handle refusals, incomplete responses, and to validate business rules yourself.
- Anthropic tools carry an `input_schema`; the model returns `tool_use` blocks with an `input` object, the app runs the tool, and the result goes back as `tool_result`.
- `strict: true` on an Anthropic tool enforces JSON Schema compliance for the tool input through the same grammar pipeline; compiled schemas are cached for up to 24 hours.
- Tool calling is structured output plus a protocol: `tool_choice`, parallel calls, and (since 2024–25) MCP as the standard way to connect tool servers.

### Source 9: the schema layer — JSON Schema, Pydantic, Instructor
**URL:** https://json-schema.org/understanding-json-schema/reference/object ; https://docs.pydantic.dev/latest/concepts/json_schema/ ; https://python.useinstructor.com/
**Author:** JSON Schema Org, Pydantic, Instructor

- JSON Schema semantics are easy to get wrong: `additionalProperties` defaults to true; `required` is a list of names; a property can be required yet nullable; `null` is a value, absence is not `null`.
- `allOf` combined with `additionalProperties: false` in each branch can reject properties the other branch adds; strict-mode converters often rewrite or refuse such schemas.
- Pydantic generates Draft 2020-12 JSON Schema. Nested models become `$defs`/`$ref`, which some grammar backends handle poorly.
- `Optional[X]` means "may be null" to the schema; whether the key may be absent also depends on the default (`Field(default=...)`).
- Instructor wraps a client with a Pydantic `response_model`: it injects the schema, parses the reply, validates it, and on failure retries with the validation error appended to the prompt.
- The library picks the strongest mechanism the provider offers (tool calling, JSON mode, or plain JSON in markdown) and falls back to retries where the provider has no grammar guarantee.
- Practical rule: the Pydantic model is the contract, the provider mechanism is the enforcement, and validation is still yours.

### Source 10: what the measurements say
**URL:** https://arxiv.org/abs/2501.10868 ; https://arxiv.org/abs/2408.02442
**Author:** Saibo Geng et al. (JSONSchemaBench); Zhi Rui Tam et al. (Let Me Speak Freely?)

- JSONSchemaBench collects about 10k real-world JSON Schemas and evaluates structured-output frameworks (Guidance, Outlines, llama.cpp, XGrammar, OpenAI, Gemini) on efficiency (mask time), coverage (is the schema supported), and quality (does the output match and serve the task).
- Coverage is the sore spot: many real schemas use features a given backend does not implement, and failures are often silent at the API level rather than a clean error.
- Efficiency varies by orders of magnitude between engines and between schemas; a schema that is cheap for one engine can be expensive for another.
- "Let Me Speak Freely?" finds that forcing a format (JSON, XML) lowers reasoning accuracy, and that the tighter the restriction, the bigger the drop.
- Practical reading: use strict structured output where the schema matters, keep the constrained span small (answer field only, reasoning free), and evaluate the task with and without the constraint.

### Source 11: the frontier (2026)
**URL:** https://arxiv.org/abs/2601.04426 ; https://arxiv.org/abs/2611.28349
**Author:** XGrammar team; Grammar-as-a-Drafter authors

- XGrammar-2 adds TagDispatch for switching grammars mid-stream (reasoning text, then a tool call, then more reasoning), a cross-grammar mask cache, an Earley-based adaptive token-mask cache, and JIT compilation. It reports more than 6× faster grammar compilation than the previous engine.
- Dynamic structure is now the normal case: one response alternates free-form reasoning with schema-constrained tool arguments.
- Grammar-as-a-Drafter turns grammar-forced tokens into speculative draft tokens, so constrained spans can decode more than one token per forward pass.
- It also flags non-canonical tokenization drift: the same JSON string has many tokenizations, and grammar-masked greedy decoding can pick a different one than the canonical text, which matters for exact-match checks and caching.
- Direction of travel: compile once, cache across requests, overlap with the GPU, and make the grammar aware of speculative decoding and of tool-call boundaries.

## Synthesis

- The ladder is about where the guarantee lives. Prompting puts it in the model's judgement; JSON mode puts it in a shallow syntax check; schema mode puts it in a grammar; constrained decoding puts it in the sampler. Each rung trades retries for compile time.
- Tokenization, not grammar theory, is the hard part. Every engine is some answer to "which token ids are a valid prefix of this character-level language".
- Syntax is not semantics. A schema-valid object can still have the wrong values, and a refusal or a truncated completion can still escape the guarantee. App-side validation does not go away.
- The schema language is a leaky interface: JSON Schema defaults (`additionalProperties: true`) and provider subsets mean the same Pydantic model can be enforced differently by different backends.
- Constraints can cost reasoning. Measure the task with and without them, and constrain only the span that must be machine-readable.
- Tool calling is the same machinery plus a protocol: schema for arguments, a call/result message pair, and now MCP for the transport.
