# 349 — Managing the context window

**Part:** 09 Large Language Models > Building With LLMs — Prompting, Structured Output, Context & RAG > Managing the context window
**Status:** done
**Started:** 2026-12-20
**Method:** Primary sources → notes → report

## The window is a budget, not a bucket

The context window is every token the model can see when it generates: the system prompt, the tool definitions, every message including tool results, images and documents, and the reply itself, including any thinking tokens (Anthropic: https://platform.claude.com/docs/en/build-with-claude/context-windows). It is working memory, not knowledge. The weights hold what the model learned; the window holds what it is thinking about right now.

That memory is finite and expensive. Self-attention compares every token with every other token, so compute grows quadratically with length, and the KV cache grows linearly: one 13B-model sequence can hold up to 1.7 GB of KV cache, and naive serving wastes 60–80% of the memory it allocates (vLLM/PagedAttention: https://blog.vllm.ai/2023/06/20/vllm.html). PagedAttention cut waste below 4% and raised throughput, but a longer prompt is still more memory, more time and more money. A bigger window buys capacity, not free quality.

## More context is not better context

Long-context benchmarks kept saying "yes" while real use said "not really". The evidence:

- **Lost in the Middle** (Liu et al., TACL 2024, arXiv 2307.03172): on multi-document QA and key-value retrieval, accuracy is highest when the relevant document is first or last and significantly lower when it sits in the middle. This U-shape holds even for models explicitly built for long inputs. Long context is not the same as robust use of context.
- **RULER** (Hsieh et al., COLM 2024, arXiv 2404.06654): needle-in-a-haystack only tests superficial retrieval. With 13 tasks over 17 long-context models, almost all degrade sharply as length grows; only half keep satisfactory scores at 32K, though every model claims at least 32K.
- **NoLiMa** (Modarressi et al., ICML 2025, arXiv 2502.05167): when the needle shares almost no words with the question, at 32K eleven of thirteen models fall below 50% of their short-context score; GPT-4o drops from 99.3% to 69.7%.
- **Same Task, More Tokens** (Levy et al., ACL 2024, arXiv 2402.14848): padding the same QA sample to longer lengths degrades reasoning well before the advertised maximum.
- **Context Rot** (Chroma technical report, July 2025): across 18 models, performance degrades non-uniformly as input grows, even on simple tasks; lower needle-question similarity degrades faster, and on LongMemEval a full ~113k-token prompt scores far below a focused ~300-token prompt.

Drew Breunig groups the practical failure modes into four (https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html):

- **Poisoning**: a hallucination enters the context and gets referenced again and again.
- **Distraction**: a long history makes the model repeat past actions; Databricks measured correctness falling around 32k tokens for Llama 3.1 405B.
- **Confusion**: superfluous content or tools influence the answer; on BFCL every model got worse with more tools in context.
- **Clash**: parts of the context disagree; sharded prompts averaged 39% lower accuracy, and o3 fell from 98.1 to 64.1.

Anthropic's framing (https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): an LLM has a finite "attention budget". The transformer forms n² pairwise relationships, and training data skews short, so recall accuracy falls as tokens grow. The goal is the smallest set of high-signal tokens that maximizes the outcome.

## Token budgeting: measure before you cut

A budget needs a unit and a measurement.

- **Token ≠ word.** For English, a token ranges from one character to one word; spaces group with the start of the next word. Non-English text costs more tokens (the tiktoken cookbook shows one short Japanese string as 14 tokens in `r50k_base` vs 8 in `o200k_base`).
- **Chat framing has overhead.** Count roughly 3 tokens per message, +1 per name, +3 for the priming reply (OpenAI cookbook: https://cookbook.openai.com/examples/how_to_count_tokens_with_tiktoken).
- **Tool schemas count.** Tool definitions are part of the window like any other text (Anthropic docs).
- **Tokenizers differ.** `o200k_base`, `cl100k_base`, `p50k_base`, `r50k_base` all split text differently, and every model family has its own tokenizer, so a count from another model is an estimate. Use the provider's counter (Anthropic has a token counting API) or the model's own tokenizer.
- **Output lives in the same window on many APIs.** The window caps input + output + reasoning tokens, while an output limit is a separate, smaller cap: gpt-4o had a 16k output limit inside a 128k window (OpenAI: https://platform.openai.com/docs/guides/conversation-state). Anthropic: if the input alone is too long, older models return 400 `invalid_request_error` ("prompt is too long"); newer models accept input + `max_tokens` beyond the window and stop with `model_context_window_exceeded`.

So the arithmetic is:

```text
input_budget = window − max_output_tokens − safety_margin
system + tools + retrieved + history + current_turn ≤ input_budget
```

A worked plan for a 200,000-token window with a 16,000-token output reserve and a 5,000-token margin: 179,000 tokens of input budget. System 2,000 + tools 6,000 leaves 171,000. Cap history at 70,000 and the current turn at 21,000, and 80,000 remains for retrieved documents. That is the split in Figure 1.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="A 200,000-token window split into six slots: system and tools 8,000; retrieved documents 80,000; conversation history 70,000; current turn 21,000; output reserve 16,000; safety margin 5,000. The six sum to 200,000.">
<text class="h" x="20" y="22">A 200k window, planned</text>
<text class="s m" x="150" y="44">tokens</text>
<text class="s" x="20" y="71">system + tools</text>
<rect class="bx" x="150" y="56" width="31" height="20"/>
<text class="s mono" x="189" y="71">8,000</text>
<text class="s" x="20" y="103">retrieved docs</text>
<rect class="bxa" x="150" y="88" width="310" height="20"/>
<text class="s mono" x="452" y="103" text-anchor="end">80,000</text>
<text class="s" x="20" y="135">history</text>
<rect class="bx" x="150" y="120" width="271" height="20"/>
<text class="s mono" x="429" y="135">70,000</text>
<text class="s" x="20" y="167">current turn</text>
<rect class="bx" x="150" y="152" width="81" height="20"/>
<text class="s mono" x="239" y="167">21,000</text>
<text class="s" x="20" y="199">output reserve</text>
<rect class="bxo" x="150" y="184" width="62" height="20"/>
<text class="s mono" x="220" y="199">16,000</text>
<text class="s" x="20" y="231">safety margin</text>
<rect class="bxw" x="150" y="216" width="19" height="20"/>
<text class="s mono" x="177" y="231">5,000</text>
<text class="s ok" x="20" y="254">total 200,000</text>
</svg>
<figcaption>Fixed costs (system, tools, output, margin) come off the top; what is left is split by priority between history and retrieved evidence.</figcaption>
</figure>

At runtime, measure with the API's `usage` field and log tokens per slot. Anthropic's context-awareness feature goes further for Sonnet 4.5 and Haiku 4.5: the API injects a `<budget:token_budget>` tag and, after tool calls, a warning like `Token usage: 35000/200000; 165000 remaining`.

## Manual budget planning

Manual planning means deciding caps per slot once, enforcing them in code, and watching the numbers.

Principles:

- **Reserve fixed costs first.** System + tools + output + margin. Tool schemas are often surprisingly large, so keep them lean and stable.
- **Give dynamic slots a priority order.** Current turn > retrieved evidence > recent history > old history. When the budget is tight, the low-priority slot shrinks first.
- **Enforce at the boundary where content enters.** Truncate tool results, drop old turns, summarize a history block, cap retrieved chunks at top-k × chunk size. A cap checked after assembly is too late.
- **Log per-slot counts.** Regressions show up as numbers, not vibes.
- **Lay out for prompt caching.** Static prefix first: tools, then system, then append-only messages. OpenAI discounts cached input up to 95%, with a 1,024-token minimum cacheable prefix on GPT-5.6+, and warns that "summarization, compaction, or context truncation can change the prefix and reset cache reuse" (https://platform.openai.com/docs/guides/prompt-caching). Anthropic's prefix order is tools → system → messages; cache reads cost 0.1x, writes 1.25x (5-minute TTL) or 2x (1-hour), the minimum cacheable prompt is 512–4,096 tokens depending on model, and cache read/write tokens still count against the window and rate limits (https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

A policy table is the simplest artifact to keep in a repo:

| Slot | Cap | When over |
|---|---|---|
| system + tools | fixed, small | rewrite instructions, defer unused tools |
| retrieved docs | top-k × max chunk | lower k, smaller chunks, dedupe, rerank |
| recent history | last N turns verbatim | drop tool payloads first |
| old history | summary | re-summarize at a threshold |
| current turn | hard cap | reject, or stream the file instead |
| output | `max_tokens` | keep it separate from the window |

## Chunking for the context budget

Chunking decides what unit can enter the window at all. You rarely paste a 300-page PDF; you split it, embed the pieces, and retrieve a few.

- **Fixed-size.** Simplest, but cuts mid-thought.
- **Recursive character splitting.** Try paragraph, then sentence, then word boundaries. Chroma's evaluation (5 corpora, 472 queries, 328k tokens: https://research.trychroma.com/evaluating-chunking) found recursive 200-token chunks with no overlap a strong all-round default (recall 88.1, precision 7.0, IoU 6.9); recursive 400/0 had the best recall among the plain splitters (89.5); 800/400 token chunks, the style of the OpenAI Assistants default, had the worst precision and IoU. Chunking choice moved recall by up to 9%.
- **Overlap.** Helps recall when the embedding model is weak, but duplicates tokens, lowers precision and IoU, and inflates the context you pay for.
- **Structure-aware.** Split on Markdown headings, HTML sections, code functions. The document's own boundaries beat character counts (Pinecone: https://www.pinecone.io/learn/chunking-strategies/).
- **Contextual retrieval.** Prepend 50–100 tokens of chunk-specific context written by an LLM before embedding and BM25 indexing. Retrieval failure dropped 35% with contextual embeddings, 49% with BM25 added, and 67% with reranking (5.7% → 1.9%). Prompt caching makes it cheap, about $1.02 per million document tokens (Anthropic, Sep 2024: https://www.anthropic.com/news/contextual-retrieval).
- **Late chunking.** Embed the whole long document first, then mean-pool per chunk, so each chunk vector keeps document context (Günther et al., Jina, arXiv 2409.04701).
- **Granularity.** Proposition-level units (self-contained facts) retrieve better than passages (Chen et al., Dense X Retrieval, arXiv 2312.06648).
- **Small-to-big.** Retrieve small chunks, then expand to neighbors or the parent section before generation.

At read time the budget still applies: top-k × chunk tokens must fit the retrieved slot, so rerank before stuffing.

## Semantic chunking

The idea: split where meaning shifts. Embed sentences, compare adjacent embeddings, and cut at distance spikes (a percentile threshold) or between clusters; LLM-based variants ask a model where to split.

The evidence is mixed:

- Chroma's eval: ClusterSemanticChunker at 200 tokens had the best precision (8.0) and IoU (8.0); LLMSemanticChunker had the best recall (91.9). Real gains, but for far more compute than a recursive splitter.
- "Is Semantic Chunking Worth the Computational Cost?" (Qu, Tu & Bao, arXiv 2410.13070): across document retrieval, evidence retrieval and RAG answer generation, semantic chunking showed no consistent gain over fixed-size chunking, and the cost is not justified.

The practical rule: start with recursive fixed-size, build a small eval set from real queries, and pay for semantic chunking only if it wins there.

## Summarization for compression

When history or documents exceed the budget, compression trades fidelity for space.

**Cheap and lossless first:** drop duplicate boilerplate, drop old tool results, keep only files still referenced, truncate logs from the middle rather than the end.

**Then abstractive:**

- **Rolling summary.** Keep a summary of everything older than the verbatim window and update it as turns age out. Recursive summarization (Wang et al., arXiv 2308.15022) does exactly this: new memory = LLM(previous memory + next dialogue), and it improves long-conversation consistency.
- **Compaction.** The provider summarizes older turns and continues from the summary. Anthropic's server-side compaction replaces older turns with a summary and can keep recent turns word for word; context editing clears old tool results or thinking blocks by rule (https://platform.claude.com/docs/en/build-with-claude/compaction). OpenAI exposes `context_management` with a `compact_threshold`, or a standalone `/responses/compact` endpoint (https://developers.openai.com/api/docs/guides/compaction). Both change the prefix, so cache reuse resets afterwards.
- **Numbers.** Anthropic's internal agentic-search eval improved 29% with context editing alone and 39% with context editing plus the memory tool; on a 100-turn web-search eval, context editing let agents finish with 84% fewer tokens (https://www.anthropic.com/news/context-management).
- **Learned compression.** Gist tokens compress prompts up to 26x with 40% fewer FLOPs (Mu et al., NeurIPS 2023, arXiv 2304.08467); ICAE compresses context 4x into memory slots with about 1% extra parameters (Ge et al., ICLR 2024, arXiv 2307.06945); LLMLingua reaches up to 20x with little loss (Jiang et al., EMNLP 2023, arXiv 2310.05736), and LLMLingua-2 does 2–5x at 3–6x the speed of prior compressors, for 1.6–2.9x end-to-end speedup (Pan et al., ACL Findings 2024, arXiv 2403.12968).
- **Hierarchical summaries.** RAPTOR clusters and summarizes chunks into a tree so retrieval can pull a summary or a leaf (Sarthi et al., arXiv 2401.18059; +20% absolute on QuALITY with GPT-4).
- **Memory outside the window.** MemGPT treats the LLM like an OS, paging memory between the main context and external storage (Packer et al., arXiv 2310.08560). Mem0 extracts and consolidates durable memories, reporting over 90% token savings and 91% lower p95 latency than full context, with a 26% relative gain over OpenAI's memory on LOCOMO (Chhikara et al., arXiv 2504.19413).

**Risks.** Summaries lose exact identifiers, numbers and constraints, and errors compound when a summary is summarized. Keep recent turns verbatim, keep a structured notes file for hard facts, and re-derive details by retrieval instead of trusting a summary.

## Lost in the middle

Position matters. Liu et al. placed the relevant document at every position in multi-document QA and synthetic key-value retrieval; accuracy was highest at the start and end and lowest in the middle, a U-shape, even for models explicitly trained for long inputs (arXiv 2307.03172). Follow-up work (Hsieh et al., ACL Findings 2024, arXiv 2406.16008) linked this to a U-shaped positional attention bias and showed attention can be calibrated by relevance, improving RAG by up to 15 percentage points.

Practical consequences:

- Put instructions and the question after the long context, or at both ends.
- Put the best-ranked evidence first, or first and last; never bury the one relevant chunk in the middle of forty distractors.
- Repeat critical constraints near the end.
- Rerank and cut: fewer, better chunks beat more, mediocre ones.
- Do not trust a big window as a recall guarantee. Measure with NIAH variants (RULER, NoLiMa) and real queries.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A U-shaped accuracy curve over the position of the relevant document in a long prompt. Accuracy is high when the document is first or last and lowest in the middle.">
<text class="h" x="20" y="22">Accuracy by position of the one relevant doc</text>
<path class="ln" d="M70,230 H440"/>
<path class="ln" d="M70,230 V50"/>
<text class="s m" x="64" y="58" text-anchor="end">high</text>
<text class="s m" x="64" y="226" text-anchor="end">low</text>
<text class="s m" x="70" y="252" text-anchor="middle">1st</text>
<text class="s m" x="152" y="252" text-anchor="middle">3rd</text>
<text class="s m" x="234" y="252" text-anchor="middle">5th</text>
<text class="s m" x="317" y="252" text-anchor="middle">7th</text>
<text class="s m" x="440" y="252" text-anchor="middle">last</text>
<text class="s m" x="255" y="268" text-anchor="middle">position of the relevant document</text>
<path class="la" d="M78,78 C130,150 170,188 255,190 C340,192 380,150 432,82"/>
<circle class="fa" cx="78" cy="78" r="4"/>
<circle class="fa" cx="255" cy="190" r="4"/>
<circle class="fa" cx="432" cy="82" r="4"/>
<text class="s ok" x="90" y="66">best</text>
<text class="s wa" x="255" y="210" text-anchor="middle">worst</text>
<text class="s ok" x="404" y="70">best</text>
</svg>
<figcaption>The same evidence scores very differently depending on where it sits: edges are read, the middle is skimmed.</figcaption>
</figure>

## Multi-turn conversation management

Chat APIs are stateless: every request carries the conversation you want the model to see (OpenAI: https://platform.openai.com/docs/guides/conversation-state). You resend the history, use `previous_response_id`, or use the Conversations API; even then, all previous input tokens are billed.

Each turn the job is: keep what matters, drop what does not, and stay cache-friendly.

Common policies:

- **Truncate.** Keep the system prompt and the last k turns or N tokens. Cheap, but forgets old facts.
- **Delete.** Remove old tool results or whole turns by rule.
- **Summarize.** Compress old turns into a running summary.
- **Extract.** Pull facts into a memory store and retrieve them later (Mem0, MemGPT).
- **Retrieve.** Index the conversation and RAG over it when a fact is needed.

Frameworks encode the same patterns. LangChain short-term memory offers trim, delete and summarize processors (a summarization middleware with a token trigger, e.g. 4,000 tokens, keeping 20 messages), and warns that trimming can break provider constraints such as "history must start with a user message" or "an assistant tool call must be followed by a tool result" (https://docs.langchain.com/oss/python/langchain/short-term-memory). LlamaIndex Memory defaults to a 30,000-token limit, a 70% chat-history ratio and a 3,000-token flush size, plus long-term blocks (static, fact extraction, vector memory) whose priority decides what is cut first (https://developers.llamaindex.ai/python/framework/module_guides/deploying/agents/memory/).

A cache-friendly layout: `[tools][system][summary of old turns][verbatim recent turns][new turn]`, append-only between compactions. Every compaction is a cache miss, so compact rarely and at a threshold.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Before: ten turns fill the window. After compaction: system prompt, a summary of turns one to six, turns seven to ten verbatim, and the new turn eleven. The summary replaces the six old turns.">
<defs><marker id="r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Before: 10 turns + the new one</text>
<rect class="bx" x="20" y="28" width="30" height="22"/>
<text class="s m" x="24" y="42">T1</text>
<rect class="bx" x="54" y="28" width="30" height="22"/>
<text class="s m" x="58" y="42">T2</text>
<rect class="bx" x="88" y="28" width="30" height="22"/>
<text class="s m" x="92" y="42">T3</text>
<rect class="bx" x="122" y="28" width="30" height="22"/>
<text class="s m" x="126" y="42">T4</text>
<rect class="bx" x="156" y="28" width="30" height="22"/>
<text class="s m" x="160" y="42">T5</text>
<rect class="bx" x="190" y="28" width="30" height="22"/>
<text class="s m" x="194" y="42">T6</text>
<rect class="bx" x="224" y="28" width="30" height="22"/>
<text class="s m" x="228" y="42">T7</text>
<rect class="bx" x="258" y="28" width="30" height="22"/>
<text class="s m" x="262" y="42">T8</text>
<rect class="bx" x="292" y="28" width="30" height="22"/>
<text class="s m" x="296" y="42">T9</text>
<rect class="bx" x="326" y="28" width="30" height="22"/>
<text class="s m" x="330" y="42">T10</text>
<rect class="bxa" x="360" y="28" width="98" height="22"/>
<text class="s" x="409" y="42" text-anchor="middle">new turn</text>
<path class="la dash" d="M20,62 H216"/>
<path class="la dash" d="M224,62 H458"/>
<text class="s wa" x="118" y="76" text-anchor="middle">summarize</text>
<text class="s ok" x="341" y="76" text-anchor="middle">keep verbatim</text>
<path class="ln" d="M245,92 V120" marker-end="url(#r4a)"/>
<text class="s m" x="255" y="112">compact at a threshold</text>
<text class="h" x="20" y="144">After: summary + recent turns</text>
<rect class="bxa" x="20" y="156" width="70" height="26"/>
<text class="s" x="55" y="173" text-anchor="middle">system</text>
<rect class="bxw" x="98" y="156" width="120" height="26"/>
<text class="s" x="158" y="173" text-anchor="middle">summary T1-T6</text>
<rect class="bx" x="226" y="156" width="40" height="26"/>
<text class="s m" x="246" y="173" text-anchor="middle">T7</text>
<rect class="bx" x="272" y="156" width="40" height="26"/>
<text class="s m" x="292" y="173" text-anchor="middle">T8</text>
<rect class="bx" x="318" y="156" width="40" height="26"/>
<text class="s m" x="338" y="173" text-anchor="middle">T9</text>
<rect class="bx" x="364" y="156" width="40" height="26"/>
<text class="s m" x="384" y="173" text-anchor="middle">T10</text>
<rect class="bxo" x="410" y="156" width="50" height="26"/>
<text class="s" x="435" y="173" text-anchor="middle">new</text>
<text class="s m" x="20" y="208">Old turns become one block; the recent ones stay exact.</text>
<text class="s m" x="20" y="226">Every compaction resets the prompt cache prefix.</text>
</svg>
<figcaption>Conversation management is a moving boundary: everything left of it is compressed, everything right of it is exact.</figcaption>
</figure>

## Sliding window conversations

The simplest policy: keep the last N tokens or turns, drop the rest, always keep the system prompt. It is O(1) work per turn with bounded cost, but it forgets anything older than the window.

Variants:

- **Sliding window + summary.** Dropped turns feed a summary that stays pinned. This is the common production shape.
- **Pin important turns.** Never drop the first user message, tool results still referenced, or a notes block.
- **Attention-level windows.** Mistral 7B uses sliding-window attention to bound inference cost at long lengths (Jiang et al., arXiv 2310.06825), and Longformer mixes local windows with global attention on task-relevant tokens (Beltagy et al., arXiv 2004.05150).
- **Attention sinks.** When a window-based model processes far more text than its cache, keeping the KV state of the first few tokens ("attention sinks") recovers quality; StreamingLLM handles 4M+ tokens without fine-tuning, with up to 22.2x speedup over sliding-window recomputation (Xiao et al., ICLR 2024, arXiv 2309.17453).

Sliding window at the API level and sliding window inside the model are different mechanisms with the same name. Both appear here, and both trade old context for bounded cost.

## Putting it together

A checklist:

1. **Measure.** Count tokens per slot with the real tokenizer; log `usage`.
2. **Reserve.** Max output + margin, then split the rest by priority.
3. **Retrieve narrow.** Good chunks, rerank, small k, expand only when needed.
4. **Compress late.** Trim lossless first, summarize second, extract to memory third.
5. **Place well.** Instructions and best evidence at the ends; avoid the middle.
6. **Stay cache-friendly.** Static prefix, append-only history, rare compaction.
7. **Verify.** NIAH-style probes and real evals at the lengths you actually use.

RAG versus long context is a budget decision, not a religion: long-context LLMs can beat RAG when cost is ignored, while RAG is far cheaper per query, and a hybrid router gets most of the quality at a fraction of the cost (Li et al., arXiv 2407.16833).

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="A ladder of compression options from cheap and exact at the top to lossy and external at the bottom: trim duplicates, drop old tool results, extractive compression, abstractive summary, external memory.">
<defs><marker id="r5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Compression ladder</text>
<path class="ln" d="M30,48 V268" marker-end="url(#r5a)"/>
<text class="s m" x="20" y="284">more compression, less fidelity</text>
<rect class="bxo" x="50" y="40" width="410" height="38"/>
<text class="s" x="62" y="57">trim duplicates and boilerplate</text>
<text class="s m" x="62" y="71">cheap, exact</text>
<rect class="bxo" x="50" y="86" width="410" height="38"/>
<text class="s" x="62" y="103">drop old tool results</text>
<text class="s m" x="62" y="117">cheap, exact; keep what is still referenced</text>
<rect class="bx" x="50" y="132" width="410" height="38"/>
<text class="s" x="62" y="149">extractive compression (LLMLingua)</text>
<text class="s m" x="62" y="163">2-20x; keeps words, drops the rest</text>
<rect class="bxw" x="50" y="178" width="410" height="38"/>
<text class="s" x="62" y="195">abstractive summary or compaction</text>
<text class="s m" x="62" y="209">rewrites meaning; loses exact details</text>
<rect class="bxw" x="50" y="224" width="410" height="38"/>
<text class="s" x="62" y="241">external memory (MemGPT, Mem0)</text>
<text class="s m" x="62" y="255">moves state out; retrieve on demand</text>
</svg>
<figcaption>Try the top rungs first: they are cheap and lose nothing. Each step down buys space with fidelity.</figcaption>
</figure>

## Sources

- Liu et al., "Lost in the Middle: How Language Models Use Long Contexts", TACL 2024. https://arxiv.org/abs/2307.03172
- Hsieh et al., "RULER: What's the Real Context Size of Your Long-Context Language Models?", COLM 2024. https://arxiv.org/abs/2404.06654
- Modarressi et al., "NoLiMa: Long-Context Evaluation Beyond Literal Matching", ICML 2025. https://arxiv.org/abs/2502.05167
- Levy et al., "Same Task, More Tokens", ACL 2024. https://arxiv.org/abs/2402.14848
- Hsieh et al., "Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization", ACL Findings 2024. https://arxiv.org/abs/2406.16008
- Chroma, "Context Rot: How Increasing Input Tokens Impacts LLM Performance", 2025. https://research.trychroma.com/context-rot
- Breunig, "How Long Contexts Fail" and "How to Fix Your Context", 2025. https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html
- Anthropic, "Effective context engineering for AI agents", 2025. https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Anthropic, "Context windows". https://platform.claude.com/docs/en/build-with-claude/context-windows
- Anthropic, "Compaction". https://platform.claude.com/docs/en/build-with-claude/compaction
- Anthropic, "Prompt caching". https://platform.claude.com/docs/en/build-with-claude/prompt-caching
- Anthropic, "Managing context on the Claude Developer Platform", 2025. https://www.anthropic.com/news/context-management
- Anthropic, "Introducing Contextual Retrieval", 2024. https://www.anthropic.com/news/contextual-retrieval
- OpenAI, "Conversation state". https://platform.openai.com/docs/guides/conversation-state
- OpenAI, "Prompt caching". https://platform.openai.com/docs/guides/prompt-caching
- OpenAI, "Compaction". https://developers.openai.com/api/docs/guides/compaction
- OpenAI cookbook, "How to count tokens with tiktoken". https://cookbook.openai.com/examples/how_to_count_tokens_with_tiktoken
- Kwon et al., "vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention", 2023. https://blog.vllm.ai/2023/06/20/vllm.html
- Xiao et al., "Efficient Streaming Language Models with Attention Sinks", ICLR 2024. https://arxiv.org/abs/2309.17453
- Beltagy et al., "Longformer: The Long-Document Transformer", 2020. https://arxiv.org/abs/2004.05150
- Jiang et al., "Mistral 7B", 2023. https://arxiv.org/abs/2310.06825
- Smith & Troynikov, "Evaluating Chunking Strategies for Retrieval", Chroma, 2024. https://research.trychroma.com/evaluating-chunking
- Qu, Tu & Bao, "Is Semantic Chunking Worth the Computational Cost?", 2024. https://arxiv.org/abs/2410.13070
- Günther et al., "Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models", Jina AI, 2024. https://arxiv.org/abs/2409.04701
- Chen et al., "Dense X Retrieval: What Retrieval Granularity Should We Use?", 2023. https://arxiv.org/abs/2312.06648
- Pinecone, "Chunking Strategies for LLM Applications". https://www.pinecone.io/learn/chunking-strategies/
- Jiang et al., "LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models", EMNLP 2023. https://arxiv.org/abs/2310.05736
- Pan et al., "LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression", ACL Findings 2024. https://arxiv.org/abs/2403.12968
- Sarthi et al., "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval", 2024. https://arxiv.org/abs/2401.18059
- Packer et al., "MemGPT: Towards LLMs as Operating Systems", 2023. https://arxiv.org/abs/2310.08560
- Chhikara et al., "Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory", 2025. https://arxiv.org/abs/2504.19413
- Wang et al., "Recursively Summarizing Enables Long-Term Dialogue Memory in Large Language Models", Neurocomputing. https://arxiv.org/abs/2308.15022
- Ge et al., "In-context Autoencoder for Context Compression in a Large Language Model", ICLR 2024. https://arxiv.org/abs/2307.06945
- Mu et al., "Learning to Compress Prompts with Gist Tokens", NeurIPS 2023. https://arxiv.org/abs/2304.08467
- Li et al., "Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach", 2024. https://arxiv.org/abs/2407.16833
- LangChain, "Short-term memory". https://docs.langchain.com/oss/python/langchain/short-term-memory
- LlamaIndex, "Memory". https://developers.llamaindex.ai/python/framework/module_guides/deploying/agents/memory/
