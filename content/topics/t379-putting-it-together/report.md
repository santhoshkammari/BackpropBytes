# 379 — Putting it together

**Part:** 10 Agents › Memory & Context
**Status:** done
**Prereq:** ↪ *13 Retrieval & Generative › vector search and RAG* — this page is the memory half; the RAG long read is the read half.
**One line:** A practical memory stack is a hierarchy of stores plus the policies that move data between them, not a single vector database.

## What we are looking at

The earlier topics split the problem: what is state and what is memory, what lives in context, what persists, and how memory operations fail. This capstone assembles the pieces into the thing you actually ship: a small set of stores, a read path, a write path, a budget, and an evaluation loop.

The central idea comes from operating systems, not databases. MemGPT frames the context window as **main memory** (RAM) and everything outside it as **external context** (disk), with the agent issuing function calls to page information in and out. Its prompt is split into three parts: read-only **system instructions**, a writable **working context** block, and a **FIFO queue** of recent events. External context is split into **recall storage** (the full history of events) and **archival storage** (a read-write datastore for facts, preferences and documents) that can be searched by time, text or embedding. The agent edits its own memory; the system only provides the functions and the token warnings. That is still the cleanest mental model for a production stack.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Four kinds of memory. Working memory is the prompt: system, tools, this turn and retrieved notes. Semantic memory holds facts and user profile. Episodic memory holds experiences and lessons. Procedural memory holds rules and tools. All four compete for one context window.">
<text class="h" x="20" y="22">Four kinds of memory, four jobs</text>
<rect class="bxa" x="20" y="40" width="440" height="64" rx="6"/>
<text class="h" x="32" y="64">Working memory</text>
<text class="s" x="32" y="82">the prompt: system, tools, this turn, retrieved notes</text>
<text class="s m" x="32" y="98">ephemeral — rebuilt every call</text>
<rect class="bx" x="20" y="130" width="140" height="96" rx="6"/>
<text class="h" x="32" y="154">Semantic</text>
<text class="s" x="32" y="174">facts</text>
<text class="s" x="32" y="190">user profile</text>
<text class="s m" x="32" y="208">store, blocks</text>
<rect class="bx" x="170" y="130" width="140" height="96" rx="6"/>
<text class="h" x="182" y="154">Episodic</text>
<text class="s" x="182" y="174">experiences</text>
<text class="s" x="182" y="190">lessons</text>
<text class="s m" x="182" y="208">event log</text>
<rect class="bx" x="320" y="130" width="140" height="96" rx="6"/>
<text class="h" x="332" y="154">Procedural</text>
<text class="s" x="332" y="174">how to act</text>
<text class="s" x="332" y="190">rules, tools</text>
<text class="s m" x="332" y="208">system prompt</text>
<text class="s" x="20" y="252">All four compete for one context window.</text>
<text class="s m" x="20" y="270">The stack decides what enters and what leaves.</text>
</svg>
<figcaption>The four memory types are not four databases: they are four jobs, and they all compete for the same prompt space.</figcaption>
</figure>

## The layers of a practical stack

Every production memory system I read lands on roughly the same six tiers. The names differ; the lifetimes do not.

| Tier | What lives there | Typical implementation | Lifetime | Who writes |
|---|---|---|---|---|
| L0 working context | system prompt, tool schemas, task, recent turns, retrieved notes, scratchpad | the prompt itself | one call | the packer |
| L1 session / thread | full message list, running summary, scratchpad | LangGraph checkpointer, OpenAI Agents SDK session, SQLite/Postgres | one conversation | the runner |
| L2 profile / core blocks | stable user facts, preferences, rules, persona | memory blocks (Letta), JSON profile document (LangGraph) | weeks to forever | agent tools or app logic |
| L3 semantic index | documents, extracted facts, past summaries | vector DB + BM25 + metadata filters | until deleted | consolidation job |
| L4 episodic log | events, outcomes, reflections, lessons | append-only table or log | forever, searchable | the agent |
| L5 archive | raw transcripts, files, tool outputs | object store, file system | forever, on demand | the runtime |

Two things are easy to miss. First, **L0 is not a memory store**; it is the output of all the others, and it is the only thing the model ever sees. Second, **L2 is not a vector search problem**. A profile is a small, well-scoped document that is pinned, not retrieved. LangGraph's docs make exactly this distinction: semantic memory can be a continuously updated profile of key-value facts, while semantic search is just the technique that finds similar content by meaning. Mixing the two leads people to retrieve a user's name by cosine similarity when they should have pinned it.

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="The practical memory stack, six layers. L0 working context is the prompt. L1 session thread holds messages and summary. L2 profile and core blocks hold pinned facts. L3 semantic index holds vectors and BM25. L4 episodic log holds lessons. L5 archive holds raw events. Read pulls up, write pushes down.">
<defs><marker id="p379r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="70" y="22">The practical memory stack</text>
<rect class="bxa" x="70" y="36" width="390" height="40" rx="5"/>
<text class="h" x="82" y="52">L0 working context</text>
<text class="s m" x="82" y="68">system, tools, task, recent turns, retrieved notes</text>
<rect class="bx" x="70" y="84" width="390" height="40" rx="5"/>
<text class="h" x="82" y="100">L1 session thread</text>
<text class="s m" x="82" y="116">messages, running summary, scratchpad</text>
<rect class="bx" x="70" y="132" width="390" height="40" rx="5"/>
<text class="h" x="82" y="148">L2 profile and core blocks</text>
<text class="s m" x="82" y="164">pinned user facts, preferences, rules</text>
<rect class="bx" x="70" y="180" width="390" height="40" rx="5"/>
<text class="h" x="82" y="196">L3 semantic index</text>
<text class="s m" x="82" y="212">vector + BM25 over documents and memories</text>
<rect class="bx" x="70" y="228" width="390" height="40" rx="5"/>
<text class="h" x="82" y="244">L4 episodic log</text>
<text class="s m" x="82" y="260">past runs, lessons, reflections</text>
<rect class="bx" x="70" y="276" width="390" height="40" rx="5"/>
<text class="h" x="82" y="292">L5 archive</text>
<text class="s m" x="82" y="308">every event and raw file, searched on demand</text>
<path class="la" d="M34,316 V48" marker-end="url(#p379r2a)"/>
<path class="ln" d="M52,48 V316" marker-end="url(#p379r2a)"/>
<text class="s ac" x="10" y="42">read</text>
<text class="s m" x="10" y="332">write</text>
</svg>
<figcaption>Reads pull only what this turn needs; writes push extracted facts and summaries down into durable tiers.</figcaption>
</figure>

## Long-term memory is not one thing

LangChain's docs, following the CoALA paper, separate **semantic** memory (facts), **episodic** memory (experiences) and **procedural** memory (instructions). Each has a different shape:

- **Semantic** is a key-value profile plus a fact collection. It needs deduplication and contradiction handling more than it needs top-k similarity.
- **Episodic** is append-only and time-ordered. Its value is in retrieval by similarity *and* time, and in reflections that compress many events into one lesson. Reflexion is the canonical example: the agent writes a natural-language critique of a failed attempt into an episodic buffer and prepends it to the next attempt. No weights change; the "learning" is text in memory. The same idea lets Generative Agents synthesize higher-level reflections from raw observations.
- **Procedural** is the system prompt, tool definitions and few-shot examples. It is memory too, but it is edited by developers, not by the agent, and it belongs in version control.

Generative Agents also gives the most useful retrieval formula in the literature. Each memory gets a score that combines **recency** (exponential decay, factor 0.995 per sandbox hour since last access), **importance** (an LLM rating of how significant the event is) and **relevance** (cosine similarity between the memory embedding and the query). The three are min-max normalized to [0, 1] and summed with equal weights; the top-ranked memories that fit the context window go into the prompt. That is still the default recipe: similarity alone is not enough, because the most similar memory may be trivial and the most important one may be old.

## The read path

The read path is RAG with more routing. In order:

1. **Build the query.** Use the current task plus a few recent turns, not the last user message alone. LongMemEval's study of chat memory found that *time-aware query expansion* was one of the three optimizations that improved both recall and downstream QA, alongside session decomposition and fact-augmented key expansion.
2. **Route.** Decide which tiers to ask: profile blocks are always pinned; semantic index for documents and facts; episodic log for "what happened last time"; archive only when the agent explicitly searches.
3. **Retrieve.** Hybrid search: dense embeddings for meaning, BM25 for exact identifiers, then fuse. The site's RAG long read walks through Reciprocal Rank Fusion with k = 60. Add metadata filters first (user, tenant, date, document type) so the vector search never leaves its scope. Mem0's current README describes the same shape: semantic, BM25 and entity matching scored in parallel and fused.
4. **Rerank.** A cross-encoder over the top ~20 to 50 candidates is usually the cheapest quality win; it scores query and passage together instead of comparing independent embeddings.
5. **Pack.** Deduplicate, drop what is already in the prompt, order by importance, and cut to the token budget. Put the most important items at the start or end: Liu et al. found that models use information at the edges of a long context far better than information in the middle, even when they are explicitly long-context models.
6. **Inject with provenance.** Each memory carries its source and timestamp: "prefers window seats (from 2026-03-02, user said)". Provenance lets the model weigh a stale memory correctly and lets you debug a wrong answer later.

## The write path

Writes are the expensive, risky half. The read path can only return what the write path stored, and a bad memory is worse than no memory because it will be retrieved confidently forever.

A robust write path has five stages:

1. **Capture.** Always append the raw event to the session and the archive. This is cheap and lossless; extraction can be retried later.
2. **Extract.** An LLM turns the event into candidate facts, preferences, decisions or lessons. Keep the source span so the fact can be verified and deleted.
3. **Consolidate.** Retrieve the most similar existing memories and decide what to do. Mem0 names the four operations: **ADD** (nothing equivalent exists), **UPDATE** (new detail augments an existing memory), **DELETE** (the new fact contradicts the old one) and **NOOP** (nothing new). This is where duplicates and contradictions die. Skipping it produces a store that grows linearly and answers inconsistently.
4. **Store and index.** Embed, attach metadata (user, tenant, kind, timestamp, source, importance), write to the vector index and the keyword index in the same transaction where possible.
5. **Reflect and forget.** Periodically summarize clusters into higher-level reflections, reinforce memories that were useful, and decay or expire the rest. MemoryBank implements an Ebbinghaus-style forgetting curve: memories decay with elapsed time and are reinforced when recalled.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The memory lifecycle as a loop. Top row left to right: observe, extract, consolidate, store. Bottom row right to left: retrieve, pack, act, reflect. Arrows connect store down to retrieve and reflect up to observe.">
<defs><marker id="p379r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The memory lifecycle</text>
<rect class="bxa" x="20" y="40" width="90" height="44" rx="5"/>
<text class="s" x="65" y="66" text-anchor="middle">observe</text>
<rect class="bx" x="140" y="40" width="90" height="44" rx="5"/>
<text class="s" x="185" y="66" text-anchor="middle">extract</text>
<rect class="bx" x="260" y="40" width="90" height="44" rx="5"/>
<text class="s" x="305" y="66" text-anchor="middle">consolidate</text>
<rect class="bx" x="380" y="40" width="90" height="44" rx="5"/>
<text class="s" x="425" y="66" text-anchor="middle">store</text>
<path class="ln" d="M110,62 H138" marker-end="url(#p379r3a)"/>
<path class="ln" d="M230,62 H258" marker-end="url(#p379r3a)"/>
<path class="ln" d="M350,62 H378" marker-end="url(#p379r3a)"/>
<path class="ln" d="M425,84 V148" marker-end="url(#p379r3a)"/>
<rect class="bx" x="380" y="150" width="90" height="44" rx="5"/>
<text class="s" x="425" y="176" text-anchor="middle">retrieve</text>
<rect class="bx" x="260" y="150" width="90" height="44" rx="5"/>
<text class="s" x="305" y="176" text-anchor="middle">pack</text>
<rect class="bx" x="140" y="150" width="90" height="44" rx="5"/>
<text class="s" x="185" y="176" text-anchor="middle">act</text>
<rect class="bxo" x="20" y="150" width="90" height="44" rx="5"/>
<text class="s" x="65" y="176" text-anchor="middle">reflect</text>
<path class="ln" d="M380,172 H352" marker-end="url(#p379r3a)"/>
<path class="ln" d="M260,172 H232" marker-end="url(#p379r3a)"/>
<path class="ln" d="M140,172 H112" marker-end="url(#p379r3a)"/>
<path class="la" d="M65,150 V86" marker-end="url(#p379r3a)"/>
<text class="s m" x="20" y="226">Every turn runs the loop. Slow steps (consolidate,</text>
<text class="s m" x="20" y="242">reflect, expire) can run in the background.</text>
</svg>
<figcaption>Memory is a loop, not a bucket: what is stored is retrieved, and what is used should feed back into what is stored.</figcaption>
</figure>

## The budget: compaction, clearing and offloading

The context window is a finite attention budget. Anthropic's context-engineering post puts it plainly: as tokens increase, a model's ability to recall from context decreases ("context rot"), and transformer attention has n² pairwise relationships, so longer context stretches the same budget thinner. Chroma's measurement study shows the effect is not limited to needle-in-a-haystack retrieval: performance becomes less reliable as input grows even on simple tasks, and NIAH-style tests overstate how well models use long inputs. Lost in the middle explains the shape: high recall at the edges, a dip in the middle.

There are three levers, and they are not interchangeable:

- **Tool-result clearing** is a sub-transcript operation: replace old tool outputs with a short placeholder, keep the tool call record. It is the lightest touch and the safest, because the agent can re-fetch what it needs.
- **Compaction** is a whole-transcript operation: summarize the conversation near the limit and restart with the summary. Claude Code keeps the architectural decisions, unresolved bugs and implementation details, plus the five most recently accessed files. It is lossy by design, and over-aggressive compaction creates a "memory hole" where a subtle constraint disappears.
- **Offloading to memory** is the only lever that survives a new session. The agent writes notes to a file or memory tool; after a reset it reads them back. The Anthropic memory tool is client-side: the model makes memory calls and your app executes them against a storage backend you control.

A practical policy is: keep the last few turns verbatim, clear old tool results first, compact at about 70–80% of the window, and write anything you cannot re-derive (decisions, user preferences, open bugs) to L2/L4 before compacting.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="An example context budget over 24 turns. Context grows every turn, crosses a 24k compaction threshold around turn 8, drops when compaction runs, grows again, drops again, and ends lower. The sawtooth shows continuous growth with deliberate resets.">
<text class="h" x="20" y="22">An example context budget over 24 turns</text>
<path class="ln" d="M60,220 H450"/>
<path class="ln" d="M60,220 V50"/>
<text class="s m" x="52" y="224" text-anchor="end">0</text>
<text class="s m" x="52" y="135" text-anchor="end">16k</text>
<text class="s m" x="52" y="97" text-anchor="end">24k</text>
<text class="s m" x="52" y="54" text-anchor="end">32k</text>
<path class="lw dash" d="M60,92 H450"/>
<text class="s wa" x="450" y="86" text-anchor="end">compact threshold (24k)</text>
<polyline class="la" points="60,188 190,87 190,146 320,87 320,146 450,103"/>
<text class="s wa" x="198" y="124">compact</text>
<text class="s wa" x="328" y="124">compact</text>
<text class="s m" x="60" y="240" text-anchor="middle">0</text>
<text class="s m" x="190" y="240" text-anchor="middle">8</text>
<text class="s m" x="320" y="240" text-anchor="middle">16</text>
<text class="s m" x="450" y="240" text-anchor="middle">24</text>
<text class="s m" x="450" y="260" text-anchor="end">turn</text>
<text class="s m" x="60" y="260">Growth is continuous; the reset is deliberate.</text>
</svg>
<figcaption>Context grows every turn; compaction is a deliberate reset, not a failure. Numbers are an example.</figcaption>
</figure>

## What the frameworks give you

The frameworks are converging on the same three primitives: a session store, a long-term store, and a retrieval interface.

- **LangGraph** has two persistence systems: checkpointers persist a thread's graph state (short-term, thread-scoped; used for conversation continuity, human-in-the-loop and fault tolerance), and stores persist application-defined data outside the graph state (long-term, cross-thread; user preferences, facts, shared knowledge). Most apps use both. Its docs also warn that in-memory savers lose everything on restart and that checkpoints grow unboundedly unless pruned.
- **OpenAI Agents SDK** sessions store conversation history for a session ID. Before a run the runner retrieves the history and prepends it to the input; after the run it saves user input, assistant responses, tool calls and tool outputs. `SQLiteSession` is the local starting point; server-managed continuation (`conversation_id`, `previous_response_id`) is the alternative, and you cannot combine a session with those in the same run.
- **LlamaIndex** exposes a `Memory` class with a short-term FIFO queue and optional long-term memory blocks. Defaults: `token_limit` 30000, `chat_history_token_ratio` 0.7, `token_flush_size` 3000. When chat history exceeds its share, the oldest messages are flushed into long-term memory; retrieval merges short-term and long-term back together.
- **Letta** makes the block model explicit: memory blocks are strings pinned into the system prompt, editable by the agent through memory tools; archival memory is a semantically searchable database queried on demand; every message is persisted even after compaction, so eviction from context does not mean deletion.
- **Mem0** and **Zep** package the whole pipeline. Mem0 extracts and consolidates facts, then serves them through a hybrid search. Zep's Graphiti builds a temporally-aware knowledge graph that keeps historical relationships between entities.

## Failure modes and guards

| Failure | Symptom | Guard |
|---|---|---|
| Context overflow | request fails near the limit | compact at 70–80%, clear tool results first |
| Context rot | right facts present, answer wrong | fewer, higher-signal tokens; rerank; put key facts at edges |
| Stale contradiction | agent insists on an old preference | UPDATE/DELETE on write; recency in the score; show timestamps |
| Duplicate bloat | top-k is five copies of one fact | dedupe before insert; cluster and merge periodically |
| Retrieval miss | answer exists but is never retrieved | hybrid search, query rewrite, filters, rerank, test recall@k |
| Memory poisoning | tool output becomes a trusted "fact" | provenance and trust levels; never extract instructions from tool output; review writes |
| Cross-user leak | one user's memory in another's prompt | namespace every store by tenant and user; filter before search |
| Over-compaction | agent forgets a constraint it knew | keep recent turns verbatim; write decisions to L2/L4 before summarizing |
| Unbounded growth | store and latency climb forever | TTL, decay, importance thresholds, archive instead of delete |

The poisoning row deserves emphasis. Anything the agent reads can end up in memory, and memory is re-injected as trusted context later. Treat memory writes as a privileged operation: extract only from trusted channels or tag the source, and never let a retrieved memory carry instructions that outrank the system prompt.

## Evaluation

Public benchmarks measure different slices:

- **LoCoMo** (Maharana et al.) generates very long multi-session conversations grounded in personas and temporal event graphs: 300 turns and about 9K tokens on average, up to 35 sessions, with QA, event summarization and multimodal tasks. Humans still beat long-context LLMs and RAG on it.
- **LongMemEval** (Wu et al.) tests five abilities: information extraction, multi-session reasoning, temporal reasoning, knowledge updates and abstention, with 500 curated questions in scalable chat histories. Commercial assistants and long-context LLMs showed about a 30% accuracy drop across sustained interactions.
- **DMR** (Deep Memory Retrieval, from the MemGPT team) is the older, narrower one. Zep reports 94.8% versus MemGPT's 93.4%.

Benchmarks are necessary but not sufficient. Track your own: retrieval recall@k on logged queries, answer correctness with an LLM judge plus spot checks, tokens per turn, p95 latency, memory writes per turn, and how often a retrieved memory was actually used. Vendor numbers (Mem0 reports an overall LOCOMO judge score of 66.88 versus 72.90 for full context, at roughly 1.8k retrieved tokens instead of 26k, and 91% lower p95 latency; Zep reports up to 18.5% accuracy improvement and 90% latency reduction on LongMemEval) are self-reported on specific setups. Reproduce them on your data before trusting the ranking.

## A reference recipe

For a single-user assistant, the smallest stack that behaves well:

- **Session:** SQLite (or Postgres) for thread state; keep the last N turns verbatim and a running summary.
- **Profile:** one JSON document per user, pinned in the system prompt, edited by explicit tools (`remember`, `forget`).
- **Semantic index:** pgvector (HNSW) for embeddings, plus a keyword index (Postgres full-text search or a BM25 engine) in the same database; filter by user and kind.
- **Episodic:** an append-only table of events and reflections; retrieve by embedding plus recency.
- **Archive:** the raw transcript and files on disk; expose a search tool instead of loading them.
- **Consolidation:** a background job after each session: extract, merge (ADD/UPDATE/DELETE/NOOP), embed, decay.
- **Budget:** compact at 75% of the window; clear tool results before summarizing.
- **Eval:** a golden set of 50 real questions with known answers, run after every prompt change.

That is the whole trick: many small stores with clear lifetimes, one packer that respects the budget, one consolidator that keeps the stores honest, and a test set that tells you when a change made memory worse.

## Recall

1. What is the difference between main context and external context in MemGPT?
2. Which three signals does Generative Agents combine to retrieve a memory?
3. Why is a consolidating write (ADD/UPDATE/DELETE/NOOP) better than appending every fact?
4. What are the three levers for keeping context small, and which one survives a new session?

<details><summary>Answers</summary>

1. Main context is the prompt tokens the model sees now (system instructions, working context, FIFO queue); external context is storage outside the window (recall storage for the full history, archival storage for facts and documents), moved in and out by function calls.
2. Recency (exponential decay, 0.995 per sandbox hour), importance (an LLM rating), and relevance (cosine similarity to the query), normalized and summed.
3. Appending grows the store forever and leaves contradictions in place: the same user gets two answers. Consolidation dedupes, updates, deletes contradicted facts and skips no-ops, so retrieval stays precise.
4. Tool-result clearing, compaction, and offloading to memory. Only offloading to memory survives a new session or a context reset.

</details>

## Sources

Primary sources read for this note:

1. Anthropic, *Effective context engineering for AI agents* — https://www.anthropic.com/research/effective-context-engineering-for-ai-agents
2. Anthropic Cookbook, *Context engineering: memory, compaction, and tool clearing* — https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools
3. Anthropic, *Compaction overview* — https://platform.claude.com/docs/en/build-with-claude/compaction
4. Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023) — https://arxiv.org/abs/2310.08560
5. Park et al., *Generative Agents: Interactive Simulacra of Human Behavior* (2023) — https://arxiv.org/abs/2304.03442
6. Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning* (2023) — https://arxiv.org/abs/2303.11366
7. Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023) — https://arxiv.org/abs/2307.03172
8. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020) — https://arxiv.org/abs/2005.11401
9. Chhikara et al., *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory* (2025) — https://arxiv.org/abs/2504.19413
10. Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (2025) — https://arxiv.org/abs/2501.13956
11. Xu et al., *A-MEM: Agentic Memory for LLM Agents* (2025) — https://arxiv.org/abs/2502.12110
12. Zhong et al., *MemoryBank: Enhancing Large Language Models with Long-Term Memory* (2023) — https://arxiv.org/abs/2305.10250
13. Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents* (LoCoMo, 2024) — https://arxiv.org/abs/2402.17753
14. Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory* (2024) — https://arxiv.org/abs/2410.10813
15. Sumers et al., *Cognitive Architectures for Language Agents* (CoALA, 2023) — https://arxiv.org/abs/2309.02427
16. Gutiérrez et al., *HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models* (2024) — https://arxiv.org/abs/2405.14831
17. Malkov and Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs* (2016) — https://arxiv.org/abs/1603.09320
18. LangChain, *Memory overview* (LangGraph) — https://docs.langchain.com/oss/python/langgraph/memory
19. LangChain, *Persistence* (LangGraph) — https://docs.langchain.com/oss/python/langgraph/persistence
20. OpenAI, *Agents SDK sessions* — https://openai.github.io/openai-agents-python/sessions/
21. LlamaIndex, *Memory* — https://developers.llamaindex.ai/python/framework/module_guides/deploying/agents/memory/
22. Letta, *Agent memory* — https://docs.letta.com/guides/agents/memory
23. Letta, *Archival memory* — https://docs.letta.com/guides/agents/archival-memory
24. Chroma, *Context Rot: How Increasing Input Tokens Impacts LLM Performance* — https://research.trychroma.com/context-rot
25. pgvector, *README (HNSW, IVFFlat, filtering)* — https://github.com/pgvector/pgvector
26. Mem0, *README (multi-signal retrieval)* — https://github.com/mem0ai/mem0
27. BackpropBytes long read, *RAG and Semantic Search* (ch12/05) — local source in `content/book/ch12/05-rag-semantic-search.md`
28. BackpropBytes long read, *Agentic AI* (ch12/09), section "Memory Systems" — local source in `content/book/ch12/09-agentic-ai.md`
