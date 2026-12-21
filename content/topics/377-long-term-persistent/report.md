# 377 — Long-term (persistent)

**Part:** 10 Agents · **Section:** Memory & Context
**Status:** done
**Method:** primary papers first → vendor docs → cross-check every number in 2+ sources

## What we are looking at

An LLM call is stateless: the model sees exactly the tokens in the request and nothing else. Anything it should "remember" later has to be stored outside the model and sent back in. That is long-term memory: state that outlives the context window and the process, written selectively and read back on demand.

Every design in this space answers the same four questions:

1. **What** is stored: raw episodes, extracted facts, summaries, files, or skills?
2. **When** is it written: in the hot path (the agent decides) or in the background?
3. **How** is it retrieved: by similarity, recency, importance, graph links, or all of them?
4. **When** is it forgotten or corrected: TTL, decay, dedupe, user deletion?

The literature is large, but the disagreements are mostly about those four answers, not about the premise.

---

## 1. Long-term memory

### The three places memory can live

CoALA ("Cognitive Architectures for Language Agents", Sumers, Yao, Narasimhan, Griffiths; https://arxiv.org/abs/2309.02427) gives the cleanest split:

- **Working memory** — the current context: what the model can read right now.
- **Long-term memory**, split by content:
  - **episodic** — past experiences ("I tried X on Monday and it failed");
  - **semantic** — facts and knowledge ("the user's timezone is IST");
  - **procedural** — how to do things (skills, rules, prompts, and the model weights themselves).
- **Internal actions** operate on memory: *retrieval* (read), *reasoning* (combine), *learning* (write). CoALA treats memory as part of the agent's action space, not as a passive cache. [checked]

A 2024 survey of agent memory mechanisms (https://arxiv.org/abs/2404.13501) organizes the field along sources (inside a trial vs across trials), forms (non-parametric text vs parametric weights), and functions (formation, retrieval). A 2026 survey ("Learning to Remember: Advances in Memory Mechanisms for Large Language Models", https://arxiv.org/abs/2610.35089) adds a life-cycle view (write → store → retrieve → update → forget), storage substrates, and dynamics. [checked]

### Context vs external state vs weights

| Place | Size | Written by | Survives |
|---|---|---|---|
| Context window | thousands of tokens | the prompt builder, every call | nothing; gone when the call ends |
| External store (files, SQL, vector DB, graph) | arbitrary | the agent, a background job, the user | process restarts and sessions |
| Model weights | billions of parameters | training only | everything, but frozen between runs |

The practical definition of "long-term" is the middle row: **non-parametric memory**. It is inspectable, editable and deletable, which weights are not. That is why agents use it for facts that change (profiles, preferences, project state) and weights for capabilities that do not.

### Read-only vs read-write memory

Classic RAG is long-term memory that is **read-only**: a retriever fetches chunks, the model reads them. What changed with agents is the **write** path: the model itself calls tools that add, update or delete memories. That turns memory into a stateful loop (write → retrieve → use → revise) and makes the memory operations (add/update/delete/merge) the thing to get right. The README of MemGPT-era Letta says exactly this shift: from "RAG" to "memory management as tool use".

### The memory operations

Every product implements some subset of:

- **add** a new memory (verbatim episode or extracted fact);
- **update** an existing one when the world changed ("moved to Pune");
- **delete** one that is wrong or expired (user said "forget my old address");
- **merge / dedupe** near-duplicates so the store does not fill with paraphrases;
- **summarize** old raw text into a compact form;
- **search** over the store (semantic, keyword, graph, time filters).

LongMemEval (https://arxiv.org/abs/2410.10813) is built around exactly these: information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention (knowing you do not know). It has 500 questions and its authors measured a **~30% accuracy drop** for commercial assistants and long-context LLMs on sustained memory tasks. [checked]

---

## 2. Episodic memory

### What makes it episodic

An episode is a **time-stamped record of an experience**: the observation, the action taken, and the outcome. It differs from a semantic memory (a fact distilled from episodes) and from procedural memory (a skill compiled from episodes). Keeping raw episodes is cheap and preserves provenance; distilling them is what makes them reusable.

### Generative Agents: retrieval as a ranked sum

The Generative Agents paper (Park et al., https://arxiv.org/abs/2304.03442) has a "memory stream" of observations, plans and reflections. Every memory gets a retrieval score:

```
score = α_recency · recency + α_importance · importance + α_relevance · relevance
```

- **recency** decays exponentially: multiplied by 0.995 per game hour since last access;
- **importance** is an LLM rating from 1 to 10 at write time;
- **relevance** is cosine similarity between the query and the memory embedding;
- each term is min-max normalized and all three weights are 1 (α = 1).

When the accumulated importance of new observations passes a threshold (150), the agent stops and **reflects**: it asks the LLM for higher-level insights, and stores those as new memories. [checked] This one paper contains most of the vocabulary still used today: memory stream, retrieval score, reflection, importance.

### Reflexion: episodes of failure become lessons

Reflexion (Shinn et al., https://arxiv.org/abs/2303.11366) keeps a buffer of **verbal self-reflections** after each attempt ("the test failed because I forgot the empty-list edge case") and prepends them to the next attempt. No weight updates, just episodic memory of mistakes. Reported result: 91% pass@1 on HumanEval, versus 80% for the GPT-4 baseline. [checked]

### Voyager: episodes compiled into skills

Voyager (Wang et al., https://arxiv.org/abs/2305.16291) goes one step further: successful behaviours are saved as **executable code in a skill library**, indexed by embedding and retrieved for new tasks. That is procedural memory built from episodic experience. Reported: 3.3x more unique items, 2.3x longer distances, and 15.3x faster milestone completion than the prior state of the art. [checked]

### Other episodic designs worth knowing

- **MemoryBank** (https://arxiv.org/abs/2305.10250) borrows the Ebbinghaus forgetting curve: each memory has a strength that decays with time and grows when recalled. Forgetting is a feature.
- **A-MEM** (https://arxiv.org/abs/2502.12110) treats memories as Zettelkasten notes with keywords, tags and a context description; new notes create links to related old ones, and "memory evolution" rewrites older notes in light of new ones.
- **ExpeL** (https://arxiv.org/abs/2308.10144) collects experiences across tasks, extracts natural-language insights, and retrieves them at test time.
- **HippoRAG** (https://arxiv.org/abs/2405.14831) builds a knowledge graph from documents and runs personalized PageRank from query entities — a hippocampal index for multi-hop retrieval.

### Why not keep everything

Episode stores grow without bound, retrieval gets noisier as they grow, and every retrieved token costs money and attention. The usual compromise: keep episodes verbatim for provenance and audit, keep extracted facts for fast retrieval, and keep summaries for cheap recency.

---

## 3. Persistent state management

### State is not memory

- **State** is the exact snapshot needed to *resume the computation*: message history, tool outputs, pending writes, memory block values, IDs. Restore it and the run continues as if nothing happened.
- **Memory** is the *selected* information carried forward to behave better later, possibly in a different conversation.

Topic 375 covers the general distinction; here it matters because the implementations differ.

### LangGraph: checkpointer vs store

LangGraph's persistence docs (https://docs.langchain.com/oss/python/langgraph/persistence) describe two layers:

- **Checkpointer** — thread-scoped. At every super-step it saves a checkpoint of the graph state keyed by `thread_id`, including **pending writes** from parallel branches. Resume with the same thread id and the graph continues exactly where it stopped, even after a crash.
- **Store** — cross-thread. A namespaced key-value store (optionally with semantic search) for long-term memory such as user facts and preferences, shared by every thread for that user.

They also expose a **durability** setting: `exit` (write only when the graph exits), `async` (write during the next step without blocking), `sync` (block until written). It is the classic latency-vs-loss trade: sync is safest and slowest.

### Letta: the agent itself is the persisted object

In Letta, an agent is a database row with an id. Its memory blocks, message history and archival memory are part of its state; you resume it by id, and you can export it whole as an **AgentFile** (`.af`). The docs describe this as "stateful agents": the agent, not the conversation, is the unit that persists. [checked]

### Claude's memory tool and ChatGPT memory

- Anthropic's memory tool (https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool) gives the model file operations under `/memories`: `view`, `create`, `str_replace`, `insert`, `delete`, `rename`. The **client** implements the storage (local files, a database, anything) and keeps the data; the model only decides what to write. It is a clean separation: model policy, application storage.
- ChatGPT memory (https://openai.com/index/memory-and-new-controls-for-chatgpt/) has two layers: explicit **saved memories** the user can see and delete, and reference to **past conversations**. Announced February 2024, rolled out from September 2024, expanded in April 2025 to reference all past chats, and extended to free users in June 2025. The user-facing controls are part of the design, not an afterthought.

### What a persistence layer must get right

- **Identity:** user, agent, org, thread ids, and what is shared between them.
- **Schema and migrations:** memory formats change; old rows must still load.
- **Atomicity and idempotency:** a tool call may be retried; writing the same memory twice should not duplicate it.
- **Concurrency:** two sessions editing the same memory need a conflict rule.
- **Audit and versioning:** who wrote this memory, when, and from what source?
- **Retention and deletion:** user-visible controls, redaction of secrets, and a real "forget me" path.

---

## 4. MemGPT-style architectures

### The paper

"MemGPT: Towards LLMs as Operating Systems" (Packer et al., 2023, https://arxiv.org/abs/2310.08560) makes the OS analogy explicit: the LLM is the CPU, the context window is RAM, and external storage is disk. The agent manages its own paging through **function calls**, so the context is not a fixed buffer but a managed resource. [checked]

### Two levels of context

**Main context** (inside the prompt):

1. **system instructions** — who the agent is, which tools exist;
2. **working context** — editable, labeled memory blocks (persona, user facts, task state);
3. **FIFO message queue** — recent messages and tool results, oldest first.

**External context** (outside the prompt):

4. **recall storage** — the complete message history, searchable;
5. **archival storage** — arbitrary documents in a vector store, searchable.

### The pressure mechanism

- At **70%** of the context window, the system injects a warning: save what matters, summarize, or the queue will be flushed.
- At **100%**, it forces a **flush**: roughly **half** of the FIFO queue is evicted to recall storage (with summarization when configured).
- The model can also act before pressure arrives, by calling memory tools.

The original tool set: `core_memory_append`, `core_memory_replace`, `archival_memory_insert`, `archival_memory_search`, `conversation_search`. Function calls chain until the model yields (the `request_heartbeat` flag): the runtime executes a call, appends the result, and lets the model decide whether to call another tool or answer. [checked]

### Results and what they mean

On the Deep Memory Retrieval (DMR) benchmark from Multi-Session Chat:

| Model + MemGPT | DMR accuracy |
|---|---|
| GPT-4 Turbo | 93.4% |
| GPT-4 | 92.5% |
| GPT-3.5 Turbo | 66.9% |

The spread across base models is much larger than the spread between memory systems later reported on the same benchmark (Zep claims 94.8% vs MemGPT's 93.4%). The lesson: memory architecture helps at the margin; the reader model and the harness dominate.

### The pattern, in one sentence

**Keep a small, editable working set in the prompt; page the rest in and out through tools; let the model decide what deserves to stay.**

Strengths: unbounded effective context, explicit control, auditable memory. Costs: extra LLM calls for memory management, latency, and new failure modes (bad writes, stale memories, retrieval misses, memory poisoning).

---

## 5. Letta (2024): MemGPT productized

### The rename

On 23 September 2024, the project announced "MemGPT Is Now Part of Letta" (https://www.letta.com/blog/memgpt-and-letta/): **MemGPT** now refers to the design pattern (self-editing memory, LLM as OS), while **Letta** is the open-source framework and the company. Founders: Charles Packer and Sarah Wooders. TechCrunch and PR Newswire reported a **$10M seed led by Felicis at a $70M post-money valuation**. [checked]

### The core abstractions

- **Memory blocks** (https://www.letta.com/blog/memory-blocks): labeled strings pinned in the context window, each with a label, description, value and size limit. The agent edits them with tools (`memory_insert`, `memory_replace`, `memory_rethink`...). Blocks are always visible, so they are the agent's "working context" in MemGPT terms.
- **Recall memory**: the searchable message history.
- **Archival memory**: the external vector store, searched on demand.
- **Context hierarchy** (https://docs.letta.com/v1-sdk/memory/context-hierarchy/): in-context (system prompt, blocks, recent messages, tool definitions) vs out-of-context (recall, archival). This is MemGPT's main/external split, renamed.

### Evolution (important for reading old posts)

- **V1 SDK era:** blocks + recall/archival + AgentFile export.
- **Sleep-time compute** (Lin et al., https://arxiv.org/abs/2504.13171; blog April 2025, https://www.letta.com/blog/sleep-time-compute): a background agent processes context and rewrites memory while the primary agent is idle. Reported: about **5x less test-time compute** for the same accuracy on reasoning-heavy tasks, and accuracy gains of up to **13%/18%** in the paper's evaluations. This is the "memory maintenance is not free, so do it off the critical path" idea.
- **Current docs (2026):** memory as **MemFS**, a git-backed filesystem. Files under `system/` are always in the prompt; other files are discovered with grep or semantic search; "dreaming" background subagents reorganize memory between sessions. The same idea (self-editing memory + background consolidation), different substrate (files instead of blocks + vector store).

### Benchmarks, and why they are contested

- **Letta Leaderboard** (May 2025, https://www.letta.com/blog/letta-leaderboard): memory read, write and update tasks across models. Useful because it isolates the memory operations instead of only end-task accuracy.
- **LoCoMo** (https://arxiv.org/abs/2402.17753): Letta reported **74.0%** with `gpt-4o-mini` and a plain filesystem (blog "Benchmarking AI Agent Memory", August 2025, https://www.letta.com/blog/benchmarking-ai-agent-memory). Mem0 had reported **68.5%** for its graph variant. Letta's argument is that these numbers are not comparable across products: different reader models, prompts, retrieval budgets, harnesses and judges. Its provocative conclusion: "is a filesystem all you need?"

---

## 6. Benchmarks and the numbers trap

The main long-term-memory benchmarks:

- **DMR** (Deep Memory Retrieval, from Multi-Session Chat): a handful of questions per conversation. Short, saturation-prone, and now near ceiling for good models.
- **LoCoMo** (https://arxiv.org/abs/2402.17753): very long multi-session conversations (about 300 turns, ~9K tokens, up to 35 sessions), with QA, event summarization and multimodal dialogue generation.
- **LongMemEval** (https://arxiv.org/abs/2410.10813): 500 questions over five abilities, explicitly testing updates and abstention, not just recall.

The main products and papers:

- **MemGPT** (2310.08560): the pattern above; 93.4% DMR with GPT-4 Turbo.
- **Zep** (https://arxiv.org/abs/2501.13956): a temporal knowledge graph (Graphiti) with bi-temporal edges (when a fact was true vs when it was learned), 94.8% DMR, up to +18.5% on LongMemEval, and 90% lower latency than full-context baselines.
- **Mem0** (https://arxiv.org/abs/2504.19413): an extraction → consolidation → retrieval pipeline (plus a graph variant). Reported +26% relative over OpenAI's memory on LoCoMo (LLM-as-judge), 91% lower p95 latency, and >90% token savings versus full context.
- **Letta**: blocks/archival/filesystem, as above; 74.0% LoCoMo on a filesystem.

**Why the numbers disagree:** different reader models and prompts, different retrieval budgets, different judge models, different dataset variants, and vendors benchmarking their own product. A memory benchmark score measures the whole system (model + harness + memory), never "memory" alone. Treat cross-vendor comparisons as marketing until reproduced on one harness. [checked]

**Costs that benchmarks often hide:** memory writes are extra LLM calls, retrieved memories consume context, consolidation adds latency (or needs sleep-time compute), and stale or wrong memories actively hurt.

---

## 7. Design checklist

1. **Scope** what memory is shared: user, agent, org, thread.
2. **Store a mix**: raw episodes for provenance, extracted facts for retrieval, summaries for cheapness.
3. **Choose the write path**: agent-driven (flexible, slow) vs background (fast, needs a good prompt).
4. **Consolidate on write**: dedupe, update on conflict, and keep a source for every fact.
5. **Index what you will query**: vector for meaning, BM25 for names and ids, graph for multi-hop, time for "when".
6. **Rank with a sum**: relevance + recency + importance, then rerank and budget tokens.
7. **Forget deliberately**: TTL, decay, pinning, and user-visible deletion.
8. **Treat memory as untrusted input**: it can be poisoned by prompt injection on write and must never be executed as instructions on read; redact secrets and PII.
9. **Evaluate what matters**: multi-session tasks, knowledge updates, abstention, cost and latency per query. Test forgetting as well as recall.

---

## Sources

- CoALA: https://arxiv.org/abs/2309.02427
- MemGPT: https://arxiv.org/abs/2310.08560
- MemGPT → Letta: https://www.letta.com/blog/memgpt-and-letta/
- Letta memory blocks: https://www.letta.com/blog/memory-blocks
- Letta context hierarchy: https://docs.letta.com/v1-sdk/memory/context-hierarchy/
- Letta archival memory: https://docs.letta.com/v1-sdk/memory/archival-memory/
- Letta AgentFile: https://docs.letta.com/v1-sdk/concepts/agent-file/
- Letta agent memory: https://www.letta.com/blog/agent-memory
- Letta leaderboard: https://www.letta.com/blog/letta-leaderboard
- Letta memory benchmark blog: https://www.letta.com/blog/benchmarking-ai-agent-memory
- Sleep-time compute: https://arxiv.org/abs/2504.13171 · https://www.letta.com/blog/sleep-time-compute
- Generative Agents: https://arxiv.org/abs/2304.03442
- Reflexion: https://arxiv.org/abs/2303.11366
- Voyager: https://arxiv.org/abs/2305.16291
- MemoryBank: https://arxiv.org/abs/2305.10250
- A-MEM: https://arxiv.org/abs/2502.12110
- ExpeL: https://arxiv.org/abs/2308.10144
- HippoRAG: https://arxiv.org/abs/2405.14831
- LongMemEval: https://arxiv.org/abs/2410.10813
- LoCoMo: https://arxiv.org/abs/2402.17753
- Memory survey (2024): https://arxiv.org/abs/2404.13501
- Memory survey (2026): https://arxiv.org/abs/2610.35089
- LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- LangMem concepts: https://langchain-ai.github.io/langmem/concepts/conceptual_guide/
- Zep: https://arxiv.org/abs/2501.13956 · https://help.getzep.com/concepts
- Mem0: https://arxiv.org/abs/2504.19413 · https://docs.mem0.ai/core-concepts/memory-types
- Anthropic memory tool: https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool
- ChatGPT memory: https://openai.com/index/memory-and-new-controls-for-chatgpt/
