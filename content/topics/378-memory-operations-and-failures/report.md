# 378 — Memory operations & failures

**Part:** 10 Agents
**Section:** Memory & Context
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read the primary papers and docs → group the notes by the memory operation they describe → grow report

## What we are looking at

An agent's memory is not one thing: it is a set of *operations* over stored state. The survey literature splits them three ways: **writing** (what enters memory), **management** (what is merged, revised or forgotten), and **reading** (what comes back into the prompt). Every operation is a policy, and every policy has failure modes. This note takes the four sub-areas of topic 378 one at a time: retrieval strategy, write policy, forgetting, and memory failure modes.

Why it matters: a language model can only condition on what is in its context. Memory is the machinery that decides what gets there. When an agent "remembers" something wrong, the cause is usually not the model: it is a write that stored the wrong thing, a retrieval that returned the wrong row, a forgetting policy that kept a stale fact, or a context that buried the right one.

This section has no long reads yet (topics 375–379 are not written), so the in-repo starting point is the agentic-AI long read `content/book/ch12/09-agentic-ai.md` (memory as desk / notepad / filing cabinet), and the sources below are the primary literature.

<figure class="dg">
<svg viewBox="0 0 480 168" role="img" aria-label="Memory lifecycle: interaction goes through formation into the memory store; evolution merges, revises and forgets stored memories; retrieval scores and packs them into the context; acting and observing feeds the next interaction.">
<defs><marker id="r378d1m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="16" width="140" height="48" rx="5"/>
<text x="90" y="36" text-anchor="middle">interaction</text>
<text class="s m" x="90" y="53" text-anchor="middle">turns · tools</text>
<rect class="bxa" x="170" y="16" width="140" height="48" rx="5"/>
<text x="240" y="36" text-anchor="middle">formation</text>
<text class="s m" x="240" y="53" text-anchor="middle">extract · filter</text>
<rect class="bx" x="320" y="16" width="140" height="48" rx="5"/>
<text x="390" y="36" text-anchor="middle">memory store</text>
<text class="s m" x="390" y="53" text-anchor="middle">facts · episodes</text>
<rect class="bx" x="20" y="100" width="140" height="48" rx="5"/>
<text x="90" y="120" text-anchor="middle">context</text>
<text class="s m" x="90" y="137" text-anchor="middle">prompt tokens</text>
<rect class="bxa" x="170" y="100" width="140" height="48" rx="5"/>
<text x="240" y="120" text-anchor="middle">retrieval</text>
<text class="s m" x="240" y="137" text-anchor="middle">score · rank</text>
<rect class="bxa" x="320" y="100" width="140" height="48" rx="5"/>
<text x="390" y="120" text-anchor="middle">evolution</text>
<text class="s m" x="390" y="137" text-anchor="middle">merge · forget</text>
<path class="ln" d="M160,40 H170" marker-end="url(#r378d1m)"/>
<path class="ln" d="M310,40 H320" marker-end="url(#r378d1m)"/>
<path class="ln" d="M390,64 V100" marker-end="url(#r378d1m)"/>
<path class="ln" d="M320,124 H310" marker-end="url(#r378d1m)"/>
<path class="ln" d="M170,124 H160" marker-end="url(#r378d1m)"/>
<path class="ln dash" d="M90,100 V64" marker-end="url(#r378d1m)"/>
<text class="s m" x="98" y="88">act, observe</text>
</svg>
<figcaption>The memory loop: interaction is filtered into the store, the store is merged and pruned, retrieval packs a context, and what the agent does next becomes new input. Write, manage and read sit on the same cycle.</figcaption>
</figure>

---

## Deep reads

### 1. Retrieval strategy

Retrieval answers one question: given a query and a store, which memories enter the context? The designs differ in what they score and at what granularity they search.

#### Source 1: Generative Agents — retrieval by recency, importance and relevance
**URL:** https://arxiv.org/abs/2304.03442
**Author:** Joon Sung Park, Joseph C. O'Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, Michael S. Bernstein (Stanford, Google)

- The memory stream is a timestamped log of observations, plans and reflections in natural language; retrieval pulls back a handful of records for every decision.
- Each record is scored on three signals: **recency** (exponential decay, `0.995^hours since last access`), **importance** (an LLM rates each memory 1–10 for how significant it is), and **relevance** (cosine similarity between the query embedding and the memory embedding).
- The three are min-max normalized across the candidate set, then summed with equal weights (`α = 1` each), and the top-k go into the prompt.
- Recency is updated on access, not on creation: a memory that keeps being retrieved stays "fresh", which is exactly the reuse pattern we want.
- **Reflection** is a write policy on top: when the summed importance of recent observations passes a threshold (150 in the paper), the agent stops and writes higher-level insights back into the stream.
- Lesson: pure embedding similarity retrieves the topically similar but useless memory; the importance and recency terms are what make it an agent's memory rather than a search engine.

#### Source 2: MemGPT — the OS view of memory
**URL:** https://arxiv.org/abs/2310.08560
**Author:** Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, Joseph E. Gonzalez (UC Berkeley, Letta)

- Two levels: **main context** (the prompt: system instructions, working context, and a FIFO of recent messages) and **external context** (recall storage for conversation history, archival storage for arbitrary documents).
- The LLM manages its own memory through function calls (`send_message`, `memory_replace`, `archival_memory_insert`, `archival_memory_search`, …) instead of the application deciding for it.
- Pressure handling is explicit: at a warning threshold (~70% of the context window) the system injects a warning; at 100% it evicts messages down to ~50% and summarizes what was evicted into working context.
- The recursive summary is the key move: evicted text is not lost, it is compressed and re-written, and the full text stays searchable in recall storage.
- Lesson: retrieval is not only "search a database"; it also includes paging things *out* of context and bringing them *back* on demand.

#### Source 3: Self-RAG — decide whether to retrieve at all
**URL:** https://arxiv.org/abs/2310.11511
**Author:** Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi (UW, Allen AI, IBM)

- The model is trained to emit **reflection tokens** in its own output: whether retrieval is needed, whether a passage is relevant, whether the generation is supported by it, and whether it is complete.
- Retrieval becomes adaptive: easy or parametric-knowledge questions skip the store entirely; hard ones trigger a search and a critique of the result.
- Lesson: a retrieval policy has three gates, not one: *should I retrieve*, *did I get the right thing*, *did I use it*. Most production systems only implement the middle one.

#### Source 4: Multi-granularity and multi-hop retrieval
**URL:** https://arxiv.org/abs/2401.18059 (RAPTOR) · https://arxiv.org/abs/2404.16130 (GraphRAG) · https://arxiv.org/abs/2405.14831 (HippoRAG)
**Author:** Sarthi et al. (Stanford) · Edge et al. (Microsoft) · Gutiérrez et al. (Ohio State, Penn State)

- **RAPTOR**: embed 100-token chunks as leaves, cluster them, summarize each cluster into a parent node, repeat. Retrieval can then return either the granular passage or the theme that covers it.
- **GraphRAG**: extract an entity graph, detect communities, and pre-summarize each community. Top-k RAG fails on global questions ("what are the main themes?") because no single chunk contains the answer; community summaries do.
- **HippoRAG**: build a knowledge graph and run personalized PageRank from the query's entities, mimicking hippocampal indexing. Multi-hop questions become one graph walk instead of a chain of separate retrievals.
- Lesson: the retrieval unit is a design choice. Flat chunking optimizes for a single fact; trees and graphs optimize for "the answer is spread over many places".

#### Source 5: Hybrid retrieval and reranking in practice
**URL:** https://scalablesystem.dev/ai-system-design/build-a-production-rag-pipeline-with-hybrid-bm25-plus-dense-retrieval
**Author:** Scalable System (engineering write-up)

- Dense ANN catches paraphrase; BM25 catches exact names, codes, error strings and rare terms. Run both, then fuse.
- **Reciprocal Rank Fusion** combines rankings without score calibration: `score(d) = Σ 1/(k + rank_i(d))`, `k = 60` in practice.
- A cross-encoder reranker then reads `(query, passage)` pairs for the fused top-N and keeps the few that fit the token budget.
- The final step is packing, not ranking: dedupe overlapping chunks and stop at the budget.
- Lesson: retrieval quality is a pipeline (recall → fusion → precision → packing), and each stage fails differently.

### 2. Write policy

The write policy decides what gets into the store in the first place. It is the most consequential policy, because retrieval can only return what was written.

#### Source 6: CoALA and the memory survey — the operation taxonomy
**URL:** https://arxiv.org/abs/2309.02427 · https://doi.org/10.1145/3748302
**Author:** Theodore Sumers, Shunyu Yao, Karthik Narasimhan, Thomas Griffiths (Princeton) · Zeyu Zhang et al. (ACM TOIS 2025)

- Long-term memory splits into **episodic** (specific events), **semantic** (facts and knowledge) and **procedural** (how to do things, including skills and prompts), plus short-term **working memory** for the current task.
- Internal actions are exactly three: **retrieval** (read), **reasoning** (update working memory), and **learning** (write).
- The survey's operation split is writing, management and reading, and it notes that management is where reflection, merging of duplicates and forgetting live.
- Lesson: "memory" in an agent is a small set of verbs over a few memory types. Naming the verb tells you which policy to design and which test to write.

#### Source 7: Mem0 — extract, then reconcile against existing memories
**URL:** https://arxiv.org/abs/2504.19413
**Author:** Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, Deshraj Yadav (Mem0)

- Two phases. **Extraction** pulls candidate facts from the new exchange. **Update** compares each candidate with the existing store.
- For each candidate it fetches the **top 10 most similar** existing memories and asks an LLM to choose one of four operations: **ADD**, **UPDATE**, **DELETE** or **NOOP**.
- This is consolidation, not append: duplicates are merged, contradictions replace the old memory, and irrelevant candidates are dropped.
- Reported on LOCOMO: 26% relative improvement over OpenAI's memory on LLM-as-judge, ~91% lower p95 latency, and over 90% token savings versus full-context approaches; the graph variant adds ~2%.
- Lesson: the write path is a read path too. You cannot decide whether a fact is new without retrieving what is already there.

#### Source 8: A-Mem — notes that link and evolve
**URL:** https://arxiv.org/abs/2502.12110
**Author:** Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, Yongfeng Zhang (Rutgers, AWS AI)

- Each memory is a Zettelkasten-style note with fields: content `c`, timestamp `t`, LLM-generated keywords `K`, tags `G`, a context description `X`, an embedding `e`, and links `L`.
- On write, the system finds related notes and creates links, so memory is a graph rather than a list.
- **Memory evolution**: when a new note arrives, the linked older notes get their context, keywords and tags rewritten. The store changes in response to what it learns, without deleting history.
- Lesson: a write can be an edit to *other* memories. That is where "merge duplicate" and "update stale fact" actually happen.

#### Source 9: Zep / Graphiti — invalidate, never delete
**URL:** https://arxiv.org/abs/2501.13956
**Author:** Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, Daniel Chalef (Zep)

- Memory is a temporally-aware knowledge graph built from conversations plus structured business data.
- Every edge carries four timestamps: `t_valid` / `t_invalid` (when the fact was true in the world) and `t_created` / `t_expired` (when the system knew it). This is **bi-temporal** modeling.
- A contradiction does not overwrite or delete the old edge: it sets the old edge's invalidation time and adds a new edge. History stays queryable.
- On the Deep Memory Retrieval benchmark it scores 94.8% against MemGPT's 93.4%.
- Lesson: "update" and "delete" are different. Update = invalidate + add; delete = the fact should never be returned again.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Timeline of a fact that is added at t1, updated at t2 by invalidating the old edge and adding a new one, deleted at t3, and re-added at t4. Solid bars are valid facts, dashed bars are invalidated but kept.">
<text class="s m" x="20" y="16">update = invalidate the old edge, add the new one</text>
<path class="gr dash" d="M100,28 V190"/>
<path class="gr dash" d="M200,28 V190"/>
<path class="gr dash" d="M300,28 V190"/>
<path class="gr dash" d="M400,28 V190"/>
<text class="s" x="100" y="44">A · lives in Bengaluru</text>
<rect class="bxa" x="100" y="50" width="100" height="26" rx="4"/>
<text class="s" x="150" y="67" text-anchor="middle">valid</text>
<rect class="bx dash" x="200" y="50" width="200" height="26" rx="4"/>
<text class="s m" x="300" y="67" text-anchor="middle">kept, invalid</text>
<text class="s" x="200" y="88">B · lives in Hyderabad</text>
<rect class="bxa" x="200" y="94" width="100" height="26" rx="4"/>
<text class="s" x="250" y="111" text-anchor="middle">valid</text>
<rect class="bx dash" x="300" y="94" width="100" height="26" rx="4"/>
<text class="s m" x="350" y="111" text-anchor="middle">invalid</text>
<text class="s" x="455" y="132" text-anchor="end">C · lives in Chennai</text>
<rect class="bxo" x="400" y="138" width="55" height="26" rx="4"/>
<path class="ln" d="M60,200 H460"/>
<text class="s m" x="100" y="218" text-anchor="middle">t1 add</text>
<text class="s m" x="200" y="218" text-anchor="middle">t2 update</text>
<text class="s m" x="300" y="218" text-anchor="middle">t3 delete</text>
<text class="s m" x="400" y="218" text-anchor="middle">t4 re-add</text>
</svg>
<figcaption>A fact's life in a temporal memory graph. Updating does not erase the old fact: it closes its validity interval (dashed) and opens a new one. Deleting closes the interval for good; re-adding starts a new edge.</figcaption>
</figure>

#### Source 10: ACE and context engineering — the context is a memory too
**URL:** https://arxiv.org/abs/2510.04618 · https://www.anthropic.com/research/effective-context-engineering-for-ai-agents
**Author:** Qizheng Zhang et al. (Stanford, SambaNova) · Anthropic

- ACE treats the context as an evolving **playbook**: a generator writes, a reflector critiques, a curator merges the deltas into structured sections (incremental, not a rewrite).
- It names two failure modes of naive rewriting: **brevity bias** (summaries drop domain detail) and **context collapse** (each rewrite loses more until the context is empty of facts).
- Their collapse example: a context rewritten down from 18,282 tokens (66.7 accuracy) to 122 tokens (57.1) fell below the 63.7 baseline of the bare model.
- Anthropic's context engineering post makes the same point from the product side: context is a finite resource with diminishing returns, and long-horizon agents need **compaction**, **structured note-taking** (external files), and **sub-agent** architectures that return summaries.
- It also argues for **just-in-time retrieval**: keep lightweight identifiers (paths, queries, links) in context and load the content when needed.
- Lesson: summarizing is a write. If it is lossy in the wrong way, the agent forgets faster than it learns.

#### Source 11: Reflexion and Voyager — writing lessons and skills
**URL:** https://arxiv.org/abs/2303.11366 · https://arxiv.org/abs/2305.16291
**Author:** Noah Shinn et al. (Northeastern, MIT) · Guanzhi Wang et al. (NVIDIA, Caltech)

- Reflexion turns a failed trial into a short verbal self-reflection stored in episodic memory, then prepends it to the next attempt. No weight update; the memory is the learning. It reaches 91% pass@1 on HumanEval with GPT-4.
- Voyager stores successful behaviors as **executable code** in a skill library and retrieves them by embedding for new tasks. That is procedural memory: the agent's abilities grow without touching the model.
- Lesson: the most valuable writes are often not observations but *lessons*: compressed, actionable, and reusable.

#### Source 12: Product memory layers
**URL:** https://docs.letta.com/v1-sdk/memory/context-hierarchy · https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool · https://openai.github.io/openai-agents-python/sessions/
**Author:** Letta · Anthropic · OpenAI

- Letta splits memory into in-context **blocks** (small, always visible, editable), **archival memory** (large, searched via tools), and files. Its guidance: small and important → block; large → external store.
- Anthropic's memory tool gives the model a `/memories` directory of files with create/read/update/delete operations, executed client-side. It is just-in-time retrieval: the model reads a file when it needs it.
- The OpenAI Agents SDK's sessions append history before each run and save the new items after it, so multi-turn memory is automatic but bounded only by the context window.
- Lesson: production systems expose memory as tools plus a small always-visible state. The agent decides, the application enforces the limits.

### 3. Forgetting

Forgetting is not the absence of memory; it is a policy. It shows up as decay, eviction, consolidation, invalidation and true deletion.

#### Source 13: MemoryBank — the Ebbinghaus curve as a policy
**URL:** https://arxiv.org/abs/2305.10250
**Author:** Wanjun Zhong, Lianghong Guo, Qiqi Gao, He Ye, Yanlin Wang (AAAI 2024)

- Memories decay with the classic forgetting curve `R = e^(−t/S)`, where `t` is time since last recall and `S` is memory strength.
- Recall is a write: each time a memory is retrieved, `t` resets and `S` increases (in the paper, by 1). Frequently used memories decay slower.
- Low-retention memories fall out of retrieval; the system also summarizes old events into higher-level memory so the store does not just shrink.
- Lesson: decay is a cheap, effective importance proxy. It also means retrieval changes the future of the store.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Three exponential forgetting curves, R equals e to the minus t over S, for S equal to 1, 2 and 4. Larger S decays slower. Recalling resets t and increases S.">
<text class="s mono" x="54" y="14">R = e^(−t/S)</text>
<path class="gr" d="M50,20 H450"/>
<path class="gr" d="M50,110 H450"/>
<path class="ln" d="M50,200 H450"/>
<path class="ln" d="M50,200 V20"/>
<path class="lw" d="M50,20 90,133.8 130,175.6 170,191 210,196.7 250,198.8 290,199.6 330,199.8 370,199.9 410,200 450,200"/>
<path class="la" d="M50,20 90,90.8 130,133.8 170,159.8 210,175.6 250,185.2 290,191 330,194.6 370,196.7 410,198 450,198.8"/>
<path class="lo" d="M50,20 90,59.8 130,90.8 170,115 210,133.8 250,148.4 290,159.8 330,168.7 370,175.6 410,181 450,185.2"/>
<path class="lw" d="M330,36 H356"/>
<text class="s" x="364" y="40">S = 1</text>
<path class="la" d="M330,56 H356"/>
<text class="s" x="364" y="60">S = 2</text>
<path class="lo" d="M330,76 H356"/>
<text class="s" x="364" y="80">S = 4</text>
<text class="s m" x="44" y="24" text-anchor="end">1</text>
<text class="s m" x="44" y="114" text-anchor="end">0.5</text>
<text class="s m" x="44" y="204" text-anchor="end">0</text>
<text class="s m" x="50" y="234">recall: t = 0, S += 1</text>
<text class="s m" x="450" y="234" text-anchor="end">time since last recall</text>
</svg>
<figcaption>MemoryBank's decay: retention falls exponentially, and a stronger memory (larger S) falls slower. A recall resets the clock and raises S, so what gets used survives.</figcaption>
</figure>

#### Source 14: MemoryAgentBench — selective forgetting as a competency
**URL:** https://arxiv.org/abs/2507.05257
**Author:** Yuanzhe Hu et al. (UIUC, Salesforce, UNC, Google)

- Four competencies: **accurate retrieval**, **test-time learning**, **long-range understanding**, and **selective forgetting** (revise, overwrite or remove contradictory information).
- The benchmark is built from incremental multi-turn interactions, not one long static document.
- Selective forgetting with multi-hop conflicts is the weak spot: scores stay in the 7–28% range. Systems that do well on single-hop retrieval do not automatically do well on "the fact changed; stop using the old one".
- Lesson: forgetting is a skill to be measured, and current agents are bad at it.

#### Source 15: Sleep-time compute and consolidation
**URL:** https://www.letta.com/blog/sleep-time-compute/
**Author:** Letta research

- "Sleep-time compute" reorganizes and reasons over context *before* it is needed, turning raw context into learned context.
- It is background work: consolidate, dedupe, rewrite memories while the agent is idle, so test-time reasoning is cheaper.
- Lesson: forgetting and merging do not have to happen on the critical path. Maintenance can be a scheduled job.

#### Source 16: Deletion that actually deletes
**URL:** https://doi.org/10.1016/j.clsr.2023.105885 · https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses/
**Author:** Kristof et al. (Computer Law & Security Review) · OWASP Gen AI Security Project

- The GDPR right to erasure (Article 17) applies to personal data, and a stored embedding is a derivative of it; machine unlearning is the research answer to "remove it from the model".
- OWASP lists vector and embedding weaknesses as a top LLM risk: embeddings invert back to text, indexes are shared, and access control is often bolted on.
- Deleting a row is not deleting the vector: soft-deleted embeddings can remain in the index and be reconstructed. Encrypting per tenant/epoch and rotating keys is what made PII recovery drop to 0% in the ghost-vector work.
- Lesson: a delete must propagate to every derived artifact: vector index, cache, KV blocks, backups, and any summary that quoted it.

#### Source 17: KV-cache eviction is a forgetting policy
**URL:** https://aclanthology.org/2026.emnlp-main.1982.pdf
**Author:** RoleKV (EMNLP 2026)

- Serving engines evict KV blocks under pressure, usually with LRU.
- In agent workloads the paper finds **inverted age-importance**: the oldest blocks (system prompt, tool outputs) are attended to most, while recent chain-of-thought decays fastest. LRU evicts exactly the wrong thing.
- Role-aware eviction (tagging blocks by semantic role) beats recency-based eviction without retraining.
- Lesson: there are two stores and two forgetting policies: the long-term memory store, and the KV cache of the current context. Both lose information; only one is usually monitored.

### 4. Memory failure modes

Failures group into: the context is wrong (position, length, conflict), the memory is wrong (hallucinated, stale), the memory is hostile (poisoned, injected), or the memory is shared when it should not be (leakage).

#### Source 18: Long-context failures
**URL:** https://arxiv.org/abs/2307.03172 · https://www.trychroma.com/research/context-rot · https://arxiv.org/abs/2505.06120 · https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html
**Author:** Nelson Liu et al. (Stanford) · Kelly Hong, Anton Troynikov (Chroma) · Gabriel Laban et al. (Salesforce) · Drew Breunig

- **Lost in the Middle**: multi-document QA shows a U-shaped curve by position. A relevant document in the middle can score below the closed-book baseline (GPT-3.5-Turbo: 56.1%). Where a memory lands in the prompt matters as much as whether it was retrieved.
- **Context Rot**: 18 models (GPT-4.1, Claude 4, Gemini 2.5, Qwen3, …) get less reliable as input grows, even on simple tasks. Near-perfect needle-in-a-haystack scores hide it.
- **Lost in Conversation**: across 15 LLMs and six generation tasks, multi-turn performance drops 39% on average versus the fully specified single-turn version. The decomposition: a small aptitude loss, a large reliability increase. Restating the task concisely recovers much of it.
- **How Long Contexts Fail** names four shapes: **poisoning** (a wrong fact enters and is repeated), **distraction** (irrelevant but lengthy content), **confusion** (unneeded tools/format), **clash** (two sources disagree).
- Lesson: "it fits in the window" is not a memory policy. More context can lower accuracy.

#### Source 19: HaluMem — hallucination is operation-level
**URL:** https://aclanthology.org/2026.emnlp-main.220/
**Author:** HaluMem (EMNLP 2026)

- The first operation-level benchmark for memory hallucination: **extraction**, **updating**, and **question answering** are scored separately, so an error can be attributed to a stage.
- Datasets are multi-turn human-AI interactions, HaluMem-Medium and HaluMem-Long: ~15k memory points, ~3.5k questions, 1.5k and 2.6k turns, contexts over 1M tokens.
- In the update stage, **omission** is the dominant error: over half of the failures are memories that should have been written or changed and were not.
- Lesson: end-to-end QA accuracy cannot tell you whether the model misread the memory or the memory never existed. Measure per operation.

#### Source 20: Poisoned and injected memory
**URL:** https://arxiv.org/abs/2407.12784 · https://proceedings.neurips.cc/paper_files/paper/2025/file/42a97bbd9844d2bf68596730af80bcdf-Paper-Conference.pdf · https://genai.owasp.org/llmrisk/llm042025-data-and-model-poisoning/
**Author:** Zhaorun Chen et al. (AgentPoison) · Shen Dong et al. (MINJA) · OWASP

- **AgentPoison**: an attacker edits the memory or knowledge base (e.g. a wiki page) and optimizes a trigger in embedding space. With a poison rate under 0.1%, attack success is ≥80%, and the poisoned record is retrieved for benign queries.
- **MINJA**: the attacker only queries the agent. An *indication prompt* plus *bridging steps* and progressive shortening get the agent to store malicious records itself; they are retrieved on the victim's later query.
- OWASP lists data and model poisoning as LLM04: poisoning can target pre-training, fine-tuning, or embeddings, and memory is an embedding store.
- Lesson: memory is an attack surface with persistence. A poisoned write survives the conversation that created it, so writes need provenance and validation, and retrieval needs trust levels.

#### Source 21: Cross-tenant leakage
**URL:** https://arxiv.org/abs/2610.04195
**Author:** MemLeak (2026)

- Agent memory is often multi-tenant, and semantic search does not respect tenant boundaries unless the index does.
- The study reports incidental cross-user leakage at 70–100% in its multi-tenant settings: a query from one user surfaces another user's memories because they are semantically close.
- Isolation has to be structural (per-tenant namespaces/physical separation), not a filter applied after the top-k.
- Lesson: for memory, "relevant" is not the same as "allowed". Authorization must run before or with retrieval, not after.

#### Source 22: Stale knowledge and drift
**URL:** https://aclanthology.org/2026.findings-acl.103.pdf · https://formation.dev/blog/embedding-model-upgrade-migration
**Author:** Temporal knowledge conflict study (ACL Findings 2026) · Formation

- When retrieved text conflicts with parametric knowledge, models often fall back on what they were trained on, and prompting them to consider "mutability" increases talk about change without improving accuracy.
- An embedding model upgrade is a **data migration**, not a rollout: mixing old and new embeddings leaves similarity scores without a consistent meaning. Re-embed everything, or keep namespaces separate.
- Document staleness (the source changed, the index did not) and model staleness (the embedder changed) are different bugs with different fixes.
- Lesson: memory has two clocks, the world's and the index's. Both drift.

---

## Where the four meet

The four sub-areas are one loop, and each feeds the others:

- **Retrieval sits inside the write path.** Mem0 retrieves the top-10 similar memories before deciding ADD/UPDATE/DELETE/NOOP; Generative Agents updates recency on access; MemoryBank increases `S` on recall. A write policy is only as good as the retrieval it uses to compare against.
- **Forgetting is both a write and a read parameter.** It is a write when a memory is invalidated, merged, or deleted (Zep, A-Mem evolution). It is a read parameter when it is decay, eviction, or a token budget (MemoryBank, MemGPT, RoleKV).
- **Failures compound.** A poisoned write is retrieved forever (AgentPoison). A good write buried in the middle is not used (Lost in the Middle). A stale fact that is never invalidated beats the fresh one (knowledge conflict). A summary that drops detail makes the store forget faster than it learns (ACE).
- **Evaluation has to match the operation.** End-to-end QA hides the cause; HaluMem scores extraction/update/QA separately, MemoryAgentBench scores four competencies, LongMemEval scores five abilities (information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention), and LoCoMo stresses very long dialogues (600 turns, 16K tokens, up to 32 sessions).

So a memory design is a set of policies, not a database choice: what to write, how to reconcile it, when to decay or invalidate it, how to retrieve it, and how to keep all of that safe and isolated.

## The single fact

**Retrieval can only return what the write policy stored, and the write policy is only judged through retrieval.** Most memory failures are write failures (duplicates, stale facts, omitted detail, poisoned entries) that retrieval then faithfully amplifies into the answer.

## Source list

1. Park et al., *Generative Agents: Interactive Simulacra of Human Behavior*, 2023. https://arxiv.org/abs/2304.03442
2. Packer et al., *MemGPT: Towards LLMs as Operating Systems*, 2023. https://arxiv.org/abs/2310.08560
3. Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*, 2023. https://arxiv.org/abs/2310.11511
4. Sarthi et al., *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval*, 2024. https://arxiv.org/abs/2401.18059
5. Edge et al., *From Local to Global: A GraphRAG Approach to Query-Focused Summarization*, 2024. https://arxiv.org/abs/2404.16130
6. Gutiérrez et al., *HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models*, 2024. https://arxiv.org/abs/2405.14831
7. Sumers et al., *Cognitive Architectures for Language Agents (CoALA)*, 2023. https://arxiv.org/abs/2309.02427
8. Zhang et al., *A Survey on the Memory Mechanism of Large Language Model-based Agents*, ACM TOIS, 2025. https://doi.org/10.1145/3748302
9. Chhikara et al., *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory*, 2025. https://arxiv.org/abs/2504.19413
10. Xu et al., *A-Mem: Agentic Memory for LLM Agents*, 2025. https://arxiv.org/abs/2502.12110
11. Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory*, 2025. https://arxiv.org/abs/2501.13956
12. Zhang et al., *Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models (ACE)*, 2025. https://arxiv.org/abs/2510.04618
13. Anthropic, *Effective context engineering for AI agents*, 2025. https://www.anthropic.com/research/effective-context-engineering-for-ai-agents
14. Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*, 2023. https://arxiv.org/abs/2303.11366
15. Wang et al., *Voyager: An Open-Ended Embodied Agent with Large Language Models*, 2023. https://arxiv.org/abs/2305.16291
16. Letta, *Context hierarchy* (docs). https://docs.letta.com/v1-sdk/memory/context-hierarchy
17. Anthropic, *Memory tool* (docs). https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool
18. OpenAI, *Sessions* (Agents SDK docs). https://openai.github.io/openai-agents-python/sessions/
19. Zhong et al., *MemoryBank: Enhancing Large Language Models with Long-Term Memory*, AAAI 2024. https://arxiv.org/abs/2305.10250
20. Hu et al., *Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions (MemoryAgentBench)*, 2025. https://arxiv.org/abs/2507.05257
21. Letta, *Sleep-time Compute*, 2025. https://www.letta.com/blog/sleep-time-compute/
22. Kristof et al., *Algorithms that forget: Machine unlearning and the right to erasure*, Computer Law & Security Review, 2023. https://doi.org/10.1016/j.clsr.2023.105885
23. OWASP, *LLM08:2025 Vector and Embedding Weaknesses*. https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses/
24. OWASP, *LLM04:2025 Data and Model Poisoning*. https://genai.owasp.org/llmrisk/llm042025-data-and-model-poisoning/
25. Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2024. https://arxiv.org/abs/2307.03172
26. Hong, Troynikov, *Context Rot: How Increasing Input Tokens Impacts LLM Performance*, Chroma, 2025. https://www.trychroma.com/research/context-rot
27. Laban et al., *LLMs Get Lost in Multi-Turn Conversation*, 2025. https://arxiv.org/abs/2505.06120
28. Breunig, *How Long Contexts Fail*, 2025. https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html
29. HaluMem, *Evaluating Hallucinations in Memory Systems of Agents*, EMNLP 2026. https://aclanthology.org/2026.emnlp-main.220/
30. Chen et al., *AgentPoison: Red-teaming LLM Agents via Poisoning Memory or Knowledge Bases*, NeurIPS 2024. https://arxiv.org/abs/2407.12784
31. Dong et al., *Memory Injection Attacks on LLM Agents via Query-Only Interaction (MINJA)*, NeurIPS 2025. https://proceedings.neurips.cc/paper_files/paper/2025/file/42a97bbd9844d2bf68596730af80bcdf-Paper-Conference.pdf
32. MemLeak, *Cross-User Semantic Leakage in Multi-Tenant AI Agent Memory*, 2026. https://arxiv.org/abs/2610.04195
33. *When Facts Change: Temporal Knowledge Conflict Resolution in LLMs*, ACL Findings 2026. https://aclanthology.org/2026.findings-acl.103.pdf
34. Formation, *Re-Embedding Migration: Upgrade RAG Indexes Safely*, 2026. https://formation.dev/blog/embedding-model-upgrade-migration
35. Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents (LoCoMo)*, ACL 2024. https://aclanthology.org/2024.acl-long.747/
36. RoleKV, *Role-Aware KV Cache Management*, EMNLP 2026. https://aclanthology.org/2026.emnlp-main.1982.pdf
