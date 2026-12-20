# 375 — State vs. Memory

**Part:** 10 Agents > Memory & Context > State vs. Memory

**Status:** done

**Started:** 2026-12-20

**Method:** Primary docs and papers first (CoALA, MemGPT, Letta, LangGraph, OpenAI, Anthropic, Temporal, OWASP, LongMemEval, LoCoMo, Zep), cross-checked against independent write-ups, then distilled.

## What we are looking at

Agents are built from three things that are easy to confuse: **context**, **state** and **memory**. The context is what one model call can see. The state is the current, authoritative record of the work. The memory is what survives the call and may be useful later.

The confusion is not academic. If a refund approval lives only in the chat transcript, a crash can refund twice. If a stale preference in a memory store is treated as permission, an agent can act for the wrong user. If a task queue is stored in a vector database, the agent can "remember" work it has not done. Getting the line right is what makes an agent resumable, auditable and safe.

Two working definitions, synthesized from the sources below:

- **State:** the current values the runtime needs to decide the next step. It is exact, typed, task- or thread-scoped, and owned by the system that can answer for it: the goal, the plan, the step, the pending tool call, approvals, counters, IDs, permissions, and the status of external effects.
- **Memory:** information retained from the past so that a future step can behave differently. It is usually extracted rather than copied, searched rather than read by key, and advisory rather than authoritative: user preferences, facts, past episodes, learned procedures.

A third term keeps the other two honest:

- **Context:** the slice of state plus retrieved memory plus instructions and tools that is assembled into one prompt. "Context is what the model sees. State is what the system knows. Memory is what the system intentionally retains" (aakashx: https://www.aakashx.com/blog/ai-agent-memory-vs-state/).

## The single core idea

**State answers "where am I?"; memory answers "what have I seen?"**

State is read to decide, and must be right. Memory is searched to inform, and may be wrong. A fact can move from memory into state when the agent acts on it, but it should never *be* state just because it was remembered.

The cleanest formal version is the POMDP belief state. In a partially observable process the agent never sees the true state; it keeps a belief `b_t = P(s_t | history)`, and that belief is a sufficient statistic for the whole history: two different histories that produce the same belief lead to the same optimal behaviour (MIT 6.832 notes: https://underactuated.mit.edu/belief.html). So a state is a compression of memory that is sufficient for the next decision. Memory is the history you keep because you do not yet know which part will matter.

This gives a practical test for any field in an agent:

1. **Must the next step be correct if this value is wrong?** Then it is state: put it in a typed, validated record.
2. **Would a wrong value only make the answer worse, not unsafe?** Then it can be memory: store it with provenance and retrieve it as evidence.
3. **Is it needed only to reconstruct what happened?** Then it is history or audit, not either.

## Three words, not two: context, state, memory

Ori Siegal separates the three from their origins: context comes from the model interface, state from systems programming ("the contents of a running process at a moment in time"), and memory from cognitive science by way of cognitive architectures (https://orisiegal.com/blog/context-memory-and-state).

| | Context | State | Memory |
|---|---|---|---|
| Question | What can the model see now? | Where is the work now? | What should survive? |
| Scope | One call | One task or thread | Cross-task, cross-session |
| Shape | Assembled prompt | Typed record / snapshot | Documents, facts, episodes, graph |
| Read path | Passed in | Exact key or checkpoint | Similarity, recency, importance |
| Written by | The runtime assembling it | Trusted code, validated transitions | Extraction policy, gated by code |
| If wrong | Bad answer | Broken workflow, lost or duplicated work | Bad belief, worse personalization |

The context window is none of the three: it is a number, the maximum tokens one call may contain. The same state can be rendered into many different contexts; the same memory can be retrieved into many different tasks.

## State: the agent's current situation

State is the agent's working situation: the goal it is pursuing, the plan it committed to, the tool call it is waiting on, the loop counter, the variables parsed from the last model response (Ori Siegal). It is not "what did the user tell me last month"; it is "what is true for this run right now."

The systems view adds durability. Temporal's docs separate **memory** (what the agent knows as part of its own system: context plus long-term memory) from **state** (the facts the agent relies on but does not own, each kept by the system that owns it) (https://docs.temporal.io/ai/featured/memory-state-stripe). State there includes:

- **Execution state:** where the work stands, which steps are done, what comes next. Temporal records it in Event History, outside the agent process, so a new worker can pick the work up.
- **Effect state:** whether an outside action, such as a refund, actually happened. Stripe owns that answer.
- **Authorization state:** may this agent act? The authorization system owns it.
- **Domain state:** the business facts. The application database owns it.

The ownership point is the sharp one: "Memory says what the agent believed; the owner's record says what happened." An agent that trusts a remembered "not refunded yet" can refund twice.

Echo Theory Labs pushes the same argument further: a conversation transcript is evidence, not a workflow ledger. It lists five layers that are easy to conflate: message history, model-visible context, application context, workflow state, and runtime checkpoint (https://echotheory.ai/blog/conversation-history-is-not-workflow-state). A transcript cannot say which approval applies to which pending action, which hold expired, or whether a provider acknowledged a request after the user disconnected. "Models and specialists may propose transitions; trusted application or runtime code" commits them.

## Memory: what survives the call

Memory is the machinery that lets information outlive a call: a store, a write step, a retrieval step, and a way to put the result back into context. A stored memory that nothing retrieves changes no answer. "Memory only affects behavior by becoming context" (Ori Siegal).

CoALA gives the standard functional split for language agents (Sumers et al., TMLR 2024: https://arxiv.org/abs/2309.02427):

- **Working memory:** active information for the current decision cycle: perceptual input, active knowledge, goals. CoALA is careful to call it "a data structure that persists across LLM calls"; the LLM input is synthesized from a *subset* of it.
- **Episodic memory:** experience from earlier decision cycles, retrievable as examples.
- **Semantic memory:** knowledge about the world and the agent itself.
- **Procedural memory:** how to act: LLM weights plus agent code.

The paper opens its memory section with the fact that makes all of this necessary: "Language models are stateless: they do not persist information across calls."

A later survey ("Memory in the Age of AI Agents", arXiv:2512.13564) reorganizes the same space by **forms** (token-level, parametric, latent), **functions** (factual, experiential, working) and **dynamics** (formation, evolution, retrieval). Its distinction between agent memory and RAG or context engineering is useful: RAG is a retrieval mechanism, context engineering is what goes into one call, memory is what the agent keeps and evolves across calls.

## Where the line blurs

The distinction is a design boundary, not a law of nature. Four honest overlaps:

1. **Working memory is state.** CoALA calls the scratchpad memory; a systems engineer calls it state. Both are right: it is a task-scoped data structure that persists across calls. "Working memory" names its cognitive role; "state" names its engineering role.
2. **Conversation history is both.** For a thread, the message list is the state a checkpointer persists. For the agent, the same list is episodic memory that may be searched later. LangGraph makes the split explicit: checkpointers persist thread state, stores persist cross-thread memory (https://docs.langchain.com/oss/python/langgraph/persistence).
3. **Pinned memory blocks are state-like memory.** Letta's memory blocks are "structured sections of the agent's context window that persist across all interactions", always visible, no retrieval needed, with a label, description, value and limit (https://docs.letta.com/v1-sdk/memory/memory-blocks). They are memory because the agent learned them over time; they are state because every prompt reads them exactly.
4. **The KV cache is state, not memory.** It is the inference engine's saved computation for a prefix. It dies with the request; it is not recallable knowledge. MemGPT's OS analogy is about a different hierarchy: the context window is RAM and external storage is disk.

So the words name ends of a spectrum:

- Exact, small, authoritative, task-scoped → **state**.
- Approximate, large, advisory, cross-task → **memory**.

## A layered stack

A production agent usually has all of these layers at once. The useful question for each is not "state or memory?" but "who owns it, how long does it live, and who may write it?"

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Six layers of an agent's information stack. Model weights at the bottom are fixed parametric memory. Above them, long-term memory stores facts and episodes across tasks. Above that, durable workflow state records execution and external effects. Above that, session history holds the thread's messages. Above that, working state holds the current plan and tool call. At the top, the context window is the slice assembled for one model call.">
<defs><marker id="p375sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Layers, and who owns each</text>
<rect class="bx" x="20" y="36" width="300" height="36" rx="5"/><text class="s" x="30" y="59">Context window: assembled for one call</text>
<text class="s m" x="470" y="59" text-anchor="end">runtime</text>
<rect class="bxa" x="20" y="84" width="300" height="36" rx="5"/><text class="s" x="30" y="107">Working state: plan, step, tool call</text>
<text class="s m" x="470" y="107" text-anchor="end">agent loop</text>
<rect class="bx" x="20" y="132" width="300" height="36" rx="5"/><text class="s" x="30" y="155">Session history: messages in a thread</text>
<text class="s m" x="470" y="155" text-anchor="end">checkpointer</text>
<rect class="bxo" x="20" y="180" width="300" height="36" rx="5"/><text class="s" x="30" y="203">Workflow state: steps, approvals, effects</text>
<text class="s m" x="470" y="203" text-anchor="end">durable runtime</text>
<rect class="bxa" x="20" y="228" width="300" height="36" rx="5"/><text class="s" x="30" y="251">Long-term memory: facts, episodes, skills</text>
<text class="s m" x="470" y="251" text-anchor="end">memory service</text>
<rect class="bx" x="20" y="276" width="300" height="36" rx="5"/><text class="s" x="30" y="299">Model weights: parametric memory</text>
<text class="s m" x="470" y="299" text-anchor="end">model</text>
<path class="ln dash" d="M330,54 H360 M330,102 H360 M330,150 H360 M330,198 H360 M330,246 H360 M330,294 H360"/>
</svg>
<figcaption>Each layer answers a different question. The top layer is per call; the bottom layer is fixed. Only the middle layers are editable at runtime.</figcaption>
</figure>

Compare this with the five-layer vocabulary from Echo Theory Labs: message history, model-visible context, application context, workflow state, runtime checkpoint. The stack above adds the memory service and the model itself.

## Properties that separate them

| Property | State | Memory |
|---|---|---|
| Source of truth | Yes, for the current task | No, evidence only |
| Shape | Schema, enum, ID, counter, snapshot | Text, embedding, fact triple, episode, graph |
| Read | By key or by thread | By relevance, recency, importance |
| Write | Deterministic transition, validated | Extraction, consolidation, policy-gated |
| Lifetime | Task or thread; until completion | Days to forever; until expired |
| Who may write | Trusted code; model proposes | Memory policy; code commits |
| Cost of a wrong value | Wrong or duplicated work | Worse answer, bad personalization |
| Audit | Replay the transitions | Inspect provenance and versions |
| Access control | Per task, per tenant | Per user, per tenant, per agent |

The write column is the most important. State changes should be deterministic: given the same state and the same event, the same next state. Memory changes are judgment calls: an LLM decides that "the user seemed frustrated" is worth keeping. A memory write that is not gated by code is a write path you do not control (OWASP ASI06 guidance: https://genai.owasp.org/2026/05/13/memory-is-a-feature-it-is-also-an-attack-surface/).

## How state and memory feed each other

The cycle has four moves:

1. **Project:** render the relevant state into the prompt (goal, step, pending approval).
2. **Retrieve:** search memory for facts that might change the decision; insert the top matches as evidence with provenance.
3. **Act:** the model proposes an action or a state transition.
4. **Commit:** code validates the transition, updates state, and may extract a memory from the outcome.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="State and memory both feed the context for a model call. The model proposes an action. Trusted code commits the action into the next state, and a memory policy may extract a lesson from the outcome into long-term memory. Memory is retrieved back into context on later calls.">
<defs><marker id="p375fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One step: project, retrieve, act, commit</text>
<rect class="bxa" x="20" y="44" width="150" height="44" rx="6"/><text x="95" y="63" text-anchor="middle">State</text><text class="s m" x="95" y="80" text-anchor="middle">now, exact, owned</text>
<rect class="bxo" x="310" y="44" width="150" height="44" rx="6"/><text x="385" y="63" text-anchor="middle">Memory</text><text class="s m" x="385" y="80" text-anchor="middle">past, searched</text>
<rect class="bx" x="150" y="118" width="180" height="44" rx="6"/><text x="240" y="137" text-anchor="middle">Context</text><text class="s m" x="240" y="154" text-anchor="middle">one prompt</text>
<rect class="bxw" x="150" y="192" width="180" height="40" rx="6"/><text x="240" y="217" text-anchor="middle">Model proposes action</text>
<path class="la" d="M95,88 V118 H148" marker-end="url(#p375fa)"/>
<path class="lo" d="M385,88 V118 H332" marker-end="url(#p375fa)"/>
<path class="ln" d="M240,162 V190" marker-end="url(#p375fa)"/>
<path class="la" d="M200,232 V112 M180,232 H200"/>
<text class="s ac" x="70" y="236">code commits state</text>
<path class="lo" d="M300,232 V112 M300,232 H320" marker-end="url(#p375fa)"/>
<text class="s ok" x="326" y="236">policy may write memory</text>
</svg>
<figcaption>The model never writes state directly: it proposes, and code commits. Memory writes go through a policy, and memory only matters when it is retrieved into context.</figcaption>
</figure>

The reverse direction matters too: **state can be summarized into memory**, and **memory can be promoted into state**. Compaction is the first: a long conversation (state) is summarized so the agent can continue (Anthropic: https://www.anthropic.com/research/effective-context-engineering-for-ai-agents). A decision to trust a retrieved preference for the rest of a task is the second.

## Event sourcing: memory is the log, state is the fold

Classic event sourcing describes the same relationship outside agents. Store every change as an immutable event in an append-only log; derive current state by replaying the events (Fowler, 2005: https://martinfowler.com/eaaDev/EventSourcing.html). Snapshots are an optimization, not a replacement: "The eventstream remains the source of truth, and you can regenerate snapshots from it at any time" (Microsoft Azure Architecture Center: https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing).

For agents this gives a clean implementation pattern:

- The event log (messages, tool calls, results, approvals) is memory: complete, append-only, replayable.
- The current state is a fold over the log: queue position, step, pending approval, balances.
- A snapshot is a cached state for fast resume, never the only copy.

It also explains a common bug: teams keep the transcript and call it state. The transcript is the log, but a log is not a state machine until someone defines the fold. A model re-reading the prose is a *heuristic* fold: another model, prompt or context window can reconstruct a different state. That is fine for conversation repair and unacceptable for whether a payment happened.

## Numbers worth knowing

- CoALA's working memory is a data structure that **persists across LLM calls**, not the context window itself (arXiv:2309.02427).
- MemGPT splits the prompt into system instructions, a FIFO conversation queue and a writable working context; it warns the model at a token threshold (for example 70% of the window) and flushes at 100%, keeping evicted messages in recall storage (arXiv:2310.08560).
- Letta recommends keeping memory blocks under about **50k characters** and **20 blocks** per agent; archival memory is unlimited in count but searched on demand (https://docs.letta.com/v1-sdk/memory/context-hierarchy).
- LongMemEval: **500** questions, histories of about **115k** tokens (up to 1.5M), and a **30%** accuracy drop for chat assistants and long-context LLMs on sustained interactions (https://arxiv.org/abs/2410.10813).
- LoCoMo: conversations of about **600 turns / 16k tokens** over up to **32 sessions**; humans scored **87.9** on QA where GPT-4-turbo scored **32.4** (https://arxiv.org/abs/2402.17753).
- Zep on LongMemEval_s with GPT-4o: **71.2%** versus **60.2%** for full-context, while sending about **1.6k** context tokens instead of **115k** (https://arxiv.org/abs/2501.13956).
- Human working memory holds roughly **3–4 chunks**, not the folk "7 ± 2" (Cowan: https://pmc.ncbi.nlm.nih.gov/articles/PMC2657600/).

## Failure modes when you mix them

1. **Transcript as state.** Approvals, holds and external effects are inferred from prose. A crash loses the position, or a replay sends the refund twice (Echo Theory; Temporal).
2. **Memory as permission.** A memory entry says "this user is an admin" and a tool trusts it. Memory is data about the user, never a permission (OWASP ASI06).
3. **Stale memory as fact.** The user changed preferences or the world moved on. Without invalidation, the agent keeps acting on an old belief ("world drift": https://aclanthology.org/2026.emnlp-main.2422.pdf).
4. **Memory poisoning.** Attacker text reaches a memory store through a tool result, email or web page and persists into later sessions. OWASP lists Memory & Context Poisoning as ASI06; MemoryTrap in Claude Code reached persistent memory, hooks and the system prompt before v2.1.50 removed user memories from the system prompt. PoisonedRAG reported a 90% attack success rate with five malicious texts in a knowledge base of millions; AgentPoison reported over 80%; MINJA over 95% with query-only interaction (OWASP write-ups: https://softwaresecurity.com/domains/ai-emerging/agent-security/agent-memory-poisoning/).
5. **Unbounded memory.** Everything is stored, retrieval precision falls, and the context fills with near-duplicates. Forgetting and consolidation are not optional (OBLIVION: https://aclanthology.org/2026.emnlp-main.2422.pdf).
6. **Memory that is never written.** The agent solves the same problem five times and learns nothing. A write policy is as important as a read policy.
7. **Cross-tenant leakage.** One shared memory store and a loose namespace filter. Scope every entry by tenant and user, and filter inside the query (OWASP).
8. **In-memory checkpoints.** `InMemorySaver` loses every checkpoint on restart; production needs Postgres or SQLite (LangGraph docs).

## Design rules

1. **Give state a schema and an owner.** If no system can answer "is this true?", it is memory, not state.
2. **Let the model propose; let code commit.** State transitions are validated in code. Memory writes pass a gate that records source, scope and kind.
3. **Keep memory as data.** Quote it with provenance; never splice it into the system prompt as instructions, and never let authority depend on it.
4. **One source of truth per fact.** Reconcile copies against the owner's record; use idempotency keys for external effects.
5. **Separate the stores.** Different lifecycles, access control and backup policies for state, memory and audit.
6. **Checkpoint execution, not just chat.** Resume from a durable workflow record, not from the last assistant message.
7. **Make memory inspectable.** Provenance, versioning, expiry, rollback, and a user-facing "what do you remember about me?".
8. **Scope by tenant, user and session.** Filter on read, not after.
9. **Decide what not to remember.** Write policy, consolidation and forgetting are part of the design.
10. **Test the crash and the poisoned memory.** Kill the process mid-task and check resume; plant a false fact and check that it cannot become permission.

## What frameworks do

| System | State | Memory |
|---|---|---|
| LangGraph | Graph state + checkpointer, thread-scoped | Store, namespaced key-value, cross-thread |
| Letta / MemGPT | Memory blocks pinned in context, plus conversation | Recall (history) and archival (vector search) |
| OpenAI Agents SDK | `RunState` for interrupts/resume; session history | `Session` stores conversation items; server-side `conversation_id` / `previous_response_id` |
| Anthropic API | Stateless Messages API; caller resends history | Memory tool (client-side files), compaction, context editing |
| Temporal | Event History is execution state; activities own effects | External memory stores; not the workflow record |
| Zep / Graphiti | Current facts as graph edges (valid / invalid) | Episodic + semantic + community subgraphs, bi-temporal |

The pattern in every row is the same: an exact record for the work, an approximate store for the knowledge, and an explicit policy for moving between them.

## Recall

1. What is the difference between state and memory in one sentence?
2. Why is a conversation transcript not workflow state?
3. What does the POMDP belief state have to do with memory?
4. Name three failure modes caused by treating memory as state.
5. Why are snapshots not the source of truth in event sourcing?

<details><summary>Answers</summary>

1. State is what the system must know now to decide the next step; memory is what it keeps from the past because it may help later.
2. It records what was said, not which tasks are active, which approvals apply, or whether an external effect committed; a model would have to infer those, and different models can infer differently.
3. The belief is a sufficient statistic of the history: a state compressed from memory that loses nothing relevant for the next decision.
4. Transcript as state (lost or duplicated work), memory as permission (privilege escalation), stale memory (wrong facts), memory poisoning (persistent injected instructions), cross-tenant leakage.
5. They are a cache of the fold: the event stream is authoritative and a snapshot can always be regenerated, so a stale or incompatible snapshot must never be the only copy.

</details>

## Sources

- Sumers, Yao, Narasimhan, Griffiths. *Cognitive Architectures for Language Agents.* TMLR 2024. https://arxiv.org/abs/2309.02427
- Packer et al. *MemGPT: Towards LLMs as Operating Systems.* 2023. https://arxiv.org/abs/2310.08560
- Letta docs. *Memory blocks*, *Archival memory*, *Context hierarchy.* https://docs.letta.com
- LangChain docs. *Persistence*, *Stores*, *Checkpointers.* https://docs.langchain.com/oss/python/langgraph/persistence
- OpenAI. *Conversation state* and Agents SDK *Sessions.* https://developers.openai.com/api/docs/guides/conversation-state, https://openai.github.io/openai-agents-python/sessions/
- Anthropic. *Effective context engineering for AI agents.* 2025. https://www.anthropic.com/research/effective-context-engineering-for-ai-agents
- Temporal. *Agent memory and state.* https://docs.temporal.io/ai/featured/memory-state-stripe
- Echo Theory Labs. *Conversation history is not workflow state.* https://echotheory.ai/blog/conversation-history-is-not-workflow-state
- Ori Siegal. *Context, memory, and state: three words for three different things.* https://orisiegal.com/blog/context-memory-and-state
- aakashx. *AI Agent Memory vs State.* https://www.aakashx.com/blog/ai-agent-memory-vs-state/
- OWASP. *Memory Is a Feature. It Is Also an Attack Surface* (ASI06). https://genai.owasp.org/2026/05/13/memory-is-a-feature-it-is-also-an-attack-surface/
- Maharana et al. *Evaluating Very Long-Term Conversational Memory of LLM Agents* (LoCoMo). ACL 2024. https://arxiv.org/abs/2402.17753
- Wu et al. *LongMemEval.* ICLR 2025. https://arxiv.org/abs/2410.10813
- Rasmussen et al. *Zep: A Temporal Knowledge Graph Architecture for Agent Memory.* 2025. https://arxiv.org/abs/2501.13956
- *Memory in the Age of AI Agents: A Survey.* 2025. https://arxiv.org/abs/2512.13564
- Cowan. *What are the differences between long-term, short-term, and working memory?* https://pmc.ncbi.nlm.nih.gov/articles/PMC2657600/
- Fowler. *Event Sourcing.* 2005. https://martinfowler.com/eaaDev/EventSourcing.html
- Microsoft. *Event Sourcing pattern.* https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing
- Corkill. *Blackboard Systems.* http://mas.cs.umass.edu/Documents/Corkill/ai-expert.pdf
