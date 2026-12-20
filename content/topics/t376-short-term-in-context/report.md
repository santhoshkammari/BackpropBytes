# 376 — Short-term (in-context) memory

**Part:** 10 Agents > Memory & Context > Short-term (in-context)
**Status:** done
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

An LLM agent has two kinds of memory. **Long-term memory** lives outside the model: files, databases, vector stores, notes. **Short-term memory** is everything the model can see *right now*: the tokens in its context window. It is the agent's desk, not its filing cabinet. The CoALA paper (Sumers, Yao, Narasimhan, Griffiths, 2023) gives the cleanest framing: a language agent has a **working memory** (the current context, holding the task, recent observations and intermediate reasoning) plus long-term stores for **episodic**, **semantic** and **procedural** knowledge (https://arxiv.org/abs/2309.02427).

Short-term memory matters because it is the only memory the model actually *reads*. Anything not in the context is invisible at inference time, no matter how well it is stored. But the context is a scarce resource:

- Attention is quadratic in sequence length: doubling tokens roughly quadruples the attention matrix, `(T, T)` per head.
- The **KV cache** grows linearly with tokens, `2 * layers * heads * head_dim * T` values per sequence, so long chats eat GPU memory.
- Quality does not stay flat as the window fills. "Lost in the Middle" (Liu et al., 2023) found a **U-shaped** curve: models use information at the start and end of the context well and the middle poorly. On multi-document QA, GPT-3.5-Turbo's accuracy in the middle can fall *below* its closed-book score (56.1%) even though the answer is in the context (https://arxiv.org/abs/2307.03172).
- Chroma's "Context Rot" report tested 18 models and found performance degrades as input length grows, on tasks that look simple (haystack retrieval, distractors), so a bigger window is not automatically a better memory.

So the design question of short-term memory is: **what do you keep, what do you drop, and when?**

## Short-term memory: the context window

The context is a fixed-size array of token slots. Each turn appends tokens (user message, tool results, model output) and the model attends over all of them. In a chat agent the context usually holds, in order: system prompt and instructions, a task or working state, a history of messages, tool definitions and results, and the current user turn.

The model itself is stateless between calls. Everything that feels like "memory" is the application re-sending text each turn. That is the key mental model: *short-term memory is a prompt manager's job, not the model's.* The Transformer architecture keeps no state between forward passes; the KV cache is an optimization inside one request, not memory across requests.

Two costs follow directly from the shape:
- **Latency and compute** grow with T (attention) and with the cache size (memory bandwidth).
- **Quality** can degrade with T, even before the window is full.

Practical ways to spend the window well:
1. Put the most important text at the edges (instruction first, question last) because of the U-shaped curve.
2. Keep tool outputs out of the window unless they are needed; they are usually the biggest and least useful part.
3. Measure the actual token count before sending, not after the model complains.

## Sliding windows

The simplest bounded memory is a **sliding window**: keep only the last W tokens. The oldest tokens fall out as new ones arrive.

**Transformer-XL** (Dai et al., 2019) was an early formal version: it processes text in segments and carries the previous segment's hidden states forward (segment-level recurrence), giving a longer effective context than the segment size without recomputing everything (https://arxiv.org/abs/1901.02860).

**Longformer** (Beltagy, Peters, Cohan, 2020) made attention windowed inside the model: each token attends locally to a window of neighbours, while a few **global** tokens (like `[CLS]`) attend to everything and everything attends to them. Cost drops from O(n²) to O(n·w) (https://arxiv.org/abs/2004.05150).

**Mistral 7B** (Jiang et al., 2023) applies sliding window attention (SWA) with a window W = 4096 in each of its 32 layers. Because information can hop window-by-window across layers, the theoretical attention span reaches about 131K tokens, while the KV cache stays bounded by W. The paper reports a **rolling buffer cache**: the cache is a ring of W entries and position i is stored at slot i mod W, so memory does not grow with the sequence. At 32k tokens that is an **8× reduction** in cache size versus full attention, and SWA roughly halves attention cost (with grouped-query attention) (https://arxiv.org/abs/2310.06825).

The catch, made famous by **StreamingLLM** (Xiao, Tian, Su, Han, Lewis, 2023): naively evicting old tokens destroys the model. Llama-2-13B with a pure sliding window (no early tokens) reaches a perplexity of **5158** on a book corpus; keeping just **4 initial tokens** drops it to **5.40** at a 1024-token cache. The explanation is **attention sinks**: softmax always needs somewhere to put leftover probability mass, and the first tokens absorb it. Drop them and the distribution breaks. StreamingLLM keeps the first few tokens plus a rolling recent window, so it runs on million-token streams with a fixed cache, though it does not help the model *recall* the middle (https://arxiv.org/abs/2309.17453).

Other ways to shrink what the window holds:
- **PagedAttention / vLLM** (Kwon et al., 2023): store the KV cache in fixed pages like OS virtual memory, cutting waste from over-reservation and reaching 2–4× throughput (https://arxiv.org/abs/2309.06180).
- **H2O** (Zhang et al., 2023): keep a small fraction of "heavy hitter" tokens (reported about 20%) plus recent tokens, dropping the rest of the cache.
- **Quantized / low-rank KV** and grouped-query attention (GQA) shrink each entry rather than the count.

## Working memory

**Working memory** is the part of the context that holds the *current task*: the goal, the plan, the facts gathered so far, the last observation, and the scratchpad. It is the agent's desk surface.

The term comes from cognitive psychology. Baddeley and Hitch (1974) proposed a multi-part model: a **central executive** that directs attention, a **phonological loop** and a **visuospatial sketchpad** for verbal and visual buffers, and later an **episodic buffer** that binds them. Miller (1956) famously said capacity is about **7 ± 2** chunks; Cowan (2001) argued the real limit is closer to **4 chunks**. The lesson that carries over to LLMs: capacity is small, and *chunking* (one meaningful unit instead of many raw items) is how you fit more in.

In LLM agents, working memory is realized as:
- **The scratchpad.** Nye et al. (2021) showed that letting a model write intermediate steps to a scratchpad improves multi-step computation; the same idea underlies chain-of-thought.
- **ReAct** (Yao et al., 2022): interleave **Reason** (thought), **Act** (tool call) and **Observe** (result) in the context, so each step is grounded in the last observation (https://arxiv.org/abs/2210.03629).
- **Reflexion** (Shinn et al., 2023): after a failed attempt, the agent writes a short self-reflection and stores it (episodic memory) for the next attempt, instead of retrying blindly (https://arxiv.org/abs/2303.11366).
- **Structured working state**: a short YAML/JSON block with `goal`, `done`, `next`, `facts`. It survives trimming because it is re-sent at the top, and it is cheap to summarize.

**MemGPT** (Packer et al., 2023) turns this into an operating-system design (https://arxiv.org/abs/2310.08560):
- **Main context** = system instructions + a writable "working context" + a FIFO queue of recent messages.
- When the queue is about **70%** full the agent gets a memory-pressure **warning**; at **100%** the system **flushes** evicted messages into recall storage, shrinking the queue back to about **50%**.
- Evicted text can be summarized recursively, and the agent can page data back in with function calls (`search`, `recall`, `append`, `core memory edit`).
On the deep memory retrieval task, GPT-4 went from **32.1%** accuracy with a plain long context to **92.5%** with MemGPT. The reason is not a bigger window but a *managed* one.

The practical rule: working memory should be **small, structured and current**. History is not working memory; the current state is.

## Conversation summarization

The other way to keep a long conversation inside a short window is to **compress the past into text**: replace old turns with a summary.

Forms, from simple to recursive:
- **Trimming / deletion.** Drop the oldest messages, or drop only specific kinds (old tool outputs, old reasoning blocks). LangChain/LangGraph's short-term memory does this through a **checkpointer** that saves the thread state, with helpers like `trim_messages`, `delete_messages` and `summarize_messages` (https://langchain-ai.github.io/langgraph/concepts/memory/).
- **Rolling summary.** Summarize messages older than a threshold, keep the summary plus recent turns verbatim, and regenerate the summary when it grows again.
- **Recursive summarization.** Wu et al. (2023) summarize in chunks, then summarize the summaries, so a dialogue of unbounded length collapses into a bounded memory; this is how a chatbot can stay coherent over very long chats (https://arxiv.org/abs/2308.15022).
- **Server-side compaction.** Anthropic's context management for the API lets you clear old tool results and old thinking blocks, or have the API compact the conversation automatically when it nears the limit (https://docs.anthropic.com/en/docs/build-with-claude/context-editing).
- **Agent SDK sessions.** The OpenAI Agents SDK `Session` object persists conversation history between runs automatically, so the developer does not rebuild the transcript every turn (https://openai.github.io/openai-agents-python/sessions/).

Compression is a trade, not a free lunch:
- Summaries lose detail. A number, a path or a name dropped from the summary is gone for good.
- Summarizing costs an extra model call and adds latency.
- The summary can drift or hallucinate, and the agent may then act on a false memory. Keep the raw transcript in long-term storage so you can re-read it.
- **Prompt compression** is a cousin: LLMLingua (Jiang et al., 2023) prunes low-information tokens with a small model and reports up to **20×** compression (https://arxiv.org/abs/2310.05736). ACON (2025) optimizes compression for agent histories and reports **26–54%** peak-token reduction while keeping **over 95%** of accuracy when the compressor is distilled against the agent's own failures (https://arxiv.org/abs/2510.00615).

A robust default for an agent: keep the system prompt and working state pinned, keep the last few turns verbatim, summarize the middle, delete stale tool output first, and archive everything else to long-term memory with a pointer the agent can search.

## Putting the four ideas together

| Tool | What it keeps | Cost | Main failure |
|---|---|---|---|
| Full context | everything | O(T²) compute, O(T) cache | overflow, "lost in the middle", context rot |
| Sliding window | last W tokens (+ sinks) | fixed cache | forgets the start; needs attention sinks |
| Working memory | task state, scratchpad | small | stale or unstructured state |
| Summarization | compressed past | one extra call | detail loss, drift |

They compose: a sliding window or compaction bounds the raw tokens, working memory keeps the task alive at the top, and summaries carry the gist of what was dropped. Long-term memory (topic 377) is where the dropped text goes so it can come back.

## Sources

- CoALA: Sumers et al., *Cognitive Architectures for Language Agents*, https://arxiv.org/abs/2309.02427
- Transformer-XL: Dai et al., https://arxiv.org/abs/1901.02860
- Longformer: Beltagy et al., https://arxiv.org/abs/2004.05150
- Mistral 7B: Jiang et al., https://arxiv.org/abs/2310.06825
- StreamingLLM: Xiao et al., https://arxiv.org/abs/2309.17453
- Lost in the Middle: Liu et al., https://arxiv.org/abs/2307.03172
- Context Rot: Chroma, https://research.trychroma.com/context-rot
- PagedAttention / vLLM: Kwon et al., https://arxiv.org/abs/2309.06180
- H2O: Zhang et al., https://arxiv.org/abs/2306.14048
- ReAct: Yao et al., https://arxiv.org/abs/2210.03629
- Reflexion: Shinn et al., https://arxiv.org/abs/2303.11366
- MemGPT: Packer et al., https://arxiv.org/abs/2310.08560
- Recursive summarization: Wu et al., https://arxiv.org/abs/2308.15022
- LLMLingua: Jiang et al., https://arxiv.org/abs/2310.05736
- ACON: https://arxiv.org/abs/2510.00615
- LangGraph memory: https://langchain-ai.github.io/langgraph/concepts/memory/
- Anthropic context editing: https://docs.anthropic.com/en/docs/build-with-claude/context-editing
- OpenAI Agents SDK sessions: https://openai.github.io/openai-agents-python/sessions/
- Baddeley & Hitch (1974), Miller (1956), Cowan (2001), Nye et al. (2021) scratchpads
