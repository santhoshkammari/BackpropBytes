# 503 — Context Engineering

**Part:** 10 Agents
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

An LLM sees nothing but its context: the tokens in the window at the moment of
sampling. An agent in a loop rewrites that window on every step — it appends the
model's action, the tool's result, the next instruction, the retrieved document,
the memory it chose to load. Context engineering is the set of decisions about
what is in that window, in what order, in what form, and what is deliberately
kept out of it.

Anthropic's definition (Sep 29 2025): *"the set of strategies for curating and
maintaining the optimal set of tokens (information) during LLM inference,
including all the other information that may land there outside of the prompts."*
Prompt engineering is the subset that writes and organizes instructions; context
engineering also owns tools, history, tool output, retrieval, memory and the
scratch space between turns.

Simon Willison's working definition of an agent is useful here: *"an LLM agent
runs tools in a loop to achieve a goal."* The loop is exactly what makes context
engineering a systems problem rather than a writing problem: every iteration
adds tokens, and nothing removes them unless you build that.

## Why context is a budget, not storage

A transformer lets every token attend to every other token, so `n` tokens make
`n²` pairwise relationships. Longer inputs are not just slower to process; they
spread a finite "attention budget" over more candidates. Anthropic compares this
to human working memory: every new token depletes the budget a little, so the
job is *"finding the smallest possible set of high-signal tokens that maximize
the likelihood of some desired outcome."* Position-encoding tricks let a model
accept sequences longer than it was trained on, but position understanding
degrades at the edge.

The empirical picture says the same thing. Chroma's *Context Rot* report
(Jul 14 2025) evaluated 18 LLMs, including GPT-4.1, Claude 4, Gemini 2.5 and
Qwen3, on controlled needle-in-a-haystack variants, a LongMemEval conversational
task and a repeated-word task. Models that score near-perfectly on classic NIAH
did not use their context uniformly: performance grew increasingly unreliable as
input length grew, and distractors and low lexical overlap between question and
needle made it worse. The task stayed simple on purpose, so length was the only
variable that changed.

Two older results frame the same failure:

- **Lost in the Middle** (Liu et al., 2023) tested multi-document QA and
  key-value retrieval while moving the relevant document through the input. The
  curve is U-shaped: best when the fact is at the beginning or the end, worst in
  the middle. Same fact, same length, different position.
- **RULER** (Hsieh et al., 2024) generalized NIAH into a configurable synthetic
  suite and showed that the *effective* context length of a model is much
  smaller than the advertised one. **NoLiMa** (Modarressi et al., 2025) removes
  the literal overlap between question and needle, and models that look solid on
  NIAH drop hard once they have to bridge meaning instead of matching strings.

The practical conclusion: "it fits in the window" is not an argument. A long
context is a hedge, not a plan.

<figure class="dg">
<svg viewBox="0 0 440 260" role="img" aria-label="U-shaped curve: accuracy is high when the relevant document is at the beginning or the end of the context and lowest when it sits in the middle.">
<defs><marker id="r503d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same fact, same length, only position moves</text>
<path class="ln" d="M45,40 V210 H410" marker-end="url(#r503d1)"/>
<text class="s m" transform="translate(18,130) rotate(-90)" text-anchor="middle">accuracy</text>
<path class="la" d="M55,68 C110,158 160,190 227,190 C296,190 345,150 400,66"/>
<text class="s" x="60" y="228">beginning</text>
<text class="s" x="227" y="228" text-anchor="middle">middle</text>
<text class="s" x="392" y="228" text-anchor="end">end</text>
<text class="s m" x="227" y="250" text-anchor="middle">position of the relevant document</text>
</svg>
<figcaption>Lost in the Middle: the model uses a fact best at the edges of the context and worst in the middle, even when the context length is fixed.</figcaption>
</figure>

## What actually sits in an agent's context

A typical coding or research agent carries, in rough order of stability:

1. **System prompt and instructions** — role, rules, output format.
2. **Tool definitions** — schemas for every callable function. They are part of
   the prefix on every turn, and they can be huge: Anthropic's MCP post notes
   that with thousands of tools an agent can burn hundreds of thousands of
   tokens before it even reads the request.
3. **Few-shot examples and memory** — past episodes, facts, skills.
4. **Conversation history** — user turns, assistant reasoning, actions.
5. **Tool results** — file contents, search hits, logs, stack traces. Usually
   the largest and most disposable tenant.
6. **Retrieved documents** and the current task state.
7. **The model's own scratchpad** — plans, notes, a todo list.

Everything in that list competes for the same budget, and only items 1–2 are
stable enough to cache.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="One context window drawn as a dashed column filled by system prompt and tools, history, tool results, memory and documents, with a small free space; notes mark the stable prefix, the part that grows every turn, and the part that outlives the window.">
<text class="h" x="20" y="26">One context window, many tenants</text>
<rect class="gr dash" x="26" y="44" width="138" height="212" rx="6"/>
<rect class="bxa" x="30" y="48" width="130" height="46" rx="4"/>
<text class="s" x="95" y="76" text-anchor="middle">system + tools</text>
<rect class="bx" x="30" y="94" width="130" height="44"/>
<text class="s" x="95" y="121" text-anchor="middle">history</text>
<rect class="bxw" x="30" y="138" width="130" height="50"/>
<text class="s" x="95" y="160" text-anchor="middle">tool results</text>
<text class="s" x="95" y="176" text-anchor="middle">(files, logs)</text>
<rect class="bxo" x="30" y="188" width="130" height="44"/>
<text class="s" x="95" y="215" text-anchor="middle">memory + docs</text>
<rect class="bx" x="30" y="232" width="130" height="20"/>
<text class="s m" x="95" y="246" text-anchor="middle">free</text>
<path class="ln" d="M164,71 H180"/>
<text class="s m" x="186" y="66">keep stable:</text>
<text class="s m" x="186" y="82">prefix cache</text>
<path class="ln" d="M164,163 H180"/>
<text class="s m" x="186" y="158">grows every turn</text>
<path class="ln" d="M164,210 H180"/>
<text class="s m" x="186" y="205">outlives the</text>
<text class="s m" x="186" y="221">window</text>
<text class="s m" x="186" y="262">every token spends</text>
<text class="s m" x="186" y="278">the same attention budget</text>
</svg>
<figcaption>The tenants of an agent context: a stable prefix worth caching, a part that grows every turn, and memory that outlives the window.</figcaption>
</figure>

## The four levers: write, select, compress, isolate

LangChain's taxonomy (Jul 2 2025) is the cleanest handle on the toolkit:

- **Write** — save information *outside* the window: a scratchpad, a file, a
  memory store.
- **Select** — pull the right information *into* the window: retrieval, memory
  lookup, few-shot choice.
- **Compress** — keep the meaning, drop the tokens: summarization, clearing
  stale tool results, prompt compression.
- **Isolate** — give part of the work its own window: subagents, sandboxes,
  code execution.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="The context window in the centre with four moves around it: write to notes or a todo file, select from retrieval or a repo map, compress by summarizing or clearing results, isolate into a subagent or code execution.">
<defs><marker id="r503d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="122" width="120" height="52" rx="6"/>
<text class="h" x="230" y="146" text-anchor="middle">context</text>
<text class="s" x="230" y="164" text-anchor="middle">window</text>
<rect class="bx" x="20" y="30" width="120" height="48" rx="6"/>
<text class="h" x="80" y="52" text-anchor="middle">write</text>
<text class="s m" x="80" y="68" text-anchor="middle">notes, todo.md</text>
<rect class="bx" x="320" y="30" width="120" height="48" rx="6"/>
<text class="h" x="380" y="52" text-anchor="middle">select</text>
<text class="s m" x="380" y="68" text-anchor="middle">retrieval, repo map</text>
<rect class="bx" x="20" y="222" width="120" height="48" rx="6"/>
<text class="h" x="80" y="244" text-anchor="middle">compress</text>
<text class="s m" x="80" y="260" text-anchor="middle">summarize, clear</text>
<rect class="bx" x="320" y="222" width="120" height="48" rx="6"/>
<text class="h" x="380" y="244" text-anchor="middle">isolate</text>
<text class="s m" x="380" y="260" text-anchor="middle">subagent, code</text>
<path class="ln" d="M170,132 L140,78" marker-end="url(#r503d3)"/>
<path class="ln" d="M320,78 L290,122" marker-end="url(#r503d3)"/>
<path class="ln" d="M170,164 L140,222" marker-end="url(#r503d3)"/>
<path class="ln" d="M290,164 L320,222" marker-end="url(#r503d3)"/>
</svg>
<figcaption>The four moves you can make on a context: write it out, select it in, compress it down, isolate it into another window.</figcaption>
</figure>

## Write: put it outside the window

The oldest trick is a notebook. Manus calls the file system *"the ultimate
context"*: unlimited in size, persistent, and directly operable by the agent, so
the model reads and writes files on demand instead of trying to hold everything
in the window.

Two details from the Manus post are worth copying:

- **Recitation beats storage.** On complex tasks Manus rewrites a `todo.md` file
  step by step. The point is not the file; it is that rewriting it puts the
  objectives at the *end* of the context, where attention is freshest, and keeps
  the plan from drifting.
- **Keep the errors.** It is tempting to clean up a failed action and retry.
  Manus argues the opposite: leaving the failure in context is how the model
  updates its beliefs, and error recovery is *"one of the clearest indicators of
  true agentic behavior."*

Anthropic's structured note-taking is the same idea in a long-running agent:
maintain a notes file across compactions so the plan and discovered facts
survive a context reset. The scratchpad is not decoration; it is memory with a
stable address.

## Select: pull in only what this step needs

Selection is the retrieval half of the problem. Two strategies dominate:

- **Pre-load** the relevant material before the model acts (classic RAG, a
  memory lookup, a few-shot pick).
- **Just-in-time**: keep lightweight identifiers in context (file paths, URLs,
  queries, schemas) and let the agent fetch the contents with tools when it
  needs them. Anthropic frames this as a bet on an agent's ability to use
  metadata the way a human uses a filing cabinet: know the address, open the
  drawer only when required.

Aider's repository map is a nice concrete case. Tree-sitter extracts classes,
functions and signatures from the whole repo; the map is ranked with a graph
algorithm over the file-dependency graph and cut to a token budget
(`--map-tokens`, default 1k). When no files are in the chat, Aider lets the map
grow so the model can still see the shape of the repo. That is selection with a
hard budget and a relevance score, not "dump the codebase".

Selection is also where memory becomes real. If an agent can write memories, it
must also be able to choose which ones to read back: episodic examples,
procedural instructions, semantic facts. The hard part is the choosing.

## Compress: keep the shape, drop the bytes

Compression is the lever that buys the most room with the least new
infrastructure:

- **Compaction** summarizes the conversation near the limit and restarts with
  the summary plus the most recent turns. Anthropic runs this in Claude Code;
  the summary is lossy, so raw artifacts should already live on disk.
- **Clearing tool results.** Anthropic's context management lets the harness
  automatically clear stale tool calls and results as the window fills. The
  numbers from their writeup: context editing alone improved performance by
  **29%**, memory plus context editing by **39%**, and in a 100-turn web search
  evaluation it cut token consumption by **84%** while letting runs finish that
  would otherwise have died of context exhaustion. The biggest win is not
  intelligence; it is not running out.
- **Prompt compression.** LLMLingua (Jiang et al., 2023) uses a small model to
  estimate token importance, a budget controller to hold the compression ratio,
  and an iterative token-level pass that keeps the text understandable to the
  target model. It is compression on the string itself, before the window.

The risk is shared by all three: the detail you delete is often the detail a
later turn needs. Keep the original in a file or a retrieval index, and put only
the summary in context.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A stack of turns growing downward, then an arrow to a small summary box and a box of the last three turns, with notes: append-only is cheap, the cut is lossy, and the cache restarts at the summary.">
<defs><marker id="r503d4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Compaction: trade detail for room</text>
<rect class="bx" x="20" y="40" width="210" height="24" rx="3"/>
<text class="s" x="32" y="57">turn 1</text>
<rect class="bx" x="20" y="68" width="210" height="24" rx="3"/>
<text class="s" x="32" y="85">turn 2</text>
<rect class="bxw" x="20" y="96" width="210" height="24" rx="3"/>
<text class="s" x="32" y="113">turn 3 + tool result</text>
<rect class="bxw" x="20" y="124" width="210" height="24" rx="3"/>
<text class="s" x="32" y="141">turn 4 + tool result</text>
<rect class="bxw" x="20" y="152" width="210" height="24" rx="3"/>
<text class="s" x="32" y="169">turn 5 + tool result</text>
<path class="ln" d="M125,182 V204" marker-end="url(#r503d4)"/>
<rect class="bxo" x="20" y="208" width="100" height="30" rx="4"/>
<text class="s" x="70" y="227" text-anchor="middle">summary</text>
<rect class="bxa" x="128" y="208" width="102" height="30" rx="4"/>
<text class="s" x="179" y="227" text-anchor="middle">last 3 turns</text>
<text class="s m" x="20" y="262">then turn 6 appends as usual</text>
<text class="s m" x="250" y="57">append-only:</text>
<text class="s m" x="250" y="73">cheap, cacheable</text>
<text class="s m" x="250" y="137">the cut is lossy:</text>
<text class="s m" x="250" y="153">keep raw files on disk</text>
<text class="s m" x="250" y="222">cache restarts</text>
<text class="s m" x="250" y="238">at the summary</text>
</svg>
<figcaption>Compaction summarizes the old turns and keeps the recent ones, so the loop can continue; the discarded detail should already be saved outside the window.</figcaption>
</figure>

## Isolate: give the mess its own window

If a sub-job would flood the main context with logs, search results or file
contents you will never reference again, run it in another context and return
only the summary. That is the whole idea behind subagents, and Claude Code's docs
state it plainly: the subagent does the work *"in its own context and returns
only the summary."*

Anthropic's multi-agent research system puts numbers on it: a lead agent with
subagents outperformed a single agent by **90.2%** on their internal research
eval, and token usage alone explained **80%** of the performance variance. The
bill is real too: agents use about **4×** the tokens of a chat and multi-agent
systems about **15×**. Isolation is not free; it trades tokens for focus and
parallelism.

Code execution is isolation for tool output. Instead of loading every MCP tool
definition and shuttling every intermediate result through the model, the agent
writes code that calls the tools in a sandbox. Anthropic's example went from
**150,000 tokens to 2,000** (a **98.7%** saving), and loops, conditionals and
error handling move into code where they belong.

The counterweight is Cognition's *Don't Build Multi-Agents* (Jun 12 2025): context
sharing across agents is hard, actions carry implicit decisions, and a
single-threaded agent with a full context often beats a flaky committee. The
principles are "share context" and "actions carry implicit decisions." Isolation
works when the boundary is clean and the returned summary is enough; it fails
when the subagent's decisions depend on context it never saw.

## KV cache: the economics of a stable prefix

The context is not just read; it is cached. Transformer inference keeps the
keys and values of the processed prefix, so an unchanged prefix skips recomputation
and is dramatically cheaper. Manus calls the KV-cache hit rate *"the single most
important metric for a production-stage AI agent,"* and gives the reason: average
input-to-output ratio is about **100:1**, so input dominates cost. With Claude
Sonnet at the time, cached input was **$0.30 per MTok** versus **$3** uncached, a
10× difference.

That turns context engineering into prefix engineering:

- **Append-only.** Never rewrite earlier turns; add to the end.
- **Stable prefix.** No timestamps or dynamic state in the system prompt, and
  deterministic serialization, or the cache dies at the first differing token.
- **Mask, don't remove.** When the action space grows, Manus keeps tool
  definitions in place and masks logits instead of editing the prefix mid-loop,
  because removing a tool invalidates everything after it.

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="Two requests over the same tokens: the first reuses the whole prefix from cache; in the second one token in turn 1 changed, so it and everything after it must be recomputed.">
<text class="s" x="20" y="30">request A</text>
<rect class="bxo" x="30" y="42" width="48" height="30" rx="3"/>
<rect class="bxo" x="84" y="42" width="48" height="30" rx="3"/>
<rect class="bxo" x="138" y="42" width="48" height="30" rx="3"/>
<rect class="bxo" x="192" y="42" width="48" height="30" rx="3"/>
<rect class="bxo" x="246" y="42" width="48" height="30" rx="3"/>
<rect class="bxo" x="300" y="42" width="48" height="30" rx="3"/>
<text class="s" x="54" y="61" text-anchor="middle">sys</text>
<text class="s" x="108" y="61" text-anchor="middle">sys</text>
<text class="s" x="162" y="61" text-anchor="middle">sys</text>
<text class="s" x="216" y="61" text-anchor="middle">turn 1</text>
<text class="s" x="270" y="61" text-anchor="middle">turn 2</text>
<text class="s" x="324" y="61" text-anchor="middle">result</text>
<text class="s ok" x="30" y="92">cache hit: the whole prefix is reused</text>
<text class="s" x="20" y="128">request B</text>
<rect class="bxo" x="30" y="140" width="48" height="30" rx="3"/>
<rect class="bxo" x="84" y="140" width="48" height="30" rx="3"/>
<rect class="bxo" x="138" y="140" width="48" height="30" rx="3"/>
<rect class="bxw" x="192" y="140" width="48" height="30" rx="3"/>
<rect class="bx" x="246" y="140" width="48" height="30" rx="3"/>
<rect class="bx" x="300" y="140" width="48" height="30" rx="3"/>
<text class="s" x="54" y="159" text-anchor="middle">sys</text>
<text class="s" x="108" y="159" text-anchor="middle">sys</text>
<text class="s" x="162" y="159" text-anchor="middle">sys</text>
<text class="s" x="216" y="159" text-anchor="middle">turn 1</text>
<text class="s" x="270" y="159" text-anchor="middle">turn 2</text>
<text class="s" x="324" y="159" text-anchor="middle">result</text>
<path class="ln dash" d="M186,32 V196"/>
<text class="s wa" x="190" y="126">edited token</text>
<path class="ln" d="M192,178 V188 H348 V178"/>
<text class="s" x="270" y="206" text-anchor="middle">recomputed on every call</text>
</svg>
<figcaption>Prompt caching keys on the prefix: one edited token in the middle invalidates it and everything after, so append-only contexts are the cheap ones.</figcaption>
</figure>

## Memory is context that outlives the window

Memory is the write/select pair applied across sessions rather than turns.
MemGPT (Packer et al., 2023) made the analogy explicit: virtual context
management with OS-style memory tiers, where the context window is RAM and
external storage is disk, and the model pages information in and out with
function calls. It edits its own memory, learns what to keep, and answers from a
small working set instead of a giant prompt.

The open questions are policies, not storage: what to write, when to promote a
fact to long-term memory, how to retrieve it, and how to forget. LongMemEval
(Wu et al., 2024) exists because these are measurable abilities across many
sessions, not one-shot recall. Agentic Context Engineering (Zhang et al., 2025)
takes the next step: instead of one monolithic prompt, keep an evolving
"playbook" that a generator uses, a reflector critiques, and a curator edits,
with a grow-and-refine rule so the playbook does not collapse into a short,
lossy summary. Context is treated as a thing you maintain, not a thing you write
once.

## How contexts fail

Drew Breunig's four failure modes are a good checklist:

- **Poisoning** — an error or hallucination enters the context and keeps being
  referenced.
- **Distraction** — the context gets so long that the model over-focuses on it
  and neglects what it learned in training.
- **Confusion** — superfluous information is used in a low-quality answer.
- **Clash** — new information or tools contradict what is already in the prompt.

The fixes map onto the four levers: prune, summarize, retrieve, isolate,
structure the output, and quarantine untrusted content.

## The rules that survived

1. Context is the product surface. The prompt is one input; the window is the
   system.
2. Curate, don't accumulate. Smallest set of high-signal tokens.
3. Keep the prefix stable and append. The cache is half the cost model.
4. Tool results are the first thing to clear and the first thing to isolate.
5. Compaction is lossy: save raw artifacts outside before you summarize.
6. A subagent is a context boundary, not a free worker.
7. Measure with evals. Long context is a hedge; the eval says whether it paid.

## Numbers worth remembering

| Claim | Number | Source |
|---|---|---|
| Models tested for context rot | 18 LLMs | Chroma, Jul 2025 |
| Cached vs uncached input (Claude Sonnet at the time) | $0.30 vs $3 per MTok (10×) | Manus |
| Input-to-output token ratio | ~100:1 | Manus |
| Context editing alone / with memory | +29% / +39% | Anthropic context management |
| Token cut in a 100-turn web search eval | 84% | Anthropic context management |
| Multi-agent vs single agent (research eval) | +90.2% | Anthropic multi-agent research |
| Token use, agents vs chat / multi-agent vs chat | ~4× / ~15× | Anthropic multi-agent research |
| MCP tool output via code execution | 150,000 → 2,000 tokens (98.7%) | Anthropic, code execution with MCP |
| Default repo-map budget | 1k tokens | Aider |

## Source list

- Anthropic, *Effective context engineering for AI agents* (Sep 29 2025) —
  https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- Anthropic, *Managing context on the Claude Developer Platform* (context
  editing, memory tool) — https://www.anthropic.com/news/context-management
- Anthropic, *How we built our multi-agent research system* (Jun 13 2025) —
  https://www.anthropic.com/engineering/multi-agent-research-system
- Anthropic, *Code execution with MCP* (Nov 4 2025) —
  https://www.anthropic.com/engineering/code-execution-with-mcp
- Anthropic, *Building effective agents* (Dec 19 2024) —
  https://www.anthropic.com/engineering/building-effective-agents
- Chroma, Hong, Troynikov, Huber, *Context Rot: How Increasing Input Tokens
  Impacts LLM Performance* (Jul 14 2025) — https://research.trychroma.com/context-rot
- Manus, *Context Engineering for AI Agents: Lessons from Building Manus*
  (Jul 18 2025) —
  https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- LangChain, *Context Engineering for Agents* (Jul 2 2025) —
  https://blog.langchain.com/context-engineering-for-agents/
- Cognition, Walden Yan, *Don't Build Multi-Agents* (Jun 12 2025) —
  https://cognition.ai/blog/dont-build-multi-agents
- Drew Breunig, *How Long Contexts Fail* (Jun 22 2025) and *How to Fix Your
  Context* (Jun 26 2025) —
  https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html
- Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*
  (2023) — https://arxiv.org/abs/2307.03172
- Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context
  Language Models?* (2024) — https://arxiv.org/abs/2404.06654
- Modarressi et al., *NoLiMa: Long-Context Evaluation Beyond Literal Matching*
  (2025) — https://arxiv.org/abs/2502.05167
- Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023) —
  https://arxiv.org/abs/2310.08560
- Jiang et al., *LLMLingua: Compressing Prompts for Accelerated Inference of
  Large Language Models* (2023) — https://arxiv.org/abs/2310.05736
- Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term
  Interactive Memory* (2024) — https://arxiv.org/abs/2410.10813
- Zhang et al., *Agentic Context Engineering: Evolving Contexts for
  Self-Improving Language Models* (2025) — https://arxiv.org/abs/2510.04618
- Mei et al., *A Survey of Context Engineering for Large Language Models*
  (2025) — https://arxiv.org/abs/2507.13334
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*
  (2022) — https://arxiv.org/abs/2210.03629
- Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*
  (2023) — https://arxiv.org/abs/2303.11366
- Madaan et al., *Self-Refine: Iterative Refinement with Self-Feedback*
  (2023) — https://arxiv.org/abs/2303.17651
- Aider, *Repository map* — https://aider.chat/docs/repomap.html
- Claude Code docs, *Create custom subagents* and *Explore the context window* —
  https://code.claude.com/docs/en/sub-agents
- Anthropic, *The "think" tool* (Mar 20 2025) and *Prompt caching* docs
