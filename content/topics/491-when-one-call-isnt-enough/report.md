# 491 — When One Call Isn’t Enough

**Part:** 12 MLOps > LLMOps — Engineering with Foundation Models
**Status:** done
**Started:** 2026-12-22
**Method:** Long read → primary sources → notes → report

## What we are looking at

One API call is a function: text in, text out. A **compound AI system** is what you get when that function is no longer enough and you build a small program around it: several model calls, a retriever, tools, code, checks, and control logic that decides what runs next.

This is the hinge topic of the LLMOps section. Topic 490 ends with a working single call. This topic explains why production systems stop being single calls, what the extra pieces buy, and what they cost. Topics 492–497 then take the pieces one at a time: prompts, evaluation, caching, gateways and routers, fine-tuning vs. prompting vs. RAG, and the production assembly.

The key move is a change of unit. You stop asking “is this model good?” and start asking “is this *system* good, at what cost, with what failure modes, and which component is responsible when it is wrong?”

## The definition

The canonical definition comes from the Berkeley AI Research (BAIR) blog post by Zaharia, Khattab, Chen, Davis, Miller, Potts, Zou, Carbin, Frankle, Rao and Ghodsi, published 18 February 2024:

> “We define a Compound AI System as a system that tackles AI tasks using multiple interacting components, including multiple calls to models, retrievers, or external tools. In contrast, an AI Model is simply a statistical model, e.g., a Transformer that predicts the next token in text.”
> — https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/

The Databricks glossary gives the engineering-facing version: compound AI systems are “architectures combining multiple AI components — language models, retrieval systems, tools, and guardrails — to solve complex problems with improved reliability” (https://www.databricks.com/glossary/compound-ai-systems).

Three consequences of that definition:

1. **The boundary is the task, not the model.** A RAG app with a retriever and one LLM is already compound. So is a coding agent with a shell, a test runner and a loop. A chatbot that only forwards text to one model is not.
2. **Interaction is the point.** The components are not a bag; they pass data, constrain each other, and can verify each other. A retriever changes what the LLM sees; a verifier changes whether the answer ships; a router changes which model runs at all.
3. **The system is software.** It has versions, tests, traces, budgets, permissions, and incidents. That is why it belongs in LLMOps and not only in model research.

The agent vocabulary around this is still loose. Anthropic draws the most useful line: **workflows** are “systems where LLMs and tools are orchestrated through predefined code paths,” while **agents** are “systems where LLMs dynamically direct their own processes and tool usage” (https://www.anthropic.com/engineering/building-effective-agents). OpenAI’s practical guide uses a simpler decomposition: an agent is a model plus tools plus instructions (https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf). Both descriptions fit under the compound-system umbrella; the difference is *who chooses the next step*, the programmer or the model.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Left: an AI model is one statistical model, a Transformer doing next-token prediction, that outputs text. Right: a compound AI system is a larger box holding model calls, a retriever, tools, code, data and a verifier, with a task going in and an answer coming out.">
<defs><marker id="r491a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r491a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">The unit of design moves from model to system</text>
<text class="s m" x="16" y="46">AI model</text>
<rect class="bx" x="16" y="56" width="190" height="74" rx="8"/>
<text x="111" y="84" text-anchor="middle">Transformer</text>
<text class="s m" x="111" y="106" text-anchor="middle">next-token prediction</text>
<path class="ln" d="M111,130 V150" marker-end="url(#r491a1)"/>
<rect class="bx" x="41" y="152" width="140" height="34" rx="6"/>
<text class="s" x="111" y="174" text-anchor="middle">text out</text>
<line class="gr" x1="236" y1="40" x2="236" y2="240"/>
<text class="s m" x="260" y="46">Compound AI system</text>
<text class="s" x="362" y="40" text-anchor="middle">task</text>
<path class="ln" d="M362,44 V54" marker-end="url(#r491a1)"/>
<rect class="bx dash" x="260" y="56" width="204" height="158" rx="8"/>
<rect class="bxa" x="270" y="66" width="86" height="34" rx="5"/><text class="s" x="313" y="88" text-anchor="middle">model calls</text>
<rect class="bxa" x="366" y="66" width="88" height="34" rx="5"/><text class="s" x="410" y="88" text-anchor="middle">retriever</text>
<rect class="bx" x="270" y="108" width="86" height="34" rx="5"/><text class="s" x="313" y="130" text-anchor="middle">tools</text>
<rect class="bx" x="366" y="108" width="88" height="34" rx="5"/><text class="s" x="410" y="130" text-anchor="middle">code</text>
<rect class="bx" x="270" y="150" width="86" height="34" rx="5"/><text class="s" x="313" y="172" text-anchor="middle">data</text>
<rect class="bxo" x="366" y="150" width="88" height="34" rx="5"/><text class="s" x="410" y="172" text-anchor="middle">verifier</text>
<path class="lo" d="M362,214 V224" marker-end="url(#r491a2)"/>
<text class="s ok" x="362" y="240" text-anchor="middle">answer</text>
<text class="s m" x="16" y="258">same model inside; what you version, evaluate and operate changes</text>
</svg>
<figcaption>An AI model is one statistical model. A compound system is a program of components around it, and the program is what you engineer.</figcaption>
</figure>

## Why one call stops being enough

The BAIR post gives four reasons a compound system can beat a better model (https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/):

1. **Some tasks are easier to improve via system design.** Scaling has diminishing returns for a given application. If a model solves coding problems 30% of the time, tripling training might reach 35% — still not enough to win a contest. Sampling many solutions, executing them and filtering can reach much higher with today’s model. System iteration is also faster than waiting for a training run.
2. **Systems can be dynamic.** A model’s knowledge is fixed at training time. Retrieval adds current or private data; access-control logic can restrict what a user is allowed to see; tools can reach live systems.
3. **Control and trust are easier with systems.** You can filter outputs, require citations, check facts, and constrain formats in code around the model. A model alone is hard to guarantee anything about.
4. **Performance goals vary.** Some products need the cheapest useful answer (inline code completion), others would happily pay more for a correct legal opinion. A system can allocate budget differently per request; a single model has one price and one quality.

To those I would add the two pressures that show up in every production pipeline:

5. **Context is finite and unevenly used.** Even long-context models do not use the middle of a long input well: Liu et al. find accuracy is highest when the relevant information is at the beginning or end and degrades in the middle (“Lost in the Middle,” TACL 2023, https://arxiv.org/abs/2307.03172). So “just put everything in the prompt” fails on both length and placement. Retrieval and ranking are how you choose *what* fills the context.
6. **Reliability is not a model property.** A system that retries, verifies, routes, or falls back can be far more reliable than any single sample. A system that chains ten fragile steps can be far less reliable than one call. Which way it goes depends on how you compose.

## The design space

The BAIR post’s examples show how wide “compound” is (table adapted from the post):

| System | Components | What the composition buys |
|---|---|---|
| AlphaCode 2 | fine-tuned LLMs for sampling and scoring, code execution, clustering | generates up to 1 million candidate solutions, then filters and scores them; matches the 85th percentile of humans on coding contests |
| AlphaGeometry | fine-tuned LLM + symbolic math engine | the LLM suggests constructions, the symbolic engine checks what follows; between silver and gold IMO medalists on a timed test |
| Medprompt | GPT-4 + nearest-neighbour search over correct examples + generated chain-of-thought + multiple samples and ensembling | beats specialized medical models with simpler prompting |
| Gemini on MMLU | Gemini + custom inference logic (CoT@32) | samples 32 chain-of-thought answers and takes the top choice if enough agree; 90.04% MMLU vs 86.4% for GPT-4 5-shot and 83.7% for Gemini 5-shot |
| ChatGPT Plus | LLM + browsing + code interpreter + image generation | the model decides when to call each tool |
| RAG / ORQA / Bing | LLM + retrieval system | grounds generation in documents the model never memorized |

Two facts from that post are worth keeping:

- Databricks colleagues found **60% of LLM applications use some form of RAG and 30% use multi-step chains** (as reported in the BAIR post, Feb 2024). Even the “simple” production app is usually compound.
- The **control logic** question is open: should the flow be Python that calls an LLM, or an LLM that decides what to call? Most mature systems answer “both” — a deterministic skeleton with model-driven decisions inside bounded steps.

### The pattern ladder

The site’s long read in this section (“AI Engineering with Foundation Models,” `content/book/ch15/08-ai-engineering-with-foundation-models.md`) lays out five patterns from simple to complex. Anthropic’s workflow taxonomy fills in the middle of the same ladder:

| Pattern | What it adds | Typical use | New failure |
|---|---|---|---|
| Single call | nothing | classification, extraction, rewriting where the model already knows enough | wrong or made-up answer |
| RAG | a retriever before generation | private, current or user-specific knowledge | retrieved the wrong document; ignored the right one |
| Prompt chain | a sequence of focused calls | decompose a task: classify → retrieve → generate → format | errors propagate; latency adds up |
| Routing | a classifier picks a model or path | cheap model for easy inputs, strong model for hard ones | misrouted request; router cost |
| Parallelization | independent calls, then aggregate | sectioning (different aspects) or voting (same task, several samples) | aggregation can be wrong even when one branch is right |
| Orchestrator–workers | a planner spawns subtasks | coding across many files, research over many sources | planner errors; duplicated or missing work |
| Evaluator–optimizer | a generator plus a critic in a loop | translation, complex search, refinement with clear criteria | critic is wrong or loop never ends |
| Tool use | the model calls functions in the world | calculators, SQL, APIs, code execution | bad arguments; side effects; injection through tool output |
| Agent loop | the model chooses the next step | open-ended tasks with an unpredictable path | loops, compounding errors, runaway cost |

Anthropic’s advice matches the BAIR advice: “find the simplest solution possible, and only increase complexity when needed.” Agentic systems “often trade latency and cost for better task performance.” The patterns are not maturity levels. They are tools with prices.

## Anatomy of one system: AskAcme

The long read’s running example is AskAcme, an internal assistant at a fictional Acme Corp. Version 0 is one call with a system prompt. Version 1 adds retrieval. The production version is a pipeline. Stripped to its stages:

```
question
  → input safety        reject harmful or off-topic requests
  → classify            HR / IT / Legal / general
  → cache check         exact or semantic hit?
  → retrieve            top-k documents
  → rerank              reorder by relevance to the question
  → route               cheap, strong, or backup model
  → generate            answer from context
  → verify              are the claims supported by the docs?
  → output safety      screen the answer
  → cache store
  → answer
```

The useful way to read that pipeline is not “here are nine boxes” but “each box is a bet about where the next error will come from.” For each stage:

| Stage | What it buys | What it costs | How it fails |
|---|---|---|---|
| input safety | stops abuse and scope creep | a classifier call, false rejects | over-blocks legitimate questions |
| classify | lets later stages specialize | one call | wrong category sends a question down the wrong path |
| cache | avoids paying twice for the same question | storage, invalidation, wrong hits | similar-looking question, different intent |
| retrieve | knowledge the model does not have | embedding + vector search | misses the right doc (recall) |
| rerank | puts the right doc first | a cross-encoder call | promotes a plausible but wrong doc |
| route | spends model budget where it matters | router call or rules | weak model on a hard question |
| generate | the actual language work | the largest token bill | misreads context, hallucinates |
| verify | catches some bad drafts | extra call(s), latency | agrees with a wrong answer |
| output safety | catches toxic, leaked or off-policy text | classifier call, false rejects | blocks a good answer |

This is why evaluation is hard in a compound system: a bad answer could be any row. A retrieval metric tells you whether the right document was in the context; a faithfulness check tells you whether the answer used it; an end-to-end score tells you only that the user was unhappy. You need all three.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="A vertical AskAcme pipeline: question, guard and cache, retrieve, rerank, route, generate, verify, answer. Beside retrieval, routing, generation and verification are warning boxes naming their characteristic failure: wrong documents, too weak a model, misread context, missed error.">
<defs><marker id="r491b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r491b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">One wrong answer, several suspects</text>
<rect class="bxa" x="16" y="40" width="170" height="30" rx="5"/><text class="s" x="101" y="60" text-anchor="middle">question</text>
<rect class="bx" x="16" y="80" width="170" height="30" rx="5"/><text class="s" x="101" y="100" text-anchor="middle">guard + cache</text>
<rect class="bx" x="16" y="120" width="170" height="30" rx="5"/><text class="s" x="101" y="140" text-anchor="middle">retrieve</text>
<rect class="bx" x="16" y="160" width="170" height="30" rx="5"/><text class="s" x="101" y="180" text-anchor="middle">rerank</text>
<rect class="bx" x="16" y="200" width="170" height="30" rx="5"/><text class="s" x="101" y="220" text-anchor="middle">route</text>
<rect class="bx" x="16" y="240" width="170" height="30" rx="5"/><text class="s" x="101" y="260" text-anchor="middle">generate</text>
<rect class="bx" x="16" y="280" width="170" height="30" rx="5"/><text class="s" x="101" y="300" text-anchor="middle">verify</text>
<rect class="bxo" x="16" y="320" width="170" height="30" rx="5"/><text class="s" x="101" y="340" text-anchor="middle">answer</text>
<path class="ln" d="M101,70 V78" marker-end="url(#r491b1)"/><path class="ln" d="M101,110 V118" marker-end="url(#r491b1)"/><path class="ln" d="M101,150 V158" marker-end="url(#r491b1)"/><path class="ln" d="M101,190 V198" marker-end="url(#r491b1)"/><path class="ln" d="M101,230 V238" marker-end="url(#r491b1)"/><path class="ln" d="M101,270 V278" marker-end="url(#r491b1)"/><path class="ln" d="M101,310 V318" marker-end="url(#r491b1)"/>
<rect class="bxw" x="216" y="120" width="128" height="30" rx="5"/><text class="s" x="280" y="140" text-anchor="middle">wrong docs</text>
<rect class="bxw" x="216" y="200" width="128" height="30" rx="5"/><text class="s" x="280" y="220" text-anchor="middle">too weak model</text>
<rect class="bxw" x="216" y="240" width="128" height="30" rx="5"/><text class="s" x="280" y="260" text-anchor="middle">misread context</text>
<rect class="bxw" x="216" y="280" width="128" height="30" rx="5"/><text class="s" x="280" y="300" text-anchor="middle">missed error</text>
<path class="lw dash" d="M186,135 H214" marker-end="url(#r491b2)"/><path class="lw dash" d="M186,215 H214" marker-end="url(#r491b2)"/><path class="lw dash" d="M186,255 H214" marker-end="url(#r491b2)"/><path class="lw dash" d="M186,295 H214" marker-end="url(#r491b2)"/>
<text class="s m" x="358" y="140">measure recall@k</text>
<text class="s m" x="358" y="220">match model to task</text>
<text class="s m" x="358" y="260">measure faithfulness</text>
<text class="s m" x="358" y="300">measure judge agreement</text>
<text class="s m" x="16" y="382">end-to-end score says it failed; component evals say where.</text>
</svg>
<figcaption>A pipeline is a chain of hypotheses. When the answer is wrong, each stage is a suspect, and each needs its own measurement.</figcaption>
</figure>

## Reliability: composition is not free

The arithmetic of chains is brutal. Chip Huyen puts it plainly: if a model is 95% accurate per step, over 10 steps the chance all steps succeed is 0.95¹⁰ ≈ 60%, and over 100 steps 0.95¹⁰⁰ ≈ 0.6% (https://huyenchip.com/2025/01/07/agents.html). Agents are especially exposed because they take many steps and the stakes are higher: a wrong tool call can change a database, not just a sentence.

The empirical picture agrees:

- **τ-bench** (Yao et al., 2024) tests tool-agent-user interaction with domain policies. Even state-of-the-art function-calling agents like GPT-4o succeed on **less than 50%** of tasks, and are inconsistent across trials: **pass^8 < 25%** in retail (https://arxiv.org/abs/2406.12045). A single success rate hides that the same agent often fails the same task on another run.
- **SWE-bench** (Jimenez et al., ICLR 2024) has 2,294 real GitHub issues from 12 Python repos. At publication the best model, Claude 2, resolved **1.96%** of them (https://arxiv.org/abs/2310.06770). Real tasks are much harder than demos.
- **AgentBench** (Liu et al., ICLR 2024) evaluates LLMs across 8 interactive environments and finds a large gap between top commercial models and open models, with long-term reasoning, decision-making and instruction following as the main obstacles (https://arxiv.org/abs/2308.03688).
- **AI Agents That Matter** (Kapoor et al., 2024) is the methodological counterpoint: the field focuses narrowly on accuracy, ignores cost, conflates the needs of model developers and downstream developers, often has inadequate holdout sets, and lacks reproducibility. State-of-the-art agents are “needlessly complex and costly,” and joint accuracy–cost optimization can greatly reduce cost while maintaining accuracy (https://arxiv.org/abs/2407.01502).

So adding components can lower reliability even while adding capability. What recovers it is not “more agents” but **verification**: spend extra compute on checking, and only accept answers that pass.

- **Self-consistency** (Wang et al., ICLR 2023): sample several reasoning paths and take the most common answer; +17.9% on GSM8K, +11.0% SVAMP, +12.2% AQuA (https://arxiv.org/abs/2203.11171).
- **Self-Refine** (Madaan et al., 2023): the same model generates, critiques and revises; ~20% absolute average improvement across 7 tasks (https://arxiv.org/abs/2303.17651).
- **Reflexion** (Shinn et al., 2023): verbal feedback stored in episodic memory across trials; 91% pass@1 on HumanEval vs 80% for GPT-4 (https://arxiv.org/abs/2303.11366).
- **Tree of Thoughts** (Yao et al., NeurIPS 2023): search over intermediate “thoughts” with evaluation and backtracking; 74% on Game of 24 vs 4% for GPT-4 chain-of-thought (https://arxiv.org/abs/2305.10601).
- **Networks of Networks** (Davis et al., 2024): organize around generation vs verification. A verifier-based judge with K generators improved prime factorization from 3.7% to 36.6%, and MMLU by 2.8% over individual GPT-4-Turbo calls with only 3 generators. The gains are largest where verification is easier than generation, and vanish for factual domains like geography and religion (https://arxiv.org/abs/2407.16831).

That last result is the design rule: **best-of-N with a verifier pays when checking is cheaper or more reliable than producing.** Code is the canonical case (tests are a verifier). Open-ended factual QA is the hard case (the verifier has the same knowledge problem as the generator).

## Optimizing the whole graph

Once the system has several components, you can no longer tune each one in isolation and assume the best local choices compose. The BAIR post names the difficulty: compound systems contain non-differentiable pieces (search engines, code interpreters), so you cannot backpropagate end-to-end the way you train a network.

Approaches that do work:

- **DSPy** (Khattab et al., 2023) treats a pipeline as a text-transformation graph of declarative modules and *compiles* it against a metric: it generates instructions, few-shot demonstrations and other parameter choices for each module to maximize end-to-end quality. The paper reports GPT-3.5 pipelines beating standard few-shot prompting by over 25% and expert-written demonstrations by up to 5–46% (https://arxiv.org/abs/2310.03714).
- **FrugalGPT** (Chen, Zaharia, Zou, 2023) learns a cascade: try cheap models first, escalate only when needed. It matches GPT-4 quality with up to **98% cost reduction**, or improves accuracy by 4% at the same cost (https://arxiv.org/abs/2305.05176).
- **RouteLLM** (Ong et al., 2024) trains routers on preference data to choose between a strong and a weak model per query; over **2× cost reduction** in some cases without compromising quality, and the routers transfer when the underlying models change (https://arxiv.org/abs/2406.18665).
- **LLMSelector** (Chen et al., 2025) chooses *which LLM for each module* in a compound system instead of using the same model everywhere; 5–70% accuracy gains over the single-model baseline (https://arxiv.org/abs/2502.14815).
- The **Compound AI Systems Optimization survey** (Lee et al., EMNLP 2025) organizes the field into numerical and language-based techniques, and formalizes the optimization problem along the way (https://arxiv.org/abs/2506.08234).

The common thread: the objective is the **end-to-end metric under a budget**, not the benchmark score of any one component. A slightly worse retriever can be the right choice if it leaves budget for a better generator, and a cheaper model can be the right choice in a module whose errors a later verifier catches.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Sketch of quality against cost per request. Points on a rising frontier are a small model, RAG, a router or cascade, a strong model, and best-of-N with a verifier. The router sits near the strong model's quality at lower cost. The shape is illustrative, not measured.">
<text class="h" x="16" y="22">Quality vs cost: the frontier is the design space</text>
<path class="ln" d="M60,40 V260 H460"/>
<text class="s m" x="68" y="54">quality</text>
<text class="s m" x="456" y="282" text-anchor="end">cost per request →</text>
<path class="la" d="M78,242 C160,232 220,180 292,138 S404,88 446,74"/>
<circle class="fa" cx="108" cy="236" r="4"/><text class="s" x="118" y="232">small model</text>
<circle class="fa" cx="190" cy="196" r="4"/><text class="s" x="200" y="192">RAG</text>
<circle class="fo" cx="270" cy="150" r="4"/><text class="s ok" x="280" y="146">router / cascade</text>
<circle class="fa" cx="350" cy="112" r="4"/><text class="s" x="360" y="108">strong model</text>
<circle class="fw" cx="420" cy="80" r="4"/><text class="s wa" x="430" y="76" text-anchor="end">best-of-N + verifier</text>
<line class="gr dash" x1="270" y1="150" x2="270" y2="260"/>
<text class="s m" x="276" y="254">same quality, less money</text>
<text class="s m" x="16" y="304">Sketch, not measurements: the point is that many systems sit on one frontier.</text>
</svg>
<figcaption>The design space is a frontier: for a quality target, several architectures compete on cost and latency, and the right one depends on the task.</figcaption>
</figure>

## Operating the system

A compound system is a distributed system made of unreliable parts. The operational disciplines that matter:

**Evaluation in layers.** Anthropic-style component tests, end-to-end task success, and online signals. LLM-as-judge scales and correlates well with humans when the judge is strong: MT-Bench/chatbot Arena report GPT-4 judges agreeing with human preferences over 80% of the time, about the same as humans agree with each other, while warning about position, verbosity and self-enhancement biases (https://arxiv.org/abs/2306.05685). Use judges as one layer, not the truth.

**Tracing every step.** For each request log the inputs, retrieved document ids and scores, model and version per call, tool arguments and results, token counts, latency, cost, and the final outcome. The BAIR post calls this out as a core operations problem: with variable reflection steps and external API calls, per-request behavior is much harder to debug than a spam classifier (https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/). Without traces you cannot localize an error to a stage.

**Caching.** Exact-match cache (hash the model, temperature and messages), semantic cache (embed the query, reuse above a similarity threshold), and provider-side prefix caching for a shared long system prompt. Semantic caching has real hit-rate economics: MeanCache notes that repeated queries are about 31% of total queries (https://arxiv.org/abs/2403.02694), and GPT Semantic Cache reports up to 68.8% fewer API calls with hit rates of 61.6–68.8% (https://arxiv.org/abs/2411.05276). The risk is the wrong hit: two questions that look alike in embedding space but mean different things. Thresholds and hit auditing are the control.

**A gateway and a router.** One entry point for auth, rate limits, retries with backoff, fallback and logging, with routing inside it. This turns provider outages from application bugs into a policy decision. RouterBench makes the evaluation side concrete with 405k+ inference outcomes across models (https://arxiv.org/abs/2403.12031).

**Security.** Every component is an attack surface. Retrieved documents and tool outputs are untrusted text that the model reads as instructions: indirect prompt injection. Structured queries separate instructions from data and can reduce attack success (StruQ, https://arxiv.org/abs/2402.06363); preference optimization defenses such as SecAlign report reducing attack success to under 10% against stronger-than-training attacks (https://arxiv.org/abs/2410.05451). The system-level defenses are least privilege for tools, sandboxing, human approval for irreversible actions, and treating all model output as untrusted input to the next stage. The BAIR post points at privacy side channels as another system-level risk (https://arxiv.org/abs/2309.05610).

**Function calling is its own interface.** The Berkeley Function-Calling Leaderboard evaluates 2,000 question–function–answer pairs across Python, Java, JavaScript, REST and SQL, including multiple, parallel and parallel-multiple calls plus relevance detection, and now reports cost and latency (https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html). A compound system is only as good as the model’s ability to call the right tool with the right arguments, and the leaderboard shows that multi-call cases separate models much more than simple ones.

## When to go compound: the decision ladder

A practical order, distilled from the sources above:

1. **Start with one call, a good prompt, and a few examples.** Measure it on a real evaluation set.
2. **Add retrieval** if the failure is “the model does not know” (private, current, or user-specific facts). Do not add RAG to fix style or format.
3. **Add tools** if the failure is “the model cannot compute or act” (arithmetic, database, APIs, code execution). Prefer a tool over asking the model to do the thing badly.
4. **Add a chain** if the task decomposes into steps that are easier alone than together, and you can check intermediate outputs.
5. **Add routing** if cost or latency is dominated by easy requests being sent to an expensive model.
6. **Add a verifier** if checking is easier than generating, and retry or escalate when it fails.
7. **Add an agent loop** only if the path is genuinely unpredictable, mistakes are recoverable or sandboxed, and you have a step limit, a budget, and a trace.
8. **Add a judge and a regression suite before you add any of the above**, because otherwise you cannot tell whether the new component helped.

Anthropic’s summary is the same in one line: “Start with simple prompts, optimize them with comprehensive evaluation, and add multi-step agentic systems only when simpler solutions fall short” (https://www.anthropic.com/engineering/building-effective-agents).

## The single fact

**A compound AI system is a program whose instructions are learned.** One call is a function; a compound system is a graph of model calls, retrieval, tools and checks, and its quality, cost, latency and failure modes are properties of the graph, not of any single model. That is why the engineering moves to the seams: deciding which component is responsible for which step, verifying cheaply where generation is expensive, routing work to the cheapest model that can do it, evaluating components and the whole, and tracing every step so a wrong answer can be attributed to a stage. The BAIR definition is the anchor: multiple interacting components, not a bigger model. The discipline is LLMOps: version, test, cache, route, monitor, secure and cost-manage the system you own while the model underneath is someone else’s.

## Sources

Primary sources read for this note:

- BAIR, “The Shift from Models to Compound AI Systems,” Zaharia et al., 18 Feb 2024: https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/
- Databricks, “What are Compound AI Systems?”: https://www.databricks.com/glossary/compound-ai-systems
- Anthropic, “Building effective agents,” 19 Dec 2024: https://www.anthropic.com/engineering/building-effective-agents
- OpenAI, “A practical guide to building agents”: https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf
- Chip Huyen, “Agents,” 7 Jan 2025: https://huyenchip.com/2025/01/07/agents.html
- Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” NeurIPS 2020: https://arxiv.org/abs/2005.11401
- Liu et al., “Lost in the Middle,” TACL 2023: https://arxiv.org/abs/2307.03172
- Wei et al., “Chain-of-Thought Prompting Elicits Reasoning in Large Language Models,” 2022: https://arxiv.org/abs/2201.11903
- Wang et al., “Self-Consistency Improves Chain of Thought Reasoning,” ICLR 2023: https://arxiv.org/abs/2203.11171
- Yao et al., “ReAct: Synergizing Reasoning and Acting in Language Models,” ICLR 2023: https://arxiv.org/abs/2210.03629
- Yao et al., “Tree of Thoughts,” NeurIPS 2023: https://arxiv.org/abs/2305.10601
- Madaan et al., “Self-Refine,” NeurIPS 2023: https://arxiv.org/abs/2303.17651
- Shinn et al., “Reflexion,” NeurIPS 2023: https://arxiv.org/abs/2303.11366
- Schick et al., “Toolformer,” 2023: https://arxiv.org/abs/2302.04761
- Khattab et al., “DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines,” ICLR 2024: https://arxiv.org/abs/2310.03714
- Chen, Zaharia, Zou, “FrugalGPT,” 2023: https://arxiv.org/abs/2305.05176
- Ong et al., “RouteLLM,” 2024: https://arxiv.org/abs/2406.18665
- Hu et al., “RouterBench,” 2024: https://arxiv.org/abs/2403.12031
- Davis et al., “Networks of Networks: Complexity Class Principles Applied to Compound AI Systems Design,” 2024: https://arxiv.org/abs/2407.16831
- Chen et al., “Optimizing Model Selection for Compound AI Systems,” 2025: https://arxiv.org/abs/2502.14815
- Lee et al., “Compound AI Systems Optimization: A Survey,” EMNLP 2025: https://arxiv.org/abs/2506.08234
- Kandogan et al., “A Blueprint Architecture of Compound AI Systems for Enterprise,” 2024: https://arxiv.org/abs/2406.00584
- Zheng et al., “Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena,” NeurIPS 2023: https://arxiv.org/abs/2306.05685
- Yao et al., “τ-bench,” 2024: https://arxiv.org/abs/2406.12045
- Jimenez et al., “SWE-bench,” ICLR 2024: https://arxiv.org/abs/2310.06770
- Liu et al., “AgentBench,” ICLR 2024: https://arxiv.org/abs/2308.03688
- Kapoor et al., “AI Agents That Matter,” 2024: https://arxiv.org/abs/2407.01502
- Patil et al., “Berkeley Function-Calling Leaderboard,” 2024: https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html
- Gill et al., “MeanCache: User-Centric Semantic Caching for LLM Web Services,” IPDPS 2025: https://arxiv.org/abs/2403.02694
- Regmi, Pun, “GPT Semantic Cache,” 2024: https://arxiv.org/abs/2411.05276
- Chen et al., “StruQ: Defending Against Prompt Injection with Structured Queries,” USENIX Security 2025: https://arxiv.org/abs/2402.06363
- Chen et al., “SecAlign: Defending Against Prompt Injection with Preference Optimization,” CCS 2025: https://arxiv.org/abs/2410.05451
- Debenedetti et al., “Privacy Side Channels in Machine Learning Systems,” USENIX Security 2024: https://arxiv.org/abs/2309.05610

## What is still missing

- A hands-on build of AskAcme through the ladder (one call → RAG → chain → tools → agent) with a fixed eval set and a cost ledger. That is the natural lab for this section.
- A worked trace of one failure through the pipeline, showing the retrieval score, the rerank order, the model choice and the verifier verdict side by side.
- Numbers on a real deployment: hit rate, escalation rate, cost per resolved question, pass^k. The sources give the methods; a deployment gives the curve.
- The next topic: 492, “Prompt Management as Software Engineering.”
