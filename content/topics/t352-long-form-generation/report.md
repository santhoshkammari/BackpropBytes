# t352 — Long-form generation

**Part:** 09 Large Language Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Long-form generation is the jump from a response to a document: thousands of words, many sections, one global argument, and facts that must not contradict each other. An autoregressive model has no global view while it writes. It commits one token at a time, and every committed token becomes context for the next one. That single constraint explains both failure families:

- **Local failures:** repetition, degeneration, and quality decay as the output grows.
- **Global failures:** plot or argument drift, missing sections, contradictions between section 3 and section 9, and claims that were never checked.

The literature's answer is not "make the model smarter". It is to move structure outside the model: plan first, expand one section at a time, keep a running state, verify claims, and revise. The primary sources below line up along exactly that pipeline.

## Deep reads

### Source 1: LongWriter — the output-length ceiling is a training-data problem

**URL:** https://arxiv.org/abs/2408.07055 (Bai et al., 2024)

- Current long-context LLMs "can process inputs up to 100,000 tokens, yet struggle to generate outputs exceeding even a modest length of 2,000 words."
- Controlled experiments show "the model's effective generation length is inherently bounded by the sample it has seen during supervised fine-tuning (SFT)". The output limit comes from scarce long-output examples, not from the architecture.
- **AgentWrite** decomposes an ultra-long generation task into subtasks. Off-the-shelf LLMs then produce "coherent outputs exceeding 20,000 words".
- **LongWriter-6k:** 6,000 SFT examples with output lengths from 2k to 32k words. Training on it scales output past 10,000 words while keeping quality.
- **LongBench-Write** is the benchmark. Their 9B model, further improved with DPO, is state of the art on it.
- Reading: the model can already hold a long output window; alignment data with long outputs unlocks it. Decomposition is what makes those long outputs coherent.

### Source 2: Plan-and-Write — plan the storyline, then write it

**URL:** https://arxiv.org/abs/1811.05701 (Yao et al., AAAI 2019)

- Open-domain story generation from a title. The framework "first plans a storyline, and then generates a story based on the storyline."
- Two planning strategies:
  - **Static schema:** plan the entire storyline before generating any text.
  - **Dynamic schema:** interleave planning and surface realization.
- Explicit storyline planning makes stories "more diverse, coherent, and on topic" than generating without a full plan, by both automatic and human evaluation.
- Reading: a plan is a compression of the document. It is cheap to edit and it gives each later section a local goal.

### Source 3: Re3 — recursive reprompting and revision for 2,000+ word stories

**URL:** https://arxiv.org/abs/2210.06774 (Yang et al., EMNLP 2022)

- Target: stories of over two thousand words. The central challenges are "long-range plot coherence and relevance".
- Four stages:
  1. Prompt the LM to build a **structured overarching plan**.
  2. Generate passages by "repeatedly injecting contextual information from both the plan and current story state into a language model prompt".
  3. **Rerank** different continuations for plot coherence and premise relevance.
  4. **Edit** the best continuation for factual consistency.
- Human evaluators judged 14% more Re3 stories to have a coherent overarching plot, and 20% more to be relevant to the premise, versus similar-length direct generation from the same base model.
- Reading: two loops matter. A *state* loop (plan + story so far into every prompt) and a *selection* loop (sample several continuations, rerank, edit).

### Source 4: DOC — detailed outline plus a controller that enforces it

**URL:** https://arxiv.org/abs/2212.10077 (Yang et al., ACL 2023)

- Two components:
  - A **detailed outliner** makes "a more detailed, hierarchically structured outline", shifting creative burden from drafting to planning.
  - A **detailed controller** makes sure "the more detailed outline is still respected during generation by controlling story passages to align with outline details".
- Against a strong Re3 baseline, human evaluations show gains of **22.5% absolute plot coherence**, **28.2% outline relevance**, and **20.7% interestingness**.
- Humans also judged DOC "much more controllable in an interactive generation setting".
- Reading: an outline that nobody enforces is decoration. The controller is the part that turns the outline into constraints on each passage.

### Source 5: STORM — research before outline

**URL:** https://arxiv.org/abs/2402.14207 (Shao et al., NAACL 2024)

- Long-form article writing from scratch, with Wikipedia breadth and depth. The hard part is "the pre-writing stage": research the topic and prepare an outline.
- STORM = Synthesis of Topic Outlines through Retrieval and Multi-perspective Question Asking:
  1. Discover diverse perspectives on the topic.
  2. Simulate conversations where writers with different perspectives question a topic expert grounded in trusted Internet sources.
  3. Curate the collected information into an outline.
- FreshWiki is the evaluation set of recent high-quality Wikipedia articles. Against an outline-driven retrieval-augmented baseline, 25% more STORM articles were judged organized (absolute) and 10% more broad in coverage.
- Expert feedback flags source-bias transfer and over-association of unrelated facts as remaining problems.
- Reading: the outline should be an output of research, not of the model's memory. Multi-perspective questions are a cheap way to avoid a one-angle document.

### Source 6: Recursive summarization as long-term memory

**URL:** https://arxiv.org/abs/2308.15022 (Wang et al., 2023)

- In long conversations, LLMs "fail to recall past information and tend to generate inconsistent responses".
- The method "first stimulates LLMs to memorize small dialogue contexts and then recursively produce new memory using previous memory and following contexts".
- The latest memory is fed to the chatbot to produce a consistent response. It complements both long-context (8K/16K) and retrieval-enhanced LLMs.
- Reading: a document has the same memory problem as a dialogue. A compressed running memory (what happened, what was promised, what facts are fixed) is what keeps later sections consistent with earlier ones.

### Source 7: Self-Refine — the model critiques and rewrites itself

**URL:** https://arxiv.org/abs/2303.17651 (Madaan et al., NeurIPS 2023)

- Loop: generate an initial output → the same LLM gives feedback → the same LLM refines → repeat.
- No supervised data, no extra training, no RL: one LLM acts as generator, feedback provider, and refiner.
- Across 7 tasks (dialog response generation to math reasoning) with GPT-3.5, ChatGPT and GPT-4, outputs are preferred by humans and automatic metrics, improving by **~20% absolute on average** in task performance.
- Reading: refinement is cheapest where the critique is concrete (a checklist, a length limit, a missing citation). It is weakest where the model cannot tell it is wrong.

### Source 8: FActScore — score atomic facts, not the whole document

**URL:** https://arxiv.org/abs/2305.14251 (Min et al., EMNLP 2023)

- Long-form factuality is hard because generations mix supported and unsupported information, and binary quality judgments are inadequate; human evaluation is slow and costly.
- FActScore "breaks a generation into a series of atomic facts and computes the percentage of atomic facts supported by a reliable knowledge source."
- Human evaluation of biographies: **ChatGPT only achieves 58%**.
- An automated estimator uses retrieval plus a strong LM and has **less than 2% error rate**.
- Used to evaluate 6,500 generations from 13 LMs that would have cost $26K by human evaluation. GPT-4 and ChatGPT are more factual than public models; Vicuna and Alpaca are among the best public models.
- Reading: a document's factuality is precision at the atomic-fact level. One wrong sentence in a 5,000-word document is one unsupported fact, not a bad document.

### Source 9: SAFE — search-augmented fact evaluation with a precision/recall F1

**URL:** https://arxiv.org/abs/2403.18802 (Wei et al., NeurIPS 2024)

- LongFact: thousands of fact-seeking prompts across 38 topics.
- SAFE (Search-Augmented Factuality Evaluator) uses an LLM to "break down a long-form response into a set of individual facts" and to "evaluate the accuracy of each fact using a multi-step reasoning process comprising sending search queries to Google Search and determining whether a fact is supported by the search results".
- F1 metric: precision is the percentage of supported facts; recall is the percentage of provided facts relative to a preferred response length hyperparameter.
- On ~16k individual facts, SAFE agrees with crowdsourced human annotators **72%** of the time; on 100 random disagreement cases, SAFE wins **76%** of the time. It is **more than 20x cheaper** than human annotators.
- Across 13 models in 4 families, larger models generally achieve better long-form factuality.
- Reading: precision alone rewards short documents. The F1 formulation makes length a explicit dial: a longer document must add supported facts to improve recall without losing precision.

### Source 10: RARR — attribute the draft, then revise only what is unsupported

**URL:** https://arxiv.org/abs/2210.08726 (Gao et al., ACL 2023)

- RARR (Retrofit Attribution using Research and Revision) "automatically finds attribution for the output of any text generation model and post-edits the output to fix unsupported content while preserving the original output as much as possible".
- It needs only a handful of training examples, a large language model, and standard web search.
- It significantly improves attribution while preserving the original input far better than earlier edit models.
- Reading: the useful unit is *claim → evidence → minimal edit*. Do not regenerate the section to fix one sentence; that loses style and introduces new errors.

### Source 11: Chain-of-Verification — verify without letting the draft bias the answers

**URL:** https://arxiv.org/abs/2309.11495 (Dhuliawala et al., 2023)

- Four steps:
  1. Draft an initial response.
  2. Plan verification questions that fact-check the draft.
  3. Answer those questions **independently**, so answers are not biased by the draft or by other answers.
  4. Generate the final verified response.
- Decreases hallucinations on list-based questions, MultiSpanQA, and long-form text generation.
- Reading: "independently" is the whole trick. If the verifier sees the draft while answering, it tends to agree with it. Separate the calls, or at least the context.

### Source 12: Lost in the Middle — position matters, not just window size

**URL:** https://arxiv.org/abs/2307.03172 (Liu et al., TACL 2023)

- Two tasks that require finding relevant information: multi-document QA and key-value retrieval.
- Performance "can degrade significantly when changing the position of relevant information". It is "often highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts, even for explicitly long-context models".
- Reading: a long document prompt is not a uniform storage device. Put the outline and the current section at the edges; do not bury the state in the middle of a 100k-token transcript.

### Source 13: The Curious Case of Neural Text Degeneration

**URL:** https://arxiv.org/abs/1904.09751 (Holtzman et al., ICLR 2020)

- Likelihood as a training objective is good for understanding tasks, but "using likelihood as a decoding objective leads to text that is bland and strangely repetitive".
- There are "surprising distributional differences between human text and machine text", and "decoding strategies alone can dramatically effect the quality of machine text, even when generated from exactly the same neural language model".
- **Nucleus sampling** samples from the dynamic nucleus of the distribution: diversity is kept, the unreliable tail is truncated, and fluency and coherence are not sacrificed.
- Reading: repetition in long documents is partly a decoding problem. Greedy or beam decoding walks into loops; nucleus sampling with a sensible `p` and a repetition penalty avoids the obvious ones.

### Source 14: HelloBench — long text generation is its own benchmark

**URL:** https://arxiv.org/abs/2409.16191 (Que et al., 2024)

- HelloBench is an in-the-wild, open-ended benchmark. Based on Bloom's Taxonomy, it covers five subtasks: open-ended QA, summarization, chat, text completion, and heuristic text generation.
- HelloEval is a human-aligned evaluation that cuts human effort while keeping high correlation with human judgment. It has the highest correlation with human evaluation compared with ROUGE, BLEU and LLM-as-a-judge.
- Across around 30 mainstream LLMs:
  1. Most LLMs "cannot generate text that is longer than 4000 words", with explicit or implicit length constraints.
  2. Those that can go longer show "severe repetition and quality degradation".
- Reading: length is a capability, not a setting. Evaluate it separately from quality.

### Source 15: Context Rot — more input tokens degrade performance non-uniformly

**URL:** https://research.trychroma.com/context-rot (Hong, Troynikov, Huber, 2025)

- 18 LLMs, including GPT-4.1, Claude 4, Gemini 2.5 and Qwen3. Performance "grows increasingly unreliable as input length grows", even on intentionally simple tasks.
- NIAH (needle in a haystack) is narrow: it tests lexical retrieval, not semantic use. The report varies needle-question similarity, distractors, haystack similarity, and haystack structure.
- Findings: lower needle-question similarity degrades faster with length; distractors have non-uniform impact that amplifies with length; haystack structure matters (models did *better* on shuffled haystacks); in LongMemEval, focused prompts (~300 tokens) beat full prompts (~113k tokens) across families.
- Reading: "it fits in the context window" is not a correctness argument. Retrieval quality, distractor density, and placement all change the answer.

### Source 16: Let Me Speak Freely? — format restrictions can cost reasoning

**URL:** https://arxiv.org/abs/2408.02442 (Tam et al., 2024)

- Evaluates LLMs restricted to structured formats (JSON, XML) versus free-form responses across common tasks.
- "We observe a significant decline in LLMs reasoning abilities under format restrictions."
- "Stricter format constraints generally lead to greater performance degradation in reasoning tasks."
- Reading: schema-constrained output is excellent for machine-readable envelopes and poor for the reasoning that fills them. Structure the document's outer shape; leave the prose inside a field free.

### Source 17: Structured Outputs (OpenAI docs) and instruction tuning

**URLs:** https://platform.openai.com/docs/guides/structured-outputs · https://arxiv.org/abs/2203.02155

- Structured Outputs "constrains completed, non-refusal model output to your supplied JSON Schema". Required fields and enum values follow the schema. Refusals are programmatically detectable, and the application still has to handle refusals, incomplete responses, API errors, and business rules the schema cannot express.
- JSON mode only guarantees valid JSON. Structured Outputs additionally guarantees schema adherence. The docs recommend Structured Outputs over JSON mode when possible.
- InstructGPT (Ouyang et al., 2022): SFT on demonstrations, then RLHF on rankings. The 1.3B InstructGPT is preferred to the 175B GPT-3 in human evaluations, with truthfulness improvements and reduced toxic output.
- Reading: style and tone are part of instruction following. A model that follows "write in the voice of a terse security memo" is doing the same alignment work as one that follows "be helpful"; preference tuning is what makes the instruction stick.

## The pattern

Long-form generation converges on a compiler-like architecture:

- The **plan** is the intermediate representation. It is small, editable, and shared by every section.
- **Sections are compilation units.** Each one is generated from the plan, the running state, and a local instruction.
- The **document state** is a symbol table: entities, numbers, promises, terminology, and a summary of what has been written.
- **Verification** is the test suite: atomic facts checked against sources, cross-section consistency checked against the ledger.
- **Revision** is the fixpoint loop: rewrite only what failed, then re-check.

The model is best used as a local text transformer inside that scaffold, not as the scaffold itself.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The long-form pipeline. A brief and research feed an outline. The outline and document state feed each section expansion. Drafts go to consistency and fact checks. Failures come back as targeted revisions. Passing sections are assembled into the final document.">
<defs><marker id="d352pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d352pb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d352pc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The document pipeline</text>
<rect class="bx" x="20" y="38" width="100" height="30" rx="4"/>
<text class="s mono" x="70" y="57" text-anchor="middle">brief</text>
<rect class="bx" x="20" y="82" width="100" height="30" rx="4"/>
<text class="s mono" x="70" y="101" text-anchor="middle">research</text>
<path class="ln" d="M120,53 H150 V96 H170" marker-end="url(#d352pa)"/>
<path class="ln" d="M120,97 H170" marker-end="url(#d352pa)"/>
<rect class="bxa" x="172" y="72" width="116" height="36" rx="4"/>
<text class="s mono" x="230" y="94" text-anchor="middle">outline</text>
<path class="ln" d="M288,90 H318" marker-end="url(#d352pa)"/>
<rect class="bxa" x="320" y="72" width="140" height="36" rx="4"/>
<text class="s mono" x="390" y="94" text-anchor="middle">expand section</text>
<path class="ln" d="M390,108 V136" marker-end="url(#d352pa)"/>
<rect class="bx" x="320" y="138" width="140" height="36" rx="4"/>
<text class="s mono" x="390" y="160" text-anchor="middle">section draft</text>
<path class="ln" d="M320,156 H286" marker-end="url(#d352pa)"/>
<rect class="bxw" x="176" y="138" width="110" height="36" rx="4"/>
<text class="s mono" x="231" y="154" text-anchor="middle">consistency</text>
<text class="s mono" x="231" y="168" text-anchor="middle">+ fact check</text>
<path class="lw" d="M286,170 H318" marker-end="url(#d352pc)"/>
<text class="s wa" x="302" y="190" text-anchor="middle">targeted revision</text>
<path class="lo" d="M231,174 V252 H308" marker-end="url(#d352pb)"/>
<text class="s ok" x="304" y="268" text-anchor="end">pass → assemble</text>
<rect class="bxo" x="310" y="238" width="150" height="34" rx="4"/>
<text class="s mono" x="385" y="259" text-anchor="middle">final document</text>
<text class="s m" x="20" y="286">state: summary + entity sheet + open promises</text>
</svg>
<figcaption>The plan is shared, each section is a unit, and failed checks come back as narrow revisions instead of a full rewrite.</figcaption>
</figure>

## Section notes

### 1. Long-form generation challenges

The failure list, with the source that shows it:

| Failure | Evidence | What it looks like |
|---|---|---|
| Output-length ceiling | LongWriter | Stops at ~2k words even with a 100k input window |
| Repetition and decay | HelloBench, Holtzman et al. | Loops, repeated phrases, quality drops after a few thousand words |
| Positional blindness | Lost in the Middle | Middle-of-context facts are ignored |
| Context rot | Chroma report | More tokens → less reliable, especially with distractors |
| Plan drift | Re3, DOC | Later sections forget the premise or the outline |
| Contradiction | DOC controller, recursive memory | A name, date, or number changes mid-document |
| Unsupported facts | FActScore, SAFE | Fluent claims with no source |

The important distinction is **local vs global**. A local failure is visible in the sentence: a loop, a broken tense, a repeated clause. A global failure is only visible against the plan or the rest of the document: a section that answers a question nobody asked, a claim that contradicts page 2, a promised topic that never appears. Local fixes (sampling, repetition penalty) do nothing for global failures. Global fixes (outline, ledger, verification) do nothing for local fluency. A long-form system needs both.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="A U-shaped curve. Accuracy is high when the relevant passage is at the start, drops through the middle, and rises again at the end. The middle region is shaded as the weak zone.">
<defs><marker id="d352qa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where the answer sits in the context</text>
<rect class="bxw dash" x="180" y="70" width="120" height="130"/>
<text class="s wa" x="240" y="62" text-anchor="middle">weak zone</text>
<path class="ln" d="M60,200 H420" marker-end="url(#d352qa)"/>
<path class="ln" d="M60,200 V70" marker-end="url(#d352qa)"/>
<path class="la" d="M70,88 C120,92 160,150 220,172 C280,152 330,100 410,88"/>
<text class="s m" x="240" y="222" text-anchor="middle">position of the relevant passage</text>
<text class="s m" x="20" y="140" transform="rotate(-90 20 140)">accuracy</text>
<text class="s mono" x="70" y="78">start</text>
<text class="s mono" x="240" y="192" text-anchor="middle">middle</text>
<text class="s mono" x="406" y="78" text-anchor="middle">end</text>
<text class="s m" x="20" y="244">Same window, same fact, different position</text>
<text class="s m" x="20" y="260">→ different answer.</text>
</svg>
<figcaption>Performance is highest at the edges and worst in the middle, so where state is placed in the prompt is a design decision.</figcaption>
</figure>

### 2. Planning and outline creation

A plan is a lossy compression of the document, and that is the point. It is small enough to hold in every prompt and cheap enough to edit. Three planning styles show up:

- **Prompt-only plan** (Plan-and-Write): ask for a storyline, then write. Fast, no retrieval, limited by what the model already knows.
- **Research-grounded plan** (STORM): research first, ask questions from several perspectives, curate into an outline. Slower, broader, better sourced.
- **Hierarchical detailed plan** (DOC): outline at several levels, then control each passage against the finest level.

What a useful outline entry contains:

```text
## 3. Section to paragraph expansion
goal: why the reader needs this section, in one sentence
claims: 3-5 bullet points, each checkable
entities: names, numbers, dates introduced here
length: ~450 words
sources: 2-3 URLs or doc ids
```

That is a contract, not a table of contents. The heading alone ("Design tradeoffs") leaves the model free to drift. The contract fixes the goal, the claims, the length, and the facts that must survive.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="On the left, a document outline tree: a root brief, three sections, and beats under one section. On the right, a contract card for one section listing heading, goal, claims, entities, length and sources.">
<defs><marker id="d352ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Outline tree</text>
<rect class="bxa" x="20" y="38" width="120" height="28" rx="4"/>
<text class="s mono" x="80" y="56" text-anchor="middle">doc brief</text>
<path class="ln" d="M80,66 V84 H44 V100" marker-end="url(#d352ra)"/>
<path class="ln" d="M80,66 V100" marker-end="url(#d352ra)"/>
<path class="ln" d="M80,66 V84 H116 V100" marker-end="url(#d352ra)"/>
<rect class="bx" x="26" y="102" width="36" height="26" rx="3"/>
<text class="s mono" x="44" y="119" text-anchor="middle">s1</text>
<rect class="bx" x="62" y="102" width="36" height="26" rx="3"/>
<text class="s mono" x="80" y="119" text-anchor="middle">s2</text>
<rect class="bx" x="98" y="102" width="36" height="26" rx="3"/>
<text class="s mono" x="116" y="119" text-anchor="middle">s3</text>
<path class="ln" d="M80,128 V162" marker-end="url(#d352ra)"/>
<rect class="bx dash" x="25" y="164" width="110" height="30" rx="3"/>
<text class="s m" x="80" y="184" text-anchor="middle">beats 1..n</text>
<text class="s m" x="20" y="244">Each level adds</text>
<text class="s m" x="20" y="260">constraints,</text>
<text class="s m" x="20" y="276">not words.</text>
<path class="gr" d="M150,30 V290"/>
<text class="h" x="166" y="22">Section contract</text>
<rect class="bxa" x="166" y="38" width="294" height="212" rx="5"/>
<text class="s mono" x="180" y="60">heading: Section to paragraph</text>
<text class="s mono" x="180" y="82">goal: why this section exists</text>
<text class="s mono" x="180" y="104">claims: 3-5 checkable points</text>
<text class="s mono" x="180" y="126">entities: names, numbers, dates</text>
<text class="s mono" x="180" y="148">length: ~450 words</text>
<text class="s mono" x="180" y="170">sources: 2-3 ids or URLs</text>
<path class="gr" d="M180,186 H446"/>
<text class="s ok" x="180" y="208">the contract survives every rewrite</text>
<text class="s m" x="180" y="230">the heading alone does not</text>
<text class="s m" x="166" y="278">Plan granularity: coarse → drift,</text>
<text class="s m" x="166" y="294">fine → less creativity, more cost.</text>
</svg>
<figcaption>An outline entry is a contract: goal, claims, entities, length and sources, not just a heading.</figcaption>
</figure>

### 3. Section to paragraph expansion

Expansion is where the plan meets the token stream. The recurring recipe:

1. **Build the section prompt** from four things: the global plan, the current document state (summary + entity sheet + open promises), the section contract, and a style exemplar.
2. **Generate** the section, often with several samples.
3. **Select or rerank** continuations (Re3 reranks for plot coherence and premise relevance).
4. **Update the state** with what the section actually said: new facts, new entities, resolved promises, a fresh summary.

Re3 is the cleanest statement of the state loop: inject plan and story state into every passage prompt. Recursive summarization (Wang et al.) is the same idea for memory: `memory' = compress(memory + new_context)`. The state has a budget. If it grows without bound, you are back to a long context with all its rot. Compress it on purpose.

Length per section is a control variable. LongWriter's AgentWrite decomposes the target length across subtasks; HelloBench shows models under-produce length. Give each section an explicit word budget and check the total.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A loop for one section. Plan, state and contract go into the prompt. The model drafts. A selector picks the best continuation. The state updater writes a summary, entity sheet and open promises. Then the next section starts from the updated state.">
<defs><marker id="d352sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d352sb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One section, then the next</text>
<rect class="bx" x="20" y="40" width="94" height="30" rx="4"/>
<text class="s mono" x="67" y="59" text-anchor="middle">plan</text>
<rect class="bx" x="20" y="80" width="94" height="30" rx="4"/>
<text class="s mono" x="67" y="99" text-anchor="middle">state</text>
<rect class="bx" x="20" y="120" width="94" height="30" rx="4"/>
<text class="s mono" x="67" y="139" text-anchor="middle">contract</text>
<path class="ln" d="M114,55 H140 V85" marker-end="url(#d352sa)"/>
<path class="ln" d="M114,95 H140" marker-end="url(#d352sa)"/>
<path class="ln" d="M114,135 H140 V105" marker-end="url(#d352sa)"/>
<rect class="bxa" x="142" y="70" width="120" height="40" rx="4"/>
<text class="s mono" x="202" y="94" text-anchor="middle">prompt</text>
<path class="ln" d="M262,90 H292" marker-end="url(#d352sa)"/>
<rect class="bxa" x="294" y="70" width="110" height="40" rx="4"/>
<text class="s mono" x="349" y="88" text-anchor="middle">draft</text>
<text class="s mono" x="349" y="102" text-anchor="middle">× n samples</text>
<path class="ln" d="M349,110 V140" marker-end="url(#d352sa)"/>
<rect class="bx" x="294" y="142" width="110" height="34" rx="4"/>
<text class="s mono" x="349" y="163" text-anchor="middle">rerank</text>
<path class="ln" d="M294,159 H262" marker-end="url(#d352sa)"/>
<rect class="bxo" x="142" y="142" width="120" height="34" rx="4"/>
<text class="s mono" x="202" y="163" text-anchor="middle">best section</text>
<path class="lo" d="M202,176 V210 H12 V95 H18" marker-end="url(#d352sb)"/>
<text class="s ok" x="24" y="228">state update: summary,</text>
<text class="s ok" x="24" y="244">entities, open promises</text>
<text class="s m" x="240" y="228">Memory carries forward;</text>
<text class="s m" x="240" y="244">the plan is re-read.</text>
</svg>
<figcaption>Every section is generated from the plan, the state and its contract, then the state is updated from what was actually written.</figcaption>
</figure>

### 4. Iterative refinement

Refinement is a loop with four knobs: what to critique, who critiques, how to revise, and when to stop.

- **What:** a rubric beats "make it better". Useful rubric items: does the section meet its contract? Are all claims supported? Does it contradict the entity sheet? Is it in the requested voice? Is the length right?
- **Who:** the same model (Self-Refine) is cheap and surprisingly effective; a separate critic model or a verifier with retrieval is more reliable; a human is the ground truth.
- **How:** targeted edits preserve the rest of the document. RARR's lesson is to fix unsupported content while preserving the original as much as possible. Full regeneration loses accumulated consistency.
- **When:** stop when the critique returns no actionable items, when the diff is empty, or after a fixed budget (2-3 rounds). More rounds can make prose worse while the critique keeps finding new nits.

Self-Refine reports ~20% absolute average improvement across 7 tasks, but the critique is only as good as the model's ability to see its own error. For facts, pair it with an external check (FActScore, SAFE, RARR). For consistency, pair it with the ledger. Never let the same call that wrote the text be the only judge of whether it is true.

### 5. Document consistency

A long document has a global state whether you manage it or not. The question is whether it lives in the model's context (fragile), in the prompt of every section (better), or in a file you can inspect (best).

Three layers:

1. **Entity sheet.** One row per person, place, product, date, number, and term: canonical name, aliases, first mention, attributes. Every section prompt includes the rows it touches, and every section output is scanned for new or changed rows.
2. **Running summary.** What has been said, what is promised, what is still open. Recursive summarization keeps it bounded. It is not a transcript; it is a state vector in prose.
3. **Contradiction check.** After each section, extract its claims and compare them with the sheet and with earlier claims. A cheap version: ask a separate call "here is the ledger and the new section; list any contradiction, with the exact quotes". A cheaper version: regex and number matching for dates, counts, names.

DOC's controller is the same idea at the outline level: each passage is checked against the detailed outline. Re3's revision stage is the same idea at the story level: edit for factual consistency. The pattern is always *external artifact → compare → narrow fix*.

Practical gotcha: numbers and negations are where consistency dies. "3 of 18 models" becomes "3 of 8" two pages later. Keep numbers in the table, generate prose from the table, and re-read the table at the end.

### 6. Fact-checking integration

Factuality in long-form has two axes:

- **Precision:** of the claims you made, how many are supported? FActScore is exactly this percentage over atomic facts.
- **Recall/coverage:** how many of the facts a user wanted are present? SAFE's F1 adds this by comparing provided facts against a preferred length.

Where to put the check in the pipeline:

| Stage | Check | Cost | Catches |
|---|---|---|---|
| After each section | claim extraction + retrieval per claim | medium | local errors early, before they become context |
| Before assembly | cross-section consistency | low | contradictions, repeated facts |
| After assembly | full FActScore/SAFE pass | high | coverage gaps, global unsupported claims |
| Before publish | human spot check of the lowest-confidence claims | high | the residual that automated checks miss |

Rules that keep it honest:

- **Retrieve per claim, not per document.** A single retrieval pass on the topic returns the same five sources for every claim.
- **Label, do not silently rewrite.** supported / unsupported / not checkable, each with evidence. The revision step decides what to do.
- **Verify without the draft in context** (Chain-of-Verification). Otherwise the verifier rubber-stamps.
- **Report the denominator.** "95% supported" over 20 claims is weaker than "88% supported" over 200.
- **Prefer atomic claims.** A paragraph-level "is this true?" gets a vibe; a sentence-level claim gets a check.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Fact-checking flow. A section draft is split into atomic claims. Each claim retrieves evidence. A verifier labels it supported, unsupported or uncertain. Supported claims pass. Unsupported ones go to a targeted revision and then back to the checker. Precision is supported divided by total.">
<defs><marker id="d352ta" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d352tb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="d352tc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Claim-level checking</text>
<rect class="bx" x="20" y="38" width="120" height="32" rx="4"/>
<text class="s mono" x="80" y="58" text-anchor="middle">section draft</text>
<path class="ln" d="M140,54 H170" marker-end="url(#d352ta)"/>
<rect class="bxa" x="172" y="38" width="130" height="32" rx="4"/>
<text class="s mono" x="237" y="58" text-anchor="middle">split into claims</text>
<path class="ln" d="M237,70 V92" marker-end="url(#d352ta)"/>
<rect class="bxa" x="172" y="94" width="130" height="32" rx="4"/>
<text class="s mono" x="237" y="114" text-anchor="middle">claim c1</text>
<path class="ln" d="M302,110 H330" marker-end="url(#d352ta)"/>
<rect class="bx" x="332" y="94" width="128" height="32" rx="4"/>
<text class="s mono" x="396" y="114" text-anchor="middle">retrieve evidence</text>
<path class="ln" d="M396,126 V148" marker-end="url(#d352ta)"/>
<rect class="bxw" x="332" y="150" width="128" height="32" rx="4"/>
<text class="s mono" x="396" y="170" text-anchor="middle">verify</text>
<path class="lo" d="M332,166 H300" marker-end="url(#d352tb)"/>
<text class="s ok" x="296" y="150" text-anchor="end">supported</text>
<path class="lw" d="M396,182 V204" marker-end="url(#d352tc)"/>
<text class="s wa" x="384" y="200" text-anchor="end">unsupported</text>
<rect class="bx" x="332" y="206" width="128" height="32" rx="4"/>
<text class="s mono" x="396" y="226" text-anchor="middle">targeted revision</text>
<path class="lw" d="M332,222 H290 V186 H360 V182" marker-end="url(#d352tc)"/>
<text class="s m" x="20" y="190">Every claim keeps its labels,</text>
<text class="s m" x="20" y="206">so revision knows what to fix.</text>
<text class="s mono ok" x="20" y="236">precision = supported / total</text>
<text class="s m" x="20" y="252">report the denominator, not just the %</text>
<text class="s m" x="20" y="274">Next section: the same check, plus the ledger.</text>
</svg>
<figcaption>Atomic claims, per-claim evidence, explicit labels, and a narrow revision loop: the document-level version of a unit test.</figcaption>
</figure>

### 7. Structured writing formats

Long documents are also data. Useful formats:

- **Markdown** for the body: headings give structure, and every renderer accepts it.
- **XML tags** for prompt envelopes (`<outline>`, `<state>`, `<section>`). They are unambiguous and cheap.
- **JSON schema** for the machine-readable layer: a `sections` array of `{title, goal, claims[], body, citations[]}`. OpenAI Structured Outputs guarantees the shape; JSON mode only guarantees valid JSON.
- **YAML/front matter** for metadata: title, audience, tone, length budget, sources.
- **JSONL/NDJSON** for streaming one section per line, so a long generation can be checkpointed and resumed.

The tradeoff is real. "Let Me Speak Freely?" finds a significant reasoning decline under format restrictions, worse with stricter constraints. Practical rule:

- Constrain the **envelope**: the plan, the section list, the metadata, the citations.
- Leave the **prose field** free: one `body: string` with no schema inside it.
- Validate after generation, repair locally (do not regenerate 5,000 words for a missing comma).
- Keep the schema small: required fields, enums, `maxLength`, and no deep nesting unless the consumer needs it.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="A tradeoff. Free prose keeps reasoning high but is hard to parse. Strict JSON is easy to parse but loses reasoning. The recommended hybrid uses a schema for the outer envelope and free prose for the body field.">
<defs><marker id="d352ua" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two axes that pull apart</text>
<path class="ln" d="M60,160 H430" marker-end="url(#d352ua)"/>
<path class="ln" d="M60,160 V44" marker-end="url(#d352ua)"/>
<text class="s m" x="245" y="182" text-anchor="middle">parseability →</text>
<text class="s m" x="20" y="135" transform="rotate(-90 20 135)">reasoning →</text>
<rect class="bxo" x="84" y="62" width="104" height="46" rx="4"/>
<text class="s mono" x="136" y="82" text-anchor="middle">free prose</text>
<text class="s m" x="136" y="98" text-anchor="middle">high reasoning</text>
<rect class="bxw" x="300" y="106" width="104" height="46" rx="4"/>
<text class="s mono" x="352" y="126" text-anchor="middle">strict JSON</text>
<text class="s m" x="352" y="142" text-anchor="middle">easy to parse</text>
<path class="la dash" d="M188,86 C240,88 270,110 300,124" marker-end="url(#d352ua)"/>
<rect class="bxa" x="150" y="206" width="180" height="46" rx="4"/>
<text class="s mono" x="240" y="226" text-anchor="middle">hybrid</text>
<text class="s m" x="240" y="242" text-anchor="middle">schema out, prose in</text>
<path class="la" d="M136,108 V196 H210 V206" marker-end="url(#d352ua)"/>
<path class="la" d="M352,152 V196 H270 V206" marker-end="url(#d352ua)"/>
<text class="s m" x="20" y="270">Constraint buys machine-readability;</text>
<text class="s m" x="20" y="286">it can cost the reasoning you wanted.</text>
</svg>
<figcaption>Put the schema around the document and keep the prose field unconstrained: parseable envelope, free reasoning inside.</figcaption>
</figure>

### 8. Style and tone control

Style is a constraint like any other, but it is soft, global, and easy to drift.

- **Define it explicitly.** A style card: audience, person (first/second/third), tense, formality, sentence length, jargon level, banned words, formatting rules. "Professional" is not a spec; "short declarative sentences, no exclamation marks, second person, explain every acronym at first use" is.
- **Show, don't only tell.** 1-2 exemplar paragraphs in the exact voice do more than ten adjectives. Put the exemplar in every section prompt, not just the first one.
- **Separate voice from content.** Draft the content plainly, then run a style pass. Or generate each section with the style exemplar and run a final homogenization pass across the whole document.
- **Use the instruction hierarchy.** System message for the persona and hard rules, user message for the task, assistant messages for the established voice. InstructGPT's lesson is that instruction following is a trained property; the system prompt is the interface to it.
- **Control decoding for the last mile.** Temperature, top-p and repetition penalties change voice and repetition. Holtzman et al. show decoding alone can dramatically change quality from the same model.
- **Measure it.** Pairwise preference against a reference, a rubric judge with the style card as the rubric, or a classifier for the target voice. Sample the start, middle and end of the document: style drift is a position effect too.

The most common failure is not "wrong tone" but "tone that changes halfway". The fix is mechanical: include the same style card and the same exemplar in every section call, then run one final pass whose only job is to make the document sound like one author.

## What is still missing

- A long-form benchmark that scores organization, factuality and consistency together; HelloBench covers organization/quality, FActScore and SAFE cover factuality, nothing covers cross-section contradiction well.
- Style drift measurement across a document, not just per response.
- Reliable length control: models still under-produce requested lengths (HelloBench) even after long-output tuning (LongWriter).
- Cost models: outline + N sections + checks + revisions is many calls; when is a single long call better?
- Citation attribution at the claim level in generation, not only post hoc (RARR is post hoc).
- How much of the "plan" can be learned instead of prompted (DOC's controller, STORM's outline curation).

## Next targets

- Build a small harness: 20 prompts × 3 pipelines (one-shot, outline-only, outline + claim check + revision), scored with atomic-fact precision and section coverage.
- A contradiction checker over an entity sheet, tested on documents with injected inconsistencies.
- A style-drift probe: same prompt, sample the first/middle/last 500 words, judge against a style card.

---

<!-- Continue appending research findings as we go -->
