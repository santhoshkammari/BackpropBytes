# 496 — Fine-Tuning vs. Prompting vs. RAG

**Part:** MLOps > LLMOps — Engineering with Foundation Models > Fine-Tuning vs. Prompting vs. RAG
**Status:** done
**Started:** 2026-12-22
**Method:** read the primary papers and vendor docs, cross-check every number, distill the decision procedure

## What we are looking at

Every LLM project reaches the same fork: the answer is not good enough, so what do you change? The prompt, the context, or the weights? The internet argues about this as if there were one winner ("RAG is dead", "fine-tuning is back"), but the three options are not the same kind of thing. They change different artifacts, fail in different ways, and are paid for in different currencies.

The long read in this section, [AI Engineering with Foundation Models](../notes/ai-engineering-with-foundation-models.html), already walks the ladder once. This note goes deeper on the evidence: what each option actually changes, what the research shows, when the research disagrees, and the procedure that survives the disagreement.

## The single core idea: three different artifacts

- **Prompting changes the request.** The weights and the index stay the same; you change the tokens sent at inference time.
- **RAG changes the context.** You add an index outside the model and retrieve evidence into the request.
- **Fine-tuning changes the weights.** You continue training the model on your data.

Everything else follows from that. Where the change lives decides how fast you can update it, who it applies to, whether you can delete it, what it costs, and how you roll it back.

| | Prompting | RAG | Fine-tuning |
|---|---|---|---|
| What changes | the request text | the retrieved context | the weights |
| State lives in | prompt logs | document index | model or adapter |
| Update speed | instant | reindex (minutes) | retrain (days) |
| Per-user isolation | yes, per request | yes, filter at retrieval | no, shared weights |
| Delete a fact | nothing stored | delete the document | cannot reliably unlearn |
| Citations | no | yes | no |
| Up-front cost | none | index and pipeline | data, GPU hours, evals |
| Per-request cost | prompt tokens | prompt plus retrieved tokens | lower prompt, model compute |
| Time to first result | minutes | days | weeks |
| Data needed | none | documents | 50 to 1,000+ labelled pairs |
| Strong at | steering, format, reasoning | knowledge, freshness, access control | behaviour, format, efficiency |

<figure class="dg">
<svg viewBox="0 0 480 238" role="img" aria-label="Three ways to close a quality gap. Prompt changes the request, RAG changes the context the model sees, fine-tuning changes the model weights. Setup cost and durability rise from left to right.">
<defs><marker id="r496a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="22" text-anchor="middle">Three ways to close a quality gap</text>
<rect class="bxo" x="16" y="40" width="140" height="104" rx="6"/>
<text x="86" y="64" text-anchor="middle">prompt</text>
<text class="s" x="86" y="86" text-anchor="middle">change the request</text>
<text class="s m" x="86" y="106" text-anchor="middle">instructions</text>
<text class="s m" x="86" y="124" text-anchor="middle">examples, format</text>
<rect class="bxa" x="170" y="40" width="140" height="104" rx="6"/>
<text x="240" y="64" text-anchor="middle">RAG</text>
<text class="s" x="240" y="86" text-anchor="middle">change the context</text>
<text class="s m" x="240" y="106" text-anchor="middle">retrieve docs</text>
<text class="s m" x="240" y="124" text-anchor="middle">cite, filter, update</text>
<rect class="bxw" x="324" y="40" width="140" height="104" rx="6"/>
<text x="394" y="64" text-anchor="middle">fine-tune</text>
<text class="s" x="394" y="86" text-anchor="middle">change the weights</text>
<text class="s m" x="394" y="106" text-anchor="middle">learn behaviour</text>
<text class="s m" x="394" y="124" text-anchor="middle">shorter prompts</text>
<path class="ln" d="M30,168 H450" marker-end="url(#r496a)"/>
<text class="s m" x="30" y="188">cheap, instant, reversible</text>
<text class="s m" x="450" y="188" text-anchor="end">expensive, slow, durable</text>
<text class="s m" x="240" y="216" text-anchor="middle">move right only when the eval says the left one is capped</text>
</svg>
<figcaption>All three target the same gap, but they change different things: the request, the context, or the weights.</figcaption>
</figure>

## What each one actually does

### Prompting: steering a frozen model

In-context learning is the original trick: the model reads instructions and a few examples and infers the task, with no gradient step ([GPT-3, Brown et al. 2020](https://arxiv.org/abs/2005.14165)). The family has grown a lot since: chain-of-thought to elicit reasoning ([Wei et al. 2022](https://arxiv.org/abs/2201.11903)), self-consistency to sample and vote over reasoning paths ([Wang et al. 2022](https://arxiv.org/abs/2203.11171)), ReAct to interleave reasoning with tool calls ([Yao et al. 2022](https://arxiv.org/abs/2210.03629)), and structured output to force a schema.

The [Prompt Report](https://arxiv.org/abs/2406.06608) catalogues 58 prompting techniques for LLMs alone. The [prompt pattern catalog](https://arxiv.org/abs/2302.11382) makes the software analogy explicit: prompts are reusable patterns, not magic words. The [pre-train, prompt, predict survey](https://arxiv.org/abs/2107.13586) frames the whole paradigm.

Prompting is the only lever that is **per-request**. That is its superpower: you can include the user's question, their history, today's date, a policy excerpt, or a one-off instruction. It is also its ceiling: the model can only use knowledge it already has or that fits in the context, and behaviour is only as consistent as the instructions.

There is a middle ground worth naming. **Soft prompts** (prompt tuning, prefix tuning, adapters) are learned vectors or modules trained with gradients while the base model stays frozen ([Lester et al. 2021](https://arxiv.org/abs/2104.08691), [Li and Liang 2021](https://arxiv.org/abs/2101.00190), [Houlsby et al. 2019](https://arxiv.org/abs/1902.00751)). They live in prompt space but are trained like weights, so they belong on the fine-tuning side of the line even though they feel like prompting.

### RAG: changing what the model can see

RAG combines a parametric model with a non-parametric memory: a dense index that a neural retriever searches at answer time ([Lewis et al. 2020](https://arxiv.org/abs/2005.11401)). The original paper motivated it with exactly the limits that matter here: models are bad at accessing and manipulating knowledge, cannot easily provide provenance, and cannot update their world knowledge without retraining.

A production RAG pipeline is four stages ([Pinecone's RAG guide](https://www.pinecone.io/learn/retrieval-augmented-generation/)):

1. **Ingestion**: load, parse, chunk, embed, and index documents with metadata.
2. **Retrieval**: embed the query, search (dense, sparse, or hybrid), optionally rewrite the query, rerank, and filter by permissions.
3. **Augmentation**: build the prompt from the retrieved passages plus instructions.
4. **Generation**: answer with the LLM, ideally with citations.

Dense retrieval itself was a real step: [DPR](https://arxiv.org/abs/2004.04906) beat a strong BM25 baseline by 9 to 19 points absolute in top-20 passage accuracy on open-domain QA. The [RAG survey](https://arxiv.org/abs/2312.10997) tracks the field from naive RAG to advanced and modular RAG.

The interesting engineering is in the variants that fix specific failures:

- **Self-RAG** trains the model to decide when to retrieve and to critique its own passages and answers with reflection tokens ([Asai et al. 2023](https://arxiv.org/abs/2310.11511)).
- **CRAG** adds a lightweight retrieval evaluator and falls back to web search when the local corpus looks bad ([Yan et al. 2024](https://arxiv.org/abs/2401.15884)).
- **Adaptive-RAG** routes queries by complexity: no retrieval, single-step, or multi-step ([Jeong et al. 2024](https://arxiv.org/abs/2403.14403)).
- **GraphRAG** builds an entity graph and community summaries for global questions that retrieval cannot answer from a few chunks ([Edge et al. 2024](https://arxiv.org/abs/2404.16130)).

RAG does not teach the model anything. It changes what the model sees. That is why it is the right tool for knowledge that is private, fresh, per-user, citable, or must be deletable, and the wrong tool for teaching a style or a skill.

It also has two separate failure surfaces, and conflating them wastes weeks. As the [OpenAI accuracy guide](https://platform.openai.com/docs/guides/optimizing-llm-accuracy) puts it: retrieval can supply the wrong context, or too much irrelevant context that drowns out the right answer; and the model can get the right context and still do the wrong thing with it. Retrieval failures are fixed in the index and ranker. Generation failures are fixed in the prompt or the weights.

The [seven failure points](https://arxiv.org/abs/2401.05856) experience report adds the uncomfortable operational lesson: RAG validation is only feasible during operation, and robustness evolves rather than being designed in at the start. You do not know your recall until real queries arrive.

### Fine-tuning: changing the model

Fine-tuning continues training on your data. The variants matter:

- **Full fine-tuning** updates every weight. Most expressive, most expensive, most prone to forgetting.
- **Supervised fine-tuning (SFT) / instruction tuning** trains on (instruction, response) pairs ([instruction tuning survey](https://arxiv.org/abs/2308.10792)).
- **Parameter-efficient fine-tuning (PEFT)**: adapters, prefix tuning, prompt tuning, IA3, LoRA, QLoRA, DoRA ([PEFT survey](https://arxiv.org/abs/2403.14608)).
- **Preference tuning**: RLHF with a reward model, or DPO which turns the RLHF objective into a simple classification loss ([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)).
- **Distillation**: train a smaller model on a larger model's outputs, optionally with rationales ([Distilling step-by-step](https://arxiv.org/abs/2305.02301)).

The scale of PEFT is the reason it is the default:

- LoRA freezes the base weights and learns low-rank matrices, cutting trainable parameters by **10,000x** and GPU memory by **3x** versus full fine-tuning of GPT-3 175B, with no extra inference latency ([Hu et al. 2021](https://arxiv.org/abs/2106.09685)).
- QLoRA backpropagates through a frozen 4-bit model into LoRA adapters, enough to fine-tune a **65B** model on a **single 48GB GPU** while preserving 16-bit fine-tuning quality; Guanaco reached **99.3%** of ChatGPT on the Vicuna benchmark after **24 hours** on one GPU ([Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)).

Why fine-tune at all? OpenAI's guide gives two reasons: to improve accuracy on a specific task (a "learned memory" problem) and to improve efficiency (same accuracy for fewer tokens or a smaller model). Those are different goals and they lead to different data and different success metrics.

How much data? The honest answer is "it depends, but quality dominates":

- OpenAI's guide says start with **50+ examples**, evaluate, then scale only if the gap is consistency rather than context, and keep a hold-out set.
- Google's [Vertex AI tuning guide](https://cloud.google.com/vertex-ai/generative-ai/docs/models/tune-models) says **100 examples or more**, with SFT typically at hundreds to thousands of examples.
- LIMA needed only **1,000** carefully curated examples to make a 65B model a strong instruction follower, and its responses were equivalent or preferred to GPT-4 in **43%** of cases ([Zhou et al. 2023](https://arxiv.org/abs/2305.11206)).

Fine-tuning is not a knowledge store. It is a behaviour shaper, a formatter, a domain-skill teacher, and an efficiency tool. The next two sections are the evidence for that split.

## The knowledge axis: RAG wins

If the gap is "the model does not know X", retrieval is the reliable answer.

- [Ovadia et al. 2023](https://arxiv.org/abs/2312.05934) compared unsupervised fine-tuning (continued pretraining) with RAG across knowledge-intensive tasks. RAG consistently won, for knowledge seen during training and for entirely new knowledge. The models struggled to learn new facts from fine-tuning, and repeating the same fact in many variations helped.
- [Gekhman et al. 2024](https://arxiv.org/abs/2405.05904) did the controlled version with supervised fine-tuning: examples that introduced new knowledge were learned significantly slower than examples consistent with the model's existing knowledge. Worse, as those new-knowledge examples were eventually learned, the model's tendency to hallucinate rose linearly. Their conclusion: LLMs mostly acquire facts in pretraining, and fine-tuning teaches them to use what they have.
- [Lewis et al. 2020](https://arxiv.org/abs/2005.11401) is the constructive version: keep knowledge in an updatable index, retrieve it, and get more factual, more specific, more diverse generation plus provenance.

Does that mean never fine-tune for knowledge? No, it means fine-tuning for knowledge is expensive and weak. The better hybrid is to fine-tune the *use* of retrieved knowledge. [RAFT](https://arxiv.org/abs/2403.10131) trains the model on questions with a mix of relevant and distractor documents, teaching it to ignore the distractors and quote the right passage, and it improves in-domain RAG on PubMed, HotpotQA and Gorilla.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A map with knowledge on the horizontal axis and behaviour on the vertical axis. Prompting sits in the middle and moves both a little. RAG sits far right on knowledge. Fine-tuning sits high on behaviour. Fine-tuning plus RAG sits at the top right.">
<defs><marker id="r496b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="22" text-anchor="middle">What gap are you closing?</text>
<path class="ln" d="M70,250 H452" marker-end="url(#r496b)"/>
<path class="ln" d="M70,250 V48" marker-end="url(#r496b)"/>
<text class="s m" x="452" y="270" text-anchor="end">knowledge: what it can see</text>
<text class="s m" x="34" y="160" text-anchor="middle" transform="rotate(-90 34 160)">behaviour: how it answers</text>
<rect class="bxo" x="180" y="170" width="110" height="40" rx="6"/>
<text class="s" x="235" y="195" text-anchor="middle">prompt</text>
<rect class="bxa" x="330" y="180" width="100" height="40" rx="6"/>
<text class="s" x="380" y="205" text-anchor="middle">RAG</text>
<rect class="bxw" x="100" y="80" width="120" height="40" rx="6"/>
<text class="s" x="160" y="105" text-anchor="middle">fine-tune</text>
<rect class="bxo" x="330" y="70" width="130" height="40" rx="6"/>
<text class="s" x="395" y="95" text-anchor="middle">fine-tune + RAG</text>
<path class="ln dash" d="M290,196 H326" marker-end="url(#r496b)"/>
<text class="s m" x="300" y="186" text-anchor="middle">add RAG</text>
<path class="ln dash" d="M206,170 L176,124" marker-end="url(#r496b)"/>
<text class="s m" x="152" y="150" text-anchor="end">add training</text>
<text class="s m" x="235" y="232" text-anchor="middle">steers both a little</text>
<text class="s m" x="380" y="244" text-anchor="middle">facts, freshness, citations</text>
<text class="s m" x="230" y="105">format, tone, speed</text>
<text class="s m" x="395" y="130" text-anchor="middle">the usual end state</text>
</svg>
<figcaption>RAG moves along knowledge, fine-tuning moves along behaviour, prompting nudges both. The axes are independent, so you can move on one without the other.</figcaption>
</figure>

## The behaviour axis: fine-tuning wins

If the gap is "the model can do it, but not consistently, in our format, at our cost", fine-tuning is the strong lever.

- [InstructGPT](https://arxiv.org/abs/2203.02155) is the canonical result: a fine-tuned **1.3B** model was preferred by humans over the **175B** base GPT-3. Behaviour is cheaper to buy with fine-tuning than with scale.
- [LIMA](https://arxiv.org/abs/2305.11206) shows how little is needed: 1,000 curated examples, no RL, strong instruction following and format adherence.
- [QLoRA](https://arxiv.org/abs/2305.14314) shows it fits on one GPU, and [LoRA](https://arxiv.org/abs/2106.09685) shows it adds no inference latency.
- [T-Few](https://arxiv.org/abs/2205.05638) compared few-shot in-context learning with few-shot PEFT under matched conditions: PEFT was both more accurate and dramatically cheaper, reached super-human performance on the RAFT benchmark, and beat the prior state of the art by 6 points absolute.

There is a real trade-off inside fine-tuning. [Biderman et al. 2024](https://arxiv.org/abs/2405.09673) compared LoRA and full fine-tuning on code and math: in standard low-rank settings LoRA substantially underperformed full fine-tuning in-domain, but it better preserved the base model's performance outside the target domain, and it mitigated forgetting more than weight decay or dropout. Full fine-tuning learned perturbations with rank **10 to 100x** greater than typical LoRA. So: full fine-tuning when you need maximum adaptation and can afford regression testing; LoRA when you want to keep what the model already knows.

That trade-off is also a safety issue. [Qi et al. 2023](https://arxiv.org/abs/2310.03693) jailbroke GPT-3.5 Turbo's safety guardrails by fine-tuning on only **10** adversarially designed examples, for **less than $0.20** through the API. Benign, commonly used datasets also degraded safety alignment, just less. If you fine-tune an aligned model, you own re-evaluating its safety afterwards.

## Where the evidence seems to disagree

Direct comparisons exist, and they do not agree. That is informative if you read what each one varied.

| Study | Task | Result | Why |
|---|---|---|---|
| [Dodgson et al. 2023](https://arxiv.org/abs/2311.05903) | 100 questions about events after the model's cutoff | RAG > fine-tuned > base | Knowledge task, facts the model never saw |
| [Mental health study 2025](https://arxiv.org/abs/2503.24307) | Emotion and condition classification | Fine-tuning 91% / 80% vs 40 to 68% for prompting and RAG | Behaviour task with lots of labels; RAG adds little when the label is in the text already |
| [Metaphor study 2025](https://arxiv.org/abs/2509.24866) | Metaphor identification | Fine-tuning median F1 0.79; strong closed models also high | Task skill, not fresh facts |
| [Li et al. 2024](https://arxiv.org/abs/2407.16833) | Long-context QA | Long context beats RAG when resourced enough, but RAG is much cheaper | Same information, different cost and attention budget |
| [Yu et al. 2024](https://arxiv.org/abs/2409.01666) | Long-context QA | Order-preserving RAG beats long context at a sweet spot with far fewer tokens | More context is not monotonically better; inverted U |
| [Mosbach et al. 2023](https://arxiv.org/abs/2305.16938) | Few-shot adaptation, 125M to 30B | Fine-tuning generalizes out-of-domain as well as ICL once models, examples and parameter counts are matched | Earlier comparisons were confounded by model size |

The pattern: RAG wins when the missing ingredient is **knowledge**; fine-tuning wins when it is **behaviour or a narrow skill with labels**; long context is a cost/attention trade, not a free upgrade. When a benchmark says otherwise, check which of those it actually measured, and whether the comparison controlled the model, the examples and the budget.

## The decision procedure

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Decision ladder. Start with a prompt and an eval set. If it is good enough, ship. If not, ask what is missing. A knowledge gap leads to RAG. A behaviour or cost gap leads to fine-tuning. Then combine and re-evaluate.">
<defs><marker id="r496c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r496d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="34" width="200" height="40" rx="6"/>
<text x="240" y="59" text-anchor="middle">1. prompt + eval set</text>
<path class="ln" d="M240,74 V92" marker-end="url(#r496c)"/>
<rect class="bx" x="160" y="94" width="160" height="34" rx="17"/>
<text class="s" x="240" y="116" text-anchor="middle">good enough?</text>
<path class="lo" d="M320,111 H356" marker-end="url(#r496d)"/>
<text class="s ok" x="338" y="104" text-anchor="middle">yes</text>
<rect class="bxo" x="358" y="92" width="104" height="38" rx="6"/>
<text x="410" y="116" text-anchor="middle">ship</text>
<path class="ln" d="M240,128 V150" marker-end="url(#r496c)"/>
<text class="s m" x="248" y="144">no</text>
<rect class="bx" x="150" y="152" width="180" height="34" rx="17"/>
<text class="s" x="240" y="174" text-anchor="middle">what is missing?</text>
<path class="la" d="M210,186 L150,214" marker-end="url(#r496c)"/>
<text class="s ac" x="150" y="202" text-anchor="middle">knowledge</text>
<path class="lw" d="M270,186 L330,214" marker-end="url(#r496c)"/>
<text class="s wa" x="342" y="202" text-anchor="middle">behaviour / cost</text>
<rect class="bxa" x="16" y="216" width="212" height="76" rx="6"/>
<text x="122" y="242" text-anchor="middle">2. add RAG</text>
<text class="s m" x="122" y="264" text-anchor="middle">private, fresh, cited</text>
<text class="s m" x="122" y="282" text-anchor="middle">per-user access</text>
<rect class="bxw" x="252" y="216" width="212" height="76" rx="6"/>
<text x="358" y="242" text-anchor="middle">3. fine-tune</text>
<text class="s m" x="358" y="264" text-anchor="middle">format, tone, skill</text>
<text class="s m" x="358" y="282" text-anchor="middle">shorter prompt</text>
<text class="s m" x="240" y="326" text-anchor="middle">then combine: fine-tune the model to use retrieved context well</text>
</svg>
<figcaption>The ladder is a default, not a law: move right only when the eval shows the cheaper lever is capped.</figcaption>
</figure>

The steps, in order:

0. **Define the task, the metric, and the cost of being wrong.** A 2% error rate is fine for a brainstorming tool and unacceptable for a policy assistant. Build a golden set of at least a few dozen real examples with references before choosing anything.
1. **Prompt baseline.** Zero-shot, then few-shot, then chain-of-thought, then a strict output format. Measure. This is also the cheapest way to discover that the task is impossible as specified.
2. **Error analysis.** Sort failures into buckets: missing knowledge, stale knowledge, wrong format, wrong tone, bad retrieval, too slow, too expensive. Do not skip this; the bucket picks the lever.
3. **Oracle-context test for knowledge failures.** Put the correct document in the prompt by hand. If the model now answers correctly, the problem is retrieval, so build RAG. If it still fails, the problem is the model's ability to use the context, so improve the prompt or fine-tune.
4. **If knowledge: add RAG.** Evaluate retrieval separately from generation (recall@k, context precision, then faithfulness and answer relevance). Tune chunking, hybrid search, reranking and metadata filters before you touch the generator.
5. **If behaviour: exhaust the prompt first, then fine-tune.** Add examples and constraints. When the prompt becomes a maintenance burden or the model still drifts, collect 50 to 1,000 representative pairs and train a LoRA. Keep a hold-out set and a safety eval.
6. **If economics: route, cache, distill.** A small fine-tuned model can match a large prompted one on a narrow task at a fraction of the cost; a router can send easy requests to the cheap model.
7. **Combine and re-evaluate.** The end state is usually RAG for knowledge, a fine-tuned model for behaviour, and a prompt for the request-specific part. Then run the regression suite, A/B test with guardrails, and monitor.

A rule of thumb for time: prompt changes are minutes to days, RAG is days to weeks, fine-tuning is weeks to months once you count data collection and evaluation.

## Cost: a crossover, not a slogan

Let `N` be requests per month, `Lin` and `Lout` input and output tokens, `p` the price per token, `Lr` retrieved tokens, `Cidx` the monthly index cost, and `Cft` the one-off training cost plus adapter hosting.

- Prompting: `N * ((Lin + Lout) * p)`
- RAG: `N * ((Lin + Lr + Lout) * p) + Cidx`
- Fine-tuning: `N * ((Lin' + Lout) * p) + Cft`

Fine-tuning wins on cost when the prompt you remove is worth more than the training you add:

`N * ((Lin - Lin') * p) > Cft + hosting`

That is a **volume** condition, which is why fine-tuning is an efficiency play at scale and a waste at low traffic. RAG's cost is the opposite shape: a modest fixed index cost plus extra tokens on every request, but re-indexing is cheap, so it wins when knowledge changes often and retraining would repeat. Prompting has no fixed cost and the highest per-request token cost when the prompt is long, which is exactly why prompt compression and prompt caching exist.

Latency follows the same shape. Retrieval adds a network hop and more input tokens; fine-tuning can shorten the prompt and allow a smaller model. Neither is automatically faster; measure p95, not the average.

## Hybrid patterns

The three are layers, not alternatives:

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A stack for one request. At the bottom is the user question, then the prompt layer (rules, examples, format), then the RAG layer (retrieve, rerank, filter), then the fine-tuned model, and at the top the answer with citations. Notes on the right say the prompt changes in minutes, the index is updatable, and the weights change slowly.">
<defs><marker id="r496e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="30" y="26" width="290" height="36" rx="6"/>
<text x="175" y="49" text-anchor="middle">answer + citations</text>
<rect class="bxw" x="30" y="78" width="290" height="40" rx="6"/>
<text x="175" y="103" text-anchor="middle">fine-tuned model: behaviour</text>
<rect class="bxa" x="30" y="142" width="290" height="40" rx="6"/>
<text x="175" y="167" text-anchor="middle">RAG: retrieve, rerank, filter</text>
<rect class="bxo" x="30" y="206" width="290" height="40" rx="6"/>
<text x="175" y="231" text-anchor="middle">prompt: rules, examples, format</text>
<rect class="bx" x="30" y="258" width="290" height="30" rx="6"/>
<text class="s" x="175" y="278" text-anchor="middle">user question</text>
<path class="ln" d="M175,258 V248" marker-end="url(#r496e)"/>
<path class="ln" d="M175,206 V184" marker-end="url(#r496e)"/>
<path class="ln" d="M175,142 V120" marker-end="url(#r496e)"/>
<path class="ln" d="M175,78 V64" marker-end="url(#r496e)"/>
<text class="s m" x="334" y="49">grounded output</text>
<text class="s m" x="334" y="103">slow to change</text>
<text class="s m" x="334" y="167">update the index</text>
<text class="s m" x="334" y="231">change in minutes</text>
<text class="s m" x="334" y="278">per request</text>
</svg>
<figcaption>One request, all three levers: the prompt steers, the index supplies knowledge, and the fine-tuned model supplies consistent behaviour.</figcaption>
</figure>

The patterns that show up in production:

- **Prompt + RAG** is the default assistant. Most production LLM applications use retrieval ([BAIR: 60% of LLM applications use RAG, 30% use multi-step chains](https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/)).
- **Fine-tune + RAG** is the upgrade when the model ignores or over-trusts context. RAFT teaches distractor resistance; Self-RAG teaches when to retrieve and how to critique.
- **Fine-tune the retriever or reranker** is often the highest-ROI fine-tune in a RAG system. A domain-tuned embedding model improves recall for every downstream answer, and small contrastive datasets with expert-augmented scores already help ([Lu et al. 2024](https://arxiv.org/abs/2408.11868)).
- **Fine-tune a router** to pick no-retrieval, single-step or multi-step per query (Adaptive-RAG, Self-Route in [Li et al. 2024](https://arxiv.org/abs/2407.16833)).
- **Distill** the final behaviour into a smaller model once the pipeline is stable.

## Traps

1. **Fine-tuning to add facts.** Slow to learn, quick to go stale, no citations, raises hallucination, impossible to delete. Use RAG ([Ovadia](https://arxiv.org/abs/2312.05934), [Gekhman](https://arxiv.org/abs/2405.05904)).
2. **RAG without retrieval evaluation.** You tune the generator while the retriever silently returns the wrong chunks. Measure recall@k and context precision first.
3. **Context stuffing.** More retrieved chunks is not better: performance peaks and then declines ([Yu et al.](https://arxiv.org/abs/2409.01666)), and models attend least to the middle ([Liu et al.](https://arxiv.org/abs/2307.03172)).
4. **Prompt sprawl.** Prompts are holistic: one added sentence can change unrelated behaviour. Version them, regression-test them, and roll back like code.
5. **Unfair comparisons.** Different base models, example counts or budgets invalidate the comparison ([Mosbach et al.](https://arxiv.org/abs/2305.16938)).
6. **Bad or unrepresentative training data.** Fine-tuning on data that does not match production inputs is the most common pitfall in OpenAI's guide.
7. **Forgetting and safety drift.** Fine-tuning can degrade other capabilities and safety alignment, even with benign data ([Biderman et al.](https://arxiv.org/abs/2405.09673), [Qi et al.](https://arxiv.org/abs/2310.03693)).
8. **Trusting imitation.** Distilling a stronger model's style does not transfer its capability ([Gudibande et al. 2023](https://arxiv.org/abs/2305.15717)).
9. **One judge, one number.** LLM judges prefer longer answers and their own family's outputs. Use rubrics, multiple judges, and human samples.
10. **Skipping the baseline.** Teams build a vector database, a reranker and a training pipeline, then discover a better prompt would have solved it in an afternoon.

## Evaluating the choice fairly

- **Control the variables.** Same base model, same examples, same token budget, same eval set.
- **Separate the stages.** For RAG, report retrieval recall and answer faithfulness separately, not just end-to-end accuracy. [RAGAS](https://arxiv.org/abs/2309.15217) is a useful starting point for reference-free metrics (faithfulness, answer relevance, context precision and recall), but it is a proxy, not a verdict.
- **Include cost and latency.** A 2-point accuracy gain that triples p95 latency may lose.
- **Hold out and check contamination.** If the eval questions leaked into the fine-tuning set or the retrieval corpus, the numbers are fiction.
- **Run a safety eval before and after fine-tuning.**
- **A/B test online** with guardrails once offline numbers are close.

## Ops and governance

The choice changes what you operate:

- **Versioning**: prompt files, datasets, adapter weights, and index snapshots all need versions and a rollback path. Model registries were built for weights; LLMOps adds prompt and index registries.
- **Access control**: RAG can enforce per-user permissions at retrieval time. Fine-tuned weights cannot. If different users may see different data, retrieval is the only clean answer.
- **Deletion and compliance**: deleting a document from an index is easy. Unlearning a fact from weights is not reliable. Regulated data belongs in RAG, or in neither.
- **PII**: fine-tuning bakes data into weights that may leak it back; RAG can redact at retrieval and log what was used.
- **Monitoring**: retrieval hit rate and groundedness for RAG; refusal rate, format validity and regressions for fine-tuned models; token cost and cache hit rate for prompts.
- **Model drift from the vendor**: you did not train the base model, but the provider can update it. Pin snapshots and re-run evals on upgrades ([OpenAI production best practices](https://platform.openai.com/docs/guides/production-best-practices)).

## The 2026 picture

- **Hosted fine-tuning is consolidating.** OpenAI's docs say its self-serve fine-tuning API and dashboard shut down on **December 15, 2026**, with existing fine-tuned models usable until their base models shut down; the docs point users to few-shot prompting and distillation as alternatives ([OpenAI fine-tuning guide](https://platform.openai.com/docs/guides/fine-tuning)). Google's Vertex AI still offers supervised, preference and reinforcement fine-tuning ([Vertex AI tuning guide](https://cloud.google.com/vertex-ai/generative-ai/docs/models/tune-models)).
- **Open weights make fine-tuning ordinary.** LoRA and QLoRA on one GPU removed the capital barrier; the remaining barrier is data and evaluation, not compute.
- **Long context did not kill RAG.** It changed the break-even. Long context wins on average quality when you can afford it; RAG wins on cost, and a router can have both ([Li et al. 2024](https://arxiv.org/abs/2407.16833)). Attention limits and the inverted-U effect keep retrieval relevant even when the whole corpus fits ([Yu et al. 2024](https://arxiv.org/abs/2409.01666), [Liu et al. 2023](https://arxiv.org/abs/2307.03172)).
- **The unit of decision is the component, not the product.** Modern systems are compound: a router, a retriever, a fine-tuned formatter, a prompt, a verifier. Choose a method per component.

## Sources

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020) https://arxiv.org/abs/2005.11401
- Gao et al., *Retrieval-Augmented Generation for Large Language Models: A Survey* (2023) https://arxiv.org/abs/2312.10997
- Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (2020) https://arxiv.org/abs/2004.04906
- Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023) https://arxiv.org/abs/2307.03172
- Asai et al., *Self-RAG* (2023) https://arxiv.org/abs/2310.11511
- Zhang et al., *RAFT: Adapting Language Model to Domain Specific RAG* (2024) https://arxiv.org/abs/2403.10131
- Lu et al., *Improving embedding with contrastive fine-tuning on small datasets with expert-augmented scores* (2024) https://arxiv.org/abs/2408.11868
- Barnett et al., *Seven Failure Points When Engineering a Retrieval Augmented Generation System* (2024) https://arxiv.org/abs/2401.05856
- Es et al., *RAGAS: Automated Evaluation of Retrieval Augmented Generation* (2023) https://arxiv.org/abs/2309.15217
- Edge et al., *From Local to Global: A Graph RAG Approach* (2024) https://arxiv.org/abs/2404.16130
- Yan et al., *Corrective Retrieval Augmented Generation* (2024) https://arxiv.org/abs/2401.15884
- Jeong et al., *Adaptive-RAG* (2024) https://arxiv.org/abs/2403.14403
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021) https://arxiv.org/abs/2106.09685
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023) https://arxiv.org/abs/2305.14314
- Biderman et al., *LoRA Learns Less and Forgets Less* (2024) https://arxiv.org/abs/2405.09673
- Liu et al., *Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey* (2024) https://arxiv.org/abs/2403.14608
- Ouyang et al., *Training language models to follow instructions with human feedback* (2022) https://arxiv.org/abs/2203.02155
- Zhou et al., *LIMA: Less Is More for Alignment* (2023) https://arxiv.org/abs/2305.11206
- Rafailov et al., *Direct Preference Optimization* (2023) https://arxiv.org/abs/2305.18290
- Zhang et al., *Instruction Tuning for Large Language Models: A Survey* (2023) https://arxiv.org/abs/2308.10792
- Liu et al., *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning* (2022) https://arxiv.org/abs/2205.05638
- Mosbach et al., *Few-shot Fine-tuning vs. In-context Learning: A Fair Comparison and Evaluation* (2023) https://arxiv.org/abs/2305.16938
- Ovadia et al., *Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs* (2023) https://arxiv.org/abs/2312.05934
- Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* (2024) https://arxiv.org/abs/2405.05904
- Qi et al., *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* (2023) https://arxiv.org/abs/2310.03693
- Gudibande et al., *The False Promise of Imitating Proprietary LLMs* (2023) https://arxiv.org/abs/2305.15717
- Hsieh et al., *Distilling Step-by-Step* (2023) https://arxiv.org/abs/2305.02301
- Dodgson et al., *Establishing Performance Baselines in Fine-Tuning, RAG and Soft-Prompting* (2023) https://arxiv.org/abs/2311.05903
- *A Systematic Evaluation of LLM Strategies for Mental Health Text Analysis: Fine-tuning vs. Prompt Engineering vs. RAG* (2025) https://arxiv.org/abs/2503.24307
- *Metaphor identification using large language models: A comparison of RAG, prompt engineering, and fine-tuning* (2025) https://arxiv.org/abs/2509.24866
- Li et al., *Retrieval Augmented Generation or Long-Context LLMs?* (2024) https://arxiv.org/abs/2407.16833
- Yu et al., *In Defense of RAG in the Era of Long-Context Language Models* (2024) https://arxiv.org/abs/2409.01666
- Brown et al., *Language Models are Few-Shot Learners* (2020) https://arxiv.org/abs/2005.14165
- Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022) https://arxiv.org/abs/2201.11903
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning* (2022) https://arxiv.org/abs/2203.11171
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022) https://arxiv.org/abs/2210.03629
- Schulhoff et al., *The Prompt Report* (2024) https://arxiv.org/abs/2406.06608
- White et al., *A Prompt Pattern Catalog* (2023) https://arxiv.org/abs/2302.11382
- Liu et al., *Pre-train, Prompt, and Predict: A Systematic Survey of Prompting Methods in NLP* (2021) https://arxiv.org/abs/2107.13586
- Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning* (2021) https://arxiv.org/abs/2104.08691
- Li and Liang, *Prefix-Tuning* (2021) https://arxiv.org/abs/2101.00190
- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (2019) https://arxiv.org/abs/1902.00751
- Zaharia et al., *The Shift from Models to Compound AI Systems* (2024) https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/
- OpenAI, *Optimizing LLM Accuracy* https://platform.openai.com/docs/guides/optimizing-llm-accuracy
- OpenAI, *Fine-tuning* https://platform.openai.com/docs/guides/fine-tuning
- Google Cloud, *Introduction to tuning* https://cloud.google.com/vertex-ai/generative-ai/docs/models/tune-models
- Pinecone, *Retrieval-Augmented Generation (RAG)* https://www.pinecone.io/learn/retrieval-augmented-generation/
- Hugging Face, *PEFT* https://huggingface.co/docs/peft/index

## Recall

1. Which lever do you pull to add a fact the model never saw, and why not the other two?
2. Which lever do you pull to make every answer a strict JSON object with a fixed tone?
3. Why can fine-tuning on new facts make hallucination worse?
4. When is fine-tuning cheaper than prompting at inference time?
5. What is the oracle-context test and what does it tell you?

<details><summary>Answers</summary>

1. RAG. Prompting can only use facts that fit in the context and that you supply; fine-tuning learns new facts slowly and unreliably, cannot cite them, and goes stale.
2. Fine-tuning, after a strict prompt fails. Format and tone are behaviour, and behaviour is what fine-tuning changes; RAG only changes what the model sees.
3. The model is trained to produce facts it cannot ground in its own knowledge, so it learns the behaviour of answering anyway. Gekhman et al. found hallucination tendency rises linearly as new-knowledge examples are learned.
4. When the fine-tuned model has a much shorter prompt or is much smaller, and request volume is high enough that the saved per-request tokens repay the training cost: `N * (saved tokens * price) > training cost + hosting`.
5. Put the correct document in the prompt by hand. If the model answers correctly, your problem is retrieval (build RAG). If it still fails, your problem is the model's ability to use context (improve the prompt or fine-tune).

</details>
