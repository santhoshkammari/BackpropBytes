# 489 — The Shift from Training to Integration

**Part:** 12 MLOps > LLMOps — Engineering with Foundation Models
**Status:** done
**Started:** 2026-12-22
**Method:** Section long read (ch15/08) → primary sources (MLOps whitepapers and surveys, LLMOps vendor docs, evaluation/cost/serving papers, security standards) → report

## The short version

For a decade, "doing AI" meant training a model: collect labels, engineer features, run the training loop, tune hyperparameters, deploy the artifact, watch for drift, retrain. Foundation models cut the training step out of most application work. You call a model that somebody else trained, and the engineering moves to what surrounds it: prompts, retrieval, evaluation, caching, routing, safety, cost.

That is the shift this topic is about. It does not make operations easier. It moves the operational surface, and it changes which artifact you actually own.

## What MLOps actually is

Google Cloud defines MLOps as "an ML engineering culture and practice that aims at unifying ML system development (Dev) and ML system operation (Ops)" (https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning). Three ideas separate it from plain DevOps:

- CI in ML is not only about code: it also validates data schemas and model quality.
- CD ships not just a package but a training pipeline that can produce a model.
- CT (continuous training) retrains automatically when new data arrives. It is the step with no DevOps equivalent.

Google's maturity levels are still a useful ladder: level 0 (manual process), level 1 (ML pipeline automation, which is CT), level 2 (CI/CD pipeline automation).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Classic MLOps loop: data feeds training (a pipeline with continuous training), training produces a model that is evaluated on a held-out set, then deployed and monitored; drift sends it back to retraining.">
<defs><marker id="r489a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Classic MLOps loop</text>
<rect class="bx" x="20" y="40" width="110" height="52" rx="6"/>
<text x="75" y="62" text-anchor="middle">data</text>
<text class="s m" x="75" y="80" text-anchor="middle">labels + features</text>
<path class="ln" d="M130,66 H154" marker-end="url(#r489a)"/>
<rect class="bx" x="156" y="40" width="110" height="52" rx="6"/>
<text x="211" y="62" text-anchor="middle">train</text>
<text class="s m" x="211" y="80" text-anchor="middle">pipeline + CT</text>
<path class="ln" d="M266,66 H290" marker-end="url(#r489a)"/>
<rect class="bx" x="292" y="40" width="124" height="52" rx="6"/>
<text x="354" y="62" text-anchor="middle">evaluate</text>
<text class="s m" x="354" y="80" text-anchor="middle">held-out test set</text>
<path class="ln" d="M354,92 V146" marker-end="url(#r489a)"/>
<rect class="bx" x="292" y="148" width="124" height="52" rx="6"/>
<text x="354" y="170" text-anchor="middle">deploy</text>
<text class="s m" x="354" y="188" text-anchor="middle">serve the model</text>
<path class="ln" d="M292,174 H268" marker-end="url(#r489a)"/>
<rect class="bx" x="156" y="148" width="110" height="52" rx="6"/>
<text x="211" y="170" text-anchor="middle">monitor</text>
<text class="s m" x="211" y="188" text-anchor="middle">drift, decay</text>
<path class="ln" d="M156,174 H75 V94" marker-end="url(#r489a)"/>
<text class="s m" x="84" y="138">retrain</text>
<text class="s m" x="16" y="242">CT (continuous training) is the step DevOps does not have.</text>
</svg>
<figcaption>The model sits in the middle: data trains it, tests gate it, monitoring sends it back for retraining.</figcaption>
</figure>

The reason MLOps is heavy is not the model. Sculley et al. ("Hidden Technical Debt in Machine Learning Systems", 2015) describe ML systems as carrying every normal software-maintenance problem plus ML-specific ones: entanglement under the CACE principle ("Changing Anything Changes Everything"), undeclared consumers, pipeline jungles, configuration debt, glue code and hidden feedback loops (https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf). In a live system, the model is one box in a long graph.

The 2022 survey by Paleyes, Urma and Lawrence reviewed published deployment case studies and found challenges at every stage of the workflow: data management, model learning, verification, deployment, monitoring, updating, plus ethics, law, trust and security (https://arxiv.org/abs/2011.09926). One number grounds the whole topic: citing a Gartner report, the majority of companies took between 8 and 90 days to deploy a single model, and 18% took even longer; an IDC survey of 2,473 organizations found a significant share of AI deployments failing, citing lack of expertise, biased data and high cost. Kreuzberger et al. 2023 add a formal definition with principles, components, roles and architecture (https://arxiv.org/abs/2205.02302).

So the MLOps baseline is: you own the model, you run a training pipeline, and you operate a long-lived system around it.

## The model stops being the artifact

With foundation models the model is usually a dependency: an API from OpenAI, Anthropic or Google, or open weights served by someone who didn't train them either. Microsoft's GenAIOps guidance puts the change in one sentence: "The key asset in traditional machine learning is the trained and deployed model... With generative AI solutions, a key aspect of the solution is the prompt provided to the generative model" (https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/genaiops-for-mlops). The prompt, the orchestrator that builds it, and the grounding data it pulls in become the thing you version and govern.

Microsoft defines LLMOps as "the collection of tools and processes that manages the end-to-end process of developing, deploying, and maintaining LLM-based applications" (https://learn.microsoft.com/en-us/ai/playbook/technology-guidance/generative-ai/mlops-in-openai/). Its workflow splits into two loops:

- **Inner loop** (build): data curation, experimentation, evaluation.
- **Outer loop** (run): validate and deploy, inference, monitor, feedback and data collection.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two loops. Inner loop: data curation, experimentation, evaluation. Outer loop: deploy, inference, monitor, feedback and data collection. Evaluation gates deployment, and production feedback becomes new data for the inner loop.">
<defs><marker id="r489b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r489c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Two loops, not one pipeline</text>
<rect class="bx dash" x="16" y="32" width="448" height="100" rx="8"/>
<text class="h" x="28" y="52">inner loop: build</text>
<rect class="bx" x="28" y="62" width="130" height="44" rx="6"/>
<text class="s" x="93" y="89" text-anchor="middle">data curation</text>
<path class="ln" d="M158,84 H172" marker-end="url(#r489b)"/>
<rect class="bx" x="174" y="62" width="130" height="44" rx="6"/>
<text class="s" x="239" y="89" text-anchor="middle">experimentation</text>
<path class="ln" d="M304,84 H318" marker-end="url(#r489b)"/>
<rect class="bxa" x="320" y="62" width="130" height="44" rx="6"/>
<text class="s" x="385" y="89" text-anchor="middle">evaluation</text>
<path class="la" d="M240,132 V164" marker-end="url(#r489c)"/>
<text class="s ac" x="248" y="152">ship</text>
<rect class="bx dash" x="16" y="168" width="448" height="100" rx="8"/>
<text class="h" x="28" y="188">outer loop: run</text>
<rect class="bx" x="28" y="198" width="100" height="44" rx="6"/>
<text class="s" x="78" y="225" text-anchor="middle">deploy</text>
<path class="ln" d="M128,220 H138" marker-end="url(#r489b)"/>
<rect class="bx" x="140" y="198" width="100" height="44" rx="6"/>
<text class="s" x="190" y="225" text-anchor="middle">inference</text>
<path class="ln" d="M240,220 H250" marker-end="url(#r489b)"/>
<rect class="bx" x="252" y="198" width="100" height="44" rx="6"/>
<text class="s" x="302" y="225" text-anchor="middle">monitor</text>
<path class="ln" d="M352,220 H362" marker-end="url(#r489b)"/>
<rect class="bx" x="364" y="198" width="100" height="44" rx="6"/>
<text class="s" x="414" y="219" text-anchor="middle">feedback &amp;</text>
<text class="s" x="414" y="235" text-anchor="middle">data collection</text>
<path class="ln dash" d="M414,198 V136" marker-end="url(#r489b)"/>
<text class="s m" x="406" y="160" text-anchor="end">new data</text>
<text class="s m" x="16" y="292">Evaluation gates deployment; production failures become new data.</text>
</svg>
<figcaption>The inner loop builds and evaluates; the outer loop runs and feeds production data back in.</figcaption>
</figure>

Compare with the Google MLOps loop. The training box shrinks to "maybe fine-tune". The evaluation box grows into a whole discipline. The data box stops being a feature store and becomes a retrieval index plus an eval set. And a new box appears: the trace store that records what the model actually did on each request.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: MLOps artifacts are training data, model weights, model registry and drift monitor. Right: LLMOps artifacts are prompt and config, orchestrator code, grounding data index, and eval set plus traces. The model itself is usually a dependency, not an artifact.">
<text class="h" x="16" y="22">What you version and own</text>
<rect class="bxa" x="16" y="36" width="210" height="44" rx="6"/>
<text x="121" y="63" text-anchor="middle">MLOps: the model</text>
<rect class="bxo" x="254" y="36" width="210" height="44" rx="6"/>
<text x="359" y="63" text-anchor="middle">LLMOps: the system</text>
<line class="gr dash" x1="240" y1="30" x2="240" y2="268"/>
<rect class="bx" x="16" y="96" width="210" height="34" rx="5"/>
<text class="s" x="121" y="118" text-anchor="middle">training data</text>
<rect class="bx" x="254" y="96" width="210" height="34" rx="5"/>
<text class="s" x="359" y="118" text-anchor="middle">prompt + config</text>
<rect class="bx" x="16" y="138" width="210" height="34" rx="5"/>
<text class="s" x="121" y="160" text-anchor="middle">model weights</text>
<rect class="bx" x="254" y="138" width="210" height="34" rx="5"/>
<text class="s" x="359" y="160" text-anchor="middle">orchestrator code</text>
<rect class="bx" x="16" y="180" width="210" height="34" rx="5"/>
<text class="s" x="121" y="202" text-anchor="middle">model registry</text>
<rect class="bx" x="254" y="180" width="210" height="34" rx="5"/>
<text class="s" x="359" y="202" text-anchor="middle">grounding data (index)</text>
<rect class="bx" x="16" y="222" width="210" height="34" rx="5"/>
<text class="s" x="121" y="244" text-anchor="middle">drift monitor</text>
<rect class="bx" x="254" y="222" width="210" height="34" rx="5"/>
<text class="s" x="359" y="244" text-anchor="middle">eval set + traces</text>
<text class="s m" x="240" y="284" text-anchor="middle">the model itself is usually a dependency, not an artifact</text>
</svg>
<figcaption>What you version moves from the model to the prompt, the orchestrator and the data the model reads.</figcaption>
</figure>

The tooling shows the same convergence. MLflow, whose model registry was a classic MLOps artifact, now documents tracing, LLM and agent evaluation, a prompt registry, a gateway and vector search alongside classic tracking (https://docs.databricks.com/llms.txt). RAGOps is the retrieval-specific slice of the same discipline.

## Compound systems make "the model" plural

The BAIR essay "The Shift from Models to Compound AI Systems" (Zaharia et al., 2024) gives the system view: a compound AI system solves a task with multiple interacting components, including several model calls, retrievers, tools, code execution, verification steps and control logic (https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/). It reports that over 60% of LLM applications use retrieval and 30% use multi-step chains.

The consequence for operations: when AskAcme answers wrongly, the bug may be in the retriever, the reranker, the prompt, the model or the output filter. Debugging becomes pipeline investigation, and you cannot investigate what you did not record. That is why tracing is not optional in LLMOps.

## Evaluation is the new test set

In classic ML you hold out a test set, compute accuracy or F1, and compare. LLM outputs are free-form text: two answers can both be right but differ in tone, length or emphasis, and "better" depends on the product. There is no single metric.

Current practice is layered:

- **Automated checks**: format, JSON validity, required keywords, length, refusals. Cheap and run on every change, but they miss nuance.
- **LLM-as-judge**: a strong model scores outputs against a rubric. MT-Bench (Zheng et al., 2023) showed GPT-4 judging reaches over 80% agreement with human preferences, the same level humans agree with each other (https://arxiv.org/abs/2306.05685). It also documented the biases: position, verbosity and self-enhancement.
- **Human review**: the gold standard, slow and subjective.

HELM (Liang et al., 2022) is the evidence that standardization matters: it measured 7 metrics across 16 core scenarios, and found that before it, models were on average evaluated on just 17.9% of those scenarios; HELM raised coverage to 96.0% (https://arxiv.org/abs/2211.09110). Thoughtworks' 2025 write-up of GenAI patterns makes the same point for products: evals are the central practice for non-deterministic systems, RAG pipelines need hybrid retrieval, query rewriting, reranking and guardrails, and LLM-as-judge should be paired with human evaluation (https://martinfowler.com/articles/gen-ai-patterns/).

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Three evaluation layers from cheap and frequent at the bottom to expensive and rare at the top: automated checks on every change, LLM-as-judge on a golden set, and human review on a small sample. GPT-4 as judge agrees with humans over 80 percent, the same as human-human agreement.">
<text class="h" x="16" y="22">Evaluation layers</text>
<rect class="bxo" x="16" y="36" width="260" height="52" rx="6"/>
<text x="146" y="58" text-anchor="middle">human review</text>
<text class="s m" x="146" y="76" text-anchor="middle">small sample, slow</text>
<text class="s" x="290" y="58">gold standard</text>
<text class="s m" x="290" y="76">subjective, expensive</text>
<rect class="bxa" x="16" y="104" width="260" height="52" rx="6"/>
<text x="146" y="126" text-anchor="middle">LLM-as-judge</text>
<text class="s m" x="146" y="144" text-anchor="middle">rubric or pairwise</text>
<text class="s" x="290" y="126">scales to thousands</text>
<text class="s m" x="290" y="144">position, verbosity bias</text>
<rect class="bx" x="16" y="172" width="260" height="52" rx="6"/>
<text x="146" y="194" text-anchor="middle">automated checks</text>
<text class="s m" x="146" y="212" text-anchor="middle">format, keywords, JSON</text>
<text class="s" x="290" y="194">every change</text>
<text class="s m" x="290" y="212">cheap, misses nuance</text>
<text class="s m" x="16" y="248">GPT-4 judge agrees with humans over 80%:</text>
<text class="s m" x="16" y="264">the same as human-human agreement.</text>
</svg>
<figcaption>Cheap checks run on everything, a judge runs on a golden set, and humans run on a sample; each layer catches what the one below misses.</figcaption>
</figure>

Evaluation is also never finished. A prompt change that passes automated checks can lower judge scores; a model upgrade that raises judge scores can lower human ratings. When the layers disagree, the disagreement is the signal.

## Cost and latency move to request time

Classic ML cost is front-loaded: GPU hours to train, then cheap serving. LLM cost is per token, so it scales with traffic, and a chatty internal assistant can burn real money per day. Chip Huyen's 2023 write-up on building LLM apps for production lists the operational realities: prompt versioning, ambiguous output formats, latency dominated by output length, API unreliability, and backward/forward compatibility when the model changes (https://huyenchip.com/2023/04/11/llm-engineering.html).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Sketch of cost over requests. MLOps pays a large training cost once, then serving is nearly flat. LLMOps starts near zero but cost grows with every request; caching and routing bend that line down.">
<text class="h" x="16" y="22">Where the money goes (sketch)</text>
<path class="ln" d="M56,36 V220 H460"/>
<text class="s m" x="48" y="44" text-anchor="end">cost</text>
<text class="s m" x="460" y="238" text-anchor="end">requests →</text>
<path class="la" d="M56,220 V120 L450,108"/>
<text class="s ac" x="66" y="108">MLOps: train once</text>
<text class="s ac" x="446" y="140" text-anchor="end">then serve cheap</text>
<path class="lw" d="M56,220 L450,60"/>
<text class="s wa" x="286" y="190">LLMOps: every request</text>
<text class="s m" x="16" y="260">LLM cost is a runtime problem, not a training problem.</text>
</svg>
<figcaption>Classic ML spends most of its money once on training; LLM apps spend it on every request, so cost tracks traffic.</figcaption>
</figure>

Four levers show up repeatedly:

- **Caching.** Exact-match cache, semantic cache (embedding similarity), and provider-level prompt-prefix caching. OpenAI discounts cached input up to 95% and charges 0.1x for cache reads on most models; Anthropic charges 0.1x for cache reads and 1.25x for writes with a 5-minute default TTL (https://platform.openai.com/docs/guides/prompt-caching, https://platform.claude.com/docs/en/build-with-claude/prompt-caching).
- **Routing.** FrugalGPT found LLM API fees differing by two orders of magnitude, and its cascade matched the best single model with up to 98% cost reduction, or beat GPT-4 by 4% at equal cost (https://arxiv.org/abs/2305.05176). RouteLLM reports more than 2x cost reduction in some settings without quality loss (https://arxiv.org/abs/2406.18665).
- **Serving.** vLLM's PagedAttention gave 2–4x throughput at the same latency versus earlier serving systems (https://arxiv.org/abs/2309.06180).
- **Context discipline.** Long context is neither free nor uniform: "Lost in the Middle" found accuracy highest when the relevant text sits at the start or end of the context, and worst in the middle (https://arxiv.org/abs/2307.03172).

## Monitoring becomes tracing

Classic monitoring watches data drift and model degradation. In LLMOps the model does not drift in your repo, but everything around it does: prompts change, the retrieval index changes, and the provider can update the model under the same name. The long read's line is right: you manage the lifecycle of a system you own that depends on a model you don't own.

What to record per request: model name and version, prompt version, retrieved document ids, tool calls, token counts, latency, cost, errors and the final output. OpenTelemetry now defines GenAI semantic conventions for exactly this, with spans, metrics and events for GenAI clients, MCP and provider-specific APIs (https://github.com/open-telemetry/semantic-conventions-genai). Microsoft's guidance adds the operational basics: watch latency, token usage and 429 rate-limit errors, and put a gateway in front so retries, fallbacks and quotas are handled in one place.

## Security and governance are part of the loop

New capabilities bring new attack surface. The OWASP Top 10 for LLM Applications 2025 lists: prompt injection, sensitive information disclosure, supply chain, data and model poisoning, improper output handling, excessive agency, system prompt leakage, vector and embedding weaknesses, misinformation, and unbounded consumption (https://genai.owasp.org/llm-top-10/).

Prompt injection is the defining one because it erases the boundary between data and instructions. Greshake et al. showed indirect injection: a document, web page or email the model reads can carry instructions, and they demonstrated it against real systems including Bing Chat and code completion (https://arxiv.org/abs/2302.12173). For RAG, every retrieved document is potentially hostile input. NIST's Generative AI Profile (AI 600-1, July 2024) maps these risks into the AI RMF govern/map/measure/manage functions (https://doi.org/10.6028/NIST.AI.600-1).

Retrieval also adds a data lifecycle that classic MLOps does not have. The RAGOps paper (Xu et al., 2025) argues that RAG systems need data ingestion, verification, data-lake updates, retrieval-source updates, offline and live testing, and coverage checking on top of LLMOps observability (https://arxiv.org/abs/2506.03401).

## Maturity: extend, don't restart

Microsoft frames GenAIOps maturity in four bands: initial (0–9), maturing (10–14), managed (15–19) and optimized (20–28) (https://learn.microsoft.com/en-us/azure/machine-learning/prompt-flow/concept-llmops-maturity). The practical message is the same across vendors: keep existing MLOps investments (versioning, CI/CD, registry, monitoring, governance) and extend them for prompts, retrieval indexes, evaluation and traces. You rarely start from zero.

## What actually changed, in one table

| Dimension | MLOps | LLMOps |
|---|---|---|
| Central artifact | model weights | prompt + orchestrator + grounding data |
| Who owns the model | you | usually a vendor (or open weights you serve) |
| Core pipeline | training + retraining (CT) | experiment → evaluate → deploy → trace |
| Evaluation | held-out set, accuracy/F1 | layered: checks, judge, humans, live signals |
| Cost driver | training GPU hours | inference tokens per request |
| Latency driver | model inference | output length, retrieval, chained calls |
| Monitoring | data drift, degradation | traces, tokens, cost, hallucination, injection, provider updates |
| Data | feature store | chunked corpus, embeddings, vector index |
| Classic failure | over/underfitting | hallucination, injection, silent model change |
| Security focus | data and model artifacts | prompt injection, output handling, agency |

The table is the topic in one screen. MLOps is not replaced; it is the substrate. LLMOps adds a new center of gravity around a dependency you do not control.

## Recall

1. What is the central artifact in MLOps, and what replaces it in LLMOps?
2. Which loop does Microsoft call the inner loop, and which the outer?
3. Why do prompt changes need regression tests?
4. What does a trace record that a classic model metric does not?

<details><summary>Answers</summary>

1. MLOps: the trained and deployed model. LLMOps: the prompt plus the orchestrator and grounding data around the model.
2. Inner: data curation, experimentation, evaluation. Outer: validate and deploy, inference, monitor, feedback and data collection.
3. Prompts are holistic: one added sentence can change unrelated behavior, so a small edit can break cases you did not touch.
4. Per-request internals: model calls and versions, retrieved documents, tool calls, token counts, latency and cost.

</details>

## Primary sources

- Google Cloud, MLOps: Continuous delivery and automation pipelines in machine learning
- Sculley et al., Hidden Technical Debt in Machine Learning Systems (NeurIPS 2015)
- Paleyes, Urma, Lawrence, Challenges in Deploying Machine Learning (ACM CSUR 2022)
- Kreuzberger et al., Machine Learning Operations (MLOps): Overview, Definition, and Architecture (IEEE Access 2023)
- Microsoft Learn, LLMOps and GenAI operations for MLOps workloads
- Zaharia et al., The Shift from Models to Compound AI Systems (BAIR blog, 2024)
- Liang et al., HELM (2022); Zheng et al., MT-Bench and Chatbot Arena (2023)
- Chen, Zaharia, Zou, FrugalGPT (2023); Ong et al., RouteLLM (2024); Kwon et al., PagedAttention/vLLM (SOSP 2023)
- Liu et al., Lost in the Middle (2023); Greshake et al., Indirect Prompt Injection (2023)
- OWASP Top 10 for LLM Applications 2025; NIST AI 600-1 (2024)
- Xu et al., RAGOps (2025); Huyen, Building LLM applications for production (2023); Thoughtworks, Emerging Patterns in Building GenAI Products (2025)
