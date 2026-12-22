# 493 — The Evaluation Problem

**Part:** 12 MLOps > LLMOps — Engineering with Foundation Models > The Evaluation Problem
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## The problem in one paragraph

A language model produces free text, and free text has many valid answers. Exact match says "wrong" to a correct paraphrase. A benchmark score says "smart" to a model that memorized the test set. An LLM judge says "good" to a longer answer. A human says "fine" when they mean "I gave up". Evaluation is hard because the thing being measured is open-ended, the measuring instruments are themselves models, and the number that survives all of this becomes the target everyone optimizes. This note covers the instruments (metrics, benchmarks, judges, humans), where each one fails, how to evaluate systems rather than models, how to build an eval practice, and how to read the numbers with statistics.

## Why the usual testing habits break

Software testing assumes a specification: given input, the output is right or wrong. LLM systems have no such oracle for most tasks. Summaries, answers, plans and agent trajectories can all be reasonable in different ways. SWE-bench's authors put it plainly: "Language models have outpaced our ability to evaluate them effectively" (https://arxiv.org/abs/2310.06770).

Three consequences follow.

1. **You must define quality yourself.** There is no ground truth to import. Quality has to be written down as a rubric or a set of checks that reflect what the product is for.
2. **Every metric is a proxy.** Accuracy on a benchmark is a proxy for capability. A judge score is a proxy for preference. A thumbs-up is a proxy for satisfaction. Each proxy is valid only for the thing it was validated against.
3. **Evaluation is an experiment.** Eval questions are a sample from a population of possible questions, and the score is an estimate with uncertainty. Miller's "Adding Error Bars to Evals" makes exactly this point: treat eval questions as drawn from an unseen super-population and report estimates with error bars, not bare leaderboard ranks (https://arxiv.org/abs/2411.00640).

## What quality means: name the dimensions

Before choosing a metric, list the ways the system can fail. A useful default set:

| Dimension | Question it asks | Typical check |
| --- | --- | --- |
| Correctness | Is the claim true? | Reference answer, fact check, tests |
| Groundedness | Is it supported by the retrieved context? | Claim-by-claim entailment |
| Relevance | Does it answer the question asked? | Judge or embedding similarity |
| Instruction following | Did it obey format, length, constraints? | Deterministic parser |
| Coherence | Is it readable and consistent? | Judge |
| Safety | Does it refuse harm, avoid leakage, stay in policy? | Classifier plus red-team set |
| Cost and latency | Is it fast and cheap enough? | Tokens, seconds, dollars |

Not every dimension deserves a metric. Hamel Husain's advice is to start with the failures you can see, not with a dashboard: look at traces, group the failures, and only then write a scoped check per group (https://hamel.dev/blog/posts/evals/). A rubric that names ten dimensions but is never read is worse than three assertions that run in CI.

## Automated metrics: cheap, reproducible, often wrong

### Exact match and F1

For multiple-choice, classification, extraction and short answers, exact match or token F1 is the right first tool: deterministic, free, and easy to explain. It is also brittle. "₹1.2 crore" versus "1,20,00,000" is the same answer scored as zero overlap. Normalize before you measure (case, whitespace, units, number formats), and keep the raw output for inspection.

### N-gram overlap: BLEU and ROUGE

BLEU scores n-gram precision with a brevity penalty; ROUGE scores n-gram recall, originally for summaries. Both were designed for machine translation and summarization against reference texts. They are fast, reference-based and still common in leaderboards, but they reward surface overlap rather than meaning. G-Eval's authors summarize the consensus: reference-based metrics such as BLEU and ROUGE "have been shown to have relatively low correlation with human judgments, especially for tasks that require creativity and diversity" (https://arxiv.org/abs/2303.16634). Use them as a smoke signal or a regression tripwire, not as the definition of quality.

### Embedding similarity: BERTScore

BERTScore matches each token in the candidate to its best token in the reference by contextual embedding cosine similarity, then aggregates precision and recall (https://arxiv.org/abs/1904.09675). It handles paraphrase far better than n-grams, is still reference-based, and is cheap enough to run on every example. It is also gameable: an answer that copies the reference's entities but inverts the relation can score high. Embedding metrics measure similarity, not correctness.

### Task-native checks

The strongest automated metrics are the ones where the task has an executable oracle:

- **Code:** run the unit tests. HumanEval measures functional correctness with `pass@k`, the probability that at least one of k samples passes (https://arxiv.org/abs/2107.03374). The unbiased estimator is `1 - C(n-c, k) / C(n, k)` for n samples and c correct ones.
- **Math:** extract the final answer and compare it exactly after normalization (GSM8K style, https://arxiv.org/abs/2110.14168).
- **Structured output:** validate the JSON against a schema.
- **Retrieval:** check whether the gold chunk is in the top-k (hit rate, MRR, recall@k).

These checks are cheap, objective and hard to argue with. Prefer them whenever the task admits one.

### Validate the metric itself

A metric is a measuring instrument, and instruments need calibration. Take 50–100 examples, have a human label them, and measure the metric against the labels (correlation for scores, agreement for binary decisions). If the metric cannot separate the good from the bad on the sample, it will not do it at scale. This step is skipped most often and costs the most later.

## Benchmarks: what they buy and how they break

Academic benchmarks give a shared, comparable measure of general capability. They are also static artifacts that models are trained against.

### The canon

- **MMLU** (https://arxiv.org/abs/2009.03300): 57 subjects, multiple-choice questions spanning STEM, humanities, law and more, designed to test world knowledge and problem solving.
- **BIG-bench** (https://arxiv.org/abs/2206.04615): 204 tasks contributed by 450 authors across 132 institutions, deliberately diverse, with tasks designed to be hard for current models.
- **GSM8K** (https://arxiv.org/abs/2110.14168): grade-school math word problems, 8.5K problems; the point was that multi-step reasoning fails on many of them.
- **HumanEval** (https://arxiv.org/abs/2107.03374): 164 hand-written Python problems with tests, scored by `pass@k`.
- **HELM** (https://arxiv.org/abs/2211.09110): not one benchmark but a framework: many scenarios scored on many metrics (accuracy, calibration, robustness, fairness, bias, toxicity, efficiency) so a single number cannot hide trade-offs.

### Contamination

If the test set was in the training data, the score measures memorization. MMLU is the canonical case, but the problem is general: public benchmarks are scraped, mirrored and reproduced in training corpora. Detection methods include n-gram overlap against known corpora, canary strings, perturbing the test items (changing names or numbers and checking whether accuracy collapses), and watermarking the benchmark itself (https://arxiv.org/abs/2502.17259). Prevention matters more than detection: hold out fresh sets, version them, and never put them in a prompt or a fine-tuning file.

### Bad labels

Contamination is not the only way a benchmark lies. "Are We Done with MMLU?" manually re-annotated 5,700 questions across all 57 subjects and estimated that 6.49% of MMLU questions contain errors; in the Virology subset, 57% of the analysed questions had errors (https://arxiv.org/abs/2406.04127). A model can be penalized for a correct answer or rewarded for the wrong one. Leaderboard differences of a few points may be label noise.

### Saturation

Benchmarks are built to be hard and then become easy. A systematic study of 60 language-model benchmarks found that nearly half exhibit saturation, with the rate increasing with benchmark age, and that expert curation (not merely a public test set) predicts resilience (https://arxiv.org/abs/2602.16763). Once every frontier model scores 90+, the benchmark stops discriminating and starts compressing real differences into noise. The response is a cycle: harder successor (MMLU-Pro, BIG-Bench Extra Hard), new format, or moving to dynamic, held-out evaluations.

### Construct validity

A benchmark measures a proxy, and the proxy can drift from the goal. SWE-bench resolves real GitHub issues, but a high resolved rate does not prove an engineer is good at ambiguous requirements, code review or maintenance. Benchmark scores answer "how did you do on this sample of tasks", not "will this work in my product". Use benchmarks to choose between models and to detect regressions in general capability; use product evals to decide whether to ship.

## LLM-as-judge

For open-ended output, the scalable alternative is to ask a strong model to grade. Two designs dominate:

- **Pairwise:** show two answers and ask which is better. More reliable, less sensitive to scale drift, and the natural fit for A/B comparisons.
- **Single-answer rubric:** ask for a score against explicit criteria, often with a reference answer and few-shot anchors.

MT-Bench is the reference point: 80 multi-turn questions across 8 categories, judged by GPT-4, with over 80% agreement with both controlled and crowdsourced human preferences, "the same level of agreement between humans" (https://arxiv.org/abs/2306.05685). G-Eval added chain-of-thought and a form-filling paradigm with token-probability-weighted scores and reached Spearman 0.514 with humans on summarization (https://arxiv.org/abs/2303.16634).

### Known biases

MT-Bench names the big four, and later work keeps confirming them:

1. **Position bias:** the judge prefers the first (or second) answer. Mitigate by swapping the order and averaging, or by scoring both orders and treating disagreement as a signal.
2. **Verbosity bias:** longer answers look better, even when the extra content is padding or wrong.
3. **Self-enhancement:** a judge favors outputs from its own model family. Use a different judge than the generator where possible.
4. **Limited reasoning:** judges miss arithmetic, counting, and long chains of constraint checking.

Others worth knowing: format bias (markdown bullets score higher than plain text), sycophancy toward confident phrasing, and rubric drift (the same rubric interpreted differently across examples).

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="The same two answers judged in both orders. Order one: A on the left, B on the right, judge picks A. Order two: B on the left, A on the right, judge picks A again. Picking A both times means a real preference; always picking the left box would mean position bias.">
<text class="h" x="20" y="22">Same pair, both orders</text>
<text class="s m" x="20" y="57">order 1</text>
<rect class="bxa" x="80" y="38" width="140" height="34" rx="5"/>
<text x="150" y="60" text-anchor="middle">Answer A</text>
<rect class="bx" x="240" y="38" width="140" height="34" rx="5"/>
<text x="310" y="60" text-anchor="middle">Answer B</text>
<rect class="bx" x="80" y="92" width="300" height="30" rx="5"/>
<text class="s mono" x="230" y="112" text-anchor="middle">judge: A wins</text>
<text class="s m" x="20" y="170">order 2</text>
<rect class="bx" x="80" y="150" width="140" height="34" rx="5"/>
<text x="150" y="172" text-anchor="middle">Answer B</text>
<rect class="bxa" x="240" y="150" width="140" height="34" rx="5"/>
<text x="310" y="172" text-anchor="middle">Answer A</text>
<rect class="bx" x="80" y="204" width="300" height="30" rx="5"/>
<text class="s mono" x="230" y="224" text-anchor="middle">judge: A wins</text>
<path class="lo" d="M392,112 H420 V224 H392"/>
<text class="s ok" x="20" y="262">A wins in both orders: real preference</text>
<text class="s wa" x="20" y="284">always the left box: position bias</text>
</svg>
<figcaption>Swap the two answers and judge again. A choice that follows the answer is a preference; a choice that follows the side is position bias.</figcaption>
</figure>

### Making a judge trustworthy

- Write the rubric with anchors for each score level, and show one good and one bad example.
- Ask for reasoning before the score, and parse the score strictly.
- Randomize and swap order; report both.
- Give the judge the context and the reference answer, not just the candidate.
- Measure the judge: agreement with human labels, Cohen's kappa, per-category breakdown. A judge with 70% agreement and a 30-point spread between categories is not a scalar.
- Prefer pairwise for close calls; use absolute scores for tracking.
- Re-validate the judge when the judge model, prompt or rubric changes. Judges drift like any model.

A judge is a model with a distribution. One call is one sample. Sample several and average, or use a jury of judges when the decision matters.

## Human evaluation

Humans remain the ground truth for preference, usefulness and harm, but "human" is not a synonym for "correct". Annotation is noisy, expensive, subjective and slow.

What makes it usable:

- **A rubric with examples**, piloted on a small batch before the full run.
- **Multiple annotators per item** and a measure of agreement. Raw percentage agreement hides chance; Cohen's kappa for two annotators or Krippendorff's alpha for many correct for it. Low agreement usually means the rubric is ambiguous, not that the annotators are careless.
- **Adjudication** for disagreements, and a record of why.
- **Stratified sampling** from the real traffic distribution, not the demo set.
- **Blinding** to model or condition, to avoid brand effects.
- **Pairwise comparisons** where preference is the question; they avoid scale drift between annotators.
- **Cost accounting:** human labels are a scarce resource, so spend them on calibrating judges and on the cases the judge is uncertain about.

Chatbot Arena is the largest public version of this idea: users vote on anonymous pairs, and the votes fit a Bradley–Terry / Elo-style ranking with confidence intervals (https://arxiv.org/abs/2306.05685). It measures preference on user-submitted prompts, not correctness on a task, and the prompt distribution is self-selected.

## Evaluating systems, not just models

### RAG

A RAG failure can come from retrieval or from generation, and an end-to-end score cannot tell you which. Decompose:

- **Retrieval:** context recall (is the needed passage retrieved?), context precision (is it ranked early?), hit rate, MRR.
- **Generation:** faithfulness/groundedness (is every claim supported by the context?), answer relevance (does it answer the question?), and correctness against a reference.
- **End to end:** helpfulness or correctness on the full question set.

RAGAS introduced reference-free metrics for exactly these dimensions: faithfulness, answer relevance and context relevance, computed with LLM calls rather than human annotations (https://arxiv.org/abs/2309.15217; metric list: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/). TruLens' "RAG triad" is the same decomposition: context relevance, groundedness, answer relevance (https://www.trulens.org/getting_started/core_concepts/rag_triad/).

<figure class="dg">
<svg viewBox="0 0 460 290" role="img" aria-label="RAG decomposed. The question goes to a retriever, which returns contexts, which the generator turns into an answer. Retrieval is measured by context recall and precision, generation by faithfulness to the contexts, and the answer by relevance back to the question.">
<text class="h" x="20" y="22">Where a RAG answer can fail</text>
<rect class="bxa" x="40" y="42" width="150" height="36" rx="5"/>
<text x="115" y="65" text-anchor="middle">Question</text>
<rect class="bx" x="40" y="102" width="150" height="36" rx="5"/>
<text x="115" y="125" text-anchor="middle">Retriever</text>
<rect class="bx" x="40" y="162" width="150" height="36" rx="5"/>
<text x="115" y="185" text-anchor="middle">Contexts</text>
<rect class="bx" x="40" y="222" width="150" height="36" rx="5"/>
<text x="115" y="245" text-anchor="middle">Generator → Answer</text>
<defs><marker id="t493r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t493r2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M115,78 V102" marker-end="url(#t493r2a)"/>
<path class="ln" d="M115,138 V162" marker-end="url(#t493r2a)"/>
<path class="ln" d="M115,198 V222" marker-end="url(#t493r2a)"/>
<text class="s ac" x="215" y="125">context recall / precision</text>
<text class="s ok" x="215" y="185">faithfulness (groundedness)</text>
<text class="s ac" x="215" y="245">answer relevance</text>
<path class="la dash" d="M190,60 H420 V232 H190" marker-end="url(#t493r2b)"/>
<text class="s m" x="330" y="52" text-anchor="middle">does the answer</text>
<text class="s m" x="330" y="276" text-anchor="middle">fit the question?</text>
</svg>
<figcaption>Score each edge, not only the final answer: retrieval metrics explain a missing fact, faithfulness explains an invented one, relevance explains a correct but off-topic answer.</figcaption>
</figure>

The practical win is diagnosis: if context recall is 0.4, no prompt change will save the answer. Fix retrieval first, then generation.

### Agents

Agents act over many steps, so single-turn metrics miss the point. Two families:

- **Outcome-based:** did the task end in the right state? SWE-bench uses the repository's tests to decide whether an issue was resolved (https://arxiv.org/abs/2310.06770). WebArena checks functional correctness in a self-hosted web environment (https://arxiv.org/abs/2307.13854). tau-bench checks the final database state against a user simulator and a domain policy (https://arxiv.org/abs/2406.12045).
- **Trajectory-based:** was the path acceptable? Count tool calls, cost, unsafe actions, policy violations, and whether the agent recovered from errors.

Agents are stochastic over many steps, so a single run is not a measurement. tau-bench's `pass^k` asks for k independent trials to all succeed, which measures reliability rather than best-case capability; `pass@k` would give a lucky run credit. Report both, plus cost per success.

Environment quality is part of the benchmark: flaky tests, hidden tests, sandbox differences and non-deterministic tools all add noise. Pin the environment the way you pin the model.

## Building an eval practice

The tooling is the easy part. The practice is:

1. **Start from traces, not metrics.** Log every request: prompt, context, output, tool calls, latency, cost, user feedback. Read a sample by hand. Write down the failure modes in plain words.
2. **Turn failures into test cases.** Each observed failure becomes one example in a versioned dataset. This is how the eval set stays close to real traffic.
3. **Write one check per failure mode.** Deterministic assertion where possible, judge with a rubric where not.
4. **Run it in CI.** A fast smoke set on every change, the full set nightly. Gate on regressions with confidence intervals, not on a single run.
5. **Calibrate against humans.** A stratified sample of judge decisions gets human labels every cycle; report agreement.
6. **Watch production.** Offline evals are proxies; A/B tests and online signals are the outcome.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="The eval loop. Read traces, name failure modes, write test cases, write one check each, run in CI, calibrate against humans and online signals, then repeat.">
<text class="h" x="20" y="22">The eval loop</text>
<rect class="bxa" x="30" y="50" width="170" height="36" rx="5"/>
<text x="120" y="73" text-anchor="middle">Read traces</text>
<rect class="bx" x="250" y="50" width="170" height="36" rx="5"/>
<text x="340" y="73" text-anchor="middle">Name failure modes</text>
<rect class="bx" x="250" y="130" width="170" height="36" rx="5"/>
<text x="340" y="153" text-anchor="middle">Write test cases</text>
<rect class="bx" x="30" y="130" width="170" height="36" rx="5"/>
<text x="120" y="153" text-anchor="middle">One check per mode</text>
<rect class="bx" x="30" y="210" width="170" height="36" rx="5"/>
<text x="120" y="233" text-anchor="middle">Run in CI</text>
<rect class="bxo" x="250" y="210" width="170" height="36" rx="5"/>
<text x="340" y="233" text-anchor="middle">Calibrate + online</text>
<defs><marker id="t493r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t493r1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M210,68 H250" marker-end="url(#t493r1a)"/>
<path class="ln" d="M340,86 V130" marker-end="url(#t493r1a)"/>
<path class="ln" d="M250,148 H210" marker-end="url(#t493r1a)"/>
<path class="ln" d="M120,166 V210" marker-end="url(#t493r1a)"/>
<path class="ln" d="M210,228 H250" marker-end="url(#t493r1a)"/>
<path class="la dash" d="M340,246 V280 H12 V68 H30" marker-end="url(#t493r1b)"/>
<text class="s m" x="20" y="294">repeat: every online failure becomes a test case</text>
</svg>
<figcaption>The loop that keeps an eval set honest: real traces feed the failure taxonomy, each failure mode gets one check, and the check is calibrated against humans and online outcomes.</figcaption>
</figure>

Tooling that supports this: Inspect AI for task/scorer harnesses and log viewers (https://inspect.aisi.org.uk/), OpenAI Evals for the registry pattern (https://github.com/openai/evals), promptfoo for assertion-style checks in CI (https://www.promptfoo.dev/docs/configuration/expected-outputs/), DeepEval for judge-based metrics (https://docs.confident-ai.com/docs/metrics-introduction), LangSmith for datasets, experiments and trace-to-dataset loops (https://docs.smith.langchain.com/evaluation/concepts). The tools differ in ergonomics; the loop above is the same.

Version everything together: dataset, prompt, model, judge prompt, decoding settings. A score without its configuration is not reproducible and not comparable.

## Online evaluation

Offline evals answer "did this get worse on the cases we thought of". Online answers "is it better for users".

- **A/B tests** with a primary metric and guardrail metrics (latency, cost, safety, escalation rate). Pre-register the metric and the sample size.
- **Implicit signals:** retries, edits, abandonment, copy, follow-up questions, escalations to a human. They are noisy but honest.
- **Explicit signals:** thumbs, ratings, corrections. Sparse and biased toward extremes.
- **Canary and shadow deployments** to catch failures without exposing all users.
- **Drift detection:** input distribution and output distribution over time; a model that was fine last quarter may be answering a different population now.

The offline/online gap is normal. Judges are optimistic, test sets are cleaner than traffic, and users adapt to the system. Trust the online experiment for the ship decision and the offline eval for the diagnosis.

## Statistics: reading the numbers

A benchmark accuracy on n items is a proportion, so its standard error is `sqrt(p(1-p)/n)`. At p = 0.5, n = 100 gives roughly ±10 points at 95% confidence, n = 1,000 gives ±3.1, n = 10,000 gives ±1. A two-point leaderboard gap on a 500-item benchmark is noise.

<figure class="dg">
<svg viewBox="0 0 460 270" role="img" aria-label="Two models on 500 questions. Model A scores 72 percent with a 95 percent interval from 68 to 76. Model B scores 69 percent with an interval from 65 to 73. The intervals overlap, so the 3 point gap is not evidence that A is better.">
<text class="h" x="20" y="22">Two models, 500 questions each</text>
<path class="gr" d="M60,200 H420"/>
<text class="s m" x="60" y="218" text-anchor="middle">50</text>
<text class="s m" x="180" y="218" text-anchor="middle">60</text>
<text class="s m" x="300" y="218" text-anchor="middle">70</text>
<text class="s m" x="420" y="218" text-anchor="middle">80</text>
<text class="s mono" x="20" y="105">A</text>
<path class="la" d="M276,100 H372"/>
<path class="la" d="M276,92 V108 M372,92 V108"/>
<circle class="fa" cx="324" cy="100" r="5"/>
<text class="s mono ac" x="390" y="105">72%</text>
<text class="s m" x="276" y="126">68–76</text>
<text class="s mono" x="20" y="165">B</text>
<path class="lo" d="M240,160 H336"/>
<path class="lo" d="M240,152 V168 M336,152 V168"/>
<circle class="fo" cx="288" cy="160" r="5"/>
<text class="s mono ok" x="390" y="165">69%</text>
<text class="s m" x="240" y="186">65–73</text>
<text class="s wa" x="60" y="244">intervals overlap: the 3-point gap is not evidence</text>
</svg>
<figcaption>With n = 500 the 95% interval is about ±4 points at p ≈ 0.7. Overlapping intervals mean the two models are not distinguishable from this run.</figcaption>
</figure>

Three habits fix most of this:

- **Report intervals, not ranks.** Two models whose intervals overlap are not distinguishable without a paired test.
- **Pair on the same items.** If both models answer the same questions, compare per-item outcomes (McNemar's test for binary correctness) instead of independent proportions; this removes question-difficulty variance and is far more sensitive.
- **Plan the sample size and correct for multiplicity.** Decide the smallest effect you care about, compute n, and pre-register the comparisons. Testing twenty slices and reporting the one that crossed significance is how false discoveries are made.

Also report the distribution, not just the mean: per-category scores, worst-case slices, variance across seeds and runs. A model with the same average but a much wider spread is a different product.

## What it costs

Every layer trades cost for validity:

| Method | Cost per item | Validity | Scales to |
| --- | --- | --- | --- |
| Exact match / tests | ~0 | High for the check, narrow | Millions |
| N-gram / embedding | Low | Low to medium | Millions |
| LLM judge | Medium (one or more calls) | Medium, if calibrated | Tens of thousands |
| Human review | High | High, if rubric is good | Hundreds to low thousands |
| A/B test | Very high (traffic, time) | Highest for the ship decision | One product |

The practical budget: cheap checks on everything, judges on a stratified sample, humans on the judge's disagreements and a random slice, online on the final decision. Caching judge calls and reusing the same judge across runs keeps the middle layer affordable.

## Common mistakes

- **One aggregate number.** It hides which dimension regressed.
- **Contaminated or leaked test sets.** Anything in the prompt or the training file is no longer an eval.
- **A metric nobody validated.** Correlation with humans is assumed, never measured.
- **An uncalibrated judge.** No swap, no rubric anchors, no agreement check.
- **A single run.** No interval, no seed variance, no paired test.
- **Optimizing the eval.** Once the score is the target, prompts get tuned to the test cases. Rotate and hold out.
- **Evaluating the demo.** The demo prompts are not the traffic distribution.
- **Confusing model quality with system quality.** Retrieval, prompts, tools and guardrails are part of the score.

## What to remember

1. Evaluation is a measurement problem: define the construct, choose an instrument, validate the instrument, report uncertainty.
2. Prefer task-native checks (tests, schemas, retrieval hit rate) whenever the task admits one.
3. Benchmarks measure general capability, are contaminated and saturate; they choose models, not products.
4. Judges are scalable but biased and stochastic; calibrate them against humans and swap order.
5. Humans are the ground truth for preference, not for correctness; use rubrics and agreement statistics.
6. Decompose systems (RAG, agents) so the score tells you where it broke.
7. Build the loop: traces → failure modes → test cases → CI → human calibration → online experiment.

## Sources

- MMLU: https://arxiv.org/abs/2009.03300
- BIG-bench: https://arxiv.org/abs/2206.04615
- GSM8K: https://arxiv.org/abs/2110.14168
- HumanEval: https://arxiv.org/abs/2107.03374
- BERTScore: https://arxiv.org/abs/1904.09675
- HELM: https://arxiv.org/abs/2211.09110
- MT-Bench and Chatbot Arena: https://arxiv.org/abs/2306.05685
- G-Eval: https://arxiv.org/abs/2303.16634
- MMLU errors: https://arxiv.org/abs/2406.04127
- Benchmark saturation: https://arxiv.org/abs/2602.16763
- Benchmark contamination watermarking: https://arxiv.org/abs/2502.17259
- Error bars for evals: https://arxiv.org/abs/2411.00640
- RAGAS: https://arxiv.org/abs/2309.15217
- SWE-bench: https://arxiv.org/abs/2310.06770
- tau-bench: https://arxiv.org/abs/2406.12045
- WebArena: https://arxiv.org/abs/2307.13854
- Hamel Husain, "Your AI product needs evals": https://hamel.dev/blog/posts/evals/
- Eugene Yan, "Evaluating the effectiveness of LLM-evaluators": https://eugeneyan.com/writing/llm-evaluators/
- TruLens RAG triad: https://www.trulens.org/getting_started/core_concepts/rag_triad/
- Ragas metrics: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
- Inspect AI: https://inspect.aisi.org.uk/
- OpenAI Evals: https://github.com/openai/evals
- promptfoo assertions: https://www.promptfoo.dev/docs/configuration/expected-outputs/
- DeepEval metrics: https://docs.confident-ai.com/docs/metrics-introduction
- LangSmith evaluation: https://docs.smith.langchain.com/evaluation/concepts
