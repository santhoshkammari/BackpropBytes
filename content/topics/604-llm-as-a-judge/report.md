# LLM-as-a-judge

**In one line:** an LLM-as-a-judge is a language model used as the grader: it reads the task and one or more candidate outputs and returns a score, a preference or a rank that stands in for human evaluation at a fraction of the cost.

## 1. What a judge is

A judge is a model plus a decision rule. The prompt carries the task (question, instruction, source document, code, conversation), the candidate output or outputs, optionally a reference answer and a rubric, and an instruction for the output shape (a score, `A`/`B`/`tie`, a ranking, or JSON with a reason field). Everything after that - aggregation, debiasing, calibration - is statistics around the label the judge returns.

Why it took over: human evaluation is the ground truth but it is slow, expensive and noisy, and classic metrics (BLEU, ROUGE, exact match) correlate poorly with human judgement on open-ended tasks (G-Eval, arXiv:2303.16634). A strong judge reaches human-preference agreement comparable to two humans agreeing: MT-Bench reports over 80%, close to the roughly 81% human-human agreement it measured (arXiv:2306.05685).

The judge does not have to be the model being evaluated. In fact it usually should not be (see self-preference, section 5).

## 2. Three protocols

<figure class="dg">
<svg viewBox="0 0 480 195" role="img" aria-label="Three judge protocols: pointwise scores one answer, pairwise compares two answers, listwise ranks three.">
<defs><marker id="r604b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="85" y="18" text-anchor="middle" class="h">Pointwise</text>
<rect class="bxa" x="20" y="30" width="130" height="26" rx="5"/>
<text x="85" y="47" text-anchor="middle" class="s">one answer</text>
<path class="ln" d="M85,56 V76" marker-end="url(#r604b)"/>
<rect class="bx" x="35" y="78" width="100" height="26" rx="5"/>
<text x="85" y="95" text-anchor="middle" class="s">judge</text>
<text x="85" y="128" text-anchor="middle" class="ac">score 4 / 5</text>
<text x="240" y="18" text-anchor="middle" class="h">Pairwise</text>
<rect class="bxa" x="175" y="30" width="130" height="24" rx="5"/>
<text x="240" y="46" text-anchor="middle" class="s">answer A</text>
<rect class="bxa" x="175" y="58" width="130" height="24" rx="5"/>
<text x="240" y="74" text-anchor="middle" class="s">answer B</text>
<path class="ln" d="M240,82 V96" marker-end="url(#r604b)"/>
<rect class="bx" x="190" y="98" width="100" height="26" rx="5"/>
<text x="240" y="115" text-anchor="middle" class="s">judge</text>
<text x="240" y="146" text-anchor="middle" class="ac">A beats B</text>
<text x="395" y="18" text-anchor="middle" class="h">Listwise</text>
<rect class="bxa" x="330" y="30" width="130" height="20" rx="4"/>
<text x="395" y="44" text-anchor="middle" class="s">answer 1</text>
<rect class="bxa" x="330" y="54" width="130" height="20" rx="4"/>
<text x="395" y="68" text-anchor="middle" class="s">answer 2</text>
<rect class="bxa" x="330" y="78" width="130" height="20" rx="4"/>
<text x="395" y="92" text-anchor="middle" class="s">answer 3</text>
<path class="ln" d="M395,98 V112" marker-end="url(#r604b)"/>
<rect class="bx" x="345" y="114" width="100" height="26" rx="5"/>
<text x="395" y="131" text-anchor="middle" class="s">judge</text>
<text x="395" y="162" text-anchor="middle" class="ac">rank 3, 1, 2</text>
</svg>
<figcaption>The same judge model can be asked for an absolute score, a preference, or a full ranking; each needs different debiasing.</figcaption>
</figure>

**Pointwise (direct scoring).** One output at a time against a rubric: 1-5, 0-10, pass/fail. Cheap, parallel, easy to log per item, and the right shape for absolute filters ("is this answer grounded in the context?", "is this unsafe?"). Its weakness is that scores cluster (the judge uses 3 and 4 and little else) and the scale drifts between prompts and model versions. Absolute scores are poorly calibrated, so use them as a filter, not as a leaderboard.

**Pairwise (preference).** Two outputs for the same input; the judge picks A, B or tie. This is the most reliable protocol for "which model is better", which is the question model development actually asks, and it is what Chatbot Arena, MT-Bench and AlpacaEval reduce to. It costs one call per pair per order, and you should always run both orders. Allow ties: forcing a choice adds noise.

**Listwise (ranking).** Several outputs at once, the judge orders them. One call for k outputs, and you get a full ranking, but it is the most position-sensitive and the context fills fast. Use it for small k and randomize the order.

## 3. Prompting a judge

Four ingredients separate a judge that agrees with humans from one that does not:

1. **Rubric.** Explicit criteria, one per line, with anchors for each level: "5 = fully correct and cites the document; 3 = correct but unsupported; 1 = wrong".
2. **Reference.** When a gold answer exists, give it. Prometheus shows that an open model with the right reference and rubric matches GPT-4's evaluation capability (arXiv:2310.08491).
3. **Reasoning before the verdict.** Let the judge write the critique first and the label last. G-Eval names this chain-of-thought plus form-filling: generate evaluation steps, then score by reading the probability of each score token (arXiv:2303.16634). A judge forced to emit the verdict first cannot use its own reasoning.
4. **Structure.** Ask for a fixed field (`VERDICT: A|B|TIE`, `{"score": 4, "reason": "..."}`) and parse it. Never regex a free paragraph when you can ask for a field.

Use temperature 0 (or low), fix the prompt version, and log it. A judge is a measuring instrument: changing the template invalidates comparisons across runs.

## 4. From many verdicts to one number

<figure class="dg">
<svg viewBox="0 0 470 165" role="img" aria-label="A judge pipeline: question, answers and rubric go into a prompt, the judge model returns a verdict, aggregation turns many verdicts into a win rate or ranking.">
<defs><marker id="r604a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="15" width="130" height="40" rx="6"/>
<text x="75" y="32" text-anchor="middle" class="s">question + answers</text>
<text x="75" y="47" text-anchor="middle" class="s">+ rubric</text>
<rect class="bx" x="175" y="15" width="100" height="40" rx="6"/>
<text x="225" y="39" text-anchor="middle" class="s">judge prompt</text>
<rect class="bxa" x="310" y="15" width="120" height="40" rx="6"/>
<text x="370" y="39" text-anchor="middle" class="s">judge model</text>
<path class="ln" d="M140,35 H175" marker-end="url(#r604a)"/>
<path class="ln" d="M275,35 H310" marker-end="url(#r604a)"/>
<path class="ln" d="M370,55 V95" marker-end="url(#r604a)"/>
<rect class="bx" x="310" y="100" width="120" height="40" rx="6"/>
<text x="370" y="124" text-anchor="middle" class="s">verdict A / B / tie</text>
<rect class="bx" x="175" y="100" width="100" height="40" rx="6"/>
<text x="225" y="124" text-anchor="middle" class="s">aggregate</text>
<rect class="bxo" x="10" y="100" width="130" height="40" rx="6"/>
<text x="75" y="124" text-anchor="middle" class="s">win rate, ranking</text>
<path class="ln" d="M310,120 H275" marker-end="url(#r604a)"/>
<path class="ln" d="M175,120 H140" marker-end="url(#r604a)"/>
</svg>
<figcaption>One judge call is one measurement; the metric comes from aggregating many of them.</figcaption>
</figure>

- **Win rate.** Share of pairwise wins, with ties as half. Report a confidence interval: the number of comparisons, not the number of models, decides the uncertainty.
- **Elo.** Iterative update `R_a += K * (outcome - p_a)` with `p_a = 1 / (1 + 10^((R_b - R_a)/400))`.
- **Bradley-Terry.** The principled version: `logit Pr(i > j) = beta_i - beta_j`. Fit the betas with logistic regression over all pairwise outcomes; Elo is a special case of this model. Chatbot Arena ranks models this way.
- **Pass rate.** For pointwise judging, report the share above a threshold, not the mean of a 1-5 scale.

## 5. The biases

MT-Bench named the first three (arXiv:2306.05685); Justice or Prejudice counts twelve and proposes the CALM framework to quantify them (arXiv:2410.02736).

- **Position bias.** The judge prefers whichever response comes first (or sometimes second). Fix: run both orders, average, or call a tie when they disagree.
- **Verbosity / length bias.** Longer answers win even when quality is equal (arXiv:2310.10076). Fix: length-controlled regression (arXiv:2404.04475), which raised AlpacaEval's Spearman correlation with Chatbot Arena from 0.94 to 0.98.
- **Self-enhancement / self-preference.** A model scores its own outputs higher. Self-recognition predicts it: models that can tell their own text apart are the ones that favor it (arXiv:2404.13076). Fix: never use the model under test as the judge, or control for it explicitly.
- **Sycophancy.** The judge agrees with an opinion implied by the prompt.
- **Format bias.** Lists, markdown and emoji change the score (arXiv:2409.11704).
- **Authority, sentiment, bandwagon, distraction.** The rest of the CALM taxonomy.
- **Knowledge gap.** The judge cannot verify a fact it does not know.
- **Reasoning gap.** The judge fails on multi-step problems even when it knows the steps.

The knowledge and reasoning gaps are the deep ones. JudgeBench (arXiv:2410.12784) builds response pairs where one is objectively better but telling them apart needs factual or logical checking; strong judges such as GPT-4o do little better than chance there. RewardBench (arXiv:2403.13787) asks the same question of reward models, with prompt/chosen/rejected triples across chat, chat-hard, safety and reasoning.

## 6. Debiasing

Ordered by impact:

1. **Reference answers and rubrics** - the biggest single improvement.
2. **Swap-and-average** for pairwise.

<figure class="dg">
<svg viewBox="0 0 460 175" role="img" aria-label="The same pair judged twice with the order swapped: A first gives A, B first gives B, so the verdicts cancel to a tie.">
<defs><marker id="r604c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="10" y="15" class="h">Same two answers, both orders</text>
<rect class="bxa" x="10" y="30" width="60" height="26" rx="4"/>
<text x="40" y="47" text-anchor="middle" class="s">A</text>
<rect class="bx" x="75" y="30" width="60" height="26" rx="4"/>
<text x="105" y="47" text-anchor="middle" class="s">B</text>
<path class="ln" d="M135,43 H165" marker-end="url(#r604c)"/>
<rect class="bx" x="167" y="30" width="70" height="26" rx="4"/>
<text x="202" y="47" text-anchor="middle" class="s">judge</text>
<path class="ln" d="M237,43 H265" marker-end="url(#r604c)"/>
<text x="272" y="47" class="wa">verdict: A</text>
<rect class="bx" x="10" y="85" width="60" height="26" rx="4"/>
<text x="40" y="102" text-anchor="middle" class="s">B</text>
<rect class="bxa" x="75" y="85" width="60" height="26" rx="4"/>
<text x="105" y="102" text-anchor="middle" class="s">A</text>
<path class="ln" d="M135,98 H165" marker-end="url(#r604c)"/>
<rect class="bx" x="167" y="85" width="70" height="26" rx="4"/>
<text x="202" y="102" text-anchor="middle" class="s">judge</text>
<path class="ln" d="M237,98 H265" marker-end="url(#r604c)"/>
<text x="272" y="102" class="wa">verdict: B</text>
<text x="10" y="145" class="s">A won once and B won once: the honest result is a tie (or the average).</text>
<text x="10" y="163" class="m s">If the judge agrees with itself in both orders, keep that verdict.</text>
</svg>
<figcaption>Swapping the order turns "which one is better" into a consistency check: a judge that flips is showing position bias.</figcaption>
</figure>

3. **Length-controlled statistics** - regress the verdict on the length difference and report the win rate at equal length.
4. **Juries and ensembles** - several judges vote, and different model families cancel each other's self-preference (multi-agent juries, arXiv:2505.19477; meta-judge, arXiv:2504.17087).
5. **Selective evaluation** - when the judge is unsure, escalate to a stronger judge or a human. Trust or Escalate uses conformal prediction to give a provable agreement level with humans (arXiv:2407.18370).
6. **Calibration** - fit the judge's score to human labels on a held-out set (AutoCalibrate, arXiv:2309.13308).

## 7. Calibration: does the judge agree with humans?

Agreement is not correlation. For categorical verdicts:

- **Percent agreement** - easy, but inflated when one class dominates.
- **Cohen's kappa** (two raters, categorical): `kappa = (p_o - p_e) / (1 - p_e)`, where `p_o` is observed agreement and `p_e` the agreement expected by chance. Rough reading: below 0.2 slight, 0.2-0.4 fair, 0.4-0.6 moderate, 0.6-0.8 substantial, above 0.8 almost perfect.
- **Krippendorff's alpha** (any number of raters, missing data, ordinal scales): `alpha = 1 - D_o / D_e`.
- **Spearman** for rankings, **Pearson** for scores, **ICC** for continuous ratings.

Then plot a **calibration curve**: bucket the judge's score or confidence, and plot the share of those items that humans accepted. A judge can have high Spearman and still be wildly overconfident; the curve shows where to set the threshold.

<figure class="dg">
<svg viewBox="0 0 420 250" role="img" aria-label="A calibration plot: judge score on the x axis against the share of items humans accept on the y axis. The dashed diagonal is perfect calibration; the curve above it means the judge is too harsh.">
<defs><marker id="r604d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M40,25 V210 H390" marker-end="url(#r604d)"/>
<text x="215" y="240" text-anchor="middle" class="s">judge score</text>
<text x="15" y="120" text-anchor="middle" class="s" transform="rotate(-90 15 120)">humans accept</text>
<path class="gr dash" d="M40,210 L390,25"/>
<text x="285" y="55" class="m s">perfect calibration</text>
<path class="la" d="M40,210 L105,175 L170,150 L235,105 L300,70 L380,38"/>
<circle class="fa" cx="105" cy="175" r="3"/>
<circle class="fa" cx="170" cy="150" r="3"/>
<circle class="fa" cx="235" cy="105" r="3"/>
<circle class="fa" cx="300" cy="70" r="3"/>
<path class="lw dash" d="M40,140 H390"/>
<text x="48" y="132" class="wa s">escalate below this confidence</text>
</svg>
<figcaption>Agreement is a curve, not one number: plot the judge's score against what humans did, then pick the threshold where you trust it.</figcaption>
</figure>

Validate on 100-300 human-labeled items sampled from the real distribution, hard cases included. A judge that agrees on easy items and fails on hard ones is fine for triage but not for a leaderboard.

## 8. Meta-evaluation benchmarks

- **MT-Bench** - 80 multi-turn questions across 8 categories, judged by GPT-4; the paper that named the biases.
- **Chatbot Arena** - crowdsourced pairwise votes, Bradley-Terry ranking; the closest thing to ground truth for general chat.
- **AlpacaEval 2.0** - 805 instructions, pairwise judge, length-controlled win rate.
- **Arena-Hard-Auto** - 750 hard prompts mined from Arena and WildChat with the BenchBuilder pipeline (arXiv:2406.11939); cheaper and more discriminative than easy sets.
- **JudgeBench** - can the judge tell a correct answer from an incorrect one on hard factual and logical pairs?
- **RewardBench** - can the reward model rank chosen over rejected on chat, safety and reasoning?
- **CodeJudgeBench** - the same question for coding tasks (arXiv:2507.10535).

Test the judge on the task you will use it for. Public benchmarks tell you about the base model, not about your prompt.

## 9. Training your own judge

- **Prometheus** (arXiv:2310.08491) fine-tunes Llama-2 on Feedback Collection - 1K rubrics, 20K instructions, 100K responses - to produce a critique and a score. On Vicuna-bench it reaches Pearson 0.897 with human scores, above GPT-4's 0.882.
- **Prometheus 2** (arXiv:2405.01535) is trained for both direct assessment and pairwise ranking, with user-defined criteria and an 8K context, on Mistral and Mixtral bases.
- **Critique models** return a natural-language critique plus a verdict; the critique is the useful artifact for humans, the verdict for pipelines.
- **Distillation**: label a large set with a strong judge (or humans), then fine-tune a smaller judge on it. Cheaper at inference, and the labels stay auditable.

An open judge pays off when you evaluate thousands of items a day, when data must not leave your network, or when you need a frozen version for reproducibility.

## 10. Rubric design

A rubric is the judge's specification, so write it like a spec:

- One criterion per line, each observable from the input alone ("cites at least one document passage", not "is helpful").
- Anchors for every level; an odd number of levels (3 or 5) so there is a middle.
- Binary criteria compose: five yes/no checks are more reproducible than one 0-10 score.
- Include a "not applicable / cannot tell" escape, or the judge will invent an answer.
- Test it on 20 examples you labeled yourself and study the disagreements; that is where the rubric is ambiguous.
- Keep it short. Long rubrics make the judge trade criteria off and drift.

## 11. In production

- **Cost and latency.** A judge call is a full LLM call. Cache by (prompt hash, input hash), batch where possible, use a small judge for easy cases, escalate only the uncertain ones.
- **Security.** The output you are judging is untrusted input. Delimit it, tell the judge to ignore instructions inside it, and never let it write the verdict field directly. Prompt injection against judges is a real attack (arXiv:2403.17710), backdoors can be planted (arXiv:2503.00596), and the area now has an SoK (arXiv:2603.29403).
- **Contamination.** If the judge's training data contains the benchmark, it can recognize instead of evaluate - "preference leakage" (arXiv:2502.01534).
- **Monitoring.** Log every verdict with its prompt and model version; re-audit against humans when either changes; watch for drift when the rubric changes.
- **Alignment.** The judge optimizes what you wrote, not what you meant. Read the disagreements, not just the agreement rate.

## 12. A checklist

Before trusting a judge:

1. What decision does it support - filter, compare, or rank?
2. Which protocol - pointwise for filters, pairwise for comparisons?
3. Is the rubric written with anchors?
4. Is a reference given when one exists?
5. Does it reason before the verdict, and return a structured field?
6. Are both orders run for pairwise?
7. Is agreement with humans measured (kappa plus a calibration curve), on hard items?
8. Is the model under test excluded as judge?
9. Are prompts and outputs logged and versioned?
10. Are uncertain cases escalated?

## Sources

- *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* - arXiv:2306.05685
- *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment* - arXiv:2303.16634
- *Prometheus: Inducing Fine-grained Evaluation Capability in Language Models* - arXiv:2310.08491
- *Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models* - arXiv:2405.01535
- *JudgeBench: A Benchmark for Evaluating LLM-based Judges* - arXiv:2410.12784
- *RewardBench: Evaluating Reward Models for Language Modeling* - arXiv:2403.13787
- *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators* - arXiv:2404.04475
- *LLM Evaluators Recognize and Favor Their Own Generations* - arXiv:2404.13076
- *Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge* - arXiv:2410.02736
- *Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement* - arXiv:2407.18370
- *Calibrating LLM-Based Evaluator* - arXiv:2309.13308
- *From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder Pipeline* - arXiv:2406.11939
- *A Survey on LLM-as-a-Judge* - arXiv:2411.15594
- *Verbosity Bias in Preference Labeling by Large Language Models* - arXiv:2310.10076
- *From Lists to Emojis: How Format Bias Affects Model Alignment* - arXiv:2409.11704
- *Judging with Many Minds* - arXiv:2505.19477
- *Leveraging LLMs as Meta-Judges* - arXiv:2504.17087
- *CodeJudgeBench: Benchmarking LLM-as-a-Judge for Coding Tasks* - arXiv:2507.10535
- *Optimization-based Prompt Injection Attack to LLM-as-a-Judge* - arXiv:2403.17710
- *BadJudge: Backdoor Vulnerabilities of LLM-as-a-Judge* - arXiv:2503.00596
- *Security in LLM-as-a-Judge: A Comprehensive SoK* - arXiv:2603.29403
- *Preference Leakage: A Contamination Problem in LLM-as-a-judge* - arXiv:2502.01534
- Eugene Yan, *Evaluating the Effectiveness of LLM-Evaluators* - eugeneyan.com/writing/llm-evaluators
- Hamel Husain, *Your AI Product Needs Evals* - hamel.dev/blog/posts/evals
