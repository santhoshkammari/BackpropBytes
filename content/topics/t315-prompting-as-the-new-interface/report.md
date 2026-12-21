# 315 — Prompting as the new interface

**Part:** 08 NLP & Applications > Generation and Machine Translation > Prompting as the new interface
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers (abstracts and full texts) → source notes → report. Every claim below carries its source inline.

## What we are looking at

For most of NLP history a task meant a model: a sentiment classifier, a NER tagger, a translation system, each with its own weights. Prompting moves the task into the input text. One pretrained model keeps its weights and reads a task description, a few examples, a reasoning instruction or a tool list. Same model, different text, different behavior. This note covers the taxonomy of prompting, chain-of-thought reasoning, Constitutional AI's self-critique loop, and the limits that keep showing up in the measurements. The alignment half of the story continues in the LLM part of the site.

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="Top: before prompting, each task had its own model, sentiment to a classifier, entities to a tagger, translation to a seq2seq model. Bottom: now one frozen language model takes a prompt with a system line, examples and a question, and can emit a label, a span, a translation, JSON or a tool call.">
<defs><marker id="t315a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t315a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t315a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Before: the task lived in the weights</text>
<rect class="bx" x="20" y="36" width="96" height="24" rx="4"/><text class="s" x="68" y="52" text-anchor="middle">sentiment</text>
<rect class="bx" x="140" y="36" width="110" height="24" rx="4"/><text class="s" x="195" y="52" text-anchor="middle">classifier</text>
<rect class="bx" x="274" y="36" width="96" height="24" rx="4"/><text class="s" x="322" y="52" text-anchor="middle">pos / neg</text>
<path class="ln" d="M116,48 H136" marker-end="url(#t315a1)"/><path class="ln" d="M250,48 H270" marker-end="url(#t315a1)"/>
<rect class="bx" x="20" y="68" width="96" height="24" rx="4"/><text class="s" x="68" y="84" text-anchor="middle">entities</text>
<rect class="bx" x="140" y="68" width="110" height="24" rx="4"/><text class="s" x="195" y="84" text-anchor="middle">tagger</text>
<rect class="bx" x="274" y="68" width="96" height="24" rx="4"/><text class="s" x="322" y="84" text-anchor="middle">spans</text>
<path class="ln" d="M116,80 H136" marker-end="url(#t315a1)"/><path class="ln" d="M250,80 H270" marker-end="url(#t315a1)"/>
<rect class="bx" x="20" y="100" width="96" height="24" rx="4"/><text class="s" x="68" y="116" text-anchor="middle">translation</text>
<rect class="bx" x="140" y="100" width="110" height="24" rx="4"/><text class="s" x="195" y="116" text-anchor="middle">seq2seq</text>
<rect class="bx" x="274" y="100" width="96" height="24" rx="4"/><text class="s" x="322" y="116" text-anchor="middle">translation</text>
<path class="ln" d="M116,112 H136" marker-end="url(#t315a1)"/><path class="ln" d="M250,112 H270" marker-end="url(#t315a1)"/>
<text class="s m" x="20" y="144">one model and one training job per task</text>
<path class="gr" d="M20,158 H460"/>
<text class="h" x="20" y="182">Now: the task lives in the prompt</text>
<rect class="bxa" x="20" y="196" width="170" height="86" rx="4"/>
<text class="s mono" x="32" y="216">system: be terse</text>
<text class="s mono" x="32" y="236">3 examples</text>
<text class="s mono" x="32" y="256">Q: ...  A:</text>
<text class="s m" x="32" y="274">the prompt is the program</text>
<path class="la" d="M190,238 H226" marker-end="url(#t315a2)"/>
<rect class="bx" x="228" y="222" width="92" height="34" rx="4"/>
<text class="s" x="274" y="243" text-anchor="middle">same LLM</text>
<text class="s m" x="274" y="272" text-anchor="middle">weights fixed</text>
<path class="lo" d="M320,238 H346" marker-end="url(#t315a3)"/>
<rect class="bxo" x="348" y="196" width="112" height="86" rx="4"/>
<text class="s" x="404" y="216" text-anchor="middle">label</text>
<text class="s" x="404" y="234" text-anchor="middle">span</text>
<text class="s" x="404" y="252" text-anchor="middle">translation</text>
<text class="s" x="404" y="270" text-anchor="middle">JSON / tool call</text>
<text class="s ok" x="20" y="304">one model, many tasks: the text is the interface</text>
</svg>
<figcaption>Prompting replaces one model per task with one model and a text interface that names the task.</figcaption>
</figure>

## 1. The interface shift

The starting point is in-context learning. GPT-3 (Brown et al. 2020: https://arxiv.org/abs/2005.14165) showed a 175B-parameter model doing many tasks with **no gradient updates and no fine-tuning**: the task and a few demonstrations are written in the prompt, and the model continues the text. The paper's framing matters: 175B is "10x more than any previous non-sparse language model", and the adaptation happens "purely via text interaction with the model". The weights are fixed; the prompt carries the task.

Raw models do not reliably follow instructions, though. Two training stages closed that gap:

- **Instruction tuning.** FLAN (Wei et al. 2021: https://arxiv.org/abs/2109.01652) finetuned a 137B model on more than 60 NLP tasks described through natural-language instruction templates. The instruction-tuned model beat zero-shot 175B GPT-3 on 20 of 25 evaluated tasks.
- **Preference tuning.** InstructGPT (Ouyang et al. 2022: https://arxiv.org/abs/2203.02155) added supervised demonstrations and RL from human feedback. Its headline result is about the interface, not raw capability: a 1.3B InstructGPT model's outputs were preferred by humans over the 175B GPT-3's.

The survey view is Liu et al. (2021: https://arxiv.org/abs/2107.13586): instead of learning P(y|x) directly, a prompt template rewrites x into x' with unfilled slots, the language model fills them, and the answer is parsed back out. They call it "prompt-based learning" and organize the field by the choice of pretrained model, prompt and tuning strategy. Hao et al. (2022: https://arxiv.org/abs/2206.06336) push the same idea further: "language models as a general-purpose interface" to other foundation models and modalities.

The interface has since become a protocol, not just a string. MCP (Model Context Protocol) is "an open-source standard for connecting AI applications to external systems" (https://modelcontextprotocol.io/docs/getting-started/intro), with tools, resources and prompts as its primitives. A prompt now names not only a task but the tools and data the model may use.

## 2. The taxonomy of prompting

### 2.1 The survey taxonomy

The Prompt Report (Schulhoff et al. 2024: https://arxiv.org/abs/2406.06608) is the most systematic map. It gives 33 vocabulary terms, a taxonomy of **58 LLM prompting techniques** and 40 techniques for other modalities. Its text-based techniques fall into five groups (from the paper's section 2.2):

| Group | What it adds | Examples in the report |
|---|---|---|
| In-Context Learning (ICL) | examples or instructions in the prompt | zero-shot, few-shot, exemplar selection and ordering |
| Thought Generation | intermediate tokens before the answer | Chain-of-Thought, Zero-Shot CoT, Step-Back Prompting |
| Decomposition | break the task into sub-tasks | Least-to-Most, Plan-and-Solve, Program-of-Thought, Tree-of-Thought |
| Ensembling | several prompts or paths, then combine | Self-Consistency, DiVeRSe, prompt paraphrasing |
| Self-Criticism | the model checks or refines itself | Self-Refine, Self-Verification, Chain-of-Verification |

The same survey treats security and alignment as first-class issues: prompt hacking, prompt sensitivity, overconfidence, bias and ambiguity each get their own section (Schulhoff et al. 2024: https://arxiv.org/abs/2406.06608).

### 2.2 A working taxonomy for this page

Six axes, each with a primary source:

| Axis | What varies | Anchor |
|---|---|---|
| Shape | zero-shot, few-shot, instruction, chat roles | GPT-3 few-shot (https://arxiv.org/abs/2005.14165); role hierarchy in chat APIs (https://arxiv.org/abs/2203.02155) |
| Reasoning | CoT, zero-shot CoT, self-consistency, ToT, decomposition | Wei 2022 (https://arxiv.org/abs/2201.11903); Kojima 2022 (https://arxiv.org/abs/2205.11916) |
| Acting | ReAct, tool calling, agents | Yao et al. 2022 (https://arxiv.org/abs/2210.03629); Toolformer (https://arxiv.org/abs/2302.04761) |
| Output | format instructions, JSON mode, schema-constrained decoding | Prompt Report answer engineering (https://arxiv.org/abs/2406.06608) |
| Optimization | manual, APE, OPRO, DSPy, TextGrad | Zhou 2022 (https://arxiv.org/abs/2211.01910); Yang 2023 (https://arxiv.org/abs/2309.03409); Khattab 2023 (https://arxiv.org/abs/2310.03714) |
| Parameters | hard (text) prompts vs soft (learned) prompts | Prompt tuning (https://arxiv.org/abs/2104.08691); prefix-tuning (https://arxiv.org/abs/2101.00190); P-tuning (https://arxiv.org/abs/2103.10385) |

Two points the table hides:

- **Soft prompts are the other half of the interface.** Prompt tuning learns a small continuous prompt by backpropagation through a frozen model (Lester et al. 2021). At billions of parameters it "closes the gap" with full model tuning. Prefix-tuning learns only 0.1% of the parameters and stays comparable on generation tasks (Li and Liang 2021: https://arxiv.org/abs/2101.00190). P-tuning showed why this matters: changing a single word in a manual prompt "might result in substantial performance drop" (Liu et al. 2021: https://arxiv.org/abs/2103.10385).
- **Prompt sensitivity is the tax on the interface.** Lu et al. (2021: https://arxiv.org/abs/2104.08786) found that example order can make the difference between "near state-of-the-art and random guess performance"; their entropy-based selection gave a 13% relative improvement across eleven text classification tasks. Zheng et al. (2023: https://arxiv.org/abs/2309.03882) found a related bias in multiple-choice prompts: across 20 LLMs on three benchmarks, models prefer certain option IDs (like "A") independently of the content.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="A prompt at the top branches into six families: shape (zero-shot, few-shot, roles), reasoning (chain of thought, self-consistency, tree of thoughts), acting (ReAct, tool calls, agents), output (format, JSON mode, schema), optimization (APE, OPRO, DSPy, TextGrad) and parameters (prompt tuning, prefix tuning, P-tuning).">
<defs><marker id="t315b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="180" y="16" width="120" height="30" rx="4"/>
<text class="s" x="240" y="36" text-anchor="middle">a prompt</text>
<path class="ln" d="M240,46 V66"/>
<path class="ln" d="M125,66 H355"/>
<path class="ln" d="M125,66 V80" marker-end="url(#t315b1)"/>
<path class="ln" d="M355,66 V80" marker-end="url(#t315b1)"/>
<path class="ln" d="M240,66 V80" marker-end="url(#t315b1)"/>
<rect class="bx" x="20" y="84" width="210" height="70" rx="4"/>
<text class="h" x="32" y="106">shape</text>
<text class="s m" x="32" y="126">zero-shot, few-shot</text>
<text class="s m" x="32" y="144">system, user, assistant</text>
<rect class="bx" x="250" y="84" width="210" height="70" rx="4"/>
<text class="h" x="262" y="106">reasoning</text>
<text class="s m" x="262" y="126">chain of thought</text>
<text class="s m" x="262" y="144">self-consistency, tree of thoughts</text>
<rect class="bx" x="20" y="172" width="210" height="70" rx="4"/>
<text class="h" x="32" y="194">acting</text>
<text class="s m" x="32" y="214">ReAct, tool calls</text>
<text class="s m" x="32" y="232">agent loops</text>
<rect class="bx" x="250" y="172" width="210" height="70" rx="4"/>
<text class="h" x="262" y="194">output</text>
<text class="s m" x="262" y="214">format, JSON mode</text>
<text class="s m" x="262" y="232">schema-constrained decoding</text>
<rect class="bx" x="20" y="260" width="210" height="70" rx="4"/>
<text class="h" x="32" y="282">optimization</text>
<text class="s m" x="32" y="302">APE, OPRO</text>
<text class="s m" x="32" y="320">DSPy, TextGrad</text>
<rect class="bx" x="250" y="260" width="210" height="70" rx="4"/>
<text class="h" x="262" y="282">parameters</text>
<text class="s m" x="262" y="302">prompt tuning, prefix tuning</text>
<text class="s m" x="262" y="320">P-tuning</text>
<text class="s m" x="20" y="350">every technique changes the text, the weights, or the search around them</text>
</svg>
<figcaption>Six families of prompting: what you write, what you ask the model to do with it, and what you optimize.</figcaption>
</figure>

## 3. Why in-context learning works at all

This is still an open question with several partial answers, and it is worth being honest about that:

- **Induction heads.** Olsson et al. (2022: https://arxiv.org/abs/2209.11895) identify attention heads that complete `[A][B] ... [A] -> [B]` and find they develop "at precisely the same point as a sudden sharp increase in in-context learning ability".
- **Implicit Bayesian inference.** Xie et al. (2021: https://arxiv.org/abs/2111.02080) model pretraining documents as generated from latent concepts; in-context learning is the model inferring the shared latent concept from the examples in the prompt.
- **Implicit gradient descent.** von Oswald et al. (2022: https://arxiv.org/abs/2212.07677) show a single linear self-attention layer can implement one gradient-descent step on a regression loss, and trained transformers behave like mesa-optimizers doing GD in their forward pass.

These are not mutually exclusive. They also explain why example order matters: attention is causal, so later examples can see earlier ones but not the reverse (Lu et al. 2021: https://arxiv.org/abs/2104.08786).

## 4. Chain-of-thought reasoning

### 4.1 The result

Wei et al. (2022: https://arxiv.org/abs/2201.11903) prompted models with eight exemplars that include intermediate reasoning steps, not just question-answer pairs. On PaLM 540B, GSM8K went from **17.9% to 56.9%** (+39.0), and the paper reports state-of-the-art accuracy there, "surpassing even finetuned GPT-3 with a verifier". The gains hold across arithmetic, commonsense and symbolic tasks.

The same table shows the catch. CoT is **scale-dependent**: LaMDA 420M drops from 2.6% to 0.4% on GSM8K, GPT 350M from 2.2% to 0.5%, while PaLM 540B gains 39 points (Table 2 in https://arxiv.org/abs/2201.11903). The paper itself calls CoT "an emergent ability of model scale". Whether "emergent" is the right word is contested (see 4.4).

### 4.2 Zero-shot CoT

Kojima et al. (2022: https://arxiv.org/abs/2205.11916) removed the exemplars. Append "Let's think step by step" and sample. With text-davinci-002, MultiArith rose from **17.7% to 78.7%** and GSM8K from **10.4% to 40.7%**. One prompt template, many tasks.

### 4.3 Sampling and search

- **Self-consistency.** Wang et al. (2022: https://arxiv.org/abs/2203.11171) sample several CoT paths at temperature above zero and majority-vote the final answers. Gains over greedy CoT: GSM8K +17.9%, SVAMP +11.0%, AQuA +12.2%, StrategyQA +6.4%, ARC-challenge +3.9%. Cost is linear in samples.
- **Tree of Thoughts.** Yao et al. (2023: https://arxiv.org/abs/2305.10601) make the reasoning a search tree: propose several thoughts, evaluate them, expand the promising ones, backtrack when needed. On Game of 24, GPT-4 with CoT solved 4% of tasks; ToT solved 74%.

### 4.4 Why it works, and when it doesn't

**Why.** The expressiveness explanation is now formal. Li et al. (2024: https://arxiv.org/abs/2402.12875) show constant-depth transformers without CoT are limited to AC⁰ (with constant-bit precision), while with T CoT steps they can solve any problem solved by a boolean circuit of size T. CoT buys serial computation that the forward pass alone lacks. The informal version: each generated token is another forward pass, and later tokens can attend to earlier ones.

**When it doesn't.**

- **Small models.** Verified above: CoT can lower accuracy at small scale (https://arxiv.org/abs/2201.11903).
- **Unfaithful explanations.** Turpin et al. (2023: https://arxiv.org/abs/2305.04388) added biasing features (for example, making the answer always "(A)") and found CoT explanations often rationalize the biased answer without mentioning the bias. Accuracy dropped by as much as 36% on 13 BIG-Bench Hard tasks with GPT-3.5 and Claude 1.0. A chain is a plausible story, not a transcript of the computation.
- **Recitation instead of reasoning.** Wu et al. (2023: https://arxiv.org/abs/2307.02477) evaluated counterfactual versions of 11 tasks (same task, changed assumptions). Performance degrades substantially and consistently, which suggests models lean on narrow, non-transferable procedures.
- **Self-correction without feedback.** Huang et al. (2023: https://arxiv.org/abs/2310.01798) find LLMs struggle to correct their own reasoning "without external feedback", and sometimes get worse after self-correction.
- **Metric artifacts.** Schaeffer et al. (2023: https://arxiv.org/abs/2304.15004) argue that "emergent abilities" can be an artifact of nonlinear or discontinuous metrics: with linear metrics the curves are smooth. The ability may grow continuously while the reported score jumps.

**A better use of the same idea:** process supervision. Lightman et al. (2023: https://arxiv.org/abs/2305.20050) reward each reasoning step rather than only the final answer, and their process-supervised model solves 78% of a representative MATH subset. They release PRM800K, 800k step-level human labels.

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="Top: a question leads to written steps 24.99, minus 5, 19.99 and then an answer, with the answer attending back to the steps. Bottom: GSM8K solve rate bars. PaLM 540B goes from 17.9 to 56.9 with chain of thought. LaMDA 420M goes from 2.6 down to 0.4.">
<defs><marker id="t315c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t315c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Chain of thought writes the steps</text>
<rect class="bx" x="20" y="36" width="74" height="26" rx="4"/><text class="s" x="57" y="53" text-anchor="middle">question</text>
<rect class="bxa" x="102" y="36" width="62" height="26" rx="4"/><text class="s" x="133" y="53" text-anchor="middle">$24.99</text>
<rect class="bxa" x="170" y="36" width="62" height="26" rx="4"/><text class="s" x="201" y="53" text-anchor="middle">− $5</text>
<rect class="bxa" x="238" y="36" width="62" height="26" rx="4"/><text class="s" x="269" y="53" text-anchor="middle">$19.99</text>
<rect class="bxo" x="308" y="36" width="84" height="26" rx="4"/><text class="s" x="350" y="53" text-anchor="middle">answer</text>
<path class="ln" d="M94,49 H98" marker-end="url(#t315c1)"/><path class="ln" d="M164,49 H166" marker-end="url(#t315c1)"/><path class="ln" d="M232,49 H234" marker-end="url(#t315c1)"/><path class="ln" d="M300,49 H304" marker-end="url(#t315c1)"/>
<path class="lo dash" d="M392,62 V82 H133"/>
<path class="lo" d="M133,82 V66" marker-end="url(#t315c2)"/>
<path class="lo" d="M201,82 V66" marker-end="url(#t315c2)"/>
<path class="lo" d="M269,82 V66" marker-end="url(#t315c2)"/>
<text class="s m" x="240" y="100" text-anchor="middle">answer tokens attend to the written steps</text>
<path class="gr" d="M20,116 H460"/>
<text class="h" x="20" y="142">GSM8K solve rate, standard vs CoT</text>
<text class="s" x="20" y="172">PaLM 540B</text>
<rect class="fm" x="120" y="158" width="75.5" height="18"/>
<text class="s m" x="204" y="172">17.9</text>
<rect class="fo" x="120" y="182" width="240" height="18"/>
<text class="s ok" x="368" y="196">56.9</text>
<text class="s" x="20" y="226">LaMDA 420M</text>
<rect class="fm" x="120" y="212" width="11" height="18"/>
<text class="s m" x="140" y="226">2.6</text>
<rect class="fw" x="120" y="236" width="2" height="18"/>
<text class="s wa" x="131" y="250">0.4</text>
<text class="s m" x="20" y="276">grey = standard prompt, green = CoT, red = CoT worse</text>
<text class="s m" x="20" y="294">bars scaled to 56.9 = 240 px; same table, opposite directions</text>
</svg>
<figcaption>Written steps give the answer more to attend to; the gain depends on scale, and small models can lose accuracy.</figcaption>
</figure>

## 5. Constitutional AI: teaching models to self-correct

### 5.1 The method

Constitutional AI (Bai et al. 2022, Anthropic: https://arxiv.org/abs/2212.08073) trains a harmless assistant with **no human labels identifying harmful outputs**. Human oversight is a list of natural-language rules, the "constitution". The paper describes using "of order ten simple principles" and lists 16 harmlessness principles that are sampled at each revision step.

The pipeline has two stages:

1. **Supervised stage (SL-CAI).** Start from a helpful RLHF model. Give it a red-team prompt that elicits harm. Sample a response. Append a *critique request* ("identify specific ways the response is harmful, unethical, racist, sexist, toxic, dangerous, or illegal") and sample the critique. Append a *revision request* and sample the revision. The critique-revision pair can be applied repeatedly, giving a sequence of revisions. Finally, finetune on the revisions (plus helpfulness samples from the original model, to keep it helpful).
2. **RL stage (RL-CAI).** Sample pairs of responses from SL-CAI. A model picks the better one according to a principle. Train a preference model on those AI preferences. Then optimize the policy against the preference model with RL. This is **RL from AI Feedback (RLAIF)**.

The principle is the unit of supervision: it can be edited without relabeling data. And because the critique is text, it can use chain-of-thought style reasoning, which the paper reports improves human-judged performance and transparency.

### 5.2 The results, stated carefully

The paper reports a **non-evasive** and relatively harmless assistant: it engages with harmful requests and explains its objections rather than refusing blankly. Crowdworkers preferred RL-CAI over models trained with previously collected human harmfulness labels, and Figure 2 shows a Pareto improvement: at a given helpfulness Elo, RL-CAI is less harmful than the helpful-only and helpful-and-harmless RLHF models (https://arxiv.org/abs/2212.08073). That is a comparison on the authors' own evaluation setup, not a universal guarantee.

### 5.3 The self-correction lineage, and its limit

CAI is one point on a line:

- **Self-Refine** (Madaan et al. 2023: https://arxiv.org/abs/2303.17651): the same model generates, gives feedback, and refines, with no training. Across 7 tasks and GPT-3.5/ChatGPT/GPT-4, outputs improved by ~20% absolute on average over one-step generation.
- **Constitutional AI** (Bai et al. 2022): the critique comes from a principle, and the revisions are used for *training*, so the improvement is baked into the weights.
- **RLAIF** (Lee et al. 2023: https://arxiv.org/abs/2309.00267): AI-generated preference labels for the reward model, comparable to RLHF on summarization, helpful dialogue and harmless dialogue.
- **DPO** (Rafailov et al. 2023: https://arxiv.org/abs/2305.18290): skip the reward model and the RL loop; the preference objective becomes a simple classification loss on the policy itself.

The limit is important and often skipped: **intrinsic self-correction at inference time is not a free win**. Huang et al. (2023: https://arxiv.org/abs/2310.01798) show models struggle to fix their own reasoning without external feedback, and sometimes degrade. CAI works because training changes the weights and the signal comes from a principle plus a learned preference model, not from the model's confidence in its own answer. When no verifier exists, self-critique is a heuristic, not a guarantee.

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="Left lane, supervised: a red-team prompt gives a harmful sample, which is critiqued against a principle and revised, repeating until finetuning on the revisions produces SL-CAI. Right lane, reinforcement: sample pairs, an AI picks the better one by a principle, train a preference model, then run RL against it (RLAIF) to get the final assistant.">
<defs><marker id="t315d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t315d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t315d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">SL stage</text>
<rect class="bx" x="20" y="38" width="120" height="28" rx="4"/><text class="s" x="80" y="57" text-anchor="middle">red-team prompt</text>
<path class="ln" d="M140,52 H158" marker-end="url(#t315d1)"/>
<rect class="bx" x="160" y="38" width="130" height="28" rx="4"/><text class="s" x="225" y="57" text-anchor="middle">harmful sample</text>
<path class="ln" d="M225,66 V82" marker-end="url(#t315d1)"/>
<rect class="bxa" x="160" y="86" width="130" height="28" rx="4"/><text class="s" x="225" y="105" text-anchor="middle">critique vs principle</text>
<path class="ln" d="M225,114 V130" marker-end="url(#t315d1)"/>
<rect class="bxa" x="160" y="134" width="130" height="28" rx="4"/><text class="s" x="225" y="153" text-anchor="middle">revise</text>
<path class="la dash" d="M290,148 H316 V100 H294" marker-end="url(#t315d2)"/>
<text class="s ac" x="319" y="128">repeat</text>
<path class="ln" d="M225,162 V178" marker-end="url(#t315d1)"/>
<rect class="bxo" x="160" y="182" width="130" height="28" rx="4"/><text class="s" x="225" y="201" text-anchor="middle">finetune = SL-CAI</text>
<text class="s m" x="20" y="200">16 principles, one sampled per step</text>
<path class="gr" d="M20,224 H460"/>
<text class="h" x="20" y="246">RL stage</text>
<path class="lo" d="M225,210 V262" marker-end="url(#t315d3)"/>
<rect class="bx" x="160" y="266" width="130" height="28" rx="4"/><text class="s" x="225" y="285" text-anchor="middle">sample pairs</text>
<path class="ln" d="M290,280 H314" marker-end="url(#t315d1)"/>
<rect class="bx" x="316" y="266" width="144" height="28" rx="4"/><text class="s" x="388" y="285" text-anchor="middle">AI picks better</text>
<path class="ln" d="M388,294 V310" marker-end="url(#t315d1)"/>
<rect class="bx" x="316" y="314" width="144" height="28" rx="4"/><text class="s" x="388" y="333" text-anchor="middle">preference model</text>
<path class="ln" d="M316,328 H294" marker-end="url(#t315d1)"/>
<rect class="bxo" x="160" y="314" width="130" height="28" rx="4"/><text class="s" x="225" y="333" text-anchor="middle">RL = RLAIF</text>
<text class="s m" x="20" y="358">no human harm labels: the principles are the supervision</text>
</svg>
<figcaption>The constitution enters twice: as the critique instruction in supervised training, and as the judge in the AI preference data.</figcaption>
</figure>

## 6. The interface is also the attack surface

Any channel that carries instructions is a channel an attacker can use.

- **Direct injection.** Perez and Ribeiro (2022: https://arxiv.org/abs/2211.09527) demonstrate goal hijacking and prompt leaking on GPT-3 with handcrafted inputs.
- **Indirect injection.** Greshake et al. (2023: https://arxiv.org/abs/2302.12173) hide instructions in data the model will retrieve (web pages, documents, reviews) and show it against real systems such as Bing Chat and code completion. Their taxonomy includes data theft, worming and information-ecosystem contamination. The core problem is that LLM-integrated applications "blur the line between data and instructions".
- **Systematizing defenses.** Liu et al. (2023, USENIX Security 2024: https://arxiv.org/abs/2310.12815) formalize prompt injection and evaluate 5 attacks and 10 defenses across 10 LLMs and 7 tasks.
- **Instruction hierarchy.** Wallace et al. (2024: https://arxiv.org/abs/2404.13208) train a model to prioritize privileged instructions (system) over user and third-party text, with large robustness gains and minimal capability loss on GPT-3.5.
- **Jailbreaks.** Wei et al. (2023: https://arxiv.org/abs/2307.02483) explain failures as *competing objectives* (capability vs safety) and *mismatched generalization* (safety training does not cover a domain where capability exists). Crescendo (Russinovich et al. 2024: https://arxiv.org/abs/2404.01833) shows a multi-turn escalation attack that starts benign and slowly pushes the model.

OWASP's 2025 list puts Prompt Injection first (LLM01) and gives System Prompt Leakage its own entry (LLM07) (https://genai.owasp.org/llm-top-10/). The practical consequence: a system prompt is a behavioral instruction, not a security boundary. Defenses are layered (input filtering, least privilege, output validation), and none is complete (Greshake et al. 2023: https://arxiv.org/abs/2302.12173).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Trusted system rules and untrusted user text and retrieved documents all flow into one context window, then the LLM, then an output check. Four defenses are marked: input filter, rules repeated at the end, output validation, and least privilege so secrets never enter the context.">
<defs><marker id="t315e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t315e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="t315e3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="20" y="20" width="136" height="36" rx="4"/><text class="s" x="88" y="43" text-anchor="middle">system rules</text>
<rect class="bxw" x="172" y="20" width="136" height="36" rx="4"/><text class="s" x="240" y="43" text-anchor="middle">user text</text>
<rect class="bxw" x="324" y="20" width="136" height="36" rx="4"/><text class="s" x="392" y="43" text-anchor="middle">retrieved doc</text>
<text class="s ok" x="88" y="70" text-anchor="middle">trusted</text>
<text class="s wa" x="240" y="70" text-anchor="middle">direct injection</text>
<text class="s wa" x="392" y="70" text-anchor="middle">indirect injection</text>
<path class="lw dash" d="M172,84 H396"/>
<text class="s" x="402" y="88">1 filter</text>
<path class="lw" d="M240,76 L216,104" marker-end="url(#t315e3)"/>
<path class="lw" d="M392,76 L300,104" marker-end="url(#t315e3)"/>
<path class="lo" d="M88,76 L112,104" marker-end="url(#t315e2)"/>
<rect class="bx" x="52" y="108" width="376" height="72" rx="4"/>
<text class="s m" x="240" y="126" text-anchor="middle">one context window, one channel</text>
<rect class="bxo" x="64" y="136" width="80" height="26" rx="3"/><text class="s" x="104" y="154" text-anchor="middle">system</text>
<rect class="bxw" x="150" y="136" width="80" height="26" rx="3"/><text class="s" x="190" y="154" text-anchor="middle">user</text>
<rect class="bxw" x="236" y="136" width="80" height="26" rx="3"/><text class="s" x="276" y="154" text-anchor="middle">doc</text>
<rect class="bxa" x="322" y="136" width="94" height="26" rx="3"/><text class="s" x="369" y="154" text-anchor="middle">rules again</text>
<text class="s ac" x="240" y="176" text-anchor="middle">2 sandwich: rules repeated last</text>
<path class="ln" d="M240,180 V206" marker-end="url(#t315e1)"/>
<rect class="bxa" x="180" y="210" width="120" height="30" rx="4"/><text class="s" x="240" y="230" text-anchor="middle">LLM</text>
<path class="ln" d="M240,240 V268" marker-end="url(#t315e1)"/>
<path class="lw dash" d="M150,254 H330"/>
<text class="s" x="336" y="258">3 output check</text>
<rect class="bxo" x="180" y="272" width="120" height="30" rx="4"/><text class="s" x="240" y="292" text-anchor="middle">reply</text>
<text class="s m" x="20" y="322">4 least privilege: secrets never enter the context</text>
</svg>
<figcaption>Trusted rules and untrusted text share one channel, so each defense only lowers the risk; none closes it.</figcaption>
</figure>

## 7. From prompts to programs

Once the prompt is the interface, it gets engineered like software:

- **Acting.** ReAct (Yao et al. 2022: https://arxiv.org/abs/2210.03629) interleaves Thought, Action and Observation. It beat imitation and RL baselines by 34% absolute success on ALFWorld and 10% on WebShop, with one or two in-context examples. Toolformer (Schick et al. 2023: https://arxiv.org/abs/2302.04761) has the model teach itself which APIs to call, when, and with what arguments.
- **Optimizing.** APE (Zhou et al. 2022: https://arxiv.org/abs/2211.01910) has an LLM propose instructions and scores them; on 24 NLP tasks the chosen instruction was better than or comparable to human-written ones on 19. OPRO (Yang et al. 2023: https://arxiv.org/abs/2309.03409) treats the LLM as an optimizer that sees previous prompts and scores; it beat human-designed prompts by up to 8% on GSM8K and 50% on Big-Bench Hard. DSPy (Khattab et al. 2023: https://arxiv.org/abs/2310.03714) turns a pipeline into declarative modules and compiles it against a metric; on GPT-3.5 it beat standard few-shot prompting by over 25%, and on llama2-13b-chat by 65%. TextGrad (Yuksekgonul et al. 2024: https://arxiv.org/abs/2406.07496) backpropagates natural-language feedback through a computation graph, raising GPT-4o zero-shot accuracy on Google-Proof QA from 51% to 55%.
- **Evaluating.** LLM-as-a-judge (Zheng et al. 2023: https://arxiv.org/abs/2306.05685) reaches over 80% agreement with human preferences, about the level of human-human agreement, but the paper documents position, verbosity and self-enhancement biases. Long contexts have their own failure: performance is highest when relevant information is at the beginning or end and degrades in the middle (Liu et al. 2023: https://arxiv.org/abs/2307.03172).

The through-line: the prompt stopped being a sentence and became a program with inputs, tools, typed outputs, tests and an optimizer.

## 8. See also

- This site's LLM part is **09 Large Language Models** (the pointer in the task source says "11 LLMs › prompting and alignment"; the content is the same):
  - **Building With LLMs — Prompting, Structured Output, Context & RAG** › *Prompting lineage* (topic 347), long read `content/book/ch12/03-prompt-engineering.md`.
  - **Post-Training — From Base Model to Aligned Assistant** › *Preference alignment lineage* (topic 336), long read `content/book/ch12/06-alignment-safety.md`.
- This section's own long read: **Text Generation and Translation** (`content/book/ch11/04-text-generation-and-translation.md`), which covers decoding and MT evaluation.
- Agents, tool use: **10 Agents** › Tool Use (topics 368-372).

## Recall

1. What changed between GPT-3's few-shot interface and InstructGPT's?
2. Why can chain of thought help a 540B model and hurt a 420M one?
3. What are the two stages of Constitutional AI, and which one uses RL?
4. Why is a system prompt not a security boundary?

<details><summary>Answers</summary>

1. GPT-3 adapted via text alone, with no gradient updates. InstructGPT added supervised instruction demonstrations and RL from human feedback on preferences, so the model itself is trained to follow the instruction; a 1.3B InstructGPT was preferred over 175B GPT-3.
2. CoT adds serial computation through generated tokens. A large model has the capacity to use those intermediate tokens; a small one does not, and the extra tokens can derail it. Wei et al. report PaLM 540B going 17.9% → 56.9% on GSM8K while LaMDA 420M goes 2.6% → 0.4%.
3. SL-CAI: sample a harmful answer, critique it against a principle, revise it, finetune on the revisions. RL-CAI: AI preference comparisons train a preference model, and RL optimizes against it (RLAIF).
4. Because the model reads system instructions and untrusted data through the same channel, with no hardware-level separation. Prompt injection (direct and indirect) can override instructions; defenses are layered mitigations, and OWASP lists prompt injection as LLM01.

</details>

## Key takeaways

- The interface shift is real: GPT-3 (175B, no gradients), FLAN (137B instruction-tuned, beats zero-shot 175B GPT-3 on 20/25 tasks), InstructGPT (1.3B preferred over 175B).
- The Prompt Report counts 58 LLM prompting techniques; the five text-based families are ICL, thought generation, decomposition, ensembling, self-criticism.
- CoT is the clearest measured win and the clearest measured limit: PaLM 540B GSM8K 17.9 → 56.9, LaMDA 420M 2.6 → 0.4.
- Zero-shot CoT needs five words: MultiArith 17.7 → 78.7, GSM8K 10.4 → 40.7.
- Constitutional AI replaces human harm labels with principles: critique, revise, finetune, then RLAIF against a preference model trained on AI comparisons.
- Intrinsic self-correction without external feedback is unreliable (Huang et al. 2023). Training-time critique is a different thing from inference-time self-correction.
- Prompting is an optimization and security problem, not just a writing problem: prompt order alone can swing accuracy, and prompt injection is OWASP LLM01.

## Sources

Primary papers and documents read for this note:

- Brown et al. 2020, *Language Models are Few-Shot Learners*: https://arxiv.org/abs/2005.14165
- Wei et al. 2021, *Finetuned Language Models Are Zero-Shot Learners*: https://arxiv.org/abs/2109.01652
- Ouyang et al. 2022, *Training language models to follow instructions with human feedback*: https://arxiv.org/abs/2203.02155
- Liu et al. 2021, *Pre-train, Prompt, and Predict*: https://arxiv.org/abs/2107.13586
- Hao et al. 2022, *Language Models are General-Purpose Interfaces*: https://arxiv.org/abs/2206.06336
- Schulhoff et al. 2024, *The Prompt Report*: https://arxiv.org/abs/2406.06608
- Olsson et al. 2022, *In-context Learning and Induction Heads*: https://arxiv.org/abs/2209.11895
- Xie et al. 2021, *An Explanation of In-context Learning as Implicit Bayesian Inference*: https://arxiv.org/abs/2111.02080
- von Oswald et al. 2022, *Transformers learn in-context by gradient descent*: https://arxiv.org/abs/2212.07677
- Wei et al. 2022, *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*: https://arxiv.org/abs/2201.11903
- Kojima et al. 2022, *Large Language Models are Zero-Shot Reasoners*: https://arxiv.org/abs/2205.11916
- Wang et al. 2022, *Self-Consistency Improves Chain of Thought Reasoning*: https://arxiv.org/abs/2203.11171
- Yao et al. 2023, *Tree of Thoughts*: https://arxiv.org/abs/2305.10601
- Li et al. 2024, *Chain of Thought Empowers Transformers to Solve Inherently Serial Problems*: https://arxiv.org/abs/2402.12875
- Turpin et al. 2023, *Language Models Don't Always Say What They Think*: https://arxiv.org/abs/2305.04388
- Wu et al. 2023, *Reasoning or Reciting?*: https://arxiv.org/abs/2307.02477
- Huang et al. 2023, *Large Language Models Cannot Self-Correct Reasoning Yet*: https://arxiv.org/abs/2310.01798
- Schaeffer et al. 2023, *Are Emergent Abilities of Large Language Models a Mirage?*: https://arxiv.org/abs/2304.15004
- Lightman et al. 2023, *Let's Verify Step by Step*: https://arxiv.org/abs/2305.20050
- Bai et al. 2022, *Constitutional AI: Harmlessness from AI Feedback*: https://arxiv.org/abs/2212.08073
- Madaan et al. 2023, *Self-Refine*: https://arxiv.org/abs/2303.17651
- Lee et al. 2023, *RLAIF vs. RLHF*: https://arxiv.org/abs/2309.00267
- Rafailov et al. 2023, *Direct Preference Optimization*: https://arxiv.org/abs/2305.18290
- Perez & Ribeiro 2022, *Ignore Previous Prompt*: https://arxiv.org/abs/2211.09527
- Greshake et al. 2023, *Not what you've signed up for*: https://arxiv.org/abs/2302.12173
- Liu et al. 2023, *Formalizing and Benchmarking Prompt Injection Attacks and Defenses*: https://arxiv.org/abs/2310.12815
- Wallace et al. 2024, *The Instruction Hierarchy*: https://arxiv.org/abs/2404.13208
- Wei et al. 2023, *Jailbroken: How Does LLM Safety Training Fail?*: https://arxiv.org/abs/2307.02483
- Russinovich et al. 2024, *The Crescendo Multi-Turn LLM Jailbreak Attack*: https://arxiv.org/abs/2404.01833
- OWASP Top 10 for LLM Applications 2025: https://genai.owasp.org/llm-top-10/
- Yao et al. 2022, *ReAct*: https://arxiv.org/abs/2210.03629
- Schick et al. 2023, *Toolformer*: https://arxiv.org/abs/2302.04761
- Zhou et al. 2022, *Large Language Models Are Human-Level Prompt Engineers*: https://arxiv.org/abs/2211.01910
- Yang et al. 2023, *Large Language Models as Optimizers*: https://arxiv.org/abs/2309.03409
- Khattab et al. 2023, *DSPy*: https://arxiv.org/abs/2310.03714
- Yuksekgonul et al. 2024, *TextGrad*: https://arxiv.org/abs/2406.07496
- Zheng et al. 2023, *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*: https://arxiv.org/abs/2306.05685
- Liu et al. 2023, *Lost in the Middle*: https://arxiv.org/abs/2307.03172
- Lester et al. 2021, *The Power of Scale for Parameter-Efficient Prompt Tuning*: https://arxiv.org/abs/2104.08691
- Li & Liang 2021, *Prefix-Tuning*: https://arxiv.org/abs/2101.00190
- Liu et al. 2021, *GPT Understands, Too*: https://arxiv.org/abs/2103.10385
- Lu et al. 2021, *Fantastically Ordered Prompts and Where to Find Them*: https://arxiv.org/abs/2104.08786
- Zheng et al. 2023, *Large Language Models Are Not Robust Multiple Choice Selectors*: https://arxiv.org/abs/2309.03882
- Model Context Protocol documentation: https://modelcontextprotocol.io/docs/getting-started/intro
