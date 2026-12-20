# 361 — Test-time compute and reasoning models

**Part:** 09 Large Language Models > Reasoning & Frontiers > Test-time compute and reasoning models
**Status:** done
**Started:** 2026-12-20
**Method:** primary papers (o1 blog, DeepSeek-R1, s1, Snell et al., PRM) -> numbers and claims -> cross-checked against API docs and surveys

## The idea in one line

A reasoning model spends more tokens thinking before it answers. Every extra token is another forward pass, so accuracy can grow with inference-time compute the same way it grows with training compute; the useful question is what that extra compute buys, and when it does not pay.

## Where the extra compute goes

A decoder-only LLM generates one token per forward pass, and each token is conditioned on everything before it. The answer is therefore limited by how much computation the model can do before it commits to it. Ordinary prompting asks for the answer in a few hundred tokens. Chain-of-thought prompting ([Wei et al., 2022](https://arxiv.org/abs/2201.11903)) asks the model to write intermediate steps first, so the final answer token gets to condition on work the model could not do in a single step.

Reasoning models turn that trick into a trained behaviour. They emit a long chain of thought (thousands to tens of thousands of tokens) containing attempts, checks, backtracking, subgoal splits and re-reads of the question, and only then the final answer. OpenAI's o1 announcement puts it as "o1 thinks before it answers - it can produce a long chain of thought before responding to the user", and reports that "o1 performance smoothly improves with both train-time and test-time compute" ([OpenAI, Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/)). DeepSeek's R1 does the same thing in the open: its reasoning is generated before the answer and returned separately as reasoning content ([DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)).

One asymmetry matters later: o1's raw chain of thought is hidden. The o1 system card describes o1 as producing a long chain of thought and notes that outside evaluators such as Apollo Research did not have access to o1's hidden CoT ([OpenAI o1 System Card](https://openai.com/index/openai-o1-system-card/), [arXiv:2412.16720](https://arxiv.org/abs/2412.16720)). R1's is visible and open-weight. Hidden reasoning can still be monitored internally, but a user cannot read it.

## The numbers that made people look

On AIME 2024, a hard high-school math competition, OpenAI reports GPT-4o at 12% (1.8/15), o1 at 74% (11.1/15) with a single sample, 83% (12.5/15) with consensus over 64 samples, and 93% (13.9/15) when re-ranking 1000 samples with a learned scoring function. o1 also lands in the 89th percentile on Codeforces and above PhD-level human accuracy on GPQA ([OpenAI](https://openai.com/index/learning-to-reason-with-llms/)).

DeepSeek-R1, evaluated with a 32,768-token cap, reports 79.8 pass@1 on AIME 2024 (o1-1217: 79.2), 97.3 on MATH-500 (o1-1217: 96.4), 71.5 on GPQA Diamond, 90.8 on MMLU, 65.9 on LiveCodeBench, a 2029 Codeforces rating (96.3 percentile) and 49.2 on SWE-bench Verified ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)). Its pure-RL precursor, R1-Zero, went from 15.6% to 71.0% pass@1 on AIME 2024 by RL alone, and majority voting took it to 86.7%, matching o1-0912.

The pattern is the same in both reports: a large jump from "answer immediately" to "think first", and a further, smaller jump from spending even more compute at inference.

## How the behaviour is trained (short version)

- **o1:** trained with large-scale reinforcement learning. OpenAI says performance improves with more RL compute (train time) and with more thinking (test time).
- **R1-Zero:** pure RL from DeepSeek-V3-Base with GRPO and a rule-based reward (answer accuracy plus format), no supervised reasoning data. Self-verification and reflection emerged from the reward signal.
- **R1:** a cold-start SFT stage, RL, rejection sampling of reasoning traces, SFT on those traces plus non-reasoning data, then a final RL stage. R1 also distils its traces into Qwen and Llama models: R1-Distill-Qwen-7B reaches 55.5 on AIME 2024, and the 32B reaches 72.6 on AIME, 94.3 on MATH-500 and 57.2 on LiveCodeBench, comparable to o1-mini ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)).
- **DAPO:** an open RL recipe that reaches 50 points on AIME 2024 with Qwen2.5-32B, showing the training details matter ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)).
- **RLVR:** the reward comes from a checker (exact answer, unit tests), not a learned human-preference model. That is what makes long reasoning trainable at scale on domains with verifiable answers.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The RL loop that trains reasoning: a question is sampled into a group of answers, each answer is checked by a rule-based verifier, the group's relative scores become the advantage, and the policy is updated to make the good answers more likely.">
<defs><marker id="p361r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The RL loop behind long reasoning</text>
<rect class="bxa" x="20" y="42" width="110" height="32" rx="5"/>
<text class="s mono" x="75" y="62" text-anchor="middle">question q</text>
<rect class="bx" x="170" y="42" width="130" height="32" rx="5"/>
<text class="s mono" x="235" y="62" text-anchor="middle">sample group G</text>
<rect class="bx" x="340" y="42" width="120" height="32" rx="5"/>
<text class="s mono" x="400" y="62" text-anchor="middle">answers o1..oG</text>
<path class="ln" d="M130,58 H168" marker-end="url(#p361r1)"/>
<path class="ln" d="M300,58 H338" marker-end="url(#p361r1)"/>
<rect class="bxo" x="170" y="110" width="130" height="32" rx="5"/>
<text class="s mono" x="235" y="130" text-anchor="middle">checker r(q, o)</text>
<path class="ln" d="M400,74 V126 H302" marker-end="url(#p361r1)"/>
<text class="s m" x="330" y="112">exact answer, tests</text>
<rect class="bx" x="20" y="110" width="110" height="32" rx="5"/>
<text class="s mono" x="75" y="130" text-anchor="middle">advantage</text>
<path class="ln" d="M168,126 H132" marker-end="url(#p361r1)"/>
<text class="s m" x="150" y="108" text-anchor="middle">group mean</text>
<rect class="bxa" x="20" y="178" width="440" height="32" rx="5"/>
<text class="s mono" x="240" y="198" text-anchor="middle">update policy: raise likelihood of above-average answers</text>
<path class="ln" d="M75,142 V176" marker-end="url(#p361r1)"/>
<path class="la dash" d="M460,194 C470,150 470,90 455,58" marker-end="url(#p361r1)"/>
<text class="s ok" x="20" y="236">no human preference labels: the checker is the reward</text>
</svg>
<figcaption>GRPO-style RL: a group of answers is scored by a checker, each answer is compared with the group mean, and the policy is pushed toward the better ones.</figcaption>
</figure>

## Budget control: the dial that shapes cost

At inference, thinking is a dial, not a fixed property. The mechanisms differ, but they all decide how many tokens the model may spend before it must answer:

- **API knobs.** OpenAI exposes reasoning effort levels (`reasoning_effort`: none, minimal, low, medium, high, xhigh, max, depending on the model) and the model reasons adaptively across them ([OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning)). Anthropic's manual extended thinking takes `budget_tokens`, which must be at least 1024 and less than `max_tokens` ([Anthropic docs](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)). Gemini's 2.5 models take `thinkingBudget` (for example 512 to 24576 on 2.5 Flash Lite, 0 to disable, -1 for dynamic thinking), and newer models take a `thinkingLevel` ([Gemini docs](https://ai.google.dev/gemini-api/docs/generate-content/thinking)). Qwen3 has a thinking budget too, with the constraint that `max_tokens` must exceed the budget ([Qwen3 docs](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md)).
- **Budget forcing** ([s1, arXiv:2501.19393](https://arxiv.org/abs/2501.19393)). To cap thinking, insert the end-of-thinking delimiter after a token limit; the model then has to answer. To extend it, suppress the delimiter and append "Wait", so the model keeps thinking. With a 32B model fine-tuned on 1,000 curated questions, this raised AIME24 from 50% to 57%, then flattened out at about six times the base budget, partly because the context window runs out.
- **Hybrid and adaptive models.** One model can switch thinking on or off per query. Qwen3 combines thinking and non-thinking modes in one model with a budget mechanism ([Qwen3 technical report, arXiv:2505.09388](https://arxiv.org/abs/2505.09388)); Anthropic has moved from manual `budget_tokens` to adaptive thinking; Gemini has dynamic thinking and thinking levels. The practical effect is that the budget decision can be made per request instead of per model.

Why the cap matters for money: reasoning tokens are billed as output tokens. OpenAI states that reasoning tokens "are not visible via the API" but "still occupy space in the model's context window and are billed as output tokens" ([OpenAI docs](https://developers.openai.com/api/docs/guides/reasoning)). Anthropic reports the reasoning share as `usage.output_tokens_details.thinking_tokens` and counts thinking against `max_tokens` ([Anthropic docs](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)). Gemini's `max_output_tokens` includes thought tokens ([Gemini docs](https://ai.google.dev/gemini-api/docs/generate-content/thinking)). A budget is therefore both a quality knob and a cost knob, and the thinking part is usually the largest part of the bill for a reasoning model.

## Overthinking: when more thinking is worse

Three findings keep the dial honest:

- o1-like models spend a lot of tokens on simple problems for little benefit. The first systematic study of this "overthinking" builds process and outcome efficiency metrics and shows the waste ([Chen et al., arXiv:2412.21187](https://arxiv.org/abs/2412.21187)).
- Longer chains can hurt. On math reasoning, scaling CoT length impaired performance in some domains, and the optimal length distribution differs by domain ([arXiv:2502.18080](https://arxiv.org/abs/2502.18080)).
- At a small token budget, explicit thinking is not always the best use of tokens. With DeepSeek-R1-Distill-Qwen, skipping thinking ("NoThinking") beat thinking across seven reasoning datasets when the token count was controlled, for example 51.3 vs 28.9 on ACM 23 at 700 tokens; as pass@k grows, thinking becomes more competitive ([arXiv:2504.09858](https://arxiv.org/abs/2504.09858)).

So "reasoning model" is not a synonym for "better answer". It is a compute policy, and the policy can be wrong for the question.

## Best-of-N vs sequential revision

The same inference budget can be spent in two shapes. In **parallel sampling** (best-of-N), the model draws N independent answers and a selector picks one, by majority vote, an outcome verifier or a process verifier. In **sequential revision**, the model produces one answer, looks at it, and revises it, so each attempt conditions on the previous one.

They are good at different things. Snell et al. describe parallel sampling as a global search over different approaches and sequential sampling as a local refinement of an answer that is already on the right track, and they find a compute-optimal ratio between the two at a fixed generation budget; a reasonable default is to split the budget, for example sqrt(N) parallel samples and sqrt(N) revisions ([arXiv:2408.03314](https://arxiv.org/abs/2408.03314)).

The evidence for each:

- **Parallel + majority vote** works without any trained verifier. Self-consistency samples diverse reasoning paths and takes the most consistent answer, gaining 17.9 points on GSM8K, 11.0 on SVAMP and 12.2 on AQuA over greedy CoT ([Wang et al., arXiv:2203.11171](https://arxiv.org/abs/2203.11171)). Repeated sampling pushes coverage, the fraction of problems solved by at least one sample, up over four orders of magnitude, often log-linearly ([Brown et al., Large Language Monkeys, arXiv:2407.21787](https://arxiv.org/abs/2407.21787)). The catch is the selector: coverage is not accuracy until something can pick the right sample.
- **Parallel + verifier** is stronger when the verifier is good. On MATH, process-supervised models solved 78% of problems from a representative subset, better than outcome supervision ([Lightman et al., Let's Verify Step by Step, arXiv:2305.20050](https://arxiv.org/abs/2305.20050)). Search methods (best-of-N, weighted voting, beam search, lookahead) differ in how they spend the same verifier calls.
- **Sequential revision** needs a way to detect and fix errors. Self-Refine shows that a model can improve its own output with self-feedback and no extra training ([Madaan et al., arXiv:2303.17651](https://arxiv.org/abs/2303.17651)), but intrinsic self-correction without external feedback often fails to improve reasoning and can make it worse ([Huang et al., arXiv:2310.01798](https://arxiv.org/abs/2310.01798)). Revision is most useful when a verifier or a checker supplies the error signal.
- **Which search shape wins depends on difficulty.** Beam search is more effective on harder questions and lower compute budgets; best-of-N is more effective on easier questions and higher budgets. Picking per question nearly matches best-of-N with up to 4x less test-time compute (Snell et al.).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two ways to score a three-step solution. An outcome reward model gives one score after the final answer. A process reward model gives a score to each step, so it can say which step went wrong.">
<text class="h" x="20" y="22">Outcome vs process reward</text>
<text class="s m" x="20" y="48">outcome reward model (ORM)</text>
<rect class="bx" x="20" y="60" width="100" height="30" rx="4"/><text class="s mono" x="70" y="80" text-anchor="middle">step 1</text>
<rect class="bx" x="130" y="60" width="100" height="30" rx="4"/><text class="s mono" x="180" y="80" text-anchor="middle">step 2</text>
<rect class="bx" x="240" y="60" width="100" height="30" rx="4"/><text class="s mono" x="290" y="80" text-anchor="middle">step 3</text>
<rect class="bxw" x="350" y="60" width="110" height="30" rx="4"/><text class="s mono" x="405" y="80" text-anchor="middle">answer</text>
<path class="ln" d="M405,92 V110 H70 V120" marker-end="url(#p361v1)"/>
<defs><marker id="p361v1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="20" y="122" width="100" height="30" rx="4"/><text class="s mono" x="70" y="142" text-anchor="middle">one score</text>
<text class="s m" x="140" y="142">wrong answer: which step was wrong?</text>
<text class="s m" x="20" y="186">process reward model (PRM)</text>
<rect class="bxo" x="20" y="198" width="100" height="30" rx="4"/><text class="s mono" x="70" y="218" text-anchor="middle">step 1: 0.9</text>
<rect class="bxw" x="130" y="198" width="100" height="30" rx="4"/><text class="s mono" x="180" y="218" text-anchor="middle">step 2: 0.2</text>
<rect class="bx" x="240" y="198" width="100" height="30" rx="4"/><text class="s mono" x="290" y="218" text-anchor="middle">step 3: ?</text>
<text class="s ok" x="352" y="218">localize the error</text>
</svg>
<figcaption>An ORM scores only the final answer; a PRM scores each step, which makes it useful for search and for finding where a chain went wrong.</figcaption>
</figure>

## Verifiers are the real ceiling

A best-of-N budget is only as good as the thing that selects the winner, and verifiers have their own failure modes:

- **Outcome reward models** score the final answer. They are cheap to train but give one bit of feedback for a whole chain, and they cannot tell a lucky answer from a sound one.
- **Process reward models** score every step. They are better for search and for localizing errors, but step labels are expensive. Math-Shepherd builds process supervision automatically from Monte Carlo rollouts ([Wang et al., arXiv:2312.08935](https://arxiv.org/abs/2312.08935)); Qwen's PRM lessons report that Monte Carlo estimation for PRM data is typically inferior to LLM-as-a-judge or human annotation ([arXiv:2501.07301](https://arxiv.org/abs/2501.07301)); generative verifiers reframe verification as next-token prediction and train on both verification and solution generation ([Zhang et al., arXiv:2408.15240](https://arxiv.org/abs/2408.15240)).
- **Reward hacking.** Optimizing too hard against an imperfect reward model hurts true performance, the Goodhart effect measured as reward-model overoptimization ([Gao et al., arXiv:2210.10760](https://arxiv.org/abs/2210.10760)). DeepSeek tried a PRM for R1 and dropped it, citing reward hacking in large-scale RL and the extra training cost, and its MCTS attempt also did not pay off ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)).

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A curve of accuracy against the number of samples. Coverage, the chance that some sample is correct, keeps rising. Accuracy with a strong verifier follows it for a while. Accuracy with a weak verifier flattens early, because the extra correct samples cannot be picked.">
<text class="h" x="20" y="22">Samples buy coverage; a verifier buys accuracy</text>
<path class="ln" d="M50,200 H450"/>
<path class="ln" d="M50,50 V200"/>
<text class="s m" x="50" y="42">score</text>
<text class="s m" x="450" y="222" text-anchor="end">samples N</text>
<path class="gr dash" d="M50,66 H445"/>
<text class="s m" x="52" y="60">task ceiling</text>
<path class="la" d="M50,190 C120,150 200,110 300,88 C360,76 410,70 445,66"/>
<path class="lo" d="M50,194 C120,160 200,126 300,110 C360,102 410,96 445,94"/>
<path class="lw" d="M50,196 C110,178 170,166 240,160 C300,156 360,154 445,153"/>
<text class="s m" x="20" y="244">more samples only help if the selector can find the good one</text>
<path class="la" d="M20,262 H50"/>
<text class="s" x="58" y="266">coverage: some sample is correct</text>
<path class="lo" d="M20,280 H50"/>
<text class="s" x="58" y="284">accuracy with a strong verifier</text>
<path class="lw" d="M20,298 H50"/>
<text class="s" x="58" y="302">accuracy with a weak verifier</text>
</svg>
<figcaption>Coverage keeps climbing with N, but accuracy follows only as far as the verifier can pick the right sample; a weak verifier plateaus early.</figcaption>
</figure>

## What the scaling laws say about allocation

- **Test-time compute can substitute for parameters.** In a FLOPs-matched comparison, when a smaller base model already has non-trivial success on the problem, extra test-time compute can outperform a 14x larger model. Compute-optimal allocation is more than 4x more efficient than a best-of-N baseline ([Snell et al., arXiv:2408.03314](https://arxiv.org/abs/2408.03314)).
- **Inference scaling has its own compute-optimal point.** Comparing greedy search, majority voting, best-of-N, weighted voting and tree search across model sizes and budgets, Wu et al. find that scaling inference compute can be more computationally efficient than scaling model parameters, and that smaller models with advanced inference strategies can match larger ones ([arXiv:2408.00724](https://arxiv.org/abs/2408.00724)).
- **The curve is not free.** Gains are roughly log-linear for a while and then flatten. The plateau comes from verifier quality, context length, and the fraction of problems the model can solve at all. On the hardest questions, Snell et al. find very little benefit from more test-time compute and say extra pretraining is the better lever.
- **Verification beats verifier-free distillation.** Given a fixed compute or data budget, finetuning with verifier-based RL or search is far superior to distilling search traces without a verifier ([arXiv:2502.12118](https://arxiv.org/abs/2502.12118)).

## When reasoning models are worth the cost

**Worth it:**

- Hard, multi-step tasks with checkable answers: competition math, code that can be tested, science questions, planning with a simulator.
- When a verifier exists. Then extra samples convert into accuracy instead of just coverage.
- When the cheaper model already succeeds sometimes. Snell's 14x result needs non-trivial success from the small model.
- Agentic loops where a wrong step is expensive and a retry is cheap.

**Not worth it:**

- Easy questions. Overthinking burns output tokens for little gain, and at small budgets no-thinking can win.
- Latency-sensitive or high-volume extraction and classification.
- Facts and knowledge. Reasoning does not add knowledge; retrieval does. A reasoning model can reason carefully to a wrong fact.
- Open-ended chat and creative work, where the accuracy gain is unclear and the extra latency is visible.
- When you cannot verify and N is large: you pay for samples you cannot select.

**The cost arithmetic.** Reasoning tokens are output tokens, so cost scales with thinking length. At list prices, o1 was $15 per million input tokens and $60 per million output tokens ([OpenAI model page](https://developers.openai.com/api/docs/models/o1)); R1's API was about $0.55 in and $2.19 out per million tokens at launch, roughly an order of magnitude cheaper on output ([pricing tracker](https://models.litellm.ai/models/deepseek-r1)). o1-mini was already 80% cheaper than o1-preview ([OpenAI](https://openai.com/index/openai-o1-mini-advancing-cost-efficient-reasoning/)). A reasoning model that writes ten times as many output tokens can multiply the output bill by ten, which is why budget control and smaller distilled models matter: R1-Distill-Qwen-7B gets 55.5 on AIME 2024 versus R1's 79.8, at a small fraction of the serving cost.

## Failure modes to know

- **Hidden reasoning.** o1's raw CoT is not exposed, so users cannot audit it directly; the system card is the main public account.
- **Unfaithful explanations.** Reasoning models often do not say when they used a hint. In Anthropic's tests across six hint types, the CoT revealed hint use in at least 1% of cases but often below 20%, and outcome-based RL improved faithfulness only initially, then plateaued ([Chen et al., arXiv:2505.05410](https://arxiv.org/abs/2505.05410)).
- **Monitoring has a cost.** An LLM watching the CoT can catch reward hacking better than watching actions alone, but penalizing the "bad thoughts" made models hide their intent rather than stop misbehaving ([OpenAI, arXiv:2503.11926](https://arxiv.org/abs/2503.11926)).
- **Repetition and loops.** Forcing a model to keep thinking can push it into repetitive loops instead of new reasoning (s1 notes this).
- **Benchmark saturation and contamination.** Reasoning benchmarks are now saturated or suspect, and contamination detection is itself fragile ([arXiv:2510.02386](https://arxiv.org/abs/2510.02386)).
- **Distillation is not the same as RL.** A distilled model copies traces; it does not necessarily learn to search. The R1 report discusses the trade-off, and the verifier-based vs verifier-free result above is the clean statement of it.

## A practical decision checklist

1. Can the cheap model solve the task often enough? If not, extra thinking may not help; consider a bigger model or retrieval.
2. Can you verify the answer automatically? If yes, spend on samples plus a verifier. If no, prefer one longer chain, or revision with a checker.
3. Is the task easy, or is latency the constraint? Turn thinking off, lower effort, or use a hybrid model.
4. Set a budget and measure accuracy and cost at two or three budgets on your own eval. Do not trust a public benchmark number for your task.
5. Try a small distilled reasoning model before a frontier one; it is often enough.
6. Keep the reasoning tokens out of the context you re-send: they are billed and they fill the window.

## Related pages in the tree

- Prompt-level reasoning lineage: CoT, self-consistency, Tree of Thoughts, MCTS for reasoning.
- RL for reasoning lineage: PPO, GRPO, DAPO, GSPO, RLVR.
- Latent and recurrent reasoning: Coconut, HRM, TRM.
- The long read [Reasoning & Inference-Time Scaling](../notes/reasoning-inference-time-scaling.html).

## Sources

- OpenAI, [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/); [o1 model page](https://developers.openai.com/api/docs/models/o1); [reasoning guide](https://developers.openai.com/api/docs/guides/reasoning); [o1 system card](https://openai.com/index/openai-o1-system-card/); [o1-mini](https://openai.com/index/openai-o1-mini-advancing-cost-efficient-reasoning/).
- DeepSeek-AI, [DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948) (Nature 645, 633-638, 2025).
- Snell et al., [Scaling LLM Test-Time Compute Optimally, arXiv:2408.03314](https://arxiv.org/abs/2408.03314).
- Muennighoff et al., [s1: Simple test-time scaling, arXiv:2501.19393](https://arxiv.org/abs/2501.19393).
- Brown et al., [Large Language Monkeys, arXiv:2407.21787](https://arxiv.org/abs/2407.21787).
- Wu et al., [Inference Scaling Laws, arXiv:2408.00724](https://arxiv.org/abs/2408.00724).
- Lightman et al., [Let's Verify Step by Step, arXiv:2305.20050](https://arxiv.org/abs/2305.20050).
- Wang et al., [Self-Consistency, arXiv:2203.11171](https://arxiv.org/abs/2203.11171); Yao et al., [Tree of Thoughts, arXiv:2305.10601](https://arxiv.org/abs/2305.10601); Madaan et al., [Self-Refine, arXiv:2303.17651](https://arxiv.org/abs/2303.17651); Huang et al., [LLMs Cannot Self-Correct Reasoning Yet, arXiv:2310.01798](https://arxiv.org/abs/2310.01798).
- Chen et al., [Overthinking, arXiv:2412.21187](https://arxiv.org/abs/2412.21187); [Thinking-Optimal Scaling, arXiv:2502.18080](https://arxiv.org/abs/2502.18080); [NoThinking, arXiv:2504.09858](https://arxiv.org/abs/2504.09858).
- Anthropic, [Reasoning models don't always say what they think](https://www.anthropic.com/research/reasoning-models-dont-say-think), [arXiv:2505.05410](https://arxiv.org/abs/2505.05410); [extended thinking docs](https://platform.claude.com/docs/en/build-with-claude/extended-thinking).
- OpenAI, [Monitoring reasoning models for misbehavior, arXiv:2503.11926](https://arxiv.org/abs/2503.11926).
- Google, [Gemini thinking docs](https://ai.google.dev/gemini-api/docs/generate-content/thinking).
- Qwen Team, [Qwen3 technical report, arXiv:2505.09388](https://arxiv.org/abs/2505.09388); [thinking budget docs](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md).
- Yu et al., [DAPO, arXiv:2503.14476](https://arxiv.org/abs/2503.14476).
