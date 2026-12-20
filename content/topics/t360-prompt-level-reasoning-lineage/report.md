# 360 — Prompt-level reasoning lineage

**Part:** 09 Large Language Models

**Section:** Reasoning & Frontiers

**Status:** done

**Started:** 2026-12-20

**Method:** Primary papers first (arXiv abstracts and full texts), then synthesis. Every number is attributed to the paper that reports it.

## What we are looking at

A language model's weights do not change between a wrong answer and a right one. What changes is what the model writes and how many chances it gets. This report follows the methods that exploit that: chain-of-thought prompting, self-consistency, best-of-N with a verifier, Tree of Thoughts, and Monte Carlo Tree Search over thoughts. The common move is to turn reasoning into computation outside the weights: tokens become steps, steps become branches, branches become a search problem.

The lineage is conceptual, not strictly chronological. Verifier-reranked best-of-N (Cobbe et al., 2021) predates chain-of-thought prompting (Wei et al., 2022), but once a chain is the unit of generation, the older selection trick becomes a rung on the same ladder.

Two quantities grow along the ladder: the number of forward passes spent per problem, and the amount of structure imposed on those passes (independent samples, then a tree, then a value-guided tree). The last section argues that the limit of all of it is the same: an autoregressive decoder commits to each token and cannot revise it.

---

## Deep reads

### Source 1: Wei et al. (2022) — Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
**URL:** https://arxiv.org/abs/2201.11903 (NeurIPS 2022)

- A chain of thought is "a series of intermediate reasoning steps" shown in the prompt as exemplars. [checked]
- Eight CoT exemplars with a 540B-parameter model reached state of the art on GSM8K, "surpassing even finetuned GPT-3 with a verifier". [checked]
- The gains are described as emerging in "sufficiently large language models": the same prompt that helps at 540B can hurt small models. [checked]
- Why it matters here: the first rung. No new weights, no new architecture; the model's own generated tokens become working memory.

### Source 2: Kojima et al. (2022) — Large Language Models are Zero-Shot Reasoners
**URL:** https://arxiv.org/abs/2205.11916 (NeurIPS 2022)

- "Let's think step by step" alone, with no exemplars, elicits multi-step reasoning. [checked]
- Two-stage prompting: first extract a reasoning chain, then extract the answer from it. [checked]
- text-davinci-002: MultiArith 17.7% → 78.7%; GSM8K 10.4% → 40.7%. [checked]
- Why it matters: the scratchpad is a property of the prompt, not of a carefully engineered few-shot set. The instruction alone moves accuracy.

### Source 3: Wang et al. (2022) — Self-Consistency Improves Chain of Thought Reasoning in Language Models
**URL:** https://arxiv.org/abs/2203.11171 (ICLR 2023)

- Replaces greedy decoding: sample "a diverse set of reasoning paths", then "select the most consistent answer by marginalizing out the sampled reasoning paths". [checked]
- Intuition: a complex problem "typically admits multiple different ways of thinking leading to its unique correct answer". [checked]
- Gains over CoT: GSM8K +17.9, SVAMP +11.0, AQuA +12.2, StrategyQA +6.4, ARC-challenge +3.9 (percentage points). [checked]
- Why it matters: the first rung that treats a chain as a sample rather than a commitment. The decoder now has a distribution over answers, not only over tokens.

### Source 4: Cobbe et al. (2021) — Training Verifiers to Solve Math Word Problems
**URL:** https://arxiv.org/abs/2110.14168

- Introduces GSM8K: 8.5K grade-school math word problems. [checked]
- Trains verifiers "to judge the correctness of model completions"; at test time, "generate many candidate solutions and select the one ranked highest by the verifier". [checked]
- Verification "scales more effectively with increased data than a finetuning baseline". [checked]
- Why it matters: best-of-N in its clean form. Self-consistency is the special case where the verifier is a vote.

### Source 5: Brown et al. (2024) — Large Language Monkeys: Scaling Inference Compute with Repeated Sampling
**URL:** https://arxiv.org/abs/2407.21787

- Coverage (the fraction of problems solved by any sample) "scales with the number of samples over four orders of magnitude". [checked]
- The curve is often log-linear and fits an exponentiated power law, which suggests inference-time scaling laws. [checked]
- SWE-bench Lite, DeepSeek-Coder-V2-Instruct: 15.9% with one sample → 56% with 250 samples, above the 43% single-sample state of the art. [checked]
- Without automatic verifiers, "majority voting and reward models plateau beyond several hundred samples". [checked]
- Why it matters: it separates the two halves of best-of-N. Sampling scales coverage; selection is the bottleneck.

### Source 6: Yao et al. (2023) — Tree of Thoughts: Deliberate Problem Solving with Large Language Models
**URL:** https://arxiv.org/abs/2305.10601 (NeurIPS 2023)

- Argues that left-to-right, token-level inference "can fall short in tasks that require exploration, strategic lookahead, or where initial decisions play a pivotal role". [checked]
- ToT "generalizes over chain of thought" by exploring "coherent units of text (thoughts)" instead of tokens. [checked]
- The model self-evaluates choices and can "look ahead or backtrack when necessary". [checked]
- Game of 24: GPT-4 with CoT solved 4%; ToT solved 74%. [checked]
- Why it matters: the unit of generation changes from token to thought, and the decoder becomes a search procedure.

### Source 7: Hao et al. (2023) — Reasoning with Language Model is Planning with World Model (RAP)
**URL:** https://arxiv.org/abs/2305.14992 (EMNLP 2023)

- LLMs lack an internal world model of the state (intermediate variable values, environment status), so they cannot plan deliberately. [checked]
- RAP uses the LLM as both world model and reasoning agent, with MCTS for exploration. [checked]
- RAP on a 33B LLaMA "surpasses CoT on GPT-4 with 33% relative improvement in a plan generation setting". [checked]
- Why it matters: the first rung where the tree is built adaptively instead of by a fixed branching rule.

### Source 8: Zhou et al. (2023) — Language Agent Tree Search (LATS)
**URL:** https://arxiv.org/abs/2310.04406

- Integrates MCTS with "LM-powered value functions and self-reflections" plus environment feedback. [checked]
- HumanEval pass@1 92.7% with GPT-4; WebShop average 75.9 with GPT-3.5. [checked]
- Why it matters: adds the two pieces MCTS needs in language, a value estimate and a way to learn from a failed branch (reflection).

### Source 9: Lightman et al. (2023) — Let's Verify Step by Step
**URL:** https://arxiv.org/abs/2305.20050

- Compares outcome supervision (feedback on the final result) with process supervision (feedback on each step). [checked]
- Process supervision "significantly outperforms outcome supervision" on MATH; the process-supervised model solves 78% of a representative test subset. [checked]
- Releases PRM800K: 800,000 step-level human labels. [checked]
- Active learning improves process supervision further. [checked]
- Why it matters: the scorer inside best-of-N or MCTS can be dense (per step) instead of sparse (per answer).

### Source 10: Snell et al. (2024) — Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters
**URL:** https://arxiv.org/abs/2408.03314

- Studies two mechanisms: search against a dense process-based verifier, and adaptively updating the model's distribution per prompt. [checked]
- The best method depends on prompt difficulty; a compute-optimal allocation is "more than 4x" more efficient than best-of-N. [checked]
- In a FLOPs-matched comparison, test-time compute can beat "a 14x larger model" on problems where the smaller model has non-trivial success rates. [checked]
- Why it matters: it turns the ladder into a budget-allocation problem. The rung you pick should depend on the question.

### Source 11: Merrill and Sabharwal (2024) — The Expressive Power of Transformers with Chain of Thought
**URL:** https://arxiv.org/abs/2310.07923 (ICLR 2024)

- Standard transformers that answer immediately cannot solve some simple problems (graph connectivity, simulating finite-state machines). [checked]
- With a logarithmic number of decoding steps the gain is slight; linear steps (with projected pre-norm) reach all regular languages; polynomial steps with generalized pre-norm recognize exactly P. [checked]
- Why it matters: the formal statement that CoT tokens are computation, not just explanation. The length of the chain changes the complexity class.

### Source 12: Wu et al. (2024) — Reasoning or Reciting? Counterfactual Tasks
**URL:** https://arxiv.org/abs/2307.02477 (NAACL 2024)

- 11 tasks, each with counterfactual variants that break the default assumptions.
- Performance "substantially and consistently degrades" on the counterfactual variants. [checked]
- Why it matters: a longer chain can still be recitation. More tokens do not guarantee more reasoning.

---

## The ladder in one table

| Rung | Unit | Branching | Selection | Calls per problem |
|---|---|---|---|---|
| Direct | token | 1 | none | 1 |
| CoT | token | 1 | none (greedy or sampled) | T tokens |
| Self-consistency | chain | N independent | majority vote | N chains |
| Best-of-N | chain | N independent | reward model | N chains + N scores |
| Tree of Thoughts | thought | b per node | BFS, DFS or beam | nodes expanded + scored |
| MCTS | thought | adaptive | UCT or PUCT + backup | budget nodes |

The rungs are cumulative in spirit: MCTS still uses CoT inside each node, and a PRM is a drop-in scorer for both best-of-N and MCTS.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A ladder of six rungs. Bars grow from direct answer to MCTS, each labelled with its cost unit: 1 pass, T tokens, N chains, N plus judge, b to the d nodes, budget. A wall on the right is labelled the autoregressive bottleneck.">
<text class="s m" x="20" y="22">rung</text>
<text class="s m" x="140" y="22">compute per problem (illustrative)</text>
<rect class="bxa" x="140" y="32" width="40" height="20" rx="3"/>
<text class="s" x="20" y="47">direct</text>
<text class="s m" x="188" y="47">1 pass</text>
<rect class="bxa" x="140" y="74" width="72" height="20" rx="3"/>
<text class="s" x="20" y="89">CoT</text>
<text class="s m" x="220" y="89">T tokens</text>
<rect class="bxa" x="140" y="116" width="104" height="20" rx="3"/>
<text class="s" x="20" y="131">self-consistency</text>
<text class="s m" x="252" y="131">N chains</text>
<rect class="bxa" x="140" y="158" width="136" height="20" rx="3"/>
<text class="s" x="20" y="173">best-of-N</text>
<text class="s m" x="284" y="173">N + judge</text>
<rect class="bxa" x="140" y="200" width="168" height="20" rx="3"/>
<text class="s" x="20" y="215">Tree of Thoughts</text>
<text class="s m" x="316" y="215">b^d nodes</text>
<rect class="bxa" x="140" y="242" width="200" height="20" rx="3"/>
<text class="s" x="20" y="257">MCTS</text>
<text class="s m" x="348" y="257">budget</text>
<path class="lw dash" d="M430,16 V280"/>
<text class="s m" x="446" y="158" text-anchor="middle" transform="rotate(-90 446 158)">the autoregressive bottleneck</text>
<text class="s m" x="140" y="300">more inference compute</text>
</svg>
<figcaption>Each rung spends more inference compute and adds structure; vote is self-consistency. None changes the weights or lets the decoder revise a committed token.</figcaption>
</figure>

## 1. Chain of thought: the scratchpad

A decoder produces one token at a time. Each token is a full pass through L layers, and its hidden state is appended to the KV cache so later passes can attend to it. A chain of T tokens therefore adds T passes and T pieces of state that later tokens read. "Show your work" is not cosmetic: it is the only way a fixed-depth transformer gets to do more serial computation.

A step like `45 - 12 = 33` is easy for one pass. Holding 33 while doing the next operation is also easy if 33 is written down. The scratchpad externalizes state that the residual stream would otherwise have to carry. Merrill and Sabharwal make this precise: the number of intermediate decoding steps changes what class of problems the model can solve, from a slight gain at log steps to all regular languages at linear steps and exactly P at polynomial steps. The chain length is a computational resource, not a formatting choice.

Zero-shot CoT (Kojima et al.) shows the minimum viable version: the instruction alone lifts GSM8K from 10.4% to 40.7% on text-davinci-002, and MultiArith from 17.7% to 78.7%. Few-shot CoT with worked exemplars does better because it fixes the format and the depth of the reasoning.

The failure mode is structural. A chain is one path, and every later step conditions on every earlier one. If a step is wrong, the rest of the chain is built on it. With per-step reliability q and T steps, a clean chain is roughly q^T: at q = 0.95 and T = 8 that is about 66%, and longer chains can be *worse* if the model does not notice and repair errors. That is the opening for sampling.

## 2. Self-consistency: the wisdom of noisy crowds

Sample N chains at temperature above zero and keep a vote over final answers:

```
answer = argmax_a  count of sampled chains whose final answer is a
```

The justification is that errors are partly random. One chain slips on a subtraction, another picks the wrong formula, a third misreads a number, but the correct chains converge on the same answer. Voting is a marginalization over reasoning paths.

The math is a binomial when each sample is independently correct with probability p. A strict majority is correct with probability

```
P = sum over k > N/2 of C(N, k) p^k (1-p)^(N-k)
```

At p = 0.6: 68% at N = 5, 63% at N = 10, 75% at N = 20, 87% at N = 40. The dip at N = 10 is the 5-5 tie, which a strict majority throws away. If ties are broken toward the correct answer, or if wrong answers split across several values so that a plurality is enough, the numbers are higher: P(at least half correct) at N = 10 is 83%, and a simulation with three distinct wrong answers gives about 96% for a plurality at N = 10. The commonly quoted "83%" is the at-least-half version, not a strict majority.

Three assumptions hide in the formula. First, p must beat chance. Second, errors must not be perfectly correlated. Third, answers must be comparable, so voting works for numbers and multiple-choice but not for free-form prose. The second assumption is the killer: a model that systematically misreads the question produces the same wrong answer every time, and more samples do not help. Self-consistency fixes noise, not misunderstanding.

The cost is N full chains. Latency and tokens scale linearly, and the returns flatten fast: most of the gain comes from 1 to 5 samples.

## 3. Best-of-N: replace the vote with a scorer

Self-consistency needs an equivalence class of answers. Best-of-N needs only a score:

```
y* = argmax over sampled y_i of R(x, y_i)
```

Self-consistency is best-of-N with R = vote count. A trained verifier is best-of-N with a learned R. A process reward model is best-of-N with R = aggregate of step scores. The sampling half is identical; only the selector changes.

Two curves matter. *Coverage*, the chance that at least one of N samples is correct, is 1 - (1-p)^N. At p = 0.3 that is 30% for N = 1, 97% for N = 10 and effectively 100% by N = 100. Coverage saturates. *Precision*, the chance that the scorer picks a correct sample, does not saturate unless the scorer improves. Brown et al. show both: coverage keeps rising log-linearly over four orders of magnitude, while majority voting and reward models plateau beyond a few hundred samples. More samples without a better selector buy nothing.

Cobbe et al. show the other half: verifier performance scales better with data than fine-tuning does. Lightman et al. show that a step-level verifier beats an answer-level one on MATH. Snell et al. turn it into a budget question: the best use of extra compute depends on the prompt's difficulty, and a compute-optimal allocation is more than 4× as efficient as uniform best-of-N.

The hazard is reward hacking. Selecting the argmax over N samples is an optimization against R, so it finds R's mistakes: length bias, confident but wrong steps, answers that match the checker without valid reasoning. A weak reward model plus a large N can be worse than a small N.

## 4. Tree of Thoughts: when reasoning branches

A chain has no way to undo a bad first move. ToT makes the unit of generation a *thought*, a coherent chunk such as a line of a solution, and makes the decoder a search over thoughts. Three choices define the method:

- **Expansion:** from a state, sample k candidate next thoughts.
- **Evaluation:** score each state, either with the same model (a prompt such as "is this partial solution sure, likely or impossible to finish?") or with a trained value model.
- **Search:** BFS, DFS or beam search over the resulting tree.

The Game of 24 numbers are the canonical evidence: 4% for GPT-4 with CoT versus 74% with ToT. The difference is not a better model; it is the ability to try `7 - 3` after `8 × 3` fails, and to abandon a branch that leaves numbers unused.

The cost is the price of the tree. With branching factor b and depth d there are b^d leaves. A beam of width w keeps w·b children per level, so b = 3, d = 5, w = 5 is about 75 generations plus 75 evaluations, versus one generation for a direct answer. ToT is worth it only when a wrong early decision is fatal and a state is cheap to score.

## 5. MCTS for reasoning: search meets language

Beam search commits to a fixed width and a myopic score. Monte Carlo Tree Search instead grows the tree asymmetrically: it spends more rollouts on branches that look promising and still tries neglected ones. The selection rule is UCT,

```
UCT(s, a) = Q(s, a) + c * sqrt( ln N(s) / N(s, a) )
```

where Q is the mean reward of action a from state s, N counts visits, and c controls exploration. AlphaZero-style language search swaps the uniform exploration term for a policy prior:

```
PUCT(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
```

The loop has four phases: select a leaf by the rule above, expand it with one or more new thoughts, evaluate the new state (rollout to an answer, or a value model), and back up the reward to every ancestor.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="One MCTS iteration on a small tree. A selected path runs from the root to a leaf, a new child is expanded and scored 0.7, and a dashed arrow carries the score back to the root. A legend numbers select, expand, evaluate and backup.">
<defs><marker id="r360d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,160 L130,110"/>
<path class="ln" d="M130,110 L200,80"/>
<path class="ln" d="M130,110 L200,140"/>
<path class="la" d="M60,160 L130,210"/>
<path class="la" d="M130,210 L200,240"/>
<path class="ln" d="M130,210 L200,180"/>
<circle class="bx" cx="60" cy="160" r="9"/>
<circle class="bx" cx="130" cy="110" r="9"/>
<circle class="bx" cx="130" cy="210" r="9"/>
<circle class="bx" cx="200" cy="80" r="9"/>
<circle class="bx" cx="200" cy="140" r="9"/>
<circle class="bx" cx="200" cy="180" r="9"/>
<circle class="fa" cx="200" cy="240" r="9"/>
<path class="lo dash" d="M209,240 H261"/>
<circle class="bxo" cx="270" cy="240" r="9"/>
<text class="s ok" x="296" y="228" text-anchor="middle">0.7</text>
<path class="lo dash" d="M265,252 C 210,296 100,292 54,172" marker-end="url(#r360d2a)"/>
<circle class="bxa" cx="95" cy="190" r="11"/>
<text class="s" x="95" y="194" text-anchor="middle">1</text>
<circle class="bxa" cx="235" cy="226" r="11"/>
<text class="s" x="235" y="230" text-anchor="middle">2</text>
<circle class="bxa" cx="270" cy="270" r="11"/>
<text class="s" x="270" y="274" text-anchor="middle">3</text>
<circle class="bxa" cx="150" cy="281" r="11"/>
<text class="s" x="150" y="285" text-anchor="middle">4</text>
<text class="s m" x="310" y="92">1  select: PUCT</text>
<text class="s m" x="310" y="132">2  expand: k</text>
<text class="s m" x="310" y="172">3  evaluate</text>
<text class="s m" x="310" y="212">4  backup</text>
<text class="s m" x="310" y="252">Q = W / N</text>
</svg>
<figcaption>Selection walks down by PUCT, expansion adds a child, evaluation scores it, and backup carries the score up the selected path.</figcaption>
</figure>

RAP is the clean formulation: the LLM is both the reasoning agent and the world model that predicts the next state, and MCTS plans over those predicted states. It beats CoT on GPT-4 in plan generation with a 33B LLaMA, a 33% relative improvement. LATS adds a learned value function and self-reflection, reaching 92.7% pass@1 on HumanEval with GPT-4 and 75.9 average on WebShop with GPT-3.5.

MCTS fits reasoning because reasoning is a sequential decision process with delayed reward: the quality of a first step is only known at the end. It is also anytime, so a token budget can stop it and still return the best path found so far. The costs are real: each node is an LLM call, each rollout is a full chain, and the "world model" is the same policy that is being searched, so it can hallucinate a state transition and lead the search astray.

## 6. Search implementation

A minimal node needs a state (the text so far), a parent, children, a prior, a visit count and a running value:

```python
class Node:
    def __init__(self, state, parent=None, prior=1.0):
        self.state, self.parent, self.prior = state, parent, prior
        self.children, self.N, self.W = [], 0, 0.0
    @property
    def Q(self): return self.W / self.N if self.N else 0.0
    def select(self, c=1.4):
        while self.children:
            self = max(self.children,
                      key=lambda n: n.Q + c * n.prior * self.N**0.5 / (1 + n.N))
        return self
    def backup(self, r):
        while self:
            self.N += 1; self.W += r; self = self.parent
```

The outer loop is short:

```python
for _ in range(budget):
    leaf = root.select()
    for child in expand(leaf, k=3):   # 3 LLM calls, one per thought
        child.backup(value(child))   # score: verifier, rollout or self-eval
```

Engineering decisions that matter more than the algorithm:

- **Budget in tokens, not nodes.** One node can be 50 tokens or 5,000; a node budget hides a 100× cost difference.
- **Batch expansions.** Sample several leaves in one forward pass; search is latency-bound, not FLOP-bound.
- **Reuse the prefix cache.** A child shares its parent's KV prefix. If the engine cannot fork a cache, backtracking means re-prefilling the whole prefix.
- **Canonicalize states.** The same partial solution arrives by different orders; a transposition table saves calls.
- **Verify before you trust.** The value model is a proxy, and search optimizes proxies hard.

A cost example: b = 3, depth 5, beam 5. The full tree has 3^5 = 243 leaves. Beam search expands 5 × 3 = 15 children per level, scores all 15, keeps 5, for 5 levels: about 75 generations and 75 scores. An MCTS budget of 100 nodes is 100 generations plus 100 evaluations, but it can put 40 of them on one promising branch.

## 7. Thought scoring

A "thought" can be a sentence, a line of code, or a single math step. Finer granularity gives better credit assignment and more LLM calls; coarser granularity is cheaper and blinder.

The available signals, roughly in order of cost:

- **Self-evaluation:** the same model judges a state, for example "sure / likely / impossible" in ToT's Game of 24. Cheap, noisy, and biased toward fluent states.
- **Outcome reward model:** score the final answer. Cheap at inference, but it cannot tell a lucky right answer from a sound one.
- **Process reward model:** score each step. Dense credit, but needs step-level labels (PRM800K: 800k human labels) or Monte Carlo estimates.
- **Rollouts:** from a state, finish the solution several times and average the outcomes. Unbiased-ish, very expensive.
- **Votes or external checks:** majority answer, unit tests, a calculator. Strong when available.

Aggregation is its own choice: the last step's score, the minimum over steps (pessimistic), the product (a sum of log-probabilities), or the mean. Product and min punish any single bad step; last-step ignores early errors; mean dilutes one fatal step.

The deep problem is distribution shift. A PRM is trained on states sampled from the policy, but search visits states chosen *because* the PRM likes them. The scorer is optimized against, so its errors are exactly the ones search finds. Lightman's 78% on MATH is a best-of-N result with a good PRM; with a bad one, more search makes things worse. Calibration, ensembling and cross-checking with an outcome signal are the practical defenses.

## 8. The autoregressive bottleneck

The decoder factorizes the answer as p(y) = the product over t of p(y_t | y under t). Once y_t is sampled, it is part of the prefix. Nothing in the decoding loop edits it.

That single fact explains the whole ladder. Backtracking is not an operation the decoder has; it is an operation the *wrapper* performs by keeping an older prefix and starting a new branch from it. A tree is the price of revision: memory for every frontier prefix, compute for every duplicated pass, and a scorer to decide which branch deserves the next pass. Prompt-level methods buy search and revision from the outside.

Per-token compute is also fixed. The model has L layers and a fixed width; a harder token does not get more layers. The only way to add serial depth is to add tokens, which is exactly what CoT does, and Merrill and Sabharwal show that this changes the class of solvable problems. Search adds *parallel* exploration of paths, not depth per token.

Error compounding is the other half. A chain is only as good as its worst step, and a tree is only as good as its scorer. Sampling attacks the first problem, verifiers attack the second, and neither changes the base policy's competence. The counterfactual-task results (Wu et al.) are a caution: a fluent chain may be a learned procedure that fails when the surface form changes, and no amount of voting fixes a shared misunderstanding.

The escape routes leave the prompt-level lineage:

- **Train the policy to reason.** o1 and DeepSeek-R1 use reinforcement learning on verifiable rewards so the model itself produces better long chains. That is topic 361 (test-time compute and reasoning models) and 362 (RL for reasoning).
- **Move reasoning out of token space.** Latent and recurrent reasoning tries to do more computation per token instead of more tokens. That is topic 363.
- **Improve the scorer.** Better PRMs, execution feedback, and formal verifiers raise the ceiling of every search method above.

Prompt-level reasoning is the outer loop. Training moves the loop inward. The line from CoT to MCTS is the story of how much can be done before that move happens.

## What is still missing

- Full-text reads of ToT, RAP and LATS for exact hyperparameters (branching factors, value prompts, rollout counts).
- The pass@N versus best-of-N distinction on code benchmarks, where execution is a free verifier.
- PRM-guided MCTS at scale, and the newer trained-reasoning line (o1, R1) that sits just after this topic.
- A cleaner theory of when search beats sampling: the empirical rule is "search wins when the verifier is much better than the policy", but the boundary is not formalized.

---

## Sources

1. Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, arXiv:2201.11903.
2. Kojima et al., *Large Language Models are Zero-Shot Reasoners*, arXiv:2205.11916.
3. Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, arXiv:2203.11171.
4. Cobbe et al., *Training Verifiers to Solve Math Word Problems*, arXiv:2110.14168.
5. Brown et al., *Large Language Monkeys: Scaling Inference Compute with Repeated Sampling*, arXiv:2407.21787.
6. Yao et al., *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*, arXiv:2305.10601.
7. Hao et al., *Reasoning with Language Model is Planning with World Model*, arXiv:2305.14992.
8. Zhou et al., *Language Agent Tree Search Unifies Reasoning, Acting and Planning in Language Models*, arXiv:2310.04406.
9. Lightman et al., *Let's Verify Step by Step*, arXiv:2305.20050.
10. Snell et al., *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*, arXiv:2408.03314.
11. Merrill and Sabharwal, *The Expressive Power of Transformers with Chain of Thought*, arXiv:2310.07923.
12. Wu et al., *Reasoning or Reciting? Exploring the Capabilities and Limitations of Language Models Through Counterfactual Tasks*, arXiv:2307.02477.
