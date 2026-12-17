# Reasoning & Inference-Time Scaling

## Idea
A normal LLM spends the same compute on every token, easy or hard. Reasoning methods let the model think longer on hard problems.
This "fourth scaling axis" means a smaller model that thinks more can beat a bigger model that answers at once.

## Picture
```mermaid
flowchart LR
  A["Fixed compute per token<br/>blitz player"] --> B["Chain-of-Thought<br/>scratchpad"]
  B --> C["Self-consistency<br/>majority vote"]
  C --> D["Tree of Thoughts<br/>search and backtrack"]
  D --> E["MCTS<br/>explore vs exploit"]
  B --> F["Thinking tokens<br/>o1, o3, R1"]
  F --> G["Inference-time compute<br/>fourth scaling axis"]
  H["Verifiers<br/>ORM vs PRM"] --> D
  I["Self-improvement<br/>STaR, GRPO"] --> F
  G --> J["Benchmarks<br/>GSM8K, MATH, AIME"]
```

OpenAI's o1 scored 83% on AIME math competition. GPT-4o managed 13% on same questions. Same transformer layers underneath. Difference: model *thinks* longer before answering. Here dive.

Reasoning at inference time = techniques that spend more computation on hard problems before answer. Some controlled through prompts. Some baked into model training. Field exploded in 2022–2024, from chain-of-thought prompting (Wei et al., 2022) to models like OpenAI's o1/o3 and DeepSeek-R1 that are *trained* to reason internally. Core promise: smaller model that thinks longer can beat larger model that answers immediately.

## The Autoregressive Bottleneck

Start with scenario for whole section. Build math tutoring bot. Student asks word problems, gets worked solutions. First attempt: feed question in, get answer out.

Problem for bot:

```text
A bakery has 45 croissants. They sell 12 in the morning,
receive a delivery of 30 at noon, then sell 18 in the afternoon.
How many croissants remain?
```

Give this to standard language model — no special prompting, no tricks — model does single forward pass. Question tokens flow through, say, 96 transformer layers, then model predicts next token. Then another. Then another. Each forward pass costs same computation whether question is "What is 2 + 2?" or "Prove that there are infinitely many primes."

That bottleneck. Think chess player forced into blitz — three seconds per move, no exceptions. Simple positions? Plenty. Complicated middle-game needing five moves deep? Not enough. Player not lacking talent. Player lacking *time*.

Standard LLM = blitz player. Every question gets fixed computation budget. Hard reasoning problems — multi-step arithmetic, logic chains, anything needing intermediate results — often exceed that budget. Model may get it right sometimes; pattern matching from training data is strong. But reliability breaks. Bakery problem correct one run, "55" next.

I resisted this framing at first. "Fixed computation? Model processes whole prompt." Key point not prompt. Key point is what happens *between* reading question and producing answer. In standard generation, nothing. Answer starts immediately. These techniques fill that gap.

## Chain-of-Thought: Giving the Model a Scratchpad

Back to bakery tutor. Instead of asking for answer directly, ask model to show work first.

```text
Prompt (direct):
  Q: A bakery has 45 croissants. They sell 12 in the morning,
     receive 30 at noon, sell 18 in the afternoon.
     How many remain?
  A:

Model output: "55"   ← wrong

Prompt (chain-of-thought):
  Q: A bakery has 45 croissants. They sell 12 in the morning,
     receive 30 at noon, sell 18 in the afternoon.
     How many remain?
  A: Let's work through this step by step.

Model output:
  "Start with 45 croissants.
   Morning: 45 - 12 = 33
   Noon delivery: 33 + 30 = 63
   Afternoon: 63 - 18 = 45
   The bakery has 45 croissants remaining."   ← correct
```

That **chain-of-thought prompting**, or CoT. Wei et al. formalized it in 2022. Kojima et al. showed same year that even five words — "Let's think step by step" — can double or triple accuracy on arithmetic and logic benchmarks. Five words. No fine-tuning. No new architecture. No extra training data.

Why this works: mechanics. Remember blitz chess player? Each token model generates is another forward pass through full transformer stack — another 96 layers of computation. When model writes "45 - 12 = 33," that intermediate result enters *context window*. Next forward pass can attend to it. Model does not need hidden internal register for "33." Model wrote it down.

Scratchpad. Give model paper for work instead of forcing all computation in head.

Another view: each reasoning token upgrades chess player from three-second blitz to longer time control. Model that generates 50 reasoning tokens before answering gets 50 extra forward passes — 50 × 96 layers of computation — versus model that answers immediately. Not small difference. Different amount of work.

Two CoT flavors matter. **Zero-shot CoT**: append instruction like "Let's think step by step" and let model infer what "showing work" means. **Few-shot CoT**: stronger. You provide worked examples with explicit reasoning traces, so model learns format and reasoning depth you want.

```python
# Few-shot CoT for our bakery tutor
# We provide one worked example, then the real question

prompt = """
Q: A store has 20 oranges. They sell 8 before lunch and
   buy 15 more after lunch. How many oranges do they have?
A: The store starts with 20 oranges.
   They sell 8: 20 - 8 = 12 oranges.
   They buy 15: 12 + 15 = 27 oranges.
   The answer is 27.

Q: A bakery has 45 croissants. They sell 12 in the morning,
   receive 30 at noon, sell 18 in the afternoon.
   How many remain?
A:"""
```

Model sees format — break problem into operations, compute each one, state answer — and follows it. On GSM8K, few-shot CoT pushes accuracy from about 50–60% to above 80% on large models. Difference between tutor wrong half time and tutor wrong one-fifth time.

Catch: CoT not free. Every reasoning token costs money in API and adds latency. On tasks that *don't* need multi-step reasoning — sentiment analysis, factual lookup, simple classification — CoT can hurt. Model overthinks question it would answer correctly with snap judgment. Blitz player does not need extra time for forced mate in one. Sometimes immediate answer is best.

Deeper problem: reliability. Even with CoT, model can err at any step. One arithmetic mistake in step 2 contaminates every later step. No mechanism to catch it. Chain moves one direction only. No reconsidering.

Need way to handle that.

## Self-Consistency: The Wisdom of Noisy Crowds

Important detail: ask same model same question ten times with temperature > 0, get different reasoning chains. Not mere rewording. Different approaches, different intermediate steps, sometimes different final answers.

Wang et al. (2022) insight: if model has, say, 60% chance to reach correct answer on one attempt, many errors are random. One run miscalculates step 3. Another uses wrong formula. Another misreads wording. Correct reasoning paths still converge on same answer. Sample 10 chains, take **majority vote** on final answers, correct answer usually wins.

This is **self-consistency**. Math behind it is clean. Use bakery tutor.

```text
# We ask our tutor the bakery problem 10 times
# Each attempt generates a different reasoning chain

attempt_1:  "45 - 12 = 33, 33 + 30 = 63, 63 - 18 = 45"  → 45 ✓
attempt_2:  "45 - 12 = 33, 33 + 30 = 63, 63 - 18 = 45"  → 45 ✓
attempt_3:  "45 - 12 = 32, 32 + 30 = 62, 62 - 18 = 44"  → 44 ✗
attempt_4:  "45 - 12 = 33, 33 + 30 = 63, 63 - 18 = 45"  → 45 ✓
attempt_5:  "45 + 30 = 75, 75 - 12 - 18 = 45"            → 45 ✓
attempt_6:  "45 - 12 = 33, 33 + 30 = 63, 63 - 18 = 45"  → 45 ✓
attempt_7:  "45 - 12 - 18 + 30 = 45"                      → 45 ✓
attempt_8:  "45 - 12 = 33, 33 + 30 = 53, 53 - 18 = 35"  → 35 ✗
attempt_9:  "45 - 12 = 33, 33 + 30 = 63, 63 - 18 = 45"  → 45 ✓
attempt_10: "45 - 12 = 33, 33 + 30 = 63, 63 - 18 = 45"  → 45 ✓

Majority vote: 45 appears 8 times → answer is 45 ✓
```

See result. Attempt 3 made subtraction error. Attempt 8 botched addition. Errors differ, so they do not reinforce each other. Correct answer appears 8 of 10 times. Signal crushes noise.

Binomial math makes this intuitive. If single-attempt accuracy is p, probability that majority of N attempts is correct follows binomial distribution. For p = 0.6 and N = 10, majority-vote accuracy jumps to about 83%. For N = 20, about 92%. Trade compute for reliability. More attempts cost more, accuracy rises.

Returns diminish. Jump from 1 to 5 samples matters most. Jump from 20 to 40 barely helps. Hard limit too: systematic blind spots. If model consistently misunderstands concept, more samples do nothing. Same wrong answer ten times. Samples from one model not truly independent; they share training biases and conceptual gaps.

Systematic-error problem matters. For bakery tutor, self-consistency works well on arithmetic where errors are random. It struggles when model misunderstands question itself. Need more structured method there.

## Tree of Thoughts: When Reasoning Branches

Chain-of-thought is linear. One step leads to next, like single path through forest. Real problem-solving often not linear. Sometimes fork appears and both paths need testing. Sometimes dead end. Sometimes first approach wrong, and right answer needs different opening move.

Give bakery tutor harder problem. Show where linearity fails.

```text
Using the numbers 3, 7, 8, and 2, and any arithmetic
operations (+, -, ×, ÷), make the number 24.
Each number must be used exactly once.
```

This is Game of 24 — classic puzzle Yao et al. (2023) used to show **Tree of Thoughts** (ToT). Chain-of-thought picks one operation, applies it, keeps going. If first operation is wrong — say, 3 + 7 = 10 — model cannot reconsider. Stuck on that branch.

**Tree of Thoughts** treats reasoning as search tree. Each node is partial solution. At each node, model generates several possible next steps. Then separate evaluation judges which branches look promising. Search follows best-looking branches and can abandon dead ends.

```text
# Conceptual trace of Tree of Thoughts on Game of 24
# Numbers: 3, 7, 8, 2

Root: {3, 7, 8, 2} → goal: 24

Branch A: 8 × 3 = 24... but we still have 7 and 2 unused.
  → Dead end. Need to use all four numbers.

Branch B: 7 - 3 = 4, remaining {4, 8, 2}
  Branch B1: 4 × 8 = 32, remaining {32, 2}
    → 32 - 2 = 30 ≠ 24. Dead end.
  Branch B2: 8 × 2 = 16, remaining {4, 16}
    → 4 + 16 = 20 ≠ 24. Dead end.
  Branch B3: 8 - 2 = 6, remaining {4, 6}
    → 4 × 6 = 24. ✓ Solution found!

Branch C: 8 ÷ 2 = 4, remaining {3, 7, 4}
  Branch C1: 3 × 7 = 21, remaining {21, 4}
    → 21 + 4 = 25 ≠ 24. Close but wrong.
  ...
```

Search found solution through Branch B3: (7 - 3) × (8 - 2) = 4 × 6 = 24. Linear chain-of-thought starting with Branch A or B1 would fail and return wrong answer. Tree allows backtracking.

Search strategy matters. **Breadth-first search** (BFS) explores all branches at each level before going deeper — good when right direction unclear. **Depth-first search** (DFS) follows one branch to bottom before backing up — good when solutions are deep and one fast solution matters. In practice, ToT often uses beam search: keep top-k promising branches each step, discard rest.

Text generation as tree search feels strange. Helpful analogy: writing essay with uncertain thesis. Instead of committing to one thesis and writing whole essay, draft three openings with three theses, evaluate most promising one, continue from there. If stuck later, go back and try thesis #2. That Tree of Thoughts.

Cost is big. Each branch needs LLM calls to generate. Each evaluation needs another LLM call or separate evaluator. Tree with branching factor 3 and depth 5 may need dozens of LLM calls for one problem. For bakery tutor doing simple arithmetic? Massive overkill. For complex puzzles, planning tasks, or problems with real decision points? Difference between failure and success.

## Thinking Tokens and the o1 Paradigm

Everything so far is *external*. You change prompts and sampling strategies. Model itself stays unchanged. Chain-of-thought, self-consistency, Tree of Thoughts — all methods *we* use to coax better reasoning from standard language model.

But what if model itself learned reasoning? What if, instead of being told to "think step by step," it was trained to generate long internal reasoning chain before answer?

That paradigm shift sits behind OpenAI's o1 (September 2024) and o3 (December 2024), and behind what people call **thinking tokens**. These models generate long reasoning chains — sometimes hundreds or thousands of tokens — in internal "thinking" phase before visible response. User gets summary of thinking, not raw chain.

Back to chess. Standard CoT is giving blitz player paper during game; player can jot calculations but still plays blitz with existing skill. Thinking tokens differ. Player has been *trained* to think deeply. Player practices analyzing positions, considering counterarguments, revising evaluations. Player takes more time on hard positions, less on easy ones. Deliberation becomes internal.

Results clear. On 2024 AIME (American Invitational Mathematics Examination), o1-preview scored 83%. GPT-4o scored 13%. Same underlying transformer architecture. Same rough parameter scale. Difference is mostly inference-time computation — and fact that o1 was *trained* to use that computation well.

Mechanical view: one forward pass sends question through transformer's layers — say 96 — and out other side. Fixed computation. Each thinking token sends through all 96 layers again. Then next thinking token does same. Model that generates 500 thinking tokens before answering does 500 × 96 layers of computation on problem, versus 1 × 96 for immediate answer. Model builds **variable-depth computation graph**.

```text
# Fixed computation (standard generation):
question → [96 layers] → answer_token_1 → [96 layers] → answer_token_2
# Each token gets exactly 96 layers of "thinking"

# Variable computation (thinking tokens):
question → [96 layers] → think_1 → [96 layers] → think_2 → ...
  ... → think_500 → [96 layers] → answer_token_1
# The answer benefits from 500 × 96 layers of prior computation
# Previous thinking tokens are in the context, attended to
```

Big shift. Model allocates compute dynamically. Easy question gets 10 thinking tokens. Competition math problem gets 5,000. Cost scales with difficulty, not model size. Because model was trained with reinforcement learning to use thinking tokens well — not ramble, not repeat, but make progress — extra computation becomes better answers.

Anthropic's Claude has similar capability with extended thinking. Details differ. Core insight same: allow variable-depth computation, train model to use depth wisely.

## The Fourth Scaling Axis: Inference-Time Compute

For years, recipe for better language models was simple: more parameters, more data, more training compute. Kaplan et al. (2020) showed loss follows power law across these three axes. Hoffmann et al. (2022, "Chinchilla") refined recipe: given training-compute budget, there is optimal balance between model size and data size. These are **training-time scaling laws**. They drove bigger models and larger datasets.

2024 breakthrough — formalized by Snell et al. in "Scaling LLM Test-Time Compute Optimally Can Be More Effective Than Scaling Model Parameters" — adds **fourth axis**: inference-time compute. Performance improves not only by making better model, but by giving same model more time to think.

This fourth axis appears in all techniques above: more reasoning tokens (chain-of-thought, thinking tokens), more samples (self-consistency, best-of-N), search over reasoning paths (Tree of Thoughts, beam search). All trade inference compute for better answers.

Key deployment result: **inference-time compute can substitute for training-time compute.** Snell et al. showed 7B-parameter model with smart search can match or beat model 14 times larger answering directly on hard reasoning tasks. Not every task. Easy questions still favor big model answering in one shot. But where reasoning matters, small model that thinks harder can compete.

Economics change. Old question: "What biggest model can I afford to run?" New question: "What optimal split between model size and thinking budget?"

```python
# The tradeoff, illustrated

# Option A: 70B model, direct answer
#   Cost per query: ~140 TFLOPs
#   Accuracy on hard math: 65%

# Option B: 7B model, 10 reasoning chains, pick the best
#   Cost per query: ~14 TFLOPs × 10 + verification ≈ 155 TFLOPs
#   Accuracy on hard math: 72%

# Similar total compute. Different allocation.
# Option B wins on hard tasks.
# Option A wins on easy tasks (no reasoning overhead needed).

# The practical takeaway: route easy queries to fast single-pass
# inference, and hard queries to extended reasoning pipelines.
# A difficulty classifier at the front of the pipeline saves money.
```

Best part of this result: it democratizes access. If 70B model too expensive to host, high-quality reasoning still possible. Well-orchestrated 7B model plus verification can reach similar results — with latency cost and extra engineering complexity.

Ceiling of inference-time scaling still uncertain. Training-time scaling laws have years of study and clear empirical shape. Inference-time scaling is newer. Interaction between both axes — how much training prepares model to benefit from inference compute — still being mapped.

## Verifiers: Process Reward Models vs Outcome Reward Models

We now generate multiple reasoning chains. But which one deserves trust? Majority vote from self-consistency works when answers are discrete — number, multiple-choice option. But open-ended reasoning? Chains that reach right answer for wrong reasons?

This is **verification problem**. It may matter as much as generation. Use draft-and-revise analogy: generating reasoning chains is writing multiple essay drafts. Verification is editing — deciding which draft is good and where bad drafts failed.

Two fundamentally different verifier designs.

**Outcome Reward Model** (ORM) looks at final answer and assigns score. Right number? Correct code output? ORM sees complete solution and judges endpoint. Training ORM is straightforward — need only final-answer labels, and those are easy to get for math and code.

**Process Reward Model** (PRM) works at finer granularity. It evaluates *each step* of reasoning. "Step 1: formula correct. Step 2: values substituted correctly. Step 3: arithmetic error — 5² is 25, not 10." PRM pinpoints failure point.

Trace bakery-tutor example. Difference becomes clear.

```python
# A student asks: "What's the area of a circle with radius 5?"

reasoning_chain = [
  "Step 1: The area formula is A = π × r²",           # correct
  "Step 2: Substituting r = 5: A = π × 5²",            # correct
  "Step 3: 5² = 10, so A = 10π",                       # ERROR (5² = 25)
  "Step 4: 10π ≈ 31.4",                                # follows from error
  "Final answer: 31.4"                                  # wrong (should be 78.5)
]

# ORM evaluation:
#   Sees "31.4" → correct answer is 78.5 → score: 0.0
#   That's all it knows. No idea WHERE the reasoning failed.

# PRM evaluation:
#   Step 1: score 0.97  (correct formula recall)
#   Step 2: score 0.95  (correct substitution)
#   Step 3: score 0.03  (ERROR FLAGGED: 5² ≠ 10)
#   Step 4: score 0.10  (logically follows from step 3, but built on error)
#   PRM knows the chain derailed at step 3.
```

Why this matters for search: if you generate multiple chains and want best one, ORM approach is generate 10 full chains, check final answers, pick best. PRM approach is generate step by step, evaluate after each step, **abandon chains that go wrong early**. Instead of spending compute to finish chain that failed in step 2, stop there and redirect compute to better branches.

Lightman et al. (2023), in "Let's Verify Step by Step," showed PRM-guided search beats ORM-guided search on math reasoning. Reason intuitive: no token waste on doomed chains.

Catch: PRMs cost more. To train ORM, need problems with correct/incorrect final answers — easy. To train PRM, need step-level annotations — human or automated system marking each reasoning step valid or invalid. Much more labor. Some methods estimate step correctness with Monte Carlo rollouts from each step, reducing human labeling burden. But PRMs still cost more to build.

When PRM payoff justifies training cost still unclear. For math and code, where steps are clean and correctness verifiable, evidence is strong. For fuzzier domains — legal reasoning, medical diagnosis, open-ended analysis — picture less clear.

## MCTS for Reasoning: Search Meets Language

If AlphaGo sounds familiar, then **Monte Carlo Tree Search** (MCTS) sounds familiar too. Algorithm explores huge game tree — too large for exhaustive search — by sampling promising branches and using random playouts to estimate value.

Same idea applies to reasoning. Each reasoning state is node. Each possible next step is branch. Question: which branch next?

MCTS balances **exploration** — trying branches visited rarely — with **exploitation** — deepening branches that already look promising. It repeats four phases: select promising node, expand with new reasoning step, simulate playout to test where path goes, backpropagate result to update earlier choices.

Tree search over text feels strange. Concrete example helps. Bakery tutor solving harder problem:

```python
# Problem: "A baker uses 3/4 of the flour to make bread and
# 1/3 of the remainder to make cookies. If 5 kg of flour is
# left, how much did the baker start with?"

# MCTS exploration (simplified)

# Node 0 (root): Problem statement
#   → Expand: generate 3 possible first steps

# Branch A: "Let's call the starting flour x. After bread: x - 3x/4 = x/4"
#   Simulate: complete the solution → gets 20 kg → but 20 × 1/4 = 5,
#   then 5 × 1/3 = 1.67 for cookies, leaving 3.33 ≠ 5 → WRONG
#   Backpropagate: low score for Branch A

# Branch B: "Let total flour = x. Bread uses 3x/4. Remaining: x/4.
#            Cookies use 1/3 of remainder = x/12."
#   Simulate: "Left over = x/4 - x/12 = 3x/12 - x/12 = 2x/12 = x/6.
#              x/6 = 5, so x = 30." → CHECK: 30 × 3/4 = 22.5 bread,
#              7.5 remaining, 7.5 × 1/3 = 2.5 cookies, 5 left ✓
#   Backpropagate: high score for Branch B → SOLUTION FOUND

# Branch C: "First find what fraction of flour remains..."
#   (not explored further — Branch B already succeeded)
```

Power of MCTS: it does not commit to one path. It allocates exploration budget in proportion to how promising each branch looks. DeepMind's AlphaProof combines MCTS with language models to search mathematical proof steps — domain where wrong turns are common and backtracking essential.

For most production applications, MCTS is overkill. Maintaining search tree and running rollouts adds too much overhead for low-latency use. But for hard reasoning tasks where accuracy matters more than speed — formal verification, theorem proving, competition math — it is state of art.

## The Self-Improvement Flywheel: STaR and GRPO

So far, we either prompt model to reason (CoT, self-consistency, ToT) or use search at inference time (MCTS, PRM-guided beam search). Third angle exists: *train* model to reason better.

Naive approach: supervised fine-tuning on human-written reasoning traces. Humans write step-by-step math solutions; model fine-tunes on them. Works, but expensive — and model only reaches level of demonstrations. Better question: can model teach itself?

**STaR** — Self-Taught Reasoner (Zelikman et al., 2022) — builds self-improvement loop. Model tries problems and generates reasoning chains. Keep chains that reach correct answer. Discard rest. Fine-tune model on successful chains. Improved model tries again. Better model → better chains → better training data → better model.

```python
# The STaR loop (one iteration)

good_chains = []
for problem, correct_answer in training_set:

    # Model generates a reasoning chain
    chain = model.generate_reasoning(problem)

    if chain.final_answer == correct_answer:
        good_chains.append((problem, chain))
    else:
        # "Rationalization": give the model a hint
        # "The answer is {correct_answer}. Now show the reasoning."
        hinted_chain = model.generate_with_hint(problem, correct_answer)
        if hinted_chain.final_answer == correct_answer:
            good_chains.append((problem, hinted_chain))

# Fine-tune model on the good chains
model = finetune(model, good_chains)
# Repeat for multiple iterations
```

Rationalization step is clever. When model fails problem, do not throw example away. Give correct answer and ask model to work backward — "answer is 30, now generate reasoning." That creates training data from problems model could not initially solve, helping it bootstrap past own limits.

**GRPO** — Group Relative Policy Optimization, used by DeepSeek for DeepSeek-R1 — pushes further by treating reasoning improvement as reinforcement learning. For each problem, generate group of candidate solutions. Correct ones get positive reinforcement. Incorrect ones get negative reinforcement. No separate reward model needed. Reward is simply right or wrong.

```python
# GRPO: the key idea in simplified form

solutions = [model.generate(problem) for _ in range(8)]
rewards = [1.0 if is_correct(s) else 0.0 for s in solutions]

# Normalize rewards within the group
mean_r = mean(rewards)
std_r = std(rewards)
advantages = [(r - mean_r) / std_r for r in rewards]

# Update: make above-average solutions more likely,
# below-average solutions less likely
for solution, advantage in zip(solutions, advantages):
    policy_gradient_update(model, solution, advantage)
```

Elegant part: only correctness signal needed. Right or wrong. No human-written reasoning traces. No learned reward model. For domains with programmatic checking — math, code, formal logic — this is extremely powerful. DeepSeek-R1 used this approach, and results compete with models trained on much more human-annotated data.

Pattern across STaR, GRPO, ReST, ReST-EM: **generate → evaluate → keep good ones → train → repeat.** Model bootstraps its own reasoning ability. Each iteration yields better chains, which yield better training data, which yields better model.

Risk: reward hacking. If correctness signal has loopholes, model finds shortcut that gets right answer for wrong reasons, and RL exploits it hard. In math, ground truth is clean and unambiguous, so problem is smaller. In open-ended domains, defining "correct" is harder, and model will exploit every crack in reward definition.

## Measuring Progress: Mathematical Reasoning Benchmarks

How know any of this works? Field converged on standard benchmarks. Watching scores climb tells inference-time reasoning story better than abstract description.

**GSM8K** (Grade School Math 8K) contains 8,500 grade-school math word problems, each needing 2–8 reasoning steps. At release, state of art scored about 50–60%. Chain-of-thought pushed that above 80%. Self-consistency pushed into 90s. By 2024, best models reached 96–97%, and benchmark is widely seen as saturated — too easy for frontier models. Saturation itself shows how far reasoning techniques advanced.

**MATH** contains 12,500 competition-level math problems — high school contests through early undergraduate. Much harder. Best models reach about 70–72% as of 2024. Gap between GSM8K (near-perfect) and MATH (still 30% wrong) shows huge progress on multi-step arithmetic, but genuine mathematical reasoning — creative decomposition, novel proof strategies, abstract thought — remains frontier.

**AIME** is benchmark behind o1 result: 83% versus GPT-4o's 13%. These competition problems challenge top math students. Pattern matching alone not enough. Genuine creative problem-solving required.

Important caution for GSM8K: data contamination. Benchmark has been public for years, and evidence suggests some models saw test problems or close variants during training. Newer benchmarks like GSM1k — freshly generated problems with same difficulty distribution — show some models' "real" accuracy is 5–8 points lower than GSM8K score. Skills are real. Leaderboard numbers slightly inflated.

## Recall
1. Why does chain-of-thought help, in terms of forward passes?
2. Why does self-consistency improve accuracy, and when does it stop helping?
3. What is the difference between an Outcome Reward Model and a Process Reward Model?
4. What did Snell et al. show about inference-time compute?
5. How does GRPO compute its learning signal without a reward model?

<details><summary>Answers</summary>

1. Each generated token is another forward pass through the full stack. Intermediate results written into the context can be attended to by later tokens, so the model gets a scratchpad and more computation (for example 50 reasoning tokens give 50 × 96 layers of extra work).
2. Many errors are random, so sampled chains make different mistakes while correct chains converge on one answer; majority vote picks it (p = 0.6, N = 10 gives about 83%). It does not help with systematic blind spots, since samples share the same training biases.
3. An ORM scores only the final answer and does not know where reasoning failed. A PRM scores each step, so it can find the failing step and let search abandon bad chains early. PRMs need step-level labels, so they cost more to train.
4. Inference-time compute can substitute for training-time compute: a 7B model with smart search can match or beat a model 14 times larger answering directly on hard reasoning tasks (not on easy ones).
5. It generates a group of solutions, gives reward 1 if correct and 0 if wrong, and normalizes rewards within the group: advantage = (r − mean) / std. Above-average solutions become more likely, below-average less likely.

</details>

## Related on BackpropBytes
- [09 Large Language Models](../parts/09-large-language-models.html)
- [09 Large Language Models · Full syllabus](../syllabus/09-large-language-models.html)
- [10 Agents](../parts/10-agents.html)
