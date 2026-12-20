# 605 — Synthetic Data for LLM Training

**Part:** 09 Large Language Models › Reasoning & Frontiers
**Status:** done
**Sources:** primary papers, read and cross-checked (see the list at the end)

## What we are looking at

Synthetic data is training data a model produced, not data a human wrote or collected.
The model writes the instruction, the answer, the reasoning trace, or a whole textbook,
and a second stage decides what to keep.

Three things made it a core part of LLM training:

- **The data wall.** The stock of public human text is finite. One projection puts the
  point where training sets equal that stock between 2026 and 2032 (median 2028), at
  roughly 4e14 tokens of effective stock (Villalobos et al., 2022).
- **Cost and control.** A human label costs money and is slow. A generation costs a
  forward pass, and you can aim it: harder maths, a different language, a rarer style.
- **Capability transfer.** A strong teacher can write data that teaches a small student
  more per token than raw web text does (phi-1, phi-4).

The catch is that a model can only generate what it already knows how to generate,
plus errors. So every serious pipeline spends most of its engineering on the part
after generation: **filtering and verification**.

## The loop

Every method in this topic is one loop with four levers:

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The synthetic data loop: seed prompts feed a generator, which makes K candidates each; a filter or verifier keeps some; the accepted set trains the next model, which becomes the next generator.">
<defs><marker id="d605a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d605b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One loop, four levers</text>
<rect class="bxo" x="30" y="40" width="170" height="40" rx="5"/><text x="115" y="65" text-anchor="middle">seed prompts</text>
<path class="ln" d="M115,80 V100" marker-end="url(#d605a)"/>
<rect class="bxa" x="30" y="102" width="170" height="40" rx="5"/><text x="115" y="127" text-anchor="middle">generator model</text>
<path class="ln" d="M115,142 V162" marker-end="url(#d605a)"/>
<rect class="bx" x="30" y="164" width="170" height="40" rx="5"/><text x="115" y="189" text-anchor="middle">K candidates each</text>
<path class="la" d="M200,184 H270" marker-end="url(#d605b)"/>
<text class="s m" x="235" y="176" text-anchor="middle">score</text>
<rect class="bxw" x="272" y="164" width="178" height="40" rx="5"/><text x="361" y="189" text-anchor="middle">filter / verifier</text>
<path class="ln" d="M361,164 V142" marker-end="url(#d605a)"/>
<rect class="bxo" x="272" y="102" width="178" height="40" rx="5"/><text x="361" y="127" text-anchor="middle">accepted data</text>
<path class="ln" d="M361,102 V80" marker-end="url(#d605a)"/>
<rect class="bxa" x="272" y="40" width="178" height="40" rx="5"/><text x="361" y="65" text-anchor="middle">train the next model</text>
<path class="la dash" d="M272,60 H240 V122 H204" marker-end="url(#d605b)"/>
<text class="s ac" x="240" y="150" text-anchor="middle">the new model</text>
<text class="s ac" x="240" y="164" text-anchor="middle">is the next generator</text>
<line class="gr" x1="20" y1="228" x2="460" y2="228"/>
<text class="s" x="20" y="252">Lever 1: the generator (which model writes).</text>
<text class="s" x="20" y="270">Lever 2: the prompt (seed, evolve, mutate).</text>
<text class="s" x="20" y="288">Lever 3: the filter (rules, reward, verifier).</text>
<text class="s" x="20" y="306">Lever 4: the mixture (how much synthetic, how much real).</text>
</svg>
<figcaption>The generator makes candidates, a filter decides what survives, and the trained model becomes the next generator.</figcaption>
</figure>

Four levers:

1. **Generator** — the model that writes. Bigger and better aligned models make better data.
2. **Prompt / evolution** — the seed instruction, or a rewrite of it that makes it harder or broader.
3. **Filter / verifier** — heuristics, a reward model, a checker, or a process reward model.
4. **Mixture** — how much synthetic data goes in, and how much real data stays.

## Self-Instruct

Self-Instruct (Wang et al., 2022) is the bootstrap that started the line. A small pool of
**175 human-written seed tasks** is the only human input. Each round:

1. **Instruction generation** — sample seed tasks, ask the model for a new instruction.
2. **Classification** — is the new instruction a classification task or not?
3. **Instance generation** — write the input and output. Classification tasks use an
   output-first prompt; the rest use input-first.
4. **Filtering** — drop an instruction if its ROUGE-L overlap with any existing
   instruction is **≥ 0.7**, drop banned keywords (image, graph...), drop malformed or
   repeated instances.

The result, applied to vanilla GPT-3, was about **52k instructions and 82k instances**.
Fine-tuning on them gave a **33% absolute gain** on Super-NaturalInstructions, on par with
InstructGPT-001, and only a 5% gap to InstructGPT-001 in human evaluation on a set of 252
expert-written novel tasks.

The honest footnote: a manual audit of 200 random generated instructions found that
**46% had some problem** (wrong input, wrong output, wrong task). Self-Instruct produces
data; it does not produce clean data. Later work (Alpaca's 52k from `text-davinci-003`,
Magpie's 4M extracted instructions) repeats the same trade at a larger scale.

## Evol-Instruct

Evol-Instruct (WizardLM, Xu et al., 2023) attacks a different weakness: the generated
instructions are shallow. Instead of adding new seeds, it rewrites existing instructions
into harder ones.

Two directions:

- **In-depth evolving** (five operators): add constraints, deepening (more detail),
  concretizing (specific names and numbers), increase reasoning steps, complicate input.
- **In-breadth evolving** (mutation): take the instruction as a hint and write a
  completely new topic.

An **instruction eliminator** throws away failed evolutions: if the rewrite is unchanged,
or no longer a real instruction, or has lost information, it is dropped. This
"elimination evolving" step is what keeps the pool from filling with junk.

The paper starts from Alpaca's 52k self-instruct instructions, runs **four epochs of
evolution**, and ends with **250k instructions**. To compare fairly with Vicuna's 70k
real user chats, they sample 70k from the 250k for the 13B model. WizardCoder applies the
same idea to code (Code Evol-Instruct over Code Alpaca): constraints, more reasoning,
refactoring, complexity requirements, adversarial tests.

Evolution trades diversity for difficulty. If every branch evolves the same starting instruction,
the pool becomes a set of near-copies of its ancestors, which is why both self-instruct and
evol-instruct pair generation with deduplication.

## Rejection sampling

Rejection sampling is the simplest verifier pattern: **generate many, keep the ones that pass,
train on those, repeat.**

- **STaR** (Zelikman et al., 2022). Generate a rationale and answer for each problem. Keep the
  ones that end at the correct answer. For failures, *rationalize*: show the correct answer as
  a hint, ask for a rationale, and keep it if it now reaches that answer (without the hint at
  training time). Fine-tune on the union and repeat.
- **Llama 2** (Touvron et al., 2023). Sample K outputs per prompt and keep the one with the
  highest reward-model score, then fine-tune on it. K goes up to 100 in their reward analysis.
  They did this only with the 70B model and distilled the result into the smaller ones.
- **Llama 3** (Meta, 2024). Rejection sampling is one of the three post-training steps
  (SFT, RS, DPO), with **K typically between 10 and 30**, over six rounds. Each round samples
  from the latest model.
- **DeepSeek-R1** (DeepSeek-AI, 2025). After RL, rejection sampling from the RL checkpoint
  produced about **600k reasoning samples** (plus ~200k non-reasoning samples). The filter is
  not only correctness: chains with mixed languages, long paragraphs, or code blocks were dropped.
- **phi-4** (Microsoft, 2024). Uses rejection sampling in post-training on top of a
  pretraining mix that is mostly synthetic.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Rejection sampling: one prompt is answered K times, a verifier scores every candidate, and only the best or the verified-correct ones go into the supervised fine-tuning set.">
<defs><marker id="d605c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d605d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="160" y="16" width="160" height="34" rx="5"/><text x="240" y="38" text-anchor="middle">prompt x</text>
<path class="ln" d="M240,50 V70 H70 V88" marker-end="url(#d605c)"/>
<path class="ln" d="M240,50 V70 H190 V88" marker-end="url(#d605c)"/>
<path class="ln" d="M240,50 V70 H290 V88" marker-end="url(#d605c)"/>
<path class="ln" d="M240,50 V70 H410 V88" marker-end="url(#d605c)"/>
<rect class="bx" x="30" y="90" width="80" height="36" rx="4"/><text class="s" x="70" y="113" text-anchor="middle">y1 · 0.2</text>
<rect class="bx" x="150" y="90" width="80" height="36" rx="4"/><text class="s" x="190" y="113" text-anchor="middle">y2 · 0.9</text>
<rect class="bx" x="250" y="90" width="80" height="36" rx="4"/><text class="s" x="290" y="113" text-anchor="middle">y3 · 0.4</text>
<rect class="bx" x="370" y="90" width="80" height="36" rx="4"/><text class="s" x="410" y="113" text-anchor="middle">yK · 0.7</text>
<path class="ln" d="M70,126 V146 H240" marker-end="url(#d605c)"/>
<path class="ln" d="M190,126 V146 H240" marker-end="url(#d605c)"/>
<path class="ln" d="M290,126 V146 H240" marker-end="url(#d605c)"/>
<path class="ln" d="M410,126 V146 H240" marker-end="url(#d605c)"/>
<rect class="bxw" x="90" y="148" width="300" height="36" rx="5"/><text x="240" y="171" text-anchor="middle">verifier scores every candidate</text>
<path class="lo" d="M240,184 V206" marker-end="url(#d605d)"/>
<rect class="bxo" x="100" y="208" width="280" height="36" rx="5"/><text x="240" y="231" text-anchor="middle">keep the best (or all correct)</text>
<path class="lo" d="M240,244 V266" marker-end="url(#d605d)"/>
<rect class="bxo" x="150" y="268" width="180" height="28" rx="5"/><text class="s" x="240" y="287" text-anchor="middle">add to the SFT set</text>
<text class="s m" x="20" y="113" text-anchor="start">sample K</text>
</svg>
<figcaption>One prompt, K answers, one verifier: only the survivors become training data.</figcaption>
</figure>

The verifier is the whole ballgame. With a weak verifier you train on confident mistakes,
which is how models learn to sound right while being wrong. This is why STaR keeps only
answers that are actually correct, and why code maths pipelines prefer unit tests and
checkers over a learned judge.

## Verifier filtering

A verifier is any function that scores a candidate. From cheap to strong:

- **Rules and heuristics** — length, format, language, repetition, banned phrases, exact-match
  against a known answer.
- **Outcome reward model (ORM)** — one score for the final answer.
- **Process reward model (PRM)** — a score for every step. Let's Verify Step by Step
  (Lightman et al., 2023) released **PRM800K, 800k step-level human labels**, and its
  process-supervised model solved **78%** of a representative MATH subset, better than
  outcome supervision. Math-Shepherd (Wang et al., 2023) shows you can build process labels
  *without* humans by rolling out continuations from each step with Monte Carlo estimates.
- **Executable checkers** — unit tests, a Python interpreter, a theorem prover, an exact
  answer string. This is the basis of RLVR (RL with verifiable rewards), used by Tülu 3 and
  DeepSeek-R1.

Two failure modes matter:

- **Reward hacking / overoptimization.** A reward model is a proxy. Optimize it too hard and
  the true score gets worse. Gao et al. (2022) measured this scaling law for best-of-n and RL,
  the Goodhart effect in numbers.
- **Verifier blind spots.** If the checker only looks at the final answer, a wrong reasoning
  chain that happens to end right is kept. Process rewards or code execution narrow that gap.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The verifier ladder: a rule check is cheap and narrow, an outcome reward model scores only the final answer, a process reward model scores each step, and an executable checker proves the answer.">
<defs><marker id="d605e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="100" height="44" rx="5"/><text class="s" x="70" y="49" text-anchor="middle">rules</text><text class="s m" x="70" y="65" text-anchor="middle">cheap, narrow</text>
<path class="ln" d="M120,52 H138" marker-end="url(#d605e)"/>
<rect class="bx" x="140" y="30" width="100" height="44" rx="5"/><text class="s" x="190" y="49" text-anchor="middle">ORM</text><text class="s m" x="190" y="65" text-anchor="middle">final answer</text>
<path class="ln" d="M240,52 H258" marker-end="url(#d605e)"/>
<rect class="bx" x="260" y="30" width="100" height="44" rx="5"/><text class="s" x="310" y="49" text-anchor="middle">PRM</text><text class="s m" x="310" y="65" text-anchor="middle">each step</text>
<path class="ln" d="M360,52 H378" marker-end="url(#d605e)"/>
<rect class="bxo" x="380" y="30" width="84" height="44" rx="5"/><text class="s" x="422" y="49" text-anchor="middle">checker</text><text class="s m" x="422" y="65" text-anchor="middle">proves it</text>
<text class="s m" x="20" y="100">more signal, more cost →</text>
<line class="gr" x1="20" y1="116" x2="460" y2="116"/>
<rect class="bxw" x="20" y="132" width="210" height="44" rx="5"/><text class="s" x="125" y="151" text-anchor="middle">proxy too strong</text><text class="s m" x="125" y="167" text-anchor="middle">reward hacking</text>
<rect class="bxo" x="250" y="132" width="210" height="44" rx="5"/><text class="s" x="355" y="151" text-anchor="middle">held-out real eval</text><text class="s m" x="355" y="167" text-anchor="middle">the only honest score</text>
<text class="s m" x="20" y="210">Keep the verifier independent of the generator,</text>
<text class="s m" x="20" y="226">or you are just teaching the model to agree with itself.</text>
</svg>
<figcaption>Stronger verifiers give cleaner data, but a proxy reward optimized too hard turns into reward hacking.</figcaption>
</figure>

## Synthetic data in pretraining

Post-training is the visible use; pretraining is the bigger one.

- **phi-1** (Gunasekar et al., 2023): 6B tokens of "textbook quality" web data plus 1B
  tokens of synthetic textbooks and exercises, 1.3B parameters, 4 days on 8 A100s →
  **50.6% pass@1 on HumanEval** and 55.5% on MBPP. Data quality, not size, did the work.
- **phi-4** (2024): "synthetic data constitutes the bulk of the training data", generated
  with multi-agent prompting, self-revision, and instruction reversal; 14B parameters.
- **Nemotron-4 340B** (NVIDIA, 2024): **over 98%** of the alignment data is synthetically
  generated; they open-sourced the pipeline (prompt generation, response generation,
  quality filtering, preference ranking).
- **UltraChat** (Ding et al., 2023): 1.5M multi-turn dialogues generated without human queries,
  used to train UltraLLaMA.
- **Magpie** (Xu et al., 2024): prompt an aligned model with *only* the chat template up to
  the user slot, and it writes the user query itself. 4M instructions from Llama-3-Instruct,
  300K selected as high quality.
- **LIMA** (Zhou et al., 2023): the counterweight. 1,000 curated examples (~750k tokens) with
  no RLHF got close to ChatGPT-level on human preference. More synthetic tokens is not the
  goal; the goal is the right ones.

The same recipe, then, shows up at every scale: generate, filter, mix.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two ways to grow an instruction set: self-instruct adds new instructions beside the seeds (breadth), evol-instruct rewrites existing instructions into harder versions (depth), and both pass through a filter before training.">
<defs><marker id="d605f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d605g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">breadth vs depth</text>
<rect class="bxo" x="20" y="90" width="110" height="40" rx="5"/><text class="s" x="75" y="115" text-anchor="middle">seed set</text>
<rect class="bxa" x="185" y="40" width="130" height="36" rx="5"/><text class="s" x="250" y="63" text-anchor="middle">new instruction</text>
<rect class="bxa" x="185" y="92" width="130" height="36" rx="5"/><text class="s" x="250" y="115" text-anchor="middle">new instruction</text>
<rect class="bxa" x="185" y="144" width="130" height="36" rx="5"/><text class="s" x="250" y="167" text-anchor="middle">new instruction</text>
<path class="la" d="M130,100 L185,58" marker-end="url(#d605f)"/>
<path class="la" d="M130,110 H185" marker-end="url(#d605f)"/>
<path class="la" d="M130,120 L185,162" marker-end="url(#d605f)"/>
<text class="s ac" x="152" y="86" text-anchor="middle">self-instruct</text>
<rect class="bx" x="360" y="60" width="100" height="100" rx="5"/><text class="s" x="410" y="88" text-anchor="middle">evol-instruct</text>
<text class="s m" x="410" y="106" text-anchor="middle">rewrite:</text>
<text class="s m" x="410" y="122" text-anchor="middle">harder,</text>
<text class="s m" x="410" y="138" text-anchor="middle">deeper</text>
<path class="ln" d="M315,58 H360 V100" marker-end="url(#d605g)"/>
<path class="ln" d="M315,110 H360" marker-end="url(#d605g)"/>
<path class="ln" d="M315,162 H360 V120" marker-end="url(#d605g)"/>
<rect class="bxw" x="140" y="205" width="200" height="34" rx="5"/><text class="s" x="240" y="227" text-anchor="middle">filter: dedupe, validity, difficulty</text>
<path class="ln" d="M250,180 V205" marker-end="url(#d605g)"/>
</svg>
<figcaption>Self-Instruct grows sideways from seeds; Evol-Instruct grows downward by rewriting; both end at a filter.</figcaption>
</figure>

## Model collapse

Model collapse is what happens when the loop closes: a model trains on data from
earlier models, generation after generation, and the distribution it learns drifts
away from the real one.

Shumailov et al. (2023; Nature 2024) name three compounding error sources:

1. **Statistical approximation error** — finite samples. Rare events are not sampled,
   so they vanish. This is the dominant one.
2. **Functional expressivity error** — the model class cannot represent the true distribution.
3. **Functional approximation error** — the learning procedure itself is imperfect.

The observed pattern has two stages: **early collapse**, where the tails of the distribution
disappear, and **late collapse**, where the model converges to a narrow distribution with
little resemblance to the original. In their LLM experiment (OPT-125m fine-tuned on
WikiText-2), the real-data model reaches about 34 mean perplexity from a 115 zero-shot
baseline, and each generation trained on generated text gets worse. Keeping **10% of the
original data** per generation cut the damage to minor degradation.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: over generations the learned distribution loses its tails and narrows to a spike. Right: training only on the newest synthetic data makes error grow, while accumulating real and synthetic data keeps it flat.">
<defs><marker id="d605h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d605i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d605j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">what the model forgets</text>
<line class="gr" x1="20" y1="200" x2="220" y2="200"/>
<path class="ln" d="M26,196 C60,190 70,120 110,120 C150,120 160,190 214,196"/>
<path class="lw dash" d="M50,196 C80,192 88,150 110,150 C132,150 140,192 190,196"/>
<path class="lw" d="M88,196 C100,194 104,168 110,168 C116,168 120,194 152,196"/>
<text class="s m" x="30" y="186">gen 0</text>
<text class="s wa" x="120" y="146">gen 1</text>
<text class="s wa" x="118" y="164">gen 5</text>
<text class="s m" x="20" y="222">the tails go first, then the whole shape</text>
<line class="gr" x1="250" y1="40" x2="250" y2="220"/>
<line class="gr" x1="250" y1="220" x2="460" y2="220"/>
<path class="lw" d="M256,200 C300,198 340,150 400,90 L452,60" marker-end="url(#d605i)"/>
<path class="lo" d="M256,200 C310,194 360,190 452,188" marker-end="url(#d605j)"/>
<text class="s wa" x="360" y="96">replace</text>
<text class="s ok" x="360" y="180">accumulate</text>
<text class="s m" x="252" y="34">error</text>
<text class="s m" x="400" y="240">generations</text>
<text class="s m" x="20" y="256">Fix: keep the real data in the pool</text>
<text class="s m" x="20" y="272">and add each generation on top,</text>
<text class="s m" x="20" y="288">instead of replacing it.</text>
</svg>
<figcaption>Recursive training narrows the distribution; accumulating real data instead of replacing it keeps the error bounded.</figcaption>
</figure>

The fixes and the counter-fixes:

- **Accumulate, don't replace.** Gerstgrasser et al. (2024) show that if each generation's
  data is added to a growing pool (including the real data), collapse is avoided; the test
  error has a finite upper bound independent of the number of iterations. If new data
  *replaces* old data, it collapses.
- **But a little synthetic data can still hurt.** Dohmatob et al. (2024) find that under
  scaling-law analysis, even 1% synthetic data can cause a strong collapse: more data stops
  helping, and bigger models can amplify it.
- **Autophagy.** Alemohammad et al. (2023) call the self-consuming loop MAD
  (Model Autophagy Disorder): without enough fresh real data, quality (precision) or
  diversity (recall) degrades each generation.

So "model collapse" is not a single verdict. It depends on the mixture (how much real
data stays), the accumulation policy, and the sampler. The practical lesson is stable:
**keep real data, keep it in the pool, and measure on a held-out real set.**

## The recipe, in practice

1. **Start from real seeds.** A few hundred good instructions beat zero.
2. **Generate wide.** Many candidates per prompt, high temperature, several prompts.
3. **Filter hard.** Rules first (format, language, length, repetition), then a verifier
   (checker, reward model, PRM), then dedupe (exact and near-duplicate).
4. **Decontaminate.** Remove benchmark test items or you are measuring memorization.
5. **Mix, don't replace.** Keep a real-data floor; add synthetic data on top; watch the ratio.
6. **Evaluate on real held-out tasks**, not on the synthetic distribution. If the score
   goes down while the verifier score goes up, you have reward hacking.

## Sources

- Wang et al., *Self-Instruct*, arXiv:2212.10560 (ACL 2023) — https://arxiv.org/abs/2212.10560
- Xu et al., *WizardLM / Evol-Instruct*, arXiv:2304.12244 (ICLR 2024) — https://arxiv.org/abs/2304.12244
- Luo et al., *WizardCoder*, arXiv:2306.08568 (ICLR 2024) — https://arxiv.org/abs/2306.08568
- Zelikman et al., *STaR: Bootstrapping Reasoning With Reasoning*, arXiv:2203.14465 — https://arxiv.org/abs/2203.14465
- Touvron et al., *Llama 2*, arXiv:2307.09288 — https://arxiv.org/abs/2307.09288
- Meta Llama Team, *The Llama 3 Herd of Models*, arXiv:2407.21783 — https://arxiv.org/abs/2407.21783
- DeepSeek-AI, *DeepSeek-R1*, arXiv:2501.12948 (Nature 2025) — https://arxiv.org/abs/2501.12948
- Abdin et al., *Phi-4 Technical Report*, arXiv:2412.08905 — https://arxiv.org/abs/2412.08905
- Gunasekar et al., *Textbooks Are All You Need* (phi-1), arXiv:2306.11644 — https://arxiv.org/abs/2306.11644
- Lightman et al., *Let's Verify Step by Step*, arXiv:2305.20050 — https://arxiv.org/abs/2305.20050
- Wang et al., *Math-Shepherd*, arXiv:2312.08935 — https://arxiv.org/abs/2312.08935
- Gao, Schulman & Hilton, *Scaling Laws for Reward Model Overoptimization*, arXiv:2210.10760 — https://arxiv.org/abs/2210.10760
- Lambert et al., *Tülu 3*, arXiv:2411.15124 — https://arxiv.org/abs/2411.15124
- Shumailov et al., *The Curse of Recursion*, arXiv:2305.17493; Nature 631, 755–759 (2024) — https://www.nature.com/articles/s41586-024-07566-y
- Gerstgrasser et al., *Is Model Collapse Inevitable?*, arXiv:2404.01413 — https://arxiv.org/abs/2404.01413
- Dohmatob et al., *Strong Model Collapse*, arXiv:2410.04840 — https://arxiv.org/abs/2410.04840
- Alemohammad et al., *Self-Consuming Generative Models Go MAD*, arXiv:2307.01850 — https://arxiv.org/abs/2307.01850
- Villalobos et al., *Will we run out of data?*, arXiv:2211.04325 — https://arxiv.org/abs/2211.04325
- Ding et al., *UltraChat*, arXiv:2305.14233 — https://arxiv.org/abs/2305.14233
- Xu et al., *Magpie*, arXiv:2406.08464 — https://arxiv.org/abs/2406.08464
- Zhou et al., *LIMA: Less Is More for Alignment*, arXiv:2305.11206 — https://arxiv.org/abs/2305.11206
- Yuan et al., *Self-Rewarding Language Models*, arXiv:2401.10020 — https://arxiv.org/abs/2401.10020
- Bai et al., *Constitutional AI*, arXiv:2212.08073 — https://arxiv.org/abs/2212.08073
- NVIDIA, *Nemotron-4 340B Technical Report*, arXiv:2406.11704 — https://arxiv.org/abs/2406.11704
- Microsoft, *Phi-3 Technical Report*, arXiv:2404.14219 — https://arxiv.org/abs/2404.14219
- Taori et al., *Stanford Alpaca* (52k self-instruct data) — https://github.com/tatsu-lab/stanford_alpaca
