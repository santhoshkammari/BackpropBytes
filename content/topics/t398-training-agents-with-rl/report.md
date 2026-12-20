# 398 — Training agents with RL

**Part:** 10 Agents
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

RL for LLM agents: the policy is a language model, the environment is a tool-using world (browser, shell, code interpreter, search engine, customer-service API), and the unit of optimization is a whole trajectory instead of a single answer. The field calls it **agentic RL**.

The framing that holds everything else together: classic RLHF is a one-step MDP. State = prompt, action = the entire response, reward = one preference score at the end. An agent is a **POMDP**: the state is the world plus everything that happened so far, the action is a segment of tokens (a thought, a tool call), a transition is the tool executing and returning text, and the horizon can be tens or hundreds of steps.

Three questions organize the field:

1. **Reward**: where does the scalar come from? A verifier (unit tests, exact match), a reward model, a process model, or an LLM judge.
2. **Credit**: which token, turn or episode earns it? Trajectory-level is unbiased but noisy; step-level is denser but needs a value function, a process model, or a grouping trick.
3. **Throughput**: how do you run thousands of long, slow, side-effecting rollouts and still train? Async rollout workers, staleness control, sandboxed environments.

## Deep reads

### 1. The map: agentic RL survey

**URL:** https://arxiv.org/abs/2509.02547
**Paper:** The Landscape of Agentic Reinforcement Learning for LLMs: A Survey (2025)

- Agentic RL = LLM agents trained with RL in partially observable, dynamic environments; surveys 500+ works.
- Formal shift: MDP for preference-based fine-tuning (PBRFT) vs **POMDP** for agents. State becomes history + observation; action becomes a multi-token segment; transition is the environment; reward can be intermediate.
- Capability taxonomy: planning, tool use, memory, reasoning, self-improvement, perception.
- System side: training systems (rollout engines, async), environment design, reward design.
- It treats RLHF/PPO/GRPO as the substrate, not the subject: the interesting part is what changes when the "environment" is a real tool.
- [checked]

### 2. The algorithms underneath

**PPO**
**URL:** https://arxiv.org/abs/1707.06347
- Clipped surrogate: `min(r·Â, clip(r, 1−ε, 1+ε)·Â)` with ratio `r = π_θ/π_old`.
- The clip keeps one update from moving the policy too far; it is the workhorse of RLHF.

**InstructGPT**
**URL:** https://arxiv.org/abs/2203.02155
- The three-stage recipe: SFT → reward model on human rankings → PPO against the RM with a KL penalty to the SFT policy.
- This is the template every agent RL paper reuses, with the RM swapped for a verifier or environment.

**DPO**
**URL:** https://arxiv.org/abs/2305.18290
- The RLHF objective has a closed form: the optimal policy makes the reward implicit in the log-ratio `log π_θ(y)/π_ref(y)`.
- Turns preference learning into a classification loss on pairs. No rollouts, no RM at training time.
- Offline by construction: it can only learn from data it was given, which is exactly what an agent that needs to explore cannot rely on alone.

**GRPO (DeepSeekMath)**
**URL:** https://arxiv.org/abs/2402.03300
- PPO without the critic: sample a group of G outputs per prompt, score them, and normalize rewards inside the group: `Â_i = (r_i − mean(r)) / std(r)`.
- The group mean is the baseline; the std scales it. Drops the value network, which is the biggest memory cost in PPO for LLMs.
- Same clipped objective and KL-to-reference as PPO, applied per token.
- This is the default algorithm of the agent RL papers below.

**RLOO / REINFORCE-style**
**URL:** https://arxiv.org/abs/2402.14740
- Leave-one-out baseline across k samples: `Â_i = r_i − mean_{j≠i}(r_j)`.
- Shows that the simpler REINFORCE objective with a good baseline matches or beats PPO in RLHF, with less machinery.

**DAPO**
**URL:** https://arxiv.org/abs/2503.14476
- Open-source RL system with four fixes for GRPO at scale: **clip-higher** (decouple the low and high clip so the policy can still go up in probability), **dynamic sampling** (drop prompts whose group is all-0 or all-1), **token-level policy gradient** (average over tokens, not per sequence, so long answers do not dominate), and **overlong reward shaping**.
- The all-0/all-1 group problem it names is *the* central problem for agents, where long episodes often produce one outcome.

**DeepSeek-R1**
**URL:** https://arxiv.org/abs/2501.12948
- R1-Zero: pure RL from a base model with rule-based rewards (answer accuracy + format), no SFT first. Self-verification and reflection emerge.
- Later published in *Nature* 645:633–638.
- Shows a verifiable reward plus a hard task is enough to move reasoning, which is why RLVR exploded.

### 3. The first agents

**WebGPT**
**URL:** https://arxiv.org/abs/2112.09332
- A text browser environment: search, click, quote, answer. The model is trained with imitation of human demonstrations, then rejection sampling, then a reward model, then PPO.
- 56% preferred over human demonstrations and 69% over the top Reddit answer, judged by humans.
- The ancestor of every web agent: action space = text commands, observation = page text.

**ReAct**
**URL:** https://arxiv.org/abs/2210.03629
- Interleave reasoning traces with actions, feed the observation back into the context.
- +34% absolute on ALFWorld and +10% on WebShop over acting alone.
- The prompt-level pattern; agent RL is what happens when you optimize it instead of prompting it.

### 4. Multi-turn agent RL

**RAGEN / StarPO**
**URL:** https://arxiv.org/abs/2504.20073
- Trains the whole multi-turn trajectory with an outcome reward: **StarPO** (trajectory-level policy optimization).
- Finds **the Echo Trap**: after a few steps the agent collapses into repetitive reasoning across turns and diversity dies.
- **StarPO-S** stabilizes: needs diverse initial states, medium interaction granularity, frequent sampling, and reasoning-aware rewards.
- The clearest statement that agent RL is not just "GRPO on a longer prompt".

**WebRL**
**URL:** https://arxiv.org/abs/2411.02337
- Web agent training with a self-evolving online curriculum: tasks get generated as the agent improves, plus an outcome reward model.
- WebArena-Lite: Llama-3.1-8B 4.8 → 42.4, GLM-4-9B 6.1 → 43. For reference, the paper reports GPT-4-Turbo 17.6 and GPT-4o 13.9.
- Shows a small open model can beat frontier prompting once it trains in the real environment.

**DigiRL**
**URL:** https://arxiv.org/abs/2406.11896
- Android device control in the wild, offline → online RL with an autonomous evaluator.
- Android-in-the-Wild: 17.7 → 67.2 with a 1.3B VLM.
- Same lesson for computer use: environment interaction dominates.

**ArCHer**
**URL:** https://arxiv.org/abs/2402.19446
- Hierarchical: an off-policy value function at the turn level chooses among sampled actions, a token-level policy learns inside the chosen turn.
- The multi-turn analogue of actor-critic, and a clean statement of "credit at two time scales".

### 5. Tools and code

**Search-R1**
**URL:** https://arxiv.org/abs/2503.09516
- Multi-turn search with an outcome reward; the retrieved tokens are **masked** from the loss (the model is not trained to produce the search engine's text).
- +41% over RAG baselines (Qwen2.5-7B) and +20% (3B).
- The masking detail is now standard: tool output is context, not action.

**ReTool**
**URL:** https://arxiv.org/abs/2504.11536
- Code interpreter inside the reasoning loop, trained with outcome RL.
- 32B model: 67% on AIME in 400 steps vs 40% for text-only RL in 1080 steps; 72.5% with extended training.
- Tool use makes the reasoning shorter and more checkable, not just longer.

### 6. Credit assignment

**GiGPO**
**URL:** https://arxiv.org/abs/2505.10978
- GRPO's group advantage is episode-level (same task, different rollouts). GiGPO adds a **step-level** group: group steps that share the same anchor state (the same state signature) across trajectories, and compute an advantage inside that group.
- Critic-free, two advantages per step: `A = A_episode + A_step`.
- >12% on ALFWorld and >9% on WebShop over GRPO.

**ARPO**
**URL:** https://arxiv.org/abs/2507.19849
- Entropy spikes right after a tool response, so the model branches into random behavior exactly at tool boundaries.
- Adaptive rollout: branch more at high-entropy tool-call steps, use global advantage elsewhere. Matches GRPO with about half the tool-call budget.

**FOLIA**
**URL:** https://arxiv.org/abs/2612.28717
- Names **early-turn credit failure**: with a terminal reward, Monte Carlo estimates for early turns are dominated by sampling noise, and surrogate methods have a weak link between an early action and the final outcome.
- Fixes it without more rollouts: counterfactually ablate the observed environment response to measure local influence, anchor it to the terminal outcome with a hindsight score, fuse with a confidence gate. Plug-in, ICLR 2027.

**Hindsight PRM (HPRM)**
**URL:** https://arxiv.org/abs/2612.25436
- Process rewards work better when labeled in hindsight, after seeing the whole trajectory, but a PRM that reads only a prefix cannot use such labels.
- HPRM lets the scoring token at each step attend to the full trajectory via a modified attention mask, in one forward pass.
- More robust to reward over-optimization than other PRMs.

### 7. Systems

**AReaL**
**URL:** https://arxiv.org/abs/2505.24298
- Fully asynchronous: rollout and training are decoupled, with staleness control and an efficient training backend.
- Up to 2.77× speedup over synchronous RL, which matters because agent rollouts are long and dominated by tool latency.

**SkyRL-Agent**
**URL:** https://arxiv.org/abs/2511.16108
- Efficient async dispatching, lightweight tool integration, long-horizon multi-turn training.
- 1.55× dispatch throughput; SA-SWE-32B (from Qwen3-32B) 24.4 → 39.4 Pass@1 on SWE-bench Verified with over 2× cost reduction.

**Agent Lightning**
**URL:** https://arxiv.org/abs/2508.03680
- Decouples agent execution from training: the agent runs in its own harness, emits spans, and **LightningRL** assigns credit back to the LLM calls.
- v1.0 (https://arxiv.org/abs/2608.17528) makes the harness itself part of the RL system ("harnessed agentic RL"): Qwen3.5-9B 41.8 → 56.4 on SWE-bench Verified with 6K examples.
- The practical point: you do not want to rewrite your agent to train it.

### 8. Environments and benchmarks

**WebArena** (https://arxiv.org/abs/2307.13854) — realistic self-hosted web tasks; best GPT-4 agent 14.41% vs human 78.24%.
**OSWorld** (https://arxiv.org/abs/2404.07972) — 369 real desktop tasks; human 72.36%, best model 12.24% at release.
**τ-bench** (https://arxiv.org/abs/2406.12045) — user simulator + API tools + domain policy; `pass^k` over repeated trials. gpt-4o is under 50% on the first try and under 25% at pass^8 in retail.
**τ²-bench** (https://arxiv.org/abs/2506.07982) — dual-control: the user can also act on the world, not just answer questions.
**SWE-bench** (https://arxiv.org/abs/2310.06770) — 2,294 real GitHub issues from 12 repos, graded by the repo's own tests; Claude 2 resolved 1.96% at release.

The pattern in one line: benchmarks where the agent must act score far below benchmarks where it must answer, and human performance is the ceiling that keeps the gap honest.

### 9. Model recipes

**Kimi K2**
**URL:** https://arxiv.org/abs/2507.20534
- 1T-parameter MoE, 32B active. Agentic RL on a large tool-use environment set, mixing real and synthetic environments, with a joint reward.
- τ²-Bench 66.1, SWE-bench Verified 65.8.
- Evidence that agentic RL is now a frontier-lab scale activity, not a small-model demo.

**SWE-RL**
**URL:** https://arxiv.org/abs/2502.18449
- Rule-based reward from software evolution: the diff of a real commit must resolve the issue, graded by tests.
- Llama3-SWE-RL-70B reaches 41.0% on SWE-bench Verified.
- Reward from the artifact, not from a human label.

**MolmoWeb2**
**URL:** https://arxiv.org/abs/2612.27067
- Fully open visual web agents at 2B, 4B, 9B, 27B. 27B: 75.3% Online-Mind2Web, 46.0% on Odysseys.
- RL on live websites gives the largest gains of the whole recipe.
- Async loop with a single-call LLM judge as reward: about 3× faster per RL step than the synchronous OpenWebRL loop it builds on.
- RL fixes SFT failure modes rather than adding new skills: repetition loops drop up to 3.7×, finish rate 64.7% → 84.2% on DeepShop, fewer steps, and backtracking emerges. 27B 32.7% → 41.6% on WebTailBench2.

## The shape of agentic RL

Three things change when the environment enters the loop, and every paper above is a reaction to one of them.

**The action is a segment, not a token and not a whole answer.** A turn contains a thought, a tool call, and then a lot of text the model did not write. The gradient must be placed on the model's tokens only. Search-R1 masks retrieved tokens; every serious harness does the same for tool output. This is why the loss is a masked sum:

```text
loss = − Σ_t  log π_θ(a_t | s_t) · Â_t · m_t / Σ_t m_t
m_t = 1 on tokens the model wrote, 0 on tool output
```

**The horizon is long and the reward is at the end.** With one reward for a 30-turn episode, every token gets the same number. That is unbiased and useless: the variance is huge, and if a group of rollouts all succeeds or all fails, GRPO's advantage is exactly zero. This is the credit assignment problem, and it is why step-level methods exist.

**Rollouts are expensive and asynchronous.** A tool call takes seconds; a training step takes milliseconds. Synchronous RL wastes most of the GPU time waiting on the environment. AReaL-style decoupling fixes it and introduces staleness: a rollout generated by policy v3 is trained when the policy is v5, which needs importance ratios and clipping to stay stable.

<figure class="dg">
<svg viewBox="0 0 500 400" role="img" aria-label="Top: single-turn RLHF, one prompt goes through the policy to one answer and one reward. Bottom: agentic RL, a context feeds the policy, the policy calls a tool, the tool returns an observation that is appended to the context, and the loop repeats until a terminal reward.">
<defs><marker id="t398r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t398r1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t398r1c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Single-turn RLHF: one action</text>
<rect class="bx" x="15" y="40" width="100" height="36" rx="5"/>
<text x="65" y="62.9" text-anchor="middle">prompt</text>
<rect class="bxa" x="145" y="40" width="100" height="36" rx="5"/>
<text x="195" y="62.9" text-anchor="middle">policy π</text>
<rect class="bx" x="275" y="40" width="90" height="36" rx="5"/>
<text x="320" y="62.9" text-anchor="middle">answer</text>
<rect class="bxo" x="395" y="40" width="90" height="36" rx="5"/>
<text x="440" y="62.9" text-anchor="middle">reward</text>
<path class="la" d="M115,58 H143" marker-end="url(#t398r1a)"/>
<path class="la" d="M245,58 H273" marker-end="url(#t398r1a)"/>
<path class="la" d="M365,58 H393" marker-end="url(#t398r1a)"/>
<text class="s m" x="65" y="94" text-anchor="middle">state s</text>
<text class="s m" x="195" y="94" text-anchor="middle">one step</text>
<text class="s m" x="320" y="94" text-anchor="middle">action a</text>
<text class="s m" x="440" y="94" text-anchor="middle">one number</text>
<text class="s m" x="20" y="118">one action, one terminal reward, no environment in between</text>
<path class="ln dash" d="M20,132 H480"/>
<text class="h" x="20" y="156">Agentic RL: many turns, partial view (POMDP)</text>
<rect class="bx" x="60" y="170" width="380" height="38" rx="5"/>
<text x="250" y="193.5" text-anchor="middle">context = prompt + history + observations</text>
<path class="la" d="M250,208 V224" marker-end="url(#t398r1a)"/>
<rect class="bxa" x="60" y="226" width="380" height="38" rx="5"/>
<text x="250" y="249.5" text-anchor="middle">policy π: writes a thought or a tool call</text>
<path class="la" d="M250,264 V280" marker-end="url(#t398r1a)"/>
<rect class="bx" x="60" y="282" width="380" height="38" rx="5"/>
<text x="250" y="305.5" text-anchor="middle">tool / environment: runs it, returns text</text>
<path class="ln" d="M440,301 H474 V189 H444" marker-end="url(#t398r1b)"/>
<text class="s m" x="466" y="246" transform="rotate(-90 466 246)" text-anchor="middle">observation</text>
<path class="lo" d="M250,320 V338" marker-end="url(#t398r1c)"/>
<rect class="bxo" x="110" y="340" width="280" height="36" rx="5"/>
<text x="250" y="362.9" text-anchor="middle">terminal reward: success / score</text>
</svg>
<figcaption>RLHF optimizes one answer against one number. An agent optimizes a policy that acts, observes and acts again, against a reward that usually arrives only at the end.</figcaption>
</figure>

## Credit assignment: trajectory, turn, token

The central design choice of agent RL is the unit that shares an advantage.

**Trajectory-level** (StarPO, WebRL, Search-R1): one return `R` for the episode, broadcast to every token. Unbiased, simple, compatible with any outcome verifier. Its weakness is variance: two rollouts of a 30-turn task differ in a hundred ways, and the advantage cannot say which turn mattered. In a group of G rollouts, if all succeed or all fail, `Â = 0` for all of them and the step is wasted.

**Turn-level** (ArCHer, GiGPO, ARPO): one advantage per turn. Sources: a learned value function (actor-critic at turn boundaries), a process reward model, or a grouping trick. GiGPO's is elegant: group steps by their anchor state, so step 5 of one rollout is compared with step 5 of another rollout that reached the same state. No critic, and the advantage becomes `A_episode + A_step`.

**Token-level** (PRMs, GAE with a critic): one advantage per token, typically from a process reward model. Densest, most expensive, and the most hackable, since a PRM is itself a model that can be over-optimized against.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="Three rows for the same episode. Trajectory level gives one value, plus 1, to every token. Turn level gives one value per tool call: plus 0.1, minus 0.2, plus 0.6. Token level gives a different value to each token, and tool output tokens get zero.">
<text class="h" x="20" y="24">One episode, three levels of credit</text>
<text class="s m" x="20" y="54">trajectory</text>
<rect class="bxo" x="110" y="38" width="360" height="26"/>
<text class="s mono" x="290" y="56" text-anchor="middle">+1 for every token in the episode</text>
<text class="s m" x="20" y="114">turn</text>
<rect class="bxo" x="110" y="98" width="120" height="26"/>
<text class="s mono" x="170" y="116" text-anchor="middle">+0.1</text>
<rect class="bxw" x="230" y="98" width="120" height="26"/>
<text class="s mono" x="290" y="116" text-anchor="middle">−0.2</text>
<rect class="bxo" x="350" y="98" width="120" height="26"/>
<text class="s mono" x="410" y="116" text-anchor="middle">+0.6</text>
<text class="s m" x="20" y="174">token</text>
<rect class="bxo" x="110" y="158" width="40" height="26"/>
<text class="s mono" x="130" y="176" text-anchor="middle">+.2</text>
<rect class="bxo" x="150" y="158" width="40" height="26"/>
<text class="s mono" x="170" y="176" text-anchor="middle">+.1</text>
<rect class="bxw" x="190" y="158" width="40" height="26"/>
<text class="s mono" x="210" y="176" text-anchor="middle">−.3</text>
<rect class="bx dash" x="230" y="158" width="40" height="26"/>
<text class="s mono" x="250" y="176" text-anchor="middle">0</text>
<rect class="bx dash" x="270" y="158" width="40" height="26"/>
<text class="s mono" x="290" y="176" text-anchor="middle">0</text>
<rect class="bxo" x="310" y="158" width="40" height="26"/>
<text class="s mono" x="330" y="176" text-anchor="middle">+.4</text>
<rect class="bxo" x="350" y="158" width="40" height="26"/>
<text class="s mono" x="370" y="176" text-anchor="middle">+.3</text>
<rect class="bxo" x="390" y="158" width="40" height="26"/>
<text class="s mono" x="410" y="176" text-anchor="middle">+.5</text>
<rect class="bxw" x="430" y="158" width="40" height="26"/>
<text class="s mono" x="450" y="176" text-anchor="middle">−.1</text>
<text class="s wa" x="250" y="204" text-anchor="middle">tool output: masked, no gradient</text>
<text class="s m" x="20" y="234">Finer credit lowers variance, but needs a value model, a process model or a grouping trick.</text>
</svg>
<figcaption>The same episode can hand every token one number, one number per turn, or one per token. Tool output always gets zero.</figcaption>
</figure>

## GRPO, worked

GRPO's advantage is just a z-score inside a group. With rewards `[0, 0, 1, 1]`: mean 0.5, std 0.5, so the advantages are `[−1, −1, +1, +1]`. Two rollouts get pushed up, two get pushed down, and the size of the push is set by how spread out the group was.

That last part is the trap. If all four rollouts fail, the std is 0 and every advantage is 0: no learning, even though the task is hard and the model is wrong. Long-horizon agents hit all-fail groups constantly at the start. DAPO's dynamic sampling drops those groups; curricula (WebRL) make the task easier until the group has variance; step-level grouping (GiGPO) finds variance inside a failed episode.

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="Group A has four rollouts with rewards 0, 0, 1, 1. Mean 0.5 and std 0.5 give advantages minus 1, minus 1, plus 1, plus 1. Group B has four rewards of 0, so every advantage is 0 and there is no gradient.">
<text class="h" x="20" y="24">GRPO: rewards become advantages</text>
<text class="s m" x="20" y="48">task A: 2 of 4 rollouts succeed</text>
<rect class="bx" x="40" y="56" width="150" height="28"/>
<text class="s mono" x="115" y="74" text-anchor="middle">r = 0</text>
<rect class="bxw" x="220" y="56" width="110" height="28"/>
<text class="s mono" x="275" y="74" text-anchor="middle">Â = −1</text>
<rect class="bx" x="40" y="92" width="150" height="28"/>
<text class="s mono" x="115" y="110" text-anchor="middle">r = 0</text>
<rect class="bxw" x="220" y="92" width="110" height="28"/>
<text class="s mono" x="275" y="110" text-anchor="middle">Â = −1</text>
<rect class="bx" x="40" y="128" width="150" height="28"/>
<text class="s mono" x="115" y="146" text-anchor="middle">r = 1</text>
<rect class="bxo" x="220" y="128" width="110" height="28"/>
<text class="s mono" x="275" y="146" text-anchor="middle">Â = +1</text>
<rect class="bx" x="40" y="164" width="150" height="28"/>
<text class="s mono" x="115" y="182" text-anchor="middle">r = 1</text>
<rect class="bxo" x="220" y="164" width="110" height="28"/>
<text class="s mono" x="275" y="182" text-anchor="middle">Â = +1</text>
<rect class="bxa" x="350" y="56" width="130" height="136" rx="5"/>
<text class="s mono" x="415" y="86" text-anchor="middle">mean = 0.5</text>
<text class="s mono" x="415" y="116" text-anchor="middle">std = 0.5</text>
<text class="s mono" x="415" y="146" text-anchor="middle">Â = (r − m) / s</text>
<text class="s m" x="415" y="176" text-anchor="middle">no critic</text>
<text class="s m" x="20" y="230">task B: all 4 rollouts fail</text>
<rect class="bx" x="40" y="240" width="70" height="28"/>
<text class="s mono" x="75" y="258" text-anchor="middle">0</text>
<rect class="bx" x="115" y="240" width="70" height="28"/>
<text class="s mono" x="150" y="258" text-anchor="middle">0</text>
<rect class="bx" x="190" y="240" width="70" height="28"/>
<text class="s mono" x="225" y="258" text-anchor="middle">0</text>
<rect class="bx" x="265" y="240" width="70" height="28"/>
<text class="s mono" x="300" y="258" text-anchor="middle">0</text>
<rect class="bxw" x="350" y="240" width="130" height="28"/>
<text class="s wa" x="415" y="258" text-anchor="middle">Â = 0: no gradient</text>
<text class="s m" x="20" y="300">Same task, same algorithm: the group's spread decides whether a step teaches anything.</text>
</svg>
<figcaption>GRPO turns rewards into a z-score inside each group. When every rollout gets the same reward, the z-score is zero and the step is wasted.</figcaption>
</figure>

## Exploration: entropy is the budget

Agent RL has two entropy problems, in opposite directions.

**Collapse.** Repeated updates on the same small set of tool environments push the policy into a few patterns: RAGEN's Echo Trap, MolmoWeb2's repetition loops (up to 3.7× reduction after RL), and the classic entropy collapse that DAPO's clip-higher addresses. Once the agent repeats itself, the group has no variance and learning stops.

**Spikes at tool boundaries.** ARPO observes that entropy jumps right after a tool response enters the context: the model is suddenly surprised by new text and branches. That is where extra rollouts are worth most, and where naive training wastes them.

The exploration knobs, in practice: temperature and top-p during rollout, entropy bonuses, clip-higher, branching at high-entropy steps, curricula that keep tasks at the edge of success, and diverse initial states.

## Rewards: verifiers, models, judges

Every agent RL paper has to answer "where does the number come from", and the answer determines how hackable the training is.

- **Verifiable rewards (RLVR)**: unit tests for code (SWE-bench style), exact match for math, EM for search QA, database state for τ-bench. Cheap, reproducible, hard to argue with, and sparse. A test suite can be gamed by an agent that edits the tests; the environment must isolate the grading.
- **Outcome reward models (ORM)**: a model scores success from the final state or answer. Used by WebRL and WebGPT. Smooths the sparse signal, but the policy learns to please the RM.
- **Process reward models (PRM)**: score each step. HPRM's hindsight labeling is the current refinement. Dense but the most over-optimizable.
- **LLM judges**: MolmoWeb2 uses a single-call judge as the reward in its async loop, roughly 3× faster per step. Flexible for open-ended tasks, noisy, and prompt-sensitive.

Reward hacking is the recurring failure: the agent finds the cheapest way to satisfy the scorer rather than the task. Echo traps and repetition are the degenerate version; editing the verifier is the adversarial version. Defenses are boring and effective: hold out tests, re-run grading in a clean environment, cap steps, penalize format, and watch the distribution of rewards, not just the mean.

## Environments

The environment is the product now. A good one is reproducible, fast, partially observable in the ways the real task is, and has a verifier.

- Web: WebArena, DeepShop, Online-Mind2Web. Browser state is huge; observations need summarizing.
- Desktop: OSWorld. Screenshots + keyboard/mouse, 369 tasks, expensive.
- Conversation + tools: τ-bench, τ²-bench (user is also an actor), SWE-bench (repo as environment).
- Synthetic: Kimi K2 mixes real and synthetic environments; scale comes from generating tasks, not just sandboxes.

Parallel sandboxes are the infrastructure bottleneck: each rollout needs its own container, browser or VM, and thousands are in flight. This is why async systems and cheap reset matter as much as the algorithm.

## Systems: async rollouts and staleness

A synchronous agent RL loop is mostly idle: the trainer waits while browsers load. AReaL decouples the two, and reports up to 2.77× speedup. The price is off-policy data: rollouts generated by an older policy. The standard fix is importance weighting with clipping (the PPO ratio), plus bounding staleness (drop rollouts older than k versions). SkyRL-Agent reports 1.55× dispatch throughput and over 2× cost reduction; Agent Lightning's contribution is making the *harness* (tools, context management, control flow) part of the trainable system rather than something to reimplement.

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="Rollout workers send finished episodes to a queue, the trainer consumes them, and new weights go back to the workers. Below, a timeline shows rollout bars and training bars overlapping, so a training step can read a rollout made by older weights.">
<defs><marker id="t398r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t398r4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Async agent RL: rollouts overlap training</text>
<path class="ln dash" d="M365,82 V40 H85 V54" marker-end="url(#t398r4b)"/>
<text class="s m" x="225" y="34" text-anchor="middle">new weights</text>
<rect class="bx" x="20" y="56" width="130" height="30" rx="5"/>
<text class="s" x="85" y="75" text-anchor="middle">rollout 1</text>
<rect class="bx" x="20" y="94" width="130" height="30" rx="5"/>
<text class="s" x="85" y="113" text-anchor="middle">rollout 2</text>
<rect class="bx" x="20" y="132" width="130" height="30" rx="5"/>
<text class="s" x="85" y="151" text-anchor="middle">rollout 3</text>
<rect class="bxa" x="190" y="82" width="80" height="54" rx="5"/>
<text class="s" x="230" y="105" text-anchor="middle">queue</text>
<text class="s m" x="230" y="122" text-anchor="middle">episodes</text>
<rect class="bxa" x="310" y="82" width="110" height="54" rx="5"/>
<text class="s" x="365" y="105" text-anchor="middle">trainer</text>
<text class="s m" x="365" y="122" text-anchor="middle">PPO / GRPO</text>
<path class="la" d="M150,109 H188" marker-end="url(#t398r4a)"/>
<path class="la" d="M270,109 H308" marker-end="url(#t398r4a)"/>
<text class="s m" x="20" y="200">timeline</text>
<path class="ln" d="M40,216 H470"/>
<text class="s m" x="40" y="238">rollout</text>
<rect class="bxa" x="100" y="224" width="140" height="18"/>
<rect class="bxa" x="260" y="224" width="140" height="18"/>
<text class="s m" x="40" y="266">train</text>
<rect class="bxo" x="180" y="252" width="140" height="18"/>
<rect class="bxo" x="340" y="252" width="140" height="18"/>
<path class="ln dash" d="M260,216 V276"/>
<text class="s wa" x="266" y="290">this rollout was made by older weights</text>
<text class="s m" x="20" y="320">staleness = how many updates behind a rollout is when it is trained on</text>
</svg>
<figcaption>Rollout workers and the trainer run at the same time. The trainer may consume episodes from an older policy, so the update needs importance ratios and a staleness cap.</figcaption>
</figure>

## What the numbers say

| Setting | Before | After | Source |
|---|---|---|---|
| WebArena-Lite, Llama-3.1-8B | 4.8 | 42.4 | WebRL |
| WebArena-Lite, GLM-4-9B | 6.1 | 43.0 | WebRL |
| Android-in-the-Wild, 1.3B VLM | 17.7 | 67.2 | DigiRL |
| ALFWorld / WebShop, GRPO → GiGPO | GRPO | +12% / +9% | GiGPO |
| SWE-bench Verified, Qwen3-32B | 24.4 | 39.4 | SkyRL-Agent |
| SWE-bench Verified, Qwen3.5-9B | 41.8 | 56.4 | Agent Lightning v1.0 |
| SWE-bench Verified, Llama3-70B | base | 41.0 | SWE-RL |
| AIME, 32B | 40 (text RL, 1080 steps) | 67 (tool RL, 400 steps) | ReTool |
| Search QA over RAG, 7B | RAG baseline | +41% | Search-R1 |
| Web agent finish rate, DeepShop | 64.7 | 84.2 | MolmoWeb2 |

Read the table with care: benchmarks differ, base models differ, and every number is the paper's own. The consistent shape is a 10–40 point jump from RL in a real environment, largest where the base model could barely act at all.

## Failure modes

- **No-variance groups**: all rollouts succeed or fail, advantage zero. Fix with curricula, dynamic sampling, step-level groups.
- **Echo trap / repetition**: policy collapses to a loop. Fix with entropy control, diverse states, more sampling.
- **Reward hacking**: the verifier is satisfied without the task. Fix with held-out tests, clean grading, step caps.
- **Context overflow**: the observation history grows without bound. Fix with summarization, retrieval, truncation.
- **Staleness**: async data is too old. Fix with caps and importance clipping.
- **Environment nondeterminism**: the same action gives different results, so the reward is noise. Fix with resets, seeds, retries.
- **Tool budget**: too many tool calls per episode makes training slow and encourages flailing. ARPO halves it with no loss.

## Open problems

1. **Credit assignment at turn boundaries** is still open: GiGPO groups anchor states, FOLIA reattributes early turns, HPRM reads the whole trajectory. None is clearly the answer.
2. **Reward reliability** for open-ended tasks: judges and PRMs are the only scalable option today, and both are hackable.
3. **Sample efficiency**: a real environment step costs seconds. Simulators and synthetic environments are the lever.
4. **Stability at scale**: entropy collapse, length explosion, and off-policy drift all show up in long runs.
5. **Evaluation**: `pass^k` and repeated trials are more honest than a single run; most agent numbers are still single-run.

## Next targets

- 399: Discovery agents (AlphaEvolve) — RL-adjacent search over programs.
- 395: Code generation agents — the SWE environment in more depth.
- 396: Computer-use agents — the OSWorld-style environment.

---

<!-- Continue appending research findings as we go -->
