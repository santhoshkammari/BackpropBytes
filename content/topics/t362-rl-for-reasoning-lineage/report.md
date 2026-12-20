# 362 — RL for reasoning lineage

**Part:** 09 Large Language Models · Reasoning & Frontiers
**Status:** done
**One line:** how a language model learns to reason by being rewarded for answers that check out, from the policy-gradient math through PPO and GRPO to DAPO and its 2025 descendants.

## The one idea

Supervised fine-tuning copies reasoning that someone else wrote. Reinforcement learning (RL) lets the model write its own attempts, scores them, and moves probability toward the attempts that scored well. The whole lineage is one question: **how do you turn a score into a safe parameter update?**

The answer has three pieces that never change:

1. A **policy** `πθ(a | s)` — here, the language model giving the next token.
2. A **reward** `R` — here, usually a verifier that checks the final answer, or a reward model.
3. An **estimator of the gradient** that raises the probability of good actions and lowers the probability of bad ones, without moving so far that the model breaks.

Everything else — PPO, GRPO, DAPO, Dr. GRPO, GSPO — is a different choice on the third point.

## 1. A response is an episode

RL is written in the language of a Markov decision process (MDP) `(S, A, P, r, γ)`. A language model fits it exactly:

| MDP | language model |
|---|---|
| state `s_t` | the prompt plus every token generated so far |
| action `a_t` | the next token, from a vocabulary of ~10^5 |
| transition `P(s_{t+1} \| s_t, a_t)` | append the token; deterministic |
| policy `πθ(a_t \| s_t)` | the softmax over the next-token logits |
| reward `r_t` | usually `0` until the end, then the score of the answer |
| episode | one complete response `o = (o_1 … o_T)` |
| return `G_t` | `Σ_{k≥0} γ^k r_{t+k}`, and with `γ = 1` it is just the final reward |

Two properties make this MDP unusual, and both matter later:

- **The horizon is long.** A reasoning response can be 10^4 tokens, and the only reward arrives after the last one. Assigning credit to token 3,000 is the hard part.
- **The transition is trivial.** The model controls the entire trajectory; there is no stochastic environment to fight. So the variance problem is almost entirely about the reward and the baseline, not about environment noise.

A rollout `τ` is a response, and its probability factorizes:

```
P(τ; θ) = Π_t πθ(o_t | x, o_<t)
```

## 2. Policy gradient: the derivation you should be able to redo

We want to maximize expected reward:

```
J(θ) = E_{τ ~ πθ}[ R(τ) ]
```

Take the gradient. The trick is that `∇θ P(τ;θ) = P(τ;θ) ∇θ log P(τ;θ)`, so

```
∇θ J = ∇θ Σ_τ P(τ;θ) R(τ)
     = Σ_τ P(τ;θ) ∇θ log P(τ;θ) R(τ)
     = E_{τ ~ πθ}[ ∇θ log P(τ;θ) R(τ) ]
```

Now expand the log-probability of the trajectory:

```
log P(τ;θ) = log p(s_0) + Σ_t [ log πθ(a_t | s_t) + log P(s_{t+1} | s_t, a_t) ]
```

The initial-state term and the transition term do not depend on `θ`, so their gradients are zero. What survives is

```
∇θ J = E[ Σ_t ∇θ log πθ(a_t | s_t) · R(τ) ]
```

This is REINFORCE. It is unbiased and it is nearly unusable alone: every token in a response gets the same weight `R(τ)`, so a lucky long response reinforces thousands of tokens, and the variance of `R(τ)` across rollouts is huge.

### The baseline, and why it is free

Subtract any function `b(s_t)` that does not depend on the action:

```
E_{a ~ πθ}[ ∇θ log πθ(a|s) · b(s) ]
  = b(s) · ∇θ Σ_a πθ(a|s)
  = b(s) · ∇θ 1
  = 0
```

So `∇J = E[ Σ_t ∇log πθ(a_t|s_t) (R − b(s_t)) ]` is still unbiased, for any baseline. A good baseline cuts variance a lot at zero cost in bias. The obvious choice is the value function: how much reward we expect from this state on average.

## 3. Advantage: what "better than expected" means

Define the action-value and value functions under the current policy:

```
Q^π(s, a) = E_π[ G_t | s_t = s, a_t = a ]      what we get after taking a
V^π(s)    = E_{a ~ π}[ Q^π(s, a) ]             what we expect anyway
A^π(s, a) = Q^π(s, a) − V^π(s)                 the extra from taking a
```

`A(s,a) = Q(s,a) − V(s)` is exactly the return with the baseline `V` subtracted. It is positive when an action is better than the policy's average behavior in that state, negative when worse. Plugging it into the policy gradient gives the actor-critic form:

```
∇θ J = E[ Σ_t ∇θ log πθ(a_t | s_t) · A^π(s_t, a_t) ]
```

### Estimating the advantage: GAE

We rarely have `Q` and `V`. With a learned critic `Vφ` we can use the one-step TD residual

```
δ_t = r_t + γ Vφ(s_{t+1}) − Vφ(s_t)
```

which is an unbiased estimate of the advantage if `Vφ = V^π`. Generalized Advantage Estimation (Schulman et al., 2015) averages the multi-step residuals with a decay `λ`:

```
Â_t = Σ_{l=0}^{T-t-1} (γλ)^l δ_{t+l}
```

- `λ = 0` → `Â_t = δ_t`: low variance, high bias (depends entirely on the critic).
- `λ = 1` → `Â_t = G_t − V(s_t)`: unbiased, high variance (Monte Carlo).

`λ` is the dial between trusting the critic and trusting the sampled return.

For a language model with a single terminal reward and `γ = 1`, the Monte Carlo advantage of a whole response is just `r − V(x)`, one number shared by every token. GRPO's insight, later, is that you can estimate `V(x)` without a critic at all: sample several responses to the same prompt and average their rewards.

<figure class="dg">
<svg viewBox="0 0 440 230" role="img" aria-label="Two rows of four reward chips. Raw returns 2, 3, 1, 4 are all positive, so every sample is reinforced. After subtracting the baseline V = 2.5 the advantages are -0.5, 0.5, -1.5, 1.5: only two of four are pushed up and two are pushed down.">
<defs><marker id="r362a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A baseline turns a score into a direction</text>
<text class="s" x="20" y="52">return R, no baseline</text>
<rect class="bx" x="20" y="62" width="70" height="34"/>
<text class="mono" x="55" y="84" text-anchor="middle">2</text>
<rect class="bx" x="100" y="62" width="70" height="34"/>
<text class="mono" x="135" y="84" text-anchor="middle">3</text>
<rect class="bx" x="180" y="62" width="70" height="34"/>
<text class="mono" x="215" y="84" text-anchor="middle">1</text>
<rect class="bx" x="260" y="62" width="70" height="34"/>
<text class="mono" x="295" y="84" text-anchor="middle">4</text>
<text class="s wa" x="350" y="84">all positive → all reinforced</text>
<text class="s" x="20" y="132">advantage A = R − V, with V = 2.5</text>
<rect class="bxw" x="20" y="142" width="70" height="34"/>
<text class="mono" x="55" y="164" text-anchor="middle">-0.5</text>
<rect class="bxo" x="100" y="142" width="70" height="34"/>
<text class="mono" x="135" y="164" text-anchor="middle">0.5</text>
<rect class="bxw" x="180" y="142" width="70" height="34"/>
<text class="mono" x="215" y="164" text-anchor="middle">-1.5</text>
<rect class="bxo" x="260" y="142" width="70" height="34"/>
<text class="mono" x="295" y="164" text-anchor="middle">1.5</text>
<path class="ln" d="M55,180 V200" marker-end="url(#r362a)"/>
<path class="ln" d="M215,180 V200" marker-end="url(#r362a)"/>
<path class="ln" d="M135,180 V200" marker-end="url(#r362a)"/>
<path class="ln" d="M295,180 V200" marker-end="url(#r362a)"/>
<text class="s m" x="20" y="220">down</text>
<text class="s m" x="115" y="220">up</text>
<text class="s m" x="195" y="220">down</text>
<text class="s m" x="275" y="220">up</text>
</svg>
<figcaption>Without a baseline every sampled return is positive, so every token is made more likely. Subtracting the value leaves only the above-average samples with a positive advantage.</figcaption>
</figure>

## 4. Importance sampling: how one batch becomes many updates

RL for LLMs is expensive because a rollout costs a full generation. We want to reuse a batch of rollouts for several gradient steps. After the first step the policy is no longer the one that produced the data, so we are off-policy. Importance sampling corrects for that.

For any two distributions `p` and `q` with `q(x) > 0` where `p(x) > 0`:

```
E_{x ~ p}[ f(x) ] = Σ_x p(x) f(x)
                 = Σ_x q(x) · (p(x)/q(x)) · f(x)
                 = E_{x ~ q}[ (p(x)/q(x)) f(x) ]
```

For a trajectory the ratio factorizes over tokens:

```
P(τ; θ) / P(τ; θ_old) = Π_t πθ(a_t | s_t) / π_old(a_t | s_t) = Π_t r_t(θ)
```

and the off-policy surrogate objective is

```
L(θ) = E_{(s,a) ~ π_old}[ r_t(θ) · Â_t ]
```

whose gradient is the policy gradient as long as `θ` stays close to `θ_old`. The catch is variance. The ratio is a product over the whole response: a token with ratio 10 repeated over 500 tokens gives a weight of 10^500. A handful of samples dominate the estimate and the update becomes noise. This is the entire reason for clipping.

## 5. PPO: the clipped surrogate

Proximal Policy Optimization (Schulman et al., 2017) keeps the importance-sampling idea but refuses to reward ratios that leave a trust interval `[1−ε, 1+ε]`:

```
r_t(θ) = πθ(a_t | s_t) / π_old(a_t | s_t)

L^CLIP(θ) = E_t[ min( r_t Â_t , clip(r_t, 1−ε, 1+ε) Â_t ) ]
```

with `ε = 0.2` the usual default.

Read the `min` in two cases:

- **`Â > 0`** (the action was good): the unclipped term grows with `r`, but the clipped term is stuck at `(1+ε)Â`. `min` takes the smaller, so there is no benefit in pushing `r` above `1+ε`. The policy can still be updated within the interval.
- **`Â < 0`** (the action was bad): the objective is negative and improves by *lowering* `r`. The clipped term is stuck at `(1−ε)Â`, so there is no benefit in pushing `r` below `1−ε`.

The result is a pessimistic lower bound on the unclipped objective: the policy never gets credit for a ratio that has already left the trust region in the direction that helps it. It is a cheap, first-order stand-in for TRPO's hard KL constraint (TRPO solves a constrained problem with a conjugate-gradient step and a line search; PPO just clips).

PPO also often adds an explicit KL penalty toward a reference policy, which is what RLHF uses:

```
L = E_t[ L^CLIP − β · KL(πθ(·|s_t) ‖ π_ref(·|s_t)) ]
```

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Clipped objective against the importance ratio r. For positive advantage the curve rises with r then flattens at r = 1.2. For negative advantage it is flat below r = 0.8 then falls. Dashed lines mark 0.8 and 1.2, the trust interval around 1.">
<text class="h" x="20" y="22">PPO clips the gain, not the loss</text>
<text class="s m" x="60" y="42">objective</text>
<line class="ln" x1="50" y1="170" x2="435" y2="170"/>
<line class="gr dash" x1="196" y1="55" x2="196" y2="295"/>
<line class="gr dash" x1="264" y1="55" x2="264" y2="295"/>
<path class="la" d="M60,170 L264,50 L400,50"/>
<path class="lw" d="M60,250 L196,250 L264,290 L400,290"/>
<text class="s ac" x="330" y="42">Â &gt; 0</text>
<text class="s wa" x="330" y="312">Â &lt; 0</text>
<text class="s m" x="186" y="188" text-anchor="middle">1−ε</text>
<text class="s m" x="230" y="188" text-anchor="middle">1</text>
<text class="s m" x="274" y="188" text-anchor="middle">1+ε</text>
<text class="s m" x="245" y="234" text-anchor="middle">importance ratio r</text>
<text class="s m" x="420" y="140" text-anchor="end">flat past 1+ε</text>
<text class="s m" x="420" y="272" text-anchor="end">flat below 1−ε</text>
</svg>
<figcaption>The clipped surrogate as a function of the importance ratio. Left of 1−ε and right of 1+ε the objective stops improving, so a single batch cannot drag the policy far from the one that produced it.</figcaption>
</figure>

## 6. PPO in LLM post-training, and why it struggles with reasoning

InstructGPT (Ouyang et al., 2022) is the canonical recipe: supervised fine-tuning, then a reward model trained on human rankings, then PPO against that reward with a KL penalty to the SFT policy. Four models are live at once:

- the **actor** `πθ` (the LM being trained),
- the **critic** `Vφ` (a value head, often initialized from the reward model),
- the **reward model** `rφ`,
- the **reference** `π_ref` (frozen, for the KL).

That is a lot of memory and a lot of moving parts. For reasoning the critic is the weak link: it must predict the eventual reward of a half-finished chain of thought, from a sparse terminal signal, over thousands of tokens. Value estimates are noisy early, GAE propagates that noise, and the policy update inherits it. The 2025 analysis in *What's Behind PPO's Collapse in Long-CoT?* (Yuan et al., 2503.01491) pins the collapse on value optimization: value initialization bias and the lack of value pretraining, not the policy objective itself.

## 7. GRPO: the group becomes the critic

Group Relative Policy Optimization (Shao et al., 2024, DeepSeekMath) removes the critic. For each prompt `x`, sample a group of `G` responses `{o_1 … o_G}` from the current policy, score them, and use the group's own statistics as the baseline:

```
Â_i = ( r_i − mean(r_1 … r_G) ) / std(r_1 … r_G)
```

The mean is a Monte Carlo estimate of `V(x)`; the standard deviation puts every prompt on the same scale. Then the per-token objective is PPO's clip with this shared advantage:

```
J_GRPO(θ) = E[ (1/G) Σ_i (1/|o_i|) Σ_t
   ( min( r_{i,t} Â_i , clip(r_{i,t}, 1−ε, 1+ε) Â_i )
     − β · D_KL(πθ ‖ π_ref) ) ]
```

with the `k3` KL estimator, which is unbiased and always non-negative:

```
D_KL(πθ ‖ π_ref) = π_ref/πθ − log(π_ref/πθ) − 1
```

Why it took over:

- **No value network.** Roughly half the training memory of PPO, and no critic to mis-fit on long chains.
- **The baseline is exact for the prompt.** Averaging `G` samples is an unbiased estimate of the prompt's value, however long the response.
- **It is simple to implement.** One model, one reward function, a group of samples.

The reported results: DeepSeekMath-Instruct 7B with GRPO went from 82.9 → 88.2 on GSM8K and 46.8 → 51.7 on MATH, using `G = 64`. DeepSeek-R1-Zero (DeepSeek-AI, 2501.12948) trained a base model with GRPO, `G = 16`, and rule-based rewards (accuracy plus format), and AIME 2024 pass@1 rose from 15.6 to 77.9, with 86.7 consensus@16.

The failure mode is built into the formula: if all `G` rewards are equal, the standard deviation is zero, the advantage is zero, and the prompt contributes no gradient. Early in training most groups are all-wrong; late, most are all-right. Both ends waste compute. That is the problem DAPO's dynamic sampling fixes.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="A prompt fans out to four sampled responses with rewards 1, 0, 1, 1. Their mean is 0.75 and standard deviation 0.43. The standardized advantages are +0.6, -1.7, +0.6, +0.6, so the wrong response is pushed down and the three correct ones up, with no value network.">
<defs><marker id="r362b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">GRPO: standardize inside a group</text>
<rect class="bxa" x="150" y="36" width="140" height="30" rx="6"/>
<text x="220" y="56" text-anchor="middle">prompt x</text>
<path class="ln" d="M220,66 V78 H65 V92" marker-end="url(#r362b)"/>
<path class="ln" d="M220,66 V78 H170 V92" marker-end="url(#r362b)"/>
<path class="ln" d="M220,66 V78 H275 V92" marker-end="url(#r362b)"/>
<path class="ln" d="M220,66 V78 H375 V92" marker-end="url(#r362b)"/>
<rect class="bxo" x="20" y="94" width="90" height="34"/>
<text class="mono" x="65" y="116" text-anchor="middle">o1 ✓ r=1</text>
<rect class="bxw" x="125" y="94" width="90" height="34"/>
<text class="mono" x="170" y="116" text-anchor="middle">o2 ✗ r=0</text>
<rect class="bxo" x="230" y="94" width="90" height="34"/>
<text class="mono" x="275" y="116" text-anchor="middle">o3 ✓ r=1</text>
<rect class="bxo" x="335" y="94" width="90" height="34"/>
<text class="mono" x="380" y="116" text-anchor="middle">o4 ✓ r=1</text>
<text class="s m" x="20" y="152">mean = 0.75, std = 0.43</text>
<rect class="bxo" x="20" y="164" width="90" height="32"/>
<text class="mono" x="65" y="185" text-anchor="middle">+0.6</text>
<rect class="bxw" x="125" y="164" width="90" height="32"/>
<text class="mono" x="170" y="185" text-anchor="middle">-1.7</text>
<rect class="bxo" x="230" y="164" width="90" height="32"/>
<text class="mono" x="275" y="185" text-anchor="middle">+0.6</text>
<rect class="bxo" x="335" y="164" width="90" height="32"/>
<text class="mono" x="380" y="185" text-anchor="middle">+0.6</text>
<text class="s" x="20" y="226">A = (r − mean) / std</text>
<text class="s m" x="20" y="250">no critic, no value head, no bootstrapping</text>
<text class="s wa" x="20" y="274">if every reward is equal: std = 0 → A = 0 → no gradient</text>
</svg>
<figcaption>The group mean replaces the value function and the group standard deviation sets the scale. One wrong answer among three right ones gets a large negative advantage; a group where everything is right gets nothing.</figcaption>
</figure>

## 8. The self-improvement flywheel: STaR before GRPO

The reward-and-retrain loop is older than PPO. STaR (Zelikman et al., 2022) is the supervised ancestor:

1. Sample a rationale `r ~ π(y | x)` for each question.
2. If the final answer is correct, keep `(x, r, y)`.
3. Fine-tune on the kept rationales.
4. Repeat with the improved model.

When the model fails, **rationalization** retries: append the correct answer as a hint and ask for a rationale that reaches it, then keep that too.

Reported results: on CommonsenseQA, STaR reached 72.5 versus 60.0 for direct fine-tuning without rationales and 36.6 for few-shot chain-of-thought, comparable to GPT-3 at 73.0 despite being about 30× smaller. Arithmetic reached 89.5, and GSM8K went from 5.8 to 10.7.

The flywheel is the same shape in every generation of this lineage:

```
policy → samples → verifier → weighted data → policy'
```

What changes is the weighting:

- **STaR**: a hard 0/1 filter, then cross-entropy on the winners. Losers teach nothing.
- **PPO/GRPO**: every sample contributes, weighted by its advantage. Losers are pushed down, not discarded.
- **Best-of-n / rejection sampling**: no update at all, just pick the best at inference time.

All of them need a **verifier** that is cheap, exact and hard to game. For math that is answer parsing; for code, unit tests; for everything else, a reward model, which is where reward hacking enters.

The flywheel also explains saturation. When the model solves almost every prompt, the group is all-correct and `std → 0`; when it solves almost none, the group is all-wrong and `std → 0`. Progress needs prompts in the band where the model is sometimes right. Curriculum and dynamic sampling are ways to stay in that band.

## 9. DAPO: four fixes to GRPO

DAPO (Yu et al., 2025, ByteDance Seed and Tsinghua) is an open-source RL system built on GRPO with four deliberate changes. It also drops the KL term entirely, since a rule-based verifier gives an exact reward and there is no reference policy to stay near.

**1. Clip-Higher (decoupled clipping).** Use different bounds, `ε_low = 0.2` and `ε_high = 0.28`, instead of one symmetric `ε`. In GRPO, once a token's probability is low and its advantage positive, the symmetric upper bound stops it from growing. The policy drifts toward the tokens it already likes and the entropy collapses. A larger upper bound lets low-probability tokens recover, keeping exploration alive.

**2. Dynamic Sampling.** Oversample prompts and discard any group whose accuracy is exactly 0 or exactly 1. Every surviving group has non-zero advantage, and the effective batch size stays constant. This directly targets the `std = 0` failure above.

**3. Token-level policy gradient loss.** GRPO averages over tokens inside a response and then over responses, so each response contributes equally regardless of length. A long response's tokens are down-weighted, and long responses are learned poorly. DAPO instead sums the loss over every token in the batch and divides once:

```
L = − (1 / Σ_i |o_i|) Σ_i Σ_t ( clipped surrogate )
```

Now a token in a 4,000-token response counts as much as one in a 200-token response, and the model stops drifting toward uncontrolled length.

**4. Overlong Reward Shaping.** Responses that hit the length cap are truncated and their answers unparseable. Hard-filtering them injects reward noise. DAPO applies a soft penalty that grows with length in a buffer zone before the cap, so the model is nudged to finish rather than punished for something it could not control.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Four stacked panels. Clip-Higher sets a lower clip of 0.2 and an upper clip of 0.28 to keep entropy. Dynamic Sampling drops groups that are all right or all wrong. Token-level loss counts every token equally instead of every sequence. Overlong reward shaping replaces a hard truncation penalty with a soft one.">
<text class="h" x="20" y="22">DAPO: four changes to GRPO</text>
<rect class="bxa" x="20" y="40" width="140" height="44" rx="6"/>
<text x="90" y="67" text-anchor="middle">Clip-Higher</text>
<text class="s" x="176" y="60">ε_low 0.2, ε_high 0.28: low-prob tokens can grow,</text>
<text class="s" x="176" y="78">entropy does not collapse</text>
<rect class="bxa" x="20" y="104" width="140" height="44" rx="6"/>
<text x="90" y="131" text-anchor="middle">Dynamic Sampling</text>
<text class="s" x="176" y="124">drop groups that are all right or all wrong,</text>
<text class="s" x="176" y="142">so every group has a non-zero advantage</text>
<rect class="bxa" x="20" y="168" width="140" height="44" rx="6"/>
<text x="90" y="195" text-anchor="middle">Token-level loss</text>
<text class="s" x="176" y="188">sum over all tokens in the batch, not a mean</text>
<text class="s" x="176" y="206">per response: long answers stop being ignored</text>
<rect class="bxa" x="20" y="232" width="140" height="44" rx="6"/>
<text x="90" y="259" text-anchor="middle">Overlong shaping</text>
<text class="s" x="176" y="252">soft penalty near the cap instead of a hard</text>
<text class="s" x="176" y="270">cut: less reward noise from truncation</text>
</svg>
<figcaption>Each fix targets one observable failure of GRPO: entropy collapse, wasted all-equal groups, long-response neglect, and noisy truncation rewards.</figcaption>
</figure>

The ablation on AIME 2024 with Qwen2.5-32B as the base is the cleanest evidence, adding one change at a time:

| setup | AIME 2024 |
|---|---:|
| naive GRPO | 30 |
| + Overlong Filtering | 36 |
| + Clip-Higher | 38 |
| + Soft Overlong Punishment | 41 |
| + Token-level Loss | 42 |
| + Dynamic Sampling | 50 |

The final DAPO model reached 50, above the 47 of R1-Zero-Qwen-32B on the same benchmark. Dynamic sampling is the last and largest single jump, which says the wasted all-equal groups were the biggest loss.

## 10. After DAPO: the 2025 lineage

DAPO fixed symptoms; the next papers attacked the objective itself.

- **Dr. GRPO** (Liu et al., 2503.20783) shows GRPO's two normalizations are biased. Dividing by `1/|o_i|` up-weights short responses and, for wrong answers, makes a longer wrong response cost less per token, so the model learns to ramble. Dividing by the group `std` up-weights questions with low reward variance (very easy or very hard ones), which distorts difficulty. The fix is to drop the `std` and use a constant `1/max_len` instead of `1/|o_i|`. They report 43.3% on AIME 2024 with a 7B base.
- **RLOO** (Ahmadian et al., 2402.14740) goes back to REINFORCE with a leave-one-out baseline: `Â_i = r_i − (1/(K−1)) Σ_{j≠i} r_j`. No critic, no std, no clipping of a ratio that never leaves 1 in a single step. A strong, simple baseline for RLHF.
- **GSPO** (Zheng et al., 2507.18071, Qwen) moves the importance ratio from the token to the sequence:
  `s_i = (πθ(o_i|x) / π_old(o_i|x))^(1/|o_i|)`, clipped at the sequence level. The length normalization tames the product-of-ratios variance, and the authors report much more stable training for Mixture-of-Experts models, where routing changes make per-token ratios noisy.
- **VinePPO** (Kazemnejad et al., 2410.01679) argues the learned critic is the bottleneck and replaces it with Monte Carlo value estimates: resample continuations from intermediate states and average their returns. Better credit assignment, more compute.
- **VC-PPO** (Yuan et al., 2503.01491) diagnoses PPO's collapse in long-CoT as a value problem and fixes it with value pretraining and a decoupled GAE.

The trend across all of them: **push the baseline and the ratio to where the variance is lowest for long sequences**, and keep the policy update conservative.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A vertical timeline. 2017 PPO, 2022 InstructGPT RLHF, 2022 STaR, 2024 GRPO and RLOO, 2025 DeepSeek-R1-Zero, 2025 DAPO, 2025 Dr. GRPO, 2025 GSPO. The line runs from PPO down to GSPO.">
<text class="h" x="20" y="22">Lineage</text>
<line class="ln" x1="130" y1="45" x2="130" y2="310"/>
<circle class="fa" cx="130" cy="50" r="5"/>
<text class="s m" x="115" y="55" text-anchor="end">2017</text>
<text x="148" y="55">PPO: clipped surrogate</text>
<circle class="fa" cx="130" cy="86" r="5"/>
<text class="s m" x="115" y="91" text-anchor="end">2022</text>
<text x="148" y="91">InstructGPT: PPO for RLHF</text>
<circle class="fa" cx="130" cy="122" r="5"/>
<text class="s m" x="115" y="127" text-anchor="end">2022</text>
<text x="148" y="127">STaR: filter and fine-tune</text>
<circle class="fa" cx="130" cy="158" r="5"/>
<text class="s m" x="115" y="163" text-anchor="end">2024</text>
<text x="148" y="163">GRPO (DeepSeekMath), RLOO</text>
<circle class="fa" cx="130" cy="194" r="5"/>
<text class="s m" x="115" y="199" text-anchor="end">2025</text>
<text x="148" y="199">DeepSeek-R1-Zero: GRPO at scale</text>
<circle class="fa" cx="130" cy="230" r="5"/>
<text class="s m" x="115" y="235" text-anchor="end">2025</text>
<text x="148" y="235">DAPO: clip-higher, dynamic sampling</text>
<circle class="fa" cx="130" cy="266" r="5"/>
<text class="s m" x="115" y="271" text-anchor="end">2025</text>
<text x="148" y="271">Dr. GRPO: remove the biases</text>
<circle class="fa" cx="130" cy="302" r="5"/>
<text class="s m" x="115" y="307" text-anchor="end">2025</text>
<text x="148" y="307">GSPO: sequence-level ratio</text>
</svg>
<figcaption>Policy gradient becomes PPO, PPO becomes RLHF, RLHF's critic is replaced by the group in GRPO, and GRPO is then debugged and re-derived through 2025.</figcaption>
</figure>

## 11. Practical checklist

If you actually train one of these:

- **Reward:** prefer an exact verifier (numeric answer, unit tests) over a learned reward model. Every learned reward is a hacking surface.
- **Group size `G`:** bigger gives a better baseline and fewer zero-advantage groups, at linear cost in generation. `G = 8` to `64` is the usual range.
- **Entropy:** log it. If it collapses, raise `ε_high`, add an entropy bonus, or keep a small KL to a reference.
- **Length:** log mean response length against accuracy. Length growing while accuracy is flat is the Dr. GRPO bias showing up.
- **Zero-variance groups:** count them. If most groups are all-right or all-wrong, the run is wasting rollouts; adjust the prompt mix.
- **Evaluation:** report pass@1 and consensus@k on held-out sets, not the training reward. Reward can rise while accuracy falls.
- **Truncation:** decide explicitly what a cut-off response is worth; a hard zero is a noisy label.

## Sources

Primary papers, in the order they appear:

- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. https://arxiv.org/abs/1707.06347
- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2015. https://arxiv.org/abs/1506.02438
- Schulman et al., *Trust Region Policy Optimization*, 2015. https://arxiv.org/abs/1502.05477
- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT), 2022. https://arxiv.org/abs/2203.02155
- Zelikman et al., *STaR: Bootstrapping Reasoning With Reasoning*, 2022. https://arxiv.org/abs/2203.14465
- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024. https://arxiv.org/abs/2402.03300
- Ahmadian et al., *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (RLOO), 2024. https://arxiv.org/abs/2402.14740
- Kazemnejad et al., *VinePPO: Refining Credit Assignment in RL Training of LLMs*, 2024. https://arxiv.org/abs/2410.01679
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, 2025. https://arxiv.org/abs/2501.12948
- Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, 2025. https://arxiv.org/abs/2503.14476
- Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO), 2025. https://arxiv.org/abs/2503.20783
- Yuan et al., *What's Behind PPO's Collapse in Long-CoT? Value Optimization Holds the Secret* (VC-PPO), 2025. https://arxiv.org/abs/2503.01491
- Zheng et al., *Group Sequence Policy Optimization* (GSPO), 2025. https://arxiv.org/abs/2507.18071

Secondary, for the mechanics:

- Lilian Weng, *Policy Gradient Algorithms*, 2018. https://lilianweng.github.io/posts/2018-04-08-policy-gradient/
- OpenAI Spinning Up, *Proximal Policy Optimization*. https://spinningup.openai.com/en/latest/algorithms/ppo.html
- Huang et al., *The 37 Implementation Details of Proximal Policy Optimization*, 2022. https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
