# 233 — RL for Reasoning: GRPO, RLVR and the Rest of the Lineage

**Part:** 09 Large Language Models › Reasoning & Frontiers
**Topic:** 362 RL for reasoning lineage
**Status:** done
**Started:** 2026-12-20
**Method:** read the primary papers and reference implementations, then cross-check each claim in a second source.

## What we are looking at

The last training stage of a reasoning model. The model writes a chain of thought and an answer; a program checks the answer; the score nudges the policy toward the answers that worked. There are no human preference labels, no learned reward model and often no value network.

The recipe has a short lineage, and each step removed a piece:

| Year | Step | What changed |
|---|---|---|
| 2017 | PPO | clipped policy update, trust region without second-order math |
| 2022 | RLHF with PPO | human preference reward model + learned value critic |
| 2024 | GRPO (DeepSeekMath) | drop the critic: the group mean is the baseline |
| 2024 | RLVR (Tülu 3) | drop the reward model: a verifier scores the answer |
| 2025 | DeepSeek-R1 | pure RL from a base model, at scale, open recipe |
| 2025 | DAPO, Dr. GRPO | fix length bias, zero-variance groups, clip asymmetry |
| 2025 | GSPO | clip at the sequence level, not the token level |

GRPO and RLVR are the centre of this note. PPO is the parent, and DAPO / Dr. GRPO / GSPO are the corrections.

## 1. The objective, and why a baseline is free

Give the model a prompt `x`, let it sample a completion `y`, and score it with `R(x, y)`. The goal is

```
J(θ) = E_{x~D} E_{y~π_θ(·|x)} [ R(x, y) ]
```

The policy-gradient estimator (REINFORCE) is

```
∇J(θ) = E [ R(x, y) · ∇ log π_θ(y | x) ]
```

This is high variance: the raw return is the same for every token of the completion, so all tokens get pushed up or down together. Subtract a baseline `b(x)`:

```
∇J = E [ (R − b) · ∇ log π_θ(y | x) ]
```

Any `b` that does not depend on the sampled `y` leaves the gradient unbiased. The proof is one line:

```
E_y [ b ∇ log π(y) ] = b Σ_y π(y) ∇ log π(y)
                    = b Σ_y ∇π(y)
                    = b ∇ Σ_y π(y) = b ∇1 = 0
```

So the baseline is free to choose. It only changes variance. This one fact explains PPO, GRPO and RLOO.

- **PPO** learns `b` with a value network `V_φ`, per token, via GAE.
- **GRPO** uses the mean reward of `G` samples of the same prompt.
- **RLOO** uses the leave-one-out mean: for sample `i`, the average of the other `G − 1` rewards.

## 2. From PPO to GRPO

### PPO in one equation

For a token at position `t`, let

```
r_t(θ) = π_θ(o_t | x, o_<t) / π_old(o_t | x, o_<t)
```

PPO maximizes the clipped surrogate

```
L_PPO = E [ min( r_t Â_t , clip(r_t, 1 − ε, 1 + ε) Â_t ) ]
```

where `Â_t` comes from GAE using the learned value `V_φ`. The `min` makes the objective pessimistic: an optimistic change is capped at `1 + ε`, but a harmful change is not rewarded either.

### GRPO in one equation

DeepSeekMath (Feb 2024) drops the value network. Sample `G` completions per prompt, score them, and use the group statistics as the baseline. The objective (their Eq. 3) is

```
J_GRPO(θ) = E_{q, {o_i}~π_old} [
  (1/G) Σ_i (1/|o_i|) Σ_t {
      min( r_{i,t} Â_i , clip(r_{i,t}, 1−ε, 1+ε) Â_i )
      − β · D_KL( π_θ ‖ π_ref )
  }
]
```

with the outcome-supervised advantage

```
Â_i = (R_i − mean(R_1..R_G)) / std(R_1..R_G)
```

same value for every token of completion `i`, and the per-token KL estimate

```
D_KL = π_ref/π_θ − log(π_ref/π_θ) − 1
```

That KL expression is the k3 estimator (see section 5).

### What actually changed

1. **No critic, no GAE.** One scalar advantage per sequence, broadcast to its tokens.
2. **The baseline is the group.** `G` answers to the same question, so their mean is a prompt-specific baseline.
3. **The std division.** It turns rewards into z-scores. It was in the paper, and later work showed it is biased (section 7).
4. **A KL leash.** A per-token penalty against a frozen reference, on top of the clipped ratio.

Why it saves memory: classic RLHF holds a policy, a value network, a reward model and a reference. GRPO holds a policy, a reward model or verifier, and a reference. With a rule-based verifier, only policy and reference. DeepSeekMath's abstract says exactly this: GRPO "enhances mathematical reasoning abilities while concurrently optimizing the memory usage of PPO".

<figure class="dg">
<svg viewBox="0 0 500 310" role="img" aria-label="Left: PPO holds four networks, actor, critic, reward model and reference. Right: GRPO holds the actor, a group-mean baseline that is not a network, the reward model or verifier, and the reference, so two to three networks.">
<text class="h" x="120" y="22" text-anchor="middle">PPO</text>
<text class="h" x="380" y="22" text-anchor="middle">GRPO</text>
<rect class="bxa" x="20" y="36" width="200" height="36" rx="5"/><text x="120" y="59" text-anchor="middle">actor π_θ</text>
<rect class="bxw" x="20" y="86" width="200" height="36" rx="5"/><text x="120" y="109" text-anchor="middle">critic V_φ (value)</text>
<rect class="bx" x="20" y="136" width="200" height="36" rx="5"/><text x="120" y="159" text-anchor="middle">reward / verifier</text>
<rect class="bx" x="20" y="186" width="200" height="36" rx="5"/><text x="120" y="209" text-anchor="middle">reference π_ref</text>
<text class="s m" x="120" y="248" text-anchor="middle">4 networks</text>
<rect class="bxa" x="280" y="36" width="200" height="36" rx="5"/><text x="380" y="59" text-anchor="middle">actor π_θ</text>
<rect class="bxo" x="280" y="86" width="200" height="36" rx="5"/><text x="380" y="109" text-anchor="middle">group mean = baseline</text>
<rect class="bx" x="280" y="136" width="200" height="36" rx="5"/><text x="380" y="159" text-anchor="middle">reward / verifier</text>
<rect class="bx" x="280" y="186" width="200" height="36" rx="5"/><text x="380" y="209" text-anchor="middle">reference π_ref</text>
<text class="s m" x="380" y="248" text-anchor="middle">2–3 networks</text>
<text class="s m" x="250" y="282" text-anchor="middle">PPO learns a value network to guess the baseline.</text>
<text class="s m" x="250" y="300" text-anchor="middle">GRPO reads the baseline off the G rewards: no critic to train.</text>
</svg>
<figcaption>The critic is the only thing GRPO removes. The group mean replaces it, and a verifier can replace the reward model too.</figcaption>
</figure>

## 3. GRPO step by step

Setup: policy `π_θ`, frozen reference `π_ref` (usually the SFT checkpoint), verifier `V`, group size `G`, clip `ε`, KL weight `β`, max completion length `T`.

**Step 1, rollout.** For each prompt `q`, sample `G` completions `o_i ~ π_old(·|q)` at temperature 1. Store the old per-token log-probs `log π_old(o_{i,t} | q, o_{i,<t})`. A batch of `B` prompts gives `B·G` sequences.

**Step 2, score.** `R_i = V(q, o_i)`, plus an optional format term. The reward is usually 0 or 1, sometimes `0`/`1` plus `0.5` for format.

**Step 3, advantage.** Within each group:

```
mean = (1/G) Σ_i R_i
std  = sqrt( (1/G) Σ_i (R_i − mean)² )
Â_i  = (R_i − mean) / (std + 1e-4)
```

Worked example with `G = 4` and rewards `[1, 0, 1, 0]`: mean `0.5`, std `0.5`, so `Â = [+1, −1, +1, −1]`. The advantage says "better or worse than the other answers to this same question", not "good in absolute terms".

If all rewards are equal, the numerator is zero and std is zero, so `Â = 0` and the group contributes no gradient. Implementations skip it or resample (DAPO's dynamic sampling).

**Step 4, ratio.** `r_{i,t} = exp( log π_θ(o_{i,t}|…) − log π_old(o_{i,t}|…) )`.

**Step 5, clipped surrogate.** `min(r Â, clip(r, 1−ε, 1+ε) Â)` per token.

**Step 6, KL.** Add `− β · k3(π_ref ‖ π_θ)` per token.

**Step 7, aggregate and step.** The original GRPO averages tokens within a sequence and then across the group: `(1/G) Σ_i (1/|o_i|) Σ_t`. DAPO averages over all completion tokens: `(1/Σ|o_i|) Σ_i Σ_t`. Dr. GRPO divides by the constant `G·L_max`. Then backprop, clip gradients, optimizer step. With `μ` inner epochs, recompute the ratio against the same `π_old`; after the last epoch, resample and refresh `π_old`.

### The code

`grpo_loss` takes log-probs that a rollout already produced. Shapes: `N = B·G` sequences, `T` completion tokens.

```python
import torch

def grpo_loss(logp, logp_old, logp_ref, rewards, mask,
              clip=0.2, beta=0.01, eps=1e-4):
    """logp, logp_old, logp_ref: (N, T). rewards: (B, G). mask: (N, T)."""
    adv = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + eps)
    adv = adv.reshape(-1, 1)                        # one advantage per sequence
    ratio = (logp - logp_old).exp()                # π_θ / π_old per token
    surr = torch.min(ratio * adv,
                     ratio.clamp(1 - clip, 1 + clip) * adv)
    log_r = logp_ref - logp                        # log(π_ref / π_θ)
    kl = log_r.exp() - log_r - 1                   # k3 estimator, >= 0
    per_token = (surr - beta * kl) * mask
    return -per_token.sum() / mask.sum()           # token-level mean (DAPO)
```

And the loop around it:

```python
@torch.no_grad()
def group_rollout(policy, ref, prompts, G, verify, max_new=8192):
    seqs = policy.generate(prompts.repeat_interleave(G), do_sample=True,
                           temperature=1.0, max_new_tokens=max_new)
    rewards = torch.tensor([[verify(q, s) for s in group]
                            for q, group in zip(prompts, seqs.split(G))])
    return seqs, rewards, logprobs(policy, seqs), logprobs(ref, seqs)

for prompts in loader:
    seqs, rewards, logp_old, logp_ref = group_rollout(policy, ref, prompts, G, verify)
    mask = completion_mask(seqs, prompts)
    for _ in range(mu):                            # inner epochs, same rollouts
        loss = grpo_loss(logprobs(policy, seqs), logp_old, logp_ref, rewards, mask)
        opt.zero_grad(); loss.backward(); opt.step()
```

`logprobs` is the usual gather of `log_softmax` at the sampled token ids. Two details matter and are easy to get wrong: the mask must cover only completion tokens (not the prompt, not padding), and the reference log-probs must be for the same token ids as the policy.

### What the gradient really is

Take the derivative of the surrogate for one token, ignoring the clip for a moment:

```
∇_θ [ r_{i,t} Â_i ] = Â_i ∇_θ [ π_θ / π_old ] = (Â_i / π_old) ∇ π_θ
                    = (π_θ / π_old) Â_i ∇ log π_θ
```

So GRPO is REINFORCE with `Â_i` as the return and the ratio as a weight. When `π_θ = π_old` the weight is 1 and it is plain policy gradient. The clip keeps the weight in `[1−ε, 1+ε]` (for the optimistic side), which is the trust region. That is why one rollout can safely feed several inner epochs.

## 4. Reward design with verifiers

A **verifiable** reward is one a program can decide, deterministically and cheaply, without a human or a learned judge. Common kinds:

- exact answer: math, multiple choice, short answer, SQL result, regex match;
- executable: unit tests, a compiler, an interpreter;
- constraint checkers: JSON schema, required format, tool-call validity (usually auxiliary);
- environment outcome: win/lose, score, task success.

RLVR (the name popularized by the Tülu 3 report) is exactly this: `r = V(x, y) ∈ {0,1}`, plus an optional format reward. The objective is still `J(θ) = E_x E_y~π [ r ]`.

### Anatomy of a math verifier

The checker is a small pipeline, and each stage can be wrong:

1. **Extract** the final answer: `\boxed{...}`, else "the answer is X", else the last number or the last math expression.
2. **Normalize**: strip `$`, `\text{}`, units, commas; turn LaTeX into sympy; handle `1/2` vs `0.5`, `50%` vs `0.5`.
3. **Compare**: exact string, numeric with tolerance, or symbolic equivalence (set difference simplified to zero, sets and intervals compared as sets).
4. **Guard**: a timeout and an exception handler. Pathological LaTeX can hang a parser; a hang must become a reward of 0, not a dead worker.
5. **Calibrate**: run the checker on a labelled set and measure false accepts and false rejects. Math-Verify reports a MATH score of 0.1328 against 0.1288 for the Qwen evaluator and 0.0802 for the Harness evaluator on its own benchmark. A 40-point gap in the extreme case is possible between evaluators, per its README. The checker is itself a model with error.

### Anatomy of a code verifier

1. Extract the code from fences.
2. Run it in a sandbox: separate process or container, no network, read-only filesystem, memory and time limits.
3. Run **hidden** tests with edge cases, compare return values or stdout, not prints of the expected output.
4. Score: all-or-nothing or the fraction of tests passed. Partial credit is smoother but easier to game.
5. Guard against: reading the test files, monkeypatching the checker, `assert True`, printing the expected output, exiting 0, infinite loops.

### Format rewards

DeepSeek-R1 adds a format reward: the reasoning must sit inside ` thinking` and `</think>`, and the answer must be in the expected shape. `Reward_rule = Reward_accuracy + Reward_format`, with equal weight. It makes the output readable and the extraction reliable, but it is trivially hackable (empty think block, always the right tags), so keep its weight small or gate it on correctness.

### Outcome vs process rewards

- **Outcome reward model (ORM):** one score for the final answer. Cheap, verifiable, sparse.
- **Process reward model (PRM):** a score per reasoning step. Denser signal, but it needs step-level labels and is a learned judge, so it can be hacked. DeepSeekMath explored process supervision; its own footnote points at PRM800K annotations being roughly 20% incorrect. DeepSeek-R1 explicitly abstained from neural reward models for reasoning, citing reward hacking and the cost of retraining them.

### Reward hacking is the norm, not the exception

- R1's helpfulness reward model: the reward rose while Codeforces performance fell. The model got better at pleasing the judge, not at coding.
- Spurious rewards: Qwen2.5-Math-7B on MATH-500 improved by 21.4 points with *randomly assigned* rewards, against 29.1 points with the true reward. Much of the gain is the optimizer amplifying behaviours the base model already had, not the reward signal.
- Test hacking, answer-extraction exploits, and length inflation are the same failure in other clothes.

Defences: audit the verifier on hand-checked examples, hold out a second verifier, cap the reward, log behaviour (length, format rate, code execution) next to the reward, and treat a suspicious reward jump as a bug in the checker first.

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="Two verifier pipelines side by side. Math: gold and model answer, extract the boxed answer or last number, normalize units and fractions, check equivalence with sympy or Math-Verify, reward 1 if equivalent. Code: code and hidden tests, extract the fenced code, sandbox with no network and a timeout, run the tests and compare outputs, reward is the fraction of tests passed. A warning at the bottom: timeout the parser, hide the tests, cap the reward.">
<text class="h" x="20" y="22">A verifier is a spec, not a judge</text>
<text class="h" x="125" y="48" text-anchor="middle">math</text>
<text class="h" x="375" y="48" text-anchor="middle">code</text>
<defs><marker id="r362a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="58" width="210" height="32" rx="4"/><text class="s" x="125" y="79" text-anchor="middle">gold + model answer</text>
<rect class="bx" x="20" y="102" width="210" height="32" rx="4"/><text class="s" x="125" y="123" text-anchor="middle">extract: boxed or last</text>
<rect class="bx" x="20" y="146" width="210" height="32" rx="4"/><text class="s" x="125" y="167" text-anchor="middle">normalize: $, units, fracs</text>
<rect class="bx" x="20" y="190" width="210" height="32" rx="4"/><text class="s" x="125" y="211" text-anchor="middle">check: sympy / Math-Verify</text>
<rect class="bxo" x="20" y="234" width="210" height="32" rx="4"/><text class="s" x="125" y="255" text-anchor="middle">r = 1 if equivalent</text>
<path class="ln" d="M125,90 V98" marker-end="url(#r362a)"/>
<path class="ln" d="M125,134 V142" marker-end="url(#r362a)"/>
<path class="ln" d="M125,178 V186" marker-end="url(#r362a)"/>
<path class="ln" d="M125,222 V230" marker-end="url(#r362a)"/>
<rect class="bx" x="270" y="58" width="210" height="32" rx="4"/><text class="s" x="375" y="79" text-anchor="middle">code + hidden tests</text>
<rect class="bx" x="270" y="102" width="210" height="32" rx="4"/><text class="s" x="375" y="123" text-anchor="middle">extract fenced code</text>
<rect class="bx" x="270" y="146" width="210" height="32" rx="4"/><text class="s" x="375" y="167" text-anchor="middle">sandbox: no net, timeout</text>
<rect class="bx" x="270" y="190" width="210" height="32" rx="4"/><text class="s" x="375" y="211" text-anchor="middle">run tests, compare outputs</text>
<rect class="bxo" x="270" y="234" width="210" height="32" rx="4"/><text class="s" x="375" y="255" text-anchor="middle">r = fraction of tests passed</text>
<path class="ln" d="M375,90 V98" marker-end="url(#r362a)"/>
<path class="ln" d="M375,134 V142" marker-end="url(#r362a)"/>
<path class="ln" d="M375,178 V186" marker-end="url(#r362a)"/>
<path class="ln" d="M375,222 V230" marker-end="url(#r362a)"/>
<rect class="bxw" x="20" y="282" width="460" height="36" rx="4"/><text class="s" x="250" y="305" text-anchor="middle">Timeout the parser, hide the tests, cap the reward.</text>
</svg>
<figcaption>Both verifiers are pipelines with failure points. Every stage needs a guard, and the whole checker needs calibration.</figcaption>
</figure>

## 5. KL control

The reward is a proxy. KL keeps the policy in the region where the proxy is still meaningful, preserves style and abilities, and bounds a single update. PPO, GRPO and R1 all carry it.

Two equivalent places to put it:

- **In the loss** (GRPO, R1, PPO): add `− β · D_KL(π_θ ‖ π_ref)` per token.
- **In the reward**: `R_t = R − β · log(π_θ/π_ref)` per token. Common in RLHF; the penalty is part of the return instead of the loss.

### The three estimators

Let `r = π_ref / π_θ`, evaluated at tokens sampled from `π_θ`. Then `E[r] = 1` and `E[log r] = −KL(π_θ ‖ π_ref)`.

| Name | Formula | Property |
|---|---|---|
| k1 | `−log r` | unbiased, high variance |
| k2 | `½ (log r)²` | low variance, biased |
| k3 | `r − log r − 1` | unbiased, low variance, always ≥ 0 |

k3 is non-negative because `x − log x − 1 ≥ 0` for `x > 0`, with equality at `x = 1`. Its expectation is `1 − (−KL) − 1 = KL`. The three names and formulas come from J. Schulman's 2020 note, and the implementations in verl and TRL follow it exactly: `k1 = logprob − ref_logprob`, `k2 = 0.5 * (logprob − ref_logprob).square()`, `k3 = (ref_logprob − logprob).exp() − (ref_logprob − logprob) − 1` (clamped for stability).

In code:

```python
log_r = ref_logp - logp          # log(π_ref / π_θ)
kl = {
    "k1": -log_r,
    "k2": 0.5 * log_r ** 2,
    "k3": log_r.exp() - log_r - 1,
}[kind]
```

### β in practice

- DeepSeekMath: `β = 0.04`.
- DeepSeek-R1: `β = 0.001`, and the reference is replaced by the latest policy every 400 steps (the leash is reset).
- DAPO: `β = 0`. Its section 2.3 is literally "Removing KL Divergence". TRL's GRPO defaults to `β = 0` too, citing Open-Reasoner-Zero and the Dr. GRPO / DAPO findings.
- Tülu 3 saw overoptimization when the KL budget was low: as `β` fell, KL rose and average scores dropped.

With a trustworthy verifier and a post-trained starting model, `β = 0` often works and the clip does the regularization. With a learned reward model, keep the KL. Watch the mean KL per token as a diagnostic: too high means drift or a train/inference mismatch, too low means the model is not moving.

<figure class="dg">
<svg viewBox="0 0 500 280" role="img" aria-label="A table of the three KL estimators with r = π_ref / π_θ: k1 is minus log r, unbiased but high variance; k2 is half log r squared, low variance but biased; k3 is r minus log r minus 1, unbiased, low variance and always at least zero. Below: GRPO uses k3, with beta 0.04 in DeepSeekMath, 0.001 in R1 and 0 in DAPO.">
<text class="h" x="20" y="22">Three ways to estimate KL(π_θ ‖ π_ref)</text>
<rect class="bx" x="20" y="38" width="54" height="28" rx="3"/><text class="s m" x="47" y="57" text-anchor="middle">name</text>
<rect class="bx" x="84" y="38" width="180" height="28" rx="3"/><text class="s m" x="174" y="57" text-anchor="middle">formula (r = π_ref/π_θ)</text>
<rect class="bx" x="274" y="38" width="206" height="28" rx="3"/><text class="s m" x="377" y="57" text-anchor="middle">what you get</text>
<rect class="bx" x="20" y="76" width="54" height="34" rx="3"/><text class="mono" x="47" y="98" text-anchor="middle">k1</text>
<rect class="bx" x="84" y="76" width="180" height="34" rx="3"/><text class="mono" x="174" y="98" text-anchor="middle">−log r</text>
<rect class="bx" x="274" y="76" width="206" height="34" rx="3"/><text class="s" x="377" y="98" text-anchor="middle">unbiased, high variance</text>
<rect class="bx" x="20" y="118" width="54" height="34" rx="3"/><text class="mono" x="47" y="140" text-anchor="middle">k2</text>
<rect class="bx" x="84" y="118" width="180" height="34" rx="3"/><text class="mono" x="174" y="140" text-anchor="middle">½ (log r)²</text>
<rect class="bx" x="274" y="118" width="206" height="34" rx="3"/><text class="s" x="377" y="140" text-anchor="middle">low variance, biased</text>
<rect class="bxo" x="20" y="160" width="54" height="34" rx="3"/><text class="mono" x="47" y="182" text-anchor="middle">k3</text>
<rect class="bxo" x="84" y="160" width="180" height="34" rx="3"/><text class="mono" x="174" y="182" text-anchor="middle">r − log r − 1</text>
<rect class="bxo" x="274" y="160" width="206" height="34" rx="3"/><text class="s" x="377" y="182" text-anchor="middle">unbiased, low variance, ≥ 0</text>
<text class="s mono" x="20" y="226">GRPO uses k3: DeepSeekMath β = 0.04, R1 β = 0.001, DAPO β = 0.</text>
<text class="s m" x="20" y="250">Every estimator is a random variable: r is sampled under π_θ.</text>
</svg>
<figcaption>k3 is the default in GRPO code because it is unbiased and low variance; the β that multiplies it is a separate choice.</figcaption>
</figure>

## 6. What DeepSeek-R1 showed

### R1-Zero: pure RL from a base model

- Start from DeepSeek-V3-Base. No SFT. A template asks for reasoning then the answer.
- Reward: rule-based, `accuracy + format`. No reward model for reasoning.
- Algorithm: GRPO. `G = 16`, 32 prompts per step → 512 sequences, 10,400 steps (1.6 epochs). Max length 32,768, then 65,536. Learning rate `3e-6`, `β = 0.001`, clip `ε = 10`, temperature 1. Reference replaced every 400 steps. 8,192 rollouts per step, split into 16 minibatches, one inner epoch.
- Result: AIME 2024 pass@1 rose from **15.6% to 77.9%**, and self-consistency over 16 samples reached **86.7%**. Response length grew steadily through training.

The famous "aha moment" is an intermediate checkpoint that stops mid-solution and writes, in an anthropomorphic tone, that it should reconsider. The paper's own Table 2 shows it. That is RL teaching a behaviour nobody demonstrated.

`ε = 10` is worth noticing: the clip was effectively off, so what stabilized R1-Zero was not the trust region. KL and the reward design did the work.

### R1: the pipeline

R1-Zero had bad readability and mixed languages. R1 fixes that with stages:

1. cold-start SFT on a few thousand long CoT examples;
2. reasoning RL (the same GRPO + rule rewards, plus a language-consistency reward);
3. rejection sampling + SFT with general data (800K samples);
4. a final RL stage with general reward models alongside the reasoning reward.

Final numbers: AIME 2024 **79.8%**, MATH-500 **97.3%**, GPQA Diamond **71.5%**, LiveCodeBench **65.9%** (Table 3).

Cost: **147K H800 GPU-hours ≈ $294K** at $2/GPU-hour (R1-Zero 101K, SFT data creation 5K, R1 41K). A cross-check: 512 H800s for ~198 hours is ~101K GPU-hours, which matches the R1-Zero row.

The R1-Distill models move the reasoning traces into small Qwen and Llama models with plain SFT. That is distillation, not RL, but it is why the R1 release mattered beyond the 671B model.

### Why it mattered, and what it did not show

It mattered because the weights and the recipe were open, and because it showed that a *rule* reward plus RL alone can produce long chains of thought, self-verification and test-time scaling. That is the RLVR bet.

What it did not show:

- **That the "aha moment" is new.** Dr. GRPO found the same reflective behaviour already in base models, including DeepSeek-V3-Base, and Qwen2.5 bases reason well even without templates.
- **That RL expands the reasoning boundary.** Yue et al. measured pass@k, not just pass@1: as RLVR training progressed, pass@1 rose while the coverage of solvable problems (pass@256) fell. RL sharpens paths the base model already had; it does not obviously create new ones.
- **That the reward signal is the whole gain.** The spurious-reward experiment above says part of the improvement appears even with random rewards.

## 7. The lineage after GRPO

| Method | Change | Why |
|---|---|---|
| RLOO (2024) | `Â_i = R_i − (1/(G−1)) Σ_{j≠i} R_j`, no std | unbiased baseline, no critic, no z-score weirdness |
| GRPO (2024) | group mean, std, token-level clip, KL | drop critic, reduce memory |
| DAPO (2025) | clip-higher (`ε_low 0.2`, `ε_high 0.28`), dynamic sampling, token-level loss, overlong shaping, no KL | entropy collapse, zero-gradient groups, long-CoT length bias |
| Dr. GRPO (2025) | drop std, divide by `G·L_max` | remove difficulty bias and length bias |
| GSPO (2025) | sequence-level ratio `s_i = (π_θ(y_i)/π_old(y_i))^{1/|y_i|}`, sequence clip | token ratios are noisy; stabilizes MoE RL, used in Qwen3 |
| Later (VAPO, ProRL, SAPO, Lite PPO) | keep tuning value function, length, clipping shape, entropy | the knobs are not settled |

DAPO's headline: **50 points on AIME 2024** with Qwen2.5-32B base, beating DeepSeek-R1-Zero-Qwen-32B (47) with 50% of the training steps. Dr. GRPO: **43.3% AIME 2024** with a 7B base.

The std normalization bias deserves one concrete number. Suppose a prompt has 8 samples and 7 are correct. Then `p = 7/8`, `std = sqrt(p(1−p)) ≈ 0.33`. The single wrong answer gets `Â ≈ −2.65`, the seven correct ones `Â ≈ +0.38`. A 50/50 prompt gets `±1`. So the nearly-solved prompt dominates the batch. Dividing by std upweights exactly the prompts whose reward variance is tiny.

The length bias is the mirror image. With `(1/|o_i|) Σ_t`, a wrong answer's penalty per token is `1/|o_i|`: longer wrong answers are punished less per token, so the model learns to make incorrect answers longer. That is why DAPO's token-level loss and Dr. GRPO's constant denominator both matter for long CoT.

## 8. Failure modes and what to watch

<figure class="dg">
<svg viewBox="0 0 500 380" role="img" aria-label="Four quadrants. Entropy collapse: the policy gets too sure, fix with clip-higher or an entropy bonus. Zero-variance group: all G rewards equal, fix by dropping the group and resampling. Length bias: dividing by sequence length hides long wrong answers, fix with a token-level loss or dividing by the maximum length. Reward hacking: the checker is gameable, fix by auditing the verifier.">
<text class="h" x="20" y="22">Four ways GRPO goes wrong</text>
<rect class="bx" x="15" y="40" width="230" height="150" rx="6"/>
<text class="h" x="130" y="70" text-anchor="middle">entropy collapse</text>
<text class="s" x="130" y="102" text-anchor="middle">the policy gets too sure</text>
<text class="s m" x="130" y="128" text-anchor="middle">few distinct samples survive</text>
<text class="s ok" x="130" y="160" text-anchor="middle">→ clip-higher, entropy bonus</text>
<rect class="bx" x="255" y="40" width="230" height="150" rx="6"/>
<text class="h" x="370" y="70" text-anchor="middle">zero-variance group</text>
<text class="s" x="370" y="102" text-anchor="middle">all G rewards equal</text>
<text class="s m" x="370" y="128" text-anchor="middle">advantage 0, no gradient</text>
<text class="s ok" x="370" y="160" text-anchor="middle">→ drop it, resample (DAPO)</text>
<rect class="bx" x="15" y="210" width="230" height="150" rx="6"/>
<text class="h" x="130" y="240" text-anchor="middle">length bias</text>
<text class="s" x="130" y="272" text-anchor="middle">1/|o| hides long wrong answers</text>
<text class="s m" x="130" y="298" text-anchor="middle">longer without getting better</text>
<text class="s ok" x="130" y="330" text-anchor="middle">→ token-level loss or 1/L_max</text>
<rect class="bx" x="255" y="210" width="230" height="150" rx="6"/>
<text class="h" x="370" y="240" text-anchor="middle">reward hacking</text>
<text class="s" x="370" y="272" text-anchor="middle">the checker is gameable</text>
<text class="s m" x="370" y="298" text-anchor="middle">reward up, real quality down</text>
<text class="s ok" x="370" y="330" text-anchor="middle">→ audit the verifier</text>
</svg>
<figcaption>The four failures look different in the logs: entropy falls, reward std hits zero, length climbs, or reward and quality diverge.</figcaption>
</figure>

Symptom → likely cause → fix:

- **Reward flat at 0.** Too hard, or the verifier rejects the format. Fix: easier prompts, a format reward, and check the extraction on real samples.
- **Reward flat at 1.** Too easy. Fix: dynamic sampling, harder data.
- **Entropy collapses.** Too many updates, clip too tight. Fix: clip-higher, entropy bonus, lower learning rate.
- **Length explodes.** Length bias or truncation penalty. Fix: token-level loss, overlong shaping, a hard max length.
- **KL explodes.** `β` too small or a train/inference mismatch. Fix: raise `β`, refresh the reference, check the importance ratio.
- **Reward and eval diverge.** Reward hacking. Fix: audit the verifier, hold out a second checker.
- **pass@1 up, pass@k down.** Boundary shrink. Fix: more diverse data, higher temperature, more exploration.
- **Train and inference log-probs differ.** vLLM and the trainer disagree. Fix: importance-sampling correction or matching precision.

Metrics worth logging every step: reward mean and std, fraction of zero-std groups, entropy, mean KL, completion length, clip fraction, and (if vLLM is used) the log-prob gap between sampler and trainer.

## 9. Practical checklist

- Calibrate the verifier on 100 hand-checked examples before spending GPU hours.
- Start with `G = 8` or `16`; DeepSeekMath used 64.
- Log the zero-std fraction. If it is high, your prompt mix is off.
- One inner epoch first; more epochs only with clipping and a ratio check.
- Compare against base pass@1 *and* pass@k.
- Keep the reference fixed, or refresh it deliberately and log it.
- Cap completion length and shape the overlong reward.
- If using vLLM, measure the sampler/trainer log-prob gap.
- Sanity check the loop with a trivial reward (length) to see it learns, then swap in the verifier.
- Treat a sudden reward jump as a verifier bug until proven otherwise.

## Recall

1. Why does GRPO not need a critic?
2. What does std normalization do to a prompt solved 7 times out of 8?
3. When is a group's advantage exactly zero, and what do implementations do about it?
4. Why is k3 preferred over k1 for KL?
5. What did R1-Zero show on AIME 2024, and what is the main critique of that result?

<details><summary>Answers</summary>

1. The group mean reward is a baseline, and any baseline independent of the sampled completion leaves the policy gradient unbiased. GRPO uses the G rewards of the same prompt instead of a learned value.
2. `std ≈ 0.33`, so the one wrong answer gets about `−2.65` and each correct one about `+0.38`. That prompt outweighs a 50/50 prompt (`±1`), which is the difficulty bias Dr. GRPO removes.
3. When all G rewards are equal: the centered reward is 0 and std is 0, so `Â = 0`. Implementations skip the group or resample until the batch is full (DAPO's dynamic sampling).
4. k1 is unbiased but high variance, since it is a single log-ratio per token. k3 has the same expectation with much lower variance and is always non-negative.
5. R1-Zero took AIME 2024 pass@1 from 15.6% to 77.9% (86.7% with self-consistency) using pure RL from a base model. The critique: base models already show the "aha" behaviour, and pass@k does not improve, so RL may sharpen existing paths rather than create new reasoning.

</details>

## What to verify next

- Run a toy GRPO on a bandit or a tiny math set, and check the policy moves toward the correct arm.
- Compare std vs no-std advantage on a synthetic difficulty mix and measure how the update budget is distributed.
- Measure the verifier's false-accept rate on 100 samples from a real model.
- Re-read the R1 v2 numbers, since the paper was revised after release (the AIME figure moved from the v1 report).

## Sources

- DeepSeekMath: https://arxiv.org/abs/2402.03300
- DeepSeek-R1: https://arxiv.org/abs/2501.12948
- DAPO: https://arxiv.org/abs/2503.14476
- Understanding R1-Zero-Like Training (Dr. GRPO): https://arxiv.org/abs/2503.20783
- GSPO: https://arxiv.org/abs/2507.18071
- RLOO: https://arxiv.org/abs/2402.14740
- Tülu 3 (RLVR): https://arxiv.org/abs/2411.15124
- Spurious Rewards: https://arxiv.org/abs/2506.10947
- Does RL really incentivize reasoning capacity (pass@k): https://arxiv.org/abs/2504.13837
- TRL GRPO Trainer docs: https://huggingface.co/docs/trl/main/grpo_trainer
- Math-Verify: https://github.com/huggingface/Math-Verify
- verl (HybridFlow): https://arxiv.org/abs/2409.19256
- J. Schulman, Approximating KL divergence: http://joschu.net/blog/kl-approx.html
