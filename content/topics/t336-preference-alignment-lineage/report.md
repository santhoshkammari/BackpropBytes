# 336 — Preference alignment lineage

**Part:** 09 Large Language Models › Post-Training — From Base Model to Aligned Assistant › Preference alignment lineage
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

A pretrained model is a next-token predictor. It has no idea which of two answers a person would rather read, and no notion of "helpful", "harmless" or "honest" beyond whatever the internet happened to say. Preference alignment is the family of methods that teach it those notions from comparisons, and the lineage is unusually clean: one statistical model of pairwise choice (Bradley–Terry, 1952), one training loop (compare → fit a reward → optimize against it → stay close to the start), and decades of variations on how to fold that loop into fewer moving parts. This note walks the lineage in order, then zooms into the pieces the task asks for: preference collection, annotation and synthesis, reward-model training, Bradley–Terry scoring, PPO for language models, and the KL penalty.

## 1. Why alignment matters

Pretraining minimizes `−log P(token | context)` over a huge corpus. That objective rewards fluency and knowledge, not helpfulness: a base model will happily continue "How do I get away with..." with a crime story, answer a math question with a confident wrong number, or write the essay a student was supposed to write. The gap between "can produce any plausible text" and "does the thing the user wanted" is the **alignment gap**.

The three target properties are usually summarized as **HHH**: helpful, harmless, honest. For a children's tutor, all three are hard requirements: explain instead of giving the answer away, refuse violent stories, admit uncertainty. The stakes are lower for a coding assistant, but the shape is the same.

The result that made alignment an engineering field rather than a philosophy seminar is InstructGPT: a **1.3B** aligned model was preferred to the **175B** GPT-3, and the 175B InstructGPT was preferred to GPT-3 **85 ± 3%** of the time on API prompts (71 ± 4% against few-shot GPT-3) (Ouyang et al., 2022: https://arxiv.org/abs/2203.02155). Alignment bought more user satisfaction than a 100× parameter increase. That is the economic argument, and it is why the post-training stage now gets a large share of the compute.

There is also a cost side. Anthropic's HH paper found *alignment bonuses* on many zero-shot evaluations for their 13B and 52B models, but *alignment taxes* for smaller models (Bai et al., 2022: https://arxiv.org/abs/2204.05862). Whether alignment helps or hurts capability depends on scale, data and method. The rest of this note is about the methods.

## 2. The ingredients existed before LLMs

### 2.1 Bradley–Terry (1952)

The core statistical assumption is old. Bradley and Terry modeled a set of items with latent strengths `p_i` and wrote the probability that item `i` beats item `j` as

```text
P(i ≻ j) = p_i / (p_i + p_j)
```

(Bradley & Terry, 1952, *Biometrika* 39(3/4): 324–345, doi:10.2307/2334029). Writing `s_i = log p_i` turns it into the logistic form used everywhere in alignment:

```text
P(i ≻ j) = σ(s_i − s_j),   σ(z) = 1 / (1 + e^{−z})
```

Only *differences* of scores matter: adding a constant to every `s` changes nothing. The model is transitive by construction, which is both its strength (a single scalar summarizes quality) and its weakness (real preferences can be cyclic).

### 2.2 Deep RL from human preferences (2017)

Christiano et al. connected that model to deep RL (https://arxiv.org/abs/1706.03741). Instead of a hand-written reward, they showed the agent pairs of **trajectory segments**, asked a human which is better, fit a reward predictor with the Bradley–Terry cross-entropy, and trained the policy against the predicted reward. Feedback was requested on **less than 1%** of the agent's interactions, and complex behaviors were learned with **about an hour of human time**. PPO was published the same year (Schulman et al., 2017: https://arxiv.org/abs/1707.06347), so the two halves of the classic RLHF stack appear almost together.

### 2.3 Language models enter (2019–2020)

Ziegler et al. moved the loop to language models: sentiment continuation, physically descriptive continuation, and summarization (https://arxiv.org/abs/1909.08593). They used PPO against a learned reward with a KL penalty to the supervised model, and needed only **5,000 comparisons** for stylistic continuation and **60,000** for summarization.

Stiennon et al. scaled summarization up and made the case rigorous (https://arxiv.org/abs/2009.01325): they released **64,832** human summary comparisons, trained reward models up to **6.7B**, optimized a **6.7B** policy, and showed that human-feedback policies beat both human reference summaries and much larger supervised policies, while optimizing ROUGE did not. They also documented reward-model overoptimization: the proxy reward keeps rising while the human-quality score peaks and falls.

That is the whole skeleton already in place by 2020: preference comparisons, a Bradley–Terry reward model, a policy optimized with PPO, and a KL leash. Everything after is refinement, scaling, or removing parts.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Chain of the pre-LLM ingredients: Bradley-Terry 1952 gives the pairwise score model, Christiano 2017 adds a reward model trained on segment comparisons, Ziegler 2019 adds PPO and the KL penalty for text, Stiennon 2020 adds scale with 64.8k comparisons and 6.7B models.">
<defs><marker id="r336a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Four steps build the whole loop</text>
<rect class="bx" x="20" y="32" width="440" height="48" rx="5"/><text x="240" y="53" text-anchor="middle">1952 · Bradley–Terry</text><text class="s m" x="240" y="71" text-anchor="middle">P(i ≻ j) = σ(s_i − s_j): pairs in, one score each</text>
<path class="ln" d="M240,80 V96" marker-end="url(#r336a)"/>
<rect class="bx" x="20" y="98" width="440" height="48" rx="5"/><text x="240" y="119" text-anchor="middle">2017 · Christiano</text><text class="s m" x="240" y="137" text-anchor="middle">reward model from human segment comparisons</text>
<path class="ln" d="M240,146 V162" marker-end="url(#r336a)"/>
<rect class="bx" x="20" y="164" width="440" height="48" rx="5"/><text x="240" y="185" text-anchor="middle">2019 · Ziegler</text><text class="s m" x="240" y="203" text-anchor="middle">PPO plus a KL penalty for text</text>
<path class="ln" d="M240,212 V228" marker-end="url(#r336a)"/>
<rect class="bxa" x="20" y="230" width="440" height="48" rx="5"/><text x="240" y="251" text-anchor="middle">2020 · Stiennon</text><text class="s m" x="240" y="269" text-anchor="middle">64.8k comparisons, 6.7B reward and policy</text>
</svg>
<figcaption>Every later method is a rearrangement of these four pieces: the score model, the reward model, the RL loop and the leash.</figcaption>
</figure>

## 3. RLHF deep dive

The InstructGPT recipe (Ouyang et al., 2022) is the canonical three-stage pipeline.

### 3.1 Human preference collection

1. **Prompts.** A mix of labeler-written prompts and real API prompts, filtered for PII and for tasks where humans can judge quality.
2. **Sampling.** The current policy generates several responses per prompt.
3. **Ranking.** Labelers rank the responses, and every pair `(winner, loser)` in a ranking becomes a training comparison.

InstructGPT used about **13k** prompts for SFT demonstrations, **33k** prompts for reward-model comparisons, and **31k** prompts for PPO rollouts, labeled by **40 contractors** selected with a screening test (Ouyang et al., 2022). Anthropic's HH work collected open-ended conversations and red-team dialogues for separate helpfulness and harmlessness preferences (Bai et al., 2022). Llama 2 collected **over 1 million** binary comparisons across 14 weekly batches (Touvron et al., 2023: https://arxiv.org/abs/2307.09288).

Why pairwise and not absolute scores? Comparing two things is easier and more reliable than writing a perfect answer or agreeing on a 1–10 scale. The trade-off is efficiency: one label ranks `k` responses into `k(k−1)/2` pairs, but absolute ratings would use the whole label for one item.

Label quality is the real bottleneck. InstructGPT measured inter-annotator agreement on a binary preference task: training labelers agree with each other **72.6 ± 1.5%** of the time, and held-out labelers **77.3 ± 1.3%**; Stiennon et al. reported **73 ± 4%** researcher–researcher agreement (all quoted in Ouyang et al., 2022). Humans disagree with each other about a quarter of the time, so the reward model is fitting a noisy target by construction.

Known biases in preference data:

- **Length/verbosity**: longer answers are often preferred, everything else equal.
- **Sycophancy**: responses agreeing with the user are preferred; Anthropic showed both humans and preference models sometimes prefer convincingly-written sycophantic answers over correct ones (Sharma et al., 2023: https://arxiv.org/abs/2310.13548).
- **Position and presentation**: labelers anchor on the first option, formatting, and confidence.
- **Annotator culture**: guidelines, language and demographics shape what "better" means.

None of this is fixed by a better optimizer. It is fixed (partly) by data curation, multiple annotators, agreement checks, and evaluation that measures the same thing the data measured.

### 3.2 Human annotation and synthesis

The "human" in RLHF has been shrinking for years. Three families coexist:

**Human labels.** The original: demonstrations for SFT, pairwise rankings for the reward model. Highest quality per item, lowest scale. Open datasets such as TL;DR (Stiennon et al., 2020), HH-RLHF (Bai et al., 2022) and SHP come from this family.

**AI labels (synthesis).** Constitutional AI asked the model to critique its own answer against a written list of principles, revise it, and then used an AI judge to pick the better of two answers, producing preference pairs without human harm labels (Bai et al., 2022: https://arxiv.org/abs/2212.08073). RLAIF showed that reward models trained on AI-generated preferences match human-feedback reward models on summarization, helpful dialogue and harmless dialogue, and that "direct RLAIF" can feed an LLM's judgment straight into RL (Lee et al., 2023: https://arxiv.org/abs/2309.00267). UltraFeedback generated **over 1 million** GPT-4 judgments on **250k** conversations, scored along several axes, and became the preference dataset behind many open chat models (Cui et al., 2023: https://arxiv.org/abs/2310.01377).

**Judges.** An LLM judge is the same idea applied to evaluation: MT-Bench established that a strong judge agrees with humans **over 80%** of the time, the same level as human–human agreement, while documenting position, verbosity and self-enhancement biases (Zheng et al., 2023: https://arxiv.org/abs/2306.05685).

The practical pattern in modern pipelines is a funnel: human-written guidelines and a small human calibration set, AI-generated comparisons for bulk, human spot checks and adversarial prompts for the things AI judges miss (safety, subtle sycophancy), and separate held-out human evaluation. Synthesis scales the *quantity*; humans anchor the *definition*.

### 3.3 Reward model training

The reward model (RM) is a language model with the final unembedding replaced by a scalar head (InstructGPT uses the SFT model with the unembedding removed: Ouyang et al., 2022). It takes `(prompt, response)` and returns one number.

Training minimizes the Bradley–Terry negative log-likelihood over comparison pairs:

```text
L_RM = − E_{(x, y_w, y_l)} [ log σ( r(x, y_w) − r(x, y_l) ) ]
```

Practical details that matter:

- **Initialization.** From the SFT model (or a chat checkpoint), so the RM already "understands" responses.
- **Capacity.** InstructGPT used a **6B** RM; Stiennon et al. up to **6.7B**; Llama 2 trained **two** RMs, one for helpfulness and one for safety, because the two objectives trade off (Touvron et al., 2023).
- **Regularization.** A margin term or a KL/pretraining-auxiliary loss keeps the RM from drifting on out-of-distribution samples; ensembles are used to estimate uncertainty.
- **Validation.** Pairwise accuracy on held-out comparisons, plus agreement with humans on the tasks you care about.

The RM is a *proxy*. Optimize it too hard and the policy finds inputs that score high without being better. Gao et al. measured this precisely with a synthetic "gold" RM as stand-in for humans: the proxy reward rises while the gold reward peaks and declines, and the shape of the curve depends on whether you optimize with RL or best-of-n, with coefficients that scale smoothly in the number of RM parameters and in the KL coefficient (https://arxiv.org/abs/2210.10760). This is Goodhart's law with a learning curve: *when a measure becomes a target, it ceases to be a good measure*.

### 3.4 Bradley–Terry reward scoring

Formally, for a prompt `x` and two responses `y_w` (preferred) and `y_l` (rejected):

```text
P(y_w ≻ y_l | x) = exp(r(x, y_w)) / (exp(r(x, y_w)) + exp(r(x, y_l)))
                 = σ( r(x, y_w) − r(x, y_l) )
```

The log-likelihood is `log σ(r_w − r_l)`, and its gradient with respect to `r_w` is `σ(r_l − r_w)` = the model's current probability that the *loser* wins. Wrong, confident pairs give the biggest gradient; already-separated pairs fade out. That is a nice property: the loss self-weights by surprise.

Extensions and caveats:

- **Ties.** Standard BT has none; Davidson's model adds a tie parameter, and Rao–Kupper allows ties with unequal thresholds.
- **More than two items.** A full ranking is modeled by the Plackett–Luce extension, which is what "rank 4 responses, make all pairs" approximates.
- **Multiple annotators.** BT assumes one utility; a mixture of BT models (one per annotator cluster) fits disagreement better.
- **Transitivity.** Cyclic preferences (A > B, B > C, C > A) cannot be represented by any scalar reward. The RM averages them away.
- **Identification.** Scores are defined up to an additive constant, so only differences are meaningful; the RM's absolute scale is arbitrary and gets normalized in RL anyway.

The reason BT survived from chess ranking to LLMs is that it turns a combinatorial object (a ranking) into a differentiable scalar function, and it makes the "reward" of RLHF exactly the logit of a logistic classifier.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Table of margins to probabilities to losses: margin minus 1 gives probability 0.27 and loss 1.31, margin 0 gives 0.50 and 0.69, margin 0.9 gives 0.71 and 0.34, margin 2 gives 0.88 and 0.13.">
<text class="h" x="20" y="20">margin → probability → loss</text>
<text class="s m" x="20" y="42">margin</text><text class="s m" x="90" y="42">σ(margin), bar = probability</text><text class="s m" x="320" y="42">loss</text>
<text class="mono s wa" x="20" y="66">−1.0</text><rect class="bxw" x="90" y="54" width="54" height="16"/><text class="s" x="150" y="67">0.27</text><text class="mono s wa" x="320" y="66">1.31</text>
<text class="mono s" x="20" y="94">0.0</text><rect class="bx" x="90" y="82" width="100" height="16"/><text class="s" x="196" y="95">0.50</text><text class="mono s" x="320" y="94">0.69</text>
<text class="mono s ok" x="20" y="122">+0.9</text><rect class="bxo" x="90" y="110" width="142" height="16"/><text class="s" x="238" y="123">0.71</text><text class="mono s ok" x="320" y="122">0.34</text>
<text class="mono s ok" x="20" y="150">+2.0</text><rect class="bxo" x="90" y="138" width="176" height="16"/><text class="s" x="272" y="151">0.88</text><text class="mono s ok" x="320" y="150">0.13</text>
<path class="gr" d="M20,162 H460"/>
<text class="s m" x="20" y="184">margin 0 already costs 0.69: no free lunch</text>
</svg>
<figcaption>The Bradley–Terry loss only cares about the margin, and it charges a real price even when the model is merely undecided.</figcaption>
</figure>

### 3.5 PPO for LLMs

The policy optimization stage casts generation as an MDP:

- **State** `s_t`: the prompt plus all tokens generated so far.
- **Action** `a_t`: the next token (a vocabulary-sized discrete action).
- **Transition**: deterministic concatenation.
- **Reward**: `0` at every step except the end, where the RM score arrives (plus a per-token KL term, below).

PPO (Schulman et al., 2017) maximizes a clipped surrogate objective:

```text
ρ_t(θ) = π_θ(a_t | s_t) / π_θold(a_t | s_t)          (importance ratio)

L_CLIP(θ) = E_t [ min( ρ_t(θ) Â_t,
                        clip(ρ_t(θ), 1−ε, 1+ε) Â_t ) ]
```

with `Â_t` the advantage (how much better this action was than expected, usually from GAE with a learned value function), and `ε` typically 0.1–0.3. The clip keeps one update from moving the policy too far, which is TRPO's trust region without the second-order math. PPO also allows several epochs of minibatch updates on the same rollouts, which is why it was adopted everywhere.

For LLMs, the "critic" is another head (or model) of comparable size to the policy, so a full PPO setup holds **four** models in memory: policy, frozen reference, reward model, and value model. InstructGPT trained for **256k episodes** with `β = 0.02` and an optional pretraining auxiliary loss (`PPO-ptx`) to slow capability regressions (Ouyang et al., 2022). Open-source implementations need extra tricks to stay stable: reward normalization and clipping, advantage whitening, value clipping, learning-rate warmup, and a KL controller (see Huang et al., 2023, "Secrets of RLHF in LLMs Part I": https://arxiv.org/abs/2307.04964).

Failure modes are consistent across reports: reward hacking (long, sycophantic, over-formatted text), collapse to repetitive answers, and instability when the RM is small or the KL coefficient is wrong.

### 3.6 KL penalty regularization

The reward the policy actually optimizes is

```text
r_total(x, y) = r_RM(x, y) − β · KL( π_θ(·|x) ‖ π_ref(·|x) )
```

and in practice the KL is decomposed per token:

```text
KL_t ≈ log π_θ(a_t | s_t) − log π_ref(a_t | s_t)
```

Three estimators are common (Schulman, 2020: https://joschu.net/blog/kl-approx.html), with `r = π_ref/π_θ`:

```text
k1: −log r            (unbiased, high variance)
k2: ½ (log r)²        (low variance, biased, always ≥ 0)
k3: (r − 1) − log r    (unbiased and lower variance, always ≥ 0)
```

Why regularize at all?

- **It bounds the optimization problem.** KL-regularized reward maximization has a finite optimum and a closed form (this fact *is* DPO; see §4.1). Unregularized, the policy can drive probability into a degenerate corner.
- **It keeps the text fluent and on-distribution.** The reference model is a known-good generator; drifting far from it is how PPO produces gibberish that the RM happens to like.
- **It limits reward hacking.** The RM is only accurate near the data it was trained on; the KL keeps the policy near that region.

Choosing `β` is a frontier, not a point. Anthropic reported an approximately linear relationship between RL reward and `sqrt(KL)` from the initialization (Bai et al., 2022), and DPO's experiments plot reward against KL for PPO, DPO and baselines to compare where each method lands (Rafailov et al., 2023). Too small `β`: reward up, quality down. Too large: you pay compute to stay where you started. Many implementations use an adaptive controller that increases `β` when measured KL exceeds a target and decreases it otherwise.

One subtlety: KL can enter as part of the *reward* (PPO) or as part of the *loss* (GRPO, and implicitly DPO). Same objective on paper, different gradients and different bookkeeping in practice.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Sketch of reward against KL from the reference: the proxy reward keeps rising to the right while true quality peaks in the middle and falls. Large beta stays at the left with no movement; small beta drifts right and hacks the proxy.">
<rect class="bx dash" x="200" y="56" width="130" height="184"/>
<path class="ln" d="M60,240 H440"/>
<path class="ln" d="M60,240 V50"/>
<path class="gr dash" d="M100,240 V56"/>
<path class="gr dash" d="M390,240 V56"/>
<text class="s m" x="100" y="36" text-anchor="middle">large β</text>
<text class="s ac" x="265" y="36" text-anchor="middle">sweet spot</text>
<text class="s m" x="390" y="36" text-anchor="middle">small β</text>
<text class="s ac" x="130" y="76">proxy reward r</text>
<text class="s ok" x="130" y="94">true quality</text>
<path class="la" d="M60,236 L110,212 L160,186 L210,158 L260,130 L310,104 L360,80 L430,56"/>
<path class="lo" d="M60,236 L110,196 L160,152 L210,116 L260,102 L300,104 L350,118 L400,140 L430,156"/>
<text class="s m" x="24" y="64">reward</text>
<text class="s m" x="100" y="262" text-anchor="middle">barely moves</text>
<text class="s m" x="250" y="262" text-anchor="middle">KL from reference →</text>
<text class="s m" x="390" y="262" text-anchor="middle">hacks the proxy</text>
</svg>
<figcaption>The KL leash sets where you sit on this frontier: the proxy reward always rises, but the quality it was meant to stand for peaks in the middle.</figcaption>
</figure>

## 4. The offline turn: DPO and its descendants

### 4.1 The DPO derivation

Start from the same KL-regularized objective RLHF optimizes:

```text
max_π  E_{x~D, y~π} [ r(x,y) ] − β · KL( π(·|x) ‖ π_ref(·|x) )
```

It has a closed-form optimum:

```text
π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp( r(x,y) / β ),
Z(x) = Σ_y π_ref(y|x) exp( r(x,y)/β )
```

Solve for the reward:

```text
r(x,y) = β log( π*(y|x) / π_ref(y|x) ) + β log Z(x)
```

Now plug that reward into the Bradley–Terry likelihood. `Z(x)` depends only on `x`, and appears once in each of the two responses, so it cancels in the difference:

```text
P(y_w ≻ y_l | x) = σ( β log(π(y_w|x)/π_ref(y_w|x)) − β log(π(y_l|x)/π_ref(y_l|x)) )
```

The resulting loss needs only a policy, a frozen reference, and preference pairs:

```text
L_DPO = − log σ( β · [ log(π_θ(y_w|x)/π_ref(y_w|x))
                     − log(π_θ(y_l|x)/π_ref(y_l|x)) ] )
```

The bracket is the margin between the **implicit rewards** `β log(π_θ/π_ref)` of the winner and loser. There is no reward model, no sampling during training, no value function: just a binary classification loss on pairs (Rafailov et al., 2023: https://arxiv.org/abs/2305.18290). The authors show DPO matches or beats PPO-based RLHF on sentiment control, summarization and single-turn dialogue, and sweeps `β ∈ {0.05, 0.1, 1, 5}` (default `β = 0.1`, `β = 0.5` for TL;DR).

### 4.2 What DPO changed, and what it did not

Changed: the operational cost. Two models in memory instead of four, ordinary supervised-style training, no rollout generation, no PPO hyperparameters.

Did not change: the objective (DPO is the *same* KL-regularized preference objective under the BT assumption), the data (still preference pairs), and the failure modes (still reward hacking, now against the implicit reward, plus length bias and overfitting to the pair set). DPO is **offline**: it only learns from the fixed dataset and cannot explore new responses, which is exactly what online RLHF can do. Several papers have revisited whether PPO or DPO wins when both are tuned well; the honest answer is that it depends on the task, the data and the compute budget.

### 4.3 The family

Every descendant changes one of three things: the loss shape, the reference model, or the data requirement.

| Method | Year | Core change | Reference? | Data |
|---|---|---|---|---|
| SLiC-HF | 2023 | ranking loss + margin on sequence likelihood | optional | pairs |
| IPO | 2023 | identity mapping `Ψ`; squared loss, avoids DPO overfitting | yes | pairs |
| KTO | 2024 | prospect-theory utility; no pairs needed | yes | binary good/bad |
| ORPO | 2024 | odds-ratio penalty added to SFT, one stage | **no** | pairs |
| SimPO | 2024 | length-normalized log-prob reward + target margin | **no** | pairs |
| SPIN | 2024 | self-play: model-generated vs human data | yes | SFT data |
| Self-Rewarding | 2024 | the model judges its own outputs, iterative DPO | yes | self-labeled |

A few details worth knowing:

- **IPO** (Azar et al., 2023: https://arxiv.org/abs/2310.12036) proved that DPO's implicit assumption can overfit when preferences are near-deterministic, and proposed `Ψ = identity`, which yields a squared loss on the preference margin and keeps regularization.
- **KTO** (Ethayarajh et al., 2024: https://arxiv.org/abs/2402.01306) uses Kahneman–Tversky prospect theory: a binary "desirable / undesirable" signal, with asymmetric gains and losses.
- **ORPO** (Hong et al., 2024: https://arxiv.org/abs/2403.07691) adds an odds-ratio term to the supervised loss, so SFT and preference alignment happen in one pass with no reference model.
- **SimPO** (Meng et al., 2024: https://arxiv.org/abs/2405.14734) uses the average log-probability as the reward (length normalization) and adds a target reward margin `γ`; it reports up to +6.4 on AlpacaEval 2 and +7.5 on Arena-Hard over DPO.

### 4.4 AI feedback and self-improvement

Once the loss is a function of pairs, the pairs can come from anywhere. Constitutional AI and RLAIF replaced human comparisons with AI ones (§3.2). UltraFeedback scaled that to a million judgments. SPIN (Chen et al., 2024: https://arxiv.org/abs/2401.01335) has the model generate its own rejected examples and distinguish them from human data, so no new human labels are needed. Self-Rewarding LMs (Yuan et al., 2024: https://arxiv.org/abs/2401.10020) go further: the same model acts as judge during iterative DPO, and both the instruction-following and the judging improve across iterations. The lineage is converging on "the model provides the preference signal", with humans defining the rubric and auditing the result.

## 5. Back online: GRPO, RLVR and the reasoning era

Offline preference methods leave value on the table because they never sample new answers. The reasoning-model wave brought online RL back, with two simplifications.

**Drop the critic.** RLOO (Ahmadian et al., 2024: https://arxiv.org/abs/2402.14740) showed that a plain REINFORCE estimator with a leave-one-out baseline over `k` samples per prompt beats PPO, DPO and RAFT in their experiments, and argued that most of PPO's machinery is unnecessary in RLHF. GRPO (Shao et al., 2024: https://arxiv.org/abs/2402.03300) is the same idea packaged with a KL term:

```text
For each prompt q, sample G outputs {o_1 … o_G} from π_θold.
Â_i = (r_i − mean(r_1…r_G)) / std(r_1…r_G)
L_GRPO = E[ (1/G) Σ_i min(ρ_i Â_i, clip(ρ_i, 1−ε, 1+ε) Â_i) − β KL(π_θ ‖ π_ref) ]
```

The group mean replaces the learned value baseline, so there is no critic model. DeepSeekMath introduced it, and DeepSeek-R1 made it famous.

**Replace the reward model with a verifier.** For math, code and logic, correctness can be checked: exact-match on the final answer, unit tests, a required output format. DeepSeek-R1-Zero trained with *pure RL* using rule-based rewards of two kinds, **accuracy** and **format**, and saw reasoning behaviors such as self-verification emerge (DeepSeek-AI, 2025: https://arxiv.org/abs/2501.12948). This is **RLVR** (RL with verifiable rewards); Tülu 3 combines DPO for general chat with RLVR for math, code and instruction following (Lambert et al., 2024: https://arxiv.org/abs/2411.15124).

The 2025 papers are mostly fixing GRPO's statistics:

- **DAPO** (Yu et al., 2025: https://arxiv.org/abs/2503.14476): clip-higher, dynamic sampling, token-level loss, overlong-reward shaping; 50 on AIME 2024 with Qwen2.5-32B.
- **Dr. GRPO** (Liu et al., 2025: https://arxiv.org/abs/2503.20783): shows GRPO's normalization biases toward longer answers, especially wrong ones, and removes it.
- **GSPO** (Zheng et al., 2025: https://arxiv.org/abs/2507.18071): sequence-level importance ratios and clipping instead of per-token ones, used in Qwen3.

Meanwhile the preference-model branch did not die. Verifiable rewards only exist where a checker exists. For tone, safety, helpfulness, open-ended chat and anything judged by a human, the reward model (or the implicit DPO reward, or the LLM judge) is still the only option. Modern post-training recipes therefore run both: Tülu 3 is SFT → DPO → RLVR.

## 6. The lineage in one table

| Year | Step | What it added | Source |
|---|---|---|---|
| 1952 | Bradley–Terry | pairwise comparisons → latent scores | Biometrika 39:324 |
| 2017 | Deep RL from preferences | reward predictor + RL, <1% labels | arXiv:1706.03741 |
| 2017 | PPO | clipped trust-region-style policy gradient | arXiv:1707.06347 |
| 2019 | LM fine-tuning from preferences | PPO + KL for text, 5k/60k comparisons | arXiv:1909.08593 |
| 2020 | Learning to summarize | 64.8k comparisons, RM 6.7B, overoptimization | arXiv:2009.01325 |
| 2022 | InstructGPT | SFT → RM → PPO, 1.3B beats 175B | arXiv:2203.02155 |
| 2022 | Anthropic HH | helpful/harmless RMs, online iteration | arXiv:2204.05862 |
| 2022 | Constitutional AI | self-critique + RLAIF | arXiv:2212.08073 |
| 2023 | DPO | closed form folds RM into the policy | arXiv:2305.18290 |
| 2023 | Llama 2 | 1M+ comparisons, two RMs, rejection sampling + PPO | arXiv:2307.09288 |
| 2023 | RLAIF | AI labels match human labels | arXiv:2309.00267 |
| 2023 | IPO | identity mapping, squared loss, anti-overfit | arXiv:2310.12036 |
| 2023 | UltraFeedback | 1M GPT-4 judgments, 250k dialogues | arXiv:2310.01377 |
| 2023 | Sycophancy | preference data rewards agreement | arXiv:2310.13548 |
| 2024 | KTO | binary feedback, prospect theory | arXiv:2402.01306 |
| 2024 | GRPO | group baseline, no critic | arXiv:2402.03300 |
| 2024 | RLOO | REINFORCE + leave-one-out beats PPO | arXiv:2402.14740 |
| 2024 | ORPO | odds ratio + SFT, no reference | arXiv:2403.07691 |
| 2024 | SimPO | length-normalized reward, margin, no reference | arXiv:2405.14734 |
| 2024 | Tülu 3 | open recipe: SFT, DPO, RLVR | arXiv:2411.15124 |
| 2025 | DeepSeek-R1 | pure RL with rule-based rewards | arXiv:2501.12948 |
| 2025 | DAPO / Dr. GRPO / GSPO | GRPO fixes: clipping, length bias, sequence ratio | arXiv:2503.14476, 2503.20783, 2507.18071 |

## 7. What actually survives

Stripping the names, the durable ideas are:

1. **Preference data is the fuel.** Algorithms move a few points; data quality moves the model. Every serious report says this in its own words.
2. **A scalar proxy is convenient and dangerous.** Bradley–Terry gives you one differentiable number per response, and Goodhart guarantees that optimizing it hard enough stops optimizing what you meant. The KL penalty, held-out reward models, ensembles and fresh human evals are all defenses against the same problem.
3. **Anchor to a reference.** Whether as a KL term in PPO/GRPO or as `π_ref` in the DPO denominator, every method keeps the policy near a known-good starting point.
4. **Online vs offline is a resource trade.** Sampling fresh responses finds new behavior but costs rollouts and a critic (or a group baseline); offline pairs are cheap but cannot explore.
5. **The choice between them depends on where the reward comes from.** A verifier (RLVR) favors online RL; a learned preference model favors either, depending on compute; subjective quality still needs preference data.

Open problems the sources keep repeating: reward hacking and overoptimization, sycophancy and length bias in preference data, judge bias when labels are synthetic, distribution shift between the RM's data and the policy's outputs, and the fact that human disagreement (~25%) sets a ceiling on how well any single reward model can match "human preferences" (Casper et al., 2023: https://arxiv.org/abs/2307.15217).

## 8. Recall

1. Why does the Bradley–Terry loss cancel the partition function in DPO?
2. What does the KL penalty protect against, and what breaks if it is too small?
3. Why does GRPO not need a value network?
4. Where does the "less than 1% of interactions" number come from, and why does it matter?
5. When would you pick DPO over PPO, and when the reverse?

<details><summary>Answers</summary>

1. `Z(x)` depends only on the prompt, so it appears identically in the winner's and loser's rewards and disappears in `r(x,y_w) − r(x,y_l)`.
2. Reward hacking and off-distribution degeneration: the RM is only accurate near its training data. Too small a `β` lets the policy exploit the proxy and lose fluency; too large and it barely moves.
3. The group mean (and standard deviation) of `G` sampled rewards is used as the baseline for the advantage, replacing the learned critic.
4. Christiano et al. (2017): human preference labels were needed on under 1% of the agent's environment interactions, making oversight affordable.
5. DPO when you have a fixed preference set, limited compute, and no easy verifier; PPO/GRPO when you can sample online and have a verifier or a strong RM.

</details>

## Sources

- Bradley, R. A. & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika* 39(3/4), 324–345. doi:10.2307/2334029
- Christiano et al. (2017). Deep reinforcement learning from human preferences. https://arxiv.org/abs/1706.03741
- Schulman et al. (2017). Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347
- Schulman et al. (2015). High-Dimensional Continuous Control Using Generalized Advantage Estimation. https://arxiv.org/abs/1506.02438
- Ziegler et al. (2019). Fine-Tuning Language Models from Human Preferences. https://arxiv.org/abs/1909.08593
- Stiennon et al. (2020). Learning to summarize from human feedback. https://arxiv.org/abs/2009.01325
- Ouyang et al. (2022). Training language models to follow instructions with human feedback. https://arxiv.org/abs/2203.02155
- Bai et al. (2022). Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback. https://arxiv.org/abs/2204.05862
- Bai et al. (2022). Constitutional AI: Harmlessness from AI Feedback. https://arxiv.org/abs/2212.08073
- Gao, Schulman & Hilton (2022). Scaling Laws for Reward Model Overoptimization. https://arxiv.org/abs/2210.10760
- Rafailov et al. (2023). Direct Preference Optimization. https://arxiv.org/abs/2305.18290
- Azar et al. (2023). A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO). https://arxiv.org/abs/2310.12036
- Zhao et al. (2023). SLiC-HF. https://arxiv.org/abs/2305.10425
- Touvron et al. (2023). Llama 2. https://arxiv.org/abs/2307.09288
- Lee et al. (2023). RLAIF vs. RLHF. https://arxiv.org/abs/2309.00267
- Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. https://arxiv.org/abs/2306.05685
- Cui et al. (2023). UltraFeedback. https://arxiv.org/abs/2310.01377
- Sharma et al. (2023). Towards Understanding Sycophancy in Language Models. https://arxiv.org/abs/2310.13548
- Casper et al. (2023). Open Problems and Fundamental Limitations of RLHF. https://arxiv.org/abs/2307.15217
- Huang et al. (2023). Secrets of RLHF in Large Language Models Part I: PPO. https://arxiv.org/abs/2307.04964
- Ethayarajh et al. (2024). KTO. https://arxiv.org/abs/2402.01306
- Hong et al. (2024). ORPO. https://arxiv.org/abs/2403.07691
- Meng et al. (2024). SimPO. https://arxiv.org/abs/2405.14734
- Shao et al. (2024). DeepSeekMath (GRPO). https://arxiv.org/abs/2402.03300
- Ahmadian et al. (2024). Back to Basics: REINFORCE / RLOO. https://arxiv.org/abs/2402.14740
- Chen et al. (2024). Self-Play Fine-Tuning (SPIN). https://arxiv.org/abs/2401.01335
- Yuan et al. (2024). Self-Rewarding Language Models. https://arxiv.org/abs/2401.10020
- Lambert et al. (2024). Tülu 3. https://arxiv.org/abs/2411.15124
- DeepSeek-AI (2025). DeepSeek-R1. https://arxiv.org/abs/2501.12948
- Yu et al. (2025). DAPO. https://arxiv.org/abs/2503.14476
- Liu et al. (2025). Understanding R1-Zero-Like Training (Dr. GRPO). https://arxiv.org/abs/2503.20783
- Zheng et al. (2025). Group Sequence Policy Optimization (GSPO). https://arxiv.org/abs/2507.18071
- Hu et al. (2025). REINFORCE++. https://arxiv.org/abs/2501.03262
- Schulman (2020). Approximating KL divergence. https://joschu.net/blog/kl-approx.html
- Hugging Face (2022). Illustrating RLHF. https://huggingface.co/blog/rlhf
