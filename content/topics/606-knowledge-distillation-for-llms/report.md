# 606 — Knowledge Distillation for LLMs

**Part:** Large Language Models
**Section:** Efficient Models — Quantization, Pruning & Distillation
**Status:** done

## What it is

Knowledge distillation (KD) trains a small **student** model on the behavior of a larger
**teacher** instead of, or in addition to, hard labels. For LLMs the teacher's "knowledge"
can arrive as:

- its next-token probability distribution (**logit distillation**),
- text it wrote (**sequence distillation**),
- per-token feedback on text the student wrote (**on-policy distillation**),
- its chain-of-thought (**reasoning-trace distillation**).

It is used to cut cost and latency, to transfer a skill (reasoning, instruction following,
a house style), to recover quality after pruning or quantization, and to build draft models
for speculative decoding. The classic formulation is Hinton et al. (2015), which trains the
student on the teacher's softened class distribution.

## The classic recipe

Given teacher logits `z_T` and student logits `z_S`, softmax both at temperature `T`:

```
p_T = softmax(z_T / T)        p_S = softmax(z_S / T)
loss = alpha * CE(z_S, y) + (1 - alpha) * T^2 * KL(p_T || p_S)
```

- `T = 1` is the ordinary distribution; `T > 1` flattens it so the small "wrong"
  probabilities become visible. Those ratios are what people call **dark knowledge**: a
  digit that looks a little like another digit teaches more than a one-hot label.
- The soft gradient carries a `1/T^2` factor, so implementations multiply the soft loss by
  `T^2` to keep the hard/soft balance fixed when `T` changes (Hinton et al., 2015, §2).
- In the high-temperature limit, matching soft targets is equivalent to matching
  zero-meaned logits with squared error (Hinton et al., 2015, §2.1).

### Forward vs reverse KL

With `p` = teacher and `q` = student:

| Divergence | Direction | Behavior | Risk |
| - | - | - | - |
| Forward KL | `KL(p || q)` | mode-covering: mass wherever the teacher has mass | with a small student it smears mass over regions the teacher says are impossible |
| Reverse KL | `KL(q || p)` | mode-seeking: prefers a few teacher modes, avoids the teacher's void regions | can collapse onto a few modes and lose diversity |

MiniLLM argues reverse KL is the right objective for generative LMs; GKD and Thinking
Machines use reverse KL for their on-policy runs.

## Four signal levels

| Signal | What the student receives | Teacher access | Cost | Typical use |
| - | - | - | - | - |
| Logit / token-level | full or top-k distribution at each token | weights or a logit API | memory `O(B·T·V)` | compression, pretraining, strong-to-weak |
| Sequence / off-policy | teacher-sampled text | samples only | cheap | instruction data, reasoning traces |
| On-policy | teacher's score on *student* tokens | logits + student rollouts | rollouts | closing exposure bias, reasoning |
| Reasoning trace | long chain-of-thought sequences | samples only | cheap-ish | transferring reasoning strategy |

## Logit distillation for LLMs

Mechanics:

- Teacher and student share a vocabulary, so the per-token KL is well defined. Different
  tokenizers force sequence-level distillation or a vocabulary-alignment trick.
- Full-vocabulary soft targets are huge: `V` is 32k-256k, and every token position keeps a
  vector. Common tricks: keep only the top-k logits, chunk the loss, store teacher logits on
  disk, and keep the temperature low enough that the tail stays meaningful.
- Temperature decides how much of the tail matters. Too high and the tail is noise; too low
  and it is just hard labels.

**MiniLLM** (Gu et al., ICLR 2024)

- Replaces forward KL with reverse KL.
- Optimizes it on-policy with policy gradient, because the expectation is over student
  samples.
- Stabilizers: single-step decomposition (lower variance), teacher-mixed sampling (avoids
  reward hacking), length normalization (no empty or short answers).
- Scales from 120M to 13B. LLaMA-7B distilled from LLaMA-13B in under 10 hours on 16 V100s.
- Reports lower exposure bias, better calibration and better long-form generation than
  sequence-level KD.

**GKD** (Agarwal et al., ICLR 2024)

- The student generates sequences; the teacher labels each token; the loss can be forward
  KL, reverse KL or generalized JSD.
- Relative gains over the improvements of baseline KD methods: 2.1x summarization, 1.7x
  translation, 1.9x arithmetic.
- Task-agnostic: +2% absolute on BBH, +1% on MMLU.
- Can be combined with RL fine-tuning of the student.

**DistiLLM** (Ko et al., ICML 2024)

- Skew KL, an interpolation between forward and reverse KL, with a stable gradient and a
  bounded approximation error.
- Adaptive off-policy schedule: use student-generated outputs only when the validation loss
  says they help.
- Up to 4.3x training speedup; always-on on-policy generation can cost up to 5.5x runtime.

**Qwen3** (Qwen Team, 2025)

- The small models (0.6B-14B dense and 30B-A3B MoE) are trained by **strong-to-weak
  distillation** instead of running the whole four-stage post-training recipe.
- Phase 1, off-policy: teacher responses in `/think` and `/no_think` modes.
- Phase 2, on-policy: the student generates, then aligns its logits with Qwen3-32B or
  Qwen3-235B-A22B by KL.
- Distillation beat RL at roughly 1/10 of the GPU hours, and it raised pass@64 while RL did
  not.

**Gemma 2** (Gemma Team, 2024)

- The 2B and 9B models were pretrained with KD instead of next-token prediction.
- The objective is per-token cross-entropy to the teacher distribution, not a
  temperature-tuned KL.
- They trained on more than 50x the compute-optimal token quantity, to simulate training
  beyond the available data.

## Sequence distillation

The teacher writes text and the student does SFT on it. It is the oldest and cheapest
channel, and today it is the main way reasoning is transferred.

**Sequence-level KD** (Kim & Rush, 2016)

- Word-level KD matches per-token distributions; sequence-level KD trains on
  teacher-generated sequences.
- Best student: 10x faster than the teacher with little loss; +4.2/+1.7 BLEU over the no-KD
  baseline (greedy/beam); with pruning, 13x fewer parameters for -0.4 BLEU.
- The teacher's sequences "eliminate the need for beam search", even for the teacher.

**Explanation traces**

- **Orca** (Mukherjee et al., 2023): a 13B student imitates GPT-4's explanation traces,
  step-by-step reasoning and complex instructions (with ChatGPT assistance). It beats
  Vicuna-13B by more than 100% on BBH, by 42% on AGIEval, and reaches parity with ChatGPT on
  BBH.
- **Distilling step-by-step** (Hsieh et al., 2023): ask the teacher for a rationale plus the
  label, train the small model on both. It beats standard finetuning with less data, and
  small models can beat larger LLMs.
- **Phi lineage**: the earlier Phi models largely distilled GPT-4 capabilities (Phi-4
  report). Phi-4 itself surpasses its teacher on STEM QA, evidence that data generation and
  post-training go beyond plain distillation.

**Reasoning traces**

- **DeepSeek-R1** (2025): 800k R1-generated samples, SFT only (no RL), 2-3 epochs, 32k
  context, batch 64. DeepSeek-R1-Distill-Qwen-1.5B scores 28.9 AIME 2024 / 83.9 MATH-500 /
  33.8 GPQA / 16.9 LiveCodeBench; the 32B scores 72.6 / 94.3 / 62.1 / 57.2; Llama-70B scores
  70.0 AIME.
- Distillation beat RL on the same 32B base: 72.6 vs 47.0 AIME. Gains grow with student
  size.
- **s1** (Muennighoff et al., 2025): 1,000 curated questions with Gemini Thinking traces,
  SFT for 26 minutes on 16 H100s, 53.6% of traces graded correct; budget forcing at test
  time controls thinking length.
- **LIMO** (Ye et al., 2025): 800 curated samples from strong reasoning models;
  Qwen2.5-32B-Instruct reaches 63.3 AIME24 / 95.6 MATH500, beating models trained on 100x
  more data.
- **OpenThoughts3** (Guha et al., 2025): 1.2M examples from QwQ-32B after 1,000+ controlled
  experiments. OpenThinker3-7B: 53% AIME 2025, 51% LiveCodeBench, 54% GPQA Diamond,
  +15.3/+17.2/+20.5 over DeepSeek-R1-Distill-Qwen-7B.
- OpenThoughts findings: sampling many answers per question multiplies the data (16x+); the
  strongest benchmark model is not always the best teacher (QwQ-32B beat R1); extra answer
  verification gave no significant gain there; a few high-quality question sources beat
  many.

**What transfers, what does not**

- Transfers: format, decomposition habits, verification and reflection, backtracking,
  length control.
- Does not reliably transfer: raw capacity, knowledge the student never had, or the ability
  to exceed the teacher. Distillation is a ceiling; RL is how the teacher itself got there.
- Trace-quality problems: wrong final answers (s1 keeps some), verbosity, teacher-specific
  style, benchmark contamination. Filter with a verifier where possible, dedupe, and
  balance difficulty and length.

## On-policy distillation

The problem it fixes: off-policy SFT trains the student on contexts the teacher visits. At
inference the student visits its own, error-compounding contexts (exposure bias).
On-policy distillation samples from the student and asks the teacher to grade those samples.

Mechanically:

1. Roll out `y ~ pi_theta(. | x)`.
2. At every token compute the teacher distribution `p(. | y_<t, x)` and the student `q_theta`.
3. Loss is `sum_t D(q_theta(. | y_<t) || p(. | y_<t))` for a chosen divergence, usually
   reverse KL.
4. Backprop only through the student. With a differentiable teacher this is a dense
   token-level reward, and the gradient flows through `q` directly, no policy-gradient
   estimator needed. With an API teacher that returns scores only, you are back to
   REINFORCE-style estimation (MiniLLM's setting).

Why it is efficient:

- The teacher's signal is dense: every token is graded, unlike RL's one reward per sequence.
- Thinking Machines (Lu, 2025), on Qwen3-8B: on-policy distillation recovered an RL-trained
  teacher in 7-10x fewer gradient steps, about 50-100x compute efficiency, with per-token
  reverse KL.
- Their SFT baseline reached 60% AIME 2024 after 400k prompts, and extrapolates to about 2M
  prompts for 70%; on-policy distillation gets there from far fewer prompts.
- Qwen3 uses it as phase 2 of strong-to-weak.

Costs and stabilizers:

- Rollouts dominate the cost (DistiLLM measured up to 5.5x).
- Teacher-mixed sampling and length normalization (MiniLLM).
- Warm start from SFT; pure on-policy from scratch is unstable.
- Stop-gradient the teacher, tune temperature, and consider top-k.
- The capacity gap: a much larger teacher's distribution can be too sharp for the student;
  tempering or a middle-sized teacher helps.

## Reasoning-trace distillation

This is sequence distillation specialized to long chain-of-thought. The recipe:

1. Pick a teacher that reasons well on the domain (or several).
2. Sample many traces per problem at non-zero temperature.
3. Verify final answers when a checker exists; keep correct ones (or keep some wrong ones
   if the process is what you want to teach, as s1 does).
4. Dedupe, balance difficulty and length, and hold out benchmarks for contamination checks.
5. SFT the student; optionally follow with on-policy correction or RL.

When to use what:

- Trace distillation is the cheapest strong baseline, and it often beats RL for small
  students (R1).
- RL from a verifiable reward can exceed the teacher and fixes the "only imitates" ceiling,
  at much higher compute and lower stability.
- 2026 practice is often distill first, then RL on the distilled model. R1's distilled
  models deliberately skipped RL; Qwen3 uses distillation and RL together.

## Beyond compression

- **Pruning + distillation**: Minitron (Muralidharan et al., 2024) prunes Nemotron-4 15B to
  8B/4B and retrains with distillation. Up to 40x fewer training tokens per model, 1.8x
  compute savings for the family, and up to +16% MMLU versus training from scratch.
- **Quantization**: distillation can recover accuracy after quantization, and the
  full-precision model is the teacher.
- **Speculative decoding**: EAGLE (Li et al., 2024) trains a draft model to regress the
  target model's next feature (second-to-top layer) with Smooth L1. The draft is a small
  distilled imitator of the target, trained on 2-4B tokens versus TinyLLaMA's 3000B.
- **Scaling**: Distillation Scaling Laws (Busbridge et al., 2025): with many students or an
  existing teacher, distillation beats supervised pretraining up to a compute level that
  grows with student size; with a single student and a teacher that must itself be trained,
  supervised learning is generally better.

## Practical checklist

1. Define the goal: compression (same skill, smaller), capability transfer (reasoning), or
   specialization (domain).
2. Choose the signal the teacher can give you: text (API), logits (weights), scores
   (on-policy), traces.
3. Build a held-out eval before training; a run that only lowers training loss can still
   lose on reasoning.
4. Start with sequence distillation; add logit KL if you own the teacher; add on-policy only
   after SFT works.
5. Tune temperature and `alpha` on a small run; keep the `T^2` factor.
6. Watch for copied teacher errors, verbosity, style over substance, forgetting and
   benchmark contamination.
7. Compare against a same-size model trained from scratch, not only against the teacher.

## Gotchas

- Distillation is not free capability: the student cannot exceed what its capacity and
  pretraining allow, and gains scale with student size (R1).
- A stronger teacher is not always a better teacher (OpenThoughts).
- Soft targets leak the teacher's calibration and biases, good and bad.
- Logit KD needs a shared tokenizer; a vocabulary mismatch forces sequence-level
  distillation or alignment tricks.
- On-policy can reward-hack the teacher's KL (mode collapse), hence teacher mixing and
  length normalization.
- Reasoning traces may be wrong; verify when you can.

## Sources

- Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network*, 2015: https://arxiv.org/abs/1503.02531
- Kim, Rush, *Sequence-Level Knowledge Distillation*, 2016: https://arxiv.org/abs/1606.07947
- Gu et al., *MiniLLM: On-Policy Distillation of Large Language Models*, ICLR 2024: https://arxiv.org/abs/2306.08543
- Agarwal et al., *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD), ICLR 2024: https://arxiv.org/abs/2306.13649
- Ko et al., *DistiLLM: Towards Streamlined Distillation for Large Language Models*, ICML 2024: https://arxiv.org/abs/2402.03898
- Xu et al., *A Survey on Knowledge Distillation of Large Language Models*, 2024: https://arxiv.org/abs/2402.13116
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, 2025: https://arxiv.org/abs/2501.12948
- Qwen Team, *Qwen3 Technical Report*, 2025: https://arxiv.org/abs/2505.09388
- Gemma Team, *Gemma 2: Improving Open Language Models at a Practical Size*, 2024: https://arxiv.org/abs/2408.00118
- Muennighoff et al., *s1: Simple Test-Time Scaling*, 2025: https://arxiv.org/abs/2501.19393
- Ye et al., *LIMO: Less is More for Reasoning*, 2025: https://arxiv.org/abs/2502.03387
- Guha et al., *OpenThoughts: Data Recipes for Reasoning Models*, 2025: https://arxiv.org/abs/2506.04178
- Mukherjee et al., *Orca: Progressive Learning from Complex Explanation Traces of GPT-4*, 2023: https://arxiv.org/abs/2306.02707
- Hsieh et al., *Distilling Step-by-Step!*, 2023: https://arxiv.org/abs/2305.02301
- Abdin et al., *Phi-4 Technical Report*, 2024: https://arxiv.org/abs/2412.08905
- Muralidharan et al., *Compact Language Models via Pruning and Knowledge Distillation* (Minitron), 2024: https://arxiv.org/abs/2407.14679
- Li et al., *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*, 2024: https://arxiv.org/abs/2401.15077
- Busbridge et al., *Distillation Scaling Laws*, 2025: https://arxiv.org/abs/2502.08606
- Lu, *On-Policy Distillation*, Thinking Machines Lab, 2025: https://thinkingmachines.ai/blog/on-policy-distillation/
