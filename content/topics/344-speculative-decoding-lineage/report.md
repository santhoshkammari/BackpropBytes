# 344 — Speculative decoding lineage

**Part:** 09 Large Language Models > Inference & Serving
**Status:** done
**Started:** 2026-12-20
**Method:** Read primary papers and serving-engine docs → trace the family tree → report

## The problem it solves: decoding is memory-bound

An LLM generates one token at a time. Each token needs one full forward pass, and that pass must read every weight of the model from GPU memory. The arithmetic per token is tiny compared to the bytes moved, so a single-request decode sits far below the GPU's compute peak: it is bound by **memory bandwidth**, not by math (Lookahead paper, arXiv 2402.02057; the same argument opens the serving long read in `content/book/ch12/08-llm-production-serving-inference.md`).

That gap is the whole opportunity. If the GPU is idle on math while it waits for weights, then checking several candidate tokens in one pass is almost free: the same weights are read once, and the extra tokens add work that the chip had spare. Speculative decoding exploits exactly this: **guess several tokens cheaply, then let the big model check them all at once.**

## The core trick: draft, then verify

The original formulation (Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding*, arXiv 2211.17192) uses two models:

- a small, fast **draft model** `Mq`, which approximates the target,
- the large **target model** `Mp`, whose output distribution we actually want.

One round:

1. The draft model autoregressively proposes `γ` tokens.
2. The target model runs **once** over the prompt plus all `γ` proposals in parallel, producing `p` (target distribution) at every position.
3. A left-to-right accept/reject walk keeps a prefix of the proposals and, at the first rejection, samples a replacement from the target.
4. The accepted prefix plus the replacement token are emitted, and the loop repeats.

The draft is only a guess; the target decides. This is why the method is attractive: done correctly, **the output distribution is exactly the target model's**.

### Exactness: the rejection rule

Both original papers derive the same rule (arXiv 2211.17192 §2.2–2.3; Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, arXiv 2302.01318).

For a draft token `x` drawn from `q`:

- accept with probability `min(1, p(x) / q(x))`,
- if rejected, sample from the residual distribution, proportional to `max(0, p − q)`.

If `q` overweights a token relative to `p`, that token is accepted less often; if it underweights, it is always accepted. The residual corrects the mass the draft got wrong. The result is that each emitted token is distributed as `p`, not `q`. Chen et al. describe it as a modified rejection sampling scheme that preserves the target distribution "within hardware numerics" (arXiv 2302.01318). This is the property that separates speculative decoding from a lossy approximation: greedy or "typical acceptance" variants are faster to tune but no longer sample from the target.

### The acceptance math

Let the acceptance rate be `α`. For a draft of `γ` tokens, the expected number of tokens emitted per round is

```
E[tokens] = (1 − α^(γ+1)) / (1 − α)
```

and the expected wall-clock speedup, with `c` = draft cost / target cost, is

```
speedup = (1 − α^(γ+1)) / ((1 − α)(γc + 1))
```

(arXiv 2211.17192). Two forces pull against each other: a larger `γ` amortizes the target pass over more proposals, but it also spends more draft compute and the tail of the draft is more likely to be rejected. There is an optimal `γ` for a given `α` and `c`; the paper reports 2–3× on T5-XXL. Chen et al. report 2–2.5× on Chinchilla 70B (arXiv 2302.01318).

`α` itself is a distribution distance: `α = Σ_x min(p(x), q(x)) = 1 − D_LK(p, q)`, the total-variation (half L1) distance between draft and target. The better the draft mimics the target, the faster the whole thing gets. That single sentence drives the rest of the lineage.

## Branch 1: a second model does the drafting

The original design (arXiv 2211.17192; arXiv 2302.01318) assumes you can obtain a `Mq` that is both much cheaper than `Mp` and close to it. That is easy in some settings (a small model of the same family) and awkward in others: you must train, tune, and serve a second model, and its KV cache must be managed too. The approximation quality also drifts with the target: a drafter distilled for one checkpoint does not transfer to the next.

The straightforward fix is distillation: train the small model on the big model's outputs. The lineage then splits by **what plays the role of the draft**, which is the axis this topic is really about.

## Branch 2: no second model (self-drafting)

Several lines remove the separate drafter by making the target model (or a cheap part of it) propose its own candidates.

### Medusa: extra decoding heads

Medusa (Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, arXiv 2401.10774) keeps one backbone and adds several decoding heads on top of the last hidden state. Each head predicts the token some number of steps ahead: head `k` predicts position `t+k`. Each head is a single feed-forward layer plus a residual, with `W1` zero-initialised and `W2` tied to the LM head, so at initialisation the heads are a no-op and training starts from the base model's behaviour.

The heads produce a set of candidates, which form a **tree** rather than a single chain. A tree-attention mask lets the target verify every path in one forward pass, sharing the prefix computation. Two training modes are reported: Medusa-1 keeps the backbone frozen (2.2×+), Medusa-2 trains heads and backbone together with a careful recipe (2.3–2.8×). Medusa also popularised **typical acceptance** as a cheaper alternative to rejection sampling: keep tokens whose probability is "typical" under the target, which is heuristic and therefore lossy. Self-distillation generates the training targets from the model itself.

### Lookahead decoding: Jacobi iteration, no draft model at all

Lookahead decoding (Fu, Bailis, Stoica, Zhang, arXiv 2402.02057; LMSYS blog, 2023-11-21) takes the most literal route: **no draft model and no data store**. It runs Jacobi-style fixed-point iteration on the sequence. Given the last `n` tokens, it guesses the next `n` by iterating in parallel, keeps a **2-D window** of size `W` (lookahead steps) × `N` (n-grams), and pools the candidates into an n-gram pool. A verification branch then scores many pooled n-grams in a single masked forward pass, and accepted n-grams are appended. The paper reports 1.5–2.3× latency reduction and up to 4× at strong scaling. The insight is that the LLM already contains an implicit n-gram model: feed it its own past and it will fill in plausible continuations, which the verification pass then checks.

### n-gram / suffix drafting: the prompt is the draft

The cheapest drafter of all is the text already in front of the model. Prompt-lookup (n-gram) decoding matches the last few tokens against earlier text (the prompt, or the generated output) and proposes the continuation that followed the match. Suffix decoding does the same with a suffix automaton. No model, no training, no extra memory — just a lookup table and the normal verification pass. vLLM exposes both as `ngram` and `suffix` under `--speculative-config` (https://docs.vllm.ai/en/latest/features/speculative_decoding/). These help most on tasks that quote or repeat input: summarisation, RAG answers, code edits, rewriting.

## Branch 3: feature-level drafting, the EAGLE line

EAGLE is the branch that made speculative decoding a default in serving engines, and its three versions are a compact lesson in how a good idea gets scaled.

### EAGLE: draft in feature space, reuse the target's head

EAGLE (Li, Wei, Zhang, Zhang, *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*, arXiv 2401.15077) makes two observations.

1. **Autoregression at the feature level is easier than at the token level.** Instead of predicting the next token, the drafter predicts the target's next hidden feature, at the second-to-top layer. Features carry more information than a single sampled token, so the prediction is less noisy.
2. **Feature uncertainty comes from sampling.** At position `t` the target's feature depends on the token chosen at `t`. If the drafter is given feature `t` and the *embedding of the token at `t+1`*, that uncertainty is resolved. EAGLE therefore advances the token sequence by one step relative to the features.

The drafter is a single decoder layer. It consumes the target's feature plus the shifted token embedding, predicts the next feature, and then **reuses the target model's LM head** to turn that feature into a token distribution. Reusing the head is a strong alignment trick: the drafter can only ever produce tokens in the target's own vocabulary geometry. Drafting is done as a tree, verified with tree attention. The paper reports 2.7–3.5× on LLaMA2-Chat 70B.

### EAGLE-2: make the tree dynamic

EAGLE-2 (arXiv 2406.16858) attacks a hidden waste: EAGLE-1 used a **static** draft tree, implicitly assuming every draft token has the same acceptance rate. In reality acceptance is strongly **context-dependent** (the paper's motivating observation): after a predictable span the tree could be deep, after an uncertain one it should be wide and shallow.

EAGLE-2 uses the draft model's own **confidence** as an estimate of acceptance. It expands the tree by value: a node's value `V_i` is the product of the confidences along its path, so deeper, less certain paths are worth less. Expansion and reranking allocate the token budget to the highest-value nodes. The result is a context-aware tree at the same verification cost. Reported: 3.05–4.26×, 20–40% faster than EAGLE-1.

### EAGLE-3 (2025): training-time test and multi-layer fusion

EAGLE-3 (Li, Wei, Zhang, Zhang, *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*, arXiv 2503.01840) removes two ceilings that capped EAGLE-2.

**Ceiling 1: the training/inference mismatch.** A drafter is trained on single-step predictions, but at inference it runs several steps and feeds its own outputs back. Errors compound in a way training never saw. EAGLE-3 introduces **training-time test (TTT)**: during training it simulates multi-step drafting, feeding the drafter's own predictions back with adjusted attention masks, so the model is optimised on the distribution it will actually face. This is the same "test the way you train" idea that later shows up across inference-time methods.

**Ceiling 2: the feature-prediction loss.** EAGLE-1/2 trained the drafter to regress the target's top-layer feature. EAGLE-3 drops that objective and **directly predicts tokens** (cross-entropy against the target's distribution). Feature regression optimises a proxy; token prediction optimises the thing that actually determines acceptance.

It also changes *which* features the drafter sees. Instead of only the top layer, EAGLE-3 fuses **low-, mid- and high-level features**: it concatenates them and passes them through a fully connected layer back to the hidden size. Low layers carry local syntax, high layers carry semantics, and the drafter benefits from both.

EAGLE-3 keeps EAGLE-2's dynamic tree. Reported: up to 6.5× speedup, about 1.4× over EAGLE-2. On H100 with LLaMA-3.1-8B on MT-bench in SGLang, batch size 1: 158.34 tok/s baseline, 244.10 EAGLE-2, 373.25 EAGLE-3; at batch 64 EAGLE-3 gives 1.38× throughput over EAGLE-2.

## What the tree buys you

A chain draft verifies `γ` tokens in one target pass. A tree draft verifies many *paths* in one target pass, because tree attention computes each node against its ancestors only. The target pass is bandwidth-bound, so a wider tree is nearly free in the low-batch regime; what grows is the KV-cache footprint and the attention compute for the extra nodes.

```mermaid
flowchart LR
  A["chain: one path<br/>γ = 4"] --> V["1 target pass"]
  B["tree: 4 paths<br/>up to depth 4"] --> V
  V --> O["accepted prefix<br/>+ 1 resampled token"]
```

The trade is batch-dependent. At batch 1 there is spare compute, so trees win. At high QPS the GPU is already compute-saturated by batching, and speculative verification competes for the same FLOPs; it can lower throughput even while lowering latency. That is why vLLM ships **dynamic speculative decoding** and **adaptive verification**: adjust the number of speculative tokens (or turn speculation off) as the batch fills up (https://docs.vllm.ai/en/latest/features/speculative_decoding/).

## Where it lives in serving engines

The lineage is now product surface, not just papers.

- **vLLM** exposes `--speculative-config` with methods `eagle`, `eagle3`, `mtp` (multi-token prediction), `draft_model`, `ngram`, `suffix` and `dflash`, plus dynamic speculative decoding and adaptive verification (https://docs.vllm.ai/en/latest/features/speculative_decoding/). Its EAGLE page documents drafter checkpoints such as `yuhuili/EAGLE-LLaMA3-Instruct-8B` (https://docs.vllm.ai/en/latest/features/speculative_decoding/eagle/).
- **SGLang** selects an algorithm with `--speculative-algorithm`: EAGLE, EAGLE-2, EAGLE-3, MTP, NGRAM, STANDALONE, DFlash and UNO are documented (https://docs.sglang.ai/advanced_features/speculative_decoding.html).
- **TensorRT-LLM** documents draft-target, NGram, Medusa, ReDrafter, EAGLE and Lookahead. EAGLE-1/2 run in the TensorRT engine; EAGLE-3 is supported through the PyTorch backend, including disaggregated serving (https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html).

The fact that all three major engines carry the same family of algorithms is the strongest evidence that the lineage converged: EAGLE-style feature drafters with dynamic trees are the default, with n-gram/suffix as the zero-cost fallback and Medusa/Lookahead as the historical alternatives.

## The lineage in one picture

```mermaid
flowchart TD
  S["Speculative decoding<br/>Leviathan 2023 · Chen 2023<br/>draft γ, verify in one pass, reject-sample"]
  S --> D["Separate draft model<br/>distilled small LM"]
  S --> SD["Self-drafting<br/>no second model"]
  S --> F["Feature-level drafting"]
  SD --> M["Medusa 2024<br/>extra heads + tree attention"]
  SD --> L["Lookahead 2024<br/>Jacobi iteration + n-gram pool"]
  SD --> N["n-gram / suffix<br/>prompt itself is the draft"]
  F --> E1["EAGLE 2024<br/>one layer, target LM head, static tree"]
  E1 --> E2["EAGLE-2 2024<br/>dynamic tree from draft confidence"]
  E2 --> E3["EAGLE-3 2025<br/>training-time test, token loss,<br/>multi-layer feature fusion"]
```

## When it helps and when it hurts

- **Acceptance is task-dependent.** Code, structured output and quoted text (high predictability) accept a lot; open-ended creative text accepts less. The speedup follows `α` directly.
- **Batch size matters more than people expect.** At batch 1 it is a latency win. At high QPS it can be a throughput loss, which is why engines gate it dynamically.
- **Exactness is a choice.** Rejection sampling keeps the target distribution; typical acceptance and greedy tree walks do not. Know which one an engine is running.
- **The drafter is a maintenance cost.** A separate draft model must be retrained when the target changes; EAGLE-style drafters ride on the target's features and head, which is part of why they won.
- **Tree verification grows KV cache.** Every candidate node is a sequence to attend over; prefix sharing keeps it manageable but not free.

## What to read next

- The two originals side by side: arXiv 2211.17192 (with the speedup formula) and arXiv 2302.01318 (with the rejection-sampling proof).
- The survey: Xia et al., *Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding*, arXiv 2401.07851.
- EAGLE-3 (arXiv 2503.01840) for the training-time-test idea, which generalises well beyond speculative decoding.
- The serving long read in this repo: `content/book/ch12/08-llm-production-serving-inference.md`, for how speculation sits next to KV cache, paged attention and continuous batching.

## Sources

- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* arXiv 2211.17192. https://arxiv.org/abs/2211.17192
- Chen, Borgeaud, Irving, Lespiau, Sifre, Jumper. *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv 2302.01318. https://arxiv.org/abs/2302.01318
- Xia et al. *Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding.* arXiv 2401.07851. https://arxiv.org/abs/2401.07851
- Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* arXiv 2401.10774. https://arxiv.org/abs/2401.10774
- Fu, Bailis, Stoica, Zhang. *Break the Sequential Dependency of LLM Inference Using Lookahead Decoding.* arXiv 2402.02057. https://arxiv.org/abs/2402.02057 ; LMSYS blog: https://lmsys.org/blog/2023-11-21-lookahead-decoding/
- Li, Wei, Zhang, Zhang. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.* arXiv 2401.15077. https://arxiv.org/abs/2401.15077
- Li, Wei, Zhang, Zhang. *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees.* arXiv 2406.16858. https://arxiv.org/abs/2406.16858
- Li, Wei, Zhang, Zhang. *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test.* arXiv 2503.01840. https://arxiv.org/abs/2503.01840
- vLLM speculative decoding docs. https://docs.vllm.ai/en/latest/features/speculative_decoding/
- SGLang speculative decoding docs. https://docs.sglang.ai/advanced_features/speculative_decoding.html
- TensorRT-LLM speculative decoding docs. https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html

## Relationship to the lane

This sits in **Inference & Serving** (part 09). It builds on KV cache and batching (topics 342, 343): speculation is a scheduling trick on top of the same memory-bound decode loop, and its cost model only makes sense once you know that decode is bandwidth-bound and that batching changes the compute/memory balance. It feeds into serving engines (topic 345), where the algorithms become flags.
