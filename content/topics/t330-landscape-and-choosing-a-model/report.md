# 330 — Landscape and choosing a model

**Part:** 09 Large Language Models > Architecture & Model Families > Landscape and choosing a model
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What this topic is for

By 2025 there were hundreds of named language models and only a handful of real
decisions behind the list: who can see your data, how much a task costs, how hard the
task is, and how much control you need. This note maps the major families, then turns
the map into a repeatable way to pick one.

The short version: **architecture has converged, so the choice is now about
post-training, scale, price, license and ecosystem, not about which block is inside.**
The decoder block (pre-norm RMSNorm, RoPE, GQA, SwiGLU) is shared across families; the
differences that matter to a buyer are data, alignment, sparsity, context length,
modalities and terms of use (book chapter: `content/book/ch12/02-llm-families-architecture.md`).

## 1. The broader landscape

### Claude (Anthropic)

Closed-weight, API-only family from Anthropic. The line runs Claude 3 (Haiku,
Sonnet, Opus, March 2024) → Claude 3.5 (Sonnet June 2024, upgraded Sonnet plus Haiku
and computer use October 2024) → Claude 3.7 Sonnet (February 2025) → Claude 4
(Opus 4 and Sonnet 4, May 2025) → Sonnet 4.5 (September 2025) → Opus 4.5
(November 2025).

What the family is known for changes with the release, but the through-lines are
long-context work (200K at Claude 3 launch, with inputs over 1M demonstrated),
coding and agentic tool use (SWE-bench Verified rose from 33.4% to 49.0% between the
June and October 2024 Sonnets), and safety/interpretability research. Anthropic does
not publish weights or architecture details.

- Claude 3 family: three models, 200K context, $15/$75 (Opus), $3/$15 (Sonnet),
  $0.25/$1.25 (Haiku) per million input/output tokens:
  https://www.anthropic.com/news/claude-3-family
- Claude 3.5 Sonnet, June 2024, $3/$15, 200K context, twice the speed of Claude 3
  Opus: https://www.anthropic.com/news/claude-3-5-sonnet

### Gemini (Google DeepMind)

Closed-weight flagship family, with an open-weight sibling line (Gemma) built from
the same research. Gemini is the clearest example of a **multimodal-first** product:
Gemini 1.0 was announced as natively multimodal across text, code, audio, image and
video, in Ultra, Pro and Nano sizes (December 2023).

The line: Gemini 1.0 (December 2023) → Gemini 1.5 (February 2024, MoE, up to 1M
tokens) → Gemini 2.0 (December 2024, "agentic era", native image and audio output)
→ Gemini 2.5 (March 2025, thinking models) → Gemini 3 (November 2025, with a Deep
Think mode).

- Gemini 1.0, Ultra/Pro/Nano, natively multimodal:
  https://blog.google/technology/ai/google-gemini-ai/
- Gemini 1.5, MoE and 1M-token context:
  https://blog.google/technology/ai/google-gemini-next-generation-model-february-2024/
- Gemini 2.0, native image/audio output and agents:
  https://blog.google/technology/google-deepmind/google-gemini-ai-update-december-2024/
- Gemini 2.5, a thinking model:
  https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/
- Gemini 3, Deep Think and Antigravity:
  https://blog.google/products/gemini/gemini-3/

### DeepSeek

Chinese lab (DeepSeek-AI, backed by High-Flyer) that became the reference point for
**cost efficiency** in open-weight models. Its architectural signature is
Multi-head Latent Attention (MLA) plus a fine-grained Mixture-of-Experts (DeepSeekMoE)
(https://arxiv.org/abs/2405.04434).

The line: DeepSeek-V2 (May 2024, 236B total / 21B active) → DeepSeek-V3 (December
2024, 671B / 37B) → DeepSeek-R1 (January 2025, reasoning via RL, MIT license) →
V3.2-Exp (September 2025, sparse attention and a 50%+ API price cut).

### Phi (Microsoft)

Small models built on the thesis that **data quality beats parameter count**.
Phi-3-mini is 3.8B parameters, trained on 3.3T tokens of filtered web plus synthetic
data, and scored 69% on MMLU and 8.38 on MT-Bench while running on a phone
(https://arxiv.org/abs/2404.14219). Phi-4 is 14B parameters, uses synthetic data
throughout training, and the authors report it surpassing its GPT-4 teacher on
STEM-focused QA (https://arxiv.org/abs/2412.08905). Phi-4-mini / Phi-4-multimodal
(3.8B) add vision and speech through LoRA adapters and modality routers
(https://arxiv.org/abs/2503.01743).

### The rest of the board

- **OpenAI**: GPT-4o (May 2024) accepts text, audio, image and video and emits text,
  audio and image (https://openai.com/index/hello-gpt-4o/); o1 (September 2024) was
  the first widely used RL-trained reasoning model
  (https://openai.com/index/learning-to-reason-with-llms/).
- **Meta Llama**: the open-weight volume leader. Llama 3 (April 2024, 8B/70B),
  Llama 3.1 (405B dense, 128K context), Llama 4 (April 2025, MoE, Scout and
  Maverick at 17B active, Scout with a 10M context)
  (https://ai.meta.com/blog/meta-llama-3/, https://ai.meta.com/blog/llama-4-multimodal-intelligence/).
- **Mistral**: Mistral 7B (September 2023) was the proof that a small model with GQA
  and sliding-window attention could beat Llama 2 13B under Apache 2.0
  (https://mistral.ai/news/announcing-mistral-7b).
- **Qwen** (Alibaba) and **Gemma** (Google) are covered below and in the open-weights
  section.

## 2. Claude 3.5 and Claude 4

The Claude 3.5 → Claude 4 arc is the cleanest example of the 2024-2025 shift from
"chat model" to "agent that works for hours".

**Claude 3.5 Sonnet (June 2024).** Priced like the mid-tier Claude 3 Sonnet ($3/$15),
but scored above Claude 3 Opus on many evaluations while running about 2x faster.
It introduced Artifacts, a side panel for code and documents
(https://www.anthropic.com/news/claude-3-5-sonnet).

**The October 2024 refresh.** The upgraded 3.5 Sonnet raised SWE-bench Verified from
33.4% to 49.0%, and Claude 3.5 Haiku reached 40.6% on the same benchmark. Public
computer use (beta) arrived: the model could look at a screen, move a cursor, click
and type (https://www.anthropic.com/news/3-5-models-and-computer-use). This is the
moment "agent" stopped meaning a demo and started meaning an API.

**Claude 3.7 Sonnet (February 2025).** Anthropic's first **hybrid reasoning** model:
one model that answers instantly or produces extended, visible step-by-step thinking,
priced the same in both modes ($3/$15, thinking tokens included). Claude Code entered
research preview (https://www.anthropic.com/news/claude-3-7-sonnet).

**Claude 4 (May 2025).** Opus 4 and Sonnet 4, both hybrid. Opus 4 scored 72.5% on
SWE-bench Verified and 43.2% on Terminal-bench; Sonnet 4 scored 72.7% on SWE-bench.
Pricing stayed at $15/$75 for Opus and $3/$15 for Sonnet. Extended thinking could now
call tools (web search) mid-thought, and Claude Code became generally available
(https://www.anthropic.com/news/claude-4).

**After Claude 4.** Sonnet 4.5 (September 2025) at $3/$15 pushed coding and agentic
work further and shipped the Claude Agent SDK; Opus 4.5 (November 2025) cut the
Opus price to $5/$25 per million tokens
(https://www.anthropic.com/news/claude-sonnet-4-5, https://www.anthropic.com/news/claude-opus-4-5).

The lessons: (1) a mid-tier model can beat last year's flagship; (2) a single hybrid
model can replace a separate "fast" and "reasoning" model; (3) agentic coding, not
chat quality, drove the price/performance race in 2025; (4) prices for the same tier
keep falling ($15/$75 → $5/$25 for Opus within six months).

## 3. The Gemini multimodal ecosystem

Gemini is not one model; it is a product surface:

- **Models**: Ultra/Pro/Nano (1.0), then Flash/Pro variants, plus 2.5 and 3 series.
- **Developer access**: AI Studio and Vertex AI; a Gemini API through Google Cloud.
- **Consumer surfaces**: the Gemini app and Android, plus Search, Workspace and
  Chrome integrations. Google reported the Gemini app at 650 million monthly users
  in November 2025 (https://blog.google/products/gemini/gemini-3/).
- **Agents**: Project Astra (a live camera/assistant), Project Mariner (browser
  control), Jules (async coding agent), and Antigravity (an agentic development
  platform launched with Gemini 3)
  (https://blog.google/technology/google-deepmind/google-gemini-ai-update-december-2024/,
  https://blog.google/products/gemini/gemini-3/).
- **On-device**: Gemini Nano on Android/Pixel.
- **Open sibling**: Gemma, the open-weight line built from Gemini research
  (https://arxiv.org/abs/2403.08295).

Why it matters for a buyer: if your stack is Google Cloud, Workspace or Android,
Gemini has the shortest integration path. The cost is lock-in to Google's terms and
pricing, and fewer options to self-host.

## 4. Qwen capabilities

Alibaba's Qwen is the most prolific open-weight family, and a good case study in
breadth.

- **Qwen2 (June 2024)**: five dense/MoE sizes from 0.5B to 72B, GQA everywhere,
  27 additional languages, up to 128K context on the 7B/72B instruct models
  (https://qwenlm.github.io/blog/qwen2/, https://arxiv.org/abs/2407.10671).
- **Qwen2.5 (September 2024)**: 0.5B to 72B dense, 18T training tokens (up from 7T),
  MMLU 85+, HumanEval 85+, MATH 80+. Apache 2.0 except the 3B and 72B variants;
  Coder and Math siblings trained on domain-heavy corpora (5.5T code tokens for
  Coder) (https://qwenlm.github.io/blog/qwen2.5/, https://arxiv.org/abs/2412.15115).
- **Qwen3 (2025)**: 0.6B to 235B (MoE flagship 235B-A22B and 30B-A3B), hybrid
  thinking/non-thinking modes with a thinking budget, multilingual support expanded
  from 29 to 119 languages and dialects, all Apache 2.0
  (https://qwenlm.github.io/blog/qwen3/, https://arxiv.org/abs/2505.09388).
- **Qwen3-Coder**: 480B-A35B, 256K native context and 1M with YaRN, positioned
  against Claude Sonnet 4 on agentic coding
  (https://qwenlm.github.io/blog/qwen3-coder/).
- **Qwen3-VL**: dense and MoE, Instruct and Thinking editions, 256K native context
  expandable to 1M, 32-language OCR, a visual agent that operates GUIs
  (https://github.com/QwenLM/Qwen3-VL).

The pattern: release many sizes, many modalities and permissive licenses, let the
community fine-tune, and win the default-model slot in tools like Ollama and vLLM.

## 5. DeepSeek cost efficiency

DeepSeek's advantage is architectural and financial at once.

**Architecture.** Multi-head Latent Attention compresses the KV cache into a latent
vector instead of storing full per-head keys and values. DeepSeekMoE routes each token
to a small set of fine-grained experts, so total parameters (capacity) are much larger
than activated parameters (compute per token).

**DeepSeek-V2 (May 2024)**: 236B total, 21B active, 128K context, 8.1T training
tokens. Versus DeepSeek 67B: 42.5% less training cost, 93.3% smaller KV cache, and
5.76x higher maximum generation throughput (https://arxiv.org/abs/2405.04434).

**DeepSeek-V3 (December 2024)**: 671B total, 37B active, 14.8T tokens, trained in
2.788M H800 GPU hours with no irrecoverable loss spikes. It added auxiliary-loss-free
load balancing and multi-token prediction. API price from February 2025: $0.27 per
million input tokens on a cache miss, $0.07 on a cache hit, $1.10 per million output
tokens (https://arxiv.org/abs/2412.19437, https://api-docs.deepseek.com/news/news1226).

The GPU-hour figure is the defensible one. At a $2 per H800-hour rental it implies
about $5.6M for the final training run; that dollar figure is an outside estimate,
not a number in the paper, and it excludes research, ablations, data and salaries.

**DeepSeek-R1 (January 2025)**: reasoning emerged from large-scale RL with little
human-labeled reasoning data. Released under MIT, with six distilled small models;
the 32B and 70B distills were positioned at o1-mini level. API at launch: $0.14
(cache hit) / $0.55 (miss) per million input, $2.19 output
(https://arxiv.org/abs/2501.12948, https://api-docs.deepseek.com/news/news250120).

**V3.2-Exp (September 2025)**: DeepSeek Sparse Attention cut long-context compute,
and API prices fell by more than 50% immediately
(https://api-docs.deepseek.com/news/news250929, https://arxiv.org/abs/2512.02556).

**Why the cost is low.** Sparse activation means inference compute tracks 37B, not
671B, parameters. MLA keeps the KV cache small, so more requests fit per GPU. The
training recipe (FP8 mixed precision, efficient MoE communication) was engineered for
cost. The model is also open-weighted, so providers compete on serving it, which
drives API prices down further.

## 6. 2024-2025 trends

Six shifts explain most of the landscape change in two years.

**1. Reasoning and test-time compute.** o1 (September 2024) showed that RL-trained
chain-of-thought could trade inference tokens for accuracy. DeepSeek-R1 (January
2025), Claude 3.7, Gemini 2.5 and Qwen3 followed. Research had already shown that
test-time compute can beat scaling parameters under a fixed budget
(https://arxiv.org/abs/2412.16720, https://arxiv.org/abs/2408.03314). Practical
consequence: two models with the same price per token can differ 5-10x in cost per
answer because one generates thousands of hidden reasoning tokens.

**2. Sparse Mixture-of-Experts everywhere.** Mixtral 8x7B (December 2023) made MoE
mainstream; DeepSeek V2/V3, Llama 4 and Qwen3 use it. You get large total capacity
while paying compute for a fraction of it per token
(https://arxiv.org/abs/2401.04088, https://arxiv.org/abs/2401.06066).

**3. The price collapse.** Epoch AI measured the price to reach a fixed capability
level falling 9x to 900x per year depending on the benchmark; for GPT-4-level GPQA,
about 40x per year (https://epoch.ai/blog/llm-inference-price-trends). Better
architectures, competition, and open weights all push the same direction.

**4. Long context becomes standard.** Gemini 1.5 brought 1M tokens in February 2024;
Claude had 200K; Qwen reached 128K then 1M; Llama 4 Scout claims 10M. Context is now
a product spec, not a research result. Caveat: models often attend poorly to the
middle of a long context (https://arxiv.org/abs/2307.03172), so a big window is not a
substitute for retrieval.

**5. Native multimodality.** Gemini 1.0 was multimodal by design; GPT-4o made
any-to-any mainstream; Claude added vision and computer use; Phi-4-multimodal and
Qwen3-VL brought it to small and open models.

**6. The agent turn.** Computer use (October 2024), Claude Code (February 2025
preview, May 2025 GA), Gemini 2.0 agents (Astra, Mariner, Jules), and Antigravity
(November 2025) moved the unit of work from "one answer" to "a trajectory of tool
calls". This changed evaluation: SWE-bench, Terminal-bench and TAU-bench measure
multi-step behavior in a way MMLU never could.

Two supporting trends: **synthetic data and distillation** (Phi, R1 distills) and
**small models that punch up** (Phi-3-mini at 3.8B rivaling Mixtral 8x7B; Qwen3-4B
claimed to rival Qwen2.5-72B-Instruct).

## 7. Open vs. closed — the great divide

The words are slippery, so define them carefully.

**Closed weights**: you interact through an API or a hosted product; you cannot
download, inspect or fine-tune the model. Examples: Claude, Gemini (flagship), GPT-4o,
o1.

**Open weights**: the parameters are downloadable. You can run, fine-tune and
redistribute them subject to a license. Examples: Llama, Qwen, DeepSeek, Mistral,
Phi, Gemma.

**Open source AI**: weights *plus* the preferred form for modification. The Open
Source Initiative's Open Source AI Definition 1.0 requires the freedom to use,
study, modify and share, and says the preferred form includes sufficiently detailed
data information, the code, and the parameters
(https://opensource.org/ai/open-source-ai-definition).

By that definition most "open" models are open-weight, not open-source. The
differences are in the licenses:

| Model | Weights | Data / code | License shape |
| --- | --- | --- | --- |
| Llama 3.1 | Yes | Code partly; no data | Community license, acceptable-use policy, 700M MAU clause |
| Gemma | Yes | No data | Gemma Terms of Use plus prohibited-use policy |
| Qwen3 | Yes | No data | Apache 2.0 |
| DeepSeek-R1 | Yes | No data | MIT |
| Phi-4 | Yes | No data | MIT |
| Mistral 7B | Yes | No data | Apache 2.0 |
| OLMo 2 | Yes | Data, code, logs, checkpoints | Apache 2.0 |

Sources: https://www.llama.com/llama3_1/license/, https://ai.google.dev/gemma/terms,
https://huggingface.co/Qwen/Qwen3-235B-A22B, https://api-docs.deepseek.com/news/news250120,
https://huggingface.co/microsoft/phi-4, https://mistral.ai/news/announcing-mistral-7b,
https://arxiv.org/abs/2501.00656.

The Model Openness Framework grades releases more finely (open science, open
tooling, open model, open data) precisely because "open" hides a spectrum
(https://arxiv.org/abs/2403.13784).

**What the divide means in practice:**

- Cost and control: open weights can run on your own hardware, be fine-tuned and
  distilled, and cannot be deprecated by a vendor.
- Capability: closed frontier models have generally led, but the gap has narrowed
  from years to months in 2024-2025.
- Safety and accountability: open weights can be misused and cannot be recalled;
  research on the societal impact of open foundation models argues the marginal
  risk is concentrated in a few areas rather than being uniformly high
  (https://arxiv.org/abs/2403.07918). Closed models concentrate power in the vendor
  and are harder to audit.
- Reproducibility: only fully open releases (OLMo, Pythia) let you rerun training
  (https://arxiv.org/abs/2402.00838, https://arxiv.org/abs/2304.01373).

## 8. The open-source ecosystem: an acceleration nobody predicted

In 2023, the conventional expectation was that open models would trail the frontier
by a year or more. What happened instead:

- **2023**: Mistral 7B beats Llama 2 13B (September); Llama 2 is released for
  commercial use (July); Qwen and Phi-2 appear. Apache 2.0 and MIT licenses start
  showing up in places where only research licenses existed.
- **2024**: Gemma (March), Llama 3 8B/70B (April), Phi-3-mini matching Mixtral 8x7B
  (April), Qwen2 (June), Llama 3.1 405B (July), Qwen2.5 and 18T tokens (September),
  DeepSeek-V3 at 671B/37B (December), OLMo 2 with full artifacts (January 2025).
- **2025**: DeepSeek-R1 under MIT (January) matching o1-style reasoning results,
  Gemma 3 (March), Llama 4 (April), Qwen3 under Apache 2.0 (2025), DeepSeek V3.2
  (September). The strongest open models were now within months of the frontier, and
  often cheaper per token because many providers can serve them.

**Why it accelerated:**

1. **Chinchilla corrected the field's instincts**: most models were undertrained, so
   smaller models on more tokens could match bigger ones
   (https://arxiv.org/abs/2203.15556).
2. **The recipe was public.** Pre-norm, RoPE, GQA, SwiGLU, MoE routing and RLHF are
   all in papers. There was no secret block left to discover.
3. **Data quality and synthetic data.** Phi showed that carefully filtered and
   generated data can substitute for raw scale
   (https://arxiv.org/abs/2412.08905).
4. **Distillation and open post-training recipes.** Labs published SFT and RL recipes;
   the community could copy them within weeks.
5. **Distribution.** Hugging Face, Ollama, vLLM and LoRA made "download, fine-tune,
   serve" a weekend project.
6. **Competition among labs.** Chinese labs (Qwen, DeepSeek, GLM, MiniMax) released
   aggressively under permissive licenses; Meta and Mistral kept the open-weight
   pressure on; Google answered with Gemma.
7. **Economics.** Serving open weights is competitive, so token prices fall; falling
   prices expand use; more use funds more training.

**The honest caveats.** Most "open" releases are weights only; training data is
rarely available. Some open models are distilled from closed models, which the
closed model's terms may forbid. Benchmark claims from model authors are marketing
until reproduced. And openness does not guarantee safety or quality: it moves the
responsibility to the deployer.

## 9. Choosing a model: a practical checklist

A model choice is a systems decision with five inputs: **task, data, budget,
latency, control**. Run it in this order.

**Step 0: Write the task and the cost of being wrong.** "Answer questions about
contracts, a wrong clause is expensive" and "tag support tickets, a wrong tag is
cheap" lead to different choices.

**Step 1: Hard constraints first.**

- Data privacy: can the text leave your network? If not, self-host open weights or
  use an enterprise API with no-training terms.
- License: commercial use, redistribution, acceptable-use restrictions, MAU caps
  (Llama's 700M clause).
- Deployment: API, VPC, on-device, air-gapped.
- Modality and context: images, audio, 200K-token documents.
- Latency and throughput: interactive chat vs overnight batch.

**Step 2: Build a golden set from real data.** 50-200 examples with expected
answers and a scoring function (exact match, rubric, or LLM judge with human spot
checks). This is the single highest-leverage step; without it you are choosing by
vibes.

**Step 3: Shortlist with public benchmarks, then stop trusting them.** Use them only
to cut the field:

- LMArena / Chatbot Arena for general human preference
  (https://arxiv.org/abs/2403.04132).
- HELM for standardized multi-scenario comparison
  (https://arxiv.org/abs/2211.09110).
- GPQA for hard science, SWE-bench Verified for coding, AIME/MATH for math,
  MMMU for multimodal, TAU-bench for tool use.
- MMLU only as a rough floor; it is saturated and contains errors (57% of the
  analyzed questions in the Virology subset, https://arxiv.org/abs/2406.04127).

**Step 4: Measure cost per successful task, not per token.**

```
cost per answer = (input tokens × input price + output tokens × output price) × attempts / pass rate
```

Reasoning models can generate 5-10x the output tokens, so a model that looks
cheaper per token can cost more per solved task. Include retries, judge calls and
retrieval.

**Step 5: Test long context on your documents, not a needle.** If you need 100K+
context, measure multi-hop questions and middle-of-context facts
(https://arxiv.org/abs/2307.03172). Often retrieval plus a smaller model beats a
huge window.

**Step 6: Check the boring engineering.** Tool calling and JSON schema support,
streaming, rate limits, SDK quality, prompt caching, fine-tuning availability,
context truncation behavior, determinism, and an escape hatch to another provider.

**Step 7: Pick the cheapest model that passes, keep a fallback, and route.** Common
pattern: small model for 80% of traffic; escalate to a reasoning model when the
small model's confidence is low or the task is hard. Measure the router too.

**Step 8: Version, monitor and re-evaluate.** Providers silently update models. Pin
versions where possible, log inputs/outputs, watch quality and cost monthly, and
re-run the golden set when a model or prompt changes.

### A worked example

A 20-person company wants a Q&A assistant over 10,000 internal PDFs, 200 requests a
day, confidential documents, English only, answers must cite pages.

- Constraints: privacy forces self-hosting or a no-training enterprise contract;
  context needs ~50 pages of retrieved text; latency target 5 seconds.
- Golden set: 100 real questions with page citations, scored on answer correctness
  and citation accuracy.
- Shortlist: Qwen3-30B-A3B (self-hosted, MoE, cheap per token), Llama 3.3 70B
  (self-hosted), DeepSeek-V3 (API, very cheap), Claude Sonnet (API, strong long
  document comprehension), Gemini Flash (API, cheap and fast).
- Measure: pass rate, cost per 1,000 answers, p95 latency, citation accuracy.
- Likely outcome: a mid-size open model passes 85-90% on easy questions; route the
  rest to a frontier model. Total cost is dominated by the embedding and reranking
  pipeline, not the answer model, which is a common surprise.

## 10. Common mistakes

1. **Choosing by leaderboard rank.** A two-point Arena gap can vanish on your data.
2. **Comparing list prices and ignoring tokens.** Reasoning traces, retries and
   long prompts multiply the bill.
3. **Assuming a long context replaces retrieval.** It is slower and often worse.
4. **Skipping the license.** "Open" can still mean a use policy or a 700M-MAU cap.
5. **No golden set.** Then no way to tell whether a switch helped.
6. **Ignoring the serving stack.** The same weights can be 3x faster in a good engine
   with paged attention and continuous batching.
7. **Using a frontier model for a task a 3B model solves.** It is 100x the cost for
   marginal gain.
8. **No fallback.** One provider outage should not take the product down.
9. **Trusting the model card's benchmark numbers.** They are the vendor's, on the
   vendor's prompt format.
10. **Forgetting the model changes.** Pin versions and re-test.

## 11. Recall

1. Why is "open weights" not the same as "open source AI"?
2. What made DeepSeek-V3 cheap to train and serve?
3. Why can a model with a lower price per token cost more per answer?
4. What should you do before comparing models on your task?

<details><summary>Answers</summary>

1. The OSAID requires data information, code and the parameters in a modifiable
   form. Most open-weight releases give only the parameters, under licenses with
   restrictions.
2. Sparse MoE (37B of 671B active per token), MLA (small KV cache), an efficient
   training recipe (FP8, communication overlap), and open weights that let many
   providers compete on serving.
3. Reasoning models and long outputs can emit many more tokens per answer, and
   retries or a low pass rate multiply the cost; cost per solved task includes
   attempts and failures.
4. Build a golden set from real examples with a scoring rule, and fix the hard
   constraints (privacy, license, latency, modality) first.

</details>

## Sources

Official model pages and papers used for this note (all read in December 2026):

- Anthropic: https://www.anthropic.com/news/claude-3-family,
  https://www.anthropic.com/news/claude-3-5-sonnet,
  https://www.anthropic.com/news/3-5-models-and-computer-use,
  https://www.anthropic.com/news/claude-3-7-sonnet,
  https://www.anthropic.com/news/claude-4,
  https://www.anthropic.com/news/claude-sonnet-4-5,
  https://www.anthropic.com/news/claude-opus-4-5
- Google: https://blog.google/technology/ai/google-gemini-ai/,
  https://blog.google/technology/ai/google-gemini-next-generation-model-february-2024/,
  https://blog.google/technology/google-deepmind/google-gemini-ai-update-december-2024/,
  https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/,
  https://blog.google/products/gemini/gemini-3/,
  https://ai.google.dev/gemma/terms
- DeepSeek: https://arxiv.org/abs/2405.04434, https://arxiv.org/abs/2412.19437,
  https://arxiv.org/abs/2501.12948, https://arxiv.org/abs/2512.02556,
  https://api-docs.deepseek.com/news/news1226,
  https://api-docs.deepseek.com/news/news250120,
  https://api-docs.deepseek.com/news/news250929
- Qwen: https://qwenlm.github.io/blog/qwen2/, https://qwenlm.github.io/blog/qwen2.5/,
  https://qwenlm.github.io/blog/qwen3/, https://qwenlm.github.io/blog/qwen3-coder/,
  https://github.com/QwenLM/Qwen3-VL, https://arxiv.org/abs/2407.10671,
  https://arxiv.org/abs/2412.15115, https://arxiv.org/abs/2505.09388
- Phi: https://arxiv.org/abs/2404.14219, https://arxiv.org/abs/2412.08905,
  https://arxiv.org/abs/2503.01743, https://huggingface.co/microsoft/phi-4
- Others: https://arxiv.org/abs/2407.21783, https://ai.meta.com/blog/meta-llama-3/,
  https://ai.meta.com/blog/llama-4-multimodal-intelligence/,
  https://www.llama.com/llama3_1/license/, https://mistral.ai/news/announcing-mistral-7b,
  https://arxiv.org/abs/2310.06825, https://arxiv.org/abs/2403.08295,
  https://arxiv.org/abs/2408.00118, https://arxiv.org/abs/2503.19786,
  https://arxiv.org/abs/2402.00838, https://arxiv.org/abs/2501.00656,
  https://arxiv.org/abs/2304.01373, https://arxiv.org/abs/2412.16720,
  https://openai.com/index/learning-to-reason-with-llms/,
  https://openai.com/index/hello-gpt-4o/
- Openness and evaluation: https://opensource.org/ai/open-source-ai-definition,
  https://arxiv.org/abs/2403.13784, https://arxiv.org/abs/2403.07918,
  https://arxiv.org/abs/2406.04127, https://arxiv.org/abs/2403.04132,
  https://arxiv.org/abs/2211.09110, https://arxiv.org/abs/1810.03993,
  https://arxiv.org/abs/2307.03172, https://arxiv.org/abs/2306.05685,
  https://arxiv.org/abs/2404.04475
- Trends and cost: https://epoch.ai/blog/llm-inference-price-trends,
  https://arxiv.org/abs/2408.03314, https://arxiv.org/abs/2401.04088,
  https://arxiv.org/abs/2401.06066, https://arxiv.org/abs/2203.15556,
  https://arxiv.org/abs/2203.02155
