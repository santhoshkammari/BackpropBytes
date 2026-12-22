# Part 09 Interview Bank: Large Language Models

**Part:** 09 Large Language Models

**What this is:** 72 original questions on the material in Part 09, grouped by its nine sections. Each question is tagged concept, math, code or system design, has a short model answer, and ends with a link to the exact topic (or long read) that explains it. Try answering out loud before reading the answer.

The questions are about reasoning, not trivia. A strong answer states the idea, gives the shape or formula, and names the trade-off.

## What is inside

| Section | Questions |
| - | - |
| 1 · Pretraining — Data, Objective & Scaling | 8 |
| 2 · Architecture & Model Families | 8 |
| 3 · Embeddings — LLMs as Representation Models | 7 |
| 4 · Post-Training — From Base Model to Aligned Assistant | 8 |
| 5 · Efficient Models — Quantization, Pruning & Distillation | 7 |
| 6 · Inference & Serving | 8 |
| 7 · Building With LLMs — Prompting, Structured Output, Context & RAG | 9 |
| 8 · Evaluation, Safety & Interpretability | 9 |
| 9 · Reasoning & Frontiers | 8 |
| **Total** | **72** |

## 1. Pretraining — Data, Objective & Scaling

Long read for this section: [LLM Training — Pretraining, Scaling & Fundamentals](../notes/llm-training-pretraining-scaling-fundamentals.html)

```mermaid
flowchart LR
  A["raw web text"] --> B["dedup + quality filter"]
  B --> C["BPE tokenizer"]
  C --> D["causal LM objective"]
  E["scaling laws<br/>D = 20 N"] --> D
  D --> F["cluster training"]
  F --> G["base model"]
```

**Q1 · concept.** A model trained on next-token prediction has no labels for "answer the question" or "be truthful". What is it actually learning, and why does that still transfer to almost everything?

**Model answer.** The loss is cross-entropy on `p(x_t | x_<t)`. To lower it on natural text the model must implicitly represent syntax, entities, facts, style and some reasoning, because all of those help predict the next token. It is a compression objective: better prediction means more structure captured. What it does not learn is the format or values of an assistant, which is why post-training, retrieval and guardrails still matter.

**Where it lives:** [t324 · Tokenizer and objective](../parts/09-large-language-models.html#t324)

**Q2 · math.** Write the causal language-model loss and perplexity. A model assigns probabilities 0.2, 0.1, 0.5 and 0.25 to four gold tokens. Compute the loss and perplexity.

**Model answer.** `L = -(1/T) Σ log p(x_t | x_<t)` and `PPL = exp(L)`. Here the mean negative log-likelihood is `-(-1.609 - 2.303 - 0.693 - 1.386)/4 = 5.991/4 = 1.498` nats, so `PPL = e^1.498 ≈ 4.47`. Perplexity is the effective number of equally likely choices per token; it is only comparable across models that share a tokenizer.

**Where it lives:** [t324 · Tokenizer and objective](../parts/09-large-language-models.html#t324)

**Q3 · concept.** Why does vocabulary size matter in a byte-pair-encoding tokenizer? What is "fertility", and why is it higher for Hindi than English in many models?

**Model answer.** BPE starts from bytes and repeatedly merges the most frequent adjacent pair. A larger vocabulary means fewer tokens per unit of text: shorter sequences, cheaper attention, more text per context, but a bigger embedding and output matrix (`2·V·d` parameters), rarer tokens seen less often, and less compositional spelling. Fertility is tokens per word; it is higher for non-Latin scripts because the merge table was learned mostly on English text, so Hindi or Tamil words get split into more pieces, costing more tokens and leaving less effective context.

**Where it lives:** [t324 · Tokenizer and objective](../parts/09-large-language-models.html#t324)

**Q4 · concept.** Exact deduplication removes identical documents. Why is near-duplicate removal worth the extra work, and what algorithm is standard?

**Model answer.** Web text is full of mirrors, boilerplate, syndicated articles and copy-pasted forum posts; studies find roughly 30–50% near-duplicates. Training on them wastes compute and pushes the model toward memorizing passages instead of generalizing, which hurts both quality and privacy. The standard is MinHash with locality-sensitive hashing: shingle each document into n-grams, hash with `k` functions and keep the minimum per shingle, band the signature, treat documents sharing a band as candidates, then verify Jaccard similarity.

**Where it lives:** [t323 · Pretraining data](../parts/09-large-language-models.html#t323)

**Q5 · math.** Starting from `C ≈ 6ND` and the Chinchilla rule `D ≈ 20N`, derive the compute-optimal model size and token count. Evaluate for `C = 10^22` FLOPs.

**Model answer.** Substitute: `C ≈ 6N(20N) = 120N²`, so `N = sqrt(C/120)` and `D = 20N`. For `10^22`: `N = sqrt(8.33×10^19) ≈ 9.1×10^9` parameters and `D ≈ 1.8×10^11` tokens. This is training-compute-optimal only; once serving cost matters, smaller models trained far longer often win, which is why Llama 3 8B used 15T tokens, about 1,875 per parameter.

**Where it lives:** [t325 · Scaling laws lineage](../parts/09-large-language-models.html#t325)

**Q6 · concept.** Kaplan and Chinchilla both fit power laws, yet they recommended opposite splits of a compute budget. What changed, and what changed in practice?

**Model answer.** Kaplan et al. (2020) concluded that with 10× more compute you should grow parameters about 5× and data only about 2×, which launched the "make it bigger" era. Hoffmann et al. (2022) swept over 400 models under matched compute and found parameters and tokens should scale equally, roughly 20 tokens per parameter; GPT-3 and Gopher were badly undertrained. Practice moved first to more data, then to deliberate overtraining of smaller models because inference cost scales with model size, not training duration.

**Where it lives:** [t325 · Scaling laws lineage](../parts/09-large-language-models.html#t325)

**Q7 · system design.** You have `10^24` FLOPs and 8T tokens of clean data. Choose model size and token count. How does the answer change if you will serve the model to millions of users?

**Model answer.** Pure Chinchilla gives `N = sqrt(10^24/120) ≈ 91B` and `D ≈ 1.8T`, well inside the 8T cap. If serving cost dominates, spend the same compute on a smaller model and more tokens: 30B parameters on 8T tokens costs `6·3×10^10·8×10^12 = 1.44×10^24` FLOPs, is 267 tokens per parameter, and is roughly 3× cheaper per generated token than 91B. Check that extra epochs beyond 4–8 passes have diminishing returns and that the data mix still covers the target domains.

**Where it lives:** [t326 · Training at scale](../parts/09-large-language-models.html#t326)

**Q8 · code.** Write the causal mask and the shifted next-token loss for a batch `x` of shape `(B, T)` with logits `(B, T, V)`.

```python
import torch, torch.nn.functional as F

def causal_mask(T, device):
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)

# att = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
logits = model(x)                      # (B, T, V)
loss = F.cross_entropy(
    logits[:, :-1].reshape(-1, logits.size(-1)),
    x[:, 1:].reshape(-1),
)
```

**Model answer.** Position `t` predicts token `t+1`, so the logits at `t` are compared with the label at `t+1`; dropping the last logit and the first label aligns them. The upper-triangular mask sets future scores to `-inf` before softmax, so no position can attend to its own future. That mask plus this shifted cross-entropy is the entire pretraining loop.

**Where it lives:** [t327 · Build one from scratch](../parts/09-large-language-models.html#t327)

## 2. Architecture & Model Families

Long read for this section: [LLM Families & Architecture](../notes/llm-families-architecture.html)

```mermaid
flowchart LR
  X["x"] --> N1["RMSNorm"]
  N1 --> A["attention<br/>RoPE, GQA"]
  A --> R1["+ residual"]
  R1 --> N2["RMSNorm"]
  N2 --> F["SwiGLU FFN<br/>or MoE"]
  F --> R2["+ residual"]
  R2 --> Y["out"]
```

**Q9 · concept.** Walk through one modern decoder block. Why pre-norm RMSNorm and SwiGLU instead of the 2017 choices?

**Model answer.** The block is `x = x + Attn(RMSNorm(x))` then `x = x + FFN(RMSNorm(x))`. Pre-norm keeps the residual path a clean sum, so gradients flow through 80 layers without passing every normalization; post-norm puts the norm on the highway and becomes unstable at depth. RMSNorm drops mean-centering and only divides by the root mean square, which is cheaper and empirically as good. SwiGLU is `(Swish(xW_gate) ⊙ xW_up)W_down`: the gate lets the network amplify or suppress each dimension per token, worth about 1–3% quality at equal compute, with the inner dimension set to about `8/3·d` to keep the parameter count equal to a 4d ReLU MLP.

**Where it lives:** [t328 · The converged decoder block](../parts/09-large-language-models.html#t328)

**Q10 · math.** Count the parameters of one LLaMA-style block with `d = 4096`, 32 query heads, 8 KV heads, head dim 128 and FFN inner size 14,336. Which sub-layer dominates?

**Model answer.** Attention: Q and O are each `4096² = 16.78M`; K and V are each `4096·(8·128) = 4.19M`; total about `41.9M`. SwiGLU FFN: three matrices of `4096·14,336 = 58.72M`, so `176.2M`. Block total about `218.1M`, and the FFN is about 81% of it. That is why MoE replaces the FFN, not attention, and why FFN width is the main parameter dial.

**Where it lives:** [t328 · The converged decoder block](../parts/09-large-language-models.html#t328)

**Q11 · concept.** Explain RoPE. Why does a rotation encode relative position, and what are the standard ways to extend its context?

**Model answer.** Pair up dimensions and rotate each pair by `m·θ_i` for token position `m`, with `θ_i = base^(-2i/d)`. A query at `m` and key at `n` are both rotated, and their dot product depends on the angle difference `(m-n)·θ_i`, so the score is a function of relative distance. Low-frequency pairs handle long distances, high-frequency pairs nearby ones. Extensions: linear interpolation of positions, NTK-aware scaling of the base, and YaRN's per-dimension scaling plus attention temperature. Llama 3 moved the base from 10,000 to 500,000 for long context.

**Where it lives:** [t328 · The converged decoder block](../parts/09-large-language-models.html#t328)

**Q12 · concept.** Compare multi-head, multi-query and grouped-query attention. What is shared, what is saved, and why doesn't quality collapse?

**Model answer.** MHA gives every query head its own K and V; MQA shares one K/V across all query heads; GQA puts query heads into groups, each group sharing one K/V. Only the KV cache shrinks, by the ratio of query heads to KV heads. For Llama-2 70B at 32k context, 64 KV heads need about 86 GB of cache while 8 KV heads need about 10.7 GB. Quality holds because K/V encodes what information is available at a position, which need not vary per query head; query diversity is what matters. MLA goes further and caches a compressed latent.

**Where it lives:** [t328 · The converged decoder block](../parts/09-large-language-models.html#t328)

**Q13 · concept.** What does a mixture-of-experts layer change? Define total versus active parameters, the router, load balancing and the serving trade-off.

**Model answer.** The FFN becomes `E` experts and a small router that selects the top `k` per token. Total parameters are `E` expert copies; active parameters per token are `k` experts plus shared layers, so compute stays sparse while capacity grows. The router is a linear gate with softmax, and an auxiliary load-balancing loss stops it collapsing onto a few experts. Serving must hold every expert in memory even though each token uses few, and routing causes all-to-all communication across GPUs; large batches help because different tokens use different experts. Mixtral 8×7B is the classic illustration: about 47B total parameters, about 13B active per token.

**Where it lives:** [t329 · Family lineages](../parts/09-large-language-models.html#t329)

**Q14 · concept.** How does sliding-window attention bound cost, what does it give up, and how can the model still use information from far away?

**Model answer.** Each token attends only to the previous `W` tokens, so attention cost is `O(T·W)` rather than `O(T²)` and the KV cache is capped at `W` per layer. Direct attention beyond `W` in one layer is lost, but information propagates: after `L` layers the effective receptive field is roughly `L·W`, so a deep stack still integrates long context, and global or retrieved tokens can bridge the gap. Mistral 7B used `W = 4096` with a rolling buffer.

**Where it lives:** [t328 · The converged decoder block](../parts/09-large-language-models.html#t328)

**Q15 · system design.** You must choose a model for a 32k-context, high-QPS summarization product. Which architecture features do you weigh, and how do you decide?

**Model answer.** First compute the binding resource: KV bytes per token `= 2 · layers · kv_heads · head_dim · bytes`, times context and batch. If that dominates, prefer GQA or MLA, quantized KV and paged attention. Then weigh prefill compute (long inputs), decode bandwidth (long outputs), quality on long-document benchmarks, quantization and serving-engine support, and price per million tokens. Prototype with two candidates, measure p95 TTFT and TPOT at realistic batch, and choose the cheapest model that clears the quality bar; keep RAG as an option if the documents are large and dynamic.

**Where it lives:** [t330 · Landscape and choosing a model](../parts/09-large-language-models.html#t330)

**Q16 · code.** Implement RMSNorm and SwiGLU, and state their parameter counts for `d = 4096`, `hidden = 14336`.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))
```

**Model answer.** RMSNorm has `d = 4096` parameters, one scale per dimension and no bias. SwiGLU has `3·d·hidden = 3·4096·14,336 ≈ 176.2M`; `silu(z) = z·sigmoid(z)` is the smooth gate, and the elementwise product is where each dimension is amplified or suppressed.

**Where it lives:** [t328 · The converged decoder block](../parts/09-large-language-models.html#t328)

## 3. Embeddings — LLMs as Representation Models

**Q17 · concept.** Static, contextual and sentence embeddings are three different objects. What changed at each step, and why do sentence embeddings need pooling?

**Model answer.** Word2Vec and GloVe learn one vector per word type, so "bank" is the same vector in every sentence. ELMo runs a bidirectional recurrent network and concatenates its states; BERT runs a bidirectional transformer, so the same token gets different vectors depending on context. For sentence-level search you need one vector per sentence, so you pool token states (mean, CLS, max) or train the pooled vector directly with a contrastive objective; pooling is what turns a sequence of contextual vectors into a single semantic coordinate.

**Where it lives:** [t332 · Static → contextual → sentence embeddings](../parts/09-large-language-models.html#t332)

**Q18 · math.** Define cosine similarity and compute it for `a = [1, 2]` and `b = [2, 1]`. Why normalize embeddings?

**Model answer.** `cos(a,b) = a·b / (||a|| ||b||) = (2 + 2)/(√5·√5) = 4/5 = 0.8`. Normalizing each vector to unit length makes the dot product equal to cosine, so an inner-product index searches cosine similarity and vector magnitude no longer confounds the ranking. It also makes scores comparable across documents of different lengths.

**Where it lives:** [t332 · Static → contextual → sentence embeddings](../parts/09-large-language-models.html#t332)

**Q19 · concept.** Write the InfoNCE loss and explain the role of in-batch negatives and hard negatives.

**Model answer.** `L = -log[ exp(s(q,p+)/τ) / Σ_j exp(s(q,p_j)/τ) ]`, where `p+` is the positive passage, the sum runs over positives and negatives, and `τ` is a temperature controlling sharpness. In-batch negatives use the other examples' positives as negatives for free, so a batch of 256 gives 255 negatives per query. Hard negatives are passages that are topically close but wrong; they force the model to learn the fine distinction instead of separating easy random pairs.

**Where it lives:** [t333 · Training embedding models](../parts/09-large-language-models.html#t333)

**Q20 · math.** You train with batches of 256 query-positive pairs and in-batch negatives. How many negatives does each query see, and what does the similarity matrix look like?

**Model answer.** Each query sees `256 - 1 = 255` negatives. The matrix is `256 × 256` (queries by passages); the diagonal holds the positives and every off-diagonal entry is a negative. The loss is a row-wise cross-entropy over 256 logits, so its minimum is reached when each query's positive is the argmax of its row.

**Where it lives:** [t333 · Training embedding models](../parts/09-large-language-models.html#t333)

**Q21 · concept.** What are Matryoshka embeddings, and what problem do they solve?

**Model answer.** They are trained so that the first `k` dimensions of the vector are themselves a usable embedding, usually by applying the contrastive loss at several prefix lengths with weights. One model then serves several storage and latency budgets: truncate 768 dimensions to 256 for a cheap first-stage search, then rerank with the full vector. Quality degrades gracefully rather than collapsing, which is what a plain embedding does when you chop it.

**Where it lives:** [t333 · Training embedding models](../parts/09-large-language-models.html#t333)

**Q22 · concept.** What does MTEB measure, and what does it not tell you?

**Model answer.** MTEB (Massive Text Embedding Benchmark) aggregates many tasks: retrieval, classification, clustering, sentence similarity, reranking, pair classification and others, across languages and datasets. It is a good way to shortlist a general-purpose model. It does not measure your domain vocabulary, your query distribution, hard negatives, latency, memory or cost; two models within a point on MTEB can differ a lot on your product. Always run a small in-domain retrieval eval before choosing.

**Where it lives:** [t333 · Training embedding models](../parts/09-large-language-models.html#t333)

**Q23 · system design.** Design an embedding service for 50M chunks at 100 QPS with a 50 ms p99 budget.

**Model answer.** Offline: parse and chunk, embed in batches, normalize, build an ANN index (HNSW or IVF-PQ), and store vectors plus metadata. Online: embed the query with the same model, retrieve top-100, rerank the top-20 with a cross-encoder, return top-5. Within 50 ms, budget roughly 5–10 ms for query embedding, 10–20 ms for ANN, and the rest for rerank and network. Shard the index, cache frequent queries, quantize vectors (int8 or PQ), and monitor recall@k and score drift. Use Matryoshka prefixes for a cheap first pass if the index is too large.

**Where it lives:** [t333 · Training embedding models](../parts/09-large-language-models.html#t333)

## 4. Post-Training — From Base Model to Aligned Assistant

Long read for this section: [Alignment & Safety](../notes/alignment-safety.html)

```mermaid
flowchart LR
  B["base model"] --> S["SFT<br/>instruction tuning"]
  S --> P["preference stage<br/>RLHF, DPO"]
  P --> V["verifiable stage<br/>RLVR, GRPO"]
  V --> A["aligned assistant"]
  S --> E["eval + red team"]
  P --> E
  V --> E
```

**Q24 · concept.** Why is SFT needed after pretraining, and what is the "instruction dataset shift"?

**Model answer.** A base model only continues text; SFT on `(prompt, response)` pairs teaches it the chat template, when to answer rather than continue, and the style of a useful assistant. The shift is that pretraining data is raw web text while SFT data is curated, often synthetic, multi-turn and formatted with special tokens; the model must map a request to a response in that format. Data quality and diversity matter more than raw size, which is the LIMA result: a small set of well-written examples can move behavior a long way.

**Where it lives:** [t334 · Supervised finetuning and instruction tuning](../parts/09-large-language-models.html#t334)

**Q25 · math.** A 4096×4096 projection is adapted with LoRA at rank 16 and alpha 32. How many trainable parameters is that, what fraction of the full matrix, and what is the scaling factor?

**Model answer.** LoRA learns `B` of shape `4096×16` and `A` of shape `16×4096`, so `r(d_in + d_out) = 16·8192 = 131,072` parameters versus `16,777,216`, which is 0.78% and 128× fewer. The update is scaled by `α/r = 2`. `B` is initialized to zero so the adapter starts as an exact identity, and after training you can merge `W' = W + (α/r)BA` for zero inference overhead.

**Where it lives:** [t335 · Finetuning in practice](../parts/09-large-language-models.html#t335)

**Q26 · concept.** Name QLoRA's three memory tricks. Why doesn't a 4-bit base destroy adapter quality?

**Model answer.** NF4 (a 4-bit data type whose 16 levels are placed by the normal quantile function, matching roughly Gaussian weights), double quantization (the per-group scales are themselves quantized to 8-bit), and paged optimizers (optimizer state spills to CPU memory on spikes). The base weights are frozen and only route gradients; the adapters stay BF16 and are the parameters actually updated, so quantization error perturbs the forward pass but not the adapter's own precision. Empirically it matches 16-bit fine-tuning on most benchmarks.

**Where it lives:** [t335 · Finetuning in practice](../parts/09-large-language-models.html#t335)

**Q27 · concept.** Draw the RLHF pipeline. Why four models, why the KL penalty, and what is reward hacking?

**Model answer.** A policy generates responses, a frozen reward model scores them, a frozen SFT reference measures KL, and a value/critic network estimates the baseline for PPO's advantage. The optimized reward is `r(x,y) - β·KL(π || π_ref)`: the KL term keeps the policy near the SFT distribution so it cannot drift into gibberish that happens to fool the reward model. Reward hacking is the policy maximizing the proxy instead of the intent: longer, more confident, more sycophantic answers. It is Goodhart's law inside a training loop.

**Where it lives:** [t336 · Preference alignment lineage](../parts/09-large-language-models.html#t336)

**Q28 · math.** Write the Bradley–Terry reward loss and the DPO loss. What does DPO eliminate?

**Model answer.** Reward model: `L = -log σ(r(x,y_w) - r(x,y_l))`. DPO: `L = -log σ(β[log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x)])`. DPO substitutes the closed-form optimal reward of the KL-regularized RLHF objective, `r* = β log(π/π_ref)`, back into the preference likelihood, so the explicit reward model and the RL loop disappear and you are left with a classification loss on preference pairs. It is offline: no sampling or exploration during training.

**Where it lives:** [t336 · Preference alignment lineage](../parts/09-large-language-models.html#t336)

**Q29 · concept.** PPO and GRPO both update a policy from rewards. What does GRPO remove, and what assumption replaces it?

**Model answer.** GRPO removes the learned value/critic network. It samples a group of `G` responses per prompt, scores them, and normalizes within the group: `A_i = (r_i - mean(r)) / std(r)`. The group mean replaces the learned baseline, and the policy-gradient update uses those relative advantages with a PPO-style clipping ratio. It assumes group-relative advantage is a good enough baseline, which fits verifiable tasks where rewards are comparable within a prompt; it fits less well when rewards are fuzzy or across-prompt calibration matters.

**Where it lives:** [t336 · Preference alignment lineage](../parts/09-large-language-models.html#t336)

**Q30 · concept.** Compare SFT, DPO, RLHF/PPO and RLVR/GRPO: when is each the right tool?

**Model answer.** SFT teaches format and behavior by imitation; use it first. DPO aligns to preferences from a fixed pair dataset with no reward model; use it when you have good pairs and want a simple, stable run. RLHF/PPO uses an explicit reward model and online sampling; use it when you need exploration and the reward is learned from human preferences. RLVR/GRPO uses a checker (unit tests, exact answer) as reward; use it for reasoning domains where correctness is verifiable. A modern stack is often SFT → DPO → RLVR, with evals and red-teaming between stages.

**Where it lives:** [t336 · Preference alignment lineage](../parts/09-large-language-models.html#t336)

**Q31 · system design.** Build a post-training pipeline for a support model with 50k dialogues and 5k preference pairs on one 8×H100 node. What do you do, and what do you measure?

**Model answer.** Clean and dedupe, split by customer to avoid leakage, and hold out a golden set. Run SFT first (LoRA or full, packing, bf16, gradient checkpointing), evaluate, then DPO on the pairs with β tuned on validation. Track task accuracy, faithfulness to policy documents, refusal rate on out-of-scope questions, toxicity, verbosity and p95 latency; keep a frozen reference and log KL. Red-team with jailbreaks and prompt injection before release. If policy checks give a verifier, add an RLVR stage. Iterate on the failure slices, not the average.

**Where it lives:** [t335 · Finetuning in practice](../parts/09-large-language-models.html#t335)

## 5. Efficient Models — Quantization, Pruning & Distillation

Long read for this section: [Efficient LLMs — Quantization & PEFT](../notes/efficient-llms-quantization-peft.html)

**Q32 · math.** Quantize `[-0.9, 0.3, 1.1]` to signed INT8 symmetrically. Give the scale, the integer values and the dequantized error.

**Model answer.** `scale = max|x|/127 = 1.1/127 = 0.008661`. The integers are `round(x/scale) = [-104, 35, 127]`. Dequantized: `[-0.9008, 0.3031, 1.1000]`, so the errors are about `[-0.0008, +0.0031, 0]`. The step size is the resolution limit; per-group scales reduce it by shrinking the range each scale must cover.

**Where it lives:** [t337 · Quantization fundamentals](../parts/09-large-language-models.html#t337)

**Q33 · concept.** Compare per-tensor, per-channel and per-group quantization. Why is group size 128 the default, and what overhead does it add?

**Model answer.** Per-tensor uses one scale for millions of values, so one outlier stretches the grid and crushes everything else; per-channel gives each row its own scale; per-group gives each contiguous block of 128 its own. Smaller groups isolate outliers better. The cost of group 128 with FP16 scales is 16 bits per 128 four-bit values, `16/(128·4) = 0.031` extra bits per parameter, so 4-bit becomes about 4.03–4.125 effective bits. 128 is the empirical sweet spot between quality and metadata overhead, and GPTQ, AWQ and GGUF k-quants all default near it.

**Where it lives:** [t337 · Quantization fundamentals](../parts/09-large-language-models.html#t337)

**Q34 · concept.** GPTQ, AWQ and SmoothQuant all make quantization less damaging. What does each exploit?

**Model answer.** GPTQ rounds weights layer by layer and uses second-order information (a Hessian estimated from calibration data) to update the not-yet-quantized weights so they compensate for the error already introduced. AWQ observes that a small fraction of weight channels produce large activations, scales those salient weights up before quantization and inverse-scales the activations, preserving their resolution. SmoothQuant attacks activation outliers: `(X/s)·(W·s) = X·W`, choosing `s = max|X|^α / max|W|^(1-α)` so both sides quantize cleanly to INT8. GPTQ and AWQ are weight-only; SmoothQuant enables W8A8.

**Where it lives:** [t338 · Post-training quantization lineage](../parts/09-large-language-models.html#t338)

**Q35 · concept.** Why does 4-bit weight quantization usually preserve quality, and where does the damage show up first?

**Model answer.** LLM weights are overparameterized and roughly Gaussian, and group scales keep relative error small; the residual error acts like noise that the network partly compensates for, especially in the large middle layers. Damage shows first in the most sensitive places: the embedding and output layers, outlier channels, depthwise or normalization parameters, rare tokens and tasks that need precise arithmetic or recall of rare facts. That is why recipes keep those layers at higher precision and why you evaluate on your own task, not just perplexity.

**Where it lives:** [t338 · Post-training quantization lineage](../parts/09-large-language-models.html#t338)

**Q36 · concept.** Structured versus unstructured pruning: what is removed, and why does unstructured sparsity often fail to speed anything up?

**Model answer.** Unstructured pruning removes individual weights and produces an irregular sparse matrix; general-purpose GPUs are dense machines, so unless the pattern is hardware-friendly (2:4, block sparse) you pay index and gather overhead and may see no speedup. Structured pruning removes whole heads, neurons, channels or layers, which yields a genuinely smaller dense model that runs faster, but it is coarser and usually needs recovery fine-tuning. One-shot methods such as SparseGPT and Wanda use calibration data to choose weights; iterative magnitude pruning with rewinding is the classic recipe.

**Where it lives:** [t339 · Pruning and sparsity](../parts/09-large-language-models.html#t339)

**Q37 · concept.** What is the distillation objective, and how does logit distillation differ from sequence distillation?

**Model answer.** The student minimizes a combination of hard-label cross-entropy and a divergence to the teacher's softened distribution: `L = α·CE(y, p_s) + (1-α)·T²·KL(p_t^T || p_s^T)`, where `T` is a temperature and the `T²` factor keeps gradient scale stable. Logit distillation needs matching vocabularies (or a projection) and transfers "dark knowledge", the relative similarities among wrong classes. Sequence distillation only uses teacher-generated text, so it works black-box but throws away the distributional signal; it is what you do when you cannot access teacher logits.

**Where it lives:** [t340 · Distillation and combining methods](../parts/09-large-language-models.html#t340)

**Q38 · system design.** Serve a 70B model on one 80 GB GPU at 4k context. What do you do, and what breaks first?

**Model answer.** Use 4-bit weight-only quantization (AWQ or GPTQ), which puts weights near 35 GB plus scales, leaving room for KV. With 80 layers, 8 KV heads, head dim 128 and FP16, KV is `2·80·8·128·2 = 327,680` bytes per token, 320 KiB; 4k context is 1.25 GiB per sequence, so batch 8 is 10 GiB. Add paged attention, continuous batching and a tight activation budget. What breaks first is long context or high batch: KV grows linearly, so you must cap context, quantize KV, or trade batch for latency. Quality on rare facts and long documents is the thing to evaluate after quantization.

**Where it lives:** [t340 · Distillation and combining methods](../parts/09-large-language-models.html#t340)

## 6. Inference & Serving

Long read for this section: [LLM Production — Serving & Inference](../notes/llm-production-serving-inference.html)

```mermaid
flowchart LR
  R["requests"] --> P["prefill<br/>compute-bound"]
  P --> K["KV cache<br/>paged blocks"]
  K --> D["decode<br/>memory-bound"]
  D --> S["stream tokens"]
  Q["queue / scheduler"] --> P
  Q --> D
  D --> F["free blocks"]
  F --> K
```

**Q39 · concept.** Why is autoregressive decode memory-bandwidth-bound rather than compute-bound? Use arithmetic intensity.

**Model answer.** Each decode step must read all weights to produce one token: for a 7B model in FP16 that is 14 GB read for about 14 GFLOP, an arithmetic intensity near 1 FLOP/byte. A modern GPU's ridge point is in the hundreds of FLOP/byte, so it sits idle waiting on HBM. Tokens per second are bounded by bandwidth divided by bytes per token, roughly `3.35×10^12 / 1.4×10^10 ≈ 240` tokens/s for a single sequence on an H100, far below what its tensor cores could do. Prefill is different: many tokens share one weight read, so it is compute-bound. Batching raises intensity for decode.

**Where it lives:** [t341 · Why LLM inference is different](../parts/09-large-language-models.html#t341)

**Q40 · math.** Compute KV cache per token for a Llama-2-7B-shaped model: 32 layers, 32 heads, head dim 128, FP16. How much for a 4k conversation and a batch of 8?

**Model answer.** `2 (K and V) · 32 layers · 32 heads · 128 dim · 2 bytes = 524,288` bytes, 512 KiB per token. At 4,096 tokens that is 2 GiB per conversation; batch 8 is 16 GiB, more than the 14 GB of weights. With GQA at 8 KV heads it would be 128 KiB per token, 8× smaller. This is why KV cache, not weights, is often the memory bottleneck.

**Where it lives:** [t342 · KV cache and memory lineage](../parts/09-large-language-models.html#t342)

**Q41 · concept.** Static versus continuous batching: what is the difference, and why does continuous batching improve both throughput and tail latency?

**Model answer.** Static batching admits a fixed batch and waits for the longest request to finish; short requests sit idle, their KV slots are held, and new requests queue. Continuous (iteration-level) batching re-packs the batch at every decode step: finished sequences leave and queued ones join. The GPU stays full, so throughput rises, and short requests no longer wait behind a long one, so tail latency drops. It depends on being able to allocate and free KV blocks dynamically, which is what paged memory provides.

**Where it lives:** [t343 · Batching lineage](../parts/09-large-language-models.html#t343)

**Q42 · concept.** PagedAttention borrows from OS virtual memory. What exactly does it borrow, and what waste does it remove?

**Model answer.** KV cache is stored in fixed-size blocks, and each request has a block table mapping logical token positions to physical blocks, which need not be contiguous. That removes external fragmentation and the need to reserve the maximum context up front; waste falls from the 60–80% typical of naive allocation to under 4%, essentially one partial block per request. It also allows blocks to be shared across beams or identical prefixes with copy-on-write, which is the basis of prefix caching.

**Where it lives:** [t342 · KV cache and memory lineage](../parts/09-large-language-models.html#t342)

**Q43 · math.** Speculative decoding drafts `γ = 4` tokens with per-token acceptance `α = 0.8`. What is the expected number of tokens per round, and the speedup if the draft costs 0.1 of a target step?

**Model answer.** The expected number of accepted tokens including the target's correction is `(1 - α^(γ+1))/(1 - α) = (1 - 0.8^5)/0.2 = 3.36`. The round costs `γ·c + 1 = 4·0.1 + 1 = 1.4` target-step equivalents, so the speedup is about `3.36/1.4 = 2.4×`. The acceptance rule (rejection sampling against the target distribution) makes the output distribution exactly the target's, so this is free quality-wise; it pays off when acceptance is high, as in code or structured text.

**Where it lives:** [t344 · Speculative decoding lineage](../parts/09-large-language-models.html#t344)

**Q44 · concept.** vLLM, SGLang, TensorRT-LLM and llama.cpp: what actually decides which serving engine you pick?

**Model answer.** Hardware and workload first. vLLM offers paged attention, continuous batching, wide model support and an OpenAI-compatible API, so it is the default for GPU serving. SGLang adds RadixAttention prefix caching and fast structured output, which wins for multi-turn, RAG and grammar-constrained workloads. TensorRT-LLM compiles NVIDIA-specific kernels for maximum performance but is harder to build and less flexible. llama.cpp runs GGUF on CPUs, Macs and consumer GPUs. Then weigh model support, quantization support, observability, multi-node scaling and the team's ability to operate it.

**Where it lives:** [t345 · Serving engines](../parts/09-large-language-models.html#t345)

**Q45 · code.** Implement temperature plus nucleus (top-p) sampling from a logit vector.

```python
import torch

def sample(logits, temperature=1.0, top_p=0.9):
    probs = torch.softmax(logits / temperature, dim=-1)
    sorted_p, idx = probs.sort(descending=True)
    keep = (sorted_p.cumsum(-1) - sorted_p) < top_p
    sorted_p = sorted_p * keep
    sorted_p = sorted_p / sorted_p.sum()
    return idx[torch.multinomial(sorted_p, 1)]
```

**Model answer.** Temperature divides logits before softmax; `T < 1` sharpens, `T > 1` flattens, and `T = 0` is greedy. Top-p sorts by probability and keeps the smallest prefix whose cumulative mass reaches `p`, then renormalizes; the subtraction of `sorted_p` keeps the token that crosses the threshold. This truncates the unreliable tail while adapting the candidate count to the distribution, unlike fixed top-k.

**Where it lives:** [t346 · Running it in production](../parts/09-large-language-models.html#t346)

**Q46 · system design.** Design serving for a chatbot at 100 QPS peak with 2k input and 500 output tokens, p95 TTFT under 500 ms. What do you measure and provision?

**Model answer.** Workload is 200k prefill tokens/s and 50k decode tokens/s. For a 70B model, prefill costs about `2·7×10^10 = 1.4×10^11` FLOPs per token, so 28 PFLOP/s, on the order of 30 H100s at 1 PFLOP/s effective; decode reads 35 GB per token at 4-bit, 1.75 TB/s aggregate, another 10–20 GPUs at realistic batch. Provision for both phases, consider separate prefill and decode pools, use tensor parallelism for the model, continuous batching, chunked prefill, prefix caching for the system prompt, and KV quantization. Measure TTFT, TPOT, p95/p99, KV utilization, queue depth, throughput and dollars per million tokens; admit or shed load before the queue destroys latency.

**Where it lives:** [t346 · Running it in production](../parts/09-large-language-models.html#t346)

## 7. Building With LLMs — Prompting, Structured Output, Context & RAG

Long read for this section: [Prompt Engineering](../notes/prompt-engineering.html)

```mermaid
flowchart LR
  Q["question"] --> R["rewrite"]
  R --> H["hybrid retrieve<br/>BM25 + dense"]
  H --> C["rerank"]
  C --> P["prompt assembly<br/>relevant first"]
  P --> G["generate + cite"]
  G --> E["faithfulness eval"]
```

**Q47 · concept.** What are the three message roles, what belongs in each, and why is the system message not a security boundary?

**Model answer.** System carries persistent instructions, persona, policy and tool definitions; user carries the request and any data; assistant carries prior turns and tool calls. The model conditions on the whole stream, and system text is trained to have higher priority, but it is still just tokens. A user or a retrieved document can contain text that looks like a system instruction, so authorization and side effects must be enforced by code outside the model, not by the prompt.

**Where it lives:** [t347 · Prompting lineage](../parts/09-large-language-models.html#t347)

**Q48 · math.** For probabilities `[0.5, 0.3, 0.15, 0.05]`, what does top-p 0.8 keep? What does temperature 0.5 do to the same distribution?

**Model answer.** Cumulative mass is `[0.5, 0.8, 0.95, 1.0]`, so top-p 0.8 keeps the first two and renormalizes to `[0.625, 0.375]`. Temperature 0.5 divides logits by 0.5, so `p_i ∝ p_i²`: the squared vector is `[0.25, 0.09, 0.0225, 0.0025]`, summing to 0.365, which normalizes to about `[0.685, 0.247, 0.062, 0.007]`. Lower temperature concentrates mass on the head; top-p then trims the tail.

**Where it lives:** [t347 · Prompting lineage](../parts/09-large-language-models.html#t347)

**Q49 · concept.** Compare JSON mode, schema-constrained decoding and function calling for structured output. What can still go wrong?

**Model answer.** JSON mode guarantees syntactically valid JSON, not your schema. Schema-constrained decoding masks logits so only tokens that keep the output valid under a grammar or finite-state machine can be sampled, so the shape is correct by construction, though the values can still be wrong and the constraint can distort the model's preferred phrasing. Function calling is a trained format for emitting tool name and arguments, not a validator. In every case, validate with Pydantic, retry with the error message, and keep a human or rule-based check for side effects.

**Where it lives:** [t348 · Structured output and tool calling lineage](../parts/09-large-language-models.html#t348)

**Q50 · concept.** What is "lost in the middle", and how do you arrange a RAG prompt because of it?

**Model answer.** Models recall information at the beginning and end of a long context much better than in the middle; the drop can be 20–30% for a fact buried mid-context. Put the most relevant chunks first and/or last, keep the context as short as the task allows, rerank before assembling, repeat the question after the context, label each chunk with an id, and ask for citations so an unsupported claim is visible. If the document is huge, map-reduce or multi-hop retrieval beats stuffing.

**Where it lives:** [t349 · Managing the context window](../parts/09-large-language-models.html#t349)

**Q51 · concept.** Walk the RAG pipeline end to end and name one failure at each stage. How do you evaluate retrieval separately from generation?

**Model answer.** Parse and ingest → chunk → embed → index → rewrite the query → retrieve (dense plus BM25) → rerank → assemble context → generate with citations → evaluate. Failures: tables mangled at parse, chunk boundaries splitting an instruction, vocabulary mismatch on IDs, wrong top-k, relevant chunk lost in the middle, fluent but unsupported answer. Evaluate retrieval with recall@k and nDCG on labeled query-passage pairs; evaluate generation with faithfulness, answer relevance, and context precision/recall (the RAGAS metrics) so a low score points to the right stage.

**Where it lives:** [t350 · Retrieval-augmented generation](../parts/09-large-language-models.html#t350)

**Q52 · concept.** Long context or RAG? When is each the right call, and what is the hybrid?

**Model answer.** Long context wins when the material is one tightly interrelated document (a contract, a codebase), when you need global structure, or the corpus is small enough to fit; you pay tokens per query, suffer lost-in-the-middle, and accept higher latency. RAG wins when the corpus is large, changing, or needs precise fact lookup, and it is far cheaper per query. The hybrid is usually best: retrieve a moderate set of chunks with RAG, then place them in a larger context so the model can cross-reference them.

**Where it lives:** [t349 · Managing the context window](../parts/09-large-language-models.html#t349)

**Q53 · system design.** Extract 12 fields from 1M invoices into JSON. Design the pipeline.

**Model answer.** OCR/parse with layout awareness, normalize text and tables, and define a Pydantic schema with types, enums and optional fields. Use constrained decoding or function calling to emit the schema, validate, and on failure send the validation error back for a bounded repair loop (max 2–3 tries). Attach a confidence per field, abstain when low, and route to human review. Run a cheap model on easy fields and escalate hard ones; cache by document hash. Store provenance (page, box) with every value. Measure field-level precision/recall on a labeled set, and version the prompt, schema and model together.

**Where it lives:** [t348 · Structured output and tool calling lineage](../parts/09-large-language-models.html#t348)

**Q54 · concept.** Why can the same sentence cost twice as many tokens in Hindi as in English, and what follows for product design?

**Model answer.** BPE merges were learned mostly on English, so Devanagari or Tamil text is split into more, smaller pieces; fertility (tokens per word) is higher. That means higher cost per query, less effective context, and slower generation for the same content. Design for it: measure per-language fertility and cost, prefer tokenizers with broader script coverage, allocate more context or a different chunk size per language, and evaluate quality per language instead of trusting an English-only aggregate.

**Where it lives:** [t353 · Multilingual](../parts/09-large-language-models.html#t353)

**Q55 · concept.** How does an image become tokens for an LLM, and what does that cost you?

**Model answer.** A vision encoder (ViT, CLIP or SigLIP) turns the image into patch embeddings, a projector or adapter maps them into the LLM's embedding space, and they are interleaved with text tokens. A single image can be hundreds to thousands of visual tokens depending on resolution and pooling, so it competes with text for context and KV cache. The usual training recipe freezes the encoder, trains the projector, then instruction-tunes jointly (LLaVA-style). Cost knobs are resolution, patch size, pooling and how many image tokens you keep.

**Where it lives:** [t354 · Multimodal LLMs](../parts/09-large-language-models.html#t354)

## 8. Evaluation, Safety & Interpretability

Long read for this section: [LLM Evaluation](../notes/llm-evaluation.html)

**Q56 · concept.** Perplexity is the oldest language-model metric. What does it measure, and why is it not enough?

**Model answer.** It is `exp` of the average negative log-likelihood per token: how surprised the model is by held-out text. It is useful for comparing models with the same tokenizer and domain, but it rewards generic fluency, is tokenizer-dependent, and says nothing about instruction following, factual accuracy, reasoning, refusal behavior or safety. A model can have excellent perplexity and still be a poor assistant; use task evals, judges and production metrics on top.

**Where it lives:** [t355 · Evaluation](../parts/09-large-language-models.html#t355)

**Q57 · math.** Define pass@k and compute it for `n = 10` samples of which `c = 3` pass, at `k = 3`.

**Model answer.** `pass@k = 1 - C(n-c, k)/C(n, k)`, the probability that at least one of `k` samples passes. Here `1 - C(7,3)/C(10,3) = 1 - 35/120 = 0.708`. The combinatorial form is the unbiased estimator; naively generating `k` samples and checking any-pass is noisier and expensive. Pass@k rewards diversity, so it rises with temperature, which is why code evals report the temperature and `k`.

**Where it lives:** [t355 · Evaluation](../parts/09-large-language-models.html#t355)

**Q58 · concept.** What is benchmark contamination, how does it happen, and how do you detect it?

**Model answer.** Test items leak into pretraining data through the web, GitHub, papers or scraped leaderboards, so the model has seen the answers. Detect it with n-gram overlap between eval sets and training corpora, canary strings, temporal splits (train before a cutoff, test after), and by comparing scores on the original versus paraphrased or held-out items. Mitigate with decontamination, private or freshly written sets, and dynamic benchmarks; never compare two models on a set one of them may have memorized.

**Where it lives:** [t355 · Evaluation](../parts/09-large-language-models.html#t355)

**Q59 · concept.** Name the main biases of LLM-as-a-judge and one mitigation for each.

**Model answer.** Position bias: in pairwise judging the order matters, so run both orders and average or require consistency. Verbosity bias: longer answers score higher, so write a rubric that penalizes padding and rewards conciseness. Self-preference: a model favors its own family, so judge with a different model family. Also watch leniency, sycophancy and rubric ambiguity. Calibrate the judge against a sample of human labels, use pairwise comparisons where possible, and require structured output with reasons.

**Where it lives:** [t355 · Evaluation](../parts/09-large-language-models.html#t355)

**Q60 · concept.** How does an Elo leaderboard turn pairwise votes into ratings, and what can skew it?

**Model answer.** Each model has a rating `R`; the expected score is `E_A = 1/(1 + 10^((R_B-R_A)/400))`, and after a match `R_A' = R_A + K(S_A - E_A)`, with `S_A` 1 for a win and 0.5 for a draw. It is relative and only meaningful within the pool of models. It can be skewed by the prompt distribution, style and verbosity preferences, sampling settings, the set of opponents, annotator demographics and non-transitivity (A beats B, B beats C, C beats A). Arena votes measure preference, not correctness.

**Where it lives:** [t355 · Evaluation](../parts/09-large-language-models.html#t355)

**Q61 · concept.** Distinguish intrinsic and extrinsic hallucination, give the main causes, and rank mitigations.

**Model answer.** Intrinsic hallucination contradicts the provided source; extrinsic adds a claim that is unsupported or unverifiable. Causes include the next-token objective favoring plausible text over truth, exposure bias, knowledge cutoff, noisy training data, missing context, and reward models that reward confidence. Mitigations, roughly in order of leverage: ground with RAG and require citations; train or prompt abstention; check with self-consistency; verify with chain-of-verification or claim decomposition; constrain output where possible. No single method eliminates it.

**Where it lives:** [t358 · Hallucination](../parts/09-large-language-models.html#t358)

**Q62 · concept.** Prompt injection comes in direct and indirect forms. Why is it hard to fix with prompting alone?

**Model answer.** Direct injection is the user overriding instructions; indirect injection hides instructions in retrieved documents, web pages or tool output. The model receives one token stream with no hard privilege boundary between data and instructions, so a sufficiently persuasive string can be followed no matter what the system prompt says. Defenses must be architectural: least privilege, tool allowlists, sandboxing, human approval for risky actions, input/output filters, and never letting untrusted content trigger side effects. Delimiters and "ignore injected instructions" help but are not a guarantee.

**Where it lives:** [t356 · Safety in practice](../parts/09-large-language-models.html#t356)

**Q63 · concept.** Explain superposition, sparse autoencoders, induction heads and activation patching. Which of these is causal evidence?

**Model answer.** Superposition is the model representing many more features than it has dimensions by using nearly orthogonal directions, which makes individual neurons polysemantic. A sparse autoencoder learns an overcomplete sparse basis to recover those features. An induction head implements the `[A][B] ... [A] → B` pattern, typically from a previous-token head plus a matching head, and is a clear circuit for in-context learning. Activation patching swaps a residual-stream activation between a clean and a corrupted run and measures the effect on the output; that is causal evidence, whereas a probing classifier only shows information is linearly decodable.

**Where it lives:** [t359 · Mechanistic interpretability](../parts/09-large-language-models.html#t359)

**Q64 · system design.** Build an eval gate for a customer-facing RAG assistant before every release.

**Model answer.** Keep versioned datasets: a golden set, adversarial and injection cases, and regression cases from real failures. Score retrieval (recall@k, nDCG), generation (faithfulness, answer relevance, citation accuracy), safety (refusal rate, toxicity), and operations (p95 latency, cost). Use a judge calibrated against human labels, plus deterministic checks where possible. Run the suite in CI on every prompt, model or retrieval change, block on statistically significant regressions, and allow a human override with a recorded reason. In production, trace every request, collect user feedback, and feed failures back into the set.

**Where it lives:** [t355 · Evaluation](../parts/09-large-language-models.html#t355)

## 9. Reasoning & Frontiers

Long reads for this section: [Reasoning & Inference-Time Scaling](../notes/reasoning-inference-time-scaling.html) and [Emerging Patterns](../notes/emerging-patterns-the-frontier-is-shifting-under-our-feet.html)

```mermaid
flowchart LR
  P["problem"] --> C["chain of thought"]
  C --> S["self-consistency<br/>majority vote"]
  S --> V["verifier / PRM"]
  V --> B["best-of-N or search"]
  B --> R["RLVR training"]
  R --> C
```

**Q65 · concept.** Why does chain-of-thought help, and why does self-consistency help on top of it?

**Model answer.** CoT writes intermediate steps as tokens, which gives the model more serial compute per problem and makes each step inspectable and correctable; the final answer is conditioned on the steps rather than a single forward pass. Self-consistency samples several diverse chains and takes the majority answer: correct reasoning tends to converge on the same result while errors scatter, so the vote filters noise. It is a pure test-time-compute trade-off, and it helps most when the problem has a discrete answer and the model is right sometimes.

**Where it lives:** [t360 · Prompt-level reasoning lineage](../parts/09-large-language-models.html#t360)

**Q66 · math.** With per-sample accuracy `p = 0.3` and a perfect verifier, what is the chance best-of-5 contains a correct answer? What changes with an imperfect verifier?

**Model answer.** `1 - (1 - 0.3)^5 = 1 - 0.168 = 0.832`. The verifier picks one of the five, so with a perfect one you get all of that. With an imperfect verifier the result is lower: a wrong sample can outrank every correct one, and the gap grows as `N` grows because you are selecting harder on a noisy score. The practical lesson is that verifier quality, not sample count, becomes the bottleneck, and the verifier itself can be reward-hacked.

**Where it lives:** [t361 · Test-time compute and reasoning models](../parts/09-large-language-models.html#t361)

**Q67 · concept.** Process reward models versus outcome reward models: what is the credit-assignment difference, and what does each cost?

**Model answer.** An outcome reward model scores only the final answer, so credit assignment is sparse: it cannot tell a right answer reached by wrong reasoning from a wrong answer with good steps, and it is easy to game. A process reward model scores each step, giving a dense signal that supports step-level search and catches bad reasoning early. The cost is supervision: step labels are expensive, need human annotation or MCTS rollouts, and the PRM can be hacked by stylistic steps. ORMs scale more easily; PRMs pay off when search over steps is the goal.

**Where it lives:** [t361 · Test-time compute and reasoning models](../parts/09-large-language-models.html#t361)

**Q68 · concept.** What is RLVR, why is it a big deal, and what are its limits?

**Model answer.** Reinforcement learning with verifiable rewards uses a checker (unit tests, exact numeric answer, compiler, schema) as the reward instead of a learned human-preference model. It is cheap, scalable and hard to hack compared with a reward model, and GRPO makes the optimization simple by dropping the critic. Limits: it only applies where a checker exists, the checker can be gamed (tests are incomplete), rewards are sparse, and it mostly sharpens reasoning the model can already do rather than teaching new knowledge. It also risks entropy collapse and overthinking.

**Where it lives:** [t362 · RL for reasoning lineage](../parts/09-large-language-models.html#t362)

**Q69 · concept.** Name three ways to spend more inference compute and say when each one wins.

**Model answer.** Longer chains of thought (more reasoning tokens) win on hard multi-step problems where the model already has the skill; sampling plus voting or best-of-N wins when the answer is checkable and per-sample accuracy is moderate; search (beam, tree, MCTS with a value or process model) wins when you have a good step-level scorer and the branching factor is manageable. Iterative self-refinement is a fourth, but it can stall without external feedback. All of them saturate, and all are wasteful on easy queries, so adaptive routing by difficulty is the practical answer.

**Where it lives:** [t361 · Test-time compute and reasoning models](../parts/09-large-language-models.html#t361)

**Q70 · concept.** What problem do latent and recurrent reasoning models attack, and what is the core idea?

**Model answer.** They attack the cost and seriality of token-by-token CoT: reasoning in hidden states instead of emitting every step as text, and reusing the same block for multiple iterations (recurrent depth) so compute per token can grow without a longer sequence. HRM uses two coupled recurrent modules at different timescales with adaptive computation; TRM shows a tiny recursive model with deep supervision can be surprisingly strong on structured puzzles. The open questions are credit assignment through depth, stability, and whether latent computation is as interpretable or as general as explicit chains.

**Where it lives:** [t363 · Latent and recurrent reasoning](../parts/09-large-language-models.html#t363)

**Q71 · concept.** Pick two frontier directions and explain the promise and the risk of each.

**Model answer.** Synthetic data: promise is an escape from the data wall, especially where outputs can be verified (code, math); risk is model collapse, bias amplification and a shrinking distribution if generations are not filtered. Model merging: promise is combining fine-tunes or specialists without retraining; risk is parameter interference and no guarantee the merged model keeps either skill. Diffusion language models: promise is parallel, controllable generation; risk is weaker exact left-to-right likelihood and less mature tooling. Continual learning: promise is update without forgetting; risk is the stability-plasticity trade-off.

**Where it lives:** [t364 · Frontier directions](../parts/09-large-language-models.html#t364)

**Q72 · system design.** A math-reasoning product has 10 seconds per query. How do you allocate test-time compute?

**Model answer.** Route by difficulty. A cheap classifier or a first greedy attempt decides: easy goes direct or single CoT; medium goes CoT with self-consistency `k = 5`; hard goes CoT plus a verifier with best-of-N or step search. Measure the accuracy-versus-latency curve offline for each bucket and choose the knee, not the maximum. Cache repeated problems, batch samples, stream partial progress. Add a no-consensus fallback that returns the best-supported answer with a caveat. Guard the verifier with held-out checks, and cap tokens so a runaway chain cannot blow the 10 seconds.

**Where it lives:** [t361 · Test-time compute and reasoning models](../parts/09-large-language-models.html#t361)
