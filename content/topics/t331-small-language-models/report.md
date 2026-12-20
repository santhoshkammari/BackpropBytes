# 331 — Small Language Models: The Data Quality Revolution

**Part:** 09 Large Language Models
**Status:** done
**Started:** 2026-12-20
**Method:** primary sources: Phi, Gemma and Mistral papers and model cards, the SLM survey, and quantization papers.

## What "small" means

There is no hard line. A recent survey of the field draws it at **100M to 5B parameters** for decoder-only Transformers, because that is the range that fits phones, tablets, laptops and wearables (arXiv:2409.15790). Other people say "small" for anything under 7B or 10B. The definition moves as device memory grows; the *point* does not: a model small enough to run without a data centre.

Small is not just "big model, fewer layers". The training budget, the data recipe and the deployment target are all different:

- A cloud frontier model is trained to maximise capability per dollar of *training* compute.
- A small model is trained to maximise capability per dollar of *inference* compute, memory and latency. That is why small models are deliberately trained far past the compute-optimal point (see below).
- The deployment target decides the architecture: grouped-query attention, sliding-window attention, shared embeddings, small vocabularies and quantized weights all exist to cut memory traffic at generation time.

## 1. The data quality revolution

### The scaling-law baseline

Chinchilla (arXiv:2203.15556) trained over 400 language models from 70M to 16B parameters on 5B to 500B tokens and found that, for a fixed compute budget, **model size and training tokens should be scaled equally**: double the parameters, double the tokens. The rule of thumb that falls out is about **20 tokens per parameter**. Their 70B Chinchilla, trained on 4x more data than Gopher, beat Gopher (280B), GPT-3 (175B), Jurassic-1 (178B) and Megatron-Turing NLG (530B), and reached 67.5% on MMLU.

That result said: most big models of 2022 were *undertrained*, not too small. It also set the stage for small models, because it proved that data quantity, not only parameter count, moves the curve.

### Then small models were deliberately over-trained

The SLM survey (arXiv:2409.15790) plots tokens against parameters for dozens of released small models. Almost all of them sit far above the Chinchilla line: **typically over 1.5T tokens**, whatever their size. Examples:

| Model | Parameters | Training tokens | Tokens per parameter |
|---|---:|---:|---:|
| Phi-3-mini | 3.8B | 3.3T (technical report) | ~870 |
| Gemma 2 2B | 2B | 2T | ~1,000 |
| SmolLM2 1.7B | 1.7B | 11T | ~6,500 |

Training past the compute-optimal point costs more at training time and pays back at inference time: the model is smaller, so every future token is cheaper. This is the "overtraining" trade that makes on-device models possible.

### Quality, not just quantity

The survey's most useful finding is that token count stops explaining much once you pass roughly 1T tokens. Beyond that, **data quality dominates**. Two datasets with model-based filtering, **FineWeb-Edu** and **DCLM**, produce the strongest small models at their size (DCLM-1B and SmolLM top the commonsense table). The same survey notes that the Phi family, trained on closed data, leads the open models on commonsense and problem solving, reaching levels comparable to Llama 3.1 7B.

The ingredients of "quality" that show up across the papers:

1. **Filtering** web text with a classifier trained on LLM judgements (FineWeb-Edu, DCLM, Phi's web filtering).
2. **Synthetic textbooks and exercises**, generated and filtered for reasoning density (Phi-1, Phi-3, Phi-4).
3. **Decontamination** against benchmarks, so the numbers mean something.
4. **Curriculum and mixture**: web data for knowledge, synthetic data for reasoning, code for procedural skill.

The Phi papers made this argument first and most loudly. Gemma, Qwen, Llama 3.2 and SmolLM then showed the same thing with open recipes.

## 2. Phi and data quality

### phi-1: "Textbooks Are All You Need"

arXiv:2306.11644. A 1.3B-parameter Transformer for code, trained for **4 days on 8 A100s** on:

- 6B tokens of "textbook quality" filtered web data,
- 1B tokens of synthetically generated textbooks and exercises from GPT-3.5.

It reached **50.6% pass@1 on HumanEval** and 55.5% on MBPP. The striking control is `phi-1-small`: the same pipeline at **350M parameters** still reached **45% on HumanEval**. The claim is not that parameters don't matter; it is that the data mixture moved a tiny model into the range of models many times larger.

### phi-3-mini: capable on a phone

arXiv:2404.14219. **3.8B parameters, 3.3T tokens**, trained on "heavily filtered publicly available web data and synthetic data":

- **69% MMLU**, 8.38 MT-Bench, described as rivalling Mixtral 8x7B and GPT-3.5.
- phi-3-small (7B) reached 75 MMLU and phi-3-medium (14B) 78 MMLU, both trained on 4.8T tokens.
- The subtitle of the report is "A Highly Capable Language Model Locally on Your Phone".

Microsoft's later model card for Phi-3-mini-4k-instruct reports a **4.9T-token** training run on **512 H100-80G for 10 days**, and these head-to-head numbers (all numbers from the same internal pipeline):

| Benchmark | Phi-3-mini 3.8B | Gemma 7B | Mistral 7B | GPT-3.5-turbo |
|---|---:|---:|---:|---:|
| MMLU (5-shot) | **70.9** | 63.6 | 61.7 | 71.4 |
| GSM8K (CoT) | **85.7** | 59.8 | 46.4 | 78.1 |
| HumanEval | 57.3 | 34.1 | 28.0 | 62.2 |
| TriviaQA | 61.4 | 72.3 | 75.2 | 85.8 |

Read the last row: the 3.8B model is at GPT-3.5 level on MMLU but far behind on world knowledge. The card says so directly: the model "does not have the capacity to store too much world knowledge", and suggests pairing it with a search engine or RAG.

### phi-4: data quality at 14B

arXiv:2412.08905. **14B parameters, about 10T training tokens**, context 4K extended to 16K in midtraining. The data mixture is the story:

| Source | Share of tokens | Unique tokens | Epochs |
|---|---:|---:|---:|
| Web | 15% | 1.3T | 1.2 |
| Web rewrites (synthetic) | 15% | 290B | 5.2 |
| Synthetic | 40% | 290B | 13.8 |
| Code | 20% | 820B | 2.4 |
| Acquired sources (books, academic) | 10% | 580B | 1.7 |

Results: **MMLU 84.8, GPQA 56.1, MATH 80.4, HumanEval 82.6**. On GPQA and MATH it beats its teacher GPT-4o (50.6 and 74.6), which the paper uses to argue that the recipe goes beyond distillation. It also documents the failure mode: a model trained *only* on synthetic data lost **14.8 points on TriviaQA** versus a web+synthetic mixture. Synthetic data teaches reasoning; it does not replace world knowledge.

### phi-4-mini

The February 2025 3.8B model: **5T tokens, 512 A100-80G, 21 days, 128K context**, 200K vocabulary, grouped-query attention, tied embeddings. MMLU 67.3, overall 63.5 on Microsoft's benchmark set, versus 65.0 for Gemma 2 9B and 75.5 for GPT-4o-mini. Again: strong reasoning for its size, weaker factual recall.

## 3. Gemma and Mistral families

### Gemma

**Gemma 1** (February 2024): 2B and 7B, pre-trained and instruction-tuned, built from the same research as Gemini. Google's blog calls it a family of "lightweight, state-of-the-art open models"; the 256K vocabulary is inherited from Gemini's tokenizer.

**Gemma 2** (arXiv:2408.00118): 2B, 9B and 27B. Architecture changes: interleaved local sliding-window attention (window 4096) and global attention (span 8192) in alternating layers, grouped-query attention, logit soft-capping, RMSNorm. The 2B and 9B models were trained by **knowledge distillation** from a larger teacher rather than plain next-token prediction, on more than 50x the compute-optimal token count. Results:

| Model | Training tokens | MMLU | Average (8 benchmarks) |
|---|---:|---:|---:|
| Gemma 1 2B | 3T | 42.3 | 44.0 |
| Gemma 2 2B | 2T | **52.2** | **50.0** |
| Gemma 2 9B | 8T | 71.3 | 70.2 |
| Gemma 2 27B | 13T | 75.2 | 74.4 |

The 2B model gained 10 MMLU points while training on *fewer* tokens than Gemma 1 2B. That is distillation: richer targets per token.

**Gemma 3** (March 2025): 1B, 4B, 12B and 27B; **128K context**, 140+ languages of pretraining coverage (35+ out of the box), vision on 4B and up, function calling, and official quantized releases. The 1B and 4B models are the on-device end of the family.

### Mistral

**Mistral 7B** (arXiv:2310.06825, September 2023) is a 7B dense model using **grouped-query attention** for faster inference and **sliding-window attention** to keep cost bounded on long inputs. The abstract claims it outperforms Llama 2 13B on all evaluated benchmarks and Llama 1 34B on reasoning, math and code; it is Apache 2.0.

**Mixtral 8x7B** (December 2023) is the sparse mixture-of-experts turn: a decoder-only model whose feedforward block chooses **2 of 8 experts per token per layer**. It has **46.7B total parameters but only 12.9B active per token**, so it runs at roughly the speed and cost of a 12.9B dense model. It handles 32K context, is Apache 2.0, beats Llama 2 70B on most benchmarks with about 6x faster inference, and its instruct version scores 8.3 on MT-Bench.

Mistral's line also includes smaller 3B and 8B models (the "Mistral-3B" and "Mistral-8B" baselines in Microsoft's Phi-4-mini table) and the larger Small/Medium/Large commercial models. The pattern is the same as everywhere else: dense small model, sparse MoE for more capacity at the same active cost, and quantized edge variants.

### The rest of the small family landscape

- **Qwen2.5**: 0.5B to 72B. The 3B instruct model has 3.09B parameters, 36 layers, GQA with 16 query and 2 KV heads, 32K context, and support for 29+ languages (model card).
- **SmolLM2**: 135M, 360M and 1.7B, trained on **11T tokens** (FineWeb-Edu, DCLM, The Stack) on 256 H100s. The 1.7B beats Llama-3.2-1B and Qwen2.5-1.5B on several benchmarks, and shows how far an open data-centric recipe can push.
- **Llama 3.2**: 1B and 3B text models with 128K context, made by **structured pruning from Llama 3.1 8B** and then **distillation** from 8B and 70B logits. Meta explicitly targets "edge and mobile devices" with Qualcomm, MediaTek and Arm.

## 4. When small models suffice

Small models are not scaled-down replacements for everything. The evidence says they are excellent when the task is *patterned* and poor when it needs *stored knowledge*.

**Good fits**

- Classification, extraction, routing and tagging: the label space is small and the pattern is in the prompt.
- Rewriting, summarizing and formatting: SmolLM2-1.7B scores 56.7 IFEval and 6.13 MT-Bench; Llama 3.2 3B is positioned for summarization and tool use on device.
- Tool calling and structured output: the model picks a function and fills arguments; the tool supplies the facts.
- RAG answer synthesis: retrieve first, then let the small model read. Phi-3's own card recommends search or RAG because of its knowledge limit.
- High-volume or private workloads: cost per call and data never leaving the device.
- Latency-bound UI: a 1-3B model can run interactively on a laptop or phone.

**Weak fits**

- Open-book knowledge: Phi-3-mini scored 61.4 on TriviaQA against 85.8 for GPT-3.5. Phi-4 scored 3.0 on SimpleQA against 39.4 for GPT-4o.
- Long-tail facts, entity disambiguation and anything needing a large memory of the world.
- Long context: the SLM survey's needle-in-a-haystack average was 91.71% for Qwen2.5-3B but 57.81% for Llama-3.2-3B. Context handling is a model-by-model property, not a size rule.
- Multi-step math with big numbers, without a calculator or scratchpad tool.

**The practical decision**

1. Write down the task and a small eval set with real inputs.
2. Measure a 1-4B model first, with the actual prompt and output parser.
3. If it fails, decide *why*: missing knowledge (add RAG or a tool), missing format (fine-tune), or missing reasoning (use a bigger model or test-time compute).
4. Only then scale up. A 3.8B model at 4-bit is about 1.9 GB of weights; a 70B model is 35 GB. The deployment gap is huge.

## 5. Fine-tuning vs prompting

These are not rivals; they solve different failures.

**Prompting** changes the input. In-context learning with 5 examples improved small models by **2.1% on average** across tasks in the SLM survey, with big variation: Gemma 2 gained 4.8%, while one model got worse. Prompting is cheap, reversible, and good for tasks the model already understands. It is weak for teaching a new output format or a domain vocabulary, and it is sensitive to formatting: Gemma 2's MMLU score varied with a standard deviation of **2.1 points for the 2B model and 0.9 for the 9B**, while Mistral 7B varied by **6.9**.

**Fine-tuning** changes the weights. The standard modern recipe is SFT then preference optimization:

- Phi-3 used SFT + DPO.
- Phi-4 used SFT, then DPO with pivotal-token pairs, then judge-guided DPO.
- SmolLM2 used SFT on its own `smoltalk` data, then DPO on UltraFeedback.
- Gemma 2 used SFT, RLHF and model merging.

Instruction tuning reliably lifts benchmark scores even though it is not trained on them. Gemma 2's pre-trained to instruction-tuned MMLU:

| Model | Pre-trained | Instruction-tuned |
|---|---:|---:|
| Gemma 2 2B | 52.2 | 56.1 |
| Gemma 2 9B | 71.3 | 72.3 |
| Gemma 2 27B | 75.2 | 76.2 |

**Distillation** is the third option, and for small models it is often the best one. Gemma 2's 2B and 9B were distilled; Llama 3.2's 1B/3B were pruned then distilled from 8B/70B. You need a teacher you can run, but you get dense, high-quality targets instead of one-hot labels.

**QLoRA** makes fine-tuning cheap: keep the base model frozen in 4-bit NormalFloat, train small LoRA adapters in 16-bit. From the QLoRA paper: **65B fine-tuning on a single 48GB GPU**, 33B on 24GB, with performance matching 16-bit fine-tuning. NF4 is designed for normally distributed weights, double quantization shaves another **0.4 bits per parameter**, and paged optimizers absorb memory spikes.

**Rule of thumb**

- Prompt first: can the model do it with 3-5 good examples and a clear schema?
- Fine-tune when you have hundreds to thousands of labelled examples, a fixed output format, or a domain the base model has never seen.
- Distill when you have a strong teacher and a lot of unlabeled text.
- Quantize for memory, not as a substitute for any of the above.

## 6. On-device AI: intelligence without the cloud

The value proposition is simple: **no round trip**. Prompts and responses stay on the device (privacy), latency is a few milliseconds plus compute (speed), and it works offline. The costs are memory, battery and thermal budget.

What is actually shipping:

- **Apple Intelligence**: a ~3B-parameter on-device model plus a larger server model for Private Cloud Compute (Apple, 2024). Apple's 2025 report adds architectural tricks such as KV-cache sharing and 2-bit quantization-aware training for the on-device model.
- **Llama 3.2 1B/3B**: explicitly "fits onto edge and mobile devices", with day-one Qualcomm and MediaTek hardware support and Arm optimization.
- **Gemma 3 1B/4B**: Google's on-device end of the family, with official quantized versions.
- **Phi-3-mini/Phi-4-mini**: 3.8B, advertised as running on phones; the 4-bit weights are about 1.9 GB.
- **SmolLM2 135M/360M**: the other end, small enough for microcontrollers and browsers via Transformers.js.

### The memory budget

The weights are only part of the bill:

```
phone RAM (say 8 GB)
  - OS + apps                      ~3-4 GB
  = budget for the model           ~4-5 GB
      - weights (4-bit 3.8B)         1.9 GB
      - KV cache + activations      grows with context length
```

Two consequences follow. First, **weight quantization is the single biggest lever** for fitting a model. Second, **KV cache is the thing that bites later**: it grows with context length and batch size, and weight quantization does not shrink it.

### Why 4-bit is also faster

Token generation is memory-bandwidth bound: each token reads every weight once, and does very little math with it. The AWQ paper measures arithmetic intensity of about 1 FLOP/byte during generation on an RTX 4090, far below the ~165 FLOP/byte ridge point. Halving the bytes per weight roughly halves the time per token, as long as dequantization is fused into the kernel. That is why on-device stacks care as much about kernel engineering (TinyChat, llama.cpp, ExecuTorch, MLX) as about the model.

## 7. Quantization

### The basic operation

Quantization maps a float weight `w` to a low-bit integer `q` and back:

```
q = clamp(round(w / s) + z, qmin, qmax)
ŵ = s * (q - z)
```

`s` is a scale and `z` a zero point. With symmetric quantization `z = 0` and `s = max|w| / (2^(b-1) - 1)`. For 4-bit that is `s = max|w| / 7`.

The error is dominated by the largest weights in the group, so **granularity** matters:

- per-tensor: one scale for the whole matrix, cheapest, least accurate.
- per-channel/per-row: one scale per output channel, the standard baseline.
- per-group: one scale per 128 or 32 consecutive weights. Group 128 is the default in AWQ and GPTQ; group 32 costs a little more metadata and helps at 3-4 bits.

### PTQ vs QAT

- **Post-training quantization (PTQ)**: quantize a finished model with a small calibration set. GPTQ, AWQ, GGUF k-quants, bitsandbytes all do this. Cheap and usually enough.
- **Quantization-aware training (QAT)**: simulate quantization during training so the weights adapt. More expensive, better at 2-3 bits. Apple's on-device model uses 2-bit QAT.

### The methods worth knowing

- **LLM.int8()** (arXiv:2208.07339): most activations are fine in 8-bit, but a few outlier features are not. It keeps those dimensions in 16-bit and does the rest in int8. This is the origin of the "outlier" story in LLM quantization.
- **GPTQ** (arXiv:2210.17323): one-shot, layer-wise, second-order error compensation. It quantized OPT-175B in about **4 GPU hours** to 3-4 bits with negligible accuracy loss, and gave **3.25x** (A100) and **4.5x** (A6000) end-to-end speedups. It also found that **larger models are generally easier to quantize**.
- **AWQ** (arXiv:2306.00978): not all weights matter equally. Protecting the ~1% salient channels, chosen by *activation* magnitude rather than weight magnitude, removes most of the error. Instead of mixed precision, it scales those channels up and the corresponding activations down, which is hardware-friendly. At INT4-g128 it beats GPTQ on perplexity and generalizes to instruction-tuned and multimodal models.
- **SmoothQuant** (arXiv:2211.10438): moves activation outliers into the weights by an equivalent per-channel rescale, making 8-bit weights *and* activations (W8A8) practical.
- **QLoRA** (arXiv:2305.14314): NF4 (information-theoretically optimal for normal weights), double quantization, paged optimizers. This is the standard way to fine-tune a quantized base.

### How low can you go?

Rough consensus from the papers:

| Bits | Typical outcome |
|---|---|
| 8-bit | near-lossless; good default for serving |
| 4-bit | usually fine with group size 128; the practical default |
| 3-bit | works with good methods (GPTQ/AWQ) but needs eval |
| 2-bit | special cases only: small groups, imatrix, QAT |

The GPTQ paper's OPT-175B table makes the case: at 4 bits, GPTQ's WikiText-2 perplexity was 8.37 against 8.34 for FP16, while plain round-to-nearest was 10.54. At 3 bits, round-to-nearest collapsed to 7300 and GPTQ stayed at 8.68.

## 8. Quantized models in practice

### GGUF and llama.cpp

GGUF is the file format used by llama.cpp, Ollama, LM Studio and many phone apps. The quant name tells you the scheme:

- `Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q3_K_M`, `Q2_K`: legacy and k-quants.
- `IQ2_XXS` ... `IQ4_XS`: i-quants, which use an importance matrix and are better at very low bit rates.
- Suffix `_S`/`_M`/`_L`: small/medium/large variants within a bit level; `_K` means the k-quant block scheme.

Real numbers from llama.cpp's quantizer documentation (Llama-3.1-8B):

| Type | bits/weight | Size (GiB) |
|---|---:|---:|
| F16 | 16.0 | 14.96 |
| Q8_0 | 8.5 | 7.95 |
| Q5_K_M | 5.7 | 5.33 |
| Q4_K_M | 4.89 | 4.58 |
| Q3_K_M | 4.0 | 3.74 |
| Q2_K | 3.16 | 2.95 |

The same document lists Llama 3.1 70B at 280.9 GB in FP16 and **43.1 GB at Q4_K_M**, and 405B at 1,625 GB → 249 GB. Q4_K_M is the usual sweet spot: about 4.9 bits per weight and a 4x size cut with little quality loss.

### The size formula

```
GiB ≈ parameters x bits_per_weight / 8 / 2^30  (+ scales, metadata, embeddings)
```

For 8B at 4.89 bpw: `8e9 x 4.89 / 8 / 2^30 ≈ 4.6 GiB`, which matches the measured 4.58 GiB. This is the number to check before downloading: a 4-bit 3.8B model is ~1.9 GB; a 4-bit 70B is ~35-43 GB.

### A practical workflow

1. **Pick the runtime first**: llama.cpp/GGUF for CPU and phones, AWQ/GPTQ/FP8 for vLLM on GPUs, bitsandbytes NF4 for QLoRA training.
2. **Quantize from the best float checkpoint** you have. Requantizing an already-quantized file loses quality.
3. **Keep sensitive tensors higher**: embeddings and the output head are often left at 8-bit or FP16.
4. **Use an importance matrix** for 3-bit and below: it calibrates which weights matter using real text.
5. **Evaluate on your task**, not only perplexity. Perplexity can look fine while a JSON-format task breaks.
6. **Measure tokens/s and memory**, not just size. On CPU, memory bandwidth decides; on mobile, thermal throttling decides.
7. **Watch the KV cache**: `2 x layers x kv_heads x head_dim x context x bytes`. Long context can cost more than the weights.

### Where the quantized model runs

- **Phone/laptop CPU or NPU**: GGUF + llama.cpp, ExecuTorch, ONNX Runtime, Core ML, MediaPipe.
- **Apple silicon**: MLX and llama.cpp with Metal.
- **GPU server**: vLLM or TensorRT-LLM with AWQ, GPTQ, FP8 or INT4 kernels.
- **Fine-tuning**: QLoRA with bitsandbytes NF4, then optionally merge and re-quantize for deployment.

The one-line summary: **quantization is how a small model becomes a product**. A 3.8B model is a research artifact at 7.6 GB of FP16 weights and an app at 1.9 GB of INT4 weights, and the difference between those two numbers is the difference between a demo and something that runs on a phone.

## Sources

- phi-1, "Textbooks Are All You Need": https://arxiv.org/abs/2306.11644
- Phi-3 technical report: https://arxiv.org/abs/2404.14219
- Phi-3-mini-4k-instruct model card: https://huggingface.co/microsoft/Phi-3-mini-4k-instruct
- Phi-4 technical report: https://arxiv.org/abs/2412.08905
- Phi-4-mini-instruct model card: https://huggingface.co/microsoft/Phi-4-mini-instruct
- Gemma 1 announcement: https://blog.google/technology/developers/gemma-open-models/
- Gemma 2 technical report: https://arxiv.org/abs/2408.00118
- Gemma 3 announcement: https://blog.google/technology/developers/gemma-3/
- Mistral 7B: https://arxiv.org/abs/2310.06825 and https://huggingface.co/mistralai/Mistral-7B-v0.1
- Mixtral 8x7B: https://mistral.ai/news/mixtral-of-experts
- Qwen2.5-3B-Instruct model card: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
- SmolLM2-1.7B-Instruct model card: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct
- Llama 3.2 announcement: https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/
- Small Language Models survey: https://arxiv.org/abs/2409.15790
- Chinchilla: https://arxiv.org/abs/2203.15556
- Apple Intelligence foundation models: https://machinelearning.apple.com/research/apple-intelligence-foundation-language-models
- AWQ: https://arxiv.org/abs/2306.00978
- GPTQ: https://arxiv.org/abs/2210.17323
- QLoRA: https://arxiv.org/abs/2305.14314 and https://huggingface.co/blog/4bit-transformers-bitsandbytes
- llama.cpp quantization: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
