# 340 — Distillation and Combining Methods

**Part:** 09 Large Language Models > Efficient Models — Quantization, Pruning & Distillation
**Status:** done
**Started:** 2026-12-20
**Method:** primary-source sweep (arXiv papers, model technical reports, serving docs) → cross-check every number → notes

## What we are looking at

Compression has three levers: store each weight in fewer bits (quantization), keep fewer weights (pruning), and train a smaller model to behave like a larger one (distillation). Distillation is the odd one out. It is the only lever that changes the architecture, and the only one that can *add* quality rather than just preserve it. It is also the glue: in production it usually runs after pruning and before or together with quantization.

This note covers four things:
1. what distillation actually optimizes, from Hinton's soft targets to on-policy KL;
2. how it is done at scale by the labs that ship small models (Gemma, Llama, Qwen, DeepSeek, NVIDIA);
3. how it combines with pruning and quantization;
4. what it buys in speed, what it costs in quality, and what to check before deploying.

---

## The three levers

- **Quantization** keeps the architecture and shrinks each number: FP16 → FP8/INT8/INT4/FP4. Post-training methods (GPTQ, AWQ, SmoothQuant, GGUF K-quants) need no retraining; quantization-aware training (QAT) recovers more at low bits. The win is memory and bandwidth, which is exactly what decode is bound by. The catch is kernel support: a 4-bit checkpoint is only fast if the runtime has a 4-bit matmul for that hardware.
- **Pruning** removes weights, heads, channels or whole layers. Unstructured sparsity looks great on paper and often does nothing for wall-clock speed without sparse kernels; structured pruning (whole layers, attention heads, MLP channels) shrinks the model that actually runs. Pruning alone damages capability, especially reasoning, so it needs a recovery phase.
- **Distillation** trains a small *student* on a large *teacher*'s behaviour. The teacher can be a bigger model of the same family, a stronger closed model, or an earlier version of the student itself. The student can be smaller in depth, width, vocabulary, or all three.

The production pattern is a pipeline, not a choice: **prune for structure → distill for quality → quantize for bytes → evaluate the combined artifact**. Each step changes what the next one sees, so the numbers from each step alone do not add up.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Three compression levers. Pruning removes weights, distillation transfers behaviour from a teacher, quantization stores each weight in fewer bits. All three feed a smaller, cheaper model.">
<text class="h" x="20" y="24">Three levers, one goal</text>
<rect class="bxa" x="20" y="44" width="136" height="58" rx="6"/>
<text x="88" y="68" text-anchor="middle">Prune</text>
<text class="s m" x="88" y="88" text-anchor="middle">fewer weights</text>
<rect class="bxa" x="172" y="44" width="136" height="58" rx="6"/>
<text x="240" y="68" text-anchor="middle">Distill</text>
<text class="s m" x="240" y="88" text-anchor="middle">better teacher signal</text>
<rect class="bxa" x="324" y="44" width="136" height="58" rx="6"/>
<text x="392" y="68" text-anchor="middle">Quantize</text>
<text class="s m" x="392" y="88" text-anchor="middle">fewer bits</text>
<path class="ln" d="M88,102 V142"/>
<path class="ln" d="M240,102 V142"/>
<path class="ln" d="M392,102 V142"/>
<rect class="bxo" x="90" y="142" width="300" height="48" rx="6"/>
<text x="240" y="164" text-anchor="middle">smaller, cheaper model</text>
<text class="s m" x="240" y="182" text-anchor="middle">same job, if you evaluate the result</text>
<text class="s m" x="20" y="214">structure → quality → bytes</text>
</svg>
<figcaption>Pruning changes the shape, distillation recovers quality, quantization changes the bytes. They combine in that order in most shipped pipelines.</figcaption>
</figure>

---

## Distillation from first principles

### Soft targets and temperature

A normal next-token training step pushes the student toward a one-hot label. Distillation pushes it toward the teacher's full distribution. The teacher's distribution says more: for the prompt "The capital of France is", it puts most mass on "Paris" but also non-zero mass on "Lyon", "the", "located" and so on. Those relative scores are the *dark knowledge*: they tell the student how the teacher groups and confuses classes, not just which answer is right.

The softmax is sharpened by a temperature `T`:

```
p_i = exp(z_i / T) / sum_j exp(z_j / T)
```

At `T = 1` we get the model's normal distribution; as `T` grows, the distribution flattens and the small logits get relatively more weight. The distillation loss is the KL between teacher and student on the softened distributions, multiplied by `T²` so that the gradient magnitude stays comparable to the hard-label loss when you mix the two:

```
L = α · CE(student_logits, labels) + (1 − α) · T² · KL(teacher_T ‖ student_T)
```

`α` trades the hard label against the teacher. Hinton's original recipe also showed the special case of distilling an ensemble into a single model, which is the ancestor of today's "big model teaches small model" pipelines ([Hinton et al., 2015](#sources)).

### What can be transferred

Three families, from the encoder era:

- **Response-based** (logits or generated sequences): the student matches the teacher's output. This is what almost every LLM distillation does.
- **Feature-based**: the student matches hidden states or attention maps. MiniLM distils the teacher's last-layer self-attention (attention distributions and the scaled dot-product between values); TinyBERT adds attention matrices, hidden states and embedding outputs, with layer matching between student and teacher ([MiniLM](#sources), [TinyBERT](#sources)).
- **Relation-based**: the student matches how examples relate to each other, not the outputs themselves.

Decoder-only LLMs mostly use response-based distillation because hidden-state matching needs a layer correspondence and a shared architecture. It is used, but it is not what the big model reports describe.

### Forward KL, reverse KL, and what they optimize

For distributions `p` (teacher) and `q` (student):

- **Forward KL** `KL(p ‖ q)` is mode-covering. Wherever the teacher has mass, the student must have mass too, so the student spreads probability over the teacher's low-probability regions. With a student that has less capacity, this can make it hedge.
- **Reverse KL** `KL(q ‖ p)` is mode-seeking. The student is punished for putting mass where the teacher has none, so it concentrates on the teacher's main modes. MiniLLM argues this is the right objective for generative LMs: it stops the student from overestimating the low-probability regions of the teacher ([MiniLLM](#sources)).
- **Skew KL** interpolates the two and is the loss DistiLLM uses to get better students with an adaptive off-policy schedule ([DistiLLM](#sources)).

There is no universal winner. Forward KL tends to give better coverage and calibration; reverse KL tends to give sharper, more precise generations. The choice is a product decision as much as a research one.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Distillation loss flow. Teacher logits go through softmax with temperature T to soft targets. Student logits do the same. Their KL divergence is multiplied by T squared. The student logits also go through a cross-entropy against hard labels, and the two losses are mixed by alpha.">
<defs><marker id="t340d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">What a distillation step computes</text>
<rect class="bxa" x="20" y="44" width="120" height="42" rx="5"/>
<text x="80" y="70" text-anchor="middle">Teacher logits</text>
<rect class="bx" x="20" y="116" width="120" height="42" rx="5"/>
<text x="80" y="142" text-anchor="middle">Student logits</text>
<rect class="bx" x="196" y="44" width="120" height="42" rx="5"/>
<text class="s" x="256" y="62" text-anchor="middle">softmax / T</text>
<text class="s m" x="256" y="78" text-anchor="middle">soft targets</text>
<rect class="bx" x="196" y="116" width="120" height="42" rx="5"/>
<text class="s" x="256" y="134" text-anchor="middle">softmax / T</text>
<text class="s m" x="256" y="150" text-anchor="middle">student probs</text>
<rect class="bxw" x="356" y="80" width="104" height="42" rx="5"/>
<text class="s" x="408" y="98" text-anchor="middle">KL × T²</text>
<text class="s m" x="408" y="114" text-anchor="middle">soft loss</text>
<rect class="bx" x="196" y="188" width="120" height="42" rx="5"/>
<text class="s" x="256" y="206" text-anchor="middle">cross-entropy</text>
<text class="s m" x="256" y="222" text-anchor="middle">hard labels</text>
<rect class="bxo" x="356" y="188" width="104" height="42" rx="5"/>
<text class="s" x="408" y="206" text-anchor="middle">α · hard</text>
<text class="s" x="408" y="222" text-anchor="middle">+ (1−α) · soft</text>
<path class="ln" d="M140,65 H196" marker-end="url(#t340d2a)"/>
<path class="ln" d="M140,137 H196" marker-end="url(#t340d2a)"/>
<path class="ln" d="M316,65 V92 H356" marker-end="url(#t340d2a)"/>
<path class="ln" d="M316,137 V110 H356" marker-end="url(#t340d2a)"/>
<path class="ln" d="M316,209 H356" marker-end="url(#t340d2a)"/>
<path class="la" d="M408,122 V188" marker-end="url(#t340d2a)"/>
<text class="s ac" x="424" y="158">sum</text>
</svg>
<figcaption>Two losses share the student logits: KL against the teacher's softened distribution (scaled by T²) and ordinary cross-entropy against the label.</figcaption>
</figure>

---

## The LLM distillation family tree

| Family | Teacher signal | Needs teacher weights or logits? | Examples |
|---|---|---|---|
| Sequence-level / black-box | Teacher-generated text | No, samples are enough | SeqKD, Orca, DeepSeek-R1 distills |
| Logit / white-box | Full or top-k distribution | Yes | Gemma 2/3, Llama 3.2, Qwen3 |
| On-policy | Teacher scores student-generated tokens | Yes, during training | GKD, MiniLLM, Qwen3 on-policy phase |
| Self-distillation | The model's own pre-quantized or pre-finetuned outputs | No separate teacher | LLM-QAT, BitDistiller, Medusa |
| Feature-level | Hidden states, attention maps | Yes, plus layer matching | MiniLM, TinyBERT |

A few distinctions matter in practice:

- **Sequence-level distillation** replaces the human target with the teacher's greedy or beam output. Kim & Rush showed this works for NMT and, surprisingly, removes much of the need for beam search: their best student ran 10× faster than the teacher with little loss, and adding weight pruning gave a 13× smaller student at −0.4 BLEU ([SeqKD](#sources)).
- **Logit distillation** gives a denser signal per token but requires teacher logits at training time, which means either the teacher's weights or an API that returns logits (most do not).
- **On-policy distillation** trains on sequences the *student* generates, scored by the teacher. This fixes the distribution mismatch between teacher-forced training and student inference (exposure bias). GKD formalizes it and allows arbitrary student/teacher divergences; DistiLLM makes it cheaper with an adaptive off-policy schedule ([GKD](#sources), [DistiLLM](#sources)).
- **Reasoning distillation** is sequence-level distillation of long chain-of-thought traces. DeepSeek-R1 is the cleanest public example: 800k samples from R1, SFT only, no RL stage on the students ([DeepSeek-R1](#sources)).
- **Self-distillation** uses the model as its own teacher, which is what makes data-free QAT possible: quantize the model, then match its own full-precision outputs.

---

## Distillation at scale

The pattern in every recent model report is the same: the small models are not trained from scratch with fewer FLOPs, they are trained *long* on a stronger model's distribution. Distillation lets the lab spend a large teacher's compute once and reuse it across the small models.

### Gemma 2 and Gemma 3

Gemma 2 trains its 2B and 9B models with knowledge distillation instead of next-token prediction, on more than **50× the compute-optimal token quantity** predicted by Chinchilla-style scaling; the 27B model is trained from scratch. The paper's motivation is explicitly "simulate training beyond the number of available tokens": the teacher's distribution is a richer target per token, so more tokens keep helping. Gemma 3 goes further: **all** Gemma 3 models are trained with distillation, and the smallest instruction-tuned model is claimed to be competitive with the previous generation's 27B IT model ([Gemma 2](#sources), [Gemma 3](#sources)).

### Llama 3.2 1B and 3B

Meta's model card states that the 1B and 3B text models **incorporated logits from Llama 3.1 8B and 70B** during pretraining, using them as token-level targets, and that **knowledge distillation was used after pruning to recover performance** ([Llama 3.2 model card](#sources)). The 1B model is 1.2358B parameters in BF16 (HF safetensors metadata). The same card describes a deployment twist: the 1B/3B checkpoints are quantized with a 4-bit groupwise scheme (group size 32) for weights and 8-bit per-token dynamic activations for the ExecuTorch/Arm CPU path, produced with QAT + LoRA in post-training. That is the full pipeline on one model family: prune, distill, quantize-aware-train.

### Qwen3: strong-to-weak distillation

Qwen3 post-trains the flagship models with a four-stage recipe (long-CoT cold start, reasoning RL, thinking-mode fusion, general RL), then distils them into the smaller models instead of repeating that expensive recipe for each size. The report calls it **strong-to-weak distillation** and splits it in two phases:

1. **Off-policy**: the student imitates teacher responses generated in both `/think` and `/no_think` modes, which teaches basic reasoning and mode switching.
2. **On-policy**: the student generates responses, and its logits are aligned to the teacher's (Qwen3-32B or Qwen3-235B-A22B) by minimizing KL.

The report's claim is strong: distillation beats RL on performance while needing about **1/10 of the GPU hours**, and it improves pass@64, which RL did not ([Qwen3](#sources)). Table 21 of the report gives Qwen3-8B numbers such as AIME'24 55.0 and MATH500 92.4 for off-policy distillation.

### DeepSeek-R1: reasoning as data

DeepSeek-R1 curates ~800k samples with R1 (about 600k reasoning plus 200k non-reasoning), then fine-tunes six dense open models on them: Qwen2.5-Math-1.5B/7B, Qwen2.5-14B/32B, Llama-3.1-8B and Llama-3.3-70B-Instruct. No RL stage is applied to the distilled models. The reported result for R1-Distill-Qwen-1.5B is 28.9% on AIME and 83.9% on MATH, which the report says beats GPT-4o and Claude-3.5-Sonnet on math benchmarks ([DeepSeek-R1](#sources)). This is the cheapest form of distillation: no logits, no teacher weights, just a big file of good traces.

### Minitron: pruning plus distillation

NVIDIA's Minitron compresses Llama 3.1 8B to 4B and Mistral NeMo 12B to 8B. The pipeline is: prune (depth, or joint hidden/attention/MLP width), then distill from the original teacher, optionally after lightly fine-tuning the teacher on the distillation data when the original data is unavailable. The reported trade-off is instructive:

- Llama-3.1-Minitron-4B: width pruning gives MMLU 60.5 and GSM8K 41.24; depth pruning gives MMLU 58.7 but GSM8K 16.8.
- Throughput: depth pruning is ~2.7× faster than the 8B teacher, width pruning ~1.7-1.8×.
- MN-Minitron-8B from Mistral NeMo 12B is ~1.2× faster.

So the structurally cheaper option (depth) is not automatically the quality-preserving one, and reasoning benchmarks expose the difference far more than MMLU ([Minitron](#sources)).

### Distillation scaling laws

Busbridge et al. derive a scaling law for distilled performance as a function of compute split between teacher and student. Their conclusions are practical: when a teacher already exists, or many students are trained from it, distillation beats supervised learning up to a compute level that scales with student size; when only one student is trained and the teacher must also be trained, supervised learning is generally preferable. Distillation is not free magic; it is a way to amortize a teacher ([Distillation Scaling Laws](#sources)).

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="A production compression pipeline. A large teacher is pruned to a smaller structure, distilled to recover quality, quantized to fewer bits, evaluated, and deployed. Each stage has a different cost.">
<defs><marker id="t340d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Production pipeline</text>
<rect class="bx" x="16" y="48" width="84" height="46" rx="5"/>
<text class="s" x="58" y="68" text-anchor="middle">Teacher</text>
<text class="s m" x="58" y="84" text-anchor="middle">70B FP16</text>
<rect class="bx" x="122" y="48" width="84" height="46" rx="5"/>
<text class="s" x="164" y="68" text-anchor="middle">Prune</text>
<text class="s m" x="164" y="84" text-anchor="middle">structure</text>
<rect class="bx" x="228" y="48" width="84" height="46" rx="5"/>
<text class="s" x="270" y="68" text-anchor="middle">Distill</text>
<text class="s m" x="270" y="84" text-anchor="middle">quality</text>
<rect class="bx" x="334" y="48" width="84" height="46" rx="5"/>
<text class="s" x="376" y="68" text-anchor="middle">Quantize</text>
<text class="s m" x="376" y="84" text-anchor="middle">bytes</text>
<rect class="bxo" x="228" y="140" width="190" height="44" rx="5"/>
<text class="s" x="323" y="160" text-anchor="middle">Evaluate the combined artifact</text>
<text class="s m" x="323" y="176" text-anchor="middle">not each step in isolation</text>
<path class="ln" d="M100,71 H122" marker-end="url(#t340d3a)"/>
<path class="ln" d="M206,71 H228" marker-end="url(#t340d3a)"/>
<path class="ln" d="M312,71 H334" marker-end="url(#t340d3a)"/>
<path class="lo" d="M376,94 V140" marker-end="url(#t340d3a)"/>
<text class="s m" x="20" y="196">order matters: each step changes the next one's starting point</text>
</svg>
<figcaption>The usual order is prune, distill, quantize. The final evaluation must be on the combined model, because errors compound.</figcaption>
</figure>

---

## Mixed compression strategies

### Prune, then distill

This is the dominant recipe for small open models (Minitron, Llama 3.2). Pruning picks the structure; distillation fills it back in. Two lessons from the papers:

- **Recover with distillation, not just LoRA.** LLM-Pruner can recover a structurally pruned model with LoRA in about 3 hours on 50K samples, which is cheap but leaves a gap ([LLM-Pruner](#sources)). Minitron's distillation stage is what gets the 4B model close to the 8B teacher on MMLU.
- **The teacher should see the distillation data.** When the original training data is gone, lightly fine-tuning the teacher on the available distillation set first helps the student ([Minitron](#sources)).
- **Continued pretraining is the cheaper cousin.** Sheared LLaMA prunes LLaMA2-7B to 1.3B/2.7B and keeps training the pruned model, reaching competitive small models with 3% of the compute of training from scratch ([Sheared LLaMA](#sources)). Distillation usually gives a stronger signal per token, but it needs a teacher that can be run.

### Quantize, then distill (QAT with a distillation loss)

At 8 bits post-training quantization is close to lossless; at 4 bits and below, the error shows. The fix is to train the quantized model against its own full-precision outputs:

- **LLM-QAT** does data-free distillation: generate text from the pretrained model, then train the quantized model to match it, including KV-cache quantization, down to 4 bits on LLaMA 7B/13B/30B ([LLM-QAT](#sources)).
- **BitDistiller** combines QAT with self-distillation using a confidence-aware KL, targeting 3-bit and 2-bit weights ([BitDistiller](#sources)).
- Newer FP4 formats (NVFP4, MXFP4) pair microscaled 4-bit floats with quantization-aware distillation to recover accuracy on Blackwell-class hardware ([NVFP4-QAD](#sources)).

The important point: quantization-aware distillation is still distillation. The "teacher" is the same model before quantization, and the loss is the same KL.

### Sparse, then quantize

SparseGPT prunes GPT-family models to 50% sparsity in one shot with no retraining, reaches 60% with negligible perplexity increase on OPT-175B/BLOOM-176B, supports 2:4 and 4:8 semi-structured patterns, and is explicitly compatible with weight quantization ([SparseGPT](#sources)). Wanda gets competitive results with no weight update at all, using weight magnitude times input activation per output channel ([Wanda](#sources)). Structured sparsity is the only kind that reliably turns into speed on dense hardware; 2:4 needs Ampere-or-newer sparse tensor cores.

### Distil for speculative decoding

Speculative decoding uses a small draft model to propose tokens that the big model verifies. The better the draft matches the target, the higher the acceptance rate. DistillSpec distils the draft from the target with on-policy data and a divergence chosen for the decoding strategy, getting 10-45% speedups over standard speculative decoding; combining target distillation with draft distillation reached 6-10× lower decoding latency with minimal quality drop in their experiments ([DistillSpec](#sources)). EAGLE distils/uses the target's second-to-top-layer features and reports 2.7-3.5× latency speedup and 2× throughput on LLaMA2-Chat 70B ([EAGLE](#sources)); Medusa trains extra decoding heads and can self-distil when no training data is available, reporting 2.2× (Medusa-1) and 2.3-3.6× (Medusa-2) ([Medusa](#sources)).

### Merge instead of train

Model merging is the other "combining method": take several fine-tuned checkpoints and average or edit their weights. Model soups average hyperparameter variants at no inference cost ([Model Soups](#sources)); task arithmetic adds and negates task vectors ([Task Arithmetic](#sources)); TIES resolves sign conflicts and trims redundant deltas ([TIES](#sources)); DARE randomly drops and rescales deltas so 90-99% can be removed before merging ([DARE](#sources)). Merging is cheap and needs no teacher, but it combines *existing* capabilities; it does not shrink the model. It is what you use when you want one checkpoint with many skills rather than a smaller checkpoint.

---

## Speed-quality trade-offs

All numbers below are from the papers' own abstracts or reports; compare them with care, since hardware, baselines and eval sets differ.

| Method | Size / speed | Quality |
|---|---|---|
| DistilBERT | 40% smaller, 60% faster than BERT | 97% of BERT on GLUE |
| TinyBERT 4L | 7.5× smaller, 9.4× faster | 96.8% of BERT-base on GLUE; 6L on par |
| SeqKD (NMT) | 10× faster student | little BLEU loss; +prune = 13× fewer params, −0.4 BLEU |
| Gemma 2 2B/9B | distilled, trained >50× compute-optimal tokens | competitive with models 2-3× bigger |
| Llama-3.1-Minitron-4B | 2.7× (depth) / 1.7-1.8× (width) faster than 8B | MMLU 58.7 depth / 60.5 width; GSM8K 16.8 depth / 41.24 width |
| Qwen3 small models | ~1/10 GPU hours of RL | better than RL per the report; higher pass@64 |
| GPTQ 4-bit | 3.25× (A100) / 4.5× (A6000) end-to-end vs FP16 | negligible accuracy loss at 3-4 bits on 175B |
| AWQ 4-bit + TinyChat | >3× vs HF FP16 | protects 1% salient channels |
| SmoothQuant W8A8 | 1.56× speedup, 2× memory | negligible accuracy loss |
| DistillSpec | 10-45% over standard SD; 6-10× latency with target distill | minimal drop in their setup |
| EAGLE | 2.7-3.5× latency, 2× throughput | distribution preserved |
| Medusa | 2.2× (Medusa-1), 2.3-3.6× (Medusa-2) | lossless for Medusa-1 |

How to read the table:

- **Distillation buys architecture, quantization buys bytes.** A distilled 4B model is cheaper than an 8B model at any precision, because it does fewer FLOPs per token. A 4-bit 8B model is cheaper in memory but does the same math. You usually want both.
- **Gains do not multiply cleanly.** A 2× smaller model at 4× fewer bits is not 8× faster: decode is bandwidth-bound, prefill is compute-bound, and kernel overheads eat small gains. Measure end-to-end tokens/s and p95 latency at your batch size.
- **The quality cost is uneven.** MMLU moves little; GSM8K, long context, multilingual and safety move more. Minitron's depth-pruned 4B kept MMLU 58.7 but fell to GSM8K 16.8, which is the kind of gap an average score hides.

---

## Deployment considerations

1. **Do the memory budget first.** Weights + KV cache + activations must fit. Decode reads every weight per token, so `tokens/s ≈ bandwidth / bytes-read-per-token` (roughly `BW / (2·P·b)` for weight-only `b`-bit). A 7B model at 4 bits is ~3.5 GB of weights versus 14 GB at FP16; the saved 10 GB is KV cache and batch. For long context, KV cache can be the bigger term, which is why KV-cache quantization exists.
2. **Match the format to the hardware.** GPU serving: FP8, AWQ/GPTQ 4-bit, INT8; vLLM documents AWQ, GPTQ, FP8, GGUF, BitsAndBytes, INT4/INT8 and quantized KV cache among its supported paths. CPU/laptop: GGUF K-quants via llama.cpp. Phone/NPU: integer-only pipelines with 8-bit activations, as in MobileQuant.
3. **Batch size changes the story.** Weight-only quantization helps most at small batch, where decode is memory-bound. At large batch the GPU becomes compute-bound and the same 4-bit weights buy less. Choose the precision for the batch you actually serve.
4. **Evaluate the artifact, on your task.** Run the combined model (pruned + distilled + quantized) on a held-out set from your own domain, plus safety and long-context probes. Do not add up per-step claims.
5. **Check provenance and licences.** Teacher outputs may carry terms of use, the student inherits the teacher's licence obligations, and distillation data may contain benchmark contamination. DeepSeek-R1's open reasoning traces are a deliberate exception, not the norm.
6. **Keep the teacher and the recipe.** Distillation is an experiment with many knobs (temperature, α, loss, data mix, on-policy ratio). Version the teacher, the data and the config, and keep an FP16 reference for regression tests.
7. **Alignment does not automatically transfer.** A distilled student imitates the teacher's visible behaviour, including refusals in the data, but RLHF/DPO alignment is a separate post-training step. Llama 3.2, for example, still runs SFT, rejection sampling and DPO after distillation.

---

## Failure modes and gotchas

- **Capacity gap.** A student that is too small cannot represent the teacher's distribution; forward KL then makes it hedge, and reverse KL makes it collapse onto a few modes. Speculative KD and Orca 2 are two different responses to this.
- **Exposure bias.** Off-policy training on teacher text does not match the student's own inference distribution. On-policy distillation fixes it at a cost (GKD, MiniLLM, DistiLLM).
- **Bad on-policy feedback.** Student-generated sequences can be so far off the teacher's distribution that the teacher's scores are not useful. SKD interleaves student proposals with teacher corrections.
- **Imitation is not reasoning.** Orca 2 argues that copying the teacher's answer style can cap the student; teaching multiple solution strategies works better. Phi-4's report says its data recipe lets it surpass its GPT-4 teacher on STEM QA, which is a reminder that distillation is one input to capability, not the whole story.
- **Contamination.** Teacher-generated data can leak benchmark items. Test the student on items the teacher never saw.
- **Quantizing the distilled model can undo the distillation.** Evaluate the final combined artifact; a 4-bit kernel without proper scales can cost more than distillation recovered.

---

## Sources

- Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531. https://arxiv.org/abs/1503.02531
- Sanh et al. *DistilBERT.* arXiv:1910.01108. https://arxiv.org/abs/1910.01108
- Jiao et al. *TinyBERT.* arXiv:1909.10351. https://arxiv.org/abs/1909.10351
- Wang et al. *MiniLM.* arXiv:2002.10957. https://arxiv.org/abs/2002.10957
- Kim, Rush. *Sequence-Level Knowledge Distillation.* arXiv:1606.07947. https://arxiv.org/abs/1606.07947
- Gu et al. *MiniLLM: On-Policy Distillation of Large Language Models.* arXiv:2306.08543. https://arxiv.org/abs/2306.08543
- Agarwal et al. *GKD: On-Policy Distillation of Language Models.* arXiv:2306.13649. https://arxiv.org/abs/2306.13649
- Ko et al. *DistiLLM.* arXiv:2402.03898. https://arxiv.org/abs/2402.03898
- Mukherjee et al. *Orca.* arXiv:2306.02707. https://arxiv.org/abs/2306.02707
- Mitra et al. *Orca 2.* arXiv:2311.11045. https://arxiv.org/abs/2311.11045
- Gemma Team. *Gemma 2.* arXiv:2408.00118. https://arxiv.org/abs/2408.00118
- Gemma Team. *Gemma 3 Technical Report.* arXiv:2503.19786. https://arxiv.org/abs/2503.19786
- Meta. *Llama 3.2 model card.* https://huggingface.co/meta-llama/Llama-3.2-1B
- Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388. https://arxiv.org/abs/2505.09388
- DeepSeek-AI. *DeepSeek-R1.* arXiv:2501.12948. https://arxiv.org/abs/2501.12948
- Sreenivas et al. *Minitron: LLM Pruning and Distillation in Practice.* arXiv:2408.11796. https://arxiv.org/abs/2408.11796
- Busbridge et al. *Distillation Scaling Laws.* arXiv:2502.08606. https://arxiv.org/abs/2502.08606
- Ma et al. *LLM-Pruner.* arXiv:2305.11627. https://arxiv.org/abs/2305.11627
- Xia et al. *Sheared LLaMA.* arXiv:2310.06694. https://arxiv.org/abs/2310.06694
- Frantar, Alistarh. *SparseGPT.* arXiv:2301.00774. https://arxiv.org/abs/2301.00774
- Sun et al. *Wanda.* arXiv:2306.11695. https://arxiv.org/abs/2306.11695
- Liu et al. *LLM-QAT.* arXiv:2305.17888. https://arxiv.org/abs/2305.17888
- Du et al. *BitDistiller.* arXiv:2402.10631. https://arxiv.org/abs/2402.10631
- NVIDIA. *Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery.* arXiv:2601.20088. https://arxiv.org/abs/2601.20088
- Frantar et al. *GPTQ.* arXiv:2210.17323. https://arxiv.org/abs/2210.17323
- Lin et al. *AWQ.* arXiv:2306.00978. https://arxiv.org/abs/2306.00978
- Xiao et al. *SmoothQuant.* arXiv:2211.10438. https://arxiv.org/abs/2211.10438
- Zhou et al. *DistillSpec.* arXiv:2310.08461. https://arxiv.org/abs/2310.08461
- Leviathan et al. *Fast Inference from Transformers via Speculative Decoding.* arXiv:2211.17192. https://arxiv.org/abs/2211.17192
- Li et al. *EAGLE.* arXiv:2401.15077. https://arxiv.org/abs/2401.15077
- Cai et al. *Medusa.* arXiv:2401.10774. https://arxiv.org/abs/2401.10774
- Wortsman et al. *Model Soups.* arXiv:2203.05482. https://arxiv.org/abs/2203.05482
- Ilharco et al. *Task Arithmetic.* arXiv:2212.04089. https://arxiv.org/abs/2212.04089
- Yadav et al. *TIES-Merging.* arXiv:2306.01708. https://arxiv.org/abs/2306.01708
- Yu et al. *DARE.* arXiv:2311.03099. https://arxiv.org/abs/2311.03099
- Ng et al. *MobileQuant.* arXiv:2408.13933. https://arxiv.org/abs/2408.13933
- Abdin et al. *Phi-4 Technical Report.* arXiv:2412.08905. https://arxiv.org/abs/2412.08905
- Xia et al. *Speculative Knowledge Distillation.* arXiv:2410.11325. https://arxiv.org/abs/2410.11325
- vLLM. *Quantization docs.* https://docs.vllm.ai/en/latest/features/quantization/
- llama.cpp. *Quantize README.* https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
