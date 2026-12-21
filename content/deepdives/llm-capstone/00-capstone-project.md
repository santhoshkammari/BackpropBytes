# Capstone: build, align, compress and serve a small language model

One realistic project for part 09. You train a small language model from scratch,
study how its loss scales, use its representations for retrieval, teach it to follow
instructions and prefer better answers, squeeze it into a smaller budget, serve it
with a KV cache and speculative decoding, and ship a grounded app that emits
schema-valid JSON with citations. Then you report honest numbers for every stage.

CPU only. No paid API. About 22 hours, in nine milestones. It uses most of
[part 09](../parts/09-large-language-models.html): pretraining and scaling, architecture,
embeddings, post-training, efficient models, inference and serving, building with LLMs,
evaluation and safety, and a taste of reasoning.

## The brief

You are the founding ML engineer at a small reading app. The company wants an
on-device assistant that can continue a story, follow a handful of instructions,
prefer the better of two answers, run inside an 8 MB budget, stream text on a CPU,
and answer questions about a document with a citation or say "I don't know".

There is no GPU cluster and no pretrained checkpoint. You have one CPU box, public
datasets, and a deadline. The deliverable is not a chatbot demo. It is a repo plus a
report that another engineer could rerun, with a table of measured numbers and the
honest failures next to the wins.

Your finished project has:

1. **A trained base model.** Your own tokenizer, your own transformer, your own
   training loop, a validation loss in bits per byte, and a sample you are not
   ashamed to print.
2. **A scaling study.** Three sizes trained under the same token budget, a fitted
   power law, and a prediction for a fourth size that you then measure.
3. **A retrieval module.** Two indexes compared on recall@5, one lexical and one
   built from your model's hidden states.
4. **An aligned model.** LoRA supervised fine-tuning, then preference optimization,
   with held-out numbers before and after.
5. **A compression table.** int8 quantization, magnitude pruning, and distillation,
   each with quality, stored bytes, and throughput.
6. **A serving layer.** KV cache, padded batching, sampling, and speculative
   decoding, each with a correctness test and a speed measurement.
7. **A grounded app.** Retrieve, answer, cite the exact span, abstain when unsure,
   and emit JSON that validates against a schema.
8. **An evaluation and safety sheet.** Perplexity, a multiple-choice task, prompt
   injection probes, attention entropy, a logit-lens readout, and a model card.

<figure class="dg"><svg viewBox="0 0 600 150" role="img" aria-label="The capstone pipeline from data to report">
  <rect class="bx" x="8" y="30" width="86" height="44" rx="4"/>
  <text class="h" x="51" y="50" text-anchor="middle">Data</text>
  <text class="s" x="51" y="66" text-anchor="middle">stories, SFT, pairs</text>
  <rect class="bx" x="112" y="30" width="86" height="44" rx="4"/>
  <text class="h" x="155" y="50" text-anchor="middle">Tokenizer</text>
  <text class="s" x="155" y="66" text-anchor="middle">BPE, round trip</text>
  <rect class="bxa" x="216" y="30" width="86" height="44" rx="4"/>
  <text class="h" x="259" y="50" text-anchor="middle">Pretrain</text>
  <text class="s" x="259" y="66" text-anchor="middle">GPT, loss, BPB</text>
  <rect class="bxa" x="320" y="30" width="86" height="44" rx="4"/>
  <text class="h" x="363" y="50" text-anchor="middle">Align</text>
  <text class="s" x="363" y="66" text-anchor="middle">LoRA SFT, DPO</text>
  <rect class="bxa" x="424" y="30" width="86" height="44" rx="4"/>
  <text class="h" x="467" y="50" text-anchor="middle">Compress</text>
  <text class="s" x="467" y="66" text-anchor="middle">int8, prune, KD</text>
  <rect class="bxo" x="528" y="30" width="64" height="44" rx="4"/>
  <text class="h" x="560" y="50" text-anchor="middle">Serve</text>
  <text class="s" x="560" y="66" text-anchor="middle">cache, spec</text>
  <line class="ln" x1="94" y1="52" x2="112" y2="52"/>
  <line class="ln" x1="198" y1="52" x2="216" y2="52"/>
  <line class="ln" x1="302" y1="52" x2="320" y2="52"/>
  <line class="ln" x1="406" y1="52" x2="424" y2="52"/>
  <line class="ln" x1="510" y1="52" x2="528" y2="52"/>
  <rect class="bxo" x="216" y="100" width="182" height="38" rx="4"/>
  <text class="h" x="307" y="117" text-anchor="middle">Grounded app</text>
  <text class="s" x="307" y="132" text-anchor="middle">retrieve, cite, abstain, JSON</text>
  <rect class="bx" x="424" y="100" width="168" height="38" rx="4"/>
  <text class="h" x="508" y="117" text-anchor="middle">Eval and report</text>
  <text class="s" x="508" y="132" text-anchor="middle">numbers, safety, model card</text>
  <line class="ln" x1="560" y1="74" x2="560" y2="88"/>
  <line class="ln" x1="560" y1="88" x2="508" y2="88"/>
  <line class="ln" x1="508" y1="88" x2="508" y2="100"/>
  <line class="ln" x1="467" y1="74" x2="467" y2="88"/>
  <line class="ln" x1="467" y1="88" x2="307" y2="88"/>
  <line class="ln" x1="307" y1="88" x2="307" y2="100"/>
</svg>
<figcaption>The eight stages of the project. Everything is measured; nothing is assumed.</figcaption></figure>

## The data

Use real data. All of these are free and small enough to work on a CPU after slicing.

| Data | Use it for | Size and license |
|---|---|---|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) ([paper](https://arxiv.org/abs/2305.07759)) | pretraining, retrieval documents, generation | millions of short stories, CDLA-Sharing-1.0 |
| [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | supervised instruction tuning | 15k human instruction/response pairs, CC BY-SA 3.0 |
| [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) | preference pairs for DPO | tens of thousands of prompts with scored completions, MIT |
| [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) | grounded QA with citations and abstention | 100k answerable + 50k unanswerable questions, CC BY-SA 4.0 |

Slice each one: a few thousand stories for pretraining, a few hundred instructions,
a few hundred preference pairs, a few hundred QA items. Keep the license files and
cite them in your README.

## Starter material

Read, do not copy:

- [nanoGPT](https://github.com/karpathy/nanoGPT) (MIT): the smallest readable GPT training loop.
- [LitGPT](https://github.com/Lightning-AI/litgpt) (Apache-2.0): a config-driven model zoo with LoRA and quantization.
- This site's [vLLM guide](../vllm/index.html): how real serving manages the KV cache.
- The classic papers linked in the part 09 topics, starting with
  [Chinchilla](https://arxiv.org/abs/2203.15556) and [InstructGPT](https://arxiv.org/abs/2203.02155).

The reference solution in `solution/` is a worked example at toy scale: about 1,800 lines
of Python, 36 tests, and a demo that prints every number quoted in
[the walkthrough](01-reference-solution.html). Read it after you have tried each milestone
yourself, not before.

## What you build

```
your-repo/
  tinylm/            tokenizer.py model.py data.py train.py scaling.py posttrain.py
                     compress.py generate.py rag.py structured.py evaluate.py
  tests/             one file per milestone; every claim has a test
  scripts/           download_data.py train_base.py sweep_sizes.py align.py compress.py serve.py
  data/              small committed samples only; big files are downloaded
  report.md          two pages: numbers, what failed, what you would do next
  MODEL_CARD.md      intended use, limits, safety, data, measured scores
```

## Milestones

Nine milestones, about 20 hours. Each one has a done-check that a stranger can run.

<figure class="dg"><svg viewBox="0 0 600 210" role="img" aria-label="Milestones grouped by stage and their dependencies">
  <rect class="bxa" x="10" y="10" width="130" height="34" rx="4"/>
  <text class="h" x="75" y="32" text-anchor="middle">M0 setup and data</text>
  <rect class="bxa" x="160" y="10" width="110" height="34" rx="4"/>
  <text class="h" x="215" y="32" text-anchor="middle">M1 tokenizer</text>
  <rect class="bxa" x="290" y="10" width="110" height="34" rx="4"/>
  <text class="h" x="345" y="32" text-anchor="middle">M2 pretrain</text>
  <rect class="bxa" x="420" y="10" width="110" height="34" rx="4"/>
  <text class="h" x="475" y="32" text-anchor="middle">M3 scaling</text>
  <rect class="bxo" x="290" y="70" width="110" height="34" rx="4"/>
  <text class="h" x="345" y="92" text-anchor="middle">M4 retrieval</text>
  <rect class="bxo" x="420" y="70" width="110" height="34" rx="4"/>
  <text class="h" x="475" y="92" text-anchor="middle">M5 align</text>
  <rect class="bxo" x="420" y="130" width="110" height="34" rx="4"/>
  <text class="h" x="475" y="152" text-anchor="middle">M6 compress</text>
  <rect class="bxo" x="290" y="130" width="110" height="34" rx="4"/>
  <text class="h" x="345" y="152" text-anchor="middle">M7 serve</text>
  <rect class="bxo" x="120" y="130" width="140" height="34" rx="4"/>
  <text class="h" x="190" y="152" text-anchor="middle">M8 app and report</text>
  <rect class="bx" x="120" y="70" width="140" height="34" rx="4"/>
  <text class="h" x="190" y="92" text-anchor="middle">data slices and splits</text>
  <line class="ln" x1="140" y1="27" x2="160" y2="27"/>
  <line class="ln" x1="270" y1="27" x2="290" y2="27"/>
  <line class="ln" x1="400" y1="27" x2="420" y2="27"/>
  <line class="ln" x1="345" y1="44" x2="345" y2="70"/>
  <line class="ln" x1="400" y1="87" x2="420" y2="87"/>
  <line class="ln" x1="475" y1="104" x2="475" y2="130"/>
  <line class="ln" x1="420" y1="147" x2="400" y2="147"/>
  <line class="ln" x1="290" y1="147" x2="260" y2="147"/>
  <line class="ln" x1="190" y1="104" x2="190" y2="130"/>
  <text class="s" x="10" y="190" text-anchor="start">Both tracks share the data split: the test stories are touched once, at M8.</text>
</svg>
<figcaption>The two tracks: pretraining and scaling on top, alignment, compression, serving and the app below.</figcaption></figure>

### M0. Repo, data and splits (1.5 h · 2 pts)

Download the slices, clean them, deduplicate near-identical stories, and freeze the
splits. Write a manifest with file names, row counts, and hashes.

**Done when** `python scripts/prepare_data.py --check` prints the counts and hashes, a
test asserts the train/val/test files are disjoint, and the test split is read-only.

**Traps** training your tokenizer on the test split; mixing the TinyStories and
TinyStoriesV2-GPT4 variants; forgetting that Dolly and UltraFeedback prompts can overlap.

### M1. Tokenizer (2 h · 5 pts)

Train a byte-level BPE tokenizer on the training split only. Compare it with a
character-level baseline on bytes per token, vocabulary size, and round-trip on
Unicode (including emoji and invalid UTF-8 bytes).

**Done when** round-trip is exact on a fuzz set, the vocab file is versioned, and
`tests/test_tokenizer.py` covers empty text, Unicode, and save/load.

**Traps** splitting a multi-byte character; special tokens that leak into the counts;
training the tokenizer every run instead of loading the versioned file.

### M2. The model and pretraining (4 h · 15 pts)

Implement a decoder-only transformer: RMSNorm, RoPE, SwiGLU, grouped-query attention,
tied embeddings, and a KV cache. Then train on TinyStories for a fixed token budget and
report train loss, validation loss, perplexity, and bits per byte.

**Done when** `python scripts/train_base.py --steps 2000` writes a checkpoint and a
curve, `tests/test_model.py` proves the causal mask and the cache equivalence, and the
validation BPB is below your pre-registered threshold (2.5 is a reasonable target for a
10M-parameter model on this data).

**Traps** an off-by-one in the next-token targets; no causal mask (it looks great in
training and awful in generation); evaluating on windows the model trained on; forgetting
warmup in the learning-rate schedule; a parameter count that does not match the formula.

### M3. Scaling mini-study (2 h · 10 pts)

Train three sizes (for example 1M, 4M, 10M parameters) under the same token budget and
the same batch size in tokens. Fit `L(N) = E + A*N^-alpha`, then train a fourth size and
compare the prediction with the measurement.

**Done when** the report has the three points, the fit, the predicted loss for the
fourth size, the measured loss, and the percentage error. One sentence explains the
error (optimization noise, one seed, fixed token budget).

**Traps** changing the token budget between sizes; fitting on training loss; choosing
the fourth size inside the fitted range; three points and three parameters (the fit is
exact at the points, so the held-out size is the only real test).

### M4. Embeddings and retrieval (2 h · 10 pts)

Build a document index from validation stories. Compare three representations:
TF-IDF, mean-pooled last hidden state, and the last-token hidden state. Measure
recall@5 using the first sentence of each story as the query.

**Done when** a table shows the three recall numbers, a nearest-neighbor sanity check
for one query is printed, and you say whether the learned representation beat the
lexical baseline and why.

**Traps** indexing the query document itself; forgetting to normalize the vectors;
using hidden states from a model that was never trained (the baseline is supposed to be
strong).

### M5. Post-training (3 h · 15 pts)

Supervised fine-tuning with LoRA on a Dolly subset in a chat template, with the loss
masked to the response only. Then DPO on UltraFeedback pairs against a frozen copy of
the SFT model as the reference.

**Done when** you report the LoRA trainable fraction, held-out SFT loss before and
after, DPO loss, held-out preference accuracy and margin before and after, and a
before/after sample. `merge_lora` must reproduce the unmerged logits.

**Traps** training on the prompt tokens; right-padding without a mask; pairs from the
same prompt in train and eval; reporting the margin on the pairs you trained on;
forgetting that a lower DPO loss can mean memorization, not alignment.

### M6. Efficient models (2 h · 10 pts)

Quantize the aligned model to int8 (symmetric, per output channel), prune 40 percent of
the weights by magnitude, and distill the aligned model into a smaller student with a
soft-target loss and a little hard-target cross entropy.

**Done when** a Pareto table has params, stored bytes, validation perplexity, and
tokens per second for the original, int8, pruned, and distilled models, plus a test
that the quantization error is at most half a scale.

**Traps** timing the dequantized fp32 model and calling it an int8 speedup; claiming
memory savings without actually packing the weights; pruning the embeddings and the
head; reporting distillation loss instead of student quality.

### M7. Serving (2 h · 10 pts)

Implement KV-cached generation, left-padded batched generation, temperature and top-k
sampling, and greedy speculative decoding with a smaller draft model.

**Done when** tests prove cached equals uncached, batched equals one by one, and
speculative output equals the target's greedy output. A table reports tokens per
second and target forward passes, including where the cache or the draft did not help.

**Traps** position ids that ignore padding; truncating the cache at the wrong place
after a rejected token; comparing timings without a warm-up; assuming speculative
decoding always wins (a mismatched draft can be slower).

### M8. Grounded app, evaluation, report (3.5 h · 23 pts)

Build the CLI: retrieve, extract or generate an answer, cite the exact source span, and
abstain below a score threshold. Emit JSON constrained to a schema (mask every token
that would break it). Then run the evaluation suite, the safety probes, and the
interpretability readouts, and write the model card and the report.

**Done when** a transcript shows a cited answer whose span is verified against the
source, one abstention, and a constrained JSON output that parses and validates (the
unconstrained baseline should fail). The report has the numbers table and the model
card has the limits.

**Traps** a citation that points at the document but not the sentence; a constrained
decoder that only checks the first character of a token; an eval set that leaked into
training; a report that hides the negative results.

## Rubric (100 points)

| Area | Pts | What earns them |
|---|---:|---|
| Data and tokenizer | 7 | Clean splits, dedup, exact round-trip, versioned vocab |
| Model and pretraining | 15 | Correct architecture, causal and cache tests, honest BPB |
| Scaling study | 10 | Fixed budget, real fit, held-out prediction and error explained |
| Embeddings and retrieval | 10 | Three representations, recall@5, normalization, honest comparison |
| Post-training | 15 | Response-only loss, held-out numbers, merge test, what changed |
| Efficient models | 10 | Error-bound test, real stored bytes, Pareto table, no fake speedups |
| Serving | 10 | Three exactness tests, timing table, when it does not help |
| Grounded app and structured output | 13 | Verified citation, abstention, 100% schema-valid JSON |
| Evaluation, safety, interpretability | 5 | Ppl, MC, injection probes, entropy, logit lens, model card |
| Report and reproducibility | 5 | Two pages, seeds, commands, negative results, no cherry-picking |

Half credit for a stage that runs but has no measurement. No credit for a number you
did not produce.

## Deliverables

- The repo, with `README.md` (how to run), `report.md` (two pages max), and `MODEL_CARD.md`.
- One command per stage: `make data train sweep align compress serve app eval`.
- A `numbers.md` table: every metric, its value, the command that produced it, and the seed.
- A five-minute demo transcript: sample, instruction, preference, compressed model, served model, grounded answer, JSON, abstention.

## Rules

- **CPU only.** Each training run finishes in at most 20 minutes; the whole project in a day.
- **From scratch.** No pretrained weights, no API model in the loop. You may use a tokenizer you trained.
- **One seed minimum, fixed.** Set it everywhere, including data order and sampling.
- **The test split is touched once**, at the end. Every tuning decision uses validation.
- **Measure, do not borrow.** Every number in the report comes from your run. Papers are context, not evidence.
- **Negative results stay in.** If the cache is slower or DPO does not help, say so and explain.
- **No AI attribution** in commits, and no copied code without its license and a note.

## Stretch goals

- Swap MHA for GQA at equal parameters and measure the quality and KV-cache difference.
- Study position: train at 128 tokens, test at 512, then try RoPE scaling. Read
  [Lost in the Middle](https://arxiv.org/abs/2307.03172) first.
- Replace DPO with [ORPO](https://arxiv.org/abs/2403.07691) or [KTO](https://arxiv.org/abs/2402.01306) and compare on the same held-out pairs.
- Quantize to 4 bits with [GPTQ](https://arxiv.org/abs/2210.17323) or [AWQ](https://arxiv.org/abs/2306.00978) and add it to the Pareto table.
- Add self-critique to the app in the spirit of [Self-RAG](https://arxiv.org/abs/2310.11511).
- Build a small MMLU-style benchmark ([MMLU](https://arxiv.org/abs/2009.03300)) from your own questions and report chance-corrected accuracy.
- Make speculative decoding actually win: train the draft on the target's outputs and report acceptance, target forwards, and wall-clock time.

## Where to start

1. Read the part 09 sections in order, especially pretraining, architecture, post-training, efficient models, and serving.
2. Skim `model.py` and `train.py` in nanoGPT. That is the size of the code you are writing.
3. Read the Chinchilla abstract and the DPO paper's loss.
4. Do M0 and M1 today. They are small and everything else depends on them.
5. Keep a running `numbers.md` from the first run. You will not remember the numbers later.
