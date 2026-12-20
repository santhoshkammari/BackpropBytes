# 503 — Matryoshka and modern embedding models

**Part:** 11 Retrieval, Search & Generative Models > Search & Retrieval: Lexical → Dense → Hybrid > Matryoshka & modern embedding models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

An embedding used to be one fixed vector: the model had one output size, and the index paid for all of it. Modern embedding models turn two knobs that used to be fixed.

- **Size.** Matryoshka Representation Learning (MRL) trains one vector so that its first 64, 256, 1024 ... numbers are each a usable embedding. You store the vector once and choose the budget at query time.
- **Task.** Instruction-tuned embedders put the task in the input text ("given a web search query, retrieve relevant passages") so one model serves retrieval, reranking, classification, clustering and code search.

The two ideas compose. A 2025-vintage embedder often ships an LLM backbone, an instruction format, and an MRL dimension range: Qwen3-Embedding comes in 0.6B / 4B / 8B sizes with 1024 / 2560 / 4096 dimensions, 32k context, and user-defined output dimensions from 32 to 4096.

## One vector is never one size

A float32 embedding costs `d × 4` bytes. That is nothing for one sentence and everything for a corpus.

| representation | bytes / vector | 1M vectors | 100M vectors |
|---|---:|---:|---:|
| 4096-d fp32 | 16,384 | 16.4 GB | 1.6 TB |
| 1024-d fp32 | 4,096 | 4.1 GB | 410 GB |
| 768-d fp32 | 3,072 | 3.1 GB | 307 GB |
| 256-d fp32 | 1,024 | 1.0 GB | 102 GB |
| 128-d fp32 | 512 | 0.5 GB | 51 GB |
| 768-d int8 | 768 | 0.77 GB | 77 GB |
| 768-d binary | 96 | 96 MB | 9.6 GB |

The same arithmetic repeats at query time: a dot product costs `d` multiply-adds, so a 1024-d index is 16× the work of a 64-d index for every candidate it touches. Dimension is simultaneously a storage knob, a latency knob and a quality knob. MRL is the idea that one model can expose all three settings of that knob without retraining.

## Matryoshka Representation Learning

The name is the doll: a big vector contains a smaller vector, which contains a smaller one. The paper is Kusupati et al., *Matryoshka Representation Learning* (arXiv:2205.13147).

<figure class="dg">
<svg viewBox="0 0 560 190" role="img" aria-label="A 1024-dimension embedding drawn as one bar. The first 64 dimensions, the first 256 and all 1024 are each trained as a complete vector, so the same embedding can be used at three budgets.">
<text class="h" x="20" y="24">One vector, three budgets</text>
<rect class="bxa" x="40" y="120" width="30" height="30"/>
<rect class="bxo" x="70" y="120" width="90" height="30"/>
<rect class="bx" x="160" y="120" width="360" height="30"/>
<path class="la" d="M40,116 V104 H70 V116"/>
<text class="s ac" x="55" y="98" text-anchor="middle">64d</text>
<path class="lo" d="M40,92 V80 H160 V92"/>
<text class="s ok" x="100" y="74" text-anchor="middle">256d</text>
<path class="ln" d="M40,68 V56 H520 V68"/>
<text class="s m" x="280" y="50" text-anchor="middle">1024d (full)</text>
<text class="s m" x="40" y="172">dim 0</text>
<text class="s" x="280" y="172" text-anchor="middle">every prefix is trained to stand alone</text>
<text class="s m" x="520" y="172" text-anchor="end">dim 1023</text>
</svg>
<figcaption>MRL treats the vector as nested prefixes: the first 64 numbers must already retrieve or classify on their own, and each longer prefix adds detail.</figcaption>
</figure>

### The loss

An encoder `f(x)` produces `z = f(x) ∈ R^d`. Pick a nested set of sizes `M`, for example `{8, 16, 32, ..., 2048}`. For every `m ∈ M`, a classifier `W(m) ∈ R^{L×m}` reads only the first `m` coordinates `z_{1:m}`, and its loss is added with a weight `c_m`:

`L = Σ_{m∈M} c_m · CE(W(m) · z_{1:m}, y)`

This is ordinary multi-class cross-entropy at every prefix, summed. The number of prefixes is `|M| ≤ ⌊log2 d⌋`, so training cost grows logarithmically, not linearly, in the number of budgets. The prefixes are not independent models: they all read the *same* encoder output, so the gradient from the 8-d loss also shapes the first 8 coordinates that the 2048-d loss uses.

<figure class="dg">
<svg viewBox="0 0 560 230" role="img" aria-label="The encoder output feeds several prefix losses, each with its own weight, and the weighted losses are summed into one training objective.">
<text class="h" x="20" y="24">MRL loss: every prefix pays</text>
<rect class="bxa" x="20" y="86" width="96" height="46"/>
<text x="68" y="114" text-anchor="middle">encoder</text>
<path class="la" d="M116,109 H146"/>
<path class="aha" d="M146,104 L156,109 L146,114 Z"/>
<rect class="bx" x="160" y="94" width="120" height="30"/>
<text class="s mono" x="220" y="114" text-anchor="middle">z (2048d)</text>
<path class="ln" d="M280,109 H310"/>
<path class="ln" d="M310,42 V176"/>
<path class="ln" d="M310,42 H340"/>
<path class="ln" d="M310,86 H340"/>
<path class="ln" d="M310,130 H340"/>
<path class="ln" d="M310,176 H340"/>
<rect class="bxo" x="340" y="28" width="180" height="28"/>
<text class="s mono" x="350" y="47">8d: CE(W8 · z1:8)</text>
<rect class="bxo" x="340" y="72" width="180" height="28"/>
<text class="s mono" x="350" y="91">64d: CE(W64 · z1:64)</text>
<rect class="bxo" x="340" y="116" width="180" height="28"/>
<text class="s mono" x="350" y="135">256d: CE(...)</text>
<rect class="bxo" x="340" y="162" width="180" height="28"/>
<text class="s mono" x="350" y="181">2048d: CE(W2048 · z)</text>
<text class="s m" x="430" y="152" text-anchor="middle">each row × its c_m</text>
<text class="mono" x="20" y="220">L = Σ_m c_m · CE(W(m) · z1:m, y)</text>
</svg>
<figcaption>During training each prefix gets its own loss and its own weight c_m; at inference you keep only the prefix you can afford.</figcaption>
</figure>

`MRL-E` is the efficient variant: instead of one linear layer per prefix it uses a single linear layer and slices it, which removes the extra parameters at a small accuracy cost. The paper's code shows the flag directly: `is_efficient` decides whether to instantiate `len(num_feat)` separate `nn.Linear` layers or one shared layer.

```python
def matryoshka_loss(z, y, heads, weights):
    # z: (B, d) embedding, heads[m]: Linear(m, n_classes), weights: {m: c_m}
    return sum(w * F.cross_entropy(heads[m](z[:, :m]), y)
               for m, w in weights.items())
```

### Why it works

The loss does not ask each prefix to be a *different* embedding. It asks the first `m` coordinates to be a *sufficient* statistic for the label at every `m` in `M`. Because the prefixes are nested, the model is pushed to put the coarsest, most predictive factors in the earliest coordinates and increasingly fine detail later. That is a soft ordering of information by importance, learned from the data rather than chosen by a PCA-style heuristic.

It also explains the failure mode: nothing in the objective says "coordinate 900 is useless". It says "the first 900 coordinates together must be good". Truncating below the smallest trained prefix, or below what the task needs, still deletes information.

### Inference

At query time you pick any `m` (not only the trained ones; the paper shows accuracy interpolates between trained sizes) and slice. The encoder is run once at full dimension, or you can run a dedicated smaller model; the slice itself is free.

For retrieval the paper builds a cascade: use a small prefix to shortlist, then rescore survivors with a larger prefix. It reports **128× theoretical (FLOPs) and 14× wall-clock speedups** over single-shot retrieval with comparable accuracy. On ImageNet-1K classification, MRL reaches the same accuracy with up to **14× smaller representations** (about 37 dims vs 512 at 76.3%).

## Truncate, then renormalize

Embedding models return unit-norm vectors, and cosine similarity is just the dot product of unit vectors. Slicing a unit vector gives a shorter vector: `||v_{1:m}|| ≤ 1`. If you dot two slices without fixing that, every score shrinks with dimension, and a fixed threshold (or a distance-based index) silently changes meaning.

The rule, stated by the EmbeddingGemma card and followed by OpenAI, Nomic and SentenceTransformers, is:

1. take the first `m` coordinates,
2. L2-normalize again,
3. then compare.

Nomic's card puts it as layer-norm, truncate, normalize. EmbeddingGemma says users can truncate 768 to 512, 256 or 128 "and then re-normalize". OpenAI's docs make the same recommendation when using the `dimensions` parameter.

A second subtlety: normalization fixes the *scale*, not the *ranking*. A truncated vector is a different metric, and rankings can change. That is why the next section measures quality instead of assuming it.

## Adaptive retrieval: the cascade

The economic argument for MRL is a cascade: compare every document cheaply, then spend the full vector only on survivors.

<figure class="dg">
<svg viewBox="0 0 560 220" role="img" aria-label="A three stage retrieval cascade: a 64 dimension index shortlists one million documents to ten thousand, a 256 dimension pass reranks to one thousand, and a full dimension pass with a cross encoder keeps ten.">
<text class="h" x="20" y="24">Pay for precision only on survivors</text>
<rect class="bxo" x="20" y="70" width="150" height="68"/>
<text x="95" y="96" text-anchor="middle">64d index</text>
<text class="s m" x="95" y="118" text-anchor="middle">1M docs → 10k</text>
<path class="lo" d="M170,102 H200"/>
<path class="aho" d="M200,97 L210,102 L200,107 Z"/>
<rect class="bxa" x="210" y="70" width="150" height="68"/>
<text x="285" y="96" text-anchor="middle">256d rerank</text>
<text class="s m" x="285" y="118" text-anchor="middle">10k → 1k</text>
<path class="la" d="M360,102 H390"/>
<path class="aha" d="M390,97 L400,102 L390,107 Z"/>
<rect class="bx" x="400" y="70" width="140" height="68"/>
<text x="470" y="90" text-anchor="middle">1024d</text>
<text class="s m" x="470" y="108" text-anchor="middle">+ cross-encoder</text>
<text class="s m" x="470" y="126" text-anchor="middle">1k → 10</text>
<text class="s m" x="95" y="160" text-anchor="middle">cheapest per doc</text>
<text class="s m" x="285" y="160" text-anchor="middle">balanced</text>
<text class="s m" x="470" y="160" text-anchor="middle">most accurate</text>
</svg>
<figcaption>A cascade spends a cheap 64-d comparison on everything and a full model only on the few thousand survivors.</figcaption>
</figure>

Two details make or break it:

- **Recall at the first stage is the ceiling.** If the 64-d shortlist misses the right document, no later stage can recover it. Measure recall@k of stage 1, not just the final nDCG.
- **The stages must agree.** Every stage should use the same normalization and, ideally, the same distance (cosine). Mixing a normalized index with unnormalized queries produces a cascade that filters the wrong documents.

The same pattern exists without MRL, of course: BM25 → dense → cross-encoder is the classic retrieval stack. MRL's contribution is that all stages can come from *one* model and one stored vector, which removes the "which index has which embedding" bookkeeping and lets the shortlist live in RAM while the full vectors live on disk.

## Instruction-tuned embedders

The second modern change is that the embedding depends on the *task*, not only the text. INSTRUCTOR (Su et al., arXiv:2212.09741) prepends a task instruction to the input, trains on 330 instructions, and evaluates across 70 tasks (66 unseen). The point is that one embedder can be re-targeted to a task without further training.

The idea survived into every major model family:

- **E5-mistral** (Wang et al., arXiv:2401.00368) made a decoder-only LLM into an embedder with synthetic training data and multilingual coverage (93 languages).
- **NV-Embed** (Lee et al., arXiv:2405.17428) added latent-attention pooling, removed the causal attention mask for embedding, and used two-stage contrastive instruction tuning.
- **gte-Qwen2** and **Qwen3-Embedding** use an LLM backbone, a query-side instruction, and MRL output sizes (Qwen3: 32 to 4096).
- **Jina v3** uses task-specific LoRA adapters; **Jina v4** builds on a vision-language model and accepts text, images and visual documents.
- **Nomic Embed v1.5** uses prefixes such as `search_query:` and `search_document:`.
- **EmbeddingGemma** uses `task: ... | query: ...` for queries and `title: ... | text: ...` for documents.
- **Cohere** exposes the same idea as an API parameter, `input_type`, rather than as text you type.

<figure class="dg">
<svg viewBox="0 0 560 210" role="img" aria-label="The query is prefixed with a task instruction and the document with its title; both go through the same encoder and their vectors are compared with a dot product.">
<text class="h" x="20" y="24">Same encoder, different prompts</text>
<text class="s m" x="20" y="48">query side</text>
<rect class="bxa" x="20" y="56" width="250" height="34"/>
<text class="s mono" x="30" y="78">task: retrieve | query: ...</text>
<text class="s m" x="20" y="120">document side</text>
<rect class="bx" x="20" y="128" width="250" height="34"/>
<text class="s mono" x="30" y="150">title: ... | text: ...</text>
<rect class="bx" x="330" y="80" width="90" height="46"/>
<text x="375" y="108" text-anchor="middle">encoder</text>
<path class="la" d="M270,73 H300 V103 H330"/>
<path class="ln" d="M270,145 H300 V103 H330"/>
<path class="la" d="M420,103 H460"/>
<path class="aha" d="M460,98 L470,103 L460,108 Z"/>
<text class="s" x="474" y="100">q · d</text>
<text class="s m" x="474" y="117">one score</text>
</svg>
<figcaption>Instruction-tuned embedders put the task on the query side and metadata on the document side; the encoder itself is shared.</figcaption>
</figure>

### The prompt is part of the API

This is the operational gotcha. An instruction-tuned model evaluated with the wrong prompt can lose several points, and the loss is silent: nothing errors, the vectors are just worse.

- Keep the prompt used at index time and query time consistent with the model card. Documents usually get no task instruction; queries do.
- Some models are symmetric (same prompt for both sides), some asymmetric (different prompts). Read the card, do not guess.
- If you change the prompt, re-embed the corpus. A query prompt change alone is cheap; a document prompt change is a full reindex.
- Store the prompt with the index metadata. "Which instruction produced these vectors?" is a question you will ask in six months.

Instruction tuning and MRL are independent: the instruction changes *what* is embedded, MRL changes *how many* numbers you keep.

## Dimension vs quality: the measured curves

The useful question is not "does MRL work" but "how fast does quality fall as I cut". Two published curves, both on MTEB averages:

| model (benchmark) | 768 | 512 | 256 | 128 | 64 |
|---|---:|---:|---:|---:|---:|
| nomic-embed-text-v1.5 (MTEB avg) | 62.28 | 61.96 | 61.04 | 59.34 | 56.10 |
| EmbeddingGemma-300M (MTEB English v2) | 69.67 | 69.18 | 68.37 | 66.66 | — |
| EmbeddingGemma-300M (MTEB Multilingual v2) | 61.15 | 60.71 | 59.68 | 58.23 | — |

<figure class="dg">
<svg viewBox="0 0 560 260" role="img" aria-label="MTEB score against embedding size. Nomic Embed v1.5 falls from 62.28 at 768 dimensions to 56.10 at 64. EmbeddingGemma falls from 69.67 at 768 to 66.66 at 128.">
<text class="h" x="20" y="24">Quality vs dimensions (MTEB)</text>
<path class="gr" d="M70,199 H520"/>
<path class="gr" d="M70,154 H520"/>
<path class="gr" d="M70,109 H520"/>
<path class="gr" d="M70,64 H520"/>
<path class="ln" d="M70,30 V210 H520"/>
<text class="s m" x="60" y="203" text-anchor="end">56</text>
<text class="s m" x="60" y="158" text-anchor="end">60</text>
<text class="s m" x="60" y="113" text-anchor="end">64</text>
<text class="s m" x="60" y="68" text-anchor="end">68</text>
<text class="s m" x="90" y="232" text-anchor="middle">768</text>
<text class="s m" x="170" y="232" text-anchor="middle">512</text>
<text class="s m" x="250" y="232" text-anchor="middle">256</text>
<text class="s m" x="330" y="232" text-anchor="middle">128</text>
<text class="s m" x="410" y="232" text-anchor="middle">64</text>
<polyline class="lo" points="90,45 170,50 250,60 330,79"/>
<polyline class="la" points="90,128 170,132 250,142 330,161 410,198"/>
<circle class="fo" cx="90" cy="45" r="3"/>
<circle class="fo" cx="170" cy="50" r="3"/>
<circle class="fo" cx="250" cy="60" r="3"/>
<circle class="fo" cx="330" cy="79" r="3"/>
<circle class="fa" cx="90" cy="128" r="3"/>
<circle class="fa" cx="170" cy="132" r="3"/>
<circle class="fa" cx="250" cy="142" r="3"/>
<circle class="fa" cx="330" cy="161" r="3"/>
<circle class="fa" cx="410" cy="198" r="3"/>
<path class="lo" d="M430,44 H450"/>
<text class="s" x="456" y="48">Gemma-300M</text>
<path class="la" d="M430,66 H450"/>
<text class="s" x="456" y="70">Nomic v1.5</text>
<text class="s m" x="520" y="250" text-anchor="end">embedding dimensions</text>
</svg>
<figcaption>Real MRL curves: most of the quality survives the first halving, and the last 4× to 8× cut is where the drop appears.</figcaption>
</figure>

Reading the curves:

- **768 → 256 is nearly free** (Nomic −1.2, Gemma −1.3 English). That is a 3× storage cut for about one point.
- **256 → 128** costs another ~1.5 points on Nomic and ~1.7 on Gemma English.
- **128 → 64** is the cliff for Nomic: −3.2 points. Heavy truncation is where MRL's ordering stops being enough.

The curves are model- and task-specific. Retrieval usually degrades earlier than classification, and multilingual degrade differently from English. Never copy a table from a model card into a production decision; measure on your own queries.

The frontier keeps moving. Qwen3-Embedding-8B lists 4096 dimensions and MRL support down to 32; Jina v4 ships 2048 dense dimensions with MRL at 128, 256, 512, 1024 and 2048; Cohere's embed-v5.0-pro exposes `[256, 512, 768, 1024, 1536, 2048]`. OpenAI's text-embedding-3 models made the `dimensions` parameter mainstream in 2024 (small: 1536 dims, 62.3 MTEB; large: 3072 dims, 64.6).

## Compression is a second dial

Truncation is not the only way to shrink a vector. They stack:

- **int8 / uint8** quantization: 4 bytes → 1 byte per dimension, 4× smaller. With per-dimension scale factors the quality loss is usually small.
- **Binary / ubinary**: 1 bit per dimension, 32× smaller, compared with Hamming distance. Works when the model (or a post-training adaptation) is trained for it; naive sign-bit binarization can lose a lot.
- **Product quantization (PQ)**: split the vector into subvectors and store one centroid ID per subvector. A 768-d vector with 96 subvectors of 8 bits is 96 bytes, the same order as binary but with a learned codebook.

Cohere, for example, offers float, int8, uint8, binary and ubinary embeddings from the same model. A common production stack is binary (or 64-d float) for the shortlist, int8 for the rerank, and float + cross-encoder for the final top-10. Each stage trades bytes for accuracy, and MRL makes the first stage nearly free to add.

## MTEB and the number trap

Almost every number in this note is an MTEB average. MTEB (Muennighoff et al., arXiv:2210.07316) aggregates 8 task types (retrieval, reranking, STS, classification, clustering, pair classification, summarization, bitext mining) over 58 datasets and 112 languages in the original release.

An average hides exactly the thing you care about:

- **Task mix.** A model can win the average on classification and lose on retrieval. Look at the per-task columns.
- **Dataset mix.** Retrieval dominates many averages because it has many datasets; a 0.5-point average change can be noise on one dataset.
- **Truncation.** Leaderboards usually report the full dimension. The MRL table is a separate, smaller evaluation.
- **Prompt and pooling.** The same checkpoint scores differently with a different instruction, pooling mode or normalization.

Treat MTEB as a shortlist generator, not a decision. Then run a small evaluation on your own data at the dimension you will actually deploy.

## The 2026 correction: does MRL always win?

MRL is often described as if it were the only reason truncation works. A 2026 paper pushes back: *To MRL or not to MRL: Text Embeddings are Robust to Truncation Without Matryoshka Learning, Except In Heavy Truncation Scenarios* (Takeshita et al., EMNLP 2026 Findings, arXiv:2605.16608).

It applies the same truncation to models trained with and without MRL. Unless the embedding is reduced by at least 80%, truncated non-MRL embeddings are competitive with, and often better than, MRL-trained ones. The interpretation: text embeddings are already fairly robust to truncation, and MRL's explicit ordering mainly pays off when you go very small.

Practical reading:

- If your target is 128 dimensions out of 768 (83% reduction), MRL likely earns its training cost.
- If your target is 512 out of 768, test a plain model truncated to 512 before paying for MRL.
- Either way, renormalize and measure; the curve, not the label, decides.

## The one-paragraph version

MRL makes one vector serve many sizes by training every nested prefix with its own weighted loss; you truncate, renormalize, and (optionally) cascade from cheap to precise. Instruction-tuned embedders make the vector task-aware by putting the task in the prompt, with asymmetric prompts for queries and documents. Modern models combine both with LLM backbones, long context and quantized storage. The numbers say the first 2× to 3× cut is cheap, the last 4× to 8× cut is not, and the only trustworthy curve is the one you measure on your own data.

## Sources

- Kusupati et al., *Matryoshka Representation Learning*: https://arxiv.org/abs/2205.13147
- SentenceTransformers, Matryoshka training: https://sbert.net/examples/sentence_transformer/training/matryoshka/README.html
- OpenAI, new embedding models announcement: https://openai.com/index/new-embedding-models-and-api-updates/
- OpenAI embeddings guide: https://developers.openai.com/api/docs/guides/embeddings
- Nomic Embed v1.5 model card: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5
- Nussbaum et al., *Nomic Embed*: https://arxiv.org/abs/2402.01613
- EmbeddingGemma-300M model card: https://huggingface.co/google/embeddinggemma-300m
- Qwen3-Embedding-8B model card: https://huggingface.co/Qwen/Qwen3-Embedding-8B
- Zhang et al., *Qwen3 Embedding*: https://arxiv.org/abs/2506.05176
- Jina Embeddings v4 model card: https://huggingface.co/jinaai/jina-embeddings-v4
- Sturua et al., *jina-embeddings-v3*: https://arxiv.org/abs/2409.10173
- Cohere embeddings docs: https://docs.cohere.com/docs/embeddings
- Su et al., *INSTRUCTOR*: https://arxiv.org/abs/2212.09741
- Wang et al., *Improving Text Embeddings with Large Language Models*: https://arxiv.org/abs/2401.00368
- Lee et al., *NV-Embed*: https://arxiv.org/abs/2405.17428
- Chen et al., *M3-Embedding*: https://arxiv.org/abs/2402.03216
- gte-Qwen2-7B-instruct model card: https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct
- multilingual-e5-large-instruct model card: https://huggingface.co/intfloat/multilingual-e5-large-instruct
- Muennighoff et al., *MTEB*: https://arxiv.org/abs/2210.07316
- Takeshita et al., *To MRL or not to MRL*: https://arxiv.org/abs/2605.16608
