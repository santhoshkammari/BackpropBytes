# 303 — Contextual embeddings

**Part:** 08 NLP & Applications > Representation Lineage: How Text Becomes Numbers
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A static embedding is a lookup table: one vector per word type. `bank` gets the same vector in *river bank* and *bank loan*. A contextual embedder is a function instead: the vector for a token depends on the whole sequence around it.

That sounds like one idea, but the field uses "contextual embedding" for three different objects, and mixing them up causes most of the confusion:

1. **Token states** from an encoder, shape `(T, d)`: one vector per token, each informed by its neighbours. This is what ELMo and BERT produce.
2. **A pooled sentence vector**, shape `(d,)`: one vector for a sentence or passage, made by pooling token states. This is what Sentence-BERT and modern embedding models produce for search.
3. **A retrieval embedding**: a pooled vector trained so that cosine similarity ranks relevant documents above irrelevant ones. The vector is the same shape as (2), but the objective is contrastive retrieval, not next-token prediction.

The lineage runs from static vectors → ELMo's frozen contextual features → BERT's bidirectional encoder and fine-tuning → Sentence-BERT's siamese sentence embeddings → decoder-LLM embedders trained on massive contrastive data. The architecture changes each time; the core question stays the same: *what should one vector represent, and what objective makes it useful?*

The one-line version:

```text
static:      E[w]                       one vector per word type
contextual:  h_t = f_θ(w_1 ... w_T)[t]   one vector per token occurrence
sentence:    s = pool(h_1 ... h_T)       one vector per sequence
retrieval:   normalize(s), rank by s_q · s_d
```

## 1. The polysemy problem

Polysemy is one word, several related meanings: `bank` (river edge, financial institution), `table` (furniture, data layout), `play` (game, theatre, instrument). A static embedding has to average all of them into one point. The result is a vector that is close to *both* senses but not exactly either one.

The geometry is not hopeless. Arora et al. showed that multiple senses can live in **linear superposition** inside a single word vector, and that sparse coding can recover vectors that approximately capture the individual senses. Each recovered sense comes with one of about 2,000 "discourse atoms" that describes which other words co-occur with it ([Arora et al., TACL 2018](https://arxiv.org/abs/1601.03764)). So a polysemous vector is not a meaningless average; it is a sum of parts. But the model still has to choose which part it wants at inference time, and a lookup table gives it no context to choose with.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="The token bank gets one static vector, but different contextual vectors in the river bank and bank loan sentences.">
<defs><marker id="rd303a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One token, two meanings</text>
<text class="s m" x="250" y="22">contextual vector</text>
<rect class="bxa" x="20" y="40" width="54" height="28" rx="4"/><text class="mono" x="47" y="59" text-anchor="middle">bank</text>
<rect class="bx" x="78" y="40" width="40" height="28" rx="4"/><text class="mono" x="98" y="59" text-anchor="middle">of</text>
<rect class="bx" x="122" y="40" width="42" height="28" rx="4"/><text class="mono" x="143" y="59" text-anchor="middle">the</text>
<rect class="bx" x="168" y="40" width="56" height="28" rx="4"/><text class="mono" x="196" y="59" text-anchor="middle">river</text>
<path class="ln" d="M228,54 H242" marker-end="url(#rd303a)"/>
<rect class="bxo" x="250" y="36" width="210" height="36" rx="4"/>
<text class="s mono" x="258" y="59">[0.82, 0.15, 0.44, ...]</text>
<rect class="bxa" x="20" y="88" width="54" height="28" rx="4"/><text class="mono" x="47" y="107" text-anchor="middle">bank</text>
<rect class="bx" x="78" y="88" width="54" height="28" rx="4"/><text class="mono" x="105" y="107" text-anchor="middle">loan</text>
<path class="ln" d="M136,102 H242" marker-end="url(#rd303a)"/>
<rect class="bxo" x="250" y="84" width="210" height="36" rx="4"/>
<text class="s mono" x="258" y="107">[0.12, 0.91, 0.37, ...]</text>
<text class="h wa" x="20" y="160">Static lookup</text>
<rect class="bxw" x="20" y="172" width="230" height="36" rx="4"/>
<text class="s mono" x="28" y="195">bank → [0.47, 0.53, ...]</text>
<text class="s wa" x="20" y="232">The two senses share it; context cannot change it.</text>
<text class="s m" x="20" y="254">Contextual: h(bank) = f(the whole sentence).</text>
</svg>
<figcaption>A static table gives both senses the same vector. A contextual model computes the vector from the sentence, so the two occurrences can differ.</figcaption>
</figure>

The contextual answer is not "assign each word a dictionary sense." ELMo and BERT produce a vector per occurrence, and that vector can encode a mixture of sense, syntax, position and discourse. Probing and word-sense-disambiguation experiments show the information is there; they do not show the model has a clean list of senses. Arora's superposition view is a useful reminder that context may *select* a direction in a vector space rather than switch between discrete entries.

## 2. ELMo: context enters the picture

**ELMo** ("Embeddings from Language Models", Peters et al., NAACL 2018) was the model that made contextual features a default part of NLP pipelines. Its immediate predecessor was **CoVe** (McCann et al., 2017), which took the LSTM encoder of a machine-translation model and used its states as contextual word vectors. CoVe showed the idea worked; ELMo made the language model the pretraining task and exposed every layer ([CoVe, arXiv:1708.00107](https://arxiv.org/abs/1708.00107); [ELMo, arXiv:1802.05365](https://arxiv.org/abs/1802.05365)).

### The architecture

ELMo is a two-layer **bidirectional language model** (biLM). For a token `k`:

- the input is a character n-gram convolution with 2,048 filters, followed by two highway layers, producing a 512-dimensional token representation;
- two biLSTM layers process the sequence, each with 4,096 units and a 512-dimensional projection;
- the forward and backward directions are concatenated in each layer.

That gives **`2L + 1 = 3` representations per token** when `L = 2`: the token layer `x_k`, the first biLSTM layer `h_{k,1}`, and the second biLSTM layer `h_{k,2}`. The biLM is pretrained on the 1B Word Benchmark (about 30 million sentences) for 10 epochs; the average perplexity is 39.7.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="ELMo's frozen biLM produces three vectors per token, x and h1 and h2; a task-specific softmax mix with a scalar gamma weights them before a task head.">
<defs><marker id="rd303b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">ELMo: 3 vectors per token, mixed per task</text>
<text class="s m" x="32" y="62">biLM (frozen)</text>
<rect class="bxa" x="36" y="74" width="158" height="46" rx="4"/>
<text x="115" y="94" text-anchor="middle">x: token + CNN</text>
<text class="s m" x="115" y="110" text-anchor="middle">char CNN 2048 → 512</text>
<rect class="bx" x="36" y="136" width="158" height="46" rx="4"/>
<text x="115" y="156" text-anchor="middle">h1: biLSTM 1</text>
<text class="s m" x="115" y="172" text-anchor="middle">4096 → 512</text>
<rect class="bx" x="36" y="198" width="158" height="46" rx="4"/>
<text x="115" y="218" text-anchor="middle">h2: biLSTM 2</text>
<text class="s m" x="115" y="234" text-anchor="middle">4096 → 512</text>
<text class="s m" x="36" y="266">2 layers → 2L+1 = 3</text>
<path class="ln" d="M194,160 H238" marker-end="url(#rd303b)"/>
<text class="h" x="250" y="62">Task-specific mix</text>
<text class="s m" x="250" y="86">softmax weights over the 3</text>
<text class="mono" x="250" y="116">s0 · x</text>
<text class="mono" x="250" y="146">s1 · h1</text>
<text class="mono" x="250" y="176">s2 · h2</text>
<rect class="bxo" x="250" y="196" width="210" height="46" rx="4"/>
<text x="355" y="224" text-anchor="middle">ELMo = γ Σ sj hj</text>
<path class="ln" d="M355,242 V258" marker-end="url(#rd303b)"/>
<rect class="bx" x="250" y="264" width="210" height="40" rx="4"/>
<text x="355" y="289" text-anchor="middle">task head</text>
<text class="s m" x="20" y="326">The biLM stays frozen; only s and γ are learned per task.</text>
</svg>
<figcaption>Every layer is kept. A task learns how much to weight each of the three vectors, plus one global scale γ.</figcaption>
</figure>

### How it is used

The formula in the figure is the whole transfer mechanism:

```text
ELMo_k^task = γ^task · Σ_j s_j^task · h_{k,j}^LM
```

`s_j` are softmax-normalized weights over the three layers, and `γ` is a scalar that scales the whole mix. The biLM itself is frozen; only the weights and the downstream task head are trained. This is **feature-based** transfer, not fine-tuning: ELMo is a feature extractor that can be plugged into an existing model.

### What it showed

- **SQuAD +4.7 F1** (81.1 → 85.8) and state of the art on six NLP tasks, with 6–20% relative error reduction.
- **WSD F1 69.0** with a simple 1-nearest-neighbour classifier, evidence that context disambiguates senses.
- **Layer specialization:** lower layers are better for syntax and part-of-speech, higher layers for semantics. Using all layers and learning the mix beats taking only the top layer.
- **Pretraining transfers:** a big unlabeled corpus plus a small task dataset beats a task-specific model trained from scratch.

The limitation is structural. ELMo's forward and backward LSTMs are separate directional models concatenated at each layer; each direction sees only one side. It is contextual, but not deeply bidirectional in the self-attention sense. That is the gap BERT closed.

## 3. BERT: bidirectional Transformer encoder

**BERT** (Devlin et al., 2018 preprint; NAACL 2019) replaced the LSTM with a Transformer encoder and replaced "features" with **pretrain → fine-tune**. Every token attends to every other token in every layer, so the representation is bidirectional by construction ([BERT, arXiv:1810.04805](https://arxiv.org/abs/1810.04805)).

### Input and architecture

The input is a sequence of WordPiece tokens with a 30,000-token vocabulary. Three embeddings are summed:

```text
input = token embedding + segment embedding + position embedding
        [CLS] the bank loan [SEP]
```

`[CLS]` is a special aggregate position and `[SEP]` separates segments. The encoder is a stack of Transformer blocks with multi-head self-attention and a feed-forward network. Two standard sizes:

| Model | Layers `L` | Hidden `H` | Heads `A` | Parameters |
|---|---:|---:|---:|---:|
| BERT-base | 12 | 768 | 12 | 110M |
| BERT-large | 24 | 1024 | 16 | 340M |

BERT was pretrained on BooksCorpus (800M words) and English Wikipedia (2,500M words).

### The two pretraining tasks

**Masked language modeling (MLM).** Pick 15% of tokens at random. Of those, 80% become `[MASK]`, 10% become a random token, and 10% stay unchanged. The model predicts the original token from both sides. This is the trick that makes a Transformer encoder trainable as a language model: a left-to-right objective would only let each token see the past, while MLM creates a cloze task where the answer is never visible in the input.

**Next sentence prediction (NSP).** Given two segments, predict whether B is the actual next sentence after A or a random sentence, 50/50. Later work (RoBERTa) found NSP less useful than longer training and dynamic masking, but it is part of the original BERT recipe.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="BERT masks one token and reads both sides with a Transformer encoder. Every token gets a 768-dimensional vector, then the MLM head predicts the masked token and the CLS head predicts the next-sentence label.">
<defs><marker id="rd303c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">BERT: mask a token, read both sides</text>
<rect class="bx" x="20" y="40" width="82" height="30" rx="4"/><text class="s mono" x="61" y="60" text-anchor="middle">[CLS]</text>
<rect class="bx" x="110" y="40" width="82" height="30" rx="4"/><text class="s mono" x="151" y="60" text-anchor="middle">the</text>
<rect class="bxa" x="200" y="40" width="82" height="30" rx="4"/><text class="s mono" x="241" y="60" text-anchor="middle">[MASK]</text>
<rect class="bx" x="290" y="40" width="82" height="30" rx="4"/><text class="s mono" x="331" y="60" text-anchor="middle">loan</text>
<rect class="bx" x="380" y="40" width="82" height="30" rx="4"/><text class="s mono" x="421" y="60" text-anchor="middle">[SEP]</text>
<path class="la" d="M200,78 H110" marker-end="url(#rd303c)"/>
<path class="la" d="M282,78 H380" marker-end="url(#rd303c)"/>
<text class="s ac" x="241" y="92" text-anchor="middle">left + right context</text>
<rect class="bxa" x="20" y="102" width="440" height="44" rx="5"/>
<text x="240" y="129" text-anchor="middle">Transformer encoder ×12 (self-attention over all tokens)</text>
<path class="ln" d="M240,146 V162" marker-end="url(#rd303c)"/>
<rect class="bxo" x="20" y="166" width="440" height="38" rx="5"/>
<text x="240" y="190" text-anchor="middle">one vector per token: H is T × 768</text>
<path class="ln" d="M130,204 V220" marker-end="url(#rd303c)"/>
<path class="ln" d="M350,204 V220" marker-end="url(#rd303c)"/>
<rect class="bx" x="20" y="226" width="200" height="40" rx="4"/>
<text x="120" y="244" text-anchor="middle">MLM head</text>
<text class="s m" x="120" y="259" text-anchor="middle">predict [MASK]</text>
<rect class="bx" x="240" y="226" width="220" height="40" rx="4"/>
<text x="350" y="244" text-anchor="middle">NSP head</text>
<text class="s m" x="350" y="259" text-anchor="middle">next sentence? yes / no</text>
<text class="s m" x="20" y="288">15% masked: 80% [MASK], 10% random, 10% kept</text>
</svg>
<figcaption>The masked token can attend to both sides. The encoder produces one vector per token, and two small heads turn it into the pretraining losses.</figcaption>
</figure>

### Fine-tuning and results

After pretraining, BERT adds one output layer per task and fine-tunes **all** parameters. The same encoder becomes a classifier, a span extractor for question answering, or a sequence tagger; only the head and the data change. Fine-tuning took at most one hour on one Cloud TPU in the paper's setup.

Headline numbers from the paper:

- **GLUE 80.5**, a 7.7-point absolute improvement over the previous state of the art.
- **MultiNLI 86.7** accuracy, +4.6 absolute.
- **SQuAD v1.1 F1 93.2**, +1.5; **SQuAD v2.0 F1 83.1**, +5.1.
- State of the art on **eleven** NLP tasks.

BERT is the hinge in this lineage. ELMo showed that contextual pretraining helps and that layers specialize. BERT showed that a deep bidirectional encoder plus end-to-end fine-tuning could replace task-specific architectures. It also created the next problem: `[CLS]` and mean-pooled BERT vectors are not automatically good sentence embeddings. That is Sentence-BERT's job.

For the full BERT story, see [BERT in 06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html#pretraining-paradigms-encoder-decoder-encoder-decoder) and the long read [BERT & GPT: The Two Paradigms](../notes/bert-gpt-the-two-paradigms.html).

## 4. Sentence-BERT: one vector per sentence

BERT as a **cross-encoder** takes a pair `(sentence A, sentence B)` and outputs a score. It is accurate, but it cannot precompute: to compare 10,000 sentences pairwise you need about 50 million forward passes. The SBERT paper measured that as roughly 65 hours on their hardware.

**Sentence-BERT** (Reimers & Gurevych, EMNLP 2019) turns BERT into a **bi-encoder**. Two copies of the same BERT (shared weights) encode each sentence independently, a pooling layer turns the token states into one vector, and cosine similarity compares the two vectors. Now 10,000 sentences need 10,000 passes, and the comparison is a dot product. The paper reports the nearest-pair search dropping from about 65 hours to about 5 seconds ([SBERT, arXiv:1908.10084](https://arxiv.org/abs/1908.10084)).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Sentence-BERT runs two sentences through the same BERT encoder, pools each to one vector, and compares them with cosine. This is a bi-encoder, not a pairwise cross-encoder.">
<defs><marker id="rd303d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Sentence-BERT: encode once, compare with cosine</text>
<rect class="bx" x="20" y="40" width="170" height="32" rx="4"/><text x="105" y="61" text-anchor="middle">sentence A</text>
<rect class="bx" x="290" y="40" width="170" height="32" rx="4"/><text x="375" y="61" text-anchor="middle">sentence B</text>
<path class="ln" d="M105,72 V86" marker-end="url(#rd303d)"/>
<path class="ln" d="M375,72 V86" marker-end="url(#rd303d)"/>
<rect class="bxa" x="20" y="90" width="170" height="44" rx="4"/><text x="105" y="110" text-anchor="middle">BERT</text><text class="s m" x="105" y="126" text-anchor="middle">shared weights</text>
<rect class="bxa" x="290" y="90" width="170" height="44" rx="4"/><text x="375" y="110" text-anchor="middle">BERT</text><text class="s m" x="375" y="126" text-anchor="middle">shared weights</text>
<text class="s m" x="240" y="112" text-anchor="middle">same</text>
<path class="ln" d="M105,134 V154" marker-end="url(#rd303d)"/>
<path class="ln" d="M375,134 V154" marker-end="url(#rd303d)"/>
<rect class="bxo" x="20" y="160" width="170" height="40" rx="4"/><text class="s" x="105" y="185" text-anchor="middle">pool: CLS / mean / max</text>
<rect class="bxo" x="290" y="160" width="170" height="40" rx="4"/><text class="s" x="375" y="185" text-anchor="middle">pool: CLS / mean / max</text>
<path class="ln" d="M105,200 V218" marker-end="url(#rd303d)"/>
<path class="ln" d="M375,200 V218" marker-end="url(#rd303d)"/>
<rect class="bx" x="20" y="222" width="170" height="34" rx="4"/><text class="s mono" x="105" y="243" text-anchor="middle">u (384 dims)</text>
<rect class="bx" x="290" y="222" width="170" height="34" rx="4"/><text class="s mono" x="375" y="243" text-anchor="middle">v (384 dims)</text>
<path class="ln" d="M190,239 H208 V268" marker-end="url(#rd303d)"/>
<path class="ln" d="M290,239 H272 V268" marker-end="url(#rd303d)"/>
<rect class="bxa" x="180" y="272" width="120" height="34" rx="4"/><text class="mono" x="240" y="294" text-anchor="middle">cos(u, v)</text>
<text class="s m" x="20" y="324">10k sentences: 50M BERT passes (~65 h) → 10k passes (~5 s).</text>
</svg>
<figcaption>Both sentences go through the same encoder. Pool once, then cosine is cheap enough to index and search.</figcaption>
</figure>

### Training objectives

SBERT fine-tunes the BERT weights in a siamese or triplet setup. The three objectives in the paper:

- **Classification:** `softmax(W_t · (u, v, |u − v|))` over labels. Used for NLI-style sentence pairs.
- **Regression:** mean-squared error between `cos(u, v)` and a similarity label. Used for STS.
- **Triplet:** `max(0, ε − cos(anchor, positive) + cos(anchor, negative))`, margin `ε = 1`.

The default pooling is **mean**, though `[CLS]` and max are also tested. The models are trained on SNLI (570k pairs) and MultiNLI (430k pairs), then evaluated on STS and transfer tasks.

### Why it mattered

- Naive BERT sentence embeddings are poor: the paper reports average BERT mean pooling at **54.81** STS Spearman and `[CLS]` at **29.19**, both below GloVe's **61.32**. SBERT-NLI reaches **74.89** (base) and **76.55** (large). Fine-tuning for similarity is doing most of the work.
- The **cross-encoder vs bi-encoder** distinction becomes explicit. Cross-encoders are better when you can afford pairwise reranking. Bi-encoders are the only option for large-scale search, clustering and deduplication because you can precompute.
- **SimCSE** (Gao et al., EMNLP 2021) continued the contrastive thread: dropout alone supplies positive pairs in the unsupervised version, and NLI entailment/contradiction pairs supply positives and hard negatives in the supervised version. BERT-base reaches **76.3** (unsupervised) and **81.6** (supervised) STS Spearman. The contrastive objective also makes the anisotropic BERT space more uniform ([SimCSE, arXiv:2104.08821](https://arxiv.org/abs/2104.08821)).

For the retrieval side, see [Search & Retrieval: Lexical → Dense → Hybrid](../parts/11-retrieval-search-generative-models.html#search-retrieval-lexical-dense-hybrid).

## 5. LLM-backbone embedders (2025–26)

The next shift is architectural: instead of a BERT encoder with a pooling head, use a **decoder-style LLM** as the backbone and train it contrastively into an embedding model. Qwen3-Embedding and Gemini Embedding are two 2025 examples. The idea is simple: LLMs already carry strong multilingual, code and world knowledge; contrastive tuning teaches them to put that knowledge into one vector.

### Qwen3-Embedding

Qwen3-Embedding is built on the Qwen3 decoder LLMs, in 0.6B, 4B and 8B sizes, with 32K context. The 8B model has 36 layers and up to 4096 embedding dimensions; the smaller models use 1024 and 2560. It uses causal attention and takes the hidden state of the final `[EOS]` token as the embedding. Queries carry an instruction:

```text
{Instruction} {Query}<|endoftext|>
documents: unchanged
```

Training is contrastive InfoNCE with hard negatives and in-batch negatives, using cosine similarity. The pipeline is multi-stage: 150M synthetic weak-supervision pairs, supervised fine-tuning on 7M labeled plus 12M synthetic pairs, then model merging by SLERP. It supports **Matryoshka representation learning (MRL)**: the same model can output 32–4096 dimensions by truncating and renormalizing, trading storage for accuracy. It is Apache 2.0.

Reported MTEB Multilingual mean(task) scores are **64.33** (0.6B), **69.45** (4B) and **70.58** (8B), with the 8B model also reporting 75.22 on MTEB English v2 and 80.68 on MTEB Code ([Qwen3-Embedding, arXiv:2506.05176](https://arxiv.org/abs/2506.05176); [model card](https://huggingface.co/Qwen/Qwen3-Embedding-8B)).

### Gemini Embedding

Gemini Embedding starts from Gemini and turns it into an embedding model. The paper describes bidirectional attention over the input, mean pooling of the token states, and a projection to a 3072-dimensional output; MRL supports shorter outputs at 1536 and 768. Training uses a contrastive NCE objective with in-batch negatives and mined hard negatives, plus checkpoint averaging ("model soup"). Gemini itself is used to synthesize training data, filter it, and mine hard negatives.

At release, the paper reports **68.32** on MTEB Multilingual mean(task), versus 63.23 for the next-best model in its table (e5-large-instruct) and 62.51 for gte-Qwen2-7B. It also reports **73.30** on MTEB English v2 and **74.66** on MTEB Code ([Gemini Embedding, arXiv:2503.07891](https://arxiv.org/abs/2503.07891)).

The API has moved since the paper. As of December 2026, the Gemini API docs list `gemini-embedding-2` as the latest model: multimodal input (text, image, video, audio, PDF), 8192-token input, 3072 default dimensions, MRL to 768 or 1536, and automatic renormalization when dimensions are truncated. `gemini-embedding-001` remains available for text. Task instructions are now prompt prefixes such as `task: search result | query: ...` and `title: ... | text: ...`; the old `task_type` field applies to `gemini-embedding-001` ([Gemini API embeddings docs](https://ai.google.dev/gemini-api/docs/embeddings)).

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="A query with an instruction and a document go through the same LLM backbone, are pooled to vectors, and are trained with InfoNCE. MRL lets one model truncate its output dimensions.">
<defs><marker id="rd303e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">LLM backbone → one embedding</text>
<rect class="bxa" x="20" y="38" width="180" height="50" rx="4"/>
<text x="110" y="60" text-anchor="middle">query + instruction</text>
<text class="s m" x="110" y="78" text-anchor="middle">task: search result</text>
<rect class="bx" x="280" y="38" width="180" height="50" rx="4"/>
<text x="370" y="60" text-anchor="middle">document</text>
<text class="s m" x="370" y="78" text-anchor="middle">no query instruction</text>
<path class="ln" d="M110,88 V102" marker-end="url(#rd303e)"/>
<path class="ln" d="M370,88 V102" marker-end="url(#rd303e)"/>
<rect class="bxa" x="20" y="106" width="180" height="50" rx="4"/>
<text x="110" y="128" text-anchor="middle">LLM backbone</text>
<text class="s m" x="110" y="146" text-anchor="middle">Qwen3 / Gemini</text>
<rect class="bxa" x="280" y="106" width="180" height="50" rx="4"/>
<text x="370" y="128" text-anchor="middle">same backbone</text>
<text class="s m" x="370" y="146" text-anchor="middle">shared weights</text>
<path class="ln" d="M110,156 V178" marker-end="url(#rd303e)"/>
<path class="ln" d="M370,156 V178" marker-end="url(#rd303e)"/>
<rect class="bxo" x="20" y="182" width="180" height="38" rx="4"/><text class="s" x="110" y="206" text-anchor="middle">pool: last / mean</text>
<rect class="bxo" x="280" y="182" width="180" height="38" rx="4"/><text class="s" x="370" y="206" text-anchor="middle">pool: last / mean</text>
<path class="ln" d="M110,220 V242" marker-end="url(#rd303e)"/>
<path class="ln" d="M370,220 V242" marker-end="url(#rd303e)"/>
<rect class="bx" x="20" y="246" width="180" height="34" rx="4"/><text class="s mono" x="110" y="267" text-anchor="middle">q (up to 4096)</text>
<rect class="bx" x="280" y="246" width="180" height="34" rx="4"/><text class="s mono" x="370" y="267" text-anchor="middle">d (up to 4096)</text>
<path class="ln" d="M110,280 V300" marker-end="url(#rd303e)"/>
<path class="ln" d="M370,280 V300" marker-end="url(#rd303e)"/>
<rect class="bxa" x="20" y="304" width="440" height="38" rx="4"/>
<text x="240" y="328" text-anchor="middle">InfoNCE: pull q to d+, push from negatives</text>
<text class="s m" x="20" y="356">MRL: truncate 4096 → 32 dims, then renormalize.</text>
</svg>
<figcaption>Modern embedders are LLM backbones plus a pooling rule and a contrastive objective. MRL makes one model serve several storage budgets.</figcaption>
</figure>

### MTEB: why the numbers move

The **Massive Text Embedding Benchmark** (MTEB) is the reason these models are compared on more than STS. MTEB v1 spans **8 task types** (STS, retrieval, classification, clustering, reranking, pair classification, NLI, bitext mining), **58 datasets** and **112 languages**. Its original finding still applies: no single embedding method dominates every task ([MTEB, arXiv:2210.07316](https://arxiv.org/abs/2210.07316)).

MMTEB expands the benchmark to **500+ tasks across 250+ languages**, including instruction following, long-document retrieval and code retrieval ([MMTEB, arXiv:2502.13595](https://arxiv.org/abs/2502.13595)). A model that wins the multilingual average may lose a specific retrieval or classification slice. Treat leaderboard numbers as a map, not a verdict.

## 6. The through-line

| Question | Static (word2vec/GloVe) | ELMo | BERT | Sentence-BERT | LLM embedder |
|---|---|---|---|---|---|
| Context? | none | biLSTM, both directions concatenated | self-attention, both sides | self-attention | decoder or bidirectional backbone |
| Output | one vector per word type | 3 layer vectors per token | one vector per token | one pooled vector per sentence | one pooled vector per query/doc |
| Transfer | train task-specific | frozen features + task weights | fine-tune all params | siamese fine-tune | contrastive pretrain, instruction-aware |
| Compare cost | `O(1)` lookup | `O(T)` encode | `O(T)` encode | `O(T)` encode, `O(1)` cosine | `O(T)` encode, ANN search |
| Main weakness | polysemy | directional, shallow | `[CLS]` is not a sentence vector | needs pair supervision | benchmark and domain drift |

Three axes matter more than the model name:

1. **Token vs sentence.** A contextual token vector is not a sentence embedding. Pooling and the training objective decide whether the pooled vector is useful.
2. **Cross-encoder vs bi-encoder.** A cross-encoder scores a pair jointly and is strong for reranking; a bi-encoder encodes each side separately and is the only one that scales to precomputed search.
3. **What the objective rewards.** MLM learns language; NLI/STS learns similarity; InfoNCE learns retrieval. The same backbone can produce very different spaces.

Practical checklist:

- **Normalize** vectors before cosine or dot-product search. Many models are trained with cosine; unnormalized dot products change the ranking.
- **Match the instruction.** Query instructions and document prefixes are part of the model, not decoration. Using the wrong one can cost more than switching model size.
- **Choose dimensions deliberately.** MRL lets you cut storage 8–16×, but re-measure recall on your own data before doing it.
- **Evaluate in-domain.** MTEB is broad; your documents, query style and language still need a small labelled set.
- **Watch the context limit.** A 32K-token embedder can ingest a long document, but pooling a long document into one vector still loses detail. Chunking and reranking are often better than one giant embedding.

## Check yourself

1. Why does a static embedding fail on `bank`, and what does a contextual model change?
2. ELMo and BERT both pretrain on unlabeled text. What is the key difference in how the pretrained model is used downstream?
3. Why is a bi-encoder like SBERT necessary for search, even if a cross-encoder is more accurate?
4. What does MRL let you trade off, and what must you do after truncating?

<details><summary>Answers</summary>

1. A static table gives every occurrence of `bank` the same vector, so the river sense and the finance sense share it. A contextual model computes `h_t` from the whole sequence, so each occurrence can get a different vector.
2. ELMo is frozen and used as a feature extractor with task-specific layer weights; BERT is fine-tuned end-to-end for each downstream task.
3. A cross-encoder must run the model for every query–document pair. A bi-encoder encodes each side once, so you can precompute document vectors, index them, and compare with a dot product.
4. MRL trades embedding dimensions (storage and speed) for accuracy. After truncating you must renormalize the shorter vector before cosine similarity.

</details>

## Sources

- Arora et al., *Linear Algebraic Structure of Word Senses, with Applications to Polysemy*, TACL 2018. https://arxiv.org/abs/1601.03764
- McCann et al., *Learned in Translation: Contextualized Word Vectors* (CoVe), 2017. https://arxiv.org/abs/1708.00107
- Peters et al., *Deep contextualized word representations* (ELMo), NAACL 2018. https://arxiv.org/abs/1802.05365
- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, 2018/NAACL 2019. https://arxiv.org/abs/1810.04805
- Reimers and Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, EMNLP 2019. https://arxiv.org/abs/1908.10084
- Gao et al., *SimCSE: Simple Contrastive Learning of Sentence Embeddings*, EMNLP 2021. https://arxiv.org/abs/2104.08821
- Muennighoff et al., *MTEB: Massive Text Embedding Benchmark*, EACL 2023. https://arxiv.org/abs/2210.07316
- Enevoldsen et al., *MMTEB: Massive Multilingual Text Embedding Benchmark*, 2025. https://arxiv.org/abs/2502.13595
- Zhang et al., *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models*, 2025. https://arxiv.org/abs/2506.05176
- Qwen, *Qwen3-Embedding-8B model card*. https://huggingface.co/Qwen/Qwen3-Embedding-8B
- Lee et al., *Gemini Embedding: Generalizable Embeddings from Gemini*, 2025. https://arxiv.org/abs/2503.07891
- Google, *Gemini API: Embeddings*. https://ai.google.dev/gemini-api/docs/embeddings
- Reimers, *Sentence Transformers documentation*. https://www.sbert.net/
