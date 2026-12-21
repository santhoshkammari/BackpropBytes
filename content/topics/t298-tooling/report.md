# Tooling

Tooling is the layer between an idea and a working text pipeline: the libraries, models, tokenizers, servers and annotation tools you actually call. In 2026 the Python NLP stack has three overlapping generations:

1. the classical toolkits: NLTK (2001) and spaCy (first release 2015),
2. the transformer ecosystem: Hugging Face Transformers, sentence-transformers, Stanza,
3. the LLM serving and retrieval layer: vLLM, FAISS, Milvus.

This note maps the stack, then looks closely at spaCy, then NLTK, then compares them on purpose and current usefulness.

## The modern NLP stack

A text pipeline is a chain of jobs. Each job has a default tool in 2026:

| Layer | Job | Tools in 2026 |
|---|---|---|
| Annotation | label examples, review predictions | Prodigy, Label Studio |
| Tokenization | text → tokens or token ids | HF Tokenizers, spaCy tokenizer, NLTK tokenizers |
| Linguistic analysis | POS, parse, NER, lemma, sentences | spaCy, Stanza, NLTK, CoreNLP |
| Modeling and training | architectures, weights, fine-tuning | Hugging Face Transformers, PyTorch |
| Embedding and retrieval | text → vectors → nearest neighbours | sentence-transformers, FAISS, Milvus |
| Serving | model → HTTP API | vLLM, FastAPI, ONNX Runtime |
| Evaluation | scores you can trust | seqeval, sacreBLEU, MTEB |

A few facts about the pieces:

- **Transformers** is "the model-definition framework for machine learning models in text, computer vision, audio, video, and multimodal tasks". It defines each model once in PyTorch, and inference engines such as vLLM, SGLang and llama.cpp build on that definition instead of writing their own ([HF Transformers docs](https://huggingface.co/docs/transformers/index)).
- **Tokenizers** is the fast tokenizer library behind Transformers: "built in Rust with official packages for Python, Rust, JavaScript, and WebAssembly, ready to load any `tokenizer.json` from the Hugging Face Hub" ([HF Tokenizers docs](https://huggingface.co/docs/tokenizers/index)).
- **vLLM** is "a fast and easy-to-use library for LLM inference and serving". It manages attention key/value memory with PagedAttention, does continuous batching of incoming requests, and ships an OpenAI-compatible API server ([vLLM docs](https://docs.vllm.ai/en/latest/)).
- **sentence-transformers** is the embedding layer: bi-encoders for retrieval, cross-encoders for reranking, plus sparse and multi-vector encoders. Its documented applications are semantic search, clustering, paraphrase mining and retrieve-and-rerank ([SBERT docs](https://www.sbert.net/)).
- **FAISS** is "a library for efficient similarity search and clustering of dense vectors", written in C++ with Python wrappers; some indexes run on GPU ([FAISS README](https://github.com/facebookresearch/faiss)).
- **Milvus** is a vector database: it stores embeddings plus structured metadata and acts as the retrieval layer for RAG, semantic search and agent memory ([Milvus overview](https://milvus.io/docs/overview.md)).
- **Prodigy** is the annotation tool from the makers of spaCy; **Label Studio** is the open-source alternative with a community edition and an enterprise edition ([prodi.gy](https://prodi.gy/), [Label Studio docs](https://labelstud.io/guide/)).

<figure class="dg">
<svg viewBox="0 0 480 390" role="img" aria-label="The modern NLP stack in seven layers: raw text, annotation, tokenization, analysis, modeling, retrieval, and serving.">
<defs><marker id="p298a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="440" height="42" rx="6"/>
<text class="h" x="36" y="37">Raw text</text>
<text class="s m" x="36" y="53">documents · chat · web · PDF</text>
<path class="ln" d="M240,62 V70" marker-end="url(#p298a)"/>
<rect class="bx" x="20" y="72" width="440" height="42" rx="6"/>
<text class="h" x="36" y="89">Annotate</text>
<text class="s m" x="36" y="105">Prodigy · Label Studio</text>
<path class="ln" d="M240,114 V122" marker-end="url(#p298a)"/>
<rect class="bxa" x="20" y="124" width="440" height="42" rx="6"/>
<text class="h" x="36" y="141">Tokenize</text>
<text class="s m" x="36" y="157">spaCy · NLTK · HF Tokenizers</text>
<path class="ln" d="M240,166 V174" marker-end="url(#p298a)"/>
<rect class="bx" x="20" y="176" width="440" height="42" rx="6"/>
<text class="h" x="36" y="193">Analyze</text>
<text class="s m" x="36" y="209">spaCy · NLTK · Stanza</text>
<path class="ln" d="M240,218 V226" marker-end="url(#p298a)"/>
<rect class="bx" x="20" y="228" width="440" height="42" rx="6"/>
<text class="h" x="36" y="245">Model and embed</text>
<text class="s m" x="36" y="261">Transformers · sentence-transformers</text>
<path class="ln" d="M240,270 V278" marker-end="url(#p298a)"/>
<rect class="bx" x="20" y="280" width="440" height="42" rx="6"/>
<text class="h" x="36" y="297">Retrieve</text>
<text class="s m" x="36" y="313">FAISS · Milvus</text>
<path class="ln" d="M240,322 V330" marker-end="url(#p298a)"/>
<rect class="bxo" x="20" y="332" width="440" height="42" rx="6"/>
<text class="h" x="36" y="349">Serve</text>
<text class="s m" x="36" y="365">vLLM · FastAPI</text>
</svg>
<figcaption>Each layer hands a cleaner, richer object to the next: text becomes annotations, annotations become vectors, vectors become answers.</figcaption>
</figure>

Where do spaCy and NLTK sit? spaCy spans tokenization, analysis, training, rules and deployment. NLTK spans tokenization, classical analysis and a large data library, with teaching as its centre. Neither is the whole stack.

## spaCy: the production pipeline

### What it is

spaCy is "a free, open-source library for advanced Natural Language Processing (NLP) in Python", designed specifically for production use ([spaCy Facts & Figures](https://spacy.io/usage/facts-figures)). It is MIT-licensed ([GitHub](https://github.com/explosion/spaCy)), supports 75+ languages, and ships 84 trained pipelines for 25 languages (Facts & Figures, December 2026).

### Design philosophy

spaCy's own 101 page is blunt about what it is not:

> spaCy is not research software. It's built on the latest research, but it's designed to get things done. This leads to fairly different design decisions than NLTK or CoreNLP, which were created as platforms for teaching and research. The main difference is that spaCy is integrated and opinionated. spaCy tries to avoid asking the user to choose between multiple algorithms that deliver equivalent functionality. Keeping the menu small lets spaCy deliver generally better performance and developer experience.

([spaCy 101](https://spacy.io/usage/spacy-101))

That is a deliberate trade: fewer choices, one canonical `Doc` representation, one API for tokenization, tagging, parsing, NER, lemmatization and text classification.

### Core data structures

spaCy has three central objects: `Language` (usually stored as `nlp`), `Vocab` and `Doc` ([spaCy 101](https://spacy.io/usage/spacy-101)).

- **`Doc`** owns the sequence of tokens and all their annotations.
- **`Token` and `Span`** are views into a `Doc`; they do not own data.
- **`Vocab`** is shared across documents and stores strings, vectors and lexical attributes once.
- **`StringStore`** maps strings to 64-bit hashes and back. For example, "coffee" hashes to `3197928453018144401`. Internally spaCy "speaks in hash values", which saves memory.

Tokenization is non-destructive: the `Doc` keeps whitespace and character offsets, so you can always reconstruct the original text.

### The pipeline

When you call `nlp("text")`, spaCy first tokenizes the string into a `Doc`, then calls each pipeline component on that `Doc` in order ([Processing Pipelines](https://spacy.io/usage/processing-pipelines)).

The tokenizer is special: it is the only component that takes a string and returns a `Doc`, it is not part of the regular pipeline, and it does not appear in `nlp.pipe_names`.

| Component | Sets |
|---|---|
| `tagger` | `Token.tag` (fine-grained POS) |
| `parser` | `Token.head`, `Token.dep`, `Doc.sents`, `Doc.noun_chunks` |
| `ner` | `Doc.ents`, `Token.ent_iob`, `Token.ent_type` |
| `lemmatizer` | `Token.lemma` |
| `textcat` | `Doc.cats` |
| custom | `Doc._.xxx`, `Token._.xxx`, `Span._.xxx` |

The `en_core_web_sm` model (3.8.0) declares the pipeline `tok2vec → tagger → parser → attribute_ruler → lemmatizer → ner`; it also contains a `senter`, disabled by default because the parser already sets sentence boundaries ([spaCy model metadata](https://github.com/explosion/spacy-models), [Processing Pipelines](https://spacy.io/usage/processing-pipelines)). Its metadata lists OntoNotes 5, a ClearNLP dependency conversion and WordNet 3.0 as sources, and the model itself as MIT-licensed.

The tokenizer is rule-based. It first splits on whitespace, then, left to right, checks tokenizer exceptions ("don't" → "do" + "n't"; "U.K." stays one token), then splits off prefixes (`$`, `(`, quotes), suffixes (`!`, `)`, `km`) and infixes (`-`, `/`, `…`) ([spaCy 101](https://spacy.io/usage/spacy-101)).

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="spaCy pipeline: raw text goes through the tokenizer to a Doc, then tagger, parser, NER and lemmatizer annotate it. A table shows Apple as PROPN, nsubj, ORG; bought as VERB, ROOT; U.K. as PROPN, compound, GPE; startup as NOUN, obj; dollar as SYM, quantmod, MONEY; billion as NUM, pobj, MONEY.">
<defs><marker id="p298b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="16" width="440" height="34" rx="4"/>
<text class="mono s" x="240" y="38" text-anchor="middle">Apple bought U.K. startup for $1 billion.</text>
<path class="la" d="M240,50 V64" marker-end="url(#p298b)"/>
<rect class="bxa" x="155" y="66" width="170" height="32" rx="5"/>
<text x="240" y="87" text-anchor="middle">tokenizer</text>
<text class="s m" x="335" y="87">string → Doc</text>
<path class="la" d="M240,98 V112" marker-end="url(#p298b)"/>
<rect class="bx" x="20" y="114" width="440" height="30" rx="4"/>
<text class="s" x="240" y="134" text-anchor="middle">Doc: tokens, whitespace, offsets</text>
<path class="la" d="M240,144 V158" marker-end="url(#p298b)"/>
<rect class="bx" x="20" y="160" width="95" height="32" rx="4"/>
<text class="s" x="67" y="181" text-anchor="middle">tagger</text>
<path class="ln" d="M115,176 H133" marker-end="url(#p298b)"/>
<rect class="bx" x="135" y="160" width="95" height="32" rx="4"/>
<text class="s" x="182" y="181" text-anchor="middle">parser</text>
<path class="ln" d="M230,176 H248" marker-end="url(#p298b)"/>
<rect class="bx" x="250" y="160" width="95" height="32" rx="4"/>
<text class="s" x="297" y="181" text-anchor="middle">ner</text>
<path class="ln" d="M345,176 H363" marker-end="url(#p298b)"/>
<rect class="bx" x="365" y="160" width="95" height="32" rx="4"/>
<text class="s" x="412" y="181" text-anchor="middle">lemmatizer</text>
<text class="s m" x="20" y="220">token</text>
<text class="s m" x="110" y="220">POS</text>
<text class="s m" x="180" y="220">DEP</text>
<text class="s m" x="250" y="220">ENT</text>
<text class="s m" x="340" y="220">lemma</text>
<path class="gr" d="M20,228 H460"/>
<text class="mono s" x="20" y="248">Apple</text>
<text class="mono s" x="110" y="248">PROPN</text>
<text class="mono s" x="180" y="248">nsubj</text>
<text class="mono s" x="250" y="248">ORG</text>
<text class="mono s" x="340" y="248">apple</text>
<text class="mono s" x="20" y="272">bought</text>
<text class="mono s" x="110" y="272">VERB</text>
<text class="mono s" x="180" y="272">ROOT</text>
<text class="mono s" x="250" y="272">–</text>
<text class="mono s" x="340" y="272">buy</text>
<text class="mono s" x="20" y="296">U.K.</text>
<text class="mono s" x="110" y="296">PROPN</text>
<text class="mono s" x="180" y="296">compound</text>
<text class="mono s" x="250" y="296">GPE</text>
<text class="mono s" x="340" y="296">u.k.</text>
<text class="mono s" x="20" y="320">startup</text>
<text class="mono s" x="110" y="320">NOUN</text>
<text class="mono s" x="180" y="320">obj</text>
<text class="mono s" x="250" y="320">–</text>
<text class="mono s" x="340" y="320">startup</text>
<text class="mono s" x="20" y="344">$</text>
<text class="mono s" x="110" y="344">SYM</text>
<text class="mono s" x="180" y="344">quantmod</text>
<text class="mono s" x="250" y="344">MONEY</text>
<text class="mono s" x="340" y="344">$</text>
<text class="mono s" x="20" y="368">billion</text>
<text class="mono s" x="110" y="368">NUM</text>
<text class="mono s" x="180" y="368">pobj</text>
<text class="mono s" x="250" y="368">MONEY</text>
<text class="mono s" x="340" y="368">billion</text>
</svg>
<figcaption>One sentence, one Doc: the tokenizer builds it, then each component adds POS, dependency, entity and lemma annotations in place.</figcaption>
</figure>

### Models

spaCy's English pipelines come in four sizes ([spaCy 101](https://spacy.io/usage/spacy-101), [Models](https://spacy.io/models/en)):

- `en_core_web_sm`: small, fast, no static word vectors, only context-sensitive tensors.
- `en_core_web_md` and `en_core_web_lg`: add word vectors; `lg` has 685k unique vectors.
- `en_core_web_trf`: wraps a transformer model for the best accuracy at a much higher cost.

Accuracy on OntoNotes 5.0 (development set) from spaCy's own table ([Facts & Figures](https://spacy.io/usage/facts-figures)):

| Pipeline | Parser | Tagger | NER |
|---|---|---|---|
| `en_core_web_trf` | 95.1 | 97.8 | 89.8 |
| `en_core_web_lg` | 92.0 | 97.4 | 85.5 |
| `en_core_web_lg` (v2) | 91.9 | 97.2 | 85.5 |

The same page compares NER against Stanza (88.8) and Flair (89.7) on OntoNotes, and gives CoNLL-2003 numbers of 91.6 for spaCy RoBERTa, 92.1 for Stanza and 93.1 for Flair.

### Speed

spaCy's published benchmark processes 10,000 Reddit comments and reports words per second ([Facts & Figures](https://spacy.io/usage/facts-figures)):

| Library | Pipeline | WPS CPU | WPS GPU |
|---|---|---|---|
| spaCy | `en_core_web_lg` | 10,014 | 14,954 |
| spaCy | `en_core_web_trf` | 684 | 3,768 |
| Stanza | `en_ewt` | 878 | 2,180 |
| Flair | `pos` and `ner` (fast) | 323 | 1,184 |
| UDPipe | `english-ewt-ud-2.5` | 1,101 | n/a |

The CPU-optimized pipeline is roughly 15× faster than the transformer one on CPU. NLTK is not in this table; the comparison is between neural pipelines, not toolkits.

### Production features

These are the features that make spaCy a deployment tool rather than a demo:

- **Streaming and batching**: `nlp.pipe(texts)` processes an iterable lazily, batches internally, and supports `n_process` for multiprocessing. Disabling unused components can be a large speedup.
- **Serialization**: `nlp.to_bytes()`, `to_disk()`, `from_bytes()`, `from_disk()` for shipping pipelines.
- **Config as source of truth**: `config.cfg` holds pipeline, training and hyperparameter settings; `spacy train` uses it.
- **Custom components**: `@Language.component` for stateless functions, `@Language.factory` for stateful ones with config; components are registered and can be saved and loaded.
- **Rules and matching**: `Matcher`, `PhraseMatcher`, `DependencyMatcher`, `EntityRuler` and extension attributes let you mix rules with statistics. Order matters: an `EntityRuler` before the NER component changes what the model sees.
- **LLM components**: `spacy-llm` adds an `llm` pipeline component with tasks, models and a cache, so LLM calls can sit inside the same pipeline. spaCy's own guidance is that LLM prompting is great for prototyping, while supervised learning is usually better for production once the output is well defined ([spaCy LLM guide](https://spacy.io/usage/large-language-models)).

### Timeline and community

From GitHub releases and PyPI metadata ([spaCy releases](https://github.com/explosion/spaCy/releases), [PyPI](https://pypi.org/project/spacy/)):

- Repository created 2014-07-03.
- First PyPI release 0.31 on 2015-01-25.
- v1.0.0: 2016-10-19.
- v2.0.0: 2017-11-07 (neural networks, new models, custom pipelines).
- v3.0.0: 2021-02-01 (transformer pipelines, new config and training system).
- v3.7.0: 2023-10-02.
- 3.8.21: 2026-12-09 (current at the time of writing).

Snapshot, December 2026: 34.2k GitHub stars, 4.8k forks, about 26.0M PyPI downloads in the last 30 days, and 3,789 Stack Overflow questions tagged `spacy` ([GitHub API](https://github.com/explosion/spaCy), [pypistats](https://pypistats.org/packages/spacy), [Stack Exchange API](https://api.stackexchange.com/2.3/tags/spacy/info?site=stackoverflow)).

## NLTK: the teaching and research toolkit

### What it is

NLTK is "a leading platform for building Python programs to work with human language data". It provides interfaces to over 50 corpora and lexical resources such as WordNet, text-processing libraries for classification, tokenization, stemming, tagging, parsing and semantic reasoning, wrappers for other NLP libraries, and a discussion forum ([nltk.org](https://www.nltk.org/)). It is aimed at "linguists, engineers, students, educators, researchers, and industry users alike", and it comes with the free book *Natural Language Processing with Python*.

### History

NLTK was created in 2001 as part of a computational linguistics course in the Department of Computer and Information Science at the University of Pennsylvania. Since then it has grown with dozens of contributors, been adopted in courses at dozens of universities, and served as the basis for many research projects ([NLTK book preface](https://www.nltk.org/book/ch00.html), [Wikipedia](https://en.wikipedia.org/wiki/Natural_Language_Toolkit)). Its first PyPI upload in the current index is 2.0b4 from 2009, so PyPI dates the modern packaging, not the project.

### Design goals and non-goals

The NLTK book states four primary goals ([preface](https://www.nltk.org/book/ch00.html)):

| Goal | Meaning |
|---|---|
| Simplicity | intuitive framework and building blocks |
| Consistency | uniform interfaces and data structures |
| Extensibility | room for alternative implementations and competing approaches |
| Modularity | components usable without understanding the rest |

It also names three deliberate non-requirements. The toolkit is not encyclopedic. It is not "highly optimized for runtime performance; such optimizations often involve more complex algorithms, or implementations in lower-level programming languages such as C or C++. This would make the software less readable and more difficult to install." And it avoids "clever programming tricks", because clear implementations beat ingenious but indecipherable ones.

That paragraph explains almost every practical difference from spaCy. NLTK optimizes for understanding and breadth; spaCy optimizes for speed and a single integrated pipeline.

### What it gives you

The book's module table is a good map of NLTK's scope ([preface](https://www.nltk.org/book/ch00.html)):

| Task | Modules | Functionality |
|---|---|---|
| Accessing corpora | `corpus` | standard interfaces to corpora and lexicons |
| String processing | `tokenize`, `stem` | tokenizers, sentence tokenizers, stemmers |
| Collocations | `collocations` | t-test, chi-squared, PMI |
| Tagging | `tag` | n-gram, backoff, Brill, HMM, TnT |
| Machine learning | `classify`, `cluster`, `tbl` | decision tree, maxent, naive Bayes, EM, k-means |
| Chunking | `chunk` | regex, n-gram, named-entity |
| Parsing | `parse`, `ccg` | chart, feature-based, unification, probabilistic, dependency |
| Semantics | `sem`, `inference` | lambda calculus, first-order logic, model checking |
| Evaluation | `metrics` | precision, recall, agreement |
| Probability | `probability` | frequency distributions, smoothing |
| Applications | `app`, `chat` | concordancer, parsers, WordNet browser, chatbots |
| Fieldwork | `toolbox` | SIL Toolbox data |

The data is a separate download. `nltk.download()` fetches corpora and models; in 2019 the book collection was about 30 compressed files and 100 MB, and the full collection was nearly ten times that and still growing ([NLTK book chapter 1](https://www.nltk.org/book/ch01.html)). In December 2026 the `nltk_data` index lists 122 packages, from corpora such as Brown and WordNet to taggers, tokenizers and grammars ([nltk_data index](https://www.nltk.org/nltk_data/)).

Licensing is split: NLTK code is Apache 2.0, documentation is CC BY-NC-ND 3.0, and each corpus keeps its own terms. All are redistributable and available for non-commercial use ([NLTK GitHub](https://github.com/nltk/nltk)).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="NLTK versus spaCy. NLTK: 2001, Apache 2.0, teaching and research, many algorithms, 50+ corpora, modular calls, not speed-optimized. spaCy: 2015, MIT, production pipelines, one opinionated way, trained models, Doc in and Doc out, 10,014 words per second on CPU.">
<rect class="bx" x="20" y="16" width="210" height="36" rx="5"/>
<text class="h" x="125" y="40" text-anchor="middle">NLTK</text>
<rect class="bxo" x="250" y="16" width="210" height="36" rx="5"/>
<text class="h" x="355" y="40" text-anchor="middle">spaCy</text>
<rect class="bx" x="20" y="60" width="210" height="226" rx="5"/>
<rect class="bx" x="250" y="60" width="210" height="226" rx="5"/>
<text class="s" x="36" y="88">2001 · UPenn</text>
<text class="s" x="36" y="116">Apache 2.0</text>
<text class="s" x="36" y="144">teaching and research</text>
<text class="s" x="36" y="172">many algorithms</text>
<text class="s" x="36" y="200">50+ corpora</text>
<text class="s" x="36" y="228">modular calls</text>
<text class="s" x="36" y="256">not speed-optimized</text>
<text class="s" x="266" y="88">2015 · first release</text>
<text class="s" x="266" y="116">MIT</text>
<text class="s" x="266" y="144">production pipelines</text>
<text class="s" x="266" y="172">one opinionated way</text>
<text class="s" x="266" y="200">trained models</text>
<text class="s" x="266" y="228">Doc in, Doc out</text>
<text class="s" x="266" y="256">10,014 words/s CPU</text>
<text class="s m" x="20" y="310">Same job on the surface, different design goals underneath.</text>
</svg>
<figcaption>Both process text, but NLTK optimizes for learning and breadth while spaCy optimizes for speed and a single integrated pipeline.</figcaption>
</figure>

### Current state

NLTK 3.10.4 was released on 2026-10-21, requires Python 3.10 or newer, and is Apache 2.0 ([PyPI](https://pypi.org/project/nltk/)). In December 2026 the GitHub repository has 14.8k stars, about 46.4M PyPI downloads in the last 30 days, and 7,074 Stack Overflow questions tagged `nltk` ([GitHub API](https://github.com/nltk/nltk), [pypistats](https://pypistats.org/packages/nltk), [Stack Exchange API](https://api.stackexchange.com/2.3/tags/nltk/info?site=stackoverflow)).

## spaCy vs NLTK: purpose and current usefulness

### The short answer

They are not competing for the same job.

- **NLTK is a teaching and research toolkit.** It gives you many algorithms, many corpora and readable implementations. It is the better place to learn how a tagger or a chart parser works, or to get WordNet, a treebank or a classic corpus in one line.
- **spaCy is a production library.** It gives you one fast pipeline, pretrained models, a stable `Doc` API, rules, training, packaging and multiprocessing. It is the better place to turn a lot of text into structured annotations and ship it.

The two official descriptions agree. NLTK's book frames the project around teaching, research and a "practical introduction to NLP". spaCy's docs say it is "not research software" and contrast itself with NLTK and CoreNLP as "platforms for teaching and research". Wikipedia puts it the same way: NLTK is "widely used for teaching and research", while spaCy "focuses on providing software for production usage" ([NLTK Wikipedia](https://en.wikipedia.org/wiki/Natural_Language_Toolkit), [spaCy Wikipedia](https://en.wikipedia.org/wiki/SpaCy)).

### Side by side

| Dimension | NLTK | spaCy |
|---|---|---|
| Origin | 2001, University of Pennsylvania | 2014 repo, first release 2015, Explosion |
| License | Apache 2.0 (corpora vary) | MIT |
| Goal | teaching, research, breadth | production, speed, one integrated API |
| Core API | many modules and functions (`word_tokenize`, `pos_tag`, `ne_chunk`) | one `nlp` pipeline returning an annotated `Doc` |
| Algorithms | several per task (HMM, Brill, TnT, chart parsing, grammars) | one opinionated implementation per task |
| Data | 50+ corpora and lexicons via `nltk.download()` | pip-installable trained pipelines and word vectors |
| Speed | explicitly not optimized for runtime | optimized; 10,014 words/s CPU for `en_core_web_lg` |
| Accuracy | classical models (e.g. maxent tagger/chunker) | neural and transformer models (NER 85.5 to 89.8 on OntoNotes) |
| Extension | modular, add new algorithms | custom components, factories, matchers |
| Best at | learning, corpora, algorithm reference | shipping extraction and preprocessing |

### When to use which

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Choosing a tool by job: teaching or exploring corpora goes to NLTK; fast extraction on CPU goes to spaCy; best accuracy for one task goes to Transformers; generating or summarizing text goes to an LLM served by vLLM.">
<defs><marker id="p298d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Pick by the job, not by hype</text>
<rect class="bx" x="20" y="48" width="240" height="44" rx="5"/>
<text class="s" x="36" y="74">Teach or explore corpora</text>
<path class="la" d="M260,70 H292" marker-end="url(#p298d)"/>
<rect class="bxa" x="296" y="48" width="164" height="44" rx="5"/>
<text class="h" x="378" y="75" text-anchor="middle">NLTK</text>
<rect class="bx" x="20" y="118" width="240" height="44" rx="5"/>
<text class="s" x="36" y="144">Fast extraction on CPU</text>
<path class="la" d="M260,140 H292" marker-end="url(#p298d)"/>
<rect class="bxo" x="296" y="118" width="164" height="44" rx="5"/>
<text class="h" x="378" y="145" text-anchor="middle">spaCy</text>
<rect class="bx" x="20" y="188" width="240" height="44" rx="5"/>
<text class="s" x="36" y="214">Best accuracy, one task</text>
<path class="la" d="M260,210 H292" marker-end="url(#p298d)"/>
<rect class="bxa" x="296" y="188" width="164" height="44" rx="5"/>
<text class="h" x="378" y="215" text-anchor="middle">Transformers</text>
<rect class="bx" x="20" y="258" width="240" height="44" rx="5"/>
<text class="s" x="36" y="284">Generate or summarize</text>
<path class="la" d="M260,280 H292" marker-end="url(#p298d)"/>
<rect class="bxa" x="296" y="258" width="164" height="44" rx="5"/>
<text class="h" x="378" y="285" text-anchor="middle">LLM + vLLM</text>
</svg>
<figcaption>Four different jobs, four different defaults. The mistake is using one tool for all of them.</figcaption>
</figure>

- **Learning NLP, a course, or an algorithm's internals** → NLTK. The book and the reference implementations are the point.
- **Exploring a corpus, WordNet, a treebank, or classic frequency statistics** → NLTK.
- **A CPU extraction service: entities, dependencies, lemmas, rules, in one pass** → spaCy.
- **The best accuracy on one supervised task** → a transformer (spaCy `trf`, a Hugging Face model, or Stanza).
- **Many languages with Universal Dependencies** → Stanza, which supports 70 human languages with PyTorch models ([Stanza docs](https://stanfordnlp.github.io/stanza/)).
- **Generation, summarization, question answering, zero-shot extraction** → an LLM served by vLLM or an API; use spaCy to chunk, route and validate its output.
- **Semantic search or RAG** → sentence-transformers for the vectors, FAISS or Milvus for the index.

### Current usefulness, honestly

Both libraries are still used, and more than their reputation suggests. PyPI downloads in the last 30 days of December 2026 ([pypistats](https://pypistats.org/)):

| Package | Downloads |
|---|---|
| transformers | 116.5M |
| nltk | 46.4M |
| spacy | 26.0M |
| sentence-transformers | 22.0M |
| vllm | 3.0M |
| stanza | 0.8M |

Downloads are not users. They include CI jobs, tutorials, Docker images and transitive dependencies, and NLTK is a dependency of many packages. But the order is informative: the transformer ecosystem is now the centre of gravity, and the classical toolkits remain large, stable parts of the ecosystem.

The honest verdict:

- **NLTK is not obsolete.** It is the standard on-ramp for teaching, the easiest door to classic corpora, and a library of readable reference algorithms. Its non-goal (speed) is exactly why it remains a good teaching tool.
- **spaCy is not the state of the art.** It is a fast, well-engineered pipeline whose transformer pipelines are competitive but not uniquely best. Its value is engineering: one API, serialization, batching, rules, training and packaging.
- **Neither is where the frontier is.** The frontier moved to transformers and LLM serving. The classical libraries are now the plumbing around the model, and that is a useful place to be.

### Practical gotchas

- **NLTK data is not in the wheel.** Call `nltk.download()`; tokenizers need resources such as `punkt_tab`, and taggers need their own models.
- **NLTK corpora have different licenses.** Code is Apache 2.0, but many corpora are non-commercial only.
- **spaCy models are versioned packages.** Match the model to the spaCy version, and remember `sm` has no static word vectors.
- **The transformer pipeline is much slower on CPU.** 684 words/s versus 10,014 for `en_core_web_lg` in spaCy's own benchmark.
- **Disable what you do not need.** `nlp.pipe(texts, disable=["tagger", "parser"])` and `n_process` are the two easiest wins.
- **Tokenization changes your scores.** spaCy, NLTK and HF tokenizers split differently; compare results only with the same tokenizer.

## Sources

All pages read in December 2026.

- spaCy 101: https://spacy.io/usage/spacy-101
- spaCy Processing Pipelines: https://spacy.io/usage/processing-pipelines
- spaCy Facts & Figures: https://spacy.io/usage/facts-figures
- spaCy Large Language Models guide: https://spacy.io/usage/large-language-models
- spaCy English models: https://spacy.io/models/en
- spaCy model metadata: https://github.com/explosion/spacy-models
- spaCy GitHub and releases: https://github.com/explosion/spaCy
- spaCy on PyPI: https://pypi.org/project/spacy/
- NLTK homepage: https://www.nltk.org/
- NLTK book (preface, chapter 1, chapter 11): https://www.nltk.org/book/
- NLTK data index: https://www.nltk.org/nltk_data/
- NLTK GitHub: https://github.com/nltk/nltk
- NLTK on PyPI: https://pypi.org/project/nltk/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/index
- Hugging Face Tokenizers: https://huggingface.co/docs/tokenizers/index
- sentence-transformers: https://www.sbert.net/
- Stanza: https://stanfordnlp.github.io/stanza/
- vLLM: https://docs.vllm.ai/en/latest/
- FAISS: https://github.com/facebookresearch/faiss
- Milvus: https://milvus.io/docs/overview.md
- Prodigy: https://prodi.gy/
- Label Studio: https://labelstud.io/guide/
- pypistats download APIs: https://pypistats.org/api/
- Stack Exchange API: https://api.stackexchange.com/docs
- Wikipedia, NLTK: https://en.wikipedia.org/wiki/Natural_Language_Toolkit
- Wikipedia, spaCy: https://en.wikipedia.org/wiki/SpaCy
