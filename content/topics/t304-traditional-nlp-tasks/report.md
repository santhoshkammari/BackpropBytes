# Traditional NLP tasks: the task map and how it is scored

*The three output shapes · semantic similarity · entailment · GLUE, SuperGLUE and SQuAD*

## Idea

NLP is not one task. It is a family of questions asked of text, and almost every question asks for one of three output shapes: a single label for the whole input, one label per token, or a new sequence of text. The shape decides the architecture, the loss and the metric. Once tasks are grouped by shape, the field's benchmarks stop looking like a random list and start looking like a scoreboard for the same few capabilities, measured in different ways.

This note covers the task map (the three shapes), two tasks that are easier to confuse than to define (semantic similarity and entailment), and the three benchmarks that shaped a decade of NLP: GLUE, SuperGLUE and SQuAD.

## The Three Shapes of NLP

### Shape 1: sequence classification (sorting)

Input: one sequence, or a pair of sequences. Output: one label (or one label vector) for the whole input.

Examples: sentiment ("positive"/"negative"), topic routing ("billing"/"shipping"/"product"), spam detection, language identification, natural language inference ("entailment"/"neutral"/"contradiction"), paraphrase detection ("same meaning: yes/no").

The transformer recipe is an encoder plus a classification head. A special token is prepended, `[CLS]` in BERT, and its final hidden state is treated as a summary of the input:

```text
h = encoder([CLS] text [SEP])          # h_cls has shape (d_model,)
logits = W h_cls + b                  # W has shape (n_labels, d_model)
loss = cross_entropy(logits, label)
```

For a pair of sentences the input is `[CLS] A [SEP] B [SEP]`. That is the whole trick behind NLI, paraphrase detection and question-pair tasks: they are all pair classification.

One subtlety: a "single label" can be a set of labels (multi-label classification), a distribution over labels, or a score (regression, as in STS-B). The shape is the same; only the head and the loss change.

### Shape 2: token classification (coloring)

Input: one sequence. Output: one label per token (and sometimes a label per span).

Examples: part-of-speech tagging, named entity recognition with BIO tags, chunking, word sense disambiguation at the token level, coreference mention tagging.

```text
H = encoder(tokens)                  # (T, d_model): one vector per token
logits_t = W H_t + b                 # (T, n_tags)
loss = mean_t cross_entropy(logits_t, tag_t)
```

The head is applied at every position. Two details matter in practice:

- **Tags are structured, not independent.** `I-PER` cannot follow `B-LOC`. A conditional random field (CRF) layer models the transition scores between tags and the Viterbi algorithm returns the best whole sequence, not the best tag per token independently.
- **The metric is usually entity-level, not token-level.** A span counts as correct only if the whole entity (start, end, type) is correct. Token accuracy hides boundary errors; entity F1 does not.

BIO is the standard encoding: `B-X` begins an entity of type X, `I-X` continues it, `O` is outside. The `B` tag is not decoration: in "Austin TX and Dallas TX" it is what keeps two locations from merging into one.

### Shape 3: sequence-to-sequence (rewriting)

Input: one sequence. Output: a different sequence, generated one token at a time.

Examples: machine translation, summarization, abstractive question answering, dialogue, text simplification, paraphrasing, and increasingly every task phrased as "read this and write the answer".

```text
H = encoder(src)                     # read the input
y_t = decoder(y_<t, H)                # write the output, autoregressively
loss = sum_t cross_entropy(y_t, y*_t) # teacher forcing during training
```

The output length is not fixed by the input length. Training uses teacher forcing and cross-entropy; inference uses greedy decoding, beam search, sampling or a modern LLM. Metrics are different too: BLEU for translation, ROUGE for summarization, exact match/F1 for short answers, and model-based metrics such as BERTScore when many valid outputs exist.

### Why the shape matters

| Shape | Input | Output | Typical head | Loss | Typical metric | Architecture |
|---|---|---|---|---|---|---|
| Sequence classification | one text or a pair | one label / score | linear on `[CLS]` or pooled vector | cross-entropy / MSE | accuracy, F1, MCC, Pearson | encoder + head |
| Token classification | one text | one label per token | linear per token (+ CRF) | per-token cross-entropy | entity F1 | encoder + token head |
| Sequence-to-sequence | one text | a new text | decoder language-model head | token cross-entropy | BLEU, ROUGE, EM/F1 | encoder–decoder or decoder-only |

The shape is a contract between the task and the model. Getting it wrong is a common production bug: a summarization problem trained as classification will cap at "which template", and a classification problem trained as generation will spend capacity learning to emit labels it already knows.

### Shape is a design choice, not a law

Real tasks add refinements on top of the three shapes:

- **Span extraction** (extractive QA) is token classification with two linked heads: one scores the start token, one scores the end token. The answer is a contiguous span, not an arbitrary tag sequence.
- **Pair classification** is sequence classification whose input happens to be two sequences. NLI, paraphrase detection and STS-B all live here.
- **Generative classification** asks a seq2seq model to emit a label as text ("positive"). It is how LLMs do classification, and it trades a fixed label vocabulary for flexibility.
- **Structured prediction** generalizes token classification to trees, graphs and spans: parsing, coreference, relation extraction.

## Semantic Similarity: Measuring Meaning Distance

### What is being measured

Semantic textual similarity (STS) assigns a score to a pair of texts: 0 for unrelated, 5 for identical meaning (the STS benchmark uses a 0–5 scale). The score is not "do they share words". It is "how much does one mean the same as the other".

The classic shop example:

```text
A: My headphones stopped working after one week.
B: The earbuds I bought died within seven days.
```

They share almost no content words, yet a human says they are near-duplicates. Lexical overlap says 0; meaning says high.

### Vectors, cosine, and what cosine ignores

The standard recipe: encode each text into a vector, then compare the vectors.

```text
cos(u, v) = (u · v) / (‖u‖ ‖v‖)
```

- `cos = 1`: same direction (same meaning, as far as the encoder knows).
- `cos = 0`: orthogonal (unrelated).
- `cos = -1`: opposite direction (opposite meaning).

Cosine ignores magnitude, which is usually what you want: a long document and a short sentence can still be "about the same thing". For L2-normalized vectors, cosine is just a dot product, and Euclidean distance is a monotone function of it:

```text
‖u - v‖² = ‖u‖² + ‖v‖² - 2 u·v = 2 - 2 cos(u, v)   when ‖u‖ = ‖v‖ = 1
```

So for normalized embeddings, nearest neighbours under cosine, dot product and Euclidean distance rank items the same way. That is why vector databases can index one and serve all three.

### From words to sentences: the lineage

1. **Lexical overlap.** Jaccard on word sets, or cosine on TF-IDF counts. Fast, interpretable, and blind to synonymy and paraphrase.
2. **Averaged word vectors.** Word2Vec or GloVe per word, then mean. Better than counts on synonyms, but word order is destroyed: "dog bites man" and "man bites dog" get the same vector.
3. **Supervised sentence encoders.** InferSent, Universal Sentence Encoder, then SBERT. Train a transformer so that the pooled vector itself is the sentence representation. SBERT (Reimers and Gurevych, 2019) uses a siamese network: both sentences pass through the same BERT weights, are pooled (mean pooling by default), and the pair is trained with a regression, contrastive or triplet objective. Similarity is then a cosine between two precomputed vectors.
4. **Cross-encoders.** Feed both texts into one transformer and classify the pair. Stronger, because attention sees both texts at once, but there is no reusable vector: every pair needs a forward pass.
5. **LLM embeddings and MTEB.** Modern embedding models are evaluated across eight task types (STS, retrieval, reranking, clustering, classification, pair classification, summarization, bitext mining), 58 datasets and 112 languages in MTEB (Muennighoff et al., 2022).

### Bi-encoder vs cross-encoder

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Input | each text alone | both texts together |
| Output | one vector per text | one score per pair |
| Precompute | yes: index vectors once | no: score every pair |
| Cost for N texts | N encodes + cheap comparisons | O(N²) forward passes |
| Accuracy on STS | good | usually better |
| Use | search, clustering, dedup, caching | reranking, high-stakes judgement |

The SBERT paper makes the speed gap concrete: finding the most similar pair among 10,000 sentences takes about 50 million inference computations (roughly 65 hours) with a BERT cross-encoder, and about 5 seconds with SBERT embeddings.

### How it is scored

STS-B in GLUE is the canonical benchmark: sentence pairs drawn from news headlines, image captions and NLI data, each annotated by humans with a similarity score. Models are evaluated by **Pearson correlation** (linear agreement with human scores) and **Spearman correlation** (rank agreement), not accuracy. Correlation is the right metric because the target is a continuous human judgement; a model can be off by a constant and still rank pairs perfectly.

Numbers to remember: STS-B has about 7k training pairs and 1.4k test pairs in GLUE. Human annotators agree with each other but not perfectly; correlations around 0.9 are near the practical ceiling for a single model.

### Failure modes

- **Word order.** Averaged embeddings map "dog bites man" and "man bites dog" to the same point.
- **Negation.** "The food was good" and "the food was not good" are close in many embedding spaces.
- **Antonyms.** "Hot" and "cold" are near neighbours in distributional space even though they are opposites.
- **Domain shift.** A model trained on captions may rank legal sentences badly.
- **Anisotropy.** Embeddings occupy a narrow cone, so random pairs already have high cosine. Normalization and whitening help.
- **Lexical overlap shortcuts.** A pair with many shared words scores high even when one negates the other.

Semantic similarity answers "how close in meaning?". It does not answer "does one follow from the other?".

## Textual Entailment and Natural Language Inference

### The three-way relation

Natural language inference (NLI), also called recognizing textual entailment (RTE), takes a **premise** P and a **hypothesis** H and assigns one of three labels:

- **Entailment**: if P is true, H must be true. `P ⊨ H`.
- **Contradiction**: if P is true, H must be false. `P ⊨ ¬H`.
- **Neutral**: neither follows; P leaves H possible but undecided.

```text
P: The package was delivered on Monday.
H: The customer received a delivery.      -> ENTAILMENT
H: The package has not been shipped yet.  -> CONTRADICTION
H: The customer was satisfied.            -> NEUTRAL
```

The relation is directional: P can entail H while H does not entail P. It is also truth-conditional, not topical: "The cat is on the mat" entails "something is on the mat", not "the mat is comfortable".

Some datasets use two labels. RTE collapses neutral and contradiction into `not_entailment`, because the original challenge data was binary in places. The three-way version is the version that supports zero-shot classification.

### Datasets

| Dataset | Year | Size | Source / genre | Notes |
|---|---|---:|---|---|
| SNLI | 2015 | 570k pairs | image captions | human-written hypotheses for each premise; 3 labels |
| MultiNLI | 2017 | 433k pairs | ten genres: fiction, government, telephone speech, etc. | matched and mismatched test sets test cross-genre generalization |
| RTE (1–5) | 2005–2009 | a few thousand | news, Wikipedia | the original textual-entailment challenges; binary |
| CommitmentBank (CB) | 2019 | ~1.2k | Wall Street Journal, fiction, Switchboard | three-way entailment of embedded clauses; in SuperGLUE |

SNLI was the first large NLI corpus: crowd workers wrote three hypotheses per premise, one per label. MultiNLI added genre diversity and a deliberate in-domain/out-of-domain split. Both are still used as pretraining and evaluation data.

### The model shape

NLI is pair classification:

```text
input:  [CLS] premise [SEP] hypothesis [SEP]
output: logits over {entailment, neutral, contradiction}
```

The `[CLS]` vector goes through a linear head. Cross-encoders are the standard; for retrieval over many hypotheses, a bi-encoder can score them independently. A model trained on MNLI can be applied to a new domain, but the label distribution and the vocabulary shift, so it must be evaluated on target data.

### NLI as a universal classifier

The most useful trick in the chapter: **zero-shot classification by entailment** (Yin et al., 2019). Given a text and a set of candidate labels, turn each label into a hypothesis:

```text
Text: "I ordered a phone case and it hasn't arrived."
Hypotheses:
  "This text is about shipping."   -> P(entailment) = 0.81
  "This text is about billing."    -> P(entailment) = 0.12
  "This text is about product."    -> P(entailment) = 0.07
Prediction: shipping (highest entailment score)
```

No labelled examples for the target task are needed, only a pretrained NLI model and a sentence template. The quality depends heavily on the template ("This is about X" vs "The topic is X" vs "X is mentioned"), so template choice is a real hyperparameter. The same idea powers the `zero-shot-classification` pipeline in Hugging Face Transformers.

### What NLI models actually learn

NLI looks like reasoning, but annotations leak shortcuts:

- **Hypothesis-only artifacts.** A classifier that sees only the hypothesis gets about 67% on SNLI and 53% on MultiNLI (Gururangan et al., 2018). Certain words ("not", "nobody", "movie") correlate with certain labels, so a model can guess without reading the premise.
- **Syntactic heuristics.** HANS (McCoy et al., 2019) builds evaluation pairs where three heuristics fail: lexical overlap (more shared words → entailment), subsequence (hypothesis is a subsequence of premise → entailment), and constituent (hypothesis is a subtree of premise → entailment). Models trained on MNLI, including BERT, score far below chance on the subsets that contradict the heuristic.
- **Adversarial NLI.** Human-and-model-in-the-loop datasets (ANLI, Nie et al., 2020) keep finding examples that strong models miss, which is exactly the point: NLI is a moving target, not a solved task.

These are not arguments that NLI is useless. They are arguments that a high MNLI accuracy is evidence about MNLI, not a certificate of reasoning.

### Scoring

Accuracy over three labels is standard, with per-class F1 for imbalanced data. Human accuracy on the GLUE benchmark overall is estimated at 87.1 (Nangia and Bowman, 2019, as reported in the SuperGLUE paper). On the GLUE diagnostic set, humans score R3 = 0.80 while the best 2018 models scored around 0.28 and the best 2019 models around 0.42. The gap between benchmark accuracy and diagnostic performance is the clearest evidence that NLI models exploit surface patterns.

## The Benchmarks: GLUE, SuperGLUE, and SQuAD

### Why a benchmark

A single task result is easy to overfit and hard to compare. A benchmark fixes a collection of tasks, a metric and a submission protocol, so that progress is measured on the same ruler. The cost is that the ruler becomes a target: once everyone optimizes the same test set, the score stops measuring the underlying capability.

### GLUE

GLUE (General Language Understanding Evaluation, Wang et al., 2018) is nine English sentence-understanding tasks, plus a hand-built diagnostic set, plus a leaderboard with private test labels.

| Task | Train | Task | Metric |
|---|---:|---|---|
| CoLA | 8.5k | linguistic acceptability | Matthews correlation |
| SST-2 | 67k | sentiment | accuracy |
| MRPC | 3.7k | paraphrase | accuracy / F1 |
| STS-B | 7k | semantic similarity | Pearson / Spearman |
| QQP | 364k | question paraphrase | accuracy / F1 |
| MNLI | 393k | NLI | matched / mismatched accuracy |
| QNLI | 105k | QA as entailment | accuracy |
| RTE | 2.5k | textual entailment | accuracy |
| WNLI | 634 | Winograd coreference as NLI | accuracy |

The benchmark's score is the macro-average of the task scores (averaging metrics within a task first). Most tasks are sequence or pair classification; STS-B is the one regression task. QNLI is SQuAD recast as entailment, and WNLI is the Winograd Schema Challenge recast as entailment, which shows how naturally the classification shape absorbs new tasks.

History: BERT reached 80.5 in 2018, a 7.7-point jump. By July 2019 the best score was 88.4 (Yang et al., 2019), above the 87.1 estimated human baseline (Nangia and Bowman, 2019). GLUE went from "hard" to "saturated" in roughly eighteen months.

The diagnostic set is the more interesting part: 1,100 hand-written entailment pairs tagged with linguistic phenomena (lexical semantics, predicate-argument structure, logic, world knowledge). Models did well on lexical cues and badly on logic and knowledge. Human R3 = 0.80; the best 2018 models were around 0.28.

### SuperGLUE

SuperGLUE (Wang et al., 2019) replaced GLUE with eight harder tasks, chosen from about 30 community proposals, plus human baselines for every task and better tooling.

| Task | Train | Task | Metric |
|---|---:|---|---|
| BoolQ | 9,427 | yes/no reading comprehension | accuracy |
| CB | 250 | NLI on embedded clauses | accuracy / F1 |
| COPA | 400 | causal reasoning | accuracy |
| MultiRC | 5,100 | multi-sentence QA | F1 / EM |
| ReCoRD | 101k | cloze QA with entities | F1 / EM |
| RTE | 2,500 | textual entailment | accuracy |
| WiC | 6,000 | word-in-context | accuracy |
| WSC | 554 | Winograd coreference | accuracy |

Results in the paper: BERT 69.0, BERT++ 71.5, human 89.8. Nearly half the tasks have fewer than 1,000 training examples. The formats are no longer all classification: WSC is coreference, BoolQ and MultiRC are QA. That breadth was the point: GLUE measured sentence understanding; SuperGLUE tries to measure understanding plus reasoning with little data.

The Winograd task deserves a note. A Winograd schema is a sentence pair with a pronoun ambiguity that a single word flips, e.g. "The city councilmen refused the demonstrators a permit because they feared violence" vs "...because they advocated violence." It was designed to be Google-proof: not solvable by selectional restrictions or simple statistics. WinoGrande (Sakaguchi et al., 2019) later showed that the original 273-item challenge was small enough to overfit, and built a 44k-item adversarial version where humans score 94% but the best 2019 models scored 59–79%.

### SQuAD

SQuAD (Stanford Question Answering Dataset, Rajpurkar et al., 2016) is extractive reading comprehension: a Wikipedia paragraph, a crowd-written question, and an answer that is a span of the paragraph.

- **SQuAD 1.1**: 100,000+ question–answer pairs on 500+ articles. Every question is answerable.
- **SQuAD 2.0** (Rajpurkar, Jia and Liang, 2018): the same data plus 50,000+ unanswerable questions written adversarially to look answerable. The model must decide when to abstain.

The model shape is span extraction: two heads over the passage tokens, one for the start position and one for the end. The answer is the highest-scoring valid span (start ≤ end). This is a token-level task with a global constraint, not plain classification.

Two metrics:

```text
Gold: the customer received a delivery
Pred: the customer got a delivery

EM  = 1 if Pred == Gold exactly, else 0                  -> 0 here
P   = |common tokens| / |Pred| = 4/5 = 0.80
R   = |common tokens| / |Gold| = 4/5 = 0.80
F1  = 2PR/(P+R) = 0.80
```

SQuAD F1 is computed per question against every gold answer and the maximum is kept, after lowercasing and stripping punctuation/articles. EM is all-or-nothing; F1 gives partial credit and is the more informative of the two.

Numbers: the original paper's logistic-regression baseline got F1 51.0, a simple baseline 20, and humans 86.8 on SQuAD 1.0. The SQuAD explorer lists human test performance of 82.3 EM / 91.2 F1 on SQuAD 1.1 and 86.8 EM / 89.5 F1 on SQuAD 2.0. BERT (Devlin et al., 2018) reported 93.2 F1 on SQuAD 1.1 and 83.1 F1 on SQuAD 2.0. A strong neural system at 86 F1 on 1.1 dropped to 66 F1 on 2.0: knowing when not to answer is a different skill from finding an answer.

### Reading a leaderboard honestly

- **Saturation is normal.** A benchmark is useful while there is headroom. GLUE had roughly eighteen months. SuperGLUE was built because GLUE's headroom vanished, and it too now has strong LLM scores far above its 2019 baselines.
- **Human baselines are estimates.** They come from small samples of crowdworkers, with instructions and pay that vary. A one-point gap to "human" is not a meaningful threshold.
- **Test sets leak.** Public leaderboards invite training on the test distribution, whether by hyperparameter tuning or by contamination of pretraining data.
- **Artifacts inflate.** NLI had hypothesis-only cues; SQuAD had lexical overlap between question and answer; HANS showed BERT's heuristics.
- **A benchmark measures a slice.** It is a thermometer, not a definition of understanding. The right response to a saturated benchmark is a harder, more adversarial one, not a claim that the capability is solved.

## The one-screen summary

| Question | Task shape | Canonical metric | Canonical benchmark |
|---|---|---|---|
| What is this text about? | sequence classification | accuracy / F1 | GLUE SST-2, MNLI |
| What is each word? | token classification | entity F1 | CoNLL NER |
| How similar are these two? | pair regression | Pearson / Spearman | STS-B |
| Does B follow from A? | pair classification | accuracy | SNLI, MNLI, RTE, CB |
| Where is the answer? | span extraction | EM / F1 | SQuAD 1.1 / 2.0 |
| What is the answer? | seq2seq | ROUGE / BLEU / EM | summarization, translation |

The three shapes are the grammar of the field. Similarity, entailment and the benchmarks are the sentences people actually say with it.

## Sources

- Wang et al., *GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding* (2018), https://arxiv.org/abs/1804.07461
- Wang et al., *SuperGLUE: A Stickier Benchmark for General-Purpose Language Understanding Systems* (2019), https://arxiv.org/abs/1905.00537
- Rajpurkar et al., *SQuAD: 100,000+ Questions for Machine Comprehension of Text* (2016), https://arxiv.org/abs/1606.05250
- Rajpurkar, Jia and Liang, *Know What You Don't Know: Unanswerable Questions for SQuAD* (2018), https://arxiv.org/abs/1806.03822
- SQuAD explorer and leaderboard, https://rajpurkar.github.io/SQuAD-explorer/
- Bowman et al., *A large annotated corpus for learning natural language inference* (2015), https://arxiv.org/abs/1508.05326
- Williams, Nangia and Bowman, *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference* (2017), https://arxiv.org/abs/1704.05426
- Cer et al., *SemEval-2017 Task 1: Semantic Textual Similarity* (2017), https://arxiv.org/abs/1708.00055
- Reimers and Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* (2019), https://arxiv.org/abs/1908.10084
- Muennighoff et al., *MTEB: Massive Text Embedding Benchmark* (2022), https://arxiv.org/abs/2210.07316
- McCoy, Pavlick and Linzen, *Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference* (2019), https://arxiv.org/abs/1902.01007
- Gururangan et al., *Annotation Artifacts in Natural Language Inference Data* (2018), https://arxiv.org/abs/1803.02324
- Yin, Hay and Roth, *Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach* (2019), https://arxiv.org/abs/1909.00161
- Sakaguchi et al., *WinoGrande: An Adversarial Winograd Schema Challenge at Scale* (2019), https://arxiv.org/abs/1907.10641
- Davis, Morgenstern and Ortiz, *The Winograd Schema Challenge*, https://cs.nyu.edu/~davise/papers/WinogradSchemas/WS.html
- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2018), https://arxiv.org/abs/1810.04805
- Zhang et al., *BERTScore: Evaluating Text Generation with BERT* (2019), https://arxiv.org/abs/1904.09675
- Zellers et al., *HellaSwag: Can a Machine Really Finish Your Sentence?* (2019), https://arxiv.org/abs/1905.07830
