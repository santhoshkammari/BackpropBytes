# 309 — NER approach lineage

**Part:** 08 NLP & Applications > Sequence Labeling and Information Extraction
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Named entity recognition (NER) is the task of finding spans of text that name entities (people, places, organizations, and whatever else the domain cares about) and giving each span a type. It is the oldest task in information extraction, and its history is a clean example of a field moving through four paradigms: rules, sequence labeling, pretrained token classification, and prompted span matching or generation.

The recurring question at every step is the same: **where does the label set come from, and how does the model enforce consistency between neighbouring labels?**

The standard scoreboard is CoNLL-2003 English, which is also the shared task that fixed the modern evaluation convention.

## The task before the models

### MUC-6 coined the name
**URL:** https://aclanthology.org/C96-1079/ (Grishman & Sundheim, MUC-6, 1996)

- The term "named entity" was introduced for the Sixth Message Understanding Conference (MUC-6, 1995).
- The task was defined in an information-extraction setting: pull company names, people, locations, dates and similar units out of news text so later templates could use them.
- Early systems were hand-written rules and gazetteers. The extractor knew `Mr.` is followed by a person name because a human wrote that pattern.

### CoNLL-2003 fixed the benchmark
**URL:** https://aclanthology.org/W03-0419/ (Tjong Kim Sang & De Meulder, 2003)

- English data: Reuters news, 4 entity types: persons (PER), locations (LOC), organizations (ORG) and miscellaneous (MISC).
- Sentences: 14,987 train, 3,466 development, 3,684 test. Articles: 946 / 216 / 231.
- Evaluation is entity-level micro-averaged F1: a span counts only if both boundaries and type match.
- The paper's English baseline (a longest-match gazetteer from the training data) reached 60.15 F1. The best submitted system (Florian et al. 2003, a classifier combination) reached 88.76 F1.
- The German data set was released in the same task. The tag file also carries POS and chunk columns, which is why CoNLL-2003 files are often reused for multi-task sequence labeling.

### BIO tagging
**URL:** https://aclanthology.org/W95-1009/ (Ramshaw & Marcus, 1995)

- The chunking paper introduced IOB-style tags: `B-TYPE` starts an entity, `I-TYPE` continues it, `O` is outside.
- BIO2 avoids the IOB ambiguity where `I-X` can legally start a new entity. In BIO2 every entity starts with `B-`.
- BIOES / BILUO adds `E`/`L` (end) and `S`/`U` (single) so the end of every entity is explicit. spaCy uses BILUO.
- Any tagging scheme is just a different factorization of the same span set. The model is a per-token classifier, and a span decoder turns tags back into spans.

## Era 1: statistical sequence labeling

### CRF
**URL:** https://repository.upenn.edu/items/c9aea099-b5c8-4fdd-901c-15b6f889e4a7 (Lafferty, McCallum & Pereira, 2001)

- HMMs need independence assumptions between observations and are weak at using overlapping features.
- MEMMs are locally normalized: each state's distribution is normalized over its own outgoing transitions. States with few successors get inflated probabilities, the **label bias** problem.
- A CRF is discriminative and globally normalized. For a token sequence `x` and tag sequence `y`:

  `score(x, y) = Σ_t [ e_t(y_t) + A(y_{t-1}, y_t) ]` (plus start/end terms)

  `P(y | x) = exp(score(x, y)) / Z(x)`, with `Z(x) = Σ_{y'} exp(score(x, y'))`.

- The same score can be arbitrary feature functions `f_k(x, t, y_t, y_{t-1})` with learned weights. Word identity, prefixes, suffixes, shape, neighbour words and gazetteer flags all fit in one model.
- Training maximizes the log-likelihood. `Z(x)` comes from the forward algorithm, gradients from forward-backward.
- Decoding is Viterbi: `δ_t(k) = max_j [δ_{t-1}(j) + A(j, k)] + e_t(k)`, `O(T·K²)` for T tokens and K tags.
- A CRF was a strong but not leading CoNLL-2003 system. In Huang et al. (2015), a CRF with Senna embeddings reached 86.13 F1 on CoNLL-2003, ahead of BiLSTM alone (85.17) but behind BiLSTM-CRF (88.83).

### Design challenges
**URL:** https://aclanthology.org/W09-1119/ (Ratinov & Roth, 2009)

- They document which choices actually move NER numbers: gazetteers help, capitalization and context features matter, and naive gazetteer use can hurt through false positives.
- This is the high point of feature engineering. Everything after it is a way to learn those features instead of writing them.

## Era 2: neural sequence labeling

### Window-based neural tagger
**URL:** https://arxiv.org/abs/1103.0398 (Collobert et al., 2011)

- Replace discrete features with embeddings and a convolutional window, then a CRF on top ("Conv-CRF").
- CoNLL-2003 NER: 81.47 F1 with random embeddings, 88.67 with Senna embeddings, 89.59 with Senna plus gazetteers (numbers as reported in Huang et al. 2015, Table 6).
- Big idea: features become learned representations. Big limitation: the window is fixed, so long-range context is still hand-designed.

### BiLSTM-CRF
**URL:** https://arxiv.org/abs/1508.01991 (Huang, Xu & Yu, 2015)

- Systematically compares LSTM, BiLSTM, CRF, LSTM-CRF and BiLSTM-CRF on POS, chunking and NER.
- CoNLL-2003 test F1, same features per column:

  | model | random emb. | Senna emb. |
  |---|---:|---:|
  | CRF | 83.02 | 86.13 |
  | BiLSTM | 81.11 | 85.17 |
  | BiLSTM-CRF | 84.26 | 88.83 |
  | BiLSTM-CRF + gazetteer | - | 90.10 |

- The CRF layer adds several points on top of BiLSTM at equal features: sentence-level tag consistency, an impossible-transition penalty and a learned `K × K` transition matrix.
- The paper's title claim is directional: past and future input features from the BiLSTM, plus sentence-level tag information from the CRF.

### Character-aware neural NER
**URL:** https://arxiv.org/abs/1603.01360 (Lample et al., 2016) and https://arxiv.org/abs/1603.01354 (Ma & Hovy, 2016)

- Lample et al.: word embeddings plus character-level BiLSTM, BiLSTM encoder, CRF layer, dropout. CoNLL-2003 English: **90.94 F1**. Also reports Dutch, German and Spanish.
- Ma & Hovy: CNN over characters instead of a character LSTM, BiLSTM, CRF. **91.21 F1** on CoNLL-2003 English.
- Chiu & Nichols (https://arxiv.org/abs/1511.08308) pushed the same hybrid idea: character CNN + word BiLSTM, which removes most feature engineering.
- By 2016 the architecture pattern was settled: **contextual encoder -> per-token emission scores -> CRF -> Viterbi**.

## Era 3: pretrained encoders

### ELMo
**URL:** https://aclanthology.org/N18-1202/ (Peters et al., 2018)

- Two-layer BiLSTM language model; the layer outputs are mixed with learned weights per task.
- Plugged into a BiLSTM-CRF tagger: **92.22 ± 0.10 F1** on CoNLL-2003.
- Key shift: the encoder is pretrained on unlabeled text, and the task model gets context for free.

### Flair
**URL:** https://aclanthology.org/C18-1139/ (Akbik, Blythe & Vollgraf, 2018)

- Contextual string embeddings from a character-level language model. Every word gets a representation of its forward and backward character context.
- BiLSTM-CRF on top: **93.09 ± 0.12 F1** on CoNLL-2003 English, and 88.33 on German.

### BERT token classification
**URL:** https://aclanthology.org/N19-1423/ (Devlin et al., 2019)

- WordPiece subwords, transformer encoder, one linear classification head per token. No CRF in the output layer.
- CoNLL-2003 test F1: **92.4** (BERT-base) and **92.8** (BERT-large), averaged over 5 random restarts.
- The paper explicitly says it formulates NER as a tagging task "but do not use a CRF in the output layer". It labels the first sub-token of each word and ignores the rest.
- That is the surprising result of the era: a plain per-token softmax over a strong pretrained encoder beat CRF-based neural systems, so the CRF stopped being mandatory.

### The subword alignment gotcha
**URL:** https://huggingface.co/docs/transformers/main/tasks/token_classification

- A word may become several subwords. The label belongs to the word, not to each piece.
- Standard recipe:
  1. Map tokens to words with `word_ids()`.
  2. Assign the word's label to the **first** sub-token only.
  3. Set `-100` on continuation sub-tokens, `[CLS]`, `[SEP]` and padding.
- `-100` is `CrossEntropyLoss`'s `ignore_index`. If you forget it, the loss is dominated by continuation pieces and special tokens.
- The same issue applies in reverse when decoding: predicted sub-token tags must be projected back to words, and a word is usually an entity only if its first sub-token says so.

## Era 4: span-based and zero-shot

The fixed tag set is the next bottleneck. A BiLSTM-CRF trained on PER/LOC/ORG/MISC cannot find a "disease" or "legal citation" without retraining. Zero-shot NER takes the entity types as input text at inference time.

### GLiNER
**URL:** https://aclanthology.org/2024.naacl-long.300/ (Zaratiana et al., NAACL 2024) and https://arxiv.org/abs/2311.08526

- Input: the text plus a prompt of entity type names, separated by a learned `[ENT]` token. The encoder is a bidirectional transformer (DeBERTa-v3 in the released models).
- Token representations `h_i` come from the BiLM.
- Span representation for the span from `i` to `j`: `s_ij = FFN(h_i ⊗ h_j)`, where `⊗` is concatenation.
- Entity type representation: `q_t = FFN(...)` over the type words.
- Matching score: `φ(i, j, t) = σ(s_ijᵀ q_t)`. Dot product plus sigmoid, not a softmax over types.
- Maximum span width `K = 12`, so the number of candidate spans is `O(N·K)`, linear in text length.
- Loss: binary cross entropy over positive and negative span/type pairs.
- Decoding: greedy selection of the highest-scoring spans above a threshold. Flat NER forbids overlaps; nested NER allows them.
- Training data: Pile-NER, the ChatGPT-generated NER corpus released by Zhou et al. (2023).
- Zero-shot out-of-domain NER benchmark, average F1: **GLiNER-L 60.9**, GoLLIE 58.0, UniNER-7B 53.7, ChatGPT 47.5.

### UniversalNER
**URL:** https://arxiv.org/abs/2308.03279 (Zhou et al., ICLR 2024)

- Targeted distillation: prompt ChatGPT to extract entities of arbitrary types from Pile passages, then instruction-tune LLaMA-2 7B/13B on the result.
- Data: 45,889 input-output pairs, 240,725 entities, 13,020 distinct entity types.
- Universal NER benchmark average F1: UniNER-7B **41.7**, UniNER-13B **43.4**, ChatGPT **34.9** (numbers from the paper; the benchmark is a different evaluation from GLiNER's OOD table, so do not compare across tables).
- The model is generative: it writes the entity list, so it can produce overlapping, nested and open-ended types.

### GPT-NER
**URL:** https://arxiv.org/abs/2304.10428 (Wang et al., 2023)

- Converts sequence labeling into generation: mark entities in the copied text, for example `@@Columbus## is a city`.
- Self-verification: after extraction, ask the model whether each extracted entity really belongs to the requested type. This is aimed at the hallucination problem of generative taggers.

### GoLLIE
**URL:** https://arxiv.org/abs/2310.03668 (Sainz et al., 2024)

- Puts annotation guidelines (short natural-language rules) into the instruction prompt, not just the type names.
- Shows that zero-shot IE improves when the model sees the definition of each label, which is the LLM-era version of feature engineering.

## Era 5: production pipelines

### spaCy
**URL:** https://spacy.io/api/entityrecognizer and https://spacy.io/api/entityruler

- The `ner` component is a **transition-based parser**, not a CRF. It builds non-overlapping labelled spans with moves over a BILUO-style state.
- Because it optimizes whole-entity accuracy, it is sensitive to boundary ambiguity and to entities whose decisive information is in the middle rather than the first token (the docs say this explicitly).
- `EntityRuler` adds rule-based spans from patterns, gazetteers or tokens, before or after the statistical NER. Production NER is usually a pipeline of rules and a model, not a single model.
- `tok2vec` changed over versions (CNN in v2, transformer in v3), but the transition-based NER head stayed.

### GLiNER in spaCy
**URL:** https://github.com/urchade/GLiNER-spacy

- The `gliner-spacy` wrapper registers GLiNER as a spaCy pipeline component, so zero-shot spans (`config={"labels": [...]}`) can be combined with the rest of a spaCy pipeline.
- This is the current shape of a practical stack: deterministic rules for ids and formats, a zero-shot span model for open types, and a task-specific model where accuracy matters.

### SetFit for few-shot extraction
**URL:** https://arxiv.org/abs/2209.11055 and https://huggingface.co/docs/setfit/main/how_to/classification_heads

- SetFit fine-tunes a sentence-transformer on contrastive pairs built from a handful of labeled examples, then trains a small classification head on the embeddings. No prompts.
- The head is sentence-level: logistic regression by default, or the differentiable `SetFitHead`. The docs list no native token-classification head.
- For NER this means classifying **candidate spans** with SetFit embeddings, or using a span/token classifier such as SpanMarkerNER. SetFit is the few-shot classifier, not the tagger.
- This is the cheap end of the lineage: when you have 8 examples per type and no GPU budget, a span-candidate classifier over a frozen encoder is often enough.

## What actually changed

1. **Where the features come from.** Hand-written CRF features -> learned BiLSTM/CNN features -> pretrained transformer representations.
2. **How label consistency is enforced.** Global CRF likelihood -> CRF on top of a neural encoder -> plain per-token softmax when the encoder is strong enough.
3. **Where the tag set comes from.** Fixed at training -> given as text at inference (GLiNER, UniversalNER, GoLLIE).
4. **What the output is.** Tags per token -> spans with scores -> free-form entity lists.

What stayed: entity-level F1 as the score, BIO-style boundaries as the internal representation, and Viterbi inside most high-accuracy taggers.

## Sources

- Grishman & Sundheim, MUC-6, 1996: https://aclanthology.org/C96-1079/
- Ramshaw & Marcus, text chunking / IOB, 1995: https://aclanthology.org/W95-1009/
- Lafferty, McCallum & Pereira, CRF, 2001: https://repository.upenn.edu/items/c9aea099-b5c8-4fdd-901c-15b6f889e4a7
- Tjong Kim Sang & De Meulder, CoNLL-2003: https://aclanthology.org/W03-0419/
- Ratinov & Roth, NER design challenges, 2009: https://aclanthology.org/W09-1119/
- Collobert et al., NLP from scratch, 2011: https://arxiv.org/abs/1103.0398
- Huang, Xu & Yu, BiLSTM-CRF, 2015: https://arxiv.org/abs/1508.01991
- Chiu & Nichols, BiLSTM-CNNs, 2016: https://arxiv.org/abs/1511.08308
- Lample et al., neural NER, 2016: https://arxiv.org/abs/1603.01360
- Ma & Hovy, BiLSTM-CNNs-CRF, 2016: https://arxiv.org/abs/1603.01354
- Peters et al., ELMo, 2018: https://aclanthology.org/N18-1202/
- Akbik, Blythe & Vollgraf, Flair, 2018: https://aclanthology.org/C18-1139/
- Devlin et al., BERT, 2019: https://aclanthology.org/N19-1423/
- Zaratiana et al., GLiNER, 2024: https://aclanthology.org/2024.naacl-long.300/
- Zhou et al., UniversalNER, 2024: https://arxiv.org/abs/2308.03279
- Wang et al., GPT-NER, 2023: https://arxiv.org/abs/2304.10428
- Sainz et al., GoLLIE, 2024: https://arxiv.org/abs/2310.03668
- Tunstall et al., SetFit, 2022: https://arxiv.org/abs/2209.11055
- HF SetFit classification heads: https://huggingface.co/docs/setfit/main/how_to/classification_heads
- spaCy EntityRecognizer: https://spacy.io/api/entityrecognizer
- spaCy EntityRuler: https://spacy.io/api/entityruler
- GLiNER-spaCy: https://github.com/urchade/GLiNER-spacy
- HF token classification: https://huggingface.co/docs/transformers/main/tasks/token_classification
