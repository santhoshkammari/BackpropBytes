# 308 / t308 — Named Entity Recognition and BIO Tagging

**Part:** 08 NLP & Applications
**Section:** Sequence Labeling and Information Extraction
**Status:** done
**Started:** 2026-12-22
**Method:** primary papers → quote notes → synthesis

## What we are looking at

Named Entity Recognition (NER) is the task of finding the spans in text that name entities and giving each one a type: person, organization, location, date, drug, gene, and so on. It is the classic **sequence labeling** task: the input is a sequence of tokens, the output is a label per token, and the entity spans are recovered from the labels afterwards.

The labels are usually written in the **BIO / IOB** family of schemes. The point of the scheme is simple: a token-level classifier can only choose one label per token, so the label alphabet has to encode both *what* an entity is and *where it starts and ends*. `B-` means "an entity of this type starts here", `I-` means "this token continues one", and `O` means "no entity". Everything else — span extraction, evaluation, model heads — is built on that encoding.

This note covers the encoding and its consequences: the IOB1/IOB2 distinction, IOE and BIOES/BILOU variants, invalid tag sequences, decoding back to spans, exact-match evaluation, subword alignment, and where the task sits in the model lineage.

## Deep reads

### Source 1: Ramshaw and Marcus (1995) — Text Chunking Using Transformation-Based Learning
**URL:** https://aclanthology.org/W95-0107/

- The origin of the encoding. In the baseNP experiments the tag set is `{I, O, B}`: "words marked I are inside some baseNP, those marked O are outside, and the B tag is used to mark the left most item of a baseNP which immediately follows another baseNP."
- `B` is not "beginning of a chunk" in general; it is only the beginning *after another chunk*.
- "In these tests, punctuation marks were tagged in the same way as words."
- Rule 2 of their learned TBL rules: a determiner preceded by two `I` words gets changed to `B`, "marking the beginning of a baseNP that happens to directly follow another. (Since the tag B is only used when baseNPs abut, the baseline system tags determiners as I.)"

### Source 2: Tjong Kim Sang and Veenstra (1999) — Representing Text Chunks
**URL:** https://aclanthology.org/E99-1023/

- Defines the four complete schemes on the same sentence: **IOB1** "The first word inside a baseNP immediately following another baseNP receives a B tag (Ramshaw and Marcus, 1995)"; **IOB2** "All baseNP-initial words receive a B tag (Ratnaparkhi, 1998)"; **IOE1** "The final word inside a baseNP immediately preceding another baseNP receives an E tag"; **IOE2** "All baseNP-final words receive an E tag."
- Their running example sentence is `In early trading in Hong Kong Monday, gold was quoted at $ 366.50 an ounce .`. Its tags: IOB1 `O I I O I I B O I O O O I I B I O`; IOB2 `O B I O B I B O B O O O B I B I O`; IOE1 `O I I O I E I O I O O O I E I I O`; IOE2 `O I E O I E E O E O O O I E I E O`.
- Comparing the schemes with a memory-based chunker, IOB1 was the best representation (F = 92.37), ahead of IOB2 (91.78), IOE1 (92.23) and IOE2 (92.20) in the final experiment. So the "modern" IOB2 is not automatically the better representation.
- The IO format (only `I`/`O`) loses the boundary between two adjacent chunks. That is the failure the `B` tag exists to prevent.

### Source 3: Tjong Kim Sang and Buchholz (2000) — Introduction to the CoNLL-2000 Shared Task: Chunking
**URL:** https://aclanthology.org/W00-0726/

- The shared task uses `B-X` "first word of a chunk of type X", `I-X` "non-initial word in an X chunk", `O` "word outside of any chunk".
- It states the practical inconsistency directly: "The output of a chunk recognizer may contain inconsistencies in the chunk tags in case a word tagged I-X follows a word tagged O or I-Y, with X and Y being different. These inconsistencies can be resolved by assuming that such I-X tags start a new chunk."
- Training data: 211,727 tokens, 106,978 chunks. The task is "word classification" once the chunk tags exist.

### Source 4: Tjong Kim Sang and De Meulder (2003) — Introduction to the CoNLL-2003 Shared Task
**URL:** https://aclanthology.org/W03-0419/

- Four named entity types: persons, locations, organizations and miscellaneous names (MISC), which "includes adjectives, like Italian, and events, like 1000 Lakes Rally".
- English data is Reuters news (Aug 1996 train/dev, Dec 1996 test). Table 1: training 946 articles, 14,987 sentences, 203,621 tokens; development 3,466 sentences, 51,362 tokens; test 3,684 sentences, 46,435 tokens.
- Table 2 entity counts for English training: LOC 7,140; MISC 3,438; ORG 6,321; PER 6,600 (23,499 in total).
- Data format: one word per line with POS, chunk and named entity tags. "Words tagged with O are outside of named entities and the I-XXX tag is used for words inside a named entity of type XXX. Whenever two entities of type XXX are immediately next to each other, the first word of the second entity will be tagged B-XXX in order to show that it starts another entity."
- "This tagging scheme is the IOB scheme originally put forward by Ramshaw and Marcus (1995)." Their example sentence starts `U.N. NNP I-NP I-ORG`, i.e. a sentence-initial entity gets `I`, which is IOB1 behaviour.
- "We assume that named entities are non-recursive and non-overlapping. When a named entity is embedded in another named entity, usually only the top level entity has been annotated."
- Evaluation is F(β=1), i.e. F1. The best English system scored P 88.99 / R 88.54 / F1 88.76; German best was 72.41.

### Source 5: Ratinov and Roth (2009) — Design Challenges and Misconceptions in NER
**URL:** https://aclanthology.org/W09-1119/

- Compares BIO with **BILOU** ("Beginning, the Inside and the Last tokens of multi-token chunks as well as Unit-length chunks") and reports "BILOU representation of text chunks significantly outperforms the widely adopted BIO".
- Table 2 (end system): CoNLL-03 test BIO 89.15 vs BILOU 90.57; CoNLL-03 dev BIO 93.61 vs BILOU 93.28; MUC7 dev BIO 86.76 vs BILOU 88.09; MUC7 test BIO 85.15 vs BILOU 85.62.
- "The BILOU scheme allows to learn a more expressive model with only a small increase in the number of parameters to be learned."
- Also notes CoNLL-03 training/dev are August 1996 news while the test set is December 1996, so the test entities are considerably different from the ones seen in training: the test set is harder than dev.

### Source 6: Lafferty, McCallum and Pereira (2001) — Conditional Random Fields
**URL:** https://repository.upenn.edu/cis_papers/159/ (paper); tutorial by Sutton and McCallum: https://people.cs.umass.edu/~mccallum/papers/crf-tutorial.pdf

- CRF = a discriminative graphical model for structured prediction. The linear-chain case models `p(y | x)` with transition scores between neighboring labels, so the whole tag sequence is scored jointly instead of each position independently.
- The tutorial places HMMs and linear-chain CRFs on the same spectrum: HMM is generative (`p(y, x)`), CRF is conditional (`p(y | x)`) and can use arbitrary overlapping input features.
- Inference (best label sequence) is the Viterbi algorithm; training maximizes the conditional likelihood with forward-backward.

### Source 7: Huang, Xu and Yu (2015) — Bidirectional LSTM-CRF Models for Sequence Tagging
**URL:** https://arxiv.org/abs/1508.01991

- First BiLSTM-CRF applied to NLP benchmark sequence tagging data. The CRF layer adds a sentence-level tag transition matrix on top of the BiLSTM's per-token scores.
- Results: POS 97.55, CoNLL-2000 chunking 94.46, CoNLL-2003 NER 88.83 (90.10 with the SENNA embeddings they compare against).
- The transition matrix is position-independent, and the CRF forward/backward pass supplies gradients for it.

### Source 8: Lample, Ballesteros, Subramanian, Kawakami and Dyer (2016) — Neural Architectures for NER
**URL:** https://arxiv.org/abs/1603.01360

- Two architectures: BiLSTM + sequential CRF, and a transition-based Stack-LSTM that constructs and labels segments.
- The reason for the CRF is explicit: independent tagging decisions are limited because NER has a "grammar" of interpretable tag sequences with hard constraints, "e.g., I-PER cannot follow B-LOC".
- CoNLL-2003 English test F1: LSTM-CRF 90.94, S-LSTM 90.33 (with character representations).
- No gazetteers or language-specific resources: character-level word representations + unsupervised word embeddings.

### Source 9: Devlin, Chang, Lee and Toutanova (2019) — BERT
**URL:** https://arxiv.org/abs/1810.04805

- NER is treated as a tagging task on top of the pre-trained encoder, with a token-level classifier over the NER label set.
- For subwords: "We use the representation of the first sub-token as the input to the token-level classifier over the NER label set."
- CoNLL-2003 NER F1 (Table 7): BERT-Base 92.4, BERT-Large 92.8, versus ELMo 92.2 and CVT 92.6 in the same table. Fine-tuning beats the feature-based approach (best feature-based: concat last four hidden layers, 96.1 on the other column).

### Source 10: Pradhan et al. (2013) — Towards Robust Linguistic Analysis using OntoNotes
**URL:** https://aclanthology.org/W13-3516/

- OntoNotes is annotated with "a set of 18 well-defined proper named entity types", tested for inter-annotator agreement. It is the other big English NER benchmark (CoNLL-2012 used it).
- The NER layer is one of several layers (syntax, word sense, coreference, propositions).
- The Stanford NER retrained on OntoNotes scored 82.42 F1 overall on the English CoNLL-2012 test set (Table 6), with big genre variation (BN 87.29, NW 85.50, MZ 82.45, WB 72.56, TC 67.27).

### Source 11: Derczynski et al. (2017) — Results of the WNUT2017 Shared Task
**URL:** https://aclanthology.org/W17-4418/

- Six entity types for noisy user-generated text: person, location, corporation, product, creative-work, group.
- Test: 1,287 documents, 23,394 tokens, 1,040 entities. The dataset was built so that dev and test entities were novel compared with training (blacklisted surface forms), i.e. a deliberate domain-shift benchmark.
- They also report **surface F1** in addition to entity F1: units are `(surface form, entity type)` tuples, so getting "London" right once counts once no matter how often it appears. Entity F1 rewards frequent entities; surface F1 rewards diversity.

### Source 12: Zhou et al. (2024) — UniversalNER
**URL:** https://arxiv.org/abs/2308.03279

- Open-type NER by distilling ChatGPT into smaller models with targeted instruction tuning.
- Benchmark: 43 NER datasets across 9 domains (biomedicine, programming, social media, law, finance, ...), "the largest NER benchmark to date".
- Outperforms Alpaca/Vicuna by over 30 absolute F1 on average; with far fewer parameters it "outperforms its NER accuracy by 7-9 absolute F1 points in average" compared with ChatGPT.

### Source 13: Zaratiana, Tomeh, Holat and Charnois (2024) — GLiNER
**URL:** https://arxiv.org/abs/2311.08526

- A compact bidirectional encoder that treats NER as matching entity-type prompts with textual spans in a latent space, in parallel, instead of sequential token generation by an LLM.
- "outperforms both ChatGPT and fine-tuned LLMs in zero-shot evaluations on various NER benchmarks" (their claim; Table 1 compares on the out-of-domain benchmark).

### Source 14: Nadeau and Sekine (2007) — A Survey of Named Entity Recognition and Classification
**URL:** https://nlp.cs.nyu.edu/sekine/papers/li07.pdf

- History: early 1990s rule-based proper-name extraction; MUC-6 (1996) is the first major event, followed by MUC-7, IREX, CoNLL-2002/2003, ACE and HAREM.
- MUC-6 introduced the `enamex` family (person, location, organization), plus `timex` and `numex`. ACE later added types such as GPE and facility.
- Evaluation: **MUC** scores two axes, TYPE (right type, overlapping span is enough) and TEXT (right boundaries, any type), with COR/ACT/POS and a micro-averaged F-measure. **CoNLL/IREX** use exact match: a named entity is correct only if it exactly matches the gold span. **ACE** uses a weighted, parameterized score with partial matches. Exact match is pessimistic but simple; for some bioinformatics uses only "is the gene mentioned" matters, so boundaries are relaxed.

### Source 15: seqeval (Nakayama) — README and source
**URL:** https://github.com/chakki-works/seqeval

- "seqeval is a Python framework for sequence labeling evaluation ... well-tested by using the Perl script conlleval".
- Supported schemes: IOB1, IOB2, IOE1, IOE2, IOBES (only in strict mode), BILOU (only in strict mode).
- `mode=None` is compatible with conlleval.pl; `mode="strict"` computes strictly. `scheme` is IOB2, IOE2 or IOBES.
- `get_entities()` converts tags to `(type, start, end)` chunks and its `end_of_chunk()` handles B/I/E/S plus type changes. The F1 is computed on sets of `(start, end)` spans per type, not on tokens.

### Source 16: Hugging Face Transformers docs — Token classification
**URL:** https://huggingface.co/docs/transformers/tasks/token_classification

- A word can be split into several subwords, so labels must be realigned: map tokens to words with `word_ids()`, assign `-100` to special tokens (`[CLS]`, `[SEP]`) so PyTorch's loss ignores them, and label only the first token of each word, with `-100` on the other subtokens.
- The `token-classification` pipeline can fuse subword predictions back into words with `aggregation_strategy`: `none`, `simple`, `first`, `average`, `max`. In `simple`, `(A, B-TAG) (B, I-TAG) (C, I-TAG)` becomes one entity and two consecutive `B` tags become different entities.

### Source 17: spaCy docs — Linguistic features, named entities
**URL:** https://spacy.io/usage/linguistic-features#named-entities

- Shows both tag schemes side by side. IOB: `I` inside, `O` outside, `B` beginning. **BILUO**: `B` beginning of a multi-token entity, `I` inside, `L` last token, `U` single-token unit, `O` outside.
- The `EntityRecognizer` is a transition-based component; BILUO is its internal representation of entity boundaries.

### Source 18: Wikipedia — IOB tagging
**URL:** https://en.wikipedia.org/wiki/IOB_tagging

- The naming equivalence: BIOES (`B`, `I`, `E`, `S`, `O`) is also called BILOU (`E` → `L` for last, `S` → `U` for unit) and BMEWO (`I` → `M` for middle, `S` → `W` for whole).
- Documents the known drawbacks: no nesting, no metadata, tokenization-dependent, and a zoo of "not-quite-interoperable" IOB-like formats that can pass a non-extended parser and be processed incorrectly.

## The task shape

NER is a **span-finding + typing** task. There are three ways to make it a learning problem:

1. **Token classification / sequence labeling.** Predict one tag per token (BIO, BILOU, ...), then decode spans. This is the dominant classical and encoder-based approach. It is fast and simple, but one tag per token means no nesting.
2. **Span classification.** Enumerate candidate spans (or all spans up to a length) and classify each as a type or "not an entity". Handles overlapping/nested entities naturally; more expensive. GLiNER does parallel span matching; modern span-based NER models score start/end pairs.
3. **Generative / prompt-based.** Ask a model to output entities as text or JSON, with entity types given in a prompt (UniversalNER, GLiNER's LLM comparison, instruction-tuned IE models). Flexible type sets, slower and harder to constrain.

The page's focus is (1), because BIO/IOB is the interface between the task and almost every NER model.

## The BIO family

Each token gets one tag. For K entity types:

- **IO**: `I-X` / `O`. No `B`. Adjacent chunks merge.
- **IOB1**: `B-X` only when a chunk starts immediately after another chunk; otherwise `I-X`.
- **IOB2**: `B-X` at every chunk start; `I-X` only continues.
- **IOE1 / IOE2**: the mirror image, using `E` at chunk ends (E only before another chunk / every chunk end).
- **BIOES / IOBES**: `B`, `I`, `E`, `S` (begin, inside, end, single).
- **BILOU**: `B`, `I`, `L`, `U` (begin, inside, last, unit).
- **BMEWO**: `B`, `M`, `E`, `W` (begin, middle, end, whole).

The same five tokens under each scheme, with two adjacent locations `[New York]` and `[Austin , TX]`:

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Five tagging schemes on the tokens New York Austin comma TX. IO tags every token I-LOC, merging both locations into one. IOB1 is I I B I I, IOB2 is B I B I I, BIOES is B E B I E, BILOU is B L B I L. Only IO merges the two locations.">
<text class="h" x="20" y="22">Same tokens, five schemes</text>
<text class="s mono m" x="126" y="48" text-anchor="middle">New</text>
<text class="s mono m" x="200" y="48" text-anchor="middle">York</text>
<text class="s mono m" x="274" y="48" text-anchor="middle">Austin</text>
<text class="s mono m" x="348" y="48" text-anchor="middle">,</text>
<text class="s mono m" x="422" y="48" text-anchor="middle">TX</text>
<text class="s mono m" x="82" y="78" text-anchor="end">IO</text>
<rect class="bxw" x="90" y="60" width="368" height="26" rx="4"/>
<text class="s mono wa" x="274" y="78" text-anchor="middle">one merged location: I-LOC I-LOC I-LOC I-LOC I-LOC</text>
<text class="s mono m" x="82" y="114" text-anchor="end">IOB1</text>
<rect class="bxa" x="90" y="96" width="72" height="26" rx="4"/>
<text class="s mono" x="126" y="114" text-anchor="middle">I-LOC</text>
<rect class="bxa" x="164" y="96" width="72" height="26" rx="4"/>
<text class="s mono" x="200" y="114" text-anchor="middle">I-LOC</text>
<rect class="bxo" x="238" y="96" width="72" height="26" rx="4"/>
<text class="s mono" x="274" y="114" text-anchor="middle">B-LOC</text>
<rect class="bxo" x="312" y="96" width="72" height="26" rx="4"/>
<text class="s mono" x="348" y="114" text-anchor="middle">I-LOC</text>
<rect class="bxo" x="386" y="96" width="72" height="26" rx="4"/>
<text class="s mono" x="422" y="114" text-anchor="middle">I-LOC</text>
<text class="s mono m" x="82" y="150" text-anchor="end">IOB2</text>
<rect class="bxa" x="90" y="132" width="72" height="26" rx="4"/>
<text class="s mono" x="126" y="150" text-anchor="middle">B-LOC</text>
<rect class="bxa" x="164" y="132" width="72" height="26" rx="4"/>
<text class="s mono" x="200" y="150" text-anchor="middle">I-LOC</text>
<rect class="bxo" x="238" y="132" width="72" height="26" rx="4"/>
<text class="s mono" x="274" y="150" text-anchor="middle">B-LOC</text>
<rect class="bxo" x="312" y="132" width="72" height="26" rx="4"/>
<text class="s mono" x="348" y="150" text-anchor="middle">I-LOC</text>
<rect class="bxo" x="386" y="132" width="72" height="26" rx="4"/>
<text class="s mono" x="422" y="150" text-anchor="middle">I-LOC</text>
<text class="s mono m" x="82" y="186" text-anchor="end">BIOES</text>
<rect class="bxa" x="90" y="168" width="72" height="26" rx="4"/>
<text class="s mono" x="126" y="186" text-anchor="middle">B-LOC</text>
<rect class="bxa" x="164" y="168" width="72" height="26" rx="4"/>
<text class="s mono" x="200" y="186" text-anchor="middle">E-LOC</text>
<rect class="bxo" x="238" y="168" width="72" height="26" rx="4"/>
<text class="s mono" x="274" y="186" text-anchor="middle">B-LOC</text>
<rect class="bxo" x="312" y="168" width="72" height="26" rx="4"/>
<text class="s mono" x="348" y="186" text-anchor="middle">I-LOC</text>
<rect class="bxo" x="386" y="168" width="72" height="26" rx="4"/>
<text class="s mono" x="422" y="186" text-anchor="middle">E-LOC</text>
<text class="s mono m" x="82" y="222" text-anchor="end">BILOU</text>
<rect class="bxa" x="90" y="204" width="72" height="26" rx="4"/>
<text class="s mono" x="126" y="222" text-anchor="middle">B-LOC</text>
<rect class="bxa" x="164" y="204" width="72" height="26" rx="4"/>
<text class="s mono" x="200" y="222" text-anchor="middle">L-LOC</text>
<rect class="bxo" x="238" y="204" width="72" height="26" rx="4"/>
<text class="s mono" x="274" y="222" text-anchor="middle">B-LOC</text>
<rect class="bxo" x="312" y="204" width="72" height="26" rx="4"/>
<text class="s mono" x="348" y="222" text-anchor="middle">I-LOC</text>
<rect class="bxo" x="386" y="204" width="72" height="26" rx="4"/>
<text class="s mono" x="422" y="222" text-anchor="middle">L-LOC</text>
<text class="s m" x="20" y="256">blue = first location, green = second location.</text>
<text class="s m" x="20" y="276">IOB1 puts B only between touching chunks; IOB2 puts B at every start.</text>
<text class="s m" x="20" y="296">Only IO loses the boundary: two locations become one.</text>
</svg>
<figcaption>Every scheme is a different code for the same two spans. Plain IO cannot tell two touching locations apart; BIOES and BILOU also mark where a chunk ends.</figcaption>
</figure>

Tag counts follow directly: BIO has `2K + 1` tags (B and I per type, plus O); BIOES and BILOU have `4K + 1` (B, I, E, S or B, I, L, U, plus O). For the four CoNLL-2003 types that is 9 versus 17. More tags means more parameters and more sparse transitions, which is why Ratinov and Roth's "small increase in parameters" matters: they found it worth it.

### Why B exists

With only `I`/`O`, two entities of the same type that touch become one. `B` says "start a new one here". The case is rare but real: in the CoNLL-2003 English training data (23,499 entities) only 13 places have a `B-X` immediately after an `I-X` of the same type. Without `B`, those 13 pairs would silently merge. Different types do not need `B` to separate them because the type letter changes, but the scheme still uses it.

The book's example (`I ordered a phone case from Austin, TX`) shows the same idea with `[phone case]PROD` and `[Austin, TX]LOC`.

### IOB1 vs IOB2 in practice

Both encode the same spans; they disagree on which tokens get `B`:

- IOB1: `B` only when a chunk directly follows another chunk (any type). A sentence-initial chunk starts with `I`.
- IOB2: `B` at every chunk start.

CoNLL-2003's official description and example are IOB1 (`U.N. ... I-ORG` at the start). Many redistributions normalize to IOB2 because IOB2 is easier to decode and is what most modern tokenizers/models assume. Tjong Kim Sang and Veenstra's chunking experiment actually favored IOB1; the CoNLL-2000 note about `I-X` after `O` shows how people coped with the ambiguity. The practical rule: **check the scheme before you decode or score**. seqeval makes you choose (`IOB1`, `IOB2`, `IOE1`, `IOE2`, `IOBES`, `BILOU`).

## From tags to spans

Decoding is a small state machine. A span starts at `B-X` or at an `I-X` that does not continue the current `X`; it ends when the type changes or an `O` arrives. The sentinel `O` appended at the end closes the last span:

```python
def spans(tags):                       # BIO tags -> (start, end, type)
    out, start, cur = [], 0, None
    for i, tag in enumerate(tags + ["O"]):
        typ = tag[2:] if tag != "O" else None
        if tag.startswith("B") or typ != cur:
            if cur: out.append((start, i, cur))
            start, cur = i, typ
    return out

print(spans(["B-PER", "I-PER", "O", "B-LOC", "I-LOC"]))
# [(0, 2, 'PER'), (3, 5, 'LOC')]
```

This is deliberately forgiving: an `I-X` after `O` (an invalid sequence) starts a new span instead of being dropped, which is the CoNLL-2000 resolution. seqeval's `get_entities()` does the same thing with an explicit `end_of_chunk()` that knows `B/I/E/S` and type changes.

### Invalid sequences and transition constraints

Not every tag-to-tag move is legal. For BIO:

| previous | next | legal? |
|---|---|---|
| O | O | yes |
| O | B-X | yes |
| O | I-X | **no** — an entity cannot continue something that never started |
| B-X | I-X | yes |
| B-X | B-Y | yes |
| B-X | O | yes |
| I-X | I-X | yes |
| I-X | B-Y | yes |
| I-X | O | yes |
| B-Y or I-Y | I-X (X ≠ Y) | **no** — type mismatch |

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A three by three table of tag transitions. Rows are the previous tag O, B-X, I-X; columns are the next tag. Only O to I-X is marked invalid when types are ignored; with types, B-Y to I-X and I-Y to I-X are also invalid when X differs from Y.">
<text class="h" x="20" y="22">Which transitions are legal?</text>
<text class="s m" x="150" y="48" text-anchor="middle">next O</text>
<text class="s m" x="250" y="48" text-anchor="middle">next B-X</text>
<text class="s m" x="350" y="48" text-anchor="middle">next I-X</text>
<text class="s m" x="120" y="82" text-anchor="end">prev O</text>
<rect class="bxo" x="105" y="60" width="90" height="42" rx="4"/>
<text class="s ok" x="150" y="86" text-anchor="middle">ok</text>
<rect class="bxo" x="205" y="60" width="90" height="42" rx="4"/>
<text class="s ok" x="250" y="86" text-anchor="middle">ok</text>
<rect class="bxw" x="305" y="60" width="90" height="42" rx="4"/>
<text class="s wa" x="350" y="86" text-anchor="middle">no</text>
<text class="s m" x="120" y="132" text-anchor="end">prev B-X</text>
<rect class="bxo" x="105" y="110" width="90" height="42" rx="4"/>
<text class="s ok" x="150" y="136" text-anchor="middle">ok</text>
<rect class="bxo" x="205" y="110" width="90" height="42" rx="4"/>
<text class="s ok" x="250" y="136" text-anchor="middle">ok</text>
<rect class="bxo" x="305" y="110" width="90" height="42" rx="4"/>
<text class="s ok" x="350" y="136" text-anchor="middle">ok</text>
<text class="s m" x="120" y="182" text-anchor="end">prev I-X</text>
<rect class="bxo" x="105" y="160" width="90" height="42" rx="4"/>
<text class="s ok" x="150" y="186" text-anchor="middle">ok</text>
<rect class="bxo" x="205" y="160" width="90" height="42" rx="4"/>
<text class="s ok" x="250" y="186" text-anchor="middle">ok</text>
<rect class="bxo" x="305" y="160" width="90" height="42" rx="4"/>
<text class="s ok" x="350" y="186" text-anchor="middle">ok</text>
<text class="s m" x="20" y="232">Ignoring types, only O to I-X is impossible.</text>
<text class="s m" x="20" y="252">With types, B-Y to I-X (and I-Y to I-X) is also invalid when X is not Y.</text>
<text class="s m" x="20" y="272">A CRF learns these transitions; a softmax per token does not enforce them.</text>
</svg>
<figcaption>BIO's legal moves are a tiny automaton. A CRF can score whole legal sequences; independent per-token softmaxes can emit impossible ones.</figcaption>
</figure>

A CRF puts a learned score on every transition and runs Viterbi over the lattice, so illegal sequences get zero (or very low) probability. Lample et al. say it in one line: `I-PER` cannot follow `B-LOC`. A plain per-token classifier has no such guarantee; the usual fixes are constrained decoding (mask illegal transitions) or post-processing (treat `I-X` as `B-X` when it cannot continue).

## Evaluation

The standard metric is **entity-level exact-match F1**, micro-averaged over types:

- A prediction is a **true positive** only if its start, end and type all match a gold entity.
- A predicted span that overlaps but does not match is a **false positive**; the gold span is also a **false negative**.
- Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = harmonic mean.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Gold spans are Barack Obama as person and New York as location. Predicted spans are Barack Obama as person, New as location and York as location. That is one true positive, two false positives and one false negative, giving precision 0.33, recall 0.50 and F1 0.40, even though every token has the right type.">
<text class="h" x="20" y="22">Exact match, not token overlap</text>
<text class="s m" x="20" y="46">gold</text>
<path class="lo" d="M100,38 V30 H260 V38"/>
<text class="s ok" x="180" y="26" text-anchor="middle">PER</text>
<path class="lo" d="M268,38 V30 H428 V38"/>
<text class="s ok" x="348" y="26" text-anchor="middle">LOC</text>
<rect class="bx" x="100" y="46" width="80" height="28" rx="4"/>
<text class="s mono" x="140" y="64" text-anchor="middle">Barack</text>
<rect class="bx" x="184" y="46" width="76" height="28" rx="4"/>
<text class="s mono" x="222" y="64" text-anchor="middle">Obama</text>
<rect class="bx" x="268" y="46" width="76" height="28" rx="4"/>
<text class="s mono" x="306" y="64" text-anchor="middle">New</text>
<rect class="bx" x="348" y="46" width="80" height="28" rx="4"/>
<text class="s mono" x="388" y="64" text-anchor="middle">York</text>
<text class="s m" x="20" y="146">pred</text>
<path class="la" d="M100,138 V130 H260 V138"/>
<text class="s ac" x="180" y="126" text-anchor="middle">PER</text>
<path class="la" d="M268,138 V130 H344 V138"/>
<text class="s ac" x="306" y="126" text-anchor="middle">LOC</text>
<path class="la" d="M348,138 V130 H428 V138"/>
<text class="s ac" x="388" y="126" text-anchor="middle">LOC</text>
<rect class="bxa" x="100" y="146" width="80" height="28" rx="4"/>
<text class="s mono" x="140" y="164" text-anchor="middle">Barack</text>
<rect class="bxa" x="184" y="146" width="76" height="28" rx="4"/>
<text class="s mono" x="222" y="164" text-anchor="middle">Obama</text>
<rect class="bxa" x="268" y="146" width="76" height="28" rx="4"/>
<text class="s mono" x="306" y="164" text-anchor="middle">New</text>
<rect class="bxa" x="348" y="146" width="80" height="28" rx="4"/>
<text class="s mono" x="388" y="164" text-anchor="middle">York</text>
<text class="s ok" x="180" y="206" text-anchor="middle">TP: exact span + type</text>
<text class="s wa" x="306" y="206" text-anchor="middle">FP: two pieces</text>
<text class="s wa" x="388" y="206" text-anchor="middle">FN: one gold span</text>
<text class="s mono" x="20" y="244">TP = 1   FP = 2   FN = 1</text>
<text class="s mono" x="20" y="264">P = 1/3 = 0.33   R = 1/2 = 0.50   F1 = 0.40</text>
<text class="s m" x="20" y="288">Every token is typed correctly, yet the second entity earns nothing.</text>
</svg>
<figcaption>A split entity is one false positive and one false negative. Exact-match F1 gives no partial credit for "almost right".</figcaption>
</figure>

Variants of the metric:

- **MUC-style**: score TYPE and TEXT separately, with partial credit. With two overlaps the span counts once for type and once for text.
- **Exact match** (CoNLL/IREX): the standard NER number, micro F1. Pessimistic but comparable.
- **Partial / type-only**: seqeval's `mode` (None = conlleval-compatible, `strict` = strictly), and ACE's parameterized weights. Useful when boundaries are genuinely fuzzy (e.g. "John Smith, M.D.").
- **Surface F1** (WNUT): count each distinct `(surface form, type)` once, so frequent entities do not dominate.
- **Token accuracy**: do not use it. 83.28% of the CoNLL-2003 English training tokens are `O`, so a model that always says `O` scores 83% and finds nothing.

Micro vs macro averaging also matters: micro pools all types, macro averages per-type F1 and gives the rare types (MISC, or a rare biomedical type) the same weight as the frequent ones. `seqeval` defaults to micro.

## Model lineage (short version; topic 309 goes deeper)

- **Rule-based and gazetteers** (early 1990s; MUC-6 1996): dictionary lookup + hand rules.
- **Generative sequence models**: HMM over word/observation emissions and tag transitions; Viterbi decoding. Strong baseline, but the observation independence assumptions are limiting.
- **Discriminative sequence models**: maximum entropy Markov models, then CRFs (2001), which model `p(y | x)` globally and can use overlapping features.
- **Neural sequence tagging**: BiLSTM-CRF (2015-16) replaced hand features with character/word embeddings; the CRF kept the tag grammar.
- **Pre-trained transformers**: BERT (2018) fine-tuned with a token-classification head (first subword only), 92.4/92.8 F1 on CoNLL-2003; SpanBERT-style pre-training targets span representations.
- **Span-based and structured models**: score start/end pairs or all candidate spans; handles nesting and overlap.
- **LLM-era**: instruction-tuned and distilled models do open-type NER from a prompt (UniversalNER: 43 datasets, 9 domains, +7-9 F1 over ChatGPT on average); compact span matchers such as GLiNER aim for zero-shot type sets at a fraction of the cost.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A timeline of NER models: MUC-6 in 1996, CRF in 2001, CoNLL-2003, BiLSTM-CRF in 2015, BERT in 2018, and LLM zero-shot NER in 2023. Each node alternates above and below the line.">
<text class="h" x="20" y="22">From rules to prompts</text>
<defs><marker id="t308ta" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M30,120 H450" marker-end="url(#t308ta)"/>
<circle class="fa" cx="60" cy="120" r="4"/>
<path class="gr" d="M60,120 V90"/>
<text class="s mono" x="60" y="80" text-anchor="middle">1996</text>
<text class="s" x="60" y="64" text-anchor="middle">MUC-6</text>
<circle class="fa" cx="138" cy="120" r="4"/>
<path class="gr" d="M138,120 V150"/>
<text class="s mono" x="138" y="166" text-anchor="middle">2001</text>
<text class="s" x="138" y="182" text-anchor="middle">CRF</text>
<circle class="fa" cx="216" cy="120" r="4"/>
<path class="gr" d="M216,120 V90"/>
<text class="s mono" x="216" y="80" text-anchor="middle">2003</text>
<text class="s" x="216" y="64" text-anchor="middle">CoNLL-2003</text>
<circle class="fa" cx="294" cy="120" r="4"/>
<path class="gr" d="M294,120 V150"/>
<text class="s mono" x="294" y="166" text-anchor="middle">2015</text>
<text class="s" x="294" y="182" text-anchor="middle">BiLSTM-CRF</text>
<circle class="fa" cx="372" cy="120" r="4"/>
<path class="gr" d="M372,120 V90"/>
<text class="s mono" x="372" y="80" text-anchor="middle">2018</text>
<text class="s" x="372" y="64" text-anchor="middle">BERT</text>
<circle class="fa" cx="440" cy="120" r="4"/>
<path class="gr" d="M440,120 V150"/>
<text class="s mono" x="440" y="166" text-anchor="middle">2023+</text>
<text class="s" x="440" y="182" text-anchor="middle">LLM NER</text>
<text class="s m" x="20" y="224">Each step keeps the same output shape: a span plus a type.</text>
</svg>
<figcaption>The models changed; the task did not. BIO survived every transition because it is a compact, model-agnostic encoding of spans.</figcaption>
</figure>

## Datasets

| Dataset | Domain | Types | Why it matters |
|---|---|---|---|
| CoNLL-2003 English | Reuters news | 4 (PER, LOC, ORG, MISC) | The standard benchmark; IOB1; 203,621 train tokens |
| OntoNotes 5 / CoNLL-2012 | News, web, broadcast, magazine, conversational | 18 | Bigger type set, more genres |
| WNUT-17 | Tweets, StackExchange, YouTube | 6 | Emerging/rare entities, noisy text, surface F1 |
| GENIA / biomedical shared tasks | Biomedical papers | cell line, cell type, protein, DNA, RNA | Domain-specific boundaries are much harder |
| UniversalNER benchmark | 43 datasets, 9 domains | open | Tests arbitrary types, not a fixed label set |

## Practical pitfalls

1. **Subword alignment.** Modern tokenizers split words. Keep one label per word: label the first subword, set the rest (and special tokens) to `-100`. Use `word_ids()` and never guess offsets.
2. **Scheme mismatch.** IOB1 vs IOB2 vs BILOU changes both decoding and scoring. Decide once, convert explicitly, and record it with the data.
3. **Invalid sequences.** `I-X` after `O` or after `B-Y` is impossible by the definition, but a per-token classifier will happily predict it. Use a CRF/constrained decoder or repair the sequence.
4. **Exact match is unforgiving.** A one-token boundary error costs one FP and one FN. Check partial-match scores and a few examples before calling a model bad.
5. **Class imbalance.** `O` dominates; accuracy is useless. Report per-type P/R/F1 and micro/macro.
6. **Annotation guidelines are the real label set.** "Is 'New York' one LOC or two?", "is a university ORG or LOC?", "does the punctuation belong to the name?" Different corpora disagree; the model learns the guideline, not the "truth".
7. **Domain shift.** CoNLL-2003's test set is a different time period from its training set; WNUT-17 deliberately makes test entities novel. A model can drop a lot in-domain → out-of-domain.
8. **Nesting and overlap.** BIO gives one tag per token, so `[Bank of America]ORG` cannot also expose `[America]LOC`. If nesting matters, use span-based or multi-label approaches.
9. **Tokenization dependence.** The same entity is one token in one tokenizer and five in another; the tag sequence is not tokenizer-independent.
10. **Tags are not spans.** Always decode to `(start, end, type)` before comparing systems; tag-level accuracy hides boundary errors.

## Sources

- Ramshaw & Marcus 1995, Text Chunking Using Transformation-Based Learning: https://aclanthology.org/W95-0107/
- Tjong Kim Sang & Veenstra 1999, Representing Text Chunks: https://aclanthology.org/E99-1023/
- Tjong Kim Sang & Buchholz 2000, CoNLL-2000 Chunking: https://aclanthology.org/W00-0726/
- Tjong Kim Sang & De Meulder 2003, CoNLL-2003 NER: https://aclanthology.org/W03-0419/
- Lafferty, McCallum & Pereira 2001, Conditional Random Fields: https://repository.upenn.edu/cis_papers/159/
- Sutton & McCallum, An Introduction to CRFs for Relational Learning: https://people.cs.umass.edu/~mccallum/papers/crf-tutorial.pdf
- Nadeau & Sekine 2007, A Survey of NERC: https://nlp.cs.nyu.edu/sekine/papers/li07.pdf
- Ratinov & Roth 2009, Design Challenges and Misconceptions in NER: https://aclanthology.org/W09-1119/
- Huang, Xu & Yu 2015, Bidirectional LSTM-CRF: https://arxiv.org/abs/1508.01991
- Lample et al. 2016, Neural Architectures for NER: https://arxiv.org/abs/1603.01360
- Devlin et al. 2019, BERT: https://arxiv.org/abs/1810.04805
- Pradhan et al. 2013, Towards Robust Linguistic Analysis using OntoNotes: https://aclanthology.org/W13-3516/
- Derczynski et al. 2017, WNUT2017: https://aclanthology.org/W17-4418/
- Zhou et al. 2024, UniversalNER: https://arxiv.org/abs/2308.03279
- Zaratiana et al. 2024, GLiNER: https://arxiv.org/abs/2311.08526
- seqeval: https://github.com/chakki-works/seqeval
- Hugging Face token classification docs: https://huggingface.co/docs/transformers/tasks/token_classification
- spaCy linguistic features: https://spacy.io/usage/linguistic-features#named-entities
- Wikipedia, IOB tagging: https://en.wikipedia.org/wiki/IOB_tagging
- Wikipedia, Named-entity recognition: https://en.wikipedia.org/wiki/Named-entity_recognition
