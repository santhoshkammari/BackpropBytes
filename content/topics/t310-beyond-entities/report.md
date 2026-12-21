# t310 — Beyond entities

**Part:** 08 NLP & Applications > Sequence Labeling and Information Extraction
**Status:** done
**Started:** 2026-12-22
**Method:** Start from the part's long reads (the NLP task landscape, embeddings and tokenization), then read primary papers and surveys for each sub-task. Cross-check every number in two places before it goes in.

## What we are looking at

Named entity recognition answers "which words are names?". The rest of information extraction asks what those names *do*:

- **Coreference** — do two mentions talk about the same thing?
- **Relation extraction** — how are two entities connected?
- **Event extraction** — what happened, who did it, to whom, when, where?
- **Open information extraction** — what facts are stated, with no schema fixed in advance?
- **Unstructured text extraction** — how do we get any of this out of real PDFs, scans, emails and forms?

The five belong together because they share one output: a structured record built from free text. NER gives the record its atoms; the rest gives it links.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="One sentence, four layers. Entities: Acme and Beta as organizations, Tuesday as a date, two billion dollars as money. Relations: Acme acquired Beta. Event: trigger bought, type Acquisition, with buyer, target, price and time roles. Record: a validated JSON object with the same fields.">
<defs><marker id="p310r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One sentence, four layers</text>
<text class="s mono m" x="20" y="46">"On Tuesday, Acme bought Beta for $2B."</text>
<rect class="bx" x="20" y="60" width="440" height="56" rx="5"/>
<text class="s m" x="30" y="78">1. entities (NER)</text>
<rect class="bxa" x="30" y="86" width="86" height="22" rx="3"/><text class="s mono" x="73" y="101.5" text-anchor="middle">Acme:ORG</text>
<rect class="bxa" x="124" y="86" width="86" height="22" rx="3"/><text class="s mono" x="167" y="101.5" text-anchor="middle">Beta:ORG</text>
<rect class="bx" x="218" y="86" width="94" height="22" rx="3"/><text class="s mono" x="265" y="101.5" text-anchor="middle">Tuesday:DATE</text>
<rect class="bx" x="320" y="86" width="90" height="22" rx="3"/><text class="s mono" x="365" y="101.5" text-anchor="middle">$2B:MONEY</text>
<path class="la" d="M240,116 V134" marker-end="url(#p310r1a)"/>
<rect class="bx" x="20" y="136" width="440" height="56" rx="5"/>
<text class="s m" x="30" y="154">2. relations (RE)</text>
<text class="s mono" x="30" y="176">(Acme, acquired, Beta)   (Beta, acquired_by, Acme)</text>
<path class="la" d="M240,192 V210" marker-end="url(#p310r1a)"/>
<rect class="bxa" x="20" y="212" width="440" height="80" rx="5"/>
<text class="s m" x="30" y="230">3. event (EE): trigger + type + roles</text>
<text class="s mono" x="30" y="252">trigger "bought"  →  type: Acquisition</text>
<text class="s mono" x="30" y="272">Buyer=Acme  Target=Beta  Price=$2B  Time=Tuesday</text>
<path class="la" d="M240,292 V310" marker-end="url(#p310r1a)"/>
<rect class="bxo" x="20" y="312" width="440" height="76" rx="5"/>
<text class="s m" x="30" y="330">4. record (validated JSON)</text>
<text class="s mono" x="30" y="350">{"type":"Acquisition","trigger":"bought",</text>
<text class="s mono" x="30" y="368"> "buyer":"Acme","target":"Beta","price":"$2B",</text>
<text class="s mono" x="30" y="384"> "time":"Tuesday","evidence":["p1:o12-o19"]}</text>
</svg>
<figcaption>Each layer reuses the layer above: relations need entities, events need relations and roles, the record needs everything with provenance.</figcaption>
</figure>

## The shape of the problem

| Task | Input | Output | Question it answers |
| --- | --- | --- | --- |
| NER | text | spans + type | who and what is mentioned? |
| Coreference | text + mentions | clusters of mentions | which mentions are the same entity? |
| Relation extraction | text + entities | (head, relation, tail) | how are they connected? |
| Event extraction | text | trigger + type + argument roles | what happened? |
| Open IE | text | (arg1, relation, arg2), n-ary | what is stated, without a schema? |
| Document extraction | PDF/scan/email | schema-bound record + provenance | what is in this document? |

The first is token classification, the middle three are structure prediction over spans, and the last is a system: layout, OCR, extraction, validation and review.

## 1. Coreference Resolution — the glue of document understanding

Coreference is the task of deciding which mentions in a document refer to the same entity: "Ada Lovelace", "she" and "the mathematician" might all point at one person. The output is a set of clusters, not a label per token.

It is the glue because almost every downstream task needs it:

- A question answering system must know that "he" in paragraph 3 is the subject of paragraph 1.
- A summarizer that misses a chain repeats the same entity under different names.
- A knowledge graph that does not merge mentions gets one node per surface form.
- Machine translation needs the antecedent to pick gender in languages that mark it.

A study of research-paper coreference made the value concrete: adding coreference improved the quality of the populated knowledge graph by 21.8 F1 points (63.5 vs 41.7 without it). See Brack et al. (2021).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Three coreference chains. E1 holds Ada, She and the mathematician. E2 holds Babbage and He. E3 holds the program and it. Each box is one entity, and the mentions inside it are linked in order.">
<defs><marker id="p310r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p310r2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Chains, not pairs</text>
<rect class="bxa" x="20" y="44" width="440" height="56" rx="5"/>
<text class="s mono ac" x="32" y="62">E1</text>
<rect class="bx" x="60" y="70" width="70" height="22" rx="3"/><text class="s mono" x="95" y="85.5" text-anchor="middle">Ada</text>
<rect class="bx" x="160" y="70" width="70" height="22" rx="3"/><text class="s mono" x="195" y="85.5" text-anchor="middle">She</text>
<rect class="bx" x="260" y="70" width="150" height="22" rx="3"/><text class="s mono" x="335" y="85.5" text-anchor="middle">the mathematician</text>
<path class="la" d="M130,81 H158" marker-end="url(#p310r2a)"/>
<path class="la" d="M230,81 H258" marker-end="url(#p310r2a)"/>
<rect class="bxo" x="20" y="116" width="440" height="56" rx="5"/>
<text class="s mono ok" x="32" y="134">E2</text>
<rect class="bx" x="60" y="142" width="90" height="22" rx="3"/><text class="s mono" x="105" y="157.5" text-anchor="middle">Babbage</text>
<rect class="bx" x="190" y="142" width="70" height="22" rx="3"/><text class="s mono" x="225" y="157.5" text-anchor="middle">He</text>
<path class="lo" d="M150,153 H188" marker-end="url(#p310r2b)"/>
<rect class="bx" x="20" y="188" width="440" height="56" rx="5"/>
<text class="s mono m" x="32" y="206">E3</text>
<rect class="bx" x="60" y="214" width="110" height="22" rx="3"/><text class="s mono" x="115" y="229.5" text-anchor="middle">the program</text>
<rect class="bx" x="210" y="214" width="60" height="22" rx="3"/><text class="s mono" x="240" y="229.5" text-anchor="middle">it</text>
<path class="ln" d="M170,225 H208" marker-end="url(#p310r2a)"/>
<text class="s m" x="20" y="268">Pairwise decisions can contradict; scoring whole chains keeps them consistent.</text>
</svg>
<figcaption>Coreference is clustering: each box is one entity, and the mentions inside it are alternative names for it.</figcaption>
</figure>

### The three families of approaches

**Rule-based and syntactic (Hobbs 1978, Lappin & Leass 1994).** Hobbs' algorithm walks the parse tree: start at the pronoun, climb to the first noun phrase or sentence, then search that subtree left to right for a noun phrase that agrees in gender and number. If nothing matches, keep climbing. Lappin and Leass replaced the tree walk with a salience score: recency, grammatical role, repetition and lexical class are weighted, and the highest-scoring compatible antecedent wins. Both are interpretable and still make a decent baseline for pronouns.

**Mention-pair and mention-ranking (Soon, Ng & Lim 2001; Clark & Manning 2016).** Soon et al. turned coreference into classification: for each mention, decide for every earlier mention whether they are coreferent, using features such as distance, string match, apposition, number and gender. A best-first clustering step turns pairwise decisions into clusters. This was the standard for a decade. The weakness is that pairwise decisions are local: two mentions can each look compatible with "the teacher" while disagreeing with each other.

**Entity-based and span-ranking (Haghighi & Klein 2009; Lee et al. 2017).** Entity-based models score whole clusters, not pairs. Lee et al. made it end-to-end: consider every span as a potential mention, score each span against every earlier span as its antecedent (or none), and prune spans aggressively. It uses no syntactic parser and no hand-built mention detector. On CoNLL-2012 it reached 67.2 average F1 with a single model (68.8 with an ensemble), 1.5 F1 above the previous best. Two years later BERT-large added 3.9 F1 on OntoNotes and 11.5 F1 on GAP, and SpanBERT reached 79.6 F1 on OntoNotes. Word-level variants then cut the link space from O(n⁴) to O(n²).

The current split is between fine-tuned encoders (still the accuracy default when labels exist) and prompting a large language model. Prompt-based coreference can beat unsupervised systems, but it depends heavily on a good mention detector; instruction-tuned models generalize across domains and time periods, yet small amounts of annotation still favor fine-tuning (Xia et al. 2023).

### Data and metrics

- **OntoNotes 5.0 / CoNLL-2012** is the standard benchmark: news, web, conversation, with entity clusters.
- **GAP** (8,908 ambiguous pronoun–name pairs) is gender-balanced; the best baseline in the paper was 66.9 F1.
- **Winograd Schema Challenge** (273 hand-written pronoun problems) and **WinoGrande** (44k problems) test world knowledge. WinoGrande's best methods reach 59.4–79.1% against human 94.0%.
- **LitBank** (fiction), **CorefUD** (multilingual), **ECB+** (cross-document events) cover other domains.

There is no single metric because clusters can be wrong in different ways. **MUC** scores links, **B³** scores mentions, **CEAF** scores entities; the CoNLL F1 is their average. A system can look good on one and bad on another, which is why all three are reported.

### What still breaks

Winograd-style items need world knowledge, not grammar. Gender and number cues carry social bias (the GAP paper was built partly because systems favored masculine entities). Long documents, singletons, and pleonastic "it" ("it is raining") remain hard. And because a coreference model sits after NER, every mention-boundary error propagates.

**Primary sources:** Hobbs (1978), *Resolving pronoun references*, Lingua, doi:10.1016/0024-3841(78)90006-2 · Lappin & Leass (1994), *An algorithm for pronominal anaphora resolution*, Computational Linguistics · Soon, Ng & Lim (2001), *A machine learning approach to coreference resolution of noun phrases*, Computational Linguistics, doi:10.1162/089120101753342653 · Vilain et al. (1995), MUC scoring, doi:10.3115/1072399.1072405 · Bagga & Baldwin (1998), *Algorithms for scoring coreference chains*, LREC · Luo (2005), *On coreference resolution performance metrics*, doi:10.3115/1220575.1220579 · Haghighi & Klein (2009), *Unsupervised coreference resolution in a nonparametric Bayesian model*, ACL · Clark & Manning (2016), doi:10.18653/v1/P16-1061 · Lee et al. (2017), *End-to-end neural coreference resolution*, doi:10.18653/v1/D17-1018, arXiv:1707.07045 · Joshi et al. (2019), *BERT for coreference resolution*, doi:10.18653/v1/D19-1588, arXiv:1908.09091 · Joshi et al. (2020), *SpanBERT*, arXiv:1907.10529 · Dobrovolskii (2021), *Word-level coreference resolution*, arXiv:2109.04127 · Xia et al. (2023), *Are large language models robust coreference resolvers?*, arXiv:2305.14489 · Webster et al. (2018), *Mind the GAP*, arXiv:1810.05201 · Sakaguchi et al. (2020), *WinoGrande*, arXiv:1907.10641 · Brack et al. (2021), *Coreference resolution in research papers*, arXiv:2101.00884.

## 2. Relation Extraction — building knowledge from text

Relation extraction takes two entities and decides how they are related: `(Acme, founded_by, ...)`, `(Ada, worked_at, ...)`. There are three settings:

1. **Relation classification** — the entities are given, classify the relation (SemEval-2010 Task 8, TACRED).
2. **Joint entity and relation extraction** — find the entities and relations together, usually to avoid error propagation.
3. **Document-level relation extraction** — entities and relations can span sentences and paragraphs (DocRED).

The output feeds knowledge graphs, question answering, search and compliance checks.

### Lineage

**Patterns and bootstrapping.** Hearst (1992) showed that lexico-syntactic patterns such as "X such as Y" or "Y and other X" discover hyponyms from a corpus without a parser. Agichtein and Gravano's Snowball (2000) bootstrapped patterns from a few seeds, then scored new tuples with a confidence estimate. Patterns are precise for the domain they were written for and brittle outside it.

**Feature and kernel methods.** Zelenko et al. (2002) used shallow parse trees and convolution kernels over the sequence between two entities, avoiding a full feature vector. Kernel methods worked but needed a parser and were slow on large corpora.

**Distant supervision.** Mintz et al. (2009) aligned a knowledge base (Freebase) with text: if two entities are related in the KB, every sentence containing both is treated as a positive example. This created training data at web scale, at the price of noisy labels. Riedel et al. (2010) reframed it as multi-instance learning: a bag of sentences for an entity pair is positive if at least one sentence expresses the relation, so the model can learn which instance to trust.

**Neural encoders.** Zeng et al. (2014) used a CNN over word embeddings and position features. Lin et al. (2016) added selective attention over the bag's instances (PCNN), letting the model focus on the sentence that actually expresses the relation. Pre-trained encoders then improved the representation: Soares et al. (2019) "matched the blanks" by pretending entity markers were blanks during pre-training, which transfers well to relation classification.

**Document-level and generative.** DocRED (2019) made the document the unit: multiple entities, coreferent mentions, relations inferred across sentences. Later work added graph encoders and, more recently, LLM-based extraction with prompts and constrained output.

### Data and metrics

- **SemEval-2010 Task 8**: nine relation types plus "Other", nominal pairs in sentences; 28 systems from 10 teams entered.
- **TACRED**: 119,474 crowd-labeled examples over TAC KBP relations (Zhang et al. 2017). It is large and noisy enough that later papers found label errors and re-annotated splits.
- **DocRED**: 5,053 documents, 132,375 entities, 56,354 relational facts, 96 relation types, built from Wikipedia and Wikidata; annotation was later checked for false negatives.
- **FewRel / NYT** cover few-shot and distantly supervised settings.

The usual metric is micro-F1 over relation labels, with `no_relation` excluded. Precision at high recall matters in production, because a knowledge graph accumulates errors.

### What still breaks

The hard part is not the classifier, it is the label. Distant supervision over-generates positives. DocRED-style annotations miss valid facts (false negatives). Overlapping entities and relations, implicit relations ("the acquisition angered staff"), direction, and negation all trip models. A model that always predicts the majority relation can look strong on an imbalanced split, so per-relation recall is worth checking.

**Primary sources:** Hearst (1992), *Automatic acquisition of hyponyms from large text corpora*, doi:10.3115/992133.992154 · Agichtein & Gravano (2000), *Snowball*, SIGMOD · Zelenko et al. (2002), *Kernel methods for relation extraction*, doi:10.3115/1118693.1118703 · Mintz et al. (2009), *Distant supervision for relation extraction without labeled data*, doi:10.3115/1690219.1690287 · Riedel et al. (2010), *Modeling relations and their mentions without labeled text*, ECML PKDD · Zeng et al. (2014), *Relation classification via convolutional deep neural network*, COLING · Lin et al. (2016), *Neural relation extraction with selective attention over instances*, doi:10.18653/v1/P16-1200 · Zhang et al. (2017), *Position-aware attention and supervised data improve slot filling* (TACRED), doi:10.18653/v1/D17-1004 · Soares et al. (2019), *Matching the blanks*, doi:10.18653/v1/P19-1279 · Yao et al. (2019), *DocRED*, arXiv:1906.06127 · Hendrickx et al. (2009), *SemEval-2010 Task 8*, doi:10.3115/1621969.1621986, arXiv:1911.10422 · Han et al. (2018), *FewRel*, EMNLP · Hsu et al. (2022), *Revisiting DocRED*, arXiv:2205.12696 · Li et al. (2024), *AutoRE*, arXiv:2403.14888 · Xu et al. (2023), *Few-shot relation extraction with LLMs*, arXiv:2305.01555 · Pawar et al. (2017), *Relation extraction: a survey*, arXiv:1712.05191.

## 3. Event extraction

An event is a structured happening: a **trigger** word that evokes it, an **event type/subtype**, and **arguments** filling roles. In "On Tuesday, Acme bought Beta for $2B", the trigger is "bought", the type is an acquisition, and the roles are Buyer, Target, Price and Time.

Event extraction is the bridge from "who is mentioned" to "what happened". It powers news monitoring, financial alerts, intelligence analysis, biomedical pathway extraction and incident logs.

### Lineage

- **Template filling (MUC-6/MUC-7, 1990s).** Fixed scenarios, hand-built templates, rule-based systems. MUC introduced the precision/recall evaluation that still shapes the field.
- **ACE and the pipeline (2000s).** ACE 2005 (LDC2006T06) defined an event ontology with types, subtypes, triggers and argument roles. Ahn (2006) described the standard pipeline: trigger classification, then argument classification, with separate classifiers.
- **Joint models.** Li et al. (2013) used structured prediction with global features so trigger and argument decisions constrain each other. Nguyen et al. (2016) replaced the hand-built features with a recurrent network and joint inference over the event structure.
- **Document-level.** Arguments often sit in other sentences, and one document can hold several events. DAG-based and relation-aware models (RAAT, 2022) and human-reading-style models (HRE, 2022) were built to handle exactly those two problems: argument scattering and multiple events.
- **QA and generation.** Du & Cardie (2020) recast argument extraction as question answering ("Who was the buyer?"), which extracts arguments end-to-end and generalizes to roles unseen in training. Text2Event (2021) generated the event record as a structure with constrained decoding instead of predicting many independent labels.
- **LLMs.** Prompting with event definitions and in-context examples works well for type discovery, but exact spans, role constraints and long documents still need schema checking and, often, fine-tuning.

### Data and metrics

- **ACE 2005** is the classic benchmark (news, broadcast, web; fixed ontology).
- **ERE** extends entity, relation and event annotation.
- **MAVEN** (4,480 Wikipedia documents, 118,732 event mentions, 168 event types) targets general-domain event detection at scale.
- **RAMS** and **WikiEvents** target document-level argument extraction; **BioNLP/GENIA** covers biomedical events.

Metrics mirror the task's two halves: trigger classification F1, argument classification F1, and event-match F1 (an event counts only if the trigger, type and all arguments match). Event match is much stricter than argument F1, which is why papers report both.

### What still breaks

Trigger ambiguity ("bought" can be a purchase or a belief), negation and modality ("would have bought"), unseen event types and roles, cross-sentence arguments, event coreference (two mentions of the same event), and a long tail of rare types. The document-level trigger question is still open: a 2024 study found that whether triggers help depends on the dataset and on the information available, though even random triggers helped prompt-based in-context learning.

**Primary sources:** Grishman & Sundheim (1996), *Message Understanding Conference-6* · Ahn (2006), *The stages of event extraction*, doi:10.3115/1629235.1629236 · ACE 2005, LDC2006T06 · Li et al. (2013), *Joint event extraction via structured prediction with global features*, ACL · Nguyen et al. (2016), *Joint event extraction via recurrent neural networks*, doi:10.18653/v1/N16-1034 · Du & Cardie (2020), *Event extraction by answering (almost) natural questions*, arXiv:2004.13625 · Lu et al. (2021), *Text2Event*, arXiv:2106.09232 · Zheng et al. (2019), *DAG-structured knowledge for document-level event extraction*, EMNLP · Xu et al. (2022), *RAAT*, arXiv:2206.03377 · Xu et al. (2022), *Document-level event extraction via human-like reading process*, arXiv:2202.03092 · Wang et al. (2020), *MAVEN*, arXiv:2004.13590 · Ebner et al. (2018), *RAMS*, EMNLP · Wadden et al. (2020), *WikiEvents*, ACL · Liu et al. (2021), *Event extraction survey*, arXiv:2107.02126 · Xiang et al. (2021), *Event extraction: a survey*, arXiv:2210.03419 · Bijl de Vroe et al. (2021), *Modality and negation in event extraction*, arXiv:2109.09393 · Zhao et al. (2024), *Are triggers needed for document-level event extraction?*, arXiv:2411.08708.

## 4. Open information extraction

Open IE extracts relational tuples without a predefined schema: `(arg1, relation, arg2)`, sometimes n-ary. There is no ontology and no relation list; the relation is whatever text connects the arguments. It is the "no labels" end of the IE spectrum.

It matters when the domain is unknown or the schema would be invented after reading the data: web-scale knowledge collection, open-domain QA, summarization, and bootstrapping a schema.

### Lineage

- **TextRunner (Banko et al. 2007; Etzioni et al. 2008).** A self-supervised loop: a small seed set of parses trains a CRF extractor, a naive Bayes model judges how likely a tuple is to be a real fact, and the judged tuples become new training data. It ran over web text and made Open IE a named task.
- **WOE (Wu & Weld 2010).** Uses Wikipedia infoboxes as distant supervision to learn which relation phrases are trustworthy.
- **ReVerb (Fader et al. 2011).** Restricts the relation to a verb phrase with a lexical constraint and requires the arguments to be noun phrases. Fewer, better tuples.
- **OLLIE (Schmitz et al. 2012).** Bootstraps from ReVerb, adds relations expressed by nouns and adjectives, and keeps context (attribution, negation).
- **ClausIE (Del Corro & Gemulla 2013).** Clause-based: parse the sentence, split it into clauses, and generate candidate facts from each clause type (SV, SVO, SVC, ...). Handles non-verbal relations and n-ary facts better.
- **Stanford OpenIE (Angeli et al. 2015).** Uses natural logic and a lexicon to split sentences into atomic statements, with a more principled decomposition than pattern matching.
- **Neural Open IE.** Stanovsky et al. (2018) framed it as seq2seq; IMoJIE (2020) conditions each new extraction on all previous ones and gained about 18 F1 over CopyAttention; OpenIE6 (2020) turned it into iterative grid labeling and reported about 4 F1 over previous systems at 10x the speed.

### Evaluation

Open IE is hard to score because many surface forms express the same fact. Early work used manual precision on sampled tuples. CaRB crowdsourced the judgement. BenchIE (2022) went further: its gold standard is a set of fact synsets, each listing every acceptable surface form, with multi-faceted variants (compactness, minimality) and languages English, Chinese and German. Its finding matters: on BenchIE, several systems are significantly less effective than the older benchmarks suggested.

The other practical lesson is that "more tuples" is not better. A system that outputs short, redundant or uninformative relations inflates recall. Precision at a fixed number of tuples is the honest comparison, and downstream task score is the ultimate test.

**Primary sources:** Etzioni et al. (2008), *Open information extraction from the web*, CACM, doi:10.1145/1409360.1409378 · Banko et al. (2007), *TextRunner*, IJCAI · Wu & Weld (2010), *Open information extraction using Wikipedia*, ACL · Fader et al. (2011), *Identifying relations for open information extraction*, EMNLP · Schmitz et al. (2012), *Open language learning for information extraction (OLLIE)*, NAACL · Del Corro & Gemulla (2013), *ClausIE*, WWW, doi:10.1145/2488388.2488420 · Angeli et al. (2015), *Leveraging linguistic structure for open domain information extraction*, doi:10.3115/v1/P15-1034 · Stanovsky et al. (2018), *Neural open information extraction*, arXiv:1805.04270 · Kolluru et al. (2020), *IMoJIE*, arXiv:2005.08178 · Kolluru et al. (2020), *OpenIE6*, arXiv:2010.03147 · Solawetz & Larson (2021), *LSOIE*, arXiv:2101.11177 · Friedrich et al. (2022), *BenchIE*, arXiv:2109.06850 · Gashteovski et al. (2022), *When to use what*, arXiv:2211.08228 · Kolluru et al. (2022), *Neural Open IE survey*, arXiv:2205.11725 · Qu et al. (2024), *Open IE survey*, arXiv:2208.08690 · Arora & Kumar (2023), *Open IE review*, arXiv:2310.11644.

## 5. Unstructured text extraction

The previous four sections assume clean sentences. Real inputs are PDFs, scans, emails, contracts, invoices and forms. Unstructured text extraction is the system that turns those into records: find the text, find its layout, extract the fields, validate them, and show where each value came from.

This is where IE meets document AI.

### The stack

1. **Get the text.** A born-digital PDF has a text layer; a scan needs OCR (Tesseract, PaddleOCR, or a modern document OCR model). OCR errors propagate into every later step, which is why OCR-free models exist.
2. **Get the layout.** Document layout analysis labels regions (title, paragraph, table, figure, form field). PubLayNet was built from over 1 million PubMed Central PDFs and has over 360 thousand annotated document images; it made layout analysis a normal vision task.
3. **Understand the document.** LayoutLM (2020) jointly modeled text, layout coordinates and image features. On form understanding it moved 70.72 to 79.27, on receipt understanding 94.02 to 95.24, and on document image classification 93.07 to 94.42. LayoutLMv3 unified text and image masking; LiLT separates layout pre-training from language pre-training so it transfers across languages; Donut skips OCR entirely and reads the image with a transformer.
4. **Extract against a schema.** Rules for fixed forms, token classification for fields, span-based models for key-value pairs, and increasingly an LLM prompted with a JSON schema and constrained decoding.
5. **Validate and normalize.** Dates, currencies, units, enum values, cross-field checks ("total = sum of line items"), and a JSON schema. A schema-valid record can still be semantically wrong, so add business rules.
6. **Keep provenance and a human loop.** Store page, bounding box or character offsets for every value. Route low-confidence fields to a reviewer; the review is also the evaluation set.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Two input paths merge. A PDF with a text layer goes straight to text and boxes. A scan goes through OCR first. Then layout blocks, the IE stack, schema validation, a record with provenance, and a review queue that feeds corrections back to evaluation.">
<defs><marker id="p310r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p310r3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="p310r3c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Document extraction, end to end</text>
<rect class="bx" x="20" y="38" width="200" height="34" rx="5"/>
<text class="s" x="120" y="59" text-anchor="middle">PDF with text layer</text>
<rect class="bx" x="260" y="38" width="200" height="34" rx="5"/>
<text class="s" x="360" y="59" text-anchor="middle">scan or image</text>
<path class="la" d="M120,72 V94" marker-end="url(#p310r3a)"/>
<path class="la" d="M360,72 V94" marker-end="url(#p310r3a)"/>
<rect class="bxa" x="20" y="96" width="200" height="34" rx="5"/>
<text class="s" x="120" y="117" text-anchor="middle">text + character offsets</text>
<rect class="bxa" x="260" y="96" width="200" height="34" rx="5"/>
<text class="s" x="360" y="117" text-anchor="middle">OCR + word boxes</text>
<path class="la" d="M120,130 V152" marker-end="url(#p310r3a)"/>
<path class="la" d="M360,130 V152" marker-end="url(#p310r3a)"/>
<rect class="bx" x="20" y="154" width="440" height="34" rx="5"/>
<text class="s" x="240" y="175" text-anchor="middle">layout blocks: title · paragraph · table · form field</text>
<path class="la" d="M240,188 V210" marker-end="url(#p310r3a)"/>
<rect class="bxa" x="20" y="212" width="440" height="34" rx="5"/>
<text class="s" x="240" y="233" text-anchor="middle">IE stack: entities → relations → events</text>
<path class="la" d="M240,246 V268" marker-end="url(#p310r3a)"/>
<rect class="bxw" x="20" y="270" width="440" height="34" rx="5"/>
<text class="s" x="240" y="291" text-anchor="middle">schema + business rules: validate, normalize, dedupe</text>
<path class="lw" d="M240,304 V326" marker-end="url(#p310r3b)"/>
<rect class="bxo" x="20" y="328" width="440" height="34" rx="5"/>
<text class="s" x="240" y="349" text-anchor="middle">record + provenance → store</text>
<path class="lo" d="M460,345 H470 V380 H362" marker-end="url(#p310r3c)"/>
<rect class="bx" x="120" y="364" width="240" height="30" rx="5"/>
<text class="s" x="240" y="383" text-anchor="middle">review queue → corrections → eval set</text>
<text class="s m" x="20" y="412">Confidence routes the record: high goes to the store, low to a human.</text>
</svg>
<figcaption>Born-digital and scanned inputs converge on the same blocks; after extraction the record is validated, stored with provenance, and low-confidence cases loop back to a reviewer.</figcaption>
</figure>

### Benchmarks

- **FUNSD** (199 forms) for form understanding.
- **CORD** for receipts, **SROIE** for scanned receipts (ICDAR 2019).
- **DocVQA**: 50,000 questions over 12,000+ document images; human accuracy is 94.36%, and models still lag on questions that need document structure.
- **DocLayNet** and **PubLayNet** for layout.
- **Kleister-NDA** for long, real contracts.

### What matters in practice

The schema is the product. A vague schema ("extract all important info") produces unreviewable output; a typed schema with required fields, enums and evidence spans produces a dataset. Second, extraction is not the end: normalization and validation catch more errors than a better model usually does. Third, evaluate per field (precision, recall, F1, exact match), not per document, or a single wrong date hides inside a correct record.

**Primary sources:** Xu et al. (2020), *LayoutLM*, arXiv:1912.13318 · Huang et al. (2022), *LayoutLMv3*, arXiv:2204.08387 · Wang et al. (2022), *LiLT*, arXiv:2202.13669 · Kim et al. (2022), *Donut*, arXiv:2111.15664 · Jaume et al. (2019), *FUNSD*, arXiv:1905.13538 · Mathew et al. (2021), *DocVQA*, arXiv:2007.00398 · Zhong et al. (2019), *PubLayNet*, arXiv:1908.07836 · Park et al. (2019), *CORD*, NeurIPS workshop · Huang et al. (2019), *SROIE*, ICDAR · Pfitzmann et al. (2022), *DocLayNet*, KDD · Borchmann et al. (2021), *Kleister-NDA*, EMNLP · Willard & Louf (2023), *Efficient guided generation for large language models*, arXiv:2307.09702.

## The through-line

The five tasks are one ladder of commitment:

- NER commits to **what is a thing**.
- Coreference commits to **which mentions are the same thing**.
- Relation extraction commits to **how things connect**.
- Event extraction commits to **what happened, with roles and time**.
- Open IE refuses to commit in advance, and pushes the schema to the consumer.
- Document extraction commits to **a schema and a provenance trail** for real inputs.

Each rung buys structure and pays for it with assumptions. Choosing the rung is the design decision; the models are the easy part.
