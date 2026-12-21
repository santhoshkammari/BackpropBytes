# The NLP Task Landscape

*Classification · NER · QA · Summarization · NLI · The task taxonomy*

## Idea

NLP is many tasks, and each task needs a different output shape: one label for the whole text, one label per token, or new text. Know the shape and you know which architecture to use.

## Picture

```mermaid
flowchart TD
    accTitle: The NLP Task Landscape
    accDescr: Flowchart: NLP task; Sequence classification one label: sorting; Token classification label per token: coloring; Seq2seq new text: rewriting; Text classification and sentiment; ...
  A["NLP task"] --> B["Sequence classification<br/>one label: sorting"]
  A --> C["Token classification<br/>label per token: coloring"]
  A --> D["Seq2seq<br/>new text: rewriting"]
  B --> B1["Text classification<br/>and sentiment"]
  B --> B2["NLI and<br/>relation extraction"]
  C --> C1["NER with BIO tags"]
  C --> C2["POS tagging"]
  D --> D1["Abstractive QA<br/>and summarization"]
  D --> D2["Translation"]
```

Understanding what connects NLP tasks under hood — difference between token classification and sequence classification, why it matters — skeleton key to field.

NLP = collection of tasks — not one task with many names. Each task asks different question about text, each question demands different output shape from model. Some tasks label entire document. Some label every token. Some generate new text. Understanding *which shape goes with which question* = skeleton key to field. Lets you look at new business problem and immediately know which architecture to reach for.

Covers: classification, entity recognition, parsing, entailment, question answering, summarization, coreference, relation extraction, and benchmarks tying them together. No prior knowledge needed. Each built from concrete toy example, same running scenario threads through all. Concepts added one piece at time.

## The Three Shapes of NLP

Nearly every NLP task falls into one of three shapes. Shape determines architecture. Think: sorting, coloring, rewriting.

**Sequence classification** takes entire input — sentence, paragraph, whole email — assigns single label. Spam or not spam. Positive or negative. Topic A, B, or C. Model reads whole thing, produces one vector (typically from special `[CLS]` token in transformer), maps vector to label through classification head. One input, one output. That's sorting.

**Token classification** assigns label to every token in input. Sentence goes in, tag comes out for each word: person name, location, verb. Model produces hidden state for each token, each gets own classification head. One input, many outputs — one per word. That's coloring.

**Sequence-to-sequence (seq2seq)** takes input sequence, generates completely new output sequence. Output can be shorter, longer, or same length. Translation, summarization, abstractive QA all live here. Encoder reads input; decoder writes output, one token at time. That's rewriting.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Three task shapes. Sorting: the CLS token feeds a head that outputs one label, billing. Coloring: each token gets its own tag, such as B-PROD, I-PROD, O, B-LOC. Rewriting: an encoder reads a long thread and a decoder writes a summary one token at a time."><title>Three task shapes. Sorting: the CLS token feeds a head that outputs one label, billing. Coloring: each token gets its own tag, such as B-PROD, I-PROD, O, B-LOC. Rewriting: an encoder reads a long thread and a decoder writes a summary one token at a time.</title><desc>Sorting gives one label, coloring gives one label per token, rewriting writes new text.</desc>
<defs><marker id="b1103a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1103a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">1. Sorting: one label for all</text>
<rect class="bxa" x="20" y="34" width="50.0" height="28" rx="4"/>
<text class="s" x="45.0" y="52.3" text-anchor="middle">[CLS]</text>
<rect class="bx" x="76.0" y="34" width="28.4" height="28" rx="4"/>
<text class="s" x="90.2" y="52.3" text-anchor="middle">my</text>
<rect class="bx" x="110.4" y="34" width="57.2" height="28" rx="4"/>
<text class="s" x="139.0" y="52.3" text-anchor="middle">laptop</text>
<rect class="bx" x="173.6" y="34" width="28.4" height="28" rx="4"/>
<text class="s" x="187.8" y="52.3" text-anchor="middle">is</text>
<rect class="bx" x="208.0" y="34" width="64.4" height="28" rx="4"/>
<text class="s" x="240.2" y="52.3" text-anchor="middle">cracked</text>
<rect class="bx" x="278.4" y="34" width="21.2" height="28" rx="4"/>
<text class="s m" x="289.0" y="52.3" text-anchor="middle">…</text>
<path class="la" d="M42,62 V80 H76" marker-end="url(#b1103a)"/>
<rect class="bxo" x="78" y="68" width="150" height="26" rx="5"/><text class="s" x="153" y="85.3" text-anchor="middle">head → billing</text>
<line class="gr" x1="20" y1="108" x2="460" y2="108"/>
<text class="h" x="20" y="132">2. Coloring: one label per token</text>
<rect class="bx" x="20" y="144" width="55.2" height="24" rx="5"/><text class="s" x="47.6" y="160.3" text-anchor="middle">phone</text>
<rect class="bxa" x="20" y="174" width="55.2" height="24" rx="5"/><text class="s" x="47.6" y="190.3" text-anchor="middle">B-PROD</text>
<rect class="bx" x="81.2" y="144" width="55.2" height="24" rx="5"/><text class="s" x="108.8" y="160.3" text-anchor="middle">case</text>
<rect class="bxa" x="81.2" y="174" width="55.2" height="24" rx="5"/><text class="s" x="108.8" y="190.3" text-anchor="middle">I-PROD</text>
<rect class="bx" x="142.4" y="144" width="40.8" height="24" rx="5"/><text class="s" x="162.8" y="160.3" text-anchor="middle">from</text>
<rect class="bx" x="142.4" y="174" width="40.8" height="24" rx="5"/><text class="s" x="162.8" y="190.3" text-anchor="middle">O</text>
<rect class="bx" x="189.2" y="144" width="55.2" height="24" rx="5"/><text class="s" x="216.8" y="160.3" text-anchor="middle">Austin</text>
<rect class="bxo" x="189.2" y="174" width="55.2" height="24" rx="5"/><text class="s" x="216.8" y="190.3" text-anchor="middle">B-LOC</text>
<rect class="bx" x="250.39999999999998" y="144" width="48.0" height="24" rx="5"/><text class="s" x="274.4" y="160.3" text-anchor="middle">,</text>
<rect class="bxo" x="250.39999999999998" y="174" width="48.0" height="24" rx="5"/><text class="s" x="274.4" y="190.3" text-anchor="middle">I-LOC</text>
<rect class="bx" x="304.4" y="144" width="48.0" height="24" rx="5"/><text class="s" x="328.4" y="160.3" text-anchor="middle">TX</text>
<rect class="bxo" x="304.4" y="174" width="48.0" height="24" rx="5"/><text class="s" x="328.4" y="190.3" text-anchor="middle">I-LOC</text>
<line class="gr" x1="20" y1="214" x2="460" y2="214"/>
<text class="h" x="20" y="238">3. Rewriting: new text out</text>
<rect class="bx" x="20" y="254" width="110" height="30" rx="5"/><text class="s" x="75" y="273.3" text-anchor="middle">long thread</text>
<path class="ln" d="M130,269 H152" marker-end="url(#b1103a2)"/>
<rect class="bxa" x="154" y="254" width="84" height="30" rx="5"/><text class="s" x="196" y="273.3" text-anchor="middle">encoder</text>
<path class="la" d="M238,269 H260" marker-end="url(#b1103a)"/>
<rect class="bxa" x="262" y="254" width="84" height="30" rx="5"/><text class="s" x="304" y="273.3" text-anchor="middle">decoder</text>
<path class="la" d="M346,269 H368" marker-end="url(#b1103a)"/>
<rect class="bxo" x="370" y="254" width="98" height="30" rx="5"/><text class="s" x="419" y="273.3" text-anchor="middle">summary</text>
<path class="ln dash" d="M330,284 V300 H278 V288" marker-end="url(#b1103a2)"/>
<text class="s m" x="262" y="318">one token at a time</text>
</svg>
<figcaption>Sorting gives one label, coloring gives one label per token, rewriting writes new text.</figcaption>
</figure>

Once three-way split clicks, half NLP confusion evaporates. Sentiment analysis? Sorting. NER? Coloring. Summarization? Rewriting. Every task in this chapter maps to one of three shapes. That's compass for whole journey.

Compass alone doesn't show terrain. Let's build map.

### Our Running Example: ShopBot

Building **ShopBot** — customer support system for small online store selling headphones, laptops, phone cases. Customers send messages like:

```text
"My laptop screen is cracked and I want a refund."
"These headphones are amazing! Best purchase ever."
"I ordered a phone case from Austin, TX and it hasn't arrived."
"Does the warranty cover water damage?"
"The laptop was great but the delivery took forever."
```

Five messages. Five different things ShopBot needs: route to right team, detect sentiment, find product and location names, answer questions, summarize complaint threads. Each need = different NLP task. Each task demands different model output shape. We'll keep coming back to these five messages throughout.

## Text Classification — Sorting Mail into Bins

First thing ShopBot needs: decide where message goes. Complaint? Product question? Shipping inquiry? Compliment? That's **text classification** — most fundamental NLP task. One document in, one label out.

Mailroom analogy. Letters arrive. Person reads each, stamps category, drops into corresponding bin. Letter doesn't change. Gets label.

Example: ShopBot has three bins: *billing*, *shipping*, *product*. Message: "My laptop screen is cracked and I want a refund." Classifier reads this, outputs single label. Classical way: count words. Build **bag-of-words** vector — list of word counts, one entry per vocabulary word — feed to logistic regression or Naive Bayes. Words like "refund" and "cracked" push toward *billing*. Words like "arrived" and "shipping" push toward *shipping*. Counts become votes.

Fancier version: **TF-IDF** (term frequency–inverse document frequency). Downweights common words like "and" and "I" that appear everywhere, upweights rare informative words like "refund" and "cracked." Word appearing in every document tells nothing about which bin document belongs to. Word appearing in few documents = strong signal.

Limitation: bag-of-words throws away word order. "The laptop was great but the delivery was terrible" and "The delivery was great but the laptop was terrible" produce identical vectors despite opposite meanings. People tolerated this for years. Then CNNs and RNNs entered — encoding word sequences as vectors preserving order. TextCNN (Yoon Kim, 2014) slides small filters over word embedding sequences — width 3, 4, 5 words — capturing local phrase patterns like "want a refund" or "screen is cracked."

Modern approach: fine-tune pretrained transformer — BERT, RoBERTa, or similar — on labeled data. Transformer reads entire message, `[CLS]` token (special token prepended to input) accumulates representation of whole sequence. Single linear layer on top maps to label set. Few hundred labeled examples beats classical approaches by wide margin.

Zero labeled data? **Zero-shot classification** with LLM. Write prompt: "Classify this customer message as billing, shipping, or product: 'My laptop screen is cracked and I want a refund.'" Model gives answer. Won't match fine-tuned specialist, but requires no training data. Tradeoff — accuracy vs. setup cost — constant decision in production NLP.

Text classification = mailroom metaphor. But some mail requires reading emotion between lines, not topic on label. Enter sentiment analysis.

### Sentiment Analysis: The Trickiest Bin

**Sentiment analysis** = text classification with more nuanced costume. Instead of routing message to department, gauging emotional temperature: customer happy, angry, or neutral?

ShopBot messages: "These headphones are amazing! Best purchase ever." — positive. "My laptop screen is cracked and I want a refund." — negative. Easy. Now: "The laptop was great but the delivery took forever." Single message carries positive sentiment toward product, negative toward shipping. This is **aspect-based sentiment analysis** — detecting sentiment toward specific aspects within same text. Same document, two emotions.

Classical approach: **sentiment lexicon** — dictionary assigning polarity scores to words. **VADER** (Valence Aware Dictionary and sEntiment Reasoner) = most widely used English lexicon. Knows "amazing" is positive, "cracked" is negative, capitalization intensifies ("GREAT" hits harder than "great"). But lexicons break on sarcasm. "Oh wonderful, my package is lost again" — lexicon sees "wonderful" and smiles. Humans don't.

Sarcasm trips up models and humans alike. Negation another trap — "not bad" is positive despite containing "bad." Domain shift real: model trained on movie reviews learns "unpredictable" = praise (thriller), but restaurant review model learns it's complaint (chef). Same words; meaning flips based on unseen context.

Modern sentiment analysis: fine-tune transformer on labeled data for specific domain. Domain-specificity = key insight. General-purpose sentiment model = starting point, not finished product. Always evaluate on your domain data before shipping.

Sorting and sentiment tell us about whole message. But ShopBot also needs to pick out specific names and places *within* message. Different shape entirely.

## Named Entity Recognition — Highlighting the Nouns That Matter

Third ShopBot message: "I ordered a phone case from Austin, TX and it hasn't arrived." ShopBot needs to know "phone case" = product, "Austin, TX" = location. Not enough to know message topic — need to reach inside sentence and tag specific words.

**Named Entity Recognition (NER)** = token classification task. Every token gets own label: person, organization, location, product, date, or — for majority of tokens — nothing.

Key question: if every token gets label, how mark multi-word entities? "Austin" and "TX" = two tokens, one location. "Phone" and "case" = two tokens, one product mention. Need scheme showing where entity starts and continues.

### BIO Tagging: A Coloring Scheme for Tokens

Answer: **BIO tagging** (also called IOB tagging). Every token gets one of three tag types:

- **B-XXX** = token is *beginning* of entity type XXX.
- **I-XXX** = token is *inside* already-started entity.
- **O** = token is *outside* any entity — not part of named entity.

ShopBot message trace:

```text
Token        Tag
─────────    ──────
I            O
ordered      O
a            O
phone        B-PROD
case         I-PROD
from         O
Austin       B-LOC
,            I-LOC
TX           I-LOC
and          O
it           O
hasn't       O
arrived      O
```

"Phone" gets B-PROD — *begins* product entity. "Case" gets I-PROD — *continues* same entity. "Austin" starts new location (B-LOC), comma and "TX" continue it (I-LOC). Everything else = O.

Why need B tag? Why not tag everything I-LOC? Because consecutive same-type entities would merge. "I visited Austin TX and Dallas TX" — without B tags, all four location tokens look like one continuous location. B tag on "Dallas" signals: *new* entity, separate from previous.

<figure class="dg">
<svg viewBox="0 0 480 274" role="img" aria-label="The message I ordered a phone case from Austin, TX and it hasn't arrived, one tag per token. phone is B-PROD and case is I-PROD, forming a product. Austin is B-LOC, the comma and TX are I-LOC, forming a location. All other tokens are O."><title>The message I ordered a phone case from Austin, TX and it hasn't arrived, one tag per token. phone is B-PROD and case is I-PROD, forming a product. Austin is B-LOC, the comma and TX are I-LOC, forming a location. All other tokens are O.</title><desc>Each token gets one tag. B marks where an entity starts, I continues it, and O is everything else.</desc>
<text class="h" x="20" y="22">BIO tags on a ShopBot message</text>
<rect class="bx" x="20" y="38" width="19.2" height="24" rx="5"/><text class="s" x="29.6" y="54.3" text-anchor="middle">I</text>
<rect class="bx" x="20" y="68" width="19.2" height="24" rx="5"/><text class="s" x="29.6" y="84.3" text-anchor="middle">O</text>
<rect class="bx" x="45.2" y="38" width="62.4" height="24" rx="5"/><text class="s" x="76.4" y="54.3" text-anchor="middle">ordered</text>
<rect class="bx" x="45.2" y="68" width="62.4" height="24" rx="5"/><text class="s" x="76.4" y="84.3" text-anchor="middle">O</text>
<rect class="bx" x="113.60000000000001" y="38" width="19.2" height="24" rx="5"/><text class="s" x="123.2" y="54.3" text-anchor="middle">a</text>
<rect class="bx" x="113.60000000000001" y="68" width="19.2" height="24" rx="5"/><text class="s" x="123.2" y="84.3" text-anchor="middle">O</text>
<rect class="bx" x="138.8" y="38" width="55.2" height="24" rx="5"/><text class="s" x="166.4" y="54.3" text-anchor="middle">phone</text>
<rect class="bxa" x="138.8" y="68" width="55.2" height="24" rx="5"/><text class="s" x="166.4" y="84.3" text-anchor="middle">B-PROD</text>
<rect class="bx" x="200.0" y="38" width="55.2" height="24" rx="5"/><text class="s" x="227.6" y="54.3" text-anchor="middle">case</text>
<rect class="bxa" x="200.0" y="68" width="55.2" height="24" rx="5"/><text class="s" x="227.6" y="84.3" text-anchor="middle">I-PROD</text>
<rect class="bx" x="261.2" y="38" width="40.8" height="24" rx="5"/><text class="s" x="281.6" y="54.3" text-anchor="middle">from</text>
<rect class="bx" x="261.2" y="68" width="40.8" height="24" rx="5"/><text class="s" x="281.6" y="84.3" text-anchor="middle">O</text>
<rect class="bx" x="20" y="134" width="55.2" height="24" rx="5"/><text class="s" x="47.6" y="150.3" text-anchor="middle">Austin</text>
<rect class="bxo" x="20" y="164" width="55.2" height="24" rx="5"/><text class="s" x="47.6" y="180.3" text-anchor="middle">B-LOC</text>
<rect class="bx" x="81.2" y="134" width="48.0" height="24" rx="5"/><text class="s" x="105.2" y="150.3" text-anchor="middle">,</text>
<rect class="bxo" x="81.2" y="164" width="48.0" height="24" rx="5"/><text class="s" x="105.2" y="180.3" text-anchor="middle">I-LOC</text>
<rect class="bx" x="135.2" y="134" width="48.0" height="24" rx="5"/><text class="s" x="159.2" y="150.3" text-anchor="middle">TX</text>
<rect class="bxo" x="135.2" y="164" width="48.0" height="24" rx="5"/><text class="s" x="159.2" y="180.3" text-anchor="middle">I-LOC</text>
<rect class="bx" x="189.2" y="134" width="33.6" height="24" rx="5"/><text class="s" x="206" y="150.3" text-anchor="middle">and</text>
<rect class="bx" x="189.2" y="164" width="33.6" height="24" rx="5"/><text class="s" x="206" y="180.3" text-anchor="middle">O</text>
<rect class="bx" x="228.79999999999998" y="134" width="26.4" height="24" rx="5"/><text class="s" x="242" y="150.3" text-anchor="middle">it</text>
<rect class="bx" x="228.79999999999998" y="164" width="26.4" height="24" rx="5"/><text class="s" x="242" y="180.3" text-anchor="middle">O</text>
<rect class="bx" x="261.2" y="134" width="55.2" height="24" rx="5"/><text class="s" x="288.8" y="150.3" text-anchor="middle">hasn't</text>
<rect class="bx" x="261.2" y="164" width="55.2" height="24" rx="5"/><text class="s" x="288.8" y="180.3" text-anchor="middle">O</text>
<rect class="bx" x="322.4" y="134" width="62.4" height="24" rx="5"/><text class="s" x="353.6" y="150.3" text-anchor="middle">arrived</text>
<rect class="bx" x="322.4" y="164" width="62.4" height="24" rx="5"/><text class="s" x="353.6" y="180.3" text-anchor="middle">O</text>
<text class="s m" x="440" y="54" text-anchor="end">token</text>
<text class="s m" x="440" y="84" text-anchor="end">tag</text>
<path class="la" d="M138.8,98 V104 H255.2 V98"/>
<text class="s ac" x="197.0" y="120" text-anchor="middle">product</text>
<path class="lo" d="M20,194 V200 H183.2 V194"/>
<text class="s ok" x="101.6" y="216" text-anchor="middle">location</text>
<text class="s m" x="20" y="244">B = begins an entity, I = inside it, O = outside.</text>
<text class="s m" x="20" y="262">A new B starts a new entity, even of the same type.</text>
</svg>
<figcaption>Each token gets one tag. B marks where an entity starts, I continues it, and O is everything else.</figcaption>
</figure>

Classical NER: **Conditional Random Fields (CRFs)** with hand-crafted features — word capitalized? In gazetteer of city names? Surrounding words? CRFs model transition probabilities between tags. Learn constraints like "I-PER cannot follow B-LOC" — person tag can't continue location tag. At inference, **Viterbi algorithm** finds globally optimal tag sequence respecting all constraints.

Neural breakthrough: **BiLSTM-CRF** — bidirectional LSTM reads sentence both directions, builds context-aware representations per token, CRF layer enforces valid tag transitions. Dominant NER architecture ~2015–2018. Modern NER: fine-tune BERT, take each token's hidden state, classify through linear layer. Some add CRF on top of BERT; others find BERT's contextual representations rich enough to enforce valid transitions alone.

But BIO tagging has blind spot.

### Span-Based NER and SpanBERT

"Bank of America" = organization. But "America" inside it = also location. BIO tagging assigns each token only one tag, can't represent both simultaneously. This is **nested NER** problem — entities inside other entities.

Span-based approaches change question. Instead of "what tag does each token get?" → "for every possible span, is this span an entity?" Model enumerates all candidate spans up to max length (say 10 tokens), classifies each independently. Span can be entity even if overlapping with another entity span.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Top: BIO tags Bank of America as B-ORG, I-ORG, I-ORG and cannot also tag America as a location. Bottom: span-based NER lists all 6 spans of the 3 tokens; the full span is ORG and the span America is LOC, overlapping."><title>Top: BIO tags Bank of America as B-ORG, I-ORG, I-ORG and cannot also tag America as a location. Bottom: span-based NER lists all 6 spans of the 3 tokens; the full span is ORG and the span America is LOC, overlapping.</title><desc>BIO gives each token one tag. Span classification scores every span, so an entity can sit inside another.</desc>
<text class="h" x="20" y="22">"Bank of America": two entities</text>
<text class="s m" x="20" y="44">BIO: one tag per token</text>
<rect class="bx" x="20" y="52" width="48.0" height="24" rx="5"/><text class="s" x="44" y="68.3" text-anchor="middle">Bank</text>
<rect class="bxa" x="20" y="82" width="48.0" height="24" rx="5"/><text class="s" x="44" y="98.3" text-anchor="middle">B-ORG</text>
<rect class="bx" x="74.0" y="52" width="48.0" height="24" rx="5"/><text class="s" x="98" y="68.3" text-anchor="middle">of</text>
<rect class="bxa" x="74.0" y="82" width="48.0" height="24" rx="5"/><text class="s" x="98" y="98.3" text-anchor="middle">I-ORG</text>
<rect class="bx" x="128.0" y="52" width="62.4" height="24" rx="5"/><text class="s" x="159.2" y="68.3" text-anchor="middle">America</text>
<rect class="bxa" x="128.0" y="82" width="62.4" height="24" rx="5"/><text class="s" x="159.2" y="98.3" text-anchor="middle">I-ORG</text>
<text class="s wa" x="250" y="88">no room to also</text>
<text class="s wa" x="250" y="106">mark America = LOC</text>
<line class="gr" x1="20" y1="126" x2="460" y2="126"/>
<text class="s m" x="20" y="150">Spans: classify every span</text>
<rect class="bx" x="20" y="160" width="80" height="26" rx="5"/><text class="s" x="60" y="177.3" text-anchor="middle">Bank</text>
<rect class="bx" x="106" y="160" width="80" height="26" rx="5"/><text class="s" x="146" y="177.3" text-anchor="middle">of</text>
<rect class="bx" x="192" y="160" width="80" height="26" rx="5"/><text class="s" x="232" y="177.3" text-anchor="middle">America</text>
<rect class="bx" x="20" y="196" width="80" height="18" rx="3"/>
<rect class="bx" x="106" y="196" width="80" height="18" rx="3"/>
<rect class="bxo" x="192" y="196" width="80" height="18" rx="3"/>
<text class="s ok" x="232.0" y="209.5" text-anchor="middle">LOC</text>
<rect class="bx" x="20" y="220" width="166" height="18" rx="3"/>
<rect class="bx" x="106" y="244" width="166" height="18" rx="3"/>
<rect class="bxa" x="20" y="268" width="252" height="18" rx="3"/>
<text class="s ac" x="146.0" y="281.5" text-anchor="middle">ORG</text>
<text class="s m" x="290" y="210">3 + 2 + 1 = 6 spans</text>
<text class="s m" x="290" y="232">n tokens: O(n²) spans</text>
<text class="s ok" x="290" y="254">spans may overlap</text>
</svg>
<figcaption>BIO gives each token one tag. Span classification scores every span, so an entity can sit inside another.</figcaption>
</figure>

**SpanBERT** (Joshi et al., 2019) pretrained with span-level objective: instead of masking individual tokens like BERT, masks contiguous spans and trains model to predict masked content using span boundary tokens. Gives SpanBERT strong representations for contiguous text spans — natural fit for span-based NER (and extractive QA and coreference resolution).

Tradeoff: computational cost. Sentence with *n* tokens → O(n²) possible spans. Short sentences: fine. Long documents: need pruning — only consider spans scoring above threshold, or limit max span length. But handling nested entities makes span-based approaches essential for biomedicine, where nested mentions are norm (gene inside protein complex inside pathway).

NER tells us *what* word is. But language has more structure. Words play grammatical roles, those roles form skeleton holding sentence together.

## POS Tagging and Dependency Parsing — The Grammar Skeleton

**Part-of-speech (POS) tagging** = another token classification task: every word gets grammatical label. Noun, verb, adjective, preposition, determiner. "My laptop screen is cracked" tags:

```text
Token      POS
────────   ────
My         PRON
laptop     NOUN
screen     NOUN
is         AUX
cracked    ADJ
```

**Universal POS Tagset** defines 17 coarse-grained tags working across languages: NOUN, VERB, ADJ, ADV, PRON, DET, ADP, NUM, and others. Finer-grained tagsets like Penn Treebank distinguish past-tense verbs (VBD), gerunds (VBG), third-person singular present (VBZ) — over 36 tags. Universal tagset trades granularity for cross-lingual consistency.

POS tagging sounds solved — modern taggers achieve 97%+ accuracy — but remaining 3% hides interesting cases. "Book" = noun in "I read a book," verb in "Book a flight." "Running" = verb in "She is running," noun in "Running is fun." Ambiguous cases = exactly what trips up downstream tasks.

**Dependency parsing** goes deeper. Not "what part of speech?" but "which word does this word depend on, what's the relationship?" Every word (except root, usually main verb) has exactly one **head** — word it modifies or is governed by. Relationship between word and its head = **dependency relation**.

Parse "My laptop screen is cracked":

```text
cracked  ← root (the main verb, anchor of the sentence)
  ├── screen ← nsubj (the subject of "cracked")
  │     ├── My ← nmod:poss (possessive modifier of "screen")
  │     └── laptop ← compound (compound modifier of "screen")
  └── is ← cop (copula — the linking verb)
```

<figure class="dg">
<svg viewBox="0 0 480 248" role="img" aria-label="The sentence My laptop screen is cracked with arcs from head to dependent: cracked is the root; cracked points to screen as nsubj and to is as cop; screen points to My as nmod:poss and to laptop as compound."><title>The sentence My laptop screen is cracked with arcs from head to dependent: cracked is the root; cracked points to screen as nsubj and to is as cop; screen points to My as nmod:poss and to laptop as compound.</title><desc>Arcs go from each head word to the word that depends on it; "cracked" is the root.</desc>
<defs><marker id="b1103d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Dependency arcs: head → dependent</text>
<rect class="bx" x="41.6" y="180" width="36.8" height="30" rx="5"/><text x="60" y="200" text-anchor="middle">My</text>
<rect class="bx" x="114.8" y="180" width="70.4" height="30" rx="5"/><text x="150" y="200" text-anchor="middle">laptop</text>
<rect class="bx" x="214.8" y="180" width="70.4" height="30" rx="5"/><text x="250" y="200" text-anchor="middle">screen</text>
<rect class="bx" x="321.6" y="180" width="36.8" height="30" rx="5"/><text x="340" y="200" text-anchor="middle">is</text>
<rect class="bxa" x="380.6" y="180" width="78.80000000000001" height="30" rx="5"/><text x="420" y="200" text-anchor="middle">cracked</text>
<path class="la" d="M244,176 C244,48.0 64,48.0 64,177" marker-end="url(#b1103d)"/><text class="s" x="154.0" y="75" text-anchor="middle">nmod:poss</text>
<path class="la" d="M240,176 C240,112.0 156,112.0 156,177" marker-end="url(#b1103d)"/><text class="s" x="198.0" y="123" text-anchor="middle">compound</text>
<path class="la" d="M414,176 C414,69.3 258,69.3 258,177" marker-end="url(#b1103d)"/><text class="s" x="336.0" y="91" text-anchor="middle">nsubj</text>
<path class="la" d="M410,176 C410,122.7 344,122.7 344,177" marker-end="url(#b1103d)"/><text class="s" x="377.0" y="131" text-anchor="middle">cop</text>
<path class="la" d="M436,44 V177" marker-end="url(#b1103d)"/>
<text class="s ac" x="436" y="38" text-anchor="middle">root</text>
<text class="s m" x="20" y="236">Each word has one head; the main word is the root.</text>
</svg>
<figcaption>Arcs go from each head word to the word that depends on it; "cracked" is the root.</figcaption>
</figure>

Tree shows "screen" = subject of "cracked," "My" possessively modifies "screen," "laptop" = compound modifier of "screen." **Universal Dependencies** framework standardizes relation labels across 100+ languages — parsers work across languages with same annotation scheme.

Why matters for ShopBot? Dependency parsing extracts structured meaning. Customer writes "The headphones from your store have terrible sound quality" — parsing reveals "terrible" modifies "quality" (not "headphones" or "store"), "quality" = subject complement. Without structure, might associate "terrible" with wrong noun — route complaint to wrong team.

POS tagging and parsing seem like relics from pre-transformer era. For many production tasks, true. But in low-resource languages, domain-specific applications lacking training data, and systems needing explainable structure (legal tech, medical NLP) — these remain essential. spaCy ships fast, accurate parsers bolting onto any pipeline.

## Semantic Similarity — Measuring Meaning Distance

ShopBot gets two tickets:

```text
Ticket A: "My headphones stopped working after one week."
Ticket B: "The earbuds I bought died within seven days."
```

Share almost no words, but describe same problem. Keyword-matching says unrelated. Human says near-duplicates. **Semantic textual similarity (STS)** gives machines human answer — continuous score from 0 (completely unrelated) to 5 (identical meaning).

Naive approach: compute word embedding (Word2Vec, GloVe) per word, average into single vector per sentence, compute cosine similarity. Works better than expected, but averaging destroys word order. "Dog bites man" and "Man bites dog" produce identical vectors. Unsatisfying.

**Sentence-BERT (SBERT)** (Reimers and Gurevych, 2019) = breakthrough for text similarity. Fine-tunes BERT with **Siamese architecture**: feed both sentences through same BERT encoder, pool each output into single vector (typically averaging all token embeddings), train with contrastive or regression objective. Produces dense sentence embeddings in single forward pass. Similarity = cosine between two vectors — takes microseconds, even for millions of pairs.

<figure class="dg">
<svg viewBox="0 0 480 332" role="img" aria-label="Ticket A and Ticket B each pass through the same BERT encoder with shared weights, then mean pooling, giving vectors u and v. Their cosine gives the similarity score."><title>Ticket A and Ticket B each pass through the same BERT encoder with shared weights, then mean pooling, giving vectors u and v. Their cosine gives the similarity score.</title><desc>Both tickets go through one shared encoder; the cosine of the two pooled vectors is the similarity.</desc>
<defs><marker id="b1103e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1103e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="210" height="30" rx="5"/><text class="s" x="125" y="49.3" text-anchor="middle">headphones stopped working</text>
<rect class="bx" x="250" y="30" width="210" height="30" rx="5"/><text class="s" x="355" y="49.3" text-anchor="middle">earbuds I bought died</text>
<text class="s m" x="125" y="78" text-anchor="middle">Ticket A</text>
<text class="s m" x="355" y="78" text-anchor="middle">Ticket B</text>
<path class="la" d="M125,84 V98" marker-end="url(#b1103e)"/>
<rect class="bxa" x="45" y="100" width="160" height="32" rx="5"/><text class="s" x="125" y="120.3" text-anchor="middle">BERT encoder</text>
<path class="la" d="M125,132 V148" marker-end="url(#b1103e)"/>
<rect class="bx" x="45" y="150" width="160" height="28" rx="5"/><text class="s" x="125" y="168.3" text-anchor="middle">mean pool tokens</text>
<path class="la" d="M125,178 V194" marker-end="url(#b1103e)"/>
<rect class="bxa" x="80" y="196" width="18" height="20"/>
<rect class="bxa" x="98" y="196" width="18" height="20"/>
<rect class="bxa" x="116" y="196" width="18" height="20"/>
<rect class="bxa" x="134" y="196" width="18" height="20"/>
<rect class="bxa" x="152" y="196" width="18" height="20"/>
<path class="la" d="M355,84 V98" marker-end="url(#b1103e)"/>
<rect class="bxa" x="275" y="100" width="160" height="32" rx="5"/><text class="s" x="355" y="120.3" text-anchor="middle">BERT encoder</text>
<path class="la" d="M355,132 V148" marker-end="url(#b1103e)"/>
<rect class="bx" x="275" y="150" width="160" height="28" rx="5"/><text class="s" x="355" y="168.3" text-anchor="middle">mean pool tokens</text>
<path class="la" d="M355,178 V194" marker-end="url(#b1103e)"/>
<rect class="bxa" x="310" y="196" width="18" height="20"/>
<rect class="bxa" x="328" y="196" width="18" height="20"/>
<rect class="bxa" x="346" y="196" width="18" height="20"/>
<rect class="bxa" x="364" y="196" width="18" height="20"/>
<rect class="bxa" x="382" y="196" width="18" height="20"/>
<path class="ln dash" d="M205,116 H275"/>
<text class="s m" x="240" y="146" text-anchor="middle">same</text>
<text class="s m" x="240" y="162" text-anchor="middle">weights</text>
<text class="s ac" x="125" y="234" text-anchor="middle">u</text>
<text class="s ac" x="355" y="234" text-anchor="middle">v</text>
<path class="lo" d="M125,240 L218,262" marker-end="url(#b1103e2)"/>
<path class="lo" d="M355,240 L262,262" marker-end="url(#b1103e2)"/>
<rect class="bxo" x="160" y="264" width="160" height="30" rx="5"/><text class="s" x="240" y="283.3" text-anchor="middle">cosine(u, v)</text>
<text class="s m" x="20" y="320">Few shared words, but the vectors point the same way.</text>
</svg>
<figcaption>Both tickets go through one shared encoder; the cosine of the two pooled vectors is the similarity.</figcaption>
</figure>

Think: SBERT gives every sentence address in high-dimensional space. Similar meanings = nearby addresses. Different meanings = far apart. Finding similar documents = nearest-neighbor lookup — same operation powering image similarity search, but for text.

**STS Benchmark** = standard evaluation: sentence pairs from captions, news headlines, forum posts, scored by human annotators. Models evaluated by correlation between predicted and human scores (Spearman or Pearson). SOTA achieves correlations above 0.90 — sounds good, but real-world performance often falls behind benchmarks, especially on domain-specific text unlike training data. Always benchmark on own data.

Measuring sentence similarity useful. But sometimes question isn't "how similar?" but "does one follow from other?" Fundamentally different question with own task.

## Textual Entailment and Natural Language Inference

Customer writes ShopBot: "I bought this laptop last Tuesday and the screen is cracked." Warranty policy says: "Products purchased within 30 days are eligible for free replacement." Does policy cover this customer?

**Natural language inference (NLI)**, also called **textual entailment**. Two pieces of text — **premise** and **hypothesis** — decide: does premise entail hypothesis, contradict it, or neither?

Three concrete examples:

```text
Premise:    "The package was delivered on Monday."
Hypothesis: "The customer received a delivery."
Label:      ENTAILMENT (if the package was delivered, a delivery happened)

Premise:    "The package was delivered on Monday."
Hypothesis: "The package has not been shipped yet."
Label:      CONTRADICTION (delivered and not shipped can't both be true)

Premise:    "The package was delivered on Monday."
Hypothesis: "The customer was satisfied with the product."
Label:      NEUTRAL (delivery says nothing about satisfaction)
```

NLI = **sequence classification** task with twist. Input = sentence pair, not single sentence. Concatenate premise and hypothesis with separator token, feed through transformer, classify `[CLS]` token into three labels: entailment, contradiction, neutral.

NLI powerful because it's building block for other tasks. Need zero-shot text classification? Frame as entailment. For each candidate label, create hypothesis: "This message is about shipping." Feed with message as premise. Highest entailment score wins. Many zero-shot classification systems work this way — running NLI in disguise.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Zero-shot classification by NLI: the message is the premise, paired with one hypothesis per label, This is about shipping, billing or product. Each pair goes through the NLI model. The shipping hypothesis gets the highest entailment score and wins."><title>Zero-shot classification by NLI: the message is the premise, paired with one hypothesis per label, This is about shipping, billing or product. Each pair goes through the NLI model. The shipping hypothesis gets the highest entailment score and wins.</title><desc>Each label becomes a hypothesis; the one the message most strongly entails is the predicted label.</desc>
<defs><marker id="b1103f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1103f2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="440" height="32" rx="5"/><text class="s" x="240" y="50.3" text-anchor="middle">Premise: I ordered a phone case … hasn't arrived.</text>
<text class="s m" x="20" y="80">one hypothesis per label</text>
<path class="ln dash" d="M329,62 V88 M329,120 V132 M329,164 V176"/>
<rect class="bx" x="20" y="90" width="230" height="30" rx="5"/><text class="s" x="135" y="109.3" text-anchor="middle">This is about shipping.</text>
<path class="ln" d="M250,105 H302" marker-end="url(#b1103f)"/>
<rect class="bxa" x="304" y="90" width="50" height="30" rx="5"/><text class="s" x="329" y="109.3" text-anchor="middle">NLI</text>
<path class="la" d="M354,105 H366" marker-end="url(#b1103f2)"/>
<rect class="bxo" x="368" y="95" width="90" height="20"/>
<rect class="bx" x="20" y="134" width="230" height="30" rx="5"/><text class="s" x="135" y="153.3" text-anchor="middle">This is about billing.</text>
<path class="ln" d="M250,149 H302" marker-end="url(#b1103f)"/>
<rect class="bxa" x="304" y="134" width="50" height="30" rx="5"/><text class="s" x="329" y="153.3" text-anchor="middle">NLI</text>
<path class="la" d="M354,149 H366" marker-end="url(#b1103f2)"/>
<rect class="bx" x="368" y="139" width="24" height="20"/>
<rect class="bx" x="20" y="178" width="230" height="30" rx="5"/><text class="s" x="135" y="197.3" text-anchor="middle">This is about product.</text>
<path class="ln" d="M250,193 H302" marker-end="url(#b1103f)"/>
<rect class="bxa" x="304" y="178" width="50" height="30" rx="5"/><text class="s" x="329" y="197.3" text-anchor="middle">NLI</text>
<path class="la" d="M354,193 H366" marker-end="url(#b1103f2)"/>
<rect class="bx" x="368" y="183" width="38" height="20"/>
<text class="s ok" x="368" y="242">top score:</text>
<text class="s ok" x="368" y="260">shipping</text>
<text class="s m" x="20" y="242">premise goes into every pair;</text>
<text class="s m" x="20" y="260">bar = entailment score (sketch)</text>
</svg>
<figcaption>Each label becomes a hypothesis; the one the message most strongly entails is the predicted label.</figcaption>
</figure>

Major NLI datasets: **SNLI** (Stanford Natural Language Inference, 570K sentence pairs) and **MultiNLI** (Multi-Genre NLI, 433K pairs across ten genres). MultiNLI = one of GLUE benchmark tasks.

Hard NLI cases mirror hard human reasoning. Numerical reasoning ("The train arrives at 3:15" → entails "arrives in afternoon"?), world knowledge ("painting is by Picasso" → entails "cubist"?), multi-step inference — all remain challenging. Where models fail at entailment still active research area.

## Question Answering — Pointing vs. Generating

Customer asks ShopBot: "Does the warranty cover water damage?" ShopBot has warranty text paragraph to search. How answer?

Two fundamentally different approaches. Confusing them = common production bug source.

**Extractive QA** points to answer. Model reads question and passage, identifies contiguous span answering question. Answer always verbatim quote — model never generates new words. Like highlighter: model highlights relevant span, says "here's your answer."

Mechanics: model receives question and passage concatenated:

```text
[CLS] Does the warranty cover water damage? [SEP] Our standard warranty
covers manufacturing defects for 12 months. Water damage and physical
damage are not covered under any warranty plan. [SEP]
```

Two linear heads on top of transformer. One predicts **start position** of answer span. Other predicts **end position**. Each head scores every passage token. Softmax converts to probabilities. Model picks span with highest combined start-end probability — here: "Water damage and physical damage are not covered under any warranty plan."

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Passage tokens with two score bars. The start head scores every token and peaks at Water. The end head peaks at plan. The answer is the span from Water to plan."><title>Passage tokens with two score bars. The start head scores every token and peaks at Water. The end head peaks at plan. The answer is the span from Water to plan.</title><desc>One head picks the start token, the other the end token; the answer is the span between them.</desc>
<text class="h" x="20" y="22">Start head and end head over the passage</text>
<text class="s ac" x="20" y="46">start scores: peak at "Water"</text>
<rect class="bx" x="26.2" y="95" width="12" height="5"/>
<rect class="bx" x="20" y="104" width="24.4" height="26" rx="5"/><text class="s" x="32.2" y="121.3" text-anchor="middle">12</text>
<rect class="bx" x="69.0" y="88" width="12" height="12"/>
<rect class="bx" x="48.4" y="104" width="53.2" height="26" rx="5"/><text class="s" x="75" y="121.3" text-anchor="middle">months</text>
<rect class="bx" x="108.2" y="90" width="12" height="10"/>
<rect class="bx" x="105.6" y="104" width="17.2" height="26" rx="5"/><text class="s" x="114.2" y="121.3" text-anchor="middle">.</text>
<rect class="bxa" x="143.8" y="60" width="12" height="40"/>
<rect class="bx" x="126.8" y="104" width="46.0" height="26" rx="5"/><text class="s" x="149.8" y="121.3" text-anchor="middle">Water</text>
<rect class="bx" x="197.4" y="94" width="12" height="6"/>
<rect class="bx" x="176.8" y="104" width="53.2" height="26" rx="5"/><text class="s" x="203.4" y="121.3" text-anchor="middle">damage</text>
<rect class="bx" x="243.8" y="87" width="12" height="13"/>
<rect class="bx" x="234.0" y="104" width="31.6" height="26" rx="5"/><text class="s" x="249.8" y="121.3" text-anchor="middle">and</text>
<rect class="bx" x="297.4" y="89" width="12" height="11"/>
<rect class="bx" x="269.6" y="104" width="67.6" height="26" rx="5"/><text class="s" x="303.4" y="121.3" text-anchor="middle">physical</text>
<text class="s ok" x="20" y="150">end scores: peak at "plan"</text>
<rect class="bx" x="40.6" y="199" width="12" height="5"/>
<rect class="bx" x="20" y="208" width="53.2" height="26" rx="5"/><text class="s" x="46.6" y="225.3" text-anchor="middle">damage</text>
<rect class="bx" x="87.0" y="192" width="12" height="12"/>
<rect class="bx" x="77.2" y="208" width="31.6" height="26" rx="5"/><text class="s" x="93" y="225.3" text-anchor="middle">are</text>
<rect class="bx" x="122.6" y="194" width="12" height="10"/>
<rect class="bx" x="112.80000000000001" y="208" width="31.6" height="26" rx="5"/><text class="s" x="128.6" y="225.3" text-anchor="middle">not</text>
<rect class="bx" x="172.6" y="196" width="12" height="8"/>
<rect class="bx" x="148.4" y="208" width="60.4" height="26" rx="5"/><text class="s" x="178.6" y="225.3" text-anchor="middle">covered</text>
<rect class="bx" x="229.8" y="198" width="12" height="6"/>
<rect class="bx" x="212.8" y="208" width="46.0" height="26" rx="5"/><text class="s" x="235.8" y="225.3" text-anchor="middle">under</text>
<rect class="bx" x="272.6" y="191" width="12" height="13"/>
<rect class="bx" x="262.8" y="208" width="31.6" height="26" rx="5"/><text class="s" x="278.6" y="225.3" text-anchor="middle">any</text>
<rect class="bx" x="326.2" y="193" width="12" height="11"/>
<rect class="bx" x="298.40000000000003" y="208" width="67.6" height="26" rx="5"/><text class="s" x="332.2" y="225.3" text-anchor="middle">warranty</text>
<rect class="bxo" x="383.4" y="164" width="12" height="40"/>
<rect class="bx" x="370.0" y="208" width="38.8" height="26" rx="5"/><text class="s" x="389.4" y="225.3" text-anchor="middle">plan</text>
<rect class="bx" x="415.4" y="197" width="12" height="7"/>
<rect class="bx" x="412.8" y="208" width="17.2" height="26" rx="5"/><text class="s" x="421.4" y="225.3" text-anchor="middle">.</text>
<path class="la" d="M126.8,134 V140 H337.20000000000005"/>
<path class="la" d="M20,238 V244 H408.8 V238"/>
<text class="s ac" x="20" y="266">answer = tokens from start to end,</text>
<text class="s ac" x="20" y="284">copied word for word from the passage</text>
</svg>
<figcaption>One head picks the start token, the other the end token; the answer is the span between them.</figcaption>
</figure>

**SQuAD** (Stanford Question Answering Dataset) popularized this approach. SQuAD 1.1: 100K+ question-answer pairs, every question answerable from passage. SQuAD 2.0 twist: some questions unanswerable, model must learn to say "I don't know" — harder than finding answer when it exists.

**Abstractive QA** generates answer in own words. Instead of pointing to span, model reads question and context, produces new text via encoder-decoder (T5, BART, or LLM). Answer might paraphrase, combine info from multiple sentences, or express same fact differently.

Tradeoff: trust vs. fluency. Extractive QA gives provenance — always point to where answer came from. Abstractive QA gives natural, conversational answers — but can **hallucinate**, generating fluent text unsupported by source. Legal/medical where traceability matters → extractive safer. Chatbots where naturalness matters → abstractive default.

**Open-domain QA** goes further: no passage provided. Model must find answer from large corpus — all of Wikipedia, or company's entire knowledge base. Standard architecture: **retrieve-then-read pipeline** — retriever fetches most relevant passages, reader extracts or generates answer. This = pattern behind **retrieval-augmented generation (RAG)**, covered later.

Extractive QA = "pointing" — span classification predicting start/end positions. Abstractive QA = "rewriting" — seq2seq generating new text. Same question, different architecture shapes.

## Summarization — Pruning vs. Rewriting

ShopBot has long complaint thread — fifteen back-and-forth messages between customer and two agents. Manager needs three-sentence summary. Same extractive-vs.-abstractive split from QA appears here.

**Extractive summarization** selects most important sentences from original, concatenates them. Text never rewritten — only pruned. Classic algorithm: **TextRank**, analogous to Google's PageRank. Build graph where each sentence = node. Edges weighted by similarity (cosine similarity of TF-IDF vectors). Run PageRank-like algorithm scoring sentence importance — sentences similar to many important sentences get high scores. Pick top-N. That's your summary.

PageRank: web pages important if many important pages link to them. TextRank: sentences important if many important sentences similar to them. Same logic, different domain.

**Abstractive summarization** generates new text capturing document meaning. Seq2seq task: encoder reads document, decoder generates summary token by token. **BART** pretrained by corrupting text (deleting, shuffling, masking sentences) and learning to reconstruct — pretraining objective directly mirrors summarization skill. **Pegasus** went further: masked entire sentences during pretraining, trained model to generate them — even closer to downstream task.

Evaluation: **ROUGE scores** (Recall-Oriented Understudy for Gisting Evaluation). ROUGE-1 = unigram overlap between generated and reference summary. ROUGE-2 = bigram overlap. ROUGE-L = longest common subsequence. ROUGE limitation: two summaries expressing same meaning with different words score poorly. Newer metrics like **BERTScore** compare via embedding similarity rather than word overlap — better captures semantic equivalence.

LLM-based summarization now default for many applications. But processing millions of documents — summarizing every support thread in company history — fine-tuned BART at 400M params orders of magnitude cheaper than 100B+ model API calls. Architecture choice always returns to tradeoff: quality, cost, scale.

## Coreference Resolution — The Glue of Document Understanding

ShopBot support thread illustrating subtle problem:

```text
Customer: "I bought a laptop last week. It arrived with a cracked screen."
Agent: "I'm sorry about that. We'll send you a replacement."
Customer: "When will it arrive?"
```

"It" appears three times. First "it" = laptop. Second "it" (agent's implicit context) = replacement. Third "it" = replacement, not laptop. Human instantly connects dots. Machine needs same to answer "When will it arrive?" correctly.

**Coreference resolution** = figuring out which mentions refer to same real-world entity. "The laptop," "it" (first), "a laptop" = one cluster. "A replacement" and "it" (third) = another cluster. Two stages: **mention detection** (find all noun phrases, pronouns, named entities that could refer to something) and **mention clustering** (group ones referring to same thing).

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="The support thread with mentions boxed. a laptop and It form cluster 1. a replacement and the later it form cluster 2."><title>The support thread with mentions boxed. a laptop and It form cluster 1. a replacement and the later it form cluster 2.</title><desc>Coreference links each mention to the thing it means: the first "It" is the laptop, the last "it" is the replacement.</desc>
<text class="h" x="20" y="20">Which mentions mean the same thing?</text>
<rect class="bxa" x="117.8" y="34" width="73.2" height="22" rx="3"/>
<rect class="bxa" x="42.2" y="64" width="22.8" height="22" rx="3"/>
<rect class="bxo" x="168.2" y="108" width="115.2" height="22" rx="3"/>
<rect class="bxo" x="126.2" y="152" width="22.8" height="22" rx="3"/>
<text class="mono" x="20.0" y="50">C: I bought a laptop last week.</text>
<text class="mono" x="45.2" y="80">It arrived with a cracked screen.</text>
<text class="mono" x="20.0" y="124">A: We'll send you a replacement.</text>
<text class="mono" x="20.0" y="168">C: When will it arrive?</text>
<path class="la" d="M154.4,56 L53.6,64"/>
<path class="lo" d="M225.8,130 L137.6,152"/>
<text class="s ac" x="20" y="208">cluster 1: a laptop, It</text>
<text class="s ok" x="20" y="228">cluster 2: a replacement, it</text>
<text class="s m" x="20" y="252">Same word "it", two different things.</text>
</svg>
<figcaption>Coreference links each mention to the thing it means: the first "It" is the laptop, the last "it" is the replacement.</figcaption>
</figure>

Classical systems: hand-crafted features — pronoun gender match candidate antecedent? Numbers agree (singular vs. plural)? Distance in text? Feature-based systems brittle. "The CEO" and "she" co-refer only if you know CEO is female — info might not appear in local context.

Landmark neural approach: **end-to-end model by Lee et al. (2017)**. Instead of pipeline (detect mentions then cluster), does both jointly. Considers every possible span as potential mention, scores each span's "mentionness," ranks all possible antecedents. Key innovation: mention detection and clustering in one pass — errors don't propagate. Uses span representations — why SpanBERT became preferred backbone for coreference.

Why coreference matters for ShopBot? Almost every other task depends on it. Summarization can't produce coherent summary without knowing "it" and "the laptop" = same thing. QA can't connect info across sentences. Relation extraction can't build knowledge graph when entities referred to by pronouns. Coreference = glue holding document-level understanding together.

Coreference scoring metrics (MUC, B³, CEAF, LEA) each measure different cluster quality aspects, can disagree with each other. Fine-grained clustering decisions remain genuinely hard, even for SOTA models.

## Relation Extraction — Building Knowledge from Text

NER tells us "Austin, TX" = location, "phone case" = product. But doesn't tell relationship between them. **Relation extraction** fills gap: given entities in sentence, identify semantic relationship connecting them.

From ShopBot message "I ordered a phone case from Austin, TX and it hasn't arrived," relation extraction produces triple: ("phone case", *ordered\_from*, "Austin, TX"). How knowledge graphs get built — every fact in Wikidata or Google's Knowledge Graph either hand-curated or extracted from text.

Simplest: **supervised relation extraction** — label training set with entity pairs and relationships, train classifier. Features: entities themselves, words between them, dependency path in parse tree, entity types. Person + location more likely linked by "born\_in" than "manufactured\_by." Downside: can only extract relationship types labeled in training. Labeled data expensive.

**Distant supervision** = clever workaround. Take existing knowledge base (Wikidata), find all entity pairs with known relationship, search large corpus for sentences mentioning both entities. Assume — often incorrectly but usefully on average — those sentences express known relationship. Gives noisy but abundant training data without manual labeling. Noise = price of scale.

Modern neural approaches: encode sentence with transformer, insert special **marker tokens** around entities helping model attend to boundaries:

```text
Input: [CLS] I ordered a [E1] phone case [/E1] from [E2] Austin, TX [/E2] [SEP]

The model sees exactly where each entity starts and ends,
attends to the tokens between and around them, and classifies
the relationship between E1 and E2.
```

Relation extraction = sequence classification with twist: classify relationship between specific entity pair, not whole document. Shape still "one input, one label" — but input is entity-pair-aware.

## The Benchmarks: GLUE, SuperGLUE, and SQuAD

Tasks aren't measured in isolation. Field converged on standardized benchmarks comparing models across tasks. Understanding benchmarks essential — nearly every NLP paper references them.

**GLUE** (General Language Understanding Evaluation), introduced 2018, collection of nine tasks:

| Task | What it tests | Shape |
|---|---|---|
| CoLA | Linguistic acceptability (is this grammar okay?) | Sequence classification |
| SST-2 | Sentiment (positive/negative) | Sequence classification |
| MRPC | Paraphrase detection (same meaning?) | Sentence-pair classification |
| QQP | Question equivalence (same question?) | Sentence-pair classification |
| STS-B | Semantic similarity (how similar, 0-5?) | Sentence-pair regression |
| MNLI | Natural language inference (3-way) | Sentence-pair classification |
| QNLI | QA as entailment (does the sentence contain the answer?) | Sentence-pair classification |
| RTE | Textual entailment (2-way) | Sentence-pair classification |
| WNLI | Winograd schema (coreference) | Sentence-pair classification |

Pattern: most GLUE tasks = **sequence classification** or **sentence-pair classification** — sorting tasks. GLUE designed to test language understanding. Classification = cleanest way to measure understanding without text generation confounds.

BERT demolished GLUE leaderboard in 2018. Within year, models surpassed estimated human performance. Benchmark became too easy.

**SuperGLUE** (2019) raised bar with harder tasks: **BoolQ** (yes/no reading comprehension), **CB** (commitment bank — nuanced 3-way entailment, few training examples), **COPA** (causal reasoning), **WiC** (word-in-context — same word same meaning in two sentences?), **WSC** (Winograd Schema Challenge — coreference requiring world knowledge), **MultiRC** (multi-sentence reading comprehension), **ReCoRD** (reading comprehension with commonsense). SuperGLUE requires deeper reasoning: commonsense, causal thinking, world knowledge — surface-level pattern matching can't solve.

**SQuAD** (Stanford Question Answering Dataset) = benchmark for extractive QA. Version 1.1: 100K+ question-answer pairs, every question answerable from passage. Version 2.0: mixed in 50K+ unanswerable questions — forcing models to learn "I don't know." Scores: exact match (EM, percentage matching ground truth exactly) and F1 (average word-level overlap between prediction and ground truth).

Benchmarks have real limitations. High GLUE scores ≠ model understands language deeply — models exploit dataset artifacts, spurious correlations, annotation biases. SuperGLUE harder, but still falls short of human reasoning. Benchmarks measure specific capability slice, not general understanding. Useful as thermometers, not definitions of intelligence.

## Recall

1. What are the three shapes of NLP tasks?
2. Why does BIO tagging need a B tag?
3. How can NLI be used for zero-shot text classification?
4. What is the tradeoff between extractive and abstractive QA?
5. Why was SuperGLUE introduced?

<details><summary>Answers</summary>

1. Sequence classification (one label for the whole input: sorting), token classification (one label per token: coloring), and sequence-to-sequence (generate a new output sequence: rewriting).
2. Without it, consecutive entities of the same type would merge. In "I visited Austin TX and Dallas TX", the B tag on "Dallas" marks a new entity, separate from the previous one.
3. For each candidate label, make a hypothesis such as "This message is about shipping" and use the message as the premise. The label with the highest entailment score wins.
4. Extractive QA points to a verbatim span (start and end heads), so it gives provenance. Abstractive QA writes the answer in its own words, which is more natural but can hallucinate.
5. BERT demolished the GLUE leaderboard in 2018 and models passed estimated human performance within a year. SuperGLUE (2019) added harder tasks needing commonsense, causal reasoning and world knowledge.

</details>

## Related on BackpropBytes

- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
- [08 NLP & Applications](../parts/08-nlp-applications.html)
- [08 NLP & Applications · Full syllabus](../syllabus/08-nlp-applications.html)
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
