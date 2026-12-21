# Nice to Know

*Linguistics · Multimodal · Reasoning · Safety · Tools*

## Idea

Real NLP systems go past plain text in and text out. Through one support bot, this section shows parsing, many languages, images, page layout, speech, prompting, reasoning, safety rules and tool calls.

## Picture

```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Support bot; Parsing constituency and dependency; Many languages mBERT, XLM-R; Images CLIP, Flamingo; Documents LayoutLM; Speech Whisper; ...
  A["Support bot"] --> B["Parsing<br/>constituency and dependency"]
  A --> C["Many languages<br/>mBERT, XLM-R"]
  A --> D["Images<br/>CLIP, Flamingo"]
  A --> E["Documents<br/>LayoutLM"]
  A --> F["Speech<br/>Whisper"]
  A --> G["Prompting<br/>and chain-of-thought"]
  A --> H["Constitutional AI<br/>RLAIF"]
  A --> I["Tool use<br/>function calling"]
```

NLP in practice goes far beyond text-in-text-out. System handling customer messages in multiple languages, receipt photos, voice recordings, and policy-based reasoning at once needs more than basic text classifier.

This section covers edges of core NLP: language structure beyond word sequences, models transferring across languages, text meeting images and audio, and ways to push language models to reason, stay safe, and call external tools. Not footnotes. Pieces that turn basic text classifier into system that works in messy real world.

## Linguistic Structure: Parsing Sentences

Building customer support bot. Customer writes: "The defective battery in my new laptop died." Bot must know "defective" describes "battery," "my new laptop" gives location, and "died" names event. Bag-of-words model sees eight unrelated tokens. Parser sees structure.

Two main ways diagram sentence. Each reveals different thing.

**Constituency parsing** — also called phrase structure parsing — asks: "How do words group into phrases, and how do phrases nest inside larger phrases?" Output: tree. Bottom level holds words. Higher levels hold groups: "The defective battery" becomes Noun Phrase (NP). "in my new laptop" becomes Prepositional Phrase (PP). "died" is Verb Phrase (VP). Phrases nest upward to single root node labeled S for "sentence." Grammar behind this is **context-free grammar** (CFG), defining rules like S → NP VP and NP → Det Adj N.

Like Russian nesting dolls. Smallest doll = word. Next doll = phrase holding words. Biggest doll = sentence holding phrases. Each doll fits inside one bigger doll.

**Dependency parsing** takes different angle. Instead of asking "what groups together," it asks "what depends on what?" Every word has one parent — word it modifies or depends on. Result: directed graph with labeled grammatical relationships. "battery" is *subject* of "died," "defective" is *adjectival modifier* of "battery," "laptop" is *object* of "in." Root is main verb — "died."

Like organizational chart. CEO (main verb) sits on top. Every employee (word) reports to one manager. Edge label shows role.

For support bot, dependency parsing is usually more practical. To extract that battery died, we need subject-verb link — "battery → died" — one edge in dependency tree. Constituency tree makes us climb through nested phrases for same fact. That is why tools like spaCy default to dependency parsing. It gives who-did-what-to-whom structure needed for downstream tasks like information extraction and relation identification.

<figure class="dg">
<svg viewBox="0 0 480 412" role="img" aria-label="Top: a constituency tree; S splits into NP and VP, the NP into The defective battery and the PP in my new laptop, the VP into died. Bottom: dependency arcs; died is the root, battery is its subject, The and defective modify battery, in attaches to battery, laptop is the object of in, and my and new modify laptop."><title>Top: a constituency tree; S splits into NP and VP, the NP into The defective battery and the PP in my new laptop, the VP into died. Bottom: dependency arcs; died is the root, battery is its subject, The and defective modify battery, in attaches to battery, laptop is the object of in, and my and new modify laptop.</title><desc>Constituency groups words into nested phrases. Dependency links each word to one head; the subject link battery → died is a single edge.</desc>
<defs><marker id="b1105a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Constituency: nested phrases</text>
<path class="ln" d="M240,60 L130,82 M240,60 L420,82 M130,106 L96,128 M130,106 L250,128 M420,106 V128"/>
<rect class="bxa" x="229.4" y="36" width="21.2" height="24" rx="5"/><text class="s" x="240" y="52.3" text-anchor="middle">S</text>
<rect class="bx" x="115.8" y="82" width="28.4" height="24" rx="5"/><text class="s" x="130" y="98.3" text-anchor="middle">NP</text>
<rect class="bx" x="405.8" y="82" width="28.4" height="24" rx="5"/><text class="s" x="420" y="98.3" text-anchor="middle">VP</text>
<path class="ln" d="M96,152 V160 M250,152 V160"/>
<rect class="bx" x="81.8" y="128" width="28.4" height="24" rx="5"/><text class="s" x="96" y="144.3" text-anchor="middle">NP</text>
<rect class="bx" x="235.8" y="128" width="28.4" height="24" rx="5"/><text class="s" x="250" y="144.3" text-anchor="middle">PP</text>
<rect class="bxo" x="398.6" y="128" width="42.8" height="24" rx="5"/><text class="s" x="420" y="144.3" text-anchor="middle">died</text>
<text class="s" x="96" y="176" text-anchor="middle">The defective battery</text>
<text class="s" x="250" y="176" text-anchor="middle">in my new laptop</text>
<line class="gr" x1="20" y1="196" x2="460" y2="196"/>
<text class="h" x="20" y="220">Dependency: who depends on whom</text>
<text class="s" x="30" y="378" text-anchor="middle">The</text>
<text class="s" x="96" y="378" text-anchor="middle">defective</text>
<text class="s ac" x="176" y="378" text-anchor="middle">battery</text>
<text class="s" x="232" y="378" text-anchor="middle">in</text>
<text class="s" x="272" y="378" text-anchor="middle">my</text>
<text class="s" x="318" y="378" text-anchor="middle">new</text>
<text class="s" x="386" y="378" text-anchor="middle">laptop</text>
<text class="s ok" x="450" y="378" text-anchor="middle">died</text>
<path class="la" d="M450,360 C450,258.7 182,258.7 182,362" marker-end="url(#b1105a)"/><text class="s" x="316.0" y="279" text-anchor="middle">nsubj</text>
<path class="ln" d="M166,360 C166,293.3 30,293.3 30,362" marker-end="url(#b1105a)"/><text class="s" x="98.0" y="305" text-anchor="middle">det</text>
<path class="ln" d="M170,360 C170,325.3 96,325.3 96,362" marker-end="url(#b1105a)"/><text class="s" x="133.0" y="329" text-anchor="middle">amod</text>
<path class="ln" d="M186,360 C186,328.0 232,328.0 232,362" marker-end="url(#b1105a)"/><text class="s" x="209.0" y="331" text-anchor="middle">prep</text>
<path class="ln" d="M236,360 C236,290.7 394,290.7 394,362" marker-end="url(#b1105a)"/><text class="s" x="315.0" y="303" text-anchor="middle">pobj</text>
<path class="ln" d="M376,360 C376,314.7 272,314.7 272,362" marker-end="url(#b1105a)"/><text class="s" x="324.0" y="321" text-anchor="middle">poss</text>
<path class="ln" d="M384,360 C384,338.7 318,338.7 318,362" marker-end="url(#b1105a)"/><text class="s" x="351.0" y="339" text-anchor="middle">amod</text>
<text class="s ok" x="450" y="248" text-anchor="middle">root</text>
<path class="lo" d="M450,254 V360"/>
<text class="s m" x="20" y="400">One edge, battery → died, gives who did what.</text>
</svg>
<figcaption>Constituency groups words into nested phrases. Dependency links each word to one head; the subject link battery → died is a single edge.</figcaption>
</figure>

Limitation: both parsers assume single, well-formed language. They assume grammar rules hold. Customer message like "battery dead laptop won't turn on pls help" — no verb agreement, no articles, telegram-style abbreviations — makes parsers struggle. Real text is messy. Parsing helps when you need precise structure from reasonably well-formed sentences. For rest, need other approaches.

## Cross-Lingual Transfer: One Model, Many Languages

Support bot gets new requirement: handle Spanish and Japanese with English. Naive plan: train three separate models. That means three labeled datasets, three training pipelines, three bug sets. Need better way.

Better way exists. **Multilingual BERT** (mBERT) trained on Wikipedia dumps from 104 languages at once, with no explicit alignment. No parallel sentences. No translation dictionaries. Training stayed same as regular BERT — masked language modeling — except data came from many languages. Result: model learned similar vectors for similar meanings across languages. Train sentiment classifier in English, run it on Spanish text, and it works. Not perfect. Still striking for zero Spanish examples.

Reason this works without parallel data: shared subword vocabulary. Byte-pair encoding finds common character sequences across all 104 languages. Many languages share roots, borrowed words, numbers, and punctuation. Word "internet" appears in many languages with near-identical spelling. Overlapping tokens act as anchor points, pulling representations toward shared space. Not perfect space. Close enough for transfer.

**XLM-RoBERTa** (XLM-R) pushed further. It trained on CommonCrawl data across 100+ languages, using RoBERTa improvements like dynamic masking, larger batches, and longer training. XLM-R is current cross-lingual workhorse. Pattern is simple: fine-tune on English labeled data, deploy on any supported language. Name: **zero-shot cross-lingual transfer**.

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="English labeled data fine-tunes XLM-R. The same model then runs on German, Spanish and Japanese with no labels in those languages. German works well, Spanish works, Japanese is weaker."><title>English labeled data fine-tunes XLM-R. The same model then runs on German, Spanish and Japanese with no labels in those languages. German works well, Spanish works, Japanese is weaker.</title><desc>Fine-tune once on English, run on other languages; transfer is best for languages close to English.</desc>
<defs><marker id="b1105b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1105b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b1105b3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="36" width="150" height="30" rx="5"/><text class="s" x="95" y="55.3" text-anchor="middle">English labels</text>
<path class="la" d="M170,51 H196" marker-end="url(#b1105b)"/>
<rect class="bxa" x="198" y="30" width="150" height="42" rx="5"/><text class="s" x="273" y="55.3" text-anchor="middle">fine-tune XLM-R</text>
<path class="la" d="M273,72 V195"/>
<text class="s m" x="285" y="92">no labels in these:</text>
<path class="lo" d="M273,115 H286" marker-end="url(#b1105b2)"/>
<rect class="bxo" x="288" y="100" width="90" height="30" rx="5"/><text class="s" x="333" y="119.3" text-anchor="middle">German</text>
<text class="s ok" x="20" y="120">works well: same script</text>
<path class="lo" d="M273,155 H286" marker-end="url(#b1105b2)"/>
<rect class="bxo" x="288" y="140" width="90" height="30" rx="5"/><text class="s" x="333" y="159.3" text-anchor="middle">Spanish</text>
<text class="s ok" x="20" y="160">works, not perfect</text>
<path class="lw" d="M273,195 H286" marker-end="url(#b1105b3)"/>
<rect class="bxw" x="288" y="180" width="90" height="30" rx="5"/><text class="s" x="333" y="199.3" text-anchor="middle">Japanese</text>
<text class="s wa" x="20" y="200">weaker: script, order</text>
<line class="gr" x1="20" y1="226" x2="460" y2="226"/>
<text class="s m" x="20" y="250">Why: a shared subword vocab. Tokens like "internet"</text>
<text class="s m" x="20" y="268">and numbers anchor one space for 100+ languages.</text>
<text class="s m" x="20" y="292">~7,000 languages; only a few hundred well covered</text>
</svg>
<figcaption>Fine-tune once on English, run on other languages; transfer is best for languages close to English.</figcaption>
</figure>

Nesting-doll analogy still fits, at bigger scale. Outside looks different — different languages. Inside structure stays similar — shared semantic representations. That is what multilingual models build.

Catch: transfer quality drops for languages far from training-heavy ones. English-to-German works well: same script, similar structure. English-to-Japanese is weaker: different script, word order, morphology. Out of roughly 7,000 world languages, only few hundred get meaningful training representation. Cross-lingual transfer is powerful, not magic. It reflects data bias.

## Code-Switching: When Languages Collide Mid-Sentence

In many regions, people do not use one language at time. Customer in Miami might write: "My order no ha llegado, can you check the tracking?" Sentence is half English, half Spanish. This is **code-switching** — alternating between two or more languages inside one utterance. Not mistake. Natural, systematic behavior used by hundreds of millions of bilingual speakers.

And it breaks most NLP pipeline.

First problem: tokenization. Subword tokenizers train on monolingual corpora. When they see "no ha llegado, can you," they may split Spanish words into strange subtokens because those patterns were rare in training data. Second problem: almost no labeled code-switched training data exists. Multilingual models like mBERT trained on separate documents per language, not sentences switching mid-stream. Third problem: grammar. Code-switched sentences follow their own syntactic patterns, not clean match for either language.

Current approaches: create synthetic code-switched data, add language identification as token-level auxiliary task, and build tokenizers aware of script boundaries. Benchmarks like LinCE and GLUECoS are starting to standardize evaluation. Problem is still genuinely unsolved in NLP. Good reminder: language is living, evolving thing. Single model will not pin it down cleanly.

## Multimodal NLP: Where Text Meets Vision

Support bot gets another upgrade: customers can send photos of damaged products with complaints. We need model that understands both text like "this arrived cracked" and image showing broken screen. This is domain of **multimodal models** — systems processing more than one input type.

Model that made this mainstream is **CLIP** (Contrastive Language-Image Pretraining), released by OpenAI in 2021. Architecture is straightforward. CLIP has two encoders: image encoder, usually Vision Transformer, and text encoder, a 12-layer Transformer much like BERT using byte-pair encoding. Each encoder maps input to vector in same shared embedding space — 512-dimensional space where images and text coexist.

Training is key move. Take batch of 32,768 image-text pairs scraped from internet. Compute embedding for each image and each caption. Training objective is **contrastive**: push image embedding toward matching caption embedding, away from 32,767 non-matching captions. Loss function is **InfoNCE**, basically massive softmax over pairings in batch. After training on 400 million image-text pairs, CLIP can match images to text descriptions it never saw before — zero-shot image classification by comparing image embedding with candidate labels like "a photo of a dog" and "a photo of a cat." For support bot, CLIP text encoder is key piece. It embeds text into space where visual concepts matter. "Cracked screen" and photo of cracked screen land near each other. Foundation for multimodal search, content moderation, and automated damage assessment.

<figure class="dg">
<svg viewBox="0 0 480 356" role="img" aria-label="A 4 by 4 grid of images I1 to I4 against captions T1 to T4, each embedded in a shared 512-dimensional space. The diagonal cells are true pairs and are pulled up; all other cells are pushed down."><title>A 4 by 4 grid of images I1 to I4 against captions T1 to T4, each embedded in a shared 512-dimensional space. The diagonal cells are true pairs and are pulled up; all other cells are pushed down.</title><desc>CLIP scores every image against every caption in the batch; training raises the true pairs on the diagonal and lowers the rest.</desc>
<defs><marker id="b1105c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="190" y="30" width="264" height="28" rx="5"/><text class="s" x="322" y="48.3" text-anchor="middle">text encoder → 512-d</text>
<rect class="bxa" x="20" y="96" width="100" height="136" rx="5"/><text class="s" x="70" y="168.3" text-anchor="middle"></text>
<text class="s" x="70" y="160" text-anchor="middle">image</text>
<text class="s" x="70" y="178" text-anchor="middle">encoder</text>
<text class="s" x="70" y="196" text-anchor="middle">→ 512-d</text>
<text class="s" x="223.0" y="84" text-anchor="middle">T1</text>
<text class="s" x="289.0" y="84" text-anchor="middle">T2</text>
<text class="s" x="355.0" y="84" text-anchor="middle">T3</text>
<text class="s" x="421.0" y="84" text-anchor="middle">T4</text>
<text class="s" x="160" y="118" text-anchor="middle">I1</text>
<rect class="bxo" x="190" y="96" width="66" height="34"/>
<text class="s ok" x="223.0" y="118" text-anchor="middle">match</text>
<rect class="bx" x="256" y="96" width="66" height="34"/>
<text class="s m" x="289.0" y="118" text-anchor="middle">·</text>
<rect class="bx" x="322" y="96" width="66" height="34"/>
<text class="s m" x="355.0" y="118" text-anchor="middle">·</text>
<rect class="bx" x="388" y="96" width="66" height="34"/>
<text class="s m" x="421.0" y="118" text-anchor="middle">·</text>
<text class="s" x="160" y="152" text-anchor="middle">I2</text>
<rect class="bx" x="190" y="130" width="66" height="34"/>
<text class="s m" x="223.0" y="152" text-anchor="middle">·</text>
<rect class="bxo" x="256" y="130" width="66" height="34"/>
<text class="s ok" x="289.0" y="152" text-anchor="middle">match</text>
<rect class="bx" x="322" y="130" width="66" height="34"/>
<text class="s m" x="355.0" y="152" text-anchor="middle">·</text>
<rect class="bx" x="388" y="130" width="66" height="34"/>
<text class="s m" x="421.0" y="152" text-anchor="middle">·</text>
<text class="s" x="160" y="186" text-anchor="middle">I3</text>
<rect class="bx" x="190" y="164" width="66" height="34"/>
<text class="s m" x="223.0" y="186" text-anchor="middle">·</text>
<rect class="bx" x="256" y="164" width="66" height="34"/>
<text class="s m" x="289.0" y="186" text-anchor="middle">·</text>
<rect class="bxo" x="322" y="164" width="66" height="34"/>
<text class="s ok" x="355.0" y="186" text-anchor="middle">match</text>
<rect class="bx" x="388" y="164" width="66" height="34"/>
<text class="s m" x="421.0" y="186" text-anchor="middle">·</text>
<text class="s" x="160" y="220" text-anchor="middle">I4</text>
<rect class="bx" x="190" y="198" width="66" height="34"/>
<text class="s m" x="223.0" y="220" text-anchor="middle">·</text>
<rect class="bx" x="256" y="198" width="66" height="34"/>
<text class="s m" x="289.0" y="220" text-anchor="middle">·</text>
<rect class="bx" x="322" y="198" width="66" height="34"/>
<text class="s m" x="355.0" y="220" text-anchor="middle">·</text>
<rect class="bxo" x="388" y="198" width="66" height="34"/>
<text class="s ok" x="421.0" y="220" text-anchor="middle">match</text>
<path class="la" d="M120,164 H146" marker-end="url(#b1105c)"/>
<text class="s" x="20" y="262">cell = image · text similarity</text>
<text class="s ok" x="20" y="282">diagonal (true pair): pull up</text>
<text class="s wa" x="20" y="302">all other cells: push down</text>
<text class="s m" x="20" y="326">real batch: 32,768 pairs, so each image</text>
<text class="s m" x="20" y="344">has 1 match and 32,767 wrong captions</text>
</svg>
<figcaption>CLIP scores every image against every caption in the batch; training raises the true pairs on the diagonal and lowers the rest.</figcaption>
</figure>

**Flamingo**, from DeepMind, took different route. Instead of two separate encoders, Flamingo injects visual information into frozen language model through cross-attention layers called **Perceiver Resampler** blocks. Feed sequence of images mixed with text — like conversation with screenshots — and model reasons over both together. Flamingo showed strong few-shot multimodal learning: give two "image → description" examples, then generalize to new images without fine-tuning.

Limitation of current multimodal models: compositionality. CLIP understands "a red car" and "a blue house" but struggles with "a blue car in front of a red house." Model learns concept-image associations, but spatial relationships and composed scenes stay hard.

## Document Understanding: Reading the Layout

Now customer uploads receipt photo for refund. Standard NLP model would OCR text and see something like: "Apple $1 3 Banana $2 1 Total $5." Spatial information — columns, price alignment, "Total" label at bottom — disappears. Model cannot tell that "$1" belongs to "Apple" instead of "Banana."

**LayoutLM**, developed by Microsoft, fixes this by adding spatial position to input. Standard BERT takes three inputs per token: word embedding, segment embedding, and position embedding for sequence position. LayoutLM adds fourth input: **2D spatial embedding** encoding bounding box coordinates [x₀, y₀, x₁, y₁] for where word appears on page. All four embeddings are summed before Transformer encoder.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Left: a receipt with rows Apple $1 times 3, Banana $2 times 1 and Total $5; the word Apple has a bounding box x0, y0, x1, y1. Right: the word, segment, 1-D position and 2-D box embeddings are summed and fed to the Transformer."><title>Left: a receipt with rows Apple $1 times 3, Banana $2 times 1 and Total $5; the word Apple has a bounding box x0, y0, x1, y1. Right: the word, segment, 1-D position and 2-D box embeddings are summed and fed to the Transformer.</title><desc>LayoutLM adds a fourth embedding, the word's box on the page, so the model sees that Apple and $1 share a line.</desc>
<defs><marker id="b1105d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Receipt: position carries meaning</text>
<rect class="bx" x="20" y="36" width="190" height="140" rx="4"/>
<text class="s" x="120" y="68">$1</text><text class="s m" x="166" y="68">×3</text>
<text class="s" x="32" y="100">Banana</text>
<text class="s" x="120" y="100">$2</text><text class="s m" x="166" y="100">×1</text>
<text class="s" x="32" y="150">Total</text>
<text class="s" x="120" y="150">$5</text><text class="s m" x="166" y="150"></text>
<rect class="bxa" x="28" y="54" width="44" height="20" rx="2"/>
<text class="s ac" x="32" y="70">Apple</text>
<path class="la dash" d="M30,82 H186"/>
<text class="s ac" x="20" y="198">box [x₀, y₀, x₁, y₁]</text>
<text class="s m" x="20" y="216">same line → same row</text>
<rect class="bx" x="250" y="40" width="140" height="30" rx="5"/><text class="s" x="320" y="59.3" text-anchor="middle">word: Apple</text>
<path class="ln" d="M390,55 L415,120"/>
<rect class="bx" x="250" y="80" width="140" height="30" rx="5"/><text class="s" x="320" y="99.3" text-anchor="middle">segment</text>
<path class="ln" d="M390,95 L415,120"/>
<rect class="bx" x="250" y="120" width="140" height="30" rx="5"/><text class="s" x="320" y="139.3" text-anchor="middle">1-D position</text>
<path class="ln" d="M390,135 L415,120"/>
<rect class="bxa" x="250" y="160" width="140" height="30" rx="5"/><text class="s" x="320" y="179.3" text-anchor="middle">2-D box</text>
<path class="ln" d="M390,175 L415,120"/>
<circle class="bxa" cx="428" cy="120" r="13"/><text class="l" x="428" y="126" text-anchor="middle">+</text>
<path class="la" d="M428,133 V206" marker-end="url(#b1105d)"/>
<rect class="bxo" x="330" y="208" width="140" height="30" rx="5"/><text class="s" x="400" y="227.3" text-anchor="middle">Transformer</text>
</svg>
<figcaption>LayoutLM adds a fourth embedding, the word's box on the page, so the model sees that Apple and $1 share a line.</figcaption>
</figure>

So model knows more than "Apple" and "$1" appearing in same document. It knows they sit on same horizontal line. It can learn that vertically aligned tokens in one column share relationship. It can learn that "Total" at bottom of receipt plays different role from "Total" inside prose paragraph.

Like adding office locations to org chart. Knowing two employees sit next to each other tells you something about working relationship, even when formal reporting lines do not connect them. Spatial signal is that strong.

LayoutLMv2 extended this with visual features from document image like font size, bolding, and color. LayoutLMv3 unified text, layout, and image in one pretraining framework. These models dominate benchmarks for form understanding (FUNSD), receipt extraction (SROIE), and document classification — boring-looking but highly valuable paperwork automation.

## Speech-Text Integration: Hearing Words

Support bot's final sensory upgrade: voice input. Customer calls and describes problem. We need spoken words converted to text. This is **automatic speech recognition** (ASR). Model that made it feel accessible is OpenAI's **Whisper**.

Whisper is encoder-decoder Transformer. Encoder side converts raw audio into **log-mel spectrogram** — 2D representation with time on one axis, frequency on other, and intensity showing loudness per frequency over time. Think heat map of sound. Transformer encoder layers compress this spectrogram into sequence of hidden representations — distilled summary of what was said.

Decoder is autoregressive, generating text one token at time. At each step, it attends to encoded audio through cross-attention and to already generated tokens through masked self-attention. Output is plain-text transcript.

<figure class="dg">
<svg viewBox="0 0 480 328" role="img" aria-label="A 30-second audio chunk becomes a log-mel spectrogram, a grid of time by frequency. Encoder layers turn it into hidden states. The decoder reads them through cross-attention and writes one token at a time, feeding each token back."><title>A 30-second audio chunk becomes a log-mel spectrogram, a grid of time by frequency. Encoder layers turn it into hidden states. The decoder reads them through cross-attention and writes one token at a time, feeding each token back.</title><desc>Whisper turns sound into a spectrogram, encodes it, and decodes text one token at a time.</desc>
<defs><marker id="b1105e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1105e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">audio, 30-second chunk</text>
<path class="ln" d="M20,48 L26,54.63636363636363 L32,37.72727272727273 L38,51.90909090909091 L44,40.45454545454545 L50,59.18181818181818 L56,43.18181818181818 L62,56.45454545454545 L68,35.90909090909091 L74,53.72727272727273 L80,38.63636363636364 L86,51.0 L92,41.36363636363637 L98,58.27272727272727 L104,44.09090909090909 L110,55.54545454545455 L116,36.81818181818182 L122,52.81818181818182 L128,39.54545454545455 L134,60.09090909090909 L140,42.27272727272727 L146,57.36363636363636 L152,45.0 L158,54.63636363636363 L164,37.72727272727273 L170,51.90909090909091 L176,40.45454545454545 L182,59.18181818181818 L188,43.18181818181818 L194,56.45454545454545"/>
<path class="ln" d="M200,48 H226" marker-end="url(#b1105e2)"/>
<text class="s m" x="232" y="22">log-mel spectrogram</text>
<rect class="bxa" x="232" y="30" width="18" height="8"/>
<rect class="bx" x="232" y="38" width="18" height="8"/>
<rect class="bx" x="232" y="46" width="18" height="8"/>
<rect class="bxa" x="232" y="54" width="18" height="8"/>
<rect class="bx" x="232" y="62" width="18" height="8"/>
<rect class="bx" x="250" y="30" width="18" height="8"/>
<rect class="bxa" x="250" y="38" width="18" height="8"/>
<rect class="bx" x="250" y="46" width="18" height="8"/>
<rect class="bx" x="250" y="54" width="18" height="8"/>
<rect class="bxa" x="250" y="62" width="18" height="8"/>
<rect class="bx" x="268" y="30" width="18" height="8"/>
<rect class="bx" x="268" y="38" width="18" height="8"/>
<rect class="bxa" x="268" y="46" width="18" height="8"/>
<rect class="bxa" x="268" y="54" width="18" height="8"/>
<rect class="bx" x="268" y="62" width="18" height="8"/>
<rect class="bxa" x="286" y="30" width="18" height="8"/>
<rect class="bxa" x="286" y="38" width="18" height="8"/>
<rect class="bx" x="286" y="46" width="18" height="8"/>
<rect class="bx" x="286" y="54" width="18" height="8"/>
<rect class="bxa" x="286" y="62" width="18" height="8"/>
<rect class="bx" x="304" y="30" width="18" height="8"/>
<rect class="bx" x="304" y="38" width="18" height="8"/>
<rect class="bxa" x="304" y="46" width="18" height="8"/>
<rect class="bx" x="304" y="54" width="18" height="8"/>
<rect class="bx" x="304" y="62" width="18" height="8"/>
<rect class="bxa" x="322" y="30" width="18" height="8"/>
<rect class="bx" x="322" y="38" width="18" height="8"/>
<rect class="bx" x="322" y="46" width="18" height="8"/>
<rect class="bxa" x="322" y="54" width="18" height="8"/>
<rect class="bxa" x="322" y="62" width="18" height="8"/>
<rect class="bx" x="340" y="30" width="18" height="8"/>
<rect class="bxa" x="340" y="38" width="18" height="8"/>
<rect class="bxa" x="340" y="46" width="18" height="8"/>
<rect class="bx" x="340" y="54" width="18" height="8"/>
<rect class="bx" x="340" y="62" width="18" height="8"/>
<rect class="bxa" x="358" y="30" width="18" height="8"/>
<rect class="bx" x="358" y="38" width="18" height="8"/>
<rect class="bx" x="358" y="46" width="18" height="8"/>
<rect class="bxa" x="358" y="54" width="18" height="8"/>
<rect class="bx" x="358" y="62" width="18" height="8"/>
<rect class="bx" x="376" y="30" width="18" height="8"/>
<rect class="bxa" x="376" y="38" width="18" height="8"/>
<rect class="bx" x="376" y="46" width="18" height="8"/>
<rect class="bx" x="376" y="54" width="18" height="8"/>
<rect class="bxa" x="376" y="62" width="18" height="8"/>
<rect class="bx" x="394" y="30" width="18" height="8"/>
<rect class="bx" x="394" y="38" width="18" height="8"/>
<rect class="bxa" x="394" y="46" width="18" height="8"/>
<rect class="bxa" x="394" y="54" width="18" height="8"/>
<rect class="bx" x="394" y="62" width="18" height="8"/>
<text class="s m" x="420" y="58">freq ↑</text>
<text class="s m" x="342" y="84" text-anchor="middle">time →</text>
<path class="la" d="M322,90 V108" marker-end="url(#b1105e)"/>
<rect class="bxa" x="232" y="110" width="180" height="32" rx="5"/><text class="s" x="322" y="130.3" text-anchor="middle">encoder layers</text>
<path class="la" d="M322,142 V160" marker-end="url(#b1105e)"/>
<rect class="bxa" x="268" y="162" width="18" height="18"/>
<rect class="bxa" x="286" y="162" width="18" height="18"/>
<rect class="bxa" x="304" y="162" width="18" height="18"/>
<rect class="bxa" x="322" y="162" width="18" height="18"/>
<rect class="bxa" x="340" y="162" width="18" height="18"/>
<rect class="bxa" x="358" y="162" width="18" height="18"/>
<text class="s m" x="258" y="176" text-anchor="end">hidden states</text>
<path class="la" d="M322,180 V214" marker-end="url(#b1105e)"/>
<text class="s ac" x="330" y="202">cross-attention</text>
<rect class="bxa" x="232" y="216" width="180" height="32" rx="5"/><text class="s" x="322" y="236.3" text-anchor="middle">decoder</text>
<path class="la" d="M232,232 H160" marker-end="url(#b1105e)"/>
<rect class="bxo" x="20" y="216" width="138" height="32" rx="5"/><text class="s" x="89" y="236.3" text-anchor="middle">next token</text>
<path class="ln dash" d="M89,248 V268 H300 V250" marker-end="url(#b1105e2)"/>
<text class="s m" x="110" y="286">fed back: masked self-attention</text>
<text class="s m" x="20" y="316">trained on 680,000 hours, 99 languages</text>
</svg>
<figcaption>Whisper turns sound into a spectrogram, encodes it, and decodes text one token at a time.</figcaption>
</figure>

What made Whisper remarkable was not architecture; encoder-decoder Transformers for ASR already existed. Real difference was training data: 680,000 hours of labeled audio scraped from internet across 99 languages. Scale of weakly supervised data gave Whisper robustness earlier models lacked. It handles accents, background noise, multiple speakers, and even translates speech directly into English text without intermediate transcription.

For support bot, Whisper turns phone call into text transcript that can enter same NLP pipeline used for text messages. CLIP text encoder, document layout model, and dependency parser all work on text. Whisper is bridge that brings spoken language into that world.

Limitation: latency. Whisper processes audio in 30-second chunks, and autoregressive decoder is sequential by nature. Real-time applications like live captioning and simultaneous interpretation need streaming architectures that emit partial transcripts as audio arrives. Whisper was not built for that. Adapting it is still active work.

## Prompt Engineering Taxonomy

Rewording question can drastically change AI answer. Model scoring 40% on math benchmark can reach 75% by changing only prompt — no retraining, no new data, same weights, same architecture. That makes prompt engineering real engineering discipline.

Here is landscape, organized by how much structure you impose on model behavior.

**Zero-shot prompting** is simplest form: describe task and provide input, with no examples. "Translate this to French: 'The battery is dead.'" Model relies only on what pretraining taught it. Works well for common tasks seen many times in training data. Works poorly for unusual formats or niche domains.

**Few-shot prompting** adds handful of input-output examples before real query. "English: The cat sleeps → French: Le chat dort. English: The dog runs → French: Le chien court. English: The battery is dead → French: \_\_\_." Examples set pattern. Usually two to five is enough. More often does not help, and noisy examples can hurt.

**Instruction-based prompting** adds explicit constraints: "Summarize in three sentences," "Respond as a JSON object," "Do not include personal opinions." These prompts shape output format and scope. Models fine-tuned on instruction-following data — InstructGPT, FLAN-T5, ChatGPT — follow these much better than base models.

**Role-based prompting** assigns persona: "You are a senior electronics repair technician. A customer describes the following problem..." This primes model toward specific knowledge register and communication style. Sounds gimmicky. Still shifts output quality reliably on domain tasks.

**Self-consistency prompting** generates multiple answers to same question, usually with temperature > 0, then takes majority vote. Like asking five doctors instead of one. Compute cost rises linearly, but reasoning accuracy often rises a lot — especially with chain-of-thought, next topic.

Org-chart analogy fits here too. Zero-shot is hiring employee with no onboarding. Few-shot is short training manual. Instruction-based is detailed job description. Role-based is telling employee which department. Self-consistency is team vote. Each layer adds structure. Structure adds reliability.

Limitation of prompting strategies: they do not change model capabilities. They change how model accesses what it already knows. If knowledge is not in weights, no prompt will pull it out. Prompting is navigation, not creation.

## Chain-of-Thought Reasoning

**Chain-of-thought** (CoT) prompting, introduced by Wei et al. in 2022, tells model to show work — generate intermediate reasoning steps before final answer.

Example from support bot. Customer asks: "I bought 3 items at $12 each but used a $10 coupon. Then I returned 1 item. What's my refund?" Without chain-of-thought, model might guess "$12" or "$26." With chain-of-thought, prompt includes worked examples showing step-by-step reasoning:

```text
Q: I bought 2 shirts at $20 each and used a $5 coupon. I returned 1 shirt. What's my refund?
A: Let me work through this. 2 shirts × $20 = $40 total.
   After coupon: $40 - $5 = $35 paid.
   Per-item cost after coupon: $35 / 2 = $17.50.
   Refund for 1 shirt: $17.50.

Q: I bought 3 items at $12 each but used a $10 coupon.
   Then I returned 1 item. What's my refund?
A:
```

Given this structure, model generates step-by-step reasoning: 3 × $12 = $36, after coupon $36 - $10 = $26, per-item $26 / 3 ≈ $8.67, refund $8.67. Explicit decomposition forces computation onto each sub-problem instead of one jump to answer.

<figure class="dg">
<svg viewBox="0 0 480 324" role="img" aria-label="The refund question. One jump gives a guess, 12 or 26 dollars. Step by step: 3 times 12 is 36; 36 minus 10 is 26 paid; 26 divided by 3 is about 8.67 each; the refund is 8.67 dollars."><title>The refund question. One jump gives a guess, 12 or 26 dollars. Step by step: 3 times 12 is 36; 36 minus 10 is 26 paid; 26 divided by 3 is about 8.67 each; the refund is 8.67 dollars.</title><desc>Chain-of-thought breaks the jump into small steps, each one easy to get right.</desc>
<defs><marker id="b1105f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1105f2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="440" height="32" rx="5"/><text class="s" x="240" y="50.3" text-anchor="middle">3 items × $12, $10 coupon, return 1: refund?</text>
<text class="h" x="20" y="92">One jump</text>
<path class="lw" d="M60,100 V126" marker-end="url(#b1105f2)"/>
<rect class="bxw" x="20" y="128" width="110" height="30" rx="5"/><text class="s wa" x="75" y="147.3" text-anchor="middle">$12? $26?</text>
<text class="s wa" x="20" y="180">a guess</text>
<line class="gr" x1="150" y1="80" x2="150" y2="300"/>
<text class="h" x="170" y="92">Step by step</text>
<rect class="bxa" x="170" y="104" width="220" height="30" rx="5"/><text class="s" x="280" y="123.3" text-anchor="middle">3 × $12 = $36</text>
<path class="la" d="M280,134 V150" marker-end="url(#b1105f)"/>
<rect class="bxa" x="170" y="152" width="220" height="30" rx="5"/><text class="s" x="280" y="171.3" text-anchor="middle">$36 − $10 = $26 paid</text>
<path class="la" d="M280,182 V198" marker-end="url(#b1105f)"/>
<rect class="bxa" x="170" y="200" width="220" height="30" rx="5"/><text class="s" x="280" y="219.3" text-anchor="middle">$26 ÷ 3 ≈ $8.67 each</text>
<path class="la" d="M280,230 V246" marker-end="url(#b1105f)"/>
<rect class="bxo" x="170" y="248" width="220" height="30" rx="5"/><text class="s" x="280" y="267.3" text-anchor="middle">refund: $8.67</text>
<text class="s m" x="170" y="312">each step = more tokens = more compute</text>
</svg>
<figcaption>Chain-of-thought breaks the jump into small steps, each one easy to get right.</figcaption>
</figure>

Even stronger surprise: **zero-shot CoT**. Append "Let's think step by step" to prompt. That is all. No worked examples. This one phrase raised GSM8K math performance by more than 30 percentage points. Best current theory: phrase gives model more "thinking tokens." Each generated token becomes computation step, and autoregressive transformers turn more output tokens into more serial computation.

**Tree-of-thought** (ToT) extends this. Instead of one chain, model explores multiple reasoning branches, scores promising paths, and prunes dead ends. Like mapping several forest trails instead of walking one. ToT costs more because it needs multiple generation passes, but it solves problems linear chains cannot — dead-end puzzles, creative tasks with multiple valid approaches, and planning problems where step order matters.

Limitation of CoT and related methods: they amplify existing reasoning flaws. If model has bad probability intuition, chain-of-thought can produce detailed, convincing, wrong derivation. Showing work makes errors easier to spot. It does not prevent them.

## Constitutional AI: Teaching Models to Self-Correct

Now we hit problem prompting alone cannot solve. Support bot sometimes gives responses that are helpful but harmful — suggesting safety bypasses or promising refund policies that do not exist. Model needs internal rules for what it should and should not say.

**Constitutional AI** (CAI), developed by Anthropic, solves this with simple idea: instead of using thousands of human labelers to rate every response, write principles — a "constitution" — and train model to critique and revise its own outputs against those principles.

Process has two phases. First phase: model generates response, critiques that response against specific principle like "Is this response harmful? Does it encourage dangerous behavior?", then writes revised response. This self-critique loop can repeat multiple times, improving answer each pass. Output is dataset of (original response, revised response) pairs generated by AI itself.

Second phase: Anthropic trains reward model on this AI-generated preference data and uses it for reinforcement learning. This is **RLAIF** — Reinforcement Learning from AI Feedback — instead of RLHF, Reinforcement Learning from Human Feedback. Constitutional principles replace human labelers as source of truth for good behavior.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Phase 1: the model drafts an answer, critiques it against a written rule, and revises it, possibly several times, producing a dataset of original and revised pairs. Phase 2: a reward model is trained on that AI-made data and used for reinforcement learning."><title>Phase 1: the model drafts an answer, critiques it against a written rule, and revises it, possibly several times, producing a dataset of original and revised pairs. Phase 2: a reward model is trained on that AI-made data and used for reinforcement learning.</title><desc>The model critiques and revises its own answers against written rules; that data then trains a reward model for RL.</desc>
<defs><marker id="b1105g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1105g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Phase 1: self-critique</text>
<rect class="bx" x="20" y="36" width="120" height="30" rx="5"/><text class="s" x="80" y="55.3" text-anchor="middle">draft answer</text>
<path class="la" d="M140,51 H166" marker-end="url(#b1105g)"/>
<rect class="bxa" x="168" y="36" width="140" height="30" rx="5"/><text class="s" x="238" y="55.3" text-anchor="middle">critique vs rule</text>
<path class="la" d="M308,51 H334" marker-end="url(#b1105g)"/>
<rect class="bxo" x="336" y="36" width="124" height="30" rx="5"/><text class="s" x="398" y="55.3" text-anchor="middle">revised answer</text>
<path class="la dash" d="M398,66 V84 H238 V70" marker-end="url(#b1105g)"/>
<text class="s m" x="250" y="100">repeat if needed</text>
<rect class="bx" x="20" y="112" width="440" height="30" rx="5"/><text class="s" x="240" y="131.3" text-anchor="middle">dataset: (original, revised) pairs, made by the AI</text>
<line class="gr" x1="20" y1="160" x2="460" y2="160"/>
<text class="h" x="20" y="184">Phase 2: RLAIF</text>
<path class="la" d="M240,142 V196" marker-end="url(#b1105g)"/>
<rect class="bxa" x="150" y="198" width="180" height="30" rx="5"/><text class="s" x="240" y="217.3" text-anchor="middle">train reward model</text>
<path class="la" d="M240,228 V246" marker-end="url(#b1105g)"/>
<rect class="bxa" x="150" y="248" width="180" height="30" rx="5"/><text class="s" x="240" y="267.3" text-anchor="middle">RL on the model</text>
<path class="lo" d="M240,278 V296" marker-end="url(#b1105g2)"/>
<rect class="bxo" x="150" y="298" width="180" height="30" rx="5"/><text class="s" x="240" y="317.3" text-anchor="middle">model follows rules</text>
<text class="s m" x="20" y="214">rules, not</text>
<text class="s m" x="20" y="232">human labels,</text>
<text class="s m" x="20" y="250">set "good"</text>
</svg>
<figcaption>The model critiques and revises its own answers against written rules; that data then trains a reward model for RL.</figcaption>
</figure>

For support bot, constitution might say: "Do not guarantee specific refund amounts," "Do not recommend actions that void product warranty," and "If you're uncertain about a policy, say so rather than guessing." CAI is useful because principles are explicit, auditable, and editable. Policy changes? Update constitution instead of recollecting thousands of preference labels.

Subtle point matters: CAI does not make model deeply "understand" ethics. It makes model good at pattern-matching against written rules. Constitution quality controls behavior quality. Vague principles produce vague compliance.

## Tool Use and Function Calling

Final support-bot piece: customer asks "Where is my order?" Bot must look up order #4521 in database. Pretraining data does not contain this customer's order status. Model must reach outside itself and call API.

**Tool use** — also called **function calling** — is mechanism where language model decides to invoke external function, gets result, and uses it in response. Architecture works like this:

First, developer registers available tools with names, descriptions, and parameter schemas in JSON format. Each tool definition looks like function signature: name, purpose, arguments, and types. Registration happens before conversation starts.

```json
{
  "name": "lookup_order",
  "description": "Get the current status and tracking info for a customer order",
  "parameters": {
    "type": "object",
    "properties": {
      "order_id": {"type": "string", "description": "The order ID to look up"}
    },
    "required": ["order_id"]
  }
}
```

When model processes user message, it decides between plain text and structured function call. If it chooses function call, it emits JSON specifying function and arguments: `{"name": "lookup_order", "arguments": {"order_id": "4521"}}`. Host application executes call against real API, gets result, and feeds result back as new message. Model then writes natural-language answer using real data: "Your order #4521 shipped yesterday and is expected to arrive by Thursday."

Model does not execute anything itself. It only generates structured request. Execution happens in application layer, which can enforce permissions, rate limits, and validation. Like dispatcher at call center: dispatcher (model) decides which department gets call and what information goes with it, but department (API) does actual work.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Sequence across User, Model, App and API. The user asks where the order is. The model emits a lookup_order call for 4521 to the app. The app calls the real API, gets the status, and passes the result back to the model, which answers that it shipped yesterday."><title>Sequence across User, Model, App and API. The user asks where the order is. The model emits a lookup_order call for 4521 to the app. The app calls the real API, gets the status, and passes the result back to the model, which answers that it shipped yesterday.</title><desc>The model only writes the JSON call; the app runs it against the API and hands the result back.</desc>
<defs><marker id="b1105h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1105h2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1105h3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="12" y="20" width="76" height="28" rx="5"/><text class="s" x="50" y="38.3" text-anchor="middle">User</text>
<line class="gr" x1="50" y1="48" x2="50" y2="330"/>
<rect class="bxa" x="132" y="20" width="76" height="28" rx="5"/><text class="s" x="170" y="38.3" text-anchor="middle">Model</text>
<line class="gr" x1="170" y1="48" x2="170" y2="330"/>
<rect class="bx" x="272" y="20" width="76" height="28" rx="5"/><text class="s" x="310" y="38.3" text-anchor="middle">App</text>
<line class="gr" x1="310" y1="48" x2="310" y2="330"/>
<rect class="bx" x="398" y="20" width="76" height="28" rx="5"/><text class="s" x="436" y="38.3" text-anchor="middle">API</text>
<line class="gr" x1="436" y1="48" x2="436" y2="330"/>
<path class="ln" d="M50,80 H167" marker-end="url(#b1105h2)"/>
<text class="s" x="110.0" y="73" text-anchor="middle">where is order?</text>
<path class="la" d="M170,124 H307" marker-end="url(#b1105h)"/>
<text class="s ac" x="240.0" y="117" text-anchor="middle">lookup_order 4521</text>
<path class="ln" d="M310,168 H433" marker-end="url(#b1105h2)"/>
<text class="s" x="373.0" y="161" text-anchor="middle">real call</text>
<path class="ln" d="M436,212 H313" marker-end="url(#b1105h2)"/>
<text class="s" x="373.0" y="205" text-anchor="middle">status</text>
<path class="ln" d="M310,256 H173" marker-end="url(#b1105h2)"/>
<text class="s" x="240.0" y="249" text-anchor="middle">result message</text>
<path class="lo" d="M170,300 H53" marker-end="url(#b1105h3)"/>
<text class="s ok" x="110.0" y="293" text-anchor="middle">it shipped</text>
<text class="s wa" x="310" y="350" text-anchor="middle">runs the call;</text>
<text class="s wa" x="310" y="368" text-anchor="middle">checks access</text>
<text class="s m" x="170" y="350" text-anchor="middle">writes JSON only</text>
</svg>
<figcaption>The model only writes the JSON call; the app runs it against the API and hands the result back.</figcaption>
</figure>

Key insight: modern LLMs, after fine-tuning on function-call conversations, learn to emit well-formed JSON with correct argument types and values. They learn meta-skill: "when knowledge runs out, call backup." Model can chain tool calls — look up order, query shipping carrier API, calculate delivery date — then combine results into coherent response.

Limitation: reliability. Models sometimes hallucinate function calls, invoking nonexistent tools or sending malformed arguments. Sometimes they call tools when they should not, because answer was already in prompt. Sometimes they fail to call tools when they should, guessing order status instead of looking it up. Robust tool use needs validation layers, retry logic, and careful prompts that define when to call versus when to answer directly.

## Recall

1. How do constituency parsing and dependency parsing differ?
2. Why does mBERT transfer across languages with no parallel data?
3. What does LayoutLM add to BERT's inputs?
4. Why does "Let's think step by step" help a model?
5. In function calling, who executes the function?

<details><summary>Answers</summary>

1. Constituency parsing groups words into nested phrases (NP, PP, VP up to S) using a context-free grammar. Dependency parsing gives each word one parent with a labeled relation, with the main verb as root; it gives who-did-what-to-whom more directly.
2. It uses a shared subword vocabulary. Overlapping tokens (shared roots, borrowed words, numbers, punctuation) act as anchor points that pull representations into a shared space.
3. A fourth input: a 2D spatial embedding of the word's bounding box [x₀, y₀, x₁, y₁], summed with the word, segment and position embeddings.
4. It is zero-shot chain-of-thought. The best current theory: it gives the model more thinking tokens, and each generated token is one more step of serial computation. It raised GSM8K by more than 30 points.
5. Not the model. The model only emits a structured JSON request; the host application runs the call against the real API (and can enforce permissions, rate limits and validation), then feeds the result back.

</details>

## Related on BackpropBytes

- [08 NLP & Applications](../parts/08-nlp-applications.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
- [10 Agents](../parts/10-agents.html)
- [07 Computer Vision](../parts/07-computer-vision.html)
- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
