# Interpretability & Efficient Architectures

*Peeking inside transformers · The quadratic wall · FlashAttention · KV cache · Speculative decoding*

## Idea
Two production questions: what did the model learn, and how do we make attention cheap enough for long inputs? This section covers probes and circuits for the first, and sparse/linear attention, FlashAttention, KV cache tricks and speculative decoding for the second.

## Picture
```mermaid
flowchart TD
    accTitle: Interpretability & Efficient Architectures
    accDescr: Flowchart: Transformer in production; Interpretability; Efficiency; Heatmaps show routing, not reasons; Linear probes: what each layer knows; Mechanistic: induction heads, ...
  A["Transformer in production"] --> B["Interpretability"]
  A --> C["Efficiency"]
  B --> B1["Heatmaps show routing, not reasons"]
  B --> B2["Linear probes: what each layer knows"]
  B --> B3["Mechanistic: induction heads, superposition"]
  C --> C1["Quadratic wall: n x n scores"]
  C1 --> C2["Sparse and linear attention"]
  C1 --> C3["FlashAttention: tiling + online softmax"]
  C --> C4["KV cache, MQA, GQA, PagedAttention"]
  C --> C5["Speculative decoding: draft, then verify"]
```

Two questions become urgent once transformers hit production. First: *what* did model learn, and can we peek inside without breaking it? That's interpretability. Second: standard self-attention scales quadratically with sequence length, so long documents break it. That's efficiency problem. This section covers both.

Ground this in concrete scenario. We build customer support chatbot for small online bookstore. Chatbot reads customer message — "I ordered *The Great Gatsby* last Tuesday and it still hasn't arrived" — and must generate helpful reply. Model is small transformer with 4 layers, 4 attention heads per layer, and vocabulary of 10,000 tokens. We keep returning to this bookstore bot while we unpack interpretability and efficiency.

## Attention Heatmaps and Why They Lie

First move — mine too — is plotting attention weights. Each attention head produces matrix where value in row *i*, column *j* tells us how much token *i* "looked at" token *j* when computing output. Draw it as heatmap. Results look convincing.

For bookstore bot, feed sentence "The book arrived damaged." We pull out attention matrix from head 2 of layer 3. It's 5×5 grid (one row and column per token). Visualize it, and token "damaged" strongly attends to "book." Feels satisfying. Feels like understanding.

Problem: we haven't. In 2019, Jain and Wallace showed you could find *completely different* attention distributions — ones nothing like original — that produced exact same model predictions. If two different "explanations" give same answer, neither truly explains. Wiegreffe and Pinter added important nuance later that year, but consensus landed here: attention weights show *where* information was routed, not *what* information mattered for final decision.

This tripped me up. I wanted attention heatmaps to be X-ray showing broken bone. They're more like traffic map showing which roads had cars on them. Useful for debugging routing, but not *why* someone drove to that destination.

If heatmaps can't tell us what model learned, what can?

## Probing Classifiers — An MRI for Neural Networks

Sharper question: does specific layer of our bookstore bot "know" part of speech of each token? Does it know which tokens refer to people versus products? Does it understand sentence structure? **Probing classifiers** answer these questions.

Idea is elegant. Freeze model — not one weight changes. Extract hidden state vectors from particular layer for many labeled examples. Train tiny classifier — usually linear, so it can only draw straight-line decision boundaries — on those hidden states to predict some property. If linear classifier predicts part-of-speech tags from layer 2's hidden states with 95% accuracy, that information sits there in accessible form.

Walk through this with bookstore bot. We have sentence "I ordered The Great Gatsby last Tuesday." After running it through model, layer 1 produces hidden state vector for each token — seven vectors, each maybe 256 dimensions. We collect thousands of such sentences with part-of-speech labels. Then we train linear classifier: given 256-dimensional vector, predict whether token is noun, verb, adjective, or something else. If this trivial classifier hits high accuracy, model's first layer has already separated tokens by grammatical role.

Researchers did this systematically, layer by layer, for BERT and similar models. Pattern is remarkably consistent. Early layers — layers 1 and 2 — capture surface features: word identity, part-of-speech tags, morphology. Middle layers — around layers 4 through 8 in 12-layer BERT — capture syntax: dependency relations, phrase structure, whether two tokens are in same clause. Later layers capture semantics: coreference (knowing "it" refers to "the book"), sentiment, and entity types.

<figure class="dg">
<svg viewBox="0 0 480 406" role="img" aria-label="A probe pipeline: a frozen layer gives a 256-dimension vector per token, and a linear probe predicts its part of speech. Below, 12 BERT layers: layers 1 to 2 hold surface features, layers 4 to 8 hold syntax, and later layers hold semantics."><title>A probe pipeline: a frozen layer gives a 256-dimension vector per token, and a linear probe predicts its part of speech. Below, 12 BERT layers: layers 1 to 2 hold surface features, layers 4 to 8 hold syntax, and later layers hold semantics.</title><desc>A simple linear probe on frozen hidden states shows what each layer knows: surface first, then syntax, then meaning.</desc>
<defs><marker id="b1006a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1006b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="12" y="20" width="96" height="36" rx="5"/>
<text class="s" x="60" y="43" text-anchor="middle">frozen layer</text>
<text class="s m" x="60" y="74" text-anchor="middle">weights frozen</text>
<path class="la" d="M108,38 H130" marker-end="url(#b1006b)"/>
<rect class="bx" x="132" y="20" width="96" height="36" rx="5"/>
<text class="s" x="180" y="43" text-anchor="middle">256-d vector</text>
<text class="s m" x="180" y="74" text-anchor="middle">one per token</text>
<path class="la" d="M228,38 H250" marker-end="url(#b1006b)"/>
<rect class="bxa" x="252" y="20" width="96" height="36" rx="5"/>
<text class="s" x="300" y="43" text-anchor="middle">linear probe</text>
<text class="s m" x="300" y="74" text-anchor="middle">linear only</text>
<path class="la" d="M348,38 H370" marker-end="url(#b1006b)"/>
<rect class="bxo" x="372" y="20" width="96" height="36" rx="5"/>
<text class="s" x="420" y="43" text-anchor="middle">POS tag</text>
<text class="s m" x="420" y="74" text-anchor="middle">noun, verb, …</text>
<text class="s m" x="60" y="112">probe results, layer by layer, in 12-layer BERT</text>
<rect class="bx" x="60" y="366" width="120" height="20" rx="3"/>
<text class="s" x="120" y="381" text-anchor="middle">layer 1</text>
<rect class="bx" x="60" y="344" width="120" height="20" rx="3"/>
<text class="s" x="120" y="359" text-anchor="middle">layer 2</text>
<rect class="bx" x="60" y="322" width="120" height="20" rx="3"/>
<text class="s" x="120" y="337" text-anchor="middle">layer 3</text>
<rect class="bx" x="60" y="300" width="120" height="20" rx="3"/>
<text class="s" x="120" y="315" text-anchor="middle">layer 4</text>
<rect class="bx" x="60" y="278" width="120" height="20" rx="3"/>
<text class="s" x="120" y="293" text-anchor="middle">layer 5</text>
<rect class="bx" x="60" y="256" width="120" height="20" rx="3"/>
<text class="s" x="120" y="271" text-anchor="middle">layer 6</text>
<rect class="bx" x="60" y="234" width="120" height="20" rx="3"/>
<text class="s" x="120" y="249" text-anchor="middle">layer 7</text>
<rect class="bx" x="60" y="212" width="120" height="20" rx="3"/>
<text class="s" x="120" y="227" text-anchor="middle">layer 8</text>
<rect class="bx" x="60" y="190" width="120" height="20" rx="3"/>
<text class="s" x="120" y="205" text-anchor="middle">layer 9</text>
<rect class="bx" x="60" y="168" width="120" height="20" rx="3"/>
<text class="s" x="120" y="183" text-anchor="middle">layer 10</text>
<rect class="bx" x="60" y="146" width="120" height="20" rx="3"/>
<text class="s" x="120" y="161" text-anchor="middle">layer 11</text>
<rect class="bx" x="60" y="124" width="120" height="20" rx="3"/>
<text class="s" x="120" y="139" text-anchor="middle">layer 12</text>
<path class="ln" d="M40,384 V128" marker-end="url(#b1006a)"/>
<text class="s m" x="36" y="398" text-anchor="middle">input</text>
<path class="ln" d="M188,346 H196 V384 H188"/>
<text class="s" x="206" y="363">surface: words, POS,</text>
<text class="s m" x="206" y="379">morphology</text>
<path class="ln" d="M188,214 H196 V318 H188"/>
<text class="s" x="206" y="264">syntax: dependency,</text>
<text class="s m" x="206" y="280">phrase structure</text>
<path class="ln" d="M188,126 H196 V206 H188"/>
<text class="s" x="206" y="164">semantics: coreference,</text>
<text class="s m" x="206" y="180">sentiment, entity type</text>
</svg>
<figcaption>A simple linear probe on frozen hidden states shows what each layer knows: surface first, then syntax, then meaning.</figcaption>
</figure>

Think of it like medical imaging pipeline. Early layers are raw pixel detector — they see edges and shapes. Middle layers assemble those into anatomical structures. Later layers are radiologist reading image and saying "this is abnormal."

Catch: if you make probe too powerful — say, deep neural network instead of linear classifier — it might *learn* property from scratch rather than *detecting* it in hidden states. Sufficiently complex probe can extract patterns from random noise. That defeats whole purpose. Keeping probes simple makes this technique meaningful. If linear classifier can find it, representation must be doing real work.

Probing tells us *what* information lives in each layer. It does not tell us *how* model uses that information — which heads and neurons work together to produce prediction. For that, we need something more invasive.

## BERTology — The Layer-by-Layer Map

Those probing results came not from one paper but hundreds. Field got so prolific that Rogers, Kovaleva, and Rumshisky published 2020 survey, "A Primer in BERTology," synthesizing findings. Name stuck: **BERTology** studies what BERT-like models learn and how they organize that knowledge.

Few findings stand out. First, not all attention heads matter equally. You can prune large fraction of heads with minimal performance hit. Some heads are specialists — one focuses on direct objects, another on punctuation, another on coreference. Second, knowledge is distributed: no single neuron or head owns any linguistic feature. It's collective property. Third, representations evolve across layers. Word's embedding at layer 1 looks nothing like its embedding at layer 12. Model progressively refines from surface to syntax to semantics.

For bookstore bot, this means something concrete. If bot fails to understand that "it" in "I returned it yesterday" refers to book, problem likely lives in later layers. If it's confused about word boundaries in misspelled query, issue is probably in early layers. BERTology gives rough map of where to look.

But BERTology is still observational. We see map, not terrain. Can we go deeper — can we reverse-engineer actual computations?

## Mechanistic Interpretability — Reverse-Engineering the Circuits

Now things get ambitious. **Mechanistic interpretability** tries to identify specific computations performed by individual neurons, attention heads, and component combinations. Not "this layer knows syntax" but "these two attention heads, working together, implement a copy-paste operation."

Most famous discovery is **induction head**. Go back to bookstore bot. Earlier in conversation, customer wrote "I'm looking for Harry Potter." Later, customer writes "I need another Harry —". Induction head is pair of attention heads that complete this pattern: one head scans backward for previous occurrence of current token ("Harry"), and second head copies what came after it last time ("Potter"). Pattern-matching circuit baked into weights.

<figure class="dg">
<svg viewBox="0 0 480 194" role="img" aria-label="Induction head. The current token Harry looks back to the earlier Harry; the token after it, Potter, is copied as the prediction."><title>Induction head. The current token Harry looks back to the earlier Harry; the token after it, Potter, is copied as the prediction.</title><desc>Two heads work as a pair: one finds the last time this token appeared, the other copies what came next.</desc>
<defs><marker id="b1006c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1006d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="24" y="80" width="40" height="32" rx="4"/>
<text x="44.0" y="101" text-anchor="middle">for</text>
<rect class="bxa" x="70" y="80" width="56" height="32" rx="4"/>
<text x="98.0" y="101" text-anchor="middle">Harry</text>
<rect class="bxo" x="132" y="80" width="62" height="32" rx="4"/>
<text x="163.0" y="101" text-anchor="middle">Potter</text>
<rect class="bx" x="236" y="80" width="70" height="32" rx="4"/>
<text x="271.0" y="101" text-anchor="middle">another</text>
<rect class="bxa" x="312" y="80" width="56" height="32" rx="4"/>
<text x="340.0" y="101" text-anchor="middle">Harry</text>
<text class="m" x="215" y="101" text-anchor="middle">…</text>
<rect class="bxo dash" x="374" y="80" width="76" height="32" rx="4"/>
<text class="ok" x="412" y="101" text-anchor="middle">Potter</text>
<text class="s m" x="412" y="72" text-anchor="middle">predict</text>
<path class="la" d="M338,78 C300,30 140,30 100,78" marker-end="url(#b1006c)"/>
<text class="s ac" x="220" y="28" text-anchor="middle">head 1: find the earlier Harry</text>
<path class="lo" d="M163,114 C200,178 370,178 410,116" marker-end="url(#b1006d)"/>
<text class="s ok" x="288" y="182" text-anchor="middle">head 2: copy the token after it</text>
<text class="s m" x="24" y="134">earlier in chat</text>
<text class="s m" x="271" y="134" text-anchor="middle">later</text>
</svg>
<figcaption>Two heads work as a pair: one finds the last time this token appeared, the other copies what came next.</figcaption>
</figure>

Researchers at Anthropic and elsewhere showed induction heads emerge at specific point during training — almost phase transition where model's ability to learn from context suddenly improves, and that improvement coincides with formation of these heads. One of cleanest examples of neural network developing identifiable algorithm through training.

Second major discovery is **superposition**. Intuition: model with 256 neurons per layer does not store 256 concepts. It stores *far more* than 256 concepts by encoding them as overlapping, nearly-orthogonal directions in that 256-dimensional space. One neuron might respond to both "academic writing" and "the color blue" — not because concepts are related, but because model learned to pack them into same space efficiently. Compression trick. Reason individual neurons in isolation give confusing results.

Anthropic's more recent work uses **sparse autoencoders** and **dictionary learning** to disentangle these superimposed features. They isolated specific concepts — like "Golden Gate Bridge" concept — as individual features in Claude's activations and then manipulated them. Extraordinary. Little unsettling.

Intuition for why superposition works so well is still developing. High-level explanation — "there are more concepts than neurons, so model compresses" — is satisfying like one-sentence novel summary. Full picture involves geometry about how many nearly-orthogonal vectors fit into space, and field is still working through details.

Mechanistic interpretability is particle physics of deep learning. Findings are striking, potentially critical for AI safety and model auditing. But work is painstaking, often manual, and has not scaled to largest production models yet. If you're practitioner, know these tools exist and are improving fast. If interview asks, know two key concepts — induction heads and superposition — and why they matter for understanding in-context learning.

## The Quadratic Wall

Go back to bookstore bot. So far, customer messages were short — 20 or 30 tokens. At those lengths, attention is fast. Now we want bot to read customer's entire order history before responding. That's page of text. Maybe ten pages. Standard self-attention computes score between *every pair* of tokens. For sequence of length *n*, that's n × n scores.

Make pain concrete with bookstore scenario. Short customer message is about 50 tokens: 50 × 50 = 2,500 attention scores. Comfortable. Full conversation thread is 2,000 tokens: 2,000 × 2,000 = 4 million scores. Fine. Entire order history with all correspondence is 32,000 tokens: 32,000 × 32,000 = about 1 billion scores. Now problem starts. Full product catalog bot might search hits 100,000 tokens: 100,000 × 100,000 = 10 billion scores. GPU gives up.

<figure class="dg">
<svg viewBox="0 0 520 244" role="img" aria-label="Attention scores for different lengths on a log scale: 50 tokens give 2,500 scores, 2,000 give 4 million, 32,000 give about 1 billion, and 100,000 give 10 billion."><title>Attention scores for different lengths on a log scale: 50 tokens give 2,500 scores, 2,000 give 4 million, 32,000 give about 1 billion, and 100,000 give 10 billion.</title><desc>Each 10× longer input makes 100× more scores; past about 32,000 tokens the n × n matrix becomes the problem.</desc>
<text class="s m" x="110" y="24" text-anchor="end">n tokens</text>
<text class="s m" x="130" y="24">n × n scores (log scale)</text>
<text x="110" y="59" text-anchor="end">50</text>
<rect class="bxo" x="130" y="40" width="95" height="28" rx="3"/>
<text class="s" x="138" y="59">comfortable</text>
<text class="s" x="231" y="59">2,500</text>
<text x="110" y="103" text-anchor="end">2,000</text>
<rect class="bxo" x="130" y="84" width="185" height="28" rx="3"/>
<text class="s" x="138" y="103">fine</text>
<text class="s" x="321" y="103">4 million</text>
<text x="110" y="147" text-anchor="end">32,000</text>
<rect class="bxw" x="130" y="128" width="252" height="28" rx="3"/>
<text class="s" x="138" y="147">problem starts</text>
<text class="s wa" x="388" y="147">≈1 billion</text>
<text x="110" y="191" text-anchor="end">100,000</text>
<rect class="bxw" x="130" y="172" width="280" height="28" rx="3"/>
<text class="s" x="138" y="191">GPU gives up</text>
<text class="s wa" x="416" y="191">10 billion</text>
<line class="gr" x1="130" y1="218" x2="420" y2="218"/>
<line class="gr" x1="214" y1="214" x2="214" y2="222"/>
<text class="s m" x="214" y="236" text-anchor="middle">10³</text>
<line class="gr" x1="298" y1="214" x2="298" y2="222"/>
<text class="s m" x="298" y="236" text-anchor="middle">10⁶</text>
<line class="gr" x1="382" y1="214" x2="382" y2="222"/>
<text class="s m" x="382" y="236" text-anchor="middle">10⁹</text>
</svg>
<figcaption>Each 10× longer input makes 100× more scores; past about 32,000 tokens the n × n matrix becomes the problem.</figcaption>
</figure>

This is quadratic wall. Every technique in rest of this section attacks it from different angle. Think traffic problem: small town does not need highways, but growing city needs multiple strategies — wider roads, bypasses, express lanes, smarter traffic lights. No single solution handles everything.

## Sparse Attention — Don't Look at Everything

First observation: most entries in attention matrix are near zero anyway. When bookstore bot processes 2,000-token conversation, token "Gatsby" at position 47 probably has no meaningful relationship with token "thank" at position 1,983. We compute score between them and answer is effectively zero. Wasted work.

Sparse attention says: skip pairs that don't matter. Instead of computing all n² scores, define pattern that picks important ones.

Simplest pattern is **local window**. Each token attends to its *w* nearest neighbors — tokens directly before and after it. If *w* is 512, each token sees 512 neighbors instead of all *n* tokens. Cost becomes n × w instead of n × n. For our 32,000-token order history with window of 512, that's about 16 million scores instead of 1 billion. 60× reduction.

But wait — does this mean distant tokens can never interact? Not quite. Information propagates through layers. If layer 1 lets token 1 see tokens 1–512, and layer 2 lets it see those same neighbors (who themselves saw *their* 512 neighbors in layer 1), then after 2 layers, token 1 has indirect access to tokens 1–1024. Stack 12 layers and information can travel across 6,000 tokens. Like game of telephone, except information is encoded in high-dimensional vectors and surprisingly little gets lost.

Local window handles nearby context well, but what about genuine long-range dependencies? What if customer's complaint at end of conversation references order number from beginning? Three additional sparse patterns help.

**Global tokens** are handful of designated positions — often [CLS] token or start-of-sequence marker — that attend to every token and that every token attends to. They act as information hubs: global token can pick up order number from position 5 and make it available to complaint at position 1,900. Cost is small because there are only few global tokens.

**Strided attention** makes each token attend to every *k*-th token, giving coarse bird's-eye view of whole sequence. If *k* is 64, token at position 1,000 sees positions 0, 64, 128, 192, and so on — sparse but wide perspective.

**Random connections** are what they sound like: for each token, randomly select small number of other tokens to attend to. Sounds reckless, but random connections create shortcuts in information graph, similar to how random edges in social network shrink "six degrees of separation" distance.

**Longformer** (2020) combines local window attention with global tokens. Every token sees its neighbors, and few special tokens see everything. This handles tasks like document classification and question answering over long texts. **BigBird** (2020) adds random connections on top, and proved something theoretically striking: local + global + random connections give same theoretical expressiveness as full attention, measured by ability to simulate Turing machines. Both achieve near-full-attention quality at fraction of cost.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Eight-token attention masks. Local window fills a band near the diagonal; a global token fills the first row and column; strided fills every third column; random fills a few cells per row. Longformer combines local and global; BigBird adds random."><title>Eight-token attention masks. Local window fills a band near the diagonal; a global token fills the first row and column; strided fills every third column; random fills a few cells per row. Longformer combines local and global; BigBird adds random.</title><desc>Each filled cell is one query-key score that is computed; sparse patterns fill only a small part of the n × n grid.</desc>
<text class="s" x="66" y="22" text-anchor="middle">local window</text>
<rect class="bx" x="21" y="31" width="89" height="89" rx="0"/>
<rect class="fa" x="22" y="32" width="10" height="10"/>
<rect class="fa" x="33" y="32" width="10" height="10"/>
<rect class="fa" x="22" y="43" width="10" height="10"/>
<rect class="fa" x="33" y="43" width="10" height="10"/>
<rect class="fa" x="44" y="43" width="10" height="10"/>
<rect class="fa" x="33" y="54" width="10" height="10"/>
<rect class="fa" x="44" y="54" width="10" height="10"/>
<rect class="fa" x="55" y="54" width="10" height="10"/>
<rect class="fa" x="44" y="65" width="10" height="10"/>
<rect class="fa" x="55" y="65" width="10" height="10"/>
<rect class="fa" x="66" y="65" width="10" height="10"/>
<rect class="fa" x="55" y="76" width="10" height="10"/>
<rect class="fa" x="66" y="76" width="10" height="10"/>
<rect class="fa" x="77" y="76" width="10" height="10"/>
<rect class="fa" x="66" y="87" width="10" height="10"/>
<rect class="fa" x="77" y="87" width="10" height="10"/>
<rect class="fa" x="88" y="87" width="10" height="10"/>
<rect class="fa" x="77" y="98" width="10" height="10"/>
<rect class="fa" x="88" y="98" width="10" height="10"/>
<rect class="fa" x="99" y="98" width="10" height="10"/>
<rect class="fa" x="88" y="109" width="10" height="10"/>
<rect class="fa" x="99" y="109" width="10" height="10"/>
<text class="s m" x="66" y="138" text-anchor="middle">22 of 64</text>
<text class="s" x="182" y="22" text-anchor="middle">global token</text>
<rect class="bx" x="137" y="31" width="89" height="89" rx="0"/>
<rect class="fa" x="138" y="32" width="10" height="10"/>
<rect class="fa" x="149" y="32" width="10" height="10"/>
<rect class="fa" x="160" y="32" width="10" height="10"/>
<rect class="fa" x="171" y="32" width="10" height="10"/>
<rect class="fa" x="182" y="32" width="10" height="10"/>
<rect class="fa" x="193" y="32" width="10" height="10"/>
<rect class="fa" x="204" y="32" width="10" height="10"/>
<rect class="fa" x="215" y="32" width="10" height="10"/>
<rect class="fa" x="138" y="43" width="10" height="10"/>
<rect class="fa" x="138" y="54" width="10" height="10"/>
<rect class="fa" x="138" y="65" width="10" height="10"/>
<rect class="fa" x="138" y="76" width="10" height="10"/>
<rect class="fa" x="138" y="87" width="10" height="10"/>
<rect class="fa" x="138" y="98" width="10" height="10"/>
<rect class="fa" x="138" y="109" width="10" height="10"/>
<text class="s m" x="182" y="138" text-anchor="middle">15 of 64</text>
<text class="s" x="298" y="22" text-anchor="middle">strided, k=3</text>
<rect class="bx" x="253" y="31" width="89" height="89" rx="0"/>
<rect class="fa" x="254" y="32" width="10" height="10"/>
<rect class="fa" x="287" y="32" width="10" height="10"/>
<rect class="fa" x="320" y="32" width="10" height="10"/>
<rect class="fa" x="254" y="43" width="10" height="10"/>
<rect class="fa" x="287" y="43" width="10" height="10"/>
<rect class="fa" x="320" y="43" width="10" height="10"/>
<rect class="fa" x="254" y="54" width="10" height="10"/>
<rect class="fa" x="287" y="54" width="10" height="10"/>
<rect class="fa" x="320" y="54" width="10" height="10"/>
<rect class="fa" x="254" y="65" width="10" height="10"/>
<rect class="fa" x="287" y="65" width="10" height="10"/>
<rect class="fa" x="320" y="65" width="10" height="10"/>
<rect class="fa" x="254" y="76" width="10" height="10"/>
<rect class="fa" x="287" y="76" width="10" height="10"/>
<rect class="fa" x="320" y="76" width="10" height="10"/>
<rect class="fa" x="254" y="87" width="10" height="10"/>
<rect class="fa" x="287" y="87" width="10" height="10"/>
<rect class="fa" x="320" y="87" width="10" height="10"/>
<rect class="fa" x="254" y="98" width="10" height="10"/>
<rect class="fa" x="287" y="98" width="10" height="10"/>
<rect class="fa" x="320" y="98" width="10" height="10"/>
<rect class="fa" x="254" y="109" width="10" height="10"/>
<rect class="fa" x="287" y="109" width="10" height="10"/>
<rect class="fa" x="320" y="109" width="10" height="10"/>
<text class="s m" x="298" y="138" text-anchor="middle">24 of 64</text>
<text class="s" x="414" y="22" text-anchor="middle">random</text>
<rect class="bx" x="369" y="31" width="89" height="89" rx="0"/>
<rect class="fa" x="403" y="32" width="10" height="10"/>
<rect class="fa" x="414" y="32" width="10" height="10"/>
<rect class="fa" x="392" y="43" width="10" height="10"/>
<rect class="fa" x="447" y="43" width="10" height="10"/>
<rect class="fa" x="425" y="54" width="10" height="10"/>
<rect class="fa" x="447" y="54" width="10" height="10"/>
<rect class="fa" x="381" y="65" width="10" height="10"/>
<rect class="fa" x="414" y="65" width="10" height="10"/>
<rect class="fa" x="370" y="76" width="10" height="10"/>
<rect class="fa" x="436" y="76" width="10" height="10"/>
<rect class="fa" x="392" y="87" width="10" height="10"/>
<rect class="fa" x="447" y="87" width="10" height="10"/>
<rect class="fa" x="381" y="98" width="10" height="10"/>
<rect class="fa" x="403" y="98" width="10" height="10"/>
<rect class="fa" x="414" y="109" width="10" height="10"/>
<rect class="fa" x="447" y="109" width="10" height="10"/>
<text class="s m" x="414" y="138" text-anchor="middle">16 of 64</text>
<line class="gr" x1="20" y1="154" x2="460" y2="154"/>
<text class="s ac" x="66" y="176" text-anchor="middle">Longformer</text>
<rect class="bx" x="21" y="185" width="89" height="89" rx="0"/>
<rect class="fa" x="22" y="186" width="10" height="10"/>
<rect class="fa" x="33" y="186" width="10" height="10"/>
<rect class="fa" x="44" y="186" width="10" height="10"/>
<rect class="fa" x="55" y="186" width="10" height="10"/>
<rect class="fa" x="66" y="186" width="10" height="10"/>
<rect class="fa" x="77" y="186" width="10" height="10"/>
<rect class="fa" x="88" y="186" width="10" height="10"/>
<rect class="fa" x="99" y="186" width="10" height="10"/>
<rect class="fa" x="22" y="197" width="10" height="10"/>
<rect class="fa" x="33" y="197" width="10" height="10"/>
<rect class="fa" x="44" y="197" width="10" height="10"/>
<rect class="fa" x="22" y="208" width="10" height="10"/>
<rect class="fa" x="33" y="208" width="10" height="10"/>
<rect class="fa" x="44" y="208" width="10" height="10"/>
<rect class="fa" x="55" y="208" width="10" height="10"/>
<rect class="fa" x="22" y="219" width="10" height="10"/>
<rect class="fa" x="44" y="219" width="10" height="10"/>
<rect class="fa" x="55" y="219" width="10" height="10"/>
<rect class="fa" x="66" y="219" width="10" height="10"/>
<rect class="fa" x="22" y="230" width="10" height="10"/>
<rect class="fa" x="55" y="230" width="10" height="10"/>
<rect class="fa" x="66" y="230" width="10" height="10"/>
<rect class="fa" x="77" y="230" width="10" height="10"/>
<rect class="fa" x="22" y="241" width="10" height="10"/>
<rect class="fa" x="66" y="241" width="10" height="10"/>
<rect class="fa" x="77" y="241" width="10" height="10"/>
<rect class="fa" x="88" y="241" width="10" height="10"/>
<rect class="fa" x="22" y="252" width="10" height="10"/>
<rect class="fa" x="77" y="252" width="10" height="10"/>
<rect class="fa" x="88" y="252" width="10" height="10"/>
<rect class="fa" x="99" y="252" width="10" height="10"/>
<rect class="fa" x="22" y="263" width="10" height="10"/>
<rect class="fa" x="88" y="263" width="10" height="10"/>
<rect class="fa" x="99" y="263" width="10" height="10"/>
<text class="s ac" x="182" y="176" text-anchor="middle">BigBird</text>
<rect class="bx" x="137" y="185" width="89" height="89" rx="0"/>
<rect class="fa" x="138" y="186" width="10" height="10"/>
<rect class="fa" x="149" y="186" width="10" height="10"/>
<rect class="fa" x="160" y="186" width="10" height="10"/>
<rect class="fa" x="171" y="186" width="10" height="10"/>
<rect class="fa" x="182" y="186" width="10" height="10"/>
<rect class="fa" x="193" y="186" width="10" height="10"/>
<rect class="fa" x="204" y="186" width="10" height="10"/>
<rect class="fa" x="215" y="186" width="10" height="10"/>
<rect class="fa" x="138" y="197" width="10" height="10"/>
<rect class="fa" x="149" y="197" width="10" height="10"/>
<rect class="fa" x="160" y="197" width="10" height="10"/>
<rect class="fa" x="215" y="197" width="10" height="10"/>
<rect class="fa" x="138" y="208" width="10" height="10"/>
<rect class="fa" x="149" y="208" width="10" height="10"/>
<rect class="fa" x="160" y="208" width="10" height="10"/>
<rect class="fa" x="171" y="208" width="10" height="10"/>
<rect class="fa" x="193" y="208" width="10" height="10"/>
<rect class="fa" x="215" y="208" width="10" height="10"/>
<rect class="fa" x="138" y="219" width="10" height="10"/>
<rect class="fa" x="149" y="219" width="10" height="10"/>
<rect class="fa" x="160" y="219" width="10" height="10"/>
<rect class="fa" x="171" y="219" width="10" height="10"/>
<rect class="fa" x="182" y="219" width="10" height="10"/>
<rect class="fa" x="138" y="230" width="10" height="10"/>
<rect class="fa" x="171" y="230" width="10" height="10"/>
<rect class="fa" x="182" y="230" width="10" height="10"/>
<rect class="fa" x="193" y="230" width="10" height="10"/>
<rect class="fa" x="204" y="230" width="10" height="10"/>
<rect class="fa" x="138" y="241" width="10" height="10"/>
<rect class="fa" x="160" y="241" width="10" height="10"/>
<rect class="fa" x="182" y="241" width="10" height="10"/>
<rect class="fa" x="193" y="241" width="10" height="10"/>
<rect class="fa" x="204" y="241" width="10" height="10"/>
<rect class="fa" x="215" y="241" width="10" height="10"/>
<rect class="fa" x="138" y="252" width="10" height="10"/>
<rect class="fa" x="149" y="252" width="10" height="10"/>
<rect class="fa" x="171" y="252" width="10" height="10"/>
<rect class="fa" x="193" y="252" width="10" height="10"/>
<rect class="fa" x="204" y="252" width="10" height="10"/>
<rect class="fa" x="215" y="252" width="10" height="10"/>
<rect class="fa" x="138" y="263" width="10" height="10"/>
<rect class="fa" x="182" y="263" width="10" height="10"/>
<rect class="fa" x="204" y="263" width="10" height="10"/>
<rect class="fa" x="215" y="263" width="10" height="10"/>
<text class="s" x="250" y="204">Longformer =</text>
<text class="s ac" x="250" y="222">local + global</text>
<text class="s" x="250" y="248">BigBird =</text>
<text class="s ac" x="250" y="266">local + global + random</text>
<text class="s ok" x="250" y="290">n × w scores, not n × n</text>
<text class="s m" x="22" y="300">row = query, column = key</text>
</svg>
<figcaption>Each filled cell is one query-key score that is computed; sparse patterns fill only a small part of the n × n grid.</figcaption>
</figure>

Limitation? Sparse patterns are hand-designed. Someone must decide window size, number of global tokens, stride. Different tasks might want different patterns. And for tasks where important attention connections are neither local nor random — where model *needs* to discover which pairs matter — fixed patterns can miss things.

## Linear Attention — Rearranging the Math

Instead of deciding which pairs to skip, what if we change math so quadratic cost disappears entirely? That's idea behind linear attention.

Standard attention computes softmax(QKᵀ)V. Bottleneck is QKᵀ, which produces n × n attention matrix. Key matrix algebra observation: matrix multiplication is **associative**: (AB)C = A(BC). If we skip softmax — or approximate it — we can compute KᵀV first. That product has shape d × d (where d is head dimension, usually 64 or 128). Then we multiply Q by that d × d result. Cost goes from O(n²d) to O(nd²). Since d is small and fixed, that's linear in sequence length.

Catch is softmax. It's applied element-wise to n × n matrix, which means you can't factor it out of multiplication. Trick used by **Performer** (2020) and **Linformer** (2020): replace softmax with **kernel approximation**. Performer uses FAVOR+ (Fast Attention Via positive Orthogonal Random features), which approximates softmax kernel with random feature maps. Linformer takes different approach: it projects sequence length dimension of K and V down to smaller fixed size *k* using learned projection matrices, reducing attention matrix from n × n to n × k.

```python
# Standard attention: O(n²d) — build n×n first
scores = Q @ K.T           # shape: n × n  ← this is the problem
weights = softmax(scores)   # shape: n × n
output = weights @ V        # shape: n × d

# Linear attention (Performer-style): O(nd²) — build d×d first
Q_prime = phi(Q)            # apply random feature map
K_prime = phi(K)            # apply random feature map
kv = K_prime.T @ V          # shape: d × d  ← much smaller!
output = Q_prime @ kv       # shape: n × d
```

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Shapes. Standard attention multiplies Q, n by d, with K transposed, d by n, to get an n by n score matrix, then multiplies by V. Linear attention first multiplies phi of K transposed by V to get a small d by d matrix kv, then multiplies phi of Q by kv. Both give n by d output."><title>Shapes. Standard attention multiplies Q, n by d, with K transposed, d by n, to get an n by n score matrix, then multiplies by V. Linear attention first multiplies phi of K transposed by V to get a small d by d matrix kv, then multiplies phi of Q by kv. Both give n by d output.</title><desc>Changing the order of the products swaps the big n × n matrix for a small d × d one, so cost grows with n, not n².</desc>
<text class="s m" x="20" y="22">Standard: softmax(QKᵀ)V</text>
<rect class="bxa" x="20" y="36" width="24" height="72" rx="2"/>
<text x="32" y="77" text-anchor="middle">Q</text>
<text class="s m" x="32" y="124" text-anchor="middle">n×d</text>
<text x="58" y="77" text-anchor="middle">×</text>
<rect class="bxa" x="72" y="36" width="72" height="24" rx="2"/>
<text x="108" y="53" text-anchor="middle">Kᵀ</text>
<text class="s m" x="108" y="76" text-anchor="middle">d×n</text>
<text x="158" y="77" text-anchor="middle">=</text>
<rect class="bxw" x="172" y="36" width="72" height="72" rx="2"/>
<text x="208" y="77" text-anchor="middle">n × n</text>
<text class="s wa" x="208" y="124" text-anchor="middle">scores</text>
<text x="258" y="77" text-anchor="middle">×</text>
<rect class="bxa" x="272" y="36" width="24" height="72" rx="2"/>
<text x="284" y="77" text-anchor="middle">V</text>
<text class="s m" x="284" y="124" text-anchor="middle">n×d</text>
<text x="310" y="77" text-anchor="middle">=</text>
<rect class="bxo" x="324" y="36" width="24" height="72" rx="2"/>
<text class="s m" x="336" y="124" text-anchor="middle">n×d</text>
<text class="s wa" x="370" y="70">O(n²d)</text>
<text class="s m" x="370" y="88">builds n × n</text>
<line class="gr" x1="20" y1="140" x2="460" y2="140"/>
<text class="s m" x="20" y="160">Linear: φ(Q) · (φ(K)ᵀ V)</text>
<rect class="bxa" x="20" y="174" width="72" height="24" rx="2"/>
<text class="s" x="56" y="191" text-anchor="middle">φ(K)ᵀ</text>
<text class="s m" x="56" y="214" text-anchor="middle">d×n</text>
<text x="106" y="215" text-anchor="middle">×</text>
<rect class="bxa" x="120" y="174" width="24" height="72" rx="2"/>
<text x="132" y="215" text-anchor="middle">V</text>
<text class="s m" x="132" y="262" text-anchor="middle">n×d</text>
<text x="158" y="215" text-anchor="middle">=</text>
<rect class="bxo" x="172" y="174" width="24" height="24" rx="2"/>
<text class="s" x="184" y="191" text-anchor="middle">kv</text>
<text class="s ok" x="184" y="214" text-anchor="middle">d×d</text>
<text class="m" x="212" y="215" text-anchor="middle">→</text>
<rect class="bxa" x="230" y="174" width="24" height="72" rx="2"/>
<text class="s m" x="242" y="262" text-anchor="middle">φ(Q)</text>
<text x="268" y="215" text-anchor="middle">×</text>
<rect class="bxo" x="282" y="174" width="24" height="24" rx="2"/>
<text class="s" x="294" y="191" text-anchor="middle">kv</text>
<text x="320" y="215" text-anchor="middle">=</text>
<rect class="bxo" x="334" y="174" width="24" height="72" rx="2"/>
<text class="s m" x="346" y="262" text-anchor="middle">n×d</text>
<text class="s ok" x="372" y="208">O(nd²)</text>
<text class="s m" x="372" y="226">small d × d</text>
</svg>
<figcaption>Changing the order of the products swaps the big n × n matrix for a small d × d one, so cost grows with n, not n².</figcaption>
</figure>

Promise is beautiful: linear scaling means 100,000-token sequence costs 100× more than 1,000 tokens, not 10,000× more. Reality is messier. Kernel approximation introduces error. On tasks where exact token-to-token attention pattern matters — where model must attend very sharply to one or two specific tokens — approximation smooths things out and quality drops. Performer and Linformer showed impressive results on some benchmarks but never achieved dominance of next technique.

Think of sparse and linear attention like two strategies for crowded library. Sparse attention says "Look only at nearby shelves and few random ones across room." Linear attention says "Build compressed summary of every shelf so no need to visit each one." Both work. Both have blind spots. Neither is what most production systems ended up using.

## FlashAttention — The Trick That Actually Won

Need correct misconception. When I first heard "efficient attention," I assumed solution was mathematical — find clever approximation. FlashAttention is not that. It computes *exact* standard attention. Same math, same outputs, bit-for-bit identical results. Whole trick is how computation is *organized on GPU hardware*.

To understand FlashAttention, understand one GPU fact. Modern GPU has two kinds of memory. **High-bandwidth memory (HBM)** is large — 40 to 80 gigabytes on an A100 — but relatively slow to access. Think warehouse: lots of space, but trip to shelf takes time. **SRAM** (on-chip memory, sometimes called shared memory) is tiny — around 20 megabytes total across all streaming multiprocessors — but extremely fast. Think workbench: everything is within arm's reach.

Naive attention computation goes like this. Compute Q × Kᵀ, getting full n × n attention matrix. Write that matrix to HBM. Read it back from HBM to compute softmax. Write softmax result to HBM. Read it back to multiply by V. Write final output to HBM. Each read and write is trip to warehouse. For long sequences, we spend more time moving data between HBM and SRAM than doing arithmetic. Computation is **memory-bound**, not compute-bound.

FlashAttention, introduced by Tri Dao in 2022, eliminates those round trips with **tiling**. Instead of computing entire n × n attention matrix at once, it processes matrix in small blocks — tiles — that fit in SRAM. Algorithm loads tile of Q and tile of K into SRAM, computes attention scores, applies softmax (partially), multiplies by corresponding tile of V, and accumulates result. Then it moves to next tile. Full n × n matrix is never materialized in HBM.

Clever part is **online softmax trick**. Softmax needs denominator — sum of all exponentials — which normally requires seeing all values first. How do you compute softmax in tiles without seeing every value? Answer: maintain running statistics. For each row, track maximum value seen so far and running sum of exponentials. As each new tile arrives, update these statistics incrementally. When all tiles are processed, running statistics give exact softmax. No approximation. No error.

Trace tiny example. Suppose bookstore bot has 4-token sentence and we tile it into blocks of 2. We have Q with 4 rows and K with 4 columns. Instead of computing full 4 × 4 attention matrix, we process two tiles. Tile 1: Q rows [1,2] × K columns [1,2] — 2 × 2 block. We compute these 4 scores, find max per row, compute partial exponentials, and start accumulating weighted V. Tile 2: Q rows [1,2] × K columns [3,4] — another 2 × 2 block. We compute these scores, update running max (if we found larger value, we rescale previous partial sums), update running sum, and add more weighted V. After tile 2, we have exact answer for rows 1 and 2. Then we repeat for Q rows [3,4]. Full 4 × 4 matrix was never stored anywhere.

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="A 4 by 4 score matrix split into four 2 by 2 tiles. Tiles 1 and 2 cover query rows 1 and 2. Tile 1 starts the running max, running sum and output; tile 2 updates the max and rescales the old sums. Then rows 3 and 4 use tiles 3 and 4. Naive attention writes the n by n matrix to HBM; FlashAttention never stores it."><title>A 4 by 4 score matrix split into four 2 by 2 tiles. Tiles 1 and 2 cover query rows 1 and 2. Tile 1 starts the running max, running sum and output; tile 2 updates the max and rescales the old sums. Then rows 3 and 4 use tiles 3 and 4. Naive attention writes the n by n matrix to HBM; FlashAttention never stores it.</title><desc>FlashAttention walks the score matrix tile by tile and keeps only a running max and sum per row, so the full matrix never leaves SRAM.</desc>
<defs><marker id="b1006e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="65" y="44" text-anchor="middle">K1</text>
<text class="s m" x="44" y="70" text-anchor="end">Q1</text>
<text class="s m" x="95" y="44" text-anchor="middle">K2</text>
<text class="s m" x="44" y="100" text-anchor="end">Q2</text>
<text class="s m" x="125" y="44" text-anchor="middle">K3</text>
<text class="s m" x="44" y="130" text-anchor="end">Q3</text>
<text class="s m" x="155" y="44" text-anchor="middle">K4</text>
<text class="s m" x="44" y="160" text-anchor="end">Q4</text>
<rect class="bxa" x="50" y="50" width="60" height="60" rx="0"/>
<text class="h" x="80" y="86" text-anchor="middle">1</text>
<rect class="bxa" x="110" y="50" width="60" height="60" rx="0"/>
<text class="h" x="140" y="86" text-anchor="middle">2</text>
<rect class="bx" x="50" y="110" width="60" height="60" rx="0"/>
<text class="h" x="80" y="146" text-anchor="middle">3</text>
<rect class="bx" x="110" y="110" width="60" height="60" rx="0"/>
<text class="h" x="140" y="146" text-anchor="middle">4</text>
<text class="s m" x="110" y="192" text-anchor="middle">2 × 2 tiles fit in SRAM</text>
<text class="h" x="220" y="40">rows 1–2, in SRAM</text>
<rect class="bxa" x="220" y="52" width="240" height="30" rx="5"/>
<text class="s" x="340" y="72" text-anchor="middle">tile 1: start max, sum, O</text>
<path class="ln" d="M340,82 V94" marker-end="url(#b1006e)"/>
<rect class="bxa" x="220" y="96" width="240" height="46" rx="5"/>
<text class="s" x="340" y="115" text-anchor="middle">tile 2: new max? then</text>
<text class="s" x="340" y="133" text-anchor="middle">rescale old sum and O</text>
<path class="ln" d="M340,142 V154" marker-end="url(#b1006e)"/>
<rect class="bxo" x="220" y="156" width="240" height="30" rx="5"/>
<text class="s" x="340" y="176" text-anchor="middle">rows 1–2 done, exact</text>
<text class="s ac" x="220" y="206">per row: running max, sum, O</text>
<line class="gr" x1="20" y1="222" x2="460" y2="222"/>
<text x="20" y="250">Naive</text>
<text class="s wa" x="90" y="250">writes n × n to HBM, reads it back</text>
<text x="20" y="278">Flash</text>
<text class="s ok" x="90" y="278">n × n never stored; O(n) in HBM</text>
<text class="s m" x="20" y="304">Same exact output, 2–4× faster.</text>
</svg>
<figcaption>FlashAttention walks the score matrix tile by tile and keeps only a running max and sum per row, so the full matrix never leaves SRAM.</figcaption>
</figure>

Results are dramatic. FlashAttention delivers 2–4× wall-clock speedup over naive attention and uses far less memory, because it stores only O(n) values in HBM instead of O(n²). FlashAttention-2 (2023) improved parallelism further. This runs under hood of almost every modern large language model. If you remember one technique from this section, make it FlashAttention.

Pause on this, because insight is profound. Math didn't change. Algorithm didn't change. What changed was *respecting hardware*. Much of high-performance computing is understanding that data movement costs more than arithmetic, and designing algorithms that keep data close to computation. FlashAttention is masterclass in this principle.

Library analogy still applies. Sparse attention says "visit fewer shelves." Linear attention says "make summary map." FlashAttention says "bring shelves to my workbench in small batches." Same library, same books, same reading — but faster, because we stopped walking back and forth.

## The KV Cache — Why Inference Memory Blows Up

We've been talking about making attention efficient during training, where we process whole sequence at once. Inference is different beast. When bookstore bot generates response — one token at time, autoregressively — it runs full attention computation at every step. Generate token 1, run attention. Generate token 2, run attention over tokens 1–2. Generate token 100, run attention over all 100 tokens so far.

Wasteful part: when generating token 100, model computes new key and value vectors for every previous token — but tokens 1 through 99 haven't changed. Their keys and values are exactly same as when we generated token 99. We recompute same thing over and over.

**KV cache** is fix. After computing key and value vectors for each token, we store them. When generating next token, we only compute Q, K, and V for single new token, then look up cached keys and values for all previous tokens. Attention computation goes from processing *n* tokens' worth of K and V at step *n* to processing 1 new token plus cache lookup.

Trace this for bookstore bot generating "Your order has shipped." At step 1, we compute K₁ and V₁ for "Your" and cache them. At step 2, we compute K₂ and V₂ for "order", cache them, and attend over [K₁, K₂] and [V₁, V₂] using only new query Q₂. At step 3, we compute K₃ and V₃ for "has", cache them, and attend over [K₁, K₂, K₃] using Q₃. Each step adds one entry to cache instead of recomputing everything.

KV cache is what makes LLM inference feasible at all. Without it, generating each new token would be as expensive as processing entire sequence from scratch. With it, per-token cost is roughly constant. Difference between chatbot that responds in milliseconds and one that takes minutes.

Tradeoff: cache consumes memory. For each layer, for each attention head, we store key vector and value vector for every token generated so far. Rough calculation for 70-billion-parameter model with 80 layers, 64 attention heads, and head dimension of 128: KV cache for single sequence of 4,096 tokens requires about 80 × 64 × 4,096 × 128 × 2 (K and V) × 2 bytes (FP16) ≈ 10.7 gigabytes. For single user's conversation. Now imagine serving hundreds of users simultaneously — KV cache alone can dwarf model weights in memory consumption.

This is why KV cache became dominant bottleneck in LLM serving. Not compute, not model weights — per-request cache for ongoing conversations.

## Multi-Query and Grouped-Query Attention — Shrinking the Cache

KV cache problem has structural cause. In standard **multi-head attention**, every attention head has its own Q, K, and V projection matrices. If we have 64 heads, we store 64 separate K tensors and 64 separate V tensors per layer. That's what makes cache enormous.

In 2019, Noam Shazeer proposed **multi-query attention (MQA)**: keep 64 separate query heads, but share *single* K head and *single* V head across all of them. Every query head still gets its own perspective (its own Q projection), but all attend over same keys and values. KV cache shrinks by factor of 64 — from 64 K/V pairs to 1.

Trace this for bookstore bot. In standard multi-head attention with 4 heads, generating one token produces 4 key vectors and 4 value vectors to cache. After 100 tokens, cache holds 800 vectors per layer. With MQA, generating one token produces 1 key vector and 1 value vector, shared across all 4 heads. After 100 tokens, cache holds 200 vectors per layer. 4× reduction.

Concern with MQA is quality loss. Different heads are forced to attend over identical keys and values, which might limit model's ability to attend to different kinds of information simultaneously. In practice, quality hit is small for many tasks but noticeable for others.

**Grouped-query attention (GQA)**, introduced in Llama 2 paper (2023), is compromise that stuck. Instead of all heads sharing one K/V pair, you group heads. With 64 query heads and 8 groups, you have 8 K/V pairs — each serving 8 query heads. KV cache shrinks by 8× (instead of 64×), but each query group gets its own, somewhat specialized K and V. GQA is used in Llama 2, Llama 3, Mistral, and Gemma. Current sweet spot — most of MQA's memory savings with almost no measurable quality loss.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Three ways to share keys and values among 4 query heads. MHA has 4 K/V pairs, 800 cached vectors after 100 tokens. GQA with 2 groups has 2 pairs, 400 vectors. MQA has 1 shared pair, 200 vectors."><title>Three ways to share keys and values among 4 query heads. MHA has 4 K/V pairs, 800 cached vectors after 100 tokens. GQA with 2 groups has 2 pairs, 400 vectors. MQA has 1 shared pair, 200 vectors.</title><desc>Query heads that share one K/V pair need only one copy in the cache; GQA shares within groups, MQA shares across all heads.</desc>
<text class="h" x="80" y="28" text-anchor="middle">MHA</text>
<rect class="bxa" x="19" y="46" width="26" height="24" rx="3"/>
<text class="s" x="32" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="51" y="46" width="26" height="24" rx="3"/>
<text class="s" x="64" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="83" y="46" width="26" height="24" rx="3"/>
<text class="s" x="96" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="115" y="46" width="26" height="24" rx="3"/>
<text class="s" x="128" y="63" text-anchor="middle">Q</text>
<rect class="bx" x="19" y="124" width="26" height="26" rx="3"/>
<text class="s" x="32.0" y="142" text-anchor="middle">KV</text>
<path class="ln" d="M32,70 L32.0,122"/>
<rect class="bx" x="51" y="124" width="26" height="26" rx="3"/>
<text class="s" x="64.0" y="142" text-anchor="middle">KV</text>
<path class="ln" d="M64,70 L64.0,122"/>
<rect class="bx" x="83" y="124" width="26" height="26" rx="3"/>
<text class="s" x="96.0" y="142" text-anchor="middle">KV</text>
<path class="ln" d="M96,70 L96.0,122"/>
<rect class="bx" x="115" y="124" width="26" height="26" rx="3"/>
<text class="s" x="128.0" y="142" text-anchor="middle">KV</text>
<path class="ln" d="M128,70 L128.0,122"/>
<text class="s" x="80" y="176" text-anchor="middle">4 K/V pairs</text>
<text class="s wa" x="80" y="196" text-anchor="middle">800 vectors</text>
<text class="h" x="240" y="28" text-anchor="middle">GQA</text>
<rect class="bxa" x="179" y="46" width="26" height="24" rx="3"/>
<text class="s" x="192" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="211" y="46" width="26" height="24" rx="3"/>
<text class="s" x="224" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="243" y="46" width="26" height="24" rx="3"/>
<text class="s" x="256" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="275" y="46" width="26" height="24" rx="3"/>
<text class="s" x="288" y="63" text-anchor="middle">Q</text>
<rect class="bxo" x="179" y="124" width="58" height="26" rx="3"/>
<text class="s" x="208.0" y="142" text-anchor="middle">K V</text>
<path class="ln" d="M192,70 L208.0,122"/>
<path class="ln" d="M224,70 L208.0,122"/>
<rect class="bxo" x="243" y="124" width="58" height="26" rx="3"/>
<text class="s" x="272.0" y="142" text-anchor="middle">K V</text>
<path class="ln" d="M256,70 L272.0,122"/>
<path class="ln" d="M288,70 L272.0,122"/>
<text class="s" x="240" y="176" text-anchor="middle">2 K/V pairs</text>
<text class="s" x="240" y="196" text-anchor="middle">400 vectors</text>
<text class="h" x="400" y="28" text-anchor="middle">MQA</text>
<rect class="bxa" x="339" y="46" width="26" height="24" rx="3"/>
<text class="s" x="352" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="371" y="46" width="26" height="24" rx="3"/>
<text class="s" x="384" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="403" y="46" width="26" height="24" rx="3"/>
<text class="s" x="416" y="63" text-anchor="middle">Q</text>
<rect class="bxa" x="435" y="46" width="26" height="24" rx="3"/>
<text class="s" x="448" y="63" text-anchor="middle">Q</text>
<rect class="bxo" x="339" y="124" width="122" height="26" rx="3"/>
<text class="s" x="400.0" y="142" text-anchor="middle">K V</text>
<path class="ln" d="M352,70 L400.0,122"/>
<path class="ln" d="M384,70 L400.0,122"/>
<path class="ln" d="M416,70 L400.0,122"/>
<path class="ln" d="M448,70 L400.0,122"/>
<text class="s" x="400" y="176" text-anchor="middle">1 K/V pair</text>
<text class="s ok" x="400" y="196" text-anchor="middle">200 vectors</text>
<text class="s m" x="240" y="226" text-anchor="middle">4 query heads; cache per layer after 100 tokens</text>
</svg>
<figcaption>Query heads that share one K/V pair need only one copy in the cache; GQA shares within groups, MQA shares across all heads.</figcaption>
</figure>

Think of it like desks in office. Standard multi-head attention gives every employee own filing cabinet. MQA puts everyone around one shared cabinet. GQA creates team filing cabinets — small groups share, but not whole company. Practical trade-off between personalization and space efficiency.

Complementary technique: **PagedAttention**, used in vLLM serving framework. Even with GQA shrinking per-head cache, managing memory for thousands of concurrent users is messy. Traditional implementations allocate large contiguous memory block for each user's cache, even if conversation is short. PagedAttention borrows from operating systems: divide KV cache into fixed-size pages and map them dynamically, like virtual memory. Short conversations use few pages; long ones grow as needed. No wasted memory from over-allocation. If you deploy LLMs at scale, you'll spend more time thinking about KV cache management than model architecture.

## Speculative Decoding — Two Models, One Answer

Even with FlashAttention for efficient computation and GQA for lean cache, autoregressive generation has fundamental limitation: it's sequential. We generate one token, wait for it, use it to generate next, wait, and so on. GPU — machine built for massive parallelism — spends most of its time idle, waiting for each token to finish. Like factory with thousand workers where only one can work at time.

**Speculative decoding** breaks this sequential bottleneck with clever trick. We use two models: small, fast **draft model** and large, accurate **target model**. Draft model guesses next several tokens — say 8 at time. Then target model verifies all 8 guesses in single forward pass (which *can* be done in parallel, since we have all inputs). If first 5 guesses match what target model would have generated, we accept them all and move on. If guess 6 diverges, we reject it and everything after it, keeping only first 5.

Trace this for bookstore bot. Customer asks "When will my order arrive?" Draft model — small, cheap model — quickly generates 8 candidate tokens: "Your", "order", "is", "expected", "to", "arrive", "by", "Friday". Target model (our big, accurate model) takes these 8 tokens and, in single parallel forward pass, checks: would I have generated each of these? It agrees with "Your", "order", "is", "expected", "to", "arrive" but at position 7, it would have said "on" instead of "by". We accept first 6 tokens, discard rest, and start new draft from "arrive." Math works because **verification is cheaper than generation**. Target model can process 8 tokens in parallel about as fast as it processes 1 token — attention computation scales well with batch size. So instead of 8 sequential forward passes through big model (slow), we do 8 cheap passes through draft model (fast) plus 1 forward pass through big model (same cost as generating 1 token). If draft model is right most of time — and well-chosen draft model can be right 70–80% of time — we get 2–3× speedup with *zero quality loss*. Outputs are mathematically identical to what target model would have produced on its own.

<figure class="dg">
<svg viewBox="0 0 480 308" role="img" aria-label="Speculative decoding. The draft model guesses Your order is expected to arrive by Friday. The target model checks all 8 in one pass, accepts the first 6, rejects by because it would say on, and drops Friday. Eight slow passes become eight cheap passes plus one big pass."><title>Speculative decoding. The draft model guesses Your order is expected to arrive by Friday. The target model checks all 8 in one pass, accepts the first 6, rejects by because it would say on, and drops Friday. Eight slow passes become eight cheap passes plus one big pass.</title><desc>The small model guesses ahead; the big model checks all guesses at once and keeps the longest correct prefix.</desc>
<defs><marker id="b1006f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1006g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">draft model (small): guesses 8 tokens</text>
<rect class="bx" x="20" y="32" width="38.8" height="26" rx="3"/>
<text class="s" x="39.4" y="50" text-anchor="middle">Your</text>
<rect class="bx" x="64.8" y="32" width="46.0" height="26" rx="3"/>
<text class="s" x="87.8" y="50" text-anchor="middle">order</text>
<rect class="bx" x="116.8" y="32" width="24.4" height="26" rx="3"/>
<text class="s" x="129.0" y="50" text-anchor="middle">is</text>
<rect class="bx" x="147.2" y="32" width="67.6" height="26" rx="3"/>
<text class="s" x="181.0" y="50" text-anchor="middle">expected</text>
<rect class="bx" x="220.8" y="32" width="24.4" height="26" rx="3"/>
<text class="s" x="233.0" y="50" text-anchor="middle">to</text>
<rect class="bx" x="251.2" y="32" width="53.2" height="26" rx="3"/>
<text class="s" x="277.8" y="50" text-anchor="middle">arrive</text>
<rect class="bx" x="310.4" y="32" width="24.4" height="26" rx="3"/>
<text class="s" x="322.6" y="50" text-anchor="middle">by</text>
<rect class="bx" x="340.8" y="32" width="53.2" height="26" rx="3"/>
<text class="s" x="367.4" y="50" text-anchor="middle">Friday</text>
<path class="la" d="M200,62 V90" marker-end="url(#b1006f)"/>
<text class="s ac" x="210" y="80">target: checks all 8 at once</text>
<rect class="bxo" x="20" y="94" width="38.8" height="26" rx="3"/>
<text class="s" x="39.4" y="112" text-anchor="middle">Your</text>
<rect class="bxo" x="64.8" y="94" width="46.0" height="26" rx="3"/>
<text class="s" x="87.8" y="112" text-anchor="middle">order</text>
<rect class="bxo" x="116.8" y="94" width="24.4" height="26" rx="3"/>
<text class="s" x="129.0" y="112" text-anchor="middle">is</text>
<rect class="bxo" x="147.2" y="94" width="67.6" height="26" rx="3"/>
<text class="s" x="181.0" y="112" text-anchor="middle">expected</text>
<rect class="bxo" x="220.8" y="94" width="24.4" height="26" rx="3"/>
<text class="s" x="233.0" y="112" text-anchor="middle">to</text>
<rect class="bxo" x="251.2" y="94" width="53.2" height="26" rx="3"/>
<text class="s" x="277.8" y="112" text-anchor="middle">arrive</text>
<rect class="bxw" x="310.4" y="94" width="24.4" height="26" rx="3"/>
<text class="s" x="322.6" y="112" text-anchor="middle">by</text>
<rect class="bx dash" x="340.8" y="94" width="53.2" height="26" rx="3"/>
<text class="s m" x="367.4" y="112" text-anchor="middle">Friday</text>
<path class="lo" d="M20,126 v6 H304.4 v-6"/>
<text class="s ok" x="162.2" y="148" text-anchor="middle">accept 6</text>
<text class="s wa" x="322.6" y="142" text-anchor="middle">reject</text>
<path class="ln" d="M322.6,148 V162" marker-end="url(#b1006g)"/>
<rect class="bxo" x="300.6" y="164" width="44" height="24" rx="3"/>
<text class="s" x="322.6" y="181" text-anchor="middle">on</text>
<text class="s m" x="352.6" y="181">target says "on"</text>
<text class="s m" x="367.4" y="142" text-anchor="middle">drop</text>
<line class="gr" x1="20" y1="202" x2="460" y2="202"/>
<text class="s" x="20" y="224">big model alone: 8 slow passes</text>
<rect class="bxw" x="20" y="232" width="32" height="18" rx="2"/>
<rect class="bxw" x="56" y="232" width="32" height="18" rx="2"/>
<rect class="bxw" x="92" y="232" width="32" height="18" rx="2"/>
<rect class="bxw" x="128" y="232" width="32" height="18" rx="2"/>
<rect class="bxw" x="164" y="232" width="32" height="18" rx="2"/>
<rect class="bxw" x="200" y="232" width="32" height="18" rx="2"/>
<rect class="bxw" x="236" y="232" width="32" height="18" rx="2"/>
<rect class="bxw" x="272" y="232" width="32" height="18" rx="2"/>
<text class="s" x="20" y="272">with draft: 8 cheap passes + 1 big pass</text>
<rect class="bx" x="20" y="280" width="10" height="18" rx="2"/>
<rect class="bx" x="32" y="280" width="10" height="18" rx="2"/>
<rect class="bx" x="44" y="280" width="10" height="18" rx="2"/>
<rect class="bx" x="56" y="280" width="10" height="18" rx="2"/>
<rect class="bx" x="68" y="280" width="10" height="18" rx="2"/>
<rect class="bx" x="80" y="280" width="10" height="18" rx="2"/>
<rect class="bx" x="92" y="280" width="10" height="18" rx="2"/>
<rect class="bx" x="104" y="280" width="10" height="18" rx="2"/>
<rect class="bxo" x="120" y="280" width="32" height="18" rx="2"/>
<text class="s ok" x="170" y="294">2–3× faster, same output</text>
</svg>
<figcaption>The small model guesses ahead; the big model checks all guesses at once and keeps the longest correct prefix.</figcaption>
</figure>

I still find it surprising that this works so well. Key insight: most tokens in well-trained LLM are highly predictable — articles, prepositions, common phrases. Small model gets those right. Big model is truly needed only for harder decisions, and speculative decoding lets us skip ahead past easy ones.

## Recall
1. Why are attention heatmaps not a real explanation?
2. Why should a probing classifier stay simple, usually linear?
3. How does FlashAttention get faster without approximation?
4. What problem does grouped-query attention solve?
5. Why does speculative decoding not change the output?

<details><summary>Answers</summary>

1. Jain and Wallace showed that very different attention distributions can give the same predictions. Attention shows where information was routed, not what mattered for the decision.
2. A powerful probe can learn the property from scratch, even from random noise. If a linear probe finds it, the representation really holds it.
3. It tiles Q, K and V into blocks that fit in SRAM and uses an online softmax (running max and running sum). The full n × n matrix is never written to HBM, so it avoids slow memory traffic and stays exact.
4. The size of the KV cache. Groups of query heads share one K/V pair, for example 64 query heads in 8 groups gives an 8× smaller cache with almost no quality loss.
5. The target model checks all draft tokens in one parallel pass and keeps only those it would have generated itself. The output is identical, but you get about 2–3× speedup.

</details>

## Related on BackpropBytes
- [056 — The GPU: A Factory Floor, Not an Office](../topics/056-the-gpu-a-factory-floor-not-an-office.html)
- [Big-O, Big-Theta, Big-Omega notation](../learn/37-big-o-big-theta-big-omega-notation.html)
- [053 — Half-Precision Formats — Range, Mantissa, and Error](../topics/053-half-precision-formats-range-mantissa-and-error.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
