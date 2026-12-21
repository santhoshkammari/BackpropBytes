# Embeddings & Tokenization

*Word Embeddings · Subword Tokenization*

## Idea

Words must become dense vectors where nearby means similar. This section goes from one-hot vectors to Word2Vec, GloVe, FastText and contextual embeddings, then shows how subword tokenizers decide where to cut text.

## Picture

```mermaid
flowchart LR
    accTitle: Embeddings & Tokenization
    accDescr: Flowchart: One-hot no meaning, huge; Word2Vec Skip-gram and CBOW; GloVe global co-occurrence; FastText character n-grams; ELMo and BERT contextual vectors; Subword tokenizers BPE, ...
  A["One-hot<br/>no meaning, huge"] --> B["Word2Vec<br/>Skip-gram and CBOW"]
  B --> C["GloVe<br/>global co-occurrence"]
  C --> D["FastText<br/>character n-grams"]
  D --> E["ELMo and BERT<br/>contextual vectors"]
  E --> F["Subword tokenizers<br/>BPE, WordPiece, Unigram"]
  F --> G["Byte-level BPE<br/>no unknown token"]
  G --> H["Token embedding plus<br/>positional embedding"]
  H --> I["Model input"]
```

Raw text must become numbers before neural network can work. Embeddings and tokenization are front door of every language model. Nothing else starts before this.

Word embeddings are dense numerical word representations — compact vectors, usually 100 to 1,024 dimensions, where geometric proximity encodes semantic similarity. Idea goes back to distributional semantics in 1950s; modern jump started with Word2Vec in 2013. Tokenization decides where to cut text into pieces before embedding layer sees them. Together, embeddings and tokenization are front door of every language model. Nothing else starts before this.

## One-Hot Encoding and Why It Fails

Imagine movie review analyzer. It reads film comments, decides liked or not. First problem: model speaks numbers, users speak English. Need translation layer.

Start with tiny vocabulary of five words: "love," "hate," "great," "movie," and "boring." Simplest numeric mapping is **one-hot encoding** — give each word vector as long as vocabulary, put single 1 at assigned position, 0s everywhere else.

```text
# Our tiny vocabulary of 5 words
#           love  hate  great  movie  boring
# love    = [1,    0,    0,     0,     0   ]
# hate    = [0,    1,    0,     0,     0   ]
# great   = [0,    0,    1,     0,     0   ]
# movie   = [0,    0,    0,     1,     0   ]
# boring  = [0,    0,    0,     0,     1   ]
```

Five words, five dimensions. Each word sits at one corner of five-dimensional hypercube. Check distance between "love" and "great" — similar in review context. Dot product is 0. Check "love" and "boring." Also 0. Every distinct pair sits equally far apart. Representation tells model "love" is as unrelated to "great" as to "boring."

First problem: **one-hot vectors carry zero information about meaning**. Glorified ID numbers with many zeros.

Second problem: scale. Real English vocabulary has 50,000 to 100,000 words. Each word becomes 100,000-dimensional vector with 99,999 zeros. Multiply by dataset size, store ocean of nothing. Address system only. No clue which words live near each other.

Need representation where "love" and "great" sit close, "hate" and "boring" sit close, "love" and "boring" sit far. Geometry should mirror meaning. **Word embeddings** do this: dense vectors, usually 100 to 300 dimensions, where proximity encodes similarity.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Left: a 5 by 5 one-hot grid with ones on the diagonal, so every pair of words has dot product 0. Right: a dense 2-D sketch where love and great sit close together, hate and boring sit close together, and movie sits apart."><title>Left: a 5 by 5 one-hot grid with ones on the diagonal, so every pair of words has dot product 0. Right: a dense 2-D sketch where love and great sit close together, hate and boring sit close together, and movie sits apart.</title><desc>One-hot vectors are all equally far apart. Dense embeddings put words with similar meaning close together.</desc>
<text class="h" x="20" y="22">One-hot: 5 dims</text>
<text class="h" x="262" y="22">Embedding: dense</text>
<text class="s" x="93.0" y="94" transform="rotate(-60 93.0 94)">love</text>
<text class="s" x="119.0" y="94" transform="rotate(-60 119.0 94)">hate</text>
<text class="s" x="145.0" y="94" transform="rotate(-60 145.0 94)">great</text>
<text class="s" x="171.0" y="94" transform="rotate(-60 171.0 94)">movie</text>
<text class="s" x="197.0" y="94" transform="rotate(-60 197.0 94)">boring</text>
<text class="s" x="68" y="118" text-anchor="end">love</text>
<rect class="bxa" x="76" y="100" width="26" height="26"/>
<text class="s" x="89.0" y="118" text-anchor="middle">1</text>
<rect class="bx" x="102" y="100" width="26" height="26"/>
<text class="s m" x="115.0" y="118" text-anchor="middle">0</text>
<rect class="bx" x="128" y="100" width="26" height="26"/>
<text class="s m" x="141.0" y="118" text-anchor="middle">0</text>
<rect class="bx" x="154" y="100" width="26" height="26"/>
<text class="s m" x="167.0" y="118" text-anchor="middle">0</text>
<rect class="bx" x="180" y="100" width="26" height="26"/>
<text class="s m" x="193.0" y="118" text-anchor="middle">0</text>
<text class="s" x="68" y="144" text-anchor="end">hate</text>
<rect class="bx" x="76" y="126" width="26" height="26"/>
<text class="s m" x="89.0" y="144" text-anchor="middle">0</text>
<rect class="bxa" x="102" y="126" width="26" height="26"/>
<text class="s" x="115.0" y="144" text-anchor="middle">1</text>
<rect class="bx" x="128" y="126" width="26" height="26"/>
<text class="s m" x="141.0" y="144" text-anchor="middle">0</text>
<rect class="bx" x="154" y="126" width="26" height="26"/>
<text class="s m" x="167.0" y="144" text-anchor="middle">0</text>
<rect class="bx" x="180" y="126" width="26" height="26"/>
<text class="s m" x="193.0" y="144" text-anchor="middle">0</text>
<text class="s" x="68" y="170" text-anchor="end">great</text>
<rect class="bx" x="76" y="152" width="26" height="26"/>
<text class="s m" x="89.0" y="170" text-anchor="middle">0</text>
<rect class="bx" x="102" y="152" width="26" height="26"/>
<text class="s m" x="115.0" y="170" text-anchor="middle">0</text>
<rect class="bxa" x="128" y="152" width="26" height="26"/>
<text class="s" x="141.0" y="170" text-anchor="middle">1</text>
<rect class="bx" x="154" y="152" width="26" height="26"/>
<text class="s m" x="167.0" y="170" text-anchor="middle">0</text>
<rect class="bx" x="180" y="152" width="26" height="26"/>
<text class="s m" x="193.0" y="170" text-anchor="middle">0</text>
<text class="s" x="68" y="196" text-anchor="end">movie</text>
<rect class="bx" x="76" y="178" width="26" height="26"/>
<text class="s m" x="89.0" y="196" text-anchor="middle">0</text>
<rect class="bx" x="102" y="178" width="26" height="26"/>
<text class="s m" x="115.0" y="196" text-anchor="middle">0</text>
<rect class="bx" x="128" y="178" width="26" height="26"/>
<text class="s m" x="141.0" y="196" text-anchor="middle">0</text>
<rect class="bxa" x="154" y="178" width="26" height="26"/>
<text class="s" x="167.0" y="196" text-anchor="middle">1</text>
<rect class="bx" x="180" y="178" width="26" height="26"/>
<text class="s m" x="193.0" y="196" text-anchor="middle">0</text>
<text class="s" x="68" y="222" text-anchor="end">boring</text>
<rect class="bx" x="76" y="204" width="26" height="26"/>
<text class="s m" x="89.0" y="222" text-anchor="middle">0</text>
<rect class="bx" x="102" y="204" width="26" height="26"/>
<text class="s m" x="115.0" y="222" text-anchor="middle">0</text>
<rect class="bx" x="128" y="204" width="26" height="26"/>
<text class="s m" x="141.0" y="222" text-anchor="middle">0</text>
<rect class="bx" x="154" y="204" width="26" height="26"/>
<text class="s m" x="167.0" y="222" text-anchor="middle">0</text>
<rect class="bxa" x="180" y="204" width="26" height="26"/>
<text class="s" x="193.0" y="222" text-anchor="middle">1</text>
<text class="s wa" x="20" y="256">love·great = 0</text>
<text class="s wa" x="20" y="274">love·boring = 0</text>
<line class="gr" x1="246" y1="10" x2="246" y2="280"/>
<rect class="gr" x="262" y="40" width="206" height="190"/>
<circle class="fo" cx="320" cy="86" r="5"/><text class="s ok" x="329" y="90">love</text>
<circle class="fo" cx="372" cy="70" r="5"/><text class="s ok" x="381" y="74">great</text>
<circle class="fw" cx="296" cy="186" r="5"/><text class="s wa" x="305" y="190">hate</text>
<circle class="fw" cx="346" cy="206" r="5"/><text class="s wa" x="355" y="210">boring</text>
<circle class="fm" cx="420" cy="140" r="5"/><text class="s m" x="429" y="144">movie</text>
<text class="s m" x="262" y="256">near = similar meaning</text>
<text class="s m" x="262" y="274">sketch in 2-D; real: 100-300</text>
</svg>
<figcaption>One-hot vectors are all equally far apart. Dense embeddings put words with similar meaning close together.</figcaption>
</figure>

Question: how do we learn them?

## The Distributional Hypothesis

Answer comes from strong linguistics idea. In 1957, J.R. Firth wrote: "You shall know a word by the company it keeps." **Distributional hypothesis**: words in similar contexts tend to have similar meanings.

Back to movie reviews. Suppose dataset has these sentences:

```text
"I love this great movie"
"I love this amazing movie"
"I hate this boring movie"
"I hate this terrible movie"
```

Look at slots around "great" and "amazing." Both appear between "this" and "movie," after "love." Look at "boring" and "terrible." Same pattern, after "hate." No one told model meanings. Context alone shows "great" and "amazing" play similar roles, "boring" and "terrible" play similar roles, first pair links to "love," second pair to "hate." Distributional hypothesis is not proof that context equals meaning. Empirical rule. Works very well. If two words keep showing up in same neighborhoods, they are probably related. Not identical — "big" and "small" share contexts ("the \_\_\_ house") but mean opposites. Wrinkle later. Starting point: context carries lots of signal.

Next step: turn linguistic idea into training procedure. Tomas Mikolov and team at Google did this in 2013 with Word2Vec.

## Word2Vec: Learning Embeddings from Prediction

### Skip-gram — Predict the Neighbors

**Skip-gram** asks odd question. Given one word, can model predict nearby words? Task looks strange. Task forces model to learn rich representations.

Setup: take sentence like "I love this great movie" and slide window across it. If window size is 2, look two words each direction. When window centers on "great," context words are "love," "this," and "movie." Task: given "great," predict each neighbor.

Inside model sit two weight matrices. First is **embedding matrix**: maps each one-hot vector to dense embedding. This matrix matters; keep it after training. Second is **context matrix**: maps embedding space back to vocabulary space for predictions. Usually discard this one.

Feed "great" into model. Model looks up embedding for "great" — one row in embedding matrix — then uses it to predict "love," "this," and "movie." Loss measures error. Gradients flow backward, pushing embedding for "great" toward nearby words and away from unrelated words.

Repeat for every word in every sentence across corpus. Billions of small nudges. After enough passes, words from similar neighborhoods get similar vectors. "Great" and "amazing" converge because they predict similar context. "Great" and "refrigerator" diverge because neighborhoods differ.

That is Skip-gram. Simple task. Strong result. Vectors capture semantic structure no one hand-coded.

### CBOW — Predict the Center

**Continuous Bag of Words** (CBOW) flips Skip-gram. Use neighbors to predict center word. Given "love," "this," and "movie," predict "great."

Model averages context word embeddings into one vector — "bag of words" part. Word order inside context window gets dropped. Averaged vector predicts center word.

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="Sentence I love this great movie with a window around great; the context words are love, this and movie. Skip-gram takes great and predicts each of the three context words. CBOW averages the three context embeddings and predicts great."><title>Sentence I love this great movie with a window around great; the context words are love, this and movie. Skip-gram takes great and predicts each of the three context words. CBOW averages the three context embeddings and predicts great.</title><desc>Skip-gram predicts the neighbors from the center word. CBOW averages the neighbors to predict the center word.</desc>
<defs><marker id="b1102b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1102b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="36" width="28.4" height="30" rx="4"/>
<text class="m" x="34.2" y="56.0" text-anchor="middle">I</text>
<rect class="bxo" x="58.4" y="36" width="53.6" height="30" rx="4"/>
<text x="85.2" y="56.0" text-anchor="middle">love</text>
<rect class="bxo" x="122.0" y="36" width="53.6" height="30" rx="4"/>
<text x="148.8" y="56.0" text-anchor="middle">this</text>
<rect class="bxa" x="185.6" y="36" width="62.0" height="30" rx="4"/>
<text x="216.6" y="56.0" text-anchor="middle">great</text>
<rect class="bxo" x="257.6" y="36" width="62.0" height="30" rx="4"/>
<text x="288.6" y="56.0" text-anchor="middle">movie</text>
<path class="ln" d="M60,74 V80 H318 V74"/>
<text class="s m" x="189" y="98" text-anchor="middle">window = 2 around "great"</text>
<line class="gr" x1="20" y1="112" x2="460" y2="112"/>
<text class="h" x="20" y="136">Skip-gram</text>
<text class="h" x="262" y="136">CBOW</text>
<line class="gr" x1="246" y1="120" x2="246" y2="310"/>
<rect class="bxa" x="20" y="200" width="70" height="30" rx="5"/><text class="s" x="55" y="219.3" text-anchor="middle">great</text>
<rect class="bxo" x="150" y="152" width="70" height="30" rx="5"/><text class="s" x="185" y="171.3" text-anchor="middle">love</text>
<path class="la" d="M90,215 L146,167" marker-end="url(#b1102b)"/>
<rect class="bxo" x="150" y="200" width="70" height="30" rx="5"/><text class="s" x="185" y="219.3" text-anchor="middle">this</text>
<path class="la" d="M90,215 L146,215" marker-end="url(#b1102b)"/>
<rect class="bxo" x="150" y="248" width="70" height="30" rx="5"/><text class="s" x="185" y="267.3" text-anchor="middle">movie</text>
<path class="la" d="M90,215 L146,263" marker-end="url(#b1102b)"/>
<text class="s m" x="20" y="268">1 word in,</text>
<text class="s m" x="20" y="286">3 predictions</text>
<rect class="bxo" x="262" y="152" width="64" height="30" rx="5"/><text class="s" x="294" y="171.3" text-anchor="middle">love</text>
<path class="lo" d="M326,167 L349,207" marker-end="url(#b1102b2)"/>
<rect class="bxo" x="262" y="200" width="64" height="30" rx="5"/><text class="s" x="294" y="219.3" text-anchor="middle">this</text>
<path class="lo" d="M326,215 L349,215" marker-end="url(#b1102b2)"/>
<rect class="bxo" x="262" y="248" width="64" height="30" rx="5"/><text class="s" x="294" y="267.3" text-anchor="middle">movie</text>
<path class="lo" d="M326,263 L349,223" marker-end="url(#b1102b2)"/>
<circle class="bx" cx="370" cy="215" r="19"/><text class="s" x="370" y="219" text-anchor="middle">avg</text>
<path class="la" d="M389,215 H400" marker-end="url(#b1102b)"/>
<rect class="bxa" x="402" y="200" width="64" height="30" rx="5"/><text class="s" x="434" y="219.3" text-anchor="middle">great</text>
<text class="s m" x="262" y="306">order lost; 1 prediction</text>
</svg>
<figcaption>Skip-gram predicts the neighbors from the center word. CBOW averages the neighbors to predict the center word.</figcaption>
</figure>

CBOW trains faster because each window position makes one prediction, not several. Skip-gram often works better for rare words. Reason: rare center word in Skip-gram gets many gradient updates, one per context word. In CBOW, rare context word gets averaged with common words, so signal weakens.

In practice, Skip-gram shows up more, especially on smaller datasets. Gap shrinks as data grows. Both make good embeddings. Next problem: computation bottleneck.

### The Softmax Bottleneck and Negative Sampling

Problem almost killed Word2Vec early. To predict context word, model must produce probability distribution over *entire* vocabulary. For each training example, it scores every word, exponentiates all scores, divides by sum. That is **softmax** over 100,000+ words. Do this for every window position in every sentence across corpus of billions of words.

Cost is O(V) per training step, where V is vocabulary size. Brutal. Training would take years.

**Negative sampling** makes Word2Vec practical. Instead of asking "which word among 100,000 is most likely?" ask smaller question: "is this word-context pair real or fake?"

For each real pair — like ("great", "movie") — sample k random words that almost surely were not in context. Maybe "elephant," "Tuesday," and "carburetor." Now you have one positive and k negatives. Train binary classifier: push dot product of "great" and "movie" up, push dot products of "great" with noise words down.

```text
# Negative sampling objective for one (center, context) pair:
#
# Maximize:  log σ(v_movie · v_great)          ← real pair, push together
#          + log σ(-v_elephant · v_great)       ← fake pair, push apart
#          + log σ(-v_tuesday · v_great)        ← fake pair, push apart
#          + log σ(-v_carburetor · v_great)     ← fake pair, push apart
#
# σ is the sigmoid function
# k = 3 negative samples in this example (typically 5-15)
```

<figure class="dg">
<svg viewBox="0 0 480 334" role="img" aria-label="Top: full softmax compares the great vector with all 100,000 words, cost O of V. Bottom: negative sampling compares great with one real context word, movie, pushed up, and three noise words, elephant, Tuesday and carburetor, pushed down."><title>Top: full softmax compares the great vector with all 100,000 words, cost O of V. Bottom: negative sampling compares great with one real context word, movie, pushed up, and three noise words, elephant, Tuesday and carburetor, pushed down.</title><desc>Instead of scoring the whole vocabulary, each step scores one real pair and k noise pairs.</desc>
<defs><marker id="b1102c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1102c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b1102c3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Full softmax: score every word</text>
<rect class="bxa" x="20" y="40" width="80" height="30" rx="5"/><text class="s" x="60" y="59.3" text-anchor="middle">v_great</text>
<path class="ln" d="M100,55 H124" marker-end="url(#b1102c)"/>
<rect class="bxw" x="126" y="40" width="13" height="30"/>
<rect class="bxw" x="139" y="40" width="13" height="30"/>
<rect class="bxw" x="152" y="40" width="13" height="30"/>
<rect class="bxw" x="165" y="40" width="13" height="30"/>
<rect class="bxw" x="178" y="40" width="13" height="30"/>
<rect class="bxw" x="191" y="40" width="13" height="30"/>
<rect class="bxw" x="204" y="40" width="13" height="30"/>
<rect class="bxw" x="217" y="40" width="13" height="30"/>
<rect class="bxw" x="230" y="40" width="13" height="30"/>
<rect class="bxw" x="243" y="40" width="13" height="30"/>
<rect class="bxw" x="256" y="40" width="13" height="30"/>
<rect class="bxw" x="269" y="40" width="13" height="30"/>
<rect class="bxw" x="282" y="40" width="13" height="30"/>
<rect class="bxw" x="295" y="40" width="13" height="30"/>
<rect class="bxw" x="308" y="40" width="13" height="30"/>
<rect class="bxw" x="321" y="40" width="13" height="30"/>
<rect class="bxw" x="334" y="40" width="13" height="30"/>
<rect class="bxw" x="347" y="40" width="13" height="30"/>
<rect class="bxw" x="360" y="40" width="13" height="30"/>
<rect class="bxw" x="373" y="40" width="13" height="30"/>
<rect class="bxw" x="386" y="40" width="13" height="30"/>
<rect class="bxw" x="399" y="40" width="13" height="30"/>
<text class="m" x="430" y="60">…</text>
<text class="s wa" x="126" y="90">100,000 dot products + softmax: O(V)</text>
<line class="gr" x1="20" y1="106" x2="460" y2="106"/>
<text class="h" x="20" y="130">Negative sampling: k + 1 = 4 pairs</text>
<rect class="bxa" x="20" y="206" width="80" height="30" rx="5"/><text class="s" x="60" y="225.3" text-anchor="middle">v_great</text>
<rect class="bxo" x="170" y="148" width="90" height="28" rx="5"/><text class="s" x="215" y="166.3" text-anchor="middle">movie</text>
<path class="lo" d="M100,221 L166,162" marker-end="url(#b1102c2)"/>
<rect class="bxw" x="170" y="188" width="90" height="28" rx="5"/><text class="s" x="215" y="206.3" text-anchor="middle">elephant</text>
<path class="lw" d="M100,221 L166,202" marker-end="url(#b1102c3)"/>
<rect class="bxw" x="170" y="228" width="90" height="28" rx="5"/><text class="s" x="215" y="246.3" text-anchor="middle">Tuesday</text>
<path class="lw" d="M100,221 L166,242" marker-end="url(#b1102c3)"/>
<rect class="bxw" x="170" y="268" width="90" height="28" rx="5"/><text class="s" x="215" y="286.3" text-anchor="middle">carburetor</text>
<path class="lw" d="M100,221 L166,282" marker-end="url(#b1102c3)"/>
<text class="s ok" x="274" y="166">real pair: push σ(v·v) up</text>
<path class="lw" d="M270,190 h6 v104 h-6"/>
<text class="s wa" x="286" y="238">random noise words:</text>
<text class="s wa" x="286" y="256">push σ(v·v) down</text>
<text class="s m" x="20" y="322">cost O(k), k usually 5-15; noise drawn ∝ freq^(3/4)</text>
</svg>
<figcaption>Instead of scoring the whole vocabulary, each step scores one real pair and k noise pairs.</figcaption>
</figure>

Now each training step touches k + 1 words, not 100,000. Cost drops from O(V) to O(k), where k is usually 5 to 15. Larger datasets need fewer negatives; smaller datasets often need more.

Subtle detail: negative words are not sampled uniformly. They are sampled proportional to frequency^3/4. Mikolov team tried several exponents; 3/4 won empirically. Effect: frequency distribution gets flatter. Common words like "the" still appear often as negatives, but rare words appear more than raw frequency would give, so their embeddings train faster. Exponent 3/4 is empirical sweet spot, not theorem.

Another trick: **subsampling frequent words**. Words like "the" and "is" appear in almost every context window. They add little information but dominate training data. Word2Vec randomly drops high-frequency words during training, with drop probability rising with frequency. Training gets faster. Embedding quality often improves because remaining pairs carry more signal.

### The King–Queen Magic (and Its Limits)

Most famous Word2Vec result is analogy test. Take vector for "king," subtract vector for "man," add vector for "woman," then find nearest neighbor. Result: "queen."

Why this happens: model never got rules about gender or royalty. Co-occurrence patterns across huge text were enough to carve out something like gender direction and royalty direction in vector space. Arithmetic along those directions can land on sensible answers.

```text
# vec("king") - vec("man") + vec("woman") ≈ vec("queen")
#
# The vector difference (king - man) encodes something like
# "royalty without gender." Adding it to "woman" gives
# "royalty + female" → queen.
#
# Similarly:
# vec("paris") - vec("france") + vec("germany") ≈ vec("berlin")
# vec("bigger") - vec("big") + vec("cold") ≈ vec("colder")
```

Need caution. King–queen works because gender signal is strong and consistent in training data. Many analogies fail. Some succeed for bad reasons: "doctor" minus "man" plus "woman" often returns "nurse" because corpus contains stereotypes. Embeddings mirror training data, biases included. Bolukbasi et al. showed in 2016 that Word2Vec links "programmer" with male names and "homemaker" with female names. Real system needs bias auditing. Not optional.

## GloVe: The Global View

Word2Vec learns by sliding small window across text, one example at a time. No full-picture view. In 2014, Pennington, Socher, and Manning asked different question: what if we start with global picture?

**GloVe** (Global Vectors for Word Representation) starts with **co-occurrence matrix**. Giant table: one row per word, one column per word, entry X\_ij counts how often word i appears near word j across corpus. Movie review vocabulary might look like this:

```text
#           love  hate  great  movie  boring
# love      -     0     12     45     1
# hate      0     -     1      38     15
# great     12    1     -      30     0
# movie     45    38    30     -      20
# boring    1     15    0      20     -
#
# (numbers are illustrative)
```

"Love" co-occurs heavily with "movie" and "great," rarely with "boring." "Hate" co-occurs heavily with "movie" and "boring," rarely with "great." Meaning structure already shows up in table. GloVe compresses that structure into dense vectors.

Model learns vectors w\_i and w\_j plus bias terms so dot product approximates log co-occurrence count:

```text
# GloVe objective:
# w_i · w_j + b_i + b_j  ≈  log(X_ij)
#
# The loss weights each pair by f(X_ij), a function that:
# - Caps the influence of very frequent pairs (so "the"+"the" doesn't dominate)
# - Ignores very rare pairs (noise)
# f(x) = (x / x_max)^0.75  if x < x_max, else 1
```

Why logarithm? Raw co-occurrence counts span huge range. "The" might appear with "movie" 50,000 times while "exquisite" appears with "movie" 3 times. Log-space compresses range and makes optimization behave better.

Key GloVe idea: *ratios* of co-occurrence probabilities. For "ice," "steam," and "solid," ratio P(solid | ice) / P(solid | steam) is large. For "gas," ratio is small. For "water," ratio is near 1. These ratios separate "ice" from "steam" more cleanly than raw probabilities. GloVe trains dot products to reflect those ratios.

Surprising link: Levy and Goldberg showed in 2014 that Word2Vec with negative sampling *implicitly* factorizes a shifted pointwise mutual information matrix, close to log co-occurrence matrix. So Word2Vec and GloVe are more alike than they look. One uses local prediction, other uses global factorization, but both reach similar solutions. In practice, good Word2Vec and good GloVe embeddings perform similarly on many benchmarks. Choice often depends on pretrained vectors, not inherent superiority.

## FastText: Breaking Words into Pieces

Word2Vec and GloVe share hard flaw: each word is atomic. Model sees "loving" as unrelated to "love." If word never appeared in training, no vector. Game over. Model emits useless `[UNK]` token.

Feel pain in movie review analyzer. User writes: "unbelievably loveable cinematography." "Unbelievably" was not in training corpus. Neither was "loveable" if corpus only had "lovable." Word2Vec fails on both. Two of three words lost.

**FastText**, from Bojanowski et al. at Facebook AI Research in 2017, fixes this by cracking words open. Instead of treating "loving" as one symbol, FastText represents it as bag of **character n-grams** — overlapping slices of 3 to 6 characters, plus whole word:

```text
# FastText decomposes "loving" into character n-grams
# (using angle brackets as word boundary markers)
#
# n=3:  <lo, lov, ovi, vin, ing, ng>
# n=4:  <lov, lovi, ovin, ving, ing>
# n=5:  <lovi, lovin, oving, ving>
# n=6:  <lovin, loving, oving>
# whole word: <loving>
#
# The word's embedding = sum of all these n-gram vectors
```

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="The word loving with boundary marks becomes 6 character 3-grams, 12 more n-grams of length 4 to 6, and the whole word. Their 19 vectors are summed into the word vector."><title>The word loving with boundary marks becomes 6 character 3-grams, 12 more n-grams of length 4 to 6, and the whole word. Their 19 vectors are summed into the word vector.</title><desc>FastText builds a word vector by adding up the vectors of its character n-grams, so related and unseen words share parts.</desc>
<defs><marker id="b1102e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">FastText: a word is a bag of n-grams</text>
<rect class="bxw" x="20" y="36" width="28" height="30"/><text class="mono" x="34" y="56" text-anchor="middle">&lt;</text>
<rect class="bx" x="48" y="36" width="28" height="30"/><text class="mono" x="62" y="56" text-anchor="middle">l</text>
<rect class="bx" x="76" y="36" width="28" height="30"/><text class="mono" x="90" y="56" text-anchor="middle">o</text>
<rect class="bx" x="104" y="36" width="28" height="30"/><text class="mono" x="118" y="56" text-anchor="middle">v</text>
<rect class="bx" x="132" y="36" width="28" height="30"/><text class="mono" x="146" y="56" text-anchor="middle">i</text>
<rect class="bx" x="160" y="36" width="28" height="30"/><text class="mono" x="174" y="56" text-anchor="middle">n</text>
<rect class="bx" x="188" y="36" width="28" height="30"/><text class="mono" x="202" y="56" text-anchor="middle">g</text>
<rect class="bxw" x="216" y="36" width="28" height="30"/><text class="mono" x="230" y="56" text-anchor="middle">&gt;</text>
<text class="s m" x="260" y="56">&lt; &gt; mark word edges</text>
<text class="s m" x="20" y="92">n = 3</text>
<rect class="bxa" x="20" y="100" width="35.6" height="28" rx="4"/>
<text class="s mono" x="37.8" y="118.3" text-anchor="middle">&lt;lo</text>
<rect class="bxa" x="61.6" y="100" width="35.6" height="28" rx="4"/>
<text class="s mono" x="79.4" y="118.3" text-anchor="middle">lov</text>
<rect class="bxa" x="103.2" y="100" width="35.6" height="28" rx="4"/>
<text class="s mono" x="121.0" y="118.3" text-anchor="middle">ovi</text>
<rect class="bxa" x="144.8" y="100" width="35.6" height="28" rx="4"/>
<text class="s mono" x="162.6" y="118.3" text-anchor="middle">vin</text>
<rect class="bxa" x="186.4" y="100" width="35.6" height="28" rx="4"/>
<text class="s mono" x="204.2" y="118.3" text-anchor="middle">ing</text>
<rect class="bxa" x="228.0" y="100" width="35.6" height="28" rx="4"/>
<text class="s mono" x="245.8" y="118.3" text-anchor="middle">ng&gt;</text>
<text class="s m" x="20" y="150">n = 4, 5, 6: 12 more, like lovi, oving</text>
<rect class="bxo" x="20" y="160" width="71.6" height="28" rx="4"/>
<text class="s mono" x="55.8" y="178.3" text-anchor="middle">&lt;loving&gt;</text>
<text class="s m" x="122" y="179">+ the whole word</text>
<path class="la" d="M140,196 V226" marker-end="url(#b1102e)"/>
<rect class="bxa" x="20" y="228" width="240" height="32" rx="5"/><text class="s" x="140" y="248.3" text-anchor="middle">sum of 19 vectors</text>
<path class="la" d="M260,244 H294" marker-end="url(#b1102e)"/>
<rect class="bxo" x="296" y="228" width="130" height="32" rx="5"/><text class="s" x="361" y="248.3" text-anchor="middle">vec(loving)</text>
<text class="s ok" x="20" y="290">loved, loveable share "lov": their vectors land close</text>
<text class="s ok" x="20" y="308">an unseen word still gets a vector from its parts</text>
</svg>
<figcaption>FastText builds a word vector by adding up the vectors of its character n-grams, so related and unseen words share parts.</figcaption>
</figure>

Each character n-gram gets its own vector. Word embedding is sum of all n-gram vectors. Training works like Word2Vec Skip-gram with negative sampling; only center-word vector construction changes.

This gives two big gains. First, **out-of-vocabulary words stop being fatal**. Even if "unbelievably" never appeared in training, FastText can build reasonable vector from character n-grams seen in words like "unbelievable," "incredibly," and "believable." Model never saw exact word, but saw most parts.

Second, **morphological relationships emerge automatically**. "Love," "loved," "loving," and "loveable" share n-grams like "lov" and "love." Their vectors end up close — not because anyone encoded English conjugation rules, but because shared character sequences share n-gram vectors. This helps especially in **morphologically rich languages** like Turkish, Finnish, and German. In Turkish, one root verb can create hundreds of inflected forms. Word2Vec treats forms as separate; FastText captures structural kinship.

Back to movie review analyzer. With FastText, "unbelievably" gets reasonable vector, close to "unbelievable" and "incredibly." "Loveable" gets vector close to "lovable" and "love." Model can still work. FastText can place unseen words from their parts.

## Cosine Similarity and Embedding Geometry

Need way to compare word vectors. Standard tool is **cosine similarity**: cosine of angle between two vectors. Range: −1 for opposite directions, 0 for perpendicular or unrelated, 1 for same direction.

```text
# cos(a, b) = (a · b) / (||a|| × ||b||)
#
# Think of it as: how much do these vectors point
# in the same direction, ignoring how long they are?
```

Why cosine, not Euclidean distance? Cosine ignores magnitude and focuses on direction. That matters because embedding magnitude often correlates with word frequency. You do not want "the" to look similar to everything. Direction should carry semantic signal. Cosine factors out length.

Common surprise: "good" and "bad" often have cosine similarity around 0.5 to 0.7. Feels wrong; they are antonyms. But distributional similarity means similar usage, not similar sentiment. Antonyms fill same syntactic slots: "the food was \_\_\_," "that was a \_\_\_ idea." Raw embeddings cannot separate meaning similarity from usage similarity. Sentiment tasks need extra task-specific layers.

## The Polysemy Problem

Back to movie review analyzer. User writes: "The film's bank scenes were shot on location near the river bank." Same word appears twice with different meanings. With Word2Vec, GloVe, or FastText, both instances get *exact same vector* — weighted average of financial and geographic senses, dominated by whichever sense was more common in training. Model cannot tell them apart.

This is **polysemy**: one word, multiple meanings, one representation. "Play" as theatrical performance and "play" as game verb share one vector. "Light" as illumination, not heavy, or ignite share one vector. Language is full of ambiguity. Static embeddings cannot resolve it.

For some tasks, this limit is tolerable. If 95% of "bank" in corpus means financial bank, static embedding may work for document classification. But tasks needing precise understanding — question answering, named entity recognition, machine translation — hit hard ceiling with one vector per word.

## ELMo: Context Enters the Picture

**ELMo** (Embeddings from Language Models), from Peters et al. in 2018, broke this ceiling. Core idea: do not look up fixed vector. *Run whole sentence through deep neural network* and use internal states as word representations. Sentence context shapes each word vector.

ELMo uses two-layer **bidirectional LSTM** trained as language model. Forward LSTM reads left-to-right and predicts next word. Backward LSTM reads right-to-left and predicts previous word. At inference time, each word position gets three vectors: one from character-level CNN at bottom for morphology and spelling patterns, one from first LSTM layer for syntax like part-of-speech and grammatical role, and one from second LSTM layer for semantics like word sense and topic.

Final embedding is learned weighted mix of all three layers. Key trick: downstream tasks learn *different* weights. Part-of-speech tagger leans on first LSTM layer. Sentiment classifier leans more on second. Each task finds its own mix automatically.

Now "bank" in "I deposited money at the bank" gets vector shaped by "deposited" and "money." "Bank" in "I sat on the river bank" gets different vector shaped by "river." Same word. Different representations. That is contextual embedding.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: a static model looks up one row for bank, so both sentences get the same vector with the senses mixed. Right: a contextual model reads each whole sentence and gives bank one vector for the money sense and another for the river sense."><title>Left: a static model looks up one row for bank, so both sentences get the same vector with the senses mixed. Right: a contextual model reads each whole sentence and gives bank one vector for the money sense and another for the river sense.</title><desc>A lookup table gives "bank" one vector everywhere. A contextual model gives it a new vector in each sentence.</desc>
<defs><marker id="b1102f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1102f2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Static: Word2Vec</text>
<text class="h" x="262" y="22">Contextual: ELMo, BERT</text>
<line class="gr" x1="246" y1="10" x2="246" y2="282"/>
<rect class="bx" x="20" y="40" width="210" height="28" rx="5"/><text class="s" x="125" y="58.3" text-anchor="middle">…money at the bank</text>
<rect class="bx" x="20" y="76" width="210" height="28" rx="5"/><text class="s" x="125" y="94.3" text-anchor="middle">…the river bank</text>
<path class="ln" d="M125,104 V130" marker-end="url(#b1102f)"/>
<rect class="bx" x="20" y="132" width="210" height="32" rx="5"/><text class="s" x="125" y="152.3" text-anchor="middle">lookup row "bank"</text>
<path class="ln" d="M125,164 V188" marker-end="url(#b1102f)"/>
<rect class="bxw" x="80" y="190" width="18" height="22"/>
<rect class="bxw" x="98" y="190" width="18" height="22"/>
<rect class="bxw" x="116" y="190" width="18" height="22"/>
<rect class="bxw" x="134" y="190" width="18" height="22"/>
<rect class="bxw" x="152" y="190" width="18" height="22"/>
<text class="s wa" x="20" y="236">one vector for both:</text>
<text class="s wa" x="20" y="254">senses mixed</text>
<rect class="bx" x="262" y="40" width="206" height="28" rx="5"/><text class="s" x="365" y="58.3" text-anchor="middle">…money at the bank</text>
<rect class="bx" x="262" y="76" width="206" height="28" rx="5"/><text class="s" x="365" y="94.3" text-anchor="middle">…the river bank</text>
<path class="la" d="M365,104 V130" marker-end="url(#b1102f2)"/>
<rect class="bxa" x="262" y="132" width="206" height="32" rx="5"/><text class="s" x="365" y="152.3" text-anchor="middle">net reads whole sentence</text>
<path class="la" d="M320,164 V188" marker-end="url(#b1102f2)"/>
<path class="la" d="M410,164 V188" marker-end="url(#b1102f2)"/>
<rect class="bxa" x="284" y="190" width="18" height="22"/>
<rect class="bxo" x="374" y="190" width="18" height="22"/>
<rect class="bxa" x="302" y="190" width="18" height="22"/>
<rect class="bxo" x="392" y="190" width="18" height="22"/>
<rect class="bxa" x="320" y="190" width="18" height="22"/>
<rect class="bxo" x="410" y="190" width="18" height="22"/>
<rect class="bxa" x="338" y="190" width="18" height="22"/>
<rect class="bxo" x="428" y="190" width="18" height="22"/>
<text class="s ac" x="320" y="232" text-anchor="middle">bank₁</text>
<text class="s ac" x="320" y="250" text-anchor="middle">money</text>
<text class="s ok" x="410" y="232" text-anchor="middle">bank₂</text>
<text class="s ok" x="410" y="250" text-anchor="middle">river</text>
<text class="s m" x="262" y="276">same word, two vectors</text>
</svg>
<figcaption>A lookup table gives "bank" one vector everywhere. A contextual model gives it a new vector in each sentence.</figcaption>
</figure>

ELMo hit state of art on six NLP benchmarks when published. Bigger contribution was conceptual. Word vectors do not need fixed lookup table. They can come from *function* conditioned on context.

## From ELMo to BERT: The Transformer Revolution

ELMo used bidirectional LSTMs. They work, but they process text sequentially, word by word. That limits speed and usable context range. In late 2018, Devlin et al. published **BERT** (Bidirectional Encoder Representations from Transformers), replacing LSTMs with **self-attention**. Self-attention lets every word attend to every other word at once, regardless of distance. Relevant point here: BERT embeddings are richer, faster to compute, and better at long-range dependencies than ELMo embeddings.

BERT takes token sequence, passes it through 12 or 24 self-attention layers, and outputs contextual embedding for each token position. Output at each position is function of *all* input tokens. Whole sentence shapes every word representation.

After BERT, contextual embeddings became default. GPT, RoBERTa, XLNet, ALBERT — all use contextual embeddings. Architectures and training differ, core idea stays: words do not have fixed meanings; context determines meaning.

Jump from one vector per word to different vector for same word in every sentence can feel unsettling. Harder to inspect, visualize, and debug. Performance gain is real. Idea is also more honest. Words *do* change meaning with context.

## The Vocabulary Problem

We keep talking about turning words into vectors. Harder question hides underneath: what is a "word"?

Back to movie review analyzer. Vocabulary has 50,000 English words. User writes: "The cinematographer's visualizations were unbelievably breathtaking." Which words are in vocabulary? "The" and "were," yes. "Cinematographer's," maybe not. "Visualizations," maybe not. "Unbelievably," unlikely. "Breathtaking," maybe.

Every out-of-vocabulary word collapses into one `[UNK]` token. Unknown. Model learns nothing from it. In domains like medical records, legal contracts, or user social media, 10 to 15 percent of words may become unknown. Like reading book with every seventh word blacked out.

Could go other way: **character-level tokenization**. Make every letter, space, and punctuation mark its own token. Then nothing is unknown; vocabulary is about 256 symbols or fewer for English. Problem: sequences get absurdly long. "The cat sat" jumps from 3 tokens to 11. Transformer context window is fixed. You spend it spelling words instead of processing meaning. Model also must learn that "c-a-t," "C-A-T," and "c-a-t-s" relate, even though letters arrive separately.

**Subword tokenization** is sweet spot. Keep common words whole — "the," "movie," "great" stay single tokens. Split rare words into reusable pieces — "unbelievably" becomes "un" + "believ" + "ably." Pieces carry meaning and can be reused. "Unbreakable" shares "un" and "able" with other words. Like Lego bricks: many words, small reusable parts.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="The word unbelievably cut three ways: at word level it becomes the unknown token; at character level it becomes 12 tokens; with subwords it becomes un, believ and ably."><title>The word unbelievably cut three ways: at word level it becomes the unknown token; at character level it becomes 12 tokens; with subwords it becomes un, believ and ably.</title><desc>Words lose rare words, characters make long sequences, subwords keep both short and complete.</desc>
<text class="h" x="20" y="22">Three ways to cut "unbelievably"</text>
<text class="s m" x="20" y="48">word level (50,000 words)</text>
<rect class="bxw" x="20" y="56" width="62.0" height="30" rx="4"/>
<text class="wa" x="51.0" y="76.0" text-anchor="middle">[UNK]</text>
<text class="s wa" x="110" y="76">not in vocab: meaning lost</text>
<text class="s m" x="20" y="116">character level (~256 symbols)</text>
<rect class="bx" x="20" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="29.2" y="144.0" text-anchor="middle">u</text>
<rect class="bx" x="41.4" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="50.6" y="144.0" text-anchor="middle">n</text>
<rect class="bx" x="62.8" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="72.0" y="144.0" text-anchor="middle">b</text>
<rect class="bx" x="84.2" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="93.4" y="144.0" text-anchor="middle">e</text>
<rect class="bx" x="105.6" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="114.8" y="144.0" text-anchor="middle">l</text>
<rect class="bx" x="127.0" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="136.2" y="144.0" text-anchor="middle">i</text>
<rect class="bx" x="148.4" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="157.6" y="144.0" text-anchor="middle">e</text>
<rect class="bx" x="169.8" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="179.0" y="144.0" text-anchor="middle">v</text>
<rect class="bx" x="191.2" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="200.4" y="144.0" text-anchor="middle">a</text>
<rect class="bx" x="212.6" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="221.8" y="144.0" text-anchor="middle">b</text>
<rect class="bx" x="234.0" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="243.2" y="144.0" text-anchor="middle">l</text>
<rect class="bx" x="255.4" y="124" width="18.4" height="30" rx="4"/>
<text class="mono" x="264.6" y="144.0" text-anchor="middle">y</text>
<text class="s wa" x="283.8" y="144">12 tokens</text>
<text class="s m" x="20" y="184">subword (30,000-50,000 pieces)</text>
<rect class="bxo" x="20" y="192" width="36.8" height="30" rx="4"/>
<text x="38.4" y="212.0" text-anchor="middle">un</text>
<rect class="bxo" x="62.8" y="192" width="70.4" height="30" rx="4"/>
<text x="98.0" y="212.0" text-anchor="middle">believ</text>
<rect class="bxo" x="139.2" y="192" width="53.6" height="30" rx="4"/>
<text x="166.0" y="212.0" text-anchor="middle">ably</text>
<text class="s ok" x="204.8" y="212">3 reusable pieces</text>
<line class="gr" x1="20" y1="238" x2="460" y2="238"/>
<text class="s m" x="20" y="262">"The cat sat": 3 words, but 11 characters</text>
</svg>
<figcaption>Words lose rare words, characters make long sequences, subwords keep both short and complete.</figcaption>
</figure>

Vocabulary often lands around 30,000 to 50,000 tokens. Sequences stay manageable. Nothing is truly unknown. Next question: which pieces should tokenizer keep?

## Byte Pair Encoding (BPE)

**Byte Pair Encoding** started as 1994 compression algorithm, then Sennrich, Haddow, and Birch repurposed it for NLP in 2016. Recipe: start with characters. Find most frequent adjacent pair. Merge pair into new token. Repeat until target vocabulary size.

Walk through movie words. Suppose training corpus contains four words with these frequencies:

```text
# Word frequencies in our corpus:
# "loved"  (appears 50 times)  → l o v e d _
# "love"   (appears 40 times)  → l o v e _
# "movie"  (appears 60 times)  → m o v i e _
# "movies" (appears 30 times)  → m o v i e s _
#
# (_ marks end-of-word)
```

Count every adjacent pair across words, weighted by frequency. Pair ("o", "v") appears in "loved" 50 times, "love" 40, "movie" 60, "movies" 30 = 180 total. Most frequent pair. Merge it.

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="Horizontal bar chart of adjacent pair counts in the corpus loved 50, love 40, movie 60, movies 30: o v 180, e end-mark 100, then l o, m o, v e, v i and i e at 90 each, e d 50. The pair o v is merged first."><title>Horizontal bar chart of adjacent pair counts in the corpus loved 50, love 40, movie 60, movies 30: o v 180, e end-mark 100, then l o, m o, v e, v i and i e at 90 each, e d 50. The pair o v is merged first.</title><desc>BPE counts every adjacent pair, weighted by word frequency, and merges the most frequent one: o v, seen 180 times.</desc>
<text class="h" x="20" y="22">Pair counts before merge 1</text>
<text class="mono" x="20" y="54">o v</text>
<rect class="bxa" x="70" y="38" width="300.0" height="22"/>
<text class="s ac" x="378.0" y="54">180</text>
<text class="mono" x="20" y="82">e _</text>
<rect class="bx" x="70" y="66" width="166.7" height="22"/>
<text class="s" x="244.7" y="82">100</text>
<text class="mono" x="20" y="110">l o</text>
<rect class="bx" x="70" y="94" width="150.0" height="22"/>
<text class="s" x="228.0" y="110">90</text>
<text class="mono" x="20" y="138">m o</text>
<rect class="bx" x="70" y="122" width="150.0" height="22"/>
<text class="s" x="228.0" y="138">90</text>
<text class="mono" x="20" y="166">v e</text>
<rect class="bx" x="70" y="150" width="150.0" height="22"/>
<text class="s" x="228.0" y="166">90</text>
<text class="mono" x="20" y="194">v i</text>
<rect class="bx" x="70" y="178" width="150.0" height="22"/>
<text class="s" x="228.0" y="194">90</text>
<text class="mono" x="20" y="222">i e</text>
<rect class="bx" x="70" y="206" width="150.0" height="22"/>
<text class="s" x="228.0" y="222">90</text>
<text class="mono" x="20" y="250">e d</text>
<rect class="bx" x="70" y="234" width="83.3" height="22"/>
<text class="s" x="161.3" y="250">50</text>
<text class="s ac" x="320" y="78">most frequent:</text>
<text class="s ac" x="320" y="96">merge o v → ov</text>
<text class="s m" x="20" y="276">o v = 50 + 40 + 60 + 30 (it is in all 4 words)</text>
<text class="s m" x="20" y="294">_ marks the end of a word; counts use word frequency</text>
</svg>
<figcaption>BPE counts every adjacent pair, weighted by word frequency, and merges the most frequent one: o v, seen 180 times.</figcaption>
</figure>

```text
# Merge 1: ("o", "v") → "ov"
#
# "loved"  → l ov e d _    (×50)
# "love"   → l ov e _      (×40)
# "movie"  → m ov i e _    (×60)
# "movies" → m ov i e s _  (×30)
```

Recount. Now ("l", "ov"), ("ov", "i"), and ("ov", "e") each appear 90 times. Three-way tie. Break tie alphabetically and merge ("l", "ov").

```text
# Merge 2: ("l", "ov") → "lov"
#
# "loved"  → lov e d _     (×50)
# "love"   → lov e _       (×40)
# "movie"  → m ov i e _    (×60)
# "movies" → m ov i e s _  (×30)
```

Now ("lov", "e") appears 90 times. Merge it.

```text
# Merge 3: ("lov", "e") → "love"
#
# "loved"  → love d _      (×50)
# "love"   → love _        (×40)
# "movie"  → m ov i e _    (×60)
# "movies" → m ov i e s _  (×30)
```

After three merges, "love" is single token. "Loved" becomes "love" + "d" + "\_." Algorithm discovered that "loved" contains "love" from character frequency alone. No linguistics rules. No hand-coded verb tense logic.

Number of merges is hyperparameter that controls vocabulary size. Start with ~256 base characters, add one token per merge. GPT-2 uses about 50,257 tokens. GPT-4 uses around 100,000. LLaMA 3 uses 128,000. More tokens mean shorter sequences but larger embedding table.

Critical inference detail: BPE replays merge rules in *exact order* learned during training. It does not simply grab longest match. Merge priority list is tokenizer memory. Model must use exact tokenizer it trained with. Different merge table gives different token IDs, and embedding layer stops meaning same thing.

## WordPiece

**WordPiece** came from Schuster and Nakajima in 2012 for Japanese and Korean speech processing, then became famous as BERT tokenizer. At first glance it looks like BPE — start with characters, merge pairs. Key difference: merge criterion.

BPE merges most *frequent* pair. WordPiece merges pair that maximizes training-data *likelihood*. If tokens "a" and "b" are common alone but rarely together, merging helps little. If they appear together often *relative* to their separate frequencies, merge captures real pattern. This is closely tied to **pointwise mutual information** (PMI).

Result: vocabulary is a bit more linguistically aware than BPE. WordPiece more often merges real morphological units, not mere high-frequency accidents.

WordPiece uses marker `##` for continuation tokens. First piece of word has no prefix. Later pieces get `##`. Reconstruction is easy: strip prefix, join pieces.

```text
# BERT (WordPiece) tokenization examples:
#
# "unbelievable"  →  ["un", "##bel", "##ie", "##va", "##ble"]
# "tokenization"  →  ["token", "##ization"]
# "the cat sat"   →  ["the", "cat", "sat"]
#
# Common words stay whole. Rare words split into reusable pieces.
# "un" appears in un-happy, un-usual, un-likely — it learns negation.
# "##ble" appears in read-able, cap-able, comfort-able — it learns suffixes.
```

Model learns morphology without hand-written rules. Prefix "un" carries negation across many words. Suffix "##tion" appears in "action," "nation," "tokenization" and other nominalized forms. Patterns emerge from training statistics.

## Unigram and SentencePiece

BPE and WordPiece build bottom-up: start with characters, merge upward. **Unigram**, introduced by Taku Kudo in 2018, goes opposite way. Start with very large initial vocabulary — substrings up to some length plus all characters — then iteratively *remove* tokens that help corpus likelihood least.

Each token has probability, learned through expectation-maximization. A word can have several valid segmentations. "Unbreakable" could be ["un", "break", "able"], ["unbreak", "able"], or characters. Unigram scores each segmentation by product of token probabilities and picks highest-scoring one.

Multiple segmentations are feature, not bug. During training, you can **sample** different segmentations of same word. This is **subword regularization**. Sometimes "unbreakable" becomes ["un", "break", "able"], sometimes ["unbreak", "able"]. That acts like data augmentation and makes model robust to segmentation changes at test time. BPE and WordPiece are deterministic. Unigram gives controlled randomness.

**SentencePiece**, also by Kudo, is tokenization library that implements Unigram and BPE. Key idea: treat input as raw character stream, not pre-segmented words. Most tokenizers assume whitespace split already happened. SentencePiece does not. It treats spaces as normal characters, shown as ▁. So same system works for English, Chinese, Japanese, and more, without language-specific pre-processing rules.

SentencePiece powers T5, ALBERT, XLNet, and many multilingual models. No pre-tokenization design made it default choice for multilingual settings.

## Byte-Level BPE

GPT-2 added clever twist to BPE. Instead of starting with Unicode characters — about 150,000 possibilities — it starts with 256 raw **UTF-8 byte values**. Any text — English, Mandarin, Arabic, emoji, even binary data — first becomes byte sequence, then BPE merges run on bytes.

Result: no unknown token. Ever. Any byte sequence is representable because base vocabulary covers every possible byte. Unseen scripts, weird Unicode, creative emoji combos — all still tokenize. `[UNK]` disappears.

Tradeoff is cross-script efficiency. Common English word like "the" is 3 bytes in UTF-8, and merge table usually learns it as one token. Chinese character is also 3 bytes, rare emoji can be 4. If merge table has not learned that character well, one character may cost 3 to 4 tokens. In practice, byte-level BPE often uses about 1.3 to 1.5 times more tokens for non-Latin scripts than dedicated tokenizers for those languages.

Consequence is real. If tokenizer needs 1.5 times more tokens for Hindi than English, Hindi users get 1.5 times less context window and pay 1.5 times more per API call. Real equity issue in LLM deployment. Newer models like LLaMA 3 and Gemma use larger vocabularies — 128,000 to 256,000 tokens — partly to improve efficiency across languages.

## Vocabulary Size and Embedding Dimension

Two hyperparameters shape many downstream choices: vocabulary size and embedding dimension.

### Vocabulary Size

If vocabulary is too small — say 4,000 tokens — common words get shredded. "Understanding" might become five tokens. Sequences grow, context window gets wasted on fragments, training slows. If vocabulary is too large — say 500,000 tokens — embedding table explodes. Each token needs dense vector, often 768 to 4,096 dimensions, so embedding layer alone can hold hundreds of millions of parameters. Rare tokens also get few training examples, so embeddings stay noisy.

English-centric models often land around 30,000 to 50,000 tokens. Multilingual models go higher, around 100,000 to 256,000, because they must cover multiple scripts efficiently. Trend in 2023–2024 moved toward larger vocabularies as models grew. When rest of model has 70 billion parameters, bigger embedding table hurts less.

### Embedding Dimension

For classic static embeddings like Word2Vec and GloVe, common dimensions are 50, 100, 200, or 300. Smaller dimensions train faster and use less memory but may miss fine-grained distinctions. Larger dimensions can capture richer relations but may overfit on small datasets and usually show diminishing returns past 300.

For Transformer models, embedding dimension usually matches model hidden dimension. BERT-base uses 768, BERT-large 1,024, GPT-3 12,288, LLaMA-70B 8,192. Embedding width and model width should scale together. Little point in 4,096- dimensional embeddings feeding 768-dimensional Transformer.

Rough heuristic: make embedding dimension large enough that extra dimensions still help downstream performance, no larger. In practice, match pretrained model. If training from scratch, start with community defaults for your model scale, then adjust from validation results.

## Positional Embeddings: Giving Order to Orderless Models

Words become vectors. Order problem remains. Transformers process tokens in parallel, so they have no built-in sense of sequence order. "dog bites man" and "man bites dog" would look identical if you used only word embeddings, because same words appear. Self-attention compares all pairs but does not know which token came first.

**Positional embeddings** fix this by injecting position information into each token representation. Original Transformer paper used **sinusoidal positional encodings** — fixed mathematical functions that give each position unique pattern:

```text
# Sinusoidal positional encoding:
# PE(pos, 2i)   = sin(pos / 10000^(2i/d))
# PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
#
# pos = position in the sequence (0, 1, 2, ...)
# i = dimension index
# d = embedding dimension
#
# Each position gets a unique vector. Different dimensions
# oscillate at different frequencies, creating a unique
# "fingerprint" for each position.
```

Sinusoidal encodings are fixed, not learned. Nice property: relative positions can be computed from them. PE(pos + k) can be written as linear function of PE(pos), which in theory lets model learn relative position behavior.

Most modern models use **learned positional embeddings** instead: separate embedding table where each position from 0 to max\_length − 1 gets trainable vector. BERT and GPT-2 use this approach. Model learns whatever positional patterns help, without sinusoid constraint.

More recent models often use **Rotary Position Embeddings** (RoPE), including LLaMA. RoPE does not add positional vector. It rotates query and key vectors in attention by angle proportional to position. That naturally encodes *relative* position because angle between tokens depends on distance, not absolute index. RoPE handles long sequences better than fixed position tables and became dominant in modern LLMs.

Regardless of method, final model input combines token embedding and positional embedding. Token embedding says *what* token is. Positional embedding says *where* token sits. Need both.

<figure class="dg">
<svg viewBox="0 0 480 342" role="img" aria-label="Token ids of shape T look up a token table of shape V by d, giving a T by d what tensor. Positions 0 to T minus 1 look up a position table of shape max_len by d, giving a T by d where tensor. The two are added and go to the Transformer."><title>Token ids of shape T look up a token table of shape V by d, giving a T by d what tensor. Positions 0 to T minus 1 look up a position table of shape max_len by d, giving a T by d where tensor. The two are added and go to the Transformer.</title><desc>Each token's vector is its token embedding plus its position embedding, both of shape (T, d).</desc>
<defs><marker id="b1102i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1102i2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Token IDs to model input</text>
<rect class="bx" x="20" y="40" width="200" height="30" rx="5"/><text class="s" x="120" y="59.3" text-anchor="middle">token ids: (T,)</text>
<rect class="bx" x="262" y="40" width="206" height="30" rx="5"/><text class="s" x="365" y="59.3" text-anchor="middle">positions 0 … T−1</text>
<path class="ln" d="M120,70 V94" marker-end="url(#b1102i)"/>
<path class="ln" d="M365,70 V94" marker-end="url(#b1102i)"/>
<rect class="bxa" x="20" y="96" width="200" height="32" rx="5"/><text class="s" x="120" y="116.3" text-anchor="middle">token table (V, d)</text>
<rect class="bxa" x="262" y="96" width="206" height="32" rx="5"/><text class="s" x="365" y="116.3" text-anchor="middle">position table (max_len, d)</text>
<path class="ln" d="M120,128 V152" marker-end="url(#b1102i)"/>
<path class="ln" d="M365,128 V152" marker-end="url(#b1102i)"/>
<rect class="bx" x="20" y="154" width="200" height="30" rx="5"/><text class="s mono" x="120" y="173.3" text-anchor="middle">(T, d): what</text>
<rect class="bx" x="262" y="154" width="206" height="30" rx="5"/><text class="s mono" x="365" y="173.3" text-anchor="middle">(T, d): where</text>
<path class="la" d="M120,184 L227,214" marker-end="url(#b1102i2)"/>
<path class="la" d="M365,184 L257,214" marker-end="url(#b1102i2)"/>
<circle class="bxa" cx="242" cy="224" r="14"/><text class="l" x="242" y="230" text-anchor="middle">+</text>
<path class="la" d="M242,238 V254" marker-end="url(#b1102i2)"/>
<rect class="bxo" x="142" y="256" width="200" height="30" rx="5"/><text class="s" x="242" y="275.3" text-anchor="middle">(T, d) → Transformer</text>
<text class="s m" x="20" y="312">RoPE adds nothing here: it rotates q and k</text>
<text class="s m" x="20" y="330">inside attention by an angle set by position.</text>
</svg>
<figcaption>Each token's vector is its token embedding plus its position embedding, both of shape (T, d).</figcaption>
</figure>

## The Full Picture

Start: one-hot vectors — huge, wasteful, meaning-blind. Then distributional context showed how to learn meaning, leading to Skip-gram and CBOW. Negative sampling fixed softmax bottleneck. GloVe used global co-occurrence matrices. FastText broke words into character n-grams so unknown words became less fatal. Static embeddings hit ceiling because one word always meant one vector. ELMo and BERT broke that ceiling with context-shaped representations. Then tokenization took over:

BPE merges bottom-up, WordPiece merges by likelihood, Unigram prunes top-down, byte-level BPE removes unknown tokens. Final knobs: vocabulary size, embedding dimension, positional encoding.

Next time you see tokenizer config or embedding layer in model architecture, goal is simple: know what each piece does and why it exists. That mental model explains how raw text turns into tensors neural network can use.

### Resources

Sources that shaped this chapter:

- **Mikolov et al., "Efficient Estimation of Word Representations in Vector Space" (2013)** — Original Word2Vec paper. Short. Readable. Field-changing.
- **Pennington, Socher, Manning, "GloVe: Global Vectors for Word Representation" (2014)** — Read for co-occurrence-ratio insight.
- **Jay Alammar's "The Illustrated Word2Vec"** — Strong visual walkthrough. Good start for visual learners.
- **Levy & Goldberg, "Neural Word Embedding as Implicit Matrix Factorization" (2014)** — Shows Word2Vec and GloVe are more alike than they seem.
- **Peters et al., "Deep contextualized word representations" (2018)** — ELMo paper. Set conceptual groundwork for BERT and later models.
- **Hugging Face Tokenizers documentation** — Practical guide for training BPE, WordPiece, and Unigram tokenizers from scratch.
- **Kudo, "SentencePiece: A simple and language independent subword tokenizer" (2018)** — SentencePiece paper. Clear explanation of whitespace-handling design.

## Recall

1. Why does one-hot encoding fail as a word representation?
2. What does negative sampling change in Word2Vec training?
3. How can FastText give a vector to a word it never saw, like "unbelievably"?
4. What is polysemy, and how do contextual embeddings fix it?
5. How does BPE build its vocabulary, and why must a model use its exact tokenizer?

<details><summary>Answers</summary>

1. Every pair of words has dot product 0, so "love" is as far from "great" as from "boring": no meaning. And each vector is as long as the vocabulary (up to 100,000 dimensions), almost all zeros.
2. Instead of a softmax over the whole vocabulary (cost O(V) per step), it asks "is this word-context pair real or fake?" for one real pair and k random negatives, so each step touches k + 1 words (cost O(k), k usually 5 to 15).
3. It represents a word as the sum of its character n-gram vectors (3 to 6 characters plus the whole word). The n-grams were seen in other words such as "unbelievable" and "believable".
4. One word with many meanings ("bank" as money or river) gets one static vector. ELMo and BERT run the whole sentence through a network, so each occurrence gets a different vector shaped by its context.
5. Start with characters, merge the most frequent adjacent pair, repeat until the target size. At inference the merges are replayed in the exact learned order; a different merge table gives different token IDs, and the embedding layer stops meaning the same thing.

</details>

## Related on BackpropBytes

- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
- [004 — UTF-8 — How Text Becomes Bytes](../topics/004-utf-8-how-text-becomes-bytes.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
