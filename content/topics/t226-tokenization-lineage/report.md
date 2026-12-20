# 226 — Tokenization lineage: word → character → subword → byte-level

**Part:** 06 Sequence Models & Transformers · Tokens and Embeddings: The Model's Input
**Status:** done
**Method:** primary papers first (Gage, Sennrich, Schuster, Kudo, Radford) → cross-check with docs and running code (tiktoken)

## What we are looking at

A network reads integers. Tokenization is the map from a string to a list of integers, and it is the one part of the stack that is usually frozen before training and never learned end to end. The choice of granularity controls three things at once:

- **Vocabulary size** `V` — the embedding table is `V × d`, so `V` is a parameter cost.
- **Sequence length** `T` for a document of `N` characters: `T ≈ N / chars_per_token`. Attention costs `O(T²)`, so shorter sequences are quadratically cheaper.
- **What is representable** — whether a word the model has never seen can be read at all, or becomes `<unk>`.

The lineage is a single trade-off curve. Word level: tiny `T`, enormous `V`, unseen words unreadable. Character level: tiny `V`, enormous `T`. Subword: the compromise. Byte-level: character level with a vocabulary that provably covers every input.

## The pipeline

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The tokenization pipeline: raw text is normalized, split into chunks, cut into pieces by the model, and mapped to integer ids that feed the embedding. Decoding reverses the steps.">
<defs><marker id="r226p1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="30" y="20" width="270" height="34" rx="5"/>
<text x="165" y="42" text-anchor="middle">raw text: Hello, world!</text>
<text class="s m" x="314" y="42">text</text>
<path class="ln" d="M165,54 V70" marker-end="url(#r226p1)"/>
<rect class="bx" x="30" y="72" width="270" height="34" rx="5"/>
<text x="165" y="94" text-anchor="middle">normalize: NFKC, case rules</text>
<text class="s m" x="314" y="94">canonical</text>
<path class="ln" d="M165,106 V122" marker-end="url(#r226p1)"/>
<rect class="bx" x="30" y="124" width="270" height="34" rx="5"/>
<text x="165" y="146" text-anchor="middle">pre-tokenize: words, numbers, punct</text>
<text class="s m" x="314" y="146">chunks</text>
<path class="ln" d="M165,158 V174" marker-end="url(#r226p1)"/>
<rect class="bxa" x="30" y="176" width="270" height="34" rx="5"/>
<text x="165" y="198" text-anchor="middle">model: BPE / WordPiece / Unigram</text>
<text class="s m" x="314" y="198">pieces</text>
<path class="ln" d="M165,210 V226" marker-end="url(#r226p1)"/>
<rect class="bxo" x="30" y="228" width="270" height="34" rx="5"/>
<text class="mono" x="165" y="250" text-anchor="middle">ids [15496, 11, 995, 0]</text>
<text class="s m" x="314" y="250">integers</text>
<text class="s m" x="30" y="288">decode: ids → pieces → text (exact, unless a token was UNK)</text>
</svg>
<figcaption>The pipeline every model shares. The only real choice is the model in the middle.</figcaption>
</figure>

- **Normalize (optional).** Unicode normalization (NFC/NFKC), lower-casing, whitespace collapse. BERT lowercases; GPT-2 keeps case and does almost no normalization; SentencePiece has configurable normalization rules.
- **Pre-tokenize.** Cut into chunks (words, numbers, punctuation runs) so the model never merges across them. This is a regex in GPT-2 and a whitespace split (or nothing at all) in SentencePiece.
- **Model.** Apply the learned segmentation: replay BPE merges, match WordPiece pieces, or run Unigram Viterbi.
- **Map to ids.** Piece → integer, then special tokens (BOS, EOS) are added, then `nn.Embedding(V, d)` looks up the vectors.
- **Decode** reverses it: ids → pieces → concatenated text. Byte-level and SentencePiece decoders are lossless. A word-level decoder that saw `<unk>` is not.

## 1. Word level

The vocabulary is every word type in the training corpus (maybe pruned by minimum frequency). `"low"` and `"lower"` are unrelated ids: nothing is shared between them, and the embedding of a rare word is trained on almost no examples. Anything not in the vocabulary maps to a single `<unk>` id, so a name, a typo, a product code or a new slang word is literally invisible to the model. The vocabulary is also open: it grows with the corpus, and Zipf's law says most words are rare.

This was the default until 2015–2016: fixed word vocabularies with back-off dictionaries for out-of-vocabulary (OOV) words in machine translation.

## 2. Character level

The vocabulary is the set of characters in the corpus (a few hundred at most), or later the 256 bytes. Every string is representable, morphology is shared (`"play"`, `"plays"`, `"played"` all reuse pieces), and there is no OOV at all. The cost is sequence length: English averages roughly 4–5 characters per word plus spaces, so the same document becomes 4–5× longer. Attention is quadratic in length, so that is 16–25× more attention work, and long-range dependencies have further to travel.

Karpathy's `char-rnn` (2015) showed character-level LSTMs produce readable text; later byte-level encoder-only models (CANINE, ByT5) pushed the idea with attention. SpaceByte (2024) measured the price honestly: at a fixed compute budget, byte-level Transformers need roughly **10×** more training FLOPs to match a subword model, and the sequence is about **4×** longer.

## 3. Subword: the compromise

Frequent words stay whole; rare words are split into pieces. `V` is chosen up front (30k–200k), `T` stays close to word level, and every word can be built from smaller pieces, so coverage is complete. Three algorithms got here from different directions:

- **BPE** (1994 compression, 2016 text) — merge the most frequent pair, repeatedly.
- **WordPiece** (2012) — merge the pair that best improves the data likelihood.
- **Unigram** (2018) — start big, fit a probabilistic model, prune pieces that hurt least.

## 4. BPE (byte-pair encoding)

BPE is a data-compression algorithm from Gage (1994): repeatedly replace the most frequent pair of adjacent symbols with a new symbol, and store the merge list. Decompression replays the list backwards. Sennrich, Haddow and Birch (2016) applied it to text: a word is a tuple of characters, and the merges it learns become the subword vocabulary of a neural MT system.

### Training procedure

1. Start from a corpus split into words with counts: `{"hug": 10, "pug": 5, "pun": 12, "bun": 4, "hugs": 5}`.
2. Represent each word as a tuple of symbols with an end-of-word marker: `("h","u","g","</w>")`.
3. Count every adjacent pair, weighting each occurrence by the word's frequency.
4. Merge the most frequent pair into one symbol, everywhere.
5. Record the merge and repeat for a fixed number of merges. Stop early when no pair repeats.

The merge list *is* the model. Vocabulary size = base symbols + number of merges.

### Worked example

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Pair counts on the corpus hug ten, pug five, pun twelve, bun four, hugs five. The pair u g occurs 20 times, p u 17, u n 16, n end-of-word 16, h u 15, g end-of-word 15. The most frequent pair u g is merged into ug.">
<text class="h" x="20" y="22">Count adjacent pairs, weighted by word count</text>
<text class="s m" x="20" y="44">corpus: hug×10  pug×5  pun×12  bun×4  hugs×5</text>
<text class="s mono" x="16" y="79">u + g</text>
<rect class="bxa" x="120" y="64" width="240" height="20" rx="3"/>
<text class="s mono" x="368" y="79">20</text>
<text class="s ac" x="400" y="79">merge</text>
<text class="s mono" x="16" y="109">p + u</text>
<rect class="bx" x="120" y="94" width="204" height="20" rx="3"/>
<text class="s mono" x="332" y="109">17</text>
<text class="s mono" x="16" y="139">u + n</text>
<rect class="bx" x="120" y="124" width="192" height="20" rx="3"/>
<text class="s mono" x="320" y="139">16</text>
<text class="s mono" x="16" y="169">n + &lt;/w&gt;</text>
<rect class="bx" x="120" y="154" width="192" height="20" rx="3"/>
<text class="s mono" x="320" y="169">16</text>
<text class="s mono" x="16" y="199">h + u</text>
<rect class="bx" x="120" y="184" width="180" height="20" rx="3"/>
<text class="s mono" x="308" y="199">15</text>
<text class="s mono" x="16" y="229">g + &lt;/w&gt;</text>
<rect class="bx" x="120" y="214" width="180" height="20" rx="3"/>
<text class="s mono" x="308" y="229">15</text>
<text class="s m" x="16" y="262">After u+g → ug the counts change: p+u drops</text>
<text class="s m" x="16" y="280">from 17 to 12, because pug no longer holds u+g.</text>
</svg>
<figcaption>One step of training. Merge the top pair, rewrite every word, recount.</figcaption>
</figure>

Running the loop on that corpus gives this merge sequence (verified by running it):

| step | merge | count | note |
|---|---|---|---|
| 1 | `u g → ug` | 20 | clear winner |
| 2 | `n </w> → n</w>` | 16 | tie with `u n`, broken by pair order |
| 3 | `u n</w> → un</w>` | 16 | |
| 4 | `h ug → hug` | 15 | |
| 5 | `p un</w> → pun</w>` | 12 | |
| 6 | `hug </w> → hug</w>` | 10 | |

After six merges the words are `hug</w>` (10), `p ug </w>` (5), `pun</w>` (12), `b un</w>` (4), `hug s </w>` (5). Ties are real and the tie-break rule (smallest pair, or first seen) must be fixed or training is not reproducible.

### Encoding new text

Start from characters, then apply the merges **in the order they were learned** (equivalently: repeatedly merge the pair whose merged token has the lowest rank). Naive encoding is `O(n · merges)` per word; production tokenizers use a trie, a priority queue, or a cache of already-tokenized words. HF `tokenizers` is a Rust implementation of exactly this.

### Training mechanics that matter in practice

- **Pre-tokenization decides what can never merge.** GPT-2's regex splits contractions (`'s`, `'t`, `'re`…), letter runs, digit runs, punctuation runs and whitespace. `" dog"` and `"dog"` are different chunks, so the leading space is part of the token.
- **Counts are over word types, not positions.** Counting each word once and multiplying by its frequency gives the same result and is far faster.
- **The vocabulary is base + merges.** GPT-2: 256 bytes + 50,000 merges + 1 `<|endoftext|>` = 50,257. There is no separate "vocabulary" object to design.
- **Merges never cross a word boundary**, because pre-tokenization already cut there.

## 5. WordPiece

WordPiece comes from Google voice search for Japanese and Korean (Schuster & Nakajima, 2012). It keeps BPE's merge skeleton but changes the criterion: instead of the most frequent pair, merge the pair that **maximizes the likelihood of the training data** under a unigram language model. The score used in BERT's implementation is a pointwise-mutual-information-like ratio:

```
score(a, b) = count(ab) / (count(a) · count(b))
```

A pair scores high when the two pieces co-occur more than chance would predict, which favours `"ed"` inside `"walked"` over `"ed"` anywhere.

Two practical differences from BPE:

- **Continuation marker.** Pieces that do not start a word get `##`: `"embedding"` → `embed ##ding`. The marker is what makes `"playing"` → `play ##ing` decodable.
- **Encoding is longest-match-first.** BERT's tokenizer greedily takes the longest piece at the current position that exists in the vocabulary, then moves on. If nothing matches, the whole word becomes `[UNK]` (BERT has no byte fallback).

BERT-base-uncased has a vocabulary of **30,522** pieces.

## 6. Unigram

Kudo (2018) flipped the direction: start with a large candidate vocabulary (all substrings up to a length, or a seed set), fit a **unigram language model** over pieces, then prune.

1. Seed a big vocabulary `V` with probabilities.
2. **E-step:** for every word, run the forward–backward over all segmentations and count how often each piece is expected to be used.
3. **M-step:** `p(piece) = expected count / total`.
4. **Prune:** compute each piece's loss (how much total likelihood drops if it is removed), keep the top ~75 % (`shrinking_factor` in SentencePiece), and repeat until the vocabulary reaches its target size.

Encoding picks the segmentation with the highest product of piece probabilities by dynamic programming (Viterbi over the lattice).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Three possible segmentations of unbelievable. Un plus believ plus able is the best path, so Viterbi picks it. Un plus believe plus able and the single piece unbelievable score lower.">
<text class="h" x="20" y="22">Score every segmentation, keep the best</text>
<text class="s m" x="20" y="46">unbelievable</text>
<rect class="bxo" x="20" y="60" width="54" height="28" rx="4"/>
<text class="mono" x="47" y="80" text-anchor="middle">un</text>
<rect class="bxo" x="82" y="60" width="84" height="28" rx="4"/>
<text class="mono" x="124" y="80" text-anchor="middle">believ</text>
<rect class="bxo" x="174" y="60" width="64" height="28" rx="4"/>
<text class="mono" x="206" y="80" text-anchor="middle">able</text>
<text class="s ok" x="252" y="80">best path</text>
<rect class="bx" x="20" y="110" width="54" height="28" rx="4"/>
<text class="mono" x="47" y="130" text-anchor="middle">un</text>
<rect class="bx" x="82" y="110" width="84" height="28" rx="4"/>
<text class="mono" x="124" y="130" text-anchor="middle">believe</text>
<rect class="bx" x="174" y="110" width="64" height="28" rx="4"/>
<text class="mono" x="206" y="130" text-anchor="middle">able</text>
<text class="s m" x="252" y="130">lower score</text>
<rect class="bx" x="20" y="160" width="120" height="28" rx="4"/>
<text class="mono" x="80" y="180" text-anchor="middle">unbelievable</text>
<text class="s m" x="152" y="180">lower score</text>
<text class="s m" x="20" y="212">each piece has a probability; a path scores the product</text>
</svg>
<figcaption>Multiple segmentations are possible. Unigram keeps the most probable one by default and can sample the others during training.</figcaption>
</figure>

Because the model is probabilistic, you can **sample** a segmentation instead of taking the best one. Kudo calls this **subword regularization**: different segmentations of the same word during training act as data augmentation. BPE and WordPiece are deterministic; Unigram is not.

## 7. SentencePiece

SentencePiece (Kudo & Richardson, 2018) is the library that made subword tokenization language-independent. The key move: treat the input as a **raw character stream**, not a pre-segmented list of words. Whitespace is just a character, escaped as `▁` (U+2581, LOWER ONE EIGHTH BLOCK).

- No language-specific pre-tokenization, so Chinese, Japanese, Thai and English go through the same code path.
- Decoding is lossless: join the pieces and replace `▁` with a space.
- It implements both **BPE** and **Unigram**, plus normalization rules.
- Used by T5 (32,128), ALBERT, XLNet, mBART, and Llama 1/2 (32,000, BPE).

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="WordPiece marks continuation pieces with two hashes: playing becomes play plus ##ing, and only the first piece has no marker. SentencePiece marks a leading space with the meta symbol: hello world becomes the two pieces for space-hello and space-world.">
<text class="h" x="20" y="22">WordPiece: ## = continuation</text>
<text x="20" y="52">playing →</text>
<rect class="bx" x="110" y="34" width="80" height="28" rx="4"/>
<text class="mono" x="150" y="54" text-anchor="middle">play</text>
<rect class="bx" x="200" y="34" width="80" height="28" rx="4"/>
<text class="mono" x="240" y="54" text-anchor="middle">##ing</text>
<text class="s m" x="292" y="54">no ## on the first piece</text>
<text class="h" x="20" y="110">SentencePiece: ▁ = space</text>
<text x="20" y="140">hello world →</text>
<rect class="bx" x="150" y="122" width="90" height="28" rx="4"/>
<text class="mono" x="195" y="142" text-anchor="middle">▁hello</text>
<rect class="bx" x="250" y="122" width="90" height="28" rx="4"/>
<text class="mono" x="295" y="142" text-anchor="middle">▁world</text>
<text class="s m" x="348" y="142">space = symbol</text>
<text class="s m" x="20" y="186">both are reversible: join the pieces, then undo the markers</text>
</svg>
<figcaption>Two ways to remember where words begin: a prefix on continuations, or a symbol for the space.</figcaption>
</figure>

## 8. Byte-level BPE

GPT-2 (Radford et al., 2019, §2.2) pointed at the flaw in everything above: a BPE over Unicode code points needs a base vocabulary of **over 130,000 symbols** before a single merge, larger than the 32k–64k vocabularies then in use. The fix is to run BPE on the **UTF-8 bytes** of the text instead.

- There are exactly **256 possible bytes**, so the base vocabulary is 256 and **no input can ever be unknown**. There is no `<unk>` token and no unknown branch in the code.
- Any string is a byte sequence; frequent multi-byte characters (é, 中) get merged back together by early merges.
- GPT-2: 256 bytes + 50,000 merges + 1 `<|endoftext|>` = **50,257**.
- Pre-tokenization with a regex still happens first, and GPT-2 applies a reversible byte→unicode mapping only for display.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The word café at word level becomes an unknown token if it was never seen in training. At byte level it is the UTF-8 bytes 63 61 66 c3 a9, five ids, all inside the 256 byte vocabulary, so an unknown token is impossible.">
<defs><marker id="r226p2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The same unseen word, two tokenizers</text>
<rect class="bx" x="180" y="38" width="120" height="32" rx="5"/>
<text class="mono" x="240" y="60" text-anchor="middle">café</text>
<path class="ln" d="M240,70 V90 H120 V108" marker-end="url(#r226p2)"/>
<path class="ln" d="M240,70 V90 H370 V108" marker-end="url(#r226p2)"/>
<text class="s m" x="120" y="126" text-anchor="middle">word level</text>
<text class="s m" x="370" y="126" text-anchor="middle">byte level</text>
<rect class="bxw" x="60" y="140" width="120" height="30" rx="4"/>
<text class="mono" x="120" y="160" text-anchor="middle">café</text>
<rect class="bxw" x="60" y="186" width="120" height="30" rx="4"/>
<text class="mono wa" x="120" y="206" text-anchor="middle">&lt;unk&gt;</text>
<text class="s m" x="60" y="238">not in the vocabulary → lost</text>
<rect class="bx" x="300" y="140" width="34" height="30" rx="3"/>
<text class="s mono" x="317" y="160" text-anchor="middle">63</text>
<rect class="bx" x="338" y="140" width="34" height="30" rx="3"/>
<text class="s mono" x="355" y="160" text-anchor="middle">61</text>
<rect class="bx" x="376" y="140" width="34" height="30" rx="3"/>
<text class="s mono" x="393" y="160" text-anchor="middle">66</text>
<rect class="bx" x="414" y="140" width="34" height="30" rx="3"/>
<text class="s mono" x="431" y="160" text-anchor="middle">c3</text>
<rect class="bx" x="300" y="176" width="34" height="30" rx="3"/>
<text class="s mono" x="317" y="196" text-anchor="middle">a9</text>
<text class="s m" x="300" y="238">5 ids, all under 256</text>
<text class="s m" x="20" y="280">é is two UTF-8 bytes: c3 a9. ASCII is one byte each.</text>
</svg>
<figcaption>Byte-level BPE cannot produce an unknown token, because the 256 byte symbols cover every possible string.</figcaption>
</figure>

### tiktoken

OpenAI's `tiktoken` is the fast (Rust) implementation used by GPT-3.5/4-era models. Instead of a merge list plus a vocabulary, it keeps one map `bytes → rank`, where the rank is the token id. Encoding repeatedly merges the pair whose merged token has the smallest rank.

Verified by running `tiktoken` locally:

| encoding | mergeable tokens | specials | `n_vocab` |
|---|---|---|---|
| `gpt2` | 50,256 | 1 (endoftext at 50,256) | 50,257 |
| `cl100k_base` | 100,256 | 5 (100,257–100,260, 100,276) | 100,277 |
| `o200k_base` | 199,998 | 2 (199,999, 200,018) | 200,019 |

The gaps between the special-token ids are reserved space, not a bug.

### Llama 3

Llama 2 used SentencePiece BPE with 32,000 tokens. Llama 3 (2024) moved to a tiktoken-style byte-level BPE with **128,256** ids: 128,000 learned merges plus 256 reserved slots for special tokens (`<|begin_of_text|>` at 128,000, `<|eot_id|>` at 128,009…). The learned part is 100K tokens taken from tiktoken plus 28K added for non-English languages. On English text the compression went from **3.17 to 3.94 characters per token** versus Llama 2, so the same context covers ~24 % more text.

## Comparison

| family | merge / selection rule | encoding | UNK possible? | examples |
|---|---|---|---|---|
| word | none | dictionary lookup | yes, for any new word | pre-2016 NMT |
| character | none | split into chars | no | char-rnn, CANINE |
| BPE | most frequent pair | replay merges by rank | only if base alphabet misses a char | GPT-2, Llama 3, RoBERTa |
| WordPiece | pair with best likelihood gain | greedy longest match | yes (`[UNK]`) | BERT |
| Unigram | EM then prune by loss | Viterbi (or sample) | yes, unless byte fallback | T5, ALBERT, XLNet |
| byte-level BPE | most frequent byte pair | replay merges | **never** | GPT-2, tiktoken, Llama 3 |

## Vocabulary sizes

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Vocabulary sizes: BERT-base 30,522; Llama 2 32,000; T5 32,128; GPT-2 50,257; cl100k_base 100,277; Llama 3 128,256; o200k_base 200,019.">
<text class="h" x="20" y="22">Vocabulary size by tokenizer</text>
<text class="s m" x="20" y="42">counts include special tokens</text>
<text class="s mono" x="12" y="73">BERT-base</text>
<rect class="bx" x="130" y="60" width="43" height="16" rx="2"/>
<text class="s mono" x="181" y="73">30,522</text>
<text class="s mono" x="12" y="103">Llama 2</text>
<rect class="bx" x="130" y="90" width="45" height="16" rx="2"/>
<text class="s mono" x="183" y="103">32,000</text>
<text class="s mono" x="12" y="133">T5</text>
<rect class="bx" x="130" y="120" width="45" height="16" rx="2"/>
<text class="s mono" x="183" y="133">32,128</text>
<text class="s mono" x="12" y="163">GPT-2</text>
<rect class="bx" x="130" y="150" width="70" height="16" rx="2"/>
<text class="s mono" x="208" y="163">50,257</text>
<text class="s mono" x="12" y="193">cl100k</text>
<rect class="bxa" x="130" y="180" width="140" height="16" rx="2"/>
<text class="s mono" x="278" y="193">100,277</text>
<text class="s mono" x="12" y="223">Llama 3</text>
<rect class="bxa" x="130" y="210" width="180" height="16" rx="2"/>
<text class="s mono" x="318" y="223">128,256</text>
<text class="s mono" x="12" y="253">o200k</text>
<rect class="bxa" x="130" y="240" width="280" height="16" rx="2"/>
<text class="s mono" x="418" y="253">200,019</text>
</svg>
<figcaption>The last five years moved from ~30k tokens to ~200k: more text per token, a bigger embedding table.</figcaption>
</figure>

## Gotchas

- **Token count is not word count.** English runs ~4 characters per token; code, numbers and rare scripts run worse.
- **Tokenization is not language-fair.** Petrov et al. (2023) measured tokenization lengths for some languages more than **15×** longer than English for the same content. Same model, same text, different cost and quality.
- **Never compare perplexity across tokenizers.** The same string has different lengths under different tokenizers; compare bits-per-byte instead.
- **Whitespace carries information.** `" dog"` vs `"dog"`, `▁` vs nothing, `Ġ` in GPT-2's display mapping.
- **The tokenizer is frozen.** Changing it after training invalidates the embedding table and the model's learned statistics.
- **Vocabulary size is a hyperparameter.** Bigger `V` means shorter sequences but a bigger embedding and output softmax (`V × d` parameters each).

## Recall

1. Why can byte-level BPE never emit an unknown token?
2. What does BPE do at each training step, and what does it keep?
3. WordPiece and BPE both merge pairs. What is the difference?
4. What does `▁` mean in SentencePiece, and why does it make the library language-independent?

<details><summary>Answers</summary>

1. The base alphabet is all 256 possible byte values, and every string is a sequence of bytes, so every input can be represented without a fallback symbol.
2. Count adjacent pairs weighted by word frequency, merge the most frequent pair everywhere, and record the merge. The ordered merge list is the model; vocabulary size is base symbols plus merges.
3. BPE merges the most frequent pair. WordPiece merges the pair that maximizes the likelihood of the training data (in practice a PMI-like score `count(ab)/(count(a)·count(b))`), and marks continuation pieces with `##`.
4. `▁` (U+2581) stands for a space, so the input is treated as a raw character stream with no word pre-segmentation; the same code path works for languages without spaces, and decoding is lossless.

</details>

## Sources

- Philip Gage, *A New Algorithm for Data Compression*, C Users Journal, 1994. https://www.derczynski.com/papers/archive/BPE_Gage.pdf
- Sennrich, Haddow, Birch, *Neural Machine Translation of Rare Words with Subword Units*, ACL 2016. https://aclanthology.org/P16-1162.pdf
- Schuster, Nakajima, *Japanese and Korean Voice Search*, ICASSP 2012 (WordPiece).
- Kudo, *Subword Regularization*, ACL 2018. https://aclanthology.org/P18-1007
- Kudo, Richardson, *SentencePiece: A simple and language independent subword tokenizer and detokenizer*, EMNLP 2018 demo. https://aclanthology.org/D18-2012.pdf
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019, §2.2.
- Devlin et al., *BERT*, NAACL 2019 (WordPiece, 30,522 vocabulary).
- Llama 3 herd of models, 2024, §3.2 (tokenizer).
- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages*, NeurIPS 2023. https://aleksandarpetrov.github.io/tokenization-fairness
- Slagle et al., *SpaceByte*, NeurIPS 2024. https://proceedings.neurips.cc/paper_files/paper/2024/file/e1f418450107c4a0ddc16d008d131573-Paper-Conference.pdf
- Hugging Face, *Summary of the tokenizers*. https://huggingface.co/docs/transformers/en/tokenizer_summary
- Jurafsky & Martin, *Speech and Language Processing*, ch. 2 (BPE pre-tokenization regex). https://web.stanford.edu/~jurafsky/slp3/2.pdf
- `tiktoken` 0.14.0, run locally: `cl100k_base`, `o200k_base`, `gpt2` vocabulary counts.
