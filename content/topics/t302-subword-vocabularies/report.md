# 302 — Subword Vocabularies

**Part:** 08 NLP & Applications
**Section:** Representation Lineage: How Text Becomes Numbers
**Status:** done
**Method:** primary papers → short notes → diagrams

## What we are looking at

A tokenizer is a function from a string to a sequence of integer ids. Its **vocabulary** is the fixed set of pieces it is allowed to output. Word-level vocabularies break on anything unseen, character-level ones make sequences long, and subword vocabularies sit in between: frequent strings stay whole, rare ones fall back to smaller pieces, and over bytes nothing is ever unknown. This note covers the vocabulary problem, BPE, byte-level BPE, WordPiece, Unigram and SentencePiece, then what vocabulary size does to the embedding matrix, and where position information enters.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Three vocabularies compared. Word-level: vocabulary 50 thousand to 1 million, one id per word, UNK for new words, shortest sequences. Subword: vocabulary 8 thousand to 128 thousand, 1 to 4 pieces per word, no UNK, medium sequences. Byte-level: vocabulary 256, 1 to 4 bytes per character, never UNK, longest sequences.">
<text class="h" x="20" y="22">Three granularities of a vocabulary</text>
<text class="h" x="90" y="46" text-anchor="middle">Word-level</text>
<text class="h ac" x="240" y="46" text-anchor="middle">Subword</text>
<text class="h" x="390" y="46" text-anchor="middle">Byte-level</text>
<rect class="bx" x="20" y="56" width="140" height="36" rx="4"/>
<text class="s" x="90" y="78" text-anchor="middle">V: 50k–1M+</text>
<rect class="bx" x="20" y="98" width="140" height="36" rx="4"/>
<text class="s" x="90" y="120" text-anchor="middle">1 id per word</text>
<rect class="bx" x="20" y="140" width="140" height="36" rx="4"/>
<text class="s" x="90" y="162" text-anchor="middle">UNK for new</text>
<rect class="bx" x="20" y="182" width="140" height="36" rx="4"/>
<text class="s" x="90" y="204" text-anchor="middle">shortest seq</text>
<rect class="bxa" x="170" y="56" width="140" height="36" rx="4"/>
<text class="s" x="240" y="78" text-anchor="middle">V: 16k–256k</text>
<rect class="bxa" x="170" y="98" width="140" height="36" rx="4"/>
<text class="s" x="240" y="120" text-anchor="middle">1–4 pieces/word</text>
<rect class="bxa" x="170" y="140" width="140" height="36" rx="4"/>
<text class="s" x="240" y="162" text-anchor="middle">UNK rare</text>
<rect class="bxa" x="170" y="182" width="140" height="36" rx="4"/>
<text class="s" x="240" y="204" text-anchor="middle">medium seq</text>
<rect class="bx" x="320" y="56" width="140" height="36" rx="4"/>
<text class="s" x="390" y="78" text-anchor="middle">V = 256</text>
<rect class="bx" x="320" y="98" width="140" height="36" rx="4"/>
<text class="s" x="390" y="120" text-anchor="middle">1–4 bytes/char</text>
<rect class="bx" x="320" y="140" width="140" height="36" rx="4"/>
<text class="s" x="390" y="162" text-anchor="middle">never UNK</text>
<rect class="bx" x="320" y="182" width="140" height="36" rx="4"/>
<text class="s" x="390" y="204" text-anchor="middle">longest seq</text>
<text class="s m" x="20" y="244">Subword buys short sequences with few unknown tokens.</text>
</svg>
<figcaption>Three places to put the vocabulary boundary: whole words, learned pieces, or raw bytes.</figcaption>
</figure>

## 1. The vocabulary problem

Before any neural network, text must become ids. The choice of the unit sets three coupled quantities:

- **Vocabulary size V** — how many rows the embedding matrix has.
- **Sequence length T** — how many ids one document becomes.
- **Coverage** — what happens to a string the vocabulary never saw.

Word-level vocabularies maximize information per token and minimize T, but English alone has hundreds of thousands of surface forms; names, typos, inflections, code and every other language blow V up, and anything unseen becomes `<unk>` — a single vector standing in for every unknown word. Character-level vocabularies are tiny and fully covering, but T grows by roughly 4–5× and each token carries very little meaning, so attention has to work much harder to connect them.

Subword tokenization is the compromise: learn a vocabulary of frequent character sequences from data, keep common words whole, and split rare words into recognizable pieces (`un`, `believ`, `able`). The word is still reconstructible, the vocabulary stays bounded, and T stays close to word-level for common text. Byte-level methods go one step further: start from 256 byte values, so every possible string is representable and `<unk>` disappears entirely.

The rest of this note is the lineage of that idea.

## 2. BPE (byte-pair encoding)

**Paper:** Sennrich, Haddow and Birch, *Neural Machine Translation of Rare Words with Subword Units*, ACL 2016 ([arXiv:1508.07909](https://arxiv.org/abs/1508.07909)).

BPE is a greedy compression algorithm, adapted from the 1994 data-compression method of Gage. For tokenization:

1. Split the corpus into words (usually on whitespace) and append an end-of-word marker, e.g. `low</w>`.
2. Start each word as a sequence of characters.
3. Count every adjacent pair across the corpus, weighted by word frequency.
4. Merge the most frequent pair into a new symbol, everywhere.
5. Repeat step 4 until the vocabulary reaches the target size.

The learned model is just two lists: the **vocabulary** of pieces and the ordered **merges**. Encoding a new word applies those merges in the same order they were learned, so it is deterministic and fast.

The paper's key claim: the number of merge operations is the only hyperparameter to choose, and it controls the vocabulary size directly (base alphabet + merges). It reported BLEU gains of roughly 1.1–1.3 over word-level baselines on WMT translation, plus better handling of rare and compound words. BPE also became the default for GPT-2, RoBERTa, and the Llama family.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="A corpus of low 5, lower 2, newest 6, widest 3. Pair counts: e plus s is 9, s plus t is 9, l plus o is 7, o plus w is 7. Merge chains: e and s merge 9 times into es, then es and t merge 9 times into est; l and o merge 7 times into lo, then lo and w merge 7 times into low. Ten base characters plus four merges gives a vocabulary of 14.">
<defs><marker id="p302ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">BPE: merge the most frequent pair</text>
<text class="s mono" x="20" y="50">low ×5</text>
<text class="s mono" x="110" y="50">lower ×2</text>
<text class="s mono" x="230" y="50">newest ×6</text>
<text class="s mono" x="350" y="50">widest ×3</text>
<text class="s m" x="20" y="76">count every adjacent pair, weighted by word frequency</text>
<rect class="bx" x="20" y="90" width="100" height="28" rx="4"/>
<text class="s mono" x="70" y="109" text-anchor="middle">e+s = 9</text>
<rect class="bxa" x="128" y="90" width="100" height="28" rx="4"/>
<text class="s mono" x="178" y="109" text-anchor="middle">s+t = 9</text>
<rect class="bx" x="236" y="90" width="100" height="28" rx="4"/>
<text class="s mono" x="286" y="109" text-anchor="middle">l+o = 7</text>
<rect class="bx" x="344" y="90" width="100" height="28" rx="4"/>
<text class="s mono" x="394" y="109" text-anchor="middle">o+w = 7</text>
<text class="s m" x="20" y="148">top pair wins, then recount:</text>
<rect class="bx" x="20" y="160" width="40" height="32" rx="4"/>
<text class="mono" x="40" y="181" text-anchor="middle">e</text>
<text class="s m" x="68" y="181" text-anchor="middle">+</text>
<rect class="bx" x="80" y="160" width="40" height="32" rx="4"/>
<text class="mono" x="100" y="181" text-anchor="middle">s</text>
<path class="la" d="M120,176 H146" marker-end="url(#p302ba)"/>
<text class="s ac" x="133" y="168" text-anchor="middle">×9</text>
<rect class="bxo" x="148" y="160" width="52" height="32" rx="4"/>
<text class="mono" x="174" y="181" text-anchor="middle">es</text>
<path class="la" d="M200,176 H226" marker-end="url(#p302ba)"/>
<text class="s ac" x="213" y="168" text-anchor="middle">×9</text>
<rect class="bxo" x="228" y="160" width="64" height="32" rx="4"/>
<text class="mono" x="260" y="181" text-anchor="middle">est</text>
<rect class="bx" x="20" y="220" width="40" height="32" rx="4"/>
<text class="mono" x="40" y="241" text-anchor="middle">l</text>
<text class="s m" x="68" y="241" text-anchor="middle">+</text>
<rect class="bx" x="80" y="220" width="40" height="32" rx="4"/>
<text class="mono" x="100" y="241" text-anchor="middle">o</text>
<path class="la" d="M120,236 H146" marker-end="url(#p302ba)"/>
<text class="s ac" x="133" y="228" text-anchor="middle">×7</text>
<rect class="bxo" x="148" y="220" width="52" height="32" rx="4"/>
<text class="mono" x="174" y="241" text-anchor="middle">lo</text>
<path class="la" d="M200,236 H226" marker-end="url(#p302ba)"/>
<text class="s ac" x="213" y="228" text-anchor="middle">×7</text>
<rect class="bxo" x="228" y="220" width="64" height="32" rx="4"/>
<text class="mono" x="260" y="241" text-anchor="middle">low</text>
<text class="s m" x="20" y="284">10 base characters + 4 merges → vocabulary of 14.</text>
</svg>
<figcaption>Each round merges the most frequent adjacent pair; the ordered merge list is the whole model.</figcaption>
</figure>

## 3. Byte-level BPE

**Paper:** Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019.

Plain BPE still starts from Unicode characters, so a character outside the training alphabet is unknown. Byte-level BPE starts from the **256 possible byte values** instead: text is encoded as UTF-8, and merges operate on bytes. Every string is therefore representable, `<unk>` is unnecessary, and the same vocabulary handles English, emoji, code and every script.

GPT-2's numbers: 256 base byte tokens + 50,000 merges + 1 end-of-text token = **50,257**. Before merges, GPT-2 also applies a regex pre-tokenizer that splits on contractions, letter runs, digit runs and punctuation, so merges never cross a word boundary. The GPT-2 paper reported this byte-level scheme as robust across languages and code without lossy normalization.

The cost is uneven: ASCII characters cost one byte, but `é` is two, `क` is three and `😀` is four. Non-Latin text therefore spends more tokens per character, and a fixed context window holds less of it. This is the root of the tokenizer fairness problem measured by Petrov et al. (2023, [arXiv:2305.15425](https://arxiv.org/abs/2305.15425)): the same content can tokenize up to 15× longer in some languages than in English.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Text goes through UTF-8 encoding, then BPE merges, then becomes token ids. One character uses 1 to 4 bytes: a is 1, e-acute is 2, the Devanagari ka is 3, the grinning emoji is 4. The base vocabulary is 256 bytes plus merges, so no string is ever unknown.">
<defs><marker id="p302ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Byte-level BPE: the alphabet is 256 bytes</text>
<rect class="bx" x="20" y="44" width="90" height="32" rx="4"/>
<text class="mono" x="65" y="65" text-anchor="middle">text</text>
<path class="ln" d="M110,60 H140" marker-end="url(#p302ca)"/>
<rect class="bxa" x="142" y="44" width="90" height="32" rx="4"/>
<text class="mono" x="187" y="65" text-anchor="middle">UTF-8</text>
<path class="ln" d="M232,60 H262" marker-end="url(#p302ca)"/>
<rect class="bxa" x="264" y="44" width="100" height="32" rx="4"/>
<text class="mono" x="314" y="65" text-anchor="middle">BPE merges</text>
<path class="ln" d="M364,60 H394" marker-end="url(#p302ca)"/>
<rect class="bxo" x="396" y="44" width="64" height="32" rx="4"/>
<text class="mono" x="428" y="65" text-anchor="middle">ids</text>
<text class="s m" x="20" y="106">one character becomes 1 to 4 bytes:</text>
<rect class="bx" x="20" y="118" width="100" height="30" rx="4"/>
<text class="s mono" x="70" y="138" text-anchor="middle">a → 1</text>
<rect class="bx" x="128" y="118" width="100" height="30" rx="4"/>
<text class="s mono" x="178" y="138" text-anchor="middle">é → 2</text>
<rect class="bx" x="236" y="118" width="100" height="30" rx="4"/>
<text class="s mono" x="286" y="138" text-anchor="middle">क → 3</text>
<rect class="bx" x="344" y="118" width="100" height="30" rx="4"/>
<text class="s mono" x="394" y="138" text-anchor="middle">😀 → 4</text>
<rect class="bxo" x="20" y="176" width="440" height="40" rx="5"/>
<text class="s" x="240" y="201" text-anchor="middle">V = 256 base bytes + merges → every string is representable</text>
<text class="s mono" x="20" y="246">GPT-2: 50,257 = 256 + 50,000 merges + 1 end-of-text</text>
<text class="s wa" x="20" y="274">Cost: non-Latin text spends more tokens per character.</text>
</svg>
<figcaption>Starting from bytes makes the vocabulary complete; the price is uneven tokens per character across scripts.</figcaption>
</figure>

## 4. WordPiece

**Papers:** Schuster and Nakajima, *Japanese and Korean Voice Search*, ICASSP 2012; Devlin et al., *BERT*, 2019 ([arXiv:1810.04805](https://arxiv.org/abs/1810.04805)). Hugging Face documents the algorithm in its [tokenizer summary](https://huggingface.co/docs/transformers/en/tokenizer_summary).

WordPiece looks like BPE but changes the merge criterion. It also starts from characters and repeatedly merges a pair, but it picks the pair that **most increases the likelihood of the training corpus**, not the most frequent one. In practice the score is

```text
score(a, b) = count(ab) / (count(a) * count(b))
```

so a pair that co-occurs more than chance wins, which favors meaningful units over merely common ones.

Encoding is different too: WordPiece uses **greedy longest-match-first**. At each position it takes the longest piece in the vocabulary that matches; if none matches, the rest of the word becomes `[UNK]`. BERT marks a continuation piece with `##`: `token`, `##ization`, `##s`.

BERT-base numbers: **30,522** pieces, d = 768, max positions 512. The special tokens `[CLS]`, `[SEP]`, `[MASK]`, `[PAD]`, `[UNK]` are ordinary vocabulary entries, and `[CLS]`'s final vector is the sentence-level output used for classification. `bert-base-uncased` lowercases and strips accents; `bert-base-cased` keeps them. DistilBERT, MobileBERT and many retrieval models reuse this vocabulary.

## 5. Unigram and SentencePiece

**Unigram paper:** Kudo, *Subword Regularization*, ACL 2018 ([arXiv:1804.10959](https://arxiv.org/abs/1804.10959)).
**SentencePiece paper:** Kudo and Richardson, EMNLP 2018 ([arXiv:1808.06226](https://arxiv.org/abs/1808.06226)).

### Unigram language model

BPE and WordPiece build up from characters. Unigram starts big and prunes down. It assumes a text is generated by picking tokens independently from a unigram distribution, so the probability of a segmentation is the product of its token probabilities. Training:

1. Seed the vocabulary with all substrings up to some length (or a suffix-array extraction).
2. **E-step:** compute expected counts of each token over *all* segmentations, using forward-backward.
3. **M-step:** re-estimate each token's probability from those counts.
4. Compute the likelihood loss of removing each token; prune the bottom ~20%.
5. Repeat 2–4 until the vocabulary reaches the target (16k–32k is typical).

At inference it runs **Viterbi** to find the single most probable segmentation. It can also *sample* a segmentation with forward-filtering backward-sampling (FFBS); feeding different sampled segmentations of the same sentence during training is **subword regularization**, and the paper reports BLEU gains from it.

### SentencePiece

SentencePiece is not another algorithm: it is a language-independent tokenizer library that implements Unigram and BPE. Its differences are practical:

- It trains on **raw text**, with no language-specific pre-tokenization; whitespace is just a character.
- It escapes whitespace as `▁` (U+2581), so detokenization is lossless: `Hello world` becomes `▁Hello▁world`.
- Normalization (including NFKC) is optional and configurable, not baked in.
- The same model file encodes and decodes, which makes round-trips exact.

This is why models with very different designs still share the tooling: T5 uses SentencePiece Unigram with a 32,000-piece vocabulary, Llama 1/2 use SentencePiece BPE with 32,000, and ALBERT and XLNet use Unigram. Llama-3 moved to a tiktoken-style byte-level BPE with 128,256 pieces.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Unigram training loops: seed with all substrings, E-step computes expected counts, M-step re-estimates token probabilities, then prune the bottom 20 percent, back to the E-step. When the vocabulary reaches 16 thousand to 32 thousand, inference uses the Viterbi best path. Sampling segmentations gives subword regularization.">
<defs><marker id="p302da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Unigram: EM, prune, repeat</text>
<rect class="bx" x="30" y="50" width="180" height="40" rx="5"/>
<text class="mono" x="120" y="75" text-anchor="middle">seed: all substrings</text>
<path class="ln" d="M210,70 H264" marker-end="url(#p302da)"/>
<rect class="bxa" x="270" y="50" width="180" height="40" rx="5"/>
<text class="mono" x="360" y="75" text-anchor="middle">E-step: expected counts</text>
<path class="ln" d="M360,90 V124" marker-end="url(#p302da)"/>
<rect class="bxa" x="270" y="130" width="180" height="40" rx="5"/>
<text class="mono" x="360" y="155" text-anchor="middle">M-step: new p(token)</text>
<path class="ln" d="M270,150 H216" marker-end="url(#p302da)"/>
<rect class="bx" x="30" y="130" width="180" height="40" rx="5"/>
<text class="mono" x="120" y="155" text-anchor="middle">prune bottom ~20%</text>
<path class="ln" d="M120,130 V96" marker-end="url(#p302da)"/>
<path class="la" d="M360,170 V204" marker-end="url(#p302da)"/>
<rect class="bxo" x="180" y="206" width="280" height="40" rx="5"/>
<text class="mono" x="320" y="231" text-anchor="middle">|V| = 16k–32k → Viterbi path</text>
<text class="s m" x="20" y="272">Sampling segmentations (FFBS) = subword regularization.</text>
</svg>
<figcaption>Unigram over-generates, then deletes tokens whose removal costs the least likelihood, until the target size.</figcaption>
</figure>

## 6. Vocabulary size and embedding dimension

Every token id indexes one row of the embedding matrix:

```text
E ∈ R^(V × d)        parameters = V · d
```

V and d are chosen separately, but they meet here. Real configurations:

| model | tokenizer | V | d | V·d |
|---|---|---|---|---|
| BERT-base | WordPiece | 30,522 | 768 | 23.4M |
| GPT-2 small | byte-level BPE | 50,257 | 768 | 38.6M |
| TinyLlama-1.1B | SentencePiece BPE | 32,000 | 2,048 | 65.5M |
| Mistral-7B | SentencePiece BPE | 32,000 | 4,096 | 131M |
| Llama-3-8B | byte-level BPE | 128,256 | 4,096 | 525M |
| Qwen2.5-7B | byte-level BPE | 152,064 | 3,584 | 545M |
| Gemma-2B | SentencePiece | 256,000 | 2,048 | 524M |

The trade-off:

- **Bigger V** → fewer tokens per text. Shorter sequences mean cheaper attention, more text inside a fixed context, and more information per token. It also means a bigger embedding matrix and a more expensive output softmax (V logits per position), plus rarer tokens that see fewer gradient updates.
- **Smaller V** → longer sequences and more compute per document, but better sharing across rare strings and a smaller output layer.
- **d** is set by the architecture (width, heads, budget), not by V. There is no law tying them; a 32k vocabulary appears with d = 2,048 (TinyLlama) and d = 4,096 (Mistral).

Two details matter in practice. **Weight tying** reuses E as the output projection, saving V·d parameters (GPT-2 and BERT tie; Llama does not). And **tokenizer quality is a fairness issue**, not just an efficiency one: at equal bytes of content, languages with less training data get more tokens, so they pay more compute and fit less text in context (Petrov et al., 2023).

## 7. Positional embeddings

Self-attention is permutation-invariant: it computes the same set of outputs for `dog bites man` and `man bites dog` because it only sees a bag of token vectors. Position information must be injected somewhere. The main designs:

- **Learned absolute** (BERT, GPT-2): a table `P ∈ R^(T_max × d)` added to the token embeddings. Simple and effective, but `T_max` is fixed at training time (512 for BERT, 1024 for GPT-2) and nothing is shared across positions.
- **Sinusoidal fixed** (Vaswani et al., 2017): `sin(pos / 10000^(2i/d))` and `cos` at increasing frequencies, added like absolute positions. No parameters, but still a fixed pattern per position.
- **Relative / bucketed** (Shaw et al., 2018; T5): the attention score depends on the offset between positions, often bucketed into a few learned rows.
- **RoPE** (Su et al., 2021, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)): rotate the query and key vectors by an angle proportional to their position, in 2-D pairs. The dot product then depends only on the relative offset. Used by Llama, Qwen, Gemma and Mistral; long context is extended by scaling the rotation base (NTK, YaRN).
- **ALiBi** (Press et al., 2021, [arXiv:2108.12409](https://arxiv.org/abs/2108.12409)): add a linear penalty `−m · (i − j)` to the attention logits, with a fixed slope per head. No parameters, and it extrapolates to sequences longer than those seen in training.

Positional embeddings have the same shape as token embeddings, `T × d`, so they add to the token matrix before the first block (absolute) or modify q and k inside every block (RoPE). Either way, the input to the model is a sequence of vectors, and everything after it is the same.

↪ see: 06 Sequence Models & Transformers › positional encodings

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: absolute positions add a position vector to a token vector, giving one fixed vector per position. Right: relative methods make the attention score depend on the distance between positions: RoPE rotates queries and keys, ALiBi adds a linear penalty. Attention alone sees a bag of words, so dog bites man equals man bites dog.">
<defs><marker id="p302ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two ways to inject order</text>
<text class="h ac" x="20" y="50">Absolute</text>
<text class="h ac" x="260" y="50">Relative</text>
<rect class="bx" x="20" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="60" y="82" text-anchor="middle">token</text>
<text class="s m" x="112" y="82" text-anchor="middle">+</text>
<rect class="bx" x="124" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="164" y="82" text-anchor="middle">pos id</text>
<path class="ln" d="M112,92 V122" marker-end="url(#p302ea)"/>
<rect class="bxa" x="42" y="124" width="140" height="30" rx="4"/>
<text class="s mono" x="112" y="144" text-anchor="middle">x = tok + pos</text>
<text class="s m" x="20" y="176">a table of T_max rows;</text>
<text class="s m" x="20" y="192">one fixed vector per slot</text>
<rect class="bx" x="260" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="300" y="82" text-anchor="middle">q_i</text>
<rect class="bx" x="350" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="390" y="82" text-anchor="middle">k_j</text>
<path class="ln" d="M345,92 V122" marker-end="url(#p302ea)"/>
<rect class="bxa" x="280" y="124" width="140" height="30" rx="4"/>
<text class="s mono" x="350" y="144" text-anchor="middle">score(i − j)</text>
<text class="s m" x="260" y="176">RoPE: rotate q, k by θ·pos</text>
<text class="s m" x="260" y="192">ALiBi: add −m·(i − j)</text>
<path class="gr" d="M240,40 V204"/>
<text class="s" x="20" y="228">Attention alone sees a bag:</text>
<text class="s mono" x="20" y="246">dog bites man = man bites dog</text>
<text class="s m" x="20" y="272">Absolute is a lookup. Relative depends on distance, so it generalizes.</text>
</svg>
<figcaption>Absolute positions add a per-slot vector once; relative methods (RoPE, ALiBi) make attention depend on the offset.</figcaption>
</figure>

## Sources

- Sennrich, Haddow, Birch. *Neural Machine Translation of Rare Words with Subword Units*. ACL 2016. https://arxiv.org/abs/1508.07909
- Radford et al. *Language Models are Unsupervised Multitask Learners*. OpenAI, 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Schuster, Nakajima. *Japanese and Korean Voice Search*. ICASSP 2012.
- Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers*. NAACL 2019. https://arxiv.org/abs/1810.04805
- Kudo. *Subword Regularization*. ACL 2018. https://arxiv.org/abs/1804.10959
- Kudo, Richardson. *SentencePiece*. EMNLP 2018. https://arxiv.org/abs/1808.06226
- Hugging Face. *Tokenizer summary*. https://huggingface.co/docs/transformers/en/tokenizer_summary
- Petrov et al. *Language Model Tokenizers Introduce Unfairness Between Languages*. NeurIPS 2023. https://arxiv.org/abs/2305.15425
- Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021. https://arxiv.org/abs/2104.09864
- Press, Smith, Lewis. *Train Short, Test Long: Attention with Linear Biases*. ICLR 2022. https://arxiv.org/abs/2108.12409
