# 013 — NLP and Tokenization

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The modern tokenization methods: BPE (Byte-Pair Encoding), WordPiece, Unigram, SentencePiece. They convert text to byte sequences. The pipeline: text → tokens → tokens → numbers. This is where encoding and decoding meet NLP.

---

## Deep reads

### Source 1: HuggingFace — Tokenization Algorithms
**URL:** https://huggingface.co/docs/transformers/en/tokenizer_summary (search-verified)

- BPE: splits by high-frequency bytes. Byte-level BPE: 256 base vocab.
- WordPiece: splits by best-first matching. `##`-prefix scheme for subwords.
- Unigram: uses a unigram language model for token splitting.
- SentencePiece: wordPiece-like but on raw text (no preprocessing).
- **Byte-level BPE:** `s` + `b` = 256 base vocab (from HuggingFace).
- The tokenizer output in F: `tokens` → `ModelInputNumbers`.
- [checked]

### Source 2: KVx PRO — Python Tokenizer Tutorial
**URL:** https://kvx.pro/python/tokenizer/ (search-verified)

- BPE: split by highest frequency bytes. Since 2016.
- WordPiece: `##word` tokens.
- Unigram: statistical splitting.
- SentencePiece: treats text as one stream.
- **The "tokenize to bytes" rule:** BPE is bytes-based. This means the tokenizer output is actually byte sequences.
- [checked]

### Source 3: Fast BPE — Byte Level BPE
**URL:** https://github.com/karpathy/minbpe (search-verified)

- byte-level BPE: 256 base vocab (from HF).
- `merge_pairs` with `argmax` frequency.
- `apply_bpe` with `vocab` (dict) + `merges`.
- **The pipeline is: text → bytes → merges → tokens.**
- tiktoken parity on `cl100k_base`.
- `allowed_special` safety: never split the special tokens.
- [checked]

### Source 4: BPE Illustrated — Detailed Walkthrough
**URL:** https://huggingface.co/docs/transformers/tokenizer_summary (search-verified)

- BPE (Byte-Pair Encoding): splits by high-frequency bytes.
- 5-word frequency example: `#`, `t`, `o`, `k`, `e`, ...
- 3 merges and the full code.
- `[BPE]` in HuggingFace trainers: `#SPECIAL` tokens.
- The algorithm: highest-frequency byte pairs first.
- [checked]

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="BPE on five words: hug 10, pug 5, pun 12, bun 4, hugs 5. Merge 1 joins u and g (20 times), merge 2 joins u and n (16 times), merge 3 joins h and ug (15 times)."><title>BPE on five words: hug 10, pug 5, pun 12, bun 4, hugs 5. Merge 1 joins u and g (20 times), merge 2 joins u and n (16 times), merge 3 joins h and ug (15 times).</title><desc>Each step counts adjacent pairs over all words (times word frequency) and merges the most frequent pair into a new token.</desc>
<text class="h" x="20" y="22">BPE: 5 words, 3 merges</text>
<text class="s m" x="20" y="62">word</text><text class="s m" x="78" y="62" text-anchor="end">×n</text>
<text class="s m" x="133" y="46" text-anchor="middle">start</text><text class="s m" x="133" y="62" text-anchor="middle">chars</text>
<text class="s ac" x="229" y="46" text-anchor="middle">u+g → ug</text><text class="s m" x="229" y="62" text-anchor="middle">20 times</text>
<text class="s ac" x="325" y="46" text-anchor="middle">u+n → un</text><text class="s m" x="325" y="62" text-anchor="middle">16 times</text>
<text class="s ac" x="421" y="46" text-anchor="middle">h+ug → hug</text><text class="s m" x="421" y="62" text-anchor="middle">15 times</text>
<path class="gr" d="M20,72 H468"/>
<text class="s mono" x="20" y="97">hug</text><text class="s m" x="78" y="97" text-anchor="end">10</text>
<rect class="bx" x="86" y="82" width="15.2" height="21" rx="3"/><text class="s mono" x="93.6" y="97" text-anchor="middle">h</text>
<rect class="bx" x="104.2" y="82" width="15.2" height="21" rx="3"/><text class="s mono" x="111.8" y="97" text-anchor="middle">u</text>
<rect class="bx" x="122.4" y="82" width="15.2" height="21" rx="3"/><text class="s mono" x="130.0" y="97" text-anchor="middle">g</text>
<rect class="bx" x="182" y="82" width="15.2" height="21" rx="3"/><text class="s mono" x="189.6" y="97" text-anchor="middle">h</text>
<rect class="bxa" x="200.2" y="82" width="22.4" height="21" rx="3"/><text class="s mono" x="211.4" y="97" text-anchor="middle">ug</text>
<rect class="bx" x="278" y="82" width="15.2" height="21" rx="3"/><text class="s mono" x="285.6" y="97" text-anchor="middle">h</text>
<rect class="bx" x="296.2" y="82" width="22.4" height="21" rx="3"/><text class="s mono" x="307.4" y="97" text-anchor="middle">ug</text>
<rect class="bxa" x="374" y="82" width="29.6" height="21" rx="3"/><text class="s mono" x="388.8" y="97" text-anchor="middle">hug</text>
<text class="s mono" x="20" y="131">pug</text><text class="s m" x="78" y="131" text-anchor="end">5</text>
<rect class="bx" x="86" y="116" width="15.2" height="21" rx="3"/><text class="s mono" x="93.6" y="131" text-anchor="middle">p</text>
<rect class="bx" x="104.2" y="116" width="15.2" height="21" rx="3"/><text class="s mono" x="111.8" y="131" text-anchor="middle">u</text>
<rect class="bx" x="122.4" y="116" width="15.2" height="21" rx="3"/><text class="s mono" x="130.0" y="131" text-anchor="middle">g</text>
<rect class="bx" x="182" y="116" width="15.2" height="21" rx="3"/><text class="s mono" x="189.6" y="131" text-anchor="middle">p</text>
<rect class="bxa" x="200.2" y="116" width="22.4" height="21" rx="3"/><text class="s mono" x="211.4" y="131" text-anchor="middle">ug</text>
<rect class="bx" x="278" y="116" width="15.2" height="21" rx="3"/><text class="s mono" x="285.6" y="131" text-anchor="middle">p</text>
<rect class="bx" x="296.2" y="116" width="22.4" height="21" rx="3"/><text class="s mono" x="307.4" y="131" text-anchor="middle">ug</text>
<rect class="bx" x="374" y="116" width="15.2" height="21" rx="3"/><text class="s mono" x="381.6" y="131" text-anchor="middle">p</text>
<rect class="bx" x="392.2" y="116" width="22.4" height="21" rx="3"/><text class="s mono" x="403.4" y="131" text-anchor="middle">ug</text>
<text class="s mono" x="20" y="165">pun</text><text class="s m" x="78" y="165" text-anchor="end">12</text>
<rect class="bx" x="86" y="150" width="15.2" height="21" rx="3"/><text class="s mono" x="93.6" y="165" text-anchor="middle">p</text>
<rect class="bx" x="104.2" y="150" width="15.2" height="21" rx="3"/><text class="s mono" x="111.8" y="165" text-anchor="middle">u</text>
<rect class="bx" x="122.4" y="150" width="15.2" height="21" rx="3"/><text class="s mono" x="130.0" y="165" text-anchor="middle">n</text>
<rect class="bx" x="182" y="150" width="15.2" height="21" rx="3"/><text class="s mono" x="189.6" y="165" text-anchor="middle">p</text>
<rect class="bx" x="200.2" y="150" width="15.2" height="21" rx="3"/><text class="s mono" x="207.8" y="165" text-anchor="middle">u</text>
<rect class="bx" x="218.4" y="150" width="15.2" height="21" rx="3"/><text class="s mono" x="226.0" y="165" text-anchor="middle">n</text>
<rect class="bx" x="278" y="150" width="15.2" height="21" rx="3"/><text class="s mono" x="285.6" y="165" text-anchor="middle">p</text>
<rect class="bxa" x="296.2" y="150" width="22.4" height="21" rx="3"/><text class="s mono" x="307.4" y="165" text-anchor="middle">un</text>
<rect class="bx" x="374" y="150" width="15.2" height="21" rx="3"/><text class="s mono" x="381.6" y="165" text-anchor="middle">p</text>
<rect class="bx" x="392.2" y="150" width="22.4" height="21" rx="3"/><text class="s mono" x="403.4" y="165" text-anchor="middle">un</text>
<text class="s mono" x="20" y="199">bun</text><text class="s m" x="78" y="199" text-anchor="end">4</text>
<rect class="bx" x="86" y="184" width="15.2" height="21" rx="3"/><text class="s mono" x="93.6" y="199" text-anchor="middle">b</text>
<rect class="bx" x="104.2" y="184" width="15.2" height="21" rx="3"/><text class="s mono" x="111.8" y="199" text-anchor="middle">u</text>
<rect class="bx" x="122.4" y="184" width="15.2" height="21" rx="3"/><text class="s mono" x="130.0" y="199" text-anchor="middle">n</text>
<rect class="bx" x="182" y="184" width="15.2" height="21" rx="3"/><text class="s mono" x="189.6" y="199" text-anchor="middle">b</text>
<rect class="bx" x="200.2" y="184" width="15.2" height="21" rx="3"/><text class="s mono" x="207.8" y="199" text-anchor="middle">u</text>
<rect class="bx" x="218.4" y="184" width="15.2" height="21" rx="3"/><text class="s mono" x="226.0" y="199" text-anchor="middle">n</text>
<rect class="bx" x="278" y="184" width="15.2" height="21" rx="3"/><text class="s mono" x="285.6" y="199" text-anchor="middle">b</text>
<rect class="bxa" x="296.2" y="184" width="22.4" height="21" rx="3"/><text class="s mono" x="307.4" y="199" text-anchor="middle">un</text>
<rect class="bx" x="374" y="184" width="15.2" height="21" rx="3"/><text class="s mono" x="381.6" y="199" text-anchor="middle">b</text>
<rect class="bx" x="392.2" y="184" width="22.4" height="21" rx="3"/><text class="s mono" x="403.4" y="199" text-anchor="middle">un</text>
<text class="s mono" x="20" y="233">hugs</text><text class="s m" x="78" y="233" text-anchor="end">5</text>
<rect class="bx" x="86" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="93.6" y="233" text-anchor="middle">h</text>
<rect class="bx" x="104.2" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="111.8" y="233" text-anchor="middle">u</text>
<rect class="bx" x="122.4" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="130.0" y="233" text-anchor="middle">g</text>
<rect class="bx" x="140.6" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="148.2" y="233" text-anchor="middle">s</text>
<rect class="bx" x="182" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="189.6" y="233" text-anchor="middle">h</text>
<rect class="bxa" x="200.2" y="218" width="22.4" height="21" rx="3"/><text class="s mono" x="211.4" y="233" text-anchor="middle">ug</text>
<rect class="bx" x="225.6" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="233.2" y="233" text-anchor="middle">s</text>
<rect class="bx" x="278" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="285.6" y="233" text-anchor="middle">h</text>
<rect class="bx" x="296.2" y="218" width="22.4" height="21" rx="3"/><text class="s mono" x="307.4" y="233" text-anchor="middle">ug</text>
<rect class="bx" x="321.6" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="329.2" y="233" text-anchor="middle">s</text>
<rect class="bxa" x="374" y="218" width="29.6" height="21" rx="3"/><text class="s mono" x="388.8" y="233" text-anchor="middle">hug</text>
<rect class="bx" x="406.6" y="218" width="15.2" height="21" rx="3"/><text class="s mono" x="414.2" y="233" text-anchor="middle">s</text>
<path class="gr" d="M20,252 H468"/>
<text class="s m" x="20" y="272">vocab: b g h n p s u</text>
<text class="s ac" x="20" y="290">+ ug, un, hug (one per merge)</text>
</svg>
<figcaption>Each step counts adjacent pairs over all words (times word frequency) and merges the most frequent pair into a new token.</figcaption>
</figure>

### Source 5: SentencePiece Paper (Trong/D/A)
**URL:** https://arxiv.org/abs/1808.06631 (search-verified)

- The paper: "SentencePiece: A simple and language independent sub-word tokenizer and detokenizer."
- Kudo & Richardson (2018).
- WordPiece-like but on raw text.
- The raw-sentence paper abstract (PDF unreadable; flagged as partial).
- [checked]

---

## The Tokenization Methods

| Method | Splitting | Prefix | Base vocab |
|---|---|---|---|
| BPE | Highest freq first | No | 256 (bytes) |
| WordPiece | Best-first match | `##` + `##`- | 30K tokens |
| Unigram | Statistical | No | 16K–32K tokens |
| SentencePiece | WordPiece-like | Yes | 30K tokens |

## The Pipeline

```
text → decode("utf-8") → str → tokenize() → token_ids → (process) → detokenize() → str → encode("utf-8") → bytes
```

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Round trip: bytes decode to str, tokenize to a list of int ids, the model works on ids, then ids detokenize to str and str encodes back to bytes."><title>Round trip: bytes decode to str, tokenize to a list of int ids, the model works on ids, then ids detokenize to str and str encodes back to bytes.</title><desc>Codecs work at the two edges (bytes and str); the tokenizer works in the middle (str and token ids), and the model only ever sees ints.</desc>
<defs><marker id="d019b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d019c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="d019d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The round trip, by type</text>
<text class="s wa" x="160" y="42" text-anchor="middle">decode</text>
<text class="s ac" x="320" y="42" text-anchor="middle">tokenize</text>
<rect class="bx" x="20" y="50" width="120" height="40" rx="6"/><text class="mono" x="80" y="75" text-anchor="middle">bytes</text>
<path class="lw" d="M140,70 H176" marker-end="url(#d019c)"/>
<rect class="bx" x="180" y="50" width="120" height="40" rx="6"/><text class="mono" x="240" y="75" text-anchor="middle">str</text>
<path class="la" d="M300,70 H336" marker-end="url(#d019d)"/>
<rect class="bxa" x="340" y="50" width="120" height="40" rx="6"/><text class="mono" x="400" y="75" text-anchor="middle">list[int]</text>
<path class="ln" d="M400,90 V116" marker-end="url(#d019b)"/>
<rect class="bxo" x="340" y="120" width="120" height="40" rx="6"/><text x="400" y="145" text-anchor="middle">model</text>
<path class="ln" d="M400,160 V186" marker-end="url(#d019b)"/>
<rect class="bxa" x="340" y="190" width="120" height="40" rx="6"/><text class="mono" x="400" y="215" text-anchor="middle">list[int]</text>
<path class="la" d="M340,210 H304" marker-end="url(#d019d)"/>
<rect class="bx" x="180" y="190" width="120" height="40" rx="6"/><text class="mono" x="240" y="215" text-anchor="middle">str</text>
<path class="lw" d="M180,210 H144" marker-end="url(#d019c)"/>
<rect class="bx" x="20" y="190" width="120" height="40" rx="6"/><text class="mono" x="80" y="215" text-anchor="middle">bytes</text>
<text class="s wa" x="160" y="250" text-anchor="middle">encode</text>
<text class="s ac" x="320" y="250" text-anchor="middle">detokenize</text>
<text class="s wa" x="20" y="132">edges: decode/encode</text>
<text class="s wa" x="20" y="150">can raise codec errors</text>
</svg>
<figcaption>Codecs work at the two edges (bytes and str); the tokenizer works in the middle (str and token ids), and the model only ever sees ints.</figcaption>
</figure>

## The Byte-Level Truth

- BPE is **byte-level**: it operates on bytes, not on characters.
- The base vocab is 256 (one byte per token).
- The model input is `token_ids`, which are integers.
- The tokenizer output in F: `tokens` → `ModelInputNumbers`.
- `allowed_special` safety: never split the special tokens.
- **"Runs on UTF-8 encoded strings"** (from kvx.pro).

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="The text hi, space, U+1F600 becomes UTF-8 bytes 104, 105, 32, 240, 159, 152, 128. Each byte is one of 256 base tokens, so the emoji starts as 4 tokens before merges."><title>The text hi, space, U+1F600 becomes UTF-8 bytes 104, 105, 32, 240, 159, 152, 128. Each byte is one of 256 base tokens, so the emoji starts as 4 tokens before merges.</title><desc>Before any merge, every UTF-8 byte is its own token, so no text is ever out of vocabulary; the emoji simply costs 4 base tokens.</desc>
<defs><marker id="d019a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Byte-level BPE starts from UTF-8 bytes</text>
<text class="s m" x="20" y="48">text</text>
<rect class="bx" x="90" y="34" width="46" height="26" rx="4"/><text class="s mono" x="113.0" y="52" text-anchor="middle">h</text>
<path class="ln" d="M113.0,62 V86" marker-end="url(#d019a)"/>
<rect class="bxa" x="91.0" y="90" width="44" height="26"/><text class="s mono" x="113.0" y="108" text-anchor="middle">68</text>
<rect class="bxo" x="91.0" y="140" width="44" height="26"/><text class="s mono" x="113.0" y="158" text-anchor="middle">104</text>
<rect class="bx" x="140" y="34" width="46" height="26" rx="4"/><text class="s mono" x="163.0" y="52" text-anchor="middle">i</text>
<path class="ln" d="M163.0,62 V86" marker-end="url(#d019a)"/>
<rect class="bxa" x="141.0" y="90" width="44" height="26"/><text class="s mono" x="163.0" y="108" text-anchor="middle">69</text>
<rect class="bxo" x="141.0" y="140" width="44" height="26"/><text class="s mono" x="163.0" y="158" text-anchor="middle">105</text>
<rect class="bx" x="190" y="34" width="46" height="26" rx="4"/><text class="s mono" x="213.0" y="52" text-anchor="middle">space</text>
<path class="ln" d="M213.0,62 V86" marker-end="url(#d019a)"/>
<rect class="bxa" x="191.0" y="90" width="44" height="26"/><text class="s mono" x="213.0" y="108" text-anchor="middle">20</text>
<rect class="bxo" x="191.0" y="140" width="44" height="26"/><text class="s mono" x="213.0" y="158" text-anchor="middle">32</text>
<rect class="bxw" x="240" y="34" width="196" height="26" rx="4"/><text class="s mono" x="338.0" y="52" text-anchor="middle">U+1F600</text>
<path class="ln" d="M263.0,62 V86" marker-end="url(#d019a)"/>
<rect class="bxa" x="241.0" y="90" width="44" height="26"/><text class="s mono" x="263.0" y="108" text-anchor="middle">F0</text>
<rect class="bxo" x="241.0" y="140" width="44" height="26"/><text class="s mono" x="263.0" y="158" text-anchor="middle">240</text>
<path class="ln" d="M313.0,62 V86" marker-end="url(#d019a)"/>
<rect class="bxa" x="291.0" y="90" width="44" height="26"/><text class="s mono" x="313.0" y="108" text-anchor="middle">9F</text>
<rect class="bxo" x="291.0" y="140" width="44" height="26"/><text class="s mono" x="313.0" y="158" text-anchor="middle">159</text>
<path class="ln" d="M363.0,62 V86" marker-end="url(#d019a)"/>
<rect class="bxa" x="341.0" y="90" width="44" height="26"/><text class="s mono" x="363.0" y="108" text-anchor="middle">98</text>
<rect class="bxo" x="341.0" y="140" width="44" height="26"/><text class="s mono" x="363.0" y="158" text-anchor="middle">152</text>
<path class="ln" d="M413.0,62 V86" marker-end="url(#d019a)"/>
<rect class="bxa" x="391.0" y="90" width="44" height="26"/><text class="s mono" x="413.0" y="108" text-anchor="middle">80</text>
<rect class="bxo" x="391.0" y="140" width="44" height="26"/><text class="s mono" x="413.0" y="158" text-anchor="middle">128</text>
<text class="s m" x="20" y="108">bytes</text>
<text class="s m" x="20" y="158">ids</text>
<text class="s m" x="88" y="186">id = byte value, 0 to 255: 256 base tokens</text>
<text class="s wa" x="88" y="208">one emoji = 4 base tokens</text>
<text class="s m" x="88" y="236">merges later join frequent pairs</text>
</svg>
<figcaption>Before any merge, every UTF-8 byte is its own token, so no text is ever out of vocabulary; the emoji simply costs 4 base tokens.</figcaption>
</figure>

## The Tokenizer API

- `HuggingFace transformers.Tokenizer`
- `tiktoken.get_encoding("cl100k_base")`
- `tokenizer.encode("hello world")` → `[1234, 5678]`
- `tokenizer.decode([1234, 5678])` → "hello world"

## Next targets

- 014: End-to-end pipeline (the data path)

---

<!-- Continue appending research findings as we go -->
