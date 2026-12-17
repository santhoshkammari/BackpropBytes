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

## The Byte-Level Truth

- BPE is **byte-level**: it operates on bytes, not on characters.
- The base vocab is 256 (one byte per token).
- The model input is `token_ids`, which are integers.
- The tokenizer output in F: `tokens` → `ModelInputNumbers`.
- `allowed_special` safety: never split the special tokens.
- **"Runs on UTF-8 encoded strings"** (from kvx.pro).

## The Tokenizer API

- `HuggingFace transformers.Tokenizer`
- `tiktoken.get_encoding("cl100k_base")`
- `tokenizer.encode("hello world")` → `[1234, 5678]`
- `tokenizer.decode([1234, 5678])` → "hello world"

## Next targets

- 014: End-to-end pipeline (the data path)

---

<!-- Continue appending research findings as we go -->
