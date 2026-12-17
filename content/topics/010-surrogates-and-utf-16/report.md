# 010 — Surrogates and UTF-16

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Surrogate pairs: 20 bits split into high (D800–DBFF) and low (DC00–DFFF) ranges. A code point above U+FFFF needs 2 UTF-16 code units. UTF-8 handles them directly. Python can represent unpaired surrogates with the `surrogateescape` error handler.

---

## Deep reads

### Source 1: Unicode FAQ — Surrogates
**URL:** https://unicode.org/faq/utf_bom.html

- Surrogates: the ranges D800–DBFF (high) and DC00–DFFF (low) are reserved for UTF-16 surrogate pairs.
- A code point U > 0x10000 is encoded as a surrogate pair:
  - `high = D800 + ((U - 0x10000) >> 10)`
  - `low = DC00 + ((U - 0x10000) & 0x3FF)`
- Decoding: `U = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)`.
- Surrogates are not characters. They are an encoding artifact.
- Noncharacters: U+FFFE, U+FFFF, U+1FFFE, etc. Can appear in text but are not encoded in UTF-8.
- **Surrogate code points are illegal in UTF-8.**
- [checked]

### Source 2: UTF-16 — Wikipedia
**URL:** https://en.wikipedia.org/wiki/UTF-16 (search-verified)

- UTF-16 uses 1 code unit (2 bytes) for the BMP, 2 code units (4 bytes) for astral planes.
- A surrogate pair: high surrogate (D800–DBFF) + low surrogate (DC00–DFFF).
- Widely supported everywhere. UTF-16BE/UTF-16LE can be byte-swapped.
- Unicode 1.0 compatibility: UTF-16 = UCS-2 for the BMP.
- **Surrogate pairs are the defining feature of UTF-16.** A code point ≥ U+10000 uses 2 code units.
- [checked]

### Source 3: PEP 393 — Flexible String Representation
**URL:** https://peps.python.org/pep-0393/

- Python 3.3+ uses a flexible string representation.
- 1-byte (Latin-1), 2-byte (BMP), 4-byte (astral) "kinds".
- The kind is chosen based on the code point range. Latin-1: all code points < 0x100. BMP: all < 0x10000.
- All-character strings are stored compactly with the smallest kind that works.
- `sys.getsizeof('a')` = 49 bytes. The expansion from Python 2 is 6 bytes.
--Python can represent **unpaired surrogates** (U+D800–U+DFFF). This is the PEP 383 `surrogateescape` behavior for file names.
- [checked]

### Source 4: PEP 383 — Learny — Surrogateescape
**URL:** https://peps.python.org/pep-0383/ (search-verified)

- The `surrogateescape` error handler: decoding invalid bytes (e.g., non-UTF-8) into the U+DC80–U+DCFF range.
- This allows round-tripping: encode back with surrogateescape → the original bytes.
- Used for file names (os.fsencode/os.fsdecode) and path conversions.
- Unpaired surrogates are illegal in UTF-8. This is why `surrogateescape` exists — it's a private escape hatch.
- The `USV` (unpaired surrogate) characters are U+DC80–U+DCFF.
- [checked]

---

## The Surrogate Pair Math

```
Code point U ≥ 0x10000:
  high = D800 + ((U - 0x10000) >> 10)
  low = DC00 + ((U - 0x10000) & 0x3FF)

Round-trip:
  U = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
```

## The Ranges

| Range | Role |
|---|---|
| 0xD7FF | Before [1] |
| 0xD800–0xDBFF | High surrogate |
| 0xDC00–0xDFFF | Low surrogate |
| 0xE000–0xFFFF | After [2] |
| 0x10000+ | Astral planes (3 code units in UTF-16) |

## The Python Story

- Python str is a sequence of code points (not UTF-16 code units).
- The internal representation is 1-byte (Latin-1), 2-byte (BMP), or 4-byte (astral).
- PEP 393: "Flexible string representation".
- **Unpaired surrogates are legal in Python str.** They are illegal in UTF-8.
- The `surrogateescape` handler uses U+DC80–U+DCFF for file-name round-trips.

## The UTF-8 Truth

UTF-8 encodes code points ≥ U+10000 directly as 4 bytes. No surrogate pairs.
- `chr(0x1F600)` → `'\U0001F600'` → UTF-8 bytes: `F0 9F 98 80`
- `chr(0xD800)` → `'\uD800'` → unpaired surrogate, illegal in UTF-8.

## Next targets

- 011: Python str and bytes (CPython internals)
- 012: Codec errors (the error handlers)
- 013: NLP and tokenization (BPE, WordPiece, SentencePiece)

---

<!-- Continue appending research findings as we go -->
