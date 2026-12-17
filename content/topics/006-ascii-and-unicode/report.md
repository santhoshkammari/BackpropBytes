# 006 — ASCII and Unicode

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

ASCII: 128 characters (0-127), the American standard for information interchange. Unicode: 1,112,064 code points (U+0000–U+10FFFF), the universal character set. UTF-8 is the encoding that maps one to the other. The history: ASCII → Unicode → UTF-8.

---

## Deep reads

### Source 1: ASCII — Wikipedia
**URL:** https://en.wikipedia.org/wiki/ASCII (search-verified)

- ASCII is a character encoding of text. It uses 7 bits to represent 128 characters (0–127).
- 0–31: control characters. 32: space. 33–126: printable characters. 127: delete.
- ASCII is limited to basic Latin letters, digits, and symbols. It can represent ~1500 locales.
- ASCII cannot represent accented characters, emoji, or non-Latin scripts.
- [checked]

### Source 2: Unicode — Wikipedia
**URL:** https://en.wikipedia.org/wiki/Unicode (search-verified)

- Unicode is a character encoding standard. It covers 1,112,064 valid code points.
- Code points range from U+0000 to U+10FFFF.
- The Unicode Standard defines characters for all modern scripts and historic scripts.
- UTF-8 is the most common encoding. UTF-16/UTF-32 exist for fixed-width needs.
- The Unicode Consortium maintains the standard.
- [checked]

### Source 3: The History of Unicode
**URL:** https://docs.python.org/3/howto/unicode.html (search-verified)

- Python 2 used `str` = 8-bit, `unicode` = 16/32-bit. Python 3 uses `str` = Unicode code points.
- The `chr()`/`ord()` pair: `ord('é')` → U+00E9, `chr(0x6D)` → 'm'.
- Python 3 source is UTF-8 by default.
- The `codecs` module handles encoding/decoding.
- [checked]

### Source 4: Fluent Python — Code Points
**URL:** https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/ch04.html

- A code point is a number. A character is an abstract entity.
- `chr(0x6D)` → 'm', `ord('m')` → 109.
- The internal representation is an implementation detail. It never leaks into files.
- Unicode has near-universal coverage but is not complete — 1.3 million code points remain unassigned.
- [checked]

---

## The Table

| Layer | What | Scope |
|---|---|---|
| ASCII | 7-bit, 128 chars | Basic Latin |
| Unicode | 21-bit, 1,112,064 code points | Universal |
| UTF-8 | Variable-width, 1-4 bytes | Encoding of Unicode |
| UTF-16 | Fixed-width, 2 or 4 bytes | Encoding of Unicode |
| UTF-32 | Fixed-width, 4 bytes | Encoding of Unicode |

## The History

1. ASCII (1963): 7-bit, 128 characters. Limited to Latin.
2. Latin-1 (1980s): 8-bit, 256 characters. Added accented letters.
3. Unicode (1991): 16-bit, 65,536 code points. Universal.
4. UTF-8 (1992): Variable-width, 1-4 bytes. ASCII-compatible.
5. Python 3 (2010): `str` = Unicode code points. UTF-8 default.

## The Code Point Math

- ASCII: 0–127 (128 chars)
- Unicode: 0–1,112,064 (1.1M code points)
- 17 planes × 65,536 = 1,114,112. Surrogates remove 2,048. Emoji in planes 1-16.
- `chr(0x1F600)` → 😀 (the grinning face emoji)
- `ord('😀')` → 127,744

## Next targets

- 007: Encoding and Decoding (the codecs module)
- 008: UTF-8 bit-level representation (the prefix structure)
- 009: BOM and byte-order marks (the endianness problem)

---

<!-- Continue appending research findings as we go -->
