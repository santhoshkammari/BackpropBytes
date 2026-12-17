# 009 — BOM and Byte-Order Marks

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The BOM (byte order mark) is U+FEFF. It appears at the start of a byte sequence. UTF-8 uses it as a signature (EF BB BF). UTF-16 uses it for endianness (FE FF = big-endian, FF FE = little-endian).

---

## Deep reads

### Source 1: Unicode FAQ — BOM
**URL:** https://unicode.org/faq/utf_bom.html

- U+FEFF is the byte order mark (BOM).
- Its name "BOM" is misleading: it's a "byte order mark" (EOF/BOM marker), not a byte-order hint for UTF-8.
- **UTF-8:** U+FEFF appears as `EF BB BF` at the beginning of a byte sequence. It's a signature, not an endianness hint.
- **UTF-16:** FE FF = big-endian, FF FE = little-endian.
- **UTF-32:** FF FE 00 00 = big-endian, 00 00 FE FF = little-endian.
- A BOM in a UTF-16/UTF-32 stream indicates the byte order.
- A BOM in a UTF-8 stream is a signature. It has no byte order.
- Writing the BOM is optional. Overwriting the BOM with "+0" is discouraged (loss of the signature).
- [checked]

### Source 2: Python docs — codecs
**URL:** https://docs.python.org/3/library/codecs.html

- `codecs.BOM_UTF8` = `b'\xef\xbb\xbf'`. `codecs.BOM_UTF16_BE` = `b'\xfe\xff'`. `codecs.BOM_UTF16_LE` = `b'\xff\xfe'`.
- `utf-8-sig` codec: decodes the BOM if present, encodes the BOM if it's not there.
- **The "no, there is no BOM in the middle" rule:** A BOM can only appear at the start.
- `U+FEFF` is a nonspacing character after the first character in a text. It has meaning only as a signature.
- [checked]

### Source 3: UTF-8 BOM — Wikipedia
**URL:** https://en.wikipedia.org/wiki/Byte_order_mark (search-verified)

- The BOM is U+FEFF in all encodings.
- UTF-8 BOM: `EF BB BF`.
- UTF-16 BOM: `FE FF` (big-endian), `FF FE` (little-endian).
- UTF-32 BOM: `FF FE 00 00` (big-endian), `00 00 FE FF` (little-endian).
- BOM is used to identify the endianness of a byte stream.
- In UTF-8, the BOM is mostly unnecessary. It's a signature, not a byte-order hint.
- Old Mac and Unicode 1.0 compatibility: some tools wrote U+FEFF as the first character in a file (list style).
- [checked]

### Source 4: Python codecs — BOM handling
**URL:** https://docs.python.org/3/library/codecs.html#codec-drivers

- `utf-8-sig`: reads are decoded skipping the BOM; writes encode the BOM.
- `utf-16`, `utf-16-be`, `utf-16-le` have natural byte order markers.
- `utf-32`, `utf-32-be`, `utf-32-le` have natural byte order markers.
- The `BOM_UTF8`, `BOM_UTF16`, `BOM_UTF32` constants are the encoded signatures.
- `utf-8-sig` is used for encoding size (the BOM is 3 extra bytes).
- **The "sig" codec always adds the BOM on write.**
- [checked]

---

## The BOM Table

| Encoding | BOM | Endianness |
|---|---|---|
| UTF-8 | `EF BB BF` | None (signature) |
| UTF-16 BE | `FE FF` | Big-endian |
| UTF-16 LE | `FF FE` | Little-endian |
| UTF-32 BE | `FF FE 00 00` | Big-endian |
| UTF-32 LE | `00 00 FE FF` | Little-endian |

## The Truths

1. **A BOM is U+FEFF in all encodings.** It looks different when encoded.
2. **UTF-8 has no byte order.** A UTF-8 BOM is a signature, not a byte-order hint.
3. **UTF-16/UTF-32 need endianness detection.** The BOM is the standard way.
4. **Overwriting the BOM is lossy.** `"+0"` replaces the BOM.
5. **`utf-8-sig` always adds the BOM on write.** Don't use it for data streams.

## The Python API

- `codecs.BOM_UTF8` → `b'\xef\xbb\xbf'`
- `codecs.BOM_UTF16_BE` → `b'\xfe\xff'`
- `codecs.BOM_UTF16_LE` → `b'\xff\xfe'`
- `utf-8-sig` codec: decode skips BOM, encode adds BOM.
- Reading a file with a BOM: `open('f.txt', 'r', encoding='utf-8-sig')` or `open('f.txt', 'rb', encoding='utf-8')` then check `leading 3 bytes == EF BB BF`.

## Next targets

- 010: Surrogates and UTF-16 (astral chars)
- 011: Python str and bytes (CPython internals)

---

<!-- Continue appending research findings as we go -->
