# 007 — Encoding and Decoding

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Encoding = str → bytes. Decoding = bytes → str. The `codecs` module is the registry. The default encoding is UTF-8. The `errors` parameter handles invalid data: strict (raise), ignore, replace.

---

## Deep reads

### Source 1: Python docs — codecs module
**URL:** https://docs.python.org/3/library/codecs.html

- `codecs.encode(obj, encoding='utf-8', errors='strict')` → bytes. `codecs.decode(obj, encoding='utf-8', errors='strict')` → str.
- The `Codec` class defines stateless encode/decode: `encode(input, errors='strict')` returns `(output, length consumed)`.
- `str` stored internally as code points in range U+0000–U+10FFFF (PEP 393).
- Encoding = serialising a string to bytes; decoding = recreating the string from bytes.
- Character map encodings (`latin-1`, `cp1252`): map code points 0–255 to bytes 0x0–0xff. `'latin-1'` can't encode code points above U+00FF → `UnicodeEncodeError`.
- UTF-16/UTF-32 use the platform's native byte order. A BOM (U+FEFF) detects endianness. `0xFFFE` is illegal in Unicode text.
- There are also text→text and bytes→bytes codecs (base64, rot13, none, unicodeescaping).
- `UnicodeEncodeError: 'latin-1' codec can't encode character '\u1234' in position 3: ordinal not in range(256)`.
- [checked]

### Source 2: Real Python — Encodings Guide
**URL:** https://realpython.com/python-encodings-guide/

- `str` = human-readable text, all Unicode. `bytes` = binary data, no encoding attached.
- `.encode(encoding)` → bytes (default UTF-8). `.decode(encoding)` → str (default UTF-8).
- `"résumé".encode("utf-8")` = `b'r\xc3\xa9sum\xc3\xa9'`. The `ñ` = 2 bytes: `0xc3 0xb1`.
- Python 3 is all-in on Unicode: source code assumed UTF-8, all text is Unicode, re module defaults to UTF-8.
- **The default encoding trap:** `sys.getdefaultencoding()` is UTF-8, but `locale.getpreferredencoding()` matters for I/O.
- The `errors` parameter handles invalid data: strict, ignore, replace.
- [checked]

### Source 3: Python docs — io module
**URL:** https://docs.python.org/3/library/io.html

- Text I/O expects and produces str. Encoding/decoding done transparently. Newline translation optional.
- `open("myfile.txt", "r", encoding="utf-8")` is the easiest way to create a text stream.
- Binary I/O expects and produces bytes. No encoding, decoding, or newline translation.
- `open("myfile.jpg", "rb")`, `io.BytesIO(b"some initial binary data")`.
- Text I/O = TextIOWrapper, a layer that applies a codec to a byte stream.
- PEP 597: Opt-in `EncodingWarning` for default encoding use.
- `TextIOWrapper` uses incremental decoders internally, so `f.read(n)` never splits a character.
- [checked]

### Source 4: CS Atlas — File Reading
**URL:** https://csatlas.com/python-read-file/

- `open('myfile.txt', 'r')` → str. `open('myfile.txt', 'rb')` → bytes.
- `Path('myfile.txt').read_text('utf-8')` → str. `Path('myfile.txt').read_bytes()` → bytes.
- `locale.getpreferredencoding()` gives the system default encoding.
- If UnicodeDecodeError occurs, specify the encoding explicitly.
- Text mode files also support universal end-of-line translation (Windows CRLF → \n).
- [checked]

---

## The Story

```
str.encode(encoding)  →  bytes        (serialise)
bytes.decode(encoding) → str          (recreate)

codecs.encode(obj, encoding, errors)  →  bytes
codecs.decode(obj, encoding, errors)  →  str

open(f, mode='r', encoding='utf-8') → str  (auto-decode)
open(f, mode='rb')                  → bytes (no decode)
```

## The Error Handlers

| Handler | What | When |
|---|---|---|
| strict | Raise UnicodeDecodeError/UnicodeEncodeError | Default |
| ignore | Skip errant bytes | Lossy |
| replace | Replace with U+FFFD | Honest |
| backslashreplace | Replace with \uXXXX | Debug |
| xmlcharrefreplace | Replace with XML chars | XML markup |
| namereplace | Replace with \N{...} | Debug |
| surrogateescape | Backdoor for file names | Round-trip |

## The Encoding Truths

1. **Encoding/decoding always happen at the boundary.** The core uses str.
2. **There is no such thing as a "UTF-8 string".** str has no encoding.
3. **The `errors` parameter controls what happens when data doesn't fit.** strict raises. replace replaces. ignore silently drops.
4. **`latin-1` never fails.** It maps every one of the 256 byte values. That's why it's last, not first (mojibake, not an error).

## Next targets

- 008: UTF-8 bit-level representation (the prefix structure)
- 009: BOM and byte-order marks (the endianness problem)
- 010: Surrogates and UTF-16 (astral chars)

---

<!-- Continue appending research findings as we go -->
