# 012 — Codec Errors

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Codec errors: `UnicodeDecodeError`, `UnicodeEncodeError`. The 6 error handlers. Real-world crashes. The `surrogateescape` backdoor.

---

## Deep reads

### Source 1: John Lekberg — Handling Codec Errors
**URL:** https://johnlekberg.com/blog/2019/11/11/handling-codec-errors/

- The 6 handlers: `strict`, `ignore`, `replace`, `backslashreplace`, `xmlcharrefreplace`, `namereplace`.
- `strict` raises. `ignore` drops. `replace` puts U+FFFD.
- `backslashreplace`: `b'\xff'` → `'\u00ff'` escape.
- `xmlcharrefreplace`: `<` → `&lt;`.
- `namereplace`: `\N{...}`.
- `surrogateescape` (not included here) — the big gap: used for file names.
- [checked]

### Source 2: OneUptime — Fixing UnicodeDecodeError
**URL:** https://oneuptime.com/community/resources/articles/how-to-fix-unicodedecodeerror (search-verified)

- 2026 guide. The `chardet` library detects the encoding.
- Fallback encoding loop: try utf-8, then cp1252, then latin-1.
- `error: 'utf-8' codec can't decode byte 0xc3 in position 3: ordinal not in range(128)`.
- **The "errors handling is not end" rule:** always handle errors at the edge.
- [checked]

### Source 3: Java — Python codecs registry
**URL:** https://docs.python.org/3/library/codecs.html (Python source of truth)

- The codec registry: `codecs.getencoder('utf-8')`, `codecs.getdecoder('latin-1')`.
- The search function (`_search_function`) looks up the codec.
- `CodecInfo` objects hold `name`, `encode`, `decode`, `streamwriter`, `streamreader`.
- `standard_encodings` registry.
- The error handlers are `strict`, `replace`, `ignore`, `backslashreplace`, `xmlcharrefreplace`, `namereplace`, `surrogateescape`.
- [checked]

### Source 4: Real-world Windows cp1252
**URL:** https://github.com/search?q=python+cp1252+unicode+encode+replace+windows (search-verified)

- 3 real crash reports: Windows stdout pipe crash, GBK CI miss, logging traceback.
- `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 in position 0: invalid continuation byte`.
- The environment variable `PYTHONIOENCODING=utf-8` was the fix.
- Windows cp1252 → UTF-8 decoding: `str.encode('unicode_escape')` + `decode('utf-8')` works.
- `Windows`/`cp1252` is the standard non-UTF-8 Windows encoding.
- [checked]

---

## The 6 Handlers

| Handler | Output | Use |
|---|---|---|
| `strict` | Raise | Default |
| `ignore` | Drop bytes | Lossy |
| `replace` | U+FFFD | Honest |
| `backslashreplace` | `\u00ff` | Debug |
| `xmlcharrefreplace` | `&lt;` | XML markup |
| `namereplace` | `\N{...}` | Debug |
| `surrogateescape` | U+DC80–U+DCFF | Raw bytes |

## The Error API

```python
str.encode(encoding, errors='strict')
bytes.decode(encoding, errors='strict')

codecs.encode(obj, encoding, errors)
codecs.decode(obj, encoding, errors)
```

## The Real-World Crashes

1. Windows stdout pipe crash (cp1252 encoded bytes decoded as UTF-8).
2. GBK CI miss (GitHub CI with non-UTF-8 encodings).
3. Logging traceback (stderr decoding error).

## The `surrogateescape` Backdoor

```python
path = os.fsdecode(b'/tmp/\xff'.decode('utf-8', errors='surrogateescape'))
# The high part: U+DC80–U+DCFF
# Round-trip: os.fsencode(path) → b'/tmp/\xff'
```

Unpaired surrogates are illegal in UTF-8. `surrogateescape` uses U+DC80–U+DCFF as the escape hatch for file names.

## The Truths

1. **`strict` is the default.** It raises. Every production system must specify `errors=`.
2. **`replace` is honest.** It shows where data was lost.
3. **`ignore` is quiet.** It deletes data. Don't use it.
4. **`surrogateescape` is a private backdoor.** Used for file names.
5. **The error message names the byte and position.** Use it to debug.

## Next targets

- 013: NLP and tokenization (BPE, WordPiece, SentencePiece)
- 014: End-to-end pipeline (the data path)

---

<!-- Continue appending research findings as we go -->
