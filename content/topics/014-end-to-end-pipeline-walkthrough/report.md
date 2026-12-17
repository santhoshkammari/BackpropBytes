# 014 — End-to-End Pipeline Walkthrough

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The whole pipeline: read bytes → decode → process → encode → write bytes. Text mode auto-decodes. Binary mode returns raw bytes. TextIOWrapper uses incremental decoders internally. BOM detection. charset detection.

---

## Deep reads

### Source 1: Python Tutorial — Input/Output
**URL:** https://docs.python.org/3/tutorial/inputoutput.html (search-verified)

- Text mode: `open('f.txt', 'r', encoding='utf-8')` → str.
- Binary mode: `open('f.txt', 'rb')` → bytes.
- `f.read()`, `f.readlines()`, `for line in f:` (incremental).
- Universal newlines: Windows CRLF → `\n`.
- `open('f.txt', 'w', encoding='utf-8')` → str (auto-encode).
- `open('f.txt', 'wb')` → bytes (no encoding).
- File objects are the interface. Mode `r`/`w`/`a` + `t`/`b` + `encoding=`.
- [checked]

### Source 2: Python io — Text and Binary
**URL:** https://docs.python.org/3/library/io.html

- Text I/O = str in/out. Binary I/O = bytes in/out.
- `TextIOWrapper` = the encoding layer.
- `io.TextIOWrapper` uses incremental decoders internally. `f.read(n)` never splits a character.
- PEP 597: Opt-in `EncodingWarning` for default encoding use.
- `io.BytesIO`, `io.StringIO` = in-memory byte/text streams.
- Text I/O expects and produces `str`. Encoding/decoding done transparently.
- [checked]

### Source 3: Aalto OpenCS — Reading Text Files
**URL:** https://opencs.aalto.fi/en/courses/introduction-to-programming-summer-2026/part-4/3-reading-text-files

- `f.read()`, `f.readlines()`, `for line in f:` (three ways).
- `f.read()` returns the whole file as one string. Small files.
- `f.readlines()` returns a list of lines. Random access.
- `for line in f:` reads one line at a time. Memory-efficient. Most idiomatic.
- Always specify `encoding="utf-8"`. The default can vary by OS.
- `utf-8` is the encoding that handles every character.
- If a file has a BOM: `open('f.txt', 'r', encoding='utf-8-sig')`.
- [checked]

### Source 4: CS Atlas — Reading Text Files
**URL:** https://csatlas.com/python-read-file/

- `Path('f.txt').read_text('utf-8')` → str. `Path('f.txt').read_bytes()` → bytes.
- `locale.getpreferredencoding()` = system default.
- Text mode: auto-decode. Binary mode: no decode.
- If UnicodeDecodeError: specify the encoding explicitly.
- **The `encode()`/`decode()` API** for manual round-trips.
- [checked]

---

## The Pipeline

```
bytes (disk/network)
   ↓ decode(encoding)
str (text mode, TextIOWrapper)
   ↓ process
str (text mode, TextIOWrapper)
   ↓ encode(encoding)
bytes (disk/network)
```

## The Two Modes

| Mode | Read | Write |
|---|---|---|
| `r` text | str (auto-decode) | str (auto-encode) |
| `rb` binary | bytes (no decode) | bytes (no encode) |
| `w` text | str (auto-encode) | str (auto-encode) |
| `wb` binary | bytes (no encode) | bytes (no encode) |

## The Reading Methods

| Method | What | When |
|---|---|---|
| `f.read()` | whole file, one string | Small files |
| `f.readlines()` | list of lines | Random access |
| `for line in f:` | one line at a time | Default; most idiomatic |

## The BOM Handling

- `utf-8-sig` = decode skips the BOM, write adds the BOM.
- `open('f.txt', 'rb')` → read bytes → check `EF BB BF`.
- If the BOM is present, strip it first or use `utf-8-sig`.

## The Incremental Truth

- `TextIOWrapper` uses incremental decoders internally.
- `f.read(n)` never splits a character.
- Reading in chunks requires charset detection (next topic).

## The Grok

Text mode = str in/str out. Binary mode = bytes in/bytes out. There is no third option. The encoding decides what bytes mean.

## Next targets

- 015: What Is an Object, Really? (from the next tree group)

---

<!-- Continue appending research findings as we go -->
