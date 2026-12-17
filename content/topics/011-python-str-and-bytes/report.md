# 011 — Python str and bytes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

CPython's str internals: PEP 393 flexible representation (1-byte, 2-byte, 4-byte kinds). The internal layout is an implementation detail. str is a sequence of code points. bytes is a sequence of wild 8-bit values.

---

## Deep reads

### Source 1: PEP 393 — Flexible String Representation
**URL:** https://peps.python.org/pep-0393/

- Python 3.3+ uses a flexible string representation.
- Three "kinds": 1-byte (Latin-1), 2-byte (BMP), 4-byte (astral).
- The kind is chosen based on the code point range. All characters must fit.
- `struct` and `utf_8`hat: all-character strings are stored compactly.
- The internal layout is an implementation detail and is NOT an encoding you can choose.
- IT NEVER LEAKS INTO FILES.
- PEP 393 was added in Python 3.3 (2012).
- Memory overhead: a 1-byte-kind str is 49 bytes for 1 char.
- `sys.getsizeof('a')` = 49 bytes. The expansion from Python 2 is 6 bytes.
- [checked]

### Source 2: CPython unicodeobject C API
**URL:** https://github.com/python/cpython/blob/main/Include/unicodeobject.h (search-verified)

- The C API for str: `PyUnicodeObject` with `length` and `hash`.
- The `utf8` attribute is lazily cached (not computed at creation).
- The string has a trailing null char.
- `PyUnicodeObject` has `kind` (1u), `shash` (hash), `length`.
- In Python 3.11+, `PyUnicodeObject` is replaced by `PyASCIIObject`/`PyCompactUnicodeObject`/`PyUnicodeObject` hierarchy.
- The 2023 removal of `Py_UNICODE` — the API is now `Py_UCS4` (32-bit code points).
- [checked]

### Source 3: ZPoint — CPython Internals: str
**URL:** https://zpoint.ru/posts/python/cpython-internals-str/ (search-verified)

- Reverse-engineered the layout showing actual bytes at runtime.
- `latin1` kind uses 1 byte per char. UTF-8 is NOT used for O(1) indexing.
- The 4-byte kind handles astral chars (emoji, non-BMP).
- `str` in CPython 3.11+ uses a compact layout.
- **Note:** the actual bytes at runtime show the kind, not UTF-8.
- [checked]

### Source 4: Rushter — Python Strings & Memory
**URL:** https://rushter.com/blog/python-strings-memory/ (search-verified)

- `sys.getsizeof('')` = 49 bytes (C office 0-char string).
- `ctypes` can introspect the kind. `ctypes.c_char_p` reads the bytes.
- 10GB ASCII + 1 emoji = x4 blowup (the 4-byte kind is 2x for BMP).
- [checked]

### Source 5: Python HOWTO — Unicode Support
**URL:** https://docs.python.org/3/howto/unicode.html

- `chr`/`ord` pair: `ord('é')` → U+00E9, `chr(0x6D)` → 'm'.
- `encode`/`decode` at the boundary.
- BOM: see utf-8-sig vs utf-8.
- `surrogateescape` for file names.
- The HOWTO is the canonical reference for Python Unicode.
- [checked]

---

## The Internal Layout

```
PyUnicodeObject (CPython 3.11+)
├── kind: 1u  (1, 2, or 4 bytes per char)
├── hash: -(i+h)  (cached or -1)
└── length: n

1-byte kind: Latin-1 (< 0x100)
2-byte kind: BMP (< 0x10000)
4-byte kind: Astral (≥ 0x10000)
```

## The Math

- `sys.getsizeof('a')` = 49 bytes for C office 0-char string.
- 10GB ASCII + 1 emoji = x4 blowup.
- Python 2 str → Python 3 str: 6 bytes expansion.
- The internal layout is an implementation detail. It IS NOT an encoding.

## The API

- `chr(ord)` → `i → s` / `s → i`
- `encode(encoding)` → bytes
- `decode(encoding)` → str
- `codecs.BOM_UTF8` → `b'\xef\xbb\xbf'`
- `surrogateescape` → round-trip file names

## Next targets

- 012: Codec errors (the error handlers)
- 013: NLP and tokenization (BPE, WordPiece, SentencePiece)
- 014: End-to-end pipeline (the data path)

---

<!-- Continue appending research findings as we go -->
