# 005 — Bytes and Characters

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Bytes are bytes; characters are an abstraction. A string is a sequence of Unicode characters. A bytes object is a sequence of numbers 0–255. `str.encode()` → bytes; `bytes.decode()` → str. The bridge is an encoding.

---

## Deep reads

### Source 1: Dive Into Python 3 — Strings
**URL:** https://www.cs.unb.ca/~bremner/teaching/cs2613/books/diveintopython3/strings.html

- Computers deal in bits and bytes, not characters. Text is a character encoding.
- Python 3 strings are sequences of Unicode characters. "Is this string UTF-8?" is an invalid question.
- `str = '深入 Python'`: len 9 (characters). `bytes = b'abcd\x65'`: len 5 (bytes), items are integers.
- `b'hi' + 'bye'` fails. You cannot mix str and bytes in operators.
- The bridge: `bytes.decode(encoding)` → str, `str.encode(encoding)` → bytes.
- `'深入 Python'.encode('utf-8')` = 13 bytes; `'深入 Python'.encode('gb18030')` = 11 bytes. Different encodings = different byte counts.
- **Round-trips work:** `by = a_string.encode('utf-8'); by.decode('utf-8') == a_string`.
- `bytearray` is mutable; `bytes` is immutable.
- [checked]

### Source 2: Effective Python — Item 3
**URL:** https://hacktec.gitbooks.io/effective-python/content/en/Chapter1/Item3.html

- Python 3: bytes = raw 8-bit values, str = Unicode characters.
- Python 2: str = raw 8-bit values, unicode = Unicode characters.
- **Golden rule:** encode/decode at the furthest boundary of interfaces. The core of your program should use str (Unicode) and not assume any encoding.
- Two helper functions: `to_str(bytes_or_str)` and `to_bytes(str_or_bytes)`.
- **Gotcha 1:** In Python 2, str and unicode look the same for 7-bit ASCII. In Python 3, NEVER equivalent — not even the empty string.
- Always open binary files in `'rb'`/`'wb'` mode.
- [checked]

### Source 3: Fluent Python — Chapter 4
**URL:** https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/ch04.html

- "Humans use text. Computers speak bytes."
- Python 3 introduced a sharp distinction. Implicit conversion is dead.
- Covers: characters, code points, byte representations; `bytes`, `bytearray`, `memoryview`; encodings; avoiding encoding errors; best practices for text files; safe Unicode text comparisons with normalization.
- Code points are abstract numbers. Bytes are the binary representation.
- `bytes.decode(encoding)` and `str.encode(encoding)` are the only two bridges.
- [checked]

### Source 4: Real Python — Unicode & Character Encodings Guide
**URL:** https://realpython.com/python-encodings-guide/

- `str` = human-readable text, all Unicode. `bytes` = binary data, no encoding attached.
- `"résumé".encode("utf-8")` = `b'r\xc3\xa9sum\xc3\xa9'`. The `ñ` = 2 bytes: `0xc3 0xb1`.
- Python 3 source code is UTF-8 by default. No `# -*- coding: UTF-8 -*-` needed.
- **The default encoding trap:** `sys.getdefaultencoding()` is UTF-8, but `locale.getpreferredencoding()` is what actually matters for I/O.
- Python 3 is all-in on Unicode: all text is Unicode, re module defaults to UTF-8.
- [checked]

---

## The Core Story

```
str        = sequence of Unicode code points (abstract)
bytes      = sequence of 8-bit values (binary)

str.encode("utf-8")  →  bytes
bytes.decode("utf-8") → str

In Python 3: b'hi' + 'bye'  →  TypeError
In Python 3: b'hi' + b'bye' →  b'hibye'
```

## The Two Gotchas

1. **bytes/str are never equivalent, not even empty.** Python 2 let them mix for ASCII. Python 3 never.
2. **encode/decode at the boundary only.** The core of your program uses str.

## The Bridge Rules

- `str.encode(encoding)` → bytes
- `bytes.decode(encoding)` → str
- Default encoding is UTF-8 (but locale matters for I/O)
- Round-trip: `'é'.encode('utf-8').decode('utf-8') == 'é'`

## The Memory Facts

- `b'abcd\x65'` is 5 bytes, items are integers 0–255.
- `'深入 Python'` is 9 characters.
- Different encodings give different byte counts: UTF-8 13 bytes, GB18030 11 bytes, Big5 11 bytes.

## Next targets

- 006: ASCII and Unicode (the history: ASCII → Unicode)
- 007: Encoding and Decoding (the codecs module)
- 008: UTF-8 bit-level representation (the prefix structure)

---

<!-- Continue appending research findings as we go -->
