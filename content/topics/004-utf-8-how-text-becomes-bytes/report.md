# 004 — UTF-8 — How Text Becomes Bytes

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-23
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

How Python stores text (str), how encodings convert it to bytes, and why knowing your encoding is the single most important file I/O skill.

---

## Deep reads

### Source 1: Python Unicode HOWTO — Core Guide
**URL:** https://docs.python.org/3/howto/unicode.html
- **Encoding = the rules for translating a Unicode string into a sequence of bytes.** If bytes are corrupted or lost, it's possible to determine the start of the next UTF-8-encoded code point and resynchronize. (checked)
- **UTF-8 is one of the most commonly used encodings, and Python often defaults to using it.** (checked)
- **UTF-8 rules:** code point < 128 → corresponding byte value; code point >= 128 → two, three, or four bytes (each between 128 and 255); a string of ASCII text is also valid UTF-8; UTF-8 is fairly compact. (checked)
- **UTF-8 is byte-oriented.** No byte-ordering issues like UTF-16/UTF-32. This avoids the endianness problem. (checked)
- **In Python 3.0+, the `str` type contains Unicode characters.** Default source encoding is UTF-8. (checked)
- **`bytes.decode(encoding)`** and **`str.encode(encoding)`** are the two methods. The `errors` argument specifies the response when input can't be converted according to the encoding's rules. (checked)
- **Python supports writing source code in UTF-8 by default**, you can use almost any encoding if you declare it via a special comment at the top of the source file. (checked)
- **The 32-bit integer encoding** is not portable (different processors order bytes differently) and wasteful (most commonly used chars are < 127). (checked)

### Source 2: PyMOTW-3 — codecs (deep technical)
**URL:** https://pymotw.com/3/codecs/index.html
- **CPython 3.x differentiates text vs bytes.** `bytes` = 8-bit values. `str` = sequence of Unicode code points, stored internally as 2 or 4 bytes. [checked]
- **`codecs.open()`** adds `encoding` and `errors` arguments to built-in `open()`. [checked]
- **Error handling modes:** strict (raises), replace (U+FFFD), ignore, xmlcharrefreplace, backslashreplace. [checked]
- **Bytes + nulls symptom:** reading UTF-16 data as UTF-8 gives `f\x00r\x00a\x00n\x00\x00a\x00i\x00s\x00` — interleaved nulls. Hallmark signature of the bug. [checked]
- **Incremental encoders:** For large data sets, use `IncrementalEncoder`. Each call updates internal state; data only returned when state is consistent. `final=True` flushes. [checked]
- **Network sockets are byte streams.** `send(str)` raises TypeError. Must use `codecs.getreader()/getwriter()` to wrap makefile. [checked]
- **sys.stdout default encoding** is a common source of UnicodeEncodeError when writing non-ASCII to a terminal. [checked]
- **WEAK:** Outdated (2016, Python 3.7.9). Newer CPython stores code points as 4 bytes by default. [checked]

### Source 3: Ned Batchelder — Pragmatic Unicode (PyCon 2012)
**URL:** https://nedbatchelder.com/text/unipain.html
- **5 Facts of Life:** 1) Everything is bytes. 2) More than 256 symbols. 3) You must deal with both bytes and unicode. 4) You can't determine the encoding of a byte string by examining it. 5) Encoding specs can be wrong. [checked]
- **Pro Tip 1: The Unicode Sandwich.** Decode bytes soon, encode to bytes late. Keep text as unicode inside. [checked]
- **Pro Tip 2: Know what your strings are** — bytes or unicode, and for bytes, what encoding. [checked]
- **Pro Tip 3: Test your Unicode support** with exotic strings in your test suites. [checked]
- **Python 2's pain is deferred.** Python 2's default ASCII encoding lets you think you're correct until exotic characters fail. Python 3 is strict — errors immediately. [checked]
- **Mojibake** = garbage display from incorrect decoding. [checked]
- **Goldmine score: 9/10.** Canonical text on Unicode in Python. Every Python dev eventually reads this. [checked]

### Source 4: Wikipedia — UTF-8 is a Variable-Width Prefix Code
**URL:** https://en.wikipedia.org/wiki/UTF-8

- **Encoding table:** U+0000–U+007F → 1 byte; U+0080–U+07FF → 2 bytes; U+0800–U+FFFF → 3 bytes; U+010000–U+10FFFF → 4 bytes. (e.g. 桁 U+6841 → `11100110 10100001 10000001`). [checked]
- **Prefix code and self-synchronizing:** a decoder never reads past the last byte of a code point; on corruption it resynchronizes within three bytes. [checked]
- **ASCII compatible:** 128 characters single-byte, so ASCII text in UTF-8 is identical to an ASCII file. 99.1% of webpages use UTF-8 (2026, W3Techs). [checked]
- **Overlong encodings** (`U+003F` as `0xC0 0xBF`) are a security problem: they bypass `../` and JavaScript validation — the IIS and Apache Tomcat CVE-2008-2938 attacks. [checked]
- **Error handling:** decode-wrong-sequences → replace with U+FFFD and continue; throwing an exception is a denial-of-service risk (Python 3.0 exited on invalid argv). [checked]
- **Surrogates (U+D800–U+DFFF)** are illegal in UTF-8; allowed-informally encoded as **WTF-8**; the CESU-8 variant (6 bytes) also exists. Windows filenames permit surrogate halves — the reason `surrogateescape` exists. [checked]
- **BOM** (0xEF 0xBB 0xBF) is optional/unrecommended in UTF-8; required only when trans-coding from other encodings. [checked]

---

## The Core Model

| Concept | Meaning |
|---------|---------|
| `str` | Sequence of Unicode code points (what Python holds internally) |
| `bytes` | Sequence of 8-bit values (what's on disk, in the network) |
| Encoding | str → bytes |
| Decoding | bytes → str |
| UTF-8 | The universal encoding, ASCII-compatible |
| Buffer | The temporary storage between disk/network and Python |
| Encoding error | What happens when the guessing is wrong |

## What is still missing

- PEP 623 (free-threaded 3.3+ per-string compact storage) — why str is stored 4 bytes by default now
- The `surrogateescape` error handler (Windows filenames)
- `chardet` — how to detect encoding of unknown files
- Encoding detection APIs in modern Python (3.11+ `locale.getencoding()`)
- The `\r\n` vs `\n` newline translation in text mode

## Next targets

- Find a source on Python 3.3+ PEP-393 internal string storage
- Look for `chardet` / encoding detection in Python
- Find interview/threads on encoding bugs
- Look for the new Python 3.13+ `locale.getencoding()` API

---

<!-- Continue appending research findings as we go -->
