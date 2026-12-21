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

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="The letter A, U+0041, in three encodings. UTF-32 big-endian is 00 00 00 41, UTF-32 little-endian is 41 00 00 00, UTF-8 is one byte 41. The 32-bit form wastes three zero bytes and needs a byte order; UTF-8 does not."><title>The letter A, U+0041, in three encodings. UTF-32 big-endian is 00 00 00 41, UTF-32 little-endian is 41 00 00 00, UTF-8 is one byte 41. The 32-bit form wastes three zero bytes and needs a byte order; UTF-8 does not.</title><desc>The 32-bit form spends four bytes on an ASCII letter and depends on byte order; UTF-8 spends one and has no order issue.</desc>
<text class="h" x="20" y="24">'A' (U+0041) in three encodings</text>
<text x="20" y="62">UTF-32 BE</text>
<rect class="bxw" x="130" y="42" width="40" height="30"/><text class="mono" x="150" y="62" text-anchor="middle">00</text>
<rect class="bxw" x="170" y="42" width="40" height="30"/><text class="mono" x="190" y="62" text-anchor="middle">00</text>
<rect class="bxw" x="210" y="42" width="40" height="30"/><text class="mono" x="230" y="62" text-anchor="middle">00</text>
<rect class="bxa" x="250" y="42" width="40" height="30"/><text class="mono" x="270" y="62" text-anchor="middle">41</text>
<text class="s wa" x="306" y="62">4 bytes, 3 zeros</text>
<text x="20" y="110">UTF-32 LE</text>
<rect class="bxa" x="130" y="90" width="40" height="30"/><text class="mono" x="150" y="110" text-anchor="middle">41</text>
<rect class="bxw" x="170" y="90" width="40" height="30"/><text class="mono" x="190" y="110" text-anchor="middle">00</text>
<rect class="bxw" x="210" y="90" width="40" height="30"/><text class="mono" x="230" y="110" text-anchor="middle">00</text>
<rect class="bxw" x="250" y="90" width="40" height="30"/><text class="mono" x="270" y="110" text-anchor="middle">00</text>
<text class="s wa" x="306" y="110">same, order flipped</text>
<text x="20" y="158">UTF-8</text>
<rect class="bxo" x="130" y="138" width="40" height="30"/><text class="mono" x="150" y="158" text-anchor="middle">41</text>
<text class="s ok" x="306" y="158">1 byte, one order</text>
<line class="gr" x1="20" y1="184" x2="460" y2="184"/>
<text class="s m" x="20" y="206">A 32-bit unit needs a byte order. UTF-8 is a</text>
<text class="s m" x="20" y="224">stream of single bytes: nothing to agree on.</text>
</svg>
<figcaption>The 32-bit form spends four bytes on an ASCII letter and depends on byte order; UTF-8 spends one and has no order issue.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="UTF-8 byte patterns. U+0000 to 007F: one byte 0xxxxxxx, for example A is 41. U+0080 to 07FF: 110xxxxx 10xxxxxx, for example e acute is c3 a9. U+0800 to FFFF: 1110xxxx then two 10xxxxxx bytes, for example U+6841 is e6 a1 81. U+10000 to 10FFFF: 11110xxx then three 10xxxxxx bytes, for example U+1F600 is f0 9f 98 80."><title>UTF-8 byte patterns. U+0000 to 007F: one byte 0xxxxxxx, for example A is 41. U+0080 to 07FF: 110xxxxx 10xxxxxx, for example e acute is c3 a9. U+0800 to FFFF: 1110xxxx then two 10xxxxxx bytes, for example U+6841 is e6 a1 81. U+10000 to 10FFFF: 11110xxx then three 10xxxxxx bytes, for example U+1F600 is f0 9f 98 80.</title><desc>The first bits of the lead byte count the bytes; every following byte starts with 10, so a decoder can always find the next character.</desc>
<text class="h" x="20" y="24">UTF-8: the lead byte tells the length</text>
<text class="s mono" x="20" y="58">U+0000–007F</text>
<rect class="bxa" x="130" y="40" width="76" height="26"/><text class="s mono" x="168" y="58" text-anchor="middle">0xxxxxxx</text>
<text class="s m mono" x="130" y="84">A → 41</text>
<text class="s mono" x="20" y="116">U+0080–07FF</text>
<rect class="bxa" x="130" y="98" width="76" height="26"/><text class="s mono" x="168" y="116" text-anchor="middle">110xxxxx</text>
<rect class="bx" x="206" y="98" width="76" height="26"/><text class="s mono" x="244" y="116" text-anchor="middle">10xxxxxx</text>
<text class="s m mono" x="130" y="142">é U+00E9 → c3 a9</text>
<text class="s mono" x="20" y="174">U+0800–FFFF</text>
<rect class="bxa" x="130" y="156" width="76" height="26"/><text class="s mono" x="168" y="174" text-anchor="middle">1110xxxx</text>
<rect class="bx" x="206" y="156" width="76" height="26"/><text class="s mono" x="244" y="174" text-anchor="middle">10xxxxxx</text>
<rect class="bx" x="282" y="156" width="76" height="26"/><text class="s mono" x="320" y="174" text-anchor="middle">10xxxxxx</text>
<text class="s m mono" x="130" y="200">桁 U+6841 → e6 a1 81</text>
<text class="s mono" x="20" y="232">U+10000–10FFFF</text>
<rect class="bxa" x="130" y="214" width="76" height="26"/><text class="s mono" x="168" y="232" text-anchor="middle">11110xxx</text>
<rect class="bx" x="206" y="214" width="76" height="26"/><text class="s mono" x="244" y="232" text-anchor="middle">10xxxxxx</text>
<rect class="bx" x="282" y="214" width="76" height="26"/><text class="s mono" x="320" y="232" text-anchor="middle">10xxxxxx</text>
<rect class="bx" x="358" y="214" width="76" height="26"/><text class="s mono" x="396" y="232" text-anchor="middle">10xxxxxx</text>
<text class="s m mono" x="130" y="258">U+1F600 → f0 9f 98 80</text>
<rect class="bxa" x="20" y="274" width="16" height="14"/><text class="s" x="42" y="286">lead byte: 0, 110, 1110 or 11110</text>
<rect class="bx" x="20" y="294" width="16" height="14"/><text class="s" x="42" y="306">10xxxxxx: continuation byte, never a lead</text>
</svg>
<figcaption>The first bits of the lead byte count the bytes; every following byte starts with 10, so a decoder can always find the next character.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Encoding U+6841: its 16 bits 0110 1000 0100 0001 split into groups of 4, 6 and 6 bits: 0110, 100001, 000001. Each group fills the free bits of the 3-byte pattern 1110xxxx 10xxxxxx 10xxxxxx, giving 11100110 10100001 10000001, which is e6 a1 81."><title>Encoding U+6841: its 16 bits 0110 1000 0100 0001 split into groups of 4, 6 and 6 bits: 0110, 100001, 000001. Each group fills the free bits of the 3-byte pattern 1110xxxx 10xxxxxx 10xxxxxx, giving 11100110 10100001 10000001, which is e6 a1 81.</title><desc>Encoding is bit-copying: the code point's bits are cut into 4, 6 and 6 and dropped into the 3-byte pattern.</desc>
<defs><marker id="d004a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">桁 = U+6841 → 3 bytes</text>
<text class="mono" x="240" y="54" text-anchor="middle">0x6841 = 0110 1000 0100 0001</text>
<text class="s m" x="20" y="78">split 4 | 6 | 6:</text>
<rect class="bxa" x="40" y="86" width="120" height="28" rx="4"/><text class="mono" x="100" y="105" text-anchor="middle">0110</text>
<rect class="bxa" x="180" y="86" width="120" height="28" rx="4"/><text class="mono" x="240" y="105" text-anchor="middle">100001</text>
<rect class="bxa" x="320" y="86" width="120" height="28" rx="4"/><text class="mono" x="380" y="105" text-anchor="middle">000001</text>
<path class="la" d="M100,114 V136" marker-end="url(#d004a)"/>
<path class="la" d="M240,114 V136" marker-end="url(#d004a)"/>
<path class="la" d="M380,114 V136" marker-end="url(#d004a)"/>
<rect class="bx" x="40" y="138" width="120" height="30"/><text class="mono m" x="66.4" y="158">1110</text><text class="mono ac" x="100" y="158">0110</text>
<rect class="bx" x="180" y="138" width="120" height="30"/><text class="mono m" x="206.4" y="158">10</text><text class="mono ac" x="223.2" y="158">100001</text>
<rect class="bx" x="320" y="138" width="120" height="30"/><text class="mono m" x="346.4" y="158">10</text><text class="mono ac" x="363.2" y="158">000001</text>
<text class="l ok mono" x="100" y="198" text-anchor="middle">e6</text>
<text class="l ok mono" x="240" y="198" text-anchor="middle">a1</text>
<text class="l ok mono" x="380" y="198" text-anchor="middle">81</text>
<text class="s m" x="20" y="230">Muted bits: fixed pattern of the 3-byte row.</text>
<text class="s m" x="20" y="250">Highlighted bits: the code point itself.</text>
</svg>
<figcaption>Encoding is bit-copying: the code point's bits are cut into 4, 6 and 6 and dropped into the 3-byte pattern.</figcaption>
</figure>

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
