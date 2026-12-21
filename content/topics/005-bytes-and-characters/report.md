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

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="The string 深入 Python has 9 characters. In UTF-8 each Chinese character takes 3 bytes and each other character 1 byte: 13 bytes. In GB18030 each Chinese character takes 2 bytes: 11 bytes."><title>The string 深入 Python has 9 characters. In UTF-8 each Chinese character takes 3 bytes and each other character 1 byte: 13 bytes. In GB18030 each Chinese character takes 2 bytes: 11 bytes.</title><desc>Same 9 characters, two encodings: the Chinese characters cost 3 bytes each in UTF-8 but 2 in GB18030, so 13 bytes vs 11.</desc>
<text class="h" x="10" y="24">One str, two byte counts</text>
<text class="s" x="10" y="56">str</text><text class="s m" x="10" y="70">9 ch</text>
<rect class="bxa" x="70" y="40" width="90" height="30"/><text class="mono" x="115" y="60" text-anchor="middle">深</text>
<rect class="bxa" x="160" y="40" width="90" height="30"/><text class="mono" x="205" y="60" text-anchor="middle">入</text>
<rect class="bx" x="250" y="40" width="30" height="30"/><text class="mono" x="265" y="60" text-anchor="middle">␣</text>
<rect class="bx" x="280" y="40" width="30" height="30"/><text class="mono" x="295" y="60" text-anchor="middle">P</text>
<rect class="bx" x="310" y="40" width="30" height="30"/><text class="mono" x="325" y="60" text-anchor="middle">y</text>
<rect class="bx" x="340" y="40" width="30" height="30"/><text class="mono" x="355" y="60" text-anchor="middle">t</text>
<rect class="bx" x="370" y="40" width="30" height="30"/><text class="mono" x="385" y="60" text-anchor="middle">h</text>
<rect class="bx" x="400" y="40" width="30" height="30"/><text class="mono" x="415" y="60" text-anchor="middle">o</text>
<rect class="bx" x="430" y="40" width="30" height="30"/><text class="mono" x="445" y="60" text-anchor="middle">n</text>
<text class="s" x="10" y="112">UTF-8</text><text class="s m" x="10" y="127">13 B</text>
<rect class="bxa" x="70" y="100" width="30" height="30"/><text class="s mono" x="85" y="119" text-anchor="middle">e6</text>
<rect class="bxa" x="100" y="100" width="30" height="30"/><text class="s mono" x="115" y="119" text-anchor="middle">b7</text>
<rect class="bxa" x="130" y="100" width="30" height="30"/><text class="s mono" x="145" y="119" text-anchor="middle">b1</text>
<rect class="bxa" x="160" y="100" width="30" height="30"/><text class="s mono" x="175" y="119" text-anchor="middle">e5</text>
<rect class="bxa" x="190" y="100" width="30" height="30"/><text class="s mono" x="205" y="119" text-anchor="middle">85</text>
<rect class="bxa" x="220" y="100" width="30" height="30"/><text class="s mono" x="235" y="119" text-anchor="middle">a5</text>
<rect class="bx" x="250" y="100" width="30" height="30"/><text class="s mono" x="265" y="119" text-anchor="middle">20</text>
<rect class="bx" x="280" y="100" width="30" height="30"/><text class="s mono" x="295" y="119" text-anchor="middle">50</text>
<rect class="bx" x="310" y="100" width="30" height="30"/><text class="s mono" x="325" y="119" text-anchor="middle">79</text>
<rect class="bx" x="340" y="100" width="30" height="30"/><text class="s mono" x="355" y="119" text-anchor="middle">74</text>
<rect class="bx" x="370" y="100" width="30" height="30"/><text class="s mono" x="385" y="119" text-anchor="middle">68</text>
<rect class="bx" x="400" y="100" width="30" height="30"/><text class="s mono" x="415" y="119" text-anchor="middle">6f</text>
<rect class="bx" x="430" y="100" width="30" height="30"/><text class="s mono" x="445" y="119" text-anchor="middle">6e</text>
<path class="ln" d="M72,136 v5 h86 v-5 M162,136 v5 h86 v-5"/><text class="s ac" x="115" y="156" text-anchor="middle">3 B</text><text class="s ac" x="205" y="156" text-anchor="middle">3 B</text>
<text class="s" x="10" y="184">GB18030</text><text class="s m" x="10" y="199">11 B</text>
<rect class="bxa" x="70" y="172" width="30" height="30"/><text class="s mono" x="85" y="191" text-anchor="middle">c9</text>
<rect class="bxa" x="100" y="172" width="30" height="30"/><text class="s mono" x="115" y="191" text-anchor="middle">ee</text>
<rect class="bxa" x="130" y="172" width="30" height="30"/><text class="s mono" x="145" y="191" text-anchor="middle">c8</text>
<rect class="bxa" x="160" y="172" width="30" height="30"/><text class="s mono" x="175" y="191" text-anchor="middle">eb</text>
<rect class="bx" x="190" y="172" width="30" height="30"/><text class="s mono" x="205" y="191" text-anchor="middle">20</text>
<rect class="bx" x="220" y="172" width="30" height="30"/><text class="s mono" x="235" y="191" text-anchor="middle">50</text>
<rect class="bx" x="250" y="172" width="30" height="30"/><text class="s mono" x="265" y="191" text-anchor="middle">79</text>
<rect class="bx" x="280" y="172" width="30" height="30"/><text class="s mono" x="295" y="191" text-anchor="middle">74</text>
<rect class="bx" x="310" y="172" width="30" height="30"/><text class="s mono" x="325" y="191" text-anchor="middle">68</text>
<rect class="bx" x="340" y="172" width="30" height="30"/><text class="s mono" x="355" y="191" text-anchor="middle">6f</text>
<rect class="bx" x="370" y="172" width="30" height="30"/><text class="s mono" x="385" y="191" text-anchor="middle">6e</text>
<path class="ln" d="M72,208 v5 h56 v-5 M132,208 v5 h56 v-5"/><text class="s ac" x="100" y="228" text-anchor="middle">2 B</text><text class="s ac" x="160" y="228" text-anchor="middle">2 B</text>
<text class="s m" x="10" y="254">Space and Latin letters: 1 byte in both.</text>
</svg>
<figcaption>Same 9 characters, two encodings: the Chinese characters cost 3 bytes each in UTF-8 but 2 in GB18030, so 13 bytes vs 11.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Two separate types. A str holds characters: s[0] is the one-character string 深. A bytes object holds integers 0 to 255: b'abcd\x65' is b'abcde' and b[0] is 97. str.encode goes to bytes and bytes.decode goes back. Adding b'hi' and 'bye' raises TypeError."><title>Two separate types. A str holds characters: s[0] is the one-character string 深. A bytes object holds integers 0 to 255: b'abcd\x65' is b'abcde' and b[0] is 97. str.encode goes to bytes and bytes.decode goes back. Adding b'hi' and 'bye' raises TypeError.</title><desc>str and bytes are two separate types; you cross between them only with encode and decode, never by mixing them in one operation.</desc>
<defs><marker id="d005a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="170" height="110" rx="6"/>
<text class="h" x="105" y="44" text-anchor="middle">str</text>
<text class="s" x="105" y="66" text-anchor="middle">Unicode characters</text>
<text class="s mono" x="32" y="94">s = '深入 Python'</text>
<text class="s mono" x="32" y="116">s[0] → '深' (str)</text>
<rect class="bx" x="290" y="20" width="170" height="110" rx="6"/>
<text class="h" x="375" y="44" text-anchor="middle">bytes</text>
<text class="s" x="375" y="66" text-anchor="middle">integers 0–255</text>
<text class="s mono" x="302" y="94">b = b'abcd\x65'</text>
<text class="s mono" x="302" y="116">b[0] → 97 (int)</text>
<path class="la" d="M190,58 H288" marker-end="url(#d005a)"/>
<text class="s ac mono" x="240" y="52" text-anchor="middle">.encode()</text>
<path class="la" d="M290,92 H192" marker-end="url(#d005a)"/>
<text class="s ac mono" x="240" y="108" text-anchor="middle">.decode()</text>
<text class="s m" x="20" y="160">The only two bridges. Round trip is exact:</text>
<text class="s mono ok" x="20" y="180">'é'.encode('utf-8').decode('utf-8') == 'é'</text>
<line class="gr" x1="20" y1="200" x2="460" y2="200"/>
<text class="s mono" x="20" y="226">b'hi' + b'bye' → b'hibye'</text>
<text class="s ok" x="300" y="226">same type: fine</text>
<text class="s mono" x="20" y="256">b'hi' + 'bye'  → TypeError</text>
<text class="s wa" x="300" y="256">mixed: refused</text>
<text class="s m" x="20" y="282">Not even b'' == '' is True.</text>
</svg>
<figcaption>str and bytes are two separate types; you cross between them only with encode and decode, never by mixing them in one operation.</figcaption>
</figure>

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
