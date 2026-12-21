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

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="The str résumé has 6 code points. Encoding to UTF-8 gives 8 bytes: 72 C3 A9 73 75 6D C3 A9. Each é becomes two bytes C3 A9. Decoding turns the 8 bytes back into the 6 code points."><title>The str résumé has 6 code points. Encoding to UTF-8 gives 8 bytes: 72 C3 A9 73 75 6D C3 A9. Each é becomes two bytes C3 A9. Decoding turns the 8 bytes back into the 6 code points.</title><desc>"résumé" is 6 code points but 8 UTF-8 bytes: each é becomes the pair C3 A9, and decode joins them back.</desc>
<defs><marker id="d009a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d009b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="96" y="22">str: 6 code points</text>
<rect class="bx" x="96" y="32" width="58" height="42"/><text x="125" y="50" text-anchor="middle">r</text><text class="s m" x="125" y="67" text-anchor="middle">0072</text><rect class="bxa" x="154" y="32" width="58" height="42"/><text x="183" y="50" text-anchor="middle">é</text><text class="s m" x="183" y="67" text-anchor="middle">00E9</text><rect class="bx" x="212" y="32" width="58" height="42"/><text x="241" y="50" text-anchor="middle">s</text><text class="s m" x="241" y="67" text-anchor="middle">0073</text><rect class="bx" x="270" y="32" width="58" height="42"/><text x="299" y="50" text-anchor="middle">u</text><text class="s m" x="299" y="67" text-anchor="middle">0075</text><rect class="bx" x="328" y="32" width="58" height="42"/><text x="357" y="50" text-anchor="middle">m</text><text class="s m" x="357" y="67" text-anchor="middle">006D</text><rect class="bxa" x="386" y="32" width="58" height="42"/><text x="415" y="50" text-anchor="middle">é</text><text class="s m" x="415" y="67" text-anchor="middle">00E9</text><rect class="bx" x="92" y="150" width="44" height="32"/><text class="mono" x="114" y="171" text-anchor="middle">72</text><rect class="bxa" x="136" y="150" width="44" height="32"/><text class="mono" x="158" y="171" text-anchor="middle">C3</text><rect class="bxa" x="180" y="150" width="44" height="32"/><text class="mono" x="202" y="171" text-anchor="middle">A9</text><rect class="bx" x="224" y="150" width="44" height="32"/><text class="mono" x="246" y="171" text-anchor="middle">73</text><rect class="bx" x="268" y="150" width="44" height="32"/><text class="mono" x="290" y="171" text-anchor="middle">75</text><rect class="bx" x="312" y="150" width="44" height="32"/><text class="mono" x="334" y="171" text-anchor="middle">6D</text><rect class="bxa" x="356" y="150" width="44" height="32"/><text class="mono" x="378" y="171" text-anchor="middle">C3</text><rect class="bxa" x="400" y="150" width="44" height="32"/><text class="mono" x="422" y="171" text-anchor="middle">A9</text><path class="ln" d="M125,76 L114,148"/><path class="la" d="M183,76 L158,148"/><path class="la" d="M183,76 L202,148"/><path class="ln" d="M241,76 L246,148"/><path class="ln" d="M299,76 L290,148"/><path class="ln" d="M357,76 L334,148"/><path class="la" d="M415,76 L378,148"/><path class="la" d="M415,76 L422,148"/>
<path class="la" d="M36,40 V176" marker-end="url(#d009a)"/>
<path class="lo" d="M64,176 V40" marker-end="url(#d009b)"/>
<text class="h" x="92" y="204">bytes: 8</text>
<text class="s ac" x="20" y="234">↓ .encode('utf-8')</text>
<text class="s ok" x="460" y="234" text-anchor="end">↑ .decode('utf-8')</text>
</svg>
<figcaption>"résumé" is 6 code points but 8 UTF-8 bytes: each é becomes the pair C3 A9, and decode joins them back.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Text mode reads bytes from disk through a buffer and a TextIOWrapper that decodes and fixes newlines, giving str. Binary mode skips the decode layer and gives bytes."><title>Text mode reads bytes from disk through a buffer and a TextIOWrapper that decodes and fixes newlines, giving str. Binary mode skips the decode layer and gives bytes.</title><desc>Both modes read the same bytes; only text mode adds the TextIOWrapper layer that decodes them into str.</desc>
<defs><marker id="d009c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d009d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">'r' text mode</text><rect class="bxo" x="20" y="40" width="220" height="40" rx="6"/><text x="130.0" y="65" text-anchor="middle">your code gets str</text><rect class="bxa" x="20" y="104" width="220" height="56" rx="6"/><text x="130.0" y="124" text-anchor="middle">TextIOWrapper</text><text class="s" x="130.0" y="141" text-anchor="middle">incremental decoder</text><text class="s" x="130.0" y="155" text-anchor="middle">CRLF → \n</text><rect class="bx" x="20" y="184" width="220" height="40" rx="6"/><text x="130.0" y="209" text-anchor="middle">buffered bytes</text><rect class="bx" x="20" y="240" width="220" height="40" rx="6"/><text x="130.0" y="265" text-anchor="middle">file on disk (bytes)</text>
<path class="ln" d="M130,240 V226" marker-end="url(#d009c)"/>
<path class="la" d="M130,184 V162" marker-end="url(#d009d)"/>
<path class="la" d="M130,104 V82" marker-end="url(#d009d)"/>
<text class="h" x="260" y="24">'rb' binary mode</text>
<rect class="bxo" x="260" y="40" width="200" height="40" rx="6"/><text x="360" y="65" text-anchor="middle">your code gets bytes</text>
<rect class="bx dash" x="260" y="104" width="200" height="56" rx="6"/><text class="s m" x="360" y="127" text-anchor="middle">no decode,</text><text class="s m" x="360" y="143" text-anchor="middle">no newline change</text>
<rect class="bx" x="260" y="184" width="200" height="40" rx="6"/><text x="360" y="209" text-anchor="middle">buffered bytes</text>
<rect class="bx" x="260" y="240" width="200" height="40" rx="6"/><text x="360" y="265" text-anchor="middle">file on disk (bytes)</text>
<path class="ln" d="M360,240 V226" marker-end="url(#d009c)"/>
<path class="ln" d="M360,184 V82" marker-end="url(#d009c)"/>
</svg>
<figcaption>Both modes read the same bytes; only text mode adds the TextIOWrapper layer that decodes them into str.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Encoding a, U+1234, b to latin-1: strict raises UnicodeEncodeError, ignore gives b'ab', replace gives b'a?b', backslashreplace gives b'a\u1234b', xmlcharrefreplace gives b'a&amp;#4660;b'."><title>Encoding a, U+1234, b to latin-1: strict raises UnicodeEncodeError, ignore gives b'ab', replace gives b'a?b', backslashreplace gives b'a\u1234b', xmlcharrefreplace gives b'a&amp;#4660;b'.</title><desc>One character that does not fit: each errors= handler decides what goes in its place.</desc>
<defs><marker id="d009e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono s" x="20" y="22">'a\u1234b'.encode('latin-1', errors=…)</text>
<rect class="bx" x="120" y="34" width="48" height="34"/><text x="144" y="56" text-anchor="middle">a</text>
<rect class="bxw" x="168" y="34" width="96" height="34"/><text x="216" y="56" text-anchor="middle">U+1234</text>
<rect class="bx" x="264" y="34" width="48" height="34"/><text x="288" y="56" text-anchor="middle">b</text>
<text class="s wa" x="216" y="86" text-anchor="middle">above U+00FF: no latin-1 byte</text>
<text class="mono" x="186" y="118" text-anchor="end">strict</text><path class="ln" d="M196,113 H246" marker-end="url(#d009e)"/><text class="mono wa" x="256" y="118">UnicodeEncodeError</text><text class="mono" x="186" y="154" text-anchor="end">ignore</text><path class="ln" d="M196,149 H246" marker-end="url(#d009e)"/><text class="mono " x="256" y="154">b'ab'</text><text class="mono" x="186" y="190" text-anchor="end">replace</text><path class="ln" d="M196,185 H246" marker-end="url(#d009e)"/><text class="mono " x="256" y="190">b'a?b'</text><text class="mono" x="186" y="226" text-anchor="end">backslashreplace</text><path class="ln" d="M196,221 H246" marker-end="url(#d009e)"/><text class="mono " x="256" y="226">b'a\\u1234b'</text><text class="mono" x="186" y="262" text-anchor="end">xmlcharrefreplace</text><path class="ln" d="M196,257 H246" marker-end="url(#d009e)"/><text class="mono " x="256" y="262">b'a&amp;#4660;b'</text>
</svg>
<figcaption>One character that does not fit: each errors= handler decides what goes in its place.</figcaption>
</figure>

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
